import argparse
import json
from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import gym_super_mario_bros  # registra los entornos de Mario en gymnasium
import numpy as np
import torch
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace
from stable_baselines3 import PPO

from entorno import MarioPreprocesado

# parametros de la corrida
cuadrosApilados = 4
ruta = ['1-1', '1-2', '4-1', '4-2', '8-1', '8-2', '8-3', '8-4']
escalaVideo = 3
# con la politica estocastica, las acciones se muestrean de probabilidades afiladas (logits / temperatura). el bono de
# entropia de ppo deja ~8% de pasos con acciones de probabilidad menor a 0.1, y muchas muertes venian de esas acciones.
# exito en 96 partidas con temperatura 1 / 0.7 / 0.5: 1-1 82/89/96, 1-2 78/85/93, 4-1 75/93/92, 4-2 74/81/79,
# 8-1 74/79/78, 8-2 59/80/85, 8-3 47/71/67. la determinista (temperatura 0) es peor: se atora (8-1, 58%). 8-4 queda
# en 1. cambiar cualquier temperatura, paridad o modelo de finales/ cambia la corrida de la exposicion (semilla 85)
temperaturaPorNivel = {'1-1': 0.5, '1-2': 0.5, '4-1': 0.5, '4-2': 0.5, '8-1': 0.5, '8-2': 0.5, '8-3': 0.5}
# cada accion dura 4 cuadros y el juego actualiza cosas en cuadros alternos; la politica aprendio con una sola fase.
# aislados, 1 o 3 cuadros extra al inicio hundian el exito (8-1 19/24 -> 2/24, 4-1 22/24 -> 8/24) y 2 no cambiaban nada.
# en el juego completo cada nivel llega con otra fase. la delata un contador de la musica (0x7B4): arranca unos 9 pasos
# despues de empezar el nivel y baja uno por cuadro; al terminar cada paso es impar con la fase del entrenamiento y par
# con la otra (0% contra 95-100% en 8-1, 4-1, 8-2 y 1-2). al empezar cada nivel y al reaparecer se juegan pasos sin
# accion (como las esperas del entrenamiento) hasta que el contador arranca, se mide su paridad en pasosParaAlinear
# pasos y, si es par, se espera un cuadro mas. aislado, 8-1 queda en 16-17 de 24 con cualquier desfase inicial
pasosParaAlinear = 3
esperaMaximaMusica = 25
# paridad del contador de la musica que corresponde a la fase del entrenamiento (1 impar); en el juego completo la
# musica puede arrancar con otro desfase que en el nivel aislado, asi que se calibra por nivel con la ruta completa.
# con impar en todos, 8-1 (al que se llega por el warp del 4-2) moria 16 de 17 veces en el mismo punto; con par en
# 8-1, 6 de 12 semillas llegaron a 8-4. con par en todos, 1-1 perdio 20 de 20. calibrado desde estados guardados al
# entrar a cada nivel en la ruta (par contra impar): 8-1 11/12 contra 0/12, 8-2 10/12 contra 8/12, 1-1 0/2 contra 2/2;
# 1-2, 4-1, 4-2 y 8-3 igual con las dos
# en el castillo de 8-4 el contador de la musica no arranca: la espera se agota a los 25 pasos y la paridad medida no
# dice nada de la fase (aislado, 8-4 pasa el primer tramo en las cuatro fases). el valor solo decide si se adelanta un
# cuadro; se dejo el de la semilla de la exposicion, que gana con 0
paridadMusicaPorNivel = {'8-1': 0, '8-2': 0, '8-4': 0}

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaModelos = carpetaRaiz / 'modelos'
carpetaVideos = carpetaRaiz / 'videos'
carpetaCorridas = carpetaRaiz / 'corridas'


def probabilidadesAfiladas(modelo, obs, temperatura=1.0):
    """Probabilidad de cada accion con los logits divididos entre la temperatura (1 deja la politica igual)."""
    with torch.no_grad():
        probabilidades = modelo.policy.get_distribution(modelo.policy.obs_to_tensor(obs)[0]).distribution.probs
    if temperatura != 1.0:
        probabilidades = probabilidades ** (1 / temperatura)
        probabilidades = probabilidades / probabilidades.sum(dim=1, keepdim=True)
    return probabilidades


def muestrearConTemperatura(modelo, obs, temperatura=1.0):
    # se muestrea con torch para que la semilla de la corrida fije tambien este sorteo
    return torch.multinomial(probabilidadesAfiladas(modelo, obs, temperatura), 1)[:, 0].cpu().numpy()


class Controlador:
    """Juega el juego completo y en cada nivel usa el modelo entrenado para ese nivel."""

    def __init__(self, determinista=True, dispositivo=None):
        self.determinista = determinista
        self.dispositivo = dispositivo or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.modelos = {}
        for nivel in ruta:
            # modelos/finales guarda el modelo elegido de cada nivel con evaluacion independiente; mejor.zip cambia o se
            # mueve a anteriores/ mientras un nivel sigue entrenando
            rutaModelo = carpetaModelos / 'finales' / f'{nivel}.zip'
            if not rutaModelo.exists():
                rutaModelo = carpetaModelos / nivel / 'mejor.zip'
            if rutaModelo.exists():
                self.modelos[nivel] = PPO.load(rutaModelo, device=self.dispositivo)
        env = gym.make('SuperMarioBros-v0')
        self.env = MarioPreprocesado(JoypadSpace(env, COMPLEX_MOVEMENT))
        self.nes = self.env.unwrapped
        # en el hacha del mundo 8 el juego espera el boton B y la libreria se queda avanzando cuadros para
        # siempre; se termina el episodio ahi mismo
        terminadoOriginal = self.nes._get_terminated
        self.nes._get_terminated = lambda: terminadoOriginal() or (self.nes._is_world_over and self.nes._world == 8)
        self.pila = deque(maxlen=cuadrosApilados)

    def observacion(self):
        return np.concatenate(list(self.pila), axis=2)[None]

    def reiniciarPila(self, obs):
        # en el entrenamiento cada episodio empezaba con 3 cuadros en ceros (VecFrameStack)
        self.pila.clear()
        for _ in range(cuadrosApilados - 1):
            self.pila.append(np.zeros_like(obs))
        self.pila.append(obs)

    def nivelYVidas(self):
        # se leen de la ram despues del paso; el info de la libreria se arma antes de saltar transiciones
        return f'{self.nes._world}-{self.nes._stage}', self.nes._life

    def elegirAccion(self, modelo, obs, nivel, info):
        if self.determinista:
            accion, _ = modelo.predict(obs, deterministic=True)
            return int(accion[0])
        return int(muestrearConTemperatura(modelo, obs, temperaturaPorNivel.get(nivel, 1.0))[0])

    def nuevaAlineacion(self):
        return dict(anterior=int(self.nes.ram[0x7B4]), quietos=0, arranco=False, pasos=0, medidos=0, pares=0)

    def avanzarAlineacion(self, alineacion):
        """Se llama tras cada paso sin accion; regresa True cuando ya se midio la paridad del contador de la musica."""
        valor = int(self.nes.ram[0x7B4])
        alineacion['pasos'] += 1
        if not alineacion['arranco']:
            # el contador queda quieto al empezar el nivel y luego baja cada cuadro
            if valor == alineacion['anterior']:
                alineacion['quietos'] += 1
            elif alineacion['quietos'] > 0:
                alineacion['arranco'] = True
            alineacion['anterior'] = valor
            if alineacion['pasos'] >= esperaMaximaMusica:
                alineacion['arranco'] = True
            return False
        alineacion['medidos'] += 1
        alineacion['pares'] += valor % 2 == 0
        return alineacion['medidos'] >= pasosParaAlinear

    def mostrarFinal(self, mostrarCuadro, cuadros=900):
        # la escena de peach ya no pasa por step porque el episodio termino
        for _ in range(cuadros):
            self.nes._frame_advance(0)
            mostrarCuadro()

    def jugar(self, mostrarCuadro=None, elegirAccion=None, debeParar=None, maximoPasos=20000):
        # la presentacion pasa sus propias funciones para dibujar cada cuadro y mostrar la decision
        elegirAccion = elegirAccion or self.elegirAccion
        if mostrarCuadro:
            self.env.mostrarCuadro = mostrarCuadro
            # la libreria salta bandera, castillo, tubos y muertes con _frame_advance; asi tambien se dibujan
            if not hasattr(self, 'avanceOriginal'):
                self.avanceOriginal = self.nes._frame_advance
            self.nes._frame_advance = lambda accion: (self.avanceOriginal(accion), mostrarCuadro())
        obs, info = self.env.reset()
        self.reiniciarPila(obs)
        acciones, tramos, alineaciones = [], [], []
        nivel, vidas = self.nivelYVidas()
        nivelActual, inicioTramo = None, 0
        # al empezar, en cada nivel y al reaparecer se juegan unos pasos sin accion para alinear los cuadros
        alineacion = self.nuevaAlineacion()

        def cerrar(resultado, paso):
            tramos.append(dict(nivel=nivelActual, pasos=paso - inicioTramo))
            return dict(resultado=resultado, ultimoNivel=nivelActual, acciones=acciones, tramos=tramos,
                        alineaciones=alineaciones)

        for paso in range(maximoPasos):
            if nivel != nivelActual:
                if nivelActual is not None:
                    tramos.append(dict(nivel=nivelActual, pasos=paso - inicioTramo))
                nivelActual, inicioTramo = nivel, paso
                # cada nivel se entreno empezando con mario chico; aqui llega con el poder que traiga del anterior
                poderes = ['chico', 'grande', 'con flor']
                # la fase del contador de cuadros respecto a los bloques de 4 cuadros de cada accion
                print(f'  paso {paso:5d}: entra a {nivel}, vidas {vidas + 1}, mario '
                      f'{poderes[min(int(self.nes.ram[0x756]), 2)]}, fase {int(self.nes.ram[0x09]) % 4}', flush=True)
                if nivel not in self.modelos:
                    tramos.append(dict(nivel=nivel, pasos=0))
                    return dict(resultado=f'sin modelo para {nivel}', ultimoNivel=nivel, acciones=acciones,
                                tramos=tramos, alineaciones=alineaciones)
            if debeParar and debeParar():
                return cerrar('detenida', paso)
            if alineacion is not None:
                accion = 0
            else:
                accion = elegirAccion(self.modelos[nivel], self.observacion(), nivel, info)
            # despues del paso la x ya es la de la reaparicion
            xAntes = self.nes._x_position
            obs, _, terminado, truncado, info = self.env.step(accion)
            acciones.append(accion)
            if alineacion is not None and self.avanzarAlineacion(alineacion):
                # cuantas mediciones quedaron con la paridad contraria a la del entrenamiento
                contrarias = alineacion['pares'] if paridadMusicaPorNivel.get(nivel, 1) == 1 else \
                    pasosParaAlinear - alineacion['pares']
                if 2 * contrarias > pasosParaAlinear:
                    # un cuadro sin accion: no toca el juego, solo corre los bloques de 4 cuadros de las acciones
                    self.nes._frame_advance(0)
                    alineaciones.append(paso)
                alineacion = None
            nivelNuevo, vidasNuevas = self.nivelYVidas()
            if vidasNuevas != vidas:
                print(f'  paso {paso:5d}: pierde una vida en {nivel}, x {xAntes} (reaparece en x '
                      f'{self.nes._x_position})', flush=True)
            if nivelNuevo != nivel or vidasNuevas != vidas:
                self.reiniciarPila(obs)
                alineacion = self.nuevaAlineacion()
            else:
                self.pila.append(obs)
            if info.get('is_world_over') and nivel == '8-4':
                if mostrarCuadro:
                    self.mostrarFinal(mostrarCuadro)
                return cerrar('Peach rescatada', paso + 1)
            if terminado or truncado:
                return cerrar('game over', paso + 1)
            nivel, vidas = nivelNuevo, vidasNuevas
        return cerrar('límite de pasos', maximoPasos)


def main():
    parser = argparse.ArgumentParser(description='Juega la ruta completa cambiando de modelo en cada nivel.')
    parser.add_argument('--estocastica', action='store_true')
    parser.add_argument('--semilla', type=int, default=0, help='con la política estocástica, fija el sorteo de acciones')
    parser.add_argument('--dispositivo', help='cpu para no ocupar la gpu mientras hay entrenamientos')
    parser.add_argument('--video', action='store_true', help='guarda el video en videos/corrida_completa.mp4')
    args = parser.parse_args()
    controlador = Controlador(not args.estocastica, args.dispositivo)
    # PPO.load vuelve a fijar la semilla de torch con la del entrenamiento; se fija despues de cargar los modelos
    torch.manual_seed(args.semilla)
    print(f"Modelos disponibles: {', '.join(controlador.modelos) or 'ninguno'}", flush=True)

    escritor = mostrarCuadro = None
    if args.video:
        import imageio
        carpetaVideos.mkdir(exist_ok=True)
        escritor = imageio.get_writer(carpetaVideos / 'corrida_completa.mp4', fps=60, codec='libx264', quality=8,
                                      macro_block_size=1)
        nes = controlador.nes
        # el sonido solo lee la ram en cada cuadro; la corrida no cambia
        from sonido import Grabador, mezclarConVideo
        grabador = Grabador(nes)

        def mostrarCuadro():
            escritor.append_data(np.repeat(np.repeat(nes.screen.copy(), escalaVideo, axis=0), escalaVideo, axis=1))
            grabador.alCuadro()
    resultado = controlador.jugar(mostrarCuadro)
    if escritor:
        escritor.close()
        grabador.guardarWav(carpetaVideos / 'corrida_completa.wav', 60)
        mezclarConVideo(carpetaVideos / 'corrida_completa.mp4', carpetaVideos / 'corrida_completa.wav',
                        carpetaVideos / 'corrida_completa_sonido.mp4')
        print(f'Video con sonido: videos/corrida_completa_sonido.mp4 ({len(grabador.eventos)} efectos)')

    print(f"Resultado: {resultado['resultado']} (último nivel {resultado['ultimoNivel']}, "
          f"{len(resultado['acciones'])} decisiones)")
    for tramo in resultado['tramos']:
        print(f"  {tramo['nivel']}: {tramo['pasos']} decisiones")
    # la corrida es determinista: con estas acciones se puede repetir identica en la presentacion
    carpetaCorridas.mkdir(exist_ok=True)
    marca = datetime.now().strftime('%Y%m%d_%H%M%S')
    (carpetaCorridas / f'{marca}.json').write_text(json.dumps(dict(
        resultado=resultado['resultado'], ultimoNivel=resultado['ultimoNivel'], tramos=resultado['tramos'],
        modelos=list(controlador.modelos), politica='estocastica' if args.estocastica else 'determinista',
        semilla=args.semilla, temperaturas=temperaturaPorNivel if args.estocastica else None,
        alineaciones=resultado['alineaciones'], acciones=resultado['acciones']), indent=1), encoding='utf-8')
    print(f'Acciones guardadas en corridas/{marca}.json')


if __name__ == '__main__':
    main()
