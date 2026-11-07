import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

from entorno import crearEntorno
from procesosLigeros import entornosEnParalelo

# en windows cada proceso de entorno (spawn) vuelve a ejecutar este archivo como __mp_main__; ahi no hace falta
# torch, y cargar sus dll de cuda en 16 procesos agota la memoria virtual (1.7 GB por proceso)
if __name__ != '__mp_main__':
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecMonitor
else:
    BaseCallback = object

# parametros del entrenamiento
nivel = '1-1'
numeroEntornos = 16
pasosTotales = 10_000_000
cuadrosApilados = 4
semilla = 0

# hiperparametros de PPO, tomados del repositorio vietnh1009 que resolvio 31 de 32 niveles
tasaAprendizaje = 1e-4
pasosPorEntorno = 512
tamanoLote = 256
epocas = 10
gamma = 0.9
lambdaGae = 1.0
coefEntropia = 0.01
rangoRecorte = 0.2
# None no limita; con un valor, cada actualizacion se corta si la politica se aleja demasiado (kl aproximada)
klObjetivo = None

# evaluacion y guardado
evaluarCada = 100_000
guardarCada = 250_000
exitoParaDetener = 0.95
episodiosMinimosParaDetener = 100

# curriculo inverso, solo cuando se entrena con --demo
exitoParaRetroceder = 0.6
episodiosParaDecidir = 64
pasoCurriculo = 0.1
# con 10 partidas el 4-1 dio 9 de 10 y despues solo 60% en 20; con 20 la estimacion es menos ruidosa
partidasDesdeElInicio = 20
# aunque el curriculo se estanque lejos del inicio, cada tanto se mide el exito desde el inicio real para elegir mejor.zip
medirInicioCada = 500_000
# 20 partidas medidas cada 100 mil pasos dan 90% por suerte tarde o temprano: 1-2 y 8-3 se detuvieron con 90% y en 48
# partidas dieron 75% y 62%. antes de detener se juegan mas partidas y se exige el exito sobre las nuevas
# con 40 el 4-1 confirmo 85% y en 48 partidas independientes dio 71%; con 60 es menos probable pasar por suerte
partidasParaConfirmar = 60
exitoConfirmado = 0.85

# imitacion de las partidas exitosas (clonacion de comportamiento) junto con PPO, como en DAPG (Rajeswaran et al., 2018)
lotesImitacionPorRonda = 8
tamanoLoteImitacion = 256

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaModelos = carpetaRaiz / 'modelos'
carpetaRegistros = carpetaRaiz / 'registros'


def fabrica(nivelEntorno, accionesDemo=None, semillaEntorno=None):
    return lambda: crearEntorno(nivelEntorno, accionesDemo=accionesDemo, semilla=semillaEntorno)


def evitarSuspension(activar):
    # pide a windows que no suspenda el equipo mientras este proceso entrena
    if sys.platform != 'win32':
        return
    esContinuo, esSistema = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(esContinuo | esSistema if activar else esContinuo)


def archivarCorridaAnterior(carpeta):
    # cada corrida escribe mejor.zip e historial.json; los de la corrida anterior se mueven, no se pisan
    anteriores = [f for f in carpeta.iterdir() if f.is_file()]
    if not anteriores:
        return
    destino = carpeta / 'anteriores' / time.strftime('%Y%m%d_%H%M%S')
    destino.mkdir(parents=True)
    for archivo in anteriores:
        archivo.rename(destino / archivo.name)
    print(f'Los archivos de la corrida anterior se movieron a {destino}', flush=True)


def jugarEpisodio(modelo, nivelEntorno, determinista):
    # con espera al azar al inicio: sin ella se media una fase de los enemigos que en el juego completo no se repite
    vec = VecFrameStack(DummyVecEnv([lambda: crearEntorno(nivelEntorno, esperaInicial=True)]), cuadrosApilados)
    obs = vec.reset()
    while True:
        accion, _ = modelo.predict(obs, deterministic=determinista)
        obs, _, hecho, infos = vec.step(accion)
        if hecho[0]:
            vec.close()
            return infos[0]


class SeguimientoNivel(BaseCallback):
    """Evalua al agente cada cierto numero de pasos, guarda el mejor y detiene al dominar el nivel."""

    def __init__(self, carpeta, curriculo=None):
        super().__init__()
        self.carpeta = carpeta
        self.curriculo = curriculo
        self.siguienteEvaluacion = evaluarCada
        self.siguienteGuardado = guardarCada
        self.siguienteMedicionInicio = medirInicioCada
        self.mejorExito = -1.0
        self.historial = []
        self.inicio = time.time()

    def _on_training_start(self):
        # al continuar un modelo los pasos no empiezan en cero
        pasos = self.model.num_timesteps
        self.siguienteEvaluacion = (pasos // evaluarCada + 1) * evaluarCada
        self.siguienteGuardado = (pasos // guardarCada + 1) * guardarCada
        self.siguienteMedicionInicio = (pasos // medirInicioCada + 1) * medirInicioCada
        if pasos == 0:
            # la red sin entrenar sirve de punto de partida en el video de evolucion
            self.model.save(self.carpeta / 'pasos_0')

    def _on_step(self):
        if self.num_timesteps < self.siguienteEvaluacion:
            return True
        self.siguienteEvaluacion += evaluarCada

        episodios = list(self.model.ep_info_buffer)
        exitoReciente = float(np.mean([e.get('exito', 0.0) for e in episodios])) if episodios else 0.0
        xMaxReciente = float(np.mean([e.get('xMax', 0.0) for e in episodios])) if episodios else 0.0
        info = jugarEpisodio(self.model, nivel, determinista=True)
        exitoDeterminista = float(info.get('exito', 0.0))

        self.logger.record('nivel/exito_entrenamiento', exitoReciente)
        self.logger.record('nivel/exito_determinista', exitoDeterminista)
        self.logger.record('nivel/x_max_determinista', info.get('xMax', 0.0))

        # con curriculo los episodios del buffer arrancan en distintos puntos; cuando ya se arranca desde el inicio
        # y la politica determinista llega, o cada medirInicioCada pasos, se juegan partidas estocasticas desde el
        # inicio real
        exitoDesdeInicio = None
        periodica = self.num_timesteps >= self.siguienteMedicionInicio
        if periodica:
            self.siguienteMedicionInicio += medirInicioCada
        if self.curriculo and (periodica or (self.curriculo.fraccion == 0 and exitoDeterminista == 1.0)):
            exitoDesdeInicio = sum(jugarEpisodio(self.model, nivel, determinista=False).get('exito', 0.0)
                                   for _ in range(partidasDesdeElInicio)) / partidasDesdeElInicio
            self.logger.record('nivel/exito_desde_inicio', exitoDesdeInicio)

        minutos = (time.time() - self.inicio) / 60
        registro = dict(pasos=self.num_timesteps, minutos=round(minutos, 1),
                        exitoEntrenamiento=round(exitoReciente, 3), xMaxEntrenamiento=round(xMaxReciente),
                        exitoDeterminista=exitoDeterminista, xMaxDeterminista=info.get('xMax', 0.0))
        textoCurriculo = ''
        if self.curriculo:
            registro['fraccionInicio'] = round(self.curriculo.fraccion, 2)
            registro['exitoDesdeInicio'] = exitoDesdeInicio
            textoCurriculo = f'  arranque al {self.curriculo.fraccion:.0%} de la demo'
            if self.curriculo.ultimaTasa is not None and self.curriculo.fraccion > 0:
                # el exito de entrenamiento mezcla todos los arranques; el de la frontera es el que mueve el curriculo
                registro['exitoFrontera'] = round(self.curriculo.ultimaTasa, 3)
                textoCurriculo += f' (frontera {self.curriculo.ultimaTasa:.0%})'
            if exitoDesdeInicio is not None:
                textoCurriculo += f', desde el inicio real {exitoDesdeInicio:.0%}'
        self.historial.append(registro)
        (self.carpeta / 'historial.json').write_text(json.dumps(self.historial, indent=1), encoding='utf-8')
        print(f"[{minutos:6.1f} min] pasos {self.num_timesteps:>10,}  éxito entrenamiento {exitoReciente:5.1%}  "
              f"x promedio {xMaxReciente:6.0f}  determinista: {'llegó' if exitoDeterminista else 'no llegó'} "
              f"(x {info.get('xMax', 0):.0f}){textoCurriculo}", flush=True)

        # el puntaje combina ambas pruebas para que el mejor modelo sea el que llega de forma estable
        puntaje = exitoReciente + exitoDeterminista
        if self.curriculo:
            # con curriculo el exito reciente se mide desde la demo; manda ganar desde el inicio real, y entre
            # modelos que ya llegan desempata el exito estocastico desde el inicio
            puntaje = 2 * exitoDeterminista + (1 - self.curriculo.fraccion) + (exitoDesdeInicio or 0.0)
        if puntaje > self.mejorExito:
            self.mejorExito = puntaje
            self.model.save(self.carpeta / 'mejor')

        if self.num_timesteps >= self.siguienteGuardado:
            self.siguienteGuardado += guardarCada
            self.model.save(self.carpeta / f'pasos_{self.num_timesteps}')

        if self.curriculo:
            dominado = exitoDesdeInicio is not None and exitoDesdeInicio >= exitoParaDetener - 0.05
            if dominado:
                # solo cuentan las partidas nuevas: las 20 que dispararon la confirmacion ya vienen sesgadas hacia
                # arriba (8-3 confirmo 85% sumandolas y en 48 partidas independientes dio 75%)
                extra = sum(jugarEpisodio(self.model, nivel, determinista=False).get('exito', 0.0)
                            for _ in range(partidasParaConfirmar)) / partidasParaConfirmar
                dominado = extra >= exitoConfirmado
                print(f'  confirmación: {extra:.0%} en {partidasParaConfirmar} partidas nuevas desde el inicio real',
                      flush=True)
        else:
            dominado = (exitoDeterminista == 1.0 and exitoReciente >= exitoParaDetener
                        and len(episodios) >= episodiosMinimosParaDetener)
        if dominado:
            print('Nivel dominado: se detiene el entrenamiento.', flush=True)
            # sb3 sale de learn sin volcar el registro de esta ultima evaluacion
            self.logger.dump(self.num_timesteps)
        return not dominado


def demosExitosas(nivelDemo):
    # partidas de irving que terminan en exito y demos completas del explorador; las parciales no sirven para imitar
    carpeta = carpetaRaiz / 'demostraciones' / nivelDemo
    return sorted(r for r in carpeta.glob('*.npz') if 'exito' in r.name or r.stem.endswith('explorador'))


def datosDeImitacion(nivelDemo, rutas):
    """Repite cada demo y guarda la pila de cuadros que veria el agente junto con la accion de la persona."""
    observaciones, acciones = [], []
    for ruta in rutas:
        accionesDemo = np.load(ruta)['acciones']
        vec = VecFrameStack(DummyVecEnv([lambda: crearEntorno(nivelDemo, limiteSinAvance=0)]), cuadrosApilados)
        obs = vec.reset()
        for accion in accionesDemo:
            observaciones.append(obs[0])
            acciones.append(int(accion))
            obs, _, hecho, _ = vec.step(np.array([accion]))
            if hecho[0]:
                break
        vec.close()
    return np.array(observaciones, np.uint8), np.array(acciones, np.int64)


class Imitacion(BaseCallback):
    """Antes de cada recoleccion da algunos pasos de clonacion de comportamiento sobre las partidas exitosas.

    Con el curriculo la frontera pasa a tramos que se ven distintos y PPO olvidaba los anteriores: en 4-2, al llegar la
    frontera al subterraneo, dejo de entrar al tubo 8 aun arrancando encima de el. La imitacion mantiene a la red cerca
    de lo que hizo la persona en todos los tramos. Va antes de recolectar y no despues: si la politica cambiara entre
    la recoleccion y la actualizacion, la razon de probabilidades de PPO ya no partiria de 1 y target_kl cortaria.
    """

    def __init__(self, observaciones, acciones, lotesPorRonda=lotesImitacionPorRonda):
        super().__init__()
        self.observaciones, self.acciones = observaciones, acciones
        self.lotesPorRonda = lotesPorRonda
        self.generador = np.random.default_rng(semilla)

    def _on_rollout_start(self):
        politica = self.model.policy
        perdidas, aciertos = [], []
        for _ in range(self.lotesPorRonda):
            indices = self.generador.integers(len(self.acciones), size=tamanoLoteImitacion)
            obs = politica.obs_to_tensor(self.observaciones[indices])[0]
            acciones = torch.as_tensor(self.acciones[indices], device=politica.device)
            distribucion = politica.get_distribution(obs)
            perdida = -distribucion.log_prob(acciones).mean()
            politica.optimizer.zero_grad()
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(politica.parameters(), self.model.max_grad_norm)
            politica.optimizer.step()
            perdidas.append(perdida.item())
            aciertos.append((distribucion.distribution.probs.argmax(1) == acciones).float().mean().item())
        self.logger.record('imitacion/perdida', float(np.mean(perdidas)))
        self.logger.record('imitacion/acierto', float(np.mean(aciertos)))

    def _on_step(self):
        return True


class CurriculoInverso(BaseCallback):
    """Mueve el punto de arranque hacia el inicio del nivel cuando el agente ya resuelve el tramo actual."""

    def __init__(self, fraccionInicial=1.0):
        super().__init__()
        self.fraccion = 1.0
        self.fraccionInicial = fraccionInicial
        self.etapa = 0
        self.exitos = []
        self.ultimaTasa = None

    def _on_training_start(self):
        # al continuar un modelo se puede retomar el arranque donde iba; la frontera queda en el ultimo tramo agregado
        if self.fraccionInicial < 1.0:
            for fraccion in (min(1.0, self.fraccionInicial + pasoCurriculo), self.fraccionInicial):
                self.training_env.env_method('fijarInicio', round(fraccion, 2))
            self.fraccion, self.etapa = self.fraccionInicial, 2

    def _on_step(self):
        # solo cuentan los episodios que arrancaron en el tramo nuevo y con la etapa actual del curriculo; en los
        # niveles con meta de frontera (8-4) basta con pasar el tramo nuevo
        for hecho, info in zip(self.locals['dones'], self.locals['infos']):
            if hecho and self.fraccion > 0 and info.get('etapaCurriculo') == self.etapa and info.get('enFrontera'):
                self.exitos.append(info.get('exitoFrontera', info['exito']))
        if len(self.exitos) >= episodiosParaDecidir and self.fraccion > 0:
            tasa = float(np.mean(self.exitos))
            self.ultimaTasa = tasa
            self.logger.record('curriculo/exito_frontera', tasa)
            if tasa >= exitoParaRetroceder:
                self.fraccion = max(0.0, round(self.fraccion - pasoCurriculo, 2))
                self.etapa += 1
                # la tasa era del tramo anterior; el mensaje de abajo ya la registra
                self.ultimaTasa = None
                self.training_env.env_method('fijarInicio', self.fraccion)
                print(f'  currículo: {tasa:.0%} de éxito en el tramo nuevo, el arranque retrocede al '
                      f'{self.fraccion:.0%} de la demo', flush=True)
            self.exitos = []
        self.logger.record('curriculo/fraccion_inicio', self.fraccion)
        return True


def main():
    global nivel, numeroEntornos, pasosTotales, epocas, gamma, tasaAprendizaje, klObjetivo, exitoParaRetroceder, semilla
    global guardarCada
    parser = argparse.ArgumentParser(description='Entrena un agente PPO para un nivel de Super Mario Bros.')
    parser.add_argument('--tasaAprendizaje', type=float, default=tasaAprendizaje)
    parser.add_argument('--klObjetivo', type=float, default=klObjetivo,
                        help='corta las épocas de una actualización si la KL aproximada pasa de 1.5 veces este valor')
    parser.add_argument('--nivel', default=nivel)
    parser.add_argument('--entornos', type=int, default=numeroEntornos)
    parser.add_argument('--pasos', type=int, default=pasosTotales)
    parser.add_argument('--continuar', help='ruta de un modelo .zip para seguir entrenando')
    parser.add_argument('--epocas', type=int, default=epocas, help='épocas de PPO por cada actualización')
    parser.add_argument('--gamma', type=float, default=gamma, help='factor de descuento')
    parser.add_argument('--variante', help='nombre de un experimento; se guarda en experimentos/<nivel>/<variante>')
    parser.add_argument('--demo', help='demostración .npz para entrenar con currículo inverso')
    parser.add_argument('--exitoRetroceder', type=float, default=exitoParaRetroceder,
                        help='éxito en la frontera para que el arranque del currículo retroceda')
    parser.add_argument('--imitacion', type=int, default=0, metavar='LOTES',
                        help='lotes de clonación de comportamiento con las demos exitosas del nivel antes de cada '
                             'recolección (0 = sin imitación)')
    parser.add_argument('--semilla', type=int, default=semilla,
                        help='otra semilla da otros arranques y otra exploración; sirve para corridas paralelas')
    parser.add_argument('--fraccionInicial', type=float, default=1.0,
                        help='al continuar, fracción de la demo donde retomar el arranque del currículo')
    parser.add_argument('--guardarCada', type=int, default=guardarCada,
                        help='pasos entre checkpoints (se redondea a la evaluación, cada 100 mil); 100000 sirve para '
                             'el video de evolución')
    parser.add_argument('--escalaValor', type=float, default=1.0,
                        help='al continuar con otro gamma, multiplica la salida del crítico para llevarla a la escala '
                             'de los retornos nuevos')
    args = parser.parse_args()
    if not 0.0 <= args.fraccionInicial <= 1.0:
        parser.error('--fraccionInicial va de 0 a 1')
    if args.escalaValor != 1.0:
        # solo sirve una vez, al cambiar gamma: repetirlo al seguir una corrida con el mismo gamma rompe el critico
        if not args.continuar:
            parser.error('--escalaValor es solo para continuar un modelo')
        from stable_baselines3.common.save_util import load_from_zip_file
        gammaGuardado = load_from_zip_file(args.continuar, device='cpu')[0]['gamma']
        if abs(gammaGuardado - args.gamma) < 1e-9:
            parser.error(f'--escalaValor es solo para continuar un modelo con otro gamma (el modelo usa {gammaGuardado})')
    exitoParaRetroceder = args.exitoRetroceder
    semilla = args.semilla
    guardarCada = args.guardarCada
    nivel, numeroEntornos, pasosTotales, epocas, gamma = args.nivel, args.entornos, args.pasos, args.epocas, args.gamma
    tasaAprendizaje, klObjetivo = args.tasaAprendizaje, args.klObjetivo
    accionesDemo = [int(a) for a in np.load(args.demo)['acciones']] if args.demo else None

    # los experimentos van aparte para no reemplazar el modelo del nivel que usa la corrida completa
    carpeta = carpetaRaiz / 'experimentos' / nivel / args.variante if args.variante else carpetaModelos / nivel
    nombreRegistro = f'{nivel}_{args.variante}' if args.variante else nivel
    carpeta.mkdir(parents=True, exist_ok=True)
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Nivel {nivel}, {numeroEntornos} entornos, {pasosTotales:,} pasos, {epocas} épocas, gamma {gamma}, '
          f'dispositivo {dispositivo}' + (f', variante {args.variante}' if args.variante else '')
          + (f', currículo con {len(accionesDemo)} acciones de demo' if accionesDemo else ''), flush=True)

    vec = entornosEnParalelo([fabrica(nivel, accionesDemo, semilla + i) for i in range(numeroEntornos)])
    vec = VecMonitor(vec, info_keywords=('exito', 'xMax'))
    vec = VecFrameStack(vec, cuadrosApilados)

    if args.continuar:
        # sin custom_objects se usarian los hiperparametros guardados en el .zip y no los de este archivo
        # tensorboard_log tambien: el .zip guarda la ruta de la corrida original
        hiperparametros = dict(learning_rate=tasaAprendizaje, batch_size=tamanoLote, n_epochs=epocas, gamma=gamma,
                               gae_lambda=lambdaGae, ent_coef=coefEntropia, clip_range=rangoRecorte,
                               target_kl=klObjetivo, tensorboard_log=str(carpetaRegistros))
        modelo = PPO.load(args.continuar, env=vec, device=dispositivo, custom_objects=hiperparametros)
        # los episodios guardados en el .zip no deben contar para decidir si ya domina el nivel
        modelo.ep_info_buffer = None
        if args.escalaValor != 1.0:
            # el critico comparte la red convolucional con la politica; en 8-3, al subir gamma de 0.9 a 0.98 sin
            # escalarlo, la perdida del valor (~1200) dominaba los gradientes y en 10 mil pasos la politica se alejaba
            # 1.6 nats de la original y perdia la mitad de la entropia. con la salida x4.5 se alejaba 0.1 nats
            with torch.no_grad():
                modelo.policy.value_net.weight.mul_(args.escalaValor)
                modelo.policy.value_net.bias.mul_(args.escalaValor)
    else:
        modelo = PPO('CnnPolicy', vec, learning_rate=tasaAprendizaje, n_steps=pasosPorEntorno,
                     batch_size=tamanoLote, n_epochs=epocas, gamma=gamma, gae_lambda=lambdaGae,
                     ent_coef=coefEntropia, clip_range=rangoRecorte, target_kl=klObjetivo, seed=semilla,
                     tensorboard_log=str(carpetaRegistros), device=dispositivo, verbose=0)
    archivarCorridaAnterior(carpeta)
    configuracion = dict(nivel=nivel, variante=args.variante, entornos=numeroEntornos, epocas=epocas, gamma=gamma,
                         tasaAprendizaje=tasaAprendizaje, pasosPorEntorno=pasosPorEntorno, tamanoLote=tamanoLote,
                         lambdaGae=lambdaGae, coefEntropia=coefEntropia, rangoRecorte=rangoRecorte, klObjetivo=klObjetivo,
                         demo=args.demo, continuacionDe=args.continuar, fraccionInicial=args.fraccionInicial,
                         escalaValor=args.escalaValor, registroTensorboard=nombreRegistro,
                         inicio=time.strftime('%Y-%m-%d %H:%M'))
    imitacion = None
    if args.imitacion > 0:
        rutas = demosExitosas(nivel)
        observaciones, accionesImitacion = datosDeImitacion(nivel, rutas)
        imitacion = Imitacion(observaciones, accionesImitacion, args.imitacion)
        configuracion['imitacion'] = dict(demos=[r.name for r in rutas], lotesPorRonda=args.imitacion)
        print(f'Imitación con {len(rutas)} demos exitosas, {len(accionesImitacion)} pasos, '
              f'{args.imitacion} lotes por ronda', flush=True)
    (carpeta / 'configuracion.json').write_text(json.dumps(configuracion, indent=1), encoding='utf-8')

    curriculo = CurriculoInverso(args.fraccionInicial) if accionesDemo else None
    callbacks = [SeguimientoNivel(carpeta, curriculo)] + ([curriculo] if curriculo else []) + \
        ([imitacion] if imitacion else [])
    evitarSuspension(True)
    try:
        modelo.learn(total_timesteps=pasosTotales, callback=callbacks,
                     tb_log_name=f'{nombreRegistro}_continuacion' if args.continuar else nombreRegistro,
                     reset_num_timesteps=not args.continuar)
    finally:
        modelo.save(carpeta / 'final')
        vec.close()
        evitarSuspension(False)
    print('Entrenamiento terminado.', flush=True)


if __name__ == '__main__':
    main()
