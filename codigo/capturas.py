import argparse
from collections import deque
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO

from entorno import crearEntorno

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# parametros de las capturas
ruta = ['1-1', '1-2', '4-1', '4-2', '8-1', '8-2', '8-3', '8-4']
capturasPorNivel = 6
escala = 3
intentosMaximos = 15
semilla = 0
cuadrosApilados = 4
# mientras 8-4 no gane desde el inicio se juega desde una foto de la demo (la salida del agua) hasta el hacha
fotoInicioPorNivel = {'8-4': 140}
demoPorNivel = {'8-4': '20261023_113955_exito.npz'}
# las pantallas negras de transicion (warp, cambio de mundo) no sirven como captura
brilloMinimo = 20
nombresAcciones = ['nada', 'der', 'der+A', 'der+B', 'der+A+B', 'A', 'izq', 'izq+A', 'izq+B', 'izq+A+B', 'abajo',
                   'arriba']

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaModelos = carpetaRaiz / 'modelos'
carpetaDemos = carpetaRaiz / 'demostraciones'
carpetaCapturas = carpetaRaiz / 'documentacion' / 'capturas'


def rutaModelo(nivel):
    final = carpetaModelos / 'finales' / f'{nivel}.zip'
    if final.exists():
        return final
    # sin modelo final (8-4) se usa el checkpoint mas reciente
    return max((carpetaModelos / nivel).glob('pasos_*.zip'), key=lambda r: int(r.stem.split('_')[1]))


def jugarPartida(modelo, nivel, intento):
    """Partida estocastica; regresa si gano, la pantalla de cada paso y la pila de cuadros que vio la red."""
    torch.manual_seed(semilla + intento)
    foto = fotoInicioPorNivel.get(nivel)
    if foto is None:
        env = crearEntorno(nivel, esperaInicial=True, semilla=semilla + intento)
        obs, info = env.reset()
    else:
        acciones = np.load(carpetaDemos / nivel / demoPorNivel[nivel])['acciones']
        env = crearEntorno(nivel, accionesDemo=acciones, semilla=semilla + intento, entradasRuta=False)
        env.reset()
        obs, info = env.env.reiniciarDesde(env.fotos[foto])
    nes = env.unwrapped
    # como VecFrameStack al entrenar: la pila empieza con ceros
    pila = deque([np.zeros_like(obs)] * (cuadrosApilados - 1) + [obs], maxlen=cuadrosApilados)
    pantallas, pilas = [nes.screen.copy()], []
    while True:
        observacion = np.concatenate(list(pila), axis=2)[None]
        pilas.append(observacion)
        accion, _ = modelo.predict(observacion, deterministic=False)
        obs, _, terminado, truncado, info = env.step(int(accion[0]))
        pila.append(obs)
        pantallas.append(nes.screen.copy())
        if terminado or truncado:
            env.close()
            return bool(info.get('exito')), pantallas, pilas


def elegirMomentos(pantallas):
    # repartidas a lo largo de la partida; la ultima es la ultima pantalla que no sea negra (bandera, hacha o warp)
    ultima = next(i for i in range(len(pantallas) - 1, -1, -1) if pantallas[i].mean() > brilloMinimo)
    return [int(round(i)) for i in np.linspace(0, ultima, capturasPorNivel)]


def guardarPantalla(pantalla, ruta):
    alto, ancho = pantalla.shape[:2]
    Image.fromarray(pantalla).resize((ancho * escala, alto * escala), Image.NEAREST).save(ruta)


def vistaDeLaRed(modelo, pantalla, observacion, ruta):
    """Lo que ve la red en un paso: la pantalla, los 4 cuadros de 84x84 en gris y la probabilidad de cada accion."""
    politica = modelo.policy
    tensor = politica.obs_to_tensor(observacion)[0]
    with torch.no_grad():
        probabilidades = politica.get_distribution(tensor).distribution.probs[0].cpu().numpy()
        valor = float(politica.predict_values(tensor)[0, 0])
    figura = plt.figure(figsize=(13, 7))
    rejilla = figura.add_gridspec(2, 4, height_ratios=[2.2, 1])
    ejePantalla = figura.add_subplot(rejilla[0, :2])
    ejePantalla.imshow(pantalla)
    ejePantalla.set_title('Pantalla del NES (256 x 240)')
    ejePantalla.axis('off')
    ejeAcciones = figura.add_subplot(rejilla[0, 2:])
    ejeAcciones.barh(nombresAcciones, probabilidades, color='tab:blue')
    ejeAcciones.invert_yaxis()
    ejeAcciones.set_xlim(0, 1)
    ejeAcciones.set_xlabel('probabilidad')
    ejeAcciones.set_title(f'Política: probabilidad de cada acción (valor estimado {valor:.1f})')
    for k in range(cuadrosApilados):
        eje = figura.add_subplot(rejilla[1, k])
        eje.imshow(observacion[0, :, :, k], cmap='gray', vmin=0, vmax=255)
        eje.set_title(f'cuadro t{k - cuadrosApilados + 1}' if k < cuadrosApilados - 1 else 'cuadro t')
        eje.axis('off')
    figura.suptitle('Entrada de la red: 4 cuadros de 84 x 84 en gris')
    figura.tight_layout()
    figura.savefig(ruta, dpi=120)
    plt.close(figura)


def mosaico(representativas, ruta):
    figura, ejes = plt.subplots(2, 4, figsize=(16, 8))
    for eje, (nivel, pantalla) in zip(ejes.flat, representativas):
        eje.imshow(pantalla)
        nota = ' (desde la demo)' if nivel in fotoInicioPorNivel else ''
        eje.set_title(f'{nivel}{nota}')
        eje.axis('off')
    for eje in list(ejes.flat)[len(representativas):]:
        eje.axis('off')
    figura.tight_layout()
    figura.savefig(ruta, dpi=110)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description='Juega cada nivel con su modelo y guarda capturas para la '
                                                 'documentación.')
    parser.add_argument('niveles', nargs='*', default=ruta)
    args = parser.parse_args()
    torch.set_num_threads(2)
    carpetaCapturas.mkdir(parents=True, exist_ok=True)
    representativas = []
    for nivel in args.niveles:
        rutaDelModelo = rutaModelo(nivel)
        modelo = PPO.load(rutaDelModelo, device='cpu')
        for intento in range(intentosMaximos):
            gano, pantallas, pilas = jugarPartida(modelo, nivel, intento)
            if gano:
                break
        momentos = elegirMomentos(pantallas)
        for k, i in enumerate(momentos, 1):
            guardarPantalla(pantallas[i], carpetaCapturas / f'{nivel}_{k}.png')
        representativas.append((nivel, pantallas[momentos[len(momentos) // 2]]))
        if nivel == '1-1':
            paso = momentos[2]
            vistaDeLaRed(modelo, pantallas[paso], pilas[min(paso, len(pilas) - 1)],
                         carpetaCapturas / 'vista_de_la_red.png')
        print(f"{nivel}: {'ganó' if gano else 'no ganó'} en el intento {intento + 1} (semilla {semilla + intento}), "
              f'{len(pilas)} pasos, modelo {rutaDelModelo.relative_to(carpetaModelos)}', flush=True)
    if len(representativas) > 1:
        mosaico(representativas, carpetaCapturas / 'ruta_mosaico.png')
    print(f'Capturas en {carpetaCapturas}')


if __name__ == '__main__':
    main()
