import argparse
from pathlib import Path

import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from entorno import crearEntorno

# parametros de la evaluacion
nivel = '1-1'
episodios = 20
cuadrosApilados = 4
escalaVideo = 3

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaVideos = carpetaRaiz / 'videos'


def jugar(modelo, nivelEntorno, determinista, rutaVideo=None):
    vec = VecFrameStack(DummyVecEnv([lambda: crearEntorno(nivelEntorno)]), cuadrosApilados)
    obs = vec.reset()
    nes = vec.envs[0].unwrapped
    escritor = None
    if rutaVideo:
        # cada paso del agente son 4 cuadros, asi que el video va a 15 cuadros por segundo
        escritor = imageio.get_writer(rutaVideo, fps=15, codec='libx264', quality=8, macro_block_size=1)
    while True:
        if escritor:
            # la pantalla del emulador es una vista que se sobrescribe, se copia antes de guardarla
            cuadro = np.repeat(np.repeat(nes.screen.copy(), escalaVideo, axis=0), escalaVideo, axis=1)
            escritor.append_data(cuadro)
        accion, _ = modelo.predict(obs, deterministic=determinista)
        obs, _, hecho, infos = vec.step(accion)
        if hecho[0]:
            if escritor:
                escritor.close()
            vec.close()
            return infos[0]


def main():
    parser = argparse.ArgumentParser(description='Evalúa un modelo entrenado y graba un video de su partida.')
    parser.add_argument('modelo', help='ruta del modelo .zip')
    parser.add_argument('--nivel', default=nivel)
    parser.add_argument('--episodios', type=int, default=episodios)
    parser.add_argument('--sin-video', action='store_true')
    args = parser.parse_args()

    modelo = PPO.load(args.modelo, device='cpu')
    rutaVideo = None
    if not args.sin_video:
        carpetaVideos.mkdir(exist_ok=True)
        rutaVideo = carpetaVideos / f'{args.nivel}_{Path(args.modelo).stem}.mp4'

    # el emulador es determinista: con la politica determinista basta una partida
    info = jugar(modelo, args.nivel, True, rutaVideo)
    print(f"Determinista: {'completó el nivel' if info['exito'] else 'no completó el nivel'} "
          f"(x máxima {info['xMax']:.0f})")
    if rutaVideo:
        print(f'Video guardado en {rutaVideo}')

    exitos = []
    for i in range(args.episodios):
        exitos.append(jugar(modelo, args.nivel, False)['exito'])
    print(f'Estocástica: {int(sum(exitos))} de {args.episodios} episodios completados '
          f'({np.mean(exitos):.0%})')


if __name__ == '__main__':
    main()
