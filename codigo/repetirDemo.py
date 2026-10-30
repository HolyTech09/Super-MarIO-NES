import argparse
import hashlib
import json
from pathlib import Path

import imageio
import numpy as np

from entorno import crearEntorno, cuadrosPorAccion

# parametros de la repeticion
escalaVideo = 3

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaVideos = carpetaRaiz / 'videos'


def repetir(rutaDemo, rutaVideo=None):
    datos = np.load(rutaDemo)
    meta = json.loads(str(datos['meta']))
    if meta['cuadrosPorAccion'] != cuadrosPorAccion:
        raise ValueError(f"La demostración se grabó con {meta['cuadrosPorAccion']} cuadros por acción y "
                         f"entorno.py ahora usa {cuadrosPorAccion}; no se puede repetir igual.")
    env = crearEntorno(meta['nivel'], limiteSinAvance=0)
    nes = env.unwrapped
    escritor = None
    if rutaVideo:
        cuadros = []
        env.env.mostrarCuadro = lambda: cuadros.append(nes.screen.copy())
        escritor = imageio.get_writer(rutaVideo, fps=60, codec='libx264', quality=8, macro_block_size=1)
    env.reset()
    xs = []
    info = {}
    for paso, accion in enumerate(datos['acciones']):
        _, _, terminado, truncado, info = env.step(int(accion))
        xs.append(info['x_pos'])
        if escritor:
            for cuadro in cuadros:
                escritor.append_data(np.repeat(np.repeat(cuadro, escalaVideo, axis=0), escalaVideo, axis=1))
            cuadros.clear()
        if (terminado or truncado) and paso != len(datos['acciones']) - 1:
            break
    if escritor:
        escritor.close()
    ramFinal = hashlib.sha256(nes.ram.tobytes()).hexdigest()
    env.close()
    coincide = (ramFinal == meta['ramFinal'] and len(xs) == len(datos['x'])
                and np.array_equal(np.array(xs), datos['x'])
                and bool(info.get('exito', 0.0)) == meta['exito'])
    return coincide, meta, info


def main():
    parser = argparse.ArgumentParser(description='Repite una demostración grabada y comprueba que sale idéntica.')
    parser.add_argument('demo', help='archivo .npz de demostraciones/<nivel>/')
    parser.add_argument('--video', action='store_true', help='guarda la repetición en videos/')
    args = parser.parse_args()
    rutaVideo = None
    if args.video:
        carpetaVideos.mkdir(exist_ok=True)
        rutaVideo = carpetaVideos / f'demo_{Path(args.demo).stem}.mp4'
    coincide, meta, info = repetir(args.demo, rutaVideo)
    print(f"Nivel {meta['nivel']}, {meta['pasos']} pasos, {'éxito' if meta['exito'] else 'fallo'} al grabar.")
    print('La repetición es idéntica a la partida grabada.' if coincide else
          'La repetición NO coincide con la partida grabada.')
    if rutaVideo:
        print(f'Video guardado en {rutaVideo}')


if __name__ == '__main__':
    main()
