import argparse

import numpy as np

from evaluarVersiones import jugarEpisodios
import evaluarVersiones

# los procesos de entorno vuelven a ejecutar este archivo como __mp_main__ y no necesitan torch
if __name__ != '__mp_main__':
    import torch
    from stable_baselines3 import PPO

# parametros de la comparacion
partidas = 48
entornosParalelos = 4
semilla = 0


def main():
    parser = argparse.ArgumentParser(description='Compara modelos .zip de un nivel con partidas estocásticas desde '
                                                 'el inicio real, sin tocar las tablas de versiones.')
    parser.add_argument('nivel')
    parser.add_argument('modelos', nargs='+')
    parser.add_argument('--partidas', type=int, default=partidas)
    parser.add_argument('--temperaturas', type=float, nargs='+', default=[1.0],
                        help='juega cada modelo con cada temperatura (logits / temperatura); 1 es la política tal cual')
    args = parser.parse_args()
    evaluarVersiones.entornosParalelos = entornosParalelos
    for ruta in args.modelos:
        modelo = PPO.load(ruta, device='cpu')
        for temperatura in args.temperaturas:
            # PPO.load vuelve a fijar la semilla de torch; se fija despues
            torch.manual_seed(semilla)
            filas = jugarEpisodios(modelo, args.nivel, args.partidas, determinista=False, temperatura=temperatura)
            exito = np.mean([f['exito'] for f in filas])
            textoTemperatura = f', temperatura {temperatura}' if len(args.temperaturas) > 1 or temperatura != 1.0 else ''
            print(f'{ruta}: {exito:.0%} de éxito en {len(filas)} partidas ({modelo.num_timesteps / 1e6:.1f} M pasos'
                  f'{textoTemperatura})', flush=True)


if __name__ == '__main__':
    main()
