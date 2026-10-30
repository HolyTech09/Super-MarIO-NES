import sys
import time
from entorno import crearEntorno
from procesosLigeros import entornosEnParalelo

# los procesos de entorno vuelven a ejecutar este archivo como __mp_main__ y no necesitan sb3 ni torch
if __name__ != '__mp_main__':
    from stable_baselines3.common.vec_env import DummyVecEnv

# parametros de la medicion
nivel = '1-1'
cantidadesDeEntornos = [1, 4, 8, 12, 16, 24, 32]
pasosPorEntorno = 1000


def fabrica(nivelEntorno):
    return lambda: crearEntorno(nivelEntorno)


def medir(cantidad):
    if cantidad == 1:
        vec = DummyVecEnv([fabrica(nivel)])
    else:
        vec = entornosEnParalelo([fabrica(nivel) for _ in range(cantidad)])
    vec.reset()
    # unos pasos de calentamiento para no medir el arranque de los procesos
    for _ in range(20):
        vec.step([vec.action_space.sample() for _ in range(cantidad)])
    inicio = time.perf_counter()
    for _ in range(pasosPorEntorno):
        vec.step([vec.action_space.sample() for _ in range(cantidad)])
    duracion = time.perf_counter() - inicio
    vec.close()
    return cantidad * pasosPorEntorno / duracion


if __name__ == '__main__':
    if len(sys.argv) > 1:
        cantidadesDeEntornos = [int(x) for x in sys.argv[1:]]
    print(f'Nivel {nivel}, agente aleatorio, {pasosPorEntorno} pasos por entorno')
    print('Cada paso del agente equivale a 4 cuadros del emulador.')
    for cantidad in cantidadesDeEntornos:
        pasosPorSegundo = medir(cantidad)
        print(f'{cantidad:>3} entornos: {pasosPorSegundo:8.0f} pasos/s del agente '
              f'({pasosPorSegundo * 4:8.0f} cuadros/s)', flush=True)
