import os, sys, json, time
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import numpy as np
import torch
from stable_baselines3 import PPO
from corridaCompleta import Controlador, muestrearConTemperatura, gym, JoypadSpace, COMPLEX_MOVEMENT, MarioPreprocesado

# primer hoyo de lava de 8-4: aislado pasa 100%, en la ruta 61-73% sin importar la fase. hipotesis: el marcador
# (puntos, monedas) o el generador del juego. condiciones: base, marcador tapado (filas 0-11 de la observacion en negro)
# y generador sorteado al empezar
# uso: hud84.py modelo semillas repeticiones
aqui = os.path.dirname(os.path.abspath(__file__))
modeloRuta, semillas, repeticiones = sys.argv[1], [int(s) for s in sys.argv[2].split(',')], int(sys.argv[3])
modelo = PPO.load(modeloRuta, device='cpu')
c = Controlador(determinista=False, dispositivo='cpu')
filasMarcador = 12


def primerTramo(env, nes, obs, semilla, tapar):
    torch.manual_seed(semilla)
    c.reiniciarPila(obs)
    vidas = nes._life
    for paso in range(400):
        o = c.observacion()
        if tapar:
            o = o.copy()
            o[:, :filasMarcador] = 0
        a = int(muestrearConTemperatura(modelo, o, 1.0)[0])
        obs, _, t, tr, info = env.step(a)
        if nes._x_position >= 400:
            return 1
        if nes._life != vidas or t or tr:
            return 0
        c.pila.append(obs)
    return 0


def condiciones(env, nes, etiqueta, base):
    obs = None
    for _ in range(10):
        obs, _, t, tr, info = env.step(0)
    estado = nes.dump_state()
    res = {}
    gen = np.random.default_rng(base)
    for cond in ('base', 'marcadorTapado', 'generadorSorteado'):
        e = 0
        for r in range(repeticiones):
            nes.load_state(estado)
            if cond == 'generadorSorteado':
                for k in range(7):
                    nes.ram[0x7A7 + k] = int(gen.integers(1, 256))
            e += primerTramo(env, nes, obs, base + r, cond == 'marcadorTapado')
        res[cond] = e
    print(etiqueta, json.dumps(res), 'de', repeticiones, flush=True)
    return res


inicio = time.time()
aislado = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-8-4-v0'), COMPLEX_MOVEMENT))
for v in range(2):
    aislado.reset()
    condiciones(aislado, aislado.unwrapped, f'aislado{v}', 9000 + 50 * v)
env, nes = c.env, c.nes
for semilla in semillas:
    d = torch.load(os.path.join(aqui, 'entradas', f'semilla{semilla}.pt'), weights_only=False)
    al = set(d['alineaciones'])
    env.reset()
    for paso, a in enumerate(d['acciones']):
        env.step(a)
        if paso in al:
            nes._frame_advance(0)
    condiciones(env, nes, f's{semilla}', 100 * semilla)
print(f'{time.time() - inicio:.0f} s', flush=True)
