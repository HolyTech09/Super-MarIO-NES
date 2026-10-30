import os, sys, json
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import numpy as np
import torch
from stable_baselines3 import PPO
from corridaCompleta import Controlador, muestrearConTemperatura, gym, JoypadSpace, COMPLEX_MOVEMENT, MarioPreprocesado

# solo diagnostico: en el inicio aislado de 8-4 se ponen valores de ram de la entrada de la ruta (semilla 5) por grupos
# y se mide el primer tramo (x >= 400) y hasta (2, 3). el juego de la exposicion no se toca
# uso: ramPoke.py modelo repeticiones
modelo = PPO.load(sys.argv[1], device='cpu')
repeticiones = int(sys.argv[2])
c = Controlador(determinista=False, dispositivo='cpu')
ruta = {0x77F: 3, 0x787: 0, 0x7A0: 0, 0x751: 8, 0x75D: 0, 0x776: 0, 0x6D4: 5, 0x6E0: 0, 0x75A: 1, 0x75E: 34}
for i, v in zip(range(0x6E5, 0x6FC), [48, 72, 96, 120, 144, 168, 192, 216, 232, None, 248, 252, 40, 44, 144, 152, 160, 168,
                                      176, 184, 192, 200, 208]):
    if v is not None:
        ruta[i] = v
grupos = {
    'base': [],
    'temporizadores': [0x77F, 0x787, 0x7A0],
    'banderas': [0x751, 0x75D, 0x776, 0x6D4, 0x6E0, 0x75A, 0x75E],
    'sprites': list(range(0x6E5, 0x6FC)),
    'todo': list(ruta),
}
env = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-8-4-v0'), COMPLEX_MOVEMENT))
nes = env.unwrapped
env.reset()
obs = None
for _ in range(10):
    obs, _, _, _, _ = env.step(0)
estado = nes.dump_state()
for nombre, direcciones in grupos.items():
    hoyo = tubo = 0
    for r in range(repeticiones):
        nes.load_state(estado)
        for d in direcciones:
            if d in ruta:
                nes.ram[d] = ruta[d]
        torch.manual_seed(7000 + r)
        c.reiniciarPila(obs)
        vidas = nes._life
        paso = False
        for k in range(1500):
            a = int(muestrearConTemperatura(modelo, c.observacion(), 1.0)[0])
            o, _, t, tr, info = env.step(a)
            area = (int(nes.ram[0x750]), int(nes.ram[0x74E]))
            if area == (101, 3) and nes._x_position >= 400:
                paso = True
            if area == (2, 3):
                tubo += 1
                break
            if nes._life != vidas or t or tr:
                break
            c.pila.append(o)
        hoyo += paso
    print(f'{nombre:15s} primer hoyo {hoyo}/{repeticiones}  llega a (2,3) {tubo}/{repeticiones}', flush=True)
