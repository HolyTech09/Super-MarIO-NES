import os, sys, json
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import numpy as np
from corridaCompleta import gym, JoypadSpace, COMPLEX_MOVEMENT, MarioPreprocesado

# direcciones de ram que difieren entre el inicio aislado de 8-4 y las entradas de la ruta (tras 10 pasos sin accion)
archivo = os.path.join(r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA',
                       'demostraciones', '8-4', 'entradasRuta.json')
entradas = json.load(open(archivo, encoding='utf-8'))['entradas']
semillas = [int(s) for s in sys.argv[1].split(',')]
aislado = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-8-4-v0'), COMPLEX_MOVEMENT))
aislado.reset()
for _ in range(10):
    aislado.step(0)
ramA = aislado.unwrapped.ram.copy()
completo = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-v0'), COMPLEX_MOVEMENT))
nes = completo.unwrapped
difs = []
for entrada in entradas:
    if entrada['semilla'] not in semillas:
        continue
    al = set(entrada['alineaciones'])
    completo.reset()
    for paso, a in enumerate(entrada['acciones']):
        completo.step(a)
        if paso in al:
            nes._frame_advance(0)
    for _ in range(10):
        completo.step(0)
    ramB = nes.ram.copy()
    d = {hex(i): (int(ramA[i]), int(ramB[i])) for i in np.nonzero(ramA != ramB)[0] if i < 0x800}
    difs.append(set(d))
    print('semilla', entrada['semilla'], len(d), 'diferencias', flush=True)
    print('  ', d, flush=True)
comunes = set.intersection(*difs) if difs else set()
print('en todas las semillas:', sorted(comunes, key=lambda h: int(h, 16)))
