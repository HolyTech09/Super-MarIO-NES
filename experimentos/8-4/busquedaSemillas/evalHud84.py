import os, sys, json, time, collections
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import numpy as np
import torch
from stable_baselines3 import PPO
import corridaCompleta
from corridaCompleta import Controlador, muestrearConTemperatura, gym, JoypadSpace, COMPLEX_MOVEMENT, MarioPreprocesado

# 8-4 desde las entradas de la ruta con el marcador normalizado al del nivel aislado en la observacion. condiciones:
# base; puntosMonedas (columnas 0-127 del marcador); todoMenosTiempo (columnas 0-199); todo (filas 0-31 completas,
# el tiempo queda fijo). una vida por intento
# uso: evalHud84.py repeticiones modelo condicion1 [condicion2 ...]
aqui = os.path.dirname(os.path.abspath(__file__))
repeticiones, rutaModelo, condiciones = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
columnasPorCondicion = {'base': 0, 'puntosMonedas': 128, 'todoMenosTiempo': 200, 'todo': 256}
filas = 32
archivo = os.path.join(r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA',
                       'demostraciones', '8-4', 'entradasRuta.json')
entradas = json.load(open(archivo, encoding='utf-8'))['entradas']
modelo = PPO.load(rutaModelo, device='cpu')
c = Controlador(determinista=False, dispositivo='cpu')
env, nes = c.env, c.nes
aislado = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-8-4-v0'), COMPLEX_MOVEMENT))
aislado.reset()
for _ in range(10):
    aislado.step(0)
marcadorAislado = np.maximum(aislado.penultimo, aislado.ultimo)[:filas].copy()
inicio = time.time()
estados = []
for entrada in entradas:
    al = set(entrada['alineaciones'])
    env.reset()
    for paso, a in enumerate(entrada['acciones']):
        env.step(a)
        if paso in al:
            nes._frame_advance(0)
    estados.append((entrada['semilla'], nes.dump_state()))
print(f'{len(estados)} entradas en {time.time() - inicio:.0f} s', flush=True)


def observar(columnas):
    imagen = np.maximum(env.penultimo, env.ultimo)
    if columnas:
        imagen = imagen.copy()
        imagen[:filas, :columnas] = marcadorAislado[:, :columnas]
    return env.reducir(imagen)


def intento(estado, semilla, columnas):
    nes.load_state(estado)
    obs, _, _, _, _ = env.step(0)
    torch.manual_seed(semilla)
    c.reiniciarPila(observar(columnas))
    alineacion = c.nuevaAlineacion()
    vidas = nes._life
    hitos = set()
    area, x = (101, 3), 40
    for paso in range(4000):
        if alineacion is not None:
            accion = 0
        else:
            accion = int(muestrearConTemperatura(modelo, c.observacion(), 1.0)[0])
        areaAntes = (int(nes.ram[0x750]), int(nes.ram[0x74E]))
        xAntes = int(nes._x_position)
        obs, _, t, tr, info = env.step(accion)
        if alineacion is not None and c.avanzarAlineacion(alineacion):
            if 2 * alineacion['pares'] > corridaCompleta.pasosParaAlinear:
                nes._frame_advance(0)
            alineacion = None
        area = (int(nes.ram[0x750]), int(nes.ram[0x74E]))
        x = int(nes._x_position)
        if area == (101, 3) and x >= 400:
            hitos.add('hoyo')
        if area == (2, 3):
            hitos.add('tubo')
        if area == (2, 0):
            hitos.add('agua')
        if area == (101, 0):
            hitos.add('agua2')
        if area == (229, 3) and x >= 4000:
            hitos.add('bowser')
        if info.get('is_world_over') or (nes._world, nes._stage) != (8, 4):
            return hitos | {'gana'}, None
        if nes._life != vidas or t or tr:
            return hitos, f'{areaAntes} x{xAntes // 100 * 100}'
        c.pila.append(observar(columnas))
    return hitos | {'tope'}, 'tope'


orden = ['hoyo', 'tubo', 'agua', 'agua2', 'bowser', 'gana']
for condicion in condiciones:
    columnas = columnasPorCondicion[condicion]
    t0 = time.time()
    cuenta, fallas, ganadoras, n = collections.Counter(), collections.Counter(), [], 0
    for semilla, estado in estados:
        for r in range(repeticiones):
            hitos, falla = intento(estado, 1000 * semilla + r, columnas)
            n += 1
            cuenta.update(hitos)
            if falla is None:
                ganadoras.append((semilla, r))
            else:
                fallas[falla] += 1
    fila = dict(modelo=rutaModelo, condicion=condicion, intentos=n, **{h: cuenta[h] for h in orden},
                ganadoras=ganadoras, fallas=dict(fallas.most_common(8)), segundos=round(time.time() - t0))
    print(json.dumps(fila), flush=True)
    with open(os.path.join(aqui, 'evalHud84.jsonl'), 'a') as f:
        f.write(json.dumps(fila) + '\n')
