import os, sys, json, time, collections
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import torch
from stable_baselines3 import PPO
import corridaCompleta
from corridaCompleta import Controlador, muestrearConTemperatura

# evalua modelos de 8-4 en las condiciones de la ruta: desde las 25 entradas reales (repetidas una vez y guardadas en
# memoria), con la alineacion de corridaCompleta, una vida por intento. reporta hasta donde llega cada intento
# uso: evalRuta84.py repeticiones temperatura modelo1 [modelo2 ...]
aqui = os.path.dirname(os.path.abspath(__file__))
repeticiones, temperatura, modelos = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]
archivo = os.path.join(r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA',
                       'demostraciones', '8-4', 'entradasRuta.json')
import glob
entradas = []
for a in sorted(glob.glob(os.path.join(aqui, 'entradas', 'semilla*.pt')), key=lambda a: int(a.split('semilla')[-1][:-3])):
    sem = int(a.split('semilla')[-1][:-3])
    if int(os.environ['SEMILLA_MIN']) <= sem <= int(os.environ['SEMILLA_MAX']):
        d = torch.load(a, weights_only=False)
        entradas.append(dict(semilla=sem, acciones=d['acciones'], alineaciones=d['alineaciones']))
entradas = entradas[:int(os.environ.get('MAX_ENTRADAS', '999'))]
c = Controlador(determinista=False, dispositivo='cpu')
env, nes = c.env, c.nes
inicio = time.time()
estados = []
for entrada in entradas:
    al = set(entrada['alineaciones'])
    env.reset()
    obs = None
    for paso, a in enumerate(entrada['acciones']):
        obs, _, _, _, _ = env.step(a)
        if paso in al:
            nes._frame_advance(0)
    estados.append((entrada['semilla'], nes.dump_state(), obs))
print(f'{len(estados)} entradas repetidas en {time.time() - inicio:.0f} s', flush=True)


def intento(modelo, estado, obs, semilla):
    nes.load_state(estado)
    torch.manual_seed(semilla)
    c.reiniciarPila(obs)
    alineacion = c.nuevaAlineacion()
    vidas = nes._life
    hitos = set()
    for paso in range(4000):
        if alineacion is not None:
            accion = 0
        else:
            accion = int(muestrearConTemperatura(modelo, c.observacion(), temperatura)[0])
        obs, _, t, tr, info = env.step(accion)
        if alineacion is not None and c.avanzarAlineacion(alineacion):
            contrarias = alineacion['pares']
            if 2 * contrarias > corridaCompleta.pasosParaAlinear:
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
            return hitos | {'gana'}, area, x
        if nes._life != vidas or t or tr:
            return hitos, area, x
        c.pila.append(obs)
    return hitos | {'tope'}, area, x


orden = ['hoyo', 'tubo', 'agua', 'agua2', 'bowser', 'gana']
for ruta in modelos:
    modelo = PPO.load(ruta, device='cpu')
    t0 = time.time()
    cuenta = collections.Counter()
    finales = collections.Counter()
    ganadoras = []
    n = 0
    for semilla, estado, obs in estados:
        for r in range(repeticiones):
            hitos, area, x = intento(modelo, estado, obs, 1000 * semilla + r)
            n += 1
            cuenta.update(hitos)
            if 'gana' in hitos:
                ganadoras.append((semilla, r))
            else:
                finales[f'{area} x{x // 100 * 100}'] += 1
    fila = dict(modelo=ruta, temperatura=temperatura, intentos=n, **{h: cuenta[h] for h in orden},
                ganadoras=ganadoras, fallas=dict(finales.most_common(8)), segundos=round(time.time() - t0))
    print(json.dumps(fila), flush=True)
    with open(os.path.join(aqui, 'evalRuta84b.jsonl'), 'a') as f:
        f.write(json.dumps(fila) + '\n')

