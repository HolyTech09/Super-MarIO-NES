import os, sys, glob, json, time, argparse
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import torch
from stable_baselines3 import PPO
import corridaCompleta
from corridaCompleta import Controlador, muestrearConTemperatura

# repite la entrada a 8-4 de cada semilla guardada por juntarEntradas.py y sigue el ciclo de corridaCompleta.jugar solo
# en 8-4 (alineacion, muertes y reapariciones) con el modelo dado. con el mismo modelo en finales/8-4.zip, la misma
# temperatura y la misma paridad, corridaCompleta.py --estocastica --semilla N debe dar lo mismo
p = argparse.ArgumentParser()
p.add_argument('modelo')
p.add_argument('--temperatura', type=float, default=1.0)
p.add_argument('--paridad', type=int, default=1)
p.add_argument('--semillas', help='lista separada por comas; por omision todas las guardadas')
p.add_argument('--etiqueta', default='')
a = p.parse_args()
aqui = os.path.dirname(os.path.abspath(__file__))
c = Controlador(determinista=False, dispositivo='cpu')
nes = c.nes
modelo = PPO.load(a.modelo, device='cpu')
rutas = sorted(glob.glob(os.path.join(aqui, 'entradas', 'semilla*.pt')), key=lambda r: int(r.split('semilla')[-1][:-3]))
if a.semillas:
    quiero = {int(s) for s in a.semillas.split(',')}
    rutas = [r for r in rutas if int(r.split('semilla')[-1][:-3]) in quiero]
ganadas = 0
inicio = time.time()
for ruta in rutas:
    semilla = int(ruta.split('semilla')[-1][:-3])
    d = torch.load(ruta, weights_only=False)
    alineaciones = set(d['alineaciones'])
    obs, info = c.env.reset()
    for paso, accion in enumerate(d['acciones']):
        obs, _, terminado, truncado, info = c.env.step(accion)
        if paso in alineaciones:
            nes._frame_advance(0)
    nivel, vidas = c.nivelYVidas()
    assert nivel == '8-4', (semilla, nivel)
    torch.set_rng_state(d['rng'])
    c.reiniciarPila(obs)
    alineacion = c.nuevaAlineacion()
    muertes = []
    resultado = 'limite'
    for paso in range(20000):
        if alineacion is not None:
            accion = 0
        else:
            accion = int(muestrearConTemperatura(modelo, c.observacion(), a.temperatura)[0])
        xAntes = nes._x_position
        obs, _, terminado, truncado, info = c.env.step(accion)
        if alineacion is not None and c.avanzarAlineacion(alineacion):
            contrarias = alineacion['pares'] if a.paridad == 1 else \
                corridaCompleta.pasosParaAlinear - alineacion['pares']
            if 2 * contrarias > corridaCompleta.pasosParaAlinear:
                nes._frame_advance(0)
            alineacion = None
        nivelNuevo, vidasNuevas = c.nivelYVidas()
        if vidasNuevas != vidas:
            muertes.append(int(xAntes))
        if nivelNuevo != nivel or vidasNuevas != vidas:
            c.reiniciarPila(obs)
            alineacion = c.nuevaAlineacion()
        else:
            c.pila.append(obs)
        if info.get('is_world_over') and nivel == '8-4':
            resultado = 'Peach rescatada'
            break
        if terminado or truncado:
            resultado = 'game over'
            break
        nivel, vidas = nivelNuevo, vidasNuevas
    ganadas += resultado == 'Peach rescatada'
    fila = dict(semilla=semilla, vidasAlEntrar=d['vidas'] + 1, resultado=resultado, muertes=muertes,
                modelo=a.modelo, temperatura=a.temperatura, paridad=a.paridad)
    print(json.dumps(fila), flush=True)
    with open(os.path.join(aqui, f'pruebas84{a.etiqueta}.jsonl'), 'a') as f:
        f.write(json.dumps(fila) + '\n')
print(f'RESUMEN {a.modelo} T={a.temperatura} paridad={a.paridad}: {ganadas}/{len(rutas)} semillas ganan '
      f'({time.time() - inicio:.0f} s)', flush=True)
