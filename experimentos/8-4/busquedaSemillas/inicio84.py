import os, sys, json
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO
import corridaCompleta
from corridaCompleta import Controlador, muestrearConTemperatura

# por que muere en x ~ 142 al entrar a 8-4 en la ruta: compara el estado al empezar a decidir (tras la alineacion) en
# la ruta y en el nivel aislado, y guarda tiras de cuadros de las muertes tempranas
# uso: inicio84.py modelo semilla[,semilla...] repeticiones
aqui = os.path.dirname(os.path.abspath(__file__))
modeloRuta, semillas, repeticiones = sys.argv[1], [int(s) for s in sys.argv[2].split(',')], int(sys.argv[3])
c = Controlador(determinista=False, dispositivo='cpu')
nes = c.nes
modelo = PPO.load(modeloRuta, device='cpu')
nombres = ['.', 'R', 'RA', 'RB', 'RAB', 'A', 'L', 'LA', 'LB', 'LAB', 'D', 'U']


def resumenRam():
    ram = nes.ram
    enemigos = []
    for i in range(5):
        if ram[0x0F + i]:
            enemigos.append((hex(int(ram[0x16 + i])), int(ram[0x6E + i]) * 256 + int(ram[0x87 + i]), 255 - int(ram[0xCF + i])))
    return dict(x=int(nes._x_position), y=int(nes._y_position), poder=int(ram[0x756]), estadoJugador=int(ram[0x0E]),
                cuadro=int(ram[0x09]), musica=int(ram[0x7B4]), reloj=(int(ram[0x7F8]), int(ram[0x7F9]), int(ram[0x7FA])),
                enemigos=enemigos)


def jugarHastaMorir(etiqueta, paridad):
    alineacion = c.nuevaAlineacion()
    pasosAlineacion = 0
    obs = None
    while alineacion is not None:
        obs, _, t, tr, info = c.env.step(0)
        pasosAlineacion += 1
        if c.avanzarAlineacion(alineacion):
            contrarias = alineacion['pares'] if paridad == 1 else corridaCompleta.pasosParaAlinear - alineacion['pares']
            extra = 2 * contrarias > corridaCompleta.pasosParaAlinear
            if extra:
                nes._frame_advance(0)
            alineacion = None
    c.reiniciarPila(obs)
    inicio = resumenRam()
    vidas = nes._life
    cuadros, traza = [], []
    for paso in range(1500):
        a = int(muestrearConTemperatura(modelo, c.observacion(), 1.0)[0])
        traza.append((int(nes._x_position), int(nes._y_position), nombres[a]))
        obs, _, t, tr, info = c.env.step(a)
        cuadros.append(nes.screen.copy())
        if nes._life != vidas or t or tr or c.nivelYVidas()[0] != '8-4':
            break
        c.pila.append(obs)
    x = traza[-1][0]
    muerto = nes._life != vidas or bool(t)
    print(etiqueta, 'alineacion', pasosAlineacion, 'extra', extra, 'inicio', json.dumps(inicio), 'fin x', x,
          'muerto', muerto, 'pasos', paso + 1, flush=True)
    if muerto and x < 400:
        print('   ultimos', traza[-16:], flush=True)
        lista = cuadros[-24::2][-12:]
        tira = Image.new('RGB', (256 * 6, 240 * 2))
        for j, cu in enumerate(lista):
            tira.paste(Image.fromarray(cu), ((j % 6) * 256, (j // 6) * 240))
        tira.save(os.path.join(aqui, f'muerte_{etiqueta}.png'))
    return muerto, x


for semilla in semillas:
    d = torch.load(os.path.join(aqui, 'entradas', f'semilla{semilla}.pt'), weights_only=False)
    al = set(d['alineaciones'])
    for r in range(repeticiones):
        c.env.reset()
        for paso, accion in enumerate(d['acciones']):
            c.env.step(accion)
            if paso in al:
                nes._frame_advance(0)
        torch.manual_seed(100 * semilla + r)
        jugarHastaMorir(f's{semilla}_r{r}', 1)
# referencia: el nivel aislado, como lo crea gym (sin la ruta)
from corridaCompleta import gym, JoypadSpace, COMPLEX_MOVEMENT, MarioPreprocesado
c.env = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-8-4-v0'), COMPLEX_MOVEMENT))
nes = c.nes = c.env.unwrapped
for r in range(repeticiones * len(semillas)):
    c.env.reset()
    torch.manual_seed(7000 + r)
    for _ in range(r % 8):
        c.env.step(0)
    jugarHastaMorir(f'aislado_r{r}', 1)
