import os, sys, glob, json, collections, time
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import torch
from stable_baselines3 import PPO
import corridaCompleta
from corridaCompleta import Controlador, muestrearConTemperatura, gym, JoypadSpace, COMPLEX_MOVEMENT, MarioPreprocesado

# en 8-4 el contador de la musica no arranca (castillo) y la alineacion queda al azar. se mide el exito del primer tramo
# (pasar x = 400, despues del primer hoyo de lava) segun la fase del contador de cuadros (0x09 % 4) al empezar a decidir:
# en el nivel aislado (como en el entrenamiento) y desde las entradas a 8-4 de la ruta, insertando 0-3 cuadros
# uso: calibrar84.py modelo repeticiones
aqui = os.path.dirname(os.path.abspath(__file__))
modeloRuta, repeticiones = sys.argv[1], int(sys.argv[2])
modelo = PPO.load(modeloRuta, device='cpu')
c = Controlador(determinista=False, dispositivo='cpu')
esperaSinAccion = 10
xMeta = 400


def primerTramo(env, nes, obs, semilla):
    torch.manual_seed(semilla)
    c.reiniciarPila(obs)
    vidas = nes._life
    for paso in range(400):
        a = int(muestrearConTemperatura(modelo, c.observacion(), 1.0)[0])
        obs, _, t, tr, info = env.step(a)
        if nes._x_position >= xMeta:
            return True
        if nes._life != vidas or t or tr:
            return False
        c.pila.append(obs)
    return False


def probarFases(env, nes, etiqueta, semillaBase):
    # desde el estado actual (mario parado tras la espera) se insertan k cuadros y se juega el primer tramo
    obs = None
    for _ in range(esperaSinAccion):
        obs, _, t, tr, info = env.step(0)
    estado = nes.dump_state()
    filas = []
    for k in range(4):
        exitos = 0
        for r in range(repeticiones):
            nes.load_state(estado)
            for _ in range(k):
                nes._frame_advance(0)
            fase = int(nes.ram[0x09]) % 4
            exitos += primerTramo(env, nes, obs, semillaBase + 10 * k + r)
        filas.append(dict(etiqueta=etiqueta, k=k, fase=fase, exitos=exitos, n=repeticiones,
                          x=int(nes._x_position), y=int(nes._y_position)))
        print(json.dumps(filas[-1]), flush=True)
    return filas


todas = []
inicio = time.time()
# nivel aislado, como en el entrenamiento (el entorno de 8-4 que crea gym)
aislado = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-8-4-v0'), COMPLEX_MOVEMENT))
nesAislado = aislado.unwrapped
obs, info = aislado.reset()
musica = []
for _ in range(30):
    aislado.step(0)
    musica.append((int(nesAislado.ram[0x7B4]), int(nesAislado.ram[0x09]) % 4))
print('aislado: (musica 0x7B4, 0x09 % 4) en 30 pasos sin accion:', musica, flush=True)
for vuelta in range(3):
    aislado.reset()
    todas += probarFases(aislado, nesAislado, f'aislado{vuelta}', 5000 + 100 * vuelta)
# entradas de la ruta
env, nes = c.env, c.nes
for ruta in sorted(glob.glob(os.path.join(aqui, 'entradas', 'semilla*.pt')), key=lambda r: int(r.split('semilla')[-1][:-3])):
    semilla = int(ruta.split('semilla')[-1][:-3])
    d = torch.load(ruta, weights_only=False)
    al = set(d['alineaciones'])
    env.reset()
    for paso, a in enumerate(d['acciones']):
        env.step(a)
        if paso in al:
            nes._frame_advance(0)
    todas += probarFases(env, nes, f's{semilla}', 100 * semilla)
with open(os.path.join(aqui, 'calibrar84.json'), 'w') as f:
    json.dump(todas, f)
porFase = collections.defaultdict(lambda: [0, 0])
for fila in todas:
    grupo = 'aislado' if fila['etiqueta'].startswith('aislado') else 'ruta'
    porFase[(grupo, fila['fase'])][0] += fila['exitos']
    porFase[(grupo, fila['fase'])][1] += fila['n']
for clave in sorted(porFase):
    e, n = porFase[clave]
    print(f'{clave[0]:8s} fase {clave[1]}: {e}/{n} ({e / n:.0%})', flush=True)
print(f'{time.time() - inicio:.0f} s', flush=True)
