import os, sys, json, time
codigo = r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA\codigo'
sys.path.insert(0, codigo)
os.chdir(codigo)
import torch
from corridaCompleta import Controlador

# juega la ruta completa con cada semilla (igual que corridaCompleta.py --estocastica --dispositivo cpu) y se detiene al
# entrar a 8-4. guarda las acciones hasta ahi, los cuadros de alineacion y el estado del generador de torch, para
# repetir la entrada y probar cualquier modelo de 8-4 sin volver a jugar 1-1 a 8-3
# uso: juntarEntradas.py semillaInicial semillaFinal
aqui = os.path.dirname(os.path.abspath(__file__))
carpeta = os.path.join(aqui, 'entradas')
os.makedirs(carpeta, exist_ok=True)
a, b = int(sys.argv[1]), int(sys.argv[2])
c = Controlador(determinista=False, dispositivo='cpu')
for semilla in range(a, b + 1):
    # corridaCompleta fija la semilla despues de cargar los modelos
    torch.manual_seed(semilla)
    guardado = {}

    def parar():
        if c.nivelYVidas()[0] == '8-4':
            guardado['rng'] = torch.get_rng_state()
            return True
        return False

    t0 = time.time()
    r = c.jugar(debeParar=parar)
    fila = dict(semilla=semilla, resultado=r['resultado'], ultimoNivel=r['ultimoNivel'], vidas=int(c.nes._life) + 1,
                pasos=len(r['acciones']), tramos=r['tramos'], segundos=round(time.time() - t0))
    if 'rng' in guardado:
        torch.save(dict(acciones=r['acciones'], alineaciones=r['alineaciones'], rng=guardado['rng'],
                        vidas=int(c.nes._life)), os.path.join(carpeta, f'semilla{semilla}.pt'))
    with open(os.path.join(aqui, 'entradas.jsonl'), 'a') as f:
        f.write(json.dumps(fila) + '\n')
    print(json.dumps(fila), flush=True)
