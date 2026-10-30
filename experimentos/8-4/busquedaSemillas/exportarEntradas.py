import glob, json, os
import torch

aqui = os.path.dirname(os.path.abspath(__file__))
destino = os.path.join(r'Z:\Administrator\Desktop\Trabajos de la FusuFUM\Introduccion al aprendizaje profundo\PIA',
                       'demostraciones', '8-4', 'entradasRuta.json')
lista = []
for archivo in sorted(glob.glob(os.path.join(aqui, 'entradas', 'semilla*.pt')),
                      key=lambda a: int(a.split('semilla')[-1][:-3])):
    # las semillas 151-200 quedan fuera para evaluar
    if int(archivo.split('semilla')[-1][:-3]) > 150:
        continue
    d = torch.load(archivo, weights_only=False)
    lista.append(dict(semilla=int(archivo.split('semilla')[-1][:-3]), vidas=d['vidas'] + 1,
                      acciones=[int(a) for a in d['acciones']], alineaciones=[int(a) for a in d['alineaciones']]))
descripcion = ('entradas a 8-4 en la ruta completa (corridaCompleta.py --estocastica --semilla N con los modelos de '
               'finales/ del 27 de octubre): acciones desde el inicio del juego y pasos tras los que se adelanto un '
               'cuadro de alineacion')
with open(destino, 'w') as f:
    json.dump(dict(descripcion=descripcion, entradas=lista), f)
print(len(lista), os.path.getsize(destino))
