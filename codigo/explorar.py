import argparse
import hashlib
import json
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from entorno import crearEntorno, cuadrosPorAccion

# parametros del explorador
nivel = '1-2'
minutosMaximos = 30
procesos = 4
pasosPorExploracion = 60
probabilidadRepetir = 0.85
anchoCelda, altoCelda = 32, 24
pesoAvance = 3.0

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaDemos = carpetaRaiz / 'demostraciones'


objetoEnredadera = 0x2F
accionArriba = 11
probabilidadSubir = 0.6


def trepando(env):
    # 0x1D vale 3 cuando mario esta agarrado de una enredadera (o del asta de la bandera)
    return int(env.unwrapped.ram[0x1D]) == 3


def claveCelda(env, info, ancho, alto):
    # una celda agrupa estados parecidos: misma area, posicion aproximada y tamano de mario
    # que haya enredadera en pantalla, o que mario la este trepando, son estados distintos aunque este en el mismo lugar
    hayEnredadera = objetoEnredadera in info['enemy_types']
    return (env.areaActual(), info['x_pos'] // ancho, info['y_pos'] // alto, info['powerup_level'],
            hayEnredadera + trepando(env))


def resumenArchivo(archivo, ancho, alto):
    # hasta donde llego la busqueda en cada area, para diagnosticar cuando no encuentra la meta
    resumen = {}
    for area, x, y, _, _ in archivo:
        actual = resumen.setdefault(area, [0, 0, 0])
        actual[0] += 1
        actual[1] = max(actual[1], x)
        actual[2] = max(actual[2], y)
    texto = {f'área {a}': f'{n} celdas, x máx ~{x * ancho}, y máx ~{y * alto}'
             for a, (n, x, y) in sorted(resumen.items())}
    texto['con enredadera'] = f'{sum(1 for c in archivo if c[4])} celdas, trepando en {sum(1 for c in archivo if c[4] == 2)}'
    return texto


def buscar(argumentos):
    """Go-Explore simplificado: regresa a una celda poco visitada y explora al azar desde ahi."""
    nivelBuscado, semilla, segundos, xMaximo, ancho, alto = argumentos
    generador = np.random.default_rng(semilla)
    env = crearEntorno(nivelBuscado, limiteSinAvance=0)
    nes = env.unwrapped
    _, info = env.reset()
    archivo = {claveCelda(env, info, ancho, alto): dict(foto=nes.dump_state(), acciones=[], elegida=0)}
    inicio = time.time()
    pasosTotales = 0
    while time.time() - inicio < segundos:
        claves = list(archivo)
        # se prefieren las celdas poco visitadas y, en niveles largos, las mas avanzadas
        xRelativa = np.array([c[1] for c in claves], dtype=float) / max(1, max(c[1] for c in claves))
        pesos = np.array([1 / np.sqrt(archivo[c]['elegida'] + 1) for c in claves]) * (1 + pesoAvance * xRelativa)
        celda = archivo[claves[generador.choice(len(claves), p=pesos / pesos.sum())]]
        celda['elegida'] += 1
        # reset reinicia el contador del TimeLimit de gym.make; despues se carga el estado de la celda
        env.reset()
        nes.load_state(celda['foto'])
        acciones = list(celda['acciones'])
        accion = int(generador.integers(12))
        for _ in range(pasosPorExploracion):
            if trepando(env) and generador.random() < probabilidadSubir:
                # al azar casi nunca se sostiene arriba el tiempo suficiente para subir una enredadera
                accion = accionArriba
            elif generador.random() > probabilidadRepetir:
                accion = int(generador.integers(12))
            _, _, terminado, truncado, info = env.step(accion)
            acciones.append(accion)
            pasosTotales += 1
            if info.get('exito'):
                return dict(semilla=semilla, acciones=acciones, celdas=len(archivo), pasos=pasosTotales,
                            segundos=round(time.time() - inicio), resumen=resumenArchivo(archivo, ancho, alto))
            # pasado xMaximo ya no se explora: en los warps esa parte del nivel lleva a la ruta equivocada
            if terminado or truncado or (xMaximo and info['x_pos'] > xMaximo):
                break
            clave = claveCelda(env, info, ancho, alto)
            existente = archivo.get(clave)
            if existente is None or len(acciones) < len(existente['acciones']):
                # 0x1D vale 0 con mario parado en el suelo
                archivo[clave] = dict(foto=nes.dump_state(), acciones=list(acciones),
                                      elegida=existente['elegida'] if existente else 0,
                                      enSuelo=int(nes.ram[0x1D]) == 0 and not info['is_dying'])
    # sin exito se devuelve el camino a la celda mas avanzada con mario en el suelo: sirve de demo parcial para
    # el curriculo; una celda en el aire sobre un hueco dejaria un arranque sin salida
    candidatas = [c for c in archivo if archivo[c].get('enSuelo', True)] or list(archivo)
    masAvanzada = max(candidatas, key=lambda c: c[1])
    return dict(semilla=semilla, acciones=None, celdas=len(archivo), pasos=pasosTotales,
                segundos=round(time.time() - inicio), resumen=resumenArchivo(archivo, ancho, alto),
                parcial=archivo[masAvanzada]['acciones'], xParcial=masAvanzada[1] * ancho)


def verificarYGuardar(nivelBuscado, acciones, origen, parcial=False):
    """Repite las acciones desde el inicio; se guarda si termina en exito o, con parcial=True, si no muere."""
    env = crearEntorno(nivelBuscado, limiteSinAvance=0)
    env.reset()
    registros, info = [], {}
    for paso, accion in enumerate(acciones):
        _, _, terminado, truncado, info = env.step(accion)
        registros.append((info['x_pos'], info['y_pos'], info['world'], info['stage'], info['area']))
        if terminado or truncado:
            acciones = acciones[:paso + 1]
            break
    exito = bool(info.get('exito'))
    if not registros or (not exito and (not parcial or info.get('death'))):
        return None
    carpeta = carpetaDemos / nivelBuscado
    carpeta.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime('%Y%m%d_%H%M%S')
    ruta = carpeta / f"{marca}_explorador{'' if exito else '_parcial'}.npz"
    meta = dict(nivel=nivelBuscado, cuadrosPorAccion=cuadrosPorAccion, pasos=len(acciones), exito=exito,
                xMax=float(max(r[0] for r in registros)), mundoFinal=int(info['world']), nivelFinal=int(info['stage']),
                ramFinal=hashlib.sha256(env.unwrapped.ram.tobytes()).hexdigest(), fecha=marca, origen=origen)
    registros = np.array(registros, dtype=np.int32)
    np.savez_compressed(ruta, acciones=np.array(acciones, dtype=np.uint8), x=registros[:, 0], y=registros[:, 1],
                        mundo=registros[:, 2], etapa=registros[:, 3], area=registros[:, 4], meta=json.dumps(meta))
    env.close()
    return ruta


def main():
    parser = argparse.ArgumentParser(description='Busca una secuencia de acciones que complete un nivel.')
    parser.add_argument('--nivel', default=nivel)
    parser.add_argument('--minutos', type=float, default=minutosMaximos)
    parser.add_argument('--procesos', type=int, default=procesos)
    parser.add_argument('--semilla', type=int, default=0, help='el emulador es determinista: otra semilla explora distinto')
    parser.add_argument('--xMaximo', type=int, default=0, help='no explorar más allá de esta x (0 = sin límite)')
    parser.add_argument('--celda', type=int, nargs=2, default=[anchoCelda, altoCelda], metavar=('ANCHO', 'ALTO'))
    args = parser.parse_args()
    print(f'Explorando {args.nivel} con {args.procesos} procesos, hasta {args.minutos} minutos.', flush=True)
    with Pool(args.procesos) as grupo:
        tareas = [(args.nivel, args.semilla + i, args.minutos * 60, args.xMaximo, *args.celda)
                  for i in range(args.procesos)]
        encontrados, parciales = [], []
        for resultado in grupo.imap_unordered(buscar, tareas):
            estado = f"{len(resultado['acciones'])} acciones" if resultado['acciones'] else 'sin éxito'
            print(f"semilla {resultado['semilla']}: {estado}, {resultado['celdas']} celdas, "
                  f"{resultado['pasos']:,} pasos en {resultado['segundos']} s", flush=True)
            for area, texto in resultado['resumen'].items():
                print(f'    {area}: {texto}', flush=True)
            if resultado['acciones']:
                encontrados.append(resultado)
                grupo.terminate()
                break
            parciales.append(resultado)
    for resultado in sorted(encontrados, key=lambda r: len(r['acciones'])):
        ruta = verificarYGuardar(args.nivel, resultado['acciones'], f"explorador, semilla {resultado['semilla']}")
        print(f'Guardado en {ruta}' if ruta else 'La repetición no terminó en éxito; no se guardó.', flush=True)
    if not encontrados and parciales:
        mejor = max(parciales, key=lambda r: r['xParcial'])
        ruta = verificarYGuardar(args.nivel, mejor['parcial'], f"explorador parcial, semilla {mejor['semilla']}",
                                 parcial=True)
        print(f"Sin éxito; demo parcial hasta x ~{mejor['xParcial']} guardada en {ruta}" if ruta else
              'Sin éxito y la demo parcial no se pudo repetir.', flush=True)


if __name__ == '__main__':
    main()
