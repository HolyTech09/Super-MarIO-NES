# mide cada checkpoint de un entrenamiento desde cero y elige las partidas del video de evolucion
# uso: ..\.venv\Scripts\python.exe evolucion.py            (mide y elige)
#      ..\.venv\Scripts\python.exe presentacion.py --evolucion --video ..\videos\evolucion_1-1.mp4
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

nivel = '1-1'
partidasPorVersion = 10
cuadrosApilados = 4
# versiones que entran al video: la red sin entrenar, las que avanzan claramente mas que la anterior y la final
avanceMinimo = 250
versionesMaximas = 9

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaEvolucion = carpetaRaiz / 'experimentos' / nivel / 'evolucion'
carpetaResultados = carpetaRaiz / 'resultados' / nivel
archivoSeleccion = carpetaResultados / 'evolucion_seleccion.json'


def crearVec(nivelJuego):
    # el mismo entorno que presentacion.py --evolucion: sin espera al azar y con el corte por no avanzar
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
    from entorno import crearEntorno
    return VecFrameStack(DummyVecEnv([lambda: crearEntorno(nivelJuego)]), cuadrosApilados)


def jugarPartida(modelo, vec, semilla, temperatura):
    import torch
    from corridaCompleta import probabilidadesAfiladas
    torch.manual_seed(semilla)
    obs = vec.reset()
    xMax, pasos = 0, 0
    while True:
        probabilidades = probabilidadesAfiladas(modelo, obs, temperatura)
        accion = int(torch.multinomial(probabilidades, 1)[0, 0])
        obs, _, hecho, infos = vec.step(np.array([accion]))
        pasos += 1
        xMax = max(xMax, int(infos[0].get('x_pos', 0)))
        if hecho[0]:
            info = infos[0]
            exito = bool(info.get('exito', 0.0))
            return dict(exito=exito, causa=causaDelFin(info), xMax=xMax, decisiones=pasos,
                        xFin=int(info.get('x_pos', 0)), yFin=yEnPantalla(info))


def causaDelFin(info):
    # las partidas tambien terminan por atorarse (300 decisiones sin avanzar); esas no llevan marca de muerte
    if info.get('exito'):
        return 'gana'
    if info.get('is_dying') or info.get('is_dead') or info.get('death'):
        return 'muerte'
    return 'atorado'


def yEnPantalla(info):
    # y_pixel es la altura de mario en la pantalla; con y_viewport > 1 ya cayo abajo de la pantalla (un hoyo)
    if int(info.get('y_viewport', 1)) > 1:
        return 200
    return min(max(int(info.get('y_pixel', 200)), 0), 200)


def minutosDeEntrenamiento(pasos):
    historial = carpetaEvolucion / 'historial.json'
    if pasos == 0 or not historial.exists():
        return 0.0
    filas = json.loads(historial.read_text(encoding='utf-8'))
    cercana = min(filas, key=lambda f: abs(f['pasos'] - pasos))
    return cercana['minutos']


def medir():
    from stable_baselines3 import PPO
    from corridaCompleta import temperaturaPorNivel
    temperatura = temperaturaPorNivel.get(nivel, 1.0)
    versiones = sorted(carpetaEvolucion.glob('pasos_*.zip'), key=lambda p: int(re.search(r'\d+', p.stem).group()))
    vec = crearVec(nivel)
    carpetaResultados.mkdir(parents=True, exist_ok=True)
    filas = []
    for archivo in versiones:
        modelo = PPO.load(archivo, device='cpu')
        pasos = int(re.search(r'\d+', archivo.stem).group())
        for semilla in range(partidasPorVersion):
            r = jugarPartida(modelo, vec, semilla, temperatura)
            filas.append(dict(modelo=archivo.name, pasos=pasos, minutos=minutosDeEntrenamiento(pasos), semilla=semilla, **r))
        ultimas = filas[-partidasPorVersion:]
        print(f"{archivo.name:>18}: éxito {sum(f['exito'] for f in ultimas)}/{partidasPorVersion}, "
              f"x mediana {np.median([f['xMax'] for f in ultimas]):.0f}", flush=True)
    vec.close()
    with open(carpetaResultados / 'evolucion.csv', 'w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    return filas


def elegir(filas):
    porVersion = {}
    for f in filas:
        porVersion.setdefault(f['pasos'], []).append(f)
    resumen = []
    for pasos in sorted(porVersion):
        partidas = porVersion[pasos]
        exitos = [p for p in partidas if p['exito']]
        # partida representativa: si la mayoria gana, una que gana; si no, la de distancia mediana
        if len(exitos) * 2 > len(partidas):
            elegida = sorted(exitos, key=lambda p: p['decisiones'])[len(exitos) // 2]
        else:
            ordenadas = sorted(partidas, key=lambda p: p['xMax'])
            elegida = ordenadas[len(ordenadas) // 2]
        resumen.append(dict(modelo=str((carpetaEvolucion / elegida['modelo']).relative_to(carpetaRaiz)),
                            pasos=pasos, minutos=elegida['minutos'], semilla=elegida['semilla'],
                            exitoVersion=round(100 * len(exitos) / len(partidas)),
                            xMediana=int(np.median([p['xMax'] for p in partidas])),
                            xEsperada=elegida['xMax'], exitoEsperado=elegida['exito']))

    seleccion = [resumen[0]]
    for r in resumen[1:]:
        anterior = seleccion[-1]
        mejora = r['xMediana'] >= anterior['xMediana'] + avanceMinimo or r['exitoVersion'] >= anterior['exitoVersion'] + 30
        if mejora:
            seleccion.append(r)
        if r['exitoVersion'] >= 90:
            break
    if seleccion[-1] is not resumen[-1] and seleccion[-1]['exitoVersion'] < 90:
        seleccion.append(resumen[-1])
    if len(seleccion) > versionesMaximas:
        indices = np.linspace(0, len(seleccion) - 1, versionesMaximas).round().astype(int)
        seleccion = [seleccion[i] for i in sorted(set(indices))]
    # donde termino cada partida perdida de todas las versiones medidas, para las marcas del video
    muertes = [[f['pasos'], f['xFin'], f['yFin']] for f in filas if f['causa'] == 'muerte']
    archivoSeleccion.write_text(json.dumps(dict(nivel=nivel, partidasPorVersion=partidasPorVersion,
                                                todas=resumen, seleccion=seleccion, muertes=muertes)), encoding='utf-8')
    for s in seleccion:
        print(f"video: {s['pasos'] / 1e6:4.1f} M pasos ({s['minutos']:.0f} min), éxito {s['exitoVersion']}%, "
              f"semilla {s['semilla']} -> x {s['xEsperada']}{' (gana)' if s['exitoEsperado'] else ''}", flush=True)
    return resumen


def graficar(resumen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pasos = [r['pasos'] / 1e6 for r in resumen]
    figura, (ejeX, ejeExito) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ejeX.plot(pasos, [r['xMediana'] for r in resumen], color='#2F5D9A', linewidth=2, marker='o', markersize=4)
    ganadas = [r['xEsperada'] for r in resumen if r['exitoEsperado']]
    if ganadas:
        # la x a la que se toca la bandera
        bandera = int(np.median(ganadas))
        ejeX.axhline(bandera, color='#888888', linestyle='--', linewidth=1)
        ejeX.text(pasos[0], bandera, ' bandera', va='bottom', fontsize=9, color='#555555')
    ejeX.set_ylabel('Distancia mediana (x)')
    ejeX.set_title(f'Evolución del agente en {nivel}: {partidasPorVersion} partidas por versión')
    ejeExito.plot(pasos, [r['exitoVersion'] for r in resumen], color='#C8322B', linewidth=2, marker='o', markersize=4)
    ejeExito.set_ylabel('Partidas ganadas (%)')
    ejeExito.set_xlabel('Millones de pasos de entrenamiento')
    ejeExito.set_ylim(-5, 105)
    for eje in (ejeX, ejeExito):
        eje.grid(alpha=0.3)
        eje.spines[['top', 'right']].set_visible(False)
    figura.tight_layout()
    figura.savefig(carpetaResultados / 'evolucion.png', dpi=150)
    print(f"Gráfica: {carpetaResultados / 'evolucion.png'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description='Mide los checkpoints del entrenamiento desde cero y elige las '
                                                 'partidas del video de evolución.')
    parser.add_argument('--soloElegir', action='store_true', help='reusa resultados/<nivel>/evolucion.csv')
    args = parser.parse_args()
    if args.soloElegir:
        with open(carpetaResultados / 'evolucion.csv', encoding='utf-8') as f:
            filas = [dict(r, pasos=int(r['pasos']), minutos=float(r['minutos']), semilla=int(r['semilla']),
                          exito=r['exito'] == 'True', xMax=int(r['xMax']),
                          xFin=int(r['xFin']), yFin=int(r['yFin'])) for r in csv.DictReader(f)]
    else:
        filas = medir()
    graficar(elegir(filas))


if __name__ == '__main__':
    sys.exit(main())
