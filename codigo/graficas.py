import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# parametros de las graficas
dpi = 200
nombresAcciones = ['nada', 'der', 'der+A', 'der+B', 'der+A+B', 'A',
                   'izq', 'izq+A', 'izq+B', 'izq+A+B', 'abajo', 'arriba']

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaModelos = carpetaRaiz / 'modelos'
carpetaRegistros = carpetaRaiz / 'registros'
carpetaResultados = carpetaRaiz / 'resultados'

# paleta validada de la guia de visualizacion (modo claro); cada nivel conserva siempre su color
superficie, tintaPrincipal, tintaSecundaria, tintaTenue = '#fcfcfb', '#0b0b0b', '#52514e', '#898781'
colorRejilla, colorEje = '#e1e0d9', '#c3c2b7'
serie1, serie2 = '#2a78d6', '#eb6834'
colorPorNivel = {'1-1': '#2a78d6', '1-2': '#eb6834', '4-1': '#1baf7a', '4-2': '#eda100',
                 '8-1': '#e87ba4', '8-2': '#008300', '8-3': '#6250d6', '8-4': '#e34948'}
rampaAzul = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5',
             '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']


def aplicarEstilo():
    plt.rcParams.update({
        'font.family': 'Segoe UI', 'font.size': 10, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
        'axes.titlelocation': 'left', 'axes.labelcolor': tintaSecundaria, 'axes.edgecolor': colorEje,
        'axes.facecolor': superficie, 'figure.facecolor': superficie, 'axes.grid': True, 'axes.axisbelow': True,
        'grid.color': colorRejilla,
        'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.color': tintaTenue, 'ytick.color': tintaTenue, 'text.color': tintaPrincipal,
        'lines.linewidth': 2, 'legend.frameon': False, 'savefig.facecolor': superficie,
    })


def guardar(figura, ruta):
    figura.tight_layout()
    figura.savefig(ruta, dpi=dpi)
    plt.close(figura)
    print(f'  {ruta.name}')


def wilson(exitos, n, z=1.96):
    # intervalo de confianza del 95% para una proporcion; funciona bien con 0% o 100%
    if n == 0:
        return 0.0, 0.0
    p = exitos / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    margen = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centro - margen), min(1.0, centro + margen)


# MARK: lectura de datos

def leerTensorboard(nombre):
    # nombre es el nivel ('1-1') o nivel_variante ('1-1_epocas4'); sb3 agrega _1, _2... a cada corrida
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    corridas = sorted((d for d in carpetaRegistros.glob(f'{nombre}_*') if d.name[len(nombre) + 1:].isdigit()),
                      key=lambda d: int(d.name.split('_')[-1]))
    if not corridas:
        return {}
    # las continuaciones (--continuar) se pegan despues de la corrida original. cada una arranca de un modelo de la
    # anterior, asi que lo que la anterior registro desde ese paso es una rama descartada y se quita
    # sb3 reutiliza la misma carpeta al continuar con reset_num_timesteps=False, asi que cada archivo de eventos es
    # una corrida; su nombre lleva la hora de creacion
    def archivos(carpeta):
        return sorted(carpeta.glob('events.out.tfevents.*'), key=lambda a: int(a.name.split('.')[3]))
    base = archivos(corridas[-1])
    continuaciones = sorted((a for c in carpetaRegistros.glob(f'{nombre}_continuacion_*') for a in archivos(c)),
                            key=lambda a: int(a.name.split('.')[3]))
    inicioBase = int(base[0].name.split('.')[3]) if base else 0
    datos = {}
    for archivo in base + [a for a in continuaciones if int(a.name.split('.')[3]) > inicioBase]:
        acumulador = EventAccumulator(str(archivo), size_guidance={'scalars': 0})
        acumulador.Reload()
        nuevos = {etiqueta: acumulador.Scalars(etiqueta) for etiqueta in acumulador.Tags()['scalars']}
        pasosNuevos = [e.step for eventos in nuevos.values() for e in eventos]
        if not pasosNuevos:
            continue
        inicio = min(pasosNuevos)
        for puntos in datos.values():
            for paso in [p for p in puntos if p >= inicio]:
                del puntos[paso]
        for etiqueta, eventos in nuevos.items():
            puntos = datos.setdefault(etiqueta, {})
            for e in eventos:
                puntos[e.step] = e.value
    return {etiqueta: (np.array(sorted(p)), np.array([p[k] for k in sorted(p)])) for etiqueta, p in datos.items()}


def leerConfiguracion(carpeta):
    archivo = carpeta / 'configuracion.json'
    return json.loads(archivo.read_text(encoding='utf-8')) if archivo.exists() else dict(epocas=10, gamma=0.9)


def leerEvaluacion(nivel):
    ruta = carpetaResultados / nivel / 'evaluacion_versiones.csv'
    if not ruta.exists():
        return []
    with open(ruta, encoding='utf-8') as archivo:
        filas = list(csv.DictReader(archivo))
    for fila in filas:
        for clave, valor in fila.items():
            if clave not in ('version', 'politica'):
                fila[clave] = float(valor)
    return filas


def porVersion(filas, politica='estocastica'):
    versiones = {}
    for fila in filas:
        if fila['politica'] == politica:
            versiones.setdefault(fila['version'], []).append(fila)
    return dict(sorted(versiones.items(), key=lambda v: v[1][0]['pasosEntrenamiento']))


# MARK: graficas de entrenamiento

def graficarEntrenamiento(nivel, tb, salida):
    if 'rollout/success_rate' not in tb:
        return
    color = colorPorNivel.get(nivel, serie1)
    configuracion = leerConfiguracion(carpetaModelos / nivel)
    conCurriculo = 'curriculo/fraccion_inicio' in tb
    pasos, exito = tb['rollout/success_rate']
    if conCurriculo:
        # con curriculo los episodios arrancan en estados de la demo; la fraccion se grafica aparte
        figura, (eje, ejeCurriculo) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                                   gridspec_kw=dict(height_ratios=[3, 1.3]))
        etiquetaEstocastica = 'política estocástica, arrancando en estados de la demo'
    else:
        figura, eje = plt.subplots(figsize=(8, 4))
        etiquetaEstocastica = 'política estocástica (últimos 100 episodios)'
    eje.plot(pasos / 1e6, 100 * exito, color=color, label=etiquetaEstocastica)
    # las otras series toman los colores de la paleta en orden fijo, saltando el color del nivel
    otrosColores = [c for c in colorPorNivel.values() if c != color]
    if 'nivel/exito_determinista' in tb:
        pd, ed = tb['nivel/exito_determinista']
        eje.plot(pd / 1e6, 100 * ed, 'o', color=otrosColores[0], markersize=6,
                 markeredgecolor=superficie, markeredgewidth=1.5,
                 label='política determinista desde el inicio real (1 partida)')
    if 'nivel/exito_desde_inicio' in tb:
        pi, ei = tb['nivel/exito_desde_inicio']
        eje.plot(pi / 1e6, 100 * ei, 's-', color=otrosColores[1], markersize=7, linewidth=1.2,
                 markeredgecolor=superficie, markeredgewidth=1.5,
                 label='política estocástica desde el inicio real (20 partidas)')
    eje.set_ylim(-5, 105)
    eje.set_ylabel('% de episodios completados')
    eje.set_title(f'{nivel} · Éxito durante el entrenamiento' + (' con currículo inverso' if conCurriculo else ''))
    # arriba a la izquierda casi siempre esta vacio: al principio el exito es bajo; el fondo tapa la rejilla
    eje.legend(loc='upper left', frameon=True, facecolor=superficie, edgecolor='none', framealpha=0.9)
    if conCurriculo:
        pc, fc = tb['curriculo/fraccion_inicio']
        ejeCurriculo.plot(pc / 1e6, 100 * fc, color=tintaSecundaria, linewidth=1.6)
        ejeCurriculo.set_ylim(-5, 105)
        ejeCurriculo.set_ylabel('arranque (% de la demo)', fontsize=9)
        ejeCurriculo.set_xlabel('pasos de entrenamiento (millones)')
    else:
        eje.set_xlabel('pasos de entrenamiento (millones)')
    guardar(figura, salida / '01_exito_durante_entrenamiento.png')

    figura, ejes = plt.subplots(1, 2, figsize=(10, 3.6))
    for eje, (etiqueta, titulo, unidad) in zip(ejes, [
            ('rollout/ep_rew_mean', 'Recompensa media por episodio', 'recompensa'),
            ('rollout/ep_len_mean', 'Duración media del episodio', 'decisiones del agente')]):
        if etiqueta in tb:
            x, y = tb[etiqueta]
            eje.plot(x / 1e6, y, color=color)
        eje.set_title(titulo)
        eje.set_xlabel('pasos (millones)')
        eje.set_ylabel(unidad)
    figura.suptitle(f'{nivel} · Recompensa y duración', x=0.01, ha='left', fontweight='bold')
    guardar(figura, salida / '02_recompensa_y_duracion.png')

    metricas = [('train/entropy_loss', 'Entropía de la política', -1),
                ('train/value_loss', 'Pérdida del crítico (valor)', 1),
                ('train/policy_gradient_loss', 'Pérdida del actor (política)', 1),
                ('train/approx_kl', 'KL aproximada entre iteraciones', 1),
                ('train/clip_fraction', 'Fracción recortada por PPO', 1),
                ('train/explained_variance', 'Varianza explicada por el crítico', 1)]
    figura, ejes = plt.subplots(2, 3, figsize=(12, 6))
    for eje, (etiqueta, titulo, signo) in zip(ejes.flat, metricas):
        if etiqueta in tb:
            x, y = tb[etiqueta]
            eje.plot(x / 1e6, signo * y, color=color, linewidth=1.6)
        eje.set_title(titulo, fontsize=10)
        eje.set_xlabel('pasos (millones)', fontsize=9)
    figura.suptitle(f"{nivel} · Métricas internas de PPO en cada actualización "
                    f"({configuracion['epocas']} épocas por actualización)", x=0.01, ha='left', fontweight='bold')
    guardar(figura, salida / '03_metricas_ppo.png')


# MARK: graficas por version

def graficarVersiones(nivel, filas, salida):
    versiones = porVersion(filas)
    deterministas = {v: f[0] for v, f in porVersion(filas, 'determinista').items()}
    if not versiones:
        return
    nombres = list(versiones)
    color = colorPorNivel.get(nivel, serie1)
    posiciones = np.arange(len(nombres))

    tasas, errores = [], [[], []]
    for v in nombres:
        exitos, n = sum(f['exito'] for f in versiones[v]), len(versiones[v])
        bajo, alto = wilson(exitos, n)
        tasas.append(100 * exitos / n)
        errores[0].append(100 * exitos / n - 100 * bajo)
        errores[1].append(100 * alto - 100 * exitos / n)
    figura, eje = plt.subplots(figsize=(max(8, 0.9 * len(nombres)), 4))
    eje.bar(posiciones, tasas, width=0.6, color=color, yerr=errores, ecolor=tintaSecundaria, capsize=4)
    for x, tasa, alto in zip(posiciones, tasas, errores[1]):
        eje.text(x, tasa + alto + 2, f'{tasa:.0f} %', ha='center', va='bottom', color=tintaPrincipal, fontsize=10)
    etiquetas = [f"{v.replace('mejor ', 'mejor\n')}\ndet.: {'llega' if deterministas.get(v, {}).get('exito') else 'no'}"
                 for v in nombres]
    eje.set_xticks(posiciones, etiquetas, fontsize=9)
    eje.set_xlabel('versión (pasos de entrenamiento) y si la política determinista completa el nivel',
                   fontsize=9)
    eje.set_ylim(0, 115)
    eje.set_ylabel('% de episodios completados')
    eje.set_title(f'{nivel} · Éxito por versión del modelo ({len(versiones[nombres[0]])} partidas, IC 95%)')
    eje.grid(axis='x', visible=False)
    guardar(figura, salida / '04_exito_por_version.png')

    for archivo, campo, titulo, unidad, soloExitos in [
            ('05_distancia_por_version.png', 'xMax', 'Distancia máxima alcanzada', 'posición x máxima', False),
            ('06_recompensa_por_version.png', 'recompensa', 'Recompensa total por episodio', 'recompensa', False),
            ('07_decisiones_para_completar.png', 'pasos', 'Decisiones necesarias para completar el nivel',
             'decisiones del agente', True)]:
        datos = [[f[campo] for f in versiones[v] if f['exito'] or not soloExitos] for v in nombres]
        if soloExitos and sum(len(d) >= 3 for d in datos) < 2:
            continue
        figura, eje = plt.subplots(figsize=(max(8, 0.9 * len(nombres)), 4))
        conDatos = [i for i, d in enumerate(datos) if len(d) >= (3 if soloExitos else 1)]
        caja = eje.boxplot([datos[i] for i in conDatos], positions=posiciones[conDatos], widths=0.5,
                           patch_artist=True, showfliers=False,
                           medianprops=dict(color=tintaPrincipal, linewidth=2),
                           whiskerprops=dict(color=tintaSecundaria), capprops=dict(color=tintaSecundaria),
                           boxprops=dict(edgecolor=tintaSecundaria, linewidth=1))
        for parche in caja['boxes']:
            parche.set_facecolor(color)
            parche.set_alpha(0.35)
        generador = np.random.default_rng(0)
        for i in conDatos:
            x = posiciones[i] + generador.uniform(-0.12, 0.12, len(datos[i]))
            eje.plot(x, datos[i], 'o', color=color, markersize=4, alpha=0.7, markeredgewidth=0)
        for i in set(range(len(nombres))) - set(conDatos):
            eje.text(posiciones[i], np.mean(eje.get_ylim()), 'menos de 3\ncompletados', ha='center', va='center',
                     color=tintaTenue, fontsize=9)
        eje.set_xticks(posiciones, nombres)
        eje.set_xlim(-0.6, len(nombres) - 0.4)
        eje.set_ylabel(unidad)
        sufijo = 'solo episodios completados' if soloExitos else f'{len(versiones[nombres[0]])} partidas'
        eje.set_title(f'{nivel} · {titulo} por versión ({sufijo})')
        eje.grid(axis='x', visible=False)
        guardar(figura, salida / archivo)

    uso = np.array([[sum(f[f'accion{k}'] for f in versiones[v]) for k in range(12)] for v in nombres])
    uso = 100 * uso / uso.sum(axis=1, keepdims=True)
    figura, eje = plt.subplots(figsize=(10, 0.6 * len(nombres) + 1.8))
    mapa = LinearSegmentedColormap.from_list('azul', rampaAzul)
    imagen = eje.imshow(uso, cmap=mapa, aspect='auto', vmin=0)
    eje.set_xticks(range(12), nombresAcciones, rotation=30, ha='right')
    eje.set_yticks(range(len(nombres)), nombres)
    eje.grid(False)
    barra = figura.colorbar(imagen, ax=eje, pad=0.02)
    barra.set_label('% de las decisiones')
    barra.outline.set_visible(False)
    eje.set_title(f'{nivel} · Uso de cada acción por versión del modelo')
    guardar(figura, salida / '08_uso_de_acciones.png')

    escribirTablaVersiones(nivel, versiones, deterministas, salida)


def escribirTablaVersiones(nivel, versiones, deterministas, salida):
    encabezado = ['Versión', 'Pasos', 'Éxito (%)', 'IC 95% (%)', 'Determinista', 'x máxima (media ± DE)',
                  'Recompensa (media ± DE)', 'Decisiones al completar (mediana)', 'Tiempo restante al completar']
    renglones = []
    for v, filas in versiones.items():
        n = len(filas)
        exitos = sum(f['exito'] for f in filas)
        bajo, alto = wilson(exitos, n)
        completados = [f for f in filas if f['exito']]
        xs = np.array([f['xMax'] for f in filas])
        rs = np.array([f['recompensa'] for f in filas])
        renglones.append([v, f"{int(filas[0]['pasosEntrenamiento']):,}", f'{100 * exitos / n:.1f}',
                          f'{100 * bajo:.0f} – {100 * alto:.0f}',
                          'llega' if deterministas.get(v, {}).get('exito') else 'no llega',
                          f'{xs.mean():.0f} ± {xs.std():.0f}', f'{rs.mean():.1f} ± {rs.std():.1f}',
                          f"{np.median([f['pasos'] for f in completados]):.0f}" if completados else '-',
                          f"{np.mean([f['tiempoRestante'] for f in completados]):.0f}" if completados else '-'])
    with open(salida / 'tabla_versiones.csv', 'w', newline='', encoding='utf-8-sig') as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(encabezado)
        escritor.writerows(renglones)
    lineas = ['| ' + ' | '.join(encabezado) + ' |', '|' + '---|' * len(encabezado)]
    lineas += ['| ' + ' | '.join(r) + ' |' for r in renglones]
    (salida / 'tabla_versiones.md').write_text(f'# {nivel}: comparación de versiones\n\n' + '\n'.join(lineas) + '\n',
                                               encoding='utf-8')
    print('  tabla_versiones.csv y .md')


# MARK: comparacion de variantes (por ejemplo, numero de epocas de PPO)

def pasosHastaDominar(historial):
    # mismo criterio que usa entrenar.py para detenerse; con curriculo, el arranque debe estar en el inicio real
    for registro in historial:
        if 'fraccionInicio' in registro:
            dominado = registro['fraccionInicio'] == 0 and registro['exitoDeterminista'] == 1.0
        else:
            dominado = registro['exitoDeterminista'] == 1.0 and registro['exitoEntrenamiento'] >= 0.95
        if dominado:
            return registro['pasos'], registro['minutos']
    return None, None


def compararVariantes(nivel, salida):
    carpetaVariantes = carpetaRaiz / 'experimentos' / nivel
    if not carpetaVariantes.exists():
        return
    corridas = [('base', carpetaModelos / nivel)] + [(d.name, d) for d in sorted(carpetaVariantes.iterdir())
                                                     if (d / 'historial.json').exists()]
    if len(corridas) < 2:
        return
    # la paleta categorica tiene 7 colores ademas del azul de la base; en 8-4 hubo mas de 20 variantes, asi que se
    # comparan las 7 mas recientes
    if len(corridas) > 8:
        recientes = sorted(corridas[1:], key=lambda c: (c[1] / 'historial.json').stat().st_mtime)[-7:]
        print(f'  comparación de variantes: {len(corridas) - 1} variantes, se grafican las 7 más recientes')
        corridas = corridas[:1] + recientes
    filas = []
    for variante, carpeta in corridas:
        configuracion = leerConfiguracion(carpeta)
        etiqueta = f"{configuracion['epocas']} épocas, gamma {configuracion['gamma']}"
        if configuracion.get('demo'):
            etiqueta += ', currículo'
        if variante == 'base':
            etiqueta += ' (base)'
        historial = json.loads((carpeta / 'historial.json').read_text(encoding='utf-8'))
        pasos, minutos = pasosHastaDominar(historial)
        tb = leerTensorboard(nivel if variante == 'base' else f'{nivel}_{variante}')
        filas.append(dict(variante=variante, etiqueta=etiqueta, epocas=configuracion['epocas'],
                          gamma=configuracion['gamma'], pasosHastaDominar=pasos, minutosHastaDominar=minutos,
                          pasosEntrenados=historial[-1]['pasos'], exitoFinal=historial[-1]['exitoEntrenamiento'],
                          curva=tb.get('rollout/success_rate')))

    # se ordenan por numero de epocas; la base conserva siempre el azul y las demas toman la paleta en orden fijo
    filas.sort(key=lambda f: (f['epocas'], f['gamma']))
    otros = iter(['#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'])
    colores = ['#2a78d6' if f['variante'] == 'base' else next(otros) for f in filas]
    figura, ejes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[2, 1]))
    for fila, color in zip(filas, colores):
        if fila['curva'] is not None:
            x, y = fila['curva']
            ejes[0].plot(x / 1e6, 100 * y, color=color, label=fila['etiqueta'])
    ejes[0].set_ylim(-5, 105)
    ejes[0].set_xlabel('pasos de entrenamiento (millones)')
    ejes[0].set_ylabel('% de episodios completados')
    ejes[0].set_title('Éxito durante el entrenamiento')
    ejes[0].legend(loc='lower right')
    nombres = [f['etiqueta'].replace(', ', '\n') for f in filas]
    valores = [f['pasosHastaDominar'] / 1e6 if f['pasosHastaDominar'] else 0 for f in filas]
    ejes[1].bar(range(len(filas)), valores, width=0.6, color=colores[:len(filas)])
    for i, fila in enumerate(filas):
        texto = f"{valores[i]:.2f} M" if fila['pasosHastaDominar'] else f"no dominó\n({fila['pasosEntrenados'] / 1e6:.1f} M)"
        ejes[1].text(i, valores[i], texto, ha='center', va='bottom', color=tintaPrincipal, fontsize=9)
    ejes[1].set_xticks(range(len(filas)), nombres, fontsize=8)
    ejes[1].set_ylabel('millones de pasos')
    ejes[1].set_title('Pasos hasta dominar el nivel')
    ejes[1].grid(axis='x', visible=False)
    figura.suptitle(f'{nivel} · Comparación de hiperparámetros de PPO', x=0.01, ha='left', fontweight='bold')
    guardar(figura, salida / '09_comparacion_variantes.png')

    with open(salida / 'tabla_variantes.csv', 'w', newline='', encoding='utf-8-sig') as archivo:
        campos = ['variante', 'etiqueta', 'epocas', 'gamma', 'pasosHastaDominar', 'minutosHastaDominar',
                  'pasosEntrenados', 'exitoFinal']
        escritor = csv.DictWriter(archivo, fieldnames=campos, extrasaction='ignore')
        escritor.writeheader()
        escritor.writerows(filas)
    print('  tabla_variantes.csv')


# MARK: resumen de todos los niveles

def resumenNiveles():
    # evaluacion final de los modelos de finales/ (compararModelos.py, 96 partidas): registros/final_<nivel>.log.
    # el historial de cada carpeta solo tiene la ultima corrida, y los niveles se continuaron en varias corridas
    import re
    renglones = []
    for archivo in sorted((carpetaModelos.parent / 'registros').glob('final_*.log')):
        texto = archivo.read_text(encoding='utf-8', errors='ignore')
        encontrado = re.search(r'(\d+)% de éxito en (\d+) partidas \(([\d.]+) M pasos', texto)
        if encontrado:
            renglones.append(dict(nivel=archivo.stem.replace('final_', ''), exito=int(encontrado.group(1)) / 100,
                                  partidas=int(encontrado.group(2)), pasos=float(encontrado.group(3))))
    if not renglones:
        return
    carpetaResultados.mkdir(exist_ok=True)
    with open(carpetaResultados / 'resumen_niveles.csv', 'w', newline='', encoding='utf-8-sig') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(renglones[0]))
        escritor.writeheader()
        escritor.writerows(renglones)

    figura, ejes = plt.subplots(1, 2, figsize=(11, 3.8))
    niveles = [r['nivel'] for r in renglones]
    for eje, (campo, titulo, unidad) in zip(ejes, [('pasos', 'Pasos de entrenamiento', 'millones de pasos'),
                                                   ('exito', 'Éxito desde el inicio (96 partidas)',
                                                    '% de partidas ganadas')]):
        valores = [r[campo] * (100 if campo == 'exito' else 1) for r in renglones]
        eje.bar(niveles, valores, width=0.6, color=serie1)
        for x, valor in enumerate(valores):
            eje.text(x, valor, f'{valor:.0f}' if campo == 'exito' else f'{valor:.1f}', ha='center', va='bottom',
                     color=tintaPrincipal)
        eje.set_title(titulo)
        eje.set_ylabel(unidad)
        eje.grid(axis='x', visible=False)
    figura.suptitle('Resumen por nivel', x=0.01, ha='left', fontweight='bold')
    guardar(figura, carpetaResultados / 'resumen_niveles.png')


def main():
    parser = argparse.ArgumentParser(description='Genera gráficas y tablas del entrenamiento y de las versiones.')
    parser.add_argument('niveles', nargs='*', help='por defecto, todos los niveles con modelos')
    args = parser.parse_args()
    aplicarEstilo()
    niveles = args.niveles or [c.name for c in sorted(carpetaModelos.iterdir()) if (c / 'historial.json').exists()]
    for nivelGraficado in niveles:
        salida = carpetaResultados / nivelGraficado
        salida.mkdir(parents=True, exist_ok=True)
        print(f'Nivel {nivelGraficado}:')
        graficarEntrenamiento(nivelGraficado, leerTensorboard(nivelGraficado), salida)
        graficarVersiones(nivelGraficado, leerEvaluacion(nivelGraficado), salida)
        compararVariantes(nivelGraficado, salida)
    resumenNiveles()


if __name__ == '__main__':
    main()
