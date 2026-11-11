# imagenes y animaciones para la exposicion, a partir del entrenamiento desde cero del 1-1
# uso: ..\.venv\Scripts\python.exe graficasExposicion.py [progreso] [decide] [entrena]
#   progreso: una imagen por version del video de evolucion y la animacion iteracion por iteracion
#   decide: lo que ve y calcula la red final del 1-1 mientras juega
#   entrena: el ciclo de entrenamiento de ppo como diagrama animado
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

nivel = '1-1'
pasosPorIteracion = 16 * 512
pasosHitos = [100000, 200000, 300000, 400000, 500000, 700000, 800000, 2500000]
cuadrosPorIteracion = 2
cuadrosFinales = 90
cuadrosPorSegundo = 30
semillaDecide = 3
temperaturaDecide = 0.5
decisionesMaximas = 600
mapasPorCapa = 8
anchoVideo, altoVideo = 1280, 720

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaRegistro = carpetaRaiz / 'registros' / f'{nivel}_evolucion_1'
archivoPruebas = carpetaRaiz / 'resultados' / nivel / 'evolucion.csv'
carpetaSalida = carpetaRaiz / 'resultados' / 'exposicion'
modeloFinal = carpetaRaiz / 'modelos' / 'finales' / f'{nivel}.zip'
nombresAcciones = ['nada', 'derecha', 'derecha + A', 'derecha + B', 'derecha + A + B', 'A',
                   'izquierda', 'izquierda + A', 'izquierda + B', 'izquierda + A + B', 'abajo', 'arriba']
colorLinea = '#1f77b4'
colorApagado = '#d0d0d0'
colorResalte = '#d62728'

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 12, 'axes.titleweight': 'bold'})


def leerEscalares():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acumulador = EventAccumulator(str(carpetaRegistro))
    acumulador.Reload()
    datos = {}
    for etiqueta in ['rollout/success_rate', 'rollout/ep_rew_mean', 'train/entropy_loss', 'rollout/ep_len_mean']:
        valores = acumulador.Scalars(etiqueta)
        datos[etiqueta] = (np.array([v.step for v in valores]) / pasosPorIteracion, np.array([v.value for v in valores]))
    return datos


def leerPruebas():
    porPasos = {}
    with open(archivoPruebas, encoding='utf-8') as f:
        for fila in csv.DictReader(f):
            porPasos.setdefault(int(fila['pasos']), []).append(
                (int(fila['xMax']), fila['exito'] == 'True', float(fila['minutos'])))
    return dict(sorted(porPasos.items()))


class FiguraProgreso:
    # cuatro paneles que se van llenando conforme avanza la iteracion
    def __init__(self, datos, pruebas):
        self.datos, self.pruebas = datos, pruebas
        self.iteracionesTotales = int(max(d[0].max() for d in datos.values()))
        self.xMeta = max(x for filas in pruebas.values() for x, exito, _ in filas if exito)
        self.figura, ejes = plt.subplots(2, 2, figsize=(anchoVideo / 100, altoVideo / 100), dpi=100)
        self.figura.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.08, hspace=0.42, wspace=0.18)
        self.ejeExito, self.ejeRecompensa, self.ejeDistancia, self.ejeEntropia = ejes.ravel()
        self.titulo = self.figura.suptitle('', fontsize=17, fontweight='bold', y=0.975)
        self.subtitulo = self.figura.text(0.5, 0.905, '', ha='center', fontsize=12, color='#444444')
        self.lineas = {}
        paneles = [(self.ejeExito, 'rollout/success_rate', 100, 'Partidas ganadas al entrenar (%)'),
                   (self.ejeRecompensa, 'rollout/ep_rew_mean', 1, 'Recompensa promedio por partida'),
                   (self.ejeEntropia, 'train/entropy_loss', -1, 'Entropía: duda de la red al elegir acción')]
        for eje, etiqueta, escala, titulo in paneles:
            x, y = datos[etiqueta]
            eje.plot(x, y * escala, color=colorApagado, lw=1.5)
            self.lineas[etiqueta] = (eje.plot([], [], color=colorLinea, lw=2)[0], eje.plot([], [], 'o', color=colorLinea)[0], escala)
            eje.set_title(titulo, loc='left')
            eje.set_xlim(0, self.iteracionesTotales)
            eje.set_xlabel('Iteración de entrenamiento')
            eje.grid(alpha=0.3)
        self.ejeExito.set_ylim(-3, 103)
        self.ejeDistancia.set_title('Distancia en 10 partidas de prueba por versión', loc='left')

    def dibujar(self, iteracion):
        for etiqueta, (linea, punto, escala) in self.lineas.items():
            x, y = self.datos[etiqueta]
            visibles = x <= iteracion
            linea.set_data(x[visibles], y[visibles] * escala)
            if visibles.any():
                punto.set_data([x[visibles][-1]], [y[visibles][-1] * escala])
        self.dibujarCajas(iteracion)
        pasos = iteracion * pasosPorIteracion
        x, y = self.datos['rollout/success_rate']
        exito = 100 * y[x <= iteracion][-1] if (x <= iteracion).any() else 0
        minutos = self.minutos(pasos)
        self.titulo.set_text(f'Iteración {iteracion:.0f} de {self.iteracionesTotales}')
        self.subtitulo.set_text(f'{pasos / 1e6:.2f} M de pasos jugados  ·  {minutos:.0f} min de entrenamiento  ·  '
                                f'gana {exito:.0f}% de las partidas al entrenar')

    def minutos(self, pasos):
        conocidos = [(p, filas[0][2]) for p, filas in self.pruebas.items()]
        return float(np.interp(pasos, [p for p, _ in conocidos], [m for _, m in conocidos]))

    def dibujarCajas(self, iteracion):
        eje = self.ejeDistancia
        eje.clear()
        eje.set_title('Distancia en 10 partidas de prueba por versión', loc='left')
        versiones = [p for p in self.pruebas if p / pasosPorIteracion <= iteracion + 1e-9]
        posiciones = [p / pasosPorIteracion for p in versiones]
        if versiones:
            cajas = eje.boxplot([[x for x, _, _ in self.pruebas[p]] for p in versiones], positions=posiciones,
                                widths=4, patch_artist=True, showfliers=True, manage_ticks=False)
            for caja in cajas['boxes']:
                caja.set(facecolor='#aec7e8', edgecolor=colorLinea)
            for mediana in cajas['medians']:
                mediana.set(color=colorResalte, lw=2)
            ganadas = [sum(e for _, e, _ in self.pruebas[p]) for p in versiones]
            for posicion, g in zip(posiciones, ganadas):
                if g:
                    eje.text(posicion, self.xMeta + 120, f'{g}', ha='center', fontsize=8, color='#2ca02c')
        eje.axhline(self.xMeta, color='#2ca02c', ls='--', lw=1.2)
        eje.text(2, self.xMeta - 260, 'bandera (fin del nivel); arriba: partidas ganadas de 10', fontsize=9, color='#2ca02c')
        eje.set_xlim(-6, self.iteracionesTotales + 6)
        eje.set_ylim(0, self.xMeta + 450)
        eje.set_xlabel('Iteración de entrenamiento')
        eje.set_ylabel('x máxima')
        eje.grid(alpha=0.3)

    def cuadro(self):
        self.figura.canvas.draw()
        return np.asarray(self.figura.canvas.buffer_rgba())[:, :, :3].copy()


def escritorVideo(ruta):
    from imageio_ffmpeg import write_frames
    escritor = write_frames(str(ruta), (anchoVideo, altoVideo), fps=cuadrosPorSegundo, quality=8, macro_block_size=8)
    escritor.send(None)
    return escritor


def progreso():
    datos, pruebas = leerEscalares(), leerPruebas()
    figura = FiguraProgreso(datos, pruebas)
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    for i, pasos in enumerate(pasosHitos, 1):
        iteracion = min(round(pasos / pasosPorIteracion), figura.iteracionesTotales)
        figura.dibujar(iteracion)
        figura.figura.savefig(carpetaSalida / f'progreso_{i:02d}_iteracion_{iteracion:03d}.png', dpi=150)
    escritor = escritorVideo(carpetaSalida / 'progreso_entrenamiento.mp4')
    for iteracion in range(figura.iteracionesTotales + 1):
        figura.dibujar(iteracion)
        cuadro = figura.cuadro()
        for _ in range(cuadrosPorIteracion):
            escritor.send(cuadro)
    for _ in range(cuadrosFinales):
        escritor.send(cuadro)
    escritor.close()
    print('progreso listo:', len(pasosHitos), 'imagenes y progreso_entrenamiento.mp4')


def decide():
    import torch
    from stable_baselines3 import PPO
    from corridaCompleta import probabilidadesAfiladas
    from evolucion import crearVec
    vec = crearVec(nivel)
    modelo = PPO.load(modeloFinal, device='cpu')
    capas = modelo.policy.features_extractor.cnn
    activaciones = {}
    for indice, nombre in [(1, 'capa1'), (3, 'capa2'), (5, 'capa3')]:
        capas[indice].register_forward_hook(lambda m, entrada, salida, n=nombre: activaciones.__setitem__(n, salida[0].numpy()))
    torch.manual_seed(semillaDecide)
    obs = vec.reset()
    figura = plt.figure(figsize=(anchoVideo / 100, altoVideo / 100), dpi=100)
    figura.suptitle('Cómo decide la red: de la imagen a la acción (modelo final del 1-1)', fontsize=16, fontweight='bold')
    rejilla = figura.add_gridspec(4, 13, left=0.03, right=0.98, top=0.88, bottom=0.09, hspace=0.55, wspace=0.35)
    ejeJuego = figura.add_subplot(rejilla[:, 0:4])
    ejeJuego.set_title('1. El juego', loc='left')
    imagenJuego = ejeJuego.imshow(np.zeros((240, 256, 3), np.uint8))
    ejesEntrada = [figura.add_subplot(rejilla[0, 4 + i]) for i in range(4)]
    imagenesEntrada = [e.imshow(np.zeros((84, 84)), cmap='gray', vmin=0, vmax=255) for e in ejesEntrada]
    ejesEntrada[0].set_title('2. Entrada: 4 cuadros 84×84 en gris', loc='left')
    filasCapas = []
    for fila, (nombre, texto) in enumerate([('capa1', '3. Capa 1: 32 filtros 8×8 (bordes)'),
                                            ('capa2', '4. Capa 2: 64 filtros 4×4 (formas)'),
                                            ('capa3', '5. Capa 3: 64 filtros 3×3 (objetos)')], 1):
        ejes = [figura.add_subplot(rejilla[fila, 4 + i]) for i in range(4)]
        imagenes = [e.imshow(np.zeros((7, 7)), cmap='magma') for e in ejes]
        ejes[0].set_title(texto, loc='left')
        filasCapas.append((nombre, imagenes))
    for eje in [ejeJuego] + ejesEntrada + [i.axes for _, imgs in filasCapas for i in imgs]:
        eje.set_xticks([]); eje.set_yticks([])
    ejeProbs = figura.add_subplot(rejilla[:, 10:13])
    ejeProbs.set_title('6. Probabilidad de cada acción', loc='right')
    barras = ejeProbs.barh(range(12), np.zeros(12), color=colorApagado)
    ejeProbs.set_yticks(range(12), nombresAcciones)
    ejeProbs.invert_yaxis()
    ejeProbs.set_xlim(0, 1)
    ejeProbs.set_xlabel('probabilidad')
    textoValor = ejeProbs.text(0.98, 0.02, '', transform=ejeProbs.transAxes, ha='right', fontsize=11)
    canalesElegidos = {}
    escritor = escritorVideo(carpetaSalida / 'como_decide_la_red.mp4')
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    for decision in range(decisionesMaximas):
        probabilidades = probabilidadesAfiladas(modelo, obs, temperaturaDecide)
        accion = int(torch.multinomial(probabilidades, 1)[0, 0])
        with torch.no_grad():
            valor = float(modelo.policy.predict_values(modelo.policy.obs_to_tensor(obs)[0])[0, 0])
        imagenJuego.set_data(vec.venv.envs[0].unwrapped.screen)
        for i in range(4):
            imagenesEntrada[i].set_data(obs[0, :, :, i])
        for nombre, imagenes in filasCapas:
            mapas = activaciones[nombre]
            if nombre not in canalesElegidos:
                # los canales que mas se activan al inicio, fijos para todo el video
                canalesElegidos[nombre] = np.argsort(mapas.mean(axis=(1, 2)))[::-1][:4]
            for imagen, canal in zip(imagenes, canalesElegidos[nombre]):
                mapa = mapas[canal]
                imagen.set_data(mapa)
                imagen.set_extent((0, mapa.shape[1], mapa.shape[0], 0))
                imagen.set_clim(0, max(mapa.max(), 1e-6))
        for i, barra in enumerate(barras):
            barra.set_width(float(probabilidades[0, i]))
            barra.set_color(colorResalte if i == accion else colorLinea)
        textoValor.set_text(f'acción elegida: {nombresAcciones[accion]}\nvalor estimado: {valor:.1f}')
        figura.canvas.draw()
        cuadro = np.asarray(figura.canvas.buffer_rgba())[:, :, :3].copy()
        for _ in range(2):
            escritor.send(cuadro)
        if decision == 60:
            figura.savefig(carpetaSalida / 'como_decide_la_red.png', dpi=150)
        obs, _, hecho, infos = vec.step(np.array([accion]))
        if hecho[0]:
            break
    escritor.close()
    print('decide listo:', decision + 1, 'decisiones, exito', bool(infos[0].get('exito')))


def entrena():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    datos = leerEscalares()
    x, y = datos['rollout/success_rate']
    iteracionesTotales = int(x.max())
    figura = plt.figure(figsize=(anchoVideo / 100, altoVideo / 100), dpi=100)
    eje = figura.add_axes([0.01, 0.02, 0.62, 0.86])
    eje.set_xlim(0, 10); eje.set_ylim(0, 10); eje.axis('off')
    figura.suptitle('Cómo aprende: el ciclo de PPO (Proximal Policy Optimization)', fontsize=16, fontweight='bold')
    pasosCiclo = [
        (5, 8.5, '1. Jugar', '16 juegos a la vez,\n512 decisiones cada uno\n= 8,192 experiencias'),
        (7.9, 5.1, '2. Calificar', 'recompensa:\n+ avanzar a la derecha, + bandera\n− morir o atorarse'),
        (5, 1.6, '3. Comparar', 'ventaja = lo que pasó\n− lo que la red esperaba\n(¿mejor o peor de lo previsto?)'),
        (2.1, 5.1, '4. Ajustar', '10 épocas sobre\nlas 8,192 experiencias,\ncambio limitado (recorte 0.2)'),
    ]
    cajas = []
    for cx, cy, titulo, detalle in pasosCiclo:
        caja = FancyBboxPatch((cx - 1.9, cy - 1.1), 3.8, 2.2, boxstyle='round,pad=0.05', fc='#f2f2f2', ec='#888888', lw=1.5)
        eje.add_patch(caja)
        eje.text(cx, cy + 0.6, titulo, ha='center', fontsize=14, fontweight='bold')
        eje.text(cx, cy - 0.35, detalle, ha='center', va='center', fontsize=10)
        cajas.append(caja)
    for (x1, y1), (x2, y2) in [((7.0, 8.5), (7.9, 6.3)), ((7.9, 3.9), (7.0, 1.6)), ((3.0, 1.6), (2.1, 3.9)), ((2.1, 6.3), (3.0, 8.5))]:
        eje.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle='arc3,rad=-0.25', arrowstyle='-|>',
                                      mutation_scale=22, lw=2, color='#888888'))
    eje.text(5, 5.2, 'Red\nconvolucional', ha='center', va='center', fontsize=13, fontweight='bold', color=colorLinea)
    contador = eje.text(5, 4.2, '', ha='center', va='center', fontsize=11)
    ejeCurva = figura.add_axes([0.68, 0.18, 0.29, 0.55])
    ejeCurva.plot(x, 100 * y, color=colorApagado, lw=1.5)
    linea = ejeCurva.plot([], [], color=colorLinea, lw=2)[0]
    ejeCurva.set_xlim(0, iteracionesTotales); ejeCurva.set_ylim(-3, 103)
    ejeCurva.set_title('Partidas ganadas al entrenar (%)', loc='left')
    ejeCurva.set_xlabel('Iteración'); ejeCurva.grid(alpha=0.3)
    ejeCurva.spines[['top', 'right']].set_visible(False)
    escritor = escritorVideo(carpetaSalida / 'como_aprende_ppo.mp4')
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    # las dos primeras vueltas lentas para explicar cada paso; luego una vuelta por iteracion para ver la curva subir
    recorrido = [(i // 4, i % 4, 45) for i in range(8)] + [(k, k % 4, 2) for k in range(2, iteracionesTotales + 1)]
    for iteracion, paso, cuadros in recorrido:
        for i, caja in enumerate(cajas):
            caja.set(fc='#ffe9a8' if i == paso else '#f2f2f2', ec=colorResalte if i == paso else '#888888')
        visibles = x <= iteracion
        linea.set_data(x[visibles], 100 * y[visibles])
        contador.set_text(f'iteración {iteracion}\n{iteracion * pasosPorIteracion / 1e6:.2f} M de pasos')
        figura.canvas.draw()
        cuadro = np.asarray(figura.canvas.buffer_rgba())[:, :, :3].copy()
        for _ in range(cuadros):
            escritor.send(cuadro)
        if paso == 0 and iteracion == 0:
            figura.savefig(carpetaSalida / 'como_aprende_ppo.png', dpi=150)
    for _ in range(cuadrosFinales):
        escritor.send(cuadro)
    escritor.close()
    print('entrena listo')


if __name__ == '__main__':
    pedidos = sys.argv[1:] or ['progreso', 'decide', 'entrena']
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    for pedido in pedidos:
        {'progreso': progreso, 'decide': decide, 'entrena': entrena}[pedido]()
