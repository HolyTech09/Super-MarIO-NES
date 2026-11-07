import argparse
from collections import Counter
import ctypes
import hashlib
import json
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageTk

# parametros de la presentacion
nivel = '1-1'
escalaJuego = 3
cuadrosPorSegundo = 60
cuadrosApilados = 4
segundosEntreEpisodios = 2.5
alphaControl = 175
fpsVideo = 30
# capturas de la ventana para la documentacion: una cada tantas decisiones, y al final se eligen las repartidas
capturasCada = 20
capturasPorNivel = 6
# 8-4 gana ~9% desde el inicio: con 30 intentos la probabilidad de capturar uno completado es ~94%
intentosCapturas = 30
# corrida de la exposicion (27 de octubre): con estos modelos de finales/ (primeros 16 digitos del sha256) y la semilla 85
# se rescata a Peach sin perder vidas. si cambia un modelo, la semilla deja de servir; al cargar se avisa y al terminar
# se comparan las acciones con la corrida de referencia
semillaExposicion = 85
# exito de cada modelo de finales/ desde el inicio del nivel aislado (96 partidas, 29 de octubre)
exitoPorNivel = {'1-1': 96, '1-2': 96, '4-1': 84, '4-2': 77, '8-1': 73, '8-2': 85, '8-3': 69, '8-4': 9}
corridaReferencia = 'corridas/20261027_181528.json'
huellasModelos = {'1-1': 'A624A2D92CECEB09', '1-2': 'FE4C63D21DB8D73C', '4-1': '17DA4E752CFDF894',
                  '4-2': '7279D7C9760BE6CC', '8-1': '01C91A4695DCB787', '8-2': '43F9F6FCB5FC3E09',
                  '8-3': '95B9B0987708CA8C', '8-4': 'B286CA45E1500178'}

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaModelos = carpetaRaiz / 'modelos'
carpetaCapturas = carpetaRaiz / 'documentacion' / 'capturas_interfaz'
# video de evolucion: partidas elegidas por evolucion.py, una por version del entrenamiento desde cero
archivoEvolucion = carpetaRaiz / 'resultados' / '1-1' / 'evolucion_seleccion.json'
cuadrosLetreroVersion = 180

nombresAcciones = ['nada', 'derecha', 'derecha + A', 'derecha + B', 'derecha + A + B', 'A',
                   'izquierda', 'izquierda + A', 'izquierda + B', 'izquierda + A + B', 'abajo', 'arriba']
# azul de seleccion de windows para los botones presionados
colorPresionado = (0, 120, 215, 255)


def fuente(tamano):
    try:
        return ImageFont.truetype('segoeui.ttf', tamano)
    except OSError:
        return ImageFont.load_default()


controlesDibujados = {}


def dibujarControl(botones):
    # solo hay 12 combinaciones posibles, asi que cada una se dibuja una vez
    clave = frozenset(botones)
    if clave not in controlesDibujados:
        controlesDibujados[clave] = crearControl(clave)
    return controlesDibujados[clave]


def crearControl(botones):
    """Control de NES plano y translucido; los botones presionados se pintan de azul."""
    a = alphaControl
    imagen = Image.new('RGBA', (420, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(imagen)
    d.rectangle((0, 0, 419, 159), fill=(215, 215, 215, a), outline=(90, 90, 90, 220), width=2)

    cx, cy, brazo, grueso = 85, 90, 40, 26
    negro = (10, 10, 10, 235)
    d.rectangle((cx - grueso // 2, cy - brazo, cx + grueso // 2, cy + brazo), fill=negro)
    d.rectangle((cx - brazo, cy - grueso // 2, cx + brazo, cy + grueso // 2), fill=negro)
    brazos = {'up': (cx - grueso // 2, cy - brazo, cx + grueso // 2, cy - grueso // 2),
              'down': (cx - grueso // 2, cy + grueso // 2, cx + grueso // 2, cy + brazo),
              'left': (cx - brazo, cy - grueso // 2, cx - grueso // 2, cy + grueso // 2),
              'right': (cx + grueso // 2, cy - grueso // 2, cx + brazo, cy + grueso // 2)}
    for nombre, caja in brazos.items():
        if nombre in botones:
            d.rectangle(caja, fill=colorPresionado)

    letra = fuente(13)
    for i, texto in enumerate(['SELECT', 'START']):
        x = 165 + i * 62
        d.text((x, 62), texto, fill=(200, 40, 40, 255), font=letra)
        d.rectangle((x, 84, x + 44, 96), fill=(60, 60, 60, 235))

    for texto, x in [('B', 315), ('A', 375)]:
        relleno = colorPresionado if texto in botones else (190, 30, 30, 235)
        d.ellipse((x - 22, 68, x + 22, 112), fill=relleno, outline=(10, 10, 10, 235), width=2)
        d.text((x - 5, 118), texto, fill=(200, 40, 40, 255), font=fuente(16))
    return imagen


class Presentacion:
    def __init__(self, rutaModelo, nivelJuego, determinista, rutaVideo=None, corrida=False, capturas=False,
                 semilla=None, evolucion=None):
        import torch
        from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
        from corridaCompleta import probabilidadesAfiladas, temperaturaPorNivel
        from entorno import MarioPreprocesado, crearEntorno

        self.torch = torch
        self.probabilidadesAfiladas, self.temperaturaPorNivel = probabilidadesAfiladas, temperaturaPorNivel
        self.acciones = COMPLEX_MOVEMENT
        self.nivel = nivelJuego
        self.vec = self.controlador = self.evolucion = None
        self.textoVersion = ''
        # con semilla la corrida es la misma que corridaCompleta.py --estocastica --semilla N --dispositivo cpu: mismo
        # dispositivo, mismo sorteo de torch, y la semilla se fija al empezar cada corrida (despues de cargar los modelos)
        self.semilla = semilla
        self.rutaVideo = rutaVideo
        self.grabadorSonido = None
        # efectos de sonido disparados desde la ram (sonido.py); no cambian la corrida
        try:
            from sonido import Reproductor
            self.reproductor = Reproductor()
        except Exception as error:
            print(f'Sin sonido: {error}', flush=True)
            self.reproductor = None
        if corrida:
            # el juego completo: el controlador cambia de modelo en cada nivel
            from corridaCompleta import Controlador
            self.controlador = Controlador(determinista, 'cpu' if semilla is not None else None)
            self.nes = self.controlador.nes
            self.nivel = '1-1'
            self.modelosDistintos = self.revisarModelos() if semilla == semillaExposicion else []
        else:
            # en la evolucion cada partida repite la que midio evolucion.py: en cpu y con el corte por no avanzar
            self.evolucion = evolucion
            dispositivo = 'cuda' if torch.cuda.is_available() and not evolucion else 'cpu'
            self.dispositivo = dispositivo
            if evolucion:
                rutaModelo = carpetaRaiz / evolucion[0]['modelo']
            self.modelo = PPO.load(rutaModelo, device=dispositivo)
            fabrica = lambda: crearEntorno(nivelJuego, limiteSinAvance=300 if evolucion else 0)
            self.vec = VecFrameStack(DummyVecEnv([fabrica]), cuadrosApilados)
            envJuego = self.vec.envs[0]
            while not isinstance(envJuego, MarioPreprocesado):
                envJuego = envJuego.env
            envJuego.mostrarCuadro = self.alMostrarCuadro
            self.nes = self.vec.envs[0].unwrapped
            # los cuadros que la libreria salta (tubos, cambios de area) tambien se dibujan
            avanceOriginal = self.nes._frame_advance
            self.nes._frame_advance = lambda accion: (avanceOriginal(accion), self.alMostrarCuadro())

        self.letrero = None
        self.cuadrosLetrero = 0
        # marcas tipo mario maker: donde terminaron las partidas perdidas de las versiones anteriores
        self.muertesEvolucion, self.marcas, self.marcaNueva, self.camara = [], [], None, 0
        self.exitoVersion = None
        self.obs = None
        self.probs = np.zeros(len(COMPLEX_MOVEMENT))
        self.accion = 0
        self.pasos = self.episodio = self.exitos = 0
        self.ultimoCuadro = None
        self.salir = self.pausa = self.reiniciar = False
        self.siguienteCuadro = time.perf_counter()
        self.cuadrosJugados = 0
        self.reiniciarNumeros()

        self.escritor = None
        if rutaVideo:
            import imageio
            self.escritor = imageio.get_writer(rutaVideo, fps=fpsVideo, codec='libx264', quality=8,
                                               macro_block_size=1)
        self.capturas = capturas
        self.capturasEpisodio = []
        self.capturasListas = False
        self.construirInterfaz(determinista)

    # MARK: interfaz

    def construirInterfaz(self, determinista):
        self.raiz = tk.Tk()
        self.raiz.title('Super MarI/O NES')
        self.raiz.resizable(False, False)
        self.raiz.protocol('WM_DELETE_WINDOW', self.cerrar)
        if self.escritor or self.capturas:
            self.raiz.attributes('-topmost', True)

        izquierda = ttk.Frame(self.raiz, padding=8)
        izquierda.grid(row=0, column=0, sticky='n')
        estado = ttk.LabelFrame(izquierda, text='Estado', padding=8)
        estado.pack(fill='x')
        self.valores = {}
        for i, etiqueta in enumerate(['Nivel', 'Vidas', 'Tiempo', 'Resultado']):
            ttk.Label(estado, text=etiqueta + ':').grid(row=i, column=0, sticky='w', pady=1)
            self.valores[etiqueta] = ttk.Label(estado, text='-', width=18)
            self.valores[etiqueta].grid(row=i, column=1, sticky='w', padx=(8, 0))
        self.valores['Nivel'].configure(text=self.nivel)

        vista = ttk.LabelFrame(izquierda, text='Lo que ve la red', padding=8)
        vista.pack(fill='x', pady=(8, 0))
        self.fotosVista, self.etiquetasVista = [], []
        for k in range(cuadrosApilados):
            foto = ImageTk.PhotoImage('L', (112, 112))
            etiqueta = ttk.Label(vista, image=foto, relief='sunken')
            etiqueta.grid(row=k // 2, column=k % 2, padx=2, pady=2)
            self.fotosVista.append(foto)
            self.etiquetasVista.append(etiqueta)

        numeros = ttk.LabelFrame(izquierda, text='Números', padding=8)
        numeros.pack(fill='x', pady=(8, 0))
        self.numeros = {}
        for i, etiqueta in enumerate(['Decisiones', 'Tiempo de juego', 'Saltos', 'Confianza', 'Acción más usada',
                                      'Entrenamiento', 'Éxito del nivel']):
            ttk.Label(numeros, text=etiqueta + ':').grid(row=i, column=0, sticky='w', pady=1)
            self.numeros[etiqueta] = ttk.Label(numeros, text='-', width=18)
            self.numeros[etiqueta].grid(row=i, column=1, sticky='w', padx=(8, 0))

        self.fotoJuego = ImageTk.PhotoImage('RGB', (256 * escalaJuego, 240 * escalaJuego))
        juego = ttk.Label(self.raiz, image=self.fotoJuego, relief='sunken')
        juego.grid(row=0, column=1, pady=8)

        derecha = ttk.Frame(self.raiz, padding=8)
        derecha.grid(row=0, column=2, sticky='n')
        decision = ttk.LabelFrame(derecha, text='Decisión de la red', padding=8)
        decision.pack(fill='x')
        self.barras, self.porcentajes, self.nombres = [], [], []
        for i, nombre in enumerate(nombresAcciones):
            etiqueta = ttk.Label(decision, text=nombre, width=17)
            etiqueta.grid(row=i + 1, column=0, sticky='w', pady=3)
            barra = ttk.Progressbar(decision, length=130, maximum=100)
            barra.grid(row=i + 1, column=1, padx=4)
            porcentaje = ttk.Label(decision, text='0.0 %', width=7, anchor='e')
            porcentaje.grid(row=i + 1, column=2)
            self.nombres.append(etiqueta)
            self.barras.append(barra)
            self.porcentajes.append(porcentaje)

        opciones = ttk.LabelFrame(derecha, text='Opciones', padding=8)
        opciones.pack(fill='x', pady=(8, 0))
        self.varDeterminista = tk.BooleanVar(value=determinista)
        # sin foco en los botones, la tecla espacio solo llega al atajo de pausa de la ventana
        # con semilla la casilla se bloquea: elegir la mas probable deja de usar el sorteo y la corrida cambia
        ttk.Checkbutton(opciones, text='Elegir siempre la acción más probable', takefocus=False,
                        variable=self.varDeterminista,
                        state='disabled' if self.semilla is not None or self.evolucion else 'normal').pack(anchor='w')
        botones = ttk.Frame(opciones)
        botones.pack(fill='x', pady=(8, 0))
        self.botonPausa = ttk.Button(botones, text='Pausa', command=self.alternarPausa, takefocus=False)
        self.botonPausa.pack(side='left')
        ttk.Button(botones, text='Reiniciar', command=self.pedirReinicio, takefocus=False).pack(side='left', padx=4)
        ttk.Button(botones, text='Salir', command=self.cerrar, takefocus=False).pack(side='left')

        self.barraEstado = tk.Label(self.raiz, text='Listo', relief='sunken', anchor='w', padx=6)
        self.barraEstado.grid(row=1, column=0, columnspan=3, sticky='we')
        self.raiz.bind('<space>', lambda e: self.alternarPausa())
        self.raiz.bind('<Escape>', lambda e: self.cerrar())

    def alternarPausa(self):
        self.pausa = not self.pausa
        self.botonPausa.configure(text='Continuar' if self.pausa else 'Pausa')
        self.barraEstado.configure(text='En pausa' if self.pausa else 'Jugando')

    def pedirReinicio(self):
        self.reiniciar = True
        self.pausa = False
        self.botonPausa.configure(text='Pausa')

    def cerrar(self):
        self.salir = True

    def revisarModelos(self):
        from corridaCompleta import ruta
        distintos = []
        for nivelRuta in ruta:
            archivo = carpetaModelos / 'finales' / f'{nivelRuta}.zip'
            huella = hashlib.sha256(archivo.read_bytes()).hexdigest().upper()[:16] if archivo.exists() else 'falta'
            if huella != huellasModelos.get(nivelRuta):
                distintos.append(f'{nivelRuta} ({huella})')
        if distintos:
            print('Aviso: estos modelos no son los de la corrida de la exposición:', ', '.join(distintos), flush=True)
        else:
            print('Modelos de finales/ verificados: son los de la corrida de la exposición', flush=True)
        return distintos

    def compararConReferencia(self, acciones):
        archivo = carpetaRaiz / corridaReferencia
        if not archivo.exists():
            return
        referencia = json.loads(archivo.read_text(encoding='utf-8'))['acciones']
        distinta = next((i for i, (a, b) in enumerate(zip(acciones, referencia)) if a != b), None)
        if distinta is None and len(acciones) == len(referencia):
            print(f'Igual a la corrida de referencia ({corridaReferencia}, {len(referencia)} decisiones)', flush=True)
        else:
            distinta = min(len(acciones), len(referencia)) if distinta is None else distinta
            print(f'Aviso: distinta de la corrida de referencia desde la decisión {distinta}', flush=True)

    # MARK: dibujo

    def pintarJuego(self, cuadro):
        imagen = Image.fromarray(cuadro).resize((256 * escalaJuego, 240 * escalaJuego), Image.NEAREST)
        imagen = imagen.convert('RGBA')
        control = dibujarControl(self.acciones[self.accion])
        # en la evolucion el control va en el cielo para no tapar el suelo, donde quedan casi todas las marcas
        yControl = 100 if self.evolucion else imagen.height - control.height - 12
        imagen.alpha_composite(control, ((imagen.width - control.width) // 2, yControl))
        if self.evolucion and (self.marcas or self.marcaNueva):
            self.dibujarMarcas(imagen)
        if self.letrero and self.cuadrosLetrero > 0:
            self.cuadrosLetrero -= 1
            capa = Image.new('RGBA', imagen.size, (0, 0, 0, 0))
            dibujo = ImageDraw.Draw(capa)
            letra = fuente(30)
            caja = dibujo.multiline_textbbox((0, 0), self.letrero, font=letra, spacing=8, align='center')
            ancho, alto = caja[2] - caja[0] + 40, caja[3] - caja[1] + 30
            x, y = (imagen.width - ancho) // 2, 330 if self.evolucion else 110
            dibujo.rectangle((x, y, x + ancho, y + alto), fill=(0, 0, 0, 190))
            dibujo.multiline_text((x + 20, y + 12), self.letrero, font=letra, fill=(255, 255, 255, 255), spacing=8,
                                  align='center')
            imagen.alpha_composite(capa)
        self.fotoJuego.paste(imagen.convert('RGB'))

    def dibujarMarcas(self, imagen):
        capa = Image.new('RGBA', imagen.size, (0, 0, 0, 0))
        dibujo = ImageDraw.Draw(capa)
        marcas = [(x, y, 9, 210) for x, y in self.marcas]
        if self.marcaNueva:
            marcas.append((*self.marcaNueva, 13, 255))
        for x, y, radio, alpha in marcas:
            # el centro de mario en la pantalla del nes; y_pos de la libreria queda 16 pixeles arriba de su cuerpo
            cx = (x - self.camara + 8) * escalaJuego
            cy = (min(y, 200) + 24) * escalaJuego
            if not -20 <= cx <= imagen.width + 20:
                continue
            r = radio * escalaJuego // 2
            for ancho, color in ((9, (255, 255, 255, alpha)), (5, (220, 30, 30, alpha))):
                dibujo.line((cx - r, cy - r, cx + r, cy + r), fill=color, width=ancho)
                dibujo.line((cx - r, cy + r, cx + r, cy - r), fill=color, width=ancho)
        imagen.alpha_composite(capa)

    def actualizarPaneles(self, info):
        self.valores['Tiempo'].configure(text=str(info.get('time', '-')))
        # la ram guarda 2, 1, 0 para las tres vidas
        self.valores['Vidas'].configure(text=str(info['life'] + 1) if 'life' in info else '-')
        self.valores['Nivel'].configure(text=self.nivel)
        segundos = self.cuadrosCorrida / cuadrosPorSegundo
        self.numeros['Decisiones'].configure(text=str(sum(self.conteoAcciones.values())))
        self.numeros['Tiempo de juego'].configure(text=f'{int(segundos // 60)}:{segundos % 60:04.1f}')
        self.numeros['Saltos'].configure(text=str(self.saltos))
        self.numeros['Confianza'].configure(text=f'{100 * max(self.probs):.0f} %')
        if self.conteoAcciones:
            accion, veces = self.conteoAcciones.most_common(1)[0]
            total = sum(self.conteoAcciones.values())
            self.numeros['Acción más usada'].configure(text=f'{nombresAcciones[accion]} ({100 * veces / total:.0f} %)')
        if getattr(self, 'modelo', None) is not None:
            self.numeros['Entrenamiento'].configure(text=f'{self.modelo.num_timesteps / 1e6:.1f} M de pasos')
        if self.exitoVersion is not None:
            self.numeros['Éxito del nivel'].configure(text=f'{self.exitoVersion} % de partidas')
        elif self.nivel in exitoPorNivel:
            self.numeros['Éxito del nivel'].configure(text=f'{exitoPorNivel[self.nivel]} % de partidas')
        for i, p in enumerate(self.probs):
            self.barras[i].configure(value=100 * p)
            self.porcentajes[i].configure(text=f'{100 * p:.1f} %')
            elegida = i == self.accion
            self.nombres[i].configure(text=('> ' if elegida else '') + nombresAcciones[i])
        if self.obs is not None:
            for k in range(cuadrosApilados):
                gris = Image.fromarray(self.obs[0, :, :, k]).resize((112, 112), Image.NEAREST)
                self.fotosVista[k].paste(gris)

    def esperarCuadro(self):
        self.raiz.update()
        while self.pausa and not (self.salir or self.reiniciar):
            self.raiz.update()
            time.sleep(0.03)
            self.siguienteCuadro = time.perf_counter()
        self.cuadrosJugados += 1
        if self.escritor and self.cuadrosJugados % (cuadrosPorSegundo // fpsVideo) == 0:
            self.grabarVentana()
        # se mantiene el ritmo de 60 cuadros por segundo del NES
        self.siguienteCuadro += 1 / cuadrosPorSegundo
        espera = self.siguienteCuadro - time.perf_counter()
        if espera > 0:
            time.sleep(espera)
        else:
            self.siguienteCuadro = time.perf_counter()

    def capturarVentana(self):
        x, y = self.raiz.winfo_rootx(), self.raiz.winfo_rooty()
        ancho, alto = self.raiz.winfo_width(), self.raiz.winfo_height()
        return ImageGrab.grab(bbox=(x, y, x + ancho - ancho % 2, y + alto - alto % 2), all_screens=True).convert('RGB')

    def grabarVentana(self):
        # la ventana puede cambiar de tamano (por ejemplo, un texto largo en la barra de estado); el video necesita
        # que todos los cuadros midan lo mismo que el primero
        imagen = self.capturarVentana()
        if not hasattr(self, 'tamanoVideo'):
            self.tamanoVideo = imagen.size
        if imagen.size != self.tamanoVideo:
            imagen = imagen.resize(self.tamanoVideo)
        self.escritor.append_data(np.asarray(imagen))

    def guardarCapturas(self):
        # las del episodio repartidas a lo largo de la partida, mas la ultima con el resultado
        carpetaCapturas.mkdir(parents=True, exist_ok=True)
        repartidas, final = self.capturasEpisodio[:-1], self.capturasEpisodio[-1]
        indices = np.linspace(0, len(repartidas) - 1, min(capturasPorNivel - 1, len(repartidas)))
        elegidas = [repartidas[int(round(i))] for i in indices] + [final]
        for k, imagen in enumerate(elegidas, 1):
            imagen.save(carpetaCapturas / f'{self.nivel}_{k}.png')
        print(f'{self.nivel}: {len(elegidas)} capturas en {carpetaCapturas} (episodio {self.episodio})', flush=True)

    # MARK: juego

    def alMostrarCuadro(self):
        # se llama en cada cuadro del emulador, dentro de los 4 cuadros que dura cada accion
        if self.salir:
            return
        self.ultimoCuadro = self.nes.screen.copy()
        # borde izquierdo de la camara en el nivel (pagina 0x71A y x 0x71C), para dibujar las marcas
        self.camara = int(self.nes.ram[0x71A]) * 256 + int(self.nes.ram[0x71C])
        self.cuadrosCorrida += 1
        self.saltos += self.detectorNumeros.eventos(self.nes.ram).count('salto')
        if self.reproductor:
            self.reproductor.alCuadro(self.nes.ram)
        if self.escritor and self.grabadorSonido is None:
            from sonido import Grabador
            self.grabadorSonido = Grabador(self.nes)
        if self.grabadorSonido:
            self.grabadorSonido.alCuadro()
        self.pintarJuego(self.ultimoCuadro)
        self.esperarCuadro()

    def reiniciarNumeros(self):
        from sonido import Detector
        self.conteoAcciones = Counter()
        self.cuadrosCorrida = 0
        self.saltos = 0
        self.detectorNumeros = Detector()

    def decidir(self):
        # el panel muestra las probabilidades con las que de verdad se sortea (afiladas en los niveles con temperatura)
        determinista = self.varDeterminista.get()
        temperatura = 1.0 if determinista else self.temperaturaPorNivel.get(self.nivel, 1.0)
        probabilidades = self.probabilidadesAfiladas(self.modelo, self.obs, temperatura)
        self.probs = probabilidades[0].cpu().numpy()
        if determinista:
            accion = int(np.argmax(self.probs))
        else:
            # el mismo sorteo que corridaCompleta.muestrearConTemperatura, para que la semilla de la misma corrida
            accion = int(self.torch.multinomial(probabilidades, 1)[0, 0])
        self.conteoAcciones[accion] += 1
        return accion

    def jugarEpisodio(self):
        self.episodio += 1
        self.pasos = 0
        self.reiniciarNumeros()
        self.reiniciar = False
        self.obs = self.vec.reset()
        self.capturasEpisodio = []
        self.xMaxEpisodio = 0
        self.valores['Resultado'].configure(text='jugando')
        self.barraEstado.configure(text='Jugando' if not self.evolucion else self.textoVersion)
        info = {}
        while not (self.salir or self.reiniciar):
            self.accion = self.decidir()
            self.actualizarPaneles(info)
            self.obs, _, hecho, infos = self.vec.step(np.array([self.accion]))
            info = infos[0]
            self.pasos += 1
            self.xMaxEpisodio = max(self.xMaxEpisodio, int(info.get('x_pos', 0)))
            if self.capturas and self.pasos % capturasCada == 0 and not hecho[0]:
                # la ventana muestra el ultimo cuadro de la accion junto con la decision que la produjo
                self.raiz.update()
                self.capturasEpisodio.append(self.capturarVentana())
            if hecho[0]:
                # tras terminar, obs ya es el inicio del siguiente episodio; se muestra lo ultimo que vio
                self.obs = info['terminal_observation'][None]
                exito = bool(info.get('exito', 0.0))
                self.exitos += exito
                self.actualizarPaneles(info)
                resultado = 'nivel completado' if exito else 'no lo logró'
                if self.evolucion and not exito:
                    from evolucion import causaDelFin, yEnPantalla
                    if causaDelFin(info) == 'muerte':
                        self.marcaNueva = (int(info.get('x_pos', 0)), yEnPantalla(info))
                        resultado = 'murió'
                    else:
                        resultado = 'se atoró'
                self.valores['Resultado'].configure(text=resultado)
                self.barraEstado.configure(text=resultado if not self.evolucion else
                                           f'{self.textoVersion}: {resultado} (x máxima {self.xMaxEpisodio})')
                if self.evolucion:
                    print(f'{self.textoVersion}: {resultado}, x máxima {self.xMaxEpisodio}', flush=True)
                for k in range(int(segundosEntreEpisodios * cuadrosPorSegundo)):
                    if self.salir or self.reiniciar:
                        break
                    self.pintarJuego(self.ultimoCuadro)
                    self.esperarCuadro()
                    if self.capturas and k == 0:
                        self.capturasEpisodio.append(self.capturarVentana())
                # se guardan las de un episodio completado; si ninguno lo logra, las del ultimo intento
                if self.capturas and (exito or self.episodio >= intentosCapturas):
                    self.guardarCapturas()
                    self.capturasListas = True
                return

    def jugarCorrida(self):
        self.episodio += 1
        self.pasos = 0
        self.reiniciarNumeros()
        self.reiniciar = False
        self.valores['Resultado'].configure(text='jugando')
        self.barraEstado.configure(text='Jugando')

        def elegir(modelo, obs, nivelActual, info):
            self.modelo, self.obs, self.nivel = modelo, obs, nivelActual
            self.accion = self.decidir()
            self.actualizarPaneles(info)
            self.pasos += 1
            return self.accion

        if self.semilla is not None:
            self.torch.manual_seed(self.semilla)
            if self.modelosDistintos:
                self.barraEstado.configure(text='Aviso: modelos distintos a los de la corrida de la exposición: '
                                                + ', '.join(self.modelosDistintos))
        resultado = self.controlador.jugar(self.alMostrarCuadro, elegir, lambda: self.salir or self.reiniciar)
        if self.salir or self.reiniciar:
            return
        print(f"Resultado: {resultado['resultado']} (último nivel {resultado['ultimoNivel']}, "
              f"{len(resultado['acciones'])} decisiones)", flush=True)
        if self.semilla == semillaExposicion:
            self.compararConReferencia(resultado['acciones'])
        self.exitos += resultado['resultado'] == 'Peach rescatada'
        self.nivel = resultado['ultimoNivel']
        self.valores['Nivel'].configure(text=self.nivel)
        texto = f"{resultado['resultado']} en {resultado['ultimoNivel']}"
        self.valores['Resultado'].configure(text=texto)
        self.barraEstado.configure(text=texto)
        for _ in range(int(segundosEntreEpisodios * cuadrosPorSegundo)):
            if self.salir or self.reiniciar:
                break
            self.pintarJuego(self.ultimoCuadro)
            self.esperarCuadro()

    def jugarEvolucion(self):
        from stable_baselines3 import PPO
        total = len(self.evolucion)
        for k, version in enumerate(self.evolucion, 1):
            if self.salir:
                return
            if k > 1:
                self.modelo = PPO.load(carpetaRaiz / version['modelo'], device=self.dispositivo)
            millones = version['pasos'] / 1e6
            minutos = version['minutos']
            entrenamiento = 'red sin entrenar' if version['pasos'] == 0 else \
                f'{millones:.1f} M de pasos ({minutos:.0f} min de entrenamiento)'
            self.textoVersion = f'Versión {k} de {total}: {entrenamiento}'
            self.letrero = f'Versión {k} de {total}\n{entrenamiento}'
            self.marcas = [(x, y) for pasos, x, y in self.muertesEvolucion if pasos < version['pasos']]
            self.marcaNueva = None
            if self.marcas:
                self.letrero += f'\nX = {len(self.marcas)} muertes de versiones anteriores'
            self.cuadrosLetrero = cuadrosLetreroVersion
            self.exitoVersion = version['exitoVersion']
            self.torch.manual_seed(version['semilla'])
            self.jugarEpisodio()
            while self.reiniciar and not self.salir:
                self.torch.manual_seed(version['semilla'])
                self.marcaNueva = None
                self.cuadrosLetrero = cuadrosLetreroVersion
                self.jugarEpisodio()
        self.episodio = max(self.episodio, total)

    def correr(self, episodios):
        if getattr(self, 'evolucion', None):
            self.jugarEvolucion()
        while not self.salir and not self.capturasListas and (episodios == 0 or self.episodio < episodios):
            if self.controlador:
                self.jugarCorrida()
            else:
                self.jugarEpisodio()
        if self.escritor:
            self.escritor.close()
            if self.grabadorSonido:
                # el video toma un cuadro de cada dos del juego, asi que su tiempo es el de los cuadros a 60 por segundo
                from sonido import mezclarConVideo
                rutaWav = Path(self.rutaVideo).with_suffix('.wav')
                self.grabadorSonido.guardarWav(rutaWav, cuadrosPorSegundo)
                rutaSonido = Path(self.rutaVideo).with_name(Path(self.rutaVideo).stem + '_sonido.mp4')
                mezclarConVideo(self.rutaVideo, rutaWav, rutaSonido)
                print(f'Video con sonido: {rutaSonido}', flush=True)
        if self.vec:
            self.vec.close()
        self.raiz.destroy()



def main():
    parser = argparse.ArgumentParser(description='Muestra al agente jugando con el control y lo que ve la red.')
    parser.add_argument('--modelo', help='modelo .zip; por defecto modelos/finales/<nivel>.zip o modelos/<nivel>/mejor.zip')
    parser.add_argument('--nivel', default=nivel)
    parser.add_argument('--estocastica', action='store_true', help='muestrea la acción en lugar de tomar la más probable')
    parser.add_argument('--episodios', type=int, default=0, help='0 repite sin fin')
    parser.add_argument('--video', help='graba la ventana mientras juega un episodio en este .mp4')
    parser.add_argument('--corrida', action='store_true', help='juega la ruta completa con un modelo por nivel')
    parser.add_argument('--capturas', action='store_true',
                        help='guarda capturas de la ventana del primer episodio completado en documentacion/capturas_interfaz')
    parser.add_argument('--semilla', type=int,
                        help='con --corrida --estocastica repite la corrida de corridaCompleta.py con esa semilla (en cpu)')
    parser.add_argument('--evolucion', nargs='?', const=str(archivoEvolucion), metavar='SELECCION.json',
                        help='juega una partida con cada versión del entrenamiento desde cero (elegidas por evolucion.py)')
    args = parser.parse_args()
    # sin esto windows escala la ventana y la captura de video sale desfasada
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    rutaModelo = args.modelo or carpetaModelos / 'finales' / f'{args.nivel}.zip'
    if not Path(rutaModelo).exists():
        rutaModelo = carpetaModelos / args.nivel / 'mejor.zip'
    episodios = 1 if args.video else args.episodios
    # la semilla solo tiene sentido con la politica estocastica
    determinista = not (args.estocastica or args.semilla is not None)
    evolucion = None
    if args.evolucion:
        if not Path(args.evolucion).exists():
            parser.error(f'no existe {args.evolucion}; primero corre evolucion.py')
        datos = json.loads(Path(args.evolucion).read_text(encoding='utf-8'))
        evolucion, determinista, args.nivel = datos['seleccion'], False, datos['nivel']
        episodios = len(evolucion)
    presentacion = Presentacion(rutaModelo, args.nivel, determinista, args.video, args.corrida, args.capturas,
                                args.semilla, evolucion)
    if evolucion:
        presentacion.muertesEvolucion = datos.get('muertes', [])
    presentacion.correr(episodios)


if __name__ == '__main__':
    sys.exit(main())
