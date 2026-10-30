"""Sonido para el video y la presentacion: nes-py no emula el audio del NES.

En cada cuadro se leen de la RAM las colas de sonido que el juego llena para su motor de audio y se disparan efectos
propios, sintetizados aqui con ondas cuadradas (no se usa audio del juego). Solo se lee la RAM: la corrida no cambia.
"""
import subprocess
import wave

import numpy as np

# parametros del sonido
frecuenciaMuestreo = 44100
volumen = 0.22
cuadrosPorSegundoNes = 60.0988
# bufferes de sonido de super mario bros (desensamblado smbdis): el efecto que suena en cada canal, que se mantiene
# mientras dura. 0xF1 cuadrada 1, 0xF2 cuadrada 2, 0xF3 ruido y 0x7B1 musica de eventos; cada bit es un efecto. las
# colas (0xFC-0xFF) se vacian dentro del mismo cuadro y casi nunca se alcanzaban a leer
colasSonido = {
    0xF1: {0x80: 'salto', 0x01: 'salto', 0x40: 'bandera', 0x20: 'fuego', 0x10: 'tubo', 0x08: 'golpe', 0x04: 'pisoton',
           0x02: 'tope'},
    0xF2: {0x80: 'caeBowser', 0x40: 'vida', 0x20: 'poder', 0x08: 'explosion', 0x04: 'enredadera', 0x02: 'brota',
           0x01: 'moneda'},
    0xF3: {0x01: 'ladrillo', 0x02: 'llamaBowser'},
    0x7B1: {0x01: 'muerte', 0x02: 'finJuego', 0x04: 'victoria', 0x08: 'finCastillo', 0x20: 'finNivel'},
}


def cuadrada(frecuencias, duracion, decaimiento=4.0, ciclo=0.5):
    """Onda cuadrada con barrido de frecuencia (lista de puntos) y envolvente que decae."""
    n = int(duracion * frecuenciaMuestreo)
    t = np.arange(n) / frecuenciaMuestreo
    f = np.interp(t, np.linspace(0, duracion, len(frecuencias)), frecuencias)
    fase = np.cumsum(f) / frecuenciaMuestreo
    onda = np.where((fase % 1.0) < ciclo, 1.0, -1.0)
    return (onda * np.exp(-decaimiento * t)).astype(np.float32)


def ruido(duracion, decaimiento=8.0):
    n = int(duracion * frecuenciaMuestreo)
    t = np.arange(n) / frecuenciaMuestreo
    return (np.random.default_rng(0).uniform(-1, 1, n) * np.exp(-decaimiento * t)).astype(np.float32)


def melodia(notas, duracionNota, decaimiento=3.0):
    return np.concatenate([cuadrada([f, f], duracionNota, decaimiento) for f in notas])


def generarEfectos():
    do, mi, sol, do2, mi2, sol2 = 523, 659, 784, 1047, 1319, 1568
    return {
        'salto': cuadrada([300, 900], 0.18, 6), 'bandera': cuadrada([1200, 300], 0.9, 1.5),
        'fuego': cuadrada([1400, 700], 0.08, 10), 'tubo': cuadrada([500, 150, 500, 150], 0.45, 2),
        'golpe': cuadrada([180, 90], 0.12, 12), 'pisoton': cuadrada([600, 200], 0.1, 12),
        'tope': cuadrada([140, 110], 0.08, 15), 'caeBowser': cuadrada([800, 100], 1.0, 1.5),
        'vida': melodia([mi2, sol2, mi2 * 2, do2 * 2], 0.08), 'poder': melodia([do, mi, sol, do2, mi2], 0.06),
        'explosion': ruido(0.35, 5), 'enredadera': cuadrada([200, 800, 200, 800], 0.6, 1),
        'brota': melodia([sol, do2, sol, do2], 0.05), 'moneda': melodia([1976, 2637], 0.07, 6),
        'ladrillo': ruido(0.25, 10), 'llamaBowser': ruido(0.5, 3),
        'muerte': melodia([do2, sol, mi, do, 392, 262], 0.12, 1.5),
        'finJuego': melodia([do, 392, 330, 262], 0.25, 1),
        'victoria': melodia([do, mi, sol, do2, sol, do2, mi2, sol2], 0.15, 1),
        'finCastillo': melodia([sol, do2, mi2, sol2, mi2, sol2], 0.12, 1),
        'finNivel': melodia([sol, do2, mi2, sol2, do2 * 2], 0.12, 1),
    }


class Detector:
    """Un efecto empieza cuando su bufer cambia a un valor nuevo distinto de cero."""

    def __init__(self):
        self.anteriores = {direccion: 0 for direccion in colasSonido}

    def eventos(self, ram):
        eventos = []
        for direccion, bits in colasSonido.items():
            valor = int(ram[direccion])
            if valor and valor != self.anteriores[direccion]:
                eventos += [nombre for bit, nombre in bits.items() if valor & bit]
            self.anteriores[direccion] = valor
        return eventos


class Grabador:
    """Junta los eventos por cuadro durante una corrida y arma la pista de audio del video."""

    def __init__(self, nes):
        self.nes = nes
        self.detector = Detector()
        self.eventos = []
        self.cuadro = 0

    def alCuadro(self):
        for nombre in self.detector.eventos(self.nes.ram):
            self.eventos.append((self.cuadro, nombre))
        self.cuadro += 1

    def guardarWav(self, ruta, cuadrosPorSegundoVideo):
        efectos = generarEfectos()
        pista = np.zeros(int((self.cuadro / cuadrosPorSegundoVideo + 3) * frecuenciaMuestreo), np.float32)
        for cuadro, nombre in self.eventos:
            inicio = int(cuadro / cuadrosPorSegundoVideo * frecuenciaMuestreo)
            efecto = efectos[nombre][:len(pista) - inicio]
            pista[inicio:inicio + len(efecto)] += efecto
        pista = np.clip(pista * volumen, -1, 1)
        with wave.open(str(ruta), 'wb') as archivo:
            archivo.setnchannels(1)
            archivo.setsampwidth(2)
            archivo.setframerate(frecuenciaMuestreo)
            archivo.writeframes((pista * 32767).astype(np.int16).tobytes())


def mezclarConVideo(rutaVideo, rutaWav, rutaSalida):
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(rutaVideo), '-i', str(rutaWav),
                    '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(rutaSalida)], check=True)


class Reproductor:
    """Sonido en vivo para la presentacion (pygame-ce)."""

    def __init__(self):
        import pygame
        pygame.mixer.pre_init(frecuenciaMuestreo, -16, 1, 512)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(16)
        self.sonidos = {nombre: pygame.mixer.Sound(buffer=(np.clip(o * volumen, -1, 1) * 32767).astype(np.int16).tobytes())
                        for nombre, o in generarEfectos().items()}
        self.detector = Detector()

    def alCuadro(self, ram):
        for nombre in self.detector.eventos(ram):
            self.sonidos[nombre].play()
