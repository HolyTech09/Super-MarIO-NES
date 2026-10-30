import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
import numpy as np
import pygame

from entorno import crearEntorno, cuadrosPorAccion

# parametros del grabador
nivel = '4-2'
cuadrosPorSegundo = 60
pausaAlTerminar = 1.0

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaDemos = carpetaRaiz / 'demostraciones'

# indices de COMPLEX_MOVEMENT
nada, derecha, derechaSalto, derechaCorrer, derechaSaltoCorrer, salto = 0, 1, 2, 3, 4, 5
izquierda, izquierdaSalto, izquierdaCorrer, izquierdaSaltoCorrer, abajo, arriba = 6, 7, 8, 9, 10, 11
nombresAcciones = ['nada', 'derecha', 'derecha+salto', 'derecha+correr', 'derecha+salto+correr', 'salto',
                   'izquierda', 'izquierda+salto', 'izquierda+correr', 'izquierda+salto+correr', 'abajo', 'arriba']

# distribucion que eligio irving: ijkl para moverse (las flechas tambien sirven), d salta y s corre
teclasDerecha = (pygame.K_RIGHT, pygame.K_l)
teclasIzquierda = (pygame.K_LEFT, pygame.K_j)
teclasAbajo = (pygame.K_DOWN, pygame.K_k)
teclasArriba = (pygame.K_UP, pygame.K_i)
teclasSalto = (pygame.K_d,)
teclasCorrer = (pygame.K_s,)
# en un control tipo xbox: A salta y X corre, como en el NES
botonSalto, botonCorrer = 0, 2


def combinarBotones(der, izq, aba, arr, saltar, correr):
    # solo existen las combinaciones de COMPLEX_MOVEMENT; abajo y arriba van solos, sin direccion
    if der and not izq:
        return [derecha, derechaSalto, derechaCorrer, derechaSaltoCorrer][saltar + 2 * correr]
    if izq and not der:
        return [izquierda, izquierdaSalto, izquierdaCorrer, izquierdaSaltoCorrer][saltar + 2 * correr]
    if aba:
        return abajo
    if arr:
        return arriba
    if saltar:
        return salto
    return nada


def botonPresionado(control, boton):
    return control is not None and control.get_numbuttons() > boton and control.get_button(boton)


def leerControles(control):
    """Estado instantaneo de direcciones, salto y carrera en teclado y control."""
    teclas = pygame.key.get_pressed()
    der = any(teclas[t] for t in teclasDerecha)
    izq = any(teclas[t] for t in teclasIzquierda)
    aba = any(teclas[t] for t in teclasAbajo)
    arr = any(teclas[t] for t in teclasArriba)
    saltar = any(teclas[t] for t in teclasSalto) or botonPresionado(control, botonSalto)
    correr = any(teclas[t] for t in teclasCorrer) or botonPresionado(control, botonCorrer)
    if control is not None:
        hx, hy = control.get_hat(0) if control.get_numhats() else (0, 0)
        ejeX = control.get_axis(0) if control.get_numaxes() > 0 else 0.0
        ejeY = control.get_axis(1) if control.get_numaxes() > 1 else 0.0
        der = der or hx > 0 or ejeX > 0.5
        izq = izq or hx < 0 or ejeX < -0.5
        aba = aba or hy < 0 or ejeY > 0.5
        arr = arr or hy > 0 or ejeY < -0.5
    return bool(der), bool(izq), bool(aba), bool(arr), bool(saltar), bool(correr)


def guardarDemo(nivelDemo, acciones, registros, infoFinal, ramFinal):
    carpeta = carpetaDemos / nivelDemo
    carpeta.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime('%Y%m%d_%H%M%S')
    exito = bool(infoFinal.get('exito', 0.0))
    ruta = carpeta / f"{marca}_{'exito' if exito else 'fallo'}.npz"
    meta = dict(nivel=nivelDemo, cuadrosPorAccion=cuadrosPorAccion, pasos=len(acciones), exito=exito,
                xMax=float(infoFinal['xMax']), mundoFinal=int(infoFinal['world']), nivelFinal=int(infoFinal['stage']),
                ramFinal=hashlib.sha256(ramFinal.tobytes()).hexdigest(),
                fecha=marca)
    registros = np.array(registros, dtype=np.int32).reshape(-1, 5)
    np.savez_compressed(ruta, acciones=np.array(acciones, dtype=np.uint8), x=registros[:, 0], y=registros[:, 1],
                        mundo=registros[:, 2], etapa=registros[:, 3], area=registros[:, 4], meta=json.dumps(meta))
    return ruta, meta


class Grabador:
    """Ventana para que una persona juegue y se guarde cada partida como secuencia de acciones."""

    def __init__(self, nivelDemo, fps):
        self.nivel = nivelDemo
        self.fps = fps
        pygame.init()
        pygame.joystick.init()
        self.control = pygame.joystick.Joystick(0) if pygame.joystick.get_count() > 0 else None
        # SCALED deja que SDL escale la ventana; ahorra escalar cada cuadro en la cpu
        self.ventana = pygame.display.set_mode((256, 240), pygame.SCALED)
        self.reloj = pygame.time.Clock()
        # sin corte por estancamiento: la persona puede detenerse a pensar
        self.env = crearEntorno(nivelDemo, limiteSinAvance=0)
        self.env.env.mostrarCuadro = self.dibujar
        self.nes = self.env.unwrapped
        self.salir = self.reiniciar = self.pausa = False
        self.intento = 0
        self.limpiarPulsaciones()

    def limpiarPulsaciones(self):
        # pulsaciones ocurridas entre dos lecturas; sin esto un toque corto de salto se pierde
        self.saltoPresionado = self.saltoSoltado = self.correrPresionado = self.huboEntrada = False

    def procesarEventos(self):
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                self.salir = True
            elif evento.type == pygame.WINDOWFOCUSLOST:
                # sin foco el teclado se lee como suelto y se grabarian pasos que nadie jugo
                self.pausa = True
            elif evento.type == pygame.KEYDOWN:
                self.huboEntrada = True
                if evento.key == pygame.K_ESCAPE:
                    self.salir = True
                elif evento.key == pygame.K_r:
                    self.reiniciar = True
                elif evento.key == pygame.K_p:
                    self.pausa = not self.pausa
                elif evento.key in teclasSalto:
                    self.saltoPresionado = True
                elif evento.key in teclasCorrer:
                    self.correrPresionado = True
            elif evento.type == pygame.KEYUP and evento.key in teclasSalto:
                self.saltoSoltado = True
            elif evento.type == pygame.JOYBUTTONDOWN:
                self.huboEntrada = True
                self.saltoPresionado |= evento.button == botonSalto
                self.correrPresionado |= evento.button == botonCorrer
            elif evento.type == pygame.JOYBUTTONUP and evento.button == botonSalto:
                self.saltoSoltado = True
            elif evento.type == pygame.JOYHATMOTION:
                self.huboEntrada = True
            elif evento.type == pygame.JOYDEVICEADDED and self.control is None:
                self.control = pygame.joystick.Joystick(evento.device_index)
                print('Control conectado.', flush=True)
            elif (evento.type == pygame.JOYDEVICEREMOVED and self.control is not None
                  and evento.instance_id == self.control.get_instance_id()):
                self.control = None
                self.pausa = True
                print('Control desconectado: el juego quedó en pausa.', flush=True)

    def accionActual(self):
        der, izq, aba, arr, saltar, correr = leerControles(self.control)
        if self.saltoSoltado and saltar:
            # se solto y se volvio a presionar dentro del mismo paso: un paso sin salto para que salte de nuevo
            saltar = False
        else:
            saltar = saltar or self.saltoPresionado
        correr = correr or self.correrPresionado
        self.limpiarPulsaciones()
        return combinarBotones(der, izq, aba, arr, int(saltar), int(correr))

    def dibujar(self):
        self.procesarEventos()
        imagen = pygame.image.frombuffer(self.nes.screen.copy().tobytes(), (256, 240), 'RGB')
        self.ventana.blit(imagen, (0, 0))
        pygame.display.flip()
        # tick normal usa sleep, que en windows se pasa varios milisegundos; busy loop mantiene el cuadro exacto
        self.reloj.tick_busy_loop(self.fps)

    def esperar(self, condicion, titulo):
        while condicion() and not (self.salir or self.reiniciar):
            pygame.display.set_caption(f'Mario {self.nivel} | {titulo}')
            self.procesarEventos()
            self.reloj.tick(30)

    def jugarIntento(self):
        self.intento += 1
        self.pausa = False
        self.env.reset()
        self.dibujar()
        # el intento empieza con la primera tecla o boton, asi no se graban pasos quietos al inicio
        self.limpiarPulsaciones()
        self.esperar(lambda: not (self.huboEntrada or any(leerControles(self.control))),
                     f'intento {self.intento} | presiona cualquier botón para empezar')
        acciones, registros = [], []
        info = {}
        while True:
            self.procesarEventos()
            self.esperar(lambda: self.pausa, 'PAUSA (P para seguir)')
            if self.salir or self.reiniciar:
                return None
            accion = self.accionActual()
            _, _, terminado, truncado, info = self.env.step(accion)
            acciones.append(accion)
            registros.append((info['x_pos'], info['y_pos'], info['world'], info['stage'], info['area']))
            pygame.display.set_caption(f"Mario {self.nivel} | intento {self.intento} | {nombresAcciones[accion]} | "
                                       f"x {info['x_pos']} | mundo {info['world']}-{info['stage']}")
            if terminado or truncado:
                return guardarDemo(self.nivel, acciones, registros, info, self.nes.ram.copy())

    def correr(self):
        print(f'Grabando el nivel {self.nivel}. Control: {"sí" if self.control else "no, solo teclado"}.', flush=True)
        print('I J K L o flechas para moverse, D para saltar, S para correr.')
        print('R reinicia el intento sin guardarlo, P pausa y Esc sale. Si la ventana pierde el foco, se pausa.')
        while not self.salir:
            self.reiniciar = False
            resultado = self.jugarIntento()
            if resultado:
                ruta, meta = resultado
                print(f"Intento {self.intento}: {'ÉXITO' if meta['exito'] else 'fallo'}, x máxima {meta['xMax']:.0f}, "
                      f"{meta['pasos']} pasos. Guardado en {ruta.name}", flush=True)
                pygame.time.wait(int(pausaAlTerminar * 1000))
        self.env.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description='Juega un nivel y graba la partida para entrenar por imitación.')
    parser.add_argument('--nivel', default=nivel)
    parser.add_argument('--fps', type=int, default=cuadrosPorSegundo, help='60 es la velocidad real del juego')
    args = parser.parse_args()
    Grabador(args.nivel, args.fps).correr()


if __name__ == '__main__':
    main()
