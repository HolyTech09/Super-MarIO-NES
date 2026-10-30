import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import gymnasium as gym
import gym_super_mario_bros  # registra los entornos de Mario en gymnasium
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT
from nes_py.wrappers import JoypadSpace

# parametros del entorno
cuadrosPorAccion = 4
tamanoImagen = 84
escalaRecompensa = 10.0
bonoExito = 50.0
castigoFracaso = 50.0
pasosSinAvanceMax = 300

# los niveles con warp no terminan en bandera: el exito es aparecer en otro mundo
destinoPorNivel = {
    '1-2': (4, 1),
    '4-2': (8, 1),
}
# pasado el tubo correcto del warp, avanzar a la derecha ya no paga; si no, conviene seguir de largo
# puede ser un numero o un limite por tipo de area (ram 0x74E: 1 exterior, 2 subterraneo)
limitePremioPorNivel = {
    # en 1-2 se llega al cuarto del warp por el techo y se cae por un hueco en x ~ 2990-3040, a la derecha de los
    # tres tubos; con el limite en el tubo 4 (2880) nada invitaba a correr por el techo hasta el hueco
    '1-2': 3010,
    # en 4-2 la enredadera sale del bloque en x ~ 1020 y seguir de largo lleva al warp del mundo 5. arriba, en el
    # cielo, x vuelve a empezar; como en 1-2, al cuarto del warp se entra por un hueco del techo en x ~ 957-989, a la
    # derecha del tubo 6, y luego se regresa al tubo 8 (x ~ 811)
    # la enredadera se agarra en x ~ 1031: con el tope en 1100 el agente corria por el piso hasta atorarse en x ~ 1139
    '4-2': {2: 1040, 1: 990},
}
# tramos de un area donde avanzar no paga: en el laberinto de 8-4 los caminos equivocados siguen a la derecha hasta
# que el juego regresa a mario al inicio del ciclo (x ~ 2570 y ~ 3838). sin esto, seguir de largo pagaba +120 y +375
# contra entrar al tubo correcto (x ~ 2437 y ~ 3451 en la partida de irving)
# las areas (101, 3) y (229, 3) se visitan dos veces en 8-4 y la x maxima se lleva por area: volver a (101, 3) en
# x ~ 1932 y llegar al castillo por el tubo del agua (x ~ 4152) pagaban +300 de golpe, pero solo si el episodio habia
# pasado antes por esa area (arranques antes de la foto ~40 de la demo). el premio dependia de la historia
zonasSinPremioPorNivel = {
    '8-4': [dict(area=(101, 3), xMin=2445, xMax=2650), dict(area=(101, 3), xMin=3465, xMax=3900),
            dict(area=(2, 3), xMin=3505, xMax=3900),
            dict(area=(101, 3), xMin=1900, xMax=1940), dict(area=(229, 3), xMin=4100, xMax=4160)],
}
# bonos que se pagan una vez por episodio al llegar a un punto clave de la ruta
# en 1-2 subir al techo del tramo final es la decision que lleva al warp; y > 255 es arriba de la pantalla
# en 4-2 la clave es hacer brotar la enredadera (objeto 0x2F en las ranuras de enemigos)
puntosControlPorNivel = {
    '1-2': [dict(xMin=2300, yMin=256, bono=20.0)],
    '4-2': [dict(xMin=900, yMin=0, objeto=0x2F, bono=20.0)],
}
# castigo por paso dentro de una zona; en 1-2 el agente bajaba del techo a la derecha del tubo 4 y se quedaba
# atorado contra el tubo 3 con el salto apretado, y el fracaso por estancamiento llegaba 300 pasos despues
zonasCastigoPorNivel = {
    '1-2': [dict(xMin=2890, yMax=200, castigo=1.0)],
    # en 4-2 todo el cuarto del warp (abajo del techo, y < 200) menos la parte del tubo 8 desde donde se puede entrar:
    # abajo solo funciona con x ~ 805-811, y el agente se quedaba en la orilla del tubo (x ~ 788), en el hueco junto a
    # la pared o en el piso entre los tubos 8 y 7, sin costo hasta el corte por estancamiento
    '4-2': [dict(xMin=760, xMax=800, yMax=200, tipoArea=1, castigo=1.0),
            dict(xMin=816, xMax=1000, yMax=200, tipoArea=1, castigo=1.0)],
    # en 8-4 los tubos del laberinto miden unos 40 pixeles pero abajo solo entra en una ventana de 9 (medida cuadro por
    # cuadro): x 2436-2444 en el tubo alto del primer tramo y 3396-3404 en el tubo que baja al agua, en (2, 3). se
    # cobra estar sobre cada tubo fuera de su ventana
    '8-4': [dict(area=(101, 3), tipoArea=3, xMin=2400, xMax=2436, yMin=180, yMax=999, castigo=1.0),
            dict(area=(101, 3), tipoArea=3, xMin=2444, xMax=2460, yMin=180, yMax=999, castigo=1.0),
            dict(area=(2, 3), tipoArea=3, xMin=3370, xMax=3396, yMin=170, yMax=999, castigo=1.0),
            dict(area=(2, 3), tipoArea=3, xMin=3404, xMax=3430, yMin=170, yMax=999, castigo=1.0)],
}
# bono por moneda dentro de una zona. en 4-2, para alcanzar el bloque de la enredadera hay que revelar tres bloques
# ocultos (x ~ 1001-1010, 1051-1057 y 1031-1045) y usarlos de escalon; la libreria paga +7 por cada uno y el agente,
# en vez de buscarlos, caminaba a la izquierda hasta el hoyo del elevador
bonoMonedasPorNivel = {
    '4-2': dict(tipoArea=2, xMin=990, xMax=1070, bono=30.0),
}
# zonas que terminan el episodio como fracaso, como caer a un hoyo. en 4-2, el hueco entre la pared izquierda del cuarto
# del warp y el tubo 8: el agente se pasaba del tubo, caia ahi y se quedaba saltando cientos de pasos; con el castigo
# por paso el costo llegaba tarde y repartido, y esos episodios llenaban las recolecciones
zonasFracasoPorNivel = {
    # la pared ocupa x ~ 766-781; mario en el hueco queda en x 782-796 sobre el piso (y = 79)
    '4-2': [dict(tipoArea=1, xMin=778, xMax=797, yMax=100)],
    # en el laberinto de 8-4, pasarse del tubo correcto lleva al ciclo; el regreso llegaba muchos pasos despues y el
    # agente nunca asociaba el error con el tubo. irving nunca pasa de x = 2438 y 3451 en (101, 3) ni de 3501 en (2, 3)
    # bajo el tubo alto, en el piso, los paratroopas matan a mario: tras 2.5 millones de pasos con la guia nueva, 0 de 90
    # partidas desde el inicio pasaban el tubo y casi todas morian ahi (x 2430-2450). irving pisa el piso solo hasta
    # x 2412: cae, golpea el bloque oculto, se sube y salta al tubo desde arriba
    '8-4': [dict(area=(101, 3), tipoArea=3, xMin=2460, xMax=2650), dict(area=(101, 3), tipoArea=3, xMin=3470, xMax=3900),
            dict(area=(2, 3), tipoArea=3, xMin=3510, xMax=3900),
            dict(area=(101, 3), tipoArea=3, xMin=2425, xMax=2460, yMax=100)],
}
# guias hacia un punto: dentro de cada region se paga cada pixel que mario se acerca a la x objetivo y se cobra cada
# uno que se aleja. el avance de la libreria solo paga nuevas x maximas a la derecha; si mario se pasa del tubo del
# warp, o del hueco por donde se entra al cuarto, nada lo invitaba a regresar
guiasPorNivel = {
    # dentro del cuarto del warp (abajo del techo); el tubo 4 de 1-2 se entra con x ~ 2855
    '1-2': [dict(tipoArea=2, xMin=2840, yMax=200, x=2856, peso=1.0)],
    # en 4-2 sobre el techo la guia apunta al hueco (x 957-989) y dentro del cuarto al centro del tubo 8 (x ~ 808), con
    # mas peso porque la ventana para entrar mide unos 6 pixeles. dentro del cuarto tambien cuenta la altura: el agente
    # se quedaba en el piso junto al tubo 8 (y = 79) y subirse a el (y = 127) no pagaba nada
    # en el subterraneo, junto a la enredadera, la guia apunta a donde irving la agarra (x ~ 1031) y hacia arriba: hay
    # que subirse a la plataforma (y = 159), saltar para que brote y trepar
    '4-2': [dict(tipoArea=2, xMin=950, x=1025, peso=1.0, y=300, pesoY=1.0),
            dict(tipoArea=1, xMin=700, yMin=200, x=973, peso=1.0),
            dict(tipoArea=1, xMin=760, yMax=200, x=808, peso=2.0, y=127, pesoY=1.0)],
    # en el laberinto de 8-4 cada decision apunta a donde irving deja el tramo: el tubo alto de x ~ 2437, el tubo de
    # x ~ 3451 y, en el area (2, 3), la bajada al agua en x ~ 3400 (a la izquierda de donde se llega)
    # en (2, 3) hay una planta pirana en el tubo: hay que acercarse y esperar a que baje. la guia pagaba hasta +237 por
    # acercarse y nunca se devolvia, asi que saltar sobre la planta y morir era la falla menos mala (11.5 contra 23.9
    # de entrar al agua, escalado). con devolverDesde, al fracasar se cobra lo que la guia habria pagado desde ese punto
    # (donde se cae a (2, 3)) hasta donde murio; depende solo del estado final, no de donde arranco el episodio
    # el tubo alto esta elevado: irving revela un bloque oculto, se sube a el, espera a que pasen los paratroopas y salta
    # al tubo. con peso 3 en x y 1 en y, el piso bajo el tubo (donde matan los paratroopas) valia mas que el bloque, y
    # correr y morir ahi rendia 73% de la ruta de irving; 0 de 90 partidas desde el inicio pasaban el tubo. con 1 en x y
    # 2.5 en y el bloque vale mas que el piso (correr y morir rinde 27%). la altura cuenta solo con mario parado en algo:
    # en el aire, el descuento pagaba subir antes de cobrar la bajada y brincar en el mismo lugar rendia mas que el bloque
    '8-4': [dict(area=(101, 3), tipoArea=3, xMin=2300, xMax=2650, x=2438, peso=1.0, y=191, pesoY=2.5,
                 alturaEnSuelo=True),
            dict(area=(101, 3), tipoArea=3, xMin=3300, xMax=3900, x=3451, peso=1.0, y=175, pesoY=1.0),
            dict(area=(2, 3), tipoArea=3, x=3400, peso=3.0, y=175, pesoY=1.0, devolverDesde=(3463, 127))],
}
saltoMaximoX = 16
# al caer a un hoyo la y de la libreria da la vuelta (de ~50 a ~252); la guia de altura lo cobraba como si mario hubiera
# subido 200 pixeles y en 4-2 caer al hoyo del elevador pagaba +200. un paso nunca sube o baja tanto
saltoMaximoY = 24
# el tipo de area (0x74E) cambia un cuadro antes que la x: durante estos cuadros un salto de x reinicia el maximo
cuadrosParaAsentarArea = 10
# un salto hacia adelante dentro de la misma area es un tubo que adelanta: en el laberinto de 8-4 el tubo correcto lleva
# de x ~ 2437 a 3128 y no pagaba nada, mientras que seguir de largo hasta x ~ 2560 (donde el juego regresa a mario al
# inicio del ciclo) pagaba +120. se paga como avance, con tope; los saltos hacia atras de los ciclos no pagan
premioSaltoMaximo = 300
# en 8-2 y 8-3 el curriculo se estanco al 10-30% y el inicio real (lakitu en 8-2) nunca se practicaba: desde ahi
# se ganaba 0 de 20. una parte fija de los episodios arranca siempre en el inicio real
probabilidadInicioReal = 0.15
# lo mismo con el final: al retroceder la frontera, el agente olvidaba el ultimo tramo (bowser en 8-4, el cuarto del
# warp en 4-2). una parte fija de los episodios arranca en el ultimo 10% de la demo
probabilidadTramoFinal = 0.1
tramoFinal = 0.1
# arranques priorizados, como prioritized level replay (jiang et al., 2021) pero con estados de arranque: una parte de
# los episodios arranca en estados de la demo poco antes de donde mas se ha muerto. en 8-1 un tercio de las muertes
# era en los mismos hoyos con plantas pirana (x ~ 3860) y ese tramo se practicaba igual que cualquier otro
probabilidadDificil = 0.2
ventanaDificil = 300
muertesRecordadas = 200
muertesMinimas = 30
# en el juego completo, al perder una vida mario reaparece en el punto de control del nivel (x = 1576 en 1-2 y 4-1) con
# el reloj lleno; ese estado nunca se veia al entrenar (un episodio termina al morir) y en la prueba de la ruta el agente
# se quedaba empujando un tubo hasta que se acababa el tiempo. el estado se genera una vez por proceso: se lleva la demo
# hasta fraccionReaparicion, se pone el reloj en 1 y se avanza hasta que mario reaparece. solo es para entrenar; en la
# exposicion el juego no se toca
probabilidadReaparicion = 0.1
fraccionReaparicion = 0.7
# el emulador es determinista y un nivel aislado siempre arranca en el mismo cuadro, con los enemigos en la misma fase;
# la politica memorizaba esos tiempos. en el juego completo cada nivel empieza en otra fase y el 8-1 ganaba 0 de 20
# (aislado 9 de 12; esperando 21 pasos antes de empezar, 0 de 12). como en dqn para atari (mnih et al., 2015), al
# arrancar desde el inicio real o la reaparicion se esperan de 0 a esperaInicialMaxima pasos sin accion
esperaInicialMaxima = 30
# el generador pseudoaleatorio del juego (7 bytes desde 0x7A7) decide cuando bowser lanza martillos y fuego, y el
# contador de cuadros (0x09) la fase de muchos enemigos. al cargar una foto de la demo ambos eran los de la partida de
# irving: frente a bowser la politica ganaba 91% con ellos y 77% con otros, porque despegaba siempre en la cima del
# salto de bowser, justo cuando lanza martillos. en estos niveles se sortean al arrancar en una foto. esperar sin
# accion no sirve en todas las fotos: en 151 de 175 mario va en el aire o corriendo y soltar los controles lo mata
# en 8-3 pasaba lo mismo con los hermanos martillo, cuyo salto y martillos dependen de ambos: desde las fotos donde ya
# se ven la politica pasaba 50 de 52 con la fase de la demo y 20 de 52 con otra, y los arranques dificiles repetian
# la fase resuelta. desde el inicio real, 55 de 67 fracasos eran martillos
nivelesConAzarEnFotos = ('8-4', '8-3')
# el sorteo no mueve a los enemigos que siguen su propio ciclo, como los paratroopas rojos bajo el tubo alto del 8-4:
# desde la foto 60 la politica afinada pasaba 8 de 8 sin espera y 2 de 11 esperando de 0 a 20 pasos. en las fotos donde
# mario esta parado en el suelo (ram 0x1D = 0 y velocidad 0x57 de 4 o menos) se espera al azar antes de jugar. en 8-3
# no: las fotos quietas 94-95 dejan a mario parado al alcance de los martillos (pasa 11 de 12 sin espera, 5 de 12 con)
nivelesConEsperaEnFotos = ('8-4',)
esperaEnFotosMaxima = 20
# en 8-4 se muere a la izquierda de donde se llega (el tubo al agua de (2, 3)) y en otra area que la foto previa, asi
# que la regla de ventanaDificil (muertes hasta 300 pixeles a la derecha, misma area) dejaba esas muertes sin ninguna
# foto y casi no elegia las fotos 70-83, las que fallan. esas muertes pesan sobre la foto de la demo mas cercana (misma
# area) y las anteriores
fotosAtrasDificilPorNivel = {'8-4': 20}
# el curriculo retrocedia solo si los episodios de la frontera ganaban el nivel completo; en 8-4, al 40%, el tramo
# nuevo se pasaba 40 de 40 veces pero el resto del nivel (planta, martillo, bowser) dejaba el exito en ~20% y el
# arranque no se movio en 20 millones de pasos. con una tolerancia, el episodio de la frontera cuenta como exito al
# llegar a la foto donde empieza el tramo ya dominado (misma area, x a esa distancia); el tramo final exige ganar
toleranciaMetaFronteraPorNivel = {'8-4': 48}
# con imitacion, el 8-4 pasaba el tubo al agua de (2, 3) 58 de 60 veces arrancando en las fotos de la demo y 14 de 36
# llegando desde el inicio real: la imitacion ajusto la politica a los estados exactos de irving, y al llegar distinto
# (empujando el tubo o pasandose a la izquierda) no corregia y la mataban los peces voladores. al entrar a estas areas
# se guarda el estado del emulador del propio episodio y una parte de los episodios arranca en una de esas llegadas,
# como go-explore (ecoffet et al., 2021), que regresa a estados que el propio agente ya visito
# en el agua pasaba lo mismo: de 12 llegadas desde el inicio real, 9 murieron en (2, 0) o (101, 0). se guarda una
# lista por area y al arrancar se elige primero el area
areasLlegadaPorNivel = {'8-4': [(2, 3), (2, 0), (101, 0)]}
probabilidadLlegada = 0.15
llegadasRecordadas = 30
# pasos dentro del area antes de guardar, para no guardar el cuadro de la transicion
pasosParaGuardarLlegada = 3
# en la ruta completa 8-4 se juega con el estado con que se llega de 8-3: otro marcador (~90 mil puntos, ~30 monedas),
# a veces brincando por el ultimo boton de 8-3, y con el resto de la memoria del juego distinta. el primer hoyo de lava
# se pasaba 96% en el nivel aislado y 66% desde las entradas de la ruta; con solo poner el marcador de la ruta en el
# nivel aislado bajaba a ~50%. una parte de los episodios arranca en entradas reales de la ruta o en la reaparicion
# tras morir ahi. cada proceso las reconstruye repitiendo las acciones guardadas en el juego completo
# con 25% de estos arranques, tras ~1 millon de pasos la ruta seguia igual (50 intentos de una vida desde las
# entradas: 20 pasan el primer hoyo y 9-13 llegan al tubo; el control, 27 y 9). en la exposicion solo importa la ruta:
# se sube a 50%
archivoEntradasRutaPorNivel = {'8-4': 'entradasRuta.json'}
probabilidadEntradaRuta = 0.5
entradasRutaPorProceso = 6
carpetaDemostraciones = Path(__file__).resolve().parent.parent / 'demostraciones'


def potencialGuia(guia, x, y):
    # menos la distancia ponderada al objetivo de la guia; acercarse paga la diferencia
    potencial = -guia['peso'] * abs(x - guia['x'])
    if 'y' in guia:
        potencial -= guia['pesoY'] * abs(y - guia['y'])
    return potencial


class MarioPreprocesado(gym.Wrapper):
    """Repite cada accion varios cuadros y entrega la imagen en gris de 84x84."""

    def __init__(self, env, cuadros=cuadrosPorAccion, tamano=tamanoImagen, xLimitePremio=None, zonasSinPremio=()):
        super().__init__(env)
        self.cuadros = cuadros
        self.tamano = tamano
        self.xLimitePremio = xLimitePremio
        self.zonasSinPremio = zonasSinPremio
        self.observation_space = gym.spaces.Box(0, 255, (tamano, tamano, 1), np.uint8)
        self.penultimo = np.zeros((240, 256), np.uint8)
        self.ultimo = np.zeros((240, 256), np.uint8)
        self.reiniciarAvance(None, 0)
        # el grabador de demostraciones usa esta funcion para dibujar cada cuadro
        self.mostrarCuadro = None

    def claveArea(self):
        # 0x750 es el puntero del area y cambia con cada tubo o enredadera, pero apunta al destino antes de llegar:
        # en 4-2 cambia a mitad del subterraneo. 0x74E (tipo de area) cambia hasta que la nueva area se carga, asi que
        # la pareja separa bien las dos
        ram = self.env.unwrapped.ram
        return int(ram[0x750]), int(ram[0x74E])

    def reiniciarAvance(self, clave, x):
        self.xMaxPorArea = {clave: x}
        self.areaNueva = [clave, cuadrosParaAsentarArea]
        self.xCuadroAnterior = x
        # MetaDelNivel lo usa para el corte por estancamiento
        self.huboAvance = False

    def avancePorArea(self, x):
        # la libreria paga nuevas x maximas de todo el nivel; cuando x vuelve a empezar (el cielo de 4-2, el agua de
        # 8-4) no pagaba nada. aqui la x maxima se lleva por area
        clave = self.claveArea()
        anterior, self.xCuadroAnterior = self.xCuadroAnterior, x
        if clave not in self.xMaxPorArea:
            # llegar a un area nueva cuenta como avance, pero no paga
            self.xMaxPorArea[clave] = x
            self.areaNueva = [clave, 0]
            self.huboAvance = True
            return 0.0
        if self.areaNueva[0] == clave and self.areaNueva[1] < cuadrosParaAsentarArea:
            self.areaNueva[1] += 1
            if abs(x - anterior) > saltoMaximoX:
                self.xMaxPorArea[clave] = x
                return 0.0
        maximo = self.xMaxPorArea[clave]
        if x <= maximo:
            return 0.0
        self.xMaxPorArea[clave] = x
        self.huboAvance = True
        limite = self.xLimitePremio
        if isinstance(limite, dict):
            limite = limite.get(clave[1])
        if limite is not None and x > limite:
            return 0.0
        if any(z['area'] == clave and z['xMin'] <= x <= z['xMax'] for z in self.zonasSinPremio):
            return 0.0
        return float(min(x - maximo, premioSaltoMaximo))

    def capturar(self, destino):
        # el emulador entrega una vista sin copiar, por eso se copia directo en gris
        self.env.unwrapped.observation('grayscale', output=destino)

    def reducir(self, imagen):
        chica = cv2.resize(imagen, (self.tamano, self.tamano), interpolation=cv2.INTER_AREA)
        return chica[:, :, None]

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        self.reiniciarAvance(self.claveArea(), info['x_pos'])
        self.capturar(self.ultimo)
        return self.reducir(self.ultimo), info

    def step(self, accion):
        recompensaTotal = 0.0
        terminado = truncado = False
        self.huboAvance = False
        for i in range(self.cuadros):
            _, _, terminado, truncado, info = self.env.step(accion)
            # se rearma la recompensa de la libreria con sus componentes, cambiando su avance por el avance por area
            # el recorte de la libreria (+-15 por cuadro) se aplica a sus componentes; el avance va aparte para que un
            # tubo que adelanta pague completo
            componentes = info['reward_components']
            recompensa = float(np.clip(sum(v for k, v in componentes.items() if k != 'progress'), -15, 15))
            recompensaTotal += recompensa + self.avancePorArea(info['x_pos'])
            if self.mostrarCuadro:
                self.mostrarCuadro()
            if i == self.cuadros - 2:
                self.capturar(self.penultimo)
            if terminado or truncado:
                break
        self.capturar(self.ultimo)
        # el NES hace parpadear sprites; el maximo de dos cuadros evita que desaparezcan
        if i == self.cuadros - 1:
            imagen = np.maximum(self.penultimo, self.ultimo)
        else:
            imagen = self.ultimo
        return self.reducir(imagen), recompensaTotal, terminado, truncado, info


class MetaDelNivel(gym.Wrapper):
    """Define exito, fracaso y recompensa final segun el nivel que se entrena."""

    def __init__(self, env, nivel, limiteSinAvance=pasosSinAvanceMax):
        super().__init__(env)
        self.nivel = nivel
        self.destino = destinoPorNivel.get(nivel)
        self.limiteSinAvance = limiteSinAvance
        self.pasosSinAvance = 0
        self.xMax = 0
        self.puntosControl = puntosControlPorNivel.get(nivel, [])
        self.puntosAlcanzados = set()
        self.zonasCastigo = zonasCastigoPorNivel.get(nivel, [])
        self.guias = guiasPorNivel.get(nivel, [])
        self.zonasFracaso = zonasFracasoPorNivel.get(nivel, [])
        self.bonoMonedas = bonoMonedasPorNivel.get(nivel)
        self.monedas = 0
        self.xAnterior = None
        self.ySuelo = None

    def premioMonedas(self, info):
        anteriores, self.monedas = self.monedas, info['coins']
        zona = self.bonoMonedas
        # las monedas dan la vuelta en 100; esa vuelta no cuenta
        if zona is None or not 0 < info['coins'] - anteriores < 10:
            return 0.0
        if (int(self.env.unwrapped.ram[0x74E]) == zona['tipoArea']
                and zona['xMin'] <= info['x_pos'] <= zona['xMax']):
            return zona['bono'] * (info['coins'] - anteriores)
        return 0.0

    def premioAcercarse(self, info):
        x, y = info['x_pos'], info['y_pos']
        # altura de la ultima vez que mario estuvo parado en algo (0x1D = 0 es en el suelo)
        if int(self.env.unwrapped.ram[0x1D]) == 0 or self.ySuelo is None:
            self.ySuelo = y
        tipoArea = int(self.env.unwrapped.ram[0x74E])
        area = self.areaActual()
        region = next((i for i, g in enumerate(self.guias)
                       if g['tipoArea'] == tipoArea and g.get('area', area) == area
                       and g.get('xMin', 0) <= x <= g.get('xMax', 99999)
                       and g.get('yMin', -999) <= y < g.get('yMax', 999)), None)
        yGuia = self.ySuelo if region is not None and self.guias[region].get('alturaEnSuelo') else y
        anterior, self.xAnterior = self.xAnterior, (None if region is None else (region, x, y, yGuia))
        # al pasar de una region a otra cambia el objetivo; un salto grande de x es un cambio de area o un arranque nuevo
        if (region is None or anterior is None or anterior[0] != region or abs(x - anterior[1]) > saltoMaximoX
                or abs(y - anterior[2]) > saltoMaximoY or info['is_dying'] or info['is_dead']):
            return 0.0
        guia = self.guias[region]
        return potencialGuia(guia, x, yGuia) - potencialGuia(guia, anterior[1], anterior[3])

    def devolverGuia(self):
        # al fracasar dentro de una region con devolverDesde se cobra lo que su guia paga desde ese punto hasta donde
        # termino el episodio; si quedo mas lejos del objetivo que ese punto no se regala nada
        if self.xAnterior is None:
            return 0.0
        region, x, _, yGuia = self.xAnterior
        guia = self.guias[region]
        if 'devolverDesde' not in guia:
            return 0.0
        return max(0.0, potencialGuia(guia, x, yGuia) - potencialGuia(guia, *guia['devolverDesde']))

    def areaActual(self):
        return self.env.claveArea()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.pasosSinAvance = 0
        self.xMax = info['x_pos']
        self.puntosAlcanzados = set()
        self.xAnterior = self.ySuelo = None
        self.monedas = info['coins']
        return obs, info

    def cumplePunto(self, punto, info):
        if info['x_pos'] < punto['xMin'] or info['y_pos'] < punto['yMin']:
            return False
        return 'objeto' not in punto or punto['objeto'] in info['enemy_types']

    def bonoPuntosControl(self, info):
        bono = 0.0
        for i, punto in enumerate(self.puntosControl):
            if i not in self.puntosAlcanzados and self.cumplePunto(punto, info):
                self.puntosAlcanzados.add(i)
                bono += punto['bono']
        return bono

    def reiniciarDesde(self, foto):
        """Empieza el episodio en un estado guardado del emulador en lugar del inicio del nivel."""
        nes = self.env.unwrapped
        nes.load_state(foto)
        # la libreria lleva sus propios contadores de recompensa; se alinean con el estado cargado
        nes._did_reset()
        info = nes._get_info()
        preprocesado = self.env
        preprocesado.reiniciarAvance(preprocesado.claveArea(), info['x_pos'])
        preprocesado.capturar(preprocesado.ultimo)
        self.pasosSinAvance = 0
        self.xMax = info['x_pos']
        # si el estado guardado ya cumple un punto de control, ese bono no se paga en este episodio
        self.puntosAlcanzados = {i for i, p in enumerate(self.puntosControl) if self.cumplePunto(p, info)}
        self.xAnterior = self.ySuelo = None
        self.monedas = info['coins']
        return preprocesado.reducir(preprocesado.ultimo), info

    def step(self, accion):
        obs, recompensa, terminado, truncado, info = self.env.step(accion)
        mundoNivel = (info['world'], info['stage'])
        objetivo = (info['target_world'], info['target_stage'])

        if self.destino is not None:
            # en el entorno de un nivel el juego sigue en el mundo nuevo tras el warp
            exito = mundoNivel == self.destino
            if mundoNivel != objetivo:
                terminado = True
            elif info['flag_get']:
                exito = False
            if exito:
                # el reloj del mundo nuevo es menor y la libreria lo cobra como tiempo perdido
                recompensa = max(recompensa, 0.0)
        else:
            exito = info['flag_get'] and mundoNivel == objetivo

        recompensa += self.bonoPuntosControl(info) + self.premioMonedas(info)
        if not exito:
            recompensa += self.premioAcercarse(info)
        tipoArea = int(self.env.unwrapped.ram[0x74E])
        for zona in self.zonasCastigo:
            if (zona['xMin'] < info['x_pos'] < zona.get('xMax', 99999)
                    and zona.get('yMin', -999) <= info['y_pos'] < zona['yMax']
                    and zona.get('tipoArea', tipoArea) == tipoArea
                    and zona.get('area', self.areaActual()) == self.areaActual()):
                recompensa -= zona['castigo']
        for zona in self.zonasFracaso:
            if (zona['xMin'] < info['x_pos'] < zona['xMax'] and info['y_pos'] < zona.get('yMax', 999)
                    and zona['tipoArea'] == tipoArea and zona.get('area', self.areaActual()) == self.areaActual()
                    and not exito):
                terminado = True

        # x se reinicia al cambiar de area, asi que el avance se mide por area (lo lleva MarioPreprocesado)
        self.xMax = max(self.xMax, info['x_pos'])
        if self.env.huboAvance:
            self.pasosSinAvance = 0
        else:
            self.pasosSinAvance += 1
        if self.limiteSinAvance and self.pasosSinAvance >= self.limiteSinAvance and not terminado:
            # atorarse es un fracaso, no un limite de tiempo: sin bootstrap del valor
            terminado = True

        if terminado or truncado:
            recompensa += bonoExito if exito else -castigoFracaso - self.devolverGuia()
            info['is_success'] = bool(exito)
            info['exito'] = float(exito)
            info['xMax'] = float(self.xMax)
        return obs, recompensa / escalaRecompensa, terminado, truncado, info


class InicioDesdeDemo(gym.Wrapper):
    """Curriculo inverso (Florensa et al., 2017): los episodios arrancan en estados de una demostracion.

    Al principio solo se arranca cerca de la meta; fijarInicio va moviendo el arranque hacia el inicio real.
    Los estados del emulador no se pueden pasar entre procesos, asi que cada proceso repite la demo una vez.
    """

    def __init__(self, env, acciones, cadaCuantos=4, semilla=None, probabilidadFrontera=0.5, entradasRuta=True):
        super().__init__(env)
        self.generador = np.random.default_rng(semilla)
        self.probabilidadFrontera = probabilidadFrontera
        self.fotos = []
        # area y x de cada foto, para saber cuales quedan poco antes de un punto donde se muere seguido
        self.posicionFotos = []
        # fotos con mario parado en el suelo, donde esperar sin accion da un estado que tambien se ve al jugar
        self.fotoQuieta = []
        self.muertes = deque(maxlen=muertesRecordadas)
        # la demo se graba sin corte por estancamiento, asi que se repite igual
        limite, env.limiteSinAvance = env.limiteSinAvance, 0
        env.reset()
        nes = env.unwrapped
        info = {}
        for i, accion in enumerate(acciones):
            if i % cadaCuantos == 0:
                self.fotos.append(nes.dump_state())
                self.posicionFotos.append((env.areaActual(), int(nes._x_position)))
                self.fotoQuieta.append(int(nes.ram[0x1D]) == 0 and abs(int(np.int8(nes.ram[0x57]))) <= 4)
            _, _, terminado, truncado, info = env.step(int(accion))
            if terminado or truncado:
                break
        env.limiteSinAvance = limite
        if not info.get('exito'):
            print(f'Aviso: la demo no termina en éxito al repetirla; el currículo arranca en x={info.get("x_pos")}',
                  flush=True)
        self.fotoReaparicion = self.generarReaparicion(env)
        self.fraccion = 1.0
        self.indiceMinimo = len(self.fotos) - 1
        self.indiceAnterior = len(self.fotos)
        self.etapa = 0
        self.inicioEpisodio = (0, 0, False)
        self.azarEnFotos = env.nivel in nivelesConAzarEnFotos
        self.esperaEnFotos = env.nivel in nivelesConEsperaEnFotos
        self.fotosAtrasDificil = fotosAtrasDificilPorNivel.get(env.nivel)
        self.toleranciaMeta = toleranciaMetaFronteraPorNivel.get(env.nivel)
        self.meta = None
        self.llegoMeta = False
        self.areasLlegada = areasLlegadaPorNivel.get(env.nivel, [])
        self.llegadas = {area: deque(maxlen=llegadasRecordadas) for area in self.areasLlegada}
        self.areaPrevia = None
        self.pasosEnArea = 0
        archivo = archivoEntradasRutaPorNivel.get(env.nivel) if entradasRuta else None
        self.entradasRuta = self.generarEntradasRuta(env, carpetaDemostraciones / env.nivel / archivo) if archivo else []

    def generarReaparicion(self, env):
        nes = env.unwrapped
        nes.load_state(self.fotos[int(fraccionReaparicion * (len(self.fotos) - 1))])
        vidas = nes._life
        # el reloj son tres digitos en 0x7F8-0x7FA; con 001 mario muere por tiempo en el siguiente tic
        nes.ram[0x07F8], nes.ram[0x07F9], nes.ram[0x07FA] = 0, 0, 1
        for _ in range(1200):
            nes._frame_advance(0)
            # 0x0E = 8 es mario controlable; 0x770 = 1 es el juego en curso (no la pantalla de vidas)
            if nes._life != vidas and int(nes.ram[0x000E]) == 8 and int(nes.ram[0x0770]) == 1:
                break
        else:
            return None
        foto = nes.dump_state() if nes._x_position > 40 else None
        env.reset()
        # sin punto de control (el mundo 8) se reaparece en el inicio, que ya se practica
        return foto

    def generarEntradasRuta(self, env, archivo):
        # el juego completo como lo juega corridaCompleta.py; los estados se cargan despues en el entorno del nivel
        with open(archivo, encoding='utf-8') as f:
            entradas = json.load(f)['entradas']
        elegidas = self.generador.choice(len(entradas), size=min(entradasRutaPorProceso, len(entradas)), replace=False)
        completo = MarioPreprocesado(JoypadSpace(gym.make('SuperMarioBros-v0'), COMPLEX_MOVEMENT))
        nes = completo.unwrapped
        mundo, etapa = (int(n) for n in env.nivel.split('-'))
        estados = []
        for i in elegidas:
            entrada = entradas[int(i)]
            alineaciones = set(entrada['alineaciones'])
            completo.reset()
            for paso, accion in enumerate(entrada['acciones']):
                completo.step(accion)
                if paso in alineaciones:
                    nes._frame_advance(0)
            if (nes._world, nes._stage) != (mundo, etapa) or nes._life + 1 != entrada['vidas']:
                print(f'Aviso: la entrada de la semilla {entrada["semilla"]} no se repitio igual', flush=True)
                continue
            estados.append(nes.dump_state())
            # la reaparicion tras perder una vida en el nivel, como en generarReaparicion
            vidas = nes._life
            if vidas == 0:
                continue
            nes.ram[0x07F8], nes.ram[0x07F9], nes.ram[0x07FA] = 0, 0, 1
            for _ in range(1200):
                nes._frame_advance(0)
                if nes._life != vidas and int(nes.ram[0x000E]) == 8 and int(nes.ram[0x0770]) == 1:
                    estados.append(nes.dump_state())
                    break
            else:
                print(f'Aviso: sin reaparicion para la semilla {entrada["semilla"]}', flush=True)
        # los estados de nes-py apuntan a memoria del emulador que los genero: si se libera, cargarlos en otro emulador
        # ejecuta basura o truena (access violation al primer paso). el juego completo vive lo que viva este wrapper
        self.juegoCompleto = completo
        return estados

    def fijarInicio(self, fraccion):
        # fraccion 1 arranca en el ultimo estado guardado y 0 permite arrancar desde el inicio del nivel
        self.fraccion = fraccion
        self.indiceAnterior = self.indiceMinimo
        self.indiceMinimo = int(round(fraccion * (len(self.fotos) - 1)))
        self.etapa += 1

    def reset(self, **kwargs):
        obs, info = self.arrancar(**kwargs)
        # el area donde empieza el episodio no cuenta como llegada: el contador ya paso de pasosParaGuardarLlegada y
        # vuelve a cero solo al cambiar de area
        self.areaPrevia, self.pasosEnArea = self.env.areaActual(), pasosParaGuardarLlegada
        return obs, info

    def arrancar(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # la frontera es el tramo recien agregado; ahi se decide si el arranque puede retroceder otra vez
        hayFrontera = self.indiceMinimo < self.indiceAnterior
        sorteo = self.generador.random()
        probabilidadInicio = 0.5 if self.indiceMinimo == 0 else probabilidadInicioReal
        inicioTramoFinal = int(round((1 - tramoFinal) * (len(self.fotos) - 1)))
        cuentaFrontera = True
        self.meta, self.llegoMeta = None, False
        if self.fotoReaparicion is not None and self.generador.random() < probabilidadReaparicion:
            self.inicioEpisodio = (-1, self.etapa, False)
            obs, info = self.env.reiniciarDesde(self.fotoReaparicion)
            return esperarAlInicio(self.env, self.generador, obs, info)
        # sin llegadas ni entradas de la ruta no se sortea, para no cambiar los arranques de los demas niveles
        conLlegadas = [lista for lista in self.llegadas.values() if lista]
        if conLlegadas and self.generador.random() < probabilidadLlegada:
            self.inicioEpisodio = (-2, self.etapa, False)
            lista = conLlegadas[int(self.generador.integers(len(conLlegadas)))]
            return self.arrancarEnEstado(lista[int(self.generador.integers(len(lista)))])
        if self.entradasRuta and self.generador.random() < probabilidadEntradaRuta:
            self.inicioEpisodio = (-3, self.etapa, False)
            obs, info = self.arrancarEnEstado(self.entradasRuta[int(self.generador.integers(len(self.entradasRuta)))])
            # como la espera de la alineacion en la ruta
            return esperarAlInicio(self.env, self.generador, obs, info)
        if sorteo < probabilidadInicio:
            indice = 0
        elif sorteo < probabilidadInicio + probabilidadTramoFinal and self.indiceMinimo < inicioTramoFinal:
            indice = int(self.generador.integers(inicioTramoFinal, len(self.fotos)))
        elif (sorteo < probabilidadInicio + probabilidadTramoFinal + probabilidadDificil
              and len(self.muertes) >= muertesMinimas):
            indice = self.indiceDificil()
            # estos arranques se eligen por dificiles; contarlos sesgaria la decision del curriculo
            cuentaFrontera = False
        elif hayFrontera and self.generador.random() < self.probabilidadFrontera:
            indice = int(self.generador.integers(self.indiceMinimo, self.indiceAnterior))
        else:
            indice = int(self.generador.integers(self.indiceMinimo, len(self.fotos)))
        self.inicioEpisodio = (indice, self.etapa,
                               cuentaFrontera and self.indiceMinimo <= indice < self.indiceAnterior)
        # la meta del tramo nuevo es la foto donde empieza el tramo ya dominado; en el tramo final se exige ganar
        # (la ultima foto queda a unos pixeles de donde mata bowser)
        if self.toleranciaMeta is not None and self.inicioEpisodio[2] and self.indiceAnterior <= inicioTramoFinal:
            self.meta = self.posicionFotos[self.indiceAnterior]
            areaInicio, xInicio = self.posicionFotos[indice]
            if areaInicio == self.meta[0] and abs(xInicio - self.meta[1]) <= self.toleranciaMeta:
                # la foto ya queda dentro de la meta: el episodio no dice nada del tramo nuevo y no cuenta
                self.meta = None
                self.inicioEpisodio = (indice, self.etapa, False)
        if indice == 0:
            return esperarAlInicio(self.env, self.generador, obs, info)
        obs, info = self.arrancarEnFoto(indice)
        if self.esperaEnFotos and self.fotoQuieta[indice]:
            for _ in range(int(self.generador.integers(0, esperaEnFotosMaxima + 1))):
                obs, _, terminado, truncado, info = self.env.step(0)
                if terminado or truncado:
                    # si muere esperando se arranca sin espera; env.reset() regresaria al inicio real
                    return self.arrancarEnFoto(indice)
        return obs, info

    def arrancarEnFoto(self, indice):
        return self.arrancarEnEstado(self.fotos[indice])

    def arrancarEnEstado(self, estado):
        obs, info = self.env.reiniciarDesde(estado)
        if self.azarEnFotos:
            ram = self.env.unwrapped.ram
            for k in range(7):
                # el registro nunca queda en cero
                ram[0x7A7 + k] = int(self.generador.integers(1, 256))
            ram[0x09] = int(self.generador.integers(0, 256))
        return obs, info

    def indiceDificil(self):
        if self.fotosAtrasDificil is not None:
            return self.indiceAntesDeMuertes()
        # peso de cada foto: muertes recientes en la misma area hasta ventanaDificil pixeles mas adelante
        pesos = np.zeros(len(self.fotos))
        for i in range(self.indiceMinimo, len(self.fotos)):
            area, x = self.posicionFotos[i]
            pesos[i] = sum(1 for areaMuerte, xMuerte in self.muertes
                           if areaMuerte == area and 0 <= xMuerte - x <= ventanaDificil)
        if pesos.sum() == 0:
            return int(self.generador.integers(self.indiceMinimo, len(self.fotos)))
        return int(self.generador.choice(len(self.fotos), p=pesos / pesos.sum()))

    def indiceAntesDeMuertes(self):
        # cada muerte pesa como en la regla de ventanaDificil; solo si esa regla no le da ninguna foto pesa sobre la
        # foto mas cercana de su area y las fotosAtrasDificil anteriores (desde indiceMinimo). repartir todas las
        # muertes asi le quitaba la mitad de los arranques dificiles al tubo alto, donde las fotos estan muy juntas
        pesos = np.zeros(len(self.fotos))
        for areaMuerte, xMuerte in self.muertes:
            enVentana = [i for i in range(self.indiceMinimo, len(self.fotos))
                         if self.posicionFotos[i][0] == areaMuerte
                         and 0 <= xMuerte - self.posicionFotos[i][1] <= ventanaDificil]
            if enVentana:
                pesos[enVentana] += 1
                continue
            candidatas = [i for i, (area, _) in enumerate(self.posicionFotos) if area == areaMuerte]
            if candidatas:
                cercana = min(candidatas, key=lambda i: (abs(self.posicionFotos[i][1] - xMuerte), -i))
                pesos[max(self.indiceMinimo, cercana - self.fotosAtrasDificil):cercana + 1] += 1
        if pesos.sum() == 0:
            return int(self.generador.integers(self.indiceMinimo, len(self.fotos)))
        return int(self.generador.choice(len(self.fotos), p=pesos / pesos.sum()))

    def step(self, accion):
        obs, recompensa, terminado, truncado, info = self.env.step(accion)
        if self.meta is not None and not self.llegoMeta:
            area, x = self.meta
            self.llegoMeta = self.env.areaActual() == area and abs(info['x_pos'] - x) <= self.toleranciaMeta
        if self.areasLlegada:
            area = self.env.areaActual()
            if area != self.areaPrevia:
                self.areaPrevia, self.pasosEnArea = area, 0
            self.pasosEnArea += 1
            if (area in self.llegadas and self.pasosEnArea == pasosParaGuardarLlegada
                    and not (terminado or truncado or info.get('is_dying'))):
                self.llegadas[area].append(self.env.unwrapped.dump_state())
        if terminado or truncado:
            # el curriculo decide con exitoFrontera; sin meta es igual al exito
            info['exitoFrontera'] = float(bool(info.get('exito')) or self.llegoMeta)
            info['indiceInicio'], info['etapaCurriculo'], info['enFrontera'] = self.inicioEpisodio
            # las muertes desde una llegada (-2) o una entrada de la ruta (-3) no cuentan: empujarian los arranques
            # dificiles a fotos de irving (con su marcador y su estado) que la politica ya pasa
            if not info.get('exito') and self.inicioEpisodio[0] not in (-2, -3):
                self.muertes.append((self.env.areaActual(), int(info['x_pos'])))
        return obs, recompensa, terminado, truncado, info


def esperarAlInicio(env, generador, obs, info):
    """Pasos sin accion al empezar, para que los enemigos no esten siempre en la misma fase."""
    for _ in range(int(generador.integers(0, esperaInicialMaxima + 1))):
        obs, _, terminado, truncado, info = env.step(0)
        if terminado or truncado:
            return env.reset()
    return obs, info


class EsperaAlInicio(gym.Wrapper):
    """Para entornos sin demo (evaluacion o niveles sin curriculo): espera al azar en cada reinicio."""

    def __init__(self, env, semilla=None):
        super().__init__(env)
        self.generador = np.random.default_rng(semilla)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return esperarAlInicio(self.env, self.generador, obs, info)


def crearEntorno(nivel='1-1', modoRender=None, limiteSinAvance=pasosSinAvanceMax, accionesDemo=None, semilla=None,
                 esperaInicial=False, entradasRuta=True):
    # limiteSinAvance=0 desactiva el corte, por ejemplo al repetir demostraciones humanas
    # entradasRuta=False evita repetir las entradas de la ruta (1-2 minutos) donde no se entrena
    env = gym.make(f'SuperMarioBros-{nivel}-v0', render_mode=modoRender)
    env = JoypadSpace(env, COMPLEX_MOVEMENT)
    env = MarioPreprocesado(env, xLimitePremio=limitePremioPorNivel.get(nivel),
                            zonasSinPremio=zonasSinPremioPorNivel.get(nivel, ()))
    env = MetaDelNivel(env, nivel, limiteSinAvance)
    if accionesDemo is not None:
        # con demo la espera la hace InicioDesdeDemo, solo en el inicio real y la reaparicion
        env = InicioDesdeDemo(env, accionesDemo, semilla=semilla, entradasRuta=entradasRuta)
    elif esperaInicial:
        env = EsperaAlInicio(env, semilla)
    return env
