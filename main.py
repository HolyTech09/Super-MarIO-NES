# punto de entrada del proyecto: abre un menu con todo lo que se puede ejecutar
# uso: python main.py                 (menu)
#      python main.py campeon         (corrida completa de la exposicion, semilla 85)
#      python main.py evolucion       (una partida por version del entrenamiento desde cero del 1-1)
#      python main.py nivel 4-2       (el agente juega un nivel sin fin)
#      python main.py entrenar 1-1    (entrena un nivel desde cero en experimentos/)
import argparse
import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

# parametros
semillaCampeon = 85
nivelesRuta = ['1-1', '1-2', '4-1', '4-2', '8-1', '8-2', '8-3', '8-4']
videoRespaldo = 'videos/corrida_interfaz_semilla85_sonido.mp4'
# sin sonido: la pista no incluye las pausas entre partidas y se desfasa
videoEvolucion = 'videos/evolucion_1-1.mp4'

carpetaRaiz = Path(__file__).resolve().parent
carpetaCodigo = carpetaRaiz / 'codigo'
pythonProyecto = carpetaRaiz / '.venv' / 'Scripts' / 'python.exe'


def asegurarEntorno():
    # si se abre con otro python, se vuelve a lanzar con el del entorno virtual, que tiene las librerias exactas
    if pythonProyecto.exists() and Path(sys.executable).resolve() != pythonProyecto.resolve():
        sys.exit(subprocess.call([str(pythonProyecto), str(Path(__file__).resolve()), *sys.argv[1:]]))


def comandos(accion, nivel=None):
    python = sys.executable
    return {
        # sin --episodios ni --video, para que Reiniciar repita la misma corrida
        'campeon': [python, 'presentacion.py', '--corrida', '--estocastica', '--semilla', str(semillaCampeon)],
        'evolucion': [python, 'presentacion.py', '--evolucion'],
        'nivel': [python, 'presentacion.py', '--nivel', nivel or '1-1', '--estocastica'],
        'entrenar': [python, 'entrenar.py', '--nivel', nivel or '1-1', '--variante', 'desde_main'],
        'evaluar': [python, 'compararModelos.py', nivel or '1-1', str(carpetaRaiz / 'modelos' / 'finales' / f'{nivel or "1-1"}.zip')],
    }[accion]


def ejecutar(accion, nivel=None, esperar=True):
    comando = comandos(accion, nivel)
    print('>', ' '.join(comando[1:]), flush=True)
    if esperar:
        return subprocess.call(comando, cwd=carpetaCodigo)
    # en una consola aparte para ver el avance del entrenamiento o la evaluacion
    subprocess.Popen(comando, cwd=carpetaCodigo, creationflags=subprocess.CREATE_NEW_CONSOLE)


def abrirArchivo(relativa):
    ruta = carpetaRaiz / relativa
    if ruta.exists():
        os.startfile(ruta)
    else:
        messagebox.showwarning('Super MarI/O NES', f'No se encontró {relativa}')


def menu():
    raiz = tk.Tk()
    raiz.title('Super MarI/O NES')
    raiz.resizable(False, False)
    marco = ttk.Frame(raiz, padding=12)
    marco.pack()

    ttk.Label(marco, text='Agente PPO + CNN que termina Super Mario Bros (NES)').pack(anchor='w')
    ttk.Label(marco, text='Ruta 1-1, 1-2, 4-1, 4-2, 8-1, 8-2, 8-3, 8-4').pack(anchor='w', pady=(0, 8))

    def lanzar(accion, nivel=None, esperar=False):
        # la ventana del juego se abre aparte y el menu sigue disponible
        if esperar:
            raiz.withdraw()
            ejecutar(accion, nivel)
            raiz.deiconify()
        else:
            ejecutar(accion, nivel, esperar=False)

    exposicion = ttk.LabelFrame(marco, text='Exposición', padding=8)
    exposicion.pack(fill='x')
    ttk.Button(exposicion, text='1. Evolución del agente (1-1, de la red sin entrenar a la final)',
               command=lambda: lanzar('evolucion', esperar=True)).pack(fill='x', pady=2)
    ttk.Button(exposicion, text=f'2. Corrida del campeón (juego completo, semilla {semillaCampeon})',
               command=lambda: lanzar('campeon', esperar=True)).pack(fill='x', pady=2)

    nivelElegido = tk.StringVar(value='1-1')
    porNivel = ttk.LabelFrame(marco, text='Por nivel', padding=8)
    porNivel.pack(fill='x', pady=(8, 0))
    fila = ttk.Frame(porNivel)
    fila.pack(fill='x')
    ttk.Label(fila, text='Nivel:').pack(side='left')
    ttk.Combobox(fila, textvariable=nivelElegido, values=nivelesRuta, width=6, state='readonly').pack(side='left', padx=6)
    ttk.Button(porNivel, text='Ver jugar al agente en el nivel',
               command=lambda: lanzar('nivel', nivelElegido.get(), esperar=True)).pack(fill='x', pady=2)
    ttk.Button(porNivel, text='Evaluar el modelo final (48 partidas, consola aparte)',
               command=lambda: lanzar('evaluar', nivelElegido.get())).pack(fill='x', pady=2)

    def confirmarEntrenamiento():
        nivel = nivelElegido.get()
        if messagebox.askyesno('Entrenar', f'Entrenar {nivel} desde cero tarda de minutos a horas y usa la GPU. '
                                           'Se guarda en experimentos/ sin tocar los modelos finales. ¿Continuar?'):
            lanzar('entrenar', nivel)

    ttk.Button(porNivel, text='Entrenar el nivel desde cero (consola aparte)',
               command=confirmarEntrenamiento).pack(fill='x', pady=2)

    respaldos = ttk.LabelFrame(marco, text='Videos de respaldo', padding=8)
    respaldos.pack(fill='x', pady=(8, 0))
    ttk.Button(respaldos, text='Video de la evolución', command=lambda: abrirArchivo(videoEvolucion)).pack(fill='x', pady=2)
    ttk.Button(respaldos, text='Video de la corrida del campeón',
               command=lambda: abrirArchivo(videoRespaldo)).pack(fill='x', pady=2)

    ttk.Button(marco, text='Salir', command=raiz.destroy).pack(anchor='e', pady=(8, 0))
    raiz.mainloop()


def main():
    asegurarEntorno()
    parser = argparse.ArgumentParser(description='Super MarI/O NES: menú del proyecto.')
    parser.add_argument('accion', nargs='?', choices=['campeon', 'evolucion', 'nivel', 'entrenar', 'evaluar'],
                        help='sin acción abre el menú')
    parser.add_argument('nivel', nargs='?', choices=nivelesRuta, default='1-1')
    args = parser.parse_args()
    if args.accion:
        return ejecutar(args.accion, args.nivel)
    menu()


if __name__ == '__main__':
    sys.exit(main())
