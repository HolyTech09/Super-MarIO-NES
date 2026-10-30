import argparse
import csv
import re
from pathlib import Path

import numpy as np

from entorno import crearEntorno
from procesosLigeros import entornosEnParalelo

# los procesos de entorno vuelven a ejecutar este archivo como __mp_main__ y no necesitan torch
if __name__ != '__mp_main__':
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

# parametros de la evaluacion
episodiosPorVersion = 48
entornosParalelos = 8
cuadrosApilados = 4
semilla = 0

carpetaRaiz = Path(__file__).resolve().parent.parent
carpetaModelos = carpetaRaiz / 'modelos'
carpetaResultados = carpetaRaiz / 'resultados'
# en 1-2 y 4-2 el tiempo restante del paso final ya es el del mundo de destino (el reloj se reinicia)
columnas = ['version', 'pasosEntrenamiento', 'politica', 'episodio', 'exito', 'xMax', 'pasos', 'recompensa',
            'tiempoRestante'] + [f'accion{i}' for i in range(12)]


def fabrica(nivelEntorno):
    # espera al azar al inicio, como en el juego completo, donde cada nivel empieza con los enemigos en otra fase
    return lambda: crearEntorno(nivelEntorno, esperaInicial=True)


def pasosDe(ruta):
    return int(re.search(r'pasos_(\d+)', ruta.stem).group(1))


def versionesDelNivel(nivel, cadaPasos=0, dispositivo='cpu'):
    """Checkpoints en orden de entrenamiento; mejor.zip al final con los pasos de su historial.

    Incluye las corridas anteriores (modelos/<nivel>/anteriores). Cada continuacion arranca de un modelo de la corrida
    previa, asi que los checkpoints de una corrida a partir de donde empieza la siguiente son una rama descartada.
    """
    carpeta = carpetaModelos / nivel
    corridas = sorted((d for d in (carpeta / 'anteriores').glob('*') if d.is_dir()), key=lambda d: d.name) \
        if (carpeta / 'anteriores').exists() else []
    corridas = [sorted(d.glob('pasos_*.zip'), key=pasosDe) for d in corridas + [carpeta]]
    corridas = [c for c in corridas if c]
    rutas = []
    for i, corrida in enumerate(corridas):
        # las corridas que se detuvieron a los pocos minutos y se relanzaron no cortan a la anterior
        inicioSiguiente = min((pasosDe(c[0]) for c in corridas[i + 1:]), default=None)
        rutas += [r for r in corrida if inicioSiguiente is None or pasosDe(r) < inicioSiguiente]
    versiones, ultimoTramo = [], None
    for ruta in sorted(rutas, key=pasosDe):
        pasos = pasosDe(ruta)
        # con cadaPasos se evalua un checkpoint por tramo, para que las corridas largas no tarden horas
        tramo = pasos // cadaPasos if cadaPasos else pasos
        if tramo != ultimoTramo:
            versiones.append((f'{pasos / 1e6:.1f} M', pasos, ruta))
            ultimoTramo = tramo
    mejor = carpeta / 'mejor.zip'
    if mejor.exists():
        # se carga ya y se guarda el objeto: si el nivel sigue entrenando, mejor.zip puede cambiar a mitad de la evaluacion
        modeloMejor = PPO.load(mejor, device=dispositivo)
        pasosMejor = modeloMejor.num_timesteps
        versiones.append((f'mejor ({pasosMejor / 1e6:.1f} M)', pasosMejor, modeloMejor))
    return versiones


def jugarEpisodios(modelo, nivel, episodios, determinista, temperatura=1.0):
    # cada entorno juega la misma cantidad de episodios; tomar los primeros en terminar sesgaria hacia los cortos
    # con temperatura distinta de 1 se sortea como en la corrida completa, de las probabilidades afiladas
    if temperatura != 1.0 and not determinista:
        from corridaCompleta import muestrearConTemperatura
    n = 1 if determinista else min(entornosParalelos, episodios)
    cuota = int(np.ceil(episodios / n))
    vec = DummyVecEnv([fabrica(nivel)]) if n == 1 else entornosEnParalelo([fabrica(nivel) for _ in range(n)])
    vec = VecFrameStack(vec, cuadrosApilados)
    obs = vec.reset()
    terminados = np.zeros(n, int)
    recompensa = np.zeros(n)
    pasos = np.zeros(n, int)
    conteo = np.zeros((n, 12), int)
    filas = []
    while terminados.min() < cuota:
        if temperatura != 1.0 and not determinista:
            acciones = muestrearConTemperatura(modelo, obs, temperatura)
        else:
            acciones, _ = modelo.predict(obs, deterministic=determinista)
        obs, r, hechos, infos = vec.step(acciones)
        activos = terminados < cuota
        recompensa += r * activos
        pasos += activos
        conteo[np.arange(n)[activos], acciones[activos]] += 1
        for i in np.flatnonzero(hechos & activos):
            info = infos[i]
            filas.append(dict(exito=int(info['exito']), xMax=int(info['xMax']), pasos=int(pasos[i]),
                              recompensa=round(float(recompensa[i]), 2), tiempoRestante=int(info['time']),
                              **{f'accion{k}': int(conteo[i, k]) for k in range(12)}))
            terminados[i] += 1
            recompensa[i], pasos[i], conteo[i] = 0, 0, 0
    vec.close()
    # se conservan todas: recortar dejaria solo los primeros en terminar, que suelen ser los mas cortos
    return filas


def evaluarNivel(nivel, episodios, cadaPasos=0, dispositivo=None):
    torch.manual_seed(semilla)
    salida = carpetaResultados / nivel
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / 'evaluacion_versiones.csv'
    dispositivo = dispositivo or ('cuda' if torch.cuda.is_available() else 'cpu')
    with open(ruta, 'w', newline='', encoding='utf-8') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        for nombre, pasosEntrenamiento, rutaModelo in versionesDelNivel(nivel, cadaPasos, dispositivo):
            modelo = rutaModelo if isinstance(rutaModelo, PPO) else PPO.load(rutaModelo, device=dispositivo)
            for politica, n in [('determinista', 1), ('estocastica', episodios)]:
                filas = jugarEpisodios(modelo, nivel, n, politica == 'determinista')
                for j, fila in enumerate(filas):
                    escritor.writerow(dict(version=nombre, pasosEntrenamiento=pasosEntrenamiento,
                                           politica=politica, episodio=j, **fila))
                if politica == 'estocastica':
                    exito = np.mean([f['exito'] for f in filas])
                    print(f'{nivel} {nombre:>16}: {exito:5.0%} de éxito en {len(filas)} episodios', flush=True)
            archivo.flush()
    print(f'Resultados en {ruta}')
    return ruta


def main():
    global entornosParalelos
    parser = argparse.ArgumentParser(description='Evalúa cada versión guardada del modelo de un nivel.')
    parser.add_argument('niveles', nargs='+')
    parser.add_argument('--episodios', type=int, default=episodiosPorVersion)
    parser.add_argument('--cadaPasos', type=int, default=0, help='un checkpoint por cada tantos pasos (0 = todos)')
    parser.add_argument('--entornos', type=int, default=entornosParalelos)
    parser.add_argument('--dispositivo', help='cpu evita otro contexto de cuda mientras hay entrenamientos')
    args = parser.parse_args()
    entornosParalelos = args.entornos
    for nivelEvaluado in args.niveles:
        evaluarNivel(nivelEvaluado, args.episodios, args.cadaPasos, args.dispositivo)


if __name__ == '__main__':
    main()
