# PIA: agente de aprendizaje profundo que termina Super Mario Bros (paquete para auditoría)

PPO con red convolucional sobre la imagen del juego, un modelo por nivel, siguiendo la ruta 1-1 → 1-2 (warp) → 4-1 → 4-2 (enredadera) → 8-1 → 8-2 → 8-3 → 8-4. Con la semilla 85, la corrida completa rescata a Peach sin perder vidas.

## Por dónde empezar

1. `CLAUDE.md`: estado del proyecto, herramientas, convenciones y to-do maestro (sección "Próximos pasos").
2. `documentacion/hallazgos.md`: resultados y aprendizajes para el reporte.
3. `documentacion/decisiones_del_proyecto.md`: registro cronológico de decisiones (sección 5.7).
4. `videos/corrida_interfaz_semilla85_sonido.mp4`: la corrida completa en la ventana de la exposición.

## Qué incluye este paquete y qué no

- Incluye: `codigo/`, `documentacion/`, `resultados/` (gráficas), `registros/` (bitácoras de entrenamiento y evaluación), `corridas/` (acciones de las corridas completas), `demostraciones/`, `modelos/finales/` (los 8 modelos de la exposición), `experimentos/8-4/busquedaSemillas/` (búsqueda de la semilla) y dos videos.
- No incluye: el entorno virtual `.venv` (~5 GB), los checkpoints intermedios de `modelos/<nivel>/` (~31 GB) ni el resto de `experimentos/` (~11 GB). Las gráficas de `resultados/` ya están generadas a partir de ellos.

## Cómo montarlo

Requiere Python 3.14.7 en Windows (con otras versiones puede no haber paquetes compilados).

```
cd PIA
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-exposicion.txt
```

`requirements-exposicion.txt` instala torch 2.10.0+cu128 (GPU NVIDIA). Sin GPU NVIDIA, se puede instalar la versión de CPU de torch 2.10.0 y quitar esa línea; basta para jugar y evaluar, no para entrenar a buena velocidad.

Prueba rápida (un nivel en la ventana de la exposición):

```
cd codigo
..\.venv\Scripts\python.exe presentacion.py --nivel 1-1 --estocastica
```

Corrida completa: `..\.venv\Scripts\python.exe presentacion.py --corrida --semilla 85` (o `exposicion.bat`). Al terminar, la consola dice si fue idéntica a la corrida de referencia.

## Advertencias para la auditoría

- La semilla 85 reproduce la misma corrida en la PC donde se entrenó. En otra computadora (otro CPU u otras versiones) un mínimo cambio numérico puede cambiar un sorteo, y la corrida será distinta. Eso no indica un error: para la exposición se usa la PC original y el video de respaldo.
- La semilla se eligió con una búsqueda (sección 3 de `hallazgos.md`); no es la corrida típica. Por nivel, el éxito desde el inicio está en la sección 1 de `hallazgos.md` (8-4: 9%).
- Algunos scripts de `experimentos/8-4/busquedaSemillas/` y del diagnóstico usan rutas absolutas de la PC original (`Z:\Administrator\Desktop\...`). Para correrlos hay que ajustar esa ruta.
- No se modificó el juego: el agente solo ve la imagen y presiona botones. El sonido son efectos propios disparados al leer la RAM (`codigo/sonido.py`), porque el emulador no emula audio.
