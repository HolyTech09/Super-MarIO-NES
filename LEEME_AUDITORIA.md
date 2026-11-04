# PIA: agente de aprendizaje profundo que termina Super Mario Bros (paquete para auditoría)

PPO con red convolucional sobre la imagen del juego, un modelo por nivel, siguiendo la ruta 1-1 → 1-2 (warp) → 4-1 → 4-2 (enredadera) → 8-1 → 8-2 → 8-3 → 8-4. Con la semilla 85, la corrida completa rescata a Peach sin perder vidas.

> **Nota (4 de noviembre):** la auditoría del equipo ya se hizo el 3 de noviembre. Resultado: todo bien, sin ajustes. Este archivo queda como guía para montar y correr el proyecto.

## Por dónde empezar

1. `CLAUDE.md`: estado del proyecto, herramientas, convenciones y to-do maestro (sección "Próximos pasos").
2. `documentacion/hallazgos.md`: resultados y aprendizajes para el reporte.
3. `documentacion/decisiones_del_proyecto.md`: registro cronológico de decisiones (sección 5.7).
4. `videos/corrida_interfaz_semilla85_sonido.mp4`: la corrida completa en la ventana de la exposición.

## Qué incluye este paquete y qué no

- Incluye: `codigo/`, `documentacion/`, `resultados/` (gráficas), `registros/` (bitácoras de entrenamiento y evaluación), `corridas/` (acciones de las corridas completas), `demostraciones/`, `modelos/finales/` (los 8 modelos de la exposición), `experimentos/8-4/busquedaSemillas/` (búsqueda de la semilla) y dos videos.
- No incluye: el entorno virtual `.venv` (~5 GB) ni los checkpoints intermedios de `modelos/<nivel>/` y de `experimentos/`. Después de la auditoría, el 3 de noviembre, esos 2105 checkpoints (41 GB) se movieron fuera y se borraron; su lista está en `documentacion/inventario_experimentos.md` e `inventario_checkpoints.csv` (ver `hallazgos.md` 2.12). Las gráficas de `resultados/` ya estaban generadas a partir de ellos.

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

Corrida completa: `..\.venv\Scripts\python.exe presentacion.py --corrida --semilla 85` (o `exposicion.bat`). Dura unos 6 minutos. Al terminar, la consola dice si fue idéntica a la corrida de referencia.

La ventana se llama "Super MarI/O NES". Muestra el juego con el control, los paneles Estado (Nivel, Vidas, Tiempo, Resultado), Lo que ve la red, Decisión de la red y Números (Decisiones, Tiempo de juego, Saltos, Confianza, Acción más usada, Entrenamiento en millones de pasos y Éxito del nivel). La barra de estado dice "Jugando" o el resultado. Tiene sonido en vivo.

## Cómo se expone (12 de noviembre)

Por Microsoft Teams: Irving comparte la pantalla desde la PC de entrenamiento y corre `exposicion.bat`. Al compartir hay que activar "Incluir sonido del equipo" para que se escuchen los efectos. Respaldo: `videos/corrida_interfaz_semilla85_sonido.mp4`.

## Advertencias para la auditoría

- La semilla 85 reproduce la misma corrida en la PC donde se entrenó. En otra computadora (otro CPU u otras versiones) un mínimo cambio numérico puede cambiar un sorteo, y la corrida será distinta. Eso no indica un error: para la exposición se usa la PC original y el video de respaldo.
- La semilla se eligió con una búsqueda (sección 3 de `hallazgos.md`); no es la corrida típica. Por nivel, el éxito desde el inicio está en la sección 1 de `hallazgos.md` (8-4: 9%).
- Algunos scripts de `experimentos/8-4/busquedaSemillas/` y del diagnóstico usan rutas absolutas de la PC original (`Z:\Administrator\Desktop\...`). Para correrlos hay que ajustar esa ruta.
- No se modificó el juego: el agente solo ve la imagen y presiona botones. El sonido son efectos propios disparados al leer la RAM (`codigo/sonido.py`), porque el emulador no emula audio.
