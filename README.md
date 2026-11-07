# Super MarI/O NES

Agente de aprendizaje profundo que termina Super Mario Bros (NES) jugando desde la imagen: PPO con una red convolucional, un modelo por nivel, siguiendo la ruta 1-1 → 1-2 (warp) → 4-1 → 4-2 (enredadera) → 8-1 → 8-2 → 8-3 → 8-4. Con la semilla 85, la corrida completa rescata a Peach sin perder vidas.

Proyecto integrador de la materia Introducción al Aprendizaje Profundo (FCFM-UANL). El nombre es un homenaje a MarI/O de SethBling (2015), que usó neuroevolución; aquí se usa aprendizaje por refuerzo profundo.

- **Para ejecutarlo: `python main.py`** abre un menú con todo. También acepta acciones directas:
  - `python main.py evolucion`: la red del 1-1 desde sin entrenar hasta la final;
  - `python main.py campeon`: la corrida completa con la semilla 85;
  - `python main.py nivel 4-2`;
  - `python main.py entrenar 1-1`;
  - `python main.py evaluar 8-1`.
- Cómo montarlo y correrlo: `LEEME_AUDITORIA.md`.
- Plan de la exposición: `documentacion/plan_exposicion.md`. Guía para el reporte final: `documentacion/guia_documentacion_final.md`.
- Estado, herramientas y convenciones: `CLAUDE.md`.
- Resultados y aprendizajes: `documentacion/hallazgos.md`.
- Registro de decisiones: `documentacion/decisiones_del_proyecto.md`.

## La ventana de la exposición

`codigo/presentacion.py` abre la ventana "Super MarI/O NES" (tkinter estándar):

- El juego a 60 fps con un control de NES que marca los botones que presiona el agente.
- Panel Estado: Nivel, Vidas, Tiempo y Resultado. La barra de estado dice "Jugando" o el resultado.
- Lo que ve la red y Decisión de la red (probabilidades de cada acción).
- Panel Números: Decisiones, Tiempo de juego, Saltos, Confianza (probabilidad máxima), Acción más usada (%), Entrenamiento (millones de pasos del modelo) y Éxito del nivel.
- Sonido en vivo: `codigo/sonido.py` lee los búferes de sonido de la RAM y dispara efectos propios sintetizados (ondas cuadradas, sin audio de Nintendo). Con `--video` la pista se mezcla en el video con ffmpeg.

Éxito por nivel en 96 partidas (29 de octubre): 1-1 96%, 1-2 96%, 4-1 84%, 4-2 77%, 8-1 73%, 8-2 85%, 8-3 69%, 8-4 9%. No se entrena más el 8-4.

## Exposición (12 de noviembre)

Se proyecta por Microsoft Teams: Irving comparte la pantalla desde la PC de entrenamiento y corre `exposicion.bat` (corrida completa con la semilla 85, unos 6 minutos). Al compartir, activar "Incluir sonido del equipo" para que se escuchen los efectos. Respaldo: `videos/corrida_interfaz_semilla85_sonido.mp4`.

## Repositorio

Repo privado https://github.com/HolyTech09/Super-MarIO-NES (rama main). Los modelos (incluidos los 8 finales), los experimentos (salvo `experimentos/8-4/busquedaSemillas/`) y los videos no se versionan por su tamaño. Los 2105 checkpoints intermedios (41 GB) se borraron el 3 de noviembre; su lista está en `documentacion/inventario_experimentos.md` e `inventario_checkpoints.csv`. La carpeta quedó en ~5.8 GB.
