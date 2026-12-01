# Guía para el reporte final

Para Andrea (documentación). Explica qué hay en el paquete, de dónde sale cada parte del reporte y qué falta decidir.

## Qué trae el paquete

| Carpeta o archivo | Qué es | Para qué sección del reporte |
|---|---|---|
| `LEEME_PRIMERO.md` | Esta guía | — |
| `README.md` | Resumen del proyecto | Introducción |
| `main.py` | Punto de entrada: un menú con todo (evolución, run del récord mundial, jugar, evaluar y entrenar un nivel) | Metodología: cómo se ejecuta |
| `codigo/` | Todo el código fuente | Metodología e implementación |
| `requirements.txt`, `requirements-exposicion.txt` | Librerías y versiones exactas | Herramientas |
| `documentacion/hallazgos.md` | **La fuente principal de resultados**: tabla por nivel (sección 1), los 12 hallazgos (sección 2) y la run completa (sección 3) | Experimentos y resultados |
| `documentacion/decisiones_del_proyecto.md` | Registro completo: alcance, juego, ruta, enfoque, hardware, calendario, riesgos y fuentes | Introducción, marco teórico, metodología |
| `documentacion/preguntas_maestro.md` | Respuestas cortas a ~20 preguntas | Discusión; ayuda a explicar en palabras simples |
| `documentacion/plan_exposicion.md` | Guion de la exposición y comentarios del profesor | Conclusiones (retroalimentación) |
| `documentacion/guia_avances_experimentos.md` | Lo que se entregó en avances | Referencia |
| `documentacion/inventario_experimentos.md` | Cuántos experimentos y checkpoints hubo | Experimentos (costo) |
| `documentacion/capturas_interfaz/` | Capturas de la ventana con el control y las probabilidades, 6 por nivel | Figuras de resultados (Irving prefiere estas) |
| `documentacion/capturas/` | Solo el juego, el mosaico de la ruta y "lo que ve la red" | Figuras de metodología |
| `resultados/` | Gráficas PNG y tablas CSV y Markdown por nivel. `resumen_niveles.png` resume todos los niveles. `1-1/evolucion.png` y `1-1/evolucion.csv` son la evolución desde cero: 26 versiones con 10 partidas cada una y la causa de cada derrota | Figuras y tablas de resultados |
| `videos/evolucion_1-1.mp4` | Video 1: la red del 1-1 desde sin entrenar hasta que gana; las ✕ marcan dónde murieron las versiones anteriores | Experimentos (figura o anexo) |
| `videos/corrida_campeon.mp4` | Video 2: la run completa con la semilla 85 (versión ligera, con sonido) | Presentación final (anexo) |
| `SuperMarIO_NES_equipo.pptx` | Las diapositivas que se hicieron para el equipo | Ideas de figuras y números |
| `Fase1_Proyecto Final_APROF.pdf` | La entrega de la fase 1 | Introducción y objetivos |

## Estructura sugerida del reporte

Sigue el mismo orden que pidió el profesor para la exposición:

1. **Introducción al problema.** Qué es Super Mario Bros, la ruta del speedrun, por qué es difícil (recompensa escasa, laberintos en 4-2 y 8-4) y el antecedente: el repositorio de referencia resolvió 31 de 32 niveles y nunca el 8-4. Fuente: `decisiones_del_proyecto.md` secciones 1-3.
2. **Datos para el entrenamiento.** No hay dataset: el agente genera sus datos jugando (~307 millones de pasos en los modelos finales, ~450 horas). Hay que explicar:
   - la observación (4 cuadros en gris de 84×84);
   - las 12 acciones;
   - la recompensa y sus 7 errores;
   - las demostraciones (explorador automático y partidas de demostración);
   - la espera al azar al inicio.

   Fuente: `hallazgos.md` 2.1, 2.2, 2.7 y `entorno.py`.
3. **Modelos, bibliotecas y frameworks.** PPO con NatureCNN (actor-crítico), un modelo por nivel, hiperparámetros, librerías y hardware. Fuente: `preguntas_maestro.md` "El modelo", `requirements.txt` y `decisiones_del_proyecto.md`.
4. **Experimentos y resultados.**
   - La tabla por nivel: 96/96/84/77/73/85/69/9%.
   - La evolución desde cero del 1-1.
   - Los hallazgos de la sección 2 de `hallazgos.md`, incluidos los resultados negativos (la imitación en 4-2).
   - Tiempos de entrenamiento por nivel.
   - Costo en disco.
5. **Presentación final del proyecto.** La run completa: semilla 85, Peach rescatada sin perder vidas, 3353 decisiones. **Hay que aclarar que la semilla se eligió entre 200**: 103 llegan a 8-4 y 6 ganan el juego (`hallazgos.md` sección 3).
6. **Conclusiones y trabajo futuro.** Fuente: `preguntas_maestro.md` "¿Qué mejorarían?".

## Números que se usan seguido

| Dato | Valor |
|---|---|
| Éxito por nivel (96 partidas) | 1-1 96%, 1-2 96%, 4-1 84%, 4-2 77%, 8-1 73%, 8-2 85%, 8-3 69%, 8-4 9% |
| Horas de entrenamiento | ~450 h (22 al 27 de octubre). Por nivel: 1-1 5.5, 1-2 25.2, 4-1 12.4, 4-2 87.8, 8-1 45.6, 8-2 35.6, 8-3 36.6, 8-4 200.1 |
| Velocidad | ~43,000 pasos por minuto con 16 juegos en paralelo |
| Memoria | Cada proceso de juego bajó de 1.7 GB a 35 MB de RAM |
| Disco | 2105 checkpoints (41 GB) se borraron al final; el proyecto quedó en ~5.8 GB |
| Run del récord mundial | Semilla 85, 3353 decisiones, ~6.2 min, 0 vidas perdidas |
| Hardware | RTX 4070 de 12 GB, Ryzen 9 5900XT (32 hilos), 32 GB de RAM |

## Cómo verificar algo en la PC de entrenamiento

Todo corre en la PC de demostración. Con `python main.py` (en la carpeta PIA) se abre el menú. Si necesitas un dato que no está aquí, pídeselo a Irving; no hace falta instalar nada en tu computadora.

## Lo que falta decidir (lo define Irving)

- Instrucciones de Nexus para el reporte y fecha de entrega.
- Portada: estilo de la materia, con la línea "Actividad" en negritas y el título debajo.
- Primera persona del plural ("entrenamos") o del singular.
- Formato de entrega: .docx con el formato de la materia y PDF.
