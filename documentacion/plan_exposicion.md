# Plan de la exposición final

**Fecha:** 12 de noviembre de 2026, por Microsoft Teams.
**Tiempo:** 15 minutos de presentación y 5 de preguntas.
**Formato que pidió el profesor (presentación ejecutiva):**

1. Introducción al problema.
2. Detalles importantes de los datos para el entrenamiento.
3. Modelos, bibliotecas y frameworks seleccionados.
4. Experimentos y resultados.
5. Presentación final del proyecto.

Equipo: Irving Joseafat Rodríguez González (modelo, entrenamiento y pruebas), Ian Alberto Quintanilla Salazar (marco teórico, lenguaje y librerías) y Andrea Carolina Alfaro Sánchez (documentación).

## Lo que nos dijo el profesor en la entrega de avances

| Comentario | Qué hicimos |
|---|---|
| Le confundió que no hubiera un `main.py` para ejecutar y que todo funcione. | `PIA/main.py`: un menú con todo. `python main.py` abre la ventana; `python main.py campeon` o `python main.py evolucion` lanzan directo cada video. Se relanza solo con el Python del `.venv`. |
| Quiere ver cómo evoluciona el agente: que en una partida se equivoque, en otra avance más y en otra ya termine el nivel. | Video 1, "Evolución del agente" (abajo). |
| Dudó de que el video fuera real: le pareció programado por los saltos "imposibles". | El video 1 lo responde: la misma red, primero sin entrenar y después entrenada, en la misma ventana. Además, ver "Cómo responder si dudan" abajo. |

## Los dos videos que queremos mostrar

### Video 1: evolución del agente (1-1)

- **Qué es:** el 1-1 se reentrenó desde cero el 7 de noviembre (`entrenar.py --nivel 1-1 --variante evolucion --guardarCada 100000`), con los mismos hiperparámetros del modelo final, guardando la red cada 100 mil pasos. Se guardó también la red sin entrenar (pasos 0).
- **Cómo se eligieron las partidas:** `codigo/evolucion.py` jugó 10 partidas con cada versión y eligió la partida típica de cada una: la de distancia mediana o, si la versión gana la mayoría, una que gana. No se escogieron las mejores. La tabla completa está en `resultados/1-1/evolucion.csv` y la gráfica en `resultados/1-1/evolucion.png`.
- **Resultado** (7 de noviembre, 26 versiones de 0 a 2.5 M de pasos, 10 partidas cada una): sin entrenar 0/10 (x mediana 270); 0.2 M 0/10 (696); 0.3 M 0/10 (1154); 0.4 M 2/10 (1785); 0.5 M 4/10 (2613); 0.7 M 6/10; desde 0.8 M (22 minutos de entrenamiento) 10/10. El video muestra 7 versiones y dura 1 min 40 s.
- **Marcas tipo Mario Maker:** cada ✕ roja es una muerte de una versión anterior, dibujada donde murió Mario: casi todas en los primeros Goombas y los hoyos. Las partidas que terminan por atorarse (300 decisiones sin avanzar) no llevan ✕. Si una ✕ queda en suelo plano, es porque ahí lo alcanzó un Goomba que en esta partida ya se movió. Cuando la versión que juega muere, aparece su ✕ más grande. Se ve en tiempo real que cada versión pasa los lugares donde morían las anteriores.
- **Qué se ve:** la ventana de siempre, con el control arriba para no tapar el suelo. Al empezar cada partida, un letrero dice qué versión es y cuánto llevaba entrenando. La barra de abajo dice dónde murió (x máxima). En "Éxito del nivel" aparece el porcentaje de esa versión en sus 10 partidas.
- **Cómo correrlo:** desde el menú "1. Evolución del agente", o con `python main.py evolucion`. Repite exactamente las partidas medidas, porque fija la semilla del sorteo en CPU.
- **Respaldo grabado:** `videos/evolucion_1-1.mp4`, sin sonido, porque con sonido se desfasaba.
- **Guion:** "Al principio la red no sabe nada: presiona botones al azar y muere en el primer Goomba. Con unos cientos de miles de pasos ya salta los enemigos, pero cae en los hoyos. Más adelante llega al final de las escaleras, y desde cierta versión termina el nivel casi siempre. Nadie le programó los saltos: los aprendió de la recompensa."

### Video 2: run del récord mundial (juego completo)

- **Qué es:** la run completa con la semilla 85, del 1-1 al rescate de Peach sin perder ninguna vida, en 3353 decisiones y unos 6.2 minutos.
- **Cómo correrla:** desde el menú "2. Run del récord mundial", con `python main.py campeon` o con `exposicion.bat`. Es la misma run en las tres formas. Al terminar, la consola debe decir "Igual a la run de referencia".
- **Respaldo grabado:** `videos/corrida_interfaz_semilla85_sonido.mp4`.
- **Qué decir con honestidad:** la semilla se eligió entre 200. Con otras, normalmente pierde vidas o se queda en 8-4, que gana solo 9% desde el inicio. Lo real es que la red decide en vivo cada acción: las barras de "Decisión de la red" son sus probabilidades. La semilla solo fija el sorteo.

## Guion propuesto (15 minutos)

La run del récord mundial dura 6.2 minutos. Para que quepa, se lanza a los ~8:30 y los resultados por nivel se narran mientras juega.

| Minuto | Sección del profesor | Qué se dice | Qué se ve | Quién (sugerido) |
|---|---|---|---|---|
| 0:00-1:30 | 1. Introducción al problema | Terminar Super Mario Bros jugando solo desde la imagen, sin glitches, por la ruta del speedrun (1-1 → 1-2 warp → 4-1 → 4-2 enredadera → 8-1 → 8-4). Por qué es difícil: recompensa escasa, laberintos (4-2, 8-4) y nadie de referencia había resuelto el 8-4. | Diapositivas: título y ruta | Ian |
| 1:30-3:30 | 2. Datos para el entrenamiento | No hay un dataset: los datos los genera el agente jugando. Fueron ~307 millones de pasos en los modelos finales. La observación son 4 cuadros en gris de 84×84; hay 12 acciones (COMPLEX_MOVEMENT) y una recompensa por avanzar, +50 por ganar y −50 por morir. Se agregaron demos (explorador Go-Explore y partidas de Irving) para el currículo inverso y la imitación en 8-4, y una espera al azar de 0 a 30 pasos para que no memorice. | "Lo que ve la red", tabla de la recompensa | Irving |
| 3:30-5:30 | 3. Modelos, bibliotecas, frameworks | PPO (Stable-Baselines3 2.8) con NatureCNN (3 conv + 512), actor y crítico. Un modelo por nivel y un controlador que lee el nivel de la RAM. Python 3.14, PyTorch 2.10 CUDA, gym-super-mario-bros 9.1 y nes-py, tkinter. Hardware: RTX 4070, Ryzen 9 de 32 hilos y 32 GB de RAM. | Diagrama de la red, tabla de librerías | Ian |
| 5:30-8:30 | 4. Experimentos y resultados | **Video 1, la evolución** (~2 min), narrado encima. Después, los hallazgos clave: errores de recompensa (caer al hoyo en 4-2 pagaba +200), la memorización de la fase de los enemigos (8-1 de 75% a 0% en el juego completo) y la temperatura 0.5. | Video 1; `resultados/1-1/evolucion.png` | Irving |
| 8:30-14:40 | 5. Presentación final | **Video 2, la run del récord mundial** en vivo. Mientras juega, se narra cada nivel al aparecer: éxito (96/96/84/77/73/85/69/9%), qué técnica lo destrabó y cuántas horas tomó (450 h en total, 200 solo el 8-4). | Ventana "Super MarI/O NES" | Irving narra; Andrea apoya con los números |
| 14:40-15:00 | Cierre | Frase de cierre: *"Empezamos queriendo pasar el 1-1; terminamos el juego. No le ganamos al récord mundial (4:54), pero sí a nuestra propia meta."* Luego, qué mejoraríamos: un solo modelo para todo, más partidas humanas para 8-4 y entrenar con desfases de cuadro. | Diapositiva final | Andrea |

Si hay que recortar: en la sección 5 se puede usar el video de respaldo y adelantarlo en 4-1 u 8-1, o pausar la ventana (barra espaciadora) para contestar algo.

## Cómo responder si dudan de que sea real

- **"Está programado":** no hay ninguna acción escrita a mano. La red recibe solo la imagen y cada 4 cuadros elige uno de 12 botones. El video 1 lo demuestra: la misma arquitectura, sin entrenar, no pasa del primer Goomba.
- **"Los saltos son imposibles":** el emulador es nes-py sin modificar y la física es la del juego. Lo que se ve "imposible" es precisión: la red decide cada 1/15 de segundo y no se cansa ni se distrae. Lo mismo hacen los speedrunners humanos con práctica.
- **"¿Y si eligen la mejor partida?":** en la run del récord mundial sí, y lo decimos: la semilla 85 se eligió de 200. Por eso reportamos el éxito por nivel en 96 partidas y mostramos la evolución con partidas típicas, no las mejores.
- **Prueba en vivo:** desde el menú, "Ver jugar al agente en el nivel" con cualquier nivel, sin semilla. Cada partida sale distinta.
- **¿Para qué se usa la RAM?:** solo para saber en qué nivel va (y cargar el modelo correcto), para el sonido y para medir resultados. La red nunca la recibe.

Más preguntas con respuesta corta en `documentacion/preguntas_maestro.md`.

## Lista para el día

- [ ] Esta PC (la de entrenamiento), conectada a la corriente, sin entrenamientos ni otros programas pesados corriendo.
- [ ] Cerrar notificaciones (modo No molestar de Windows).
- [ ] Teams: compartir la pantalla completa (no solo la ventana) y activar **"Incluir sonido del equipo"**.
- [ ] Abrir `python main.py` antes de empezar y dejar el menú listo.
- [ ] Ensayar una vez el día anterior: evolución y run del récord mundial (la consola debe decir "Igual a la run de referencia").
- [ ] Tener abiertos los dos videos de respaldo por si algo falla.
- [ ] No tocar `modelos/finales/`, las temperaturas ni las versiones del `.venv`: la semilla 85 depende de eso.
