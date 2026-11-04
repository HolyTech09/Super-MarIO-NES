# Hallazgos para el reporte

Resumen de los resultados y aprendizajes principales, con las gráficas que los respaldan. El detalle cronológico y las decisiones están en `decisiones_del_proyecto.md` (sección 5.7). El entrenamiento terminó el 27 de octubre; estos son los resultados finales.

Actualizado: 4 de noviembre de 2026 (sección 1 con la evaluación final del 29 de octubre; secciones 2.11, 2.12 y 3).

## 1. Resultados por nivel

Evaluación final (29 de octubre) de los modelos de `modelos/finales`: éxito de la política estocástica desde el inicio real del nivel aislado, en 96 partidas con espera al azar al inicio (`compararModelos.py`). Se usó la temperatura de la corrida completa: 0.5 en los siete primeros niveles y 1 en 8-4. Registros en `registros/final_<nivel>.log`.

| Nivel | Éxito desde el inicio (96 partidas) | Pasos de entrenamiento | Técnica |
|---|---|---|---|
| 1-1 | 96% | 1.7 M | PPO solo |
| 1-2 (warp al mundo 4) | 96% | 29.6 M | Currículo inverso desde una demo del explorador, recompensa con guía al tubo 4 |
| 4-1 | 84% | 13.5 M | PPO solo hasta 2 M; después, currículo desde una demo del explorador |
| 4-2 (enredadera al mundo 8) | 77% | 47.0 M | Currículo desde una partida de Irving, con guías por región |
| 8-1 | 73% | 53.4 M | Currículo desde una demo parcial del explorador, con arranques priorizados |
| 8-2 | 85% | 37.7 M | Currículo desde una demo del explorador, con arranques priorizados |
| 8-3 | 69% | 32.2 M | Currículo desde una demo del explorador, con arranques priorizados |
| 8-4 | 9% | 91.8 M | Currículo desde una partida de Irving, imitación, arranques desde llegadas propias y desde entradas de la ruta. En las condiciones de la ruta gana ~2-5% de los intentos de una vida (sección 2.11) |

Gráficas por nivel: `resultados/<nivel>/01` a `08`. La 04 (éxito por versión con IC 95%) es la más clara para mostrar la evolución.

## 2. Hallazgos principales

### 2.1 Casi todos los atascos fueron de recompensa o de currículo, no de la red ni de PPO

En 1-2 y 4-2 se encontraron siete errores de diseño de la recompensa. Todos se encontraron con el mismo método: jugar desde el inicio real o desde el currículo, guardar el cuadro donde falla el agente y comparar la recompensa de seguir la demo contra la de quedarse quieto, ir a la izquierda o ir a la derecha.

1. **Topes de premio mal ubicados.** En 1-2 y 4-2 al cuarto del warp se entra por un hueco del techo, a la derecha de los tubos, y luego hay que regresar al tubo correcto. El tope de premio y el castigo cubrían justo ese camino.
2. **El contador de estancamiento mataba el 4-2.** El área se identificaba con la RAM 0x750, que apunta al destino antes de llegar. El cielo heredaba la x del subterráneo y el episodio terminaba 300 pasos después de la enredadera. Desde el inicio real era imposible ganar.
3. **El avance solo pagaba nuevas x máximas de todo el nivel.** En el cielo del 4-2 y el agua del 8-4, donde x vuelve a empezar, no había señal. Se cambió por avance por área.
4. **La ventana para entrar al tubo 8 del 4-2 mide unos 6 píxeles** (x 805-811). El agente se quedaba en la orilla del tubo apretando abajo sin efecto.
5. **El tope del subterráneo del 4-2 quedaba pasado la enredadera** (1100 contra 1031). Correr de largo pagaba, y esos episodios fallidos llenaban las recolecciones. Parecía olvido catastrófico y era recompensa.
6. **Una guía que pagaba morir.** La guía de altura del subterráneo del 4-2 cobraba como subida la vuelta que da la y de la librería cuando Mario cae a un hoyo (de ~50 a ~252). Caer al hoyo del elevador pagaba +200 y el currículo se atoró 8 horas en el 30%. Se encontró comparando, desde un estado de la demo, la recompensa de seguirla contra la de caminar al hoyo.
7. **La trampa del laberinto del 8-4.** El tubo correcto teletransporta a Mario hacia adelante (de x ≈ 2437 a 3128), y la recompensa, que ignoraba los saltos de x, pagaba 0. Seguir de largo hacia el punto donde el juego lo regresa al inicio del ciclo pagaba +120. El currículo se atoró ahí hasta que los saltos hacia adelante empezaron a pagar como avance.

Lección: con currículo inverso, la recompensa se evalúa desde estados intermedios, y los atajos que no aparecen al empezar desde el inicio salen ahí. Las curvas de recompensa no los mostraban; ver los cuadros donde falla el agente sí.

### 2.2 El currículo inverso necesita practicar también el inicio real

En 8-2 y 8-3 el currículo se estancó al 10-30%. Retroceder exige ganar desde la frontera, y eso implica terminar el resto del nivel; mientras tanto, el arranque real nunca se practicaba. Desde el inicio ganaban 0 y 1 de 20.

Con 15% de los episodios arrancando siempre en el inicio real, el éxito desde el inicio subió:
- 8-2: de 0% a 67%;
- 8-3: de 5% a 62-69%;
- 1-2: de 10% a 75%.

Las gráficas 01 y 04 de cada nivel muestran el salto.

El mismo problema aparece en el otro extremo: al retroceder la frontera, el agente olvida el final del nivel. En 8-4, al pasar del 50% al 30% del currículo, empezó a morir con Bowser, que antes pasaba. Por eso también hay un 10% fijo de arranques en el último 10% de la demo. En la literatura de aprendizaje continuo este es el remedio clásico contra el olvido catastrófico: seguir repasando lo ya aprendido.

Cuando un nivel se estanca, las muertes suelen concentrarse en pocos lugares: en 8-1, un tercio fue en los mismos hoyos con plantas piraña. Por eso el 20% de los arranques se elige cerca de donde más se ha muerto recientemente, como en Prioritized Level Replay (Jiang et al., 2021), pero con estados de arranque en lugar de niveles. Resultados, con el éxito desde el inicio real:

| Nivel | Antes | Después | Pasos con arranques priorizados |
|---|---|---|---|
| 8-1 | 40% | 77% en 48 partidas (88% en la confirmación) | ≈ 13 M |
| 1-2 | 75% | 81% en 48 partidas (98% en la confirmación de 40) | 0.8 M |
| 8-3 | 69% | 75% en 48 partidas | ≈ 4 M |
| 8-2 | ≈ 60% | 81% en 48 partidas | ≈ 6 M |

### 2.3 Criterio de "dominado": medir 20 partidas muchas veces premia la suerte

Medir 20 partidas cada 100 mil pasos y detenerse en la primera que da 90% es una prueba repetida. Con un éxito real de 65-75%, tarde o temprano una medición sale alta:
- 1-2 y 8-3 se detuvieron con 90%, y en 48 partidas dieron 75% y 62%;
- en 4-1, el mismo modelo dio 88% y 75% en dos evaluaciones de 48 partidas, porque el IC 95% es de unos ±12 puntos.

La primera corrección, confirmar con 40 partidas más y pedir 85% sobre las 60, seguía sesgada: el 8-3 confirmó 85% y en 48 partidas independientes dio 75%, porque las 20 partidas con suerte que disparaban la confirmación también contaban. Ahora solo cuentan las 40 nuevas.

Además, la calidad de la política oscila entre checkpoints cercanos. En 8-2, con 48 partidas cada uno: 40% a los 28 M de pasos, 81% a los 31.7 M y 46% a los 32 M. Elegir el checkpoint final con una evaluación independiente importa tanto como seguir entrenando.

Lección general: cualquier medición que se usa para decidir (cuándo parar, cuál es el mejor modelo) queda sesgada hacia arriba. Los números del reporte salen de evaluaciones aparte, con `evaluarVersiones.py`.

### 2.4 La imitación de las partidas humanas empeoró el 4-2 (resultado negativo)

Se probó clonación de comportamiento junto con PPO (estilo DAPG) con las 3 partidas de Irving del 4-2. El acierto sobre las acciones de Irving llegó a 69%, pero la red copió sus pausas: la acción "nada" salía de 80 a 170 veces por episodio, y deambulaba hasta el corte. El éxito bajó de 46% a 3-8%. Las partidas humanas sirven mucho para el currículo inverso (dan estados de arranque), pero no para imitarlas acción por acción con tan pocos datos.

### 2.5 Épocas de PPO por actualización (ablación en 1-1)

| Épocas | Pasos hasta dominar 1-1 | Tiempo |
|---|---|---|
| 3 | 2.4 M | 75 min |
| 5 | 2.7 M | 82 min |
| 10 (base) | 1.7 M | 37 min |
| 20 | No dominó en 3 M; se estanca en ~80% | 135 min |

Gráfica: `resultados/1-1/09_comparacion_variantes.png`.

Las métricas internas de PPO (promedio de todas las actualizaciones) explican la diferencia:

| Épocas | KL aproximada | Fracción recortada | Varianza explicada |
|---|---|---|---|
| 3 | 0.006 | 0.06 | 0.63 |
| 5 | 0.009 | 0.08 | 0.67 |
| 10 | 0.014 | 0.14 | 0.72 |
| 20 | 0.033 | 0.26 | 0.81 |

Con pocas épocas, cada lote de experiencia se aprovecha poco y la política cambia lento. Con 20, cambia tanto en cada actualización que una cuarta parte de las muestras queda fuera del recorte de PPO, y el éxito oscila en lugar de subir. El crítico (varianza explicada) sí mejora con más épocas, pero el actor se vuelve inestable. Limitación: una sola semilla por variante.

### 2.6 Estabilidad: tasa de aprendizaje y `target_kl`

Con tasa 1e-4 y sin límite, la política del 1-2 colapsó al pasar el currículo al 40%: el éxito bajó de 61% a 1%. Al mismo tiempo, la KL aproximada subió de 0.008 a 0.054, la fracción recortada de 0.06 a 0.33 y la varianza explicada bajó a -0.24. Con tasa 5e-5 y `target_kl` 0.02 quedó estable, y así se entrenaron todos los niveles con currículo. Ilustra por qué PPO limita el tamaño de cada cambio de la política.

### 2.7 La política memorizaba la fase de los enemigos

El hallazgo más importante para la exposición. Cada nivel aislado arranca siempre en el mismo cuadro del emulador, con los enemigos en la misma fase, y la política aprendió esos tiempos de memoria. En el juego completo, el 8-1 al que se llega por el warp del 4-2 ganaba 0 de 20, contra 75% aislado. Si el agente espera unos pasos antes de empezar, el éxito en el 8-1 aislado cae de 9 de 12 (sin espera) a 0 de 12 (21 pasos).

Medido con espera al azar (48 partidas), antes y después de reentrenar con espera:

| Nivel | Modelo anterior, sin espera | Modelo anterior, con espera | Reentrenado con espera |
|---|---|---|---|
| 1-2 | 86% | 31% | 88% |
| 8-1 | 77% | 31% | 69% |
| 4-1 | 79% | 67% | 75% |
| 8-2 | 81% | 40% | 81% |
| 8-3 | 75-81% | 23% | 57% (32.2 M pasos, 144 partidas; estancado en ~55% durante 8 M pasos) |
| 4-2 | 65% | 40% | 78% (47.0 M pasos, 144 partidas; el de 45.3 M dio 68%) |

Es el mismo problema que llevó a DQN a usar hasta 30 pasos sin acción al inicio de cada partida de Atari (Mnih et al., 2015). Se aplicó lo mismo al entrenar y al evaluar. Lección: en un emulador determinista, evaluar siempre desde el mismo arranque sobrestima el desempeño; hay que evaluar en condiciones como las del uso real.

### 2.8 Muestrear con temperatura: la misma red gana más

PPO entrena con un bono de entropía, así que la política nunca se vuelve del todo segura: en 8-1, en el 8% de los pasos sortea una acción con probabilidad menor a 0.1, y muchas muertes venían de esas acciones. La política determinista (siempre la más probable) tampoco sirve, porque se atora (por ejemplo, con el salto apretado contra un tubo). Lo intermedio es muestrear de las probabilidades afiladas: los logits divididos entre una temperatura menor a 1. Éxito desde el inicio real con espera al azar, 96 partidas por celda, mismos modelos:

| Nivel | Temperatura 1 | 0.7 | 0.5 |
|---|---|---|---|
| 1-1 | 82% | 89% | 96% |
| 1-2 | 78% | 85% | 93% |
| 4-1 | 75% | 93% | 92% |
| 4-2 | 74% | 81% | 79% |
| 8-1 | 74% | 79% | 78% |
| 8-2 | 59% | 80% | 85% |
| 8-3 | 47% | 71% | 67% |

Sin reentrenar nada, la probabilidad de pasar de 1-1 a 8-3 sin perder una vida (producto de las columnas) sube de ~7% a ~29%. La corrida completa y la presentación usan 0.5 en estos siete niveles (8-4 juega con 1); el panel "Decisión de la red" de la presentación muestra las probabilidades afiladas, que son las que se sortean. Para el reporte: la temperatura no cambia lo que la red aprendió, solo qué tan seguido se toman acciones poco probables al jugar.

### 2.9 La fase de los cuadros: un cuadro de diferencia tumba al agente

El agente decide cada 4 cuadros. Al probar la ruta completa con la temperatura, varios niveles fallaban mucho más que aislados, y siempre en el mismo punto y al mismo número de pasos: en 8-1, 7 muertes exactamente 46 pasos después de entrar. La causa es la fase de los bloques de 4 cuadros respecto al juego. Aislado, con 1 o 3 cuadros extra sin acción al inicio el éxito se desploma, y con 2 no cambia:

| Nivel | +0 cuadros | +1 | +2 | +3 |
|---|---|---|---|---|
| 8-1 | 19/24 | 2/24 | 18/24 | 0/24 |
| 8-2 | 20/24 | 8/24 | 18/24 | 6/24 |
| 4-1 | 22/24 | 8/24 | 22/24 | 9/24 |

La política aprendió con una sola paridad de cuadros (el entorno de cada nivel siempre arranca igual y las esperas al azar son de pasos completos). En el juego completo, cada nivel y cada reaparición llegan con una paridad al azar. Es la misma memorización del 2.7, pero a nivel de un cuadro (1/60 de segundo).

Para encontrar qué la delata, se compararon todos los bytes de la RAM con 0-3 cuadros extra. Un contador de la música (0x7B4) arranca unos 9 pasos después de empezar el nivel y baja uno por cuadro. Al terminar cada paso es impar con la fase del entrenamiento y par con la otra (95-100% contra 0%). La corrida completa ahora, al empezar cada nivel y al reaparecer, espera sin acción hasta que el contador arranca (como las esperas del entrenamiento), mide su paridad 3 pasos y, si es par, espera un solo cuadro. Aislado, 8-1 queda en 16-17 de 24 con cualquier desfase, sin ninguna muerte en el punto de la fase. No se toca el juego: esperar un cuadro es lo mismo que soltar el control 1/60 de segundo.

La solución de fondo sería entrenar con desfases al azar de 0-3 cuadros (como las esperas, pero de cuadros sueltos). Queda como mejora para un trabajo futuro, porque obliga a reentrenar todos los niveles.

### 2.10 8-4: el currículo pedía algo inalcanzable

Las dos corridas del 8-4 pasaron unos 20 millones de pasos con el arranque al 40% de la demo, y 0 de 3300 partidas ganadas desde el inicio real. El diagnóstico (agentes por tramo del nivel, cada hallazgo repetido por un verificador independiente) encontró:

| Hallazgo | Medida |
|---|---|
| La frontera contaba como éxito solo ganar el nivel completo | tramo nuevo 40 de 40; nivel completo desde ahí ~20%; umbral 50% |
| El 45-50% del registro mezclaba todos los arranques | éxito real de la frontera: 15-22% |
| Bowser con el generador aleatorio de Irving (al cargar fotos de la demo) | 91% con el de Irving, 77% con otro |
| Tubo al agua con planta piraña: morir saltándole encima era la falla menos mala | 38 de 100 llegadas entran al agua |
| El tubo alto del inicio nunca se practicaba | 0 de 127 desde el inicio real; con 16 mil pasos de práctica, de 3% a 17% |

Cambios: éxito de la frontera por tramo, sorteo del generador del juego al cargar fotos, cobro de la guía al morir junto a la planta y retomar el currículo en el tubo alto.

Después, el tubo alto del primer laberinto resultó un problema de exploración: hay que golpear un bloque invisible, subirse a él y esperar a que pasen los paratroopas. Ni la guía corregida ni una zona de fracaso bajo el tubo lo destrabaron en 8 horas (0 de 90 partidas lo pasaban). Agregar imitación de la partida de Irving (clonación de comportamiento junto con PPO) lo resolvió en menos de una hora. En 4-2 la imitación había empeorado al copiar pausas; la diferencia es que aquí faltaba una idea que la exploración no encuentra. Lección: una métrica agregada escondió por horas que el criterio del currículo era inalcanzable; hay que medir por separado lo que decide cada mecanismo.

### 2.11 8-4 dentro de la ruta completa: entrenar en las condiciones de la exposición

Con imitación, el 8-4 pasaba el tubo al agua 58 de 60 veces desde los estados de la partida de Irving, pero solo 14 de 36 llegando por su cuenta. La imitación de una sola partida ajusta la política a esos estados exactos. Guardar los estados a los que el propio agente llega y arrancar ahí una parte de los episodios (la idea de Go-Explore) da práctica en la falla real.

Dentro de la ruta completa apareció otro problema. 8-4 llega con el marcador y el estado que dejan 1-1 a 8-3, y la política, entrenada siempre con el nivel aislado, jugaba mucho peor: el primer hoyo de lava pasaba de ~95-100% a 66%. Se descartaron la fase de los cuadros, el generador del juego y las diferencias de RAM; no quedó aislada una sola causa. La solución fue entrenar también desde entradas reales de la ruta, reconstruidas repitiendo sus acciones. Evaluación con 31 entradas que no se usan al entrenar (62 intentos de una vida):

| Modelo | Pasa el 1er hoyo | Llega al tubo | Gana |
|---|---|---|---|
| Sin arranques desde la ruta (91.0 M) | 18 | 7 | 0 |
| Con 50% de arranques desde la ruta (91.8 M, mejor de 4) | 33 | 25 | 3 |

Resultado: con la semilla 85 y ese modelo, el juego completo se gana sin perder ninguna vida (3353 decisiones). Con el modelo anterior, la semilla 22 lo gana perdiendo 2. Ver la sección 3.

Los entrenamientos se detuvieron el 27 de octubre (20:00-21:00) y se decidió no entrenar más 8-4: cada mejora costaba millones de pasos y el modelo ya gana ~2-5% de los intentos en las condiciones de la ruta. El modelo final es el checkpoint de 91.8 M pasos de la corrida `rutaS500c`, guardado como `modelos/finales/8-4.zip` (SHA256 B286CA45…; respaldo en `modelos/finales/anteriores/8-4_semilla85_91800000.zip`).

### 2.12 El costo en disco de experimentar

Al 30 de octubre, el proyecto ocupa ~47 GB en disco:

| Carpeta | Tamaño | Qué contiene |
|---|---|---|
| `modelos/` | 31.3 GB | checkpoints de cada corrida, ~21 MB cada uno, guardados cada 100-300 mil pasos |
| `experimentos/` | 10.8 GB | variantes y corridas paralelas, sobre todo de 8-4 (28 variantes) |
| `.venv` | 4.9 GB | PyTorch con CUDA y dependencias |
| `videos/` | 0.4 GB | videos de demos y corridas |
| `registros/` | 66 MB | bitácoras de entrenamiento y evaluación |

Los 8 modelos finales que juegan la ruta completa pesan solo ~170 MB. El resto es el rastro de la experimentación: ~307 millones de pasos solo en el linaje de los 8 modelos finales (más las corridas paralelas y variantes), con checkpoints frecuentes porque la política oscila entre checkpoints cercanos (en 8-2: 40%, 81% y 46%) y hubo que elegir el mejor con evaluaciones independientes. En total fueron 2105 checkpoints (41 GB); 8-4 solo se llevó 830 (16 GB). El 3 de noviembre se borraron los intermedios y PIA quedó en ~5.8 GB; su inventario completo quedó en `inventario_experimentos.md` y `inventario_checkpoints.csv`.

## 3. Corrida completa (prueba del 24 de octubre)

`corridaCompleta.py --estocastica --semilla N` juega `SuperMarioBros-v0`, el juego completo con 3 vidas, cambiando de modelo en cada nivel. En 6 semillas:

- 1-1, 1-2 (con el warp) y 4-1 se completan las 6 veces; una sola vez perdió una vida en 1-2 y se recuperó;
- todas terminan en 4-2, que en ese momento todavía entrenaba;
- Mario llegó chico a todos los niveles. Hay que vigilarlo: cada nivel se entrenó empezando chico, y en el juego completo Mario conserva el poder del nivel anterior.

Error encontrado: `PPO.load` vuelve a fijar la semilla de torch con la del entrenamiento, así que la semilla de la corrida se fija después de cargar los modelos.

Segunda prueba (25 de octubre, 20 semillas): 6 de 20 pasaron el 4-2 y llegaron al mundo 8, y 4 de ellas hasta el 8-2. El hallazgo principal es que **entrenar nivel por nivel deja un hueco: la reaparición**. Al perder una vida, Mario reaparece en el punto de control con el reloj lleno, un estado que nunca aparece al entrenar porque el episodio termina al morir. En 1-2 el agente reaparecía y se quedaba empujando un tubo hasta que se acababa el tiempo. Se resolvió generando ese estado (reloj en 001 para provocar la muerte por tiempo, solo al entrenar) y usándolo en el 10% de los arranques.

Plan para la exposición: el emulador es determinista. Con la política estocástica, una semilla fija y la CPU, la misma semilla repite exactamente la misma partida. Por eso se buscó una semilla que completa la ruta, y en la exposición el agente juega en vivo con ella. Hay que decirlo en el reporte: la semilla fija el sorteo de acciones de la política, no cambia el juego.

**Resultado (27 de octubre).** `corridaCompleta.py --estocastica --semilla 85 --dispositivo cpu` rescata a Peach en 3353 decisiones sin perder ninguna vida. La corrida con video y la ventana de la exposición (dos veces seguidas) dieron exactamente las mismas acciones. Video de respaldo: `videos/corrida_completa_semilla85.mp4`; para la exposición, `PIA/exposicion.bat`.

Cómo se encontró:
- de 200 semillas, 103 llegan a 8-4 (35 sin perder vidas);
- desde esas 103 entradas, el modelo final de 8-4 gana con 6 semillas;
- solo la 85 gana sin perder vidas.

Hay que decirlo así en el reporte: es una semilla elegida, no la corrida típica. La entrada de la semilla 85 estuvo entre las que se usaron para entrenar 8-4.

**Exposición (12 de noviembre).** Se proyecta por Microsoft Teams: Irving comparte la pantalla desde esta PC (la de entrenamiento) corriendo `exposicion.bat`. Al compartir hay que activar "Incluir sonido del equipo" para que se escuchen los efectos.
- Ventana "Super MarI/O NES": juego con el control, paneles Estado (nivel, vidas, tiempo y resultado), Números (decisiones, tiempo de juego, saltos, confianza, acción más usada, millones de pasos del modelo y éxito del nivel), Lo que ve la red, Decisión de la red y Opciones (pausa, reiniciar y salir).
- Sonido: `codigo/sonido.py` lee los búferes de sonido de la RAM (0xF1-0xF3, 0x7B1) y dispara efectos propios sintetizados (ondas cuadradas, sin audio de Nintendo). En vivo suena con pygame; los videos llevan la pista mezclada con ffmpeg. No cambia la corrida.
- Ensayos: cada vez que se repitió la corrida de la semilla 85 dio las mismas 3353 decisiones que la referencia (`corridas/20261027_181528.json`) y rescató a Peach sin perder vidas:

| Fecha | Cómo se corrió | Resultado |
|---|---|---|
| 27 de octubre | `corridaCompleta.py`, dos veces | Mismas acciones en las dos (`_181528` y `_181959`) |
| 29 de octubre | `presentacion.py --corrida --semilla 85`, en tiempo real | Igual a la referencia; 6.2 min con la carga y la escena final |
| 29 de octubre | `corridaCompleta.py --video` y `presentacion.py --video`, con sonido | Igual a la referencia en las dos |
| 3-4 de noviembre | `presentacion.py --video` con la ventana nueva (panel Números) | Igual a la referencia |
| 4 de noviembre | `exposicion.bat` tal cual, en tiempo real con sonido (ensayo final) | Igual a la referencia; entra a cada nivel con 3 vidas |

  El resultado no depende de la ventana, el sonido ni la grabación: solo de los modelos, la semilla y las versiones de las librerías.
- Respaldo: `videos/corrida_interfaz_semilla85_sonido.mp4` (ventana de la exposición con sonido, idéntica a la referencia).
