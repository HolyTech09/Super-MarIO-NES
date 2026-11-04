# PIA: agente que termina Super Mario Bros

Introducción al Aprendizaje Profundo, FCFM-UANL. Maestro: Rafael Alfredo Cavazos Martínez.

Equipo: Andrea Carolina Alfaro Sánchez (2050930), Irving Joseafat Rodríguez González (2009177), Ian Alberto Quintanilla Salazar (2064364).

Última actualización: 4 de noviembre de 2026.

Este documento registra lo que hemos decidido después de la fase 1. El 22 de octubre se instaló el entorno en la PC de entrenamiento y se verificaron las librerías; el resultado está en la sección 5.6. El entrenamiento, del 22 al 27 de octubre, está en la sección 5.7. Las decisiones del 28 de octubre al 4 de noviembre, con la exposición por Teams, están en la sección 5.8.

---

## 1. Resumen

Vamos a entrenar un agente con aprendizaje por refuerzo profundo que juegue Super Mario Bros de NES desde el inicio del juego hasta rescatar a la princesa Peach.

El agente sigue la ruta del speedrun de récord mundial, que usa dos zonas de warp y solo pasa por 8 de los 32 niveles. No usará glitches y no buscamos mejorar el tiempo del récord: la meta es terminar el juego por esa ruta.

La inspiración es MarI/O, de SethBling (2015). Nuestro enfoque es distinto: MarI/O usó NEAT, que es neuroevolución, sobre Super Mario World, y aprendió un solo nivel. Nosotros usaremos redes neuronales convolucionales que aprenden directo de la imagen del juego, que es lo que corresponde a esta materia.

## 2. Equipo y roles

| Integrante | Rol | Actividades |
|---|---|---|
| Ian Alberto Quintanilla Salazar | Analista | Marco teórico, definición de lenguaje y librerías |
| Irving Joseafat Rodríguez González | Desarrollador principal | Desarrollo del modelo, entrenamiento y pruebas |
| Andrea Carolina Alfaro Sánchez | Documentación | Documentación del proyecto |

Canal de comunicación: chat grupal de MS Teams.

## 3. Elección del juego

En la fase 1 quedó como opción principal un bot de plataformas retro y como respaldo un bot de juegos de suma cero. Comparamos tres candidatos:

| Criterio | Super Mario Bros (NES) | Super Mario World (SNES) | Ajedrez |
|---|---|---|---|
| Entorno disponible | gym-super-mario-bros, se instala con pip e incluye el juego | stable-retro, la ROM la tendríamos que conseguir nosotros | Fácil de programar |
| Resultados previos con deep learning | Muchos; un agente PPO de referencia completó 31 de 32 niveles | Pocos | Muchos, pero con cómputo enorme estilo AlphaZero |
| Complejidad del juego | Niveles casi lineales y pocos botones | Capa, giro, Yoshi, niveles verticales y salidas secretas | Reglas simples, jugar bien es muy difícil |
| Impacto en la presentación | Alto | Alto | Medio, cualquier motor gratuito le gana |
| Riesgo en el plazo | Bajo a medio | Alto | Bajo |

Elegimos Super Mario Bros de NES. Es el camino con más referencias para comparar y depurar, y aprender a jugar desde los píxeles con una red convolucional encaja con la línea de visión computacional que definimos en la fase 1.

## 4. Alcance

### 4.1 Objetivo

El agente juega Super Mario Bros desde el encendido, sigue la ruta del récord sin glitches y termina cuando rescata a Peach.

### 4.2 Ruta

| Orden | Nivel | Qué tiene que hacer el agente | Dificultad |
|---|---|---|---|
| 1 | 1-1 | Llegar a la bandera | Baja |
| 2 | 1-2 | Subir al techo al final del nivel, caminar por encima y entrar al tubo del mundo 4 | Media |
| 3 | 4-1 | Llegar a la bandera | Baja a media |
| 4 | 4-2 | Golpear el bloque oculto, subir por la enredadera y entrar al tubo del mundo 8 | Muy alta |
| 5 | 8-1 | Llegar a la bandera | Media |
| 6 | 8-2 | Llegar a la bandera | Media |
| 7 | 8-3 | Llegar a la bandera | Media |
| 8 | 8-4 | Elegir los tubos correctos del laberinto, pasar a Bowser y tomar el hacha | Alta |

### 4.3 Criterio de éxito

Una sola corrida continua, grabada en video, que empiece en el 1-1 y llegue a la escena de Peach. Puede usar todas las vidas que tenga.

### 4.4 Qué queda fuera

- Glitches de cualquier tipo, aunque el agente los descubra solo.
- Mejorar o igualar el tiempo del récord.
- Jugar los 32 niveles.
- Super Mario World.

### 4.5 La ruta de referencia

Tomamos la ruta del video de Kosmic, "Super Mario Bros. Speedrun in 4:55.913", récord mundial del 24 de septiembre de 2018 que ya fue superado. Según la descripción del propio video, ese récord usa trucos de precisión de un cuadro que nosotros vamos a evitar:

- Saltar la bandera con un salto exacto al pie del asta en 1-1, 4-1 y 8-3, y una versión mejorada del mismo truco en 8-2.
- Un clip de tubo en 1-2.
- En 4-2, meterse dentro de una pared para que un tubo lo mande al mundo 8 sin subir por la enredadera. Un truco parecido en el tercer cuarto de 8-4.
- Saltar estando dentro de un tubo en 8-4, durante una ventana de un solo cuadro.

En nuestra versión, el warp de 4-2 se hace por la forma legítima: bloque oculto y enredadera.

## 5. Enfoque técnico preliminar

Ian propuso librerías y versiones en `Librerias_y_versiones_Bot_Super_Mario_Bros.docx`. Se instalaron y probaron el 22 de octubre con algunos ajustes, que están en la sección 5.6 y en la versión revisada del documento, `Librerias_y_versiones_Bot_Super_Mario_Bros_revisado.docx`.

### 5.1 Entorno

- gym-super-mario-bros, versión 9.1.0, publicada el 10 de junio de 2026. Ahora usa Gymnasium en lugar de Gym, exige Python 3.13 o más nuevo y depende de nes-py 9.0.1 o más nuevo, un emulador de NES que se compila en C++. El repositorio advierte que en Windows las fallas de instalación suelen venir del compilador.
- Hay un entorno por nivel, por ejemplo SuperMarioBros-4-2-v0, con una sola vida. También hay uno del juego completo, SuperMarioBros-v0, con tres vidas.
- Cada paso devuelve datos útiles: mundo, nivel, posición x y y, tiempo restante, estado de Mario y si llegó a la bandera o al hacha.
- La recompensa por defecto premia llegar a una posición nueva más lejana y suma eventos como monedas, power-ups, completar el nivel, presión de tiempo y castigo por morir. Viene recortada entre -15 y 15.
- Los tutoriales viejos de Mario usan la API anterior de Gym y no van a correr tal cual con esta versión. Habrá que adaptarlos.

### 5.2 Modelo

- Un agente por nivel. Es la forma estándar y la que mejores resultados tiene: el repositorio de referencia de PPO completó 31 de 32 niveles con un modelo por nivel, contra 19 de 32 con A3C.
- Algoritmo: PPO, Proximal Policy Optimization (Schulman et al., 2017).
- Red: convolucional sobre la imagen preprocesada, en escala de grises, reducida, con varios cuadros apilados y repitiendo cada acción varios cuadros.
- Un controlador juega el juego completo. En cada nivel lee el mundo y el nivel actuales y carga el modelo que corresponde.

### 5.3 Acciones

El juego necesita los botones abajo y arriba: abajo para entrar a los tubos de 1-2, 4-2 y 8-4, y arriba para subir la enredadera de 4-2. El conjunto de acciones simple que usan casi todos los tutoriales no los incluye. El conjunto COMPLEX_MOVEMENT de la librería sí trae ambos.

### 5.4 Niveles difíciles

En 1-2, 4-2 y 8-4 avanzar a la derecha no basta, y la recompensa por defecto no le enseña al agente lo que tiene que hacer. Hay tres técnicas, que se pueden combinar:

1. Imitación. Irving juega esos niveles y se graban sus partidas. Con ellas entrenamos primero la red para copiarlo y después PPO la afina. Decidimos que juegue una sola persona para que las demostraciones sean consistentes: si dos personas resuelven el mismo salto de forma distinta, la red recibe ejemplos contradictorios.

   La grabación no puede ser un video de la pantalla, porque el video no guarda qué botones se presionaron, y eso es justo lo que la red tiene que aprender. Irving tiene que jugar dentro del emulador del entorno, con un programa que registre cada cuadro junto con los botones presionados en ese momento. Como el emulador es determinista, basta con guardar la secuencia de botones para regenerar todas las imágenes después.

   Reglas para grabar: seguir siempre el mismo camino, subir por la enredadera en 4-2, no usar glitches y usar solo combinaciones de botones que existan en el conjunto de acciones del agente. Conviene grabar también algunas recuperaciones, por ejemplo corregir después de un salto corto. Un modelo que solo vio partidas perfectas no sabe qué hacer cuando se desvía, y ese es el punto débil conocido de la imitación pura.
2. Currículo inverso desde estados guardados (Florensa et al., 2017). El entrenamiento empieza cerca de la meta, por ejemplo justo debajo del bloque oculto, y luego arranca cada vez más atrás. La corrida final sí empieza desde el encendido.
3. Recompensa por puntos de control. Se premian posiciones intermedias leídas de la memoria del juego, como el bloque, la enredadera o el tubo correcto.

Cómo se comportan los entornos de un solo nivel en un warp, según el código de la librería: el episodio no termina al entrar al tubo y sigue en el mundo de destino; además, llegar a la bandera normal de 1-2 o 4-2 cuenta como éxito. Por eso usamos un criterio propio (sección 5.6). Falta confirmarlo en vivo con una partida que llegue al warp.

### 5.5 Otros puntos

- Presión de tiempo. No buscamos velocidad, pero el reloj del nivel mata a Mario si se agota, y un agente sin prisa tiende a quedarse dando vueltas.
- Repetición determinista. El emulador es determinista: cuando una corrida completa salga bien, guardamos la secuencia de acciones y la reproducimos idéntica en la presentación.
- Revisión de glitches. Al revisar los videos comprobamos que en 4-2 suba por la enredadera y que en 8-4 entre por los tubos normales.

### 5.6 Entorno verificado el 22 de octubre

Se instaló en la PC de entrenamiento, en un entorno virtual dentro de `PIA/.venv`. Las versiones están fijadas en `PIA/requirements.txt`.

| Paquete | Versión | Cambio respecto a la propuesta de Ian |
|---|---|---|
| Python | 3.14.7 | Era 3.13.x. Es el que ya tenía la PC y todo tiene paquetes compilados para él |
| gym-super-mario-bros | 9.1.0 | Igual |
| nes-py | 9.0.1 | No estaba en la tabla; ya trae paquete compilado para Windows, sin compilador de C++ |
| Gymnasium | 1.2.3 | Igual; es la más nueva que acepta SB3 2.8.0 |
| Stable-Baselines3 | 2.8.0 | Igual |
| PyTorch | 2.10.0+cu128 | Misma versión, pero desde el índice de CUDA 12.8 |
| OpenCV | 4.10.0.84 | Igual |
| NumPy | 2.5.4 | Igual (2.x) |
| pyglet | 1.5.8 | Nuevo. pip elige 1.5.21, que no abre la ventana en Python 3.13 o superior (pyglet #1238) |
| pygame-ce | 2.5.8 | Nuevo, para el grabador de demostraciones |
| TensorBoard | 2.21.0 | Nuevo, para las gráficas del entrenamiento |
| imageio e imageio-ffmpeg | 2.38.1 y 0.6.0 | Nuevos, para grabar video |

Lo que se comprobó:

- PyTorch usa la RTX 4070 (`torch.cuda.is_available()` da True). El comando del documento original, `pip install torch==2.10.0`, instala desde PyPI la versión solo para CPU. Además, instalar SB3 antes que torch hace que pip traiga torch de PyPI. Hay que instalar torch primero, desde `https://download.pytorch.org/whl/cu128`.
- El emulador corre a unos 915 cuadros por segundo con un solo entorno. Con nuestros wrappers (4 cuadros por acción, gris, 84 × 84) el agente da unos 130 pasos por segundo con 1 entorno, 760 con 8, 1,260 con 16, 1,400 con 24 y 1,740 con 32. Entrenando con 16 entornos, PPO avanza unos 43,000 pasos por minuto, contando las actualizaciones en la GPU.
- La misma secuencia de botones reproduce la misma partida: RAM e imagen idénticas cuadro por cuadro en 1-1, 1-2 y 4-2. `dump_state` y `load_state` restauran el estado exacto.
- Los estados de `dump_state` no se pueden guardar en disco ni pasar entre procesos. Para el currículo inverso guardamos la secuencia de botones y la reproducimos dentro de cada proceso.
- La recompensa de la librería cambió en la versión 9: suma avance, tiempo, puntos, monedas, power-ups, +50 al terminar y -25 al morir, y la recorta entre -15 y 15 en cada cuadro, así que la meta y la muerte quedan topadas. Además, la posición máxima no se reinicia al cambiar de área, así que tras la enredadera de 4-2 o los tubos de 8-4 no hay recompensa por avanzar. Esto confirma que hacen falta los puntos de control.
- La pantalla que devuelve el emulador es una vista que se sobrescribe en cada paso. Hay que copiarla antes de guardarla; por eso `RecordVideo` de Gymnasium graba videos congelados y nosotros grabamos con imageio.
- La librería `imitation` no sirve: exige SB3 2.2 y Gymnasium 0.29. La clonación de comportamiento la programamos en PyTorch.
- El modo humano de la librería se abre con `gym_super_mario_bros --env SuperMarioBros-v0 --mode human --actionspace complex` (no con `python -m`, porque el paquete no trae `__main__`). La ventana funciona con pyglet 1.5.8; el teclado falta probarlo con una persona.

Primer resultado, 1-1 con SB3 (22 de octubre): el entrenamiento se detuvo solo a los 1.7 millones de pasos, en 37 minutos, con 96% de éxito en los últimos 100 episodios. La política determinista llega a la bandera desde los 900 mil pasos. En la evaluación con la política estocástica completó 48 de 50 partidas. Modelo en `modelos/1-1/mejor.zip` y video en `videos/1-1_mejor.mp4`. Con esto queda cumplido el escalón mínimo de la sección 7.

Criterio de éxito por nivel en nuestro wrapper (`codigo/entorno.py`): en 1-2 y 4-2 el éxito es aparecer en el mundo 4 o en el mundo 8, y el episodio termina en cuanto cambia el mundo o el nivel; la bandera normal cuenta como fracaso. En los demás niveles el éxito es la bandera o el hacha. Al final de cada episodio se suma +50 por éxito o -50 por fracaso. Si Mario pasa 300 pasos sin superar su posición máxima en el área donde está, el episodio termina como fracaso; la posición se mide por área (RAM 0x750) porque x vuelve a empezar después de cada tubo o enredadera.

Pendiente de diseño para 1-2 y 4-2, encontrado en la revisión del código del 22 de octubre: con la recompensa actual, a PPO le conviene más seguir a la derecha por la ruta equivocada que tomar el warp. La recompensa de avance de la librería paga cientos de puntos por seguir hasta la bandera o el tubo al mundo 5. En cambio, el área de la enredadera de 4-2 tiene x menores que el máximo ya alcanzado, así que ahí el avance no paga nada. Además, con gamma de 0.9 un premio que llega 80 o 100 pasos después pesa casi cero. Antes de entrenar esos niveles hay que:

- Quitar la recompensa de avance pasado el punto de no retorno, o terminar ahí el episodio como fracaso.
- Agregar las recompensas por puntos de control: bloque oculto, entrar al área de la enredadera, tubo correcto.
- Considerar un gamma más alto.

Los puntos exactos se van a confirmar con las partidas grabadas por Irving, porque en el área de la enredadera la ruta cruza el puente y regresa a la izquierda hasta el tubo 8.

### 5.7 Niveles con warp sin partidas grabadas: explorador y currículo inverso (22 de octubre, noche)

Irving todavía no graba demostraciones, así que para avanzar con los warps se agregaron dos piezas. Las partidas de Irving las pueden reemplazar en cuanto existan, porque usan el mismo formato `.npz`.

1. **Explorador** (`codigo/explorar.py`). Es una búsqueda tipo Go-Explore (Ecoffet et al., 2021) que aprovecha que el emulador es determinista:
   - guarda estados del emulador agrupados en celdas (área, posición x e y aproximadas y tamaño de Mario);
   - regresa a las celdas menos visitadas y desde ahí prueba acciones al azar;
   - para cuando aparece en el mundo de destino;
   - la secuencia encontrada se repite desde el inicio para confirmarla y se guarda como demostración.

   No es el agente: es una forma de conseguir estados cerca de la meta para el currículo.
2. **Currículo inverso** (`entrenar.py --demo`), como en el plan (sección 5.4, técnica 2):
   - los episodios arrancan en estados de la demostración, primero junto a la meta;
   - el arranque retrocede 10% de la demo cada vez que el agente logra 60% de éxito en 64 episodios;
   - al llegar al inicio, la mitad de los episodios empiezan desde el inicio real;
   - el nivel solo se da por dominado si el agente gana desde el inicio real: la política determinista y al menos 9 de 10 partidas estocásticas.

Resultado en 1-2: el explorador encontró en 19 minutos una secuencia de 489 acciones que llega al mundo 4. El video confirma que la ruta es legítima: sube por los elevadores, camina sobre el techo hasta la zona de warp y entra al tubo marcado 4.

Ajustes de recompensa para 1-2:

- Pasado x = 2880 ya no se paga avance, para que no convenga seguir hacia los tubos 3 y 2.
- Hay un bono único de +20 al estar sobre el techo en el tramo final (x ≥ 2300 y y por encima de la pantalla). Es el punto de control de la sección 5.4.
- Se entrena con gamma 0.98 en lugar de 0.9, para que el premio del warp alcance a la decisión de subir al techo.

El entrenamiento del 1-2 con currículo empezó el 22 de octubre a las 22:36.

Lo que pasó en la noche del 22 al 23 de octubre:

- **Revisión del currículo.** Una revisión del código encontró que el currículo retrocedía con el éxito promedio de todos los arranques, no con el del tramo nuevo, así que podía retroceder sin que el agente resolviera ese tramo. Se corrigió:
  - la mitad de los arranques caen en la frontera, el tramo recién agregado;
  - solo esos episodios deciden si se retrocede;
  - `mejor.zip` se elige por ganar desde el inicio real.
- **1-2: colapso de la política.** Con gamma 0.98, tasa de aprendizaje 1e-4 y 10 épocas, al llegar al 40% de la demo el éxito cayó de 61% a 1%. Las señales:
  - la KL aproximada subió de 0.008 a 0.054;
  - la fracción recortada, de 0.06 a 0.33;
  - la varianza explicada bajó a -0.24.

  Se reanudó desde el checkpoint de 2 millones de pasos con tasa de aprendizaje 5e-5 y `target_kl` 0.02, que corta la actualización si la política cambia demasiado. Con eso quedó estable. Es un buen ejemplo para el reporte de por qué PPO limita el tamaño del cambio de la política.
- **4-1: se atoró sin currículo.** El entrenamiento normal se quedó 1.4 millones de pasos (de 0.8 a 2.2 millones) en x ≈ 1844, donde Lakitu lanza Spinies junto a un tubo con planta piraña. El explorador encontró la ruta completa en 19 minutos (468 acciones, legítima según el video), y el entrenamiento siguió desde el checkpoint de 2 millones con currículo inverso.
- **4-2: el explorador no basta.** En tres intentos de 45 minutos con 4 procesos:
  - la enredadera sí brota, del bloque en x ≈ 1020 junto a los elevadores;
  - Mario nunca la agarra, ni con celdas que distinguen la enredadera y el estado de trepar.

  Queda el camino del plan original: que Irving grabe la ruta del 4-2 con `grabarDemo.py`. Esa demo entra directo al currículo con `entrenar.py --demo`.
- **4-1 resuelto con currículo y actualizaciones suaves.** La primera corrida con currículo (tasa 1e-4, sin `target_kl`) se quedó en el 10% de la demo y olvidó el inicio del nivel. Se continuó desde su mejor modelo con tasa 5e-5, `target_kl` 0.02 y umbral de 50%. Hacia los 7.7 millones de pasos totales, la política determinista completa el 4-1 desde el inicio real (x = 3593), y la estocástica gana 4 o 5 de cada 10.
- **Memoria.** Con dos entrenamientos a la vez apareció el error "paging file is too small" y uno se colgó. El `SubprocVecEnv` de SB3 hace que cada proceso de entorno importe torch con todas sus DLL de CUDA: 1.7 GB por proceso en Windows. Se reemplazó por `codigo/procesosLigeros.py`, que conserva el mismo protocolo pero los hijos no cargan torch, y se limitaron a 1 los hilos de OpenBLAS y OpenCV en los hijos. Ahora cada proceso pesa unos 35 MB, a la misma velocidad.
- **8-1 y 8-2: demo parcial.** En 45 minutos el explorador llega cerca del final (x ≈ 5700 en 8-1) pero no a la bandera. Ahora, si no hay éxito, guarda el camino a la celda más avanzada como demo parcial. El currículo arranca desde ahí y PPO aprende el tramo final, justo lo que la búsqueda al azar no resuelve.
- **4-2 grabado por Irving (23 de octubre, 8:40).** Grabó con `grabarDemo.py` 3 partidas exitosas de la ruta de la enredadera, de 725, 797 y 922 pasos. Las tres se repiten idénticas y el video confirma la ruta legítima: revela los bloques ocultos, sube al área del cielo y entra al tubo del mundo 8. Hubo 20 intentos de práctica guardados como fallo, uno de ellos al warp del mundo 5. El entrenamiento del 4-2 con currículo arrancó desde la partida de 725 pasos, con gamma 0.98, tasa 5e-5, `target_kl` 0.02 y umbral de 50%. Para hacerle lugar se pausó el 8-1 en 6 millones de pasos (`modelos/8-1_reanudar.zip`).
- **8-4 grabado por Irving (23 de octubre, 11:40).** Grabó una partida exitosa de 697 pasos, después de unos 260 intentos. El video confirma la ruta legítima: laberinto del castillo por los tubos normales, sección de agua, última sala, salto sobre Bowser y hacha. Se repite idéntica (`demostraciones/8-4/20261023_113955_exito.npz`).
  - A pedido de Irving, el grabador cambió de controles: I J K L o flechas para moverse, D salta y S corre.
  - Para reducir el retraso, la ventana la escala SDL y el ritmo usa una espera exacta. El retraso de hasta 4 cuadros es inherente, porque se graba una acción cada 4 cuadros, igual que juega el agente.
  - El 8-4 se entrena cuando se libere lugar, sin pasar de 4 entrenamientos a la vez, para no saturar la GPU ni la memoria.
- **4-2: error de recompensa en el cielo (corregido a las 11:45).** El primer entrenamiento del 4-2 pasó 3.8 millones de pasos con 0% de éxito, arrancando junto al tubo 8. Al arrancar en un estado guardado, la librería toma como máximo la x de ese estado (811). Con el tope de premio de 1100, caminar hacia los tubos 7 y 6 pagaba unos +29, contra +5 por entrar al tubo 8, y el agente aprendió a ir a la derecha.

  El tope ahora depende del tipo de área (RAM 0x74E, que cambia de 2 a 1 al subir al cielo): 1100 en el subterráneo y 830 en el cielo. Además, estar a la derecha del tubo 8 en el cielo cuesta -0.1 por paso. Se reinició el 4-2 desde cero y el currículo avanzó en 4 minutos.

  Lección para el reporte: con currículo inverso la recompensa se evalúa desde estados intermedios, y un atajo de recompensa que no se ve al empezar desde el inicio aparece al arrancar a mitad del nivel.
- **1-2: el agente ya hace el warp.** Con 15.3 millones de pasos, la política estocástica completa el warp al mundo 4 en 8 de 16 partidas desde el inicio real. La determinista llega a la zona de warp pero se atora contra el tubo 3, porque mantiene el salto apretado y la imagen no cambia. Se agregó un castigo de -0.1 por paso en el piso de la zona de warp a la derecha del tubo 4 y se siguió entrenando.
- **Dato técnico:** RAM 0x750 no es el área "física". Cambia a 0x2F a mitad del subterráneo de 4-2, porque el juego carga ahí el destino del tubo o la enredadera. Sirve para agrupar celdas, pero no hay que interpretarlo como área visible.

Revisión de la tarde del 23 de octubre (14:00 a 14:45). El 8-3 terminó sus 10 millones de pasos sin dominarse: currículo al 20%, aunque la política determinista ya llega a la bandera desde el inicio en la última evaluación. Los demás se revisaron jugando desde el inicio real y guardando el cuadro donde falla cada partida (`diagInicio.py` y `fotoAtorado.py` en el scratchpad). Salieron cuatro problemas.

- **El contador de estancamiento mataba el 4-2.** El avance se medía por área usando RAM 0x750, que apunta al destino antes de llegar (dato técnico de arriba). En 4-2 el cielo heredaba la x máxima del subterráneo, unos 1020, y nunca la superaba. A los 300 pasos de cambiar el puntero, el episodio terminaba como fracaso. Al repetir la demo de Irving con el corte activo, terminaba en el paso 579 de 725. Desde el inicio real era imposible ganar; el currículo no lo había mostrado porque solo arrancaba ya en el cielo.

  Ahora el área es la pareja (0x750, 0x74E): el tipo de área cambia hasta que la nueva área se carga. Las demos de 1-2, 4-2, 8-1, 8-2, 8-3 y 8-4 se repiten con el corte activo sin terminar antes de tiempo.
- **4-2: nada invitaba a regresar al tubo 8.** Irving se pasó del tubo 8 y regresó: en la demo x sube hasta 977 y baja a 811. El avance de la librería solo paga nuevas x máximas, así que regresar a la izquierda no paga nada. El castigo a la derecha del tubo empujaba a la izquierda y el agente aprendió a correr hasta la orilla (x = 782): ganaba 4 de 30 partidas al 90% del currículo, solo las que arrancaban ya sobre el tubo.

  Se agregó un premio por acercarse al tubo: +1 por cada píxel que Mario se acerca a la x del tubo y -1 por cada píxel que se aleja, solo dentro del área del warp. Ir y regresar suma cero, así que no se puede explotar. Desde la frontera, seguir la demo ahora vale más que correr a la izquierda, quedarse quieto o ir a la derecha.
- **1-2: el agente no bajaba al cuarto del warp.** Desde el inicio real ganaba 1 de 20. 7 partidas se atoraban sobre el techo en x ≈ 2817, con el cuarto del warp a la vista abajo. Para entrar al cuarto hay que correr por el techo hasta un hueco en x ≈ 2990-3040, a la derecha de los tubos 2 y 3, y luego regresar a la izquierda hasta el tubo 4. El diseño anterior lo impedía:
  - el tope de premio estaba en 2880, así que correr hacia el hueco no pagaba;
  - el castigo por paso del piso a la derecha del tubo 4 cubría justo donde se cae.

  El tope pasó a 3010, el final del techo, y se agregó el mismo premio por acercarse al tubo 4 (x = 2856) dentro del cuarto. Las otras fallas del 1-2 son del inicio: atorado en la escalera de bloques (x ≈ 300) y muertes con Koopas y Goombas (x ≈ 900 y 1190).
- **8-2 y 8-3: el currículo nunca practicaba el inicio.** El currículo retrocede si el agente gana desde la frontera, pero ganar desde ahí implica terminar el resto del nivel. En 8-2 eso ronda el 50%, y se quedó horas al 10%. Mientras tanto, el primer 10% del nivel nunca se practicaba: desde el inicio real ganaba 0 de 20. Morían en x ≈ 330, sobre la escalera, por los Spinies de Lakitu y el Koopa volador del arranque.

  Ahora el 15% de los episodios arranca siempre en el inicio real; antes solo pasaba al llegar el currículo a 0%. Además, cada 500 mil pasos se juegan 20 partidas estocásticas desde el inicio real, aunque el currículo no haya llegado ahí. Ese dato decide `mejor.zip` y queda en TensorBoard (`nivel/exito_desde_inicio`).

- **El avance pagaba solo nuevas x máximas de todo el nivel.** La recompensa por avance de la librería se basa en la x máxima global. Donde x vuelve a empezar, no pagaba nada:
  - el cielo del 4-2: x de 75 a 977, contra 1079 en el subterráneo;
  - el agua del 8-4: x de 56 a 1074, contra 3501 en el castillo.

  Desde el currículo sí pagaba, porque al cargar un estado la librería toma esa x como máximo. La misma acción valía distinto según desde dónde empezara el episodio.

  Ahora `MarioPreprocesado` rearma la recompensa con los componentes de la librería y cambia su avance por un avance por área, con la misma pareja (0x750, 0x74E). El tipo de área cambia un cuadro antes que la x, así que en los primeros 10 cuadros de un área nueva un salto de x reinicia su máximo. El corte por estancamiento usa el mismo cálculo.

  Con las demos, 1-2, 4-1, 8-1, 8-2 y 8-3 dan la misma recompensa que antes. 4-2 sube de 178 a 254 y 8-4 de 301 a 382.

Se relanzaron con el código nuevo:

- 1-2 desde 20.3 millones de pasos;
- 8-1 desde 6.3 millones;
- 8-2 desde 14.5 millones;
- 4-2 desde cero, porque su política solo había aprendido a correr a la izquierda. Se relanzó otra vez a las 14:55 con el avance por área (`entrenamiento_4-2_e.log`).

1-2, 8-1 y 8-2 siguieron con la recompensa de la librería: en sus niveles da lo mismo.

- **4-2: el cuarto del warp se entra por arriba, igual que en 1-2 (16:45).** Con 1.1 millones de pasos, el 4-2 seguía al 90% del currículo y ganaba 5 de 24 partidas. Al ver los cuadros quedó claro el camino:
  - el cuarto del warp tiene paredes y techo;
  - se entra por un hueco del techo en x ≈ 957-989, a la derecha del tubo 6;
  - luego hay que regresar a la izquierda pasando los tubos 6 y 7 sin entrar, hasta el tubo 8.

  El diseño anterior castigaba justo ese camino: el tope de premio de 830 y el castigo de x > 840 también cubrían el techo, así que correr hacia el hueco no pagaba y costaba. Se corrigió:
  - el tope en el cielo sube a 990, el borde del hueco;
  - el castigo y el premio por acercarse al tubo 8 aplican solo dentro del cuarto (x ≥ 780 y y < 200).

  Desde todos los puntos probados del tramo final (índices 140 a 177 de la demo), seguir la demo es lo que más paga con descuento. Se relanzó desde cero (`entrenamiento_4-2_f.log`).

  Un riesgo pendiente: el agente aprendió a pasarse del tubo 8 y caer en el hueco junto a la pared izquierda (x = 782). Sale de ahí solo saltando a la derecha sobre el tubo. El premio por acercarse lo empuja a hacerlo, pero hay que verificarlo.

  Se confirmó a los 800 mil pasos: 5 de 24 partidas ganadas, y 15 de las fallidas terminaron en ese hueco, saltando contra la pared hasta el corte de 300 pasos. Ahí no costaba nada: el corte por estancamiento llega tan tarde que con gamma 0.98 casi no pesa. Se agregó el mismo castigo por paso al hueco (760 < x < 795, dentro del cuarto). Las zonas de castigo ahora aceptan `xMax`. Se relanzó desde cero (`entrenamiento_4-2_g.log`).
- **4-2: guías por región (20:05).** Con el castigo del hueco, el currículo pasó al 80%, pero a los 4.2 millones de pasos el agente ganaba solo 5 de 30 partidas. Las fallas:
  - se pasaba del hueco del techo, regresaba por arriba y se quedaba sobre el techo encima del tubo 8, donde no había ni castigo ni guía;
  - se quedaba en el piso entre los tubos 8 y 7 (x 828-840), la franja que el castigo no cubría;
  - entraba al tubo 7 o al 6.

  El premio por acercarse se generalizó a guías por región (`guiasPorNivel`): sobre el techo apunta al hueco (x = 973) y dentro del cuarto al tubo 8 (x = 811). Al cambiar de región no se paga nada en ese paso. El castigo por paso cubre ahora todo el cuarto menos el tubo 8 (797-828). Desde todos los puntos probados, seguir la demo sigue siendo lo que más paga. Se continuó desde el checkpoint de 4.3 millones (`entrenamiento_4-2_h.log`), porque esa política ya sabía cruzar el cielo y entrar al tubo 8.
- **4-2: la ventana para entrar al tubo mide unos 6 píxeles (22:00).** Con las guías, el agente seguía quedándose a la izquierda del tubo 8. Las probabilidades de la red en ese punto mostraron que Mario estaba sobre la orilla izquierda del tubo (x ≈ 788, y = 127) y apretaba abajo 21% de las veces, sin efecto. Una prueba directa mostró que abajo solo entra con x ≈ 805-811. Se ajustó:
  - la zona sin castigo dentro del cuarto ahora es solo esa ventana (800-816), en lugar de todo el tubo;
  - la guía del cuarto apunta a x = 808 con peso 2.

  Se continuó desde 6.5 millones de pasos (`entrenamiento_4-2_i.log`).
- **8-2 terminó su corrida (21:57).** Con 22.5 millones de pasos, la política determinista llega y la estocástica gana 60-65% desde el inicio real. Antes de los arreglos ganaba 0%. Su lugar lo tomó la continuación del 8-1 (`entrenamiento_8-1_d.log`), que al terminar su corrida anterior ganaba 20% desde el inicio real.
- **8-3 dominado (23:06).** El éxito desde el inicio real subió de 1 de 20 (10 millones de pasos) a 90% (14.4 millones), y la política determinista también llega. Su lugar lo tomó la continuación del 4-1 desde `mejor.zip` (`entrenamiento_4-1_d.log`), porque solo ganaba 56% de 48 partidas.
- **El criterio de dominio era demasiado optimista (23:40).** La evaluación de versiones, con 48 partidas por versión, da:
  - 1-2: 75% para `mejor.zip`;
  - 8-3: 62-69%;
  - 8-2: 67% (no se detuvo, terminó su corrida).

  Las corridas de 1-2 y 8-3 se detuvieron al medir 90% en 20 partidas. Medir 20 partidas cada 100 mil pasos y detenerse en la primera que da 90% es una prueba repetida: con un éxito real de 65-75%, tarde o temprano una medición sale alta por suerte. Ahora, cuando 20 partidas dan 90% o más, se juegan 40 más y el nivel solo se da por dominado si el éxito sobre las 60 es de al menos 85%. Por la misma razón, `mejor.zip` (el máximo de muchas mediciones de 20) sobrestima su propio éxito. El número que va al reporte es el de `evaluarVersiones.py`. 1-2 y 8-3 se continuarán con el criterio nuevo cuando haya lugar.
- **4-2: olvido catastrófico e imitación (24 de octubre, 2:15).** Con la ventana del tubo, el 4-2 llegó a ganar 18 de 30 partidas desde el 70% del currículo (9.8 millones de pasos). Al pasar la frontera al 60%, que ya es el subterráneo junto a la enredadera, el éxito cayó a 5 de 30. Incluso arrancando encima del tubo 8, el agente se bajaba a la izquierda en lugar de entrar. La red olvidó un tramo que se ve muy distinto (cielo contra subterráneo) al entrenar el nuevo.

  Se agregó lo que el plan original pedía para 4-2 y 8-4: imitación de las partidas de Irving (`entrenar.py --imitacion`), como en DAPG (Rajeswaran et al., 2018).
  - Se repiten las 3 partidas exitosas del 4-2 y se guardan las 2444 pilas de 4 cuadros con la acción de Irving.
  - Antes de cada recolección de PPO, la política da 8 pasos de clonación de comportamiento (minimizar -log π(a de Irving | s), lotes de 256) con el mismo optimizador.
  - Va antes de recolectar y no después: si la política cambiara entre la recolección y la actualización, la razón de probabilidades de PPO ya no partiría de 1 y `target_kl` cortaría las épocas.

  Prueba: con 30 rondas, el acierto sobre las acciones de Irving sube de 8% a 59%. Se continuó desde el checkpoint de 9.8 millones (`entrenamiento_4-2_j.log`). En TensorBoard quedan `imitacion/perdida` e `imitacion/acierto`.

  Resultado de la primera prueba (1.6 millones de pasos):
  - el acierto llegó a 69% y la KL de PPO se mantuvo en rango;
  - el agente dejó de entrar a tubos equivocados y de quedarse sobre el techo;
  - pero el currículo regresó al 90% y ahí ganaba 8 de 24 partidas, contra 18 de 30 al 70% antes de la imitación.

  Las fallas que quedaban eran en el piso del cuarto: entre los tubos 8 y 7 (x 826-850, y = 79) o junto a la pared (x ≈ 784). No sabía subirse al tubo 8, y las partidas de Irving no tienen esa situación, porque él llega al tubo 8 saltando por encima de los tubos 6 y 7. Al principio la imitación además movió mucho la política (pérdida de 6.2 a 1.4 en pocas rondas).

  Ajustes (3:30):
  - la guía del cuarto también cuenta la altura: +1 por píxel que Mario se acerca a y = 127, la altura de la boca del tubo;
  - la imitación baja de 8 a 2 lotes por ronda (`--imitacion 2`);
  - se continuó otra vez desde 9.8 millones (`entrenamiento_4-2_k.log`).

  Resultado (5:00): peor. A los 2.6 millones de pasos el éxito al 80% bajó a 3-8%, y en la prueba ganó 4 de 20 partidas. En los episodios fallidos la acción "nada" aparece de 80 a 170 veces. La red copió las pausas de las partidas humanas, y con ellas deambulaba por el cuarto hasta el corte. Conclusión: en este nivel, la clonación de comportamiento con pocas partidas humanas estorba más de lo que ayuda. Las partidas de Irving siguen siendo útiles para el currículo, no para imitar acción por acción.

  Se dejó la opción en el código (`--imitacion N`) para documentarla en el reporte como experimento negativo. El 4-2 se continuó otra vez desde 9.8 millones, sin imitación y con la guía de altura (`entrenamiento_4-2_l.log`).
- **4-2: el "olvido" era recompensa (6:10).** Sin imitación, el currículo pasó al 60% en media hora y el éxito volvió a caer a 3%. En todos los arranques del subterráneo, el agente terminaba en x = 1138-1139, sobre el piso y pasado el bloque de la enredadera.

  El tope de premio en el subterráneo estaba en 1100. Irving agarra la enredadera en x ≈ 1031: se sube a una plataforma (y = 159), salta a un bloque escondido y trepa. Con el tope en 1100, correr por el piso hacia la derecha seguía pagando. Esos episodios fallidos de 300 pasos llenaban las recolecciones y arrastraban a la red, por eso parecía olvido del cuarto del warp.

  Se corrigió:
  - el tope del subterráneo baja a 1040;
  - se agregó una guía en el subterráneo junto a la enredadera (x ≥ 950): apunta a x = 1025 y hacia arriba (y = 300), lo que paga subirse a la plataforma y trepar.

  Ahora correr a la derecha da entre -7 y -17 con descuento, y seguir la demo da entre +4 y +28. Se continuó desde 9.8 millones (`entrenamiento_4-2_m.log`).

  Además, el punto de control de la enredadera (objeto 0x2F con x ≥ 900) nunca se pagaba: el objeto 0x2F aparece en las ranuras de enemigos hasta que Mario ya está en el cielo, con x = 75.
- **4-2: la enredadera ya está aprendida y el hueco junto al tubo 8 pasa a ser fracaso (24 de octubre, 12:50).** La corrida m llegó a 17.8 millones de pasos con el currículo todavía al 60%. Se probaron 16 partidas que arrancan solo en el tramo de la enredadera:
  - 12 trepan y llegan al cielo;
  - 6 de esas terminan el nivel;
  - las otras 6 vuelven a fallar en el cuarto del warp, casi todas en el hueco entre la pared izquierda y el tubo 8 (x 782-796), saltando ahí hasta 400 pasos.

  Se agregaron zonas de fracaso (`zonasFracasoPorNivel`): caer al piso de ese hueco (x 778-797, y < 100, en el cielo) termina el episodio como fracaso, igual que caer a un hoyo. Con el castigo por paso, el costo llegaba tarde y repartido en cientos de pasos que además llenaban las recolecciones. Ahora llega de inmediato, justo después del error. Las 3 partidas de Irving siguen terminando con éxito. Se continuó desde 17.8 millones (`entrenamiento_4-2_o.log`).
- **Ablación de épocas en 1-1 (24 de octubre, 9:10).** Para comparar el número de épocas de PPO por actualización, se entrenó 1-1 desde cero con 3, 5 y 20 épocas, contra la base de 10, con los demás hiperparámetros iguales a la base (16 entornos, tasa 1e-4, gamma 0.9). Van en `experimentos/1-1/epocasN` y la gráfica es la `09_comparacion_variantes.png` de `resultados/1-1`. Resultados: 3 épocas dominó en 2.4 M de pasos, 5 épocas en 2.7 M y la base de 10 en 1.7 M. Con 20 épocas no dominó en 3 M: se estancó cerca de 80%, con KL media de 0.033 y fracción recortada de 0.26. Detalle en `hallazgos.md`.
- **Prueba de la corrida completa (24 de octubre, 14:10).** Con los modelos actuales, `corridaCompleta.py --estocastica`, en 6 semillas, pasa 1-1, 1-2 y 4-1 las 6 veces y se detiene en 4-2, que sigue entrenando. Se corrigió que todas las semillas daban la misma partida: `PPO.load` vuelve a fijar la semilla de torch, así que ahora se fija después de cargar los modelos. El controlador ahora registra el poder de Mario al entrar a cada nivel y dónde pierde vidas. Riesgo para la exposición: el juego completo tiene 3 vidas para 8 niveles, así que cada nivel necesita ser muy confiable. Plan: buscar una semilla que complete la ruta y usarla en vivo, porque con el emulador determinista la misma semilla repite la misma partida. El 8-3 se continuó en el lugar de la ablación (`entrenamiento_8-3_c.log`).
- **Arranques fijos en el tramo final (24 de octubre, 14:50).** En 8-4, al pasar la frontera del 50% al 30% (agua y laberinto), el éxito bajó de 17 de 30 a 5 de 30. La mayor causa de muerte pasó a ser Bowser (9 de 25 fallas), aun arrancando junto a él, que al 50% sí lo pasaba. En 4-2 pasó algo parecido con el cuarto del warp. El currículo retrocede y el agente olvida el final.

  Igual que con el inicio real, ahora el 10% de los episodios arranca en el último 10% de la demo (`probabilidadTramoFinal`, `tramoFinal`), mientras la frontera esté antes de ese tramo. Con 8-4 al 30%: 17% de arranques en el inicio real, 13.5% en el tramo final y 42% en la frontera. Se continuaron 8-4 desde 17.5 millones (`entrenamiento_8-4_c.log`) y 4-2 desde 19.5 millones (`entrenamiento_4-2_p.log`).
- **Arranques priorizados por dificultad (24 de octubre, 15:40).** El 8-1 terminó en 38.3 millones de pasos con 40% de éxito desde el inicio real (12 de 30). 6 de las 18 muertes fueron en el mismo lugar (x ≈ 3855-3874): hoyos entre tubos con plantas piraña, donde hay que sincronizar el salto. Ese tramo se practicaba igual que cualquier otro.

  Siguiendo la idea de Prioritized Level Replay (Jiang et al., 2021), pero con estados de arranque en lugar de niveles:
  - cada proceso recuerda dónde terminaron sus últimos 200 episodios fallidos (área y x);
  - el 20% de los arranques elige una foto de la demo con probabilidad proporcional al número de muertes en la misma área hasta 300 píxeles más adelante;
  - se activa con al menos 30 fallas registradas;
  - esos episodios no cuentan para la decisión del currículo, para no sesgarla.

  Prueba: con 40 muertes en x = 3860, los arranques difíciles caen entre x = 3603 y 3858. Se reiniciaron los cuatro entrenamientos con este código para que todos usen la misma versión:
  - 8-1 desde 38.3 millones (`_8-1_g.log`);
  - 8-4 desde 18 millones (`_8-4_d.log`);
  - 4-2 desde 20 millones (`_4-2_q.log`);
  - 8-3 desde 16 millones (`_8-3_d.log`).

  Reparto de arranques con el currículo al 0%: 50% en el inicio real, 10% en el tramo final, 20% difíciles y el resto en la frontera o al azar.
- **8-3 dominado con confirmación (17:53).** Con los arranques priorizados, el 8-3 pasó de 62-69% a 85% sobre 60 partidas desde el inicio real, en 19.7 millones de pasos. Antes, a los 18 millones, la confirmación había dado 78% y el entrenamiento siguió. Su lugar lo tomó el 8-2 (`entrenamiento_8-2_f.log`).

  La evaluación independiente con 48 partidas dio 75% para `mejor.zip`, contra 69% a los 14 millones. La mejora es real pero menor a la que marcó la confirmación, porque esta incluía las 20 partidas con 95% que la dispararon. Se corrigió: ahora solo cuentan las 40 partidas nuevas, y deben dar al menos 85%. Lección para el reporte: cualquier medición que se usa para decidir cuándo parar queda sesgada; el número que se reporta debe salir de una evaluación aparte.
- **4-2: la escalera de bloques ocultos (24 de octubre, 22:00).** El currículo del 4-2 pasó la enredadera (del 60% al 30% en dos horas), pero se atoró en el 30%. Ahí la frontera es justo la llegada a la zona de la enredadera.

  Las 3 partidas de Irving tardan lo mismo en esa zona, 325-345 pasos, y los cuadros explican por qué: hay que revelar varios bloques ocultos (las monedas suben de 1 a 4), subirse a ellos como escalones y desde arriba golpear el bloque de la enredadera. Es una secuencia larga de varios pasos.

  La recompensa ya la paga por partes: +5 por moneda y +2 por los puntos de cada bloque, más la guía de altura. Así que el cuello de botella es la exploración, no la señal.

  Además, la política determinista desde el inicio real corre sin saltar hasta caer en el hoyo del elevador (x ≈ 912-1002). Ese tramo queda antes de la frontera y solo lo ve el 15% de arranques desde el inicio.

  Se lanzó en paralelo una variante con umbral de currículo de 35% (`experimentos/4-2/umbral35`, `entrenamiento_4-2_umbral35.log`), desde el mismo checkpoint de 26 millones. Si practica antes la ruta completa y da mejor éxito desde el inicio, se adopta.
- **8-2 terminó por "dominado" con el criterio anterior (21:40).** La confirmación dio 88% incluyendo las 20 partidas que la dispararon. En 48 partidas independientes, `mejor.zip` (31.7 millones) dio 81%, pero los checkpoints de 28 y 32 millones dieron 40% y 46%: la política oscila entre checkpoints cercanos.
- **8-4: trampa de recompensa en el laberinto (22:15).** El 8-4 terminó en 26 millones con el currículo atorado al 30%. Desde la frontera y desde el inicio real, el agente llegaba a x ≈ 2560 y el juego lo regresaba a x ≈ 1850-2060: es el ciclo del castillo cuando se toma el camino equivocado.

  En la partida de Irving, el camino correcto es subirse a un tubo alto en x ≈ 2437 y entrar. Eso lo teletransporta a x = 3128 en la misma área. El avance por área ignoraba los saltos de más de 5 píxeles (criterio heredado de la librería), así que el tubo correcto pagaba 0. Seguir de largo hasta el punto del ciclo pagaba unos +120.

  Ahora un salto hacia adelante dentro de la misma área paga como avance, con tope de 300 (`premioSaltoMaximo`). Los saltos hacia atrás de los ciclos siguen sin pagar. El recorte de ±15 por cuadro de la librería se aplica solo a sus componentes, no al avance. Las demos de los otros niveles dan la misma recompensa que antes. La de 8-4 sube de 382 a 502 y paga +30 en cada tubo correcto del laberinto.

  Se continuó el 8-4 desde 26 millones (`entrenamiento_8-4_e.log`) y el 8-1 desde 46.3 millones (`_8-1_h.log`), que terminó su corrida con 60-75% desde el inicio real.
- **4-2: la guía de altura pagaba caer al hoyo (25 de octubre, 0:00).** Las dos corridas del 4-2 (principal y umbral 35%) siguieron atoradas al 30%. En la frontera, los 4 episodios fallidos revisados terminaron en el hoyo del elevador (x 974-1002) en 17-21 pasos.

  La prueba de incentivos mostró que, desde el índice 60 de la demo, caminar a la izquierda hasta caer al hoyo valía +7.2 con descuento, más que seguir la demo (+5.4). La causa: al caer a un hoyo, la y de la librería da la vuelta (de ~50 a ~252), y la guía de altura del subterráneo (activa desde x = 950, que incluye parte del hoyo) lo cobraba como si Mario hubiera subido 200 píxeles. El error estaba desde las 6:10 del 24 de octubre, cuando se agregó la guía de altura. Explica por qué el currículo se atoró ahí.

  Se corrigió: la guía ignora pasos con cambios de y mayores a 24 píxeles y los cuadros en que Mario está muriendo. Ahora caer al hoyo vale de -9 a -23 con descuento.

  También se agregó un bono de +30 por moneda dentro de la zona de la enredadera (x 990-1070 del subterráneo, `bonoMonedasPorNivel`). En las 3 partidas de Irving hay que revelar los mismos tres bloques ocultos (x ≈ 1001-1010, 1051-1057 y 1031-1045) para usarlos de escalones hasta el bloque de la enredadera. La librería ya pagaba +7 por cada uno.

  Las dos corridas se relanzaron desde 28 millones: la principal (`entrenamiento_4-2_r.log`) y la variante con umbral de 35% (`experimentos/4-2/umbral35b`). Lección para el reporte: cada guía nueva se valida comparando los caminos alternativos desde varios puntos de la demo, incluidos los que terminan en muerte.
- **8-4: la segunda trampa del laberinto (2:00).** Con el pago de los saltos hacia adelante, algunas partidas del 8-4 desde la frontera ya terminan el nivel. Quedaban dos problemas:
  - a veces el agente seguía cayendo en el ciclo del primer tramo (x ≈ 2566);
  - después del primer tubo hay una segunda decisión. En la partida de Irving se entra a un tubo en x ≈ 3451, que lleva a otra área (2, 3). El camino equivocado sigue a la derecha en la misma área hasta x ≈ 3838, donde el juego regresa a Mario a x ≈ 3130, y pagaba +375 de avance.

  Se agregaron tramos sin premio por área (`zonasSinPremioPorNivel`): en el área (101, 3) del 8-4, avanzar entre x 2445-2650 y 3465-3900 no paga. La partida de Irving nunca pasa por ahí (su máximo en esa área es 2438 y 3451), así que su recompensa no cambia (502). Desde tres puntos del laberinto, seguir la demo vale 14-43 con descuento y seguir de largo ≤ 18. Se continuó desde 30.3 millones (`entrenamiento_8-4_f.log`).
- **8-1 dominado (2:19).** Con los arranques priorizados, el 8-1 pasó de 40% (38 millones) a 95% en 20 partidas, y la confirmación sin sesgo dio 88% en 40 partidas nuevas. Fue el primer nivel detenido con el criterio corregido. Se evalúa con 48 partidas. Su lugar lo tomó la continuación del 1-2 desde `mejor.zip` con arranques priorizados (`entrenamiento_1-2_h.log`).
- **1-2 dominado (3:06).** En solo 0.8 millones de pasos con arranques priorizados, el 1-2 pasó de 75% (48 partidas) a 100% en 20 partidas y 98% en la confirmación de 40 partidas nuevas. Su lugar lo tomó el 4-1 desde `mejor.zip`, también con arranques priorizados (`entrenamiento_4-1_e.log`).
- **8-4: guías para las tres decisiones del laberinto (4:10).** Con los tramos sin premio, el agente ya no cobraba los caminos equivocados, pero tampoco encontraba los correctos: seguía cayendo en el ciclo del primer tramo. Además apareció una tercera decisión. En el área (2, 3), Irving entra en x = 3463, regresa a la izquierda hasta x ≈ 3400 y baja a la sección de agua; nunca pasa de x = 3501. El agente seguía a la derecha hasta x ≈ 3844.

  Se agregaron:
  - guías hacia donde Irving deja cada tramo: el tubo alto en x ≈ 2437 (y = 191), el tubo en x ≈ 3451 (y = 175) y la bajada en x ≈ 3400 del área (2, 3);
  - un tramo sin premio en (2, 3) desde x = 3505.

  Las guías ahora se pueden limitar a un área específica (puntero y tipo), porque el castillo entero es del mismo tipo de área. Desde 7 puntos del laberinto, seguir la demo vale de 15 a 57 con descuento y los caminos sin salida ≤ 18. La demo completa sigue con éxito (recompensa 542). Se continuó desde 32.3 millones (`entrenamiento_8-4_g.log`).
- **Ruta completa con 20 semillas (25 de octubre, 5:50).** Con los modelos de ese momento, `corridaCompleta.py --estocastica`:
  - **6 de 20 semillas pasaron el 4-2 y llegaron al mundo 8**; 4 de ellas llegaron hasta el 8-2;
  - las demás se detuvieron en 1-2 (5), 4-1 (4) y 4-2 (6).

  La prueba encontró dos problemas que el entrenamiento por nivel no mostraba:
  1. **Reaparición.** Al perder una vida, Mario reaparece en el punto de control del nivel (x = 1576 en 1-2 y 4-1) con el reloj lleno. Ese estado nunca se veía al entrenar, porque el episodio termina al morir. En 1-2 el agente caminaba hasta el primer tubo y se quedaba empujándolo hasta que se acababa el tiempo (unos 2000 pasos), y perdía las 3 vidas así.

     Se agregó un arranque de reaparición: cada proceso lleva la demo hasta el 70%, pone el reloj en 001 (RAM 0x7F8-0x7FA) y avanza cuadros hasta que Mario reaparece. Ese estado se usa en el 10% de los episodios. Es una manipulación solo para generar estados de entrenamiento; en la exposición el juego no se toca. En el mundo 8 y en 4-2 se reaparece en el inicio, que ya se practica. Se continuó el 1-2 con esto (`entrenamiento_1-2_i.log`), en el lugar del 8-2; el 4-1 sigue cuando haya lugar.
  2. **`mejor.zip` cambia o desaparece mientras un nivel entrena.** Una continuación mueve los archivos anteriores a `anteriores/` (una semilla terminó con "sin modelo para 8-2"), y el nuevo `mejor.zip` puede ser peor que el anterior. Se creó `modelos/finales/<nivel>.zip` con el modelo elegido por evaluación independiente, y `corridaCompleta.py` lo usa antes que `mejor.zip`. Por ahora: 1-1 (96%), 1-2 (81%), 4-1, 8-1 (77%), 8-2 (81%, 31.7 millones) y 8-3 (75%, 19.7 millones).
- **Modelos finales y corridas paralelas (9:10).**
  - 4-1 y 8-3 quedaron dominados otra vez. Con `compararModelos.py` (48 partidas, sin tocar las tablas de versiones), los modelos de `finales/` empatan o ganan a los nuevos: 4-1 79% contra 73%, y 8-3 81% contra 81%. Se conservan.
  - 1-2 nuevo: 85% y 88% en dos evaluaciones de 48 partidas; reemplazó al anterior en `finales/`.
  - Como el 8-4 es el cuello de botella, se lanzó una segunda corrida del 8-4 desde el mismo checkpoint con otra semilla (`--semilla 100`, `experimentos/8-4/semilla100`). Así hay dos intentos independientes de aprender al Hermano Martillo y a Bowser.
  - A las 10:06 el 8-2 quedó dominado (88% en 60 partidas nuevas). En 48 partidas empata con el de `finales/` (77% contra 75%) y se conserva el de `finales/`. Desde entonces los cuatro lugares son para los dos niveles que faltan: 4-2 principal y 4-2 con semilla 100 (`experimentos/4-2/semilla100`), y 8-4 principal y 8-4 con semilla 100. El 4-2 principal ya gana 25-35% desde el inicio real.
- **4-2 al 10% del currículo y 45-50% desde el inicio real (11:10).** Las dos corridas del 4-2 llegaron al mismo punto.
- **4-2 en `finales/`: 65% (11:50).** La corrida principal terminó en 38 millones de pasos. En 48 partidas independientes, `mejor.zip` (37.5 millones) ganó 65% desde el inicio real y `final.zip` (38.0 millones) 33%: otra vez mucha diferencia entre checkpoints cercanos. `mejor.zip` pasó a `finales/4-2.zip` y la corrida se continuó desde ese modelo (`entrenamiento_4-2_s.log`).
- **Ruta completa con los modelos finales (12:30). Problema abierto en 8-1.** De 20 semillas, 13 llegan al mundo 8: 6 se detienen en 8-1, 5 en 8-2 y 2 llegan al 8-4.

  En 8-1 el agente muere a los ~46 pasos de entrar y otra vez a ~30 pasos de cada reaparición, aunque en el 8-1 aislado gana 75-77%. Prueba: con el estado guardado al entrar al 8-1 en el juego completo (semilla 7), el modelo final ganó 0 de 20. Casi siempre pierde la vida en el paso 46, en x = 549, y = 147, con Mario controlable (estado 8), y a veces en el paso 93, en x = 1114.

  El marcador no es la causa: en el 8-1 aislado, con puntaje 041050 y 17 monedas, gana igual (15 de 20) que con ceros.
- **La causa: la política memorizó la fase de los enemigos (20:10).** El emulador es determinista y cada nivel aislado arranca siempre en el mismo cuadro, con los enemigos en la misma fase de su movimiento. En el juego completo, el contador de cuadros al llegar a cada nivel es otro.

  Prueba en el 8-1 aislado, esperando k pasos sin acción antes de dar el control (12 partidas por fila):

  | Pasos de espera | Éxito |
  |---|---|
  | 0 | 9 de 12 |
  | 3 | 5 de 12 |
  | 7 | 5 de 12 |
  | 13 | 2 de 12 |
  | 21 | 0 de 12 |

  Las evaluaciones anteriores, siempre desde el mismo arranque, sobrestimaban el éxito que tendría cada nivel en el juego completo.

  Remedio estándar de DQN en Atari (Mnih et al., 2015): al arrancar desde el inicio real o desde la reaparición, se esperan de 0 a 30 pasos sin acción (`esperaInicialMaxima`). Las evaluaciones (`evaluarVersiones.py`, `compararModelos.py`, la medición desde el inicio real y la confirmación en `entrenar.py`) también esperan al azar, para medir lo que pasará en el juego completo.

  Se detuvieron los 4 entrenamientos y se reentrenan desde `modelos/finales` con la espera: 8-1 (`_8-1_i.log`), 1-2 (`_1-2_j.log`), 4-2 (`_4-2_t.log`) y 4-1 (`_4-1_h.log`). Después siguen 8-2, 8-3 y 8-4.

  Primer resultado (21:30): el 4-1 reentrenado se dominó con 87% en 60 partidas nuevas con espera. En 48 partidas con espera, el modelo anterior de `finales/` da 67% (sin espera daba 79%) y el reentrenado 75%. El reentrenado pasó a `finales/4-1.zip` y su lugar lo tomó el 8-2 (`_8-2_i.log`).

  1-2 (22:30): con espera, el modelo anterior de `finales/` gana solo **31%** (sin espera medía 86%). El reentrenado con espera (29.6 millones) gana **88%**. Es el caso más claro de la memorización de la fase. Pasó a `finales/1-2.zip`.

  8-4 (22:30): la ventana para entrar al tubo del primer tramo del laberinto es de unos 8 píxeles. Apretar abajo sobre el tubo (x 2420-2460, y = 191) solo funciona con x ≈ 2438; con 2432 o 2447 ya no. Se agregó castigo por paso sobre el tubo fuera de esa ventana; las zonas de castigo ahora aceptan área e `yMin`. La guía de ese tramo subió a peso 3 hacia x = 2438. La demo sigue terminando con éxito (568). Desde tres puntos de ese tramo, seguirla vale 52-61 con descuento, contra -9 a 4 de seguir de largo o quedarse quieto. El 8-4 se continuó desde 50 millones con esto y con la espera (`entrenamiento_8-4_i.log`), en el lugar del 1-2.

  26 de octubre, 2:10:
  - **8-1:** con espera, el modelo anterior da 31% y el reentrenado 65-69%. Pasó a `finales/`.
  - **8-2:** con espera, el anterior da 40%, el `mejor.zip` nuevo 62% y el `final.zip` 81%. Pasó `final.zip` a `finales/`.
  - **8-4:** medición fina de la ventana del tubo: abajo entra con x 2436-2444. La política determinista ya llega a 2443-2444, dentro de la ventana, pero todavía no aprieta abajo.
  - **Entrenando:** 4-2, 8-3 (reentrenamiento con espera, `_8-3_f.log`), 8-4 principal y una segunda corrida del 8-4 con semilla 100 desde 49.8 millones (`experimentos/8-4/semilla100c`).
- **8-4: el tubo del agua (3:30).** Al 40% del currículo, la frontera fallaba en el área (2, 3), con x ≈ 3380-3430. Irving baja al agua así: salta hacia la izquierda a un tubo alto (y = 175), se desliza hasta x ≈ 3400 y aprieta abajo. Medida cuadro por cuadro, la ventana de entrada es x 3396-3404, 9 píxeles de un tubo de ~40.

  Se aplicó lo mismo que en el primer tubo del laberinto: castigo por paso sobre el tubo fuera de la ventana y guía con peso 3 hacia x = 3400. La zona del primer tubo se ajustó a su ventana exacta (2436-2444). La demo termina con éxito (579), y desde ese tramo vale 14-27 con descuento, contra -2 a -4 de quedarse quieto o irse a la izquierda.

  Las dos corridas del 8-4 se continuaron: principal desde 55.8 millones (`entrenamiento_8-4_j.log`) y semilla 100 desde 50.8 millones (`experimentos/8-4/semilla100d`).

  Lección para el reporte: en este juego, entrar a un tubo exige estar casi centrado (9 de ~40 píxeles), algo que una persona hace sin pensar y que el agente solo aprendió cuando la recompensa marcó esa ventana. El 8-4 sigue atorado al 40% del currículo: la política determinista llega a x ≈ 2465, justo pasando la entrada del tubo correcto (x ≈ 2438), y ahí termina como fracaso. Las dos corridas del 8-4 llevaban 7 horas entre el 30% y el 40% del currículo, y la política determinista seguía cayendo en el ciclo del primer tramo (x ≈ 2500-2570).

  En la partida de Irving, la entrada al tubo correcto es otra ventana estrecha. Espera en una plataforma (y = 143), salta, cae sobre un tubo alto (y = 191), se desliza hasta x = 2438 y aprieta abajo. El agente se pasaba y el error se pagaba muchos pasos después, al terminar el episodio por estancamiento. Además, los arranques priorizados caían donde termina el ciclo y no antes del tubo.

  Como con el hueco del 4-2, pasarse del punto de decisión ahora termina el episodio como fracaso: en (101, 3), x 2460-2650 y 3470-3900; en (2, 3), x 3510-3900. Irving nunca llega ahí. Seguir de largo termina en 10-19 pasos, y la demo sigue siendo lo que más paga y termina con éxito. Las dos corridas se continuaron: principal desde 40 millones (`entrenamiento_8-4_h.log`) y semilla 100 desde 39.8 millones (`experimentos/8-4/semilla100b`).
- **4-2 y 8-3 en `finales/` (26 de octubre, 9:30 y 11:40).** Los dos terminaron sus corridas con espera al azar. Se eligió el modelo por evaluación independiente con 144 partidas (48 + 96 de confirmación):
  - 4-2: el checkpoint de 47.0 millones ganó 78%, contra 68% del final anterior (45.3 millones);
  - 8-3: `final.zip` (32.2 millones) ganó 57%, contra 42% del anterior (24.2 millones). El 8-3 se quedó en ~55% durante sus últimos 8 millones de pasos; se está diagnosticando igual que el 8-4.

  Con 48 partidas los checkpoints cercanos daban de 35% a 67%; por eso la confirmación con 96 partidas más. Los modelos anteriores quedan en `modelos/finales/anteriores/`.
- **8-4: el currículo no podía avanzar (26 de octubre, 12:00).** Las dos corridas llevaban unos 20 millones de pasos cada una con el arranque al 40% de la demo, sin retroceder nunca, y 0 de 3300 partidas ganadas desde el inicio real. Se diagnosticó con agentes en paralelo, uno por tramo del nivel y otro para la dinámica del entrenamiento. Cada conclusión la repitió en el emulador un verificador independiente que intentaba refutarla. Hallazgos:
  1. **La regla del currículo.** Un episodio de la frontera contaba como éxito solo si ganaba el nivel completo. Al 40%, el tramo nuevo (el segundo laberinto) se pasaba 40 de 40 veces, pero el resto del nivel dejaba el éxito en ~20%, y el umbral era 50%. La probabilidad de pasar el umbral por decisión era de ~1e-9. El 45-50% del registro era el éxito de entrenamiento con todos los arranques mezclados, no el de la frontera, y eso escondió el problema.
  2. **El tubo al agua de (2, 3).** De 100 partidas desde la frontera, las 100 llegan a (2, 3) y solo 38 entran al agua. Hay una planta piraña en el tubo: hay que acercarse a menos de ~30 px y esperar a que baje. Esperar lejos deja que los peces voladores maten a Mario. La guía de esa área pagaba hasta +237 por acercarse y nunca se devolvía, así que saltar sobre la planta y morir era la falla menos mala.
  3. **Bowser se practicaba con la suerte de la partida de Irving.** Al cargar una foto de la demo también se carga el generador pseudoaleatorio del juego (RAM 0x7A7-0x7AD), que decide cuándo Bowser lanza martillos y fuego. Con el de Irving, el agente ganaba 91% frente a Bowser; con otros, 77%. Despegaba siempre en la cima del salto de Bowser, justo cuando lanza martillos. Es la misma memorización de la fase de los enemigos del 25 de octubre, ahora dentro del nivel.
  4. **El tubo alto del primer laberinto nunca se practicaba.** Solo lo veía el 15% de episodios que arrancan en el inicio real, donde el agente llega corriendo y lo matan los paratroopas rojos bajo el tubo (0 de 127). La auditoría mostró que la recompensa ya favorece el camino de Irving (subirse al bloque, esperar, saltar al tubo y apretar abajo). Con 16 mil pasos de práctica desde las fotos 56-61, pasó de 6 de 175 a 94 de 539. El problema era de práctica, no de recompensa.
  5. **Un error de recompensa.** Las áreas (101, 3) y (229, 3) se visitan dos veces, y al volver a ellas se pagaban +300 de golpe, pero solo si el episodio había pasado antes por ahí. El premio dependía de la historia del episodio.
  6. **Los arranques difíciles tenían un punto ciego.** En (2, 3) se muere a la izquierda de donde se llega, así que esas muertes no pesaban sobre ninguna foto.

  Los hiperparámetros de PPO estaban sanos: entropía 1.0-1.1, KL junto a `target_kl` y varianza explicada 0.76-0.85.

  Cambios (`entorno.py` y `entrenar.py`, solo para 8-4; los demás niveles dan recompensas y arranques idénticos, comprobado paso a paso):
  - un episodio de la frontera cuenta como éxito al llegar a la foto donde empieza el tramo ya dominado (misma área, x a 48 px o menos). El tramo final sigue exigiendo ganar. Las fotos que ya arrancan dentro de esa ventana no cuentan;
  - al arrancar en una foto se sortean el generador del juego y el contador de cuadros (0x09). No se usan esperas sin acción: en 151 de 175 fotos Mario va en el aire o corriendo, y soltar los controles lo mata;
  - al fracasar en (2, 3) se cobra lo que la guía habría pagado desde donde se cae a esa área hasta donde murió. El cobro depende solo del estado final, no de dónde arrancó el episodio;
  - las muertes que la regla de arranques difíciles deja sin foto pesan sobre la foto más cercana de su área y las 20 anteriores;
  - zonas sin premio en las dos llegadas repetidas;
  - `--fraccionInicial` para retomar el currículo donde iba, y el éxito de la frontera en el registro y en TensorBoard.

  Se descartaron, con pruebas: umbral 0.7 (atoraría el currículo en las etapas que todavía exigen ganar), más peso de altura o devolución en la guía del tubo alto (aprendió 2 a 7 veces más lento en mini-entrenamientos), y castigos frente al Hammer Bro (la recompensa ya separaba 30-40 puntos el camino seguro).

  El verificador del tubo alto encontró otro detalle. Lo que el agente aprende desde las fotos de ese tramo es en parte memoria de la fase de los paratroopas: desde la foto 60 pasaba 8 de 8 sin espera y 2 de 11 con una espera previa de 0 a 20 pasos. Sortear el generador no los mueve, porque siguen su propio ciclo. Por eso, en las 24 fotos donde Mario está parado en el suelo (RAM 0x1D = 0 y velocidad baja), se espera de 0 a 20 pasos sin acción antes de jugar. Si muere esperando, arranca sin espera. Además, el bloque donde se sube Irving es oculto, así que encontrarlo es un problema de exploración. En el piso, la guía del tubo paga más que sobre el bloque. Si en 3-5 millones de pasos no pasa el tubo llegando desde atrás con fase al azar, el siguiente paso es un bono por estar sobre el bloque ya revelado.

  Tres corridas de 8-4 continúan desde 65.5 y 60.5 millones con el arranque al 30%, cuya frontera es el tubo alto: principal (`entrenamiento_8-4_l.log`), semilla 100 (`experimentos/8-4/semilla100f`) y semilla 200 (`experimentos/8-4/semilla200b`). Las corridas k, semilla100e y semilla200 se detuvieron a los 20 minutos para agregar las esperas.
- **8-4: la guía del tubo alto empujaba a la zona de muerte (26 de octubre, 15:30).** En dos horas y media, las tres corridas pasaron la etapa del tubo alto (50-52% de la frontera, sobre todo desde las fotos que ya están sobre el bloque) y el currículo llegó al 0%. Pero desde el inicio real, 0 de 90 partidas pasaron el tubo: 81 llegaban a la zona, morían bajo el tubo en x ≈ 2440, y solo 4 se subieron al bloque.

  La auditoría de incentivos explicó por qué. La guía (peso 3 en x, 1 en y, hacia el tubo) hacía valer más el piso bajo el tubo, donde pasan los paratroopas, que el bloque donde se sube Irving. Desde la foto 52:
  - correr y morir bajo el tubo rendía 73% de lo que rinde la ruta de Irving (33.9 contra 46.7);
  - quedarse en el bloque rendía 27.1, menos que morir;
  - brincar en el mismo lugar junto al tubo llegaba a rendir más que el bloque, porque con el descuento se cobra la subida antes de pagar la bajada.

  Cambio: en esa guía, peso 1 en x y 2.5 en y, y la altura cuenta solo con Mario parado en algo (RAM 0x1D = 0). Con eso, desde la foto 52 la ruta de Irving rinde 36.4, el bloque 16.7, correr y morir 9.7 y brincar -2.5; el mismo orden se mantiene en las fotos 55-66. Los otros niveles dan la misma recompensa paso a paso. Las tres corridas continúan desde sus últimos checkpoints: principal al 30% (`entrenamiento_8-4_m.log`), semilla 100 al 0%, es decir, practicando el tubo llegando desde el inicio (`experimentos/8-4/semilla100g`), y semilla 200 al 30% (`experimentos/8-4/semilla200c`).

  Lección: una guía hacia un punto también dice qué lugares son "casi tan buenos" como la meta, y aquí uno de esos lugares era donde se muere. Medir desde el inicio real reveló lo que el éxito de la frontera (desde fotos de la demo) no mostraba.
- **Ruta completa: la fase de los cuadros (26 de octubre, 16:30-18:30).** Con temperatura 0.5 en todos los niveles, de 20 semillas solo 1 llegó a 8-4, y 4-1 (92% aislado) perdió 13 vidas. Las muertes caían siempre en el mismo punto y al mismo número de pasos tras entrar al nivel. Aislado, agregar 1 o 3 cuadros sueltos al inicio hunde el éxito (8-1 de 19/24 a 2/24 y 0/24) y agregar 2 no lo cambia: la política aprendió con una sola paridad de cuadros respecto a sus bloques de 4. En el juego completo, cada nivel y cada reaparición llegan con una paridad al azar. Detalle en `hallazgos.md` 2.9.

  Corrección en `corridaCompleta.py`, sin tocar el juego. Al empezar cada nivel y al reaparecer, el controlador juega pasos sin acción hasta que arranca un contador de la música (RAM 0x7B4), mide la paridad de ese contador en 3 pasos y, si es par, espera un cuadro más. El primer intento usó otro contador (0x77F, que acierta ~88%): 10 de 20 semillas llegaron a 8-4, con 1-1, 1-2 y 4-1 en 20 de 20 al primer intento, pero 8-1 seguía en 4 de 20. Con el contador de la música, 8-1 aislado queda en 16-17 de 24 con cualquier desfase inicial. El JSON de cada corrida guarda en qué pasos se esperó un cuadro (`alineaciones`).

  En la ruta completa la paridad correcta del contador no fue la misma en todos los niveles. Con impar en todos (la del nivel aislado), 8-1 murió 16 de 17 veces en el mismo punto; con par en todos, 1-1 perdió 20 de 20. Al llegar por el warp, la música arranca con un desfase distinto al del nivel aislado. Se calibró así: se guardó el estado del emulador al entrar a cada nivel en 10 corridas y desde cada estado se probaron las dos paridades. 8-1 necesita par (11/12 contra 0/12), 1-1 impar, 8-2 sale algo mejor con par (10/12 contra 8/12) y 1-2, 4-1, 4-2 y 8-3 dan igual. Queda `paridadMusicaPorNivel = {'8-1': 0, '8-2': 0}`. Con par solo en 8-1, 6 de 12 semillas llegaron a 8-4; antes llegaba 1 de 20.

  La reaparición sigue siendo un punto débil aparte de la fase: desde la reaparición en 4-1 se ganó 0 de 8 con las dos paridades. Para la exposición se buscará una semilla sin muertes.
- **8-3 con gamma 0.98: no mejoró (26 de octubre, 18:45).** A ~3.8 millones de pasos se aplicó el criterio de corte, con 96 partidas y temperatura 0.5: `finales/8-3` (gamma 0.9) ganó 71%, y los checkpoints de 35.5 y 36.0 millones con gamma 0.98, 57% y 65%. Se detuvo la corrida y `finales/8-3` no cambia. El incentivo medido era real, pero en este plazo PPO no encontró una forma más segura de cruzar a los hermanos martillo. Queda documentado como experimento negativo.
- **8-4: el tubo alto sigue sin pasarse; zona de fracaso en el piso e imitación (19:00).** Tras ~2.5 millones de pasos con la guía nueva, las tres corridas seguían en 0 de 90 partidas que pasan el tubo desde el inicio. Casi todas mueren en el piso bajo el tubo (x 2430-2450) y solo 1-3 de cada 30 se suben al bloque. Se trazó la ruta de Irving: cae al piso hasta x 2412, retrocede, golpea el bloque oculto, se sube, espera ~16 pasos y salta al tubo. Nunca pisa el piso bajo el tubo.
  - Se agregó una zona de fracaso en ese piso ((101, 3), x 2425-2460, y < 100), como la del hueco del 4-2. La auditoría no cambia el orden: la ruta de Irving rinde 36-56 y correr y morir termina antes, con 1-10.
  - Como la dificultad es descubrir el bloque oculto, el cuarto lugar (libre tras 8-3) prueba imitación de la partida de Irving (`--imitacion 4`, `experimentos/8-4/imitacion`). En 4-2 la imitación empeoró porque copiaba pausas humanas; aquí la pausa sobre el bloque es justo lo que hay que aprender.
  - Corridas: `entrenamiento_8-4_o.log`, `semilla100h`, `semilla200d` e `imitacion`.
- **8-4: la imitación resolvió el tubo alto (27 de octubre, 3:20).** Tras 10 millones de pasos (71 a 81 millones), la variante con imitación pasó el tubo alto en menos de una hora: a los 72.5 millones la política determinista ya llegaba a x ≈ 3500, el tubo al agua. A los 79.3 millones ganó el nivel completo una vez, y desde el inicio real gana 0-5% en las mediciones de 20 partidas. Las tres corridas sin imitación siguieron 8 horas en x ≈ 2430, con 0% desde el inicio.

  Es el contraste con el 4-2, donde la imitación empeoró las cosas al copiar pausas humanas. Aquí el obstáculo era de exploración: había que golpear un bloque invisible y subirse a él, algo que PPO no encontraba por azar y que la demostración enseña directamente. Lección para el reporte: la imitación sirve cuando falta una idea que la exploración no descubre, no cuando falta precisión.

  Las cuatro corridas continúan desde el modelo final de la imitación, todas con imitación: principal (`entrenamiento_8-4_p.log`), semilla 300 (`imitacion2`), semilla 400 (`imitacionS400`) y una con el doble de imitación (`--imitacion 8`, `imitacionL8`).

  También se corrigió el registro de `corridaCompleta.py`: ahora imprime la x donde murió Mario, no la de la reaparición, y la fase al entrar a cada nivel. La corrida principal del 8-4 se cayó por falta de memoria a las 17:30, cuando corrían 4 entrenamientos y 3 pruebas a la vez; se relanzó desde 69.8 millones (`entrenamiento_8-4_n.log`, currículo al 0%). Desde entonces, una sola prueba a la vez junto a los entrenamientos.

  Lección para el reporte: una métrica agregada (éxito de entrenamiento) escondió por horas que el criterio del currículo era inalcanzable. Medir por separado lo que decide cada mecanismo (aquí, el éxito de la frontera) es tan importante como la recompensa.
- **8-4: arranques desde las llegadas del propio agente (27 de octubre, 6:20).** En ~2.5-3 millones de pasos con imitación (de 81.0 a 83.5-84.0 millones), las cuatro corridas no mejoraron (~10% de éxito de entrenamiento, 0-15% desde el inicio real). Se midió el tubo al agua de (2, 3) con el checkpoint de 83.5 millones:
  - arrancando en las fotos de la demo dentro de (2, 3), entra al agua 58 de 60 veces;
  - llegando desde el inicio real, 36 de 40 partidas llegan a (2, 3) y solo 14 entran. 21 mueren por los peces voladores tras 47-257 pasos ahí, una por la planta.

  Las trazas muestran dos fallas. En una, Mario empuja el tubo hacia la izquierda (x = 3422) cientos de pasos sin saltar. En la otra, salta, se pasa de la ventana (x 3396-3404) a x ≈ 3378-3386 y se queda apretando izquierda+salto. Irving llega, se detiene en x = 3424, espera ~30 pasos y salta. La imitación ajustó la política a los estados exactos de su partida, y al llegar un poco distinto no corrige.

  Cambio (`entorno.py`, solo 8-4): al entrar el propio episodio a (2, 3), a los 3 pasos se guarda el estado del emulador (hasta 50 por proceso). El 15% de los episodios arranca en una de esas llegadas, con el generador del juego sorteado como en las fotos. Es la idea de Go-Explore (Ecoffet et al., 2021): regresar a estados que el propio agente ya visitó. Desde esas llegadas el modelo entra al agua 9 de 20, igual que desde el inicio real, así que practican la falla real. Las muertes de esos episodios no cuentan para los arranques difíciles: los empujarían a las fotos de Irving en (2, 3), que ya se pasan.

  La revisión independiente encontró un error antes de lanzarlo: el área donde arranca el episodio también guardaba llegadas, y el depósito se llenaba con copias de sí mismo. Se corrigió y se comprobó. Los demás niveles dan arranques, observaciones y recompensas idénticas (8-3, 1-2 y 4-2, comparados paso a paso con el código anterior).

  Dos de las cuatro corridas se reemplazaron: `llegadas` (semilla 300, con imitación, desde 84.0 millones) y `llegadasSinImitacion` (semilla 400, desde 83.8 millones), para ver si la imitación ancla la política a los estados de Irving. La principal y la de doble imitación siguen como control.

  En paralelo se guardó cómo entra cada semilla de la ruta completa a 8-4: acciones, cuadros de alineación y estado del generador de torch. Así cualquier modelo de 8-4 se prueba desde esas entradas sin jugar 1-1 a 8-3, para buscar una semilla ganadora. En 8-4 Mario reaparece al inicio del nivel, así que cada vida es otro intento completo.
- **8-4 dentro de la ruta: el marcador y el estado de llegada (27 de octubre, 9:00).** De 60 semillas de la ruta, 25 llegan a 8-4 (10 sin perder vidas). Desde 13 de esas entradas (semillas 3-28, con paridad 1), el checkpoint de 84 millones ganó 0 de 13, y la mitad de las muertes fueron en el primer hoyo de lava (x ≈ 142), que aislado casi nunca mata. Pruebas, una variable a la vez (primer tramo, hasta x = 400):
  - aislado pasa 96% (81 de 84, suma de cuatro pruebas: 36 de 36 y tres de 15 de 16); desde las entradas de la ruta, 66% (198 de 300). Depende de la semilla: algunas 12 de 12, otras 2 o 3 de 12;
  - **no es la fase de los cuadros:** con 0 a 3 cuadros extra, la ruta queda en 61-73% en las cuatro fases y el aislado en 100%. En el castillo el contador de la música (0x7B4) no arranca, así que en 8-4 la alineación de `corridaCompleta.py` solo espera 28 pasos sin acción (25 de espera y 3 de medición) y, según la paridad configurada, adelanta o no un cuadro. No corrige la fase, pero cambia la corrida de cada semilla;
  - **no es el generador del juego:** sortearlo no cambia ni una partida;
  - **el marcador podría influir:** en el nivel aislado, pegar en la observación los puntos y monedas de la ruta (~90 mil y ~32) bajó el primer tramo de 15 de 16 a 9 y 7 de 16 (dos pruebas sin registro guardado), y taparlo en negro, de 15 a 7 de 16. Al revés, poner el marcador aislado en la ruta no lo recupera (ver 11:50);
  - en 7 de 25 entradas Mario llega a 8-4 brincando, porque el último botón de 8-3 sigue apretado en los cuadros que quedan del paso. En 4 cae un escalón más abajo (x 46, y 159), una posición que nunca vio al entrenar.

  La red de 8-4 aprendió con el nivel aislado, que siempre empieza con el mismo marcador y el mismo estado; con la imitación de una sola partida, quedó muy pegada a esas condiciones. Cambio (`entorno.py`, solo 8-4):
  - **entradas de la ruta:** `demostraciones/8-4/entradasRuta.json` guarda las acciones de las 25 entradas. Cada proceso de entrenamiento repite 4 al azar en un juego completo y guarda el estado al entrar a 8-4 y la reaparición tras perder una vida ahí. El 25% de los episodios (21% efectivo) arranca en uno de esos estados, con el generador sorteado y una espera de 0-30 pasos, como la alineación de la ruta. Es entrenar en las condiciones de la exposición;
  - **llegadas también en el agua:** de 12 partidas que pasaban el tubo, 9 morían en (2, 0) o (101, 0). Ahora se guarda una lista de llegadas por área: (2, 3), (2, 0) y (101, 0), con hasta 30 estados cada una;
  - las muertes desde llegadas o entradas de la ruta no cuentan para los arranques difíciles.

  La revisión independiente encontró un error grave antes de lanzarlo, y la prueba lo reprodujo: el juego completo se cerraba al terminar de generar las entradas, y cargar su estado en el emulador del nivel tronaba con *access violation* al primer paso. Los estados de nes-py apuntan a memoria del emulador que los creó. Ahora el juego completo se mantiene vivo, y en 500 cuadros los 8 estados dan RAM y pantalla idénticas en los dos emuladores. Los demás niveles siguen idénticos (8-3 y 1-2, 100 reinicios comparados paso a paso). `presentacion.py` y `capturas.py` crean el entorno con `entradasRuta=False`.

  Corridas desde las 8:45: `ruta` (semilla 300, con imitación), `rutaSinImitacion` (semilla 400) y `rutaS500` (semilla 500, con imitación), cada una desde el último checkpoint de las corridas que reemplazan. La principal (`entrenamiento_8-4_p.log`) sigue sin cambios como control. Irving pidió detener todo a las 21:00 si no queda listo.

  Lección para el reporte: un nivel que se gana aislado puede fallar dentro del juego completo por diferencias en el estado con que se llega, que no tienen que ver con jugar. El marcador fue la candidata visible, pero no se aisló la causa (ver 11:50). Hay que medir en las mismas condiciones en que se va a presentar.
- **8-4 en la ruta: medición del nivel completo y más arranques desde la ruta (27 de octubre, 11:50).** Nueva prueba, `evalRuta84`: 50 intentos de una vida desde las 25 entradas, con la alineación de `corridaCompleta.py`. Con el checkpoint principal de 87 millones, 27 pasan el primer hoyo, 9 llegan al tubo de (2, 3), 3 al agua y 1 gana. Aislado, con el checkpoint de 83.5 millones, 36 de 40 llegaban al tubo (6:20). No es el mismo checkpoint, pero indica que en la ruta el nivel entero se juega peor, no solo el primer hoyo.

  Se descartaron, con pruebas:
  - **normalizar el marcador en la observación** (pegar el del nivel aislado en puntos y monedas, en todo menos el tiempo o en todo): 19-24 de 50 pasan el primer hoyo, no más que sin tocarlo (28);
  - **la RAM distinta:** se compararon las direcciones que cambian entre el inicio aislado y las entradas (contadores de 21 cuadros, temporizadores, banderas, desfases de sprites). Copiadas todas al nivel aislado, sigue pasando 24 de 24 el primer hoyo y 22 de 24 llegan al tubo. Copiadas por grupos dan estados incoherentes, que no sirven de prueba.

  No quedó aislada una sola causa: las pruebas del marcador se contradicen con muestras de 8 a 50, y lo único visible que cambia es el marcador. Lo seguro es entrenar con los estados reales de la ruta. Tras ~1 millón de pasos con 25% de esos arranques, la ruta no había mejorado: 20 de 50 pasan el primer hoyo (el control, 27) y 9-13 llegan al tubo (el control, 9). Por eso se subió a 50%, con 6 entradas por proceso. Corridas desde las 11:55: `ruta2` (desde `ruta`, 88.8 millones), `rutaS500b` (desde `rutaS500`, 88.5 millones) y `rutaP` (desde la principal, 88.8 millones, semilla 600). Se detuvo `rutaSinImitacion`: sin imitación, desde la ruta solo 7 de 50 pasaban el primer hoyo. La principal sigue como control.

  En paralelo se juntan entradas de las semillas 61 a 200, para entrenar con más variedad y para buscar la semilla de la exposición.
- **Ruta completa: Peach rescatada con la semilla 22 (27 de octubre, 13:58).** En la búsqueda de la mañana, desde 19 entradas a 8-4 con el checkpoint de 84.0 millones y paridad 0, la semilla 22 ganó. `probar84.py` repite las acciones hasta la entrada y continúa con el estado del generador de torch guardado. Se confirmó con el programa real, `corridaCompleta.py --estocastica --semilla 22 --dispositivo cpu`: **rescata a Peach en 3418 decisiones**. Pierde una vida en 8-3 (x = 263) y otra en el primer hoyo de lava de 8-4 (x = 144), y gana con la tercera vida. Una segunda corrida con video dio exactamente las mismas 3418 acciones y alineaciones. El video de respaldo es `videos/corrida_completa_semilla22.mp4` (5 min 36 s, termina en "THANK YOU MARIO! YOUR QUEST IS OVER").

  Decisiones para fijarla:
  - `modelos/finales/8-4.zip` = `modelos/8-4/pasos_84000000.zip` (SHA256 37D1C68D…), el mismo archivo con el que se encontró;
  - `paridadMusicaPorNivel['8-4'] = 0` en `corridaCompleta.py`. En el castillo el contador de la música no arranca y esa "paridad" solo decide si se adelanta un cuadro tras 28 pasos sin acción (25 de espera y 3 de medición); la de 8-4 se eligió con la semilla. Temperatura de 8-4 en 1;
  - `presentacion.py` muestreaba con numpy y en GPU, así que la semilla no repetía la corrida. Ahora `--semilla N` usa el mismo sorteo de torch en CPU que `corridaCompleta.py` y fija la semilla al empezar cada corrida.

  **Los arranques desde la ruta sí ayudan (14:57).** Evaluación con 40 entradas que esas corridas nunca vieron (semillas 61 en adelante), un intento de una vida cada una:

  | Modelo | Pasa el 1er hoyo | Llega al tubo | Agua | Bowser | Gana |
  |---|---|---|---|---|---|
  | Principal, control (90.0 M) | 9 | 5 | 1 | 0 | 0 |
  | `ruta2` (89.8 M) | 17 | 12 | 4 | 3 | 1 |
  | `rutaS500b` (89.8 M) | 22 | 11 | 5 | 1 | 0 |
  | `rutaP` (89.8 M) | 14 | 11 | 6 | 4 | 0 |

  Con 1.0-1.3 millones de pasos con 50% de arranques desde la ruta (~42% efectivo), llegan al tubo más del doble de veces que el control (11-12 contra 5 de 40). El control pasó el primer hoyo 9 de 40 veces en estas entradas, contra 27 de 50 en las 25 de la mañana, pero son entradas distintas y las nuevas parecen más difíciles: el modelo de 84.0 millones pasa el primer tramo 66% en las de las semillas 1-60 y 26% en las de 151-200. No se puede decir que el control haya empeorado; desde el inicio aislado no cambió. Para generalizar mejor, el archivo de entradas pasó de 25 a 72 (semillas 1-150); las 151-200 (31 entradas) quedan solo para evaluar. A las 15:05 se relanzaron `ruta3`, `rutaS500c` y `rutaP2` desde sus checkpoints de 90.5 millones, y `rutaS700` (semilla 700, desde `ruta2`) en el lugar del control, que terminó sus 10 millones de pasos.

  **17:30, con 72 entradas de entrenamiento.** Evaluación con las 31 entradas de las semillas 151-200, que no se usan al entrenar (2 intentos de una vida cada una, 62 en total):

  | Modelo | Pasa el 1er hoyo | Llega al tubo | Agua | Bowser | Gana |
  |---|---|---|---|---|---|
  | `finales/8-4.zip` (84.0 M, el de la semilla 22) | 16 | 12 | 4 | 1 | 0 |
  | `rutaS500c` (91.8 M) | 33 | 25 | 12 | 8 | 3 |
  | `ruta3` (91.8 M) | 25 | 23 | 11 | 5 | 2 |
  | `rutaS700` (91.8 M) | 29 | 15 | 5 | 3 | 2 |
  | `rutaP2` (91.8 M) | 23 | 19 | 9 | 3 | 1 |

  Con el modelo de 84.0 millones (el final en ese momento), la búsqueda de la tarde dio 0 ganadoras en 77 entradas más: la semilla 22 fue 1 de 96. Los modelos entrenados desde la ruta pasan el primer hoyo 1.4-2.1 veces más que ese modelo (23-33 contra 16), llegan al tubo 1.3-2.1 veces más (15-25 contra 12) y ganan 1.6-5% de los intentos de una vida en entradas que nunca vieron. La diferencia mezcla los arranques desde la ruta con 7.8 millones de pasos más; para atribuirla solo a esos arranques faltaría evaluar el control de 91.0 millones.

- **Ruta completa sin perder vidas: semilla 85 (27 de octubre, 18:15).** Con `rutaS500c` de 91.8 millones (el mejor en la evaluación con semillas no vistas), la búsqueda con las 103 entradas a 8-4 encontró varias ganadoras:
  - **85: llega a 8-4 con las 3 vidas y lo gana al primer intento, una corrida sin muertes;**
  - 12, 93 y 167: una muerte en 8-4;
  - 24: llega con 2 vidas y muere una vez en 8-4;
  - 178: pierde una vida antes de 8-4 y gana 8-4 al primer intento.

  Se cambió `finales/8-4.zip` a ese modelo (SHA256 B286CA45…) y el anterior quedó en `finales/anteriores/8-4_semilla22_84000000.zip`. `corridaCompleta.py --estocastica --semilla 85 --dispositivo cpu` rescata a Peach en 3353 decisiones sin perder vidas, y la corrida con video dio las mismas acciones. La ventana de la exposición (`presentacion.py --corrida --estocastica --semilla 85`) imprimió el mismo resultado con las mismas entradas a cada nivel. Video: `videos/corrida_completa_semilla85.mp4`. La semilla 22 queda como alternativa con el modelo anterior; su video sigue en `videos/corrida_completa_semilla22.mp4`.

  Para el reporte hay que decirlo así: la red decide cada acción y el sorteo de la política estocástica se fija con una semilla. Se buscó una semilla con la que se gana el juego completo:
  - de 200 semillas, 103 llegan a 8-4;
  - con el modelo de 84.0 millones ganó 1 de 96 entradas a 8-4 (la 22);
  - con el de 91.8 millones, 6 de 103 (12, 24, 85, 93, 167 y 178);
  - solo la 85 gana sin perder ninguna vida;
  - la entrada de la semilla 85, como las de la 12, la 24 y la 93, está entre las 72 con que se entrenó ese modelo (con el generador sorteado y esperas al azar). De las 31 entradas que no vio (semillas 151-200), ganaron 2: la 167 y la 178.

  No es una corrida típica; la tasa de éxito de cada nivel se reporta aparte.

  La auditoría independiente de las 18:30 confirmó que la corrida es reproducible: las dos corridas son idénticas byte a byte, los hashes coinciden y `presentacion.py` sortea igual. También encontró riesgos de operación, que se corrigieron:
  - la casilla "Elegir siempre la acción más probable" rompía la corrida si se marcaba; con `--semilla` queda bloqueada, y `--semilla` ya implica la política estocástica;
  - con `--episodios 1` o `--video`, Reiniciar cerraba el programa; `PIA/exposicion.bat` lanza el comando exacto sin esas opciones;
  - si faltaba un modelo en `finales/`, se usaba `mejor.zip` sin avisar; ahora se verifican las huellas al cargar y se comparan las acciones con `corridas/20261027_181528.json` al terminar;
  - versiones exactas en `PIA/requirements-exposicion.txt` (no actualizar nada antes del 12 de noviembre);
  - respaldo del modelo en `finales/anteriores/8-4_semilla85_91800000.zip`.

  En la ventana, dos corridas seguidas (la segunda tras el reinicio interno) dieron "Igual a la corrida de referencia (3353 decisiones)".
- **8-4: evaluación final del día y descanso de la PC (27 de octubre, 20:00).** Con las mismas 31 entradas no vistas (62 intentos de una vida):

  | Modelo | Pasa el 1er hoyo | Llega al tubo | Agua | Bowser | Gana |
  |---|---|---|---|---|---|
  | Control sin arranques desde la ruta (`modelos/8-4/final.zip`, 91.0 M) | 18 | 7 | 3 | 1 | 0 |
  | `rutaS500c` (93.5 M) | 40 | 32 | 13 | 7 | 1 |
  | `ruta3` (93.5 M) | 32 | 21 | 2 | 2 | 0 |
  | `rutaS700` (93.5 M) | 26 | 22 | 6 | 2 | 1 |
  | `rutaP2` (93.5 M) | 14 | 14 | 9 | 5 | 0 |

  Con los mismos pasos, el control se queda en 18, 7 y 0, mientras las corridas con arranques desde la ruta (91.8 millones, 17:30) daban 23-33, 15-25 y 1-3. El efecto de esos arranques ya está separado del de entrenar más. De 91.8 a 93.5 millones, `rutaS500c` mejoró el primer hoyo y el tubo (33 a 40 y 25 a 32), pero las victorias bajaron de 3 a 1. Con 62 intentos, esa diferencia está dentro del ruido; el cuello de botella sigue siendo pasar del tubo al agua y el agua misma.

  A las 20:00 se detuvieron las cuatro corridas por pedido de Irving, para que la PC descanse hasta el 28 de octubre. Últimos checkpoints: `experimentos/8-4/{ruta3,rutaS500c,rutaP2,rutaS700}/pasos_94300008.zip`. Para seguir hay que relanzar con `--continuar` desde ahí; `entorno.py` ya tiene las entradas de la ruta al 50% y las llegadas por área. `finales/8-4.zip` no se toca: es el de la semilla 85. Después se decidió no relanzarlas: no se entrena más el 8-4 (sección 5.8).
- **8-3 y 8-1: por qué se estancaron (26 de octubre, 14:40).** Mismo método: un analista por nivel y un verificador que repite las pruebas.

  **8-3 (57%).** 55 de 67 fracasos son los cuatro pares de hermanos martillo; en cada par muere el 6-15% de las llegadas. La política cruza cada par en una línea fija a toda velocidad (siempre 24 pasos en el segundo par), y que sobreviva depende de la fase de los hermanos al llegar: cuando aparecen en pantalla, el resultado ya está decidido en 38 de 40 llegadas. Dos causas:
  - **Incentivo.** Con gamma 0.9 el castigo por morir llega ~15 pasos después y se descuenta a la mitad: pasar vale 12.0 y morir 5.7. Un cruce más lento pero seguro solo convenía si costaba menos de un paso de espera. Con gamma 0.98, pasar vale 54.6 y morir 6.2, y esperar 6-9 pasos ya conviene.
  - **Práctica con la fase de la demo,** como en el 8-4: desde las fotos donde ya se ven los hermanos pasaba 50 de 52 con la fase de la demo y 20 de 52 con otra.

  Cambios:
  - 8-3 se agrega al sorteo del generador en las fotos, pero sin las esperas: en las fotos 94-95 Mario queda parado al alcance de los martillos (11 de 12 sin espera, 5 de 12 con espera). Las esperas quedan en un parámetro aparte (`nivelesConEsperaEnFotos`, solo 8-4).
  - Se continúa con gamma 0.98. Cambiar gamma a un modelo entrenado desestabiliza el crítico, que comparte la red convolucional con la política: en una prueba corta la política se alejó 1.6 nats y perdió la mitad de la entropía. Por eso `--escalaValor 4.5` multiplica la salida del crítico al cargar el modelo (la razón medida entre los retornos con 0.98 y con 0.9 es ~4.2); así se alejó solo 0.1 nats. `entrenar.py` rechaza usarlo si el gamma no cambia.

  Corrida `entrenamiento_8-3_h.log` desde `finales/8-3.zip`. Criterio de corte: a ~2 millones de pasos se compara con `finales/8-3.zip` en la misma prueba (≥96 partidas). Sigue solo si no queda debajo, y a ~4 millones debe superarlo.

  **8-1 (64-73%).** El verificador rechazó el cambio de gamma propuesto. La muerte principal, en la planta del tubo de x 5512, no depende del temporizador de la planta, como se creía: la decide una fase de subcuadro del choque con la pared al trepar, que la red no puede ver. Además, esperar más de ~8 pasos deja que el koopa que viene detrás mate a Mario. Lo que sí se sostuvo es el ruido de muestreo: la política elige una acción con probabilidad menor a 0.1 en el 8% de los pasos, y eso causa casi todas las demás muertes. Con la misma red y la temperatura en 0.5 (logits entre 0.5), 8-1 gana 82% contra 73% (130 partidas cada uno); la determinista da 58%.

  Por eso `corridaCompleta.py` y `presentacion.py` muestrean con `temperaturaPorNivel`. Medido en todos los niveles a las 16:05 (96 partidas por temperatura, ver `hallazgos.md` 2.8): afilar a 0.5 o 0.7 mejora todos, de 7 a 26 puntos (8-2: 59% a 85%), y la probabilidad de pasar 1-1 a 8-3 sin morir sube de ~7% a ~29%. Se usa 0.5 en los siete niveles; 8-4 queda en 1 hasta medirlo. El panel de la presentación muestra las probabilidades afiladas, que son las que se sortean, y la semilla de la corrida también fija ese sorteo. `compararModelos.py --temperaturas 1 0.7 0.5` mide cada nivel antes de decidir su temperatura. Hay que explicarlo en el reporte: es la misma red, solo cambia qué tan seguido se toman acciones poco probables.
- **La reaparición no se aprendió con 10% de arranques (7:40).** El 1-2 con arranques de reaparición quedó dominado (87% en 60 partidas nuevas desde el inicio real). Pero desde la reaparición gana 0 de 20, igual que el modelo anterior. Junto al primer tubo solo aprieta derecha o derecha+B y nunca salta.

  La pantalla al reaparecer es distinta a la de la demo en ese mismo lugar:
  - la cámara arranca con Mario pegado a la orilla izquierda;
  - el reloj del marcador todavía no se dibuja;
  - no hay enemigos en pantalla.

  Para pasar el tubo desde parado hay que mantener apretado el salto varios pasos, y la política casi nunca lo explora. Queda como limitación documentada. Para la exposición no es crítico: se usará una semilla en la que no se pierda ninguna vida. El 4-1 se continuó con los mismos arranques (`entrenamiento_4-1_g.log`).
- **4-1 dominado con la confirmación de 60 partidas (5:21).** La confirmación rechazó primero el 4-1 a los 13.5 millones de pasos (73% en 60 partidas nuevas) y lo aceptó a los 13.8 millones (88%). Su lugar lo tomó la continuación del 8-2 desde `mejor.zip` (`entrenamiento_8-2_g.log`).
- **4-2: la variante con umbral 35% se detuvo (4:10).** A los 31.9 millones seguía con 0% desde el inicio real, mientras la principal llegó a 20%. Su lugar lo tomó la continuación del 4-1 con la confirmación de 60 partidas (`entrenamiento_4-1_f.log`).
- **4-1 detenido por confirmación con suerte (3:36).** Con solo 0.5 millones de pasos más, el 4-1 confirmó 85% en 40 partidas nuevas, pero en 48 partidas independientes `mejor.zip` dio 71%. Con un éxito real de ~75%, pasar 34 de 40 tiene una probabilidad de ~11%, y la prueba se repite muchas veces. La confirmación sube a 60 partidas nuevas, donde esa probabilidad baja a ~4%. Su lugar lo tomó la continuación del 8-3 (`entrenamiento_8-3_e.log`).
- **4-2: primer éxito desde el inicio real (2:50).** Tras corregir la guía que pagaba caer al hoyo, la corrida principal ganó por primera vez desde el inicio real: 3 de 20 a los 30 millones de pasos. La política determinista ya cruza el hoyo del elevador.
- **8-4 entrena desde las 21:09** con la partida de Irving (`entrenamiento_8-4.log`), gamma 0.98.
- **1-2 dominado (19:22).** Con la recompensa del cuarto del warp corregida y el 15% de arranques en el inicio real, el éxito desde el inicio real subió de 10% (20.3 millones de pasos) a 90% (25.8 millones), y la política determinista también llega. El entrenamiento se detuvo solo por el criterio de dominio. Su lugar lo tomó la continuación del 8-3 (`entrenamiento_8-3_b.log`).
- **1-2: la política determinista se atora contra el tubo 3.** Con 22 millones de pasos, la estocástica gana 65% desde el inicio real. La determinista cae al cuarto del warp y se queda contra el tubo 3 con el salto apretado: sin soltar el botón no vuelve a saltar. Es una limitación de jugar siempre la acción más probable, no del aprendizaje. Para la corrida completa conviene la política estocástica con semilla fija, y decirlo en el reporte.

8-3 y 8-4 esperan lugar, con máximo 4 entrenamientos a la vez.

Lección para el reporte: en tres niveles el problema no era la red ni PPO sino la recompensa o el currículo. Se encontró viendo dónde y cómo falla el agente, no mirando las curvas de recompensa.

### 5.8 Cierre del desarrollo y preparación de la exposición (28 de octubre al 4 de noviembre)

- **No se entrena más el 8-4 (27 de octubre).** Los entrenamientos se detuvieron el 27 de octubre entre las 20:00 y las 21:00. El 8-4 gana ~2-5% por intento de una vida en las condiciones de la ruta, y cada millón de pasos más mejoraba cada vez menos. La meta técnica ya está cumplida con la semilla 85, así que se descartó la mejora opcional. `finales/8-4.zip` se queda como está: `experimentos/8-4/rutaS500c/pasos_91800000.zip` (SHA256 B286CA45…).
- **Números finales por nivel (29 de octubre).** Se reevaluaron los 8 modelos de `finales/` con el mismo método, 96 partidas por nivel desde el inicio real:

  | Nivel | 1-1 | 1-2 | 4-1 | 4-2 | 8-1 | 8-2 | 8-3 | 8-4 |
  |---|---|---|---|---|---|---|---|---|
  | Éxito | 96% | 96% | 84% | 77% | 73% | 85% | 69% | 9% |

  Son los números que van al reporte (`hallazgos.md`, sección 1). Las gráficas finales están en `resultados/<nivel>/` y `resultados/resumen_niveles.png`, que ahora lee `registros/final_<nivel>.log`.
- **Ensayo en tiempo real (29 de octubre).** `presentacion.py --corrida --semilla 85` dura 6.2 minutos, con la carga y la escena final, y termina con "Igual a la corrida de referencia".
- **Sonido propio desde la RAM (29 de octubre).** nes-py no emula el audio. Se decidió no usar audio de Nintendo: `codigo/sonido.py` lee los búferes de sonido del juego en la RAM (0xF1-0xF3 y 0x7B1) y dispara efectos propios sintetizados con ondas cuadradas. En vivo suenan con pygame. En los videos la pista se mezcla con ffmpeg. El sonido no cambia la corrida de la semilla 85.
- **Git instalado (29 de octubre).** Git 2.56 en esta PC.
- **Auditoría del equipo (3 de noviembre).** Todo bien, sin ajustes pedidos.
- **Repositorio privado (3 de noviembre).** https://github.com/HolyTech09/Super-MarIO-NES, rama main. Se instaló `gh`.
- **Limpieza de disco (3 de noviembre).** 2105 checkpoints intermedios (41 GB) se movieron fuera de `PIA` e Irving los borró. `PIA` quedó en ~5.8 GB. Lo que había y lo que se conservó está en `documentacion/inventario_experimentos.md`, `inventario_checkpoints.csv` y `hallazgos.md` 2.12. También se quitó `--desdeFoto` de `presentacion.py`.
- **Interfaz más sencilla (3 y 4 de noviembre).** La ventana de `presentacion.py` se llama "Super MarI/O NES".
  - El panel Estado solo muestra Nivel, Vidas, Tiempo y Resultado. Se quitaron los textos detallados y el panel "Control del agente".
  - La barra de estado dice "Jugando" o el resultado.
  - Panel nuevo "Números", abajo a la izquierda: decisiones, tiempo de juego, saltos, confianza (probabilidad máxima), acción más usada (%), entrenamiento (millones de pasos del modelo) y éxito del nivel.
  - Sonido en vivo; con `--video` se mezcla la pista de sonido.
  - Capturas nuevas en `documentacion/capturas_interfaz/<nivel>_1..6.png`; las anteriores quedaron en `anteriores/`.
  - Video nuevo `videos/corrida_interfaz_semilla85_sonido.mp4` (y `_ligero.mp4`), idéntico a la corrida de referencia.
- **Entrega de avances (4 de noviembre).** Se entregó la fase "desarrolla los experimentos … primeros resultados" con `PIA_avances_experimentos.zip` y la guía `documentacion/guia_avances_experimentos.md`.
- **La exposición se proyecta por Microsoft Teams (4 de noviembre).** El 12 de noviembre Irving comparte la pantalla desde esta PC, la de entrenamiento, y corre `exposicion.bat`. Así se evita el riesgo de presentar en otra computadora, donde la numérica puede cambiar un sorteo y la semilla 85 dejaría de servir.
  - Al compartir hay que activar "Incluir sonido del equipo" en Teams para que se escuchen los efectos.
  - Respaldo: el video `videos/corrida_interfaz_semilla85_sonido.mp4`.
  - El 4 de noviembre se hizo el ensayo final con `exposicion.bat` tal cual: igual a la referencia y Peach rescatada sin perder vidas. Todos los ensayos están en la sección 3 de `hallazgos.md`.
- **Pendiente único: el reporte final.** Va en .docx con el formato de la skill tareas-uanl, con el material de `hallazgos.md` y de este registro. Falta que Irving dé las instrucciones de Nexus, la fecha y quién lo redacta (Andrea es la de documentación).

## 6. Hardware

Entrenamos en la PC con GPU: NVIDIA RTX 4070 de 12 GB, AMD Ryzen 9 5900XT de 16 núcleos y 32 hilos, y 32 GB de RAM DDR4. El emulador corre en el CPU, así que el número de entornos en paralelo depende de los núcleos más que de la GPU. La laptop de Irving no tiene GPU y solo se usa para documentación.

## 7. Escalera de alcance

Cada escalón ya es un proyecto presentable, así que el peor caso sigue siendo un buen resultado.

| Escalón | Meta |
|---|---|
| Mínimo | Completar 1-1 |
| 2 | Warp de 1-2 al mundo 4 |
| 3 | Warp de 4-2 al mundo 8 |
| Completo | Corrida continua hasta Peach |

Si el 4-2 no sale a tiempo, entrenamos los niveles del mundo 8 por separado arrancando directo en 8-1 y presentamos la ruta en dos tramos.

## 8. Riesgos

| Riesgo | Por qué importa | Qué haremos |
|---|---|---|
| 8-4 | Es el único nivel que el repositorio de referencia nunca resolvió. El laberinto te regresa si eliges mal el camino | Empezarlo temprano, no al final. Imitación con las partidas de Irving y puntos de control |
| 4-2 | Un agente que avanza a la derecha nunca va a golpear por casualidad un bloque invisible | Currículo inverso, imitación o puntos de control |
| Condiciones de la corrida continua | Mario puede llegar grande o con fuego, o reaparecer a mitad del nivel tras morir; el entrenamiento por nivel no ve esos casos | Probar la corrida continua en cuanto haya dos o tres niveles listos |
| Encadenar 8 niveles | Aunque cada nivel salga bien casi siempre, la probabilidad de terminar los 8 seguidos baja | Vidas extra y repetición determinista |
| Librería recién actualizada | La versión 9 cambió la API, los tutoriales viejos no corren tal cual | Código propio sobre la API de Gymnasium; ya corre (sección 5.6) |
| Tiempo de entrenamiento | Con 16 entornos, PPO avanza unos 43,000 pasos por minuto. El 1-1 tardó 37 minutos | Detener cada nivel en cuanto lo domine; más entornos si hace falta |
| Glitch descubierto por el agente | Romperíamos nuestra propia regla sin darnos cuenta | Revisar los videos de cada nivel |
| Presentar en otra PC | En otra CPU la numérica puede cambiar un sorteo y la semilla 85 deja de ganar | Decidido el 4 de noviembre: Irving comparte la pantalla por Teams desde la PC de entrenamiento, con `exposicion.bat` y versiones fijas (`requirements-exposicion.txt`) |
| Falla en vivo o sin sonido en Teams | La conexión o la ventana pueden fallar, y Teams no transmite el audio del equipo por defecto | Activar "Incluir sonido del equipo" al compartir. Respaldo: `videos/corrida_interfaz_semilla85_sonido.mp4` |

## 9. Calendario

Fechas de la fase 1. Los hitos de desarrollo son una propuesta.

| Fechas | Actividad | Hito propuesto |
|---|---|---|
| 19 al 25 de octubre | Marco teórico, lenguaje y librerías | Librerías confirmadas y entorno corriendo en la PC con GPU |
| 26 al 28 de octubre | Desarrollo, entrenamiento y pruebas | 1-1 completado y tiempos de entrenamiento medidos |
| 29 al 31 de octubre | Desarrollo, entrenamiento y pruebas | 1-2 con warp, 4-1, 8-1, 8-2 y 8-3; empezar 4-2 y 8-4 |
| 1 al 3 de noviembre | Desarrollo, entrenamiento y pruebas | 4-2 y 8-4 |
| 4 y 5 de noviembre | Desarrollo, entrenamiento y pruebas | Controlador, corrida continua y video |
| 6 al 11 de noviembre | Documentación | Documento final |
| 12 de noviembre | Presentación | Por Microsoft Teams, compartiendo la pantalla de la PC de entrenamiento |

Lo que pasó en realidad: todos los niveles se entrenaron entre el 22 y el 27 de octubre, y la corrida completa sin perder vidas (semilla 85) quedó el 27 de octubre. Del 28 de octubre al 3 de noviembre se cerraron los números finales, las gráficas, el sonido, la auditoría, el repositorio y la limpieza. El 4 de noviembre se entregaron los avances y se hizo el ensayo final con `exposicion.bat`, igual a la referencia. Falta el reporte final (sección 5.8).

## 10. Tareas de la semana del 19 de octubre

Registro histórico de esa semana. Lo pendiente hoy está en la sección 5.8.

- Ian. Marco teórico: aprendizaje por refuerzo, PPO, redes convolucionales sobre imágenes, imitación y currículo, y la comparación con NEAT y MarI/O. Confirmar librerías y versiones: Python, PyTorch con CUDA, Gymnasium, gym-super-mario-bros y nes-py.
- Irving. Instalar el entorno en la PC con GPU, correr un agente aleatorio, medir la velocidad del emulador y jugar la ruta a mano para conocerla. Preparar el programa que graba sus partidas con los botones presionados en cada cuadro. Avance al 22 de octubre: entorno instalado, agente aleatorio y velocidad medida, determinismo comprobado y entrenamiento del 1-1 en curso. El grabador (`codigo/grabarDemo.py`) ya está escrito y su repetición sale idéntica, pero falta probarlo jugando. También falta jugar la ruta a mano.
- Andrea. Armar la estructura del documento final a partir de este registro y empezar a juntar material para la presentación.

## 11. Pendientes por decidir

Decidido el 19 de octubre: usamos imitación en los niveles difíciles, con partidas jugadas solo por Irving. El detalle está en la sección 5.4.

Decidido el 22 de octubre: Python 3.14.7, la versión que ya tiene la PC, y Stable-Baselines3 para la línea base del 1-1.

- Respaldo de ajedrez. Propuesta: activarlo solo si el 29 de octubre el 1-1 no está completado. El 1-1 se completó el 22 de octubre, así que con esa regla el respaldo ya no se activa.
- En qué niveles grabamos demostraciones. Resuelto: Irving grabó 4-2 y 8-4. 1-2, 4-1, 8-1, 8-2 y 8-3 usaron demos del explorador (sección 5.7).
- PPO programado por nosotros o con Stable-Baselines3 para el resto del proyecto. Resuelto en la práctica: todos los niveles se entrenaron con el PPO de SB3, con wrappers, currículo e imitación propios.
- Reporte final (pendiente al 4 de noviembre). Falta que Irving dé las instrucciones de Nexus, la fecha y quién lo redacta (sección 5.8).

## 12. Fuentes consultadas

- Ecoffet, A., Huizinga, J., Lehman, J., Stanley, K. O., y Clune, J. (2021). First return, then explore. Nature, 590, 580-586. https://doi.org/10.1038/s41586-020-03157-9
- Florensa, C., Held, D., Wulfmeier, M., Zhang, M., y Abbeel, P. (2017). Reverse curriculum generation for reinforcement learning. Conference on Robot Learning. https://arxiv.org/abs/1707.05300
- Kautenja. (2026). gym-super-mario-bros (versión 9.1.0) [Software]. GitHub. https://github.com/Kautenja/gym-super-mario-bros
- Kautenja. (2026). nes-py (versión 9.0.1) [Software]. GitHub. https://github.com/Kautenja/nes-py
- Kosmic. (2018, 24 de septiembre). Super Mario Bros. Speedrun in 4:55.913 (Former World Record) [Video]. YouTube. https://www.youtube.com/watch?v=Gum4GI2Jr0s
- Nguyen, V. (s. f.). Super-mario-bros-PPO-pytorch [Software]. GitHub. https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch
- pyglet. (2024, 27 de noviembre). pyglet-1.5-maintenance crash with python 3.13 on Windows (issue #1238) [Reporte de error]. GitHub. https://github.com/pyglet/pyglet/issues/1238
- PyTorch. (s. f.). Get started locally. https://pytorch.org/get-started/locally/
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., y Klimov, O. (2017). Proximal policy optimization algorithms. arXiv. https://arxiv.org/abs/1707.06347
- SethBling. (2015, 13 de junio). MarI/O - Machine Learning for Video Games [Video]. YouTube. https://www.youtube.com/watch?v=qv6UVOQ0F44
- Stanley, K. O., y Miikkulainen, R. (2002). Evolving neural networks through augmenting topologies. Evolutionary Computation, 10(2), 99-127. https://doi.org/10.1162/106365602320169811
