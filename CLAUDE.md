# PIA de Introducción al Aprendizaje Profundo: agente que termina Super Mario Bros

Responde siempre en español. Irving prefiere respuestas cortas y directas.

## Contexto

Proyecto final (PIA) de la materia Introducción al Aprendizaje Profundo, FCFM-UANL, maestro Rafael Alfredo Cavazos Martínez. Equipo de tres:

- Irving Joseafat Rodríguez González, desarrollador principal: modelo, entrenamiento y pruebas. Es quien trabaja contigo.
- Ian Alberto Quintanilla Salazar, analista: marco teórico, lenguaje y librerías.
- Andrea Carolina Alfaro Sánchez, documentación.

El registro completo de decisiones, con tablas, riesgos, calendario y fuentes verificadas, está en `documentacion/decisiones_del_proyecto.md`. Léelo antes de proponer cambios y actualízalo cuando cambie una decisión. `Fase1_Proyecto Final_APROF.pdf` es la entrega de la fase 1.

## Decisiones tomadas

- Juego: Super Mario Bros de NES, el primero. Se descartaron Super Mario World y ajedrez. Ajedrez queda como respaldo formal.
- Meta: una corrida continua, grabada en video, desde el 1-1 hasta rescatar a Peach, siguiendo la ruta del speedrun de Kosmic de 4:55.913: 1-1, 1-2 con warp al mundo 4, 4-1, 4-2 con warp al mundo 8, 8-1, 8-2, 8-3 y 8-4.
- Sin glitches. Sin intentar igualar ni mejorar el tiempo del récord. En 4-2 el warp es por la forma legítima: bloque oculto y enredadera.
- Enfoque: PPO con red convolucional sobre la imagen del juego, un modelo por nivel, y un controlador que lee mundo y nivel y carga el modelo correspondiente.
- Niveles difíciles: 4-2 y 8-4 llevan imitación con partidas jugadas solo por Irving. Se graban dentro del emulador como cuadro más botones presionados, no como video de pantalla. Luego PPO afina. Técnicas complementarias: currículo inverso desde estados guardados y recompensa por puntos de control.
- Acciones: se necesita abajo para los tubos y arriba para la enredadera. COMPLEX_MOVEMENT de la librería incluye ambos; SIMPLE_MOVEMENT no.

- Python 3.14.7 (decidido el 22 de octubre; la PC no tiene 3.13). El 1-1 se entrena con Stable-Baselines3 como línea base.

## Pendientes que ya se resolvieron

- Todos los niveles se entrenaron con el PPO de Stable-Baselines3.
- 1-2 no necesitó partidas de Irving: usa la demo del explorador.
- El respaldo de ajedrez no se activó: el 1-1 salió a tiempo.

## Calendario

- 19 al 25 de octubre de 2026: marco teórico, lenguaje y librerías.
- 26 de octubre al 5 de noviembre: desarrollo, entrenamiento y pruebas.
- 6 al 11 de noviembre: documentación.
- 12 de noviembre: presentación por Microsoft Teams. Irving comparte la pantalla desde esta PC corriendo `exposicion.bat`; al compartir hay que activar "Incluir sonido del equipo" para que se escuchen los efectos. Respaldo: `videos/corrida_interfaz_semilla85_sonido.mp4`.

## Hardware

Esta PC es la de entrenamiento: NVIDIA RTX 4070 de 12 GB, AMD Ryzen 9 5900XT de 16 núcleos y 32 hilos, 32 GB de RAM DDR4. El emulador corre en CPU, así que los entornos en paralelo dependen de los núcleos. La laptop de Irving no tiene GPU y ahí solo se escribió documentación.

## Lo que ya se verificó y lo que no

Verificado en fuentes el 19 de octubre de 2026, sin instalar nada:

- gym-super-mario-bros 9.1.0, del 10 de junio de 2026, usa Gymnasium, exige Python 3.13 o más nuevo y nes-py 9.0.1 o más nuevo. El repositorio advierte que en Windows las fallas de instalación suelen venir del compilador de C++ de nes-py.
- Los entornos por nivel, como SuperMarioBros-4-2-v0, dan una vida. SuperMarioBros-v0 es el juego completo con tres vidas.
- La recompensa por defecto premia alcanzar una posición nueva más lejana y suma eventos, presión de tiempo y castigo por muerte, recortada entre -15 y 15. `info` trae world, stage, x_pos, y_pos, time, status, flag_get, death y más.
- Los tutoriales viejos de Mario usan la API anterior de Gym y no corren tal cual.
- El repositorio de referencia vietnh1009/Super-mario-bros-PPO-pytorch completó 31 de 32 niveles con un modelo PPO por nivel. Nunca resolvió el 8-4 por el laberinto.

Verificado en esta PC el 22 de octubre de 2026 (detalle en la sección 5.6 del registro):

- Todo instala y corre en Python 3.14.7, en `PIA/.venv`, con las versiones de `requirements.txt`. PyTorch 2.10.0+cu128 usa la RTX 4070. Hay que instalar torch primero desde `https://download.pytorch.org/whl/cu128`, porque desde PyPI en Windows queda solo con CPU.
- pyglet se fija en 1.5.8: la 1.5.21 que elige pip no abre la ventana en Python 3.13 o superior.
- Velocidad: unos 1,260 pasos del agente por segundo con 16 entornos; entrenando, PPO avanza unos 43,000 pasos por minuto.
- El emulador es determinista: la misma secuencia de botones da la misma RAM e imagen. `dump_state` y `load_state` funcionan, pero sus estados no se pueden guardar en disco ni pasar entre procesos. Se pueden cargar en otro emulador del mismo proceso solo mientras el emulador que los creó siga vivo: si se libera, el primer paso truena (*access violation*).
- En la ruta completa, 8-4 llega con otro marcador (puntos y monedas) y otro estado que en el nivel aislado, y el primer tramo baja de ~95-100% a ~66%. No se aisló la causa: normalizar el marcador no lo recupera. Medir 8-4 desde las entradas reales de la ruta (`demostraciones/8-4/entradasRuta.json`, semillas 1-150; las 151-200 se reservan para evaluar), no solo aislado. En el castillo el contador de la música no arranca: en 8-4 la alineación de `corridaCompleta.py` solo espera 28 pasos sin acción y, según `paridadMusicaPorNivel['8-4']`, adelanta o no un cuadro. No corrige la fase, pero cambia la corrida de cada semilla.
- Según el código, en un entorno de un solo nivel el warp no termina el episodio: sigue en el mundo de destino. `codigo/entorno.py` lo maneja. Falta confirmarlo en vivo.
- La pantalla del emulador es una vista que se sobrescribe; hay que copiarla antes de guardarla. `RecordVideo` de Gymnasium graba videos congelados.
- La librería `imitation` es incompatible (exige SB3 2.2 y Gymnasium 0.29); la clonación de comportamiento va en PyTorch.

## Código

En `PIA/codigo`, ejecutado con `..\.venv\Scripts\python.exe` desde esa carpeta:

- `entorno.py`: `crearEntorno(nivel)` con COMPLEX_MOVEMENT, 4 cuadros por acción, gris 84 × 84 y el criterio de éxito por nivel.
  - El área es la pareja RAM (0x750, 0x74E). El 0x750 solo apunta al destino antes de llegar; con él solo, el cielo del 4-2 heredaba la x del subterráneo.
  - La recompensa se rearma con los componentes de la librería, pero el avance se paga por área. Así paga el cielo del 4-2 y el agua del 8-4, donde x vuelve a empezar.
  - En los warps (1-2, 4-2), `guiasPorNivel` paga +1 por píxel que Mario se acerca a un punto y cobra -1 por píxel que se aleja, por regiones. En 4-2, sobre el techo el punto es el hueco por donde se entra al cuarto del warp; dentro del cuarto, el tubo 8.
  - Con currículo, el 15% de los episodios arranca en el inicio real (`probabilidadInicioReal`).
- `medirVelocidad.py`: pasos por segundo con 1 y N entornos.
- `entrenar.py --nivel 1-1`: PPO de SB3 con 16 entornos.
  - Guarda en `PIA/modelos/<nivel>/`: `mejor.zip`, `final.zip`, `pasos_N.zip` cada 250 mil pasos, `historial.json` y `configuracion.json`. Los registros de TensorBoard van a `PIA/registros/`.
  - Se detiene solo cuando domina el nivel.
  - Opciones:
    - `--epocas N` y `--gamma G` cambian esos hiperparámetros.
    - `--tasaAprendizaje` y `--klObjetivo` (target_kl de PPO) suavizan las actualizaciones. Con currículo usar 5e-5 y 0.02: con 1e-4 y sin límite la política del 1-2 colapsó (registro, sección 5.7).
    - `--exitoRetroceder` cambia el umbral del currículo (por defecto 0.6).
    - `--variante nombre` guarda la corrida en `PIA/experimentos/<nivel>/<nombre>` para comparar hiperparámetros sin tocar el modelo de la ruta.
    - `--demo archivo.npz` entrena con currículo inverso.
      - Los episodios arrancan en estados de la demo, primero junto a la meta.
      - La mitad de los arranques caen en la frontera, el tramo recién agregado.
      - El arranque retrocede 10% cuando el agente logra 60% en 64 episodios de la frontera.
      - Solo se da por dominado si gana desde el inicio real.
      - Cada 500 mil pasos se juegan 20 partidas estocásticas desde el inicio real (`nivel/exito_desde_inicio` en TensorBoard).
      - Para detenerse por dominio: 90% en 20 partidas y luego al menos 85% sobre 60, con 40 partidas más. Con solo 20, el 1-2 y el 8-3 se detuvieron por suerte, y en 48 partidas dieron 75% y 62-69%.
      - `mejor.zip` se elige por ganar desde el inicio real y por qué tan atrás va el currículo.
- `procesosLigeros.py`: entornos en paralelo para SB3 cuyos procesos hijos no cargan torch.
  - Con el `SubprocVecEnv` de SB3, cada proceso pesaba 1.7 GB en Windows, y con dos entrenamientos a la vez se agotó la memoria virtual.
  - Ahora cada proceso pesa unos 35 MB.
  - Los scripts que crean entornos en paralelo importan torch solo si `__name__ != '__mp_main__'`.
- `evaluar.py ruta.zip --nivel 1-1`: porcentaje de éxito y video en `PIA/videos/`.
- `evaluarVersiones.py 1-1 4-1 ...`: juega 48 partidas estocásticas y 1 determinista con cada checkpoint de cada nivel. Guarda una fila por partida en `PIA/resultados/<nivel>/evaluacion_versiones.csv`.
  - Incluye los checkpoints de `anteriores/`, sin las ramas descartadas por una continuación.
  - Con entrenamientos corriendo: `--cadaPasos 1000000 --entornos 4 --dispositivo cpu`.
  - Sobrescribe la tabla del nivel; para comparar modelos sueltos sin tocarla, usar `compararModelos.py <nivel> a.zip b.zip` (48 partidas en CPU; `--partidas 96` para confirmar y `--temperaturas 1 0.7 0.5` para medir el muestreo afilado).
- `corridaCompleta.py` alinea la fase de los cuadros al empezar cada nivel y al reaparecer: espera sin acción hasta que arranca el contador de la música (RAM 0x7B4) y, si al terminar los pasos es par, espera un cuadro. Sin esto, la ruta completa fallaba en puntos fijos (`hallazgos.md` 2.9).
- Memoria: con 4 entrenamientos de 12 entornos queda poca memoria virtual; correr una sola prueba a la vez a su lado (el 26 de octubre se cayó una corrida del 8-4).
- `corridaCompleta.py` y `presentacion.py` muestrean con `temperaturaPorNivel` (logits / temperatura) en la política estocástica: 0.5 en los siete niveles medidos (sube cada nivel 4-26 puntos) y 8-4 en 1, que ya no se cambia porque la semilla 85 depende de eso. Cambiarla solo con una medición de `compararModelos.py --temperaturas`.
- `modelos/finales/<nivel>.zip`: el modelo elegido de cada nivel por evaluación independiente. `corridaCompleta.py` lo usa antes que `mejor.zip`, porque `mejor.zip` cambia o se mueve a `anteriores/` mientras el nivel entrena.
- `graficas.py [niveles]`: genera en `PIA/resultados/<nivel>/` las gráficas PNG y las tablas CSV y Markdown:
  - éxito y recompensa durante el entrenamiento, y las métricas internas de PPO por actualización;
  - éxito por versión con IC 95%;
  - box plots de distancia, recompensa y decisiones para completar;
  - mapa de uso de acciones y comparación de variantes, como el número de épocas.
  - El resumen de todos los niveles queda en `PIA/resultados/resumen_niveles.png`. Usa la paleta validada de la guía de visualización.
- `corridaCompleta.py [--video]`: juega `SuperMarioBros-v0` (juego completo, 3 vidas) y en cada nivel carga `modelos/<nivel>/mejor.zip`. Se detiene en el primer nivel sin modelo y guarda las acciones en `PIA/corridas/` para repetir la corrida idéntica.
  - Lee el nivel y las vidas de la RAM, y reinicia la pila de 4 cuadros al cambiar de nivel o perder una vida, como en el entrenamiento.
  - En el hacha del mundo 8 la librería se queda en un ciclo infinito; el controlador termina ahí el episodio y dibuja la escena final aparte.
  - Con video o en la presentación también se dibujan los cuadros que la librería salta: bandera, castillo, tubos y muertes.
- `explorar.py --nivel 1-2 --minutos 25`: búsqueda tipo Go-Explore sobre estados guardados del emulador hasta encontrar una secuencia que complete el nivel. La guarda como demo `.npz` en `PIA/demostraciones/<nivel>/`, en el mismo formato que `grabarDemo.py`. Sirve para el currículo inverso mientras no haya partidas de Irving.
- `grabarDemo.py --nivel 4-2`: ventana de pygame-ce para que Irving juegue; lee teclado o control y guarda cada intento en `PIA/demostraciones/<nivel>/` como acciones de COMPLEX_MOVEMENT, una cada 4 cuadros, igual que el agente. I J K L o flechas para moverse, D salta, S corre (distribución que pidió Irving el 23 de octubre), R reinicia, P pausa, Esc sale. La ventana la escala SDL y el ritmo usa `tick_busy_loop` para reducir el retraso; el retraso de hasta 4 cuadros es inherente porque se graba una acción cada 4 cuadros, como juega el agente.
- `repetirDemo.py archivo.npz --video`: reproduce una demostración y comprueba que sale idéntica.
- `presentacion.py --nivel 1-1` o `--corrida`: ventana de tkinter con componentes estándar, porque Irving pidió un diseño sencillo y no "de IA".
  - Juego a 60 fps con un control de NES plano y semitransparente; los botones presionados se pintan del azul de selección de Windows.
  - La ventana se llama "Super MarI/O NES".
  - Paneles: Estado (solo Nivel, Vidas, Tiempo y Resultado), Números (abajo a la izquierda: decisiones, tiempo de juego, saltos, confianza, acción más usada, millones de pasos de entrenamiento del modelo y éxito del nivel), Lo que ve la red y Decisión de la red, con barras de progreso; botones Pausa, Reiniciar y Salir, y barra de estado que dice "Jugando" o el resultado.
  - Con `--corrida` juega la ruta completa cambiando de modelo.
  - Sonido en vivo con `codigo/sonido.py` (efectos propios disparados desde la RAM, sin audio de Nintendo).
  - Con `--video archivo.mp4` graba la ventana a 30 fps mientras juega y mezcla la pista de sonido con ffmpeg.
  - Sin `--modelo` usa `modelos/finales/<nivel>.zip` y, si no existe, `mejor.zip`.
  - Con `--capturas` juega hasta completar el nivel y guarda 6 capturas de la ventana en `PIA/documentacion/capturas_interfaz/<nivel>_<k>.png` (las de antes del 3 de noviembre están en `anteriores/`); la última muestra el resultado. 8-4 se captura desde el inicio real (hasta 30 intentos). Para la documentación Irving prefirió estas capturas: con el control y las probabilidades se ve que juega el agente.
- `PIA/main.py` (7 de noviembre, porque al profesor le confundió no tener uno): menú de tkinter con la evolución, la corrida del campeón (los mismos argumentos que `exposicion.bat`), jugar, evaluar y entrenar un nivel, y los videos de respaldo. También funciona `python main.py campeon|evolucion|nivel|entrenar|evaluar [nivel]`. Se relanza con el Python del `.venv`.
- Video de evolución (7 de noviembre, lo pidió el profesor porque dudó de que el agente no estuviera programado). Tiene tres pasos:
  - `entrenar.py --nivel 1-1 --variante evolucion --guardarCada 100000` reentrena el 1-1 desde cero en `experimentos/1-1/evolucion/` y guarda también `pasos_0.zip`, la red sin entrenar.
  - `evolucion.py` juega 10 partidas por versión en CPU con semillas 0-9. Elige la partida típica de cada versión, la mediana o una ganada si gana la mayoría. Las versiones van a `resultados/1-1/evolucion_seleccion.json`, y la tabla y la gráfica a `evolucion.csv` y `evolucion.png`.
  - `presentacion.py --evolucion [--video ...]` repite esas partidas idénticas, con un letrero de la versión y el éxito de esa versión.
- `capturas.py [niveles]`: capturas de solo el juego, el mosaico de la ruta y la figura de lo que ve la red (`PIA/documentacion/capturas/`).

## Próximos pasos

Números finales del 29 de octubre (detalle en la sección 1 de `hallazgos.md` y la 5.7 del registro). Modelos en `modelos/finales`, 96 partidas por nivel con espera al azar al inicio y las temperaturas de la ruta (`compararModelos.py`). Ya no se entrena ningún nivel:

| Nivel | Éxito estocástico desde el inicio real | Estado |
|---|---|---|
| 1-1 | 96% | Listo |
| 1-2 | 96% | Listo |
| 4-1 | 84% | Listo |
| 4-2 | 77% | Listo; la corrida `_4-2_t.log` terminó sin mejorar más |
| 8-1 | 73% | Listo |
| 8-2 | 85% | Listo |
| 8-3 | 69% | Listo. La prueba con gamma 0.98 (`_8-3_h.log`) no lo superó y se detuvo |
| 8-4 | 9% aislado; ~2-5% por intento de una vida en las condiciones de la ruta (1-3 de 62, semillas no vistas; el control sin arranques desde la ruta, 0 de 62). Entrenamientos detenidos el 27 de octubre entre las 20:00 y las 21:00 en `experimentos/8-4/*/pasos_94300008.zip` | `finales/8-4.zip` = `experimentos/8-4/rutaS500c/pasos_91800000.zip`, con imitación y arranques desde las entradas reales de la ruta. El anterior (84.0 M, el de la semilla 22) está en `finales/anteriores/8-4_semilla22_84000000.zip`. Diagnóstico en la sección 5.7 del registro |

**Ruta completa lista, sin perder vidas (27 de octubre, 18:15):** `corridaCompleta.py --estocastica --semilla 85 --dispositivo cpu` rescata a Peach en 3353 decisiones sin perder ninguna vida. Dos corridas dieron las mismas acciones (`corridas/20261027_181528.json` y `_181959.json`). Video de respaldo: `videos/corrida_completa_semilla85.mp4`. Para la exposición: `PIA/exposicion.bat`, que ejecuta `presentacion.py --corrida --estocastica --semilla 85` con el mismo sorteo de torch en CPU. Se comprobó que imprime el mismo resultado.
- No agregar `--episodios` ni `--video`: así Reiniciar repite la corrida.
- Con `--semilla`, la casilla de la acción más probable queda bloqueada.
- Al cargar, verifica las huellas SHA256 de `finales/`; al terminar, compara las acciones con `corridas/20261027_181528.json` y avisa en la consola si algo difiere.
- Versiones exactas en `PIA/requirements-exposicion.txt`. Presentar desde esta PC: en otra CPU la numérica puede cambiar un sorteo.

Requiere:
- `finales/8-4.zip` con SHA256 B286CA45…;
- `paridadMusicaPorNivel['8-4'] = 0`;
- los demás modelos de `finales` y las temperaturas sin cambios, y las mismas versiones de las librerías.

Si cambia cualquiera de esas cosas, la semilla deja de servir. Las herramientas de la búsqueda (juntar entradas a 8-4, probar un modelo desde ellas, evaluar en las condiciones de la ruta) y sus resultados están en `experimentos/8-4/busquedaSemillas/` (ver su `LEEME.md`).

Alternativa: la semilla 22 con el 8-4 anterior (copiar `finales/anteriores/8-4_semilla22_84000000.zip` a `finales/8-4.zip`; el de la semilla 85 está respaldado en `finales/anteriores/8-4_semilla85_91800000.zip`). Gana perdiendo 2 vidas; video `videos/corrida_completa_semilla22.mp4`. Con el modelo actual también ganan las semillas 12, 93 y 167 (una muerte en 8-4), 24 (una antes de 8-4 y otra en 8-4) y 178 (una antes de 8-4).

0. **25 de octubre, 20:10.** La política memorizaba la fase de los enemigos del arranque fijo: en el juego completo cada nivel empieza en otra fase, y el 8-1 ganaba 0 de 20. Ahora se espera de 0 a 30 pasos sin acción al inicio, al entrenar y al evaluar (`esperaInicialMaxima` en `entorno.py`). Todos los niveles de la ruta se reentrenan con esto desde `modelos/finales`, empezando por 8-1, 1-2, 4-2 y 4-1.
1. Máximo 4 entrenamientos a la vez, por pedido de Irving.
2. Para diagnosticar un nivel: jugar desde el inicio real y desde el currículo, guardar el cuadro donde falla y comparar con incentivos de prueba (seguir la demo contra quedarse quieto, ir a la izquierda o a la derecha). Así salieron todos los errores de recompensa del 1-2 y del 4-2. Los scripts están en el scratchpad de la sesión: `diagInicio.py`, `diagnostico42.py`, `fotoAtorado.py` e `incentivos42*.py`.
3. La imitación (`--imitacion N`) se probó en 4-2 y empeoró: copia las pausas humanas. Queda como experimento negativo.
4. **To-do maestro (28 de octubre).** La meta técnica ya está cumplida: corrida completa con la semilla 85, sin perder vidas, grabada y reproducible en vivo. Ya están hechas la selección de los modelos finales, la corrida completa con su video y la ablación de épocas en 1-1. Falta, en este orden:
   - [x] **Números finales por nivel** (29 de octubre: 96/96/84/77/73/85/69/9% en `hallazgos.md` sección 1; Git 2.56 instalado): reevaluar los 8 modelos de `finales/` con el mismo método (`compararModelos.py`, 96-100 partidas, con las temperaturas de la ruta) y actualizar la tabla de la sección 1 de `hallazgos.md`, que es del 24 de octubre. Para 8-4, reportar también el éxito en las condiciones de la ruta (`experimentos/8-4/busquedaSemillas/evalRuta84b.py`, semillas 151-200).
   - [x] **Gráficas finales** (29 de octubre; el resumen ahora lee `registros/final_<nivel>.log` y en 8-4 se comparan las 7 variantes más recientes) de todos los niveles para el reporte (`resultados/<nivel>/`, `resultados/resumen_niveles.png`), incluidos 4-2 y 8-4.
   - [x] **Ensayo** (29 de octubre): `presentacion.py --corrida --semilla 85` en tiempo real dura 6.2 min (con carga y escena final) e imprime "Igual a la corrida de referencia".
   - [x] **Sonido** (29 de octubre): `codigo/sonido.py` lee los búferes de sonido de la RAM (0xF1-0xF3, 0x7B1) y dispara efectos propios sintetizados, sin audio de Nintendo; en vivo con pygame. Videos: `videos/corrida_completa_sonido.mp4` (juego) y `videos/corrida_interfaz_semilla85_sonido.mp4` (ventana de la exposición, con el control y las probabilidades). Ambas corridas idénticas a la referencia. Grabar la ventana la hace más lenta; sin `--video` va en tiempo real.
   - [x] **Auditoría del equipo** (3 de noviembre): todo bien, sin ajustes pedidos.
   - [x] **Limpieza final del código** (3 de noviembre): se quitó `--desdeFoto` de `presentacion.py` y se recapturó 8-4 con interfaz desde el inicio real.
   - [x] **Commit final** (3 de noviembre, `5407728`; repo privado https://github.com/HolyTech09/Super-MarIO-NES, rama main).
   - [x] **Limpieza de checkpoints** (3 de noviembre): 2105 checkpoints (41 GB) se movieron fuera y Irving los borró; PIA quedó en ~5.8 GB. Detalle en `documentacion/inventario_experimentos.md`, `inventario_checkpoints.csv` y `hallazgos.md` 2.12.
   - [x] **Interfaz final** (3-4 de noviembre): ventana "Super MarI/O NES", paneles Estado y Números, sonido en vivo. Capturas nuevas en `documentacion/capturas_interfaz/` y video `videos/corrida_interfaz_semilla85_sonido.mp4` (y `_ligero.mp4`), idéntico a la referencia.
   - [x] **Entrega de avances** (4 de noviembre, fase "desarrolla los experimentos ... primeros resultados"): `Tareas/PIA_avances_experimentos.zip` (en la carpeta de la materia, fuera de PIA) y `documentacion/guia_avances_experimentos.md`.
   - [x] **Ensayo final con exposicion.bat** (4 de noviembre: igual a la referencia, Peach sin perder vidas; tabla de ensayos en `hallazgos.md` sección 3): tal cual, desde esta PC y compartiendo pantalla por Teams con "Incluir sonido del equipo" activado. Respaldo: `videos/corrida_interfaz_semilla85_sonido.mp4`.
   - [x] **Paquete único del proyecto** (7 de noviembre): `Tareas/Super_MarIO_NES.zip` (292 MB, fuera de PIA).
     - Se puede ejecutar: trae `main.py`, el código, los 8 modelos finales, las 7 versiones de la evolución, la corrida de referencia, las demos, los resultados, las capturas, los 2 videos y las slides del equipo.
     - Lleva solo 5 `.md` (README con la guía para el reporte, hallazgos, decisiones, plan de la exposición y preguntas), sin CLAUDE.md ni rastros de Claude.
     - Se probó extraído: la evolución y el campeón salen iguales a la referencia.
     - La basura (videos viejos, wav, zip de capturas parcial, docx de librerías sin revisar) se movió a `../_papelera_PIA/` para que Irving la borre.
   - [ ] **Al final de todo, la documentación maestra final:** el reporte en .docx con la skill tareas-uanl, con el material de `hallazgos.md` y `decisiones_del_proyecto.md`. Aclarar que la semilla de la corrida se eligió (sección 3 de `hallazgos.md`). Va después de la entrega de avances; falta que Irving dé las instrucciones de Nexus, la fecha y quién lo redacta (Andrea es la de documentación).
   - [x] ~~Opcional: seguir mejorando 8-4~~. Descartado (27 de octubre): rendimiento decreciente, ~2-5% por intento en las condiciones de la ruta. No se entrena más 8-4.

`entrenar.py` mueve los archivos de una corrida anterior del mismo nivel a `modelos/<nivel>/anteriores/<fecha>/` antes de empezar, así que nunca pisa un modelo.

Git 2.56 y `gh` están instalados en esta PC. `.gitignore` deja fuera el entorno virtual, los modelos, los registros y los videos.

## Convenciones del código de Irving

- Todo en español: variables, funciones y comentarios.
- camelCase empezando en minúscula para variables, funciones y constantes de módulo, sin guiones bajos: `tamanoLote`, `entrenarNivel`. Clases en PascalCase.
- Comentarios sin acentos ni ñ y empezando en minúscula. Los textos que el programa muestra al usuario sí llevan acentos.
- Comentarios solo donde explican una decisión o un caso raro. Nada de comentarios que repiten la línea siguiente ni docstrings uniformes en cada función.
- Parámetros ajustables agrupados al inicio del archivo, como en su proyecto intermedio.
- Los documentos formales para la materia se entregan en .docx con el formato de la skill tareas-uanl.
