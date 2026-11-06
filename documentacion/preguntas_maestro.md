# Preguntas probables del maestro y cómo responderlas

Respuestas cortas para decir en voz alta. El detalle está en `hallazgos.md` (sección indicada).

## El modelo

**¿Qué red usaron?**
Una red convolucional (la NatureCNN de Stable-Baselines3, la misma del artículo de DQN de 2015): 3 capas convolucionales (32 filtros 8×8, 64 de 4×4 y 64 de 3×3) y una capa densa de 512. De ahí salen dos cabezas: el actor, con la probabilidad de cada uno de los 12 botones, y el crítico, que estima qué tan buena es la situación.

**¿Qué ve la red?**
Solo la imagen: 4 cuadros seguidos, en gris y reducidos a 84 × 84. Son 4 cuadros para que la red vea movimiento (hacia dónde van Mario y los enemigos). No lee la RAM para decidir.

**¿Qué es PPO y por qué PPO?**
Proximal Policy Optimization: aprendizaje por refuerzo que mejora la política con lo que jugó, pero limita cuánto cambia en cada actualización (recorte de 0.2). Es estable, funciona con acciones discretas y muchos juegos en paralelo, y es el estándar para Mario y Atari. Lo comprobamos: con tasa 1e-4 y sin límite, la política del 1-2 colapsó de 61% a 1% (sección 2.6).

**¿Hiperparámetros?**
16 juegos en paralelo, 512 pasos por juego antes de cada actualización (8,192 muestras), lotes de 256, 10 épocas, gamma 0.9, entropía 0.01, recorte 0.2. Con currículo: tasa 5e-5 y `target_kl` 0.02. Las 10 épocas salieron de una ablación en 1-1: 3, 5 y 20 épocas fueron peores (sección 2.5).

**¿Cuál es la recompensa?**
Avanzar a la derecha (por zona del nivel, porque en el agua y el cielo la x vuelve a empezar), +50 por ganar el nivel, −50 por morir y un castigo pequeño por el tiempo. En los niveles con warp hay guías que pagan acercarse al tubo o a la enredadera correctos.

**¿Por qué un modelo por nivel y no uno solo?**
Cada nivel es muy distinto (laberintos, agua, castillo) y entrenarlos por separado permitió trabajarlos en paralelo y diagnosticar cada uno. Un controlador lee en la RAM el mundo y el nivel y carga el modelo que toca. Es lo mismo que hizo el repositorio de referencia (vietnh1009), que resolvió 31 de 32 niveles y nunca el 8-4.

## El entrenamiento

**¿Cuánto tardó?**
~450 horas de entrenamiento entre el 22 y el 27 de octubre (hasta 4 corridas a la vez, unas 133 horas de reloj). ~307 millones de pasos solo en los 8 modelos finales. El 1-1 tardó 37 minutos y el 8-4 se llevó 200 horas.

**¿En qué hardware?**
RTX 4070 de 12 GB (entrena la red), Ryzen 9 5900XT de 32 hilos (corre los emuladores) y 32 GB de RAM. El cuello de botella es el CPU, porque el emulador corre ahí: ~43,000 pasos por minuto con 16 juegos.

**¿Qué es el currículo inverso?**
Empezar los episodios cerca de la meta (con estados guardados de una partida que sí termina el nivel) e ir retrocediendo el arranque conforme el agente gana. Así el agente recibe la recompensa de ganar desde el principio. Destrabó los niveles con laberintos (1-2, 4-2, 8-4).

**¿De dónde salieron esas partidas?**
De dos fuentes: un explorador automático tipo Go-Explore que busca una secuencia que termine el nivel, y partidas jugadas por Irving (4-2 y 8-4), grabadas como botones dentro del emulador.

**¿Usaron aprendizaje por imitación?**
Sí, en 8-4: clonación de comportamiento con la partida de Irving junto con PPO. Pasó un tubo que la exploración no encontró en 8 horas en menos de una. En 4-2 empeoró, porque copiaba las pausas humanas (sección 2.4). Es un resultado negativo que también se reporta.

## Resultados

**¿Qué tan bueno es cada nivel?**
En 96 partidas desde el inicio: 1-1 96%, 1-2 96%, 4-1 84%, 4-2 77%, 8-1 73%, 8-2 85%, 8-3 69%, 8-4 9%.

**Si 8-4 gana 9%, ¿cómo termina el juego siempre?**
Con una semilla fija. El emulador es determinista y la política sortea cada acción; con la misma semilla el sorteo se repite y la partida sale idéntica. Probamos 200 semillas: 103 llegan a 8-4 y 6 ganan el juego; la 85 lo gana sin perder ninguna vida. **Es una corrida elegida, no la típica.** Lo decimos así porque es la verdad. Lo que sí es real es que el agente juega en vivo: la red decide cada acción, la semilla solo fija el sorteo.

**¿Entonces es un video o una grabación de acciones?**
No: la red calcula en vivo las probabilidades de cada acción en cada paso (se ven en el panel "Decisión de la red"). Al terminar, el programa compara las acciones con la corrida de referencia para confirmar que todo coincide.

**¿Qué pasa con otra semilla?**
Normalmente pierde vidas o se queda en 8-4. Con el modelo final también ganan las semillas 12, 24, 93, 167 y 178, perdiendo 1 o 2 vidas.

**¿Qué es la "temperatura"?**
Dividir los logits entre 0.5 antes del softmax: afila las probabilidades sin reentrenar. La red casi nunca toma acciones malas, pero tampoco se queda atorada como cuando siempre elige la más probable. La probabilidad de llegar sin morir hasta 8-3 sube de ~7% a ~29% (sección 2.8).

**¿Cuál fue el hallazgo más importante?**
Que la red memorizaba tiempos: cada nivel arranca igual y aprendió cuándo aparecen los enemigos. En el juego completo, 8-1 ganaba 0 de 20 contra 75% aislado. Lo resolvimos esperando de 0 a 30 pasos al azar al inicio, como DQN en Atari, y reentrenando. Pasaba lo mismo con un desfase de un solo cuadro (1/60 s) (secciones 2.7 y 2.9).

**¿Qué fue lo más difícil?**
La recompensa, no la red: encontramos 7 errores de recompensa. Por ejemplo, en 4-2 caer a un hoyo pagaba +200 y el agente se atoró 8 horas (sección 2.1). Y 8-4: el laberinto, la imitación y entrenar desde las entradas reales de la ruta.

**¿Hicieron glitches o trampas?**
No. El warp de 4-2 es por la forma legítima (bloque oculto y enredadera). Esperar un cuadro al inicio de un nivel equivale a soltar el control 1/60 de segundo; no modifica el juego.

**¿Por qué no siguieron entrenando 8-4?**
Rendimiento decreciente: cada mejora costaba millones de pasos y horas de GPU, y el objetivo (corrida completa reproducible) ya estaba cumplido.

**¿Cuánto espacio y memoria usó?**
2105 checkpoints, 41 GB (solo 8-4: 16 GB). Los 8 modelos finales pesan ~170 MB. En RAM, cada proceso de juego pesaba 1.7 GB porque cargaba PyTorch; lo bajamos a 35 MB para correr hasta 4 entrenamientos a la vez.

**¿Qué mejorarían?**
Entrenar con desfases de cuadro al azar (para no depender de la corrección de fase), un solo modelo para todos los niveles y más partidas humanas para 8-4.

**¿Con qué lo programaron?**
Python 3.14, PyTorch 2.10 con CUDA, Stable-Baselines3 2.8 y gym-super-mario-bros 9.1 con el emulador nes-py. La ventana es tkinter. El sonido son efectos propios que se disparan leyendo la RAM (nes-py no emula audio).
