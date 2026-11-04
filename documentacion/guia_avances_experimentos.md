# Guía para la entrega de avances: experimentos y primeros resultados

Resumen para quien documenta. Cada punto dice dónde está el detalle.

## Qué se construyó

Un agente que juega Super Mario Bros (NES) viendo solo la imagen del juego, como una persona. Usa aprendizaje por refuerzo: PPO (Proximal Policy Optimization) con una red convolucional que recibe 4 cuadros en gris de 84×84 y elige uno de 12 botones (combinaciones del control). Se entrenó un modelo por nivel de la ruta del speedrun: 1-1 → 1-2 (warp) → 4-1 → 4-2 (enredadera) → 8-1 → 8-2 → 8-3 → 8-4.

Herramientas: Python 3.14, PyTorch 2.10 con CUDA (RTX 4070), Stable-Baselines3 2.8, gym-super-mario-bros y nes-py (emulador). Detalle en `decisiones_del_proyecto.md`, secciones 1 a 4, y en `requirements.txt`.

## El código (carpeta `codigo/`)

| Archivo | Para qué sirve |
|---|---|
| `entorno.py` | Prepara el juego para la red: imagen en gris, 4 cuadros por decisión, recompensa por avanzar, currículo desde demostraciones |
| `entrenar.py` | Entrena un nivel con PPO y guarda modelos, bitácoras y evaluaciones |
| `compararModelos.py`, `evaluarVersiones.py` | Miden qué tan seguido gana cada modelo |
| `graficas.py` | Genera las gráficas de `resultados/` |
| `explorar.py`, `grabarDemo.py` | Demostraciones: un buscador automático y partidas jugadas por Irving |
| `corridaCompleta.py` | Juega el juego completo cambiando de modelo en cada nivel |
| `presentacion.py` | La ventana de la exposición: juego, control, lo que ve la red, probabilidades y números |
| `sonido.py` | Efectos de sonido propios, disparados al leer la RAM |

## Experimentos realizados

Cada uno con su resultado; el detalle y las gráficas están en `hallazgos.md` (sección indicada).

1. **PPO solo en 1-1:** aprende el nivel en 1.7 millones de pasos (96% de éxito). Sección 1.
2. **Ablación de épocas de PPO en 1-1:** cuántas pasadas por cada lote de datos convienen. Sección 2.5, gráfica `resultados/1-1/09_comparacion_variantes.png`.
3. **Estabilidad (tasa de aprendizaje y límite de KL):** con tasa 1e-4 la política colapsó de 61% a 1%; con 5e-5 y `target_kl` 0.02 quedó estable. Sección 2.6.
4. **Currículo inverso desde demostraciones:** empezar los episodios cerca de la meta y retroceder. Fue lo que destrabó los niveles con laberintos (1-2, 4-2, 8-4). Secciones 2.1 y 2.2.
5. **Errores de recompensa:** siete errores de diseño encontrados viendo dónde fallaba el agente. Sección 2.1.
6. **Imitación de partidas humanas:** empeoró 4-2 (copiaba pausas), pero resolvió el tubo oculto de 8-4. Secciones 2.4 y 2.10.
7. **Memoria de la fase de los enemigos:** el agente memorizaba tiempos; se corrigió esperando al azar al inicio. Sección 2.7.
8. **Temperatura al muestrear:** la misma red gana 4-26 puntos más eligiendo con temperatura 0.5. Sección 2.8.
9. **Fase de los cuadros:** un solo cuadro de desfase tumbaba al agente en el juego completo. Sección 2.9.
10. **8-4 dentro del juego completo:** entrenar desde las entradas reales de la ruta más que triplicó cuántas veces llega al tubo clave (25 contra 7 de 62). Sección 2.11.

## Primeros resultados

Éxito de cada modelo final desde el inicio de su nivel, en 96 partidas (`hallazgos.md`, sección 1; gráfica `resultados/resumen_niveles.png`):

| 1-1 | 1-2 | 4-1 | 4-2 | 8-1 | 8-2 | 8-3 | 8-4 |
|---|---|---|---|---|---|---|---|
| 96% | 96% | 84% | 77% | 73% | 85% | 69% | 9% |

Resultado principal: con la semilla 85, el agente completa el juego entero (1-1 a 8-4) y rescata a Peach sin perder ninguna vida, en 3353 decisiones. La semilla fija el sorteo de la política y se eligió con una búsqueda: de 200 semillas, 6 ganan (sección 3).

Costo: ~307 millones de pasos de entrenamiento y 2105 checkpoints (41 GB) en total (sección 2.12 e `inventario_experimentos.md`).

## Material visual

- `resultados/<nivel>/`: gráficas de entrenamiento por nivel (éxito, recompensa, métricas de PPO).
- `resultados/resumen_niveles.png`: resumen de todos los niveles.
- `capturas_interfaz/`: capturas de la ventana del agente jugando cada nivel.
- `capturas/`: mosaico de la ruta y figura de lo que ve la red.
- `videos/corrida_interfaz_semilla85_sonido_ligero.mp4`: la corrida completa en la ventana de la exposición, con sonido.
- `videos/corrida_completa_sonido_ligero.mp4`: la misma corrida, solo el juego.
