🌐 [English](README.md) | **Español**

# Super MarI/O NES

Agente de aprendizaje por refuerzo profundo que termina **Super Mario Bros (NES)** jugando directamente desde la imagen. Utiliza **PPO (Proximal Policy Optimization)** con una red neuronal convolucional (CNN), entrenando un modelo especializado por nivel siguiendo la ruta con *warps*:

`1-1` → `1-2` *(warp)* → `4-1` → `4-2` *(enredadera)* → `8-1` → `8-2` → `8-3` → `8-4`

Con la **semilla 85**, el agente completa la *run* entera y rescata a la Princesa Peach sin perder una sola vida.

> Proyecto integrador de la materia *Introducción al Aprendizaje Profundo* (FCFM-UANL). El nombre es un homenaje a *MarI/O* de SethBling (2015), que usó neuroevolución; aquí se utiliza aprendizaje por refuerzo profundo.

---

## Inicio rápido

Instala las dependencias y abre el menú interactivo:

```bash
pip install -r requirements.txt
python main.py
```

También puedes ejecutar acciones específicas directamente desde la terminal:

```bash
python main.py evolucion     # Evolución de la red del 1-1 desde sin entrenar hasta la final
python main.py campeon       # Run completa sin perder vidas en la semilla 85
python main.py nivel 4-2     # Ejecutar un nivel específico
python main.py entrenar 1-1  # Entrenar el modelo de un nivel
python main.py evaluar 8-1   # Evaluar el modelo de un nivel
```

Para instrucciones detalladas de instalación y entorno, consulta [`LEEME_AUDITORIA.md`](LEEME_AUDITORIA.md).

---

## Interfaz de visualización y telemetría en vivo

`codigo/presentacion.py` abre una ventana en `tkinter` (**Super MarI/O NES**) con:

- **Juego a 60 FPS y control de NES:** Muestra la partida en tiempo real junto con un control de NES que ilumina los botones que presiona el agente.
- **Visión y decisión de la red:** Muestra exactamente la entrada preprocesada que ve la CNN y las probabilidades de cada acción en tiempo real.
- **Paneles de estado y métricas:** Nivel, vidas, tiempo, estado, decisiones totales, tiempo de juego, saltos, confianza (probabilidad máxima), acción más usada (%), pasos de entrenamiento (millones) y tasa de éxito del nivel.
- **Sonido sintetizado en vivo:** `codigo/sonido.py` lee los búferes de sonido de la RAM de la NES y sintetiza efectos propios con ondas cuadradas (sin audio de Nintendo). Al pasar `--video`, la pista se mezcla en el video resultante con `ffmpeg`.

---

## Resultados de evaluación

Tasa de éxito en **96 partidas de evaluación** por nivel:

| Nivel | Tasa de éxito |
| :---: | :---: |
| `1-1` | **96%** |
| `1-2` | **96%** |
| `4-1` | **84%** |
| `4-2` | **77%** |
| `8-1` | **73%** |
| `8-2` | **85%** |
| `8-3` | **69%** |
| `8-4` | **9%** |

---

## Estructura del repositorio y documentación

- `main.py` — Menú interactivo y punto de entrada
- `codigo/` — Agente, entrenamiento, evaluación, interfaz (`presentacion.py`) y sonido (`sonido.py`)
- [`LEEME_AUDITORIA.md`](LEEME_AUDITORIA.md) — Guía de instalación y ejecución
- [`documentacion/hallazgos.md`](documentacion/hallazgos.md) — Resultados y aprendizajes
- [`documentacion/decisiones_del_proyecto.md`](documentacion/decisiones_del_proyecto.md) — Registro de decisiones del proyecto
- [`CLAUDE.md`](CLAUDE.md) — Convenciones y notas de herramientas

> **Nota:** Los pesos de los modelos entrenados (incluidos los 8 finales), la mayoría de los experimentos y los videos grabados no se incluyen en el repositorio por su tamaño.