🌐 **English** | [Español](README.es.md)

# Super MarI/O NES

Deep Reinforcement Learning agent that beats **Super Mario Bros (NES)** playing directly from raw pixel input. It uses **PPO (Proximal Policy Optimization)** with a Convolutional Neural Network (CNN), training one specialized model per level along the speedrun warp route:

`1-1` → `1-2` *(warp)* → `4-1` → `4-2` *(vine)* → `8-1` → `8-2` → `8-3` → `8-4`

On **seed 85**, the agent completes the full run and rescues Princess Peach without losing a single life.

> Built as the final project for *Introduction to Deep Learning* (FCFM-UANL). The name is a tribute to SethBling's *MarI/O* (2015), which used neuroevolution; this project uses deep reinforcement learning instead.

---

## Quick Start

Install dependencies and launch the interactive menu:

```bash
pip install -r requirements.txt
python main.py
```

You can also run specific modes directly from the CLI:

```bash
python main.py evolucion     # Watch the 1-1 agent evolve from untrained to final
python main.py campeon       # Full deathless run on seed 85
python main.py nivel 4-2     # Run a specific level
python main.py entrenar 1-1  # Train a level model
python main.py evaluar 8-1   # Evaluate a level model
```

For detailed setup and environment instructions, see [`LEEME_AUDITORIA.md`](LEEME_AUDITORIA.md).

---

## Live Visualization & Telemetry UI

`codigo/presentacion.py` launches a custom `tkinter` dashboard (**Super MarI/O NES**) featuring:

- **60 FPS Gameplay & NES Controller Overlay:** Displays the live game alongside an NES controller highlighting the buttons pressed by the agent.
- **Network Vision & Policy:** Shows the exact preprocessed input seen by the CNN and the real-time action probability distribution.
- **State & Metrics Panels:** Level, lives, timer, status, total decisions, play time, jumps, confidence (max probability), most-used action (%), training steps (millions), and level success rate.
- **Synthesized Live Audio:** `codigo/sonido.py` reads the NES RAM sound buffers and synthesizes custom square-wave sound effects (no copyrighted Nintendo audio). Passing `--video` mixes the audio track into the output video via `ffmpeg`.

---

## Evaluation Results

Success rate across **96 evaluation runs** per level:

| Level | Success Rate |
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

## Repository Structure & Documentation

- `main.py` — Interactive CLI and entry point
- `codigo/` — Agent, training, evaluation, UI (`presentacion.py`), and audio (`sonido.py`)
- [`LEEME_AUDITORIA.md`](LEEME_AUDITORIA.md) — Setup and execution guide
- [`documentacion/hallazgos.md`](documentacion/hallazgos.md) — Results and key findings
- [`documentacion/decisiones_del_proyecto.md`](documentacion/decisiones_del_proyecto.md) — Project decisions log
- [`CLAUDE.md`](CLAUDE.md) — Conventions and tooling notes

> **Note:** Trained model weights (including the 8 final models), most experiment logs, and recorded videos are excluded from version control due to file size.