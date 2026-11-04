# Inventario de lo que costó entrenar (antes de la limpieza del 3 de noviembre)

Antes de borrar los checkpoints intermedios se dejó registro de todo lo que había. El detalle archivo por archivo (carpeta, nombre, tamaño y pasos) está en `inventario_checkpoints.csv`.

## Checkpoints guardados

Se guardaron 2105 checkpoints de modelos PPO, de ~20 MB cada uno: **41 GB en total**, sin contar los 8 modelos finales (240 MB), que se conservan.

| Carpeta | Checkpoints | Tamaño | Pasos (del primero al último) | Corridas |
|---|---|---|---|---|
| `modelos/1-1` | 5 | 0.1 GB | 0.5 a 1.5 M | 1 |
| `modelos/1-2` | 144 | 2.8 GB | 0.3 a 30.0 M | varias continuaciones |
| `modelos/4-1` | 81 | 1.6 GB | 0.5 a 14.0 M | varias continuaciones |
| `modelos/4-2` | 304 | 5.9 GB | 0.3 a 47.5 M | varias continuaciones |
| `modelos/8-1` | 248 | 4.8 GB | 0.3 a 56.8 M | varias continuaciones |
| `modelos/8-2` | 194 | 3.8 GB | 0.3 a 37.5 M | varias continuaciones |
| `modelos/8-3` | 189 | 3.7 GB | 0.3 a 36.0 M | varias continuaciones |
| `modelos/8-4` | 380 | 7.4 GB | 0.3 a 91.0 M | corrida principal |
| `modelos` (sueltos) | 16 | 0.3 GB | | modelos de arranque y pruebas |
| `experimentos/1-1` | 37 | 0.7 GB | 0.3 a 3.0 M | 3 (ablación de épocas) |
| `experimentos/4-2` | 57 | 1.1 GB | 26.3 a 44.5 M | 3 variantes |
| `experimentos/8-4` | 450 | 8.7 GB | 37.8 a 94.3 M | 28 variantes y corridas paralelas |
| **Total** | **2105** | **41.0 GB** | | |

8-4 solo, entre la corrida principal y sus 28 variantes, se llevó 830 checkpoints y 16 GB: el 40% de todo el disco de modelos, para un nivel que gana 9% de las veces aislado.

## Disco del proyecto antes de la limpieza

| Carpeta | Tamaño |
|---|---|
| `modelos/` | 31.3 GB |
| `experimentos/` | 10.8 GB |
| `.venv` (PyTorch con CUDA) | 4.9 GB |
| `videos/` | 0.4 GB |
| `registros/` | 66 MB |
| Total | ~47 GB |

## Por qué se guardaba tanto

La política oscila entre checkpoints cercanos: en 8-2, tres checkpoints seguidos dieron 40%, 81% y 46% en evaluaciones independientes. Por eso se guardó un checkpoint cada 100-300 mil pasos y el modelo final se eligió evaluando varios. Una vez elegidos los finales y grabada la corrida de la exposición, los intermedios ya no aportan nada que no esté en las bitácoras (`historial.json`, TensorBoard y registros), que sí se conservan.

## Qué se conservó

- `modelos/finales/`: los 8 modelos de la exposición, más `anteriores/` (el 8-4 de la semilla 22 y versiones previas de 4-2 y 8-3).
- Los últimos checkpoints de las corridas de 8-4 con arranques desde la ruta (`pasos_94300008.zip`), por si se quiere seguir entrenando.
- Las bitácoras de cada corrida (`historial.json`, `configuracion.json`, eventos de TensorBoard), con las que se generan las gráficas.
- `experimentos/8-4/busquedaSemillas/`: la búsqueda de la semilla de la exposición.
- Los videos de la exposición y de respaldo.
