# Búsqueda de la semilla de la exposición (27 de octubre de 2026)

Herramientas y resultados con los que se encontró la corrida completa de la exposición: la semilla 85 rescata a Peach sin perder vidas. Detalle en `documentacion/decisiones_del_proyecto.md`, sección 5.7.

La semilla 85 gana con el modelo final de 8-4: el checkpoint de 91.8 M pasos de `rutaS500c`, guardado como `modelos/finales/8-4.zip` (SHA256 B286CA45…; respaldo en `modelos/finales/anteriores/8-4_semilla85_91800000.zip`). El checkpoint intermedio de `experimentos/8-4/rutaS500c/` se borró en la limpieza del 3 de noviembre. Con otro modelo de 8-4 la semilla deja de servir.

- `juntarEntradas.py a b`: juega la ruta completa con las semillas a..b (como `corridaCompleta.py --estocastica --dispositivo cpu`) y se detiene al entrar a 8-4. En `entradas/semillaN.pt` guarda las acciones, los cuadros de alineación y el estado del generador de torch; el resumen va a `entradas.jsonl`.
- `probar84.py modelo --paridad 0 [--semillas ...]`: repite cada entrada y sigue solo 8-4 con ese modelo, igual que `corridaCompleta.py`. Los resultados van a `pruebas84<etiqueta>.jsonl`. Una semilla que gane aquí se confirma con `corridaCompleta.py`.
- `evalRuta84.py` y `evalRuta84b.py`: evalúan modelos de 8-4 desde las entradas, con intentos de una vida.
- `exportarEntradas.py`: escribe `demostraciones/8-4/entradasRuta.json` con las semillas 1-150 para el entrenamiento; las 151-200 se reservan para evaluar.
- `calibrar84.py`, `hud84.py`, `evalHud84.py`, `ramDiff.py`, `ramPoke.py` e `inicio84.py`: diagnóstico del primer hoyo de 8-4 en la ruta (fase de cuadros, marcador, RAM).

Los scripts buscan `codigo/` con la ruta absoluta de esta PC.
