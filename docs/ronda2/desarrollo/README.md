# Datos de desarrollo de la ronda 2

Con estos datos se tomaron decisiones, así que **no son una prueba del método**. La prueba está en `results/round2/`. Se publican
para que se pueda comprobar de dónde salen las cifras de «desarrollo» del [protocolo](../PROTOCOLO.md).

`python resumen.py` calcula todas las comparaciones con el mapa solo.

| Fichero | Objetos | Contenido |
|---|---|---|
| `mapa.jsonl` | 28 de desarrollo | Los cuatro casos a 10 mm, 3 semillas |
| `sigma.jsonl` | 28 | *fresh* a 5 y 15 mm, 2 semillas |
| `rivales.jsonl`, `ablacion.jsonl` | 28 | *fresh* a 10 mm, 2 semillas |
| `sigma_mitad.jsonl`, `sigma_doble.jsonl` | 28 | El método cree la mitad o el doble de σ, 2 semillas |
| `prudencia.jsonl` | 68 de entrenamiento | Regla prudente, que no se adoptó, 1 semilla |

**Regla prudente:** apartarse del mapa solo si la mejora prevista supera κ desviaciones típicas. `R` guarda la pérdida para κ = 0; 0,25;
0,5; 0,75; 1; 1,5 y 2. No mejoró a κ = 0, se quitó del método, y su código no se conserva en el repositorio.

Los intervalos comparten el defecto descrito en [`DESVIACIONES.md`](../DESVIACIONES.md): los objetos usan las mismas 1, 2 o 3 sesiones,
así que son demasiado estrechos.
