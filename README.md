# ¿Robusto a qué? Errores compartidos en la optimización bayesiana de agarres

Paper: [`paper/paper.pdf`](paper/paper.pdf) (en inglés). Autor: Eduardo Pérez González.

**La pregunta.** La optimización bayesiana *unscented* (UBO) de Rubén Martínez Cantín y colaboradores busca agarres que
sigan funcionando aunque el robot no llegue exactamente a donde se le manda. Aquí se pregunta algo previo: ¿sobre *qué*
error hay que promediar? Depende de cómo se relaciona el error de los ensayos con el del despliegue, no solo de su tamaño.

| Caso | Ejemplo | Qué hay que promediar | Qué promedia UBO |
|---|---|---|---|
| *rehearsal* | Ensayos exactos, error al desplegar | Σ | Σ |
| *jitter* | Error nuevo en cada movimiento | nada más | Σ |
| *same* | Una calibración que no se repite | nada | Σ |
| *fresh* | Recalibrar, o pasar lo aprendido a otro robot | 2Σ | Σ |

**El mapa de affordances.** Sin un mapa, ningún número de ensayos revela el error de calibración. Con él, cada agarre
también lo mide, dentro de unos límites que se demuestran.

@@RESULTADOS@@

## Qué no demuestra

- Todo es simulación, con agarres planos desde arriba. **No hay robot real.**
- UBO no se diseñó para errores compartidos. En su caso original es exacto.
- Inferir el error de calibración a partir de agarres no es idea nuestra: véase DebrisBench y el resto de antecedentes en
  [`docs/PRIORIDAD.md`](docs/PRIORIDAD.md). No se han consultado MathSciNet ni zbMATH.
- Nadie ajeno ha revisado el trabajo.

## La puerta de calidad

[`tools/quality_gate.py`](tools/quality_gate.py) se ejecuta con un *hook* de Claude Code al final de cada turno
([`.claude/settings.json`](.claude/settings.json)) y bloquea si el paper dice algo que los datos no sostienen: una
superioridad sin respaldo, un resultado negativo omitido, un número editado a mano, una referencia sin identificador, o
código cambiado después de congelar el protocolo. **No garantiza un Q1**: eso lo deciden editores y revisores. Se revisa o
desactiva con `/hooks`.

## Contenido

| Carpeta | Qué hay |
|---|---|
| `axisforge_bo/` | Copia exacta de los módulos usados de AxisForgeBO, con sus huellas |
| `src/relbo/` | El método, el simulador de agarres y el modelo de affordances |
| `experiments/`, `results/` | Estudios, análisis y todos los datos por semilla |
| `docs/` | [Protocolo congelado](docs/PROTOCOLO.md), [reproducción](docs/REPRODUCIR.md), prioridad y datos de desarrollo |
| `tests/` | Teoría comprobada numéricamente, motor y trampas que la puerta debe detectar |

Licencia: Apache-2.0 para AxisForgeBO (`axisforge_bo/LICENSE`). BayesOpt es AGPL-3.0 y **no** se incluye: se compila aparte.
