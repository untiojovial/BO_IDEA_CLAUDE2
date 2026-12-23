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

**El mapa de affordances.** Sin un mapa, ningún número de ensayos revela el error de calibración, y eso impone una pérdida
mínima. Con él, cada agarre también mide la calibración, dentro de unos límites que se demuestran.

## Resultados

Pérdida media (% del mejor valor) en 23 objetos no vistos, sigma = 10 mm, 30 ensayos, 20 semillas:

| Caso | RE-BO + mapa | UBO | BayesOpt original | Mapa solo, 0 ensayos (†) | Centro del objeto, 0 ensayos (†) |
|---|---|---|---|---|---|
| *rehearsal* | **1,9** | 7,5 | 14,7 | 4,5 | 13,1 |
| *jitter* | 9,2 | 12,4 | 21,7 | **4,5** | 13,1 |
| *same* | **1,7** | 2,4 | 5,3 | 22,8 | 32,1 |
| *fresh* | 7,9 | 26,0 | 29,2 | **4,5** | 13,1 |

(†) Controles que no estaban en el protocolo y se añadieron después. Véase [`docs/DESVIACIONES.md`](docs/DESVIACIONES.md).

- **Dónde pierde menos que UBO:** al recalibrar (*fresh*), con 10 mm (+18,1 puntos, IC 95 % 14,7 a 21,5) y con 15 mm (+29,4). La
  ganancia viene de medir el desplazamiento, no de cambiar la ley de promediado.
- **Dónde no hay diferencia demostrada:** con 5 mm, y con una sola calibración (*same*). En *jitter*, promediar otra vez, como
  hace UBO, resultó favorable con la misma adquisición.
- **El límite más importante:** en *fresh*, usar el mapa sin hacer ningún ensayo no se distingue de RE-BO con 10 mm y lo mejora
  con 15 mm. Solo con 5 mm compensaron los ensayos.

## Qué no demuestra

- Todo es simulación, con agarres planos desde arriba. **No hay robot real.**
- Muchos objetos se agarran bien por el centro, así que el banco de pruebas es fácil en ese aspecto.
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
| `docs/` | [Protocolo congelado](docs/PROTOCOLO.md), [desviaciones](docs/DESVIACIONES.md), [reproducción](docs/REPRODUCIR.md), prioridad, datos de desarrollo y variantes descartadas |
| `tests/` | Teoría comprobada numéricamente, motor y trampas que la puerta debe detectar |

Licencia: Apache-2.0 para AxisForgeBO (`axisforge_bo/LICENSE`). BayesOpt es AGPL-3.0 y **no** se incluye: se compila aparte.
