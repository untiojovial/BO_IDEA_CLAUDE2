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

### Ronda 2: contra el mapa solo, en 104 objetos nuevos

El método nuevo, **OF-BO**, aprende de otros objetos *dónde y cuánto se equivoca un mapa*, e infiere a la vez ese error y el
desplazamiento de la sesión. Su decisión sin ensayos es la del mapa, así que la diferencia es exactamente lo que valen los ensayos.
Protocolo nuevo, congelado antes de tocar los objetos (*Google Scanned Objects*). Pérdida media (%), sigma = 10 mm:

| Caso | Mapa solo, 0 ensayos | OF-BO, 30 ensayos | Ventaja, puntos (IC 95 %) |
|---|---|---|---|
| *fresh* | 21,1 | **9,1** | +12,0 [7,3; 16,6] |
| *jitter* | 21,1 | **9,1** | +12,0 [7,3; 16,7] |
| *rehearsal* | 21,1 | **4,8** | +16,3 [11,0; 21,7] |
| *same* | 41,7 | **4,7** | +37,0 [23,3; 50,8] |

- **Toda la ganancia viene de los mapas malos.** En los 57 objetos cuyo mapa ya perdía menos de un 5 %, los ensayos no aportan
  nada (−0,3). En los otros 47 ahorran 26,8 puntos. Son un seguro contra un mapa malo, no una forma de afinar uno bueno.
- **También pierde menos** que UBO, UBO con el mismo mapa, BayesOpt y nuestro método de la ronda 1 (+4,6 [1,8; 7,4]).
- **Parte del salto no es del método**: con el mapa nuevo, el método de la ronda 1 también queda por debajo del mapa solo, y estos
  objetos son más difíciles para el mapa que los YCB.
- **No se demuestra qué pieza lo consigue**, ni que la ventaja se mantenga si se cree la mitad del error real. Los indicios son
  favorables, pero no pasan el análisis estricto.
- Hubo un defecto de diseño: los objetos compartían los desplazamientos de las sesiones. Se corrigió con un análisis más estricto
  que solo podía retirar afirmaciones, y retiró tres. Una comprobación con 520 desplazamientos distintos no retiró ninguna más: la
  ventaja en *fresh* fue de +12,7 [8,4; 17,3]. Véase [`docs/ronda2/DESVIACIONES.md`](docs/ronda2/DESVIACIONES.md).

### Ronda 1: contra UBO, en 23 objetos YCB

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
- **El límite que motivó la ronda 2:** en *fresh*, usar el mapa sin hacer ningún ensayo no se distinguía de RE-BO con 10 mm y lo
  mejoraba con 15 mm.

## Qué no demuestra

- Todo es simulación, con agarres planos desde arriba. **No hay robot real.**
- Los objetos de entrenamiento y de prueba de la ronda 2 comparten colección y simulador. Con otro simulador, otra pinza o una
  escena real habría que volver a aprender cómo falla el mapa.
- Muchos objetos YCB se agarran bien por el centro, así que la ronda 1 era fácil en ese aspecto.
- UBO no se diseñó para errores compartidos. En su caso original es exacto.
- Inferir el error de calibración a partir de agarres no es idea nuestra: véase DebrisBench y el resto de antecedentes en
  [`docs/PRIORIDAD.md`](docs/PRIORIDAD.md). No se han consultado MathSciNet ni zbMATH.
- Nadie ajeno ha revisado el trabajo.

## Antes de enviarlo a una revista

- **No hay robot disponible**, y el paper lo dice en el resumen y en las limitaciones. Conviene una revista que admita trabajo teórico
  y computacional: *Robotics and Autonomous Systems* lo incluye en su
  [alcance](https://shop.elsevier.com/journals/robotics-and-autonomous-systems/0921-8890). Falta comprobar su guía para autores y su
  cuartil. *Robotics and Automation Letters* [limita a seis páginas, más dos de pago, y exige
  anonimato](https://ieee-ras.org/publications/ra-l/information-for-authors-ra-l); este paper tiene 12 y lleva el nombre del autor.
- **Prueba pendiente que no necesita robot:** examinar OF-BO, sin reentrenarlo, con otra física (rozamiento, peso, pinza). Ahora aprende
  y se examina en el mismo simulador.
- **Que lo lea alguien ajeno** que conozca la optimización bayesiana de agarres.
- **Leer TAZ-TFM-2025-047** (Universidad de Zaragoza), que no se pudo consultar, y buscar en MathSciNet y zbMATH.
- **Declarar el uso de IA** según las normas de la revista: el código, los experimentos y el texto se han hecho con Claude Code.

## La puerta de calidad

[`tools/quality_gate.py`](tools/quality_gate.py) se ejecuta con un *hook* de Claude Code al final de cada turno
([`.claude/settings.json`](.claude/settings.json)) y bloquea si el paper dice algo que los datos no sostienen: una
superioridad sin respaldo, un resultado negativo omitido, un número editado a mano, una referencia sin identificador, o
código cambiado después de congelar el protocolo. Para llamar «superior» a algo exige los dos análisis, el congelado y el estricto. **No garantiza un Q1**: eso lo deciden editores y revisores. Se revisa o
desactiva con `/hooks`.

## Contenido

| Carpeta | Qué hay |
|---|---|
| `axisforge_bo/` | Copia exacta de los módulos usados de AxisForgeBO, con sus huellas |
| `src/relbo/` | Ronda 1: RE-BO, el simulador de agarres y el modelo de affordances |
| `src/relbo2/` | Ronda 2: OF-BO y el modelo del error de los mapas |
| `experiments/`, `results/` | Estudios, análisis y todos los datos por semilla |
| `paper/` | El paper en PDF, sus fuentes LaTeX y las figuras |
| `docs/` | Protocolos congelados ([1](docs/PROTOCOLO.md), [2](docs/ronda2/PROTOCOLO.md)), desviaciones ([1](docs/DESVIACIONES.md), [2](docs/ronda2/DESVIACIONES.md)), [reproducción](docs/REPRODUCIR.md), prioridad, datos de desarrollo y variantes descartadas |
| `tests/` | Teoría comprobada numéricamente, motor y trampas que la puerta debe detectar |

Licencia: Apache-2.0 para AxisForgeBO (`axisforge_bo/LICENSE`). BayesOpt es AGPL-3.0 y **no** se incluye: se compila aparte.
