# Protocolo confirmatorio

Se confirma en git, con las huellas de `docs/protocol.lock.json`, **antes** de ejecutar nada sobre los objetos de
confirmación. `tools/quality_gate.py` comprueba ese orden y que nada de lo fijado cambie después.

## Preguntas

1. Si el error de ejecución es compartido por la sesión, ¿pierde menos RE-BO que UBO, con y sin mapa de affordances?
2. ¿Cuánto se debe a la ley del error, cuánto al registro y cuánto a la adquisición?
3. ¿Dónde **no** ayuda?

## Datos

- 42 objetos YCB; sorteo previo (semilla 20261223): 14 de desarrollo y 28 de confirmación.
- Exclusión por regla fijada de antemano (`usable` en `experiments/build_maps.py`): menos del 2 % del espacio con
  agarre, o mejor puntuación menor que 0,5. Quedan 8 y 23.
- Antes de congelar se simularon las tablas de los 42 objetos y se contó cuántos cumplen la regla. **No** se ha ejecutado
  ningún optimizador, ni se ha construido ningún mapa, sobre los de confirmación.
- Mapas: redes entrenadas solo con los objetos de desarrollo.

## Decisiones tomadas en desarrollo

| Decisión | Valor | Motivo |
|---|---|---|
| Ruido principal | σ = 10 mm (sensibilidad: 5 y 15) | Entre los errores de calibración publicados (3 a 43 mm) |
| Presupuesto | 5 ensayos aleatorios + 25 | El de los artículos de UBO es del mismo orden |
| Exponente α de la posterior de *b* | 0,4 | Máximo de la puntuación logarítmica del desplazamiento verdadero (384 posteriores, σ = 5 y 10 mm); con α = 1 era peor que el prior a 5 mm |
| BayesOpt | Dos configuraciones, `sGaussianProcess` y `sGaussianProcessML`, ambas con `L_EMPIRICAL`, ruido 1e-2 y entradas continuas | Las dos mejores de cinco en tres objetos. La segunda falla numéricamente cuando los primeros ensayos son todos cero; se reinicia con otra semilla (hasta 40 veces) **sin cobrarle** los ensayos perdidos, lo que la favorece; si aun así falla, responde la primera configuración y se anota |
| Repetición de comandos | EI y UEI no repiten; KG solo puede repetir en *jitter* | Sin ruido, UEI se queda pidiendo el mismo punto; prohibirlo **favorece** a UBO |

## Estudios (`experiments/run_confirm.sh`)

| Estudio | Casos | σ (mm) | Semillas |
|---|---|---|---|
| main | rehearsal, jitter, same, fresh | 10 | 20 |
| sigma | same, fresh | 5, 15 | 10 |
| coupling | ρ = 0; 0,25; 0,5; 0,75; 1 | 10 | 10 |
| ablation | same, fresh; α = 1 y sin registro | 10 | 10 |
| misspecified-x0.5, -x2 | el método cree la mitad o el doble de σ | 10 | 10 |
| misspecified-rho | el método cree ρ = 1/2 cuando es 0 o 1 | 10 | 10 |

## Resultado y análisis (`tools/stats.py`)

- Variable: *regret* normalizado de la recomendación tras 30 ensayos, media sobre semillas.
- Unidad estadística: el objeto. Intervalo del 95 % por *bootstrap* sobre objetos y prueba unilateral por cambio de signo.
- Holm dentro de cada familia. «Superior» exige intervalo por encima de cero **y** p corregida < 0,05. «Inferior», intervalo
  por debajo de cero. Lo demás es «no concluyente».
- Las hipótesis están en `docs/claims.frozen.json`. Se informa de todas, salgan como salgan.
- Se publican todas las semillas. No se añaden semillas ni objetos después de ver los resultados.

## Hipótesis

Familia primaria (σ = 10 mm). `REBO+map` es el método completo.

| Id | Caso | Rival | Qué aísla |
|---|---|---|---|
| P1 | fresh | UBO | El método publicado |
| P2 | fresh | UBO + mapa | Que la ventaja no sea solo tener el mapa |
| P3 | fresh | UBO + mapa con nuestra adquisición | Solo la ley del error y el registro |
| P4 | fresh | RE-BO + mapa sin registro | Solo el registro |
| P5 | same | UBO | El otro caso con error compartido |
| P6, P7 | fresh | BayesOpt original, dos configuraciones | La librería de referencia |

Familias secundarias: `law` (la ley sola, con la misma adquisición), `rule` (los mismos ensayos de BayesOpt, distinta regla
de recomendación), `acquisition`, `sigma-5mm`, `sigma-15mm`, `tempering` y `misspecified`.

**Lo que esperamos, por los datos de desarrollo** (8 objetos, 2 a 4 semillas): ventaja clara en *fresh*, creciente con σ;
pequeña o nula en *same*, porque la mayoría de los objetos tiene mesetas; ninguna en *jitter*; y que la ley sola, sin mapa,
apenas cambie nada en *fresh*, como predice el Teorema 2 (variación total de 0,25 en dos dimensiones).
