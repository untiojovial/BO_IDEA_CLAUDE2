# Protocolo confirmatorio de la ronda 2

La ronda 1 terminó con un control incómodo: agarrar donde dice el mapa, **sin ningún ensayo**, era igual o mejor que
nuestro método cuando el error se renueva (*fresh*) y era grande. Esta ronda prueba un método nuevo, **OF-BO** (*object-frame
Bayesian optimisation*), contra ese mismo control, en objetos que no ha visto nadie.

Se confirma en git, con las huellas de `docs/ronda2/protocol.lock.json`, **antes** de ejecutar nada sobre los objetos de
confirmación. `tools/quality_gate.py` comprueba ese orden y que nada de lo fijado cambie después.

## Pregunta

¿Pierde menos OF-BO tras 30 ensayos que el mapa solo, con **el mismo mapa y la misma información previa**?

## Datos

- *Google Scanned Objects* (Downs et al., 2022), 1030 objetos. Regla geométrica: lado menor ≤ 110 mm y altura ≥ 15 mm (381),
  y sin casi duplicados (237). Sorteo (semilla 20261224): 85 de entrenamiento, 35 de desarrollo y 115 de confirmación.
- Mismo simulador, misma pinza, misma puntuación y misma regla de exclusión que en la ronda 1 (al menos un 2 % del espacio
  con agarre y mejor puntuación ≥ 0,5).
- Los objetos YCB de la ronda 1, incluidos los de confirmación, se usan aquí **solo para entrenar**: ya están gastados.
- Antes de congelar se simulan las tablas de los objetos de confirmación y se cuenta cuántos cumplen la regla. **No** se
  construye ningún mapa ni se ejecuta ningún método sobre ellos.

## Método, y qué se ajustó con qué

| Pieza | Cómo se fija | Con qué objetos |
|---|---|---|
| Redes del mapa (las de la ronda 1) | Entrenamiento | Entrenamiento |
| Mapa *m* y error esperado *s*, con dos expertos: red + forma medida, y solo forma | Regresión sobre predicciones fuera de muestra | Entrenamiento |
| Pesos de los hiperparámetros y de cada experto | EM sobre la evidencia | Entrenamiento |
| Error mínimo del mapa y credibilidad de los datos | Máxima probabilidad del desplazamiento verdadero, con validación cruzada (`calibrate.py`) | Entrenamiento |
| Tamaños numéricos (40 candidatos, 12 hipótesis en la adquisición, 300 en la decisión) | Por tiempo de cálculo, sin comparar rendimiento | – |

## Referencias sin ensayos

- **map**: máximo de la media a priori de OF-BO promediada con Σ. Es exactamente la decisión de OF-BO con cero ensayos, y usa
  la misma información. Es el rival principal porque es **el más fuerte** de los tres en desarrollo.
- **network**: máximo de la red sola promediada, el control de la ronda 1.
- **centre**: el centro del objeto.

## Lo que se probó en desarrollo y no se adoptó

- **Regla prudente**: apartarse del mapa solo si la mejora prevista supera κ desviaciones típicas (κ de 0,25 a 2). En los 68
  objetos de entrenamiento y los casos *fresh* y *jitter* no mejoró a κ = 0. No se usa.
- Un solo experto, sin error mínimo y sin rebajar la credibilidad, en una prueba con 10 objetos de desarrollo y mapas
  provisionales: la posterior del desplazamiento era peor que el prior. De ahí salió `calibrate.py`.

## Estudios (`experiments/round2/run_confirm.sh`)

| Estudio | Casos | σ (mm) | Semillas | Métodos |
|---|---|---|---|---|
| two | fresh, jitter, rehearsal, same | 10 | 5 | referencias, OF-BO |
| sigma | fresh | 5, 15 | 5 | referencias, OF-BO |
| rivals | fresh | 10 | 5 | UBO, UBO + mapa, RE-BO + mapa (ronda 1), BayesOpt original, OF-BO |
| ablation | fresh | 10 | 5 | sin registrar la sesión; sin dudar de la red; con el mismo error en todas partes |
| believed-x0.5, -x2 | fresh | 10 | 5 | OF-BO cree la mitad o el doble de σ |

UBO + mapa y RE-BO + mapa reciben **el mismo mapa combinado** que OF-BO. BayesOpt es la biblioteca original con
`sGaussianProcess`, la mejor de sus dos configuraciones en la ronda 1 en *fresh*.

Cinco semillas bastan: en desarrollo, con 104 objetos, el error típico de la mejora en *fresh* sería 2,45 puntos con 5 semillas
y 2,41 con 10, porque casi toda la variación está entre objetos.

## Resultado y análisis

- Variable: *regret* normalizado de la recomendación tras 30 ensayos, media sobre semillas. Las referencias no hacen
  ensayos, así que su decisión es la misma con 0 y con 30.
- La estadística es **la congelada en la ronda 1** (`tools/stats.py`, sin tocar): unidad estadística el objeto, intervalo del
  95 % por *bootstrap* sobre objetos, prueba unilateral por cambio de signo y Holm dentro de cada familia. «Superior» exige
  intervalo por encima de cero **y** p corregida < 0,05.
- Las 17 hipótesis están en `docs/ronda2/claims.frozen.json`. Se informa de todas, salgan como salgan.
- Se publican todas las semillas. No se añaden semillas ni objetos, no se cambia el método y **no se analiza ningún estudio
  hasta que hayan terminado todos**. Esto último falló en la ronda 1.
- Descriptivo, sin hipótesis: cuántos objetos ganan o pierden más de 1 punto, la peor pérdida, y si la mejora que el método
  promete coincide con la que consigue.

## Hipótesis

| Familia | Ids | Pregunta |
|---|---|---|
| beyond-map | O1 fresh, O2 jitter, O3 rehearsal, O4 same | **Principal.** ¿Superan 30 ensayos al mismo mapa sin ensayos? |
| references | O5 red sola, O6 centro | ¿Y a las otras dos decisiones sin ensayos? |
| size-of-the-error | Q1 5 mm, Q2 15 mm | ¿Depende del tamaño del error? |
| rivals | V1 UBO, V2 UBO + mapa, V3 RE-BO + mapa, V4 BayesOpt | ¿Y a los métodos con ensayos? |
| ablation | K1 sin registro, K2 sin dudar de la red, K3 error uniforme | ¿Qué pieza lo consigue? |
| believed | W1 ×0,5, W2 ×2 | ¿Aguanta si se conoce mal σ? |

La hipótesis que decide si esta ronda cumple su objetivo es **O1**: es el caso en el que falló la ronda 1.

**Lo que esperamos, por los datos de desarrollo:**

28 objetos de desarrollo, 2 o 3 semillas; puntos que OF-BO pierde de menos que el rival, con intervalo del 95 %.

| Comparación | Desarrollo | Qué esperamos |
|---|---|---|
| Mapa solo, *fresh* (O1) | +12,5 [+4,4; +22,3] | Ventaja |
| Mapa solo, *jitter*, *rehearsal*, *same* (O2–O4) | +12,7; +16,2; +32,3 | Ventaja |
| Mapa solo, 5 y 15 mm (Q1, Q2) | +19,3; +8,5 | Ventaja, menor cuanto mayor es el error |
| UBO, UBO + mapa, BayesOpt (V1, V2, V4) | +13,3; +7,8; +21,5 | Ventaja |
| RE-BO + mapa, nuestra ronda 1 (V3) | +1,5 [−1,3; +4,5] | **Probablemente no concluyente**: con el mapa nuevo, el método anterior también supera al mapa solo |
| Piezas (K1–K3) | +3,1; +3,9; +3,4 | Efectos pequeños; alguno puede no ser concluyente |
| σ mal conocida (W1, W2) | +13,5; +9,5 | Ventaja, menor si se cree el doble |

El promedio lo mueven los objetos en los que el mapa falla. Donde el mapa ya acierta no hay nada que ganar, y en
desarrollo los ensayos empeoraron la decisión en alrededor de uno de cada cinco objetos.
