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
| Todo lo demás | (pendiente: se rellena antes de congelar) | Desarrollo |

## Referencias sin ensayos

- **map**: máximo de la media a priori de OF-BO promediada con Σ. Es exactamente la decisión de OF-BO con cero ensayos, y usa
  la misma información. Es el rival principal porque es **el más fuerte** de los tres en desarrollo.
- **network**: máximo de la red sola promediada, el control de la ronda 1.
- **centre**: el centro del objeto.

(Borrador. Faltan estudios, hipótesis y resultados de desarrollo; el protocolo no está congelado todavía.)
