# Desviaciones del protocolo congelado

El protocolo se congeló en el commit `1854a66`. Aquí consta todo lo que se apartó de él.

## 1. Los resultados del estudio principal se miraron antes de acabar los demás

El 23 de diciembre de 2026, al terminar el estudio principal, se juzgaron sus hipótesis con la estadística congelada. Los
estudios de ablación, acoplamiento, sigma y especificación errónea aún no habían acabado.

## 2. Control añadido después: el mapa solo, sin ensayos

No estaba en el protocolo y debería haber estado. Consiste en suavizar el mapa de affordances con la covarianza del error y
agarrar en su máximo, sin ningún ensayo. Pérdida media (%), 23 objetos de confirmación, 20 semillas, sigma = 10 mm:

| Escenario | Mapa solo | RE-BO + mapa | UBO | Ventaja de RE-BO + mapa sobre el mapa solo, puntos (IC 95 %) |
|---|---|---|---|---|
| rehearsal | 4,5 | 1,9 | 7,5 | +2,7 [−0,3, +7,0] |
| jitter | 4,5 | 9,2 | 12,4 | **−4,7 [−8,1, −0,5]** |
| same | 22,8 | 1,7 | 2,4 | +21,0 [+13,6, +28,7] |
| fresh | 4,5 | 7,9 | 26,0 | −3,4 [−7,0, +0,2] |

**Consecuencia.** En *fresh*, donde está la hipótesis principal frente a UBO, 30 ensayos con RE-BO no mejoran de forma
demostrable a no hacer ninguno, y la estimación apunta en contra. La ventaja sobre UBO es real, pero buena parte puede
venir de tener un buen mapa. El paper debe decirlo junto a la afirmación principal, también en el resumen.

El mismo control con los estudios de sigma, ya completos, en *fresh*: a 5 mm los ensayos compensan (+5,4 [+0,6, +11,7]) y a
15 mm el mapa solo es mejor que RE-BO (−6,9 [−9,9, −4,3]).

**Segundo control: ir al centro del objeto**, sin ensayos ni mapa. En *fresh* a 10 mm pierde un 13,1 %, la mitad que UBO, y en
15 de los 23 objetos iguala o mejora al mapa. El banco de pruebas es, en ese sentido, fácil.

**Suelo sin registro.** También se añadió después la proposición del suelo y su cálculo exacto por objeto (15,2 % a 10 mm).

Se reproduce con `experiments/map_alone.py`; salida en `results/exploratory/`.

## 3. Interrupción de los estudios y variantes probadas sobre los objetos de confirmación

Al ver el control anterior se detuvo la cadena de estudios (al empezar el de ablación) y se probaron variantes del método en
*fresh*, sigma = 10 mm, semillas 100 a 102, sobre los 8 objetos de desarrollo **y los 23 de confirmación**. Fueron tres
tandas y **seis variantes nuevas**: dos que confían siempre en el mapa (con dos desviaciones), dos con un error del mapa sin
estructura espacial, y dos con pesos de los hiperparámetros ajustados por EM. Ese ajuste usó también los objetos de
confirmación. La configuración congelada se repitió con las mismas semillas como referencia.

Pérdida media (%) a los 30 ensayos. El nombre es confianza_temple_desviación:

| Variante | Desarrollo | Confirmación |
|---|---|---|
| Mapa solo | 27,6 | 4,5 |
| `t015_0.4_0.25` (la congelada) | 12,8 | 10,1 |
| `t1_0.4_0.25` | 14,1 | 8,4 |
| `t1_0.4_0.15` | 15,7 | 6,9 |
| `t015_0.4_0.25_w` | 13,2 | 10,7 |
| `t1_1.0_0.25_w` | 22,0 | 7,7 |
| EM, temple 0,4 | 15,2 | 8,9 |
| EM, temple 1,0 | 10,2 | 8,1 |

La primera tanda se cortó por tiempo: 54 de 69 episodios de confirmación, así que sus filas no son comparables al detalle
con las demás.

**No se adopta ninguna.** Ninguna alcanza al mapa solo en los objetos de confirmación, y elegir una por estos números sería
ajustar el método a los datos que deben juzgarlo. El método del paper es el congelado. Los estudios se reanudaron con el
mismo código, y las celdas ya terminadas se conservaron. Una segunda versión del método exigiría objetos nuevos y otro
protocolo.

Datos y código de las variantes: `docs/exploratorio/`.

## 4. Sesiones compartidas entre objetos (descubierto en la ronda 2)

Los 23 objetos comparten los mismos 20 desplazamientos de sesión, y los intervalos congelados no lo tienen en cuenta. Se han
repetido las 32 comparaciones con objetos y sesiones aleatorios (`tools/crossed.py`): los intervalos se ensanchan y **ningún
veredicto cambia**. Detalles en [`ronda2/DESVIACIONES.md`](ronda2/DESVIACIONES.md).
