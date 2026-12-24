# Ronda 2: lo que se apartó del protocolo congelado

El protocolo se congeló en el commit `31d5037`. Los cinco estudios se ejecutaron enteros con el código congelado, y los datos
completos se subieron (24 de diciembre de 2026, 11:06 UTC) antes de analizarlos por primera vez.

## 1. Las sesiones comparten desplazamiento entre objetos

**El defecto.** `Episode` sortea el desplazamiento de la sesión solo con la semilla. Por tanto, los 104 objetos comparten los
mismos 5 desplazamientos; en desarrollo compartían 2 o 3, y en la ronda 1, 20. La estadística congelada remuestrea objetos,
así que sus intervalos están condicionados a esos pocos desplazamientos y pueden ser demasiado estrechos. La frase del
protocolo «cinco semillas bastan» se basaba en un cálculo que suponía desplazamientos independientes, y **era incorrecta**.

**Cómo se vio.** Al analizar los datos, UBO perdía 35 % en confirmación y 21 % en desarrollo, con el mapa igual en ambos. Por
semilla, UBO pierde 14, 21, 46, 44 y 49 %: los desplazamientos de las semillas 2, 3 y 4 son mucho mayores.

**Corrección.** `tools/crossed.py` repite cada comparación con objetos **y** semillas aleatorios (varianza sumada en las dos
direcciones, grados de libertad de Satterthwaite, Holm por familia). Se aplica a las dos rondas. Como se decidió después de ver
los resultados, **solo puede retirar afirmaciones**: el paper llama «superior» a lo que lo es en los dos análisis.

- Ronda 1: ningún veredicto cambia.
- Ronda 2: dejan de ser concluyentes **K1** (sin registro), **K3** (mismo error en todas partes) y **W1** (creer la mitad de σ).

## 2. Comprobación con un desplazamiento distinto en cada sesión

Con 5 desplazamientos, el tamaño de algunas diferencias (sobre todo V1, V2 y K1) queda muy impreciso.
`experiments/round2/run_independent.sh` repite O4, O1, V1–V4, K1, K3, W1 y W2 con el mismo código congelado y semillas nuevas, distintas en
cada objeto: 520 desplazamientos en lugar de 5. El protocolo decía que no se añadirían semillas; esto se aparta de él.

**Regla, escrita antes de ejecutarla:**

- Los datos nuevos no se mezclan con los confirmatorios. Se analizan aparte, con la estadística congelada.
- Una afirmación «superior» se retira si su intervalo en esta comprobación no queda por encima de cero.
- Ninguna afirmación se recupera ni se añade por esta comprobación, salga como salga. K1, K3 y W1 seguirán como no concluyentes,
  y sus valores nuevos se darán como exploratorios.

**Resultado** (24 de diciembre de 2026, 11:55 UTC; 2.600 ejecuciones, 520 desplazamientos). **No se retira ninguna afirmación.**
Puntos a favor de OF-BO, con intervalo del 95 % sobre objetos:

| Id | Rival | Estudio congelado, análisis estricto | Desplazamientos propios | Veredicto en el paper |
|---|---|---|---|---|
| O1 | Mapa solo, *fresh* | +12,0 [+7,3; +16,6] | +12,7 [+8,4; +17,3] | superior |
| O4 | Mapa solo, *same* | +37,0 [+23,3; +50,8] | +33,5 [+28,4; +38,9] | superior |
| V1 | UBO | +25,9 [+7,9; +43,8] | +21,0 [+17,8; +24,5] | superior |
| V2 | UBO + mapa | +21,5 [+5,5; +37,4] | +18,1 [+15,2; +21,1] | superior |
| V3 | RE-BO + mapa (ronda 1) | +4,6 [+1,8; +7,4] | +5,1 [+3,1; +7,3] | superior |
| V4 | BayesOpt | +29,3 [+17,1; +41,4] | +28,9 [+25,2; +32,9] | superior |
| W2 | Mapa solo, creyendo 2σ | +6,9 [+3,1; +10,7] | +6,8 [+3,7; +10,4] | superior |
| K1 | Sin registro | +15,1 [+1,6; +28,6], p = 0,053 | +11,5 [+9,1; +14,1] | no concluyente |
| K3 | Mismo error en todas partes | +2,1 [+0,0; +4,1], p = 0,053 | +2,0 [+1,0; +3,1] | no concluyente |
| W1 | Mapa solo, creyendo σ/2 | +5,5 [−2,8; +13,9] | +7,9 [+3,4; +12,9] | no concluyente |

K1, K3 y W1 salen favorables aquí, pero la regla impide recuperarlas. Confirmarlas exigiría objetos nuevos y otro protocolo.
