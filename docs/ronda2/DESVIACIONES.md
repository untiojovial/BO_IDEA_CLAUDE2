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
