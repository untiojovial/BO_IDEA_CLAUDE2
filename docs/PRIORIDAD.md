# Auditoría de prioridad

Búsquedas en OpenAlex, arXiv y buscador web (diciembre de 2026). **No se han consultado MathSciNet ni zbMATH.** Que no
aparezca un antecedente no demuestra que no exista.

| Pieza | Antecedente más cercano | Qué queda como aportación |
|---|---|---|
| Promediar sobre el error de despliegue | UBO (Nogueira et al. 2016; Castanheira et al. 2018; Garcia-Barcos y Martinez-Cantin 2021), Oliveira et al. 2019, Fröhlich et al. 2020 | Nada: es suyo. Aquí se pregunta qué ley hay que promediar |
| Error de Berkson y error clásico | Berkson 1950; Burr 1988; Carroll et al. 2007 | Nada: es estadística clásica |
| Procesos gaussianos con error de posición | Cressie y Kornak 2003; Cervone y Pillai 2015 | Ellos predicen el campo; aquí se elige un punto que se visitará con otro error |
| Teorema 1 (ley del error relativo) | No encontrado para optimización | La pregunta y el enunciado. La demostración es elemental, y el paper lo dice |
| Teorema 2 (precio de la ley equivocada) | Herramientas clásicas: variación total y desigualdad de Anderson (1955) | La cota y su lectura para los cuatro casos |
| Inferir el error de calibración agarrando | **DebrisBench** (Xu et al., arXiv 2612.16100, diciembre de 2026): creencia bayesiana sobre el error mano-ojo, actualizada tras cada agarre con la altura de contacto y un mapa de alturas medido; Petrovskaya y Khatib 2011 | La idea general **no es nuestra**. Aquí la señal es solo la recompensa, el mapa es predicho y puede estar mal, y la superficie de recompensa se aprende a la vez |
| Proposición 3 (suelo sin registro) | Es un argumento elemental de equivariancia, añadido después de los experimentos | No se ha hecho una búsqueda específica; se presenta sin reclamar prioridad |
| Teorema 4 (el mapa como registro) | Información de Fisher, RKHS, van Trees (Gill y Levit 1995); la confusión entre discrepancia y calibración es de Kennedy y O'Hagan 2001 | La identificabilidad (sin mapa, imposible; con mapa, acotada) dentro de la optimización bayesiana |
| Posterior atemperada | Grünwald y van Ommen 2017; Miller y Dunson 2018 | Nada: se usa la suya |
| Affordances como prior | Montesano et al. 2008; Osório et al. 2010; Detry et al. 2011; Mur-Labadia et al. 2023; πBO (Hvarfner et al. 2022) | Usar el mapa como media a priori para registrar la sesión, no solo para decir dónde agarrar |
| Localización por contacto | Tac2Pose (Bauzá et al. 2023) y otros con sensores táctiles | Aquí la única señal es el resultado de cada agarre |

Un trabajo de 2026, *Maximally Robust Satisficing Bayesian Optimization* (arXiv 2607.13652), estudia ensayos exactos con
despliegue perturbado. Es el caso *rehearsal* de aquí y se cita. *Doubly Bayesian Optimization* (arXiv 1812.04562)
aparece en los buscadores, pero sus autores lo retiraron y no se ha podido leer.

DebrisBench se encontró tarde, con el protocolo ya congelado: obligó a rebajar la tercera aportación del paper, no los
experimentos. Es de este mismo mes y conviene volver a buscar antes de enviar.

Herrera Seara et al. (XLIII Jornadas de Automática, 2022), del grupo de Martínez-Cantín, se ha leído completo: busca varios
agarres alternativos con BayesOpt y no modela el error de ejecución ni la calibración. Se cita y no afecta a la prioridad.

## Ronda 2: aprender de otros objetos cuánto se equivoca el mapa

| Pieza | Antecedente más cercano | Qué queda como aportación |
|---|---|---|
| Prior de un proceso gaussiano aprendido de otras tareas | HyperBO (Wang et al., JMLR 2024): media y núcleo preentrenados | Nada en la idea general: es suya. Aquí se aplica al error de un mapa de affordances |
| Media de red neuronal y núcleo ajustado a sus residuos | kCMD (Zhu et al., arXiv 2408.02949), para excavar en terrenos nuevos | La idea ya existía. Ellos no modelan error de posición |
| Corregir con un GP una red de agarre ya entrenada | **VG-GP** (Zhang, arXiv 2611.31826, noviembre de 2026): GP sobre descriptores visuales y geométricos, longitudes aprendidas en objetos de origen, y solo contradice a la red si la mejora supera un umbral | Es el más cercano. En su texto no aparece ningún error de posición, de calibración ni de ejecución; elige entre cinco candidatos con un intento por ronda |
| Desajuste entre prior aprendido y realidad en agarre | Antonova et al. 2018 (alternan un núcleo informado y otro que no); Li et al. 2020 (Thompson con prior de Dex-Net y una medida del desajuste) | Aquí la probabilidad de que el mapa no valga se aprende de objetos con mapas fuera de muestra |
| Reutilizar objetos anteriores en BO de agarre | Petit et al. 2020: reducen los límites de búsqueda | Ellos transfieren límites, no un modelo del error |
| Unión de todo lo anterior con el desplazamiento de la sesión | No encontrado | Inferir a la vez el desplazamiento y el error del mapa, con la credibilidad calibrada en objetos de entrenamiento |

Un trabajo fin de máster de la Universidad de Zaragoza (TAZ-TFM-2025-047, optimización bayesiana de agarres con descriptores
DINO) aparece en el buscador, pero **no se ha podido leer**: su repositorio no es accesible desde este entorno. Conviene
mirarlo antes de enviar el paper.
