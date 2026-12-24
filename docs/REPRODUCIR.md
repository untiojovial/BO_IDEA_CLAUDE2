# Cómo reproducir

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                     # teoría y motor
python3 tools/quality_gate.py                           # control de calidad completo
```

## Datos

`data/banks/` y `data/maps/` están en el repositorio. Para regenerarlos (unos 25 minutos con 4 núcleos; descarga las
mallas YCB de `ycb-benchmarks.s3.amazonaws.com`):

```bash
for k in 0 1 2 3; do .venv/bin/python experiments/build_banks.py $k 4 data/banks data/cache & done; wait
for k in 0 1 2 3; do .venv/bin/python experiments/build_maps.py heights $k 4 & done; wait
for k in 0 1 2 3; do .venv/bin/python experiments/build_maps.py loo $k 4 & done; wait
.venv/bin/python experiments/build_maps.py confirm
```

## BayesOpt original (rival externo)

BayesOpt es de Rubén Martínez Cantín, con licencia AGPL-3.0. **No se incluye aquí**; se compila aparte y se llama por su
interfaz de C.

```bash
git clone https://github.com/rmcantin/bayesopt && cd bayesopt && git checkout 2b8cfc5 && cd ..
mkdir bayesopt_build && cd bayesopt_build               # necesita cmake, g++ y libboost-dev
cmake -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBAYESOPT_BUILD_SHARED=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-O2 -w -fpermissive" ../bayesopt && make bayesopt
export BAYESOPT_LIB=$PWD/lib/libbayesopt.so
```

La versión pública no contiene la variante *unscented* (UBO), así que UBO se ha reimplementado a partir de los artículos.

## Experimentos

`experiments/run_confirm.sh` ejecuta todos los estudios confirmatorios y `experiments/analyse.py` genera las tablas, las
figuras y `paper/numbers.tex`. El paper se compila con `latexmk -pdf paper.tex` dentro de `paper/`.

`experiments/map_alone.py` calcula los controles sin ensayos (mapa solo y centro del objeto) y el suelo sin registro. Son
exploratorios, no estaban en el protocolo, y `experiments/analyse.py` ya los incluye en el paper.

## Ronda 2: objetos nuevos y OF-BO

Las tablas simuladas, los modelos y los mapas están en `data/round2/`. Con ellos basta para repetir la confirmación
(alrededor de hora y media con 4 núcleos):

```bash
export RELBO_PYTHON=.venv/bin/python BAYESOPT_LIB=...
$RELBO_PYTHON experiments/round2/build_maps.py predict data/round2/models confirm
for s in two rivals sigma ablation believed; do bash experiments/round2/run_confirm.sh $s; done
bash experiments/round2/run_independent.sh             # comprobación con un desplazamiento por sesión
$RELBO_PYTHON experiments/round2/analyse.py             # tablas, figuras y paper/numbers_two.tex
python3 tools/crossed.py                               # veredictos de las dos rondas, análisis congelado y estricto
```

Para empezar desde cero hacen falta los modelos *Google Scanned Objects* (Downs et al., 2022; licencia CC-BY 4.0) en la
versión para MuJoCo de `github.com/kevinzakka/mujoco_scanned_objects` (3 GB, **no** incluida):

```bash
git clone https://github.com/kevinzakka/mujoco_scanned_objects GSO && git -C GSO checkout 6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c
P=.venv/bin/python; E=experiments/round2
for k in 0 1 2 3; do $P $E/catalogue.py GSO TRABAJO/geom $k 4 & done; wait
$P $E/split.py TRABAJO/geom data/round2/split.json 85 35 115
for r in dev train confirm; do
  for k in 0 1 2 3; do $P $E/build_banks.py data/round2/split.json $r TRABAJO/geom data/round2/banks $k 4 & done; wait
done                                                    # alrededor de una hora
bash experiments/round2/train.sh .venv/bin/python TRABAJO      # redes, error del mapa, calibración (unos 25 minutos)
```

`train.sh` vuelve a escribir `data/round2/prior.json`, que está fijado por el protocolo: si algo cambia, la puerta de calidad
avisa.
