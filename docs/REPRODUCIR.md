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
