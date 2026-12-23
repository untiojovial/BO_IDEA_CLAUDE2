#!/usr/bin/env bash
# Confirmatory studies, frozen in docs/PROTOCOLO.md. Usage: run_confirm.sh STUDY   (4 parallel processes; resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${RELBO_PYTHON:-.venv/bin/python}
BASE=BO,UBO,KG-UBO,REBO,UBO+map,KG-UBO+map,REBO+map-noreg,REBO+map
go() {  # name, arguments of study.py
  local name=$1; shift
  for k in 0 1 2 3; do $PY experiments/study.py "results/confirm/raw/$name" $k 4 --objects confirm "$@" & done
  for j in $(jobs -p); do wait "$j"; done
}
case $1 in
  main)     go main --study main --scenarios fresh,same,jitter,rehearsal --sigmas 0.01 --seeds 0:20 --methods $BASE,KG-nominal --bayesopt ;;
  sigma)    go sigma --study sigma --scenarios fresh,same --sigmas 0.005,0.015 --seeds 0:10 --methods $BASE ;;
  coupling) go coupling --study coupling --scenarios 0.0,0.25,0.5,0.75,1.0 --sigmas 0.01 --seeds 0:10 --methods KG-nominal,KG-UBO,REBO,REBO+map ;;
  ablation) go ablation --study ablation --scenarios fresh,same --sigmas 0.01 --seeds 0:10 --methods REBO+map-noreg,REBO+map,REBO+map-untempered ;;
  misspecified)
    for f in 0.5 2; do go misspecified-x$f --study misspecified-x$f --scenarios fresh,same --sigmas 0.01 --seeds 0:10 --methods KG-UBO,REBO,REBO+map --assume $f: ; done
    go misspecified-rho --study misspecified-rho --scenarios fresh,same --sigmas 0.01 --seeds 0:10 --methods REBO,REBO+map --assume 1:0.5 ;;
  *) echo "unknown study $1" >&2; exit 2 ;;
esac
