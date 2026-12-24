#!/usr/bin/env bash
# Confirmatory studies of round 2, frozen in docs/ronda2/PROTOCOLO.md. Usage: run_confirm.sh STUDY   (4 processes; resumable)
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${RELBO_PYTHON:-.venv/bin/python}
REF=map,network,centre
go() {  # name, arguments of study.py
  local name=$1 pids=(); shift
  for k in 0 1 2 3; do $PY experiments/round2/study.py "results/round2/raw/$name" $k 4 --study "$name" --role "${ROLE:-confirm}" "$@" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done
}
case $1 in
  two)       go two --scenarios fresh,jitter,rehearsal,same --sigmas 0.01 --seeds 0:10 --methods $REF,OF-BO --promise ;;
  sigma)     go sigma --scenarios fresh --sigmas 0.005,0.015 --seeds 0:5 --methods $REF,OF-BO ;;
  rivals)    go rivals --scenarios fresh --sigmas 0.01 --seeds 0:5 --methods $REF,OF-BO,UBO,UBO+map,REBO+map --bayesopt ;;
  ablation)  go ablation --scenarios fresh --sigmas 0.01 --seeds 0:5 --methods $REF,OF-BO,OF-BO-noreg,OF-BO-trust,OF-BO-flat ;;
  believed)  for f in 0.5 2; do go believed-x$f --scenarios fresh --sigmas 0.01 --seeds 0:5 --methods $REF,OF-BO --assume-sigma $f; done ;;
  *) echo "unknown study $1" >&2; exit 2 ;;
esac
