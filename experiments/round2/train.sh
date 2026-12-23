#!/usr/bin/env bash
# Maps, error models and prior of round 2, from training objects only.   train.sh PYTHON WORK
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=$1; W=$2; export OPENBLAS_NUM_THREADS=1
par() { local pids=(); for a in "${@:2}"; do OMP_NUM_THREADS=1 $PY -W ignore $1 $a & pids+=($!); done; for p in "${pids[@]}"; do wait "$p"; done; }
par "experiments/round2/build_maps.py nets $W" "0 4" "1 4" "2 4" "3 4"
OMP_NUM_THREADS=4 $PY -W ignore experiments/round2/build_maps.py errors "$W"
par "experiments/round2/calibrate.py score $W" 0.04 0.08 0.12 0.16
$PY experiments/round2/calibrate.py choose "$W"
OMP_NUM_THREADS=1 $PY -W ignore experiments/round2/build_maps.py predict "$W" dev
