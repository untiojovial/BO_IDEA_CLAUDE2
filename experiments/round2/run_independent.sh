#!/usr/bin/env bash
# Check added after the confirmation (docs/ronda2/DESVIACIONES.md): every session has its own offset. Frozen code, new seeds.
# study.py gives one seed the same offset in all objects, so each object is run as its own shard with its own seeds.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PY=${RELBO_PYTHON:-.venv/bin/python} DIR=results/round2/independent
N=104                                                            # usable confirmation objects
one() {  # object number, name, arguments of study.py
  local i=$1 name=$2; shift 2
  $PY -W ignore experiments/round2/study.py "$DIR/parts/$name" "$i" 104 --study "$name" --role confirm --sigmas 0.01 --seeds $((1000 + 10 * i)):$((1005 + 10 * i)) "$@"
}
export -f one
go() {
  local name=$1; shift
  seq 0 $((N - 1)) | xargs -P 4 -I{} bash -c 'set -e; one "$@"' _ {} "$name" "$@"
  for i in $(seq 0 $((N - 1))); do cat "$DIR/parts/$name.$i.jsonl"; done > "$DIR/$name.jsonl"
}
go two --scenarios same --methods map,OF-BO
go rivals --scenarios fresh --methods map,OF-BO,UBO,UBO+map,REBO+map --bayesopt
go ablation --scenarios fresh --methods OF-BO,OF-BO-noreg,OF-BO-flat
go believed-x0.5 --scenarios fresh --methods map,OF-BO --assume-sigma 0.5
go believed-x2 --scenarios fresh --methods map,OF-BO --assume-sigma 2
