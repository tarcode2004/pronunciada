#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PRONUNCIADA_PRECISION=q4
bash da/fetch.sh
(cd ar && bash get.sh && python build.py && python verify.py)
for lang in da ar; do
    python refs.py "$lang"
    python extract.py "$lang"
    python fit.py "$lang"
    python evaluate.py "$lang"
done
