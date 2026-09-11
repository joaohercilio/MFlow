#!/usr/bin/env bash
# Lid-driven cavity: one run writing velocity snapshots from 40 t* on and the
# probe records the stop criterion is judged from.
#
# If post/stationarity.py reports the criterion open, raise T_SAMPLING in
# parameters.py (not nSteps in the dict: setup.py rewrites the dict) and run
#
#     ./run.sh -restart
#
# The solver resumes from checkpoint.bin, the snapshots keep accumulating and
# post/accumulate.py folds them all.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
MFLOW=${MFLOW:-$HERE/../../bin/mflow}
PYTHON=${PYTHON:-python3}
N=256

cd "$HERE"

echo "== caso =="
$PYTHON setup.py

echo
echo "== cavidade =="
$MFLOW -dict "$N/case.dict" "$@"

echo
echo "== pos-processamento =="
cd post
$PYTHON stationarity.py
$PYTHON accumulate.py
$PYTHON profiles.py
$PYTHON lumley.py
$PYTHON kolmogorov.py
$PYTHON spectra.py
