#!/usr/bin/env bash
# Forced homogeneous isotropic turbulence: energy balance, return to isotropy and
# the energy spectrum, compared with Pope's model and with the inertial range of
# the grid turbulence of Comte-Bellot and Corrsin (1971).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
MFLOW=${MFLOW:-$HERE/../../bin/mflow}
PYTHON=${PYTHON:-python3}
N=192

cd "$HERE"

echo "== campos iniciais e forcamento =="
$PYTHON fields.py

echo
echo "== fase 1: turbulencia forcada =="
$MFLOW -dict "$N/forced/case.dict"

echo
echo "== pos-processamento =="
cd post
$PYTHON balance.py
$PYTHON spectrum.py
