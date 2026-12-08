#!/bin/sh
set -eu
cd "$(dirname "$0")"
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1
"${PYTHON:-python3}" run.py
"${PYTHON:-python3}" reproduce.py
"${PYTHON:-python3}" robustness.py
"${PYTHON:-python3}" governance_figure.py
