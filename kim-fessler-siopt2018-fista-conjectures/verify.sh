#!/usr/bin/env bash
set -euo pipefail
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -I -O verify.py
