#!/usr/bin/env bash
set -euo pipefail
if command -v uv >/dev/null 2>&1; then
  OMP_NUM_THREADS=4 uv run --no-project --python 3.12 --with sympy python3 -I -O verify.py
else
  OMP_NUM_THREADS=4 python3 -I -O verify.py
fi
