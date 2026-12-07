#!/usr/bin/env bash
set -euo pipefail
uv run --no-project --python 3.12 --with sympy python -I -O verify.py
