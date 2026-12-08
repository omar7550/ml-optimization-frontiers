#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B -I -O -W error verify.py
