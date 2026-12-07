#!/usr/bin/env bash
set -euo pipefail
python3 -B -I -O -W error "$(dirname "$0")/verify.py"
