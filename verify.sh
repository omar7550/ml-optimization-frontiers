#!/usr/bin/env bash
set -euo pipefail
python3 -I -O "$(dirname "$0")/verify.py"
