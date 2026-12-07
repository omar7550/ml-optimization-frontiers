#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -I -O verify.py
python3 -I - <<'PYEOF'
import ast, pathlib
src = pathlib.Path("verify.py").read_text()
tree = ast.parse(src)
floats = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (float, complex))]
asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
float_calls = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("float", "complex")]
if floats or asserts or float_calls:
    raise RuntimeError(f"AST check failed: floats={floats}, asserts={asserts}, float_calls={float_calls}")
print("AST check passed: 0 float/complex literals, 0 float() calls, 0 assert statements.")
PYEOF
