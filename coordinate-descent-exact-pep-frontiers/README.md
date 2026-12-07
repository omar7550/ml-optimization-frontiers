# Exact Performance Estimation Frontiers, SOR/SSOR Stability, Non-Quadratic Collapse, 3D Cyclic Order-Dependent Instability, and Bidirectional Four-Way Separations for Coordinate Descent

Self-contained exact zero-float verification package accompanying `proof.pdf` for Cyclic Coordinate Descent (`CCD`), Randomized Coordinate Descent (`RCD`), Random-Permutation Coordinate Descent (`RP-CD`), Gauss–Southwell (`GS-q`), and Successive Over-Relaxation (`SOR` / `Exact-SOR`).

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

`verify.py` uses Python 3 standard library only (`fractions.Fraction`, `QSqrt`, and exact rational pivoted `LDL^T`) and executes **1,358** exact checks across Theorems 1–5, Step-0 prior-art schema validation, AST hygiene, and negative controls.

## Files

- `proof.pdf` — Complete mathematical proofs for Theorems 1–5.
- `verify.py` — Zero-float rational, `QSqrt`, and pivoted `LDL^T` verifier.
- `prior-art.json` — Five-venue Step-0 prior-art ledger.
- `verify.sh` — Reproducible strict verification entrypoint (`python3 -B -I -O -W error verify.py`).
- `CHECKSUMS.sha256` — SHA-256 digests of all package files.
- `LICENSE` — MIT license.
