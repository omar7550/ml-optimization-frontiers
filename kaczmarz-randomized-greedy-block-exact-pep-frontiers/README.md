# Kaczmarz, Randomized, Over-Relaxed, Extended, Greedy/Motzkin, & Block Kaczmarz — Exact Zero-Float Rational Frontiers

Exact zero-float rational, real quadratic-field ($\mathbb{Q}(\sqrt{2}), \mathbb{Q}(\sqrt{3}), \mathbb{Q}(\sqrt{6})$), and pivoted rational $LDL^\top$ certification of worst-case contraction frontiers, over-relaxation phase transitions, inconsistent-system stationary-covariance & updated-$z$ `REK` horizons, greedy Motzkin / `GRK` row-norm reversal & finite trapping trajectories, block Kaczmarz paving/coherence thresholds, and complete 20-pair bidirectional strict separations across `RK`, `CK`, `MD-Motzkin`, `RBK`, and `REK`.

## Contents

- `proof.pdf` — Complete self-contained paper with Theorems 1–5, exact analytical proofs, and claim-level prior-art attribution.
- `verify.py` — Pure Python 3.12 standard-library zero-float exact verifier (**2,059 exact checks** across 8 sections: AST hygiene, prior-art schema & trusted pinning, Theorems 1–5 direct matrix/vector & joint-branch replays, and negative controls).
- `verify.sh` — Reproducible verification entry point (`python3 -B -I -O -W error verify.py`).
- `prior-art.json` — Structured literature provenance and claim-level novelty manifest.
- `CHECKSUMS.sha256` — SHA-256 integrity manifest for all module artifacts.
- `LICENSE` — MIT License.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```
