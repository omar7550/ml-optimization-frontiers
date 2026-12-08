# Natural Gradient (`NGD`), Gauss–Newton (`GGN`), Empirical Fisher (`EF`), `K-FAC`, & `EKFAC` — Exact Zero-Float Rational Frontiers

Exact zero-float rational, symbolic multivariate-polynomial, real quadratic-field ($\mathbb{Q}(\sqrt{2}), \mathbb{Q}(\sqrt{3}), \mathbb{Q}(\sqrt{6}), \mathbb{Q}(\sqrt{21})$), and pivoted rational $LDL^\top$ certification of damped `NGD`/`GGN` PEP frontiers, Empirical Fisher rebound ceilings and symmetric/asymmetric period-2 bifurcations, `K-FAC`/`EKFAC` Kronecker-correlation instability walls, discrete-time reparameterization-invariance breaking limit cycles, and complete 22-direction rational multi-way separations across `{Exact-NGD, EF, K-FAC, GGN, GD}` plus `Exact-NGD` vs. `Newton`.

## Contents

- `proof.pdf` — Complete self-contained paper with Theorems 1–5, exact analytical proofs, and claim-level prior-art attribution.
- `verify.py` — Pure Python 3.12 standard-library zero-float exact verifier (**895 exact checks** across 7 sections: AST hygiene, prior-art schema & trusted pinning, Theorems 1–5 symbolic/direct replays, and negative controls).
- `verify.sh` — Reproducible verification entry point (`python3 -B -I -O -W error verify.py`).
- `prior-art.json` — Structured literature provenance and claim-level novelty manifest.
- `CHECKSUMS.sha256` — SHA-256 integrity manifest for all module artifacts.
- `LICENSE` — MIT License.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```
