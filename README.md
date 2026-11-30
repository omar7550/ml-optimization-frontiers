# Six Pure-Dyadic $\mathbb{Z}[1/2]$ Characteristic-0 Fast Matrix Multiplication Schemes

Six mutually undominated Characteristic-0 matrix multiplication tensor decompositions over the dyadic ring $\mathbb{Z}[1/2]$ (all factor denominators are powers of 2; zero odd prime denominators), together with a standalone zero-float exact integer full-tensor contraction verifier.

## Schemes Summary

| Format $\langle m, k, n \rangle$ | Rank $R$ | Denominators $(\operatorname{lcm}_U, \operatorname{lcm}_V, \operatorname{lcm}_W)$ | Ring | Tensor Entries Checked | Baseline Closure (Nov 2026) | Delta |
|---|---:|---|---|---:|---:|---:|
| $\langle 11, 12, 15 \rangle$ (stored $\langle 11, 15, 12 \rangle$) | **1,222** | $(2, 16, 16)$ | $\mathbb{Z}[1/2]$ | 3,920,400 | 1,234 | $-12$ |
| $\langle 11, 13, 16 \rangle$ | **1,434** | $(8, 1, 1)$ | $\mathbb{Z}[1/2]$ | 5,234,944 | 1,444 | $-10$ |
| $\langle 9, 11, 15 \rangle$ | **941** | $(4, 4, 64)$ | $\mathbb{Z}[1/2]$ | 2,205,225 | 949 | $-8$ |
| $\langle 9, 11, 16 \rangle$ | **981** | $(2, 8, 8)$ | $\mathbb{Z}[1/2]$ | 2,509,056 | 987 | $-6$ |
| $\langle 11, 11, 16 \rangle$ | **1,222** | $(2, 1, 8)$ | $\mathbb{Z}[1/2]$ | 3,748,096 | 1,224 | $-2$ |
| $\langle 12, 12, 14 \rangle$ (stored $\langle 12, 14, 12 \rangle$) | **1,231** | $(2, 16, 16)$ | $\mathbb{Z}[1/2]$ | 4,064,256 | 1,232 | $-1$ |
| **Total** | — | Pure powers of $2$ | $\mathbb{Z}[1/2]$ | **21,681,977** | — | **0 mismatches** |

### Baseline & Mutual-Dominance Notes

- Each scheme was checked against an uncapped fixed-point closure of 537 public Characteristic-0 schemes across six public registries (including both $\langle 5,5,5 \rangle:98$ schemes) plus 473 extra target-size schemes as of November 29, 2026.
- All six schemes are mutually undominated (leave-one-out closure check: removing any single scheme leaves its format strictly worse under the closure of the other five plus the 537-scheme public base).
- Public FMM rank tables update frequently; check live registries (e.g., `fmm-tables` / Sedoglavic / Kauers) for any newer external improvements after November 29, 2026.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

`verify.py` verifies every single one of the **21,681,977** tensor entries across all six schemes in exact arbitrary-precision Python integer arithmetic, confirms all denominators are pure powers of 2, and runs 8 exact integer matrix-product trials per scheme.

## Contents

- `schemes/` — Sparse exact rational (`u_sparse_q`, `v_sparse_q`, `w_sparse_q`) JSON factorizations for all six formats.
- `verify.py` — Standalone AST-audited zero-float full-tensor contraction verifier.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
