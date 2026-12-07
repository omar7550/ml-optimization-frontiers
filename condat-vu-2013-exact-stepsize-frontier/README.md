# Exact Tight Step-Size Convergence Frontier for Generalized-Extrapolation Condat–Vũ Primal–Dual Splitting

Exact self-contained proof and pure-Python exact rational verifier establishing the tight step-size convergence frontier

$$\frac{\tau L}{2} + \frac{2\theta + 1}{4}\,\tau\sigma\|K\|^2 < 1$$

for the unrestricted **Condat–Vũ primal–dual splitting algorithm** (Condat, *JOTA* 158(2):460–479, 2013, DOI `10.1007/s10957-012-0245-9`; Vũ, *Adv. Comput. Math.* 38(3):667–681, 2013, DOI `10.1007/s10444-011-9254-8`) across all extrapolation parameters $\theta \ge \frac{1}{2}$.

## Main Results

- **Theorem 1 (Standard Condat–Vũ, $\theta = 1$, general maximally monotone inclusions):** Enlarges Condat's (2013) unrestricted step-size condition $\frac{\tau L}{2} + \tau\sigma\|K\|^2 < 1$ to the exact tight frontier $\frac{\tau L}{2} + \frac{3}{4}\tau\sigma\|K\|^2 < 1$ for arbitrary maximally monotone operators $A, B$ and $L^{-1}$-cocoercive $C$ in real Hilbert spaces, with weak sequential convergence on the open triangle, exact 2-step regularity $\|x_{k+2} - x_k\| \to 0$ on the boundary, and restricted $O(1/K)$ ergodic primal–dual gap rates for arbitrary test pairs $(x, y)$.
- **Theorem 2 (Generalized extrapolation $\theta \ge \frac{1}{2}$, unrestricted composite optimization):** Exact closed-form Lyapunov functions across Branch I ($\frac{1}{2} \le \theta < 1$, $4\times 4$ exact $LDL^\top$ factorization) and Branch II ($\theta \ge 1$, primal-gap-augmented five-square descent) proving $O(1/K)$ ergodic primal–dual gap rates and weak sequential convergence on the full open triangle $\frac{\tau L}{2} + \frac{2\theta + 1}{4}\tau\sigma\|K\|^2 < 1$ for **all** $\theta \ge \frac{1}{2}$ (including the exact endpoint $\theta = \frac{1}{2}$ via Cesàro averaging, which also closes Banert–Upadhyaya–Giselsson's Lemma 4 for pure Chambolle–Pock to $\beta < 2$), plus boundary 2-step regularity for all $\theta > \frac{1}{2}$.
- **Theorem 3 (Exact tightness):** Matching 1D convex counterexamples proving period-2 non-convergence on the exact boundary, exponential divergence strictly outside the frontier or for $\tau L \ge 2$, and non-convergence/divergence for all $\theta \le 0$.
- **Prior-art relation:** Explicitly attributes Zhi Li & Ming Yan (*Adv. Comput. Math.* 47(1), article 9, 2021, DOI `10.1007/s10444-020-09840-9`, `arXiv:1711.06785`) for the $\theta = 1$ exact $3/4$ line on the equality-constrained subclass $h = \iota_{\{0\}}$, and Banert, Upadhyaya, & Giselsson (`arXiv:2309.03998`) for pure two-function Chambolle–Pock ($L = 0$, $\theta > \frac{1}{2}$).

## Files

- `proof.pdf` — Complete self-contained proofs, exact closed-form Lyapunov certificates, and literature comparison.
- `verify.py` — Pure Python 3 standard-library exact rational verifier (`fractions.Fraction` and `int` only, zero floats, zero `assert` statements).
- `prior-art.json` — Structured prior-art ledger and scope breakdown.
- `verify.sh` — Reproducibility entry point (`python3 -I -O verify.py`).

## Verification

```bash
./verify.sh
```

Requires only Python 3 (standard library only, no third-party packages).
