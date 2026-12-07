# Exact Convergence Frontiers, Boundary Dichotomy, and Unbounded-Stepsize Contraction for Generalized Forward–Backward Splitting

Self-contained mathematical proof and pure-Python-3 exact-rational verification package studying the exact step-size and relaxation convergence frontiers of Generalized Forward–Backward (GFB) splitting anchored to Raguet, Fadili, and Peyré (*SIAM J. Imaging Sci.* **6**(3):1199–1226, 2013; `arXiv:1108.4404v3`), with explicit attribution to overlapping constant-relaxation open-region and quadratic/FB results of Liang–Fadili–Peyré (2014), Huang–Ryu–Yin (2020), Dao–Phan (2021), Aragón-Artacho–Torregrosa-Belén (2022), Giselsson–Moursi (2021), and Condat et al. (2023).

## Main Results

1. **Theorem 1 (Unbounded-Stepsize Exact Frontier $0 < \lambda < 2/t$ for $t = \gamma L \ge 2$):** Explicit closed-form Lyapunov potential $V_k(z^*) = \|z^k - z^*\|_{\boldsymbol{\omega}}^2 + 2(1 - \frac{2}{t}) F_k$ certifying global weak Hilbert-space convergence and $O(1/K)$ best-iterate squared residual norm decay for arbitrary $n \ge 1$ and arbitrary $L$-smooth convex $f \in \mathcal{F}_{0,L}(\mathcal{H})$ at every $t \ge 2$ and $0 < \lambda < \frac{2}{t}$ (matched sharply in 1D by quadratic $f(x) = \frac{L}{2}x^2, B_i = 0$).
2. **Theorem 2 (Direct Algebraic Certificates Across the Exact Open Region $0 < \lambda < \lambda^\star(t)$):** Self-contained rank-one / coercivity (Region IIa) and null-vector (Region IIb) algebraic Lyapunov certificates across the full lifted open region $0 < \lambda < \min\{2, \frac{4-t}{2}\}$ ($0 < t < 2$) and $0 < \lambda < \frac{2}{t}$ ($t \ge 2$).
3. **Theorem 3 (Sharp Boundary Dichotomy at $\lambda = 2 - t/2$ and Uniform Hilbert-Space Necessity):** Proves global convergence right on the constant-relaxation boundary $\lambda = 2 - \frac{t}{2}$ on both sides of $t = 2$ (separating from the isolated period-2 cycle on the boundary) and establishes uniform Hilbert-space necessity via a planar converse.
4. **Theorem 4 (Exact GFB vs. Davis–Yin Splitting Separation & Skew Converse):** Exact rational-function eigenvalues of the planar DYS counterexample ($c = \frac{t}{4-t}$) exhibiting a boundary period-2 cycle at $\lambda = 2 - \frac{t}{2}$ and skew-symmetric divergence across the entire exterior ($t > 4$, $t = 4$, and $0 < t < 4$ with $\lambda > 2 - \frac{t}{2}$).
5. **Theorem 5 (Global Linear Contraction Beyond $2/L$ and $4/L$):** Explicit closed-form global $R$-linear contraction rates for strongly convex $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ at arbitrary $t \ge 2$ and $0 < \lambda < \frac{2}{t}$ (for both $n = 1$ with arbitrary maximally monotone $B_1$ and arbitrary $n \ge 2$ with $L_i$-Lipschitz $B_i$).

## Verification

Requires only Python 3 standard library (zero external dependencies, zero floating-point constants or operations, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–5 and explicit prior-art attributions.
- `verify.py` — Standalone exact-rational verifier (`1,341` exact checks, zero floating-point operations).
- `prior-art.json` — Five-angle prior-art survey and exact versioned citation metadata.
- `verify.sh` — One-command verification wrapper (`python3 -I -O -W error verify.py`).
- `LICENSE` — MIT License.
