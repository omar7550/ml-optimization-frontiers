# Exact Worst-Case Rates, Attainment Locus, and Structural Tightness of the Fast Extragradient (FEG) Method

Analytical proofs and zero-float exact-rational verifier addressing the open exact-bound question following Theorem 4.1 / Eq. (3) (`eq:feg`) of:

> Sucheol Lee and Donghwan Kim,
> *"Fast Extra Gradient Methods for Smooth Structured Nonconvex-Nonconcave Minimax Problems"*,
> *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*, pp. 22588–22600 (`arXiv:2106.02326v3`).

## Main Results

Let $\mathcal{F}_{L,\rho}(\mathcal{H})$ denote $L$-Lipschitz, $\rho$-comonotone operators on a real Hilbert space $\mathcal{H}$ ($L > 0$, $\rho > -\frac{1}{2L}$), $\operatorname{LK}_K(L, \rho) = \frac{4}{(1/L + 2\rho)^2 K^2}$ Lee and Kim's Eq. (3) bound, and $\tau_K^*(L, \rho; \mathcal{H}) = \sup_{F \in \mathcal{F}_{L,\rho}(\mathcal{H}),\, z_* \in Z_*(F),\, z_0 \ne z_*} \frac{\|F z_K\|^2}{\|z_0 - z_*\|^2}$.

1. **Exact Worst-Case Rate for All $\rho \ge \frac{1}{L}$ and All $K \ge 1$ (Theorem 1):**
   $$\tau_K^*(L, \rho; \mathcal{H}) = \frac{4}{\left(\left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}\right)^2} < \operatorname{LK}_K(L, \rho) \qquad (\dim \mathcal{H} \ge 1),$$
   strictly improving Lee–Kim's $\frac{4 L^2}{9 K^2}$ to $\frac{4 L^2}{(3K + 1)^2}$ at $\rho = \frac{1}{L}$ for every $K \ge 1$, proved via an enhanced telescoping Lyapunov potential $\Psi_k = V_k + \frac{k}{2L}\|F z_k\|^2$ using only $2K$ pairwise $\rho$-cocoercivity inequalities and matched in $d = 1$ by a convex Huber gradient.
2. **Complete One-Step Characterization at $K = 1$ & $d = 1$ vs. $d \ge 2$ Separation (Theorem 2):**
   For $\dim \mathcal{H} \ge 2$, $\tau_1^*(L, \rho; \mathcal{H})$ equals $2 L^2(1 - L\rho)$ on $(-\frac{1}{2L}, \frac{3}{4L}]$, $\frac{L^2}{4(2L\rho - 1)}$ on $[\frac{3}{4L}, \frac{1}{L}]$, and $\frac{1}{(1/L + \rho)^2}$ on $[\frac{1}{L}, \infty)$ — proving Lee–Kim's bound (3) is exact at $K = 1$ if and only if $\rho = \frac{1}{2L}$. In $d = 1$, every $F \in \mathcal{F}_{L,\rho}(\mathbb{R})$ with $\rho > -\frac{1}{L}$ is automatically $\max(\frac{1}{L}, \rho)$-cocoercive, giving $\tau_1^*(L, \rho; \mathbb{R}) = \frac{L^2}{4} < \tau_1^*(L, \rho; \mathbb{R}^2)$ for all $\rho \in (-\frac{1}{2L}, \frac{1}{L})$.
3. **Closed-Form 2D Quadratic Spectral Formula & Dense Attainment Locus (Theorem 3):**
   For the 2D quadratic family $f_{L,\rho}(x, y) = \frac{Lc}{2}(x^2 - y^2) + L s x y$ (introduced in Lee–Kim §4.4, with $c = L\rho, s = \sqrt{1-c^2}, \theta = \arccos(c)$), FEG obeys $F z_K = \frac{1 - e^{-3iK\theta}}{(1/L + 2\rho) K} z_0$, proving exact attainment of (3) for every $\rho = \frac{1}{L}\cos(\frac{(2m+1)\pi}{3K})$ ($0 \le m \le K - 1$) — at least $K$ values per $K$ whose union over $K \ge 1$ is dense in $(-\frac{1}{2L}, \frac{1}{L})$ (recovering Lee–Kim Example 2 at $\rho = 0, K = 4\ell + 2$ and establishing exactness for every odd $K \ge 1$ at $\rho = \frac{1}{2L}$).
4. **Endpoint Strict Looseness & Jump Discontinuity of the $2K$-Pair Relaxation (Theorem 4):**
   Proves strict looseness of (3) for every $K \ge 1$ on explicit open neighborhoods of both $-\frac{1}{2L}^+$ (with $\tau_K^*/\operatorname{LK}_K \to 0$) and $\frac{1}{L}^-$, and constructs an explicit real rank-2 Gram matrix over $\mathbb{Q}(L, \rho)$ proving that the $2K$-pair PEP relaxation equals $\operatorname{LK}_K(L, \rho)$ for every $\rho \in (-\frac{1}{2L}, \frac{1}{L})$ and jumps discontinuously down to $\frac{4}{D_K^2}$ at $\rho = \frac{1}{L}$.

## Verification

Requires only Python 3.10+ (standard library only; zero floating-point arithmetic, `-O` safe).

```bash
./verify.sh
```

## Files

- [`proof.pdf`](proof.pdf) — Complete proofs of Theorems 1–4, open-complement scope discussion, and prior-art comparison.
- [`verify.py`](verify.py) — Zero-float exact-rational verifier checking AST hygiene (`0` floats, `0` asserts), Theorems 1–4 (`456+` exact checks), and `10` adversarial negative controls.
- [`prior-art.json`](prior-art.json) — Literature and prior-art sweep record.
- [`verify.sh`](verify.sh) — One-command reproduction entry point.
