# Exact Worst-Case Mixed-Measure Convergence Rates of the Proximal Gradient Method

Exact closed-form proofs and zero-float symbolic + rational PEP certificates for the mixed-measure worst-case convergence rate conjectures of Adrien B. Taylor, Julien M. Hendrickx, and François Glineur (*"Exact Worst-Case Convergence Rates of the Proximal Gradient Method for Composite Convex Minimization"*, *Journal of Optimization Theory and Applications* **178**(2), 455–476, 2018; DOI [`10.1007/s10957-018-1298-1`](https://doi.org/10.1007/s10957-018-1298-1), [`arXiv:1705.04398v4`](https://arxiv.org/abs/1705.04398), Section 4, Tables 2–3).

## Novel Main Results (`proof.pdf`)

For the Proximal Gradient Method (PGM) $x_{k+1} = \operatorname{prox}_{\gamma h}(x_k - \gamma \nabla f(x_k))$ on $F = f + h$ ($f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$, $h \in \mathcal{F}_{0, \infty}(\mathbb{R}^d)$, canonical residual $r_N = \nabla f(x_N) + s_N$, $\rho = 1 - \mu\gamma$) and every horizon $N \ge 1$:

1. **Theorem 2 — Strongly Convex Composite Distance $\to$ Objective Gap (Table 2, Cell `(2,1)`):** For every $0 < \mu < L$, arbitrary $x_0 \in \mathbb{R}^d$, and all $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L) := \frac{2}{(L-\mu) + \sqrt{(L-\mu)^2 + 4\mu^2}} \in (\frac{1}{L}, \frac{2}{L})$ (and up to $\gamma_{\mathrm{crit}}(\mu, L)$ at $N = 1$),
   $$F(x_N) - F_\star \le \frac{\mu}{2}\frac{\|x_0 - x_\star\|^2}{\rho^{-2N} - 1},$$
   proved via a cross-term-free, history-free one-step Lyapunov potential $V_k^{(M)}$ with exact rank-3 $LDL^T$ decomposition certified universally positive over $(A, W, R) \in [0,\infty)^2 \times (0,\infty)$.
2. **Theorem 3 — Strongly Convex Composite Distance $\to$ Residual Subgradient Norm (Table 2, Cell `(3,1)`):** For every $0 < \mu < L$, arbitrary $x_0 \in \mathbb{R}^d$, and all $0 < \gamma \le 1/L$ (and up to $\gamma_{\mathrm{D2F}}(\mu, L)$ for even $N$),
   $$\|\nabla f(x_N) + s_N\|^2 \le \frac{\mu^2 \|x_0 - x_\star\|^2}{(\rho^{-N} - 1)^2},$$
   combining even-$N$ composition with an exact 4-inequality 3-square middle bridge at odd horizons $N = 2m + 1$ (collapsing to rank 2 at $\gamma = 1/L$).
3. **Theorem 4(b)(3) — Odd-Horizon Composite Convex ($\mu = 0$) Distance $\to$ Residual Subgradient Norm (Table 3, Cell `(3,1)`):** Direct proof of $\|\nabla f(x_N) + s_N\|^2 \le \frac{\|x_0 - x_\star\|^2}{\gamma^2 N^2}$ for odd $N = 2m + 1$ on $0 < \gamma \le 1/L$ (alongside direct $\mu = L$ isotropic quadratic certificates in Theorem 4(a) and matching 1D tightness in Theorem 5).

## Prior Art & Honest Scope Classification (`prior-art.json`)

- **Table 2 Cell `(3,2)` (Theorem 1 — Objective Gap $\to$ Residual Subgradient Norm, including $F(x_0) - F(x_N)$ and $\gamma \le \gamma_{\mathrm{crit}}(\mu, L)$):** Already follows as a corollary of **Rotaru, Patrinos & Glineur** (AISTATS 2025, `arXiv:2503.04486v1`, Thm. 1, Prop. 4, Table 1, Table 2 merged regime $p_{1,5}$, App. A.2 regime $p_5$) combined with **Taylor–Hendrickx–Glineur** (2018, Thm. 3.2 & App. B), plus **Abbaszadehpeivasti–de Klerk–Zamani** (*JOTA* 2023, Cor. 3.1(i)) for short-step $\mu = 0$. Included here with a self-contained direct PGM proof because its rank-1/rank-2 building blocks are used directly inside Theorem 3.
- **Convex ($\mu = 0$) Table 3 Cell `(2,1)` & Even-$N$ Cell `(3,1)`:** Credited to **Drori** (2014, Ch. 2, projected GD at $1/L$), **Teboulle–Vaisbourd** (*Math. Program.* 2023, Thm. 7, composite at $1/L$), and **Condat–Richtárik** (*"Exact Last-Iterate Bounds and Optimal Stepsizes for Proximal Stochastic Gradient Descent"*, Nov. 2026, `arXiv:2611.32428v1`, Thm. 1.2 & Cor. 4.1, composite through $3/(2L)$, which combined with AISTATS 2025 recovers convex `(3,1)` at even horizons).

## Verification

Zero floating-point literals, zero `assert` statements (`-O` safe), verifying all symbolic identities plus **217 pure global `(2N+2)x(2N+2)` exact rational PEP Gram-matrix `LDL^T` certificates** (`N = 1..10`) and **120 full `O(N^2)`-pair lower-bound interpolation & equality checks**:

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs of Theorems 1–5.
- `verify.py` — Standalone zero-float, `-O`-safe symbolic & exact-rational verifier.
- `prior-art.json` — Literature audit record through December 3, 2026.
- `verify.sh` — One-command reproducible verification entrypoint.
- `LICENSE` — MIT License.
