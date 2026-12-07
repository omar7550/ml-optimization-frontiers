# Breaking the Unit-Product Barrier for Standard PD3O: One-Parameter Lifted Lyapunov Theory, Ergodic Primal–Dual Gap Rates, PD3O–PDDY Linear Isospectrality, and Exact 1D / 2D Step-Size Frontiers

Self-contained mathematical proofs and an exact pure-Python standard-library rational verifier (`0` floating-point operations, `0` `assert` statements, `-I -O` safe) resolving the step-size relaxation open problem for **standard Primal–Dual Three-Operator (PD3O)** splitting introduced by **Ming Yan** (*J. Sci. Comput.* **76**(3):1698–1717, 2018; DOI `10.1007/s10915-018-0680-3`, `arXiv:1611.09805v4`) and explicitly posed in **S. Dai & M. Yan** (`arXiv:2606.21482v1`, 2026, §7) and **M. Yan & Y. Li** (*J. Sci. Comput.* **99**(3):74, 2024, `arXiv:2201.00139v1`, §5).

## Main Results (`proof.pdf`)

Let $\alpha := \tau L / 2 \in [0, 1)$ and $\beta := \tau\eta\|A\|^2 \ge 0$.

1. **Theorem 1 (Breaking $\beta \le 1$ for Standard PD3O — One-Parameter Primal-History Lifted Lyapunov):** Defines the $C^1$-smooth piecewise-algebraic curve
   $$\beta_{\mathrm{PD3O}}(\alpha) := \begin{cases} \dfrac{4}{3}, & 0 \le \alpha \le \dfrac{2}{3}, \\[6pt] \dfrac{\alpha^2}{3\alpha^2 - 3\alpha + 1}, & \dfrac{2}{3} \le \alpha < 1. \end{cases}$$
   Using a one-parameter primal-history-lifted Lyapunov functional $V_k(\gamma)$ requiring **zero dual history**, two exact 4-square rational Hilbert-space identities (Lemmas 1–2), and an exact **Opial saddle-point positivity identity**, proves weak Hilbert-space convergence and $O(1/K)$ best-iterate squared fixed-point residual decay for standard PD3O on all $(A_g, A_h, C) \in \mathcal{M}_0(\mathcal{H}) \times \mathcal{M}_0(\mathcal{G}) \times \mathcal{C}_{1/L}(\mathcal{H})$ (including $L = 0$ and $A = 0$, from arbitrary $(z_0, s_0)$) for every $\alpha \in [0, 1)$, $\beta < \beta_{\mathrm{PD3O}}(\alpha)$. Strictly breaks $\beta \le 1$ for every $\alpha \in [0, 1)$, attains the sharp $\frac{4}{3}$ ceiling on $[0, \frac{2}{3}]$, and strictly dominates both **Yan & Li (2024)** ($\frac{4-2\alpha}{3-\alpha}$, area $\approx 1.1891$) and **Dai & Yan (2026)** ($\frac{4\alpha - 3 + \sqrt{9 - 8\alpha}}{2\alpha}$, area $\approx 1.2164$) at every $\alpha \in (0, 1)$ (area $\approx 1.2839$, capturing $98.67\%$ of the excess area above $1$ under the necessary monotone-inclusion upper bound $\min(\frac{4}{3}, \frac{1}{\alpha})$).
2. **Theorem 2 ($O(1/K)$ Ergodic Primal–Dual Gap Rate Beyond $\beta = 1$):** Proves an explicit closed-form $O(1/K)$ ergodic Lagrangian gap bound $\mathcal{L}(\bar{x}_K, s) - \mathcal{L}(x, \bar{s}_K) \le C(x, s)/K$ across the entire enlarged region $\beta < \beta_{\mathrm{PD3O}}(\alpha)$.
3. **Theorem 3 (Exact Inverse-Free PD3O–PDDY/AFBA Factorization):** Exhibits explicit inverse-free block matrices $U, W$ with $U W = M_{\mathrm{PD3O}}(J_G^\top, J_H^\top, Q^\top, A)$ and $W U = M_{\mathrm{PDDY}}(J_G, J_H, Q, A)^\top$ for arbitrary rectangular $A$ and singular projections, proving exact characteristic-polynomial isospectrality on all linear convex and 2D skew-symmetric + scalar-quadratic instances.
4. **Theorem 4 (Exact 1D Convex Stability Rectangle & Exact $C^1$-Smooth 2D Convex Subspace Frontier):** Proves exact 1D stability across the entire PAPC rectangle $[0, 1) \times [0, \frac{4}{3})$ via multilinear Jury vertex reduction, contrasted with the exact $C^1$-smooth 2D convex subspace frontier $\beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) = \frac{4}{3}$ on $[0, \frac{3}{4}]$ and $\frac{1 + 4\sqrt{1-\alpha}}{(1 + \sqrt{1-\alpha})^2}$ on $[\frac{3}{4}, 1)$ (area $7 - 14\ln\frac{3}{2} \approx 1.3235$) for both PD3O and PDDY/AFBA, with explicit rational Pythagorean instability witnesses.
5. **Theorem 5 (Necessary Monotone-Inclusion Upper Bound $\min(\frac{4}{3}, \frac{1}{\alpha})$ & Sub-$\frac{4}{3}$ Non-Symmetric Cocoercive Witness):** Proves exponential divergence for all $\alpha \in (\frac{1}{2}, 1)$ and $\beta > \frac{1}{\alpha}$ via a 2D skew-monotone + scalar symmetric quadratic witness with exact cleared degree-8 Schur–Cohn polynomial $P_{\mathrm{SC}}(\alpha, \beta; t) = -4\alpha\beta(\alpha\beta - 1)t + O(t^2)$, establishing third-order contact $\frac{1}{\alpha} - \beta_{\mathrm{PD3O}}(\alpha) = \frac{(1-\alpha)^3}{\alpha(3\alpha^2-3\alpha+1)}$ and strict separation on $(\frac{3}{4}, 1)$, plus an explicit rational sub-$\frac{4}{3}$ non-symmetric cocoercive witness at $(\alpha, \beta) = (\frac{3}{4}, \frac{53}{40})$.

## Reproducible Verification

Requires only Python 3 (standard library only; zero third-party packages):

```bash
./verify.sh
```

This runs `python3 -I -O verify.py` and checks all **1,242** exact rational algebraic, polynomial, Bernstein, matrix-factorization, Jury, Schur–Cohn, trajectory-replay, interval-area, and fail-closed helper regression tests.

## Files

- `proof.pdf` — Full self-contained proofs of Lemmas 1–2 and Theorems 1–5, plus scope boundaries and open questions.
- `verify.py` — Standalone pure-stdlib exact rational verifier (`1,242` checks).
- `prior-art.json` — Structured five-angle prior-art record and primary citations.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
