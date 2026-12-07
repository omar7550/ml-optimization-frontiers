# Cubic- & Gradient-Regularized Newton (`CRN` / `GRN`): Exact PEP, Multivariate Factor-5 Disproof, Under-Regularization Phase Transitions, Bidirectional Separations, and Inexact-Subproblem Frontiers

Exact performance estimation (PEP) theorems, sharp witnesses, and pure-Python zero-float rational/quadratic-field verification certificates for **Cubic-Regularized Newton (`CRN`)** (Nesterov & Polyak, *Math. Program.* 2006) and **Gradient-Regularized Newton (`GRN`)** (Mishchenko, *SIOPT* 2023; Doikov & Nesterov, *Math. Program.* 2024) on Hessian-Lipschitz nonconvex ($C^{2,1}_M$), convex ($\mathcal{F}_{0,M}^{(2)}$), and strongly convex ($\mathcal{F}_{\mu,M}^{(2)}$) objectives.

## Headline Results (`proof.pdf`)

1. **Theorem 1 — Refutation of the Multivariate Factor-5 Conjecture (Rubbens et al., `arXiv:2506.22764v1`, Remark 16) & Universal Hilbert-Space Improved `CRN` Descent Lemma:**
   - **Refutes Remark 16 in every dimension $d \ge 2$:** constructs the $C^\infty$ rotated harmonic cubic $f_\theta(x, y) = -\frac{1}{4} x^2 + \frac{1}{6}\operatorname{Re}(e^{i\theta}(x+iy)^3)$ with exact global Hessian Lipschitz constant $M = 1$ attaining descent-to-gradient ratio $\frac{2\sqrt{2}}{3^{7/4}} \approx 0.4136 < \frac{5}{12} \approx 0.4167$, plus an exact rational Pythagorean witness $f_{\mathrm{rat}}$ with strictly unique global `CRN` minimizer certified by pivoted $LDL^\top$ ($324 \cdot 701^4 < 5 \cdot 2000^4$).
   - **Universal Hilbert-space improvement:** proves $f(x_k) - f(x_{k+1}) \ge \frac{2}{3\sqrt{3}} M \left(\frac{\|g_{k+1}\|}{M}\right)^{3/2}$ in arbitrary real Hilbert spaces (for any attained global minimizer of the cubic model) via a pointwise quadratic dual certificate and an all-positive degree-4 Bernstein identity — improving Nesterov–Polyak (2006) by $\frac{8}{\sqrt{3}} \approx 4.6188\times$ in 1-step descent and $\frac{4}{3^{1/3}} \approx 2.773\times$ in multivariate nonconvex gradient complexity.
2. **Theorem 2 — Complete Zero-Gap Under-Regularization Phase Diagram:**
   - Proves exact Hilbert-space monotone descent thresholds $\gamma = \frac{1}{3}$ (convex `CRN`), $\beta = \frac{1}{6}$ (convex `GRN`), and sharp converse for nonconvex `CRN` ($\gamma = \frac{2}{3}$); exact period-2 orbit impossibility thresholds $\gamma = \frac{1}{4}$ (`CRN`) and $\beta = \frac{1}{8}$ (`GRN`) via the sharp tent-Hessian integral inequality; 1D global convergence throughout the non-monotone gaps $(\frac{1}{4}, \frac{1}{3})$ and $(\frac{1}{8}, \frac{1}{6})$; and open-basin exponential divergence $|x_k| = 2^k + O(1) \to \infty$ on a globally convex $C^{2,1}_1(\mathbb{R})$ objective with unique minimizer $x^* = 0$ for every $\gamma \le \frac{2}{135}$ (`CRN`) and $\beta \le \frac{1}{135}$ (`GRN`), alongside the tribonacci scaling-invariant root $\rho_T^3 - \rho_T^2 - \rho_T - 1 = 0$.
3. **Theorem 3 — Exact Rational 1-Step Contraction Curves & Expanded Hilbert-Space Basins:**
   - Derives the exact zero-gap closed-form rational 1-step contraction curves $\rho_{\mathrm{CRN}}^*(v) = \frac{2(1-v)(2-v^2)}{(1+v)(2-v)^2}$ and $\rho_{\mathrm{GRN}}^*(w) = \frac{w(3w^3+4w^2+w+1)}{(2w^2+1)^2}$ across all $\tau = M\|g_k\|/\mu^2 > 0$ on $\mathcal{F}_{\mu,M}^{(2)}(\mathbb{R})$ (analytically solving Rubbens et al. 2025 Fig. 14) with local expansions $\rho_{\mathrm{CRN}}^*(\tau) = \tau - 3\tau^2 + O(\tau^3)$ and $\rho_{\mathrm{GRN}}^*(\tau) = \sqrt{\frac{\tau}{2}} - 3(\frac{\tau}{2})^{3/2} + O(\tau^2)$.
   - Expands universal Hilbert-space strict gradient contraction basins to $\tau < 8 + 6\sqrt{2} \approx 16.49$ (`CRN`, $4.12\times$ wider than $\tau < 4$) and golden-ratio $\tau < \frac{2}{(\sqrt{\varphi}-1)^2} \approx 27.03$ (`GRN`, $54.06\times$ wider than Mishchenko's stated $\tau < \frac{1}{2}$ region and $35.38\times$ wider than $3 - \sqrt{5}$).
4. **Theorem 4 — Universal 1D/Quadratic Dominance & Bidirectional Unbounded `CRN`-vs-`GRN` Separations:**
   - Proves $\lambda_{\mathrm{GRN}} \ge \lambda_{\mathrm{CRN}}$ implies exact pointwise `CRN` dominance over `GRN` on every 1D convex function and every Hilbert-space convex quadratic, with an unbounded 1-step `CRN`-beats-`GRN` separation of $\Theta(K^{1/2})$ in objective/gradient and $\Theta(K^{1/4})$ in distance on 2D quadratics at $M = 1$.
   - Constructs the globally convex non-quadratic $f_K(x, y) = \frac{1}{6}|\frac{3}{5}x + \frac{4}{5}y|^3 + \frac{K}{2}y^2 \in \mathcal{F}_{0,1}^{(2)}(\mathbb{R}^2)$ proving an unbounded existential reverse `GRN`-beats-`CRN` separation ($\Theta(K^{1/2})$ distance at step 1; simultaneous $\Theta(K^{3/2})$ objective, $\Theta(K^{1/4})$ gradient, and $\Theta(K^{1/2})$ distance at step 2; $> 10^{14}\times$ objective ratio certified at $n = 1000$).
5. **Theorem 5 — Exact Inexact-Subproblem & Perturbed-Hessian Phase Transitions:**
   - Proves exact zero-gap relative-residual thresholds separating `CRN` and `GRN`: convex descent iff $\theta \le \frac{2}{3}$ (`CRN`) vs. $1 - \frac{1}{\sqrt{3}}$ (`GRN`), period-2 orbit impossibility & 1D global convergence iff $\theta < \frac{3}{4}$ (`CRN`) vs. $\frac{1}{2}$ (`GRN`), nonconvex `CRN` descent iff $\theta \le \frac{1}{3}$, and perturbed-Hessian thresholds $\delta = \frac{2}{3}$ (convex PSD descent), $\delta = \frac{3}{4}$ (convex PSD period-2 orbit), and $\delta = \frac{1}{6}$ (nonconvex `CRN` descent).

## Exact Verification

All 2,320 algebraic identities, Bernstein factorizations, pivoted $LDL^\top$ certificates, $\mathbb{Q}(\sqrt{d})$ checks, $C^{2,1}_M$ spline verifications, rational interval brackets, schema checks, and fail-closed negative controls run in pure Python 3 standard library with zero floating-point arithmetic (`float`/`complex`, `assert`, `/`, and `**` are statically banned by the AST self-audit):

```bash
./verify.sh
```

Expected output:

```text
ALL VERIFICATION CHECKS PASSED.
  0_ast_hygiene: 14 exact checks
  0_prior_art_json: 321 exact checks
  1_theorem1_multivariate_crn_descent: 270 exact checks
  2_theorem2_under_regularization: 511 exact checks
  3_theorem3_contraction_curves_and_basins: 510 exact checks
  4_theorem4_bidirectional_separations: 392 exact checks
  5_theorem5_inexact_and_perturbed_frontiers: 251 exact checks
  6_negative_controls: 51 exact checks
  TOTAL: 2320 exact checks
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–5 and explicit prior-art positioning.
- `verify.py` — Standalone zero-float `-O`-safe exact rational/quadratic-field verifier (`2,320` checks).
- `prior-art.json` — Structured 5-angle prior-art audit metadata (`step0-prior-art-v2`).
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
