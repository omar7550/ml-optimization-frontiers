# Exact PEP, Descent Phase Transitions, Lifted-Lyapunov Contraction Laws, and Two-Sided Separations for Nonlinear Conjugate Gradient Methods

Self-contained proofs and a pure-Python zero-float exact rational verification suite (`1,559/1,559` checks across 5 sections) establishing exact non-quadratic performance estimation (PEP) frontiers, strong-Wolfe and fixed-step descent phase transitions, unified lifted-Lyapunov contraction laws versus fixed-step divergence, and exact two-sided separations across all six classical nonlinear conjugate gradient (NCG) formulas (`FR`, `DY`, `PRP`, `PRP+`, `HS`, `HS+`) on smooth strongly convex functions $\mathcal{F}_{\mu, L}(\mathcal{H})$.

## Main Theorems

1. **Theorem 1 (Exact 2-Step Non-Quadratic Anti-Acceleration Frontier in $\dim(\mathcal{H}) \ge 2$):**
   - Establishes 2-step exact-line-search coincidence across all six methods (`FR = DY = PRP = HS = PRP+ = HS+`), proves the matching upper bound $\rho_2^{\mathrm{NCG}}(\kappa) \le \frac{4\varepsilon^4}{(1+\varepsilon^2)^2}$ via explicit closed-form symbolic rank-1 $3\times 3$ and rank-2 $4\times 4$ `LDL^T` Gram factorizations for all $0 < \mu < L$, and certifies a closed-form 1-parameter integer-polynomial 4-point Taylor–Hendrickx–Glineur (THG) family in $\mathcal{F}_{1-\varepsilon, 1+\varepsilon}(\mathbb{R}^2)$ (extended to any $\dim(\mathcal{H}) \ge 2$) for all $\varepsilon \in (0, 1/10]$ establishing the exact asymptotic anti-acceleration constant
     $$\lim_{\kappa \to 1^+} \frac{\rho_2^{\mathrm{NCG}}(\kappa)}{\rho_2^{\mathrm{SD}}(\kappa)} = 4$$
     alongside explicit exact-rational $\mathbb{R}^2$ witnesses showing $\rho_2^{\mathrm{NCG}}(\kappa) > \rho_2^{\mathrm{SD}}(\kappa)$ across $\kappa \in \{3/2, 2, 3, 4\}$.

2. **Theorem 2 (Strong-Wolfe and Fixed-Step Descent Phase Transitions for All Six Formulas):**
   - **Strong Wolfe ($0 < c_1 < \sigma < 1$):** Packages the $\kappa$-independent finite-$k$ `FR` threshold $\sigma_k^*$ solving $1 - 2\sigma + \sigma^{k+1} = 0$ ($\sigma_2^* = \frac{\sqrt{5}-1}{2}$), proves step-1 strict ascent $+\sigma^3\|g_0\|^2$ for `PRP`/`PRP+` and step-1 stall for `HS`/`HS+` on 1D quadratics, and proves the exact 2D quadratic identity $\langle g_2, d_2^{\mathrm{HS}} \rangle = 2 s_0(\varepsilon^2 s_1 - (1+\varepsilon^2) s_0)$ yielding $\sigma$-independent step-2 strict ascent $\frac{\varepsilon^2}{4+\varepsilon^2} > 0$ for both `HS` and `HS+` at every $\kappa > 1$ and $\sigma \in (0, 1)$.
   - **Fixed Step ($\alpha = h/L$):** Proves via an exact rank-1/rank-0 `LDL^T` cocoercivity identity that `PRP+` collapses identically to gradient descent for all $\alpha_k \in (0, 1/L]$ on $\mathcal{F}_{0,L}(\mathcal{H})$ (and `HS+` on $\mathcal{F}_{\mu, L}$ for $\mu > 0$, plus $\mathcal{F}_{0,L}$ under zero-denominator restart); derives the exact 2-step `FR` phase-transition curve $B_{\mathrm{FR}}(\kappa, h) = h(2 - h/\kappa)^2 - (3 - h/\kappa)$ (giving the golden-ratio-squared canonical threshold $\kappa_2^* = \phi^2 = \frac{3+\sqrt{5}}{2}$ at $h = 1$ and universal cutoff $h_2^* = \frac{3}{4}$ across all $\kappa > 1$), attained on $\gamma_1 \ge 0, h/\kappa < 1, h(2-h/\kappa) \ne 1$ and realized as a limiting supremum as $L' \uparrow L$ on $h(2 - h/\kappa) = 1$; and certifies a 3-point THG witness where untruncated `HS` suffers step-2 strict ascent at $\alpha = 1/L$ already at $\kappa = 2$.

3. **Theorem 3 (Unified Lifted-Lyapunov Contraction Laws vs. Fixed-Step `DY` Geometric Blowup):**
   - Introduces the lifted-Lyapunov potentials $\Phi_k = (f(x_k) - f_\star)\|d_k\|^2/\langle g_k, d_k \rangle^2$ (for $\lambda$-damped standard-Wolfe `DY`, $\lambda \in [0, 1]$) and $\Psi_k$ (for $\lambda$-damped strong-Wolfe `FR`, relaxing Al-Baali's condition to $2\lambda\sigma < 1$), proving global $Q$-linear convergence for every $\lambda \in [0, 1)$ and explicit globally converging decay $(1 + N(1-\eta))^{-\eta/(1-\eta)} \to 0$ at $\lambda = 1$ (eliminating the positive-floor stall of the 1-step product bound under exact line search).
   - Contrasts this with an exact 1D $C^{1,1}$ symmetric two-kink Huber-quadratic induction showing undamped fixed-step `DY` maintains strict descent at every step yet diverges geometrically with pair-alternating $(+,+,-,-)$ iterate signs for every $\kappa > 2$ and every $0 < \alpha\mu < \min(1, \frac{(\kappa-2)(3\kappa-2)}{2\kappa(\kappa-1)})$ (including every $\kappa \ge 3$ and every $\alpha \in (0, 1/L]$).

4. **Theorem 4 (Exact Two-Sided Quantitative Separations):**
   - Establishes exact-rational, zero-float separations from $d_0 = -g_0$ across all three step-size regimes: (i) exact line search in $\mathcal{F}_{1, 5}(\mathbb{R}^2)$ where `FR`/`DY` breaks the universal `PRP`/`HS` obliqueness ceiling $9/5$ ($41/16 > 9/5$) and jams ($41/25$) while `PRP`/`HS` executes exact auto-restart ($\beta_1 = 0$); (ii) strong Wolfe $\sigma \in (0, 1/2)$ on quadratics; and (iii) canonical fixed step $\alpha = 1/L$ separating `PRP+`/`HS+` (exact GD rate $(1-1/\kappa)^2$), `DY` (geometric blowup for $\kappa \ge 3$), `FR` (step-2 ascent past $\kappa_2^* = \phi^2$), and `HS` (step-2 ascent at $\kappa = 2$).

## Reproducing Verification

Requires Python 3 (standard library only; zero floats, zero `assert`, zero `/` or `**`, `-O`-safe, fail-closed):

```bash
./verify.sh
```

Expected output:

```text
ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED
  sec1_theorem1_2step_anti_acceleration: 188
  sec2_theorem2_descent_phase_transitions: 614
  sec3_theorem3_lifted_lyapunov_and_dy_blowup: 622
  sec4_theorem4_two_sided_separations: 52
  sec5_ast_json_and_negative_controls: 83
  TOTAL: 1559
```

## Files

- `proof.pdf` — Full self-contained mathematical proofs and prior-art attribution.
- `verify.py` — Pure-stdlib exact rational verification suite (`fractions.Fraction`, `LDL^T`, integer-polynomial THG certificates, strict JSON schema validator with `urlsplit`, and fail-closed negative controls).
- `prior-art.json` — Structured five-venue prior-art audit and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entry point (`python3 -B -I -O -W error verify.py`).
- `LICENSE` — MIT License.
