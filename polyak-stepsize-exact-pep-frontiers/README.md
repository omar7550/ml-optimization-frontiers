# Exact PEP Frontiers, Refutation of Huang–Qi (arXiv:2407.04914v1) Theorem 3 Eq. (32), Over-Relaxation Phase Transitions, Inexact-$f_\star$ Bifurcations, Non-Monotonicity Ceilings, Two-Sided Separations, and Finite-Sum SPS Curvature-Bias Laws for the Polyak Stepsize Method

Self-contained mathematical proofs (`proof.pdf`), prior-art audit (`prior-art.json`), and zero-float pure-stdlib rational verifier (`verify.py`) establishing five exact, zero-gap theorems for the over-relaxed Polyak stepsize method and Stochastic Polyak Stepsize (`SPS`).

## Main Results

1. **Theorem 1 — Exact 3-Regime Over-Relaxed Distance Frontier, Refutation of Huang–Qi (`arXiv:2407.04914v1`, Theorem 3, Eq. (32), §3.2), & Rank-1 `LDL^T` Objective Frontier:**
   - Proves the exact 3-branch distance frontier across all $\kappa > 1, \gamma > 0$ ($\dim(\mathcal{H}) \ge 2$), identifying the Tribonacci boundary $\kappa_T = s_T^2 \approx 3.3830$ ($s_T^3 = s_T^2 + s_T + 1$) and **explicitly refuting Huang & Qi (`arXiv:2407.04914v1`, Theorem 3, Eq. (32), §3.2)** across the entire pocket $1 < \kappa < \kappa_T$, $0 < \gamma < \gamma_-(\kappa)$, including classical Polyak ($\gamma = 1$) for $1 < \kappa < \kappa_1^\star \approx 2.2290$ ($s_1^\star \approx 1.4930$; at $\kappa = 2, \gamma = 1$, exact supremum $(2 - \sqrt{2})^2 > 1/3$, certified rationally by a 1D $C^{1,1}$ two-piece quadratic achieving $1681/4900 > 1/3$).
   - Proves the exact non-quadratic stability phase transition $\rho_d(\kappa, \gamma) < 1 \iff 0 < \gamma < 2 + 2/\sqrt{\kappa}$, and via an exact rank-1 $3\times 3$ `LDL^T` Gram certificate establishes the exact objective frontier $1 - \gamma + \frac{(\kappa+1)^2}{16\kappa}\gamma^2$ on $\gamma \in [\frac{8\kappa}{(\kappa+1)^2}, 2]$, uniquely minimized at $\gamma_f^\star(\kappa) = \frac{8\kappa}{(\kappa+1)^2}$ (while distance-optimal $\gamma = 2$ spikes objective value by $\frac{(\kappa-1)^2}{4\kappa}$).
2. **Theorem 2 — Exact Inexact-$f_\star$ Bifurcation Diagram & Clipped-Polyak $\alpha_{\max} = 2/L$ Phase Transition:**
   - Complete 4-regime under-estimation ($\hat{f} = f_\star - \Delta$) bifurcation with unique symmetric period-2 cycle $\pm x_\gamma$, $(\gamma, \Delta)$-independent effective step $2/a$, and Floquet multiplier $(3 - \gamma)^2$ (quartic 2-step return map at $\gamma = 3$); over-estimation ($\hat{f} = f_\star + \Delta$) stall, finite-step interior penetration, and continuum of positive 2-cycles at $\gamma = 2$.
   - Sharp clipped-Polyak transition at $\alpha_{\max} = 2/L$: every $\alpha_{\max} < 2/L$ yields global $Q$-linear convergence to exact $x_\star$ with **zero $\Delta$-error floor** for arbitrary $\Delta \ge 0$ (rank-1 `LDL^T` cocoercivity), whereas for $\Delta > 0$, $\alpha_{\max} = 2/L$ traps small iterates in period-2 orbits and $\alpha_{\max} > 2/L$ makes $x_\star$ locally repelling on the exact clip neighborhood $(2L\alpha_{\max} - \gamma)Lx^2 \le 2\gamma\Delta$.
3. **Theorem 3 — Exact Non-Monotonicity Ceilings & Composite Monotone Lyapunov Restoration:**
   - Exact objective monotonicity cutoff $\gamma \le \min(2, \frac{16\kappa}{(\kappa+1)^2})$ ($\kappa \le 7 + 4\sqrt{3}$ at $\gamma = 1$, $\kappa \le 3 + 2\sqrt{2}$ at $\gamma = 2$) and exact quadratic gradient-norm monotonicity cutoff $\gamma \le \frac{4\kappa}{(\kappa - \sqrt{\kappa} + 1)^2}$ ($\kappa \le \phi^4 = \frac{7+3\sqrt{5}}{2}$ at $\gamma = 1$), separating gradient-norm spikes from objective monotonicity on $(\phi^4, 7+4\sqrt{3}]$.
   - Universal composite energy restoration $E_\lambda(x) = (f(x) - f_\star) + \lambda\|x - x_\star\|^2$ on $\mathcal{F}_{0,L}$ for every $\gamma \in (0, 2)$ and $\lambda \ge \frac{L\gamma}{2(2-\gamma)}$, contrasted with exact impossibility of any finite $\lambda > 0$ at $\gamma = 2$ on $\mathcal{F}_{0,L}(\mathbb{R})$.
4. **Theorem 4 — Exact Two-Sided Quantitative Separations (`Polyak` vs. `ELS` vs. Optimal Constant-Step `GD*`):**
   - Exact distance-vs-objective duality between $\gamma = 2$ Polyak and Exact Line Search (`ELS`), proving $2\times$ asymptotic distance speedup $\lim_{\kappa \to \infty}\frac{1 - \rho_d^{\mathrm{Polyak}(2)}(\kappa)}{1 - \rho_d^{\mathrm{ELS}}(\kappa)} = 2$ alongside exact-rational four-way single-instance metric reversals in $\mathcal{Q}_{1, 10}(\mathbb{R}^2)$.
5. **Theorem 5 — Exact Finite-Sum `SPS` Over-Relaxation Frontier & Fixed-$\gamma$ Curvature-Bias Laws:**
   - Exact interpolating 1-step contraction frontier $\rho_d(\kappa, \gamma)$ ($\dim(\mathcal{H}) \ge 2$), unclipped non-interpolating contraction-plus-neighborhood corollary, and exact closed-form fixed-$\gamma \in (0, 4)$ random stationary and deterministic cyclic period-2 laws on heterogeneous-curvature quadratics, sharing the irreducible $\gamma \to 0^+$ curvature-bias floor $\frac{(\kappa-1)^2}{4\kappa}\sigma_f^2 > 0$.

## Verification

Requires Python 3 (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
```

Runs **2,873 exact checks** across six sections (`2203, 133, 93, 112, 227, 105`) including exact rational `LDL^T` factorizations, 3-point THG interpolation certificates, rational Huang–Qi counterexample witnesses, AST hygiene audit, and schema negative controls.

## Files

- `proof.pdf` — Full self-contained theorem statements and proofs.
- `verify.py` — Standalone zero-float Python 3 standard-library verifier.
- `prior-art.json` — Structured five-venue literature audit and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
