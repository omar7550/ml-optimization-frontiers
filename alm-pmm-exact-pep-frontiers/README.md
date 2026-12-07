# Exact PEP, 3D Linearized-ALM Stability Region, Critical-Damping PMM Acceleration, and Weakly Convex Penalty-Threshold Frontiers

Self-contained mathematical proofs (`proof.pdf`), prior-art audit (`prior-art.json`), and zero-float pure-stdlib rational verifier (`verify.py`) establishing four exact, zero-gap theorems for equality-constrained optimization with Exact Augmented Lagrangian Method (`ALM`), Linearized Augmented Lagrangian Method (`L-ALM`), and the Proximal Method of Multipliers (`PMM`).

## Main Results

1. **Theorem 1 — Exact Over-Relaxed ALM PEP Frontiers, Golden-Ratio Dual-Gap Optimum, Signed Primal Sandwich, & Super-Relaxation:**
   - Exact closed-form rational `LDL^T` / SOS certificates for over-relaxed $\tau$-ALM across all $N \ge 1$ and $\tau \in (0, \sqrt{2}]$, plus a two-sided signed primal objective gap sandwich with zero-gap negative attainment.
   - Complete $N = 2$ dual-suboptimality curve across all $\tau \in (0, 2)$, proving distinct unique minimax optima $\tau^\star_{\mathrm{feas}}(2) = \sqrt{2}$ (feasibility) versus the golden ratio $\tau^\star_{\mathrm{dual}}(2) = \phi = \frac{1+\sqrt{5}}{2}$ (dual suboptimality) via exact rank-1/rank-2 `LDL^T` Gram certificates.
   - Universal primal-residual monotonicity versus $(0, 1]$/$(1, 2)$ infinite-ratio dual-gap rebound and dual-domain exit dichotomy, plus exact Moreau-envelope $\mathcal{F}_{\mu, L}$ contraction transfer with optimal $\tau^\star > 2$ whenever $\rho < \frac{\sqrt{\mu L}}{\sigma_{\min}(A)\sigma_{\max}(A)}$.
2. **Theorem 2 — Exact 3D Linearized-ALM Stability Region & Bidirectional Separation from Exact ALM:**
   - Exact `LDL^T`-certified augmented-Lagrangian Lyapunov proof establishing global convergence across the full nonpolyhedral 3D stability region $\eta L + (1 + \tau/2)\eta \rho \|A\|^2 < 2$ for all $\tau \in (0, 2]$ (including smooth composite $\alpha > 0$ and the exact $\tau = 2$ face where exact ALM fails with period-2 orbits), matched with zero gap by exact rational period-2 boundary orbits and exponential divergence in the exterior $\alpha + (1 + \tau/2)\beta > 2$.
   - Bidirectional separation from exact ALM and an exact algebraic obstruction ruling out any 1-step quadratic-plus-value Lyapunov using $(G_0, G_1)$ for general convex $g$ when $\tau > 2$.
3. **Theorem 3 — Exact PMM Critical-Damping $2\times$ Spectral Acceleration, Non-Normality Gap, & Bidirectional Separations:**
   - Closed-form spectral radius curve proving primal proximal regularization strictly accelerates exact ALM in spectral radius for all $\sigma > \frac{r(r+2)}{(1+r)h}$, uniquely minimized at critical damping $\sigma^\star = \frac{4\rho a^2}{h^2}$ with $\rho_{\mathrm{PMM}}(\sigma^\star) = \frac{1}{1+2r} < \frac{1}{1+r} = \rho_{\mathrm{ALM}}$ (up to $2\times$ spectral-radius speedup).
   - Exact 1-step $M$-metric non-normality gap, global `LDL^T`-certified $Q$-linear $M$-metric contraction, universal geometric-vs-$\Omega(k^{-1/2})$ separation on $\ker(A)$ over all finite $\sigma > 0$, and exact $k = 1 \to 2$ infinite-ratio primal-infeasibility rebound under PMM vs. universal monotonicity under exact ALM.
4. **Theorem 4 — Exact Weakly Convex Penalty-Threshold $\frac{2}{2-\tau}$ Divergence Gap, Matrix-Congruence Class Ceiling, & Exact Rescue Mechanisms:**
   - Arbitrary-dimension ($n \ge m \ge 1$) phase transition under tangent SOSC $\mu_T > 0$: subproblem strong convexity holds iff $\rho > \rho_{\mathrm{sub}}(H, A)$, whereas when $\omega_1 < 0$ ($\rho_{\mathrm{sub}} > 0$), $\tau$-ALM converges globally iff $\tau \in (0, 2)$ and $\rho > \rho_{\mathrm{crit}}(\tau) := \frac{2}{2-\tau}\rho_{\mathrm{sub}}(H, A)$ (with exact non-symmetric spectral-basis classification of period-2 cycling and divergence).
   - Exact closed-form matrix-congruence LMI certifying $\sup \rho_{\mathrm{sub}} = \frac{\gamma L}{\mu_T \sigma_A^2}$ ($m < n$) and $\frac{\gamma}{\sigma_A^2}$ ($m = n$), attained with zero gap by a rational 2D witness.
   - Two exact rescue mechanisms inside the divergent gap $(\rho_{\mathrm{sub}}, 2\rho_{\mathrm{sub}}]$: dual under-relaxation $\tau < \frac{2(\rho + \omega_1)}{\rho}$ and nonconvex PMM with exact Jury threshold $\sigma < \frac{4}{a^2(2\rho_{\mathrm{sub}} - \rho)}$.

## Verification

Requires Python 3 (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
```

Runs **868 exact checks** across five sections (`222, 134, 96, 102, 314`) including exact rational `LDL^T` factorizations, witness trajectories, AST hygiene audit, and schema negative controls.

## Files

- `proof.pdf` — Full self-contained theorem statements and proofs.
- `verify.py` — Standalone zero-float Python 3 standard-library verifier.
- `prior-art.json` — Structured five-venue literature audit and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
