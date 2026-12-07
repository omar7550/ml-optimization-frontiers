# Exact PEP Frontiers for BFGS, L-BFGS, and DFP

Exact, zero-floating-point mathematical proofs and rationalized verification certificates for **BFGS**, **L-BFGS**, and **DFP** on smooth strongly convex functions ($\mathcal{F}_{\mu, L}$) and strongly convex quadratics ($\mathcal{Q}_{\mu, L}$).

## Highlights

1. **Theorem 1 (Unit-Step `BFGS` Exact Period-4 Limit Cycles & Non-Monotonicity Frontiers):** Closed-form characterization of exact unit-step 1D `BFGS` non-monotonicity and period-4 cycles on $\mathcal{F}_{\mu, L}$ (including the sharp $\kappa = 2$ transition, exact rational `C^{1,1}` Huber-spline witnesses, and 2D unit-step ascent frontiers).
2. **Theorem 2 (Exact Spectral Minimax Duality & Rank-2 Contraction Laws):** Exact rationalized spectral bounds for `BFGS` vs. `DFP` Hessian updates, establishing exact dual worst-case condition-number evolution and rationalized `LDL^T` PSD certificates.
3. **Theorem 3 (Strong-Wolfe & Exact Line Search `BFGS` Frontiers on $\mathcal{F}_{\mu, L}$):** Exact 1-step and multi-step `THG`-interpolated `BFGS` contraction and non-monotonicity frontiers under exact line search and strong Wolfe conditions, certified over $\varepsilon \in (0, 1/10]$ via exact rational Bernstein-basis positivity of all 12 interpolation polynomials.
4. **Theorem 4 (Exact Closed-Form Multi-Way Separations — `BFGS` vs. `L-BFGS(m=1, 2)` vs. `DFP`):** Exact rational-function-field $\mathbb{Q}(\kappa)$ proofs of leading asymptotic separation ratios ($\frac{1}{4}\kappa^2$, $\frac{1}{4}\kappa^4$, and $\kappa^2$ under $B_0 = L I$), closed-form reversed $\Theta(\kappa^2)$ separation where `DFP` beats `BFGS` for all $\kappa > 1$ under $B_0 = \mu I$, and 3D memory-forgetting separations between full `BFGS`, `L-BFGS(m=2)`, and `L-BFGS(m=1)`.
5. **Theorem 5 (Powell Damping & Curvature-Noise Breakdown Frontiers):** Exact rational thresholds for Powell-damped `BFGS` under negative/degenerate curvature and exact rational noise-floor breakdowns.

## Verification

Requires Python 3.12+ (standard library only; zero floating-point operations, zero external dependencies):

```bash
./verify.sh
```

`verify.py` executes **1,037 exact checks** across 6 sections (`396, 215, 200, 59, 101, 66`) under `python3 -B -I -O -W error` using pure `int` and `fractions.Fraction` arithmetic, exact rational polynomials in $\mathbb{Q}(\kappa)$, exact Bernstein-basis certificates, pivoted `LDL^T` PSD factorizations, AST purity self-audits, and fail-closed negative controls.

## Files

- `proof.pdf` — Complete mathematical statements, proofs, and prior-art demarcation.
- `verify.py` — Standalone zero-float pure-stdlib exact verifier (`1,037` checks).
- `prior-art.json` — Structured 5-venue prior-art and pedigree manifest.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
