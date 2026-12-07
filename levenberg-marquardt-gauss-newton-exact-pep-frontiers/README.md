# Levenberg–Marquardt & Gauss–Newton Exact PEP Frontiers

Self-contained mathematical monograph (`proof.pdf`), structured prior-art dossier (`prior-art.json`), and zero-float rational verifier (`verify.py`, **1,012 exact checks**).

## Summary of Main Results

1. **Theorem 1 — Exact `LM` PEP Contraction Frontiers, 1-Step $LDL^\top$ Certificates, & Global Descent Thresholds:**
   - Exact $K$-step linear least-squares distance, objective, and gradient contraction frontiers with 1-step pivoted rational $LDL^\top$ Gram certificates; exact universal nonlinear descent threshold $\lambda_{\mathrm{desc}}^{\mathrm{univ}} = \frac{M r}{2}$ and codomain-dimension bifurcation ($m=1$ vs. $m \ge 2$).
2. **Theorem 2 — Nonzero-Residual Curvature Bifurcation, Non-Commuting Stability LMIs, Minimax Damping, & Complete Period-2 Analysis:**
   - Unclipped linearized exponential stability LMI $2\lambda I + J_*^\top J_* - S_* \succ 0$ (including stable `GN` at $\lambda = 0$), paired spectral-radius $LDL^\top$ LMIs, minimax damping $\lambda^\star = s_{\max}/2$ vs. stabilization floor $\frac{\rho_{\mathrm{res}}-1}{\rho_{\mathrm{res}}+1}$, and complete two-point period-2 classification including asymmetric cycles ($D > 4$) and the exact neutral endpoint expansion $R(R(1+h)) = 1 + h - \frac{16}{9}h^3 - \frac{8}{27}h^4 + O(h^5)$ at $D = 4$.
3. **Theorem 3 — Zero-Residual Singular-Jacobian Damping-Exponent Phase Transition Across All $\delta \ge 0$:**
   - Complete trapezoidal 1-step exponent law $q(\delta) = \min(1+\delta, 2, 4-\delta)$ across $\delta \in [0, 4)$ plus $\delta \ge 4$ macroscopic escape ($\mathrm{dist} = \Theta(\varepsilon^{2-\delta/2})$ vs. $|u_1| = \Theta(\varepsilon^{4-\delta})$), uniform 1-step sharpness over $F_\alpha(x, y) = (u, u^2 + \alpha u y)$, and exact isolated-singularity transition at $\delta = 1$ on $F(x) = x^2$.
4. **Theorem 4 — Acceptance-Ratio Phase Transition, Infinite Period-2 Damping Chattering, `GN` Divergence vs. `LM` Monotonicity, & Gradient-Norm Spike Ceilings:**
   - Universal acceptance threshold $\lambda_{\mathrm{acc}}^{\mathrm{univ}} = \frac{M r}{2(1-\eta_1)}$, exact all-$k$ 50%-rejection period-2 damping chattering band (both sign-preserving and sign-flipping), double-exponential `GN` blow-up vs. monotone `LM` on $\frac{x}{1+|x|}$, and exact 1D/isotropic accepted-step gradient spike ceiling $1 + \frac{Mr}{\lambda}$ vs. unbounded 2D anisotropic separation.
5. **Theorem 5 — Complete 12-Direction Bidirectional Four-Way Separations (`LM` vs. `GN` vs. `GD` vs. Full `Newton`):**
   - Zero-float rational witnesses separating all 6 unordered pairs in all 12 ordered directions across `{LM, GN, GD, Full Newton}`.

## Verification

Requires Python 3.12+ (standard library only, zero floating-point arithmetic):

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

The paper is shipped exclusively as [`proof.pdf`](./proof.pdf).
