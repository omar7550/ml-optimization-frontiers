# EM, MM, Alternating Minimization, & Block Coordinate Descent Exact PEP Frontiers

Exact zero-float Performance Estimation Problem (PEP), over-relaxation phase transitions, Powell-type 3-block cycling witnesses, Gaussian-mixture SNR bifurcations, and bidirectional rational separations for Expectation-Maximization (`EM`), Majorization-Minimization (`MM`), and Alternating Minimization / Block Coordinate Descent (`BCD`), anchored to Dempster, Laird, & Rubin (1977), Powell (1973), and Wu (1983).

## Main Results (`proof.pdf`)

1. **Theorem 1 — Two-Block AM, Simultaneous Block-Jacobi, Relative-Smoothness MM, & Over-Relaxed AM / Young-SOR Frontiers:** Establishes the exact zero-gap $K$-cycle quadratic `2-BCD` law $\rho^{4K-2}$ ($\rho^4$ on the $y$-optimal manifold) vs. Simultaneous Block-Jacobi $\rho^{2K}$, block-rescaling covariance with two-sided $\kappa(H)$ bounds, a closed-form rank-2 three-point `LDL^T` factorization of quadratic-surrogate `MM`, and the sharp non-quadratic $C^{1,1}$ over-relaxation monotonicity collapse threshold $\omega_{\mathrm{mon}}(\kappa) = 1 + 1/\sqrt{\kappa}$.
2. **Theorem 2 — $B = 2$ vs. $B = 3$ Non-Convergence Phase Transition, Polynomial & Dyadic Powell Cycles, & Proximal Thresholds:** Contrasts 2-block $C^1$ stationarity against two explicit pure-rational 3-block witnesses: a coercive degree-4 $C^\infty$ polynomial 6-cycle and a globally coercive, globally $C^{1,1}$ squared-collar dyadic Powell witness ($L_{\mathrm{glob}} = 8$, exact first drop $2c + \frac{81}{4}c^2$), plus the exact 1-step proximal crossing barrier $\tau_{\mathrm{cross}}(c) = c/(2 + 4c)$ vs. permanent non-separable nonsmooth stalling.
3. **Theorem 3 — Linear-Gaussian EM Missing-Information Law, Minimax Over-Relaxed EM, & 2-GMM Escape Threshold:** Certifies exact `LDL^T` missing-information contraction and KL-surplus Lyapunov descent, isolates the zero-missing-information $2\times$ constant-$\omega$ speedup cap, and proves the exact finite-step escape boundary $\omega_{\mathrm{esc}}(\theta_0) = 2\theta_0 / (\theta_0 - \tanh\theta_0)$ and unique positive root $\theta_{\mathrm{esc}}(\omega)$ on 1D symmetric 2-GMM.
4. **Theorem 4 — Symmetric 2-GMM SNR Phase Transitions & Banach-Certified 3-GMM Spurious Local Optimum:** Proves strict Stein spectral separation $\lambda_\parallel(s) < \lambda_\perp(s)$ for all $s > 0$, the global unshifted zero-SNR bracket $(\theta_0^{-2} + 2t)^{-1/2} \le \theta_t \le (\theta_0^{-2} + t)^{-1/2}$ via Cauchy–Schwarz + Stein, and a zero-float real-cube Banach-contraction strict local maximum ($\|DM\|_\infty < 10^{-5}$, suboptimality gap $> 11/10$) for 3-component 1D GMM EM.
5. **Theorem 5 — Bidirectional Pure-Rational Separations Across Named Pairings:** Exhibits explicit pure-rational infinite families separating `2-BCD`/`EM` vs. `GD`, `GD` vs. 3-block `AM` and nonsmooth `2-BCD`, `AEM` vs. classical `EM`, and `MM`/scale-mixture `EM` vs. pure `Newton`.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

The standalone verifier [`verify.py`](verify.py) uses only the Python 3 standard library (`fractions.Fraction` and outward-rounded integer-interval arithmetic, zero floats, zero `assert`, zero `/` or `**` operators) and executes **2,039 exact checks** cleanly under `python3 -B -I -O -W error`.

## Files

- `proof.pdf` — Complete self-contained mathematical paper
- `verify.py` — Standalone zero-float exact rational, `LDL^T`, & interval verifier
- `verify.sh` — Reproducible verification entry point
- `prior-art.json` — Five-venue prior-art audit and claim-level novelty classification
- `CHECKSUMS.sha256` — SHA-256 digests of all module files
- `LICENSE` — MIT License
