# Exact Finite-Dimension Contraction, Rotation Phase Transitions, Bias & Period-2 Collapse, Effective-Rank Adaptation, Noisy Smoothing Ceilings, and 20-Pair Separations for Zeroth-Order Optimization

Self-contained mathematical proofs ([`proof.pdf`](proof.pdf)), exact zero-float rational verifier ([`verify.py`](verify.py)), and structured prior-art attribution ([`prior-art.json`](prior-art.json)) for six canonical zeroth-order and finite-difference optimization methods: Spherical 2-Point (`Sph-ZO`), Gaussian 2-Point (`Gauss-ZO` / `MeZO`), Rademacher `SPSA` (`Rade-SPSA`), Orthogonal $q$-Point (`Orth-q-ZO`), Central Coordinate Finite-Difference (`CD-FD`), and Forward 2-Point (`Fwd-ZO`).

## Main Results

1. **Theorem 1 — Finite-Dimension Contraction, Orthogonal $q$-Point Matrix Variance, & `SPSA` Rotation Phase Transition:** Exact finite-$d$ directional-derivative contraction frontier $\rho_\star^{\mathrm{dist}}(c, \kappa) = 1 - \frac{4\kappa}{c(\kappa+1)^2}$, exact matrix finite-population covariance identity $\operatorname{Cov}_{\mathrm{orth}, q}(M) = \frac{d-q}{d-1}\operatorname{Cov}_{\mathrm{iid\text{-}Sph}, q}(M)$, exact objective boundary $(2q - d + 2)\kappa \gtrless q + 2$, and exact `SPSA`-vs-`Sph` rotation phase transition $v_1^\top \operatorname{diag}(Q) v_1 = \frac{2L + \operatorname{tr}(Q)}{d + 2}$ ($\sin^2(2\theta_\star) = \frac{1}{2}$ in $d = 2$).
2. **Theorem 2 — Central vs. Forward Quadratic Variance Floors, Universal $C^{1,1}$ Bias Ceilings, & Period-2 Collapse:** Exact Wick sixth-moment Forward-ZO stationary variance floors vs. zero Central-ZO floor, deterministic $+1$-direction `Fwd-CD-FD` shift, universal zero-gap $C^{1,1}$ fixed-point bias ceilings $\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ (Central) and $\frac{\sqrt{\kappa}}{\sqrt{\kappa}+1}$ (Forward), and exact branchwise GD convergence vs. Central-FD flip bifurcation at $\eta_{\mathrm{flip}} = \frac{2}{\sqrt{\mu L}}$ with attracting period-2 orbits on $\big(\frac{2}{\sqrt{\mu L}}, \min(\eta_{\mathrm{GD}}(\kappa), \frac{\sqrt{6}}{\sqrt{\mu L}})\big)$.
3. **Theorem 3 — Effective-Rank (`MeZO`) Spectral Adaptation, Exact $d$-Step Moment Recurrence, & Isotropic Scalar-$c$ Barrier:** Exact two-regime $C^1$-matched 1-step frontier across realizable effective rank $r \in [1 + \frac{d-1}{\kappa}, d - 1 + \frac{1}{\kappa}]$, strict trace-regime `Sph-ZO` dominance vs. balanced-regime `Rade-SPSA` reversal, exact $d$-step transition matrix $\|B_\eta^d\|_1$ crossovers vs. `CD-FD`, and isotropic unbiased scalar-$c$ 2-point barrier $(1 - \frac{1}{c})^d \ge \frac{1}{4}$.
4. **Theorem 4 — Noisy-Oracle Stationary Quadratic MSE vs. Pointwise 1D Gradient-MSE Ceilings:** Exact $(2q - 1)\times$ `Orth-q-ZO` noise stabilization, `Forward-ZO` vs. `Central-ZO` $4\times$ oracle variance & $\Theta(\sigma)$ stationary floor, and exact class-wide $C^{1,1}$ ($\frac{\sqrt{2}}{4}(L-\mu)\sigma$) vs. $C^{2,1}_M$ ($\frac{3^{1/3}}{4}M^{2/3}\sigma^{4/3}$) pointwise unit-direction ceilings with feasible $\delta^2$ windows.
5. **Theorem 5 — Complete 20-Pair Ordered Strict Separations:** Pure-rational witnesses certifying all 20 ordered pairs across `{Sph-ZO, Gauss-ZO, Rade-SPSA, CD-FD, Fwd-ZO}` under unified objective metrics.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

`verify.py` uses only the Python 3 standard library with exact `int` / `Fraction` arithmetic (zero floating-point operations, `1,742` exact checks across 8 sections).

## License

MIT — see [`LICENSE`](LICENSE).
