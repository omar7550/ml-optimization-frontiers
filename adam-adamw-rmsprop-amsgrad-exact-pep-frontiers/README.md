# Adam, AdamW, RMSProp, & AMSGrad: Exact PEP Frontiers, Non-Convergence Bifurcations, Decoupled Weight Decay, Period-2 Stability, & Multi-Way Separations

Complete mathematical proofs are provided in [`proof.pdf`](./proof.pdf), structured prior-art records in [`prior-art.json`](./prior-art.json), and an independent pure-stdlib zero-float rational/quadratic-field/interval verifier in [`verify.py`](./verify.py) (**2,044 exact checks** across eight sections).

## Overview of Results

1. **Theorem 1 (Exact $(\beta_1, \beta_2, n)$ Finite-Sum Periodic Drift Score & Phase Boundary):** Establishes an exact $n = 2$ vs. $n \ge 3$ phase transition on the canonical cyclic linear finite-sum family ($S > 0$ for all $(\beta_1, \beta_2) \in [0, 1)^2 \setminus \{(0, 0)\}$ at $n = 2$, vs. Chebyshev-sum wrong-direction drift $S < 0$ for every $n \ge 3$ near $r \to (n-1)^+$); derives the exact $n = 3$ algebraic phase boundary $Q_3(\beta_2, r) = 0$ ($\beta_{2,\mathrm{crit}}(3, 3) \in (\frac{4723}{10000}, \frac{1181}{2500})$), exact $\beta_2 = 0$ threshold $\beta_{1,\mathrm{safe}}(3, 3) = \frac{-5+\sqrt{85}}{10}$, explicit all-$\beta_2$ sufficient momentum-safe region $\beta_1 \ge \frac{1}{r-1}$, general-$n$ rational thresholds, and a smooth $\kappa = 1$ quadratic finite-sum wrong-sign frozen-gradient equilibrium in $(\frac{3}{10}, \frac{1}{3})$ certified via outward-rounded interval trajectory from $(x_0, v_0) = (-\frac{1}{3}, 1)$ to $x_{1050} \in (\frac{3}{10}, \frac{1}{3})$.
2. **Theorem 2 (Exact `AdamW` vs. `Adam-L2` Fixed-Point, Implicit Barrier, & Linear Stability Phase Diagram):** Derives the exact `AdamW` quadratic-field/rational fixed point $x_i^{\mathrm{W}}(\epsilon)$ and $\epsilon \to 0^+$ $\ell_\infty$-clipping limit, log-barrier potential $\Psi_{\lambda,\epsilon}(x)$, exact coupled $3\times 3$ Jacobian cubic $P_{\mathrm{W}}(z)$ vs. decoupled `Adam-L2`, a single closed-form necessary and sufficient `RMSPropW` linear stability inequality $\gamma_i < \frac{(2-\eta\lambda)(1+\beta_2)}{2\beta_2+\theta_i(1-\beta_2)}$ proving curvature-independent boundary stabilization down to $\epsilon = 0$, and exact $\epsilon = 0$ `SignGD-W` period-2 existence thresholds.
3. **Theorem 3 (Exact Variable-Metric $LDL^\top$ PEP Certificates & Momentum Overshoot Ceilings):** Constructs exact rank-$\le 1$ pivoted rational $LDL^\top$ co-coercivity certificates yielding an additive-decrement variable-metric contraction law on $\mathcal{F}_{\mu, L}(\mathbb{R}^d)$, attained coordinate-wise descent-plus-overshoot laws, `AMSGrad` monotone-metric telescoping and global linear Lyapunov rates for $\epsilon > \eta L/2$ vs. a steady-state periodic `RMSProp` weight-variation obstruction, and exact attained Cauchy–Schwarz momentum overshoot ceilings $M_k(\beta_1, \beta_2)$, 2-step bias-corrected $\hat{M}_1^2 = 1 + \frac{(\beta_2-\beta_1)^2}{\beta_2(1+\beta_1)^2}$, amplification threshold $\beta_1 > \frac{2\beta_2}{1+\beta_2}$, and exact 1-step optimum rebound.
4. **Theorem 4 (Exact Local Spectrum, Period-2 Orbit, & Unit-Modulus Linear Stability Boundary):** Derives the 3-state local Jacobian spectrum around $x^\star = 0$ (optimal $(x, m)$ spectral radius $\sqrt{\beta_1}$, full 3-state $\max(\sqrt{\beta_1}, \beta_2)$, stability iff $\tau < \frac{2(1+\beta_1)}{1-\beta_1}$), the exact $3\times 3$ half-period Floquet cubic $Q_{\mathrm{P2}}(z)$, and its factored Jury criterion $(1-\beta_2)[(1-\beta_1)(1-\beta_1\beta_2) - 2\rho\beta_1(1+\beta_2)] > 0$ (with neutral corners $(0,0,1)$ and $(\frac{1}{3},0,1)$), proving unconditional `RMSProp` period-2 linear stability away from $(0, 1)$, the scale-invariant curve $\beta_2 < \frac{1-3\beta_1}{\beta_1(3-\beta_1)}$, and the narrow $0.281\%$ stability window $(38, \frac{13673160}{358811})$ for standard `Adam` $(\frac{9}{10}, \frac{999}{1000})$.
5. **Theorem 5 (Exact Multi-Way Non-Asymptotic Bidirectional Separations):** Certifies exact rational bidirectional witnesses across `Adam`, `AdamW`, `AMSGrad`, `RMSProp`, `SignGD`, and `GD` (axis-aligned $\Theta(\kappa)$ speedup vs. same-instance rotated $\Theta(d\kappa)$ frozen-mode collapse, `AMSGrad` cyclic drift vs. `RMSProp`'s $\Omega(M/\log M)$ transient-spike recovery on $f_M \in \mathcal{F}_{1, M}(\mathbb{R})$, `Adam` vs. `RMSProp` $\Theta(\sqrt{\kappa})$ spectral-gap speedup vs. rebound/period-2 destabilization, and `AdamW` vs. `Adam-L2` interior/boundary separation).

## Reproduction & Integrity Check

Requires Python 3.12+ (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
sha256sum -c --strict CHECKSUMS.sha256
```

## License

MIT License (see [`LICENSE`](./LICENSE)).
