# Trust-Region Methods: Exact PEP Ratio Frontiers, Hard-Case Eigenvalue Bifurcations, Radius-Update Phase Transitions, & Bidirectional Separations

Complete mathematical proofs are provided in [`proof.pdf`](./proof.pdf), structured prior-art records in [`prior-art.json`](./prior-art.json), and an independent pure-stdlib zero-float rational/quadratic-field verifier in [`verify.py`](./verify.py) (**1,460 exact checks** across eight sections).

## Overview of Results

1. **Theorem 1 (Subproblem Ratio Frontiers & 3D Dogleg Collapse):** Extends the sharp Cauchy-point frontier $4\kappa/(\kappa+1)^2$ to all $\Delta > 0$ via an operator Kantorovich certificate; derives the exact algebraic frontier $\rho_{\mathrm{bdry}}^\star(\kappa) > \frac{1}{2}$ governing boundary-Cauchy in every Hilbert space and 2D Powell Dogleg (= 2D `ST-CG`) for all $\Delta > 0$; and proves Powell's Dogleg breaks strictly below Yuan's $\frac{1}{2}$ floor for all $\kappa \ge 1200$ and collapses at exact rate $\Theta(\kappa^{-1/3})$ in $d \ge 3$ (bracketed in $[3/2^{2/3}, 2^{8/3}]\kappa^{-1/3}$).
2. **Theorem 2 (Hard-Case & Near-Hard-Case Bifurcations):** Derives exact closed-form Krylov/`ST-CG` and Cauchy suboptimality losses in the indefinite hard case, the exact near-hard-case discontinuous upward jump $+\frac{\gamma}{2}(\Delta^2 - g_2^2/L^2)$ of 2-step `ST-CG` as $\epsilon \downarrow 0^+$ with persistent gap $\frac{\gamma^2 g_2^2}{2L^2(L+\gamma)} > 0$, and pivoted `LDL^T`-certified 2D/3D indefinite witnesses.
3. **Theorem 3 (Acceptance Phase Transitions & Gradient-Norm Spike):** Establishes zero-gap 1-step acceptance-ratio phase transitions $\Delta_{\mathrm{acc}}^{\mathrm{sc}} = \frac{3(1-\eta_1)\mu}{M}$, $\Delta_{\mathrm{acc}}^{\mathrm{nc}} = \frac{3(1-\eta_1)\gamma}{M}$, and $\Delta_{\mathrm{acc}}^{\mathrm{grad}}$ with single fixed-function consecutive-rejection ceiling attainment, plus the universal Hilbert-space accepted-step gradient-norm spike ceiling $\|g_1\|/\|g_0\| \le 1 + \frac{2-\rho_0}{2}\sqrt{\kappa - 1}$ (and $\Theta(\sqrt{\kappa})$ explosion even at perfect $\rho_0 = 1$).
4. **Theorem 4 (Radius-Update Phase Transitions & Chattering Cycles):** Constructs an explicit unbounded-below $C^{2,1}_M(\mathbb{R}^2)$ objective inducing an infinite exact period-2 accept/reject radius-chattering cycle for canonical $\gamma_1\gamma_2 = 1$ updates, proves the exact 1-step negative-curvature efficiency law $\frac{27}{4}\eta_1(1-\eta_1)^2$ ($\eta_1 \in [\frac{1}{3}, 1)$) with phase boundary $\eta_1^\star = \frac{1}{3}$, and derives the uniform pure-Newton contraction radius $r_{\mathrm{quad}} = \frac{2\mu}{M}$ and permanent-Newton basin.
5. **Theorem 5 (Bidirectional Separations):** Establishes 1-step TRM/Dogleg/ST-CG vs. GD/LM contrasts, a 1-evaluation misleading-curvature converse on $\mathcal{F}_{1/10, 1}^{(2)}(\mathbb{R})$, and the exact asymmetric 3D separation between `ST-CG` and Powell's `Dogleg` (`ST-CG` beats `Dogleg` by $\Theta(\kappa^{1/3})$, while `Dogleg` beats full `ST-CG` up to the sharp universal ceiling $2$).

## Reproduction & Integrity Check

Requires Python 3.12+ (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
sha256sum -c --strict CHECKSUMS.sha256
```

## License

MIT License (see [`LICENSE`](./LICENSE)).
