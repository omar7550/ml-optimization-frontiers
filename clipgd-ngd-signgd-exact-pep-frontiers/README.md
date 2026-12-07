# Exact PEP Frontiers for Clipped GD, Normalized GD, and SignGD

Exact, zero-floating-point mathematical proofs and rationalized verification certificates for **Clipped Gradient Descent (`ClipGD`)**, **Normalized Gradient Descent (`NGD`)**, and **Sign Gradient Descent (`SignGD`)** on smooth strongly convex functions ($\mathcal{F}_{\mu, L}$), $(L_0, L_1)$-smooth functions, and bounded-variance stochastic optimization.

## Highlights

1. **Theorem 1 (Exact 1-Step `ClipGD`/`NGD` PEP, Clipping-Threshold Bifurcations, Over-Stepped Stabilization, & Closed Period-2 Continuum):** Unified 4-regime closed-form 1-step PEP law on $\mathcal{F}_{\mu, L}(\mathcal{H})$ ($\dim \ge 2$) alongside the explicit 1D `ClipGD` law and strict dimensional separation, exact clipping-threshold bifurcation $c^\star(\eta)$ (with exact quadratic penalty $(\frac{2}{L+\mu})^2(\sqrt{\mu L}\,D_0 - c)^2$ at $\eta = \frac{2}{L+\mu}$), exact necessary and sufficient stabilization threshold $c_{\mathrm{stab}}(\eta)$ for all $\eta > 2/L$, and the exact closed period-2 continuum $[c/L, \eta c - c/L] \cup [-\eta c + c/L, -c/L]$ and zero-convergence set $\eta c\,\mathbb{Z}$ on $\frac{L}{2}x^2$.
2. **Theorem 2 (Exact $(L_0, L_1)$-Smoothness Global Monotonicity Bifurcation & Bidirectional `ClipGD`-vs-`GD` Separation):** Exact necessary and sufficient 1D convex global monotonicity bifurcation $\eta \le \frac{2}{L_1 c}\ln(1 + \frac{L_1 c}{L_0})$ via scalar ODE comparison and extremal $C^2$ witness $f_{\mathrm{ext}}(x) = \frac{L_0}{L_1^2}(e^{L_1|x|} - L_1|x| - 1)$, unified Hilbert-space fixed-$c$ Gronwall descent condition $(L_0 + L_1 c)\eta\,\phi(L_1 \eta c) < 1$, exact quartic factorization $(L_0/4)(L_1|x| - 2)^2(L_1|x| + 1) \ge 0$ yielding doubly-exponential divergence $|x_k| \ge 2^{(3^k - 1)/2}|x_0|$ of unclipped `GD`, and matching exact linear warmup lower bound $K_{\mathrm{unclip}} \ge \lceil(D_0 - c/L)/(\eta c)\rceil$ on $\mathcal{F}_{\mu, L}$.
3. **Theorem 3 (Exact `SignGD` Trapping Radii, Axis-Aligned Speedup, Universal $d$-Dimensional Distance Non-Descent Threshold, & $\Theta(d\kappa)$ Descent Collapse):** Exact all-time diagonal trapping suprema $(\eta, \sqrt{d}\,\eta, \frac{\mathrm{tr}(H)}{2}\eta^2)$, exact $\kappa$-free/$d$-free axis-aligned speedup over `GD` and 1-step separation over `NGD`, exact universal $d$-dimensional necessary and sufficient condition-number threshold $\kappa_{\mathrm{crit}}^{\mathrm{dist}}(d) = \frac{\sqrt{d}+1}{\sqrt{d}-1}$ for Euclidean distance non-descent of `SignGD` for every $\eta > 0$ (certified by pure-rational rank-1 Hessians for $d = m^2$ and a 2D Pythagorean $(5,12,13)$ rotation at $\kappa = 6$), and the universal $d\kappa$ optimal-stepsize descent collapse ceiling matched up to $\frac{d}{d-1}$ by $(d-1)\kappa + 1$ (and $227/30 > 7$ on a rotated 2D witness).
4. **Theorem 4 (Exact Two-Regime Minimax Stochastic Clipping & Sign Bias Frontiers and Outlier Separation):** Exact closed-form two-regime minimax expected clipped gradient over all zero-mean bounded-variance noise distributions $\mathcal{P}(\sigma)$ certified by exact pointwise parabolic lower envelopes and matching rational 2-point witnesses, pinning the exact $C^1$ direction-reversal threshold $g_{\mathrm{rev}}^{\mathrm{clip}}(\sigma, c) = \frac{\sigma^2}{4c}$ ($\sigma \le 2c$) and $\sigma - c$ ($\sigma > 2c$), exact boundary strictness/nonattainment at $g = \sigma$ for `SignSGD` under $\mathrm{sign}(0) = 0$, and exact outlier separation where unclipped `SGD` explodes as $\Theta(M^2)$ while `ClipSGD` and `SignSGD` remain completely independent of $M$.
5. **Theorem 5 (Exact Multi-Step Ball-PEP `NGD` Phase Transition at $\kappa = 3 + 2\sqrt{2}$, All-$K$ Tightness, 1D Bisection Uniqueness, & Two-Phase `ClipGD` Frontier):** Exact minimax 1-step ball-PEP ($\|x_0 - x^\star\| \le D_0$) phase transition at $\kappa = 3 + 2\sqrt{2}$, exact zero-gap all-$K$ tightness of geometric `NGD` for all $\kappa \ge 3 + 2\sqrt{2}$ via invariant-cone Pythagorean 2D trajectories, exact 1D non-adaptive $K$-step `NGD` bisection optimality and uniqueness $2^{-K} D_0$ (and separable `SignGD` bisection $2^{-K} R$), and two-phase `ClipGD` contraction entering the zero-penalty ball $c/\sqrt{\mu L}$.

## Verification

Requires Python 3.12+ (standard library only; zero floating-point operations, zero external dependencies):

```bash
./verify.sh
```

`verify.py` executes **1,897 exact checks** across 8 sections (`8, 43, 241, 206, 206, 862, 253, 78`) under `python3 -B -I -O -W error` using pure `int` and `fractions.Fraction` arithmetic, rational Taylor-bracketed `exp`/`phi`/`ln(1+v)` intervals, exact `LDL^T` PSD factorizations, AST purity self-audits, and fail-closed negative controls.

## Files

- `proof.pdf` — Complete mathematical statements, proofs, and prior-art demarcation.
- `verify.py` — Standalone zero-float pure-stdlib exact verifier (`1,897` checks).
- `prior-art.json` — Structured 5-venue prior-art and pedigree manifest.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
