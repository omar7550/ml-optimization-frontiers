# Exact PEP, Constrained-Face Separations, Relative-Smoothness Frontiers, Support-Identification Phase Transitions, and Entropic Simplex Phase Diagrams for Dual Averaging vs. Mirror Descent

Self-contained mathematical proofs (`proof.pdf`), prior-art audit (`prior-art.json`), and zero-float pure-stdlib rational verifier (`verify.py`) establishing five exact, zero-gap theorems separating Nesterov's Dual Averaging (`DA` / `RDA`) and Mirror Descent (`MD` / `ProxMD` / `EG`).

## Main Results

1. **Theorem 1 — Constrained-Face Equivalence & Two-Sided Instance-Wise Separations (`DA` vs. `MD`):**
   - Exact affine-invariant normal-cone equivalence criterion (including constant-step Entropic `DA` $\equiv$ `EG` on $\Delta_n$) and exact rank-at-most-1 `LDL^T` constrained `MD` contraction on $\mathcal{F}_{\mu, L}(\operatorname{aff}(\mathcal{X}))$.
   - Explicit 2D strongly convex $L$-smooth quadratic on the half-space $[0, \infty) \times \mathbb{R}$ proving an exponential-vs-polynomial $\Omega((1 - \mu/L)^{-2T}/T^2)$ separation at canonical $\eta = 1/L$ where both last-iterate and ergodic constant-step `DA` stay strictly boundary-pinned at $\Omega(1/T^2)$, plus a 1D $(h-1)^{-2(T-1)}$ separation on $(1/L, 2/L)$.
   - Converse static nonsmooth convex separation on $f(u, v) = \alpha u + |v - \beta u|$ where `DA` locks permanently onto the optimal boundary face in exact $2\lceil(\beta/\alpha - 1)/2\rceil$ steps while `MD` permanently bounces in a period-2 cycle with non-vanishing ergodic suboptimality $\frac{\eta}{2}(\beta^2 - \alpha^2)$.
2. **Theorem 2 — Bregman Norm-vs-Relative Smoothness Dichotomy, Symmetry-Coefficient Breakdown Frontiers, & Sharpened Contraction:**
   - Sharp dichotomy between norm smoothness (universal objective monotonicity and, under co-coercivity, Bregman Fejér monotonicity across $0 < \eta L \le 2$ for any $1$-strongly convex non-quadratic $h$) and $L$-relative smoothness where single-step monotonicity shrinks strictly to $\eta L \le 1 + \alpha(h)$, matched with zero gap at every rational $\alpha = 1/m \in (0, 1)$ by $C^{1,1}$ asymmetric kernels $h_{m^2}$ with exact rebound ratio $((\eta L - 1)/\alpha)^2 > 1$ and at $\alpha = 0$ by 1-step subproblem unboundedness below on $(0, \infty)$ for Burg entropy for all $0 < x_0 \le (\eta L - 1)/(\eta b)$.
   - Symmetry-sharpened $(L, \mu)$-relative contraction $\frac{1 - \eta\mu}{1 + \alpha(h)\eta\mu}$ (strictly improving $1 - \eta\mu$ for $\alpha(h) > 0, 0 < \eta\mu < 1$) with zero-gap Burg tightness at $\alpha = 0$, paired with Proposition 2C applying Lu–Freund–Nesterov's geometric weighted `DA` (`BWDA`) to cure Theorem 1B(3)'s constrained boundary-pinning bottleneck.
3. **Theorem 3 — Unified Non-Euclidean Harmonic Last-Iterate Laws & Concave-Schedule `DA` Monotone Composite Energy Restoration:**
   - Unified shifted-FTRL suffix proof of the finite-$T$ harmonic last-iterate bound $\frac{D_h(x_\star, x_0)}{\eta T} + \frac{\eta G^2}{2}(1 + H_{T-1})$ across both constrained Bregman `MD` and `DA`, paired with exact zero-float rational evaluation of Harvey et al.'s piecewise-linear witness ($f_T(x_T) = \frac{\eta}{4}(H_T + \sum_{m=1}^T m^{-2})$ and $f_T(\bar{x}_T^{(1)}) = \eta(\frac{3}{8} + \frac{H_T}{8T})$) transferred simultaneously to `DA`.
   - Exact smooth `DA` monotonicity dichotomy (constant-$\beta$ constrained `DA` is universally objective-monotone via normal-cone dissipation $\langle \nu_k, x_{k+1} - x_k \rangle \le 0$, whereas growing-$\beta$ `DA` suffers infinite objective rebound) together with universal monotonicity of the increment-weighted composite energy $E_k = f(x_k) + (\beta_{k+1} - \beta_k) D_h(x_k, x_0)$ for every concave regularization schedule.
4. **Theorem 4 — Two-Sided Support-Identification & Re-Activation Lockout Phase Transitions (`RDA` vs. `ProxMD`):**
   - Exact $\ell_1$-penalized-coordinate zero-support transition at $\beta/\lambda = 1$ on $F(u, v) = |v - \beta u| + \lambda |u|$ where `ProxMD` enters a permanent false-nonzero period-2 cycle while `RDA` locks permanently onto $u_k = 0$ in exact $K_{\mathrm{zero}} = 2\lceil(\beta/\lambda - 1)/2\rceil$ steps.
   - Converse re-activation lockout on 1D Quadratic Lasso ($\eta \in (1/L, 2/L)$, exact $K_{\mathrm{lock}} = 1 + \lfloor 2\lambda/\delta \rfloor = \Theta(1 + \lambda/\delta)$) and scale-invariant 2D Quadratic Lasso at canonical $\eta = 1/L$ ($\kappa = 2$) with exact net increment $m_j$ and lockout lower bound $K_{\mathrm{lb}} = 1 + \lfloor \frac{(2 - c^2)\lambda}{\delta_0 + c^2\lambda} \rfloor$ achieving unbounded $\Theta(q^2)$ lockout via Pythagorean frames $c_q = \frac{2q}{q^2+1}$ while `ProxMD` re-activates at step 2.
5. **Theorem 5 — Entropic `EG` Simplex Four-Regime Phase Diagram, Extended Global 1-Step Objective Decrease, & KL-vs-Objective Separation:**
   - Rational-parameterized comparison of symmetric $\Delta_2$ `EG` ($\tau \le 2$ global convergence and locally stable analytic period-2 cycles for $\tau > 2$) against Euclidean Projected GD ($\tau < 1$).
   - Self-contained 3-line proof via strict convexity of $h''(p) = \frac{1}{p} + \frac{1}{1-p}$ plus compact logit confinement establishing strict global 1-step objective decrease $f(p_1) < f(p_0)$ and global convergence across $0 < \eta A \le \frac{2}{p_\star(1-p_\star)}$ (exceeding the global Pinsker limit $8$ by a factor of $\frac{1}{4p_\star(1-p_\star)}$), strictly separated from KL Fejér non-monotonicity inside $(8, \frac{2}{p_\star(1-p_\star)})$ via exact zero-float rational Taylor-bracketed witnesses.

## Verification

Requires Python 3 (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
```

Runs **1,857 exact checks** across six sections (`409, 198, 705, 442, 52, 51`) including exact rational `LDL^T` factorizations, witness trajectories, rational Taylor-bracketed logarithm/KL certificates, AST hygiene audit, and schema negative controls.

## Files

- `proof.pdf` — Full self-contained theorem statements and proofs.
- `verify.py` — Standalone zero-float Python 3 standard-library verifier.
- `prior-art.json` — Structured five-venue literature audit and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
