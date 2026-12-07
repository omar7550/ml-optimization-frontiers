# Exact PEP, Duality-Gap Frontiers, Polytope Contraction Separations, and Boundary Transitions for Frank–Wolfe Variants

Self-contained proofs and a pure-Python zero-float exact rational verification suite (`1,269/1,269` checks across `S0`–`S5`) establishing exact worst-case performance estimation (PEP) bounds, duality-gap non-monotonicity and monotone composite energy restoration, Away-Step Frank–Wolfe (AFW) vs. Pairwise Frank–Wolfe (PFW) contraction separations, tight consecutive swap-step and drop-step ceilings, and interior-vs-boundary phase transitions for conditional gradient methods.

## Main Theorems

1. **Theorem 1 (Open-Loop FW Exact Frontiers, 2-Step Cocoercivity PEP, and Simplex Schedule Dichotomy):**
   - Proves necessity of at least one unit step ($\prod_{t=0}^{T-1}(1 - \gamma_t) = 0$) for bounded worst-case suboptimality, and establishes the exact $d \ge 2$ one-step minimax frontier $(1 - \gamma_0)\Delta_0 + \frac{LD^2}{2}\gamma_0^2$ with optimal step $\gamma_0^* = \min(1, \Delta_0 / (LD^2))$.
   - Certifies an exact 4-point Taylor–Hendrickx–Glineur (THG) `LDL^T` PEP upper bound $h(x_2) \le \frac{LD^2}{2}\!\left(\frac{1-\gamma_1}{1+\gamma_1} + \gamma_1^2\right)$ (rank 3 on $(0, 1)$, rank 2 at $\gamma_1 = 1$), strictly improving the classical descent-lemma recursion on $(0, 1)$ (e.g., $\frac{29}{90}$ vs. $\frac{7}{18}$ at $\gamma_1 = \frac{2}{3}$, and $\frac{7}{24}$ vs. $\frac{3}{8}$ at $\gamma_1 = \frac{1}{2}$), bracketed below by the 2D quadratic-with-tilt witness $\frac{LD^2}{2}((1-\gamma_1)^2 + \gamma_1^2)$.
   - Derives the exact finite-$T$ fresh-vertex simplex binomial weight law for arbitrary schedules $\gamma_t = \frac{\ell}{t+\ell}$ ($\frac{\ell^2}{2\ell - 1}$ simplex asymptotic vs. $\frac{\ell^2}{\ell - 1}$ descent-lemma bound) and the exact additive jump ceiling $h(x_{t+1}) - h(x_t) \le \frac{LD^2}{2}\gamma_t^2$ alongside unbounded multiplicative primal spikes.

2. **Theorem 2 (Duality-Gap Dimensionality Separation, Thales-Ball Envelope, and Exact $\beta^* = 1$ Monotone Energy):**
   - Separates $d = 1$ (strict 1-step gap monotonicity under exact line search and short-step FW) from $d = 2$ (unbounded 1-step spike $g(x_1)/g(x_0) \to +\infty$ already on isotropic $\kappa = 1$ quadratics over $[0,1]^2$ and $\Delta_3$ with unique LMO vertices).
   - Derives the exact piecewise Thales-ball 1-step gap envelope $\Phi(r, \gamma; D)$ with sharp transition at $(1 - \gamma)r = D/2$, proves impossibility of any monotone linear composite potential $h + \alpha g$ ($\alpha > 0$), and proves that the quadratic composite energy $\mathcal{E}_\beta(x_t) = h(x_t) + \beta \frac{g(x_t)^2}{2 L D^2}$ is universally monotone for all $\beta \in [0, 1]$ under both exact line search and short-step FW (with sharp breakdown for every $\beta > 1$ on an obtuse triangle of diameter $1$).

3. **Theorem 3 (Unconditional Active-Set Truncation and Sharp Simplex Contraction Rates for AFW and PFW):**
   - Establishes an unconditional active-set gradient truncation lemma handling interior, face, and vertex iterates simultaneously.
   - Proves via an exact integer sum-of-squares certificate that AFW on $\Delta_3$ satisfies $\cos^2\theta \ge \frac{1}{4}$ and $h_{t+1} \le \left(1 - \frac{\mu}{4L}\right) h_t$ ($\frac{4}{3}\times$ sharper than the pyramidal-width bound $1 - \frac{3\mu}{16L}$, with zero-gap attainment at $\kappa = 1$), paired with a self-contained hypercube-vertex proof of the parity-dependent PFW floor $c_{\mathrm{PFW}}(\Delta_n) = \frac{2}{n}$ (even $n$) or $\frac{2n}{n^2-1}$ (odd $n$) and zero-gap $\kappa = 1$ witnesses for every $n \ge 2$.

4. **Theorem 4 (Constructive Two-Sided AFW-vs-PFW Separation and Exact Swap/Drop Cascade Ceilings):**
   - Constructs explicit exact-rational quadratics on $\Delta_3$ where PFW terminates in 1 step while AFW contracts at worst-case $\frac{3}{4} - \varepsilon$ ($\kappa = 1$) or $1 - \frac{4}{5 + 2\kappa}$ (anisotropic), and a reverse separation on $\Delta_{2k+1}$ where PFW executes $k$ consecutive swap steps with total progress $O(k\varepsilon)$ while AFW makes $\Theta(1)$ progress in 1 step from the same iterate.
   - Proves the exact consecutive PFW swap-step ceiling on $\Delta_3$ ($1$ from any 2-sparse iterate, $2$ from any 1-sparse vertex, sharpening the combinatorial bound $3!/1! = 6$ by $6\times$) and the exact $n - 1$ consecutive AFW drop-step ceiling on $\Delta_n$.

5. **Theorem 5 (Interior Crossover, Universal Open-Loop Oscillation Lower Bound, and Exact $M z_0 = \frac{1}{2}$ Boundary Phase Transition):**
   - Establishes an exact two-term interior contraction bound crossing over at $h_{\mathrm{crit}} = 2\mu r^2$ and an all-$t$ 2-step vertex-LMO open-loop oscillation lower bound $\max(h_t, h_{t+1}) \ge \frac{\mu r^2}{2}\!\left(\frac{\gamma_t}{2-\gamma_t}\right)^2$.
   - Proves an exact phase transition at $M z_0 = \frac{1}{2}$ on $\Delta_3$ for exact-line-search FW at a strictly complementary boundary-edge optimum: exact 2-step finite termination for $M z_0 \ge \frac{1}{2}$ versus infinite $\Omega(1/t)$ zig-zagging governed by exact algebraic Riccati identities with $\lim_{t\to\infty} t h_t = \frac{1}{4}$ for $M z_0 < \frac{1}{2}$ (while AFW terminates in 1 step).

## Reproducing Verification

Requires Python 3 (standard library only; zero floats, zero `assert`, `-O`-safe, fail-closed):

```bash
./verify.sh
```

Expected output:

```text
EXACT VERIFICATION PASSED (1269 checks): {'S0': 160, 'S1': 203, 'S2': 163, 'S3': 158, 'S4': 133, 'S5': 452}
```

## Files

- `proof.pdf` — Full self-contained mathematical proofs and exact prior-art attribution.
- `verify.py` — Pure-stdlib exact rational verification suite (`fractions.Fraction`, exact `LDL^T`, THG interpolation, polynomial identities, strict JSON schema audit, and fail-closed negative controls).
- `prior-art.json` — Structured five-venue prior-art audit and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entry point (`python3 -B -I -O -W error verify.py`).
- `LICENSE` — MIT License.
