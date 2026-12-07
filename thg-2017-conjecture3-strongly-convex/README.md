# Full Strongly-Convex Resolution of Taylor–Hendrickx–Glineur (2017) Conjecture 3

Complete proof and exact zero-float verification of the strongly convex ($\mu > 0$, $\kappa = \mu/L \in (0, 1)$) case of Conjecture 3 from Taylor, Hendrickx, and Glineur (*Mathematical Programming* 161, 307–345, 2017, §4.1.3, `arXiv:1502.05666v6`), across **all horizons $N \ge 1$**, **all condition ratios $\kappa \in (0, 1)$**, and **all constant normalized stepsizes $h \in [0, 2]$**, together with the exact strongly convex Relaxed Proximal Point (RPP) curve for all $\alpha \in [0, 2]$.

## Main Result

For every $L$-smooth $\mu$-strongly convex function $f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ with $\kappa = \mu / L \in (0, 1)$, minimizer $x_*$, and constant-step gradient descent $x_{k+1} = x_k - \frac{h}{L}\nabla f(x_k)$ ($h \in [0, 2]$):

$$\|\nabla f(x_N)\|_2 \le L \|x_0 - x_*\|_2 \max\!\left(\phi_N(\kappa, h),\ |1 - h|^N\right),$$

where $\phi_N(\kappa, h) = \dfrac{\kappa\rho^N}{1 - (1-\kappa)\rho^N}$ with $\rho = 1 - \kappa h$ (extending continuously by $\phi_N(\kappa, 1/\kappa) = 0$ at the removable pole $h = 1/\kappa$). Equality is attained in dimension $d = 1$ for every $(N, \kappa, h)$ by a strongly convex Huber function on $[0, h_N(\kappa)]$ and by $f_2(x) = \frac{L}{2}x^2$ on $[h_N(\kappa), 2]$.

### Key Components
- **Exact Crossing Point ($h = h_N(\kappa)$):** Explicit nonnegative factored PEP sum-of-squares certificate with a rank-one terminal residual (generalizing Chikhi, `arXiv:2609.13765v2` §4.3 from $\rho = 1$ to $\rho \in (0, 1]$).
- **Full Progress Branch ($0 < h \le h_N(\kappa)$):** Constant-$\rho$ virtual crossing blend with an explicit $\rho$-weighted Graph Laplacian residual, establishing the exact strongly convex terminal potential inequality and uniqueness of the minimax optimal stepsize $h_N(\kappa)$.
- **Full Oscillation Branch ($h_N(\kappa) \le h \le 2$) & Boundary $h = 0$:** Explicit class-inclusion lifting across $[h_N(\kappa), \frac{2}{1+\kappa})$ (building on the smooth-convex companion certificate in [thg-2017-conjecture3-smooth-convex](https://github.com/omar7550/thg-2017-conjecture3-smooth-convex) for Sub-regime 4b) plus pure-rational 1-step contraction certificates on $[\frac{2}{1+\kappa}, 2]$ (including $h = 1/\kappa$ and $\kappa h > 1$).
- **Strongly Convex Relaxed Proximal Point (Corollary 2):** Exact last-iterate residual curve across all $\alpha \in [0, 2]$ via Moreau envelope duality.

## Scope & Attribution
- At the isolated smooth crossing stepsize $h = h_N(0)$ and on Lieder's high-step tail $[1 + \sqrt{N/(N+1)}, 2]$, the sharp oscillation bound transfers to $\kappa > 0$ by class inclusion $\mathcal{F}_{\mu, L} \subset \mathcal{F}_{0, L}$ and quadratic attainment from Jinze Zhao (`arXiv:2609.11784v1`), Salah R. Chikhi (`arXiv:2609.13765v2`), and Felix Lieder (PhD dissertation 2018, Theorem 4.9).
- See `prior-art.json` and `proof.pdf` Section 1 for full literature attribution (including Wang–Ma–Yang–Zhou 2024, Teboulle–Vaisbourd 2023, Kim 2025, Rotaru–Glineur–Patrinos 2026, Shu–Wang 2026, and Taylor–Hendrickx–Glineur 2018).

## Independent Verification

Requires only Python 3 (pure standard library: `int`, `fractions.Fraction`, exact quotient-ring arithmetic $\mathbb{Q}[t]/(\text{mod})$, zero floating-point operations):

```bash
./verify.sh
```

Verifies 454 exact zero-float cases (448 parameter cases + 6 multivariate symbolic identities), AST zero-float self-audit, and hygiene checks.

## Files
- `proof.pdf` — Complete mathematical proof across all $(N, \kappa, h)$ and RPP corollary.
- `verify.py` — Standalone zero-float verifier (454 exact checks).
- `prior-art.json` — Structured literature and attribution audit.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
