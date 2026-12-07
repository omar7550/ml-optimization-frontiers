# Exact Condition-Number Phase Transitions, Global $R$-Linear Convergence Beyond $\kappa = 2$, Open-Basin Exponential Divergence, and BB1-vs-BB2 Separation for Barzilai–Borwein Methods on Non-Quadratic $\mathcal{F}_{\mu, L}$

Self-contained mathematical proofs and a zero-float exact rational / $\mathbb{Q}(\sqrt{5})$ verification suite for Barzilai–Borwein (`BB1` and `BB2`) gradient methods on general non-quadratic $\mu$-strongly convex, $L$-smooth functions $\mathcal{F}_{\mu, L}(\mathcal{H})$ (anchored in Barzilai & Borwein, *IMA J. Numer. Anal.* 1988, and Burdakov, Dai, & Huang, *J. Comput. Math.* 2019).

## Main Results (see [proof.pdf](proof.pdf))

1. **Theorem 1 (Universal Hilbert-Space Global $R$-Linear Convergence Strictly Past $\kappa = 2$ + 1-Step Sharpness):**
   - Both pure BB1 and pure BB2 satisfy $\alpha_{k+1}\|g_{k+1}\|^2 \le \frac{(\kappa - 1)^2}{\kappa}\alpha_k\|g_k\|^2$ on every $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ (and every operator satisfying the two-sided sector inequality), proving global $R$-linear convergence strictly past the fixed-step barrier $\kappa = 2$ all the way to $\kappa < \varphi^2 = \frac{3 + \sqrt{5}}{2} \approx 2.618034$ (exact factor $\frac{1}{2}$ at $\kappa = 2$).
   - Proved unimprovable for every 1-step weighted homogeneous Lyapunov $w(\alpha_k) E_k$ ($E_k \in \{f - f^*, \|x - x^*\|^2, \|g\|^2\}$) via reachable piecewise-quadratic transitions.
2. **Theorem 2 (Period-2 and Period-3 Impossibility in All Dimensions $d \ge 1$):**
   - Elementary algebraic proof excluding nontrivial period-2 and period-3 cycles for both BB1 and BB2 in every dimension $d \ge 1$ (extending Garijo & Jarque's $d = 1$ scalar secant exclusion to both BB rules in all $d \ge 2$).
3. **Theorem 3 (Exact 1D Phase Transition $\kappa_{\mathrm{conv}}(1\mathrm{D}) = \kappa_4^*(1\mathrm{D}) = 3 + \sqrt{5} = 2\varphi^2$):**
   - Global $R$-linear convergence for every $\kappa \in [1, 3 + \sqrt{5})$ via an exact perfect-square gradient contraction and elapsed-step alternating-return bound.
   - Sharp lower bound $\kappa \ge 3 + \sqrt{5} \approx 5.2361$ for every 1D period-4 cycle (sharpening Burdakov–Dai–Huang's $\frac{8 + 3\sqrt{5}}{2} \approx 7.3541$ on the same normalized golden orbit), exact golden 4-cycle at $3 + \sqrt{5}$ certified across all 20 Taylor–Hendrickx–Glineur interpolation pairs in $\mathbb{Q}(\sqrt{5})$, and open-basin attracting 4-cycles (eigenvalues $\{0, \varphi^{-4}\}$) for every $\kappa > 3 + \sqrt{5}$ (smoothable to $C^\infty$ on cleared open sub-rectangles).
4. **Theorem 4 (Open-Basin Exponential Divergence on Globally $C^{1,1}$ and $C^\infty$-Smoothable $f \in \mathcal{F}_{\mu, L}(\mathbb{R})$):**
   - Resolves the open existence question noted by Burdakov, Dai, & Huang (2019, Section 2) with an explicit exact rational self-similar family ($r = \frac{16}{5}, c = \frac{4}{25}, \mu = \frac{5}{21}, L = \frac{4495}{399}, \kappa = \frac{899}{19} \approx 47.32$, 72 THG pairs certified) driving $|x_{2m}| = (16/5)^m \to \infty$, plus an open-basin $C^\infty$-smoothable witness ($\kappa = \frac{9299}{59}$, uniform projective contraction $< \frac{1}{4}$, signed asymptotic multiplier $-\frac{1}{5}$).
5. **Theorem 5 (Exact Two-Sided BB1-vs-BB2 Separations in $\mathbb{R}^2$):**
   - Exact closed-form conditional 1-step worst-case gradient ratios $R_1(\alpha_k, \alpha_{k+1})$ vs. $R_2(\alpha_k, \alpha_{k+1})$ attained by 2D quadratics with realizable incoming secants ($\Theta(\kappa)$ BB2 superiority on $\alpha_k \ge 2\alpha_{k+1}$ vs. reverse small-step BB1 superiority).
   - Identical-start rational 2D non-quadratic witnesses where pure BB2 terminates at $(0, 0)$ in 3–4 steps while pure BB1 enters the attracting golden 4-cycle ($\kappa = 6$) or diverges exponentially to $\infty$, plus an explicit open-set $\mathbb{R}^4$ separation around $((7/10, 1/5), (6/25, 0))$ on $f_{\mathrm{open}}$.
6. **Theorem 6 (Fixed-Cap BB Frontiers Past $2/L$ and Fixed-Damping BB1-vs-BB2 1-Step Certificate Separation):**
   - Affine step-weighted Lyapunov proving global $R$-linear convergence for fixed-cap BB1 ($c \in [c^*(\kappa), \kappa]$) and BB2 ($c \in [\frac{2\kappa}{\kappa+1}, \kappa]$) strictly past $2/L$ up to $L\bar{\alpha} < 2 + \frac{1}{\kappa - 1}$ (BB1-specific optimal cap $c^*(\kappa)$ matching optimal GD asymptotics $1 - 4/\kappa + O(\kappa^{-3/2})$).
   - Fixed-damping 1-step weighted certificate separation: damped BB1 achieves $O(\kappa)$ ($\rho \le 1 - \frac{1}{\kappa+2}$ at $\theta = \frac{1}{\kappa+1}$), whereas every uniform 1-step weighted contraction certificate $w(\alpha_k)\|g_k\|^2$ for damped BB2 satisfies $\rho \ge 1 - \frac{16}{(\kappa+1)^2}$ ($\Omega(\kappa^2)$ obstruction) for all $\theta > 0$ and all positive weights $w$.

## Reproducing Verification

Requires Python 3 (standard library only; zero external dependencies, zero floats, `-O`-safe):

```bash
./verify.sh
```

Expected result: `2,529` exact zero-float checks passing across all 9 sections (`11, 49, 887, 157, 90, 117, 163, 1026, 29`) with exit code `0`.

## Files

- [proof.pdf](proof.pdf) — Complete definitions, theorem statements, and proofs.
- [verify.py](verify.py) — Zero-float exact rational and $\mathbb{Q}(\sqrt{5})$ verification suite.
- [prior-art.json](prior-art.json) — Structured literature positioning and primary citations.
- [verify.sh](verify.sh) — Reproducible verification entry point.
- [LICENSE](LICENSE) — MIT License.
