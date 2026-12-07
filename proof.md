# Exact Condition-Number Phase Transitions, Global $R$-Linear Convergence Beyond $\kappa = 2$, Open-Basin Exponential Divergence, and BB1-vs-BB2 Separation for Barzilai–Borwein Methods on Non-Quadratic $\mathcal{F}_{\mu, L}$

## 1. Executive Summary and Problem Formulation

### 1.1 The Problem Class and Algorithms

Let $\mathcal{H}$ be a real Hilbert space (in particular $\mathcal{H} = \mathbb{R}^d$ with Euclidean inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$), and let $\mathcal{F}_{\mu, L}(\mathcal{H})$ denote the class of differentiable $\mu$-strongly convex functions $f : \mathcal{H} \to \mathbb{R}$ with $L$-Lipschitz continuous gradient $g = \nabla f$, where $0 < \mu < L$ and $\kappa := L/\mu > 1$ is the condition number. Denote the unique minimizer of $f$ by $x^*$ (so $g(x^*) = 0$, $f^* := f(x^*)$).

Given distinct initial points $x_0, x_1 \in \mathcal{H}$ ($x_0 \neq x_1$), the classical Barzilai–Borwein (BB) gradient iterations (Barzilai & Borwein, 1988) generate $x_{k+1} = x_k - \alpha_k g_k$ for $k \ge 1$ using the secant pairs $s_{k-1} := x_k - x_{k-1}$, $y_{k-1} := g_k - g_{k-1}$ and one of the two spectral step-size rules
$$
\alpha_k^{\mathrm{BB1}} := \frac{\|s_{k-1}\|^2}{\langle s_{k-1}, y_{k-1} \rangle},
\qquad
\alpha_k^{\mathrm{BB2}} := \frac{\langle s_{k-1}, y_{k-1} \rangle}{\|y_{k-1}\|^2}.
$$
We also analyze two standard stabilized/modified families:
- **Safeguarded (capped) BB:** $\eta_k = \min(\alpha_k^{\mathrm{BB}}, \bar{\alpha})$ with cap parameter $c := L \bar{\alpha} \in [1, \kappa]$, updating $x_{k+1} = x_k - \eta_k g_k$ while computing $\alpha_{k+1}^{\mathrm{BB}}$ from the actual secant pair $(s_k, y_k)$ with $s_k = -\eta_k g_k$.
- **Damped BB:** $\eta_k = \theta \alpha_k^{\mathrm{BB}}$ with damping factor $\theta > 0$, updating $x_{k+1} = x_k - \eta_k g_k$ while computing $\alpha_{k+1}^{\mathrm{BB}}$ from $(s_k, y_k)$.

Because $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$, the Baillon–Haddad cocoercivity inequality
$$
(L + \mu)\langle s, y \rangle - \|y\|^2 - \mu L \|s\|^2 \ge 0
\qquad (\forall s = x - x', \; y = g(x) - g(x'))
$$
and Cauchy–Schwarz immediately imply $\frac{1}{L} \le \alpha_k^{\mathrm{BB2}} \le \alpha_k^{\mathrm{BB1}} \le \frac{1}{\mu}$ for every $k \ge 1$.

For **strictly convex quadratic functions**, global convergence of BB1 was established by Raydan (1993) and sharpened to global $R$-linear convergence by Dai & Liao (2002) for all $\kappa \ge 1$ and finite $d \ge 1$, with later explicit extensions covering both BB rules, Hilbert-space quadratics, and local nonlinear convergence in Dai & Fletcher (2005), Dai (2013), Azmi & Kunisch (2020, `arXiv:1806.10974`), Yang & Yuan (2026, `arXiv:2608.07839`, `2609.12084`, `2609.12100`, proving sharp quadratic rates and uniform local nonlinear envelopes including sharp nonquadratic examples), and Li, Jiang, & Hong (2026, `arXiv:2607.21579`). For **general non-quadratic** $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$, however, the global behavior changes dramatically:
- For $\kappa < 2$, $\alpha_k \le 1/\mu < 2/L$, so every step is a strict gradient-descent contraction regardless of how $\alpha_k \in [1/L, 1/\mu]$ is chosen (the trivial fixed-step barrier $\kappa = 2$).
- For large $\kappa$, Burdakov, Dai, & Huang (2019, *J. Comput. Math.* 37(6):916–936, `arXiv:1907.06409`) constructed a univariate $C^2$ strongly convex function with condition number $\kappa_{\mathrm{BDH}} = \frac{8 + 3\sqrt{5}}{2} \approx 7.3541$ on which pure BB1/BB2 enters a period-4 cycle, and explicitly remarked that *"no theoretical evidence of BB methods being divergent is available in the literature."*

### 1.2 Summary of Main Results and Prior-Art Positioning

We resolve six foundational questions for Barzilai–Borwein methods on non-quadratic $\mathcal{F}_{\mu, L}(\mathcal{H})$. Every exact algebraic identity, $2 \times 2$ `LDL^T` Gram certificate, finite-sample $\mathcal{F}_{\mu, L}$ interpolation witness, periodic orbit, Jacobian eigenvalue, exact rational trajectory, and finite grid test checked by the suite is independently certified in zero-float exact rational (and $\mathbb{Q}(\sqrt{5})$) arithmetic in [verify.py](verify.py), while universal quantifiers over $(\mu, L, \mathcal{H}, f)$ and continuous/asymptotic dynamics rest on the analytic proofs below.

| Theorem | Result | Exact Constant / Formula | Prior-Art Status |
| :--- | :--- | :--- | :--- |
| **Theorem 1** | Universal Hilbert-space global $R$-linear convergence strictly past $\kappa = 2$ (pure BB1 & BB2) + 1-step Markovian sharpness | $\alpha_{k+1}\|g_{k+1}\|^2 \le \frac{(\kappa - 1)^2}{\kappa}\alpha_k\|g_k\|^2$; global convergence for $\kappa < \varphi^2 = \frac{3 + \sqrt{5}}{2} \approx 2.6180$ | `NOVEL` (global $\mathcal{F}_{\mu, L}$ & 1-step certificate) |
| **Theorem 2** | Period-2 and period-3 cycle impossibility in all dimensions $d \ge 1$ (pure BB1 & BB2) | No nontrivial period-2 or period-3 cycle in any $d \ge 1$; $m = 4$ is the smallest attainable cycle period across $\mathcal{F}_{\mu, L}$ | `PARTIAL_OVERLAP` ($d = 1$ scalar secant in Garijo–Jarque 2019; $d \ge 2$ BB1/BB2 new) |
| **Theorem 3** | Exact 1D global convergence phase transition & minimum period-4 condition number + open-basin attracting 4-cycles | $\kappa_{\mathrm{conv}}(1\mathrm{D}) = \kappa_4^*(1\mathrm{D}) = 3 + \sqrt{5} = 2\varphi^2 \approx 5.2361$ (sharpens BDH 2019 $\frac{8 + 3\sqrt{5}}{2} \approx 7.3541$ on the same normalized golden orbit); rank-1 Jacobian eigenvalues $\{0, \varphi^{-4}\}$ for all $\kappa > 3 + \sqrt{5}$ | `PARTIAL_OVERLAP` (sharpens BDH 2019; credits Garijo–Jarque / Gardini et al.) |
| **Theorem 4** | Open-basin exponential divergence $\|x_k\| \to \infty$ on globally $C^{1,1}$ (and $C^\infty$-smoothable) $f \in \mathcal{F}_{\mu, L}(\mathbb{R})$ | Exact rational orbit $|x_{2m}| = (16/5)^m \to \infty$ at $\kappa = \frac{899}{19} \approx 47.32$; open-basin projective eigenvalue $-\frac{1}{5}$ at $\kappa = \frac{1693}{13}$ (and $C^\infty$-smoothable at $\kappa = \frac{9299}{59}$) | `NOVEL` |
| **Theorem 5** | Exact two-sided BB1-vs-BB2 separations in $\mathbb{R}^2$ (exact 1-step $R_1$ vs $R_2$ + 2D trajectory and open-set separations) | $\Theta(\kappa)$ BB2 superiority on $\alpha_k \ge 2\alpha_{k+1}$ ($R_1 = \kappa - 1$ vs $R_2 = 1$); exact rational 2D witnesses where BB2 hits $(0,0)$ in 3–4 steps while BB1 cycles ($\kappa = 6$) or blows up exponentially, plus open-set $\mathbb{R}^4$ separation | `NOVEL` |
| **Theorem 6** | Fixed-cap BB 1-step Lyapunov frontiers past $2/L$ and fixed-damping BB1-vs-BB2 1-step certificate separation | Capped BB converges up to $L\bar{\alpha} < 2 + \frac{1}{\kappa - 1}$ (BB1-specific optimal cap $c^*(\kappa) = \frac{\kappa(\kappa+1) - (\kappa-1)\sqrt{\kappa(\kappa+4)}}{2}$, BB2 valid on $c \ge \frac{2\kappa}{\kappa+1}$); Damped BB1 achieves $O(\kappa)$ ($\rho \le 1 - \frac{1}{\kappa+2}$) vs Damped BB2 1-step weighted certificate obstruction $\Omega(\kappa^2)$ ($\rho \ge 1 - \frac{16}{(\kappa+1)^2}$) | `NOVEL` (fixed-cap & fixed-damping 1-step certificates) |

### 1.3 Normalization and Exact Interpolation Preliminaries

By rescaling the domain and objective ($x \mapsto x - x^*$, $f \mapsto \frac{1}{\mu}(f - f^*)$), the condition number $\kappa = L/\mu$ and all dimensionless contraction ratios are invariant; we work interchangeably with general $(\mu, L)$ and the normalized parameterization $(\mu, L) = (1, \kappa)$.

Recall the exact finite-point $\mathcal{F}_{\mu, L}$-interpolation theorem of Taylor, Hendrickx, & Glineur (2017): a finite set $\{(x_i, g_i, f_i)\}_{i \in I} \subset \mathcal{H} \times \mathcal{H} \times \mathbb{R}$ admits an interpolant $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ if and only if for all ordered pairs $(i, j) \in I \times I$,
$$
f_j - f_i - \langle g_i, x_j - x_i \rangle
- \frac{\|g_j - g_i\|^2 + \mu L \|x_j - x_i\|^2 - 2\mu\langle g_j - g_i, x_j - x_i \rangle}{2(L - \mu)} \ge 0.
\tag{1.1}
$$
Summing (1.1) for $(i, j)$ and $(j, i)$ yields the cocoercivity inequality
$$
Q_{\mathrm{coco}}(s, y) := (L + \mu)\langle s, y \rangle - \|y\|^2 - \mu L \|s\|^2 \ge 0,
\qquad s = x_j - x_i, \; y = g_j - g_i.
\tag{1.2}
$$
In dimension $d = 1$, a continuous piecewise-linear function $g : \mathbb{R} \to \mathbb{R}$ with $g(0) = 0$ whose segment slopes all lie in $[\mu, L]$ has antiderivative $f(x) = \int_0^x g(t)\,dt \in \mathcal{F}_{\mu, L}(\mathbb{R})$ (globally $C^{1,1}$), and any finite sample $\{(x_i, g(x_i), f(x_i))\}$ satisfies (1.1) identically.

---

## 2. Theorem 1: Universal Hilbert-Space Global $R$-Linear Convergence Beyond $\kappa = 2$

**Theorem 1 (All-Dimension Global $R$-Linear Convergence Past $\kappa = 2$ and 1-Step Sharpness).**
*Let $\mathcal{H}$ be any real Hilbert space, $0 < \mu < L$, $\kappa = L/\mu$, and $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ (or more generally, let $g : \mathcal{H} \to \mathcal{H}$ be any operator with $g(x^*) = 0$ satisfying the two-sided sector inequality (1.2), $(L + \mu)\langle s, y \rangle - \|y\|^2 - \mu L \|s\|^2 \ge 0$ for all $s = x - x'$, $y = g(x) - g(x')$; note that for non-gradient operators, $\mu$-strong monotonicity and $\frac{1}{L}$-cocoercivity alone do not imply (1.2), e.g., $g = I + \frac{\sqrt{5}}{2} J$ on $\mathbb{R}^2$). Let $\{x_k\}_{k \ge 0}$ be generated from arbitrary distinct $x_0 \neq x_1$ (for instance, from any $x_0$ and positive warm-up step $x_1 = x_0 - \alpha_0 g_0$) by either pure BB1 or pure BB2, terminating at $x^*$ with convention $V_j := 0$ ($j \ge k$) if $g_k = 0$.*

*(a) **(Exact Step-Weighted Lyapunov Inequality).** Define the step-weighted gradient energy $V_k := \alpha_k \|g_k\|^2$ ($k \ge 1$). Then for every $k \ge 1$ and both BB1 and BB2,*
$$
\alpha_{k+1} \|g_{k+1}\|^2 \le \frac{(\kappa - 1)^2}{\kappa}\,\alpha_k \|g_k\|^2.
\tag{2.1}
$$
*Consequently, for every $\kappa \in \left[1, \varphi^2\right) = \left[1, \frac{3 + \sqrt{5}}{2}\right) \approx [1, 2.618034)$, both pure BB1 and pure BB2 converge globally $R$-linearly to $x^*$ in every Hilbert space $\mathcal{H}$:*
$$
\|g_k\|^2 \le \kappa \rho^{k-1} \|g_1\|^2,
\qquad
\|x_k - x^*\|^2 \le \frac{\kappa}{\mu^2} \rho^{k-1} \|g_1\|^2,
\qquad
f(x_k) - f^* \le \frac{\kappa}{2\mu} \rho^{k-1} \|g_1\|^2,
\qquad
\rho := \frac{(\kappa - 1)^2}{\kappa} < 1.
$$
*In particular, at the classical fixed-step stalling boundary $\kappa = 2$, both pure BB1 and pure BB2 still contract with exact per-step factor $\rho = \frac{1}{2}$.*

*(b) **(Exact 1-Step Markovian Tightness).** For every positive weight function $w : [1/L, 1/\mu] \to (0, \infty)$ and every quadratic-homogeneous energy $E_k \in \{f(x_k) - f^*, \|x_k - x^*\|^2, \|g_k\|^2\}$,*
$$
\sup_{f \in \mathcal{F}_{\mu, L}(\mathcal{H}), \, \alpha_k \in [1/L, 1/\mu]} \frac{w(\alpha_{k+1}) E_{k+1}}{w(\alpha_k) E_k} \ge \frac{(\kappa - 1)^2}{\kappa},
$$
*so $\kappa = \varphi^2 = \frac{3 + \sqrt{5}}{2}$ is the exact unimprovable threshold of any 1-step $(\alpha_k, \alpha_{k+1})$-Markovian homogeneous Lyapunov analysis.*

### Proof of Theorem 1

Fix $k \ge 1$. If $g_k = 0$ then $g_{k+1} = 0$ and (2.1) is trivial; assume $\|g_k\| > 0$. Set $s_k = x_{k+1} - x_k = -\alpha_k g_k$ and $y_k = g_{k+1} - g_k$, and normalize $\mu = 1$, $L = \kappa$ (so $a := \alpha_k \in [1/\kappa, 1]$ and $b := \alpha_{k+1} \in [1/\kappa, 1]$).

#### Step 1: Exact Gram-Matrix `LDL^T` Identity for BB1

In the 2-vector basis $v = (g_k, g_{k+1}) \in \mathcal{H}^2$, we have $s_k = -a g_k$ and $y_k = g_{k+1} - g_k$. The exact BB1 definition $b \langle s_k, y_k \rangle = \|s_k\|^2$ reads
$$
B_1(g_k, g_{k+1}) := a b \left(\|g_k\|^2 - \langle g_k, g_{k+1} \rangle\right) - a^2 \|g_k\|^2 = 0.
\tag{2.2}
$$
Combine the cocoercivity form $Q_{\mathrm{coco}}(s_k, y_k) \ge 0$ with the BB1 identity using the exact multipliers $\lambda_{\mathrm{coco}} = 1$ and $\nu_1 = -\frac{(\kappa + 1)a - 2}{a b}$. Since $\|g_{k+1}\|^2 = \|g_k\|^2 - \frac{2}{a}\langle s_k, y_k\rangle + \|y_k\|^2$ and $Q_{\mathrm{coco}}(s_k, y_k) = (\kappa + 1)\langle s_k, y_k\rangle - \|y_k\|^2 - \kappa a^2 \|g_k\|^2$, direct expansion gives the exact zero-residual $2 \times 2$ Gram-matrix identity
$$
R_1(a, b)\,\|g_k\|^2 - \|g_{k+1}\|^2
= Q_{\mathrm{coco}}(s_k, y_k) - \frac{(\kappa + 1)a - 2}{a b}\,B_1(g_k, g_{k+1}),
\tag{2.3}
$$
where
$$
R_1(a, b) := 1 - \frac{2a}{b} + a^2\left(\frac{\kappa + 1}{b} - \kappa\right).
\tag{2.4}
$$
Because $Q_{\mathrm{coco}}(s_k, y_k) \ge 0$ and $B_1(g_k, g_{k+1}) = 0$, the residual $2 \times 2$ Gram matrix on $(g_k, g_{k+1})$ is identically zero (trivially PSD with `LDL^T` diagonal $(0, 0)$), proving $\|g_{k+1}\|^2 \le R_1(a, b)\|g_k\|^2$ for every $f \in \mathcal{F}_{1, \kappa}(\mathcal{H})$ and every $(a, b) \in [1/\kappa, 1]^2$.

Now multiply by $\frac{b}{a} > 0$:
$$
H_1(a, b) := \frac{b}{a}\,R_1(a, b) = \frac{b}{a}(1 - \kappa a^2) + (\kappa + 1)a - 2.
$$
For fixed $a \in [1/\kappa, 1]$, $H_1(a, b)$ is affine in $b$, so its maximum over $b \in [1/\kappa, 1]$ is attained at $b = 1$ or $b = 1/\kappa$:
- At $b = 1$: $H_1(a, 1) = \frac{1}{a} + a - 2$, and
  $$
  \frac{(\kappa - 1)^2}{\kappa} - H_1(a, 1)
  = \left(\kappa + \frac{1}{\kappa}\right) - \left(a + \frac{1}{a}\right)
  = \frac{(\kappa - a)(\kappa a - 1)}{\kappa a} \ge 0 \qquad (\forall a \in [1/\kappa, 1]).
  $$
- At $b = 1/\kappa$: $H_1(a, 1/\kappa) = \frac{1}{\kappa a} + \kappa a - 2$, and
  $$
  \frac{(\kappa - 1)^2}{\kappa} - H_1\!\left(a, \frac{1}{\kappa}\right)
  = \frac{(1 - a)(\kappa^2 a - 1)}{\kappa a} \ge 0 \qquad (\forall a \in [1/\kappa, 1]).
  $$
Hence $b\|g_{k+1}\|^2 \le \frac{(\kappa - 1)^2}{\kappa}\,a\|g_k\|^2$, proving (2.1) for BB1.

#### Step 2: Exact Gram-Matrix `LDL^T` Identity and Two-Branch Proof for BB2

For BB2, the defining equality is
$$
B_2(g_k, g_{k+1}) := b\|y_k\|^2 - \langle s_k, y_k \rangle = 0.
\tag{2.5}
$$
Write $\|g_{k+1}\|^2 = \|g_k\|^2 - \frac{2}{a}\langle s_k, y_k\rangle + \|y_k\|^2$. Using $B_2 = 0$, we eliminate $\|y_k\|^2 = \frac{1}{b}\langle s_k, y_k\rangle$:
$$
\|g_{k+1}\|^2 = \|g_k\|^2 - \left(\frac{2}{a} - \frac{1}{b}\right)\langle s_k, y_k \rangle.
\tag{2.6}
$$
- **Branch 1 ($a \ge 2b$):** Direct expansion in the $(g_k, g_{k+1})$ basis yields the exact rank-1 sum-of-squares (`LDL^T`) identity
  $$
  \left(1 - \frac{a}{b}\right)^2 \|g_k\|^2 - \|g_{k+1}\|^2
  = \frac{a - 2b}{a b^2}\,\|b y_k - s_k\|^2 - \frac{2(a - b)}{a b}\,B_2(g_k, g_{k+1}).
  \tag{2.7}
  $$
  Because $a \ge 2b$ and $B_2(g_k, g_{k+1}) = 0$, the right-hand side is nonnegative, so $\|g_{k+1}\|^2 \le \left(1 - \frac{a}{b}\right)^2 \|g_k\|^2 =: R_2(a, b)\|g_k\|^2$. Multiplying by $\frac{b}{a}$ gives
  $$
  \frac{b}{a}\left(1 - \frac{a}{b}\right)^2 = \frac{b}{a} + \frac{a}{b} - 2 \le \kappa + \frac{1}{\kappa} - 2 = \frac{(\kappa - 1)^2}{\kappa},
  $$
  because $1 \le \frac{a}{b} \le \kappa$ and $t \mapsto t + t^{-1} - 2$ is increasing on $[1, \kappa]$.

- **Branch 2 ($a \le 2b$):** Here $\frac{2}{a} - \frac{1}{b} \ge 0$. Substituting $\|y_k\|^2 = \frac{1}{b}\langle s_k, y_k\rangle$ into $Q_{\mathrm{coco}}(s_k, y_k) \ge 0$ gives
  $$
  \left(\kappa + 1 - \frac{1}{b}\right)\langle s_k, y_k \rangle \ge \kappa a^2 \|g_k\|^2.
  $$
  Since $\kappa + 1 - \frac{1}{b} \ge \kappa + 1 - \kappa = 1 > 0$, combining with (2.6) yields the exact identity (zero residual matrix!):
  $$
  R_2(a, b)\|g_k\|^2 - \|g_{k+1}\|^2
  = \lambda_2\,Q_{\mathrm{coco}}(s_k, y_k) + \nu_2\,B_2(g_k, g_{k+1}),
  \tag{2.8}
  $$
  with exact multipliers
  $$
  \lambda_2 := \frac{2b - a}{a(\kappa b + b - 1)} \ge 0,
  \qquad
  \nu_2 := \frac{\lambda_2 - 1}{b} = \frac{2 - (\kappa + 1)a}{a(\kappa b + b - 1)},
  $$
  and exact ratio
  $$
  R_2(a, b) := 1 - \frac{\kappa a\left(2 - \frac{a}{b}\right)}{\kappa + 1 - \frac{1}{b}}.
  \tag{2.9}
  $$
  Set $u := 1/b \in [1, \kappa]$, so $a \in [1/\kappa, \min(1, 2/u)]$. Then
  $$
  H_2(a, u) := \frac{1}{a u}\,R_2\!\left(a, \frac{1}{u}\right) = \frac{1}{a u} - \frac{\kappa(2 - a u)}{u(\kappa + 1 - u)}.
  $$
  Because $\frac{\partial^2 H_2}{\partial a^2} = \frac{2}{a^3 u} > 0$, $H_2(\cdot, u)$ is strictly convex in $a$ and therefore attains its maximum over $a \in [1/\kappa, \min(1, 2/u)]$ at one of the endpoints:
  1. At $a = 1/\kappa$:
     $$
     \frac{(\kappa - 1)^2}{\kappa} - H_2\!\left(\frac{1}{\kappa}, u\right)
     = \frac{(\kappa - 1)(u - 1)\big(\kappa^2 - (\kappa - 1)u\big)}{\kappa u(\kappa + 1 - u)} \ge 0
     \qquad (\forall u \in [1, \kappa]),
     $$
     since $\kappa^2 - (\kappa - 1)u \ge \kappa^2 - (\kappa - 1)\kappa = \kappa > 0$.
  2. At $a = 2/u$ (which arises only when $u \ge 2$, hence $\kappa \ge u \ge 2$): $H_2(2/u, u) = \frac{1}{2}$, and
     $$
     \frac{(\kappa - 1)^2}{\kappa} - \frac{1}{2} = \frac{(2\kappa - 1)(\kappa - 2)}{2\kappa} \ge 0 \qquad (\forall \kappa \ge 2).
     $$
  3. At $a = 1$ (which arises when $1 \le u \le \min(2, \kappa)$): $H_2(1, u) = \frac{(\kappa - 1)(u - 1)}{u(\kappa + 1 - u)}$, so
     $$
     \frac{(\kappa - 1)^2}{\kappa} - H_2(1, u)
     = \frac{\kappa - 1}{\kappa u(\kappa + 1 - u)}\,\Big[\underbrace{(\kappa - 1)u(\kappa + 1 - u) - \kappa(u - 1)}_{=: \mathcal{B}(u)}\Big].
     $$
     Since $\mathcal{B}(u)$ is a strictly concave quadratic in $u$ (coefficient of $u^2$ is $-(\kappa - 1) < 0$), it suffices to check its endpoints: $\mathcal{B}(1) = \kappa(\kappa - 1) > 0$; if $\kappa \le 2$ then $\mathcal{B}(\kappa) = 0$; if $\kappa \ge 2$ then $\mathcal{B}(2) = 2(\kappa - 1)^2 - \kappa = (2\kappa - 1)(\kappa - 2) \ge 0$.

This completes the proof of (2.1) for both BB1 and BB2. The $R$-linear bounds on $\|g_k\|^2$, $\|x_k - x^*\|^2$, and $f(x_k) - f^*$ follow immediately from $\frac{1}{L} \le \alpha_k \le \frac{1}{\mu}$, $\|g_k\| \ge \mu\|x_k - x^*\|$, and $f(x_k) - f^* \le \frac{1}{2\mu}\|g_k\|^2$, while $\frac{(\kappa - 1)^2}{\kappa} < 1 \iff \kappa^2 - 3\kappa + 1 < 0 \iff \kappa < \frac{3 + \sqrt{5}}{2} = \varphi^2$.

#### Step 3: Proof of Part (b) (Exact 1-Step Tightness with Reachable Incoming Secants)

Fix any unit vector $e \in \mathcal{H}$ and any $x_0 = \beta e$, $x_1 = e$ with $\beta > 1$. Consider the two globally $C^{1,1}$ piecewise-quadratic functions $f^{(1)}, f^{(2)} \in \mathcal{F}_{\mu, L}(\mathcal{H})$ (radial along $e$, quadratic $\frac{\mu}{2}\|x_\perp\|^2$ on $e^\perp$, with $g(0) = 0$ and slope switching at $t = 1$):
1. **$g^{(1)}(t e) = L t\,e$ for $t \le 1$ and $\bigl(L + \mu(t - 1)\bigr)e$ for $t > 1$:** On $(x_0, x_1) = (\beta e, e)$, the secant lies entirely in the slope-$\mu$ region $[1, \infty)$, so the incoming BB step is genuinely realized as $\alpha_1^{\mathrm{BB1}} = \alpha_1^{\mathrm{BB2}} = 1/\mu$. Then $g_1 = L e$ and $x_2 = x_1 - \frac{1}{\mu} L e = (1 - \kappa) e < 0 < 1$, so the next secant $s_1 = x_2 - x_1$ lies entirely in the slope-$L$ region $(-\infty, 1]$, giving $\alpha_2^{\mathrm{BB1}} = \alpha_2^{\mathrm{BB2}} = 1/L$, $g_2 = L(1 - \kappa)e$, $f^{(1)}(x_1) = \frac{L}{2}$, $f^{(1)}(x_2) = \frac{L}{2}(1 - \kappa)^2$, and $E_2 / E_1 = (\kappa - 1)^2$ for all three energies $E \in \{f - f^*, \|x - x^*\|^2, \|g\|^2\}$.
2. **$g^{(2)}(t e) = \mu t\,e$ for $t \le 1$ and $\bigl(\mu + L(t - 1)\bigr)e$ for $t > 1$:** On $(x_0, x_1) = (\beta e, e)$, the incoming secant lies in the slope-$L$ region $[1, \infty)$, realizing $\alpha_1^{\mathrm{BB1}} = \alpha_1^{\mathrm{BB2}} = 1/L$. Then $g_1 = \mu e$ and $x_2 = (1 - 1/\kappa) e \in (0, 1)$, so $s_1$ lies entirely in the slope-$\mu$ region $(-\infty, 1]$, giving $\alpha_2^{\mathrm{BB1}} = \alpha_2^{\mathrm{BB2}} = 1/\mu$, $g_2 = \mu(1 - 1/\kappa)e$, and $E_2 / E_1 = (1 - 1/\kappa)^2$ for all three energies $E \in \{f - f^*, \|x - x^*\|^2, \|g\|^2\}$.

For any positive weight $w$, multiplying these two reachable 1-step ratios eliminates $w(1/L)$ and $w(1/\mu)$:
$$
\left(\sup \frac{w(\alpha_{k+1})E_{k+1}}{w(\alpha_k)E_k}\right)^2
\ge \frac{w(1/L)}{w(1/\mu)}(\kappa - 1)^2 \cdot \frac{w(1/\mu)}{w(1/L)}\left(1 - \frac{1}{\kappa}\right)^2
= \left(\frac{(\kappa - 1)^2}{\kappa}\right)^2.
$$
Taking square roots yields Part (b). $\blacksquare$

---

## 3. Theorem 2: Universal Period-2 and Period-3 Impossibility in All Dimensions $d \ge 1$

**Theorem 2 (Period-2 and Period-3 Impossibility in All Dimensions $d \ge 1$).**
*Let $d \ge 1$ be any dimension and let $f : \mathbb{R}^d \to \mathbb{R}$ be any differentiable function. Neither BB1 nor BB2 admits a nontrivial period-2 cycle ($x_0 \to x_1 \to x_0$ with $x_0 \neq x_1$) or a nontrivial period-3 cycle ($x_0 \to x_1 \to x_2 \to x_0$ with $x_k \neq x_{k+1}$) having positive step sizes $\alpha_k > 0$. (In dimension $d = 1$, this recovers the scalar secant exclusion of Garijo & Jarque, `arXiv:1812.10954`, Theorem B; our algebraic proof extends the exclusion to both BB1 and BB2 in every higher dimension $d \ge 2$.) Consequently, across the class $\mathcal{F}_{\mu, L}(\mathbb{R}^d)$ with $\kappa$ varying, $m = 4$ is the smallest attainable nontrivial cycle period (attained for $\kappa \ge 3 + \sqrt{5}$ by Theorem 3, whereas small-$\kappa$ classes such as $\kappa < \varphi^2$ admit no cycles).*

### Proof of Theorem 2

In any nontrivial period-$m$ cycle $\{x_0, \dots, x_{m-1}\}$ (indices modulo $m$), define $s_k := x_{k+1} - x_k = -\alpha_k g_k \neq 0$, $L_k := \|s_k\|^2 > 0$, and $y_k := g_{k+1} - g_k = \frac{s_k}{\alpha_k} - \frac{s_{k+1}}{\alpha_{k+1}}$ with $\sum_{k=0}^{m-1} s_k = 0$.

1. **Period $m = 2$ (BB1 and BB2):** Since $s_1 = -s_0$, we have $g_0 = -s_0/\alpha_0$ and $g_1 = s_0/\alpha_1$, so $y_0 = (\alpha_0^{-1} + \alpha_1^{-1}) s_0$ is strictly collinear with $s_0$. Hence BOTH BB1 and BB2 give
   $$
   \alpha_1 = \alpha_1^{\mathrm{BB1}} = \alpha_1^{\mathrm{BB2}} = \frac{1}{\alpha_0^{-1} + \alpha_1^{-1}} = \frac{\alpha_0 \alpha_1}{\alpha_0 + \alpha_1} < \alpha_1
   $$
   since $\alpha_0, \alpha_1 > 0$, a contradiction.

2. **Period $m = 3$ for BB1:** Substituting $y_k = \frac{s_k}{\alpha_k} - \frac{s_{k+1}}{\alpha_{k+1}}$ into $\alpha_{k+1} \langle s_k, y_k \rangle = L_k$ gives
   $$
   \frac{\alpha_{k+1}}{\alpha_k} L_k - \langle s_k, s_{k+1} \rangle = L_k
   \iff \frac{\alpha_{k+1}}{\alpha_k} = 1 + \frac{\langle s_k, s_{k+1} \rangle}{L_k}.
   $$
   Since $s_0 + s_1 + s_2 = 0$, we have $2\langle s_k, s_{k+1}\rangle = L_{k+2} - L_k - L_{k+1}$, and hence
   $$
   \frac{\alpha_{k+1}}{\alpha_k} = \frac{L_{k+2} + L_k - L_{k+1}}{2 L_k} \qquad (k = 0, 1, 2).
   $$
   Set $X := L_2 + L_0 - L_1$, $Y := L_0 + L_1 - L_2$, $Z := L_1 + L_2 - L_0$. Because $\alpha_{k+1}/\alpha_k > 0$, we must have $X, Y, Z > 0$, and $2 L_0 = X + Y$, $2 L_1 = Y + Z$, $2 L_2 = Z + X$. Multiplying the three cyclic ratios yields
   $$
   1 = \frac{\alpha_1}{\alpha_0}\frac{\alpha_2}{\alpha_1}\frac{\alpha_0}{\alpha_2}
   = \frac{X Y Z}{(X + Y)(Y + Z)(Z + X)} \le \frac{1}{8}
   $$
   by AM–GM ($X + Y \ge 2\sqrt{XY}$, etc.), a contradiction.

3. **Period $m = 3$ for BB2:** Substituting $y_k = \frac{s_k}{\alpha_k} - \frac{s_{k+1}}{\alpha_{k+1}}$ into $\alpha_{k+1}\|y_k\|^2 = \langle s_k, y_k\rangle$ and setting $r_k := \alpha_{k+1}/\alpha_k > 0$ yields
   $$
   L_k r_k^2 - (L_k + 2\langle s_k, s_{k+1}\rangle) r_k + (L_{k+1} + \langle s_k, s_{k+1}\rangle) = 0.
   $$
   Using $2\langle s_k, s_{k+1}\rangle = L_{k+2} - L_k - L_{k+1}$, this simplifies to
   $$
   L_k r_k^2 + (L_{k+1} - L_{k+2}) r_k + \frac{L_{k+1} - L_k + L_{k+2}}{2} = 0 \qquad (k = 0, 1, 2).
   $$
   Choose $k \in \{0, 1, 2\}$ such that $L_{k+1} = \max(L_0, L_1, L_2)$. Then $L_k > 0$, $L_{k+1} - L_{k+2} \ge 0$, and $L_{k+1} - L_k + L_{k+2} \ge L_{k+2} > 0$, so the left-hand side is strictly positive for every $r_k > 0$, a contradiction. $\blacksquare$

---

## 4. Theorem 3: Exact 1D Global Convergence Phase Transition at $\kappa_{\mathrm{conv}}(1\mathrm{D}) = \kappa_4^*(1\mathrm{D}) = 3 + \sqrt{5}$

In dimension $d = 1$, BB1 and BB2 coincide identically with the secant method applied to $g(x) = f'(x) = 0$:
$$
x_{k+1} = x_k - \frac{x_k - x_{k-1}}{g_k - g_{k-1}}\,g_k = \frac{x_{k-1} g_k - x_k g_{k-1}}{g_k - g_{k-1}}.
\tag{4.1}
$$

**Theorem 3 (Exact 1D Global Convergence and Period-4 Limit-Cycle Phase Transition).**
*In dimension $d = 1$, the exact threshold separating global $R$-linear convergence from non-convergent limit cycles on $\mathcal{F}_{\mu, L}(\mathbb{R})$ is $\kappa^* = 3 + \sqrt{5} = 2\varphi^2 \approx 5.23606798$:*

*(a) **(Global $R$-Linear Convergence Below $3 + \sqrt{5}$).** For every $\kappa \in [1, 3 + \sqrt{5})$, every $f \in \mathcal{F}_{\mu, L}(\mathbb{R})$, and every distinct initial pair $(x_0, x_1) \in \mathbb{R}^2$, pure BB1/BB2 converges globally $R$-linearly to $x^*$.*

*(b) **(Exact Lower Bound for All 1D Period-4 Cycles).** Every nontrivial period-4 cycle of pure BB1/BB2 on any $f \in \mathcal{F}_{\mu, L}(\mathbb{R})$ satisfies $\kappa \ge 3 + \sqrt{5}$; moreover, if equality $\kappa = 3 + \sqrt{5}$ holds, then up to centering at $x^*$, scaling, reflection, and cyclic relabeling, the cycle is uniquely the golden 4-cycle $(1, \sqrt{5} - 2, -1, -(\sqrt{5} - 2))$ (which also occurs at every $\kappa > 3 + \sqrt{5}$, including the normalized Burdakov–Dai–Huang 2019 orbit at $\kappa = \frac{8 + 3\sqrt{5}}{2}$).*

*(c) **(Sharp Witness at $3 + \sqrt{5}$ and Open-Basin Attracting 4-Cycles for All $\kappa > 3 + \sqrt{5}$).** At $\kappa = 3 + \sqrt{5}$, the even piecewise-quadratic $C^{1,1}$ function $f_{u} \in \mathcal{F}_{1/2, (3+\sqrt{5})/2}(\mathbb{R})$ (with odd derivative $g_u$, $u = \sqrt{5} - 2$) attains the exact golden 4-cycle. Moreover, for every $\kappa > 3 + \sqrt{5}$ (setting $r := \frac{1}{\kappa - 1} \in (0, u)$), the even piecewise-quadratic function $f_r \in \mathcal{F}_{1/2, \kappa/2}(\mathbb{R})$ with odd derivative*
$$
g_r(x) = \begin{cases}
\dfrac{1}{2}\left(1 + \dfrac{1}{r}\right) x, & |x| \le r, \\[6pt]
\dfrac{1}{2} x + \dfrac{1}{2}, & x > r, \\[6pt]
\dfrac{1}{2} x - \dfrac{1}{2}, & x < -r,
\end{cases}
\tag{4.2}
$$
*is $C^\infty$ in a neighborhood of all four cycle points $(\pm 1, \pm u)$, and the golden 4-cycle is **locally attracting with one zero multiplier** — exact sign-normalized half-return map $S_2 := -T^2$ Jacobian eigenvalues $\{0, -\varphi^{-2}\}$ and full 4-step return-map $T^4$ Jacobian eigenvalues $\{0, \varphi^{-4}\}$ ($\varphi^{-4} = \frac{7 - 3\sqrt{5}}{2} \approx 0.1459 < 1$) — trapping the nonempty open rectangle $(r, \infty) \times \left(r, \frac{1 - 3r}{1 + r}\right) \setminus \{(x, x)\}$ of initializations. For any clearance $\delta > 0$ such that $(1, u) \in \mathcal{U}_\delta := (r + \delta, \infty) \times \left(r + \delta, \frac{1 - 3r}{1 + r} - \delta\right) \setminus \{(x, x)\}$, $f_r$ can be mollified to $C^\infty(\mathbb{R}) \cap \mathcal{F}_{1/2, \kappa/2}(\mathbb{R})$ without altering the cycle or any trajectory initialized in $\mathcal{U}_\delta$.*

### Proof of Theorem 3

Normalize $x^* = 0$, $g(0) = 0$, $\mu = 1$, $L = \kappa > 1$.

#### Proof of Part (a) (Global $R$-Linear Convergence for $\kappa < 3 + \sqrt{5}$)

We establish three elementary step lemmas valid for all $f \in \mathcal{F}_{1, \kappa}(\mathbb{R})$:

1. **Opposite-Sign Contraction Lemma.** Whenever $x_{k-1} x_k < 0$, write WLOG $x_{k-1} = -a < 0 < b = x_k$, with $h_{k-1} := -g_{k-1} \in [a, \kappa a]$ and $g_k \in [b, \kappa b]$. Then $x_{k+1} = \frac{b h_{k-1} - a g_k}{h_{k-1} + g_k} \in (-a, b)$, and:
   - If $x_{k+1} > 0$: since $h_{k-1} + g_k \le \kappa(a + b)$ and $g_k \ge b$,
     $$
     0 < x_{k+1} = b - \frac{(a + b) g_k}{h_{k-1} + g_k} \le b - \frac{(a + b)b}{\kappa(a + b)} = \left(1 - \frac{1}{\kappa}\right) b,
     $$
     and $g_k - g_{k+1} \ge x_k - x_{k+1} \ge \frac{1}{\kappa} x_k \ge \frac{1}{\kappa^2} g_k$, giving $g_{k+1} \le \left(1 - \frac{1}{\kappa^2}\right) g_k$.
   - Symmetrically, if $x_{k+1} < 0$, then $|x_{k+1}| \le \left(1 - \frac{1}{\kappa}\right)|x_{k-1}|$ and $|g_{k+1}| \le \left(1 - \frac{1}{\kappa^2}\right)|g_{k-1}|$.

2. **Same-Sign Overshoot Perfect-Square Lemma.** Suppose $x_{k-1} x_k > 0$ (WLOG $x_{k-1}, x_k > 0$, rescale $x_k = 1$, so $g_k \in [1, \kappa]$).
   - If $x_{k+1} > 0$, then since $\alpha_k \ge 1/\kappa$ and $g_k \ge 1$, $0 < x_{k+1} \le 1 - 1/\kappa$ and $g_{k+1} \le (1 - 1/\kappa^2) g_k$.
   - If $x_{k+1} = -c < 0$ (overshoot), then since $\alpha_k \le 1$, we have $c = \alpha_k g_k - 1 \le g_k - 1$. Now $(x_k, x_{k+1}) = (1, -c)$ have opposite signs, so $x_{k+2} \in (-c, 1)$.
     **Subcase (i): $x_{k+2} = -d < 0$** (enters a same-sign pair $(x_{k+1}, x_{k+2})$ on the negative side).
     Set $h_2 := -g_{k+1} > 0$ and $h_3 := -g_{k+2} > 0$. By (4.1), $d = \frac{c g_k - h_2}{g_k + h_2}$, i.e., $h_2(1 + d) = (c - d) g_k$. From $f \in \mathcal{F}_{1, \kappa}(\mathbb{R})$ on $-c < -d < 0$, we have $h_3 \le \kappa d$ and $h_2 - h_3 \ge c - d$, so $h_2 \ge c + h_3 - d$. Notice also $d = \frac{c g_k - h_2}{g_k + h_2} < \frac{c g_k}{g_k} = c \le g_k - 1$, so $g_k - 1 - d > 0$. Substituting $h_2 \ge c + h_3 - d$ into $h_2(1 + d) = (c - d)g_k$ and then bounding $c \le g_k - 1$ gives the exact perfect-square bound:
     $$
     h_3(1 + d) \le c(g_k - 1 - d) - d(g_k - 1) + d^2 \le (g_k - 1)(g_k - 1 - d) - d(g_k - 1) + d^2 = (g_k - 1 - d)^2.
     \tag{4.3}
     $$
     Let $r := h_3 / g_k > 0$. Since $h_3 \le \kappa d$, we have $d \ge \frac{g_k r}{\kappa}$. Because the left-hand side of (4.3) is increasing in $d$ and the right-hand side is decreasing in $d \in (0, g_k - 1)$, replacing $d$ by $\frac{g_k r}{\kappa}$ and dividing by $g_k^2$ yields
     $$
     \frac{r}{g_k} + \frac{r^2}{\kappa} \le \left(1 - \frac{1}{g_k} - \frac{r}{\kappa}\right)^2.
     $$
     Since $1 - \frac{1}{g_k} - \frac{r}{\kappa} \ge \frac{g_k - 1 - d}{g_k} > 0$, the left-hand side is decreasing in $g_k \in [1, \kappa]$ and the right-hand side is increasing in $g_k \in [1, \kappa]$. Replacing $g_k \le \kappa$ and multiplying by $\kappa^2$ yields
     $$
     \kappa r + \kappa r^2 \le (\kappa - 1 - r)^2
     \iff (\kappa - 1) r^2 + (3\kappa - 2) r - (\kappa - 1)^2 \le 0.
     \tag{4.4}
     $$
     Hence $r = \frac{|g_{k+2}|}{|g_k|} \le d^*(\kappa)$, where $d^*(\kappa)$ is the unique positive root of (4.4). Evaluating the quadratic at $r = 1$ gives
     $$
     (\kappa - 1) + (3\kappa - 2) - (\kappa - 1)^2 = -\left(\kappa^2 - 6\kappa + 4\right) > 0 \iff \kappa \in (3 - \sqrt{5}, 3 + \sqrt{5}),
     $$
     so $d^*(\kappa) < 1$ for every $\kappa \in (1, 3 + \sqrt{5})$!

3. **Alternating-Return AM–GM Lemma (Subcase (ii): $x_{k+2} = b > 0$).**
   If $x_{k+2} = b = \frac{h_2 - c g_k}{h_2 + g_k} \in (0, 1)$, then $h_2 = g_k \frac{c + b}{1 - b}$, and by the Opposite-Sign Lemma $g_{k+2} \le (1 - 1/\kappa^2) g_k$. If the subsequent iterates continue alternating signs forever, both bracket endpoints contract by $1 - 1/\kappa$ every two steps and $x_j \to 0$ $R$-linearly. If the alternation exits to a same-sign pair on the positive side at step $k + m$ ($m \ge 3$), then $0 < x_{k+m} < x_{k+m-1} \le x_{k+2}$ gives $|g_{k+m}| < g_{k+2} \le (1 - 1/\kappa^2)^{\lfloor m/2 \rfloor} g_k$.
   Finally, if $x_{k+3} = -d \in (-c, 0)$ (the first negative return inside $(-c, 0)$), then $h_2(b + d) = g_{k+2}(c - d)$. Substituting $h_2 = g_k \frac{c + b}{1 - b}$ and $g_{k+2} \le \kappa b$ yields
   $$
   g_k (c + b)(b + d) \le \kappa b(1 - b)(c - d) \le \kappa b(c - d).
   $$
   Dividing by $b > 0$ and applying AM–GM ($b + \frac{cd}{b} \ge 2\sqrt{cd}$) gives
   $$
   g_k (\sqrt{c} + \sqrt{d})^2 \le g_k\left(c + d + b + \frac{cd}{b}\right) \le \kappa (c - d) = \kappa(\sqrt{c} - \sqrt{d})(\sqrt{c} + \sqrt{d}),
   $$
   so $\sqrt{d} \le \frac{\kappa - g_k}{\kappa + g_k}\sqrt{c}$, i.e., $d \le c\left(\frac{\kappa - g_k}{\kappa + g_k}\right)^2 \le (g_k - 1)\left(\frac{\kappa - g_k}{\kappa + g_k}\right)^2$. Using $|g_{k+3}| \le \kappa d$, the AM–GM bound $\frac{(g_k - 1)(\kappa - g_k)}{g_k} = \kappa + 1 - (g_k + \kappa/g_k) \le (\sqrt{\kappa} - 1)^2$, and monotonicity $\frac{\kappa - g_k}{(\kappa + g_k)^2} \le \frac{\kappa - 1}{(\kappa + 1)^2}$ for $g_k \ge 1$, we obtain
   $$
   \frac{|g_{k+3}|}{|g_k|}
   \le \frac{\kappa(g_k - 1)}{g_k}\left(\frac{\kappa - g_k}{\kappa + g_k}\right)^2
   \le (\sqrt{\kappa} - 1)^2 \frac{\kappa(\kappa - 1)}{(\kappa + 1)^2}
   =: \rho_{\mathrm{alt}}(\kappa).
   $$
   For $\kappa < 3 + \sqrt{5} < \frac{21}{4}$, $\sqrt{\kappa} < \frac{23}{10}$ and $\rho_{\mathrm{alt}}(\kappa) < \frac{169}{100}\cdot\frac{357}{625} = \frac{60333}{62500} < 1$. Any further alternating steps before exiting on the negative side only shrink the negative endpoint by $1 - 1/\kappa^2$ per pair of steps.

Combining the three lemmas with explicit per-step elapsed-time accounting (if any iterate hits $x_k = 0$, the algorithm terminates immediately at $x^* = 0$): set $q := 1 - \kappa^{-2} \in (0, 1)$ and define the per-step $R$-linear rate
$$
\bar{\rho}(\kappa) := \max\!\left\{q^{1/3}, \, \bigl(d^*(\kappa)\bigr)^{1/2}, \, \bigl(\rho_{\mathrm{alt}}(\kappa)\bigr)^{1/4}\right\} < 1.
$$
If $(x_0, x_1)$ starts with opposite signs, the iterates contract geometrically by $q$ every two steps (i.e., $q^{1/2} < \bar{\rho}(\kappa)$ per step) until either convergence or the first same-sign pair occurs. From any same-sign pair $(x_{t_j - 1}, x_{t_j})$, every completed block of elapsed length $m = t_{j+1} - t_j$ to the next same-sign entry $t_{j+1}$ satisfies $|g_{t_{j+1}}| \le \bar{\rho}(\kappa)^m |g_{t_j}|$:
- $m = 1$ (same-sign contraction): $|g_{t_j + 1}| \le q |g_{t_j}| \le \bar{\rho}(\kappa) |g_{t_j}|$;
- $m = 2$ (negative overshoot exit): $|g_{t_j + 2}| \le d^*(\kappa) |g_{t_j}| \le \bar{\rho}(\kappa)^2 |g_{t_j}|$;
- $m \ge 3$ positive-side exit: $|g_{t_j + m}| \le q^{\lfloor m/2 \rfloor} |g_{t_j}| \le q^{m/3} |g_{t_j}| \le \bar{\rho}(\kappa)^m |g_{t_j}|$ (since $\lfloor m/2 \rfloor \ge m/3$ for all $m \ge 3$);
- $m \ge 3$ negative-side exit: $|g_{t_j + m}| \le \rho_{\mathrm{alt}}(\kappa)\, q^{\lfloor (m - 3)/2 \rfloor} |g_{t_j}| \le \bar{\rho}(\kappa)^{4 + 3\lfloor(m - 3)/2\rfloor} |g_{t_j}| \le \bar{\rho}(\kappa)^m |g_{t_j}|$ (since $4 + 3\lfloor(m - 3)/2\rfloor \ge m$ for every integer $m \ge 3$).

Inside an alternating block of arbitrary (or infinite) length after a single bounded overshoot $|x_{t_j+1}| \le (\kappa - 1)|x_{t_j}|$, both bracket endpoints shrink geometrically by $1 - 1/\kappa$ every two steps (and $|g|$ shrinks by $q$ every two steps). Hence $|g_k| \le C(\kappa)\,\bar{\rho}(\kappa)^k |g_1|$ for all $k \ge 1$, yielding global $R$-linear convergence for every $\kappa \in [1, 3 + \sqrt{5})$.

#### Proof of Part (b) (Exact Lower Bound $\kappa \ge 3 + \sqrt{5}$ for All 1D Period-4 Cycles)

Suppose $(x_0, x_1, x_2, x_3)$ is a nontrivial 1D period-4 cycle of (4.1) on $f \in \mathcal{F}_{1, \kappa}(\mathbb{R})$ (so $0 \notin \{x_0, x_1, x_2, x_3\}$).
- If all four points have the same sign (say $> 0$), then $x_{k+1} = x_k - \alpha_k g_k < x_k$ strictly decreases forever, impossible.
- If three have one sign and one has the other (WLOG $x_0, x_1, x_2 > 0 > x_3$), then $(x_2, x_3)$ opposite signs $\implies x_0 < x_2$, $(x_3, x_0)$ opposite signs $\implies x_1 < x_0$, and $(x_0, x_1)$ both $>0 \implies x_2 < x_1$, giving $x_0 < x_2 < x_1 < x_0$, impossible.
- If signs alternate $(+, -, +, -)$, then $\max(|x_k|, |x_{k-1}|)$ strictly decreases every two steps by the Opposite-Sign Lemma, impossible.

Hence every 1D period-4 cycle necessarily has sign pattern $(+, +, -, -)$ up to cyclic shift and reflection, with exact ordering $x_2 < x_3 < 0 < x_1 < x_0$. Write $a = x_0 > b = x_1 > 0$, $c = -x_2 > d = -x_3 > 0$, $g_0 > g_1 > 0$, $h_2 = -g_2 > h_3 = -g_3 > 0$. The four secant equations (4.1) solve directly for the consecutive gradient ratios:
$$
\frac{g_1}{g_0} = \frac{b + c}{a + c}, \qquad
\frac{h_2}{g_1} = \frac{c - d}{b + d}, \qquad
\frac{h_3}{h_2} = \frac{a + d}{a + c}, \qquad
\frac{g_0}{h_3} = \frac{a - b}{b + d}.
\tag{4.5}
$$
Multiplying all four ratios gives the exact algebraic consistency condition
$$
(b + c)(c - d)(a + d)(a - b) = (a + c)^2 (b + d)^2.
\tag{4.6}
$$
Compute the four piecewise secant slopes across $(-c, -h_2) < (-d, -h_3) < (0, 0) < (b, g_1) < (a, g_0)$:
$$
s_1 = \frac{g_0 - g_1}{a - b} = \frac{g_0}{a + c}, \qquad
s_2 = \frac{g_1}{b} = \frac{g_0(b + c)}{b(a + c)}, \qquad
s_4 = \frac{h_2 - h_3}{c - d} = \frac{h_2}{a + c}, \qquad
s_3 = \frac{h_3}{d} = \frac{h_2(a + d)}{d(a + c)}.
$$
Therefore
$$
\frac{s_2}{s_1} = 1 + \frac{c}{b}, \qquad \frac{s_3}{s_4} = 1 + \frac{a}{d}.
$$
Set $u := b/a \in (0, 1)$, $v := d/c \in (0, 1)$, $\lambda := c/a > 0$, $X := u/\lambda > 0$, $Y := \lambda v > 0$, $P := X Y = u v \in (0, 1)$, $S := X + Y \ge 2\sqrt{P}$, and $T := u + v \ge 2\sqrt{P}$. Observing that $(1 + \lambda)(u/\lambda + v) = X + Y + u + v = S + T$, dividing (4.6) by $a^2 c^2$ transforms it into
$$
\mathcal{F}(S, T, P) := (S + T)^2 - (1 + P + S)(1 + P - T) = 0.
\tag{4.7}
$$
Suppose for contradiction that $P > (\sqrt{5} - 2)^2 = 9 - 4\sqrt{5}$. Then $\sqrt{P} > \sqrt{5} - 2 > \frac{1}{5}$ and $P < 1$, so for all $S, T \ge 2\sqrt{P}$:
$$
\frac{\partial \mathcal{F}}{\partial S} = 2S + 3T - (1 + P) \ge 10\sqrt{P} - 2 > 0,
\qquad
\frac{\partial \mathcal{F}}{\partial T} = 3S + 2T + (1 + P) > 0.
$$
Hence
$$
0 = \mathcal{F}(S, T, P) \ge \mathcal{F}(2\sqrt{P}, 2\sqrt{P}, P) = 16P - \big((1 + P)^2 - 4P\big) = -(P^2 - 18P + 1) > 0
$$
because $P \in (9 - 4\sqrt{5}, 1) \subset (9 - 4\sqrt{5}, 9 + 4\sqrt{5})$, a contradiction! Thus $P \le (\sqrt{5} - 2)^2$, with equality if and only if $S = T = 2\sqrt{P}$, i.e., $X = Y = u = v = \sqrt{5} - 2$ and $\lambda = 1$. Consequently,
$$
\kappa^2 \ge \frac{s_2}{s_1}\cdot\frac{s_3}{s_4} = \left(1 + \frac{1}{X}\right)\left(1 + \frac{1}{Y}\right)
= 1 + \frac{S}{P} + \frac{1}{P}
\ge \left(1 + \frac{1}{\sqrt{P}}\right)^2
\ge \left(1 + \frac{1}{\sqrt{5} - 2}\right)^2 = (3 + \sqrt{5})^2,
$$
proving $\kappa \ge 3 + \sqrt{5}$ with unique equality at the symmetric golden 4-cycle.

#### Proof of Part (c) (Exact Golden 4-Cycle and Open-Basin Attraction)

For any $r \in (0, u]$ where $u = \sqrt{5} - 2$, $g_r$ in (4.2) is odd, continuous, and piecewise-linear with slopes $\mu = \frac{1}{2}$ on $|x| > r$ and $L(r) = \frac{1}{2}(1 + 1/r)$ on $|x| < r$, so $f_r(x) = \int_0^x g_r(t)\,dt \in \mathcal{F}_{1/2, \kappa(r)/2}(\mathbb{R})$ with $\kappa(r) = 1 + 1/r$ (equalling $3 + \sqrt{5}$ at $r = u$, and taking every value $\kappa > 3 + \sqrt{5}$ as $r = \frac{1}{\kappa - 1}$ ranges over $(0, u)$).

At $x_0 = 1$, $x_1 = u = \sqrt{5} - 2$: since $1 > u \ge r$, we have $g_r(1) = 1$ and $g_r(u) = \frac{1}{2}(u + 1) = \frac{\sqrt{5} - 1}{2} = \varphi^{-1}$. Direct evaluation in $\mathbb{Q}(\sqrt{5})$ yields:
- $x_2 = u - \frac{u - 1}{\varphi^{-1} - 1}\varphi^{-1} = u - 2\varphi^{-1} = (\sqrt{5} - 2) - (\sqrt{5} - 1) = -1$;
- $x_3 = -1 - \frac{-1 - u}{-1 - \varphi^{-1}}(-1) = \frac{u - \varphi^{-1}}{1 + \varphi^{-1}} = -u$;
- By odd symmetry, $x_4 = +1 = x_0$ and $x_5 = +u = x_1$.

Now take any $r \in (0, u)$ ($\kappa > 3 + \sqrt{5}$). Then all four cycle points $\pm 1, \pm u$ lie strictly inside the affine outer regions $(r, \infty)$ and $(-\infty, -r)$, where $g_r'(x) = \frac{1}{2}$ identically. For any $(x_0, x_1) \in (r, \infty)^2$ with $x_0 \neq x_1$, the secant step on $g_r(x) = \frac{1}{2} x + \frac{1}{2}$ gives
$$
x_2 = x_1 - \frac{x_1 - x_0}{\frac{1}{2}(x_1 - x_0)}\left(\frac{1}{2} x_1 + \frac{1}{2}\right) = -1 \qquad \text{identically (exact deadbeat snap!)}.
$$
The next iterate from $(x_1, -1)$ is
$$
x_3 = \psi(x_1) := -\frac{1 - x_1}{3 + x_1}.
$$
Analyze the half-return mapping of $\left(r, \frac{1 - 3r}{1 + r}\right)$ under $\psi$: for $x_1 \in (r, 1)$, $\psi$ is strictly increasing with $\psi(u) = -u$ and $\psi'(x_1) = \frac{4}{(3 + x_1)^2} > 0$, sending $\left(r, \frac{1 - 3r}{1 + r}\right)$ strictly into its negative reflection $\left(-\frac{1 - 3r}{1 + r}, -r\right) \subset (-1, -r)$ (so $H := -\psi$ preserves $\left(r, \frac{1 - 3r}{1 + r}\right)$). At $x_1 = u = \sqrt{5} - 2$, $3 + u = 1 + \sqrt{5} = 2\varphi$, so
$$
\psi'(u) = \frac{4}{(2\varphi)^2} = \varphi^{-2} = \frac{3 - \sqrt{5}}{2} \approx 0.381966 \in (0, 1).
$$
Thus the signed 2-step map $T^2(x_0, x_1) = (-1, \psi(x_1))$ maps the positive cycle pair $(1, u)$ to the negative pair $(-1, -u)$ with derivative $DT^2(1, u) = \operatorname{diag}(0, \varphi^{-2})$, while the **sign-normalized half-return map** $S_2(x_0, x_1) := -T^2(x_0, x_1) = (1, H(x_1))$ (where $H(v) := -\psi(v) = \frac{1 - v}{3 + v}$ satisfies $H(u) = u$ and $H'(u) = -\varphi^{-2}$) and the **full 4-step return map** $T^4 = S_2^2$ fix $(1, u)$ with exact Jacobians
$$
J_{S_2} = \begin{pmatrix} 0 & 0 \\ 0 & -\varphi^{-2} \end{pmatrix},
\qquad
J_4 = J_{S_2}^2 = \begin{pmatrix} 0 & 0 \\ 0 & \varphi^{-4} \end{pmatrix},
$$
having eigenvalues $\{0, -\varphi^{-2}\}$ and $\{0, \varphi^{-4}\}$ ($\varphi^{-4} = \frac{7 - 3\sqrt{5}}{2} \approx 0.1459 < 1$). Moreover, on the restricted open rectangle $(r, \infty) \times \left(r, \frac{1 - 3r}{1 + r}\right) \setminus \{(x, x)\}$ (note $r < u < \frac{1 - 3r}{1 + r}$ for every $r \in (0, u)$ because $r^2 + 4r - 1 < 0$, and $\psi(v) < -r \iff v < \frac{1 - 3r}{1 + r}$, whereas $\psi(v) \to 0$ as $v \to 1$), the magnitude map $H(v) = \frac{1 - v}{3 + v}$ reverses order and maps $\left(r, \frac{1 - 3r}{1 + r}\right)$ strictly into itself, so every initial pair in this restricted open rectangle snaps immediately to $x_{2m} = (-1)^m$ and converges to the golden 4-cycle (alternating about $u$ per half-cycle with multiplier $-\varphi^{-2}$ and monotone along 4-step full-cycle subsequences with multiplier $\varphi^{-4}$). Finally, for any positive clearance $\delta > 0$ such that $(1, u) \in \mathcal{U}_\delta := (r + \delta, \infty) \times \left(r + \delta, \frac{1 - 3r}{1 + r} - \delta\right) \setminus \{(x, x)\}$, every iterate starting in $\mathcal{U}_\delta$ remains bounded away from $\pm r$ by at least $\min(\delta, H(\frac{1-3r}{1+r}-\delta) - r) > 0$; mollifying the two knots $\pm r$ inside $(r - \varepsilon, r + \varepsilon)$ with $\varepsilon$ below that clearance preserves $f'' \in [\mu, L]$ everywhere and leaves the 4-cycle and every trajectory in $\mathcal{U}_\delta$ strictly unchanged. $\blacksquare$

---

## 5. Theorem 4: Open-Basin Exponential Divergence $\|x_k\| \to \infty$ on Globally $C^{1,1}$ (and $C^\infty$-Smoothable) Strongly Convex $f \in \mathcal{F}_{\mu, L}(\mathbb{R})$

Resolving the open question noted by Burdakov, Dai, & Huang (2019, Section 2) — and going beyond Tan, Ye, Zhang, & Zhao (`arXiv:2510.13228`), who construct exponentially diverging secant orbits via a ratio map on residuals such as $x^2$ outside the uniform positive-slope strongly convex class — we prove that pure BB1 and BB2 do not merely cycle on $\mathcal{F}_{\mu, L}$: they can diverge exponentially to infinity in exact arithmetic from a nonempty open basin of initializations on a globally $C^{1,1}$ (and $C^\infty$-smoothable) strongly convex function.

**Theorem 4 (Exact Rational Open-Basin Exponential Divergence on $\mathcal{F}_{\mu, L}(\mathbb{R})$).**

*(a) **(Exact Rational Self-Similar Exponentially Diverging Family).** For any rational $t > 1$ such that $r := \frac{4}{t^2 - 1} > 0$, $c := \frac{r(r + 1)t - (r^2 + 3r)}{2} \in \mathbb{Q}$, and $r^2 c > 1$, define the continuous piecewise-linear derivative $g : \mathbb{R} \to \mathbb{R}$ linearly interpolating the knots $0$, $c r^{2m}$, $r^{2m}$, $-c r^{2m+1}$, $-r^{2m+1}$ ($m \ge 0$) with $g(0) = 0$, $g(r^{2m}) = r^{2m}$, $g(c r^{2m}) = g_1 r^{2m}$ ($g_1 := \frac{c + r}{1 + r}$), and outward shell scaling $g(-r x) = -r g(x)$ on the outward domain $(-\infty, -r c] \cup [0, \infty)$. Then $f(x) = \int_0^x g(t)\,dt \in \mathcal{F}_{\mu, L}(\mathbb{R})$ is globally $C^{1,1}$, and pure BB1/BB2 initialized at $(x_0, x_1) = (1, c)$ generates the exact exponentially diverging orbit*
$$
x_{2m} = (-r)^m, \qquad x_{2m+1} = c(-r)^m \qquad (\forall m \ge 0).
\tag{5.1}
$$
*In particular, at $t = \frac{3}{2}$:*
$$
r = \frac{16}{5}, \quad c = \frac{4}{25}, \quad g_1 = \frac{4}{5}, \quad \mu = \frac{5}{21}, \quad L = \frac{4495}{399}, \quad \kappa = \frac{899}{19} \approx 47.3158,
$$
*and $|x_k| \ge \frac{4}{25}\left(\frac{16}{5}\right)^{\lfloor k/2 \rfloor} \to \infty$ in exact arithmetic.*

*(b) **(Open-Basin Attracting Exponential Divergence and $C^\infty$ Smoothability).** Fix $r = \frac{16}{5}$, $\mu = \frac{5}{21}$, $b = \frac{16}{21}$, inner knot $k_0 = \frac{3}{25}$, and outer flat endpoint $k_1 = \frac{26}{25}$ (note $k_0 < c = \frac{4}{25} < 1 < k_1 < r^2 k_0 = \frac{768}{625}$). Define $g_{\mathrm{div}} : \mathbb{R} \to \mathbb{R}$ by:*
- *on $[0, k_0]$: $g_{\mathrm{div}}(x) = s_{\mathrm{in}} x$ with $s_{\mathrm{in}} = \frac{415}{63}$;*
- *on each positive flat shell $[k_0 r^{2m}, k_1 r^{2m}]$ ($m \ge 0$): $g_{\mathrm{div}}(x) = \mu x + b r^{2m}$;*
- *on each positive jump shell $[k_1 r^{2m}, k_0 r^{2m+2}]$ ($m \ge 0$): linear interpolation with constant slope $s_{\mathrm{jump}} = \frac{46495}{1239}$;*
- *on $x < 0$: $g_{\mathrm{div}}(x) = -r\,g_{\mathrm{div}}(-x/r)$ for $x \le -r k_0$, and $g_{\mathrm{div}}(x) = s_{\mathrm{in}} x$ for $-r k_0 \le x \le 0$.*

*Then $f_{\mathrm{div}}(x) = \int_0^x g_{\mathrm{div}}(t)\,dt \in \mathcal{F}_{\mu, L}(\mathbb{R})$ with exact rational parameters $\mu = \frac{5}{21}$, $L = \frac{46495}{1239}$, $\kappa = \frac{9299}{59} \approx 157.61$ (or $\kappa = \frac{1693}{13} \approx 130.23$ if $k_1 = 1$, where the snapped iterates lie at closed-shell endpoints), and for **every** initial pair $(x_0, x_1)$ in the nonempty open rectangle*
$$
\mathcal{U}_{\mathrm{div}} := \left(\frac{3}{25}, \frac{26}{25}\right) \times \left(\frac{3}{25}, \frac{1}{5}\right) \setminus \{(x, x)\},
$$
*pure BB1/BB2 snaps deadbeat to $x_{2m} = \left(-\frac{16}{5}\right)^m$ for every $m \ge 1$, while the normalized ratio $u_m := x_{2m+1}/x_{2m}$ maps $\left[\frac{3}{25}, \frac{1}{5}\right]$ strictly into $\left[\frac{64}{421}, \frac{352}{2095}\right] \subset \left(\frac{3}{25}, \frac{1}{5}\right)$ and converges exponentially to $c = \frac{4}{25}$ with uniform contraction factor $\le \frac{35280}{175561} < \frac{1}{4}$ and signed asymptotic projective multiplier $\phi'\!\left(\frac{4}{25}\right) = -\frac{1}{5}$. Moreover, for any clearance $0 < \delta < \frac{1}{100}$ and cleared open sub-rectangle $\mathcal{U}_{\mathrm{div}, \delta} := \left(\frac{3}{25} + \delta, \frac{26}{25} - \delta\right) \times \left(\frac{3}{25} + \delta, \frac{1}{5} - \delta\right) \setminus \{(x, x)\}$, every iterate for $(x_0, x_1) \in \mathcal{U}_{\mathrm{div}, \delta}$ (including $x_0, x_1$) stays bounded away from all knots by a uniform relative margin $\ge \delta$, so $f_{\mathrm{div}}$ can be mollified to $C^\infty(\mathbb{R}) \cap \mathcal{F}_{\mu, L}(\mathbb{R})$ without altering a single iterate initialized in $\mathcal{U}_{\mathrm{div}, \delta}$.*

### Proof of Theorem 4

#### Proof of Part (a)

Imposing the secant recurrence (4.1) on $x_{2m} = (-r)^m$, $x_{2m+1} = c(-r)^m$ with $g_{2m} = (-r)^m$ and $g_{2m+1} = g_1(-r)^m$ yields two scalar equations:
1. $(1, 1)$ and $(c, g_1) \to (-r, -r)$:
   $$
   -r = \frac{g_1 - c}{g_1 - 1} \iff g_1 = \frac{c + r}{1 + r}.
   $$
2. $(c, g_1)$ and $(-r, -r) \to (-r c, -r g_1)$:
   $$
   -r c = \frac{c(-r) - (-r)g_1}{-r - g_1} = \frac{-r(g_1 - c)}{r + g_1} \iff c(r + g_1) = g_1 - c.
   $$
Substituting $g_1 = \frac{c + r}{1 + r}$ into $c(r + g_1) = g_1 - c$ gives
$$
c^2 + (r^2 + 3r)c - r = 0.
\tag{5.2}
$$
The discriminant of (5.2) factors identically as
$$
(r^2 + 3r)^2 + 4r = r(r^3 + 6r^2 + 9r + 4) = r(r + 1)^2(r + 4).
\tag{5.3}
$$
Setting $r = \frac{4}{t^2 - 1}$ makes $r + 4 = t^2 r$, so the discriminant equals $\big(r(r + 1)t\big)^2$, yielding the exact rational solution $c = \frac{r(r + 1)t - (r^2 + 3r)}{2} \in \mathbb{Q}$.

When $r^2 c > 1$, the positive orbit points are strictly ordered as $0 < c < 1 < r^2 c < r^2 < r^4 c < r^4 < \cdots$, and the negative orbit points are $-r$ times the positive ones; on the outward domain $(-\infty, -r c] \cup [0, \infty)$ (which contains every visited orbit point $x_k$ for $k \ge 0$), the construction satisfies the forward scaling identity $g(-r x) = -r g(x)$ identically, while on the inner segment $[-r c, c]$ the derivative is linear with slope $s_{\mathrm{in}} = g_1/c$. Because the knots are locally finite and every piecewise-linear segment globally on $\mathbb{R}$ has one of only three slopes
$$
s_{\mathrm{in}} = \frac{g_1}{c}, \qquad
s_{\mathrm{out}} = \frac{1 - g_1}{1 - c}, \qquad
s_{\mathrm{jump}} = \frac{r^2 g_1 - 1}{r^2 c - 1},
$$
the antiderivative $f(x) = \int_0^x g(t)\,dt$ belongs globally to $\mathcal{F}_{\mu, L}(\mathbb{R})$ with $\mu = \min(s_{\mathrm{in}}, s_{\mathrm{out}}, s_{\mathrm{jump}})$ and $L = \max(s_{\mathrm{in}}, s_{\mathrm{out}}, s_{\mathrm{jump}})$, and by scaling invariance of (4.1) under $g(-r x) = -r g(x)$ the two seed secant equations propagate to all $m \ge 0$ (independently cross-checked on 9 finite multi-shell orbit points via all 72 ordered THG interpolation pairs in `verify.py`). At $t = \frac{3}{2}$: $r = \frac{16}{5}$, $c = \frac{4}{25}$, $g_1 = \frac{4}{5}$, $r^2 c = \frac{1024}{625} > 1$, giving $s_{\mathrm{out}} = \frac{5}{21}$, $s_{\mathrm{in}} = 5$, and $s_{\mathrm{jump}} = \frac{4495}{399}$, hence $\mu = \frac{5}{21}$, $L = \frac{4495}{399}$, and $\kappa = \frac{899}{19}$. (Note: optimizing $r$ over $\mathbb{R}$ yields $\kappa \approx 46.152$ near $r \approx 3.493$, approached rationally by $t = \frac{22}{15}$, $r = \frac{900}{259}$, $\kappa = \frac{21818003}{472703} \approx 46.1558$.)

#### Proof of Part (b)

At $k_0 = \frac{3}{25}$ and $k_1 = \frac{26}{25}$, we have $r^2 k_0 = \frac{768}{625} > \frac{26}{25} = k_1$, so every shell $[k_0 r^{2m}, k_1 r^{2m}]$ is disjoint from $[k_0 r^{2m+2}, k_1 r^{2m+2}]$. Direct rational arithmetic gives:
- $g_{\mathrm{div}}(k_0) = \frac{5}{21}\cdot\frac{3}{25} + \frac{16}{21} = \frac{83}{105}$, $s_{\mathrm{in}} = \frac{83/105}{3/25} = \frac{415}{63}$;
- $g_{\mathrm{div}}(k_1) = \frac{5}{21}\cdot\frac{26}{25} + \frac{16}{21} = \frac{106}{105}$;
- $s_{\mathrm{jump}} = \frac{r^2 (83/105) - 106/105}{768/625 - 26/25} = \frac{46495}{1239}$.

All segment slopes globally on $\mathbb{R}$ belong to $\left\{\frac{5}{21}, \frac{415}{63}, \frac{46495}{1239}\right\} \subset [\mu, L]$, so $f_{\mathrm{div}} \in \mathcal{F}_{5/21, 46495/1239}(\mathbb{R})$.

Now take any $(x_0, x_1) \in \mathcal{U}_{\mathrm{div}}$ ($x_0 \neq x_1$). Since $x_0, x_1 \in \left(\frac{3}{25}, \frac{26}{25}\right)$ both lie in the flat shell where $g_{\mathrm{div}}(x) = \mu x + b$, the first secant step snaps deadbeat to
$$
x_2 = -\frac{b}{\mu} = -\frac{16/21}{5/21} = -\frac{16}{5} = -r \qquad \text{(strictly inside the negative flat shell } [-k_1 r, -k_0 r] \text{)}.
$$
The next iterate $x_3$ from $(x_1, -r)$ satisfies $x_3 = -r\,\phi(x_1)$, where
$$
\phi(u) := \frac{\mu u + b - u}{r + \mu u + b} = \frac{\frac{16}{21}(1 - u)}{\frac{16}{5} + \frac{16}{21} + \frac{5}{21} u} = \frac{80(1 - u)}{416 + 25u}.
$$
The rational map $\phi$ is strictly decreasing on $[0, 1]$, with exact values
$$
\phi\!\left(\frac{4}{25}\right) = \frac{4}{25}, \qquad
\phi\!\left(\frac{3}{25}\right) = \frac{352}{2095} < \frac{1}{5}, \qquad
\phi\!\left(\frac{1}{5}\right) = \frac{64}{421} > \frac{3}{25},
$$
and derivative
$$
\phi'(u) = -\frac{35280}{(416 + 25u)^2}.
$$
At the fixed point $u = c = \frac{4}{25}$, $416 + 25c = 420$, so $\phi'\!\left(\frac{4}{25}\right) = -\frac{35280}{176400} = -\frac{1}{5}$, and uniformly on $\left[\frac{3}{25}, \frac{1}{5}\right]$ we have $|\phi'(u)| \le \frac{35280}{419^2} = \frac{35280}{175561} < \frac{1}{4}$.

Thus $\phi$ is a strict contraction mapping $\left[\frac{3}{25}, \frac{1}{5}\right]$ strictly into $\left[\frac{64}{421}, \frac{352}{2095}\right] \subset \left(\frac{3}{25}, \frac{1}{5}\right)$. By induction and exact outward shell scaling $g_{\mathrm{div}}(-r x) = -r g_{\mathrm{div}}(x)$ on $(-\infty, -r k_0] \cup [k_0, \infty)$ (which contains every shell $[k_0 r^{2m}, k_1 r^{2m}]$ and $[-k_1 r^{2m+1}, -k_0 r^{2m+1}]$ visited for $m \ge 0$), for every $m \ge 1$ we obtain $x_{2m} = (-r)^m$ and $x_{2m+1} = (-r)^m u_m$ with $u_m = \phi(u_{m-1}) \in \left[\frac{64}{421}, \frac{352}{2095}\right] \to \frac{4}{25}$ with uniform contraction factor $< \frac{1}{4}$ and signed asymptotic error multiplier $-\frac{1}{5}$. After the first deadbeat snap ($m \ge 1$), every iterate stays strictly away from all knots $k_0 r^m$ and $k_1 r^m$ by a uniform relative margin $\ge \min\!\left(\frac{64}{421} - \frac{3}{25}, \, \frac{26}{25} - 1\right) = \frac{337}{10525} > \frac{3}{100}$; restricting initial pairs to any cleared open sub-rectangle $\mathcal{U}_{\mathrm{div}, \delta} = \left(\frac{3}{25}+\delta, \frac{26}{25}-\delta\right) \times \left(\frac{3}{25}+\delta, \frac{1}{5}-\delta\right) \setminus \{(x, x)\}$ ($0 < \delta < \frac{1}{100}$) guarantees uniform relative clearance $\ge \delta$ from every knot starting from $k = 0$, so mollifying $g_{\mathrm{div}}$ in a $\frac{\delta}{2} r^m$-neighborhood of each knot yields a $C^\infty(\mathbb{R}) \cap \mathcal{F}_{\mu, L}(\mathbb{R})$ function with every trajectory in $\mathcal{U}_{\mathrm{div}, \delta}$ preserved identically. (At $k_1 = 1$, $x_{2m} = (-r)^m$ are shell endpoints, where the closed-shell induction still applies verbatim.) $\blacksquare$

---

## 6. Theorem 5: Exact Two-Sided Separation Between BB1 and BB2 on $\mathcal{F}_{\mu, L}(\mathbb{R}^2)$

While modified BB rules can achieve 2D quadratic termination (Huang, Dai, & Liu, `arXiv:2010.12130`), and finite-point interpolation / PEP frameworks have yielded constructive counterexamples and exact constant-step gradient rates (Taylor, Hendrickx, & Glineur 2017; Goujaud, Dieuleveut, & Taylor `arXiv:2303.10503`; Rotaru, Glineur, & Patrinos `arXiv:2406.17506`), we establish exact conditional 1-step worst-case amplification formulas separating pure BB1 from pure BB2 in both directions together with identical-start non-quadratic trajectory and open-set separations in $\mathbb{R}^2$.

**Theorem 5 (Two-Sided Algebraic and Dynamic Separation of BB1 vs. BB2 in $\mathbb{R}^2$).**

*(a) **(Exact 1-Step Worst-Case Gradient Amplification and Unbounded $\Theta(\kappa)$ Separation).** For every $d \ge 2$, every $\kappa = L/\mu > 1$, and every $(\alpha_k, \alpha_{k+1}) \in [1/L, 1/\mu]^2$, the exact worst-case 1-step gradient ratios over $\mathcal{F}_{\mu, L}(\mathbb{R}^d)$ are*
$$
\sup_{\substack{f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d) \\ \mathrm{BB1}:\,\alpha_k \to \alpha_{k+1}}} \frac{\|g_{k+1}\|^2}{\|g_k\|^2} = R_1(\alpha_k, \alpha_{k+1}),
\qquad
\sup_{\substack{f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d) \\ \mathrm{BB2}:\,\alpha_k \to \alpha_{k+1}}} \frac{\|g_{k+1}\|^2}{\|g_k\|^2} = R_2(\alpha_k, \alpha_{k+1}),
$$
*where (in normalized units $\mu = 1$, $L = \kappa$) $R_1$ is given by (2.4) and $R_2$ is given by $(1 - \alpha_k/\alpha_{k+1})^2$ for $\alpha_k \ge 2\alpha_{k+1}$ and by (2.9) for $\alpha_k \le 2\alpha_{k+1}$, and both suprema are attained with exact equality by 2D strongly convex quadratics $f(x) = \frac{1}{2} x^T H x \in \mathcal{F}_{1, \kappa}(\mathbb{R}^2)$.*

*Moreover, the dominance between BB1 and BB2 is **two-sided**:*
1. *On the entire large-step regime $\alpha_k \ge 2\alpha_{k+1}$, **BB2 weakly dominates BB1** ($R_1 - R_2 \ge 0$), with strict dominance on every interior $\alpha_{k+1} \in (1/L, 1/\mu)$:*
   $$
   R_1(\alpha_k, \alpha_{k+1}) - R_2(\alpha_k, \alpha_{k+1})
   = \alpha_k^2 \left(\frac{1}{\alpha_{k+1}} - \mu\right)\left(L - \frac{1}{\alpha_{k+1}}\right) \ge 0,
   $$
   *and **unbounded $\Theta(\kappa)$ separation** at $(\alpha_k, \alpha_{k+1}) = \left(\frac{1}{\mu}, \frac{1}{2\mu}\right)$ ($\kappa \ge 2$): $R_1 = \kappa - 1 \to \infty$ while $R_2 = 1$!*
2. *Conversely, in the small-step interior regime (for example, at $\kappa = 4$, $\alpha_k = \frac{1}{4} + \frac{1}{50} = \frac{27}{100}$ and $\alpha_{k+1} = \frac{1}{3}$), **BB1 strictly dominates BB2**: $R_1 < R_2$.*

*(b) **(Exact Rational 2D Dynamic Trajectory Separation: BB2 Convergence/Termination vs. BB1 Limit Cycle / Exponential Blowup).***
1. *On the exact rational $C^{1,1}$ function $f(x, y) = f_{1/5}(x) + \frac{3}{2} y^2 \in \mathcal{F}_{1/2, 3}(\mathbb{R}^2)$ ($\kappa = 6$), from the identical rational initialization $x_0 = \left(1, \frac{3}{20}\right)$, $x_1 = \left(\frac{6}{25}, 0\right)$:*
   - *Pure **BB2** terminates at the exact unique minimizer $x_5 = (0, 0)$ in **4 steps**;*
   - *Pure **BB1** snaps deadbeat to $x_8 = (1, 0)$ and converges forever to the attracting golden period-4 limit cycle.*
2. *On $f_{\mathrm{open}}(x, y) = f_{1/5}(x) + \frac{1}{2} y^2 \in \mathcal{F}_{1/2, 3}(\mathbb{R}^2)$ (with $c_y = 1$), there is an explicit nonempty open set $\mathcal{V} \subset \mathbb{R}^4$ containing the rational pair $\bigl(x_0, x_1\bigr) = \bigl(\bigl(\frac{7}{10}, \frac{1}{5}\bigr), \bigl(\frac{6}{25}, 0\bigr)\bigr)$ (hence containing full-support pairs with $y_0, y_1 \neq 0$) on which **BB1 converges to the locally attracting 4D golden period-4 cycle** (exact 2-step transverse multiplier $2 - \sqrt{5} \in (-1, 0)$, 4-step multiplier $9 - 4\sqrt{5} \in (0, 1)$, longitudinal 4-step multipliers $\{0, \varphi^{-4}\}$) while **BB2 enters the positively invariant local quadratic region $|x| < \frac{1}{5}$ and converges globally to $(0, 0)$**.*
3. *On the exact rational $C^{1,1}$ function $f(x, y) = f_{\mathrm{div}, 1}(x) + 5 y^2 \in \mathcal{F}_{5/21, 8465/273}(\mathbb{R}^2)$ (where $f_{\mathrm{div}, 1}$ has $k_0 = \frac{3}{25}$, $k_1 = 1$), from the identical rational initialization $x_0 = \left(1, \frac{1}{15}\right)$, $x_1 = \left(\frac{4}{25}, 0\right)$:*
   - *Pure **BB2** terminates at the exact unique minimizer $x_4 = (0, 0)$ in **3 steps**;*
   - *Pure **BB1** snaps deadbeat at $x_4 = \left(\frac{256}{25}, 0\right)$ into the invariant open basin of Theorem 4(b) and **diverges exponentially to $\infty$** at exact rate $\left(\frac{16}{5}\right)^{\lfloor k/2 \rfloor}$.*

### Proof of Theorem 5

#### Proof of Part (a) (2D Quadratic Attainability and Two-Sided Difference)

Upper bounds $\|g_{k+1}\|^2 \le R_i(\alpha_k, \alpha_{k+1})\|g_k\|^2$ ($i \in \{1, 2\}$) were already proved in Theorem 1. For attainability in $\mathbb{R}^2$, normalize $\mu = 1, L = \kappa$, set $g_k = (1, 0)^T$ and $s_k = (-a, 0)^T$, and choose $y_k = (-t, u)^T$ with:
- For **BB1:** $t = a/b$ and $u = a\sqrt{(1/b - 1)(\kappa - 1/b)}$;
- For **BB2:** if $a \ge 2b$, set $t = a/b$ and $u = 0$; if $a \le 2b$, set $t = \frac{\kappa a}{\kappa + 1 - 1/b}$ and $u = \sqrt{t(a/b - t)}$.

In every case, $v := (-y_k)/a = (t/a, -u/a)^T = (v_1, v_2)^T$ satisfies $v_1 \in [1, \kappa]$ and $v_2^2 \le (v_1 - 1)(\kappa - v_1)$ (equality for BB1 and for BB2 when $a \le 2b$; $v_2 = 0$ for BB2 when $a \ge 2b$). Define the symmetric $2 \times 2$ matrix
$$
H := \begin{pmatrix} v_1 & v_2 \\ v_2 & w \end{pmatrix},
\qquad
w := \begin{cases}
\kappa + 1 - v_1, & v_2 \neq 0, \\
1/a, & v_2 = 0.
\end{cases}
$$
Verify the exact eigenvalues of $H$ and realizability of the incoming step $\alpha_k = a$ from an actual prior iterate $x_{k-1} \neq x_k$:
- When $v_2 \neq 0$: we have $v_2^2 = (v_1 - 1)(\kappa - v_1) > 0$, $\operatorname{tr}(H) = \kappa + 1$, and $\det(H) = v_1(\kappa + 1 - v_1) - (v_1 - 1)(\kappa - v_1) = \kappa$, so $H$ has both spectral endpoints $\{1, \kappa\}$! By continuity of the Rayleigh quotient $e^T H e$ (for BB1) and $\|He\|^2 / (e^T H e)$ (for BB2) over unit vectors $e \in \mathbb{S}^1$ (ranging over all of $[1, \kappa]$), there exists a unit vector $e_0$ such that $x_{k-1} := x_k - e_0$ genuinely produces $\alpha_k = a$.
- When $v_2 = 0$: $H = \operatorname{diag}(v_1, 1/a)$ satisfies $I \preceq H \preceq \kappa I$ (since $v_1, 1/a \in [1, \kappa]$), and choosing $x_{k-1} := x_k - (0, 1)^T$ along the second eigendirection genuinely realizes $\alpha_k^{\mathrm{BB1}} = \alpha_k^{\mathrm{BB2}} = 1/(1/a) = a$!

Setting $x_k := H^{-1} g_k$ and $f(x) := \frac{1}{2} x^T H x \in \mathcal{F}_{1, \kappa}(\mathbb{R}^2)$ satisfies $g(x_k) = g_k$, $g(x_k - a g_k) - g_k = -a H g_k = -a v = y_k$, the exact BB1/BB2 step-size relation $\alpha_{k+1} = b$, and $\|g_{k+1}\|^2 = (1 - t)^2 + u^2 = R_i(a, b)$ identically!

The large-step difference $R_1 - R_2$ for $a \ge 2b$ is immediate from subtracting $(1 - a/b)^2$ from (2.4):
$$
R_1(a, b) - R_2(a, b) = a^2\left(\frac{\kappa + 1}{b} - \kappa - \frac{1}{b^2}\right) = a^2\left(\frac{1}{b} - 1\right)\left(\kappa - \frac{1}{b}\right) \ge 0.
$$
At $(a, b) = (1, 1/2)$ ($\kappa \ge 2$), $R_1 = 1 - 4 + (2(\kappa + 1) - \kappa) = \kappa - 1$ while $R_2 = (1 - 2)^2 = 1$. At $\kappa = 4$, $(a, b) = \left(\frac{27}{100}, \frac{1}{3}\right)$ (where $a < 2b$), direct rational arithmetic gives $R_1 = \frac{1819}{10000} < \frac{1787}{5000} = R_2$ (exact fractions verified in `verify.py`).

#### Proof of Part (b)

Because $y_1 = 0$ implies $g_y(x_1) = 0$, every iterate $k \ge 2$ satisfies $y_k = 0$ identically for both BB1 and BB2. On Step 1, $s_0 = (x_{1,x} - 1, -y_0)$ and $y_{\mathrm{vec}, 0} = (\mu(x_{1,x} - 1), -c_y y_0)$ are non-collinear whenever $c_y \neq \mu$, separating $\alpha_1^{\mathrm{BB2}} < \alpha_1^{\mathrm{BB1}}$. Exact rational arithmetic in `verify.py` verifies every iterate of both BB1 and BB2 on both witnesses, confirming exact termination $x_k = (0, 0)$ for BB2 and exact deadbeat entry into the invariant attracting 4-cycle basin (Theorem 3(c)) and invariant open blowup basin (Theorem 4(b)) for BB1. For $c_y = 1$ on $f_{\mathrm{open}}(x, y) = f_{1/5}(x) + \frac{1}{2} y^2$, the 2-step transverse multiplier at the golden 4-cycle $(\alpha_0 = 2, \alpha_1 = 3 - \sqrt{5})$ is $(1 - 2)(1 - (3 - \sqrt{5})) = 2 - \sqrt{5} \in (-1, 0)$ (so the 4-step transverse multiplier is $(2 - \sqrt{5})^2 = 9 - 4\sqrt{5} \in (0, 1)$), and hence all eigenvalues of the 4-step return-map Jacobian in $\mathbb{R}^4$ lie strictly inside the unit disk (spectral radius $\varphi^{-4} = \frac{7 - 3\sqrt{5}}{2} < 1$). To establish a common open neighborhood $\mathcal{V} \subset \mathbb{R}^4$ separating BB1 from BB2, initialize both algorithms at the exact rational pair $\bigl(x_0, x_1\bigr) = \bigl(\bigl(\frac{7}{10}, \frac{1}{5}\bigr), \bigl(\frac{6}{25}, 0\bigr)\bigr)$ (verified step-by-step in `verify.py`):
- **BB1:** reaches $(x_4, x_5) = \bigl((\frac{6171074}{6902773}, 0), (\frac{85838123449}{392246313647}, 0)\bigr) \approx ((0.8940, 0), (0.2188, 0))$, strictly inside the open attracting basin $(\frac{1}{5}, \infty) \times (\frac{1}{5}, \frac{1}{3})$ of the 4D locally attracting golden 4-cycle (and snaps deadbeat to $x_6 = (-1, 0)$, $x_8 = (1, 0)$). By continuity of the 5-step BB1 map away from $s^T y = 0$ and the knots $\pm \frac{1}{5}$, all initializations in a neighborhood $\mathcal{V}_1 \subset \mathbb{R}^4$ converge to the golden 4-cycle.
- **BB2:** reaches $(x_7, x_8)$ with $x_{7, x} \in (-\frac{33}{1000}, -\frac{32}{1000})$, $x_{8, x} \in (\frac{15}{1000}, \frac{16}{1000})$, and $x_{7, y} = x_{8, y} = 0$. By continuity of the 8-step BB2 map, there is an open neighborhood $\mathcal{V}_2 \subset \mathbb{R}^4$ whose iterates $(x_7, x_8)$ lie strictly inside $\bigl(-\frac{1}{20}, \frac{1}{20}\bigr)^2 \times \bigl(-\frac{1}{20}, \frac{1}{20}\bigr)^2$, well inside the local quadratic region $|x| < \frac{1}{5}$ where $f_{\mathrm{open}}(x, y) = \frac{3}{2} x^2 + \frac{1}{2} y^2$ (curvatures $3$ and $1$). We verify positive invariance of $|x| < \frac{1}{5}$ under BB2 from any $(z_0, z_1) \in \bigl(-\frac{1}{20}, \frac{1}{20}\bigr)^4$: on this quadratic, every BB2 step satisfies $\alpha_k \in \left[\frac{1}{3}, 1\right]$, so $|y_{k+1}| = (1 - \alpha_k)|y_k| \le \frac{2}{3}|y_k|$ is nonincreasing ($|y_k| < \frac{1}{20}$ for all $k$), while $|x_{k+1}| = |1 - 3\alpha_k|\,|x_k| \le 2|x_k|$ (so the first local step gives $|x_2| < \frac{1}{10} < \frac{1}{5}$). For every subsequent step $k \ge 2$, if $\alpha_k \le \frac{2}{3}$ then $|1 - 3\alpha_k| \le 1$ so $|x_{k+1}| \le |x_k|$; if $\alpha_k = \frac{3(\Delta x)^2 + (\Delta y)^2}{9(\Delta x)^2 + (\Delta y)^2} > \frac{2}{3}$, then $(\Delta y)^2 > 9(\Delta x)^2$, and substituting $\Delta x = -3\alpha_{k-1} x_{k-1}$, $\Delta y = -\alpha_{k-1} y_{k-1}$ gives $|x_{k-1}| < \frac{1}{9}|y_{k-1}|$, whence $|x_{k+1}| \le 2|x_k| \le 4|x_{k-1}| < \frac{4}{9}|y_{k-1}| < \frac{4}{9}\cdot\frac{1}{20} = \frac{1}{45} < \frac{1}{5}$. Thus every BB2 iterate remains inside the pure quadratic region $|x| < \frac{1}{5}$ forever and converges globally to $(0, 0)$ by quadratic BB2 convergence (Raydan 1993; Dai & Liao 2002; Yang & Yuan 2026). Setting $\mathcal{V} := \mathcal{V}_1 \cap \mathcal{V}_2$ completes the proof. $\blacksquare$

---

## 7. Theorem 6: Fixed-Cap BB 1-Step Lyapunov Frontiers Past $2/L$ and Fixed-Damping BB1-vs-BB2 1-Step Certificate Separation

**Theorem 6 (Fixed-Cap BB Past $2/L$ and Fixed-Damping BB1 $O(\kappa)$ vs. BB2 $\Omega(\kappa^2)$ 1-Step Certificate Separation).**

*(a) **(Fixed-Cap / Safeguarded BB: $\eta_k = \min(\alpha_k^{\mathrm{BB}}, \bar{\alpha})$).** Let $c := L\bar{\alpha} \in (1, \kappa]$, $M := \frac{\kappa(c - 1)}{\kappa - 1}$, $\rho_{\mathrm{cap}}(c, \kappa) := (c - 1)\left(1 - \frac{1}{\kappa}\right)$, and define the affine step-weighted Lyapunov function*
$$
V_k := w(\eta_k)\|g_k\|^2,
\qquad
w(\eta) := 1 + \frac{M - 1}{c - 1}\,(L\eta - 1) = A\eta + B,
\tag{7.1}
$$
*where (in normalized units $\mu = 1, L = \kappa$) $A = \frac{\kappa(\kappa c - 2\kappa + 1)}{(\kappa - 1)(c - 1)}$ and $B = \frac{\kappa - c}{(\kappa - 1)(c - 1)} \ge 0$.*
1. *For **capped BB1** on every $c \in [c^*(\kappa), \kappa]$ where*
   $$
   c^*(\kappa) := \frac{\kappa(\kappa + 1) - (\kappa - 1)\sqrt{\kappa(\kappa + 4)}}{2},
   \tag{7.2}
   $$
   *and for **capped BB2** on every $c \in \left[\frac{2\kappa}{\kappa + 1}, \kappa\right]$ (note $c^*(\kappa)$ is BB1-specific: at $\kappa = \frac{16}{5}, c = c^*(\kappa) = \frac{36}{25}, e = \frac{9}{20}, b = \frac{1}{3}$, the proposed BB2 inequality fails by $\frac{9}{625}$), every $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ satisfies*
   $$
   w(\eta_{k+1})\|g_{k+1}\|^2 \le (c - 1)\left(1 - \frac{1}{\kappa}\right) w(\eta_k)\|g_k\|^2 \qquad (\forall k \ge 1).
   \tag{7.3}
   $$
2. *Consequently, both capped BB1 and capped BB2 converge globally $R$-linearly strictly past the classical fixed-step barrier $\bar{\alpha} = \frac{2}{L}$, all the way up to the sufficient convergence boundary (and exact sharp threshold for this 1-step weighted gradient Lyapunov certificate)*
   $$
   L\bar{\alpha} < 2 + \frac{1}{\kappa - 1} \iff \bar{\alpha} < \frac{2L - \mu}{L(L - \mu)},
   $$
   *and at $c = \kappa$ ($\bar{\alpha} = 1/\mu$, no cap) (7.1)–(7.3) reduce identically to Theorem 1(a).*
3. *The rate (7.3) is exact for 1-step weighted gradient Lyapunov certificates on the stated ranges (attained on the two reachable piecewise-quadratic endpoint transitions between $\eta = 1/L$ and $\eta = \bar{\alpha}$), and for capped BB1 the optimal cap $c^*(\kappa)$ in (7.2) equates $(1 - c/\kappa)^2 = (c - 1)(1 - 1/\kappa)$, yielding the optimal 1-step certificate rate*
   $$
   \rho^*(\kappa) = \left(1 - \frac{c^*(\kappa)}{\kappa}\right)^2 = 1 - \frac{4}{\kappa} + O\!\left(\kappa^{-3/2}\right),
   $$
   *which asymptotically matches optimal fixed-step gradient descent $\left(\frac{\kappa - 1}{\kappa + 1}\right)^2 = 1 - \frac{4}{\kappa} + O(\kappa^{-2})$.*

*(b) **(Fixed-Damping BB: $\eta_k = \theta \alpha_k^{\mathrm{BB}}$ — Exact $O(\kappa)$ vs. $\Omega(\kappa^2)$ 1-Step Weighted Certificate Separation Between BB1 and BB2).***
1. *(**Damped BB1 Achieves $O(\kappa)$ Complexity**). Set $\theta := \frac{1}{\kappa + 1}$ and $p := \frac{1}{\kappa + 2} \in (0, 1)$, and define $V_k := (\mu\alpha_k)^{-p}\|g_k\|^2$. Then for every Hilbert space $\mathcal{H}$, every $\kappa > 1$, and every $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$, damped BB1 satisfies*
   $$
   V_{k+1} \le \left(1 - \frac{1}{\kappa + 2}\right) V_k \qquad (\forall k \ge 1),
   \tag{7.4}
   $$
   *with $1 \le (\mu\alpha_k)^{-p} \le \kappa^{1/(\kappa + 2)} < 2$, yielding $O(\kappa \log(1/\varepsilon))$ iteration complexity (a full quadratic speedup over the uncoupled $\left(\frac{\kappa^2 - 1}{\kappa^2 + 1}\right)^2 = 1 - O(\kappa^{-2})$ bound).*
2. *(**Damped BB2 Universal $\Omega(\kappa^2)$ 1-Step Weighted Certificate Obstruction**). For every $\kappa \ge 3$, every damping factor $\theta > 0$, and every positive weight function $w : [1/L, 1/\mu] \to (0, \infty)$, the 1-step worst-case contraction factor of $w(\alpha_k)\|g_k\|^2$ for damped BB2 over 2D strongly convex quadratics $\mathcal{F}_{\mu, L}(\mathbb{R}^2)$ satisfies*
   $$
   \sup_{f \in \mathcal{F}_{\mu, L}(\mathbb{R}^2), \, \alpha_k \in [1/L, 1/\mu]} \frac{w(\alpha_{k+1})\|g_{k+1}\|^2}{w(\alpha_k)\|g_k\|^2}
   \ge 1 - \frac{16}{(\kappa + 1)^2},
   \tag{7.5}
   $$
   *establishing an $\Omega(\kappa^2 \log(1/\varepsilon))$ obstruction to any uniform 1-step weighted gradient contraction certificate of the form $w(\alpha_k)\|g_k\|^2$ for damped BB2.*

### Proof of Theorem 6

#### Proof of Part (a) (Capped BB1 and BB2)

Normalize $\mu = 1, L = \kappa$, and note that the exact 1-step identities (2.3') and (2.7')–(2.8) hold with the actual step $e := \eta_k \in [1/\kappa, c/\kappa]$ replacing $a$ and $b := \alpha_{k+1}^{\mathrm{BB}} \in [1/\kappa, 1]$ unchanged, giving $\|g_{k+1}\|^2 \le R_i(e, b)\|g_k\|^2$ ($i \in \{1, 2\}$). Note $w(1/\kappa) = 1$, $w(c/\kappa) = M > 0$, so $w(\eta) > 0$ on $[1/\kappa, c/\kappa]$.

We must prove $\Delta_i(e, b) := \rho (A e + B) - w(\eta_b) R_i(e, b) \ge 0$ for all $(e, b) \in [1/\kappa, c/\kappa] \times [1/\kappa, 1]$, where $\eta_b = \min(b, c/\kappa)$ and $\rho = (c - 1)(1 - 1/\kappa)$.

1. **Capped BB1 ($c \in [c^*(\kappa), \kappa]$):**
   For every fixed $b \in [1/\kappa, 1]$, the coefficient of $e^2$ in $\Delta_1(e, b)$ is $-w(\eta_b)\!\left(\frac{\kappa + 1}{b} - \kappa\right) < 0$ (since $\frac{\kappa + 1}{b} - \kappa \ge 1$). Thus $\Delta_1(\cdot, b)$ is strictly concave in $e$ and attains its minimum on $[1/\kappa, c/\kappa]$ at $e = 1/\kappa$ or $e = c/\kappa$:
   - **At $e = 1/\kappa$:** $R_1(1/\kappa, b) = (1 - 1/\kappa)(1 - 1/(\kappa b))$, so $\Delta_1(1/\kappa, b) = (1 - 1/\kappa)\big[(c - 1) - w(\eta_b)(1 - 1/(\kappa b))\big]$.
     - For $b \in [c/\kappa, 1]$: $w(\eta_b) = M$, so $R_1$ is increasing in $b$, maximized at $b = 1$ where $\Delta_1(1/\kappa, 1) = \rho - M(1 - 1/\kappa)^2 = 0$.
     - For $b \in [1/\kappa, c/\kappa]$: if $c \le 2 - 1/\kappa$, then $M \le 1$, so the affine function $w(b)$ is non-increasing on $[1/\kappa, c/\kappa]$ and hence $w(b) \le w(1/\kappa) = 1$, giving
       $$
       w(b)\left(1 - \frac{1}{\kappa b}\right) \le 1 \cdot \left(1 - \frac{1}{c}\right) = \frac{c - 1}{c} < c - 1 \implies \Delta_1\!\left(\frac{1}{\kappa}, b\right) > 0.
       $$
       If $c \ge 2 - 1/\kappa$, then $K_1 := \kappa(\kappa c - 2\kappa + 1) \ge 0$, so $P_1(b) := \kappa b(\kappa - 1)(c - 1)\big[(c - 1) - w(b)(1 - 1/(\kappa b))\big]$ is concave in $b$ (leading term $-\kappa K_1 b^2 \le 0$) and nonnegative at both endpoints: $P_1(1/\kappa) = (\kappa - 1)(c - 1)^2 > 0$ and $P_1(c/\kappa) = (c - 1)^2(\kappa - c) \ge 0$.
   - **At $e = c/\kappa$:** $R_1(c/\kappa, b) = 1 - \frac{c^2}{\kappa} + \frac{c}{\kappa b}\!\left(\frac{(\kappa + 1)c}{\kappa} - 2\right)$.
     - For $b \in [c/\kappa, 1]$: $w(\eta_b) = M$, affine in $1/b$; at $b = c/\kappa$, $\Delta_1(c/\kappa, c/\kappa) = M(c - 1)^2/\kappa > 0$; at $b = 1$, $\Delta_1(c/\kappa, 1) = M\big[\rho - (1 - c/\kappa)^2\big] \ge 0 \iff c \ge c^*(\kappa)$ (since $(c - 1)(1 - 1/\kappa) - (1 - c/\kappa)^2 = \frac{1}{\kappa^2}\big[-c^2 + \kappa(\kappa + 1)c - (2\kappa^2 - \kappa)\big]$, whose discriminant is $\kappa(\kappa - 1)^2(\kappa + 4)$, giving the exact root (7.2)).
     - For $b \in [1/\kappa, c/\kappa]$: set $P = 1 - c^2/\kappa$ and $Q = \frac{c}{\kappa}\!\left(\frac{(\kappa + 1)c}{\kappa} - 2\right)$. Because $\Delta_1(c/\kappa, 1/\kappa) = \rho M - (c - 1)^2 = 0$, the quadratic $P_2(b) := b\,\Delta_1(c/\kappa, b)$ factors identically as
       $$
       P_2(b) = \left(b - \frac{1}{\kappa}\right) L(b), \qquad L(b) := -A P b + \kappa B Q.
       $$
       Since $L(b)$ is affine in $b$, it suffices to check its two endpoints:
       $$
       L\!\left(\frac{1}{\kappa}\right) = \frac{-c^2 + (\kappa^2 + \kappa)c - (2\kappa^2 - \kappa)}{\kappa(\kappa - 1)} \ge 0 \iff c \ge c^*(\kappa),
       \qquad
       L\!\left(\frac{c}{\kappa}\right) = M(c - 1) > 0.
       $$
       Hence $P_2(b) \ge 0$ throughout $[1/\kappa, c/\kappa]$ for every $c \in [c^*(\kappa), \kappa]$.

2. **Capped BB2 ($c \in \left[\frac{2\kappa}{\kappa + 1}, \kappa\right]$):**
   - For $e \ge 2b$: $R_2(e, b) = (1 - e/b)^2 \le R_1(e, b)$, so $\Delta_2(e, b) \ge \Delta_1(e, b) \ge 0$ immediately from Capped BB1 (note $\frac{2\kappa}{\kappa + 1} > c^*(\kappa)$ for every $\kappa > 1$, since evaluating $-c^2 + \kappa(\kappa+1)c - (2\kappa^2 - \kappa)$ at $c = \frac{2\kappa}{\kappa + 1}$ gives $\frac{\kappa(\kappa - 1)^2}{(\kappa + 1)^2} > 0$).
   - For $e \le 2b$ ($u := 1/b \in [1, \kappa]$): $\Delta_2(e, b)$ is strictly concave in $e$ (coefficient of $e^2$ is $-w(\eta_b)\frac{\kappa}{b(\kappa + 1 - 1/b)} < 0$), so its minimum over $e \in [1/\kappa, \min(c/\kappa, 2b)]$ is at $e = 1/\kappa$, $e = 2b$ (where $R_2 = 1 \le R_1$, already covered by Capped BB1), or $e = c/\kappa$ (when $b \ge c/(2\kappa)$):
     - **At $e = c/\kappa$:** Direct algebraic subtraction on the small-step branch yields the exact factorization
       $$
       R_1\!\left(e, \frac{1}{u}\right) - R_2\!\left(e, \frac{1}{u}\right)
       = \frac{e(u - 1)(\kappa - u)\bigl((\kappa + 1)e - 2\bigr)}{\kappa + 1 - u}.
       $$
       Since $e = c/\kappa$ and $c \ge \frac{2\kappa}{\kappa + 1}$, we have $(\kappa + 1)e - 2 = \frac{(\kappa + 1)c}{\kappa} - 2 \ge 0$, so $R_2(c/\kappa, 1/u) \le R_1(c/\kappa, 1/u)$ identically for all $u \in [1, \kappa]$ and $\Delta_2(c/\kappa, 1/u) \ge \Delta_1(c/\kappa, 1/u) \ge 0$ follows immediately from Capped BB1!
     - **At $e = 1/\kappa$:** We have $R_2(1/\kappa, 1/u) = \frac{(\kappa - 1)(\kappa - u)}{\kappa(\kappa + 1 - u)}$, so $\Delta_2(1/\kappa, 1/u) \ge 0 \iff w(\eta_b)(\kappa - u) \le (c - 1)(\kappa + 1 - u)$. Observe the exact identity
       $$
       M(\kappa - u) - (c - 1)(\kappa + 1 - u) = \frac{c - 1}{\kappa - 1}(1 - u) \le 0 \qquad (\forall u \in [1, \kappa]).
       $$
       If $c \ge 2 - \frac{1}{\kappa}$, then $M \ge 1$ so $w(\eta_b) \le M$ for all $u \in [1, \kappa]$, proving the inequality immediately. If $\frac{2\kappa}{\kappa + 1} \le c < 2 - \frac{1}{\kappa}$, then $M < 1$ and $w$ is decreasing on $[1/\kappa, c/\kappa]$: on the capped interval $u \in [1, \kappa/c]$, $w(\eta_b) = M$ so the identical identity gives $\le 0$; on the uncapped interval $u \in [\kappa/c, \kappa]$, $w(1/u) \le w(1/\kappa) = 1$, and $(2 - c)(\kappa - u) \le (2 - c)\kappa\left(1 - \frac{1}{c}\right) = \frac{(2 - c)\kappa}{c}(c - 1) \le c - 1$ (since $c \ge \frac{2\kappa}{\kappa + 1} \iff (2 - c)\kappa \le c$), giving $w(1/u)(\kappa - u) \le \kappa - u \le (c - 1)(\kappa + 1 - u)$.

Tightness of the 1-step weighted gradient factor $\rho_{\mathrm{cap}}(c, \kappa) = (c - 1)(1 - 1/\kappa)$ on the stated ranges is witnessed by the two reachable 1D piecewise-quadratic endpoint transitions (as in Theorem 1(b), Step 3) between $\eta = \bar{\alpha}$ (ratio $(c - 1)^2$ to $\alpha_{k+1} = 1/L$) and $\eta = 1/L$ (ratio $(1 - 1/\kappa)^2$ to $\alpha_{k+1} = 1/\mu$, capped at $\bar{\alpha}$), whose geometric mean is $(c - 1)(1 - 1/\kappa)$.

#### Proof of Part (b) (Damped BB1 $O(\kappa)$ vs. Damped BB2 $\Omega(\kappa^2)$)

1. **Damped BB1 Upper Bound ($O(\kappa)$):** Normalize $\mu = 1, L = \kappa$, set $\theta = \frac{1}{\kappa + 1}$ and $p = \frac{1}{\kappa + 2} \in (0, 1)$, and let $a = \alpha_k \in [1/\kappa, 1]$, $b = \alpha_{k+1} \in [1/\kappa, 1]$, $x := a/b > 0$. By (2.3') with actual step $\eta_k = \theta a$,
   $$
   \frac{\|g_{k+1}\|^2}{\|g_k\|^2} \le R_1(\theta a, b) = \underbrace{1 - \kappa \theta^2 a^2}_{=: \mathcal{A} \le 1} - \underbrace{\theta\big(2 - (\kappa + 1)\theta a\big)}_{=: \mathcal{C}(a)} x.
   $$
   Since $(\kappa + 1)\theta a = a \le 1$, we have $\mathcal{C}(a) = \frac{2 - a}{\kappa + 1} \ge \frac{1}{\kappa + 1} = \frac{p}{1 - p}$. By elementary concavity of $x \mapsto x^p$ on $(0, \infty)$ ($x^p \le 1 - p + p x$ for all $x > 0$, $p \in (0, 1)$),
   $$
   \frac{V_{k+1}}{V_k} = x^p\,\frac{\|g_{k+1}\|^2}{\|g_k\|^2}
   \le (1 - p + p x)(\mathcal{A} - \mathcal{C} x)
   = (1 - p)\mathcal{A} + \big(p\mathcal{A} - \mathcal{C}(1 - p)\big) x - p\mathcal{C} x^2.
   $$
   Because $\mathcal{A} \le 1$, $\mathcal{C} \ge \frac{p}{1 - p}$, and $p\mathcal{C} > 0$, we have $p\mathcal{A} - \mathcal{C}(1 - p) \le p - p = 0$ and $-p\mathcal{C} x^2 < 0$, yielding
   $$
   \frac{V_{k+1}}{V_k} \le (1 - p)\mathcal{A} \le 1 - p = 1 - \frac{1}{\kappa + 2}.
   $$
   Finally, for all $k \ge 1$, $1 \le (\mu\alpha_k)^{-p} \le \kappa^{1/(\kappa + 2)} < e^{(\ln \kappa)/\kappa} \le e^{1/e} < 2$.

2. **Damped BB2 1-Step Weighted Certificate Obstruction ($\Omega(\kappa^2)$):** By Theorem 5(a) (with realizable incoming secants from actual initial pairs $(x_{k-1}, x_k)$), for every $(a, b) \in [1/\kappa, 1]^2$, $R_2(\theta a, b)$ is attained by a 2D strongly convex quadratic $f(x) = \frac{1}{2} x^T H x \in \mathcal{F}_{1, \kappa}(\mathbb{R}^2)$. For any positive weight $w : [1/\kappa, 1] \to (0, \infty)$, the worst-case 1-step contraction factor $\rho_{\mathrm{damp}}^{\mathrm{BB2}}(\theta, \kappa)$ is bounded below by the geometric mean along every closed cycle of realizable transitions in $[1/\kappa, 1]$:
   - **1-cycle at $a = b = 1$** ($f(x) = \frac{1}{2}\|x\|^2$): $\rho \ge (1 - \theta)^2$.
   - **1-cycle at $a = b = a^* := \frac{2}{\kappa + 1} \in [1/\kappa, 1]$** (attained on a 2D quadratic with spectral endpoints $\{1, \kappa\}$ and realizable incoming secant for $\theta \le 2$, since $\theta a^* \le 2 a^*$):
     $$
     \rho \ge R_2(\theta a^*, a^*) = 1 - \frac{\kappa \theta a^*(2 - \theta)}{\kappa + 1 - 1/a^*} = 1 - \frac{4\kappa \theta(2 - \theta)}{(\kappa + 1)^2}.
     $$
   - **2-cycle between $a = 1$ and $b = 1/\kappa$** (two realizable transitions on $H = \operatorname{diag}(1, \kappa)$, taking $g_k$ along one eigendirection and the prior secant $s_{k-1}$ along the complementary eigendirection):
     $$
     \rho \ge \sqrt{R_2(\theta, 1/\kappa) \cdot R_2(\theta/\kappa, 1)} = |1 - \kappa\theta|\cdot\left|1 - \frac{\theta}{\kappa}\right|.
     $$
   Now fix any $\kappa \ge 3$ and any $\theta > 0$:
   - If $\theta \ge 2$: $(1 - \theta)^2 \ge 1 > 1 - \frac{16}{(\kappa + 1)^2}$.
   - If $0 < \theta \le \frac{2}{\kappa}$: $4\kappa\theta(2 - \theta) < 4\kappa \cdot \frac{2}{\kappa} \cdot 2 = 16$, so $R_2(\theta a^*, a^*) > 1 - \frac{16}{(\kappa + 1)^2}$.
   - If $\frac{2}{\kappa} < \theta < 2$: the 2-cycle bound equals $q(\theta) := (\kappa\theta - 1)(1 - \theta/\kappa)$, which is strictly concave in $\theta$ on $[2/\kappa, 2]$. At $\theta = 2/\kappa$, $q(2/\kappa) = 1 - \frac{2}{\kappa^2} > 1 - \frac{16}{(\kappa + 1)^2}$ (since $8\kappa^2 > (\kappa + 1)^2$ for all $\kappa \ge 2$); at $\theta = 2$, $q(2) = (2\kappa - 1)(1 - 2/\kappa) = 2\kappa - 5 + \frac{2}{\kappa} \ge \frac{5}{3} > 1$ for all $\kappa \ge 3$. By concavity, $q(\theta) > 1 - \frac{16}{(\kappa + 1)^2}$ throughout $(2/\kappa, 2)$.

   In all cases, $\rho_{\mathrm{damp}}^{\mathrm{BB2}}(\theta, \kappa) \ge 1 - \frac{16}{(\kappa + 1)^2}$. $\blacksquare$

---

## 8. Exact Rational Verification Certificate Summary

All exact algebraic identities, $2 \times 2$ `LDL^T` Gram certificates, finite-grid polynomial checks, finite-sample $\mathcal{F}_{\mu, L}$ THG checks, exact trajectories, and negative controls in the suite are independently verified in pure Python 3 standard library exact rational (`Fraction`) and exact quadratic-field ($\mathbb{Q}(\sqrt{5})$) arithmetic in [verify.py](verify.py) (strictly zero float/complex values, zero `/` true division, zero `**` power operator, zero `assert` statements, `-O`-safe, with fail-closed `EXPECTED_COUNTS` enforcement), while universal quantifiers and continuous/asymptotic dynamics rest on the written proofs above. Specifically, [verify.py](verify.py) certifies:
1. Self-auditing AST import/operator hygiene check and strict UTF-8 `prior-art.json` schema/duplicate-key/no-float validation.
2. Exact $2 \times 2$ rational `LDL^T` Gram-matrix identities and finite rational grid checks for Theorem 1(a) (BB1 and BB2) plus reachable piecewise-quadratic 1-step sharpness witnesses for Theorem 1(b).
3. Finite rational checks of the period-2 and period-3 algebraic impossibility identities (Theorem 2).
4. Exact $\mathbb{Q}(\sqrt{5})$ verification of the golden 4-cycle, exact Taylor–Hendrickx–Glineur $\mathcal{F}_{\mu, L}$ finite-point interpolation inequalities (1.1) across all 20 ordered pairs $(i, j)$, exact Jacobian eigenvalue certification $\{0, \varphi^{-2}\}$ / $\{0, \varphi^{-4}\}$, exact open-basin contraction checks, and exact algebraic verification of the 1D contraction lemmas (Theorem 3).
5. Exact rational verification of the $t = \frac{3}{2}$ ($r = \frac{16}{5}$, $\kappa = \frac{899}{19}$) diverging orbit, full THG interpolation inequalities (1.1) across 9 multi-shell orbit points (72 ordered pairs), and exact rational open-basin invariance, deadbeat snapping, and projective contraction eigenvalue $-\frac{1}{5}$ for $f_{\mathrm{div}}$ (Theorem 4).
6. Exact rational 2D quadratic Hessian `LDL^T` certifications attaining $R_1$ and $R_2$, two-sided dominance witnesses, and exact rational trajectory simulations for BB1-4-cycle vs. BB2-4-step-termination ($\kappa = 6$), BB1-4-cycle vs. BB2-quadratic-basin entry on $f_{\mathrm{open}}$ from $\bigl((\frac{7}{10}, \frac{1}{5}), (\frac{6}{25}, 0)\bigr)$, and BB1-exponential-blowup vs. BB2-3-step-termination (Theorem 5).
7. Exact rational `LDL^T` and polynomial positivity checks for fixed-cap BB1 and BB2 (including the $R_1 - R_2$ identity on $c \ge \frac{2\kappa}{\kappa + 1}$ and the BB2 counterexample at $c = c^*(\kappa)$), exact rational checks for $O(\kappa)$ damped BB1, and exact 2D quadratic cycle checks for the $\Omega(\kappa^2)$ damped BB2 1-step certificate obstruction (Theorem 6), plus fail-closed negative controls confirming the verifier rejects perturbed/invalid certificates.

---

## References

- J. Barzilai and J. M. Borwein, *Two-Point Step Size Gradient Methods*, IMA Journal of Numerical Analysis **8**(1):141–148, 1988. DOI: `10.1093/imanum/8.1.141`.
- O. Burdakov, Y.-H. Dai, and N. Huang, *Stabilized Barzilai–Borwein Method*, Journal of Computational Mathematics **37**(6):916–936, 2019 (`arXiv:1907.06409`). DOI: `10.4208/jcm.1911-m2019-0171`.
- M. Raydan, *On the Barzilai and Borwein Choice of Steplength for the Gradient Method*, IMA Journal of Numerical Analysis **13**(3):321–326, 1993. DOI: `10.1093/imanum/13.3.321`.
- Y.-H. Dai and L.-Z. Liao, *R-Linear Convergence of the Barzilai and Borwein Gradient Method*, IMA Journal of Numerical Analysis **22**(1):1–10, 2002. DOI: `10.1093/imanum/22.1.1`.
- R. Fletcher, *On the Barzilai–Borwein Method*, in *Optimization and Control with Applications*, Applied Optimization Vol. 96, pp. 235–256, 2005. DOI: `10.1007/0-387-24255-4_10`.
- Y.-H. Dai and R. Fletcher, *Projected Barzilai–Borwein Methods for Large-Scale Box-Constrained Quadratic Programming*, Numerische Mathematik **100**:21–47, 2005. DOI: `10.1007/s00211-004-0569-y`.
- Y.-H. Dai, *A New Analysis on the Barzilai–Borwein Gradient Method*, Journal of the Operations Research Society of China **1**(2):187–198, 2013. DOI: `10.1007/s40305-013-0007-x`.
- A. B. Taylor, J. M. Hendrickx, and F. Glineur, *Smooth Strongly Convex Interpolation and Exact Worst-Case Performance of First-Order Methods*, Mathematical Programming **161**:307–345, 2017 (`arXiv:1502.05666`). DOI: `10.1007/s10107-016-1009-3`.
- B. Azmi and K. Kunisch, *Analysis and Performance of the Barzilai–Borwein Step-Size Rules for Optimization Problems in Hilbert Spaces*, `arXiv:1806.10974v1`, 2018.
- A. Garijo and X. Jarque, *Global Dynamics of the Real Secant Method*, `arXiv:1812.10954v2`, 2018.
- L. Gardini, A. Garijo, and X. Jarque, *Topological Properties of the Immediate Basins of Attraction for the Secant Method*, `arXiv:2006.01528v1`, 2020.
- Y. Huang, Y.-H. Dai, and X.-W. Liu, *Equipping Barzilai–Borwein Method with Two Dimensional Quadratic Termination Property*, `arXiv:2010.12130v2`, 2020.
- B. Goujaud, A. Dieuleveut, and A. Taylor, *Counter-Examples in First-Order Optimization: A Constructive Approach*, `arXiv:2303.10503v3`, 2023.
- T. Rotaru, F. Glineur, and P. Patrinos, *Exact Worst-Case Convergence Rates of Gradient Descent: A Complete Analysis for All Constant Stepsizes over Nonconvex and Convex Functions*, `arXiv:2406.17506v2`, 2024.
- Y. Malitsky and K. Mishchenko, *Adaptive Gradient Descent without Descent*, ICML 2020 (`arXiv:1910.09529`); *Adaptive Proximal Gradient Method for Convex Optimization*, 2024 (`arXiv:2308.02261`).
- D. Zhou, S. Ma, and J. Yang, *AdaBB: Adaptive Barzilai–Borwein Method for Convex Optimization*, `arXiv:2401.08024v1`, 2024.
- H. Ou and A. Themelis, *Safeguarding Adaptive Methods: Global Convergence of Barzilai–Borwein and Other Stepsize Choices*, `arXiv:2404.09617v2`, 2024.
- Y. Tan, C. Ye, Q. Zhang, and S. Zhao, *On Convergence of the Secant Method*, `arXiv:2510.13228v1`, 2025.
- D. Li, X. Jiang, and M. Hong, *Barzilai–Borwein Fails Superlinear Convergence on an Open Set of Quadratics for Every Dimension $n \ge 4$*, `arXiv:2607.21579v1`, 2026.
- S. Yang and Y.-X. Yuan, *The Sharp Worst-Case Asymptotic Rate of the Barzilai–Borwein Method in $\mathbb{R}^d$ and Hilbert Spaces*, `arXiv:2608.07839v1`, 2026; *Lyapunov Functions and $R$-Linear Convergence for Quadratic Barzilai–Borwein Dynamics*, `arXiv:2609.12084v1`, 2026; *$R$-Linear Convergence of Barzilai–Borwein Methods on Strictly Convex Quadratics via Closed-Cone Homogeneous Dynamics*, `arXiv:2609.12100v1`, 2026.
- X. Xu, *On Convergence of Regularized Barzilai–Borwein Method*, `arXiv:2512.21972v1`, 2025.
- R. Gu, *Superlinear Convergence of Cyclic Gradient Methods with Historical Ritz Step Sizes*, `arXiv:2610.32705v2`, 2026.
- S. Kagawa and N. Yamashita, *Extension of the Safeguarding Stepsize Interval in Adaptive Gradient Descent*, `arXiv:2607.12478v1`, 2026.
