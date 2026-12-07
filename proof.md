# Exact Performance Estimation, Multivariate Descent Frontiers, Under-Regularization Phase Transitions, Bidirectional CRN-vs-GRN Separations, and Inexact-Subproblem Thresholds for Cubic- and Gradient-Regularized Newton Methods

## 1. Executive Summary and Problem Formulation

### 1.1 Function Classes and Second-Order Algorithms

Let $\mathcal{H}$ be a real Hilbert space (in particular $\mathcal{H} = \mathbb{R}^d$ with Euclidean inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$, and operator norm $\|\cdot\|_{\mathrm{op}}$ on bounded self-adjoint operators $\mathcal{B}_{\mathrm{sym}}(\mathcal{H})$). For parameters $M > 0$ and $\mu \ge 0$, define the three standard second-order smoothness classes:

- **Nonconvex $M$-Hessian-Lipschitz class $C^{2,1}_M(\mathcal{H})$:** twice continuously Fréchet-differentiable functions $f : \mathcal{H} \to \mathbb{R}$ with gradient $g(x) := \nabla f(x)$ and Hessian $H(x) := \nabla^2 f(x)$ satisfying
  $$
  \|H(x) - H(y)\|_{\mathrm{op}} \le M \|x - y\| \qquad (\forall x, y \in \mathcal{H}).
  \tag{1.1}
  $$
- **Convex $M$-Hessian-Lipschitz class $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$:** functions $f \in C^{2,1}_M(\mathcal{H})$ satisfying $H(x) \succeq 0$ for all $x \in \mathcal{H}$.
- **$\mu$-Strongly convex $M$-Hessian-Lipschitz class $\mathcal{F}_{\mu, M}^{(2)}(\mathcal{H})$ ($\mu > 0$):** functions $f \in C^{2,1}_M(\mathcal{H})$ satisfying $H(x) \succeq \mu I$ for all $x \in \mathcal{H}$.

For any $f \in C^{2,1}_M(\mathcal{H})$ and any $x, y \in \mathcal{H}$ with $s := y - x$ and $r := \|s\|$, the exact integral Taylor identities give
$$
g(y) = g(x) + H(x) s + \int_0^1 \big(H(x + t s) - H(x)\big) s \, dt,
\tag{1.2}
$$
$$
f(y) = f(x) + \langle g(x), s \rangle + \frac{1}{2}\langle H(x) s, s \rangle + \int_0^1 (1 - t)\langle \big(H(x + t s) - H(x)\big) s, s \rangle \, dt,
\tag{1.3}
$$
yielding the classical cubic Taylor bounds $\|g(y) - g(x) - H(x) s\| \le \frac{M}{2} r^2$ and $\left|f(y) - f(x) - \langle g(x), s \rangle - \frac{1}{2}\langle H(x) s, s \rangle\right| \le \frac{M}{6} r^3$.

We study the two flagship globally convergent regularized Newton schemes:

1. **Cubic-Regularized Newton (`CRN`) with regularization ratio $\gamma = M_k / M > 0$** (Nesterov & Polyak, 2006; Nesterov, 2008; Cartis, Gould, & Toint, 2011):
   $$
   x_{k+1} \in \arg\min_{y \in \mathcal{H}} \left\{ m_k^{(\gamma)}(y - x_k) := f(x_k) + \langle g_k, y - x_k \rangle + \frac{1}{2}\langle H_k (y - x_k), y - x_k \rangle + \frac{\gamma M}{6}\|y - x_k\|^3 \right\}.
   \tag{1.4}
   $$
   By Nesterov & Polyak (2006, Proposition 1), every global minimizer $s_k = x_{k+1} - x_k$ with $r_k := \|s_k\|$ satisfies the exact first- and second-order optimality conditions
   $$
   g_k + H_k s_k + \frac{\gamma M}{2} r_k s_k = 0, \qquad H_k + \frac{\gamma M}{2} r_k I \succeq 0, \qquad \langle g_k, s_k \rangle \le 0.
   \tag{1.5}
   $$
   On convex $f \in \mathcal{F}_{0, M}^{(2)}(\mathcal{H})$, $m_k^{(\gamma)}$ is strictly convex and coercive, so $s_k$ is unique and $\lambda_{\mathrm{CRN}} := \frac{\gamma M}{2} r_k$. On nonconvex $f \in C^{2,1}_M(\mathcal{H})$ when $\dim(\mathcal{H}) = \infty$, the infimum of $m_k^{(\gamma)}$ need not be attained (for instance, on $\ell^2$ with $g_k = 0$ and $H_k = \mathrm{diag}(-1 + 1/j)_{j \ge 1}$, the infimum over any positive sphere is never attained); accordingly, all nonconvex Hilbert-space `CRN` statements below apply to any attained global minimizer $x_{k+1}$ of (1.4) (always guaranteed to exist when $\dim(\mathcal{H}) < \infty$ or $f$ is convex). The canonical choice is $\gamma = 1$ ($M_k = M$).

2. **Gradient-Regularized Newton (`GRN`) with regularization ratio $\beta = H_{\mathrm{reg}} / M > 0$** (Mishchenko, 2023; Doikov & Nesterov, 2024; Doikov, Mishchenko, & Nesterov, 2024): on convex $f \in \mathcal{F}_{0, M}^{(2)}(\mathcal{H})$,
   $$
   x_{k+1} = x_k - \left(H_k + \lambda_k I\right)^{-1} g_k, \qquad \lambda_k := \sqrt{\beta M \|g_k\|},
   \tag{1.6}
   $$
   with convention $x_{k+1} = x_k$ when $g_k = 0$. The canonical Mishchenko (2023) choice is $\beta = \frac{1}{2}$ ($\lambda_{\mathrm{GRN}} = \sqrt{\frac{M}{2}\|g_k\|}$).

### 1.2 Summary of Main Results and Literature Positioning

| Theorem | Main Result | Exact Constant / Threshold | Prior-Art Status |
| :--- | :--- | :--- | :--- |
| **Theorem 1** | Disproof of multivariate factor-5 conjecture (Rubbens et al., `arXiv:2506.22764v1`, Remark 16) + first universal Hilbert-space improved `CRN` descent lemma | Counterexample $\frac{2\sqrt{2}}{3^{7/4}} \approx 0.4136 < \frac{5}{12}$ via $C^\infty$ harmonic cubic in $\mathbb{R}^d$ ($d \ge 2$); universal lower bound $f(x_k) - f(x_{k+1}) \ge \frac{2}{3\sqrt{3}} M \left(\frac{\|g_{k+1}\|}{M}\right)^{3/2}$ ($\frac{8}{\sqrt{3}} \approx 4.6188\times$ over Nesterov–Polyak 2006) | `NOVEL` |
| **Theorem 2** | Complete zero-gap under-regularization phase diagram for `CRN` ($\gamma = M_k / M$) and `GRN` ($\beta = H_{\mathrm{reg}} / M$) | Convex descent iff $\gamma \ge \frac{1}{3}$ (`CRN`), $\beta \ge \frac{1}{6}$ (`GRN`); nonconvex `CRN` descent iff $\gamma \ge \frac{2}{3}$; Hilbert-space period-2 orbit impossibility iff $\gamma > \frac{1}{4}$ (`CRN`), $\beta > \frac{1}{8}$ (`GRN`); 1D global convergence in non-monotone gaps $(\frac{1}{4}, \frac{1}{3})$ and $(\frac{1}{8}, \frac{1}{6})$; open-basin exponential divergence $|x_k| = 2^k + O(1) \to \infty$ at $\gamma \le \frac{2}{135}$, $\beta \le \frac{1}{135}$ (tribonacci threshold $\gamma_T \approx 0.03372$) | `PARTIAL_OVERLAP` (nonconvex $\gamma = \frac{2}{3}$ sufficient-decrease coefficient overlaps Ghosh `arXiv:2505.11911v1` Thm. 3.5; sharp converses, convex phase boundaries, period-2 orbits, non-monotone convergence, and open-basin divergence are novel) |
| **Theorem 3** | Exact closed-form rational 1-step PEP contraction curves on $\mathcal{F}_{\mu, M}^{(2)}(\mathbb{R})$ + expanded universal Hilbert-space contraction basins | $\rho_{\mathrm{CRN}}^*(v) = \frac{2(1-v)(2-v^2)}{(1+v)(2-v)^2}$ and $\rho_{\mathrm{GRN}}^*(w) = \frac{w(3w^3+4w^2+w+1)}{(2w^2+1)^2}$ ($< 1$ for all $\tau > 0$); local $\rho_{\mathrm{CRN}}^*(\tau) = \tau - 3\tau^2 + O(\tau^3)$ and $\rho_{\mathrm{GRN}}^*(\tau) = \sqrt{\frac{\tau}{2}} - 3(\frac{\tau}{2})^{3/2} + O(\tau^2)$; universal Hilbert-space strict contraction for $\tau < 8 + 6\sqrt{2} \approx 16.49$ (`CRN`) and golden-ratio $\tau < \frac{2}{(\sqrt{\varphi}-1)^2} \approx 27.03$ (`GRN`, $54.06\times$ wider than Mishchenko's stated $\frac{1}{2}$ condition and $35.38\times$ wider than $3 - \sqrt{5}$) | `PARTIAL_OVERLAP` (analytical solution of Rubbens et al. 2025 Fig. 14; basin expansion over Mishchenko 2023 Thm. 2.7 / `arXiv:2112.02089v3` Thm. 2) |
| **Theorem 4** | Universal 1D/quadratic dominance + exact bidirectional unbounded `CRN`-vs-`GRN` separations | Universal $\lambda_{\mathrm{GRN}} \ge \lambda_{\mathrm{CRN}}$ implies pointwise `CRN` dominance on all 1D convex functions and all Hilbert-space convex quadratics; 1-step quadratic `CRN`-beats-`GRN` separation of $\Theta(K^{1/2})$ ($f, \|g\|$) and $\Theta(K^{1/4})$ ($\|x\|$); 2-step simultaneous $\Theta(K^{3/2})$ ($f$), $\Theta(K^{1/4})$ ($\|g\|$), $\Theta(K^{1/2})$ ($\|x\|$) reverse `GRN`-beats-`CRN` separation on globally convex $\mathcal{F}_{0, 1}^{(2)}(\mathbb{R}^2)$ | `PARTIAL_OVERLAP` (regularization comparison extends Mishchenko `arXiv:2112.02089v3` §1.2 & Lemma 2; pointwise 1D/quadratic dominance and bidirectional unbounded separations are novel) |
| **Theorem 5** | Exact zero-gap inexact-subproblem and perturbed-Hessian phase transitions for `CRN` and `GRN` | Relative subproblem residual (with $g_k = 0 \Rightarrow s_k = 0$ for inexact `GRN`): convex descent iff $\theta \le \frac{2}{3}$ (`CRN`) vs. $1 - \frac{1}{\sqrt{3}}$ (`GRN`); period-2 orbit impossibility & 1D global convergence iff $\theta < \frac{3}{4}$ (`CRN`) vs. $\frac{1}{2}$ (`GRN`); nonconvex `CRN` descent iff $\theta \le \frac{1}{3}$. Perturbed Hessian $\|\tilde{H}_k - H_k\|_{\mathrm{op}} \le \delta M r_k$: convex PSD descent iff $\delta \le \frac{2}{3}$, period-2 orbit iff $\delta \ge \frac{3}{4}$ (both `CRN` and `GRN`), nonconvex `CRN` descent iff $\delta \le \frac{1}{6}$ | `PARTIAL_OVERLAP` (sharpens Cartis–Gould–Toint 2011 Part II AM.4 and Rubbens et al. 2025 Remark 15 to zero-gap phase boundaries) |

Finite exact algebraic factorizations, Bernstein positivity identities, $C^{2,1}_M$ knot continuity and Lipschitz checks, rational harmonic-cubic counterexamples, finite parametric evaluations, finite rational Cramer separation brackets, and fail-closed negative controls are independently certified in zero-float exact arithmetic in [verify.py](verify.py) (see Section 7.1 for exact finite-check scope).

---

## 2. Theorem 1: Disproof of the Multivariate Factor-5 Conjecture and Universal Hilbert-Space Improved CRN Descent Lemma

Nesterov & Polyak (2006, Theorem 1) proved that every canonical `CRN` step ($\gamma = 1$) on $f \in C^{2,1}_M(\mathbb{R}^d)$ satisfies
$$
f(x_k) - f(x_{k+1}) \ge \frac{1}{12}\, M \left(\frac{\|\nabla f(x_{k+1})\|}{M}\right)^{3/2}.
\tag{2.1}
$$
Rubbens, Bousselmi, Hendrickx, & Glineur (`arXiv:2506.22764v1`, June 2025, Theorem 7 in PDF / Theorem 5.2 in arXiv HTML) improved the constant $\frac{1}{12}$ by a factor of $5$ to $\frac{5}{12}$ strictly for **univariate** ($d = 1$) functions $f \in C^{2,1}_M(\mathbb{R})$, and in **Remark 16** explicitly conjectured that $\frac{5}{12}$ also holds in the multivariate case $d \ge 2$ (supporting the conjecture with $10^6$ numerical trials on diagonal separable cubics $\sum_i a_i x_i^3 + \frac{1}{2} x^T Q x + b^T x + c$). Theorem 1 simultaneously disproves this conjecture for every $d \ge 2$ and proves the first universal multivariate improvement over Nesterov & Polyak's $\frac{1}{12}$ in arbitrary Hilbert spaces.

**Theorem 1 (Multivariate CRN Descent Frontier and Refutation of Remark 16).**
*Let $M > 0$ and consider canonical `CRN` ($\gamma = 1$, i.e. $M_k = M$).*

*(a) **(Universal Hilbert-Space Improved Descent Lemma).** Let $\mathcal{H}$ be any real Hilbert space, $f \in C^{2,1}_M(\mathcal{H})$, and let $x_{k+1}$ be any global minimizer of (1.4) at $x_k$ with $r_k = \|x_{k+1} - x_k\|$. If $r_k = 0$ then $g(x_{k+1}) = 0$; if $r_k > 0$, set $z_k := \frac{\|\nabla f(x_{k+1})\|}{M r_k^2} \in [0, 1]$ and $c_k := 2(1 - \sqrt{1 - z_k}) \in [0, 2]$. Then*
$$
f(x_k) - f(x_{k+1}) \ge M r_k^3 \left(\frac{1}{12} + \frac{1}{4} c_k^2 - \frac{1}{12} c_k^3\right) \ge \frac{2}{3\sqrt{3}}\, M \left(\frac{\|\nabla f(x_{k+1})\|}{M}\right)^{3/2}.
\tag{2.2}
$$
*Consequently, if $f$ is bounded below by $f_*$, then for every $N \ge 1$,*
$$
\min_{1 \le k \le N} \|\nabla f(x_k)\| \le \frac{3}{2^{2/3}}\, M^{1/3}\left(\frac{f(x_0) - f_*}{N}\right)^{2/3},
\tag{2.3}
$$
*improving Nesterov & Polyak's (2006) universal multivariate descent constant $\frac{1}{12}$ by the exact factor $\frac{8}{\sqrt{3}} \approx 4.6188$ and gradient complexity constant $4(3/2)^{2/3} \approx 5.2415$ by the exact factor $\frac{4}{3^{1/3}} \approx 2.7734$ in every Hilbert space $\mathcal{H}$.*

*(b) **(Exact Disproof of the Multivariate Factor-5 Conjecture for Every $d \ge 2$).** For every integer $d \ge 2$ and every $M > 0$, the univariate constant $\frac{5}{12}$ fails on $C^\infty(\mathbb{R}^d) \cap C^{2,1}_M(\mathbb{R}^d)$. Specifically, for any angle $\theta \in (0, \pi]$, the $C^\infty$ rotated harmonic cubic polynomial on $\mathbb{R}^2$ (extended independently of $x_3, \dots, x_d$ to $\mathbb{R}^d$)*
$$
f_\theta(x, y) := -\frac{M}{4} x^2 + \frac{M}{6}\Big(\cos\theta\,(x^3 - 3 x y^2) - \sin\theta\,(3 x^2 y - y^3)\Big)
\tag{2.4}
$$
*satisfies $(\nabla^2 f_\theta(z) - \nabla^2 f_\theta(z'))^2 = M^2 \|z - z'\|_2^2 I_2$ identically for all $z, z' \in \mathbb{R}^2$, hence has exact global Hessian Lipschitz constant $M$. From $x_0 = (0, 0)$, the global `CRN` minimizer $x_1 = (1, 0)$ yields*
$$
\frac{f_\theta(x_0) - f_\theta(x_1)}{M \big(\|\nabla f_\theta(x_1)\| / M\big)^{3/2}} = \frac{\frac{1}{12} + \frac{1}{3}\sin^2(\theta/2)}{\sin^{3/2}(\theta/2)}.
\tag{2.5}
$$
*At $\theta = 2\pi/3$ ($\sin(\theta/2) = \frac{\sqrt{3}}{2}$), this attains $\frac{2\sqrt{2}}{3^{7/4}} = \frac{4}{9}(3/4)^{1/4} \approx 0.413602 < \frac{5}{12} \approx 0.416667$. Moreover, for $M = 1$, the strictly unique-minimizer rational Pythagorean harmonic cubic*
$$
f_{\mathrm{rat}}(x, y) := -\frac{1}{1000} x - \frac{499}{2000} x^2 - \frac{1}{10} x^3 + \frac{2}{5} x^2 y + \frac{3}{10} x y^2 - \frac{2}{15} y^3
\tag{2.6}
$$
*has exact global Hessian Lipschitz constant $M = 1$, strictly positive-definite regularized Hessian $H_0 + \frac{1}{2} I_2 = \mathrm{diag}\!\left(\frac{1}{1000}, \frac{1}{2}\right) \succ 0$ guaranteeing that $x_1 = (1, 0)$ is the **unique** global `CRN` minimizer from $x_0 = (0, 0)$, and satisfies $f_{\mathrm{rat}}(0, 0) - f_{\mathrm{rat}}(1, 0) = \frac{701}{2000}$ and $\|\nabla f_{\mathrm{rat}}(1, 0)\|^2 = \frac{4}{5}$, strictly violating $\frac{5}{12}$ via the exact integer inequality $324 \cdot 701^4 = 78\,237\,881\,467\,524 < 80\,000\,000\,000\,000 = 5 \cdot 2000^4$ (and at $g_0 = 0$, $H_0 = \mathrm{diag}(-\frac{1}{2}, 0)$, via $324 \cdot 7^4 = 777\,924 < 800\,000 = 5 \cdot 20^4$).*

*(c) **(Multivariate Infimum Bracket).** Letting $c_d^* := \inf \frac{f(x_0) - f(x_1)}{M(\|\nabla f(x_1)\|/M)^{3/2}}$ over all $f \in C^{2,1}_M(\mathbb{R}^d)$ and initial points $x_0 \in \mathbb{R}^d$ whose `CRN` step satisfies $\nabla f(x_1) \ne 0$ (and equally if one also restricts to $\nabla f(x_0) \ne 0$, since perturbing $f_\theta$ by $-\varepsilon M x + \frac{\varepsilon M}{2} x^2$ with $\varepsilon \downarrow 0^+$ preserves exact $M$, makes $x_1 = (1, 0)$ the unique minimizer with $g(x_0) \ne 0$, and approaches $\frac{2\sqrt{2}}{3^{7/4}}$ as $\varepsilon \downarrow 0^+$), we have for every $d \ge 2$:*
$$
\frac{2}{3\sqrt{3}} \approx 0.384900 \;\le\; c_d^* \;\le\; \frac{2\sqrt{2}}{3^{7/4}} \approx 0.413602 \;<\; \frac{5}{12} = c_1^* \approx 0.416667.
\tag{2.7}
$$

### Proof of Theorem 1

#### Proof of Part (a)
If $r_k = 0$, then (1.5) gives $g_k = 0$ and $x_{k+1} = x_k$, so (2.2) holds trivially. Assume $r := r_k > 0$, set $s := x_{k+1} - x_k$, and let $e := s / r \in \mathcal{H}$ be the unit step direction. Using $H_k s = -g_k - \frac{M}{2} r s$ from (1.5) inside (1.2) and (1.3):
$$
g(x_{k+1}) = -\frac{M}{2} r s + \int_0^1 \big(H(x_k + t s) - H_k\big) s \, dt,
\tag{2.8}
$$
$$
f(x_k) - f(x_{k+1}) = -\frac{1}{2}\langle g_k, s \rangle + \frac{M}{4} r^3 - \int_0^1 (1 - t)\langle \big(H(x_k + t s) - H_k\big) s, s \rangle \, dt.
\tag{2.9}
$$
Define the path $v : [0, 1] \to \mathcal{H}$ by $v(t) := \frac{1}{M r^2} \big(H(x_k + t s) - H_k\big) s$. Then $v(0) = 0$, and for all $t, t' \in [0, 1]$,
$$
\|v(t) - v(t')\| = \frac{1}{M r^2}\big\|\big(H(x_k + t s) - H(x_k + t' s)\big) s\big\| \le \frac{1}{M r^2} \cdot M |t - t'| r \cdot r = |t - t'|.
$$
Because every real Hilbert space $\mathcal{H}$ is reflexive and therefore has the Radon–Nikodym property, the $1$-Lipschitz path $v : [0, 1] \to \mathcal{H}$ is Bochner-almost-everywhere differentiable with $v(t) = \int_0^t v'(\tau) \, d\tau$ and $\|v'(\tau)\| \le 1$ for a.e. $\tau \in [0, 1]$. Decompose $v'(\tau) = p'(\tau) e + q'(\tau)$ with $p'(\tau) := \langle v'(\tau), e \rangle \in \mathbb{R}$ and $q'(\tau) \perp e$, so
$$
p'(\tau)^2 + \|q'(\tau)\|^2 = \|v'(\tau)\|^2 \le 1 \qquad (\text{a.e. } \tau \in [0, 1]).
\tag{2.10}
$$
Applying Fubini's theorem to $\int_0^1 v(t) \, dt = \int_0^1 (1 - \tau) v'(\tau) \, d\tau$ and $\int_0^1 (1 - t)\langle v(t), e \rangle \, dt = \frac{1}{2}\int_0^1 (1 - \tau)^2 p'(\tau) \, d\tau$, define the defect vector
$$
w(\tau) := (1 - p'(\tau)) e - q'(\tau) \in \mathcal{H}.
$$
Since $\int_0^1 (1 - \tau)\, d\tau = \frac{1}{2}$ and $\int_0^1 (1 - \tau)^2 \, d\tau = \frac{1}{3}$, (2.8) and (2.9) together with $\langle g_k, s \rangle \le 0$ become:
$$
\frac{g(x_{k+1})}{M r^2} = -\frac{1}{2} e + \int_0^1 (1 - \tau)\big(p'(\tau) e + q'(\tau)\big) d\tau = -\int_0^1 (1 - \tau) w(\tau) \, d\tau,
\tag{2.11}
$$
$$
\frac{f(x_k) - f(x_{k+1})}{M r^3} \ge \frac{1}{4} - \frac{1}{2}\int_0^1 (1 - \tau)^2 p'(\tau) \, d\tau = \frac{1}{12} + \frac{1}{2}\int_0^1 (1 - \tau)^2 \big(1 - p'(\tau)\big) d\tau.
\tag{2.12}
$$
By (2.10) and $q'(\tau) \perp e$, the defect vector satisfies the exact Hilbert-space identity
$$
\|w(\tau)\|^2 = (1 - p'(\tau))^2 + \|q'(\tau)\|^2 = 1 - 2 p'(\tau) + p'(\tau)^2 + \|q'(\tau)\|^2 \le 2\big(1 - p'(\tau)\big) \le 4.
\tag{2.13}
$$
Set $\sigma := 1 - \tau \in [0, 1]$ and $u(\sigma) := \|w(1 - \sigma)\| \in [0, 2]$. By Bochner's triangle inequality on (2.11),
$$
z := \frac{\|g(x_{k+1})\|}{M r^2} \le \int_0^1 \sigma u(\sigma) \, d\sigma \le \int_0^1 2\sigma \, d\sigma = 1,
$$
and by (2.12)–(2.13),
$$
\frac{f(x_k) - f(x_{k+1})}{M r^3} \ge \frac{1}{12} + \frac{1}{4}\int_0^1 \sigma^2 u(\sigma)^2 \, d\sigma.
\tag{2.14}
$$
Fix any $c \in [0, 2]$. We verify the pointwise lower bound on $\sigma^2 u^2 - 2 c \sigma u$ for all $u \in [0, 2]$:
- On $\sigma \in [c/2, 1]$: $\sigma^2 u^2 - 2 c \sigma u + c^2 = (\sigma u - c)^2 \ge 0$, so $\sigma^2 u^2 - 2 c \sigma u \ge -c^2$.
- On $\sigma \in [0, c/2]$: since $2 - u \ge 0$ and $\sigma(2 + u) \le (c/2) \cdot 4 = 2 c$,
  $$
  \big(\sigma^2 u^2 - 2 c \sigma u\big) - \big(4\sigma^2 - 4 c \sigma\big) = \sigma (2 - u)\big(2 c - \sigma(2 + u)\big) \ge 0.
  $$
Integrating over $\sigma \in [0, 1]$ gives
$$
\int_0^1 \sigma^2 u(\sigma)^2 \, d\sigma \ge 2 c \int_0^1 \sigma u(\sigma) \, d\sigma + \int_0^{c/2} (4\sigma^2 - 4 c \sigma)\, d\sigma - \int_{c/2}^1 c^2 \, d\sigma \ge 2 c z - c^2 + \frac{c^3}{6}.
$$
Substituting $c = c_k := 2(1 - \sqrt{1 - z}) \in [0, 2]$ (so $z = c - \frac{c^2}{4}$) yields $2 c z - c^2 + \frac{c^3}{6} = c^2 - \frac{c^3}{3}$, establishing the first inequality in (2.2):
$$
\frac{f(x_k) - f(x_{k+1})}{M r^3} \ge \frac{1 + 3 c^2 - c^3}{12}.
$$
To prove the second inequality in (2.2) (which is equivalent, upon squaring both positive sides and multiplying by $432 = 3 \cdot 12^2$, to $3(1 + 3 c^2 - c^3)^2 \ge c^3(4 - c)^3$ for all $c \in [0, 2]$), we have the exact algebraic factorization and degree-4 Bernstein representation on $[0, 2]$:
$$
3(1 + 3 c^2 - c^3)^2 - c^3(4 - c)^3 = \frac{(c - 1)^2}{16}\Big(3(2 - c)^4 + 24 c(2 - c)^3 + 162 c^2(2 - c)^2 + 88 c^3(2 - c) + 11 c^4\Big).
\tag{2.15}
$$
Every coefficient $(3, 24, 162, 88, 11)$ is a strictly positive integer, so the right-hand side is nonnegative for all $c \in [0, 2]$ and vanishes if and only if $c = 1$ (corresponding to $z = \frac{3}{4}$). When $z = 0$ ($c = 0$), the right-hand side of (2.2) vanishes while the left-hand side is $\ge \frac{1}{12} M r^3 > 0$; when $z > 0$, taking square roots of $3(1 + 3 c^2 - c^3)^2 \ge c^3(4 - c)^3 = 64 z^3$ gives $\frac{1 + 3 c^2 - c^3}{12} \ge \frac{2}{3\sqrt{3}} z^{3/2}$, proving (2.2) without dividing by zero. Summing (2.2) over $k = 0, \dots, N - 1$ gives
$$
f(x_0) - f_* \ge f(x_0) - f(x_N) \ge \frac{2}{3\sqrt{3}}\, M^{-1/2} N \min_{1 \le k \le N} \|\nabla f(x_k)\|^{3/2},
$$
and raising to the power $2/3$ yields (2.3) since $\left(\frac{3\sqrt{3}}{2}\right)^{2/3} = \frac{3}{2^{2/3}}$.

#### Proof of Part (b)
Let $P_\theta(x, y) := \frac{1}{6}\big(b(x^3 - 3 x y^2) + a(3 x^2 y - y^3)\big)$ with $b = \cos\theta$, $a = -\sin\theta$ (so $b^2 + a^2 = 1$). Its gradient and Hessian are
$$
\nabla P_\theta(x, y) = \begin{pmatrix} \frac{b}{2}(x^2 - y^2) + a x y \\ \frac{a}{2}(x^2 - y^2) - b x y \end{pmatrix},
\qquad
\nabla^2 P_\theta(x, y) = \begin{pmatrix} b x + a y & a x - b y \\ a x - b y & -(b x + a y) \end{pmatrix}.
$$
Because $\nabla^2 P_\theta$ is linear in $(x, y)$, symmetric, and traceless, for all $z = (x, y), z' = (x', y') \in \mathbb{R}^2$ with $\Delta x = x - x'$, $\Delta y = y - y'$, direct matrix multiplication gives
$$
\big(\nabla^2 P_\theta(z) - \nabla^2 P_\theta(z')\big)^2 = \Big((b \Delta x + a \Delta y)^2 + (a \Delta x - b \Delta y)^2\Big) I_2 = (b^2 + a^2)(\Delta x^2 + \Delta y^2) I_2 = \|z - z'\|_2^2 I_2.
$$
Hence the eigenvalues of $\nabla^2 P_\theta(z) - \nabla^2 P_\theta(z')$ are identically $\pm \|z - z'\|_2$, so $f_\theta(x, y) = -\frac{M}{4} x^2 + M P_\theta(x, y)$ has exact global Hessian Lipschitz constant $M$ on $\mathbb{R}^2$ (and on $\mathbb{R}^d$ when independent of $x_3, \dots, x_d$).

At $x_0 = (0, 0)$, $g_0 = (0, 0)$ and $H_0 = \mathrm{diag}(-\frac{M}{2}, 0)$. The cubic model $m_0(s_x, s_y) = -\frac{M}{4} s_x^2 + \frac{M}{6}(s_x^2 + s_y^2)^{3/2} \ge -\frac{M}{4} r^2 + \frac{M}{6} r^3 \ge -\frac{M}{12}$ attains its global minimum $-\frac{M}{12}$ at $s = (1, 0)$ (and $(-1, 0)$). At $x_1 = (1, 0)$:
$$
f_\theta(0, 0) - f_\theta(1, 0) = M\left(\frac{1}{4} - \frac{\cos\theta}{6}\right) = M\left(\frac{1}{12} + \frac{1}{3}\sin^2(\theta/2)\right),
$$
$$
\nabla f_\theta(1, 0) = M\left(-\frac{1}{2} + \frac{\cos\theta}{2}, \; -\frac{\sin\theta}{2}\right) \implies \|\nabla f_\theta(1, 0)\|^2 = M^2\frac{1 - \cos\theta}{2} = M^2\sin^2(\theta/2),
$$
giving (2.5). Minimizing $h(u) = \frac{1}{12} u^{-3/2} + \frac{1}{3} u^{1/2}$ over $u \in (0, 1]$ sets $h'(u) = -\frac{1}{8} u^{-5/2} + \frac{1}{6} u^{-1/2} = 0 \iff u = \frac{\sqrt{3}}{2}$ ($\theta = 2\pi/3$), giving $h(\frac{\sqrt{3}}{2}) = \frac{4}{9}(3/4)^{1/4} = \frac{2\sqrt{2}}{3^{7/4}}$.

For the rational Pythagorean witness (2.6), choose $(b, a) = (-\frac{3}{5}, \frac{4}{5})$ (so $b^2 + a^2 = 1$, $M = 1$ exact) with linear-quadratic part $-\frac{1}{1000} x - \frac{499}{2000} x^2$. At $x_0 = (0, 0)$, $g_0 = (-\frac{1}{1000}, 0)$ and $H_0 = \mathrm{diag}(-\frac{499}{1000}, 0)$. At $s = (1, 0)$ ($r = 1$):
$$
g_0 + H_0 s + \frac{1}{2} r s = \left(-\frac{1}{1000} - \frac{499}{1000} + \frac{1}{2}, \; 0\right) = (0, 0),
\qquad
H_0 + \frac{1}{2} I_2 = \mathrm{diag}\!\left(\frac{1}{1000}, \frac{1}{2}\right) \succ 0.
$$
Because $H_0 + \frac{1}{2} r I_2$ is strictly positive definite, $s = (1, 0)$ is the **unique** global minimizer of $m_0$ (Nesterov & Polyak, 2006, Proposition 1). Direct evaluation gives $f_{\mathrm{rat}}(0, 0) - f_{\mathrm{rat}}(1, 0) = \frac{1}{1000} + \frac{499}{2000} + \frac{1}{10} = \frac{701}{2000}$ and $\nabla f_{\mathrm{rat}}(1, 0) = (-\frac{4}{5}, \frac{2}{5})$, so $\|\nabla f_{\mathrm{rat}}(1, 0)\|^2 = \frac{4}{5}$. Comparing $\left(\frac{701}{2000}\right)^4$ against $\left(\frac{5}{12}\right)^4 \left(\frac{4}{5}\right)^3 = \frac{5}{324}$ yields $324 \cdot 701^4 < 5 \cdot 2000^4$, strictly refuting $\frac{5}{12}$. Part (c) combines Parts (a) and (b) with Rubbens et al. (2025, Theorem 5.2). $\square$

---

## 3. Theorem 2: Complete Zero-Gap Under-Regularization Phase Diagram for `CRN` and `GRN`

What happens when the regularization constant $M_k = \gamma M$ (for `CRN`) or $H_{\mathrm{reg}} = \beta M$ (for `GRN`) is chosen smaller than the canonical values $\gamma = 1$ and $\beta = \frac{1}{2}$? Theorem 2 characterizes the exact phase transitions across all four dynamical regimes: universal monotone descent, period-2 cycle impossibility, global convergence despite non-monotone function values, and open-basin exponential divergence.

**Theorem 2 (Exact Under-Regularization Phase Transitions for `CRN` and `GRN`).**
*Let $\mathcal{H}$ be any real Hilbert space and $M > 0$.*

*(a) **(Exact Monotone Function-Descent Thresholds in All Hilbert Spaces).***
1. *On convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$: `CRN` with $M_k = \gamma M$ satisfies $f(x_{k+1}) \le f(x_k)$ universally for all $f \in \mathcal{F}_{0, M}^{(2)}(\mathcal{H})$ and all $x_k \in \mathcal{H}$ **if and only if** $\gamma \ge \frac{1}{3}$ (with quantitative descent $f(x_k) - f(x_{k+1}) \ge \frac{1}{2}\langle H_k s_k, s_k \rangle + \frac{3\gamma - 1}{6} M r_k^3$). Likewise, `GRN` with $H_{\mathrm{reg}} = \beta M$ satisfies $f(x_{k+1}) \le f(x_k)$ universally on $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$ **if and only if** $\beta \ge \frac{1}{6}$ (with $f(x_k) - f(x_{k+1}) \ge \frac{1}{2}\langle H_k s_k, s_k \rangle + (\beta - \frac{1}{6}) M r_k^3$).*
2. *On nonconvex $C^{2,1}_M(\mathcal{H})$: for every attained global minimizer $x_{k+1}$ of (1.4), `CRN` satisfies $f(x_{k+1}) \le f(x_k)$ universally **if and only if** $\gamma \ge \frac{2}{3}$ (with $f(x_k) - f(x_{k+1}) \ge -\frac{1}{2}\langle g_k, s_k \rangle + \frac{3\gamma - 2}{12} M r_k^3$; the $\gamma \ge \frac{2}{3}$ sufficiency matches Ghosh, `arXiv:2505.11911v1`, Thm. 3.5).*
3. *Sharp witnesses: for every $\gamma \in (0, \frac{1}{3})$ and $\beta \in (0, \frac{1}{6})$, the globally convex function $f_{\mathrm{asc}} \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ with unique global minimizer $x^* = 0$,*
   $$
   f_{\mathrm{asc}}(x) := \frac{M}{6}\max(x + 1, 0)^3 - \frac{M}{2}(x + 1) + \frac{M}{3},
   \tag{3.1}
   $$
   *initialized at $x_0 = -1$ ($g_0 = -\frac{M}{2}$, $H_0 = 0$) satisfies $f_{\mathrm{asc}}(x_1) - f_{\mathrm{asc}}(x_0) = \frac{1 - 3\gamma}{6\gamma^{3/2}} M > 0$ for `CRN` and $\frac{1 - 6\beta}{6(2\beta)^{3/2}} M > 0$ for `GRN`. For nonconvex `CRN` and every $\gamma \in (0, \frac{2}{3})$, $f_{\mathrm{nc}}(x) := -\frac{\gamma M}{4} x^2 + \frac{M}{6} x^3 \in C^{2,1}_M(\mathbb{R})$ from $x_0 = 0$ yields $x_1 = 1$ and $f_{\mathrm{nc}}(1) - f_{\mathrm{nc}}(0) = \frac{2 - 3\gamma}{12} M > 0$.*

*(b) **(Exact Period-2 Orbit Thresholds in All Hilbert Spaces).** On convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$, a nontrivial period-2 orbit ($x_0 \neq x_1$, $x_2 = x_0$) exists:*
- *for `CRN` ($M_k = \gamma M$) **if and only if** $\gamma \le \frac{1}{4}$;*
- *for `GRN` ($H_{\mathrm{reg}} = \beta M$) **if and only if** $\beta \le \frac{1}{8}$.*

*Specifically, on the globally convex tent-Hessian function $f_{\mathrm{tent}} \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ with unique global minimizer $x^* = 0$ defined by $f_{\mathrm{tent}}(0) = f'_{\mathrm{tent}}(0) = 0$ and*
$$
f''_{\mathrm{tent}}(x) := M \max(0, 1 - |x|),
\tag{3.2}
$$
*both `CRN` at $\gamma = \frac{1}{4}$ and `GRN` at $\beta = \frac{1}{8}$ enter the exact period-2 orbit $x_0 = 1 \leftrightarrow x_1 = -1$; and for every $\gamma \in (0, \frac{1}{4})$ (respectively $\beta \in (0, \frac{1}{8})$), every initialization in the nonempty open interval $\big(1, \gamma^{-1/2} - 1\big)$ (respectively $\big(1, (2\beta)^{-1/2} - 1\big)$) generates an exact period-2 orbit $x_0 \leftrightarrow x_0 - \gamma^{-1/2}$ (respectively $x_0 \leftrightarrow x_0 - (2\beta)^{-1/2}$).*

*(c) **(Exact 1D Global Convergence Throughout the Non-Monotone Gaps $\gamma \in (\frac{1}{4}, \frac{1}{3})$ and $\beta \in (\frac{1}{8}, \frac{1}{6})$).** On every convex $f \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ admitting a minimizer $x^*$, every iterate of `CRN` ($\gamma > 0$) and `GRN` ($\beta > 0$) satisfies the sharp one-step overshoot bounds*
$$
x_{k+1} - x^* \in \left[-\max\!\left(0, \frac{1}{\sqrt{\gamma}} - 1\right)(x_k - x^*), \; x_k - x^*\right] \quad (\text{CRN}),
\tag{3.3}
$$
$$
x_{k+1} - x^* \in \left[-\max\!\left(0, \frac{1}{\sqrt{2\beta}} - 1\right)(x_k - x^*), \; x_k - x^*\right] \quad (\text{GRN})
\tag{3.4}
$$
*(for $x_k \ge x^*$, and symmetrically for $x_k \le x^*$). In particular: (i) for $\gamma \ge 1$ (`CRN`) and $\beta \ge \frac{1}{2}$ (`GRN`), neither method ever overshoots $x^*$; (ii) for every $\gamma > \frac{1}{4}$ (`CRN`) and every $\beta > \frac{1}{8}$ (`GRN`) — strictly below the monotone function-descent boundaries $\frac{1}{3}$ and $\frac{1}{6}$ — the distance $|x_k - x^*|$ strictly decreases at every non-stationary step and $f(x_k) \to f^*$, $g(x_k) \to 0$ globally (with $x_k \to x^*$ whenever $x^*$ is unique).*

*(d) **(Open-Basin Exponential Divergence on Globally Convex $\mathcal{F}_{0, M}^{(2)}(\mathbb{R})$).** Let $\rho_T \approx 1.839287$ be the unique real root of the tribonacci cubic $\rho^3 - \rho^2 - \rho - 1 = 0$, and set $\gamma_T := \frac{\rho_T - 1}{2(\rho_T + 1)(\rho_T^2 + 1)} \approx 0.033721$. For a prescribed growth factor $\rho > 1$, a scaling-invariant $H(x_k) = 0$ alternating geometric orbit $x_k = (-1)^k \rho^k$ is $\mathcal{F}_{0, M}^{(2)}(\mathbb{R})$-realizable iff $\gamma \le \frac{\rho - 1}{2(\rho + 1)(\rho^2 + 1)}$ (`CRN`) and $\beta \le \frac{\rho - 1}{4(\rho + 1)(\rho^2 + 1)}$ (`GRN`); hence there exists some $\rho > 1$ admitting such an orbit iff $\gamma \le \gamma_T$ (`CRN`) and $\beta \le \gamma_T / 2$ (`GRN`). Moreover, for every $\gamma \in (0, \frac{2}{135}]$ (`CRN`, e.g., $\gamma = \frac{1}{72}$) and $\beta \in (0, \frac{1}{135}]$ (`GRN`, e.g., $\beta = \frac{1}{144}$), there exists an explicit globally convex piecewise-cubic function $f_{\mathrm{div}} \in \mathcal{F}_{0, 1}^{(2)}(\mathbb{R})$ with unique global minimizer $x^* = 0$ on which **every** initialization $x_0$ in the open interval $\big(\frac{4}{5}, \frac{6}{5}\big)$ generates the exact exponentially diverging trajectory*
$$
x_k = (-1)^k \cdot 2^k + (x_0 - 1), \qquad |x_k| \ge 2^k - \frac{1}{5} \to \infty \qquad (\forall k \ge 0).
\tag{3.5}
$$

### Proof of Theorem 2

#### Proof of Part (a)
Let $s = x_{k+1} - x_k$ and $r = \|s\|$.
- **Convex `CRN`:** Using $g_k = -H_k s - \frac{\gamma M}{2} r s$ in the cubic upper bound $f(x_{k+1}) - f(x_k) \le \langle g_k, s \rangle + \frac{1}{2}\langle H_k s, s \rangle + \frac{M}{6} r^3$ gives
  $$
  f(x_{k+1}) - f(x_k) \le -\frac{1}{2}\langle H_k s, s \rangle - \frac{\gamma M}{2} r^3 + \frac{M}{6} r^3 = -\frac{1}{2}\langle H_k s, s \rangle - \frac{3\gamma - 1}{6} M r^3 \le 0
  $$
  whenever $H_k \succeq 0$ and $\gamma \ge \frac{1}{3}$.
- **Convex `GRN`:** Since $g_k = -(H_k + \lambda_k I) s$ and $H_k \succeq 0$, $\|g_k\|^2 = \|H_k s\|^2 + 2\lambda_k \langle H_k s, s \rangle + \lambda_k^2 r^2 \ge \lambda_k^2 r^2$, so $\|g_k\| \ge \lambda_k r$. Squaring $\lambda_k = \sqrt{\beta M \|g_k\|}$ yields $\lambda_k^2 = \beta M \|g_k\| \ge \beta M \lambda_k r$, hence
  $$
  \lambda_k \ge \beta M r.
  \tag{3.6}
  $$
  Therefore,
  $$
  f(x_{k+1}) - f(x_k) \le -\frac{1}{2}\langle H_k s, s \rangle - \lambda_k r^2 + \frac{M}{6} r^3 \le -\frac{1}{2}\langle H_k s, s \rangle - \left(\beta - \frac{1}{6}\right) M r^3 \le 0
  $$
  whenever $\beta \ge \frac{1}{6}$.
- **Nonconvex `CRN`:** Substituting $H_k s = -g_k - \frac{\gamma M}{2} r s$ gives $\langle g_k, s \rangle + \frac{1}{2}\langle H_k s, s \rangle = \frac{1}{2}\langle g_k, s \rangle - \frac{\gamma M}{4} r^3$. Since $\langle g_k, s \rangle \le 0$ by (1.5),
  $$
  f(x_{k+1}) - f(x_k) \le \frac{1}{2}\langle g_k, s \rangle - \frac{3\gamma - 2}{12} M r^3 \le 0
  $$
  whenever $\gamma \ge \frac{2}{3}$.
- **Sharpness witnesses:** For $f_{\mathrm{asc}}$ in (3.1), $f''_{\mathrm{asc}}(x) = M \max(x + 1, 0) \ge 0$ is continuous and $M$-Lipschitz globally, $f'_{\mathrm{asc}}(x) = \frac{M}{2}\max(x+1, 0)^2 - \frac{M}{2}$ vanishes uniquely at $x^* = 0$ with $f_{\mathrm{asc}}(0) = 0$. At $x_0 = -1$: $g_0 = -\frac{M}{2}$, $H_0 = 0$. Thus `CRN` takes $r = \gamma^{-1/2}$ giving $f_{\mathrm{asc}}(x_1) - f_{\mathrm{asc}}(-1) = -\frac{M}{2} r + \frac{M}{6} r^3 = \frac{1 - 3\gamma}{6\gamma^{3/2}} M > 0$ iff $\gamma < \frac{1}{3}$; `GRN` has $\lambda_0 = \sqrt{\frac{\beta}{2}} M$, $r = (2\beta)^{-1/2}$, giving $f_{\mathrm{asc}}(x_1) - f_{\mathrm{asc}}(-1) = \frac{1 - 6\beta}{6(2\beta)^{3/2}} M > 0$ iff $\beta < \frac{1}{6}$. For nonconvex `CRN`, $f_{\mathrm{nc}}(x) = -\frac{\gamma M}{4} x^2 + \frac{M}{6} x^3$ has $f'''_{\mathrm{nc}} \equiv M$, $g_0 = 0$, $H_0 = -\frac{\gamma M}{2}$, minimizer $x_1 = 1$, and $f_{\mathrm{nc}}(1) - f_{\mathrm{nc}}(0) = \frac{2 - 3\gamma}{12} M > 0$ iff $\gamma < \frac{2}{3}$.

#### Proof of Part (b)
**Necessity (Hilbert-space tent-integral bound).** Suppose $x_0 \neq x_1$ is a period-2 orbit ($x_2 = x_0$) on $f \in \mathcal{F}_{0, M}^{(2)}(\mathcal{H})$. Set $s := x_1 - x_0$, $r := \|s\| > 0$, and define $h(t) := \frac{\langle H(x_0 + t s) s, s \rangle}{r^2} \ge 0$ for $t \in [0, 1]$, with $h_0 := h(0) \ge 0$ and $h_1 := h(1) \ge 0$. Because $f \in C^{2,1}_M(\mathcal{H})$, $h$ is $(M r)$-Lipschitz on $[0, 1]$, hence $|h_1 - h_0| \le M r$ and
$$
h(t) \le \min\!\big(h_0 + M r t, \; h_1 + M r (1 - t)\big) \qquad (\forall t \in [0, 1]).
$$
The two linear branches intersect at $t^* := \frac{1}{2} + \frac{h_1 - h_0}{2 M r} \in [0, 1]$ with height $h^* := \frac{h_0 + h_1 + M r}{2}$. Integrating the two trapezoids over $[0, t^*]$ and $[t^*, 1]$ yields the exact tent-integral upper bound
$$
\frac{\langle g(x_1) - g(x_0), s \rangle}{r^2} = \int_0^1 h(t) \, dt \le \frac{h_0 + h_1}{2} + \frac{M r}{4} - \frac{(h_1 - h_0)^2}{4 M r}.
\tag{3.7}
$$
On the other hand, the period-2 step relations $s_0 = s$ and $s_1 = -s$ give:
- For `CRN`: $g_0 = -(H_0 + \frac{\gamma M}{2} r I) s$ and $g_1 = +(H_1 + \frac{\gamma M}{2} r I) s$, so $\frac{\langle g_1 - g_0, s \rangle}{r^2} = h_0 + h_1 + \gamma M r$. Combining with (3.7):
  $$
  \gamma M r \le \frac{M r}{4} - \frac{h_0 + h_1}{2} - \frac{(h_1 - h_0)^2}{4 M r} \le \frac{M r}{4} \implies \gamma \le \frac{1}{4}.
  $$
- For `GRN`: $g_0 = -(H_0 + \lambda_0 I) s$ and $g_1 = +(H_1 + \lambda_1 I) s$, with $\lambda_0, \lambda_1 \ge \beta M r$ by (3.6), so $\frac{\langle g_1 - g_0, s \rangle}{r^2} = h_0 + h_1 + \lambda_0 + \lambda_1 \ge h_0 + h_1 + 2\beta M r$. Combining with (3.7):
  $$
  2\beta M r \le \frac{M r}{4} - \frac{h_0 + h_1}{2} - \frac{(h_1 - h_0)^2}{4 M r} \le \frac{M r}{4} \implies \beta \le \frac{1}{8}.
  $$

**Sufficiency (tent-Hessian witness).** On $f_{\mathrm{tent}}$ in (3.2), $f''_{\mathrm{tent}}(x) = M\max(0, 1 - |x|)$ is globally continuous, nonnegative, and $M$-Lipschitz, so $f_{\mathrm{tent}} \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ with $f'_{\mathrm{tent}}(x) = \operatorname{sgn}(x)\frac{M}{2}$ and $f''_{\mathrm{tent}}(x) = 0$ for every $|x| \ge 1$. Hence for any $x_0 \ge 1$:
- `CRN` has step $r = \gamma^{-1/2}$; if $\gamma \le \frac{1}{4}$ and $x_0 \in [1, \gamma^{-1/2} - 1]$ (nonempty open interval for $\gamma < \frac{1}{4}$, point $\{1\}$ for $\gamma = \frac{1}{4}$), then $x_1 = x_0 - \gamma^{-1/2} \le -1$, where $g_1 = -\frac{M}{2}$ and $H_1 = 0$, yielding $x_2 = x_1 + \gamma^{-1/2} = x_0$.
- `GRN` has $\lambda_0 = \sqrt{\frac{\beta}{2}} M$ and step $r = (2\beta)^{-1/2}$, yielding the exact period-2 cycle $x_0 \leftrightarrow x_0 - (2\beta)^{-1/2}$ for every $x_0 \in [1, (2\beta)^{-1/2} - 1]$ whenever $\beta \le \frac{1}{8}$.

#### Proof of Part (c)
Without loss of generality set $x^* = 0$ and suppose $x_k > 0$. If $g_k = 0$, then $x_k$ is already a minimizer and $x_{k+1} = x_k$. Assume $g_k > 0$. Since $H_k \ge 0$, both `CRN` and `GRN` move left: $x_{k+1} = x_k - r$ with $r > 0$. Because $f''(t) \le H_k + M(x_k - t)$ on $[0, x_k]$,
$$
g_k = \int_0^{x_k} f''(t) \, dt \le H_k x_k + \frac{M}{2} x_k^2.
\tag{3.8}
$$
- For `CRN`, $H_k r + \frac{\gamma M}{2} r^2 = g_k \le H_k x_k + \frac{M}{2} x_k^2$. If $\gamma \ge 1$, then $H_k r + \frac{M}{2} r^2 \le H_k x_k + \frac{M}{2} x_k^2$ implies $r \le x_k$, so $x_{k+1} \in [0, x_k)$. If $\gamma \in (0, 1)$, set $u := r / x_k$ and $\alpha := H_k / (M x_k) \ge 0$; then $\alpha u + \frac{\gamma}{2} u^2 \le \alpha + \frac{1}{2}$. At $u_0 := \gamma^{-1/2} > 1$, $\alpha u_0 + \frac{\gamma}{2} u_0^2 = \alpha u_0 + \frac{1}{2} \ge \alpha + \frac{1}{2}$, so by strict monotonicity of $u \mapsto \alpha u + \frac{\gamma}{2} u^2$ on $u > 0$, we obtain $r \le \gamma^{-1/2} x_k$, yielding (3.3).
- For `GRN`, $g_k = (H_k + \lambda_k) r$ and $\lambda_k \ge \beta M r$ by (3.6), hence $H_k r + \beta M r^2 \le g_k \le H_k x_k + \frac{M}{2} x_k^2$. Replacing $\gamma$ by $2\beta$ immediately yields $r \le \max(1, (2\beta)^{-1/2}) x_k$, giving (3.4).

Now suppose $\gamma > \frac{1}{4}$ (respectively $\beta > \frac{1}{8}$) and set $q := \max(0, \gamma^{-1/2} - 1) \in [0, 1)$ (respectively $\max(0, (2\beta)^{-1/2} - 1) \in [0, 1)$). At every step with $g_k \neq 0$, either $x_{k+1}$ does not cross $x^*$ (so $|x_{k+1} - x^*| = |x_k - x^*| - r_k < |x_k - x^*|$) or $x_{k+1}$ crosses $x^*$ (so $|x_{k+1} - x^*| \le q |x_k - x^*|$). Hence $|x_k - x^*|$ is non-increasing and converges to some $d \ge 0$. If sign flips occur infinitely often, $|x_k - x^*| \le q^{m_k}|x_0 - x^*| \to 0$, so $x_k \to x^*$. Otherwise, $x_k$ eventually stays on one side of $x^*$ and converges monotonically to some limit $\bar{x}$, forcing $r_k \to 0$; by continuity of $H$ and $g$, $g(\bar{x}) = \lim_k (H_k r_k + \frac{\gamma M}{2} r_k^2) = 0$ (and similarly for `GRN`), so $\bar{x}$ is a global minimizer ($f(\bar{x}) = f^*$, $g(\bar{x}) = 0$, and $\bar{x} = x^*$ whenever $x^*$ is unique).

#### Proof of Part (d)
For a scaling-invariant alternating orbit $x_k = (-1)^k \rho^k$ ($\rho > 1$) with $H(x_k) = 0$ on $f \in \mathcal{F}_{0, 1}^{(2)}(\mathbb{R})$, step length is $r_k = (\rho + 1)\rho^k$, requiring $g(x_k) = (-1)^k \frac{\gamma}{2}(\rho + 1)^2 \rho^{2k}$ for `CRN` (and $\beta = \gamma/2$ for `GRN`). Between consecutive same-side visits $x_k$ and $x_{k+2}$ (distance $(\rho^2 - 1)\rho^k$), the tent-integral upper bound (3.7) with $h_0 = h_1 = 0$ is $\frac{1}{4}(\rho^2 - 1)^2 \rho^{2k}$, so realizability requires
$$
\frac{\gamma}{2}(\rho + 1)^2 (\rho^4 - 1) \le \frac{1}{4}(\rho^2 - 1)^2 \iff \gamma \le \frac{\rho - 1}{2(\rho + 1)(\rho^2 + 1)},
\tag{3.9}
$$
and on the central interval $[x_1, x_0] = [-\rho, 1]$ (length $\rho + 1$, required gradient jump $g(x_0) - g(x_1) = \frac{\gamma}{2}(\rho + 1)^2(1 + \rho^2)$) requires $\frac{\gamma}{2}(\rho + 1)^2(1 + \rho^2) \le \frac{1}{4}(\rho + 1)^2 \iff \gamma \le \frac{1}{2(1 + \rho^2)}$, which is strictly weaker than (3.9) for all $\rho > 1$. Conversely, whenever (3.9) holds, sufficiency follows explicitly by placing a scaled symmetric tent $H(x) := s_I \min(x - a, b - x)$ on each consecutive-orbit-point interval $I = [a, b]$ — namely every positive-side interval $[x_{2m}, x_{2m+2}]$, every negative-side interval $[x_{2m+3}, x_{2m+1}]$, and the central interval $[x_1, x_0] = [-\rho, 1]$ — choosing the slope $s_I := \frac{4\Delta g_I}{(b - a)^2} \in (0, 1]$ so the tent area equals the exact required gradient increment $\Delta g_I$. Condition (3.9) guarantees $s_I \le 1$ on every interval, so $H$ is continuous, nonnegative, $1$-Lipschitz, vanishes at every $x_k$, and integrates from $g(x_0) = \frac{\gamma}{2}(\rho + 1)^2$ to the exact required gradients at every $x_k$. Differentiating $\frac{\rho - 1}{(\rho + 1)(\rho^2 + 1)}$ gives numerator $-2(\rho^3 - \rho^2 - \rho - 1)$, uniquely maximized over $\rho > 1$ at the tribonacci root $\rho_T \approx 1.839287$.

For the explicit open-basin construction at $\rho = 2$ with plateau half-width $\epsilon = \frac{1}{5}$ and any $\gamma \in (0, \frac{2}{135}]$ (e.g., $\gamma = \frac{1}{72}$, and $\beta = \gamma/2 = \frac{1}{144}$ for `GRN`), define the piecewise-linear continuous nonnegative $1$-Lipschitz second derivative $H_{\mathrm{div}} : \mathbb{R} \to [0, \infty)$ as follows:
- **Flat zero plateaus** $P_k := [(-1)^k 2^k - \frac{1}{5} \cdot 2^k, \; (-1)^k 2^k + \frac{1}{5} \cdot 2^k]$ for all $k \ge 0$, where $H_{\mathrm{div}}(x) \equiv 0$.
  Notice the positive-side plateaus are $P_{2m} = [\frac{4}{5} \cdot 4^m, \frac{6}{5} \cdot 4^m]$ ($m \ge 0$), separated by gaps $I_m^+ := [\frac{6}{5} \cdot 4^m, \frac{16}{5} \cdot 4^m]$ of length $L_m^+ = 2 \cdot 4^m$; the negative-side plateaus are $P_{2m+1} = [-\frac{12}{5} \cdot 4^m, -\frac{8}{5} \cdot 4^m]$ ($m \ge 0$), separated by gaps $I_m^- := [-\frac{32}{5} \cdot 4^m, -\frac{12}{5} \cdot 4^m]$ of length $L_m^- = 4 \cdot 4^m$; and the central gap between $P_1$ and $P_0$ is $I_{\mathrm{mid}} := [-\frac{8}{5}, \frac{4}{5}]$ containing $x^* = 0$.
- **Scaled tent profiles on each gap:** On any gap $[a, b]$ of length $L = b - a$, a symmetric tent $H(x) = s \cdot \min(x - a, b - x)$ with slope $s \in [0, 1]$ is continuous, nonnegative, $s$-Lipschitz ($\le 1$), vanishes at $a$ and $b$, and integrates to $\frac{s}{4} L^2$.
  - On $I_m^+$ ($L_m^+ = 2 \cdot 4^m$): required gradient jump is $G_{2m+2} - G_{2m} = \frac{\gamma}{2} \cdot 9 \cdot (16 - 1) \cdot 16^m = \frac{135\gamma}{2} \cdot 16^m$, while max tent integral is $\frac{1}{4}(2 \cdot 4^m)^2 = 16^m$, so slope $s_+ = \frac{135\gamma}{2} \le 1$ (at $\gamma = \frac{1}{72}$, $s_+ = \frac{15}{16} \in (0, 1)$).
  - On $I_m^-$ ($L_m^- = 4 \cdot 4^m$): left-to-right gradient jump is $G_{2m+1} - G_{2m+3} = \frac{\gamma}{2} \cdot 9 \cdot (64 - 4) \cdot 16^m = 270\gamma \cdot 16^m$, while max tent integral is $\frac{1}{4}(4 \cdot 4^m)^2 = 4 \cdot 16^m$, giving the exact same slope $s_- = \frac{270\gamma}{4} = \frac{135\gamma}{2} \le 1$.
  - On $[0, \frac{4}{5}]$: required gradient jump is $G_0 = \frac{9\gamma}{2}$; using $H_{\mathrm{div}}(x) = s_0^+ (\frac{4}{5} - x)$ on $[0, \frac{4}{5}]$ gives integral $\frac{s_0^+}{2}\cdot\frac{16}{25} = \frac{8}{25} s_0^+$, requiring $s_0^+ = \frac{225\gamma}{16} \le \frac{5}{24} < 1$ for all $\gamma \in (0, \frac{2}{135}]$ (at $\gamma = \frac{1}{72}$, $s_0^+ = \frac{25}{128}$) and $H_{\mathrm{div}}(0) = \frac{4}{5} s_0^+ = \frac{45\gamma}{4} > 0$ (at $\gamma = \frac{1}{72}$, $H_{\mathrm{div}}(0) = \frac{5}{32}$).
  - On $[-\frac{8}{5}, 0]$: for any $\gamma \in (0, \frac{2}{135}]$, define the 2-segment piecewise-linear hat with knot at $-\frac{4}{5}$ and heights $H_{\mathrm{div}}(-\frac{8}{5}) = 0$, $H_{\mathrm{div}}(-\frac{4}{5}) = \frac{135\gamma}{8}$, and $H_{\mathrm{div}}(0) = \frac{45\gamma}{4}$ (a linear $72\gamma$-scaling of the $\gamma = \frac{1}{72}$ profile with peak $\frac{15}{64}$ and origin height $\frac{5}{32}$). Its slopes are $\frac{675\gamma}{32} \in (0, \frac{5}{16}] \subset (0, 1]$ on $[-\frac{8}{5}, -\frac{4}{5}]$ and $-\frac{225\gamma}{32} \in [-\frac{5}{48}, 0) \subset [-1, 0)$ on $[-\frac{4}{5}, 0]$, and its exact integral is $\frac{1}{2}\cdot\frac{4}{5}\cdot\frac{135\gamma}{8} + \frac{1}{2}\cdot\frac{4}{5}\cdot(\frac{135\gamma}{8} + \frac{45\gamma}{4}) = \frac{27\gamma}{4} + \frac{45\gamma}{4} = 18\gamma = -G_1$ (matching the left-to-right gradient jump $g_{\mathrm{div}}(0) - G_1 = -G_1$).

Because $H_{\mathrm{div}}(0) = \frac{45\gamma}{4} > 0$, $H_{\mathrm{div}} \ge 0$ everywhere, and $g_{\mathrm{div}}(0) = 0$, $x^* = 0$ is the **unique** global minimizer of $f_{\mathrm{div}}(x) := \int_0^x g_{\mathrm{div}}(t)\,dt \in \mathcal{F}_{0, 1}^{(2)}(\mathbb{R})$. Now let $x_0 \in (\frac{4}{5}, \frac{6}{5}) = \operatorname{int}(P_0)$ and write $\delta := x_0 - 1 \in (-\frac{1}{5}, \frac{1}{5})$. By induction on $k \ge 0$: if $x_k = (-1)^k 2^k + \delta$, then $|\delta| < \frac{1}{5} \le \frac{1}{5}\cdot 2^k$, so $x_k \in \operatorname{int}(P_k)$, where $H_{\mathrm{div}}(x_k) = 0$ and $g_{\mathrm{div}}(x_k) = (-1)^k \frac{\gamma}{2} (3 \cdot 2^k)^2$. Both `CRN` (at $\gamma$) and `GRN` (at $\beta = \gamma/2$) take step $(-1)^{k+1} \cdot 3 \cdot 2^k$, producing
$$
x_{k+1} = (-1)^k 2^k + \delta + (-1)^{k+1} \cdot 3 \cdot 2^k = (-1)^{k+1} 2^{k+1} + \delta,
$$
completing the induction and proving (3.5). $\square$

---

## 4. Theorem 3: Exact Rational 1-Step Contraction Curves on $\mathcal{F}_{\mu, M}^{(2)}(\mathbb{R})$ and Expanded Hilbert-Space Contraction Basins

For $\mu$-strongly convex $M$-Hessian-Lipschitz functions $f \in \mathcal{F}_{\mu, M}^{(2)}(\mathcal{H})$, define the dimensionless scale parameter
$$
\tau := \frac{M \|g_k\|}{\mu^2} > 0.
\tag{4.1}
$$
Mishchenko (*SIOPT* 2023, Theorem 2.7; `arXiv:2112.02089v3`, Theorem 2) proved that canonical `GRN` ($\beta = \frac{1}{2}$) satisfies $\|g_{k+1}\| \le \frac{M}{2\mu^2}\|g_k\|^2 + \frac{1}{\mu}\sqrt{\frac{M}{2}}\|g_k\|^{3/2}$, stating local convergence for $\tau < \frac{1}{2}$ (while the displayed inequality itself stays strictly contractive $\frac{\tau}{2} + \sqrt{\frac{\tau}{2}} < 1$ on $\tau < 3 - \sqrt{5} \approx 0.7639$). Rubbens et al. (`arXiv:2506.22764v1`, Section 5.6 and Fig. 14) numerically plotted 1-step univariate PEP curves for `CRN` and `GRN` across varying $\mu$ (while Fig. 7 varies the iteration count at fixed $\mu = 0.1$) without deriving analytical formulas or multivariate basins. Theorem 3 derives the **exact closed-form rational parametrizations** of both 1-step PEP curves across all $\tau \in (0, \infty)$ and establishes universal Hilbert-space strict gradient contraction basins up to $\tau < 8 + 6\sqrt{2} \approx 16.4853$ (`CRN`, $4.12\times$ wider than the quadratic bound $\tau < 4$) and $\tau < \frac{2}{(\sqrt{\varphi} - 1)^2} \approx 27.0290$ (`GRN`, $54.06\times$ wider than Mishchenko's stated $\tau < \frac{1}{2}$ region and $35.38\times$ wider than the full strict-contraction region $\tau < 3 - \sqrt{5}$ of his displayed inequality).

**Theorem 3 (Exact 1-Step PEP Contraction Curves and Hilbert-Space Basins on $\mathcal{F}_{\mu, M}^{(2)}$).**
*Let $\mu > 0$, $M > 0$, and consider canonical `CRN` ($\gamma = 1$) and canonical `GRN` ($\beta = \frac{1}{2}$).*

*(a) **(Exact Zero-Gap Rational Parametric 1-Step PEP Curves on $\mathcal{F}_{\mu, M}^{(2)}(\mathbb{R})$).** Define*
$$
\rho_{\mathrm{CRN}}^*(\tau) := \sup_{f \in \mathcal{F}_{\mu, M}^{(2)}(\mathbb{R}), \, \frac{M|g_k|}{\mu^2} = \tau} \frac{|g_{k+1}^{\mathrm{CRN}}|}{|g_k|},
\qquad
\rho_{\mathrm{GRN}}^*(\tau) := \sup_{f \in \mathcal{F}_{\mu, M}^{(2)}(\mathbb{R}), \, \frac{M|g_k|}{\mu^2} = \tau} \frac{|g_{k+1}^{\mathrm{GRN}}|}{|g_k|}.
$$
1. ***`CRN` Exact Curve:** For every $\tau > 0$, let $v \in (0, 1)$ be the unique root of the strictly decreasing bijection*
   $$
   \tau_{\mathrm{CRN}}(v) := \frac{(1 - v^2)(2 - v)^2}{2 v^2}.
   \tag{4.2}
   $$
   *Then*
   $$
   \rho_{\mathrm{CRN}}^*(\tau) = \frac{2(1 - v)(2 - v^2)}{(1 + v)(2 - v)^2} < 1 \qquad (\forall \tau > 0),
   \tag{4.3}
   $$
   *attained with zero gap by the globally $\mu$-strongly convex $C^{2,1}_M(\mathbb{R})$ piecewise-cubic witness with $f''(x) = \max\big(\mu, h^* - M|x|\big)$ at $x_k = 0$ and worst-case local curvature $h^*(v) = (2 - v)\mu \in (\mu, 2\mu)$ (always strictly below $2\mu$). Exact asymptotics:*
   $$
   \rho_{\mathrm{CRN}}^*(\tau) = \tau - 3\tau^2 + O(\tau^3) \quad (\tau \to 0^+),
   \qquad
   \rho_{\mathrm{CRN}}^*(\tau) = 1 - \sqrt{\frac{2}{\tau}} + O(\tau^{-1}) \quad (\tau \to \infty).
   \tag{4.4}
   $$
2. ***`GRN` Exact Curve:** For every $\tau > 0$, let $w \in (0, 1)$ be the unique root of the strictly increasing bijection*
   $$
   \tau_{\mathrm{GRN}}(w) := \frac{2 w^2 (2 w^2 + 1)^2}{(1 - w)^2}.
   \tag{4.5}
   $$
   *Then*
   $$
   \rho_{\mathrm{GRN}}^*(\tau) = \frac{w(3 w^3 + 4 w^2 + w + 1)}{(2 w^2 + 1)^2} < 1 \qquad (\forall \tau > 0),
   \tag{4.6}
   $$
   *attained with zero gap by $f''(x) = \max\big(\mu, h^* - M|x|\big)$ at $x_k = 0$ with worst-case local curvature $h^*(w) = (1 + 2 w^2)\mu \in (\mu, 3\mu)$ (always strictly below $3\mu$). Exact asymptotics:*
   $$
   \rho_{\mathrm{GRN}}^*(\tau) = \sqrt{\frac{\tau}{2}} - 3\left(\frac{\tau}{2}\right)^{3/2} + O(\tau^2) \quad (\tau \to 0^+),
   \qquad
   \rho_{\mathrm{GRN}}^*(\tau) = 1 - \sqrt{\frac{2}{\tau}} + O(\tau^{-1}) \quad (\tau \to \infty),
   \tag{4.7}
   $$
   *strictly eliminating the $+\frac{1}{2}\tau$ second-order error term of Mishchenko (2023, Theorem 2.7).*

*(b) **(Universal Hilbert-Space Strict Gradient Contraction Basins and Convex Gradient Ceilings).** Let $\mathcal{H}$ be any real Hilbert space.*
1. *For `CRN` ($\gamma = 1$) on $\mathcal{F}_{\mu, M}^{(2)}(\mathcal{H})$, every iterate satisfies both the quadratic-asymptotic bound*
   $$
   \frac{\|g_{k+1}\|}{\|g_k\|} \le \frac{4\tau}{\big(1 + \sqrt{1 + 2\tau}\big)^2} \qquad (\text{strictly } < 1 \text{ for all } \tau < 4),
   \tag{4.8}
   $$
   *and the sharpened $H \succeq \mu I$ bound*
   $$
   \frac{\|g_{k+1}\|^2}{\|g_k\|^2} \le \begin{cases} \dfrac{\sqrt{1 + 2\tau} - 1}{4} & \text{if } \tau \le 4, \\[8pt] \dfrac{2(\sqrt{1 + 2\tau} - 1)^2}{(1 + \sqrt{1 + 2\tau})^2} & \text{if } \tau > 4, \end{cases}
   \tag{4.9}
   $$
   *guaranteeing **universal Hilbert-space strict gradient contraction $\|g_{k+1}\| < \|g_k\|$ for every $\tau < 8 + 6\sqrt{2} \approx 16.4853$** ($4.12\times$ wider than the quadratic-asymptotic bound $\tau < 4$ from (4.8)).*
2. *For `GRN` ($\beta = \frac{1}{2}$) on $\mathcal{F}_{\mu, M}^{(2)}(\mathcal{H})$, let $\lambda_k = \sqrt{\frac{M}{2}\|g_k\|}$ and $u_k := \frac{\lambda_k}{\mu + \lambda_k} \in (0, 1)$. Every iterate satisfies*
   $$
   \|g_k\|^2 - \|g_{k+1}\|^2 \ge r_k^2 (\mu + \lambda_k)^2 \big(1 - u_k^2 - u_k^4\big),
   \tag{4.10}
   $$
   *guaranteeing **universal Hilbert-space strict gradient contraction $\|g_{k+1}\| < \|g_k\|$ for every $\tau < \frac{2}{(\sqrt{\varphi} - 1)^2} \approx 27.0290$**, where $\varphi = \frac{1 + \sqrt{5}}{2}$ is the golden ratio ($54.06\times$ wider than Mishchenko's stated $\tau < \frac{1}{2}$ region and $35.38\times$ wider than the full strict-contraction region $\tau < 3 - \sqrt{5}$ of his displayed inequality).*
3. *On general convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$ ($\mu = 0$), both `CRN` ($\gamma = 1$) and `GRN` ($\beta = \frac{1}{2}$) satisfy $\|g_{k+1}\| \le \sqrt{2}\|g_k\|$ in every Hilbert space $\mathcal{H}$, and the sharp monotone bound $0 \le g_{k+1}/g_k \le 1$ in $\mathcal{H} = \mathbb{R}$ whenever $g_k \ne 0$ (with $g_{k+1} = 0$ when $g_k = 0$).*

### Proof of Theorem 3

#### Proof of Part (a)
By rescaling $x \mapsto \frac{M}{\mu}(x - x_k)$ and $f \mapsto \frac{M^2}{\mu^3} f$, normalize $\mu = 1$, $M = 1$, $x_k = 0$, $g_k = \tau > 0$, $h := H_k \ge 1$. For either method with effective regularization $\lambda \in \{\frac{1}{2} r, \sqrt{\tau/2}\}$, the step is $s = -r < 0$ where $(h + \lambda) r = \tau$, and (1.2) yields
$$
g_1 = \lambda r - \int_0^1 \big(H(-t r) - h\big) r \, dt.
\tag{4.11}
$$
Because $H(-t r) \le h + t r$ globally and $\lambda \ge \frac{1}{2} r$ (for `CRN`, $\lambda = \frac{1}{2} r$; for `GRN`, $\lambda \ge \frac{1}{2} r$ by (3.6)), we have $g_1 \ge \lambda r - \frac{1}{2} r^2 \ge 0$ ALWAYS. To maximize $g_1 \ge 0$, we minimize $H(-t r)$ subject to $H(-t r) \ge 1$ and $H(-t r) \ge h - t r$, which is achieved pointwise with equality by the globally $1$-strongly convex $1$-Hessian-Lipschitz function $H_*(x) := \max(1, h - |x|)$! Setting $d := h - 1 \ge 0$:
- If $d \ge r$: $\int_0^1 (h - H_*(-tr)) dt = \frac{1}{2} r$, so $g_1^{\max}(h) = \lambda r + \frac{1}{2} r^2$.
- If $0 \le d \le r$: $\int_0^1 (h - H_*(-tr)) dt = \int_0^{d/r} t r \, dt + \int_{d/r}^1 d \, dt = d - \frac{d^2}{2 r}$, so
  $$
  g_1^{\max}(h) = \lambda r + d r - \frac{d^2}{2} = (\lambda + h - 1) r - \frac{(h - 1)^2}{2} = \tau - r - \frac{(h - 1)^2}{2}.
  \tag{4.12}
  $$
Notice $g_1^{\max}(h)$ is continuous and $C^1$ across $d = r$. On $d \ge r$, $r(h)$ is strictly decreasing in $h$, so $g_1^{\max}(h) = \lambda r + \frac{1}{2} r^2$ is strictly decreasing in $h$ (for both `CRN` where $\lambda = r/2$ and `GRN` where $\lambda = \sqrt{\tau/2}$ is constant in $h$). Thus the global maximum over $h \ge 1$ lies strictly in the interior $1 < h < 1 + r$ (since at $h = 1$, $\frac{dg_1^{\max}}{dh}\big|_{h=1} = -r'(1) > 0$, while at $h = 1 + r$, $\frac{dg_1^{\max}}{dh} < 0$).

- **`CRN` ($\lambda = r/2$, $h r + \frac{1}{2} r^2 = \tau$):** Implicit differentiation gives $r'(h) = -\frac{r}{h + r}$, so the interior stationarity condition $\frac{dg_1^{\max}}{dh} = \frac{r}{h + r} - (h - 1) = 0$ becomes $(h - 1)(h + r) = r$, i.e. $h^2 + (r - 1) h - 2 r = 0$. Its unique root $h > 1$ is $h = \frac{1 - r + \sqrt{r^2 + 6 r + 1}}{2}$. Notice that $r^2 + 6 r + 1 = (r + 3)^2 - 8$; rationalizing via $r + 3 + \sqrt{r^2 + 6 r + 1} = \frac{4}{v}$ and $r + 3 - \sqrt{r^2 + 6 r + 1} = 2 v$ for $v \in (0, 1)$ gives
  $$
  r(v) = \frac{(1 - v)(2 - v)}{v}, \qquad h(v) = 2 - v \in (1, 2), \qquad \tau(v) = h r + \frac{1}{2} r^2 = \frac{(1 - v^2)(2 - v)^2}{2 v^2},
  $$
  with $h(v) - 1 = 1 - v < r(v)$ for all $v \in (0, 1)$ since $\frac{2 - v}{v} > 1$. Moreover, $\tau'(v) = -\frac{(2 - v)(2 - v^3)}{v^3} < 0$ on $(0, 1)$, so $v \mapsto \tau(v)$ is a strictly decreasing bijection $(0, 1) \to (0, \infty)$ (confirming uniqueness of the stationary point!). Substituting into (4.12) yields
  $$
  g_1^{\max}(v) = \frac{(1 - v)^2(2 - v^2)}{v^2}, \qquad \rho_{\mathrm{CRN}}^*(v) = \frac{g_1^{\max}(v)}{\tau(v)} = \frac{2(1 - v)(2 - v^2)}{(1 + v)(2 - v)^2}.
  $$
  Since $(1 + v)(2 - v)^2 - 2(1 - v)(2 - v^2) = (4 - 3 v^2 + v^3) - (4 - 4 v - 2 v^2 + 2 v^3) = v(4 - v - v^2) > 0$ on $(0, 1)$, we have $\rho_{\mathrm{CRN}}^*(\tau) < 1$ for all $\tau > 0$. Setting $v = 1 - \epsilon$ ($\epsilon \to 0^+$) gives $\tau = \epsilon + \frac{7}{2}\epsilon^2 + O(\epsilon^3)$ and $\rho_{\mathrm{CRN}}^* = \epsilon + \frac{1}{2}\epsilon^2 + O(\epsilon^3)$, hence $\rho_{\mathrm{CRN}}^*(\tau) = \tau - 3\tau^2 + O(\tau^3)$; setting $v \to 0^+$ gives $\tau = \frac{2}{v^2}(1 - v + O(v^2))$ and $1 - \rho_{\mathrm{CRN}}^* = v + O(v^2) = \sqrt{2/\tau} + O(\tau^{-1})$.

- **`GRN` ($\lambda = \sqrt{\tau/2}$, $r = \tau/(h + \lambda)$):** Differentiating (4.12) gives $\frac{dg_1^{\max}}{dh} = \frac{\tau}{(h + \lambda)^2} - (h - 1) = 0$, i.e. $(h - 1)(h + \lambda)^2 = 2\lambda^2$. Setting $h - 1 = 2 w^2$ ($w > 0$) gives $\sqrt{2}\, w (2 w^2 + 1 + \lambda) = \sqrt{2}\, \lambda$, which solves linearly for $\lambda$:
  $$
  \lambda(w) = \frac{w(2 w^2 + 1)}{1 - w} \qquad (w \in (0, 1)).
  $$
  Hence $\tau(w) = 2\lambda(w)^2 = \frac{2 w^2(2 w^2 + 1)^2}{(1 - w)^2}$ is strictly increasing from $0$ to $\infty$ on $(0, 1)$ (uniqueness of the interior maximum!), $h(w) = 1 + 2 w^2 \in (1, 3)$, $h(w) + \lambda(w) = \frac{2 w^2 + 1}{1 - w}$, and $r(w) = \frac{2 w^2(2 w^2 + 1)}{1 - w} > 2 w^2 = h(w) - 1$. Substituting into (4.12) yields
  $$
  \rho_{\mathrm{GRN}}^*(w) = 1 - \frac{1 - w}{2 w^2 + 1} - \frac{w^2(1 - w)^2}{(2 w^2 + 1)^2} = \frac{w(3 w^3 + 4 w^2 + w + 1)}{(2 w^2 + 1)^2},
  $$
  with exact complement $1 - \rho_{\mathrm{GRN}}^*(w) = \frac{(1 - w)(1 + 3 w^2 - w^3)}{(2 w^2 + 1)^2} > 0$ for all $w \in (0, 1)$. Writing $s := \sqrt{\tau/2} = \frac{w(2 w^2 + 1)}{1 - w} = w + w^2 + 3 w^3 + O(w^4)$ gives $w = s - s^2 - s^3 + O(s^4)$, whence $\rho_{\mathrm{GRN}}^* = w + w^2 + 0\cdot w^3 - \dots = s - 3 s^3 + O(s^4)$ as $s \to 0^+$, and as $w = 1 - \delta \to 1^-$, $\tau \sim \frac{18}{\delta^2}$ and $1 - \rho_{\mathrm{GRN}}^* \sim \frac{\delta}{3} \sim \sqrt{2/\tau}$.

#### Proof of Part (b)
Let $v := \int_0^1 (H(x_k + t s_k) - H_k) s_k \, dt \in \mathcal{H}$, $r := \|s_k\| > 0$, $h := \frac{\langle H_k s_k, s_k \rangle}{r^2} \ge \mu$. By (1.1) and $H(x_k + t s_k) \succeq \mu I$:
$$
\|v\| \le \frac{M}{2} r^2, \qquad \langle v, s_k \rangle = \int_0^1 \langle H(x_k + t s_k) s_k, s_k \rangle dt - \langle H_k s_k, s_k \rangle \ge -(h - \mu) r^2.
\tag{4.13}
$$
1. **Hilbert-space `CRN` ($\gamma = 1$):** From $g_k = -(H_k + \frac{M}{2} r I) s_k$ and $H_k \succeq \mu I$, $\|g_k\| \ge (\mu + \frac{M}{2} r) r$, so $u := \frac{M}{2} r \le \frac{\mu}{2}(\sqrt{1 + 2\tau} - 1) = \frac{\mu\tau}{1 + \sqrt{1 + 2\tau}}$. First, $g_{k+1} = -u s_k + v$ gives $\|g_{k+1}\| \le u r + \frac{M}{2} r^2 = M r^2 = \frac{4 u^2}{M} \le \frac{4\tau}{(1 + \sqrt{1 + 2\tau})^2}\|g_k\|$, proving (4.8) (which is $< 1 \iff 4\tau < (1 + \sqrt{1 + 2\tau})^2 \iff \tau < 4$). Second, expanding $\|g_{k+1}\|^2 = u^2 r^2 - 2 u \langle v, s_k \rangle + \|v\|^2$ via (4.13) gives
   $$
   \|g_{k+1}\|^2 \le 2 u^2 r^2 + 2 u (h - \mu) r^2 = 2 u (h - \mu + u) r^2.
   \tag{4.14}
   $$
   Meanwhile, $\|g_k\|^2 = \|H_k s_k\|^2 + 2 u h r^2 + u^2 r^2 \ge (h + u)^2 r^2$ (by Cauchy–Schwarz $\|H_k s_k\| r \ge \langle H_k s_k, s_k \rangle = h r^2$). Set $w := h - \mu + u \ge u$; then
   $$
   \frac{\|g_{k+1}\|^2}{\|g_k\|^2} \le \frac{2 u w}{(\mu + w)^2}.
   $$
   The function $w \mapsto \frac{w}{(\mu + w)^2}$ increases on $(0, \mu]$ (peak $\frac{1}{4\mu}$ at $w = \mu$) and decreases on $[\mu, \infty)$. If $\tau \le 4$ then $u \le \mu$, so the maximum over $w \ge u$ is $\frac{u}{2\mu} \le \frac{\sqrt{1 + 2\tau} - 1}{4}$; if $\tau > 4$, the maximum is bounded by its value at $w = \max(u, \mu)$, which is increasing in $u$ and hence bounded at $u_{\max} = \frac{\mu}{2}(\sqrt{1 + 2\tau} - 1)$ by $\frac{2 u_{\max}^2}{(\mu + u_{\max})^2} = \frac{2(\sqrt{1 + 2\tau} - 1)^2}{(1 + \sqrt{1 + 2\tau})^2}$, proving (4.9). This is $< 1 \iff \sqrt{2}(\sqrt{1 + 2\tau} - 1) < 1 + \sqrt{1 + 2\tau} \iff \sqrt{1 + 2\tau} < 3 + 2\sqrt{2} \iff \tau < 8 + 6\sqrt{2}$.
2. **Hilbert-space `GRN` ($\beta = \frac{1}{2}$):** Expanding $\|g_{k+1}\|^2 = \lambda_k^2 r^2 - 2\lambda_k \langle v, s_k \rangle + \|v\|^2$ and $\|g_k\|^2 = \|H_k s_k\|^2 + 2\lambda_k h r^2 + \lambda_k^2 r^2 \ge h^2 r^2 + 2\lambda_k h r^2 + \lambda_k^2 r^2$ via (4.13) gives
   $$
   \|g_k\|^2 - \|g_{k+1}\|^2 \ge h^2 r^2 + 2\lambda_k \mu r^2 - \frac{M^2}{4} r^4 \ge r^2\left(\mu^2 + 2\lambda_k \mu - \frac{M^2}{4} r^2\right).
   $$
   Since $\|g_k\| = \|(H_k + \lambda_k I) s_k\| \ge (\mu + \lambda_k) r$ and $\|g_k\| = \frac{2\lambda_k^2}{M}$, we have $\frac{M}{2} r \le \frac{\lambda_k^2}{\mu + \lambda_k}$. Substituting $\mu^2 + 2\lambda_k\mu = (\mu + \lambda_k)^2 - \lambda_k^2$ yields
   $$
   \mu^2 + 2\lambda_k \mu - \frac{M^2}{4} r^2 \ge (\mu + \lambda_k)^2 - \lambda_k^2 - \frac{\lambda_k^4}{(\mu + \lambda_k)^2} = (\mu + \lambda_k)^2 \big(1 - u_k^2 - u_k^4\big),
   $$
   proving (4.10). We have $1 - u_k^2 - u_k^4 > 0 \iff u_k^2 < \frac{\sqrt{5} - 1}{2} = \varphi^{-1} \iff \frac{\lambda_k}{\mu + \lambda_k} < \varphi^{-1/2} \iff \frac{\lambda_k}{\mu} < \frac{1}{\sqrt{\varphi} - 1} \iff \tau = \frac{2\lambda_k^2}{\mu^2} < \frac{2}{(\sqrt{\varphi} - 1)^2}$.
3. **General convex $\mu = 0$ ceiling:** Setting $\mu = 0$ in (4.14) for `CRN` gives $\frac{\|g_{k+1}\|^2}{\|g_k\|^2} \le \frac{2 u(h + u)}{(h + u)^2} = \frac{2 u}{h + u} \le 2$; for `GRN`, setting $\mu = 0$ in $\|g_{k+1}\|^2 - \|g_k\|^2 \le \frac{M^2}{4} r^4 \le \lambda_k^2 r^2 \le \|g_k\|^2$ gives $\|g_{k+1}\|^2 \le 2\|g_k\|^2$. In 1D, (4.11) with $H \ge 0$ gives $0 \le g_1 \le g_k$ directly. $\square$

---

## 5. Theorem 4: Universal 1D/Quadratic Dominance and Exact Bidirectional Unbounded `CRN`-vs-`GRN` Separations

Does `CRN` ($\gamma = 1$) universally outperform `GRN` ($\beta = \frac{1}{2}$), or can `GRN` outperform `CRN` by an arbitrarily large factor? Theorem 4 proves a sharp structural dichotomy: `CRN` **pointwise dominates** `GRN` on every univariate convex function and every convex quadratic in any Hilbert space, yet in dimension $d = 2$ on non-quadratic convex $\mathcal{F}_{0, 1}^{(2)}(\mathbb{R}^2)$, `GRN` beats `CRN` by an **unbounded factor in all three metrics simultaneously**.

**Theorem 4 (Exact Bidirectional `CRN`-vs-`GRN` Separation Dichotomy).**
*Consider canonical `CRN` ($\gamma = 1$, $\lambda_{\mathrm{CRN}} = \frac{M}{2}\|s_{\mathrm{CRN}}\|$) and canonical `GRN` ($\beta = \frac{1}{2}$, $\lambda_{\mathrm{GRN}} = \sqrt{\frac{M}{2}\|g_k\|}$).*

*(a) **(Universal Regularization Dominance and Pointwise 1D/Quadratic Dominance).** For every Hilbert space $\mathcal{H}$, every $f \in \mathcal{F}_{0, M}^{(2)}(\mathcal{H})$, and every $x_k \in \mathcal{H}$,*
$$
\lambda_{\mathrm{GRN}} = \sqrt{\frac{M}{2}\|g_k\|} \;\ge\; \frac{M}{2}\|s_{\mathrm{CRN}}\| = \lambda_{\mathrm{CRN}},
\tag{5.1}
$$
*with equality if and only if $H_k s_{\mathrm{CRN}} = 0$. Consequently, on (i) every univariate convex function $f \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ with a minimizer $x^*$, and (ii) every convex quadratic $f(x) = \frac{1}{2}\langle Q (x - x^*), x - x^* \rangle + f^*$ ($Q \succeq 0$) in any Hilbert space $\mathcal{H}$, `CRN` pointwise dominates `GRN` in all three optimality metrics at every point $x_k$:*
$$
f(x_{k+1}^{\mathrm{CRN}}) \le f(x_{k+1}^{\mathrm{GRN}}), \qquad \|g(x_{k+1}^{\mathrm{CRN}})\| \le \|g(x_{k+1}^{\mathrm{GRN}})\|, \qquad \|x_{k+1}^{\mathrm{CRN}} - x^*\| \le \|x_{k+1}^{\mathrm{GRN}} - x^*\|.
\tag{5.2}
$$

*(b) **(Unbounded 1-Step `CRN`-Beats-`GRN` Separation on 2D Strongly Convex Quadratics).** For every integer $m \ge 2$, let $K := 2 m^4$ and define the 2D strongly convex quadratic $q_m(x, y) := \frac{m}{2} x^2 + \frac{K}{2} y^2 \in \mathcal{F}_{m, 1}^{(2)}(\mathbb{R}^2)$ (whose least Hessian Lipschitz constant is $0$, evaluated at the supplied regularization scale $M = 1$, with unique minimizer $x^* = (0, 0)$). Starting from $x_0 = (1, 1)$, after **one step** ($k = 1$):*
$$
\frac{f(x_1^{\mathrm{GRN}})}{f(x_1^{\mathrm{CRN}})} > \frac{m^4}{(m + 1)^2} = \Theta(K^{1/2}),
\qquad
\frac{\|g(x_1^{\mathrm{GRN}})\|}{\|g(x_1^{\mathrm{CRN}})\|} > \frac{2}{3} m^2 = \Theta(K^{1/2}),
\qquad
\frac{\|x_1^{\mathrm{GRN}}\|}{\|x_1^{\mathrm{CRN}}\|} > \frac{m^2}{m + 1} = \Theta(K^{1/4}).
\tag{5.3}
$$

*(c) **(Unbounded Reverse `GRN`-Beats-`CRN` Separation on Globally Convex Non-Quadratic $\mathcal{F}_{0, 1}^{(2)}(\mathbb{R}^2)$).** For every integer $n \ge 10$, let $K := 2 n^4$ and define the globally convex function*
$$
f_K(x, y) := \frac{1}{6}\left|\frac{3}{5} x + \frac{4}{5} y\right|^3 + \frac{K}{2} y^2 \in \mathcal{F}_{0, 1}^{(2)}(\mathbb{R}^2),
\tag{5.4}
$$
*which has exact global Hessian Lipschitz constant $M = 1$ and unique global minimizer $x^* = (0, 0)$ with $f_K^* = 0$. Starting from $x_0 = (0, 1)$:*
1. ***After 1 step ($k = 1$):** `CRN` makes an $\Omega(1)$ sideways excursion along $x$ ($x_{1, x}^{\mathrm{CRN}} > \frac{1}{5}$), whereas `GRN` contracts both coordinates to $O(n^{-2})$ ($\|x_1^{\mathrm{GRN}}\| < \frac{3}{5 n^2}$), giving*
   $$
   \frac{\|x_1^{\mathrm{CRN}}\|}{\|x_1^{\mathrm{GRN}}\|} > \frac{1}{3} n^2 = \Theta(K^{1/2}) \to \infty.
   \tag{5.5}
   $$
2. ***After 2 steps ($k = 2$):** `CRN` remains bounded away from the origin ($x_{2, x}^{\mathrm{CRN}} > \frac{1}{10}$, $f_K(x_2^{\mathrm{CRN}}) > 3 \cdot 10^{-5}$, $\|g(x_2^{\mathrm{CRN}})\| > 10^{-3}$), whereas `GRN` collapses to $(O(n^{-2}), O(n^{-5}))$, yielding simultaneous unbounded separation in **all three metrics**:*
   $$
   \frac{f_K(x_2^{\mathrm{CRN}})}{f_K(x_2^{\mathrm{GRN}})} = \Theta(n^6) = \Theta(K^{3/2}),
   \qquad
   \frac{\|g(x_2^{\mathrm{CRN}})\|}{\|g(x_2^{\mathrm{GRN}})\|} = \Theta(n) = \Theta(K^{1/4}),
   \qquad
   \frac{\|x_2^{\mathrm{CRN}}\|}{\|x_2^{\mathrm{GRN}}\|} = \Theta(n^2) = \Theta(K^{1/2}) \to \infty.
   \tag{5.6}
   $$
*In particular, by Part (a), **both** dimension $d \ge 2$ and non-quadraticity are strictly necessary for `GRN` ($\beta = \frac{1}{2}$) to outperform `CRN` ($\gamma = 1$), and together permit an unbounded existential reverse separation (not universal across all non-quadratic 2D functions, e.g., $f(x, y) = \frac{1}{6}|x|^3$ reduces both methods to 1D).*

### Proof of Theorem 4

#### Proof of Part (a)
Since $H_k \succeq 0$ and $g_k = -(H_k + \lambda_{\mathrm{CRN}} I) s_{\mathrm{CRN}}$,
$$
\|g_k\|^2 = \|H_k s_{\mathrm{CRN}}\|^2 + 2\lambda_{\mathrm{CRN}}\langle H_k s_{\mathrm{CRN}}, s_{\mathrm{CRN}} \rangle + \lambda_{\mathrm{CRN}}^2 \|s_{\mathrm{CRN}}\|^2 \ge \lambda_{\mathrm{CRN}}^2 \|s_{\mathrm{CRN}}\|^2 = \frac{4}{M^2}\lambda_{\mathrm{CRN}}^4,
$$
with equality iff $H_k s_{\mathrm{CRN}} = 0$. Taking fourth roots and multiplying by $\sqrt{M/2}$ proves (5.1).

In dimension $d = 1$ (say $x_k > x^*$), Theorem 2(c) at $\gamma = 1$ gives $r_{\mathrm{CRN}} \le x_k - x^*$, while (5.1) gives $r_{\mathrm{GRN}} = \frac{g_k}{H_k + \lambda_{\mathrm{GRN}}} \le \frac{g_k}{H_k + \lambda_{\mathrm{CRN}}} = r_{\mathrm{CRN}}$, so $x^* \le x_{k+1}^{\mathrm{CRN}} \le x_{k+1}^{\mathrm{GRN}} < x_k$. By convexity, $f$, $|f'|$, and $|x - x^*|$ are all non-decreasing on $[x^*, x_k]$, proving (5.2) in 1D. On any Hilbert-space convex quadratic $f(x) = \frac{1}{2}\langle Q(x - x^*), x - x^* \rangle + f^*$ ($Q \succeq 0$), the spectral theorem gives $x_{k+1}(\lambda) - x^* = \lambda(Q + \lambda I)^{-1}(x_k - x^*)$. Since $\lambda \mapsto \frac{\lambda}{q + \lambda}$ is non-decreasing on $\lambda > 0$ for every $q \ge 0$, every spectral component of $x_{k+1} - x^*$, $Q^{1/2}(x_{k+1} - x^*)$, and $Q(x_{k+1} - x^*)$ is strictly no larger at $\lambda_{\mathrm{CRN}}$ than at $\lambda_{\mathrm{GRN}}$, proving (5.2).

#### Proof of Part (b)
On $q_m(x, y) = \frac{m}{2} x^2 + \frac{K}{2} y^2$ ($K = 2 m^4$, $m \ge 2$) from $x_0 = (1, 1)$:
- **`CRN`:** $s_{\mathrm{CRN}} = \left(-\frac{m}{m + \lambda_C}, -\frac{K}{K + \lambda_C}\right)$ has $\|s_{\mathrm{CRN}}\|^2 < 1 + 1 = 2$, so $0 < \lambda_C = \frac{1}{2}\|s_{\mathrm{CRN}}\| < \frac{1}{\sqrt{2}}$. Hence $x_1^{\mathrm{CRN}} = \frac{\lambda_C}{m + \lambda_C} < \frac{1}{\sqrt{2}\, m}$ and $y_1^{\mathrm{CRN}} = \frac{\lambda_C}{K + \lambda_C} < \frac{1}{\sqrt{2}\, K}$, which give:
  $$
  q_m(x_1^{\mathrm{CRN}}) < \frac{1}{4 m} + \frac{1}{4 K} < \frac{1}{2 m},
  \qquad
  \|g(x_1^{\mathrm{CRN}})\|^2 < \frac{1}{2} + \frac{1}{2} = 1,
  \qquad
  \|x_1^{\mathrm{CRN}}\|^2 < \frac{1}{2 m^2} + \frac{1}{2 K^2} < \frac{1}{m^2}.
  $$
- **`GRN`:** $\|g_0\| = \sqrt{m^2 + K^2} > K = 2 m^4$, so $\lambda_G = \sqrt{\frac{1}{2}\|g_0\|} > \sqrt{m^4} = m^2$. Hence $x_1^{\mathrm{GRN}} = \frac{\lambda_G}{m + \lambda_G} > \frac{m}{m + 1}$ and $y_1^{\mathrm{GRN}} = \frac{\lambda_G}{K + \lambda_G} > \frac{1}{2 m^2 + 1}$, which give $q_m(x_1^{\mathrm{GRN}}) > \frac{m^3}{2(m + 1)^2}$, $\|g(x_1^{\mathrm{GRN}})\| > K y_1^{\mathrm{GRN}} > \frac{2 m^4}{2 m^2 + 1} > \frac{2}{3} m^2$, and $\|x_1^{\mathrm{GRN}}\| > \frac{m}{m + 1}$. Taking ratios proves (5.3).

#### Proof of Part (c)
Let $u = (\frac{3}{5}, \frac{4}{5})$ ($\|u\| = 1$). Then $\nabla^2 f_K(z) = |u^T z| u u^T + K e_2 e_2^T \succeq 0$ everywhere and $\|\nabla^2 f_K(z) - \nabla^2 f_K(z')\|_{\mathrm{op}} = \big||u^T z| - |u^T z'|\big| \le |u^T(z - z')| \le \|z - z'\|_2$ (equality along $u$ on $u^T z \ge 0$), so $f_K \in \mathcal{F}_{0, 1}^{(2)}(\mathbb{R}^2)$ with exact $M = 1$ and unique global minimizer $(0, 0)$.

At any point $z = (x, y)$ with $t := \frac{3}{5} x + \frac{4}{5} y > 0$, we have $g(z) = (\frac{3}{10} t^2, K y + \frac{2}{5} t^2)$ and $H(z) = t u u^T + K e_2 e_2^T$. For any regularization $\lambda > 0$, the update $(H(z) + \lambda I) z_+ = (H(z) + \lambda I) z - g(z)$ simplifies via $t u^T z = t^2$ to the exact algebraic system
$$
\begin{pmatrix} \frac{9}{25} t + \lambda & \frac{12}{25} t \\ \frac{12}{25} t & K + \frac{16}{25} t + \lambda \end{pmatrix} \begin{pmatrix} x_+ \\ y_+ \end{pmatrix} = \begin{pmatrix} \frac{3}{10} t^2 + \lambda x \\ \frac{2}{5} t^2 + \lambda y \end{pmatrix},
\tag{5.7}
$$
with determinant $D(t, \lambda) = (\frac{9}{25} t + \lambda) K + \lambda(t + \lambda)$ and exact Cramer numerators (using $\frac{16}{25}\cdot\frac{3}{10} = \frac{12}{25}\cdot\frac{2}{5}$ and $\frac{9}{25}\cdot\frac{2}{5} = \frac{12}{25}\cdot\frac{3}{10}$):
$$
x_+ = \frac{K(\frac{3}{10} t^2 + \lambda x) + \lambda\big(\frac{3}{10} t^2 + \lambda x + \frac{16}{25} t x - \frac{12}{25} t y\big)}{D(t, \lambda)},
\qquad
y_+ = \frac{\lambda\big(\frac{2}{5} t^2 + \lambda y + \frac{9}{25} t y - \frac{12}{25} t x\big)}{D(t, \lambda)}.
\tag{5.8}
$$
**Step 1 from $x_0 = (0, 1)$ ($t_0 = \frac{4}{5}$, $K = 2 n^4$, $n \ge 10$):** Formula (5.8) specializes to
$$
x_1(\lambda) = \frac{\frac{24}{125}(K - \lambda)}{(\frac{36}{125} + \lambda) K + \lambda(\frac{4}{5} + \lambda)},
\qquad
y_1(\lambda) = \frac{\lambda(\lambda + \frac{68}{125})}{(\frac{36}{125} + \lambda) K + \lambda(\frac{4}{5} + \lambda)}.
\tag{5.9}
$$
- For **`CRN`**: because $H_0 \succeq 0$, the step-length map $\phi_0(\lambda) := \frac{1}{2}\|s_0(\lambda)\| = \frac{1}{2}\|(H_0 + \lambda I)^{-1} g_0\| = \frac{1}{2}\sqrt{x_1(\lambda)^2 + (1 - y_1(\lambda))^2}$ is strictly decreasing on $\lambda > 0$, so $\lambda_{0, C}$ is the unique positive root of $\phi_0(\lambda) = \lambda$. For $K \ge 20000$, direct evaluation of (5.9) at $\lambda = \frac{11}{20}$ gives $0 < x_1(\frac{11}{20}) < \frac{24/125}{36/125 + 11/20} = \frac{96}{419} < \frac{1}{4}$ and $0 < y_1(\frac{11}{20}) < \frac{1}{K}$, hence $\phi_0(\frac{11}{20}) < \frac{1}{2}\sqrt{\frac{1}{16} + 1} = \frac{\sqrt{17}}{8} < \frac{11}{20}$ (since $17 \cdot 400 = 6800 < 7744 = 121 \cdot 64$); conversely at $\lambda = \frac{1}{2}$, $x_1(\frac{1}{2}) > \frac{24}{125}\frac{1 - 1/(2K)}{36/125 + 1/2 + 1/K} > \frac{1}{5}$ and $y_1(\frac{1}{2}) < \frac{1}{K}$, so $\phi_0(\frac{1}{2}) > \frac{1}{2}\sqrt{\frac{1}{25} + (1 - \frac{1}{20000})^2} > \frac{1}{2}$. By strict monotonicity of $\phi_0$, $\lambda_{0, C} \in (\frac{1}{2}, \frac{11}{20})$ unconditionally for all $n \ge 10$. Plugging $\lambda_{0, C} \in (\frac{1}{2}, \frac{11}{20})$ into (5.9) gives $x_{1, x}^{\mathrm{CRN}} \in (\frac{22}{100}, \frac{25}{100})$ (since $\frac{96}{419} > \frac{22}{100}$ and $\frac{96}{394} < \frac{25}{100}$) and $0 < y_{1, y}^{\mathrm{CRN}} < \frac{1}{K}$.
- For **`GRN`**: $g_0 = (\frac{24}{125}, K + \frac{32}{125})$ has $K < \|g_0\| < K + 1$, so $n^2 < \lambda_{0, G} < n^2 + 1$. Plugging into (5.9) yields both lower and upper bounds for all $n \ge 10$:
  $$
  \frac{18}{125 n^2} < x_{1, x}^{\mathrm{GRN}} < \frac{1}{5 n^2}, \qquad \frac{9}{20 n^2} < y_{1, y}^{\mathrm{GRN}} < \frac{11}{20 n^2}
  \quad \Longrightarrow \quad
  \|x_1^{\mathrm{GRN}}\| < \frac{3}{5 n^2},
  $$
  proving (5.5) (with $x_{1,x}^{\mathrm{GRN}} \sim \frac{24}{125} n^{-2}$ and $y_{1,y}^{\mathrm{GRN}} \sim \frac{1}{2} n^{-2}$).

**Step 2:**
- For **`CRN`**: at $x_1^{\mathrm{CRN}} = (x_1, y_1)$ with $x_1 \in (\frac{22}{100}, \frac{25}{100})$ and $0 < y_1 < \frac{1}{K}$, we have $t_1 = \frac{3}{5} x_1 + \frac{4}{5} y_1 \in (\frac{33}{250}, \frac{1}{5})$. Again $\phi_1(\lambda) := \frac{1}{2}\|s_1(\lambda)\| = \frac{1}{2}\sqrt{(x_2(\lambda) - x_1)^2 + (y_2(\lambda) - y_1)^2}$ is strictly decreasing on $\lambda > 0$. Evaluating (5.8) at $\lambda = \frac{1}{4}$ gives $0 < x_2(\frac{1}{4}) < x_1 < \frac{1}{4}$ and $|y_2(\frac{1}{4})| < \frac{1}{K}$, so $\phi_1(\frac{1}{4}) < \frac{1}{2}\sqrt{\frac{1}{16} + \frac{4}{K^2}} < \frac{1}{4}$, proving $\lambda_{1, C} \in (0, \frac{1}{4})$ unconditionally! Now from (5.8) at $\lambda_{1, C} \in (0, \frac{1}{4})$: $\frac{3}{10} t_1^2 + \lambda x_1 \ge \frac{9}{50} t_1 x_1 + \lambda x_1 \ge \frac{1}{2}(\frac{9}{25} t_1 + \lambda) x_1$, the second term in the numerator of $x_2$ is $> -\frac{1}{K}$, and $D(t_1, \lambda_{1, C}) \le (\frac{9}{25} t_1 + \lambda_{1, C}) K + 1$, giving $x_{2, x}^{\mathrm{CRN}} > \frac{1}{2} x_1 - \frac{2}{K} > \frac{11}{100} - \frac{1}{10000} > \frac{1}{10}$ (and $x_{2, x}^{\mathrm{CRN}} < x_1 < \frac{1}{4}$) and $|y_{2, y}^{\mathrm{CRN}}| < \frac{1}{K}$, so $t_2^{\mathrm{CRN}} \in (\frac{3}{50}, \frac{1}{5})$, $f_K(x_2^{\mathrm{CRN}}) \in (3 \cdot 10^{-5}, 10^{-2})$, and $\|g(x_2^{\mathrm{CRN}})\| \in (10^{-3}, 1)$ — all $\Theta(1)$ independent of $n$!
- For **`GRN`**: at $x_1^{\mathrm{GRN}}$ with $x_1 \in (\frac{18}{125 n^2}, \frac{1}{5 n^2})$ and $y_1 \in (\frac{9}{20 n^2}, \frac{11}{20 n^2})$, we have $t_1 = \Theta(n^{-2})$ and $g_1 = (O(n^{-4}), K y_1 + O(n^{-4}))$ with $K y_1 \in (\frac{9}{10} n^2, \frac{11}{10} n^2)$, hence $\lambda_{1, G} = \sqrt{\frac{1}{2}\|g_1\|} \in (\frac{3}{5} n, \frac{4}{5} n)$ (asymptotically $\sim \frac{1}{\sqrt{2}} n$). Substituting into (5.8) gives matching two-sided bounds for all $n \ge 10$:
  $$
  \frac{17}{125 n^2} < x_{2, x}^{\mathrm{GRN}} < \frac{1}{4 n^2}, \qquad \frac{1}{10 n^5} < y_{2, y}^{\mathrm{GRN}} < \frac{1}{2 n^5}
  $$
  (with exact leading asymptotics $x_{2, x}^{\mathrm{GRN}} \sim \frac{24}{125} n^{-2}$ and $y_{2, y}^{\mathrm{GRN}} \sim \frac{1}{4\sqrt{2}} n^{-5}$). Hence $f_K(x_2^{\mathrm{GRN}}) = \frac{1}{6}(t_2^{\mathrm{GRN}})^3 + \frac{K}{2}(y_{2, y}^{\mathrm{GRN}})^2 = \Theta(n^{-6})$, $\|g(x_2^{\mathrm{GRN}})\| = \Theta(K y_{2, y}^{\mathrm{GRN}}) = \Theta(n^{-1})$, and $\|x_2^{\mathrm{GRN}}\| = \Theta(n^{-2})$. Comparing with `CRN`'s $\Theta(1)$ values proves all three $\Theta$ scalings in (5.6). Exact rational two-sided brackets for $n = 10, 100, 1000$ are certified with zero floats in [verify.py](verify.py). $\square$

---

## 6. Theorem 5: Exact Inexact-Subproblem and Perturbed-Hessian Phase Transitions for `CRN` and `GRN`

In practice, neither the cubic subproblem (1.4) nor the linear system (1.6) is solved exactly, and the Hessian $H_k$ is frequently approximated (Cartis, Gould, & Toint, 2011; Wang, Zhou, Liang, & Lan, 2018; Doikov & Grapiglia, 2023; Maia et al., 2026). Theorem 5 establishes the exact zero-gap tolerance thresholds separating universal monotone descent and cycle impossibility from explicit $C^{2,1}_M$ counterexamples and open-interval period-2 orbits, revealing a strict robustness separation between `CRN` and `GRN`.

**Theorem 5 (Exact Inexact-Subproblem and Perturbed-Hessian Phase Transitions).**
*Let $\mathcal{H}$ be any real Hilbert space and $M > 0$.*

*(a) **(Relative-Residual Inexact `CRN`, $M_k = M$).** Suppose $s_k = x_{k+1} - x_k$ ($r_k = \|s_k\|$) satisfies the relative cubic-model residual condition*
$$
e_k := g_k + H_k s_k + \frac{M}{2} r_k s_k, \qquad \|e_k\| \le \theta \cdot \frac{M}{2} r_k^2 \qquad (\theta \ge 0).
\tag{6.1}
$$
1. *On convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$: universal monotone function descent $f(x_{k+1}) \le f(x_k)$ holds **if and only if** $\theta \le \frac{2}{3}$ (with $f(x_k) - f(x_{k+1}) \ge \frac{1}{2}\langle H_k s_k, s_k \rangle + \frac{2 - 3\theta}{6} M r_k^3$).*
2. *On convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$: a nontrivial period-2 orbit exists **if and only if** $\theta \ge \frac{3}{4}$ (with open-interval period-2 orbits on $f_{\mathrm{tent}}$ for every $\theta \in (\frac{3}{4}, 1)$, and the $\theta = \frac{3}{4}$ orbit remaining admissible for every $\theta \ge \frac{3}{4}$). Moreover, on every convex $f \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ admitting a minimizer $x^*$, every inexact `CRN` trajectory with $\theta < \frac{3}{4}$ contracts distance $|x_{k+1} - x^*| \le \max\!\big(0, (1 - \theta)^{-1/2} - 1\big)|x_k - x^*|$ on overshoots and converges globally ($f(x_k) \to f^*$, $g(x_k) \to 0$, and $x_k \to \bar{x} \in \arg\min f$, with $x_k \to x^*$ when $x^*$ is unique).*
3. *On nonconvex $C^{2,1}_M(\mathcal{H})$ with the standard second-order and descent subproblem conditions $H_k + \frac{M}{2} r_k I \succeq 0$ and $\langle g_k, s_k \rangle \le 0$: universal monotone descent $f(x_{k+1}) \le f(x_k)$ holds **if and only if** $\theta \le \frac{1}{3}$ (with $f(x_k) - f(x_{k+1}) \ge -\frac{1}{2}\langle g_k, s_k \rangle + \frac{1 - 3\theta}{12} M r_k^3$).*

*(b) **(Relative-Residual Inexact `GRN`, $\beta = \frac{1}{2}$).** On convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$, suppose $s_k = x_{k+1} - x_k$ ($r_k = \|s_k\|$) with $\lambda_k = \sqrt{\frac{M}{2}\|g_k\|}$ inherits the stationary convention $g_k = 0 \implies s_k = 0$ and for $g_k \ne 0$ satisfies*
$$
e_k := g_k + (H_k + \lambda_k I) s_k, \qquad \|e_k\| \le \theta \, \lambda_k r_k \qquad (\theta \in [0, 1)).
\tag{6.2}
$$
1. *Universal monotone function descent $f(x_{k+1}) \le f(x_k)$ holds **if and only if** $\theta \le 1 - \frac{1}{\sqrt{3}} \approx 0.42265$ (with $f(x_k) - f(x_{k+1}) \ge \frac{1}{2}\langle H_k s_k, s_k \rangle + \big(\frac{(1 - \theta)^2}{2} - \frac{1}{6}\big) M r_k^3$).*
2. *A nontrivial period-2 orbit exists **if and only if** $\theta \ge \frac{1}{2}$ (with open-interval period-2 orbits on $f_{\mathrm{tent}}$ for every $\theta \in (\frac{1}{2}, 1)$). Moreover, on every convex $f \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R})$ admitting a minimizer $x^*$, every inexact `GRN` trajectory with $\theta < \frac{1}{2}$ satisfies $|x_{k+1} - x^*| \le \frac{\theta}{1 - \theta}|x_k - x^*|$ on overshoots and converges globally ($f(x_k) \to f^*$, $g(x_k) \to 0$, and $x_k \to \bar{x} \in \arg\min f$, with $x_k \to x^*$ when $x^*$ is unique).*
*In particular, `CRN` tolerates strictly larger relative subproblem residuals than `GRN` at both phase boundaries ($\frac{2}{3} > 1 - \frac{1}{\sqrt{3}}$ for descent, $\frac{3}{4} > \frac{1}{2}$ for cycle stability).*

*(c) **(Perturbed-Hessian `CRN` and `GRN`).** Suppose exact subproblems (1.4) ($\gamma = 1$) or (1.6) ($\beta = \frac{1}{2}$) are solved with an approximate symmetric Hessian $\tilde{H}_k$ satisfying $\|\tilde{H}_k - H_k\|_{\mathrm{op}} \le \delta M r_k$ ($\delta \ge 0$).*
1. *On convex $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$ with PSD Hessian approximations $\tilde{H}_k \succeq 0$: **both** perturbed `CRN` and perturbed `GRN` satisfy universal monotone descent **if and only if** $\delta \le \frac{2}{3}$, and admit nontrivial period-2 orbits **if and only if** $\delta \ge \frac{3}{4}$.*
2. *On nonconvex $C^{2,1}_M(\mathcal{H})$ with general symmetric $\tilde{H}_k$: perturbed `CRN` satisfies universal monotone descent **if and only if** $\delta \le \frac{1}{6}$ — an exact $4\times$ robustness gap relative to convex PSD Hessian perturbations.*

### Proof of Theorem 5

#### Proof of Part (a)
Substitute $g_k = e_k - H_k s_k - \frac{M}{2} r_k s_k$ with $\|e_k\| \le \frac{\theta M}{2} r_k^2$ into the cubic upper bound $f(x_{k+1}) - f(x_k) \le \langle g_k, s_k \rangle + \frac{1}{2}\langle H_k s_k, s_k \rangle + \frac{M}{6} r_k^3$:
- **Convex descent:** $f(x_{k+1}) - f(x_k) \le -\frac{1}{2}\langle H_k s_k, s_k \rangle + \langle e_k, s_k \rangle - \frac{M}{3} r_k^3 \le -\frac{1}{2}\langle H_k s_k, s_k \rangle + \frac{3\theta - 2}{6} M r_k^3 \le 0$ for $\theta \le \frac{2}{3}$. For $\theta \in (\frac{2}{3}, 1)$, on $f_{\mathrm{asc}}$ in (3.1) at $x_0 = -1$ ($g_0 = -\frac{M}{2}$, $H_0 = 0$) with saturated residual $e_0 = +\frac{\theta M}{2} r^2$ (giving $(1 - \theta)\frac{M}{2} r^2 = \frac{M}{2}$ and $r = (1 - \theta)^{-1/2}$), we have $f_{\mathrm{asc}}(x_1) - f_{\mathrm{asc}}(-1) = \frac{3\theta - 2}{6} M r^3 > 0$. For $\theta \ge 1$, any $r > \sqrt{3}$ gives $e_0 = \frac{M}{2}(r^2 - 1) \in (0, \frac{\theta M}{2} r^2]$ and strict ascent $f_{\mathrm{asc}}(x_1) - f_{\mathrm{asc}}(-1) = \frac{M}{6}(r^3 - 3 r) > 0$.
- **Convex period-2 & 1D convergence:** For any period-2 orbit $x_0 \leftrightarrow x_1$ ($s_0 = s$, $s_1 = -s$), $\frac{\langle g_1 - g_0, s \rangle}{r^2} = h_0 + h_1 + M r + \frac{\langle e_1 - e_0, s \rangle}{r^2} \ge h_0 + h_1 + (1 - \theta) M r$. By the tent-integral inequality (3.7), $(1 - \theta) M r \le \frac{M r}{4} \iff \theta \ge \frac{3}{4}$. Conversely, on $f_{\mathrm{tent}}$ in (3.2) with $e_k = +\theta \frac{M}{2} r_k s_k$ (so $g_k + (H_k + (1 - \theta)\frac{M}{2} r_k I) s_k = 0$), for every $\theta \in [\frac{3}{4}, 1)$ we get $r_k = (1 - \theta)^{-1/2}$, yielding the exact period-2 orbit $1 \leftrightarrow -1$ at $\theta = \frac{3}{4}$ and open-interval period-2 orbits on $(1, (1 - \theta)^{-1/2} - 1)$ for $\theta \in (\frac{3}{4}, 1)$; for every $\theta \ge 1$, the $\theta = \frac{3}{4}$ period-2 orbit satisfies $\|e_k\| = \frac{3}{4}\cdot\frac{M}{2} r_k^2 < \theta\cdot\frac{M}{2} r_k^2$ and remains admissible. In 1D on any $f \in \mathcal{F}_{0,M}^{(2)}(\mathbb{R})$ admitting a minimizer $x^*$ with $\theta < \frac{3}{4}$, $g_k > 0$ forces $s_k = -r_k < 0$ (since $s_k = +r_k > 0$ gives $g_k + H_k r_k + (1 - \theta)\frac{M}{2} r_k^2 \le 0$, impossible), so $H_k r_k + (1 - \theta)\frac{M}{2} r_k^2 \le g_k \le H_k x_k + \frac{M}{2} x_k^2$, yielding $r_k \le (1 - \theta)^{-1/2} x_k$; moreover the residual bound (6.1) gives $|g_k| \le H_k r_k + (1 + \theta)\frac{M}{2} r_k^2$, so vanishing steps $r_{k_j} \to 0$ along any convergent subsequence force $g(x_{k_j}) \to 0$, yielding global convergence $f(x_k) \to f^*$, $g(x_k) \to 0$, and $x_k \to \bar{x} \in \arg\min f$ exactly as in Theorem 2(c).
- **Nonconvex descent:** Substituting $H_k s_k = e_k - g_k - \frac{M}{2} r_k s_k$ gives $f(x_{k+1}) - f(x_k) \le \frac{1}{2}\langle g_k, s_k \rangle + \frac{1}{2}\langle e_k, s_k \rangle - \frac{M}{12} r_k^3 \le \frac{3\theta - 1}{12} M r_k^3 \le 0$ for $\theta \le \frac{1}{3}$. Sharpness for $\theta > \frac{1}{3}$ is attained by $f(x) = -\frac{(1 - \theta) M}{4} x^2 + \frac{M}{6} x^3 \in C^{2,1}_M(\mathbb{R})$ at $x_0 = 0$ ($g_0 = 0$, $H_0 = -\frac{(1 - \theta) M}{2}$, $H_0 + \frac{M}{2} = \frac{\theta M}{2} \ge 0$), where $s = 1$ gives $e_0 = \frac{\theta M}{2}$ and $f(1) - f(0) = \frac{3\theta - 1}{12} M > 0$.

#### Proof of Part (b)
When $g_k = 0$, the stationary convention gives $s_k = 0$ and $f(x_{k+1}) = f(x_k)$ trivially. Assume $g_k \ne 0$, so $\lambda_k = \sqrt{\frac{M}{2}\|g_k\|} > 0$. From $g_k = e_k - (H_k + \lambda_k I) s_k$, $\|e_k\| \le \theta \lambda_k r_k$, and $H_k \succeq 0$, the reverse triangle inequality yields $\|g_k\| \ge \|(H_k + \lambda_k I) s_k\| - \|e_k\| \ge (1 - \theta)\lambda_k r_k$. Dividing $\lambda_k^2 = \frac{M}{2}\|g_k\| \ge \frac{1 - \theta}{2} M \lambda_k r_k$ by $\lambda_k > 0$ gives
$$
\lambda_k \ge \frac{1 - \theta}{2} M r_k.
\tag{6.3}
$$
- **Descent:** Using (6.3) in $f(x_{k+1}) - f(x_k) \le -\frac{1}{2}\langle H_k s_k, s_k \rangle - \lambda_k r_k^2 + \langle e_k, s_k \rangle + \frac{M}{6} r_k^3 \le -\frac{1}{2}\langle H_k s_k, s_k \rangle - (1 - \theta)\lambda_k r_k^2 + \frac{M}{6} r_k^3$ yields
  $$
  f(x_{k+1}) - f(x_k) \le -\frac{1}{2}\langle H_k s_k, s_k \rangle + \left(\frac{1}{6} - \frac{(1 - \theta)^2}{2}\right) M r_k^3 \le 0 \iff (1 - \theta)^2 \ge \frac{1}{3} \iff \theta \le 1 - \frac{1}{\sqrt{3}}.
  $$
  For $\theta \in (1 - \frac{1}{\sqrt{3}}, 1)$, on $f_{\mathrm{asc}}$ in (3.1) at $x_0 = -1$ ($g_0 = -\frac{M}{2}$, $H_0 = 0$, $\lambda_0 = \frac{M}{2}$) with $e_0 = +\theta \lambda_0 s_0 = +\theta \lambda_0 r$, we have $(1 - \theta)\lambda_0 r = \frac{M}{2} \implies r = \frac{1}{1 - \theta}$ and $f_{\mathrm{asc}}(x_1) - f_{\mathrm{asc}}(-1) = \left(\frac{1}{6} - \frac{(1 - \theta)^2}{2}\right) M r^3 > 0$.
- **Period-2 & 1D convergence:** For a period-2 orbit $x_0 \leftrightarrow x_1$, note $g_0 \ne 0$ and $g_1 \ne 0$ (since $x_1 \ne x_0$), so (6.3) gives $\frac{\langle g_1 - g_0, s \rangle}{r^2} \ge h_0 + h_1 + (1 - \theta)(\lambda_0 + \lambda_1) \ge h_0 + h_1 + (1 - \theta)^2 M r$; comparing with (3.7) yields $(1 - \theta)^2 \le \frac{1}{4} \iff \theta \ge \frac{1}{2}$. Conversely, on $f_{\mathrm{tent}}$ in (3.2) with $e_k = +\theta \lambda_k s_k$ (giving $g_k + (H_k + (1 - \theta)\lambda_k I) s_k = 0$), we get $r_k = \frac{1}{1 - \theta}$, producing the exact period-2 orbit $1 \leftrightarrow -1$ at $\theta = \frac{1}{2}$ and open-interval period-2 orbits on $(1, \frac{1}{1 - \theta} - 1)$ for $\theta \in (\frac{1}{2}, 1)$. In 1D on any $f \in \mathcal{F}_{0,M}^{(2)}(\mathbb{R})$ admitting a minimizer $x^*$ with $\theta < \frac{1}{2}$, $g_k > 0$ forces $s_k = -r_k < 0$ and $H_k r_k + (1 - \theta)^2 \frac{M}{2} r_k^2 \le g_k \le H_k x_k + \frac{M}{2} x_k^2$, yielding $r_k \le \frac{x_k}{1 - \theta}$ and overshoot ceiling $\frac{\theta}{1 - \theta} < 1$; moreover the residual bound (6.2) gives $|g_k| \le [H_k + (1 + \theta)\lambda_k] r_k$, so vanishing steps $r_{k_j} \to 0$ along any convergent subsequence (where $H_{k_j}, \lambda_{k_j}$ remain bounded) force $g(x_{k_j}) \to 0$, proving global convergence $f(x_k) \to f^*$, $g(x_k) \to 0$, and $x_k \to \bar{x} \in \arg\min f$.

#### Proof of Part (c)
Let $E_k := H_k - \tilde{H}_k$ with $\|E_k\|_{\mathrm{op}} \le \delta M r_k$.
1. **Convex PSD perturbation ($\tilde{H}_k \succeq 0$):** For both `CRN` ($\lambda_k = \frac{M}{2} r_k$) and `GRN` ($\lambda_k = \sqrt{\frac{M}{2}\|g_k\|} \ge \frac{M}{2} r_k$, since $\|g_k\| = \|(\tilde{H}_k + \lambda_k I) s_k\| \ge \lambda_k r_k$ by $\tilde{H}_k \succeq 0$), substituting $g_k = -(\tilde{H}_k + \lambda_k I) s_k$ gives
   $$
   f(x_{k+1}) - f(x_k) \le -\langle \tilde{H}_k s_k, s_k \rangle + \frac{1}{2}\langle H_k s_k, s_k \rangle - \lambda_k r_k^2 + \frac{M}{6} r_k^3 = -\frac{1}{2}\langle \tilde{H}_k s_k, s_k \rangle + \frac{1}{2}\langle E_k s_k, s_k \rangle - \lambda_k r_k^2 + \frac{M}{6} r_k^3 \le \left(\frac{\delta}{2} - \frac{1}{3}\right) M r_k^3,
   $$
   which is $\le 0$ for $\delta \le \frac{2}{3}$. For $\delta > \frac{2}{3}$, take $f''(x) = \max(0, \delta M + M x)$ (globally convex in $\mathcal{F}_{0, M}^{(2)}(\mathbb{R})$) at $x_0 = 0$ with $g_0 = -\frac{M}{2}$, $H_0 = \delta M$, $\tilde{H}_0 = 0$: both `CRN` and `GRN` take $s = 1$ ($r = 1$), giving $|H_0 - \tilde{H}_0| = \delta M r$ and $f(1) - f(0) = -\frac{M}{2} + \frac{\delta M}{2} + \frac{M}{6} = \left(\frac{\delta}{2} - \frac{1}{3}\right) M > 0$.
   For period-2 orbits, $\frac{\langle g_1 - g_0, s \rangle}{r^2} = \tilde{h}_0 + \tilde{h}_1 + \lambda_0 + \lambda_1 \ge \tilde{h}_0 + \tilde{h}_1 + M r$, while (3.7) and $h_i \le \tilde{h}_i + \delta M r$ give
   $$
   M r \le \frac{h_0 + h_1}{2} - (\tilde{h}_0 + \tilde{h}_1) + \frac{M r}{4} \le -\frac{\tilde{h}_0 + \tilde{h}_1}{2} + \left(\delta + \frac{1}{4}\right) M r \le \left(\delta + \frac{1}{4}\right) M r \implies \delta \ge \frac{3}{4}.
   $$
   Sharpness for every $\delta \ge \frac{3}{4}$ is attained by the single fixed witness $f''(x) = \frac{3}{2} M + M\max(0, 1 - |x|) \in \mathcal{F}_{\frac{3}{2} M, M}^{(2)}(\mathbb{R})$: at $x_0 = 1$, $H_0 = \frac{3}{2} M$, $\tilde{H}_0 = 0$, $g_0 = 2 M$, and both `CRN` and `GRN` take exact step $r = 2$ to $x_1 = -1$ and return to $x_2 = 1$, satisfying $|H_k - \tilde{H}_k| = \frac{3}{2} M = \frac{3}{4} M r \le \delta M r$ for every $\delta \ge \frac{3}{4}$.
2. **Nonconvex perturbation (`CRN`):** From $g_k + \tilde{H}_k s_k + \frac{M}{2} r_k s_k = 0$ and $\langle g_k, s_k \rangle \le 0$,
   $$
   f(x_{k+1}) - f(x_k) \le \frac{1}{2}\langle g_k, s_k \rangle + \frac{1}{2}\langle E_k s_k, s_k \rangle - \frac{M}{12} r_k^3 \le \left(\frac{\delta}{2} - \frac{1}{12}\right) M r_k^3 \le 0 \quad (\delta \le \tfrac{1}{6}).
   $$
   For $\delta > \frac{1}{6}$, $f(x) = \frac{1}{2}\left(\delta - \frac{1}{2}\right) M x^2 + \frac{M}{6} x^3 \in C^{2,1}_M(\mathbb{R})$ at $x_0 = 0$ with $g_0 = 0$, $\tilde{H}_0 = -\frac{M}{2}$ yields $s = 1$ ($r = 1$), $|H_0 - \tilde{H}_0| = \delta M r$, and $f(1) - f(0) = \left(\frac{\delta}{2} - \frac{1}{12}\right) M > 0$. $\square$

---

## 7. Verification and Scope

### 7.1 Scope of Machine-Verified Certificates vs. Analytic Proofs

The companion verifier [verify.py](verify.py) runs under `python3 -B -I -O -W error` using only the Python 3 standard library (`ast`, `json`, `os`, `sys`, `fractions.Fraction`, `urllib.parse.urlsplit`) with **zero floating-point values, zero complex values, zero `assert` statements, zero true-division (`/`) operators, and zero power (`**`) operators** (enforced by a self-auditing AST pass). It strictly validates [prior-art.json](prior-art.json) (rejecting floats, NaN/Infinity, duplicate keys, malformed/userinfo URLs, and schema violations) and performs exact finite checks for:

- **Theorem 1:** Exact symbolic verification of the degree-6 polynomial factorization and all-positive Bernstein identity (2.15) on $[0, 2]$; exact symbolic matrix-square identity $(\nabla^2 P_\theta(z) - \nabla^2 P_\theta(z'))^2 = \|z - z'\|_2^2 I_2$ for rational Pythagorean pairs $(b, a) \in \{(-3/5, 4/5), (-7/25, 24/25), (-5/13, 12/13), (-8/17, 15/17)\}$; exact pivoted `LDL^T` positive-definiteness of $H_0 + \frac{1}{2} I_2$ for $f_{\mathrm{rat}}$ in (2.6) proving unique global minimality of $x_1 = (1, 0)$; exact integer refutation of $\frac{5}{12}$ ($324 \cdot 701^4 < 5 \cdot 2000^4$ and $324 \cdot 7^4 < 5 \cdot 20^4$); and exact $\mathbb{Q}(\sqrt{3})$ verification of the $\theta = 2\pi/3$ optimum $\frac{2\sqrt{2}}{3^{7/4}} < \frac{5}{12}$.
- **Theorem 2:** Exact rational verification of the convex and nonconvex descent identities and witnesses $f_{\mathrm{asc}}$, $f_{\mathrm{nc}}$ across boundary and interior ratios; exact knot-by-knot $C^2$ continuity, convexity, and global $M$-Lipschitz Hessian verification of $f_{\mathrm{tent}}$ and its period-2 orbits (at $\gamma = \frac{1}{4}$, $\beta = \frac{1}{8}$, and interior open-interval points); exact rational verification of the tribonacci optimality equation; and knot-by-knot $C^2$ continuity, global convexity, $1$-Lipschitz Hessian, unique minimizer $x^* = 0$, and exact rational transitions for $k = 0, \dots, 6$ plus $|x_7| > 127$ across 5 initial points $x_0 \in (\frac{4}{5}, \frac{6}{5})$ on a finite-horizon $f_{\mathrm{div}}$ spline at $\gamma = \frac{1}{72}$ (`CRN`) and $\beta = \frac{1}{144}$ (`GRN`).
- **Theorem 3:** Exact rational verification of the parametric identities (4.2)–(4.3) and (4.5)–(4.6), exact symbolic regression checks of $\tau'_{\mathrm{CRN}}(v) = -(2-v)(2-v^3)/v^3$ and the small-$\tau$ Taylor expansion $\rho_{\mathrm{CRN}}^*(\tau) = \tau - 3\tau^2 + O(\tau^3)$, exact knot-by-knot $C^{2,1}_M$ verification of the matching piecewise-cubic $\mathcal{F}_{\mu, M}^{(2)}(\mathbb{R})$ witnesses $H_*(x) = \max(\mu, h^* - M|x|)$ across finite rational grids of $v$ and $w$, exact $\mathbb{Q}(\sqrt{2})$ and $\mathbb{Q}(\sqrt{5})$ verification of the Hilbert-space basin thresholds $8 + 6\sqrt{2}$ (`CRN`) and $\frac{2}{(\sqrt{\varphi} - 1)^2}$ (`GRN`), and exact complement factorization $1 - \rho_{\mathrm{GRN}}^*(w) = \frac{(1 - w)(1 + 3 w^2 - w^3)}{(2 w^2 + 1)^2} > 0$.
- **Theorem 4:** Exact rational verification of the 1-step quadratic separation bounds (5.3) across $m \in \{2, 5, 10, 50, 100\}$; exact point-evaluation verification of the Cramer identities (5.8)–(5.9) at 4 rational test points; and exact zero-float rational interval-bracketing certification of both 1-step and 2-step `CRN` and `GRN` iterates (including two-sided `GRN` bounds) for $n \in \{10, 100, 1000\}$ ($K = 2 n^4$), explicitly certifying $f_K(x_2^{\mathrm{CRN}}) / f_K(x_2^{\mathrm{GRN}}) > 10^{14}$ at $n = 1000$.
- **Theorem 5:** Exact rational and $\mathbb{Q}(\sqrt{3})$ verification of all relative-inexactness thresholds ($\theta = \frac{2}{3}, \frac{3}{4}, \frac{1}{3}$ for `CRN`; $\theta = 1 - \frac{1}{\sqrt{3}}, \frac{1}{2}$ for `GRN`), exact signed residuals on all period-2 orbits, explicit execution of the inexact-`GRN` stationary-point rule $g_0 = 0 \Rightarrow s_0 = 0$ together with its necessity check (showing unguarded nonzero steps at $g_0 = 0, H_0 = 0$ strictly ascend), and perturbed-Hessian thresholds ($\delta = \frac{2}{3}, \frac{3}{4}, \frac{1}{6}$), together with knot-by-knot $C^{2,1}_M$ verification of every witness.
- **Negative Controls:** Fail-closed checks confirming that `ldlt_certify_psd` rejects indefinite matrices and returns exact `(L, D, perm)` reconstruction, `QQuad` rejects square discriminants such as $d = 4$, `strict_json_load` and `validate_prior_art_schema` reject malformed/userinfo URLs, bad metadata, and duplicate IDs, `require(False)` raises `ValueError`, the univariate bound $\frac{5}{12}$ fails on $f_{\mathrm{rat}}$, and every phase boundary is strictly violated past its critical value.

Universal quantifiers over arbitrary real Hilbert spaces $\mathcal{H}$, arbitrary $f \in C^{2,1}_M(\mathcal{H})$ / $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$ / $\mathcal{F}_{\mu, M}^{(2)}(\mathcal{H})$, Bochner a.e. differentiability, and asymptotic $k \to \infty$ / $K \to \infty$ statements rest on the analytic proofs in Sections 2–6.

### 7.2 Open Questions

1. **Exact Multivariate CRN Descent Constant $c_d^*$ ($d \ge 2$):** Theorem 1 tightly brackets $c_d^* \in \left[\frac{2}{3\sqrt{3}}, \frac{2\sqrt{2}}{3^{7/4}}\right] \approx [0.38490, 0.41360] < \frac{5}{12}$. Determining the exact value of $c_d^*$ (and whether rotating-direction non-polynomial $C^{2,1}_M$ witnesses lower the upper bound toward the path-variational value $\approx 0.40234$) remains open.
2. **Higher-Dimensional Global Convergence in the Non-Monotone Gaps:** Theorem 2 proves period-2 impossibility in all Hilbert spaces for $\gamma > \frac{1}{4}$ (`CRN`) and $\beta > \frac{1}{8}$ (`GRN`), and global convergence in 1D throughout the non-monotone gaps $\gamma \in (\frac{1}{4}, \frac{1}{3})$ and $\beta \in (\frac{1}{8}, \frac{1}{6})$. Whether global convergence holds in $\mathbb{R}^d$ ($d \ge 2$) throughout the entire non-monotone interval remains open.
3. **Global Gradient Monotonicity in $\mathbb{R}^d$ ($d \ge 2$):** Theorem 3 proves $\|g_{k+1}\| \le \sqrt{2}\|g_k\|$ universally on $\mathcal{F}_{0, M}^{(2)}(\mathcal{H})$ and $\|g_{k+1}\| \le \|g_k\|$ in 1D; pinning down the exact multivariate supremum $\sup_{f \in \mathcal{F}_{0, M}^{(2)}(\mathbb{R}^2)} \|g_{k+1}\| / \|g_k\| \in [1, \sqrt{2}]$ remains open.

---

## References

- Carmon, Y., Duchi, J. C., Hinder, O., & Sidford, A. (2020). Lower bounds for finding stationary points I. *Mathematical Programming*, 184, 71–120 (`arXiv:1710.11606v3`).
- Cartis, C., Gould, N. I. M., & Toint, P. L. (2011a). Adaptive cubic regularisation methods for unconstrained optimization. Part I: motivation, convergence and numerical results. *Mathematical Programming*, 127, 245–295 (`doi:10.1007/s10107-009-0286-5`).
- Cartis, C., Gould, N. I. M., & Toint, P. L. (2011b). Adaptive cubic regularisation methods for unconstrained optimization. Part II: worst-case function- and derivative-evaluation complexity. *Mathematical Programming*, 130, 295–319 (`doi:10.1007/s10107-009-0337-y`).
- Doikov, N., & Grapiglia, G. N. (2023). First and zeroth-order implementations of the regularized Newton method with lazy approximated Hessians. `arXiv:2309.02412v1`.
- Doikov, N., Mishchenko, K., & Nesterov, Y. (2024). Super-universal regularized Newton method. *SIAM Journal on Optimization* (`arXiv:2208.05888v1`).
- Doikov, N., & Nesterov, Y. (2024). Gradient regularization of Newton method with Bregman distances. *Mathematical Programming* (`arXiv:2112.02952v1`).
- Duan, D., & Lyu, H. (2025). Regularized overestimated Newton. `arXiv:2509.21684v2`.
- Fang, S., Marumo, N., & Takeda, A. (2026). Parameter-free cubic-regularized Newton method: sharp complexity and generalized smoothness. `arXiv:2607.10741v1`.
- Ghosh, D. (2025). Cubic regularization of Newton's method for vector optimization. `arXiv:2505.11911v1`.
- Maia, L. F., Nascimento, A. V. B., Santos, P. S. M., & Silva, G. N. (2026). A regularized Hessian-free inexact Newton-type method with global $\mathcal{O}(k^{-2})$ convergence. `arXiv:2604.27406v1`.
- Mishchenko, K. (2023). Regularized Newton method with global $O(1/k^2)$ convergence. *SIAM Journal on Optimization*, 33(3), 1440–1462 (`doi:10.1137/22M1488752`, `arXiv:2112.02089v3`).
- Nesterov, Y. (2008). Accelerating the cubic regularization of Newton's method on convex problems. *Mathematical Programming*, 112, 159–181 (`doi:10.1007/s10107-006-0089-x`).
- Nesterov, Y., & Polyak, B. T. (2006). Cubic regularization of Newton method and its global performance. *Mathematical Programming*, 108, 177–205 (`doi:10.1007/s10107-006-0706-8`).
- Rubbens, A., Bousselmi, N., Hendrickx, J. M., & Glineur, F. (2025). Performance estimation of second-order optimization methods on classes of univariate functions. `arXiv:2506.22764v1`.
- ter Voert, D., & de Klerk, E. (2026). Performance estimation of third-order Newton methods. `arXiv:2609.01001v1`.
- Song, C., Liu, J., & Jiang, Y. (2019). Inexact proximal cubic regularized Newton methods for convex optimization. `arXiv:1902.02388v2`.
- Tsipinakis, N., & Voigt, M. (2026). Global $\mathcal{O}(k^{-2})$ convergence of multilevel gradient-regularized Newton methods. `arXiv:2610.35195v2`.
- Wang, Z., Zhou, Y., Liang, Y., & Lan, G. (2018). A note on inexact condition for cubic regularized Newton's method. `arXiv:1808.07384v1`.
- Zozoulenko, N., Falkowski, D., Cass, T., & Gonon, L. (2026). Affine-invariant cubic Newton with weak learners. `arXiv:2610.33516v1`.
