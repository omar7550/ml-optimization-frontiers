# Complete Resolution of the Dragomir–Taylor–d'Aspremont–Bolte Conjecture on the Failure of Inertia in Relatively-Smooth Bregman Optimization

## 1. Problem Statement and Summary of Results

Let $L > 0$, and let $C \subset \mathbb{R}^n$ be a nonempty closed convex set. Following Dragomir, Taylor, d'Aspremont, and Bolte (*Mathematical Programming* **194**(1–2):41–83, 2022; `arXiv:1911.08510v3`, Section 2), a pair of functions $(f, h)$ belongs to the relatively-smooth class $\mathcal{B}_L(C)$ if:
1. $h : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ is a closed, convex, proper (c.c.p.) kernel function on $C$ ($\overline{\operatorname{dom} h} = C$, $\operatorname{int}\operatorname{dom} h \neq \emptyset$, and $h$ is continuously differentiable and strictly convex on $\operatorname{int}\operatorname{dom} h$);
2. $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ is c.c.p. with $\operatorname{dom} h \subset \operatorname{dom} f$, continuously differentiable on $\operatorname{dom}\nabla h$, and $\arg\min_C f \neq \emptyset$;
3. *(Well-posedness)* For every $\gamma > 0$, $x \in \operatorname{int}\operatorname{dom} h$, and $p \in \mathbb{R}^n$, the Bregman subproblem
   $$\min_{u \in C} \left\{ \langle p, u - x \rangle + \frac{1}{\gamma} D_h(u, x) \right\}, \qquad D_h(u, x) := h(u) - h(x) - \langle \nabla h(x), u - x \rangle,$$
   admits a unique minimizer, which lies in $\operatorname{dom}\nabla h$;
4. *(Relative smoothness)* $Lh - f$ is convex on $\operatorname{dom} h$.

Write $\mathcal{B}_L := \bigcup_{n \ge 1} \bigcup_{C \subset \mathbb{R}^n} \mathcal{B}_L(C)$, and write $\underline{\mathcal{B}_L}(\mathbb{R}^n) \subset \mathcal{B}_L(\mathbb{R}^n)$ for the strict subclass of pairs $(f, h)$ on $C = \mathbb{R}^n$ for which both $f$ and $Lh - f$ are differentiable and strongly convex with globally Lipschitz gradients (hence $h$ is differentiable, strongly convex, and supercoercive, so well-posedness holds automatically).

For a horizon $N \ge 1$, step size $\lambda > 0$, and positive inertia sequence $t = (t_0, t_1, \dots, t_{N-1}) \in (0, \infty)^N$, the **Improved Interior Gradient Algorithm (IGA)** of Auslender and Teboulle (*SIAM J. Optim.* **16**(3):697–725, 2006) — recalled as Algorithm 2 in Dragomir et al. (2022) — initializes $z_0 = x_0 \in \operatorname{int}\operatorname{dom} h$ and iterates for $k = 0, 1, \dots, N - 1$:
$$\begin{aligned}
y_k &= \left(1 - \frac{1}{t_k}\right) x_k + \frac{1}{t_k} z_k, \\
z_{k+1} &= \arg\min_{u \in C} \left\{ \langle \nabla f(y_k), u - y_k \rangle + \frac{1}{\lambda t_k} D_h(u, z_k) \right\}, \\
x_{k+1} &= \left(1 - \frac{1}{t_k}\right) x_k + \frac{1}{t_k} z_{k+1}.
\end{aligned}$$
When $t_k \ge 1$ for all $k$, the weights $1 - 1/t_k \in [0, 1)$ and $1/t_k \in (0, 1]$ define convex combinations, so $y_k, x_{k+1}$ automatically remain inside $C$ and $\operatorname{dom}\nabla h$ (hence $\operatorname{dom} f$). For sub-unit weights $t_k \in (0, 1)$ (analyzed separately in Proposition 4), $1 - 1/t_k < 0$ is an affine extrapolation that can exit $C$ or $\operatorname{dom} f$ unless $C = \mathbb{R}^n$ (or domain feasibility holds). When $C = \mathbb{R}^n$ (or whenever the mirror iterate $z_{k+1}$ lies in the interior of $C$), the mirror update for $z_{k+1}$ is equivalently characterized by the first-order optimality equation
$$\nabla h(z_{k+1}) = \nabla h(z_k) - \lambda t_k \nabla f(y_k).$$
The classical Auslender–Teboulle choice sets $t_0 = 1$ and $t_{k+1} = (1 + \sqrt{1 + 4 t_k^2})/2 \ge 1$, while setting $t_k \equiv 1$ recovers the NoLips / Bregman Gradient method (Bauschke, Bolte, and Teboulle, *Math. Oper. Res.* **42**(2):330–348, 2017).

For any normalization weights $\alpha > 0$ and $\beta \ge 0$, define the exact dimension-free worst-case performance ratio (with the convention $0/0 = 0$ when $x_0 \in \arg\min_C f$, as in Dragomir et al., Section 4.1)
$$\Theta_{\alpha,\beta}(N, L, \lambda, t) := \sup_{\substack{n \ge 1,\; C \subset \mathbb{R}^n \\ (f,h) \in \mathcal{B}_L(C) \\ x_0 \in \operatorname{int}\operatorname{dom} h,\; x_* \in \arg\min_C f \cap \operatorname{dom} h}} \frac{f(x_N) - f(x_*)}{\alpha D_h(x_*, x_0) + \beta \big(f(x_0) - f(x_*)\big)},$$
and let $\Theta_{\alpha,\beta}^{(n)}(N, L, \lambda, t)$ denote the restriction to dimension $n$. Taking $(\alpha, \beta) = (1, 1)$ recovers Dragomir et al.'s IGA normalization $D_h(x_*, x_0) + f(x_0) - f(x_*)$ (eq. `(eq:iga_bound)`), $(\alpha, \beta) = (1, 0)$ recovers the pure Bregman-distance normalization $D_h(x_*, x_0)$, and $(\alpha, \beta) = (L, 1)$ gives the scale-invariant normalization.

### The Open Conjecture of Dragomir, Taylor, d'Aspremont, and Bolte (2022)

In Section 4.5.3 (*"IGA in the general relatively-smooth case: failure of inertia"*), after observing numerically that the semidefinite PEP for IGA over $\mathcal{B}_L$ is unbounded for several choices of $\lambda \in (0, 1/L]$ and sequences $\{t_k\}$ with $t_k > 1$, Dragomir et al. formulate the following conjecture (leaving the stepsize and horizon quantifiers implicit in the prose statement, while the preceding classical smooth-case guarantee eq. `(eq:iga_bound)` / eq. (23) uses $\lambda = \sigma/\tilde{L} = 1/L$ and $(\alpha, \beta) = (1, 1)$):

> **Conjecture (Dragomir–Taylor–d'Aspremont–Bolte, 2022, Section 4.5.3).** *For any sequence $\{t_k\}_{k \ge 0}$ in IGA such that $t_{k_0} > 1$ for some $k_0$, it is not possible to bound $f(x_N) - f_*$ in general over $(f, h) \in \mathcal{B}_L$.*

Throughout this paper, "unbounded" and "blowup" refer strictly to **fixed-horizon worst-case unboundedness across instances** in $\mathcal{B}_L$ (i.e., $\Theta_{\alpha,\beta}(N, L, \lambda, t) = +\infty$ for fixed $N, L, \lambda, t$), never to divergence of a single fixed instance as $N \to \infty$.

### Summary of Main Theorems

We completely resolve this conjecture across all horizons $N \ge 1$, smoothness constants $L > 0$, step sizes $\lambda > 0$, inertia sequences $t \in [1, \infty)^N$ (with Proposition 4 covering $t_k \in (0, 1)$), and normalizations $(\alpha, \beta) \in (0, \infty) \times [0, \infty)$. Write $S_m := \sum_{k=0}^{m-1} \lambda t_k$ for $m = 0, 1, \dots, N$ (with $S_0 := 0$).

1. **Complete Dichotomy and Exact Tight Worst-Case Rates (Theorems 1 and 2).** For any $N \ge 1$, $L > 0$, $\lambda > 0$, $t = (t_0, \dots, t_{N-1}) \in [1, \infty)^N$, and $(\alpha, \beta) \in (0, \infty) \times [0, \infty)$, the fixed-horizon worst-case ratio $\Theta_{\alpha,\beta}(N, L, \lambda, t)$ is finite **if and only if** all three of the following conditions hold:
   - **(F1)** $\lambda t_k \le \frac{1}{L}$ for every $k \in \{0, \dots, N-1\}$;
   - **(F2)** $(t_k - 1)(t_{k+1} - 1) = 0$ for every $k \in \{0, \dots, N-2\}$ (no two consecutive weights strictly exceed $1$; equivalently, $y_k \equiv z_k$ for all $k = 0, \dots, N-1$);
   - **(F4)** if $\beta = 0$, then either $N \ge 2$ or $t_0 = 1$.

   Whenever (F1), (F2), and (F4) hold, the exact tight worst-case value is
   $$\Theta_{\alpha,\beta}(N, L, \lambda, t) = \max\!\left(\frac{1}{\alpha S_N + \beta},\; \frac{1 - 1/t_{N-1}}{\alpha S_{N-1} + \beta}\right)$$
   (where the second branch is $0$ if $t_{N-1} = 1$), attained in the limit by explicit 1D $C^1$ piecewise-quadratic pairs in $\mathcal{B}_L(\mathbb{R})$ (with $h$ strongly convex), and likewise over the strict subclass $\underline{\mathcal{B}_L}(\mathbb{R})$ via the $\rho \downarrow 0$ continuity transfer in Remark 1. Whenever any of (F1), (F2), or (F4) fails, $\Theta_{\alpha,\beta}(N, L, \lambda, t) = +\infty$, witnessed directly in $\mathcal{B}_L(\mathbb{R})$ (and in $\underline{\mathcal{B}_L}(\mathbb{R})$ via Remark 1) when (F1) or (F4) fails, and directly inside $\underline{\mathcal{B}_L}(\mathbb{R}^2)$ when (F2) fails.

2. **Exact Verdict on the Dragomir et al. Conjecture.**
   - **Proved in full for the canonical step size $\lambda = 1/L$:** If $\lambda = 1/L$ and $t_{k_0} > 1$ for even a single $k_0 \in \{0, \dots, N-1\}$, then $\lambda t_{k_0} = t_{k_0}/L > 1/L$, so (F1) fails and $\Theta_{\alpha,\beta}^{(1)}(N, L, 1/L, t) = +\infty$ unconditionally in dimension $n = 1$ (Theorem 2(a)).
   - **Proved in full for every genuinely inertial schedule at every $\lambda > 0$:** For any sequence $t \in [1, \infty)^N$ containing two consecutive weights $t_{k_0} > 1$ and $t_{k_0+1} > 1$ — including Auslender–Teboulle's $t_{k+1} = (1 + \sqrt{1+4t_k^2})/2$ ($N \ge 3$), polynomial schedules $t_k = (k+r)/r$ ($N \ge 3$), and constant $t_k \equiv t > 1$ ($N \ge 2$) — condition (F2) fails and $\Theta_{\alpha,\beta}^{(2)}(N, L, \lambda, t) = +\infty$ for *every* $\lambda > 0$, no matter how small (Theorem 2(b)).
   - **Disproved under the universal-stepsize reading for $\lambda < 1/L$:** For any $\lambda \in (0, 1/L)$, every alternating/isolated sequence satisfying (F1), (F2), and (F4) — for instance, the infinite sequence $t = (1, t_*, 1, t_*, \dots)$ preserving $t_0 = 1$ with $1 < t_* \le \frac{1}{L\lambda}$ (which has $t_k > 1$ for infinitely many $k$ and satisfies (F4) for every $N \ge 1$ and every $\beta \ge 0$) — satisfies the exact $O(1/N)$ worst-case convergence guarantee
     $$f(x_N) - f(x_*) \le \Theta_{\alpha,\beta}(N, L, \lambda, t)\big(\alpha D_h(x_*, x_0) + \beta (f(x_0) - f(x_*))\big)$$
     for every $N \ge 1$ (Theorem 1). Because $\lambda t_k \le 1/L$ forces $S_N \le N/L$, such schedules cannot beat NoLips at $\lambda = 1/L$, consistent with Dragomir et al.'s $\Omega(L/N)$ lower bound.

3. **Sharp 1D vs. 2D Dimension Phase Transition (Theorem 3).** If $t \in [1, \infty)^N$ satisfies $\sum_{k=0}^{N-1} \lambda t_k \le 1/L$, then in dimension $n = 1$ every iterate $x_k, y_k, z_k$ remains trapped in the closed interval between $x_*$ and $x_0$, so $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) \le 1/\beta < +\infty$ for all $\beta > 0$ even when consecutive weights exceed $1$. Thus dimension $n = 2$ in Theorem 2(b) is strictly minimal. Conversely, as soon as a contiguous block $\{k_0, \dots, k_1\}$ with $t_k > 1$ satisfies $\sum_{k=k_0}^{k_1} \lambda t_k > 1/L$, fixed-horizon worst-case unboundedness already holds in dimension $n = 1$: $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = +\infty$.

4. **Sub-Unit Weights $t_k \in (0, 1)$ (Proposition 4).** If $t_{N-1} \in (0, 1)$ (under (F1) and (F2)), then $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = +\infty$ via 1D extrapolation past the minimizer. On the other hand, on $C = \mathbb{R}^n$ (or whenever mirror iterates remain interior), consecutive sub-unit weights summing to $1$ ($t_k + t_{k+1} = 1$) followed by $t_{k+2} = 1$ induce an exact algebraic collapse $y_{k+1} \equiv z_k$ that merges two mirror steps into a single NoLips step of size $\lambda$, yielding a finite exact $O(1/N)$ bound when $\lambda \le 1/L$.

---

## 2. Theorem 1: Exact Worst-Case Rates in the Finite Regime

For constant unit weights $t_k \equiv 1$ (NoLips) with $(\alpha, \beta) = (1, 0)$, Dragomir et al. (2022, Theorem 1, Proposition 1, and Section 4.5.1) established the tight worst-case rate $1/(\lambda N)$ for $\lambda \in (0, 1/L]$, observed the breakdown beyond $\lambda = 1/L$, and constructed the corresponding 1D limiting lower-bound family. Theorem 1 extends this exact analysis to all variable-weight IGA schedules satisfying (F1), (F2), and (F4) under general $(\alpha, \beta)$ normalizations, revealing the two-branch maximum driven by the final convex combination whenever $t_{N-1} > 1$.

**Theorem 1 (Finite-Regime Tight Convergence Rate).**
*Fix $L > 0$, $N \ge 1$, $\lambda > 0$, $(\alpha, \beta) \in (0, \infty) \times [0, \infty)$, and $t = (t_0, \dots, t_{N-1}) \in [1, \infty)^N$ satisfying (F1), (F2), and (F4). Let $S_m := \sum_{k=0}^{m-1} \lambda t_k$ ($S_0 := 0$). Then*
$$\Theta_{\alpha,\beta}(N, L, \lambda, t) = \Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = \max\!\left(\frac{1}{\alpha S_N + \beta},\; \frac{1 - 1/t_{N-1}}{\alpha S_{N-1} + \beta}\right),$$
*where the second term is understood as $0$ when $t_{N-1} = 1$.*

### Proof of Theorem 1

#### Part 1: Upper bound over all $n \ge 1$ and closed convex $C \subset \mathbb{R}^n$

First we verify that (F2) forces $y_k = z_k$ for all $k \in \{0, \dots, N-1\}$. For $k = 0$, $z_0 = x_0$ gives $y_0 = (1 - 1/t_0)x_0 + (1/t_0)x_0 = z_0$. For any $k \ge 1$, by (F2) either $t_k = 1$ (so $y_k = 0 \cdot x_k + 1 \cdot z_k = z_k$) or $t_{k-1} = 1$ (so $x_k = 0 \cdot x_{k-1} + 1 \cdot z_k = z_k$, hence $y_k = (1 - 1/t_k)z_k + (1/t_k)z_k = z_k$).

Consequently, setting $\alpha_k := \lambda t_k \in (0, 1/L]$ (by (F1)), the sequence $\{z_k\}_{k=0}^N$ obeys the variable-stepsize Bregman Gradient (NoLips) update
$$z_{k+1} = \arg\min_{u \in C} \left\{ \langle \nabla f(z_k), u - z_k \rangle + \frac{1}{\alpha_k} D_h(u, z_k) \right\}, \qquad k = 0, \dots, N-1.$$
First-order optimality on the closed convex set $C$ yields
$$\langle \alpha_k \nabla f(z_k) + \nabla h(z_{k+1}) - \nabla h(z_k), u - z_{k+1} \rangle \ge 0 \qquad \forall u \in C \cap \operatorname{dom} h.$$

1. **Monotone descent of $f(z_k)$.** Setting $u = z_k$ gives
   $$\alpha_k \langle \nabla f(z_k), z_{k+1} - z_k \rangle \le -\langle \nabla h(z_{k+1}) - \nabla h(z_k), z_{k+1} - z_k \rangle = -D_h(z_{k+1}, z_k) - D_h(z_k, z_{k+1}).$$
   Since $Lh - f$ is convex and $L \le 1/\alpha_k$,
   $$\begin{aligned}
   f(z_{k+1}) &\le f(z_k) + \langle \nabla f(z_k), z_{k+1} - z_k \rangle + L D_h(z_{k+1}, z_k) \\
   &\le f(z_k) + \langle \nabla f(z_k), z_{k+1} - z_k \rangle + \frac{1}{\alpha_k} D_h(z_{k+1}, z_k) \\
   &\le f(z_k) - \frac{1}{\alpha_k} D_h(z_k, z_{k+1}) \le f(z_k).
   \end{aligned}$$
   Writing $\Delta_m := f(z_m) - f(x_*)$ for $m = 0, \dots, N$, we have $\Delta_0 \ge \Delta_1 \ge \dots \ge \Delta_N \ge 0$.

2. **Telescoping three-point bound.** Setting $u = x_* \in \arg\min_C f \cap \operatorname{dom} h$ and using convexity of $f$ together with the Bregman three-point identity $\langle \nabla h(z_k) - \nabla h(z_{k+1}), z_{k+1} - x_* \rangle + D_h(z_{k+1}, z_k) = D_h(x_*, z_k) - D_h(x_*, z_{k+1})$, we obtain
   $$\begin{aligned}
   \alpha_k \Delta_{k+1}
   &\le \alpha_k \big(f(z_k) - f(x_*) + \langle \nabla f(z_k), z_{k+1} - z_k \rangle\big) + D_h(z_{k+1}, z_k) \\
   &\le \alpha_k \langle \nabla f(z_k), z_{k+1} - x_* \rangle + D_h(z_{k+1}, z_k) \\
   &\le \langle \nabla h(z_k) - \nabla h(z_{k+1}), z_{k+1} - x_* \rangle + D_h(z_{k+1}, z_k) \\
   &= D_h(x_*, z_k) - D_h(x_*, z_{k+1}).
   \end{aligned}$$
   Summing over $k = 0, \dots, N - 1$ and using $\Delta_{k+1} \ge \Delta_{N-1}$ for all $k \le N - 2$ along with $D_h(x_*, z_N) \ge 0$ gives
   $$S_{N-1} \Delta_{N-1} + \alpha_{N-1} \Delta_N \le \sum_{k=0}^{N-2} \alpha_k \Delta_{k+1} + \alpha_{N-1} \Delta_N \le D_h(x_*, x_0).$$
   Combining this with $\Delta_{N-1} \le \Delta_0 = f(x_0) - f(x_*)$ weighted by $\alpha > 0$ and $\beta \ge 0$ yields
   $$(\alpha S_{N-1} + \beta) \Delta_{N-1} + \alpha \alpha_{N-1} \Delta_N \le \alpha D_h(x_*, x_0) + \beta (f(x_0) - f(x_*)) =: B.$$

3. **Final iterate $x_N$.** Let $\theta := \max\!\left(\frac{1}{\alpha S_N + \beta},\; \frac{1 - 1/t_{N-1}}{\alpha S_{N-1} + \beta}\right)$ (finite by (F4), since $\alpha S_{N-1} + \beta > 0$ whenever $t_{N-1} > 1$).
   - If $t_{N-1} = 1$, then $x_N = z_N$, so $f(x_N) - f(x_*) = \Delta_N$. Using $\Delta_{N-1} \ge \Delta_N$ and $S_{N-1} + \alpha_{N-1} = S_N$, we get $(\alpha S_N + \beta)\Delta_N \le B$, hence $f(x_N) - f(x_*) \le \frac{B}{\alpha S_N + \beta} = \theta B$.
   - If $t_{N-1} > 1$, then either $N = 1$ (so $x_0 = z_0$) or $N \ge 2$ (so $t_{N-2} = 1$ by (F2), hence $x_{N-1} = z_{N-1}$). In either case $x_N = (1 - 1/t_{N-1})z_{N-1} + (1/t_{N-1})z_N$, and convexity of $f$ gives
     $$f(x_N) - f(x_*) \le \left(1 - \frac{1}{t_{N-1}}\right)\Delta_{N-1} + \frac{1}{t_{N-1}}\Delta_N.$$
     Define
     $$c_1 := \theta(\alpha S_{N-1} + \beta) - \left(1 - \frac{1}{t_{N-1}}\right), \qquad c_2 := \theta(\alpha S_N + \beta) - 1.$$
     By the definition of $\theta$, both $c_1 \ge 0$ and $c_2 \ge 0$, and direct expansion using $S_N - S_{N-1} = \alpha_{N-1}$ yields the exact nonnegative identity
     $$\theta\big((\alpha S_{N-1} + \beta)\Delta_{N-1} + \alpha \alpha_{N-1}\Delta_N\big) - \left(\left(1 - \frac{1}{t_{N-1}}\right)\Delta_{N-1} + \frac{1}{t_{N-1}}\Delta_N\right) = c_1 (\Delta_{N-1} - \Delta_N) + c_2 \Delta_N \ge 0.$$
     *(Check: the coefficient of $\Delta_{N-1}$ on the right is $c_1 = \theta(\alpha S_{N-1}+\beta) - (1 - 1/t_{N-1})$, and the coefficient of $\Delta_N$ is $c_2 - c_1 = \theta \alpha \alpha_{N-1} - 1/t_{N-1}$.)*
     Hence $f(x_N) - f(x_*) \le \theta B$, proving $\Theta_{\alpha,\beta}(N, L, \lambda, t) \le \theta$.

#### Part 2: Matching 1D $C^1$ strongly-convex lower-bound witnesses

For any parameters $\delta \in (0, 1/3)$, $\eta > 0$, $\varepsilon \in (0, 1)$, and target slope $S \ge 0$, define the exact $C^1$ piecewise-quadratic functions $f, h : \mathbb{R} \to \mathbb{R}$ anchored at $f(0) = f'(0) = h(0) = h'(0) = 0$ on the knot grid $0 < \delta < 1 - \delta < 1$ via their piecewise-constant second derivatives:

| Interval | $f''(x)$ | $h''(x)$ |
|---|---|---|
| $(-\infty, 0]$ | $\varepsilon$ | $\varepsilon / L$ |
| $[0, \delta]$ | $1 / \delta$ | $1 / (L\delta)$ |
| $[\delta, 1 - \delta]$ | $0$ | $\eta$ |
| $[1 - \delta, 1]$ | $0$ | $S/\delta$ if $S > 0$, else $\eta$ |
| $[1, +\infty)$ | $0$ | $1$ |

On every interval, $h''(x) \ge \mu_h > 0$ — where $\mu_h := \min(\varepsilon/L,\, 1/(L\delta),\, \eta,\, S/\delta,\, 1)$ if $S > 0$ and $\mu_h := \min(\varepsilon/L,\, 1/(L\delta),\, \eta,\, 1)$ if $S = 0$ — and $0 \le f''(x) \le L h''(x)$. Thus $h$ is $C^1(\mathbb{R})$ and $\mu_h$-strongly convex (hence strictly convex and supercoercive, satisfying Assumption 1(iii)), $f$ is $C^1(\mathbb{R})$ convex with global minimizer $x_* = 0$ ($f'(0) = 0$), and $Lh - f$ is convex. Hence $(f, h) \in \mathcal{B}_L(\mathbb{R})$.

Evaluate the initial quantities at $x_0 = 1$:
- $f(1) - f(0) = \int_0^1 f'(s)\,ds = \frac{\delta}{2} + (1 - \delta) = 1 - \frac{\delta}{2}$.
- $h'(1) = \frac{1}{L} + \eta(1 - 2\delta) + \tilde{S}$, where $\tilde{S} := S$ if $S > 0$ and $\tilde{S} := \eta \delta$ if $S = 0$.
- $D_h(0, 1) = \int_0^1 (h'(1) - h'(s))\,ds$:
  - on $[0, \delta]$, $h'(1) - h'(s) \le \frac{1}{L} + \tilde{S} + \eta$, contributing $O(\delta)$;
  - on $[\delta, 1 - \delta]$, $h'(1) - h'(s) = \tilde{S} + \eta(1 - \delta - s)$, contributing $(1 - 2\delta)\tilde{S} + O(\eta)$;
  - on $[1 - \delta, 1]$, $0 \le h'(1) - h'(s) \le \tilde{S}$, contributing $O(\delta)$.
  Thus $D_h(0, 1) = S + O(\delta + \eta)$ as $\delta, \eta \to 0^+$.

We apply this construction with two choices of $S$:

- **Witness 1 ($S = S_N > 0$).** At $z_0 = 1$, $h'(z_0) = \frac{1}{L} + \eta(1 - 2\delta) + S_N$. By induction on $k = 0, \dots, N$, since $y_k = z_k$ and $h'(z_k) = \frac{1}{L} + \eta(1 - 2\delta) + (S_N - S_k) \in [h'(1 - \delta), h'(1)]$, we have $z_k \in [1 - \delta, 1]$ and hence $f'(y_k) = 1$ for every $k = 0, \dots, N-1$. In particular $z_{N-1}, z_N \in [1 - \delta, 1]$, so $x_N \in [1 - \delta, 1]$ and $f(x_N) - f(0) \ge f(1 - \delta) = 1 - \frac{3\delta}{2}$. Letting $\delta, \eta \to 0^+$ yields
  $$\frac{f(x_N) - f(0)}{\alpha D_h(0, 1) + \beta (f(1) - f(0))} = \frac{1 - O(\delta)}{\alpha(S_N + O(\delta + \eta)) + \beta(1 - O(\delta))} \longrightarrow \frac{1}{\alpha S_N + \beta}.$$

- **Witness 2 ($S = S_{N-1} \ge 0$, when $t_{N-1} > 1$).** Choose $0 < \eta < \min(\lambda t_{N-1}, 1/(2L))$. For $k = 0, \dots, N - 1$, the exact same induction gives $z_k \in [1 - \delta, 1]$ with $z_{N-1} = 1 - \delta$ (or $z_0 = 1$ if $N = 1$, in which case $S_0 = 0$) and $h'(z_{N-1}) = \frac{1}{L} + \eta(1 - c\delta)$ (where $c = 1$ if $N = 1$ and $c = 2$ if $N > 1$). At the final step $k = N - 1$, since $f'(z_{N-1}) = 1$, $\lambda t_{N-1} \le 1/L$, and $0 < \eta(1 - c\delta) < \eta < \lambda t_{N-1}$,
  $$h'(z_N) = \frac{1}{L} - \lambda t_{N-1} + \eta(1 - c\delta) \in \left(0, \frac{1}{L}\right)$$
  (even at the boundary $\lambda t_{N-1} = 1/L$). Because $h'$ maps $[0, \delta]$ bijectively onto $[0, 1/L]$, we have $z_N \in (0, \delta)$. Thus
  $$x_N = \left(1 - \frac{1}{t_{N-1}}\right) z_{N-1} + \frac{1}{t_{N-1}} z_N \ge \left(1 - \frac{1}{t_{N-1}}\right)(1 - \delta).$$
  For $\delta$ small enough that $x_N > \delta$, we obtain $f(x_N) - f(0) = x_N - \frac{\delta}{2} \ge 1 - \frac{1}{t_{N-1}} - O(\delta)$, so letting $\delta, \eta \to 0^+$ gives
  $$\frac{f(x_N) - f(0)}{\alpha D_h(0, 1) + \beta (f(1) - f(0))} \longrightarrow \frac{1 - 1/t_{N-1}}{\alpha S_{N-1} + \beta}.$$

Combining both witnesses gives $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) \ge \theta$, completing the proof of Theorem 1. $\square$

**Remark 1 (Transfer of 1D Piecewise-Quadratic Witnesses into the Strict Subclass $\underline{\mathcal{B}_L}(\mathbb{R})$).**
*The explicit 1D piecewise-quadratic pairs $(f, h) \in \mathcal{B}_L(\mathbb{R})$ constructed in Theorem 1, Theorem 2(a)/(c), Theorem 3(2), and Proposition 4(1) have strongly convex $h$ ($\inf h'' =: \mu_h > 0$) and bounded piecewise-constant curvatures $0 \le f'' \le L h''$, with affine pieces where $f'' = 0$ or $(Lh - f)'' = 0$. To transfer any finite-horizon value or fixed-horizon unboundedness to the strict subclass $\underline{\mathcal{B}_L}(\mathbb{R})$ (where both $f$ and $Lh - f$ are differentiable, strongly convex, and have globally Lipschitz gradients), fix any $\rho > 0$ and define*
$$f_\rho(x) := f(x) + \frac{\rho}{2}(x - x_*)^2, \qquad h_\rho(x) := h(x) + \frac{\rho}{L}(x - x_*)^2.$$
*Then $f_\rho, h_\rho \in C^1(\mathbb{R})$ satisfy $f_\rho'(x_*) = 0$, $f_\rho'' = f'' + \rho \ge \rho > 0$, $(L h_\rho - f_\rho)'' = (Lh'' - f'') + \rho \ge \rho > 0$, and bounded second derivatives, so $(f_\rho, h_\rho) \in \underline{\mathcal{B}_L}(\mathbb{R})$. Because $h_\rho'(u) = h'(u) + \frac{2\rho}{L}(u - x_*)$ is $\mu_h$-strongly monotone, for every $s \in \mathbb{R}$ the mirror inverses $z := (h')^{-1}(s)$ and $z_\rho := (h_\rho')^{-1}(s)$ satisfy*
$$\mu_h |z_\rho - z| \le |h'(z_\rho) - h'(z)| = \frac{2\rho}{L}|z_\rho - x_*| \implies |z_\rho - z| \le \frac{2\rho}{L\mu_h}\big(|z - x_*| + |z_\rho - z|\big),$$
*so $(h_\rho')^{-1} \to (h')^{-1}$ uniformly on bounded intervals as $\rho \downarrow 0$ (as does $f_\rho' \to f'$). By finite induction over $k = 0, \dots, N-1$, the fixed-horizon IGA iterates $(x_k^{(\rho)}, y_k^{(\rho)}, z_k^{(\rho)})$ and performance ratio converge continuously to those of $(f, h)$ as $\rho \downarrow 0$. Hence every 1D supremum and 1D fixed-horizon unboundedness theorem proved over $\mathcal{B}_L(\mathbb{R})$ holds identically over $\underline{\mathcal{B}_L}(\mathbb{R})$.*

---

## 3. Theorem 2: Complete Unboundedness Characterization

**Theorem 2 (Failure of Inertia — Exact Unboundedness).**
*Fix $L > 0$, $N \ge 1$, $\lambda > 0$, $(\alpha, \beta) \in (0, \infty) \times [0, \infty)$, and $t = (t_0, \dots, t_{N-1}) \in [1, \infty)^N$.*
1. **(Failure of (F1) — 1D blowup, unconditional):** *If there exists $k_0 \in \{0, \dots, N-1\}$ with $\lambda t_{k_0} > 1/L$ (in particular, if $\lambda = 1/L$ and $t_{k_0} > 1$), then $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = +\infty$.*
2. **(Failure of (F2) — 2D smooth strongly-convex blowup for all $\lambda > 0$):** *If there exists $k_0 \in \{0, \dots, N-2\}$ with $t_{k_0} > 1$ and $t_{k_0+1} > 1$, then $\Theta_{\alpha,\beta}^{(2)}(N, L, \lambda, t) = +\infty$ (witnessed inside $\underline{\mathcal{B}_L}(\mathbb{R}^2)$).*
3. **(Failure of (F4) — 1D blowup):** *If $\beta = 0$, $N = 1$, and $t_0 > 1$, then $\Theta_{\alpha,0}^{(1)}(1, L, \lambda, t) = +\infty$.*

### Proof of Theorem 2(a) (Failure of (F1) in 1D)

Let $k_0 \in \{0, \dots, N-1\}$ satisfy $\lambda t_{k_0} > 1/L$, and set $\delta := \frac{1}{2}(\lambda t_{k_0} - 1/L) > 0$, $\tau := 10^{-4}$ (any fixed $\tau > 0$ suffices), $P := \sum_{k=0}^{k_0 - 1} \lambda t_k$, and
$$c := \frac{1}{2 \max\!\left(1,\; L \sum_{j=k_0+1}^{N-1} \lambda t_j\right)} \in \left(0, \frac{1}{2}\right].$$
For any $\varepsilon \in (0, 1)$, define the $C^1$ piecewise-quadratic pair $(f_\varepsilon, h_\varepsilon)$ on the knot grid $-\tau < 0$, anchored at $x_* = -\tau$ with $f_\varepsilon(-\tau) = f_\varepsilon'(-\tau) = h_\varepsilon(-\tau) = 0$ and $h_\varepsilon'(-\tau) = -1/L$, by:

| Interval | $f_\varepsilon''(x)$ | $h_\varepsilon''(x)$ |
|---|---|---|
| $(-\infty, -\tau]$ | $c L \varepsilon$ | $\varepsilon$ |
| $[-\tau, 0]$ | $1 / \tau$ | $1 / (L\tau)$ |
| $[0, +\infty)$ | $0$ | $1$ |

Because $h_\varepsilon''(x) \ge \min(\varepsilon, 1/(L\tau), 1) > 0$, $0 \le f_\varepsilon''(x) \le L h_\varepsilon''(x)$ everywhere, and $f_\varepsilon'(-\tau) = 0$, we have $(f_\varepsilon, h_\varepsilon) \in \mathcal{B}_L(\mathbb{R})$ with global minimizer $x_* = -\tau$.

Initialize at $x_0 = z_0 := P + \delta > 0$. Notice that $f_\varepsilon$ and $h_\varepsilon$ on $[-\tau, +\infty)$ are **completely independent of $\varepsilon$**, so both $D_{h_\varepsilon}(-\tau, x_0) > 0$ and $f_\varepsilon(x_0) - f_\varepsilon(-\tau) > 0$ are positive constants independent of $\varepsilon$.

- **Steps $k = 0, \dots, k_0 - 1$:** By induction, $z_k = \delta + \sum_{j=k}^{k_0 - 1} \lambda t_j \ge \delta > 0$, and since $t_j \ge 1$ for all $j$, every convex combination $x_k, y_k$ also satisfies $x_k, y_k \ge \delta > 0$, so $f_\varepsilon'(y_k) = 1$ and $h_\varepsilon'(z_{k+1}) = h_\varepsilon'(z_k) - \lambda t_k$. Thus $z_{k_0} = \delta > 0$, $x_{k_0} \ge \delta$, and $y_{k_0} \ge \delta > 0$.
- **Step $k = k_0$:** Since $y_{k_0} > 0$, $f_\varepsilon'(y_{k_0}) = 1$, so
  $$h_\varepsilon'(z_{k_0+1}) = h_\varepsilon'(z_{k_0}) - \lambda t_{k_0} = \delta - \lambda t_{k_0} = -\frac{1}{L} - \delta < -\frac{1}{L} = h_\varepsilon'(-\tau).$$
  Inverting $h_\varepsilon'(z) = -\frac{1}{L} + \varepsilon(z + \tau)$ on $(-\infty, -\tau]$ gives the exact overshoot
  $$z_{k_0+1} + \tau = -\frac{\delta}{\varepsilon}.$$
  Write $w_k := -(z_k + \tau)$ and $u_k := -(x_k + \tau)$. Then $w_{k_0+1} = \delta/\varepsilon$, and
  $$u_{k_0+1} = \frac{1}{t_{k_0}} w_{k_0+1} - \left(1 - \frac{1}{t_{k_0}}\right)(x_{k_0} + \tau) \in \left[\frac{\delta}{2 t_{k_0} \varepsilon},\; \frac{\delta}{\varepsilon}\right]$$
  for all $\varepsilon < \frac{\delta}{2 t_{k_0}(x_{k_0} + \tau)}$.
- **Steps $k = k_0 + 1, \dots, N - 1$:** We prove by induction that for every $k \in \{k_0+1, \dots, N\}$,
  $$w_k \in \left[\frac{1}{2} w_{k_0+1},\; w_{k_0+1}\right] \quad \text{and} \quad u_k \in \left[\frac{1}{2 t_{k_0}} w_{k_0+1},\; w_{k_0+1}\right],$$
  with $w_k = w_{k_0+1} - \sum_{j=k_0+1}^{k-1} c L \lambda t_j \cdot (-(y_j + \tau))$.
  The base case $k = k_0 + 1$ holds above. For the induction step, since $t_k \ge 1$ and $u_k, w_k > 0$, the query point $y_k$ satisfies $-(y_k + \tau) = (1 - 1/t_k)u_k + (1/t_k)w_k \in (0, w_{k_0+1}]$, so $y_k < -\tau$ and $f_\varepsilon'(y_k) = c L \varepsilon (y_k + \tau) = -c L \varepsilon (-(y_k + \tau))$. Define the candidate value
  $$\tilde{w}_{k+1} := w_k - c L \lambda t_k \cdot \big(-(y_k + \tau)\big).$$
  Then $\tilde{w}_{k+1} \le w_k \le w_{k_0+1}$, and summing from $k_0 + 1$ using $-(y_j + \tau) \le w_{k_0+1}$ and the definition of $c$ yields
  $$\tilde{w}_{k+1} = w_{k_0+1} - \sum_{j=k_0+1}^{k} c L \lambda t_j \cdot \big(-(y_j + \tau)\big) \ge w_{k_0+1}\left(1 - c L \sum_{j=k_0+1}^{k} \lambda t_j\right) \ge \frac{1}{2} w_{k_0+1} > 0.$$
  Hence the candidate point $\tilde{z}_{k+1} := -\tau - \tilde{w}_{k+1}$ lies strictly in the negative branch $(-\infty, -\tau)$, where $h_\varepsilon'(z) = -\frac{1}{L} + \varepsilon(z + \tau)$, so
  $$h_\varepsilon'(\tilde{z}_{k+1}) = -\frac{1}{L} - \varepsilon \tilde{w}_{k+1} = -\frac{1}{L} - \varepsilon w_k + c L \varepsilon \lambda t_k \big(-(y_k + \tau)\big) = h_\varepsilon'(z_k) - \lambda t_k f_\varepsilon'(y_k).$$
  By strict monotonicity of $h_\varepsilon'$ on $\mathbb{R}$, $z_{k+1} = \tilde{z}_{k+1}$ uniquely (so $w_{k+1} = \tilde{w}_{k+1}$). Finally, $u_{k+1} = (1 - 1/t_k)u_k + (1/t_k)w_{k+1}$ is a convex combination of $u_k$ and $w_{k+1}$, and since $t_{k_0} \ge 1$, both bounds on $u_{k+1}$ follow immediately.

At $k = N$, $x_N + \tau = -u_N \le -\frac{\delta}{2 t_{k_0} \varepsilon}$, so
$$f_\varepsilon(x_N) - f_\varepsilon(-\tau) = \frac{1}{2} c L \varepsilon u_N^2 \ge \frac{c L \delta^2}{8 t_{k_0}^2 \varepsilon} \longrightarrow +\infty \qquad (\varepsilon \to 0^+),$$
while $\alpha D_{h_\varepsilon}(-\tau, x_0) + \beta (f_\varepsilon(x_0) - f_\varepsilon(-\tau))$ is constant and positive. Hence $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = +\infty$. $\square$

### Proof of Theorem 2(b) (Failure of (F2) in 2D via Smooth Strongly-Convex Interpolation)

Let $k_0 \in \{0, \dots, N-2\}$ be the **last** index such that $t_{k_0} > 1$ and $t_{k_0+1} > 1$. Denote by $I$ the finite set of canonical symbolic IGA point labels obtained from $\{*, x_0, \dots, x_N, z_0, \dots, z_N, y_0, \dots, y_{N-1}\}$ after identifying only those points that are identically equal as affine combinations of the free basis $(x_0, z_1, \dots, z_N)$ (e.g., $z_0 \equiv x_0$, $y_0 \equiv x_0$, and $y_k \equiv z_k$ whenever $t_k = 1$ or $t_{k-1} = 1$). We verify two structural lemmas.

**Lemma 1 (Canonical Distinctness of $y_{k_0+1}$ and Polynomial Separation).**
*For every $t = (t_0, \dots, t_{N-1}) \in [1, \infty)^N$:*
1. *If $t_{k_0} > 1$ and $t_{k_0+1} > 1$, then $y_{k_0+1}$ is canonically distinct in $I$ from $*$, $z_k$ ($0 \le k \le N$), $x_k$ ($0 \le k \le N$), and $y_k$ ($k \neq k_0+1$).*
2. *Consider IGA applied to the 1D quadratic pair $f_1(u) = \frac{a}{2} u^2$, $h_1(u) = \frac{1}{2} u^2$ from $u_0 = 1$, producing polynomials $P_p(a)$ ($p \in I$) in $a$. For every pair of distinct canonical labels $p \neq q$ in $I$, the difference $P_p(a) - P_q(a)$ is a nonzero polynomial in $a$ of degree at most $N$. Consequently, there exists a rational $a \in (0, L)$ (in fact all but at most $\binom{|I|}{2} N$ values in $(0, L)$) for which $\{P_p(a)\}_{p \in I}$ are pairwise distinct.*

*Proof of Lemma 1.*
For part (1), express each iterate as a convex combination of the free basis $(z_0, z_1, \dots, z_N)$ (with $z_0 = x_0$). By induction on $k$, the maximum index $j$ with nonzero weight on $z_j$ in $x_k$, $y_k$, and $z_k$ is $k$, and the weight of $z_{k_0+1}$ in $x_{k_0+1}$ is $\frac{1}{t_{k_0}} \in (0, 1)$, whereas its weight in $y_{k_0+1} = (1 - \frac{1}{t_{k_0+1}}) x_{k_0+1} + \frac{1}{t_{k_0+1}} z_{k_0+1}$ is
$$w_{z_{k_0+1}}(y_{k_0+1}) = \left(1 - \frac{1}{t_{k_0+1}}\right)\frac{1}{t_{k_0}} + \frac{1}{t_{k_0+1}} = 1 - \left(1 - \frac{1}{t_{k_0}}\right)\left(1 - \frac{1}{t_{k_0+1}}\right) \in \left(\frac{1}{t_{k_0}}, 1\right).$$
All points from steps $k \le k_0$ have weight $0$ on $z_{k_0+1}$; $z_{k_0+1}$ has weight $1$; $x_{k_0+1}$ has weight $1/t_{k_0}$; and all points from steps $k \ge k_0 + 2$ have nonzero weight on some $z_j$ with $j \ge k_0 + 2$. Hence $y_{k_0+1}$ is canonically distinct from every other label in $I$.

For part (2), the quadratic IGA recurrence is $P_*(a) \equiv 0$, $P_{x_0}(a) = P_{z_0}(a) \equiv 1$, and
$$P_{y_k}(a) = \left(1 - \frac{1}{t_k}\right)P_{x_k}(a) + \frac{1}{t_k}P_{z_k}(a), \quad P_{z_{k+1}}(a) = P_{z_k}(a) - \lambda t_k a P_{y_k}(a), \quad P_{x_{k+1}}(a) = (1 - \lambda a) P_{y_k}(a).$$
First, by induction on $k$, every $p \in \{x_k, y_k, z_k\}$ has exact degree $k$ in $a$ with strictly positive leading coefficient in $(-\lambda a)^k$: if $e_k, d_k > 0$ are the leading coefficients of $P_{x_k}, P_{z_k}$, then $r_k := (1 - 1/t_k)e_k + (1/t_k)d_k > 0$ is the leading coefficient of $P_{y_k}$, $d_{k+1} = t_k r_k > 0$, and $e_{k+1} = r_k > 0$. Thus any two points from different steps $j < k$ have distinct degrees and hence $P_p \not\equiv P_q$; and since $P_p(0) = 1 \neq 0 = P_*(0)$, no iterate coincides with $*$.

Second, write $P_p(a) = 1 - \lambda a \, c(p) + O(a^2)$, where $c(x_0) = c(z_0) = 0$ and
$$c(y_k) = \left(1 - \frac{1}{t_k}\right)c(x_k) + \frac{1}{t_k}c(z_k), \qquad c(z_{k+1}) = c(z_k) + t_k, \qquad c(x_{k+1}) = c(y_k) + 1.$$
By induction on $k$, $c(x_k) \le c(y_k) \le c(z_k)$, with $c(z_{k+1}) - c(x_{k+1}) = (c(z_k) - c(y_k)) + (t_k - 1) \ge 0$, strict whenever $t_k > 1$ (which is precisely when $x_{k+1} \not\equiv z_{k+1}$). Consequently, whenever $t_{k-1} > 1$ and $t_k > 1$, we have $c(x_k) < c(y_k) < c(z_k)$ strictly; whenever $t_{k-1} = 1$ or $t_k = 1$, $y_k \equiv z_k$, and if $t_{k-1} > 1$ then $c(x_k) < c(z_k)$. Therefore all canonically distinct points at the same step $k$ have strictly distinct $a^1$ coefficients, so $P_p \not\equiv P_q$ for every $p \neq q \in I$. Since each nonzero polynomial of degree $\le N$ has at most $N$ roots, at most $\binom{|I|}{2} N$ values of $a \in (0, L)$ cause any collision. $\square$

**Step 1 (Explicit 1D nonsmooth recession ray).** Fix any scaling parameter $M > 0$ and $B := 1$, and define
$$D := 2 B \sum_{k=k_0+2}^{N-1} \lambda t_k + B > 0, \qquad C := \max(B,\; L \lambda t_{k_0} B) > 0, \qquad A := \frac{\lambda t_{k_0} B + B/L + D}{\lambda t_{k_0+1}} > 0.$$
Define two convex functions $f^{(2)}, d^{(2)} : \mathbb{R} \to \mathbb{R}$ and $h^{(2)} := (f^{(2)} + d^{(2)})/L$:
$$f^{(2)}(v) := A \max(v, 0) + B \max(-v, 0), \qquad d^{(2)}(v) := C \max(v, 0) + \frac{L D}{2 M} (\max(-v, 0))^2.$$
Then $L h^{(2)} - f^{(2)} = d^{(2)}$ is convex, $\partial f^{(2)}(0) = [-B, A]$, $\partial d^{(2)}(0) = [0, C]$, and for all $v < 0$, $(f^{(2)})'(v) = -B$, $(d^{(2)})'(v) = \frac{LD}{M}v$, and $(h^{(2)})'(v) = -\frac{B}{L} + \frac{D}{M}v$.

Assign coordinates and subgradients $(v_p, g_p^{(2)}, s_p^{(2)})$ for $p \in I$ as follows (setting $f_p^{(2)} := f^{(2)}(v_p)$ and $h_p^{(2)} := h^{(2)}(v_p)$):
- Set $v_p = 0$ for $*$ and all $x_k, z_k, y_k$ with $k \le k_0 + 1$, with $(g_p^{(2)}, s_p^{(2)}) = (0, 0)$ except at three distinguished canonical labels:
  1. $g_{y_{k_0}}^{(2)} = -B$ (with $s_{y_{k_0}}^{(2)} = 0$, so $L s - g = B \in [0, C]$; valid whether or not $y_{k_0} \equiv z_{k_0}$);
  2. $s_{z_{k_0+1}}^{(2)} = \lambda t_{k_0} B$ and $g_{z_{k_0+1}}^{(2)} = 0$ (so $L s - g = L \lambda t_{k_0} B \in [0, C]$);
  3. $g_{y_{k_0+1}}^{(2)} = A$ and $s_{y_{k_0+1}}^{(2)} = A / L$ (so $L s - g = 0 \in [0, C]$; conflict-free by Lemma 1(1)).
- At step $k_0 + 1$, $s_{z_{k_0+1}}^{(2)} - \lambda t_{k_0+1} g_{y_{k_0+1}}^{(2)} = \lambda t_{k_0} B - \lambda t_{k_0+1} A = -\frac{B}{L} - D = (h^{(2)})'(-M)$. Set
  $$v_{z_{k_0+2}} := -M, \qquad v_{x_{k_0+2}} := -\frac{M}{t_{k_0+1}},$$
  with $g_p^{(2)} = -B$ and $s_p^{(2)} = (h^{(2)})'(v_p)$.
- For $k = k_0 + 2, \dots, N - 1$ (if $k_0 + 2 \le N - 1$): because $k_0$ is the *last* consecutive pair with weights exceeding $1$, we have $t_{k_0+2} = 1$ and no two consecutive weights in $\{k_0+2, \dots, N-1\}$ exceed $1$; hence $y_k \equiv z_k$ for every $k \ge k_0 + 2$. Define recursively
  $$v_{z_{k+1}} := -M\left(1 - \frac{B}{D}\sum_{j=k_0+2}^{k} \lambda t_j\right) \in \left[-M, -\frac{M}{2}\right], \qquad v_{x_{k+1}} := \left(1 - \frac{1}{t_k}\right) v_{x_k} + \frac{1}{t_k} v_{z_{k+1}} \in \left[-M, -\frac{M}{2}\right],$$
  with $g_p^{(2)} = -B$ and $s_p^{(2)} = (h^{(2)})'(v_p) = -\frac{B}{L} + \frac{D}{M} v_p$. Since $s_{z_{k+1}}^{(2)} = s_{z_k}^{(2)} + \lambda t_k B = s_{z_k}^{(2)} - \lambda t_k g_{y_k}^{(2)}$, every mirror update and affine combination holds identically!

Moreover, because $g_p^{(2)} \in \partial f^{(2)}(v_p)$ and $L s_p^{(2)} - g_p^{(2)} \in \partial d^{(2)}(v_p)$ for every $p \in I$, the convexity of $f^{(2)}$ and $d^{(2)}$ guarantees for ALL $p, q \in I$:
$$f_p^{(2)} - f_q^{(2)} - g_q^{(2)}(v_p - v_q) \ge 0, \qquad (L h_p^{(2)} - f_p^{(2)}) - (L h_q^{(2)} - f_q^{(2)}) - (L s_q^{(2)} - g_q^{(2)})(v_p - v_q) \ge 0,$$
while $D_{h^{(2)}}(v_*, v_{x_0}) = 0$, $f^{(2)}(v_{x_0}) - f^{(2)}(v_*) = 0$, and $f^{(2)}(v_{x_N}) - f^{(2)}(v_*) = -B v_{x_N} \ge \min\!\left(\frac{1}{2}, \frac{1}{t_{N-1}}\right) B M$.

**Step 2 (2D lifting into $\underline{\mathcal{B}_L}(\mathbb{R}^2)$).** Choose a rational $a \in (0, L)$ given by Lemma 1(2) so that the 1D quadratic trajectory $(u_p, f_p^{(1)}, g_p^{(1)}, h_p^{(1)}, s_p^{(1)})_{p \in I}$ on $f_1(u) = \frac{a}{2}u^2$, $h_1(u) = \frac{1}{2}u^2$ from $u_0 = 1$ has pairwise distinct coordinates $u_p \neq u_q$ ($p \neq q \in I$). Form the 2D direct-sum dataset $\{(X_p, F_p, G_p, H_p, S_p)\}_{p \in I} \subset \mathbb{R}^2 \times \mathbb{R} \times \mathbb{R}^2 \times \mathbb{R} \times \mathbb{R}^2$:
$$X_p := (u_p, v_p), \quad F_p := f_p^{(1)} + f_p^{(2)}, \quad G_p := (g_p^{(1)}, g_p^{(2)}), \quad H_p := h_p^{(1)} + h_p^{(2)}, \quad S_p := (s_p^{(1)}, s_p^{(2)}).$$
Then:
1. $X_p \neq X_q$ for all $p \neq q \in I$ (already separated in the first coordinate), and $G_* = (0, 0)$.
2. Every affine IGA relation ($y_k, x_{k+1}$) and mirror equation ($S_{z_{k+1}} = S_{z_k} - \lambda t_k G_{y_k}$) holds componentwise.
3. For every $p \neq q \in I$, both interpolation inequalities are **strict**:
   $$F_p - F_q - \langle G_q, X_p - X_q \rangle = \frac{a}{2}(u_p - u_q)^2 + \big(f_p^{(2)} - f_q^{(2)} - g_q^{(2)}(v_p - v_q)\big) > 0,$$
   $$(L H_p - F_p) - (L H_q - F_q) - \langle L S_q - G_q, X_p - X_q \rangle = \frac{L - a}{2}(u_p - u_q)^2 + \big(d_p^{(2)} - d_q^{(2)} - (L s_q^{(2)} - g_q^{(2)})(v_p - v_q)\big) > 0.$$
4. By Corollary 2 and Proposition 1 of Dragomir et al. (2022) — themselves relying on the smooth strongly-convex interpolation theorem of Taylor, Hendrickx, and Glineur (*Math. Program.* **161**, 2017, Theorem 4) — there exist differentiable, strongly convex, globally Lipschitz-gradient functions $f, d : \mathbb{R}^2 \to \mathbb{R}$ interpolating $\{(X_p, F_p, G_p)\}_{p \in I}$ and $\{(X_p, L H_p - F_p, L S_p - G_p)\}_{p \in I}$, respectively. Setting $h := (f + d)/L$ yields $(f, h) \in \underline{\mathcal{B}_L}(\mathbb{R}^2) \subset \mathcal{B}_L(\mathbb{R}^2)$ with unique global minimizer $X_* = (0, 0)$ on which IGA generates the exact trajectory $\{X_{x_k}, X_{y_k}, X_{z_k}\}$.
5. Finally, $D_h(X_*, X_0) = \frac{1}{2}$ and $f(X_0) - f(X_*) = \frac{a}{2}$ are strictly independent of $M$, whereas
   $$\frac{f(X_{x_N}) - f(X_*)}{\alpha D_h(X_*, X_0) + \beta (f(X_0) - f(X_*))} \ge \frac{2 \min(1/2, 1/t_{N-1}) B M}{\alpha + \beta a} \longrightarrow +\infty \qquad (M \to +\infty).$$
Thus $\Theta_{\alpha,\beta}^{(2)}(N, L, \lambda, t) = +\infty$. $\square$

### Proof of Theorem 2(c) (Failure of (F4) in 1D)

When $\beta = 0$, $N = 1$, and $t_0 > 1$: if $\lambda t_0 > 1/L$ then Theorem 2(a) already gives $+\infty$. If $\lambda t_0 \le 1/L$, Witness 2 of Theorem 1 with $S = S_0 = 0$ and $\eta = \delta \to 0^+$ satisfies $D_h(0, 1) = O(\delta)$ while $f(x_1) - f(0) \ge 1 - \frac{1}{t_0} - O(\delta)$, so $(f(x_1) - f(0))/D_h(0, 1) = \Omega((1 - 1/t_0)/\delta) \to +\infty$. $\square$

---

## 4. Theorem 3: Sharp 1D vs. 2D Dimension Phase Transition

**Theorem 3 (Dimension Separation).**
*Fix $L > 0$, $N \ge 1$, $\lambda > 0$, and $t = (t_0, \dots, t_{N-1}) \in [1, \infty)^N$.*
1. **(1D Trapping Theorem):** *If $\sum_{k=0}^{N-1} \lambda t_k \le \frac{1}{L}$, then for every closed interval $C \subset \mathbb{R}$, every $(f, h) \in \mathcal{B}_L(C)$, every $x_0 \in \operatorname{int}\operatorname{dom} h$, and every $x_* \in \arg\min_C f$, all IGA iterates $x_k, y_k, z_k$ ($0 \le k \le N$) lie in the closed interval between $x_*$ and $x_0$. In particular, $f(x_N) - f(x_*) \le f(x_0) - f(x_*)$, so for every $\alpha \ge 0$ and $\beta > 0$,*
   $$\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) \le \frac{1}{\beta} < +\infty.$$
2. **(1D Contiguous-Block Blowup):** *If there exist indices $0 \le k_0 \le k_1 \le N - 1$ such that $t_k > 1$ for all $k \in \{k_0, \dots, k_1\}$ and $\sum_{k=k_0}^{k_1} \lambda t_k > \frac{1}{L}$, then for every $(\alpha, \beta) \in (0, \infty) \times [0, \infty)$,*
   $$\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = +\infty.$$

### Proof of Theorem 3

**Part (1).** By reflection $x \mapsto -x$ if necessary, assume $x_* \le x_0$. If $x_* = x_0$, then $x_0$ minimizes $f$ on $C$, so $x_k = y_k = z_k = x_*$ for all $k$. Assume $x_* < x_0$. Since $C \subset \mathbb{R}$ is a closed interval, $\operatorname{dom}\nabla h$ is a subinterval of $C$ containing $x_0 \in \operatorname{int}\operatorname{dom} h$ and every mirror iterate $z_k$ (Assumption 1(iii)); by convexity of $\operatorname{dom}\nabla h$ and $t_k \ge 1$, every convex combination $x_k, y_k$ also lies in $\operatorname{dom}\nabla h$, where both $f$ and $h$ are continuously differentiable (Assumption 1(i)–(ii)). Moreover, because $x_*$ minimizes $f$ on $C$, $0 \le f'(u) \le f'(x_0)$ for all $u \in (x_*, x_0] \cap \operatorname{dom}\nabla h$ (and $f'(x_*) \ge 0$ if $x_* \in \operatorname{dom}\nabla h$).

We prove by induction on $k = 0, \dots, N$ that
$$x_* \le z_k \le x_0, \qquad x_* \le x_k \le x_0, \qquad \text{and} \qquad h'(z_k) \ge h'(x_0) - S_k f'(x_0).$$
The base case $k = 0$ ($S_0 = 0$) is immediate. Assume the claim holds at $k \le N - 1$. Since $t_k \ge 1$, $y_k = (1 - 1/t_k)x_k + (1/t_k)z_k \in [x_*, x_0] \cap \operatorname{dom}\nabla h$, so $0 \le f'(y_k) \le f'(x_0)$.

By first-order optimality of $z_{k+1} = \arg\min_{u \in C} \{ \lambda t_k f'(y_k) u + h(u) - h'(z_k) u \}$,
$$\big(\lambda t_k f'(y_k) + h'(z_{k+1}) - h'(z_k)\big)(u - z_{k+1}) \ge 0 \qquad \forall u \in C.$$
Since $x_0 \in \operatorname{int}\operatorname{dom} h \subset C$, if $z_{k+1} > x_0$ then testing $u = x_0$ would yield $\lambda t_k f'(y_k) + h'(z_{k+1}) - h'(z_k) \le 0$, contradicting $\lambda t_k f'(y_k) \ge 0$ and $h'(z_{k+1}) > h'(x_0) \ge h'(z_k)$ (strict monotonicity of $h'$); hence $z_{k+1} \le x_0$. Moreover, testing $u = x_0$ when $z_{k+1} < x_0$ (or using $h'(z_{k+1}) = h'(x_0)$ if $z_{k+1} = x_0$) gives
$$h'(z_{k+1}) \ge h'(z_k) - \lambda t_k f'(y_k) \ge h'(x_0) - S_k f'(x_0) - \lambda t_k f'(x_0) = h'(x_0) - S_{k+1} f'(x_0).$$

To verify $z_{k+1} \ge x_*$: if $x_* = \inf C$, then $z_{k+1} \in C$ immediately implies $z_{k+1} \ge x_*$. Otherwise $x_* > \inf C$, so $x_* \in \operatorname{int} C$, which implies $\lim_{u \downarrow x_*} f'(u) = 0$ (since $f$ is convex and minimized at $x_* \in \operatorname{int} C$). By convexity of $Lh - f$ on $\operatorname{dom} h$, for every $u \in (x_*, x_0)$,
$$L\big(h'(x_0) - h'(u)\big) \ge f'(x_0) - f'(u) \implies h'(u) \le h'(x_0) - \frac{1}{L}\big(f'(x_0) - f'(u)\big).$$
Letting $u \downarrow x_*$ yields $\lim_{u \downarrow x_*} h'(u) \le h'(x_0) - \frac{1}{L} f'(x_0)$. Since $S_{k+1} \le S_N \le 1/L$ and $f'(x_0) \ge 0$, we obtain
$$h'(z_{k+1}) \ge h'(x_0) - S_{k+1} f'(x_0) \ge h'(x_0) - \frac{1}{L} f'(x_0) \ge \lim_{u \downarrow x_*} h'(u),$$
forcing $z_{k+1} \ge x_*$ by strict monotonicity of $h'$. Finally, $x_{k+1} = (1 - 1/t_k)x_k + (1/t_k)z_{k+1} \in [x_*, x_0]$, completing the induction. Since $f$ is convex with minimizer $x_*$, $f$ is non-decreasing on $[x_*, x_0]$, so $f(x_N) - f(x_*) \le f(x_0) - f(x_*)$.

**Part (2).** Shrinking $k_1$ if necessary, assume $k_1$ is the smallest index $\ge k_0$ with $\sum_{k=k_0}^{k_1} \lambda t_k > 1/L$. If $k_1 = k_0$, then $\lambda t_{k_0} > 1/L$ and Theorem 2(a) applies directly. Assume $k_1 > k_0$ and $\lambda t_k \le 1/L$ for all $k \in \{k_0, \dots, k_1\}$. Set
$$\sigma := \sum_{k=k_0}^{k_1} \lambda t_k - \frac{1}{L} > 0, \qquad \delta := \min\!\left(\frac{\sigma}{2},\; \frac{\lambda t_{k_0}}{2}\right) > 0, \qquad \tau := \frac{\delta}{4}\prod_{k=k_0}^{k_1}\left(1 - \frac{1}{t_k}\right) > 0,$$
$$c := \frac{1}{2 \max\!\left(1,\; L \sum_{j=k_1+1}^{N-1} \lambda t_j\right)} \in \left(0, \frac{1}{2}\right], \qquad P := \sum_{k=0}^{k_0-1} \lambda t_k, \qquad x_0 := P + \delta.$$
Use the exact same $C^1$ piecewise-quadratic pair $(f_\varepsilon, h_\varepsilon) \in \mathcal{B}_L(\mathbb{R})$ on knots $-\tau < 0$ from Theorem 2(a). As before, for $k = 0, \dots, k_0$, we have $z_k, x_k, y_k \ge \delta > 0$ and $z_{k_0} = \delta$.

Now trace the block $k = k_0, \dots, k_1$ by induction: for every $k \in \{k_0, \dots, k_1\}$,
1. $h_\varepsilon'(z_k) = \delta - \sum_{j=k_0}^{k-1} \lambda t_j \in (-1/L, \delta]$ (since $\sum_{j=k_0}^{k-1} \lambda t_j \le 1/L$ by minimality of $k_1$, and $\delta > 0$), so $z_k \ge -\tau$;
2. $x_k \ge \delta \prod_{j=k_0}^{k-1}(1 - 1/t_j) - \tau$ (verified by induction since $x_{k+1} = (1 - 1/t_k)x_k + (1/t_k)z_{k+1} \ge (1 - 1/t_k)(\delta \prod_{j=k_0}^{k-1}(1 - 1/t_j) - \tau) - \frac{\tau}{t_k} = \delta \prod_{j=k_0}^{k}(1 - 1/t_j) - \tau$);
3. $y_k = (1 - 1/t_k)x_k + (1/t_k)z_k \ge \delta \prod_{j=k_0}^{k}(1 - 1/t_j) - \tau \ge 3\tau > 0$!

Because $y_k > 0$ throughout the entire block $k \in \{k_0, \dots, k_1\}$, we have $f_\varepsilon'(y_k) = 1$ at every step of the block, and at $k = k_1$:
$$h_\varepsilon'(z_{k_1+1}) = \delta - \sum_{j=k_0}^{k_1} \lambda t_j = -\frac{1}{L} - (\sigma - \delta) \le -\frac{1}{L} - \frac{\sigma}{2} < -\frac{1}{L} = h_\varepsilon'(-\tau).$$
Hence $z_{k_1+1} + \tau = -(\sigma - \delta)/\varepsilon \le -\sigma/(2\varepsilon)$. By the exact same post-overshoot induction as in Theorem 2(a) (starting at $k_1 + 1$ with our choice of $c$), $-(x_N + \tau) \ge \frac{\sigma}{4 t_{k_1} \varepsilon}$ for all sufficiently small $\varepsilon > 0$, so $f_\varepsilon(x_N) - f_\varepsilon(-\tau) = \Omega(1/\varepsilon) \to +\infty$ while the initial denominator is constant and positive. $\square$

---

## 5. Proposition 4: Sub-Unit Weights $t_k \in (0, 1)$

**Proposition 4 (Sub-Unit Extrapolation Blowup and Algebraic Collapse).**
*Fix $L > 0$, $N \ge 1$, $\lambda > 0$, and $(\alpha, \beta) \in (0, \infty) \times [0, \infty)$.*
1. *(Final-step extrapolation blowup):* *If $t \in (0, \infty)^N$ satisfies $t_{N-1} \in (0, 1)$ together with (F1) and (F2), then $\Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = +\infty$.*
2. *(Algebraic collapse):* *Consider IGA on $C = \mathbb{R}^n$ (or on any closed convex $C \subset \mathbb{R}^n$ for which $y_{k+1}, x_{k+1}, x_{k+2} \in \operatorname{dom}\nabla h$ and the mirror updates satisfy the interior-gradient equality $\nabla h(z_{j+1}) = \nabla h(z_j) - \lambda t_j \nabla f(y_j)$). If $t_k, t_{k+1} \in (0, 1)$ satisfy $t_k + t_{k+1} = 1$, $t_{k+2} = 1$, and all other steps have $t_j = 1$ (with $\lambda \le 1/L$), then $y_{k+1} \equiv z_k$ identically for every $(f, h) \in \mathcal{B}_L(\mathbb{R}^n)$, and the two updates at steps $k, k+1$ collapse into a single NoLips step $\nabla h(z_{k+2}) = \nabla h(z_k) - \lambda \nabla f(z_k)$, yielding the finite exact rate*
   $$\sup_{(f,h) \in \mathcal{B}_L(\mathbb{R}^n)} \frac{f(x_N) - f(x_*)}{\alpha D_h(x_*, x_0) + \beta (f(x_0) - f(x_*))} = \frac{1}{\alpha S_N + \beta} < +\infty.$$

### Proof of Proposition 4

**Part (1).** Under (F2), $y_k = z_k$ for all $k \in \{0, \dots, N-1\}$ and $x_{N-1} = z_{N-1}$ (since $t_{N-1} \neq 1$, either $N = 1$ so $x_0 = z_0$, or $N \ge 2$ so $t_{N-2} = 1$ and $x_{N-1} = z_{N-1}$). Set
$$\delta := \frac{1 - t_{N-1}}{8} \in \left(0, \frac{1}{8}\right), \qquad \eta := \frac{1}{2} \lambda t_{N-1} > 0.$$
For any $M > 0$, modify Witness 2 of Theorem 1 (with $S = S_{N-1}$) solely on the negative half-line $(-\infty, 0]$ by setting $f''(x) = M$ and $h''(x) = M/L$ on $(-\infty, 0]$. Then $(f, h) \in \mathcal{B}_L(\mathbb{R})$ with $x_* = 0$, and both $D_h(0, 1)$ and $f(1) - f(0)$ depend only on $[0, 1]$ and are strictly independent of $M$.

Trace the iterates: for $k = 0, \dots, N-1$, $z_k \in [1 - \delta, 1]$ with $z_{N-1} = 1$ if $N = 1$ ($c := 1$) and $z_{N-1} = 1 - \delta$ if $N > 1$ ($c := 2$), and $h'(z_{N-1}) = \frac{1}{L} + \eta(1 - c\delta)$ with $f'(z_{N-1}) = 1$. At the final step $k = N - 1$, since $\lambda t_{N-1} \le 1/L$ (by (F1)), $1 - c\delta \in (3/4, 1)$, and $\eta = \frac{1}{2}\lambda t_{N-1}$,
$$0 < \left(\frac{1}{L} - \lambda t_{N-1}\right) + \eta(1 - c\delta) = h'(z_N) < \frac{1}{L} - \frac{1}{2}\lambda t_{N-1} < \frac{1}{L}.$$
Since $h'$ maps $(0, \delta)$ bijectively onto $(0, 1/L)$, we have $z_N \in (0, \delta)$ strictly in both the $N = 1$ and $N > 1$ cases (even for arbitrarily small $\lambda > 0$). Because $t_{N-1} \in (0, 1)$ and $z_{N-1} \ge 1 - \delta$,
$$x_N = \left(1 - \frac{1}{t_{N-1}}\right) z_{N-1} + \frac{1}{t_{N-1}} z_N < -\frac{1 - t_{N-1}}{t_{N-1}}(1 - \delta) + \frac{\delta}{t_{N-1}} = \frac{-(1 - t_{N-1}) + \delta(2 - t_{N-1})}{t_{N-1}} < -\frac{1 - t_{N-1}}{2 t_{N-1}} < 0,$$
using $\delta(2 - t_{N-1}) < 2\delta = \frac{1 - t_{N-1}}{4} < \frac{1 - t_{N-1}}{2}$. Thus $f(x_N) - f(0) = \frac{M}{2} x_N^2 \ge \frac{M}{8}\left(\frac{1 - t_{N-1}}{t_{N-1}}\right)^2 \to +\infty$ as $M \to +\infty$, while $\alpha D_h(0, 1) + \beta (f(1) - f(0))$ is constant and positive.

**Part (2).** Since $x_k = z_k$, we have $x_{k+1} = (1 - \frac{1}{t_k})z_k + \frac{1}{t_k} z_{k+1}$, and hence
$$y_{k+1} = \left(1 - \frac{1}{t_{k+1}}\right)\left[\left(1 - \frac{1}{t_k}\right) z_k + \frac{1}{t_k} z_{k+1}\right] + \frac{1}{t_{k+1}} z_{k+1} = z_k$$
because $\left(1 - \frac{1}{t_{k+1}}\right)\frac{1}{t_k} + \frac{1}{t_{k+1}} = \frac{t_k + t_{k+1} - 1}{t_k t_{k+1}} = 0$. Therefore $\nabla f(y_{k+1}) = \nabla f(z_k)$, so the interior-gradient mirror updates satisfy
$$\nabla h(z_{k+2}) = \nabla h(z_{k+1}) - \lambda t_{k+1} \nabla f(z_k) = \nabla h(z_k) - \lambda(t_k + t_{k+1})\nabla f(z_k) = \nabla h(z_k) - \lambda \nabla f(z_k).$$
Since $t_{k+2} = 1$, $y_{k+2} = z_{k+2}$ and $x_{k+3} = z_{k+3}$, so $x_{k+1}$ and $x_{k+2}$ are discarded and the algorithm produces the exact same $x_N$ as $(N - 1)$ steps of NoLips with constant stepsize $\lambda \le 1/L$ (note $S_N = (N-1)\lambda$), whose exact tight rate is $1/(\alpha S_N + \beta)$ by Theorem 1. $\square$

---

## 6. Exact Rational Verification

All four theorems, propositions, and the strict-subclass transfer remark are independently verified in exact rational arithmetic (`fractions.Fraction`, zero floating-point literals or calls, zero `assert` statements, safe under `python3 -I -O`) by the companion script `verify.py`, which checks:
- Exact nonnegative algebraic upper-bound identities and matching 1D $C^1$ piecewise-quadratic Witnesses 1 and 2 across 17 finite-regime configurations (Theorem 1);
- Exact 1D $C^1$ piecewise-quadratic $O(1/\varepsilon)$ fixed-horizon blowup across 7 `(F1)`-violating configurations including canonical Auslender–Teboulle at $\lambda = 1/L$ (Theorem 2(a));
- Full $O(|I|^2)$ Taylor–Hendrickx–Glineur (2017) smooth strongly-convex interpolation certification for both $f$ and $Lh - f$ on 2D direct-sum datasets across 6 `(F2)`-violating configurations including $\lambda = 1/(100L)$ and rational Auslender–Teboulle schedules (Theorem 2(b));
- Exact 1D $C^1$ fixed-horizon blowup for $\beta = 0, N = 1, t_0 > 1$ (Theorem 2(c));
- Both halves of the 1D vs. 2D dimension phase transition (Theorem 3);
- Both sub-unit extrapolation blowup across 5 cases (including the ultra-small-step cases $L = N = 1, \lambda = 10^{-5}, t_0 = 1/2$ and $L = 1, N = 2, \lambda = 10^{-5}, t = (1, 1/2)$) and algebraic collapse $t_k + t_{k+1} = 1$ (Proposition 4); and
- Explicit exact rational verification of the $\rho \downarrow 0$ transfer into the strict subclass $\underline{\mathcal{B}_L}(\mathbb{R})$ (Remark 1).

## References

1. R.-A. Dragomir, A. B. Taylor, A. d'Aspremont, and J. Bolte. *Optimal complexity and certification of Bregman first-order methods*. Mathematical Programming, 194(1–2):41–83, 2022 (published online April 21, 2021). DOI: `10.1007/s10107-021-01618-1`, `arXiv:1911.08510v3`.
2. A. Auslender and M. Teboulle. *Interior gradient and proximal methods for convex and conic optimization*. SIAM Journal on Optimization, 16(3):697–725, 2006. DOI: `10.1137/s1052623403427823`.
3. H. H. Bauschke, J. Bolte, and M. Teboulle. *A descent lemma beyond Lipschitz gradient continuity: First-order methods revisited and applications*. Mathematics of Operations Research, 42(2):330–348, 2017. DOI: `10.1287/moor.2016.0817`.
4. H. Lu, R. M. Freund, and Y. E. Nesterov. *Relatively smooth convex optimization by first-order methods, and applications*. SIAM Journal on Optimization, 28(1):333–354, 2018. DOI: `10.1137/16m1099546`.
5. A. B. Taylor, J. M. Hendrickx, and F. Glineur. *Smooth strongly convex interpolation and exact worst-case performance of first-order methods*. Mathematical Programming, 161(1–2):307–345, 2017. DOI: `10.1007/s10107-016-1009-3`.
6. F. Hanzely, P. Richtárik, and L. Xiao. *Accelerated Bregman proximal gradient methods for relatively smooth convex optimization*. Computational Optimization and Applications, 79(2):405–440, 2021. DOI: `10.1007/s10589-021-00273-8`.
