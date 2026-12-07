# Exact Tight Step-Size Convergence Frontier for Generalized-Extrapolation Condat–Vũ Primal–Dual Splitting

## 1. Problem Statement and Main Results

Let $\mathcal{H}$ and $\mathcal{G}$ be real Hilbert spaces with canonical inner products $\langle \cdot, \cdot \rangle$ and induced norms $\|\cdot\|$, and let $K : \mathcal{H} \to \mathcal{G}$ be a bounded linear operator with operator norm $M := \|K\| \ge 0$ and adjoint $K^* : \mathcal{G} \to \mathcal{H}$. We study the **Condat–Vũ primal–dual splitting algorithm** (Condat 2013; Vũ 2013) with general extrapolation parameter $\theta \in \mathbb{R}$ and positive step sizes $\tau, \sigma > 0$, applied to two classical formulations:

1. **General monotone inclusion ($\theta = 1$):** Find $(x_\star, y_\star) \in \mathcal{H} \times \mathcal{G}$ satisfying the primal–dual inclusion
   $$
   0 \in A(x_\star) + C(x_\star) + K^* y_\star, \qquad 0 \in B^{-1}(y_\star) - K x_\star,
   \tag{MI}
   $$
   where $A : \mathcal{H} \rightrightarrows \mathcal{H}$ and $B : \mathcal{G} \rightrightarrows \mathcal{G}$ are maximally monotone operators and $C : \mathcal{H} \to \mathcal{H}$ is $L^{-1}$-cocoercive ($L > 0$), i.e.,
   $$
   \langle C(u) - C(v),\, u - v \rangle \ge \frac{1}{L}\|C(u) - C(v)\|^2 \qquad \forall u, v \in \mathcal{H},
   $$
   or $C$ is constant ($L = 0$). The Condat–Vũ iteration is
   $$
   \begin{aligned}
   x_{k+1} &= J_{\tau A}\bigl(x_k - \tau C(x_k) - \tau K^* y_k\bigr), \\
   y_{k+1} &= J_{\sigma B^{-1}}\bigl(y_k + \sigma K\bigl(x_{k+1} + \theta(x_{k+1} - x_k)\bigr)\bigr),
   \end{aligned}
   \tag{CV}
   $$
   where $J_{\gamma T} := (\operatorname{Id} + \gamma T)^{-1}$ denotes the resolvent of a maximally monotone operator $T$.

2. **Convex composite optimization (all $\theta \in \mathbb{R}$):**
   $$
   \min_{x \in \mathcal{H}} \; f(x) + g(x) + h(Kx),
   \qquad
   \min_{x \in \mathcal{H}} \max_{y \in \mathcal{G}} \; \mathcal{L}(x, y) := f(x) + g(x) + \langle Kx, y \rangle - h^*(y),
   \tag{OPT}
   $$
   where $f : \mathcal{H} \to \mathbb{R}$ is convex and differentiable with $L$-Lipschitz continuous gradient ($L \ge 0$), $g : \mathcal{H} \to (-\infty, +\infty]$ and $h : \mathcal{G} \to (-\infty, +\infty]$ are proper, convex, and lower semicontinuous, and $h^*$ is the Fenchel conjugate of $h$. Setting $A = \partial g$, $B = \partial h$ (so $B^{-1} = \partial h^*$), and $C = \nabla f$ reduces (MI) to the Karush–Kuhn–Tucker (KKT) saddle-point conditions
   $$
   -\nabla f(x_\star) - K^* y_\star \in \partial g(x_\star), \qquad K x_\star \in \partial h^*(y_\star),
   \tag{KKT}
   $$
   and reduces (CV) to the proximal-gradient primal–dual iteration
   $$
   \begin{aligned}
   x_{k+1} &= \operatorname{prox}_{\tau g}\bigl(x_k - \tau \nabla f(x_k) - \tau K^* y_k\bigr), \\
   y_{k+1} &= \operatorname{prox}_{\sigma h^*}\bigl(y_k + \sigma K\bigl(x_{k+1} + \theta(x_{k+1} - x_k)\bigr)\bigr).
   \end{aligned}
   \tag{CV-OPT}
   $$

Throughout, assume the solution set $Z \subset \mathcal{H} \times \mathcal{G}$ of (MI) (resp. (KKT)) is nonempty, and define the two dimensionless step-size parameters and the frontier slack:
$$
\alpha := \frac{\tau L}{2} \ge 0,
\qquad
\beta := \tau \sigma \|K\|^2 \ge 0,
\qquad
\Delta(\theta, \alpha, \beta) := 4(1 - \alpha) - (2\theta + 1)\beta.
$$

### Context and Open Barrier

Since Condat (2013, *JOTA*, Theorem 3.1; alongside Vũ 2013, *Adv. Comput. Math.*, Theorem 3.1, eq. (3.2), which gave a distinct resolvent-parameter sufficient condition), the standard norm-only convergence condition for unrelaxed Condat–Vũ ($\theta = 1$) on the unrestricted three-operator class has been
$$
\frac{\tau L}{2} + \tau \sigma \|K\|^2 < 1
\qquad\Longleftrightarrow\qquad
\alpha + \beta < 1.
$$
Chambolle and Pock (2016) established $O(1/K)$ ergodic primal–dual gap rates under the halved smooth step-size condition $2\alpha + \beta \le 1$, and Dai and Yan (2026, Table 1 and Section 4.1) removed the halving on $\alpha$ to recover $O(1/K)$ restricted primal–dual gap rates on $\alpha + \beta < 1$, still constrained by Condat's 2013 line $\alpha + \beta < 1$ (see also Yao Li and Ming Yan 2024, Table 1/2, which retain Condat's line for Condat–Vũ while enlarging related methods, and Condat et al. 2023, Theorem 7.2, which gives a geometry-dependent improvement for quadratic smooth terms).

Two important specialized precedents exist on strict subclasses of (OPT):
- **Equality-constrained subclass ($h = \iota_{\{0\}}$, $\theta = 1$):** Zhi Li and Ming Yan (2021, *Adv. Comput. Math.* 47(1), article 9, DOI `10.1007/s10444-020-09840-9`, `arXiv:1711.06785`, Algorithm (9), Remark 3, and Section 2.5) proved the exact tight line $\alpha + \frac{3}{4}\beta < 1$ (and its scalar sharpness polynomial $p(-1) = 4 - 4\alpha - 3\beta$) for PDFP$^2$O/PAPC. At $\theta = 1$ and $h = \iota_{\{0\}}$, setting $w_k := \sigma K x_k - y_k$ transforms (CV-OPT) identically into
  $$
  x_{k+1} = \operatorname{prox}_{\tau g}\bigl((I - \tau\sigma K^* K) x_k + \tau K^* w_k - \tau \nabla f(x_k)\bigr),
  \qquad
  w_{k+1} = w_k - \sigma K x_{k+1},
  $$
  which coincides with their Algorithm (9) after swapping the primal and dual roles; thus their theorem settles $\alpha + \frac{3}{4}\beta < 1$ on the smooth equality-constrained subclass $h = \iota_{\{0\}}$ at $\theta = 1$.
- **Zero-smooth-term subclass ($f \equiv 0$, i.e. $L = 0$, Chambolle–Pock / PDHG):** Yao Li and Ming Yan (2024) and Ma et al. (2023) enlarged $\beta < 1$ to $\beta < 4/3$ for $\theta = 1$, and Banert, Upadhyaya, and Giselsson (2023/2026) established the tight step-size bound $\beta < 4/(2\theta + 1)$ for all $\theta > 1/2$ in Hilbert spaces (with Upadhyaya 2026 proving $\beta < 12/7$ at $\theta = 1/2$ and a non-tight $h = 1$ bound for $0 < \theta < 1/2$).

For the **unrestricted three-operator / general maximally monotone inclusion class** of Condat–Vũ (arbitrary maximally monotone $A, B$ and cocoercive $C$ at $\theta = 1$, and arbitrary nonsmooth proper closed convex $g, h$ with $L$-smooth $f$ for general $\theta$), neither the uniform enlargement beyond $\alpha + \beta < 1$ at $\theta = 1$ nor any convergence or gap theory for unmodified $\theta \neq 1$ had been established.

We resolve both problems completely for the unrestricted operator class and prove that the exact sharp step-size stability frontier for all $\theta \ge 1/2$ is the straight line
$$
\frac{\tau L}{2} + \frac{2\theta + 1}{4}\,\tau\sigma\|K\|^2 < 1
\qquad\Longleftrightarrow\qquad
\Delta(\theta, \alpha, \beta) = 4(1 - \alpha) - (2\theta + 1)\beta > 0.
$$

### Main Theorems

**Theorem 1 (Standard Condat–Vũ, $\theta = 1$: Exact Tight Frontier for General Monotone Inclusions and Restricted Primal–Dual Gaps).**
Let $\theta = 1$, $\tau, \sigma > 0$, $L \ge 0$, $M = \|K\| \ge 0$, and assume $\alpha = \frac{\tau L}{2} < 1$ and $\alpha + \frac{3}{4}\beta \le 1$ (equivalently $\Delta(1, \alpha, \beta) = 4(1 - \alpha) - 3\beta \ge 0$). Let $(x_k, y_k)_{k \ge 0}$ be generated by (CV) from any $(x_0, y_0) \in \mathcal{H} \times \mathcal{G}$, and let $(x_\star, y_\star) \in Z$ be any solution of (MI). Define the four-term quadratic Lyapunov functional
$$
V_k^{(1)} := \frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{1}{2\sigma}\|y_k - y_\star + \sigma K(x_{k+1} - x_k)\|^2 + \frac{2 - \alpha}{4\tau}\|x_{k+1} - x_k\|^2 - \frac{5\sigma}{16}\|K(x_{k+1} - x_k)\|^2.
$$
Then $V_k^{(1)} \ge 0$ for all $k \ge 0$, with the exact coercivity lower bounds
$$
V_k^{(1)} \ge \frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{8 - 4\alpha - 5\beta}{16\tau}\|x_{k+1} - x_k\|^2,
\qquad
V_k^{(1)} \ge \frac{8 - 4\alpha - 5\beta}{8 - 4\alpha + 3\beta}\cdot\frac{1}{2\sigma}\|y_k - y_\star\|^2,
$$
where $8 - 4\alpha - 5\beta \ge \frac{4 + 8\alpha}{3} > 0$, and the exact one-step descent inequality (for $L > 0$; when $L = 0$, the two $C$-squares vanish identically) holds for every $k \ge 0$:
$$
\begin{aligned}
V_{k+1}^{(1)} - V_k^{(1)} \le{}& -\frac{1}{2\sigma}\Bigl\|y_{k+1} - y_k - \sigma K\Bigl(d_k - \tfrac{1}{2} d_{k+1}\Bigr)\Bigr\|^2 \\
&- \frac{1}{L}\Bigl\|C(x_{k+1}) - C(x_\star) + \frac{L}{2} d_{k+1}\Bigr\|^2 - \frac{1}{2L}\Bigl\|C(x_{k+1}) - C(x_k) + \frac{L}{2}(d_{k+1} - d_k)\Bigr\|^2 \\
&- \frac{4(1 - \alpha) - \beta}{32\tau}\|d_{k+1} + d_k\|^2 - \frac{3\bigl(4(1 - \alpha) - 3\beta\bigr)}{32\tau}\|d_{k+1} - d_k\|^2,
\end{aligned}
$$
where $d_k := x_{k+1} - x_k$. Consequently:
1. **(Weak sequential convergence on the exact open triangle):** Whenever $\alpha + \frac{3}{4}\beta < 1$, $(x_k, y_k)$ converges weakly in $\mathcal{H} \times \mathcal{G}$ to a solution $(\bar x, \bar y) \in Z$ of (MI).
2. **(Asymptotic 2-step regularity on the exact boundary):** Whenever $\alpha + \frac{3}{4}\beta = 1$ with $\alpha < 1$, the sequence $(\|x_{k+2} - x_k\|^2)_{k \ge 0}$ is summable, so $\|x_{k+2} - x_k\| \to 0$ as $k \to \infty$.
3. **(Restricted $O(1/K)$ ergodic primal–dual gap rate on the entire enlarged region):** In the convex optimization setting (OPT) with $\alpha + \frac{3}{4}\beta < 1$, let $\bar x_K := \frac{1}{K}\sum_{k=0}^{K-1} x_{k+1}$ and $\bar y_K := \frac{1}{K}\sum_{k=0}^{K-1} y_{k+1}$. Then for every test pair $(x, y) \in \mathcal{H} \times \mathcal{G}$ and every integer $K \ge 1$,
   $$
   \mathcal{L}(\bar x_K, y) - \mathcal{L}(x, \bar y_K) \le \frac{D_0(x, y) + B_{\mathrm{CV}}(y) + \max(\rho_{\mathrm{CV}}, \kappa_{\mathrm{CV}})\, V_0^{(1)}}{K},
   $$
   where $D_0(x, y) := \frac{1}{2\tau}\|x_0 - x\|^2 + \frac{1}{2\sigma}\|y_0 - y\|^2 - \langle K(x_0 - x), y_0 - y \rangle$ and
   $$
   \rho_{\mathrm{CV}} := \frac{8\,(2\alpha + \beta - 1)_+}{\min\bigl(4(1-\alpha) - \beta,\; 3(4(1-\alpha) - 3\beta)\bigr)},
   \quad
   \kappa_{\mathrm{CV}} := \frac{2\,(\beta - 1)_+(8 - 4\alpha + 3\beta)}{8 - 4\alpha - 5\beta},
   \quad
   B_{\mathrm{CV}}(y) := \frac{(\beta - 1)_+}{\sigma}\|y - y_\star\|^2.
   $$

---

**Theorem 2 (Generalized-Extrapolation Condat–Vũ for All $\theta \ge \frac{1}{2}$: Exact Closed-Form Lyapunov Function, Weak Convergence, and Ergodic $O(1/K)$ Gap Rate).**
Consider (CV-OPT) for the convex composite optimization problem (OPT) with $\theta \ge \frac{1}{2}$, $\tau, \sigma > 0$, $L > 0$, $\alpha = \frac{\tau L}{2} \in (0, 1)$, $\beta = \tau \sigma \|K\|^2 \ge 0$, and $\Delta = 4(1 - \alpha) - (2\theta + 1)\beta \ge 0$. *(Affine $L = 0$ case: when $L = 0$, $f$ is affine and (CV-OPT) reduces identically to Chambolle–Pock on $(g + f, h, K)$, for which Banert, Upadhyaya, and Giselsson 2023/2026 establish ergodic $O(1/K)$ gap rates (Theorem 1) and weak convergence (Theorem 2) for strict $\beta < 4/(2\theta+1)$ when $\theta > \frac{1}{2}$, plus boundary 2-step regularity (§8) at equality $\beta = 4/(2\theta+1)$; moreover, applying the Cesàro-averaging argument of Section 3.3 below to their Lemma 4 yields weak convergence at the endpoint $\theta = \frac{1}{2}$ across the full strict interval $\beta < 2$, improving on Upadhyaya 2026's stated bound $12/7$.)* For any KKT point $(x_\star, y_\star) \in Z$, define the nonnegative primal and dual gaps
$$
F_k := \bigl(f(x_{k+1}) + g(x_{k+1})\bigr) - \bigl(f(x_\star) + g(x_\star)\bigr) + \langle K^* y_\star, x_{k+1} - x_\star \rangle \ge 0,
\qquad
H_k := h^*(y_{k+1}) - h^*(y_\star) - \langle K x_\star, y_{k+1} - y_\star \rangle \ge 0,
$$
so that $\mathcal{D}_{x_\star, y_\star}(x_{k+1}, y_{k+1}) := \mathcal{L}(x_{k+1}, y_\star) - \mathcal{L}(x_\star, y_{k+1}) = F_k + H_k \ge 0$.

- **Branch I ($\frac{1}{2} \le \theta < 1$, gradient-coupled quadratic Lyapunov):** For any $c_g \in [0, c_g^{\max, I}]$, where
  $$
  c_g^{\max, I}(\theta, \alpha, \beta) := \min\left(1 - \theta,\; \frac{2\theta(3 - 2\theta)(2\theta + 1)\,\Delta}{(2 - \theta)(2\theta + 1)\,\Delta + 4\alpha\theta(3 - 2\theta)}\right),
  $$
  set $D := 2\theta(3 - 2\theta) - (2 - \theta)c_g > 0$, $p_d^{(I)} := \frac{1}{\tau}\bigl(\frac{\theta}{2} - \frac{\alpha\theta(2\theta-1)(3-2\theta)}{2D}\bigr)$, $p_A := \frac{\sigma(4\theta^2 + 1)}{16}$, and $g_k := \nabla f(x_k) - \nabla f(x_\star)$. Define
  $$
  \begin{aligned}
  V_k^{(I)} := {}& \frac{1}{2\tau}\bigl\|x_{k+1} - x_\star + (1 - \theta)\tau g_k\bigr\|^2 + \frac{(1 - \theta)\bigl(1 - 2(1 - \theta)\alpha\bigr)}{2L}\|g_k\|^2 \\
  &+ \frac{1}{2\sigma}\|y_k - y_\star + \sigma\theta K d_k\|^2 + p_d^{(I)}\|d_k\|^2 - p_A\|K d_k\|^2.
  \end{aligned}
  $$
  Then $V_k^{(I)} \ge 0$ is strictly coercive on $(x_{k+1} - x_\star, d_k, g_k, y_k - y_\star)$ and satisfies the exact five-square $LDL^\top$ Lyapunov inequality (Lemma 2.2) with $V_{k+1}^{(I)} - V_k^{(I)} + c_g(F_k + H_k) \le 0$.

- **Branch II ($\theta \ge 1$, primal-gap-augmented Lyapunov):** For any $\eta \in [0, \eta^{\max, II}]$ with $c_g := \frac{2\eta}{1 + \eta} \in [0, 1]$, where
  $$
  \eta^{\max, II}(\theta, \alpha, \beta) := \min\left(1,\; \frac{(2\theta - 1)\,\Delta}{4\alpha}\right),
  $$
  set $c_F := \theta - 1 + c_g \ge 0$, $p_d^{(II)} := \frac{2\theta - \alpha(2\theta - 1 + \eta)}{4\tau}$, and $p_A := \frac{\sigma(4\theta^2 + 1)}{16}$. Define
  $$
  V_k^{(II)} := c_F F_k + \frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{1}{2\sigma}\|y_k - y_\star + \sigma\theta K d_k\|^2 + p_d^{(II)}\|d_k\|^2 - p_A\|K d_k\|^2.
  $$
  Then $V_k^{(II)} \ge 0$ is strictly coercive on $(x_{k+1} - x_\star, d_k, y_k - y_\star)$ and satisfies the exact five-square Lyapunov inequality (Lemma 2.3) with $V_{k+1}^{(II)} - V_k^{(II)} + c_g(F_k + H_k) \le 0$.

Consequently:
1. **(Ergodic $O(1/K)$ primal–dual gap rate for all $\theta \ge \frac{1}{2}$):** Whenever $\theta \ge \frac{1}{2}$ and $\frac{\tau L}{2} + \frac{2\theta+1}{4}\tau\sigma\|K\|^2 < 1$, the ergodic averages $(\bar x_K, \bar y_K) = \frac{1}{K}\sum_{k=0}^{K-1}(x_{k+1}, y_{k+1})$ satisfy
   $$
   0 \le \mathcal{D}_{x_\star, y_\star}(\bar x_K, \bar y_K) \le \frac{V_0}{c_g K} = O(1/K) \qquad \forall K \ge 1,
   $$
   with $c_g = c_g^{\max, I} > 0$ for $\frac{1}{2} \le \theta < 1$ and $c_g = \frac{2\eta^{\max, II}}{1 + \eta^{\max, II}} > 0$ for $\theta \ge 1$ (achieving $c_g = 1$ whenever $4\alpha \le (2\theta - 1)\Delta$).
2. **(Weak sequential convergence for all $\theta \ge \frac{1}{2}$):** Whenever $\theta \ge \frac{1}{2}$ and $\frac{\tau L}{2} + \frac{2\theta+1}{4}\tau\sigma\|K\|^2 < 1$ (including the exact endpoint $\theta = \frac{1}{2}$ throughout the entire strict triangle $\alpha + \frac{1}{2}\beta < 1$), $(x_k, y_k)$ converges weakly in $\mathcal{H} \times \mathcal{G}$ to a KKT point $(\bar x, \bar y) \in Z$.
3. **(Boundary 2-step regularity for all $\theta > \frac{1}{2}$):** Whenever $\theta > \frac{1}{2}$ and $\frac{\tau L}{2} + \frac{2\theta+1}{4}\tau\sigma\|K\|^2 = 1$ ($\alpha < 1$), taking $c_g = 0$ yields $\sum_{k=0}^\infty \|x_{k+2} - x_k\|^2 < \infty$, hence $\|x_{k+2} - x_k\| \to 0$.

---

**Theorem 3 (Exact Tightness / Necessary Conditions).**
For every tuple $(\tau, \sigma, L, M, \theta)$ with $\tau, \sigma > 0$, $L \ge 0$, $M > 0$, and $\theta \in \mathbb{R}$, there exist convex functions $f, g, h$ on $\mathbb{R}$ ($f$ $L$-smooth convex, $g, h$ proper closed convex) and a linear map $K : \mathbb{R} \to \mathbb{R}$ with $\|K\| = M$ having the unique saddle point $(0, 0)$ such that (CV-OPT) fails to converge from explicit initializations whenever **any** of the following holds:
1. $\theta > 0$, $\tau L < 2$, and $\frac{\tau L}{2} + \frac{2\theta + 1}{4}\tau\sigma M^2 = 1$: the iteration admits the exact non-convergent period-2 orbit $(x_k, y_k) = (-1)^k\bigl(1, \frac{2 - \tau L}{\tau M}\bigr)$ (which also attains $x_{k+2} - x_k = 0$, proving the boundary regularity in Theorems 1–2 cannot be strengthened to $\|x_{k+1} - x_k\| \to 0$).
2. $\theta > 0$, $\tau L < 2$, and $\frac{\tau L}{2} + \frac{2\theta + 1}{4}\tau\sigma M^2 > 1$: the iteration matrix has a real eigenvalue $\lambda_1 < -1$, yielding strict exponential divergence $\|(x_k, y_k)\| \to \infty$.
3. $\tau L \ge 2$ (for any $\theta \in \mathbb{R}$): setting $h \equiv 0$ yields $x_{k+1} = (1 - \tau L) x_k$, giving a period-2 orbit at $\tau L = 2$ and exponential divergence for $\tau L > 2$.
4. $\theta \le 0$ (for any $\tau, \sigma > 0$, $L \ge 0$, $M > 0$): setting $f \equiv 0$, $g \equiv 0$, $h = \iota_{\{0\}}$ yields $\det(M_{\mathrm{CV}}) = 1 - \theta\beta$, producing strict exponential divergence ($\rho(M_{\mathrm{CV}}) \ge \sqrt{1 - \theta\beta} > 1$) for $\theta < 0$, and for $\theta = 0$ either an exact conserved positive-definite quadratic norm $\|z_k\|_Q^2 = \|z_0\|_Q^2 > 0$ (if $\beta < 4$) or a real eigenvalue $\le -1$ (if $\beta \ge 4$).

---

## 2. Exact Proof of Theorem 1 (Standard Condat–Vũ, $\theta = 1$)

By shifting coordinates without loss of generality (replacing $x \mapsto x - x_\star$, $y \mapsto y - y_\star$, $C(\cdot) \mapsto C(\cdot + x_\star) - C(x_\star)$, $A(\cdot) \mapsto A(\cdot + x_\star) + C(x_\star) + K^* y_\star$, and $B^{-1}(\cdot) \mapsto B^{-1}(\cdot + y_\star) - K x_\star$), we assume throughout that $(x_\star, y_\star) = (0, 0)$, $C(0) = 0$, $0 \in A(0)$, and $0 \in B^{-1}(0)$.

Set $d_k := x_{k+1} - x_k$, $d_{k+1} := x_{k+2} - x_{k+1}$, $\Delta y_k := y_{k+1} - y_k$, $g_k := C(x_k)$, and $g_{k+1} := C(x_{k+1})$. From the resolvent characterization $p = J_{\gamma T}(u) \iff \gamma^{-1}(u - p) \in T(p)$, the update (CV) at $\theta = 1$ is equivalent to
$$
q_{k+1} := -\frac{1}{\tau} d_k - g_k - K^* y_k \in A(x_{k+1}),
\qquad
q_{k+2} := -\frac{1}{\tau} d_{k+1} - g_{k+1} - K^* y_{k+1} \in A(x_{k+2}),
$$
$$
r_{k+1} := -\frac{1}{\sigma} \Delta y_k + K x_{k+1} + K d_k \in B^{-1}(y_{k+1}).
$$

### 2.1 Coercivity of $V_k^{(1)}$

Using $\|K d_k\|^2 \le M^2 \|d_k\|^2$ and $\beta = \tau \sigma M^2$,
$$
\frac{2 - \alpha}{4\tau}\|d_k\|^2 - \frac{5\sigma}{16}\|K d_k\|^2 \ge \frac{8 - 4\alpha - 5\beta}{16\tau}\|d_k\|^2 =: c_V \|d_k\|^2.
$$
Since $\alpha < 1$ and $3\beta \le 4(1 - \alpha)$, we have $8 - 4\alpha - 5\beta \ge 8 - 4\alpha - \frac{20}{3}(1 - \alpha) = \frac{4 + 8\alpha}{3} > 0$, so $c_V > 0$ strictly (even on the boundary $\Delta = 0$). Next, let $\mu_y := \frac{8 - 4\alpha - 5\beta}{8 - 4\alpha + 3\beta} \in (0, 1)$. For any $u, v \in \mathcal{G}$, direct expansion gives the exact rank-1 completion of the square (assuming $M > 0$; when $M = 0$, $K = 0$ and $V_k^{(1)} \ge \frac{1}{2\sigma}\|y_k\|^2$ directly):
$$
\frac{1}{2\sigma}\|u + \sigma v\|^2 + \frac{c_V}{M^2}\|v\|^2 - \frac{\mu_y}{2\sigma}\|u\|^2
= \frac{1 - \mu_y}{2\sigma}\left\|u + \frac{\sigma}{1 - \mu_y} v\right\|^2 \ge 0,
$$
because $1 - \mu_y = \frac{8\beta}{8 - 4\alpha + 3\beta}$ satisfies $\frac{\sigma}{2(1 - \mu_y)} = \frac{\sigma(8 - 4\alpha + 3\beta)}{16\beta} = \frac{\sigma}{2} + \frac{8 - 4\alpha - 5\beta}{16\tau M^2} = \frac{\sigma}{2} + \frac{c_V}{M^2}$. Taking $u = y_k$ and $v = K d_k$ with $\|K d_k\|^2 \le M^2 \|d_k\|^2$ yields
$$
V_k^{(1)} \ge \frac{\mu_y}{2\sigma}\|y_k\|^2 = \frac{8 - 4\alpha - 5\beta}{8 - 4\alpha + 3\beta}\cdot\frac{1}{2\sigma}\|y_k\|^2.
$$

### 2.2 Exact Five-Inequality / Five-Square Descent Identity

Assume $L > 0$ (for $L = 0$, $g_k = g_{k+1} = 0$ and the $C$-terms disappear). By monotonicity of $A$ and $B^{-1}$ and $L^{-1}$-cocoercivity of $C$, the following five nonnegative quantities hold:
$$
\begin{aligned}
I_1 &:= \langle q_{k+2}, x_{k+2} \rangle = -\frac{1}{\tau}\langle d_{k+1}, x_{k+2} \rangle - \langle g_{k+1}, x_{k+2} \rangle - \langle y_{k+1}, K x_{k+2} \rangle \ge 0, \\
I_2 &:= \langle r_{k+1}, y_{k+1} \rangle = -\frac{1}{\sigma}\langle \Delta y_k, y_{k+1} \rangle + \langle K x_{k+1} + K d_k, y_{k+1} \rangle \ge 0, \\
I_3 &:= \langle g_{k+1}, x_{k+1} \rangle - \frac{1}{L}\|g_{k+1}\|^2 \ge 0, \\
I_4 &:= \frac{1}{2}\langle q_{k+2} - q_{k+1}, d_{k+1} \rangle = \frac{1}{2\tau}\bigl(\langle d_k, d_{k+1} \rangle - \|d_{k+1}\|^2\bigr) - \frac{1}{2}\langle g_{k+1} - g_k, d_{k+1} \rangle - \frac{1}{2}\langle \Delta y_k, K d_{k+1} \rangle \ge 0, \\
I_5 &:= \frac{1}{2}\left(\langle g_{k+1} - g_k, d_k \rangle - \frac{1}{L}\|g_{k+1} - g_k\|^2\right) \ge 0.
\end{aligned}
$$
We also use the elementary norm identities $\frac{1}{2}\|x_{k+2}\|^2 - \frac{1}{2}\|x_{k+1}\|^2 - \langle d_{k+1}, x_{k+2} \rangle = -\frac{1}{2}\|d_{k+1}\|^2$ and $\frac{1}{2}\|y_{k+1}\|^2 - \frac{1}{2}\|y_k\|^2 - \langle \Delta y_k, y_{k+1} \rangle = -\frac{1}{2}\|\Delta y_k\|^2$. Grouping the sum $(V_{k+1}^{(1)} - V_k^{(1)}) + (I_1 + I_2 + I_3 + I_4 + I_5)$ into dual, cocoercive, and primal-increment parts:

1. **Dual / $K$-coupling part:** Using $K x_{k+1} - K x_{k+2} + K d_{k+1} = 0$, the cross terms in $y_k, y_{k+1}$ telescope identically:
   $$
   \begin{aligned}
   &\bigl(\langle y_{k+1}, K d_{k+1} \rangle - \langle y_k, K d_k \rangle\bigr) - \langle y_{k+1}, K x_{k+2} \rangle + \langle y_{k+1}, K x_{k+1} + K d_k \rangle - \frac{1}{2}\langle \Delta y_k, K d_{k+1} \rangle \\
   &= \langle \Delta y_k,\, K d_k - \tfrac{1}{2} K d_{k+1} \rangle.
   \end{aligned}
   $$
   Completing the square with $-\frac{1}{2\sigma}\|\Delta y_k\|^2$ and adding the $\frac{3\sigma}{16}(\|K d_{k+1}\|^2 - \|K d_k\|^2)$ telescoping terms from $\frac{\sigma}{2} - \frac{5\sigma}{16} = \frac{3\sigma}{16}$ gives
   $$
   -\frac{1}{2\sigma}\Bigl\|\Delta y_k - \sigma\bigl(K d_k - \tfrac{1}{2} K d_{k+1}\bigr)\Bigr\|^2 + \frac{5\sigma}{16}\bigl(\|K d_{k+1}\|^2 + \|K d_k\|^2\bigr) - \frac{\sigma}{2}\langle K d_{k+1}, K d_k \rangle.
   $$
   Now apply the exact orthogonal decomposition in $\mathcal{G}$:
   $$
   \frac{5\sigma}{16}\bigl(\|K d_{k+1}\|^2 + \|K d_k\|^2\bigr) - \frac{\sigma}{2}\langle K d_{k+1}, K d_k \rangle
   = \frac{\sigma}{32}\|K(d_{k+1} + d_k)\|^2 + \frac{9\sigma}{32}\|K(d_{k+1} - d_k)\|^2
   \le \frac{\sigma M^2}{32}\|d_{k+1} + d_k\|^2 + \frac{9\sigma M^2}{32}\|d_{k+1} - d_k\|^2.
   \tag{Op-1}
   $$

2. **Cocoercive $C$-part:** Combining $I_3$, $I_5$, and the $g$-terms of $I_1, I_4$ (using $x_{k+1} - x_{k+2} = -d_{k+1}$):
   $$
   \begin{aligned}
   &-\langle g_{k+1}, d_{k+1} \rangle - \frac{1}{L}\|g_{k+1}\|^2 - \frac{1}{2}\langle g_{k+1} - g_k, d_{k+1} - d_k \rangle - \frac{1}{2L}\|g_{k+1} - g_k\|^2 \\
   &= -\frac{1}{L}\Bigl\|g_{k+1} + \frac{L}{2} d_{k+1}\Bigr\|^2 - \frac{1}{2L}\Bigl\|(g_{k+1} - g_k) + \frac{L}{2}(d_{k+1} - d_k)\Bigr\|^2 + \frac{L}{4}\|d_{k+1}\|^2 + \frac{L}{8}\|d_{k+1} - d_k\|^2.
   \end{aligned}
   $$

3. **Primal-increment part:** Collecting all remaining $(d_{k+1}, d_k)$ terms (using $L = 2\alpha/\tau$ and $\sigma M^2 = \beta/\tau$):
   $$
   \begin{aligned}
   &-\frac{1}{\tau}\|d_{k+1}\|^2 + \frac{1}{2\tau}\langle d_k, d_{k+1} \rangle + \frac{2 - \alpha}{4\tau}\bigl(\|d_{k+1}\|^2 - \|d_k\|^2\bigr) \\
   &\quad + \frac{\alpha}{2\tau}\|d_{k+1}\|^2 + \frac{\alpha}{4\tau}\|d_{k+1} - d_k\|^2 + \frac{\beta}{32\tau}\|d_{k+1} + d_k\|^2 + \frac{9\beta}{32\tau}\|d_{k+1} - d_k\|^2 \\
   &= -\frac{2 - \alpha}{4\tau}\bigl(\|d_{k+1}\|^2 + \|d_k\|^2\bigr) + \frac{1}{2\tau}\langle d_{k+1}, d_k \rangle + \frac{\alpha}{4\tau}\|d_{k+1} - d_k\|^2 + \frac{\beta}{32\tau}\|d_{k+1} + d_k\|^2 + \frac{9\beta}{32\tau}\|d_{k+1} - d_k\|^2.
   \end{aligned}
   $$
   Writing $\|d_{k+1}\|^2 + \|d_k\|^2 = \frac{1}{2}(\|d_{k+1} + d_k\|^2 + \|d_{k+1} - d_k\|^2)$ and $2\langle d_{k+1}, d_k \rangle = \frac{1}{2}(\|d_{k+1} + d_k\|^2 - \|d_{k+1} - d_k\|^2)$, the coefficients of $\|d_{k+1} + d_k\|^2$ and $\|d_{k+1} - d_k\|^2$ simplify identically to
   $$
   -\frac{4(1 - \alpha) - \beta}{32\tau}\|d_{k+1} + d_k\|^2 - \frac{3\bigl(4(1 - \alpha) - 3\beta\bigr)}{32\tau}\|d_{k+1} - d_k\|^2.
   $$
   Since $I_1 + \cdots + I_5 \ge 0$, subtracting $I_1 + \cdots + I_5$ yields the stated five-square descent inequality.

### 2.3 Proofs of Parts 1, 2, and 3 of Theorem 1

- **Part 1 (Weak convergence for $\alpha + \frac{3}{4}\beta < 1$):** Both $4(1 - \alpha) - \beta > 0$ and $4(1 - \alpha) - 3\beta > 0$ hold strictly. Telescoping the descent inequality shows that $(V_k^{(1)})_{k \ge 0}$ is nonincreasing and bounded below by $0$, hence converges, and by Section 2.1 both $(x_k)$ and $(y_k)$ are bounded. Moreover, $\sum_{k=0}^\infty (\|d_{k+1} + d_k\|^2 + \|d_{k+1} - d_k\|^2) < \infty$, so $d_k = x_{k+1} - x_k \to 0$. Summability of the dual square then yields $\|\Delta y_k - \sigma K(d_k - \frac{1}{2} d_{k+1})\| \to 0$, hence $\Delta y_k = y_{k+1} - y_k \to 0$ because $K$ is bounded. Substituting $d_k \to 0$ and $\Delta y_k \to 0$ back into $V_k^{(1)}$ (using boundedness of $y_k$) shows that $\bigl(\frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{1}{2\sigma}\|y_{k+1} - y_\star\|^2\bigr)_{k \ge 0}$ converges for every $(x_\star, y_\star) \in Z$.

  Now define $\mathcal{T}(x, y) := (A(x) + C(x) + K^* y) \times (B^{-1}(y) - K x)$ on $\mathcal{H} \times \mathcal{G}$. Because $A \times B^{-1}$ is maximally monotone and $(x, y) \mapsto (C(x) + K^* y, -K x)$ is continuous and maximally monotone with full domain, $\mathcal{T}$ is maximally monotone by Rockafellar's sum theorem (Bauschke and Combettes 2017, Corollary 25.5), hence sequentially weakly–strongly closed (Proposition 20.38). From (CV),
  $$
  \mathcal{T}(x_{k+1}, y_{k+1}) \ni \Bigl(\frac{1}{\tau}(x_k - x_{k+1}) + \bigl(C(x_{k+1}) - C(x_k)\bigr) + K^*(y_{k+1} - y_k),\; \frac{1}{\sigma}(y_k - y_{k+1}) + K(x_{k+1} - x_k)\Bigr) \to (0, 0)
  $$
  strongly as $k \to \infty$ (using $\|C(x_{k+1}) - C(x_k)\| \le L\|x_{k+1} - x_k\| \to 0$). Thus every weak sequential cluster point of $(x_{k+1}, y_{k+1})$ belongs to $Z = \mathcal{T}^{-1}(0, 0)$. By Opial's lemma (Bauschke and Combettes 2017, Lemma 2.47) in $\mathcal{H} \times \mathcal{G}$ equipped with the equivalent inner product $\langle (x, y), (u, v) \rangle_{\tau, \sigma} := \tau^{-1}\langle x, u \rangle + \sigma^{-1}\langle y, v \rangle$, the entire sequence $(x_k, y_k)$ converges weakly to some $(\bar x, \bar y) \in Z$.

- **Part 2 (Boundary regularity for $\alpha + \frac{3}{4}\beta = 1$, $\alpha < 1$):** On the boundary, $4(1 - \alpha) - 3\beta = 0$, while $4(1 - \alpha) - \beta = 2\beta = \frac{8}{3}(1 - \alpha) > 0$ (and if $\beta = 0$, $\alpha = 1$ is excluded). Telescoping gives $\sum_{k=0}^\infty \|x_{k+2} - x_k\|^2 = \sum_{k=0}^\infty \|d_{k+1} + d_k\|^2 \le \frac{16\tau}{\beta} V_0^{(1)} < \infty$, so $\|x_{k+2} - x_k\| \to 0$.

- **Part 3 (Restricted $O(1/K)$ ergodic primal–dual gap rate):** For any fixed $(x, y) \in \mathcal{H} \times \mathcal{G}$, convexity of $g, h^*$ and $L$-smoothness of $f$ at $x_k$ give the standard one-step gap inequality (Chambolle and Pock 2016, Lemma 1; Dai and Yan 2026, Section 5.1, eq. (5.1)):
  $$
  \mathcal{L}(x_{k+1}, y) - \mathcal{L}(x, y_{k+1}) \le D_k(x, y) - D_{k+1}(x, y) + R_k,
  $$
  where $D_k(x, y) := \frac{1}{2\tau}\|x_k - x\|^2 + \frac{1}{2\sigma}\|y_k - y\|^2 - \langle K(x_k - x), y_k - y \rangle$ and
  $$
  R_k := \frac{L - \tau^{-1}}{2}\|d_k\|^2 - \frac{1}{2\sigma}\|\Delta y_k\|^2 + \langle K d_k, \Delta y_k \rangle
  = -\frac{1}{2\sigma}\|\Delta y_k - \sigma K d_k\|^2 + \frac{L - \tau^{-1}}{2}\|d_k\|^2 + \frac{\sigma}{2}\|K d_k\|^2
  \le \frac{(2\alpha + \beta - 1)_+}{2\tau}\|d_k\|^2.
  $$
  By the parallelogram law and the descent inequality of Theorem 1,
  $$
  V_k^{(1)} - V_{k+1}^{(1)} \ge c_{\min}\bigl(\|d_{k+1}\|^2 + \|d_k\|^2\bigr) \ge c_{\min}\|d_k\|^2,
  \qquad
  c_{\min} := \frac{\min\bigl(4(1 - \alpha) - \beta,\; 3(4(1 - \alpha) - 3\beta)\bigr)}{16\tau} > 0,
  $$
  so $R_k \le \rho_{\mathrm{CV}}(V_k^{(1)} - V_{k+1}^{(1)})$ with $\rho_{\mathrm{CV}} = \frac{(2\alpha + \beta - 1)_+}{2\tau c_{\min}}$. Next, for $D_K(x, y)$: if $\beta \le 1$, then $D_K(x, y) \ge 0$; if $\beta > 1$, completing the square on $x_K - x$ gives
  $$
  D_K(x, y) = \frac{1}{2\tau}\|x_K - x - \tau K^*(y_K - y)\|^2 + \frac{1}{2\sigma}\|y_K - y\|^2 - \frac{\tau}{2}\|K^*(y_K - y)\|^2 \ge -\frac{\beta - 1}{2\sigma}\|y_K - y\|^2.
  $$
  By $\|y_K - y\|^2 \le 2\|y_K - y_\star\|^2 + 2\|y - y_\star\|^2$ and the coercivity bound $\frac{1}{\sigma}\|y_K - y_\star\|^2 \le \frac{2}{\mu_y} V_K^{(1)}$ from Section 2.1, we obtain $D_K(x, y) \ge -\kappa_{\mathrm{CV}} V_K^{(1)} - B_{\mathrm{CV}}(y)$. Summing over $k = 0, \dots, K - 1$, using $0 \le V_K^{(1)} \le V_0^{(1)}$ so that $\kappa_{\mathrm{CV}} V_K^{(1)} + \rho_{\mathrm{CV}}(V_0^{(1)} - V_K^{(1)}) \le \max(\rho_{\mathrm{CV}}, \kappa_{\mathrm{CV}}) V_0^{(1)}$, and applying Jensen's inequality to $\mathcal{L}(\cdot, y)$ (convex) and $\mathcal{L}(x, \cdot)$ (concave) completes the proof. $\square$

---

## 3. Exact Proof of Theorem 2 (All $\theta \ge \frac{1}{2}$)

Assume $L > 0$, $\alpha = \frac{\tau L}{2} \in (0, 1)$, $\beta = \tau \sigma M^2 \ge 0$, and $\Delta = 4(1 - \alpha) - (2\theta + 1)\beta \ge 0$. Shift coordinates so that $(x_\star, y_\star) = (0, 0)$, replacing $f(x)$ by $\tilde f(x) := f(x + x_\star) - f(x_\star) - \langle \nabla f(x_\star), x \rangle \ge 0$, $g(x)$ by $\tilde g(x) := g(x + x_\star) - g(x_\star) + \langle \nabla f(x_\star) + K^* y_\star, x \rangle \ge 0$, and $h^*(y)$ by $\tilde h^*(y) := h^*(y + y_\star) - h^*(y_\star) - \langle K x_\star, y \rangle \ge 0$. By (KKT), $\tilde f, \tilde g, \tilde h^*$ are nonnegative, vanish at $0$, have $0 = \nabla \tilde f(0)$, $0 \in \partial \tilde g(0)$, $0 \in \partial \tilde h^*(0)$, and satisfy $F_k = \tilde f(x_{k+1}) + \tilde g(x_{k+1})$ and $H_k = \tilde h^*(y_{k+1})$. Write $f_j := \tilde f(x_{k+j})$, $g_j^{\mathrm{val}} := \tilde g(x_{k+j})$, $h_1^{\mathrm{val}} := \tilde h^*(y_{k+1})$, $g_j := \nabla \tilde f(x_{k+j})$, $d_k := x_{k+1} - x_k$, $d_{k+1} := x_{k+2} - x_{k+1}$, $\Delta y_k := y_{k+1} - y_k$, $s := d_{k+1} + d_k$, and $m := d_{k+1} - d_k$. By optimality of the proximal steps in (CV-OPT) for general $\theta$,
$$
q_{k+1} := -\frac{1}{\tau} d_k - g_0 - K^* y_k \in \partial \tilde g(x_{k+1}),
\qquad
q_{k+2} := -\frac{1}{\tau} d_{k+1} - g_1 - K^* y_{k+1} \in \partial \tilde g(x_{k+2}),
$$
$$
r_{k+1} := -\frac{1}{\sigma} \Delta y_k + K x_{k+1} + \theta K d_k \in \partial \tilde h^*(y_{k+1}).
$$

For both branches, the dual and operator-norm algebra is identical: taking $p_A = \frac{\sigma(4\theta^2 + 1)}{16}$, the sum of the dual part of $V_{k+1} - V_k$ and the $y$-terms from the subdifferential inequalities with weights $(1, \theta - \frac{1}{2}, \frac{1}{2}, 1)$ equals
$$
-\frac{1}{2\sigma}\Bigl\|\Delta y_k - \sigma\bigl(\theta K d_k - \tfrac{1}{2} K d_{k+1}\bigr)\Bigr\|^2 + \frac{\sigma(2\theta - 1)^2}{32}\|K s\|^2 + \frac{\sigma(2\theta + 1)^2}{32}\|K m\|^2,
$$
and applying $\|K u\|^2 \le M^2 \|u\|^2$ to $u = s$ and $u = m$ bounds the last two terms by $\frac{\beta(2\theta - 1)^2}{32\tau}\|s\|^2 + \frac{\beta(2\theta + 1)^2}{32\tau}\|m\|^2$.

### 3.1 Lemma 2.2 (Exact $4 \times 4$ $LDL^\top$ Identity for Branch I: $\frac{1}{2} \le \theta < 1$)

Let $c_g \in [0, c_g^{\max, I}(\theta, \alpha, \beta)]$ and $D := 2\theta(3 - 2\theta) - (2 - \theta)c_g$. Since $c_g \le 1 - \theta$ and $\theta \in [\frac{1}{2}, 1)$,
$$
D \ge 2\theta(3 - 2\theta) - (2 - \theta)(1 - \theta) = -5\theta^2 + 9\theta - 2 = \frac{5}{4} + \frac{1}{4}(2\theta - 1)(13 - 10\theta) \ge \frac{5}{4} > 0
$$
(since $-5\theta^2 + 9\theta - 2$ is strictly concave on $[\frac{1}{2}, 1]$ with endpoint values $\frac{5}{4}$ at $\theta = \frac{1}{2}$ and $2$ at $\theta = 1$), and $4(1 - \theta) - (2 - \theta)c_g \ge (2 + \theta)(1 - \theta) > 0$. Combine the following twelve nonnegative convex/smoothness interpolation inequalities:
- For $\tilde g$: weight $1$ on $\langle q_{k+2}, x_{k+2} \rangle - g_2^{\mathrm{val}} \ge 0$; weight $\theta - \frac{1}{2} \ge 0$ on $\langle q_{k+2}, d_{k+1} \rangle - (g_2^{\mathrm{val}} - g_1^{\mathrm{val}}) \ge 0$; weight $\frac{1}{2}$ on $\langle q_{k+1}, -d_{k+1} \rangle - (g_1^{\mathrm{val}} - g_2^{\mathrm{val}}) \ge 0$; weight $\theta > 0$ on $g_2^{\mathrm{val}} \ge 0$; weight $1 - \theta - c_g \ge 0$ on $g_1^{\mathrm{val}} \ge 0$.
- For $\tilde h^*$: weight $1$ on $\langle r_{k+1}, y_{k+1} \rangle - h_1^{\mathrm{val}} \ge 0$; weight $1 - c_g > 0$ on $h_1^{\mathrm{val}} \ge 0$.
- For $L$-smooth convex $\tilde f$ (using $\tilde f(u) - \tilde f(v) - \langle \nabla \tilde f(v), u - v \rangle \ge \frac{1}{2L}\|\nabla \tilde f(u) - \nabla \tilde f(v)\|^2$): weight $1 - \theta > 0$ on $\langle g_0, x_k \rangle - f_0 - \frac{1}{2L}\|g_0\|^2 \ge 0$; weight $\theta > 0$ on $\langle g_1, x_{k+1} \rangle - f_1 - \frac{1}{2L}\|g_1\|^2 \ge 0$; weight $\frac{1}{2}$ on $f_0 - f_1 + \langle g_1, d_k \rangle - \frac{1}{2L}\|g_1 - g_0\|^2 \ge 0$; weight $\theta - \frac{1}{2} \ge 0$ on $f_1 - f_0 - \langle g_0, d_k \rangle - \frac{1}{2L}\|g_1 - g_0\|^2 \ge 0$; weight $1 - c_g > 0$ on $f_1 - \frac{1}{2L}\|g_1\|^2 \ge 0$.

All occurrences of $f_0$ and $g_2^{\mathrm{val}}$ cancel identically, leaving exactly $-c_g(f_1 + g_1^{\mathrm{val}} + h_1^{\mathrm{val}}) = -c_g(F_k + H_k)$. Moreover, all inner products involving $x_{k+1}$ and $x_{k+2}$ cancel identically with $\frac{1}{2\tau}\|x_{k+2} + (1-\theta)\tau g_1\|^2 - \frac{1}{2\tau}\|x_{k+1} + (1-\theta)\tau g_0\|^2$. After applying the dual completion of the square and $\|K u\|^2 \le M^2\|u\|^2$, the remaining primal quadratic form in the ordered basis $[g_1, g_0, s, m]$ has the **exact $4 \times 4$ $LDL^\top$ factorization** (with zero off-diagonal Schur entry between $s$ and $m$):
$$
V_{k+1}^{(I)} - V_k^{(I)} + c_g(F_k + H_k)
\le -\frac{1}{2\sigma}\Bigl\|\Delta y_k - \sigma\bigl(\theta K d_k - \tfrac{1}{2} K d_{k+1}\bigr)\Bigr\|^2
- D_0\|w_0\|^2 - D_1\|w_1\|^2 - D_2\|s\|^2 - D_3\|m\|^2,
$$
where
$$
\begin{aligned}
w_0 &:= g_1 - \frac{\theta}{3\theta - c_g}\,g_0 + \frac{L(2\theta - 1)}{2(3\theta - c_g)}\,s + \frac{L\theta}{3\theta - c_g}\,m, \\
w_1 &:= g_0 + \frac{L\theta(2\theta - 1)}{2D}\,s - \frac{L\bigl(\theta(3 - 2\theta) - c_g\bigr)}{2D}\,m,
\end{aligned}
$$
and the four exact $LDL^\top$ pivots are
$$
\begin{aligned}
D_0 &= \frac{3\theta - c_g}{2L} > 0, \qquad
D_1 = \frac{D}{2L(3\theta - c_g)} > 0, \\
D_2 &= \frac{2\theta - 1}{32\tau}\left[4(1 - \alpha) - (2\theta - 1)\beta + \frac{4\alpha\bigl(4(1 - \theta) - (2 - \theta)c_g\bigr)}{D}\right] \ge 0, \\
D_3 &= \frac{(2\theta + 1)\Delta}{32\tau} - \frac{\alpha\theta(3 - 2\theta)c_g}{8\tau D} \ge 0.
\end{aligned}
$$
**Sign verification:**
- Since $c_g \le 1 - \theta < 3\theta$, $D_0 > 0$ and $D_1 > 0$.
- Since $4(1 - \alpha) - (2\theta - 1)\beta = \Delta + 2\beta \ge 0$ and $4(1 - \theta) - (2 - \theta)c_g > 0$, $D_2 = 0$ at $\theta = \frac{1}{2}$ and $D_2 > 0$ strictly for every $\theta \in (\frac{1}{2}, 1)$ (even on the boundary $\Delta = 0$).
- $D_3 \ge 0 \iff (2\theta + 1)\Delta \cdot D \ge 4\alpha\theta(3 - 2\theta)c_g \iff c_g \le \frac{2\theta(3 - 2\theta)(2\theta + 1)\Delta}{(2 - \theta)(2\theta + 1)\Delta + 4\alpha\theta(3 - 2\theta)}$, which holds by definition of $c_g^{\max, I}$ (with strict inequality $D_3 > 0$ whenever $\Delta > 0$ and $c_g < \frac{2\theta(3 - 2\theta)(2\theta + 1)\Delta}{(2 - \theta)(2\theta + 1)\Delta + 4\alpha\theta(3 - 2\theta)}$, in particular at $c_g = 0$ and $c_g = \frac{1}{2} c_g^{\max, I}$).
- **Coercivity of $V_k^{(I)}$:** First, $\frac{(1 - \theta)(1 - 2(1 - \theta)\alpha)}{2L} > 0$ since $2(1 - \theta) \le 1$ and $\alpha < 1$, so the $(x_{k+1}, g_0)$-part of $V_k^{(I)}$ is strictly positive definite. Second, letting $Q$ denote the $4 \times 4$ positive semidefinite quadratic matrix in $[d_{k+1}, d_k, g_1, g_0]$ whose $LDL^\top$ pivots are $(D_0, D_1, D_2, D_3)$, its $(d_k, d_k)$ entry equals $p_d^{(I)} - p_A M^2 = (D_2 + D_3) + q_d^\top Q_{gg}^{-1} q_d > 0$ strictly because $D_2 + D_3 \ge 0$, $Q_{gg} \succ 0$ (pivots $D_0, D_1 > 0$), and $q_d = (-\frac{1}{4}, \frac{1}{4})^\top \neq 0$. Thus $V_k^{(I)}$ is strictly positive definite on $(x_{k+1} - x_\star, d_k, g_k, y_k - y_\star)$ and bounds $\|x_{k+1} - x_\star\|$, $\|d_k\|$, $\|g_k\|$, and $\|y_k - y_\star\|$.

### 3.2 Lemma 2.3 (Exact Five-Square Identity for Branch II: $\theta \ge 1$)

Let $\eta \in [0, \eta^{\max, II}(\theta, \alpha, \beta)]$, $c_g = \frac{2\eta}{1 + \eta} \in [0, 1]$ (so $\eta = \frac{c_g}{2 - c_g}$), and $c_F = \theta - 1 + c_g \ge 0$. Combine the following ten nonnegative inequalities:
- For $\tilde g$: weights $(1, \theta - \frac{1}{2}, \frac{1}{2}, 1 - c_g)$ on $\langle q_{k+2}, x_{k+2}\rangle - g_2^{\mathrm{val}}$, $\langle q_{k+2}, d_{k+1}\rangle - (g_2^{\mathrm{val}} - g_1^{\mathrm{val}})$, $\langle q_{k+1}, -d_{k+1}\rangle - (g_1^{\mathrm{val}} - g_2^{\mathrm{val}})$, and $g_2^{\mathrm{val}}$.
- For $\tilde h^*$: weights $(1, 1 - c_g)$ on $\langle r_{k+1}, y_{k+1}\rangle - h_1^{\mathrm{val}}$ and $h_1^{\mathrm{val}}$.
- For $\tilde f$: weight $1$ on $\langle g_1, x_{k+1}\rangle - f_1 - \frac{1}{2L}\|g_1\|^2 \ge 0$; weight $1 - c_g \ge 0$ on $f_1 - \frac{1}{2L}\|g_1\|^2 \ge 0$; weight $c_F \ge 0$ on $\langle g_1, d_{k+1}\rangle + \frac{L}{2}\|d_{k+1}\|^2 - (f_2 - f_1) \ge 0$ (smoothness upper bound); weight $\frac{1}{2}$ on $\langle g_1 - g_0, d_k\rangle - \frac{1}{L}\|g_1 - g_0\|^2 \ge 0$ (cocoercivity).

The function values combine identically to $-c_F(F_{k+1} - F_k) - c_g(F_k + H_k)$. Completing the squares on $g_1$ and $g_1 - g_0$ uses the algebraic identity
$$
c_F + \frac{(1 - c_g)^2}{2 - c_g} = \theta - 1 + \frac{1}{2 - c_g} = \theta - \frac{1}{2} + \frac{\eta}{2},
$$
and after symmetrizing $\|d_{k+1}\|^2$ and $\|d_k\|^2$ via $p_d^{(II)} = \frac{2\theta - \alpha(2\theta - 1 + \eta)}{4\tau}$, we obtain the exact five-square Lyapunov inequality:
$$
\begin{aligned}
V_{k+1}^{(II)} - V_k^{(II)} + c_g(F_k + H_k) \le{}& -\frac{1}{2\sigma}\Bigl\|\Delta y_k - \sigma\bigl(\theta K d_k - \tfrac{1}{2} K d_{k+1}\bigr)\Bigr\|^2 \\
&- \frac{2 - c_g}{2L}\Bigl\|g_1 + \frac{(1 - c_g)L}{2 - c_g} d_{k+1}\Bigr\|^2 - \frac{1}{2L}\Bigl\|(g_1 - g_0) + \frac{L}{2} m\Bigr\|^2 \\
&- \frac{(2\theta - 1)\bigl(4(1 - \alpha) - (2\theta - 1)\beta\bigr) - 4\alpha\eta}{32\tau}\|s\|^2 \\
&- \frac{(2\theta + 1)\Delta - 4\alpha\eta}{32\tau}\|m\|^2.
\end{aligned}
$$
**Sign verification:** Letting $N_s := (2\theta - 1)(4(1-\alpha) - (2\theta-1)\beta) - 4\alpha\eta$ and $N_m := (2\theta + 1)\Delta - 4\alpha\eta$ denote the numerators of the $\|s\|^2$ and $\|m\|^2$ descent coefficients, $4\alpha\eta \le (2\theta - 1)\Delta$ implies:
- $N_m = (2\theta + 1)\Delta - 4\alpha\eta \ge 2\Delta \ge 0$ (strictly positive whenever $\Delta > 0$, even at $\eta = \eta^{\max, II}$!).
- $N_s = (2\theta - 1)(\Delta + 2\beta) - 4\alpha\eta \ge 2(2\theta - 1)\beta \ge 0$ (strictly positive whenever $\beta > 0$, or when $\beta = 0$ by choosing any $\eta < \eta^{\max, II}$).
- $p_d^{(II)} - p_A M^2 = \frac{N_s + N_m + 8\alpha}{32\tau} \ge \frac{\alpha}{4\tau} > 0$ strictly!
- At $\theta = 1$ and $c_g = 0$ ($\eta = 0, c_F = 0$), $V_k^{(II)}$ and its five-square bound reduce identically to Theorem 1. When $4\alpha \le (2\theta - 1)\Delta$, $\eta^{\max, II} = 1$ and $c_g = 1$; in the $L \to 0^+$ limit, the Lyapunov functional and descent quadratic agree with Banert, Upadhyaya, and Giselsson (2023/2026, Lemma 4) up to an equivalent completion of squares.

### 3.3 Proofs of Parts 1, 2, and 3 of Theorem 2

- **Part 1 (Ergodic $O(1/K)$ primal–dual gap rate for all $\theta \ge \frac{1}{2}$):** When $\Delta > 0$, both $c_g^{\max, I} > 0$ (for $\frac{1}{2} \le \theta < 1$) and $c_g = \frac{2\eta^{\max, II}}{1 + \eta^{\max, II}} > 0$ (for $\theta \ge 1$) are strictly positive. Telescoping $V_{k+1} - V_k + c_g(F_k + H_k) \le 0$ over $k = 0, \dots, K - 1$ gives $\sum_{k=0}^{K-1}(F_k + H_k) \le V_0 / c_g$. Since $F_k + H_k = \mathcal{D}_{x_\star, y_\star}(x_{k+1}, y_{k+1})$ and $\mathcal{D}_{x_\star, y_\star}$ is jointly convex, Jensen's inequality yields $\mathcal{D}_{x_\star, y_\star}(\bar x_K, \bar y_K) \le V_0 / (c_g K)$.
- **Part 2 (Weak convergence for all $\theta \ge \frac{1}{2}$ and $\Delta > 0$):**
  - In **Branch I ($\frac{1}{2} < \theta < 1$)**: take $c_g = \frac{1}{2} c_g^{\max, I}$ (or $c_g = 0$). All four pivots $D_0, D_1, D_2, D_3$ are strictly positive. Telescoping gives boundedness of $(x_k, y_k)$ and summability of $\|w_0\|^2, \|w_1\|^2, \|s\|^2, \|m\|^2$, and the dual square. From $s, m \to 0$ we get $d_k \to 0$ and $\Delta y_k \to 0$; then $w_1 \to 0$ gives $g_k = \nabla f(x_k) - \nabla f(x_\star) \to 0$ strongly. Substituting $d_k \to 0$, $\Delta y_k \to 0$, and $g_k \to 0$ into the convergent sequence $(V_k^{(I)})$ proves that $\bigl(\frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{1}{2\sigma}\|y_{k+1} - y_\star\|^2\bigr)_{k \ge 0}$ converges for every $(x_\star, y_\star) \in Z$.
  - **Endpoint $\theta = \frac{1}{2}$ (Branch I with $c_g = 0$ and Cesàro averaging):** Set $c_g = 0$ in Lemma 2.2. Then $D = 2 > 0$, $D_0 = \frac{3}{4L} > 0$, $D_1 = \frac{2}{3L} > 0$, $D_2 = 0$, and $D_3 = \frac{\Delta}{16\tau} > 0$ strictly (since $\Delta = 4(1 - \alpha) - 2\beta > 0$). By coercivity of $V_k^{(I)}$, $(x_k)$ and $(y_k)$ are bounded; let $R := \sup_{k \ge 0}\|x_k\| < \infty$. Telescoping gives $\|d_{k+1} - d_k\| = \|m_k\| \to 0$, $\|w_{1,k}\| \to 0$, and $\|\Delta y_k - \frac{\sigma}{2} K(d_k - d_{k+1})\| \to 0$ as $k \to \infty$. For every fixed integer $N \ge 2$ and every $k \ge 0$, the exact telescoping identity
    $$
    d_k = \frac{1}{N}\sum_{j=0}^{N-1} d_{k+j} - \frac{1}{N}\sum_{j=1}^{N-1}\sum_{r=0}^{j-1}(d_{k+r+1} - d_{k+r})
    = \frac{x_{k+N} - x_k}{N} - \frac{1}{N}\sum_{j=1}^{N-1}\sum_{r=0}^{j-1}(d_{k+r+1} - d_{k+r})
    $$
    implies
    $$
    \|d_k\| \le \frac{2R}{N} + \frac{N - 1}{2}\max_{0 \le r \le N-2}\|d_{k+r+1} - d_{k+r}\|.
    $$
    Letting $k \to \infty$ gives $\limsup_{k \to \infty} \|d_k\| \le \frac{2R}{N}$ for every $N \ge 2$; letting $N \to \infty$ proves $d_k \to 0$ strongly. The dual square then gives $\Delta y_k \to 0$ strongly, and since $w_{1,k} = g_k - \frac{L}{4} m_k \to 0$ at $\theta = \frac{1}{2}, c_g = 0$, we also obtain $g_k \to 0$ strongly. Substituting $d_k \to 0$, $\Delta y_k \to 0$, and $g_k \to 0$ into $V_k^{(I)}$ shows that $\bigl(\frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{1}{2\sigma}\|y_{k+1} - y_\star\|^2\bigr)_{k \ge 0}$ converges for every $(x_\star, y_\star) \in Z$. *(Note: the same Cesàro-averaging argument applied to Banert, Upadhyaya, and Giselsson 2023/2026, Lemma 4 closes the pure Chambolle–Pock $L = 0$ endpoint $\theta = \frac{1}{2}$ to the full tight bound $\beta < 2$, versus Upadhyaya 2026's stated bound $12/7$.)*
  - In **Branch II ($\theta \ge 1$)**: take $\eta = \eta^{\max, II}$ if $\beta > 0$ (or $\eta = \frac{1}{2}\eta^{\max, II}$ if $\beta = 0$). Then $c_g > 0$ and the coefficients of $\|s\|^2$ and $\|m\|^2$ are strictly positive. Telescoping gives $F_k \to 0$, $d_k \to 0$, and $\Delta y_k \to 0$. Substituting $F_k \to 0$, $d_k \to 0$, and $\Delta y_k \to 0$ into $(V_k^{(II)})$ again proves that $\bigl(\frac{1}{2\tau}\|x_{k+1} - x_\star\|^2 + \frac{1}{2\sigma}\|y_{k+1} - y_\star\|^2\bigr)_{k \ge 0}$ converges for every $(x_\star, y_\star) \in Z$.
  - In all cases ($\theta \ge \frac{1}{2}$), weak–strong closedness of $\mathcal{T}(x, y) = (\partial g(x) + \nabla f(x) + K^* y) \times (\partial h^*(y) - K x)$ together with $(u_k, v_k) \in \mathcal{T}(x_{k+1}, y_{k+1}) \to (0, 0)$ strongly (where $v_k = \sigma^{-1}(y_k - y_{k+1}) + \theta K(x_{k+1} - x_k) \to 0$ and $u_k = \tau^{-1}(x_k - x_{k+1}) + (\nabla f(x_{k+1}) - \nabla f(x_k)) + K^*(y_{k+1} - y_k) \to 0$) implies every weak cluster point belongs to $Z$, and Opial's lemma concludes $(x_k, y_k) \rightharpoonup (\bar x, \bar y) \in Z$.
- **Part 3 (Boundary 2-step regularity for $\theta > \frac{1}{2}$ and $\Delta = 0$):** Setting $c_g = 0$ ($\eta = 0$) makes the coefficient of $\|s\|^2 = \|x_{k+2} - x_k\|^2$ strictly positive in both Branch I ($D_2 > 0$) and Branch II ($\frac{(2\theta - 1)\beta}{16\tau} > 0$), so $\sum_{k=0}^\infty \|x_{k+2} - x_k\|^2 < \infty$ and $\|x_{k+2} - x_k\| \to 0$. $\square$

---

## 4. Exact Proof of Theorem 3 (Tightness Counterexamples)

Take $\mathcal{H} = \mathcal{G} = \mathbb{R}$, $K = M > 0$, $g \equiv 0$, $h = \iota_{\{0\}}$ (so $h^* \equiv 0$), and $f(x) = \frac{L}{2}x^2$ (note that at $\theta = 1$, this scalar calculation reproduces the sharpness polynomial $p(-1) = 4 - 4\alpha - 3\beta$ of Zhi Li and Ming Yan 2021, §2.5, on the equality-constrained subclass). The unique saddle point is $(0, 0)$, and (CV-OPT) is the linear recurrence $(x_{k+1}, y_{k+1})^\top = M_{\mathrm{CV}}(x_k, y_k)^\top$ with
$$
M_{\mathrm{CV}} = \begin{pmatrix} 1 - 2\alpha & -\tau M \\ \sigma M\bigl((1 + \theta)(1 - 2\alpha) - \theta\bigr) & 1 - (1 + \theta)\beta \end{pmatrix},
$$
whose trace and determinant are exact polynomials in $(\alpha, \beta, \theta)$:
$$
\operatorname{tr}(M_{\mathrm{CV}}) = 2 - 2\alpha - (1 + \theta)\beta,
\qquad
\det(M_{\mathrm{CV}}) = 1 - 2\alpha - \theta\beta.
$$
Its characteristic polynomial $p(\lambda) := \lambda^2 - \operatorname{tr}(M_{\mathrm{CV}})\lambda + \det(M_{\mathrm{CV}})$ satisfies
$$
p(-1) = 1 + \operatorname{tr}(M_{\mathrm{CV}}) + \det(M_{\mathrm{CV}}) = 4 - 4\alpha - (2\theta + 1)\beta = \Delta(\theta, \alpha, \beta).
$$

1. **Exact boundary ($\theta > 0$, $\tau L < 2$, $\Delta = 0$):** Here $p(-1) = 0$, so $\lambda = -1$ is an exact eigenvalue with nonzero eigenvector $v = \bigl(1, \frac{2 - \tau L}{\tau M}\bigr)^\top$. Indeed, $(M_{\mathrm{CV}} v)_1 = (1 - 2\alpha) - (2 - 2\alpha) = -1$, and multiplying the second row by $\tau M$ (using $\tau\sigma M^2 = \beta$) gives
   $$
   \tau M\,(M_{\mathrm{CV}} v)_2 = \beta\bigl((1+\theta)(1 - 2\alpha) - \theta\bigr) + 2(1 - \alpha)\bigl(1 - (1+\theta)\beta\bigr) = 2(1 - \alpha) - (2\theta + 1)\beta = -2(1 - \alpha),
   $$
   so $(M_{\mathrm{CV}} v)_2 = -\frac{2(1-\alpha)}{\tau M} = -v_2$. Hence $(x_k, y_k) = (-1)^k v$ does not converge (and satisfies $x_{k+2} - x_k = 0$).
2. **Strictly outside ($\theta > 0$, $\tau L < 2$, $\Delta < 0$):** Here $p(-1) = \Delta < 0$ and $\lim_{\lambda \to -\infty} p(\lambda) = +\infty$, so by the Intermediate Value Theorem $p$ has a real root $\lambda_1 < -1$. Initializing along the corresponding eigenvector yields $\|(x_k, y_k)\| = |\lambda_1|^k \|(x_0, y_0)\| \to \infty$.
3. **Smooth step-size violation ($\tau L \ge 2$):** Replacing $h$ by $h \equiv 0$ (so $h^* = \iota_{\{0\}}$) and initializing at $(x_0, y_0) = (1, 0)$ yields $y_k = 0$ and $x_{k+1} = (1 - \tau L) x_k$ for all $k \ge 0$, giving the period-2 orbit $x_k = (-1)^k$ at $\tau L = 2$ and exponential divergence $|x_k| = (\tau L - 1)^k \to \infty$ for $\tau L > 2$.
4. **Non-positive extrapolation ($\theta \le 0$):** Taking $f \equiv 0$ ($0$-smooth, hence $L$-smooth for every $L \ge 0$), $g \equiv 0$, $h = \iota_{\{0\}}$ gives $\det(M_{\mathrm{CV}}) = 1 - \theta\beta$, and the initialization $z_0 = (x_0, y_0)^\top = (1, 0)^\top$ is a cyclic vector for $M_{\mathrm{CV}}$ since $\det[z_0, M_{\mathrm{CV}} z_0] = \sigma M > 0$. If $\theta < 0$, then $\det(M_{\mathrm{CV}}) > 1$, so $\rho(M_{\mathrm{CV}}) \ge \sqrt{1 - \theta\beta} > 1$ and the orbit from $z_0 = (1, 0)^\top$ diverges exponentially ($\limsup_{k \to \infty}\|z_k\|^{1/k} = \rho(M_{\mathrm{CV}}) > 1$). If $\theta = 0$, then $\det(M_{\mathrm{CV}}) = 1$: for $\beta \ge 4$, $p(-1) = 4 - \beta \le 0$ yields a real root $\lambda_1 \le -1$; for $0 < \beta < 4$, the positive-definite matrix $Q := \begin{pmatrix} \sigma & -\frac{1}{2}\tau\sigma M \\ -\frac{1}{2}\tau\sigma M & \tau \end{pmatrix}$ (with $\det(Q) = \tau\sigma(1 - \beta/4) > 0$) satisfies $M_{\mathrm{CV}}^\top Q M_{\mathrm{CV}} = Q$, so $\|z_k\|_Q^2 = \|z_0\|_Q^2 = \sigma > 0$ for all $k \ge 0$ and $(x_k, y_k)$ never converges to $(0, 0)$. $\square$

---

## 5. Honest Scope and Remaining Open Directions

1. **Sub-half extrapolation ($0 < \theta < \frac{1}{2}$) and boundary regularity at $\theta = \frac{1}{2}$:** Theorem 2 proves both weak sequential convergence and the exact $O(1/K)$ ergodic primal–dual gap rate across the entire open triangle $\alpha + \frac{1}{2}\beta < 1$ at $\theta = \frac{1}{2}$ (and the same Cesàro-averaging argument extends Banert et al.'s Lemma 4 to weak convergence on $\beta < 2$ for pure Chambolle–Pock at $\theta = \frac{1}{2}$). At the exact boundary $\theta = \frac{1}{2}, \Delta = 0$, both $D_2$ and $D_3$ vanish, so 2-step regularity at that single boundary point—as well as the tight convergence frontier for $0 < \theta < \frac{1}{2}$ (where even $L = 0$ Chambolle–Pock remains open beyond Upadhyaya 2026's $h = 1$ bound)—is not settled by the present $h = 1$ Lyapunov certificate and remains open.
2. **Monotone inclusions for $\theta \neq 1$:** Theorem 1 applies to arbitrary maximally monotone operators $A, B$ at $\theta = 1$ because the two weights $\theta - \frac{1}{2}$ and $\frac{1}{2}$ coincide, eliminating all function values. For $\theta \neq 1$, Theorem 2 uses subdifferential inequalities of convex functions $g, h$ (and smoothness interpolation of $f$); whether unmodified (CV) converges for arbitrary non-subdifferential maximally monotone operators when $\theta \neq 1$ remains open.
3. **Restricted primal–dual gap for $\theta \neq 1$:** Theorem 1(c) upgrades the restricted primal–dual gap (for arbitrary test pairs $(x, y)$) at $\theta = 1$ from $\alpha + \beta < 1$ to $\alpha + \frac{3}{4}\beta < 1$. Extending the restricted gap transfer to $\theta \neq 1$ is a natural follow-up.

---

## 6. Verification Summary

All algebraic identities, $LDL^\top$ certificates, coercivity bounds, restricted-gap constants, negative controls, and counterexamples are verified in exact rational arithmetic (pure Python 3 standard library `fractions.Fraction`, zero floats, zero asserts) in [verify.py](verify.py):
- **Theorem 1:** 16 rational parameter tuples across interior and boundary + exact $2\times 2$ $LDL^\top$ coercivity + Theorem 1(c) restricted-gap identities + 25-step 2D skew-symmetric monotone inclusion trajectory in the newly opened strip $1 - \alpha < \beta < \frac{4}{3}(1 - \alpha)$ + negative control.
- **Theorem 2, Branch I:** 350 rational $(\theta, \alpha, \beta, \tau, M, c_g)$ tuples covering $\theta \in \{\frac{1}{2}, \frac{3}{5}, \frac{3}{4}, \frac{9}{10}, \frac{19}{20}\}$ and exact boundary + $4 \times 4$ $LDL^\top$ and $3 \times 3$ coercivity checks + 2 negative controls.
- **Theorem 2, Branch II:** 300 rational tuples covering $\theta \in \{1, \frac{5}{4}, \frac{3}{2}, 2, 3, 5\}$ + small-$\alpha$ ($c_g = 1$) recovery + negative control.
- **Nonlinear nonsmooth trajectories:** 5 exact rational 25-step trajectories for $\theta \in \{\frac{1}{2}, \frac{3}{4}, 1, \frac{3}{2}, 2\}$ confirming exact one-step Lyapunov descent and ergodic gap bounds.
- **Theorem 3:** Exact period-2 boundary eigenvectors/orbits, outside-boundary $p(-1) < 0$ and rational divergence past $10^6$, $\tau L \ge 2$ smooth-limit failures, and $\theta \le 0$ determinant / conserved quadratic invariant certificates.

---

## 7. References

- S. Banert, M. Upadhyaya, and P. Giselsson (2023/2026), *The Chambolle–Pock method converges weakly with $\theta > 1/2$ and $\tau\sigma\|L\|^2 < 4/(1+2\theta)$*, arXiv:2309.03998.
- H. H. Bauschke and P. L. Combettes (2017), *Convex Analysis and Monotone Operator Theory in Hilbert Spaces*, 2nd ed., Springer.
- A. Chambolle and T. Pock (2011), *A First-Order Primal-Dual Algorithm for Convex Problems with Applications to Imaging*, Journal of Mathematical Imaging and Vision 40(1):120–145, DOI:10.1007/s10851-010-0251-1.
- A. Chambolle and T. Pock (2016), *On the ergodic convergence rates of a first-order primal–dual algorithm*, Mathematical Programming 159(1–2):253–287, DOI:10.1007/s10107-015-0957-3.
- L. Condat (2013), *A Primal–Dual Splitting Method for Convex Optimization Involving Lipschitzian, Proximable and Linear Composite Terms*, Journal of Optimization Theory and Applications 158(2):460–479, DOI:10.1007/s10957-012-0245-9.
- L. Condat, D. Kitahara, A. Contreras, and A. Hirabayashi (2023), *Proximal Splitting Algorithms for Convex Optimization: A Tour of Recent Advances, with New Twists*, SIAM Review 65(2):375–435, arXiv:1912.00137.
- S. Dai and M. Yan (2026), *Unified Ergodic Primal-Dual Gap Rates with Unhalved Primal Stepsizes*, arXiv:2606.21482.
- Y. Li and M. Yan (2024), *On the improved conditions for some primal-dual algorithms*, Journal of Scientific Computing (preprint arXiv:2201.00139).
- Z. Li and M. Yan (2021), *New convergence analysis of a primal-dual algorithm with large stepsizes*, Advances in Computational Mathematics 47(1), article 9, DOI:10.1007/s10444-020-09840-9, arXiv:1711.06785.
- M. Upadhyaya (2026), *The Chambolle–Pock method converges weakly with $0 < \theta \le 1/2$ and $\tau\sigma\|L\|^2 < 4\theta(2-\theta)/(1 - 2\theta + 9\theta^2 - 4\theta^3)$*, arXiv:2604.06423.
- M. Upadhyaya, S. Banert, A. B. Taylor, and P. Giselsson (2025), *Automated tight Lyapunov analysis for first-order methods*, Mathematical Programming (preprint arXiv:2302.06713).
- M. Upadhyaya, S. Das Gupta, A. B. Taylor, S. Banert, and P. Giselsson (2025/2026), *The AutoLyap software suite for computer-assisted Lyapunov analyses of first-order methods*, arXiv:2506.24076.
- B. C. Vũ (2013), *A splitting algorithm for dual monotone inclusions involving cocoercive operators*, Advances in Computational Mathematics 38(3):667–681, DOI:10.1007/s10444-011-9254-8.
