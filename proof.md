# Exact Performance Estimation, Duality-Gap Frontiers, Polytope Contraction Separations, and Boundary Transitions for Frank–Wolfe Variants

## 1. Introduction and Setting

We establish five exact, self-contained convergence and separation theorems for the **Frank–Wolfe (FW)** method (Frank & Wolfe, 1956; Jaggi, 2013), **Away-Step Frank–Wolfe (AFW)** (Wolfe, 1970; Guélat & Marcotte, 1986; Lacoste-Julien & Jaggi, 2015), and **Pairwise Frank–Wolfe (PFW)** (Lacoste-Julien & Jaggi, 2015). Every upper bound is proved via an explicit closed-form rational sum-of-squares (`LDL^T`) Performance Estimation Problem (PEP) certificate, exact Thales-ball geometry, exact integer polynomial factorization, or exact algebraic Riccati identities; every lower bound and separation is realized by an explicit rational witness verified without floating-point arithmetic in `verify.py`.

### 1.1 Function Classes, Domains, and Algorithms

Let $\mathcal{H} = \mathbb{R}^d$ with Euclidean inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$. For $0 \le \mu \le L < \infty$ with $L > 0$, let $\mathcal{F}_{\mu, L}$ denote the class of continuously differentiable convex functions $f : \mathbb{R}^d \to \mathbb{R}$ that are $\mu$-strongly convex and have $L$-Lipschitz continuous gradient. By the Taylor–Hendrickx–Glineur (THG) interpolation theorem (Taylor, Hendrickx, & Glineur, *Math. Program.* 2017, `doi:10.1007/s10107-016-1009-3`), a finite set $\{(x_i, f_i, g_i)\}_{i \in I}$ is $\mathcal{F}_{0,L}$-interpolable if and only if
$$
\operatorname{THG}_{i,j} := f_i - f_j - \langle g_j, x_i - x_j \rangle - \frac{1}{2L} \|g_i - g_j\|^2 \ge 0 \qquad \forall i, j \in I. \tag{1}
$$
In particular, $\nabla f$ is $1/L$-cocoercive: $\langle \nabla f(y) - \nabla f(x), y - x \rangle \ge \frac{1}{L}\|\nabla f(y) - \nabla f(x)\|^2$, equivalently
$$
\left\| (\nabla f(y) - \nabla f(x)) - \frac{L}{2}(y - x) \right\| \le \frac{L}{2}\|y - x\| \qquad (\text{the Thales cocoercivity ball}). \tag{2}
$$

Let $\mathcal{D} \subset \mathbb{R}^d$ be a nonempty compact convex set with diameter $D := \sup_{x, y \in \mathcal{D}} \|x - y\| > 0$, let $x^* \in \arg\min_{x \in \mathcal{D}} f(x)$ with $f^* := f(x^*)$, and define the **primal suboptimality** $h(x) := f(x) - f^*$ and **Frank–Wolfe duality gap**
$$
g(x) := \max_{s \in \mathcal{D}} \langle \nabla f(x), x - s \rangle \ge h(x).
$$
Canonical polytopes studied below are the unit probability simplex $\Delta_n := \{x \in \mathbb{R}^n_{\ge 0} : \sum_{i=1}^n x_i = 1\}$ (with vertices $\{e_1, \dots, e_n\}$, diameter $D(\Delta_n) = \sqrt{2}$, and tangent subspace $\mathcal{T}_n := \{u \in \mathbb{R}^n : \sum_{i=1}^n u_i = 0\}$) and the unit square $[0, 1]^2$ (diameter $\sqrt{2}$).

Given $x_t \in \mathcal{D}$, a Linear Minimization Oracle (LMO) returns $s_t \in \arg\min_{s \in \mathcal{D}} \langle \nabla f(x_t), s \rangle$. When $\mathcal{D}$ is a polytope, we use the standard **vertex-valued (extreme-point) LMO** $s_t \in \arg\min_{v \in \mathrm{vert}(\mathcal{D})} \langle \nabla f(x_t), v \rangle$ (explicitly noting tie-breaking rules whenever a tie can occur).
- **Standard FW:** $d_t^{\mathrm{FW}} := s_t - x_t$, $x_{t+1} = x_t + \gamma_t d_t^{\mathrm{FW}}$, $\gamma_t \in [0, 1]$, under:
  1. *Open-loop* schedule $\gamma = (\gamma_0, \dots, \gamma_{T-1}) \in [0, 1]^T$ (e.g., $\gamma_t = \frac{\ell}{t + \ell}$);
  2. *Short-step* rule $\gamma_t = \min\!\left(1, \frac{g(x_t)}{L \|s_t - x_t\|^2}\right)$ when $s_t \neq x_t$, with the zero-direction convention $\gamma_t = 0$ ($x_{t+1} = x_t$) when $s_t = x_t$ (in which case $g(x_t) = 0$);
  3. *Exact line search (ELS)* $\gamma_t \in \arg\min_{\gamma \in [0, 1]} f(x_t + \gamma d_t^{\mathrm{FW}})$.
- **AFW on $\Delta_n$:** Let $S_t := \{i \in [n] : (x_t)_i > 0\}$ be the unique active support of $x_t \in \Delta_n$, and let $v_t \in \arg\max_{j \in S_t} \nabla_j f(x_t)$ be the away vertex. Define the forward gap $g_t^{\mathrm{FW}} := \langle \nabla f(x_t), x_t - e_{s_t} \rangle$, away gap $g_t^{\mathrm{AW}} := \langle \nabla f(x_t), e_{v_t} - x_t \rangle$, forward direction $d_t^{\mathrm{FW}} := e_{s_t} - x_t$ ($\gamma_{\max} = 1$), and away direction $d_t^{\mathrm{AW}} := x_t - e_{v_t}$ ($\gamma_{\max} = \frac{(x_t)_{v_t}}{1 - (x_t)_{v_t}}$ when $|S_t| \ge 2$). AFW picks $d_t^{\mathrm{FW}}$ if $g_t^{\mathrm{FW}} \ge g_t^{\mathrm{AW}}$ and $d_t^{\mathrm{AW}}$ otherwise, with short-step $\gamma_t = \min(\gamma_{\max}, \frac{\langle -\nabla f(x_t), d_t \rangle}{L \|d_t\|^2})$ or exact line search on $[0, \gamma_{\max}]$. An away step hitting $\gamma_t = \gamma_{\max}$ is a **drop step** ($|S_{t+1}| = |S_t| - 1$); all other steps are **good steps**.
- **PFW on $\Delta_n$:** PFW always uses the pairwise direction $d_t^{\mathrm{PFW}} := e_{s_t} - e_{v_t}$ with pairwise gap $g_t^{\mathrm{PW}} := g_t^{\mathrm{FW}} + g_t^{\mathrm{AW}} = \nabla_{v_t} f(x_t) - \nabla_{s_t} f(x_t)$ and $\gamma_{\max} = (x_t)_{v_t}$, via short-step or exact line search on $[0, \gamma_{\max}]$. A boundary step ($\gamma_t = \gamma_{\max}$) is a **drop step** if $s_t \in S_t$ ($|S_{t+1}| = |S_t| - 1$) and a **swap step** if $s_t \notin S_t$ ($|S_{t+1}| = |S_t|$); an interior step ($\gamma_t < \gamma_{\max}$) is a **good step**.

### 1.2 Summary of Contributions and Prior-Art Attribution

| Result | Scope & Classification | Main Exact Statement |
|---|---|---|
| **Theorem 1** | `PARTIAL_OVERLAP` (Jaggi 2013; Freund–Grigas 2016; Wirth–Kerdreux–Pokutta 2023 Lemma 3.7) | Exact necessity of some unit step ($\prod_{t=0}^{T-1}(1-\gamma_t)=0$); exact $d \ge 2$ 1-step minimax frontier $(1-\gamma_0)\Delta_0 + \frac{LD^2}{2}\gamma_0^2$; **exact 2-step THG `LDL^T` PEP certificate** (rank 3 on $(0,1)$, rank 2 at $\gamma_1=1$) $\frac{LD^2}{2}(\frac{1-\gamma_1}{1+\gamma_1} + \gamma_1^2)$ strictly beating Jaggi's recursion on $(0, 1)$; exact fresh-vertex finite-$T$ binomial simplex law ($\ell^2/(2\ell-1)$ vs. $\ell^2/(\ell-1)$); exact primal spike & additive jump ceiling. |
| **Theorem 2** | `NOVEL` | Exact $d=1$ vs. $d=2$ dimensionality separation for duality-gap monotonicity; unbounded 1-step spike on $\kappa=1$ quadratics over $[0,1]^2$ and $\Delta_3$ for ELS & short-step FW; exact piecewise Thales-ball envelope $\Phi(r, \gamma; D)$; impossibility of any monotone linear potential $f + \alpha g$; **exact $\beta^* = 1$ universal monotone energy** $\mathcal{E}_\beta(x_t) = h(x_t) + \beta \frac{g(x_t)^2}{2 L D^2}$ for both ELS and short-step FW (with universal scalar-relaxation coefficient $\frac{7\beta}{16}$). |
| **Theorem 3** | `OVERLAPPED` (PFW rate (20): Lacoste-Julien & Jaggi 2015 App. B.1; Rinaldi & Zeffiro 2020/2022 Props. 3.1–3.2) + `PARTIAL_OVERLAP` (AFW & truncation) | Unconditional active-set gradient truncation lemma; exact $\mathbb{Z}$-SOS proof that AFW on $\Delta_3$ satisfies $\cos^2\theta \ge \frac{1}{4}$ and $h_{t+1} \le (1 - \frac{\mu}{4L}) h_t$ ($\frac{4}{3}\times$ sharper than LJJ's $\frac{3}{16}$, zero gap at $\kappa=1$); self-contained hypercube-vertex proof of PFW floor $c_{\mathrm{PFW}}(\Delta_n) = \frac{2}{n}$ (even) / $\frac{2n}{n^2-1}$ (odd) with explicit $\kappa=1$ zero-gap sharpness witnesses. |
| **Theorem 4** | `NOVEL` | Constructive **two-sided AFW-vs-PFW separation** on $\Delta_3$ (PFW 1-step exact termination vs. AFW $3/4 - \varepsilon$ at $\kappa=1$ and $1 - \frac{4}{5+2\kappa}$ for general $\kappa$) and $\Delta_{2k+1}$ (PFW $k$ consecutive swap steps with $O(k\varepsilon)$ progress vs. AFW $\Theta(1)$ progress in 1 step at $\kappa=1$); **exact $\Delta_3$ consecutive swap-step ceiling** ($1$ from 2-sparse, $2$ from 1-sparse, vs. LJJ's $6$) and exact $\Delta_n$ AFW drop-step ceiling ($n-1$). |
| **Theorem 5** | `PARTIAL_OVERLAP` (Guélat–Marcotte 1986; Wirth et al. 2023–2025; Harks 2026 Thm. 2) | Exact two-term interior upper bound with bound-term crossover $h_{\mathrm{crit}} = 2\mu r^2$; universal 2-step vertex-LMO open-loop interior lower bound $\max(h_t, h_{t+1}) \ge \frac{\mu r^2}{2}(\frac{\gamma_t}{2-\gamma_t})^2$; **exact $M z_0 = \frac{1}{2}$ vertex-LMO phase transition** on $\Delta_3$ separating exact 2-step termination from infinite $\Omega(1/t)$ zig-zagging with exact Riccati identities and $\lim_{t\to\infty} t h_t = \frac{1}{4}$ (while AFW terminates in 1 step). |

---

## 2. Theorem 1: Exact Open-Loop Frank–Wolfe Frontiers and 2-Step PEP Certificates

**Theorem 1 (Open-Loop FW Exact Frontiers, 2-Step Cocoercivity PEP, and Simplex Schedule Dichotomy).**
*Let $f \in \mathcal{F}_{0, L}$ on a compact convex set $\mathcal{D} \subset \mathbb{R}^d$ of diameter $\le D$, and let $x_0, \dots, x_T$ be generated by open-loop Frank–Wolfe with deterministic schedule $\gamma = (\gamma_0, \dots, \gamma_{T-1}) \in [0, 1]^T$.*

1. **(Necessity of Some Unit Step by Horizon $T$, $\prod_{t=0}^{T-1}(1 - \gamma_t) = 0$, and Exact $d \ge 2$ 1-Step Minimax Frontier).**
   - *(a)* If $\prod_{t=0}^{T-1}(1 - \gamma_t) > 0$ (i.e., no step $\gamma_t$ equals $1$ for $0 \le t \le T-1$), then $\sup_{f \in \mathcal{F}_{0,L}, \mathrm{diam}(\mathcal{D}) \le D} h(x_T) = +\infty$.
   - *(b)* On the bounded initial-suboptimality class $\{f \in \mathcal{F}_{0,L} : h(x_0) \le \Delta_0\}$ ($\Delta_0 \ge 0$), for every ambient dimension $d \ge 2$ and every $\gamma_0 \in [0, 1]$:
     $$
     \sup_{\substack{f \in \mathcal{F}_{0,L}(\mathbb{R}^d),\, \mathrm{diam}(\mathcal{D}) \le D \\ h(x_0) \le \Delta_0}} h(x_1) \;=\; (1 - \gamma_0)\Delta_0 + \frac{L D^2}{2}\gamma_0^2, \tag{3}
     $$
     with unique minimax-optimal step size $\gamma_0^* = \min\!\left(1, \frac{\Delta_0}{L D^2}\right)$. *(In fixed dimension $d = 1$, the upper bound still holds but can be strictly loose, e.g., $h(x_1) \le \frac{1}{2} < \frac{5}{8}$ when $L = D = \Delta_0 = 1$ and $\gamma_0 = \frac{1}{2}$.)* In particular, for unconstrained $\Delta_0 = +\infty$ and $\gamma_0 = 1$, the exact 1-step PEP worst-case value is $\frac{L D^2}{2}$ (already attained in $d = 1$).

2. **(Exact 2-Step Cocoercivity PEP Improvement over Descent-Lemma Recursion).**
   *Set $\gamma_0 = 1$ and $\gamma_1 \in (0, 1]$. For every $f \in \mathcal{F}_{0, L}$ and every compact convex $\mathcal{D}$ of diameter $\le D$:*
   $$
   h(x_2) \;\le\; \frac{L}{2}\left(\frac{1 - \gamma_1}{1 + \gamma_1}\|x_1 - x_0\|^2 + \gamma_1^2 \|s_1 - x_1\|^2\right) \;\le\; \frac{L D^2}{2}\left(\frac{1 - \gamma_1}{1 + \gamma_1} + \gamma_1^2\right), \tag{4}
   $$
   *certified by an exact THG sum-of-squares Gram matrix of rank $3$ for $\gamma_1 \in (0, 1)$ (and rank $2$ at the endpoint $\gamma_1 = 1$, where the middle square vanishes). For every $\gamma_1 \in (0, 1)$, bound (4) strictly improves the classical descent-lemma / Jaggi recursion bound $\frac{L D^2}{2}(1 - \gamma_1 + \gamma_1^2)$ (e.g., $\frac{29}{90} L D^2$ vs. $\frac{7}{18} L D^2$ at $\gamma_1 = \frac{2}{3}$, and $\frac{7}{24} L D^2$ vs. $\frac{3}{8} L D^2$ at $\gamma_1 = \frac{1}{2}$). Conversely, for every $d \ge 2$, there exist 2D convex quadratics with $\mathrm{diam}(\mathcal{D}) = D$ achieving*
   $$
   \sup_{f \in \mathcal{F}_{0,L}(\mathbb{R}^d),\, \mathrm{diam}(\mathcal{D}) \le D} h(x_2) \;\ge\; \frac{L D^2}{2}\left((1 - \gamma_1)^2 + \gamma_1^2\right), \tag{5}
   $$
   *bracketing the exact 2-step minimax value between (5) and (4) (inclusive) for every $\gamma_1 \in (0, 1)$ (and matching $\frac{L D^2}{2}$ identically at $\gamma_1 = 1$).*

3. **(Exact Fresh-Vertex Finite-$T$ Simplex Binomial Law and $\ell = 1$ vs. $\ell = 2$ Dichotomy).**
   *On the equilateral $T$-simplex $\mathcal{D}_T = \mathrm{conv}\!\left\{\frac{D}{\sqrt{2}} e_1, \dots, \frac{D}{\sqrt{2}} e_{T+1}\right\} \subset \mathbb{R}^{T+1}$ (diameter $D$) with $f(x) = \frac{L}{2}\|x\|^2$, starting from $x_0 = \frac{D}{\sqrt{2}} e_{T+1}$ under any open-loop schedule with $\gamma_0 = 1$ and the fresh-vertex LMO trajectory $s_t = \frac{D}{\sqrt{2}} e_{t+1}$ ($t = 0, \dots, T-1$, an exact vertex-valued LMO choice at every step), letting $w_{T,j} := \gamma_j \prod_{k=j+1}^{T-1}(1 - \gamma_k)$ ($j = 0, \dots, T-1$):*
   $$
   h(x_T) \;=\; \frac{L D^2}{4}\left(\sum_{j=0}^{T-1} w_{T,j}^2 - \frac{1}{T + 1}\right). \tag{6}
   $$
   *Over all schedules with $\gamma_0 = 1$, (6) is uniquely minimized by $\gamma_t^* = \frac{1}{t+1}$ ($w_{T,j} = \frac{1}{T}$, recovering the uniform-weight simplex lower bound $\frac{L D^2}{4 T(T+1)}$ on $\mathcal{D}_T$ and $\frac{L D^2}{4 T}$ on $\mathcal{D}_T^{\mathrm{orig}} = \mathrm{conv}\{0, \frac{D}{\sqrt{2}} e_1, \dots, \frac{D}{\sqrt{2}} e_T, \frac{D}{\sqrt{2}} e_{T+1}\}$ along the same fresh-vertex trajectory $s_t = \frac{D}{\sqrt{2}} e_{t+1}$ where $x^* = 0$; cf. Jaggi 2013 and Wirth, Kerdreux, & Pokutta 2023 Lemma 3.7 & Remark 3.8). For the polynomial family $\gamma_t = \frac{\ell}{t + \ell}$ ($\ell \in \mathbb{N}_{\ge 1}$), the weights obey the exact binomial identity*
   $$
   w_{T, j} \;=\; \frac{\binom{j + \ell - 1}{\ell - 1}}{\binom{T + \ell - 1}{\ell}}, \qquad \lim_{T \to \infty} T \sum_{j=0}^{T-1} w_{T, j}^2 \;=\; \frac{\ell^2}{2\ell - 1}, \tag{7}
   $$
   *whereas the classical descent-lemma upper bound $\frac{L D^2}{2}\sum_{j=0}^{T-1}\gamma_j w_{T,j}$ scales as $\frac{L D^2}{2}\frac{\ln T}{T}$ at $\ell = 1$ and $\frac{\ell^2}{2(\ell - 1)}\frac{L D^2}{T}$ for $\ell \ge 2$, which is uniquely minimized over $\ell > 1$ at $\ell = 2$.*

4. **(Exact Primal Non-Monotonicity and Sharp Additive Jump Ceiling).**
   *For any open-loop step $\gamma_t \in (0, 1]$, every $f \in \mathcal{F}_{0,L}$ satisfies the sharp additive jump ceiling*
   $$
   h(x_{t+1}) - h(x_t) \;\le\; \frac{L D^2}{2}\gamma_t^2, \tag{8}
   $$
   *which is attained with zero gap, while the multiplicative ratio $h(x_{t+1})/h(x_t)$ is unbounded above ($+\infty$) already on $f(x) = \frac{L}{2} x^2$ over the 1D interval $[-D/2, D/2]$.*

### Proof of Theorem 1

**Part 1(a).** Take $\mathcal{D} = [0, D] \subset \mathbb{R}$ and the linear function $f(x) = M x \in \mathcal{F}_{0,L}$ ($M > 0$), so $x^* = 0$, $f^* = 0$, and $s_t = 0$ for all $t$. Starting at $x_0 = D$, $x_T = D \prod_{t=0}^{T-1}(1 - \gamma_t)$, so $h(x_T) = M D \prod_{t=0}^{T-1}(1 - \gamma_t) \to +\infty$ as $M \to +\infty$.

**Part 1(b).** Let $g_i := \nabla f(x_i)$ and $g^* := \nabla f(x^*)$. By direct algebraic expansion using $x_1 - x_0 = \gamma_0(s_0 - x_0)$ and (1):
$$
\begin{aligned}
&\frac{L}{2}\gamma_0^2 \|s_0 - x_0\|^2 + (1 - \gamma_0)(f(x_0) - f^*) - (f(x_1) - f^*) \\
&\quad = \gamma_0 \operatorname{THG}_{*,0} + \operatorname{THG}_{0,1} + \gamma_0 \langle g_0, x^* - s_0 \rangle + \frac{\gamma_0}{2L}\|g_0 - g^*\|^2 + \frac{1}{2L}\|(g_1 - g_0) - L\gamma_0(s_0 - x_0)\|^2 \;\ge\; 0.
\end{aligned}
\tag{9}
$$
Indeed, on the right-hand side the function values sum to $\gamma_0(f^* - f_0) + (f_0 - f_1) = (1 - \gamma_0)(f_0 - f^*) - (f_1 - f^*)$; using $x_1 - x_0 = \gamma_0(s_0 - x_0)$, the linear terms sum to $\gamma_0 \langle g_0, x_0 - x^* \rangle + \gamma_0 \langle g_1, s_0 - x_0 \rangle + \gamma_0 \langle g_0, x^* - s_0 \rangle - \gamma_0 \langle g_1 - g_0, s_0 - x_0 \rangle = 0$; and the gradient-norm squares cancel $\frac{\gamma_0}{2L}\|g_0 - g^*\|^2$ and $\frac{1}{2L}\|g_1 - g_0\|^2$ identically, leaving $\frac{L}{2}\gamma_0^2\|s_0 - x_0\|^2$. Each term on the right-hand side is nonnegative by (1) and LMO optimality $\langle g_0, s_0 - x^* \rangle \le 0$. Bounding $\|s_0 - x_0\| \le D$ and $h(x_0) \le \Delta_0$ proves the upper bound in (3).

For sharpness, let $M > \Delta_0 / D$, set $v := \Delta_0 / M \in (0, D)$ and $u := \sqrt{D^2 - v^2}$, and define $\mathcal{D} := \mathrm{conv}\{(0, 0), (u, 0), (0, v)\} \subset \mathbb{R}^2$ (exact diameter $D$) and $f(y_1, y_2) := \frac{L}{2} y_1^2 + M y_2 \in \mathcal{F}_{0,L}$. Then $x^* = (0, 0)$, $f^* = 0$, $x_0 = (0, v)$ satisfies $h(x_0) = \Delta_0$, and $\nabla f(x_0) = (0, M)$ satisfies $\langle \nabla f(x_0), (u, 0) \rangle = 0 = \langle \nabla f(x_0), x^* \rangle$, so $s_0 = (u, 0)$ is an exact LMO minimizer. Thus $x_1 = (\gamma_0 u, (1 - \gamma_0)v)$ has
$$
h(x_1) = (1 - \gamma_0)\Delta_0 + \frac{L}{2}\gamma_0^2(D^2 - (\Delta_0/M)^2) \xrightarrow{M \to \infty} (1 - \gamma_0)\Delta_0 + \frac{L D^2}{2}\gamma_0^2.
$$
Minimizing the convex quadratic $(1-\gamma_0)\Delta_0 + \frac{LD^2}{2}\gamma_0^2$ on $[0, 1]$ yields $\gamma_0^* = \min(1, \Delta_0/(L D^2))$.

**Part 2.** With $\gamma_0 = 1$, $x_1 = s_0$ and $x_2 - x_1 = \gamma_1(s_1 - x_1)$. Consider the exact sum-of-squares identity (rank $3$ for $\gamma_1 \in (0, 1)$, collapsing to rank $2$ at $\gamma_1 = 1$):
$$
\begin{aligned}
&\frac{L}{2}\frac{1 - \gamma_1}{1 + \gamma_1}\|x_1 - x_0\|^2 + \frac{L}{2}\gamma_1^2 \|s_1 - x_1\|^2 - (f(x_2) - f^*) \\
&\quad = (1 - \gamma_1)\operatorname{THG}_{*,0} + (1 - \gamma_1)\operatorname{THG}_{0,1} + \gamma_1 \operatorname{THG}_{*,1} + \operatorname{THG}_{1,2} \\
&\qquad + (1 - \gamma_1)\langle g_0, x^* - x_1 \rangle + \gamma_1 \langle g_1, x^* - s_1 \rangle \\
&\qquad + \frac{1}{2L}\|(1 - \gamma_1)(g_0 - g^*) + \gamma_1(g_1 - g^*)\|^2 \\
&\qquad + \frac{1 - \gamma_1^2}{2L}\left\|(g_1 - g_0) - \frac{L}{1 + \gamma_1}(x_1 - x_0)\right\|^2
 + \frac{1}{2L}\|(g_2 - g_1) - L\gamma_1(s_1 - x_1)\|^2.
\end{aligned}
\tag{10}
$$
We verify exact cancellation term by term:
- *Function values:* $(1-\gamma_1)(f^* - f_0) + (1-\gamma_1)(f_0 - f_1) + \gamma_1(f^* - f_1) + (f_1 - f_2) = f^* - f_2$.
- *Quadratic gradient norms:* Using the identity $(1 - \gamma_1)\|u\|^2 + \gamma_1\|v\|^2 = \|(1-\gamma_1)u + \gamma_1 v\|^2 + \gamma_1(1-\gamma_1)\|v - u\|^2$ with $u = g_0 - g^*$ and $v = g_1 - g^*$, the $-\frac{1}{2L}$ terms from the four THG inequalities are
  $$
  -\frac{1-\gamma_1}{2L}\|u\|^2 - \frac{\gamma_1}{2L}\|v\|^2 - \frac{1-\gamma_1}{2L}\|v-u\|^2 - \frac{1}{2L}\|g_2 - g_1\|^2
  = -\frac{1}{2L}\|(1-\gamma_1)u + \gamma_1 v\|^2 - \frac{1-\gamma_1^2}{2L}\|v-u\|^2 - \frac{1}{2L}\|g_2 - g_1\|^2,
  $$
  matching the three squared gradient terms on the right-hand side of (10) identically.
- *Linear gradient-displacement inner products:* The THG and LMO terms contribute
  $$
  \begin{aligned}
  &(1-\gamma_1)\langle g_0, x_0 - x^* \rangle + (1-\gamma_1)\langle g_1, x_1 - x_0 \rangle + \gamma_1\langle g_1, x_1 - x^* \rangle + \gamma_1\langle g_2, s_1 - x_1 \rangle \\
  &\quad + (1-\gamma_1)\langle g_0, x^* - x_1 \rangle + \gamma_1\langle g_1, x^* - s_1 \rangle \\
  &= (1-\gamma_1)\langle g_1 - g_0, x_1 - x_0 \rangle + \gamma_1\langle g_2 - g_1, s_1 - x_1 \rangle,
  \end{aligned}
  $$
  which cancels the two cross terms in the last two squares of (10) identically (since $\frac{1 - \gamma_1^2}{1 + \gamma_1} = 1 - \gamma_1$).
- *Displacement squares:* The last two squares contribute $\frac{1 - \gamma_1^2}{2L}\frac{L^2}{(1+\gamma_1)^2}\|x_1 - x_0\|^2 + \frac{L}{2}\gamma_1^2\|s_1 - x_1\|^2 = \frac{L}{2}\frac{1-\gamma_1}{1+\gamma_1}\|x_1 - x_0\|^2 + \frac{L}{2}\gamma_1^2\|s_1 - x_1\|^2$.

Because every term on the right-hand side of (10) is nonnegative by (1) and LMO optimality of $x_1 = s_0$ and $s_1$, (4) follows immediately. Since $\frac{1 - \gamma_1}{1 + \gamma_1} < 1 - \gamma_1$ for all $\gamma_1 \in (0, 1)$, (4) strictly dominates $\frac{L D^2}{2}(1 - \gamma_1 + \gamma_1^2)$.

For the lower bound (5), scale to $L = 1, D = 1$ and fix $M > 0$. Set $p := \gamma_1(1 - \gamma_1)$, $v := p / M$, $x^* = (0, 0)$, $x_0 = s_1 = (-\gamma_1, v)$, $x_1 = s_0 = (1 - \gamma_1, v)$, $\mathcal{D}_M := \mathrm{conv}\{x^*, x_0, x_1\}$, and $f(y_1, y_2) := \frac{1}{2} y_1^2 + M y_2$. Then $\mathrm{diam}(\mathcal{D}_M)^2 = \max(1, \gamma_1^2 + v^2, (1-\gamma_1)^2 + v^2) \le 1 + v^2$, $x^*$ minimizes $f$ on $\mathcal{D}_M$ since $y_2 \ge 0$ on $\mathcal{D}_M$, $\langle \nabla f(x_0), x_1 \rangle = -\gamma_1(1 - \gamma_1) + p = 0 = \langle \nabla f(x_0), x^* \rangle < \gamma_1^2 + p = \langle \nabla f(x_0), x_0 \rangle$ (so $s_0 = x_1$ is LMO-optimal at $x_0$), and $\langle \nabla f(x_1), s_1 \rangle = -(1-\gamma_1)\gamma_1 + p = 0 = \langle \nabla f(x_1), x^* \rangle < (1-\gamma_1)^2 + p = \langle \nabla f(x_1), x_1 \rangle$ (so $s_1 = x_0$ is LMO-optimal at $x_1$). Hence $x_2 = (1 - 2\gamma_1, v)$ achieves $h(x_2) = \frac{1}{2}(1 - 2\gamma_1)^2 + \gamma_1(1 - \gamma_1) = \frac{1}{2}((1 - \gamma_1)^2 + \gamma_1^2)$, and rescaling by $\mathrm{diam}(\mathcal{D}_M)^{-1} \to 1$ as $M \to \infty$ proves (5).

**Part 3.** On $\mathcal{D}_T$ (and analogously on $\mathcal{D}_T^{\mathrm{orig}} = \mathrm{conv}\{0, \frac{D}{\sqrt{2}} e_1, \dots, \frac{D}{\sqrt{2}} e_{T+1}\}$), starting from $x_0 = \frac{D}{\sqrt{2}} e_{T+1}$, at step $t \in \{0, \dots, T-1\}$ the support of $x_t$ along the fresh-vertex trajectory lies in $\{e_1, \dots, e_t, e_{T+1}\}$, so $\langle \nabla f(x_t), \frac{D}{\sqrt{2}} e_{t+1} \rangle = 0$ is minimal over all of $\mathcal{D}_T$ (and ties $0$ on $\mathcal{D}_T^{\mathrm{orig}}$), making $s_t = \frac{D}{\sqrt{2}} e_{t+1}$ a valid vertex-valued LMO choice at every step. Since $\gamma_0 = 1$, $x_T = \frac{D}{\sqrt{2}}\sum_{j=0}^{T-1} w_{T,j} e_{j+1}$ with $\sum_{j=0}^{T-1} w_{T,j} = 1$, while $x^* = \frac{D}{\sqrt{2}(T+1)}\sum_{i=1}^{T+1} e_i$ has $f^* = \frac{L D^2}{4(T+1)}$ on $\mathcal{D}_T$ (and $x^* = 0$, $f^* = 0$ on $\mathcal{D}_T^{\mathrm{orig}}$), yielding (6). By Cauchy–Schwarz, $\sum_{j=0}^{T-1} w_{T,j}^2 \ge \frac{1}{T}$ with equality iff $w_{T,j} = \frac{1}{T}$ for all $j$, which uniquely corresponds to $\gamma_t^* = \frac{1}{t+1}$. For $\gamma_t = \frac{\ell}{t + \ell}$, telescoping the factorial product gives
$$
w_{T,j} = \frac{\ell}{j+\ell} \prod_{k=j+1}^{T-1}\frac{k}{k+\ell} = \frac{\ell \cdot (j+\ell-1)! / j!}{(T+\ell-1)! / (T-1)!} = \frac{\binom{j+\ell-1}{\ell-1}}{\binom{T+\ell-1}{\ell}}.
$$
Since $T w_{T,j} = \ell (j/T)^{\ell-1} + O(T^{-1})$ uniformly in $j$, Riemann-sum convergence gives $T\sum_{j=0}^{T-1} w_{T,j}^2 \to \ell^2 \int_0^1 u^{2\ell-2}\,du = \frac{\ell^2}{2\ell - 1}$. Meanwhile, the descent-lemma recursion $h_{t+1} \le (1-\gamma_t)h_t + \frac{LD^2}{2}\gamma_t^2$ unrolls to $h_T \le \frac{LD^2}{2}\sum_{j=0}^{T-1}\gamma_j w_{T,j}$, which equals $\frac{LD^2}{2 T}\sum_{j=0}^{T-1}\frac{1}{j+1} = \frac{LD^2}{2}\frac{H_T}{T}$ at $\ell = 1$ and satisfies $T\sum_{j=0}^{T-1}\gamma_j w_{T,j} \to \ell^2 \int_0^1 u^{\ell - 2}\,du = \frac{\ell^2}{\ell - 1}$ for $\ell \ge 2$; since $\frac{\ell^2}{\ell-1} = 4 + \frac{(\ell-2)^2}{\ell-1}$, its unique minimum on $(1, \infty)$ is $4$ at $\ell = 2$.

**Part 4.** By $L$-smoothness, $h(x_{t+1}) - h(x_t) \le -\gamma_t g(x_t) + \frac{L}{2}\gamma_t^2\|s_t - x_t\|^2 \le \frac{L D^2}{2}\gamma_t^2$, attained at $x_t = x^* = 0$, $s_t = D$, $f(x) = \frac{L}{2} x^2$ on $[0, D]$. For $f(x) = \frac{L}{2} x^2$ on $[-D/2, D/2]$ and $x_t = \varepsilon \in (0, \frac{\gamma_t D}{2(2-\gamma_t)})$, $s_t = -D/2$ gives $h(x_{t+1})/h(x_t) = (\frac{\gamma_t D}{2\varepsilon} - (1-\gamma_t))^2 \to +\infty$ as $\varepsilon \to 0^+$. $\square$

---

## 3. Theorem 2: Duality-Gap Non-Monotonicity, Dimensionality Separation, Thales-Ball Envelope, and Exact $\beta^* = 1$ Monotone Energy Restoration

**Theorem 2 (Exact Duality-Gap Amplification Frontier and $\beta^* = 1$ Monotone Composite Energy).**
*Let $f \in \mathcal{F}_{0,L}$ on a compact convex set $\mathcal{D} \subset \mathbb{R}^d$ of diameter $\le D$.*

1. **(Exact Dimensionality Separation).**
   - *(a) $d = 1$ monotonicity for adaptive steps:* On any compact interval $\mathcal{D} = [a, b] \subset \mathbb{R}$, every step of exact-line-search FW achieves $g(x_1) = 0$, and every step of short-step FW satisfies $g(x_1) \le (1 - \gamma_0) g(x_0) \le g(x_0)$. By contrast, open-loop FW with any fixed $\gamma_0 \in (0, 1]$ already satisfies $\sup g(x_1)/g(x_0) = +\infty$ on $f(x) = \frac{L}{2}x^2$ over $[-D/2, D/2]$.
   - *(b) $d = 2$ unbounded 1-step spike at $\kappa = 1$:* On both $[0, 1]^2$ and $\Delta_3$, for every $M \ge 1$ there exists an isotropic ($\kappa = L/\mu = 1$) quadratic $f(x) = \frac{1}{2}\|x - c\|^2$ and $x_0 \in \mathcal{D}$ with strictly unique LMO vertices $s_0, s_1$ such that **both** exact-line-search FW and short-step FW coincide and satisfy
     $$
     \frac{g(x_1)}{g(x_0)} \;>\; M, \qquad \text{while } f(x_1) < f(x_0). \tag{11}
     $$

2. **(Exact Piecewise Thales-Ball 1-Step Gap Envelope).**
   *For any step $x_1 = (1 - \gamma) x_0 + \gamma s_0$ with $\gamma \in (0, 1]$ and $r := \|s_0 - x_0\| \in (0, D]$, let $a := (1 - \gamma) r$. Then every $f \in \mathcal{F}_{0,L}$ satisfies*
   $$
   g(x_1) \;\le\; (1 - \gamma) g(x_0) + L \gamma \, \Phi(r, \gamma; D), \qquad \Phi(r, \gamma; D) := \begin{cases} r\big(D - (1-\gamma)r\big), & (1 - \gamma)r \le \dfrac{D}{2}, \\[6pt] \dfrac{D^2}{4(1 - \gamma)}, & (1 - \gamma)r > \dfrac{D}{2}. \end{cases} \tag{12}
   $$
   *In particular, for any interior short step $\gamma = \frac{g(x_0)}{L r^2} < 1$ with $(1 - \gamma)r \le \frac{D}{2}$, the $(1 - \gamma) g(x_0)$ terms cancel identically to give the exact zero-gap amplification ceiling*
   $$
   \frac{g(x_1)}{g(x_0)} \;\le\; \frac{D}{\|s_0 - x_0\|}. \tag{13}
   $$

3. **(Impossibility of Linear Potentials and Exact $\beta^* = 1$ Monotone Composite Energy).**
   - *(a) No linear potential works:* For every $\alpha > 0$, there exists an isotropic ($\kappa = 1$) 2D quadratic on $[0, 1]^2$ (and on $\Delta_3$) on which $h(x_1) + \alpha g(x_1) > h(x_0) + \alpha g(x_0)$ under both exact line search and short-step FW.
   - *(b) Exact universal monotonicity for $\beta \in [0, 1]$:* Define the quadratic gap-augmented composite energy
     $$
     \mathcal{E}_\beta(x) := h(x) + \beta \, \frac{g(x)^2}{2 L D^2}. \tag{14}
     $$
     Then for **every** $f \in \mathcal{F}_{0,L}$, **every** compact convex $\mathcal{D}$ of diameter $\le D$, and **every** $\beta \in [0, 1]$:
     - **Exact line search FW** satisfies the exact one-step next-gap inequality $\frac{g(x_{t+1})^2}{2 L D^2} \le f(x_t) - f(x_{t+1})$, and hence
       $$
       \mathcal{E}_\beta(x_{t+1}) \;\le\; \mathcal{E}_\beta(x_t) - \beta \, \frac{g(x_t)^2}{2 L D^2} - (1 - \beta)\big(f(x_t) - f(x_{t+1})\big). \tag{15}
       $$
     - **Short-step FW** satisfies (with $\gamma_t = 0$, $x_{t+1} = x_t$, $g(x_t) = 0$, and $\mathcal{E}_\beta(x_{t+1}) = \mathcal{E}_\beta(x_t)$ whenever $s_t = x_t$; for $s_t \neq x_t$, where $\frac{7}{16}$ is the exact minimum of the scalar relaxation $P(c, u^2)$ in Case 2, certifying a valid universal descent coefficient without claiming sharpness of $\frac{7}{16}$ on actual trajectories):
       $$
       \mathcal{E}_\beta(x_{t+1}) \;\le\; \mathcal{E}_\beta(x_t) - \frac{7 \beta}{16} \, \frac{g(x_t)^2}{2 L D^2} - (1 - \beta)\min\!\left(\frac{g(x_t)^2}{2 L \|s_t - x_t\|^2}, \; \frac{g(x_t)}{2}\right) \qquad (s_t \neq x_t). \tag{16}
       $$
   - *(c) Exact sharp breakdown for $\beta > 1$:* For **every** $\beta > 1$, there exists a 2D isotropic ($\kappa = 1$) quadratic on an obtuse triangle of exact diameter $D = 1$ on which $\mathcal{E}_\beta(x_1) > \mathcal{E}_\beta(x_0)$ under both exact line search and short-step FW. Hence $\beta^* = 1$ is exact.

### Proof of Theorem 2

**Part 1(a).** On $[a, b] \subset \mathbb{R}$, assume without loss of generality $f'(x_0) > 0$, so $s_0 = a$. Under ELS, either $\gamma_0 < 1$ (so $f'(x_1) = 0$ and $g(x_1) = 0$) or $\gamma_0 = 1$ (so $x_1 = a$, $f'(a) \ge 0$, $s_1 = a$, and $g(x_1) = 0$). Under short-step, $\gamma_0 = \min(1, \frac{f'(x_0)}{L(x_0 - a)})$, so $L$-smoothness gives $f'(x_1) \ge f'(x_0) - L \gamma_0 (x_0 - a) \ge 0$, while convexity gives $f'(x_1) \le f'(x_0)$; hence $s_1 = a$ and $g(x_1) = f'(x_1)(x_1 - a) \le f'(x_0)(1 - \gamma_0)(x_0 - a) = (1 - \gamma_0)g(x_0)$. For open-loop on $[-D/2, D/2]$ with $f(x) = \frac{L}{2}x^2$ and $x_0 = \varepsilon \to 0^+$, $g(x_0) = L\varepsilon(\varepsilon + D/2) \to 0$ while $x_1 \to -\gamma_0 D/2$ has $g(x_1) \to \frac{L D^2}{4}\gamma_0(1 + \gamma_0) > 0$.

**Part 1(b).** On $[0, 1]^2$, fix $M \ge 1$ and $\eta := \frac{1}{2M}$, and choose $0 < \delta \ll \varepsilon^2 \ll \eta^2$ (specifically $\delta = o(\varepsilon^2)$ as $\varepsilon \to 0^+$ at fixed $\eta$). Set $c := (0, 1 - \eta)$, $f(x) := \frac{1}{2}\|x - c\|^2$, and $x_0 := (\varepsilon, 1 - \eta - \delta)$. Then $\nabla f(x_0) = (\varepsilon, -\delta)$ has strictly unique LMO vertex $s_0 = (0, 1)$, with $d_0 = (-\varepsilon, \eta + \delta)$ and $g(x_0) = \varepsilon^2 + \delta(\eta + \delta) = \varepsilon^2(1 + o(1))$. Since $\nabla^2 f = I$, ELS and short-step coincide at $\gamma_0 = \frac{g(x_0)}{\|d_0\|^2} = \frac{\varepsilon^2}{\eta^2}(1 + o(1)) \in (0, 1)$. At $x_1 = x_0 + \gamma_0 d_0$,
$$
\nabla f(x_1) = \big((1 - \gamma_0)\varepsilon, \; -\delta + \gamma_0(\eta + \delta)\big) > (0, 0),
$$
so the LMO flips uniquely to $s_1 = (0, 0)$, giving
$$
g(x_1) = (1 - \gamma_0)^2 \varepsilon^2 + \big(\gamma_0(\eta + \delta) - \delta\big)\big(1 - (1 - \gamma_0)(\eta + \delta)\big) = \frac{\varepsilon^2}{\eta}(1 + o(1)) = \frac{1}{\eta} g(x_0)(1 + o(1)) > M g(x_0).
$$
On $\Delta_3$, setting $x_0 = (\varepsilon, 1 - \eta, \eta - \varepsilon)$ and $c = (0, 1 - \eta + \delta, \eta - \varepsilon - \delta)$ with $0 < \delta \ll \varepsilon^2 \ll \eta^2$ ($\eta := \frac{1}{2M}$) yields $\nabla f(x_0) = (\varepsilon, -\delta, +\delta)$ (strictly unique $s_0 = e_2$), $g(x_0) = \varepsilon^2 + \delta(2\eta - \varepsilon)$, $\|e_2 - x_0\|^2 = 2\eta^2 - 2\eta\varepsilon + 2\varepsilon^2$, and $\gamma_0 = \frac{g(x_0)}{\|e_2 - x_0\|^2} = \frac{\varepsilon^2}{2\eta^2}(1 + o(1)) \in (0, 1)$. At $x_1 = x_0 + \gamma_0(e_2 - x_0)$, $\nabla f(x_1) = ((1-\gamma_0)\varepsilon, -\delta + \gamma_0\eta, \delta - \gamma_0(\eta - \varepsilon))$ has strictly unique minimum coordinate $3$ ($s_1 = e_3$); since ELS satisfies $\langle \nabla f(x_1), e_2 - x_0 \rangle = 0$ and $x_1 - e_3 = (e_2 - e_3) - (1 - \gamma_0)(e_2 - x_0)$, we obtain the exact identity
$$
g(x_1) = \langle \nabla f(x_1), e_2 - e_3 \rangle = -2\delta + \gamma_0(2\eta - \varepsilon) = \frac{\varepsilon^2}{\eta}(1 + o(1)), \qquad \frac{g(x_1)}{g(x_0)} \longrightarrow \frac{1}{\eta} = 2M > M,
$$
valid for every $M \ge 1$ (including $M = 1$).

**Part 2.** Split $g(x_1) = \langle \nabla f(x_0), x_1 - s_1 \rangle + \langle \nabla f(x_1) - \nabla f(x_0), x_1 - s_1 \rangle$. Since $x_1 = (1 - \gamma)x_0 + \gamma s_0$ and $\langle \nabla f(x_0), s_0 - s_1 \rangle \le 0$, the first term is at most $(1 - \gamma)g(x_0)$. For the second term, set $v := x_1 - x_0 = \gamma(s_0 - x_0)$ ($\|v\| = \gamma r$) and $w := x_1 - s_1$. By the Thales cocoercivity ball (2), $\Delta g := \nabla f(x_1) - \nabla f(x_0) \in B(\frac{L}{2} v, \frac{L}{2}\|v\|)$, so
$$
\langle \Delta g, w \rangle \;\le\; \frac{L}{2}\big(\langle v, w \rangle + \|v\|\|w\|\big) \;=\; L \gamma r \cdot \frac{\alpha + \sqrt{\alpha^2 + \rho^2}}{2},
$$
where $w = \alpha \hat{d} + w_\perp$ with $\hat{d} = (s_0 - x_0)/r$, $w_\perp \perp \hat{d}$, and $\rho := \|w_\perp\| \ge 0$. Because $s_0 - s_1 = w + (1 - \gamma)(s_0 - x_0) = (\alpha + a)\hat{d} + w_\perp$ (with $a = (1-\gamma)r$), diameter $\le D$ gives $(\alpha + a)^2 + \rho^2 \le D^2$ and $\alpha \le D - a$.
- *Case $a \le D/2$:* We claim $\alpha + \sqrt{\alpha^2 + \rho^2} \le 2(D - a)$. Since $2(D - a) - \alpha \ge D - a \ge 0$, squaring and substituting $\rho^2 \le D^2 - (\alpha + a)^2$ yields
  $$
  \big(2(D - a) - \alpha\big)^2 - (\alpha^2 + \rho^2) \;\ge\; 4(D-a)^2 - 4(D-a)\alpha - D^2 + (\alpha+a)^2 \;=\; (D - a - \alpha)(3D - 5a - \alpha).
  $$
  Since $\alpha \le D - a$ and $a \le D/2$, we have $D - a - \alpha \ge 0$ and $3D - 5a - \alpha \ge 2(D - 2a) \ge 0$, establishing $\frac{\alpha + \sqrt{\alpha^2 + \rho^2}}{2} \le D - a = D - (1-\gamma)r$ and hence $\Phi = r(D - (1-\gamma)r)$.
- *Case $a > D/2$:* We claim $\alpha + \sqrt{\alpha^2 + \rho^2} \le \frac{D^2}{2a}$. Since $\frac{D^2}{2a} - \alpha \ge \frac{D^2}{2a} - (D - a) = \frac{(D-a)^2 + a^2}{2a} > 0$, squaring and substituting $\rho^2 \le D^2 - (\alpha + a)^2$ gives the exact perfect square
  $$
  \left(\frac{D^2}{2a} - \alpha\right)^2 - (\alpha^2 + \rho^2) \;\ge\; \frac{D^4}{4a^2} - \frac{D^2}{a}\alpha - D^2 + (\alpha + a)^2 \;=\; \left(\alpha + a - \frac{D^2}{2a}\right)^2 \;\ge\; 0,
  $$
  establishing $\Phi = r \cdot \frac{D^2}{4a} = \frac{D^2}{4(1-\gamma)}$.

Substituting $\gamma = \frac{g(x_0)}{L r^2}$ into (12) when $a \le D/2$ yields $g(x_1) \le (1-\gamma)g(x_0) + \frac{g(x_0)}{r}(D - (1-\gamma)r) = \frac{D}{r} g(x_0)$, proving (13).

**Part 3(a) & 3(c).** For Part 3(a) on both $[0, 1]^2$ and $\Delta_3$, the Part 1(b) witnesses with fixed $\eta \in (0, \frac{1}{4})$ and $0 < \delta \ll \varepsilon^2 \ll \eta^2$ satisfy $h(x_0) - h(x_1) = \frac{g(x_0)^2}{2\|d_0\|^2} = \Theta(\varepsilon^4 / \eta^2)$ while $g(x_1) - g(x_0) = \frac{1 - \eta}{\eta}\varepsilon^2(1 + o(1))$ (since $g(x_1) = \frac{\varepsilon^2}{\eta}(1+o(1))$ and $g(x_0) = \varepsilon^2(1+o(1))$ on both $[0, 1]^2$ and $\Delta_3$). Hence $\frac{g(x_1) - g(x_0)}{h(x_0) - h(x_1)} = \Theta(\eta / \varepsilon^2) \to +\infty$ as $\varepsilon \to 0^+$, ruling out every linear potential $h + \alpha g$ ($\alpha > 0$) on both $[0, 1]^2$ and $\Delta_3$.

For Part 3(c), consider the obtuse triangle $\mathcal{D} = \mathrm{conv}\{(0, 0), (0, 1), (\varepsilon, 1 - \eta)\}$ with $0 < \varepsilon \ll \eta \ll 1$ ($\varepsilon^2 + (1-\eta)^2 < 1$ and $\varepsilon^2 + \eta^2 < 1$, so the longest edge is $(0, 0)$–$(0, 1)$ of exact diameter $D = 1$; note the angle at $(\varepsilon, 1-\eta)$ is obtuse since $(-\varepsilon, -(1-\eta))\cdot(-\varepsilon, \eta) = \varepsilon^2 - \eta(1-\eta) < 0$) and $f(x) = \frac{1}{2}\|x - (0, 1 - \eta + \delta)\|^2$ ($\delta \ll \varepsilon^2$) starting from $x_0 = (\varepsilon, 1-\eta)$. Here $r = \|(0, 1) - x_0\| = \eta(1 + o(1))$, $h(x_0) - h(x_1) = \frac{g(x_0)^2}{2 r^2}$, and $g(x_1) = \frac{1 - \eta}{\eta} g(x_0)(1 + o(1))$. Thus
$$
\frac{(g(x_1)^2 - g(x_0)^2)/(2 D^2)}{h(x_0) - h(x_1)} = (1 - \eta)^2 - \eta^2 + o(1) \to 1,
$$
so for every $\beta > 1$, taking $\eta$ and $\varepsilon/\eta$ sufficiently small gives $\mathcal{E}_\beta(x_1) > \mathcal{E}_\beta(x_0)$ (while also confirming $\frac{g(x_1)-g(x_0)}{h(x_0)-h(x_1)} \to +\infty$).

**Part 3(b) — Exact Line Search.** Write $x_{t+1} - s_{t+1} = (s_t - s_{t+1}) - (1 - \gamma_t)(s_t - x_t)$. Under ELS, either $\gamma_t < 1$ (so $\langle \nabla f(x_{t+1}), s_t - x_t \rangle = 0$) or $\gamma_t = 1$ (so $1 - \gamma_t = 0$). In both cases,
$$
g(x_{t+1}) = \langle \nabla f(x_{t+1}), s_t - s_{t+1} \rangle = \underbrace{\langle \nabla f(x_t), s_t - s_{t+1} \rangle}_{\le 0 \text{ (LMO at } x_t\text{)}} + \langle \nabla f(x_{t+1}) - \nabla f(x_t), s_t - s_{t+1} \rangle \le \|\nabla f(x_{t+1}) - \nabla f(x_t)\| D.
$$
Meanwhile, THG cocoercivity (1) between $x_t$ and $x_{t+1}$ paired with ELS optimality $\langle \nabla f(x_{t+1}), x_t - x_{t+1} \rangle = -\gamma_t \langle \nabla f(x_{t+1}), s_t - x_t \rangle \ge 0$ gives
$$
f(x_t) - f(x_{t+1}) \;\ge\; \langle \nabla f(x_{t+1}), x_t - x_{t+1} \rangle + \frac{1}{2L}\|\nabla f(x_{t+1}) - \nabla f(x_t)\|^2 \;\ge\; \frac{g(x_{t+1})^2}{2 L D^2}.
$$
Multiplying by $\beta \in [0, 1]$ and rearranging gives (15) immediately.

**Part 3(b) — Short-Step FW.** Let $r_t := \|s_t - x_t\|$, $g_t := g(x_t)$, and $\Delta h := f(x_t) - f(x_{t+1})$.
- *Case 1 ($\gamma_t = \frac{g_t}{L r_t^2} < 1$ and $(1 - \gamma_t)r_t \le D/2$):* $\Delta h \ge \frac{g_t^2}{2 L r_t^2}$ and (13) gives $g_{t+1}^2 \le \frac{D^2}{r_t^2} g_t^2$, so
  $$
  \mathcal{E}_\beta(x_{t+1}) - \mathcal{E}_\beta(x_t) \le -(1-\beta)\frac{g_t^2}{2 L r_t^2} + \beta\left(\frac{g_t^2}{2 L r_t^2} - \frac{g_t^2}{2 L r_t^2} - \frac{g_t^2}{2 L D^2}\right) = -(1-\beta)\frac{g_t^2}{2 L r_t^2} - \beta\frac{g_t^2}{2 L D^2}.
  $$
- *Case 2 ($\gamma_t = \frac{g_t}{L r_t^2} < 1$ and $(1 - \gamma_t)r_t > D/2$):* Setting $c := 1 - \gamma_t \in (\frac{1}{2}, 1]$ and $u := \frac{D}{r_t} \in [1, 2c)$, (12) gives $g_{t+1} \le \left(c + \frac{u^2}{4c}\right) g_t$. Thus $\Delta h - \frac{g_{t+1}^2 - g_t^2}{2 L D^2} \ge \frac{g_t^2}{2 L D^2} P(c, u^2)$ where $P(c, u^2) := u^2 + 1 - \left(c + \frac{u^2}{4c}\right)^2$. Since $P(c, \cdot)$ is a concave quadratic in $u^2$, its minimum on $[1, 4c^2]$ lies at an endpoint: $P(c, 4c^2) = 1$, while $P(c, 1) = 2 - (c + \frac{1}{4c})^2 \ge 2 - (1 + \frac{1}{4})^2 = \frac{7}{16}$ (as $c + \frac{1}{4c}$ increases on $[\frac{1}{2}, 1]$). Hence $\mathcal{E}_\beta(x_{t+1}) - \mathcal{E}_\beta(x_t) \le -(1-\beta)\frac{g_t^2}{2 L r_t^2} - \frac{7\beta}{16}\frac{g_t^2}{2 L D^2}$.
- *Case 3 ($\gamma_t = 1$, so $g_t \ge L r_t^2$):* $\Delta h \ge g_t - \frac{L r_t^2}{2} \ge \max(\frac{L r_t^2}{2}, \frac{g_t}{2})$ and (12) at $\gamma_t = 1$ gives $g_{t+1} \le L r_t D$, so $\frac{g_{t+1}^2}{2 L D^2} \le \frac{L r_t^2}{2} \le \Delta h$, yielding $\mathcal{E}_\beta(x_{t+1}) - \mathcal{E}_\beta(x_t) \le -(1-\beta)\frac{g_t}{2} - \beta \frac{g_t^2}{2 L D^2}$.

Combining Cases 1–3 yields (16). $\square$

---

## 4. Theorem 3: Exact AFW and PFW Contraction Frontiers on the Simplex $\Delta_n$

**Theorem 3 (Exact Simplex Directional-Cosine Contraction Frontiers on $\mathcal{F}_{\mu, L}$).**
*Let $f \in \mathcal{F}_{\mu, L}$ ($0 < \mu \le L$) be minimized over $\Delta_n$ ($n \ge 2$) with any minimizer $x^* \in \Delta_n$ (interior, face, or vertex) and any iterate $x_t \in \Delta_n$ (interior, face, or vertex).*

1. **(Unconditional Active-Set Gradient Truncation Lemma).**
   *Let $g := \nabla f(x_t)$, $S := \{i \in [n] : (x_t)_i > 0\}$, $v \in \arg\max_{j \in S} g_j$, and define the truncated gradient $\tilde{g} \in \mathbb{R}^n$ by $\tilde{g}_i := g_i$ for $i \in S$ and $\tilde{g}_i := \min(g_i, g_v)$ for $i \notin S$. Let $\tilde{g}_{\mathcal{T}} := \tilde{g} - \frac{1}{n}(\sum_{i=1}^n \tilde{g}_i)\mathbf{1} \in \mathcal{T}_n$. Then:*
   $$
   h(x_t) \;\le\; \frac{1}{2\mu}\|\tilde{g}_{\mathcal{T}}\|^2, \qquad \min_{i \in [n]} \tilde{g}_i = \min_{i \in [n]} g_i, \qquad \max_{i \in [n]} \tilde{g}_i = g_v, \qquad \langle \tilde{g}, x_t \rangle = \langle g, x_t \rangle. \tag{17}
   $$
   *Consequently, $g_t^{\mathrm{FW}}$, $g_t^{\mathrm{AW}}$, and $g_t^{\mathrm{PW}}$ are identical for $g$ and $\tilde{g}_{\mathcal{T}}$.*

2. **(Exact AFW Contraction Frontier on $\Delta_3$ — Strict $\frac{4}{3}\times$ Tightening of Lacoste-Julien & Jaggi 2015).**
   *For every non-optimal iterate $x_t \in \Delta_3$ (equivalently $\tilde{g}_{\mathcal{T}} \neq 0$, since $\tilde{g}_{\mathcal{T}} = 0 \implies h(x_t) = 0$ by (17)), the AFW direction satisfies $\cos^2\theta(-\tilde{g}_{\mathcal{T}}, d_t^{\mathrm{AFW}}) \ge \frac{1}{4}$. Consequently, every good (non-drop) step of short-step or exact-line-search AFW on $\Delta_3$ satisfies*
   $$
   h(x_{t+1}) \;\le\; \left(1 - \frac{\mu}{4 L}\right) h(x_t), \tag{18}
   $$
   *strictly sharpening Lacoste-Julien & Jaggi's $1 - \frac{3\mu}{16 L}$ rate by a factor of $\frac{4}{3}$. Moreover, at $\kappa = L/\mu = 1$ ($f(x) = \frac{1}{2}\|x - x^*\|^2$), $\sup h(x_{t+1})/h(x_t) = \frac{3}{4}$ with zero gap.*

3. **(Exact PFW Contraction Frontier on $\Delta_n$ for all $n \ge 2$ — Hypercube Proof & Zero-Gap Sharpness; Rate (20) Overlaps Lacoste-Julien & Jaggi 2015 App. B.1 and Rinaldi & Zeffiro 2020/2022 Props. 3.1–3.2).**
   *For every $n \ge 2$ and every non-optimal iterate $x_t \in \Delta_n$ (equivalently $\tilde{g}_{\mathcal{T}} \neq 0$), the PFW direction $d_t^{\mathrm{PFW}} = e_{s_t} - e_{v_t}$ satisfies*
   $$
   \cos^2\theta(-\tilde{g}_{\mathcal{T}}, d_t^{\mathrm{PFW}}) \;\ge\; c_{\mathrm{PFW}}(\Delta_n) := \begin{cases} \dfrac{2}{n}, & n \text{ even}, \\[6pt] \dfrac{2n}{n^2 - 1}, & n \text{ odd}. \end{cases} \tag{19}
   $$
   *Consequently, every good (non-swap, non-drop) step of short-step or exact-line-search PFW on $\Delta_n$ satisfies (matching Lacoste-Julien & Jaggi 2015 App. B.1 and Rinaldi & Zeffiro 2020/2022 Props. 3.1–3.2)*
   $$
   h(x_{t+1}) \;\le\; \left(1 - \frac{\mu}{L} c_{\mathrm{PFW}}(\Delta_n)\right) h(x_t) \qquad \left(1 - \frac{3\mu}{4L} \text{ on } \Delta_3\right), \tag{20}
   $$
   *and at $\kappa = 1$, $\sup h(x_{t+1})/h(x_t) = 1 - c_{\mathrm{PFW}}(\Delta_n)$ is attained with zero gap for every $n \ge 2$.*

### Proof of Theorem 3

**Part 1.** For every $i \notin S$, $(x_t)_i = 0$ and $(x^*)_i \ge 0$, so $(x^* - x_t)_i \ge 0$, while $\tilde{g}_i \le g_i$; hence $\langle -\tilde{g}, x^* - x_t \rangle \ge \langle -g, x^* - x_t \rangle$. Since $x^* - x_t \in \mathcal{T}_n$, $\mu$-strong convexity gives
$$
h(x_t) \le \langle -g, x^* - x_t \rangle - \frac{\mu}{2}\|x^* - x_t\|^2 \le \langle -\tilde{g}_{\mathcal{T}}, x^* - x_t \rangle - \frac{\mu}{2}\|x^* - x_t\|^2 \le \frac{1}{2\mu}\|\tilde{g}_{\mathcal{T}}\|^2.
$$
The remaining three equalities in (17) hold directly because $\tilde{g}_i = g_i$ on $S$, $\tilde{g}_i \le g_v$ for $i \notin S$, and $\min_i \tilde{g}_i = \min(\min_{i \in S} g_i, \min_{i \notin S} \min(g_i, g_v)) = \min_i g_i$.

**Part 2.** By Part 1, permute coordinates so $\tilde{g}_{\mathcal{T}} = (-a, a - b, b)$ with $a > 0$, $b > 0$, and $-a \le a - b \le b$ (equivalently $b \le 2a$ and $a \le 2b$). Note $\|\tilde{g}_{\mathcal{T}}\|^2 = 2(a^2 - ab + b^2)$. Let $x = (x_1, x_2, x_3) \in \Delta_3$. If $x = e_3$ (a vertex), then $S = \{3\}$ implies $g^{\mathrm{AW}} = 0 \le g^{\mathrm{FW}} = a + b$ and $\|e_1 - e_3\|^2 = 2$, so $\frac{(a+b)^2}{4(a^2 - ab + b^2)} \ge \frac{3}{4} > \frac{1}{4}$. Otherwise, assume $g^{\mathrm{FW}} \ge g^{\mathrm{AW}}$ (the case $g^{\mathrm{AW}} > g^{\mathrm{FW}}$ is identical under $(x_1, x_3, a, b) \leftrightarrow (x_3, x_1, b, a)$). Then $g^{\mathrm{FW}} = (2a - b)x_2 + (a + b)x_3$, $g^{\mathrm{AW}} = (a + b)x_1 + (2b - a)x_2$, and $\|e_1 - x\|^2 = 2(x_2^2 + x_2 x_3 + x_3^2)$. Thus
$$
4(g^{\mathrm{FW}})^2 - \|e_1 - x\|^2 \|\tilde{g}_{\mathcal{T}}\|^2 = 12\big[a(a - b)x_2^2 + (a^2 + ab - b^2)x_2 x_3 + ab x_3^2\big].
$$
- If $a \ge b$, then $a(a-b) \ge 0$, $a^2 + ab - b^2 = a^2 + b(a - b) > 0$, and $ab > 0$, so the bracket is nonnegative.
- If $b > a$, the AFW selection condition $g^{\mathrm{FW}} \ge g^{\mathrm{AW}}$ yields $(a+b)x_3 \ge (a+b)x_1 + 3(b-a)x_2 \ge 3(b-a)x_2$. Writing $x_3 = \frac{3(b-a)}{a+b}x_2 + u$ with $u \ge 0$ and setting $t := b - a \in (0, a]$ (since $b \le 2a$), exact polynomial algebra gives
  $$
  \begin{aligned}
  a(a-b)x_2^2 + (a^2+ab-b^2)x_2 x_3 + ab x_3^2
  &= \frac{(b-a)(2a-b)\big((a-b)^2 + 2b^2\big)}{(a+b)^2} x_2^2 \\
  &\quad + \frac{2a^3 + 5a^2 t + (3a - t)t^2}{a + b} x_2 u + ab u^2 \;\ge\; 0.
  \end{aligned}
  \tag{21}
  $$
Hence $\cos^2\theta(-\tilde{g}_{\mathcal{T}}, d_t^{\mathrm{AFW}}) \ge \frac{1}{4}$ for every non-optimal $x_t \in \Delta_3$. For any good (non-drop) step of short-step or exact-line-search AFW, consider the feasible short-step trial $\gamma_{\mathrm{ss}} := \min\!\left(\gamma_{\max}, \frac{\langle -\tilde{g}_{\mathcal{T}}, d_t \rangle}{L \|d_t\|^2}\right) \in [0, \gamma_{\max}]$; both short-step and ELS achieve at least the decrease $f(x_t) - f(x_t + \gamma_{\mathrm{ss}} d_t)$. Observe that if $\gamma_{\mathrm{ss}} = \gamma_{\max}$, then $\langle -\nabla f(x_t), d_t \rangle \ge L\|d_t\|^2 \gamma_{\max}$, so by $L$-smoothness $\frac{d}{d\gamma} f(x_t + \gamma d_t) \le \langle \nabla f(x_t), d_t \rangle + L\|d_t\|^2 \gamma < 0$ for all $\gamma \in [0, \gamma_{\max})$, forcing $\gamma_{\mathrm{ELS}} = \gamma_{\max}$; hence on a good (non-drop) step, $\gamma_{\mathrm{ss}} = \gamma_{\max}$ can occur **only** on a forward FW step ($\gamma_{\max} = 1$).
- If $\gamma_{\mathrm{ss}} < \gamma_{\max}$, then $h(x_t) - h(x_{t+1}) \ge f(x_t) - f(x_t + \gamma_{\mathrm{ss}} d_t) \ge \frac{\langle -\tilde{g}_{\mathcal{T}}, d_t \rangle^2}{2 L \|d_t\|^2} \ge \frac{\|\tilde{g}_{\mathcal{T}}\|^2}{8 L} \ge \frac{\mu}{4 L} h(x_t)$.
- If $\gamma_{\mathrm{ss}} = \gamma_{\max} = 1$ (a forward FW step with $L\|d_t^{\mathrm{FW}}\|^2 \le g_t^{\mathrm{FW}}$), then the feasible trial $\gamma = 1$ gives $h(x_t) - h(x_{t+1}) \ge f(x_t) - f(x_t + d_t^{\mathrm{FW}}) \ge g_t^{\mathrm{FW}} - \frac{L}{2}\|d_t^{\mathrm{FW}}\|^2 \ge \frac{1}{2} g_t^{\mathrm{FW}} \ge \frac{1}{2} h(x_t) \ge \frac{\mu}{4 L} h(x_t)$.
For zero-gap sharpness at $\kappa = 1$, set $x_0 = (\varepsilon, 1 - 2\varepsilon, \varepsilon)$ and $x^* = (\frac{3}{2}\varepsilon, 1 - 2\varepsilon, \frac{1}{2}\varepsilon)$ ($\varepsilon \in (0, \frac{1}{4})$): then $g_0 = (-\frac{\varepsilon}{2}, 0, \frac{\varepsilon}{2})$, $g^{\mathrm{FW}} = g^{\mathrm{AW}} = \frac{\varepsilon}{2}$, $\|d^{\mathrm{FW}}\|^2 = 2 - 4\varepsilon + 6\varepsilon^2 \to 2$, and $h(x_1)/h(x_0) = 1 - \frac{1}{2(2 - 4\varepsilon + 6\varepsilon^2)} \to \frac{3}{4}$.

**Part 3.** Since $\tilde{g}_{\mathcal{T}} \neq 0$, we have $\Delta := \max_i \tilde{g}_i - \min_j \tilde{g}_j = g_t^{\mathrm{PW}} > 0$. Define the affinely normalized vector $u \in [0, 1]^n$ by $u_i := (\tilde{g}_i - \min_j \tilde{g}_j) / \Delta$, so $\tilde{g}_{\mathcal{T}} = \Delta(u - \bar{u}\mathbf{1})$ where $\bar{u} := \frac{1}{n}\sum_{i=1}^n u_i$. Because $F(u) := \|u - \bar{u}\mathbf{1}\|^2 = \sum_{i=1}^n u_i^2 - \frac{1}{n}(\sum_{i=1}^n u_i)^2$ is a convex quadratic on the full unit hypercube $[0, 1]^n$, its maximum over $[0, 1]^n$ is attained at a vertex $u \in \{0, 1\}^n$ with $k \in \{0, \dots, n\}$ entries equal to $1$ and $n - k$ entries equal to $0$, where $F(u) = k - \frac{k^2}{n} = \frac{k(n-k)}{n}$. Maximizing $\frac{k(n-k)}{n}$ over integers $k$ yields $\frac{n}{4}$ (even $n$) and $\frac{n^2-1}{4n}$ (odd $n$). Since $\|e_{s_t} - e_{v_t}\|^2 = 2$, $\cos^2\theta(-\tilde{g}_{\mathcal{T}}, d_t^{\mathrm{PFW}}) = \frac{1}{2 F(u)} \ge c_{\mathrm{PFW}}(\Delta_n)$, proving (19). Every good (non-swap, non-drop) PFW step satisfies $\gamma_t < \gamma_{\max}$, which by the same $L$-smoothness derivative argument as in Part 2 forces $\gamma_{\mathrm{ss}} < \gamma_{\max}$; hence $h(x_t) - h(x_{t+1}) \ge \frac{\|\tilde{g}_{\mathcal{T}}\|^2}{2 L} c_{\mathrm{PFW}}(\Delta_n) \ge \frac{\mu}{L} c_{\mathrm{PFW}}(\Delta_n) h(x_t)$, proving (20). Sharpness at $\kappa = 1$ is attained by $x_0 = \frac{1}{n}\mathbf{1}$ and $x^* = x_0 - t g_{\mathrm{bal}}$ ($t = \frac{1}{10n}$) with the balanced two-level vector $g_{\mathrm{bal}}$ ($k = \lfloor n/2 \rfloor$). $\square$

---

## 5. Theorem 4: Exact Two-Sided AFW-vs-PFW Separation and Exact Cascade Bounds

**Theorem 4 (Two-Sided AFW-vs-PFW Separation and Exact Swap/Drop Cascade Ceilings).**

1. **(PFW Strictly Beats AFW on $\Delta_3$ — 1-Step Exact Termination vs. Slow Contraction).**
   - *(a) Isotropic ($\kappa = 1$):* For every $\varepsilon \in (0, \frac{1}{4})$, on $f(x) = \frac{1}{2}\|x - x^*\|^2$ with $x_0 = (\varepsilon, 1 - 2\varepsilon, \varepsilon)$ and $x^* = (\frac{3}{2}\varepsilon, 1 - 2\varepsilon, \frac{1}{2}\varepsilon)$, exact-line-search PFW terminates **exactly in 1 step** ($h(x_1^{\mathrm{PFW}}) = 0$), whereas exact-line-search AFW satisfies $h(x_1^{\mathrm{AFW}})/h(x_0) \to \frac{3}{4}$ as $\varepsilon \to 0^+$.
   - *(b) General condition number ($\kappa \ge 1$):* On $f(x) = \frac{1}{2}(x - x^*)^\top \mathrm{diag}(1, \kappa, 1) (x - x^*)$ with $x_0 = (\frac{1}{4}, \frac{1}{2}, \frac{1}{4})$ and $x^* = (\frac{3}{8}, \frac{1}{2}, \frac{1}{8})$, exact-line-search PFW terminates **exactly in 1 step** ($h(x_1^{\mathrm{PFW}}) = 0$), whereas exact-line-search AFW (under either direction) contracts by exactly
     $$
     \frac{h(x_1^{\mathrm{AFW}})}{h(x_0)} \;=\; 1 - \frac{4}{5 + 2\kappa}. \tag{22}
     $$

2. **(Reverse Separation — AFW Strictly Beats PFW via $k$-Step Isotropic Swap Cascade on $\Delta_{2k+1}$).**
   *For every integer $k \ge 1$ and every $\varepsilon \in (0, \frac{1}{100 k})$, consider $f(x) = \frac{1}{2}\|x - c\|^2$ ($\kappa = 1$) on $\Delta_{2k+1}$ starting from $x_0 = (1 - k\varepsilon, \varepsilon, \dots, \varepsilon, 0, \dots, 0)$ (with $k$ entries equal to $\varepsilon$ and $k$ zeros), where $c_0 = 1 - k\varepsilon$, $c_i = \varepsilon - \frac{1}{10} - i\frac{\varepsilon}{10k}$ ($1 \le i \le k$), and $c_{k+j} = 1 - j\frac{\varepsilon}{10k}$ ($1 \le j \le k$). Then at every step $t = 0, \dots, k-1$, both the LMO vertex $s_t = k + 1 + t$ and away vertex $v_t = k - t$ are **strictly unique**, and:*
   - *Exact-line-search PFW executes **$k$ consecutive swap steps**, achieving total $k$-step progress $f(x_0) - f(x_k^{\mathrm{PFW}}) = \frac{11}{10} k \varepsilon + O(k\varepsilon^2) \to 0$ as $\varepsilon \to 0^+$;*
   - *Exact-line-search AFW from the exact same $x_0$ takes a forward FW step on step 0, achieving $f(x_0) - f(x_1^{\mathrm{AFW}}) \ge \frac{1}{4} - O(k\varepsilon)$ in a single step.*

3. **(Exact Consecutive Swap-Step Ceiling on $\Delta_3$ and Exact Drop-Step Ceiling on $\Delta_n$).**
   - *(a) PFW on $\Delta_3$:* Let $f$ be differentiable and convex on $\Delta_3$. Under exact-line-search PFW with strict boundary swaps ($\langle \nabla f(x_{t+1}), e_{s_t} - e_{v_t} \rangle < 0$, or active-vertex LMO tie-breaking):
     - From any 3-sparse iterate ($|S_0| = 3$), at most **$0$** consecutive swap steps can occur;
     - From any 2-sparse iterate ($|S_0| = 2$), at most **$1$** consecutive swap step can occur (a $6\times$ exact tightening of Lacoste-Julien & Jaggi's $3!/1! = 6$ bound), and $1$ is attained (Part 2 at $k = 1$);
     - From any 1-sparse vertex ($|S_0| = 1$), at most **$2$** consecutive swap steps can occur, and $2$ is attained by a strictly convex quadratic on $\Delta_3$.
   - *(b) AFW on $\Delta_n$ ($n \ge 2$):* At most **$n - 1$** consecutive drop steps can occur from any iterate, and $n - 1$ consecutive drop steps are attained on $\Delta_n$ by an explicit isotropic ($\kappa = 1$) quadratic.

### Proof of Theorem 4

**Part 1.** In (a), $\nabla f(x_0) = (-\frac{\varepsilon}{2}, 0, \frac{\varepsilon}{2})$, so $s_0 = e_1$, $v_0 = e_3$, $d^{\mathrm{PFW}} = e_1 - e_3$, and $\gamma^{\mathrm{PFW}} = \frac{\varepsilon}{2} < \varepsilon = (x_0)_3$, landing directly on $x_1^{\mathrm{PFW}} = x^*$. The AFW contraction was proved in Theorem 3(2). In (b), $x_0 - x^* = (-\frac{1}{8}, 0, \frac{1}{8})$ is an eigenvector of $Q = \mathrm{diag}(1, \kappa, 1)$ with eigenvalue $1$, so $\nabla f(x_0) = (-\frac{1}{8}, 0, \frac{1}{8})$, $h(x_0) = \frac{1}{64}$, and PFW moves $\gamma = \frac{1}{8} < \frac{1}{4}$ along $e_1 - e_3$ to reach $x_1^{\mathrm{PFW}} = x^*$. Meanwhile, both $d^{\mathrm{FW}} = (\frac{3}{4}, -\frac{1}{2}, -\frac{1}{4})$ and $d^{\mathrm{AW}} = (\frac{1}{4}, \frac{1}{2}, -\frac{3}{4})$ have gap $\frac{1}{8}$ and $d^\top Q d = \frac{5 + 2\kappa}{8}$, yielding $h(x_0) - h(x_1^{\mathrm{AFW}}) = \frac{(1/8)^2}{2(5+2\kappa)/8} = \frac{1}{16(5+2\kappa)} = \frac{4}{5+2\kappa} h(x_0)$, proving (22).

**Part 2.** At step $t \in \{0, \dots, k-1\}$, by induction $S_t = \{0, 1, \dots, k-t\} \cup \{k+1, \dots, k+t\}$ with weights $x_0 = 1 - k\varepsilon$ and $x_i = \varepsilon$ for $i \in S_t \setminus \{0\}$. For $g = x - c$:
- $g_0 = 0$;
- for active $i \in \{1, \dots, k-t\}$, $g_i = \frac{1}{10} + i\frac{\varepsilon}{10k}$, uniquely maximized at $v_t = k - t$;
- for inactive $j \in \{k+t+1, \dots, 2k\}$, $g_j = -1 + (j-k)\frac{\varepsilon}{10k}$, uniquely minimized at $s_t = k + t + 1 \notin S_t$;
- for previously filled active $j \in \{k+1, \dots, k+t\}$, $g_j = -1 + \varepsilon + (j-k)\frac{\varepsilon}{10k} > g_{k+t+1}$ (since $\varepsilon > k \cdot \frac{\varepsilon}{10k}$);
- for previously dropped inactive $i \in \{k-t+1, \dots, k\}$, $g_i = \frac{1}{10} - \varepsilon + i\frac{\varepsilon}{10k} > 0 > g_{s_t}$.
Hence $v_t = k - t$ and $s_t = k + t + 1$ are strictly unique, $g_t^{\mathrm{PW}} = \frac{11}{10} + O(\varepsilon)$, and the unconstrained quadratic minimizer $\gamma_{\mathrm{unc}} := \frac{g_t^{\mathrm{PW}}}{2} > \frac{1}{2} > \varepsilon = \gamma_{\max}$, so constrained ELS clips at $\gamma_t = \gamma_{\max} = \varepsilon$, forcing a full swap step of size $\varepsilon$ with progress $\varepsilon g_t^{\mathrm{PW}} - \varepsilon^2 = \frac{11}{10}\varepsilon + O(\varepsilon^2)$. Summing over $t = 0, \dots, k-1$ yields $O(k\varepsilon)$ total progress. For AFW at $x_0$, $\langle g, x_0 \rangle = O(k\varepsilon)$, so $g_0^{\mathrm{FW}} = 1 + O(k\varepsilon) > \frac{1}{10} + O(k\varepsilon) = g_0^{\mathrm{AW}}$; AFW takes $d_0^{\mathrm{FW}} = e_{k+1} - x_0$ ($\|d_0^{\mathrm{FW}}\|^2 = 2 + O(k\varepsilon)$), obtaining progress $\frac{(g_0^{\mathrm{FW}})^2}{2\|d_0^{\mathrm{FW}}\|^2} = \frac{1}{4} - O(k\varepsilon)$.

**Part 3(a).** If $|S_0| = 3$, no vertex lies outside $S_0$, so $0$ swap steps are possible. If $|S_0| = 2$, suppose step $0$ swaps $v_0 \in S_0$ to the unique inactive vertex $s_0 \notin S_0$, reaching $x_1$ with $S_1 = (S_0 \setminus \{v_0\}) \cup \{s_0\}$. Because exact line search hit $\gamma_{\max} = (x_0)_{v_0}$, optimality on $[0, \gamma_{\max}]$ gives $\langle \nabla f(x_1), e_{s_0} - e_{v_0} \rangle \le 0$, i.e., $\nabla_{s_0} f(x_1) \le \nabla_{v_0} f(x_1)$. At $x_1$, the unique vertex outside $S_1$ is $v_0$ itself; under strict boundary swaps ($\nabla_{s_0} f(x_1) < \nabla_{v_0} f(x_1)$) or active-vertex tie-breaking (preferring $s_0 \in S_1$ over $v_0 \notin S_1$), $s_1 \neq v_0$, so step $1$ cannot be a swap step. If $|S_0| = 1$, a swap step moves strictly between vertices of $\Delta_3$ with strict decrease of $f$, so at most $3 - 1 = 2$ consecutive swaps are possible. Attainment of $2$ swaps is witnessed by $f(x) = \frac{1}{2} x^\top Q x + b^\top x$ with strictly positive definite $Q = \begin{pmatrix} 100 & 0 & 20 \\ 0 & 1 & 0 \\ 20 & 0 & 5 \end{pmatrix}$ and $b = (0, -10, -25)^\top$: starting at $e_1$, $\nabla f(e_1) = (100, -10, -5)$ uniquely selects $e_2$ with $g^{\mathrm{PW}} = 110 > 101 = (e_2 - e_1)^\top Q (e_2 - e_1)$ (full swap $e_1 \to e_2$), and $\nabla f(e_2) = (0, -9, -25)$ uniquely selects $e_3$ with $g^{\mathrm{PW}} = 16 > 6 = (e_3 - e_2)^\top Q (e_3 - e_2)$ (full swap $e_2 \to e_3$).

**Part 3(b).** Each AFW drop step decreases $|S_t|$ by $1$ and $|S_t| \ge 1$, so at most $|S_0| - 1 \le n - 1$ consecutive drop steps can occur. Conversely, on $\Delta_n$ ($n \ge 2$) with $f(x) = \frac{1}{2}\|x\|^2 + \sum_{i=1}^{n-1} C_i x_i$ ($C_i := 100^{n-i}$ for $1 \le i \le n-1$, $C_n := 0$) starting from $x_0 = (\frac{1}{n+1}, \dots, \frac{1}{n+1}, \frac{2}{n+1})$, we prove by induction on $t = 0, \dots, n - 2$ (setting $m := n - t \in \{2, \dots, n\}$) that $S_t = \{t+1, \dots, n\}$ with $(x_t)_i = \frac{1}{m+1}$ for $t+1 \le i \le n-1$ and $(x_t)_n = \frac{2}{m+1}$, and that step $t$ executes a full away drop of vertex $t + 1$:
- *Strict uniqueness of $v_t = t + 1$ and $s_t = n$:* For $i \in \{t+2, \dots, n-1\}$, $g_i = C_i + \frac{1}{m+1} \le \frac{1}{100} C_{t+1} + \frac{1}{m+1} < C_{t+1} + \frac{1}{m+1} = g_{t+1}$, while $g_n = \frac{2}{m+1} \le \frac{2}{3} < 100 \le g_i$ for all $i \le n-1$. Thus $v_t = t+1$ and $s_t = n$ are strictly unique.
- *Exact selection $g_t^{\mathrm{AW}} > g_t^{\mathrm{FW}}$:* Using $\|x_t\|^2 = \frac{m + 3}{(m+1)^2}$ and $\sum_{j=t+2}^{n-1} C_j = \frac{100^{m-1} - 100}{99} < \frac{1}{99} C_{t+1}$ (empty sum $0$ when $m = 2$),
  $$
  g_t^{\mathrm{FW}} = \langle g, x_t \rangle - g_n = \frac{1}{m+1}\sum_{j=t+1}^{n-1} C_j - \frac{m - 1}{(m+1)^2}, \qquad
  g_t^{\mathrm{AW}} = g_{t+1} - \langle g, x_t \rangle = \frac{m}{m+1} C_{t+1} - \frac{1}{m+1}\sum_{j=t+2}^{n-1} C_j - \frac{2}{(m+1)^2}.
  $$
  For $m = 2$ ($t = n - 2$, $C_{n-1} = 100$), direct evaluation gives $g_{n-2}^{\mathrm{FW}} = \frac{299}{9}$ and $g_{n-2}^{\mathrm{AW}} = \frac{598}{9} = 2 g_{n-2}^{\mathrm{FW}} > g_{n-2}^{\mathrm{FW}}$. For $m \ge 3$ ($C_{t+1} \ge 100^2$), $g_t^{\mathrm{FW}} < \frac{100}{99(m+1)} C_{t+1}$ and $g_t^{\mathrm{AW}} > \frac{99m - 1}{99(m+1)} C_{t+1} - 1$, so $g_t^{\mathrm{AW}} - g_t^{\mathrm{FW}} > \frac{99m - 201}{99(m+1)} C_{t+1} - 1 \ge \frac{96}{396}\cdot 100^2 - 1 > 2000 > 0$.
- *Full drop $\gamma_{\mathrm{unc}}^{\mathrm{AW}} > \gamma_{\max}^{\mathrm{AW}}$:* Since $\|d_t^{\mathrm{AW}}\|^2 = \|x_t - e_{t+1}\|^2 \le 2$ and $g_t^{\mathrm{AW}} \ge \frac{598}{9} > 66$ for every $m \ge 2$, the unconstrained quadratic minimizer satisfies $\gamma_{\mathrm{unc}}^{\mathrm{AW}} := \frac{g_t^{\mathrm{AW}}}{\|d_t^{\mathrm{AW}}\|^2} > 33 > \frac{1}{2} \ge \frac{1}{m} = \gamma_{\max}^{\mathrm{AW}}$, so constrained ELS clips at $\gamma_t = \gamma_{\max}^{\mathrm{AW}} = \frac{1}{m}$.
Applying the full drop $\gamma_t = \frac{1}{m}$ drops $(x_{t+1})_{t+1} = 0$ and multiplies every remaining coordinate $i \in \{t+2, \dots, n\}$ by $1 + \frac{1}{m} = \frac{m+1}{m}$, mapping $\frac{1}{m+1} \mapsto \frac{1}{m}$ and $\frac{2}{m+1} \mapsto \frac{2}{m}$ and closing the induction for all $n \ge 2$. $\square$

---

## 6. Theorem 5: Exact Interior-vs-Face-vs-Vertex Optimum Trichotomy and Riccati Phase Transition

**Theorem 5 (Exact Boundary-Transition Trichotomy for Standard FW, Open-Loop FW, and AFW).**

1. **(Regime I — Interior Optimum with Inradius $r > 0$).**
   - *(a) Exact two-term contraction and upper-bound crossover:* Let $f \in \mathcal{F}_{\mu, L}$ ($0 < \mu \le L$) have minimizer $x^* \in \mathrm{int}(\mathcal{D})$ with $B(x^*, r) \subseteq \mathcal{D}$ ($r > 0$). Then every interior step ($\gamma_t < 1$) of short-step or exact-line-search standard FW satisfies
     $$
     h(x_{t+1}) \;\le\; h(x_t)\left(1 - \frac{\big(\sqrt{h(x_t)} + r\sqrt{2\mu}\big)^2}{2 L D^2}\right), \tag{23}
     $$
     whose sublinear term $\sqrt{h(x_t)}$ and linear term $r\sqrt{2\mu}$ cross at the upper-bound threshold $h_{\mathrm{crit}} := 2 \mu r^2$ (between the $O(L D^2 / t)$ term for $h(x_t) \gg h_{\mathrm{crit}}$ and the linear factor $1 - \frac{\mu r^2}{L D^2}$ for $h(x_t) \ll h_{\mathrm{crit}}$).
   - *(b) Universal 2-step vertex-LMO open-loop interior lower bound (cf. Harks 2026, Thm. 2 & eq. (18), for adjacent-iterate $O(\gamma_t)$ oscillation):* On $f(x) = \frac{\mu}{2}(x - x^*)^2$ over $[x^* - r, x^* + r] \subset \mathbb{R}$ (inradius $r > 0$, diameter $D = 2r$) with a vertex-valued LMO $s_t \in \{x^* - r, x^* + r\}$, **every** open-loop FW schedule $(\gamma_t)_{t \ge 0} \subset [0, 1]$ and every initial point $x_0 \in [x^* - r, x^* + r]$ satisfy, for **every** $t \ge 0$:
     $$
     \max\!\big(h(x_t), \, h(x_{t+1})\big) \;\ge\; \frac{\mu r^2}{2}\left(\frac{\gamma_t}{2 - \gamma_t}\right)^2. \tag{24}
     $$
     In particular, $\gamma_t = \frac{\ell}{t + \ell}$ obeys $\max(h_t, h_{t+1}) \ge \frac{\mu r^2}{2}\left(\frac{\ell}{2t + \ell}\right)^2 = \Omega(\ell^2 / t^2)$, and log-adaptive open-loop schedules $\gamma_t = \frac{2 + \ln(t+1)}{t + 2 + \ln(t+1)}$ incur $\Omega((\ln t)^2 / t^2)$ at this interior optimum.

2. **(Regime II — Boundary-Edge Optimum on $\Delta_3$ and Exact $M z_0 = \frac{1}{2}$ Vertex-LMO Riccati Phase Transition).**
   *For $M > 0$ and $z_0 \in (0, 1)$, consider $f_M(x) := \frac{1}{2}\|x - (\frac{1}{2}, \frac{1}{2}, -M)\|^2$ ($\kappa = 1$) on $\Delta_3$, whose unique minimizer is the boundary-edge midpoint $x^* = (\frac{1}{2}, \frac{1}{2}, 0)$ with strict complementarity margin $M$, initialized at $x_0 = (\frac{1-z_0}{2}, \frac{1-z_0}{2}, z_0)$ under a vertex-valued LMO $s_t \in \{e_1, e_2, e_3\}$.*
   - *(a) Supercritical finite termination ($M z_0 \ge \frac{1}{2}$):* Under either initial vertex tie choice $s_0 \in \{e_1, e_2\}$, standard exact-line-search FW clips $\gamma_0 = 1$ ($x_1 = s_0 \in \{e_1, e_2\}$) and terminates **exactly in 2 steps** ($x_2 = x^*$, $h(x_2) = 0$).
   - *(b) Subcritical infinite $\Omega(1/t)$ zig-zagging ($0 < M z_0 < \frac{1}{2}$):* Write $x_t = (\frac{1-z_t}{2} \mp \delta_t, \frac{1-z_t}{2} \pm \delta_t, z_t)$ ($\delta_t \ge 0$), $u_t := M z_t$, and $r_t := \delta_t / u_t$. Under either initial vertex tie choice $s_0 \in \{e_1, e_2\}$, we have $\gamma_t < 1$ strictly for every $t \ge 0$, the LMO vertex is strictly unique and the sign of $(x_t)_1 - (x_t)_2$ strictly alternates for every $t \ge 1$ (after the initial tie at $t = 0$), and the iterates satisfy the **exact algebraic Riccati identities**
     $$
     r_{t+1} \;=\; \frac{1 + 2 r_t u_t + \frac{3}{2}\frac{z_t}{M}}{1 + 2(r_t - 1)u_t}, \qquad \frac{1}{u_{t+1}} - \frac{1}{u_t} \;=\; 2(r_t + r_{t+1}). \tag{25}
     $$
     Consequently, whenever $M \ge 1$ and $0 < M z_0 \le \frac{1}{12}$, the invariant $r_t \in [0, 2]$ holds inductively for all $t \ge 0$, yielding the explicit all-$t$ lower bound and universal $M$-independent asymptotic
     $$
     h(x_t) \;\ge\; M z_t \;\ge\; \frac{1}{8 t + \frac{1}{M z_0}} \quad (\forall t \ge 0), \qquad \lim_{t \to \infty} t \, h(x_t) \;=\; \frac{1}{4}. \tag{26}
     $$
   - *(c) Instantaneous AFW separation:* For every $M > 0$ and every $z_0 \in (0, \frac{1}{2})$, exact-line-search AFW from the exact same $x_0$ executes a single away drop step on $e_3$ and terminates **exactly in 1 step** ($x_1^{\mathrm{AFW}} = x^*$).

3. **(Regime III — Strict Vertex Optimum).**
   *If $x^* = e_1 \in \Delta_n$ satisfies $\nabla_j f(x_0) > \nabla_1 f(x_0)$ for all $j \ge 2$ and $g(x_0) \ge L \|e_1 - x_0\|^2$, then exact-line-search FW, short-step FW, and any open-loop FW schedule with $\gamma_0 = 1$ all terminate in 1 exact step ($x_1 = x^*$, $h(x_1) = 0$).*

### Proof of Theorem 5

**Part 1(a).** If $\nabla f(x_t) = 0$, then $x_t = x^*$ and $h(x_t) = h(x_{t+1}) = 0$, so (23) holds trivially. Otherwise, $\nabla f(x_t) \neq 0$, and since $x^* - r \frac{\nabla f(x_t)}{\|\nabla f(x_t)\|} \in B(x^*, r) \subseteq \mathcal{D}$, LMO optimality gives
$$
g(x_t) \ge \langle \nabla f(x_t), x_t - x^* \rangle + r \|\nabla f(x_t)\| \ge h(x_t) + r\sqrt{2\mu h(x_t)},
$$
where the second inequality uses convexity ($\langle \nabla f(x_t), x_t - x^* \rangle \ge h(x_t)$) and $\mu$-strong convexity ($\|\nabla f(x_t)\|^2 \ge 2\mu h(x_t)$). Substituting into $h(x_t) - h(x_{t+1}) \ge \frac{g(x_t)^2}{2 L D^2}$ yields (23). At $h = h_{\mathrm{crit}} = 2\mu r^2$, both terms $\sqrt{h}$ and $r\sqrt{2\mu}$ are equal, giving exactly $4\times$ the asymptotic rate $\frac{\mu r^2}{L D^2}$.

**Part 1(b).** Let $e_t := x_t - x^*$. Because the LMO is vertex-valued ($s_t \in \{x^* - r, x^* + r\}$), if $e_t > 0$ then $s_t = x^* - r$, if $e_t < 0$ then $s_t = x^* + r$, and if $e_t = 0$ then $s_t \in \{x^* - r, x^* + r\}$ yields $|e_{t+1}| = \gamma_t r$ directly. In every case, $|e_{t+1}| \ge \gamma_t r - (1 - \gamma_t)|e_t|$, so
$$
(2 - \gamma_t)\max(|e_t|, |e_{t+1}|) \ge (1 - \gamma_t)|e_t| + |e_{t+1}| \ge \gamma_t r \implies \max(|e_t|, |e_{t+1}|) \ge \frac{\gamma_t r}{2 - \gamma_t},
$$
and squaring with $\frac{\mu}{2}$ yields (24).

**Part 2.** For $x = (\frac{1-z}{2} - \delta, \frac{1-z}{2} + \delta, z)$ with $\delta \ge 0$ and $z > 0$: $\nabla f_M(x) = (-\frac{z}{2} - \delta, -\frac{z}{2} + \delta, z + M)$. When $\delta > 0$, $s = e_1$ is the strictly unique LMO minimizer over $\Delta_3$ (since $-\frac{z}{2} - \delta < -\frac{z}{2} + \delta$ and $-\frac{z}{2} - \delta < 0 < z + M$); at $t = 0$ ($\delta_0 = 0$), the two vertices $e_1, e_2$ tie strictly ahead of $e_3$, and by coordinate symmetry $(x_1, x_2) \leftrightarrow (x_2, x_1)$ either vertex choice $s_0 \in \{e_1, e_2\}$ produces identical $(z_t, \delta_t)$ (without loss of generality take $s_0 = e_1$). Then $d = e_1 - x = (\frac{1+z}{2} + \delta, -\frac{1-z}{2} - \delta, -z)$,
$$
g = \delta + 2\delta^2 + \frac{3}{2}z^2 + M z, \qquad \|d\|^2 = \frac{1}{2} + 2\delta + 2\delta^2 + \frac{3}{2}z^2, \qquad h(x) = \delta^2 + \frac{3}{4}z^2 + M z.
$$
Hence $\|d\|^2 - g = \frac{1}{2} + \delta - M z$.
- *(a)* At $t = 0$, $\delta_0 = 0$, so $\gamma_0 = \min(1, g_0/\|d_0\|^2) = 1 \iff M z_0 \ge \frac{1}{2}$. Then $x_1 = s_0 \in \{e_1, e_2\}$ (say $e_1$), $\nabla f_M(e_1) = (\frac{1}{2}, -\frac{1}{2}, M)$ uniquely selects the opposite edge vertex $s_1 = e_2$, $\gamma_1 = \frac{1}{2}$, and $x_2 = (\frac{1}{2}, \frac{1}{2}, 0) = x^*$.
- *(b)* If $M z_0 < \frac{1}{2}$, then inductively $z_{t+1} = (1-\gamma_t)z_t < z_t$ keeps $M z_t < \frac{1}{2} \le \frac{1}{2} + \delta_t$, so $\gamma_t = g_t / \|d_t\|^2 < 1$ for all $t \ge 0$ and
  $$
  \frac{\gamma_t}{1 - \gamma_t} = \frac{g_t}{\|d_t\|^2 - g_t} = \frac{u_t + \delta_t + 2\delta_t^2 + \frac{3}{2}z_t^2}{\frac{1}{2} + \delta_t - u_t} = 2 u_t \, \frac{1 + r_t + 2 r_t^2 u_t + \frac{3}{2}\frac{z_t}{M}}{1 + 2(r_t - 1)u_t}.
  $$
  Now $(x_{t+1})_1 - (x_{t+1})_2 = -2(1-\gamma_t)\delta_t + \gamma_t$, so dividing by $2 u_{t+1} = 2(1-\gamma_t)u_t$ yields
  $$
  \frac{(x_{t+1})_1 - (x_{t+1})_2}{2 u_{t+1}} = \frac{1}{2}\frac{\gamma_t}{(1-\gamma_t)u_t} - r_t = \frac{1 + r_t + 2 r_t^2 u_t + \frac{3}{2}\frac{z_t}{M}}{1 + 2(r_t - 1)u_t} - r_t = \frac{1 + 2 r_t u_t + \frac{3}{2}\frac{z_t}{M}}{1 + 2(r_t - 1)u_t} > 0,
  $$
  where the $2 r_t^2 u_t$ terms cancel identically. Because this quantity is strictly positive, $(x_{t+1})_1 > (x_{t+1})_2$ strictly (sign alternates every step), it equals $r_{t+1} = \delta_{t+1}/u_{t+1}$, and $\frac{1}{u_{t+1}} - \frac{1}{u_t} = \frac{\gamma_t}{(1-\gamma_t)u_t} = 2(r_t + r_{t+1})$, proving (25). When $M \ge 1$ and $u_0 \le \frac{1}{12}$, if $r_t \in [0, 2]$ and $u_t \le u_0 \le \frac{1}{12}$ (so $z_t/M \le u_t$), then $r_{t+1} \le \frac{1 + (4 + \frac{3}{2})u_t}{1 - 2 u_t} \le \frac{1 + 11/24}{1 - 1/6} = \frac{7}{4} < 2$, closing the induction. Thus $\frac{1}{u_{t+1}} - \frac{1}{u_t} \le 2(2 + 2) = 8$, telescoping to $\frac{1}{u_t} \le \frac{1}{u_0} + 8 t$, i.e., $h(x_t) \ge u_t \ge \frac{1}{8 t + 1/u_0}$. Moreover, since the numerator of (25) exceeds its positive denominator by $2 u_t + \frac{3}{2}\frac{z_t}{M} > 0$, we have $r_{t+1} > 1$ for every $t \ge 0$, whence $\frac{1}{u_{t+1}} - \frac{1}{u_t} = 2(r_t + r_{t+1}) > 2$ and thus $u_t \to 0$. Passing to the limit in (25) yields $r_t \to 1$, so $\frac{1}{u_{t+1}} - \frac{1}{u_t} \to 4$, and Stolz–Cesàro gives $t u_t \to \frac{1}{4}$. Finally, $h(x_t) = u_t + (\frac{3}{4} + M^2 r_t^2) z_t^2 = u_t + O(u_t^2)$, so $t h(x_t) \to \frac{1}{4}$, proving (26).
- *(c)* At $x_0 = (\frac{1-z_0}{2}, \frac{1-z_0}{2}, z_0)$, $g_0^{\mathrm{AW}} = (1 - z_0)(M + \frac{3}{2}z_0) > z_0(M + \frac{3}{2}z_0) = g_0^{\mathrm{FW}}$ for all $z_0 \in (0, \frac{1}{2})$, so AFW picks $d_0^{\mathrm{AW}} = x_0 - e_3$ with $\|d_0^{\mathrm{AW}}\|^2 = \frac{3}{2}(1-z_0)^2$ and unconstrained minimizer $\gamma_{\mathrm{unc}}^{\mathrm{AW}} := \frac{M + \frac{3}{2}z_0}{\frac{3}{2}(1-z_0)} > \frac{z_0}{1 - z_0} = \gamma_{\max}^{\mathrm{AW}}$, so constrained ELS clips at $\gamma_{\max}^{\mathrm{AW}}$, dropping $e_3$ in 1 exact step to $x_1^{\mathrm{AFW}} = (\frac{1}{2}, \frac{1}{2}, 0) = x^*$.

**Part 3.** Direct substitution gives $s_0 = e_1$ and $\gamma_0 = 1$, hence $x_1 = e_1 = x^*$. $\square$

---

## 7. Verification and Scope

All algebraic identities, `LDL^T` Gram PSD certificates (including nonzero $g^* \neq 0$ and strict PD checks), THG interpolation checks, exact rational trajectories (including both initial tie branches in Theorem 5), fail-closed negative controls, AST zero-float/zero-division/zero-power self-audit, strict `prior-art.json` schema validation, and fail-closed `EXPECTED_COUNTS` enforcement are implemented in `verify.py` (pure Python 3 standard library: `ast`, `json`, `os`, `sys`, `fractions.Fraction`), run via `python3 -B -I -O -W error verify.py`. Finite parameter/grid replays verify the stated witnesses and certificates directly, while universal quantifiers over all dimensions, horizons $T$, $n \ge 2$, and functions rest on the analytic proofs in Sections 2–6.

## References

- G. Braun, A. Carderera, C. W. Combettes, H. Hassani, A. Karbasi, A. Mokhtari, and S. Pokutta (2022/2025), *Conditional Gradient Methods*, arXiv:2211.14103v5.
- G. Braun, S. Pokutta, and D. Zink (2017/2018), *Lazifying Conditional Gradient Algorithms*, ICML 2017 / JMLR 2019, arXiv:1610.05120v4.
- M. D. Canon and C. D. Cullum (1968), *A Tight Upper Bound on the Rate of Convergence of Frank-Wolfe Algorithm*, SIAM J. Control 6(4):509–516.
- L. Eriksson (2026), *Exact Variational-Ball, Gradient-Flow, and Bi-Sparse Simplex Geometry for Sharp Rates in Convex Optimization*, Zenodo record 24669125.
- M. Frank and P. Wolfe (1956), *An algorithm for quadratic programming*, Naval Research Logistics Quarterly 3(1–2):95–110.
- R. M. Freund and P. Grigas (2016), *New Analysis and Results for the Frank-Wolfe Method*, Mathematical Programming 155:199–230.
- D. Garber and E. Hazan (2015), *Faster Rates for the Frank-Wolfe Method over Strongly-Convex Sets*, ICML 2015, arXiv:1406.1305v2.
- J. Guélat and P. Marcotte (1986), *Some comments on Wolfe's 'away step'*, Mathematical Programming 35(1):110–119.
- D. H. Gutman and J. F. Peña (2021), *The condition number of a function relative to a set*, SIAM J. Optim. 31(1):213–241, arXiv:1901.08359v4.
- J. Halbey, D. Deza, M. Zimmer, C. Roux, B. Stellato, and S. Pokutta (2026), *Lower Bounds for Frank-Wolfe on Strongly Convex Sets*, arXiv:2602.04378v3.
- J. Halbey, C. Roux, and S. Pokutta (2026), *Curvature-Dependent Lower Bounds for Frank-Wolfe*, arXiv:2605.10595v2.
- T. Harks (2026), *Last-Iterate Convergence of Frank–Wolfe for Nonlinear Variational Inequalities on Polytopes*, arXiv:2610.17127v1.
- M. Jaggi (2013), *Revisiting Frank-Wolfe: Projection-Free Sparse Convex Optimization*, ICML 2013, PMLR 28(1):427–435.
- S. Lacoste-Julien and M. Jaggi (2015), *On the Global Linear Convergence of Frank-Wolfe Optimization Variants*, NeurIPS 2015, arXiv:1511.05932v1.
- A. Luner and B. Grimmer (2024/2026), *Performance Estimation for Smooth and Strongly Convex Sets*, Mathematical Programming, doi:10.1007/s10107-026-02373-x, arXiv:2410.14811v3.
- J. Peña and D. Rodriguez (2019), *Polytope conditioning and linear convergence of the Frank-Wolfe algorithm*, Mathematical Programming 176:423–449, arXiv:1512.06142v3.
- S. Pokutta (2026), *Frank-Wolfe Beyond 1/t Convergence*, arXiv:2604.28006v3.
- F. Rinaldi and D. Zeffiro (2020/2022), *Avoiding bad steps in Frank Wolfe variants*, arXiv:2012.12737v5.
- A. B. Taylor, J. M. Hendrickx, and F. Glineur (2017), *Smooth strongly convex interpolation and exact worst-case performance of first-order methods*, Mathematical Programming 161:307–345, doi:10.1007/s10107-016-1009-3.
- A. B. Taylor, J. M. Hendrickx, and F. Glineur (2017), *Exact Worst-case Performance of First-order Methods for Composite Convex Optimization*, SIAM J. Optim. 27(3):1283–1313, arXiv:1512.07516v4.
- K. Tsuji, K. Tanaka, and S. Pokutta (2022), *Sparser Kernel Herding with Pairwise Conditional Gradients without Swap Steps*, ICML 2022, arXiv:2110.12650v3.
- M. Upadhyaya, S. Das Gupta, A. B. Taylor, S. Banert, and P. Giselsson (2025/2026), *The AutoLyap software suite for computer-assisted Lyapunov analyses of first-order methods*, arXiv:2506.24076v2.
- E. Wirth, T. Kerdreux, and S. Pokutta (2023), *Acceleration of Frank-Wolfe Algorithms with Open-Loop Step-Sizes*, AISTATS 2023, arXiv:2205.12838v10.
- E. Wirth, J. Peña, and S. Pokutta (2025), *Accelerated Affine-Invariant Convergence Rates of the Frank-Wolfe Algorithm with Open-Loop Step-Sizes*, Mathematical Programming, arXiv:2310.04096v3.
- E. Wirth, J. Peña, and S. Pokutta (2025), *Adaptive Open-Loop Step-Sizes for Accelerated Convergence Rates of the Frank-Wolfe Algorithm*, arXiv:2505.09886v1.
- P. Wolfe (1970), *Convergence theory in nonlinear programming*, in Integer and Nonlinear Programming, North-Holland, pp. 1–36.
- R. Zhao (2026), *On the Convergence Rate of the Duality Gap in the Generalized Frank-Wolfe Method Under the Weak Growth Condition*, arXiv:2608.23767v1.
