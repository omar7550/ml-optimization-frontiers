# Exact Stability Frontiers, Negative-Inertia Super-$2/L$ Barrier Breaking, Strongly Monotone Contraction, and Dominance Reversal for Inertial Forward–Backward Splitting

## 1. Problem Statement, Pedigree, and Summary of Main Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and induced norm $\|\cdot\|$. For $\mu \ge 0$, let $\mathcal{M}_\mu(\mathcal{H})$ denote the class of maximally monotone, $\mu$-strongly monotone set-valued operators $A : \mathcal{H} \rightrightarrows \mathcal{H}$, i.e.,
$$
\langle u - v,\; x - y \rangle \ge \mu \|x - y\|^2 \qquad \forall (x, u), (y, v) \in \operatorname{gra}(A).
$$
For $L > 0$, let $\mathcal{C}_{1/L}(\mathcal{H})$ denote the class of $L^{-1}$-cocoercive (inverse-strongly monotone) single-valued operators $B : \mathcal{H} \to \mathcal{H}$, i.e.,
$$
\langle B(x) - B(y),\; x - y \rangle \ge \frac{1}{L}\|B(x) - B(y)\|^2 \qquad \forall x, y \in \mathcal{H},
$$
and adopt the convention that $\mathcal{C}_{1/0}(\mathcal{H})$ denotes the class of constant operators $B(x) \equiv b_0$ ($L = 0$). Every $B \in \mathcal{C}_{1/L}(\mathcal{H})$ is maximally monotone and $L$-Lipschitz continuous; in particular, by the Baillon–Haddad theorem, $\nabla f \in \mathcal{C}_{1/L}(\mathcal{H})$ whenever $f : \mathcal{H} \to \mathbb{R}$ is convex and differentiable with $L$-Lipschitz gradient. We consider the classical structured monotone inclusion
$$
0 \in A(x_\star) + B(x_\star), \qquad Z := (A + B)^{-1}(0) \neq \emptyset. \tag{MI}
$$
When $\mu > 0$, $A + B$ is $\mu$-strongly monotone and $Z = \{x_\star\}$ is a singleton.

Given a step size $\gamma > 0$ and two real inertial extrapolation parameters $(\alpha, \beta) \in \mathbb{R}^2$, we study the unified two-parameter **Double-Inertial Forward–Backward (DiFB)** splitting iteration initialized at $(x_0, x_{-1}) \in \mathcal{H}^2$:
$$
z_k := x_k + \beta (x_k - x_{k-1}), \qquad
x_{k+1} := J_{\gamma A}\Bigl(x_k + \alpha (x_k - x_{k-1}) - \gamma B(z_k)\Bigr), \tag{DiFB}
$$
where $J_{\gamma A} := (\operatorname{Id} + \gamma A)^{-1} : \mathcal{H} \to \mathcal{H}$ is the resolvent of $A$. Throughout, we work with the two dimensionless problem parameters
$$
c := \gamma L \ge 0, \qquad \tau := \gamma \mu \ge 0.
$$

Two foundational algorithms in operator splitting are exact one-dimensional slices of (DiFB):

1. **Moudafi–Oliny Inertial Forward–Backward (MO-iFB, $\beta = 0$):** Introduced by A. Moudafi and M. Oliny (*J. Comput. Appl. Math.* **155**(2):447–454, 2003; DOI `10.1016/S0377-0427(02)00906-8`; 364 OpenAlex / 253 Crossref / 240 OpenCitations citations), evaluating $B$ at the current iterate $x_k$:
   $$
   x_{k+1} = J_{\gamma A}\bigl(x_k + \alpha (x_k - x_{k-1}) - \gamma B(x_k)\bigr). \tag{MO-iFB}
   $$
   When $A = \partial g$ and $B = \nabla f$, (MO-iFB) is the proximal Heavy-Ball / iPiano scheme (Ochs, Chen, Brox, and Pock, *SIAM J. Imaging Sci.* **7**(2):1388–1419, 2014).
2. **Lorenz–Pock Inertial Forward–Backward (LP-iFB, $\beta = \alpha$):** Introduced by D. A. Lorenz and T. Pock (*J. Math. Imaging Vis.* **51**(2):311–325, 2015; DOI `10.1007/s10851-014-0523-2`; `arXiv:1403.3522v2`; 547 OpenAlex / 389 Crossref / 356 OpenCitations citations), evaluating both the resolvent argument and $B$ at the Nesterov-extrapolated point $y_k = x_k + \alpha (x_k - x_{k-1})$:
   $$
   y_k = x_k + \alpha (x_k - x_{k-1}), \qquad x_{k+1} = J_{\gamma A}\bigl(y_k - \gamma B(y_k)\bigr). \tag{LP-iFB}
   $$

A third notable slice is $(\alpha, \beta) = (0, 1)$, yielding **Cocoercive Reflected Forward–Backward** $x_{k+1} = J_{\gamma A}(x_k - \gamma B(2x_k - x_{k-1}))$ (Malitsky 2015; Cevher and Vũ 2021, specialized to $B \in \mathcal{C}_{1/L}$), while setting $B = 0$ ($c = 0$) recovers the single-operator Alvarez–Attouch (2001) Inertial Proximal Point Algorithm (iPPA). Two-parameter inertial extrapolation $(\alpha, \beta)$ was also introduced in nonconvex block-proximal optimization by Pock and Sabach (iPALM, *SIAM J. Imaging Sci.* **9**(4):1756–1787, 2016).

### Context and Open Questions

Moudafi and Oliny (2003) proved weak convergence of (MO-iFB) for $\alpha_k \ge 0$ under an implicit summability condition $\sum \alpha_k \|x_k - x_{k-1}\|^2 < \infty$ (yielding conservative constant-$\alpha$ caps strictly inside $\alpha < 1/3$). Lorenz and Pock (`arXiv:1403.3522v2`, Theorem 2, eq. (17)) proved weak convergence of (LP-iFB) for non-negative nondecreasing $\alpha_k \in [0, 1/3)$ under $(1 - 3\alpha_k) M - (1 - \alpha_k)^2 \frac{\lambda_k}{2} L \ge \varepsilon M$, which for scalar metric $M = I$ and constant $(\alpha, \gamma)$ reads
$$
\alpha \in [0, 1/3), \qquad 0 < \gamma L < \frac{2(1 - 3\alpha)}{(1 - \alpha)^2}, \tag{1}
$$
and transferred it to preconditioned primal–dual splitting (`arXiv:1403.3522v2`, Theorem 5, iteration (21), conditions (22)–(24) for scalar metrics; Theorem 9 for operator preconditioning). More recently, **F. Roldán and C. Vega** (`arXiv:2412.02045v1`, Algorithm 2.3 and §5.1, eq. (5.2); *J. Optim. Theory Appl.* 2025, DOI `10.1007/s10957-025-02694-5`) studied the same two-extrapolation recurrence (DiFB) assuming $\alpha_n, \beta_n \in [0, 1]$ and proved weak convergence under constant-parameter specialization whenever $\alpha, \beta \in [0, 1]$, $\alpha - \frac{c}{2}\beta \ge 0$, and $1 - 3\alpha - \frac{c}{2}(1 - \beta)^2 > 0$ (which covers the full strict positive-inertia MO-iFB interior at $\beta = 0$ and the Branch-1 interior restricted to $\alpha, \beta \in [0, 1]$, whereas both $\beta < 0$ and $\beta > 1$ lie outside their parameter domain).

Building on Moudafi–Oliny (2003), Lorenz–Pock (2015), and Roldán–Vega (2024/2025), four fundamental exactness questions on $\mathcal{M}_\mu(\mathcal{H}) \times \mathcal{C}_{1/L}(\mathcal{H})$ remained open:

1. **Exact unified $(\alpha, \beta, \gamma L)$ frontier and negative-inertia super-$2/L$ barrier breaking:** Can negative inertia $\alpha < 0$ (and decoupled forward inertia $\beta \neq \alpha$) break the classical Baillon–Haddad / forward–backward ceiling $\gamma L < 2$ globally in Hilbert space?
2. **Complete analytical sharpness and exact boundary dichotomy:** Are the resulting $(\alpha, \gamma L)$ frontiers for (MO-iFB), (LP-iFB), and Branch 1 of (DiFB) analytically sharp across all of $\mathbb{R}^2$, and does weak convergence hold or fail *on* the exact boundary curves?
3. **Exact strongly monotone stability frontier and closed-form contraction factor:** For $A \in \mathcal{M}_\mu(\mathcal{H})$ ($\tau = \gamma \mu > 0$) and $B \in \mathcal{C}_{1/L}(\mathcal{H})$ ($c = \gamma L \ge 0$), what is the exact global nonlinear stability frontier and exact 1-step contraction factor of (MO-iFB), and does positive inertia strictly accelerate unaccelerated forward–backward?
4. **MO-iFB vs. LP-iFB comparison under strong monotonicity:** At $\tau = 0$, Lorenz–Pock strictly dominates Moudafi–Oliny for every nonzero $\alpha \in (-1, 1/3) \setminus \{0\}$. Does this dominance persist when $\tau > 0$, or does it reverse?

We resolve all four questions completely with self-contained nonlinear Hilbert-space Lyapunov proofs and matching exact 1D/2D linear operator witnesses.

### Summary of Main Theorems

- **Theorem 1 (Unified Double-Inertial Frontier, Exact Fourth-Power Coercivity Identity, and Super-$2/L$ Barrier Breaking up to $8/(3L)$):**
  For every $\alpha \in (-1, 1/3)$ and every $\beta \in \mathbb{R}$, define
  $$
  c_{\mathrm{Lyap}}(\alpha, \beta) := \min\!\left(\frac{2(1 - 3\alpha)}{(1 - \beta)^2},\; \frac{2(1 + \alpha)}{(1 + \beta)^2}\right)
  \qquad \Bigl(\text{with } \frac{\text{pos}}{0} := +\infty\Bigr),
  $$
  and for $c \in (0, c_{\mathrm{Lyap}}(\alpha, \beta)]$, define the three-term quadratic Lyapunov functional
  $$
  V_k(x_\star) := \|x_k - x_\star\|^2 - \alpha \|x_{k-1} - x_\star\|^2 + \delta(\alpha, \beta, c) \|x_k - x_{k-1}\|^2,
  \qquad
  \delta(\alpha, \beta, c) := \frac{1 + \alpha - \frac{c}{2}(1 - \beta^2)}{2}.
  $$
  1. *(Coercivity and exact fourth-power ridge identity)* On the optimal branch-matching ridge
     $$
     \beta^*(\alpha) := \frac{\sqrt{1 + \alpha} - \sqrt{1 - 3\alpha}}{\sqrt{1 + \alpha} + \sqrt{1 - 3\alpha}},
     \qquad
     c_{\max}(\alpha) := \frac{1}{2}\Bigl(\sqrt{1 + \alpha} + \sqrt{1 - 3\alpha}\Bigr)^2,
     $$
     the $2 \times 2$ Gram matrix $G$ of $V_k$ satisfies $\operatorname{tr}(G) = u^2 + \frac{1}{2}(u - v)^2 > 0$ and the exact fourth-power identity
     $$
     \det\bigl(G(\alpha, \beta^*(\alpha), c_{\max}(\alpha))\bigr) = \frac{\bigl(\sqrt{1 + \alpha} - \sqrt{1 - 3\alpha}\bigr)^4}{16} > 0
     \qquad \forall \alpha \in (-1, 1/3) \setminus \{0\},
     $$
     where $u = \sqrt{1 + \alpha}, v = \sqrt{1 - 3\alpha}$. Consequently, $G \succ 0$ holds for every $\alpha \in (-1, 1/3)$, $\beta \in \mathbb{R}$, and $c \in (0, c_{\mathrm{Lyap}}(\alpha, \beta)]$ except the single classical forward–backward boundary point $(\alpha, \beta, c) = (0, 0, 2)$ (where $V_k = \|x_k - x_\star\|^2$).
  2. *(Interior global weak convergence and $O(1/N)$ squared-increment rate)* For every $0 < c < c_{\mathrm{Lyap}}(\alpha, \beta)$, $(x_k)$ converges weakly in $\mathcal{H}$ to a zero $\bar{x} \in Z$ with minimum squared iterate increment $\min_{0 \le k \le N-1} \|x_{k+1} - x_k\|^2 \le \frac{\operatorname{tr}(M)}{\det(M)} \frac{V_0(x_\star)}{N}$.
  3. *(Super-$2/L$ barrier breaking)*
     - For **Lorenz–Pock ($\beta = \alpha$)**: $c_{\mathrm{Lyap}}(\alpha, \alpha) = \frac{2(1 - 3\alpha)}{(1 - \alpha)^2} > 2$ for every $\alpha \in (-1, 0)$, uniquely maximized at $\alpha = -\frac{1}{3}$ with **$c = \frac{9}{4} = 2.25$**.
     - For **Double-Inertial FB**: $\max_{(\alpha, \beta) \in (-1, 1/3) \times \mathbb{R}} c_{\mathrm{Lyap}}(\alpha, \beta) = \mathbf{\frac{8}{3}} \approx 2.6667$, uniquely attained at the exact rational negative-inertia pair **$({\alpha^*}, {\beta^*}) = \bigl(-\frac{2}{3}, -\frac{1}{2}\bigr)$** ($33.3\%$ above the classical $2/L$ ceiling).
     - For **Preconditioned Inertial Primal–Dual Splitting (`arXiv:1403.3522v2`, Theorems 5 & 9)**: under a uniformly positive-definite metric $M \succ 0$ and nonempty saddle-point set $Z \neq \emptyset$, negative inertia $\alpha = -\frac{1}{3}$ enlarges the preconditioned smooth step-size ceiling by $\frac{9}{8}$, and double inertia $(\alpha, \beta) = \bigl(-\frac{2}{3}, -\frac{1}{2}\bigr)$ enlarges it by $\frac{4}{3}$ (yielding $\tau L_Q < \frac{8}{3}(1 - \tau\sigma\|K\|^2)$ when $L_P = 0$).

- **Theorem 2 (Exact Analytical Sharpness, Complete $(\alpha, \gamma L)$-Plane Classification of MO-iFB and LP-iFB, and Exact Boundary Convergence Dichotomy):**
  1. *(Exact Branch-1 Jury polynomial and full-$\mathbb{R}$ branch partition)* On the explicit 2D skew-linear family $A = t u J \in \mathcal{M}_0(\mathbb{R}^2)$, $B = \frac{L}{1 + t^2 v^2}(t^2 v^2 I + t v J) \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ with $u = -c((1-\alpha)\beta - 2\alpha)$ and $v = 1 - 3\alpha$, the Schur–Cohn stability polynomial obeys the exact expansion
     $$
     J(\alpha, \beta, c;\, t u, t v) = (1 + \alpha)(1 - \alpha)^2 (1 - 3\alpha)\, c \Bigl[2(1 - 3\alpha) - c(1 - \beta)^2\Bigr]\, t^2 + O(t^4).
     $$
     Hence in every real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$, for every $\alpha \in (-1, 1/3)$, $\beta \neq 1$, and $c > \frac{2(1 - 3\alpha)}{(1 - \beta)^2}$, there exists an explicit rational $t > 0$ yielding geometric divergence $\|x_k\| \to \infty$ even from standard initialization $x_0 = x_{-1} \neq 0$. Thus **Branch 1 is analytically sharp everywhere it is active ($\sqrt{1 - 3\alpha}\,|1 + \beta| \le \sqrt{1 + \alpha}\,|1 - \beta|$)**, which for $\alpha \neq 0$ meets Branch 2 at the two crossings $\beta^*(\alpha) = \frac{u - v}{u + v} \in (-1, 1)$ and $\beta^{**}(\alpha) = 1/\beta^*(\alpha) \in (-\infty, -1) \cup (1, \infty)$: explicitly $\beta \in [\beta^{**}(\alpha), \beta^*(\alpha)]$ for $\alpha \in (-1, 0)$, $\beta \in (-\infty, \beta^*(\alpha)] \cup [\beta^{**}(\alpha), \infty)$ for $\alpha \in (0, 1/3)$, and $\beta \le 0$ for $\alpha = 0$ — covering all of Lorenz–Pock ($\beta = \alpha$), all positive-inertia Moudafi–Oliny ($\beta = 0, \alpha \in [0, 1/3)$), and both crossing curves including the global peak $\bigl(-\frac{2}{3}, -\frac{1}{2}, \frac{8}{3}\bigr)$.
  2. *(Complete $(\alpha, c)$-plane classification of MO-iFB and LP-iFB for $c > 0$ over all real Hilbert spaces $\dim\mathcal{H} \ge 2$)*
     - **Moudafi–Oliny ($\beta = 0$, $c > 0$):** Global weak convergence on $\mathcal{M}_0(\mathcal{H}) \times \mathcal{C}_{1/L}(\mathcal{H})$ holds across all real Hilbert spaces $\mathcal{H}$ (with $\dim\mathcal{H} \ge 2$ for necessity) **if and only if** $\alpha \in (-1, 1/3)$ and either $0 < c < 2(1 + \alpha)$ (for $\alpha \in (-1, 0]$) or $0 < c \le 2(1 - 3\alpha)$ (for $\alpha \in (0, 1/3)$). On the negative edge $c = 2(1+\alpha)$ ($\alpha \in (-1, 0]$), 1D $A = 0, B = L I$ produces a non-convergent period-2 oscillation even from $x_0 = x_{-1} \neq 0$; strictly outside the closed triangle (and on $\alpha \le -1$ or $\alpha \ge 1/3$ for every $c > 0$), explicit 1D/2D linear operators diverge exponentially from $x_0 = x_{-1} \neq 0$.
     - **Lorenz–Pock ($\beta = \alpha$, $c > 0$):** Aside from the decoupled even/odd standard forward–backward line $\alpha = -1, c \in (0, 2)$ (where $x_{k+1} = T(x_{k-1})$ converges weakly for equal initialization $x_0 = x_{-1}$ but can oscillate between two distinct solutions in $Z$ for arbitrary $x_0 \neq x_{-1}$, as $A = B = 0$ shows), global weak convergence on $\mathcal{M}_0(\mathcal{H}) \times \mathcal{C}_{1/L}(\mathcal{H})$ across all real Hilbert spaces ($\dim\mathcal{H} \ge 2$) holds **if and only if** $\alpha \in (-1, 1/3)$ and $0 < c \le \frac{2(1 - 3\alpha)}{(1 - \alpha)^2}$ with strict inequality $c < 2$ at $\alpha = 0$.
     - *(Declared $c = 0$ iPPA slice):* When $c = 0$ ($B \equiv 0$, so $\beta$ drops out), global weak convergence holds for $\alpha \in (-1, 1/3]$ (including $\alpha = 1/3$, by the same rank-1 Landau–Kolmogorov + Opial argument with the cocoercivity term removed), and fails for $\alpha < -1$ and $\alpha > 1/3$ (with $\alpha = -1$ splitting even/odd proximal-point orbits).
  3. *(Exact Branch-1 and crossing-endpoint boundary weak convergence)* For every $\alpha \in (-1, 1/3)$ and every $\beta$ in the **strict Branch-1 region** $\sqrt{1 - 3\alpha}\,|1 + \beta| < \sqrt{1 + \alpha}\,|1 - \beta|$ at the boundary $c = \frac{2(1 - 3\alpha)}{(1 - \beta)^2}$, the dissipation matrix collapses to the positive rank-1 square $M = (\alpha - \frac{c}{2}\beta)\|d_k - d_{k-1}\|^2$ with $\alpha - \frac{c}{2}\beta > 0$ (explicitly $\frac{\alpha^2(1+\alpha)}{(1-\alpha)^2}$ for LP-iFB and $\alpha$ for positive-inertia MO-iFB), proving global weak convergence via discrete Landau–Kolmogorov telescoping and Opial's lemma. Moreover, at **both crossing endpoints** $\beta \in \{\beta^*(\alpha), \beta^{**}(\alpha)\}$ for every $\alpha \in (-1, 1/3) \setminus \{0\}$ (including the exact $8/3$ peak $\bigl(-\frac{2}{3}, -\frac{1}{2}, \frac{8}{3}\bigr)$!), retaining the cocoercivity slack yields $\|x_{k+1}\|^2 - \|z_k\|^2 \to 0$ and a bilateral-limit telescoping contradiction forcing $d_k \to 0$, hence global weak convergence in $\mathcal{H}$ as well (while the sole crossing with $\beta = 0$ is the classical $(0, 0, 2)$ period-2 counterexample). On strict Branch 2 ($\sqrt{1 + \alpha}\,|1 - \beta| < \sqrt{1 - 3\alpha}\,|1 + \beta|$), $M = (\frac{c}{2}\beta - \alpha)\|d_k + d_{k-1}\|^2$ gives 2-step regularity $\|x_{k+1} - x_{k-1}\| \to 0$.

- **Theorem 3 (Strongly Monotone Moudafi–Oliny on $\mathcal{M}_\mu \times \mathcal{C}_{1/L}$: Exact Two-Branch Stability Frontier, Closed-Form Rank-1 Contraction Factor, and Strict Acceleration of Forward–Backward):**
  Let $\tau = \gamma\mu > 0$ and $c = \gamma L \ge 0$.
  1. *(Exact $C^1$-smooth global stability frontier)* Across all real Hilbert spaces $\mathcal{H}$ (with $\dim\mathcal{H} \ge 2$ for necessity), (MO-iFB) converges linearly on $\mathcal{M}_\mu(\mathcal{H}) \times \mathcal{C}_{1/L}(\mathcal{H})$ **if and only if** $\alpha \in \bigl(-1 - \frac{\tau}{2},\; \alpha_{\max}(\tau)\bigr)$ where $\alpha_{\max}(\tau) := \frac{3 + 4\tau + 2\sqrt{2\tau(3+2\tau)}}{9}$ and
     $$
     0 \le c < c_{\mathrm{MO}}(\alpha, \tau) := \begin{cases}
     2 + \tau + 2\alpha, & -1 - \frac{\tau}{2} < \alpha \le \frac{\tau}{8}, \\[6pt]
     2(1 - 3\alpha) + 4\sqrt{2\,\tau\,\alpha}, & \frac{\tau}{8} \le \alpha < \alpha_{\max}(\tau),
     \end{cases}
     $$
     with unique $C^1$-smooth maximum $\max_\alpha c_{\mathrm{MO}}(\alpha, \tau) = \mathbf{2 + \frac{4}{3}\tau}$ at $\mathbf{\alpha = \frac{2\tau}{9}}$. Both branches are certified globally in $\mathcal{H}$ by explicit closed-form $3 \times 3$ SOS Lyapunov proofs and matched with zero slack by 1D and 2D linear operators.
  2. *(Exact closed-form rank-1 skew contraction factor and globally optimal acceleration)* Whenever $\alpha > 0$, $2(1+\tau) > \frac{(1+\alpha - c/2)^2}{4\alpha}$, and $\bigl|r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c)\,(1 + \alpha - c/2)\bigr| \le 4\alpha$, the exact worst-case 1-step quadratic-Lyapunov contraction factor (and exact worst-case asymptotic root-convergence factor over $\mathcal{M}_\mu(\mathcal{H}) \times \mathcal{C}_{1/L}(\mathcal{H})$ for $\dim\mathcal{H} \ge 2$; strictly contractive when $r < 1$) is
     $$
     r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c) = \frac{4\alpha}{\sqrt{\frac{1}{2}\bigl(32\alpha(1+\tau) - 4(1+\alpha)^2 + 4c(1+\alpha) + c^2\bigr)} - c},
     $$
     attained identically by an explicit 2D linear witness $A = \mu I + \omega_\star J \in \mathcal{M}_\mu(\mathbb{R}^2)$, $B = \frac{L}{2}((1-\cos\phi_\star) I - \sin\phi_\star J) \in \mathcal{C}_{1/L}(\mathbb{R}^2)$. For every $\tau > 0$ and every $c \in [0, 2)$, setting $w := 1 - \frac{c}{2} \in (0, 1]$ and letting $s^* > 1 + \tau$ be the unique root of $\frac{w}{2}(1 + \sqrt{8s^2 + 1}) + cs = 2(1+\tau)$, the positive inertia $\alpha^*_{\mathrm{MO}}(\tau, c) := \frac{w}{\sqrt{8(s^*)^2 + 1}} > 0$ is **globally optimal over all $\alpha \in \mathbb{R}$** and achieves $r^*_{\mathrm{MO}}(\tau, c) = \frac{1}{s^*} < \frac{1}{1+\tau} = r_{\mathrm{FB}}(\tau, c)$, strictly accelerating unaccelerated forward–backward.

- **Theorem 4 (Exact Strong-Monotonicity Dominance Reversal Between MO-iFB and LP-iFB, Plus Exact Real-Branch Frontier for LP-iFB):**
  1. *(Monotone case $\tau = 0$)* Lorenz–Pock strictly dominates Moudafi–Oliny at every $\alpha \in (-1, 1/3) \setminus \{0\}$: $c_{\mathrm{LP}}(\alpha, 0) = \frac{2(1-3\alpha)}{(1-\alpha)^2} > 2(1 - \alpha - 2|\alpha|) = c_{\mathrm{MO}}(\alpha, 0)$.
  2. *(Exact 1D ceiling and real-branch certification for LP-iFB at $\tau > 0$)* For every $\tau > 0$ and $\alpha > -1/2$, 1D $A = \mu I, B = L I$ imposes the exact necessary upper bound $c_{\mathrm{LP}}(\alpha, \tau) \le 1 + \frac{1+\tau}{1+2\alpha} = \frac{2+\tau+2\alpha}{1+2\alpha}$ (with exponential divergence above it). Moreover, on the exact rational region $\alpha \ge 0$ and $\tau \ge \frac{2\alpha^2(5 + 9\alpha)}{1 + 8\alpha + 11\alpha^2}$, an explicit closed-form $3 \times 3$ SOS Lyapunov certifies global nonlinear convergence of (LP-iFB) up to this exact 1D ceiling $0 \le c < \frac{2+\tau+2\alpha}{1+2\alpha}$.
  3. *(Exact dominance reversal at positive inertia for every $\tau > 0$)* For **every** $\tau > 0$, at $\alpha = \frac{2\tau}{9} > 0$, Moudafi–Oliny strictly overtakes and dominates Lorenz–Pock:
     $$
     c_{\mathrm{MO}}\!\left(\frac{2\tau}{9}, \tau\right) = 2 + \frac{4}{3}\tau \;>\; 1 + \frac{9(1+\tau)}{9 + 4\tau} \;\ge\; c_{\mathrm{LP}}\!\left(\frac{2\tau}{9}, \tau\right),
     $$
     with strict gap at least $\frac{\tau(21 + 16\tau)}{3(9 + 4\tau)} > 0$ (and at $\tau = 1, \alpha = 1/2$, $c_{\mathrm{MO}}(1/2, 1) = 3 > 2 = c_{\mathrm{LP}}(1/2, 1)$, a $+50\%$ advantage for MO-iFB).
  4. *(Persistent LP-iFB dominance at negative inertia)* Conversely, at $\alpha = -\frac{1}{3}$, an explicit rational $3 \times 3$ SOS Lyapunov certifies global nonlinear **linear** convergence of (LP-iFB) for every $\tau > 0$ and $0 < c < \frac{9}{4} + \frac{3}{2}\tau$ (while at $\tau = 0$, Theorem 2 certifies global **weak** convergence on $0 < c \le \frac{9}{4}$; linear convergence does not hold on infinite-dimensional $\mathcal{M}_0(\ell^2)$, as $B = 0, A = \operatorname{diag}(1/n)$ shows), strictly exceeding $c_{\mathrm{MO}}(-\frac{1}{3}, \tau) = \frac{4}{3} + \tau$ by at least $\frac{11}{12} + \frac{1}{2}\tau > 0$.

*Honest Scope Note:* On strict Branch 2 ($\sqrt{1+\alpha}\,|1-\beta| < \sqrt{1-3\alpha}\,|1+\beta|$) with $\beta \neq 0$ (for example Cocoercive Reflected Forward–Backward $(\alpha, \beta) = (0, 1)$, where Theorem 1 proves global weak convergence for $c < \frac{1}{2}$), our 1-step single-cocoercivity Lyapunov bound $c_{\mathrm{Lyap}}(\alpha, \beta) = \frac{2(1+\alpha)}{(1+\beta)^2}$ is globally sufficient in Hilbert space, whereas determining the exact nonlinear vs. linear stability boundary on strict Branch 2 with $\beta \neq 0$ (and the full skew branch of LP-iFB at $\tau > 0$ outside $\tau \ge \frac{2\alpha^2(5+9\alpha)}{1+8\alpha+11\alpha^2}$) remains open and is not claimed as tight here.

---

## 2. Preliminaries: Fundamental Inequalities, Complex Linear Blocks, and Schur–Cohn Lemma

Without loss of generality, for any solution $x_\star \in Z = (A + B)^{-1}(0)$, by translating $x \mapsto x - x_\star$ and replacing $A(\cdot)$ with $A(\cdot + x_\star) + B(x_\star)$ and $B(\cdot)$ with $B(\cdot + x_\star) - B(x_\star)$, we may assume $x_\star = 0$, $B(0) = 0$, and $0 \in A(0)$. Write
$$
d_k := x_{k+1} - x_k, \qquad z_k := x_k + \beta d_{k-1}, \qquad b_k := \gamma B(z_k).
$$
From the definition of the resolvent $J_{\gamma A}$, the iteration (DiFB) is equivalent to
$$
x_k - x_{k+1} + \alpha d_{k-1} - b_k \in \gamma A(x_{k+1}). \tag{2}
$$
Since $A \in \mathcal{M}_\mu(\mathcal{H})$ ($\tau = \gamma\mu \ge 0$) and $0 \in \gamma A(0)$, strong monotonicity of $\gamma A$ at $(x_{k+1}, 0)$ gives
$$
2\bigl\langle x_k - x_{k+1} + \alpha d_{k-1} - b_k,\; x_{k+1} \bigr\rangle \ge 2\tau \|x_{k+1}\|^2. \tag{M$_A$}
$$
Since $B \in \mathcal{C}_{1/L}(\mathcal{H})$ ($c = \gamma L > 0$) and $B(0) = 0$, cocoercivity of $B$ at $(z_k, 0)$ gives
$$
2\langle b_k,\; z_k \rangle \ge \frac{2}{c} \|b_k\|^2. \tag{C$_B$}
$$

**Lemma 2.1 (Completion of the Square and Master One-Step Quadratic Identity).**
For any $\lambda_B > 0$ and $c > 0$, multiplying (C$_B$) by $\lambda_B$ and adding to (M$_A$) yields
$$
\begin{aligned}
2\bigl\langle (1+\alpha) x_k - \alpha x_{k-1} - (1+\tau) x_{k+1},\; x_{k+1} \bigr\rangle
&\ge 2\langle b_k,\; x_{k+1} - \lambda_B z_k \rangle + \frac{2\lambda_B}{c} \|b_k\|^2 \\
&= \frac{2\lambda_B}{c}\Bigl\|b_k + \frac{c}{2\lambda_B}(x_{k+1} - \lambda_B z_k)\Bigr\|^2 - \frac{c}{2\lambda_B}\|x_{k+1} - \lambda_B z_k\|^2.
\end{aligned}
\tag{3}
$$
When $c = 0$ ($B \equiv 0$), $b_k = 0$ and (3) holds with the $b_k$- and $c$-terms identically zero.

*Proof.* Direct expansion of the square: $\frac{2\lambda_B}{c}\bigl\|b_k + \frac{c}{2\lambda_B} w\bigr\|^2 - \frac{c}{2\lambda_B}\|w\|^2 = \frac{2\lambda_B}{c}\|b_k\|^2 + 2\langle b_k, w \rangle$ for $w := x_{k+1} - \lambda_B z_k$. $\square$

**Lemma 2.2 (2D Linear Operator Classes and Exact Schur–Cohn / Jury Criterion).**
Identify $\mathbb{R}^2 \cong \mathbb{C}$ via $(u_1, u_2) \leftrightarrow u_1 + i u_2$, under which the $90^\circ$ rotation matrix $J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$ corresponds to multiplication by $i$.
1. For every $\mu \ge 0$ and $\omega \in \mathbb{R}$, the linear operator $A = \mu I + \omega J$ satisfies $\langle A x, x \rangle = \mu \|x\|^2$, hence $A \in \mathcal{M}_\mu(\mathbb{R}^2)$, and its resolvent acts as multiplication by $(1 + \tau + i \gamma\omega)^{-1}$.
2. For every $L > 0$ and every $s \in \mathbb{R}$ (equivalently $\phi \in \mathbb{R}$ with $s = \tan(\phi/2)$), the linear operator
   $$
   B_s := \frac{L}{1 + s^2}\bigl(s^2 I + s J\bigr)
   \qquad \text{(complex multiplier } L\,\frac{i s}{1 + i s} = \frac{L}{2}\bigl(1 - e^{-i\phi}\bigr)\text{)}
   $$
   satisfies $\langle B_s x, x \rangle = \frac{L s^2}{1 + s^2}\|x\|^2 = \frac{1}{L}\|B_s x\|^2$ for all $x \in \mathbb{R}^2$, hence $B_s \in \mathcal{C}_{1/L}(\mathbb{R}^2)$. Likewise $B = 0 \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ and $B = L I \in \mathcal{C}_{1/L}(\mathbb{R}^2)$.
3. Let $P(z) = a_2 z^2 + a_1 z + a_0$ with $a_2, a_1, a_0 \in \mathbb{C}$, $a_2 \neq 0$, and define
   $$
   D := |a_2|^2 - |a_0|^2, \qquad Z := a_1 \overline{a_2} - \overline{a_1} a_0, \qquad J(P) := D^2 - |Z|^2.
   $$
   All roots of $P$ lie strictly inside the open unit disk $\{|z| < 1\}$ **if and only if** $D > 0$ and $J(P) > 0$. Conversely, if $D < 0$ or $J(P) < 0$, then $P$ has at least one root $z_1$ with $|z_1| > 1$. Moreover, if $|z_1| > 1 \ge |z_2|$ and $P(1) \neq 0$, then the recurrence $a_2 x_{k+1} + a_1 x_k + a_0 x_{k-1} = 0$ initialized at $x_0 = x_{-1} \neq 0$ satisfies $x_k = c_1 z_1^k + c_2 z_2^k$ with $c_1 \neq 0$, hence $\|x_k\| \to \infty$ geometrically.

*Proof.* Parts 1–2 are direct computations: $|L \frac{is}{1+is}|^2 = L^2 \frac{s^2}{1+s^2} = L \operatorname{Re}(L \frac{is}{1+is})$. For Part 3, define the reciprocal polynomial $P^*(z) := \overline{a_0} z^2 + \overline{a_1} z + \overline{a_2}$ and the Schur–Cohn transform $\tilde{P}(z) := \overline{a_2} P(z) - a_0 P^*(z) = z(D z + Z)$. By Rouché's theorem:
- If $D > 0$ and $|Z| < D$ (i.e., $J(P) = D^2 - |Z|^2 > 0$), then on $|z| = 1$, $|a_0 P^*(z)| = |a_0|\,|P(z)| < |a_2|\,|P(z)| = |\overline{a_2} P(z)|$ (noting $P$ cannot vanish on $|z| = 1$, for if $P(z_0) = 0$ with $|z_0| = 1$ then $P^*(z_0) = z_0^2 \overline{P(z_0)} = 0$, hence $\tilde{P}(z_0) = 0$, giving $|Z| = |D z_0| = D$, contradiction), so $P$ has the same number of roots in $\{|z| < 1\}$ as $\tilde{P}(z) = z(Dz + Z)$, namely $2$.
- Conversely, if $D < 0$, then $|z_1 z_2| = |a_0/a_2| > 1$, so $\max(|z_1|, |z_2|) > 1$. If $D \ge 0$ and $J(P) < 0$, then $|Z| > D \ge 0$; if both roots satisfied $|z_1|, |z_2| \le 1$, then setting $w_k = z_k$ gives $|z_1 z_2| = |a_0/a_2| \le 1$ and $Z / D = -(z_1 + z_2 - \overline{(z_1 + z_2)} z_1 z_2)/(1 - |z_1 z_2|^2)$ when $|z_1 z_2| < 1$, which satisfies
  $$
  D^2 - |Z|^2 = |a_2|^4 \bigl(1 - |z_1|^2\bigr)\bigl(1 - |z_2|^2\bigr)\bigl|1 - z_1 \overline{z_2}\bigr|^2 \ge 0,
  $$
  a direct polynomial identity (verifiable by expanding $(1 - |z_1|^2|z_2|^2)^2 - |-(z_1+z_2) + \overline{(z_1+z_2)} z_1 z_2|^2$)! Hence $J(P) < 0$ strictly forces $\max(|z_1|, |z_2|) > 1$ (and if both had modulus $> 1$, then $D < 0$ already; if $D \ge 0$ and $J(P) < 0$, then $|z_1| > 1 > |z_2|$ strictly!).
- Finally, when $|z_1| > 1 \ge |z_2|$, $z_1 \neq z_2$. If $z_2 = 0$, then $x_1 = z_1 x_0$ and $x_k = z_1^k x_0$ diverges geometrically. If $z_2 \neq 0$, solving $c_1 + c_2 = x_0$ and $c_1 z_1^{-1} + c_2 z_2^{-1} = x_0$ yields $c_1 = \frac{z_1(z_2 - 1)}{z_2 - z_1} x_0$. Since $P(1) \neq 0$, we have $z_2 \neq 1$, so $c_1 \neq 0$ and $\|x_k\| \ge |c_1|\,|z_1|^k - |c_2|\,|z_2|^k \to \infty$ geometrically. $\square$

---

## 3. Proof of Theorem 1 (Unified Double-Inertial Frontier, Fourth-Power Coercivity, and Super-$2/L$ Peaks)

Assume $\tau = 0$ ($A \in \mathcal{M}_0(\mathcal{H})$), $B \in \mathcal{C}_{1/L}(\mathcal{H})$ ($c = \gamma L > 0$), $\alpha \in (-1, 1/3)$, and $\beta \in \mathbb{R}$. Set $\lambda_B = 1$ in Lemma 2.1. Note that
$$
\begin{aligned}
2\langle x_k - x_{k+1},\; x_{k+1} \rangle &= \|x_k\|^2 - \|x_{k+1}\|^2 - \|d_k\|^2, \\
2\alpha \langle d_{k-1},\; x_{k+1} \rangle &= 2\alpha \langle d_{k-1},\; x_k \rangle + 2\alpha \langle d_{k-1},\; d_k \rangle \\
&= \alpha\bigl(\|x_k\|^2 - \|x_{k-1}\|^2 + \|d_{k-1}\|^2\bigr) + 2\alpha \langle d_{k-1},\; d_k \rangle,
\end{aligned}
$$
and $x_{k+1} - z_k = d_k - \beta d_{k-1}$. Substituting these identities into (3) (at $\tau = 0, \lambda_B = 1$) and adding $\delta (\|d_k\|^2 - \|d_{k-1}\|^2)$ to both sides gives the **exact one-step Lyapunov descent inequality** for
$$
V_k := \|x_k\|^2 - \alpha \|x_{k-1}\|^2 + \delta \|d_{k-1}\|^2 = \begin{pmatrix} x_k \\ x_{k-1} \end{pmatrix}^\top \underbrace{\begin{pmatrix} 1 + \delta & -\delta \\ -\delta & \delta - \alpha \end{pmatrix}}_{G(\alpha, \delta)} \begin{pmatrix} x_k \\ x_{k-1} \end{pmatrix}:
$$
$$
V_{k+1} - V_k \;\le\; -\frac{2}{c}\Bigl\|b_k + \frac{c}{2}(d_k - \beta d_{k-1})\Bigr\|^2 - \begin{pmatrix} d_k \\ d_{k-1} \end{pmatrix}^\top \underbrace{\begin{pmatrix} 1 - \frac{c}{2} - \delta & -\alpha + \frac{c}{2}\beta \\ -\alpha + \frac{c}{2}\beta & \delta - \alpha - \frac{c}{2}\beta^2 \end{pmatrix}}_{M(\alpha, \beta, c, \delta)} \begin{pmatrix} d_k \\ d_{k-1} \end{pmatrix}. \tag{4}
$$

### Step 1.1: Exact Optimization of $\delta$ and Derivation of $c_{\mathrm{Lyap}}(\alpha, \beta)$

The trace of $M(\alpha, \beta, c, \delta)$ is independent of $\delta$:
$$
T(\alpha, \beta, c) := \operatorname{tr}(M) = 1 - \alpha - \frac{c}{2}(1 + \beta^2).
$$
Equating the two diagonal entries $1 - \frac{c}{2} - \delta = \delta - \alpha - \frac{c}{2}\beta^2$ gives the unique determinant-maximizing choice
$$
\delta = \delta(\alpha, \beta, c) := \frac{1 + \alpha - \frac{c}{2}(1 - \beta^2)}{2}, \tag{5}
$$
for which both diagonal entries of $M$ equal $\frac{1}{2} T(\alpha, \beta, c)$ and the off-diagonal entry is $m_{12} := -\alpha + \frac{c}{2}\beta$. Hence
$$
M(\alpha, \beta, c, \delta) = \begin{pmatrix} \frac{1}{2} T & m_{12} \\ m_{12} & \frac{1}{2} T \end{pmatrix}, \qquad
\det(M) = \frac{1}{4}\bigl(T - 2|m_{12}|\bigr)\bigl(T + 2|m_{12}|\bigr). \tag{6}
$$
Thus $M \succeq 0$ (resp. $M \succ 0$) holds if and only if $T \ge 2|m_{12}|$ (resp. $T > 2|m_{12}|$). Computing both signs of $2|m_{12}|$:
- $T - 2(\alpha - \frac{c}{2}\beta) = 1 - 3\alpha - \frac{c}{2}(1 - \beta)^2$,
- $T - 2(\frac{c}{2}\beta - \alpha) = 1 + \alpha - \frac{c}{2}(1 + \beta)^2$.

Therefore, for $\alpha \in (-1, 1/3)$ (so $1 - 3\alpha > 0$ and $1 + \alpha > 0$), $M \succeq 0$ holds if and only if $c \le c_{\mathrm{Lyap}}(\alpha, \beta)$, and $M \succ 0$ holds if and only if $c < c_{\mathrm{Lyap}}(\alpha, \beta)$, where
$$
c_{\mathrm{Lyap}}(\alpha, \beta) := \min\!\left(\frac{2(1 - 3\alpha)}{(1 - \beta)^2},\; \frac{2(1 + \alpha)}{(1 + \beta)^2}\right) \qquad \Bigl(\frac{\text{pos}}{0} := +\infty\Bigr). \tag{7}
$$
Moreover, setting $u := \sqrt{1+\alpha} > 0$ and $v := \sqrt{1-3\alpha} > 0$, the two branches coincide if and only if $v|1 + \beta| = u|1 - \beta|$.
- For $\alpha = 0$ ($u = v = 1$), the unique crossing is $\beta = 0$ (with strict Branch 1 on $\beta < 0$ and strict Branch 2 on $\beta > 0$).
- For $\alpha \in (-1, 1/3) \setminus \{0\}$ ($u \neq v$), there are **two** exact crossing curves:
  1. the **inner optimal ridge** $\beta^*(\alpha) := \frac{u - v}{u + v} \in (-1, 1) \setminus \{0\}$, with common value
     $$
     c_{\max}(\alpha) = \frac{2 v^2}{(1 - \beta^*)^2} = \frac{2 v^2}{\bigl(\frac{2v}{u+v}\bigr)^2} = \frac{(u + v)^2}{2} = \frac{1}{2}\Bigl(\sqrt{1+\alpha} + \sqrt{1-3\alpha}\Bigr)^2, \tag{8}
     $$
  2. and the **outer crossing** $\beta^{**}(\alpha) := \frac{1}{\beta^*(\alpha)} = \frac{u + v}{u - v} \in (-\infty, -1) \cup (1, \infty)$, with common value $c_{\min}(\alpha) = \frac{(u - v)^2}{2}$ (e.g., at $\alpha = -\frac{2}{3}$, $\beta^* = -\frac{1}{2}$ gives $c = \frac{8}{3}$ and $\beta^{**} = -2$ gives $c = \frac{2}{3}$).

Across all $\beta \in \mathbb{R}$, **strict Branch 1** ($B_1 < B_2 \iff \alpha - \frac{c}{2}\beta > 0$ at $c = c_{\mathrm{Lyap}}$) is the exact set
$$
\sqrt{1 - 3\alpha}\,|1 + \beta| \;<\; \sqrt{1 + \alpha}\,|1 - \beta|
\;\Longleftrightarrow\;
\begin{cases}
\beta \in (\beta^{**}(\alpha),\; \beta^*(\alpha)), & \alpha \in (-1, 0), \\
\beta \in (-\infty, 0), & \alpha = 0, \\
\beta \in (-\infty, \beta^*(\alpha)) \cup (\beta^{**}(\alpha), +\infty), & \alpha \in (0, 1/3),
\end{cases}
$$
while **strict Branch 2** ($B_2 < B_1 \iff \frac{c}{2}\beta - \alpha > 0$ at $c = c_{\mathrm{Lyap}}$) is its open complement outside $\{\beta^*(\alpha), \beta^{**}(\alpha)\}$ (for instance, at $(-2/3, -3)$ below $\beta^{**} = -2$, $B_2 = 1/6 < 3/8 = B_1$ so Branch 2 is active, whereas at $(1/4, 3)$ above $\beta^{**} = \frac{3+\sqrt{5}}{2}$, $B_1 = 1/8 < 5/32 = B_2$ so Branch 1 is active).

### Step 1.2: Exact Coercivity of $V_k$ and the Fourth-Power Ridge Identity

The Gram matrix $G(\alpha, \delta) = \begin{pmatrix} 1+\delta & -\delta \\ -\delta & \delta - \alpha \end{pmatrix}$ has
$$
\operatorname{tr}(G) = 1 - \alpha + 2\delta, \qquad \det(G) = (1 + \delta)(\delta - \alpha) - \delta^2 = (1 - \alpha)\delta - \alpha.
$$
Fix $\alpha \in (-1, 1/3)$ and $\beta \in \mathbb{R}$. Since $1 - \alpha > \frac{2}{3} > 0$, both $\operatorname{tr}(G)$ and $\det(G)$ are strictly increasing affine functions of $\delta$:
- **At $c = 0$:** $\delta = \frac{1+\alpha}{2}$, so $\operatorname{tr}(G) = 2 > 0$ and $\det(G) = \frac{1 - 2\alpha - \alpha^2}{2} > 0$ (since $1 - 2\alpha - \alpha^2$ is concave, equals $2 > 0$ at $\alpha = -1$, and equals $\frac{2}{9} > 0$ at $\alpha = 1/3$).
- **Case $|\beta| \ge 1$ (all $c \ge 0$):** Here $1 - \beta^2 \le 0$, so $\delta(\alpha, \beta, c) = \frac{1 + \alpha - \frac{c}{2}(1 - \beta^2)}{2} \ge \frac{1 + \alpha}{2} = \delta(\alpha, \beta, 0)$, immediately yielding $\operatorname{tr}(G) \ge 2 > 0$ and $\det(G) \ge \frac{1 - 2\alpha - \alpha^2}{2} > 0$ for every $c \ge 0$ (including at the outer crossing $\beta = \beta^{**}(\alpha)$).
- **Case $|\beta| < 1$:** Since $\delta(\alpha, \beta, c)$ is affine in $c$, the minima of $\operatorname{tr}(G)$ and $\det(G)$ over $c \in [0, c_{\mathrm{Lyap}}(\alpha, \beta)]$ are attained at $c = 0$ or $c = c_{\mathrm{Lyap}}(\alpha, \beta)$. Moreover, on $(-1, 1)$ the unique crossing is $\beta^*(\alpha) \in (-1, 1)$:
  - *On $(-1, \beta^*(\alpha)]$ (Branch 1 active):* Plugging $c = \frac{2(1-3\alpha)}{(1-\beta)^2}$ into (5) yields $\frac{c}{2}(1-\beta^2) = \frac{(1-3\alpha)(1+\beta)}{1-\beta}$, hence
    $$
    \delta = \frac{(1+\alpha)(1-\beta) - (1-3\alpha)(1+\beta)}{2(1-\beta)} = \frac{2\alpha - (1-\alpha)\beta}{1-\beta}.
    $$
    Therefore
    $$
    \operatorname{tr}(G) = \frac{1 + 3\alpha - 3(1-\alpha)\beta}{1-\beta}, \qquad
    \det(G) = \frac{\alpha(1 - 2\alpha) - (1 - 3\alpha + \alpha^2)\beta}{1-\beta}.
    $$
    For $\alpha \in (-1, 1/3)$ and $\beta < 1$, observe that $1 - 3\alpha + \alpha^2 = (1 - \alpha)^2 - \alpha > \frac{4}{9} - \frac{1}{3} = \frac{1}{9} > 0$, and compute the derivatives in $\beta$:
    $$
    \frac{\partial}{\partial \beta}\operatorname{tr}(G) = \frac{2(3\alpha - 1)}{(1-\beta)^2} < 0, \qquad
    \frac{\partial}{\partial \beta}\det(G) = \frac{-(1-\alpha)(1 - 3\alpha)}{(1-\beta)^2} < 0.
    $$
    Hence both $\operatorname{tr}(G)$ and $\det(G)$ are **strictly decreasing** in $\beta$ on $(-1, \beta^*(\alpha)]$, attaining their unique minima on $(-1, \beta^*(\alpha)]$ at the ridge $\beta = \beta^*(\alpha)$!
  - *On $[\beta^*(\alpha), 1)$ (Branch 2 active):* Plugging $c = \frac{2(1+\alpha)}{(1+\beta)^2}$ into (5) yields $\frac{c}{2}(1-\beta^2) = \frac{(1+\alpha)(1-\beta)}{1+\beta}$, hence
    $$
    \delta = \frac{(1+\alpha)\beta}{1+\beta}.
    $$
    Therefore
    $$
    \operatorname{tr}(G) = \frac{1 - \alpha + (3+\alpha)\beta}{1+\beta}, \qquad
    \det(G) = \frac{(1 - \alpha - \alpha^2)\beta - \alpha}{1+\beta}.
    $$
    Computing the derivatives in $\beta$:
    $$
    \frac{\partial}{\partial \beta}\operatorname{tr}(G) = \frac{2(1+\alpha)}{(1+\beta)^2} > 0, \qquad
    \frac{\partial}{\partial \beta}\det(G) = \frac{(1-\alpha)(1+\alpha)}{(1+\beta)^2} > 0.
    $$
    Hence both $\operatorname{tr}(G)$ and $\det(G)$ are **strictly increasing** in $\beta$ on $[\beta^*(\alpha), 1)$, again attaining their unique minima at the ridge $\beta = \beta^*(\alpha)$!
  - *Exact evaluation on the ridge $\beta = \beta^*(\alpha)$:* Writing $u = \sqrt{1+\alpha} > 0$ and $v = \sqrt{1-3\alpha} > 0$, we have $\alpha = \frac{u^2 - v^2}{4}$, $1 = \frac{3u^2 + v^2}{4}$, $1 - \alpha = \frac{u^2 + v^2}{2}$, $1 + \beta^* = \frac{2u}{u+v}$, and $\delta^* = \frac{u^2 \beta^*}{1 + \beta^*} = \frac{u(u - v)}{2}$. Thus:
    $$
    \operatorname{tr}(G^*) = \frac{u^2 + v^2}{2} + u(u - v) = u^2 + \frac{(u - v)^2}{2} > 0,
    $$
    $$
    \det(G^*) = \frac{u^2 + v^2}{2} \cdot \frac{u(u - v)}{2} - \frac{u^2 - v^2}{4}\cdot \frac{3u^2 + v^2}{4}
    = \frac{4u^4 - 4u^3 v + 4u^2 v^2 - 4u v^3 - 3u^4 + 2u^2 v^2 + v^4}{16}
    = \frac{(u - v)^4}{16}.
    $$
    Since $u = v \iff 1 + \alpha = 1 - 3\alpha \iff \alpha = 0$ (where $\beta^*(0) = 0, c_{\max}(0) = 2$), we obtain $\det(G) > 0$ and $\operatorname{tr}(G) > 0$ (hence $G \succ 0$) for **every** $(\alpha, \beta, c)$ with $\alpha \in (-1, 1/3), \beta \in \mathbb{R}, c \in (0, c_{\mathrm{Lyap}}(\alpha, \beta)]$ except the single point $(\alpha, \beta, c) = (0, 0, 2)$ (where $\delta = 0$ and $V_k = \|x_k\|^2$ is still coercive in $x_k$).

### Step 1.3: Interior Weak Convergence, $O(1/N)$ Rate, and Exact Super-$2/L$ Maxima

When $0 < c < c_{\mathrm{Lyap}}(\alpha, \beta)$, we have $G \succ 0$ and $M \succ 0$ with $\lambda_{\min}(M) = \frac{1}{2} T - |m_{12}| \ge \frac{\det(M)}{\operatorname{tr}(M)} > 0$. Summing (4) over $k = 0, \dots, N-1$ gives
$$
\lambda_{\min}(M) \sum_{k=0}^{N-1} \bigl(\|d_k\|^2 + \|d_{k-1}\|^2\bigr) + \frac{2}{c}\sum_{k=0}^{N-1} \Bigl\|b_k + \frac{c}{2}(d_k - \beta d_{k-1})\Bigr\|^2 \le V_0(x_\star) - V_N(x_\star) \le V_0(x_\star),
$$
yielding $\min_{0 \le k \le N-1} \|d_k\|^2 \le \frac{V_0(x_\star)}{\lambda_{\min}(M) N} \le \frac{\operatorname{tr}(M)}{\det(M)}\frac{V_0(x_\star)}{N}$, boundedness of $(x_k)$, $d_k \to 0$, $z_k - x_k = \beta d_{k-1} \to 0$, and $b_k \to 0$ strongly. By $L$-Lipschitzness of $B$, $B(x_{k+1}) \to B(x_\star)$ strongly, so the resolvent inclusion (2) implies $u_{k+1} + B(x_{k+1}) \to 0$ strongly for $u_{k+1} \in A(x_{k+1})$. By maximal monotonicity (weak-strong closedness) of $A + B$, every weak sequential cluster point of $(x_k)$ belongs to $Z$. Since $V_k(x_\star)$ converges for every $x_\star \in Z$ and $\delta \|d_{k-1}\|^2 \to 0$, $s_k := \|x_k - x_\star\|^2$ satisfies $s_k - \alpha s_{k-1} \to \ell(x_\star)$. Writing $\tilde{s}_k := s_k - \frac{\ell(x_\star)}{1-\alpha}$ and $e_k := \tilde{s}_k - \alpha \tilde{s}_{k-1} \to 0$, iterating $\tilde{s}_k = \alpha^m \tilde{s}_{k-m} + \sum_{j=0}^{m-1} \alpha^j e_{k-j}$ with $|\alpha| < 1$ gives $\limsup_{k\to\infty} |\tilde{s}_k| \le |\alpha|^m \sup_n |\tilde{s}_n|$ for every $m \ge 1$, hence $\lim_{k\to\infty} \|x_k - x_\star\|$ exists for every $x_\star \in Z$. By Opial's lemma, $(x_k)$ converges weakly in $\mathcal{H}$ to a solution $\bar{x} \in Z$.

**Super-$2/L$ Peaks:**
- *Lorenz–Pock slice ($\beta = \alpha$):* For all $\alpha \in (-1, 1/3)$, $(1 - 3\alpha)(1 + \alpha) = 1 - 2\alpha - 3\alpha^2 \le 1 - 2\alpha + \alpha^2 = (1 - \alpha)^2$ (with equality iff $\alpha = 0$), so $c_{\mathrm{Lyap}}(\alpha, \alpha) = \frac{2(1 - 3\alpha)}{(1 - \alpha)^2}$. Its derivative $\frac{d}{d\alpha}\frac{2(1-3\alpha)}{(1-\alpha)^2} = \frac{-2(1 + 3\alpha)}{(1 - \alpha)^3}$ vanishes uniquely at $\alpha = -\frac{1}{3}$, where $c_{\mathrm{Lyap}}(-\frac{1}{3}, -\frac{1}{3}) = \frac{2(2)}{(4/3)^2} = \frac{9}{4} = 2.25 > 2$. Moreover, $\frac{2(1-3\alpha)}{(1-\alpha)^2} - 2 = \frac{-2\alpha(1 + \alpha)}{(1 - \alpha)^2} > 0$ for every $\alpha \in (-1, 0)$.
- *Global Double-Inertial maximum:* Maximizing $c_{\max}(\alpha) = \frac{1}{2}(\sqrt{1+\alpha} + \sqrt{1-3\alpha})^2$ on $(-1, 1/3)$ is equivalent to maximizing $f(\alpha) := \sqrt{1+\alpha} + \sqrt{1-3\alpha}$, which is strictly concave with $f'(\alpha) = \frac{1}{2\sqrt{1+\alpha}} - \frac{3}{2\sqrt{1-3\alpha}} = 0 \iff 1 - 3\alpha = 9(1+\alpha) \iff \alpha^* = -\frac{2}{3}$. At $\alpha^* = -\frac{2}{3}$, $u = \frac{1}{\sqrt{3}}$, $v = \sqrt{3}$, $\beta^* = \frac{1/\sqrt{3} - \sqrt{3}}{1/\sqrt{3} + \sqrt{3}} = -\frac{1}{2}$, and $c_{\max}(-\frac{2}{3}) = \frac{1}{2}(\frac{4}{\sqrt{3}})^2 = \frac{8}{3}$.

**Corollary 1.4 (Preconditioned Enlargement of Lorenz–Pock `arXiv:1403.3522v2`, Theorems 5 & 9).**
Let $\mathcal{X} = \mathcal{H}_1 \times \mathcal{H}_2$ be equipped with the uniformly symmetric positive-definite metric $M = \begin{pmatrix} \tau^{-1} I & -K^* \\ -K & \sigma^{-1} I \end{pmatrix}$ ($\tau\sigma\|K\|^2 < 1$), and let $\mathbf{A}, \mathbf{B}$ be the standard primal–dual operators with nonempty saddle-point solution set $Z = (\mathbf{A} + \mathbf{B})^{-1}(0) \neq \emptyset$ and $\mathbf{B}$ cocoercive with respect to $\mathbf{L}^{-1} = \operatorname{diag}(L_Q^{-1} I, L_P^{-1} I)$ as in Lorenz and Pock (`arXiv:1403.3522v2`, Section 4, Theorems 5 & 9, iteration (21) and conditions (22)–(24)). In the $M$-inner product $\langle u, v \rangle_M = \langle M u, v \rangle$, $M^{-1}\mathbf{A}$ is maximally monotone and $M^{-1}\mathbf{B}$ is $L_{\mathrm{eff}}^{-1}$-cocoercive with $L_{\mathrm{eff}} := \|M^{-1/2}\mathbf{L} M^{-1/2}\|$ (which satisfies $L_{\mathrm{eff}} < c_{\mathrm{Lyap}}(\alpha, \beta) \iff c_{\mathrm{Lyap}}(\alpha, \beta)\, M - \mathbf{L} \succ 0$). Applying Theorem 1 immediately yields global weak convergence of preconditioned double-inertial primal–dual splitting whenever $\frac{1}{2} c_{\mathrm{Lyap}}(\alpha, \beta)\, M - \frac{1}{2}\mathbf{L} \succ 0$: for Lorenz–Pock ($\beta = \alpha = -\frac{1}{3}$), $\frac{9}{4} M - \mathbf{L} \succ 0$ (enlarging the $\alpha = 0$ factor $2$ by $\frac{9}{8}$); for double inertia $(\alpha, \beta) = (-\frac{2}{3}, -\frac{1}{2})$, $\frac{8}{3} M - \mathbf{L} \succ 0$ (enlarging by $\frac{4}{3}$, which for $L_P = 0$ reads $\tau L_Q < \frac{8}{3}(1 - \tau\sigma\|K\|^2)$). $\square$

---

## 4. Proof of Theorem 2 (Exact Analytical Sharpness, Full-Plane Classification, and Boundary Dichotomy)

### Step 2.1: Exact 2D Skew-Linear Jury Polynomial for Branch 1

Take $A = w J \in \mathcal{M}_0(\mathbb{R}^2)$ (with $\gamma = 1$, $w \in \mathbb{R}$) and $B = B_s \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ from Lemma 2.2 with $q := \gamma B_s = c\,\frac{i s}{1 + i s}$ ($s \in \mathbb{R}$, $c = L > 0$). Under $\mathbb{R}^2 \cong \mathbb{C}$, the iteration (DiFB) becomes
$$
(1 + i w) x_{k+1} = \bigl(1 + \alpha - q(1 + \beta)\bigr) x_k - (\alpha - q\beta) x_{k-1}.
$$
Multiplying by $1 + i s \neq 0$ produces the characteristic polynomial $P(z) = a_2 z^2 + a_1 z + a_0$ with
$$
a_2 = (1 + i w)(1 + i s), \qquad
a_1 = -(1 + \alpha) + i s\bigl(c(1 + \beta) - (1 + \alpha)\bigr), \qquad
a_0 = \alpha + i s (\alpha - c\beta).
$$
Compute $D = |a_2|^2 - |a_0|^2$ and $Z = a_1 \overline{a_2} - \overline{a_1} a_0$ explicitly:
$$
\begin{aligned}
D &= (1 + w^2)(1 + s^2) - \alpha^2 - s^2(\alpha - c\beta)^2 = (1 - \alpha^2) + w^2 + s^2\bigl(1 - (\alpha - c\beta)^2\bigr) + w^2 s^2, \\
\operatorname{Re}(a_1 \overline{a_2}) &= -(1+\alpha)(1 - w s) + s\bigl(c(1+\beta) - (1+\alpha)\bigr)(w + s) = -(1+\alpha) + c(1+\beta) w s + \bigl(c(1+\beta) - (1+\alpha)\bigr) s^2, \\
\operatorname{Re}(\overline{a_1} a_0) &= -\alpha(1+\alpha) + \bigl(c(1+\beta) - (1+\alpha)\bigr)(\alpha - c\beta) s^2, \\
\operatorname{Re}(Z) &= -(1 - \alpha^2) + c(1+\beta) w s + \bigl(c(1+\beta) - (1+\alpha)\bigr)(1 - \alpha + c\beta) s^2.
\end{aligned}
$$
For the imaginary part of $Z$:
$$
\begin{aligned}
\operatorname{Im}(a_1 \overline{a_2}) &= (1+\alpha) w + c(1+\beta) s - \bigl(c(1+\beta) - (1+\alpha)\bigr) w s^2, \\
\operatorname{Im}(\overline{a_1} a_0) &= -(1+\alpha)(\alpha - c\beta) s - \alpha\bigl(c(1+\beta) - (1+\alpha)\bigr) s = c(\beta - \alpha) s, \\
\operatorname{Im}(Z) &= (1+\alpha)(w + c s) - \bigl(c(1+\beta) - (1+\alpha)\bigr) w s^2.
\end{aligned}
$$
Now set $w = t u$, $s = t v$ with $(u, v) \in \mathbb{R}^2$ and $t > 0$. Expanding $J(P) = D^2 - \operatorname{Re}(Z)^2 - \operatorname{Im}(Z)^2$ in powers of $t$:
- The $t^0$ term is $(1 - \alpha^2)^2 - (1 - \alpha^2)^2 = 0$.
- The $t^2$ coefficient is $2(1 - \alpha^2)\bigl[u^2 + v^2(1 - (\alpha - c\beta)^2) + c(1+\beta) u v + v^2(c(1+\beta) - (1+\alpha))(1 - \alpha + c\beta)\bigr] - (1+\alpha)^2(u + c v)^2$.
Notice the exact algebraic simplification in the $v^2$ bracket:
$$
1 - (\alpha - c\beta)^2 + \bigl(c(1+\beta) - (1+\alpha)\bigr)(1 - \alpha + c\beta)
= (1 - \alpha^2) + 2\alpha c\beta - c^2\beta^2 + c(1+\beta)(1-\alpha) + c^2\beta(1+\beta) - (1 - \alpha^2) - (1+\alpha) c\beta
= c(1 - \alpha) + c^2 \beta.
$$
Factoring out $(1 + \alpha)$, the $t^2$ coefficient of $J(P)$ equals $(1 + \alpha)\, C_2(u, v)$, where
$$
C_2(u, v) := A_{uu} u^2 + A_{uv} u v + A_{vv} v^2,
$$
with
$$
A_{uu} = 1 - 3\alpha, \qquad
A_{uv} = 2 c\bigl((1 - \alpha)\beta - 2\alpha\bigr), \qquad
A_{vv} = 2(1 - \alpha)^2 c - \bigl(1 + \alpha - 2(1 - \alpha)\beta\bigr) c^2.
$$
Computing the quadratic discriminant $4 A_{uu} A_{vv} - A_{uv}^2$ directly:
$$
\begin{aligned}
4 A_{uu} A_{vv} - A_{uv}^2
&= 4 c \Bigl[ 2(1 - 3\alpha)(1 - \alpha)^2 - c\Bigl((1 - 3\alpha)(1 + \alpha) + 4\alpha^2 - 2(1-\alpha)\bigl((1-3\alpha) + 2\alpha\bigr)\beta + (1 - \alpha)^2 \beta^2\Bigr) \Bigr] \\
&= 4 c (1 - \alpha)^2 \Bigl[ 2(1 - 3\alpha) - c(1 - \beta)^2 \Bigr].
\end{aligned}
\tag{9}
$$
Therefore, substituting $u = -c\bigl((1-\alpha)\beta - 2\alpha\bigr) = -\frac{1}{2} A_{uv}$ and $v = 1 - 3\alpha = A_{uu}$ into $C_2(u, v) = A_{uu}(A_{uu} A_{vv} - \frac{1}{4} A_{uv}^2)$ yields the **exact Jury expansion**:
$$
J(\alpha, \beta, c;\, t u, t v) = (1 + \alpha)(1 - \alpha)^2 (1 - 3\alpha)\, c \Bigl[ 2(1 - 3\alpha) - c(1 - \beta)^2 \Bigr]\, t^2 + O(t^4). \tag{10}
$$
Whenever $\alpha \in (-1, 1/3)$, $\beta \neq 1$, and $c > \frac{2(1 - 3\alpha)}{(1 - \beta)^2}$, the $t^2$ coefficient is **strictly negative**, so for all sufficiently small explicit rational $t > 0$ we have $J(P) < 0$ (and $D = (1 - \alpha^2) + O(t^2) > 0$). Moreover, $P(1) = i w(1 + i s) + c i s = i t(u + c v) - t^2 u v$ satisfies $\operatorname{Re}(A + B) = \frac{c t^2 v^2}{1 + t^2 v^2} > 0$, so $\ker(A + B) = \{0\}$ and $P(1) \neq 0$. By Lemma 2.2(3), (DiFB) diverges geometrically from $x_0 = x_{-1} \neq 0$.

### Step 2.2: Remaining Regions Outside the Stability Frontiers

1. **Strip exterior $\alpha > 1/3$ (all $\beta \in \mathbb{R}$, all $c \ge 0$):** Take $B = 0 \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ ($v = 0$) and $A = t J$ ($u = 1$). Then $C_2(1, 0) = 1 - 3\alpha < 0$, so $J(P) = (1+\alpha)(1-3\alpha) t^2 + O(t^4) < 0$ (and $P(1) = i t \neq 0$) for small $t > 0$: geometric divergence from $x_0 = x_{-1} \neq 0$.
2. **Line $\alpha = 1/3$, $\beta \neq 1$ (all $c > 0$):** Here $A_{uu} = 0$ and $A_{uv} = \frac{4}{3} c(\beta - 1) \neq 0$. Choosing $v = 1$ and $u = -M \operatorname{sgn}(\beta - 1)$ with $M > \frac{|A_{vv}|}{|A_{uv}|}$ yields $C_2(u, 1) < 0$, so $J(P) < 0$ and $\operatorname{Re}(A + B) > 0$ ($P(1) \neq 0$) for small $t > 0$: geometric divergence for every $c > 0$.
3. **Half-plane $\alpha < -1$ (all $\beta \in \mathbb{R}$, all $c \ge 0$):** Take 1D $A = \varepsilon I \in \mathcal{M}_0(\mathbb{R})$ with $0 < \varepsilon < -2(1+\alpha)$ and $B = 0 \in \mathcal{C}_{1/L}(\mathbb{R})$. The characteristic polynomial $P(z) = (1+\varepsilon) z^2 - (1+\alpha) z + \alpha$ satisfies $P(1) = \varepsilon > 0$ and $P(-1) = 2(1+\alpha) + \varepsilon < 0$, while $P(-\infty) = +\infty$, so $P$ has a real root $z_1 < -1$ and a root $z_2 \in (-1, 1)$. Since $P(1) \neq 0$, Lemma 2.2(3) gives geometric divergence from $x_0 = x_{-1} \neq 0$.
4. **Negative-inertia MO-iFB ($\beta = 0$, $\alpha \in [-1, 0]$):** Take 1D $A = 0$ and $B = L I \in \mathcal{C}_{1/L}(\mathbb{R})$. The characteristic polynomial is $P(z) = z^2 - (1 + \alpha - c) z + \alpha$, with $P(1) = c > 0$ and $P(-1) = 2(1 + \alpha) - c$.
   - For $c > 2(1 + \alpha)$ (including every $c > 0$ at $\alpha = -1$), $P(-1) < 0$ gives a real root $z_1 < -1$ (with $|z_2| = |\alpha|/|z_1| < 1$ since $|\alpha| \le 1 < |z_1|$), hence geometric divergence from $x_0 = x_{-1} \neq 0$.
   - At the exact negative boundary $c = 2(1 + \alpha)$ ($\alpha \in (-1, 0]$), $P(z) = (z + 1)(z + \alpha)$, so $x_0 = 1, x_{-1} = -1$ produces the exact period-2 oscillation $x_k = (-1)^k$. Even from the standard initialization $x_0 = x_{-1} = 1$: when $\alpha = 0$, $x_k = (-1)^k$ directly; when $\alpha \in (-1, 0)$, solving $c_1 + c_2 = 1$ and $-c_1 - c_2/\alpha = 1$ yields $c_1 = \frac{1 + \alpha}{1 - \alpha} > 0$, so $x_k - c_1(-1)^k = c_2(-\alpha)^k \to 0$, proving non-convergence from $x_0 = x_{-1} \neq 0$.
5. **Line $\alpha = -1$ for LP-iFB ($\beta = \alpha = -1$):** Here $y_k = x_k - (x_k - x_{k-1}) = x_{k-1}$, so (LP-iFB) becomes $x_{k+1} = J_{\gamma A}(x_{k-1} - \gamma B(x_{k-1}))$, decoupling into two independent standard forward–backward iterations on even and odd indices. For $0 < c < 2$: under equal initialization $x_0 = x_{-1}$, both parities follow the exact same standard FB orbit and converge weakly to the same solution $\bar{x} \in Z$; under arbitrary initialization $x_0 \neq x_{-1}$, the two parities can converge to distinct solutions in $Z$ (for instance $A = B = 0$ gives $x_{2k} = x_0, x_{2k+1} = x_{-1}$, non-convergent whenever $x_0 \neq x_{-1}$). At $c = 2$ ($B = L I$), standard FB oscillates with period 2; for $c > 2$, it diverges geometrically.

### Step 2.3: Exact Boundary Convergence Dichotomy (Strict Branch 1, Both Crossing Endpoints, and $c = 0$ iPPA Slice)

1. **Strict Branch-1 boundary ($\sqrt{1 - 3\alpha}\,|1 + \beta| < \sqrt{1 + \alpha}\,|1 - \beta|$):** Fix $\alpha \in (-1, 1/3)$ and $\beta \in \mathbb{R}$ satisfying the strict Branch-1 inequality, and set $c = \frac{2(1 - 3\alpha)}{(1 - \beta)^2}$. Because strict Branch 1 holds, $m_{12} = -\alpha + \frac{c}{2}\beta < 0$, so $\eta := \alpha - \frac{c}{2}\beta > 0$ (for MO-iFB at $\beta = 0, \alpha \in (0, 1/3)$, $\eta = \alpha > 0$; for LP-iFB at $\beta = \alpha \in (-1, 1/3) \setminus \{0\}$, $\eta = \alpha\bigl(1 - \frac{1-3\alpha}{(1-\alpha)^2}\bigr) = \frac{\alpha^2(1+\alpha)}{(1-\alpha)^2} > 0$). Moreover, $T = 2\eta$, so (6) collapses identically to the exact positive rank-1 square
   $$
   \begin{pmatrix} d_k \\ d_{k-1} \end{pmatrix}^\top M \begin{pmatrix} d_k \\ d_{k-1} \end{pmatrix} = \eta \|d_k - d_{k-1}\|^2.
   $$
   By Step 1.2, $G(\alpha, \delta) \succ 0$, so (4) yields boundedness of $(x_k)$ (say $\|x_k - x_\star\| \le R$ for all $k \ge -1$), convergence of $V_k(x_\star)$ for every $x_\star \in Z$, and
   $$
   \sum_{k=0}^\infty \|d_k - d_{k-1}\|^2 < \infty, \qquad \sum_{k=0}^\infty \Bigl\|b_k + \frac{c}{2}(d_k - \beta d_{k-1})\Bigr\|^2 < \infty.
   $$
   By the discrete Landau–Kolmogorov telescoping identity, for every integer $m \ge 1$ and $k \ge 0$,
   $$
   x_{k+m} - x_k = m d_k + \sum_{j=1}^{m-1} (m - j)(d_{k+j} - d_{k+j-1})
   \implies \|d_k\| \le \frac{2 R}{m} + \frac{m}{2}\sup_{j \ge k} \|d_{j+1} - d_j\|.
   $$
   Letting $k \to \infty$ gives $\limsup_{k\to\infty} \|d_k\| \le \frac{2R}{m}$ for every $m \ge 1$, hence $d_k \to 0$ strongly. From this point, the exact same strong-convergence, demiclosedness, and $|\alpha| < 1$ Opial argument from Step 1.3 proves weak convergence of $(x_k)$ to a zero $\bar{x} \in Z$. (Note that on the declared $c = 0$ iPPA slice $B \equiv 0$, at $\alpha = \frac{1}{3}$ we have $G(\frac{1}{3}, \frac{2}{3}) \succ 0$ and $M = \frac{1}{3}\|d_k - d_{k-1}\|^2$, so the exact same Landau–Kolmogorov + Opial argument proves global weak convergence at $c = 0, \alpha = \frac{1}{3}$ as well.)

2. **Both crossing endpoints ($\beta \in \{\beta^*(\alpha), \beta^{**}(\alpha)\}$ for $\alpha \in (-1, 1/3) \setminus \{0\}$, including the $8/3$ peak):** At either crossing for $\alpha \neq 0$, we have $\beta \notin \{0, -1, 1\}$, $c = c_{\mathrm{Lyap}}(\alpha, \beta) > 0$, $G(\alpha, \delta) \succ 0$, and $M \equiv 0$. Retaining the nonnegative cocoercivity slack $\sigma_k := 2\langle b_k, z_k \rangle - \frac{2}{c}\|b_k\|^2 \ge 0$ in the exact descent identity (4) yields
   $$
   V_{k+1} - V_k + \sigma_k + \frac{2}{c}\|w_k\|^2 \le 0, \qquad w_k := b_k + \frac{c}{2}(x_{k+1} - z_k).
   $$
   Summing over $k \ge 0$ gives boundedness of $(x_k)$, convergence $V_k \to V_*$, $\sigma_k \to 0$, and $w_k \to 0$. Substituting $b_k = -\frac{c}{2}(x_{k+1} - z_k) + w_k$ into $\sigma_k$ gives the exact identity
   $$
   \sigma_k = -\frac{c}{2}\bigl(\|x_{k+1}\|^2 - \|z_k\|^2\bigr) + 2\langle w_k, x_{k+1}\rangle - \frac{2}{c}\|w_k\|^2,
   $$
   so $\|x_{k+1}\|^2 - \|z_k\|^2 \to 0$. Using the exact affine-combination identity $\|z_k\|^2 = \|(1+\beta)x_k - \beta x_{k-1}\|^2 = (1+\beta)\|x_k\|^2 - \beta\|x_{k-1}\|^2 + \beta(1+\beta)\|d_{k-1}\|^2$, writing $s_k := \|x_k\|^2$ and $h_k := \|d_k\|^2$ yields
   $$
   s_{k+1} - (1+\beta) s_k + \beta s_{k-1} - \beta(1+\beta) h_{k-1} \to 0.
   $$
   Suppose for contradiction that $h_k \not\to 0$, so $h_{k_m} \ge \varepsilon > 0$ along a subsequence $k_m \to \infty$. Since $(s_k)$ and $(h_k)$ are uniformly bounded, diagonal extraction yields a subsequence along which the bilateral limits $S_j := \lim_{m\to\infty} s_{k_m + j} \ge 0$ and $H_j := \lim_{m\to\infty} h_{k_m + j} \ge 0$ exist for every $j \in \mathbb{Z}$, with $H_0 \ge \varepsilon > 0$, $(S_j)_{j \in \mathbb{Z}}$ bounded, and for every $j \in \mathbb{Z}$:
   $$
   (S_{j+1} - \beta S_j) - (S_j - \beta S_{j-1}) = \beta(1 + \beta) H_{j-1}, \qquad S_j - \alpha S_{j-1} + \delta H_{j-1} = V_*.
   $$
   Setting $A_j := S_j - \beta S_{j-1}$, since $\beta(1+\beta) \neq 0$ has fixed sign and $H_{j-1} \ge 0$, $(A_j)_{j \in \mathbb{Z}}$ is bounded and monotone, so both limits $A_{\pm\infty} := \lim_{j \to \pm\infty} A_j$ exist and $\sum_{j \in \mathbb{Z}} H_j = \frac{A_{+\infty} - A_{-\infty}}{\beta(1+\beta)} < \infty$. In particular, $H_j \to 0$ as $j \to \pm\infty$, so $e_j := (S_j - \frac{V_*}{1-\alpha}) - \alpha(S_{j-1} - \frac{V_*}{1-\alpha}) = -\delta H_{j-1} \to 0$ as $j \to +\infty$ and as $j \to -\infty$. Iterating $\tilde{S}_j = \alpha^m \tilde{S}_{j-m} + \sum_{r=0}^{m-1} \alpha^r e_{j-r}$ with $|\alpha| < 1$ and letting $j \to +\infty$ (and separately $j \to -\infty$) followed by $m \to \infty$ gives $\lim_{j \to +\infty} S_j = \lim_{j \to -\infty} S_j = \frac{V_*}{1-\alpha}$. Hence $A_{+\infty} = (1-\beta)\frac{V_*}{1-\alpha} = A_{-\infty}$, forcing $\sum_{j \in \mathbb{Z}} H_j = 0$ and contradicting $H_0 \ge \varepsilon > 0$. Thus $d_k \to 0$ strongly, and Step 1.3's demiclosedness and Opial argument proves global weak convergence in $\mathcal{H}$ at both crossing endpoints (including the global peak $\bigl(-\frac{2}{3}, -\frac{1}{2}, \frac{8}{3}\bigr)$). (At the sole crossing with $\beta = 0$, namely $(\alpha, \beta, c) = (0, 0, 2)$, classical forward–backward fails via the period-2 counterexample $B = L I$.)

3. **Strict Branch 2 ($\sqrt{1+\alpha}\,|1-\beta| < \sqrt{1-3\alpha}\,|1+\beta|$):** At $c = \frac{2(1+\alpha)}{(1+\beta)^2}$, $m_{12} = \frac{c}{2}\beta - \alpha > 0$, so $M$ collapses to $(\frac{c}{2}\beta - \alpha)\|d_k + d_{k-1}\|^2$, which guarantees $\|x_{k+1} - x_{k-1}\| \to 0$ (2-step regularity), while MO-iFB ($\beta = 0, \alpha \in (-1, 0]$) attains the exact period-2 oscillation $d_k + d_{k-1} = 0$. This completes the proof of Theorem 2. $\square$

---

## 5. Proof of Theorem 3 (Strongly Monotone Moudafi–Oliny Exact Frontier, Rank-1 Contraction, and Acceleration)

Now let $\tau = \gamma\mu > 0$ ($A \in \mathcal{M}_\mu(\mathcal{H})$), $c = \gamma L \ge 0$ ($B \in \mathcal{C}_{1/L}(\mathcal{H})$), and $\beta = 0$ (MO-iFB: $z_k = x_k$). For a symmetric $2 \times 2$ matrix $P = \begin{pmatrix} p_{11} & p_{12} \\ p_{12} & p_{22} \end{pmatrix} \succ 0$, define $V_k := \begin{pmatrix} x_k \\ x_{k-1} \end{pmatrix}^\top P \begin{pmatrix} x_k \\ x_{k-1} \end{pmatrix}$. By Lemma 2.1 (with $z_k = x_k$, $\lambda_B > 0$), for any $r > 0$ (giving strict linear contraction whenever $r < 1$),
$$
V_{k+1} - r^2 V_k \;\le\; -\frac{2\lambda_B}{c}\Bigl\|b_k + \frac{c}{2\lambda_B}(x_{k+1} - \lambda_B x_k)\Bigr\|^2 - v_k^\top Q(P, \lambda_B, r, c)\, v_k, \qquad v_k := \begin{pmatrix} x_{k+1} \\ x_k \\ x_{k-1} \end{pmatrix}, \tag{11}
$$
where the symmetric $3 \times 3$ dissipation matrix $Q = Q(P, \lambda_B, r, c)$ is given explicitly by
$$
Q = \begin{pmatrix}
2(1+\tau) - p_{11} - \frac{c}{2\lambda_B} & -(1+\alpha) - p_{12} + \frac{c}{2} & \alpha \\
-(1+\alpha) - p_{12} + \frac{c}{2} & r^2 p_{11} - p_{22} - \frac{c\lambda_B}{2} & r^2 p_{12} \\
\alpha & r^2 p_{12} & r^2 p_{22}
\end{pmatrix}. \tag{12}
$$
**Crucial Monotonicity-in-$c$ Lemma:** Notice that $Q(P, \lambda_B, r, c) = Q_0(P, r) - \frac{c}{2\lambda_B} u u^\top$ where $u = (1, -\lambda_B, 0)^\top$ and $Q_0(P, r)$ is independent of $c$. Therefore, for any $0 \le c \le c_0$,
$$
Q(P, \lambda_B, r, c) = Q(P, \lambda_B, r, c_0) + \frac{c_0 - c}{2\lambda_B} u u^\top \;\succeq\; Q(P, \lambda_B, r, c_0). \tag{13}
$$

### Step 3.1: Exact Closed-Form Rank-1 Skew-Branch Lyapunov and Matching 2D Witness

Assume $\alpha > 0$, $c \ge 0$, and $2(1+\tau) > \frac{(1 + \alpha - c/2)^2}{4\alpha}$. Define $r = r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c) > 0$ as the unique positive root of
$$
\frac{2\alpha}{r^2} + \frac{c}{r} + \frac{\bigl(1 + \alpha - \frac{c}{2}\bigr)^2}{4\alpha} = 2(1 + \tau), \tag{14}
$$
namely $r = \frac{1}{s}$ where $s = \frac{\sqrt{c^2 + 8\alpha\bigl(2(1+\tau) - \frac{(1+\alpha-c/2)^2}{4\alpha}\bigr)} - c}{4\alpha} = \frac{\sqrt{\frac{1}{2}(32\alpha(1+\tau) - 4(1+\alpha)^2 + 4c(1+\alpha) + c^2)} - c}{4\alpha} > 0$.
Choose the closed-form parameters
$$
\lambda_B := r, \qquad p_{22} := \alpha, \qquad p_{12} := \frac{\frac{c}{2} - (1 + \alpha)}{2}, \qquad p_{11} := \frac{\alpha}{r^2} + \frac{c}{2r} + \frac{p_{12}^2}{\alpha}. \tag{15}
$$
1. **Strict positive definiteness of $P$:** $p_{22} = \alpha > 0$ and
   $$
   \det(P) = p_{11} p_{22} - p_{12}^2 = \frac{\alpha^2}{r^2} + \frac{\alpha c}{2r} > 0.
   $$
2. **Exact rank-1 factorization of $Q$:** Substituting (15) and (14) into (12) gives:
   - $Q_{22} = r^2 \alpha$, $Q_{12} = r^2 p_{12}$, $Q_{02} = \alpha$;
   - $Q_{01} = -(1+\alpha) - p_{12} + \frac{c}{2} = 2 p_{12} - p_{12} = p_{12} = \frac{\alpha (r^2 p_{12})}{r^2 \alpha}$;
   - $Q_{11} = r^2\bigl(\frac{\alpha}{r^2} + \frac{c}{2r} + \frac{p_{12}^2}{\alpha}\bigr) - \alpha - \frac{c r}{2} = \frac{r^2 p_{12}^2}{\alpha} = \frac{(r^2 p_{12})^2}{r^2 \alpha}$;
   - $Q_{00} = 2(1+\tau) - \frac{\alpha}{r^2} - \frac{c}{2r} - \frac{p_{12}^2}{\alpha} - \frac{c}{2r} = \frac{\alpha}{r^2} = \frac{\alpha^2}{r^2 \alpha}$ (by (14)!).
   Hence $Q$ is the **exact rank-1 positive-semidefinite outer product**
   $$
   Q = \frac{1}{r^2 \alpha} \begin{pmatrix} \alpha \\ r^2 p_{12} \\ r^2 \alpha \end{pmatrix} \begin{pmatrix} \alpha & r^2 p_{12} & r^2 \alpha \end{pmatrix} \succeq 0 !! \tag{16}
   $$
   Therefore (11) holds with $V_{k+1} \le r^2 V_k$ globally in $\mathcal{H}$ for every $A \in \mathcal{M}_\mu(\mathcal{H})$ and every $B \in \mathcal{C}_{1/L}(\mathcal{H})$!
3. **Exact zero-slack 2D linear witness whenever $|r (1 + \alpha - c/2)| \le 4\alpha$:**
   Define $\cos\phi_\star := \frac{r(1 + \alpha - c/2)}{4\alpha} = -\frac{r p_{12}}{2\alpha} \in [-1, 1]$, $\sin\phi_\star := \sqrt{1 - \cos^2\phi_\star} \ge 0$, and $z_\star := r(\cos\phi_\star + i \sin\phi_\star)$ (so $|z_\star| = r$ and $z_\star^2 + \frac{r^2 p_{12}}{\alpha} z_\star + r^2 = 0$). Set
   $$
   q_\star := \frac{c}{2}\left(1 - \frac{z_\star}{r}\right) = \frac{c}{2}\bigl((1 - \cos\phi_\star) - i\sin\phi_\star\bigr),
   $$
   so $B_\star := \frac{L}{2}\bigl((1 - \cos\phi_\star) I - \sin\phi_\star J\bigr) \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ by Lemma 2.2(2). Define the complex ratio
   $$
   \zeta_\star := \frac{(1 + \alpha - q_\star) z_\star - \alpha}{z_\star^2}.
   $$
   We compute $\operatorname{Re}(\zeta_\star)$ directly using $z_\star / r = e^{i\phi_\star}$ and $\frac{1}{z_\star} = \frac{e^{-i\phi_\star}}{r}$, $\frac{1}{z_\star^2} = \frac{e^{-2i\phi_\star}}{r^2}$:
   $$
   \begin{aligned}
   \operatorname{Re}(\zeta_\star)
   &= \frac{1 + \alpha - \frac{c}{2}}{r} \cos\phi_\star + \frac{c}{2 r} - \frac{\alpha}{r^2} \cos(2\phi_\star) \\
   &= \frac{1 + \alpha - \frac{c}{2}}{r} \cos\phi_\star + \frac{c}{2 r} - \frac{\alpha}{r^2}\bigl(2\cos^2\phi_\star - 1\bigr) \\
   &= \frac{\alpha}{r^2} + \frac{c}{2 r} + \frac{4\alpha \cos^2\phi_\star}{r^2} - \frac{2\alpha \cos^2\phi_\star}{r^2}
   = \frac{\alpha}{r^2} + \frac{c}{2 r} + \frac{2\alpha}{r^2}\cdot \frac{r^2 (1 + \alpha - c/2)^2}{16\alpha^2} \\
   &= \frac{1}{2}\left(\frac{2\alpha}{r^2} + \frac{c}{r} + \frac{(1 + \alpha - c/2)^2}{4\alpha}\right) = 1 + \tau \qquad \text{(by (14)!)}.
   \end{aligned}
   $$
   Setting $\omega_\star := \frac{1}{\gamma}\operatorname{Im}(\zeta_\star)$ yields $A_\star := \mu I + \omega_\star J \in \mathcal{M}_\mu(\mathbb{R}^2)$ for which $z_\star$ (with $|z_\star| = r$) is an **exact eigenvalue** of the (MO-iFB) linear operator! Hence both the 1-step contraction factor and the asymptotic root-convergence factor equal $r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c)$ with **exact zero slack**.

### Step 3.2: Exact Two-Branch Stability Frontier $c_{\mathrm{MO}}(\alpha, \tau)$

Evaluating (14) at $r = 1$ gives $2\alpha + c + \frac{(1 + \alpha - c/2)^2}{4\alpha} = 2(1+\tau)$, which simplifies identically to
$$
\bigl(c - 2(1 - 3\alpha)\bigr)^2 = 32\,\tau\,\alpha \qquad\Longleftrightarrow\qquad c = 2(1 - 3\alpha) \pm 4\sqrt{2\,\tau\,\alpha}. \tag{17}
$$
1. **Skew branch $\frac{\tau}{8} \le \alpha < \alpha_{\max}(\tau)$:** Note $2(1-3\alpha) + 4\sqrt{2\tau\alpha} > 0 \iff \alpha < \alpha_{\max}(\tau) = \frac{3 + 4\tau + 2\sqrt{2\tau(3+2\tau)}}{9}$.
   - *Sufficiency ($0 \le c < 2(1-3\alpha) + 4\sqrt{2\tau\alpha}$):* Pick $c_0 \in \bigl(\max(c,\, 2(1-3\alpha) - 4\sqrt{2\tau\alpha}),\; 2(1-3\alpha) + 4\sqrt{2\tau\alpha}\bigr)$. Then $(c_0 - 2(1-3\alpha))^2 < 32\tau\alpha$, so $r_0 := r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c_0) < 1$ strictly, and by the monotonicity lemma (13) the exact same $(P(c_0), \lambda_B = r_0)$ certifies $V_{k+1} \le r_0^2 V_k$ globally in $\mathcal{H}$ for $c \le c_0$.
   - *Necessity ($c \ge 2(1-3\alpha) + 4\sqrt{2\tau\alpha}$):* At $c = c_{\mathrm{MO}}(\alpha, \tau) = 2(1-3\alpha) + 4\sqrt{2\tau\alpha}$ ($r = 1$), we have $1 + \alpha - \frac{c}{2} = 4\alpha - 2\sqrt{2\tau\alpha}$, so $|1 + \alpha - c/2| \le 4\alpha \iff 2\sqrt{2\tau\alpha} \le 8\alpha \iff \alpha \ge \frac{\tau}{8}$. Hence the exact 2D witness $(A_\star, B_\star)$ from Step 3.1 achieves $|z_\star| = 1$ at $c = c_{\mathrm{MO}}(\alpha, \tau)$ (constant-radius oscillation). Now let $c > c_{\mathrm{MO}}(\alpha, \tau)$. If $c > 2 + \tau + 2\alpha$, then the 1D witness $A = \mu I, B = LI$ has $P(-1) = 2 + \tau + 2\alpha - c < 0$, yielding a real root $z_1 < -1$ and geometric divergence from $x_0 = x_{-1} \neq 0$. Otherwise, $c \in (c_{\mathrm{MO}}(\alpha, \tau),\, 2 + \tau + 2\alpha]$ (which is nonempty only for $\alpha > \frac{\tau}{8}$). Here $(c - 2(1-3\alpha))^2 > 32\tau\alpha$, so (14) yields $r = r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c) > 1$ (equivalently $s := 1/r \in (0, 1)$). To verify the exact witness condition $|x| \le s$ where $x := \frac{c/2 - 1 - \alpha}{4\alpha}$, note that $g(t) := 2\alpha t^2 + c t$ is strictly increasing on $t \ge 0$ and satisfies $g(s) = 2(1+\tau) - 4\alpha x^2$, so $|x| < s \iff 6\alpha x^2 + c|x| < 2(1+\tau)$:
     - *Case $x \ge 0$:* Since $8\alpha x = c - 2 - 2\alpha \le \tau$ and $\alpha > \frac{\tau}{8}$, we have $0 \le x \le \frac{\tau}{8\alpha} < 1$, whence
       $$
       6\alpha x^2 + c x \le 6\alpha\frac{\tau^2}{64\alpha^2} + (2 + \tau + 2\alpha)\frac{\tau}{8\alpha}
       = \frac{3\tau^2}{32\alpha} + \frac{\tau(2+\tau)}{8\alpha} + \frac{\tau}{4}
       < \frac{3\tau}{4} + (2 + \tau) + \frac{\tau}{4} = 2(1+\tau).
       $$
     - *Case $x < 0$:* Here $t := |x| = \frac{1+\alpha - c/2}{4\alpha} < 1 - \sqrt{\frac{\tau}{2\alpha}} < 1$ and $c = 2 + 2\alpha - 8\alpha t$, so $6\alpha t^2 + c t = 2(1+\alpha) t - 2\alpha t^2$. If $\alpha \le 1$, then $2(1+\alpha) t - 2\alpha t^2$ is increasing on $[0, 1]$, hence $< 2 < 2(1+\tau)$. If $\alpha > 1$ (which occurs only for $\alpha < \alpha_{\max}(\tau)$, where $9\alpha^2 - 2(3+4\tau)\alpha + 1 < 0$), then the unconstrained maximum of $2(1+\alpha) t - 2\alpha t^2$ is $\frac{(1+\alpha)^2}{2\alpha}$, and
       $$
       \frac{(1+\alpha)^2}{2\alpha} < 2(1+\tau) \iff \alpha^2 - 2(1 + 2\tau)\alpha + 1 < 0,
       $$
       which holds because $9\bigl(\alpha^2 - 2(1+2\tau)\alpha + 1\bigr) < 2(3+4\tau)\alpha - 1 - 18(1+2\tau)\alpha + 9 = 8 - (12 + 28\tau)\alpha < 8 - 12 = -4 < 0$ since $\alpha > 1$.
     Thus $|x| < s$ holds in all cases, so Step 3.1 produces an explicit 2D linear witness $(A_\star, B_\star) \in \mathcal{M}_\mu(\mathbb{R}^2) \times \mathcal{C}_{1/L}(\mathbb{R}^2)$ with eigenvalue $|z_\star| = r > 1$ (and $P(1) \neq 0$ since $\mu > 0$), giving geometric divergence from $x_0 = x_{-1} \neq 0$.

2. **Real branch $-1 - \frac{\tau}{2} < \alpha \le \frac{\tau}{8}$:**
   - *Sufficiency ($0 \le c < c_0 := 2 + \tau + 2\alpha$):* Set $\lambda_B = 1$, $r = 1$, and
     $$
     P = \begin{pmatrix} 1 + \frac{5\tau}{4} & \frac{\tau}{4} \\ \frac{\tau}{4} & \frac{\tau}{4} - \alpha \end{pmatrix}.
     $$
     Since $\alpha \le \frac{\tau}{8}$ and $\tau > 0$, we have $p_{11} > 0$, $p_{22} = \frac{\tau}{4} - \alpha \ge \frac{\tau}{8} > 0$, and
     $$
     \det(P) = \frac{\tau}{4}(1 + \tau) - \alpha\left(1 + \frac{5\tau}{4}\right) \ge \frac{\tau(4 + 3\tau)}{32} > 0,
     $$
     so $P \succ 0$. Direct substitution into (12) at $c_0 = 2 + \tau + 2\alpha$, $\lambda_B = 1$, $r = 1$ gives
     $$
     Q(P, 1, 1, c_0) = \begin{pmatrix}
     \frac{\tau}{4} - \alpha & \frac{\tau}{4} & \alpha \\
     \frac{\tau}{4} & \frac{\tau}{2} & \frac{\tau}{4} \\
     \alpha & \frac{\tau}{4} & \frac{\tau}{4} - \alpha
     \end{pmatrix}.
     $$
     Observe that $Q(P, 1, 1, c_0)\, (1, -1, 1)^\top = 0$ identically, with the exact rank-2 sum-of-squares factorization
     $$
     Q(P, 1, 1, c_0) = \frac{\tau}{8} \begin{pmatrix} 1 \\ 2 \\ 1 \end{pmatrix}\!\begin{pmatrix} 1 & 2 & 1 \end{pmatrix} + \left(\frac{\tau}{8} - \alpha\right) \begin{pmatrix} 1 \\ 0 \\ -1 \end{pmatrix}\!\begin{pmatrix} 1 & 0 & -1 \end{pmatrix} \;\succeq\; 0 \qquad \forall \alpha \le \frac{\tau}{8}. \tag{18}
     $$
     Now for any $0 \le c < c_0$, by (13) we add $\frac{c_0 - c}{2} (1, -1, 0)^\top (1, -1, 0)$. For $\alpha < \frac{\tau}{8}$, the unique nullvector of (18) is $(1, -1, 1)^\top$, on which $(1, -1, 0)\cdot (1, -1, 1)^\top = 2 \neq 0$, so $Q(P, 1, 1, c) \succ 0$ is strictly positive definite in $\mathbb{R}^3$. Choosing $r^2 := \max\bigl(\frac{1}{2},\; 1 - \frac{\lambda_{\min}(Q(P, 1, 1, c))}{\lambda_{\max}(P)}\bigr) \in (0, 1)$ gives
     $$
     V_{k+1} - r^2 V_k = (V_{k+1} - V_k) + (1 - r^2) V_k \le -\lambda_{\min}\bigl(Q(P, 1, 1, c)\bigr)(\|x_{k+1}\|^2 + \|x_k\|^2 + \|x_{k-1}\|^2) + (1 - r^2)\lambda_{\max}(P)(\|x_k\|^2 + \|x_{k-1}\|^2) \le 0,
     $$
     certifying global linear contraction $V_{k+1} \le r^2 V_k$. (At the junction $\alpha = \frac{\tau}{8}$, sufficiency is already proved by the skew branch above.)
   - *Necessity ($c \ge 2 + \tau + 2\alpha$):* On 1D $A = \mu I, B = L I$, the characteristic polynomial $(1+\tau) z^2 - (1 + \alpha - c) z + \alpha$ evaluates at $z = -1$ to $2 + \tau + 2\alpha - c$: at $c = 2 + \tau + 2\alpha$, $z = -1$ yields a period-2 oscillation; for $c > 2 + \tau + 2\alpha$, $P(-1) < 0$ yields a real root $z_1 < -1$ and geometric divergence from $x_0 = x_{-1} \neq 0$.
3. **Outside $\alpha \in (-1 - \frac{\tau}{2}, \alpha_{\max}(\tau))$:** For $\alpha \le -1 - \frac{\tau}{2}$, $2 + \tau + 2\alpha \le 0$ so even $B = 0$ ($c = 0$) fails at $z = -1$ (diverges for $\alpha < -1 - \tau/2$ and period-2 at $\alpha = -1 - \tau/2$). For $\alpha \ge \alpha_{\max}(\tau) > \frac{1}{3}$, set $\tau' := \frac{(3\alpha - 1)^2}{8\alpha}$; since $\alpha \mapsto \frac{(3\alpha - 1)^2}{8\alpha}$ is strictly increasing on $(\frac{1}{3}, \infty)$ and equals $\tau$ at $\alpha_{\max}(\tau)$, we have $\tau' \ge \tau$. At $(\alpha, \tau', c = 0, r = 1)$, $\cos\phi_\star = \frac{1+\alpha}{4\alpha} \in (\frac{1}{4}, 1)$ satisfies the Step 3.1 witness condition identically, yielding an explicit 2D operator $A_\star = (\tau'/\gamma) I + \omega_\star J \in \mathcal{M}_{\tau'/\gamma}(\mathbb{R}^2) \subseteq \mathcal{M}_\mu(\mathbb{R}^2)$ and $B = 0 \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ with an exact unit-circle eigenvalue $|z_\star| = 1$ ($z_\star \neq 1$), ruling out linear convergence (and even convergence) on $\mathcal{M}_\mu(\mathbb{R}^2) \times \mathcal{C}_{1/L}(\mathbb{R}^2)$.
4. **$C^1$ smoothness and peak:** At $\alpha = \frac{\tau}{8}$, both branches equal $2 + \frac{5}{4}\tau$ and both derivatives equal $+2$. On $(\frac{\tau}{8}, \alpha_{\max}(\tau))$, $\frac{d}{d\alpha}(2(1-3\alpha) + 4\sqrt{2\tau\alpha}) = -6 + \frac{2\sqrt{2\tau}}{\sqrt{\alpha}} = 0$ uniquely at $\alpha = \frac{2\tau}{9} > \frac{\tau}{8}$, where $c_{\mathrm{MO}}(\frac{2\tau}{9}, \tau) = 2 + \frac{4}{3}\tau$.

### Step 3.3: Global Optimality of $\alpha^*_{\mathrm{MO}}(\tau, c)$ and Strict Acceleration of Forward–Backward for All $\tau > 0$, $c \in [0, 2)$

For unaccelerated forward–backward ($\alpha = 0, \beta = 0$) on $\mathcal{M}_\mu \times \mathcal{C}_{1/L}$ with $c \in [0, 2]$, $\|J_{\gamma A}(I - \gamma B) x\| \le \frac{1}{1+\tau}\|x\|$ is attained identically at $A = \mu I, B = 0$, so $r_{\mathrm{FB}}(\tau, c) = \frac{1}{1+\tau}$.
Rewrite (14) with $s = 1/r > 0$ and $w := 1 - \frac{c}{2} \in (0, 1]$ as
$$
\left(2 s^2 + \frac{1}{4}\right)\alpha + \frac{w^2}{4\alpha} + \frac{w}{2} + c s = 2(1 + \tau).
$$
By AM–GM, the minimum of the left-hand side over $\alpha > 0$ is uniquely attained at $\alpha^*(s) := \frac{w}{\sqrt{8 s^2 + 1}}$, yielding the strictly increasing function
$$
\Phi(s) := \frac{w}{2}\bigl(1 + \sqrt{8 s^2 + 1}\bigr) + c s, \qquad s \ge 1.
$$
At $s = 1 + \tau$, since $w > 0$ and $\tau > 0$:
$$
2(1+\tau) - \Phi(1+\tau) = w\left(2(1+\tau) - \frac{1 + \sqrt{8(1+\tau)^2 + 1}}{2}\right) > 0
$$
because $(4(1+\tau) - 1)^2 - (8(1+\tau)^2 + 1) = 8\tau(1+\tau) > 0$. Since $\Phi(s) \to \infty$ as $s \to \infty$, $\Phi(s^*) = 2(1+\tau)$ has a unique solution $s^* > 1 + \tau$, so $r^*_{\mathrm{MO}}(\tau, c) := \frac{1}{s^*} < \frac{1}{1+\tau} = r_{\mathrm{FB}}(\tau, c)$. At $\alpha^* = \frac{w}{\sqrt{8(s^*)^2 + 1}}$,
$$
\cos\phi_\star = \frac{r^*(w + \alpha^*)}{4\alpha^*} = \frac{\sqrt{8(s^*)^2 + 1} + 1}{4 s^*} \in (0, 1)
$$
since $(4 s^* - 1)^2 - (8(s^*)^2 + 1) = 8 s^*(s^* - 1) > 0$ for all $s^* > 1$. Hence the exact skew-branch validity condition holds automatically, and $r^*_{\mathrm{MO}}(\tau, c)$ is achieved with zero slack at $\alpha^*$.

**Global lower bound across EVERY $\alpha \in \mathbb{R}$:** Fix $r = r^* = 1/s^*$ ($s = s^* > 1 + \tau$). For any $\alpha \in \mathbb{R}$ and any $u = \cos\phi \in [-1, 1]$, the valid witness $z = r e^{i\phi}$, $q = \frac{c}{2}(1 - e^{i\phi})$ has
$$
h_\alpha(u) := \operatorname{Re}\zeta(\phi) = s^2 \alpha + \frac{c}{2} s + s(w + \alpha) u - 2 s^2 \alpha u^2.
$$
Whenever $\max_{u \in [-1, 1]} h_\alpha(u) \ge 1 + \tau$, setting $\mu' := (h_\alpha(u) - 1)/\gamma \ge \mu$ and $\omega := \operatorname{Im}\zeta(\phi)/\gamma$ produces $A = \mu' I + \omega J \in \mathcal{M}_{\mu'}(\mathbb{R}^2) \subseteq \mathcal{M}_\mu(\mathbb{R}^2)$ and $B \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ with exact eigenvalue $|z| = r^*$, proving the worst-case root-convergence factor at $\alpha$ is at least $r^*$:
- For $\alpha \ge \alpha_0 := \frac{w}{4 s^* - 1} > 0$: the unconstrained maximizer $u_* = \frac{w + \alpha}{4 s^* \alpha} \in (0, 1]$ is feasible, and AM–GM gives $h_\alpha(u_*) = \frac{1}{2}\bigl((2(s^*)^2 + \frac{1}{4})\alpha + \frac{w^2}{4\alpha} + \frac{w}{2} + c s^*\bigr) \ge \frac{1}{2}\Phi(s^*) = 1 + \tau$ (with equality iff $\alpha = \alpha^*$).
- For $\alpha \le \alpha_0$ (including $\alpha = 0$ and all negative $\alpha$): evaluating at the real endpoint $u = 1$ ($z = r^*, q = 0$, i.e. 1D $B = 0$) gives $h_\alpha(1) = s^*(w + \frac{c}{2}) - \alpha s^*(s^* - 1) = s^* - \alpha s^*(s^* - 1)$, which is strictly decreasing in $\alpha$ (since $s^* > 1$). Since $\alpha_0 < \alpha^*$ (as $(4s^* - 1)^2 > 8(s^*)^2 + 1$), we have $h_\alpha(1) \ge h_{\alpha_0}(1) = h_{\alpha_0}(u_*) > 1 + \tau$ for every $\alpha \le \alpha_0$.

Moreover, for every $\alpha \neq \alpha^*$, the strict inequality $\max_{u \in [-1, 1]} h_\alpha(u) > 1 + \tau$ persists by continuity at a slightly larger radius $r > r^*$ (equivalently a slightly smaller $s < s^*$), producing an admissible pair $(A, B) \in \mathcal{M}_\mu(\mathbb{R}^2) \times \mathcal{C}_{1/L}(\mathbb{R}^2)$ with eigenvalue modulus $|z| = r > r^*$ and hence a strictly worse worst-case root-convergence factor $> r^*$. Thus $\alpha^*_{\mathrm{MO}}(\tau, c)$ is the unique global minimizer of the worst-case root-convergence factor over all $\alpha \in \mathbb{R}$. $\square$

---

## 6. Proof of Theorem 4 (Exact Strong-Monotonicity Dominance Reversal and LP-iFB Real-Branch Frontier)

### Step 4.1: Monotone Case ($\tau = 0$)

For every $\alpha \in (-1, 1/3) \setminus \{0\}$:
- If $\alpha \in (0, 1/3)$: $\frac{2(1 - 3\alpha)}{(1 - \alpha)^2} - 2(1 - 3\alpha) = \frac{2(1 - 3\alpha)\alpha(2 - \alpha)}{(1 - \alpha)^2} > 0$.
- If $\alpha \in (-1, 0)$: $\frac{2(1 - 3\alpha)}{(1 - \alpha)^2} - 2(1 + \alpha) = \frac{2(-\alpha)(2 - \alpha + \alpha^2)}{(1 - \alpha)^2} > 0$.
Hence $c_{\mathrm{LP}}(\alpha, 0) > c_{\mathrm{MO}}(\alpha, 0)$ for all $\alpha \in (-1, 1/3) \setminus \{0\}$.

### Step 4.2: Exact 1D Ceiling and Real-Branch SOS Lyapunov for LP-iFB ($\tau > 0$)

For (LP-iFB) ($\beta = \alpha$) on 1D $A = \mu I, B = L I$, the iteration is $x_{k+1} = \frac{1 - c}{1 + \tau}((1+\alpha) x_k - \alpha x_{k-1})$, with characteristic polynomial
$$
P_{\mathrm{LP}}(z) = (1+\tau) z^2 - (1 - c)(1 + \alpha) z + (1 - c)\alpha.
$$
We have $P_{\mathrm{LP}}(1) = \tau + c > 0$ and $P_{\mathrm{LP}}(-1) = (1+\tau) + (1-c)(1+2\alpha) = 2 + \tau + 2\alpha - c(1 + 2\alpha)$. For $\alpha > -\frac{1}{2}$:
- At $c = c_1 := \frac{2 + \tau + 2\alpha}{1 + 2\alpha} = 1 + \frac{1 + \tau}{1 + 2\alpha}$, $z = -1$ yields a period-2 oscillation.
- For every $c > c_1$, $P_{\mathrm{LP}}(-1) < 0$ yields a real root $z_1 < -1$ (and since $P_{\mathrm{LP}}(1) > 0$, a second root $z_2 \in (-1, 1)$), hence geometric divergence from $x_0 = x_{-1} \neq 0$.

Now assume $\alpha \ge 0$, $\tau > 0$, and $\tau \ge \frac{2\alpha^2(5 + 9\alpha)}{1 + 8\alpha + 11\alpha^2}$. Apply Lemma 2.1 to (LP-iFB) ($z_k = (1+\alpha) x_k - \alpha x_{k-1}$) at $r = 1$, $c = c_1 = 1 + \frac{1+\tau}{1+2\alpha}$, and $\lambda_B := \frac{1}{1 + 2\alpha} > 0$. The $3 \times 3$ dissipation matrix $Q_{\mathrm{LP}}$ has entries
$$
\begin{aligned}
Q_{00} &= 2(1+\tau) - p_{11} - \frac{c_1}{2\lambda_B}, & Q_{01} &= -(1+\alpha)\bigl(1 - \tfrac{c_1}{2}\bigr) - p_{12}, & Q_{02} &= \alpha\bigl(1 - \tfrac{c_1}{2}\bigr), \\
Q_{11} &= p_{11} - p_{22} - \frac{c_1 \lambda_B}{2}(1+\alpha)^2, & Q_{12} &= p_{12} + \frac{c_1 \lambda_B}{2}\alpha(1+\alpha), & Q_{22} &= p_{22} - \frac{c_1 \lambda_B}{2}\alpha^2.
\end{aligned}
$$
Imposing the exact nullvector condition $Q_{\mathrm{LP}}(1, -1, 1)^\top = 0$ fixes $p_{11} = p_{22} + (1+\alpha)(c_1 - 1)$ and $p_{12} = p_{22} - \alpha(c_1 - 1)$ identically (with row 0 reducing identically to $2(1+\tau) + (1+2\alpha)(2 - 2c_1) = 0$, satisfied by $c_1 = 1 + \frac{1+\tau}{1+2\alpha}$!). Choosing the balanced value $p_{22} := \frac{C_0 - C_2}{2}$, where
$$
C_0 := 2(1+\tau) - (1+\alpha)(c_1 - 1) - \frac{c_1}{2}(1+2\alpha), \qquad C_2 := -\frac{c_1 \alpha^2}{2(1+2\alpha)},
$$
equates $Q_{00} = Q_{22} = \frac{C_0 + C_2}{2}$. Because $Q_{\mathrm{LP}}(1, -1, 1)^\top = 0$, we have the exact diagonal/rank-2 decomposition
$$
Q_{\mathrm{LP}} = \frac{Q_{00} + Q_{02}}{2} \begin{pmatrix} 1 \\ 2 \\ 1 \end{pmatrix}\!\begin{pmatrix} 1 & 2 & 1 \end{pmatrix} + \frac{Q_{00} - Q_{02}}{2} \begin{pmatrix} 1 \\ 0 \\ -1 \end{pmatrix}\!\begin{pmatrix} 1 & 0 & -1 \end{pmatrix} \;\succeq\; 0
\iff Q_{00} \ge |Q_{02}|. \tag{19}
$$
Direct rational expansion gives the two exact polynomial identities:
$$
\begin{aligned}
4(1 + 2\alpha)^2 (Q_{00} - Q_{02}) &= (1 + 8\alpha + 11\alpha^2)\tau - 2\alpha^2(5 + 9\alpha), \\
4(1 + 2\alpha)^2 (Q_{00} + Q_{02}) &= (1 + \alpha)\bigl[(1 + 3\alpha)\tau - 2\alpha^2\bigr].
\end{aligned}
\tag{20}
$$
Since $(5 + 9\alpha)(1 + 3\alpha) - (1 + 8\alpha + 11\alpha^2) = 4 + 16\alpha + 16\alpha^2 = 4(1 + 2\alpha)^2 > 0$, we have $\frac{2\alpha^2(5+9\alpha)}{1+8\alpha+11\alpha^2} > \frac{2\alpha^2}{1+3\alpha}$ for all $\alpha > 0$ (and both vanish at $\alpha = 0$). Hence $\tau \ge \frac{2\alpha^2(5 + 9\alpha)}{1 + 8\alpha + 11\alpha^2}$ implies both $Q_{00} - Q_{02} \ge 0$ and $Q_{00} + Q_{02} > 0$, so $Q_{\mathrm{LP}} \succeq 0$! Moreover, for $P_{\mathrm{LP}}$, since $Q_{00} \ge 0$ we have $p_{22} = Q_{00} - C_2 = Q_{00} + \frac{c_1 \alpha^2}{2(1+2\alpha)} > 0$ (for $\alpha > 0$, and $p_{22} = \frac{\tau}{4} > 0$ at $\alpha = 0$), and
$$
\det(P_{\mathrm{LP}}) = (c_1 - 1)\bigl[p_{22}(1 + 3\alpha) - \alpha^2(c_1 - 1)\bigr].
$$
Adding the two identities in (20) yields $Q_{00} = \frac{(1+6\alpha+7\alpha^2)\tau - 2\alpha^2(3+5\alpha)}{4(1+2\alpha)^2}$. Substituting $p_{22} = Q_{00} + \frac{c_1 \alpha^2}{2(1+2\alpha)}$ with $c_1 = \frac{2+\tau+2\alpha}{1+2\alpha}$ and $c_1 - 1 = \frac{1+\tau}{1+2\alpha}$ gives the exact polynomial identity
$$
4(1+2\alpha)^2 \bigl[p_{22}(1+3\alpha) - \alpha^2(c_1 - 1)\bigr]
= \bigl(1 + 9\alpha + 23\alpha^2 + 19\alpha^3\bigr)\tau - 2\alpha^2\bigl(3 + 10\alpha + 9\alpha^2\bigr).
$$
Since $1 + 9\alpha + 23\alpha^2 + 19\alpha^3 = (1 + 8\alpha + 11\alpha^2)(1 + \alpha) + 4\alpha^2(1 + 2\alpha) \ge (1 + 8\alpha + 11\alpha^2)(1 + \alpha)$ for all $\alpha \ge 0$, the hypothesis $\tau \ge \frac{2\alpha^2(5 + 9\alpha)}{1 + 8\alpha + 11\alpha^2}$ implies
$$
4(1+2\alpha)^2 \bigl[p_{22}(1+3\alpha) - \alpha^2(c_1 - 1)\bigr]
\ge 2\alpha^2\bigl((1+\alpha)(5+9\alpha) - (3 + 10\alpha + 9\alpha^2)\bigr)
= 4\alpha^2(1 + 2\alpha) > 0
$$
for all $\alpha > 0$ (and equals $\tau > 0$ at $\alpha = 0$). Hence $P_{\mathrm{LP}} \succ 0$ holds automatically.

Now let $0 \le c < c_1$, so monotonicity in $c$ adds $\frac{c_1 - c}{2\lambda_B} u u^\top$ to $Q_{\mathrm{LP}}$, where $u = (1, -\lambda_B(1+\alpha), \lambda_B\alpha)^\top$ satisfies $u^\top (1, -1, 1)^\top = 2 \neq 0$. Whenever the strict inequality $\tau > \frac{2\alpha^2(5 + 9\alpha)}{1 + 8\alpha + 11\alpha^2}$ holds, we have both $Q_{00} + Q_{02} > 0$ and $Q_{00} - Q_{02} > 0$, so $(1, -1, 1)^\top$ is the unique nullvector of (19), whence $Q_{\mathrm{LP}}(c) = Q_{\mathrm{LP}}(c_1) + \frac{c_1 - c}{2\lambda_B} u u^\top \succ 0$ is strictly positive definite in $\mathbb{R}^3$ and certifies global linear contraction $V_{k+1} \le r^2 V_k$ with $r < 1$. At the boundary equality $\tau = \frac{2\alpha^2(5 + 9\alpha)}{1 + 8\alpha + 11\alpha^2}$ (for any $0 \le c < c_1$), summing (11) yields both $p_2(S) x_{k-1} := x_{k+1} + 2 x_k + x_{k-1} \to 0$ (from $\frac{Q_{00}+Q_{02}}{2} > 0$) and $p_1(S) x_{k-1} := (1+2\alpha)(x_{k+1} - \lambda_B z_k) = (1+2\alpha)x_{k+1} - (1+\alpha)x_k + \alpha x_{k-1} \to 0$ (from $\frac{c_1 - c}{2\lambda_B} > 0$, which for $c > 0$ also immediately recovers $b_k \to 0$ via the vanishing completed square $\frac{2\lambda_B}{c}\|b_k + \frac{c}{2\lambda_B}(x_{k+1} - \lambda_B z_k)\|^2 \to 0$). Letting $r_1(S) := (1+2\alpha) p_2(S) - p_1(S) = (3+5\alpha) S + (1+\alpha)$, the exact Bézout polynomial identity
$$
4(1 + 2\alpha)^2 = (3 + 5\alpha)^2\, p_2(S) - \bigl((3 + 5\alpha) S + (5 + 9\alpha)\bigr)\, r_1(S)
$$
immediately yields $4(1 + 2\alpha)^2 x_{k-1} \to 0$, hence strong convergence $x_k \to x_\star$!

### Step 4.3: Exact Dominance Reversal at Positive Inertia ($\tau > 0$) and Persistent LP Dominance at Negative Inertia

1. **Positive inertia reversal:** For any $\tau > 0$, evaluate both algorithms at $\alpha = \frac{2\tau}{9} > 0$:
   - By Theorem 3, $c_{\mathrm{MO}}\bigl(\frac{2\tau}{9}, \tau\bigr) = 2 + \frac{4}{3}\tau$.
   - By Step 4.2, $c_{\mathrm{LP}}\bigl(\frac{2\tau}{9}, \tau\bigr) \le 1 + \frac{1+\tau}{1 + 4\tau/9} = 1 + \frac{9(1+\tau)}{9 + 4\tau}$.
   - Subtracting gives
     $$
     c_{\mathrm{MO}}\!\left(\frac{2\tau}{9}, \tau\right) - c_{\mathrm{LP}}\!\left(\frac{2\tau}{9}, \tau\right)
     \ge \left(2 + \frac{4}{3}\tau\right) - \left(1 + \frac{9 + 9\tau}{9 + 4\tau}\right)
     = \frac{\tau(21 + 16\tau)}{3(9 + 4\tau)} > 0 \qquad \forall \tau > 0.
     $$
   - In particular, at $\tau = 1$ and $\alpha = \frac{1}{2}$ (where $\frac{2\alpha^2(5+9\alpha)}{1+8\alpha+11\alpha^2} = \frac{19}{31} < 1 = \tau$, so Step 4.2 certifies $c_{\mathrm{LP}}(\frac{1}{2}, 1) = 2$ **exactly**!), Theorem 3 gives $c_{\mathrm{MO}}(\frac{1}{2}, 1) = 2(1 - \frac{3}{2}) + 4\sqrt{1} = 3$, yielding an exact $+50\%$ stability advantage for Moudafi–Oliny over Lorenz–Pock.

2. **Persistent LP-iFB dominance at negative inertia ($\alpha = -\frac{1}{3}$):** Fix $\alpha = \beta = -\frac{1}{3}$, $\tau \ge 0$, $\lambda_B = 1$, $r = 1$, and $c_0(\tau) := \frac{9}{4} + \frac{3}{2}\tau$. Define the explicit rational Lyapunov matrix
   $$
   P(\tau) := \begin{pmatrix} \frac{5}{6} + \tau & \frac{1}{6} + \frac{\tau}{3} \\ \frac{1}{6} + \frac{\tau}{3} & \frac{1}{6} + \frac{\tau}{3} \end{pmatrix}.
   $$
   Direct evaluation shows $p_{11} > 0$, $p_{22} > 0$, and $\det(P(\tau)) = \frac{1 + 3\tau + 2\tau^2}{9} = \frac{(1+\tau)(1+2\tau)}{9} > 0$ for all $\tau \ge 0$, so $P(\tau) \succ 0$. Direct substitution into $Q_{\mathrm{LP}}$ at $c_0(\tau) = \frac{9}{4} + \frac{3}{2}\tau$ gives the exact affine sum-of-squares decomposition
   $$
   Q_{\mathrm{LP}}\bigl(P(\tau), 1, 1, c_0(\tau)\bigr)
   = \frac{1}{24} \begin{pmatrix} 1 \\ -2 \\ 1 \end{pmatrix}\!\begin{pmatrix} 1 & -2 & 1 \end{pmatrix}
   + \frac{\tau}{4} \begin{pmatrix} 1 \\ \frac{2}{3} \\ 1 \end{pmatrix}\!\begin{pmatrix} 1 & \frac{2}{3} & 1 \end{pmatrix}
   + \frac{2\tau}{9} \begin{pmatrix} 0 \\ 1 \\ 0 \end{pmatrix}\!\begin{pmatrix} 0 & 1 & 0 \end{pmatrix} \;\succeq\; 0. \tag{21}
   $$
   For $\tau > 0$, the unique nullvector of (21) is $v_0 = (1, 0, -1)^\top$. For every $\tau > 0$ and $0 < c < c_0(\tau)$, monotonicity in $c$ adds $\frac{c_0(\tau) - c}{2} u u^\top$ with $u = (1, -\frac{2}{3}, -\frac{1}{3})^\top$, and $u^\top v_0 = 1 + \frac{1}{3} = \frac{4}{3} \neq 0$, so $Q_{\mathrm{LP}}(P(\tau), 1, 1, c) \succ 0$ is **strictly positive definite** in $\mathbb{R}^3$, certifying global **linear** convergence of (LP-iFB) for every $\tau > 0$ and $0 < c < \frac{9}{4} + \frac{3}{2}\tau$. (At $\tau = 0$, Theorem 2 certifies global **weak** convergence on $0 < c \le \frac{9}{4}$; linear convergence does not hold on infinite-dimensional $\mathcal{M}_0(\ell^2)$, as $B = 0, A = \operatorname{diag}(1/n)$ on $\ell^2$ gives coordinate roots tending to $1$ and $\limsup_k \|x_k\|^{1/k} = 1$.) Since Theorem 3 gives $c_{\mathrm{MO}}(-\frac{1}{3}, \tau) = \frac{4}{3} + \tau$ (as $-\frac{1}{3} < \frac{\tau}{8}$), we conclude
   $$
   c_{\mathrm{LP}}\!\left(-\frac{1}{3}, \tau\right) \;\ge\; \frac{9}{4} + \frac{3}{2}\tau \;>\; \frac{4}{3} + \tau = c_{\mathrm{MO}}\!\left(-\frac{1}{3}, \tau\right) \qquad \forall \tau \ge 0,
   $$
   with strictly positive gap at least $\frac{11}{12} + \frac{1}{2}\tau$. This completes the proof of Theorem 4. $\square$

---

## 7. Exact Machine Verification Summary (`verify.py`)

The companion script `verify.py` (pure Python 3 standard library `fractions` and `math.isqrt` only, zero floating-point/complex literals or calls, zero `assert` statements, safe under `python3 -I -O verify.py`) performs exact rational and fail-closed rational-interval arithmetic checks on the covered algebraic identities, SOS factorizations, instability witnesses, edge cases, and negative controls supporting Theorems 1–4:
- **Theorem 1:** Exact verification of the master Lyapunov identity (4) on finite rational grids; exact fourth-power ridge determinant identity $\det(G^*) = (u-v)^4/16$ on rational stereographic points covering **both** negative and positive $\alpha$ plus the outer crossing $\beta^{**}(\alpha) = 1/\beta^*(\alpha)$ and outer-$\beta$ branch-switching witnesses $(-2/3, -2)$, $(-2/3, -3)$, and $(1/4, 3)$; exact $9/4$ and $8/3$ peaks and primal–dual Schur-complement transfer.
- **Theorem 2:** Exact 2D Schur–Cohn expansion (10) and rational instability witnesses across Branch 1, strip exterior, MO negative boundary, LP $\alpha = -1$ equal-vs.-unequal initialization parity split, $c = 0$ iPPA boundary at $\alpha = 1/3$, and strict Branch-1 rank-1 boundary matrices.
- **Theorem 3:** Exact real-branch rank-2 SOS (18) and skew-branch rank-1 SOS (16) factorizations, matching 2D linear witnesses (with exact $\operatorname{Re}(\zeta_\star) = 1 + \tau$ and within-ansatz negative control), exact interval certification of optimal acceleration $r^*_{\mathrm{MO}}(\tau, c) < 1/(1+\tau)$, and global lower-bound checks $h_\alpha(1) > 1 + \tau$ for $\alpha \le \alpha_0$.
- **Theorem 4:** Exact LP real-branch SOS identities (19)–(20) on both strict interior $\tau > \tau_{\mathrm{crit}}(\alpha)$ and boundary equality $\tau = \tau_{\mathrm{crit}}(\alpha)$ (plus the exact Bézout identity $4(1+2\alpha)^2 = (3+5\alpha)^2 p_2 - ((3+5\alpha)S + (5+9\alpha)) r_1$), positive-inertia dominance reversal & $+50\%$ showcase, negative-inertia $\alpha = -1/3$ rational SOS (21) for $\tau > 0$ (and $\tau = 0$ PSD check), and helper symmetry/truncation unit tests.

---

## 8. References

1. **D. A. Lorenz and T. Pock (2015)**, "An Inertial Forward-Backward Algorithm for Monotone Inclusions," *Journal of Mathematical Imaging and Vision* **51**(2):311–325. DOI: `10.1007/s10851-014-0523-2`; `arXiv:1403.3522v2`.
2. **A. Moudafi and M. Oliny (2003)**, "Convergence of a splitting inertial proximal method for monotone operators," *Journal of Computational and Applied Mathematics* **155**(2):447–454. DOI: `10.1016/S0377-0427(02)00906-8`.
3. **F. Roldán and C. Vega (2025)**, "Relaxed and Inertial Nonlinear Forward-Backward with Momentum," *Journal of Optimization Theory and Applications* (2025). DOI: `10.1007/s10957-025-02694-5`; `arXiv:2412.02045v1` (§5.1, eq. (5.2)).
4. **F. Alvarez and H. Attouch (2001)**, "An Inertial Proximal Method for Maximal Monotone Operators via Discretization of a Nonlinear Oscillator with Damping," *Set-Valued Analysis* **9**(1–2):3–11. DOI: `10.1023/A:1011253113155`.
5. **P. Ochs, Y. Chen, T. Brox, and T. Pock (2014)**, "iPiano: Inertial Proximal Algorithm for Nonconvex Optimization," *SIAM Journal on Imaging Sciences* **7**(2):1388–1419. DOI: `10.1137/130942954`.
6. **T. Pock and S. Sabach (2016)**, "Inertial Proximal Alternating Linearized Minimization (iPALM) for Nonconvex and Nonsmooth Problems," *SIAM Journal on Imaging Sciences* **9**(4):1756–1787. DOI: `10.1137/16M1064064`; `arXiv:1702.02505v1`.
7. **P. R. Johnstone and P. Moulin (2017)**, "Local and Global Convergence of an Inertial Version of Forward-Backward Splitting," `arXiv:1502.02281v5`.
8. **J. Maulén, I. Fierro, and J. Peypouquet (2024)**, "Inertial Krasnoselskii–Mann Iterations," *Set-Valued and Variational Analysis* **32**:10; `arXiv:2210.03791v4`.
9. **Y. Malitsky (2015)**, "Projected Reflected Gradient Methods for Monotone Variational Inequalities," *SIAM Journal on Optimization* **25**(1):502–520. DOI: `10.1137/14097238X`.
10. **V. Cevher and B. C. Vũ (2021)**, "A Reflected Forward-Backward Splitting Method for Monotone Inclusions Involving Lipschitzian Operators," *Set-Valued and Variational Analysis* **29**(1):163–174. DOI: `10.1007/s11228-020-00542-4`.
