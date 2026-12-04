# Breaking the Unit-Product Barrier for Standard PD3O: One-Parameter Lifted Lyapunov Theory, Ergodic Primal–Dual Gap Rates, PD3O–PDDY Linear Isospectrality, and Exact 1D / 2D-Convex / 2D-Monotone Step-Size Frontiers

## 1. Problem Formulation, Pedigree, and Summary of Main Results

Let $\mathcal{H}$ and $\mathcal{G}$ be real Hilbert spaces with inner products $\langle \cdot, \cdot \rangle$ and induced norms $\|\cdot\|$, and let $A : \mathcal{H} \to \mathcal{G}$ be a bounded linear operator with operator norm $\|A\| \ge 0$ and adjoint $A^\top : \mathcal{G} \to \mathcal{H}$. We study the **Primal–Dual Three-Operator (PD3O)** splitting algorithm introduced by **Ming Yan** (*J. Sci. Comput.* **76**(3):1698–1717, 2018; DOI `10.1007/s10915-018-0680-3`, `arXiv:1611.09805v4`; 169 live OpenAlex citations) together with its primal–dual companion **PDDY / AFBA** (**Latafat & Patrinos**, *Comput. Optim. Appl.* **68**(1):57–93, 2017, DOI `10.1007/s10589-017-9909-6`, 153 OpenAlex citations; **Salim, Condat, Mishchenko & Richtárik**, *J. Optim. Theory Appl.* **195**(1):102–130, 2022, DOI `10.1007/s10957-022-02061-8`, 55 OpenAlex citations).

We analyze two nested problem classes:

1. **General three-operator monotone inclusions:** Find $(x^\star, s^\star) \in \mathcal{H} \times \mathcal{G}$ solving
   $$0 \in A_g(x^\star) + C(x^\star) + A^\top s^\star, \qquad 0 \in A_h(s^\star) - A x^\star, \tag{MI}$$
   where $A_g : \mathcal{H} \rightrightarrows \mathcal{H}$ and $A_h : \mathcal{G} \rightrightarrows \mathcal{G}$ are maximally monotone operators (denoted $A_g \in \mathcal{M}_0(\mathcal{H})$, $A_h \in \mathcal{M}_0(\mathcal{G})$), and $C : \mathcal{H} \to \mathcal{H}$ is $L^{-1}$-cocoercive ($L > 0$, denoted $C \in \mathcal{C}_{1/L}(\mathcal{H})$), i.e.,
   $$\langle C x - C y,\, x - y \rangle \ge \frac{1}{L}\|C x - C y\|^2 \qquad \forall x, y \in \mathcal{H},$$
   or $C$ is constant ($L = 0$).

2. **Convex composite optimization:**
   $$\min_{x \in \mathcal{H}} \; f(x) + g(x) + h(Ax), \qquad \min_{x \in \mathcal{H}} \max_{s \in \mathcal{G}} \; \mathcal{L}(x, s) := f(x) + g(x) + \langle A x, s \rangle - h^*(s), \tag{OPT}$$
   where $f : \mathcal{H} \to \mathbb{R}$ is convex and differentiable with $L$-Lipschitz continuous gradient ($L \ge 0$, so $\nabla f \in \mathcal{C}_{1/L}(\mathcal{H})$ when $L > 0$ by Baillon–Haddad), $g : \mathcal{H} \to (-\infty, +\infty]$ and $h : \mathcal{G} \to (-\infty, +\infty]$ are proper, closed, and convex, and $h^*$ is the Fenchel conjugate of $h$. Setting $A_g = \partial g$, $A_h = \partial h^*$, and $C = \nabla f$ reduces (MI) to the Karush–Kuhn–Tucker (KKT) saddle-point conditions
   $$-\nabla f(x^\star) - A^\top s^\star \in \partial g(x^\star), \qquad A x^\star \in \partial h^*(s^\star). \tag{KKT}$$

Throughout, assume the solution set $Z \subset \mathcal{H} \times \mathcal{G}$ of (MI) (resp. (KKT)) is nonempty. Given step sizes $\tau > 0$ and $\eta > 0$, define the two dimensionless parameters
$$\alpha := \frac{\tau L}{2} \ge 0, \qquad \beta := \tau \eta \|A\|^2 \ge 0.$$

Given an arbitrary initialization $(z_0, s_0) \in \mathcal{H} \times \mathcal{G}$, the **standard PD3O** iteration (Yan, 2018, Algorithm 1; Dai & Yan, 2026, §2.2) generates $(x_k, s_{k+1}, z_{k+1})$ for $k = 0, 1, 2, \dots$ via
$$\begin{aligned}
x_k &= J_{\tau A_g}(z_k), \\
s_{k+1} &= J_{\eta A_h}\!\Bigl(s_k + \eta A\bigl(2x_k - z_k - \tau C(x_k) - \tau A^\top s_k\bigr)\Bigr), \\
z_{k+1} &= x_k - \tau C(x_k) - \tau A^\top s_{k+1},
\end{aligned} \tag{PD3O}$$
where $J_{\gamma T} := (I + \gamma T)^{-1}$ denotes the resolvent (which reduces to $\operatorname{prox}_{\tau g}$ and $\operatorname{prox}_{\eta h^*}$ under (OPT)). For comparison, the **PDDY / AFBA** iteration (Latafat & Patrinos, 2017; Salim et al., 2022; Yan & Li, 2024; Dai & Yan, 2026) updates
$$\begin{aligned}
s_{k+1} &= J_{\eta A_h}(s_k + \eta A y_k), \\
\tilde{x}_{k+1} &= y_k - \tau A^\top (s_{k+1} - s_k), \\
y_{k+1} &= J_{\tau A_g}\!\bigl(\tilde{x}_{k+1} - \tau A^\top s_{k+1} - \tau C(\tilde{x}_{k+1})\bigr).
\end{aligned} \tag{PDDY}$$

### Pedigree and Open Problems Resolved

Special cases of (PD3O) include **Chambolle–Pock PDHG** ($f \equiv 0$, $\alpha = 0$; Chambolle & Pock, *JMIV* **40**:120–145, 2011; 5,402 OpenAlex citations) and **PAPC / PDFP$^2$O** ($g \equiv 0$; Loris & Verhoeven, *Inverse Problems* **27**(12):125007, 2011, 152 citations; Chen, Huang & Zhang, *Inverse Problems* **29**(2):025011, 2013, 266 citations). The evolution of step-size convergence conditions across this family left two explicit open problems:

1. **PAPC / PDFP$^2$O ($g \equiv 0$):** Li & Yan (*Adv. Comput. Math.* **47**(1):9, 2021, DOI `10.1007/s10444-020-09840-9`, 34 citations) proved convergence on the full rectangle $\alpha < 1,\; \beta < \frac{4}{3}$ (and Dai & Yan, `arXiv:2606.21482v1`, 2026, established $O(1/K)$ ergodic gap rates on the same rectangle), recovering the sharp $\beta < \frac{4}{3}$ ceiling for Chambolle–Pock PDHG at $\alpha = 0$ (see also Jiang, Liang & Shen, `arXiv:2301.02984`, 2023).
2. **PDDY / AFBA (general three-function):** Yan & Li (*J. Sci. Comput.* **99**(3):74, 2024, DOI `10.1007/s10915-024-02537-x`, `arXiv:2201.00139v1`, 25 citations, Theorem 3.1) proved convergence of the base PDDY/AFBA algorithm on
   $$\alpha < 1, \qquad \beta < \beta_{\mathrm{YL24}}(\alpha) := \frac{4 - 2\alpha}{3 - \alpha} \quad \left(\text{area } 2 - 2\ln\frac{3}{2} \approx 1.1891\right),$$
   explicitly stating in §5 (*Conclusions*): *"However, how to relax the condition further for the base algorithm is still an open problem."* Subsequently, Dai & Yan (`arXiv:2606.21482v1`, June/August 2026, Table 1) improved the PDDY/AFBA convergence and $O(1/K)$ ergodic gap condition to
   $$\alpha < 1, \qquad \beta < \beta_{\mathrm{DY26}}(\alpha) := \frac{4\alpha - 3 + \sqrt{9 - 8\alpha}}{2\alpha} \quad \left(\beta_{\mathrm{DY26}}(0^+) = \tfrac{4}{3},\; \beta_{\mathrm{DY26}}(1) = 1,\; \text{area } \approx 1.2164\right),$$
   which still stays strictly below $\frac{4}{3}$ for every $\alpha > 0$.
3. **Standard PD3O (general three-function):** Since Yan (2018), all convergence proofs — including O'Connor & Vandenberghe's (2020) Davis–Yin lifting and Dai & Yan's (June/August 2026, `arXiv:2606.21482v1`, Theorem 4.1 / Table 1) unhalved ergodic gap analysis — remained locked at $\alpha < 1,\; \beta \le 1$, because the standard PD3O metric $H = I - \tau\eta A A^\top$ becomes indefinite for $\beta > 1$. In Section 6 of `arXiv:2606.21482v1`, Dai & Yan gave a single 2D counterexample at $(\alpha, \beta) = (\frac{39}{40}, \frac{13}{10})$ refuting the full PAPC rectangle $(0, 1) \times (0, \frac{4}{3})$, and in Section 7 (*Conclusion*) explicitly posed the open problem:
   > *"An interesting open direction is whether standard PD3O admits a relaxed product condition beyond $\tau\eta\|A\|^2 \le 1$ under a lifted Lyapunov involving both primal and dual history terms. Such a result would require a different argument from the proof used here."*

### Summary of Main Contributions (Theorems 1–5)

Define three $C^1$-smooth piecewise-algebraic step-size curves on $\alpha \in [0, 1)$:
$$\beta_{\mathrm{PD3O}}(\alpha) := \begin{cases} \dfrac{4}{3}, & 0 \le \alpha \le \dfrac{2}{3}, \\[8pt] \dfrac{\alpha^2}{3\alpha^2 - 3\alpha + 1}, & \dfrac{2}{3} \le \alpha < 1, \end{cases} \qquad
\beta_{\mathrm{mon}}^{\mathrm{ceil}}(\alpha) := \min\!\left(\frac{4}{3},\; \frac{1}{\alpha}\right), \qquad
\beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) := \begin{cases} \dfrac{4}{3}, & 0 \le \alpha \le \dfrac{3}{4}, \\[8pt] \dfrac{1 + 4\sqrt{1 - \alpha}}{\bigl(1 + \sqrt{1 - \alpha}\bigr)^2}, & \dfrac{3}{4} \le \alpha < 1. \end{cases}$$

1. **Theorem 1 (Breaking $\beta \le 1$ for Standard PD3O — One-Parameter Primal-History Lifted Lyapunov & Weak Hilbert-Space Convergence):** For **every** $\alpha \in [0, 1)$ and $\beta \in [0, \beta_{\mathrm{PD3O}}(\alpha))$, in arbitrary real Hilbert spaces $\mathcal{H}, \mathcal{G}$ and for arbitrary $(A_g, A_h, C) \in \mathcal{M}_0(\mathcal{H}) \times \mathcal{M}_0(\mathcal{G}) \times \mathcal{C}_{1/L}(\mathcal{H})$ (including degenerate cases $L = 0$ and $A = 0$) from any arbitrary initialization $(z_0, s_0)$, standard (PD3O) converges weakly $(x_k, s_k) \rightharpoonup (x^\star, s^\star) \in Z$ with explicit $O(1/K)$ best-iterate squared fixed-point residual decay. The proof rests on a **one-parameter primal-history-lifted Lyapunov** $V_k(\gamma)$ requiring **zero dual history** ($s_{k-1}, q_h^k$ are unnecessary), certified by two exact 4-square rational Hilbert-space identities and an exact **Opial saddle-point positivity identity**. Remarkably:
   - $\beta_{\mathrm{PD3O}}(\alpha) > 1$ for every $\alpha \in [0, 1)$ (answering Dai & Yan 2026 §7 affirmatively);
   - $\beta_{\mathrm{PD3O}}(\alpha) = \frac{4}{3}$ is **exact and sharp** across the entire two-thirds interval $\alpha \in [0, \frac{2}{3}]$ ($\tau \le \frac{4}{3L}$);
   - $\beta_{\mathrm{PD3O}}(\alpha) > \beta_{\mathrm{DY26}}(\alpha) > \beta_{\mathrm{YL24}}(\alpha)$ at **every** $\alpha \in (0, 1)$, strictly dominating both Yan & Li (2024)'s and Dai & Yan (2026)'s PDDY/AFBA regions everywhere;
   - The certified area on $[0, 1) \times (0, \infty)$ increases from $1.0000$ (Yan, 2018), $\approx 1.1891$ (Yan & Li, 2024), and $\approx 1.2164$ (Dai & Yan, 2026, PDDY/AFBA) to $\approx 1.2839$, capturing **98.67%** of the excess area above $\beta = 1$ under the necessary monotone-inclusion upper bound $\min(\frac{4}{3}, \frac{1}{\alpha})$ (area $1 + \ln(4/3) \approx 1.2877$).

2. **Theorem 2 ($O(1/K)$ Ergodic Primal–Dual Gap Rate on the Entire Enlarged PD3O Region):** Under (OPT), for every $\alpha \in [0, 1)$ and $\beta \in [0, \beta_{\mathrm{PD3O}}(\alpha))$, the ergodic iterates $(\bar{x}_K, \bar{s}_K) := \frac{1}{K}\sum_{k=1}^K (x_k, s_{k+1})$ satisfy $\mathcal{L}(\bar{x}_K, s) - \mathcal{L}(x, \bar{s}_K) \le C(x, s)/K$ for every fixed test pair $(x, s) \in \mathcal{H} \times \mathcal{G}$ and all $K \ge 1$ (with an explicit closed-form constant $C(x, s)$), extending Dai & Yan (2026, Theorem 4.1 / Table 1) from $\beta \le 1$ to $\beta < \beta_{\mathrm{PD3O}}(\alpha)$.

3. **Theorem 3 (Exact Inverse-Free PD3O–PDDY/AFBA Linear Factorization & Universal Isospectrality):** For arbitrary dimensions $n, m \ge 1$, arbitrary matrices $J_G \in \mathbb{R}^{n\times n}$, $J_H \in \mathbb{R}^{m\times m}$, $Q \in \mathbb{R}^{n\times n}$, $A \in \mathbb{R}^{m\times n}$ (including singular orthogonal projections and non-symmetric operators), and arbitrary $\tau, \eta > 0$, there exist explicit inverse-free block matrices $U, W$ satisfying
   $$U W = M_{\mathrm{PD3O}}(J_G^\top, J_H^\top, Q^\top, A), \qquad W U = M_{\mathrm{PDDY}}(J_G, J_H, Q, A)^\top.$$
   By Sylvester's determinant identity, PD3O and PDDY/AFBA have **identical characteristic polynomials and eigenvalues** on every linear convex problem ($J_G^\top = J_G, J_H^\top = J_H, Q^\top = Q$) and on every 2D skew-monotone + scalar-quadratic problem.

4. **Theorem 4 (Exact 1D Convex Stability Rectangle & Exact $C^1$-Smooth 2D Convex Subspace Frontier):**
   - **(a) 1D Exactness:** On $\mathcal{H} = \mathcal{G} = \mathbb{R}$, both PD3O and PDDY/AFBA are stable (strictly contractive whenever the KKT solution is unique, and diagonalizable with eigenvalue $+1$ only on degenerate zero-operator boundaries) across the **entire PAPC rectangle** $\alpha \in [0, 1),\; \beta \in [0, \frac{4}{3})$, and diverge exponentially for every $\beta > \frac{4}{3}$ (exact period-2 orbit at $\beta = \frac{4}{3}$).
   - **(b) 2D Convex Subspace Frontier:** Over the 2D subspace-projection + rank-1 quadratic family $f(x) = \alpha x_1^2$, $g = \iota_{\operatorname{span}\{u\}}$, $h^* = \iota_{\operatorname{span}\{v\}}$, $A = I_2$, $\beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$ is the **exact necessary and sufficient** stability frontier for both PD3O and PDDY/AFBA: strictly stable for $\beta < \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$ (whenever $u \cdot v \neq 0$), exact $-1$ eigenvalue at $\beta = \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$, and exponential divergence ($\lambda_{\min} < -1$) for every $\beta > \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$, witnessed by explicit rational Pythagorean pairs $(u, v) \in \mathbb{Q}^2 \times \mathbb{Q}^2$. Its area is $7 - 14\ln(3/2) \approx 1.3235$, sharpening Dai & Yan (2026, §6)'s single point $(\frac{39}{40}, \frac{13}{10})$ into the complete all-$\alpha$ 2D frontier.

5. **Theorem 5 (Necessary Monotone-Inclusion Upper Bound $\min(\frac{4}{3}, \frac{1}{\alpha})$, Third-Order Contact, and Monotone-vs-Convex Separation):** For every $\alpha \in (\frac{3}{4}, 1)$ and $\beta > \frac{1}{\alpha}$, the 2D maximally monotone inclusion $A_g = \delta^{-1} J$, $A_h = -(2\alpha - 1)\delta J$, $C = \nabla f = 2\alpha I_2$ (a real symmetric convex quadratic!), $A = I_2$ has unique solution $(0, 0)$ and an exact cleared degree-8 complex Schur–Cohn polynomial
   $$P_{\mathrm{SC}}(\alpha, \beta; t) = t\Bigl(-4\alpha\beta(\alpha\beta - 1) + \sum_{j=2}^8 c_j(\alpha, \beta)\, t^{j-1}\Bigr), \qquad t := \delta^2,$$
   yielding exponential divergence for both PD3O and PDDY/AFBA at all sufficiently small rational $\delta > 0$. This proves:
   - **Third-order asymptotic contact** of Theorem 1 with the monotone-inclusion ceiling as $\alpha \to 1^-$:
     $$\frac{1}{\alpha} - \beta_{\mathrm{PD3O}}(\alpha) = \frac{(1 - \alpha)^3}{\alpha(3\alpha^2 - 3\alpha + 1)} = O\bigl((1 - \alpha)^3\bigr).$$
   - **Strict separation** between general monotone inclusions and 2D convex subspaces on $(\frac{3}{4}, 1)$:
     $$\beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) - \frac{1}{\alpha} = \frac{2\sqrt{1-\alpha}\bigl(1 - 2\sqrt{1-\alpha}\bigr)}{\alpha\bigl(1 + \sqrt{1-\alpha}\bigr)} > 0.$$
   - **Sub-$\frac{4}{3}$ non-symmetric cocoercive witness at $\alpha = \frac{3}{4}$:** At $(\alpha, \beta) = (\frac{3}{4}, \frac{53}{40})$ ($\beta = 1.325 < \frac{4}{3}$), the explicit rational 2D inclusion $A_g = -\frac{1}{2} J$, $A_h = \frac{1}{3} J$, $C = \frac{3}{4}(I_2 - J) \in \mathcal{C}_{2/3}(\mathbb{R}^2)$, $A = I_2$ has unique solution $(0, 0)$ and diverges exponentially for both PD3O and PDDY/AFBA.

---

## 2. Theorem 1: One-Parameter Primal-History Lifted Lyapunov and Weak Convergence of Standard PD3O

### 2.1 Exact Subgradient / Operator Identities

Fix any solution $(x^\star, s^\star) \in Z$ of (MI), and let $q_g^\star := -C(x^\star) - A^\top s^\star \in A_g(x^\star)$, $q_h^\star := A x^\star \in A_h(s^\star)$, and $z^\star := x^\star - \tau C(x^\star) - \tau A^\top s^\star = x^\star + \tau q_g^\star$.

For any arbitrary initialization $(z_0, s_0) \in \mathcal{H} \times \mathcal{G}$ and every $k \ge 0$, the resolvent definitions in (PD3O) define the exact operator selections
$$q_g^k := \frac{1}{\tau}(z_k - x_k) \in A_g(x_k), \qquad q_h^{k+1} := \frac{1}{\eta}(s_k - s_{k+1}) + A\bigl(2x_k - z_k - \tau C(x_k) - \tau A^\top s_k\bigr) \in A_h(s_{k+1}).$$
Notice that $q_g^0 \in A_g(x_0)$ is automatically well-defined from $x_0 = J_{\tau A_g}(z_0)$ without any special initialization condition. Using $z_{k+1} = x_k - \tau C(x_k) - \tau A^\top s_{k+1}$ for every $k \ge 0$, we obtain the two fundamental residual identities:
$$\begin{aligned}
\text{(P)} \qquad & q_g^k + C(x_k) + A^\top s_{k+1} = \frac{1}{\tau}(z_k - z_{k+1}), \\
\text{(D)} \qquad & q_h^{k+1} - A x_k = -A(z_k - z_{k+1}) + \frac{1}{\eta}(I - \tau\eta A A^\top)(s_k - s_{k+1}).
\end{aligned}$$
Moreover, for every $k \ge 1$, substituting $z_k = x_{k-1} - \tau C(x_{k-1}) - \tau A^\top s_k$ into the argument of $A(\cdot)$ in $q_h^{k+1}$ gives
$$w_k := 2x_k - z_k - \tau C(x_k) - \tau A^\top s_k = 2x_k - x_{k-1} + \tau C(x_{k-1}) - \tau C(x_k),$$
so that $q_h^{k+1} = \frac{1}{\eta}(s_k - s_{k+1}) + A w_k$ and $q_g^k = \frac{1}{\tau}\bigl(x_{k-1} - x_k - \tau C(x_{k-1}) - \tau A^\top s_k\bigr)$.

For brevity, introduce the shifted variables (all zero at $(x^\star, s^\star)$) for $k \ge 0$:
$$\Delta x_k := x_k - x^\star, \quad \Delta s_k := s_k - s^\star, \quad \Delta z_k := z_k - z^\star, \quad \Delta q_g^k := q_g^k - q_g^\star, \quad \Delta q_h^{k+1} := q_h^{k+1} - q_h^\star,$$
$$\Delta C_k := C(x_k) - C(x^\star), \qquad u_k := A^\top \Delta s_k.$$
Note that for every $k \ge 1$:
$$\Delta z_k = \Delta x_{k-1} - \tau \Delta C_{k-1} - \tau u_k, \qquad \tau \Delta q_g^k = \Delta z_k - \Delta x_k, \qquad \Delta z_k - \Delta z_{k+1} = \tau(\Delta q_g^k + \Delta C_k + u_{k+1}).$$

### 2.2 The One-Parameter Lifted Lyapunov Functional and Exact 4-Square Identities

For any parameter $\gamma > 0$, define the **primal-history-lifted Lyapunov functional** for all $k \ge 1$:
$$V_k(\gamma) := \|\Delta z_k\|^2 + \frac{\tau}{\eta}\|\Delta s_k\|^2 - \tau^2\|u_k\|^2 + \gamma \tau^2\Bigl(\|\Delta q_g^{k-1} + u_k\|^2 + \|\Delta C_{k-1}\|^2\Bigr). \tag{1}$$
Observe that $V_k(\gamma)$ augments Yan's (2018) energy $V_k^{\mathrm{Yan}} := \|\Delta z_k\|^2 + \frac{\tau}{\eta}\|\Delta s_k\|^2 - \tau^2\|u_k\|^2$ by only **one scalar parameter $\gamma > 0$** multiplying the primal history terms $\|\Delta q_g^{k-1} + u_k\|^2 + \|\Delta C_{k-1}\|^2$ (equivalently $\|\frac{1}{\tau}(\Delta z_{k-1} - \Delta z_k) - \Delta C_{k-1}\|^2 + \|\Delta C_{k-1}\|^2$), with **zero dual history** ($s_{k-1}$ and $q_h^k$ do not appear).

#### Lemma 1 (Exact 4-Square Positivity & Coercivity Identity)
*For every $\gamma > 0$, every $\tau, \eta > 0$, and every $k \ge 1$, the following exact Hilbert-space identity holds:*
$$\begin{aligned}
V_k(\gamma) \;=\;& \left\|\Delta z_k - \frac{\gamma\tau}{1 + \gamma}\Delta q_g^{k-1}\right\|^2
+ \frac{2\gamma\tau}{1 + \gamma}\langle \Delta q_g^{k-1},\; \Delta x_{k-1} \rangle \\
&+ \gamma\tau^2\left\|\Delta C_{k-1} - \frac{1}{1 + \gamma}\Delta q_g^{k-1}\right\|^2
+ \frac{\gamma^2\tau^2}{1 + \gamma}\|\Delta q_g^{k-1} + u_k\|^2 \\
&+ \frac{\tau}{\eta}\|\Delta s_k\|^2 - \frac{\tau^2}{1 + \gamma}\|u_k\|^2.
\end{aligned} \tag{2}$$

*Proof.* Set $\mu_1 := \frac{\gamma}{1 + \gamma} \in (0, 1)$, so $1 - \mu_1 = \frac{1}{1+\gamma}$ and $\gamma - \mu_1 = \frac{\gamma^2}{1+\gamma}$. Expand the first square using $\Delta z_k = \Delta x_{k-1} - \tau\Delta C_{k-1} - \tau u_k$:
$$\begin{aligned}
\|\Delta z_k - \mu_1 \tau \Delta q_g^{k-1}\|^2
&= \|\Delta z_k\|^2 - 2\mu_1\tau\langle \Delta q_g^{k-1}, \Delta x_{k-1}\rangle + 2\mu_1\tau^2\langle \Delta q_g^{k-1}, \Delta C_{k-1}\rangle \\
&\quad + 2\mu_1\tau^2\langle \Delta q_g^{k-1}, u_k\rangle + \mu_1^2\tau^2\|\Delta q_g^{k-1}\|^2.
\end{aligned}$$
Adding $\frac{2\gamma\tau}{1+\gamma}\langle \Delta q_g^{k-1}, \Delta x_{k-1}\rangle = 2\mu_1\tau\langle \Delta q_g^{k-1}, \Delta x_{k-1}\rangle$ cancels the $\langle \Delta q_g^{k-1}, \Delta x_{k-1}\rangle$ term identically. Expanding the third and fourth terms of (2) gives:
- Coefficient of $\tau^2\|\Delta C_{k-1}\|^2$: $\gamma$.
- Coefficient of $\tau^2\langle \Delta q_g^{k-1}, \Delta C_{k-1}\rangle$: $2\mu_1 - \frac{2\gamma}{1+\gamma} = 0$.
- Coefficient of $\tau^2\langle \Delta q_g^{k-1}, u_k\rangle$: $2\mu_1 + \frac{2\gamma^2}{1+\gamma} = \frac{2\gamma(1+\gamma)}{1+\gamma} = 2\gamma$.
- Coefficient of $\tau^2\|\Delta q_g^{k-1}\|^2$: $\mu_1^2 + \frac{\gamma}{(1+\gamma)^2} + \frac{\gamma^2}{1+\gamma} = \frac{\gamma^2 + \gamma + \gamma^2(1+\gamma)}{(1+\gamma)^2} = \frac{\gamma(1+\gamma)^2}{(1+\gamma)^2} = \gamma$.
- Coefficient of $\tau^2\|u_k\|^2$: $\frac{\gamma^2}{1+\gamma} - \frac{1}{1+\gamma} = \gamma - 1$.

Collecting all terms yields $\|\Delta z_k\|^2 + \frac{\tau}{\eta}\|\Delta s_k\|^2 - \tau^2\|u_k\|^2 + \gamma\tau^2(\|\Delta q_g^{k-1} + u_k\|^2 + \|\Delta C_{k-1}\|^2) = V_k(\gamma)$. $\square$

In particular, since $\langle \Delta q_g^{k-1}, \Delta x_{k-1} \rangle \ge 0$ by monotonicity of $A_g$ and $\|u_k\|^2 = \|A^\top \Delta s_k\|^2 \le \|A\|^2\|\Delta s_k\|^2$, the last line of (2) satisfies
$$\frac{\tau}{\eta}\|\Delta s_k\|^2 - \frac{\tau^2}{1 + \gamma}\|u_k\|^2 \ge \frac{\tau}{\eta}\left(1 - \frac{\beta}{1 + \gamma}\right)\|\Delta s_k\|^2. \tag{3}$$
Hence whenever $\beta < 1 + \gamma$, $V_k(\gamma) \ge 0$ and $V_k(\gamma)$ is explicitly **coercive** in all four shifted variables $(\Delta s_k, \Delta q_g^{k-1}, \Delta C_{k-1}, \Delta z_k)$:
1. $\|\Delta s_k\|^2 \le \frac{\eta}{\tau}\bigl(1 - \frac{\beta}{1+\gamma}\bigr)^{-1} V_k(\gamma)$ (and $\|u_k\| \le \|A\|\|\Delta s_k\|$);
2. $\|\Delta q_g^{k-1} + u_k\|^2 \le \frac{1+\gamma}{\gamma^2\tau^2} V_k(\gamma) \implies \|\Delta q_g^{k-1}\|$ is bounded;
3. $\|\Delta C_{k-1} - \frac{1}{1+\gamma}\Delta q_g^{k-1}\|^2 \le \frac{1}{\gamma\tau^2} V_k(\gamma) \implies \|\Delta C_{k-1}\|$ is bounded;
4. $\|\Delta z_k - \frac{\gamma\tau}{1+\gamma}\Delta q_g^{k-1}\|^2 \le V_k(\gamma) \implies \|\Delta z_k\|$ is bounded.

#### Lemma 2 (Exact 4-Square One-Step Descent Identity)
*For every $\gamma > 0$, every $\tau, \eta > 0$, and every $k \ge 1$, the following exact Hilbert-space identity holds:*
$$\begin{aligned}
V_k(\gamma) - V_{k+1}(\gamma) \;=\;&
2\tau\langle \Delta q_g^k,\; \Delta x_k \rangle
+ 2\tau\langle \Delta q_h^{k+1},\; \Delta s_{k+1} \rangle
+ 2\gamma\tau\langle q_g^k - q_g^{k-1},\; x_k - x_{k-1} \rangle \\
&+ 2\tau\langle \Delta C_k,\; \Delta x_k \rangle - (1 + \gamma)\tau^2\|\Delta C_k\|^2 \\
&+ \gamma\tau^2\bigl\|(q_g^{k-1} - q_g^k) - \Delta C_{k-1}\bigr\|^2 \\
&+ \tau^2\bigl\|(\Delta q_g^k + u_{k+1}) + \gamma(u_k - u_{k+1})\bigr\|^2 \\
&+ \frac{\tau}{\eta}\|s_k - s_{k+1}\|^2 - (1 - \gamma + \gamma^2)\tau^2\|u_k - u_{k+1}\|^2.
\end{aligned} \tag{4}$$

*Proof.* We compute the base Yan (2018) difference and the $\gamma$-lifted difference separately.

*Step 1 (Base difference).* From (P) and (D) shifted by the solution $(x^\star, s^\star)$:
$$\Delta q_g^k + \Delta C_k + u_{k+1} = \frac{1}{\tau}(\Delta z_k - \Delta z_{k+1}), \qquad \Delta q_h^{k+1} - A\Delta x_k = -A(\Delta z_k - \Delta z_{k+1}) + \frac{1}{\eta}(I - \tau\eta A A^\top)(s_k - s_{k+1}).$$
Taking $2\tau\langle \text{(P)},\; \Delta x_k \rangle + 2\tau\langle \text{(D)},\; \Delta s_{k+1} \rangle$ cancels $\pm 2\tau\langle u_{k+1}, \Delta x_k \rangle$ and yields:
$$2\tau\langle \Delta q_g^k, \Delta x_k \rangle + 2\tau\langle \Delta C_k, \Delta x_k \rangle + 2\tau\langle \Delta q_h^{k+1}, \Delta s_{k+1} \rangle = 2\langle \Delta z_k - \Delta z_{k+1},\; \Delta x_k - \tau u_{k+1} \rangle + \frac{2\tau}{\eta}\langle s_k - s_{k+1}, \Delta s_{k+1} \rangle - 2\tau^2\langle u_k - u_{k+1}, u_{k+1} \rangle.$$
Substituting $\Delta x_k - \tau u_{k+1} = \Delta z_{k+1} + \tau \Delta C_k$ and applying $2\langle a - b, b \rangle = \|a\|^2 - \|b\|^2 - \|a - b\|^2$ to $(\Delta z_k, \Delta z_{k+1})$, $(\Delta s_k, \Delta s_{k+1})$, and $(u_k, u_{k+1})$ gives:
$$\begin{aligned}
V_k^{\mathrm{Yan}} - V_{k+1}^{\mathrm{Yan}}
&= 2\tau\langle \Delta q_g^k, \Delta x_k \rangle + 2\tau\langle \Delta q_h^{k+1}, \Delta s_{k+1} \rangle + 2\tau\langle \Delta C_k, \Delta x_k \rangle \\
&\quad + \|\Delta z_k - \Delta z_{k+1}\|^2 - 2\tau\langle \Delta z_k - \Delta z_{k+1}, \Delta C_k \rangle + \frac{\tau}{\eta}\|s_k - s_{k+1}\|^2 - \tau^2\|u_k - u_{k+1}\|^2.
\end{aligned}$$
Since $\Delta z_k - \Delta z_{k+1} - \tau\Delta C_k = \tau(\Delta q_g^k + u_{k+1})$, completing the square $\|\Delta z_k - \Delta z_{k+1}\|^2 - 2\tau\langle \Delta z_k - \Delta z_{k+1}, \Delta C_k \rangle = \tau^2\|\Delta q_g^k + u_{k+1}\|^2 - \tau^2\|\Delta C_k\|^2$ gives the exact base identity:
$$\begin{aligned}
V_k^{\mathrm{Yan}} - V_{k+1}^{\mathrm{Yan}}
&= 2\tau\langle \Delta q_g^k, \Delta x_k \rangle + 2\tau\langle \Delta q_h^{k+1}, \Delta s_{k+1} \rangle + 2\tau\langle \Delta C_k, \Delta x_k \rangle - \tau^2\|\Delta C_k\|^2 \\
&\quad + \tau^2\|\Delta q_g^k + u_{k+1}\|^2 + \frac{\tau}{\eta}\|s_k - s_{k+1}\|^2 - \tau^2\|u_k - u_{k+1}\|^2.
\end{aligned} \tag{5}$$

*Step 2 (Primal-history lifted difference).* From $\Delta z_k = \Delta x_{k-1} - \tau\Delta C_{k-1} - \tau u_k$ and $\tau \Delta q_g^k = \Delta z_k - \Delta x_k$, we have the exact displacement identity
$$x_{k-1} - x_k = \Delta x_{k-1} - \Delta x_k = \tau\bigl(\Delta q_g^k + \Delta C_{k-1} + u_k\bigr).$$
Therefore,
$$2\gamma\tau\langle q_g^k - q_g^{k-1},\; x_k - x_{k-1} \rangle = 2\gamma\tau^2\bigl\langle \Delta q_g^{k-1} - \Delta q_g^k,\; \Delta q_g^k + \Delta C_{k-1} + u_k \bigr\rangle.$$
Define the shorthand $a := \Delta q_g^{k-1}$, $b := \Delta q_g^k$, $c := \Delta C_{k-1}$, $d := u_k - u_{k+1}$, and $p := b + u_{k+1} = \Delta q_g^k + u_{k+1}$, so $a + u_k = (a - b) + p + d$ and $b + c + u_k = c + p + d$. Compute the $\gamma\tau^2$-scaled increment minus the monotonicity term:
$$\begin{aligned}
&\|a + u_k\|^2 - \|b + u_{k+1}\|^2 + \|c\|^2 - 2\langle a - b,\; b + c + u_k \rangle \\
&= \|(a - b) + (p + d)\|^2 - \|p\|^2 + \|c\|^2 - 2\langle a - b,\; c + (p + d) \rangle \\
&= \|a - b\|^2 + \|p + d\|^2 - \|p\|^2 + \|c\|^2 - 2\langle a - b,\; c \rangle \\
&= \|(a - b) - c\|^2 + 2\langle p, d \rangle + \|d\|^2.
\end{aligned}$$
Multiplying by $\gamma\tau^2$ and subtracting $\gamma\tau^2\|\Delta C_k\|^2$ (for the $-\gamma\tau^2\|\Delta C_k\|^2$ term of $-V_{k+1}(\gamma)$), then adding to (5), combines the $(p, d)$ terms as
$$\tau^2\|p\|^2 + \gamma\tau^2\bigl(2\langle p, d\rangle + \|d\|^2\bigr) - \tau^2\|d\|^2 = \tau^2\|p + \gamma d\|^2 - (1 - \gamma + \gamma^2)\tau^2\|d\|^2.$$
This yields (4) identically. $\square$

### 2.3 Statement and Proof of Theorem 1

#### Theorem 1 (Global Weak Convergence & $O(1/K)$ Residual Decay of Standard PD3O Beyond $\beta = 1$)
*Assume $Z \neq \varnothing$, $\tau > 0$, $\eta > 0$, $\alpha = \frac{\tau L}{2} \in [0, 1)$, and*
$$\beta = \tau\eta\|A\|^2 < \beta_{\mathrm{PD3O}}(\alpha) := \begin{cases} \dfrac{4}{3}, & 0 \le \alpha \le \dfrac{2}{3}, \\[8pt] \dfrac{\alpha^2}{3\alpha^2 - 3\alpha + 1}, & \dfrac{2}{3} \le \alpha < 1. \end{cases} \tag{6}$$
*Then for every arbitrary initialization $(z_0, s_0) \in \mathcal{H} \times \mathcal{G}$, the sequence generated by (PD3O) satisfies:*
1. *(Explicit parameter choice & strict Lyapunov descent)* *Define $\gamma_{\max}(\alpha) := \frac{1}{2}$ if $\alpha = 0$ and $\gamma_{\max}(\alpha) := \min\!\bigl(\frac{1}{2},\; \frac{1-\alpha}{\alpha}\bigr)$ if $\alpha \in (0, 1)$; define $\gamma_{\min}(\beta) := 0$ if $\beta \le 1$ and $\gamma_{\min}(\beta) := \frac{1 - \sqrt{4/\beta - 3}}{2} \in (0, \frac{1}{2})$ if $\beta \in (1, \frac{4}{3})$. Then $\gamma_{\min}(\beta) < \gamma_{\max}(\alpha)$ (and $\gamma_{\max}(\alpha) > 0$). Choosing any $\gamma \in (\gamma_{\min}(\beta), \gamma_{\max}(\alpha))$ (or $\gamma = \frac{1}{2}$ when $\alpha = 0$), both margins*
   $$\kappa_s := 1 - (1 - \gamma + \gamma^2)\beta > 0, \qquad \kappa_c := \begin{cases} \frac{1-\alpha}{\alpha} - \gamma > 0, & L > 0, \\ 0, & L = 0 \end{cases}$$
   *are strictly positive (with $\kappa_p := 1 - \frac{\beta}{1+\gamma} = \kappa_s + \frac{\gamma^3}{1+\gamma}\beta > \kappa_s > 0$), and for every $k \ge 1$:*
   $$V_k(\gamma) - V_{k+1}(\gamma) \ge \kappa_c \tau^2\|\Delta C_k\|^2 + \tau^2\bigl\|(\Delta q_g^k + u_{k+1}) + \gamma(u_k - u_{k+1})\bigr\|^2 + \frac{\kappa_s \tau}{\eta}\|s_k - s_{k+1}\|^2. \tag{7}$$
2. *(Explicit $O(1/K)$ best-iterate squared fixed-point residual decay)* *The fixed-point residuals satisfy $\sum_{k=1}^\infty (\|z_k - z_{k+1}\|^2 + \|s_k - s_{k+1}\|^2) \le C_{\mathrm{res}}\, V_1(\gamma) < \infty$, and hence*
   $$\min_{1 \le k \le K}\Bigl(\|z_k - z_{k+1}\|^2 + \|s_k - s_{k+1}\|^2\Bigr) \le \frac{C_{\mathrm{res}}\, V_1(\gamma)}{K} \qquad \forall K \ge 1.$$
3. *(Infinite-dimensional Hilbert-space weak convergence)* *There exists $(\bar{x}, \bar{s}) \in Z$ such that $(x_k, s_k) \rightharpoonup (\bar{x}, \bar{s})$ weakly in $\mathcal{H} \times \mathcal{G}$ (and $C(x_k) \to C(\bar{x})$ strongly in $\mathcal{H}$).*
4. *(Strict dominance over Yan 2018, Yan & Li 2024, and Dai & Yan 2026)* *$\beta_{\mathrm{PD3O}}(\alpha)$ is $C^1$-smooth on $[0, 1)$, satisfies $\beta_{\mathrm{PD3O}}(\alpha) > 1$ for all $\alpha \in [0, 1)$, attains the sharp Chambolle–Pock/PAPC ceiling $\frac{4}{3}$ on $[0, \frac{2}{3}]$, and strictly dominates both Dai & Yan (2026)'s PDDY/AFBA bound $\beta_{\mathrm{DY26}}(\alpha) = \frac{4\alpha - 3 + \sqrt{9 - 8\alpha}}{2\alpha}$ and Yan & Li (2024)'s bound $\beta_{\mathrm{YL24}}(\alpha) = \frac{4 - 2\alpha}{3 - \alpha}$ at every $\alpha \in (0, 1)$.*

*Proof.*

**Part 1 (Parameter admissibility and descent (7)).** On $[0, \frac{1}{2}]$, the quadratic $h(\gamma) := 1 - \gamma + \gamma^2 = \frac{3}{4} + (\gamma - \frac{1}{2})^2$ is strictly decreasing from $h(0) = 1$ to $h(\frac{1}{2}) = \frac{3}{4}$. At $\gamma_{\max}(\alpha) = \min(\frac{1}{2}, \frac{1-\alpha}{\alpha})$, we have:
- If $\alpha \in [0, \frac{2}{3}]$, then $\gamma_{\max}(\alpha) = \frac{1}{2}$ and $h(\frac{1}{2}) = \frac{3}{4} = \beta_{\mathrm{PD3O}}(\alpha)^{-1}$.
- If $\alpha \in (\frac{2}{3}, 1)$, then $\gamma_{\max}(\alpha) = \frac{1-\alpha}{\alpha} \in (0, \frac{1}{2})$ and
  $$h\!\left(\frac{1-\alpha}{\alpha}\right) = 1 - \frac{1-\alpha}{\alpha} + \frac{(1-\alpha)^2}{\alpha^2} = \frac{3\alpha^2 - 3\alpha + 1}{\alpha^2} = \beta_{\mathrm{PD3O}}(\alpha)^{-1}.$$
Because $\beta < \beta_{\mathrm{PD3O}}(\alpha)$, we have $h(\gamma_{\max}(\alpha)) < \frac{1}{\beta}$ (if $\beta > 0$) and hence $\gamma_{\min}(\beta) < \gamma_{\max}(\alpha)$. Thus any $\gamma \in (\gamma_{\min}(\beta), \gamma_{\max}(\alpha))$ (or $\gamma = \frac{1}{2}$ when $\alpha = 0$) satisfies $h(\gamma) \beta < 1$, i.e., $\kappa_s = 1 - (1-\gamma+\gamma^2)\beta > 0$, and $\gamma < \frac{1-\alpha}{\alpha}$ when $L > 0$, i.e., $\kappa_c > 0$. Moreover,
$$\kappa_p = 1 - \frac{\beta}{1+\gamma} = 1 - (1 - \gamma + \gamma^2)\beta + \left(1 - \gamma + \gamma^2 - \frac{1}{1+\gamma}\right)\beta = \kappa_s + \frac{\gamma^3}{1+\gamma}\beta > \kappa_s > 0.$$
Now apply Lemma 2. By monotonicity of $A_g$ and $A_h$, the first three terms of (4) are nonnegative. For the $C$-terms:
- If $L > 0$: since $C \in \mathcal{C}_{1/L}(\mathcal{H})$ and $\frac{2\tau}{L} - (1 + \gamma)\tau^2 = \tau^2(\frac{1}{\alpha} - 1 - \gamma) = \kappa_c \tau^2$,
  $$2\tau\langle \Delta C_k, \Delta x_k \rangle - (1+\gamma)\tau^2\|\Delta C_k\|^2 = 2\tau\Bigl(\langle \Delta C_k, \Delta x_k \rangle - \frac{1}{L}\|\Delta C_k\|^2\Bigr) + \kappa_c \tau^2\|\Delta C_k\|^2 \ge \kappa_c \tau^2\|\Delta C_k\|^2.$$
- If $L = 0$: $C$ is constant, so $\Delta C_k \equiv 0$ and the $C$-terms vanish identically.
Finally, since $\|u_k - u_{k+1}\|^2 = \|A^\top(s_k - s_{k+1})\|^2 \le \|A\|^2\|s_k - s_{k+1}\|^2$ and $1 - \gamma + \gamma^2 > 0$,
$$\frac{\tau}{\eta}\|s_k - s_{k+1}\|^2 - (1 - \gamma + \gamma^2)\tau^2\|u_k - u_{k+1}\|^2 \ge \frac{\tau}{\eta}\bigl(1 - (1 - \gamma + \gamma^2)\beta\bigr)\|s_k - s_{k+1}\|^2 = \frac{\kappa_s \tau}{\eta}\|s_k - s_{k+1}\|^2.$$
Dropping the nonnegative term $\gamma\tau^2\|(q_g^{k-1} - q_g^k) - \Delta C_{k-1}\|^2$ gives (7).

**Part 2 (Boundedness and $O(1/K)$ residual decay).** By (7) and Lemma 1 + (3), $0 \le V_{k+1}(\gamma) \le V_k(\gamma) \le V_1(\gamma)$ for all $k \ge 1$. Coercivity of (2)–(3) yields uniform bounds on $(\Delta s_k, \Delta q_g^{k-1}, \Delta C_{k-1}, \Delta z_k)$ and hence on $\Delta x_k = \Delta z_k - \tau \Delta q_g^k$. Summing (7) from $k = 1$ to $K$ gives:
$$\sum_{k=1}^K \frac{\kappa_s\tau}{\eta}\|s_k - s_{k+1}\|^2 \le V_1(\gamma), \qquad
\sum_{k=1}^K \tau^2\bigl\|(\Delta q_g^k + u_{k+1}) + \gamma(u_k - u_{k+1})\bigr\|^2 \le V_1(\gamma),$$
and (when $L > 0$) $\sum_{k=1}^K \kappa_c\tau^2\|\Delta C_k\|^2 \le V_1(\gamma)$ (while $\Delta C_k \equiv 0$ when $L = 0$). Using $\|a + b\|^2 \le 2\|a\|^2 + 2\|b\|^2$ on $\tau(\Delta q_g^k + u_{k+1}) = \tau\bigl((\Delta q_g^k + u_{k+1}) + \gamma(u_k - u_{k+1})\bigr) - \gamma\tau(u_k - u_{k+1})$ and $\|u_k - u_{k+1}\|^2 \le \|A\|^2\|s_k - s_{k+1}\|^2 = \frac{\beta}{\tau\eta}\|s_k - s_{k+1}\|^2$:
$$\sum_{k=1}^K \tau^2\|\Delta q_g^k + u_{k+1}\|^2 \le 2\left(1 + \frac{\gamma^2\beta}{\kappa_s}\right) V_1(\gamma).$$
Since $z_k - z_{k+1} = \tau(\Delta q_g^k + u_{k+1}) + \tau\Delta C_k$, applying $\|a + b\|^2 \le 2\|a\|^2 + 2\|b\|^2$ (or $1$ when $L = 0$) yields
$$\sum_{k=1}^K \|z_k - z_{k+1}\|^2 \le C_z\, V_1(\gamma), \qquad C_z := \begin{cases} 4\bigl(1 + \frac{\gamma^2\beta}{\kappa_s}\bigr) + \frac{2}{\kappa_c}, & L > 0, \\[4pt] 2\bigl(1 + \frac{\gamma^2\beta}{\kappa_s}\bigr), & L = 0. \end{cases}$$
Setting $C_{\mathrm{res}} := C_z + \frac{\eta}{\kappa_s\tau}$ gives $\sum_{k=1}^K (\|z_k - z_{k+1}\|^2 + \|s_k - s_{k+1}\|^2) \le C_{\mathrm{res}} V_1(\gamma)$ for all $K \ge 1$, whence the $O(1/K)$ best-iterate rate follows immediately.

**Part 3 (Weak Hilbert-space convergence via Opial's lemma & Saddle-Point Positivity).** From Part 2, the sequences $(z_k, s_k, x_k)$ are bounded, and strongly:
$$s_k - s_{k+1} \to 0, \qquad z_k - z_{k+1} \to 0, \qquad \Delta C_k \to 0, \qquad \Delta q_g^k + u_{k+1} \to 0.$$
Consequently, from (D), $q_h^{k+1} - A x_k = -A(z_k - z_{k+1}) + \frac{1}{\eta}(I - \tau\eta A A^\top)(s_k - s_{k+1}) \to 0$ strongly.

Let $(\bar{z}, \bar{s}) \in \mathcal{H} \times \mathcal{G}$ be any weak cluster point of $(z_k, s_k)$, say $(z_{k_j}, s_{k_j}) \rightharpoonup (\bar{z}, \bar{s})$. Since $s_{k_j+1} - s_{k_j} \to 0$, $s_{k_j+1} \rightharpoonup \bar{s}$. Because $\tau q_g^{k_j} = \tau q_g^\star - \tau u_{k_j+1} + o(1) = -\tau C(x^\star) - \tau A^\top s_{k_j+1} + o(1)$, we have
$$x_{k_j} = z_{k_j} - \tau q_g^{k_j} \rightharpoonup \bar{z} + \tau C(x^\star) + \tau A^\top \bar{s} =: \bar{x}.$$
Consider the skew-lifted primal–dual operator $\mathcal{T}(x, s) := \bigl(A_g(x) + C(x^\star) + A^\top s\bigr) \times \bigl(A_h(s) - A x\bigr)$ on $\mathcal{H} \times \mathcal{G}$. Because $A_g \times A_h$ is maximally monotone and $(x, s) \mapsto (C(x^\star) + A^\top s, -Ax)$ is continuous, affine, and monotone with full domain, $\mathcal{T}$ is maximally monotone (Bauschke & Combettes, *Convex Analysis and Monotone Operator Theory in Hilbert Spaces*, Corollary 25.5). Along $k_j$, the graph points
$$\Bigl((x_{k_j}, s_{k_j+1}),\; \bigl(q_g^{k_j} + C(x^\star) + A^\top s_{k_j+1},\; q_h^{k_j+1} - A x_{k_j}\bigr)\Bigr) \in \operatorname{gra}(\mathcal{T})$$
satisfy $(x_{k_j}, s_{k_j+1}) \rightharpoonup (\bar{x}, \bar{s})$ weakly while the image equals $\bigl(\frac{1}{\tau}(z_{k_j} - z_{k_j+1}) - \Delta C_{k_j},\; q_h^{k_j+1} - A x_{k_j}\bigr) \to (0, 0)$ strongly. By weak–strong closedness of maximally monotone operators (Bauschke & Combettes, Proposition 20.38), $(0, 0) \in \mathcal{T}(\bar{x}, \bar{s})$. Likewise, $C$ is continuous and monotone with full domain, hence maximally monotone; since $x_{k_j} \rightharpoonup \bar{x}$ and $C(x_{k_j}) \to C(x^\star)$ strongly, weak–strong closedness gives $C(\bar{x}) = C(x^\star)$. Therefore $(\bar{x}, \bar{s}) \in Z$ and $\bar{z} = \bar{x} - \tau C(\bar{x}) - \tau A^\top \bar{s}$.

It remains to prove uniqueness of the weak cluster point $(\bar{z}, \bar{s})$. For **every** solution $(x^\star, s^\star) \in Z$ (with $z^\star = x^\star - \tau C(x^\star) - \tau A^\top s^\star$):
- By cocoercivity of $C$ (or $L = 0$) and monotonicity of $A_g, A_h$, $C(x^\star)$ is invariant across $Z$: indeed, for any two solutions $(x_1, s_1), (x_2, s_2) \in Z$, summing $\langle q_{g,1} - q_{g,2}, x_1 - x_2\rangle \ge 0$, $\langle q_{h,1} - q_{h,2}, s_1 - s_2\rangle \ge 0$, and $\langle C x_1 - C x_2, x_1 - x_2\rangle \ge \frac{1}{L}\|C x_1 - C x_2\|^2$ gives $0 \ge \frac{1}{L}\|C x_1 - C x_2\|^2$, so $C(x_1) = C(x_2)$.
- Since $V_k(\gamma; x^\star, s^\star)$ is non-increasing and nonnegative, $\lim_{k\to\infty} V_k(\gamma; x^\star, s^\star)$ exists. Since $\|\Delta q_g^{k-1} + u_k\| \to 0$ and $\|\Delta C_{k-1}\| \to 0$, the limit of the base quadratic form
  $$E_k(z^\star, s^\star) := \|z_k - z^\star\|^2 + \frac{\tau}{\eta}\|s_k - s^\star\|^2 - \tau^2\|A^\top(s_k - s^\star)\|^2 = V_k(\gamma; x^\star, s^\star) - o(1)$$
  exists as $k \to \infty$ for every $(x^\star, s^\star) \in Z$.

Now suppose $(\bar{z}, \bar{s})$ and $(\hat{z}, \hat{s})$ are two weak cluster points of $(z_k, s_k)$, attained along subsequences $k_j$ and $m_j$, corresponding to solutions $(\bar{x}, \bar{s}), (\hat{x}, \hat{s}) \in Z$. Write $Q_M(s) := (\frac{\tau}{\eta}I - \tau^2 A A^\top) s$ (a bounded self-adjoint operator on $\mathcal{G}$). For every $k$,
$$E_k(\bar{z}, \bar{s}) - E_k(\hat{z}, \hat{s}) = 2\langle z_k,\; \hat{z} - \bar{z} \rangle + 2\langle s_k,\; Q_M(\hat{s} - \bar{s}) \rangle + \bigl(\|\bar{z}\|^2 - \|\hat{z}\|^2 + \langle \bar{s}, Q_M \bar{s} \rangle - \langle \hat{s}, Q_M \hat{s} \rangle\bigr).$$
Because the left-hand side converges to a single limit as $k \to \infty$, equating the limits along $k_j$ and $m_j$ gives
$$2\langle \bar{z} - \hat{z},\; \hat{z} - \bar{z} \rangle + 2\langle \bar{s} - \hat{s},\; Q_M(\hat{s} - \bar{s}) \rangle = 0,$$
i.e.,
$$\|\bar{z} - \hat{z}\|^2 + \frac{\tau}{\eta}\|\bar{s} - \hat{s}\|^2 - \tau^2\|A^\top(\bar{s} - \hat{s})\|^2 = 0. \tag{8}$$
Now invoke the **Saddle-Point Positivity Identity**: since $C(\bar{x}) = C(\hat{x})$, we have $\bar{q}_g - \hat{q}_g = -A^\top(\bar{s} - \hat{s}) \in A_g(\bar{x}) - A_g(\hat{x})$ and $\bar{z} - \hat{z} = (\bar{x} - \hat{x}) - \tau A^\top(\bar{s} - \hat{s})$. Expanding $\|\bar{z} - \hat{z}\|^2$ cancels $\pm \tau^2\|A^\top(\bar{s} - \hat{s})\|^2$ identically:
$$\begin{aligned}
0 &= \|\bar{x} - \hat{x} - \tau A^\top(\bar{s} - \hat{s})\|^2 - \tau^2\|A^\top(\bar{s} - \hat{s})\|^2 + \frac{\tau}{\eta}\|\bar{s} - \hat{s}\|^2 \\
  &= \|\bar{x} - \hat{x}\|^2 + 2\tau\langle \bar{x} - \hat{x},\; \bar{q}_g - \hat{q}_g \rangle + \frac{\tau}{\eta}\|\bar{s} - \hat{s}\|^2 \\
  &\ge \|\bar{x} - \hat{x}\|^2 + \frac{\tau}{\eta}\|\bar{s} - \hat{s}\|^2.
\end{aligned}$$
Thus $\bar{x} = \hat{x}$, $\bar{s} = \hat{s}$, and $\bar{z} = \hat{z}$. Since $(z_k, s_k)$ is bounded in the reflexive Hilbert space $\mathcal{H} \times \mathcal{G}$ and has a unique weak cluster point, $(z_k, s_k) \rightharpoonup (\bar{z}, \bar{s})$ weakly, and $x_k = z_k + \tau C(\bar{x}) + \tau A^\top s_{k+1} - \tau(\Delta q_g^k + u_{k+1}) \rightharpoonup \bar{x}$ weakly.

**Part 4 ($C^1$ smoothness and strict dominance over Yan 2018, Yan & Li 2024, & Dai & Yan 2026).**
For $\alpha \in [\frac{2}{3}, 1)$, set $D(\alpha) := 3\alpha^2 - 3\alpha + 1 = 3(\alpha - \frac{1}{2})^2 + \frac{1}{4} > 0$. Then:
- At $\alpha = \frac{2}{3}$: $\frac{\alpha^2}{D(\alpha)} = \frac{4/9}{1/3} = \frac{4}{3}$, and $\frac{d}{d\alpha}\frac{\alpha^2}{D(\alpha)} = \frac{\alpha(2 - 3\alpha)}{D(\alpha)^2} = 0$, proving $C^1$-continuity at $\alpha = \frac{2}{3}$.
- For every $\alpha \in [\frac{2}{3}, 1)$: $\alpha^2 - D(\alpha) = (1 - \alpha)(2\alpha - 1) > 0$, so $\beta_{\mathrm{PD3O}}(\alpha) > 1$.
- **Strict ordering $\beta_{\mathrm{DY26}}(\alpha) > \beta_{\mathrm{YL24}}(\alpha)$ on $(0, 1)$:** Since $9 - 7\alpha > 0$ on $(0, 1)$, $\frac{4\alpha - 3 + \sqrt{9 - 8\alpha}}{2\alpha} > \frac{4 - 2\alpha}{3 - \alpha} \iff (3 - \alpha)\sqrt{9 - 8\alpha} > 9 - 7\alpha$, which follows from $(3 - \alpha)^2(9 - 8\alpha) - (9 - 7\alpha)^2 = 8\alpha^2(1 - \alpha) > 0$.
- **Strict dominance $\beta_{\mathrm{PD3O}}(\alpha) > \beta_{\mathrm{DY26}}(\alpha)$ on $(0, 1)$:**
  - *Case 1 ($\alpha \in (0, \frac{2}{3}]$):* $\frac{4}{3} > \frac{4\alpha - 3 + \sqrt{9 - 8\alpha}}{2\alpha} \iff 3 - \frac{4}{3}\alpha > \sqrt{9 - 8\alpha}$. Since $3 - \frac{4}{3}\alpha \ge \frac{19}{9} > 0$, squaring gives
    $$\left(3 - \frac{4}{3}\alpha\right)^2 - (9 - 8\alpha) = \frac{16}{9}\alpha^2 > 0.$$
  - *Case 2 ($\alpha \in [\frac{2}{3}, 1)$):* $\frac{\alpha^2}{D(\alpha)} > \frac{4\alpha - 3 + \sqrt{9 - 8\alpha}}{2\alpha} \iff P_1(\alpha) := -10\alpha^3 + 21\alpha^2 - 13\alpha + 3 > D(\alpha)\sqrt{9 - 8\alpha}$. Reparameterizing $\alpha = \frac{2 + s}{3}$ with $s \in [0, 1]$, the cubic Bernstein expansion of $P_1$ on $[\frac{2}{3}, 1]$ has strictly positive coefficients
    $$P_1\!\left(\frac{2+s}{3}\right) = \frac{19}{27}(1-s)^3 + \frac{8}{9}\cdot 3s(1-s)^2 + \frac{10}{9}\cdot 3s^2(1-s) + 1\cdot s^3 > 0.$$
    Squaring both sides yields the exact polynomial factorization
    $$P_1(\alpha)^2 - D(\alpha)^2(9 - 8\alpha) = 4\alpha(1 - \alpha)^2\bigl(25\alpha^3 - 37\alpha^2 + 20\alpha - 4\bigr).$$
    Let $Q_3(\alpha) := 25\alpha^3 - 37\alpha^2 + 20\alpha - 4$. Its derivative $Q_3'(\alpha) = 75\alpha^2 - 74\alpha + 20 = 75(\alpha - \frac{37}{75})^2 + \frac{131}{75} > 0$ on all of $\mathbb{R}$, and $Q_3(\frac{2}{3}) = \frac{8}{27} > 0$; hence $Q_3(\alpha) > 0$ and $\beta_{\mathrm{PD3O}}(\alpha) > \beta_{\mathrm{DY26}}(\alpha) > \beta_{\mathrm{YL24}}(\alpha)$ for all $\alpha \in [\frac{2}{3}, 1)$. $\square$

---

## 3. Theorem 2: $O(1/K)$ Ergodic Primal–Dual Gap Rate on the Full Enlarged PD3O Region

#### Theorem 2 (Ergodic Primal–Dual Gap Rate Beyond $\beta = 1$)
*Consider the convex composite optimization problem (OPT) with $Z \neq \varnothing$, $\tau > 0$, $\eta > 0$, $\alpha = \frac{\tau L}{2} \in [0, 1)$, and $\beta = \tau\eta\|A\|^2 < \beta_{\mathrm{PD3O}}(\alpha)$. Choose $\gamma \in (\gamma_{\min}(\beta), \gamma_{\max}(\alpha))$ (or $\gamma = \frac{1}{2}$ when $L = 0$) as in Theorem 1, and define the ergodic averages*
$$\bar{x}_K := \frac{1}{K}\sum_{k=1}^K x_k, \qquad \bar{s}_K := \frac{1}{K}\sum_{k=1}^K s_{k+1} \qquad (K \ge 1).$$
*Then for every fixed test pair $(x, s) \in \mathcal{H} \times \mathcal{G}$ and every $K \ge 1$,*
$$\mathcal{L}(\bar{x}_K, s) - \mathcal{L}(x, \bar{s}_K) \le \frac{C(x, s)}{K}, \tag{9}$$
*where, setting $z(x, s) := x - \tau\nabla f(x) - \tau A^\top s$ and $H := I - \tau\eta A A^\top$,*
$$\begin{aligned}
C(x, s) :=\;& \frac{1}{2\tau}\|z_1 - z(x, s)\|^2 + \frac{1}{2\eta}\langle s_1 - s,\; H(s_1 - s)\rangle \\
&+ \frac{\max(0, \beta - 1)}{\eta}\left(\|s - s^\star\|^2 + \frac{\eta}{\kappa_p \tau} V_1(\gamma)\right) \\
&+ \left(\frac{\max(0, \alpha - \frac{1}{2})}{\tau}\, C_z + \frac{\max(0, \beta - 1)}{2\kappa_s \tau}\right) V_1(\gamma),
\end{aligned} \tag{10}$$
*with $\kappa_p = 1 - \frac{\beta}{1+\gamma}$, $\kappa_s = 1 - (1-\gamma+\gamma^2)\beta$, and $C_z$ as in Theorem 1.*

*Proof.* Set $D_k(x, s) := \frac{1}{2\tau}\|z_k - z(x, s)\|^2 + \frac{1}{2\eta}\langle s_k - s,\; H(s_k - s) \rangle$ (which may be indefinite when $\beta > 1$). For any $k \ge 1$, by convexity of $g$ and $h^*$, $L$-smoothness of $f$ (which implies $f(x_k) - f(x) \le \langle \nabla f(x_k), x_k - x \rangle - \frac{1}{2L}\|\nabla f(x_k) - \nabla f(x)\|^2$ when $L > 0$, and equality with $0$ when $L = 0$), and identities (P)–(D):
$$\begin{aligned}
\mathcal{L}(x_k, s) - \mathcal{L}(x, s_{k+1})
&= f(x_k) - f(x) + g(x_k) - g(x) + h^*(s_{k+1}) - h^*(s) + \langle A x_k, s \rangle - \langle A x, s_{k+1} \rangle \\
&\le \langle q_g^k + \nabla f(x_k) + A^\top s_{k+1},\; x_k - x \rangle + \langle q_h^{k+1} - A x_k,\; s_{k+1} - s \rangle - \Phi_L(x_k, x) \\
&= \frac{1}{\tau}\langle z_k - z_{k+1},\; (x_k - \tau A^\top s_{k+1}) - (x - \tau A^\top s) \rangle + \frac{1}{\eta}\langle H(s_k - s_{k+1}),\; s_{k+1} - s \rangle - \Phi_L(x_k, x),
\end{aligned}$$
where $\Phi_L(x_k, x) := \frac{1}{2L}\|\nabla f(x_k) - \nabla f(x)\|^2$ if $L > 0$ and $\Phi_0 := 0$ if $L = 0$. Substituting $x_k - \tau A^\top s_{k+1} = z_{k+1} + \tau\nabla f(x_k)$ and $x - \tau A^\top s = z(x, s) + \tau\nabla f(x)$, and applying $2\langle a - b, b - c \rangle = \|a - c\|^2 - \|b - c\|^2 - \|a - b\|^2$ in both the primal norm and the self-adjoint form $\langle \cdot, H \cdot \rangle$, yields the exact one-step inequality:
$$\begin{aligned}
\mathcal{L}(x_k, s) - \mathcal{L}(x, s_{k+1}) \le\;& D_k(x, s) - D_{k+1}(x, s) - \frac{1}{2\tau}\|z_k - z_{k+1}\|^2 - \frac{1}{2\eta}\langle s_k - s_{k+1},\; H(s_k - s_{k+1}) \rangle \\
&+ \langle z_k - z_{k+1},\; \nabla f(x_k) - \nabla f(x) \rangle - \Phi_L(x_k, x).
\end{aligned}$$
We bound the two potentially positive remainder terms:
1. *Smooth-gradient term:* If $L = 0$, $\nabla f(x_k) - \nabla f(x) = 0$, so $-\frac{1}{2\tau}\|z_k - z_{k+1}\|^2 \le 0$. If $L > 0$, Young's inequality gives $\langle z_k - z_{k+1},\; \nabla f(x_k) - \nabla f(x) \rangle - \frac{1}{2L}\|\nabla f(x_k) - \nabla f(x)\|^2 \le \frac{L}{2}\|z_k - z_{k+1}\|^2 = \frac{\alpha}{\tau}\|z_k - z_{k+1}\|^2$, so the total coefficient on $\|z_k - z_{k+1}\|^2$ is $\frac{\alpha - 1/2}{\tau} \le \frac{\max(0, \alpha - 1/2)}{\tau}$.
2. *Indefinite dual-step term:* Since $H = I - \tau\eta A A^\top$ and $\|A^\top v\|^2 \le \|A\|^2\|v\|^2 = \frac{\beta}{\tau\eta}\|v\|^2$,
   $$-\frac{1}{2\eta}\langle v, H v \rangle = \frac{1}{2\eta}\bigl(\tau\eta\|A^\top v\|^2 - \|v\|^2\bigr) \le \frac{\max(0, \beta - 1)}{2\eta}\|v\|^2.$$
Summing from $k = 1$ to $K$:
$$\begin{aligned}
\sum_{k=1}^K \bigl(\mathcal{L}(x_k, s) - \mathcal{L}(x, s_{k+1})\bigr)
\le\;& D_1(x, s) - D_{K+1}(x, s) \\
&+ \frac{\max(0, \alpha - \frac{1}{2})}{\tau}\sum_{k=1}^K \|z_k - z_{k+1}\|^2 + \frac{\max(0, \beta - 1)}{2\eta}\sum_{k=1}^K \|s_k - s_{k+1}\|^2.
\end{aligned}$$
To lower-bound $D_{K+1}(x, s)$, drop $\frac{1}{2\tau}\|z_{K+1} - z(x, s)\|^2 \ge 0$ and use $\langle v, H v \rangle \ge -\max(0, \beta - 1)\|v\|^2$ together with $\|s_{K+1} - s\|^2 \le 2\|s - s^\star\|^2 + 2\|s_{K+1} - s^\star\|^2$ and Theorem 1's coercivity bound $\|s_{K+1} - s^\star\|^2 \le \frac{\eta}{\kappa_p \tau} V_{K+1}(\gamma) \le \frac{\eta}{\kappa_p \tau} V_1(\gamma)$:
$$-D_{K+1}(x, s) \le \frac{\max(0, \beta - 1)}{\eta}\left(\|s - s^\star\|^2 + \frac{\eta}{\kappa_p \tau} V_1(\gamma)\right).$$
Substituting the residual sum bounds $\sum_{k=1}^K \|z_k - z_{k+1}\|^2 \le C_z V_1(\gamma)$ and $\sum_{k=1}^K \|s_k - s_{k+1}\|^2 \le \frac{\eta}{\kappa_s \tau} V_1(\gamma)$ from Theorem 1, dividing by $K$, and applying Jensen's inequality to the convex-concave Lagrangian $\mathcal{L}(\cdot, s) - \mathcal{L}(x, \cdot)$ gives (9)–(10). $\square$

---

## 4. Theorem 3: Exact Inverse-Free PD3O–PDDY/AFBA Linear Factorization and Universal Isospectrality

Consider any finite-dimensional linear instance on $\mathcal{H} = \mathbb{R}^n$, $\mathcal{G} = \mathbb{R}^m$ with bounded linear operators $A \in \mathbb{R}^{m\times n}$, $Q \in \mathbb{R}^{n\times n}$ (representing $C(x) = Qx$), and linear resolvent matrices $J_G \in \mathbb{R}^{n\times n}$ (representing $J_{\tau A_g}$) and $J_H \in \mathbb{R}^{m\times m}$ (representing $J_{\eta A_h}$) — allowing **singular** $J_G, J_H$ (such as orthogonal projections onto proper subspaces) and **non-symmetric** $J_G, J_H, Q$.

In state coordinates $(s_k, z_k) \in \mathbb{R}^m \times \mathbb{R}^n$, one step of (PD3O) is linear: $(s_{k+1}, z_{k+1}) = M_{\mathrm{PD3O}}(J_G, J_H, Q, A)(s_k, z_k)$, where
$$M_{\mathrm{PD3O}}(J_G, J_H, Q, A) = \begin{pmatrix}
J_H(I_m - \tau\eta A A^\top) & \eta J_H A\bigl(2 J_G - I_n - \tau Q J_G\bigr) \\
-\tau A^\top J_H(I_m - \tau\eta A A^\top) & (I_n - \tau Q) J_G - \tau\eta A^\top J_H A\bigl(2 J_G - I_n - \tau Q J_G\bigr)
\end{pmatrix}. \tag{11}$$
In state coordinates $(s_k, y_k) \in \mathbb{R}^m \times \mathbb{R}^n$, one step of (PDDY) is linear: $(s_{k+1}, y_{k+1}) = M_{\mathrm{PDDY}}(J_G, J_H, Q, A)(s_k, y_k)$, where $M_{\mathrm{PDDY}} = F_B F_A$ with
$$F_A = \begin{pmatrix} J_H & \eta J_H A \\ \tau A^\top(I_m - J_H) & I_n - \tau\eta A^\top J_H A \end{pmatrix}, \qquad
F_B = \begin{pmatrix} I_m & 0 \\ -\tau J_G A^\top & J_G(I_n - \tau Q) \end{pmatrix}. \tag{12}$$

#### Theorem 3 (Exact Inverse-Free Factorization & Characteristic-Polynomial Isospectrality)
*For every $n, m \ge 1$, every $\tau, \eta > 0$, and arbitrary matrices $J_G \in \mathbb{R}^{n\times n}$, $J_H \in \mathbb{R}^{m\times m}$, $Q \in \mathbb{R}^{n\times n}$, and $A \in \mathbb{R}^{m\times n}$, define the $(m+n) \times (m+n)$ block matrices*
$$U := \begin{pmatrix}
J_H^\top & -\tau J_H^\top A(2 I_n - \tau Q^\top) J_G^\top \\
-\tau A^\top J_H^\top & \tau^2 A^\top J_H^\top A(2 I_n - \tau Q^\top) J_G^\top - \dfrac{\tau}{\eta}(I_n - \tau Q^\top) J_G^\top
\end{pmatrix}, \qquad
W := \begin{pmatrix} I_m - \tau\eta A A^\top & -\eta A \\ 0 & -\dfrac{\eta}{\tau} I_n \end{pmatrix}. \tag{13}$$
*Then:*
1. *(Exact inverse-free factorization)* $U W = M_{\mathrm{PD3O}}(J_G^\top, J_H^\top, Q^\top, A)$ *and* $W U = M_{\mathrm{PDDY}}(J_G, J_H, Q, A)^\top$.
2. *(Universal characteristic-polynomial equivalence)*
   $$\det\bigl(\lambda I_{m+n} - M_{\mathrm{PD3O}}(J_G^\top, J_H^\top, Q^\top, A)\bigr) \;\equiv\; \det\bigl(\lambda I_{m+n} - M_{\mathrm{PDDY}}(J_G, J_H, Q, A)\bigr). \tag{14}$$
3. *(Convex & 2D skew-symmetric isospectrality)* *In particular:*
   - *Whenever $J_G, J_H, Q$ are symmetric (all linear convex quadratic / subspace-projection instances), $M_{\mathrm{PD3O}}(J_G, J_H, Q, A)$ and $M_{\mathrm{PDDY}}(J_G, J_H, Q, A)$ have identical characteristic polynomials, eigenvalues, and spectral radii.*
   - *Whenever $J_G = (I_2 + g_1 J)^{-1}$, $J_H = (I_2 + g_2 J)^{-1}$ ($J = \begin{psmallmatrix}0 & -1\\ 1 & 0\end{psmallmatrix}$), $Q = q I_2$, and $A = a I_2$, conjugating by the reflection $R = \operatorname{diag}(1, -1)$ maps $J^\top = -J = R J R$, so $M_{\mathrm{PD3O}}$ and $M_{\mathrm{PDDY}}$ again have identical characteristic polynomials and spectral radii.*

*Proof.* Direct $2\times 2$ block multiplication verifies both identities with zero inversions of $J_G, J_H, Q, A$:
- For $U W$:
  - $(1,1)$ block: $J_H^\top(I_m - \tau\eta A A^\top)$.
  - $(1,2)$ block: $-\eta J_H^\top A + \eta J_H^\top A(2I_n - \tau Q^\top) J_G^\top = \eta J_H^\top A(2 J_G^\top - I_n - \tau Q^\top J_G^\top)$.
  - $(2,1)$ block: $-\tau A^\top J_H^\top(I_m - \tau\eta A A^\top)$.
  - $(2,2)$ block: $\tau\eta A^\top J_H^\top A - \tau\eta A^\top J_H^\top A(2I_n - \tau Q^\top) J_G^\top + (I_n - \tau Q^\top) J_G^\top = (I_n - \tau Q^\top) J_G^\top - \tau\eta A^\top J_H^\top A(2 J_G^\top - I_n - \tau Q^\top J_G^\top)$.
  This equals $M_{\mathrm{PD3O}}(J_G^\top, J_H^\top, Q^\top, A)$ block for block.
- For $W U$: note first that
  $$M_{\mathrm{PDDY}}(J_G, J_H, Q, A)^\top = F_A^\top F_B^\top = \begin{pmatrix} J_H^\top & \tau(I_m - J_H^\top) A \\ \eta A^\top J_H^\top & I_n - \tau\eta A^\top J_H^\top A \end{pmatrix} \begin{pmatrix} I_m & -\tau A J_G^\top \\ 0 & (I_n - \tau Q^\top) J_G^\top \end{pmatrix}.$$
  Computing each block of $W U$:
  - $(1,1)$ block: $(I_m - \tau\eta A A^\top) J_H^\top + \tau\eta A A^\top J_H^\top = J_H^\top = (F_A^\top F_B^\top)_{11}$.
  - $(1,2)$ block: $-\tau(I_m - \tau\eta A A^\top) J_H^\top A(2I_n - \tau Q^\top) J_G^\top - \eta A\bigl[\tau^2 A^\top J_H^\top A(2I_n - \tau Q^\top) J_G^\top - \frac{\tau}{\eta}(I_n - \tau Q^\top) J_G^\top\bigr] = -\tau J_H^\top A(2I_n - \tau Q^\top) J_G^\top + \tau A(I_n - \tau Q^\top) J_G^\top = -\tau J_H^\top A J_G^\top + \tau(I_m - J_H^\top) A(I_n - \tau Q^\top) J_G^\top = (F_A^\top F_B^\top)_{12}$.
  - $(2,1)$ block: $(-\frac{\eta}{\tau})(-\tau A^\top J_H^\top) = \eta A^\top J_H^\top = (F_A^\top F_B^\top)_{21}$.
  - $(2,2)$ block: $-\tau\eta A^\top J_H^\top A(2I_n - \tau Q^\top) J_G^\top + (I_n - \tau Q^\top) J_G^\top = -\tau\eta A^\top J_H^\top A J_G^\top + (I_n - \tau\eta A^\top J_H^\top A)(I_n - \tau Q^\top) J_G^\top = (F_A^\top F_B^\top)_{22}$.
  Thus $W U = M_{\mathrm{PDDY}}(J_G, J_H, Q, A)^\top$.
- Part 2 follows immediately from Sylvester's determinant identity $\det(\lambda I - U W) = \det(\lambda I - W U)$ and $\det(\lambda I - M^\top) = \det(\lambda I - M)$. Part 3 is immediate from Part 2. $\square$

---

## 5. Theorem 4: Exact 1D Convex Stability Rectangle and Exact $C^1$-Smooth 2D Convex Subspace Frontier

### 5.1 Part (a): Exact 1D Convex Stability Rectangle

On $\mathcal{H} = \mathcal{G} = \mathbb{R}$, every linear convex quadratic or subspace-projection instance of (OPT) has $J_G = u \in [0, 1]$, $J_H = v \in [0, 1]$, $\tau Q = q \in [0, 2\alpha]$, and scalar $A = a$ with $\tilde{\beta} := \tau\eta a^2 \in [0, \beta]$. By Theorem 3, $M_{\mathrm{PD3O}}$ and $M_{\mathrm{PDDY}}$ have identical characteristic polynomials $\lambda^2 - \operatorname{tr}(M)\lambda + \det(M)$, where from (12):
$$\det(M) = u v (1 - q)(1 - \tilde{\beta}), \qquad \operatorname{tr}(M) = v + u(1 - q) - u v \tilde{\beta}(2 - q). \tag{15}$$

#### Theorem 4(a) (Exact 1D Convex Stability Rectangle)
*Let $\alpha \in [0, 1)$ and $\beta \in [0, \frac{4}{3})$. For every 1D linear convex instance $(u, v, q, \tilde{\beta}) \in [0, 1]^2 \times [0, 2\alpha] \times [0, \beta]$:*
1. *All eigenvalues of $M_{\mathrm{PD3O}}$ and $M_{\mathrm{PDDY}}$ satisfy $|\lambda| \le 1$, with strict contractivity $\rho(M) < 1$ whenever the KKT solution $(0, 0)$ is unique (equivalently, $(1-v)(1 - u(1-q)) + uv\tilde{\beta} > 0$). On the degenerate boundary $(1-v)(1 - u(1-q)) + uv\tilde{\beta} = 0$, the matrix $M$ is diagonalizable with eigenvalues $\{1, \mu\}$ where $\mu \in (-1, 1]$ (no Jordan block at $+1$), so iterates converge to a fixed point.*
2. *At $\beta = \frac{4}{3}$, the instance $u = v = 1$, $q = 0$, $\tilde{\beta} = \frac{4}{3}$ has eigenvalues $\{-1, \frac{1}{3}\}$ (persistent period-2 oscillation). For every $\beta > \frac{4}{3}$, the same instance has real eigenvalue $\lambda_- = 1 - \beta - \sqrt{\beta(\beta - 1)} < -1$ (exponential divergence).*

*Proof.* We verify all three Schur–Cohn / Jury conditions on $[0, 1]^2 \times [0, 2\alpha] \times [0, \beta]$:
1. $1 - \operatorname{tr}(M) + \det(M) = (1 - v)\bigl(1 - u(1 - q)\bigr) + u v \tilde{\beta} \ge 0$, since $u, v \in [0, 1]$, $1 - q \le 1$, and $\tilde{\beta} \ge 0$. Equality holds iff $(1-v)(1 - u(1-q)) = 0$ and $uv\tilde{\beta} = 0$, which partitions into four degenerate subcases (since $1 - u(1-q) = 0 \iff u = 1, q = 0$):
   - $v = 1, \tilde{\beta} = 0$ (i.e., $a = 0$): $M_{\mathrm{PDDY}} = M_{\mathrm{PD3O}} = \operatorname{diag}(1, u(1-q))$, diagonal with $u(1-q) \in (-1, 1]$ (since $q \in [0, 2)$).
   - $u = 1, q = 0, \tilde{\beta} = 0, v \in [0, 1)$ (i.e., $a = 0$): $M_{\mathrm{PDDY}} = M_{\mathrm{PD3O}} = \operatorname{diag}(v, 1)$, diagonal with $v \in [0, 1)$.
   - $u = 0, v = 1$: $M_{\mathrm{PDDY}} = \begin{psmallmatrix} 1 & \eta a \\ 0 & 0 \end{psmallmatrix}$ and $M_{\mathrm{PD3O}} = \begin{psmallmatrix} 1 - \tilde{\beta} & -\eta a \\ -\tau a(1-\tilde{\beta}) & \tilde{\beta} \end{psmallmatrix}$, both with trace $1$ and determinant $0$, hence distinct eigenvalues $\{1, 0\}$ and diagonalizable.
   - $u = 1, q = 0, v = 0, \tilde{\beta} > 0$: $M_{\mathrm{PDDY}} = \begin{psmallmatrix} 0 & 0 \\ \tau a & 1 \end{psmallmatrix}$ and $M_{\mathrm{PD3O}} = \begin{psmallmatrix} 0 & 0 \\ 0 & 1 \end{psmallmatrix}$, both with distinct eigenvalues $\{1, 0\}$, hence diagonalizable.
2. $|\det(M)| = u v |1 - q|\cdot |1 - \tilde{\beta}| \le 1$, since $q \in [0, 2) \implies |1 - q| \le 1$ and $\tilde{\beta} \in [0, \frac{4}{3}) \implies |1 - \tilde{\beta}| \le 1$. Equality $|\det(M)| = 1$ forces $u = v = 1, q = 0, \tilde{\beta} = 0$ (already covered in Case 1 above). Thus $|\det(M)| < 1$ whenever $1 - \operatorname{tr}(M) + \det(M) > 0$.
3. $1 + \operatorname{tr}(M) + \det(M) = (1 + v)\bigl(1 + u(1 - q)\bigr) - u v \tilde{\beta}(3 - 2q)$. Because this expression is **multilinear (affine in each of $u, v, q$ separately)**, its minimum over the compact box $[0, 1] \times [0, 1] \times [0, 2\alpha]$ is attained at one of the 8 vertices $(u, v, q) \in \{0, 1\} \times \{0, 1\} \times \{0, 2\alpha\}$:
   - $u = 0$: $1 + v \ge 1 > 0$;
   - $u = 1, v = 0$: $2 - q \ge 2(1 - \alpha) > 0$;
   - $u = 1, v = 1, q = 0$: $4 - 3\tilde{\beta} \ge 4 - 3\beta > 0$;
   - $u = 1, v = 1, q = 2\alpha$: $4(1 - \alpha) - \tilde{\beta}(3 - 4\alpha)$. If $\alpha \ge \frac{3}{4}$, then $3 - 4\alpha \le 0$ so this is $\ge 4(1 - \alpha) > 0$; if $\alpha < \frac{3}{4}$, then $3 - 4\alpha > 0$ and $\tilde{\beta} < \frac{4}{3}$ gives $4(1 - \alpha) - \tilde{\beta}(3 - 4\alpha) > 4(1 - \alpha) - \frac{4}{3}(3 - 4\alpha) = \frac{4\alpha}{3} \ge 0$.
   Thus $1 + \operatorname{tr}(M) + \det(M) > 0$ strictly everywhere on $[0, 1) \times [0, \frac{4}{3})$.
4. For $u = v = 1, q = 0, \tilde{\beta} = \beta$, $\operatorname{tr}(M) = 2(1 - \beta)$ and $\det(M) = 1 - \beta$, giving characteristic polynomial $(\lambda - (1 - \beta))^2 = \beta(\beta - 1)$ and root $\lambda_- = 1 - \beta - \sqrt{\beta(\beta - 1)}$, which equals $-1$ at $\beta = \frac{4}{3}$ (second root $\frac{1}{3}$) and satisfies $\lambda_- < -1$ for all $\beta > \frac{4}{3}$ (since $1 + \operatorname{tr} + \det = 4 - 3\beta < 0$). $\square$

### 5.2 Part (b): Exact $C^1$-Smooth 2D Convex Subspace Frontier

Now let $\mathcal{H} = \mathcal{G} = \mathbb{R}^2$, normalize $\tau = 1$ (so $L = 2\alpha$, $\eta = \beta$, with arbitrary $\tau > 0$ restored by rescaling $f, g, h^*$), and consider the 2D convex subspace-projection + rank-1 quadratic family generalizing Dai & Yan (2026, §6):
$$A = I_2, \qquad f(x) = \alpha x_1^2 \;\; (\nabla f(x) = 2\alpha e_1 e_1^\top x), \qquad g(x) = \iota_{\mathcal{Q}}(x), \qquad h^*(s) = \iota_{\mathcal{P}}(s), \tag{16}$$
where $\mathcal{Q} = \operatorname{span}\{u\}$ and $\mathcal{P} = \operatorname{span}\{v\}$ for unit vectors $u = (u_1, u_2)^\top, v = (v_1, v_2)^\top \in S^1$, with $c := u^\top v$. Notice that whenever $c \neq 0$, $\mathcal{Q} \cap \mathcal{P}^\perp = \{0\}$ and $\mathcal{P} \cap \mathcal{Q}^\perp = \{0\}$, so $(x^\star, s^\star) = (0, 0)$ is the **unique** primal–dual saddle point of (OPT).

After one iteration of (PDDY) on (16), $s_k = \xi_k v \in \mathcal{P}$ and $y_k = \zeta_k u \in \mathcal{Q}$, reducing (PDDY) to the exact $2\times 2$ linear recurrence $(\xi_{k+1}, \zeta_{k+1})^\top = M_{u,v}(\alpha, \beta)(\xi_k, \zeta_k)^\top$ (with the other two eigenvalues of the $4\times 4$ operator $M_{\mathrm{PDDY}}$ identically $0$, and by Theorem 3, the exact same four eigenvalues for $M_{\mathrm{PD3O}}$!):
$$M_{u, v}(\alpha, \beta) = \begin{pmatrix} 1 & \beta c \\ -c & T_{u, v}(\alpha, \beta) \end{pmatrix}, \qquad T_{u, v}(\alpha, \beta) := 1 - 2\alpha u_1^2 - 2\beta c^2 + 2\alpha\beta c u_1 v_1. \tag{17}$$
Its determinant and trace are
$$\det(M_{u,v}) = 1 - 2\alpha u_1^2 - \beta c^2 + 2\alpha\beta c u_1 v_1, \qquad \operatorname{tr}(M_{u,v}) = 1 + T_{u,v}. \tag{18}$$

#### Theorem 4(b) (Exact 2D Convex Subspace Stability Frontier)
*For every $\alpha \in [0, 1)$, define*
$$\beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) := \begin{cases} \dfrac{4}{3}, & 0 \le \alpha \le \dfrac{3}{4}, \\[8pt] \dfrac{1 + 4\sqrt{1 - \alpha}}{\bigl(1 + \sqrt{1 - \alpha}\bigr)^2}, & \dfrac{3}{4} \le \alpha < 1. \end{cases} \tag{19}$$
*Then $\beta_{\mathrm{2D}}^{\mathrm{conv}}$ is $C^1$-smooth on $[0, 1)$ with area $\int_0^1 \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)\,d\alpha = 7 - 14\ln\frac{3}{2} \approx 1.323488$, and over the 2D convex subspace family (16):*
1. *(Sufficiency)* *For every $\beta \in (0, \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha))$ and every pair $(u, v) \in S^1 \times S^1$ with $u^\top v \neq 0$, both (PD3O) and (PDDY) are strictly stable ($\rho(M_{u,v}) < 1$). On the degenerate orthogonal boundary $u^\top v = 0$, $M_{u,v} = \operatorname{diag}(1,\, 1 - 2\alpha u_1^2)$ is diagonal with eigenvalues $\{1,\, 1 - 2\alpha u_1^2\} \subset (-1, 1]$ (non-unique dual solutions $\mathcal{P}$).*
2. *(Exact boundary attainment)* *At $\beta = \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$:*
   - *For $\alpha \in [0, \frac{3}{4}]$, $(u, v) = (e_2, e_2)$ yields eigenvalues $\{-1, \frac{1}{3}\}$ (exact period-2 orbit).*
   - *For $\alpha \in (\frac{3}{4}, 1)$, setting $r := \sqrt{1 - \alpha} \in (0, \frac{1}{2})$, $t^\star := \frac{1 - 2r^2 - r}{\alpha(3 - 2\alpha)} \in (0, 1)$, $u^\star = (\sqrt{t^\star}, \sqrt{1 - t^\star})^\top$, and $v^\star$ aligned with the principal eigenvector of $u^\star q^\top + q (u^\star)^\top$ where $q := ((3 - 4\alpha) u_1^\star, 3 u_2^\star)^\top$ yields exact eigenvalue $-1$ (with $u^\star \cdot v^\star \neq 0$ and unique saddle point $(0, 0)$).*
3. *(Necessity with explicit rational Pythagorean witnesses)* *For every $\alpha \in [0, 1)$ and every $\beta > \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$, there exist rational unit vectors $u, v \in S^1 \cap \mathbb{Q}^2$ with $u^\top v \neq 0$ such that $1 + \operatorname{tr}(M_{u,v}) + \det(M_{u,v}) < 0$, forcing a real eigenvalue $\lambda_- < -1$ and exponential divergence of both (PD3O) and (PDDY) from any initialization with nonzero unstable-eigenvector component.*

*Proof.* Check all three Jury conditions of $M_{u,v}(\alpha, \beta)$ for $u, v \in S^1$ with $c = u^\top v \neq 0$:
- *Condition (J1):* $1 - \operatorname{tr}(M_{u,v}) + \det(M_{u,v}) = \beta c^2 > 0$.
- *Condition (J2):* $1 - \det(M_{u,v}) = 2\alpha u_1^2 + \beta c^2 - 2\alpha\beta c u_1 v_1 = \beta(c - \alpha u_1 v_1)^2 + \alpha u_1^2(2 - \alpha\beta v_1^2) > 0$ for every $\beta > 0$ when $\alpha = 0$ (reducing to $\beta c^2 > 0$) and for every $\beta \in (0, \frac{2}{\alpha})$ when $\alpha > 0$ (in particular for all $\beta \le \frac{4}{3} < \frac{2}{\alpha}$ on $\alpha \in (0, 1)$), because $v_1^2 \le 1$, $\alpha\beta < 2$, and both squares vanish only if $u_1 = 0$ and $c = 0$, contradicting $c \neq 0$. (The companion Jury inequality $1 + \det(M_{u,v}) > 0$ follows automatically from $(J1) + (J3) = 2(1 + \det(M_{u,v})) > 0$.)
- *Condition (J3):*
  $$J_3(u, v; \alpha, \beta) := 1 + \operatorname{tr}(M_{u,v}) + \det(M_{u,v}) = 4(1 - \alpha u_1^2) - \beta\bigl(3 c^2 - 4\alpha c u_1 v_1\bigr). \tag{20}$$
  Notice $J_3(u, v) > 0$ holds for all $u, v \in S^1$ with $u^\top v \neq 0$ iff $\beta < \inf_{u, v \in S^1 : D(u,v) > 0} \frac{4(1 - \alpha u_1^2)}{D(u,v)}$, where $D(u, v) := 3 c^2 - 4\alpha c u_1 v_1 = (u^\top v)(q^\top v)$ with $q := \bigl((3 - 4\alpha)u_1,\; 3 u_2\bigr)^\top$ (note $D(u, v) > 0$ automatically enforces $u^\top v \neq 0$).

  For any fixed $u \in S^1$ and any vector $q \in \mathbb{R}^2$, the elementary identity $\max_{v \in S^1} (u^\top v)(q^\top v) = \frac{1}{2}(u^\top q + \|u\|\|q\|)$ (attained uniquely up to sign at $v$ bisecting $u$ and $q$, or $v = u$ when $q$ is a positive multiple of $u$, and satisfying $u^\top v > 0$ whenever $u^\top q + \|q\| > 0$) gives, setting $t := u_1^2 \in [0, 1]$:
  $$u^\top q = 3 - 4\alpha t, \qquad \|q\|^2 = (3 - 4\alpha)^2 t + 9(1 - t) = 9 - 8\alpha(3 - 2\alpha) t.$$
  Hence
  $$\max_{v \in S^1} D(u, v) = \frac{1}{2}\Bigl(3 - 4\alpha t + \sqrt{9 - 8\alpha(3 - 2\alpha)t}\Bigr) > 0 \qquad \forall t \in [0, 1),$$
  and at $t = 1$, $9 - 8\alpha(3 - 2\alpha) = (3 - 4\alpha)^2$, so $\max_{v \in S^1} D(e_1, v) = \max(0, 3 - 4\alpha)$ (strictly positive for $\alpha < \frac{3}{4}$, where $u = v = e_1$ gives $\frac{4(1-\alpha)}{3-4\alpha} > \frac{4}{3}$, and $0$ for $\alpha \ge \frac{3}{4}$). Thus, over the full admissible domain $\mathcal{D}_\alpha := [0, 1]$ for $\alpha \in (0, \frac{3}{4})$ and $\mathcal{D}_\alpha := [0, 1)$ for $\alpha \in [\frac{3}{4}, 1)$ (and identically $\frac{4}{3}$ at $\alpha = 0$):
  $$\beta_{\mathrm{crit}}(\alpha) := \inf_{t \in \mathcal{D}_\alpha} \frac{8(1 - \alpha t)}{3 - 4\alpha t + \sqrt{9 - 8\alpha(3 - 2\alpha)t}}.$$

  Make the bijective substitution $s := \sqrt{9 - 8\alpha(3 - 2\alpha)t}$, which maps $\mathcal{D}_\alpha$ bijectively onto $[3 - 4\alpha,\, 3]$ when $\alpha \in (0, \frac{3}{4})$ and onto $(4\alpha - 3,\, 3]$ when $\alpha \in [\frac{3}{4}, 1)$. Then $t = \frac{9 - s^2}{8\alpha(3 - 2\alpha)}$, $8(1 - \alpha t) = \frac{s^2 + 15 - 16\alpha}{3 - 2\alpha}$, and
  $$3 - 4\alpha t + s = \frac{s^2 + 2(3 - 2\alpha) s + 9 - 12\alpha}{2(3 - 2\alpha)},$$
  reducing the ratio to the exact degree-(2,2) rational function
  $$F_\alpha(s) := \frac{2\bigl(s^2 + 15 - 16\alpha\bigr)}{s^2 + 2(3 - 2\alpha) s + 9 - 12\alpha}. \tag{21}$$
  Differentiating $F_\alpha(s)$ gives the exact numerator factorization:
  $$F_\alpha'(s) = \frac{4(3 - 2\alpha)\bigl(s^2 - 2s - (15 - 16\alpha)\bigr)}{\bigl(s^2 + 2(3 - 2\alpha) s + 9 - 12\alpha\bigr)^2} = \frac{4(3 - 2\alpha)\bigl((s - 1)^2 - 16(1 - \alpha)\bigr)}{\bigl(s^2 + 2(3 - 2\alpha) s + 9 - 12\alpha\bigr)^2}. \tag{22}$$
  Set $r := \sqrt{1 - \alpha} \in (0, 1)$, so $s^\star := 1 + 4r$ is the unique positive root of $F_\alpha'(s) = 0$:
  - *Regime I ($\alpha \in [0, \frac{3}{4}]$, i.e. $r \in [\frac{1}{2}, 1]$):* $s^\star = 1 + 4r \ge 3$, so $F_\alpha'(s) \le 0$ on $(|3 - 4\alpha|, 3]$ and the unique minimum is at the right endpoint $s = 3$ ($t = 0$, $u = v = e_2$), giving $\beta_{\mathrm{crit}}(\alpha) = F_\alpha(3) = \frac{4}{3}$.
  - *Regime II ($\alpha \in (\frac{3}{4}, 1)$, i.e. $r \in (0, \frac{1}{2})$):* $|3 - 4\alpha| = 4\alpha - 3 = 1 - 4r^2 < 1 + 4r < 3$, so $s^\star = 1 + 4r$ lies strictly inside $(4\alpha - 3, 3)$, giving the unique global minimum on $(4\alpha - 3, 3]$:
    $$F_\alpha(1 + 4r) = \frac{2\bigl((1 + 4r)^2 + 16r^2 - 1\bigr)}{(1 + 4r)^2 + 2(1 + 2r^2)(1 + 4r) + 12r^2 - 3} = \frac{16r(1 + 4r)}{16r(1 + r)^2} = \frac{1 + 4r}{(1 + r)^2}.$$
  At $r = \frac{1}{2}$ ($\alpha = \frac{3}{4}$), $\frac{1 + 4(1/2)}{(1 + 1/2)^2} = \frac{4}{3}$ and $\frac{d}{dr}\frac{1+4r}{(1+r)^2} = \frac{2(1 - 2r)}{(1+r)^3} = 0$, proving $C^1$-smoothness. The corresponding $t^\star = \frac{9 - (1 + 4r)^2}{8\alpha(3 - 2\alpha)} = \frac{1 - 2r^2 - r}{\alpha(3 - 2\alpha)} \in (0, 1)$ gives $u^\star, v^\star \in S^1$ with $J_3(u^\star, v^\star; \alpha, \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)) = 0$ and $u^\star \cdot v^\star > 0$ (since $q^\top u^\star + \|q\| > 0$), so $M_{u^\star, v^\star}$ has eigenvalue $-1$ (and second eigenvalue $-\det(M_{u^\star, v^\star}) \in (-1, 1)$).

  Finally, for any $\beta > \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)$, we have $J_3(u^\star, v^\star; \alpha, \beta) < 0$ strictly. Because rational Pythagorean points $\bigl(\frac{1-m^2}{1+m^2}, \frac{2m}{1+m^2}\bigr)$ ($m \in \mathbb{Q}$) are dense in $S^1$ and $J_3(u, v; \alpha, \beta)$ is continuous, there exist rational $u, v \in S^1 \cap \mathbb{Q}^2$ with $u^\top v \neq 0$ and $J_3(u, v; \alpha, \beta) < 0$. Since the characteristic polynomial $p(\lambda) = \lambda^2 - \operatorname{tr}\lambda + \det$ satisfies $p(-1) = J_3(u, v; \alpha, \beta) < 0$ and $\lim_{\lambda \to -\infty} p(\lambda) = +\infty$, $M_{u,v}$ has a real eigenvalue $\lambda_- < -1$. Integrating via $r = \sqrt{1 - \alpha}$ ($\alpha = 1 - r^2, d\alpha = -2r\,dr$):
  $$\int_0^1 \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)\,d\alpha = \frac{3}{4}\cdot\frac{4}{3} + \int_0^{1/2} \frac{2r(1 + 4r)}{(1 + r)^2}\,dr = 1 + \int_0^{1/2}\left(8 - \frac{14}{1+r} + \frac{6}{(1+r)^2}\right)dr = 7 - 14\ln\frac{3}{2}. \quad \square$$

---

## 6. Theorem 5: Necessary Monotone-Inclusion Upper Bound $\min(\frac{4}{3}, \frac{1}{\alpha})$, Third-Order Contact, and Monotone-vs-Convex Separation

#### Theorem 5 (Necessary Monotone-Inclusion Upper Bound & Sub-$\frac{4}{3}$ Non-Symmetric Cocoercive Witness)
1. *(Necessary $\alpha\beta \le 1$ monotone-inclusion upper bound)* *For every $\alpha \in (\frac{1}{2}, 1)$ and every $\beta > \frac{1}{\alpha}$ (in particular, for every $\alpha \in (\frac{3}{4}, 1)$ and $\beta > \frac{1}{\alpha}$), consider the 2D linear maximally monotone inclusion on $\mathcal{H} = \mathcal{G} = \mathbb{R}^2$ (normalized to $\tau = 1, \eta = \beta$) with*
   $$A = I_2, \qquad C(x) = \nabla f(x) = 2\alpha x \;\; \bigl(f(x) = \alpha\|x\|^2\bigr), \qquad A_g = \frac{1}{\delta} J, \qquad A_h = -\frac{c\delta}{\beta} J, \tag{23}$$
   *where $J = \begin{psmallmatrix}0 & -1\\ 1 & 0\end{psmallmatrix}$, $c := \beta(2\alpha - 1) > 0$, and $\delta > 0$. Then:*
   - *For every $\delta > 0$, $(x^\star, s^\star) = (0, 0)$ is the unique solution of (MI), $A_g, A_h \in \mathcal{M}_0(\mathbb{R}^2)$, and $C = \nabla f \in \mathcal{C}_{1/(2\alpha)}(\mathbb{R}^2)$ is a real symmetric convex quadratic gradient.*
   - *Identifying $\mathbb{R}^2 \cong \mathbb{C}$ ($J \leftrightarrow i$), the $4\times 4$ real iteration matrices $M_{\mathrm{PD3O}}$ and $M_{\mathrm{PDDY}}$ (isospectral by Theorem 3(3)) have characteristic polynomial $|p(z)|^2$ where $p(z) = z^2 - T z + D$ with*
     $$u = \frac{1}{1 + i/\delta}, \quad v = \frac{1}{1 - i c \delta}, \quad T = v + u\bigl((1 - 2\alpha) - 2\beta(1 - \alpha) v\bigr), \quad D = (1 - \beta)(1 - 2\alpha) u v.$$
   - *Setting $t := \delta^2 > 0$, the exact cleared degree-8 complex Schur–Cohn polynomial*
     $$P_{\mathrm{SC}}(\alpha, \beta; t) := \bigl((1 + t)(1 + c^2 t)\bigr)^4 \Bigl((1 - |D|^2)^2 - |T - \overline{T} D|^2\Bigr) \tag{24}$$
     *is a polynomial in $t$ with $P_{\mathrm{SC}}(\alpha, \beta; 0) = 0$ and exact linear coefficient*
     $$\left.\frac{\partial P_{\mathrm{SC}}}{\partial t}\right|_{t=0} = -4\alpha\beta(\alpha\beta - 1) < 0. \tag{25}$$
   - *Consequently, for all sufficiently small rational $\delta > 0$, $|D|^2 < 1$ and $P_{\mathrm{SC}}(\alpha, \beta; \delta^2) < 0$, so $p(z)$ has a root $|z| > 1$ and both (PD3O) and (PDDY) diverge exponentially.*
2. *(Third-order asymptotic contact & strict monotone-vs-convex separation)* *For every $\alpha \in (\frac{3}{4}, 1)$:*
   $$\beta_{\mathrm{YL24}}(\alpha) \;<\; \beta_{\mathrm{DY26}}(\alpha) \;<\; \beta_{\mathrm{PD3O}}(\alpha) = \frac{\alpha^2}{3\alpha^2 - 3\alpha + 1} \;<\; \frac{1}{\alpha} \;<\; \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) = \frac{1 + 4\sqrt{1-\alpha}}{\bigl(1 + \sqrt{1-\alpha}\bigr)^2} \;<\; \frac{4}{3},$$
   *with exact rational gap identities*
   $$\frac{1}{\alpha} - \beta_{\mathrm{PD3O}}(\alpha) = \frac{(1 - \alpha)^3}{\alpha(3\alpha^2 - 3\alpha + 1)}, \qquad \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) - \frac{1}{\alpha} = \frac{2\sqrt{1-\alpha}\bigl(1 - 2\sqrt{1-\alpha}\bigr)}{\alpha\bigl(1 + \sqrt{1-\alpha}\bigr)} > 0. \tag{26}$$
3. *(Sub-$\frac{4}{3}$ non-symmetric cocoercive witness at $\alpha = \frac{3}{4}$)* *At $(\alpha, \beta) = (\frac{3}{4}, \frac{53}{40})$ ($\beta = 1.325 < \frac{4}{3}$), the explicit rational 2D inclusion $A = I_2$, $A_g = -\frac{1}{2} J$, $A_h = \frac{1}{3} J$, $C = \frac{3}{4}(I_2 - J) \in \mathcal{C}_{2/3}(\mathbb{R}^2)$ has unique solution $(0, 0)$ and satisfies $|D|^2 < 1$, $(1 - |D|^2)^2 - |T - \overline{T} D|^2 < 0$, causing exponential divergence of (PD3O) (and likewise for (PDDY) on the adjoint-reflected pair $A_g = \frac{1}{2}J, A_h = -\frac{1}{3}J, C = \frac{3}{4}(I_2 + J)$).*

*Proof.*
**Part 1.** For the inclusion (23), $0 = (\delta^{-1} J + 2\alpha I_2) x + s$ and $0 = -\frac{c\delta}{\beta} J s - x$ imply $s = \frac{\beta}{c\delta} J x = \frac{1}{(2\alpha - 1)\delta} J x$, so $\bigl(2\alpha I_2 + (\delta^{-1} + \frac{1}{(2\alpha-1)\delta}) J\bigr) x = 0$. Since the determinant $(2\alpha)^2 + (\delta^{-1} + \frac{1}{(2\alpha-1)\delta})^2 > 0$, $(0, 0)$ is the unique solution.

In complex coordinates, $J_G \leftrightarrow u = \frac{t - i\delta}{1 + t}$ and $J_H \leftrightarrow v = \frac{1 + i c\delta}{1 + c^2 t}$ ($t = \delta^2$). Writing $\Delta := (1 + t)(1 + c^2 t)$, the cleared complex trace and determinant $T_n := \Delta T$ and $D_n := \Delta D$ are
$$T_n = (1 + t)(1 + i c\delta) + (t - i\delta)\bigl((1 + c^2 t)(1 - 2\alpha) - 2\beta(1 - \alpha)(1 + i c\delta)\bigr), \qquad D_n = (1 - \beta)(1 - 2\alpha)(t - i\delta)(1 + i c\delta).$$
Expanding in powers of $\delta$ modulo $\delta^3$ (with $q := 2\alpha$):
$$\begin{aligned}
T_n &= 1 + i\bigl(c + \beta(2 - q) - (1 - q)\bigr)\delta + \bigl(1 + (1 - q) - \beta(2 - q) - \beta c(2 - q)\bigr)\delta^2 + O(\delta^3), \\
D_n &= -i(1 - \beta)(1 - q)\delta + (1 - \beta)(1 - q)(1 + c)\delta^2 + O(\delta^3), \\
\Delta &= 1 + (1 + c^2)\delta^2 + O(\delta^4).
\end{aligned}$$
Let $T_n = 1 + i a_1 \delta + a_2 \delta^2 + O(\delta^3)$ and $D_n = i d_1 \delta + d_2 \delta^2 + O(\delta^3)$, where:
$$a_1 = c + \beta(2 - q) - (1 - q), \qquad d_1 = -(1 - \beta)(1 - q), \qquad a_1 - d_1 = c + \beta,$$
$$a_2 = 1 + (1 - q) - \beta(2 - q) - \beta c(2 - q), \qquad d_2 = (1 - \beta)(1 - q)(1 + c).$$
Compute both terms of $P_{\mathrm{SC}} = (\Delta^2 - |D_n|^2)^2 - |\Delta T_n - \overline{T_n} D_n|^2$ through order $\delta^2 = t$:
1. $\Delta^2 - |D_n|^2 = 1 + \bigl(2(1 + c^2) - d_1^2\bigr) t + O(t^2)$, so
   $$(\Delta^2 - |D_n|^2)^2 = 1 + \bigl(4 + 4c^2 - 2 d_1^2\bigr) t + O(t^2).$$
2. $\Delta T_n - \overline{T_n} D_n = \bigl[1 + (1 + c^2 + a_2 - d_2 - a_1 d_1) t\bigr] + i(a_1 - d_1)\delta + O(\delta^3)$, so
   $$|\Delta T_n - \overline{T_n} D_n|^2 = 1 + \Bigl(2(1 + c^2) + 2(a_2 - d_2 - a_1 d_1) + (a_1 - d_1)^2\Bigr) t + O(t^2).$$
Subtracting (2) from (1), the constant term vanishes ($1 - 1 = 0$) and the coefficient of $t = \delta^2$ is:
$$c_1 = 2 + 2c^2 - 2 d_1^2 - 2(a_2 - d_2 - a_1 d_1) - (a_1 - d_1)^2 = 2 + 2c^2 - 2(a_2 - d_2) + 2 d_1(a_1 - d_1) - (a_1 - d_1)^2.$$
Now simplify every term using $a_1 - d_1 = c + \beta$ and $a_2 - d_2$:
$$a_2 - d_2 = 1 - \beta + c\bigl(-\beta(2 - q) - (1 - \beta)(1 - q)\bigr) = 1 - \beta + c(q - 1 - \beta).$$
Substituting into $c_1$:
$$\begin{aligned}
c_1 &= 2 + 2c^2 - 2(1 - \beta) - 2c(q - 1 - \beta) - 2(1 - \beta)(1 - q)(c + \beta) - (c + \beta)^2 \\
    &= c^2 + c\bigl(2\beta - 2q + 2 - 2(1-\beta)(1-q) - 2\beta\bigr) + \bigl(2\beta - 2\beta(1-\beta)(1-q) - \beta^2\bigr) \\
    &= c^2 - 2\beta(q - 1) c + \beta\bigl(\beta - 2\beta q + 2q\bigr) \\
    &= \bigl(c - \beta(q - 1)\bigr)^2 - \beta^2(q - 1)^2 + \beta^2(1 - 2q) + 2\beta q \\
    &= \bigl(c - \beta(2\alpha - 1)\bigr)^2 - 4\alpha\beta(\alpha\beta - 1).
\end{aligned}$$
Setting $c = \beta(2\alpha - 1)$ yields $c_1 = -4\alpha\beta(\alpha\beta - 1) < 0$ identically!

By the classical Schur–Cohn criterion for a monic quadratic $p(z) = z^2 - T z + D$ with $|D| < 1$ (Marden, *Geometry of Polynomials*, §42), both roots lie in $\{|z| < 1\}$ iff $|T - \overline{T} D| < 1 - |D|^2$, and if $|T - \overline{T} D| > 1 - |D|^2$ (equivalently $P_{\mathrm{SC}} < 0$), then $p(z)$ has strictly one root with $|z| > 1$ and one root with $|z| < 1$. Because $|D|^2 = O(t) \to 0$ and $P_{\mathrm{SC}}(\alpha, \beta; t) = -4\alpha\beta(\alpha\beta - 1) t + O(t^2) < 0$ for all sufficiently small rational $t = \delta^2 > 0$, both (PD3O) and (PDDY) diverge exponentially.

**Part 2.** Direct algebra gives $\frac{1}{\alpha} - \frac{\alpha^2}{3\alpha^2 - 3\alpha + 1} = \frac{3\alpha^2 - 3\alpha + 1 - \alpha^3}{\alpha(3\alpha^2 - 3\alpha + 1)} = \frac{(1 - \alpha)^3}{\alpha(3\alpha^2 - 3\alpha + 1)} > 0$. Setting $r = \sqrt{1 - \alpha} \in (0, \frac{1}{2})$ (so $\alpha = 1 - r^2$):
$$\beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha) - \frac{1}{\alpha} = \frac{1 + 4r}{(1 + r)^2} - \frac{1}{(1 - r)(1 + r)} = \frac{(1 + 4r)(1 - r) - (1 + r)}{(1 + r)^2(1 - r)} = \frac{2r(1 - 2r)}{\alpha(1 + r)} > 0.$$

**Part 3.** For $C = \frac{3}{4}(I_2 - J)$ and any $x \in \mathbb{R}^2$: $\langle Cx, x\rangle = \frac{3}{4}\|x\|^2$ and $\|Cx\|^2 = \frac{9}{8}\|x\|^2$, so $\langle Cx, x\rangle = \frac{2}{3}\|Cx\|^2 = \frac{1}{L}\|Cx\|^2$ with $L = \frac{3}{2} = 2\alpha$ (exact cocoercivity). For $A_g = -\frac{1}{2} J$ and $A_h = \frac{1}{3} J$, the KKT equations $0 = (-\frac{1}{2}J + \frac{3}{4}(I_2 - J)) x + s$ and $0 = \frac{1}{3} J s - x$ give $s = -3 J x$ and $(\frac{3}{4} I_2 - \frac{17}{4} J) x = 0$, whose determinant is $\frac{298}{16} > 0$, so $(0, 0)$ is the unique solution. At $\beta = \frac{53}{40}$, exact rational arithmetic (verified in `verify.py`) yields $|D|^2 = \frac{1521}{34418} < 1$ and $(1 - |D|^2)^2 - |T - \overline{T} D|^2 = -\frac{39610133}{5922993620} < 0$, certifying an eigenvalue $|z| > 1$ for (PD3O) (and by Theorem 3(2), for (PDDY) on $(J_G^\top, J_H^\top, Q^\top, I_2)$). $\square$

---

## 7. Honest Scope, Quantitative Summary, and Open Questions

| Regime ($\alpha = \tau L/2$) | Yan (2018) PD3O | Yan & Li (2024) PDDY | Dai & Yan (2026) PDDY | **Theorem 1 (Certified PD3O)** | **Theorem 5 (Monotone Upper Bound)** | **Theorem 4(b) (2D Convex Frontier)** | **Theorem 4(a) (1D / PAPC)** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $\alpha = 0$ (PDHG) | $1.0000$ | $1.3333$ | $1.3333$ | **$1.3333$ (exact)** | $1.3333$ | $1.3333$ | $1.3333$ |
| $\alpha = 1/4$ | $1.0000$ | $1.2727$ | $1.2915$ | **$1.3333$ (exact)** | $1.3333$ | $1.3333$ | $1.3333$ |
| $\alpha = 1/2$ | $1.0000$ | $1.2000$ | $1.2361$ | **$1.3333$ (exact)** | $1.3333$ | $1.3333$ | $1.3333$ |
| $\alpha = 2/3$ | $1.0000$ | $1.1429$ | $1.1861$ | **$1.3333$ (exact)** | $1.3333$ | $1.3333$ | $1.3333$ |
| $\alpha = 3/4$ | $1.0000$ | $1.1111$ | $1.1547$ | **$1.2857$** ($9/7$) | $1.3333$ ($\le 1.325$ non-sym.) | $1.3333$ | $1.3333$ |
| $\alpha = 4/5$ | $1.0000$ | $1.0909$ | $1.1328$ | **$1.2308$** ($16/13$) | $1.2500$ ($5/4$) | $1.3316$ | $1.3333$ |
| $\alpha = 9/10$ | $1.0000$ | $1.0476$ | $1.0787$ | **$1.1096$** ($81/73$) | $1.1111$ ($10/9$) | $1.3073$ | $1.3333$ |
| $\alpha = 39/40$ (Dai–Yan §6) | $1.0000$ | $1.0123$ | $1.0233$ | **$1.0256$** ($1521/1483$) | $1.02564$ ($40/39$) | $1.2171$ | $1.3333$ |
| **Total Area on $[0, 1)$** | $1.000000$ | $1.189070$ | $1.216395$ | **$1.283869$** | $1.287682$ | $1.323488$ | $1.333333$ |

### Explicit Scope Boundaries & Remaining Open Questions
1. **Exact sharp closure on $\alpha \in [0, \frac{2}{3}]$:** On the entire interval $\alpha \in [0, \frac{2}{3}]$ ($\tau \le \frac{4}{3L}$), Theorem 1 matches the universal 1D/PDHG ceiling $\beta < \frac{4}{3}$ with zero gap; here $\beta < \frac{4}{3}$ is both necessary and sufficient across all problem subclasses.
2. **Narrow residual bands on $\alpha \in (\frac{2}{3}, 1)$:**
   - For **general monotone inclusions** $(A_g, A_h, C) \in \mathcal{M}_0 \times \mathcal{M}_0 \times \mathcal{C}_{1/L}$, Theorem 5 establishes $\beta \le \min(\frac{4}{3}, \frac{1}{\alpha})$ as a **necessary upper bound** (not an if-and-only-if frontier), bracketing the exact universal PD3O frontier inside the narrow band $\bigl[\beta_{\mathrm{PD3O}}(\alpha),\; \min(\frac{4}{3}, \frac{1}{\alpha})\bigr]$ (total area gap $0.003813$, and width $O((1-\alpha)^3)$ as $\alpha \to 1^-$; moreover Theorem 5(3) proves the monotone-inclusion frontier already drops strictly below $\frac{4}{3}$ at $\alpha = \frac{3}{4}$). Closing this thin band on $(\frac{2}{3}, 1)$ remains open.
   - For **convex composite optimization** (OPT) ($A_g = \partial g, A_h = \partial h^*, C = \nabla f$), our results bracket the exact universal PD3O frontier inside $\bigl[\beta_{\mathrm{PD3O}}(\alpha),\; \beta_{\mathrm{2D}}^{\mathrm{conv}}(\alpha)\bigr]$. Whether convex subdifferential 3-cyclic monotonicity / function-value inequalities yield a strictly larger certified region for convex optimization than for general monotone inclusions on $\alpha \in (\frac{3}{4}, 1)$ remains an explicit open problem.
3. **PDDY / AFBA beyond Dai & Yan (2026):** Theorem 1's primal-history Lyapunov applies specifically to standard primal (PD3O). While Theorems 3–5 prove that (PD3O) and (PDDY) share identical spectra on all linear convex instances and identical 1D / 2D-convex / 2D-monotone instability bounds, proving a nonlinear Lyapunov for (PDDY) / (AFBA) exceeding Dai & Yan (2026)'s $\beta_{\mathrm{DY26}}(\alpha)$ remains open.
4. **Boundary behavior at $\beta = \beta_{\mathrm{PD3O}}(\alpha)$:** Theorem 1 requires strict inequality $\beta < \beta_{\mathrm{PD3O}}(\alpha)$ (at $\beta = \frac{4}{3}$, Theorem 4(a) exhibits a persistent period-2 non-convergent orbit). In Theorem 2, the $O(1/K)$ gap bound holds pointwise for each fixed $(x, s)$ (and uniformly on bounded test sets).

---

## 8. Machine Verification

All algebraic identities, exact polynomial factorizations, Bernstein positivity certificates, inverse-free block matrix factorizations (including singular projections and rectangular $A$), 1D Jury corner proofs, 2D rational Pythagorean instability witnesses, exact degree-8 Schur–Cohn polynomials, rational sub-$\frac{4}{3}$ non-symmetric cocoercive witnesses, exact trajectory replays of (PD3O) and (PDDY), and outward-rounded pure-rational area intervals are independently verified in exact rational arithmetic (`fractions.Fraction` and `int`, zero floating-point operations, zero `assert` statements, `-I -O` safe) by `verify.py`.
