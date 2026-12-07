# Exact Stability Frontier, Tight Contraction Factors, Super-Over-Relaxation, and Minimax Uniqueness for the Alvarez–Attouch Inertial Proximal Point Algorithm

## 1. Problem Formulation, Pedigree, and Summary of Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$. For $\mu \ge 0$, let $\mathcal{M}_\mu(\mathcal{H})$ denote the class of maximally monotone, $\mu$-strongly monotone set-valued operators $A \colon \mathcal{H} \rightrightarrows \mathcal{H}$ admitting a zero $x_\star \in A^{-1}(0)$, i.e.,
$$\langle u - v, x - y \rangle \ge \mu \|x - y\|^2 \qquad \forall (x, u), (y, v) \in \operatorname{gra}(A).$$
We write $\partial \mathcal{F}_{\mu, \infty}(\mathcal{H}) \subset \mathcal{M}_\mu(\mathcal{H})$ for the cyclically monotone subclass of subdifferentials $A = \partial f$ of proper, closed, $\mu$-strongly convex functions $f \colon \mathcal{H} \to (-\infty, +\infty]$. Given a step size $\gamma > 0$, the resolvent $J_{\gamma A} := (I + \gamma A)^{-1} \colon \mathcal{H} \to \mathcal{H}$ is single-valued with full domain, and we set the dimensionless strong-monotonicity parameter $\tau := \gamma \mu \ge 0$.

In their foundational paper, **Alvarez and Attouch (2001)** (*Set-Valued Analysis*, Vol. 9, Issue 1–2, pp. 3–11; DOI `10.1023/A:1011253113155`) introduced the **Inertial Proximal Point Algorithm (iPPA)** by implicit discretization of a second-order damped oscillator:
$$y_k = x_k + \alpha (x_k - x_{k-1}), \qquad x_{k+1} = J_{\gamma A}(y_k). \tag{iPPA}$$
To guarantee weak convergence of $(x_k)$ to a zero of $A \in \mathcal{M}_0(\mathcal{H})$ with constant inertia $\alpha \ge 0$, Alvarez and Attouch established the celebrated **$\alpha < 1/3$** threshold. Subsequent works—notably **Alvarez (2004)** (*SIOPT* 14(3):773–782), **Iutzeler and Hendrickx (2019)** (*Optim. Methods Softw.* 34(2):383–405, `arXiv:1603.05398v3`, Lemma 2), **Attouch and Cabot (2020)** (*Math. Program.* 184(1–2):243–287), **Maulén, Fierro, and Peypouquet (2024)** (*Set-Valued Var. Anal.* 32:10, `arXiv:2210.03791v4`, Remark 1 eq. `(E:H2_constant)`), and **Cortild and Peypouquet (2025)** (*J. Optim. Theory Appl.* 204, `doi:10.1007/s10957-024-02600-5`, §§3.1–3.2, who also tested sharpness numerically via planar rotations)—extended iPPA to the **Relaxed Inertial Proximal Point Algorithm (RIPA)** (equivalently, **Inertial Krasnosel'skii–Mann (iKM)** for the reflected resolvent $T = 2 J_{\gamma A} - I$ with relaxation parameter $\lambda = \rho/2$):
$$y_k = x_k + \alpha (x_k - x_{k-1}), \qquad z_k = J_{\gamma A}(y_k), \qquad x_{k+1} = (1 - \rho) y_k + \rho z_k, \tag{RIPA}$$
proving weak convergence for $\alpha \in [0, 1)$ and $\rho \in (0, 2)$ under the sufficient condition
$$\rho < \rho_{\mathrm{crit}}(\alpha) := \frac{2(1 - \alpha)^2}{1 - \alpha + 2\alpha^2}. \tag{1}$$
At $\rho = 1$, (1) specializes exactly to Alvarez and Attouch's condition $\alpha < 1/3$.

Despite over 1,000 citations to Alvarez and Attouch (2001) and a large literature on relaxed inertial splittings, four fundamental exactness questions remained open:

1. **Sharpness of $\alpha < 1/3$ and the full $(\alpha, \rho)$-plane stability frontier on $\mathcal{M}_0$:** Is (1) sharp for general maximally monotone operators, what happens *at* the critical curve $\rho = \rho_{\mathrm{crit}}(\alpha)$ (including $\alpha = 1/3, \rho = 1$), and what happens for negative inertia $\alpha < 0$?
2. **Exact worst-case contraction factor and optimal inertia of Alvarez–Attouch iPPA on $\mathcal{M}_\mu$ ($\mu > 0$):** What is the exact tight contraction factor $r_{\mathrm{iPPA}}(\alpha, \tau)$ over all nonlinear $A \in \mathcal{M}_\mu$, what is the exact stability interval for $\alpha$, and does inertia accelerate unrelaxed PPA on $\mathcal{M}_\mu$?
3. **Joint $(\alpha, \rho)$ and multi-step stationary minimax optimality on $\mathcal{M}_\mu$:** Can combining inertia $\alpha \neq 0$ with relaxation $\rho$—or using arbitrary $m$-step stationary linear memory—improve upon memoryless over-relaxed PPA ($\alpha = 0$, $\rho^* = \frac{2(1+\tau)}{1+2\tau}$, rate $\frac{1}{1+2\tau}$)?
4. **Exact cyclic-monotonicity dichotomy ($\partial \mathcal{F}_{\mu, \infty}$ vs. $\mathcal{M}_\mu$):** How does the exact same iPPA recursion behave when cyclic monotonicity is enforced versus dropped?

### Main Results Overview

- **Theorem 1 (Complete $(\alpha, \rho)$-Plane Weak-Convergence & Stability Classification on $\mathcal{M}_0$, plus Super-Over-Relaxation beyond $\rho = 2$):**
  1. *Interior weak convergence & new negative-inertia super-over-relaxation zone:* For every $\alpha \in (-1, 1)$ and $0 < \rho < \rho_{\mathrm{crit}}(\alpha) = \frac{2(1-\alpha)^2}{1-\alpha+2\alpha^2}$, an explicit positive-definite quadratic Lyapunov function $\tilde{V}_k$ certifies $\min_{1 \le k \le N} \|y_k - J_{\gamma A}(y_k)\|^2 = O(1/N)$ and weak convergence of $(x_k)$ to a zero of $A$ for every $A \in \mathcal{M}_0(\mathcal{H})$ and every initialization $(x_0, x_{-1}) \in \mathcal{H}^2$. Remarkably, **negative inertia $\alpha \in (-1, 0)$ breaks the classical $\rho < 2$ Krasnosel'skii–Mann / Eckstein–Bertsekas relaxation barrier**, pushing the rigorous nonlinear weak-convergence ceiling up to
     $$\max_{\alpha \in (-1, 1)} \rho_{\mathrm{crit}}(\alpha) = \rho_{\mathrm{crit}}\!\left(-\frac{1}{3}\right) = \frac{16}{7} \approx 2.2857 > 2.$$
  2. *Exact critical-curve weak convergence:* For every $\alpha \in (-1, 1) \setminus \{0\}$ **at** the exact boundary $\rho = \rho_{\mathrm{crit}}(\alpha)$—including Alvarez–Attouch's critical endpoint $(\alpha, \rho) = (1/3, 1)$ and the super-over-relaxation peak $(-1/3, 16/7)$—an exact rank-1 second-difference Lyapunov identity
     $$\tilde{V}_k(x_\star) - \tilde{V}_{k+1}(x_\star) + 2\rho\big(\|z_k - x_\star\|^2 - \langle y_k - x_\star, z_k - x_\star\rangle\big) = \frac{\alpha^2(1+\alpha)}{(1-\alpha)^2} \|x_{k+1} - 2x_k + x_{k-1}\|^2 \ge 0$$
     combined with Landau–Kolmogorov telescoping and Opial's lemma proves **weak convergence** of $(x_k)$ to a zero of $A$ for every $A \in \mathcal{M}_0(\mathcal{H})$ (whereas $(0, 2)$ fails via period-2 oscillation on $A = N_{\{0\}}$).
  3. *Exact sharpness / exponential divergence outside:* For every $(\alpha, \rho) \in \mathbb{R}^2$ outside $\{(\alpha, \rho) : -1 < \alpha < 1,\; 0 < \rho \le \rho_{\mathrm{crit}}(\alpha)\}$ (excluding the degenerate decoupling line $\alpha = -1, \rho \in (0, 2]$ and the frozen line $\rho = 0$), an explicit 1D or 2D linear operator $A \in \mathcal{M}_0(\mathbb{R}^2)$ yields **full-sequence exponential divergence** $\|x_k - x_\star\| \to \infty$ even from the standard initialization $x_0 = x_{-1} \neq 0$, proved via an exact two-term Schur–Cohn polynomial identity and strict root-modulus dominance. In particular, the Alvarez–Attouch $1/3$ barrier and the Iutzeler–Hendrickx / Maulén–Fierro–Peypouquet / Cortild–Peypouquet positive-inertia curve (1) are **analytically sharp** (complementing the numerical planar-rotation tests of Cortild & Peypouquet 2025).

- **Theorem 2 (Exact Tight Contraction Factor, Optimal Inertia, and Super-Unit Inertia for Alvarez–Attouch iPPA on $\mathcal{M}_\mu$, $\tau = \gamma\mu > 0$):**
  For unrelaxed iPPA ($\rho = 1$) on $\mathcal{M}_\mu(\mathcal{H})$ ($\tau > 0$):
  1. *Exact stability interval:* $(x_k)$ converges linearly for all $A \in \mathcal{M}_\mu(\mathcal{H})$ if and only if
     $$\alpha \in \big(\alpha_{\min}(\tau),\; \alpha_{\max}(\tau)\big) := \left(-1 - \frac{\tau}{2},\; \frac{3 + 4\tau + 2\sqrt{2\tau(3 + 2\tau)}}{9}\right).$$
     For $\tau > 1/2$, $\alpha_{\max}(\tau) > 1$ (*super-unit inertia* converges linearly on all of $\mathcal{M}_\mu$). In contrast to $\tau = 0$, at the exact endpoints $\alpha = \alpha_{\min}(\tau)$ and $\alpha = \alpha_{\max}(\tau)$ ($\tau > 0$), convergence **fails** via sustained oscillations on $A = \mu I$ and $A = \mu I + \omega_\star J$, respectively (a pure eigenmode yields a constant-radius orbit on the real lifted iteration matrix, while standard initialization $x_0 = x_{-1}$ approaches it up to a decaying transient).
  2. *Exact two-regime contraction factor:* With transition point $\alpha_{\mathrm{trans}}(\tau) := \frac{5 + 8\tau - 4\sqrt{(1+\tau)(1+4\tau)}}{3} \in (0, 1/3)$, the exact worst-case 1-step quadratic-Lyapunov contraction factor (which equals the exact worst-case asymptotic root-convergence factor $\sup_{A \in \mathcal{M}_\mu} \limsup_{k\to\infty} \|x_k - x_\star\|^{1/k}$) is
     $$r_{\mathrm{iPPA}}(\alpha, \tau) = \begin{cases} \dfrac{|1+\alpha| + \sqrt{(1+\alpha)^2 - 4\alpha(1+\tau)}}{2(1+\tau)}, & \alpha \in \big(\alpha_{\min}(\tau),\; \alpha_{\mathrm{trans}}(\tau)\big], \\[10pt] \sqrt{\dfrac{8\alpha^2}{8\alpha(1+\tau) - (1+\alpha)^2}}, & \alpha \in \big[\alpha_{\mathrm{trans}}(\tau),\; \alpha_{\max}(\tau)\big). \end{cases}$$
     The nonlinear upper bound on the skew branch is certified by a **one-line rank-1 perfect-square Lyapunov identity**, and on the real branch by an explicit rank-2 sum-of-squares Lyapunov identity (collapsing to rank 1 at $\alpha = -1$ and continuously at $\alpha = \alpha_{\mathrm{trans}}(\tau)$). Both branches are matched identically by 1D $A = \mu I$ and 2D $A = \mu I + \omega_\star(\alpha, \tau) J$.
  3. *Unique optimal inertia:* Minimizing $r_{\mathrm{iPPA}}(\alpha, \tau)$ over $\alpha$ yields the unique interior minimizer
     $$\alpha^*(\tau) = \frac{1}{3 + 4\tau} \in \left(\alpha_{\mathrm{trans}}(\tau),\; \frac{1}{3}\right), \qquad r_{\mathrm{iPPA}}^*(\tau) = \frac{1}{\sqrt{(1+\tau)(1+2\tau)}},$$
     strictly accelerating non-inertial PPA ($r_{\mathrm{PPA}}(\tau) = \frac{1}{1+\tau}$) for every $\tau > 0$ (asymptotically a $3/2\times$ rate-constant speedup as $\tau \to 0^+$ and a $2\times$ squared-rate speedup as $\tau \to \infty$).

- **Theorem 3 (Joint $(\alpha, \rho)$ and Arbitrary-Memory Transfer-Function Minimax Uniqueness via the Schwarz Lemma — "No Double Acceleration"):**
  For every $\tau = \gamma\mu > 0$ and every causal, fixed-point-consistent, finite-memory stationary linear-feedback single-resolvent method (with open-loop transfer function $H(z)$ and minimal closed-loop realization $T_{\mathrm{min}}(A)$), the worst-case closed-loop spectral radius over 2D linear operators $\{A = \mu I + \omega J : \omega \in \mathbb{R}\} \cup \{N_{\{0\}}\} \subset \mathcal{M}_\mu(\mathbb{R}^2)$ satisfies
  $$\sup_{A} \rho_{\mathrm{spec}}\!\big(T(A)\big) \ge \sup_{A} \rho_{\mathrm{spec}}\!\big(T_{\mathrm{min}}(A)\big) \ge \frac{1}{1 + 2\tau},$$
  matching the disk-minimax numerical bound of Azizian et al. (*AISTATS* 2020, §4.3) applied to $B = I - J_{\gamma A}$ and the resolvent contraction geometry of Park & Ryu (*ICML* 2022, `arXiv:2201.11413v2`, Lemma 2.1 & Corollary D.1). Our Schwarz-Lemma proof establishes the **exact transfer-function equality characterization**: equality for the minimal realization holds **if and only if** the transfer function is $H^*(z) = \frac{2(1+\tau)}{(1+2\tau)z + 1}$ (and for a full-state realization iff its transfer function is $H^*$ and every unobservable/uncontrollable hidden mode has modulus $\le \frac{1}{1+2\tau}$). Within the $m$-step Relaxed Inertial PPA family (m-RIPA), equality holds **uniquely** for memoryless pure over-relaxed PPA ($\alpha = 0$, $\rho^*(\tau) = \frac{2(1+\tau)}{1+2\tau}$), whose global nonlinear contraction $\|x_{k+1} - x_\star\|^2 \le \frac{1}{(1+2\tau)^2}\|x_k - x_\star\|^2$ holds with zero slack across $\mathcal{M}_\mu(\mathcal{H})$. On $\mathcal{M}_\mu$, we obtain the exact contraction hierarchy:
  $$\frac{1}{1 + 2\tau} \;<\; \frac{1}{\sqrt{(1+\tau)(1+2\tau)}} \;<\; \frac{1}{1 + \tau} \qquad \forall \tau > 0.$$

- **Theorem 4 (Exact Cyclic-Monotonicity Dichotomy: $\partial \mathcal{F}_{\mu, \infty}$ vs. $\mathcal{M}_\mu$):**
  Via the Moreau envelope $f_\gamma$ ($L_{\mathrm{env}} = 1/\gamma$, $\mu_{\mathrm{env}} = \mu/(1+\tau)$), unrelaxed iPPA on $A = \partial f \in \partial \mathcal{F}_{\mu, \infty}$ coincides with exact-prox Catalyst / constant-momentum Nesterov Accelerated Gradient on $f_\gamma$ (Lin, Mairal & Harchaoui, *JMLR* 18(212):1–54, 2018, §2 & Appendix B.2), where $\alpha_{\mathrm{NAG}}(\tau) = \frac{\sqrt{1+\tau}-\sqrt{\tau}}{\sqrt{1+\tau}+\sqrt{\tau}}$ yields the uniform worst-case squared-distance / Lyapunov contraction factor $1 - \sqrt{\frac{\tau}{1+\tau}}$ across $\mathcal{F}_{\mu, \infty}(\mathcal{H})$ (strictly smaller than optimal over-relaxed PPA's uniform worst-case squared-distance guarantee $\frac{1}{(1+2\tau)^2}$ for all $\tau < 0.09574\dots$). Yet at that exact same $\alpha_{\mathrm{NAG}}(\tau)$, iPPA **diverges exponentially** on $\mathcal{M}_\mu(\mathbb{R}^2)$ for every $\tau \in (0, \tau_{\mathrm{div}})$ ($\tau_{\mathrm{div}} \approx 0.09383632$), witnessed cleanly in exact rational arithmetic at the Pythagorean point $\tau = \frac{49}{576}, \alpha_{\mathrm{NAG}} = \frac{9}{16}$.

---

## 2. Preliminaries: Resolvent Interpolation, Spectral Geometry, and Self-Contained Schur–Cohn Lemma

Without loss of generality, by translating $x \mapsto x - x_\star$ and replacing $A(\cdot)$ with $A(\cdot + x_\star)$, we assume $0 \in A(0)$ (so $x_\star = 0$).

### Lemma 2.1 (Resolvent Inequality and 2D Linear Skew-Symmetric Family)
Let $A \in \mathcal{M}_\mu(\mathcal{H})$ with $0 \in A(0)$, $\gamma > 0$, $\tau := \gamma\mu \ge 0$, and $z = J_{\gamma A}(y)$.
1. Since $(y - z)/\gamma \in A(z)$ and $0 \in A(0)$, $\mu$-strong monotonicity yields the exact resolvent inequality
   $$(1 + \tau) \|z\|^2 - \langle y, z \rangle \le 0. \tag{2}$$
2. Conversely, for every $\omega \in \mathbb{R}$, the 2D linear operator $A_\omega := \mu I + \omega J \colon \mathbb{R}^2 \to \mathbb{R}^2$, where $J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$ satisfies $J^\top = -J$ and $J^2 = -I$, belongs to $\mathcal{M}_\mu(\mathbb{R}^2)$ with unique zero $0$ (for $\mu > 0$ or $\omega \neq 0$). Identifying $\mathbb{R}^2 \cong \mathbb{C}$ via $(u_1, u_2) \leftrightarrow u_1 + i u_2$ (so $J$ is multiplication by $i$), the resolvent $J_{\gamma A_\omega}$ acts as multiplication by the complex scalar
   $$r(t) := \frac{1}{1 + \tau + i t}, \qquad t := \gamma \omega \in \mathbb{R}. \tag{3}$$
   As $t$ varies over $\mathbb{R} \cup \{\infty\}$, $r(t)$ traces the entire boundary circle $\partial \mathcal{D}_\tau$ of the closed disk
   $$\mathcal{D}_\tau := \left\{ r \in \mathbb{C} : (1+\tau)|r|^2 \le \operatorname{Re}(r) \right\} = \left\{ r \in \mathbb{C} : \left|r - \frac{1}{2(1+\tau)}\right| \le \frac{1}{2(1+\tau)} \right\},$$
   with $r(0) = \frac{1}{1+\tau}$ corresponding to $A_0 = \mu I$ and $r(\infty) = 0$ corresponding to the normal cone $N_{\{0\}} \in \mathcal{M}_\mu(\mathbb{R}^2)$ (or the limit $\omega \to \infty$). Under (RIPA) with $A = A_\omega$, the complex iterate $x_k \in \mathbb{C}$ satisfies the second-order linear recurrence
   $$x_{k+1} = m(t)\big((1 + \alpha) x_k - \alpha x_{k-1}\big), \qquad m(t) := (1 - \rho) + \rho r(t), \tag{4}$$
   whose characteristic polynomial is
   $$p_{t}(z) := z^2 - m(t)(1 + \alpha) z + m(t)\alpha = 0. \tag{5}$$

*Proof.* Part (1) is immediate from $\langle (y-z)/\gamma, z \rangle \ge \mu\|z\|^2$. Part (2) follows directly from $\langle A_\omega x, x \rangle = \mu \|x\|^2$ (since $\langle J x, x \rangle = 0$) and $(I + \gamma(\mu I + \omega J))^{-1} = ((1+\tau)I + t J)^{-1}$, which in $\mathbb{C}$ is multiplication by $(1 + \tau + i t)^{-1}$. $\square$

### Lemma 2.2 (Self-Contained Quadratic Schur–Cohn Instability Criterion)
Let $z^2 + b z + c = 0$ ($b, c \in \mathbb{C}$) have roots $z_1, z_2 \in \mathbb{C}$, and define
$$\Delta_1 := 1 - |c|^2, \qquad \Delta_2 := (1 - |c|^2)^2 - |b - \bar{b} c|^2.$$
If $\Delta_2 < 0$, then $\max(|z_1|, |z_2|) > 1$.

*Proof.* Write $b = -(z_1 + z_2)$ and $c = z_1 z_2$, and set $r_1 := |z_1|$, $r_2 := |z_2|$. Observe that
$$b - \bar{b} c = -(z_1 + z_2) + (\bar{z}_1 + \bar{z}_2) z_1 z_2 = -z_1(1 - r_2^2) - z_2(1 - r_1^2).$$
Suppose for contradiction that $r_1 \le 1$ and $r_2 \le 1$. Then $1 - r_1^2 \ge 0$, $1 - r_2^2 \ge 0$, and $1 - r_1^2 r_2^2 \ge 0$, so the triangle inequality gives
$$|b - \bar{b} c| \le r_1(1 - r_2^2) + r_2(1 - r_1^2).$$
Using the algebraic identity
$$(1 - r_1^2 r_2^2) - \big(r_1(1 - r_2^2) + r_2(1 - r_1^2)\big) = (1 - r_1)(1 - r_2)(1 + r_1 r_2) \ge 0,$$
we obtain $0 \le |b - \bar{b} c| \le 1 - r_1^2 r_2^2 = 1 - |c|^2$, hence $\Delta_2 = (1 - |c|^2)^2 - |b - \bar{b} c|^2 \ge 0$, contradicting $\Delta_2 < 0$. $\square$

### Lemma 2.3 (Non-Degeneracy and Strict-Dominance Divergence from $x_0 = x_{-1} \neq 0$)
In (4) with $\rho \neq 0$ and either $t \neq 0$ (any $\tau \ge 0$) or $\tau > 0$ (any $t \in \mathbb{R}$), let $z_1, z_2 \in \mathbb{C}$ be the roots of $p_t(z) = 0$ ordered with $|z_1| \ge |z_2|$, and suppose $|z_1| > 1$. Starting from $x_0 = x_{-1} = 1 \in \mathbb{C}$:
1. *(Exponential unboundedness in all cases):* $\limsup_{k \to \infty} |x_k|^{1/k} = |z_1| > 1$ (specifically, $\max(|x_k|, |x_{k+1}|) = \Omega(|z_1|^k)$ for all $k \ge 0$).
2. *(Full-sequence exponential divergence under strict dominance or repeated root):* Whenever $|z_1| > |z_2|$ (including $z_2 = 0$) or $z_1 = z_2$, we have the stronger full-sequence divergence $|x_k| \to \infty$ with $\lim_{k\to\infty} |x_k|^{1/k} = |z_1| > 1$.
3. *(Automatic strict dominance for skew witnesses):* Whenever $\alpha \notin \{-1, 0\}$ and $\operatorname{Im}(m(t)) \neq 0$ (which holds for every $\rho \neq 0$ and $t \neq 0$), the roots automatically satisfy $|z_1| > |z_2|$, hence $|x_k| \to \infty$ at rate $|z_1|^k$.

*(Remark: when $|z_1| = |z_2| > 1$ with $z_1 \neq z_2$ on a real multiplier $m$, $x_k$ is exponentially unbounded with $\limsup |x_k|^{1/k} = |z_1| > 1$ but need not satisfy $|x_k| \to \infty$: for example, at $\tau = 1/2, \rho = 1, \alpha = 2, A = \mu I$, $x_{k+1} = 2x_k - \frac{4}{3} x_{k-1}$ has roots $1 \pm i/\sqrt{3}$ of modulus $2/\sqrt{3} > 1$ with $x_{2+6j} = 0$ for every $j \ge 0$.)*

*Proof.* Substituting $z = 1$ into (5) yields $p_t(1) = 1 - m(t) = \rho(1 - r(t)) = \rho \frac{\tau + it}{1 + \tau + it} \neq 0$, so $z_1 \neq 1$ and $z_2 \neq 1$.
- If $z_2 = 0$, then $\alpha m(t) = 0$ and $z_1 = (1+\alpha)m(t)$, so (4) reduces to $x_{k+1} = z_1 x_k$ for $k \ge 0$, giving $x_k = z_1^k$ and $|x_k| = |z_1|^k \to \infty$.
- If $z_1 = z_2$ (a nonzero double root), then $x_k = (c_0 + c_1 k) z_1^k$ with $c_0 = x_0 = 1$ and $x_{-1} = (1 - c_1) z_1^{-1} = 1 \implies c_1 = 1 - z_1 \neq 0$, so $|x_k| \sim |1 - z_1|\, k |z_1|^k \to \infty$.
- If $z_1 \neq z_2$ are both nonzero, write $x_k = \beta_1 z_1^k + \beta_2 z_2^k$. The initial conditions $x_0 = x_{-1} = 1$ give $\beta_1 + \beta_2 = 1$ and $\beta_1 z_1^{-1} + \beta_2 z_2^{-1} = 1$, uniquely solving to
  $$\beta_1 = \frac{z_1(1 - z_2)}{z_1 - z_2} \neq 0, \qquad \beta_2 = \frac{z_2(z_1 - 1)}{z_1 - z_2} \neq 0.$$
  Since $\begin{pmatrix} x_k \\ x_{k+1} \end{pmatrix} = V \begin{pmatrix} \beta_1 z_1^k \\ \beta_2 z_2^k \end{pmatrix}$ with invertible Vandermonde matrix $V = \begin{pmatrix} 1 & 1 \\ z_1 & z_2 \end{pmatrix}$, we have $\max(|x_k|, |x_{k+1}|) \ge \|V^{-1}\|_\infty^{-1} |\beta_1|\, |z_1|^k$ for all $k \ge 0$, proving (1). If $|z_1| > |z_2|$, then $|x_k| \sim |\beta_1|\, |z_1|^k \to \infty$, proving (2).
- For (3), suppose for contradiction that $|z_1| = |z_2| > 0$. Writing $z_1/z_2 = e^{i\theta}$, we get $\frac{(z_1 + z_2)^2}{z_1 z_2} = e^{i\theta} + 2 + e^{-i\theta} = 2 + 2\cos\theta \in \mathbb{R}$. By Vieta's formulas on (5), $\frac{(z_1 + z_2)^2}{z_1 z_2} = \frac{(1+\alpha)^2 m(t)}{\alpha}$. Since $\alpha \notin \{-1, 0\}$ and $\operatorname{Im}(m(t)) \neq 0$, this right-hand side is nonreal, a contradiction. Hence $|z_1| > |z_2|$. $\square$

---

## 3. Theorem 1: Complete Exact $(\alpha, \rho)$-Plane Stability & Weak-Convergence Classification on $\mathcal{M}_0$

Define the critical relaxation curve
$$\rho_{\mathrm{crit}}(\alpha) := \frac{2(1 - \alpha)^2}{1 - \alpha + 2\alpha^2}, \qquad \alpha \in (-1, 1).$$

### Theorem 1 (Exact Global Stability Frontier and Super-Over-Relaxation on $\mathcal{M}_0$)
Consider (RIPA) with constant $(\alpha, \rho) \in \mathbb{R}^2$ on $\mathcal{M}_0(\mathcal{H})$ ($\mu = 0$).

**(a) Interior weak convergence, $O(1/N)$ residual rate, and super-over-relaxation ($\rho > 2$):**
For every $\alpha \in (-1, 1)$ and $0 < \rho < \rho_{\mathrm{crit}}(\alpha)$, set
$$s^* := \frac{(1 + \alpha)\big(2(1 - \alpha) - \rho(1 - 2\alpha)\big)}{2\rho}, \qquad c^* := s^* - \alpha,$$
and define the quadratic Lyapunov function
$$\tilde{V}_k(x_\star) := \|x_k - x_\star\|^2 - \alpha \|x_{k-1} - x_\star\|^2 + s^* \|x_k - x_{k-1}\|^2 = \begin{pmatrix} x_k - x_\star \\ x_{k-1} - x_\star \end{pmatrix}^\top (\tilde{P} \otimes I) \begin{pmatrix} x_k - x_\star \\ x_{k-1} - x_\star \end{pmatrix},$$
with $\tilde{P} = \begin{pmatrix} 1 + \alpha + c^* & -\alpha - c^* \\ -\alpha - c^* & c^* \end{pmatrix}$. Then $\tilde{P} \succ 0$ and for every $A \in \mathcal{M}_0(\mathcal{H})$, $x_\star \in A^{-1}(0)$, and $k \ge 1$,
$$\tilde{V}_k(x_\star) - \tilde{V}_{k+1}(x_\star) + 2\rho\big(\|z_k - x_\star\|^2 - \langle y_k - x_\star, z_k - x_\star\rangle\big) = \begin{pmatrix} d_k \\ r_k \end{pmatrix}^\top (D(s^*) \otimes I) \begin{pmatrix} d_k \\ r_k \end{pmatrix}, \tag{6}$$
where $d_k := x_k - x_{k-1}$, $r_k := y_k - z_k$, and the $2 \times 2$ symmetric dissipation matrix
$$D(s) := \begin{pmatrix} (1+\alpha)\big((1-\alpha)s - \alpha\big) & \rho\alpha s \\ \rho\alpha s & \rho\big(2 - \rho(1 + s)\big) \end{pmatrix}$$
satisfies $D(s^*) \succ 0$ with exact determinant factorization
$$4 \det\!\big(D(s^*)\big) = (1+\alpha)\Big(2(1-\alpha)^2 - (1-\alpha+2\alpha^2)\rho\Big)\Big(2(1+\alpha) - (1+2\alpha)\rho\Big) > 0. \tag{7}$$
Consequently, $\sum_{k=1}^\infty (\|d_k\|^2 + \|r_k\|^2) < \infty$, $\min_{1 \le k \le N} \|y_k - J_{\gamma A}(y_k)\|^2 \le \frac{\tilde{V}_1(x_\star)}{\lambda_{\min}(D(s^*)) N}$, and $(x_k)$ converges weakly to a zero of $A$ for every initialization $(x_0, x_{-1}) \in \mathcal{H}^2$.
In particular, for every negative inertia $\alpha \in (-1, 0)$, $\rho_{\mathrm{crit}}(\alpha) > 2$, attaining its global maximum over $(-1, 1)$ at the negative mirror of Alvarez–Attouch's $+1/3$:
$$\max_{\alpha \in (-1, 1)} \rho_{\mathrm{crit}}(\alpha) = \rho_{\mathrm{crit}}\!\left(-\frac{1}{3}\right) = \frac{16}{7} > 2.$$

**(b) Exact weak convergence on the entire critical boundary $\rho = \rho_{\mathrm{crit}}(\alpha)$, $\alpha \in (-1, 1) \setminus \{0\}$:**
For every $\alpha \in (-1, 1) \setminus \{0\}$ and $\rho = \rho_{\mathrm{crit}}(\alpha)$ (including Alvarez–Attouch's critical point $(\alpha, \rho) = (1/3, 1)$ and the super-over-relaxation peak $(-1/3, 16/7)$), $s^* = \frac{\alpha(1+\alpha)}{1-\alpha}$, $\det(\tilde{P}) = \alpha^2 > 0$,
$$\tilde{V}_k(x_\star) = \frac{1-\alpha}{2}\|x_k - x_\star\|^2 + \frac{1}{2(1-\alpha)}\Big\|(1+\alpha)(x_k - x_\star) - 2\alpha(x_{k-1} - x_\star)\Big\|^2, \tag{8}$$
and (6) collapses to the exact rank-1 second-difference identity
$$\tilde{V}_k(x_\star) - \tilde{V}_{k+1}(x_\star) + 2\rho\big(\|z_k - x_\star\|^2 - \langle y_k - x_\star, z_k - x_\star\rangle\big) = \frac{\alpha^2(1+\alpha)}{(1-\alpha)^2}\big\|x_{k+1} - 2x_k + x_{k-1}\big\|^2 \ge 0. \tag{9}$$
For every $A \in \mathcal{M}_0(\mathcal{H})$ and every initialization $(x_0, x_{-1}) \in \mathcal{H}^2$, $(x_k)$ converges weakly to a zero of $A$.

**(c) Exact exterior divergence and boundary classification (sharpness of $\alpha < 1/3$ and (1)):**
1. *Exact two-term Schur–Cohn polynomial on $A_\omega = \omega J$ ($t = \gamma\omega \in \mathbb{R}$):* For every $(\alpha, \rho) \in \mathbb{R} \times (0, \infty)$, the Schur–Cohn determinant $\Delta_2(t)$ of (5) at $\tau = 0$ satisfies the exact identity
   $$(1 + t^2)^2 \Delta_2(t) = \rho t^2 \Bigg[ (1+\alpha)\Big(2(1-\alpha)^2 - (1-\alpha+2\alpha^2)\rho\Big) + \big(1 - \alpha(1-\rho)\big)^2\Big(2(1+\alpha) - (1+2\alpha)\rho\Big) t^2 \Bigg]. \tag{10}$$
2. *Strict exterior $(\alpha \in (-1, 1),\; \rho > \rho_{\mathrm{crit}}(\alpha))$:* The $t^2$-coefficient $c_1 := \rho(1+\alpha)(2(1-\alpha)^2 - (1-\alpha+2\alpha^2)\rho)$ is strictly negative. For $\alpha = 0$ ($\rho > 2$), $A = N_{\{0\}}$ directly gives $x_k = (1-\rho)^k x_0$ with $|1-\rho| = \rho - 1 > 1$. For $\alpha \in (-1, 1) \setminus \{0\}$, every $t > 0$ satisfying $c_1 + c_2 t^2 < 0$ (where $c_2 := \rho(1-\alpha(1-\rho))^2(2(1+\alpha)-(1+2\alpha)\rho)$) gives $\Delta_2(t) < 0$, so by Lemmas 2.2–2.3(2)–(3) (since $\alpha \notin \{-1, 0\}$ and $t > 0$), (RIPA) on $A_\omega = \omega J \in \mathcal{M}_0(\mathbb{R}^2)$ satisfies full-sequence exponential divergence $\|x_k\| \to \infty$ even from $x_0 = x_{-1} \neq 0$. In particular, for unrelaxed Alvarez–Attouch iPPA ($\rho = 1$), $c_1 = (1+\alpha)(1 - 3\alpha)$ and $c_2 = 1$, so every $\alpha \in (1/3, 1)$ diverges exponentially on $A_\omega = \omega J$ for all $0 < \gamma\omega < \sqrt{(1+\alpha)(3\alpha - 1)}$.
3. *$\alpha \ge 1$, any $\rho > 0$:* For $\alpha > 1$, $A = \epsilon I \in \mathcal{M}_0(\mathbb{R})$ with sufficiently small $\epsilon > 0$ ($m = 1 - \frac{\rho\gamma\epsilon}{1+\gamma\epsilon} \to 1^-$) yields two distinct positive real roots approaching $\alpha > 1$ and $1$ (strictly unequal moduli $|z_1| > |z_2|$, hence $\|x_k\| \to \infty$ by Lemma 2.3(2) even from $x_0 = x_{-1} \neq 0$); for $\alpha = 1$, $c_1 = -4\rho^2 < 0$ in (10), giving full-sequence exponential divergence $\|x_k\| \to \infty$ on $A_\omega = \omega J$ for every $\rho > 0$ and all sufficiently small $\omega > 0$ by Lemma 2.3(2)–(3).
4. *$\alpha < -1$, any $\rho > 0$:* On $A = \epsilon I \in \mathcal{M}_0(\mathbb{R})$ with small $\epsilon > 0$, $p_0(z) = z^2 - m(1+\alpha)z + m\alpha$ ($m \to 1^-$) has two real roots approaching $\alpha < -1$ and $1$ (strictly unequal moduli $|z_1| > |z_2|$, hence $\|x_k\| \to \infty$ by Lemma 2.3(2) even from $x_0 = x_{-1} \neq 0$).
5. *Non-positive relaxation rays ($\rho \le 0$, any $\alpha \in \mathbb{R}$):*
   - At $\rho = 0$, (RIPA) ignores $J_{\gamma A}$ entirely ($x_{k+1} = x_k + \alpha(x_k - x_{k-1})$), so standard initialization $x_0 = x_{-1} \neq x_\star$ freezes permanently at $x_k \equiv x_0 \neq x_\star$.
   - For every $\rho < 0$ and every $\alpha \in \mathbb{R}$, taking $A = \epsilon I \in \mathcal{M}_0(\mathbb{R})$ ($\epsilon > 0$) gives $m = 1 - \rho\frac{\gamma\epsilon}{1+\gamma\epsilon} > 1$, so $p_0(1) = 1 - m < 0$ while $p_0(+\infty) = +\infty$, forcing a real root $z_1 > 1$. When $\alpha \neq -1$, $z_1 + z_2 = (1+\alpha)m \neq 0$ guarantees $z_2 \neq -z_1$, so either $|z_1| > |z_2|$ (or $z_2 < -z_1$ is the strictly dominant root) giving $\|x_k\| \to \infty$ by Lemma 2.3(2); when $\alpha = -1$, $x_{k+1} = m x_{k-1}$ gives $x_{2k} = x_{2k-1} = m^k x_0$ from $x_0 = x_{-1}$, so $|x_k| = m^{\lfloor (k+1)/2 \rfloor}|x_0| \to \infty$.
6. *Degenerate boundary points ($\rho > 0$):*
   - $(\alpha, \rho) = (0, 2)$: $x_{k+1} = (2J_{\gamma A} - I) x_k$ fails to converge on $A = N_{\{0\}}$ ($x_k = (-1)^k x_0$) even from $x_0 = x_{-1} \neq 0$.
   - $\alpha = -1, \rho > 2$: $x_{k+1} = (1-\rho) x_{k-1} + \rho J_{\gamma A}(x_{k-1})$ diverges exponentially on $A = N_{\{0\}}$ ($x_{2k} = (1-\rho)^k x_0$, $|1-\rho| = \rho - 1 > 1$) even from $x_0 = x_{-1} \neq 0$.
   - $\alpha = -1, \rho = 2$: $x_{k+1} = -x_{k-1}$ on $A = N_{\{0\}}$ yields a non-convergent period-4 cycle even from $x_0 = x_{-1} \neq 0$.
   - $\alpha = -1, \rho \in (0, 2)$: the even and odd subsequences decouple completely ($x_{k+1} = (1-\rho)x_{k-1} + \rho J_{\gamma A}(x_{k-1})$); for general initializations $x_0 \neq x_{-1}$ this fails to converge on $A = 0$ (period-2 cycle $x_0, x_1, x_0, x_1, \dots$), while for $x_0 = x_{-1}$ it degenerates to duplicated non-inertial relaxed PPA and converges weakly.

*Proof of Theorem 1.*
Without loss of generality set $x_\star = 0$.

*Part (a).* With $s := c + \alpha$ and $\tilde{P} = \begin{pmatrix} 1+s & -s \\ -s & s-\alpha \end{pmatrix}$, we verify directly:
$$(1+s)\|x_k\|^2 - 2s\langle x_k, x_{k-1}\rangle + (s-\alpha)\|x_{k-1}\|^2 = \|x_k\|^2 - \alpha\|x_{k-1}\|^2 + s\|x_k - x_{k-1}\|^2 = \tilde{V}_k(0),$$
and $\det(\tilde{P}) = (1+s)(s-\alpha) - s^2 = (1-\alpha)s - \alpha$. Using $d_k = x_k - x_{k-1}$, $y_k = x_k + \alpha d_k$, $z_k = y_k - r_k$, and $x_{k+1} = x_k + \alpha d_k - \rho r_k$ (so $d_{k+1} = \alpha d_k - \rho r_k$), we expand:
$$\begin{aligned}
\tilde{V}_{k+1} - \tilde{V}_k
&= \big(\|x_k + \alpha d_k - \rho r_k\|^2 - \|x_k\|^2\big) - \alpha\big(\|x_k\|^2 - \|x_k - d_k\|^2\big) + s\|d_{k+1}\|^2 - s\|d_k\|^2 \\
&= \big(2\alpha\langle x_k, d_k\rangle - 2\rho\langle x_k, r_k\rangle + \|\alpha d_k - \rho r_k\|^2\big) - \big(2\alpha\langle x_k, d_k\rangle - \alpha\|d_k\|^2\big) + s\|\alpha d_k - \rho r_k\|^2 - s\|d_k\|^2 \\
&= -2\rho\langle x_k, r_k\rangle + \big((1+s)\alpha^2 + \alpha - s\big)\|d_k\|^2 - 2\rho\alpha(1+s)\langle d_k, r_k\rangle + \rho^2(1+s)\|r_k\|^2.
\end{aligned}$$
Meanwhile,
$$2\rho\big(\|z_k\|^2 - \langle y_k, z_k\rangle\big) = -2\rho\langle z_k, r_k\rangle = -2\rho\langle x_k + \alpha d_k - r_k, r_k\rangle = -2\rho\langle x_k, r_k\rangle - 2\rho\alpha\langle d_k, r_k\rangle + 2\rho\|r_k\|^2.$$
Subtracting $\tilde{V}_{k+1} - \tilde{V}_k$ cancels $-2\rho\langle x_k, r_k\rangle$ identically and yields (6) with
$$D_{11}(s) = s - \alpha - (1+s)\alpha^2 = (1+\alpha)\big((1-\alpha)s - \alpha\big), \quad D_{12}(s) = \rho\alpha s, \quad D_{22}(s) = \rho\big(2 - \rho(1+s)\big).$$
Expanding $\det(D(s))/\rho$ as a concave quadratic in $s$ gives
$$\frac{\det(D(s))}{\rho} = -\rho s^2 + (1+\alpha)\big(2(1-\alpha) - \rho(1-2\alpha)\big) s - \alpha(1+\alpha)(2-\rho),$$
whose unique maximizer is $s^* = \frac{(1+\alpha)(2(1-\alpha) - \rho(1-2\alpha))}{2\rho}$. Substituting $s^*$ gives
$$4 \det(D(s^*)) = (1+\alpha)\Big[(1+\alpha)\big(2(1-\alpha) - \rho(1-2\alpha)\big)^2 - 4\rho\alpha(2-\rho)\Big].$$
Direct expansion of the bracket in powers of $\rho$ yields
$$(1 + \alpha + 4\alpha^3)\rho^2 - 4(1 - \alpha^2 + 2\alpha^3)\rho + 4(1+\alpha)(1-\alpha)^2 = \Big(2(1-\alpha)^2 - (1-\alpha+2\alpha^2)\rho\Big)\Big(2(1+\alpha) - (1+2\alpha)\rho\Big),$$
establishing (7). Now suppose $\alpha \in (-1, 1)$ and $0 < \rho < \rho_{\mathrm{crit}}(\alpha)$:
- The first two factors of (7) are strictly positive by hypothesis.
- For the third factor $2(1+\alpha) - (1+2\alpha)\rho$: if $\alpha \in (-1, -1/2]$, then $1+2\alpha \le 0$ so $2(1+\alpha) - (1+2\alpha)\rho > 0$; if $\alpha \in (-1/2, 1)$, then
  $$\frac{2(1+\alpha)}{1+2\alpha} - \rho_{\mathrm{crit}}(\alpha) = \frac{8\alpha^2}{(1+2\alpha)(1-\alpha+2\alpha^2)} \ge 0,$$
  so $\rho < \rho_{\mathrm{crit}}(\alpha) \le \frac{2(1+\alpha)}{1+2\alpha}$ again implies $2(1+\alpha) - (1+2\alpha)\rho > 0$. Thus $\det(D(s^*)) > 0$.
- For $\tilde{P} \succ 0$: $2\rho \det(\tilde{P}) = 2\rho((1-\alpha)s^* - \alpha)$ is affine in $\rho$, taking value $2(1-\alpha)^2(1+\alpha) > 0$ at $\rho = 0$ and value $2\rho_{\mathrm{crit}}(\alpha)\alpha^2 \ge 0$ at $\rho = \rho_{\mathrm{crit}}(\alpha)$ (at $\alpha = 0$, $2\rho\det(\tilde{P}) = 2 - \rho > 0$). Hence by affinity, $\det(\tilde{P}) > 0$ for all $\rho \in (0, \rho_{\mathrm{crit}}(\alpha))$, and $\tilde{P}_{22} = s^* - \alpha = \frac{\det(\tilde{P}) + \alpha^2}{1-\alpha} > 0$, whence $\tilde{P} \succ 0$.
- Since $D_{11}(s^*) = (1+\alpha)\det(\tilde{P}) > 0$ and $\det(D(s^*)) > 0$, we have $D(s^*) \succ 0$.

From (2) and (6), $\tilde{V}_{k+1}(x_\star) + \lambda_{\min}(D(s^*))(\|d_k\|^2 + \|r_k\|^2) \le \tilde{V}_k(x_\star)$, giving $\sum_{k=1}^\infty (\|d_k\|^2 + \|r_k\|^2) < \infty$ and $\min_{1 \le k \le N} \|r_k\|^2 \le \frac{\tilde{V}_1(x_\star)}{\lambda_{\min}(D(s^*)) N}$. In particular $\|d_k\| \to 0$, $\|r_k\| \to 0$, and $\lim_{k\to\infty} \tilde{V}_k(x_\star) = L(x_\star)$ exists for every $x_\star \in A^{-1}(0)$. Since $\|d_k\| \to 0$, $a_k - \alpha a_{k-1} \to L(x_\star)$ for $a_k := \|x_k - x_\star\|^2$. Because $|\alpha| < 1$ and $(a_k)$ is bounded (as $\tilde{P} \succ 0$), $e_k := a_k - \frac{L(x_\star)}{1-\alpha}$ satisfies $e_k = \alpha e_{k-1} + \epsilon_k$ with $\epsilon_k \to 0$, whence $e_k \to 0$ and $\lim_{k\to\infty}\|x_k - x_\star\|$ exists. By demiclosedness of $I - J_{\gamma A}$, every weak cluster point of $(x_k)$ (equivalently of $(y_k)$, since $y_k - x_k = \alpha d_k \to 0$) belongs to $A^{-1}(0)$. Opial's lemma concludes weak convergence.
Finally, differentiating $\rho_{\mathrm{crit}}(\alpha)$ gives
$$\rho_{\mathrm{crit}}'(\alpha) = -\frac{2(1-\alpha)(1 + 3\alpha)}{(1 - \alpha + 2\alpha^2)^2},$$
which vanishes uniquely in $(-1, 1)$ at $\alpha = -1/3$, is positive on $(-1, -1/3)$, and negative on $(-1/3, 1)$, yielding $\max_{\alpha \in (-1, 1)} \rho_{\mathrm{crit}}(\alpha) = \rho_{\mathrm{crit}}(-1/3) = \frac{16}{7}$.

*Part (b).* At $\rho = \rho_{\mathrm{crit}}(\alpha)$ with $\alpha \in (-1, 1) \setminus \{0\}$, direct substitution yields
$$s^* = \frac{\alpha(1+\alpha)}{1-\alpha}, \qquad \det(\tilde{P}) = (1-\alpha)s^* - \alpha = \alpha^2 > 0, \qquad \tilde{P} = \frac{1}{1-\alpha}\begin{pmatrix} 1+\alpha^2 & -\alpha(1+\alpha) \\ -\alpha(1+\alpha) & 2\alpha^2 \end{pmatrix} \succ 0,$$
confirming (8). Moreover, $\det(D(s^*)) = 0$ by (7), $D_{11}(s^*) = (1+\alpha)\alpha^2 > 0$, and $D_{12}(s^*) = \rho\alpha s^* = \frac{\rho}{1-\alpha} D_{11}(s^*)$, so $D(s^*)$ is the exact rank-1 matrix
$$\begin{pmatrix} d_k \\ r_k \end{pmatrix}^\top (D(s^*) \otimes I) \begin{pmatrix} d_k \\ r_k \end{pmatrix} = (1+\alpha)\alpha^2 \left\|d_k + \frac{\rho}{1-\alpha} r_k\right\|^2.$$
Since $d_{k+1} = \alpha d_k - \rho r_k \implies \rho r_k = \alpha d_k - d_{k+1}$, we have $d_k + \frac{\rho}{1-\alpha} r_k = \frac{d_k - d_{k+1}}{1-\alpha} = -\frac{x_{k+1} - 2x_k + x_{k-1}}{1-\alpha}$, proving (9).

By (2) and (9), $\tilde{V}_k(x_\star)$ is nonincreasing and $\tilde{V}_k(x_\star) \ge \frac{1-\alpha}{2}\|x_k - x_\star\|^2$, so $\|x_k - x_\star\| \le B := \sqrt{\frac{2\tilde{V}_1(x_\star)}{1-\alpha}}$ for all $k \ge 1$ and $\sum_{k=1}^\infty \|d_{k+1} - d_k\|^2 < \infty$, whence $\|d_{k+1} - d_k\| \to 0$. For any fixed integer $m \ge 1$, telescoping yields
$$x_{k+m} - x_k = \sum_{j=1}^m d_{k+j} = m d_k + \sum_{j=1}^m (m + 1 - j)(d_{k+j} - d_{k+j-1}),$$
so $\|d_k\| \le \frac{2B}{m} + \frac{m(m+1)}{2} \sup_{j \ge k} \|d_{j+1} - d_j\|$. Taking $\limsup_{k\to\infty}$ gives $\limsup_{k\to\infty} \|d_k\| \le \frac{2B}{m}$ for every $m \ge 1$, hence $\|d_k\| \to 0$. Therefore $\|r_k\| = \frac{\|\alpha d_k - d_{k+1}\|}{\rho} \to 0$ and $\|y_k - x_k\| = |\alpha|\|d_k\| \to 0$. Exactly as in Part (a), $|\alpha| < 1$ and $\tilde{V}_k(x_\star) \to L(x_\star)$ imply $\lim_{k\to\infty}\|x_k - x_\star\|^2 = \frac{L(x_\star)}{1-\alpha}$ for every $x_\star \in A^{-1}(0)$, and Opial's lemma plus demiclosedness of $I - J_{\gamma A}$ yields weak convergence of $(x_k)$ to a zero of $A$.

*Part (c).* For $A_\omega = \omega J$ with $t = \gamma\omega$, $m(t) = 1 - \rho + \frac{\rho}{1+it}$ satisfies
$$\operatorname{Re}(m(t)) = \frac{1 + (1-\rho)t^2}{1 + t^2}, \qquad |m(t)|^2 = \frac{1 + (1-\rho)^2 t^2}{1 + t^2}.$$
In (5), $b = -(1+\alpha)m$ and $c = \alpha m$, so $b - \bar{b}c = -(1+\alpha)(m - \alpha|m|^2)$ and
$$\Delta_2(t) = (1 - \alpha^2 |m|^2)^2 - (1+\alpha)^2 |m|^2\big(1 - 2\alpha \operatorname{Re}(m) + \alpha^2|m|^2\big).$$
Multiplying by $(1 + t^2)^2$ produces a polynomial of degree at most $2$ in $u := t^2$. Direct expansion of the coefficients of $u^0$, $u^1$, and $u^2$ yields $c_0 = 0$, $c_1 = \rho(1+\alpha)(2(1-\alpha)^2 - (1-\alpha+2\alpha^2)\rho)$, and $c_2 = \rho(1-\alpha(1-\rho))^2(2(1+\alpha) - (1+2\alpha)\rho)$, proving (10). Statements (2)–(5) follow immediately from (10), Lemmas 2.2–2.3, and the explicit 1D operators $A = \epsilon I$ and $A = N_{\{0\}}$. $\square$

---

## 4. Theorem 2: Exact Worst-Case Contraction Factor and Optimal Inertia for Alvarez–Attouch iPPA on $\mathcal{M}_\mu$ ($\mu > 0$)

We now specialize to unrelaxed Alvarez–Attouch iPPA ($\rho = 1$), $x_{k+1} = J_{\gamma A}(x_k + \alpha(x_k - x_{k-1}))$, on $\mathcal{M}_\mu(\mathcal{H})$ with $\tau := \gamma\mu > 0$. Define the exact thresholds:
$$\alpha_{\min}(\tau) := -1 - \frac{\tau}{2}, \qquad \alpha_{\mathrm{trans}}(\tau) := \frac{5 + 8\tau - 4\sqrt{(1+\tau)(1+4\tau)}}{3},$$
$$\alpha^*(\tau) := \frac{1}{3 + 4\tau}, \qquad \alpha_{\max}(\tau) := \frac{3 + 4\tau + 2\sqrt{2\tau(3 + 2\tau)}}{9}.$$
Note that for every $\tau > 0$,
$$\alpha_{\min}(\tau) < -1 < 0 < \alpha_{\mathrm{trans}}(\tau) < \alpha^*(\tau) < \frac{1}{3} < \alpha_{\max}(\tau),$$
and $\alpha_{\max}(\tau) > 1 \iff \tau > \frac{1}{2}$ (with $\alpha_{\max}(1/2) = 1$).

### Theorem 2 (Exact Tight Contraction Factor & Optimal Inertia of iPPA on $\mathcal{M}_\mu$)
Let $\tau = \gamma\mu > 0$.

**(a) Exact piecewise worst-case contraction factor:**
For every $\alpha \in (\alpha_{\min}(\tau), \alpha_{\max}(\tau))$, define
$$r_{\mathrm{iPPA}}(\alpha, \tau) := \begin{cases} \dfrac{|1+\alpha| + \sqrt{(1+\alpha)^2 - 4\alpha(1+\tau)}}{2(1+\tau)}, & \alpha \in \big(\alpha_{\min}(\tau),\; \alpha_{\mathrm{trans}}(\tau)\big], \\[10pt] \sqrt{\dfrac{8\alpha^2}{8\alpha(1+\tau) - (1+\alpha)^2}}, & \alpha \in \big[\alpha_{\mathrm{trans}}(\tau),\; \alpha_{\max}(\tau)\big). \end{cases} \tag{11}$$
Then $r_{\mathrm{iPPA}}(\alpha, \tau) \in (0, 1)$, and:
1. *(Nonlinear upper bound across $\mathcal{M}_\mu(\mathcal{H})$):* There exists an explicit symmetric positive-definite $2 \times 2$ matrix $P(\alpha, \tau) \succ 0$ such that for **every** real Hilbert space $\mathcal{H}$, **every** nonlinear $A \in \mathcal{M}_\mu(\mathcal{H})$ with unique zero $x_\star$, and **every** $k \ge 1$, the quadratic Lyapunov function $V_k := \begin{pmatrix} x_k - x_\star \\ x_{k-1} - x_\star \end{pmatrix}^\top (P(\alpha, \tau) \otimes I) \begin{pmatrix} x_k - x_\star \\ x_{k-1} - x_\star \end{pmatrix}$ satisfies
   $$V_{k+1} \le r_{\mathrm{iPPA}}(\alpha, \tau)^2 \, V_k.$$
   In particular, $\|x_k - x_\star\| \le \sqrt{\kappa(P(\alpha, \tau))}\, r_{\mathrm{iPPA}}(\alpha, \tau)^k \sqrt{\|x_0 - x_\star\|^2 + \|x_{-1} - x_\star\|^2}$.
2. *(Exact matching lower bound in dimension $d \le 2$):*
   - On the real branch $\alpha \in (\alpha_{\min}(\tau), \alpha_{\mathrm{trans}}(\tau)]$, the 1D linear operator $A = \mu I \in \mathcal{M}_\mu(\mathbb{R})$ has spectral radius exactly $r_{\mathrm{iPPA}}(\alpha, \tau)$.
   - On the skew branch $\alpha \in [\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau))$, setting $q := r_{\mathrm{iPPA}}(\alpha, \tau)$, $c_* := \frac{q(1+\alpha)}{4\alpha} \in (0, 1]$, and
     $$\omega_*(\alpha, \tau) := \frac{1+\alpha}{2\gamma q}\sqrt{1 - c_*^2}, \tag{12}$$
     the real lifted $4 \times 4$ iteration matrix of the 2D linear skew-symmetric operator $A_{\omega_*} = \mu I + \omega_* J \in \mathcal{M}_\mu(\mathbb{R}^2)$ has complex conjugate eigenvalues $q e^{\pm i\phi_*}$ ($\cos\phi_* = c_*$), hence spectral radius exactly $r_{\mathrm{iPPA}}(\alpha, \tau)$.
   Thus $r_{\mathrm{iPPA}}(\alpha, \tau)$ is exact for both 1-step quadratic Lyapunov contraction and the infinite-horizon root-convergence factor $\sup_{A \in \mathcal{M}_\mu} \limsup_{k\to\infty} \|x_k - x_\star\|^{1/k}$.

**(b) Unique optimal inertia and strict uniform acceleration over non-inertial PPA:**
Over all $\alpha \in (\alpha_{\min}(\tau), \alpha_{\max}(\tau))$, $r_{\mathrm{iPPA}}(\alpha, \tau)$ is uniquely minimized at the interior skew-branch point
$$\alpha^*(\tau) = \frac{1}{3 + 4\tau}, \qquad r_{\mathrm{iPPA}}^*(\tau) = \frac{1}{\sqrt{(1+\tau)(1+2\tau)}} < \frac{1}{1+\tau} = r_{\mathrm{PPA}}(\tau), \tag{13}$$
attained on the 2D worst-case skew-symmetric operator $A = \mu I + \frac{2(1+\tau)\sqrt{\tau(1+\tau)}}{\gamma(3+4\tau)} J \in \mathcal{M}_\mu(\mathbb{R}^2)$.

**(c) Exact instability at and outside the boundaries ($\alpha \le \alpha_{\min}(\tau)$ or $\alpha \ge \alpha_{\max}(\tau)$):**
- For $\alpha = \alpha_{\min}(\tau) = -1 - \frac{\tau}{2}$, $A = \mu I$ has an excited eigenvalue $z = -1$ (sustained period-2 oscillation); for $\alpha < \alpha_{\min}(\tau)$, $A = \mu I$ has real eigenvalues $z_1 < -1 < 0 < z_2 < 1$ with strictly unequal moduli $|z_1| > |z_2|$, yielding full-sequence exponential divergence $\|x_k\| \to \infty$ even from $x_0 = x_{-1} \neq 0$.
- For $\alpha = \alpha_{\max}(\tau)$, $c_* = \frac{1+\alpha_{\max}}{4\alpha_{\max}} \in (1/4, 1)$ and $\omega_*(\alpha_{\max}, \tau) > 0$ is finite and nonzero, so the real lifted $4 \times 4$ iteration matrix of $A_{\omega_*} \in \mathcal{M}_\mu(\mathbb{R}^2)$ has unit-circle eigenvalues $e^{\pm i\phi_*}$ (a pure eigenmode yields a sustained constant-radius orbit, while standard initialization $x_0 = x_{-1}$ excites the unit mode plus a decaying transient—failing to converge, in sharp contrast to weak convergence at $\alpha = 1/3$ when $\tau = 0$).
- For every $\alpha > \alpha_{\max}(\tau)$, there exists an explicit 2D operator $A_\omega = \mu I + \omega J \in \mathcal{M}_\mu(\mathbb{R}^2)$ with $\omega > 0$ and spectral radius strictly greater than $1$, yielding full-sequence exponential divergence $\|x_k\| \to \infty$ even from $x_0 = x_{-1} \neq 0$.

*Proof of Theorem 2.*
Translate so $x_\star = 0$. For any $P = \begin{pmatrix} p_{11} & p_{12} \\ p_{12} & p_{22} \end{pmatrix} \succ 0$ and $q > 0$, $q^2 V_k - V_{k+1} + 2\big((1+\tau)\|x_{k+1}\|^2 - \langle (1+\alpha)x_k - \alpha x_{k-1}, x_{k+1}\rangle\big)$ is a quadratic form in $(x_{k+1}, x_k, x_{k-1})$ with symmetric $3 \times 3$ matrix
$$M(P; q^2) = \begin{pmatrix} 2(1+\tau) - p_{11} & -(1+\alpha) - p_{12} & \alpha \\ -(1+\alpha) - p_{12} & q^2 p_{11} - p_{22} & q^2 p_{12} \\ \alpha & q^2 p_{12} & q^2 p_{22} \end{pmatrix}. \tag{14}$$
By Lemma 2.1(1), $M(P; q^2) \succeq 0$ implies $V_{k+1} \le q^2 V_k$ for all nonlinear $A \in \mathcal{M}_\mu(\mathcal{H})$.

**1. Skew branch ($\alpha \in [\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau))$):**
First verify that the denominator $D_{\mathrm{skew}}(\alpha, \tau) := 8\alpha(1+\tau) - (1+\alpha)^2$ is strictly positive on $[\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau)]$. Notice that
$$D_{\mathrm{skew}}(\alpha, \tau) - 8\alpha^2 = -\big(9\alpha^2 - (6+8\tau)\alpha + 1\big).$$
At $\alpha = \alpha_{\max}(\tau)$ this vanishes, so $D_{\mathrm{skew}}(\alpha_{\max}, \tau) = 8\alpha_{\max}^2 > 0$. At $\alpha = \alpha_{\mathrm{trans}}(\tau)$, $3\alpha^2 - (10+16\tau)\alpha + 3 = 0 \implies 8\alpha(1+\tau) = \frac{3}{2}(1+\alpha)^2$, so $D_{\mathrm{skew}}(\alpha_{\mathrm{trans}}, \tau) = \frac{1}{2}(1+\alpha_{\mathrm{trans}})^2 > 0$. By concavity of $D_{\mathrm{skew}}$ in $\alpha$, $D_{\mathrm{skew}}(\alpha, \tau) > 0$ on the entire interval $[\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau)]$, and $q^2 := \frac{8\alpha^2}{D_{\mathrm{skew}}(\alpha, \tau)} < 1$ on $[\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau))$ because $9\alpha^2 - (6+8\tau)\alpha + 1 < 0$ between its two roots $\alpha_-(\tau) < \frac{1}{3} < \alpha_+(\tau) = \alpha_{\max}(\tau)$ (and $\alpha_-(\tau) < \alpha_{\mathrm{trans}}(\tau)$, verified since at $\alpha = \alpha_{\mathrm{trans}}$, $q_{\mathrm{skew}}^2 = \frac{16\alpha^2}{(1+\alpha)^2} < 1$ as $\alpha_{\mathrm{trans}} < 1/3$).

Now define the explicit positive-definite Lyapunov matrix
$$P_{\mathrm{skew}}(\alpha, \tau) := \begin{pmatrix} \dfrac{(1+\alpha)^2}{4\alpha} + \dfrac{\alpha}{q^2} & -\dfrac{1+\alpha}{2} \\[8pt] -\dfrac{1+\alpha}{2} & \alpha \end{pmatrix}. \tag{15}$$
Since $\alpha > 0$ and $\det(P_{\mathrm{skew}}) = \frac{\alpha^2}{q^2} > 0$, $P_{\mathrm{skew}} \succ 0$, with $V_k = \frac{\alpha}{q^2}\|x_k\|^2 + \frac{1}{4\alpha}\|(1+\alpha)x_k - 2\alpha x_{k-1}\|^2$. Substituting (15) into (14) and using $\frac{2\alpha}{q^2} + \frac{(1+\alpha)^2}{4\alpha} = 2(1+\tau)$ yields the **exact rank-1 identity**
$$M(P_{\mathrm{skew}}; q^2) = \frac{\alpha}{q^2} \begin{pmatrix} 1 \\ -\frac{q^2(1+\alpha)}{2\alpha} \\ q^2 \end{pmatrix} \begin{pmatrix} 1 & -\frac{q^2(1+\alpha)}{2\alpha} & q^2 \end{pmatrix} \succeq 0, \tag{16}$$
i.e., for every nonlinear $A \in \mathcal{M}_\mu(\mathcal{H})$,
$$q^2 V_k - V_{k+1} + 2\big((1+\tau)\|x_{k+1}\|^2 - \langle y_k, x_{k+1}\rangle\big) = \frac{\alpha}{q^2}\left\|x_{k+1} - \frac{q^2(1+\alpha)}{2\alpha} x_k + q^2 x_{k-1}\right\|^2 \ge 0. \tag{17}$$
For the matching 2D lower bound, check $c_* = \frac{q(1+\alpha)}{4\alpha} \le 1 \iff q^2(1+\alpha)^2 \le 16\alpha^2 \iff (1+\alpha)^2 \le 2 D_{\mathrm{skew}}(\alpha, \tau) \iff 3\alpha^2 - (10+16\tau)\alpha + 3 \le 0$, which holds on $[\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau)]$ (as the larger root of $3\alpha^2 - (10+16\tau)\alpha + 3 = 0$ exceeds $\alpha_{\max}(\tau)$: at $\alpha = \alpha_{\max}$, $c_* = \frac{1+\alpha_{\max}}{4\alpha_{\max}} < 1$ because $\alpha_{\max} > 1/3$). Setting $t_* = \frac{1+\alpha}{2q}\sqrt{1-c_*^2}$ (so $\omega_* = t_*/\gamma$) and $z = q e^{i\phi_*}$ ($\cos\phi_* = c_*$, $\sin\phi_* = \sqrt{1-c_*^2}$), we verify
$$\frac{(1+\alpha)z - \alpha}{z^2} = \left(\frac{1+\alpha}{q} c_* - \frac{\alpha}{q^2}(2c_*^2 - 1)\right) + i \sin\phi_* \left(\frac{2\alpha c_*}{q^2} - \frac{1+\alpha}{q}\right) = \left(\frac{\alpha}{q^2} + \frac{(1+\alpha)^2}{8\alpha}\right) - i \frac{1+\alpha}{2q}\sin\phi_* = (1+\tau) - i t_*.$$
Taking conjugates, $z = q e^{-i\phi_*}$ solves $z^2 - r(t_*)(1+\alpha)z + r(t_*)\alpha = 0$, proving $\rho_{\mathrm{spec}} \ge q$.

**2. Real branch ($\alpha \in (\alpha_{\min}(\tau), \alpha_{\mathrm{trans}}(\tau)]$):**
First verify $(1+\alpha)^2 - 4\alpha(1+\tau) > 0$: for $\alpha \le 0$ this is immediate; for $0 < \alpha \le \alpha_{\mathrm{trans}}(\tau)$, $3(1+\alpha)^2 \ge 16\alpha(1+\tau) > 12\alpha(1+\tau) \implies (1+\alpha)^2 > 4\alpha(1+\tau)$. Set $\sigma := +1$ if $1+\alpha \ge 0$ and $\sigma := -1$ if $1+\alpha < 0$, and let $z := \sigma q$, where $q = \frac{|1+\alpha| + \sqrt{(1+\alpha)^2 - 4\alpha(1+\tau)}}{2(1+\tau)}$. Then $z$ is the dominant real root of $(1+\tau)z^2 - (1+\alpha)z + \alpha = 0$, so $A_0 = \mu I \in \mathcal{M}_\mu(\mathbb{R})$ has eigenvalue $z$ with $|z| = q$, proving the lower bound (and $q < 1 \iff \alpha > -1 - \frac{\tau}{2}$ for $\alpha \le 0$, while for $0 < \alpha \le \alpha_{\mathrm{trans}}$ we have $q \le \frac{1}{1+\tau} < 1$).

Moreover, $(1+\alpha)z = |1+\alpha|q \ge 0$, and we claim $(1+\alpha)z \ge 4\alpha$: this is trivial for $\alpha \le 0$, while for $0 < \alpha \le \alpha_{\mathrm{trans}}(\tau)$, $3(1+\alpha)^2 \ge 16\alpha(1+\tau)$ gives
$$\sqrt{(1+\alpha)^2 - 4\alpha(1+\tau)} \ge \frac{1}{2}(1+\alpha) \quad \text{and} \quad (1+\alpha)z = \frac{(1+\alpha)^2 + (1+\alpha)\sqrt{(1+\alpha)^2 - 4\alpha(1+\tau)}}{2(1+\tau)} \ge \frac{3(1+\alpha)^2}{4(1+\tau)} \ge 4\alpha.$$
Now define the explicit Lyapunov matrix
$$P_{\mathrm{real}}(\alpha, \tau) := \begin{pmatrix} 1 + \tau + \dfrac{1+\alpha}{2z} & -\dfrac{1+\alpha}{2} \\[8pt] -\dfrac{1+\alpha}{2} & \dfrac{(1+\alpha)z}{2} - \alpha \end{pmatrix}. \tag{18}$$
(At $\alpha = -1$, $z = \sqrt{\frac{1}{1+\tau}}$ gives $P_{\mathrm{real}}(-1, \tau) = \operatorname{diag}(1+\tau, 1) \succ 0$.) Using $1+\tau = \frac{1+\alpha}{z} - \frac{\alpha}{z^2}$, direct computation gives:
- $(P_{\mathrm{real}})_{22} = \frac{(1+\alpha)z - 2\alpha}{2} > 0$ (as $(1+\alpha)z \ge 4\alpha$ and if $\alpha = 0$, $(1+\alpha)z = \frac{1}{1+\tau} > 0$),
- $\det(P_{\mathrm{real}}) = \frac{((1+\alpha)z - \alpha)((1+\alpha)z - 2\alpha)}{2z^2} > 0$, hence $P_{\mathrm{real}} \succ 0$.
Substituting (18) into (14) with $q^2 = z^2$ yields $M(P_{\mathrm{real}}; z^2)\,(z, 1, z^{-1})^\top = 0$, with
$$M_{11} = \frac{(1+\alpha)z - 2\alpha}{2z^2} > 0, \qquad M_{33} = \frac{z^2((1+\alpha)z - 2\alpha)}{2} > 0, \qquad M_{11} M_{33} - M_{13}^2 = \frac{(1+\alpha)z\big((1+\alpha)z - 4\alpha\big)}{4} \ge 0.$$
Since $M(P_{\mathrm{real}}; z^2)$ is $3 \times 3$ symmetric with a nonzero nullvector $(z, 1, z^{-1})^\top$ and positive-semidefinite $(1, 3)$-principal $2 \times 2$ submatrix (with $M_{11} > 0$), $M(P_{\mathrm{real}}; z^2) \succeq 0$ (rank 2 for $\alpha \in (\alpha_{\min}(\tau), \alpha_{\mathrm{trans}}(\tau)) \setminus \{-1\}$, collapsing to rank 1 at the even–odd decoupling point $\alpha = -1$ and continuously to the rank-1 matrix (16) at $\alpha = \alpha_{\mathrm{trans}}(\tau)$).

**3. Parts (b) and (c):**
On $(\alpha_{\min}(\tau), \alpha_{\mathrm{trans}}(\tau)]$, differentiating $(1+\tau)z^2 - (1+\alpha)z + \alpha = 0$ yields $\frac{dz}{d\alpha} = \frac{z - 1}{2(1+\tau)z - (1+\alpha)}$; for $\alpha \in (-1, \alpha_{\mathrm{trans}}(\tau)]$, $z \in (0, 1)$ and $2(1+\tau)z - (1+\alpha) = \sqrt{\Delta} > 0$, so $q(\alpha) = z$ is strictly decreasing in $\alpha$; for $\alpha \in (\alpha_{\min}(\tau), -1)$, $z < 0$ so $q(\alpha) = -z$ is strictly decreasing in $\alpha$ toward $\alpha = -1$. On $[\alpha_{\mathrm{trans}}(\tau), \alpha_{\max}(\tau))$, writing $u := 1/\alpha$,
$$\frac{1}{r_{\mathrm{iPPA}}(\alpha, \tau)^2} = \frac{6+8\tau}{8} u - \frac{1}{8} u^2 - \frac{1}{8} = (1+\tau)(1+2\tau) - \frac{1}{8}\big(u - (3+4\tau)\big)^2,$$
which is uniquely maximized at $u^* = 3 + 4\tau$, i.e., $\alpha^*(\tau) = \frac{1}{3+4\tau} \in (\alpha_{\mathrm{trans}}(\tau), 1/3)$, giving $r_{\mathrm{iPPA}}^*(\tau)^2 = \frac{1}{(1+\tau)(1+2\tau)}$.
For Part (c), at $\alpha = \alpha_{\max}(\tau)$ the exact formula (12) yields $q = 1$, $c_* = \frac{1+\alpha_{\max}}{4\alpha_{\max}} \in (1/4, 1)$, and $\omega_* > 0$, giving unit-circle eigenvalues $e^{\pm i\phi_*}$ on the real lifted iteration matrix of $A_{\omega_*}$. For $\alpha > \alpha_{\max}(\tau)$ (note $\alpha > 1/3 > 0$, so $\alpha \notin \{-1, 0\}$):
- If $D_{\mathrm{skew}}(\alpha, \tau) > 0$ and $c_* < 1$, then $A_{\omega_*}$ ($\omega_* > 0$, $t_* > 0$) has eigenvalue modulus $q_{\mathrm{skew}} > 1$.
- Otherwise, either $D_{\mathrm{skew}}(\alpha, \tau) > 0$ with $c_* \ge 1$ (equivalently $3\alpha^2 - (10+16\tau)\alpha + 3 \ge 0$, since $c_* = \frac{q_{\mathrm{skew}}(1+\alpha)}{4\alpha} \ge 1 \iff (1+\alpha)^2 \ge 2 D_{\mathrm{skew}}(\alpha, \tau)$), or $D_{\mathrm{skew}}(\alpha, \tau) \le 0$; in both cases $\alpha > 1 + \tau$ strictly (since at $\alpha = 1+\tau$, $3(1+\tau)^2 - (10+16\tau)(1+\tau) + 3 = -(1+\tau)(7+13\tau) + 3 < 0$ is strictly negative, and $D_{\mathrm{skew}} \le 0 \implies \alpha \ge 3 + 4\tau + 2\sqrt{(1+\tau)(2+4\tau)} > 1 + \tau$). Choosing any positive skew perturbation $0 < t < \sqrt{\alpha^2 - (1+\tau)^2}$ (so $\omega = t/\gamma > 0$) yields product of roots $|z_1 z_2| = \frac{\alpha}{\sqrt{(1+\tau)^2 + t^2}} > 1$, hence $\max(|z_1|, |z_2|) > 1$ on $A_\omega = \mu I + \omega J$.
In every $\alpha > \alpha_{\max}(\tau)$ case we have $\alpha \notin \{-1, 0\}$ and $t > 0$, so Lemma 2.3(2)–(3) guarantees strictly unequal moduli $|z_1| > |z_2|$ and full-sequence exponential divergence $\|x_k\| \to \infty$ even from $x_0 = x_{-1} \neq 0$. Similarly, for $\alpha < \alpha_{\min}(\tau)$, $A_0 = \mu I$ has real roots $z_1 < -1 < 0 < z_2 < 1$ ($z_1 + z_2 < 0$, $z_1 z_2 < 0$, $p_0(-1) = 2 + \tau + 2\alpha < 0$), so $|z_1| > |z_2|$ and Lemma 2.3(2) guarantees full-sequence $\|x_k\| \to \infty$. $\square$

---

## 5. Theorem 3: Joint $(\alpha, \rho)$ and Arbitrary-Memory Stationary Minimax Uniqueness on $\mathcal{M}_\mu$

Consider any causal, fixed-point-consistent, finite-memory stationary linear-feedback single-resolvent method applied to $A \in \mathcal{M}_\mu(\mathcal{H})$: a finite-dimensional linear time-invariant (LTI) dynamical system coupled to a single resolvent call $z_k = J_{\gamma A}(y_k)$ per iteration, whose open-loop rational transfer function from $z_k$ to $y_k$ is $H(z)$ (with real coefficients).
- **Strict causality** ($y_k$ depends only on past resolvent outputs $z_{k-1}, z_{k-2}, \dots$, not $z_k$): $H(\infty) = 0$.
- **Fixed-point consistency** (if $y_k \equiv z_k \equiv x_\star$, the steady-state input-output relation holds): $H(1) = 1$.
- **Closed-loop characteristic equation on $A_\omega = \mu I + \omega J$:** Since $z_k = r(t) y_k$, the closed-loop modes satisfy $1 - r(t) H(z) = 0$, i.e., $H(z) = 1/r(t) = 1 + \tau + i t$ (and $H(z) = \infty$ at $r = 0$, i.e. $A = N_{\{0\}}$).

In particular, any **$m$-step Relaxed Inertial PPA**
$$y_k = \sum_{j=0}^{m-1} c_j x_{k-j} \quad \left(\sum_{j=0}^{m-1} c_j = 1\right), \qquad x_{k+1} = (1 - \rho) y_k + \rho J_{\gamma A}(y_k), \tag{m-RIPA}$$
with $\rho \neq 0$ satisfies $y(z) = Q(z^{-1})\big((1-\rho)y(z) + \rho z(z)\big)$ where $Q(\xi) := \sum_{j=0}^{m-1} c_j \xi^{j+1}$ ($Q(0) = 0$, $Q(1) = 1$), yielding the strictly causal, fixed-point-consistent rational transfer function
$$H(z) = \frac{\rho Q(z^{-1})}{1 - (1 - \rho) Q(z^{-1})}, \qquad H(\infty) = 0, \qquad H(1) = 1. \tag{19}$$
(At $\rho = 0$, the reduced transfer from $J_{\gamma A}(y_k)$ to $y_k$ is identically $H \equiv 0$, failing $H(1) = 1$ with a zero-dimensional minimal realization, while the full companion state / iterate dynamics $x_{k+1} = y_k$ freezes on $x_0 = \dots = x_{-(m-1)} \neq x_\star$ with full-state closed-loop eigenvalue $1 > \frac{1}{1+2\tau}$.)

### Theorem 3 (Schwarz-Lemma Transfer-Function Minimax Optimality & Uniqueness of Pure Over-Relaxation on $\mathcal{M}_\mu$)
Let $\tau = \gamma\mu > 0$, and let $H(z)$ be the reduced open-loop transfer function of any causal ($H(\infty) = 0$), fixed-point-consistent ($H(1) = 1$), finite-memory stationary linear-feedback single-resolvent method with minimal closed-loop state-space realization $T_{\mathrm{min}}(A)$ (and possibly non-minimal full-state realization $T(A)$).

**(a) Universal 2D lower bound and exact transfer-function equality characterization:**
Let $q_{\mathrm{min}} := \sup_{A \in \{A_\omega : \omega \in \mathbb{R}\} \cup \{N_{\{0\}}\}} \rho_{\mathrm{spec}}(T_{\mathrm{min}}(A))$ be the worst-case closed-loop spectral radius of the minimal realization (i.e., the infimum of $q > 0$ such that $H(z)$ has no pole in $\{|z| > q\}$ and $H(z) \neq 1 + \tau + i t$ for all $|z| > q$ and $t \in \mathbb{R}$). Then any full-state realization satisfies
$$\sup_{A} \rho_{\mathrm{spec}}(T(A)) \ge q_{\mathrm{min}} \ge \frac{1}{1 + 2\tau}, \tag{20}$$
with **equality $q_{\mathrm{min}} = \frac{1}{1+2\tau}$ if and only if**
$$H(z) \equiv H^*(z) := \frac{2(1+\tau)}{(1 + 2\tau)z + 1}. \tag{21}$$
Moreover, for a full-state realization $T(A)$, equality $\sup_A \rho_{\mathrm{spec}}(T(A)) = \frac{1}{1+2\tau}$ holds **if and only if** its transfer function is $H^*$ **and** every unobservable/uncontrollable hidden state mode has modulus at most $\frac{1}{1+2\tau}$. (Appending an independent hidden state $w_{k+1} = \lambda w_k$ leaves $H$ unchanged while setting $\rho_{\mathrm{spec}}(T(A)) = \max(\rho_{\mathrm{spec}}(T_{\mathrm{min}}(A)), |\lambda|)$ pointwise, and hence $\sup_A \rho_{\mathrm{spec}}(T(A)) = \max(q_{\mathrm{min}}, |\lambda|)$, illustrating why full-state uniqueness requires minimality.)

**(b) Uniqueness among $m$-step Relaxed Inertial PPA (and Attouch–Cabot RIPA):**
Within the class (m-RIPA) over all $(c_0, \dots, c_{m-1}, \rho)$ with $\sum c_j = 1$ and $\rho \in \mathbb{R}$ (specifically including 2-step RIPA with $(\alpha, \rho) \in \mathbb{R}^2$), for the full-state companion realization / iterate rate over all $\rho \in \mathbb{R}$ (and for the minimal realization over all $\rho \neq 0$), equality $\sup_A \rho_{\mathrm{spec}}(T(A)) = \frac{1}{1+2\tau}$ is attained **if and only if** all inertial weights vanish ($c_0 = 1$, $c_1 = \dots = c_{m-1} = 0$, i.e. $\alpha = 0$) and $\rho = \rho^*(\tau) := \frac{2(1+\tau)}{1+2\tau}$. Every nonzero inertia $\alpha \neq 0$ (for any $\rho \in \mathbb{R}$) strictly worsens the worst-case full-state / iterate contraction factor above $\frac{1}{1+2\tau}$ (and for every $\rho \neq 0$, strictly worsens $q_{\mathrm{min}}$ above $\frac{1}{1+2\tau}$).

**(c) Zero-slack global nonlinear contraction of the unique optimum:**
At $(\alpha, \rho) = \left(0, \frac{2(1+\tau)}{1+2\tau}\right)$, $x_{k+1} = -\frac{1}{1+2\tau} x_k + \frac{2(1+\tau)}{1+2\tau} J_{\gamma A}(x_k)$ satisfies the exact zero-slack identity for every nonlinear $A \in \mathcal{M}_\mu(\mathcal{H})$ and $x_\star \in A^{-1}(0)$:
$$\|x_{k+1} - x_\star\|^2 = \frac{1}{(1+2\tau)^2}\|x_k - x_\star\|^2 + \frac{4(1+\tau)}{(1+2\tau)^2}\Big((1+\tau)\|z_k - x_\star\|^2 - \langle x_k - x_\star, z_k - x_\star\rangle\Big) \le \frac{1}{(1+2\tau)^2}\|x_k - x_\star\|^2. \tag{22}$$

*Proof of Theorem 3.*
*(a)* If $q_{\mathrm{min}} \ge 1$, then $q_{\mathrm{min}} > \frac{1}{1+2\tau}$ holds trivially. Assume therefore that $q \in [q_{\mathrm{min}}, 1)$ satisfies $q < 1$ (so $H(z)$ has no pole in $\{|z| > q\}$ and $H(z) \neq 1 + \tau + i t$ for all $|z| > q, t \in \mathbb{R}$). Change variables to $\zeta := q / z$ on the open unit disk $\mathbb{D} := \{|\zeta| < 1\}$, and define $G(\zeta) := H(q / \zeta)$.
1. Since $H(z)$ has no pole in $\{|z| > q\}$ and $H(\infty) = 0$, $G$ is holomorphic on $\mathbb{D}$ with $G(0) = 0$.
2. Since $G(\mathbb{D}) = H(\{|z| > q\})$ is connected, contains $G(0) = 0$, and never meets the vertical line $\{w \in \mathbb{C} : \operatorname{Re}(w) = 1 + \tau\}$, we have $\operatorname{Re}(G(\zeta)) < 1 + \tau$ for all $\zeta \in \mathbb{D}$ (which in particular excludes $2(1+\tau) - G(\zeta) = 0$).
3. Define the Cayley transform
   $$\Phi(\zeta) := \frac{G(\zeta)}{2(1+\tau) - G(\zeta)}, \qquad \zeta \in \mathbb{D}.$$
   Since $\operatorname{Re}(G(\zeta)) < 1 + \tau$, we have $|2(1+\tau) - G(\zeta)|^2 - |G(\zeta)|^2 = 4(1+\tau)\big(1+\tau - \operatorname{Re}(G(\zeta))\big) > 0$, so $\Phi$ is holomorphic on $\mathbb{D}$, satisfies $|\Phi(\zeta)| < 1$ on $\mathbb{D}$, and $\Phi(0) = 0$.
4. By the **Schwarz Lemma**, $|\Phi(\zeta)| \le |\zeta|$ for all $\zeta \in \mathbb{D}$, with equality at any nonzero $\zeta_0 \in \mathbb{D}$ if and only if $\Phi(\zeta) = e^{i\theta}\zeta$ for some constant $\theta \in \mathbb{R}$.
5. Evaluating at $\zeta_0 = q \in (0, 1)$, fixed-point consistency gives $G(q) = H(1) = 1$, hence
   $$\frac{1}{1 + 2\tau} = \frac{1}{2(1+\tau) - 1} = \Phi(q) \le q,$$
   proving $q_{\mathrm{min}} \ge \frac{1}{1+2\tau}$. For any full-state realization $T(A)$, the closed-loop spectrum is the union of the minimal-realization spectrum and the fixed spectrum of unobservable/uncontrollable hidden modes, giving $\sup_A \rho_{\mathrm{spec}}(T(A)) = \max(q_{\mathrm{min}}, \rho_{\mathrm{hid}}) \ge q_{\mathrm{min}}$ and the stated full-state equality condition. If $q_{\mathrm{min}} = \frac{1}{1+2\tau}$, taking $q = q_{\mathrm{min}}$ yields $\Phi(q) = q$, forcing $e^{i\theta} = 1$, i.e. $\Phi(\zeta) \equiv \zeta$. Inverting the Cayley transform yields
   $$G(\zeta) = \frac{2(1+\tau)\zeta}{1 + \zeta} \implies H(z) = G(q/z) = \frac{2(1+\tau)(q/z)}{1 + q/z} = \frac{2(1+\tau)}{(1+2\tau)z + 1},$$
   proving (21). Conversely, for $H = H^*$ the unique closed-loop mode on $A_\omega$ is $z = \frac{2(1+\tau)r(t) - 1}{1 + 2\tau}$, which has exact constant modulus $|z| = \frac{1}{1+2\tau}$ across all $t \in \mathbb{R} \cup \{\infty\}$, so $q_{\mathrm{min}} = \frac{1}{1+2\tau}$.

*(b)* For (m-RIPA), at $\rho = 0$ the reduced transfer is $H \equiv 0$ (failing $H(1) = 1$, zero-dimensional minimal realization) while the full companion state / iterate dynamics $x_{k+1} = y_k$ has closed-loop eigenvalue $1$ on $x_k \equiv x_0$, giving full-state spectral radius $\ge 1 > \frac{1}{1+2\tau}$. For $\rho \neq 0$, solving (19) for the polynomial $Q(z^{-1})$ when $H(z) = H^*(z)$ gives
$$Q(z^{-1}) = \frac{H^*(z)}{\rho + (1-\rho)H^*(z)} = \frac{2(1+\tau)}{\rho(1+2\tau) z + \big(\rho + 2(1-\rho)(1+\tau)\big)}.$$
Since $Q(z^{-1}) = \sum_{j=0}^{m-1} c_j z^{-(j+1)}$ is a polynomial in $z^{-1}$ with $Q(0) = 0$, the constant term of the denominator must vanish:
$$\rho + 2(1-\rho)(1+\tau) = 0 \iff \rho(1+2\tau) = 2(1+\tau) \iff \rho = \frac{2(1+\tau)}{1+2\tau},$$
which leaves $Q(z^{-1}) = z^{-1}$, i.e., $c_0 = 1$ and $c_1 = \dots = c_{m-1} = 0$ (whose standard $m$-state companion realization has hidden modes exclusively at $0$, so both minimal and full-state spectral radii equal $\frac{1}{1+2\tau}$).

*(c)* Expanding $\left\|-\frac{1}{1+2\tau}(x_k - x_\star) + \frac{2(1+\tau)}{1+2\tau}(z_k - x_\star)\right\|^2$ gives (22) directly, and Lemma 2.1(1) yields the inequality. $\square$

*Remark (Relation to Azizian et al., AISTATS 2020, and Park & Ryu, ICML 2022).* The numerical lower bound $\frac{1}{1+2\tau}$ and optimal memoryless step $\rho^* = \frac{2(1+\tau)}{1+2\tau}$ also follow from the spectral-disk minimax theory of **Azizian, Scieur, Mitliagkas, Lacoste-Julien, and Gidel** (*AISTATS* 2020, PMLR 108:1705–1715, §4.3) applied to the cocoercive residual operator $B = I - J_{\gamma A}$ (whose spectrum lies in the disk with center $c = 1 - \frac{1}{2(1+\tau)}$ and radius $r = \frac{1}{2(1+\tau)}$, giving disk factor $r/c = \frac{1}{1+2\tau}$ and step $1/c = \rho^*$), while **Park and Ryu** (*ICML* 2022, `arXiv:2201.11413v2`, Lemma 2.1 and Corollary D.1) use the same resolvent-to-contraction geometry and establish the growing-dimension deterministic oracle bound $\Omega((1+2\tau)^{-2N})$ for squared residuals ($\Omega((1+2\tau)^{-N})$ for residual norms) in dimension $n \ge 2N-2$, matched asymptotically by non-stationary Halpern anchoring (OS-PPM). The distinct contribution of Theorem 3 is the **Schwarz-Lemma transfer-function equality characterization**: showing that among all causal finite-memory stationary linear-feedback single-resolvent methods, equality holds if and only if $H \equiv H^*$ (and within $m$-RIPA, uniquely for memoryless pure over-relaxation $\alpha = 0, \rho = \rho^*$).

---

## 6. Theorem 4: Exact Cyclic-Monotonicity Dichotomy ($\partial \mathcal{F}_{\mu, \infty}$ vs. $\mathcal{M}_\mu$)

### Theorem 4 (Exact Separation Between Convex Subdifferentials and General Maximally Monotone Operators)
Let $\tau = \gamma\mu > 0$ and define the Nesterov Moreau-envelope momentum
$$\alpha_{\mathrm{NAG}}(\tau) := \frac{\sqrt{1+\tau} - \sqrt{\tau}}{\sqrt{1+\tau} + \sqrt{\tau}} = 1 + 2\tau - 2\sqrt{\tau(1+\tau)} \in (0, 1).$$

**(a) Full $O(\sqrt{\tau})$ uniform worst-case acceleration on $\partial \mathcal{F}_{\mu, \infty}(\mathcal{H})$ (Güler 1992 / exact-prox Catalyst specialization; Lin, Mairal & Harchaoui, *JMLR* 2018):**
For every proper, closed, $\mu$-strongly convex function $f \colon \mathcal{H} \to (-\infty, +\infty]$ with minimizer $x_\star$ and Moreau envelope $f_\gamma(x) := \inf_{u \in \mathcal{H}} \{ f(u) + \frac{1}{2\gamma}\|u - x\|^2 \}$, unrelaxed Alvarez–Attouch iPPA ($x_{k+1} = \operatorname{prox}_{\gamma f}(y_k)$, $y_k = x_k + \alpha_{\mathrm{NAG}}(\tau)(x_k - x_{k-1})$) is algebraically identical to the accelerated proximal point method of Güler (*SIAM J. Optim.* 2(4):649–664, 1992) and the exact-prox specialization of Catalyst / constant-momentum Nesterov Accelerated Gradient on $f_\gamma$ with step size $\gamma = 1/L_{\mathrm{env}}$ (Lin, Mairal & Harchaoui, *JMLR* 18(212):1–54, 2018, §2.2 and Appendix B.2, which explicitly attributes the exact-prox scheme to Güler 1992), where $f_\gamma$ is $L_{\mathrm{env}}$-smooth ($L_{\mathrm{env}} = 1/\gamma$) and $\mu_{\mathrm{env}}$-strongly convex ($\mu_{\mathrm{env}} = \frac{\mu}{1+\tau}$), with condition number $\kappa_{\mathrm{env}} = \frac{1+\tau}{\tau}$. With $\beta := \sqrt{\frac{\tau}{1+\tau}} \in (0, 1)$, standard initialization $x_0 = x_{-1} = v_0$, and auxiliary estimate sequence $v_k := x_k + \frac{1+\beta}{\beta}(y_k - x_k) = x_k + \frac{1-\beta}{\beta}(x_k - x_{k-1})$ (equivalently $y_k = \frac{x_k + \beta v_k}{1+\beta}$ and $v_{k+1} = (1-\beta)v_k + \beta y_k - \frac{\beta}{\mu_{\mathrm{env}}}\nabla f_\gamma(y_k)$), the Lyapunov energy
$$\Phi_k := f_\gamma(x_k) - f(x_\star) + \frac{\mu_{\mathrm{env}}}{2}\|v_k - x_\star\|^2$$
satisfies for every $k \ge 0$:
$$\Phi_{k+1} \le \left(1 - \sqrt{\frac{\tau}{1+\tau}}\right) \Phi_k, \qquad \text{hence} \qquad \|x_k - x_\star\|^2 \le \frac{2}{\mu_{\mathrm{env}}}\left(1 - \sqrt{\frac{\tau}{1+\tau}}\right)^k \Phi_0. \tag{23}$$
In particular, for all $\tau \in (0, \tau_{\mathrm{beat}})$ where $\tau_{\mathrm{beat}} \approx 0.09574394$ is the unique positive root of $1 - \sqrt{\frac{\tau}{1+\tau}} = \frac{1}{(1+2\tau)^2}$, iPPA at $\alpha_{\mathrm{NAG}}(\tau)$ achieves a strictly smaller **uniform worst-case squared-distance / Lyapunov contraction factor** over $\mathcal{F}_{\mu, \infty}(\mathcal{H})$ than optimal over-relaxed PPA's uniform worst-case squared-distance guarantee $\frac{1}{(1+2\tau)^2}$ (note that this compares uniform class-wide guarantees rather than pointwise trajectories on every single $f$: for instance, on $f(u,v) = \frac{1}{2}(\mu u^2 + \kappa v^2)$ with $\gamma\kappa = 1 + 2\tau$ initialized on the $v$-axis, over-relaxed PPA solves in one step while Nesterov iPPA does not).

**(b) Catastrophic divergence on $\mathcal{M}_\mu(\mathbb{R}^2)$:**
Let $\tau_{\mathrm{div}} \approx 0.09383632$ be the unique positive root of $\alpha_{\mathrm{NAG}}(\tau) = \alpha_{\max}(\tau)$. For every $\tau \in (0, \tau_{\mathrm{div}})$, $\alpha_{\mathrm{NAG}}(\tau) > \alpha_{\max}(\tau)$, so unrelaxed iPPA with the exact same $\alpha = \alpha_{\mathrm{NAG}}(\tau)$ exhibits full-sequence exponential divergence $\|x_k\| \to \infty$ on the 2D skew-symmetric strongly monotone operator $A_{\omega_*} = \mu I + \omega_* J \in \mathcal{M}_\mu(\mathbb{R}^2)$ even from $x_0 = x_{-1} \neq 0$.

**(c) Exact Pythagorean rational separation witness:**
At $\tau = \frac{49}{576}$ ($\sqrt{\tau} = \frac{7}{24}$, $\sqrt{1+\tau} = \frac{25}{24}$), $\alpha_{\mathrm{NAG}}\!\left(\frac{49}{576}\right) = \frac{9}{16}$:
- Across $\mathcal{F}_{\mu, \infty}(\mathcal{H})$, (23) gives exact rational uniform Lyapunov contraction factor $\frac{18}{25} = 0.72 < \frac{82944}{113569} = \frac{1}{(1+2\tau)^2} \approx 0.73034$.
- On $\mathcal{M}_\mu(\mathbb{R}^2)$ at $\alpha = \frac{9}{16}$, $r_{\mathrm{iPPA}}^2 = \frac{648}{625} = 1.0368 > 1$, and specifically on the rational operator $A = \mu I + \frac{1}{2\gamma} J \in \mathcal{M}_\mu(\mathbb{R}^2)$ ($t = \frac{1}{2}$), exact rational Schur–Cohn certification gives $\Delta_2 = -\frac{4710650351}{224267597761} < 0$, certifying full-sequence exponential divergence $\|x_k\| \to \infty$ from $x_0 = x_{-1} \neq 0$ by Lemma 2.3(2)–(3).

*Proof of Theorem 4.*
*(a)* It is classical that the Moreau envelope $f_\gamma$ of $f \in \mathcal{F}_{\mu, \infty}(\mathcal{H})$ is continuously Fréchet differentiable with $\nabla f_\gamma(y) = \frac{1}{\gamma}(y - \operatorname{prox}_{\gamma f}(y))$, $f_\gamma(x_\star) = f(x_\star)$, $L_{\mathrm{env}} = 1/\gamma$-Lipschitz gradient, and $\mu_{\mathrm{env}} = \frac{\mu}{1+\gamma\mu}$-strong convexity (since $f_\gamma^* = f^* + \frac{\gamma}{2}\|\cdot\|^2$ is $(\frac{1}{\mu} + \gamma)$-smooth and $\gamma$-strongly convex). Setting $\beta := \sqrt{\frac{\tau}{1+\tau}} = \sqrt{\frac{\mu_{\mathrm{env}}}{L_{\mathrm{env}}}} \in (0, 1)$, the coupled scheme $y_k = \frac{x_k + \beta v_k}{1+\beta}$, $x_{k+1} = y_k - \gamma \nabla f_\gamma(y_k) = \operatorname{prox}_{\gamma f}(y_k)$, $v_{k+1} = (1-\beta)v_k + \beta y_k - \frac{\beta}{\mu_{\mathrm{env}}}\nabla f_\gamma(y_k)$ eliminates $v_k$:
$$y_{k+1} - x_{k+1} = \frac{\beta}{1+\beta}(v_{k+1} - x_{k+1}) = \frac{\beta}{1+\beta}\left((1-\beta)v_k + \beta y_k - y_k + \left(\gamma - \frac{\beta}{\mu_{\mathrm{env}}}\right)\nabla f_\gamma(y_k)\right).$$
Using $(1-\beta)(v_k - y_k) = \frac{1-\beta}{\beta}(y_k - x_k)$ and $\gamma - \frac{\beta}{\mu_{\mathrm{env}}} = \gamma(1 - 1/\beta) = -\frac{1-\beta}{\beta}\gamma$, we get
$$y_{k+1} - x_{k+1} = \frac{1-\beta}{1+\beta}\big(y_k - x_k - \gamma\nabla f_\gamma(y_k)\big) = \frac{1-\beta}{1+\beta}(x_{k+1} - x_k) = \alpha_{\mathrm{NAG}}(\tau)(x_{k+1} - x_k).$$
The standard 5-line Nesterov (2004, Theorem 2.2.3) proof now yields $\Phi_{k+1} \le (1-\beta)\Phi_k$: by $L_{\mathrm{env}}$-smoothness, $f_\gamma(x_{k+1}) \le f_\gamma(y_k) - \frac{\gamma}{2}\|\nabla f_\gamma(y_k)\|^2$; by $\mu_{\mathrm{env}}$-strong convexity, $f_\gamma(y_k) \le (1-\beta)f_\gamma(x_k) + \beta f_\gamma(x_\star) + \langle \nabla f_\gamma(y_k), (1-\beta)(y_k - x_k) + \beta(y_k - x_\star)\rangle - \frac{\beta\mu_{\mathrm{env}}}{2}\|y_k - x_\star\|^2$; expanding $\frac{\mu_{\mathrm{env}}}{2}\|v_{k+1} - x_\star\|^2$ with $v_{k+1} - x_\star = (1-\beta)(v_k - x_\star) + \beta(y_k - x_\star) - \frac{\beta}{\mu_{\mathrm{env}}}\nabla f_\gamma(y_k)$ cancels all cross terms via $(1-\beta)(y_k - x_k) = \beta(v_k - y_k)$ and $\frac{\beta^2}{2\mu_{\mathrm{env}}} = \frac{\gamma}{2}$, leaving
$$\Phi_{k+1} - (1-\beta)\Phi_k \le -\frac{\beta(1-\beta)\mu_{\mathrm{env}}}{2}\|v_k - y_k\|^2 \le 0.$$

*(b)–(c)* Since $\alpha_{\mathrm{NAG}}(\tau)$ is strictly decreasing from $1$ to $0$ on $(0, \infty)$ while $\alpha_{\max}(\tau)$ is strictly increasing from $1/3$ to $\infty$ on $(0, \infty)$, they cross at a unique $\tau_{\mathrm{div}} > 0$ ($\tau_{\mathrm{div}} \approx 0.09383632$). For all $\tau \in (0, \tau_{\mathrm{div}})$, $\alpha_{\mathrm{NAG}}(\tau) > \alpha_{\max}(\tau)$, so Theorem 2(c) yields exponential divergence on $\mathcal{M}_\mu(\mathbb{R}^2)$. At $\tau = 49/576$, direct rational substitution gives $\alpha_{\mathrm{NAG}} = 9/16$, $1 - \beta = 18/25$, $1/(1+2\tau)^2 = 82944/113569 > 18/25$, $q_{\mathrm{skew}}^2 = \frac{8(9/16)^2}{8(9/16)(625/576) - (25/16)^2} = \frac{648}{625} > 1$, and at $t = 1/2$ direct rational evaluation of $\Delta_2$ in Lemma 2.2 gives $\Delta_2 < 0$. $\square$

---

## 7. Honest Scope, Verification Correspondence, and Open Frontier

### What `verify.py` Certifies Exactly vs. What Is Proved Analytically
- **`verify.py` (pure Python 3 stdlib `fractions.Fraction`, zero floats, zero `assert` statements):**
  1. Verifies exact algebraic identities and exact rational `LDL^T` positive-definiteness of $\tilde{P}$ and $D(s^*)$ (Theorem 1(a)), exact rank-1 `LDL^T` certification of the critical-curve identity (9) at $\rho = \rho_{\mathrm{crit}}(\alpha)$ including $(\alpha, \rho) = (1/3, 1)$ and $(-1/3, 16/7)$ (Theorem 1(b)), and exact rational Schur–Cohn $\Delta_2(t) < 0$ instability witnesses + explicit trajectory growth from $x_0 = x_{-1} = (1, 0)$ outside the boundary (Theorem 1(c)).
  2. Verifies exact rational `LDL^T` positive-definiteness of $P_{\mathrm{skew}}$ and $P_{\mathrm{real}}$ and exact rational `LDL^T` positive-semidefiniteness of $M(P_{\mathrm{skew}}; q_{\mathrm{skew}}^2)$ (rank 1) and $M(P_{\mathrm{real}}; q_{\mathrm{real}}^2)$ (rank 2) across a dense suite of rational $(\alpha, \tau)$ pairs including optimal $\alpha^*(\tau) = \frac{1}{3+4\tau}$ and super-unit inertia $\alpha > 1$ for $\tau > 1/2$, together with exact rational lower-bound witnesses (Theorem 2) and negative controls showing that tightening $q^2$ by any $\varepsilon > 0$ breaks $M \succeq 0$ (negative pivot in `LDL^T`).
  3. Verifies exact zero-slack identity (22) for pure over-relaxation and exact rational Schur–Cohn negative controls showing that perturbing $\alpha \neq 0$ around $(0, \rho^*(\tau))$ strictly degrades the worst-case rate above $\frac{1}{1+2\tau}$ (Theorem 3).
  4. Verifies the exact Pythagorean rational separation witness $\tau = \frac{49}{576}, \alpha_{\mathrm{NAG}} = \frac{9}{16}$ (exact Nesterov contraction $\frac{18}{25} < \frac{82944}{113569}$ vs. exact rational Schur–Cohn $\Delta_2 < 0$ and trajectory divergence $\|x_{240}\|^2 > 1000$ on $A = \mu I + \frac{1}{2\gamma} J$) (Theorem 4).
- **Proved analytically in `proof.md`:** Universal quantifiers over all real Hilbert spaces $\mathcal{H}$, all nonlinear $A \in \mathcal{M}_\mu(\mathcal{H})$, all real parameter continua $(\alpha, \rho, \tau)$, Opial's weak-convergence limit argument, the Schwarz-Lemma transfer-function uniqueness proof over all causal finite-memory LTI methods, and the Moreau-envelope Nesterov Lyapunov contraction.

### Open Frontier
1. **Exact contraction factor of RIPA for general $(\alpha, \rho) \in \mathbb{R} \times (0, \infty)$ when $\tau > 0$:** Theorem 2 resolves the full unrelaxed slice $\rho = 1$ and Theorem 3 proves the global minimax optimum $(\alpha^*, \rho^*) = (0, \frac{2(1+\tau)}{1+2\tau})$; deriving a single closed-form piecewise formula for $r_{\mathrm{RIPA}}(\alpha, \rho, \tau)$ across all non-optimal $(\alpha, \rho)$ pairs at $\tau > 0$ remains a clean open algebraic calculation.
2. **Exact non-asymptotic fixed-horizon $N$-step PEP rate at the critical boundary $\rho = \rho_{\mathrm{crit}}(\alpha)$:** While Theorem 1(b) proves weak convergence at $\alpha = 1/3, \rho = 1$ (and all $\rho = \rho_{\mathrm{crit}}(\alpha)$, $\alpha \neq 0$), the exact fixed-horizon rate of $\min_{k \le N} \|y_k - J_{\gamma A}(y_k)\|^2$ degrades from $O(1/N)$ to a slower sublinear rate controlled by the $O(t^4)$ Schur–Cohn degeneracy; pinning down its exact exponent and constant via $N$-step PEP is open.
3. **Inertial Forward–Backward Splitting (Moudafi–Oliny 2003; Lorenz–Pock 2015):** Extending Theorems 1–3 to the composite inclusion $0 \in (A + B)(x)$ with $A \in \mathcal{M}_{\mu_A}$ and $B$ $\beta$-cocoercive or $L$-Lipschitz remains open.

---

## 8. References

1. O. Güler, *New Proximal Point Algorithms for Convex Minimization*, SIAM Journal on Optimization, 2(4):649–664, 1992. DOI `10.1137/0802032`.
2. F. Alvarez and H. Attouch, *An Inertial Proximal Method for Maximal Monotone Operators via Discretization of a Nonlinear Oscillator with Damping*, Set-Valued Analysis, 9(1–2):3–11, 2001. DOI `10.1023/A:1011253113155`.
3. F. Alvarez, *Weak Convergence of a Relaxed and Inertial Hybrid Projection-Proximal Point Algorithm for Maximal Monotone Operators in Hilbert Space*, SIAM Journal on Optimization, 14(3):773–782, 2004. DOI `10.1137/S1052623403427859`.
4. Y. Nesterov, *Introductory Lectures on Convex Optimization: A Basic Course*, Kluwer, 2004 (Theorem 2.2.3).
5. D. A. Lorenz and T. Pock, *An Inertial Forward-Backward Algorithm for Monotone Inclusions*, Journal of Mathematical Imaging and Vision, 51:311–325, 2015. DOI `10.1007/s10851-014-0523-2`, `arXiv:1403.3522v2`.
6. H. Lin, J. Mairal, and Z. Harchaoui, *Catalyst Acceleration for First-order Convex Optimization: from Theory to Practice*, Journal of Machine Learning Research, 18(212):1–54, 2018 (§2.2 and Appendix B.2).
7. F. Iutzeler and J. M. Hendrickx, *A Generic Online Acceleration Scheme for Optimization Algorithms via Relaxation and Inertia*, Optimization Methods and Software, 34(2):383–405, 2019. DOI `10.1080/10556788.2017.1396601`, `arXiv:1603.05398v3`.
8. H. Attouch and A. Cabot, *Convergence of a Relaxed Inertial Proximal Algorithm for Maximally Monotone Operators*, Mathematical Programming, 184(1–2):243–287, 2020. DOI `10.1007/s10107-019-01412-0`.
9. W. Azizian, D. Scieur, I. Mitliagkas, S. Lacoste-Julien, and G. Gidel, *Accelerating Smooth Games by Manipulating Spectral Shapes*, AISTATS 2020, PMLR 108:1705–1715, 2020 (§4.3).
10. J. Park and E. K. Ryu, *Exact Optimal Accelerated Complexity for Fixed-Point Iterations*, ICML 2022, PMLR 162, `arXiv:2201.11413v2` (Lemma 2.1, Theorem 3.2, and Corollary D.1).
11. J. J. Maulén, I. Fierro, and J. Peypouquet, *Inertial Krasnoselskii-Mann Iterations*, Set-Valued and Variational Analysis, 32:10, 2024. `arXiv:2210.03791v4`.
12. D. Cortild and J. Peypouquet, *Krasnoselskii–Mann Iterations: Inertia, Perturbations and Approximation*, Journal of Optimization Theory and Applications, 204, 2025. DOI `10.1007/s10957-024-02600-5` (§§3.1–3.2).
13. M. Upadhyaya, S. Banert, A. B. Taylor, and P. Giselsson, *Automated tight Lyapunov analysis for first-order methods*, Mathematical Programming, 209:133–170, 2025. DOI `10.1007/s10107-024-02061-8`, `arXiv:2302.06713v3`.
