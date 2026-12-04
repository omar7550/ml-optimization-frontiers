# Exact Stability and Relaxation Frontiers, Uniqueness of the Half-Forward Weight, and Tight Strongly Monotone Contraction Factors for the Briceño-Arias–Davis Forward–Backward–Half-Forward Splitting Algorithm

## 1. Problem Formulation, Pedigree, and Summary of Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and induced norm $\|\cdot\|$. We consider the three-operator monotone inclusion problem
$$
\text{find } x_\star \in \mathcal{H} \quad \text{such that} \quad 0 \in A(x_\star) + B(x_\star) + C(x_\star),
\tag{MI}
$$
where:
- $A \colon \mathcal{H} \rightrightarrows \mathcal{H}$ is maximally monotone and $\mu_A$-strongly monotone ($\mu_A \ge 0$), written $A \in \mathcal{M}_{\mu_A}(\mathcal{H})$:
  $$
  \langle u - v, x - y \rangle \ge \mu_A \|x - y\|^2 \qquad \forall (x, u), (y, v) \in \operatorname{gra}(A);
  $$
- $B \colon \mathcal{H} \to \mathcal{H}$ is single-valued, $\mu_B$-strongly monotone, and $L$-Lipschitz continuous ($0 \le \mu_B \le L$), written $B \in \mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H})$:
  $$
  \langle B x - B y, x - y \rangle \ge \mu_B \|x - y\|^2, \qquad \|B x - B y\| \le L \|x - y\| \qquad \forall x, y \in \mathcal{H};
  $$
- $C \colon \mathcal{H} \to \mathcal{H}$ is single-valued and belongs to the sector class $\mathcal{S}_{\mu_C, L_C}(\mathcal{H})$ ($0 \le \mu_C \le L_C$):
  $$
  \langle C x - C y - \mu_C (x - y),\; L_C (x - y) - (C x - C y) \rangle \ge 0 \qquad \forall x, y \in \mathcal{H}.
  \tag{SEC}
  $$
  When $\mu_C = 0$ and $L_C > 0$, (SEC) reduces identically to $\beta$-cocoercivity with $\beta := 1 / L_C$:
  $$
  \langle C x - C y, x - y \rangle \ge \frac{1}{L_C} \|C x - C y\|^2 \qquad \forall x, y \in \mathcal{H},
  $$
  denoted $C \in \mathcal{C}_{1/L_C}(\mathcal{H}) = \mathcal{S}_{0, L_C}(\mathcal{H})$. By the Baillon–Haddad theorem, gradients of $C^{1,1}$ $\mu_C$-strongly convex, $L_C$-smooth functions satisfy $\nabla \mathcal{F}_{\mu_C, L_C}(\mathcal{H}) \subset \mathcal{S}_{\mu_C, L_C}(\mathcal{H})$. Similarly, subdifferentials of proper, closed, $\mu_A$-strongly convex functions satisfy $\partial \mathcal{F}_{\mu_A, \infty}(\mathcal{H}) \subset \mathcal{M}_{\mu_A}(\mathcal{H})$.
- We assume $\operatorname{zer}(A + B + C) \neq \emptyset$ (unique whenever $\mu_A + \mu_B + \mu_C > 0$).

**Primary Source Pedigree.** In their landmark paper, **L. M. Briceño-Arias and D. Davis (2018)** (*SIAM Journal on Optimization*, Vol. 28, No. 4, pp. 2839–2871; DOI `10.1137/17M1120099`; `arXiv:1703.03436`; live-verified citations on 2026-12-04: **107** OpenAlex, **92** Semantic Scholar with **18** influential citations, **70** Crossref, **69** OpenCitations COCI) introduced the **Forward–Backward–Half-Forward (FBHF)** splitting algorithm. Unlike Tseng's forward–backward–forward splitting (which evaluates the entire single-valued part $B + C$ twice per iteration), FBHF evaluates the non-cocoercive Lipschitz operator $B$ twice and the cocoercive operator $C$ **only once** per iteration:
$$
y_k = J_{\gamma A}\bigl(x_k - \gamma B x_k - \gamma C x_k\bigr), \qquad T_{\mathrm{FBHF}}(x_k) := y_k + \gamma\bigl(B x_k - B y_k\bigr),
\tag{FBHF}
$$
where $\gamma > 0$ is the step size and $J_{\gamma A} := (I + \gamma A)^{-1}$ is the resolvent of $\gamma A$. We also study its **relaxed** and **generalized half-forward** extensions with relaxation parameter $\rho \in (0, 2)$ and half-forward weight $\theta \in \mathbb{R}$:
$$
y_k = J_{\gamma A}\bigl(x_k - \gamma B x_k - \gamma C x_k\bigr), \qquad x_{k+1} = (1 - \rho) x_k + \rho\bigl(y_k + \theta \gamma (B x_k - B y_k)\bigr).
\tag{GR-FBHF}
$$
Setting $\theta = 1$ gives **Relaxed FBHF (R-FBHF)**, and setting $\theta = 1, \rho = 1$ recovers (FBHF).

Throughout, we use the dimensionless parameters
$$
a := \gamma L_C = \frac{\gamma}{\beta} \ge 0, \qquad b := \gamma L \ge 0, \qquad v_A := \gamma \mu_A \ge 0, \qquad v_B := \gamma \mu_B \in [0, b], \qquad v_C := \gamma \mu_C \in [0, a],
$$
and write $v := v_A + v_B = \gamma(\mu_A + \mu_B)$ and $\Delta := 1 - \frac{a}{2} - b^2$.

**Prior-Art Context and Open Questions.** Briceño-Arias and Davis (2018, Theorem 2.3 and eq. (2.3)) proved weak convergence of unrelaxed (FBHF) for $(A, B, C) \in \mathcal{M}_0 \times (\mathcal{M}_0 \cap \mathcal{L}_L) \times \mathcal{C}_{1/L_C}$ under the step-size bound
$$
\gamma < \chi(\beta, L) := \frac{4\beta}{1 + \sqrt{1 + 16\beta^2 L^2}} \quad \Longleftrightarrow \quad \frac{a}{2} + b^2 < 1 \quad (\Delta > 0),
\tag{1}
$$
and noted in Remark 6(2) of `arXiv:1703.03436` (step-size restriction eq. (4.17), with an unnumbered relaxed FBHF recurrence) an under-relaxed variant with $\rho \in (0, 1)$ under the same step-size bound $\gamma < \chi$. Recently, **Maulén, Roldán, and Vega (2025/2026)** (`arXiv:2507.18856`, *Appl. Math. Optim.* 2026) analyzed inertial/relaxed nonlinear forward–backward methods and already established **sufficiency** of strict over-relaxation $\rho < \frac{2 - a/2}{1 + b^2}$ at zero inertia (since $\frac{a}{2} + \rho(1 + b^2) < 2$ with $\rho \ge 1$ automatically implies $\gamma < \chi$; at $b = 0, a < 2$, this also specializes from Combettes & Yamada 2015, `arXiv:1407.5100`), while **Qin, Tang, and Peng (2025)** (`arXiv:2510.24489`, Theorem 3.2) proved an R-linear rate for a momentum FBHF variant. Neither Briceño-Arias–Davis (2018), Ryu–Taylor–Bergeling–Giselsson (2020, who explicitly noted FBHF was outside their OSPEP study), Ryu–Hannah–Yin (2022), Upadhyaya–Banert–Taylor–Giselsson (2025), AutoLyap (`arXiv:2506.24076`), Maulén–Roldán–Vega (2025/2026), nor Qin–Tang–Peng (2025) resolved the following four fundamental questions:

1. **Sharpness of $\gamma < \chi$ and the complete $(\gamma L_C, \gamma L, \rho)$ stability frontier:** Is $\frac{a}{2} + b^2 < 1$ sharp for unrelaxed FBHF (even on convex composite saddle-point problems where $A = \partial g$ and $C = \nabla f$)? Is $\frac{a}{2} + \rho(1 + b^2) < 2$ sharp for over-relaxation $\rho \in [1, 2)$? And can under-relaxation $\rho \in (0, 1)$ strictly enlarge the step-size region **beyond $\gamma < \chi$ and beyond $\gamma L_C = 2$**?
2. **Uniqueness of the half-forward weight $\theta = 1$:** Can modifying the half-forward correction $y_k + \theta \gamma (B x_k - B y_k)$ to $\theta \neq 1$ (with or without relaxation $\rho \in (0, 2)$) preserve convergence for small step sizes?
3. **Exact 1-step strongly monotone contraction factors and phase transitions:** What is the exact tight contraction factor of (FBHF) when strong monotonicity resides in $A$, $B$, $C$, or jointly in all three, and how does the cocoercive constant $L_C$ interact with the Lipschitz constant $L$?
4. **Optimal step size and comparison to the classical energy bound:** Does the optimal step size $\gamma^*$ for strongly monotone FBHF stay below the classical barrier, or can it move into a coupled regime and reach the monotone boundary $\gamma = \chi$ where the classical energy bound degenerates to $1$?

### Main Results Overview

- **Theorem 1 (Complete Stability & Relaxation Frontier for Relaxed FBHF on $\mathcal{M}_0 \times (\mathcal{M}_0 \cap \mathcal{L}_L) \times \mathcal{C}_{1/L_C}$):**
  - *(a) Exact Over-Relaxation Frontier ($\rho \in [1, 2)$):* An exact 2-square rational SOS identity proves weak convergence in every real Hilbert space whenever $\frac{a}{2} + \rho(1 + b^2) < 2$ (providing a direct SOS proof of the sufficiency established at zero inertia by Maulén–Roldán–Vega 2025/2026 and at $b = 0$ by Combettes–Yamada 2015), **and also on the exact $b = 0$ boundary** $0 < a < 2, \rho = 2 - \frac{a}{2}$ (where `(SOS-1a)` still forces $Q_A, Q_C, u_C - \frac{a}{2} d_y \to 0 \implies d_y \to 0$). Conversely, for **every** $(a, b, \rho)$ with $\rho \in [1, 2)$ strictly outside the frontier ($\frac{a}{2} + \rho(1 + b^2) > 2$), an explicit global 2D (or 1D) linear triple $(A, B, C) \in \mathcal{M}_0 \times (\mathcal{M}_0 \cap \mathcal{L}_L) \times \mathcal{C}_{1/L_C}$ exhibits **exponential divergence**: for $b > 0$, Case A `(W-1a)` satisfies $|M_\rho|^2 - 1 = \frac{4\rho b^2}{(1 - a/2)^2 + b^2}\bigl(\frac{a}{2} + \rho(1 + b^2) - 2\bigr)$ (which also yields a **non-convergent unit-circle rotation** on the $b > 0$ boundary $\frac{a}{2} + \rho(1 + b^2) = 2$); for $b = 0$, Case B gives $M_\rho = 1 - \rho a < -1$ when $\rho a > 2$ and $|M_\rho|^2 - 1 = \frac{\rho^2(a/2 + \rho - 2)^2}{q(2p - q)} > 0$ when $0 < a < 2, \rho a \le 2, \frac{a}{2} + \rho > 2$ (including $\rho a = 2$ for $\rho \in (1, 2)$), while the boundary point $(a, b, \rho) = (2, 0, 1)$ gives the period-2 cycle $M_1 = -1$.
  - *(b) Sharpness of Classical FBHF ($\rho = 1$) Within Pure Convex Composite Saddle-Point Problems:* For every $a > 0, b \ge 0$, the explicit 2D convex composite saddle-point problem with $A = N_{\mathbb{R} e_1} = \partial \iota_{\mathbb{R} e_1}$, $C = \nabla\!\left(\frac{L_C}{2}\langle e, x \rangle^2\right)$ ($e = \frac{1}{\sqrt{1+b^2}}(1, -b)^\top$), and $B = L J$ has unique zero $0$ and yields a **real symmetric** iteration matrix $T_{\mathrm{FBHF}}$ with characteristic polynomial $p(\lambda) = \lambda^2 - (1 - b^2 - a)\lambda - b^2$ and $p(-1) = 2\bigl(1 - \frac{a}{2} - b^2\bigr)$. Hence $\gamma < \chi$ cannot be improved by any $\varepsilon > 0$ even when $A \in \partial \mathcal{F}_{0, \infty}$ and $C \in \nabla \mathcal{F}_{0, L_C}$: every $\gamma > \chi$ exhibits real-eigenvalue oscillatory exponential divergence ($\lambda_- < -1$), and $\gamma = \chi$ exhibits the exact rational period-2 cycle $T_{\mathrm{FBHF}} v_- = -v_-$ with $v_- = (1 - b^2, -2b)^\top$.
  - *(c) Enlarged Under-Relaxation Super-Step-Size Region ($\rho \in (0, 1)$):* An exact 3-square rational SOS identity proves weak Hilbert-space convergence of R-FBHF whenever
    $$
    \frac{a}{2} + \rho + 2(1 - \rho) b + \rho b^2 < 2 \quad \Longleftrightarrow \quad \rho(1 - b)^2 + \frac{a}{2} < 2(1 - b).
    \tag{2}
    $$
    For every $\rho \in (0, 1)$ and $b \in [0, 1)$, $2(1 - b) - \rho(1 - b)^2 > 1 - b^2$, so (2) strictly enlarges Briceño-Arias–Davis's region $\gamma < \chi$ and breaks the classical $\gamma L_C < 2$ barrier all the way up to $\gamma L_C < 4 - 2\rho \in (2, 4)$. Strictly outside (2), explicit rational pairwise-PEP witnesses exhibit strict 1-step expansion ($\|x_\rho^+\|^2 > \|x\|^2$), while every global-operator stability region obeys the universal ceilings $b \le 1$ and $\rho a \le 2$.
- **Theorem 2 (Exact Algebraic Uniqueness of $\theta = 1$ Under Arbitrary Relaxation $\rho \in (0, 2)$):**
  For **every** $\theta \neq 1$, **every** $\rho \in (0, 2)$, **every** $L > 0$, and **every** step size $\gamma > 0$ (arbitrarily small), the 2D linear inclusion $A = c_A J, B = L J, C = 0$ satisfies the exact polynomial identity
  $$
  16 \widetilde{R}_\rho^2 - \bigl(4 + \widetilde{R}_\rho^2 - \widetilde{C}_\rho^2\bigr)^2 \;\equiv\; 16 \, \rho^2 \, (\theta - 1)^2 \, b^2 > 0,
  $$
  guaranteeing an explicit $c_A \in \mathbb{R}$ (and explicit rational approximations $c_A \in \mathbb{Q}$) for which $|M_{\rho,\theta}| > 1$ and (GR-FBHF) **exponentially diverges**. Thus $\theta = 1$ is the unique half-forward weight with a nonzero step-size budget.
- **Theorem 3 (Exact 1-Step Contraction Factors and Phase Transitions of Strongly Monotone FBHF):**
  - *(a) Phase I — Joint Strong Monotonicity ($v = v_A + v_B \ge 0, v_C \ge 0$) with 100% Global 1D Convex Attainment:* Whenever $v + v_C > 0$, $1 - b - v_C > 0$, $v\bigl((1 - b)^2 - v_C\bigr) \ge v_C b (1 - b)$ (automatic for all $v > 0$ when $v_C = 0$), and $a \le a_{\mathrm{crit}}(b, v, v_C) := 2(1 - b) - v_C + \frac{2 b v_C (1 - b + v)}{(1 - b)(v + v_C)}$ (which simplifies to $\frac{a}{2} + b \le 1$ when $v_C = 0$), an exact 3-square rational SOS identity proves the exact tight contraction factor
    $$
    \rho_{\mathrm{I}}(b, v, v_C) = \frac{(1 - v_C)(1 - b) + v b}{1 - b + v},
    $$
    globally attained by an explicit 1D convex witness ($A = \mu_A I$, $C = \mu_C I$, $B(z) = \mu_B z + (L - \mu_B)\max(0, z - y_0)$). In particular, when $v_C = 0$ and $\frac{a}{2} + b \le 1$, the cocoercive operator $C \in \mathcal{C}_{1/L_C}$ incurs **zero contraction penalty** relative to pure Tseng FBF ($C \equiv 0$).
  - *(b) Phase II — Coupled Cocoercive–Lipschitz Regime ($\frac{a}{2} + b > 1$, $\frac{a}{2} + b^2 \le 1$, $v = v_A + v_B > 0$, $v_C = 0$):* An exact 2-square SOS identity (via exact cancellation of the constant term and exact AM-GM perfect square) proves the closed-form bound
    $$
    \rho_{\mathrm{II}}(a, b, v) = \frac{\sqrt{(2 - a) K_1 M} + a \Delta}{2 K_2},
    $$
    where $\Delta = 1 - \frac{a}{2} - b^2$, $K_1 = (2 - a)(1 - b^2) + 4 v b^2$, $M = 1 - b^2 + (2 - a) v$, and $K_2 = 1 - \frac{a^2}{4} - b^2 + (2 - a) v$. This glues **$C^1$-smoothly** to $\rho_{\mathrm{I}}$ along $\frac{a}{2} + b = 1$, equals $1$ identically at $v = 0$, and certifies **strict geometric contraction even on the monotone boundary $\Delta = 0$**:
    $$
    \rho_{\mathrm{II}}\bigl(2(1 - b^2), b, v\bigr) = \sqrt{\frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v}} < 1.
    $$
    It is **globally attained** at the boundary $\Delta = 0$ by an explicit 2D linear witness ($B = L J$, $A = \mu_A I + c_A J$, $C \in \mathcal{C}_{1/L_C}$) whenever $3 b^4 + 6 b^2 - 1 \ge 0$ or $v \le v_{\max}(b)$. In the Phase II interior $\Delta > 0$, $\rho_{\mathrm{II}}$ is the exact optimum of the $A_{xy} = A_{yy} = 0$ sub-family of the 4-multiplier SOS relaxation `(18)` and is attained on the full pairwise-PEP relaxation whenever the rank-2 triangle condition $|1 - s| \le \frac{\lambda_d s}{b} \le 1 + s$ (and remaining pairwise slacks) hold, whereas in the complementary high-$v$/small-$b$ corner (e.g. $(a, b, v_A, v_B) = (19/10, 1/10, 10, 0)$) allowing nonzero $(A_{xy}, A_{yy})$ in `(18)` already produces a strictly smaller certified upper bound $r = \frac{670983}{20875000} < \rho_{\mathrm{II}}^2$ (see Sections 5.3 and 6.3).
  - *(c) Strongly Monotone Cocoercive Operator ($v_C > 0$, $v_A = v_B = 0$):* Whenever $\frac{a + v_C}{2} + b^2 \le 1$ ($0 < v_C \le a$, $0 \le b < 1$), an exact 2-square rational SOS identity proves
    $$
    \|T_{\mathrm{FBHF}}(x) - x_\star\|^2 \le \left(1 - 2 v_C + \frac{v_C^2}{1 - b^2}\right)\|x - x_\star\|^2,
    $$
    certifying strict contraction for all $0 < v_C < 2(1 - b^2)$. At the boundary $\frac{a + v_C}{2} + b^2 = 1$, this rate is **unconditionally globally attained** for every $b \in (0, 1)$ and $v_C \in (0, 1 - b^2)$ by an explicit 2D linear triple $(A = c_A J, B = L J, C \in \mathcal{S}_{\mu_C, L_C})$ (and at the endpoint $v_C = a = 1 - b^2$ by $A = N_{\{0\}}, B = L J, C = \mu_C I$).
- **Theorem 4 (Strict Improvement Over the Classical Energy Rate & Exact Optimal Step-Size Dichotomy):**
  For every $\mu = \mu_A + \mu_B > 0$, $L > 0$, $L_C > 0$, and $\gamma \in (0, \chi]$, our certified bound $\rho_{\mathrm{FBHF}}(\gamma)$ strictly beats the standard energy-inequality rate $\rho_{\mathrm{class}}(\gamma) = \sqrt{1 - \frac{2\gamma\mu\Delta}{\Delta + 2\gamma\mu}}$ derived from Lemma 2.1 (which degenerates to $1$ at $\gamma = \chi$). Moreover, the global minimizer $\gamma^*$ of $\rho_{\mathrm{FBHF}}(\gamma)$ on $(0, \chi]$ obeys a sharp dichotomy:
  - if $L_C \le 2\sqrt{\mu L}$, then $\gamma^* = \gamma_{\mathrm{Tseng}}^* := \frac{1}{L + \sqrt{\mu L}} \le \gamma_{\mathrm{I}} := \frac{1}{L + L_C/2}$ lies in Phase I and achieves the exact pure-Tseng optimal rate $\frac{L + 2\sqrt{\mu L}}{(\sqrt{L} + \sqrt{\mu})^2} = 1 - \frac{\mu}{(\sqrt{L} + \sqrt{\mu})^2}$;
  - if $L_C > 2\sqrt{\mu L}$, then $\rho_{\mathrm{FBHF}}'(\gamma_{\mathrm{I}}^+) = \rho_{\mathrm{I}}'(\gamma_{\mathrm{I}}) < 0$, so every global minimizer $\gamma^*$ of $\rho_{\mathrm{FBHF}}(\gamma)$ on $(0, \chi]$ lies strictly inside Phase II ($\gamma^* \in (\gamma_{\mathrm{I}}, \chi]$) and strictly improves upon the entire Phase I range $(0, \gamma_{\mathrm{I}}]$ (note that $\gamma^*$ may lie strictly in the interior $(\gamma_{\mathrm{I}}, \chi)$ rather than at $\chi$, as witnessed at $(L, L_C, \mu) = (\frac{1}{10}, \frac{99}{50}, 1)$ where $\rho_{\mathrm{FBHF}}(\frac{19}{20})^2 < \frac{1}{3} < \frac{101}{299} = \rho_{\mathrm{FBHF}}(1)^2$).

---

## 2. Translation Reduction, Gram Representation, and Master Identity

Let $x_\star \in \operatorname{zer}(A + B + C)$, so there exists $a_\star \in A(x_\star)$ with $a_\star + B(x_\star) + C(x_\star) = 0$. Define the shifted operators
$$
\widetilde{A}(z) := A(z + x_\star) - a_\star, \qquad \widetilde{B}(z) := B(z + x_\star) - B(x_\star), \qquad \widetilde{C}(z) := C(z + x_\star) - C(x_\star).
$$
Then $0 \in \widetilde{A}(0)$, $\widetilde{B}(0) = 0$, $\widetilde{C}(0) = 0$, every membership class ($\mathcal{M}_{\mu_A}$, $\partial \mathcal{F}_{\mu_A, \infty}$, $\mathcal{M}_{\mu_B} \cap \mathcal{L}_L$, $\mathcal{S}_{\mu_C, L_C}$, $\nabla \mathcal{F}_{\mu_C, L_C}$) is preserved verbatim, and (GR-FBHF) commutes with the shift $z \mapsto z - x_\star$. Without loss of generality we set
$$
x_\star = 0, \qquad 0 \in A(0), \qquad B(0) = 0, \qquad C(0) = 0.
$$

For a single step from $x \in \mathcal{H}$, write
$$
y := J_{\gamma A}(x - \gamma B x - \gamma C x), \qquad u_B := \gamma B x, \qquad v_B := \gamma B y, \qquad u_C := \gamma C x,
$$
$$
d_y := x - y, \qquad d_B := u_B - v_B, \qquad a_y := x - y - u_B - u_C \in \gamma A(y).
$$
Then the unrelaxed, generalized, and relaxed next iterates are
$$
x^+ = y + d_B, \qquad x^+_\theta = y + \theta d_B, \qquad x^+_{\rho,\theta} = (1 - \rho) x + \rho x^+_\theta.
$$
With the 5-tuple $V := [x, y, u_B, v_B, u_C] \in \mathcal{H}^5$, every operator membership inequality at the points $\{0, x, y\}$ is a nonnegative quadratic form $Q_j(V) \ge 0$:
$$
\begin{aligned}
Q_A(V) &:= \langle a_y, y \rangle - v_A \|y\|^2 \ge 0, \\
Q_{B,y0}(V) &:= \langle v_B, y \rangle - v_B \|y\|^2 \ge 0, \\
Q_{B,xy}^{\mathrm{mon}}(V) &:= \langle d_B, d_y \rangle - v_B \|d_y\|^2 \ge 0, \\
Q_{B,xy}^{\mathrm{lip}}(V) &:= b^2 \|d_y\|^2 - \|d_B\|^2 \ge 0, \\
Q_C(V) &:= \langle u_C - v_C x,\; a x - u_C \rangle \ge 0,
\end{aligned}
\tag{Q}
$$
along with $Q_{B,x0}^{\mathrm{mon}}(V) := \langle u_B, x \rangle - v_B \|x\|^2 \ge 0$, $Q_{B,x0}^{\mathrm{lip}}(V) := b^2\|x\|^2 - \|u_B\|^2 \ge 0$, and $Q_{B,y0}^{\mathrm{lip}}(V) := b^2\|y\|^2 - \|v_B\|^2 \ge 0$. Notice the key cancellation:
$$
Q_A(V) + Q_{B,y0}(V) = \langle x - y - d_B - u_C,\; y \rangle - (v_A + v_B)\|y\|^2,
\tag{3}
$$
in which $u_B$ and $v_B$ enter **exclusively** through their difference $d_B = u_B - v_B$, and $\mu_A, \mu_B$ enter **exclusively** through their sum $v = v_A + v_B$.

**Lemma 2.1 (Fundamental Exact Expansion).** For any $V = [x, y, u_B, v_B, u_C] \in \mathcal{H}^5$ and any $\rho \in \mathbb{R}$, setting $x_\rho^+ := (1 - \rho) x + \rho(y + d_B)$, the following exact Hilbert-space identities hold:
$$
\|x^+\|^2 - \|x\|^2 + 2\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) = -\|d_y\|^2 + \|d_B\|^2 - 2\langle u_C, y \rangle - 2 v \|y\|^2,
\tag{4}
$$
$$
\|x_\rho^+\|^2 - \|x\|^2 = \rho\bigl(\|x^+\|^2 - \|x\|^2\bigr) - \rho(1 - \rho)\|d_B - d_y\|^2.
\tag{5}
$$

*Proof.* Expanding $\|y + d_B\|^2 - \|x\|^2 + 2\langle x - y - d_B - u_C, y \rangle - 2v\|y\|^2$:
$$
\|y\|^2 + 2\langle y, d_B \rangle + \|d_B\|^2 - \|x\|^2 + 2\langle x, y \rangle - 2\|y\|^2 - 2\langle d_B, y \rangle - 2\langle u_C, y \rangle - 2v\|y\|^2
$$
$$
= -(\|x\|^2 - 2\langle x, y \rangle + \|y\|^2) + \|d_B\|^2 - 2\langle u_C, y \rangle - 2v\|y\|^2 = -\|d_y\|^2 + \|d_B\|^2 - 2\langle u_C, y \rangle - 2v\|y\|^2,
$$
proving (4). Identity (5) is the standard Hilbert-space affine-combination identity $\|(1-\rho)x + \rho x^+\|^2 = (1-\rho)\|x\|^2 + \rho\|x^+\|^2 - \rho(1-\rho)\|x^+ - x\|^2$, since $x^+ - x = (y - x) + d_B = d_B - d_y$. $\square$

---

## 3. Proof of Theorem 1 (Complete Stability & Relaxation Frontier on $\mathcal{M}_0 \times (\mathcal{M}_0 \cap \mathcal{L}_L) \times \mathcal{C}_{1/L_C}$)

Throughout this section, $v_A = v_B = v_C = 0$ (so $v = 0$, $Q_C(V) = a\langle u_C, x \rangle - \|u_C\|^2 \ge 0$ for $a > 0$, and $u_C = 0$ when $a = 0$).

### 3.1. Exact SOS Identities and Weak Convergence for Parts (a) and (c)

Substitute (4) into (5) and expand $\|d_B - d_y\|^2 = \|d_y\|^2 + \|d_B\|^2 - 2\langle d_B, d_y \rangle$:
$$
\begin{aligned}
\|x_\rho^+\|^2 - \|x\|^2 + 2\rho\bigl(Q_A(V) + Q_{B,y0}(V)\bigr)
&= -\rho(2 - \rho)\|d_y\|^2 + \rho^2 \|d_B\|^2 + 2\rho(1 - \rho)\langle d_B, d_y \rangle - 2\rho\langle u_C, y \rangle.
\end{aligned}
\tag{6}
$$
When $a > 0$, rewrite $-2\rho\langle u_C, y \rangle = -2\rho\langle u_C, x \rangle + 2\rho\langle u_C, d_y \rangle$ and add $\frac{2\rho}{a} Q_C(V) = 2\rho\langle u_C, x \rangle - \frac{2\rho}{a}\|u_C\|^2$:
$$
-2\rho\langle u_C, y \rangle + \frac{2\rho}{a} Q_C(V) = -\frac{2\rho}{a}\|u_C\|^2 + 2\rho\langle u_C, d_y \rangle = \frac{\rho a}{2}\|d_y\|^2 - \frac{2\rho}{a}\left\|u_C - \frac{a}{2} d_y\right\|^2.
\tag{7}
$$
(When $a = 0$, $u_C = 0$ and both sides of (7) are identically $0$.) Combining (6) and (7) yields the exact identity:
$$
\begin{aligned}
&\|x\|^2 - \|x_\rho^+\|^2 - 2\rho\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) - \frac{2\rho}{a} Q_C(V) \\
&\qquad = \rho\left(2 - \rho - \frac{a}{2}\right)\|d_y\|^2 - \rho^2 \|d_B\|^2 - 2\rho(1 - \rho)\langle d_B, d_y \rangle + \frac{2\rho}{a}\left\|u_C - \frac{a}{2} d_y\right\|^2.
\end{aligned}
\tag{8}
$$

**Case 1: Over-Relaxation ($\rho \in [1, 2)$) — Proof of Theorem 1(a) Sufficiency.**
Adding $\rho^2 Q_{B,xy}^{\mathrm{lip}}(V) = \rho^2(b^2\|d_y\|^2 - \|d_B\|^2)$ and $2\rho(\rho - 1) Q_{B,xy}^{\mathrm{mon}}(V) = 2\rho(\rho - 1)\langle d_B, d_y \rangle$ (both multipliers $\rho^2 > 0$ and $2\rho(\rho - 1) \ge 0$ are nonnegative!) to (8) cancels $-\rho^2\|d_B\|^2 - 2\rho(1-\rho)\langle d_B, d_y\rangle$ identically and yields the exact 2-square rational SOS identity:
$$
\begin{aligned}
\|x\|^2 - \|x_\rho^+\|^2
&= 2\rho\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) + \frac{2\rho}{a} Q_C(V) + \rho^2 Q_{B,xy}^{\mathrm{lip}}(V) + 2\rho(\rho - 1) Q_{B,xy}^{\mathrm{mon}}(V) \\
&\quad + \rho\left(2 - \rho - \frac{a}{2} - \rho b^2\right)\|d_y\|^2 + \frac{2\rho}{a}\left\|u_C - \frac{a}{2} d_y\right\|^2.
\end{aligned}
\tag{SOS-1a}
$$
(For $a = 0$, omit the two $\frac{2\rho}{a}$ terms.) Whenever $\frac{a}{2} + \rho(1 + b^2) < 2$, every term on the right-hand side is nonnegative, and the coefficient $c_{\mathrm{over}} := \rho\bigl(2 - \rho - \frac{a}{2} - \rho b^2\bigr) > 0$.

**Case 2: Under-Relaxation ($\rho \in (0, 1)$) — Proof of Theorem 1(c) Sufficiency.**
When $b > 0$, observe the exact rational identity
$$
\begin{aligned}
&\rho\left(\rho + \frac{1 - \rho}{b}\right)\bigl(b^2\|d_y\|^2 - \|d_B\|^2\bigr) + \frac{\rho(1 - \rho)}{b}\|d_B - b d_y\|^2 \\
&\qquad = \bigl(\rho^2 b^2 + 2\rho(1 - \rho) b\bigr)\|d_y\|^2 - \rho^2 \|d_B\|^2 - 2\rho(1 - \rho)\langle d_B, d_y \rangle.
\end{aligned}
$$
Substituting this into (8) gives the exact 3-square rational SOS identity for all $\rho \in (0, 1)$, $b > 0$, $a > 0$:
$$
\begin{aligned}
\|x\|^2 - \|x_\rho^+\|^2
&= 2\rho\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) + \frac{2\rho}{a} Q_C(V) + \rho\left(\rho + \frac{1 - \rho}{b}\right) Q_{B,xy}^{\mathrm{lip}}(V) \\
&\quad + \rho\left(2(1 - b) - \rho(1 - b)^2 - \frac{a}{2}\right)\|d_y\|^2 + \frac{\rho(1 - \rho)}{b}\|d_B - b d_y\|^2 + \frac{2\rho}{a}\left\|u_C - \frac{a}{2} d_y\right\|^2.
\end{aligned}
\tag{SOS-1c}
$$
(If $b = 0$, $d_B = 0$ and the $Q_{B,xy}^{\mathrm{lip}}$ and $\|d_B - b d_y\|^2$ terms vanish identically; if $a = 0$, $u_C = 0$ and the two $\frac{2\rho}{a}$ terms vanish identically.) Note that
$$
2 - \rho - \frac{a}{2} - \rho b^2 - 2(1 - \rho) b = 2(1 - b) - \rho(1 - b)^2 - \frac{a}{2},
$$
and for every $\rho \in (0, 1)$ and $b \in [0, 1)$,
$$
\bigl[2(1 - b) - \rho(1 - b)^2\bigr] - (1 - b^2) = (1 - b)\bigl[2 - \rho(1 - b) - (1 + b)\bigr] = (1 - b)^2(1 - \rho) > 0,
$$
strictly enlarging Briceño-Arias–Davis's step-size bound $\frac{a}{2} < 1 - b^2$ and allowing $a = \gamma L_C$ up to $4 - 2\rho \in (2, 4)$ as $b \to 0^+$.

**Weak Convergence in Any Real Hilbert Space $\mathcal{H}$ (for both (SOS-1a) and (SOS-1c)).**
Whenever $c_{\mathrm{margin}} > 0$ (where $c_{\mathrm{margin}} = \rho(2 - \rho - \frac{a}{2} - \rho b^2)$ for $\rho \in [1, 2)$, and $c_{\mathrm{margin}} = \rho(2(1-b) - \rho(1-b)^2 - \frac{a}{2})$ for $\rho \in (0, 1)$), shifting back to an arbitrary $x_\star \in \operatorname{zer}(A + B + C)$ gives for every $k \ge 0$:
$$
\|x_{k+1} - x_\star\|^2 \le \|x_k - x_\star\|^2 - c_{\mathrm{margin}} \|x_k - y_k\|^2.
$$
Hence:
1. $(x_k)$ is Fejér monotone with respect to $\operatorname{zer}(A + B + C)$, so $(x_k)$ is bounded and $\lim_{k \to \infty}\|x_k - x_\star\|$ exists for every $x_\star \in \operatorname{zer}(A + B + C)$.
2. Summing over $k \ge 0$ gives $\sum_{k=0}^\infty \|x_k - y_k\|^2 \le \frac{1}{c_{\mathrm{margin}}}\|x_0 - x_\star\|^2 < \infty$, hence $\|x_k - y_k\| \to 0$ strongly.
3. Let $\bar{x}$ be any weak cluster point of $(x_k)$, with $x_{k_j} \rightharpoonup \bar{x}$. Since $\|x_{k_j} - y_{k_j}\| \to 0$, we also have $y_{k_j} \rightharpoonup \bar{x}$. By definition of $y_k = J_{\gamma A}(x_k - \gamma B x_k - \gamma C x_k)$,
   $$
   r_k := \frac{x_k - y_k}{\gamma} + (B y_k - B x_k) + (C y_k - C x_k) \in (A + B + C)(y_k).
   $$
   Since $B$ is $L$-Lipschitz and $C$ is $L_C$-Lipschitz (as $1/L_C$-cocoercivity implies $L_C$-Lipschitz continuity), $\|r_k\| \le \bigl(\gamma^{-1} + L + L_C\bigr)\|x_k - y_k\| \to 0$ strongly. Because $B + C$ is monotone and continuous with $\operatorname{dom}(B + C) = \mathcal{H}$, the sum $A + B + C$ is maximally monotone (Rockafellar's sum theorem), so its graph is sequentially weak–strong closed. Therefore $0 \in (A + B + C)(\bar{x})$, i.e. $\bar{x} \in \operatorname{zer}(A + B + C)$.
4. By Opial's lemma, the entire sequence $(x_k)$ converges weakly to a point $x_\star \in \operatorname{zer}(A + B + C)$.

**Exact Boundary Convergence at $b = 0$, $0 < a < 2$, $\rho = 2 - \frac{a}{2}$.**
When $b = 0$ ($B \equiv 0$), $0 < a < 2$, and $\rho = 2 - \frac{a}{2} \in (1, 2)$, the $\|d_y\|^2$ coefficient in (SOS-1a) vanishes, yet (SOS-1a) still gives
$$
\|x_k - x_\star\|^2 - \|x_{k+1} - x_\star\|^2 = 2\rho\, Q_A(V_k) + \frac{2\rho}{a} Q_C(V_k) + \frac{2\rho}{a}\left\|u_{C,k} - \frac{a}{2} d_{y,k}\right\|^2 \ge 0.
$$
Hence $(x_k)$ is Fejér monotone (bounded), $y_k = J_{\gamma A}(x_k - \gamma C x_k)$ is also bounded (by nonexpansiveness of $J_{\gamma A}$ and $L_C$-Lipschitzness of $C$), and telescoping forces $Q_A(V_k) \to 0$, $Q_C(V_k) \to 0$, and $e_k := u_{C,k} - \frac{a}{2} d_{y,k} \to 0$ strongly (in shifted coordinates $x_\star = 0$). Substituting $u_{C,k} = \frac{a}{2} d_{y,k} + e_k$ into $Q_A(V_k) = \langle d_{y,k} - u_{C,k}, y_k \rangle = (1 - \frac{a}{2})\langle d_{y,k}, y_k \rangle - \langle e_k, y_k \rangle \to 0$ (using $1 - \frac{a}{2} > 0$ and boundedness of $(y_k)$) yields $\langle d_{y,k}, y_k \rangle \to 0$. Substituting into $Q_C(V_k)/a = \langle u_{C,k}, x_k \rangle - \frac{1}{a}\|u_{C,k}\|^2 = \frac{a}{2}\langle d_{y,k}, x_k \rangle - \frac{a}{4}\|d_{y,k}\|^2 + o(1) \to 0$ (using boundedness of $(x_k, d_{y,k})$) yields $2\langle d_{y,k}, x_k \rangle - \|d_{y,k}\|^2 \to 0$. Subtracting $2\langle d_{y,k}, y_k \rangle \to 0$ and using $x_k - y_k = d_{y,k}$ gives $\|d_{y,k}\|^2 \to 0$, i.e., $\|x_k - y_k\| \to 0$ strongly. Steps 3–4 above then conclude weak convergence of $(x_k)$ to a zero of $A + C$. $\square$

### 3.2. Exact Sharpness of Over-Relaxation $\frac{a}{2} + \rho(1 + b^2) < 2$ (Part (a) Necessity)

Identify $\mathbb{R}^2 \cong \mathbb{C}$ via $(u, v) \leftrightarrow u + i v$ so that the $90^\circ$ counterclockwise rotation $J = \begin{pmatrix}0 & -1 \\ 1 & 0\end{pmatrix}$ corresponds to multiplication by $i$.

**Case A ($b > 0$, $a \ge 0$, $\rho \in [1, 2)$).** Define the global $2 \times 2$ linear operators
$$
\gamma A := b J, \qquad \gamma B := b J, \qquad \gamma C := \frac{a b}{(1 - a/2)^2 + b^2}\left(b I + \left(1 - \frac{a}{2}\right) J\right).
\tag{W-1a}
$$
We verify every hypothesis explicitly:
1. $A \in \mathcal{M}_0(\mathbb{R}^2)$ since $A^\top = -A$ ($\langle A z, z \rangle = 0$).
2. $B \in \mathcal{M}_0(\mathbb{R}^2) \cap \mathcal{L}_L(\mathbb{R}^2)$ since $B^\top = -B$ and $\|B\|_2 = L$.
3. $C \in \mathcal{C}_{1/L_C}(\mathbb{R}^2)$: in $\mathbb{C}$, $\gamma C = \frac{i a b}{(1 - a/2) + i b}$ (and $C = 0$ when $a = 0$). Letting $D := (1 - a/2)^2 + b^2 > 0$, for $a > 0$ we have
   $$
   \operatorname{Re}(\gamma C) = \frac{a b^2}{D}, \qquad |\gamma C|^2 = \frac{a^2 b^2}{D} = a \operatorname{Re}(\gamma C),
   $$
   so $\langle C z, z \rangle = \frac{1}{L_C}\|C z\|^2$ holds with exact equality for all $z \in \mathbb{R}^2$.
4. **Unique zero $x_\star = 0$:** When $a > 0$, $\operatorname{Re}(\gamma(A + B + C)) = \frac{a b^2}{D} > 0$, so $A + B + C$ is invertible. When $a = 0$, $\gamma(A + B + C) = 2 b J$ is invertible. Thus $\operatorname{zer}(A + B + C) = \{0\}$.
5. **Exact iteration multiplier $M_\rho \in \mathbb{C}$:** In $\mathbb{C}$,
   $$
   1 - \gamma B - \gamma C = 1 - i b - \frac{i a b}{(1 - a/2) + i b} = \frac{(1 + i b)\bigl((1 - a/2) - i b\bigr)}{(1 - a/2) + i b}.
   $$
   Dividing by $1 + \gamma A = 1 + i b$ yields
   $$
   Y = \frac{(1 - a/2) - i b}{(1 - a/2) + i b}, \qquad 1 - Y = \frac{2 i b}{(1 - a/2) + i b}, \qquad M_\rho = 1 - \rho(1 - i b)(1 - Y) = 1 - \frac{2 i \rho b(1 - i b)}{(1 - a/2) + i b}.
   $$
   Therefore
   $$
   \operatorname{Re}(M_\rho - 1) = \frac{-2\rho b^2 (2 - a/2)}{D}, \qquad |M_\rho - 1|^2 = \frac{4\rho^2 b^2 (1 + b^2)}{D},
   $$
   and adding $2\operatorname{Re}(M_\rho - 1) + |M_\rho - 1|^2$ gives the exact rational identity
   $$
   |M_\rho|^2 - 1 = \frac{4\rho b^2}{(1 - a/2)^2 + b^2}\left(\frac{a}{2} + \rho(1 + b^2) - 2\right).
   \tag{9}
   $$
   Hence for every $b > 0, a \ge 0, \rho \in [1, 2)$:
   - if $\frac{a}{2} + \rho(1 + b^2) > 2$, then $|M_\rho| > 1$ and $\|x_k\| = |M_\rho|^k \|x_0\| \to \infty$ exponentially;
   - if $\frac{a}{2} + \rho(1 + b^2) = 2$, then $|M_\rho| = 1$ and $M_\rho - 1 = \frac{-2 i \rho b(1 - i b)}{(1 - a/2) + i b} \neq 0$, so $M_\rho$ is a nontrivial rotation on the unit circle and $x_k = M_\rho^k x_0$ never converges for any $x_0 \neq 0$.

**Case B ($b = 0$, $B \equiv 0$, $a > 0$, $\rho \in [1, 2)$).**
- If $\rho a > 2$ (which covers all $a > 2$ when $\rho \in [1, 2)$, all $a \ge 2$ when $\rho \in (1, 2)$, and all $a \in (0, 2)$ with $\rho > 2/a$): take the 1D linear witness $A = 0$, $B = 0$, $C = L_C I$ ($\gamma C = a I \in \mathcal{C}_{1/L_C}$), with unique zero $0$. Then $M_\rho = 1 - \rho a < -1$, giving exponential divergence. (At the boundary point $a = 2, \rho = 1$, this same 1D witness gives $M_1 = -1$, a non-convergent period-2 orbit.)
- If $0 < a < 2$, $\rho a \le 2$, and $\frac{a}{2} + \rho > 2$ (which forces $\rho \in (1, 2)$ and covers every remaining point in the strict exterior, including $\rho a = 2$ for $\rho \in (1, 2)$): set
  $$
  p := \rho - 1 > 0, \qquad q := \rho\left(1 - \frac{a}{2}\right) > 0, \qquad r := \frac{\rho a}{2} > 0,
  $$
  so $q + r = \rho = p + 1$, $q - p = 1 - r = 1 - \frac{\rho a}{2} \ge 0$, and $2 p - q = \rho\bigl(1 + \frac{a}{2}\bigr) - 2 = \bigl(\rho + \frac{a}{2} - 2\bigr) + (\rho - 1)\frac{a}{2} > 0$. Define $K := q(2p - q) > 0$ and $\delta^* := \frac{p r}{\sqrt{K(K + r^2)}}$. Observe that $\delta^* \in (0, 1)$, because $K - p^2 = -(q - p)^2$ gives
  $$
  K(K + r^2) - p^2 r^2 = K^2 - r^2(q - p)^2 = \bigl(K - r(q - p)\bigr)\bigl(K + r(q - p)\bigr),
  $$
  and substituting $r = p + 1 - q$ yields $K - r(q - p) = q(2p - q) - (p + 1 - q)(q - p) = p(p + 1) - q = \rho\bigl(\rho + \frac{a}{2} - 2\bigr) > 0$, while $K + r(q - p) \ge K > 0$.
  Take $\gamma A = c_A J$ with $c_A := \frac{\sqrt{1 - (\delta^*)^2}}{\delta^*} > 0$, so $w := \frac{1}{1 + i c_A} = \delta^*(\delta^* - i\sqrt{1 - (\delta^*)^2})$ has $|w| = \delta^*$. Choose $\gamma C = \frac{a}{2}(1 - u) \in \mathcal{C}_{1/L_C}$ with $|u| = 1$ (on the exact cocoercivity boundary circle $|(1 - \gamma C) - (1 - a/2)| = a/2$, i.e. $a \operatorname{Re}(\gamma C) = |\gamma C|^2$) so that the two complex terms in
  $$
  M_\rho = 1 - \rho + \rho(1 - \gamma C) w = \bigl(1 - \rho + \rho(1 - a/2) w\bigr) + \frac{\rho a}{2} u w
  $$
  are positively collinear. Since $\bigl|1 - \rho + \rho(1 - a/2) w\bigr|^2 = p^2 - K(\delta^*)^2 = \frac{p^2 K}{K + r^2}$, we obtain
  $$
  |M_\rho| = \sqrt{p^2 - K(\delta^*)^2} + r \delta^* = p\sqrt{1 + \frac{r^2}{K}}, \qquad |M_\rho|^2 - 1 = \frac{(p^2 - 1) K + p^2 r^2}{K}.
  $$
  Using $r = p + 1 - q$, the numerator factors as an exact perfect square:
  $$
  (p^2 - 1) q(2p - q) + p^2(p + 1 - q)^2 \;\equiv\; \bigl(q - p(p + 1)\bigr)^2 = \rho^2\left(\frac{a}{2} + \rho - 2\right)^2.
  \tag{10}
  $$
  Therefore
  $$
  |M_\rho|^2 - 1 = \frac{\rho^2\left(\frac{a}{2} + \rho - 2\right)^2}{q(2p - q)} > 0,
  \tag{11}
  $$
  yielding exponential divergence for every $a \in (0, 2)$ and $\rho \in \bigl(2 - \frac{a}{2},\, \frac{2}{a}\bigr] \cap [1, 2)$. (On the exact boundary $\rho = 2 - \frac{a}{2}$ with $0 < a < 2$ and $b = 0$, note $\delta^* \to 1, c_A \to 0^+$ gives $M_\rho \to 1$, matching our exact boundary weak-convergence theorem in Section 3.1 above; meanwhile, at $b = 0, a = 2, \rho = 1$ we have the period-2 orbit $M_1 = -1$, and for every $b > 0$ on $\frac{a}{2} + \rho(1 + b^2) = 2$, Case A gives an explicit finite $c_A = b$ with non-convergent unit-circle rotation.)

### 3.3. Proof of Theorem 1(b) (Convex Composite Saddle-Point Sharpness of $\gamma < \chi$ at $\rho = 1$)

Let $a = \gamma L_C > 0$, $b = \gamma L \ge 0$, and $\rho = 1$. On $\mathcal{H} = \mathbb{R}^2$, define:
- $g(x_1, x_2) := \iota_{\mathbb{R} e_1}(x_1, x_2)$ (indicator of the $x_1$-axis), so $A = \partial g = N_{\mathbb{R} e_1} \in \partial \mathcal{F}_{0, \infty}(\mathbb{R}^2)$ and $J_{\gamma A} = P_{\mathbb{R} e_1} = \begin{pmatrix}1 & 0 \\ 0 & 0\end{pmatrix}$;
- $f(x) := \frac{L_C}{2}\langle e, x \rangle^2$ where $e := \frac{1}{\sqrt{1 + b^2}}\begin{pmatrix}1 \\ -b\end{pmatrix}$ is a unit vector, so $C = \nabla f = L_C e e^\top \in \nabla \mathcal{F}_{0, L_C}(\mathbb{R}^2) \subset \mathcal{C}_{1/L_C}(\mathbb{R}^2)$;
- $B := L J = L\begin{pmatrix}0 & -1 \\ 1 & 0\end{pmatrix} \in \mathcal{M}_0(\mathbb{R}^2) \cap \mathcal{L}_L(\mathbb{R}^2)$.

**Unique zero:** $(0, 0) \in A(x) + B(x) + C(x)$ requires $x \in \mathbb{R} e_1$ (so $x_2 = 0$) and $(B x + C x)_1 = 0$. Since $(B x)_1 = -L x_2 = 0$ and $(C x)_1 = \frac{L_C}{1 + b^2} x_1$, we obtain $x_1 = 0$. Hence $\operatorname{zer}(A + B + C) = \{0\}$.

**Exact operator matrix:** Writing $c := \frac{1}{\sqrt{1 + b^2}}$ and $s := \frac{-b}{\sqrt{1 + b^2}}$ (so $c^2 = \frac{1}{1+b^2}$ and $c s = \frac{-b}{1+b^2}$),
$$
I - \gamma B - \gamma C = \begin{pmatrix} 1 - a c^2 & b - a c s \\ -b - a c s & 1 - a s^2 \end{pmatrix}, \qquad
Y = P_{\mathbb{R} e_1}(I - \gamma B - \gamma C) = \begin{pmatrix} 1 - a c^2 & b - a c s \\ 0 & 0 \end{pmatrix}.
$$
Hence $I - Y = \begin{pmatrix} a c^2 & a c s - b \\ 0 & 1 \end{pmatrix}$, and
$$
\gamma B (I - Y) = b \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} a c^2 & a c s - b \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} 0 & -b \\ a b c^2 & a b c s - b^2 \end{pmatrix}.
$$
Adding $Y + \gamma B(I - Y)$ cancels the $+b$ and $-b$ entries in the $(1, 2)$ slot and yields the **real symmetric** $2 \times 2$ matrix
$$
T_{\mathrm{FBHF}} = \begin{pmatrix} 1 - a c^2 & -a c s \\ a b c^2 & a b c s - b^2 \end{pmatrix}
= \begin{pmatrix} 1 - \dfrac{a}{1 + b^2} & \dfrac{a b}{1 + b^2} \\[8pt] \dfrac{a b}{1 + b^2} & -b^2 - \dfrac{a b^2}{1 + b^2} \end{pmatrix}.
\tag{13}
$$
Its trace and determinant are exact rational polynomials:
$$
\operatorname{tr}(T_{\mathrm{FBHF}}) = 1 - b^2 - \frac{a(1 + b^2)}{1 + b^2} = 1 - b^2 - a,
$$
$$
\det(T_{\mathrm{FBHF}}) = \left(1 - \frac{a}{1 + b^2}\right)\left(-b^2 - \frac{a b^2}{1 + b^2}\right) - \frac{a^2 b^2}{(1 + b^2)^2}
= -b^2 + \frac{a b^2 - a b^2}{1 + b^2} + \frac{a^2 b^2 - a^2 b^2}{(1 + b^2)^2} = -b^2.
$$
Thus the characteristic polynomial of $T_{\mathrm{FBHF}}$ is
$$
p(\lambda) = \lambda^2 - (1 - b^2 - a)\lambda - b^2, \qquad p(-1) = 1 + (1 - b^2 - a) - b^2 = 2\left(1 - \frac{a}{2} - b^2\right).
\tag{14}
$$
Since $T_{\mathrm{FBHF}}$ is real symmetric, its eigenvalues are real:
- **Divergence ($\frac{a}{2} + b^2 > 1$):** $p(-1) < 0$ and $\lim_{\lambda \to -\infty} p(\lambda) = +\infty$, so $T_{\mathrm{FBHF}}$ has a real eigenvalue
  $$
  \lambda_- = \frac{1 - b^2 - a - \sqrt{(1 - b^2 - a)^2 + 4 b^2}}{2} < -1.
  $$
  Choosing $x_0 = v_- \neq 0$ (an eigenvector for $\lambda_-$) gives $x_k = \lambda_-^k v_-$, so $\|x_k\| = |\lambda_-|^k \|v_-\| \to \infty$ exponentially.
- **Exact period-2 boundary cycle ($\frac{a}{2} + b^2 = 1$, i.e. $a = 2(1 - b^2)$):** Here $p(-1) = 0$ and
  $$
  T_{\mathrm{FBHF}} + I = \frac{1}{1 + b^2}\begin{pmatrix} 4 b^2 & 2 b(1 - b^2) \\ 2 b(1 - b^2) & (1 - b^2)^2 \end{pmatrix} = \frac{1}{1 + b^2}\begin{pmatrix} 2 b \\ 1 - b^2 \end{pmatrix}\begin{pmatrix} 2 b & 1 - b^2 \end{pmatrix}.
  $$
  Therefore the exact rational nonzero vector $v_- := \begin{pmatrix} 1 - b^2 \\ -2 b \end{pmatrix}$ satisfies $T_{\mathrm{FBHF}} v_- = -v_-$, generating the non-convergent period-2 orbit $x_k = (-1)^k v_-$ despite $\|T_{\mathrm{FBHF}}(x)\| \le \|x\|$ for all $x$.
- *(Note on $a = 0, b \ge 1$):* When $a = 0$, $C = 0$, $A = 0$, $B = L J$, $T_{\mathrm{FBHF}} = (1 - b^2) I - b J$ has $|T_{\mathrm{FBHF}}|^2 = 1 - b^2 + b^4$, which is $> 1$ for all $b > 1$ (exponential divergence) and equals $1$ at $b = 1$ with $T_{\mathrm{FBHF}} = -J$ (period-4 orbit). $\square$

### 3.4. Pairwise-PEP Sharpness Outside (2) & Universal Global Ceilings for Under-Relaxation (Part (c))

Outside the 3-square SOS region (2) with $0 \le b < 1$ and $\rho \in (0, 1)$, 1-step nonexpansiveness fails strictly in the pairwise-constrained PEP at **every** point satisfying $\rho(1 - b)^2 + \frac{a}{2} > 2(1 - b)$: set $D := 1 - b \in (0, 1]$, pick an effective $a' \in (0, a]$ with $4 D - 2\rho D^2 < a' < 4 D$, and pick $t \in \bigl(1 - \frac{a'}{4 D},\, \frac{\rho D}{2}\bigr)$ (non-empty because $\frac{\rho D}{2} - (1 - \frac{a'}{4 D}) = \frac{a' - (4 D - 2\rho D^2)}{4 D} > 0$). In $\mathbb{R}^2$, take $\|x\| = 1$, choose a small nonzero vector $d$ with $\langle x, d \rangle = t\|d\|^2$, and set $y := x - d$, $u_B := b d$, $v_B := 0$, $u_C := \frac{a'}{2} d + k\|d\|^2 x$ with $k$ in the non-empty open interval
$$
\frac{a'}{4} - \frac{a' t}{2} \;<\; k \;<\; \left(D - \frac{a'}{2}\right)(t - 1)
$$
(non-empty since $(D - \frac{a'}{2})(t - 1) - (\frac{a'}{4} - \frac{a' t}{2}) = D(t - (1 - \frac{a'}{4 D})) > 0$). Direct expansion shows $Q_{B,x0}^{\mathrm{mon}}, Q_{B,y0}^{\mathrm{mon}}, Q_{B,xy}^{\mathrm{mon}}, Q_{B,x0}^{\mathrm{lip}}, Q_{B,y0}^{\mathrm{lip}}, Q_{B,xy}^{\mathrm{lip}} \ge 0$ for all small $\|d\| > 0$, while the leading $O(\|d\|^2)$ coefficients of $Q_C / a = \langle u_C, x \rangle - \frac{1}{a}\|u_C\|^2 \ge \langle u_C, x \rangle - \frac{1}{a'}\|u_C\|^2$ and $Q_A = \langle d - u_B - u_C, x - d \rangle$ are respectively $k - (\frac{a'}{4} - \frac{a' t}{2}) > 0$ and $(D - \frac{a'}{2})(t - 1) - k > 0$. Thus all 8 pairwise inequalities hold for all sufficiently small $\|d\| > 0$, yet $x_\rho^+ = x - \rho D d$ expands strictly: $\|x_\rho^+\|^2 - \|x\|^2 = \rho D(\rho D - 2 t)\|d\|^2 > 0$. Concretely, at $(a, b, \rho) = (2, \frac{1}{2}, \frac{1}{2})$ (where $2(1 - b) - \rho(1 - b)^2 - \frac{a}{2} = -\frac{1}{8} < 0$), the explicit rational 2D configuration
$$
x = (1, 0), \qquad y = \left(\frac{5}{12}, -\frac{11}{10}\right), \qquad u_C = \left(\frac{18}{25}, \frac{24}{25}\right), \qquad u_B = \left(\frac{17}{100}, \frac{7}{25}\right), \qquad v_B = \left(-\frac{33}{115}, -\frac{5}{46}\right)
$$
satisfies all 8 pairwise operator inequalities in (Q) ($Q_A = \frac{59}{2250} > 0$, $Q_{B,x0}^{\mathrm{mon}} = \frac{17}{100} > 0$, $Q_{B,y0}^{\mathrm{mon}} = 0$, $Q_{B,xy}^{\mathrm{mon}} = \frac{95789}{138000} > 0$, $Q_{B,x0}^{\mathrm{lip}} = \frac{1427}{10000} > 0$, $Q_{B,y0}^{\mathrm{lip}} = \frac{383537}{1523520} > 0$, $Q_{B,xy}^{\mathrm{lip}} = \frac{5270593}{190440000} > 0$, $Q_C = 0$) yet expands strictly: $\|x_\rho^+\|^2 = \frac{11951353}{11902500} > 1 = \|x\|^2$. Furthermore, every global-operator stability region for $\rho \in (0, 1)$ obeys the universal ceiling $b \le 1$ (since at $a = 0$, $A = N_{\{0\}}$, $B = L I$, $C = 0$ gives $y = 0$, $x^+ = b x$, and $x_\rho^+ = (1 - \rho + \rho b) x$, which stalls at a non-solution for $b = 1$ and diverges exponentially for every $b > 1$ and every $\rho > 0$) and $\rho a \le 2$ (from $A = 0, B = 0, C = L_C I$, giving a period-2 cycle at $\rho a = 2$ and exponential divergence for $\rho a > 2$).

---

## 4. Proof of Theorem 2 (Exact Algebraic Uniqueness of $\theta = 1$ Under Arbitrary Relaxation $\rho \in (0, 2)$)

Fix any $\theta \in \mathbb{R} \setminus \{1\}$, any $\rho \in (0, 2)$, any $L > 0$, and any step size $\gamma > 0$ (so $b := \gamma L > 0$). Consider the 2D linear inclusion on $\mathbb{R}^2 \cong \mathbb{C}$ with
$$
\gamma A = c_A J \;\; (c_A \in \mathbb{R}) \quad \text{or} \quad A = N_{\{0\}}, \qquad \gamma B = b J, \qquad C \equiv 0.
$$
For every $c_A \neq -b$ (and also for $A = N_{\{0\}}$), $\operatorname{zer}(A + B + C) = \{0\}$ uniquely, $A \in \mathcal{M}_0(\mathbb{R}^2)$, $B \in \mathcal{M}_0(\mathbb{R}^2) \cap \mathcal{L}_L(\mathbb{R}^2)$, and $C \in \mathcal{C}_{1/L_C}(\mathbb{R}^2)$ for all $L_C \ge 0$.

In $\mathbb{C}$, setting $w := \frac{1}{1 + i c_A}$ (with $w = 0$ corresponding to $A = N_{\{0\}}$), the generalized relaxed FBHF iteration operator is
$$
Y = w(1 - i b), \qquad T_{\mathrm{FBHF},\theta} = i\theta b + (1 - i\theta b)(1 - i b) w, \qquad M_{\rho,\theta}(w) = (1 - \rho) + i\rho\theta b + \rho(1 - i\theta b)(1 - i b) w.
$$
As $c_A$ ranges over $\mathbb{R} \cup \{\infty\}$, $w = \frac{1}{2} + \frac{1}{2} e^{i\phi}$ sweeps the entire circle $\bigl|w - \frac{1}{2}\bigr| = \frac{1}{2}$. Hence $M_{\rho,\theta}(w)$ sweeps a circle of center $C_\rho$ and radius $R_\rho$:
$$
C_\rho := (1 - \rho) + i\rho\theta b + \frac{\rho}{2}(1 - i\theta b)(1 - i b) = \left(1 - \frac{\rho}{2} - \frac{\rho\theta b^2}{2}\right) + i\frac{\rho(\theta - 1) b}{2},
$$
$$
R_\rho := \frac{\rho}{2}|1 - i\theta b|\cdot|1 - i b| = \frac{\rho}{2}\sqrt{(1 + \theta^2 b^2)(1 + b^2)},
$$
and its maximum modulus over $c_A \in \mathbb{R} \cup \{\infty\}$ is $|C_\rho| + R_\rho$. Set $u := 2 - \rho > 0$ (so $u + \rho = 2$), and define the exact rational quantities
$$
\widetilde{C}_\rho^2 := 4|C_\rho|^2 = (u - \rho\theta b^2)^2 + \rho^2(\theta - 1)^2 b^2, \qquad \widetilde{R}_\rho^2 := 4 R_\rho^2 = \rho^2(1 + \theta^2 b^2)(1 + b^2).
$$
Notice the exact cancellation of the $\rho^2 \theta^2 b^4$ term in $\widetilde{R}_\rho^2 - \widetilde{C}_\rho^2$:
$$
\begin{aligned}
\widetilde{R}_\rho^2 - \widetilde{C}_\rho^2
&= (\rho^2 - u^2) + b^2\Bigl[\rho^2(\theta^2 + 1) - \rho^2(\theta - 1)^2 + 2 u \rho \theta\Bigr] \\
&= (\rho - u)(\rho + u) + 2\rho(\rho + u)\theta b^2 = 4(\rho - 1) + 4\rho\theta b^2,
\end{aligned}
$$
so that $4 + \widetilde{R}_\rho^2 - \widetilde{C}_\rho^2 = 4\rho(1 + \theta b^2)$. Therefore:
$$
16 \widetilde{R}_\rho^2 - \bigl(4 + \widetilde{R}_\rho^2 - \widetilde{C}_\rho^2\bigr)^2
= 16\rho^2\Bigl[(1 + \theta^2 b^2)(1 + b^2) - (1 + \theta b^2)^2\Bigr]
= 16\,\rho^2\,(\theta - 1)^2\,b^2 > 0.
\tag{15}
$$
We now deduce $|C_\rho| + R_\rho > 1$ (equivalently $2|C_\rho| + 2 R_\rho > 2$, i.e., $\sqrt{\widetilde{C}_\rho^2} + \sqrt{\widetilde{R}_\rho^2} > 2$) in three exhaustive cases:
1. If $\widetilde{R}_\rho^2 \ge 4$, then $\sqrt{\widetilde{R}_\rho^2} \ge 2$ and $\sqrt{\widetilde{C}_\rho^2} > 0$ (as $\operatorname{Im}(2 C_\rho) = \rho(\theta - 1) b \neq 0$), so $\sqrt{\widetilde{C}_\rho^2} + \sqrt{\widetilde{R}_\rho^2} > 2$.
2. If $\widetilde{R}_\rho^2 < 4$ and $4 + \widetilde{R}_\rho^2 - \widetilde{C}_\rho^2 \le 0$, then $\widetilde{C}_\rho^2 \ge 4 + \widetilde{R}_\rho^2 > (2 - \sqrt{\widetilde{R}_\rho^2})^2$, so $\sqrt{\widetilde{C}_\rho^2} > 2 - \sqrt{\widetilde{R}_\rho^2}$.
3. If $\widetilde{R}_\rho^2 < 4$ and $4 + \widetilde{R}_\rho^2 - \widetilde{C}_\rho^2 > 0$, then (15) implies $4\sqrt{\widetilde{R}_\rho^2} > 4 + \widetilde{R}_\rho^2 - \widetilde{C}_\rho^2$, which rearranges identically to $\widetilde{C}_\rho^2 > 4 - 4\sqrt{\widetilde{R}_\rho^2} + \widetilde{R}_\rho^2 = (2 - \sqrt{\widetilde{R}_\rho^2})^2$, so again $\sqrt{\widetilde{C}_\rho^2} > 2 - \sqrt{\widetilde{R}_\rho^2}$.

Moreover, letting $z_0 := (1 - i\theta b)(1 - i b) \neq 0$ and $q := C_\rho / z_0 = q_r + i q_i \neq 0$, the exact maximizer $w^* = \frac{1}{2}(1 + \frac{q}{|q|})$ is achieved by:
- $c_A^* = \frac{-q_i}{q_r + |q|} \in \mathbb{R}$ when $q_r + |q| > 0$ (check: $\frac{1 - i c_A^*}{1 + i c_A^*} = \frac{(1 - (c_A^*)^2) - 2 i c_A^*}{1 + (c_A^*)^2} = \frac{q_r + i q_i}{|q|} = \frac{q}{|q|}$), or
- $A = N_{\{0\}}$ ($w^* = 0$) when $q_i = 0$ and $q_r < 0$.
(If $c_A^* = -b$, by continuity of $c_A \mapsto |M_{\rho,\theta}(\frac{1}{1+ic_A})|$ any nearby rational $c_A \in \mathbb{Q} \setminus \{-b\}$ still satisfies $|M_{\rho,\theta}| > 1$ and $\operatorname{zer}(A + B + C) = \{0\}$.) In all cases, $|M_{\rho,\theta}| > 1$, so $\|x_k\| = |M_{\rho,\theta}|^k \|x_0\| \to \infty$ exponentially for every $x_0 \neq 0$. $\square$

---

## 5. Proof of Theorem 3 (Exact Tight Contraction Factors & Phase Transitions of Strongly Monotone FBHF)

We now set $\rho = 1, \theta = 1$ (unrelaxed FBHF) and allow arbitrary strong monotonicity $v_A, v_B, v_C \ge 0$ with $v := v_A + v_B$, $a := \gamma L_C \ge v_C$, $b := \gamma L \ge v_B$, and $b < 1$.

### 5.1. Master 4-Multiplier Algebraic Reduction

Consider any multipliers $\alpha > 0$, $\tau \ge 1$, and $c > 0$ (when $a > v_C$; when $a = v_C$, $u_C = v_C x$ identically and $Q_C$ reduces to the equality $u_C = v_C x$). Form the nonnegative combination
$$
\mathcal{Q}_{\alpha, \tau, c}(V) := \alpha\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) + \tau Q_{B,xy}^{\mathrm{lip}}(V) + c Q_C(V) \ge 0.
$$
Define the target slack quadratic form
$$
\mathcal{S}(r; V) := r \|x\|^2 - \|y + d_B\|^2 - \mathcal{Q}_{\alpha, \tau, c}(V).
$$
Expanding $\mathcal{S}(r; V)$ using (3) and completing the squares in $d_B$ and $u_C$ sequentially gives:

1. **Elimination of $d_B$:** The terms containing $d_B$ are
   $$
   (\tau - 1)\|d_B\|^2 + (\alpha - 2)\langle d_B, y \rangle =
   \begin{cases}
   (\tau - 1)\left\|d_B + \dfrac{\alpha - 2}{2(\tau - 1)} y\right\|^2 - \dfrac{(\alpha - 2)^2}{4(\tau - 1)}\|y\|^2, & \tau > 1, \\[8pt]
   0, & \tau = 1 \text{ and } \alpha = 2.
   \end{cases}
   \tag{16}
   $$
2. **Elimination of $u_C$ (for $a > v_C$):** The terms containing $u_C$ are $c\|u_C\|^2 + \alpha\langle u_C, y \rangle - c(a + v_C)\langle u_C, x \rangle$:
   $$
   c\|u_C\|^2 + \alpha\langle u_C, y \rangle - c(a + v_C)\langle u_C, x \rangle
   = c\left\|u_C + \frac{\alpha}{2 c} y - \frac{a + v_C}{2} x\right\|^2 - \frac{\alpha^2}{4 c}\|y\|^2 - \frac{c(a + v_C)^2}{4}\|x\|^2 + \frac{\alpha(a + v_C)}{2}\langle x, y \rangle.
   \tag{17}
   $$
3. **Reduced $2 \times 2$ quadratic form in $(x, y)$:** Collecting the remaining coefficients of $\|x\|^2$, $2\langle x, y \rangle$, and $\|y\|^2$ (using $c a v_C - \frac{c(a + v_C)^2}{4} = -\frac{c(a - v_C)^2}{4}$) yields the **exact Master Reduction**:
   $$
   \mathcal{S}(r; V) = (\tau - 1)\left\|d_B + \frac{\alpha - 2}{2(\tau - 1)} y\right\|^2 + c\left\|u_C + \frac{\alpha}{2 c} y - \frac{a + v_C}{2} x\right\|^2 + A_{xx}\|x\|^2 + 2 A_{xy}\langle x, y \rangle + A_{yy}\|y\|^2,
   \tag{18}
   $$
   where
   $$
   \begin{aligned}
   A_{xx} &:= r - \tau b^2 - \frac{c(a - v_C)^2}{4}, \\
   A_{xy} &:= \tau b^2 - \frac{\alpha(2 - a - v_C)}{4}, \\
   A_{yy} &:= \alpha(1 + v) - 1 - \tau b^2 - \frac{(\alpha - 2)^2}{4(\tau - 1)} - \frac{\alpha^2}{4 c},
   \end{aligned}
   \tag{19}
   $$
   (with $\frac{(\alpha - 2)^2}{4(\tau - 1)} := 0$ when $\tau = 1, \alpha = 2$; and when $a = v_C$, setting $u_C = v_C x$ directly gives $A_{xx} = r - \tau b^2$, $A_{xy} = \tau b^2 - \frac{\alpha(1 - v_C)}{2}$, $A_{yy} = \alpha(1 + v) - 1 - \tau b^2 - \frac{(\alpha - 2)^2}{4(\tau - 1)}$).

### 5.2. Proof of Theorem 3(a) (Phase I: Joint Strong Monotonicity & Global 1D Convex Witness)

Assume $v = v_A + v_B \ge 0$, $v_C \ge 0$ with $v + v_C > 0$, $1 - b - v_C > 0$,
$$
v\bigl((1 - b)^2 - v_C\bigr) \ge v_C b(1 - b),
\tag{20}
$$
and
$$
a \le a_{\mathrm{crit}}(b, v, v_C) := 2(1 - b) - v_C + \frac{2 b v_C (1 - b + v)}{(1 - b)(v + v_C)}.
\tag{21}
$$
*(Check: when $v_C = 0$, (20) reduces to $v(1 - b)^2 \ge 0$, which holds for all $v > 0$, and (21) reduces identically to $a \le 2(1 - b)$, i.e. $\frac{a}{2} + b \le 1$.)*

Define the target contraction factor and 1D primal ratio:
$$
\rho_{\mathrm{I}} := \frac{(1 - v_C)(1 - b) + v b}{1 - b + v} \in (0, 1), \qquad k := \frac{1 - b - v_C}{1 - b + v} \in (0, 1).
$$
Notice the algebraic identities $\rho_{\mathrm{I}} = b + (1 - b) k$ and $1 - \rho_{\mathrm{I}} = (1 - b)(1 - k) = \frac{(1 - b)(v + v_C)}{1 - b + v}$.

**Upper Bound (Exact 3-Square Rational SOS Identity).**
Choose the exact rational multipliers
$$
\alpha := \frac{2 \rho_{\mathrm{I}} (1 - b)}{1 - b - v_C} = \frac{2 \rho_{\mathrm{I}}(1 - b)}{(1 - b + v) k} > 0, \qquad
\tau := 1 + \frac{(2 - \alpha) k}{2 b (1 - k)} = 1 + \frac{v(1 - b)^2 - v_C\bigl(b(1 - b) + v\bigr)}{b(v + v_C)(1 - b + v)},
$$
and (for $a > v_C$) $c := \frac{\alpha k}{a - v_C} > 0$.
First check nonnegativity of $\tau - 1$:
$$
2 - \alpha = \frac{2\bigl((1 - b)(1 - \rho_{\mathrm{I}}) - v_C\bigr)}{1 - b - v_C}
= \frac{2\bigl(v(1 - b)^2 - v_C(b(1 - b) + v)\bigr)}{(1 - b + v)(1 - b - v_C)} \ge 0
$$
by (20)! Hence $\tau \ge 1$ (with equality $\tau = 1, \alpha = 2$ precisely on the boundary of (20), where the $(\tau - 1)$ square vanishes).

Now evaluate $A_{xx}, A_{xy}, A_{yy}$ in (19) at $r = \rho_{\mathrm{I}}^2$:
- First, notice that $c\frac{(a - v_C)^2}{4} = \frac{\alpha k (a - v_C)}{4}$ and $\frac{\alpha^2}{4 c} = \frac{\alpha(a - v_C)}{4 k}$.
- We claim the exact rank-1 proportionality:
  $$
  A_{xx} = k^2 A_{yy}, \qquad A_{xy} = -k A_{yy}.
  \tag{22}
  $$
  *Verification of (22):*
  Compute $A_{xx} + k A_{xy}$:
  $$
  A_{xx} + k A_{xy} = \rho_{\mathrm{I}}^2 - \tau b^2(1 - k) - \frac{\alpha k(a - v_C)}{4} - \frac{\alpha k(2 - a - v_C)}{4} = \rho_{\mathrm{I}}^2 - \tau b^2(1 - k) - \frac{\alpha k(1 - v_C)}{2}.
  $$
  Substitute $\tau b^2(1 - k) = b^2(1 - k) + \frac{b(2 - \alpha) k}{2}$ and $\frac{\alpha k}{2} = \frac{\rho_{\mathrm{I}}(1 - b)}{1 - b + v}$:
  $$
  \begin{aligned}
  A_{xx} + k A_{xy}
  &= \rho_{\mathrm{I}}^2 - b^2(1 - k) - b k + \frac{\alpha k}{2}(b - 1 + v_C) \\
  &= \rho_{\mathrm{I}}^2 - b\bigl(b + (1 - b) k\bigr) - \frac{\rho_{\mathrm{I}}(1 - b)}{1 - b + v}(1 - b - v_C) \\
  &= \rho_{\mathrm{I}}^2 - b \rho_{\mathrm{I}} - \rho_{\mathrm{I}}(1 - b) k = \rho_{\mathrm{I}}\bigl(\rho_{\mathrm{I}} - b - (1 - b) k\bigr) = 0!!
  \end{aligned}
  $$
  Next compute $k A_{yy} + A_{xy}$: when $\tau > 1$, since $\frac{2 - \alpha}{2(\tau - 1)} = \frac{b(1 - k)}{k}$, we have $\frac{(\alpha - 2)^2}{4(\tau - 1)} = \frac{(2 - \alpha) b (1 - k)}{2 k}$. Grouping terms in $\alpha$ and $\alpha$-free terms gives
  $$
  \begin{aligned}
  k A_{yy} + A_{xy}
  &= k\alpha(1 + v) - k + b^2(1 - k) + \frac{b(2 - \alpha)(2k - 1)}{2} - \frac{\alpha(1 - v_C)}{2} \\
  &= \alpha\left(k(1 - b + v) - \frac{1 - v_C - b}{2}\right) - k(1 - 2b + b^2) - b(1 - b).
  \end{aligned}
  $$
  Using $k(1 - b + v) = 1 - b - v_C$, the coefficient of $\alpha$ equals $\frac{1 - b - v_C}{2}$, while the $\alpha$-free part equals $-(1 - b)\bigl(b + (1 - b) k\bigr) = -(1 - b)\rho_{\mathrm{I}}$. Since $\alpha \cdot \frac{1 - b - v_C}{2} = (1 - b)\rho_{\mathrm{I}}$, the sum cancels identically: $k A_{yy} + A_{xy} = 0$. (The same identity holds verbatim at $\tau = 1, \alpha = 2$ and at $a = v_C$.)

Finally, check the sign $A_{xx} \ge 0$! Since $A_{xx} = \rho_{\mathrm{I}}^2 - \tau b^2 - \frac{\alpha k (a - v_C)}{4}$, we have $A_{xx} \ge 0 \iff a \le v_C + \frac{4(\rho_{\mathrm{I}}^2 - \tau b^2)}{\alpha k}$. Substituting $\rho_{\mathrm{I}}^2 - b^2 = (1 - b) k (\rho_{\mathrm{I}} + b)$ and $\tau - 1 = \frac{(1 - b)^2(1 - k) - v_C}{b(1 - k)(1 - b + v)}$ gives:
$$
\begin{aligned}
v_C + \frac{4(\rho_{\mathrm{I}}^2 - \tau b^2)}{\alpha k}
&= v_C + \frac{2(1 - b + v)}{\rho_{\mathrm{I}}(1 - b)}\left[(1 - b) k(\rho_{\mathrm{I}} + b) - b\frac{(1 - b)^2(1 - k) - v_C}{(1 - k)(1 - b + v)}\right] \\
&= v_C + 2(1 - b - v_C)\left(1 + \frac{b}{\rho_{\mathrm{I}}}\right) - \frac{2 b(1 - b)}{\rho_{\mathrm{I}}} + \frac{2 b v_C}{\rho_{\mathrm{I}}(1 - b)(1 - k)} \\
&= 2(1 - b) - v_C + \frac{2 b v_C}{\rho_{\mathrm{I}}}\left(\frac{1 - b + v}{(1 - b)(v + v_C)} - 1\right) \\
&= 2(1 - b) - v_C + \frac{2 b v_C \bigl((1 - b)(1 - v_C) + b v\bigr)}{\rho_{\mathrm{I}}(1 - b)(v + v_C)}
= 2(1 - b) - v_C + \frac{2 b v_C(1 - b + v)}{(1 - b)(v + v_C)} = a_{\mathrm{crit}}(b, v, v_C).
\end{aligned}
$$
Hence (21) is **equivalent** to $A_{xx} \ge 0$ (and $A_{yy} = A_{xx}/k^2 \ge 0$), and (18) becomes the exact 3-square rational SOS identity:
$$
\rho_{\mathrm{I}}^2 \|x\|^2 - \|x^+\|^2 = \mathcal{Q}_{\alpha,\tau,c}(V) + (\tau - 1)\left\|d_B + \frac{\alpha - 2}{2(\tau - 1)} y\right\|^2 + c\left\|u_C + \frac{\alpha}{2 c} y - \frac{a + v_C}{2} x\right\|^2 + \frac{A_{xx}}{k^2}\|y - k x\|^2 \ge 0.
\tag{SOS-3a}
$$
(For $b = 0$: $B \equiv 0$, $x^+ = y$, and the identity simplifies directly to $\frac{(1 - v_C)^2}{(1 + v)^2}\|x\|^2 - \|y\|^2 \ge 0$ for all $a \le 2 - v_C$!)

**Matching Global 1D Convex Witness.**
On $\mathcal{H} = \mathbb{R}$, set $x_0 = 1$, $y_0 := k = \frac{1 - b - v_C}{1 - b + v} \in (0, 1)$, and define
$$
A(z) := \mu_A z, \qquad C(z) := \mu_C z, \qquad B(z) := \mu_B z + (L - \mu_B)\max(0,\; z - y_0).
$$
Clearly $A \in \partial \mathcal{F}_{\mu_A, \infty}(\mathbb{R})$, $C \in \nabla \mathcal{F}_{\mu_C, L_C}(\mathbb{R})$ (since $\mu_C \le L_C$), and $B = \nabla\!\left(\frac{\mu_B}{2} z^2 + \frac{L - \mu_B}{2}\max(0, z - y_0)^2\right) \in \nabla \mathcal{F}_{\mu_B, L}(\mathbb{R}) \subset \mathcal{M}_{\mu_B}(\mathbb{R}) \cap \mathcal{L}_L(\mathbb{R})$, with unique zero $x_\star = 0$. From $x_0 = 1$:
- $\gamma B(1) = v_B + (b - v_B)(1 - y_0) = b - (b - v_B) y_0$, $\gamma C(1) = v_C$,
- $J_{\gamma A}(1 - \gamma B(1) - \gamma C(1)) = \frac{1 - b + (b - v_B) y_0 - v_C}{1 + v_A} = \frac{1 - b - v_C + (b - v_B) y_0}{1 + v_A}$. Check: $(1 + v_A) y_0 - (b - v_B) y_0 = (1 - b + v_A + v_B) y_0 = 1 - b - v_C$, so $y = y_0 = k$!
- $\gamma B(y_0) = v_B y_0$, hence $\gamma(B(1) - B(y_0)) = b(1 - y_0)$, and
  $$
  x^+ = y_0 + b(1 - y_0) = b + (1 - b)\frac{1 - b - v_C}{1 - b + v} = \frac{(1 - v_C)(1 - b) + v b}{1 - b + v} = \rho_{\mathrm{I}}.
  $$
Thus $\|x^+ - x_\star\| / \|x_0 - x_\star\| = \rho_{\mathrm{I}}$ is attained **globally** in 1D convex optimization! $\square$

### 5.3. Proof of Theorem 3(b) (Phase II: Exact 2-Square SOS Certificate & Boundary Global Attainment)

Now set $v_C = 0$, $v = v_A + v_B > 0$, and assume $\frac{a}{2} + b > 1$ and $\Delta := 1 - \frac{a}{2} - b^2 \ge 0$ (so $b \in (0, 1)$ and $2(1 - b) < a \le 2(1 - b^2) < 2$).

Define
$$
K_1 := (2 - a)(1 - b^2) + 4 v b^2 > 0, \qquad M := 1 - b^2 + (2 - a) v > 0, \qquad K_2 := 1 - \frac{a^2}{4} - b^2 + (2 - a) v > 0.
$$
Note the three exact algebraic identities:
$$
(2 - a) K_1 - 4 b^2 K_2 = \bigl(2 - a - 2 b^2\bigr)^2 = 4 \Delta^2, \qquad 4 K_2 + a^2 = 4 M.
\tag{23}
$$

**Case 1: Interior Phase II ($\Delta > 0$, i.e. $\frac{a}{2} + b^2 < 1$).**
In the Master Reduction (18)–(19) (with $v_C = 0$), enforce $A_{xy} = 0$ by setting
$$
\tau(\alpha) := \frac{\alpha(2 - a)}{4 b^2}.
$$
Setting $A_{yy} = 0$ yields $\frac{\alpha^2}{4 c(\alpha)} = D(\alpha)$, where
$$
D(\alpha) := \alpha\left(\frac{2 + a}{4} + v\right) - 1 - \frac{b^2(\alpha - 2)^2}{\alpha(2 - a) - 4 b^2} = \frac{P(\alpha)}{\alpha(2 - a) - 4 b^2}.
$$
Expanding the numerator $P(\alpha)$, the constant term cancels identically: $(-1)(-4 b^2) - 4 b^2 = 0$, leaving
$$
P(\alpha) = \alpha\bigl(K_2 \alpha - K_1\bigr)!!
\tag{24}
$$
Hence for every $\alpha > \frac{K_1}{K_2}$ (note that $\frac{K_1}{K_2}(2 - a) - 4 b^2 = \frac{4\Delta^2}{K_2} > 0$, so $\tau(\alpha) > 1$ and $D(\alpha) > 0$ automatically!), setting $c(\alpha) = \frac{\alpha^2}{4 D(\alpha)} = \frac{\alpha(\alpha(2 - a) - 4 b^2)}{4(K_2 \alpha - K_1)} > 0$ makes $A_{yy} = 0$ and $A_{xy} = 0$, so (18) certifies $\|x^+\|^2 \le r_{\mathrm{II}}(\alpha)\|x\|^2$ for
$$
r_{\mathrm{II}}(\alpha) := \tau(\alpha) b^2 + \frac{c(\alpha) a^2}{4} = \frac{\alpha(2 - a)}{4} + \frac{a^2}{16}\cdot\frac{\alpha\bigl(\alpha(2 - a) - 4 b^2\bigr)}{K_2 \alpha - K_1}.
$$
Substitute $u := K_2 \alpha - K_1 > 0$ (so $\alpha = \frac{u + K_1}{K_2}$). Using (23), $(2 - a)(u + K_1) - 4 b^2 K_2 = (2 - a) u + 4\Delta^2$, so
$$
r_{\mathrm{II}}\!\left(\frac{u + K_1}{K_2}\right) = \frac{(2 - a) M}{4 K_2^2} u + \frac{a^2 K_1 \Delta^2}{4 K_2^2} \cdot \frac{1}{u} + \frac{(2 - a) K_1 M + a^2 \Delta^2}{4 K_2^2}.
\tag{25}
$$
Choosing the exact AM-GM minimizer
$$
u^* := a \Delta \sqrt{\frac{K_1}{(2 - a) M}} > 0, \qquad \alpha^* := \frac{u^* + K_1}{K_2},
$$
gives the exact perfect square:
$$
r_{\mathrm{II}}(\alpha^*) = \frac{(2 - a) K_1 M + 2 a \Delta\sqrt{(2 - a) K_1 M} + a^2 \Delta^2}{4 K_2^2} = \left(\frac{\sqrt{(2 - a) K_1 M} + a \Delta}{2 K_2}\right)^2 = \rho_{\mathrm{II}}(a, b, v)^2.
\tag{26}
$$
Because $u^* > 0$, we automatically have $\alpha^* > K_1/K_2 > \frac{4 b^2}{2 - a}$, so $\tau^* := \tau(\alpha^*) > 1$ and $c^* := c(\alpha^*) > 0$ hold unconditionally throughout $a \in (0, 2), b \in (0, 1), v > 0, \Delta > 0$. Thus (18) yields the exact 2-square SOS certificate (in $\mathbb{Q}(\sqrt{(2 - a) K_1 M})$):
$$
\rho_{\mathrm{II}}(a, b, v)^2 \|x\|^2 - \|x^+\|^2 = \mathcal{Q}_{\alpha^*, \tau^*, c^*}(V) + (\tau^* - 1)\left\|d_B + \frac{\alpha^* - 2}{2(\tau^* - 1)} y\right\|^2 + c^*\left\|u_C + \frac{\alpha^*}{2 c^*} y - \frac{a}{2} x\right\|^2 \ge 0.
\tag{SOS-3b}
$$

**Case 2: Exact Monotone Boundary ($\Delta = 0$, i.e. $a = 2(1 - b^2)$).**
At $a = 2(1 - b^2)$, $2 - a = 2 b^2$, $K_1 = 2 b^2(1 - b^2 + 2v)$, $K_2 = b^2(1 - b^2 + 2v)$, and $M = 1 - b^2 + 2 b^2 v$. Choosing the **pure rational multipliers** $\alpha = 2$, $\tau = 1$, $c = \frac{1}{1 - b^2 + 2v} > 0$ gives $A_{xy} = b^2 - \frac{2(2 b^2)}{4} = 0$, $A_{yy} = 2(1 + v) - 1 - b^2 - (1 - b^2 + 2v) = 0$, and
$$
A_{xx} = r - b^2 - \frac{(1 - b^2)^2}{1 - b^2 + 2v} = 0 \quad \Longleftrightarrow \quad r = \frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v} = \rho_{\mathrm{II}}\bigl(2(1 - b^2), b, v\bigr)^2 < 1.
$$
Equation (18) collapses to a **single-square pure rational SOS identity**:
$$
\frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v}\|x\|^2 - \|x^+\|^2 = 2\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) + Q_{B,xy}^{\mathrm{lip}}(V) + \frac{1}{1 - b^2 + 2v} Q_C(V) + \frac{1}{1 - b^2 + 2v}\bigl\|u_C + (1 - b^2 + 2v) y - (1 - b^2) x\bigr\|^2 \ge 0.
\tag{SOS-3b-bdry}
$$

**Exact Global 2D Linear Witness at the Boundary $\Delta = 0$.**
Set $a = 2(1 - b^2)$, $v_A = v > 0$, $v_B = 0$, $v_C = 0$, and assume
$$
c_A^2 := b^2(1 + b^2)\left(\frac{1 - b^2 + 2v}{1 - b^2}\right)^2 - (b^2 - v)^2 \ge 0,
\tag{27}
$$
which holds **for all $v > 0$** whenever $3 b^4 + 6 b^2 - 1 \ge 0$ (i.e. $b \ge \sqrt{\frac{2}{\sqrt{3}} - 1} \approx 0.3933$), and for $0 < b < \sqrt{\frac{2}{\sqrt{3}} - 1}$ whenever $v \le \frac{(1 - b^2)(b^2 + b\sqrt{1+b^2})}{1 - b^2 - 2 b\sqrt{1+b^2}}$. On $\mathbb{R}^2 \cong \mathbb{C}$, define the global linear operators
$$
\gamma A := v I + c_A J, \qquad \gamma B := b J, \qquad \gamma C := (1 - b^2) I - (1 - b^2 + 2v) Y_0,
\quad \text{where } Y_0 := \frac{b^2 - i b}{(b^2 - v) + i c_A} \in \mathbb{C}.
\tag{W-3b}
$$
Check every condition in 3 lines:
1. $A \in \mathcal{M}_{\mu_A}(\mathbb{R}^2)$ and $B \in \mathcal{M}_0(\mathbb{R}^2) \cap \mathcal{L}_L(\mathbb{R}^2)$ immediately.
2. By (27), $|Y_0|^2 = \frac{b^2(1 + b^2)}{(b^2 - v)^2 + c_A^2} = \left(\frac{1 - b^2}{1 - b^2 + 2v}\right)^2$, so $\bigl|\gamma C - (1 - b^2)\bigr| = (1 - b^2 + 2v)|Y_0| = 1 - b^2 = \frac{a}{2}$, which means $C \in \mathcal{C}_{1/L_C}(\mathbb{R}^2)$ with exact cocoercivity equality!
3. Check the resolvent equation: $(1 + v + i c_A) Y_0 + \gamma C = (1 + v + i c_A - 1 + b^2 - 2v) Y_0 + (1 - b^2) = (b^2 - v + i c_A) Y_0 + (1 - b^2) = (b^2 - i b) + (1 - b^2) = 1 - i b = 1 - \gamma B$. Hence $Y = Y_0$, and the single SOS square in (SOS-3b-bdry) plus all four $Q$-terms vanish **identically**! Therefore $|T_{\mathrm{FBHF}}|^2 = \frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v} = \rho_{\mathrm{II}}(2(1-b^2), b, v)^2$ identically!

*(For the Phase II interior $\Delta > 0$, setting $s = \frac{a c^*}{\alpha^*}$, $\lambda_d = \frac{2 - \alpha^*}{2(\tau^* - 1)}$, $\cos\phi = \frac{1 + s^2 - (\lambda_d s/b)^2}{2 s}$, $x = (1, 0)$, $y = s(\cos\phi, \sin\phi)$, $v_B = 0$, $u_B = \lambda_d y$, $u_C = \frac{a}{2} x - \frac{\alpha^*}{2 c^*} y$ yields an explicit rank-2 Gram matrix in $\mathbb{R}^2$ attaining $\|x^+\|/\|x\| = \rho_{\mathrm{II}}(a, b, v)$ whenever the triangle inequality $|1 - s| \le \frac{\lambda_d s}{b} \le 1 + s$ (equivalently $|\cos\phi| \le 1$) and the remaining pairwise slacks $Q_{B,xy}^{\mathrm{mon}}, Q_{B,x0}^{\mathrm{mon}}, Q_{B,x0}^{\mathrm{lip}} \ge 0$ are satisfied. Thus $\rho_{\mathrm{II}}^2$ is the exact optimal value of the restricted $A_{xy} = A_{yy} = 0$ sub-family of (18), and coincides with the full pairwise-PEP optimum whenever this rank-2 witness is feasible. In the complementary high-$v$/small-$b$ corner where $\frac{\lambda_d s}{b} > 1 + s$—such as $(a, b, v_A, v_B) = (\frac{19}{10}, \frac{1}{10}, 10, 0)$, where $s < \frac{7}{100}$ and $\frac{\lambda_d s}{b} > \frac{11}{10} > 1 + s$—allowing nonzero $(A_{xy}, A_{yy})$ in the full 4-multiplier SOS (18) already strictly improves $\rho_{\mathrm{II}}^2$: choosing $(\alpha, \tau, c) = (\frac{1}{2}, \frac{3}{2}, \frac{47}{2500})$ gives $A_{xy} = \frac{1}{400}$, $A_{yy} = \frac{167}{4700} > 0$, and $A_{xx} = A_{xy}^2/A_{yy} = \frac{47}{267200}$ (exact rank-1 PSD quadratic form in $(x, y)$) at $r = \frac{670983}{20875000} < \rho_{\mathrm{II}}(\frac{19}{10}, \frac{1}{10}, 10)^2$; see Section 6.3.)*

**Exact $C^1$ Gluing to Phase I at $a = 2(1 - b)$ and Limit $v = 0$.**
At $v = 0$: $K_1 = (2 - a)(1 - b^2)$, $M = 1 - b^2$, and $2 K_2 = 2 - \frac{a^2}{2} - 2 b^2 = (2 - a)(1 - b^2) + a(1 - \frac{a}{2} - b^2)$, so $\rho_{\mathrm{II}}(a, b, 0) = \frac{(2 - a)(1 - b^2) + a\Delta}{2 K_2} \equiv 1$.
At $a = 2(1 - b)$: $2 - a = 2 b$, $\Delta = b(1 - b)$, $K_1 = 2 b(1 - b^2 + 2 b v)$, $M = 1 - b^2 + 2 b v$, and $K_2 = 2 b(1 - b + v)$, so $(2 - a) K_1 M = 4 b^2(1 - b^2 + 2 b v)^2$ is a perfect square, giving
$$
\rho_{\mathrm{II}}\bigl(2(1 - b), b, v\bigr) = \frac{2 b(1 - b^2 + 2 b v) + 2 b(1 - b)^2}{4 b(1 - b + v)} = \frac{1 - b + v b}{1 - b + v} = \rho_{\mathrm{I}}(b, v, 0).
$$
Moreover, differentiating $r_{\mathrm{II}}(\alpha; a, b, v)$ with respect to $a$ at $a = 2(1 - b)$ and $\alpha = \alpha^* = 2\rho_{\mathrm{I}}$:
$$
\frac{\partial}{\partial a} r_{\mathrm{II}}(\alpha; a, b, v)\Big|_{a = 2(1-b),\, \alpha = 2\rho_{\mathrm{I}}} = 0
$$
because at $a = 2(1 - b)$ we have $c^* = \frac{2\rho_{\mathrm{I}}(1 - b)}{a(1 - b + v)}$, and by the envelope theorem $\frac{\partial \rho_{\mathrm{II}}}{\partial a}\big|_{a = 2(1-b)^+} = 0 = \frac{\partial \rho_{\mathrm{I}}}{\partial a}$ (and the partial derivatives in $b$ and $v$ also match by continuity of the optimal multipliers $\alpha^*, \tau^*, c^*$ across $a = 2(1 - b)$). Hence $\rho_{\mathrm{FBHF}}(a, b, v)$ is globally $C^1$ across the Phase I / Phase II boundary $\frac{a}{2} + b = 1$. $\square$

### 5.4. Proof of Theorem 3(c) (Strongly Monotone Cocoercive Operator $C \in \mathcal{S}_{\mu_C, L_C}$, $v_A = v_B = 0$)

Assume $v_A = v_B = 0$, $0 < v_C \le a$, $0 \le b < 1$, and $\frac{a + v_C}{2} + b^2 \le 1$ (equivalently $P := 2 - \frac{a + v_C}{1 - b^2} \ge 0$).

**Upper Bound (Exact 2-Square Rational SOS Identity).**
In Lemma 2.1 (with $v = 0, \rho = 1$), add $Q_{B,xy}^{\mathrm{lip}}(V) = b^2\|d_y\|^2 - \|d_B\|^2$ and $c Q_C(V) = c\langle u_C - v_C x, a x - u_C \rangle$:
$$
\|x\|^2 - \|x^+\|^2 - 2\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) - Q_{B,xy}^{\mathrm{lip}}(V) - c Q_C(V)
$$
$$
= (1 - b^2)\left\|d_y - \frac{1}{1 - b^2} u_C\right\|^2 + \left(c - \frac{1}{1 - b^2}\right)\|u_C\|^2 + \bigl(2 - c(a + v_C)\bigr)\langle u_C, x \rangle + c a v_C \|x\|^2.
$$
- If $a > v_C$ and $P > 0$: choose the exact rational multiplier
  $$
  c := \frac{1}{1 - b^2} + t, \qquad t := \frac{P}{a - v_C} = \frac{2(1 - b^2) - (a + v_C)}{(1 - b^2)(a - v_C)} > 0.
  $$
  Check the linear coefficient of $\langle u_C, x \rangle$:
  $$
  2 - c(a + v_C) = P - (a + v_C) t = t(a - v_C) - t(a + v_C) = -2 v_C t.
  $$
  Check the constant term: $c a v_C - t v_C^2 = \frac{a v_C}{1 - b^2} + t v_C(a - v_C) = \frac{a v_C}{1 - b^2} + P v_C = 2 v_C - \frac{v_C^2}{1 - b^2}$.
  Completing the square in $u_C$ yields the **exact 2-square rational SOS identity**:
  $$
  \left(1 - 2 v_C + \frac{v_C^2}{1 - b^2}\right)\|x\|^2 - \|x^+\|^2
  = 2\bigl(Q_A(V) + Q_{B,y0}(V)\bigr) + Q_{B,xy}^{\mathrm{lip}}(V) + c Q_C(V) + (1 - b^2)\left\|d_y - \frac{1}{1 - b^2} u_C\right\|^2 + t\|u_C - v_C x\|^2 \ge 0.
  \tag{SOS-3c}
  $$
- If $P = 0$ (i.e. $a + v_C = 2(1 - b^2)$): set $t = 0$, $c = \frac{1}{1 - b^2}$; then $2 - c(a + v_C) = 0$ and $c a v_C = \frac{(2(1-b^2) - v_C) v_C}{1 - b^2} = 2 v_C - \frac{v_C^2}{1 - b^2}$, so (SOS-3c) holds as a **1-square rational SOS identity** (with $t = 0$)!
- If $a = v_C$: then $u_C = v_C x$ identically, so $-(1 - b^2)\|d_y\|^2 + 2\langle u_C, d_y \rangle - 2\langle u_C, x \rangle = -(1 - b^2)\|d_y - \frac{v_C}{1-b^2} x\|^2 + (\frac{v_C^2}{1-b^2} - 2 v_C)\|x\|^2$, giving the exact same bound!

**Unconditional Global 2D Linear Witness at the Boundary $\frac{a + v_C}{2} + b^2 = 1$.**
For **every** $b \in (0, 1)$ and $v_C \in (0, 1 - b^2)$, set $a = 2(1 - b^2) - v_C$ (so $a > v_C$ and $\frac{a + v_C}{2} = 1 - b^2$). Define
$$
c_A := \sqrt{b^2(1 + b^2)\left(\frac{1 - b^2}{1 - b^2 - v_C}\right)^2 - b^4} > b > 0,
$$
which is unconditionally real and strictly positive because $\frac{1 - b^2}{1 - b^2 - v_C} > 1 \implies (1 + b^2)\left(\frac{1 - b^2}{1 - b^2 - v_C}\right)^2 - b^2 > 1$. On $\mathbb{R}^2 \cong \mathbb{C}$, define the global linear operators
$$
\gamma A := c_A J, \qquad \gamma B := b J, \qquad \gamma C := (1 - b^2)(I - Y_0), \quad \text{where } Y_0 := \frac{b^2 - i b}{b^2 + i c_A} \in \mathbb{C}.
\tag{W-3c}
$$
Verify:
1. $|Y_0|^2 = \frac{b^2(1 + b^2)}{b^4 + c_A^2} = \left(\frac{1 - b^2 - v_C}{1 - b^2}\right)^2$, so $\bigl|\gamma C - \frac{a + v_C}{2}\bigr| = (1 - b^2)|Y_0| = 1 - b^2 - v_C = \frac{a - v_C}{2}$, which proves $C \in \mathcal{S}_{\mu_C, L_C}(\mathbb{R}^2)$ with exact equality in (SEC)!
2. $(1 + i c_A) Y_0 + \gamma C = (b^2 + i c_A) Y_0 + (1 - b^2) = (b^2 - i b) + (1 - b^2) = 1 - i b = 1 - \gamma B$, so $Y = Y_0$ and the single SOS square in (SOS-3c) ($t = 0$) vanishes identically!
3. Therefore $|T_{\mathrm{FBHF}}|^2 = 1 - 2 v_C + \frac{v_C^2}{1 - b^2}$ identically! (When $b = 0$, $a + v_C = 2$, $A = 0, B = 0, C = \mu_C I$ gives $T = 1 - v_C$, so $|T|^2 = (1 - v_C)^2 = 1 - 2 v_C + v_C^2$ globally; and at the endpoint $v_C = a = 1 - b^2$ with $b \in (0, 1)$, $A = N_{\{0\}}, B = L J, C = \mu_C I$ gives $y = 0$, $T_{\mathrm{FBHF}} = b J$, and $|T_{\mathrm{FBHF}}|^2 = b^2 = 1 - 2(1 - b^2) + \frac{(1 - b^2)^2}{1 - b^2}$ globally.) $\square$

---

## 6. Proof of Theorem 4 (Strict Improvement Over Classical Rate & Optimal Step-Size Dichotomy) and Honest Open Frontier

### 6.1. Strict Improvement Over the Classical Energy Bound

From Lemma 2.1 (with $v = \gamma(\mu_A + \mu_B) > 0$, $v_C = 0$, $\rho = 1$) plus cocoercivity $-2\langle u_C, y \rangle \le \frac{a}{2}\|x - y\|^2$, the standard energy inequality is
$$
\|x^+\|^2 \le \|x\|^2 - \Delta \|x - y\|^2 - 2 v \|y\|^2 \qquad \left(\Delta = 1 - \frac{a}{2} - b^2 \ge 0\right).
$$
Minimizing $\Delta \|x - y\|^2 + 2 v \|y\|^2$ over $y$ via $\Delta \|x - y\|^2 + 2 v \|y\|^2 \ge \frac{2 v \Delta}{\Delta + 2 v}\|x\|^2$ yields the standard energy-inequality contraction bound (derived directly from Lemma 2.1 rather than stated as a closed formula in Briceño-Arias & Davis 2018)
$$
\rho_{\mathrm{class}}(\gamma)^2 := 1 - \frac{2 v \Delta}{\Delta + 2 v} = \frac{\Delta + 2 v (1 - \Delta)}{\Delta + 2 v}.
\tag{28}
$$
**Strict improvement everywhere on $(0, \chi]$ (for $L, L_C > 0$):** *(Edge cases: when $L_C = 0 < L$, $\chi = 1/L$ admits $B = L I$ with $T_{\mathrm{FBHF}} = I$ so strict contraction fails at $\chi = 1/L$; when $L = 0 < L_C$, Phase I gives $\frac{1}{1 + \chi\mu} < 1$ at $\chi = 2/L_C$.)*
- At $\gamma = \chi$ ($\Delta = 0$): $\rho_{\mathrm{class}}(\chi) = 1$, whereas $\rho_{\mathrm{FBHF}}(\chi) = \rho_{\mathrm{II}} = \sqrt{\frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v}} < 1$.
- For $\gamma \in (0, \chi)$ ($\Delta > 0$): notice that $\rho_{\mathrm{class}}(\gamma)^2$ corresponds in our 4-multiplier Master Reduction (18)–(19) to the **suboptimal feasible choice** $\alpha = 2$, $\tau = 1$, $c = \frac{2}{a}$ (which gives $A_{yy} = 2(1+v) - 1 - b^2 - \frac{a}{2} = \Delta + 2v$, $A_{xy} = b^2 - 1 + \frac{a}{2} = -\Delta$, $A_{xx} = r - b^2 - \frac{a}{2} = r - (1 - \Delta)$, and $A_{xx} A_{yy} = A_{xy}^2 \iff r = 1 - \Delta + \frac{\Delta^2}{\Delta + 2v} = \rho_{\mathrm{class}}^2$)!
  Compare this against our exact contraction factors:
  - In Phase I ($\frac{a}{2} + b \le 1$): since $\rho_{\mathrm{class}}(\gamma)^2$ is strictly increasing in $a \ge 0$, it suffices to compare against its $a = 0$ value $\frac{1 - b^2 + 2 v b^2}{1 - b^2 + 2 v}$. Writing $1 - \rho_{\mathrm{I}}^2 = \frac{v(1 - b)(2(1 - b) + v(1 + b))}{(1 - b + v)^2}$ and $1 - \rho_{\mathrm{class}}(\gamma; a = 0)^2 = \frac{2 v(1 - b^2)}{1 - b^2 + 2 v}$, cross-multiplying yields the exact one-term identity
    $$
    \rho_{\mathrm{class}}(\gamma; a = 0)^2 - \rho_{\mathrm{I}}(\gamma)^2 \;\equiv\; \frac{v^2 (1 - b)^4}{(1 - b + v)^2(1 - b^2 + 2 v)} > 0.
    \tag{29}
    $$
    Hence $\rho_{\mathrm{I}}(\gamma)^2 < \rho_{\mathrm{class}}(\gamma; a = 0)^2 \le \rho_{\mathrm{class}}(\gamma)^2$ for every $a \ge 0, b \in [0, 1), v > 0$.
  - In Phase II ($\frac{a}{2} + b > 1$, $\Delta > 0$): evaluate $r_{\mathrm{II}}(\alpha)$ at the feasible point $\alpha = 2$. Since $2 K_2 - K_1 = (a + 4 v)\Delta > 0$ and $2(2 - a) - 4 b^2 = 4\Delta > 0$, $\alpha = 2$ is strictly feasible and gives
    $$
    r_{\mathrm{II}}(2) = \frac{2 - a}{2} + \frac{a^2 \cdot 2 \cdot 4\Delta}{16(a + 4 v)\Delta} = 1 - \frac{a}{2} + \frac{a^2}{2(a + 4 v)} = 1 - \frac{2 a v}{a + 4 v}.
    $$
    On $\frac{a}{2} + b > 1$, we have $a > 2(1 - b)$, hence $a + b^2 > 2 - 2 b + b^2 = 1 + (1 - b)^2 > 1$, which implies $a > 2 - a - 2 b^2 = 2\Delta$, and therefore $\frac{2 a v}{a + 4 v} > \frac{2 v \Delta}{\Delta + 2 v}$. Consequently,
    $$
    \rho_{\mathrm{II}}(\gamma)^2 \;\le\; r_{\mathrm{II}}(2) \;=\; 1 - \frac{2 a v}{a + 4 v} \;<\; 1 - \frac{2 v \Delta}{\Delta + 2 v} \;=\; \rho_{\mathrm{class}}(\gamma)^2.
    \tag{30}
    $$

### 6.2. Exact Optimal Step-Size Dichotomy

Fix $\mu := \mu_A + \mu_B > 0$, $L > 0$, $L_C > 0$ ($v_C = 0$), and define $\gamma_{\mathrm{I}} := \frac{1}{L + L_C/2}$, $\gamma_{\mathrm{Tseng}}^* := \frac{1}{L + \sqrt{\mu L}}$, and $\chi := \frac{4}{L_C + \sqrt{L_C^2 + 16 L^2}}$ (with $\gamma_{\mathrm{I}} < \chi < 1/L$ whenever $L, L_C > 0$).
1. Differentiating $\rho_{\mathrm{I}}(\gamma) = \frac{1 - L\gamma + \mu L \gamma^2}{1 + (\mu - L)\gamma}$ yields
   $$
   \rho_{\mathrm{I}}'(\gamma) = \frac{\mu\bigl(L(\mu - L)\gamma^2 + 2 L \gamma - 1\bigr)}{(1 + (\mu - L)\gamma)^2} = \frac{\mu\bigl(\mu L \gamma^2 - (1 - L\gamma)^2\bigr)}{(1 + (\mu - L)\gamma)^2},
   $$
   which is strictly negative on $(0, \gamma_{\mathrm{Tseng}}^*)$, zero at $\gamma = \gamma_{\mathrm{Tseng}}^*$, and strictly positive on $(\gamma_{\mathrm{Tseng}}^*, 1/L)$, with unique minimum value
   $$
   \rho_{\mathrm{I}}(\gamma_{\mathrm{Tseng}}^*) = \frac{L + 2\sqrt{\mu L}}{(\sqrt{L} + \sqrt{\mu})^2} = 1 - \frac{\mu}{(\sqrt{L} + \sqrt{\mu})^2}.
   $$
2. Because the 1D convex witness of Theorem 3(a) ($C \equiv 0$) is valid for all $\gamma \in (0, \chi] \subset (0, 1/L)$, we have $\rho_{\mathrm{FBHF}}(\gamma) \ge \rho_{\mathrm{I}}(\gamma) \ge \frac{L + 2\sqrt{\mu L}}{(\sqrt{L} + \sqrt{\mu})^2}$ for **every** $\gamma \in (0, \chi]$.
3. **Lipschitz-dominated regime ($L_C \le 2\sqrt{\mu L}$):** Here $\gamma_{\mathrm{Tseng}}^* = \frac{1}{L + \sqrt{\mu L}} \le \frac{1}{L + L_C/2} = \gamma_{\mathrm{I}}$, so $\gamma_{\mathrm{Tseng}}^*$ lies in Phase I and attains the global lower bound $\frac{L + 2\sqrt{\mu L}}{(\sqrt{L} + \sqrt{\mu})^2}$; thus $\gamma^* = \gamma_{\mathrm{Tseng}}^*$ is the unique global minimizer of $\rho_{\mathrm{FBHF}}(\gamma)$ on $(0, \chi]$.
4. **Smooth-dominated regime ($L_C > 2\sqrt{\mu L}$):** Here $\gamma_{\mathrm{I}} < \gamma_{\mathrm{Tseng}}^*$, so $\rho_{\mathrm{I}}'(\gamma_{\mathrm{I}}) < 0$. Because $\rho_{\mathrm{FBHF}}(\gamma)$ is $C^1$ across $\gamma = \gamma_{\mathrm{I}}$ (Theorem 3(b)), $\rho_{\mathrm{FBHF}}'(\gamma_{\mathrm{I}}^+) = \rho_{\mathrm{I}}'(\gamma_{\mathrm{I}}) < 0$, while $\rho_{\mathrm{FBHF}}$ is strictly decreasing on $(0, \gamma_{\mathrm{I}}]$. Hence every global minimizer $\gamma^*$ of $\rho_{\mathrm{FBHF}}(\gamma)$ on $(0, \chi]$ lies strictly inside Phase II: $\gamma^* \in (\gamma_{\mathrm{I}}, \chi]$ (and need not equal the endpoint $\chi$: e.g., at $(L, L_C, \mu) = (\frac{1}{10}, \frac{99}{50}, 1)$, $\chi = 1$, $\gamma_{\mathrm{I}} = \frac{100}{109}$, and $\rho_{\mathrm{FBHF}}(\frac{19}{20})^2 < \frac{1}{3} < \frac{101}{299} = \rho_{\mathrm{FBHF}}(1)^2$). $\square$

### 6.3. Honest Scope, Exact Global vs. Pairwise-PEP Distinction, and Open Frontier

To maintain complete mathematical precision, we clearly delineate what is globally attained by explicit operators versus where a subtle relaxation/interpolation open problem remains:
1. **100% Globally Attained (Exact Matching Global Operators in $\mathbb{R}$ or $\mathbb{R}^2$):**
   - Theorem 1(a) over-relaxation frontier $\frac{a}{2} + \rho(1 + b^2) < 2$ ($\rho \in [1, 2)$) — matched globally strictly outside the frontier by explicit 2D linear operators (W-1a) ($b > 0$) and Section 3.2 Case B ($b = 0$), with non-convergent boundary rotation on $b > 0$, period-2 orbit at $(a, b, \rho) = (2, 0, 1)$, and guaranteed weak convergence on the $b = 0, 0 < a < 2$ boundary $\rho = 2 - a/2$.
   - Theorem 1(b) classical FBHF frontier $\frac{a}{2} + b^2 < 1$ ($\rho = 1$) — matched globally within pure convex composite saddle-point problems ($A = \partial \iota_{\mathbb{R} e_1}$, $C = \nabla(\frac{L_C}{2}\langle e, x \rangle^2)$, $B = L J$).
   - Theorem 2 uniqueness of $\theta = 1$ for all $\rho \in (0, 2)$ and $b > 0$ — matched globally by explicit 2D linear operators $A = c_A J, B = L J, C = 0$.
   - Theorem 3(a) Phase I joint strong-monotonicity rate $\rho_{\mathrm{I}}(b, v, v_C)$ — matched globally by an explicit 1D convex triple.
   - Theorem 3(b) monotone boundary $\Delta = 0$ rate $\sqrt{\frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v}}$ — matched globally by explicit 2D linear operators (W-3b) (for $v_A = v, v_B = 0$) whenever (27) holds (unconditionally for all $v > 0$ when $b \ge \sqrt{\frac{2}{\sqrt{3}} - 1} \approx 0.3933$, and for $v \le v_{\max}(b)$ otherwise).
   - Theorem 3(c) boundary $\frac{a + v_C}{2} + b^2 = 1$ rate $\sqrt{1 - 2 v_C + \frac{v_C^2}{1 - b^2}}$ — matched unconditionally globally by explicit 2D linear operators (W-3c) for all $b \in (0, 1)$ and $v_C \in (0, 1 - b^2)$ (and by $A = N_{\{0\}}, B = L J, C = \mu_C I$ at $v_C = a = 1 - b^2$).
2. **Relaxation Tightness, Pairwise-PEP Scope, and Open Problems:**
   - **Under-relaxation $\rho \in (0, 1)$ (Theorem 1(c)):** The region (2) is **exact** across all $0 \le b < 1$ on the 8-inequality pairwise-PEP relaxation (Section 3.4); determining the exact global-operator under-relaxation frontier between (2) and the universal ceilings $b \le 1, \rho a \le 2$ remains open.
   - **Interior Phase II (Theorem 3(b)) and interior Theorem 3(c):** In the Phase II interior ($\Delta > 0$, $\frac{a}{2} + b > 1$), $\rho_{\mathrm{II}}(a, b, v)$ is the exact optimal value of the $A_{xy} = A_{yy} = 0$ sub-family of the 4-multiplier SOS relaxation (18) and is attained on the full 8-inequality pairwise-PEP whenever the rank-2 triangle inequality $|1 - s| \le \frac{\lambda_d s}{b} \le 1 + s$ and remaining pairwise slacks hold, whereas in the high-$v$/small-$b$ corner (witnessed explicitly at $(a, b, v_A, v_B) = (\frac{19}{10}, \frac{1}{10}, 10, 0)$ where $\frac{\lambda_d s}{b} > 1 + s$) the full 4-multiplier SOS (18) with nonzero $(A_{xy}, A_{yy})$ already achieves a strictly smaller bound $r = \frac{670983}{20875000} < \rho_{\mathrm{II}}^2$ (and hence the full pairwise-PEP optimum is strictly smaller as well). Moreover, because simultaneous 3-point global extendability for the non-cocoercive class $\mathcal{M}_0 \cap \mathcal{L}_L$ is strictly stronger than pairwise monotonicity plus Lipschitzness (Ryu, Taylor, Bergeling, & Giselsson, 2020, Section 3.2), determining the exact global-operator worst-case rate in the interiors of Phase II and Theorem 3(c)—as well as the joint $(v > 0, v_C > 0)$ Phase II formula beyond $a > a_{\mathrm{crit}}$—remain clean, well-posed open problems.

---

## 7. Verified References

1. **L. M. Briceño-Arias and D. Davis (2018).** *Forward–Backward–Half Forward Algorithm for Solving Monotone Inclusions.* SIAM Journal on Optimization, 28(4):2839–2871. DOI: `10.1137/17M1120099`, `arXiv:1703.03436`.
2. **P. Tseng (2000).** *A Modified Forward–Backward Splitting Method for Maximal Monotone Mappings.* SIAM Journal on Control and Optimization, 38(2):431–446. DOI: `10.1137/S0363012998338806`.
3. **E. K. Ryu, A. B. Taylor, C. Bergeling, and P. Giselsson (2020).** *Operator Splitting Performance Estimation: Tight Contraction Factors and Optimal Parameter Selection.* SIAM Journal on Optimization, 30(3):2234–2271. DOI: `10.1137/19M1304854`, `arXiv:1812.00146`.
4. **E. K. Ryu, R. Hannah, and W. Yin (2022).** *Scaled Relative Graphs: Nonexpansive Operators via 2D Euclidean Geometry.* Mathematical Programming, 194:569–619. DOI: `10.1007/s10107-021-01639-w`, `arXiv:1902.09788`.
5. **M. Upadhyaya, S. Banert, A. B. Taylor, and P. Giselsson (2025).** *Automated Tight Lyapunov Analysis for First-Order Methods.* Mathematical Programming, 209:133–170. `arXiv:2302.06713`.
6. **M. Upadhyaya, S. Das Gupta, A. B. Taylor, S. Banert, and P. Giselsson (2025).** *The AutoLyap Software Suite for Computer-Assisted Lyapunov Analyses of First-Order Methods.* `arXiv:2506.24076`.
7. **J. J. Maulén, F. Roldán, and C. Vega (2025/2026).** *Relaxed and Inertial Nonlinear Forward-Backward Algorithm.* Applied Mathematics & Optimization (2026), DOI: `10.1007/s00245-026-10509-w`, `arXiv:2507.18856`.
8. **L. Qin, Y. Tang, and J. Peng (2025).** *Nonlinear Forward–Backward–Half Forward Splitting with Momentum for Monotone Inclusions.* `arXiv:2510.24489`.
9. **P. L. Combettes and I. Yamada (2015).** *Compositions and convex combinations of averaged nonexpansive operators.* Journal of Mathematical Analysis and Applications, 425(1):55–70, `arXiv:1407.5100`.
10. **H. H. Bauschke and P. L. Combettes (2017).** *Convex Analysis and Monotone Operator Theory in Hilbert Spaces* (2nd ed.). Springer.
