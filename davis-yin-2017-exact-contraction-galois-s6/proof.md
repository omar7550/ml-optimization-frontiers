# Exact Tight Linear Contraction Factors, Centered Minimax Duality, and an $S_6$ Galois Non-Solvability Obstruction for Davis–Yin Three-Operator Splitting

## Abstract

We establish exact, tight, worst-case linear contraction factors and structural phase transitions for **Davis–Yin three-operator splitting (DYS)** and its two-operator specialization **relaxed forward–backward splitting (FBS)** over the strongly monotone / cocoercive two-point sector classes $\mathcal{S}_{\mu, L}$ (whose two-point interpolation inequality coincides with that of $\mathcal{F}_{\mu, L}$ convex gradients by Baillon–Haddad, reducing to $\mathcal{M}_\mu$ when $L = \infty$ and $\mathcal{C}_{1/L}$ when $\mu = 0$; for $0 < \mu < L < \infty$ in $\dim \mathcal{H} \ge 2$, $\mathcal{S}_{\mu, L}$ is strictly contained in $\mathcal{M}_\mu \cap \mathcal{C}_{1/L}$ and strictly contains convex gradients on multiple points, e.g., $M = 2I + J$ for $(\mu, L) = (1, 3)$, whereas in $\dim \mathcal{H} = 1$ both $\mathcal{S}_{\mu, L}$ and $\mathcal{M}_\mu \cap \mathcal{C}_{1/L}$ impose the same secant-slope interval $[\mu, L]$) via the Operator Splitting Performance Estimation Problem (OSPEP) semidefinite hierarchy. Our results address the tightness and optimal-parameter open directions in Davis and Yin (*Set-Valued and Variational Analysis* **25**(4):829–858, 2017; `arXiv:1504.01032`, Theorem D.6), Lee, Yi, and Ryu (*SIAM J. Optim.* **35**(1):270–301, 2025; `arXiv:2207.04015`, Section 3.2.2 and Conclusion), and Yi and Ryu (*Optimization* **75**(9):2275–2291, 2025/2026; `arXiv:2211.15604`, Theorem 1 and Section 4):

1. **Lemma 0 (Slater Strong Duality & Symmetric Quadratic Realization):** We exhibit an explicit rational rank-4 strictly positive definite Slater primal witness for the normalized $4\times 4$ DYS OSPEP SDP (exact in $\dim \mathcal{H} \ge 4$ in general, and in $\dim \mathcal{H} \ge r$ whenever a rank-$r$ optimizer exists) and an explicit two-point realization over the sector class $\mathcal{S}_{\mu, L}$ (using the rank-1 symmetric convex quadratic Hessian $H = \mu I + \frac{\tilde{u}\tilde{u}^T}{\tilde{u}^T x}$ whenever $\tilde{u} = u - \mu x \neq 0$ and $\tilde{u}^T x > 0$, $H = \mu I$ when $u = \mu x$, and $\mu I + N_{\operatorname{span}\{x\}}$ on the vertical/orthogonal boundary for $L = \infty$).
2. **Theorem 1 (Relaxed FBS Exact 3-Piece Contraction Factor & Optimal Relaxation):** For $B = 0$, $A \in \mathcal{M}_\mu$, $C \in \mathcal{C}_{1/L_C}$ across the stability region $0 < \alpha L_C < 4$ and $0 < \lambda \le 2 - \frac{\alpha L_C}{2}$, we derive the exact 3-piece analytic tight contraction factor $\rho_*(\alpha, \lambda)$ with closed-form dual certificates (including an exact **rank-1 single-square** certificate in Piece 3 matched by a rank-2 complex-rotation primal witness). At $\alpha = 1/L_C$, the unique optimal over-relaxation is $\lambda^*(\kappa) = \frac{9+8\kappa}{6+8\kappa}$ ($\kappa = \mu/L_C$), achieving $\rho_*^2 = \frac{27(1+\kappa)}{(3+4\kappa)^3}$, strictly improving the 1D boundary, Guo (2021, Theorem 3.1), and Lee–Yi–Ryu (2025, Section 3.2.2). Across all $(\alpha, \lambda)$, a four-line convex-combination proof establishes the universal lower bound $\rho_*(\alpha,\lambda) \ge \frac{1}{1+2\mu/L_C}$, attained uniquely at the closed relaxation endpoint $(\alpha^*, \lambda^*) = (2/L_C, 1)$ (and serving as the infimum on the open window $0 < \lambda < 2 - \alpha L_C/2$).
3. **Theorem 2 (DYS 1D-Exact Phase Across All Six Orientations):** Across all six strong-monotonicity/sector-cocoercivity orientations (2A, 2A$'$, 2B, 2B$'$, 2C, 2C$'$) mirroring Davis–Yin Theorem D.6 (with finite-$L$ sector class $\mathcal{S}_{\mu, L}$ and stated parameter restrictions), we derive the exact rational critical threshold $L_{\mathrm{crit}}(\mu, L_C, \lambda)$ below which the certified 1D branch rate $\rho_{\mathrm{1D}}$ is globally tight in any Hilbert space via explicit $4\times 4$ rank-3 dual certificates (dropping sharply to rank 2 at $L = L_{\mathrm{crit}}$), and prove strict necessity $\rho_* > \rho_{\mathrm{1D}}$ in $\dim \mathcal{H} \ge 2$ past $L_{\mathrm{crit}}$ via Slater dual attainment, complementary slackness, and the Pataki–Barvinok rank-$\le 2$ bound (accompanied by an explicit rational 2D conformal primal witness).
4. **Theorem 3 (Universal Exact Minimax Duality & Closed-Form Dual Certificate for Centered DYS):** Building on Yi and Ryu's (2025/2026) disk reduction and explicit proposal to optimize the splitting parameter $r$, we prove that on the entire **centered hyperplane** $\frac{\alpha(\mu_C + L_C)}{2} = 2 - \lambda$ with $0 \le \mu_A < L_A \le \infty$, $0 \le \mu_B < L_B \le \infty$, and $d = \frac{\alpha(L_C - \mu_C)}{2} \in (0, 2 - \lambda]$, the minimax formula $\rho_*^2 = \inf_{r > 0} M_A(r) M_B(r)$ reduces to the minimum over at most **six explicit rational candidates** and is **universally exact** in every Hilbert space $\mathcal{H}$ ($\dim \mathcal{H} \ge 2$). We prove this via a four-line Sion minimax lower bound and a universal closed-form $4\times 4$ sum-of-squares OSPEP dual certificate obtained by completing the square with strictly positive pivot $c_e = M_A(r)(1 + \frac{\lambda r}{d}) - 1 > 0$ (sum of $3$, $2$, or $1$ squares giving dual rank $\le 3$ at corners, $\le 2$ at single interior edges, and $1$ at double interior edges), and give the complete 3-branch specialization for $(\mu_A, L_A, \mu_B, L_B, \lambda) = (0, L, \mu, \infty, 1)$. We show by explicit benchmarks that Yi–Ryu's fixed-$r$ Theorem 1 bounds $\rho_f^2, \rho_g^2$ can be strictly loose at centered corners (while agreeing on degenerate corners such as $(0, 1, 0, 1, 1, \frac{1}{2})$), and that off the centered hyperplane even $\inf_{r > 0} M_A(r)M_B(r)$ with the enclosing disk radius $d$ can become strictly loose (though off-center exactness can still occur in degenerate cases).
5. **Theorem 4 (Exact $\mathbb{Q}(\sqrt{2})$ Non-Centered Benchmark):** At $(L_A, \mu_B, L_C, \alpha, \lambda) = (4, \tfrac{1}{2}, 1, 1, 1)$, we certify by exact rank-2 primal–dual strong duality in $\mathbb{Q}(\sqrt{2})$ that $\rho_* = \frac{1+\sqrt{2}}{3} \approx 0.804738$, strictly separating DYS from pure Douglas–Rachford splitting ($\rho_{\mathrm{DRS}} = \frac{4}{5}$).
6. **Theorem 5 ($S_6$ Galois Non-Solvability Obstruction):** At the simple rational parameter point $(L_A, \mu_B, L_C, \alpha, \lambda) = (3, \tfrac{1}{2}, 1, 1, 1)$, we prove by exact primal–dual strong duality in the sextic number field $\mathbb{Q}[a]/(f_6(a))$ that the exact squared contraction factor $\rho_*^2$ is the unique root $r^* \in (\frac{5766}{10000}, \frac{5767}{10000})$ ($r^* \approx 0.5766678313$, $\rho_* \approx 0.7593864835 > \frac{5}{2\sqrt{11}} \approx 0.753778 = \rho_{\mathrm{DRS}}$, where $\rho_{\mathrm{DRS}}^2 = \frac{25}{44}$) of the primitive irreducible sextic
   $$f_6(a) = 84272400\,a^6 - 452035890\,a^5 + 681219639\,a^4 - 437922320\,a^3 + 126215586\,a^2 - 13529430\,a + 203391.$$
   By Dedekind's factorization theorem at unramified primes $p \in \{11, 19, 167\}$ (cycle types $(6)$, $(1,5)$, and $(1,1,1,1,2)$), $\mathrm{Gal}(f_6 / \mathbb{Q}) \cong S_6$ (order $720$, non-solvable). Consequently, in sharp contrast to two-operator relaxed DRS (Ryu, Taylor, Bergeling, and Giselsson, *SIOPT* 2020), **no closed-form radical formula for the tight DYS contraction factor exists across the rational parameter space**.

All proofs, dual $LDL^T$ certificates, primal realizations, exact centered-Taylor interval bounds, and mod-$p$ Rabin irreducibility checks are independently replayed in pure rational/integer arithmetic (`fractions.Fraction` and `int`, zero floating-point operations, zero `assert` statements) by `verify.py`.

---

## 0. Notation, Literature Conventions, and Prior-Art Boundary

### 0.1 The Davis–Yin Splitting Operator and OSPEP Formulation

Let $\mathcal{H}$ be a real Hilbert space. We consider the three-operator monotone inclusion
$$0 \in (A + B + C)(x),$$
where $A, B, C : \mathcal{H} \rightrightarrows \mathcal{H}$ are maximally monotone operators with $C$ single-valued and $\beta_C$-cocoercive ($L_C := 1/\beta_C \in (0, \infty)$). Given step size $\alpha > 0$ and relaxation parameter $\lambda \in (0, 2 - \frac{\alpha L_C}{2}]$, one step of **Davis–Yin splitting (DYS)** (Davis and Yin, *Set-Valued Var. Anal.* **25**(4):829–858, 2017, Algorithm 1) maps $z \mapsto z^+$ via
$$x_B = J_{\alpha B}(z), \qquad x_A = J_{\alpha A}\big(2x_B - z - \alpha C x_B\big), \qquad z^+ = z + \lambda(x_A - x_B),$$
where $J_{\alpha M} := (I + \alpha M)^{-1}$ is the resolvent. By rescaling operators $(\tilde{A}, \tilde{B}, \tilde{C}) := (\alpha A, \alpha B, \alpha C)$, the contraction factor depends only on the dimensionless products $(\alpha \mu_A, \alpha L_A, \alpha \mu_B, \alpha L_B, \alpha \mu_C, \alpha L_C, \lambda)$. Throughout, we work in the normalized convention $\alpha = 1$ (restoring $\alpha$ explicitly whenever stating dimensional formulas).

For $0 \le \mu < L \le \infty$, we define the **two-point sector operator class** $\mathcal{S}_{\mu, L}$ as the class of maximally monotone operators $M : \mathcal{H} \rightrightarrows \mathcal{H}$ such that every pair $(x, u), (x', u') \in \mathrm{gra}(M)$ satisfies the sector (disk) quadratic inequality (Taylor, Hendrickx, and Glineur, *Math. Program.* **161**:307–345, 2017; Ryu, Taylor, Bergeling, and Giselsson, *SIOPT* **30**(3):2251–2271, 2020):
$$\langle \Delta u - \mu \Delta x,\, \Delta x - L^{-1} \Delta u \rangle \ge 0,$$
where $\Delta x = x - x'$, $\Delta u = u - u'$, and $L^{-1} = 0$ when $L = \infty$.

> **Convention Remark (Sector Class $\mathcal{S}_{\mu, L}$ vs. $\mathcal{M}_\mu \cap \mathcal{C}_{1/L}$ vs. Lipschitz Monotone Operators):**
> - When $L = \infty$, $\mathcal{S}_{\mu, \infty} = \mathcal{M}_\mu$ ($\mu$-strongly monotone operators); when $\mu = 0$, $\mathcal{S}_{0, L} = \mathcal{C}_{1/L}$ ($1/L$-cocoercive operators).
> - When $0 < \mu < L < \infty$, the sector class $\mathcal{S}_{\mu, L}$ is the **exact** two-point interpolation class of gradients $\nabla f$ of $\mu$-strongly convex, $L$-smooth convex functions $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ (by the Baillon–Haddad theorem applied to $f - \frac{\mu}{2}\|\cdot\|^2$); in $\dim \mathcal{H} = 1$, $\mathcal{S}_{\mu, L}$ and $\mathcal{M}_\mu \cap \mathcal{C}_{1/L}$ both impose the same secant-slope interval $[\mu, L]$, whereas for general non-gradient maximally monotone operators in $\dim \mathcal{H} \ge 2$, $\mathcal{S}_{\mu, L}$ is **strictly stronger** than $\mathcal{M}_\mu \cap \mathcal{C}_{1/L}$: for example, on $\mathbb{R}^2$ the linear operator $M = I + J$ (where $J$ is a $90^\circ$ rotation) is $1$-strongly monotone and $\frac{1}{2}$-cocoercive ($M \in \mathcal{M}_1 \cap \mathcal{C}_{1/2}$), yet at $x = e_1, u = e_1 + e_2$ the sector product for $(\mu, L) = (1, 2)$ is $\langle u - x, x - u/2 \rangle = \langle e_2, \frac{1}{2} e_1 - \frac{1}{2} e_2 \rangle = -\frac{1}{2} < 0$.
> - Likewise, in Davis–Yin (`arXiv:1504.01032`, Theorem D.6) and Lee–Yi–Ryu (*SIOPT* **35**(1):270–301, 2025, Theorems 3.1–3.3), the finite-$L$ assumption on $A$ or $B$ is $L$-Lipschitzness ($\|\Delta u\| \le L\|\Delta x\|$), whereas in convex optimization ($A = \partial f, B = \partial g, C = \nabla h$ as in Yi–Ryu, *Optimization* **75**(9):2275–2291, 2025/2026) and in our $\mathcal{S}_{\mu, L}$ OSPEP formulation, the finite-$L$ assumption is the sector inequality above ($\mathcal{S}_{\mu, L} \subsetneq \mathcal{M}_\mu \cap \mathcal{C}_{1/L} \subsetneq \mathcal{M}_\mu \cap \mathcal{L}_L$ for $0 < \mu < L < \infty$, and $\mathcal{S}_{0, L} = \mathcal{C}_{1/L} \subsetneq \mathcal{M}_0 \cap \mathcal{L}_L$). All our **upper bounds** hold for all $(A, B, C) \in \mathcal{S}_{\mu_A, L_A} \times \mathcal{S}_{\mu_B, L_B} \times \mathcal{S}_{\mu_C, L_C}$ (and in particular for all convex optimization triples $(f, g, h) \in \mathcal{F}_{\mu_A, L_A} \times \mathcal{F}_{\mu_B, L_B} \times \mathcal{F}_{\mu_C, L_C}$), and all our **lower-bound primal witnesses** are realized within $\mathcal{S}_{\mu, L}$ (and by convex subdifferentials/gradients via Lemma 0(2)).

Given two trajectories $z, z'$, set $\Delta x_B = x_B - x_B'$, $\Delta u_B = u_B - u_B' \in B x_B - B x_B'$, $\Delta x_A = x_A - x_A'$, and $\Delta w_C = C x_B - C x_B'$. From the resolvent definitions (with $\alpha = 1$),
$$\Delta z = \Delta x_B + \Delta u_B, \qquad \Delta u_A = 2\Delta x_B - \Delta z - \Delta w_C - \Delta x_A = \Delta x_B - \Delta u_B - \Delta x_A - \Delta w_C,$$
$$\Delta z^+ = (1 - \lambda)\Delta x_B + \Delta u_B + \lambda \Delta x_A.$$
Ordering the $4$-vector of Hilbert-space elements as $V = [\Delta x_B,\ \Delta u_B,\ \Delta x_A,\ \Delta w_C] \in \mathcal{H}^4$ with Gram matrix $G \in \mathbb{S}_+^4$ ($G_{ij} = \langle V_i, V_j \rangle$), define the symmetric $4\times 4$ matrices
$$e_z = [1, 1, 0, 0]^T, \quad e_{z^+} = [1-\lambda, 1, \lambda, 0]^T, \quad e_{u_A} = [1, -1, -1, -1]^T,$$
$$M_z = e_z e_z^T, \qquad M_{z^+} = e_{z^+} e_{z^+}^T,$$
and for each operator $X \in \{A, B, C\}$ with coordinate vectors $(c_x, c_u)$ (namely $(e_3, e_{u_A})$ for $A$, $(e_1, e_2)$ for $B$, and $(e_1, e_4)$ for $C$),
$$M_X := \frac{1 + \mu_X / L_X}{2}\big(c_x c_u^T + c_u c_x^T\big) - \mu_X c_x c_x^T - \frac{1}{L_X} c_u c_u^T.$$
Then the exact worst-case squared contraction factor $\rho_*^2 = \sup \frac{\|\Delta z^+\|^2}{\|\Delta z\|^2}$ over $\mathcal{S}_{\mu_A, L_A} \times \mathcal{S}_{\mu_B, L_B} \times \mathcal{S}_{\mu_C, L_C}$ in any Hilbert space with $\dim \mathcal{H} \ge 4$ (and in $\dim \mathcal{H} \ge r$ whenever `(P)` admits an optimal Gram matrix of rank $r$) is given by the primal–dual OSPEP SDP pair (Ryu, Taylor, Bergeling, and Giselsson, *SIOPT* **30**(3):2251–2271, 2020; `arXiv:1812.00146`, Theorems 3.2–3.3):
$$\text{(P)} \quad \sup_{G \in \mathbb{S}_+^4} \Big\{ \mathrm{tr}(M_{z^+} G) : \mathrm{tr}(M_z G) = 1,\ \mathrm{tr}(M_A G) \ge 0,\ \mathrm{tr}(M_B G) \ge 0,\ \mathrm{tr}(M_C G) \ge 0 \Big\},$$
$$\text{(D)} \quad \inf_{r^2 \in \mathbb{R},\, t_A, t_B, t_C \ge 0} \Big\{ r^2 : S(r^2, t_A, t_B, t_C) := r^2 M_z - M_{z^+} - t_A M_A - t_B M_B - t_C M_C \succeq 0 \Big\}.$$
For any dual feasible $(r^2, t_A, t_B, t_C)$ with $S \succeq 0$ and any primal feasible $G \succeq 0$, weak duality gives
$$\mathrm{tr}(M_{z^+} G) \le r^2 \mathrm{tr}(M_z G) - t_A \mathrm{tr}(M_A G) - t_B \mathrm{tr}(M_B G) - t_C \mathrm{tr}(M_C G) \le r^2,$$
with equality if and only if **complementary slackness** holds: $\mathrm{tr}(S G) = 0$ (equivalently $S G = 0$) and $t_X \mathrm{tr}(M_X G) = 0$ for $X \in \{A, B, C\}$.

### 0.2 Transparent Prior-Art Boundary

| Problem / Result | Prior Art | What Is New in This Work |
|---|---|---|
| OSPEP SDP exactness & strong duality; SRG framework | Ryu, Taylor, Bergeling, & Giselsson (*SIOPT* 2020, `arXiv:1812.00146` Thms. 3.2–3.3); Taylor, Hendrickx, & Glineur (*Math. Program.* 2017); Ryu, Hannah, & Yin (*Math. Program.* 2022, `arXiv:1902.09788`) | Explicit rational rank-4 PD Slater witness & complete two-point boundary-inclusive sector realization (Lemma 0) |
| Unrelaxed FBS / PGM ($\lambda = 1$) & relaxed DRS ($C = 0$); relaxed FBS bounds | Taylor, Hendrickx, & Glineur (*JOTA* 2018) cover unrelaxed FBS; Giselsson & Boyd (*IEEE TAC* 2017), Moursi & Vandenberghe (*JOTA* 2019), and Ryu–Taylor–Bergeling–Giselsson (*SIOPT* 2020, Thms. 3–4 / Cor. 4.2) cover DRS baselines; Guo (*Optimization* 2021, Thm. 3.1) and Lee–Yi–Ryu (*SIOPT* 2025, Sec. 3.2.2) give non-tight relaxed FBS bounds and plot numerical tight PEP rates | **Theorem 1:** Complete 3-piece exact analytic tight contraction factor for **relaxed FBS** ($B = 0, A \in \mathcal{M}_\mu, C \in \mathcal{C}_{1/L_C}$) across $0 < \alpha L_C < 4, 0 < \lambda \le 2 - \frac{\alpha L_C}{2}$; exact rank-1 single-square dual certificate; exact optimal $\lambda^*(\kappa) = \frac{9+8\kappa}{6+8\kappa}$ at $\alpha = 1/L_C$; 4-line universal lower bound $\frac{1}{1+2\mu/L_C}$ |
| Six linear convergence regimes of DYS; adaptive & gap analyses | Davis & Yin (*SVVA* 2017; `arXiv:1504.01032`, Thm. D.6), Lee–Yi–Ryu (*SIOPT* 2025, Thms. 3.1–3.3), and Yi–Ryu (*Optimization* 2025/2026, Thm. 2) give non-tight contraction rates; Pedregosa & Gidel (*ICML* 2018) treat adaptive splitting; Nguyen, Suh, Jiang, & Ma (*INFORMS J. Optim.* Oct. 2026, `arXiv:2506.23475`) and the adjacent Evidence Press release treat primal–dual comparison gaps | **Theorem 2:** Exact rational 1D-tightness threshold $L_{\mathrm{crit}}(\mu, L_C, \lambda)$ for all 6 sector-class orientations (2A–2C$'$), exact rank-3/rank-2 dual certificates for $L \le L_{\mathrm{crit}}$, and general strict 2D refutation for $L > L_{\mathrm{crit}}$ |
| Centered DYS ($\frac{\alpha(\mu_C + L_C)}{2} = 2 - \lambda$) | Yi & Ryu (*Optimization* 2025/2026, Thm. 1 & Sec. 4) supply the disk reduction, evaluate the two crossover bounds $\rho_f^2$ ($r = r_A$) and $\rho_g^2$ ($r = r_B$), and explicitly propose optimizing $r$ in an off-center numerical example | **Theorem 3:** Proves $\rho_*^2 = \inf_{r>0} M_A(r)M_B(r)$ is **universally exact on the centered slice** (at most 6 explicit rational candidates, plus complete tie-inclusive 3-branch $(0, L, \mu, \infty, 1)$ closed form), gives an explicit closed-form $4\times 4$ sum-of-squares OSPEP dual certificate (ranks $\le 3, \le 2, 1$), establishes strict benchmark improvement over both $\rho_f^2$ and $\rho_g^2$ at generic corners (while matching at degenerate corners like $(0, 1, 0, 1, 1, \frac{1}{2})$), and shows off-center enclosing-disk looseness on explicit benchmarks (while noting off-center exactness can occur in degenerate cases like $A = B = N_{\{0\}}$) |
| Non-centered 2D DYS exact contraction & algebraic complexity | PEPit (`three_operator_splitting.py`) records `theoretical_tau: None`; Ryu–Taylor–Bergeling–Giselsson (*SIOPT* 2020, Sec. 5) treat DYS only numerically | **Theorems 4–5:** Exact $\mathbb{Q}(\sqrt{2})$ rank-2 primal–dual certificate $\rho_* = \frac{1+\sqrt{2}}{3}$ at $(4, \tfrac{1}{2}, 1, 1, 1)$ and exact $S_6$ Galois non-solvability obstruction at $(3, \tfrac{1}{2}, 1, 1, 1)$ proving no radical closed form exists in general |

---

## 1. Lemma 0: Strict Slater Feasibility and Two-Point Sector Realization

**Lemma 0.**
1. *(Strict Slater Feasibility & Dimension Equivalence)* Whenever $0 \le \mu_X < L_X \le \infty$ for each $X \in \{A, B, C\}$ with $L_C < \infty$, the primal OSPEP SDP `(P)` admits a strictly positive definite rank-4 Gram matrix $G_{\mathrm{Slater}} \succ 0$ satisfying $\mathrm{tr}(M_z G_{\mathrm{Slater}}) = 1$ and $\mathrm{tr}(M_X G_{\mathrm{Slater}}) > 0$ for all $X \in \{A, B, C\}$. Consequently, Slater's condition holds, strong duality $\mathrm{val}(\text{P}) = \mathrm{val}(\text{D})$ holds without duality gap, and whenever `(D)` is finite its dual optimum is attained. Moreover, `(P)` equals the exact worst-case squared contraction factor over $\mathcal{S}_{\mu_A, L_A} \times \mathcal{S}_{\mu_B, L_B} \times \mathcal{S}_{\mu_C, L_C}$ in every real Hilbert space with $\dim \mathcal{H} \ge 4$ (and in every $\mathcal{H}$ with $\dim \mathcal{H} \ge r$ whenever `(P)` admits an optimal Gram matrix of rank $r$; by the Pataki–Barvinok rank bound $\frac{r(r+1)}{2} \le 4 \implies r \le 2$, whenever `(P)` is attained an extreme optimal Gram matrix has rank $\le 2$, so exactness holds in $\dim \mathcal{H} \ge 2$).
2. *(Two-Point Realization on $\mathcal{S}_{\mu, L}$, Including Boundary Pairs)* Let $0 \le \mu < L \le \infty$, $d \ge 2$, and let $x, u \in \mathbb{R}^d$ satisfy the weak sector inequality $\langle u - \mu x, x - L^{-1} u \rangle \ge 0$. Set $\tilde{u} := u - \mu x$.
   - If $\tilde{u} = 0$ (i.e., $u = \mu x$), then $H := \mu I_d$ gives $f(y) = \frac{\mu}{2}\|y\|^2 \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ with $\nabla f(0) = 0$ and $\nabla f(x) = u$.
   - If $\tilde{u} \neq 0$ and $\tilde{u}^T x > 0$ (which holds **automatically** whenever $L < \infty$ and $\tilde{u} \neq 0$, as well as on the strict interior for $L = \infty$), then
     $$H := \mu I_d + \frac{\tilde{u}\tilde{u}^T}{\tilde{u}^T x} \in \mathbb{S}^d$$
     satisfies $H = H^T$, $Hx = u$, and $\mu I_d \preceq H \preceq L I_d$, so $f(y) = \frac{1}{2} y^T H y \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ satisfies $\nabla f(0) = 0$ and $\nabla f(x) = u$.
   - If $L = \infty$, $\tilde{u} \neq 0$, and $\tilde{u}^T x = 0$ (vertical/orthogonal boundary pair, including $x = 0$), then the subdifferential $M := \mu I_d + N_{\operatorname{span}\{x\}} = \partial\big(\frac{\mu}{2}\|\cdot\|^2 + \iota_{\operatorname{span}\{x\}}\big) \in \mathcal{S}_{\mu, \infty} = \mathcal{M}_\mu$ satisfies $0 \in M(0)$ and $u = \mu x + \tilde{u} \in M(x)$ because $\tilde{u} \perp \operatorname{span}\{x\}$.

*Proof.*
(1) Pick strict interior slopes $s_A \in (\mu_A, L_A)$, $s_B \in (\mu_B, L_B)$, $s_C \in (\mu_C, L_C)$ chosen so that $s_B + s_C \neq 1$, and solve the 1D linear system $x_B = 1$, $u_B = s_B$, $w_C = s_C$, $u_A = x_B - u_B - x_A - w_C = s_A x_A$, yielding the base vector $v_0 = [1,\ s_B,\ \frac{1 - s_B - s_C}{1 + s_A},\ s_C]^T$ with $x_A \neq 0$, $\langle v_0, M_z v_0 \rangle = (1 + s_B)^2 > 0$, and $\langle v_0, M_X v_0 \rangle > 0$ strictly for $X \in \{A, B, C\}$. Perturbing $v_0$ along the four coordinate axes $v_k = v_0 + \varepsilon e_k$ ($k = 1, 2, 3, 4$) for sufficiently small $\varepsilon > 0$ yields four linearly independent vectors; setting $G_{\mathrm{raw}} = \sum_{k=1}^4 v_k v_k^T \succ 0$ and $G_{\mathrm{Slater}} = G_{\mathrm{raw}} / \mathrm{tr}(M_z G_{\mathrm{raw}})$ gives a rank-4 strictly positive definite feasible point with strictly positive slacks for all three operators. (At $(0, 3, \frac{1}{2}, \infty, 0, 1)$, $s_A = 1, s_B = 1, s_C = \frac{1}{2}$ satisfies $s_B + s_C = \frac{3}{2} \neq 1$, giving $v_0 = [1, 1, -\frac{1}{4}, \frac{1}{2}]^T$, and $\varepsilon = \frac{1}{100}$ is explicitly verified in `verify.py`.) Equivalence of `(P)` with the Hilbert-space supremum in $\dim \mathcal{H} \ge 4$ follows from factoring $G = V^T V$ ($V \in \mathbb{R}^{r \times 4}$, $r = \operatorname{rank}(G) \le 4$) and applying Part (2) independently to each of the three operator pairs $((0,0), (\Delta x_X, \Delta u_X))$ (Ryu, Taylor, Bergeling, and Giselsson, `arXiv:1812.00146`, Theorems 3.2–3.3).

(2) The case $\tilde{u} = 0$ is immediate. Suppose $\tilde{u} \neq 0$. Expanding $\langle \tilde{u}, x - L^{-1} u \rangle \ge 0$ with $u = \tilde{u} + \mu x$ gives $(1 - \mu/L)\tilde{u}^T x \ge L^{-1}\|\tilde{u}\|^2$. When $L < \infty$, $1 - \mu/L > 0$ and $L^{-1}\|\tilde{u}\|^2 > 0$ force $\tilde{u}^T x > 0$ strictly and $\|\tilde{u}\|^2 / (\tilde{u}^T x) \le L - \mu$. Hence whenever $\tilde{u}^T x > 0$ (automatic for finite $L$, or interior for $L = \infty$), $H = \mu I_d + \frac{\tilde{u}\tilde{u}^T}{\tilde{u}^T x}$ is symmetric, satisfies $Hx = \mu x + \tilde{u} = u$, and its rank-1 update has spectrum $\{0, \|\tilde{u}\|^2/(\tilde{u}^T x)\} \subseteq [0, L - \mu]$, proving $\mu I_d \preceq H \preceq L I_d$. Finally, when $L = \infty$ and $\tilde{u}^T x = 0$, $\tilde{u} \in (\operatorname{span}\{x\})^\perp = N_{\operatorname{span}\{x\}}(x)$ and $0 \in N_{\operatorname{span}\{x\}}(0)$, so $M = \mu I_d + N_{\operatorname{span}\{x\}} \in \mathcal{M}_\mu$ realizes both $(0, 0)$ and $(x, u)$. $\square$

---

## 2. Theorem 1: Relaxed Forward–Backward Splitting ($B = 0$)

Consider relaxed FBS ($B = 0$, so $x_B = z$, $u_B = 0$):
$$T_{\mathrm{FBS}}(z) = (1 - \lambda)z + \lambda J_{\alpha A}(z - \alpha C z), \qquad A \in \mathcal{M}_\mu\ (\mu > 0),\quad C \in \mathcal{C}_{1/L_C}\ (L_C > 0).$$
Write the dimensionless parameters $m := \alpha \mu > 0$, $c := \alpha L_C \in (0, 4)$, $\kappa := \frac{\mu}{L_C} = \frac{m}{c} > 0$, and $\lambda \in (0, 2 - c/2]$. In the $3$-vector basis $V = [\Delta z, \Delta x_A, \Delta w_C]$, we have $\Delta u_A = \Delta z - \Delta x_A - \Delta w_C$, $\Delta z^+ = (1 - \lambda)\Delta z + \lambda \Delta x_A$, and the $3\times 3$ OSPEP matrices $M_z = e_1 e_1^T$, $M_{z^+} = [1-\lambda, \lambda, 0]^T [1-\lambda, \lambda, 0]$, $M_A = \mathrm{op}(e_2, [1,-1,-1]^T; m, \infty)$, $M_C = \mathrm{op}(e_1, e_3; 0, c)$.

Define the two boundary polynomials
$$P_1(m, c, \lambda) := (4 - c)(1 + m) - \lambda\big(2 + (4 - c)m\big),$$
$$P_2(m, c, \lambda) := (4 - 3c)(1 + m) - \lambda\big(2 + 4m - 3cm - c^2\big).$$
They satisfy the exact algebraic elimination identity
$$\big(2 + 4m - 3cm - c^2\big) P_1 - \big(2 + (4 - c)m\big) P_2 \equiv c(c - 2)^2(m + 1) \ge 0.$$

**Theorem 1 (Exact Tight Contraction Factor & Optimal Relaxation of Relaxed FBS).**
Let $m = \alpha\mu > 0$, $c = \alpha L_C \in (0, 4)$, $\lambda \in (0, 2 - c/2]$, and $\dim \mathcal{H} \ge 2$.
1. *(Exact 3-Piece Classification)* The exact tight worst-case squared contraction factor $\rho_*^2(m, c, \lambda)$ of relaxed FBS is partitioned into three exhaustive regimes:
   - **Piece 1 ($P_1 \ge 0$, 1D $C = 0$ boundary):**
     $$\rho_* = \frac{1 + m - \lambda m}{1 + m}, \qquad t_A = 2\lambda \rho_*, \qquad t_C = \frac{2\lambda\rho_*}{1 + m}.$$
     Attained in 1D by $A = \mu I$, $C = 0$ ($v_0 = [1, \frac{1}{1+m}, 0]^T \in \ker(S)$).
   - **Piece 2 ($P_1 < 0$ and $P_2 \ge 0$, 1D $C = L_C I$ boundary; automatically forces $c \in (\frac{4}{3}, 2)$):**
     $$\rho_* = \frac{\lambda(c + m) - (1 + m)}{1 + m} > 0, \qquad t_A = \frac{2\lambda\rho_*}{c - 1}, \qquad t_C = \frac{2\lambda\rho_*}{1 + m}.$$
     Attained in 1D by $A = \mu I$, $C = L_C I$ ($v_0 = [1, \frac{1-c}{1+m}, c]^T \in \ker(S)$).
   - **Piece 3 ($P_1 < 0$ and $P_2 < 0$, 2D complex-rotation regime; automatically forces $c < 2$):**
     $$\rho_*^2 = \frac{4(\lambda - 1)^2\big(\lambda(1 + (2 - c)m) - (2 - c)(1 + m)\big)}{(2 - c)\big(\lambda(c + 2 + 4m) - 4(1 + m)\big)},$$
     $$t_A = \frac{4\lambda(\lambda - 1)}{2 - c} > 0, \qquad t_C = \frac{4 c \lambda (\lambda - 1)^2}{(2 - c)\big(\lambda(c + 2 + 4m) - 4(1 + m)\big)} > 0.$$
     In Piece 3, the $3\times 3$ dual slack matrix $S = \rho_*^2 M_z - M_{z^+} - t_A M_A - t_C M_C$ collapses to an **exact rank-1 single square**:
     $$S = \frac{t_C}{c}\, w w^T \succeq 0, \qquad w := \left[-\frac{c}{2},\ \frac{c t_A}{2 t_C},\ 1\right]^T.$$
     Tightness is attained by an exact rank-2 primal Gram matrix $G = N Y N^T \succeq 0$ with $N = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ c/2 & -c t_A / (2 t_C) \end{bmatrix}$ ($\mathrm{im}(N) = \ker(S)$) and strictly positive definite $Y \in \mathbb{S}_{++}^2$ solving $\mathrm{tr}(M_z G) = 1$, $\mathrm{tr}(M_A G) = \mathrm{tr}(M_C G) = 0$.
2. *(Exact Optimal Over-Relaxation at $\alpha = 1/L_C$)* Fixing the standard step size $\alpha = 1/L_C$ ($c = 1$, $m = \kappa = \mu / L_C > 0$), Piece 2 is empty ($4 - 3c = 1 > 0$, $P_1 < 0 \implies P_2 < 0$), and the unique global minimizer of $\rho_*^2(\kappa, 1, \lambda)$ over $\lambda \in (0, 3/2]$ lies strictly inside the 2D Piece 3 regime:
   $$\lambda^*(\kappa) = \frac{9 + 8\kappa}{6 + 8\kappa} \in \left(1, \frac{3}{2}\right), \qquad \rho_*^2(\kappa, 1, \lambda^*(\kappa)) = \frac{27(1 + \kappa)}{(3 + 4\kappa)^3},$$
   which strictly improves the 1D boundary optimum $\lambda_{\mathrm{crit}}(\kappa) = \frac{3(1+\kappa)}{2+3\kappa}$ ($\rho_{\mathrm{crit}}^2 = \frac{4}{(2+3\kappa)^2}$) for every $\kappa > 0$.
3. *(Universal Lower Bound Across All $(\alpha, \lambda)$)* For every $\mu, L_C > 0$, every $\alpha \in (0, 4/L_C)$, and every $\lambda \in (0, 2 - \frac{\alpha L_C}{2}]$,
   $$\rho_*(\alpha, \lambda) \ge \frac{1}{1 + 2\mu / L_C},$$
   with equality **if and only if** $(\alpha, \lambda) = (2/L_C, 1)$ (located on the closed relaxation endpoint $\lambda = 2 - \frac{\alpha L_C}{2}$; on the strictly open window $0 < \lambda < 2 - \frac{\alpha L_C}{2}$, $\frac{1}{1 + 2\mu/L_C}$ is the sharp infimum).

*Proof.*
**(1) Dual PSDness and Primal Tightness:**
- *Piece 1:* With $\rho = 1 - \frac{\lambda m}{1+m}$, direct expansion of $S = \rho^2 M_z - M_{z^+} - t_A M_A - t_C M_C$ shows $S v_0 = 0$ for $v_0 = [1, \frac{1}{1+m}, 0]^T$, so $S$ is reduced to its lower-right $2\times 2$ principal block $S_{\{2,3\}}$. Its $(3,3)$ entry is $t_C / c = \frac{2\lambda\rho}{c(1+m)} > 0$, and its determinant is
  $$\det S_{\{2,3\}} = \frac{\lambda^2 \rho}{c(1+m)}\big((4 - c)(1 + m) - \lambda(2 + (4 - c)m)\big) = \frac{\lambda^2 \rho}{c(1+m)} P_1 \ge 0.$$
  Since $S v_0 = 0$, $S_{\{2,3\}} \succeq 0$ implies $S \succeq 0$, and $G_1 = v_0 v_0^T$ satisfies $\mathrm{tr}(M_z G_1) = 1$, $\mathrm{tr}(M_A G_1) = \mathrm{tr}(M_C G_1) = 0$, $\mathrm{tr}(M_{z^+} G_1) = \rho^2$.
- *Piece 2:* First observe that for any $c \in [2, 4)$ and any $\lambda \le 2 - c/2 = \frac{4-c}{2}$, since $2 + (4-c)m > 0$ we have
  $$P_1(m, c, \lambda) \ge P_1\!\left(m, c, \frac{4-c}{2}\right) = \frac{4-c}{2}(c - 2)m \ge 0.$$
  Hence within the stability window $\lambda \le 2 - c/2$, the condition $P_1 < 0$ **forces $c < 2$** and $\lambda > \frac{(4-c)(1+m)}{2+(4-c)m} > 1$ (since $(4-c)(1+m) - (2+(4-c)m) = 2 - c > 0$). Second, for every $c \in (0, \frac{4}{3}]$ we have $2 + 4m - 3cm - c^2 = (2 - c^2) + (4 - 3c)m \ge \frac{2}{9} > 0$, so the elimination identity $(2 + 4m - 3cm - c^2) P_1 - (2 + (4-c)m) P_2 = c(c-2)^2(m+1) > 0$ implies $(2 + (4-c)m) P_2 < 0$, i.e., $P_2 < 0$ whenever $P_1 < 0$ and $c \le \frac{4}{3}$. Therefore the Piece 2 inequalities $P_1 < 0$ and $P_2 \ge 0$ automatically force $c \in (\frac{4}{3}, 2)$ (in particular $c > 1$), $\lambda > 1$, $\rho = \frac{\lambda(c+m) - (1+m)}{1+m} > \frac{c-1}{1+m} > 0$, and $t_A = \frac{2\lambda\rho}{c-1} > 0$. Direct evaluation gives $S v_0 = 0$ for $v_0 = [1, \frac{1-c}{1+m}, c]^T$, $S_{33} = t_C / c > 0$, and
  $$\det S_{\{2,3\}} = \frac{\lambda^2 \rho}{c(c - 1)^2(1 + m)} P_2 \ge 0.$$
  Thus $S \succeq 0$ and $G_1 = v_0 v_0^T$ attains $\rho^2$.
- *Piece 3:* When $c < 2$, $P_1 < 0$, and $P_2 < 0$, observe first that $P_1 < 0$ implies $\lambda > \frac{(4-c)(1+m)}{2+(4-c)m} > 1$ (since $2 - c > 0$), so $\lambda - 1 > 0$ and $t_A > 0$. By the exact algebraic identity
  $$\lambda(c + 2 + 4m) - 4(1 + m) = (-P_1) + c(1 + m)(\lambda - 1) > 0,$$
  the denominator of $\rho_*^2$ and $t_C$ is strictly positive; similarly, $(4-c)(1+(2-c)m) - (2-c)(2+(4-c)m) = c > 0$ gives $\lambda > \frac{(4-c)(1+m)}{2+(4-c)m} > \frac{(2-c)(1+m)}{1+(2-c)m}$, so the numerator factor $\lambda(1+(2-c)m) - (2-c)(1+m)$ is also strictly positive. Hence $\rho_*^2 > 0$ and $t_C > 0$. Now compute every entry of $S = \rho_*^2 M_z - M_{z^+} - t_A M_A - t_C M_C$:
  $$S_{33} = \frac{t_C}{c}, \qquad S_{13} = -\frac{t_C}{2}, \qquad S_{23} = \frac{t_A}{2},$$
  so the rank-1 matrix $\frac{t_C}{c} w w^T$ with $w = [-c/2, \frac{c t_A}{2 t_C}, 1]^T$ matches row 3 and column 3 of $S$ identically. Subtracting $\frac{t_C}{c} w w^T$ from $S$ leaves the upper-left $2\times 2$ entries:
  - $(2,2)$ entry: $-\lambda^2 + t_A(1+m) - \frac{c t_A^2}{4 t_C} = 0$ identically upon substituting $t_A$ and $t_C$;
  - $(1,2)$ entry: $-\lambda(1-\lambda) - \frac{t_A}{2} + \frac{c t_A}{4} = \lambda(\lambda - 1) - \frac{2-c}{4} t_A = 0$ identically;
  - $(1,1)$ entry: $\rho_*^2 - (1-\lambda)^2 - \frac{c t_C}{4} = 0$ identically upon substituting $\rho_*^2$ and $t_C$.
  Therefore $S = \frac{t_C}{c} w w^T \succeq 0$ identically! Solving the nonsingular $2\times 2$ linear system $\mathrm{tr}(M_A N Y N^T) = 0$, $\mathrm{tr}(M_C N Y N^T) = 0$ with $Y_{11} = 1$ (which enforces $\mathrm{tr}(M_z N Y N^T) = 1$) produces $Y \succ 0$ on Piece 3 (with $\det Y > 0 \iff P_1 < 0$ and $P_2 < 0$), hence $G = N Y N^T \succeq 0$ attains $\mathrm{tr}(M_{z^+} G) = \rho_*^2$ identically.

**(2) Optimal Relaxation at $c = 1$:** Substituting $c = 1, m = \kappa$ into Piece 3 gives
$$\rho_*^2(\kappa, 1, \lambda) = \frac{4(1 + \kappa)(\lambda - 1)^3}{(3 + 4\kappa)\lambda - 4(1 + \kappa)}.$$
Differentiating with respect to $\lambda$ gives numerator proportional to $3[(3+4\kappa)\lambda - 4(1+\kappa)] - (3+4\kappa)(\lambda - 1) = 2(3+4\kappa)\lambda - (9+8\kappa) = 0$, whose unique root is $\lambda^*(\kappa) = \frac{9+8\kappa}{6+8\kappa} \in (\lambda_{\mathrm{crit}}(\kappa), \frac{3}{2})$. At $\lambda = \lambda^*(\kappa)$, the denominator evaluates identically to $(3+4\kappa)\frac{9+8\kappa}{2(3+4\kappa)} - 4(1+\kappa) = \frac{1}{2}$ independent of $\kappa$, yielding
$$\rho_*^2(\kappa, 1, \lambda^*(\kappa)) = 8(1+\kappa)\left(\frac{3}{6+8\kappa}\right)^3 = \frac{27(1+\kappa)}{(3+4\kappa)^3}.$$
The strict improvement over $\rho_{\mathrm{crit}}^2 = \frac{4}{(2+3\kappa)^2}$ follows from the polynomial identity
$$4(3+4\kappa)^3 - 27(1+\kappa)(2+3\kappa)^2 = 9\kappa^2 + 13\kappa^3 > 0 \qquad (\forall\, \kappa > 0).$$

**(3) Universal Lower Bound:** Consider the two 1D scalar linear operator pairs $(A, C) = (\mu I, 0)$ and $(A, C) = (\mu I, L_C I)$, both valid in $\mathcal{M}_\mu \times \mathcal{C}_{1/L_C}$. They yield
$$\rho_*(\alpha, \lambda) \ge 1 - \frac{\lambda \alpha \mu}{1 + \alpha\mu}, \qquad \rho_*(\alpha, \lambda) \ge \frac{\lambda\alpha(\mu + L_C)}{1 + \alpha\mu} - 1.$$
Taking the convex combination with weights $\frac{\mu + L_C}{2\mu + L_C} > 0$ and $\frac{\mu}{2\mu + L_C} > 0$ cancels $\lambda$ identically:
$$\rho_*(\alpha, \lambda) \ge \frac{\mu + L_C}{2\mu + L_C}\left(1 - \frac{\lambda\alpha\mu}{1+\alpha\mu}\right) + \frac{\mu}{2\mu + L_C}\left(\frac{\lambda\alpha(\mu+L_C)}{1+\alpha\mu} - 1\right) = \frac{L_C}{2\mu + L_C} = \frac{1}{1 + 2\mu/L_C}.$$
Equality in the convex-combination bound forces both scalar witnesses to achieve $\rho_* = \frac{1}{1+2\kappa}$, in particular $1 - \frac{\lambda m}{1+m} = \frac{1}{1+2\kappa}$ (i.e., $\lambda = \frac{2(1+\kappa c)}{c(1+2\kappa)}$) and optimality of the $C = 0$ witness $v_0 = [1, \frac{1}{1+m}, 0]^T$. By Slater strong duality and dual attainment, any optimal dual slack $S(\rho_*^2, t_A, t_C) \succeq 0$ satisfies complementary slackness $S v_0 = 0$; the two independent linear equations $(S v_0)_2 = (S v_0)_3 = 0$ uniquely force the Piece 1 multipliers $(t_A, t_C) = (2\lambda\rho_*, \frac{2\lambda\rho_*}{1+m})$, whence $S \succeq 0$ requires $\det S_{\{2,3\}} = \frac{\lambda^2 \rho_* P_1}{c(1+m)} \ge 0$, i.e., $P_1 \ge 0$. Substituting $\lambda = \frac{2(1+\kappa c)}{c(1+2\kappa)}$ into $P_1 \ge 0$ reduces via $\frac{(4-c)(1+\kappa c)}{2+(4-c)\kappa c} - \frac{2(1+\kappa c)}{c(1+2\kappa)} = \frac{-(1+\kappa c)(c-2)^2}{c(1+2\kappa)(2+(4-c)\kappa c)} \le 0$ to $(c - 2)^2 = 0$, hence uniquely $c = 2$ ($\alpha = 2/L_C$) and $\lambda = 1$. $\square$

**Benchmarks vs. Prior Art:**
- At $(m, c, \lambda) = (1, 1, 7/5)$, Theorem 1 gives $\rho_*^2 = \frac{64}{225} = (\frac{8}{15})^2 \approx 0.28444$, strictly beating Lee–Yi–Ryu (*SIOPT* 2025, Section 3.2.2) $\rho_{\mathrm{LYR}}^2 = 1 - \frac{2m\lambda(2-\lambda)}{2-\lambda+2m} = \frac{23}{65} \approx 0.35385$. At optimal $\lambda^*(1) = \frac{17}{14}$, $\rho_*^2 = \frac{54}{343} \approx 0.15743 < \frac{4}{25} = 0.16 = \rho_{\mathrm{crit}}^2$.
- At $(m, c, \lambda) = (1, 1, 6/5)$ (inside Guo's validity region $\alpha < 2\beta_C(2-\lambda)/\lambda = 4/3$), Guo (*Optimization* 2021, Theorem 3.1) gives $\rho_{\mathrm{Guo}}^2 = \frac{16}{25} = 0.64$, whereas Theorem 1 gives $\rho_*^2 = \frac{4}{25} = 0.16$.

---

## 3. Theorem 2: The Davis–Yin 1D-Exact Phase Across All Six Orientations

Mirroring the six regular-pair orientations of Davis and Yin (`arXiv:1504.01032`, Theorem D.6), consider the six parameter regimes over the sector classes $\mathcal{S}_{\mu, L}$ (normalized $\alpha = 1$, $0 < m < 1$, $0 < L_C < 4$, $0 < \lambda \le 2 - L_C/2$):

| Case | Operator Assumptions $(\mu_A, L_A; \mu_B, L_B; \mu_C, L_C)$ | Certified 1D Branch Rate $\rho_{\mathrm{1D}}$ | 1D Witness $v_0 = [x_B, u_B, x_A, w_C]^T$ |
|---|---|---|---|
| **2A** | $(m, L;\ 0, \infty;\ 0, L_C)$ | $1 - \lambda + \frac{\lambda}{1+m}$ | $[1,\ 0,\ \frac{1}{1+m},\ 0]^T$ |
| **2A$'$** | $(0, \infty;\ m, L;\ 0, L_C)$ | $1 - \lambda + \frac{\lambda}{1+m}$ | $[\frac{1}{1+m},\ \frac{m}{1+m},\ \frac{1-m}{1+m},\ 0]^T$ |
| **2B** | $(0, L;\ m, \infty;\ 0, L_C)$ | $1 - \lambda + \frac{\lambda}{1+m}$ | $[\frac{1}{1+m},\ \frac{m}{1+m},\ \frac{1-m}{1+m},\ 0]^T$ |
| **2B$'$** | $(m, \infty;\ 0, L;\ 0, L_C)$ | $1 - \lambda + \frac{\lambda}{1+m}$ | $[1,\ 0,\ \frac{1}{1+m},\ 0]^T$ |
| **2C** | $(0, L;\ 0, \infty;\ m, L_C)$ | $1 - \lambda m$ | $[1,\ 0,\ 1-m,\ m]^T$ |
| **2C$'$** | $(0, \infty;\ 0, L;\ m, L_C)$ | $1 - \lambda m$ | $[1,\ 0,\ 1-m,\ m]^T$ |

Define the exact rational critical thresholds:
$$L_{\mathrm{crit}}^{\text{2A, 2A}'}(m, L_C, \lambda) = \frac{L_C \lambda (m^3 + 2m^2 + 2m) - 2 L_C(m^3 + 2m^2 + 2m + 1) - 4\lambda(m + 1) + 8(m + 1)}{m\big(L_C \lambda m - 2 L_C(m + 1) - 4\lambda(m + 1) + 8(m + 1)\big)},$$
$$L_{\mathrm{crit}}^{\text{2B, 2B}'}(m, L_C, \lambda) = \frac{-2(m - 1)\big(L_C \lambda m - L_C(m + 1) - 4\lambda m - 2\lambda + 4(m + 1)\big)}{m\big(L_C \lambda m - 2 L_C(m + 1) - 4\lambda(m + 1) + 8(m + 1)\big)},$$
$$L_{\mathrm{crit}}^{\text{2C, 2C}'}(m, L_C, \lambda) = \frac{-2(m - 1)\big(L_C \lambda m - L_C + \lambda m^2 - 2\lambda - 3m + 4\big)}{m\big(L_C \lambda m - 2 L_C + \lambda m^2 - 4\lambda - 4m + 8\big)}.$$

**Theorem 2 (Sharp 1D-Exact Phase Transition for All Six DYS Orientations).**
In each of the six orientations above (with operators in the sector classes $\mathcal{S}_{\mu_X, L_X}$, $0 < m < 1$, $\rho_{\mathrm{1D}} > 0$, the denominator of $L_{\mathrm{crit}}$ strictly positive, and $L_{\mathrm{crit}} > m$):
1. *(Sufficiency — Exact 1D Contraction for $L \le L_{\mathrm{crit}}$)* For every $L \in (m, L_{\mathrm{crit}}]$ (in 2A, 2A$'$) or $L \in (0, L_{\mathrm{crit}}]$ (in 2B, 2B$'$, 2C, 2C$'$), the exact tight DYS contraction factor in any Hilbert space is $\rho_* = \rho_{\mathrm{1D}}$, certified by the unique $4\times 4$ OSPEP dual multipliers $(t_A, t_B, t_C) > 0$ solving $S v_0 = 0$:
   - **2A:** $t_A = \frac{2 L \lambda \rho}{L - m}$, $t_B = \frac{2\lambda(1-m)\rho}{1+m}$, $t_C = \frac{2\lambda\rho}{1+m}$;
   - **2A$'$:** $t_A = \frac{2\lambda(1+m)\rho}{1-m}$, $t_B = \frac{2 L \lambda \rho}{L - m}$, $t_C = 2\lambda(1+m)\rho$;
   - **2B:** $t_A = \frac{2\lambda(1+m)\rho}{1-m}$, $t_B = 2\lambda\rho$, $t_C = 2\lambda(1+m)\rho$;
   - **2B$'$:** $t_A = 2\lambda\rho$, $t_B = \frac{2\lambda(1-m)\rho}{1+m}$, $t_C = \frac{2\lambda\rho}{1+m}$;
   - **2C & 2C$'$:** $t_A = \frac{2\lambda\rho}{1-m}$, $t_B = 2\lambda(1-m)\rho$, $t_C = \frac{2 L_C \lambda \rho}{L_C - m}$.
   For $L < L_{\mathrm{crit}}$, $S \succeq 0$ has exact rank $3$ ($\ker(S) = \mathrm{span}(v_0)$); at the exact phase boundary $L = L_{\mathrm{crit}}$, the third $LDL^T$ pivot vanishes identically and $\mathrm{rank}(S)$ drops sharply to $2$.
2. *(Necessity — Strict 2D Transition Past $L_{\mathrm{crit}}$)* For every $L > L_{\mathrm{crit}}$, the unique dual candidate $S$ satisfying $S v_0 = 0$ fails PSDness, and $\rho_* > \rho_{\mathrm{1D}}$ strictly in every Hilbert space with $\dim \mathcal{H} \ge 2$. Concretely, in Case 2B at $(m_B, L_C, \lambda) = (\frac{1}{5}, 1, 1)$ where $L_{\mathrm{crit}} = \frac{40}{13}$ and $\rho_{\mathrm{1D}} = \frac{5}{6}$, taking $L_A = 4 > \frac{40}{13}$ with the explicit 2D conformal linear operators $w_A = \frac{4(-1/10)}{1+1/100}(-\frac{1}{10}, 1) = (\frac{4}{101}, -\frac{40}{101}) \in \partial \mathcal{S}_{0,4}$, $w_B = (\frac{1}{5}, \frac{3}{5}) \in \partial \mathcal{S}_{1/5,\infty}$, $z_C = (0, 0) \in \partial \mathcal{S}_{0,1}$ yields an exact rational rank-2 primal Gram matrix with $\mathrm{tr}(M_{z^+} G) = \frac{157}{225} = \frac{25}{36} + \frac{1}{300} > \rho_{\mathrm{1D}}^2$.

> **Scope Remark:** Theorem 2 characterizes the exact optimality region of the specific 1D scalar branch $\rho_{\mathrm{1D}}$ under the stated parameter restrictions ($0 < m < 1$, positive $L_{\mathrm{crit}}$ denominator, $L \le L_{\mathrm{crit}}$) and the finite-$L$ sector class $\mathcal{S}_{\mu, L}$ (stricter than the $L$-Lipschitz class of Davis–Yin Theorem D.6 for general non-gradient monotone operators). Outside the certified regime (e.g., when $L > L_{\mathrm{crit}}$), a different 1D scalar branch can already dominate $\rho_{\mathrm{1D}}$: for example, in Case 2A at $(m, L_C, \lambda, L) = (\frac{1}{2}, 1, 1, 4)$ ($L_{\mathrm{crit}}^{\mathrm{2A}}(\frac{1}{2}, 1, 1) = \frac{19}{14} < 4$), the table branch gives $\rho_{\mathrm{1D}} = \frac{2}{3}$, whereas the admissible scalar triple $A = 4I, B = N_{\{0\}}, C = 0$ already gives $\frac{4}{5} > \frac{2}{3}$.

*Proof.*
For each orientation, $v_0$ is a feasible 1D primal witness ($\mathrm{tr}(M_z v_0 v_0^T) = 1$, $\mathrm{tr}(M_X v_0 v_0^T) = 0$ for $X \in \{A, B, C\}$, and $\mathrm{tr}(M_{z^+} v_0 v_0^T) = \rho_{\mathrm{1D}}^2$). Complementary slackness $S v_0 = 0$ imposes three linearly independent equations on $(t_A, t_B, t_C)$ (nonsingular for $0 < m < 1$, $L > m$, $L_C > m$), uniquely determining the rational formulas above. Reducing $S$ to a $3\times 3$ complement of $\mathrm{span}(v_0)$, exact symbolic $LDL^T$ factorization yields two strictly positive pivots plus a third pivot proportional to $L_{\mathrm{crit}} - L$ (multiplied by a positive denominator factor). Thus $S \succeq 0 \iff L \le L_{\mathrm{crit}}$, with exact rank drop $3 \to 2$ at $L = L_{\mathrm{crit}}$.

To prove strict necessity for **every** $L > L_{\mathrm{crit}}$: suppose for contradiction that $\mathrm{val}(\text{P}) = \rho_{\mathrm{1D}}^2$. By Lemma 0(1), Slater's condition guarantees strong duality and **dual attainment**, so there exists a feasible dual tuple $(t_A, t_B, t_C) \ge 0$ with $S(\rho_{\mathrm{1D}}^2, t_A, t_B, t_C) \succeq 0$. Since $G_0 = v_0 v_0^T$ is primal feasible with objective $\rho_{\mathrm{1D}}^2$, complementary slackness gives $v_0^T S v_0 = 0$, hence $S v_0 = 0$ because $S \succeq 0$. Uniqueness of the solution to $S v_0 = 0$ forces $S$ to coincide with the unique dual candidate above, contradicting $S \succeq 0$ because its third $LDL^T$ pivot is strictly negative for $L > L_{\mathrm{crit}}$. Thus $\mathrm{val}(\text{P}) > \rho_{\mathrm{1D}}^2$ strictly. Because `(P)` has only $4$ linear constraints, the Pataki–Barvinok rank bound ($\frac{r(r+1)}{2} \le 4 \implies r \le 2$) guarantees an extreme optimal Gram matrix $G^*$ of rank $\le 2$ (when attained; and even in general, feasible rank-$\le 2$ Gram matrices achieve values arbitrarily close to $\mathrm{val}(\text{P}) > \rho_{\mathrm{1D}}^2$), proving $\rho_* > \rho_{\mathrm{1D}}$ strictly in every Hilbert space with $\dim \mathcal{H} \ge 2$. (All 30 interior certificates, 30 sharp boundary rank-2 certificates, 30 past-$L_{\mathrm{crit}}$ negative controls, and the explicit rational 2D refutation $\frac{157}{225} > \frac{25}{36}$ are verified in `verify.py`.) $\square$

**Comparison vs. Yi–Ryu (*Optimization* 2025/2026, Theorem 2):** In Case 2A at $(\mu_A, L_A, L_C, \lambda) = (\frac{1}{10}, 1, 1, 1)$, we have $L_{\mathrm{crit}} = \frac{2179}{230} > 1$, so Theorem 2 gives the exact rate $\rho_*^2 = (\frac{10}{11})^2 = \frac{100}{121} \approx 0.82645$. Yi–Ryu Theorem 2 yields $\theta = \frac{2}{3}$, $\nu_f = \frac{20}{121}$, $\nu_g = 0$, hence $\rho_{\mathrm{YR}}^2 = \frac{1}{3} + \sqrt{(\frac{2}{3} - \frac{20}{121})\frac{2}{3}} \approx 0.91142 > \frac{100}{121}$ (certified rationally via $(\frac{100}{121} - \frac{1}{3})^2 < (\frac{2}{3} - \frac{20}{121})\frac{2}{3}$).

---

## 4. Theorem 3: Universal Exact Minimax Duality and Closed-Form Dual Certificate for Centered DYS

Suppose $C \in \mathcal{S}_{\mu_C, L_C}$ satisfies the **centering condition** (in normalized $\alpha = 1$ coordinates; dimensionally $\frac{\alpha(\mu_C + L_C)}{2} = 2 - \lambda$):
$$\frac{\mu_C + L_C}{2} = 2 - \lambda, \qquad d := \frac{L_C - \mu_C}{2} \in (0, 2 - \lambda], \qquad \lambda \in (0, 2).$$
Let $0 \le \mu_A < L_A \le \infty$ and $0 \le \mu_B < L_B \le \infty$, and define the resolvent endpoints
$$a_A := \frac{1}{1 + L_A},\quad b_A := \frac{1}{1 + \mu_A}, \qquad a_B := \frac{1}{1 + L_B},\quad b_B := \frac{1}{1 + \mu_B}$$
(with $1/\infty := 0$). For every $r > 0$, define
$$Q_A(z, r) := (1 - \lambda z)^2 + \frac{\lambda d}{r} z^2, \qquad Q_B(z, r) := (1 - \lambda z)^2 + \lambda d r z^2,$$
$$M_A(r) := \max\big\{Q_A(a_A, r),\ Q_A(b_A, r)\big\}, \qquad M_B(r) := \max\big\{Q_B(a_B, r),\ Q_B(b_B, r)\big\}.$$
Define the finite candidate set $\mathcal{R}_{\mathrm{cand}} \subset (0, \infty)$ (of cardinality at most $6$) consisting of:
- the up to $4$ corner balancing ratios $r_{z_A, z_B} := \frac{|1 - \lambda z_B|\, z_A}{|1 - \lambda z_A|\, z_B}$ for $(z_A, z_B) \in \{a_A, b_A\} \times \{a_B, b_B\}$ whenever $z_A, z_B > 0$ and $1 - \lambda z_A \neq 0, 1 - \lambda z_B \neq 0$,
- the $A$-interior crossover $r_A := \frac{\lambda d (b_A^2 - a_A^2)}{(1 - \lambda a_A)^2 - (1 - \lambda b_A)^2} = \frac{d}{1/C_A - \lambda}$ (when positive, where $C_A = \frac{a_A + b_A}{2}$), and
- the $B$-interior crossover $r_B := \frac{(1 - \lambda a_B)^2 - (1 - \lambda b_B)^2}{\lambda d (b_B^2 - a_B^2)} = \frac{1/C_B - \lambda}{d}$ (when positive, where $C_B = \frac{a_B + b_B}{2}$).

**Theorem 3 (Complete Exact Tight Contraction Factor for Centered DYS).**
Under the centering condition $\frac{\mu_C + L_C}{2} = 2 - \lambda$ with $d \in (0, 2 - \lambda]$, $0 \le \mu_A < L_A \le \infty$, $0 \le \mu_B < L_B \le \infty$, and $\dim \mathcal{H} \ge 2$:
1. *(Universal Exact Minimax Formula)* The exact worst-case squared contraction factor of centered DYS is
   $$\rho_*^2 = \inf_{r > 0} M_A(r)\, M_B(r) = \min_{r \in \mathcal{R}_{\mathrm{cand}} \cup \{0^+, \infty\}} M_A(r)\, M_B(r).$$
   In particular, for the complete specialization $(\mu_A, L_A, \mu_B, L_B, \lambda) = (0, L, \mu, \infty, 1)$ with $L > 0$, $\mu \ge 0$, $d \in (0, 1]$, the three candidate points $r_A = \frac{(L+2)d}{L}$, $r_B = \frac{1+2\mu}{d}$, and $r_{a_A, b_B} = \frac{\mu}{L}$ cover the entire parameter space (with agreement on every boundary tie) in three exhaustive closed-form branches:
   $$\rho_*^2 = \begin{cases}
     \dfrac{L^2(1 + 2\mu) + d^2}{(1 + L)^2(1 + 2\mu)}, & \text{if } r_B \ge \max(r_A, r_{a_A, b_B}) \iff L(1 + 2\mu) \ge \max\{(L + 2)d^2,\, \mu d\} \quad (r_* = r_B), \\[8pt]
     \dfrac{\mu^2 L + (L + 2)d^2}{(L + 2)(1 + \mu)^2}, & \text{if } r_A \ge \max(r_B, r_{a_A, b_B}) \iff (L + 2)d^2 \ge \max\{L(1 + 2\mu),\, \mu d\} \quad (r_* = r_A), \\[8pt]
     \left(\dfrac{L\mu + d}{(1 + L)(1 + \mu)}\right)^2, & \text{if } r_{a_A, b_B} > \max(r_A, r_B) \iff \mu d > \max\{L(1 + 2\mu),\, (L + 2)d^2\} \quad (r_* = r_{a_A, b_B}).
   \end{cases}$$
   *(For instance, at $(L, \mu, d) = (\frac{1}{2}, \frac{1}{2}, \frac{3}{4})$ we have $r_A = \frac{15}{4} > r_B = \frac{8}{3} > r_{a_A, b_B} = 1$, placing it in the second branch with $\rho_*^2 = \frac{49}{180} > \frac{1}{4}$, where $A = 0, B = \frac{1}{2}I, C = \frac{1}{4}I$ already achieves $\frac{1}{4} > \frac{17}{72}$; on the tie $(L, \mu, d) = (\frac{1}{4}, \frac{9}{4}, 1)$ we have $r_A = r_{a_A, b_B} = 9 > r_B = \frac{11}{2}$, where both the second and third branch formulas evaluate identically to $\rho_*^2 = \frac{25}{169}$; and at $(L, \mu, d) = (\frac{1}{10}, 10, 1)$ we have $r_{a_A, b_B} = 100 > r_B = r_A = 21$, giving the third-branch corner rate $\frac{400}{14641}$.)*
2. *(Universal Closed-Form $4\times 4$ Sum-of-Squares OSPEP Dual Certificate)* For **every** $r > 0$, let $\tau_A(r) > 0$ and $\tau_B(r) > 0$ be the unique 2D S-lemma multipliers satisfying
   $$P_A(x_A, u_A) := M_A(r)\|x_A + u_A\|^2 - \|(1-\lambda)x_A + u_A\|^2 - \frac{\lambda d}{r}\|x_A\|^2 \ge \tau_A(r)\, M_A^{\mathrm{op}}(x_A, u_A),$$
   $$P_B(x_B, u_B) := M_B(r)\|x_B + u_B\|^2 - \|(1-\lambda)x_B + u_B\|^2 - \lambda d r \|x_B\|^2 \ge \tau_B(r)\, M_B^{\mathrm{op}}(x_B, u_B),$$
   where $M_X^{\mathrm{op}}(x, u) = \langle u - \mu_X x, x - u/L_X \rangle$. Then the completion-of-square pivot
   $$c_e(r) := M_A(r)\left(1 + \frac{\lambda r}{d}\right) - 1$$
   is **strictly positive for every $r > 0$**, and setting $\kappa_A(r) := \frac{M_A(r)\lambda r / d}{c_e(r)} > 0$ and
   $$t_A := \kappa_A(r)\, \tau_A(r) > 0, \qquad t_B := M_A(r)\, \tau_B(r) > 0, \qquad t_C := L_C M_A(r) \frac{\lambda r}{d} > 0$$
   produces an exact sum-of-squares $4\times 4$ OSPEP dual certificate $S(M_A(r) M_B(r), t_A, t_B, t_C) \succeq 0$ proving $\|\Delta z^+\|^2 \le M_A(r) M_B(r) \|\Delta z\|^2$ in any real Hilbert space $\mathcal{H}$. At $r = r_*$:
   - if neither crossover is active (**corner**), $S$ is a sum of $3$ squares, so $\mathrm{rank}(S) \le 3$ (generically rank $3$, dropping to rank $2$ when the three linear forms are linearly dependent, e.g., at $(\mu_A, L_A, \mu_B, L_B, \lambda, d) = (0, 1, 0, 1, 1, \frac{1}{2})$ where $r = 1 \in [\frac{2}{3}, \frac{3}{2}]$ selects both right endpoints and all three squares lie in $\mathrm{span}\{u_A, u_B\}$);
   - if exactly one of $r_A, r_B$ is active (**single interior edge**), $S$ is a sum of $2$ squares, so $\mathrm{rank}(S) \le 2$;
   - if $r_* = r_A = r_B$ (**double interior edge**), $S$ is a single nonzero square ($c_e > 0$), so $\mathrm{rank}(S) = 1$.
3. *(Strict Benchmark Improvement over Yi–Ryu Theorem 1 & Non-Centered Looseness)*
   - Yi and Ryu (*Optimization* 2025/2026, Theorem 1) evaluate $M_A(r) M_B(r)$ solely at $r = r_A$ ($\rho_f^2$) and $r = r_B$ ($\rho_g^2$). While all three values can coincide at degenerate corners (such as the rank-2 corner $(0, 1, 0, 1, 1, \frac{1}{2})$ where $\rho_*^2 = \rho_f^2 = \rho_g^2 = \frac{1}{4}$), at generic centered corners $\inf_{r > 0} M_A(r) M_B(r)$ strictly beats both: at $(\mu_A, L_A, \mu_B, L_B, \lambda, d) = (\frac{1}{5}, 3, \frac{1}{2}, 4, \frac{13}{10}, \frac{7}{20})$, the exact contraction factor is $\rho_*^2 = (\frac{2089}{4000})^2 = \frac{4363921}{16000000} \approx 0.272745$ (at $r_* = \frac{37}{27}$), strictly beating **both** $\rho_f^2 = \frac{397077}{1420000} \approx 0.279632$ and $\rho_g^2 = \frac{1170831}{4192000} \approx 0.279301$.
   - Off the centered hyperplane ($\frac{\mu_C + L_C}{2} \neq 2 - \lambda$), although off-center exactness can still occur in degenerate cases (e.g., $A = B = N_{\{0\}}$, $(\mu_C, L_C) = (0, \frac{1}{2})$, $\alpha = \lambda = 1$, where $T = I$ and the enclosing-disk minimax bound equals $1$), even $\inf_{r > 0} M_A(r) M_B(r)$ with enclosing radius $d = \max\{|2-\lambda-\mu_C|, |2-\lambda-L_C|\}$ is **not** universally exact and can be strictly loose: at Theorem 4's parameters $(0, 4, \frac{1}{2}, \infty, 0, 1, \lambda = 1)$ ($d = 1$), $\inf_{r > 0} M_A(r) M_B(r) = \frac{33}{50} = 0.66 > \frac{3+2\sqrt{2}}{9} \approx 0.647603 = \rho_*^2$.

*Proof.*
**(A) Universal Dual Certificate (Upper Bound $\rho_*^2 \le \inf_{r>0} M_A(r) M_B(r)$):**
Fix any $r > 0$. First observe why $c_e(r) > 0$ identically: completing the square in $z \in \mathbb{R}$,
$$Q_A(z, r) - \frac{1}{1 + \lambda r / d} = \left(\lambda^2 + \frac{\lambda d}{r}\right)\left(z - \frac{1}{\lambda + d/r}\right)^2 \ge 0.$$
Since $\mu_A < L_A$ implies $a_A < b_A$, at most one of $a_A, b_A$ can equal the unique vertex $\frac{1}{\lambda + d/r}$; hence $M_A(r) = \max\{Q_A(a_A, r), Q_A(b_A, r)\} > \frac{1}{1 + \lambda r/d}$ strictly, proving $c_e(r) = M_A(r)(1 + \frac{\lambda r}{d}) - 1 > 0$.

Second, for $X \in \{A, B\}$ with $c = \lambda d/r$ (for $A$) or $c = \lambda d r$ (for $B$), the univariate quadratic $Q_X(z) = (\lambda^2 + c)z^2 - 2\lambda z + 1$ is strictly convex on $[a_X, b_X]$, so $P_X(1, s) = (1+s)^2(M_X - Q_X(\frac{1}{1+s})) \ge 0$ on $s \in [\mu_X, L_X]$ with equality at the maximizing endpoint(s). Matching the tangent slope at the maximizing endpoint yields $\tau_X(r) > 0$ such that:
- if $Q_X(a_X) = Q_X(b_X) = M_X$, then $P_X - \tau_X M_X^{\mathrm{op}} \equiv 0$ identically (rank $0$);
- if $Q_X(a_X) > Q_X(b_X)$ (resp. $Q_X(b_X) > Q_X(a_X)$), then $P_X - \tau_X M_X^{\mathrm{op}}$ is a strictly positive rank-1 square $\gamma_X \|u_X - L_X x_X\|^2$ (resp. $\gamma_X \|u_X - \mu_X x_X\|^2$, or $\gamma_X \|x_X\|^2$ when $L_X = \infty$).

Third, write $v_B := \Delta z - \lambda \Delta x_B$, $e_C := \Delta w_C - (2 - \lambda)\Delta x_B$, and $w := \Delta x_A + \Delta u_A = -v_B - e_C$, so $\Delta z^+ = v_B + \lambda \Delta x_A = -(w - \lambda \Delta x_A) - e_C$. Because $\mu_C = 2 - \lambda - d$ and $L_C = 2 - \lambda + d$, the $C$-inequality is **identically**
$$L_C\, M_C^{\mathrm{op}}(\Delta x_B, \Delta w_C) = d^2 \|\Delta x_B\|^2 - \|e_C\|^2 \ge 0.$$
Multiplying $P_B \ge \tau_B M_B^{\mathrm{op}}$ by $M_A(r)$ and adding $t_C M_C^{\mathrm{op}} = M_A(r)\frac{\lambda r}{d}(d^2 \|\Delta x_B\|^2 - \|e_C\|^2)$ cancels $M_A(r)\lambda d r \|\Delta x_B\|^2$ identically:
$$M_A(r) M_B(r) \|\Delta z\|^2 - t_B M_B^{\mathrm{op}} - t_C M_C^{\mathrm{op}} = M_A(r)\|v_B\|^2 + M_A(r)\frac{\lambda r}{d}\|e_C\|^2 + M_A(r)\big(P_B - \tau_B M_B^{\mathrm{op}}\big).$$
Now substitute $v_B = -w - e_C$ and $\Delta z^+ = -(w - \lambda \Delta x_A) - e_C$ and **complete the square in $e_C$**:
$$M_A\|v_B\|^2 + M_A \frac{\lambda r}{d}\|e_C\|^2 - \|\Delta z^+\|^2 = c_e \left\|e_C + \frac{(M_A - 1)w + \lambda \Delta x_A}{c_e}\right\|^2 + \frac{M_A \frac{\lambda r}{d}}{c_e}\Big(M_A\|w\|^2 - \|w - \lambda \Delta x_A\|^2 - \frac{\lambda d}{r}\|\Delta x_A\|^2\Big).$$
*(Algebraic verification of the residual in $(w, \Delta x_A)$: multiplying by $c_e = M_A(1 + \frac{\lambda r}{d}) - 1$, the $\|w\|^2$ coefficient is $c_e(M_A - 1) - (M_A - 1)^2 = (M_A - 1) M_A \frac{\lambda r}{d}$; the $\langle w, \Delta x_A \rangle$ coefficient is $2\lambda c_e - 2\lambda(M_A - 1) = 2\lambda M_A \frac{\lambda r}{d}$; and the $\|\Delta x_A\|^2$ coefficient is $-\lambda^2(c_e + 1) = -\lambda^2 M_A(1 + \frac{\lambda r}{d}) = M_A\frac{\lambda r}{d}(-\lambda^2 - \frac{\lambda d}{r})$.)*
Recognizing the parenthesized factor as $P_A(\Delta x_A, \Delta u_A)$ and substituting $t_A = \kappa_A \tau_A$ yields the exact global Hilbert-space sum-of-squares identity
$$M_A(r) M_B(r)\|\Delta z\|^2 - \|\Delta z^+\|^2 - t_A M_A^{\mathrm{op}} - t_B M_B^{\mathrm{op}} - t_C M_C^{\mathrm{op}}$$
$$= c_e \left\|e_C + \frac{(M_A - 1)w + \lambda \Delta x_A}{c_e}\right\|^2 + \kappa_A\big(P_A - \tau_A M_A^{\mathrm{op}}\big) + M_A(r)\big(P_B - \tau_B M_B^{\mathrm{op}}\big) \ge 0.$$
Counting the number of nonzero squares immediately gives the dual rank upper bounds ($\le 3$, $\le 2$, and $1$ when $r_* = r_A = r_B$, since $c_e > 0$ guarantees the first square is nonzero; linear dependence of the three forms can reduce a corner from rank $3$ to rank $2$, as at $(0, 1, 0, 1, 1, \frac{1}{2})$ where all three squares lie in $\mathrm{span}\{u_A, u_B\}$).

**(B) Universal Primal Lower Bound ($\rho_*^2 \ge \inf_{r>0} M_A(r) M_B(r)$):**
Identify $\mathbb{R}^2 \cong \mathbb{C}$ and restrict to conformal linear operators with complex resolvent eigenvalues $z_A \in \partial D_A$ (the circle with diameter $[a_A, b_A]$), $z_B \in \partial D_B$ (diameter $[a_B, b_B]$), and $z_C \in \partial D_C$ (the circle $|z_C - (2 - \lambda)| = d$). These lie identically in $\mathcal{S}_{\mu_X, L_X}$. For $z = 1$,
$$z^+ = (1 - \lambda z_A)(1 - \lambda z_B) + \lambda\big((2 - \lambda) - z_C\big) z_A z_B.$$
Choosing the phase of $(2 - \lambda) - z_C = d e^{i\phi}$ to align with $(1 - \lambda z_A)(1 - \lambda z_B)/(z_A z_B)$ yields
$$|z^+| = |1 - \lambda z_A|\,|1 - \lambda z_B| + \lambda d |z_A|\,|z_B|.$$
Parameterizing $z_X = C_X + R_X e^{i\theta_X}$ ($C_X = \frac{a_X + b_X}{2}$, $R_X = \frac{b_X - a_X}{2}$), both $|z_X|^2 = C_X^2 + R_X^2 + 2 C_X R_X \cos\theta_X$ and $|1 - \lambda z_X|^2 = 1 - 2\lambda C_X + \lambda^2(C_X^2 + R_X^2) + 2 R_X(\lambda^2 C_X - \lambda)\cos\theta_X$ are affine in $\cos\theta_X \in [-1, 1]$. Therefore $(x_X, y_X) := (|1 - \lambda z_X|^2, |z_X|^2)$ traces the exact compact convex line segment $I_X = \mathrm{conv}\{((1 - \lambda a_X)^2, a_X^2), ((1 - \lambda b_X)^2, b_X^2)\} \subset \mathbb{R}_{\ge 0}^2$.
Because $(u, v) \mapsto \sqrt{uv}$ is jointly concave on $\mathbb{R}_{\ge 0}^2$, the function $h(x_A, y_A, x_B, y_B) := \sqrt{x_A x_B} + \lambda d \sqrt{y_A y_B}$ is continuous and jointly concave on $I_A \times I_B$. Applying $\sqrt{uv} = \inf_{s > 0} \frac{1}{2}(s u + v/s)$ and Sion's minimax theorem on the compact convex set $I_A \times I_B$,
$$\max_{I_A \times I_B} h = \inf_{s_1, s_2 > 0} \frac{1}{2}\left[\max_{I_A}(s_1 x_A + \lambda d s_2 y_A) + \max_{I_B}\!\left(\frac{x_B}{s_1} + \frac{\lambda d}{s_2} y_B\right)\right].$$
Setting $r := s_1 / s_2 > 0$ and minimizing over $s_1 > 0$ via AM–GM $\inf_{s_1 > 0} \frac{1}{2}(s_1 U + V/s_1) = \sqrt{UV}$ yields
$$\rho_*^2 \ge \max_{I_A \times I_B} h^2 = \inf_{r > 0} M_A(r) M_B(r).$$
Combining (A) and (B) proves $\rho_*^2 = \inf_{r > 0} M_A(r) M_B(r)$. Since $M_A(r) M_B(r)$ is piecewise of the form $Q_A(z_A, r) Q_B(z_B, r) = \text{const} + \alpha r + \beta/r$ with switching points at $r_A$ and $r_B$ and interior stationary points at $r_{z_A, z_B}$, the infimum is achieved on $\mathcal{R}_{\mathrm{cand}} \cup \{0^+, \infty\}$.

**(C) Comparison & Sharpness:** Direct rational evaluation at $(\frac{1}{5}, 3, \frac{1}{2}, 4, \frac{13}{10}, \frac{7}{20})$ gives $r_A = \frac{91}{142}$, $r_B = \frac{262}{91}$, $r_{a_A, a_B} = \frac{37}{27} \in (r_A, r_B)$, yielding $\rho_*^2 = \frac{4363921}{16000000} < \min\{\frac{397077}{1420000}, \frac{1170831}{4192000}\}$. At $(0, 4, \frac{1}{2}, \infty, 0, 1, \lambda = 1)$ with $d = 1$, $M_A(r) M_B(r)$ decreases on $(0, 2]$ to $\frac{33}{50}$ at $r = r_B = 2$ and increases on $[2, \infty)$, so $\inf_{r > 0} M_A(r) M_B(r) = \frac{33}{50}$, whereas $(\frac{33}{50} - \frac{1}{3})^2 = \frac{2401}{22500} > \frac{8}{81} = (\frac{2\sqrt{2}}{9})^2$. $\square$

---

## 5. Theorem 4: Exact $\mathbb{Q}(\sqrt{2})$ Non-Centered 2D Benchmark

Consider the non-centered Case 2B instance $(\mu_A, L_A, \mu_B, L_B, \mu_C, L_C, \alpha, \lambda) = (0, 4, \frac{1}{2}, \infty, 0, 1, 1, 1)$. Here $L_A = 4 > \frac{4}{7} = L_{\mathrm{crit}}^{\mathrm{2B}}(\frac{1}{2}, 1, 1)$ (so the 1D phase of Theorem 2 has ended) and $\frac{\mu_C + L_C}{2} = \frac{1}{2} \neq 1 = 2 - \lambda$ (non-centered).

**Theorem 4 (Exact $\mathbb{Q}(\sqrt{2})$ Contraction Factor and Strict Separation from DRS).**
At $(\mu_A, L_A, \mu_B, L_B, \mu_C, L_C, \alpha, \lambda) = (0, 4, \frac{1}{2}, \infty, 0, 1, 1, 1)$ with $\dim \mathcal{H} \ge 2$, the exact tight DYS contraction factor is
$$\rho_* = \frac{1 + \sqrt{2}}{3} \approx 0.8047378541, \qquad \rho_*^2 = \frac{3 + 2\sqrt{2}}{9} \approx 0.6476030139,$$
which strictly exceeds the pure Douglas–Rachford contraction factor ($C = 0$) at the same $(A, B)$ parameters, $\rho_{\mathrm{DRS}} = \frac{4}{5} = 0.8$ ($\rho_{\mathrm{DRS}}^2 = \frac{16}{25} = 0.64$).

*Proof.*
Working in the exact quadratic number field $\mathbb{Q}(\sqrt{2})$, set
$$r^2 = \frac{3 + 2\sqrt{2}}{9}, \qquad t_A = 1 + \frac{\sqrt{2}}{2} > 0, \qquad t_B = \frac{2 + \sqrt{2}}{3} > 0, \qquad t_C = 2 + \sqrt{2} > 0.$$
Direct exact arithmetic in $\mathbb{Q}(\sqrt{2})$ on $S = r^2 M_z - M_{z^+} - t_A M_A - t_B M_B - t_C M_C \in \mathbb{S}^4(\mathbb{Q}(\sqrt{2}))$ verifies:
1. All sixteen $3\times 3$ minors of $S$ vanish identically in $\mathbb{Q}(\sqrt{2})$, so $\mathrm{rank}(S) \le 2$.
2. The $2\times 2$ principal block $S_{\{2,3\}}$ satisfies $S_{33} > 0$ and $\det S_{\{2,3\}} > 0$ in $\mathbb{Q}(\sqrt{2})$; hence $S \succeq 0$ with exact rank $2$, certifying the global upper bound $\rho_*^2 \le \frac{3+2\sqrt{2}}{9}$.
3. Forming the exact $4\times 2$ nullspace basis $N = \begin{bmatrix} I_2 \\ -S_{\{2,3\}}^{-1} S_{\{2,3\},\{0,1\}} \end{bmatrix}$ ($S N = 0$ identically) and solving the nonsingular $3\times 3$ linear system $\mathrm{tr}(M_z N Y N^T) = 1$, $\mathrm{tr}(M_A N Y N^T) = \mathrm{tr}(M_B N Y N^T) = 0$ for symmetric $Y \in \mathbb{S}^2(\mathbb{Q}(\sqrt{2}))$ yields $Y_{00} > 0$ and $\det Y > 0$ in $\mathbb{Q}(\sqrt{2})$, with $\mathrm{tr}(M_C N Y N^T) = 0$ and $\mathrm{tr}(M_{z^+} N Y N^T) = r^2$ identically. Thus $G = N Y N^T \succeq 0$ (rank 2) proves $\rho_*^2 \ge \frac{3+2\sqrt{2}}{9}$.
4. For pure DRS ($C = 0$) at $(L_A, \mu_B, \lambda) = (4, \frac{1}{2}, 1)$, the $3\times 3$ dual matrix $S_{\mathrm{DRS}} = \frac{16}{25} M_z - M_{z^+} - \frac{8}{5} M_A - \frac{24}{25} M_B$ is verified PSD by exact rational $LDL^T$, proving $\rho_{\mathrm{DRS}} = \frac{4}{5}$, and $\frac{3 + 2\sqrt{2}}{9} - \frac{16}{25} = \frac{50\sqrt{2} - 69}{225} > 0$ because $(50\sqrt{2})^2 = 5000 > 4761 = 69^2$. $\square$

---

## 6. Theorem 5: The $S_6$ Galois Non-Solvability Obstruction

Moving $L_A$ by a single integer from $4$ (Theorem 4) to $3$ yields the rational Case 2B parameter point
$$(\mu_A, L_A, \mu_B, L_B, \mu_C, L_C, \alpha, \lambda) = \left(0,\ 3,\ \frac{1}{2},\ \infty,\ 0,\ 1,\ 1,\ 1\right).$$
Notice that $L_A = 3 > \frac{4}{7} = L_{\mathrm{crit}}^{\mathrm{2B}}(\frac{1}{2}, 1, 1)$, so we lie strictly in the 2D rank-2 regime. Define the primitive degree-$6$ integer polynomial
$$f_6(a) := 84272400\,a^6 - 452035890\,a^5 + 681219639\,a^4 - 437922320\,a^3 + 126215586\,a^2 - 13529430\,a + 203391.$$

**Theorem 5 ($S_6$ Galois Non-Solvability of Tight DYS Contraction Factors).**
At $(\mu_A, L_A, \mu_B, L_B, \mu_C, L_C, \alpha, \lambda) = (0, 3, \frac{1}{2}, \infty, 0, 1, 1, 1)$ with $\dim \mathcal{H} \ge 2$:
1. *(Exact Minimal Polynomial & Unique Root)* The exact tight squared contraction factor $\rho_*^2$ is the **unique real root** $r^* \in (\frac{5766}{10000}, \frac{5767}{10000})$ of $f_6(a) = 0$:
   $$r^* \approx 0.576667831318339, \qquad \rho_* = \sqrt{r^*} \approx 0.759386483497263 > \frac{5}{2\sqrt{11}} \approx 0.753778361444409 = \rho_{\mathrm{DRS}},$$
   where $\rho_{\mathrm{DRS}}^2 = \frac{25}{44}$ is the exact pure Douglas–Rachford contraction factor ($C = 0$) at $(L_A, \mu_B, \lambda) = (3, \frac{1}{2}, 1)$ (Ryu, Taylor, Bergeling, and Giselsson, `arXiv:1812.00146`, Corollary 4.2, certified in `verify.py` by the exact rank-1 DRS dual slack with multipliers $(t_A, t_B) = (\frac{5}{3}, \frac{10}{11})$ and matching rank-2 primal Gram matrix).
2. *(Exact Galois Group & Non-Solvability by Radicals)* The polynomial $f_6$ is irreducible over $\mathbb{Q}$ and its Galois group over $\mathbb{Q}$ is the full symmetric group of degree $6$:
   $$\mathrm{Gal}(f_6 / \mathbb{Q}) \cong S_6 \qquad (|\mathrm{Gal}(f_6 / \mathbb{Q})| = 720).$$
   Because $S_6$ is non-solvable (its derived subgroup $A_6$ is non-abelian simple), neither $\rho_*^2 = r^*$ nor $\rho_* = \sqrt{r^*}$ is expressible in radicals over $\mathbb{Q}$. In particular, no closed-form radical formula for the tight DYS contraction factor exists as a function of $(\mu_A, L_A, \mu_B, L_B, \mu_C, L_C, \alpha, \lambda)$.

*Proof.*
**(1) Derivation and Exact Primal–Dual Certification over $\mathbb{Q}[a]/(f_6(a))$:**
Let $a = \rho_*^2$ and consider the rank-2 boundary locus where all $3\times 3$ minors of $S(a, t_A, t_B, t_C) = a M_z - M_{z^+} - t_A M_A - t_B M_B - t_C M_C$ vanish. Eliminating $t_B$ and $t_C$ linearly from the $(0,1,2)$ and $(0,2,3)$ minor relations yields
$$t_C = \frac{3 t_A^2 - a(3 t_A^2 + 4 t_A)}{a(12 - 16 t_A) + 3 t_A^2}, \qquad t_B = \frac{3 t_A(2 t_A + 2 t_C - 3 t_A t_C)}{3 t_A^2 + 4 t_A + (12 - 16 t_A) t_C},$$
and reduces the remaining independent $3\times 3$ minor constraint to the quartic equation $F(a, t_A) = 0$, where
$$F(a, t_A) := (27 - 135 a) t_A^4 + (648 a^2 + 450 a - 126) t_A^3 + (-3078 a^2 + 120 a + 54) t_A^2 + (3736 a^2 - 360 a) t_A - 1344 a^2.$$
At the optimal minimum value of $a$ on the rank-2 spectrahedral boundary, the level curve $F(a, t_A) = 0$ has a vertical tangency $\partial F / \partial t_A = 0$, so $a$ is a root of the discriminant $\mathrm{Res}_{t_A}(F, \partial_{t_A} F)$, whose irreducible sextic factor is $f_6(a)$.

To certify **independently of the elimination derivation** that $r^*$ is the exact optimal value $\rho_*^2$ of the OSPEP SDP:
- *Root Isolation:* Exact rational evaluation gives $f_6(\frac{5766}{10000}) > 0$ and $f_6(\frac{5767}{10000}) < 0$. Expanding $f_6'(x)$ via exact centered-Taylor shift around $m = \frac{57665}{100000}$ with radius $w = \frac{5}{100000}$ certifies $f_6'(x) \in [-3083, -2929] < 0$ strictly for every $x \in [\frac{5766}{10000}, \frac{5767}{10000}]$. Therefore $f_6$ has a **unique** real root $r^*$ in $[\frac{5766}{10000}, \frac{5767}{10000}]$. Performing $100$ steps of exact rational bisection isolates $r^* \in [\underline{r}, \overline{r}]$ with $\overline{r} - \underline{r} < 10^{-30}$.
- *Dual Certificate in $\mathbb{K} := \mathbb{Q}[a]/(f_6(a))$:* Since $f_6$ is irreducible over $\mathbb{Q}$ (proved in Step 2 below), $\mathbb{K}$ is a field. In $\mathbb{K}[t_A]$, the Euclidean remainder sequence of $(F, \partial_{t_A} F)$ terminates at a linear polynomial $R_3(t_A)$ with $R_4 = 0$, uniquely determining $t_A \in \mathbb{K}$, and hence $t_C, t_B \in \mathbb{K}$ via the rational formulas above. Exact centered-Taylor interval evaluation on $[\underline{r}, \overline{r}]$ certifies $t_A(r^*) > 0$, $t_B(r^*) > 0$, $t_C(r^*) > 0$ (numerically $t_A \approx 1.68941$, $t_B \approx 0.98041$, $t_C \approx 2.58453$). In $\mathbb{S}^4(\mathbb{K})$, all sixteen $3\times 3$ minors of $S(a)$ vanish identically modulo $f_6(a)$, and interval evaluation certifies $S_{33}(r^*) > 0$ and $\det S_{\{2,3\}}(r^*) > 0$. Thus $S(r^*) \succeq 0$ with exact rank $2$, proving $\rho_*^2 \le r^*$.
- *Primal Certificate in $\mathbb{K}$:* Forming the exact $4\times 2$ nullspace basis $N(a) = \begin{bmatrix} I_2 \\ -S_{\{2,3\}}^{-1} S_{\{2,3\},\{0,1\}} \end{bmatrix}$ verifies $S(a) N(a) = 0$ identically in $\mathbb{K}^{4\times 2}$. Solving the nonsingular $3\times 3$ system $\mathrm{tr}(M_z N Y N^T) = 1$, $\mathrm{tr}(M_A N Y N^T) = \mathrm{tr}(M_B N Y N^T) = 0$ over $\mathbb{K}$ yields $Y(a) \in \mathbb{S}^2(\mathbb{K})$ satisfying $\mathrm{tr}(M_C N Y N^T) = 0$ and $\mathrm{tr}(M_{z^+} N Y N^T) = a$ identically in $\mathbb{K}$. Interval evaluation on $[\underline{r}, \overline{r}]$ certifies $Y_{00}(r^*) > 0$ and $\det Y(r^*) > 0$, so $G(r^*) = N(r^*) Y(r^*) N(r^*)^T \succeq 0$ (rank 2) proves $\rho_*^2 \ge r^*$.

By strong duality, $\rho_*^2 = r^*$ exactly. Moreover, $r^* > \frac{5766}{10000} > \frac{25}{44} = \left(\frac{5}{2\sqrt{11}}\right)^2 = \rho_{\mathrm{DRS}}^2$ (with $\rho_{\mathrm{DRS}}^2 = \frac{25}{44}$ independently certified by exact rank-1 dual slack $(t_A, t_B) = (\frac{5}{3}, \frac{10}{11})$ and matching rank-2 primal Gram matrix in `verify.py`).

**(2) Exact Dedekind Proof that $\mathrm{Gal}(f_6 / \mathbb{Q}) \cong S_6$:**
First, $\gcd(84272400, -452035890, \dots, 203391) = 1$, so $f_6 \in \mathbb{Z}[a]$ is primitive, with leading coefficient $c_6 = 84272400 = 2^4 \cdot 3^6 \cdot 5^2 \cdot 17^2 = 9180^2$ (so $11, 19, 167 \nmid c_6$). For each prime $p \in \{11, 19, 167\}$, exact polynomial arithmetic over $\mathbb{F}_p[a]$ verifies $\gcd(f_6, f_6') = 1$ in $\mathbb{F}_p[a]$ (so $p \nmid \mathrm{disc}(f_6)$, i.e., $p$ is unramified), together with the exact irreducible monic factorizations (each factor certified irreducible by Rabin's exact $\mathbb{F}_p$-irreducibility test):
- **$p = 11$ ($c_6 \equiv 3 \pmod{11}$):**
  $$f_6(a) \equiv 3\big(a^6 - 3a^5 + 4a^4 - 3a^2 + 3a + 4\big) \pmod{11} \qquad \text{— irreducible of degree } 6 \implies \text{cycle type } (6).$$
  Because $f_6$ is primitive, $11 \nmid c_6$, and $f_6 \bmod 11$ is irreducible of degree $6$, $f_6$ is **irreducible over $\mathbb{Q}$**, and $G := \mathrm{Gal}(f_6 / \mathbb{Q}) \le S_6$ is a **transitive** subgroup containing a $6$-cycle.
- **$p = 19$ ($c_6 \equiv 9 \pmod{19}$):**
  $$f_6(a) \equiv 9(a - 1)\big(a^5 + 6a^4 - 2a^3 + 4a^2 + a - 8\big) \pmod{19} \qquad \implies \text{cycle type } (1, 5).$$
  By Dedekind's theorem, $G$ contains a $5$-cycle.
- **$p = 167$ ($c_6 \equiv 25 \pmod{167}$):**
  $$f_6(a) \equiv 25(a + 38)(a + 80)(a - 72)(a - 23)(a^2 - 68a + 12) \pmod{167} \qquad \implies \text{cycle type } (1, 1, 1, 1, 2).$$
  By Dedekind's theorem, $G$ contains a transposition $\tau = (i\ j)$.

Now let $G \le S_6$ be a transitive subgroup containing a $5$-cycle $\sigma$ and a transposition $\tau$, and let $N \trianglelefteq G$ be the normal subgroup generated by all transpositions in $G$:
- Since $G$ is transitive and contains a transposition, the orbits of the transposition-generated normal subgroup $N$ form a $G$-invariant block system on $\{1, \dots, 6\}$ whose block size $b \mid 6$ satisfies $b \ge 2$ (so $b \in \{2, 3, 6\}$).
- If $b = 2$ or $b = 3$, then the $5$-cycle $\sigma$ must permute the $6/b \in \{3, 2\}$ blocks; since $5 > 3$, $\sigma$ must fix every block setwise, impossible because $\sigma$ has an orbit of size $5 > b$.
- Therefore $b = 6$, meaning $N$ is transitive on $\{1, \dots, 6\}$ and generated by transpositions. Every connected graph on $6$ vertices whose edges are transpositions generates the full symmetric group $S_6$ (by induction on a spanning tree of transpositions)!
Hence $G = N = S_6$.

Finally, since $r^* = (\rho_*)^2 \in \mathbb{Q}(\rho_*)$, if $\rho_*$ were expressible in radicals over $\mathbb{Q}$, then $r^*$ would lie in a radical extension of $\mathbb{Q}$, contradicting Galois's theorem since $\mathrm{Gal}(f_6 / \mathbb{Q}) \cong S_6$ is non-solvable. $\square$

---

## 7. Exact Rational Replay and Verification

The accompanying standalone verifier `verify.py` (pure Python 3 standard library: `fractions.Fraction` and `math.isqrt`/`math.gcd` only; zero `float` or `complex` literals/calls; zero `assert` statements so `python3 -I -O verify.py` runs 100% of checks fail-closed) independently verifies:
- **Lemma 0:** Rank-4 strictly positive definite Slater Gram matrix and 2-point symmetric convex quadratic Hessian realization.
- **Theorem 1:** Exact $3\times 3$ $LDL^T$ certificates and primal 1D/2D witnesses across all three pieces (15 parameter grids), exact rank-1 single-square decomposition in Piece 3, exact optimal $\lambda^*(\kappa)$ formula across 4 condition numbers, Lee–Yi–Ryu / Guo comparisons, and sub-optimal negative control.
- **Theorem 2:** All 6 orientations (30 interior rank-3 + 30 sharp boundary rank-2 certificates + 30 past-$L_{\mathrm{crit}}$ negative controls), explicit rational 2D conformal primal refutation at $(L_A, \mu_B, L_C, \lambda) = (4, \frac{1}{5}, 1, 1)$, and Yi–Ryu Theorem 2 comparison.
- **Theorem 3:** Exact rank-2 primal–dual certificates for 6 $B$-interior-edge cases, complete 3-branch specialization verification including the $A$-edge case $(L, \mu, d) = (\frac{1}{2}, \frac{1}{2}, \frac{3}{4})$ ($\rho_*^2 = \frac{49}{180} > \frac{1}{4}$) and corner case $(\frac{1}{10}, 10, 1)$ ($\rho_*^2 = \frac{400}{14641}$), exact rank-3 corner primal–dual certificate at $(\frac{1}{5}, 3, \frac{1}{2}, 4, \frac{13}{10}, \frac{7}{20})$, rank-2 degenerate corner verification at $(0, 1, 0, 1, 1, \frac{1}{2})$, universal closed-form dual certificates across all centered regimes (ranks 1, 2, 3) plus rank-2 $A$-edge and rank-1 double-edge primal witnesses, strict improvement over both Yi–Ryu Theorem 1 bounds $\rho_f^2, \rho_g^2$, and non-centered sharpness negative control ($\frac{33}{50} > \frac{3+2\sqrt{2}}{9}$).
- **Theorem 4:** Exact $\mathbb{Q}(\sqrt{2})$ arithmetic verifying all 16 vanishing $3\times 3$ minors, PD pivots, rank-2 primal Gram matrix, and strict DRS separation ($\rho_* > 4/5$).
- **Theorem 5:** Exact $\mathbb{Q}[a]/(f_6(a))$ arithmetic verifying symmetry, all 16 vanishing $3\times 3$ minors, exact centered-Taylor monotonicity of $f_6'$, 100-step bisection ($< 10^{-30}$), interval-certified PD dual and primal pivots, primitive $f_6$, exact Dedekind mod-$p$ factorizations and Rabin irreducibility tests at $p \in \{11, 19, 167\}$, solvable-sextic negative control ($x^6 - 2$), and exact rank-1/rank-2 DRS comparator certification ($\rho_{\mathrm{DRS}}^2 = \frac{25}{44} < \frac{5766}{10000} < r^*$).

---

## References

1. D. Davis and W. Yin, *"A Three-Operator Splitting Scheme and its Optimization Applications"*, *Set-Valued and Variational Analysis* **25**(4):829–858, 2017 (`doi:10.1007/s11228-017-0421-z`; technical report with Appendix D: `arXiv:1504.01032`).
2. E. K. Ryu, A. B. Taylor, C. Bergeling, and P. Giselsson, *"Operator Splitting Performance Estimation: Tight Contraction Factors and Optimal Parameter Selection"*, *SIAM Journal on Optimization* **30**(3):2251–2271, 2020 (`doi:10.1137/19M1304854`, `arXiv:1812.00146`).
3. J. Lee, S. Yi, and E. K. Ryu, *"Convergence Analyses of Davis–Yin Splitting via Scaled Relative Graphs"*, *SIAM Journal on Optimization* **35**(1):270–301, 2025 (`doi:10.1137/23M1621320`, `arXiv:2207.04015`).
4. S. Yi and E. K. Ryu, *"Convergence Analyses of Davis–Yin Splitting via Scaled Relative Graphs II: Convex Optimization Problems"*, *Optimization* **75**(9):2275–2291, 2025/2026 (`doi:10.1080/02331934.2025.2544700`, `arXiv:2211.15604`).
5. K. Guo, *"On the Linear Convergence Rate of a Relaxed Forward–Backward Splitting Method"*, *Optimization* **70**(5–6):1161–1170, 2021 (`doi:10.1080/02331934.2020.1783260`).
6. F. Pedregosa and G. Gidel, *"Adaptive Three Operator Splitting"*, *Proceedings of ICML 2018* (`arXiv:1804.02339`).
7. A. B. Taylor, J. M. Hendrickx, and F. Glineur, *"Smooth Strongly Convex Interpolation and Exact Worst-Case Performance of First-Order Methods"*, *Mathematical Programming* **161**(1–2):307–345, 2017 (`doi:10.1007/s10107-016-1009-3`, `arXiv:1502.05666`).
8. A. B. Taylor, J. M. Hendrickx, and F. Glineur, *"Exact Worst-Case Convergence Rates of the Proximal Gradient Method for Composite Convex Minimization"*, *Journal of Optimization Theory and Applications* **178**(2):455–476, 2018 (`doi:10.1007/s10957-018-1298-1`, `arXiv:1705.04398`).
9. P. Giselsson and S. Boyd, *"Linear Convergence and Metric Selection for Douglas–Rachford Splitting and ADMM"*, *IEEE Transactions on Automatic Control* **62**(2):532–544, 2017 (`doi:10.1109/TAC.2016.2564160`, `arXiv:1410.8479`).
10. W. M. Moursi and L. Vandenberghe, *"Douglas–Rachford Splitting for the Sum of a Lipschitz Continuous and a Strongly Monotone Operator"*, *Journal of Optimization Theory and Applications* **183**(1):179–198, 2019 (`doi:10.1007/s10957-019-01517-8`, `arXiv:1805.09396`).
11. E. K. Ryu, R. Hannah, and W. Yin, *"Scaled Relative Graphs: Nonexpansive Operators via 2D Euclidean Geometry"*, *Mathematical Programming* **194**(1–2):569–619, 2022 (`doi:10.1007/s10107-021-01639-w`, `arXiv:1902.09788`).
12. E. D. H. Nguyen, J. J. Suh, X. Jiang, and S. Ma, *"Exact worst-case convergence rates for Douglas-Rachford and Davis-Yin splitting"*, *INFORMS Journal on Optimization*, published online October 19, 2026 (`doi:10.1287/ijoo.2025.0106`, `arXiv:2506.23475`; primal–dual comparison gap exact rates).
