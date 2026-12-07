# Exact Tight Contraction Factors, Optimal Over-Relaxation, the 3-Cyclic Extragradient Trichotomy, and Strict 2-Step Submultiplicativity for Tseng's Forward–Backward–Forward Splitting

## 1. Problem Formulation, Pedigree, and Summary of Results

We study the monotone inclusion problem on a real Hilbert space $\mathcal{H}$:
$$\text{find } x \in \mathcal{H} \quad \text{such that} \quad 0 \in A(x) + B(x), \tag{1}$$
where:
- $A : \mathcal{H} \rightrightarrows \mathcal{H}$ is maximally monotone and $\mu_A$-strongly monotone ($\mu_A \ge 0$), i.e., $\langle u - v, x - y \rangle \ge \mu_A \|x - y\|^2$ for all $(x, u), (y, v) \in \operatorname{gra}(A)$;
- $B : \mathcal{H} \to \mathcal{H}$ is single-valued, $\mu_B$-strongly monotone ($\mu_B \ge 0$), and $L$-Lipschitz continuous ($L > 0$, with $0 \le \mu_B \le L$), i.e., $\langle Bx - By, x - y \rangle \ge \mu_B \|x - y\|^2$ and $\|Bx - By\| \le L \|x - y\|$ for all $x, y \in \mathcal{H}$;
- $\operatorname{zer}(A + B) \neq \emptyset$, with $x^* \in \operatorname{zer}(A + B)$ (unique whenever $\mu := \mu_A + \mu_B > 0$).

We denote these operator classes by $\mathcal{M}_{\mu_A}(\mathcal{H})$ for $A$ and $\mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H})$ for $B$. Important nested subclasses are:
- $\partial \mathcal{F}_{\mu_A, \infty}(\mathcal{H}) \subset \mathcal{M}_{\mu_A}(\mathcal{H})$: subdifferentials $A = \partial g$ of proper, closed, $\mu_A$-strongly convex functions $g : \mathcal{H} \to (-\infty, +\infty]$ (and, when $\mu_A = 0$, normal cones $A = N_C = \partial \iota_C$ of nonempty closed convex sets $C \subseteq \mathcal{H}$, corresponding to variational inequalities);
- $\nabla \mathcal{F}_{\mu_B, L}(\mathcal{H}) \subset \mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{C}_{1/L}(\mathcal{H}) \subset \mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H})$: gradients of $C^{1,1}$ $\mu_B$-strongly convex, $L$-smooth functions (which are automatically $\frac{1}{L}$-cocoercive).

**Primary Source Pedigree.** To overcome the cocoercivity requirement of classical forward–backward splitting while avoiding the failure of Korpelevich's extragradient method on general maximally monotone operators, Paul Tseng introduced the **Forward–Backward–Forward (FBF)** splitting algorithm in *SIAM Journal on Control and Optimization*, Vol. 38, No. 2, pp. 431–446 (2000), DOI `10.1137/S0363012998338806` (live-verified citations as of December 2026: **1,074** Crossref, **983** OpenCitations, **551** Semantic Scholar with 90 influential citations). For step size $\gamma > 0$, Tseng's FBF iteration is
$$y_k = J_{\gamma A}(x_k - \gamma B x_k), \qquad x_{k+1} = y_k + \gamma (B x_k - B y_k), \tag{FBF}$$
where $J_{\gamma A} := (I + \gamma A)^{-1}$ is the resolvent of $\gamma A$. Its relaxed variant with relaxation parameter $\lambda > 0$ is
$$y_k = J_{\gamma A}(x_k - \gamma B x_k), \qquad x_{k+1} = (1 - \lambda) x_k + \lambda \big(y_k + \gamma (B x_k - B y_k)\big). \tag{RFBF}$$
When $A = 0$, (FBF) reduces to Korpelevich's (1976) unconstrained extragradient method $y_k = x_k - \gamma B x_k$, $x_{k+1} = x_k - \gamma B y_k$. For general $A$, the direct resolvent extension of Korpelevich's method is
$$y_k = J_{\gamma A}(x_k - \gamma B x_k), \qquad x_{k+1} = J_{\gamma A}(x_k - \gamma B y_k), \tag{EG}$$
which specializes to Korpelevich's projected extragradient method when $A = N_C$ and to the proximal extragradient method (Monteiro & Svaiter, 2011; Upadhyaya, Latafat & Giselsson, 2026) when $A = \partial g$.

**Prior-Art Context.** Classical proofs of linear convergence for Tseng's FBF (Tseng, 2000; Bauschke & Combettes, 2017; Boţ, Csetnek & Vuong, 2020; relaxed/inertial variants in Boţ, Sedlmayer & Vuong, 2023) derive from the standard energy inequality
$$\|x_1 - x^*\|^2 \le \|x_0 - x^*\|^2 - (1 - \gamma^2 L^2)\|x_0 - y_0\|^2 - 2\gamma(\mu_A + \mu_B)\|y_0 - x^*\|^2. \tag{2}$$
Completing the square in $y_0$ in (2) yields the classical 1-step contraction bound
$$\rho_{\mathrm{class}}^2(\gamma; \mu, L) := 1 - \frac{2\gamma\mu(1 - \gamma^2 L^2)}{1 - \gamma^2 L^2 + 2\gamma\mu} = \frac{1 - \gamma^2 L^2 + 2\gamma^3 \mu L^2}{1 - \gamma^2 L^2 + 2\gamma\mu}. \tag{3}$$
Performance Estimation Problems (PEPs) for operator splitting were systematically developed by Ryu, Taylor, Bergeling & Giselsson (*SIAM J. Optim.* 30(3):2234–2271, 2020) for Douglas–Rachford and forward–backward splitting, and automated numerical Lyapunov SDP suites were built by Upadhyaya, Banert, Taylor & Giselsson (`arXiv:2302.06713`, `arXiv:2506.24076`; AutoLyap concrete algorithm suite at `autolyap.github.io/concrete_algorithms/`). Tight last-iterate $O(1/K)$ analyses for monotone variational inequalities were established via PEP and Lyapunov methods by Gorbunov, Loizou & Gidel (*AISTATS* 2022), Cai, Oikonomou & Zheng (*ICML* 2022), and Gorbunov, Taylor & Gidel (*NeurIPS* 2022). For resolvent Korpelevich EG with subdifferentials, explicit 3-cyclic monotonicity analyses were developed by Tran-Dinh & Nguyen-Trung (*Comput. Optim. Appl.* 94:141–210, 2026, `arXiv:2409.16859`) and Upadhyaya, Latafat & Giselsson (*Math. Program.*, 2026, `doi:10.1007/s10107-025-02322-0`, `arXiv:2502.00119v2`, Remark 2.6); Example B.2 of Upadhyaya, Latafat & Giselsson (2026) gave a numerical 2D skew-symmetric counterexample at $\gamma L = 9/10$ showing that (EG) can diverge on a general maximally monotone operator $A$. Under narrower hypotheses for stochastic monotone inclusions, Lemma D.1 of Lee & Kim (`arXiv:2609.35631`, 2026) specializes noiselessly to a non-tight linear squared-distance contraction factor $1 - \frac{4}{3}\gamma\mu$. Across our searched literature and PEP repositories (`prior-art.json`), no exact duplicate was located for the closed-form worst-case 1-step contraction factor of Tseng's FBF, its Regime-I over-relaxation certificate and exact universal stability ceiling $\Lambda$, the exact 3-cyclic monotonicity trichotomy separating (FBF) and (EG) under strong monotonicity, or the strict 2-step submultiplicativity of (FBF).

**Main Contributions.**
1. **Theorem 1 (Universal Exact 1-Step Contraction of Tseng's FBF).** For every $\mu_A \ge 0$, $0 \le \mu_B \le L$, $\mu = \mu_A + \mu_B > 0$, and $\gamma \in (0, 1/L)$, the exact worst-case 1-step contraction factor of (FBF) is
   $$\rho_{\mathrm{FBF}}(\gamma; \mu, L) = 1 - \frac{\gamma\mu(1 - \gamma L)}{1 - \gamma L + \gamma\mu} = \frac{1 - \gamma L + \gamma^2 \mu L}{1 - \gamma L + \gamma\mu},$$
   certified by an exact 2-square sum-of-squares ($LDL^\top$) identity over $\mathbb{Q}(\gamma, \mu_A, \mu_B, L)$ and attained in $\mathbb{R}^1$ by $A(x) = \mu_A x$ and a $C^{1,1}$ gradient $B = \nabla f$ with $f \in \mathcal{F}_{\mu_B, L}(\mathbb{R})$. Consequently, the exact rate is identical across all four nested operator classes (general Lipschitz–monotone, cocoercive, $C^{1,1}$ gradients, and 1D scalar gradients) with **zero interpolation gap**, strictly beats the classical energy bound (3) by the exact single-monomial excess $\rho_{\mathrm{class}}^2 - \rho_{\mathrm{FBF}}^2 = \frac{\gamma^2 \mu^2 (1 - \gamma L)^4}{(1 - \gamma^2 L^2 + 2\gamma\mu)(1 - \gamma L + \gamma\mu)^2} > 0$, strictly exceeds every bounded normal linear operator $B$ in the unconstrained setting $A = 0$ whenever $\mu_B < L$, and achieves its unique minimum $\rho^*_{\mathrm{FBF}} = 1 - \frac{\mu}{(\sqrt{L} + \sqrt{\mu})^2}$ at $\gamma^*_{\mathrm{FBF}} = \frac{1}{L + \sqrt{\mu L}}$.
2. **Theorem 2 (Exact Over-Relaxed Regime I, Certificate Boundary, and Universal Stability Ceiling).** For (RFBF) with $\gamma \in (0, 1/L)$ and
   $$0 < \lambda \le \lambda_{\mathrm{crit}}(\gamma; \mu, L) := \frac{2(1 - \gamma L + \gamma\mu)}{1 - \gamma^2 L^2 + 2\gamma\mu} = 1 + \frac{(1 - \gamma L)^2}{1 - \gamma^2 L^2 + 2\gamma\mu} \in (1, 2),$$
   the exact 1-step contraction factor is $\rho_{\mathrm{RFBF}}(\gamma, \lambda; \mu, L) = 1 - \frac{\lambda\gamma\mu(1 - \gamma L)}{1 - \gamma L + \gamma\mu}$, attained by the same 1D $C^{1,1}$ witness, where $\lambda_{\mathrm{crit}}$ is the exact PSD boundary of the 2-square certificate (6) (not in general the universal end of the 1D rate formula; see Remark 2.1). Optimizing along $\lambda = \lambda_{\mathrm{crit}}(\gamma)$ yields the explicit pair $\gamma^{**} = \frac{1}{L + \sqrt{2\mu L}}$, $\lambda^{**} = 1 + \frac{\sqrt{2\mu L}}{2L + 2\sqrt{2\mu L} + 2\mu}$ with exact contraction factor $\rho^{**}_{\mathrm{RegI}} = \frac{L + \sqrt{2\mu L}}{L + \sqrt{2\mu L} + \mu} < \rho^*_{\mathrm{FBF}}$ for every $\mu, L > 0$ (improving the second-order expansion from $1 - q + 2q^{3/2}$ to $1 - q + \sqrt{2}\,q^{3/2}$, $q = \mu/L$). Globally, $\Lambda(\gamma; \mu_B, L) := \frac{2(1 - \gamma\mu_B)}{1 - 2\gamma\mu_B + \gamma^2 L^2}$ is the **exact universal contractive relaxation ceiling** in $\dim(\mathcal{H}) \ge 2$: every $\lambda \in (0, \Lambda)$ yields a uniform strict 1-step contraction across all $(A, B)$, while $A = N_{\{0\}}, B = \mu_B I + \sqrt{L^2 - \mu_B^2}\, J$ fails to contract for all $\lambda \ge \Lambda$. Because $\Lambda$ depends on $\mu_B$ but is independent of $\mu_A$, symmetry between $\mu_A$ and $\mu_B$ breaks beyond $\lambda_{\mathrm{crit}}$.
3. **Theorem 3 (Exact 3-Way Trichotomy Between Tseng's FBF and Korpelevich's EG).**
   - *(a) Convex subdifferentials ($\mu_A = 0, \mu_B > 0$, including variational inequalities $A = N_C$):* Using 3-cyclic monotonicity of $\partial g$, (EG) has the **exact same** worst-case 1-step contraction factor $\rho_{\mathrm{FBF}}(\gamma; 0, \mu_B, L)$ over $g \in \mathcal{F}_{0, \infty}(\mathcal{H})$ as (FBF) for all $\gamma \in (0, 1/L)$, certified by a 3-square rational SOS identity and attained at $g \equiv 0$.
   - *(b) Strongly convex subdifferentials ($A = \partial g$, $\mu_A > 0$, $\mu_B = 0$):* Using 3-cyclic strong monotonicity of $\partial g$, a 2-square rational SOS identity proves $\|x_1 - x^*\|^2 \le \frac{1 + \gamma\mu_A - \gamma^2 L^2(1 - \gamma\mu_A)}{(1 + \gamma\mu_A)((1 + \gamma\mu_A)^2 - \gamma^2 L^2)} \|x_0 - x^*\|^2$ for all $\gamma L < 1 + \gamma\mu_A$. This strictly beats $\rho_{\mathrm{FBF}}^2(\gamma; \mu_A, 0, L)$ for all $\gamma \in (0, 1/L)$ and certifies strict contraction **beyond $\gamma = 1/L$** up to $\gamma^2 L^2 < \frac{(1 + \gamma\mu_A)(2 + \gamma\mu_A)}{2}$ — in particular for **every $\gamma > 0$** whenever $\mu_A \ge \sqrt{2}\,L$.
   - *(c) General maximally monotone $A \in \mathcal{M}_0$ (merely 2-monotone):* Extending Upadhyaya–Latafat–Giselsson (2026, Example B.2), for **every** step size $\gamma > 0$ (arbitrarily small), the 2D linear inclusion $A = -(1 - \delta) L J$, $B = L J$ ($0 < \delta < \min(1, u^2)$ with $u = \gamma L$) has unique zero $x^* = 0$ on which (EG) **exponentially diverges** ($\|x_k\| \to \infty$) for every $\gamma > 0$, while Tseng's FBF converges geometrically for all $u \in (0, 1)$ (unit norm ratio at $u = 1$, expanding for $u > 1$). Divergence persists even for strongly monotone $B$ ($\mu_B > 0$), and even when $B = \operatorname{diag}(0, L)$ is a $\frac{1}{L}$-cocoercive convex quadratic gradient, (EG) exhibits strict 1-step expansion ($\|T_{\mathrm{EG}}\|_2 > 1$) for small skew $A = \alpha J$ if and only if $\gamma L > u_{\mathrm{exp}} \approx 0.638897$, the unique real root of $u^3 - 2u^2 + 4u - 2 = 0$.
4. **Theorem 4 (Strict 2-Step Submultiplicativity of Tseng's FBF).** For every nonzero real Hilbert space $\mathcal{H}$, every $\mu_A \ge 0$, $0 \le \mu_B < L$ with $\mu_A + \mu_B > 0$, and every $\gamma \in (0, 1/L)$, the 2-step worst-case contraction of (FBF) is strictly smaller than the square of the 1-step exact rate: $\sup \frac{\|x_2 - x^*\|}{\|x_0 - x^*\|} < \rho_{\mathrm{FBF}}(\gamma; \mu_A, \mu_B, L)^2$. Equality holds if and only if $\mu_B = L$.

---

## 2. Reduction by Translation and Notation

Let $x^* \in \operatorname{zer}(A + B)$, so there exists $a^* \in A(x^*)$ with $a^* + B(x^*) = 0$. Define the shifted operators
$$\widetilde{A}(z) := A(z + x^*) - a^*, \qquad \widetilde{B}(z) := B(z + x^*) + a^*.$$
Then $0 \in \widetilde{A}(0)$, $\widetilde{B}(0) = 0$, every membership class ($\mathcal{M}_{\mu_A}$, $\partial \mathcal{F}_{\mu_A, \infty}$ via $\widetilde{g}(z) = g(z + x^*) - \langle a^*, z \rangle - g(x^*)$, $\mathcal{M}_{\mu_B} \cap \mathcal{L}_L$, $\mathcal{C}_{1/L}$, $\nabla \mathcal{F}_{\mu_B, L}$) is preserved verbatim, and the iterates of (FBF), (RFBF), and (EG) commute with the shift $z \mapsto z - x^*$. Throughout all proofs below we therefore assume without loss of generality that
$$x^* = 0, \qquad 0 \in A(0), \qquad B(0) = 0.$$

For a single step from $x_0 \in \mathcal{H}$, write
$$b_0 := B(x_0), \qquad b_y := B(y_0), \qquad d := b_0 - b_y, \qquad a_y := \frac{x_0 - y_0}{\gamma} - b_0 \in A(y_0),$$
and for (EG) additionally write $a_1 := \frac{x_0 - x_1}{\gamma} - b_y \in A(x_1)$. Define the dimensionless parameters
$$u := \gamma L, \qquad v_A := \gamma \mu_A, \qquad v_B := \gamma \mu_B, \qquad v := v_A + v_B = \gamma(\mu_A + \mu_B) = \gamma \mu.$$
Notice that the fundamental operator inequalities at $(y_0, 0)$ and $(x_0, y_0)$ are:
$$I_A := \langle a_y, y_0 \rangle - \mu_A \|y_0\|^2 \ge 0, \qquad I_{B,\mathrm{mon}} := \langle b_y, y_0 \rangle - \mu_B \|y_0\|^2 \ge 0, \qquad I_{B,\mathrm{Lip}} := L^2 \|x_0 - y_0\|^2 - \|d\|^2 \ge 0.$$
Crucially, because $a_y = \frac{x_0 - y_0}{\gamma} - b_0$, the sum of the two monotonicity inequalities eliminates $b_0$ and $b_y$ individually and depends **solely** on their difference $d = b_0 - b_y$:
$$\gamma (I_A + I_{B,\mathrm{mon}}) = \langle x_0 - y_0, y_0 \rangle - \gamma \langle d, y_0 \rangle - v \|y_0\|^2 \ge 0. \tag{4}$$

---

## 3. Theorems 1 & 2: Exact 1-Step Contraction of Tseng's FBF and Relaxed Tseng FBF

We prove the unified Regime-I exact contraction theorem for (RFBF) first, and deduce Theorem 1 as the special case $\lambda = 1$ together with its optimal step size, classical-bound gap, and normal-linear separation.

### Theorem 2 (Exact Regime-I Contraction, Certificate Boundary, and Universal Stability Ceiling for RFBF)

Let $\mathcal{H}$ be a real Hilbert space with $\dim(\mathcal{H}) \ge 1$, let $\mu_A \ge 0$, $L > 0$, $0 \le \mu_B \le L$ with $\mu := \mu_A + \mu_B > 0$, and let $\gamma \in (0, 1/L)$ (so $u = \gamma L \in (0, 1)$ and $v = \gamma \mu > 0$). Define
$$\alpha := \frac{1 - u}{1 - u + v} \in (0, 1), \qquad \lambda_{\mathrm{crit}}(\gamma; \mu, L) := \frac{2(1 - u + v)}{1 - u^2 + 2v} = 1 + \frac{(1 - u)^2}{1 - u^2 + 2v} \in (1, 2),$$
and for any $\lambda > 0$,
$$\rho(\gamma, \lambda; \mu, L) := 1 - \frac{\lambda v (1 - u)}{1 - u + v} = 1 - \lambda v \alpha.$$

1. **(Exact Regime-I Contraction, Zero Interpolation Gap).** For every $\lambda \in (0, \lambda_{\mathrm{crit}}(\gamma; \mu, L)]$, we have $\rho(\gamma, \lambda; \mu, L) \in (0, 1)$, and every iterate of (RFBF) satisfies $\|x_1 - x^*\| \le \rho(\gamma, \lambda; \mu, L) \|x_0 - x^*\|$, certified by the 2-square SOS identity (6) whose second pivot vanishes precisely at $\lambda = \lambda_{\mathrm{crit}}(\gamma; \mu, L)$. Moreover, this bound is attained with exact equality in $\mathcal{H} = \mathbb{R}$ by $A(x) = \mu_A x$ and $B = \nabla f$ with $f \in \mathcal{F}_{\mu_B, L}(\mathbb{R})$. Hence
   $$\sup_{\substack{A \in \mathcal{M}_{\mu_A}(\mathcal{H}) \\ B \in \mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H}) \\ x_0 \neq x^*}} \frac{\|x_1 - x^*\|}{\|x_0 - x^*\|} = \sup_{\substack{g \in \mathcal{F}_{\mu_A, \infty}(\mathbb{R}) \\ f \in \mathcal{F}_{\mu_B, L}(\mathbb{R}) \\ x_0 \neq x^*}} \frac{\|x_1 - x^*\|}{\|x_0 - x^*\|} = 1 - \frac{\lambda \gamma \mu (1 - \gamma L)}{1 - \gamma L + \gamma \mu}.$$
2. **(Exact Optimal Regime-I Over-Relaxation).** Along the 2-square certificate boundary $\lambda = \lambda_{\mathrm{crit}}(\gamma; \mu, L)$,
   $$\rho\big(\gamma, \lambda_{\mathrm{crit}}(\gamma)\big) = 1 - \frac{2\gamma\mu(1 - \gamma L)}{1 - \gamma^2 L^2 + 2\gamma\mu} = \frac{1 - \gamma^2 L^2 + 2\gamma^2 \mu L}{1 - \gamma^2 L^2 + 2\gamma\mu}.$$
   Its unique minimizer over $\gamma \in (0, 1/L)$ is
   $$\gamma^{**} = \frac{1}{L + \sqrt{2\mu L}}, \qquad \lambda^{**} = \lambda_{\mathrm{crit}}(\gamma^{**}) = 1 + \frac{\sqrt{2\mu L}}{2L + 2\sqrt{2\mu L} + 2\mu} \in (1, 2),$$
   yielding the exact contraction factor
   $$\rho^{**}_{\mathrm{RegI}} = \frac{L + \sqrt{2\mu L}}{L + \sqrt{2\mu L} + \mu} = 1 - \frac{\mu}{L + \sqrt{2\mu L} + \mu}.$$
   For every $\mu > 0, L > 0$, this strictly beats the optimal unrelaxed Tseng FBF rate $\rho^*_{\mathrm{FBF}} = 1 - \frac{\mu}{L + 2\sqrt{\mu L} + \mu}$.
3. **(Exact Universal Contractive Relaxation Ceiling and Symmetry Breaking).** Set
   $$\Lambda(\gamma; \mu_B, L) := \frac{2(1 - v_B)}{1 - 2v_B + u^2} = 1 + \frac{1 - u^2}{1 - 2v_B + u^2} \in (1, 2/(1 - u)].$$
   - *(Universal contraction for all $\lambda < \Lambda$):* For every real Hilbert space $\mathcal{H}$ and every $\lambda \in (0, \Lambda)$, every step of (RFBF) satisfies the uniform contraction bound
     $$\|x_1 - x^*\|^2 \le \left(1 - \frac{2\lambda v(\Lambda - \lambda)(1 - u)^2}{2v + (\Lambda - \lambda)(1 - u)^2}\right) \|x_0 - x^*\|^2,$$
     which is strictly less than $\|x_0 - x^*\|^2$ whenever $x_0 \neq x^*$.
   - *(Sharp failure for all $\lambda \ge \Lambda$ when $\dim(\mathcal{H}) \ge 2$):* Consider $A = N_{\{0\}} \in \mathcal{M}_{\mu_A}(\mathcal{H})$ (which is $\mu_A$-strongly monotone for every $\mu_A \ge 0$ because $\operatorname{dom}(A) = \{0\}$) and $B = \mu_B I + \sqrt{L^2 - \mu_B^2}\, J$ on $\mathbb{R}^2$ (where $J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$). Then $y_0 = 0$ and $x_1 = (1 - \lambda) x_0 + \lambda \gamma B x_0$, so
     $$\frac{\|x_1\|^2}{\|x_0\|^2} = (1 - \lambda)^2 + 2\lambda(1 - \lambda) v_B + \lambda^2 u^2 = 1 + \lambda\Big(\lambda(1 - 2v_B + u^2) - 2(1 - v_B)\Big),$$
     which equals $1$ at $\lambda = \Lambda$ and strictly exceeds $1$ for all $\lambda > \Lambda$.
   - *(Symmetry breaking between $\mu_A$ and $\mu_B$):* Thus $\Lambda(\gamma; \mu_B, L)$ is the exact universal contractive relaxation ceiling in $\dim(\mathcal{H}) \ge 2$. When $\mu_B = 0$, $\Lambda = \frac{2}{1 + \gamma^2 L^2}$ independent of $\mu_A \ge 0$ (strong monotonicity of $A$ alone cannot push the ceiling past $\frac{2}{1 + \gamma^2 L^2}$), whereas $\mu_B > 0$ strictly enlarges $\Lambda$ since $2(1-v_B)(1+u^2) - 2(1-2v_B+u^2) = 2v_B(1-u^2) > 0$.

**Remark 2.1 (Scope of $\lambda_{\mathrm{crit}}$).** The threshold $\lambda_{\mathrm{crit}}(\gamma; \mu, L)$ is the exact PSD boundary of the 2-square certificate (6) (which uses only $(I_A, I_{B,\mathrm{mon}}, I_{B,\mathrm{Lip}})$ and omits $B$'s monotonicity on $(x_0, y_0)$ and $(x_0, 0)$). It is **not** in general the exact universal end of the 1D rate formula $\rho(\gamma, \lambda; \mu, L)$: for instance, when $\mu_A = 0$, $\mu_B = L$, and $\gamma L = 1/2$, the constraints force $B = L I$ uniquely, so $y_0 = J_{\gamma A}(\frac{1}{2} x_0)$ lies in the ball of radius $\frac{1}{4}\|x_0\|$ centered at $\frac{1}{4} x_0$ and $x_1 = (1 - \frac{\lambda}{2}) x_0 + \frac{\lambda}{2} y_0$ has exact worst-case contraction factor $\max\{|1 - \frac{\lambda}{2}|, |1 - \frac{\lambda}{4}|\}$ (attained by $A = N_{\{0\}}$ and $A = 0$). Hence the 1D formula $\rho(\gamma, \lambda; 0, L, L) = 1 - \frac{\lambda}{4}$ remains exact for all $\lambda \in (0, 8/3]$ even though $\lambda_{\mathrm{crit}} = 8/7$.

#### Proof of Theorem 2

**Step 1: Exact Positivity and Range Checks.**
Since $u \in (0, 1)$ and $v > 0$, we have $1 - u + v > 0$ and $1 - u^2 + 2v > 0$. Notice
$$\lambda_{\mathrm{crit}} - 1 = \frac{2(1 - u + v) - (1 - u^2 + 2v)}{1 - u^2 + 2v} = \frac{(1 - u)^2}{1 - u^2 + 2v} > 0,$$
$$2 - \lambda_{\mathrm{crit}} = \frac{2(1 - u^2 + 2v) - 2(1 - u + v)}{1 - u^2 + 2v} = \frac{2u(1 - u) + 2v}{1 - u^2 + 2v} > 0,$$
so $\lambda_{\mathrm{crit}} \in (1, 2)$. For any $\lambda \in (0, \lambda_{\mathrm{crit}}]$, let $\rho := \rho(\gamma, \lambda; \mu, L) = 1 - \frac{\lambda v(1 - u)}{1 - u + v}$. Since $\rho$ is strictly decreasing in $\lambda$,
$$\rho \ge \rho(\gamma, \lambda_{\mathrm{crit}}) = 1 - \frac{2v(1 - u)}{1 - u^2 + 2v} = \frac{1 - u^2 + 2uv}{1 - u^2 + 2v} > 0.$$
Moreover, we check $\rho - \lambda u > 0$ for all $\lambda \in (0, \lambda_{\mathrm{crit}}]$: since $\rho - \lambda u$ is strictly decreasing in $\lambda$, it suffices to check at $\lambda = \lambda_{\mathrm{crit}}$:
$$\rho(\gamma, \lambda_{\mathrm{crit}}) - u \lambda_{\mathrm{crit}} = \frac{(1 - u^2 + 2uv) - 2u(1 - u + v)}{1 - u^2 + 2v} = \frac{1 - 2u + u^2}{1 - u^2 + 2v} = \frac{(1 - u)^2}{1 - u^2 + 2v} > 0. \tag{5}$$

**Step 2: Exact 2-Square SOS / $LDL^\top$ Upper Bound Identity.**
Write $x_1 = (1 - \lambda) x_0 + \lambda y_0 + \lambda \gamma d$. Consider the quadratic form in $(x_0, y_0, d) \in \mathcal{H}^3$:
$$Q_{\mathrm{SOS}}(x_0, y_0, d) := \rho^2 \|x_0\|^2 - \|x_1\|^2 - 2\gamma\lambda\rho (I_A + I_{B,\mathrm{mon}}) - \frac{\gamma\lambda\rho}{L} I_{B,\mathrm{Lip}}.$$
Using (4) and $I_{B,\mathrm{Lip}} = L^2 \|x_0 - y_0\|^2 - \|d\|^2$, expanding term by term shows $Q_{\mathrm{SOS}}(x_0, y_0, d) = \sum_{i,j=0}^2 S_{ij} \langle z_i, z_j \rangle$ for $(z_0, z_1, z_2) = (x_0, y_0, d)$, where the symmetric $3 \times 3$ matrix $S$ has entries:
$$S = \begin{pmatrix}
\rho^2 - (1 - \lambda)^2 - \lambda \rho u & -\lambda(1 - \lambda) - \lambda\rho(1 - u) & -\gamma\lambda(1 - \lambda) \\
-\lambda(1 - \lambda) - \lambda\rho(1 - u) & \lambda\rho(2 + 2v - u) - \lambda^2 & \gamma\lambda(\rho - \lambda) \\
-\gamma\lambda(1 - \lambda) & \gamma\lambda(\rho - \lambda) & \frac{\gamma\lambda(\rho - \lambda u)}{L}
\end{pmatrix}.$$
Let $w := \big(1, \alpha, L(1 - \alpha)\big)^\top$. We verify directly that $S w = 0$:
- Using $\alpha = \frac{1 - u}{1 - u + v}$, $1 - \alpha = \frac{v}{1 - u + v}$, and $\rho = 1 - \lambda v \alpha = (1 - \lambda) + \lambda\alpha + \lambda u(1 - \alpha)$:
  $$(S w)_2 = -\gamma\lambda(1-\lambda) + \gamma\lambda(\rho - \lambda)\alpha + \gamma\lambda(\rho - \lambda u)(1 - \alpha) = \gamma\lambda\Big(\rho - \big[(1-\lambda) + \lambda\alpha + \lambda u(1 - \alpha)\big]\Big) = 0.$$
- Similarly, $(S w)_1 = \lambda\big[-(1-\lambda) - \rho(1-u) + \rho(2 + 2v - u)\alpha - \lambda\alpha + (\rho - \lambda)u(1-\alpha)\big]$. Grouping the $\rho$-terms gives $\rho\big(-(1-u) + (2 + 2v - u)\alpha + u(1-\alpha)\big) = \rho\big(-1 + 2u + 2(1 + v - u)\alpha\big) = \rho\big(-1 + 2u + 2(1-u)\big) = \rho$. Grouping the remaining terms gives $-\big[(1-\lambda) + \lambda\alpha + \lambda u(1-\alpha)\big] = -\rho$. Thus $(S w)_1 = \lambda(\rho - \rho) = 0$.
- Finally, $(S w)_0 = \rho^2 - (1-\lambda)^2 - \lambda\rho u - \lambda(1-\lambda)\alpha - \lambda\rho(1-u)\alpha - \lambda(1-\lambda) u(1-\alpha) = \rho^2 - (1-\lambda)\rho - \lambda\rho\big(u + (1-u)\alpha\big)$. Since $u + (1-u)\alpha = \frac{u(1-u+v)+(1-u)^2}{1-u+v} = \frac{1 - u + uv}{1 - u + v}$ and $(1-\lambda) + \lambda\frac{1 - u + uv}{1 - u + v} = 1 - \frac{\lambda v(1-u)}{1-u+v} = \rho$, we get $(S w)_0 = \rho^2 - \rho^2 = 0$.

Now perform exact $LDL^\top$ elimination on $S$ by pivoting first on $S_{22} = \frac{\gamma\lambda(\rho - \lambda u)}{L} > 0$ (strictly positive by (5)). Subtracting $\frac{1}{S_{22}}(S_{02}, S_{12}, S_{22})^\top (S_{02}, S_{12}, S_{22})$ leaves a $2 \times 2$ matrix $R$ on $(x_0, y_0)$ which still annihilates $(1, \alpha)^\top$. Therefore $R = R_{11} (-\alpha, 1)^\top (-\alpha, 1)$, where
$$R_{11} = S_{11} - \frac{S_{12}^2}{S_{22}} = \frac{\lambda\rho}{\rho - \lambda u}\Big[(2 + 2v - u)(\rho - \lambda u) - \lambda + \frac{\lambda^2 u}{\rho} - \frac{u(\rho - \lambda)^2}{\rho}\Big].$$
Direct expansion of the numerator $S_{11} S_{22} - S_{12}^2 = \frac{\gamma\lambda^2}{L}\big[\rho(2 + 2v - u)(\rho - \lambda u) - \lambda(\rho - \lambda u) - u(\rho - \lambda)^2\big]$ shows exact cancellation of the $u\lambda^2$ terms:
$$\big[\rho(2+2v-u) - \lambda\big](\rho - \lambda u) - u(\rho - \lambda)^2 = \rho\Big[2(1 - u + v)\rho - (1 - u^2 + 2uv)\lambda\Big].$$
Substituting $\rho = 1 - \frac{\lambda v(1-u)}{1-u+v}$ gives exact cancellation of the $2uv\lambda$ terms:
$$2(1 - u + v)\rho - (1 - u^2 + 2uv)\lambda = 2(1 - u + v) - 2v(1 - u)\lambda - (1 - u^2 + 2uv)\lambda = 2(1 - u + v) - (1 - u^2 + 2v)\lambda.$$
Hence, for every $\lambda > 0$ satisfying $\rho > \lambda u > 0$,
$$R_{11} = \frac{\lambda\rho\big(2(1 - u + v) - \lambda(1 - u^2 + 2v)\big)}{\rho - \lambda u} \ge 0 \iff \lambda \le \frac{2(1 - u + v)}{1 - u^2 + 2v} = \lambda_{\mathrm{crit}}(\gamma; \mu, L).$$
We obtain the exact identity valid for all $x_0, y_0, d \in \mathcal{H}$:
$$\rho^2 \|x_0\|^2 - \|x_1\|^2 = 2\gamma\lambda\rho (I_A + I_{B,\mathrm{mon}}) + \frac{\gamma\lambda\rho}{L} I_{B,\mathrm{Lip}} + \frac{\gamma\lambda(\rho - \lambda u)}{L}\left\|d - \frac{L(1 - \lambda)}{\rho - \lambda u} x_0 + \frac{L(\rho - \lambda)}{\rho - \lambda u} y_0\right\|^2 + R_{11}\|y_0 - \alpha x_0\|^2. \tag{6}$$
Every term on the right-hand side is nonnegative for $\lambda \in (0, \lambda_{\mathrm{crit}}]$, proving $\|x_1\| \le \rho \|x_0\|$.

**Step 3: Matching 1D $C^{1,1}$ Lower Bound.**
On $\mathcal{H} = \mathbb{R}$, set $g(x) := \frac{\mu_A}{2} x^2 \in \mathcal{F}_{\mu_A, \infty}(\mathbb{R})$ (so $A(x) = \mu_A x$), and define the odd piecewise-linear function $B : \mathbb{R} \to \mathbb{R}$ by
$$B(x) := \begin{cases} \mu_B x, & |x| \le \alpha, \\ \mu_B \alpha + L(x - \alpha), & x > \alpha, \\ -\mu_B \alpha + L(x + \alpha), & x < -\alpha. \end{cases} \tag{7}$$
Since $0 \le \mu_B \le L$, $B$ is continuous and piecewise linear with slope in $\{\mu_B, L\} \subset [\mu_B, L]$ everywhere; hence $B = f'$ for the $C^{1,1}$ convex function $f(x) = \int_0^x B(t)\,dt \in \mathcal{F}_{\mu_B, L}(\mathbb{R})$. Note $0 \in A(0) + B(0)$ and $x^* = 0$. Starting from $x_0 = 1 > \alpha$:
$$(1 + \gamma\mu_A)\alpha + \gamma B(1) = (1 + v_A)\alpha + v_B \alpha + u(1 - \alpha) = (1 - u + v)\alpha + u = (1 - u) + u = 1 = x_0,$$
so $y_0 = J_{\gamma A}(x_0 - \gamma B(x_0)) = \alpha$. Next, $B(x_0) - B(y_0) = L(1 - \alpha)$, so
$$x_1 = (1 - \lambda) x_0 + \lambda\big(\alpha + \gamma L(1 - \alpha)\big) = 1 - \lambda(1 - u)(1 - \alpha) = 1 - \frac{\lambda v(1 - u)}{1 - u + v} = \rho(\gamma, \lambda; \mu, L) = \rho \cdot x_0.$$
Thus $|x_1|/|x_0| = \rho(\gamma, \lambda; \mu, L)$ with exact equality.

**Step 4: Optimization Along $\lambda = \lambda_{\mathrm{crit}}(\gamma)$.**
Let $q := \mu / L > 0$ and $s := \sqrt{2q} > 0$ (so $2q = s^2$). Along $\lambda = \lambda_{\mathrm{crit}}(\gamma)$, $v = q u$ and
$$1 - \rho(\gamma, \lambda_{\mathrm{crit}}(\gamma)) = \frac{2 q u (1 - u)}{1 - u^2 + 2 q u} = 2q \cdot h(u), \qquad h(u) := \frac{u(1 - u)}{1 - u^2 + 2 q u}.$$
Differentiating $h(u)$ on $u \in (0, 1)$ gives
$$h'(u) = \frac{(1 - 2u)(1 - u^2 + 2qu) - u(1 - u)(-2u + 2q)}{(1 - u^2 + 2qu)^2} = \frac{(1 - 2q)u^2 - 2u + 1}{(1 - u^2 + 2qu)^2}.$$
The numerator $(1 - 2q)u^2 - 2u + 1$ equals $1 > 0$ at $u = 0$, equals $-2q < 0$ at $u = 1$, and has the unique root in $(0, 1)$:
$$u^{**} = \frac{1 - \sqrt{2q}}{1 - 2q} = \frac{1}{1 + \sqrt{2q}} = \frac{1}{1 + s} \in (0, 1),$$
which holds identically even at $q = 1/2$ (where the numerator is linear: $-2u + 1 = 0 \iff u = 1/2 = \frac{1}{1 + 1}$). Thus $u^{**}$ is the unique global maximizer of $h$ on $(0, 1)$, giving $\gamma^{**} = \frac{1}{L + \sqrt{2\mu L}}$. Substituting $u = \frac{1}{1+s}$ and $2q = s^2$:
$$1 - u + q u = \frac{s(2 + s)}{2(1 + s)}, \qquad 1 - u^2 + 2 q u = \frac{s(2 + 2s + s^2)}{(1 + s)^2},$$
whence $\lambda^{**} = \frac{2(1 - u + qu)}{1 - u^2 + 2qu} = \frac{(1+s)(2+s)}{2 + 2s + s^2} = 1 + \frac{s}{2 + 2s + s^2} = 1 + \frac{\sqrt{2\mu L}}{2L + 2\sqrt{2\mu L} + 2\mu}$, and
$$2 q h(u^{**}) = \frac{s^2 \cdot \frac{s}{(1+s)^2}}{\frac{s(2+2s+s^2)}{(1+s)^2}} = \frac{s^2}{2 + 2s + s^2} = \frac{q}{1 + \sqrt{2q} + q} = \frac{\mu}{L + \sqrt{2\mu L} + \mu}.$$
Hence $\rho^{**}_{\mathrm{RegI}} = 1 - \frac{\mu}{L + \sqrt{2\mu L} + \mu} = \frac{L + \sqrt{2\mu L}}{L + \sqrt{2\mu L} + \mu}$. Since $\sqrt{2} < 2$, $L + \sqrt{2\mu L} + \mu < L + 2\sqrt{\mu L} + \mu = (\sqrt{L} + \sqrt{\mu})^2$, so $\rho^{**}_{\mathrm{RegI}} < \rho^*_{\mathrm{FBF}}$ strictly for all $\mu, L > 0$.

**Step 5: Proof of Part 3 (Exact Universal Contractive Ceiling $\Lambda$ and Symmetry Breaking).**
First, let $\lambda \in (0, \Lambda)$ where $\Lambda := \frac{2(1 - v_B)}{1 - 2v_B + u^2}$. Since $0 \le v_B \le u < 1$, we have $1 - 2v_B + u^2 \ge (1 - u)^2 > 0$ and $\Lambda - 1 = \frac{1 - u^2}{1 - 2v_B + u^2} > 0$. Write $r := x_0 - y_0$ and $h := r - \gamma d$, so $x_1 = (1 - \lambda) x_0 + \lambda(y_0 + \gamma d) = x_0 - \lambda h$. By (4), $\langle y_0, h \rangle = \gamma(I_A + I_{B,\mathrm{mon}}) + v \|y_0\|^2 \ge v \|y_0\|^2$. Moreover, using $\Lambda > 1$, $\mu_B$-strong monotonicity of $B$ on $(x_0, y_0)$ ($\gamma\langle r, d \rangle \ge v_B \|r\|^2$), and $L$-Lipschitz continuity ($\gamma^2 \|d\|^2 \le u^2 \|r\|^2$),
$$2\langle r, h \rangle - \Lambda \|h\|^2 = (2 - \Lambda)\|r\|^2 + 2(\Lambda - 1)\gamma\langle r, d \rangle - \Lambda\gamma^2\|d\|^2 \ge \big[2(1 - v_B) - \Lambda(1 - 2v_B + u^2)\big]\|r\|^2 = 0.$$
Therefore $2\langle r, h \rangle - \lambda \|h\|^2 = (2\langle r, h \rangle - \Lambda \|h\|^2) + (\Lambda - \lambda)\|h\|^2 \ge (\Lambda - \lambda)\|h\|^2$. By the triangle inequality and $L$-Lipschitzness, $\|h\| = \|r - \gamma d\| \ge \|r\| - \gamma\|d\| \ge (1 - u)\|r\|$, so $\|h\|^2 \ge (1 - u)^2 \|x_0 - y_0\|^2$. Expanding $\|x_1\|^2 = \|x_0 - \lambda h\|^2$ and splitting $x_0 = y_0 + r$ yields
$$\|x_1\|^2 = \|x_0\|^2 - 2\lambda\langle y_0, h \rangle - \lambda\big(2\langle r, h \rangle - \lambda\|h\|^2\big) \le \|x_0\|^2 - 2\lambda v \|y_0\|^2 - \lambda(\Lambda - \lambda)(1 - u)^2 \|x_0 - y_0\|^2.$$
Since $a\|y_0\|^2 + b\|x_0 - y_0\|^2 = (a + b)\big\|y_0 - \frac{b}{a+b} x_0\big\|^2 + \frac{a b}{a + b}\|x_0\|^2 \ge \frac{a b}{a + b}\|x_0\|^2$ for $a = 2\lambda v > 0$ and $b = \lambda(\Lambda - \lambda)(1 - u)^2 > 0$, we obtain
$$\|x_1\|^2 \le \left(1 - \frac{2\lambda v(\Lambda - \lambda)(1 - u)^2}{2v + (\Lambda - \lambda)(1 - u)^2}\right)\|x_0\|^2,$$
with strict inequality $\|x_1\|^2 < \|x_0\|^2$ whenever $x_0 \neq 0$.
Second, for the matching failure bound when $\dim(\mathcal{H}) \ge 2$, take $A = N_{\{0\}}$ on $\mathbb{R}^2$, where $J_{\gamma A}(z) = 0$ for all $z \in \mathbb{R}^2$ and $\langle u - v, x - y \rangle = 0 = \mu_A \|x - y\|^2$ on $\operatorname{dom}(A) = \{0\}$, so $A \in \mathcal{M}_{\mu_A}(\mathbb{R}^2)$ for every $\mu_A \ge 0$. For $B = \mu_B I + \sqrt{L^2 - \mu_B^2}\, J$, $\langle Bx, x \rangle = \mu_B \|x\|^2$ and $\|Bx\| = L \|x\|$, so $B \in \mathcal{M}_{\mu_B}(\mathbb{R}^2) \cap \mathcal{L}_L(\mathbb{R}^2)$. Then $y_0 = 0$ and $x_1 = (1 - \lambda) x_0 + \lambda \gamma B x_0$, giving
$$\|x_1\|^2 = \big((1-\lambda)^2 + 2\lambda(1-\lambda) v_B + \lambda^2 u^2\big) \|x_0\|^2 = \Big(1 + \lambda\big(\lambda(1 - 2v_B + u^2) - 2(1 - v_B)\big)\Big)\|x_0\|^2.$$
Since $1 - 2v_B + u^2 > 0$, $\|x_1\| \ge \|x_0\|$ iff $\lambda \ge \Lambda = \frac{2(1 - v_B)}{1 - 2v_B + u^2}$. Setting $v_B = 0$ yields $\frac{2}{1 + u^2}$ independent of $\mu_A$. $\blacksquare$

---

### Theorem 1 (Exact 1-Step Contraction, Optimal Step Size, Classical Gap, and Linear Separation for Tseng's FBF)

Under the hypotheses of Theorem 2 with standard unrelaxed Tseng FBF ($\lambda = 1$):

1. **(Exact Rate and Simplified 2-Square Identity).** For every $\gamma \in (0, 1/L)$, the exact 1-step worst-case contraction factor of (FBF) is
   $$\rho_{\mathrm{FBF}}(\gamma; \mu, L) = 1 - \frac{\gamma\mu(1 - \gamma L)}{1 - \gamma L + \gamma\mu} = \frac{1 - \gamma L + \gamma^2 \mu L}{1 - \gamma L + \gamma\mu},$$
   certified by the specialization of (6) to $\lambda = 1$:
   $$\rho_{\mathrm{FBF}}^2 \|x_0\|^2 - \|x_1\|^2 = 2\gamma\rho_{\mathrm{FBF}}(I_A + I_{B,\mathrm{mon}}) + \frac{\gamma\rho_{\mathrm{FBF}}}{L} I_{B,\mathrm{Lip}} + \frac{\gamma(1 - \gamma L)^2}{L(1 - \gamma L + \gamma\mu)}\left\|d - \frac{\gamma\mu L}{1 - \gamma L} y_0\right\|^2 + \rho_{\mathrm{FBF}}(1 - \gamma L + \gamma\mu)\|y_0 - \alpha x_0\|^2, \tag{8}$$
   and attained in $\mathbb{R}^1$ by $A(x) = \mu_A x$ and the $C^{1,1}$ gradient $B = \nabla f$ in (7).
2. **(Unique Optimal Step Size and Sharp Boundary $\gamma = 1/L$).** Minimizing $\rho_{\mathrm{FBF}}(\gamma; \mu, L)$ over $\gamma \in (0, 1/L)$ yields the unique optimal step size and minimax contraction factor
   $$\gamma^*_{\mathrm{FBF}} = \frac{1}{L + \sqrt{\mu L}}, \qquad \rho^*_{\mathrm{FBF}} = 1 - \frac{\mu}{(\sqrt{L} + \sqrt{\mu})^2} = \frac{L + 2\sqrt{\mu L}}{(\sqrt{L} + \sqrt{\mu})^2}.$$
   At $\gamma = 1/L$, $\rho_{\mathrm{FBF}}(1/L) = 1$ is attained by $A(x) = \mu_A x$, $B(x) = L x$ (which gives $y_0 = 0$ and $x_1 = x_0$). For any $\gamma > 1/L$, $A = N_{\{0\}}, B(x) = L x$ yields $x_1 = \gamma L x_0$, so $\|x_1\| = \gamma L \|x_0\| > \|x_0\|$ (and for $\mu_A = 0$, $A = 0, B(x) = L x$ already yields $x_1 = (1 - \gamma L + \gamma^2 L^2) x_0 > x_0$).
3. **(Exact Strict Improvement Over the Classical Energy Bound).** For every $\mu > 0, L > 0$, and $\gamma \in (0, 1/L)$, the classical energy bound (3) is strictly looser than $\rho_{\mathrm{FBF}}^2$, with the exact single-monomial excess
   $$\rho_{\mathrm{class}}^2(\gamma; \mu, L) - \rho_{\mathrm{FBF}}^2(\gamma; \mu, L) = \frac{\gamma^2 \mu^2 (1 - \gamma L)^4}{(1 - \gamma^2 L^2 + 2\gamma\mu)(1 - \gamma L + \gamma\mu)^2} > 0. \tag{9}$$
4. **(Strict Separation From All Normal Linear Operators).** In the unconstrained setting $A = 0$ ($\mu_A = 0$, $0 < \mu = \mu_B < L$, $\gamma \in (0, 1/L)$), every bounded normal linear operator $B : \mathcal{H} \to \mathcal{H}$ satisfying $\operatorname{sym}(B) \succeq \mu I$ and $\|B\| \le L$ obeys
   $$\|I - \gamma B + \gamma^2 B^2\| \le \max\big(1 - \gamma\mu + \gamma^2 \mu^2,\; 1 - \gamma L + \gamma^2 L^2\big) < \rho_{\mathrm{FBF}}(\gamma; \mu, L),$$
   with the exact positive gaps
   $$\rho_{\mathrm{FBF}} - (1 - v + v^2) = \frac{v^2(u - v)}{1 - u + v} > 0, \qquad \rho_{\mathrm{FBF}} - (1 - u + u^2) = \frac{(1 - u)^2(u - v)}{1 - u + v} > 0. \tag{10}$$

#### Proof of Theorem 1

- **Part 1:** Set $\lambda = 1$ in Theorem 2(1) and (6). Since $1 - \lambda_{\mathrm{crit}} < 0$, $\lambda = 1 < \lambda_{\mathrm{crit}}$ always holds. Furthermore, $\rho_{\mathrm{FBF}} - u = \frac{(1 - u)^2}{1 - u + v}$, so $R_{11} = \frac{\rho_{\mathrm{FBF}}(1 - u)^2}{\rho_{\mathrm{FBF}} - u} = \rho_{\mathrm{FBF}}(1 - u + v)$, and $\frac{L(\rho_{\mathrm{FBF}} - 1)}{\rho_{\mathrm{FBF}} - u} = -\frac{L v \alpha}{(1 - u)\alpha} = -\frac{\gamma\mu L}{1 - \gamma L}$, yielding (8).
- **Part 2:** Write $1 - \rho_{\mathrm{FBF}} = q \cdot g(u)$ with $g(u) := \frac{u(1 - u)}{1 - (1 - q)u}$, $q = \mu/L > 0$. Then
  $$g'(u) = \frac{(1 - 2u)(1 - (1-q)u) + (1-q)u(1-u)}{(1 - (1-q)u)^2} = \frac{(1 - q)u^2 - 2u + 1}{(1 - (1-q)u)^2},$$
  whose unique root in $(0, 1)$ is $u^* = \frac{1 - \sqrt{q}}{1 - q} = \frac{1}{1 + \sqrt{q}}$ (including $q = 1$, where $-2u + 1 = 0 \iff u = 1/2$). Substituting $u^*$ gives $1 - u^* = \frac{\sqrt{q}}{1+\sqrt{q}}$ and $1 - (1-q)u^* = \sqrt{q}$, hence $q g(u^*) = \frac{q}{(1 + \sqrt{q})^2} = \frac{\mu}{(\sqrt{L} + \sqrt{\mu})^2}$. The $\gamma \ge 1/L$ boundary statements follow by direct substitution.
- **Part 3:** Using $u = \gamma L$, $v = \gamma\mu$, write $\rho_{\mathrm{class}}^2 = \frac{1 - u^2 + 2u^2 v}{1 - u^2 + 2v}$ and $\rho_{\mathrm{FBF}}^2 = \frac{(1 - u + uv)^2}{(1 - u + v)^2}$. Clearing denominators:
  $$(1 - u^2 + 2u^2 v)(1 - u + v)^2 - (1 - u^2 + 2v)(1 - u + uv)^2 = v^2 (1 - u)^4,$$
  which is verified by setting $u = \frac{1}{1 + t}$ ($t = \frac{1 - u}{u} > 0$) and multiplying by $(1 + t)^4$:
  $$(t^2 + 2t + 2v)(t + v + vt)^2 - \big(t^2 + 2t + 2v(1 + t)^2\big)(t + v)^2 = v^2 t^4.$$
  Dividing by $(1 + t)^4$ yields (9).
- **Part 4:** By the spectral theorem for bounded normal operators on $\mathcal{H}$, $\|I - \gamma B + \gamma^2 B^2\| = \sup_{\zeta \in \gamma \sigma(B)} |1 - \zeta + \zeta^2|$, where every $\zeta = w + i y \in \gamma \sigma(B)$ satisfies $w \in [v, u]$ and $w^2 + y^2 \le u^2$. Expanding $|1 - (w + i y) + (w + i y)^2|^2 = (1 - w + w^2)^2 + (2w^2 - 2w - 1) y^2 + y^4$, this is convex in $y^2 \in [0, u^2 - w^2]$, so its maximum occurs either at $y = 0$ (where $w \mapsto 1 - w + w^2$ is convex on $[v, u]$, maximized at $w \in \{v, u\}$) or on the arc $|\zeta| = u$ ($\zeta = u e^{i\theta}$, $\cos\theta \in [v/u, 1]$). On the arc,
  $$|1 - u e^{i\theta} + u^2 e^{2i\theta}|^2 = (1 - u^2)^2 + u^2 + 4u^2 \cos^2\theta - 2u(1 + u^2)\cos\theta$$
  is convex in $\cos\theta$, hence maximized at $\cos\theta = 1$ ($\zeta = u$) or $\cos\theta = v/u$ ($w = v, y^2 = u^2 - v^2$). Comparing the latter against $(w, y) = (v, 0)$ gives $(u^2 - v^2)(u^2 + v^2 - 2v - 1) < 0$ because $u^2 < 1$ and $v^2 - 2v < 0$. Thus $\|I - \gamma B + \gamma^2 B^2\| \le \max(1 - v + v^2, 1 - u + u^2)$. Direct algebraic expansion establishes the exact single-monomial gaps (10), both strictly positive for $0 < v < u < 1$. $\blacksquare$

---

## 4. Theorem 3: The Exact 3-Way Trichotomy Between Tseng's FBF and Korpelevich's Extragradient

We now analyze the resolvent/proximal Korpelevich extragradient step (EG),
$$y_0 = J_{\gamma A}(x_0 - \gamma B x_0), \qquad x_1 = J_{\gamma A}(x_0 - \gamma B y_0),$$
across three nested classes for $A$: (a) $A = \partial g$ with $\mu_A = 0, \mu_B > 0$; (b) $A = \partial g$ with $\mu_A > 0, \mu_B = 0$; and (c) general $A \in \mathcal{M}_0$ (merely 2-monotone, not cyclically monotone).

Recall that for $A = \partial g$ with $g \in \mathcal{F}_{\mu_A, \infty}(\mathcal{H})$ (normalized so $x^* = 0$, $0 \in \partial g(0)$), summing the three subgradient inequalities $g(y_0) \ge g(0) + \frac{\mu_A}{2}\|y_0\|^2$, $g(x_1) \ge g(y_0) + \langle a_y, x_1 - y_0 \rangle + \frac{\mu_A}{2}\|x_1 - y_0\|^2$, and $g(0) \ge g(x_1) + \langle a_1, -x_1 \rangle + \frac{\mu_A}{2}\|x_1\|^2$ yields **3-cyclic strong monotonicity** (Rockafellar, 1970):
$$I_{\mathrm{cyc}}^{(\mu_A)} := \langle a_y, y_0 - x_1 \rangle + \langle a_1, x_1 \rangle - \frac{\mu_A}{2}\big(\|y_0\|^2 + \|x_1 - y_0\|^2 + \|x_1\|^2\big) \ge 0. \tag{11}$$
By contrast, a general maximally monotone operator $A \in \mathcal{M}_0(\mathcal{H})$ is merely 2-monotone and need not satisfy (11): for example, every nonzero skew rotation $A = \alpha J$ ($\alpha \neq 0$) on $\mathbb{R}^2$ violates 3-cyclic monotonicity on the ordered 3-cycle $(e_1, e_2, 0)$ when $\alpha > 0$ (where $\langle A e_1, e_1 - e_2 \rangle + \langle A e_2, e_2 - 0 \rangle + \langle A 0, 0 - e_1 \rangle = -\alpha < 0$) and on $(e_2, e_1, 0)$ when $\alpha < 0$.
We also use standard 2-monotonicity of $A$ between $y_0$ and $x_1$: $I_{y_0, x_1} := \langle a_y - a_1, y_0 - x_1 \rangle \ge 0$. Notice that
$$\gamma\big(I_{\mathrm{cyc}}^{(\mu_A)} + I_{B,\mathrm{mon}}\big) = \langle x_0, y_0 \rangle - \|y_0\|^2 + \langle y_0, x_1 \rangle - \|x_1\|^2 + \gamma\langle d, x_1 - y_0 \rangle - \frac{v_A}{2}\big(\|y_0\|^2 + \|x_1 - y_0\|^2 + \|x_1\|^2\big) - v_B \|y_0\|^2, \tag{12}$$
$$\gamma I_{y_0, x_1} = -\|x_1 - y_0\|^2 + \gamma \langle d, x_1 - y_0 \rangle \ge 0. \tag{13}$$
Again, $b_0$ and $b_y$ combine **solely** into $d = b_0 - b_y$.

### Theorem 3 (Exact 3-Way FBF vs. Extragradient Trichotomy)

1. **(Part (a) — Exact Equivalence on Convex Subdifferentials with $\mu_A = 0, \mu_B = \mu > 0$).** For any proper closed convex function $g \in \mathcal{F}_{0, \infty}(\mathcal{H})$ (in particular, any closed convex constraint set $C$ with $A = N_C = \partial \iota_C$), any $B \in \mathcal{M}_\mu(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H})$ ($\mu > 0$), and any $\gamma \in (0, 1/L)$, every step of Proximal/Projected Korpelevich Extragradient (EG) satisfies $\|x_1 - x^*\| \le \rho_{\mathrm{FBF}}(\gamma; 0, \mu, L)\|x_0 - x^*\|$. Taking the supremum over $g \in \mathcal{F}_{0, \infty}(\mathcal{H})$ (attained at $g \equiv 0$, though not necessarily attained for every fixed constraint set $C$), the exact 1-step worst-case contraction factor of (EG) equals that of Tseng's FBF:
   $$\sup_{\substack{g \in \mathcal{F}_{0, \infty}(\mathcal{H}) \\ B \in \mathcal{M}_\mu(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H}) \\ x_0 \neq x^*}} \frac{\|x_1 - x^*\|}{\|x_0 - x^*\|} = \rho_{\mathrm{FBF}}(\gamma; 0, \mu, L) = 1 - \frac{\gamma\mu(1 - \gamma L)}{1 - \gamma L + \gamma\mu}.$$
2. **(Part (b) — Strict Separation and Beyond-$1/L$ Contraction on Strongly Convex Subdifferentials with $\mu_A > 0, \mu_B = 0$).** Let $g \in \mathcal{F}_{\mu_A, \infty}(\mathcal{H})$ with $\mu_A > 0$, let $B \in \mathcal{M}_0(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H})$, and let $\gamma > 0$ satisfy $u = \gamma L < 1 + \gamma \mu_A = 1 + v_A$. Then every step of Proximal Korpelevich Extragradient (EG) satisfies
   $$\|x_1 - x^*\|^2 \le \rho_{\mathrm{ProxEG}}^2(\gamma; \mu_A, L)\, \|x_0 - x^*\|^2, \qquad \rho_{\mathrm{ProxEG}}^2(\gamma; \mu_A, L) := \frac{1 + v_A - u^2(1 - v_A)}{(1 + v_A)\big((1 + v_A)^2 - u^2\big)}. \tag{14}$$
   Consequently:
   - *(Strict dominance over Tseng's FBF on $(0, 1/L)$):* For every $\mu_A > 0$, $L > 0$, and $\gamma \in (0, 1/L)$,
     $$\rho_{\mathrm{ProxEG}}^2(\gamma; \mu_A, L) < \rho_{\mathrm{FBF}}^2(\gamma; \mu_A, 0, L).$$
   - *(Strict contraction beyond Tseng's barrier $\gamma = 1/L$):* $\rho_{\mathrm{ProxEG}}^2(\gamma; \mu_A, L) < 1$ if and only if
     $$\gamma^2 L^2 < \frac{(1 + \gamma\mu_A)(2 + \gamma\mu_A)}{2}. \tag{15}$$
     Whenever $\mu_A \ge \sqrt{2}\,L$, (15) holds for **every** $\gamma > 0$ (unbounded step size), with $\lim_{\gamma \to \infty} \rho_{\mathrm{ProxEG}}^2(\gamma; \mu_A, L) = \frac{L^2}{\mu_A^2 - L^2} < 1$ for $\mu_A > \sqrt{2}\,L$.
3. **(Part (c) — Complete Failure of Resolvent Korpelevich EG on General Maximally Monotone $A \in \mathcal{M}_0$).** Assume $\dim(\mathcal{H}) \ge 2$ and $L > 0$.
   - *(All-$\gamma$ exponential divergence):* For **every** $\gamma > 0$ (arbitrarily small), set $u = \gamma L$ and choose any $\delta \in (0, \min(1, u^2))$ (more sharply, any $\delta \in (0, 1)$ with $u^2(4 - 6\delta + 4\delta^2 - \delta^3) > \delta$). On $\mathbb{R}^2$, let $A = -(1 - \delta) L J \in \mathcal{M}_0(\mathbb{R}^2)$ and $B = L J \in \mathcal{M}_0(\mathbb{R}^2) \cap \mathcal{L}_L(\mathbb{R}^2)$. Then $A + B = \delta L J$ has the unique zero $x^* = 0$. For every $x_0 \neq 0$:
     - Whenever $\gamma \in (0, 1/L)$, Tseng's FBF converges geometrically to $0$ with exact per-step squared norm ratio
       $$\frac{\|x_{k+1}^{\mathrm{FBF}}\|^2}{\|x_k^{\mathrm{FBF}}\|^2} = 1 - \frac{(1 - u^2)\delta^2 u^2}{1 + (1 - \delta)^2 u^2} < 1.$$
     - Resolvent Korpelevich EG (EG) **exponentially diverges** ($\|x_k^{\mathrm{EG}}\| = r^k \|x_0\| \to \infty$) for every $\gamma > 0$, with exact per-step squared amplification factor
       $$r^2 = 1 + \frac{\delta u^2 \big(u^2(4 - 6\delta + 4\delta^2 - \delta^3) - \delta\big)}{\big(1 + (1 - \delta)^2 u^2\big)^2} > 1.$$
   - *(Persistence under strong monotonicity $\mu_B > 0$):* For $A = -a J$ and $B = \mu_B I + \sqrt{L^2 - \mu_B^2}\, J$ with $0 < \mu_B < L$, (EG) still exponentially diverges whenever $\mu_B/L$ is small and $\gamma L$ is near $1$ (e.g., for the exact rational Pythagorean triple $(\mu_B/L, \sqrt{1 - (\mu_B/L)^2}) = (40/401, 399/401)$ at $\gamma L = 99/100$ and $a/L = 1/2$, we have $r^2 > 1$, certified in `verify.py`).
   - *(Exact 1-step expansion cubic for a $\frac{1}{L}$-cocoercive convex quadratic gradient):* On $\mathbb{R}^2$ with $A = \alpha J \in \mathcal{M}_0(\mathbb{R}^2)$ and $B = \operatorname{diag}(0, L) = \nabla(\frac{L}{2} z_2^2) \in \nabla \mathcal{F}_{0, L}(\mathbb{R}^2)$, the 1-step resolvent EG matrix $T_{\mathrm{EG}}(u, t)$ ($t = \gamma \alpha$) satisfies $\|T_{\mathrm{EG}}(u, t)\|_2 > 1$ for all sufficiently small $t > 0$ if and only if $u = \gamma L > u_{\mathrm{exp}} \approx 0.638896919$, where $u_{\mathrm{exp}}$ is the unique real root of
     $$u^3 - 2 u^2 + 4 u - 2 = 0. \tag{16}$$

#### Proof of Theorem 3

**Proof of Part (a).** Let $\rho := \rho_{\mathrm{FBF}}(\gamma; 0, \mu, L) = \frac{1 - u + uv}{1 - u + v}$ and $\alpha := \frac{1 - u}{1 - u + v}$. Recall $\rho - u = \frac{(1 - u)^2}{1 - u + v} = (1 - u)\alpha > 0$. Using (12) (with $v_A = 0, v_B = v$) and (13), assign nonnegative multipliers $2\gamma\rho$ to $I_{\mathrm{cyc}}^{(0)}$, $\frac{2\gamma\rho(1 - u)}{u}$ to $I_{y_0, x_1}$, $2\gamma\rho$ to $I_{B,\mathrm{mon}}$, and $\frac{\gamma\rho}{L}$ to $I_{B,\mathrm{Lip}}$. Notice that the coefficients on $I_{\mathrm{cyc}}^{(0)}$ and $I_{y_0, x_1}$ sum to $2\gamma\rho\big(1 + \frac{1 - u}{u}\big) = \frac{2\gamma\rho}{u}$. Expanding directly gives the **exact 3-square SOS identity** valid for all $x_0, y_0, x_1, d \in \mathcal{H}$:
$$\begin{aligned}
\rho^2 \|x_0\|^2 - \|x_1\|^2 &= 2\gamma\rho\, I_{\mathrm{cyc}}^{(0)} + \frac{2\gamma\rho(1 - u)}{u}\, I_{y_0, x_1} + 2\gamma\rho\, I_{B,\mathrm{mon}} + \frac{\gamma\rho}{L}\, I_{B,\mathrm{Lip}} \\
&\quad + \frac{\rho}{u}\,\|x_1 - y_0 - \gamma d\|^2 + \rho(\rho - u)\left\|x_0 - \frac{1}{\alpha} y_0\right\|^2 + \frac{\rho - u}{u}\left\|x_1 - \frac{\rho}{\alpha} y_0\right\|^2.
\end{aligned} \tag{17}$$
Indeed, checking every monomial in $(x_0, y_0, x_1, d)$:
- $\|d\|^2$: since $I_{B,\mathrm{Lip}} = L^2\|x_0 - y_0\|^2 - \|d\|^2$, the RHS coefficient of $\|d\|^2$ is $-\frac{\gamma\rho}{L} + \frac{\rho}{u}\gamma^2 = -\frac{\gamma^2\rho}{u} + \frac{\gamma^2\rho}{u} = 0$.
- $\langle d, x_1 - y_0 \rangle$: $\frac{2\gamma\rho}{u} - \frac{2\gamma\rho}{u} = 0$.
- $\|x_0\|^2$: $\frac{\gamma\rho}{L} L^2 + \rho(\rho - u) = \rho u + \rho^2 - \rho u = \rho^2$.
- $\langle x_0, y_0 \rangle$: $2\rho - 2\rho u - \frac{2\rho(\rho - u)}{\alpha} = 2\rho(1 - u) - 2\rho(1 - u) = 0$ (since $\rho - u = (1 - u)\alpha$).
- $\|x_1\|^2$: $-2\rho - \frac{2\rho(1-u)}{u} + \frac{\rho}{u} + \frac{\rho - u}{u} = -\frac{2\rho}{u} + \frac{2\rho - u}{u} = -1$.
- $\langle y_0, x_1 \rangle$: $2\rho + \frac{4\rho(1-u)}{u} - \frac{2\rho}{u} - \frac{2\rho(\rho - u)}{u\alpha} = \frac{2\rho(1-u)}{u} - \frac{2\rho(1-u)}{u} = 0$.
- $\|y_0\|^2$: $-2\rho(1 + v) - \frac{2\rho(1-u)}{u} + \rho u + \frac{\rho}{u} + \frac{\rho(\rho - u)}{\alpha^2} + \frac{\rho^2(\rho - u)}{u \alpha^2}$. Using $\frac{\rho - u}{\alpha^2} = \frac{1 - u}{\alpha} = 1 - u + v$ and $\rho = 1 - v\alpha$, the sum simplifies to
  $$\rho\Big(-2 - 2v - \frac{2}{u} + 2 + u + \frac{1}{u} + (1 - u + v) + \frac{\rho(1 - u + v)}{u}\Big) = \rho\Big(1 - v - \frac{1}{u} + \frac{1 - u + uv}{u}\Big) = 0.$$
Every coefficient on the RHS of (17) is strictly positive for $u \in (0, 1), v > 0$, proving $\|x_1\| \le \rho \|x_0\|$. Setting $g \equiv 0$ and taking the 1D $C^{1,1}$ witness (7) attains equality.

**Proof of Part (b).** Let $a := v_A = \gamma\mu_A > 0$, $u = \gamma L \in (0, 1 + a)$, and $\rho_{\mathrm{ProxEG}}^2 := \frac{1 + a - u^2(1 - a)}{(1 + a)((1 + a)^2 - u^2)}$. Assign multipliers $\frac{2\gamma}{1+a}$ to $I_{\mathrm{cyc}}^{(\mu_A)}$ and $I_{B,\mathrm{mon}}$, and $\frac{\gamma^2}{(1+a)^2}$ to $I_{B,\mathrm{Lip}}$. Direct term-by-term verification establishes the **exact 2-square SOS identity** for all $x_0, y_0, x_1, d \in \mathcal{H}$:
$$\begin{aligned}
\rho_{\mathrm{ProxEG}}^2 \|x_0\|^2 - \|x_1\|^2 &= \frac{2\gamma}{1 + a}\big(I_{\mathrm{cyc}}^{(\mu_A)} + I_{B,\mathrm{mon}}\big) + \frac{\gamma^2}{(1 + a)^2} I_{B,\mathrm{Lip}} \\
&\quad + \left\|x_1 - y_0 - \frac{\gamma}{1 + a} d\right\|^2 + \left(1 - \frac{u^2}{(1 + a)^2}\right)\left\|y_0 - \frac{1 + a - u^2}{(1 + a)^2 - u^2} x_0\right\|^2.
\end{aligned} \tag{18}$$
Indeed, by (12) with $v_B = 0$, note $\frac{2\gamma}{1+a}(I_{\mathrm{cyc}}^{(\mu_A)} + I_{B,\mathrm{mon}}) = \frac{2}{1+a}\langle x_0, y_0 \rangle - 2\|y_0\|^2 + 2\langle y_0, x_1 \rangle - 2\|x_1\|^2 + \frac{2\gamma}{1+a}\langle d, x_1 - y_0 \rangle$ (since $1 + \frac{a}{2} + \frac{a}{2} = 1 + a$ cancels $1/(1+a)$ in $\|y_0\|^2$, $\|x_1\|^2$, and $\langle y_0, x_1 \rangle$!). Adding $\|x_1 - y_0 - \frac{\gamma}{1+a} d\|^2 + \frac{\gamma^2}{(1+a)^2}(L^2\|x_0 - y_0\|^2 - \|d\|^2)$ eliminates $x_1$ and $d$ completely (leaving $-\|x_1\|^2$ and $0 \cdot \|d\|^2$), and leaves on $(x_0, y_0)$:
$$\frac{u^2}{(1+a)^2}\|x_0\|^2 + \frac{2(1 + a - u^2)}{(1+a)^2}\langle x_0, y_0 \rangle - \left(1 - \frac{u^2}{(1+a)^2}\right)\|y_0\|^2.$$
Adding $\left(1 - \frac{u^2}{(1+a)^2}\right)\left\|y_0 - \frac{1 + a - u^2}{(1+a)^2 - u^2} x_0\right\|^2$ cancels $\|y_0\|^2$ and $\langle x_0, y_0 \rangle$ identically, leaving the $\|x_0\|^2$ coefficient
$$\frac{u^2}{(1+a)^2} + \frac{(1 + a - u^2)^2}{(1+a)^2((1+a)^2 - u^2)} = \frac{u^2((1+a)^2 - u^2) + (1+a-u^2)^2}{(1+a)^2((1+a)^2 - u^2)} = \frac{1 + a - u^2(1 - a)}{(1+a)((1+a)^2 - u^2)} = \rho_{\mathrm{ProxEG}}^2.$$
Since $u < 1 + a$, $1 - \frac{u^2}{(1+a)^2} > 0$, proving (14).

To prove $\rho_{\mathrm{ProxEG}}^2 < \rho_{\mathrm{FBF}}^2(\gamma; \mu_A, 0, L)$ for all $a > 0$ and $u \in (0, 1)$, write $u = \frac{1}{1 + t}$ with $t = \frac{1 - u}{u} > 0$. Clearing positive denominators, the difference $\rho_{\mathrm{FBF}}^2 - \rho_{\mathrm{ProxEG}}^2$ has the same sign as
$$(1 + t)^4 \Big[(1 - u + au)^2 (1+a)((1+a)^2 - u^2) - (1 - u + a)^2 (1 + a - u^2(1 - a))\Big]$$
$$= a^2 t^2(3 + 2t) + a^3 t(6 + 9t + 4t^2) + a^4(3 + 8t + 7t^2 + 2t^3) + a^5(1 + 2t + t^2) > 0,$$
where every single monomial has a strictly positive integer coefficient!

Finally, $\rho_{\mathrm{ProxEG}}^2 < 1 \iff 1 + a - u^2(1 - a) < (1 + a)^3 - (1 + a) u^2 \iff 2 a u^2 < a(1 + a)(2 + a) \iff u^2 < \frac{(1 + a)(2 + a)}{2}$, which is (15) (and automatically implies $u^2 < (1 + a)^2$). When $\mu_A \ge \sqrt{2}\,L$, $\frac{(1+a)(2+a)}{2} = 1 + \frac{3}{2}a + \frac{1}{2}a^2 \ge 1 + \frac{3}{\sqrt{2}}u + u^2 > u^2$ for all $\gamma > 0$, and dividing numerator and denominator of (14) by $\gamma^3$ gives $\lim_{\gamma \to \infty} \rho_{\mathrm{ProxEG}}^2 = \frac{L^2}{\mu_A^2 - L^2}$.

**Proof of Part (c).** Identify $\mathbb{R}^2 \cong \mathbb{C}$ with $J \leftrightarrow i$.
- *All-$\gamma$ divergence:* With $A = -(1 - \delta) L J$ and $B = L J$, let $\alpha := (1 - \delta) u$. Then $y_0 = \frac{1 - i u}{1 - i\alpha} x_0$.
  - For Tseng's FBF: $x_1^{\mathrm{FBF}} = y_0 + i u(x_0 - y_0) = \frac{1 - u^2 + u\alpha - i u}{1 - i\alpha} x_0$, so
    $$\left|\frac{x_1^{\mathrm{FBF}}}{x_0}\right|^2 = \frac{(1 - u^2 + u\alpha)^2 + u^2}{1 + \alpha^2} = 1 - \frac{(1 - u^2)(u - \alpha)^2}{1 + \alpha^2} = 1 - \frac{(1 - u^2)\delta^2 u^2}{1 + (1 - \delta)^2 u^2} < 1 \quad (u \in (0, 1)).$$
  - For Resolvent Korpelevich EG: $x_1^{\mathrm{EG}} = \frac{x_0 - i u y_0}{1 - i\alpha} = \frac{(1 - u^2) - i(\alpha + u)}{(1 - i\alpha)^2} x_0$, so
    $$r^2 = \frac{(1 - u^2)^2 + (u + \alpha)^2}{(1 + \alpha^2)^2} = 1 + \frac{u^4 - u^2 + 2u\alpha - \alpha^2 - \alpha^4}{(1 + \alpha^2)^2}.$$
    Substituting $\alpha = (1 - \delta) u$ gives $u^4 - u^2 + 2u^2(1 - \delta) - u^2(1 - \delta)^2 - u^4(1 - \delta)^4 = \delta u^2\big(u^2(4 - 6\delta + 4\delta^2 - \delta^3) - \delta\big)$. On $\delta \in [0, 1]$, the polynomial $p_0(\delta) := 4 - 6\delta + 4\delta^2 - \delta^3$ satisfies $p_0'(\delta) = -6 + 8\delta - 3\delta^2 = -3(\delta - 4/3)^2 - 2/3 < 0$, so $p_0(\delta)$ decreases strictly from $p_0(0) = 4$ to $p_0(1) = 1$. Hence for every $u > 0$ and every $\delta \in (0, \min(1, u^2))$, we have $u^2 p_0(\delta) > u^2 > \delta$, so $r^2 > 1$ and $\|x_k^{\mathrm{EG}}\| = r^k \|x_0\| \to \infty$.
- *Cocoercive-quadratic expansion cubic:* Set $A = \alpha J$, $t = \gamma\alpha$, $B = \operatorname{diag}(0, L)$, $u = \gamma L$, $q := 1 - u + u^2$. Then $R = (I + t J)^{-1} = \frac{1}{1+t^2}\begin{pmatrix} 1 & t \\ -t & 1 \end{pmatrix}$, $\gamma B = \operatorname{diag}(0, u)$, and
  $$T_{\mathrm{EG}}(u, t) = R\big(I - \gamma B R(I - \gamma B)\big) = \frac{1}{(1 + t^2)^2}\begin{pmatrix} 1 + (1+u)t^2 & t(q + t^2) \\ t(u - 1 - t^2) & q + t^2 \end{pmatrix}.$$
  Expanding $D(u, t) := (1 + t^2)^4 I - (1 + t^2)^4 T_{\mathrm{EG}}^\top T_{\mathrm{EG}}$ in powers of $t$ yields
  $$D(u, t) = \begin{pmatrix} (1 - u^2)t^2 + O(t^4) & -u q t + O(t^3) \\ -u q t + O(t^3) & (1 - q^2) + O(t^2) \end{pmatrix},$$
  with exact determinant expansion in $s = t^2$:
  $$\det D(u, t) = -u(u^3 - 2u^2 + 4u - 2)\, t^2 + (1 + 10u - 19u^2 + 8u^3 - 4u^4)\, t^4 + O(t^6).$$
  The derivative of $p(u) := u^3 - 2u^2 + 4u - 2$ is $3u^2 - 4u + 4 = 3(u - 2/3)^2 + 8/3 > 0$, with $p(0) = -2 < 0$ and $p(1) = 1 > 0$; thus $p$ has a unique real root $u_{\mathrm{exp}} \in (0, 1)$ ($u_{\mathrm{exp}} \approx 0.638896919$). We analyze all $u > 0$:
  - *Case $u \in (0, 1)$:* Here $q \in [3/4, 1)$ (attaining $3/4$ at $u = 1/2$), so $D_{11}(u, t) = (1 - q^2) + O(t^2) > 0$ for small $t > 0$. By Sylvester's criterion, $D(u, t)$ has a negative eigenvalue (equivalently $\|T_{\mathrm{EG}}(u, t)\|_2 > 1$) for small $t > 0$ iff $\det D(u, t) < 0$. This holds for $u \in (u_{\mathrm{exp}}, 1)$ (where $-u\, p(u) < 0$) and fails for $u \in (0, u_{\mathrm{exp}})$ (where $-u\, p(u) > 0$). At $u = u_{\mathrm{exp}}$, reducing the $t^4$ coefficient modulo $p(u) = 0$ gives
    $$1 + 10u - 19u^2 + 8u^3 - 4u^4 = (1 - u)(1 + 3u) - 4u\, p(u) = (1 - u_{\mathrm{exp}})(1 + 3u_{\mathrm{exp}}) > 0,$$
    so $\det D(u_{\mathrm{exp}}, t) > 0$ (and hence $\|T_{\mathrm{EG}}(u_{\mathrm{exp}}, t)\|_2 < 1$) for all sufficiently small $t > 0$.
  - *Case $u = 1$:* Here $q = 1$ and $p(1) = 1$, so $\det D(1, t) = -t^2 + O(t^4) < 0$ for all sufficiently small $t > 0$, forcing $D(1, t)$ to have a negative eigenvalue and hence $\|T_{\mathrm{EG}}(1, t)\|_2 > 1$.
  - *Case $u > 1$:* Here $q = 1 - u + u^2 > 1$, so $\|T_{\mathrm{EG}}(u, 0)\|_2 = \|\operatorname{diag}(1, q)\|_2 = q > 1$; by continuity at $t = 0$, $\|T_{\mathrm{EG}}(u, t)\|_2 > 1$ for all sufficiently small $t > 0$.

  Combining all three cases, $\|T_{\mathrm{EG}}(u, t)\|_2 > 1$ for all sufficiently small $t > 0$ if and only if $u > u_{\mathrm{exp}}$. $\blacksquare$

---

## 5. Theorem 4: Strict 2-Step Submultiplicativity of Tseng's FBF

### Theorem 4 (Strict 2-Step Submultiplicativity in Arbitrary Hilbert Spaces)

Let $\mathcal{H}$ be any nonzero real Hilbert space ($\dim(\mathcal{H}) \ge 1$), let $\mu_A \ge 0$, $L > 0$, $0 \le \mu_B < L$ with $\mu := \mu_A + \mu_B > 0$, and let $\gamma \in (0, 1/L)$. Let $x_0, x_1, x_2$ be two consecutive iterates of Tseng's FBF (FBF). Then
$$\sup_{\substack{A \in \mathcal{M}_{\mu_A}(\mathcal{H}) \\ B \in \mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H}) \\ x_0 \neq x^*}} \frac{\|x_2 - x^*\|}{\|x_0 - x^*\|} \le \rho_{2,\mathrm{SDP}}(\gamma; \mu_A, \mu_B, L) < \rho_{\mathrm{FBF}}(\gamma; \mu_A, \mu_B, L)^2, \tag{19}$$
where $\rho_{2,\mathrm{SDP}} := \sqrt{\max_{G \in \mathcal{G}} \|x_2\|^2}$ is the square root of the optimal value of the finite-dimensional 2-step pairwise PEP semidefinite program defined over the Gram set $\mathcal{G}$ below. At the degenerate boundary $\mu_B = L$, equality holds for all $K \ge 1$ via $B(x) = L x$, $A(x) = \mu_A x$.

#### Proof of Theorem 4

Shift so $x^* = 0$, $0 \in A(0)$, $B(0) = 0$, and normalize $\|x_0\| = 1$. Define the 8 vectors $v_0, \dots, v_7 := (x_0, y_0, b_0, b_{y_0}, y_1, b_1, b_{y_1}, x_2)$ (with $x_1 = y_0 + \gamma(b_0 - b_{y_0})$ and $x_2 = y_1 + \gamma(b_1 - b_{y_1})$ linearly dependent on the first 7). Let $\mathcal{G} \subset \mathbb{S}_+^7$ be the feasible set of all $7 \times 7$ positive semidefinite Gram matrices $G$ of $(x_0, y_0, b_0, b_{y_0}, y_1, b_1, b_{y_1})$ satisfying $G_{00} = \|x_0\|^2 = 1$ and all pairwise monotonicity / $L$-Lipschitz constraints of $A$ at $\{0, y_0, y_1\}$ and of $B$ at $\{0, x_0, y_0, x_1, y_1\}$.

**Step 1: Compactness of $\mathcal{G}$.**
From $\|x_0\| = 1$ and $\|B x - B(0)\| \le L \|x\|$, we have $\|b_0\| \le L$. From $\langle a_{y_0}, y_0 \rangle \ge \mu_A \|y_0\|^2$ with $\gamma a_{y_0} = x_0 - y_0 - \gamma b_0$, we get $(1 + \gamma\mu_A)\|y_0\|^2 \le \langle x_0 - \gamma b_0, y_0 \rangle \le (1 + \gamma L)\|y_0\|$, so $\|y_0\| \le \frac{1 + \gamma L}{1 + \gamma\mu_A}$. Hence $\|b_{y_0}\| \le L \|y_0\|$ and $\|x_1\| \le \|y_0\| + \gamma(\|b_0\| + \|b_{y_0}\|)$ are uniformly bounded. Repeating the identical estimate for Step 1 bounds $\|b_1\|, \|y_1\|, \|b_{y_1}\|$. Therefore $\operatorname{tr}(G)$ is uniformly bounded on $\mathcal{G}$, and since $\mathcal{G}$ is defined by closed linear inequalities and $G \succeq 0$, $\mathcal{G}$ is **compact** in $\mathbb{S}^7$.

**Step 2: Rigidity of Equality.**
Let $\rho_1 := \rho_{\mathrm{FBF}}(\gamma; \mu, L)$ and $\alpha := \frac{1 - \gamma L}{1 - \gamma L + \gamma\mu} \in (0, 1)$. For every $G \in \mathcal{G}$, applying Theorem 1's SOS identity (8) to Step 0 and Step 1 yields $\|x_2\|^2 \le \rho_1^2 \|x_1\|^2 \le \rho_1^4 \|x_0\|^2 = \rho_1^4$, so $\rho_{2,\mathrm{SDP}} \le \rho_1^2$. Since $\mathcal{G}$ is compact and $G \mapsto \|x_2\|^2$ is continuous, $\rho_{2,\mathrm{SDP}}^2$ is attained by some $G^* \in \mathcal{G}$, which realizes vectors $x_0, y_0, b_0, b_{y_0}, x_1, y_1, b_1, b_{y_1} \in \mathbb{R}^7$.

Suppose for contradiction that $\rho_{2,\mathrm{SDP}} = \rho_1^2$. Then $\|x_2\| = \rho_1 \|x_1\| = \rho_1^2 \|x_0\| = \rho_1^2$. Because **every** term on the right-hand side of (8) is nonnegative with strictly positive coefficients for $\gamma \in (0, 1/L), \mu > 0$, equality in Step 0 forces all five terms in (8) to vanish:
1. $y_0 = \alpha x_0$;
2. $b_0 - b_{y_0} = \frac{\gamma\mu L}{1 - \gamma L} y_0 = L(1 - \alpha) x_0$, and consequently $x_1 = y_0 + \gamma(b_0 - b_{y_0}) = (\alpha + \gamma L(1 - \alpha)) x_0 = \rho_1 x_0$;
3. $I_{B,\mathrm{mon}} = 0 \implies \langle b_{y_0}, y_0 \rangle = \mu_B \|y_0\|^2 \implies \langle b_{y_0}, x_0 \rangle = \mu_B \alpha \|x_0\|^2$;
4. Combining (2) and (3) gives $\langle b_0, x_0 \rangle = \big(L(1 - \alpha) + \mu_B \alpha\big)\|x_0\|^2$.

Applying the identical equality conditions to Step 1 (from $x_1 = \rho_1 x_0 \neq 0$) forces:
5. $\langle b_1, x_1 \rangle = \big(L(1 - \alpha) + \mu_B \alpha\big)\|x_1\|^2 \implies \langle b_1, x_0 \rangle = \rho_1\big(L(1 - \alpha) + \mu_B \alpha\big)\|x_0\|^2$.

**Step 3: Contradiction with $L$-Lipschitz Continuity Between $x_1$ and $y_0$.**
Notice $x_1 - y_0 = (\rho_1 - \alpha) x_0 = \gamma L(1 - \alpha) x_0 \neq 0$. Taking the inner product of $b_1 - b_{y_0}$ with $x_1 - y_0$ and dividing by $\|x_1 - y_0\|^2$ gives, by Cauchy–Schwarz,
$$\frac{\|b_1 - b_{y_0}\|}{\|x_1 - y_0\|} \ge \frac{\langle b_1 - b_{y_0}, x_1 - y_0 \rangle}{\|x_1 - y_0\|^2} = \frac{\rho_1\big(L(1 - \alpha) + \mu_B \alpha\big) - \mu_B \alpha}{\gamma L(1 - \alpha)} = \frac{\rho_1}{\gamma} - \frac{\mu_B \alpha(1 - \rho_1)}{\gamma L(1 - \alpha)}.$$
Using $1 - \rho_1 = \gamma\mu\alpha$, $1 - \alpha = \frac{\gamma\mu}{1 - \gamma L + \gamma\mu}$, and $\rho_1 - \gamma L = \frac{(1 - \gamma L)^2}{1 - \gamma L + \gamma\mu} = (1 - \gamma L)\alpha$, we have $\frac{1 - \rho_1}{1 - \alpha} = 1 - \gamma L$ and therefore
$$\frac{\|b_1 - b_{y_0}\|}{\|x_1 - y_0\|} \ge L + \frac{(1 - \gamma L)\alpha}{\gamma} - \frac{\mu_B \alpha(1 - \gamma L)}{\gamma L} = L + \frac{(1 - \gamma L)^2 (L - \mu_B)}{\gamma L (1 - \gamma L + \gamma\mu)} > L, \tag{20}$$
contradicting the $L$-Lipschitz constraint $\|b_1 - b_{y_0}\| \le L \|x_1 - y_0\|$ encoded in $\mathcal{G}$. Hence $\rho_{2,\mathrm{SDP}} < \rho_1^2$. Finally, when $\mu_B = L$, $\langle Bx - By, x - y \rangle \ge L\|x - y\|^2$ and $\|Bx - By\| \le L\|x - y\|$ force $B(x) = L x$, and with $A(x) = \mu_A x$, $x_{k+1} = \rho_1 x_k$ for all $k \ge 0$. $\blacksquare$

---

## 6. Verification Mapping, Honest Scope, and Open Frontier

**What `verify.py` Certifies (Exact Rational Arithmetic, Zero Floats/Asserts).** The companion script `verify.py` runs purely in Python 3 stdlib using `fractions.Fraction` and exact integer arithmetic (verified under `python3 -I -O verify.py`):
1. **Theorem 1 & Theorem 2 (Regime I & Universal Ceiling):** Exact rational $3 \times 3$ SOS / $LDL^\top$ matrix identity (6) & (8), exact positivity of the first pivot and nonnegativity of the second pivot for $\lambda \le \lambda_{\mathrm{crit}}$ (vanishing at $\lambda = \lambda_{\mathrm{crit}}$), exact verification of the 1D $C^{1,1}$ witness (7) across a broad grid of rational $(\mu_A, \mu_B, L, \gamma, \lambda)$, exact single-monomial identities for the classical gap (9) and normal-linear gaps (10), exact optimal Regime-I pair $(\gamma^{**}, \lambda^{**})$ on rational-square-root instances, exact universal contraction bound on $(0, \Lambda)$ and matching $A = N_{\{0\}}$ ceiling in Theorem 2(3), Remark 2.1's $\mu_B = L$ exact-rate counterexample beyond $\lambda_{\mathrm{crit}}$, and negative controls verifying $R_{11} < 0$ for $\lambda > \lambda_{\mathrm{crit}}$ and expansion for $\gamma > 1/L$.
2. **Theorem 3(a) & 3(b):** Exact rational $4 \times 4$ 3-square SOS identity (17) for Proximal/Projected Korpelevich EG ($\mu_A = 0, \mu_B > 0$), exact $4 \times 4$ 2-square SOS identity (18) for strongly convex Proximal Korpelevich EG ($\mu_A > 0, \mu_B = 0$) including beyond-$\gamma = 1/L$ instances ($\gamma L = 1$ and $\gamma L = 5$ at $\mu_A = 2L$), exact bivariate polynomial identity proving $\rho_{\mathrm{ProxEG}}^2 < \rho_{\mathrm{FBF}}^2$ with all 12 positive integer coefficients in $(a, t)$, exact rational verification of the strict gap witness at $a = 1, u = 9/10$ for the 3-point subdifferential (pairwise-plus-3-cyclic) PEP SDP (Open Question 2), and negative controls verifying that violating $\gamma L < 1 + \gamma\mu_A$ breaks the certificate pivot.
3. **Theorem 3(c):** Exact rational matrix iteration verification of all-$\gamma$ exponential divergence of (EG) vs. geometric convergence of (FBF) on $A = -(1 - \delta) L J, B = L J$ across tiny and large step sizes ($\gamma L \in \{1/100, 1/10, 1/2, 9/10, 99/100, 3/2\}$), exact rational strongly monotone ($\mu_B > 0$) divergence witness using the Pythagorean triple $(\mu_B/L, \sqrt{1 - (\mu_B/L)^2}) = (40/401, 399/401)$ at $\gamma L = 99/100, a/L = 1/2$, and exact rational verification of the cocoercive-quadratic expansion cubic $u^3 - 2u^2 + 4u - 2 = 0$ on both sides of $u_{\mathrm{exp}}$ as well as $u = 1$ and $u > 1$.
4. **Theorem 4:** Exact rational verification of the 2-step Lipschitz violation formula (20) across unconstrained and constrained $(\mu_A, \mu_B, L, \gamma)$ grids, plus exact attainment of $\rho_1^K$ at the boundary $\mu_B = L$.

**Honest Scope and Open Frontier.**
- All analytical quantifiers (all nonzero Hilbert spaces $\mathcal{H}$, all real parameters in the stated open/closed intervals, compactness in Theorem 4, spectral theorem in Theorem 1(4)) are proved analytically in Sections 2–5; `verify.py` verifies the exact algebraic/polynomial identities and finite rational witnesses over $\mathbb{Q}$.
- **Open Question 1 (Exact Contraction for RFBF Beyond $\lambda_{\mathrm{crit}}$):** For $\lambda \in (\lambda_{\mathrm{crit}}, \Lambda)$, the 2-square certificate (6) loses PSDness, though Theorem 2(3) guarantees uniform strict contraction on the entire interval $(0, \Lambda)$ and Remark 2.1 shows the 1D rate can remain exact beyond $\lambda_{\mathrm{crit}}$ when $\mu_B = L$. Determining the exact closed-form worst-case 1-step contraction factor of (RFBF) across $(\lambda_{\mathrm{crit}}, \Lambda)$ — and whether any second-regime pairwise PEP bound is globally interpolable — remains open.
- **Open Question 2 (Exact Tight Contraction Factor for Strongly Convex Proximal EG):** The 2-square upper bound (14), its strict dominance over $\rho_{\mathrm{FBF}}$ on $(0, 1/L)$, and its beyond-$1/L$ contraction region (15) in Theorem 3(b) hold unconditionally. However, (14) is **not** tight everywhere for the 3-point **one-cycle** PEP SDP — i.e., the SDP enforcing pairwise $\mu_A$-strong monotonicity of $A$ on $\{0, y_0, x_1\}$ **together with the 3-cycle strong monotonicity inequality (11)**, alongside pairwise monotonicity and $L$-Lipschitz continuity of $B$ on $\{0, x_0, y_0\}$ — and hence is also not tight everywhere for the strictly tighter **full subdifferential** PEP SDP (which additionally enforces the reverse 3-point cycle, i.e., all pairwise $\mu_A$-strongly convex subgradient interpolation inequalities with function values $g(0), g(y_0), g(x_1)$). (Without the 3-cycle inequality (11), the purely 2-monotone pairwise SDP does not even stay below (14), consistent with Theorem 3(c).) For example, at $a = \gamma\mu_A = 1$, $u = \gamma L = 9/10$, equality in the 2-square SOS identity (18) forces $y_0 = \frac{119}{319} x_0$ (with $\|x_0\| = 1$), $x_1 = y_0 + \frac{1}{2} d'$ (where $d' := \gamma d$), $\langle d', x_0 \rangle = \frac{81}{319}$, $\|d'_\perp\|^2 = \frac{81}{319}$, and $\langle \gamma b_y, x_0 \rangle = 0$ (from $I_{B,\mathrm{mon}} = 0$). Writing $x_{1,\perp} = \frac{1}{2} d'_\perp$, the $\mu_A$-strong monotonicity inequality of $A$ at $(x_1, 0)$ reads $\langle \gamma a_1, x_1 \rangle - a\|x_1\|^2 = -2\|x_{1,\perp}\|^2 - \langle \gamma b_y, x_{1,\perp} \rangle \ge 0$, which by Cauchy–Schwarz forces $\|\gamma b_y\| \ge 2\|x_{1,\perp}\| = \|d'_\perp\|$, i.e., $\|\gamma b_y\|^2 \ge \frac{81}{319}$. This contradicts $L$-Lipschitz continuity of $B$ on $(y_0, 0)$, which requires $\|\gamma b_y\|^2 \le u^2 \|y_0\|^2 = \frac{1147041}{10176100} < \frac{81}{319}$ (verified in `verify.py`). By compactness of the feasible Gram set of the 3-point one-cycle PEP SDP (which contains the feasible set of the full subdifferential PEP SDP), both SDP optimal values are strictly smaller than (14) at $(a, u) = (1, 9/10)$. Finding the exact tight contraction factor (both for the full subdifferential PEP SDP and for the operator class $\partial\mathcal{F}_{\mu_A, \infty} \times (\mathcal{M}_0 \cap \mathcal{L}_L)$) remains open.
- **Open Question 3 (Exact Closed-Form $K$-Step Contraction for $K \ge 2$):** Theorem 4 proves $\rho_2 < \rho_1^2$ strictly for all $\mu_B < L$; finding the exact closed-form $K$-step contraction factor (and asymptotic worst-case root factor $\lim_{K \to \infty} \rho_K^{1/K}$) of Tseng's FBF remains open.

---

## 7. References

1. P. Tseng, *A Modified Forward–Backward Splitting Method for Maximal Monotone Mappings*, SIAM Journal on Control and Optimization, 38(2):431–446, 2000. DOI: `10.1137/S0363012998338806`.
2. G. M. Korpelevich, *The extragradient method for finding saddle points and other problems*, Ekonomika i Matematicheskie Metody, 12(4):747–756, 1976.
3. R. T. Rockafellar, *Convex Analysis*, Princeton University Press, 1970 (Theorem 24.8, cyclic monotonicity of subdifferentials).
4. R. D. C. Monteiro and B. F. Svaiter, *Complexity of variants of Tseng's modified F-B splitting and Korpelevich's methods for hemivariational inequalities with applications to saddle-point and convex optimization problems*, SIAM Journal on Optimization, 21(4):1688–1720, 2011. DOI: `10.1137/100801652`.
5. H. H. Bauschke and P. L. Combettes, *Convex Analysis and Monotone Operator Theory in Hilbert Spaces*, 2nd ed., Springer, 2017.
6. E. K. Ryu, A. B. Taylor, C. Bergeling, and P. Giselsson, *Operator Splitting Performance Estimation: Tight contraction factors and optimal parameter selection*, SIAM Journal on Optimization, 30(3):2234–2271, 2020. `arXiv:1812.00146v3`.
7. Y. Malitsky and M. K. Tam, *A Forward–Backward Splitting Method for Monotone Inclusions Without Cocoercivity*, SIAM Journal on Optimization, 30(2):1451–1472, 2020. DOI: `10.1137/18M1207260`, `arXiv:1808.04162v4`.
8. R. I. Boţ, E. R. Csetnek, and P. T. Vuong, *The forward–backward–forward method from continuous and discrete perspective for pseudo-monotone variational inequalities in Hilbert spaces*, European Journal of Operational Research, 287(1):49–60, 2020. `arXiv:1808.08084v4`.
9. R. I. Boţ, M. Sedlmayer, and P. T. Vuong, *A Relaxed Inertial Forward–Backward–Forward Algorithm for Solving Monotone Inclusions with Application to GANs*, Journal of Machine Learning Research, 24(8):1–37, 2023.
10. E. Gorbunov, N. Loizou, and G. Gidel, *Extragradient Method: O(1/K) Last-Iterate Convergence for Monotone Variational Inequalities and Connections With Cocoercivity*, AISTATS 2022, PMLR 151:366–402, 2022.
11. Y. Cai, A. Oikonomou, and W. Zheng, *Tight Last-Iterate Convergence of the Extragradient and the Optimistic Gradient Descent-Ascent Algorithm for Constrained Monotone Variational Inequalities*, ICML 2022, `arXiv:2204.09228`.
12. E. Gorbunov, A. Taylor, and G. Gidel, *Last-Iterate Convergence of Optimistic Gradient Method for Monotone Variational Inequalities*, NeurIPS 2022, `arXiv:2205.08446`.
13. M. Upadhyaya, S. Banert, A. B. Taylor, and P. Giselsson, *Automated tight Lyapunov analysis for first-order methods*, Mathematical Programming, 209:133–170, 2025. DOI: `10.1007/s10107-024-02061-8`, `arXiv:2302.06713v3` (companion AutoLyap suite `arXiv:2506.24076v2`, `autolyap.github.io/concrete_algorithms/`).
14. Q. Tran-Dinh and N. Nguyen-Trung, *Revisiting Extragradient-Type Methods: Part 1—Generalizations and Sublinear Convergence Rates*, Computational Optimization and Applications, 94:141–210, 2026. DOI: `10.1007/s10589-025-00727-3`, `arXiv:2409.16859`.
15. M. Upadhyaya, P. Latafat, and P. Giselsson, *A Lyapunov analysis of Korpelevich's extragradient method with fast and flexible extensions*, Mathematical Programming (published online Jan. 28, 2026). DOI: `10.1007/s10107-025-02322-0`, `arXiv:2502.00119v2` (Remark 2.6 and Example B.2).
16. S. Lee and D. Kim, *Accelerated Algorithms for Stochastic Monotone Inclusions with Fixed Queries*, `arXiv:2609.35631`, 2026 (Lemma D.1).
