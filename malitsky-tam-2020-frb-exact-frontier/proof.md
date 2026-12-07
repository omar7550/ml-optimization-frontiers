# Exact Stability Frontier, Relaxation–Reflection Coupling Law, Three-Operator Sharpness, and Super-$\frac{1}{2L}$ R-Linear Convergence for Malitsky–Tam Forward–Reflected–Backward Splitting

## 1. Problem Formulation, Pedigree, and Summary of Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and induced norm $\|\cdot\|$. For $\mu \ge 0$, let $\mathcal{M}_\mu(\mathcal{H})$ denote the class of maximally monotone, $\mu$-strongly monotone set-valued operators $A \colon \mathcal{H} \rightrightarrows \mathcal{H}$, i.e.,
$$\langle u - v,\; x - y \rangle \ge \mu \|x - y\|^2 \qquad \forall (x, u), (y, v) \in \operatorname{gra}(A),$$
let $\mathcal{M}_\mu^{\mathrm{Lip}(L)}(\mathcal{H})$ denote the class of single-valued operators $B \colon \mathcal{H} \to \mathcal{H}$ that are $\mu$-strongly monotone and $L$-Lipschitz continuous ($L > 0$),
$$\|B x - B y\| \le L \|x - y\| \qquad \forall x, y \in \mathcal{H},$$
and let $\mathcal{C}_{1/L}(\mathcal{H})$ denote the class of $L^{-1}$-cocoercive operators $C \colon \mathcal{H} \to \mathcal{H}$ ($L > 0$),
$$\langle C x - C y,\; x - y \rangle \ge \frac{1}{L}\|C x - C y\|^2 \qquad \forall x, y \in \mathcal{H}.$$
For any $A \in \mathcal{M}_0(\mathcal{H})$ and $\lambda > 0$, the resolvent $J_{\lambda A} := (I + \lambda A)^{-1} \colon \mathcal{H} \to \mathcal{H}$ is single-valued with full domain.

In their landmark paper, **Yura Malitsky and Matthew K. Tam (2020)** (*SIAM Journal on Optimization* 30(2):1451–1472; DOI `10.1137/18M1207260`; `arXiv:1808.04162v4`; 370 OpenAlex / 305 Semantic Scholar / 232 Crossref / 203 OpenCitations citations as of December 2026) introduced the **Forward–Reflected–Backward (FRB)** splitting method for finding a zero of $A + B$ ($A \in \mathcal{M}_0(\mathcal{H})$, $B \in \mathcal{M}_0^{\mathrm{Lip}(L)}(\mathcal{H})$, $(A + B)^{-1}(0) \neq \varnothing$):
$$x_{k+1} = J_{\lambda A}\bigl(x_k - 2\lambda B x_k + \lambda B x_{k-1}\bigr), \tag{FRB}$$
requiring only **one** forward evaluation of $B$ and one resolvent evaluation of $A$ per iteration, while dropping cocoercivity of $B$. Throughout this manuscript, theorem and corollary numbers for Malitsky and Tam (2020) refer to the publicly accessible `arXiv:1808.04162v4` edition, which established four main constant-step-size results:
1. Weak Hilbert-space convergence of (FRB) for $\lambda \in (0, \frac{1}{2L})$ (`arXiv:1808.04162v4`, Corollary 2.6).
2. $R$-linear convergence when $A \in \mathcal{M}_{\mu_A}(\mathcal{H})$ ($\mu_A > 0$, $\mu_B = 0$) on the same unextended range $\lambda \in (0, \frac{1}{2L})$, with conservative Lyapunov rate $\alpha_{\mathrm{MT}} = \min\{1 + 4\lambda\mu_A - \frac{3}{4}\varepsilon,\, 1 + \frac{1}{2}\varepsilon\}$, $\varepsilon := \min\{\frac{1}{2} - \lambda L,\, 5\lambda\mu_A\}$ (`arXiv:1808.04162v4`, Theorem 2.9).
3. A relaxed inertial scheme (`arXiv:1808.04162v4`, Section 4, Theorem 4.3; see also Rieger & Tam, `arXiv:2001.07327`, eq. (16), who derive the coupled recurrence for $h > 0$ and note the prior convergence regime $h \in (0, 1]$) whose zero-inertia ($\alpha = 0$) specialization reads
   $$z_{k+1} = J_{\lambda A}\!\left(x_k - \lambda B x_k - \frac{\lambda}{\rho}(B x_k - B x_{k-1})\right), \qquad x_{k+1} = (1 - \rho) x_k + \rho z_{k+1}, \tag{R-FRB}$$
   proved only for **under-relaxation** $\rho \in (0, 1]$ under $\lambda < \min\{\frac{2 - \rho}{2L}, \frac{1}{\rho L}\}$.
4. A three-operator extension for $0 \in (A + B + C)(x)$ ($B \in \mathcal{M}_0^{\mathrm{Lip}(L_1)}$, $C \in \mathcal{C}_{1/L_2}$):
   $$x_{k+1} = J_{\lambda A}\bigl(x_k - 2\lambda B x_k + \lambda B x_{k-1} - \lambda C x_k\bigr), \tag{3-FRB}$$
   proved for $\lambda \in (0, \frac{2}{4 L_1 + L_2})$, i.e., $2\lambda L_1 + \frac{1}{2}\lambda L_2 < 1$ (`arXiv:1808.04162v4`, Theorem 5.2).

Recently, **Yekini Shehu** (`arXiv:2609.18373v1`, September 2026) resolved sharpness of the unrelaxed two-operator threshold $\lambda < \frac{1}{2L}$ via the matched-skew pair $A = L J$, $B = L J$ ($J(u, v) = (-v, u)$ on $\mathbb{R}^2$) and computed the exact curve $\lambda^\star(\gamma) = 1/\sqrt{(1 + \gamma)(3 - \gamma)}$ for $0 \le \gamma < 3$ (with $\lambda^\star(\gamma) = +\infty$ for $\gamma \ge 3$) and wider phase diagram for $A = a I + \gamma J, B = J$ at $\rho = 1, \theta = 1$. For the unconstrained ($A = 0$) two-weight optimistic/Popov recurrence, **Mokhtari, Ozdaglar, and Pattathil** (AISTATS 2020, Theorem 5) analyzed the exact $A = 0$ bilinear recurrence with $(\alpha, \beta) = (\lambda, \lambda\theta)$, **Alacaoglu, Böhm, and Malitsky** (*JMLR* 2023, §2.2) identified its fixed-step unconstrained GRAAL equivalence $\varphi = 1 + 1/\theta$, **de Montbrun and Renault** (`arXiv:2208.03085`) analyzed the $\theta = 1$ bilinear slice, and **Nguyen, Trinh, and Vuong** (`arXiv:2603.06442`, March 2026) established tightness of $\lambda < \frac{1}{\sqrt{3} L}$ for nonlinear $\theta = 1$ Popov / Optimistic Gradient. On the strongly monotone side, **Guillermo D'Esposito** (2022) studied variable-step FRB linear convergence (handling strong monotonicity of $B$ via a modified splitting), and **AutoLyap** (Upadhyaya et al., `arXiv:2506.24076`) includes fixed FRB as a numerical SDP Lyapunov template. For the $B = 0$ relaxed forward–backward endpoint, Combettes–Wajs (2005), Combettes–Yamada (2015), Giselsson–Moursi (2019), and Huang–Ryu–Yin (2019, sharp product-of-disks characterization) characterize the relaxation tradeoff.

Five fundamental structural questions about Malitsky–Tam FRB remained open:
1. **Relaxation–reflection coupling and over-relaxation:** In the general two-parameter relaxed-reflection family
   $$z_{k+1} = J_{\lambda A}\bigl(x_k - (1 + \theta)\lambda B x_k + \theta\lambda B x_{k-1}\bigr), \qquad x_{k+1} = (1 - \rho) x_k + \rho z_{k+1}, \tag{R-GFRB}$$
   is the coupling $\rho\theta = 1$ necessary, does over-relaxation $\rho \in (1, 2)$ converge globally on $\lambda L < \frac{2 - \rho}{2}$, and is $\lambda L < \frac{2 - \rho}{2}$ sharp for every $\rho \in (0, 2)$?
2. **Three-operator FRB sharpness and relaxation:** Is the entire Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 5.2) simplex line $2\lambda L_1 + \frac{1}{2}\lambda L_2 = 1$ sharp at every $(L_1, L_2) \neq (0, 0)$, and how does it behave under coupled relaxation $\rho \in (0, 2)$ and under restriction to symmetric convex gradients $C = \nabla f$?
3. **Why $\theta = 1$ is rigid for general $A \in \mathcal{M}_0$ yet flexible for $A = 0$ / symmetric $A = a I \ge 0$:** What is the exact $(\theta, \lambda L)$ linear stability frontier when $A = a I \ge 0$ (including generalized Popov/OGDA at $A = 0$), and which $\theta$ maximizes the admissible step size?
4. **Breaking $\lambda < \frac{1}{2L}$ and sharpening $R$-linear convergence under strong monotonicity:** When $A \in \mathcal{M}_{\mu_A}$ and $B \in \mathcal{M}_{\mu_B}^{\mathrm{Lip}(L)}$ with joint modulus $\mu := \mu_A + \mu_B > 0$, can (FRB) converge globally $R$-linearly *at and strictly beyond* $\lambda = \frac{1}{2L}$, and what closed-form nonlinear Lyapunov rate strictly beats Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 2.9) everywhere?

### Summary of Main Theorems

- **Theorem 1 (Complete $(\rho, \theta, \lambda L)$ Stability & Weak-Convergence Classification for R-GFRB):**
  1. *Unique coupling law:* Every $(\rho, \theta) \in \mathbb{R}^2$ outside the open hyperbola arc $\{(\rho, 1/\rho) : \rho \in (0, 2)\}$ — including naive uncoupled relaxation ($\theta = 1, \rho \neq 1$) and unrelaxed non-unit reflection ($\rho = 1, \theta \neq 1$) — admits **no** positive uniform step-size threshold $\bar{\lambda} > 0$, certified non-asymptotically by an explicit 2D skew-linear witness $A = g_{\mathrm{mid}} L J, B = L J$ (or $A = N_{\{0\}}, B = 0$ when $\rho \notin (0, 2)$).
  2. *Global weak Hilbert-space convergence across all $\rho \in (0, 2)$:* Along $\theta = 1/\rho$, (R-FRB) converges weakly in any real Hilbert space for all $\rho \in (0, 2)$ and $0 < \lambda L < \frac{2 - \rho}{2}$, extending Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 4.3 at $\alpha = 0$) across the entire over-relaxation interval $\rho \in (1, 2)$ via a monotone-term-free Lyapunov functional and removing the redundant $\frac{1}{\rho L}$ bound. At the boundary $\lambda L = \frac{2 - \rho}{2}$, iterates remain bounded with $\sum_{k=1}^\infty (\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|)^2 < \infty$.
  3. *Pointwise sharpness for every $\rho \in (0, 2)$:* On $A = \frac{\rho}{2-\rho} L J, B = L J$ (unique zero $x_\star = 0$), the exact cleared Jury polynomial is $\mathcal{J}(\rho, g^*(\rho), u) = \frac{4\rho u^2}{(2-\rho)^3}((2-\rho) - 2u)((2-\rho) + 2u)$, producing an exact period-4 rotation orbit $x_k = (-J)^k x_0$ at $\lambda L = \frac{2 - \rho}{2}$ and exponential divergence for all $\lambda L > \frac{2 - \rho}{2}$ (generalizing Shehu 2026 from $\rho = 1$ to all $\rho \in (0, 2)$).
- **Theorem 2 (Three-Operator FRB Relaxation, Exact Pointwise Sharpness of Malitsky–Tam Theorem 5.2, and Cocoercive–Symmetric Separation):**
  1. Coupled relaxed three-operator FRB ($\theta = 1/\rho$, $\rho \in (0, 2)$) converges weakly in any real Hilbert space whenever $2\lambda L_1 + \frac{1}{2}\lambda L_2 < 2 - \rho$.
  2. At $\rho = 1$ (Malitsky–Tam `arXiv:1808.04162v4`, Theorem 5.2), the frontier $2\lambda L_1 + \frac{1}{2}\lambda L_2 < 1$ is **exact at every single pair** $(L_1, L_2) \in \mathbb{R}_{\ge 0}^2 \setminus \{(0, 0)\}$ via the 2D triple $A = -L_1 J$, $B = -L_1 J$, $C = \frac{L_2}{2}(I - J)$: its exact cleared Jury determinant is $1 - s^2 - (s - 1)^2(2\lambda L_1 + 1)^2 < 0$ for all $s := 2\lambda L_1 + \frac{1}{2}\lambda L_2 > 1$, with exact period-4 orbit $z_1 = +i$ at $s = 1$.
  3. For all $\rho \in (0, 2)$, both endpoints ($L_2 = 0 \implies \lambda L_1 < \frac{2-\rho}{2}$; $L_1 = 0 \implies \lambda L_2 < 2(2-\rho)$) are sharp over general cocoercive $C \in \mathcal{C}_{1/L_2}$ (the latter via an explicit rational 2D cocoercive witness and exact polynomial identity (2.4), matching the Huang–Ryu–Yin 2019 product-of-disks obstruction at $c < 2$), whereas for $A = 0$ and symmetric convex gradients $C = \nabla f$ the $L_1 = 0$ threshold is $\lambda L_2 < \frac{2}{\rho}$ (exceeding $2(2-\rho)$ by $\frac{2(\rho - 1)^2}{\rho} > 0$ for $\rho \neq 1$). For $\rho \neq 1$ and $L_1, L_2 > 0$, we also exhibit an explicit 2D witness family whose period-4 instability locus $\frac{2b}{2-\rho} + \frac{\rho}{2} c = 1$ lies strictly outside $2b + \frac{1}{2} c = 2 - \rho$ (noting that determining the exact uniform linear/nonlinear stability frontier across all admissible triples for $\rho \neq 1$ with $L_1, L_2 > 0$ remains open).
- **Theorem 3 (Exact $A = a I \ge 0$ / Generalized-OGDA Linear Stability Frontier and Half-Golden-Ratio Maximizer):**
  In contrast to Theorem 1(a) (where $\theta = 1$ is unique for general $A \in \mathcal{M}_0$), when $A = a I$ ($a \ge 0$, including $A = 0$ Popov/OGDA) and $B$ is any normal linear $L$-Lipschitz monotone operator on $\mathbb{R}^d$ with $\ker(A + B) = \{0\}$ (unique zero $x_\star = 0$), (R-GFRB) at $\rho = 1$ is globally linearly stable **if and only if** $\theta > \frac{1}{2}$ and $0 < \lambda L < u_{\mathrm{OG}}(\theta) := \frac{1}{\theta}\sqrt{\frac{2\theta - 1}{2\theta + 1}}$. The step-size ceiling $u_{\mathrm{OG}}(\theta)$ attains its **unique global maximum** at half the golden ratio $\theta^* = \frac{1 + \sqrt{5}}{4} = \frac{\varphi}{2}$, with value $u_{\mathrm{OG}}(\theta^*) = 2\varphi^{-5/2} = \sqrt{10\sqrt{5} - 22} \approx 0.600566 > \frac{1}{\sqrt{3}} \approx 0.577350 = u_{\mathrm{OG}}(1)$.
- **Theorem 4 (Weighted-Cross-Term SOS Lyapunov Contraction and Explicit Super-$\frac{1}{2L}$ $R$-Linear Convergence):**
  For any nonlinear $(A, B) \in \mathcal{M}_{\mu_A}(\mathcal{H}) \times \mathcal{M}_{\mu_B}^{\mathrm{Lip}(L)}(\mathcal{H})$ with $\mu := \mu_A + \mu_B > 0$ ($q := \mu/L > 0$, $u := \lambda L > 0$), an exact zero-slack 3-square SOS identity for the $s$-weighted Lyapunov potential $V_k(s) := \|x_k - x_\star\|^2 - \frac{2\lambda}{s^2}\langle B x_k - B x_{k-1}, x_k - x_\star\rangle + \frac{s - u}{s^3}\|x_k - x_{k-1}\|^2$ proves $V_{k+1}(s) \le s^{-2} V_k(s)$ and $\|x_k - x_\star\| \le \sqrt{2 V_0(s)}\, s^{-k}$ whenever $s > \max(1, 2u)$ satisfies
  $$\Phi(s; u, q) := (1 + 2 q u - s^2)\, s(s - 2 u) - (s^2 - 1)^2 u^2 \ge 0.$$
  As immediate zero-slack corollaries:
  1. *Explicit super-$\frac{1}{2L}$ global convergence for every $q > 0$:* For every $u \in \bigl[\frac{1}{2}, \frac{4 + q}{8 + q}\bigr]$, setting $s = \frac{8 + 3q}{8 + q}$ certifies global nonlinear $R$-linear convergence with rate $\frac{8 + q}{8 + 3q} < 1$ (reaching $\lambda \to \frac{1}{L}$, double the classical $\frac{1}{2L}$ barrier, as $q \to \infty$).
  2. *Strict global domination over Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 2.9):* At every $(u, q) \in (0, \frac{1}{2}) \times (0, \infty)$, $\Phi(\sqrt{\alpha_{\mathrm{MT}}}; u, q) > \frac{3}{4}(\alpha_{\mathrm{MT}} - 1)^2 > 0$, so Theorem 4 yields a strictly faster contraction rate everywhere on $(0, \frac{1}{2L})$ in addition to handling $\mu_B > 0$ and $\lambda \ge \frac{1}{2L}$.
  3. *First-order efficiency per operator call:* As $q \to 0^+$, tuning $u = \frac{1}{2} - \frac{\sqrt{q}}{4}$ gives $r = 1 - \frac{q}{2} + \frac{q^{3/2}}{2} + O(q^2)$, so $r^2 = 1 - q + q^{3/2} + O(q^2)$ per two forward evaluations of $B$.

---

## 2. Preliminaries: Self-Contained Exact Schur–Cohn Factorization

Throughout, we identify $\mathbb{R}^2$ with $\mathbb{C}$ via $(x^{(1)}, x^{(2)}) \leftrightarrow x^{(1)} + i x^{(2)}$. Under this isomorphism, the $90^\circ$ counterclockwise rotation matrix $J := \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$ acts as multiplication by $i$: $J z = i z$. Every real scalar multiple $g J$ ($g \in \mathbb{R}$) is skew-adjoint ($\langle g J x, x \rangle = 0$ for all $x \in \mathbb{R}^2$) and continuous with full domain, hence belongs to $\mathcal{M}_0(\mathbb{R}^2)$ (maximally monotone), with $\|g J\| = |g|$ and resolvent $J_{\lambda(g J)} = (I + \lambda g J)^{-1} = \frac{1}{1 + (\lambda g)^2}(I - \lambda g J)$, corresponding to multiplication by $(1 + i \lambda g)^{-1}$ in $\mathbb{C}$.

### Lemma 2.1 (Exact Quadratic Schur–Cohn Identity)
Let $D, P, Q \in \mathbb{C}$ with $D \neq 0$, and let $z_1, z_2 \in \mathbb{C}$ be the two roots (counted with multiplicity) of $D z^2 + P z + Q = 0$. Define the cleared-denominator Schur–Cohn quantity
$$\mathcal{J}(D, P, Q) := \bigl(|D|^2 - |Q|^2\bigr)^2 - \bigl|P \bar{D} - \bar{P} Q\bigr|^2 \in \mathbb{R}.$$
Then the exact algebraic identity
$$\mathcal{J}(D, P, Q) = |D|^4 \bigl(1 - |z_1|^2\bigr)\bigl(1 - |z_2|^2\bigr)\, \bigl|1 - z_1 \bar{z}_2\bigr|^2 \tag{SC}$$
holds identically. Consequently:
1. **(Strict instability without a separate $|Q|/|D|$ check):** If $\mathcal{J}(D, P, Q) < 0$, then $(1 - |z_1|^2)(1 - |z_2|^2) < 0$, so **exactly one** root satisfies $|z_1| > 1$ and the other satisfies $|z_2| < 1$. In particular, the linear recurrence $D x_{k+1} + P x_k + Q x_{k-1} = 0$ initialized at $x_0 = 1$, $x_1 = z_1$ (in $\mathbb{C} \cong \mathbb{R}^2$) satisfies $x_k = z_1^k$ and $\|x_k\| = |z_1|^k \to +\infty$ exponentially.
2. **(Strict asymptotic stability):** If $|Q| < |D|$ and $\mathcal{J}(D, P, Q) > 0$, then $|z_1| < 1$ and $|z_2| < 1$, so every trajectory of $D x_{k+1} + P x_k + Q x_{k-1} = 0$ converges geometrically to $0$.

**Proof.** Set $p := P/D = -(z_1 + z_2)$ and $q := Q/D = z_1 z_2$. Dividing $\mathcal{J}(D, P, Q)$ by $|D|^4$ gives
$$(1 - |q|^2)^2 - |p - \bar{p} q|^2.$$
Using $p - \bar{p} q = -(z_1 + z_2) + (\bar{z}_1 + \bar{z}_2) z_1 z_2 = -z_1(1 - |z_2|^2) - z_2(1 - |z_1|^2)$, we expand directly:
$$\begin{aligned}
|p - \bar{p} q|^2 &= |z_1|^2(1 - |z_2|^2)^2 + |z_2|^2(1 - |z_1|^2)^2 + (z_1\bar{z}_2 + \bar{z}_1 z_2)(1 - |z_1|^2)(1 - |z_2|^2), \\
(1 - |z_1|^2|z_2|^2)^2 - |z_1|^2(1 - |z_2|^2)^2 - |z_2|^2(1 - |z_1|^2)^2 &= (1 - |z_1|^2)(1 - |z_2|^2)(1 + |z_1|^2|z_2|^2).
\end{aligned}$$
Indeed, the second equality is checked by writing $r_1 := |z_1|^2$, $r_2 := |z_2|^2$:
$$(1 - r_1 r_2)^2 - r_1(1 - r_2)^2 - r_2(1 - r_1)^2 = 1 - r_1 - r_2 + r_1 r_2 + r_1 r_2 - r_1^2 r_2 - r_1 r_2^2 + r_1^2 r_2^2 = (1 - r_1)(1 - r_2)(1 + r_1 r_2).$$
Subtracting $(z_1\bar{z}_2 + \bar{z}_1 z_2)(1 - r_1)(1 - r_2)$ yields
$$(1 - |q|^2)^2 - |p - \bar{p} q|^2 = (1 - |z_1|^2)(1 - |z_2|^2)\bigl(1 - z_1\bar{z}_2 - \bar{z}_1 z_2 + |z_1|^2|z_2|^2\bigr) = (1 - |z_1|^2)(1 - |z_2|^2)\,|1 - z_1\bar{z}_2|^2,$$
establishing (SC). For (1), $\mathcal{J} < 0$ implies $|1 - z_1\bar{z}_2|^2 > 0$ and $(1 - |z_1|^2)(1 - |z_2|^2) < 0$, so one factor is negative and the other positive. For (2), $|Q| < |D|$ gives $|z_1 z_2| = |Q/D| < 1$, so $\min(|z_1|, |z_2|) < 1$, and $(1 - |z_1|^2)(1 - |z_2|^2) > 0$ forces $\max(|z_1|, |z_2|) < 1$. $\square$

---

## 3. Theorem 1: Unique Coupling Law, Over-Relaxation $\rho \in (1, 2)$, and Full-Curve Exact Sharpness for Relaxed FRB

### Theorem 1
Consider the two-parameter Relaxed Generalized Forward–Reflected–Backward iteration (R-GFRB) for $0 \in (A + B)(x)$ with $A \in \mathcal{M}_0(\mathcal{H})$, $B \in \mathcal{M}_0^{\mathrm{Lip}(L)}(\mathcal{H})$ ($L > 0$), $(A + B)^{-1}(0) \neq \varnothing$, relaxation $\rho \in \mathbb{R}$, reflection weight $\theta \in \mathbb{R}$, and step size $\lambda > 0$. Set $u := \lambda L > 0$.

1. **(a) Unique Admissible Coupling Law ($\rho \in (0, 2)$ and $\rho\theta = 1$):**
   Suppose $(\rho, \theta) \notin \{(\rho, 1/\rho) : \rho \in (0, 2)\}$. Then there exists **no** uniform step-size ceiling $\bar{u} > 0$ guaranteeing convergence of (R-GFRB) over $\mathcal{M}_0(\mathbb{R}^2) \times \mathcal{M}_0^{\mathrm{Lip}(L)}(\mathbb{R}^2)$ for all $u \in (0, \bar{u})$. Explicitly:
   - If $\rho = 0$, $x_{k+1} = x_k$ stalls at any non-solution.
   - If $\rho < 0$ or $\rho \ge 2$, the pair $A = N_{\{0\}}$, $B = 0$ (unique zero $x_\star = 0$) gives $x_k = (1 - \rho)^k x_0$ for every $\lambda > 0$ (non-convergent period-2 oscillation at $\rho = 2$; exponential divergence for $\rho < 0$ or $\rho > 2$).
   - If $\rho \in (0, 2)$ and $\rho\theta \neq 1$, set
     $$g_{\mathrm{mid}}(\rho, \theta) := -1 + \frac{1 - \rho\theta}{2 - \rho} \neq -1,$$
     and take $A = g_{\mathrm{mid}} L J$, $B = L J$ on $\mathbb{R}^2$ (unique zero $x_\star = 0$). Then the cleared Schur–Cohn polynomial of (R-GFRB) has the exact form $\mathcal{J} = c_2 u^2 + c_4 u^4$ with
     $$c_2 = -\frac{\rho (1 - \rho\theta)^2}{2 - \rho} < 0.$$
     Hence for every $u > 0$ (if $c_4 \le 0$) or every $0 < u < \sqrt{-c_2 / c_4}$ (if $c_4 > 0$), Lemma 2.1(1) yields $|z_1(u)| > 1$, so $\|x_k\| \to +\infty$ exponentially. In particular, both naive uncoupled relaxation ($\theta = 1, \rho \neq 1$) and unrelaxed non-unit reflection ($\rho = 1, \theta \neq 1$) fail for arbitrarily small step sizes.

2. **(b) Global Weak Hilbert-Space Convergence Across All $\rho \in (0, 2)$ and Exact Boundary Regularity:**
   Suppose $\rho \in (0, 2)$, $\theta = 1/\rho$ (so (R-GFRB) becomes (R-FRB)), and $0 < \lambda L < \frac{2 - \rho}{2}$. Then for every real Hilbert space $\mathcal{H}$, every $(A, B) \in \mathcal{M}_0(\mathcal{H}) \times \mathcal{M}_0^{\mathrm{Lip}(L)}(\mathcal{H})$ with $(A + B)^{-1}(0) \neq \varnothing$, and every initial pair $(x_{-1}, x_0) \in \mathcal{H}^2$, the sequence $(x_k)_{k \ge 0}$ generated by (R-FRB) converges weakly to a point $x_\star \in (A + B)^{-1}(0)$.
   (The under-relaxed half $\rho \in (0, 1]$ recovers Malitsky & Tam `arXiv:1808.04162v4`, Theorem 4.3 at $\alpha = 0$ while eliminating its redundant $\frac{1}{\rho L}$ constraint; the over-relaxed half $\rho \in (1, 2)$ is new.)
   At the exact boundary $\lambda L = \frac{2 - \rho}{2}$, $(x_k)$ remains bounded and satisfies $\sum_{k=1}^\infty \bigl(\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|\bigr)^2 < \infty$.

3. **(c) Exact Pointwise Sharpness at Every $\rho \in (0, 2)$:**
   Along $\theta = 1/\rho$, for every $\rho \in (0, 2)$ and every $g \in \mathbb{R} \setminus \{-1\}$, the cleared Schur–Cohn polynomial of (R-FRB) on $A = g L J, B = L J$ (unique zero $x_\star = 0$) factors identically as
   $$\mathcal{J}(\rho, g, u) = \rho (g + 1)^2 u^2 \Bigl[(2 - \rho) + u^2\bigl((2 - \rho) g^2 - 2\rho g - (2 + \rho)\bigr)\Bigr]. \tag{1.1}$$
   The inner quadratic in $g$ attains its unique global minimum $-\frac{4}{2 - \rho}$ at
   $$g^*(\rho) := \frac{\rho}{2 - \rho} > 0,$$
   yielding, on the explicit 2D linear monotone inclusion $A = \frac{\rho}{2 - \rho} L J$, $B = L J$,
   $$\mathcal{J}\bigl(\rho, g^*(\rho), u\bigr) = \frac{4\rho u^2}{(2 - \rho)^3}\bigl((2 - \rho) - 2 u\bigr)\bigl((2 - \rho) + 2 u\bigr). \tag{1.2}$$
   Consequently:
   - At $u = \frac{2 - \rho}{2}$, the characteristic polynomial has exact simple unit-modulus root $z_1 = -i$ (with second root $z_2 = \frac{2 - \rho}{2 + i\rho}$, $|z_2|^2 = \frac{(2-\rho)^2}{4 + \rho^2} < 1$), generating the non-convergent period-4 rotation orbit $x_k = (-J)^k x_0$ of constant norm $\|x_k\| = \|x_0\| > 0$.
   - For every $u > \frac{2 - \rho}{2}$, $\mathcal{J}(\rho, g^*(\rho), u) < 0$, so Lemma 2.1(1) gives $|z_1| > 1$ and exponential divergence $\|x_k\| \to +\infty$.
   (At $\rho = 1$, $g^*(1) = 1$ and (1.1) specialize to Shehu 2026, Theorems 1–2.)

### Proof of Theorem 1

**Proof of (a).** The cases $\rho = 0$ and $\rho \notin [0, 2)$ are immediate from $x_{k+1} = (1 - \rho) x_k$ when $A = N_{\{0\}}$ ($J_{\lambda A} = 0$) and $B = 0$. Now suppose $\rho \in (0, 2)$ and $\rho\theta \neq 1$. On $\mathbb{R}^2 \cong \mathbb{C}$ with $A = g L J$, $B = L J$, the resolvent is $J_{\lambda A} = (1 + i u g)^{-1}$, so (R-GFRB) reads
$$x_{k+1} = (1 - \rho) x_k + \frac{\rho}{1 + i u g}\bigl(x_k - i(1 + \theta) u x_k + i \theta u x_{k-1}\bigr).$$
Multiplying by $D := 1 + i u g$ yields the characteristic equation $D z^2 + P z + Q = 0$ with
$$D = 1 + i u g, \qquad P = -\bigl(1 + i u K\bigr), \qquad K := (1 - \rho) g - \rho(1 + \theta), \qquad Q = -i\rho\theta u.$$
We compute the real and imaginary parts of $P \bar{D} - \bar{P} Q$:
$$\begin{aligned}
P \bar{D} &= -(1 + i u K)(1 - i u g) = -(1 + u^2 K g) + i u(g - K), \\
\bar{P} Q &= -(1 - i u K)(-i\rho\theta u) = u^2 \rho\theta K + i u \rho\theta, \\
P \bar{D} - \bar{P} Q &= -\bigl(1 + u^2 K(g + \rho\theta)\bigr) + i u\bigl(g - K - \rho\theta\bigr).
\end{aligned}$$
Meanwhile, $|D|^2 - |Q|^2 = 1 + u^2(g^2 - \rho^2\theta^2)$. Hence $\mathcal{J}(D, P, Q) = (|D|^2 - |Q|^2)^2 - |P\bar{D} - \bar{P} Q|^2$ has constant term $1 - 1 = 0$, no odd powers of $u$, and exact $u^2$-coefficient:
$$c_2(\rho, \theta, g) = 2(g^2 - \rho^2\theta^2) - 2 K(g + \rho\theta) - (g - K - \rho\theta)^2.$$
Observe that $g - K - \rho\theta = g - (1-\rho)g + \rho(1+\theta) - \rho\theta = \rho(g + 1)$ and $g - K = \rho(g + 1 + \theta)$. Expanding $c_2$:
$$\begin{aligned}
c_2(\rho, \theta, g) &= 2 g^2 - 2\rho^2\theta^2 - 2\bigl((1-\rho) g - \rho(1+\theta)\bigr)(g + \rho\theta) - \rho^2(g + 1)^2 \\
&= 2\rho g^2 + 2\rho g\bigl(1 + \theta - (1-\rho)\theta\bigr) + 2\rho^2\theta(1+\theta) - 2\rho^2\theta^2 - \rho^2(g^2 + 2g + 1) \\
&= \rho(2 - \rho) g^2 + \rho\bigl(2 + 2\rho\theta - 2\rho\bigr) g + \rho^2(2\theta - 1) \\
&= \rho(g + 1)\bigl[(2 - \rho) g + \rho(2\theta - 1)\bigr].
\end{aligned}$$
Evaluating at $g = g_{\mathrm{mid}} := -1 + \frac{1 - \rho\theta}{2 - \rho}$ gives $g_{\mathrm{mid}} + 1 = \frac{1 - \rho\theta}{2 - \rho} \neq 0$ and
$$(2 - \rho) g_{\mathrm{mid}} + \rho(2\theta - 1) = -(2 - \rho) + (1 - \rho\theta) + 2\rho\theta - \rho = -(1 - \rho\theta),$$
so
$$c_2(\rho, \theta, g_{\mathrm{mid}}) = -\frac{\rho(1 - \rho\theta)^2}{2 - \rho} < 0.$$
Since $\mathcal{J}(D, P, Q) = c_2 u^2 + c_4 u^4$, we obtain $\mathcal{J} < 0$ for all $u > 0$ when $c_4 \le 0$ and for all $0 < u < \sqrt{-c_2 / c_4}$ when $c_4 > 0$. By Lemma 2.1(1), $|z_1(u)| > 1$, so $\|x_k\| \to +\infty$ exponentially.

**Proof of (b).** Let $\rho \in (0, 2)$, $\theta = 1/\rho$, $0 < \lambda L \le \frac{2 - \rho}{2}$, and fix any $x_\star \in (A + B)^{-1}(0)$, so $-\lambda B x_\star \in \lambda A(x_\star)$. From $x_{k+1} = (1 - \rho) x_k + \rho z_{k+1}$ we have the exact vector identities
$$z_{k+1} - x_k = \frac{1}{\rho}(x_{k+1} - x_k), \qquad \rho(z_{k+1} - x_\star) = (x_{k+1} - x_\star) - (1 - \rho)(x_k - x_\star). \tag{1.3}$$
By definition of $z_{k+1} = J_{\lambda A}\bigl(x_k - \lambda B x_k - \frac{\lambda}{\rho}(B x_k - B x_{k-1})\bigr)$,
$$x_k - z_{k+1} - \lambda B x_k - \frac{\lambda}{\rho}(B x_k - B x_{k-1}) \in \lambda A(z_{k+1}).$$
By monotonicity of $A$ at $(z_{k+1}, x_\star)$, taking the inner product with $2\rho(z_{k+1} - x_\star)$ gives
$$0 \le 2\rho\langle x_k - z_{k+1},\; z_{k+1} - x_\star \rangle - 2\lambda\rho\langle B x_k - B x_\star,\; z_{k+1} - x_\star \rangle - 2\lambda\langle B x_k - B x_{k-1},\; z_{k+1} - x_\star \rangle. \tag{1.4}$$
We rewrite each of the three terms using (1.3):
1. First term: since $\rho(x_k - z_{k+1}) = x_k - x_{k+1}$ and $z_{k+1} - x_\star = (x_{k+1} - x_\star) + \frac{1 - \rho}{\rho}(x_{k+1} - x_k)$,
   $$\begin{aligned}
   2\rho\langle x_k - z_{k+1},\; z_{k+1} - x_\star \rangle &= 2\langle x_k - x_{k+1},\; x_{k+1} - x_\star \rangle - \frac{2(1 - \rho)}{\rho}\|x_{k+1} - x_k\|^2 \\
   &= \|x_k - x_\star\|^2 - \|x_{k+1} - x_\star\|^2 - \frac{2 - \rho}{\rho}\|x_{k+1} - x_k\|^2.
   \end{aligned}$$
2. Second term: by (1.3),
   $$\begin{aligned}
   -2\lambda\rho\langle B x_k - B x_\star,\; z_{k+1} - x_\star \rangle
   &= -2\lambda\langle B x_k - B x_\star,\; x_{k+1} - x_\star \rangle + 2\lambda(1 - \rho)\langle B x_k - B x_\star,\; x_k - x_\star \rangle \\
   &= -2\lambda\langle B x_{k+1} - B x_\star,\; x_{k+1} - x_\star \rangle + 2\lambda\langle B x_{k+1} - B x_k,\; x_{k+1} - x_\star \rangle \\
   &\quad + 2\lambda(1 - \rho)\langle B x_k - B x_\star,\; x_k - x_\star \rangle.
   \end{aligned}$$
3. Third term: using $z_{k+1} - x_\star = (x_k - x_\star) + \frac{1}{\rho}(x_{k+1} - x_k)$,
   $$-2\lambda\langle B x_k - B x_{k-1},\; z_{k+1} - x_\star \rangle = -2\lambda\langle B x_k - B x_{k-1},\; x_k - x_\star \rangle - \frac{2\lambda}{\rho}\langle B x_k - B x_{k-1},\; x_{k+1} - x_k \rangle.$$
Define the nonnegative monotonicity gap $b_k := 2\lambda\langle B x_k - B x_\star,\; x_k - x_\star \rangle \ge 0$. Using Cauchy–Schwarz and $L$-Lipschitzness of $B$,
$$\begin{aligned}
-\frac{2\lambda}{\rho}\langle B x_k - B x_{k-1},\; x_{k+1} - x_k \rangle
&\le \frac{2\lambda L}{\rho}\|x_k - x_{k-1}\|\|x_{k+1} - x_k\| \\
&= \frac{\lambda L}{\rho}\|x_k - x_{k-1}\|^2 + \frac{\lambda L}{\rho}\|x_{k+1} - x_k\|^2 - \frac{\lambda L}{\rho}\bigl(\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|\bigr)^2.
\end{aligned}$$
Substituting all three identities into (1.4) yields the **master one-step inequality** valid for ALL $\rho \in (0, 2)$:
$$\begin{aligned}
&\|x_{k+1} - x_\star\|^2 - 2\lambda\langle B x_{k+1} - B x_k,\; x_{k+1} - x_\star \rangle + \frac{\lambda L}{\rho}\|x_{k+1} - x_k\|^2 + b_{k+1} \\
&\quad \le \|x_k - x_\star\|^2 - 2\lambda\langle B x_k - B x_{k-1},\; x_k - x_\star \rangle + \frac{\lambda L}{\rho}\|x_k - x_{k-1}\|^2 + (1 - \rho) b_k \\
&\qquad - \frac{2 - \rho - 2\lambda L}{\rho}\|x_{k+1} - x_k\|^2 - \frac{\lambda L}{\rho}\bigl(\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|\bigr)^2.
\end{aligned} \tag{1.5}$$
We now separate the two relaxation regimes using the exact sign of $1 - \rho$:
- **Over-relaxation ($\rho \in [1, 2)$):** Here $1 - \rho \le 0$, so $(1 - \rho) b_k \le 0$ and $b_{k+1} \ge 0$. Define the monotone-term-free Lyapunov functional
  $$V_k(x_\star) := \|x_k - x_\star\|^2 - 2\lambda\langle B x_k - B x_{k-1},\; x_k - x_\star \rangle + \frac{\lambda L}{\rho}\|x_k - x_{k-1}\|^2.$$
  Then (1.5) gives immediately
  $$V_{k+1}(x_\star) \le V_k(x_\star) - \frac{2 - \rho - 2\lambda L}{\rho}\|x_{k+1} - x_k\|^2 - \frac{\lambda L}{\rho}\bigl(\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|\bigr)^2 - b_{k+1} - (\rho - 1) b_k. \tag{1.6a}$$
- **Under-relaxation ($\rho \in (0, 1)$):** Here $1 - \rho > 0$. Writing $b_{k+1} = (1 - \rho) b_{k+1} + \rho b_{k+1}$ and defining
  $$V_k(x_\star) := \|x_k - x_\star\|^2 + (1 - \rho) b_k - 2\lambda\langle B x_k - B x_{k-1},\; x_k - x_\star \rangle + \frac{\lambda L}{\rho}\|x_k - x_{k-1}\|^2,$$
  (1.5) gives
  $$V_{k+1}(x_\star) \le V_k(x_\star) - \frac{2 - \rho - 2\lambda L}{\rho}\|x_{k+1} - x_k\|^2 - \frac{\lambda L}{\rho}\bigl(\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|\bigr)^2 - \rho b_{k+1}. \tag{1.6b}$$

**Uniform coercivity across ALL $\rho \in (0, 2)$:** For any $\rho \in (0, 2)$ and $\lambda L \le \frac{2 - \rho}{2}$, observe that
$$1 - \rho \lambda L \ge 1 - \frac{\rho(2 - \rho)}{2} = \frac{1 + (\rho - 1)^2}{2} \ge \frac{1}{2} > 0,$$
so Malitsky–Tam's second constraint $\lambda < \frac{1}{\rho L}$ is automatically redundant. By $L$-Lipschitzness of $B$ and completing the square,
$$\begin{aligned}
V_k(x_\star) &\ge \|x_k - x_\star\|^2 - 2\lambda L \|x_k - x_{k-1}\|\|x_k - x_\star\| + \frac{\lambda L}{\rho}\|x_k - x_{k-1}\|^2 \\
&= (1 - \rho\lambda L)\|x_k - x_\star\|^2 + \frac{\lambda L}{\rho}\bigl(\|x_k - x_{k-1}\| - \rho\|x_k - x_\star\|\bigr)^2 \\
&\ge \frac{1}{2}\|x_k - x_\star\|^2.
\end{aligned} \tag{1.7}$$
In particular, at the boundary $\lambda L = \frac{2 - \rho}{2}$, (1.6a)–(1.6b) and (1.7) immediately imply $(V_k(x_\star))$ is nonincreasing and bounded below by $\frac{1}{2}\|x_k - x_\star\|^2$, hence $(x_k)$ is bounded and $\sum_{k=1}^\infty (\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|)^2 < \infty$.

Now assume strict interior step size $0 < \lambda L < \frac{2 - \rho}{2}$. Summing (1.6a) or (1.6b) over $k \ge 0$ yields:
1. $(V_k(x_\star))$ is nonincreasing and convergent for every $x_\star \in (A + B)^{-1}(0)$, and $(x_k)$ is bounded by (1.7).
2. $\sum_{k=0}^\infty \|x_{k+1} - x_k\|^2 < \infty$, hence $\|x_{k+1} - x_k\| \to 0$, $\|z_{k+1} - x_k\| = \frac{1}{\rho}\|x_{k+1} - x_k\| \to 0$, and $\|B x_k - B x_{k-1}\| \le L\|x_k - x_{k-1}\| \to 0$.
3. $\sum_{k=0}^\infty b_{k+1} < \infty$ in **both** regimes (since the coefficient of $b_{k+1}$ in (1.6a) is $-1$ and in (1.6b) is $-\rho < 0$), so $b_k = 2\lambda\langle B x_k - B x_\star, x_k - x_\star \rangle \to 0$.
4. Combining (1)–(3) with the boundedness of $(x_k)$, the cross term $-2\lambda\langle B x_k - B x_{k-1}, x_k - x_\star\rangle \to 0$, the increment term $\frac{\lambda L}{\rho}\|x_k - x_{k-1}\|^2 \to 0$, and (when $\rho \in (0, 1)$) $(1 - \rho) b_k \to 0$. Therefore $\lim_{k \to \infty} \|x_k - x_\star\|^2 = \lim_{k \to \infty} V_k(x_\star)$ exists for every $x_\star \in (A + B)^{-1}(0)$.
5. Rewriting the resolvent inclusion as
   $$\frac{1}{\lambda\rho}(x_k - x_{k+1}) - \frac{1}{\rho}(B x_k - B x_{k-1}) + \bigl(B z_{k+1} - B x_k\bigr) \in (A + B)(z_{k+1}),$$
   the left-hand side converges strongly to $0$ since $\|B z_{k+1} - B x_k\| \le L\|z_{k+1} - x_k\| \to 0$. Because $A$ is maximally monotone and $B$ is monotone continuous with $\operatorname{dom}(B) = \mathcal{H}$, $A + B$ is maximally monotone (Bauschke–Combettes 2017, Corollary 25.5(i)), so its graph is sequentially closed in the weak $\times$ strong topology. Hence every weak sequential cluster point $\bar{x}$ of $(x_k)$ (which is also a weak cluster point of $(z_{k+1})$ since $z_{k+1} - x_k \to 0$) belongs to $(A + B)^{-1}(0)$. By Opial's Lemma (1967), $(x_k)$ converges weakly to a point in $(A + B)^{-1}(0)$.

**Proof of (c).** Setting $\rho\theta = 1$ in the computation of part (a) gives $K = (1 - \rho) g - \rho - 1$, $P\bar{D} - \bar{P} Q = -(1 + u^2 K(g + 1)) + i u \rho(g + 1)$, and $|D|^2 - |Q|^2 = 1 + u^2(g^2 - 1)$. Substituting directly into $\mathcal{J}(D, P, Q) = (|D|^2 - |Q|^2)^2 - |P\bar{D} - \bar{P} Q|^2$:
- The $u^2$-coefficient is $c_2(\rho, 1/\rho, g) = \rho(g + 1)[(2 - \rho) g + (2 - \rho)] = \rho(2 - \rho)(g + 1)^2$.
- The $u^4$-coefficient is
  $$\begin{aligned}
  c_4(\rho, 1/\rho, g) &= (g^2 - 1)^2 - K^2(g + 1)^2 = (g + 1)^2\bigl[(g - 1)^2 - \bigl((1 - \rho) g - (\rho + 1)\bigr)^2\bigr] \\
  &= (g + 1)^2\bigl[(g - 1) - (1 - \rho) g + (\rho + 1)\bigr]\bigl[(g - 1) + (1 - \rho) g - (\rho + 1)\bigr] \\
  &= \rho (g + 1)^2 (g + 1)\bigl[(2 - \rho) g - (2 + \rho)\bigr] \\
  &= \rho (g + 1)^2\bigl[(2 - \rho) g^2 - 2\rho g - (2 + \rho)\bigr].
  \end{aligned}$$
  Combining $c_2$ and $c_4$ yields (1.1) identically.
Completing the square in $g$ for $\rho \in (0, 2)$,
$$(2 - \rho) g^2 - 2\rho g - (2 + \rho) = (2 - \rho)\left(g - \frac{\rho}{2 - \rho}\right)^2 - \frac{4}{2 - \rho},$$
whose unique minimum $-\frac{4}{2 - \rho}$ is attained at $g^*(\rho) = \frac{\rho}{2 - \rho}$ (with $g^*(\rho) + 1 = \frac{2}{2 - \rho} > 0$). Substituting $g = g^*(\rho)$ into (1.1) yields (1.2). At $u = \frac{2 - \rho}{2}$ and $g = g^*(\rho)$, we have $u g^*(\rho) = \frac{\rho}{2}$ and $u K = (1 - \rho)\frac{\rho}{2} - (\rho + 1)\frac{2 - \rho}{2} = -1$, so the characteristic equation becomes
$$\left(1 + i\frac{\rho}{2}\right) z^2 - (1 - i) z - i\frac{2 - \rho}{2} = 0,$$
which factors explicitly as
$$\left(1 + i\frac{\rho}{2}\right)(z + i)\left(z - \frac{2 - \rho}{2 + i\rho}\right) = 0.$$
Hence $z_1 = -i$ is a simple unit-modulus root generating the period-4 orbit $x_k = (-J)^k x_0$ (while $|z_2|^2 = \frac{(2-\rho)^2}{4 + \rho^2} < 1$). For every $u > \frac{2 - \rho}{2}$, (1.2) gives $\mathcal{J}(\rho, g^*(\rho), u) < 0$, so Lemma 2.1(1) yields $|z_1| > 1$ and exponential divergence. $\square$

---

## 4. Theorem 2: Three-Operator FRB — Relaxation Extension, Complete Pointwise Sharpness of Malitsky–Tam Theorem 5.2, and Cocoercive–Symmetric Separation

Consider the three-operator monotone inclusion $0 \in (A + B + C)(x)$, where $A \in \mathcal{M}_0(\mathcal{H})$, $B \in \mathcal{M}_0^{\mathrm{Lip}(L_1)}(\mathcal{H})$ ($L_1 \ge 0$), $C \in \mathcal{C}_{1/L_2}(\mathcal{H})$ ($L_2 \ge 0$, with the convention $C \equiv 0$ when $L_2 = 0$), and $(A + B + C)^{-1}(0) \neq \varnothing$. The Coupled Relaxed Three-Operator FRB iteration ($\rho \in (0, 2)$, $\theta = 1/\rho$) is
$$z_{k+1} = J_{\lambda A}\!\left(x_k - \lambda B x_k - \frac{\lambda}{\rho}(B x_k - B x_{k-1}) - \lambda C x_k\right), \qquad x_{k+1} = (1 - \rho) x_k + \rho z_{k+1}. \tag{R-3FRB}$$
At $\rho = 1$, (R-3FRB) is precisely Malitsky & Tam (`arXiv:1808.04162v4`, Theorem 5.2), eq. (3-FRB).

### Theorem 2
Set $b := \lambda L_1 \ge 0$ and $c := \lambda L_2 \ge 0$.

1. **(a) Global Weak Hilbert-Space Convergence for All $\rho \in (0, 2)$:**
   If $\rho \in (0, 2)$ and
   $$2 b + \frac{1}{2} c < 2 - \rho \qquad \text{(equivalently } \lambda < \frac{2(2 - \rho)}{4 L_1 + L_2} \text{ when } 4 L_1 + L_2 > 0\text{, or any } \lambda > 0 \text{ when } L_1 = L_2 = 0\text{)}, \tag{2.1}$$
   then $(x_k)$ generated by (R-3FRB) converges weakly in any real Hilbert space $\mathcal{H}$ to a zero $x_\star \in (A + B + C)^{-1}(0)$.

2. **(b) Complete Pointwise Sharpness of Malitsky–Tam Theorem 5.2 ($\rho = 1$):**
   For **every** pair $(L_1, L_2) \in \mathbb{R}_{\ge 0}^2 \setminus \{(0, 0)\}$, consider on $\mathbb{R}^2$ the linear triple
   $$A = -L_1 J, \qquad B = -L_1 J, \qquad C = \frac{L_2}{2}(I - J). \tag{2.2}$$
   Then $A \in \mathcal{M}_0(\mathbb{R}^2)$, $B \in \mathcal{M}_0^{\mathrm{Lip}(L_1)}(\mathbb{R}^2)$, $C$ satisfies exact cocoercivity equality $L_2\langle C x, x \rangle = \|C x\|^2$ (so $C \in \mathcal{C}_{1/L_2}(\mathbb{R}^2)$ when $L_2 > 0$, and $C \equiv 0$ when $L_2 = 0$), and $(A + B + C)^{-1}(0) = \{0\}$ uniquely. Writing $s := 2 b + \frac{1}{2} c$, the cleared Schur–Cohn polynomial of (3-FRB) ($\rho = 1$) equals identically
   $$\mathcal{J}_3(b, c) = 1 - s^2 - (s - 1)^2 (2 b + 1)^2. \tag{2.3}$$
   Consequently:
   - At every boundary point $2\lambda L_1 + \frac{1}{2}\lambda L_2 = 1$ ($s = 1$), $z_1 = +i$ is an exact simple unit-modulus root (with $z_2 = \frac{b}{1 - i b}$, $|z_2| < 1$), generating the non-convergent period-4 orbit $x_k = J^k x_0$.
   - For every $2\lambda L_1 + \frac{1}{2}\lambda L_2 > 1$ ($s > 1$), $\mathcal{J}_3(b, c) < 0$, so Lemma 2.1(1) gives $|z_1| > 1$ and exponential divergence $\|x_k\| \to +\infty$.

3. **(c) Endpoint Sharpness for All $\rho \in (0, 2)$, Cocoercive–Symmetric Separation, and Generalized Period-4 Instability Locus for $\rho \neq 1$:**
   - *Endpoint $L_2 = 0$:* Sharp at $\lambda L_1 < \frac{2 - \rho}{2}$ for every $\rho \in (0, 2)$ by Theorem 1(c).
   - *Endpoint $L_1 = 0$ (relaxed forward–backward):* The bound $\lambda L_2 < 2(2 - \rho)$ is sharp over $\mathcal{M}_0(\mathbb{R}^2) \times \mathcal{C}_{1/L_2}(\mathbb{R}^2)$ for every $\rho \in (0, 2)$ (giving an explicit rational 2D cocoercive witness and exact polynomial identity complementing the averagedness/product-of-disks relaxation characterizations of Combettes–Yamada 2015, Giselsson–Moursi 2019, and Huang–Ryu–Yin 2019). Explicitly, for any $c = \lambda L_2 > 2(2 - \rho)$ and any $\varepsilon > 0$, taking $A = \frac{g}{\lambda} J$ with $g := \frac{c(\rho - 1)}{2 - \rho}\varepsilon$ and $C := L_2 \frac{\varepsilon(\varepsilon I + J)}{1 + \varepsilon^2} \in \mathcal{C}_{1/L_2}(\mathbb{R}^2)$ (unique zero $x_\star = 0$), the linear multiplier $M = (1 - \rho) + \rho(1 + i g)^{-1}(1 - \lambda C)$ satisfies the exact polynomial identity
     $$(2 - \rho)^2(1 + \varepsilon^2)^2(1 + g^2)\bigl(|M|^2 - 1\bigr) = \rho c (2 - \rho)\varepsilon^2\Bigl[\bigl(c - 2(2 - \rho)\bigr) + (2 - \rho)(\rho c - 2)\varepsilon^2 - c(1 - \rho)^2\varepsilon^4\Bigr], \tag{2.4}$$
     which is strictly positive for all sufficiently small $\varepsilon > 0$ (e.g., $\varepsilon > 0$ rational satisfying $(2-\rho)\max(0, 2 - \rho c)\varepsilon^2 + c(1 - \rho)^2\varepsilon^4 < c - 2(2 - \rho)$), giving exponential divergence $\|x_k\| = |M|^k \|x_0\| \to +\infty$. (At equality $c = 2(2 - \rho)$, at $\rho = 1$ this family yields a non-convergent unit-modulus rotation for every $\varepsilon > 0$, while for $\rho \neq 1$ it certifies strict divergence for every $c > 2(2 - \rho)$.)
   - *Cocoercive vs. symmetric-gradient separation at $L_1 = 0$, $A = 0$:* When $A = 0$ and $C = \nabla f$ is restricted to gradients of $L_2$-smooth convex functions (self-adjoint in the linear case), the exact threshold is $\lambda L_2 < \frac{2}{\rho}$, which strictly exceeds $2(2 - \rho)$ for every $\rho \in (0, 2) \setminus \{1\}$ by the exact positive gap
     $$\frac{2}{\rho} - 2(2 - \rho) = \frac{2(\rho - 1)^2}{\rho} > 0.$$
   - *Period-4 instability locus of a 2D witness family for $\rho \neq 1$, $L_1, L_2 > 0$:* Along the explicit 2D linear family $A = \frac{\gamma}{\lambda} J$, $B = L_1 J$, $C = \frac{L_2}{2}(I + J)$ with $\gamma = 1 - b - \frac{\rho c}{2}$, the unit-modulus root $z = -i$ occurs along the line
     $$\frac{2 b}{2 - \rho} + \frac{\rho}{2} c = 1 \qquad \Longleftrightarrow \qquad c = \frac{2(2 - \rho - 2 b)}{\rho(2 - \rho)} > 2(2 - \rho - 2 b) \qquad \forall\,\rho \in (0, 2) \setminus \{1\},\; b \in \bigl[0, \tfrac{2-\rho}{2}\bigr),$$
     since $\rho(2 - \rho) = 1 - (\rho - 1)^2 < 1$. This exhibits a non-convergent period-4 orbit along that line for this witness family; it does **not** by itself prove stability of all admissible linear triples between the two lines, and determining the exact uniform linear and nonlinear stability boundary in the interior $L_1, L_2 > 0$ for $\rho \neq 1$ remains open.

### Proof of Theorem 2

**Proof of (a).** When $L_1 = L_2 = 0$, $B$ is $0$-Lipschitz (hence constant, $B \equiv b_0 \in \mathcal{H}$) and $C \equiv 0$, so $B x_k - B x_{k-1} = 0$ and absorbing the constant shift into $\widetilde{A} := A + b_0 \in \mathcal{M}_0(\mathcal{H})$ reduces (R-3FRB) to the classical relaxed proximal point algorithm $x_{k+1} = (1 - \rho) x_k + \rho J_{\lambda \widetilde{A}}(x_k)$ (noting $J_{\lambda A}(x - \lambda b_0) = J_{\lambda \widetilde{A}}(x)$), which converges weakly for all $\lambda > 0$ and $\rho \in (0, 2)$ (Bauschke & Combettes, 2017, Proposition 23.8). Assume now $4 L_1 + L_2 > 0$ and fix $x_\star \in (A + B + C)^{-1}(0)$, so $-\lambda(B + C)(x_\star) \in \lambda A(x_\star)$. Repeating the derivation of (1.4) with the extra term $-\lambda C x_k$ inside $J_{\lambda A}$ adds the single term $-2\lambda\rho\langle C x_k - C x_\star,\; z_{k+1} - x_\star \rangle$ to the right-hand side of (1.4). Using $z_{k+1} - x_\star = (x_k - x_\star) + \frac{1}{\rho}(x_{k+1} - x_k)$ and $L_2^{-1}$-cocoercivity of $C$ (when $L_2 > 0$; the $L_2 = 0$ case is Theorem 1(b)):
$$\begin{aligned}
-2\lambda\rho\langle C x_k - C x_\star,\; z_{k+1} - x_\star \rangle
&= -2\lambda\rho\langle C x_k - C x_\star,\; x_k - x_\star \rangle - 2\lambda\langle C x_k - C x_\star,\; x_{k+1} - x_k \rangle \\
&\le -\frac{2\lambda\rho}{L_2}\|C x_k - C x_\star\|^2 - 2\lambda\langle C x_k - C x_\star,\; x_{k+1} - x_k \rangle \\
&= -\frac{2\lambda\rho}{L_2}\left\|(C x_k - C x_\star) + \frac{L_2}{2\rho}(x_{k+1} - x_k)\right\|^2 + \frac{\lambda L_2}{2\rho}\|x_{k+1} - x_k\|^2 \\
&\le \frac{\lambda L_2}{2\rho}\|x_{k+1} - x_k\|^2.
\end{aligned}$$
Adding $+\frac{\lambda L_2}{2\rho}\|x_{k+1} - x_k\|^2$ to the right-hand side of (1.5) replaces the descent coefficient $\frac{2 - \rho - 2\lambda L_1}{\rho}$ by
$$\frac{2 - \rho - 2\lambda L_1 - \frac{1}{2}\lambda L_2}{\rho} > 0,$$
while the coercivity estimate (1.7) holds unchanged (since $\lambda L_1 \le \frac{2 - \rho}{2}$). Since $B + C$ is monotone and $(L_1 + L_2)$-Lipschitz with full domain, $A + (B + C)$ is maximally monotone, and the resolvent inclusion yields
$$\frac{1}{\lambda\rho}(x_k - x_{k+1}) - \frac{1}{\rho}(B x_k - B x_{k-1}) + (B + C)(z_{k+1}) - (B + C)(x_k) \in (A + B + C)(z_{k+1}),$$
whose left-hand side converges strongly to $0$. The same Opial's Lemma argument as in Theorem 1(b) concludes weak convergence to a zero in $(A + B + C)^{-1}(0)$.

**Proof of (b).** For $A = -L_1 J$, $B = -L_1 J$, $C = \frac{L_2}{2}(I - J)$ on $\mathbb{R}^2 \cong \mathbb{C}$:
- $A \in \mathcal{M}_0(\mathbb{R}^2)$ and $B \in \mathcal{M}_0^{\mathrm{Lip}(L_1)}(\mathbb{R}^2)$ because $-L_1 J$ is skew-adjoint of norm $L_1$.
- For every $x \in \mathbb{R}^2$, $\langle C x, x \rangle = \frac{L_2}{2}\|x\|^2$ and $\|C x\|^2 = \frac{L_2^2}{4}(\|x\|^2 + \|J x\|^2) = \frac{L_2^2}{2}\|x\|^2 = L_2\langle C x, x \rangle$, so $C \in \mathcal{C}_{1/L_2}(\mathbb{R}^2)$ with exact equality.
- $(A + B + C) z = \bigl(\frac{L_2}{2} - i(2 L_1 + \frac{L_2}{2})\bigr) z$, whose squared modulus is $\frac{L_2^2}{4} + (2 L_1 + \frac{L_2}{2})^2 > 0$ for every $(L_1, L_2) \in \mathbb{R}_{\ge 0}^2 \setminus \{(0, 0)\}$; hence $x_\star = 0$ is the unique zero.

In complex coordinates, (3-FRB) has characteristic equation $D z^2 + P z + Q = 0$ with
$$D = 1 - i b, \qquad P = -\left(1 - \frac{c}{2}\right) - i\left(2 b + \frac{c}{2}\right), \qquad Q = i b.$$
Here $|D|^2 - |Q|^2 = (1 + b^2) - b^2 = 1$ identically. Setting $s := 2 b + \frac{c}{2}$ (so $\frac{c}{2} = s - 2 b$), we compute $P\bar{D} - \bar{P} Q$:
$$\begin{aligned}
P \bar{D} - \bar{P} Q
&= \left[\left(-\left(1 - \frac{c}{2}\right) + b\left(2 b + \frac{c}{2}\right)\right) + i\left(-\left(2 b + \frac{c}{2}\right) - b\left(1 - \frac{c}{2}\right)\right)\right] \\
&\quad - \left[\left(-b\left(2 b + \frac{c}{2}\right)\right) + i\left(-b\left(1 - \frac{c}{2}\right)\right)\right] \\
&= \left(-1 + \frac{c}{2} + 2 b s\right) - i s = (s - 1)(2 b + 1) - i s.
\end{aligned}$$
Hence $\mathcal{J}_3(b, c) = (|D|^2 - |Q|^2)^2 - |P\bar{D} - \bar{P} Q|^2 = 1 - s^2 - (s - 1)^2(2 b + 1)^2$, proving (2.3). At $s = 1$, we have $\frac{c}{2} = 1 - 2 b$, so $D z^2 + P z + Q = (1 - i b) z^2 - (2 b + i) z + i b = (z - i)\bigl((1 - i b) z - b\bigr)$, giving $z_1 = +i$ (exact period-4 orbit $x_k = J^k x_0$) and $|z_2| = \frac{b}{\sqrt{1 + b^2}} < 1$. For every $s > 1$, both $1 - s^2 < 0$ and $-(s - 1)^2(2 b + 1)^2 < 0$, so $\mathcal{J}_3(b, c) < 0$ and Lemma 2.1(1) proves exponential divergence.

**Proof of (c).** For $L_1 = 0$, $C = L_2 \frac{\varepsilon(\varepsilon I + J)}{1 + \varepsilon^2}$ satisfies $\langle C x, x \rangle = L_2 \frac{\varepsilon^2}{1 + \varepsilon^2}\|x\|^2$ and $\|C x\|^2 = L_2^2 \frac{\varepsilon^2(\varepsilon^2 + 1)}{(1 + \varepsilon^2)^2}\|x\|^2 = L_2\langle C x, x \rangle$, so $C \in \mathcal{C}_{1/L_2}(\mathbb{R}^2)$, and $\operatorname{Re}(A + C) = \frac{L_2\varepsilon^2}{1 + \varepsilon^2} I \succ 0$ ensures unique zero $x_\star = 0$. Clearing denominators in $M = (1 - \rho) + \rho\frac{1 - c\varepsilon(\varepsilon + i)/(1 + \varepsilon^2)}{1 + i g}$ with $(2 - \rho) g = c(\rho - 1)\varepsilon$ gives
$$M = \frac{N_{\mathrm{re}} + i N_{\mathrm{im}}}{(1 + \varepsilon^2)\bigl((2 - \rho) + i c(\rho - 1)\varepsilon\bigr)},$$
where $N_{\mathrm{re}} = (2 - \rho)\bigl((1 + \varepsilon^2) - \rho c \varepsilon^2\bigr)$ and $N_{\mathrm{im}} = c\varepsilon\bigl(-(1 - \rho)^2(1 + \varepsilon^2) - \rho(2 - \rho)\bigr)$. Expanding $N_{\mathrm{re}}^2 + N_{\mathrm{im}}^2 - (1 + \varepsilon^2)^2\bigl((2 - \rho)^2 + c^2(\rho - 1)^2\varepsilon^2\bigr)$ in powers of $\varepsilon^2$ gives (2.4) identically (verified symbolically in `verify.py`). The symmetric-gradient separation follows from $\frac{2}{\rho} - 2(2 - \rho) = \frac{2(\rho - 1)^2}{\rho} > 0$ (for $A = 0, C = L_2 I$, $x_{k+1} = (1 - \rho c) x_k$ converges iff $c < 2/\rho$). Finally, substituting $z = -i$ and $\gamma = 1 - b - \frac{\rho c}{2}$ into the characteristic polynomial $(1 + i\gamma) z^2 - \bigl[1 - \frac{\rho c}{2} + i((1 - \rho)\gamma - (\rho + 1) b - \frac{\rho c}{2})\bigr] z - i b = 0$ of (R-3FRB) for $A = \frac{\gamma}{\lambda} J$, $B = L_1 J$, $C = \frac{L_2}{2}(I + J)$ makes the imaginary part vanish identically and reduces the real part to $-(2 - \rho) + 2 b + \frac{\rho(2 - \rho)}{2} c$, establishing the generalized period-4 instability locus for this witness family. $\square$

---

## 5. Theorem 3: Exact $A = a I \ge 0$ / Generalized-OGDA Dichotomy and Half-Golden-Ratio Maximizer

Theorem 1(a) revealed that for general maximally monotone $A \in \mathcal{M}_0$, the unrelaxed reflection family
$$x_{k+1} = J_{\lambda A}\bigl(x_k - (1 + \theta)\lambda B x_k + \theta\lambda B x_{k-1}\bigr) \tag{GFRB}$$
collapses to a **single** admissible parameter $\theta = 1$. The following theorem proves that this rigidity is caused entirely by the skew-adjoint part of $A$: once $A = a I$ ($a \ge 0$, including unconstrained Generalized Popov/OGDA at $A = 0$), an entire open ray $\theta > \frac{1}{2}$ becomes linearly stable, with an exact closed-form step-size ceiling maximized at **half the golden ratio**.

### Theorem 3
Let $\theta \in \mathbb{R}$, $L > 0$, and $u := \lambda L > 0$. Consider (GFRB) over the class of all scalar symmetric $A = a I$ ($a \ge 0$) and all normal linear $L$-Lipschitz monotone operators $B$ on $\mathbb{R}^d$ ($d \ge 2$) satisfying $\ker(A + B) = \{0\}$ (so $x_\star = 0$ is the unique zero). (By the real spectral theorem for normal operators, $B$ decomposes orthogonally into $1 \times 1$ real scalar blocks $b_j \in [0, L]$ and $2 \times 2$ scalar-plus-rotation blocks $L w_j$ with $w_j \in \mathbb{C}$, $\operatorname{Re}(w_j) \ge 0$, $|w_j| \le 1$, and $\ker(A + B) = \{0\}$ enforces $a + b_j > 0$ on every $1 \times 1$ block and $a + L w_j \neq 0$ on every $2 \times 2$ block; note that if only $A + B \neq 0$ were assumed, $A = 0, B = L\operatorname{diag}(1, 0)$ would have fixed nonzero vectors $e_2 \in \ker(A + B)$.)

1. **(Exact Linear Stability Frontier):** Every such pair $(A, B)$ is asymptotically stable (all trajectories converge geometrically to $0$) **if and only if**
   $$\theta > \frac{1}{2} \qquad \text{and} \qquad 0 < u < u_{\mathrm{OG}}(\theta) := \frac{1}{\theta}\sqrt{\frac{2\theta - 1}{2\theta + 1}}. \tag{3.1}$$
   - For $\theta \le \frac{1}{2}$, the instance $A = 0, B = L J$ diverges exponentially for **every** $u > 0$.
   - For $\theta > \frac{1}{2}$, on $A = 0, B = L J$, $u = u_{\mathrm{OG}}(\theta)$ yields a unit-modulus root (non-convergent constant-norm orbit) and every $u > u_{\mathrm{OG}}(\theta)$ yields exponential divergence.
2. **(Half-Golden-Ratio Maximizer):** On $(\frac{1}{2}, \infty)$, the step-size ceiling $u_{\mathrm{OG}}(\theta)$ is strictly unimodal and attains its **unique global maximum** at half the golden ratio $\varphi := \frac{1 + \sqrt{5}}{2}$:
   $$\theta^* = \frac{\varphi}{2} = \frac{1 + \sqrt{5}}{4} \approx 0.809017, \qquad u_{\mathrm{OG}}(\theta^*) = \frac{2}{\varphi^{5/2}} = \sqrt{10\sqrt{5} - 22} \approx 0.600566 > \frac{1}{\sqrt{3}} = u_{\mathrm{OG}}(1). \tag{3.2}$$

*Scope remark:* Theorem 3 classifies the exact linear normal operator class ($A = a I \ge 0$, normal $B \in \mathcal{M}_0^{\mathrm{Lip}(L)}(\mathbb{R}^d)$, $\ker(A + B) = \{0\}$). At $A = 0$, Mokhtari, Ozdaglar, and Pattathil (AISTATS 2020, Theorem 5) analyzed the two-weight bilinear recurrence with $(\alpha, \beta) = (\lambda, \lambda\theta)$, Alacaoglu, Böhm, and Malitsky (*JMLR* 2023, §2.2) noted its fixed-step unconstrained GRAAL equivalence $\varphi = 1 + 1/\theta$, De Montbrun and Renault (`arXiv:2208.03085`) analyzed the $\theta = 1$ bilinear slice, and Nguyen, Trinh, and Vuong (`arXiv:2603.06442`, March 2026) proved that $u < u_{\mathrm{OG}}(1) = 1/\sqrt{3}$ also suffices for global convergence on general nonlinear monotone $L$-Lipschitz operators $B$; whether global nonlinear convergence extends across $\theta \in (\frac{1}{2}, \infty) \setminus \{1\}$ up to $u_{\mathrm{OG}}(\theta)$ remains an open problem.

### Proof of Theorem 3

By the orthogonal block decomposition of a real normal operator $B$ (and the fact that $A = a I$ acts as $a$ on every block), (GFRB) decouples into independent $1 \times 1$ real blocks (which are special cases of $W = X + i Y$ with $Y = 0, X \in [0, u]$) and $2 \times 2$ complex scalar blocks with $\alpha := \lambda a \ge 0$ and $W := u w = X + i Y$, $X \ge 0$, $R^2 := X^2 + Y^2 \le u^2$, where $\ker(A + B) = \{0\}$ guarantees $(\alpha, X, Y) \neq (0, 0, 0)$ on every block. The characteristic equation on each block is $D z^2 + P z + Q = 0$ with
$$D = 1 + \alpha > 0, \qquad P = -\bigl(1 - (1 + \theta)(X + i Y)\bigr), \qquad Q = -\theta(X + i Y).$$
**Necessity (at $A = 0, B = L J$, i.e. $\alpha = 0, X = 0, Y = u$):** Here $D = 1$, $P = -1 + i(1 + \theta) u$, $Q = -i\theta u$, so $P\bar{D} - \bar{P} Q = \bigl(-1 + \theta(1 + \theta) u^2\bigr) + i u$ and $|D|^2 - |Q|^2 = 1 - \theta^2 u^2$. Thus
$$\mathcal{J} = (1 - \theta^2 u^2)^2 - \bigl(1 - \theta(1+\theta) u^2\bigr)^2 - u^2 = u^2\bigl[(2\theta - 1) - \theta^2(2\theta + 1) u^2\bigr]. \tag{3.3}$$
We establish exponential divergence for every $\theta \le \frac{1}{2}$ and every $u > 0$:
- If $-\frac{1}{2} \le \theta \le \frac{1}{2}$: then $2\theta - 1 \le 0$ and $2\theta + 1 \ge 0$ (never simultaneously zero), so $(2\theta - 1) - \theta^2(2\theta + 1) u^2 < 0$ for every $u > 0$ (at $\theta = 0$, $z^2 - (1 - i u)z = 0$ has $z_1 = 1 - i u, |z_1|^2 = 1 + u^2 > 1$ and $\mathcal{J} = -u^2 < 0$; at $\theta = \frac{1}{2}$, $\mathcal{J} = -\frac{1}{2} u^4 < 0$; at $\theta = -\frac{1}{2}$, $\mathcal{J} = -2 u^2 < 0$). Hence $\mathcal{J} < 0$ and Lemma 2.1(1) yields $\max(|z_1|, |z_2|) > 1$.
- If $\theta < -\frac{1}{2}$:
  - When $|\theta| u > 1$: the root product satisfies $|z_1 z_2| = |Q/D| = |\theta| u > 1$, immediately forcing $\max(|z_1|, |z_2|) > 1$ (exponential divergence).
  - When $|\theta| u \le 1$: since $2\theta + 1 < 0$ and $\theta^2 u^2 \le 1$, we have $-\theta^2(2\theta + 1) u^2 \le -(2\theta + 1)$, so (3.3) yields $\mathcal{J}/u^2 \le (2\theta - 1) - (2\theta + 1) = -2 < 0$, and Lemma 2.1(1) yields $\max(|z_1|, |z_2|) > 1$.

If $\theta > \frac{1}{2}$, then $\mathcal{J} < 0$ for all $u > u_{\mathrm{OG}}(\theta)$ (exponential divergence), while at $u = u_{\mathrm{OG}}(\theta)$ we have $\mathcal{J} = 0$ and $|Q| = \theta u_{\mathrm{OG}}(\theta) = \sqrt{\frac{2\theta - 1}{2\theta + 1}} < 1$, forcing $|z_1| = 1$ (since $|z_1 z_2| = |Q| < 1$ precludes $|1 - z_1\bar{z}_2| = 0$ in (SC), so one of $|z_1|, |z_2|$ must equal $1$ and the other equals $|Q| < 1$).

**Sufficiency for all $\alpha \ge 0$, $X \ge 0$, $R^2 \le u^2 < u_{\mathrm{OG}}(\theta)^2$:** First, $|Q| = \theta R \le \theta u < \sqrt{\frac{2\theta - 1}{2\theta + 1}} < 1 \le 1 + \alpha = D$. Second, substituting $Y^2 = R^2 - X^2$ into $\mathcal{J}(D, P, Q) = (D^2 - \theta^2 R^2)^2 - |D P - \bar{P} Q|^2$ yields the exact polynomial identity (verified symbolically in `verify.py`):
$$\mathcal{J}(D, P, Q) = \mathcal{J}_0(\alpha, R^2; \theta) + 2 X \bigl(1 + \alpha(1 + \theta)\bigr)\bigl((1 + \alpha) - \theta(1 + \theta) R^2\bigr), \tag{3.4}$$
where
$$\mathcal{J}_0(\alpha, R^2; \theta) := \alpha(\alpha + 1)^2(\alpha + 2) + R^2\Bigl[(2\theta - 1) - 2\alpha(1 + \theta^2) - \alpha^2(1 + 2\theta + 3\theta^2)\Bigr] - \theta^2(2\theta + 1) R^4.$$
We verify positivity of both summands on $\theta > \frac{1}{2}$, $\alpha \ge 0$, $X \ge 0$, $0 \le R^2 \le u^2 < u_{\mathrm{OG}}(\theta)^2$:
1. *Coefficient of $X$:* By the exact identity $\theta(2\theta + 1) - (1 + \theta)(2\theta - 1) = 1 > 0$, we have for all $R^2 \le u_{\mathrm{OG}}(\theta)^2$:
   $$(1 + \alpha) - \theta(1 + \theta) R^2 \ge 1 - \frac{(1 + \theta)(2\theta - 1)}{\theta(2\theta + 1)} = \frac{1}{\theta(2\theta + 1)} > 0.$$
   Thus the $X$-term in (3.4) is $\ge 0$ (and $> 0$ whenever $X > 0$).
2. *Strict concavity of $\mathcal{J}_0$ in $R^2$:* Since $-\theta^2(2\theta + 1) < 0$, $\mathcal{J}_0(\alpha, \cdot; \theta)$ is strictly concave on $[0, u_{\mathrm{OG}}(\theta)^2]$.
   - At $R^2 = 0$: $\mathcal{J}_0(\alpha, 0; \theta) = \alpha(\alpha + 1)^2(\alpha + 2) \ge 0$ (strictly $> 0$ when $\alpha > 0$).
   - At $R^2 = u_{\mathrm{OG}}(\theta)^2 = \frac{2\theta - 1}{\theta^2(2\theta + 1)}$: the constant-in-$\alpha$ terms cancel identically ($(2\theta - 1) u_{\mathrm{OG}}^2 - \theta^2(2\theta + 1) u_{\mathrm{OG}}^4 = 0$), leaving
     $$\mathcal{J}_0\bigl(\alpha, u_{\mathrm{OG}}(\theta)^2; \theta\bigr) = \alpha\left[\frac{2(2\theta^2 - 2\theta + 1)}{\theta^2(2\theta + 1)} + \frac{4\theta^3 + 4\theta^2 + 1}{\theta^2(2\theta + 1)}\alpha + 4\alpha^2 + \alpha^3\right] \ge 0,$$
     because $2\theta^2 - 2\theta + 1 = (\theta - 1)^2 + \theta^2 > 0$ and $4\theta^3 + 4\theta^2 + 1 > 0$ for all $\theta > \frac{1}{2}$.
   By strict concavity on $[0, u_{\mathrm{OG}}(\theta)^2]$, $\mathcal{J}_0(\alpha, R^2; \theta) > 0$ whenever $0 < R^2 < u_{\mathrm{OG}}(\theta)^2$, and when $R^2 = 0$ we must have $\alpha > 0$ (since $\ker(A + B) = \{0\}$ ensures $(\alpha, X, Y) \neq (0, 0, 0)$ on every block), so $\mathcal{J}_0(\alpha, 0; \theta) > 0$ as well. Hence $\mathcal{J}(D, P, Q) > 0$ in all cases, and Lemma 2.1(2) proves $|z_1|, |z_2| < 1$.

**Proof of (2) (Half-Golden-Ratio Maximizer).** Let $f(\theta) := u_{\mathrm{OG}}(\theta)^2 = \frac{2\theta - 1}{\theta^2(2\theta + 1)}$ on $(\frac{1}{2}, \infty)$. Differentiating gives
$$f'(\theta) = \frac{2\theta^2(2\theta + 1) - (2\theta - 1)(6\theta^2 + 2\theta)}{\theta^4(2\theta + 1)^2} = \frac{-2(4\theta^2 - 2\theta - 1)}{\theta^3(2\theta + 1)^2}.$$
The quadratic $4\theta^2 - 2\theta - 1$ has unique root in $(\frac{1}{2}, \infty)$ at $\theta^* = \frac{1 + \sqrt{5}}{4} = \frac{\varphi}{2}$, with $f'(\theta) > 0$ on $(\frac{1}{2}, \theta^*)$ and $f'(\theta) < 0$ on $(\theta^*, \infty)$. Using $\varphi^2 = \varphi + 1$, we have $2\theta^* - 1 = \varphi - 1 = \varphi^{-1}$, $2\theta^* + 1 = \varphi + 1 = \varphi^2$, and $(\theta^*)^2 = \varphi^2 / 4$, hence
$$f(\theta^*) = \frac{\varphi^{-1}}{(\varphi^2/4)\cdot\varphi^2} = \frac{4}{\varphi^5} = \frac{8}{5\sqrt{5} + 11} = 2(5\sqrt{5} - 11) = 10\sqrt{5} - 22.$$
Comparing against $f(1) = \frac{1}{3}$: $3 f(\theta^*) - 1 = 30\sqrt{5} - 67 > 0$ since $(30\sqrt{5})^2 = 4500 > 4489 = 67^2$. $\square$

---

## 6. Theorem 4: Weighted-Cross-Term SOS Lyapunov Contraction and Explicit Super-$\frac{1}{2L}$ $R$-Linear Convergence

We now turn to the strongly monotone regime of (FRB) ($\rho = 1, \theta = 1$), generalizing Malitsky & Tam (`arXiv:1808.04162v4`, Theorem 2.9) simultaneously along three axes: (i) joint strong monotonicity $\mu := \mu_A + \mu_B > 0$ of $A$ and/or $B$, (ii) strict domination of Malitsky–Tam's rate at every $(u, q) \in (0, \frac{1}{2}) \times (0, \infty)$, and (iii) global nonlinear $R$-linear convergence **at and strictly beyond** the classical $\lambda = \frac{1}{2L}$ barrier for every $\mu > 0$.

### Theorem 4
Let $A \in \mathcal{M}_{\mu_A}(\mathcal{H})$ and $B \in \mathcal{M}_{\mu_B}^{\mathrm{Lip}(L)}(\mathcal{H})$ with $\mu_A, \mu_B \ge 0$, $L > 0$, $\mu := \mu_A + \mu_B > 0$, and unique zero $x_\star \in (A + B)^{-1}(0)$. Set $q := \mu / L > 0$, $u := \lambda L > 0$, and $\tau := \lambda \mu = q u > 0$. For any $s > \max(1, 2u)$, define the **$s$-weighted Malitsky–Tam Lyapunov potential**
$$V_k(s) := \|x_k - x_\star\|^2 - \frac{2\lambda}{s^2}\langle B x_k - B x_{k-1},\; x_k - x_\star \rangle + \frac{s - u}{s^3}\|x_k - x_{k-1}\|^2 \tag{4.1}$$
and the quartic contraction discriminant
$$\Phi(s; u, q) := (1 + 2 q u - s^2)\, s(s - 2 u) - (s^2 - 1)^2 u^2. \tag{4.2}$$

1. **(a) Exact Coercivity and Zero-Slack SOS Contraction Certificate:**
   For every $s > \max(1, 2u)$,
   $$V_k(s) \ge \frac{s^2 - s u - u^2}{s(s - u)}\|x_k - x_\star\|^2 \ge \frac{1}{2}\|x_k - x_\star\|^2 \qquad \forall k \ge 0 \quad (\text{strict whenever } x_k \neq x_\star). \tag{4.3}$$
   Moreover, if $\Phi(s; u, q) \ge 0$, then every iterate of (FRB) satisfies $V_{k+1}(s) \le s^{-2} V_k(s)$, and hence global $R$-linear convergence
   $$\|x_k - x_\star\| \le \sqrt{2 V_0(s)}\, s^{-k} \qquad \forall k \ge 0. \tag{4.4}$$

2. **(b) Explicit Closed-Form Super-$\frac{1}{2L}$ Global Convergence for Every $q > 0$:**
   For every $q = (\mu_A + \mu_B)/L > 0$ and every step size in the closed interval
   $$\lambda \in \left[\frac{1}{2 L},\; \frac{4 + q}{8 + q}\cdot\frac{1}{L}\right], \tag{4.5}$$
   the rational contraction parameter $s_*(q) := \frac{8 + 3q}{8 + q} > 2 u$ satisfies $\Phi(s_*(q); u, q) > 0$ strictly, certifying global nonlinear $R$-linear convergence at and strictly beyond $\lambda = \frac{1}{2L}$ with uniform explicit rate
   $$\|x_k - x_\star\| \le \sqrt{2 V_0\bigl(s_*(q)\bigr)}\left(\frac{8 + q}{8 + 3 q}\right)^k \qquad \forall k \ge 0.$$
   In particular, as $q \to +\infty$, the certified step-size ceiling approaches $\frac{1}{L}$ (twice the monotone barrier $\frac{1}{2L}$); and at the exact classical singularity $\lambda = \frac{1}{2L}$ (where Malitsky–Tam Theorem 2.9 fails), the simpler exact specialization $s_{1/2}(q) := \frac{4 + 3q}{4 + 2q}$ also satisfies $\Phi(s_{1/2}(q); \frac{1}{2}, q) > 0$ for all $q > 0$, giving rate $\frac{4 + 2q}{4 + 3q}$ (note that $s_*(q) - s_{1/2}(q) = \frac{3 q^2}{(8 + q)(4 + 2q)} > 0$, so $s_*(q)$ gives the strictly faster rate $\frac{8 + q}{8 + 3q} < \frac{4 + 2q}{4 + 3q}$ across the full interval (4.5)).

3. **(c) Strict Global Domination over Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 2.9) Everywhere on $(0, \frac{1}{2L})$:**
   For every $u \in (0, \frac{1}{2})$ and every $q > 0$, let $\varepsilon := \min\{\frac{1}{2} - u,\, 5 q u\} > 0$ and $\alpha_{\mathrm{MT}} := \min\{1 + 4 q u - \frac{3}{4}\varepsilon,\, 1 + \frac{1}{2}\varepsilon\} > 1$ denote Malitsky & Tam's Theorem 2.9 rate factor, with $\delta := \alpha_{\mathrm{MT}} - 1 > 0$ and $s_{\mathrm{MT}} := \sqrt{\alpha_{\mathrm{MT}}} > 1$. Then
   $$\Phi(s_{\mathrm{MT}}; u, q) > \frac{3}{4}\delta^2 > 0.$$
   By continuity of $\Phi(\cdot; u, q)$ (which becomes negative as $s \uparrow \sqrt{1 + 2qu}$), the maximal root $s^*(u, q)$ of $\Phi(s; u, q) = 0$ satisfies $s^*(u, q) > s_{\mathrm{MT}}$, so Theorem 4 certifies a strictly faster contraction rate $1/s^*(u, q) < 1/\sqrt{\alpha_{\mathrm{MT}}}$ at every $(u, q) \in (0, \frac{1}{2}) \times (0, \infty)$.

4. **(d) First-Order Optimality per Forward Evaluation & Honest Scope Comparison:**
   For small $q \in (0, 1)$, tuning $u = \frac{1}{2} - \frac{\sqrt{q}}{4}$ yields $1/s^*(u, q) = 1 - \frac{q}{2} + \frac{q^{3/2}}{2} + O(q^2)$ per single evaluation of $B$ (so $1/s^*(u, q)^2 = 1 - q + q^{3/2} + O(q^2)$ per two evaluations of $B$). Because Theorem 4 is a closed-form nonlinear Lyapunov upper bound rather than the unconstrained multi-step PEP supremum, its rate $1/s^*(u, q)$ lies strictly above the linear matched-skew spectral radius lower bound (e.g., at $q = 1, u = \frac{11}{20} > \frac{1}{2}$, Theorem 4 gives $r \approx 0.7947$ while the linear $\mu_B = L$ skew lower bound is $0.7933$; at $q = \frac{1}{2}, u = \frac{2}{5}$, Theorem 4 gives $r \approx 0.8598$ vs. linear lower bound $0.8420$ and Malitsky–Tam Theorem 2.9 rate $0.9759$).

### Proof of Theorem 4

**Proof of (a).** Set $a := x_{k+1} - x_\star$, $b := x_{k+1} - x_k$, $d := x_k - x_{k-1}$, $w := \lambda(B x_k - B x_{k-1})$, and $c := \frac{s - u}{s^3} > 0$.

*Coercivity (4.3):* Since $B$ is $L$-Lipschitz, $u^2 \|d\|^2 - \|w\|^2 \ge 0$. Direct expansion verifies the exact SOS identity
$$V_k(s) = \frac{s^2 - s u - u^2}{s(s - u)}\|x_k - x_\star\|^2 + \frac{s - u}{u^2 s^3}\bigl(u^2\|d\|^2 - \|w\|^2\bigr) + \frac{s - u}{u^2 s^3}\left\|w - \frac{u^2 s}{s - u}(x_k - x_\star)\right\|^2.$$
Since $s > 2 u > 0$, we have $s - u > u > 0$ and
$$\frac{s^2 - s u - u^2}{s(s - u)} - \frac{1}{2} = \frac{s^2 - s u - 2 u^2}{2 s(s - u)} = \frac{(s - 2 u)(s + u)}{2 s(s - u)} > 0,$$
establishing (4.3).

*One-step SOS contraction:* Let $g_A \in A(x_{k+1})$ and $g_A^\star := -B x_\star \in A(x_\star)$ be the resolvent selection satisfying $x_k - x_{k+1} - 2\lambda B x_k + \lambda B x_{k-1} = \lambda g_A$. Define the nonnegative strong-monotonicity slacks
$$\sigma_A := 2\lambda\bigl(\langle g_A - g_A^\star,\; a \rangle - \mu_A\|a\|^2\bigr) \ge 0, \qquad \sigma_B := 2\lambda\bigl(\langle B x_{k+1} - B x_\star,\; a \rangle - \mu_B\|a\|^2\bigr) \ge 0.$$
Adding $\lambda(B x_{k+1} - B x_\star)$ to the resolvent identity $x_k - x_{k+1} - 2\lambda B x_k + \lambda B x_{k-1} + \lambda B x_\star = \lambda(g_A - g_A^\star)$ yields
$$(x_k - x_{k+1}) + \lambda(B x_{k+1} - B x_k) - \lambda(B x_k - B x_{k-1}) = \lambda(g_A - g_A^\star) + \lambda(B x_{k+1} - B x_\star).$$
Taking the inner product with $2 a = 2(x_{k+1} - x_\star)$ and using $2\langle x_k - x_{k+1}, a \rangle = \|x_k - x_\star\|^2 - \|a\|^2 - \|b\|^2$ gives the exact identity
$$\sigma_A + \sigma_B = \|x_k - x_\star\|^2 - (1 + 2\tau)\|a\|^2 - \|b\|^2 + 2\lambda\langle B x_{k+1} - B x_k,\; a \rangle - 2\langle w,\; a \rangle. \tag{4.6}$$
Substituting $\|x_k - x_\star\|^2 = V_k(s) + \frac{2}{s^2}\langle w, a - b \rangle - c\|d\|^2$ (since $x_k - x_\star = a - b$) and $2\lambda\langle B x_{k+1} - B x_k, a \rangle = s^2\|a\|^2 + s^2 c\|b\|^2 - s^2 V_{k+1}(s)$ into (4.6) and collecting terms yields the exact identity
$$V_k(s) - s^2 V_{k+1}(s) = \sigma_A + \sigma_B + (1 + 2\tau - s^2)\|a\|^2 + (1 - s^2 c)\|b\|^2 + c\|d\|^2 + 2\langle w,\; v \rangle, \tag{4.7}$$
where $v := \left(1 - \frac{1}{s^2}\right) a + \frac{1}{s^2} b$ and $1 - s^2 c = \frac{u}{s}$. Next, completing the square in $w$ gives
$$c\|d\|^2 + 2\langle w,\; v \rangle = \frac{c}{u^2}\bigl(u^2\|d\|^2 - \|w\|^2\bigr) + \frac{c}{u^2}\left\|w + \frac{u^2}{c} v\right\|^2 - \frac{u^2}{c}\|v\|^2.$$
Finally, expanding the remaining quadratic form in $(a, b)$ using $c = \frac{s - u}{s^3}$ gives the exact zero-slack 2-square decomposition (verified symbolically in `verify.py`):
$$\begin{aligned}
&(1 + 2\tau - s^2)\|a\|^2 + \frac{u}{s}\|b\|^2 - \frac{u^2}{c}\left\|\left(1 - \frac{1}{s^2}\right) a + \frac{1}{s^2} b\right\|^2 \\
&\qquad = \frac{u(s - 2 u)}{s(s - u)}\left\|b - \frac{u(s^2 - 1)}{s - 2 u} a\right\|^2 + \frac{\Phi(s; u, q)}{s(s - 2 u)}\|a\|^2.
\end{aligned} \tag{4.8}$$
Indeed, matching the three coefficients in (4.8) directly:
- Coefficient of $\|b\|^2$: $\frac{u}{s} - \frac{u^2}{c s^4} = \frac{u}{s} - \frac{u^2}{s(s - u)} = \frac{u(s - 2 u)}{s(s - u)} > 0$.
- Cross term $\langle a, b \rangle$: $-2\frac{u^2}{c}\frac{s^2 - 1}{s^4} = -2\frac{u^2(s^2 - 1)}{s(s - u)} = -2\frac{u(s - 2u)}{s(s - u)}\cdot\frac{u(s^2 - 1)}{s - 2u}$.
- Coefficient of $\|a\|^2$: $(1 + 2\tau - s^2) - \frac{u^2(s^2 - 1)^2}{s(s - u)} - \frac{u^3(s^2 - 1)^2}{s(s - u)(s - 2u)} = (1 + 2\tau - s^2) - \frac{u^2(s^2 - 1)^2}{s(s - 2u)} = \frac{\Phi(s; u, q)}{s(s - 2u)}$.

Combining (4.7) and (4.8), every term on the right-hand side is nonnegative whenever $\Phi(s; u, q) \ge 0$ and $s > \max(1, 2u)$. Hence $V_{k+1}(s) \le s^{-2} V_k(s)$, and induction with (4.3) gives $\|x_k - x_\star\|^2 \le 2 V_k(s) \le 2 s^{-2k} V_0(s)$, proving (4.4).

**Proof of (b).** Fix any $q > 0$ and set $s := s_*(q) = \frac{8 + 3 q}{8 + q}$. For every $u \in \bigl[\frac{1}{2}, \frac{4 + q}{8 + q}\bigr]$, we have $s - 2 u \ge \frac{8 + 3q}{8 + q} - \frac{8 + 2q}{8 + q} = \frac{q}{8 + q} > 0$ and $s > 1$. Viewed as a polynomial in $u$ for fixed $(s, q)$,
$$\Phi(s; u, q) = -(s^2 - 1) s^2 + 2 s\bigl(q s + s^2 - 1\bigr) u - \bigl(4 q s + (s^2 - 1)^2\bigr) u^2,$$
whose $u^2$-coefficient is $-\bigl(4 q s + (s^2 - 1)^2\bigr) < 0$, so $\Phi(s; \cdot, q)$ is **strictly concave** in $u$. Evaluating at the two endpoints yields exact positive-coefficient polynomials in $q$ (verified symbolically in `verify.py`):
$$\begin{aligned}
(8 + q)^6\, \Phi\!\left(\frac{8 + 3q}{8 + q};\; \frac{1}{2},\; q\right) &= 16384 q^2 + 16384 q^3 + 6400 q^4 + 1344 q^5 + 144 q^6 + 6 q^7 > 0, \\
(8 + q)^6\, \Phi\!\left(\frac{8 + 3q}{8 + q};\; \frac{4 + q}{8 + q},\; q\right) &= 2048 q^3 + 1792 q^4 + 608 q^5 + 96 q^6 + 6 q^7 > 0.
\end{aligned}$$
By strict concavity in $u$, $\Phi(s_*(q); u, q) > 0$ for every $u \in \bigl[\frac{1}{2}, \frac{4 + q}{8 + q}\bigr]$, so part (a) yields $\|x_k - x_\star\| \le \sqrt{2 V_0(s_*(q))}\, (\frac{8+q}{8+3q})^k$. Similarly, at $u = \frac{1}{2}$ with $s_{1/2}(q) = \frac{4 + 3q}{4 + 2q} = 1 + \frac{q}{4 + 2q} > 1$,
$$\Phi\!\left(s;\; \frac{1}{2},\; q\right) = \frac{s - 1}{4}\bigl(-5 s^3 - s^2 + (5 + 4q) s + 1\bigr),$$
and direct expansion gives
$$(4 + 2q)^3\bigl(-5 s_{1/2}^3 - s_{1/2}^2 + (5 + 4q) s_{1/2} + 1\bigr) = 64 q + 192 q^2 + 171 q^3 + 48 q^4 > 0 \qquad \forall q > 0.$$

**Proof of (c).** Fix any $u \in (0, \frac{1}{2})$ and $q > 0$, and let $\varepsilon := \min\{\frac{1}{2} - u, 5 q u\} > 0$ and $\delta := \alpha_{\mathrm{MT}} - 1 = \min\{4 q u - \frac{3}{4}\varepsilon, \frac{1}{2}\varepsilon\} > 0$. Taking the convex combination $\frac{2}{5}(4 q u - \frac{3}{4}\varepsilon) + \frac{3}{5}(\frac{1}{2}\varepsilon) = \frac{8}{5} q u$ yields $\delta \le \frac{8}{5} q u$, hence $2 q u - \delta \ge \frac{1}{4}\delta > 0$. Simultaneously, $\delta \le \frac{1}{2}\varepsilon \le \frac{1}{2}(\frac{1}{2} - u) = \frac{1 - 2u}{4}$, so $1 - 2u \ge 4\delta$. Since $s_{\mathrm{MT}} = \sqrt{1 + \delta} > 1 > 2u$, we have $s_{\mathrm{MT}}(s_{\mathrm{MT}} - 2u) > 1 - 2u \ge 4\delta$, and $u^2 < \frac{1}{4}$. Therefore
$$\Phi(s_{\mathrm{MT}}; u, q) = (2 q u - \delta)\, s_{\mathrm{MT}}(s_{\mathrm{MT}} - 2 u) - \delta^2 u^2 > \frac{1}{4}\delta \cdot 4\delta - \frac{1}{4}\delta^2 = \frac{3}{4}\delta^2 > 0.$$
Since $\Phi(\sqrt{1 + 2 q u}; u, q) = -(2 q u)^2 u^2 < 0$, the Intermediate Value Theorem gives a root $s^*(u, q) \in (s_{\mathrm{MT}}, \sqrt{1 + 2 q u})$, so $1/s^*(u, q) < 1/s_{\mathrm{MT}} = 1/\sqrt{\alpha_{\mathrm{MT}}}$.

**Proof of (d).** Put $t := \sqrt{q} \in (0, 1)$, $u := \frac{1}{2} - \frac{t}{4} \in (\frac{1}{4}, \frac{1}{2})$, and parameterize $s = 1 + \frac{t^2}{2} - h t^3$. Exact polynomial expansion (verified symbolically in `verify.py`) yields
- $1 + 2 q u - s^2 = \bigl(2 h - \frac{1}{2}\bigr) t^3 - \frac{1}{4} t^4 + h t^5 - h^2 t^6$,
- $s(s - 2 u) = \frac{t}{2} + \frac{t^2}{2} + \bigl(\frac{1}{4} - h\bigr) t^3 + \bigl(\frac{1}{4} - \frac{h}{2}\bigr) t^4 - h t^5 + h^2 t^6$,
- $(s^2 - 1)^2 u^2 = \frac{1}{4} t^4 + \bigl(-\frac{1}{4} - h\bigr) t^5 + O(t^6)$ uniformly for bounded $h$.

Multiplying and collecting powers of $t$ gives, uniformly for $h$ in any compact interval,
$$\frac{\Phi\bigl(1 + \frac{t^2}{2} - h t^3;\; \frac{1}{2} - \frac{t}{4},\; t^2\bigr)}{t^4} = \left(h - \frac{1}{2}\right) + O(t).$$
We now bracket the largest admissible root $s^*(u, t^2)$:
1. *Upper bound:* Any $s$ with $\Phi(s; u, t^2) \ge 0$ and $s > 2u > 0$ must satisfy $s^2 < 1 + 2 q u = 1 + t^2 - \frac{t^3}{2}$. Since $\bigl(1 + \frac{t^2}{2} - \frac{t^3}{4}\bigr)^2 = 1 + t^2 - \frac{t^3}{2} + \frac{t^4}{4}(1 - t + \frac{t^2}{4}) > 1 + t^2 - \frac{t^3}{2}$ for all $t \in (0, 1)$, we have $s^*(u, t^2) < 1 + \frac{t^2}{2} - \frac{t^3}{4}$, i.e., $h^* > \frac{1}{4}$.
2. *Lower bound:* At $h = 1$ ($s_{\mathrm{test}} = 1 + \frac{t^2}{2} - t^3$), we have $s_{\mathrm{test}} > \max(1, 2u)$ for $t \in (0, \frac{1}{2})$ and $\Phi(s_{\mathrm{test}}; u, t^2)/t^4 = \frac{1}{2} + O(t) > 0$ for all sufficiently small $t > 0$. Since $\Phi(\sqrt{1 + 2 q u}; u, t^2) < 0$, the Intermediate Value Theorem places the largest admissible root $s^*(u, t^2)$ strictly in $(s_{\mathrm{test}}, 1 + \frac{t^2}{2} - \frac{t^3}{4})$, so $h^* \in (\frac{1}{4}, 1)$ is uniformly bounded as $t \to 0^+$.

Substituting $h^* \in (\frac{1}{4}, 1)$ into $0 = \Phi(s^*; u, t^2)/t^4 = h^* - \frac{1}{2} + O(t)$ immediately forces $h^* = \frac{1}{2} + O(t)$. Consequently $s^*(u, q) = 1 + \frac{q}{2} - \frac{q^{3/2}}{2} + O(q^2)$ and $1/s^*(u, q) = 1 - \frac{q}{2} + \frac{q^{3/2}}{2} + O(q^2)$. $\square$

---

## 7. Exact Verification Summary and Scope Caveats

The companion pure-stdlib exact verifier `verify.py` (zero floats, zero `complex`, zero `assert`, zero numerical tolerance slack; all computations in `fractions.Fraction`, exact multivariate rational polynomials, and $\mathbb{Q}[\sqrt{5}]$) checks:
1. **Lemma 2.1:** Symbolic verification of the exact quadratic Schur–Cohn identity (SC) in $\mathbb{Q}[a_1, b_1, a_2, b_2]$.
2. **Theorem 1:**
   - Symbolic verification of $c_2(\rho, \theta, g) = \rho(g + 1)[(2 - \rho) g + \rho(2\theta - 1)]$ and $c_2(\rho, \theta, g_{\mathrm{mid}}) = -\frac{\rho(1 - \rho\theta)^2}{2 - \rho} < 0$.
   - Exact rational 2D matrix trajectory simulations on $A = g_{\mathrm{mid}} L J, B = L J$ confirming exponential norm blow-up for naive relaxation ($\theta = 1, \rho \in \{\frac{1}{2}, \frac{3}{2}\}$) and unrelaxed non-unit reflection ($\rho = 1, \theta \in \{\frac{1}{2}, \frac{3}{4}, \frac{3}{2}\}$), plus $A = N_{\{0\}}, B = 0$ for $\rho \in \{-\frac{1}{2}, 2, \frac{5}{2}\}$.
   - Symbolic verification of the master Lyapunov identity (1.5) and exact coercivity identity (1.7) across all $\rho \in (0, 2)$.
   - Symbolic verification of (1.1), (1.2), the exact root factorization at $u = \frac{2 - \rho}{2}$, exact period-4 rational matrix orbits $x_4 = x_0, \|x_k\| = \|x_0\|$ for $\rho \in \{\frac{1}{4}, \frac{1}{2}, \frac{3}{4}, 1, \frac{5}{4}, \frac{3}{2}, \frac{7}{4}\}$, and exact rational norm explosion for $u > \frac{2 - \rho}{2}$.
3. **Theorem 2:**
   - Symbolic verification of the three-operator cocoercive square-completion identity in (a).
   - Symbolic verification of (2.3) ($\mathcal{J}_3(b, c) = 1 - s^2 - (s - 1)^2(2 b + 1)^2$), exact cocoercivity equality of $C = \frac{L_2}{2}(I - J)$, exact period-4 rational orbits at $s = 1$ across interior and endpoint $(b, c)$ pairs, and exponential rational norm growth for $s > 1$.
   - Symbolic verification of (2.4) (endpoint $L_1 = 0$ sharpness for all $\rho \in (0, 2)$), explicit rational $\varepsilon > 0$ witnesses with $|M|^2 > 1$ across $\rho \in (0, 2)$, exact gap $\frac{2}{\rho} - 2(2 - \rho) = \frac{2(\rho - 1)^2}{\rho}$, and symbolic verification of the generalized period-4 line $\frac{2b}{2-\rho} + \frac{\rho}{2} c = 1$ for $\rho \neq 1$.
4. **Theorem 3:**
   - Symbolic verification of (3.3), (3.4), the identity $\theta(2\theta + 1) - (1 + \theta)(2\theta - 1) = 1$, endpoint positivity numerators $2\theta^2 - 2\theta + 1$ and $4\theta^3 + 4\theta^2 + 1$, exact $\mathbb{Q}[\sqrt{5}]$ arithmetic verifying $f'(\theta^*) = 0$, $f(\theta^*) = 10\sqrt{5} - 22 = 4\varphi^{-5}$, and $f(\theta^*) > \frac{1}{3}$ (since $4500 > 4489$), plus negative controls for $\theta \le \frac{1}{2}$ and $u > u_{\mathrm{OG}}(\theta)$.
5. **Theorem 4:**
   - Symbolic verification of the exact coercivity SOS identity (4.3), the exact 1-step SOS contraction identity (4.7)–(4.8) with zero slack, the concavity decomposition of $\Phi(s; u, q)$ in $u$, and the three positive-coefficient polynomials certifying $s_*(q) = \frac{8 + 3q}{8 + q}$ on $[\frac{1}{2}, \frac{4 + q}{8 + q}]$ and $s_{1/2}(q) = \frac{4 + 3q}{4 + 2q}$ at $u = \frac{1}{2}$.
   - Exact rational domination checks over Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 2.9) across $(u, q)$ grids (verifying $\Phi(s_{\mathrm{MT}}; u, q) > \frac{3}{4}\delta^2 > 0$ using exact rational upper/lower bounds and exact symbolic algebra), plus negative controls showing failure when $s \le 2u$ or $s^2 \ge 1 + 2qu$ or $\Phi < 0$.

### Honest Scope Distinctions
- **Global nonlinear theorems:** Theorems 1(b), 2(a), and 4 hold for **all** nonlinear maximally monotone, Lipschitz monotone, and cocoercive operators in arbitrary (possibly infinite-dimensional) real Hilbert spaces.
- **Sharpness / counterexample witnesses:** Theorems 1(a), 1(c), 2(b), and 2(c) construct explicit 2D linear operators on $\mathbb{R}^2$ (which are valid members of the global nonlinear classes), thereby proving global sharpness of the nonlinear frontiers in Theorems 1(b) and 2(a) (at $\rho = 1$ everywhere, and at both endpoints $L_1 = 0$ and $L_2 = 0$ for all $\rho \in (0, 2)$).
- **Linear-operator scope of Theorem 3:** Theorem 3 is an exact necessary-and-sufficient theorem for linear normal operators ($A = a I \ge 0$, normal $B \in \mathcal{M}_0^{\mathrm{Lip}(L)}(\mathbb{R}^d)$, $\ker(A + B) = \{0\}$); global nonlinear sufficiency for $\theta \neq 1$ at $A = 0$ is explicitly left open.
- **Lyapunov upper bound vs. multi-step PEP supremum in Theorem 4:** Theorem 4 gives an exact, zero-slack closed-form nonlinear Lyapunov rate (strictly beating Malitsky–Tam Theorem 2.9 everywhere and breaking $\lambda = \frac{1}{2L}$ up to $\frac{4+q}{8+q} \cdot \frac{1}{L} \to \frac{1}{L}$), rather than the exact unconstrained multi-step PEP worst-case rate.

---

## References

1. Y. Malitsky and M. K. Tam, *A Forward-Backward Splitting Method for Monotone Inclusions Without Cocoercivity*, SIAM Journal on Optimization **30**(2) (2020), 1451–1472. DOI: `10.1137/18M1207260` (`arXiv:1808.04162v4`).
2. J. Rieger and M. K. Tam, *Backward-Forward-Reflected-Backward Splitting for Three Operator Monotone Inclusions*, Applied Mathematics and Computation **381** (2020), 125248 (`arXiv:2001.07327`).
3. Y. Shehu, *The sharp step-size constant for one-call reflection splittings on monotone inclusions*, `arXiv:2609.18373v1` (September 2026).
4. N. H. Nguyen, T. Q. Trinh, and P. T. Vuong, *The Popov's Algorithm with Optimal Bounded Stepsize for Generalized Monotone Variational Inequalities*, `arXiv:2603.06442` (March 2026).
5. A. Mokhtari, A. Ozdaglar, and S. Pattathil, *A Unified Analysis of Extra-gradient and Optimistic Gradient Methods for Saddle Point Problems: Proximal Point Approach*, Proceedings of AISTATS 2020, PMLR **108** (2020), 1497–1507 (see also *Convergence Rate of O(1/k) for Optimistic Gradient and Extragradient Methods in Smooth Convex-Concave Saddle Point Problems*, SIAM Journal on Optimization **30**(4) (2020), 3230–3251, DOI `10.1137/19M127375X`).
6. A. Alacaoglu, A. Böhm, and Y. Malitsky, *Beyond the Golden Ratio for Variational Inequality Algorithms*, Journal of Machine Learning Research **24**(172) (2023), 1–33.
7. É. de Montbrun and J. Renault, *Optimistic Gradient Descent Ascent in Zero-Sum and General-Sum Bilinear Games*, `arXiv:2208.03085` (2022).
8. P. L. Combettes and V. R. Wajs, *Signal recovery by proximal forward-backward splitting*, Multiscale Modeling & Simulation **4**(4) (2005), 1168–1200. DOI: `10.1137/050626090`.
9. P. L. Combettes and I. Yamada, *Compositions and convex combinations of averaged nonexpansive operators*, Journal of Mathematical Analysis and Applications **425**(1) (2015), 55–70 (`arXiv:1407.5100`).
10. P. Giselsson and W. M. Moursi, *On compositions of special cases of Lipschitz continuous operators*, `arXiv:1912.13165` (2019).
11. X. Huang, E. K. Ryu, and W. Yin, *Tight Coefficients of Averaged Operators via Scaled Relative Graph*, Journal of Mathematical Analysis and Applications **490**(1) (2020), 124211 (`arXiv:1912.01593`).
12. G. D'Esposito, *Deriving primal-dual splitting methods for nonsmooth optimization problems: theory and applications*, Master's Thesis, University of Vienna (2022), `https://utheses.univie.ac.at/detail/63161`.
13. H. H. Bauschke and P. L. Combettes, *Convex Analysis and Monotone Operator Theory in Hilbert Spaces*, 2nd ed., Springer, 2017.
14. Z. Opial, *Weak convergence of the sequence of successive approximations for nonexpansive mappings*, Bulletin of the American Mathematical Society **73**(4) (1967), 591–597.
15. M. Upadhyaya, S. Das Gupta, A. B. Taylor, S. Banert, and P. Giselsson, *The AutoLyap software suite for computer-assisted Lyapunov analyses of first-order methods*, `arXiv:2506.24076` (2025/2026).
16. S. Soe, V. Vetrivel, and J.-C. Yao, *On Generalized Forward-Reflected-Backward Method for Monotone Inclusion Problems*, `arXiv:2509.02005` (September 2025).
