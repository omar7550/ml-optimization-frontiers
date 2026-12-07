# Exact Small-$\theta$ Convergence Frontiers, Longer-Memory 3-Cycle Lyapunov Proofs, 2D Period-3 Convex Obstructions, and the Maximally Monotone Phase Transition for the Chambolle–Pock Method

## Pedigree and Open Problem

Let $\mathcal{H}$ and $\mathcal{G}$ be real Hilbert spaces, $f : \mathcal{H} \to (-\infty, +\infty]$ and $g : \mathcal{G} \to (-\infty, +\infty]$ be proper, closed, convex functions, and $L : \mathcal{H} \to \mathcal{G}$ be a bounded linear operator. The **Chambolle–Pock primal–dual method** (Chambolle & Pock, *J. Math. Imaging Vis.* **40**(1):120–145, 2011; `DOI: 10.1007/s10851-010-0251-1`, 5,406 OpenAlex citations as of December 6, 2026) solves the composite convex saddle-point problem
$$
\min_{x \in \mathcal{H}} \max_{y \in \mathcal{G}} \; \mathcal{L}(x, y) := f(x) + \langle L x, y \rangle - g^*(y)
$$
via the iteration (for step sizes $\tau, \sigma > 0$ and extrapolation parameter $\theta \in \mathbb{R}$):
$$
\begin{aligned}
x_{k+1} &= \operatorname{prox}_{\tau f}\bigl(x_k - \tau L^* y_k\bigr), \\
y_{k+1} &= \operatorname{prox}_{\sigma g^*}\bigl(y_k + \sigma L\bigl((1+\theta)x_{k+1} - \theta x_k\bigr)\bigr),
\end{aligned}
\tag{CP}
$$
with dimensionless step-size product $\beta := \tau\sigma\|L\|^2 \ge 0$.

- **Classical theory ($\theta = 1$):** Chambolle & Pock (2011) proved finite-dimensional iterate convergence and $O(1/K)$ ergodic gap rates for $\theta = 1$ under $\beta < 1$; He & Yuan (*SIAM J. Imaging Sci.* **5**(1):119–149, 2012; `DOI: 10.1137/100814494`, 454 citations) subsequently recast the method as a preconditioned proximal point algorithm. Yumin Ma, Xingju Cai, Bo Jiang, & Deren Han (*Understanding the Convergence of the Preconditioned PDHG Method: A View of Indefinite Proximal ADMM*, *J. Sci. Comput.* **94**(3), Article 60, 2023; `DOI: 10.1007/s10915-023-02105-9`, `arXiv:2301.02984` §3, 26 citations) and Ming Yan & Yao Li (*On the Improved Conditions for Some Primal-Dual Algorithms*, *J. Sci. Comput.* **99**(3), Article 74, 2024; `DOI: 10.1007/s10915-024-02537-x`, 25 citations) improved the $\theta = 1$ step-size bound to $\beta < \frac{4}{3}$ (matching the sharp 1D quadratic period-2 obstruction).
- **Large-$\theta$ regime ($\theta > \frac{1}{2}$):** Banert, Upadhyaya, and Giselsson (*Optim. Lett.* **20**(3):503–520, 2026; `DOI: 10.1007/s11590-025-02250-0`, `arXiv:2309.03998`, 20 citations) proved weak Hilbert-space convergence of (CP) for every $\theta > \frac{1}{2}$ under the sharp bound $\beta < \frac{4}{1+2\theta}$ (and $O(1/K)$ ergodic gap convergence for $\theta \ge \frac{1}{2}, \beta \le \frac{4}{1+2\theta}$), leaving weak convergence at $\theta = \frac{1}{2}$ and the entire regime $0 < \theta < \frac{1}{2}$ open.
- **Small-$\theta$ regime ($0 < \theta \le \frac{1}{2}$) and explicit open problem:** Building on the *AutoLyap* SDP framework (Upadhyaya, Banert, Taylor, & Giselsson, *Math. Program.* **209**(1–2):133–170, 2025; `DOI: 10.1007/s10107-024-02061-8`, 40 citations; Upadhyaya, Das Gupta, Taylor, Banert, & Giselsson, `arXiv:2506.24076v2`, 2026, whose Fig. 2 presents numerical residual-summability evidence with $L = I$), Upadhyaya established both an ergodic rate at $\beta \le \beta_{\mathrm{U26}}(\theta)$ (Theorem 3.1) and weak Hilbert-space convergence at strict inequality $\beta < \beta_{\mathrm{U26}}(\theta)$ (Theorem 3.2) for $0 < \theta \le 1$ in `arXiv:2604.06423v1` (*"The Chambolle-Pock method also converges weakly with $0 < \theta \le 1$ and $\tau\sigma\|L\|^2 < 4\theta(2-\theta)/(1 - 2\theta + 9\theta^2 - 4\theta^3)$"*), and stated weak Hilbert-space convergence on $0 < \theta \le \frac{1}{2}$ in the revised version `arXiv:2604.06423v2` (*"The Chambolle-Pock method converges weakly with $0 < \theta \le 1/2$ and $\tau\sigma\|L\|^2 < 4\theta(2-\theta)/(1 - 2\theta + 9\theta^2 - 4\theta^3)$"*, 2026) under the strict bound
  $$
  \beta < \beta_{\mathrm{U26}}(\theta) := \frac{4\theta(2-\theta)}{1 - 2\theta + 9\theta^2 - 4\theta^3},
  $$
  which reaches only $\frac{12}{7} \approx 1.7143 < 2$ at $\theta = \frac{1}{2}$ and $\frac{7}{4} = 1.75$ at $\theta = \frac{1}{4}$, and **explicitly posed in §5** of `arXiv:2604.06423v2` the open problem of deriving closed-form longer-memory Lyapunov functions that enlarge the provable convergence region on $0 < \theta \le \frac{1}{2}$.

---

## Summary of Main Results

Assume $\operatorname{zer}(T) \neq \emptyset$, where $T(x, y) := (\partial f(x) + L^* y) \times (\partial g^*(y) - L x)$ is the KKT operator. Based on our literature search through December 6, 2026, the following results do not appear in prior work:

1. **Lemma 1.1 & Lemma 2.1 (Hilbert-Space Lifting & All-$h$ Conservation Law):** Exact equivalence of Hilbert-space operator-norm PSD inequalities over $\|L\|^2 \le \beta$ (for nonzero Hilbert spaces $\mathcal{H}, \mathcal{G}$) with a finite-dimensional scaled matrix inequality (including automatic strict positivity on $[0, \beta_{\max})$ from a boundary nullspace with nonzero $y$-component), and the exact conservation law
   $$\sum_{1 \le i, j \le h+2} (j - i)\bigl(\lambda^f_{i,j} + \lambda^g_{i,j}\bigr) = 1 - \theta$$
   governing the normalized scalar-block cancellation ansatz for shift-invariant $h$-step-memory quadratic Lyapunov proofs of (CP).
2. **Theorem 1 ($h = 0$ Sharp Frontier on $[\frac{3}{7}, \frac{1}{2}]$):** For every $\theta \in [\frac{3}{7}, \frac{1}{2}]$ and every $0 \le \beta < \frac{4}{1+2\theta}$, (CP) converges weakly to a KKT point from every $(x_0, y_0) \in \mathcal{H}\times\mathcal{G}$ via an explicit **zero-extra-memory ($h=0$), purely quadratic** Lyapunov function with constant anchor metric $M = \bigl(\begin{smallmatrix} I & -\frac{1}{2}L^* \\ -\frac{1}{2}L & I \end{smallmatrix}\bigr)$, and satisfies an $O(1/K)$ ergodic Lagrangian gap rate for every $0 \le \beta \le \frac{4}{1+2\theta}$. In particular, this resolves weak convergence at $\theta = \frac{1}{2}$ up to the exact sharp bound $\beta < 2$.
3. **Theorem 2 ($h = 1$ 3-Cycle Lyapunov Frontier on $[\frac{1}{4}, \frac{1}{2}]$):** Introducing $h = 1$ step of memory unlocks 3-point cyclic monotonicity $(1 \to 2 \to 3 \to 1)$, which carries zero net conservation charge $(+1)+(+1)+(-2)=0$ and enlarges the certified parameter range:
   - **(a) Sharp frontier on $[\frac{8}{25}, \frac{1}{2}]$:** Weak convergence for all $0 \le \beta < \frac{4}{1+2\theta}$ and $O(1/K)$ ergodic gap rate for all $0 \le \beta \le \frac{4}{1+2\theta}$, certified on the continuum $[\frac{8}{25}, \frac{1}{2}]$ by 32 exact rational Bernstein polynomials in **1 single subinterval each**.
   - **(b) Strictly improved certified frontier on $[\frac{1}{4}, \frac{8}{25}]$:** Weak convergence and $O(1/K)$ ergodic gap rate for all $0 \le \beta \le \frac{20}{7 + 4\theta}$ (reaching $\beta = \frac{5}{2} = 2.50$ at $\theta = \frac{1}{4}$, a $+42.9\%$ improvement over $\beta_{\mathrm{U26}}(\frac{1}{4}) = \frac{7}{4}$), certified by 47 exact rational Bernstein polynomials in at most 2 subintervals.
4. **Theorem 3 (2D Period-3 Convex Obstruction, Exponential Divergence & Linear-Quadratic Spectral Localization):**
   - **(a) Exact period-3 ceiling:** For every $\theta > 0$, define
     $$\beta_{T3}(\theta) := \frac{2\sqrt{1+3\theta+3\theta^2}+1+3\theta}{(1+\theta)^2} = \frac{3}{2\sqrt{1+3\theta+3\theta^2}-(1+3\theta)} < 3.$$
     At $\beta = \beta_{T3}(\theta)$, an explicit 4-facet polyhedral convex pair $(f, g^*)$ on $\mathbb{R}^2$ with unique KKT point $(0, 0)$ yields a non-converging period-3 equilateral-triangle cycle. Moreover, $\beta_{T3}(\theta) < \frac{4}{1+2\theta}$ if and only if
     $$0 < \theta < \theta_{2,3} := \frac{4\sqrt{5} - 5}{22} \approx 0.179285,$$
     refuting the $\frac{4}{1+2\theta}$ ceiling on $(0, \theta_{2,3})$ and dropping the $\theta \to 0^+$ limit from $4$ to $3$.
   - **(b) Exponential divergence for all $\beta > \beta_{T3}(\theta)$:** For every $\theta > 0$ and every $\beta > \beta_{T3}(\theta)$, an explicit finite-valued **2-homogeneous** proper closed convex gauge-squared pair $(f, g^*)$ on $\mathbb{R}^2$ with unique KKT point $(0, 0)$ drives $\|x_k\| = \rho^k \to +\infty$ exponentially ($\rho > 1$).
   - **(c) Linear-quadratic spectral localization and finite-dimensional geometric convergence:** In contrast, for arbitrary bounded self-adjoint $A, B \succeq 0$ and bounded linear $L$ with $\|L\|^2 = \beta < \frac{4}{1+2\theta}$ on any real Hilbert space and any $\theta > 0$, the linear iteration operator $T_{\mathrm{LQ}}$ satisfies $\sigma(T_{\mathrm{LQ}}) \subseteq \mathbb{D} \cup \{1\}$ and $\ker((T_{\mathrm{LQ}} - I)^2) = \ker(T_{\mathrm{LQ}} - I)$, yielding geometric convergence in finite dimensions. Thus non-quadratic convexity is structurally necessary to break $\frac{4}{1+2\theta}$ in finite dimensions (without claiming infinite-dimensional iterate convergence or a minimum dimension for general nonlinear obstructions).
5. **Theorem 4 (Exact Maximally Monotone-vs-Convex Phase Transition at $\theta = 1$):** For arbitrary maximally monotone operators $(A, B)$ replacing $(\partial f, \partial g^*)$:
   - **(a)** At $\beta = 0$ ($L = 0$), (CP) decouples into two independent firmly nonexpansive resolvent iterations and converges weakly for every $\theta \in \mathbb{R}$. At $\theta = 1$ and $0 \le \beta < \frac{4}{3}$, (CP) converges weakly on arbitrary infinite-dimensional real Hilbert spaces via an explicit parameter-free 1-digit rational purely monotone Lyapunov function ($M = I$), complementing the prior $\beta < \frac{4}{3}$ results of Ma–Cai–Jiang–Han (2023) and Yan–Li (2024).
   - **(b)** Universal convergence fails at every $(\theta, \beta) \notin (\mathbb{R} \times \{0\}) \cup (\{1\} \times (0, \frac{4}{3}))$: for $\theta \in (0, \infty) \setminus \{1\}$ and $\beta > 0$, the 2D maximally monotone skew-adjoint pair $A = B = \sqrt{\theta\beta}J$, $L = \sqrt{\beta}I_2$ (normalized $\tau = \sigma = 1$) has unique zero $(0, 0)$ and exact Schur–Cohn determinant $\mathcal{J} = -4\beta^3\theta(1-\theta)^2 < 0$, causing generic exponential divergence ($r(T_{\mathrm{MM}}) > 1$) for every $\beta > 0$; for $\theta \le 0$ and $\beta > 0$, the scalar bilinear pair $A = B = 0, L = \sqrt{\beta}$ has $\det(T_{\mathrm{MM}}) = 1 - \theta\beta \ge 1$ (giving generic exponential divergence when $\theta < 0$, and non-convergent orbits when $\theta = 0$ — bounded rotation for $0 < \beta < 4$, linear growth / period-2 orbit at $\beta = 4$, and generic exponential divergence for $\beta > 4$); and at $\theta = 1, \beta \ge \frac{4}{3}$, the same scalar pair has $p(-1) = 4 - 3\beta \le 0$ (period-2 orbit at $\beta = \frac{4}{3}$ and generic exponential divergence for $\beta > \frac{4}{3}$).
   - Hence the exact universal weak-convergence region for maximally monotone (CP) over $(\theta, \beta) \in \mathbb{R} \times [0, \infty)$ is
     $$(\mathbb{R} \times \{0\}) \;\cup\; \bigl(\{1\} \times (0, \tfrac{4}{3})\bigr).$$

All rational polynomial identities, Bernstein positivity certificates, $\mathbb{Q}(\sqrt{3})$ period-3 and spiral witnesses, Jury conditions, and Schur–Cohn identities are independently machine-verified in pure Python 3 exact `Fraction` arithmetic in `verify.py`.

---

## 1. Normalization, Subgradient Equations, and Hilbert-Space Lifting

### 1.1 Exact Normalization and KKT Shift

Given any $\tau, \sigma > 0$, proper closed convex $f, g^*$, bounded linear $L : \mathcal{H} \to \mathcal{G}$, and KKT point $(x^\star, y^\star)$ satisfying $-L^* y^\star \in \partial f(x^\star)$ and $L x^\star \in \partial g^*(y^\star)$, define the rescaled and shifted variables
$$
\tilde{x}_k := \tau^{-1/2}(x_k - x^\star), \qquad \tilde{y}_k := \sigma^{-1/2}(y_k - y^\star), \qquad \tilde{L} := \sqrt{\tau\sigma}\,L,
$$
and the shifted proper closed convex functions
$$
\begin{aligned}
\tilde{f}(\tilde{x}) &:= f\bigl(x^\star + \tau^{1/2}\tilde{x}\bigr) - f(x^\star) + \bigl\langle \tau^{1/2} L^* y^\star, \tilde{x} \bigr\rangle \ge 0, \\
\tilde{g}^*(\tilde{y}) &:= g^*\bigl(y^\star + \sigma^{1/2}\tilde{y}\bigr) - g^*(y^\star) - \bigl\langle \sigma^{1/2} L x^\star, \tilde{y} \bigr\rangle \ge 0.
\end{aligned}
$$
Then $\tilde{f}(0) = \tilde{g}^*(0) = 0$, $0 \in \partial\tilde{f}(0)$, $0 \in \partial\tilde{g}^*(0)$, $\|\tilde{L}\|^2 = \tau\sigma\|L\|^2 = \beta$, the primal–dual Lagrangian gap is $\mathcal{L}(x, y^\star) - \mathcal{L}(x^\star, y) = \tilde{f}(\tilde{x}) + \tilde{g}^*(\tilde{y}) \ge 0$, and (CP) becomes the normalized iteration with $\tau = \sigma = 1$. Dropping tildes, for every starting point $(x_0, y_0) \in \mathcal{H} \times \mathcal{G}$, the resolvents $\operatorname{prox}_f, \operatorname{prox}_{g^*}$ are single-valued with full domain, so $(x_k, y_k)$ is globally well-defined for all $k \ge 0$, and for every $k \ge 1$ we have $f(x_k) < \infty$, $g^*(y_k) < \infty$, and
$$
u_k := -\Delta x_k - L^* y_{k-1} \in \partial f(x_k), \qquad v_k := -\Delta y_k + L(x_k + \theta \Delta x_k) \in \partial g^*(y_k),
\tag{1.1}
$$
where $\Delta x_k := x_k - x_{k-1}$ and $\Delta y_k := y_k - y_{k-1}$. Writing $F_k := f(x_k) \ge 0$ and $G_k := g^*(y_k) \ge 0$, subgradient convexity gives for all $i, j \ge 1$:
$$
\begin{aligned}
S^f_{i,\star} &:= 2\langle u_i, x_i \rangle - 2 F_i \ge 0, & S^f_{i,j} &:= 2\langle u_i, x_i - x_j \rangle - 2(F_i - F_j) \ge 0, \\
S^g_{i,\star} &:= 2\langle v_i, y_i \rangle - 2 G_i \ge 0, & S^g_{i,j} &:= 2\langle v_i, y_i - y_j \rangle - 2(G_i - G_j) \ge 0.
\end{aligned}
\tag{1.2}
$$
Crucially, none of the inequalities in (1.2) evaluates $f$ or $g^*$ at index $0$, so all Lyapunov bounds apply from arbitrary $(x_0, y_0) \in \mathcal{H} \times \mathcal{G}$.

### 1.2 Exact Hilbert-Space Operator-Norm Lifting Lemma

**Lemma 1.1 (Hilbert-Space Lifting & Automatic Monotonicity in $\beta$).**
*Let $\mathcal{H} \neq \{0\}$ and $\mathcal{G} \neq \{0\}$ be nonzero real Hilbert spaces, $A \in \mathbb{S}^m$, $B \in \mathbb{S}^n$, $C \in \mathbb{R}^{n \times m}$, and $\beta_{\max} > 0$. For any bounded linear operator $L : \mathcal{H} \to \mathcal{G}$, define the bounded self-adjoint block operator on $\mathcal{H}^m \times \mathcal{G}^n$:*
$$
\mathcal{W}(L) := \begin{pmatrix} A \otimes I_{\mathcal{H}} & C^\top \otimes L^* \\ C \otimes L & B \otimes I_{\mathcal{G}} \end{pmatrix},
\qquad
W_s(\beta) := \begin{pmatrix} A & C^\top \\ C & \beta^{-1} B \end{pmatrix} \in \mathbb{S}^{m+n}.
$$
1. *(Exact equivalence)* $\mathcal{W}(L) \succeq 0$ for all bounded linear $L : \mathcal{H} \to \mathcal{G}$ with $\|L\|^2 \le \beta_{\max}$ if and only if $W_s(\beta_{\max}) \succeq 0$. (The sufficiency direction ($\Leftarrow$) and parts (2)–(3) below hold for arbitrary real Hilbert spaces, including trivial ones; only ($\Rightarrow$) requires $\mathcal{H} \neq \{0\}$ and $\mathcal{G} \neq \{0\}$.)
2. *(Strict coercivity for all $0 \le \|L\|^2 \le \beta_{\max}$)* If $W_s(\beta_{\max}) \succ 0$ and $B \succ 0$, then there exists $c > 0$ depending only on $(A, B, C, \beta_{\max})$ such that $\mathcal{W}(L) \succeq c\,I_{\mathcal{H}^m \times \mathcal{G}^n}$ for every bounded linear $L$ with $0 \le \|L\|^2 \le \beta_{\max}$.
3. *(Strict upgrade on $0 \le \|L\|^2 < \beta_{\max}$ from a boundary nullspace)* Suppose $B \succ 0$, $W_s(\beta_{\max}) \succeq 0$, and $\ker(W_s(\beta_{\max})) = \operatorname{span}\{v_s\}$ is 1-dimensional with $v_s = (v_x, v_y) \in \mathbb{R}^m \times \mathbb{R}^n$ satisfying $v_y \neq 0$. Then for every $0 \le \beta < \beta_{\max}$, there exists $c(\beta) > 0$ such that $\mathcal{W}(L) \succeq c(\beta)\,I_{\mathcal{H}^m \times \mathcal{G}^n}$ for every bounded linear $L$ with $\|L\|^2 \le \beta$.

*Proof.*
1. ($\Leftarrow$) Assume $W_s(\beta_{\max}) \succeq 0$. Then $B \succeq 0$ and, by the generalized Schur complement theorem, $\operatorname{im}(C) \subseteq \operatorname{im}(B)$ and $A \succeq \beta_{\max}\,C^\top B^+ C$, where $B^+$ is the Moore–Penrose pseudoinverse. Let $R := (C^\top B^+ C)^{1/2} \in \mathbb{S}^m_+$, and write $\tilde{x} \in \mathcal{H}^m, \tilde{y} \in \mathcal{G}^n$. Expanding $\langle (\tilde{x}, \tilde{y}), \mathcal{W}(L)(\tilde{x}, \tilde{y}) \rangle$ by completing the square in $B \otimes I_{\mathcal{G}}$ (valid since $\operatorname{im}(C \otimes L) \subseteq \operatorname{im}(B) \otimes \mathcal{G}$) gives
   $$
   \begin{aligned}
   \langle (\tilde{x}, \tilde{y}), \mathcal{W}(L)(\tilde{x}, \tilde{y}) \rangle
   &= \bigl\| (B^{1/2} \otimes I_{\mathcal{G}})\tilde{y} + ((B^+)^{1/2} C \otimes L)\tilde{x} \bigr\|^2 \\
   &\quad + \langle \tilde{x}, (A \otimes I_{\mathcal{H}})\tilde{x} \rangle - \bigl\| (R \otimes L)\tilde{x} \bigr\|^2.
   \end{aligned}
   $$
   Because $(R \otimes L) = (I_m \otimes L)(R \otimes I_{\mathcal{H}})$ and $\|I_m \otimes L\| = \|L\|$, we have
   $$
   \bigl\| (R \otimes L)\tilde{x} \bigr\|^2 \le \|L\|^2 \bigl\| (R \otimes I_{\mathcal{H}})\tilde{x} \bigr\|^2 = \|L\|^2 \langle \tilde{x}, (C^\top B^+ C \otimes I_{\mathcal{H}})\tilde{x} \rangle \le \langle \tilde{x}, (A \otimes I_{\mathcal{H}})\tilde{x} \rangle
   $$
   whenever $\|L\|^2 \le \beta_{\max}$.
   ($\Rightarrow$) For nonzero unit vectors $e_1 \in \mathcal{H}, e_2 \in \mathcal{G}$ and rank-1 operator $L(x) = \sqrt{\beta_{\max}}\langle x, e_1 \rangle e_2$, restricting to $\operatorname{span}\{e_1\}^m \times \operatorname{span}\{e_2\}^n$ and rescaling the $\mathcal{G}$-component by $\beta_{\max}^{-1/2}$ yields $W_s(\beta_{\max}) \succeq 0$.
2. If $W_s(\beta_{\max}) \succ 0$ and $B \succ 0$, pick $\varepsilon > 0$ small enough that $B - \varepsilon I_n \succ 0$ and $\bigl(\begin{smallmatrix} A - \varepsilon I_m & C^\top \\ C & \beta_{\max}^{-1}(B - \varepsilon I_n) \end{smallmatrix}\bigr) \succeq 0$. Applying part (1) to $(A - \varepsilon I_m, B - \varepsilon I_n, C)$ gives $\mathcal{W}(L) - \varepsilon I \succeq 0$ for all $\|L\|^2 \le \beta_{\max}$ (including $L = 0$).
3. Fix $0 \le \beta < \beta_{\max}$. Since $B \succ 0$, for any $0 < \beta' < \beta_{\max}$ we have
   $$
   W_s(\beta') = W_s(\beta_{\max}) + \bigl((\beta')^{-1} - \beta_{\max}^{-1}\bigr)\begin{pmatrix} 0 & 0 \\ 0 & B \end{pmatrix}.
   $$
   For any nonzero $u = (u_x, u_y) \in \mathbb{R}^{m+n}$, either $u \notin \operatorname{span}\{v_s\}$ (so $u^\top W_s(\beta_{\max}) u > 0$) or $u = \alpha v_s$ with $\alpha \neq 0$ (so $u_y = \alpha v_y \neq 0$, giving $u_y^\top B u_y > 0$). Hence $W_s(\beta') \succ 0$ for every $\beta' \in (0, \beta_{\max})$. Taking $\beta' := \max(\beta, \frac{1}{2}\beta_{\max}) \in (0, \beta_{\max})$ and applying part (2) on $[0, \beta']$ gives $\mathcal{W}(L) \succeq c(\beta') I$ for all $0 \le \|L\|^2 \le \beta$. $\square$

---

## 2. Universal All-$h$ Anchor-Symmetry Conservation Law

Consider a shift-invariant purely quadratic Lyapunov function with $h \ge 0$ steps of extra memory, expressed in the coordinates $z_k := (x_k, y_k)$ and increments $d_{k+r} := (\Delta x_{k+r}, \Delta y_{k+r})$ for $1 \le r \le h+1$:
$$
V_h(k) := \langle z_k, M z_k \rangle + 2 \sum_{r=1}^{h+1} \langle z_k, N_r d_{k+r} \rangle + \langle D_k, R D_k \rangle,
\qquad D_k := (d_{k+1}, \dots, d_{k+h+1}),
\tag{2.1}
$$
where $M = M^* \in \mathcal{L}(\mathcal{H}\times\mathcal{G})$ has scalar-block structure $M = \bigl(\begin{smallmatrix} m_{11} I & m_{12} L^* \\ m_{12} L & m_{22} I \end{smallmatrix}\bigr)$, $N_r = \bigl(\begin{smallmatrix} n_{r,11} I & n_{r,12} L^* \\ n_{r,21} L & n_{r,22} I \end{smallmatrix}\bigr)$, and $R = R^*$ has the matching Kronecker-with-$L$ structure.

To certify one-step descent $V_h(k) - V_h(k+1) \ge 0$, we combine nonnegative multiples of the inequalities (1.2) over the window $\{k+1, \dots, k+h+2\}$ (shifted to $\{1, \dots, h+2\}$ by shift invariance):
$$
S_{\mathrm{quad}} := \sum_{i=1}^{h+2} \bigl(a_i \cdot 2\langle u_i, x_i \rangle + b_i \cdot 2\langle v_i, y_i \rangle\bigr) + \sum_{1 \le i \neq j \le h+2} \bigl(\lambda^f_{i,j} \cdot 2\langle u_i, x_i - x_j \rangle + \lambda^g_{i,j} \cdot 2\langle v_i, y_i - y_j \rangle\bigr),
\tag{2.2}
$$
with normalized star weights $\sum_{i=1}^{h+2} a_i = \sum_{i=1}^{h+2} b_i = 1$ ($a_i, b_i \ge 0$) and pairwise weights $\lambda^f_{i,j}, \lambda^g_{i,j} \ge 0$.

**Lemma 2.1 (Universal Anchor-Symmetry Conservation Law).**
*In the normalized scalar-block cancellation ansatz (2.1)–(2.2) for $V_h(0) - V_h(1) - S_{\mathrm{quad}}$, the scalar-block coefficients of the cross terms linear in the anchor $z_0 = (x_0, y_0)$ vanish identically if and only if $N_r = \sum_{j=r+1}^{h+2} S_j$ ($1 \le r \le h+1$) and $M = \sum_{j=1}^{h+2} S_j$, where $2\langle z_0, S_r d_r \rangle$ is the negative of the $(z_0, d_r)$ cross-block of $S_{\mathrm{quad}}$. Under normalized star weights $\sum_i a_i = \sum_i b_i = 1$, this uniquely yields $m_{11} = m_{22} = 1$, while scalar-block symmetry $m_{12} = m_{21}$ (giving $M_{12} = M_{21}^*$ for every $L$) holds if and only if*
$$
\sum_{1 \le i, j \le h+2} (j - i)\bigl(\lambda^f_{i,j} + \lambda^g_{i,j}\bigr) = 1 - \theta.
\tag{2.3}
$$
*(At $L = 0$, the actual off-diagonal operator blocks $m_{12} L^*$ and $m_{21} L$ vanish identically regardless of whether $m_{12} = m_{21}$; thus (2.3) is the exact necessary and sufficient condition for the $L$-independent scalar-block symmetry ansatz.)*

*Proof.* Since $z_1 = z_0 + d_1$, the terms linear in $z_0$ inside $V_h(0) - V_h(1)$ are
$$
2\langle z_0, (N_1 - M) d_1 \rangle + 2\sum_{r=2}^{h+1} \langle z_0, (N_r - N_{r-1}) d_r \rangle - 2\langle z_0, N_{h+1} d_{h+2} \rangle.
$$
By definition of $S_r$, the terms linear in $z_0$ inside $-S_{\mathrm{quad}}$ are $+2\sum_{r=1}^{h+2} \langle z_0, S_r d_r \rangle$. Equating each coefficient of $d_r$ to zero gives $N_{h+1} = S_{h+2}$, $N_r - N_{r-1} = -S_r$ for $2 \le r \le h+1$, and $N_1 - M = -S_1$, hence by backward telescoping $N_r = \sum_{j=r+1}^{h+2} S_j$ and $M = \sum_{j=1}^{h+2} S_j$.

For the entries of $M$, expand (1.1) in $x_i = x_0 + \sum_{r=1}^i \Delta x_r$ and $y_i = y_0 + \sum_{r=1}^i \Delta y_r$:
- In $2\langle u_i, x_i \rangle = 2\langle -\Delta x_i - L^* y_{i-1}, x_i \rangle$: the $z_0 \times z_0$ term is $-2\langle L^* y_0, x_0 \rangle$, the sum of $(x_0, \Delta x_r)$ coefficients is $-1$, the sum of $(x_0, L^* \Delta y_r)$ coefficients is $-(i-1)$, and the sum of $(y_0, L \Delta x_r)$ coefficients is $-i$.
- In $2\langle v_i, y_i \rangle = 2\langle -\Delta y_i + L(x_i + \theta \Delta x_i), y_i \rangle$: the $z_0 \times z_0$ term is $+2\langle L x_0, y_0 \rangle$, the sum of $(y_0, \Delta y_r)$ coefficients is $-1$, the sum of $(x_0, L^* \Delta y_r)$ coefficients is $+i$, and the sum of $(y_0, L \Delta x_r)$ coefficients is $+(i + \theta)$.
- Summing over $i$ with $\sum a_i = \sum b_i = 1$: the $z_0 \times z_0$ terms cancel identically; $m_{11} = \sum a_i = 1$; $m_{22} = \sum b_i = 1$; and the star contribution to $M_{12} - M_{21}^*$ is
  $$
  \sum_{i=1}^{h+2}\bigl(a_i(i-1) - b_i i\bigr) - \sum_{i=1}^{h+2}\bigl(a_i i - b_i(i+\theta)\bigr) = -\sum_{i=1}^{h+2} a_i + \theta\sum_{i=1}^{h+2} b_i = -(1 - \theta).
  $$
- For each pairwise term: in $2\langle u_i, x_i - x_j \rangle$, the sole $z_0$-cross contribution comes from $-2\langle L^* y_0, x_i - x_j \rangle$, giving $\Delta M_{21} = -(j - i)$ and $\Delta M_{12} = 0$; in $2\langle v_i, y_i - y_j \rangle$, the sole $z_0$-cross contribution comes from $+2\langle L x_0, y_i - y_j \rangle$, giving $\Delta M_{12} = +(j - i)$ and $\Delta M_{21} = 0$. In both cases, $\Delta(M_{12} - M_{21}^*) = +(j - i)$.

Setting $M_{12} - M_{21}^* = 0$ yields (2.3). $\square$

**Structural consequence:**
1. For pure **monotonicity** (without cyclic monotonicity), every pairwise term $\langle u_i - u_j, x_i - x_j \rangle \ge 0$ enforces $\lambda_{i,j} = \lambda_{j,i}$, contributing $(j-i)\lambda_{i,j} + (i-j)\lambda_{j,i} = 0$ to (2.3); hence (2.3) can only be satisfied by pure monotonicity at $\theta = 1$ (explaining Theorem 4).
2. At $h = 0$ ($i, j \in \{1, 2\}$), only 2-cycles $(1, 2) + (2, 1)$ exist with zero net charge. At $h = 1$ ($i, j \in \{1, 2, 3\}$), **3-point cyclic monotonicity** $(1 \to 2 \to 3 \to 1)$ becomes available with zero net conservation charge $(+1)+(+1)+(-2)=0$, enlarging the certified step-size region (Theorem 2).
3. Because $S_{\mathrm{quad}} \ge 2\sum_{i=1}^{h+2}(c^f_i F_i + c^g_i G_i)$ where
   $$
   c^f_i := a_i + \sum_{j \neq i}(\lambda^f_{i,j} - \lambda^f_{j,i}), \qquad c^g_i := b_i + \sum_{j \neq i}(\lambda^g_{i,j} - \lambda^g_{j,i}),
   \tag{2.4}
   $$
   choosing star weights $(a_i, b_i)$ so that $c^f_i \ge 0, c^g_i \ge 0$ yields a **purely quadratic** Lyapunov function with **no function-value terms**, simultaneously delivering weak convergence (via Opial's lemma) and an $O(1/K)$ ergodic Lagrangian gap rate (since $\sum_i c^f_i = \sum_i c^g_i = 1$).

---

## 3. Theorem 1: Zero-Extra-Memory ($h = 0$) Sharp Frontier on $\theta \in [\frac{3}{7}, \frac{1}{2}]$

**Theorem 1.** *Let $\theta \in [\frac{3}{7}, \frac{1}{2}]$, let $\tau, \sigma > 0$, let $f : \mathcal{H} \to (-\infty, +\infty]$ and $g : \mathcal{G} \to (-\infty, +\infty]$ be proper, closed, convex functions on real Hilbert spaces $\mathcal{H}, \mathcal{G}$, and let $L : \mathcal{H} \to \mathcal{G}$ be bounded linear with $\operatorname{zer}(T) \neq \emptyset$. Let $\beta := \tau\sigma\|L\|^2$.*
1. *If $0 \le \beta < \frac{4}{1+2\theta}$, then for every starting point $(x_0, y_0) \in \mathcal{H} \times \mathcal{G}$, the sequence $(x_k, y_k)$ generated by (CP) converges weakly to a KKT point $(x^\star, y^\star) \in \operatorname{zer}(T)$.*
2. *If $0 \le \beta \le \frac{4}{1+2\theta}$, then the ergodic iterates $\bar{x}_K := \frac{1}{K}\sum_{k=1}^K \bigl((\frac{4}{3}-\theta)x_k + (\theta-\frac{1}{3})x_{k+1}\bigr)$ and $\bar{y}_K := \frac{1}{K}\sum_{k=1}^K y_k$ satisfy the $O(1/K)$ primal–dual Lagrangian gap bound*
   $$
   0 \le \mathcal{L}(\bar{x}_K, y^\star) - \mathcal{L}(x^\star, \bar{y}_K) \le \frac{V_0(0)}{2K} \qquad \forall K \ge 1.
   $$

*Proof.* Apply the normalization of Section 1.1. Take $h = 0$ in (2.1)–(2.2) with the explicit rational parameters:
$$
a_1 = a_2 = \frac{1}{2}, \qquad b_1 = \frac{5}{6}, \qquad b_2 = \frac{1}{6},
$$
$$
\lambda^f_{1,2} = \frac{1}{2} + \frac{1}{6}\theta, \qquad \lambda^f_{2,1} = \frac{7}{6}\theta - \frac{1}{3}, \qquad \lambda^g_{1,2} = \frac{1}{6}, \qquad \lambda^g_{2,1} = 0,
$$
and increment matrix $R(\theta)$ on $(\Delta x_{k+1}, \Delta y_{k+1})$ given by
$$
R(\theta) = \begin{pmatrix} \bigl(\frac{11}{6}\theta - \frac{3}{10}\bigr)I_{\mathcal{H}} & -\frac{1}{10} L^* \\ -\frac{1}{10} L & \bigl(\frac{1}{6} + \frac{1}{5(1+2\theta)}\bigr) I_{\mathcal{G}} \end{pmatrix}.
$$
Check every hypothesis on $\theta \in [\frac{3}{7}, \frac{1}{2}]$:
1. **Nonnegativity of multipliers and function-value coefficients:** $\lambda^f_{1,2} \ge \frac{4}{7} > 0$, $\lambda^f_{2,1} \ge \frac{1}{6} > 0$, $\lambda^g_{1,2} = \frac{1}{6} > 0$, and the conservation law (2.3) holds identically: $\lambda^f_{1,2} - \lambda^f_{2,1} + \lambda^g_{1,2} = (\frac{5}{6}-\theta) + \frac{1}{6} = 1 - \theta$. By (2.4),
   $$
   c^f_1 = \frac{4}{3} - \theta > 0, \qquad c^f_2 = \theta - \frac{1}{3} > 0, \qquad c^g_1 = 1, \qquad c^g_2 = 0,
   $$
   with $c^f_1 + c^f_2 = 1$ and $c^g_1 + c^g_2 = 1$.
2. **Anchor metric $M \succ 0$:** Lemma 2.1 gives the constant matrices
   $$
   M = \begin{pmatrix} I_{\mathcal{H}} & -\frac{1}{2}L^* \\ -\frac{1}{2}L & I_{\mathcal{G}} \end{pmatrix}, \qquad N_1 = \begin{pmatrix} \frac{1}{2}I_{\mathcal{H}} & 0 \\ (\frac{5}{6}\theta - \frac{1}{2})L & \frac{1}{6}I_{\mathcal{G}} \end{pmatrix}.
   $$
   Its scaled $2 \times 2$ matrix at $\beta_{\max}(\theta) := \frac{4}{1+2\theta}$ has $\det M_s(\beta_{\max}) = \frac{1+2\theta}{4} - \frac{1}{4} = \frac{\theta}{2} > 0$, so by Lemma 1.1(2), $M$ defines an equivalent Hilbert-space norm $\|\cdot\|_M$ on $\mathcal{H}\times\mathcal{G}$ for all $0 \le \beta \le \beta_{\max}(\theta)$.
3. **Exact one-step descent identity:** By Lemma 2.1, $V_0(k) - V_0(k+1) - S_{\mathrm{quad}}(k) = \langle d^{(k)}, \mathcal{W}^{(0)}(L) d^{(k)} \rangle$ where $d^{(k)} = (\Delta x_{k+1}, \Delta x_{k+2}, \Delta y_{k+1}, \Delta y_{k+2})$. At $\beta_{\max}(\theta) = \frac{4}{1+2\theta}$, multiplying the $y$-block by $\beta_{\max}(\theta)^{-1} = \frac{1+2\theta}{4}$ automatically cancels the sole $(1+2\theta)$ denominator in $R_{22}(\theta)$; equivalently, in `verify.py` we form $(1+2\theta) W^{(0)}_s(\beta_{\max})$ and cancel the extra $(1+2\theta)$ factor to obtain $W^{(0)}_s(\beta_{\max}) \in \mathbb{S}^4[\theta]$ directly as a pure polynomial matrix satisfying the exact period-2 nullspace identity
   $$
   W^{(0)}_s(\beta_{\max})\,v_s = 0, \qquad v_s := (1, -1, 2, -2)^\top.
   $$
   Projecting $W^{(0)}_s(\beta_{\max})$ onto the 3D integer complement spanned by the columns of
   $$
   Q_3 := \begin{pmatrix} 1 & 0 & -2 \\ 1 & 0 & 0 \\ 0 & 1 & 1 \\ 0 & 1 & 0 \end{pmatrix}
   $$
   produces $M_3(\theta) := Q_3^\top W^{(0)}_s(\beta_{\max}) Q_3 \in \mathbb{S}^3[\theta]$. Exact rational Bernstein certification (1 single unsplit interval on $[\frac{3}{7}, \frac{1}{2}]$, verified in `verify.py`) proves that all 3 leading principal minors of $M_3(\theta)$ (degrees $1, 2, 3$) and both leading principal minors of $(1+2\theta)B_y(\theta)$ (degrees $1, 2$) are strictly positive on $[\frac{3}{7}, \frac{1}{2}]$. Since $v_{s,y} = (2, -2)^\top \neq 0$, Lemma 1.1(1) gives $\mathcal{W}^{(0)}(L) \succeq 0$ for all $0 \le \beta \le \beta_{\max}(\theta)$, and Lemma 1.1(3) upgrades this to $\mathcal{W}^{(0)}(L) \succeq c(\theta, \beta) I$ with $c(\theta, \beta) > 0$ for all $0 \le \beta < \beta_{\max}(\theta)$.
4. **Coercivity of $V_0(k)$:** Subtracting $S_{\mathrm{pos}}(k) := \frac{3}{4}(2\langle u_{k+1}, x_{k+1}\rangle + 2\langle v_{k+1}, y_{k+1}\rangle) \ge \frac{3}{2}(F_{k+1} + G_{k+1}) \ge 0$ from $V_0(k)$ gives $V_0(k) = \langle w_k, \mathcal{V}_p^{(0)}(L) w_k \rangle + S_{\mathrm{pos}}(k)$ on $w_k := (x_k, \Delta x_{k+1}, y_k, \Delta y_{k+1})$. Multiplying by $(1+2\theta)$ yields pure polynomial matrices whose 4 leading principal minors of $(1+2\theta)V_{p,s}^{(0)}(\beta_{\max})$ (degrees $1, 3, 5, 7$) and 2 leading principal minors of $(1+2\theta)V_y^{(0)}$ (degrees $1, 2$) are all Bernstein-certified strictly positive on $[\frac{3}{7}, \frac{1}{2}]$ in 1 single subinterval each. By Lemma 1.1(2), there exists $\alpha_V > 0$ such that
   $$
   V_0(k) \ge \alpha_V \bigl(\|x_k\|^2 + \|y_k\|^2 + \|\Delta x_{k+1}\|^2 + \|\Delta y_{k+1}\|^2\bigr) \ge 0 \qquad \forall k \ge 0.
   \tag{3.1}
   $$
5. **Ergodic $O(1/K)$ gap rate ($0 \le \beta \le \beta_{\max}$):** Summing $V_0(k) - V_0(k+1) \ge 2\bigl((\frac{4}{3}-\theta)F_{k+1} + (\theta-\frac{1}{3})F_{k+2} + G_{k+1}\bigr)$ over $k = 0, \dots, K-1$, using $V_0(K) \ge 0$ and convexity of $f, g^*$ (since $(\frac{4}{3}-\theta) + (\theta-\frac{1}{3}) = 1$ with both weights positive), gives $2K\bigl(f(\bar{x}_K) + g^*(\bar{y}_K)\bigr) \le V_0(0)$.
6. **Weak convergence ($0 \le \beta < \beta_{\max}$):** Summing $V_0(k) - V_0(k+1) \ge c(\theta, \beta)(\|\Delta x_{k+1}\|^2 + \|\Delta x_{k+2}\|^2 + \|\Delta y_{k+1}\|^2 + \|\Delta y_{k+2}\|^2)$ shows that $(V_0(k))_{k \ge 0}$ is nonincreasing and bounded below by $0$, so $\lim_{k\to\infty} V_0(k)$ exists, $(x_k, y_k)$ is bounded by (3.1), and $\Delta x_k \to 0, \Delta y_k \to 0$ strongly. Because $V_0(k) = \|z_k\|_M^2 + 2\langle z_k, N_1 d_{k+1}\rangle + \langle d_{k+1}, R d_{k+1}\rangle$ and $d_{k+1} \to 0$ strongly while $(z_k)$ is bounded, $\lim_{k\to\infty} \|z_k\|_M^2 = \lim_{k\to\infty} V_0(k)$ exists for **every** KKT point $(x^\star, y^\star)$. Finally, $T = (\partial f \times \partial g^*) + \bigl(\begin{smallmatrix} 0 & L^* \\ -L & 0 \end{smallmatrix}\bigr)$ is maximally monotone by Rockafellar's sum theorem, and by (1.1),
   $$
   \begin{pmatrix} u_{k+1} + L^* y_{k+1} \\ v_{k+1} - L x_{k+1} \end{pmatrix} = \begin{pmatrix} -\Delta x_{k+1} + L^* \Delta y_{k+1} \\ -\Delta y_{k+1} + \theta L \Delta x_{k+1} \end{pmatrix} \in T(x_{k+1}, y_{k+1})
   $$
   converges strongly to $(0, 0)$. By weak-strong sequential closedness of the graph of a maximally monotone operator, every weak cluster point of $(x_k, y_k)$ belongs to $\operatorname{zer}(T)$. Opial's lemma in $(\mathcal{H}\times\mathcal{G}, \langle\cdot,\cdot\rangle_M)$ yields weak convergence of $(x_k, y_k)$ to a KKT point. $\square$

*Remark 3.1.* Upadhyaya's (`arXiv:2604.06423v2`, Definition 3.1) Lyapunov function contains a nonzero duality-gap (function-value) term for $\theta < 1$, so it is **not** an exact specialization of our purely quadratic family (2.1). For comparison, within our purely quadratic $h = 0$ family, setting $\lambda^f_{2,1} = \lambda^g_{2,1} = 0$, $\lambda^f_{1,2} = \lambda^g_{1,2} = \frac{1-\theta}{2}$, $a_\star = (\frac{1}{2}, \frac{1}{2})$, $b_\star = (\frac{1+\theta}{2}, \frac{1-\theta}{2})$, and $R = \bigl(\begin{smallmatrix} \frac{1}{2} & -\frac{1}{4}+\frac{1}{4}\theta+\frac{1}{2}\theta^2 \\ -\frac{1}{4}+\frac{1}{4}\theta+\frac{1}{2}\theta^2 & \frac{1}{2}-\theta \end{smallmatrix}\bigr)$ yields a purely quadratic descent matrix whose scaled determinant vanishes identically along the same curve $\beta = \beta_{\mathrm{U26}}(\theta)$ (verified in `verify.py`). Adding $\lambda^f_{2,1} = \frac{7}{6}\theta - \frac{1}{3} > 0$ in Theorem 1 reaches the exact sharp boundary $\beta < \frac{4}{1+2\theta}$: its final leading minor on the period-2 complement is $\det M_3(\theta) = (27 - 184\theta + 240\theta^2 + 100\theta^3)/216$, which is negative at $\theta = \frac{427311}{1000000}$ and positive at $\theta = \frac{427312}{1000000}$ (crossing zero near $\theta \approx 0.42731134575 < \frac{3}{7} \approx 0.428571$, verified by exact rational sign bracket in `verify.py`), certifying the clean interval $[\frac{3}{7}, \frac{1}{2}]$.

---

## 4. Theorem 2: One-Step-Memory ($h = 1$) 3-Cycle Lyapunov Frontier on $\theta \in [\frac{1}{4}, \frac{1}{2}]$

With $h = 1$ step of memory, the state is $(x_k, y_k, \Delta x_{k+1}, \Delta y_{k+1}, \Delta x_{k+2}, \Delta y_{k+2})$ and the descent window spans $\{k+1, k+2, k+3\}$. We fix the star weights
$$
a_\star = \Bigl(\frac{1}{5}, \frac{3}{10}, \frac{1}{2}\Bigr), \qquad b_\star = \Bigl(\frac{1}{2}, \frac{3}{10}, \frac{1}{5}\Bigr),
$$
and use 8 pairwise subgradient multipliers ordered as
$$
\begin{aligned}
\mathcal{P}_f &= \bigl((1,2),\,(2,3),\,(3,1),\,(2,1),\,(3,2)\bigr), \qquad \text{(indices } 0,\dots,4\text{)}, \\
\mathcal{P}_g &= \bigl((1,2),\,(2,3),\,(3,1)\bigr), \qquad\qquad\qquad\;\;\; \text{(indices } 5,6,7\text{)},
\end{aligned}
$$
together with the 10 upper-triangular entries (indices $8,\dots,17$) of the symmetric $4 \times 4$ matrix $R$ acting on $(\Delta x_{k+1}, \Delta y_{k+1}, \Delta x_{k+2}, \Delta y_{k+2})$ in row-major upper-triangular order $(0,0), (0,1), (0,2), (0,3), (1,1), (1,2), (1,3), (2,2), (2,3), (3,3)$. Crucially, $\mathcal{P}_f$ and $\mathcal{P}_g$ both contain the **3-cycle** $(1\to 2\to 3\to 1)$.

**Theorem 2.** *Let $\tau, \sigma > 0$, let $f : \mathcal{H} \to (-\infty, +\infty]$ and $g : \mathcal{G} \to (-\infty, +\infty]$ be proper, closed, convex functions on real Hilbert spaces $\mathcal{H}, \mathcal{G}$, let $L : \mathcal{H} \to \mathcal{G}$ be bounded linear with $\operatorname{zer}(T) \neq \emptyset$, and set $\beta := \tau\sigma\|L\|^2$.*
- **(a) Exact sharp frontier on $[\frac{8}{25}, \frac{1}{2}]$:** *For every $\theta \in [\frac{8}{25}, \frac{1}{2}]$ and every $0 \le \beta < \frac{4}{1+2\theta}$, (CP) converges weakly to a KKT point $(x^\star, y^\star) \in \operatorname{zer}(T)$ from every $(x_0, y_0) \in \mathcal{H}\times\mathcal{G}$, and for every $0 \le \beta \le \frac{4}{1+2\theta}$ the $c$-weighted ergodic average satisfies $\mathcal{L}(\bar{x}_K, y^\star) - \mathcal{L}(x^\star, \bar{y}_K) \le \frac{V_1(0)}{2K}$.*
- **(b) Strictly improved frontier on $[\frac{1}{4}, \frac{8}{25}]$:** *For every $\theta \in [\frac{1}{4}, \frac{8}{25}]$ and every $0 \le \beta \le \frac{20}{7 + 4\theta}$, (CP) converges weakly to a KKT point $(x^\star, y^\star) \in \operatorname{zer}(T)$ from every $(x_0, y_0) \in \mathcal{H}\times\mathcal{G}$ and satisfies the same $O(1/K)$ ergodic gap bound. In particular, at $\theta = \frac{1}{4}$ this certifies $\beta \le \frac{5}{2} = 2.50$ ($+42.9\%$ over $\beta_{\mathrm{U26}}(\frac{1}{4}) = \frac{7}{4}$), and $\frac{20}{7+4\theta} > \beta_{\mathrm{U26}}(\theta)$ strictly across $[\frac{1}{4}, \frac{8}{25}]$.*

*Proof of Part (a).* At $\beta_{\max}(\theta) = \frac{4}{1+2\theta}$, the scaled $6 \times 6$ descent matrix $W_s^{(1)}(\theta)$ on $(\Delta x_1, \Delta x_2, \Delta x_3, \Delta y_1, \Delta y_2, \Delta y_3)$ is required to satisfy the conservation law (2.3) and the exact period-2 nullspace condition $W_s^{(1)}(\theta) v_s = 0$ for $v_s := (1, -1, 1, 2, -2, 2)^\top$. Partition the 18 variables into 6 pivots $P = (1, 6, 8, 12, 15, 17)$ (i.e., $\lambda^f_{2,3}, \lambda^g_{2,3}, R_{00}, R_{11}, R_{22}, R_{33}$) and 12 free variables $F = (0, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14, 16)$. Letting $r_0, \dots, r_6$ denote the residual polynomials of the conservation law and rows $0,\dots,5$ of $W_s^{(1)} v_s = 0$ after moving the star terms and 12 free variables to the right-hand side, the 6 pivots admit the exact triangular closed-form solution:
$$
\begin{aligned}
R_{00} &= r_1 - r_0, &
\lambda^g_{2,3} &= \frac{r_2 - r_3 - R_{00}}{2(1+\theta)}, &
\lambda^f_{2,3} &= r_0 - \lambda^g_{2,3}, \\
R_{22} &= \lambda^f_{2,3} - r_3, &
R_{11} &= \frac{2r_4 + r_0}{1 + 2\theta}, &
R_{33} &= \frac{-\lambda^g_{2,3} - 2r_6}{1 + 2\theta},
\end{aligned}
\tag{4.1}
$$
with the redundant row-4 equation ($r_5$) vanishing identically in $\mathbb{Q}(\theta)$. We define the 12 free variables on $[\frac{8}{25}, \frac{1}{2}]$ by exact linear interpolation between the denominator-200 endpoint vectors
$$
\begin{aligned}
z_a &= \tfrac{1}{200}(43,\, 38,\, 17,\, 49,\, 60,\, 43,\, -20,\, 35,\, 2,\, 6,\, 45,\, -81) \quad (\theta = \tfrac{8}{25}), \\
z_b &= \tfrac{1}{200}(33,\, 12,\, 50,\, 54,\, 36,\, 17,\, -2,\, 28,\, 5,\, 17,\, 34,\, -47) \quad (\theta = \tfrac{1}{2}).
\end{aligned}
$$
Clearing the common positive denominator $D(\theta) := (1+\theta)(1+2\theta)$, every entry of $D(\theta) W_s^{(1)}(\theta)$ is divisible by $(1+2\theta)$, yielding a pure polynomial matrix $(1+\theta) W_s^{(1)}(\theta)$ with exact null vector $v_s$. Projecting onto the 5D integer complement spanned by the columns of
$$
Q_5 := \begin{pmatrix}
1 & 0 & 0 & 0 & -2 \\
1 & 1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 \\
0 & 0 & 1 & 0 & 1 \\
0 & 0 & 1 & 1 & 0 \\
0 & 0 & 0 & 1 & 0
\end{pmatrix}
$$
yields $M_5(\theta) := Q_5^\top (1+\theta) W_s^{(1)}(\theta) Q_5 \in \mathbb{S}^5[\theta]$. For coercivity of $V_1(k)$, subtract the constant nonnegative quadratic inner-product combination (matching `verify.py` verbatim)
$$
\begin{aligned}
S_{\mathrm{pos}}(k) := &\;\tfrac{2}{10}\cdot 2\langle u_{k+1}, x_{k+1}\rangle + \tfrac{4}{10}\cdot 2\langle u_{k+2}, x_{k+2}\rangle + \tfrac{1}{10}\cdot 2\langle u_{k+1}, x_{k+1}-x_{k+2}\rangle + \tfrac{2}{10}\cdot 2\langle u_{k+2}, x_{k+2}-x_{k+1}\rangle \\
&+ \tfrac{4}{10}\cdot 2\langle v_{k+1}, y_{k+1}\rangle + 0\cdot 2\langle v_{k+2}, y_{k+2}\rangle + \tfrac{2}{10}\cdot 2\langle v_{k+1}, y_{k+1}-y_{k+2}\rangle + \tfrac{3}{10}\cdot 2\langle v_{k+2}, y_{k+2}-y_{k+1}\rangle.
\end{aligned}
$$
By the subgradient inequalities (1.2), $S_{\mathrm{pos}}(k)$ equals the corresponding nonnegative combination of $S^f_{k+1,\star}, S^f_{k+2,\star}, S^f_{k+1,k+2}, S^f_{k+2,k+1}, S^g_{k+1,\star}, S^g_{k+1,k+2}, S^g_{k+2,k+1}$ plus $2(\frac{1}{10}F_{k+1} + \frac{1}{2}F_{k+2} + \frac{3}{10}G_{k+1} + \frac{1}{10}G_{k+2}) \ge 0$, so $S_{\mathrm{pos}}(k) \ge 0$ identically while leaving $V_1(k) - S_{\mathrm{pos}}(k)$ purely quadratic. Exact rational Bernstein verification in `verify.py` certifies in **1 single unsplit subinterval each** on $[\frac{8}{25}, \frac{1}{2}]$ that:
- all 8 pairwise multipliers $D(\theta) w_k(\theta) > 0$ (degree 3);
- all 6 function-value coefficients $D(\theta) c^f_i(\theta), D(\theta) c^g_i(\theta) > 0$ (degree 3);
- all 5 leading principal minors of $M_5(\theta)$ (degrees $2, 6, 9, 12, 15$) and all 3 leading principal minors of $D(\theta) B_y(\theta)$ (degrees $3, 6, 9$) are strictly positive;
- $\det\bigl(D(\theta) M_s(\beta_{\max})\bigr) > 0$ (degree 6);
- all 6 leading principal minors of $D(\theta) V_{p,s}^{(1)}(\beta_{\max})$ (degrees $2, 6, 9, 13, 17, 21$) and all 3 leading principal minors of $D(\theta) V_y^{(1)}$ (degrees $2, 5, 8$) are strictly positive.

Applying Lemma 1.1(1)–(3) and repeating Steps 5–6 of the proof of Theorem 1 yields weak convergence for every $0 \le \beta < \frac{4}{1+2\theta}$ and the $O(1/K)$ ergodic Lagrangian gap rate for every $0 \le \beta \le \frac{4}{1+2\theta}$. $\square$

*Proof of Part (b).* On $[\frac{1}{4}, \frac{8}{25}]$, set $\beta_{\mathrm{2b}}(\theta) := \frac{20}{7 + 4\theta}$ (so $\beta_{\mathrm{2b}}(\theta)^{-1} = \frac{7+4\theta}{20}$ is linear in $\theta$, giving pure polynomials with zero denominators). Define all 18 descent variables $w(\theta)$ and all 8 coercivity multipliers $v_r(\theta)$ (weighting the same 8 quadratic inner-product forms as in Part (a), which is nonnegative by (1.2) because its 4 function-value coefficients are strictly positive) by exact linear interpolation between $\theta_a = \frac{1}{4}$ and $\theta_b = \frac{8}{25}$ using the denominator-200 and denominator-20 endpoint integer vectors:
$$
\begin{aligned}
200\,w_a &= (323, 321, 283, 2, 2, 318, 286, 264, 279, -75, 197, -2, 304, -112, 143, 576, -298, 517), \\
200\,w_b &= (616, 537, 389, 188, 110, 511, 488, 470, 561, -256, 178, 39, 528, -230, 179, 910, -554, 896), \\
20\,v_{r,a} &= (5, 31, 35, 27, 11, 30, 29, 21), \qquad 20\,v_{r,b} = (7, 39, 55, 44, 12, 37, 43, 33).
\end{aligned}
$$
Both endpoints satisfy (2.3) identically ($w_a[0]+w_a[1]-2w_a[2]-w_a[3]-w_a[4]+w_a[5]+w_a[6]-2w_a[7] = \frac{3}{4} = 1 - \frac{1}{4}$ and similarly $\frac{17}{25} = 1 - \frac{8}{25}$), so $M_{12}(\theta) = M_{21}(\theta)^*$ holds identically on $[\frac{1}{4}, \frac{8}{25}]$. Exact rational Bernstein verification in `verify.py` certifies in at most 2 subintervals that all 8 descent multipliers, all 6 descent function-value coefficients, all 8 coercivity multipliers, all 4 coercivity function-value coefficients, all 6 leading principal minors of $W_s^{(1)}(\beta_{\mathrm{2b}})$ (up to degree 11), all 3 leading principal minors of $B_y$, $\det M_s(\beta_{\mathrm{2b}})$, all 6 leading principal minors of $V_{p,s}^{(1)}(\beta_{\mathrm{2b}})$, and all 3 leading principal minors of $V_y^{(1)}$ are strictly positive on $[\frac{1}{4}, \frac{8}{25}]$. Since $W_s^{(1)}(\beta_{\mathrm{2b}}) \succ 0$ strictly (no boundary nullspace), Lemma 1.1(2) certifies strict descent and coercivity on the closed range $0 \le \beta \le \frac{20}{7+4\theta}$, giving both weak convergence and the $O(1/K)$ ergodic gap rate. Finally, $\frac{20}{7+4\theta} - \beta_{\mathrm{U26}}(\theta) > 0$ holds strictly on $[\frac{1}{4}, \frac{8}{25}]$ because its numerator $20(1 - 2\theta + 9\theta^2 - 4\theta^3) - 4\theta(2-\theta)(7+4\theta) = 20 - 96\theta + 176\theta^2 - 64\theta^3$ is Bernstein-certified strictly positive on $[\frac{1}{4}, \frac{8}{25}]$ (1 subinterval). $\square$

---

## 5. Theorem 3: 2D Period-3 Convex Obstruction, Exponential Divergence, and Linear-Quadratic Spectral Localization

For $\theta > 0$, define $R(\theta) := \sqrt{1 + 3\theta + 3\theta^2} > 1$ and
$$
\beta_{T3}(\theta) := \frac{3}{2R(\theta) - (1 + 3\theta)} = \frac{2R(\theta) + 1 + 3\theta}{(1 + \theta)^2}.
\tag{5.1}
$$
The two forms are algebraically identical because $(2R(\theta) - (1+3\theta))(2R(\theta) + (1+3\theta)) = 4(1+3\theta+3\theta^2) - (1+6\theta+9\theta^2) = 3(1+\theta)^2 > 0$. Moreover, $2R(\theta) - (1+3\theta) > 0$ since $4(1+3\theta+3\theta^2) - (1+3\theta)^2 = 3(1+\theta)^2 > 0$, and $\beta_{T3}(\theta) < 3$ for all $\theta > 0$ because $2R(\theta) + 1 + 3\theta < 3(1+\theta)^2 \iff 2R(\theta) < 2 + 3\theta + 3\theta^2 \iff 4(1+3\theta+3\theta^2) < 4 + 12\theta + 21\theta^2 + 18\theta^3 + 9\theta^4$. Comparing $\beta_{T3}(\theta)$ with $\frac{4}{1+2\theta}$:
$$
\begin{aligned}
\beta_{T3}(\theta) < \frac{4}{1+2\theta}
&\iff 2(1+2\theta)R(\theta) < 4(1+\theta)^2 - (1+2\theta)(1+3\theta) = 3 + 3\theta - 2\theta^2 \\
&\iff 4(1+2\theta)^2(1+3\theta+3\theta^2) < (3+3\theta-2\theta^2)^2 \quad (\text{and } 3+3\theta-2\theta^2 > 0) \\
&\iff 44\theta^4 + 108\theta^3 + 79\theta^2 + 10\theta - 5 = (\theta + 1)^2(44\theta^2 + 20\theta - 5) < 0 \\
&\iff 0 < \theta < \theta_{2,3} := \frac{4\sqrt{5} - 5}{22} \approx 0.1792850868,
\end{aligned}
\tag{5.2}
$$
with exact crossing value $\beta_{T3}(\theta_{2,3}) = \frac{4}{1+2\theta_{2,3}} = 4\sqrt{5} - 6 \approx 2.94427191$.

**Theorem 3.** *Let $\theta > 0$ and identify $\mathbb{R}^2 \cong \mathbb{C}$ with inner product $\langle a, b \rangle = \operatorname{Re}(\bar{a}b)$ and $\omega := e^{2\pi i/3} = -\frac{1}{2} + i\frac{\sqrt{3}}{2}$.*
- **(a) Exact 2D period-3 polyhedral convex cycle at $\beta = \beta_{T3}(\theta)$:** *For every $\theta > 0$, at $\beta = \beta_{T3}(\theta)$ with $L = s I_2$ ($s := \sqrt{\beta}$), there exist 4-piece polyhedral proper closed convex functions $f, g^* : \mathbb{R}^2 \to [0, \infty)$ with unique KKT point $(0, 0)$ such that (CP) initialized at $(x_0, y_0) = (1, c)$ executes the exact non-converging period-3 cycle $x_k = \omega^k$, $y_k = c\omega^k$ ($\|x_k\| = 1$, $\|x_{k+1} - x_k\| = \sqrt{3}$ for all $k \ge 0$). In particular, for every $\theta \in (0, \theta_{2,3})$, (CP) fails to converge at $\beta = \beta_{T3}(\theta) < \frac{4}{1+2\theta}$.*
- **(b) Exact 2D exponential divergence for all $\beta > \beta_{T3}(\theta)$:** *For every $\theta > 0$ and every $\beta > \beta_{T3}(\theta)$, there exist $\rho > 1$ and finite-valued 2-homogeneous proper closed convex functions $f, g^* : \mathbb{R}^2 \to [0, \infty)$ with unique KKT point $(0, 0)$ such that (CP) with $L = \sqrt{\beta}I_2$ initialized at $(x_0, y_0) = (1, c)$ diverges exponentially along the spiral $x_k = \rho^k \omega^k$, $y_k = c\rho^k \omega^k$ ($\|x_k\| = \rho^k \to +\infty$).*
- **(c) Linear-quadratic spectral localization and finite-dimensional geometric convergence below $\frac{4}{1+2\theta}$:** *Let $\mathcal{H}, \mathcal{G}$ be arbitrary real Hilbert spaces, $A \in \mathcal{L}(\mathcal{H})$ and $B \in \mathcal{L}(\mathcal{G})$ be bounded self-adjoint positive semidefinite operators, $f(x) = \frac{1}{2}\langle x, Ax\rangle$, $g^*(y) = \frac{1}{2}\langle y, By\rangle$, and $L \in \mathcal{L}(\mathcal{H}, \mathcal{G})$ satisfy $\|L\|^2 = \beta < \frac{4}{1+2\theta}$. Then the normalized linear (CP) operator $T_{\mathrm{LQ}} : \mathcal{H}\times\mathcal{G} \to \mathcal{H}\times\mathcal{G}$ satisfies*
  $$
  \sigma(T_{\mathrm{LQ}}) \subseteq \{\lambda \in \mathbb{C} : |\lambda| < 1\} \cup \{1\} \qquad \text{and} \qquad \ker\bigl((T_{\mathrm{LQ}} - I)^2\bigr) = \ker(T_{\mathrm{LQ}} - I).
  $$
  *Consequently, whenever $\dim \mathcal{H}, \dim \mathcal{G} < \infty$, $T_{\mathrm{LQ}}^k(x_0, y_0)$ converges geometrically to a KKT point for every $(x_0, y_0) \in \mathcal{H}\times\mathcal{G}$, every $\theta > 0$, and every $\beta < \frac{4}{1+2\theta}$. (No infinite-dimensional iterate convergence result and no minimum dimension for general non-quadratic obstructions are claimed here.)*

*Proof of Parts (a) and (b).* For any $\rho \ge 1$, set $w := \rho\omega$, $p := w^{-1} - 1$, $q := -w^{-1}$, and $r := 1 + \theta - \theta w^{-1}$. Along the spiral $x_k = w^k$, $y_k = c w^k$ ($k \in \mathbb{Z}$) with $L = s I_2$ ($s = \sqrt{\beta} > 0$), the subgradient equations (1.1) become
$$
u_k = w^k(p + s c q) =: w^k u_0, \qquad v_k = w^k(c p + s r) =: w^k v_0.
$$
At $\rho = 1$, direct expansion gives
$$
q(1) r(1) = \Bigl(\frac{1}{2} + i\frac{\sqrt{3}}{2}\Bigr)\Bigl(1 + \frac{3}{2}\theta + i\frac{\sqrt{3}}{2}\theta\Bigr) = \frac{1}{2} + i\frac{\sqrt{3}}{2}(1 + 2\theta),
\tag{5.3}
$$
so $|q(1)r(1)| = \sqrt{\frac{1}{4} + \frac{3}{4}(1+2\theta)^2} = R(\theta)$ and $\operatorname{Re}(q(1)r(1)) = \frac{1}{2} > 0$. By continuity, there exists $\rho_{\max} > 1$ such that $\operatorname{Re}(q(\rho)r(\rho)) > 0$ on $[1, \rho_{\max}]$, so the principal square root $z(\rho) := \sqrt{\beta\, q(\rho) r(\rho)}$ with $\operatorname{Re}(z(\rho)) > 0$ is well-defined and continuous on $[1, \rho_{\max}]$. Choosing $c := \frac{z(\rho)}{s q(\rho)} \neq 0$ makes $u_0(\rho) = p(\rho) + z(\rho)$ and $v_0(\rho) = c\bigl(p(\rho) + \frac{\beta q(\rho) r(\rho)}{z(\rho)}\bigr) = c u_0(\rho)$.

Write $z_1 := \sqrt{q(1)r(1)} = a + i b$ with $a, b > 0$. Then $a^2 = \frac{R(\theta) + 1/2}{2}$, $b^2 = \frac{R(\theta) - 1/2}{2}$, and $2ab = \frac{\sqrt{3}}{2}(1+2\theta)$. Notice $3a^2 - b^2 = R(\theta) + 1 > 0$, so $\sqrt{3}\,a - b > 0$, and
$$
(\sqrt{3}\,a - b)^2 = 3a^2 + b^2 - 2\sqrt{3}\,ab = \Bigl(2R(\theta) + \frac{1}{2}\Bigr) - \Bigl(\frac{3}{2} + 3\theta\Bigr) = 2R(\theta) - 1 - 3\theta = \frac{3}{\beta_{T3}(\theta)}.
$$
Since $p(1) = -\frac{3}{2} - i\frac{\sqrt{3}}{2}$, at $\rho = 1$ we have $u_0(1) = (\sqrt{\beta}\,a - \frac{3}{2}) + i(\sqrt{\beta}\,b - \frac{\sqrt{3}}{2})$, hence:
- $\sqrt{3}\operatorname{Re}(u_0(1)) - \operatorname{Im}(u_0(1)) = \sqrt{\beta}(\sqrt{3}\,a - b) - \sqrt{3} = \sqrt{3}\bigl(\sqrt{\beta / \beta_{T3}(\theta)} - 1\bigr)$, which is $= 0$ at $\beta = \beta_{T3}(\theta)$ and strictly $> 0$ for all $\beta > \beta_{T3}(\theta)$.
- $\sqrt{3}\operatorname{Re}(u_0(1)) + \operatorname{Im}(u_0(1)) = \sqrt{\beta}(\sqrt{3}\,a + b) - 2\sqrt{3} > 0$ for all $\beta \ge \beta_{T3}(\theta)$ because $(\sqrt{3}\,a+b)^2 = 2R(\theta)+2+3\theta > 4(2R(\theta)-1-3\theta) \iff 1 + \frac{5}{2}\theta > R(\theta) \iff 2\theta + \frac{13}{4}\theta^2 > 0$.
- Summing these two inequalities yields $2\sqrt{3}\operatorname{Re}(u_0(1)) > 0$, so $\operatorname{Re}(u_0(1)) > 0$ for all $\beta \ge \beta_{T3}(\theta)$.

**Case (a) ($\rho = 1$, $\beta = \beta_{T3}(\theta)$):** We have $\operatorname{Re}(u_0) > 0$ and $|\operatorname{Im}(u_0)| \le \sqrt{3}\operatorname{Re}(u_0)$. Thus for all $j, k \in \{0, 1, 2\}$,
$$
\langle u_k, x_j - x_k \rangle = \operatorname{Re}\bigl(\bar{u}_0(\omega^{j-k} - 1)\bigr) \in \Bigl\{0,\; -\frac{3}{2}\operatorname{Re}(u_0) \pm \frac{\sqrt{3}}{2}\operatorname{Im}(u_0)\Bigr\} \subseteq (-\infty, 0].
$$
Set $F := \frac{1}{2}\operatorname{Re}(u_0) > 0$ and define the 4-piece polyhedral proper closed convex functions
$$
f(x) := \max\Bigl(0,\; \max_{k \in \{0, 1, 2\}} \bigl\{F + \langle u_k, x - x_k \rangle\bigr\}\Bigr), \qquad g^*(y) := |c|^2 f(y / c).
$$
Since $F + \langle u_k, x_j - x_k \rangle \le F$ with equality at $j = k$ and $F > 0$, we have $f(x_k) = F$ and $u_k \in \partial f(x_k)$, and by scaling $v_k = c u_k \in \partial g^*(c x_k) = \partial g^*(y_k)$, so $(x_k, y_k) = (\omega^k, c\omega^k)$ is an exact (CP) trajectory. At $x = 0$, $F + \langle u_k, -x_k \rangle = F - \operatorname{Re}(u_0) = -\frac{1}{2}\operatorname{Re}(u_0) < 0$, so $f(0) = 0$ and $0 \in \partial f(0)$ (and similarly $g^*(0) = 0, 0 \in \partial g^*(0)$), making $(0, 0)$ a KKT point. To prove **uniqueness of $(0, 0)$**, let $(x^\star, y^\star)$ be any KKT point: $u^\star := -s y^\star \in \partial f(x^\star)$ and $v^\star := s x^\star \in \partial g^*(y^\star)$. Because $f, g^* \ge 0$ with $f(0) = g^*(0) = 0$,
$$
0 = \langle -s y^\star, x^\star \rangle + \langle s x^\star, y^\star \rangle = \langle u^\star, x^\star \rangle + \langle v^\star, y^\star \rangle \ge f(x^\star) + g^*(y^\star) \ge 0,
$$
forcing $f(x^\star) = g^*(y^\star) = 0$ and $\langle u^\star, x^\star \rangle = \langle v^\star, y^\star \rangle = 0$. Every $u^\star \in \partial f(x^\star)$ is a convex combination $u^\star = \sum_{k \in I(x^\star)} \alpha_k u_k$ ($\alpha_k \ge 0, \sum \alpha_k \le 1$) over active facets $k \in I(x^\star)$ satisfying $0 = f(x^\star) = \langle u_k, x^\star \rangle - (\operatorname{Re}(u_0) - F) = \langle u_k, x^\star \rangle - \frac{1}{2}\operatorname{Re}(u_0)$. Hence $0 = \langle u^\star, x^\star \rangle = \frac{1}{2}\operatorname{Re}(u_0)\sum_{k \in I(x^\star)} \alpha_k$, forcing every $\alpha_k = 0$, so $u^\star = 0 \implies y^\star = 0$, and identically $v^\star = 0 \implies x^\star = 0$.

*(Exact $\mathbb{Q}(\sqrt{3})$ witness: at $\theta = \frac{11}{74} < \theta_{2,3}$, $R(\frac{11}{74}) = \frac{91}{74}$, $\beta_{T3}(\frac{11}{74}) = \frac{74}{25} = 2.96 < \frac{37}{12} = \frac{4}{1+2\theta}$, and $u_0 = \frac{1}{10}(1 + i\sqrt{3})$ — verified exactly in `verify.py` using the rescaled dual coordinates $(s y_k, s v_k)$, which avoid adjoining $\sqrt{\beta}$ while preserving all inner-product signs and update equations.)*

**Case (b) ($\rho > 1$, $\beta > \beta_{T3}(\theta)$):** Since $\operatorname{Re}(u_0(1)) > 0$ and $|\operatorname{Im}(u_0(1))| < \sqrt{3}\operatorname{Re}(u_0(1))$ strictly at $\rho = 1$, by continuity there exists $\rho \in (1, \rho_{\max}]$ such that the strict open-cone condition persists:
$$
A := \operatorname{Re}\bigl(u_0(\rho)\bigr) > 0 \qquad \text{and} \qquad \bigl|\operatorname{Im}\bigl(u_0(\rho)\bigr)\bigr| < \sqrt{3}\,A.
\tag{5.4}
$$
Writing $t_+ := \max(t, 0)$, define the gauge-squared functions on $\mathbb{R}^2 \cong \mathbb{C}$ by
$$
f(x) := \frac{\bigl(\max_{j \in \{0, 1, 2\}} \langle \omega^j u_0, x \rangle_+\bigr)^2}{2 A}, \qquad g^*(y) := |c|^2 f(y/c) = \frac{\bigl(\max_{j \in \{0, 1, 2\}} \langle \omega^j v_0, y \rangle_+\bigr)^2}{2 A |c|^2}.
\tag{5.5}
$$
We verify every required property:
1. *Proper, closed, convex, strictly 2-homogeneous, and vanishing only at $0$:* Because $\omega^0 + \omega^1 + \omega^2 = 0$, the three linear functionals $\langle \omega^j u_0, x \rangle$ ($j \in \{0, 1, 2\}$) sum to $0$ for every $x \in \mathbb{R}^2$. Hence $\phi(x) := \max_{j \in \{0, 1, 2\}} \langle \omega^j u_0, x \rangle_+ = \max_{j \in \{0, 1, 2\}} \langle \omega^j u_0, x \rangle \ge 0$ everywhere, and $\phi(x) = 0$ implies $\langle \omega^j u_0, x \rangle = 0$ for all $j \in \{0, 1, 2\}$, forcing $x = 0$ because $\{\omega^0 u_0, \omega^1 u_0\}$ spans $\mathbb{R}^2$ (as $u_0 \neq 0$). Thus $\phi : \mathbb{R}^2 \to [0, \infty)$ is finite-valued, continuous, convex, and positively $1$-homogeneous ($\phi(t x) = t \phi(x)$ for all $t \ge 0$). Since $t \mapsto \frac{t^2}{2A}$ is convex and nondecreasing on $[0, \infty)$ (as $A > 0$), $f(x) = \frac{\phi(x)^2}{2A}$ is finite-valued, continuous (hence proper and closed), convex, strictly positive on $\mathbb{R}^2 \setminus \{0\}$ with $f(0) = 0$, and **strictly 2-homogeneous**: $f(t x) = t^2 f(x)$ for all $x \in \mathbb{R}^2$ and all $t \ge 0$. The same holds for $g^*(y) = |c|^2 f(y/c)$.
2. *Unique KKT point $(0, 0)$:* Since $f, g^* \ge 0$ with $f(0) = g^*(0) = 0$, we have $0 \in \partial f(0)$ and $0 \in \partial g^*(0)$, so $(0, 0)$ is a KKT point. Conversely, any KKT point $(x^\star, y^\star)$ with $u^\star = -s y^\star \in \partial f(x^\star)$ and $v^\star = s x^\star \in \partial g^*(y^\star)$ satisfies
   $$
   0 = \langle u^\star, x^\star \rangle + \langle v^\star, y^\star \rangle \ge \bigl(f(x^\star) - f(0)\bigr) + \bigl(g^*(y^\star) - g^*(0)\bigr) = f(x^\star) + g^*(y^\star) \ge 0,
   $$
   forcing $f(x^\star) = g^*(y^\star) = 0$ and hence $(x^\star, y^\star) = (0, 0)$.
3. *Strict branch dominance and exact gradients along the spiral:* At $x_k = \rho^k \omega^k$ ($k \in \mathbb{Z}$), let $r := k \bmod 3 \in \{0, 1, 2\}$. For each $j \in \{0, 1, 2\}$,
   $$
   \langle \omega^j u_0, x_k \rangle = \rho^k \operatorname{Re}\bigl(\overline{\omega^j u_0}\,\omega^k\bigr) = \rho^k \operatorname{Re}\bigl(\omega^{j-k} u_0\bigr).
   $$
   For $j = r$, $\operatorname{Re}(\omega^{j-k} u_0) = \operatorname{Re}(u_0) = A > 0$; for $j \neq r$, $\omega^{j-k} = -\frac{1}{2} \pm i\frac{\sqrt{3}}{2}$, so
   $$
   \operatorname{Re}\bigl(\omega^{j-k} u_0\bigr) = -\frac{1}{2}A \mp \frac{\sqrt{3}}{2}\operatorname{Im}(u_0) < A
   $$
   strictly by (5.4) (since $-\frac{1}{2}A \mp \frac{\sqrt{3}}{2}\operatorname{Im}(u_0) < A \iff \mp\frac{\sqrt{3}}{2}\operatorname{Im}(u_0) < \frac{3}{2}A \iff |\operatorname{Im}(u_0)| < \sqrt{3}A$). Thus the $j = r$ branch is strictly uniquely active on an open neighborhood of $x_k$, where $f(x) = \frac{1}{2A}\langle \omega^r u_0, x \rangle^2$ is smooth with exact gradient
   $$
   \nabla f(x_k) = \frac{\langle \omega^k u_0, \rho^k \omega^k \rangle}{A}\,\omega^k u_0 = \frac{\rho^k A}{A}\,\omega^k u_0 = \rho^k \omega^k u_0 = w^k u_0 = u_k.
   $$
   In $\mathbb{R}^2 \cong \mathbb{C}$, the adjoint of complex multiplication $y \mapsto c^{-1} y$ with respect to $\langle a, b \rangle = \operatorname{Re}(\bar{a}b)$ is multiplication by $\overline{c^{-1}} = c/|c|^2$, so the chain rule on $g^*(y) = |c|^2 f(c^{-1} y)$ gives differentiability at $y_k = c x_k$ with
   $$
   \nabla g^*(y_k) = |c|^2 \overline{c^{-1}} \nabla f(c^{-1} y_k) = c\,\nabla f(x_k) = c u_k = v_k.
   $$
   Therefore $(x_k, y_k) = (\rho^k \omega^k, c\rho^k \omega^k)$ is an exact exponentially diverging (CP) trajectory ($\|x_k\| = \rho^k \to +\infty$). *(Exact $\mathbb{Q}(\sqrt{3})$ witness at $\rho = \frac{101}{100}$ verifying the strict cone (5.4), exact 2-homogeneity on rational rays, strict branch dominance, and $\nabla f(x_k) = u_k$, $\nabla g^*(y_k) = v_k$ in rescaled dual coordinates $(s y_k, s v_k)$ is checked in `verify.py`.)*

*Proof of Part (c).* Complexify $\mathcal{H}, \mathcal{G}$ (preserving operator norms of bounded real linear operators) and let $\lambda \in \partial\sigma(T_{\mathrm{LQ}}) \subseteq \sigma_{\mathrm{ap}}(T_{\mathrm{LQ}})$ be any boundary spectral value, so there exists a sequence $(x_n, y_n)$ with $\|x_n\|^2 + \|y_n\|^2 = 1$ and $\|(T_{\mathrm{LQ}} - \lambda I)(x_n, y_n)\| \to 0$. Since $I + A$ and $I + B$ are boundedly invertible,
$$
\lambda(I + A)x_n - x_n + L^* y_n \to 0, \qquad \lambda(I + B)y_n - y_n - \bigl((1+\theta)\lambda - \theta\bigr) L x_n \to 0.
\tag{5.6}
$$
Passing to a subsequence along which $\|x_n\| \to \alpha$, $\|y_n\| \to \delta$ ($\alpha^2 + \delta^2 = 1$), $\langle Ax_n, x_n \rangle$, $\langle By_n, y_n \rangle$, and $|\langle L x_n, y_n \rangle|^2$ converge:
- If $\alpha = 0$ (so $\delta = 1$), taking the inner product of the second relation in (5.6) with $y_n$ gives $\lambda(1 + b) = 1$ for $b := \lim \langle By_n, y_n \rangle \ge 0$, so $\lambda = \frac{1}{1+b} \in (0, 1]$. Symmetrically, $\delta = 0$ implies $\lambda \in (0, 1]$.
- If $\alpha > 0$ and $\delta > 0$, define $a := \lim \langle Ax_n, x_n \rangle / \|x_n\|^2 \ge 0$, $b := \lim \langle By_n, y_n \rangle / \|y_n\|^2 \ge 0$, and $\gamma := \lim |\langle L x_n, y_n \rangle|^2 / (\|x_n\|^2 \|y_n\|^2) \in [0, \beta]$. Taking inner products in (5.6) with $x_n$ and $y_n$ respectively yields
  $$
  \langle L^* y_n, x_n \rangle = \bigl(1 - \lambda(1+a_n)\bigr)\|x_n\|^2 + o(1), \qquad \bigl((1+\theta)\lambda - \theta\bigr)\langle L x_n, y_n \rangle = \bigl(\lambda(1+b_n) - 1\bigr)\|y_n\|^2 + o(1).
  $$
  Multiplying these two equations and using $\langle L^* y_n, x_n \rangle \langle L x_n, y_n \rangle = |\langle L x_n, y_n \rangle|^2$ gives, in the limit, the real quadratic $P(\lambda) := c_2 \lambda^2 + c_1 \lambda + c_0 = 0$ with $c_2 = (1+a)(1+b) \ge 1$, $c_1 = -\bigl((1+a)+(1+b)-(1+\theta)\gamma\bigr)$, $c_0 = 1 - \theta\gamma$. Its Jury invariants are
  $$
  \begin{aligned}
  P(1) &= ab + \gamma \ge 0, \\
  P(-1) &= (2+a)(2+b) - (1+2\theta)\gamma \ge 4 - (1+2\theta)\beta > 0, \\
  c_2 - c_0 &= a + b + ab + \theta\gamma \ge 0.
  \end{aligned}
  $$
  If $P(1) > 0$, then $c_2 - c_0 > 0$ as well (since $\theta > 0$ and $(a, b, \gamma) \neq (0, 0, 0)$), so both roots satisfy $|\lambda| < 1$. If $P(1) = 0$, then $\gamma = ab = 0$ and the roots are $1$ and $\frac{1}{(1+a)(1+b)} \in (0, 1]$.

Hence $\partial\sigma(T_{\mathrm{LQ}}) \subseteq \mathbb{D} \cup \{1\}$. Since $\sigma(T_{\mathrm{LQ}})$ is compact, its maximum-modulus point lies in $\partial\sigma(T_{\mathrm{LQ}})$, forcing $\sigma(T_{\mathrm{LQ}}) \subseteq \overline{\mathbb{D}}$ and therefore $\sigma(T_{\mathrm{LQ}}) \cap \partial\mathbb{D} \subseteq \partial\sigma(T_{\mathrm{LQ}}) \cap \partial\mathbb{D} \subseteq \{1\}$, i.e., $\sigma(T_{\mathrm{LQ}}) \subseteq \mathbb{D} \cup \{1\}$.

Finally, to prove $\ker((T_{\mathrm{LQ}} - I)^2) = \ker(T_{\mathrm{LQ}} - I)$, suppose $(T_{\mathrm{LQ}} - I)(x, y) = (x_0, y_0) \in \ker(T_{\mathrm{LQ}} - I)$. Then $Ax_0 + L^* y_0 = 0$ and $By_0 - L x_0 = 0$, so $\langle Ax_0, x_0\rangle + \langle By_0, y_0\rangle = 0$; since $A, B \succeq 0$ are self-adjoint, $Ax_0 = 0$, $By_0 = 0$, hence $L^* y_0 = 0$ and $Lx_0 = 0$. Substituting $T_{\mathrm{LQ}}(x, y) = (x + x_0, y + y_0)$ into the (CP) relations and using $Ax_0 = By_0 = Lx_0 = 0$ gives $x_0 + Ax + L^* y = 0$ and $y_0 + By - Lx = 0$. Taking inner products with $x_0$ and $y_0$ yields $\|x_0\|^2 = -\langle x, Ax_0\rangle - \langle y, Lx_0\rangle = 0$ and $\|y_0\|^2 = -\langle y, By_0\rangle + \langle x, L^* y_0\rangle = 0$, so $(x_0, y_0) = (0, 0)$. In finite dimensions, $\sigma(T_{\mathrm{LQ}}) \subseteq \mathbb{D} \cup \{1\}$ with $\lambda = 1$ semisimple implies that $T_{\mathrm{LQ}}^k$ converges geometrically to the projection onto $\ker(T_{\mathrm{LQ}} - I) = \operatorname{zer}(T)$ along $\operatorname{im}(T_{\mathrm{LQ}} - I)$. $\square$

---

## 6. Theorem 4: Exact Maximally Monotone-vs-Convex Phase Transition at $\theta = 1$

Replace $(\partial f, \partial g^*)$ in (CP) by arbitrary maximally monotone operators $A : \mathcal{H} \rightrightarrows \mathcal{H}$ and $B : \mathcal{G} \rightrightarrows \mathcal{G}$, i.e., $x_{k+1} = (I + \tau A)^{-1}(x_k - \tau L^* y_k)$ and $y_{k+1} = (I + \sigma B)^{-1}(y_k + \sigma L((1+\theta)x_{k+1} - \theta x_k))$.

**Theorem 4.** *Let $\tau, \sigma > 0$, $\theta \in \mathbb{R}$, and $\beta := \tau\sigma\|L\|^2 \ge 0$.*
- **(a) Universal weak convergence on $(\mathbb{R} \times \{0\}) \cup (\{1\} \times (0, \frac{4}{3}))$:** *If either (i) $\beta = 0$ and $\theta \in \mathbb{R}$, or (ii) $\theta = 1$ and $0 < \beta < \frac{4}{3}$, then for any maximally monotone operators $A, B$ on arbitrary (including infinite-dimensional) real Hilbert spaces $\mathcal{H}, \mathcal{G}$ with $\operatorname{zer}(T) \neq \emptyset$ and any $(x_0, y_0) \in \mathcal{H}\times\mathcal{G}$, the (CP) iterates converge weakly to a zero of $T(x, y) = (Ax + L^* y) \times (By - Lx)$. (Part (a.ii) complements the prior $\beta < \frac{4}{3}$ results at $\theta = 1$ of Ma–Cai–Jiang–Han 2023 and Yan–Li 2024 with a parameter-free 1-digit rational purely monotone Lyapunov proof in arbitrary infinite-dimensional Hilbert spaces.)*
- **(b) Failure of universal convergence outside $(\mathbb{R} \times \{0\}) \cup (\{1\} \times (0, \frac{4}{3}))$:** *Below, the displayed counterexample operators use normalized step sizes $\tau = \sigma = 1$; for arbitrary $\tau, \sigma > 0$, replacing $(A, B, L)$ by $(A/\tau, B/\sigma, L/\sqrt{\tau\sigma})$ preserves maximal monotonicity, uniqueness of the zero $(0, 0)$, $\tau\sigma\|L/\sqrt{\tau\sigma}\|^2 = \beta$, and the exact normalized iteration.*
  1. *For every $\theta \in (0, \infty) \setminus \{1\}$ and every $\beta > 0$, on $\mathcal{H} = \mathcal{G} = \mathbb{R}^2$ with the maximally monotone skew-adjoint operators $A = \sqrt{\theta\beta}\,J$, $B = \sqrt{\theta\beta}\,J$ ($J = \bigl(\begin{smallmatrix} 0 & -1 \\ 1 & 0 \end{smallmatrix}\bigr)$) and $L = \sqrt{\beta}\,I_2$, the origin $(0, 0)$ is the unique zero of $T$, yet the linear iteration operator $T_{\mathrm{MM}}$ has spectral radius $r(T_{\mathrm{MM}}) > 1$, so (CP) diverges exponentially from generic initializations (and every nonzero initialization in the unstable eigenspace).*
  2. *For every $\theta \le 0$ and every $\beta > 0$, on $\mathcal{H} = \mathcal{G} = \mathbb{R}$ with $A = B = 0$ and $L = \sqrt{\beta}$, the origin $(0, 0)$ is the unique zero of $T$, yet $\det(T_{\mathrm{MM}}) = 1 - \theta\beta \ge 1$:*
     - *when $\theta < 0$, $|\det(T_{\mathrm{MM}})| = 1 - \theta\beta > 1$ forces $r(T_{\mathrm{MM}}) \ge \sqrt{1 - \theta\beta} > 1$, guaranteeing exponentially diverging orbits (generic exponential divergence; a 1D stable eigenspace can exist for large $\beta$, e.g., eigenvalues $-\frac{1}{2}$ and $-5$ at $(\theta, \beta) = (-\frac{1}{6}, 9)$);*
     - *when $\theta = 0$, $\det(T_{\mathrm{MM}}) = 1$ guarantees non-convergent orbits for every $\beta > 0$: bounded non-convergent unit-circle rotation when $0 < \beta < 4$ (e.g., eigenvalues $e^{\pm i\pi/3}$ at $(0, 1)$, not exponential divergence), a period-2 orbit and linear growth at $\beta = 4$, and one unstable real eigenvalue $|\lambda_1| > 1$ giving generic exponential divergence when $\beta > 4$ (while a 1D stable eigenspace converges to $0$, e.g., eigenvalues $-\frac{1}{2}$ and $-2$ at $(0, \frac{9}{2})$).*
  3. *For $\theta = 1$ and every $\beta \ge \frac{4}{3}$, on $\mathcal{H} = \mathcal{G} = \mathbb{R}$ with $A = B = 0$ and $L = \sqrt{\beta}$, the origin $(0, 0)$ is the unique zero of $T$, and the characteristic polynomial satisfies $p(-1) = 4 - 3\beta \le 0$, giving an exact period-2 orbit at $\beta = \frac{4}{3}$ and a real eigenvalue $\lambda_1 < -1$ (generic exponential divergence) for every $\beta > \frac{4}{3}$.*
- **(Corollary)** *The exact universal weak-convergence region of maximally monotone (CP) over $(\theta, \beta) \in \mathbb{R} \times [0, \infty)$ is*
  $$(\mathbb{R} \times \{0\}) \;\cup\; \bigl(\{1\} \times (0, \tfrac{4}{3})\bigr).$$

*Proof.*
**(a.i) ($\beta = 0, \theta \in \mathbb{R}$):** Because $\tau, \sigma > 0$, $\beta = \tau\sigma\|L\|^2 = 0$ implies $L = 0$. The iteration (CP) therefore decouples completely (independently of $\theta$) into $x_{k+1} = (I + \tau A)^{-1}(x_k)$ and $y_{k+1} = (I + \sigma B)^{-1}(y_k)$. Since $\operatorname{zer}(T) = A^{-1}(0) \times B^{-1}(0) \neq \emptyset$, each resolvent is firmly nonexpansive with nonempty fixed-point set (satisfying $\|x_k - x^\star\|^2 - \|x_{k+1} - x^\star\|^2 \ge \|\Delta x_{k+1}\|^2$ and $\|y_k - y^\star\|^2 - \|y_{k+1} - y^\star\|^2 \ge \|\Delta y_{k+1}\|^2$), so $(x_k, y_k)$ converges weakly to a point in $A^{-1}(0) \times B^{-1}(0) = \operatorname{zer}(T)$ by Opial's lemma for every $\theta \in \mathbb{R}$.

**(a.ii) ($\theta = 1, 0 \le \beta < \frac{4}{3}$):** After the normalization of Section 1.1 (valid verbatim for maximally monotone $A, B$ by shifting $(0, 0) \in T(x^\star, y^\star)$), take $h = 0$ in (2.1) with the purely monotone combination
$$
S_{\mathrm{quad}}(k) := 2\langle u_{k+2}, x_{k+2}\rangle + 2\langle v_{k+1}, y_{k+1}\rangle + \langle u_{k+1} - u_{k+2}, x_{k+1} - x_{k+2}\rangle \ge 0,
$$
which uses **only** monotonicity of $A$ and $B$ (no cyclic monotonicity or function values). Lemma 2.1 gives the Euclidean anchor metric $M = I_{\mathcal{H}\times\mathcal{G}}$ and $N_1 = \bigl(\begin{smallmatrix} I & 0 \\ L & 0 \end{smallmatrix}\bigr)$. Choosing $R = \bigl(\begin{smallmatrix} 2 I & \frac{1}{4} L^* \\ \frac{1}{4} L & -\frac{1}{6} I \end{smallmatrix}\bigr)$ gives $W_s(\frac{4}{3}) v_s = 0$ for $v_s = (1, -1, 2, -2)^\top$, with $Q_3^\top W_s(\frac{4}{3}) Q_3$ having leading principal minors $(1, \frac{1}{2}, \frac{25}{32}) > 0$ and $B_y$ having leading principal minors $(\frac{5}{6}, \frac{5}{36}) > 0$. Subtracting the purely monotone coercivity term $S_{\mathrm{pos}}(k) := \frac{1}{2}\langle u_{k+1}, x_{k+1}\rangle + \frac{3}{2}\langle v_{k+1}, y_{k+1}\rangle \ge 0$ from $V_0(k)$ yields $V_{p,s}(\frac{4}{3})$ with leading principal minors $(1, \frac{15}{16}, \frac{21}{64}, \frac{73}{4096}) > 0$ and $V_y$ with leading principal minors $(1, \frac{37}{48}) > 0$ (verified in `verify.py`). Lemma 1.1(2)–(3), Rockafellar's sum theorem for $T$, and Opial's lemma in the standard Hilbert norm $\|\cdot\|$ complete the proof.

**(b.1)** Identify $\mathbb{R}^2 \cong \mathbb{C}$ so $J \leftrightarrow i$, and set $\alpha := \sqrt{\theta\beta} > 0$, $s := \sqrt{\beta} > 0$. The KKT system $i\alpha x + s y = 0$, $i\alpha y - s x = 0$ has complex determinant $-\alpha^2 + s^2 = \beta(1 - \theta) \neq 0$, so $(0, 0)$ is the unique zero of $T$. The normalized (CP) equations $(1 + i\alpha)x_{k+1} = x_k - s y_k$ and $(1 + i\alpha)y_{k+1} = y_k + s((1+\theta)x_{k+1} - \theta x_k)$ have complex characteristic polynomial
$$
p(\lambda) = D \lambda^2 + P \lambda + Q,
$$
where $D = (1 + i\alpha)^2 = (1 - \theta\beta) + 2i\alpha$, $P = \bigl((1+\theta)\beta - 2\bigr) - 2i\alpha$, and $Q = 1 - \theta\beta \in \mathbb{R}$. By the Schur–Cohn criterion, all roots of a quadratic $D\lambda^2 + P\lambda + Q$ lie in the closed unit disk $\overline{\mathbb{D}}$ only if $|D|^2 \ge |Q|^2$ and the Schur–Cohn determinant $\mathcal{J}(D, P, Q) := (|D|^2 - |Q|^2)^2 - |\bar{D}P - \bar{P}Q|^2 \ge 0$. Direct expansion using $\bar{D} = Q - 2i\alpha$ and $\alpha^2 = \theta\beta$ (verified symbolically in `verify.py`) yields:
$$
\begin{aligned}
|D|^2 - |Q|^2 &= (1 + \theta\beta)^2 - (1 - \theta\beta)^2 = 4\theta\beta > 0, \\
\bar{D}P - \bar{P}Q &= Q(P - \bar{P}) - 2i\alpha P = -4i\alpha(1 - \theta\beta) - 2i\alpha\bigl((1+\theta)\beta - 2 - 2i\alpha\bigr) \\
&= -4\theta\beta + 2i\sqrt{\theta\beta}\,\beta(\theta - 1),
\end{aligned}
$$
so $|\bar{D}P - \bar{P}Q|^2 = 16\theta^2\beta^2 + 4\theta\beta^3(1 - \theta)^2$, and therefore
$$
\mathcal{J}(D, P, Q) = (4\theta\beta)^2 - \bigl(16\theta^2\beta^2 + 4\theta\beta^3(1 - \theta)^2\bigr) = -4\,\beta^3\,\theta\,(1 - \theta)^2 < 0
\tag{6.1}
$$
for **every** $\theta \in (0, \infty) \setminus \{1\}$ and **every** $\beta > 0$. Since $|D|^2 > |Q|^2$ and $\mathcal{J}(D, P, Q) < 0$, $p(\lambda)$ has a root $\lambda_\star$ with $|\lambda_\star| > 1$, so $r(T_{\mathrm{MM}}) \ge |\lambda_\star| > 1$ and (CP) diverges exponentially from generic initializations (and every nonzero initialization in the unstable eigenspace).

**(b.2) & (b.3)** On $\mathbb{R}$ with $A = B = 0$ and $L = \sqrt{\beta}$ ($\beta > 0$), $(0, 0)$ is the unique zero of $T$, and the $2 \times 2$ normalized iteration matrix $T_{\mathrm{MM}} = \bigl(\begin{smallmatrix} 1 & -\sqrt{\beta} \\ \sqrt{\beta} & 1 - (1+\theta)\beta \end{smallmatrix}\bigr)$ has characteristic polynomial
$$
p(\lambda) = \lambda^2 - \bigl(2 - (1+\theta)\beta\bigr)\lambda + (1 - \theta\beta), \qquad \det(T_{\mathrm{MM}}) = 1 - \theta\beta.
$$
- *If $\theta < 0$ and $\beta > 0$:* $\det(T_{\mathrm{MM}}) = 1 - \theta\beta > 1$ forces $r(T_{\mathrm{MM}}) = \max(|\lambda_1|, |\lambda_2|) \ge \sqrt{1 - \theta\beta} > 1$, guaranteeing exponentially diverging orbits (generic exponential divergence; note that a 1D stable eigenspace can exist for large $\beta$, e.g., at $(\theta, \beta) = (-\frac{1}{6}, 9)$ where $p(\lambda) = (\lambda + \frac{1}{2})(\lambda + 5)$).
- *If $\theta = 0$ and $\beta > 0$:* $p(\lambda) = \lambda^2 - (2 - \beta)\lambda + 1$ has $\det(T_{\mathrm{MM}}) = 1$ and discriminant $\beta(\beta - 4)$. For $0 < \beta < 4$, the eigenvalues are a complex conjugate pair on the unit circle with $\lambda \neq 1$ (since $p(1) = \beta > 0$), giving bounded non-convergent rotation (e.g., $\lambda = e^{\pm i\pi/3}$, $T_{\mathrm{MM}}^6 = I$ at $(0, 1)$). At $\beta = 4$, $p(\lambda) = (\lambda + 1)^2$ with a size-2 Jordan block at $-1$, yielding both a period-2 orbit and linearly growing orbits. For $\beta > 4$, $p(\lambda)$ has two negative real roots $\lambda_1 < -1 < \lambda_2 = \lambda_1^{-1} < 0$, yielding generic exponential divergence along the $\lambda_1$-eigenspace while initializations strictly on the $\lambda_2$-eigenspace converge to $0$ (e.g., $p(\lambda) = (\lambda + \frac{1}{2})(\lambda + 2)$ at $(0, \frac{9}{2})$).
- *If $\theta = 1$ and $\beta \ge \frac{4}{3}$:* $p(\lambda) = \lambda^2 - (2 - 2\beta)\lambda + (1 - \beta)$ satisfies $p(-1) = 4 - 3\beta \le 0$. At $\beta = \frac{4}{3}$, $\lambda = -1$ gives an exact period-2 orbit $(-1)^k(\sqrt{4/3}, 2)$; for $\beta > \frac{4}{3}$, $p(-1) < 0$ and $\lim_{\lambda \to -\infty} p(\lambda) = +\infty$ yield a real root $\lambda_1 < -1$, giving generic exponential divergence. *(All four cases — $\beta = 0$, $\theta = 1$ converse, $(0, 1)$ rotation, and the stable $-\frac{1}{2}$ eigenspaces at $(0, \frac{9}{2})$ and $(-\frac{1}{6}, 9)$ — are verified in exact rational arithmetic in `verify.py`.)* $\square$

---

## 7. Scope Caveats and Remaining Open Questions

- **Dimension and convergence-mode hypotheses:** Theorems 1, 2, and 4(a) establish weak iterate convergence in arbitrary (including infinite-dimensional) real Hilbert spaces. Theorem 3(c) proves spectral localization ($\sigma(T_{\mathrm{LQ}}) \subseteq \mathbb{D} \cup \{1\}$ and $\ker((T_{\mathrm{LQ}} - I)^2) = \ker(T_{\mathrm{LQ}} - I)$, noting that $1$ need not be an isolated spectral point in infinite dimensions—for instance, when $L = 0$ and $A$ is a diagonal PSD operator with eigenvalues $0, 1, \frac{1}{2}, \frac{1}{3}, \dots$) in arbitrary real Hilbert spaces and geometric iterate convergence in finite dimensions for bounded self-adjoint PSD quadratic forms; it does not claim infinite-dimensional iterate convergence or a minimum dimension for general non-quadratic convex obstructions. The specific counterexamples in Theorems 3(a)–(b) and 4(b.1) require $\dim \mathcal{H}, \dim \mathcal{G} \ge 2$ (1D convex subdifferentials cannot form 2D rotational 3-cycles, and every skew-adjoint operator on $\mathbb{R}$ is $0$).
- **Exact convex frontier on $(0, \frac{8}{25})$:** On $[\frac{8}{25}, \infty)$, the sharp convex weak-convergence frontier $\beta < \frac{4}{1+2\theta}$ is closed (Theorem 2(a) + Banert–Upadhyaya–Giselsson 2026). On $(0, \frac{8}{25})$, a gap remains between our certified lower bounds ($\frac{20}{7+4\theta}$ on $[\frac{1}{4}, \frac{8}{25}]$ and $\beta_{\mathrm{U26}}(\theta)$ on $(0, \frac{1}{4})$) and the upper obstruction $\min\bigl(\frac{4}{1+2\theta}, \beta_{T3}(\theta)\bigr)$. Determining the exact set of $\theta \in [\theta_{2,3}, \frac{8}{25})$ on which $\beta < \frac{4}{1+2\theta}$ remains sharp (without assuming a single transition point or excluding $\theta^\star = \theta_{2,3}$), whether shorter-memory or cycle-free certificates can further improve the certified lower bound, and whether higher-period $k$-cycles ($k \ge 4$) or other nonlinear constructions further lower the upper obstruction on $(0, \frac{8}{25})$, remain open.
