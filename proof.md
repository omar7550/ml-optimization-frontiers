# Exact Resolution of the Mixed-Measure Proximal Gradient Conjectures of Taylor, Hendrickx, and Glineur (JOTA 2018, Table 2)

## 1. Problem Statement and Target Conjectures

Consider the composite convex minimization problem on $\mathbb{R}^d$ ($d \ge 1$):
$$\min_{x \in \mathbb{R}^d} \bigl\{ F(x) := f(x) + h(x) \bigr\}, \tag{CCM}$$
where:
- $f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ is differentiable, $L$-smooth, and $\mu$-strongly convex with $0 \le \mu \le L < \infty$ and $L > 0$,
- $h \in \mathcal{F}_{0, \infty}(\mathbb{R}^d)$ is proper, closed, and convex, and
- $F$ attains its minimum at $x_\star \in \operatorname{dom}(h)$ with optimal value $F_\star := F(x_\star)$, so there exists $s_\star \in \partial h(x_\star)$ satisfying $\nabla f(x_\star) + s_\star = 0$.

Starting from $x_0 \in \mathbb{R}^d$, the **Proximal Gradient Method (PGM)** with constant stepsize $\gamma > 0$ generates iterates $x_1, \dots, x_N$ by
$$x_{k+1} = \operatorname{prox}_{\gamma h}\bigl(x_k - \gamma \nabla f(x_k)\bigr) := \arg\min_{y \in \mathbb{R}^d} \left\{ \gamma h(y) + \frac{1}{2}\|y - (x_k - \gamma \nabla f(x_k))\|^2 \right\}, \quad k = 0, \dots, N-1.$$
By first-order optimality of the proximal subproblem, for every $k \in \{0, \dots, N-1\}$ the vector
$$s_{k+1} := \frac{x_k - x_{k+1}}{\gamma} - \nabla f(x_k) \in \partial h(x_{k+1})$$
is a subgradient of $h$ at $x_{k+1}$, so
$$r_k := \tilde{\nabla} F(x_k) := \nabla f(x_k) + s_k \in \partial F(x_k) \qquad (k \ge 1)$$
is the canonical **residual subgradient** of $F$ at $x_k$. Let $g_k := \nabla f(x_k)$ and $\rho := 1 - \mu\gamma$.

### Target Conjectures (Taylor, Hendrickx, and Glineur, JOTA 2018, Section 4 & Table 2)

In *Exact Worst-Case Convergence Rates of the Proximal Gradient Method for Composite Convex Minimization* (*Journal of Optimization Theory and Applications*, 178(2):455–476, 2018; `arXiv:1705.04398v4`; OpenAlex `W2615571142`, 107 citations), Taylor, Hendrickx, and Glineur proved exact worst-case linear rates $\rho(\gamma)^{2N}$ for the three diagonal measures (distance-to-distance, objective-to-objective, residual-to-residual) and the three upper-triangular mixed measures derived from strong convexity. For the remaining **three lower-triangular mixed performance measures** at $\gamma = 1/L$ (so $\rho = 1 - \mu/L$), Table 2 (marked with $(\star)$) conjectured the following exact worst-case bounds for every $N \ge 1$ and $0 < \mu < L$, noting that no analytical proof was known:

1. **(C1 — Distance to Objective Gap, Table 2 cell (2,1)):**
   $$F(x_N) - F_\star \le \frac{\mu}{2}\frac{\|x_0 - x_\star\|^2}{\rho^{-2N} - 1}.$$
2. **(C2 — Distance to Residual Subgradient Norm, Table 2 cell (3,1)):**
   $$\|\nabla f(x_N) + s_N\|^2 \le \frac{\mu^2 \|x_0 - x_\star\|^2}{(\rho^{-N} - 1)^2}.$$
3. **(C3 — Objective Gap to Residual Subgradient Norm, Table 2 cell (3,2)):**
   $$\|\nabla f(x_N) + s_N\|^2 \le 2\mu \frac{F(x_0) - F_\star}{\rho^{-2N} - 1}.$$

They further listed in Table 3 the $\mu \to 0^+$ sublinear limits of (C1)–(C3) at $\gamma = 1/L$:
$$F(x_N) - F_\star \le \frac{L\|x_0 - x_\star\|^2}{4N}, \qquad \|\nabla f(x_N) + s_N\|^2 \le \frac{L^2\|x_0 - x_\star\|^2}{N^2}, \qquad \|\nabla f(x_N) + s_N\|^2 \le \frac{L(F(x_0) - F_\star)}{N}.$$
*(Prior-art classification and novelty scope:
- **Cell `(3,2)` (C3) and its $\mu = 0$ limit (Table 3 cell `(3,2)`):** Now a **corollary of published work** — Rotaru, Patrinos, and Glineur (AISTATS 2025, `arXiv:2503.04486v1`, Theorem 1, Proposition 4, Table 1, Table 2 merged regime $p_{1,5}$ for the composite nonsmooth splitting, and Appendix A.2, regime $p_5$ under $f_1 = h + \|\cdot\|^2/(2\gamma)$, $f_2 = \|\cdot\|^2/(2\gamma) - f$) combined with Taylor, Hendrickx, and Glineur (2018, Theorem 3.2) residual contraction already yields $\|\nabla f(x_N) + s_N\|^2 \le \frac{2\mu}{\rho^{-2N}-1}(F(x_0) - F(x_N))$ through the exact same branch boundary $1 + 2\rho - L\gamma(1+\rho) \ge 0$ (i.e., $\gamma \le \gamma_{\mathrm{crit}}(\mu, L)$), while Abbaszadehpeivasti, de Klerk, and Zamani (*JOTA* 2023, DOI `10.1007/s10957-023-02199-z`, Corollary 3.1(i)) covers short-step $\mu = 0$, and THG (2018, Appendix B) already supplies the matching 1D witness.
- **Convex ($\mu = 0$) Cell `(2,1)` and even-$N$ Cell `(3,1)` (Table 3):** The $\mu = 0$ objective-gap bound $F(x_N) - F_\star \le \frac{\|x_0 - x_\star\|^2}{4\gamma N}$ was proved for projected GD at $\gamma = 1/L$ by Drori (2014, Ch. 2), for composite PGM at $\gamma = 1/L$ by Teboulle and Vaisbourd (*Math. Program.* 201:63–96, 2023, Theorem 7), and for composite PGM through $\gamma \le 3/(2L)$ by Condat and Richtárik (*"Exact Last-Iterate Bounds and Optimal Stepsizes for Proximal Stochastic Gradient Descent"*, Nov. 2026, `arXiv:2611.32428v1`, Theorem 1.2 and Corollary 4.1). Combining Condat–Richtárik with the AISTATS 2025 residual bound recovers convex Table 3 cell `(3,1)` at every even horizon $N = 2m$.
- **Uncontested novel main contributions of this work:** (i) **Theorem 2** resolving strongly convex composite Table 2 cell `(2,1)` (C1) across all $N \ge 1$, $0 < \mu < L$, and $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L) \in (1/L, 2/L)$; (ii) **Theorem 3** resolving strongly convex composite Table 2 cell `(3,1)` (C2) across all $N \ge 1$, $0 < \mu < L$, and $0 < \gamma \le 1/L$ (and up to $\gamma_{\mathrm{D2F}}(\mu, L)$ for even $N$); and (iii) **Theorem 4(b)(3)** resolving odd-horizon ($N = 2m + 1$) composite convex ($\mu = 0$) Table 3 cell `(3,1)` on $0 < \gamma \le 1/L$.)*

---

## 2. Summary of Main Results

We give a unified, self-contained analytical framework certifying **all three cells (C1), (C2), and (C3)** of Table 2 (and their $\mu = L$ and $\mu = 0$ Table 3 boundary regimes) for **all horizons $N \ge 1$** and **all constant stepsizes $0 < \gamma \le 1/L$**, together with strict stepsize extensions beyond $1/L$ and explicit matching lower-bound verifications. Explicitly separating our novel theorems from our self-contained direct reproof of the published Cell `(3,2)` corollary:

- **Theorem 1 (Self-Contained Direct PGM Proof of Published Corollary C3 — Star-Free Objective Gap to Residual Subgradient Norm + Sharp $N = 1$ Threshold):** *(Previously implied as a corollary of Rotaru, Patrinos, and Glineur, AISTATS 2025, `arXiv:2503.04486v1`, Thm. 1 / Prop. 4 / Table 1 / Table 2 merged regime $p_{1,5}$ / App. A.2 regime $p_5$ + THG 2018 Thm. 3.2, and Abbaszadehpeivasti–de Klerk–Zamani 2023 Cor. 3.1(i) for short-step $\mu = 0$; included here with a self-contained direct PGM proof because its exact rank-1/rank-2 building blocks are used directly inside Theorem 3.)* For all $N \ge 1$, $0 < \mu < L$, $x_0 \in \operatorname{dom}(h)$, and all stepsizes
  $$0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L) := \frac{3}{(L+\mu) + \sqrt{L^2 - \mu L + \mu^2}} \in \left(\frac{1}{L}, \frac{3}{2L}\right),$$
  setting $\rho = 1 - \mu\gamma \in (0, 1)$, PGM satisfies the $x_\star$-free bound
  $$\|\nabla f(x_N) + s_N\|^2 \le \frac{2\mu}{\rho^{-2N} - 1}\bigl(F(x_0) - F(x_N)\bigr) \le \frac{2\mu}{\rho^{-2N} - 1}\bigl(F(x_0) - F_\star\bigr).$$
  Moreover, $\gamma_{\mathrm{crit}}(\mu, L)$ is exact and sharp at $N = 1$: for every $\gamma \in (\gamma_{\mathrm{crit}}(\mu, L), 2/L)$, the 1D unconstrained quadratic $f(x) = \frac{L}{2}x^2, \; h \equiv 0$ strictly violates the $N=1$ star-free bound (Proposition 1.3).

- **Theorem 2 (Novel Main Result — Resolution of C1, Strongly Convex Composite Table 2 Cell `(2,1)` via Exact One-Step Lyapunov Potential):** For all $N \ge 1$, $0 < \mu < L$, arbitrary $x_0 \in \mathbb{R}^d$ (not requiring $x_0 \in \operatorname{dom}(h)$), and all stepsizes
  $$0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L) := \frac{2}{(L-\mu) + \sqrt{(L-\mu)^2 + 4\mu^2}} \in \left(\frac{1}{L}, \frac{2}{L}\right)$$
  (strictly containing $(0, 1/L]$; equivalently $L\gamma \le 1 + \rho(1-\rho)$), PGM satisfies
  $$F(x_N) - F_\star \le \frac{\mu}{2}\frac{\|x_0 - x_\star\|^2}{\rho^{-2N} - 1}, \qquad \rho = 1 - \mu\gamma.$$
  At $N = 1$, the bound extends all the way to $0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L)$. The proof uses a **cross-term-free, history-free one-step Lyapunov potential** ($V_0^{(2N)} := \frac{\mu}{2}\|x_0 - x_\star\|^2$ and $V_k^{(2N)} := A_k^{(2N)}(F(x_k) - F_\star) + B_k^{(2N)}\frac{\mu}{2}\|x_k - x_\star\|^2$ for $k \ge 1$) certified by five forward-only interpolation inequalities and an explicit exact rank-3 $LDL^T$ factorization.

- **Theorem 3 (Novel Main Result — Resolution of C2, Strongly Convex Composite Table 2 Cell `(3,1)`):** For all $N \ge 1$, $0 < \mu < L$, arbitrary $x_0 \in \mathbb{R}^d$, and all $0 < \gamma \le 1/L$ (and up to $\gamma \le \gamma_{\mathrm{D2F}}(\mu, L)$ for even $N$),
  $$\|\nabla f(x_N) + s_N\|^2 \le \frac{\mu^2 \|x_0 - x_\star\|^2}{(\rho^{-N} - 1)^2}, \qquad \rho = 1 - \mu\gamma.$$
  For **even $N = 2m$**, this follows in one line by composing Theorem 2 ($m$ steps) with Theorem 1 ($m$ steps). For **odd $N = 2m + 1$** ($m \ge 0$), it follows by combining $m$ steps of the unified Lyapunov potential $V_k^{(N)}$ (with odd horizon parameter $M = N$), an **exact 4-inequality one-step middle bridge** at step $m \to m+1$ (rank-3 sum of squares for $0 < \gamma < 1/L$, collapsing to **rank 2** at $\gamma = 1/L$), and $m$ steps of Theorem 1 + one-step residual contraction.

- **Theorem 4 (Boundary Regimes $\mu = L$ and Direct $\mu = 0$ Table 3, Including Novel Odd-Horizon Convex Cell `(3,1)`):** Both boundary classes $\mu = L$ (isotropic quadratics, $0 < \gamma \le 1/L$) and $\mu = 0$ ($f \in \mathcal{F}_{0,L}$, direct $\mathcal{F}_{0,L}$ algebraic sum-of-squares certificates without taking limits) are proved directly on $0 < \gamma \le 1/L$ (and $0 < \gamma \le \frac{3}{2L}$ for $\mu = 0$ star-free `F2G`). In particular, Theorem 4(b)(3) resolves the previously open **odd-horizon** ($N = 2m+1$) composite convex Table 3 cell `(3,1)` bound $\|\nabla f(x_N) + s_N\|^2 \le \frac{\|x_0 - x_\star\|^2}{\gamma^2 N^2}$ for all $0 < \gamma \le 1/L$ (while even horizons also follow from Condat–Richtárik 2026 + Rotaru–Patrinos–Glineur 2025).

- **Theorem 5 (Exact Tightness Verification):** Following the 1D composite quadratic family $f_c(x) = \frac{\mu}{2}x^2 + cx \in \mathcal{F}_{\mu, L}(\mathbb{R})$, $h(x) = \iota_{[0, \infty)}(x) \in \mathcal{F}_{0, \infty}(\mathbb{R})$ of Taylor, Hendrickx, and Glineur (2018, Appendix B), for every $N \ge 1$, every $0 \le \mu \le L$, and every $\gamma > 0$ with $\mu\gamma < 1$, choosing $c = \frac{\mu R}{\rho^{-2N}-1}$ (resp. $\frac{R}{2\gamma N}$ for $\mu = 0$) attains exact equality in (C1), while the distinct slope $c = \frac{\mu R}{\rho^{-N}-1}$ (resp. $\frac{R}{\gamma N}$ for $\mu = 0$) simultaneously attains exact equality in (C2) and (C3) (including the star-free form of (C3)). At the isotropic endpoint $\mu = L, \gamma = 1/L$ ($\rho = 0$), PGM terminates in one step ($x_1 = x_\star, F(x_N) - F_\star = 0, r_N = 0$), matching the zero limit of the upper bounds separately from the $\mu\gamma < 1$ witness family.

---

## 3. Preliminaries: Shift Invariance and Exact Interpolation Inequalities

### Lemma 0 (Shift Invariance)
Define shifted functions $\tilde{f}(z) := f(z + x_\star) - f(x_\star) - \langle \nabla f(x_\star), z \rangle$ and $\tilde{h}(z) := h(z + x_\star) - h(x_\star) + \langle \nabla f(x_\star), z \rangle$. Then:
1. $\tilde{f} \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ and $\tilde{h} \in \mathcal{F}_{0, \infty}(\mathbb{R}^d)$ with $\tilde{f}(0) = 0$, $\tilde{h}(0) = 0$, $\nabla \tilde{f}(0) = 0$, and $0 = s_\star + \nabla f(x_\star) \in \partial \tilde{h}(0)$.
2. The shifted iterates $z_k := x_k - x_\star$ satisfy the exact PGM recursion for $\tilde{F} = \tilde{f} + \tilde{h}$, with $\nabla \tilde{f}(z_k) = g_k - g_\star$, $\tilde{s}_k = s_k + g_\star \in \partial \tilde{h}(z_k)$, $\tilde{F}(z_k) - \tilde{F}(0) = F(x_k) - F_\star$, $\|z_k\| = \|x_k - x_\star\|$, and $\nabla \tilde{f}(z_k) + \tilde{s}_k = g_k + s_k$.

*Proof.* Immediate from the definition of $\operatorname{prox}_{\gamma \tilde{h}}$: adding a linear term $+\langle g_\star, z \rangle$ to $h$ cancels the shift $-\gamma g_\star$ inside $z_k - \gamma \nabla \tilde{f}(z_k) = x_k - x_\star - \gamma(g_k - g_\star)$. $\square$

Throughout the proofs below, we apply Lemma 0 and assume without loss of generality that
$$x_\star = 0, \qquad f(x_\star) = 0, \qquad h(x_\star) = 0, \qquad g_\star := \nabla f(x_\star) = 0, \qquad s_\star = 0.$$

### Exact Interpolation Inequalities
By Taylor, Hendrickx, and Glineur (Math. Program. 2017, Theorem 4), for any $f \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ with $0 \le \mu < L$ and any $x_i, x_j \in \mathbb{R}^d$ with $g_i = \nabla f(x_i), g_j = \nabla f(x_j)$:
$$\mathcal{I}_f(i, j) := f(x_i) - f(x_j) - \langle g_j, x_i - x_j \rangle - \frac{1}{2(L-\mu)}\|g_i - g_j\|^2 - \frac{\mu L}{2(L-\mu)}\|x_i - x_j\|^2 + \frac{\mu}{L-\mu}\langle g_i - g_j, x_i - x_j \rangle \ge 0. \tag{1}$$
For convenience, write $Q_f(i, j)$ for the quadratic part so that $\mathcal{I}_f(i, j) = f(x_i) - f(x_j) - Q_f(i, j) \ge 0$, where
$$Q_f(i, j) := \langle g_j, x_i - x_j \rangle + \frac{1}{2(L-\mu)}\|g_i - g_j\|^2 + \frac{\mu L}{2(L-\mu)}\|x_i - x_j\|^2 - \frac{\mu}{L-\mu}\langle g_i - g_j, x_i - x_j \rangle.$$
Note that summing (1) for $(i, j)$ and $(j, i)$ eliminates function values and yields the symmetric strong-convexity / smoothness cocoercivity inequality
$$\mathcal{I}_f(i, j) + \mathcal{I}_f(j, i) = \frac{1}{L-\mu}\Bigl((L+\mu)\langle g_i - g_j, x_i - x_j \rangle - \|g_i - g_j\|^2 - \mu L \|x_i - x_j\|^2\Bigr) \ge 0. \tag{2}$$
For any $h \in \mathcal{F}_{0, \infty}(\mathbb{R}^d)$, $x_i \in \operatorname{dom}(h)$, and $s_j \in \partial h(x_j)$:
$$\mathcal{I}_h(i, j) := h(x_i) - h(x_j) - \langle s_j, x_i - x_j \rangle \ge 0, \qquad Q_h(i, j) := \langle s_j, x_i - x_j \rangle. \tag{3}$$
Summing (3) for $(i, j)$ and $(j, i)$ gives subdifferential monotonicity $\mathcal{I}_h(i, j) + \mathcal{I}_h(j, i) = \langle s_i - s_j, x_i - x_j \rangle \ge 0$. Note that every step $k \in \{0, \dots, N-1\}$ satisfies the exact kinematic identity
$$x_k - x_{k+1} = \gamma(g_k + s_{k+1}). \tag{4}$$

---

## 4. Self-Contained Direct Proof of Theorem 1 (Published Corollary C3: Objective Gap to Residual Subgradient Norm)

*(Credit note: Theorem 1 is already implied as a corollary of Rotaru, Patrinos, and Glineur, AISTATS 2025, `arXiv:2503.04486v1`, Thm. 1 / Prop. 4 / Table 1 / App. A.2 regime $p_5$ under the DCA splitting $f_1 = h + \|\cdot\|^2/(2\gamma), f_2 = \|\cdot\|^2/(2\gamma) - f$ combined with Taylor, Hendrickx, and Glineur, 2018, Thm. 3.2; we include this short, self-contained direct PGM proof because Lemmas 1.1 and 1.2 serve as explicit building blocks inside Theorem 3.)*

Fix $0 < \mu < L$ and $\gamma > 0$ with $\rho := 1 - \mu\gamma \in (0, 1)$, and set
$$P(\gamma) := 3 - 2(L+\mu)\gamma + \mu L \gamma^2, \qquad \tau_1(\gamma) := \frac{2\rho^2}{\gamma(1+\rho)} = \frac{2(1-\mu\gamma)^2}{\gamma(2-\mu\gamma)} = \frac{2\mu\rho^2}{1 - \rho^2} = \frac{2\mu}{\rho^{-2} - 1}.$$
Notice that $P(0) = 3 > 0$, $P(1/L) = 1 - \mu/L > 0$, and $P(2/(L+\mu)) = 3 - 4 + \frac{4\mu L}{(L+\mu)^2} = -\frac{(L-\mu)^2}{(L+\mu)^2} < 0$. The smaller root of the quadratic $P(\gamma) = 0$ is
$$\gamma_{\mathrm{crit}}(\mu, L) = \frac{(L+\mu) - \sqrt{(L+\mu)^2 - 3\mu L}}{\mu L} = \frac{3}{(L+\mu) + \sqrt{L^2 - \mu L + \mu^2}}.$$
Hence $P(\gamma) \ge 0$ for all $0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L)$, and furthermore
$$\frac{1}{L} < \gamma_{\mathrm{crit}}(\mu, L) < \frac{2}{L+\mu} < \frac{2}{L}, \qquad \text{and} \qquad \gamma_{\mathrm{crit}}(\mu, L) < \frac{3}{2L}.$$
Indeed, $\gamma_{\mathrm{crit}}(\mu, L) < \frac{2}{L+\mu}$ holds because $3(L+\mu) < 2(L+\mu) + 2\sqrt{L^2 - \mu L + \mu^2} \iff (L+\mu)^2 < 4(L^2 - \mu L + \mu^2) \iff 0 < 3(L-\mu)^2$.

### Lemma 1.1 (Exact Rank-1 One-Step Sufficient Decrease)
For any $k \in \{0, \dots, N-1\}$ with $x_k \in \operatorname{dom}(h)$, any $0 < \mu < L$, and any $0 < \gamma < 1/\mu$, the following exact algebraic identity holds:
$$\tau_1 \bigl(F(x_k) - F(x_{k+1})\bigr) - \|g_{k+1} + s_{k+1}\|^2 = \frac{2\rho}{\gamma}\,\mathcal{I}_f(k, k+1) + \left(\frac{2\rho}{\gamma} - \tau_1\right)\mathcal{I}_f(k+1, k) + \tau_1\,\mathcal{I}_h(k, k+1) + \frac{P(\gamma)}{\gamma(L-\mu)(2-\mu\gamma)}\,\bigl\|g_{k+1} - \rho g_k + \mu\gamma s_{k+1}\bigr\|^2. \tag{5}$$
Consequently, whenever $0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L)$, every coefficient on the right-hand side is nonnegative:
- $\frac{2\rho}{\gamma} > 0$,
- $\frac{2\rho}{\gamma} - \tau_1 = \frac{2\rho}{\gamma}\left(1 - \frac{\rho}{1+\rho}\right) = \frac{2\rho}{\gamma(1+\rho)} > 0$,
- $\tau_1 > 0$, and $\frac{P(\gamma)}{\gamma(L-\mu)(2-\mu\gamma)} \ge 0$.

Therefore,
$$F(x_k) - F(x_{k+1}) \ge \frac{1 - \rho^2}{2\mu\rho^2}\,\|g_{k+1} + s_{k+1}\|^2. \tag{6}$$

*Proof.* Set $\Delta x := x_k - x_{k+1} = \gamma(g_k + s_{k+1})$ and $\Delta g := g_k - g_{k+1}$. Using $\mathcal{I}_f(i, j) = f_i - f_j - Q_f(i, j)$ and $\mathcal{I}_h(k, k+1) = h_k - h_{k+1} - \langle s_{k+1}, \Delta x \rangle$, the function-value terms on the right-hand side equal
$$\frac{2\rho}{\gamma}(f_k - f_{k+1}) + \left(\frac{2\rho}{\gamma} - \tau_1\right)(f_{k+1} - f_k) + \tau_1(h_k - h_{k+1}) = \tau_1(F(x_k) - F(x_{k+1})).$$
Moving the remaining quadratic forms to one side, (5) is equivalent to the pure quadratic identity in $(g_k, g_{k+1}, s_{k+1})$:
$$\frac{2\rho}{\gamma}Q_f(k, k+1) + \left(\frac{2\rho}{\gamma} - \tau_1\right)Q_f(k+1, k) + \tau_1 Q_h(k, k+1) - \|g_{k+1} + s_{k+1}\|^2 = \frac{P(\gamma)}{\gamma(L-\mu)(2-\mu\gamma)}\,\bigl\|g_{k+1} - \rho g_k + \mu\gamma s_{k+1}\bigr\|^2.$$
Direct expansion confirms equality of every coefficient: noting that $\frac{2\rho}{\gamma} + \left(\frac{2\rho}{\gamma} - \tau_1\right) = \frac{2\rho(2+\rho)}{\gamma(1+\rho)}$ and $1 + \rho = 2 - \mu\gamma$, the quadratic form on the left has exact Gram matrix $\frac{P(\gamma)}{\gamma(L-\mu)(2-\mu\gamma)} v v^T$ with $v = (-\rho, 1, \mu\gamma)^T$ in the basis $(g_k, g_{k+1}, s_{k+1})$. (Verified symbolically to exact zero residual in `verify.py`.) $\square$

### Lemma 1.2 (Self-Contained Exact Rank-2 One-Step Residual Contraction)
For any $k \ge 1$, any $0 < \mu < L$, and any $0 < \gamma \le \frac{2}{L+\mu}$ (with $\rho = 1 - \mu\gamma$), the following exact algebraic identity holds:
$$\rho^2\|g_k + s_k\|^2 - \|g_{k+1} + s_{k+1}\|^2 = \frac{2\rho}{\gamma}\bigl(\mathcal{I}_f(k, k+1) + \mathcal{I}_f(k+1, k)\bigr) + \frac{2\rho^2}{\gamma}\bigl(\mathcal{I}_h(k, k+1) + \mathcal{I}_h(k+1, k)\bigr) + \rho^2\|s_k - s_{k+1}\|^2 + \frac{2 - (L+\mu)\gamma}{\gamma(L-\mu)}\,\bigl\|g_{k+1} - \rho g_k + \mu\gamma s_{k+1}\bigr\|^2. \tag{7}$$
Hence for all $0 < \gamma \le \frac{2}{L+\mu}$, $\|r_{k+1}\|^2 \le \rho^2 \|r_k\|^2$.

*Proof.* First observe the exact $s_k$-elimination identity using $\mathcal{I}_h(k, k+1) + \mathcal{I}_h(k+1, k) = \langle s_k - s_{k+1}, \gamma(g_k + s_{k+1}) \rangle$:
$$\rho^2\|g_k + s_k\|^2 - \frac{2\rho^2}{\gamma}\bigl(\mathcal{I}_h(k, k+1) + \mathcal{I}_h(k+1, k)\bigr) = \rho^2\|(g_k + s_{k+1}) + (s_k - s_{k+1})\|^2 - 2\rho^2\langle s_k - s_{k+1}, g_k + s_{k+1} \rangle = \rho^2\|s_k - s_{k+1}\|^2 + \rho^2\|g_k + s_{k+1}\|^2.$$
Next write $\Delta x = \gamma(g_k + s_{k+1})$ and $\Delta g = g_k - g_{k+1}$, so $g_{k+1} + s_{k+1} = \Delta x/\gamma - \Delta g$ and $g_{k+1} - \rho g_k + \mu\gamma s_{k+1} = \mu\Delta x - \Delta g$. Using (2),
$$\rho^2\|g_k + s_{k+1}\|^2 - \|g_{k+1} + s_{k+1}\|^2 - \frac{2\rho}{\gamma}\bigl(\mathcal{I}_f(k, k+1) + \mathcal{I}_f(k+1, k)\bigr)$$
$$= \frac{\rho^2 - 1}{\gamma^2}\|\Delta x\|^2 + \frac{2}{\gamma}\langle \Delta g, \Delta x \rangle - \|\Delta g\|^2 - \frac{2(1-\mu\gamma)}{\gamma(L-\mu)}\bigl((L+\mu)\langle \Delta g, \Delta x \rangle - \|\Delta g\|^2 - \mu L \|\Delta x\|^2\bigr)$$
$$= \frac{2 - (L+\mu)\gamma}{\gamma(L-\mu)}\bigl(\mu^2\|\Delta x\|^2 - 2\mu\langle \Delta g, \Delta x \rangle + \|\Delta g\|^2\bigr) = \frac{2 - (L+\mu)\gamma}{\gamma(L-\mu)}\|\mu\Delta x - \Delta g\|^2.$$
Combining the two identities proves (7). Since $2 - (L+\mu)\gamma \ge 0$ on $(0, \frac{2}{L+\mu}]$, every term on the right-hand side is nonnegative. $\square$

### Proof of Theorem 1 (Global Telescoping and Explicit Multipliers)
Fix $N \ge 1$ and $0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L) < \frac{2}{L+\mu}$. Note that $x_k \in \operatorname{dom}(h)$ for all $k \ge 1$ (since $x_k = \operatorname{prox}_{\gamma h}(\cdot)$), and $x_0 \in \operatorname{dom}(h)$ by hypothesis. Let $S_k := \sum_{j=0}^{k} \rho^{2j} = \frac{1 - \rho^{2(k+1)}}{1 - \rho^2}$ for $k = 0, \dots, N-1$, and $\tau_N := \frac{2\mu}{\rho^{-2N} - 1} = \frac{2\mu\rho^{2N}}{(1-\rho^2)S_{N-1}}$.

Apply Lemma 1.1 at each step $k = 0, \dots, N-1$ with weight $\tau_N / \tau_1 = \frac{\rho^{2(N-1)}}{S_{N-1}} > 0$, and apply Lemma 1.2 at each step $k = 1, \dots, N-1$ with weight $\omega_k := \frac{\rho^{2(N-1-k)} S_{k-1}}{S_{N-1}} > 0$. Summing over $k$:
- The objective terms telescope to $\tau_N \sum_{k=0}^{N-1} (F(x_k) - F(x_{k+1})) = \tau_N (F(x_0) - F(x_N))$.
- The residual terms telescope cleanly: for each $k \in \{1, \dots, N-1\}$, the coefficient of $\|r_k\|^2$ is
  $$-\frac{\tau_N}{\tau_1} + \omega_k \rho^2 - \omega_{k-1} = \frac{\rho^{2(N-k)}}{S_{N-1}}\bigl(-\rho^{2(k-1)} + S_{k-1} - S_{k-2}\bigr) = 0 \qquad (\text{with } S_{-1} := 0),$$
  while at $k = N$ the coefficient of $\|r_N\|^2$ is $-\frac{\tau_N}{\tau_1} - \omega_{N-1} = -\frac{\rho^{2(N-1)} + S_{N-2}}{S_{N-1}} = -1$.

Collecting the resulting **explicit global nonnegative PEP dual multipliers**:
$$\lambda^f_{k, k+1} = \frac{2\rho^{2(N-k)-1} S_k}{\gamma S_{N-1}} > 0 \quad (0 \le k \le N-1), \qquad \lambda^f_{k+1, k} = \lambda^f_{k, k+1} - \tau_N > 0 \quad (0 \le k \le N-1),$$
$$\lambda^h_{0, 1} = \tau_N > 0, \qquad \lambda^h_{k+1, k} = \frac{2\rho^{2(N-k)} S_{k-1}}{\gamma S_{N-1}} > 0, \qquad \lambda^h_{k, k+1} = \lambda^h_{k+1, k} + \tau_N > 0 \quad (1 \le k \le N-1),$$
we obtain the exact global sum-of-squares identity
$$\tau_N\bigl(F(x_0) - F(x_N)\bigr) - \|r_N\|^2 = \sum_{k=0}^{N-1}\Bigl(\lambda^f_{k, k+1}\mathcal{I}_f(k, k+1) + \lambda^f_{k+1, k}\mathcal{I}_f(k+1, k)\Bigr) + \tau_N \mathcal{I}_h(0, 1) + \sum_{k=1}^{N-1}\Bigl(\lambda^h_{k, k+1}\mathcal{I}_h(k, k+1) + \lambda^h_{k+1, k}\mathcal{I}_h(k+1, k)\Bigr)$$
$$+ \sum_{k=1}^{N-1} \omega_k \rho^2 \|s_k - s_{k+1}\|^2 + \sum_{k=0}^{N-1} \left(\frac{\tau_N}{\tau_1}\frac{P(\gamma)}{\gamma(L-\mu)(2-\mu\gamma)} + \omega_k \frac{2-(L+\mu)\gamma}{\gamma(L-\mu)}\right)\|g_{k+1} - \rho g_k + \mu\gamma s_{k+1}\|^2 \ge 0$$
(with $\omega_0 := 0$). Finally, $F(x_N) \ge F_\star$ immediately implies $\|r_N\|^2 \le \tau_N(F(x_0) - F(x_N)) \le \tau_N(F(x_0) - F_\star)$. $\square$

### Proposition 1.3 (Sharpness of $\gamma_{\mathrm{crit}}(\mu, L)$ at $N = 1$)
For any $0 < \mu < L$ and any $\gamma \in (\gamma_{\mathrm{crit}}(\mu, L), 2/L)$, write the one-step target coefficient in its pole-free form $\tau_1(\gamma) := \frac{2\rho^2}{\gamma(1+\rho)} = \frac{2(1-\mu\gamma)^2}{\gamma(2-\mu\gamma)}$ (which equals $\frac{2\mu}{\rho^{-2}-1}$ for every $\gamma \ne 1/\mu$, and remains well-defined with $\tau_1(1/\mu) = 0$ when $L < 2\mu$ places $1/\mu$ inside $(\gamma_{\mathrm{crit}}(\mu, L), 2/L)$ since $\gamma_{\mathrm{crit}}(\mu, L) < 1/\mu < 2/L \iff L < 2\mu$). Consider the 1D unconstrained quadratic $f(x) = \frac{L}{2}x^2 \in \mathcal{F}_{\mu, L}(\mathbb{R})$, $h(x) \equiv 0$, $x_0 = 1$. Then $x_1 = 1 - L\gamma$, $r_1 = L(1 - L\gamma)$, $F(x_0) - F(x_1) = \frac{L}{2}(1 - (1-L\gamma)^2) = \frac{L^2\gamma(2 - L\gamma)}{2} > 0$, and
$$\frac{\|r_1\|^2}{F(x_0) - F(x_1)} - \tau_1(\gamma) = \frac{2(1 - L\gamma)^2}{\gamma(2 - L\gamma)} - \frac{2(1 - \mu\gamma)^2}{\gamma(2 - \mu\gamma)} = \frac{-2(L - \mu)\,P(\gamma)}{(2 - L\gamma)(2 - \mu\gamma)} > 0.$$
Thus $\gamma_{\mathrm{crit}}(\mu, L)$ is the **exact** largest stepsize for which the $N = 1$ star-free bound $\|r_1\|^2 \le \tau_1(\gamma)\bigl(F(x_0) - F(x_1)\bigr)$ holds over $\mathcal{F}_{\mu, L} + \mathcal{F}_{0, \infty}$. $\square$

---

## 5. Proof of Theorem 2 (Conjecture C1: Distance to Objective Gap)

We establish a unified one-step Lyapunov descent lemma parameterized by an arbitrary integer $M \ge 2$ (using $M = 2N$ for Theorem 2, and odd $M = N = 2m+1$ for the first $m$ steps of Theorem 3).

### Lemma 2.1 (Unified Exact One-Step Lyapunov Descent for Any Integer $M \ge 2$)
Let $0 < \mu < L$, $\gamma > 0$, $\rho := 1 - \mu\gamma \in (0, 1)$, and $h := L\gamma > 1 - \rho$. Fix any integer $M \ge 2$ and any step index $k \in \{0, 1, \dots, \lfloor M/2 \rfloor - 1\}$ (so $M \ge 2k + 2$). Define the nonnegative scalar weights
$$A_k^{(M)} := \frac{(1 - \rho^k)(1 - \rho^M)}{\rho^{2k}(1 - \rho^{M-k})}, \qquad B_k^{(M)} := \frac{(1 - \rho^{M-2k})(1 - \rho^M)}{\rho^k(1 - \rho^{M-k})^2}, \tag{8}$$
and the cross-term-free Lyapunov potential (defined directly at $k = 0$ without invoking $F(x_0)$, so arbitrary $x_0 \in \mathbb{R}^d$ including $x_0 \notin \operatorname{dom}(h)$ is handled without any formal $0 \cdot (+\infty)$ term; for all $k \ge 1$, $x_k = \operatorname{prox}_{\gamma h}(\cdot) \in \operatorname{dom}(h)$ automatically):
$$V_0^{(M)} := B_0^{(M)}\,\frac{\mu}{2}\|x_0 - x_\star\|^2 = \frac{\mu}{2}\|x_0 - x_\star\|^2, \qquad V_k^{(M)} := A_k^{(M)}\bigl(F(x_k) - F_\star\bigr) + B_k^{(M)}\,\frac{\mu}{2}\|x_k - x_\star\|^2 \quad (k \ge 1). \tag{9}$$
Set $r := \rho$, $r_k := \rho^k$, $r_M := \rho^M$, and define the five forward-only nonnegative dual multipliers:
$$\lambda_1 := \frac{(1 - r_M)(1 - r r_k)}{r r_k (r_k - r_M)}, \qquad \lambda_2 := \frac{(1 - r)(1 - r_M)}{r r_k (r_k - r_M)}, \qquad \lambda_3 := \frac{(1 - r)(1 - r_M)(1 - r r_k)}{r (r_k - r_M)(r r_k - r_M)},$$
$$\lambda_h^{(0)} := A_k^{(M)} = \frac{(1 - r_M)(1 - r_k)}{r_k(r_k - r_M)}, \qquad \lambda_h^{(\star)} := A_{k+1}^{(M)} - A_k^{(M)} = \frac{(1 - r)(1 - r_M)\bigl[r r_k(1 - r_k) + (r_k - r_M)\bigr]}{r r_k(r_k - r_M)(r r_k - r_M)}. \tag{10}$$
Then:
1. **Exact multiplier positivity:** $\lambda_1, \lambda_2, \lambda_3, \lambda_h^{(\star)} > 0$ and $\lambda_h^{(0)} \ge 0$ (with $\lambda_h^{(0)} = 0$ at $k = 0$, so $x_0 \in \operatorname{dom}(h)$ is not needed!).
2. **Exact function-value balance and rank-3 $LDL^T$ identity:** Introducing the shifted coordinates (under Lemma 0, with $x_\star = 0, g_\star = 0, s_\star = 0$):
   $$v := g_k - \mu x_k, \qquad u := g_{k+1} - \mu x_{k+1}, \qquad \mathbf{z} := (\gamma u, \;\gamma s_{k+1}, \;\gamma v, \; x_k)^T,$$
   the exact one-step Lyapunov gap satisfies the **exact algebraic identity** (with the nonsmooth $(k, k+1)$ term omitted at $k = 0$, where $\lambda_h^{(0)} = A_0^{(M)} = 0$, so $h(x_0)$ and $\mathcal{I}_h(0, 1)$ are never evaluated when $x_0 \notin \operatorname{dom}(h)$):
   $$V_k^{(M)} - V_{k+1}^{(M)} = \lambda_1\,\mathcal{I}_f(k, k+1) + \lambda_2\,\mathcal{I}_f(\star, k) + \lambda_3\,\mathcal{I}_f(\star, k+1) + \mathcal{H}_k^{(M)} + \lambda_h^{(\star)}\,\mathcal{I}_h(\star, k+1) + \frac{1}{\gamma}\bigl(D_0\|\ell_0^T \mathbf{z}\|^2 + D_1\|\ell_1^T \mathbf{z}\|^2 + D_2\|\ell_2^T \mathbf{z}\|^2\bigr), \tag{11}$$
   where $\mathcal{H}_0^{(M)} := 0$ (omitting $\mathcal{I}_h(0, 1)$ at step $0$) and $\mathcal{H}_k^{(M)} := \lambda_h^{(0)}\,\mathcal{I}_h(k, k+1)$ for $k \ge 1$ (where $x_k \in \operatorname{dom}(h)$ automatically), and the three unit-lower-triangular rows $\ell_0, \ell_1, \ell_2$ of $L_k^T$ and the three exact pivots $D_0, D_1, D_2$ (with $D_3 \equiv 0$) are given explicitly by:
   $$D_0 = \frac{(1 - r_M)(1 - r r_k)}{2 r r_k (r r_k - r_M)(h + r - 1)}, \qquad D_1 = \frac{(1 - r_M)\,N_1(h, r, r_k, r_M)}{2 r r_k (r r_k - r_M)^2}, \qquad D_2 = \frac{(1 - r)(1 - r_M)\,N_2(h, r, r_k, r_M)}{2 r r_k (r_k - r_M)^2 (h + r - 1)\,N_1(h, r, r_k, r_M)},$$
   with
   $$N_1(h, r, r_k, r_M) := h r^2 r_k^2 - h r r_M r_k - h r r_k + h r_M + r^3 r_k^2 - 3 r^2 r_k^2 + 2 r r_M r_k - r r_M + 2 r r_k - r_M,$$
   $$N_2(h, r, r_k, r_M) := h r^2 r_M r_k^3 - h r^2 r_M r_k^2 - h r^2 r_k^4 + h r^2 r_k^3 + h r r_M^2 r_k - 3 h r r_M r_k^2 + h r r_M r_k + 2 h r r_k^3 - h r r_k^2 - h r_M^2 + 2 h r_M r_k - h r_k^2$$
   $$\quad - r^3 r_M r_k^2 + r^3 r_k^4 - 2 r^2 r_M r_k^3 + 4 r^2 r_M r_k^2 + r^2 r_k^4 - 4 r^2 r_k^3 + r^2 r_k^2 - 2 r r_M^2 r_k + r r_M^2 + 5 r r_M r_k^2 - 4 r r_M r_k - 2 r r_k^3 + 2 r r_k^2 + r_M^2 - 2 r_M r_k + r_k^2,$$
   and
   $$\ell_0 = \left(1,\; h + r - 1,\; \frac{h(r_M - r_k) + (r - 2)r_M + r_k}{r_M - r_k},\; \frac{(1 - r)r_M(h + r - 1)}{r_M - r_k}\right)^T,$$
   $$\ell_1 = \left(0,\; 1,\; \frac{L_{21}(h, r, r_k, r_M)}{(r_M - r_k)\,N_1(h, r, r_k, r_M)},\; \frac{(1 - r)r_M}{r_M - r_k}\right)^T, \qquad \ell_2 = (0,\; 0,\; 1,\; 0)^T,$$
   where $L_{21} := h r^2 r_M r_k^2 - h r^2 r_k^3 - h r r_M^2 r_k + h r r_M r_k^2 - h r r_M r_k + h r r_k^2 + h r_M^2 - h r_M r_k + r^3 r_M r_k^2 - 4 r^2 r_M r_k^2 + 2 r^2 r_k^3 - r^2 r_k^2 + 2 r r_M^2 r_k - r r_M^2 - r r_M r_k^2 + 4 r r_M r_k - r r_k^2 - r_M^2$.
3. **Strict Positivity of All Pivots on $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L)$ (and hence on all $0 < \gamma \le 1/L$):** Whenever $h = L\gamma \le 1 + r(1 - r)$ (equivalently $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L) := \frac{2}{(L-\mu) + \sqrt{(L-\mu)^2 + 4\mu^2}} > \frac{1}{L}$), we have $D_0 > 0, D_1 > 0, D_2 > 0$, and hence $V_{k+1}^{(M)} \le V_k^{(M)}$.
4. **Extended $N = 1$ Range:** When $M = 2, k = 0$ ($r_k = 1, r_M = r^2$), $N_2(h, r, 1, r^2) = (1-r)^3(1+r)\bigl((1 + 2r) - h(1 + r)\bigr) = (1-r)^3(1+r) P(\gamma)$ and $N_1(h, r, 1, r^2) = r(1-r)^2(2 - h) > 0$, so $D_0, D_1 > 0$ and $D_2 \ge 0$ for all $0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L)$.

*Proof.*
- **Part 1 (Multipliers):** Since $0 < r < 1$ and $M \ge 2k + 2$, we have $0 < r_M < r r_k < r_k \le 1$, so every factor in (10) is strictly positive (with $1 - r_k = 0$ at $k = 0$, giving $\lambda_h^{(0)} = 0$). Also $\lambda_1 - \lambda_2 = A_k^{(M)}$ and $\lambda_1 + \lambda_3 = A_{k+1}^{(M)}$, so the $f$- and $h$-values cancel identically to $A_k^{(M)} F(x_k) - A_{k+1}^{(M)} F(x_{k+1}) + (A_{k+1}^{(M)} - A_k^{(M)}) F_\star$.
- **Part 2 (Exact Algebraic $LDL^T$ Identity):** Scale-homogeneity in $\gamma$ maps $(x_k, \gamma g_k, \gamma g_{k+1}, \gamma s_{k+1})$ with $(\mu, L, \gamma)$ to $(x_k, \tilde{g}_k, \tilde{g}_{k+1}, \tilde{s}_{k+1})$ with $(1-r, h, 1)$ divided by $\gamma$. Forming the $4 \times 4$ symmetric Gram matrix $M_k$ of the quadratic residual in $\mathbf{z} = (\gamma u, \gamma s_{k+1}, \gamma v, x_k)^T$, exact symbolic Gaussian elimination yields $M_k = D_0 \ell_0 \ell_0^T + D_1 \ell_1 \ell_1^T + D_2 \ell_2 \ell_2^T$ with zero $4 \times 4$ residual (verified symbolically in `verify.py`).
- **Part 3 (Universal Positivity Proof for All $M \ge 2k+2$ and All $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L)$):**
  Since $M \ge 2k + 2$, write
  $$a := r_k = r^k \in (0, 1], \qquad w := \frac{r_M}{r^2 r_k^2} = r^{M - 2k - 2} \in (0, 1],$$
  so $r_M = a^2 r^2 w$. First, $D_0 > 0$ immediately because $h + r - 1 = (L - \mu)\gamma > 0$, $1 - r_M > 0$, $1 - r r_k > 0$, and $r r_k - r_M = a r(1 - a r w) > 0$.

  Next, both $N_1$ and $N_2$ are **affine functions of $h$** with strictly negative $h$-slopes:
  $$\frac{\partial N_1}{\partial h} = -a r (1 - a r)(1 - a r w) < 0,$$
  $$\frac{\partial N_2}{\partial h} = -a^2 (1 - a r)(1 - a r^2 w)\bigl((1 - a r) + r(1 - a r w)\bigr) < 0.$$
  Hence both $N_1$ and $N_2$ are strictly decreasing in $h = L\gamma$! Therefore it suffices to prove $N_1 > 0$ and $N_2 > 0$ at the upper endpoint $h = h_{\mathrm{ext}}(r) := 1 + r(1 - r)$ (which satisfies $h_{\mathrm{ext}}(r) > 1$ for all $r \in (0, 1)$, and note $L\gamma \le 1 + (1-\mu\gamma)\mu\gamma \iff \mu^2\gamma^2 + (L-\mu)\gamma - 1 \le 0 \iff 0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L)$).

  Substitute the bijection $(0, 1]^2 \times (0, 1) \leftrightarrow [0, \infty)^2 \times (0, \infty)$ defined by
  $$a = \frac{1}{1+A}, \qquad w = \frac{1}{1+W}, \qquad r = \frac{1}{1+R} \qquad (A \ge 0,\; W \ge 0,\; R > 0).$$
  Clearing the positive denominators in $(A, W, R)$:
  - At $h = 1$ ($\gamma = 1/L$), $N_1$ simplifies directly in one line:
    $$N_1(1, r, a, a^2 r^2 w) = a r \Bigl((1 - a r)^2 + a r^2(1 - a)(1 - w)\Bigr) > 0,$$
    and clearing the denominator $(1+A)^3(1+W)^2(1+R)^4$ of $N_2(1, r, a, a^2 r^2 w)/(a^2 r)$ yields a polynomial in $(A, W, R)$ with **49 terms, every integer coefficient $\ge 1$** (and positive pure-$R$ terms since $R > 0$), hence strictly positive!
  - At the stronger extended threshold $h = 1 + r(1 - r)$, clearing the denominator $(1+A)^2(1+W)(1+R)^4$ of $N_1/(a r)$ yields a polynomial with **24 terms, every integer coefficient $\ge 1$**, and clearing the denominator $(1+A)^3(1+W)^2(1+R)^7$ of $N_2/a^2$ yields a polynomial with **55 terms, every integer coefficient $\ge 1$** (all three denominators and all coefficients verified symbolically in `verify.py`). Since $A, W \ge 0$ and $R > 0$, both are strictly positive!
  Hence $D_0 > 0, D_1 > 0, D_2 > 0$ for all $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L)$, and (11) implies $V_{k+1}^{(M)} \le V_k^{(M)}$.
- **Part 4 ($N = 1$):** Direct substitution $r_k = 1, r_M = r^2$ gives $N_1 = r(1-r)^2(2-h) > 0$ (since $h = L\gamma < 2$) and $N_2 = (1-r)^3(1+r)(1 + 2r - h(1+r)) = (1-r)^3(1+r) P(\gamma) \ge 0$ for all $0 < \gamma \le \gamma_{\mathrm{crit}}(\mu, L)$. $\square$

### Proof of Theorem 2
Set $M = 2N$ in Lemma 2.1 and telescope $V_N^{(2N)} \le V_{N-1}^{(2N)} \le \dots \le V_0^{(2N)}$. Evaluating the boundary weights (8):
- At $k = 0$: $A_0^{(2N)} = 0$ and $B_0^{(2N)} = \frac{(1-\rho^{2N})^2}{(1-\rho^{2N})^2} = 1$, so $V_0^{(2N)} = \frac{\mu}{2}\|x_0 - x_\star\|^2$.
- At $k = N$: $A_N^{(2N)} = \frac{(1-\rho^N)(1-\rho^{2N})}{\rho^{2N}(1-\rho^N)} = \rho^{-2N} - 1$ and $B_N^{(2N)} = 0$, so $V_N^{(2N)} = (\rho^{-2N} - 1)(F(x_N) - F_\star)$.

Therefore $(\rho^{-2N} - 1)(F(x_N) - F_\star) \le \frac{\mu}{2}\|x_0 - x_\star\|^2$, which is Conjecture (C1). $\square$

---

## 6. Proof of Theorem 3 (Conjecture C2: Distance to Residual Subgradient Norm)

Fix $N \ge 1$, $0 < \mu < L$, and $0 < \gamma \le 1/L$ (so $\rho = 1 - \mu\gamma \in (0, 1)$ and $h = L\gamma \in (1 - \rho, 1]$).

### Case 1: Even $N = 2m$ ($m \ge 1$)
Notice that $\gamma_{\mathrm{D2F}}(\mu, L) \le \gamma_{\mathrm{crit}}(\mu, L)$ for all $0 < \mu < L$ (since $1 + r(1-r) \le \frac{1+2r}{1+r} \iff (1 + r - r^2)(1+r) \le 1 + 2r \iff -r^3 \le 0$!). Hence for every $0 < \gamma \le \gamma_{\mathrm{D2F}}(\mu, L)$ (in particular every $0 < \gamma \le 1/L$):
- By Theorem 2 on the first $m$ steps ($x_0 \to x_m$),
  $$F(x_m) - F_\star \le \frac{\mu}{2}\frac{\|x_0 - x_\star\|^2}{\rho^{-2m} - 1}.$$
- Since $x_m = \operatorname{prox}_{\gamma h}(\cdot) \in \operatorname{dom}(h)$, by Theorem 1 on the last $m$ steps ($x_m \to x_{2m} = x_N$),
  $$\|r_{2m}\|^2 \le \frac{2\mu}{\rho^{-2m} - 1}\bigl(F(x_m) - F_\star\bigr).$$
Multiplying the two bounds yields
$$\|r_{2m}\|^2 \le \frac{2\mu}{\rho^{-2m} - 1}\cdot\frac{\mu}{2}\frac{\|x_0 - x_\star\|^2}{\rho^{-2m} - 1} = \frac{\mu^2 \|x_0 - x_\star\|^2}{(\rho^{-2m} - 1)^2}.$$

### Case 2: Odd $N = 2m + 1$ ($m \ge 0$)
We first prove the exact one-step middle bridge connecting step $m$ to step $m+1$.

### Lemma 3.1 (Exact 4-Inequality One-Step Middle Bridge for Odd $N = 2m + 1$)
Let $N = 2m + 1$ ($m \ge 0$), $0 < \mu < L$, $0 < \gamma \le 1/L$, and $\rho = 1 - \mu\gamma$. Define $A_m^{(N)}, B_m^{(N)}, V_m^{(N)}$ by (8)–(9) with $M = N$ (noting at $m = 0$: $A_0^{(1)} = 0, B_0^{(1)} = 1$), and set
$$\alpha_m := \rho^{-N} - 1 = \frac{1 - \rho^N}{\rho^N}, \qquad \beta_m := \frac{1 - \rho}{\rho}(\rho^{-N} - 1) = \frac{(1-\rho)(1-\rho^N)}{\rho^{N+1}}. \tag{12}$$
Then the four nonnegative multipliers
$$\lambda_1^{\mathrm{mid}} := \alpha_m > 0, \qquad \lambda_2^{\mathrm{mid}} := \alpha_m - A_m^{(N)} = \frac{(1-\rho)(1-\rho^N)}{\rho^N(1-\rho^{m+1})} > 0, \qquad \lambda_{h, 0}^{\mathrm{mid}} := A_m^{(N)} \ge 0, \qquad \lambda_{h, \star}^{\mathrm{mid}} := \alpha_m - A_m^{(N)} > 0$$
satisfy the **exact 3-square algebraic identity** (with $v := g_m - \mu(x_m - x_\star)$, $u := g_{m+1} - \mu(x_{m+1} - x_\star)$, and $\mathcal{H}_0^{(1)} := 0$ omitting $\mathcal{I}_h(0, 1)$ at $m = 0$ where $A_0^{(1)} = 0$ and $x_0$ may lie outside $\operatorname{dom}(h)$, while $\mathcal{H}_m^{(N)} := A_m^{(N)}\,\mathcal{I}_h(m, m+1)$ for $m \ge 1$):
$$V_m^{(N)} - \alpha_m\bigl(F(x_{m+1}) - F_\star\bigr) - \frac{\beta_m}{2\mu}\|g_{m+1} + s_{m+1}\|^2$$
$$= \alpha_m\,\mathcal{I}_f(m, m+1) + (\alpha_m - A_m^{(N)})\,\mathcal{I}_f(\star, m) + \mathcal{H}_m^{(N)} + (\alpha_m - A_m^{(N)})\,\mathcal{I}_h(\star, m+1)$$
$$+ \frac{(1 - L\gamma)(1 - \rho^N)}{2\rho^{N+1}(L-\mu)}\|u - v\|^2 + \frac{\gamma(1 - \rho^N)}{2\rho^N}\left\|s_{m+1} + v - \frac{\mu \rho^{m+1}}{1 - \rho^{m+1}}(x_m - x_\star)\right\|^2 + \frac{\mu\gamma(1 - \rho^N)}{2\rho^N(1 - \rho^{m+1})(L-\mu)}\|v\|^2. \tag{13}$$
Since $0 < L\gamma \le 1$, every term on the right-hand side is manifestly nonnegative (and at $\gamma = 1/L$ the first square vanishes identically, leaving a **rank-2** sum of two squares!). Therefore
$$V_m^{(N)} \ge \alpha_m\bigl(F(x_{m+1}) - F_\star\bigr) + \frac{\beta_m}{2\mu}\|r_{m+1}\|^2. \tag{14}$$

*Proof.* Function-value balance is immediate: $\alpha_m(f_m - f_{m+1}) + (\alpha_m - A_m^{(N)})(f_\star - f_m) = A_m^{(N)}(f_m - f_\star) - \alpha_m(f_{m+1} - f_\star)$, and identically for $h$. Direct symbolic expansion of the quadratic residual in $(u, v, x_m - x_\star, s_{m+1})$ equals the three displayed squares identically (verified to exact zero residual in `verify.py`). $\square$

### Completion of Proof of Theorem 3 (Odd $N = 2m + 1$)
- **If $m = 0$ ($N = 1$):** $V_0^{(1)} = \frac{\mu}{2}\|x_0 - x_\star\|^2$, $\alpha_0 = \rho^{-1} - 1 > 0$, $\beta_0 = (\rho^{-1}-1)^2$. Since $F(x_1) - F_\star \ge 0$, Lemma 3.1 immediately yields $\frac{\mu}{2}\|x_0 - x_\star\|^2 \ge \frac{(\rho^{-1}-1)^2}{2\mu}\|r_1\|^2$, i.e. $\|r_1\|^2 \le \frac{\mu^2 \|x_0 - x_\star\|^2}{(\rho^{-1}-1)^2}$.
- **If $m \ge 1$:**
  1. For each $k = 0, 1, \dots, m-1$, we have $2k + 2 \le 2m < 2m + 1 = N$, so Lemma 2.1 with $M = N$ gives $V_m^{(N)} \le V_{m-1}^{(N)} \le \dots \le V_0^{(N)} = \frac{\mu}{2}\|x_0 - x_\star\|^2$.
  2. Applying Lemma 3.1 at step $m \to m+1$ gives $\frac{\mu}{2}\|x_0 - x_\star\|^2 \ge \alpha_m(F(x_{m+1}) - F_\star) + \frac{\beta_m}{2\mu}\|r_{m+1}\|^2$.
  3. On the remaining $m$ steps ($x_{m+1} \to x_{2m+1} = x_N$), Theorem 1 gives $F(x_{m+1}) - F_\star \ge \frac{\rho^{-2m} - 1}{2\mu}\|r_N\|^2$, and $m$ applications of Lemma 1.2 give $\|r_{m+1}\|^2 \ge \rho^{-2m}\|r_N\|^2$.
  4. Combining these with the exact algebraic identity
     $$\alpha_m(\rho^{-2m} - 1) + \beta_m \rho^{-2m} = (\rho^{-N} - 1)\left(\rho^{-2m} - 1 + \frac{1-\rho}{\rho}\rho^{-2m}\right) = (\rho^{-N} - 1)(\rho^{-(2m+1)} - 1) = (\rho^{-N} - 1)^2$$
     yields $\frac{\mu}{2}\|x_0 - x_\star\|^2 \ge \frac{(\rho^{-N}-1)^2}{2\mu}\|r_N\|^2$, which is Conjecture (C2). $\square$

---

## 7. Proof of Theorem 4 (Exact Boundary Regimes: $\mu = L$ and Direct $\mu = 0$)

### Theorem 4(a): Isotropic Quadratic Boundary ($\mu = L$)
If $f \in \mathcal{F}_{L, L}(\mathbb{R}^d)$, then $f(x) - \frac{L}{2}\|x\|^2$ is both convex and concave on $\mathbb{R}^d$, hence affine; under Lemma 0, $f(x) = \frac{L}{2}\|x\|^2$, $g_k = L x_k$, and $x_{k+1} = (1 - L\gamma) x_k - \gamma s_{k+1} = \rho x_k - \gamma s_{k+1}$ with $\rho = 1 - L\gamma$.
- **If $\gamma = 1/L$:** $\rho = 0$ and $x_1 = \operatorname{prox}_{h/L}(0) = 0 = x_\star$ in one step, so $F(x_N) - F_\star = 0$ and $\|r_N\|^2 = 0$ for all $N \ge 1$ (matching the $\rho \to 0^+$ zero limit of the bounds (C1)–(C3) directly, without invoking the $\mu\gamma < 1$ witness family of Theorem 5).
- **If $0 < \gamma < 1/L$ ($\rho \in (0, 1)$):** Setting $u = v = 0$ eliminates all $f$-interpolation denominators $1/(L-\mu)$, and direct algebraic expansion gives exact zero-residual identities using only $h$-convexity:
  1. **One-step `F0FN2G`:** $\tau_1(F(x_k) - F(x_{k+1})) - \|L x_{k+1} + s_{k+1}\|^2 = \tau_1\,\mathcal{I}_h(k, k+1) \ge 0$ (exact zero slack!).
  2. **One-step contraction:** $\rho^2\|r_k\|^2 - \|r_{k+1}\|^2 = \frac{2\rho^2}{\gamma}(\mathcal{I}_h(k, k+1) + \mathcal{I}_h(k+1, k)) + \rho^2\|s_k - s_{k+1}\|^2 \ge 0$.
  3. **One-step Lyapunov ($M \ge 2k+2$):** (using $\mathcal{H}_0^{(M)} := 0$ at $k = 0$ so $\mathcal{I}_h(0, 1)$ is omitted when $x_0 \notin \operatorname{dom}(h)$, and $\mathcal{H}_k^{(M)} := A_k^{(M)}\mathcal{I}_h(k, k+1)$ for $k \ge 1$)
     $$V_k^{(M)} - V_{k+1}^{(M)} = \mathcal{H}_k^{(M)} + (A_{k+1}^{(M)} - A_k^{(M)})\mathcal{I}_h(\star, k+1) + \frac{(1 - r_M)\,\Phi(a, w, r)}{2\gamma(r_k - r_M)^2(r r_k - r_M)^2}\bigl\|\gamma(r_k - r_M)s_{k+1} - (1-r)r_M x_k\bigr\|^2 \ge 0,$$
     where $a = r_k$, $w = r_M/(r^2 r_k^2) \in (0, 1]$, and $\Phi(a, w, r) = (1-w)\bigl[(1-ar) + r(1-a)\bigr] + w(1+r)(1-ar)^2 > 0$.
  4. **One-step odd-$N$ middle bridge ($N = 2m+1$):** (with $\mathcal{H}_0^{(1)} := 0$ at $m = 0$ and $\mathcal{H}_m^{(N)} := A_m^{(N)}\mathcal{I}_h(m, m+1)$ for $m \ge 1$)
     $$V_m^{(N)} - \alpha_m(F(x_{m+1}) - F_\star) - \frac{\beta_m}{2L}\|r_{m+1}\|^2 = \mathcal{H}_m^{(N)} + (\alpha_m - A_m^{(N)})\mathcal{I}_h(\star, m+1) + \frac{1 - r^N}{2\gamma r^N(1 - r^{m+1})^2}\bigl\|\gamma(1 - r^{m+1})s_{m+1} - r^{m+1}(1-r) x_m\bigr\|^2 \ge 0.$$
  Assembling these identically to Theorems 1–3 proves (C1)–(C3) for $\mu = L$ and all $0 < \gamma < 1/L$. $\square$

### Theorem 4(b): Direct Non-Strongly Convex Certificates ($\mu = 0$, THG 2018 Table 3)
Let $f \in \mathcal{F}_{0, L}(\mathbb{R}^d)$ and $h \in \mathcal{F}_{0, \infty}(\mathbb{R}^d)$, so $\mathcal{I}_f(i, j) = f(x_i) - f(x_j) - \langle g_j, x_i - x_j \rangle - \frac{1}{2L}\|g_i - g_j\|^2 \ge 0$. For all $N \ge 1$:
1. **(Table 3 cell (3,2), Star-Free, for ALL $0 < \gamma \le \frac{3}{2L}$ and $x_0 \in \operatorname{dom}(h)$):** *(Already covered by Abbaszadehpeivasti, de Klerk, and Zamani, JOTA 2023, Cor. 3.1(i) for short steps and Rotaru, Patrinos, and Glineur, AISTATS 2025, `arXiv:2503.04486v1`, Thm. 1 / Table 1 / Table 2 merged regime $p_{1,5}$ through $3/(2L)$; proved directly here for completeness and for use in part (3).)*
   $$\|\nabla f(x_N) + s_N\|^2 \le \frac{F(x_0) - F(x_N)}{\gamma N} \le \frac{F(x_0) - F_\star}{\gamma N}.$$
   *Direct Proof:* Combine the exact one-step decrease identity
   $$\frac{1}{\gamma}\bigl(F(x_k) - F(x_{k+1})\bigr) - \|r_{k+1}\|^2 = \frac{2}{\gamma}\mathcal{I}_f(k, k+1) + \frac{1}{\gamma}\mathcal{I}_f(k+1, k) + \frac{1}{\gamma}\mathcal{I}_h(k, k+1) + \frac{3 - 2L\gamma}{2L\gamma}\|g_k - g_{k+1}\|^2 \ge 0$$
   with the exact one-step monotonicity identity (valid for all $0 < \gamma \le 2/L$)
   $$\|r_k\|^2 - \|r_{k+1}\|^2 = \frac{2}{\gamma}\bigl(\mathcal{I}_f(k, k+1) + \mathcal{I}_f(k+1, k) + \mathcal{I}_h(k, k+1) + \mathcal{I}_h(k+1, k)\bigr) + \|s_k - s_{k+1}\|^2 + \frac{2 - L\gamma}{L\gamma}\|g_k - g_{k+1}\|^2 \ge 0,$$
   giving $F(x_0) - F(x_N) \ge \gamma \sum_{k=0}^{N-1} \|r_{k+1}\|^2 \ge \gamma N \|r_N\|^2$.
2. **(Table 3 cell (2,1), for ALL $0 < \gamma \le 1/L$ and arbitrary $x_0 \in \mathbb{R}^d$):** *(Previously proved for projected GD at $\gamma = 1/L$ by Drori 2014, for composite PGM at $\gamma = 1/L$ by Teboulle and Vaisbourd 2023 Thm. 7, and for composite PGM through $\gamma \le 3/(2L)$ by Condat and Richtárik, Nov. 2026, `arXiv:2611.32428v1`, Thm. 1.2 & Cor. 4.1; our cross-term-free specialization on $0 < \gamma \le 1/L$ supplies the $M = N$ potential needed for odd $N$ in part (3).)*
   $$F(x_N) - F_\star \le \frac{\|x_0 - x_\star\|^2}{4\gamma N}.$$
   *Direct Proof:* For any integer $M \ge 2$ and $0 \le k \le \lfloor M/2 \rfloor - 1$, define directly at $k = 0$ (avoiding any formal $0 \cdot (+\infty)$ term when $x_0 \notin \operatorname{dom}(h)$) and for $k \ge 1$:
   $$v_0^{(M)} := \frac{1}{2\gamma M}\|x_0 - x_\star\|^2, \qquad v_k^{(M)} := \frac{k}{M-k}\bigl(F(x_k) - F_\star\bigr) + \frac{M - 2k}{2\gamma(M-k)^2}\|x_k - x_\star\|^2 \quad (k \ge 1).$$
   Using the five forward-only multipliers $\lambda_1 = \frac{k+1}{M-k}, \lambda_2 = \frac{1}{M-k}, \lambda_3 = \frac{k+1}{(M-k)(M-k-1)}, \lambda_h^{(0)} = \frac{k}{M-k}$ (omitting $\mathcal{I}_h(0, 1)$ at $k = 0$ where $\lambda_h^{(0)} = 0$), $\lambda_h^{(\star)} = \frac{M}{(M-k)(M-k-1)}$, the quadratic slack matrix in $(g_{k+1}, s_{k+1}, g_k, x_k)$ has exact rank-3 $LDL^T$ pivots
   $$D_0^{(0)} = \frac{k+1}{2L(M-k-1)} > 0, \qquad D_1^{(0)} = \frac{\gamma\,\mathcal{P}_1(k, d, e)}{2(M-k-1)^2} > 0, \qquad D_2^{(0)} = \frac{\mathcal{P}_2(k, d, e)}{2L(M-k)^2\,\mathcal{P}_1(k, d, e)} > 0,$$
   where $d := M - 2k - 2 \ge 0$, $e := 1 - L\gamma \ge 0$, and
   $$\mathcal{P}_1(k, d, e) = d e k + d e + d k + e k^2 + 2 e k + e + k^2 + 2k + 1 \ge 1,$$
   $$\mathcal{P}_2(k, d, e) = d^2 e k + d^2 e + d^2 k + 3 d e k^2 + 7 d e k + 4 d e + 3 d k^2 + 5 d k + d + 2 e k^3 + 8 e k^2 + 10 e k + 4 e + 2 k^3 + 6 k^2 + 6 k + 2 \ge 2.$$
   Setting $M = 2N$ and telescoping $v_N^{(2N)} = F(x_N) - F_\star \le v_0^{(2N)} = \frac{\|x_0 - x_\star\|^2}{4\gamma N}$ completes the proof.
3. **(Table 3 cell (3,1), for ALL $0 < \gamma \le 1/L$ and arbitrary $x_0 \in \mathbb{R}^d$ — Novel at Odd Horizons $N = 2m+1$):**
   $$\|\nabla f(x_N) + s_N\|^2 \le \frac{\|x_0 - x_\star\|^2}{\gamma^2 N^2}.$$
   *Direct Proof:* For even $N = 2m$, compose parts (2) and (1) on $m$ and $m$ steps (which also follows by combining Condat–Richtárik 2026 Thm. 1.2 & Cor. 4.1 with Rotaru–Patrinos–Glineur 2025): $\|r_{2m}\|^2 \le \frac{F(x_m)-F_\star}{\gamma m} \le \frac{\|x_0-x_\star\|^2}{4\gamma^2 m^2} = \frac{\|x_0-x_\star\|^2}{\gamma^2 N^2}$. For **odd $N = 2m + 1$** ($m \ge 0$), apply $m$ steps of the $M = N$ Lyapunov potential ($v_m^{(N)} \le v_0^{(N)} = \frac{\|x_0 - x_\star\|^2}{2\gamma N}$), followed by the exact 3-square middle bridge at step $m \to m+1$ (with $\tilde{\mathcal{H}}_0 := 0$ omitting $\mathcal{I}_h(0, 1)$ at $m = 0$, and $\tilde{\mathcal{H}}_m := \frac{m}{m+1}\mathcal{I}_h(m, m+1)$ for $m \ge 1$):
   $$v_m^{(N)} - \bigl(F(x_{m+1}) - F_\star\bigr) - \frac{\gamma}{2}\|r_{m+1}\|^2 = \mathcal{I}_f(m, m+1) + \frac{1}{m+1}\mathcal{I}_f(\star, m) + \tilde{\mathcal{H}}_m + \frac{1}{m+1}\mathcal{I}_h(\star, m+1)$$
   $$+ \frac{1 - L\gamma}{2L}\|g_{m+1} - g_m\|^2 + \frac{\gamma}{2}\left\|s_{m+1} + g_m - \frac{x_m - x_\star}{\gamma(m+1)}\right\|^2 + \frac{1}{2L(m+1)}\|g_m\|^2 \ge 0,$$
   and finally $F(x_{m+1}) - F_\star \ge \gamma m \|r_N\|^2$ and $\|r_{m+1}\|^2 \ge \|r_N\|^2$, giving $\frac{\|x_0-x_\star\|^2}{2\gamma N} \ge (\gamma m + \frac{\gamma}{2})\|r_N\|^2 = \frac{\gamma N}{2}\|r_N\|^2$, i.e. $\|r_N\|^2 \le \frac{\|x_0 - x_\star\|^2}{\gamma^2 N^2}$. $\square$

---

## 8. Proof of Theorem 5 (Exact Matching Lower Bounds)

Following Taylor, Hendrickx, and Glineur (2018, Appendix B), for any $N \ge 1$, any $0 \le \mu \le L$ ($L > 0$), any $\gamma > 0$ with $\mu\gamma < 1$ (so $\rho = 1 - \mu\gamma \in (0, 1]$), and any initial radius $R > 0$, consider the 1D composite family ($d = 1$) parameterized by a slope $c > 0$:
$$f_c(x) := \frac{\mu}{2}x^2 + c x \in \mathcal{F}_{\mu, L}(\mathbb{R}), \qquad h(x) := \iota_{[0, \infty)}(x) = \begin{cases} 0 & x \ge 0, \\ +\infty & x < 0, \end{cases} \in \mathcal{F}_{0, \infty}(\mathbb{R}),$$
with $x_0 := R > 0$. Since $f_c'(0) = c > 0$ and $\partial h(0) = (-\infty, 0]$, $s_\star = -c \in \partial h(0)$ certifies that $x_\star = 0$ is the unique minimizer with $F_\star = 0$ and $\|x_0 - x_\star\| = R$. Note that the objective-gap equality (C1) and the residual-norm equalities (C2)/(C3) are attained by **distinct** choices of the slope $c$ within this family; moreover, at the isotropic endpoint $\mu = L, \gamma = 1/L$ (where $\mu\gamma = 1$ and $\rho = 0$), PGM terminates in one step ($x_1 = x_\star, F(x_N) - F_\star = 0, r_N = 0$), matching the zero limit of the upper bounds separately from the $\mu\gamma < 1$ family below.

### Case $\mu > 0$ ($\rho = 1 - \mu\gamma \in (0, 1)$)
Whenever $c \le \frac{\mu R}{\rho^{-N} - 1}$, induction shows that $x_k := \frac{\rho^k(c + \mu R) - c}{\mu}$ satisfies $x_k > 0$ for all $k = 0, \dots, N-1$ and $x_N \ge 0$. At every step $k = 0, \dots, N-1$:
$$x_k - \gamma f_c'(x_k) = (1 - \mu\gamma) x_k - \gamma c = \rho x_k - \frac{1-\rho}{\mu} c = \frac{\rho^{k+1}(c + \mu R) - c}{\mu} = x_{k+1} \ge 0,$$
so $\operatorname{prox}_{\gamma h}(x_k - \gamma f_c'(x_k)) = \max(0, x_{k+1}) = x_{k+1}$ and $s_{k+1} = 0 \in \partial h(x_{k+1})$ (note $0 \in (-\infty, 0] = \partial h(0)$ even when $x_N = 0$!). Hence $r_N = f_c'(x_N) + s_N = \mu x_N + c = \rho^N(c + \mu R)$.

1. **Exact Equality in (C1) (`D2F`):** Choose $c = \frac{\mu R}{\rho^{-2N} - 1} \in \left(0, \frac{\mu R}{\rho^{-N} - 1}\right)$. Then $x_N = \frac{R}{\rho^{-N} + 1} > 0$, and
   $$F(x_N) - F_\star = \frac{\mu}{2}x_N^2 + c x_N = \frac{\mu R^2}{2}\left(\frac{1}{(\rho^{-N}+1)^2} + \frac{2}{(\rho^{-2N}-1)(\rho^{-N}+1)}\right) = \frac{\mu R^2}{2(\rho^{-2N} - 1)}.$$
2. **Exact Equality in (C2) (`D2G`) and (C3) (`F2G` and Star-Free `F0FN2G`):** Choose $c = \frac{\mu R}{\rho^{-N} - 1} > 0$. Then $x_N = 0$, $F(x_N) = F_\star = 0$, $s_N = 0$, $r_N = c = \frac{\mu R}{\rho^{-N} - 1}$, and $F(x_0) - F(x_N) = F(x_0) - F_\star = \frac{\mu}{2}R^2 + c R = \frac{\mu R^2}{2}\frac{\rho^{-N} + 1}{\rho^{-N} - 1}$. Hence simultaneously:
   $$\|r_N\|^2 = \frac{\mu^2 R^2}{(\rho^{-N} - 1)^2} \qquad \text{and} \qquad \frac{\|r_N\|^2}{F(x_0) - F(x_N)} = \frac{\|r_N\|^2}{F(x_0) - F_\star} = \frac{2\mu}{\rho^{-2N} - 1}.$$

### Case $\mu = 0$
For $f_c(x) = c x \in \mathcal{F}_{0, L}(\mathbb{R})$ and $h(x) = \iota_{[0, \infty)}(x)$ with $0 < c \le \frac{R}{\gamma N}$, we have $x_k = R - k\gamma c \ge 0$, $s_k = 0 \in \partial h(x_k)$, $r_N = c$, and $F(x_k) - F_\star = c(R - k\gamma c)$:
- Choosing $c = \frac{R}{2\gamma N}$ gives $F(x_N) - F_\star = \frac{R^2}{4\gamma N}$ (exact equality in Table 3 cell (2,1)).
- Choosing $c = \frac{R}{\gamma N}$ gives $x_N = 0$, $F(x_N) = F_\star = 0$, $\|r_N\|^2 = \frac{R^2}{\gamma^2 N^2}$, and $\frac{\|r_N\|^2}{F(x_0) - F(x_N)} = \frac{1}{\gamma N}$ (exact equality in Table 3 cells (3,1) and (3,2)). $\square$

---

## 9. Machine Verification

The companion script `verify.py` is 100% exact, zero-float, zero-`assert`, and `-O`-safe (`uv run --no-project --python 3.12 --with sympy python3 -I -O verify.py`). It verifies:
1. **Self-audit (AST):** Zero floating-point or complex literals, zero `assert` statements, zero numerical imports (`numpy`/`scipy`/`math`/`cvxpy`), and zero host paths in all deliverables.
2. **Universal symbolic proofs (SymPy, all $N \ge 1$):** Exact zero residuals for Lemma 1.1, Lemma 1.2, Proposition 1.3, Lemma 2.1 (exact $4 \times 4$ rank-3 $LDL^T$ plus strict positivity of all 24/55 integer polynomial terms in $(A, W, R)$ at $h = 1 + r(1-r)$ and 49 terms at $h = 1$), Lemma 3.1 (exact 3-square middle bridge and rank-2 collapse at $h = 1$), Theorem 4(a) ($\mu = L$), and Theorem 4(b) (direct $\mu = 0$ certificates with all-positive integer polynomials $\mathcal{P}_1, \mathcal{P}_2$).
3. **Full global multi-step exact rational `Fraction` PEP Gram-matrix $LDL^T$ certification:** For $N = 1, \dots, 10$ across rational $(\mu, L, \gamma)$ grids (covering $\gamma = 1/L$, $\gamma < 1/L$, extended $\gamma \in (1/L, \gamma_{\mathrm{D2F}}]$ and $\gamma \in (1/L, \gamma_{\mathrm{crit}}]$, and $\mu = 0$), assembles the full $(2N+2) \times (2N+2)$ global PEP Gram slack matrix directly from the nonnegative dual multipliers, verifies exact function-value balance, exact multiplier nonnegativity, exact rational $LDL^T$ factorization $L D L^T = S_{\mathrm{global}}$ with every pivot $D_i \ge 0$.
4. **Exact rational lower-bound witness verification:** Verifies all $O(N^2)$ pairwise interpolation inequalities $\mathcal{I}_f(i, j) \ge 0$ and $\mathcal{I}_h(i, j) \ge 0$ and exact equality with all three upper-bound constants (plus the Proposition 1.3 counterexample for $\gamma > \gamma_{\mathrm{crit}}(\mu, L)$).
