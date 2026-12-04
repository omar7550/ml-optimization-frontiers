# Exact Worst-Case Convergence Rates, Attainment Locus, and Structural Tightness of the Fast Extragradient (FEG) Method

## 1. Problem Statement and Primary Source

We address the open exactness question posed by **Sucheol Lee and Donghwan Kim**, *"Fast Extra Gradient Methods for Smooth Structured Nonconvex-Nonconcave Minimax Problems"*, Advances in Neural Information Processing Systems 34 (**NeurIPS 2021**), pp. 22588–22600 (arXiv:2106.02326v3, Section 4, Algorithm 1, Theorem 4.1, equation (3), and Example 2).

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$, and let $F : \mathcal{H} \to \mathcal{H}$ be a single-valued operator satisfying:

1. **$L$-Lipschitz continuity** ($L \in (0, \infty)$):
   $$\|F x - F y\| \le L \|x - y\| \qquad \forall x, y \in \mathcal{H}.$$
2. **$\rho$-comonotonicity** ($\rho \in (-\frac{1}{2L}, \infty)$):
   $$\langle F x - F y, x - y \rangle \ge \rho \|F x - F y\|^2 \qquad \forall x, y \in \mathcal{H}.$$

Denote this operator class by $\mathcal{F}_{L,\rho}(\mathcal{H})$, and assume the zero set $Z_*(F) := \{z_* \in \mathcal{H} : F z_* = 0\}$ is nonempty. Note the three classical regimes unified by $\rho$:
- **Negative comonotonicity (cohypomonotonicity):** $-\frac{1}{2L} < \rho < 0$, capturing structured nonconvex-nonconcave minimax problems.
- **Monotonicity:** $\rho = 0$, capturing smooth convex-concave minimax problems and monotone variational inequalities.
- **Cocoercivity:** $\rho > 0$. In particular, when $\rho \ge \frac{1}{L}$, Cauchy–Schwarz yields $\rho \|Fx - Fy\|^2 \le \|Fx - Fy\|\|x - y\|$, so $\|Fx - Fy\| \le \frac{1}{\rho}\|x - y\| \le L\|x - y\|$ automatically; hence $\mathcal{F}_{L,\rho}(\mathcal{H})$ coincides with the exact class $\mathcal{C}_\rho(\mathcal{H})$ of $\rho$-cocoercive operators.

Given $z_0 \in \mathcal{H}$, $L \in (0, \infty)$, and $\rho \in (-\frac{1}{2L}, \infty)$, **Algorithm 1 (Fast Extragradient, FEG)** of Lee and Kim (2021) generates $\{z_k\}_{k \ge 0}$ and $\{z_{k+1/2}\}_{k \ge 0}$ via
$$
\begin{aligned}
z_{k+1/2} &= z_k + \frac{1}{k+1}(z_0 - z_k) - \left(1 - \frac{1}{k+1}\right)\!\left(\frac{1}{L} + 2\rho\right) F z_k, \\
z_{k+1}   &= z_k + \frac{1}{k+1}(z_0 - z_k) - \frac{1}{L} F z_{k+1/2} - \left(1 - \frac{1}{k+1}\right) 2\rho\, F z_k,
\end{aligned}
\qquad k = 0, 1, \dots
\tag{FEG}
$$
Notice that for $k = 0$, the half-step satisfies $z_{1/2} = z_0$, and the first full step is $z_1 = z_0 - \frac{1}{L} F z_0$.

**Theorem 4.1 / equation (3) of Lee and Kim (NeurIPS 2021, p. 22592)** establishes that for every $F \in \mathcal{F}_{L,\rho}(\mathcal{H})$ with $\rho > -\frac{1}{2L}$, every $z_* \in Z_*(F)$, and every integer $K \ge 1$,
$$\|F z_K\|^2 \le \operatorname{LK}_K(L, \rho)\, \|z_0 - z_*\|^2, \qquad \operatorname{LK}_K(L, \rho) := \frac{4}{\left(\frac{1}{L} + 2\rho\right)^2 K^2}. \tag{LK}$$
Immediately following Theorem 4.1 (and before Example 2), Lee and Kim state verbatim:
> *"The following example shows that the bound (3) of the FEG is exact for $\rho = 0$ and $k = 4l + 2$. The bound (3) is not known to be exact in general, and we leave finding the exact bound as future work."*

Define the true exact worst-case squared operator-norm constant over $\mathcal{F}_{L,\rho}(\mathcal{H})$:
$$\tau_K^*(L, \rho; \mathcal{H}) := \sup\left\{ \frac{\|F z_K\|^2}{\|z_0 - z_*\|^2} \;:\; F \in \mathcal{F}_{L,\rho}(\mathcal{H}),\; z_* \in Z_*(F),\; z_0 \in \mathcal{H} \setminus \{z_*\} \right\}.$$

---

## 2. Summary of Main Results

We establish exact worst-case rates of Lee and Kim's FEG method on the full cocoercive regime ($\rho \ge \frac{1}{L}$, all $K \ge 1$) and at $K = 1$ (all $\rho > -\frac{1}{2L}$), derive an exact 2D quadratic spectral formula yielding sufficient attainment parameters whose union over $K$ is dense in $(-\frac{1}{2L}, \frac{1}{L})$, prove strict looseness near both endpoints $-\frac{1}{2L}^+$ and $\frac{1}{L}^-$ for every $K \ge 1$, and determine the exact optimal value and jump discontinuity of the $2K$-pair relaxation across all $(K, \rho)$ (while leaving the $K \ge 2$ interior of $(-\frac{1}{2L}, \frac{1}{L})$ outside these proved regimes explicitly open):

1. **Theorem 1 (Exact Worst-Case Rate for All $\rho \ge \frac{1}{L}$ and All $K \ge 1$):**
   For every $L > 0$, every $\rho \ge \frac{1}{L}$, every $K \ge 1$, and every real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 1$,
   $$\tau_K^*(L, \rho; \mathcal{H}) = \frac{4}{\left(\left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}\right)^2}.$$
   In particular, at the standard cocoercive boundary $\rho = \frac{1}{L}$, the exact rate is $\frac{4 L^2}{(3K + 1)^2}$ (strictly improving Lee–Kim's $\frac{4 L^2}{9 K^2}$ for every $K \ge 1$). The upper bound follows from an exact closed-form telescoping Lyapunov potential $\Psi_k = V_k + \frac{k}{2L}\|F z_k\|^2$ using only $2K$ pairwise $\rho$-cocoercivity inequalities (zero Lipschitz inequalities needed), yielding an explicit sum-of-squares identity. The lower bound is attained with exact equality in dimension $d = 1$ by the gradient of an explicit $\frac{1}{\rho}$-smooth (hence $L$-smooth) convex Huber function. Thus Lee–Kim's bound (3) is **strictly loose** for every $\rho \ge \frac{1}{L}$ and every $K \ge 1$.

2. **Theorem 2 (Complete Exact One-Step Characterization for All $\rho > -\frac{1}{2L}$ and Sharp $d = 1$ vs. $d \ge 2$ Separation):**
   For every $L > 0$ and every $\rho > -\frac{1}{2L}$, in any real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$,
   $$\tau_1^*(L, \rho; \mathcal{H}) = \begin{cases}
   2 L^2(1 - L\rho), & -\dfrac{1}{2L} < \rho \le \dfrac{3}{4L}, \\[8pt]
   \dfrac{L^2}{4(2 L\rho - 1)}, & \dfrac{3}{4L} \le \rho \le \dfrac{1}{L}, \\[8pt]
   \dfrac{1}{\left(\frac{1}{L} + \rho\right)^2}, & \rho \ge \dfrac{1}{L}.
   \end{cases}$$
   Each piece is certified by an explicit sum-of-squares dual identity (zero square remainder on $(-\frac{1}{2L}, \frac{3}{4L}]$, rank-1 on $[\frac{3}{4L}, \frac{1}{L}]$, and a sum of two squares on $(\frac{1}{L}, \infty)$) and attained with exact equality by a 2D quadratic saddle-gradient operator $f(x, y) = \frac{a}{2}(x^2 - y^2) + b x y$ (for $-\frac{1}{2L} < \rho \le \frac{1}{L}$) or a 1D convex Huber gradient (for $\rho \ge \frac{1}{L}$). Consequently, at $K = 1$, Lee–Kim's bound (3) is exact **if and only if** $\rho = \frac{1}{2L}$; for every other $\rho > -\frac{1}{2L}$ it is strictly loose, and as $\rho \to -\frac{1}{2L}^+$ Lee–Kim's bound diverges to $+\infty$ while $\tau_1^*(L, \rho; \mathcal{H}) \to 3 L^2$. Moreover, for $\dim \mathcal{H} = 1$, every $F \in \mathcal{F}_{L,\rho}(\mathbb{R})$ with $\rho > -\frac{1}{L}$ is automatically $\max(\frac{1}{L}, \rho)$-cocoercive, so $\tau_1^*(L, \rho; \mathbb{R}) = \frac{L^2}{4}$ for all $\rho \in (-\frac{1}{2L}, \frac{1}{L}]$, strictly below $\tau_1^*(L, \rho; \mathbb{R}^2)$ whenever $\rho < \frac{1}{L}$.

3. **Theorem 3 (Exact 2D Quadratic Minimax Spectral Formula and Dense Attainment Locus on $(-\frac{1}{2L}, \frac{1}{L})$):**
   For every $L > 0$, every $\rho \in (-\frac{1}{2L}, \frac{1}{L})$, and $c := L\rho \in (-\frac{1}{2}, 1)$, $s := \sqrt{1 - c^2} > 0$, $\theta := \arccos(c) \in (0, \frac{2\pi}{3})$, the 2D quadratic objective (introduced in Lee and Kim, Section 4.4)
   $$f_{L,\rho}(x, y) := \frac{L c}{2}(x^2 - y^2) + L s x y$$
   has saddle-gradient operator $F(x, y) = (\nabla_x f, -\nabla_y f) \in \mathcal{F}_{L,\rho}(\mathbb{R}^2)$ with unique saddle-gradient zero $Z_*(F) = \{(0, 0)\}$ (a saddle point when $\rho \ge 0$, and a stationary saddle-gradient zero when $\rho < 0$, where $\max_y f_{L,\rho}(x, y) = +\infty$). Identifying $(x, y) \leftrightarrow z = x + i y \in \mathbb{C}$, FEG starting from any $z_0 \in \mathbb{C}$ satisfies the exact closed-form identity
   $$F z_K = \frac{1 - e^{-3i K \theta}}{\left(\frac{1}{L} + 2\rho\right) K} z_0, \qquad \|F z_K\|^2 = \frac{4 \sin^2\!\left(\frac{3 K \theta}{2}\right)}{\left(\frac{1}{L} + 2\rho\right)^2 K^2} \|z_0\|^2 \qquad \forall K \ge 1.$$
   Therefore, Lee–Kim's bound (3) is **exact** (attained by $f_{L,\rho}$ in $\dim \mathcal{H} \ge 2$) for every pair $(K, \rho)$ satisfying
   $$\theta = \frac{(2m + 1)\pi}{3K}, \qquad m \in \{0, 1, \dots, K - 1\}, \qquad \text{i.e., } \rho = \frac{1}{L}\cos\!\left(\frac{(2m + 1)\pi}{3K}\right).$$
   In particular:
   - For every fixed $K \ge 1$, there are at least $K$ distinct exact values of $\rho \in (-\frac{1}{2L}, \frac{1}{L})$ where (3) is exact.
   - At $\rho = 0$ ($\theta = \frac{\pi}{2}$), this recovers Example 2 of Lee and Kim ($K = 4\ell + 2$, $\ell \ge 0$).
   - At $\rho = \frac{1}{2L}$ ($\theta = \frac{\pi}{3}$), (3) is exact for **every odd $K \ge 1$**.
   - At $\rho = \frac{\sqrt{3}}{2L}$ ($\theta = \frac{\pi}{6}$), (3) is exact for every $K = 4\ell + 2$.
   - The union over all $K \ge 1$ of exact attainment values $\rho \in (-\frac{1}{2L}, \frac{1}{L})$ is **dense** in $(-\frac{1}{2L}, \frac{1}{L})$.

4. **Theorem 4 (Universal Endpoint Strict Non-Tightness for Every $K \ge 1$ and Sharp Structural Discontinuity of the $2K$-Pair Potential Template at $\rho = \frac{1}{L}$):**
   - **(a) Negative-comonotonicity endpoint ($\rho \to -\frac{1}{2L}^+$):** For every $K \ge 1$ and every $\rho \in (-\frac{1}{2L}, 0]$, every trajectory of FEG on $\mathcal{F}_{L,\rho}(\mathcal{H})$ satisfies the uniform finite bound
     $$\|F z_K\|^2 \le 4 \cdot 9^{K-1} L^2 \|z_0 - z_*\|^2.$$
     Hence Lee–Kim's bound (3) is **strictly loose** for every $\rho \in \left(-\frac{1}{2L},\; -\frac{1}{2L} + \frac{1}{2 L K 3^{K-1}}\right)$, with worst-case-to-bound ratio tending to $0$ as $\rho \to -\frac{1}{2L}^+$.
   - **(b) Cocoercive-threshold endpoint ($\rho \to \frac{1}{L}^-$):** For every $K \ge 1$ and every $\rho \in \left(\frac{1}{L} - \varepsilon_K,\; \frac{1}{L}\right]$ with $\varepsilon_K := \frac{1}{54 L K^3 4^K}$,
     $$\|F z_K\|^2 \le \left(\frac{4}{D_K^2} + \frac{24 L^2 K 4^K \left(\frac{1}{L} - \rho\right)}{D_K}\right) \|z_0 - z_*\|^2, \qquad \frac{4}{D_K^2} + \frac{24 L^2 K 4^K \left(\frac{1}{L} - \rho\right)}{D_K} < \operatorname{LK}_K(L, \rho),$$
     where $D_K := (\frac{1}{L} + 2\rho) K + \frac{1}{L}$ (so $\|F z_K\|^2 < \operatorname{LK}_K(L, \rho)\|z_0 - z_*\|^2$ strictly whenever $z_0 \ne z_*$). Thus Lee–Kim's bound (3) is strictly loose on an explicit open neighborhood to the left of $\frac{1}{L}$ for every $K \ge 1$.
   - **(c) Structural discontinuity of the $2K$-pair Lyapunov template at $\rho = \frac{1}{L}$:** Consider the $2K$-pair PEP relaxation retaining only the pairs used by Lee–Kim's Theorem 4.1 and our Theorem 1—namely $(z_*, z_K)$, $(z_0, z_1)$, $(z_k, z_{k+1})$ ($1 \le k \le K-1$), and $(z_{k+1/2}, z_{k+1})$ ($1 \le k \le K-1$)—with both $L$-Lipschitz and $\rho$-comonotonicity inequalities enforced on every retained pair. For **every** $K \ge 1$ and **every** $\rho \in (-\frac{1}{2L}, \frac{1}{L})$, we construct an explicit real rank-2 Gram matrix $G \in \mathbb{Q}(L, \rho)^{(2K+1)\times(2K+1)}$ ($G \succeq 0$, with entries rational functions of $(L, \rho)$ and rational numbers whenever $L, \rho \in \mathbb{Q}$) feasible for all $2K$ pairs that attains $\|g_K\|^2 = \operatorname{LK}_K(L, \rho)\|z_0 - z_*\|^2$. Consequently, the optimal value of the $2K$-pair PEP relaxation exhibits a jump discontinuity at $\rho = \frac{1}{L}$:
     $$\tau_K^{(2K\text{-pair})}(L, \rho) = \begin{cases}
     \dfrac{4}{\left(\frac{1}{L} + 2\rho\right)^2 K^2}, & -\dfrac{1}{2L} < \rho < \dfrac{1}{L}, \\[8pt]
     \dfrac{4}{\left(\left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}\right)^2}, & \rho \ge \dfrac{1}{L}.
     \end{cases}$$
     This explains precisely why no Lyapunov proof restricted to consecutive/anchor pairs can improve Lee–Kim's bound for any $\rho < \frac{1}{L}$ (even at $K = 1$ or near $-\frac{1}{2L}^+$ and $\frac{1}{L}^-$), whereas for $\rho \ge \frac{1}{L}$ the exact same $2K$ pairs are already tight.

### Honest Scope and Open Complement

Our results settle the exact worst-case bound of FEG for all $\rho \ge \frac{1}{L}$ ($K \ge 1$) and for all $\rho > -\frac{1}{2L}$ at $K = 1$, establish a closed-form 2D spectral formula yielding sufficient exact attainment parameters $\rho = \frac{1}{L}\cos(\frac{(2m+1)\pi}{3K})$ whose union over $K$ is dense in $(-\frac{1}{2L}, \frac{1}{L})$, prove endpoint strict looseness on open neighborhoods of both $-\frac{1}{2L}^+$ and $\frac{1}{L}^-$ for every $K \ge 1$, and determine the exact optimal value of the $2K$-pair relaxation for all $(K, \rho)$. Define $\phi(L\rho) := \min(3\theta, 2\pi - 3\theta)$ where $\theta = \arccos(L\rho) \in (0, \frac{2\pi}{3})$. What remains open for $K \ge 2$ and $\rho \in (-\frac{1}{2L}, \frac{1}{L})$ outside our proved regimes is:
1. A closed-form characterization of $\tau_K^*(L, \rho; \mathcal{H})$ throughout the sub-critical interior $K \phi(L\rho) < \pi$ for $K \ge 2$.
2. Determining whether for super-critical pairs $(K, \rho)$ with $K \phi(L\rho) \ge \pi$ that do not lie on the 2D linear attainment locus (for example, $\rho = 0$ and $K = 3$), the pairwise PEP upper bound $\operatorname{LK}_K(L, \rho)$ is attained by a nonlinear global operator in $\mathcal{F}_{L,\rho}(\mathcal{H})$ or whether simultaneous $(\mathcal{M}_\rho^{\mathrm{co}} \cap \mathcal{L}_L)$-interpolation produces a genuine gap between the pairwise PEP relaxation and the true operator class (noting that Ryu, Taylor, Bergeling, and Giselsson, *SIAM J. Optim.* 30(3):2251–2271, 2020, Section 2.2, proved that pairwise $(\mathcal{M} \cap \mathcal{L}_L)$ inequalities are not in general sufficient for global operator interpolation on $\ge 3$ points).

---

## 3. Preliminaries and Scaling Reduction

**Lemma 0 (Exact Scaling and Translation Invariance).**
*For every $L > 0$, $\rho > -\frac{1}{2L}$, $K \ge 1$, and real Hilbert space $\mathcal{H}$,*
$$\tau_K^*(L, \rho; \mathcal{H}) = L^2\, \tau_K^*(1, L\rho; \mathcal{H}).$$
*Moreover, if $z_0 = z_* \in Z_*(F)$, then $z_{k+1/2} = z_k = z_*$ and $F z_k = 0$ for all $k \ge 0$.*

*Proof.* Given $F \in \mathcal{F}_{L,\rho}(\mathcal{H})$, $z_* \in Z_*(F)$, and $z_0 \in \mathcal{H}$, define $\tilde{F}(u) := \frac{1}{L} F(z_* + u)$ and $\tilde{\rho} := L\rho \in (-\frac{1}{2}, \infty)$. For all $u, v \in \mathcal{H}$,
$$\|\tilde{F}(u) - \tilde{F}(v)\| = \frac{1}{L}\|F(z_*+u) - F(z_*+v)\| \le \|u - v\|,$$
$$\langle \tilde{F}(u) - \tilde{F}(v), u - v \rangle = \frac{1}{L}\langle F(z_*+u) - F(z_*+v), u - v \rangle \ge \frac{\rho}{L}\|F(z_*+u) - F(z_*+v)\|^2 = \tilde{\rho}\|\tilde{F}(u) - \tilde{F}(v)\|^2,$$
and $\tilde{F}(0) = 0$. Setting $u_k := z_k - z_*$ and $u_{k+1/2} := z_{k+1/2} - z_*$, the FEG update (FEG) transforms identically into the unit-Lipschitz FEG update for $\tilde{F}$ with parameter $\tilde{\rho}$:
$$
\begin{aligned}
u_{k+1/2} &= u_k + \frac{1}{k+1}(u_0 - u_k) - \left(1 - \frac{1}{k+1}\right)(1 + 2\tilde{\rho}) \tilde{F} u_k, \\
u_{k+1}   &= u_k + \frac{1}{k+1}(u_0 - u_k) - \tilde{F} u_{k+1/2} - \left(1 - \frac{1}{k+1}\right) 2\tilde{\rho}\, \tilde{F} u_k,
\end{aligned}
$$
with $\|F z_K\|^2 / \|z_0 - z_*\|^2 = L^2 \|\tilde{F} u_K\|^2 / \|u_0\|^2$. This correspondence is a bijection between $\mathcal{F}_{L,\rho}(\mathcal{H})$ and $\mathcal{F}_{1,\tilde{\rho}}(\mathcal{H})$. Finally, if $z_0 = z_*$, then $u_0 = 0$ and $\tilde{F}(0) = 0$ imply $u_{k+1/2} = u_k = 0$ by induction on $k$. $\square$

Throughout the proofs below we write $g_k := F z_k$, $g_{k+1/2} := F z_{k+1/2}$, and define the pairwise residuals
$$C_\rho(x, y) := \langle F x - F y, x - y \rangle - \rho \|F x - F y\|^2 \ge 0, \qquad \mathcal{L}_L(x, y) := L^2 \|x - y\|^2 - \|F x - F y\|^2 \ge 0.$$
Notice from (FEG) three exact vector identities used repeatedly: for every $k \ge 0$,
$$z_{k+1} - z_{k+1/2} = \frac{k}{(k+1) L} g_k - \frac{1}{L} g_{k+1/2}, \tag{Id-1}$$
$$(k+1)(z_{k+1} - z_0) - k(z_k - z_0) = -\frac{k+1}{L} g_{k+1/2} - 2\rho k\, g_k, \tag{Id-2}$$
$$(k+1)(z_{k+1} - z_k) = -(z_k - z_0) - \frac{k+1}{L} g_{k+1/2} - 2\rho k\, g_k. \tag{Id-3}$$
Indeed, subtracting the first line of (FEG) from the second gives
$$z_{k+1} - z_{k+1/2} = -\frac{1}{L} g_{k+1/2} - \frac{k}{k+1}(2\rho) g_k + \frac{k}{k+1}\left(\frac{1}{L} + 2\rho\right) g_k = \frac{k}{(k+1) L} g_k - \frac{1}{L} g_{k+1/2},$$
confirming (Id-1) (including at $k = 0$, where $z_{1/2} = z_0$, $g_{1/2} = g_0$, and $z_1 - z_0 = -\frac{1}{L} g_0$). Rewriting the second line of (FEG) as $z_{k+1} - z_0 = \frac{k}{k+1}(z_k - z_0) - \frac{1}{L} g_{k+1/2} - \frac{2\rho k}{k+1} g_k$ and multiplying by $k + 1$ gives (Id-2), and subtracting $(k+1)(z_k - z_0)$ from (Id-2) yields (Id-3).

---

## 4. Proof of Theorem 1: Exact Worst-Case Bound for All $\rho \ge \frac{1}{L}$ and All $K \ge 1$

**Theorem 1.** *Let $L > 0$, $\rho \ge \frac{1}{L}$, $K \ge 1$, and let $\mathcal{H}$ be any real Hilbert space with $\dim \mathcal{H} \ge 1$. Set*
$$D_K := \left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}.$$
*1. (Exact Upper Bound and Sum-of-Squares Identity.) For every $F \in \mathcal{F}_{L,\rho}(\mathcal{H})$ (equivalently, every $\rho$-cocoercive operator $F$), every $z_* \in Z_*(F)$, and every $z_0 \in \mathcal{H}$, the FEG iterates satisfy the exact algebraic identity*
$$
\begin{aligned}
\frac{4}{D_K^2}\|z_0 - z_*\|^2 - \|F z_K\|^2
&= \frac{4}{D_K} C_\rho(z_*, z_K) + \frac{4}{K D_K} C_\rho(z_0, z_1) \\
&\quad + \frac{4}{K D_K} \sum_{k=1}^{K-1} \Big[ k(k+1)\, C_\rho(z_k, z_{k+1}) + (k+1)^2\, C_\rho(z_{k+1/2}, z_{k+1}) \Big] \\
&\quad + \left\| \frac{2}{D_K}(z_0 - z_*) - F z_K \right\|^2
  + \frac{2}{L K D_K} \sum_{k=1}^{K-1} k(k+1) \|F z_{k+1} - F z_k\|^2 \\
&\quad + \frac{4\left(\rho - \frac{1}{L}\right)}{K D_K}\left(\|F z_1 - F z_0\|^2 + \sum_{k=1}^{K-1} (k+1)^2 \|F z_{k+1} - F z_{k+1/2}\|^2\right).
\end{aligned}
\tag{SOS-1}
$$
*In particular, since every term on the right-hand side is nonnegative for $\rho \ge \frac{1}{L}$,*
$$\|F z_K\|^2 \le \frac{4}{\left(\left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}\right)^2} \|z_0 - z_*\|^2.$$

*2. (Matching 1D Smooth Convex Huber Witness.) For every $L > 0$, $\rho \ge \frac{1}{L}$, $K \ge 1$, and $R > 0$, define the $C^1$ convex Huber function $f : \mathbb{R} \to \mathbb{R}$ with $c := \frac{2 R}{D_K}$ by*
$$f(z) := \begin{cases}
\dfrac{1}{2\rho} z^2, & |z| \le \rho c, \\[6pt]
c |z| - \dfrac{\rho}{2} c^2, & |z| > \rho c.
\end{cases}$$
*Its gradient $F(z) = f'(z) = \operatorname{sign}(z)\min\!\left(\frac{|z|}{\rho}, c\right)$ is $\rho$-cocoercive and $\frac{1}{\rho}$-Lipschitz (hence $F \in \mathcal{F}_{L,\rho}(\mathbb{R})$) with $z_* = 0 \in Z_*(F)$. Embedding this 1D operator along any unit vector $e \in \mathcal{H}$ with $z_0 = R e$, FEG satisfies*
$$\|F z_K\|^2 = \frac{4}{D_K^2} \|z_0 - z_*\|^2 = \frac{4}{\left(\left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}\right)^2} \|z_0 - z_*\|^2.$$
*Hence $\tau_K^*(L, \rho; \mathcal{H}) = \frac{4}{D_K^2} < \operatorname{LK}_K(L, \rho)$ for every $\rho \ge \frac{1}{L}$ and every $K \ge 1$.*

### Proof of Theorem 1

**Step 1: Enhanced Lyapunov potential and exact telescoping identities.**
For every integer $k \ge 0$, define the enhanced potential
$$\Psi_k := \left(\frac{k^2}{2}\left(\frac{1}{L} + 2\rho\right) + \frac{k}{2}\left(\frac{1}{L} - 2\rho\right)\right) \|g_k\|^2 + k \langle g_k, z_k - z_0 \rangle,$$
so $\Psi_0 = 0$, and at $k = 1$,
$$\Psi_1 = \frac{1}{L}\|g_1\|^2 + \langle g_1, z_1 - z_0 \rangle.$$
Observe that $\Psi_k = V_k + \frac{k}{2L}\|g_k\|^2$, where $V_k = \left(\frac{k^2}{2}(\frac{1}{L}+2\rho) - k\rho\right)\|g_k\|^2 + k\langle g_k, z_k - z_0 \rangle$ is the potential of Lee and Kim (2021, Section 7.1).

*Base identity ($k = 0$).* Using $z_1 - z_0 = -\frac{1}{L} g_0$, we compute directly:
$$
\begin{aligned}
\Psi_1 + C_\rho(z_0, z_1) + \left(\rho - \frac{1}{L}\right)\|g_1 - g_0\|^2
&= \frac{1}{L}\|g_1\|^2 - \frac{1}{L}\langle g_1, g_0 \rangle + \langle g_0 - g_1, \frac{1}{L} g_0 \rangle - \rho\|g_0 - g_1\|^2 + \left(\rho - \frac{1}{L}\right)\|g_1 - g_0\|^2 \\
&= \frac{1}{L}\|g_1\|^2 - \frac{2}{L}\langle g_1, g_0 \rangle + \frac{1}{L}\|g_0\|^2 - \frac{1}{L}\|g_1 - g_0\|^2 = 0.
\end{aligned}
\tag{T-0}
$$

*Inductive step ($k \ge 1$).* We prove the exact identity
$$\Psi_{k+1} - \Psi_k + k(k+1)\, C_\rho(z_k, z_{k+1}) + (k+1)^2\, C_\rho(z_{k+1/2}, z_{k+1}) + (k+1)^2\!\left(\rho - \frac{1}{L}\right)\|g_{k+1} - g_{k+1/2}\|^2 + \frac{k(k+1)}{2L}\|g_{k+1} - g_k\|^2 = 0. \tag{T-$k$}$$
To verify (T-$k$) algebraically, first combine the two $(z_{k+1/2}, z_{k+1})$ terms using (Id-1), $z_{k+1} - z_{k+1/2} = \frac{k}{(k+1)L} g_k - \frac{1}{L} g_{k+1/2}$:
$$
\begin{aligned}
&(k+1)^2\, C_\rho(z_{k+1/2}, z_{k+1}) + (k+1)^2\!\left(\rho - \frac{1}{L}\right)\|g_{k+1} - g_{k+1/2}\|^2 \\
&\quad= (k+1)^2 \langle g_{k+1} - g_{k+1/2},\; z_{k+1} - z_{k+1/2} \rangle - \frac{(k+1)^2}{L}\|g_{k+1} - g_{k+1/2}\|^2 \\
&\quad= \frac{k+1}{L}\Big\langle g_{k+1} - g_{k+1/2},\; k g_k - (k+1) g_{k+1/2} - (k+1)(g_{k+1} - g_{k+1/2}) \Big\rangle \\
&\quad= \frac{k+1}{L}\Big\langle g_{k+1} - g_{k+1/2},\; k g_k - (k+1) g_{k+1} \Big\rangle \\
&\quad= \frac{k(k+1)}{L}\langle g_{k+1}, g_k \rangle - \frac{(k+1)^2}{L}\|g_{k+1}\|^2 - \frac{k(k+1)}{L}\langle g_{k+1/2}, g_k \rangle + \frac{(k+1)^2}{L}\langle g_{k+1/2}, g_{k+1} \rangle.
\end{aligned}
\tag{A}
$$
Notice that $\|g_{k+1/2}\|^2$ cancels identically! Next, expand $k(k+1)\, C_\rho(z_k, z_{k+1})$ using (Id-3), $(k+1)(z_{k+1} - z_k) = -(z_k - z_0) - \frac{k+1}{L} g_{k+1/2} - 2\rho k\, g_k$:
$$
\begin{aligned}
k(k+1)\, C_\rho(z_k, z_{k+1})
&= -k\langle g_{k+1} - g_k, z_k - z_0 \rangle - \frac{k(k+1)}{L}\langle g_{k+1} - g_k, g_{k+1/2} \rangle \\
&\quad - 2\rho k^2 \langle g_{k+1} - g_k, g_k \rangle - \rho k(k+1)\|g_{k+1} - g_k\|^2.
\end{aligned}
\tag{B}
$$
Now compute the inner-product difference in $\Psi_{k+1} - \Psi_k$ using (Id-2), $(k+1)(z_{k+1} - z_0) = k(z_k - z_0) - \frac{k+1}{L} g_{k+1/2} - 2\rho k\, g_k$:
$$
\begin{aligned}
&(k+1)\langle g_{k+1}, z_{k+1} - z_0 \rangle - k\langle g_k, z_k - z_0 \rangle \\
&\quad= k\langle g_{k+1} - g_k, z_k - z_0 \rangle - \frac{k+1}{L}\langle g_{k+1}, g_{k+1/2} \rangle - 2\rho k \langle g_{k+1}, g_k \rangle.
\end{aligned}
\tag{C}
$$
Add (A), (B), and (C):
- **Coefficients of $z_k - z_0$:** $+k\langle g_{k+1} - g_k, z_k - z_0 \rangle$ in (C) cancels $-k\langle g_{k+1} - g_k, z_k - z_0 \rangle$ in (B).
- **Coefficients of $\langle g_{k+1/2}, g_k \rangle$:** $-\frac{k(k+1)}{L}$ in (A) cancels $+\frac{k(k+1)}{L}$ in (B).
- **Coefficients of $\langle g_{k+1/2}, g_{k+1} \rangle$:** $+\frac{(k+1)^2}{L}$ in (A) minus $\frac{k(k+1)}{L}$ in (B) minus $\frac{k+1}{L}$ in (C) equals $\frac{(k+1)^2 - k(k+1) - (k+1)}{L} = 0$.

Hence every $z_k - z_0$ and every $g_{k+1/2}$ term vanishes identically, leaving only a quadratic form in $(g_k, g_{k+1})$! Collecting the remaining coefficients of $\|g_{k+1}\|^2$, $\|g_k\|^2$, and $\langle g_{k+1}, g_k \rangle$ in (A) + (B) + (C) + $\frac{k(k+1)}{2L}\|g_{k+1} - g_k\|^2$:
- **Coefficient of $\langle g_{k+1}, g_k \rangle$:**
  $$\frac{k(k+1)}{L} - 2\rho k^2 + 2\rho k(k+1) - 2\rho k - \frac{k(k+1)}{L} = 0.$$
- **Coefficient of $\|g_{k+1}\|^2$:**
  $$-\frac{(k+1)^2}{L} - \rho k(k+1) + \frac{k(k+1)}{2L} = -\frac{(k+1)(k+2)}{2L} - \rho k(k+1) = -\left[\frac{(k+1)^2}{2}\!\left(\frac{1}{L} + 2\rho\right) + \frac{k+1}{2}\!\left(\frac{1}{L} - 2\rho\right)\right].$$
- **Coefficient of $\|g_k\|^2$:**
  $$2\rho k^2 - \rho k(k+1) + \frac{k(k+1)}{2L} = \frac{k(k+1)}{2L} + \rho k(k-1) = +\left[\frac{k^2}{2}\!\left(\frac{1}{L} + 2\rho\right) + \frac{k}{2}\!\left(\frac{1}{L} - 2\rho\right)\right].$$

Therefore (A) + (B) + (C) + $\frac{k(k+1)}{2L}\|g_{k+1} - g_k\|^2$ equals the exact negative of the $\|g_{k+1}\|^2 - \|g_k\|^2$ difference in $\Psi_{k+1} - \Psi_k$, proving (T-$k$) identically!

**Step 2: Telescoping and completing the square.**
Summing (T-0) and (T-$k$) for $k = 1, \dots, K-1$ yields
$$
\begin{aligned}
-\Psi_K &= C_\rho(z_0, z_1) + \sum_{k=1}^{K-1}\Big[ k(k+1)\, C_\rho(z_k, z_{k+1}) + (k+1)^2\, C_\rho(z_{k+1/2}, z_{k+1}) \Big] \\
&\quad + \left(\rho - \frac{1}{L}\right)\!\left(\|g_1 - g_0\|^2 + \sum_{k=1}^{K-1} (k+1)^2 \|g_{k+1} - g_{k+1/2}\|^2\right)
  + \frac{1}{2L} \sum_{k=1}^{K-1} k(k+1) \|g_{k+1} - g_k\|^2.
\end{aligned}
\tag{Tele-1}
$$
Now rewrite $\Psi_K$ using $D_K = (\frac{1}{L} + 2\rho) K + \frac{1}{L}$:
$$\Psi_K = \left(\frac{K}{2} D_K - K\rho\right)\|g_K\|^2 + K\langle g_K, z_K - z_* \rangle - K\langle g_K, z_0 - z_* \rangle = \frac{K}{2} D_K \|g_K\|^2 + K C_\rho(z_*, z_K) - K\langle g_K, z_0 - z_* \rangle.$$
Multiply by $\frac{4}{K D_K} > 0$:
$$-\frac{4}{K D_K}\Psi_K + \frac{4}{D_K} C_\rho(z_*, z_K) = -2\|g_K\|^2 + \frac{4}{D_K}\langle g_K, z_0 - z_* \rangle = \frac{4}{D_K^2}\|z_0 - z_*\|^2 - \|g_K\|^2 - \left\|\frac{2}{D_K}(z_0 - z_*) - g_K\right\|^2.$$
Rearranging and substituting (Tele-1) for $-\Psi_K$ gives (SOS-1) identically. Notice that (SOS-1) holds as a pure algebraic identity for **every** $\rho > -\frac{1}{2L}$ (which we also reuse in Theorem 4(b)); when $\rho \ge \frac{1}{L}$, every coefficient on the right-hand side is nonnegative, so $\|g_K\|^2 \le \frac{4}{D_K^2}\|z_0 - z_*\|^2$.

**Step 3: Exactness via the 1D Huber witness.**
Let $R > 0$, $c := \frac{2R}{D_K} > 0$, and $F(z) = \operatorname{sign}(z)\min(\frac{|z|}{\rho}, c)$ on $\mathbb{R}$. Since $F$ is nondecreasing and $\frac{1}{\rho}$-Lipschitz on $\mathbb{R}$, for all $x, y \in \mathbb{R}$,
$$(F x - F y)(x - y) = |F x - F y|\,|x - y| \ge \rho |F x - F y|^2,$$
and since $\rho \ge \frac{1}{L}$, $|F x - F y| \le \frac{1}{\rho}|x - y| \le L |x - y|$. Thus $F \in \mathcal{F}_{L,\rho}(\mathbb{R})$ with $F(0) = 0$.

Start FEG at $z_0 = R$. We claim that for every $k \in \{0, 1, \dots, K\}$,
$$z_k = R - c\left(\frac{k+1}{2L} + (k - 1)\rho\right) \quad (k \ge 1), \qquad z_{k+1/2} \ge z_{k+1} \ge \rho c \quad (0 \le k \le K-1),$$
so $F(z_k) = c$ for all $0 \le k \le K$ and $F(z_{k+1/2}) = c$ for all $0 \le k \le K-1$.
First check the endpoint value at $k = K$:
$$R - c\left(\frac{K+1}{2L} + (K-1)\rho\right) = R - c\left(\frac{D_K}{2} - \rho\right) = R - \frac{2R}{D_K}\cdot\frac{D_K}{2} + \rho c = \rho c.$$
Since $c > 0$, $\frac{1}{2L} + \rho > 0$, and $R = \frac{D_K}{2} c = \left(\frac{K+1}{2L} + K\rho\right) c > \rho c$, the sequence $z_k^{\text{lin}} := R - c\left(\frac{k+1}{2L} + (k-1)\rho\right)$ ($k \ge 1$) is strictly decreasing in $k$, with $z_0 = R > z_1^{\text{lin}} = R - \frac{c}{L} \ge z_K^{\text{lin}} = \rho c$.
We verify by induction on $k = 0, \dots, K-1$ that $z_k = z_k^{\text{lin}}$ (with $z_0^{\text{lin}} := R$), $g_k = c$, $z_{k+1/2} \ge z_{k+1}^{\text{lin}} \ge \rho c$, $g_{k+1/2} = c$, and $z_{k+1} = z_{k+1}^{\text{lin}}$:
- For $k = 0$: $z_0 = R > \rho c \implies g_0 = c$, $z_{1/2} = z_0 = R \implies g_{1/2} = c$, and $z_1 = R - \frac{c}{L} = z_1^{\text{lin}} \ge \rho c$, so $g_1 = c$.
- For $1 \le k \le K-1$: given $z_k = z_k^{\text{lin}} \ge \rho c$ and $g_k = c$, compute
  $$
  \begin{aligned}
  (k+1) z_{k+1/2}
  &= R + k z_k - k\left(\frac{1}{L} + 2\rho\right) c \\
  &= (k+1) R - c\left[ k\left(\frac{k+1}{2L} + (k-1)\rho\right) + k\left(\frac{1}{L} + 2\rho\right) \right] \\
  &= (k+1) R - c\left[ \frac{k(k+3)}{2L} + k(k+1)\rho \right] \\
  &= (k+1)\left[ R - c\left(\frac{k+2}{2L} + k\rho\right) \right] + \frac{c}{L}
  = (k+1) z_{k+1}^{\text{lin}} + \frac{c}{L}.
  \end{aligned}
  $$
  Dividing by $k+1$ gives $z_{k+1/2} = z_{k+1}^{\text{lin}} + \frac{c}{(k+1)L} > z_{k+1}^{\text{lin}} \ge \rho c$, hence $g_{k+1/2} = c$. Plugging $g_k = g_{k+1/2} = c$ into (Id-1) gives
  $$z_{k+1} = z_{k+1/2} + \frac{k}{(k+1)L} c - \frac{1}{L} c = z_{k+1/2} - \frac{c}{(k+1)L} = z_{k+1}^{\text{lin}} \ge \rho c,$$
  hence $g_{k+1} = c$, closing the induction.

At $k = K$, $z_K = \rho c$, so $\|F z_K\|^2 = c^2 = \frac{4 R^2}{D_K^2} = \frac{4}{D_K^2}\|z_0 - z_*\|^2$. Embedding into any Hilbert space $\mathcal{H}$ via $F_{\mathcal{H}}(z) := F(\langle z, e \rangle) e$ for a unit vector $e \in \mathcal{H}$ preserves $\rho$-cocoercivity, $L$-Lipschitzness, and the FEG trajectory along $\operatorname{span}(e)$. Finally, since $D_K = (\frac{1}{L} + 2\rho) K + \frac{1}{L} > (\frac{1}{L} + 2\rho) K > 0$, we have $\frac{4}{D_K^2} < \operatorname{LK}_K(L, \rho)$ for every $\rho \ge \frac{1}{L}$ and $K \ge 1$. $\square$

---

## 5. Proof of Theorem 2: Complete Exact One-Step Characterization ($K = 1$, All $\rho > -\frac{1}{2L}$)

**Theorem 2.** *Let $L > 0$, $\rho > -\frac{1}{2L}$, and let $\mathcal{H}$ be a real Hilbert space.*
*1. If $\dim \mathcal{H} \ge 2$, then*
$$\tau_1^*(L, \rho; \mathcal{H}) = \begin{cases}
2 L^2(1 - L\rho), & -\dfrac{1}{2L} < \rho \le \dfrac{3}{4L}, \\[8pt]
\dfrac{L^2}{4(2 L\rho - 1)}, & \dfrac{3}{4L} \le \rho \le \dfrac{1}{L}, \\[8pt]
\dfrac{1}{\left(\frac{1}{L} + \rho\right)^2}, & \rho \ge \dfrac{1}{L}.
\end{cases}$$
*Consequently, Lee–Kim's bound (3) at $K = 1$, $\operatorname{LK}_1(L, \rho) = \frac{4}{(1/L + 2\rho)^2}$, is exact if and only if $\rho = \frac{1}{2L}$.*
*2. (Sharp $d = 1$ vs. $d \ge 2$ Dimension Separation.) If $\dim \mathcal{H} = 1$, then every $F \in \mathcal{F}_{L,\rho}(\mathbb{R})$ with $\rho > -\frac{1}{L}$ is automatically $\max(\frac{1}{L}, \rho)$-cocoercive. Hence*
$$\tau_1^*(L, \rho; \mathbb{R}) = \begin{cases}
\dfrac{L^2}{4}, & -\dfrac{1}{2L} < \rho \le \dfrac{1}{L}, \\[8pt]
\dfrac{1}{\left(\frac{1}{L} + \rho\right)^2}, & \rho \ge \dfrac{1}{L},
\end{cases}$$
*so $\tau_1^*(L, \rho; \mathbb{R}) < \tau_1^*(L, \rho; \mathbb{R}^2)$ for every $\rho \in (-\frac{1}{2L}, \frac{1}{L})$, whereas equality holds for all $\rho \ge \frac{1}{L}$.*

### Proof of Theorem 2

By Lemma 0, we reduce without loss of generality to $L = 1$ and $z_* = 0$ (writing $\rho$ in place of $L\rho > -\frac{1}{2}$), where $z_1 = z_0 - g_0$.

**Part 1(a): Exact rank-1 sum-of-squares upper bounds across all four regimes.**

- **Regime A ($-\frac{1}{2} < \rho \le \frac{1}{2}$):** Using $\mathcal{L}_1(0, z_1) \ge 0$, $C_\rho(0, z_0) \ge 0$, and $(1 - 2\rho)\,\mathcal{L}_1(0, z_0) \ge 0$ (since $1 - 2\rho \ge 0$), we have the exact identity
  $$
  \begin{aligned}
  2(1 - \rho)\|z_0\|^2 - \|g_1\|^2
  &= \mathcal{L}_1(0, z_1) + 2 C_\rho(0, z_0) + (1 - 2\rho)\mathcal{L}_1(0, z_0) \\
  &= (\|z_0 - g_0\|^2 - \|g_1\|^2) + 2(\langle g_0, z_0 \rangle - \rho\|g_0\|^2) + (1 - 2\rho)(\|z_0\|^2 - \|g_0\|^2) \ge 0.
  \end{aligned}
  $$
  Indeed, expanding the right-hand side gives $(1 + 1 - 2\rho)\|z_0\|^2 + (-2 + 2)\langle g_0, z_0 \rangle + (1 - 2\rho - 1 + 2\rho)\|g_0\|^2 - \|g_1\|^2 = 2(1 - \rho)\|z_0\|^2 - \|g_1\|^2$.

- **Regime B ($\frac{1}{2} \le \rho \le \frac{3}{4}$):** Define the four nonnegative multipliers
  $$\ell_0 := 3 - 4\rho \ge 0, \qquad c_0 := 2(2\rho - 1)^2 \ge 0, \qquad c_1 := 2(2\rho - 1) \ge 0, \qquad c_{01} := 4(1 - \rho) > 0.$$
  We verify the exact rank-1 sum-of-squares identity
  $$2(1 - \rho)\|z_0\|^2 - \|g_1\|^2 = \ell_0\, \mathcal{L}_1(0, z_0) + c_0\, C_\rho(0, z_0) + c_1\, C_\rho(0, z_1) + c_{01}\, C_\rho(z_0, z_1) + (2\rho - 1)\,\big\|z_0 - (2\rho - 1) g_0 - g_1\big\|^2. \tag{SOS-B}$$
  Since $z_1 = z_0 - g_0$ and $z_0 - z_1 = g_0$, expand the coefficients of each quadratic basis term on the right-hand side:
  - $\|z_0\|^2$: $\ell_0 + (2\rho - 1) = (3 - 4\rho) + (2\rho - 1) = 2(1 - \rho)$.
  - $\langle z_0, g_0 \rangle$: $c_0 - 2(2\rho - 1)^2 = 0$.
  - $\langle z_0, g_1 \rangle$: $c_1 - 2(2\rho - 1) = 0$.
  - $\|g_0\|^2$: $-\ell_0 - \rho c_0 + (1 - \rho) c_{01} + (2\rho - 1)^3 = -(3 - 4\rho) - 2\rho(2\rho - 1)^2 + 4(1 - \rho)^2 + (2\rho - 1)^3 = (4\rho - 3 + 4 - 8\rho + 4\rho^2) + (-1)(2\rho - 1)^2 = (4\rho^2 - 4\rho + 1) - (2\rho - 1)^2 = 0$.
  - $\langle g_0, g_1 \rangle$: $-c_1 + (2\rho - 1) c_{01} + 2(2\rho - 1)^2 = (2\rho - 1)[-2 + 4(1 - \rho) + 2(2\rho - 1)] = 0$.
  - $\|g_1\|^2$: $-\rho c_1 - \rho c_{01} + (2\rho - 1) = -\rho(2(2\rho - 1) + 4(1 - \rho)) + (2\rho - 1) = -2\rho + (2\rho - 1) = -1$.
  Every coefficient matches identically, and $2\rho - 1 \ge 0$, proving $\|g_1\|^2 \le 2(1 - \rho)\|z_0\|^2$.

- **Regime C ($\frac{3}{4} \le \rho \le 1$):** Here $2\rho - 1 \in [\frac{1}{2}, 1]$ and $1 - \rho \ge 0$. Set $c_0 := \frac{1 - \rho}{2\rho - 1} \ge 0$, $c_1 := 1$, $c_{01} := 1$. We verify the exact rank-1 sum-of-squares identity
  $$\frac{1}{4(2\rho - 1)}\|z_0\|^2 - \|g_1\|^2 = \frac{1 - \rho}{2\rho - 1} C_\rho(0, z_0) + C_\rho(0, z_1) + C_\rho(z_0, z_1) + \frac{1}{4(2\rho - 1)}\,\big\|z_0 - 2(1 - \rho) g_0 - 2(2\rho - 1) g_1\big\|^2. \tag{SOS-C}$$
  Check all six quadratic coefficients on the right-hand side:
  - $\|z_0\|^2$: $\frac{1}{4(2\rho - 1)}$.
  - $\langle z_0, g_0 \rangle$: $\frac{1 - \rho}{2\rho - 1} - \frac{1 - \rho}{2\rho - 1} = 0$.
  - $\langle z_0, g_1 \rangle$: $1 - 1 = 0$.
  - $\|g_0\|^2$: $-\rho\frac{1 - \rho}{2\rho - 1} + (1 - \rho) + \frac{(1 - \rho)^2}{2\rho - 1} = \frac{1 - \rho}{2\rho - 1}[-\rho + (2\rho - 1) + (1 - \rho)] = 0$.
  - $\langle g_0, g_1 \rangle$: $-1 + (2\rho - 1) + 2(1 - \rho) = 0$.
  - $\|g_1\|^2$: $-\rho - \rho + (2\rho - 1) = -1$.
  Every term matches identically, proving $\|g_1\|^2 \le \frac{1}{4(2\rho - 1)}\|z_0\|^2$. Note that $\frac{1}{4(2\rho - 1)} - 2(1 - \rho) = \frac{(4\rho - 3)^2}{4(2\rho - 1)} \ge 0$ on $(\frac{1}{2}, 1]$ with equality at $\rho = \frac{3}{4}$; for $\rho \in (\frac{3}{4}, 1]$, the Regime B multiplier $\ell_0 = 3 - 4\rho$ becomes negative, and the matching 2D linear witness below attains $\frac{1}{4(2\rho - 1)} > 2(1 - \rho)$.

- **Regime D ($\rho \ge 1$):** Immediately Theorem 1 at $K = 1$ gives $\tau_1^*(1, \rho; \mathcal{H}) = \frac{4}{(2 + 2\rho)^2} = \frac{1}{(1 + \rho)^2}$.

**Part 1(b): Exact matching 2D quadratic minimax witnesses for $-\frac{1}{2} < \rho \le 1$.**
Consider the 2D quadratic minimax function $f(x, y) = \frac{a}{2}(x^2 - y^2) + b x y$ on $\mathbb{R}^2$, whose saddle-gradient operator is $F(x, y) = (\nabla_x f, -\nabla_y f) = (a x + b y,\; -b x + a y)$, i.e., $F(z) = M z$ with $M = \begin{pmatrix} a & b \\ -b & a \end{pmatrix}$.
Since $M^T M = (a^2 + b^2) I$ and $\frac{1}{2}(M + M^T) = a I$:
- $F$ is $1$-Lipschitz $\iff a^2 + b^2 \le 1$.
- $F$ is $\rho$-comonotone $\iff a \ge \rho (a^2 + b^2)$.
- Starting from $z_0 = (1, 0)$ (with $z_* = (0, 0)$), we have $g_0 = (a, -b)$, $z_1 = (1 - a, b)$, and
  $$\|F z_1\|^2 = (a^2 + b^2)\|z_1\|^2 = (a^2 + b^2)\big(1 - 2a + a^2 + b^2\big).$$
Now select $(a, b)$ in the two sub-intervals:
1. **For $-\frac{1}{2} < \rho \le \frac{3}{4}$:** Set $a := \rho$ and $b := \sqrt{1 - \rho^2} > 0$. Then $a^2 + b^2 = 1$, $a = \rho = \rho(a^2 + b^2)$, so $F \in \mathcal{F}_{1,\rho}(\mathbb{R}^2)$, and $\|F z_1\|^2 = 1 \cdot (1 - 2\rho + 1) = 2(1 - \rho)$.
2. **For $\frac{3}{4} \le \rho \le 1$:** Set $r := \frac{1}{2(2\rho - 1)} \in [\frac{1}{2}, 1]$, $a := \rho r = \frac{\rho}{2(2\rho - 1)}$, and $b := \sqrt{r - a^2} = \frac{\sqrt{4\rho - 2 - \rho^2}}{2(2\rho - 1)}$. Since $4\rho - 2 - \rho^2 = 2 - (\rho - 2)^2 \ge 2 - \frac{25}{16} = \frac{7}{16} > 0$ on $[\frac{3}{4}, 1]$, $b > 0$ is real. Moreover $a^2 + b^2 = r \le 1$ and $a = \rho r = \rho(a^2 + b^2)$, so $F \in \mathcal{F}_{1,\rho}(\mathbb{R}^2)$, and
   $$\|F z_1\|^2 = r(1 - 2\rho r + r) = r(1 - (2\rho - 1) r) = r\left(1 - \frac{1}{2}\right) = \frac{r}{2} = \frac{1}{4(2\rho - 1)}.$$
Embedding $\mathbb{R}^2$ isometrically into any Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$ (setting $F \equiv 0$ on the orthogonal complement) preserves $\mathcal{F}_{1,\rho}(\mathcal{H})$ and yields exact equality.

**Part 1(c): Exactness comparison with Lee–Kim's bound (3) at $K = 1$.**
For $L = 1$, $\operatorname{LK}_1(1, \rho) = \frac{4}{(1 + 2\rho)^2}$.
- On $(-\frac{1}{2}, \frac{3}{4}]$:
  $$\operatorname{LK}_1(1, \rho) - 2(1 - \rho) = \frac{4 - 2(1 - \rho)(1 + 2\rho)^2}{(1 + 2\rho)^2} = \frac{2(1 - 2\rho)^2(1 + \rho)}{(1 + 2\rho)^2} \ge 0.$$
  Since $1 + \rho > \frac{1}{2} > 0$ on $(-\frac{1}{2}, \frac{3}{4}]$, this vanishes **if and only if** $\rho = \frac{1}{2}$.
- On $[\frac{3}{4}, 1]$:
  $$\operatorname{LK}_1(1, \rho) - \frac{1}{4(2\rho - 1)} = \frac{16(2\rho - 1) - (1 + 2\rho)^2}{4(2\rho - 1)(1 + 2\rho)^2} = \frac{-4\rho^2 + 28\rho - 17}{4(2\rho - 1)(1 + 2\rho)^2} > 0,$$
  because the concave quadratic $q(\rho) := -4\rho^2 + 28\rho - 17$ takes values $q(\frac{3}{4}) = \frac{7}{4} > 0$ and $q(1) = 7 > 0$ at the endpoints of $[\frac{3}{4}, 1]$.
- On $[1, \infty)$: Theorem 1 gives $\frac{1}{(1 + \rho)^2} < \frac{4}{(1 + 2\rho)^2}$ since $(1 + 2\rho)^2 < 4(1 + \rho)^2 \iff 4\rho^2 + 4\rho + 1 < 4\rho^2 + 8\rho + 4 \iff 0 < 4\rho + 3$.

Hence at $K = 1$, Lee–Kim's bound (3) is exact if and only if $\rho = \frac{1}{2L}$.

**Part 2: Sharp $d = 1$ vs. $d \ge 2$ separation.**
Let $F \in \mathcal{F}_{L,\rho}(\mathbb{R})$ with $\rho > -\frac{1}{L}$, and let $x, y \in \mathbb{R}$ with $x \ne y$. Put $\Delta := x - y$ and $g := F x - F y$. Suppose for contradiction that $g\Delta < 0$. Then $0 > g\Delta \ge \rho g^2$, which forces $\rho < 0$ and $|\Delta| \le |\rho|\,|g| \le |\rho| L |\Delta| < |\Delta|$ (as $|\rho| L < 1$), a contradiction. Thus $g\Delta \ge 0$ for all $x, y \in \mathbb{R}$. Since also $|g| \le L |\Delta|$, we obtain
$$g\Delta = |g|\,|\Delta| \ge \frac{1}{L} g^2 \qquad \forall x, y \in \mathbb{R},$$
so $F$ is $\frac{1}{L}$-cocoercive (and hence $\max(\frac{1}{L}, \rho)$-cocoercive). For $K = 1$, FEG performs $z_1 = z_0 - \frac{1}{L} F z_0$, which does not depend on $\rho$. Therefore, for $\rho \in (-\frac{1}{2L}, \frac{1}{L}]$, Theorem 1 at $K = 1$ and cocoercivity constant $\frac{1}{L}$ gives $\|F z_1\|^2 \le \frac{L^2}{4}\|z_0 - z_*\|^2$, attained by the 1D Huber witness $F(z) = \operatorname{sign}(z)\min(L|z|, \frac{L}{2}\|z_0 - z_*\|)$ (which is $\frac{1}{L}$-cocoercive, hence in $\mathcal{F}_{L,\rho}(\mathbb{R})$ for every $\rho \le \frac{1}{L}$). Since $\tau_1^*(L, \rho; \mathbb{R}^2) > \frac{L^2}{4}$ for every $\rho \in (-\frac{1}{2L}, \frac{1}{L})$, we have a strict dimension separation $\tau_1^*(L, \rho; \mathbb{R}) < \tau_1^*(L, \rho; \mathbb{R}^2)$ throughout $(-\frac{1}{2L}, \frac{1}{L})$. $\square$

---

## 6. Proof of Theorem 3: Exact 2D Quadratic Minimax Spectral Formula and Dense Attainment Locus

**Theorem 3.** *Let $L > 0$ and $\rho \in (-\frac{1}{2L}, \frac{1}{L})$. Set $c := L\rho \in (-\frac{1}{2}, 1)$, $s := \sqrt{1 - c^2} > 0$, and $\theta := \arccos(c) \in (0, \frac{2\pi}{3})$. Consider the 2D quadratic objective (Lee and Kim, Section 4.4)*
$$f_{L,\rho}(x, y) := \frac{L c}{2}(x^2 - y^2) + L s x y,$$
*whose saddle-gradient operator is $F(x, y) = (\nabla_x f_{L,\rho}(x, y),\; -\nabla_y f_{L,\rho}(x, y)) = L\begin{pmatrix} c & s \\ -s & c \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix}$.*
*1. $F \in \mathcal{F}_{L,\rho}(\mathbb{R}^2)$ with unique saddle-gradient zero $z_* = (0, 0)$ (a saddle point for $\rho \ge 0$; for $\rho < 0$, the inner maximization $\max_y f_{L,\rho}(x, y)$ is unbounded, and $(0, 0)$ is the unique stationary saddle-gradient zero).*
*2. Identifying $(x, y) \in \mathbb{R}^2$ with $z = x + i y \in \mathbb{C}$, so $F(z) = L e^{-i\theta} z$, the FEG sequence starting from any $z_0 \in \mathbb{C}$ satisfies, for every integer $K \ge 1$,*
$$F z_K = \frac{1 - e^{-3 i K \theta}}{\left(\frac{1}{L} + 2\rho\right) K}\, z_0, \qquad \|F z_K\|^2 = \frac{4 \sin^2\!\left(\frac{3 K \theta}{2}\right)}{\left(\frac{1}{L} + 2\rho\right)^2 K^2} \|z_0 - z_*\|^2. \tag{Spec-FEG}$$
*3. Consequently, in any real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$, Lee–Kim's bound (3) is exact—i.e., $\tau_K^*(L, \rho; \mathcal{H}) = \operatorname{LK}_K(L, \rho)$—for every pair $(K, \rho) \in \mathbb{Z}_{\ge 1} \times (-\frac{1}{2L}, \frac{1}{L})$ satisfying*
$$\rho = \frac{1}{L} \cos\!\left(\frac{(2m + 1)\pi}{3K}\right) \qquad \text{for some } m \in \{0, 1, \dots, K - 1\}. \tag{Attain}$$
*In particular, for every $K \ge 1$ there are at least $K$ distinct values of $\rho \in (-\frac{1}{2L}, \frac{1}{L})$ where (3) is exact; at $\rho = 0$ this recovers $K = 4\ell + 2$ ($\ell \ge 0$, Example 2 of Lee and Kim); at $\rho = \frac{1}{2L}$ this proves exactness for every odd $K \ge 1$; and the union over $K \ge 1$ of the exact attainment values (Attain) is dense in $(-\frac{1}{2L}, \frac{1}{L})$.*

### Proof of Theorem 3

**Step 1: Operator class membership.**
Write $M = L \begin{pmatrix} c & s \\ -s & c \end{pmatrix}$. Since $c^2 + s^2 = 1$, we have $M^T M = L^2 I_2$ and $\frac{1}{2}(M + M^T) = L c\, I_2 = \rho L^2 I_2 = \rho M^T M$. Thus $\|F u - F v\| = L\|u - v\|$ and $\langle F u - F v, u - v \rangle = \rho \|F u - F v\|^2$ with exact equality for all $u, v \in \mathbb{R}^2$, and $\det(M) = L^2 > 0$ implies $Z_*(F) = \{(0, 0)\}$.

**Step 2: Closed-form spectral recursion.**
Under the isometry $(x, y) \leftrightarrow z = x + i y \in \mathbb{C}$, the matrix $M$ acts as complex multiplication by $w := L(c - i s) = L e^{-i\theta}$, since
$$(c - i s)(x + i y) = (c x + s y) + i(-s x + c y).$$
Put $\tilde{w} := w / L = e^{-i\theta}$. Substituting $F z = L \tilde{w} z$ into (FEG) gives, for every $k \ge 0$,
$$z_{k+1/2} = \frac{1}{k+1} z_0 + \frac{k}{k+1}\big(1 - (1 + 2c)\tilde{w}\big) z_k,$$
$$
\begin{aligned}
z_{k+1} &= \frac{1}{k+1} z_0 + \frac{k}{k+1} z_k - \tilde{w} z_{k+1/2} - \frac{k}{k+1} 2c \tilde{w} z_k \\
&= \frac{1 - \tilde{w}}{k+1} z_0 + \frac{k}{k+1}\Big(1 - (1 + 2c)\tilde{w} + (1 + 2c)\tilde{w}^2\Big) z_k.
\end{aligned}
$$
Define $u_k := k z_k$ (so $u_0 = 0$) and $\alpha := 1 - (1 + 2c)\tilde{w} + (1 + 2c)\tilde{w}^2$. Then $u_k$ satisfies the first-order constant-coefficient linear recurrence
$$u_{k+1} = (1 - \tilde{w}) z_0 + \alpha u_k, \qquad u_0 = 0.$$
We compute $\alpha$ explicitly using $\tilde{w} = e^{-i\theta}$ and $2c = e^{i\theta} + e^{-i\theta}$:
$$
\begin{aligned}
\alpha &= 1 - (1 + e^{i\theta} + e^{-i\theta}) e^{-i\theta} + (1 + e^{i\theta} + e^{-i\theta}) e^{-2i\theta} \\
&= 1 - (e^{-i\theta} + 1 + e^{-2i\theta}) + (e^{-2i\theta} + e^{-i\theta} + e^{-3i\theta}) \\
&= e^{-3 i \theta}!
\end{aligned}
$$
(Equivalently, $\tilde{w}^2 - 2c\tilde{w} + 1 = 0$ gives $\alpha = -2c - (1 - 4c^2)\tilde{w} = (4c^3 - 3c) - i s(4c^2 - 1) = \cos(3\theta) - i\sin(3\theta) = e^{-3i\theta}$.)
Moreover, notice the exact factorization
$$1 - \alpha = (1 + 2c)\tilde{w}(1 - \tilde{w}).$$
Because $\theta \in (0, \frac{2\pi}{3})$ and $c \in (-\frac{1}{2}, 1)$, we have $1 + 2c > 0$, $\tilde{w} \ne 0$, and $\tilde{w} \ne 1$, so $1 - \alpha \ne 0$. Solving the geometric recurrence $u_K = (1 - \tilde{w}) z_0 \sum_{j=0}^{K-1} \alpha^j$ gives
$$K z_K = u_K = (1 - \tilde{w}) \frac{1 - \alpha^K}{1 - \alpha} z_0 = \frac{1 - \alpha^K}{(1 + 2c)\tilde{w}} z_0.$$
Multiplying both sides by $L\tilde{w} = w$ and dividing by $K$ cancels $\tilde{w}$ identically:
$$F z_K = w z_K = \frac{L(1 - \alpha^K)}{(1 + 2c) K} z_0 = \frac{1 - e^{-3 i K \theta}}{\left(\frac{1}{L} + 2\rho\right) K} z_0.$$
Taking squared moduli and using $|1 - e^{-3iK\theta}|^2 = 2 - 2\cos(3 K \theta) = 4\sin^2(\frac{3K\theta}{2})$ yields (Spec-FEG).

**Step 3: Exact attainment locus and density.**
By (Spec-FEG) and Theorem 4.1 of Lee and Kim, for any nonzero initial point $z_0 \ne 0$, $\|F z_K\|^2 = \operatorname{LK}_K(L, \rho)\|z_0\|^2$ holds if and only if $\sin^2(\frac{3K\theta}{2}) = 1$, i.e., $\frac{3K\theta}{2} = \frac{\pi}{2} + m\pi$ for some integer $m$, equivalently $\theta = \frac{(2m+1)\pi}{3K}$. The domain constraint $\theta \in (0, \frac{2\pi}{3})$ holds if and only if $0 < 2m + 1 < 2K$, i.e., $m \in \{0, 1, \dots, K - 1\}$. Because $\theta \mapsto \frac{1}{L}\cos\theta$ is strictly decreasing on $(0, \frac{2\pi}{3})$ onto $(-\frac{1}{2L}, \frac{1}{L})$, these $K$ integers $m$ yield $K$ distinct exact values $\rho = \frac{1}{L}\cos(\frac{(2m+1)\pi}{3K}) \in (-\frac{1}{2L}, \frac{1}{L})$.
- At $\rho = 0$ ($\theta = \frac{\pi}{2}$): $\frac{(2m+1)\pi}{3K} = \frac{\pi}{2} \iff 3K = 2(2m+1) \iff K = 4\ell + 2$ ($\ell \ge 0$, $m = 3\ell + 1$).
- At $\rho = \frac{1}{2L}$ ($\theta = \frac{\pi}{3}$): $\frac{(2m+1)\pi}{3K} = \frac{\pi}{3} \iff K = 2m + 1$, i.e., every odd $K \ge 1$.
- At $\rho = \frac{\sqrt{3}}{2L}$ ($\theta = \frac{\pi}{6}$): $\frac{(2m+1)\pi}{3K} = \frac{\pi}{6} \iff K = 2(2m+1) = 4m + 2$, i.e., every $K = 4\ell + 2$.
- Finally, for any nonempty open interval $(a, b) \subset (-\frac{1}{2L}, \frac{1}{L})$, its preimage $(\arccos(Lb), \arccos(La)) \subset (0, \frac{2\pi}{3})$ has positive length $\eta > 0$; choosing $K > \frac{2\pi}{3\eta}$ guarantees that the grid $\{\frac{(2m+1)\pi}{3K} : 0 \le m \le K - 1\}$ (spacing $\frac{2\pi}{3K} < \eta$, starting at $\frac{\pi}{3K}$ and ending at $\frac{2\pi}{3} - \frac{\pi}{3K}$) hits this interval. Hence the attainment locus is dense in $(-\frac{1}{2L}, \frac{1}{L})$. $\square$

---

## 7. Proof of Theorem 4: Endpoint Strict Looseness and Structural Discontinuity of the $2K$-Pair Template

**Theorem 4.** *Let $L > 0$, $K \ge 1$, and let $\mathcal{H}$ be any real Hilbert space with $\dim \mathcal{H} \ge 1$.*

*1. (Uniform Finite Bound and Strict Looseness near $\rho \to -\frac{1}{2L}^+$.) For every $\rho \in (-\frac{1}{2L}, 0]$, every $F \in \mathcal{F}_{L,\rho}(\mathcal{H})$, $z_* \in Z_*(F)$, and $z_0 \in \mathcal{H}$,*
$$\|F z_K\|^2 \le 4 \cdot 9^{K-1} L^2 \|z_0 - z_*\|^2.$$
*Consequently, for every $\rho \in \left(-\frac{1}{2L},\; -\frac{1}{2L} + \frac{1}{2 L K \cdot 3^{K-1}}\right) \subseteq (-\frac{1}{2L}, 0]$,*
$$\tau_K^*(L, \rho; \mathcal{H}) \le 4 \cdot 9^{K-1} L^2 < \frac{4}{\left(\frac{1}{L} + 2\rho\right)^2 K^2} = \operatorname{LK}_K(L, \rho),$$
*and $\lim_{\rho \to -\frac{1}{2L}^+} \tau_K^*(L, \rho; \mathcal{H}) / \operatorname{LK}_K(L, \rho) = 0$.*

*2. (Strict Looseness near $\rho \to \frac{1}{L}^-$.) Put $\varepsilon_K := \frac{1}{54 L K^3 4^K} \in (0, \frac{1}{2L})$ and $D_K := (\frac{1}{L} + 2\rho) K + \frac{1}{L}$. For every $\rho \in \left(\frac{1}{L} - \varepsilon_K,\; \frac{1}{L}\right]$, every $F \in \mathcal{F}_{L,\rho}(\mathcal{H})$, $z_* \in Z_*(F)$, and $z_0 \in \mathcal{H}$,*
$$\|F z_K\|^2 \le \left(\frac{4}{D_K^2} + \frac{24 L^2 K 4^K \left(\frac{1}{L} - \rho\right)}{D_K}\right) \|z_0 - z_*\|^2, \qquad \tau_K^*(L, \rho; \mathcal{H}) \le \frac{4}{D_K^2} + \frac{24 L^2 K 4^K \left(\frac{1}{L} - \rho\right)}{D_K} < \operatorname{LK}_K(L, \rho),$$
*so $\|F z_K\|^2 < \operatorname{LK}_K(L, \rho)\|z_0 - z_*\|^2$ strictly whenever $z_0 \ne z_*$.*

*3. (Exact Value and Jump Discontinuity of the $2K$-Pair PEP Relaxation at $\rho = \frac{1}{L}$.) Consider the $2K$-pair PEP relaxation*
$$\tau_K^{(2K\text{-pair})}(L, \rho) := \sup \frac{\|g_K\|^2}{\|z_0 - z_*\|^2}$$
*over all finite point-value ensembles $\{(z_*, 0), (z_0, g_0), (z_1, g_1), (z_{3/2}, g_{3/2}), \dots, (z_{K-1/2}, g_{K-1/2}), (z_K, g_K)\}$ in $\mathcal{H}$ ($\dim \mathcal{H} \ge 2$) obeying (FEG) together with BOTH $L$-Lipschitzness ($\mathcal{L}_L \ge 0$) and $\rho$-comonotonicity ($C_\rho \ge 0$) on the $2K$ pairs*
$$\mathcal{E}_K := \big\{(z_*, z_K),\; (z_0, z_1)\big\} \cup \big\{(z_k, z_{k+1}),\; (z_{k+1/2}, z_{k+1}) : 1 \le k \le K-1\big\}.$$
*Then for every $K \ge 1$ and every $\rho > -\frac{1}{2L}$,*
$$\tau_K^{(2K\text{-pair})}(L, \rho) = \begin{cases}
\dfrac{4}{\left(\frac{1}{L} + 2\rho\right)^2 K^2}, & -\dfrac{1}{2L} < \rho < \dfrac{1}{L}, \\[8pt]
\dfrac{4}{\left(\left(\frac{1}{L} + 2\rho\right) K + \frac{1}{L}\right)^2}, & \rho \ge \dfrac{1}{L}.
\end{cases}$$

### Proof of Theorem 4

By Lemma 0, we prove Parts 1 and 2 at $L = 1$ (with $z_* = 0$ and $\|z_0\| = 1$, assuming $z_0 \ne z_*$; the $z_0 = z_*$ case is trivial) and then rescale by $L$. Put $r_k := \|z_k\|$ and $r_{k+1/2} := \|z_{k+1/2}\|$, so $\|g_k\| \le r_k$ and $\|g_{k+1/2}\| \le r_{k+1/2}$ by $1$-Lipschitzness and $F(0) = 0$.

**Proof of Part 1 ($\rho \in (-\frac{1}{2}, 0]$, $L = 1$).**
Here $1 + 2\rho \in (0, 1]$ and $2|\rho| = -2\rho \in [0, 1)$, so $2 + 2\rho + 1 + 2|\rho| = 3$ identically!
For $k = 0$: $r_0 = 1$, and $z_1 = z_0 - g_0$ gives $r_1 \le r_0 + \|g_0\| \le 2$.
For every $k \ge 1$, the triangle inequality on (FEG) gives
$$r_{k+1/2} \le \frac{1}{k+1} + \frac{k}{k+1}\big(1 + (1 + 2\rho)\big) r_k = \frac{1}{k+1} + \frac{k}{k+1}(2 + 2\rho) r_k,$$
$$r_{k+1} \le \frac{1}{k+1} + \frac{k}{k+1}(1 + 2|\rho|) r_k + r_{k+1/2} \le \frac{2}{k+1} + \frac{k}{k+1}(3 + 2\rho + 2|\rho|) r_k = \frac{2}{k+1} + \frac{3k}{k+1} r_k.$$
We prove by induction that $r_k \le 2 \cdot 3^{k-1}$ for all $k \ge 1$. The base case $k = 1$ holds since $r_1 \le 2 = 2 \cdot 3^0$. For the inductive step ($k \ge 1$), since $2 \le 2 \cdot 3^k$,
$$r_{k+1} \le \frac{2}{k+1} + \frac{3k}{k+1}(2 \cdot 3^{k-1}) = \frac{2 + 2k \cdot 3^k}{k+1} \le \frac{2 \cdot 3^k + 2k \cdot 3^k}{k+1} = 2 \cdot 3^k.$$
Hence $\|g_K\|^2 \le r_K^2 \le 4 \cdot 9^{K-1}$. Comparing with $\operatorname{LK}_K(1, \rho) = \frac{4}{(1 + 2\rho)^2 K^2}$:
$$4 \cdot 9^{K-1} < \frac{4}{(1 + 2\rho)^2 K^2} \iff (1 + 2\rho)^2 < \frac{1}{K^2 \cdot 9^{K-1}} \iff 0 < 1 + 2\rho < \frac{1}{K \cdot 3^{K-1}} \iff -\frac{1}{2} < \rho < -\frac{1}{2} + \frac{1}{2 K \cdot 3^{K-1}}.$$
Since $K \cdot 3^{K-1} \ge 1$ for all $K \ge 1$, the right endpoint satisfies $-\frac{1}{2} + \frac{1}{2 K \cdot 3^{K-1}} \le 0$. Rescaling by $L$ gives Part 1.

**Proof of Part 2 ($\rho \in [\frac{1}{2}, 1]$, $L = 1$).**
Let $\varepsilon := 1 - \rho \in [0, \frac{1}{2}]$. First we establish a uniform norm bound on $r_k$ and $r_{k+1/2}$ valid for all $\rho \in [\frac{1}{2}, 1]$:
- At $k = 0$: since $\rho \ge \frac{1}{2}$,
  $$r_1^2 = \|z_0 - g_0\|^2 = \|z_0\|^2 - 2\langle g_0, z_0 \rangle + \|g_0\|^2 \le \|z_0\|^2 + (1 - 2\rho)\|g_0\|^2 \le \|z_0\|^2 = 1,$$
  so $r_1 \le 1$.
- For every $k \ge 1$, Theorem 4.1 of Lee and Kim (and $1 + 2\rho \ge 2$) yields
  $$\|g_k\| \le \frac{2}{(1 + 2\rho) k} \le \frac{1}{k}.$$
- Applying the triangle inequality to (FEG) for $k \ge 1$ (using $1 + 2\rho \le 3$ and $2\rho \le 2$):
  $$r_{k+1/2} \le \frac{1}{k+1} + \frac{k}{k+1} r_k + \frac{k}{k+1}(1 + 2\rho)\frac{1}{k} \le \frac{4}{k+1} + \frac{k}{k+1} r_k,$$
  $$r_{k+1} \le \frac{1}{k+1} + \frac{k}{k+1} r_k + r_{k+1/2} + \frac{k}{k+1}(2\rho)\frac{1}{k} \le \frac{7}{k+1} + \frac{2k}{k+1} r_k.$$
We prove by induction that $r_k \le 7 \cdot 2^{k-1}$ for all $k \ge 1$. Base $k = 1$: $r_1 \le 1 \le 7$. Inductive step ($k \ge 1$):
$$r_{k+1} \le \frac{7}{k+1} + \frac{2k}{k+1}(7 \cdot 2^{k-1}) = \frac{7(1 + k \cdot 2^k)}{k+1} \le \frac{7(2^k + k \cdot 2^k)}{k+1} = 7 \cdot 2^k.$$
Consequently, for every $k \ge 1$,
$$r_{k+1/2} \le \frac{4}{k+1} + \frac{k}{k+1}(7 \cdot 2^{k-1}) \le \frac{7 \cdot 2^{k-1} + k \cdot 7 \cdot 2^{k-1}}{k+1} = 7 \cdot 2^{k-1},$$
and therefore
$$\|g_{k+1} - g_{k+1/2}\| \le \|g_{k+1}\| + \|g_{k+1/2}\| \le \frac{1}{k+1} + 7 \cdot 2^{k-1} \le 8 \cdot 2^{k-1} = 2^{k+2}.$$
At $k = 0$, $\|g_1 - g_0\| \le \|g_1\| + \|g_0\| \le 1 + 1 = 2$. Summing gives
$$E_K := \|g_1 - g_0\|^2 + \sum_{k=1}^{K-1}(k+1)^2 \|g_{k+1} - g_{k+1/2}\|^2 \le 4 + \sum_{k=1}^{K-1} K^2 \cdot 16 \cdot 4^k \le 16 K^2 \sum_{k=0}^{K-1} 4^k = \frac{16}{3} K^2(4^K - 1) \le 6 K^2 4^K.$$
Now substitute the algebraic identity (SOS-1) from Theorem 1 (which holds identically for all $\rho > -\frac{1}{2}$!). Dropping all nonnegative terms ($C_\rho \ge 0$, the squared norms, and noting that $\rho - 1 = -\varepsilon$) yields
$$\|g_K\|^2 \le \frac{4}{D_K^2} + \frac{4\varepsilon}{K D_K} E_K \le \frac{4}{D_K^2} + \frac{24 \varepsilon K 4^K}{D_K},$$
where $D_K = (1 + 2\rho) K + 1 = (3 - 2\varepsilon) K + 1$. Since $\varepsilon \in [0, \frac{1}{2}]$, we have $2 \le 3 - 2\varepsilon \le 3$ and $D_K \le 3K + 1 \le 4K$. Therefore the gap between Lee–Kim's bound and $\frac{4}{D_K^2}$ satisfies
$$
\begin{aligned}
\operatorname{LK}_K(1, \rho) - \frac{4}{D_K^2}
&= \frac{4\big(D_K^2 - (3 - 2\varepsilon)^2 K^2\big)}{(3 - 2\varepsilon)^2 K^2 D_K^2}
= \frac{4\big(2(3 - 2\varepsilon) K + 1\big)}{(3 - 2\varepsilon)^2 K^2 D_K^2} \\
&\ge \frac{4(4K)}{9 K^2 D_K^2} = \frac{16}{9 K D_K^2} \ge \frac{16}{9 K (4K) D_K} = \frac{4}{9 K^2 D_K}.
\end{aligned}
$$
Whenever $\varepsilon < \frac{1}{54 K^3 4^K}$, we have
$$\frac{24 \varepsilon K 4^K}{D_K} < \frac{24}{54 K^2 D_K} = \frac{4}{9 K^2 D_K} \le \operatorname{LK}_K(1, \rho) - \frac{4}{D_K^2},$$
which establishes $\|g_K\|^2 < \operatorname{LK}_K(1, \rho)$. Note also that $\frac{1}{54 K^3 4^K} \le \frac{1}{216} < \frac{1}{2}$ for all $K \ge 1$, so $\varepsilon \in [0, \frac{1}{2}]$ is satisfied automatically. Rescaling by $L$ gives Part 2.

**Proof of Part 3 (Jump discontinuity of the $2K$-pair relaxation at $\rho = \frac{1}{L}$).**
For $\rho \ge \frac{1}{L}$, Theorem 1 uses only $\rho$-comonotonicity on the pairs in $\mathcal{E}_K$ to establish $\tau_K^{(2K\text{-pair})}(L, \rho) \le \frac{4}{D_K^2}$, while the 1D Huber witness achieves $\frac{4}{D_K^2}$ (and satisfies all pairwise constraints); hence $\tau_K^{(2K\text{-pair})}(L, \rho) = \frac{4}{D_K^2}$.

For $-\frac{1}{2L} < \rho < \frac{1}{L}$, Lee–Kim's proof of Theorem 4.1 (Section 7.1) uses only $C_\rho$ on $\{(z_*, z_K)\} \cup \{(z_k, z_{k+1}) : 1 \le k \le K-1\}$ and $\mathcal{L}_L$ on $\{(z_0, z_1)\} \cup \{(z_{k+1/2}, z_{k+1}) : 1 \le k \le K-1\}$, all of which lie in $\mathcal{E}_K$; thus $\tau_K^{(2K\text{-pair})}(L, \rho) \le \operatorname{LK}_K(L, \rho)$.

To prove the reverse inequality $\tau_K^{(2K\text{-pair})}(L, \rho) \ge \operatorname{LK}_K(L, \rho)$, fix any $L > 0$, $\rho \in (-\frac{1}{2L}, \frac{1}{L})$, and $K \ge 1$. Set
$$c := \frac{2}{\left(\frac{1}{L} + 2\rho\right) K} > 0, \qquad \gamma := \sqrt{\frac{1 + L\rho}{1 - L\rho}} > 0, \qquad \beta := \sqrt{\frac{6}{1 - L\rho}} > \gamma$$
(well-defined and strictly positive since $1 + L\rho > \frac{1}{2} > 0$, $1 - L\rho > 0$, and $6 > 1 + L\rho$). Construct the explicit 2D ensemble in $\mathbb{R}^2$ (embedded into $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$) by setting $z_* := (0, 0)$, $z_0 := (1, 0)$,
$$g_1 = g_2 = \dots = g_K := (c, 0),$$
$$g_{k+1/2} := \left(\frac{2k + 1}{2(k+1)} c,\; \frac{\beta c}{2(k+1)}\right) \qquad (k = 0, 1, \dots, K-1; \text{ with } g_0 := g_{1/2}),$$
and generating $z_{k+1/2}, z_{k+1}$ deterministically from $(z_0, g_0, \dots, g_{K-1/2})$ via (FEG). We verify **both** $\mathcal{L}_L \ge 0$ and $C_\rho \ge 0$ on every pair in $\mathcal{E}_K$:

1. **Pairs $(z_k, z_{k+1})$ ($1 \le k \le K-1$):** Since $g_{k+1} - g_k = (0, 0)$, both $C_\rho(z_k, z_{k+1}) = 0$ and $\mathcal{L}_L(z_k, z_{k+1}) = L^2 \|z_{k+1} - z_k\|^2 \ge 0$ hold trivially.
2. **Pairs $(z_0, z_1)$ and $(z_{k+1/2}, z_{k+1})$ ($0 \le k \le K-1$, recalling $z_{1/2} = z_0, g_{1/2} = g_0$):** Put $\delta_k := \frac{c}{2(k+1)}$. Using (Id-1) and $g_k = (c, 0)$ (for $k \ge 1$) or $k = 0$:
   $$L(z_{k+1} - z_{k+1/2}) = \frac{k}{k+1} g_k - g_{k+1/2} = \left(\frac{k}{k+1} c - \frac{2k+1}{2(k+1)} c,\; -\beta \delta_k\right) = (-\delta_k,\; -\beta \delta_k),$$
   $$g_{k+1} - g_{k+1/2} = \left(c - \frac{2k+1}{2(k+1)} c,\; -\beta \delta_k\right) = (+\delta_k,\; -\beta \delta_k).$$
   Therefore:
   - **Exact $L$-Lipschitz equality:**
     $$L^2 \|z_{k+1} - z_{k+1/2}\|^2 = \delta_k^2(1 + \beta^2) = \|g_{k+1} - g_{k+1/2}\|^2 \implies \mathcal{L}_L(z_{k+1/2}, z_{k+1}) = 0.$$
   - **Strict $\rho$-comonotonicity feasibility:**
     $$
     \begin{aligned}
     C_\rho(z_{k+1/2}, z_{k+1})
     &= \frac{1}{L}\big(-\delta_k^2 + \beta^2 \delta_k^2\big) - \rho\big(\delta_k^2 + \beta^2 \delta_k^2\big) \\
     &= \delta_k^2\left[\left(\frac{1}{L} - \rho\right)\beta^2 - \left(\frac{1}{L} + \rho\right)\right]
     = \delta_k^2 \cdot \frac{5 - L\rho}{L} > 0.
     \end{aligned}
     $$
3. **Pair $(z_*, z_K)$:** Compute both coordinates of $z_K$ by summing (Id-2) from $k = 0$ to $K - 1$:
   $$
   \begin{aligned}
   K(z_{K,1} - 1)
   &= -\frac{1}{L}\sum_{k=0}^{K-1}(k+1)\, g_{k+1/2,1} - 2\rho c \sum_{k=0}^{K-1} k \\
   &= -\frac{c}{2L}\sum_{k=0}^{K-1}(2k + 1) - \rho c K(K - 1)
   = -\frac{c K^2}{2L} - \rho c K(K - 1) \\
   &= -c K\left[\frac{K}{2}\left(\frac{1}{L} + 2\rho\right) - \rho\right],
   \end{aligned}
   $$
   $$K z_{K,2} = -\frac{1}{L}\sum_{k=0}^{K-1}(k+1)\, g_{k+1/2,2} = -\frac{1}{L}\sum_{k=0}^{K-1} \frac{\beta c}{2} = -\frac{K \beta c}{2L}.$$
   Dividing by $K$ and substituting $c = \frac{2}{(1/L + 2\rho) K}$ yields $z_K = \left(\rho c,\; -\frac{\beta c}{2L}\right)$. Hence:
   - **Exact $\rho$-comonotonicity equality:** $C_\rho(z_*, z_K) = \langle g_K, z_K \rangle - \rho\|g_K\|^2 = c(\rho c) - \rho c^2 = 0$.
   - **Strict $L$-Lipschitz feasibility:** Put $t := L\rho \in (-\frac{1}{2}, 1)$. Since $0 < (1 - t)^2(1 + t) \le \frac{32}{27} < \frac{3}{2}$ on $(-\frac{1}{2}, 1)$ (attaining its unique maximum on $[-1, 1]$ at $t = -\frac{1}{3}$), we have
     $$\mathcal{L}_L(z_*, z_K) = L^2\|z_K\|^2 - \|g_K\|^2 = c^2\left(t^2 + \frac{\beta^2}{4} - 1\right) = c^2\,\frac{3 - 2(1 - t)^2(1 + t)}{2(1 - t)} > 0.$$

Moreover, because $\beta$ appears exclusively in the second coordinate, every inner product between basis vectors depends only on $\beta^2 = \frac{6}{1 - L\rho} \in \mathbb{Q}(L, \rho)$, so the real rank-2 Gram matrix $G = P^T P \in \mathbb{Q}(L, \rho)^{(2K+1)\times(2K+1)}$ has entries that are rational functions of $(L, \rho)$ (and rational numbers whenever $L, \rho \in \mathbb{Q}$), is positive semidefinite of rank $2$, is feasible for both $\mathcal{L}_L \ge 0$ and $C_\rho \ge 0$ on every pair in $\mathcal{E}_K$, and satisfies $\|g_K\|^2 = c^2 = \operatorname{LK}_K(L, \rho)\|z_0 - z_*\|^2$. $\square$

---

## 8. Discussion and Comparison with Prior Work

1. **Direct Overlaps Credited.**
   - **Lee and Kim (NeurIPS 2021, Section 4.4 and Example 2):** The parameterized 2D quadratic family $f_{L,\rho}$ in Theorem 3 already appears in Section 4.4 of Lee and Kim (2021), and Example 2 establishes the monotone ($\rho = 0$, $K = 4\ell + 2$) slice. Theorem 3 derives the closed-form complex spectral formula (Spec-FEG) for all $(K, \rho) \in \mathbb{Z}_{\ge 1} \times (-\frac{1}{2L}, \frac{1}{L})$, proving exact attainment on the dense locus $\rho = \frac{1}{L}\cos(\frac{(2m+1)\pi}{3K})$ (including all odd $K$ at $\rho = \frac{1}{2L}$).
   - **Yoon, Suh, Nguyen, Ma, and Ying (`arXiv:2606.26077`, Section 4.3.1) and PEPFlow:** Section 4.3.1 of Yoon et al. presents the monotone ($\rho = 0$) FEG Lyapunov certificate on the same sparse support of Lipschitz and monotonicity pairs, and the accompanying `PEPFlow` artifact (`examples_peppy/feg/state/feg_relaxed.json`) reports a numerical sparse-relaxation value near $4/K^2$ at $K = 4, L = 1$. Theorem 4(c) supplies an exact closed-form rank-2 Gram witness establishing $\tau_K^{(2K\text{-pair})}(L, \rho) = \operatorname{LK}_K(L, \rho)$ across every $K \ge 1$ and $\rho \in (-\frac{1}{2L}, \frac{1}{L})$ and proves the sharp jump discontinuity down to $\frac{4}{D_K^2}$ at $\rho = \frac{1}{L}$.

2. **Exactness at $\rho = \frac{1}{L}$ vs. Halpern Iteration (Lee and Kim 2021, Section 4.3).**
   In Section 4.3 of Lee and Kim (2021), the authors compared FEG at $\rho = \frac{1}{L}$ (using their bound $\frac{4 L^2}{9 K^2}$) against the explicit Halpern iteration (Diakonikolas, *COLT 2020*, PMLR, pp. 1428–1451; Lieder, *Optimization Letters* 15(2):405–418, 2021), whose exact worst-case bound is $\frac{1}{\rho^2 (K+1)^2} = \frac{L^2}{(K+1)^2}$ for $K$ evaluations (or $\frac{L^2}{(2K+1)^2}$ for $2K$ evaluations). Theorem 1 sharpens FEG's exact rate from $\frac{4 L^2}{9 K^2}$ to $\frac{4 L^2}{(3K + 1)^2}$ for every $K \ge 1$ (e.g., improving the constant by $44\%$ at $K = 1$, $26.5\%$ at $K = 2$, and $19\%$ at $K = 3$), and extends this exact rate across the entire cocoercive regime $\rho \ge \frac{1}{L}$ as $\frac{4}{((1/L + 2\rho)K + 1/L)^2}$. In terms of operator evaluations ($2K$ queries for $K$ steps of FEG vs. $2K$ steps of Halpern), $\frac{4}{(3K+1)^2} > \frac{1}{(2K+1)^2}$ still holds for all $K \ge 1$ when $\rho = \frac{1}{L}$ (with ratio $\frac{4(2K+1)^2}{(3K+1)^2} \to \frac{16}{9}$), while at $K = 1$ the exact FEG value $\frac{L^2}{4}$ equals the 1-step Halpern value $\frac{L^2}{(1+1)^2} = \frac{L^2}{4}$ (matching because $z_{1/2} = z_0$ makes the first FEG step a single-query gradient step $z_1 = z_0 - \frac{1}{L} F z_0$).

3. **Exactness of the Enhanced Potential $\Psi_k$ vs. Lee–Kim's $V_k$.**
   The proof of Theorem 1 shows that adding the single nonnegative term $\frac{k}{2L}\|F z_k\|^2$ to Lee–Kim's potential $V_k$ eliminates every slack at $\rho \ge \frac{1}{L}$ while simultaneously proving the $2K$-pair structural barrier of Theorem 4(c): for any $\rho < \frac{1}{L}$, the coefficient $(\rho - \frac{1}{L})\|F z_{k+1} - F z_{k+1/2}\|^2$ flips sign, and Theorem 4(c) proves that **no** reweighting of the $2K$ pairs in $\mathcal{E}_K$ can beat $\operatorname{LK}_K(L, \rho)$.

4. **Verification.**
   All four theorems, all exact sum-of-squares identities, exact rational `LDL^T` factorizations, 1D Huber witnesses, 2D quadratic saddle-gradient witnesses in exact quadratic number fields $\mathbb{Q}(\sqrt{D})$, Theorem 4(a)–(b) induction bounds, Theorem 4(c) rank-2 Gram matrices over $\mathbb{Q}(L, \rho)$ (evaluated at rational $(L, \rho)$), and adversarial negative controls are verified with zero floating-point operations and zero `assert` statements in [verify.py](verify.py).
