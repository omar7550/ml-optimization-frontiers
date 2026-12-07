# Universal $\frac{3}{2}$ Convergence Ceiling, Exact Convex-Smooth Period-3 Frontier, Projective Attracting Cycles, and Optimal-Parameter Failure for Over-Relaxed Sinkhorn–Knopp

## 1. Problem Setting and Main Results

Let $m, n \ge 2$, let $K \in \mathbb{R}_{>0}^{m \times n}$ be a strictly positive kernel matrix, and let $a \in \Delta_m^\circ := \{p \in \mathbb{R}_{>0}^m : \mathbf{1}_m^\top p = 1\}$ and $b \in \Delta_n^\circ$ be strictly positive probability marginals. The entropic optimal transport / matrix scaling problem seeks positive scaling vectors $(u^*, v^*) \in \mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ (unique up to the scaling gauge $(u^*, v^*) \sim (t u^*, t^{-1} v^*)$, $t > 0$) satisfying
$$
u^* \circ (K v^*) = a, \qquad v^* \circ (K^\top u^*) = b,
$$
where $\circ$ denotes the Hadamard product (Sinkhorn & Knopp 1967; Franklin & Lorenz 1989; Knight 2008; Cuturi 2013; Peyré & Cuturi 2019). The **Over-Relaxed Sinkhorn–Knopp** (OR-Sinkhorn / Sinkhorn–SOR) iteration with constant relaxation parameter $\omega > 0$ (Thibault, Chizat, Dossal, & Papadakis 2021; Lehmann, von Renesse, Sambale, & Uschmajew 2022) updates
$$
u_{\ell+1} = u_\ell^{1-\omega} \circ \left(\frac{a}{K v_\ell}\right)^\omega, \qquad
v_{\ell+1} = v_\ell^{1-\omega} \circ \left(\frac{b}{K^\top u_{\ell+1}}\right)^\omega \qquad (\ell \ge 0),
\tag{OR-SK}
$$
with componentwise division and exponentiation. Observe that (OR-SK) commutes identically with the 1-parameter scaling gauge symmetry $(u, v) \mapsto (t u, t^{-1} v)$ ($t > 0$), which leaves the transport plan $P_\ell := \operatorname{diag}(u_\ell) K \operatorname{diag}(v_\ell)$ invariant. Passing to log-potentials $f_\ell := \ln u_\ell \in \mathbb{R}^m$, $g_\ell := \ln v_\ell \in \mathbb{R}^n$, the scaling gauge acts as $(f, g) \mapsto (f + c\mathbf{1}_m, g - c\mathbf{1}_n)$ ($c \in \mathbb{R}$), yielding the **1-parameter scaling-gauge quotient**
$$
\mathcal{Q}_{m, n} := (\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n) / \{(t u, t^{-1} v) : t > 0\}
\;\cong\; (\mathbb{R}^m \times \mathbb{R}^n) / \mathbb{R}(\mathbf{1}_m, -\mathbf{1}_n),
$$
of dimension $m + n - 1$, which is in smooth bijection with the space of positive rank-scaled matrices $\{P = \operatorname{diag}(u) K \operatorname{diag}(v) : (u, v) \in \mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n\}$. By contrast, the **two-scale compositional (log-ratio) quotient**
$$
\mathcal{C}^m \times \mathcal{C}^n := (\mathbb{R}^m / \mathbb{R}\mathbf{1}_m) \times (\mathbb{R}^n / \mathbb{R}\mathbf{1}_n),
$$
of dimension $m + n - 2$ equipped with the Hilbert projective semi-norm $\|z\|_H := \max_i z_i - \min_i z_i$, quotients out both independent additive shifts $(f + c_1\mathbf{1}_m, g + c_2\mathbf{1}_n)$ and is strictly coarser than $\mathcal{Q}_{m, n}$ (for example, $(2 u, v)$ has identical log-ratios to $(u, v)$ in $\mathcal{C}^m \times \mathcal{C}^n$ while doubling the transport plan $P$). In log-potentials, (OR-SK) takes the form
$$
f_{\ell+1} = (1 - \omega) f_\ell + \omega T_1(g_\ell), \qquad g_{\ell+1} = (1 - \omega) g_\ell + \omega T_2(f_{\ell+1}),
\tag{1}
$$
where $T_1(g)_i := \ln a_i - \ln\sum_{j=1}^n K_{ij} e^{g_j}$ and $T_2(f)_j := \ln b_j - \ln\sum_{i=1}^m K_{ij} e^{f_i}$.

**Lemma 1.1 (Skew-Product Contraction of the Total Log-Scale and Quotient Lift).**
*Fix any $\omega \in (0, 2)$. Decompose $f_\ell = \tilde{f}_\ell + \bar{f}_\ell \mathbf{1}_m$ and $g_\ell = \tilde{g}_\ell + \bar{g}_\ell \mathbf{1}_n$ using the shift-equivariant coordinates $\bar{f}_\ell := f_{\ell, 1}$ and $\bar{g}_\ell := g_{\ell, 1}$ (equivalently any fixed affine averages $\bar{f}_\ell = w_1^\top f_\ell$, $\bar{g}_\ell = w_2^\top g_\ell$ with $w_1^\top \mathbf{1}_m = w_2^\top \mathbf{1}_n = 1$), so that $\tilde{z}_\ell := (\tilde{f}_\ell, \tilde{g}_\ell)$ smoothly parameterizes $\mathcal{C}^m \times \mathcal{C}^n$ and the gauge-invariant **total log-scale** $\Sigma_\ell := \bar{f}_\ell + \bar{g}_\ell \in \mathbb{R}$ splits $\mathcal{Q}_{m, n} \cong (\mathcal{C}^m \times \mathcal{C}^n) \times \mathbb{R}$ with transport plan $P_{\ell, ij} = e^{\tilde{f}_{\ell, i} + \tilde{g}_{\ell, j} + \Sigma_\ell} K_{ij}$. Then:*
1. *One full step of (1) updates the scale pair $(\bar{f}_\ell, \bar{g}_\ell)^\top$ by the exact affine skew-product*
   $$
   \Sigma_{\ell+1} = (1 - \omega)^2 \Sigma_\ell + \Phi(\tilde{f}_\ell, \tilde{g}_\ell), \qquad
   \Phi(\tilde{f}_\ell, \tilde{g}_\ell) := \omega(1 - \omega)\overline{T_1(\tilde{g}_\ell)} + \omega \overline{T_2(\tilde{f}_{\ell+1})},
   \tag{1b}
   $$
   *where $\Phi$ is $C^\infty$ and depends **only** on the log-ratio state $\tilde{z}_\ell = (\tilde{f}_\ell, \tilde{g}_\ell) \in \mathcal{C}^m \times \mathcal{C}^n$.*
2. *Consequently, convergence $\tilde{z}_\ell \to \tilde{z}^*$ in $\mathcal{C}^m \times \mathcal{C}^n$ implies $\Sigma_\ell \to \Sigma^* := \frac{\Phi(\tilde{z}^*)}{1 - (1 - \omega)^2}$, hence convergence in $\mathcal{Q}_{m, n}$ and transport-plan convergence $P_\ell \to P^*$.*
3. *For $p = 3$ full steps, $\Sigma_{\ell+3} = (1 - \omega)^6 \Sigma_\ell + \Phi_3(\tilde{z}_\ell)$ is an affine contraction in $\Sigma$ with linear multiplier $(1 - \omega)^6 \in [0, 1)$ (strictly in $(0, 1)$ for $\omega \in (0, 2) \setminus \{1\}$) and smooth $\Phi_3$ depending only on $\tilde{z}_\ell$. Therefore every exponentially attracting period-3 cycle $(\tilde{z}^{(0)}, \tilde{z}^{(1)}, \tilde{z}^{(2)})$ in $\mathcal{C}^m \times \mathcal{C}^n$ with open basin $\mathcal{U} \subset \mathcal{C}^m \times \mathcal{C}^n$ lifts uniquely (via $\Sigma^{(0)} := \frac{\Phi_3(\tilde{z}^{(0)})}{1 - (1 - \omega)^6}$) to an **exponentially attracting period-3 cycle in the true gauge quotient $\mathcal{Q}_{m, n}$**, and hence to an **exponentially attracting period-3 transport-plan cycle** $(P^{(0)}, P^{(1)}, P^{(2)})$ (with pairwise distinct $P^{(k)}$) whose basin in $\mathcal{Q}_{m, n}$ is $\mathcal{U} \times \mathbb{R}$ and whose preimage in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ is the exact same nonempty open gauge-invariant subset $\pi^{-1}(\mathcal{U})$.*

*Proof.* Because $T_1(g + c\mathbf{1}_n) = T_1(g) - c\mathbf{1}_m$ and $T_2(f + c\mathbf{1}_m) = T_2(f) - c\mathbf{1}_n$, applying $\overline{(\cdot)}$ to (1) gives $\bar{f}_{\ell+1} = (1 - \omega)\bar{f}_\ell - \omega\bar{g}_\ell + \omega\overline{T_1(\tilde{g}_\ell)}$ and $\bar{g}_{\ell+1} = (1 - \omega)\bar{g}_\ell - \omega\bar{f}_{\ell+1} + \omega\overline{T_2(\tilde{f}_{\ell+1})}$, while $\tilde{f}_{\ell+1} = (1 - \omega)\tilde{f}_\ell + \omega(T_1(\tilde{g}_\ell) - \overline{T_1(\tilde{g}_\ell)}\mathbf{1}_m)$ depends only on $(\tilde{f}_\ell, \tilde{g}_\ell)$. In matrix form,
$$
\begin{pmatrix} \bar{f}_{\ell+1} \\ \bar{g}_{\ell+1} \end{pmatrix}
= L_{\mathrm{scale}}(\omega)\begin{pmatrix} \bar{f}_\ell \\ \bar{g}_\ell \end{pmatrix}
+ \begin{pmatrix} \omega \overline{T_1(\tilde{g}_\ell)} \\ -\omega^2 \overline{T_1(\tilde{g}_\ell)} + \omega \overline{T_2(\tilde{f}_{\ell+1})} \end{pmatrix}, \qquad
L_{\mathrm{scale}}(\omega) := \begin{pmatrix} 1 & 0 \\ -\omega & 1 - \omega \end{pmatrix}\begin{pmatrix} 1 - \omega & -\omega \\ 0 & 1 \end{pmatrix}
= \begin{pmatrix} 1 - \omega & -\omega \\ -\omega(1 - \omega) & 1 - \omega + \omega^2 \end{pmatrix}.
$$
Notice that $L_{\mathrm{scale}}(\omega)(1, -1)^\top = (1, -1)^\top$ (reflecting the scaling gauge) while $(1, 1) L_{\mathrm{scale}}(\omega) = (1 - \omega)^2 (1, 1)$; summing the two rows yields (1b) identically. Since $q := (1 - \omega)^2 \in [0, 1)$ for all $\omega \in (0, 2)$ and $\delta_\ell := \Phi(\tilde{z}_\ell) - \Phi(\tilde{z}^*) \to 0$ by continuity of $\Phi$ and $\tilde{z}_\ell \to \tilde{z}^*$, iterating $\Sigma_{\ell+1} - \Sigma^* = q(\Sigma_\ell - \Sigma^*) + \delta_\ell$ yields $|\Sigma_\ell - \Sigma^*| \le q^\ell |\Sigma_0 - \Sigma^*| + \sum_{j=0}^{\ell-1} q^{\ell-1-j} |\delta_j| \to 0$ (the discrete geometric convolution of a summable geometric kernel with a vanishing sequence), proving part (2). Iterating (1b) three times yields $\Sigma_{\ell+3} = (1 - \omega)^6 \Sigma_\ell + \Phi_3(\tilde{z}_\ell)$ with $\Phi_3(\tilde{z}) := (1 - \omega)^4 \Phi(\tilde{z}) + (1 - \omega)^2 \Phi(\widetilde{\mathcal{T}}(\tilde{z})) + \Phi(\widetilde{\mathcal{T}}^2(\tilde{z}))$, where $\widetilde{\mathcal{T}}$ is the induced 1-step map on $\mathcal{C}^m \times \mathcal{C}^n$. Thus the 3-step map $\mathcal{T}^3$ on $\mathcal{Q}_{m, n}$ is block triangular with fixed-point lift $\Sigma^{(0)} = \frac{\Phi_3(\tilde{z}^{(0)})}{1 - (1 - \omega)^6}$ and Jacobian spectrum $\operatorname{spec}(D\widetilde{\mathcal{T}}^3(\tilde{z}^{(0)})) \cup \{(1 - \omega)^6\}$ strictly inside the open unit disk. Moreover, for any $(\tilde{z}_0, \Sigma_0) \in \mathcal{U} \times \mathbb{R}$, exponential convergence $\|\tilde{z}_{3k} - \tilde{z}^{(0)}\| \le C\rho^k$ ($\rho < 1$) and smoothness of $\Phi_3$ imply $|\Sigma_{3(k+1)} - \Sigma^{(0)}| \le (1 - \omega)^6|\Sigma_{3k} - \Sigma^{(0)}| + L C \rho^k$, whence $|\Sigma_{3k} - \Sigma^{(0)}| = O((k+1)\max((1 - \omega)^6, \rho)^k) \to 0$ for every $\Sigma_0 \in \mathbb{R}$. The lifted transport plans $P^{(0)}, P^{(1)}, P^{(2)}$ are pairwise distinct because the row/column log-ratios of $P^{(k)} / K$ uniquely recover $\tilde{z}^{(k)} \in \mathcal{C}^m \times \mathcal{C}^n$. $\square$

Let the cross-ratio and **Birkhoff contraction ratio** of $K$ be
$$
\eta(K) := \max_{1 \le i,i' \le m,\, 1 \le j,j' \le n} \frac{K_{ij} K_{i'j'}}{K_{ij'} K_{i'j}} \ge 1, \qquad
\Lambda(K) := \frac{\sqrt{\eta(K)} - 1}{\sqrt{\eta(K)} + 1} \in [0, 1).
\tag{2}
$$
Let $\vartheta = \vartheta(K, a, b) \in [0, \Lambda(K)]$ denote the second largest singular value of $\operatorname{diag}(a^{-1/2}) P^* \operatorname{diag}(b^{-1/2})$, where $P^* = \operatorname{diag}(u^*) K \operatorname{diag}(v^*)$ is the unique optimal coupling.

**Background, Prior Art & Open Frontier.**
Thibault et al. (*Algorithms* 2021, Prop. 2 & Rem. 1) and Lehmann et al. (*Optim. Lett.* 2022, Thm. 1, eq. (4) & Thm. 3; `arXiv:2012.12562v3`) established:
- *Local convergence (Thibault et al. 2021, Prop. 2; Lehmann et al. 2022, Thm. 1, eq. (4)):* (OR-SK) converges locally linearly in the gauge quotient $\mathcal{Q}_{m, n}$ (equivalently, $P_\ell \to P^*$) around the optimal class $[(u^*, v^*)]$ for every $\omega \in (0, 2)$, with optimal local parameter $\omega_{\mathrm{opt}}(\vartheta) = \frac{2}{1 + \sqrt{1 - \vartheta^2}} \in [1, 2)$ and optimal local rate $\omega_{\mathrm{opt}} - 1 = \frac{1 - \sqrt{1-\vartheta^2}}{1 + \sqrt{1-\vartheta^2}}$. Thibault et al. (2021) also proved global convergence for an adaptive KL-descent variant and noted (Remark 1) that numerically estimating a joint global-convergence-and-acceleration parameter $\theta_0$ remained open.
- *Global convergence (Lehmann et al. 2022, Thm. 3):* For every $K \in \mathbb{R}_{>0}^{m \times n}$, constant-$\omega$ (OR-SK) converges globally in $\mathcal{C}^m \times \mathcal{C}^n$ (and hence in $\mathcal{Q}_{m, n}$ with $P_\ell \to P^*$ by Lemma 1.1) from every initialization whenever
$$
0 < \omega < \frac{2}{1 + \Lambda(K)}.
\tag{3}
$$
In operator scaling, Soma & Uschmajew (*Math. Program.* 2026, `arXiv:2410.14104v2`) generalized this Hilbert-metric global bound to $0 < \omega < \frac{2}{1 + \sqrt{\Lambda_1 \Lambda_2}}$ for geodesic over-relaxation, while Eisenmann, Soma, Tang, & Uschmajew (`arXiv:2603.12955v1`) studied numerical stability and local behavior. However, for any entropic optimal transport kernel $K = e^{-C/\varepsilon}$ whose cost matrix $C$ has a **nonzero cross-difference** $C_{ij} - C_{ij'} - C_{i'j} + C_{i'j'} \neq 0$ (i.e., non-additive/non-separable cost $C$, equivalently a **non-rank-1 Gibbs kernel** $K = e^{-C/\varepsilon}$), the stiff regime $\varepsilon \to 0^+$ drives $\eta(K) \to \infty$, $\Lambda(K) \to 1^-$, and $\frac{2}{1 + \Lambda(K)} \to 1^+$, collapsing the guaranteed constant-$\omega$ over-relaxation window to zero.

In discrete-time absolute stability theory, Heath, Carrasco, & de la Sen (*Automatica* 2015) constructed attracting saturation cycles for other second-order systems as counterexamples to the discrete-time Kalman conjecture, and Seiler & Carrasco (*IEEE Control Syst. Lett.* 2021, `arXiv:2009.02468v1`, Prop. 1) gave a general frequency-domain phase test for periodic trajectories of Lurye systems. As shown in Section 4, evaluating Seiler & Carrasco's period-3 phase test at $z = e^{2\pi i/3}$ for the OR-Sinkhorn linear plant $G = H_\omega$ yields $\operatorname{Re} G + \frac{1}{\Lambda} + \frac{|\operatorname{Im} G|}{\sqrt{3}} = \frac{1}{\Lambda} - \frac{\omega(\omega - 1)}{\omega^2 - 3\omega + 3}$, so the **sufficient existence direction of the scalar period-3 threshold** $L_3(\omega) := \frac{\omega^2 - 3\omega + 3}{\omega(\omega - 1)}$ (that $\Lambda \ge L_3(\omega)$ suffices for a scalar period-3 cycle) is a corollary of Seiler & Carrasco (2021, Prop. 1). Our distinct contributions are: (i) explicit closed-form clipped period-3 orbit formulas (including the equality boundary cycle at $\Lambda = L_3(\omega)$ for all $\omega \in [\frac{3}{2}, 2)$) and a local exponential attraction proof on $(L_3(\omega), 1]$; (ii) matching positive global Lyapunov / Popov IQC certificates establishing $\omega \in (0, \frac{3}{2}]$ universally for $\Lambda < 1$ and proving $\Lambda < L_3(\omega)$ is the exact frontier for the bounded convex-smooth class across $\omega \in [\frac{3}{2}, \frac{89}{50}]$; and (iii) the smooth Sinkhorn matrix-scaling realization (Theorem 4) with certified Banach-box attracting period-3 cycles in $\mathcal{Q}_{m, n}$ (and transport-plan space) in every dimension $m, n \ge 2$, including at $\omega_{\mathrm{opt}}$.

**Summary of Main Results.**
1. **Theorem 1 (Exact Sharpness of $\frac{2}{1+\Lambda}$ for General $\Lambda$-Contractions):** Over arbitrary $\Lambda$-contractive Banach pairs $(T_1, T_2)$ without order-reversal, $\omega < \frac{2}{1+\Lambda}$ is exact and cannot be improved: a $1\times 1$ skew-coupled linear $\Lambda$-contraction has spectral radius $= 1$ at $\omega = \frac{2}{1+\Lambda}$ and $> 1$ for every $\omega > \frac{2}{1+\Lambda}$.
2. **Theorem 2 (Universal $\omega \in (0, \frac{3}{2}]$ Global Convergence for $2 \times 2$ and Block-$2 \times 2$ $m \times n$ Over-Relaxed Sinkhorn):** Breaking the $\frac{2}{1+\Lambda} \to 1^+$ barrier by a universal parameter-free $+50\%$ over-relaxation ceiling, (OR-SK) converges globally (in $\mathcal{C}^m \times \mathcal{C}^n$, and hence in the gauge quotient $\mathcal{Q}_{m, n}$ with $P_\ell \to P^*$ by Lemma 1.1) from every $(u_0, v_0) \in \mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ for **every** $\omega \in (0, \frac{3}{2}]$, **every** Birkhoff ratio $\Lambda(K) \in [0, 1)$, and **every** positive marginal pair $(a, b)$ whenever $K$ is $2 \times 2$ or diagonally equivalent to a block-$2 \times 2$ $m \times n$ kernel. The proof combines:
   - an unconditional $2 \times 2$ positive-definite Circle Criterion quadratic Lyapunov function $P_{\mathrm{circ}}(\omega) \succ 0$ on $(1, 4 - 2\sqrt{2}]$ (holding even in arbitrary Hilbert spaces for unbounded time-varying $1/\Lambda$-cocoercive operators, with a direct two-step geometric contraction bound covering the endpoint $\omega = 4 - 2\sqrt{2}$), and
   - a single parameter-free two-lag Popov certificate $f_1 + \frac{1}{6} f_3$ certified globally on $[1, \frac{3}{2}] \times [-1, 1]$ by exact bivariate Bernstein positivity plus an explicit 3-square exact rational time-domain SOS identity at $\omega = \frac{3}{2}$.
3. **Theorem 3 (Exact Sharp Period-3 Frontier $\Lambda < L_3(\omega) = \frac{\omega^2 - 3\omega + 3}{\omega(\omega - 1)}$ for the Bounded Convex-Smooth Recurrence Class Beyond $\frac{3}{2}$):**
   - For all $\omega \in (1, 2)$, the 1-term Popov bound $\Lambda < \Lambda_{\mathrm{Popov}, 1}(\omega)$ in (13) certifies global convergence; on its **second branch** $\omega \in (4 - 2\sqrt{2}, 2)$, $\Lambda_{\mathrm{Popov}, 1}(\omega) = \frac{2(2-\omega)}{\omega\sqrt{\omega - 1}}$ strictly exceeds Lehmann et al.'s $\Lambda < \frac{2-\omega}{\omega}$ by the exact factor $\frac{2}{\sqrt{\omega - 1}} > 2$ (hitting $\Lambda = 1$ at $\omega_{\mathrm{Popov}} \approx 1.4839$, the unique real root of $\omega^3 - 5\omega^2 + 16\omega - 16 = 0$), while on the first branch $(1, 4 - 2\sqrt{2}]$ it already satisfies $\Lambda_{\mathrm{Popov}, 1}(\omega) > 1$.
   - Across the entire interval $\omega \in [\frac{3}{2}, \frac{89}{50}]$ (where $L_3(\omega)$ decreases from $1$ to $\frac{2071}{3471} \approx 0.5967$), the explicit closed-form 2-term certificate $f_1 + c_{32}(\omega)\, p_{3,2}$ (with $p_{3,2} = 2 f_3 + 3 b_2$ and $c_{32}(\omega) = \frac{2(\omega-1)(5\omega - \omega^2 - 5)}{90 - 120\omega + 64\omega^2 - 14\omega^3} > 0$) proves global convergence for every bounded trajectory of the normalized convex-smooth recurrence class ($F_0, F_1 \in \mathcal{F}_{0, \Lambda}(\mathcal{H})$ with $\nabla F_i(0) = 0$) and every $2 \times 2$ / block-$2 \times 2$ OR-Sinkhorn problem with $\Lambda < L_3(\omega) = \frac{\omega^2 - 3\omega + 3}{\omega(\omega - 1)}$.
   - **Exact Converse on the Bounded Convex-Smooth / Slope-Restricted Class ($0 \le f_i' \le \Lambda$):** For every $\omega \in [\frac{3}{2}, 2)$ and every $\Lambda \in [L_3(\omega), 1]$ (matching the sufficient scalar period-3 existence direction of Seiler & Carrasco 2021, Prop. 1), the explicit $1/\Lambda$-cocoercive clipped map $x \mapsto \Lambda\operatorname{clip}(x, -1, 1)$ admits an exact period-3 cycle: at equality $\Lambda = L_3(\omega)$ it produces the exact boundary clipped cycle $\left(\frac{1}{\omega - 1}, 1, 0\right)$ lying on the clipping kink (in particular, at the left endpoint $\omega = \frac{3}{2}$, $\Lambda = L_3(\frac{3}{2}) = 1$, $\alpha = \frac{5}{3}$, giving $(2, 1, 0)$), and for every $\omega \in (\frac{3}{2}, 2)$ and strict $\Lambda \in (L_3(\omega), 1]$ it lies strictly inside the smooth pieces and is exponentially attracting. Thus $\Lambda < L_3(\omega)$ is **exact and if-and-only-if** across the full closed interval $[\frac{3}{2}, \frac{89}{50}]$ for the bounded convex-smooth recurrence class (slope-restricted $0 \le f_i' \le \Lambda$), while for smooth Sinkhorn kernels Theorem 4 establishes failure sufficiently close to $\Lambda = 1$ at each fixed $\omega \in (\frac{3}{2}, 2)$.
4. **Theorem 4 (Universal Smooth Failure Beyond $\frac{3}{2}$ in ALL Dimensions $m, n \ge 2$ & Global Failure of $\omega_{\mathrm{opt}}$):**
   - For **every** matrix size $m, n \ge 2$ and **every** $\omega \in (\frac{3}{2}, 2)$, there exists an explicit strictly positive block-$2 \times 2$ kernel $K_a^{(m, n)} \in \mathbb{R}_{>0}^{m \times n}$ (with $\Lambda(K_a^{(m,n)})$ sufficiently close to $1$) and positive marginals $(p, q) \in \Delta_m^\circ \times \Delta_n^\circ$ for which constant-$\omega$ (OR-SK) possesses an **exponentially attracting period-3 limit cycle in the true 1-parameter scaling-gauge quotient $\mathcal{Q}_{m, n}$**—and hence an **exponentially attracting period-3 transport-plan cycle** $(P^{(0)}, P^{(1)}, P^{(2)})$—lifted uniquely from $\mathcal{C}^m \times \mathcal{C}^n$ via Lemma 1.1, whose basin of attraction has the same **nonempty open gauge-invariant preimage (of positive Lebesgue measure) in the positive orthant $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$**, proved rigorously via the Banach Contraction Mapping Theorem in an explicit closed-form Lyapunov norm $P(\omega) \succ 0$ around the partially saturated tropical orbit $(A(\omega), B(\omega), C(\omega))$. Thus **no universal (kernel-independent) global convergence threshold can exceed $\frac{3}{2}$ in any dimension $m, n \ge 2$**.
   - At $\bar{\alpha} = 1$, a second **fully saturated** period-3 limit cycle $(+1, +1, -1)$ bifurcates at the exact **golden ratio** $\omega = \varphi = \frac{1 + \sqrt{5}}{2}$ with 1-line diagonal contraction rate $(\omega - 1)^{3/2} < 1$. Instantiating at the exact rational kernel $a = 2^{-16}$ and exact rational fixed point $e^{x^*} = 2^8$ yields $\vartheta = \frac{16711935}{16777217} \approx 0.996109$ and $\omega_{\mathrm{opt}} \in \big[\frac{20000}{10882}, \frac{20000}{10881}\big] \subset (1.83789, 1.83807)$ inside a certified exact rational Banach contraction box, proving that **the locally optimal SOR parameter $\omega_{\mathrm{opt}}(K, a, b)$ itself converges to an exponentially attracting period-3 limit cycle in $\mathcal{Q}_{m, n}$ (equivalently, an exponentially attracting period-3 transport-plan cycle $(P^{(0)}, P^{(1)}, P^{(2)})$) whose basin has a nonempty open gauge-invariant preimage of positive Lebesgue measure in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ in every dimension $m, n \ge 2$**.
5. **Theorem 5 (Exact Speedup Law $\frac{\omega}{2 - \omega}$: $3\times$ vs. $1\times$ in the High-$\vartheta$ Regime):** As an algebraic consequence of the published local SOR spectral-radius formula (Thibault et al. 2021, Prop. 2; Lehmann et al. 2022, Thm. 1, eq. (4)), for every $\omega \in (1, 2)$ and $\vartheta \in (\frac{2\sqrt{\omega - 1}}{\omega}, 1)$, letting $r := \sqrt{\rho_{\mathrm{SOR}}(\omega, \vartheta)} \in (\sqrt{\omega - 1}, 1)$, we obtain the exact rational identity
$$
\frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = \frac{\omega^2 r^2}{r^2 - (\omega - 1)^2} > \frac{\omega}{2 - \omega}, \qquad
\lim_{\vartheta \to 1^-} \frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = \frac{\omega}{2 - \omega}.
$$
A nonzero cost cross-difference forces $\Lambda(K) \to 1^-$ as $\varepsilon \to 0^+$ (collapsing Lehmann et al.'s bound $\frac{2}{1 + \Lambda(K)} \to 1^+$), while the local contraction parameter $\vartheta = \sigma_2(M^*)$ approaches $1^-$ specifically for high-$\vartheta$ instances such as near-bijective / permutation-concentrated optimal plans (whereas non-separable costs with mismatched marginals need not drive $\vartheta \to 1^-$: e.g., $C = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ with $a = (\frac{3}{4}, \frac{1}{4})$, $b = (\frac{1}{4}, \frac{3}{4})$ has limiting plan $\begin{pmatrix} 1/4 & 1/2 \\ 0 & 1/4 \end{pmatrix}$ and $\vartheta \to \frac{1}{3}$ even while $\Lambda(K) \to 1^-$). Hence for high-$\vartheta$ instances as $\vartheta \to 1^-$ (forcing $\Lambda(K) \ge \vartheta \to 1^-$), Lehmann et al.'s $\omega < \frac{2}{1+\Lambda(K)}$ achieves asymptotically $1\times$ (vanishing) speedup, whereas our universal $\omega = \frac{3}{2}$ achieves a guaranteed $> 3\times$ spectral-gap ratio throughout Theorem 5's **high-$\vartheta$ regime** $\vartheta \in (\frac{2\sqrt{2}}{3}, 1)$ (while for well-conditioned instances $\vartheta \le \frac{2\sqrt{2}}{3}$, $\rho_{\mathrm{SOR}}(\frac{3}{2}, \vartheta) = \frac{1}{2}$ is constant, yielding spectral-gap ratio $\frac{1/2}{1-\vartheta^2}$—for instance $\frac{2}{3} < 1$ at $\vartheta = \frac{1}{2}$).

**Honest Scope Boundary.** Theorems 1, 4, and 5 hold for **all** $m, n \ge 2$. The positive global convergence guarantees of Theorems 2 and 3 are proved for all $2 \times 2$ positive kernels, all $m \times n$ block-$2 \times 2$ positive kernels (up to diagonal scaling), and arbitrary-dimensional Hilbert-space 2-block convex-smooth SOR iterations with bounded orbits and $\nabla F_0(0) = \nabla F_1(0) = 0$ (unconditionally without a boundedness hypothesis on $(0, 4 - 2\sqrt{2}]$). The exact if-and-only-if frontier $\Lambda < L_3(\omega)$ on $[\frac{3}{2}, \frac{89}{50}]$ is established for the bounded convex-smooth recurrence class (slope-restricted $0 \le f_i' \le \Lambda$), while for smooth Sinkhorn kernels Theorem 4 proves failure sufficiently close to $\Lambda = 1$ for every $\omega \in (\frac{3}{2}, 2)$. Whether general non-block-$2\times 2$ $m \times n$ positive kernels ($m, n \ge 3$) also converge globally across all $\omega \in (0, \frac{3}{2}]$ remains an open conjecture (consistent with numerical stress tests finding zero cycles across $3\times 3$–$5\times 5$ tropical instances for $\omega \le 1.49$).

---

## 2. Proof of Theorem 1 (Sharpness of $\frac{2}{1+\Lambda}$ for General $\Lambda$-Contractions)

**Theorem 1.** *Fix any $\Lambda \in (0, 1)$. For general $\Lambda$-Lipschitz maps $T_1 : Y \to X$, $T_2 : X \to Y$ between Banach spaces, the alternating over-relaxed iteration $x_{\ell+1} = (1-\omega) x_\ell + \omega T_1(y_\ell)$, $y_{\ell+1} = (1-\omega) y_\ell + \omega T_2(x_{\ell+1})$ converges globally for all $\omega \in (0, \frac{2}{1+\Lambda})$ (Lehmann et al. 2022, Thm. 3). Conversely, for every $\omega \ge \frac{2}{1+\Lambda}$, there exist linear $\Lambda$-Lipschitz maps $T_1, T_2 : \mathbb{R} \to \mathbb{R}$ with unique fixed point $(0, 0)$ for which the iteration fails to converge globally: it has a period-2 non-convergent orbit at $\omega = \frac{2}{1+\Lambda}$ and diverges exponentially for every $\omega > \frac{2}{1+\Lambda}$.*

*Proof.* Set $X = Y = \mathbb{R}$, $T_1(y) := +\Lambda y$, and $T_2(x) := -\Lambda x$. Clearly $|T_1(y) - T_1(y')| = \Lambda |y - y'|$ and $|T_2(x) - T_2(x')| = \Lambda |x - x'|$, and the unique fixed point satisfies $x = \Lambda y = -\Lambda^2 x \implies (x, y) = (0, 0)$. The iteration reads $(x_{\ell+1}, y_{\ell+1})^\top = M_{\mathrm{skew}}(\omega, \Lambda) (x_\ell, y_\ell)^\top$, where
$$
M_{\mathrm{skew}}(\omega, \Lambda)
= \begin{pmatrix} 1 & 0 \\ \omega\Lambda & 1 \end{pmatrix}^{-1} \begin{pmatrix} 1 - \omega & \omega\Lambda \\ 0 & 1 - \omega \end{pmatrix}
= \begin{pmatrix} 1 - \omega & \omega\Lambda \\ -\omega\Lambda(1 - \omega) & (1 - \omega) - \omega^2\Lambda^2 \end{pmatrix}.
$$
Its characteristic polynomial $p_{\mathrm{skew}}(\lambda) = \lambda^2 - \operatorname{tr}(M_{\mathrm{skew}})\lambda + \det(M_{\mathrm{skew}})$ has $\operatorname{tr}(M_{\mathrm{skew}}) = 2(1 - \omega) - \omega^2\Lambda^2$ and $\det(M_{\mathrm{skew}}) = (1 - \omega)^2$. Evaluating at $\lambda = -1$:
$$
p_{\mathrm{skew}}(-1)
= 1 + 2(1 - \omega) - \omega^2\Lambda^2 + (1 - \omega)^2
= (2 - \omega)^2 - \omega^2\Lambda^2
= \big(2 - (1 + \Lambda)\omega\big)\big(2 - (1 - \Lambda)\omega\big).
$$
- At $\omega = \frac{2}{1 + \Lambda}$, $p_{\mathrm{skew}}(-1) = 0$, so $\lambda = -1$ is an exact eigenvalue with eigenvector $v = (1, -1)^\top$: indeed $x_1 = (1 - \omega) - \omega\Lambda = 1 - \omega(1 + \Lambda) = -1$ and $y_1 = -(1 - \omega) + \omega\Lambda = +1$, giving the exact non-convergent period-2 orbit $(1, -1) \leftrightarrow (-1, 1)$.
- For $\omega \in (\frac{2}{1+\Lambda}, \frac{2}{1-\Lambda})$, we have $2 - (1 + \Lambda)\omega < 0$ and $2 - (1 - \Lambda)\omega > 0$, so $p_{\mathrm{skew}}(-1) < 0$. Since $p_{\mathrm{skew}}(\lambda) \to +\infty$ as $\lambda \to -\infty$, $p_{\mathrm{skew}}$ has a real root $\lambda_- < -1$, yielding exponential divergence $|x_\ell| + |y_\ell| = \Theta(|\lambda_-|^\ell) \to \infty$.
- For $\omega \ge \frac{2}{1-\Lambda}$, $\omega > 2$, so $\det(M_{\mathrm{skew}}) = (1 - \omega)^2 > 1$ and hence $\rho(M_{\mathrm{skew}}) \ge |1 - \omega| > 1$, again yielding exponential divergence. $\square$

---

## 3. Exact 1D Monotone Reduction and Proof of Theorem 2

### 3.1 Lemma 2.1 (Exact 1D Reduction and Uniform Boundedness)

**Lemma 2.1.** *Let $K \in \mathbb{R}_{>0}^{2 \times 2}$ with Birkhoff ratio $\Lambda = \Lambda(K) \in [0, 1)$, let $(a, b) \in \Delta_2^\circ \times \Delta_2^\circ$, and let $\omega \in (0, 2)$. Relabeling rows if necessary so that $K_{11} K_{22} \ge K_{12} K_{21}$, define*
$$
a_K := \sqrt{\frac{K_{12} K_{21}}{K_{11} K_{22}}} \in (0, 1], \qquad
\sigma_u := \frac{1}{2}\ln\frac{K_{11} K_{12}}{K_{21} K_{22}}, \qquad
\sigma_v := \frac{1}{2}\ln\frac{K_{11} K_{21}}{K_{12} K_{22}},
$$
*and $s_\ell := \ln\frac{u_{\ell, 1}}{u_{\ell, 2}} + \sigma_u$, $t_\ell := \ln\frac{v_{\ell, 1}}{v_{\ell, 2}} + \sigma_v$. Then:*
1. $\Lambda(K) = \frac{1 - a_K}{1 + a_K}$.
2. *Setting $\alpha := \ln(a_1/a_2)$, $\beta := \ln(b_1/b_2)$, and $f_{a_K}(x) := \ln\!\left(\frac{e^x + a_K}{1 + a_K e^x}\right)$, the OR-Sinkhorn iterates satisfy*
$$
s_{\ell+1} = (1 - \omega) s_\ell + \omega\big(\alpha - f_{a_K}(t_\ell)\big), \qquad
t_{\ell+1} = (1 - \omega) t_\ell + \omega\big(\beta - f_{a_K}(s_{\ell+1})\big).
\tag{4}
$$
3. *The map $f_{a_K}$ is $C^\infty$, strictly odd ($f_{a_K}(-x) = -f_{a_K}(x)$), bounded ($|f_{a_K}(x)| < \ln(1/a_K)$ for all $x \in \mathbb{R}$ when $a_K < 1$, and $f_1 \equiv 0$), and satisfies*
$$
0 \le f_{a_K}'(x) = \frac{(1 - a_K^2) e^x}{(e^x + a_K)(1 + a_K e^x)} \le \frac{1 - a_K}{1 + a_K} = \Lambda(K) \qquad \forall x \in \mathbb{R},
\tag{5}
$$
*with equality at $x = 0$.*
4. *Shifting to the unique fixed point $(s^*, t^*)$ solving $s^* = \alpha - f_{a_K}(t^*)$, $t^* = \beta - f_{a_K}(s^*)$, the interleaved half-step error sequence $e_{2\ell} := s_\ell - s^*$, $e_{2\ell+1} := t_\ell - t^*$ satisfies*
$$
e_{n+1} = (1 - \omega) e_{n-1} - \omega g_n, \qquad g_n := F_{n \bmod 2}'(e_n) \qquad (n \ge 1),
\tag{6}
$$
*where $F_0(e) := \int_0^e \big(f_{a_K}(s^* + \tau) - f_{a_K}(s^*)\big)\,d\tau$ and $F_1(e) := \int_0^e \big(f_{a_K}(t^* + \tau) - f_{a_K}(t^*)\big)\,d\tau$ belong to $\mathcal{F}_{0, \Lambda}(\mathbb{R})$ with $F_i(0) = F_i'(0) = 0$ and $|g_n| \le 2\ln(1/a_K)$.*
5. *For every $\omega \in (0, 2)$, the sequence $(e_n)_{n \ge 0}$ is uniformly bounded:*
$$
\sup_{n \ge 0} |e_n| \le R := \max\!\left(|e_0|,\, |e_1|,\, \frac{2\omega \ln(1/a_K)}{1 - |1 - \omega|}\right) < \infty.
\tag{7}
$$

*Proof.* (1) Since $K_{11} K_{22} \ge K_{12} K_{21}$, $\eta(K) = \frac{K_{11} K_{22}}{K_{12} K_{21}} = a_K^{-2}$, so $\Lambda(K) = \frac{a_K^{-1} - 1}{a_K^{-1} + 1} = \frac{1 - a_K}{1 + a_K}$.
(2) Writing $r_\ell = v_{\ell,1}/v_{\ell,2} = e^{t_\ell - \sigma_v}$ with $e^{\sigma_v} = \sqrt{\frac{K_{11} K_{21}}{K_{12} K_{22}}}$ and $e^{\sigma_u} = \sqrt{\frac{K_{11} K_{12}}{K_{21} K_{22}}}$,
$$
\frac{K_{11} r_\ell + K_{12}}{K_{21} r_\ell + K_{22}}
= \frac{K_{12}}{K_{22}} \cdot \frac{a_K^{-1} e^{t_\ell} + 1}{a_K e^{t_\ell} + 1}
= \frac{K_{12}}{K_{22}} a_K^{-1} \frac{e^{t_\ell} + a_K}{1 + a_K e^{t_\ell}}
= e^{\sigma_u} \frac{e^{t_\ell} + a_K}{1 + a_K e^{t_\ell}}.
$$
Substituting into $\ln\frac{u_{\ell+1,1}}{u_{\ell+1,2}} = (1 - \omega)\ln\frac{u_{\ell,1}}{u_{\ell,2}} + \omega\ln\frac{a_1}{a_2} - \omega\ln\frac{K_{11}r_\ell + K_{12}}{K_{21}r_\ell + K_{22}}$ and adding $\sigma_u$ to both sides:
$$
s_{\ell+1} = (1 - \omega)(s_\ell - \sigma_u) + \omega\alpha - \omega\sigma_u - \omega f_{a_K}(t_\ell) + \sigma_u = (1 - \omega) s_\ell + \omega\big(\alpha - f_{a_K}(t_\ell)\big),
$$
since $-(1-\omega)\sigma_u - \omega\sigma_u + \sigma_u = 0$. The $t_{\ell+1}$ equation follows identically by transposing $K$ (which exchanges $K_{12} \leftrightarrow K_{21}$ and hence $\sigma_u \leftrightarrow \sigma_v$).
(3) Direct differentiation gives $f_{a_K}'(x) = \frac{e^x}{e^x + a_K} - \frac{a_K e^x}{1 + a_K e^x} = \frac{(1 - a_K^2) e^x}{(e^x + a_K)(1 + a_K e^x)}$. By AM-GM on $e^x + e^{-x} \ge 2$,
$$
\frac{(e^x + a_K)(1 + a_K e^x)}{e^x} = a_K(e^x + e^{-x}) + (1 + a_K^2) \ge 2 a_K + 1 + a_K^2 = (1 + a_K)^2,
$$
so $0 \le f_{a_K}'(x) \le \frac{1 - a_K^2}{(1 + a_K)^2} = \frac{1 - a_K}{1 + a_K} = \Lambda(K)$. For $a_K < 1$, strict monotonicity and $\lim_{x \to \pm\infty} f_{a_K}(x) = \pm\ln(1/a_K)$ give $|f_{a_K}(x)| < \ln(1/a_K)$.
(4) Existence and uniqueness of $(s^*, t^*)$ follow from the Banach contraction $s \mapsto \alpha - f_{a_K}(\beta - f_{a_K}(s))$ with Lipschitz constant $\Lambda^2 < 1$. Subtracting the fixed-point equations from (4) yields (6) with $|g_n| \le |f_{a_K}(\cdot)| + |f_{a_K}(\cdot)| \le 2\ln(1/a_K)$.
(5) From (6), $|e_{n+1}| \le |1 - \omega| |e_{n-1}| + 2\omega\ln(1/a_K)$. Since $|1 - \omega| < 1$ for $\omega \in (0, 2)$, induction on $n$ immediately yields (7). $\square$

### 3.2 Theorem 2 (Universal Global Convergence on $\omega \in (0, \frac{3}{2}]$)

**Theorem 2.**
*(a) (Unconditional Circle-Criterion Lyapunov in Arbitrary Hilbert Spaces.) Let $\mathcal{H}$ be any real Hilbert space, let $\Lambda \in [0, 1)$, and let $(e_n)_{n \ge 0} \subset \mathcal{H}$ satisfy $e_{n+1} = (1 - \omega) e_{n-1} - \omega g_n$ (no boundedness assumption is required). If $\Lambda = 0$ and $g_n \equiv 0$, then $e_{n+1} = (1 - \omega) e_{n-1}$ contracts geometrically ($\|e_n\| = |1 - \omega|^{\lfloor n/2 \rfloor}\|e_{n \bmod 2}\| \to 0$) for every $\omega \in (0, 2)$. Now assume $\Lambda \in (0, 1)$ and that $g_n \in \mathcal{H}$ satisfies the time-varying sector inequality $\langle g_n, e_n \rangle \ge \frac{1}{\Lambda}\|g_n\|^2$ (which holds for every $g_n = B_n(e_n)$ with $B_n$ $1/\Lambda$-cocoercive and $B_n(0) = 0$). Then for every $\omega \in (1, 4 - 2\sqrt{2}]$ (where $4 - 2\sqrt{2} \approx 1.17157$), the quadratic Lyapunov function $V(e_{n-1}, e_n) := r(\omega)\|e_{n-1}\|^2 + 2 q(\omega)\langle e_{n-1}, e_n \rangle + p(\omega)\|e_n\|^2$ with*
$$
r(\omega) := \frac{(\omega - 1)(2 - \omega)}{\omega^2}, \qquad
q(\omega) := \frac{(\omega - 1)(4 - \omega)}{2\omega^2}, \qquad
p(\omega) := \frac{-\omega^2 + 6\omega - 4}{2\omega^2}
\tag{8}
$$
*is strictly positive definite ($\det P(\omega) = \frac{(\omega - 1)(\omega^2 - 7\omega + 8)}{4\omega^3} > 0$) and satisfies the exact one-step identity*
$$
V(e_{n-1}, e_n) - V(e_n, e_{n+1})
= \left(\frac{1}{\Lambda} - 1\right)\|g_n\|^2
+ \left(\langle g_n, e_n \rangle - \frac{1}{\Lambda}\|g_n\|^2\right)
+ \frac{\omega - 1}{\omega^2}\|e_{n+1} + 2 e_n + e_{n-1}\|^2
+ \frac{\omega^2 - 8\omega + 8}{2\omega^2}\|e_{n+1} + e_n\|^2
\ge 0.
\tag{9}
$$
*Moreover, for every $\omega \in (1, 4 - 2\sqrt{2}]$ (including the endpoint $\omega = 4 - 2\sqrt{2}$, where the last coefficient vanishes and one-step decrease can be zero) and every $\Lambda \in (0, 1)$, $V$ satisfies the strict two-step geometric contraction*
$$
V(e_{n+1}, e_{n+2}) \le \big(1 - \gamma_2(\omega, \Lambda)\big) V(e_{n-1}, e_n), \qquad
\gamma_2(\omega, \Lambda) := \frac{(\omega - 1)\omega^2(1 - \Lambda)}{6\big(1 - \Lambda + 6\Lambda(\omega - 1)\big)} \in (0, 1),
\tag{9b}
$$
*and consequently $\|e_n\| \to 0$ geometrically (R-linearly).*

*(b) (Universal $\omega \in (0, \frac{3}{2}]$ Global Convergence for $2 \times 2$ Over-Relaxed Sinkhorn.) For every strictly positive $2 \times 2$ kernel $K \in \mathbb{R}_{>0}^{2 \times 2}$ (arbitrary Birkhoff ratio $\Lambda(K) \in [0, 1)$), every positive marginal pair $(a, b) \in \Delta_2^\circ \times \Delta_2^\circ$, every initialization $(u_0, v_0) \in \mathbb{R}_{>0}^2 \times \mathbb{R}_{>0}^2$, and every constant relaxation parameter $\omega \in (0, \frac{3}{2}]$, the OR-Sinkhorn iterates (OR-SK) converge globally to $[(u^*, v^*)]$ in $\mathcal{C}^2 \times \mathcal{C}^2$ (and hence in $\mathcal{Q}_{2, 2}$ with $P_\ell \to P^*$ by Lemma 1.1). More generally, the same holds for any bounded trajectory of (6) in an arbitrary real Hilbert space $\mathcal{H}$ with $F_0, F_1 \in \mathcal{F}_{0, \Lambda}(\mathcal{H})$, $\Lambda \in [0, 1)$, normalized by $\nabla F_0(0) = \nabla F_1(0) = 0$ (and without loss of generality $F_0(0) = F_1(0) = 0$; note that without $\nabla F_i(0) = 0$, $F_0(x) = F_1(x) = x$ admits the constant bounded trajectory $e_n \equiv -1$, which fails to converge to zero).*

*(c) (Block-$2 \times 2$ $m \times n$ Extension.) Let $m, n \ge 2$ and let $K \in \mathbb{R}_{>0}^{m \times n}$ be diagonally equivalent to a $2 \times 2$ block-constant positive matrix (i.e. there exist partitions $\{1, \dots, m\} = I_1 \sqcup I_2$, $\{1, \dots, n\} = J_1 \sqcup J_2$, positive scalings $d \in \mathbb{R}_{>0}^m$, $c \in \mathbb{R}_{>0}^n$, and $\widetilde{K} \in \mathbb{R}_{>0}^{2 \times 2}$ such that $K_{ij} = d_i c_j \widetilde{K}_{b(i), c(j)}$). Then for every $(a, b) \in \Delta_m^\circ \times \Delta_n^\circ$, every $(u_0, v_0) \in \mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$, and every $\omega \in (0, \frac{3}{2}]$, (OR-SK) converges globally to $[(u^*, v^*)]$ in $\mathcal{C}^m \times \mathcal{C}^n$ (and hence in $\mathcal{Q}_{m, n}$ with $P_\ell \to P^*$ by Lemma 1.1).*

*Proof of (a).* When $\Lambda = 0$ and $g_n \equiv 0$, $e_{n+1} = (1 - \omega) e_{n-1}$ gives $\|e_n\| = |1 - \omega|^{\lfloor n/2 \rfloor}\|e_{n \bmod 2}\| \to 0$ geometrically for every $\omega \in (0, 2)$. Assume now $\Lambda \in (0, 1)$ and $\omega \in (1, 4 - 2\sqrt{2}]$. Then $\omega - 1 > 0$, $2 - \omega > 0$, $\omega^2 - 8\omega + 8 \ge 0$, and $\omega^2 - 7\omega + 8 = (\omega^2 - 8\omega + 8) + \omega > 0$, so $r(\omega) > 0$ and $\det P(\omega) = p(\omega) r(\omega) - q(\omega)^2 = \frac{(\omega - 1)(\omega^2 - 7\omega + 8)}{4\omega^3} > 0$, proving $P(\omega) \succ 0$. Substituting $g_n = \frac{(1 - \omega) e_{n-1} - e_{n+1}}{\omega}$ into both sides of (9) yields a quadratic form in $(e_{n-1}, e_n, e_{n+1})$ whose six symmetric coefficients match identically:
- $\|e_{n-1}\|^2$: $r(\omega) = \frac{(\omega - 1)(2 - \omega)}{\omega^2} = -\frac{(1-\omega)^2}{\omega^2} + \frac{\omega - 1}{\omega^2}$;
- $\|e_n\|^2$: $p(\omega) - r(\omega) = \frac{(-\omega^2 + 6\omega - 4) + (2\omega^2 - 6\omega + 4)}{2\omega^2} = \frac{1}{2} = \frac{4(\omega - 1)}{\omega^2} + \frac{\omega^2 - 8\omega + 8}{2\omega^2}$;
- $\|e_{n+1}\|^2$: $-p(\omega) = \frac{\omega^2 - 6\omega + 4}{2\omega^2} = -\frac{1}{\omega^2} + \frac{\omega - 1}{\omega^2} + \frac{\omega^2 - 8\omega + 8}{2\omega^2}$;
- $2\langle e_{n-1}, e_n\rangle$: $q(\omega) = \frac{(\omega - 1)(4 - \omega)}{2\omega^2} = -\frac{\omega - 1}{2\omega} + \frac{2(\omega - 1)}{\omega^2}$;
- $2\langle e_n, e_{n+1}\rangle$: $-q(\omega) = -\frac{(\omega - 1)(4 - \omega)}{2\omega^2} = -\frac{1}{2\omega} + \frac{2(\omega - 1)}{\omega^2} + \frac{\omega^2 - 8\omega + 8}{2\omega^2}$;
- $2\langle e_{n-1}, e_{n+1}\rangle$: $0 = -\frac{\omega - 1}{\omega^2} + \frac{\omega - 1}{\omega^2}$.

At the endpoint $\omega = 4 - 2\sqrt{2}$, the coefficient $\frac{\omega^2 - 8\omega + 8}{2\omega^2}$ vanishes, and the configuration $g_n = 0$, $e_{n-1} = 1$, $e_n = -\frac{2 - \omega}{2}$ (which gives $e_{n+1} = 1 - \omega$ and $e_{n+1} + 2 e_n + e_{n-1} = 0$) achieves zero one-step decrease in (9). To establish strict geometric contraction uniformly across $(1, 4 - 2\sqrt{2}]$ including $\omega = 4 - 2\sqrt{2}$, sum (9) over two consecutive steps $n$ and $n+1$ and drop the nonnegative sector-excess and $\|e_{k+1} + e_k\|^2$ terms:
$$
V(e_{n-1}, e_n) - V(e_{n+1}, e_{n+2})
\ge \left(\frac{1}{\Lambda} - 1\right)\big(\|g_n\|^2 + \|g_{n+1}\|^2\big)
+ \frac{\omega - 1}{\omega^2}\big(\|r_1\|^2 + \|r_2\|^2\big),
$$
where substituting $e_{n+1} = (1 - \omega) e_{n-1} - \omega g_n$ and $e_{n+2} = (1 - \omega) e_n - \omega g_{n+1}$ gives
$$
\begin{pmatrix} r_1 \\ r_2 \end{pmatrix}
:= \begin{pmatrix} e_{n+1} + 2 e_n + e_{n-1} \\ e_{n+2} + 2 e_{n+1} + e_n \end{pmatrix}
= A(\omega)\begin{pmatrix} e_{n-1} \\ e_n \end{pmatrix} - \omega B\begin{pmatrix} g_n \\ g_{n+1} \end{pmatrix}, \qquad
A(\omega) := \begin{pmatrix} 2 - \omega & 2 \\ 2(1 - \omega) & 2 - \omega \end{pmatrix}, \quad
B := \begin{pmatrix} 1 & 0 \\ 2 & 1 \end{pmatrix}.
$$
Setting $u := (e_{n-1}, e_n) \in \mathcal{H}^2$ and $G := (g_n, g_{n+1}) \in \mathcal{H}^2$, observe:
1. $\det A(\omega) = (2 - \omega)^2 + 4(\omega - 1) = \omega^2 > 0$ identically; in particular, if both consecutive gradients vanish ($g_n = g_{n+1} = 0$), the $2 \times 2$ linear system $r_1 = r_2 = 0$ has determinant $\omega^2 > 0$ and forces $u = 0$.
2. For any $\tau \in (0, 1)$, $\|A(\omega) u - \omega B G\|^2 \ge \tau \|A(\omega) u\|^2 - \frac{\tau}{1 - \tau}\omega^2 \|B G\|^2$ (since the difference equals $(1 - \tau)\|A(\omega) u - \frac{\omega}{1 - \tau} B G\|^2 \ge 0$). Moreover, $6 I_2 - B^\top B = \begin{pmatrix} 1 & -2 \\ -2 & 5 \end{pmatrix} \succ 0$, so $\|B G\|^2 \le 6\|G\|^2$. Choosing $\tau := \frac{1 - \Lambda}{1 - \Lambda + 6\Lambda(\omega - 1)} \in (0, 1)$ gives $\frac{\omega - 1}{\omega^2}\cdot\frac{\tau}{1 - \tau}\cdot 6\omega^2 = \frac{1}{\Lambda} - 1$, canceling the $\|G\|^2$ term with nonnegative remainder:
   $$
   V(e_{n-1}, e_n) - V(e_{n+1}, e_{n+2}) \ge \frac{\omega - 1}{\omega^2}\,\tau\,\|A(\omega) u\|^2.
   $$
3. The symmetric PD matrix $S(\omega) := A(\omega)^\top A(\omega)$ has $\det S(\omega) = (\det A(\omega))^2 = \omega^4$ and $\operatorname{tr} S(\omega) = 2(2 - \omega)^2 + 4(\omega - 1)^2 + 4 = 6\omega^2 - 16\omega + 16 = 6(\omega - \frac{4}{3})^2 + \frac{16}{3} \le 6$ on $[1, \frac{4}{3}] \supset (1, 4 - 2\sqrt{2}]$, so $\lambda_{\min}(S(\omega)) > \frac{\det S(\omega)}{\operatorname{tr} S(\omega)} \ge \frac{\omega^4}{6}$. Meanwhile, $\operatorname{tr} P(\omega) = \frac{-3\omega^2 + 12\omega - 8}{2\omega^2} = 1 - \frac{5(\omega - 6/5)^2 + 4/5}{2\omega^2} < 1$, so $\lambda_{\max}(P(\omega)) < 1$ and $V(e_{n-1}, e_n) \le \|u\|^2$.
Combining these bounds gives $V(e_{n-1}, e_n) - V(e_{n+1}, e_{n+2}) \ge \frac{\omega - 1}{\omega^2}\tau\frac{\omega^4}{6}\|u\|^2 \ge \gamma_2(\omega, \Lambda) V(e_{n-1}, e_n)$, which is (9b). Since $V \ge 0$, $\gamma_2(\omega, \Lambda) < 1$ and $P(\omega) \succ 0$ implies $\|e_n\| \to 0$ geometrically.

*Proof of (b).* For $\omega \in (0, 1]$ and any $\Lambda \in [0, 1)$ in an arbitrary real Hilbert space $\mathcal{H}$, $\nabla F_i(0) = 0$ gives $\|g_n\| = \|\nabla F_{n \bmod 2}(e_n)\| \le \Lambda \|e_n\|$, so with $1 - \omega \ge 0$ and $\rho := 1 - \omega(1 - \Lambda) \in [0, 1)$,
$$
\|e_{n+1}\| \le (1 - \omega)\|e_{n-1}\| + \omega\Lambda\|e_n\| \le \rho\max(\|e_{n-1}\|, \|e_n\|),
$$
and applying the same bound at $n + 1$ gives $\|e_{n+2}\| \le (1 - \omega)\|e_n\| + \omega\Lambda\rho\max(\|e_{n-1}\|, \|e_n\|) \le \rho\max(\|e_{n-1}\|, \|e_n\|)$. Thus $\max(\|e_{n-1}\|, \|e_n\|)$ contracts geometrically by $1 - \omega(1 - \Lambda) < 1$ every two steps (unconditionally, without needing boundedness), proving $\|e_n\| \to 0$. For $\Lambda = 0$, $\nabla F_i(0) = 0$ implies $g_n \equiv 0$ and $e_{n+1} = (1 - \omega) e_{n-1} \to 0$ geometrically for all $\omega \in (0, 2)$. Fix now $\omega \in [1, \frac{3}{2}]$ and $\Lambda \in (0, 1)$, and let $(e_n)_{n \ge 0}$ be any bounded trajectory of (6) with $\|e_n\| \le R$ (automatic for $2 \times 2$ OR-Sinkhorn by Lemma 2.1(5)) and $F_0, F_1 \in \mathcal{F}_{0, \Lambda}(\mathcal{H})$ satisfying $F_i(0) = 0$, $\nabla F_i(0) = 0$ (hence $F_i(x) \ge 0$ and $\|\nabla F_i(x)\| \le \Lambda \|x\|$ for all $x \in \mathcal{H}$).

Because $F_0, F_1 \in \mathcal{F}_{0, \Lambda}(\mathcal{H})$ with $g_n = \nabla F_{n \bmod 2}(e_n)$, the standard co-coercivity / descent-interpolation inequality $F_i(y) - F_i(x) \ge \langle \nabla F_i(x), y - x \rangle + \frac{1}{2\Lambda}\|\nabla F_i(y) - \nabla F_i(x)\|^2$ applied at lags $2$ and $6$ (which preserve parity $n \bmod 2$) yields, for every $n \ge 1$:
$$
F_{n \bmod 2}(e_{n+2}) - F_{n \bmod 2}(e_n) \ge \langle g_n, e_{n+2} - e_n \rangle + \frac{1}{2\Lambda}\|g_{n+2} - g_n\|^2,
$$
$$
F_{n \bmod 2}(e_{n+6}) - F_{n \bmod 2}(e_n) \ge \langle g_n, e_{n+6} - e_n \rangle + \frac{1}{2\Lambda}\|g_{n+6} - g_n\|^2.
$$
Define the finite-window potential $\Phi_n := \sum_{j=0}^1 F_{(n+j)\bmod 2}(e_{n+j}) + \frac{1}{6}\sum_{j=0}^5 F_{(n+j)\bmod 2}(e_{n+j}) \ge 0$, and for any $L > 0$ define
$$
R_n^{(L)} := \left(\langle g_n, e_{n+2} - e_n \rangle + \frac{1}{2L}\|g_{n+2} - g_n\|^2\right) + \frac{1}{6}\left(\langle g_n, e_{n+6} - e_n \rangle + \frac{1}{2L}\|g_{n+6} - g_n\|^2\right).
$$
Then $\Phi_{n+1} - \Phi_n \ge R_n^{(\Lambda)}$ for all $n \ge 1$, and $R_n^{(\Lambda)} - R_n^{(1)} = \left(\frac{1}{2\Lambda} - \frac{1}{2}\right)\!\left(\|g_{n+2} - g_n\|^2 + \frac{1}{6}\|g_{n+6} - g_n\|^2\right)$.

Fix any $N \ge 10$, and define the zero-padded finite sequence $\tilde{e}_n := e_n$ for $0 \le n \le N$ and $\tilde{e}_n := 0$ otherwise, with $\tilde{g}_n := \frac{(1 - \omega)\tilde{e}_{n-1} - \tilde{e}_{n+1}}{\omega}$ for all $n \in \mathbb{Z}$. Note that $\tilde{g}_n = g_n$ for $1 \le n \le N - 1$, so $\tilde{R}_n^{(1)} = R_n^{(1)}$ for every $1 \le n \le N - 7$, while $\tilde{R}_n^{(1)} = 0$ for $n < -7$ or $n > N + 1$. Since $\|\tilde{e}_n\| \le R$ and $\|\tilde{g}_n\| \le \frac{2 + \omega}{\omega} R$ for all $n$, the at most $16$ boundary indices $n \in [-7, 0] \cup [N - 6, N + 1]$ contribute at most $C_1(\omega) R^2$ in magnitude (independent of $N$).

Let $\widehat{E}_N(\theta) := \sum_{n=0}^N e_n e^{-in\theta} \in \mathcal{H}_{\mathbb{C}}$. In frequency space, $\widehat{\widetilde{G}}_N(\theta) = -\frac{e^{i\theta} + (\omega - 1)e^{-i\theta}}{\omega}\widehat{E}_N(\theta)$, where $|e^{i\theta} + (\omega - 1)e^{-i\theta}|^2 = (2 - \omega)^2 + 4(\omega - 1)\cos^2\theta =: D(\omega, \cos\theta)$. By finite Parseval's identity (orthogonality of $\{e^{ik\theta}\}$ on $[0, 2\pi]$):
$$
\sum_{n \in \mathbb{Z}} \tilde{R}_n^{(1)}
= \frac{1}{2\pi}\int_0^{2\pi} S_{\omega, 1/6}(\theta)\, \|\widehat{E}_N(\theta)\|^2 \, d\theta,
$$
where writing $c = \cos\theta \in [-1, 1]$ and $z = e^{i\theta}$,
$$
S_{\omega, 1/6}(\theta)
= \frac{D(\omega, c)}{\omega^2}\left[
  2\sin^2\theta + \operatorname{Re}\big((1 - z^2) H_\omega(z)\big)
  + \frac{1}{6}\Big(2\sin^2(3\theta) + \operatorname{Re}\big((1 - z^6) H_\omega(z)\big)\Big)
\right],
$$
with $H_\omega(z) := \frac{\omega z}{z^2 + \omega - 1}$. Using $\operatorname{Re}((1 - z^2) H_\omega(z)) = \frac{4\omega(\omega - 1)\sin^2\theta \cdot c}{D(\omega, c)}$, $\sin^2(3\theta) = \sin^2\theta (4c^2 - 1)^2$, and $\operatorname{Re}((1 - z^6) H_\omega(z)) = \frac{\omega\big(\omega T_1(c) - T_5(c) - (\omega - 1)T_7(c)\big)}{D(\omega, c)}$ (which is divisible by $2(1 - c^2) = 2\sin^2\theta$), the denominator $D(\omega, c)$ cancels identically and we obtain the exact polynomial identity
$$
S_{\omega, 1/6}(\theta) = \frac{\sin^2\theta}{12 \omega^2} \, P_{1/6}(\omega, c),
\tag{10}
$$
where $P_{1/6}(\omega, c)$ has exact degree $2$ in $\omega$ and degree $6$ in $c$:
- **At $\omega = \frac{3}{2}$:**
  $$
  P_{1/6}\!\left(\tfrac{3}{2}, c\right)
  = (2c + 1)^2 \big(32 c^4 - 8 c^3 - 12 c^2 + 8 c + 7\big)
  = (2c + 1)^2 \left[ \frac{1}{2}(8 c^2 - c - 2)^2 + \frac{7}{2}\left(c + \frac{6}{7}\right)^2 + \frac{17}{7} \right] \ge 0 \quad \forall c \in \mathbb{R}.
  \tag{11}
  $$
  Moreover, expanding the three squares in $z = e^{i\theta}$ gives the explicit exact rational time-domain SOS identity $R_n^{(1)} = D_n + Q_{n+1} - Q_n$ at $\omega = \frac{3}{2}$, where $D_n = \frac{1}{216}\|v_1 \cdot \mathbf{e}_n\|^2 + \frac{1}{1512}\|v_2 \cdot \mathbf{e}_n\|^2 + \frac{17}{756}\|v_3 \cdot \mathbf{e}_n\|^2 \ge 0$ with exact rational vectors $v_1 = (-2, -\frac{3}{2}, -\frac{3}{2}, \frac{1}{2}, 0, -\frac{1}{2}, \frac{3}{2}, \frac{3}{2}, 2)$, $v_2 = (0, -\frac{7}{2}, -\frac{19}{2}, -\frac{19}{2}, 0, \frac{19}{2}, \frac{19}{2}, \frac{7}{2}, 0)$, $v_3 = (0, 0, -1, -1, 0, 1, 1, 0, 0)$ acting on $\mathbf{e}_n = (e_{n-1}, \dots, e_{n+7})$ and $Q$ is an explicit exact rational $8 \times 8$ symmetric matrix (verified entry-by-entry in `verify.py`).
- **On $[1, \frac{3}{2}] \times [-1, 0]$:** Setting $u := \frac{3}{2} - \omega \in [0, \frac{1}{2}]$, we have $P_{1/6}(\frac{3}{2} - u, c) = P_{1/6}(\frac{3}{2}, c) + u \big(H_0(c) + u H_1(c)\big)$ with
  $$
  H_0(c) = 28 - 120 c - 144 c^2 + 160 c^3 + 192 c^4 - 256 c^5 - 256 c^6, \qquad
  H_1(c) = 28 + 64 c - 32 c^2 - 96 c^3 + 64 c^4 + 128 c^5.
  $$
  Because $H_0(c) + u H_1(c)$ is affine in $u \in [0, \frac{1}{2}]$, its positivity on $[0, \frac{1}{2}] \times [-1, 0]$ is equivalent to positivity of both endpoint polynomials $H_0(c)$ and $H_0(c) + \frac{1}{2} H_1(c)$ on $[-1, 0]$. In the degree-$6$ Bernstein basis on $[-1, 0]$, all $7$ Bernstein coefficients of $H_0$ are $\ge 28 > 0$ and all $7$ Bernstein coefficients of $H_0 + \frac{1}{2} H_1$ are $\ge 18 > 0$. Hence $P_{1/6}(\omega, c) \ge 0$ on $[1, \frac{3}{2}] \times [-1, 0]$.
- **On $[1, \frac{3}{2}] \times [0, 1]$:** All $3 \times 7 = 21$ bivariate Bernstein coefficients of $P_{1/6}(\omega, c)$ on the unsplit rectangle $[1, \frac{3}{2}] \times [0, 1]$ are $\ge 7 > 0$.

Therefore $S_{\omega, 1/6}(\theta) \ge 0$ for all $(\omega, \theta) \in [1, \frac{3}{2}] \times [0, 2\pi]$, so $\sum_{n \in \mathbb{Z}} \tilde{R}_n^{(1)} \ge 0$ and consequently $\sum_{n=1}^{N-7} R_n^{(1)} \ge -C_1(\omega) R^2$. Combining with $\sum_{n=1}^{N-7} R_n^{(\Lambda)} \le \Phi_{N-6} - \Phi_1 \le C_2(\Lambda) R^2$ gives, for every $N \ge 10$:
$$
\left(\frac{1}{2\Lambda} - \frac{1}{2}\right) \sum_{n=1}^{N-7} \|g_{n+2} - g_n\|^2
\le \big(C_1(\omega) + C_2(\Lambda)\big) R^2 < \infty.
$$
Since $\Lambda < 1$, $\frac{1}{2\Lambda} - \frac{1}{2} > 0$, whence $\|g_{n+2} - g_n\| \to 0$. Subtracting (6) at indices $n + 2$ and $n$ gives
$$
(e_{n+3} - e_{n+1}) = (1 - \omega)(e_{n+1} - e_{n-1}) - \omega (g_{n+2} - g_n).
$$
Since $|1 - \omega| < 1$ (indeed $|1 - \omega| \le \frac{1}{2}$ on $[1, \frac{3}{2}]$, and $|1 - \omega| < 1$ throughout $(0, 2)$) and $g_{n+2} - g_n \to 0$, an elementary geometric convolution bound yields $\|e_{n+2} - e_n\| \to 0$. Then $\omega(e_{n-1} + g_n) = e_{n-1} - e_{n+1} \to 0$ gives $\|e_{2\ell} + g_{2\ell+1}\| \to 0$ and $\|e_{2\ell+1} + g_{2\ell}\| \to 0$. Because $\nabla F_i(0) = 0$ gives $\|g_n\| \le \Lambda \|e_n\|$,
$$
\|e_{2\ell}\| \le \|e_{2\ell} + g_{2\ell+1}\| + \Lambda\|e_{2\ell+1}\|
\le \|e_{2\ell} + g_{2\ell+1}\| + \Lambda\|e_{2\ell+1} + g_{2\ell}\| + \Lambda^2\|e_{2\ell}\|,
$$
and dividing by $1 - \Lambda^2 > 0$ yields $\|e_{2\ell}\| \to 0$ and symmetrically $\|e_{2\ell+1}\| \to 0$.

*Proof of (c).* Let $K_{ij} = d_i c_j \widetilde{K}_{b(i), c(j)}$ with $b(i), c(j) \in \{1, 2\}$. In log-potential error coordinates $x_\ell = f_\ell - f^*$, $y_\ell = g_\ell - g^*$, the row map is $\mathcal{A}(y_\ell)_i := -(T_1(g^* + y_\ell)_i - T_1(g^*)_i) = \ln\sum_{j=1}^n \frac{P_{ij}^*}{a_i} e^{y_{\ell, j}}$ and the column map is $\mathcal{B}(x_\ell)_j := -(T_2(f^* + x_\ell)_j - T_2(f^*)_j) = \ln\sum_{i=1}^m \frac{P_{ij}^*}{b_j} e^{x_{\ell, i}}$. Because $P_{ij}^* = (u_i^* d_i)\widetilde{K}_{b(i), c(j)}(c_j v_j^*)$ and $a_i = (u_i^* d_i)\sum_{j'=1}^n \widetilde{K}_{b(i), c(j')}(c_{j'} v_{j'}^*)$, the factor $u_i^* d_i$ cancels in $\frac{P_{ij}^*}{a_i}$, so $\mathcal{A}(y_\ell)_i$ depends only on the row block $b(i) \in \{1, 2\}$; symmetrically $\mathcal{B}(x_\ell)_j$ depends only on the column block $c(j) \in \{1, 2\}$. Define block averages $\bar{x}_{\ell, r} := \frac{1}{A_r}\sum_{i \in I_r} a_i x_{\ell, i}$ ($A_r = \sum_{i \in I_r} a_i$) and $\bar{y}_{\ell, s} := \frac{1}{B_s}\sum_{j \in J_s} b_j y_{\ell, j}$ ($B_s = \sum_{j \in J_s} b_j$), and transverse residuals $\delta_{\ell, i} := x_{\ell, i} - \bar{x}_{\ell, b(i)}$, $\eta_{\ell, j} := y_{\ell, j} - \bar{y}_{\ell, c(j)}$. Because $\mathcal{A}(y_\ell)$ is constant on each $I_r$ and $\mathcal{B}(x_{\ell+1})$ is constant on each $J_s$,
$$
\delta_{\ell+1, i} = (1 - \omega) \delta_{\ell, i}, \qquad \eta_{\ell+1, j} = (1 - \omega) \eta_{\ell, j},
$$
so $\|\delta_\ell\|_\infty = |1 - \omega|^\ell \|\delta_0\|_\infty$ and $\|\eta_\ell\|_\infty = |1 - \omega|^\ell \|\eta_0\|_\infty$ decay geometrically at rate $|1 - \omega| < 1$ (valid across all $\omega \in (0, \frac{3}{2}] \subset (0, 2)$, including $0 < \omega < \frac{1}{2}$ where $|1 - \omega| \in (\frac{1}{2}, 1)$). Moreover, for every $i \in I_r$, $\sum_{j \in J_s} \frac{P_{ij}^*}{a_i} = \frac{\widetilde{P}_{rs}^*}{A_r}$ (where $\widetilde{P}_{rs}^* := \sum_{i' \in I_r, j \in J_s} P_{i'j}^*$ is the unique optimal coupling for $\widetilde{K}$ with marginals $(A_1, A_2)$, $(B_1, B_2)$). By the $1$-Lipschitz property of log-sum-exp in $\|\cdot\|_\infty$ (under the probability weights $P_{ij}^*/a_i$ and $P_{ij}^*/b_j$), $\big|\mathcal{A}(y_\ell)_i - \ln\sum_{s=1}^2 \frac{\widetilde{P}_{rs}^*}{A_r} e^{\bar{y}_{\ell, s}}\big| \le \|\eta_\ell\|_\infty$ and symmetrically for $\mathcal{B}(x_{\ell+1})_j$. Thus the reduced block differences $(e_{2\ell}, e_{2\ell+1}) := (\bar{x}_{\ell, 1} - \bar{x}_{\ell, 2},\, \bar{y}_{\ell, 1} - \bar{y}_{\ell, 2})$ satisfy the exponentially perturbed 1D recursion
$$
e_{n+1} = (1 - \omega) e_{n-1} - \omega g_n + \varepsilon_n, \qquad |\varepsilon_n| \le C_0 |1 - \omega|^{\lfloor n/2 \rfloor},
$$
with $g_n = F_{n \bmod 2}'(e_n)$ for the $2 \times 2$ reduced kernel $\widetilde{K}$ and marginals $(A_1, A_2)$, $(B_1, B_2)$. Uniform boundedness $|e_n| \le R$ follows immediately since $|1 - \omega| < 1$ and $\sum |\varepsilon_n| < \infty$. When $\Lambda = 0$ ($\widetilde{K}$ rank-$1$, so $K$ is rank-$1$), $g_n \equiv 0$ (and in fact $P_{ij}^*/a_i = b_j$ is independent of $i$, so $\varepsilon_n \equiv 0$ as well), whence $e_{n+1} = (1 - \omega) e_{n-1}$ contracts geometrically to $0$ for every $\omega \in (0, 2)$. For $\omega \in (0, 1]$, convergence holds by Lehmann et al. (2022, Thm. 3); for $\omega \in [1, \frac{3}{2}]$ and $\Lambda \in (0, 1)$, set $\tilde{g}_n := \frac{(1 - \omega) e_{n-1} - e_{n+1}}{\omega} = g_n - \frac{\varepsilon_n}{\omega}$. Because $R_n^{(1)}(e, g)$ involves $g_n$, $g_{n+2}$, and $g_{n+6}$, replacing $g$ by $\tilde{g}$ yields the shifted perturbation bound
$$
\big|R_n^{(1)}(e, g) - R_n^{(1)}(e, \tilde{g})\big|
\le C_3 R\big(|\varepsilon_n| + |\varepsilon_{n+2}| + |\varepsilon_{n+6}|\big) + C_4\big(|\varepsilon_n|^2 + |\varepsilon_{n+2}|^2 + |\varepsilon_{n+6}|^2\big).
$$
Since $|\varepsilon_k| \le C_0 |1 - \omega|^{\lfloor k/2 \rfloor}$ with $|1 - \omega| < 1$, each shifted sequence $(|\varepsilon_n|)$, $(|\varepsilon_{n+2}|)$, $(|\varepsilon_{n+6}|)$ and its square is geometrically decaying and hence absolutely summable over $n \ge 1$. Applying the finite-Parseval lower bound of (b) to $(e, \tilde{g})$ gives $\sum_{n=1}^{N-7} R_n^{(1)}(e, g) \ge \sum_{n=1}^{N-7} R_n^{(1)}(e, \tilde{g}) - \sum_{n=1}^\infty |R_n^{(1)}(e, g) - R_n^{(1)}(e, \tilde{g})| \ge -C_1(\omega) R^2 - C_5$, and combining with $\sum_{n=1}^{N-7} R_n^{(\Lambda)}(e, g) \le \Phi_{N-6} - \Phi_1 \le C_2(\Lambda) R^2$ yields $\sum_{n=1}^\infty (g_{n+2} - g_n)^2 < \infty$, hence $g_{n+2} - g_n \to 0$. Since $e_{n+3} - e_{n+1} = (1 - \omega)(e_{n+1} - e_{n-1}) - \omega(g_{n+2} - g_n) + (\varepsilon_{n+2} - \varepsilon_n)$ with $|1 - \omega| < 1$ and $\varepsilon_n \to 0$, we obtain $e_{n+2} - e_n \to 0$, $\omega(e_{n-1} + g_n) = e_{n-1} - e_{n+1} + \varepsilon_n \to 0$, and finally $e_n \to 0$. Combining with $\delta_\ell, \eta_\ell \to 0$ gives $\|x_\ell\|_H \to 0$ and $\|y_\ell\|_H \to 0$. $\square$

---

## 4. Proof of Theorem 3 (Exact Sharp Period-3 Frontier Beyond $\frac{3}{2}$ for the Bounded Convex-Smooth Recurrence Class)

Define the **period-3 critical curve**
$$
L_3(\omega) := \frac{\omega^2 - 3\omega + 3}{\omega(\omega - 1)} \qquad (\omega \in (1, 2)),
\tag{12}
$$
which decreases strictly from $+\infty$ ($\omega \to 1^+$) through $L_3(\frac{3}{2}) = 1$ down to $L_3(2^-) = \frac{1}{2}$. Its inverse on $\Lambda \in (\frac{1}{2}, 1]$ is
$$
w_3(\Lambda) := \begin{cases}
\dfrac{3 - \Lambda - \sqrt{\Lambda^2 + 6\Lambda - 3}}{2(1 - \Lambda)}, & \Lambda \in (\frac{1}{2}, 1), \\[6pt]
\dfrac{3}{2}, & \Lambda = 1,
\end{cases}
$$
solving $(1 - \Lambda)\omega^2 - (3 - \Lambda)\omega + 3 = 0$.

**Remark 3.1 (Relation to Seiler & Carrasco 2021 and Heath, Carrasco & de la Sen 2015).**
Evaluating the OR-Sinkhorn linear plant $G(z) = H_\omega(z) = \frac{\omega z}{z^2 + \omega - 1}$ at $z = e^{2\pi i/3}$ gives $|z^2 + \omega - 1|^2 = \omega^2 - 3\omega + 3$, $\operatorname{Re} G(e^{2\pi i/3}) = -\frac{\omega^2}{2(\omega^2 - 3\omega + 3)}$, and $\operatorname{Im} G(e^{2\pi i/3}) = \frac{\sqrt{3}\,\omega(\omega - 2)}{2(\omega^2 - 3\omega + 3)}$. Hence for $\omega \in (1, 2)$, Seiler & Carrasco's (2021, Prop. 1) period-3 phase condition reduces identically to
$$
\operatorname{Re} G(e^{2\pi i/3}) + \frac{1}{\Lambda} + \frac{|\operatorname{Im} G(e^{2\pi i/3})|}{\sqrt{3}}
= \frac{1}{\Lambda} - \frac{\omega(\omega - 1)}{\omega^2 - 3\omega + 3}
= \frac{1}{\Lambda} - \frac{1}{L_3(\omega)},
$$
so the **sufficient existence direction** of the scalar period-3 threshold ($\Lambda \ge L_3(\omega)$ suffices for a scalar period-3 cycle in the slope-restricted class) is a corollary of Seiler & Carrasco (2021, Prop. 1), while Heath, Carrasco, & de la Sen (2015) construct attracting saturation cycles for other second-order systems. Below, Theorem 3(b)–(c) complements this threshold by providing (i) the matching positive global certificate on $[\frac{3}{2}, \frac{89}{50}]$, establishing $\Lambda < L_3(\omega)$ as the exact frontier for the bounded convex-smooth recurrence class (slope-restricted $0 \le f_i' \le \Lambda$), and (ii) explicit closed-form clipped period-3 orbit formulas together with the equality boundary cycle at $\Lambda = L_3(\omega)$ across all $\omega \in [\frac{3}{2}, 2)$ and a local exponential attraction proof on $(L_3(\omega), 1]$ for $\omega \in (\frac{3}{2}, 2)$ (which in turn underpins the smooth Sinkhorn matrix-scaling realization in Theorem 4).

**Theorem 3.**
*(a) (All-$\omega \in (1, 2)$ 1-Term Popov Bound — Strictly $>\!2\times$ Lehmann et al. on the Second Branch.) For every $\omega \in (1, 2)$ and every $\Lambda \in [0, 1)$ satisfying*
$$
\Lambda < \Lambda_{\mathrm{Popov}, 1}(\omega) := \begin{cases}
\dfrac{\omega}{2(\omega - 1)}, & 1 < \omega \le 4 - 2\sqrt{2}, \\[6pt]
\dfrac{2(2 - \omega)}{\omega\sqrt{\omega - 1}}, & 4 - 2\sqrt{2} < \omega < 2,
\end{cases}
\tag{13}
$$
*every bounded trajectory of (6) with $F_0, F_1 \in \mathcal{F}_{0, \Lambda}(\mathcal{H})$ and $\nabla F_0(0) = \nabla F_1(0) = 0$ (hence every $2 \times 2$ and block-$2 \times 2$ OR-Sinkhorn problem with $\Lambda(K) < \Lambda_{\mathrm{Popov}, 1}(\omega)$) converges globally to $0$. On the second branch $(4 - 2\sqrt{2}, 2)$ of (13), $\Lambda_{\mathrm{Popov}, 1}(\omega)$ exceeds Lehmann et al.'s threshold $\Lambda_{\mathrm{Leh}}(\omega) = \frac{2 - \omega}{\omega}$ by the exact factor $\frac{2}{\sqrt{\omega - 1}} > 2$, and stays $> 1$ up to $\omega_{\mathrm{Popov}} \approx 1.48389$ (the unique real root of $\omega^3 - 5\omega^2 + 16\omega - 16 = 0$); on the first branch $(1, 4 - 2\sqrt{2}]$, $\Lambda_{\mathrm{Popov}, 1}(\omega) > 1$ already covers all $\Lambda \in [0, 1)$.*

*(b) (Exact Sharp Period-3 Upper Frontier on $\omega \in [\frac{3}{2}, \frac{89}{50}]$.) For every $\omega \in [\frac{3}{2}, \frac{89}{50}]$ and every $\Lambda \in [0, L_3(\omega))$ (note $L_3(\frac{89}{50}) = \frac{2071}{3471} \approx 0.59666$), every bounded trajectory of (6) with $F_0, F_1 \in \mathcal{F}_{0, \Lambda}(\mathcal{H})$ and $\nabla F_0(0) = \nabla F_1(0) = 0$ (hence every $2 \times 2$ and block-$2 \times 2$ OR-Sinkhorn problem with $\Lambda(K) < L_3(\omega)$) converges globally to $0$.*

*(c) (Matching Exact Converse on the Bounded Convex-Smooth / Slope-Restricted Class $\mathcal{F}_{0, \Lambda}(\mathbb{R})$ for ALL $\omega \in [\frac{3}{2}, 2)$.) For every $\omega \in [\frac{3}{2}, 2)$ and every $\Lambda \in [L_3(\omega), 1]$ (equivalently $\Lambda \in (\frac{1}{2}, 1]$ and $\omega \in [w_3(\Lambda), 2)$), consider the $C^1$ convex $\Lambda$-smooth function $F \in \mathcal{F}_{0, \Lambda}(\mathbb{R})$ with $F'(x) = \Lambda\operatorname{clip}(x, -1, 1)$ (slope-restricted $0 \le F'' \le \Lambda$, shifted to its unique diagonal fixed point $x^*$ so $\nabla F_i(0) = 0$) and shift $\alpha = \beta = 1 + \Lambda - d$ with $d := \frac{\omega^2 - 3\omega + 3 - \Lambda(\omega - 1)}{\omega^2 - 3\omega + 3} > 0$:*
- *At equality $\Lambda = L_3(\omega)$ (for all $\omega \in [\frac{3}{2}, 2)$, where $d = \frac{\omega - 1}{\omega}$ and $\alpha = 1 + \frac{2 - \omega}{\omega(\omega - 1)}$), the recurrence $x_{n+1} = (1 - \omega) x_{n-1} + \omega(\alpha - F'(x_n))$ possesses the exact non-convergent clipped period-3 cycle $\left(\frac{1}{\omega - 1}, 1, 0\right)$—in particular, at the left endpoint $(\omega, \Lambda, \alpha) = (\frac{3}{2}, 1, \frac{5}{3})$ it produces $(2, 1, 0)$ (with unique diagonal fixed point $x^* = \frac{5}{6}$, noting that at $\Lambda = 1$ every pair $(x, y)$ with $x + y = \frac{5}{3}$ and $x, y \in [\frac{2}{3}, 1]$ is a fixed point of the full two-block map), and at $(\frac{5}{3}, \frac{7}{10}, \frac{13}{10})$ it produces $(\frac{3}{2}, 1, 0)$—whose middle point $B = 1$ lies on the clipping kink (outside the strict-regime smooth Jacobian attraction proof).*
- *For every $\omega \in (\frac{3}{2}, 2)$ and every strict $\Lambda \in (L_3(\omega), 1]$ (and any $d \in \big(0, \frac{2(\omega^2 - 3\omega + 3 - \Lambda(\omega - 1))}{\omega^2 - 3\omega + 3}\big)$), the recurrence possesses an exact period-3 limit cycle $(A, B, C)$ lying strictly in the interior of the smooth pieces ($A > 1$, $B > 1$, $C \in (-1, 1)$) that is exponentially attracting.*

*In particular, for the bounded convex-smooth recurrence class (slope-restricted $0 \le f_i' \le \Lambda$, $\nabla F_i(0) = 0$), $\Lambda < L_3(\omega)$ is exact (if and only if) across the full closed interval $\omega \in [\frac{3}{2}, \frac{89}{50}]$, whereas for smooth Sinkhorn kernels Theorem 4 realizes failure sufficiently close to $\Lambda = 1$ for every $\omega \in (\frac{3}{2}, 2)$.*

*Proof of (a).* Applying the single lag-2 forward inequality $F_{n\bmod 2}(e_{n+2}) - F_{n\bmod 2}(e_n) \ge \langle g_n, e_{n+2} - e_n\rangle + \frac{1}{2\Lambda}\|g_{n+2} - g_n\|^2$ (with $\Lambda = 0$ trivial as in Theorem 2(b)), the symbol at level $L > 0$ is
$$
S_{\omega, 0}^{(L)}(\theta)
= \frac{2\sin^2\theta}{\omega^2}\left(\frac{(2 - \omega)^2 + 4(\omega - 1) c^2}{L} + 2\omega(\omega - 1) c\right).
$$
This is nonnegative for all $c \in [-1, 1]$ if and only if $\frac{1}{L} + r(c) \ge 0$ on $[-1, 1]$, where $r(c) := \frac{2\omega(\omega-1)c}{(2-\omega)^2 + 4(\omega-1)c^2}$. Differentiating $r(c)$ shows that its minimum on $[-1, 1]$ occurs at $c_{\min} = -\min\!\left(1,\, \frac{2-\omega}{2\sqrt{\omega - 1}}\right)$:
- For $1 < \omega \le 4 - 2\sqrt{2}$, $(2-\omega)^2 \ge 4(\omega - 1)$, so $c_{\min} = -1$ and $r(-1) = -\frac{2(\omega - 1)}{\omega}$, giving $L \le \frac{\omega}{2(\omega - 1)}$.
- For $4 - 2\sqrt{2} < \omega < 2$, $c_{\min} = -\frac{2-\omega}{2\sqrt{\omega-1}} \in (-1, 0)$ and $r(c_{\min}) = -\frac{\omega\sqrt{\omega - 1}}{2(2 - \omega)}$, giving $L \le \frac{2(2 - \omega)}{\omega\sqrt{\omega - 1}}$.
Setting $L = \Lambda_{\mathrm{Popov}, 1}(\omega) > \Lambda$ and repeating the finite-Parseval argument of Theorem 2(b) (and, for block-$2 \times 2$ kernels, the perturbation estimate of Theorem 2(c) with shifted errors $|\varepsilon_n|, |\varepsilon_{n+2}|$ decaying at rate $|1 - \omega| < 1$) yields $\left(\frac{1}{2\Lambda} - \frac{1}{2L}\right)\sum_{n=1}^\infty \|g_{n+2} - g_n\|^2 < \infty$, hence $e_n \to 0$.

*Proof of (b).* When $\Lambda = 0$, $\nabla F_i(0) = 0$ implies $g_n \equiv 0$, so (6) reduces to $e_{n+1} = (1 - \omega) e_{n-1}$ (and for rank-$1$ block-$2 \times 2$ kernels, $\varepsilon_n \equiv 0$ as in Theorem 2(c)), which contracts geometrically to $0$ for every $\omega \in (0, 2)$. Assume now $\Lambda \in (0, L_3(\omega))$ and combine the lag-2 forward inequality (weight $1$) with the zero-potential-change pair $p_{3,2}$ consisting of $2\times$ lag-6 forward and $3\times$ lag-4 backward convexity inequalities (weight $c_{32}(\omega) > 0$):
- $F_{n\bmod 2}(e_{n+2}) - F_{n\bmod 2}(e_n) \ge \langle g_n, e_{n+2} - e_n\rangle + \frac{1}{2\Lambda}\|g_{n+2} - g_n\|^2$ (weight $1$),
- $F_{n\bmod 2}(e_{n+6}) - F_{n\bmod 2}(e_n) \ge \langle g_n, e_{n+6} - e_n\rangle + \frac{1}{2\Lambda}\|g_{n+6} - g_n\|^2$ (weight $2 c_{32}(\omega)$),
- $F_{n\bmod 2}(e_n) - F_{n\bmod 2}(e_{n+4}) \ge \langle g_{n+4}, e_n - e_{n+4}\rangle + \frac{1}{2\Lambda}\|g_{n+4} - g_n\|^2$ (weight $3 c_{32}(\omega)$).

Note that the lag-6 forward and lag-4 backward potential increments cancel in average lag ($2 \cdot 6 - 3 \cdot 4 = 0$), leaving only bounded finite-window terms of $F_0, F_1$. Setting $L = L_3(\omega) = \frac{\omega^2 - 3\omega + 3}{\omega(\omega - 1)}$, the normalized numerator polynomial of the combined symbol $f_1 + c_{32}(\omega) p_{3, 2}$ vanishes at $c = -\frac{1}{2}$ ($\theta = \frac{2\pi}{3}$) for **every** choice of $c_{32}(\omega)$ because $1 - z^6 = 0$ and $1 - z^{-4} = 1 - z^2$ at $z = e^{2\pi i/3}$. Setting its derivative at $c = -\frac{1}{2}$ to zero uniquely determines the closed-form rational weight
$$
c_{32}(\omega) := \frac{2(\omega - 1)(5\omega - \omega^2 - 5)}{R(\omega)}, \qquad R(\omega) := 90 - 120\omega + 64\omega^2 - 14\omega^3.
\tag{14}
$$
On $[\frac{3}{2}, \frac{89}{50}]$, all $4$ degree-$3$ Bernstein coefficients of $R(\omega)$ are $\ge \frac{13817}{62500} = 0.221072 > 0$ (exact rational check in `verify.py`), and $5\omega - \omega^2 - 5 > 0$ (since its roots are $\frac{5 \pm \sqrt{5}}{2} \approx 1.382, 3.618$), so $c_{32}(\omega) > 0$. Factoring out $(2c + 1)^2$ yields
$$
R(\omega)(\omega^2 - 3\omega + 3)\cdot \frac{\omega^2}{2\sin^2\theta} S_{\omega, c_{32}}^{(L_3(\omega))}(\theta)
= (2c + 1)^2 \, N(\omega, c),
\tag{15}
$$
where $N(\omega, c)$ is an exact bivariate polynomial of degree $7$ in $\omega$ and degree $4$ in $c$. Partitioning $[\frac{3}{2}, \frac{89}{50}] \times [-1, 1]$ into $5$ exact rational subrectangles in $c$ (`verify.py`, Section 3), every bivariate Bernstein coefficient on every subrectangle is strictly positive ($\ge 0.0258 > 0$). Hence $S_{\omega, c_{32}}^{(L_3(\omega))}(\theta) \ge 0$ for all $(\omega, \theta) \in [\frac{3}{2}, \frac{89}{50}] \times [0, 2\pi]$. For any $\Lambda < L_3(\omega)$, $\frac{1}{2\Lambda} - \frac{1}{2 L_3(\omega)} > 0$, so the finite-Parseval telescoping argument of Theorem 2(b) yields $\sum \|g_{n+2} - g_n\|^2 < \infty$ and $e_n \to 0$. For block-$2 \times 2$ kernels, replacing $g_k$ by $\tilde{g}_k = g_k - \varepsilon_k/\omega$ across the lag-2 forward, lag-6 forward, and lag-4 backward terms incurs shifted perturbation errors bounded by $C_3' R(|\varepsilon_n| + |\varepsilon_{n+2}| + |\varepsilon_{n+4}| + |\varepsilon_{n+6}|) + C_4'(|\varepsilon_n|^2 + |\varepsilon_{n+2}|^2 + |\varepsilon_{n+4}|^2 + |\varepsilon_{n+6}|^2)$; since $|1 - \omega| \le \frac{39}{50} < 1$ on $[\frac{3}{2}, \frac{89}{50}]$, all four shifted sequences and their squares are geometrically decaying and hence absolutely summable over $n \ge 1$, so the same conclusion $e_n \to 0$ holds.

*Proof of (c).* For $f(x) = \Lambda\operatorname{clip}(x, -1, 1)$ and $\alpha = \beta = 1 + \Lambda - d$ ($d > 0$), consider the partially saturated period-3 linear system $C = (1 - \omega) A + \omega(\alpha - \Lambda)$, $A = (1 - \omega) B + \omega(\alpha - \Lambda C)$, $B = (1 - \omega) C + \omega(\alpha - \Lambda)$. Subtracting the degenerate solution $A = B = C = 1$ (which holds at $d = 0$) gives the $3 \times 3$ system
$$
\begin{pmatrix} \omega - 1 & 0 & 1 \\ 1 & \omega - 1 & \omega\Lambda \\ 0 & 1 & \omega - 1 \end{pmatrix}
\begin{pmatrix} A - 1 \\ B - 1 \\ C - 1 \end{pmatrix}
= \begin{pmatrix} -\omega d \\ -\omega d \\ -\omega d \end{pmatrix},
$$
whose determinant is
$$
\Delta(\omega, \Lambda) := (\omega - 1)\big((\omega - 1)^2 - \omega\Lambda\big) + 1
= (\omega - 1)^3 + 1 - \Lambda\omega(\omega - 1)
= \omega\big(\omega^2 - 3\omega + 3 - \Lambda(\omega - 1)\big).
$$
Since $\Lambda \le 1 < \omega$, we have $\Delta(\omega, \Lambda) \ge \omega\big(\omega^2 - 3\omega + 3 - (\omega - 1)\big) = \omega(2 - \omega)^2 > 0$ for all $\omega \in (1, 2)$ and $\Lambda \in (0, 1]$. Cramer's rule yields the exact closed-form solution:
$$
A - 1 = \frac{\omega\big(\Lambda\omega - (\omega^2 - 3\omega + 3)\big)}{\Delta(\omega, \Lambda)}\, d, \qquad
B - 1 = \frac{\omega\big(\Lambda\omega(\omega - 1) - (\omega^2 - 3\omega + 3)\big)}{\Delta(\omega, \Lambda)}\, d, \qquad
1 - C = \frac{\omega(\omega^2 - 3\omega + 3)}{\Delta(\omega, \Lambda)}\, d.
$$
Set $q(\omega) := \omega^2 - 3\omega + 3 > 0$ and choose $d := \frac{\Delta(\omega, \Lambda)}{\omega q(\omega)} = \frac{q(\omega) - \Lambda(\omega - 1)}{q(\omega)} > 0$, which places $C = 0 \in (-1, 1)$ identically:
- **Equality case $\Lambda = L_3(\omega) = \frac{q(\omega)}{\omega(\omega - 1)}$ ($\omega \in [\frac{3}{2}, 2)$):** Here $\Delta(\omega, L_3(\omega)) = (\omega - 1) q(\omega) > 0$, $d = \frac{\omega - 1}{\omega} > 0$, $\alpha = 1 + L_3(\omega) - d = 1 + \frac{2 - \omega}{\omega(\omega - 1)}$, and Cramer's formulas simplify identically to
  $$
  A = 1 + \frac{2 - \omega}{\omega - 1} = \frac{1}{\omega - 1} > 1, \qquad B = 1, \qquad C = 0.
  $$
  Since $\operatorname{clip}(A, -1, 1) = \operatorname{clip}(B, -1, 1) = 1$ and $\operatorname{clip}(C, -1, 1) = 0$, $(A, B, C) = \left(\frac{1}{\omega - 1}, 1, 0\right)$ is an exact non-convergent period-3 cycle of the clipped recurrence (in particular, at the left endpoint $(\omega, \Lambda, \alpha) = (\frac{3}{2}, 1, \frac{5}{3})$ it yields $(2, 1, 0)$ with unique diagonal fixed point $x^* = \frac{5}{6}$, and at $(\frac{5}{3}, \frac{7}{10}, \frac{13}{10})$ it yields $(\frac{3}{2}, 1, 0)$). Because $B = 1$ sits at the clipping kink of $\operatorname{clip}(\cdot, -1, 1)$, this boundary cycle lies outside the strict-regime smooth Jacobian attraction proof below.
- **Strict case $\Lambda \in (L_3(\omega), 1]$ ($\omega \in (\frac{3}{2}, 2)$):** Here $\Lambda > L_3(\omega) = \frac{q(\omega)}{\omega(\omega - 1)}$ directly implies $B - 1 = \frac{\omega^2(\omega - 1)(\Lambda - L_3(\omega))}{\Delta(\omega, \Lambda)} d > 0$, and because $0 < \omega - 1 < 1$, $\Lambda\omega > \frac{q(\omega)}{\omega - 1} > q(\omega)$ implies $A - 1 > 0$. Thus for any $d \in \big(0, \frac{2\Delta(\omega, \Lambda)}{\omega q(\omega)}\big)$ (in particular $d = \frac{\Delta(\omega, \Lambda)}{\omega q(\omega)}$ giving $C = 0$), the cycle satisfies $A > 1$, $B > 1$, $C \in (-1, 1)$ strictly in the interior of the smooth pieces of $\operatorname{clip}$. On a neighborhood of $(A, B)$, the 3-half-step map is locally affine with Jacobian $M_{\mathrm{trop}}(\omega, \Lambda) = \begin{pmatrix} \Lambda\omega(\omega - 1) & 1 - \omega \\ (\omega - 1)^2 & 0 \end{pmatrix}$, whose characteristic polynomial $\lambda^2 - \Lambda\omega(\omega - 1)\lambda + (\omega - 1)^3 = 0$ has three strictly positive Schur–Cohn stability quantities for all $\omega \in (1, 2)$ and $\Lambda \in (0, 1]$:
  $$
  1 - (\omega - 1)^3 > 0, \qquad
  1 + \Lambda\omega(\omega - 1) + (\omega - 1)^3 > 0, \qquad
  1 - \Lambda\omega(\omega - 1) + (\omega - 1)^3 = \Delta(\omega, \Lambda) \ge \omega(2 - \omega)^2 > 0.
  $$
  Hence both eigenvalues lie strictly inside the open unit disk, so $(A, B, C)$ is exponentially attracting. $\square$

---

## 5. Proof of Theorem 4 (Universal Smooth Failure Beyond $\frac{3}{2}$ in All Dimensions $m, n \ge 2$ and $\omega_{\mathrm{opt}}$ Failure)

**Theorem 4.**
*(a) (Universal Failure for Every $\omega \in (\frac{3}{2}, 2)$ in Every Dimension $m, n \ge 2$.) For every $m, n \ge 2$ and every $\omega \in (\frac{3}{2}, 2)$, there exists $a_0(\omega) \in (0, 1)$ such that for every $a \in (0, a_0(\omega))$, the strictly positive block-$2 \times 2$ kernel $K_a^{(m, n)} \in \mathbb{R}_{>0}^{m \times n}$ (with Birkhoff ratio $\Lambda = \frac{1-a}{1+a}$) and explicit positive marginals $(p, q) \in \Delta_m^\circ \times \Delta_n^\circ$ with $\ln\frac{P_1}{P_2} = \ln\frac{Q_1}{Q_2} = \big(2 - (2 - \omega)^2\big)\ln(1/a)$ satisfy: constant-$\omega$ (OR-SK) admits an exponentially attracting **period-3 limit cycle in the true 1-parameter scaling-gauge quotient $\mathcal{Q}_{m, n}$**—and hence an **exponentially attracting period-3 transport-plan cycle** $(P^{(0)}, P^{(1)}, P^{(2)})$—lifted uniquely from $\mathcal{C}^m \times \mathcal{C}^n$ via Lemma 1.1, whose basin of attraction has the same **nonempty open gauge-invariant preimage (of positive Lebesgue measure) in the positive orthant $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$**, even though the optimal scaling class $[(u^*, v^*)]$ (equivalently $P^*$) is locally exponentially stable in $\mathcal{Q}_{m, n}$.*

*(b) (Golden-Ratio Fully Saturated Cycle and Explicit Finite Rational Failure of $\omega_{\mathrm{opt}}$.) For every $\omega \in (\varphi, 2)$ (where $\varphi = \frac{1 + \sqrt{5}}{2}$ is the golden ratio) and $\alpha = \beta = \ln(1/a)$ (normalized shift $\bar{\alpha} = 1$), the tropical map possesses a fully saturated period-3 limit cycle*
$$
A_{\mathrm{sat}}(\omega) = \frac{2\omega}{1 + (\omega - 1)^3} > 1, \qquad
B_{\mathrm{sat}}(\omega) = \frac{2\omega(\omega - 1)^2}{1 + (\omega - 1)^3} > 1, \qquad
C_{\mathrm{sat}}(\omega) = -\frac{2\omega(\omega - 1)}{1 + (\omega - 1)^3} < -1,
\tag{16}
$$
*with diagonal contraction rate $(\omega - 1)^{3/2} < 1$. In particular, for every $m, n \ge 2$, taking $a = 2^{-16}$ and block marginals $P_1/P_2 = Q_1/Q_2 = e^{\alpha_*} := 2^8 \cdot \frac{2^8 + 2^{-16}}{1 + 2^{-8}} = \frac{2^{24} + 1}{2^8 + 1} = 65281$ (an exact integer!) yields exact unique fixed point $e^{x^*} = 2^8$, exact second singular value $\vartheta = \frac{16711935}{16777217} \approx 0.9961089$, and locally optimal SOR parameter*
$$
\omega_{\mathrm{opt}} = \frac{2}{1 + \sqrt{1 - \vartheta^2}} \in \left[\frac{20000}{10882},\, \frac{20000}{10881}\right] \subset (1.83789,\, 1.83807).
$$
*At this exact $\omega = \omega_{\mathrm{opt}}$, the 3-half-step smooth OR-Sinkhorn map $\Psi_{a, \omega_{\mathrm{opt}}}$ is a certified strict contraction on the closed weighted box $\mathcal{B} = \{z \in \mathbb{R}^2 : \|z - z_0\|_{11/10} \le \frac{1}{10}\}$ around $z_0 = (\frac{231}{100}, \frac{162}{100})$ (disjoint from the fixed point $(\frac{1}{2}, \frac{1}{2})$), establishing an exponentially attracting **period-3 limit cycle in $\mathcal{Q}_{m, n}$ (equivalently, an exponentially attracting period-3 transport-plan cycle $(P^{(0)}, P^{(1)}, P^{(2)})$)** whose basin of attraction has a **nonempty open gauge-invariant preimage (of positive Lebesgue measure) in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$** (while $[(u^*, v^*)]$ / $P^*$ is locally exponentially stable in $\mathcal{Q}_{m, n}$).*

*Proof of (a).* Set $M := \ln(1/a) > 0$, $g_a(x) := \frac{1}{M} f_a(M x)$, and $\bar{\alpha}(\omega) := 2 - (2 - \omega)^2 \in (\frac{7}{4}, 2)$. Let $\Psi_{a, \omega}(x_0, x_1) = (x_3, x_4)$ be the 3-half-step smooth iteration $x_{k+1} = (1 - \omega) x_{k-1} + \omega(\bar{\alpha}(\omega) - g_a(x_k))$ ($k = 1, 2, 3$), and let $\Psi_{\mathrm{trop}, \omega}$ be the limiting map with $\operatorname{clip}(\cdot, -1, 1)$ in place of $g_a$.

1. *Exact tropical center & strict margins:* Setting $d = (2 - \omega)^2$ in Theorem 3(c) at $\Lambda = 1$ yields the denominator-free exact quadratic formulas
   $$
   A(\omega) = 1 + (\omega - 1)(3 - \omega), \qquad
   B(\omega) = 1 + (2\omega - 3), \qquad
   C(\omega) = 1 - (\omega^2 - 3\omega + 3).
   $$
   For every $\omega \in (\frac{3}{2}, 2)$, $A(\omega) - 1 > \frac{3}{4}$, $B(\omega) - 1 = 2\omega - 3 > 0$, and $C(\omega) \in (0, \frac{1}{4})$ (so $1 - |C(\omega)| > \frac{3}{4}$). Moreover, the unique tropical fixed point $(x^*_{\mathrm{trop}}, x^*_{\mathrm{trop}})$ solves $x^*_{\mathrm{trop}} + \operatorname{clip}(x^*_{\mathrm{trop}}) = \bar{\alpha}(\omega) < 2$, hence $x^*_{\mathrm{trop}} = \frac{\bar{\alpha}(\omega)}{2} = 1 - \frac{(2 - \omega)^2}{2} < 1$.
2. *Exact closed-form Lyapunov norm for $M_{\mathrm{trop}}(\omega) = \begin{pmatrix} \omega(\omega - 1) & 1 - \omega \\ (\omega - 1)^2 & 0 \end{pmatrix}$:* Let $s := \omega - 1 \in (\frac{1}{2}, 1)$ and $t := \omega(\omega - 1) = s(s + 1)$. Define the symmetric $2 \times 2$ matrix $P(\omega) = \begin{pmatrix} p_1 & p_2 \\ p_2 & p_3 \end{pmatrix}$ by
   $$
   p_1 := \frac{(1 + s^4)(1 + s^3)}{(1 - s^3)(1 + s)^2(1 + s^2)(1 - s)^2}, \qquad
   p_2 := -\frac{s^2(s + 1) p_1}{1 + s^3}, \qquad
   p_3 := 1 + s^2 p_1.
   \tag{17}
   $$
   Direct algebraic expansion verifies $M_{\mathrm{trop}}(\omega)^\top P(\omega) M_{\mathrm{trop}}(\omega) - P(\omega) = -I_2$ identically for all $s \in (0, 1)$. Since $\rho(M_{\mathrm{trop}}) < 1$ and $I_2 \succ 0$, $P(\omega) = \sum_{k=0}^\infty (M_{\mathrm{trop}}^\top)^k M_{\mathrm{trop}}^k \succeq I_2 \succ 0$, and in the induced Euclidean norm $\|z\|_P := \sqrt{z^\top P(\omega) z}$ we have
   $$
   \|M_{\mathrm{trop}}(\omega)\|_P = \sqrt{1 - \frac{1}{\lambda_{\max}(P(\omega))}} =: \kappa_0(\omega) < 1.
   $$
3. *Uniform smooth approximation bounds:* For any $\delta \in (0, 1)$, if $|x| \ge 1 + \delta$ then
   $$
   0 < 1 - \operatorname{sgn}(x) g_a(x) = \frac{1}{M}\ln\frac{1 + a^{|x| - 1}}{1 + a^{|x| + 1}} < \frac{a^\delta}{M}, \qquad
   0 < g_a'(x) = \frac{(1 - a^2) a^{|x| - 1}}{(1 + a^{|x| + 1})(1 + a^{|x| - 1})} < a^\delta.
   \tag{18}
   $$
   If $|x| \le 1 - \delta$, then
   $$
   |g_a(x) - x| = \frac{1}{M}\left|\ln\frac{1 + a^{1+x}}{1 + a^{1-x}}\right| < \frac{a^\delta}{M}, \qquad
   0 < 1 - g_a'(x) = \frac{a^{1+x} + a^{1-x} + 2 a^2}{(1 + a^{1+x})(1 + a^{1-x})} < 4 a^\delta.
   \tag{19}
   $$
4. *Banach contraction, gauge-quotient transport-plan lift & $m \times n$ block embedding:* Choose $r = r(\omega) > 0$ small enough that for every $z = (x_0, x_1) \in \mathcal{B}_P(r) := \{z : \|z - (A(\omega), B(\omega))\|_P \le r\}$, the tropical 3-step trajectory stays separated from $\pm 1$ by at least $\delta := \frac{1}{2}\min(2\omega - 3, \frac{3}{4}) > 0$ (and $x_1 \ge 1 + \delta > 1$, so the smooth fixed point $x_a^*/M < 1$ lies outside $\mathcal{B}_P(r)$). By (18)–(19), as $a \to 0^+$ both $\sup_{z \in \mathcal{B}_P(r)} \|D\Psi_{a, \omega}(z) - M_{\mathrm{trop}}(\omega)\|_P = O(a^\delta) \to 0$ and $\|\Psi_{a, \omega}(A, B) - (A, B)\|_P = O(a^\delta / M) \to 0$. Hence there exists $a_0(\omega) \in (0, 1)$ such that for all $a \in (0, a_0(\omega))$, $\sup_{\mathcal{B}_P(r)} \|D\Psi_{a, \omega}\|_P \le \frac{1 + \kappa_0(\omega)}{2} < 1$ and $\|\Psi_{a, \omega}(A, B) - (A, B)\|_P \le \frac{1 - \kappa_0(\omega)}{2} r$. By the Banach Contraction Mapping Theorem, $\Psi_{a, \omega}$ has a unique fixed point $z_a^* = (A_a^*, B_a^*) \in \mathcal{B}_P(r)$ which is exponentially attracting on $\operatorname{int}\mathcal{B}_P(r)$, yielding a genuine period-3 orbit $(A_a^*, B_a^*) \to (C_a^*, A_a^*) \to (B_a^*, C_a^*) \to (A_a^*, B_a^*)$ in $\mathcal{C}^2 \times \mathcal{C}^2$ (since $\gcd(2, 3) = 1$, 3 full iterations equal $\Psi_{a, \omega}^2$). Finally, for arbitrary $m, n \ge 2$, construct the strictly positive block-$2 \times 2$ kernel $K_a^{(m, n)}$ by replicating row 1 of $K_a$ $m - 1$ times (with marginals $P_1 / (m - 1)$ each, and row $m$ having marginal $P_2$) and column 1 $n - 1$ times (with marginals $Q_1 / (n - 1)$ each, and column $n$ having marginal $Q_2$). By the exact transverse decoupling in Theorem 2(c), the $m + n - 4$ transverse eigenmodes of the 3-full-step map have exact eigenvalues $(1 - \omega)^3$ with $|1 - \omega|^3 = (\omega - 1)^3 < 1$, giving an exponentially attracting period-3 cycle in $\mathcal{C}^m \times \mathcal{C}^n$ with an open basin $\mathcal{U} \subset \mathcal{C}^m \times \mathcal{C}^n$. Applying **Lemma 1.1(3)**—under which the missing total-log-scale coordinate $\Sigma_\ell = \bar{f}_\ell + \bar{g}_\ell$ contracts by the exact linear multiplier $(1 - \omega)^6 \in (0, 1)$ over every 3 full steps—this log-ratio cycle lifts uniquely to an **exponentially attracting period-3 cycle in the true 1-parameter scaling-gauge quotient $\mathcal{Q}_{m, n}$**, and hence to an **exponentially attracting period-3 transport-plan cycle** $(P^{(0)}, P^{(1)}, P^{(2)})$ whose basin in $\mathcal{Q}_{m, n}$ is $\mathcal{U} \times \mathbb{R}$. (It is not an isolated raw-scaling point in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ because (OR-SK) commutes with $(u, v) \mapsto (t u, t^{-1} v)$.) Because the projection $\pi : \mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n \to \mathcal{C}^m \times \mathcal{C}^n$ sending $(u, v) \mapsto ([\ln u], [\ln v])$ is continuous and open, the basin's preimage in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ is the exact same nonempty open (hence positive-Lebesgue-measure) gauge-invariant subset $\pi^{-1}(\mathcal{U}) \subset \mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$.

*Proof of (b).* Solving $C = (1 - \omega) A$, $A = (1 - \omega) B + 2\omega$, $B = (1 - \omega) C$ gives (16) identically. Since $\omega \in (1, 2)$, $A_{\mathrm{sat}} > |C_{\mathrm{sat}}| > B_{\mathrm{sat}} > 0$, so $A_{\mathrm{sat}} > 1, B_{\mathrm{sat}} > 1, C_{\mathrm{sat}} < -1$ hold simultaneously if and only if $B_{\mathrm{sat}} > 1 \iff 2\omega(\omega - 1)^2 > 1 + (\omega - 1)^3 = \omega(\omega^2 - 3\omega + 3) \iff \omega^2 - \omega - 1 > 0 \iff \omega > \varphi = \frac{1 + \sqrt{5}}{2}$. At any point where all three half-steps satisfy $|x_k| > 1$, the tropical 3-half-step Jacobian is $M_{\mathrm{sat}} = \begin{pmatrix} 0 & 1 - \omega \\ (\omega - 1)^2 & 0 \end{pmatrix}$, whose weighted $\ell_\infty$ norm at $\gamma = (\omega - 1)^{-1/2}$ is identically $(\omega - 1)^{3/2} < 1$.

Now specialize to $a = 2^{-16}$ and $e^{\alpha_*} = 2^8 \cdot \frac{2^8 + 2^{-16}}{1 + 2^{-8}} = \frac{2^{24} + 1}{2^8 + 1} = 65281$. By construction, $x^* = 8\ln 2$ satisfies $x^* + f_a(x^*) = \alpha_*$, so $(x^*, x^*)$ is the exact unique fixed point of (4) (with scaled coordinate $x^*/M = \frac{1}{2}$). To compute the exact second singular value $\vartheta$ for both $2 \times 2$ and all block-replicated $m \times n$ kernels:
- For the symmetric $2 \times 2$ optimal plan $\widetilde{P}^* = \operatorname{diag}(\tilde{u}^*) K_a \operatorname{diag}(\tilde{v}^*)$ (with marginals $P = Q$ and $\tilde{u}_1^*/\tilde{u}_2^* = \tilde{v}_1^*/\tilde{v}_2^* = e^{x^*}$), the row-stochastic transition matrix $T_r := \operatorname{diag}(P)^{-1}\widetilde{P}^*$ has conditional row probabilities $T_{r, 11} = \frac{e^{x^*}}{e^{x^*} + a}$ and $T_{r, 21} = \frac{a e^{x^*}}{a e^{x^*} + 1}$, so the symmetric normalized plan $\widetilde{M} := \operatorname{diag}(P)^{-1/2}\widetilde{P}^*\operatorname{diag}(P)^{-1/2} = \operatorname{diag}(P)^{1/2} T_r \operatorname{diag}(P)^{-1/2}$ is similar to $T_r$ and has eigenvalues $\lambda_1 = 1$ and
$$
\lambda_2 = \operatorname{tr}(T_r) - 1 = T_{r, 11} - T_{r, 21}
= \frac{e^{x^*}}{e^{x^*} + a} - \frac{a e^{x^*}}{a e^{x^*} + 1}
= \frac{(1 - a^2) e^{x^*}}{(e^{x^*} + a)(1 + a e^{x^*})}
= \frac{16711935}{16777217} > 0,
$$
which is the contrast of the two conditional row probabilities; hence $\sigma_2(\widetilde{M}) = \lambda_2 = \frac{16711935}{16777217}$.
- For any $m, n \ge 2$, the block-replicated optimal plan has entries $P^{(m, n)*}_{ij} = \frac{p_i}{P_{b(i)}} \widetilde{P}^*_{b(i), c(j)} \frac{q_j}{Q_{c(j)}}$, so its normalized plan factors identically as $M^{(m, n)} := \operatorname{diag}(p)^{-1/2} P^{(m, n)*} \operatorname{diag}(q)^{-1/2} = U \widetilde{M} V^\top$, where $U \in \mathbb{R}^{m \times 2}$ ($U_{i, r} := \mathbf{1}_{i \in I_r}\sqrt{p_i / P_r}$) and $V \in \mathbb{R}^{n \times 2}$ ($V_{j, s} := \mathbf{1}_{j \in J_s}\sqrt{q_j / Q_s}$) satisfy $U^\top U = I_2$ and $V^\top V = I_2$. Because $U$ and $V$ are isometric embeddings, the nonzero singular values of $M^{(m, n)}$ coincide identically with those of $\widetilde{M}$; in particular, $\vartheta = \sigma_2(M^{(m, n)}) = \frac{16711935}{16777217}$ for every $m, n \ge 2$.

Exact rational arithmetic verifies $\left(\frac{881}{10000}\right)^2 < 1 - \vartheta^2 < \left(\frac{882}{10000}\right)^2$, hence $\omega_{\mathrm{opt}} = \frac{2}{1 + \sqrt{1 - \vartheta^2}} \in \big[\frac{20000}{10882}, \frac{20000}{10881}\big] =: [\omega_-, \omega_+]$. Using the exact rational Taylor bracket $\ln 2 \in \big(\frac{6931}{10000}, \frac{6932}{10000}\big)$ (so $M = 16\ln 2 \in (11, \frac{111}{10})$) and the exact identity $\bar{\alpha} := \alpha_* / M = 1 - \frac{1}{M}\ln\frac{1 + 2^{-8}}{1 + 2^{-24}} \in \big(1 - \frac{1}{2816}, 1\big)$, we certify in pure rational interval arithmetic (`verify.py`, Section 4) on the weighted $\ell_\infty$ box $\mathcal{B} = \{(u, v) : \max(|u - \frac{231}{100}|,\, \frac{11}{10}|v - \frac{162}{100}|) \le \frac{1}{10}\}$ for EVERY $\omega \in [\omega_-, \omega_+]$:
1. Every point $(x_0, x_1) \in \mathcal{B}$ produces $x_1 > \frac{3}{2}$, $x_2 < -\frac{3}{2}$, $x_3 > \frac{3}{2}$ (margin $\delta = \frac{1}{2}$ from $\pm 1$, hence $a^\delta = 2^{-8} = \frac{1}{256}$);
2. Each single-step Jacobian $J(x_k) = \begin{pmatrix} 0 & 1 \\ 1 - \omega & -\omega g_a'(x_k) \end{pmatrix}$ satisfies $\|J(x_k)\|_{11/10} \le \max\!\left(\frac{10}{11},\, \frac{11}{10}(\omega_+ - 1) + \frac{\omega_+}{256}\right) < \frac{93}{100}$, so $\|D\Psi_{a, \omega}(z)\|_{11/10} \le \left(\frac{93}{100}\right)^3 = \frac{804357}{1000000} < \frac{81}{100} < 1$ uniformly on $\mathcal{B}$;
3. The center displacement satisfies $\|\Psi_{a, \omega}(z_0) - z_0\|_{11/10} < \frac{9}{1000} < (1 - \frac{81}{100}) \cdot \frac{1}{10} = \frac{19}{1000}$.

Hence $\Psi_{a, \omega_{\mathrm{opt}}}$ maps $\mathcal{B}$ into itself as a strict contraction with factor $< \frac{81}{100}$, so its unique fixed point in $\mathcal{B}$ yields an exponentially attracting period-3 limit cycle in $\mathcal{C}^2 \times \mathcal{C}^2$ strictly disjoint from the fixed-point class corresponding to $(\frac{1}{2}, \frac{1}{2})$. By the block-$2 \times 2$ transverse decoupling, isometric $\sigma_2$ preservation, and **Lemma 1.1(3)** (total-log-scale 3-step contraction multiplier $(1 - \omega_{\mathrm{opt}})^6 \in (0, 1)$), this lifts uniquely for every $m, n \ge 2$ to an **exponentially attracting period-3 limit cycle in $\mathcal{Q}_{m, n}$**—and hence an **exponentially attracting period-3 transport-plan cycle** $(P^{(0)}, P^{(1)}, P^{(2)})$—whose basin in $\mathcal{Q}_{m, n}$ is $\mathcal{U} \times \mathbb{R}$ and whose preimage in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$ is the same nonempty open (positive-Lebesgue-measure) gauge-invariant set $\pi^{-1}(\mathcal{U})$. $\square$

---

## 6. Proof of Theorem 5 (Exact Speedup Law $\frac{\omega}{2 - \omega}$: $3\times$ vs. $1\times$ in the High-$\vartheta$ Regime)

**Theorem 5.** *Let $K \in \mathbb{R}_{>0}^{m \times n}$ have second singular value $\vartheta \in (0, 1)$ at the optimal coupling, so standard Sinkhorn has local asymptotic rate $\rho_{\mathrm{SK}} = \vartheta^2$ and OR-Sinkhorn has local rate $\rho_{\mathrm{SOR}}(\omega, \vartheta)$ given by Young's SOR formula (Thibault et al. 2021, Prop. 2; Lehmann et al. 2022, Thm. 1, eq. (4)). As an algebraic consequence of this local spectral-radius formula:*
1. *For every fixed $\omega \in (1, 2)$ and every $\vartheta \in \left(\frac{2\sqrt{\omega - 1}}{\omega}, 1\right)$ (i.e. $\omega < \omega_{\mathrm{opt}}(\vartheta)$), writing $r := \sqrt{\rho_{\mathrm{SOR}}(\omega, \vartheta)} = \frac{\omega\vartheta + \sqrt{\omega^2\vartheta^2 - 4(\omega - 1)}}{2} \in (\sqrt{\omega - 1}, 1)$,*
   $$
   \frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = \frac{\omega^2 r^2}{r^2 - (\omega - 1)^2} > \frac{\omega}{2 - \omega},
   \qquad
   \lim_{\vartheta \to 1^-} \frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = \frac{\omega}{2 - \omega}.
   \tag{20}
   $$
2. *Under Lehmann et al.'s (2022, Thm. 3) global bound $\omega < \frac{2}{1 + \Lambda(K)} \le \frac{2}{1 + \vartheta}$, the local speedup factor vanishes as $\vartheta \to 1^-$:*
   $$
   \lim_{\vartheta \to 1^-} \sup_{0 < \omega < \frac{2}{1 + \vartheta}} \frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = 1.
   \tag{21}
   $$
3. *At our universal $2 \times 2$ / block-$2 \times 2$ ceiling $\omega = \frac{3}{2}$, $\rho_{\mathrm{SOR}}(\frac{3}{2}, \vartheta) = \frac{1}{2}$ for all $\vartheta \in (0, \frac{2\sqrt{2}}{3}]$ (giving spectral-gap ratio $\frac{1/2}{1 - \vartheta^2}$, which is $< 1$ for well-conditioned kernels—e.g. $\frac{2}{3}$ at $\vartheta = \frac{1}{2}$), while throughout the **high-$\vartheta$ regime** $\vartheta \in (\frac{2\sqrt{2}}{3}, 1)$ the spectral-gap ratio satisfies $\frac{1 - \rho_{\mathrm{SOR}}(3/2, \vartheta)}{1 - \vartheta^2} > 3$ with limit $3$ as $\vartheta \to 1^-$.*

*Proof.* (1) Since $r$ solves $r^2 - \omega\vartheta r + (\omega - 1) = 0$, we have $\vartheta = \frac{r^2 + \omega - 1}{\omega r}$, whence
$$
1 - \vartheta^2
= \frac{\omega^2 r^2 - (r^2 + \omega - 1)^2}{\omega^2 r^2}
= \frac{(\omega r - r^2 - \omega + 1)(\omega r + r^2 + \omega - 1)}{\omega^2 r^2}
= \frac{(1 - r)(r - (\omega - 1))(r + 1)(r + \omega - 1)}{\omega^2 r^2}.
$$
Canceling $(1 - r)(1 + r) = 1 - r^2 = 1 - \rho_{\mathrm{SOR}}(\omega, \vartheta) > 0$ yields $\frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = \frac{\omega^2 r^2}{r^2 - (\omega - 1)^2} = \frac{\omega^2}{1 - (\omega - 1)^2/r^2}$. Since $r \in (\sqrt{\omega - 1}, 1)$ is strictly increasing in $\vartheta$ with $\lim_{\vartheta \to 1^-} r = 1$, $\frac{\omega^2}{1 - (\omega - 1)^2/r^2}$ decreases strictly toward $\frac{\omega^2}{1 - (\omega - 1)^2} = \frac{\omega^2}{\omega(2 - \omega)} = \frac{\omega}{2 - \omega}$.

(2) For $\vartheta \in (\frac{1}{\sqrt{2}}, 1)$ and $\omega_L := \frac{2}{1 + \vartheta} \in (1, 2(2 - \sqrt{2}))$, we have $\omega_L < \omega_{\mathrm{opt}}(\vartheta)$ (since $\vartheta > \sqrt{1 - \vartheta^2}$), and for every $\omega \in (0, \omega_L)$ monotonicity of $\rho_{\mathrm{SOR}}(\cdot, \vartheta)$ on $(0, \omega_{\mathrm{opt}}]$ gives $\rho_{\mathrm{SOR}}(\omega, \vartheta) > \rho_{\mathrm{SOR}}(\omega_L, \vartheta)$. At $\omega = \omega_L = \frac{2}{1 + \vartheta}$, letting $\delta := 1 - \vartheta \to 0^+$, we have $\omega_L - 1 = \frac{\delta}{2 - \delta}$, $\omega_L \vartheta = \frac{2(1 - \delta)}{2 - \delta}$, and
$$
\omega_L^2 \vartheta^2 - 4(\omega_L - 1) = \frac{4(1 - \delta)^2 - 4\delta(2 - \delta)}{(2 - \delta)^2} = \frac{4(1 - 4\delta + 2\delta^2)}{(2 - \delta)^2},
$$
so $r_L = \frac{1 - \delta + \sqrt{1 - 4\delta + 2\delta^2}}{2 - \delta} = 1 - \delta + O(\delta^2)$. Plugging into (20):
$$
\frac{1 - \rho_{\mathrm{SOR}}(\omega_L, \vartheta)}{1 - \vartheta^2} = \frac{\omega_L^2 r_L^2}{r_L^2 - (\omega_L - 1)^2} \longrightarrow \frac{1^2 \cdot 1^2}{1^2 - 0^2} = 1 \qquad (\delta \to 0^+).
$$
(3) Follows immediately from (1) at $\omega = \frac{3}{2}$, where $\frac{2\sqrt{\omega - 1}}{\omega} = \frac{2\sqrt{2}}{3}$, $\omega - 1 = \frac{1}{2}$, and $\frac{\omega}{2 - \omega} = 3$; at $\vartheta = \frac{1}{2} \le \frac{2\sqrt{2}}{3}$, $\frac{1 - 1/2}{1 - 1/4} = \frac{2}{3}$. $\square$

---

## 7. Verification Architecture (`verify.py`)

`verify.py` executes pure Python 3 exact rational arithmetic (`fractions.Fraction`, zero floats, zero complex literals, zero `assert` statements, `-O` safe). Its sections fall into two distinct verification roles:

| `verify.py` Section | Complete Universal Exact Certificate (Symbolic / Bernstein / SOS / Interval) | Exact Rational Spot Checks Accompanying Analytic Proof |
|---|---|---|
| **Section 0** | Fail-closed input validation & negative controls for all matrix, polynomial, Bernstein, interval, and $\mathbb{Q}(\sqrt{2})$ helpers. | — |
| **Section 1 (Thm. 1)** | — | Exact period-2 orbit and $p_{\mathrm{skew}}(-1)$ factorization across sampled $\Lambda \in (0, 1)$ and $\omega \ge \frac{2}{1+\Lambda}$ (accompanying the symbolic proof in Section 2). |
| **Section 2 (Lem. 2.1, Thm. 2)** | Symbolic polynomial identities for $\det A(\omega) = \omega^2$, $\operatorname{tr}(A^\top A) \le 6$ (1D Bernstein on $[1, \frac{4}{3}]$), $1 - \operatorname{tr} P(\omega) > 0$, $6 I_2 - B^\top B \succ 0$ ($LDL^\top$); exact $\mathbb{Q}(\sqrt{2})$ endpoint check at $\omega = 4 - 2\sqrt{2}$; exact $9\times 9$ rational time-domain SOS identity at $\omega = \frac{3}{2}$; exact 1D/2D Bernstein positivity of $P_{1/6}(\omega, c)$ over all of $[1, \frac{3}{2}] \times [-1, 1]$. | Sampled $2\times 2$ kernels for Lemma 2.1; sampled $\omega \in (1, 4 - 2\sqrt{2})$ for the 6-entry Circle identity (9) and $4 \times 4$ two-step $LDL^\top$ matrices; sampled $\Lambda = 0$ contraction checks. |
| **Section 3 (Thm. 3)** | Exact symbolic Seiler–Carrasco period-3 phase numerator; exact 1D Bernstein positivity of $R(\omega)$ and $5\omega - \omega^2 - 5$ on $[\frac{3}{2}, \frac{89}{50}]$; exact 5-rectangle 2D Bernstein positivity of $N(\omega, c) > 0$ over all of $[\frac{3}{2}, \frac{89}{50}] \times [-1, 1]$ (certifying $S_{\omega, c_{32}}^{(L_3(\omega))}(\theta) \ge 0$ everywhere); exact bracket on $\omega_{\mathrm{Popov}}$. | Sampled $\omega$ on the second branch $(4 - 2\sqrt{2}, 2)$ for the $2/\sqrt{\omega - 1}$ ratio; sampled $(\omega, \Lambda)$ pairs for strict-regime Cramer & Schur–Cohn cycles and equality kink cycles $(1/(\omega - 1), 1, 0)$ (including the left endpoint $\omega = \frac{3}{2}, \Lambda = 1, \alpha = \frac{5}{3} \to (2, 1, 0)$ and $\omega = \frac{5}{3}, \Lambda = \frac{7}{10}, \alpha = \frac{13}{10} \to (\frac{3}{2}, 1, 0)$). |
| **Section 4 (Lem. 1.1, Thm. 4)** | Exact symbolic skew-product scale-matrix identities $L_{\mathrm{scale}}(\omega)(1, -1)^\top = (1, -1)^\top$ and $(1, 1) L_{\mathrm{scale}}(\omega) = (1 - \omega)^2 (1, 1)$ (giving 3-step multiplier $(1 - \omega)^6$); certified exact rational Taylor bracket on $\ln 2$ and $M = 16\ln 2$; exact rational $\vartheta = \frac{16711935}{16777217}$ and $\omega_{\mathrm{opt}} \in [\frac{20000}{10882}, \frac{20000}{10881}]$; complete rational interval-arithmetic proof of the Banach Contraction Box $\mathcal{B}$ for all $\omega \in [\omega_-, \omega_+]$. | Sampled $\omega \in (\frac{3}{2}, 2)$ for the quadratic tropical orbit, Lyapunov equation $M_{\mathrm{trop}}^\top P(\omega) M_{\mathrm{trop}} - P(\omega) = -I_2$, and 3-step skew-product lift $(1 - \omega)^6 \in (0, 1)$; sampled $\omega \in (\varphi, 2)$ for the fully saturated cycle; exact $5 \times 5$ rational block-isometry $U^\top U = I_2$ spot check accompanying the analytic isometric-factorization proof for arbitrary $m, n \ge 2$. |
| **Section 5 (Thm. 5)** | Exact checks at $\omega = \frac{3}{2}$ for critical $\vartheta^2 = \frac{8}{9}$, asymptotic factor $3$, low-$\vartheta$ contrast $\frac{2}{3}$ at $\vartheta = \frac{1}{2}$, and the exact rational singular-value calculation showing limiting $\vartheta = \frac{1}{3}$ for $C = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ with $a = (\frac{3}{4}, \frac{1}{4}), b = (\frac{1}{4}, \frac{3}{4})$ (accompanying the analytic cross-ratio limit $\Lambda(K) \to 1^-$). | Sampled $(\omega, r)$ pairs verifying the rational speedup identity (20) and strict lower bound $> \frac{\omega}{2-\omega}$. |
| **Section 6** | Self-AST audit certifying 0 float/complex literals, 0 `assert` nodes, 0 `float()`/`complex()` calls, 0 `int / int` true divisions, 0 non-strict `zip()` calls, and 0 tautological checks. | — |

---

## References

- **Cuturi, M.** (2013). Sinkhorn distances: Lightspeed computation of optimal transport. *Advances in Neural Information Processing Systems* 26, 2292–2300. `arXiv:1306.0895`, DOI `10.48550/arXiv.1306.0895`.
- **Eisenmann, H., Soma, T., Tang, X., & Uschmajew, A.** (2026). Numerically stable variants of overrelaxation for operator Sinkhorn iteration. `arXiv:2603.12955v1`.
- **Franklin, J., & Lorenz, J.** (1989). On the scaling of multidimensional matrices. *Linear Algebra and its Applications* **114–115**, 717–735. DOI `10.1016/0024-3795(89)90490-4`.
- **Hageman, L. A., & Porsching, T. A.** (1975). Aspects of nonlinear block successive overrelaxation. *SIAM Journal on Numerical Analysis* **12**(3), 316–335.
- **Heath, W. P., Carrasco, J., & de la Sen, M.** (2015). Second-order counterexamples to the discrete-time Kalman conjecture. *Automatica* **60**, 140–144. DOI `10.1016/j.automatica.2015.07.005`.
- **Knight, P. A.** (2008). The Sinkhorn–Knopp algorithm: Convergence and applications. *SIAM Journal on Matrix Analysis and Applications* **30**(1), 261–275. DOI `10.1137/060659624`.
- **Lehmann, T., von Renesse, M.-K., Sambale, A., & Uschmajew, A.** (2022). A note on overrelaxation in the Sinkhorn algorithm. *Optimization Letters* **16**(8), 2209–2220. `arXiv:2012.12562v3`, DOI `10.1007/s11590-021-01830-0`.
- **Peyré, G., & Cuturi, M.** (2019). Computational optimal transport: With applications to data science. *Foundations and Trends in Machine Learning* **11**(5–6), 355–607. DOI `10.1561/2200000073`.
- **Seiler, P., & Carrasco, J.** (2021). Construction of periodic counterexamples to the discrete-time Kalman conjecture. *IEEE Control Systems Letters* **5**(4), 1291–1296. `arXiv:2009.02468v1`, DOI `10.1109/LCSYS.2020.3033443`.
- **Sinkhorn, R., & Knopp, P.** (1967). Concerning nonnegative matrices and doubly stochastic matrices. *Pacific Journal of Mathematics* **21**(2), 343–348. DOI `10.2140/pjm.1967.21.343`.
- **Soma, T., & Uschmajew, A.** (2026). Accelerating operator Sinkhorn iteration with overrelaxation. *Mathematical Programming* (published online 2026). `arXiv:2410.14104v2`, DOI `10.1007/s10107-026-02361-1`.
- **Thibault, A., Chizat, L., Dossal, C., & Papadakis, N.** (2021). Overrelaxed Sinkhorn–Knopp algorithm for regularized optimal transport. *Algorithms* **14**(5), 143. `arXiv:1711.01851v2`, DOI `10.3390/a14050143`.
- **Young, D. M.** (1971). *Iterative Solution of Large Linear Systems*. Academic Press, New York.
