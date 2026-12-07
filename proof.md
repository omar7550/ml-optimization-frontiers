# Exact Convergence–Divergence Frontiers for Direct 3-Block ADMM: Convex Optimization vs. Maximally Monotone Inclusions

## Abstract

Chen, He, Ye, and Yuan (*Math. Program.* 155, 2016) proved that the direct extension of the Alternating Direction Method of Multipliers (ADMM) to 3-block separable convex optimization can diverge in general, launching a decade-long line of sufficient-condition analyses under block strong convexity (Han & Yuan 2012; Chen, Shen, & You 2013; Lin, Ma, & Zhang 2015; Li, Sun, & Toh 2015; Cai, Han, & Yuan 2017; Han 2022) alongside recent periodic-orbit counterexamples (Xu & Wang 2026). Despite this extensive literature, the **exact sharp infimal threshold** on the dimensionless strong-convexity modulus $c_i := \frac{\mu_i}{\beta \|A_i\|^2}$ separating unconditional residual/strong-block convergence from worst-case exponential divergence has remained open—even when only a single block is strongly convex—and the corresponding frontier for 3-block maximally monotone inclusions has not been characterized.

We resolve these frontiers with closed-form rational Lyapunov certificates over $\mathbb{Q}(\tau)$ and matching explicit divergence converses, all verified in exact Python 3 stdlib rational arithmetic ([verify.py](./verify.py)):

1. **Theorem 1 (Exact Sharp 1-Block Strongly Convex Frontier — All Block Positions, All $\tau \in (0, 1]$):** For direct 3-block ADMM with arbitrary dual step size $\tau \in (0, 1]$ and **any single** $\mu_{i_0}$-strongly convex block $i_0 \in \{1, 2, 3\}$ (with **no** injectivity or full-column-rank assumption on $A_1, A_2, A_3$), whenever
   $$c_{i_0} := \frac{\mu_{i_0}}{\beta \|A_{i_0}\|^2} > \frac{\tau}{4} \qquad \Longleftrightarrow \qquad \beta < \frac{4\,\mu_{i_0}}{\tau\,\|A_{i_0}\|^2},$$
   direct 3-block ADMM unconditionally guarantees strict Lyapunov descent, $O(1/K)$ ergodic and best-iterate primal-feasibility and step-residual decay, strong convergence $x_{i_0}^k \to x_{i_0}^*$ of the strongly convex block, and boundedness of the image-dual trajectory $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$; under the standard additional hypothesis that the primal sequence $\{x^k\}$ is bounded (e.g., via coercivity or full column rank of $A_i$), every weak cluster point is a KKT point and $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ converges weakly to a KKT image-dual point. We give explicit closed-form rational Lyapunov functions $P^{(3)}(\tau), P^{(2)}(\tau), P^{(1)}(\tau)$ over $\mathbb{Q}(\tau)$ whose exact symbolic $LDL^T$ pivots are Bernstein-positive on $(0, 1]$, together with exact symbolic kernel-basis Schur-complement perturbations certifying strict positive definiteness for every $c_{i_0} > \frac{\tau}{4}$. Conversely, for **every** $\tau \in (0, 2)$, **every** block position $i_0 \in \{1, 2, 3\}$, and **every** $0 < c < \frac{\tau}{4}$, direct 3-block ADMM diverges exponentially on an explicit 3-dimensional real quadratic instance with Gram matrix $A^T A = (1 - \varepsilon)\mathbf{1}\mathbf{1}^T + \varepsilon I_3 \succ 0$: all three block positions share the **identical** characteristic polynomial $\frac{1}{1+c}A(r) Q_\varepsilon(r)$ and exact 3rd Hurwitz determinant $\Delta_3(\tau, c, \varepsilon) = 64\,\tau\,c^2\,(4c - \tau)\,\varepsilon^2 + O(\varepsilon^3) < 0$. This establishes $\frac{\tau}{4}$ as the exact sharp threshold for the scoped convergence guarantee on $\tau \in (0, 1]$: for every $c_{i_0} > \frac{\tau}{4}$, strict coercivity gives the quantitative $O(1/K)$ squared-residual rate above; at boundary equality $c_{i_0} = \frac{\tau}{4}$, the boundary Lyapunov functions and explicit kernel bases still imply unconditional qualitative residual convergence ($r^k \to 0$, $v_j^k \to 0$, $d_{i_0}^k \to 0$, $x_{i_0}^k \to x_{i_0}^*$, plus Lemma 3's conditional KKT lift when $\{x^k\}$ is bounded), while every $0 < c_{i_0} < \frac{\tau}{4}$ admits exponential divergence.
2. **Theorem 2 (Exact Sharp 1-Block Maximally Monotone Frontier & Exact Factor-of-2 Separation):** For direct 3-block ADMM applied to 3-block maximally monotone inclusions at $\tau = 1$ with **any single** $\mu_{i_0}$-strongly monotone block $i_0 \in \{1, 2, 3\}$ (no injectivity required), whenever
   $$c_{i_0} > \frac{1}{2} \qquad \Longleftrightarrow \qquad \beta < \frac{2\,\mu_{i_0}}{\|A_{i_0}\|^2},$$
   three parameter-free 3-term sum-of-squares Lyapunov identities (using zero objective values) unconditionally certify $O(1/K)$ ergodic and best-iterate residual decay, strong convergence $x_{i_0}^k \to x_{i_0}^*$, and boundedness of $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$, with weak convergence to a KKT image-dual point whenever $\{x^k\}$ is bounded. Conversely, on $\mathbb{R}^2 \cong \mathbb{C}$ with $A_1 = A_2 = A_3 = I_2$ and linear maximal monotone operators $T_j = z_j I$ ($\operatorname{Re}(z_j) \ge 0$), the characteristic polynomial is **identically permutation-symmetric** in $(z_1, z_2, z_3)$, and setting $z_{i_0} = c > 0$ (symmetric quadratic) and $z_j = i\varepsilon$ ($j \ne i_0$, skew-symmetric monotone) yields an unstable root with $|r|^2 = 1 + \frac{2(1 - 2c)}{c}\varepsilon^2 + O(\varepsilon^3) > 1$ for **every** $0 < c < \frac{1}{2}$ and **every** $\tau > 0$. At $\tau = 1$, this proves an **exact factor-of-2 separation** in the infimal residual-convergence threshold between convex optimization ($c_{i_0} > \frac{1}{4}$) and maximally monotone inclusions ($c_{i_0} > \frac{1}{2}$) on every block position.
3. **Theorem 3 (Certified 2-Block & 3-Block Maximally Monotone Threshold Brackets and $>2\times$ Convex Breaking at $\tau = 1$):** Using the exact Schur–Cohn stability criterion $M := |A|^2 - 1 > 0$ and $2M\operatorname{Re}(D) - |D|^2 > 0$ (where $A = \prod_{j=1}^3 (1 + z_j)$ and $D = \bar{A} e_2 - \bar{e}_2$), we bracket the infimal equal-modulus maximally monotone residual-convergence thresholds in exact rational arithmetic as
   $$c_{\mathrm{pair}}^* \in \left(\frac{14978}{100000},\; \frac{3}{20}\right) = (0.14978,\; 0.15) \quad \text{for each pair } (1,2), (1,3), (2,3),$$
   $$c_{3,\mathrm{eq}}^* \in \left(\frac{9287}{100000},\; \frac{93}{1000}\right) = (0.09287,\; 0.093),$$
   via exact rational lower-bound divergence witnesses and strictly positive-definite rational monotone Lyapunov certificates at $c = \frac{3}{20}$ and $c = \frac{93}{1000}$. For convex optimization, strictly positive-definite rational Lyapunov certificates break **both** monotone threshold lower bounds by more than $2\times$ (yielding unconditional strong convergence of all image trajectories $A_i x_i^k \to A_i x_i^*$, vanishing objective gaps, $O(1/K)$ residual decay, and strong convergence of every strongly convex block):
   - **All three 2-block pairs:** $c = \frac{7}{100} = 0.07 < \frac{1}{2} \cdot \frac{14978}{100000}$ ($28.57\times$ sharper than Lin–Ma–Zhang 2015's $c \ge 2$);
   - **3-block equal modulus:** $c = \frac{9}{200} = 0.045 < \frac{1}{2} \cdot \frac{9287}{100000}$ ($\approx 66.7\times$ sharper than Han–Yuan 2012's 3-block benchmark $c_i > 3$).

---

## 1. Setup, Notation, and Exact $p^k$-Cancellation Framework

### 1.1 Problem Classes and Algorithm

Let $\mathcal{X}_1, \mathcal{X}_2, \mathcal{X}_3, \mathcal{Y}$ be real Hilbert spaces, $A_i : \mathcal{X}_i \to \mathcal{Y}$ be nonzero bounded linear operators ($i \in \{1, 2, 3\}$), and $b \in \mathcal{Y}$. Given penalty $\beta > 0$ and dual step size $\tau > 0$, define the dimensionless strong-convexity / strong-monotonicity moduli
$$c_i := \frac{\mu_i}{\beta \|A_i\|^2} \ge 0 \qquad (i = 1, 2, 3).$$
By rescaling the objectives/operators by $\beta^{-1}$ and the dual variable by $\beta^{-1}$, we set $\beta = 1$ without loss of generality, so that $\mu_i = c_i \|A_i\|^2$.

- **Convex optimization class $\mathcal{C}(c_1, c_2, c_3)$:**
  $$\min_{x_1, x_2, x_3}\; f_1(x_1) + f_2(x_2) + f_3(x_3) \qquad \text{s.t.}\quad A_1 x_1 + A_2 x_2 + A_3 x_3 = b,$$
  where each $f_i : \mathcal{X}_i \to (-\infty, +\infty]$ is proper, closed, and $\mu_i$-strongly convex ($\mu_i = c_i \|A_i\|^2 \ge 0$), a KKT point $(x_1^*, x_2^*, x_3^*, \lambda^*)$ exists ($A_i^* \lambda^* \in \partial f_i(x_i^*)$ and $\sum_{i=1}^3 A_i x_i^* = b$), and each Gauss–Seidel subproblem attains a minimizer along the trajectory.
- **Maximally monotone inclusion class $\mathcal{M}(c_1, c_2, c_3)$:**
  Find $(x_1^*, x_2^*, x_3^*, \lambda^*)$ satisfying
  $$A_i^* \lambda^* \in T_i(x_i^*) \quad (i = 1, 2, 3), \qquad A_1 x_1^* + A_2 x_2^* + A_3 x_3^* = b,$$
  where each $T_i : \mathcal{X}_i \rightrightarrows \mathcal{X}_i$ is $\mu_i$-strongly maximally monotone ($\langle x - y, w - z \rangle \ge \mu_i \|x - y\|^2$ for all $w \in T_i(x), z \in T_i(y)$), a KKT solution exists, and each block subproblem is solvable along the trajectory.

With the standard augmented Lagrangian $L_1(x_1, x_2, x_3, \lambda) := \sum_{i=1}^3 f_i(x_i) - \langle \lambda, \sum_{i=1}^3 A_i x_i - b \rangle + \frac{1}{2}\|\sum_{i=1}^3 A_i x_i - b\|^2$, **Direct 3-Block ADMM** updates $(x_1^{k+1}, x_2^{k+1}, x_3^{k+1}, \lambda^{k+1})$ sequentially for $k \ge 0$:
$$\begin{aligned}
0 &\in T_1(x_1^{k+1}) - A_1^* \big(\lambda^k - (A_1 x_1^{k+1} + A_2 x_2^k + A_3 x_3^k - b)\big), \\
0 &\in T_2(x_2^{k+1}) - A_2^* \big(\lambda^k - (A_1 x_1^{k+1} + A_2 x_2^{k+1} + A_3 x_3^k - b)\big), \\
0 &\in T_3(x_3^{k+1}) - A_3^* \big(\lambda^k - (A_1 x_1^{k+1} + A_2 x_2^{k+1} + A_3 x_3^{k+1} - b)\big), \\
\lambda^{k+1} &= \lambda^k - \tau \big(A_1 x_1^{k+1} + A_2 x_2^{k+1} + A_3 x_3^{k+1} - b\big),
\end{aligned}$$
where $T_i = \partial f_i$ in the convex case $\mathcal{C}(c_1, c_2, c_3)$.

### 1.2 Image-Space Reduction (No Injectivity Needed)

Define the image-space variables in $\mathcal{Y}$:
$$u_i^k := A_i x_i^k, \qquad d_i^k := u_i^k - u_i^*, \qquad v_i^{k+1} := u_i^{k+1} - u_i^k = d_i^{k+1} - d_i^k,$$
$$r^k := \sum_{i=1}^3 d_i^k = \sum_{i=1}^3 A_i x_i^k - b, \qquad p^k := \lambda^k - \lambda^*,$$
so that $d_1^k = r^k - d_2^k - d_3^k$, $v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1}$, and $p^{k+1} = p^k - \tau r^{k+1}$.

From the three subproblem optimality inclusions, for every $k \ge 0$ there exist image-space dual vectors $g_i^{k+1} \in \mathcal{Y}$ satisfying $A_i^* g_i^{k+1} \in T_i(x_i^{k+1})$ (or $\partial f_i(x_i^{k+1})$) and
$$\begin{aligned}
g_3^{k+1} - \lambda^* &= p^k - r^{k+1}, \\
g_2^{k+1} - \lambda^* &= p^k - r^{k+1} + v_3^{k+1}, \\
g_1^{k+1} - \lambda^* &= p^k - r^{k+1} + v_2^{k+1} + v_3^{k+1}.
\end{aligned}$$
Since $\lambda^{k-1} = \lambda^k + \tau r^k$ for all $k \ge 1$, the previous-step vectors $A_i^* g_i^k \in T_i(x_i^k)$ satisfy, for all $k \ge 1$,
$$\begin{aligned}
g_3^k - \lambda^* &= p^k + (\tau - 1) r^k, \\
g_2^k - \lambda^* &= p^k + (\tau - 1) r^k + v_3^k, \\
g_1^k - \lambda^* &= p^k + (\tau - 1) r^k + v_2^k + v_3^k.
\end{aligned}$$

**Lemma 1 (Image-Space Inequalities Without Injectivity).** For every $i \in \{1, 2, 3\}$, every $k \ge 1$, and any certified lower-bound modulus $0 \le \tilde{c}_i \le c_i$ (so $\tilde{\mu}_i := \tilde{c}_i \|A_i\|^2 \le \mu_i$ and $\|A_i(x - y)\|^2 \le \|A_i\|^2 \|x - y\|^2$):
1. *(Monotone class $\mathcal{M}$)* The following two quadratic quantities are nonnegative:
   $$I_{1,i}(\tilde{c}_i) := \langle d_i^{k+1}, g_i^{k+1} - \lambda^* \rangle - \tilde{c}_i \|d_i^{k+1}\|^2 \ge \mu_i \|x_i^{k+1} - x_i^*\|^2 - \tilde{c}_i \|d_i^{k+1}\|^2 \ge 0,$$
   $$I_{2,i}(\tilde{c}_i) := \langle v_i^{k+1}, g_i^{k+1} - g_i^k \rangle - \tilde{c}_i \|v_i^{k+1}\|^2 \ge \mu_i \|x_i^{k+1} - x_i^k\|^2 - \tilde{c}_i \|v_i^{k+1}\|^2 \ge 0.$$
2. *(Convex class $\mathcal{C}$)* Define the Bregman/KKT excess gap $h_i(x_i) := f_i(x_i) - f_i(x_i^*) - \langle A_i^* \lambda^*, x_i - x_i^* \rangle$. By $\mu_i$-strong convexity of $f_i$ and $A_i^* \lambda^* \in \partial f_i(x_i^*)$, $h_i(x_i) \ge \frac{\mu_i}{2}\|x_i - x_i^*\|^2 \ge \frac{\tilde{c}_i}{2}\|A_i(x_i - x_i^*)\|^2$, so the reduced gap
   $$\tilde{h}_i^k := h_i(x_i^k) - \frac{\tilde{c}_i}{2}\|d_i^k\|^2 \ge \frac{\mu_i}{2}\|x_i^k - x_i^*\|^2 - \frac{\tilde{c}_i}{2}\|A_i(x_i^k - x_i^*)\|^2 \ge 0$$
   is **nonnegative without requiring injectivity of $A_i$**. Moreover, applying $\tilde{\mu}_i$-strong convexity between $(x_i^{k+1}, x_i^*)$ and $(x_i^{k+1}, x_i^k)$ yields three nonnegative quantities:
   $$\begin{aligned}
   C_{1,i}(\tilde{c}_i) &:= \langle d_i^{k+1}, g_i^{k+1} - \lambda^* \rangle - \tilde{c}_i \|d_i^{k+1}\|^2 - \tilde{h}_i^{k+1} \ge 0, \\
   C_{2a,i}(\tilde{c}_i) &:= \langle v_i^{k+1}, g_i^{k+1} - \lambda^* \rangle - \frac{\tilde{c}_i}{2}\|v_i^{k+1}\|^2 - \frac{\tilde{c}_i}{2}\big(\|d_i^{k+1}\|^2 - \|d_i^k\|^2\big) - \big(\tilde{h}_i^{k+1} - \tilde{h}_i^k\big) \ge 0, \\
   C_{2b,i}(\tilde{c}_i) &:= \langle -v_i^{k+1}, g_i^k - \lambda^* \rangle - \frac{\tilde{c}_i}{2}\|v_i^{k+1}\|^2 + \frac{\tilde{c}_i}{2}\big(\|d_i^{k+1}\|^2 - \|d_i^k\|^2\big) - \big(\tilde{h}_i^k - \tilde{h}_i^{k+1}\big) \ge 0.
   \end{aligned}$$
   Note that $C_{2a,i}(\tilde{c}_i) + C_{2b,i}(\tilde{c}_i) = I_{2,i}(\tilde{c}_i)$ identically (all $\tilde{h}_i$ terms cancel), and if $\mu_i > 0$ then $\tilde{h}_i^{k+1} + \frac{\tilde{c}_i}{2}\|d_i^{k+1}\|^2 = h_i(x_i^{k+1}) \ge \frac{\mu_i}{2}\|x_i^{k+1} - x_i^*\|^2$.

*Proof.* Since $f_i$ is $\mu_i$-strongly convex and $\tilde{\mu}_i \le \mu_i$, $f_i$ is also $\tilde{\mu}_i$-strongly convex. Applying $\tilde{\mu}_i$-strong convexity at $x_i^{k+1}$ with subgradient $A_i^* g_i^{k+1} \in \partial f_i(x_i^{k+1})$ gives
$$f_i(x_i^*) \ge f_i(x_i^{k+1}) + \langle A_i^* g_i^{k+1}, x_i^* - x_i^{k+1} \rangle + \frac{\tilde{\mu}_i}{2}\|x_i^{k+1} - x_i^*\|^2,$$
which rearranges to $\langle d_i^{k+1}, g_i^{k+1} - \lambda^* \rangle - h_i(x_i^{k+1}) \ge \frac{\tilde{\mu}_i}{2}\|x_i^{k+1} - x_i^*\|^2 \ge \frac{\tilde{c}_i}{2}\|d_i^{k+1}\|^2$; substituting $h_i(x_i^{k+1}) = \tilde{h}_i^{k+1} + \frac{\tilde{c}_i}{2}\|d_i^{k+1}\|^2$ yields $C_{1,i}(\tilde{c}_i) \ge 0$. Applying the same inequality between $x_i^{k+1}$ and $x_i^k$ (in both directions) and substituting $h_i(x_i) = \tilde{h}_i + \frac{\tilde{c}_i}{2}\|d_i\|^2$ yields $C_{2a,i}(\tilde{c}_i) \ge 0$ and $C_{2b,i}(\tilde{c}_i) \ge 0$. Monotonicity in $\tilde{c}_i \le c_i$ lets every certificate proved for certified moduli $\tilde{c}_i$ apply automatically to all instances with actual moduli $c_i \ge \tilde{c}_i$. $\square$

### 1.3 State Basis, Step Basis, Exact $p^k$-Cancellation, and Conditional KKT Lift

Work in the 6-vector state basis and 9-vector step basis (over $\mathcal{Y}^6$ and $\mathcal{Y}^9$, identifying symmetric matrices with quadratic forms via $s^T P s := \sum_{a,b} P_{ab}\langle s_a, s_b \rangle$):
$$s_k := \big[p^k,\; d_2^k,\; d_3^k,\; r^k,\; v_2^k,\; v_3^k\big]^T, \qquad e_k := \big[p^k,\; d_2^k,\; d_3^k,\; r^k,\; v_2^k,\; v_3^k,\; r^{k+1},\; v_2^{k+1},\; v_3^{k+1}\big]^T.$$
For any symmetric $6 \times 6$ matrix $P$, scalar $\delta \ge 0$, certified moduli $0 \le \tilde{c}_i \le c_i$, and multipliers $d_1, d_2, d_3 \ge 0$, define the Lyapunov energy (for $k \ge 1$)
$$V_k := s_k^T P s_k + \delta \sum_{i=1}^3 \tilde{h}_i^k.$$
Setting $a_i = 1$ and $b_i = \delta + d_i \ge 0$ makes the $\tilde{h}_i$ coefficients telescope identically:
$$V_k - V_{k+1} = \sum_{i=1}^3 \Big(C_{1,i}(\tilde{c}_i) + (\delta + d_i)\,C_{2a,i}(\tilde{c}_i) + d_i\,C_{2b,i}(\tilde{c}_i)\Big) + \sum_{i=1}^3 \tilde{h}_i^{k+1} + e_k^T D e_k, \tag{1}$$
where $D \in \mathbb{R}^{9 \times 9}$ is the exact symmetric dissipation matrix assembled from $S_{\mathrm{curr}}^T P S_{\mathrm{curr}} - S_{\mathrm{next}}^T P S_{\mathrm{next}}$ minus the quadratic parts of $\sum_i (C_{1,i}(\tilde{c}_i) + (\delta + d_i)C_{2a,i}(\tilde{c}_i) + d_i C_{2b,i}(\tilde{c}_i))$.

**Lemma 2 (Exact $p^k$-Cancellation).** If $P_{0,0} = \frac{1}{2\tau}$, $P_{0,3} = P_{3,0} = -\frac{\delta}{2}$, and $P_{0,j} = P_{j,0} = 0$ for all $j \in \{1, 2, 4, 5\}$, then row $0$ and column $0$ of $D$ vanish **identically** for every $\tau > 0$, $\delta \ge 0$, and $d_1, d_2, d_3 \ge 0$.

*Proof.* The terms in $s_k^T P s_k - s_{k+1}^T P s_{k+1}$ linear in $p^k$ are $\langle p^k, r^{k+1} \rangle - \delta \langle p^k, r^k - r^{k+1} \rangle = \langle p^k, (1+\delta) r^{k+1} - \delta r^k \rangle$. In $\sum_i (C_{1,i} + (\delta + d_i)C_{2a,i} + d_i C_{2b,i})$, the terms linear in $p^k$ are
$$\sum_{i=1}^3 \langle d_i^{k+1}, p^k \rangle + \sum_{i=1}^3 (\delta + d_i) \langle v_i^{k+1}, p^k \rangle - \sum_{i=1}^3 d_i \langle v_i^{k+1}, p^k \rangle = \langle r^{k+1}, p^k \rangle + \delta \langle r^{k+1} - r^k, p^k \rangle,$$
which matches identically. When $\delta = 0$, all $\tilde{h}_i^k$ vanish from $V_k$ and (1) reduces to the pure maximally monotone identity $V_k - V_{k+1} = \sum_{i=1}^3 (I_{1,i}(\tilde{c}_i) + d_i I_{2,i}(\tilde{c}_i)) + e_k^T D e_k$. $\square$

**Lemma 3 (Conditional KKT Cluster Points and Opial Weak Image-Dual Convergence).** Suppose that along a direct 3-block ADMM trajectory for an instance in $\mathcal{C}(c_1, c_2, c_3)$ or $\mathcal{M}(c_1, c_2, c_3)$:
1. $r^k \to 0$, $v_1^k, v_2^k, v_3^k \to 0$ strongly in $\mathcal{Y}$;
2. for every KKT point $(x^*, \lambda^*)$ with image $u^* = (A_1 x_1^*, A_2 x_2^*, A_3 x_3^*)$, the Lyapunov energy $V_k(x^*, \lambda^*)$ is monotonically nonincreasing for $k \ge 1$, satisfies $\tilde{h}_i^k(x^*, \lambda^*) \to 0$ (when $\delta > 0$), and has a strictly positive-definite leading $3 \times 3$ metric $P_{\mathrm{lim}} \succ 0$ on $(p^k, d_2^k, d_3^k)$ (modulo $r^k, v_2^k, v_3^k \to 0$);
3. the primal iterate sequence $\{x^k\} = \{(x_1^k, x_2^k, x_3^k)\}$ is bounded in $\mathcal{X}_1 \times \mathcal{X}_2 \times \mathcal{X}_3$ (guaranteed, for example, when the blocks are coercive or the maps $A_i$ have full column rank / bounded inverses on their ranges).

Then: (a) every weak cluster point $(\bar{x}, \bar{\lambda})$ of $\{(x^k, \lambda^k)\}$ is a KKT point of the problem; and (b) the full image-dual sequence $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ converges weakly in $\mathcal{Y}^4$ to a single KKT image-dual point $(\bar{u}_1, \bar{u}_2, \bar{u}_3, \bar{\lambda})$.

*Proof.* Consider the primal-dual KKT operator $\mathcal{T}_{\mathrm{KKT}} : \mathcal{X}_1 \times \mathcal{X}_2 \times \mathcal{X}_3 \times \mathcal{Y} \rightrightarrows \mathcal{X}_1 \times \mathcal{X}_2 \times \mathcal{X}_3 \times \mathcal{Y}$ defined by
$$\mathcal{T}_{\mathrm{KKT}}(x_1, x_2, x_3, \lambda) := \big(T_1(x_1) - A_1^* \lambda,\; T_2(x_2) - A_2^* \lambda,\; T_3(x_3) - A_3^* \lambda,\; A_1 x_1 + A_2 x_2 + A_3 x_3 - b\big).$$
Because $\mathcal{T}_{\mathrm{KKT}}$ is the sum of the maximal monotone block-diagonal operator $(T_1, T_2, T_3, 0)$ and a continuous skew-symmetric affine operator, $\mathcal{T}_{\mathrm{KKT}}$ is maximal monotone and hence its graph is weak–strong closed. Since $A_i^* g_i^{k+1} \in T_i(x_i^{k+1})$ and $\lambda^{k+1} = \lambda^k - \tau r^{k+1}$, the element $w^{k+1} \in \mathcal{T}_{\mathrm{KKT}}(x_1^{k+1}, x_2^{k+1}, x_3^{k+1}, \lambda^{k+1})$ with components
$$\begin{aligned}
w_1^{k+1} &= A_1^*\big((\tau - 1) r^{k+1} + v_2^{k+1} + v_3^{k+1}\big), &
w_2^{k+1} &= A_2^*\big((\tau - 1) r^{k+1} + v_3^{k+1}\big), \\
w_3^{k+1} &= A_3^*\big((\tau - 1) r^{k+1}\big), &
w_4^{k+1} &= r^{k+1},
\end{aligned}$$
converges **strongly** to $0$ by assumption (1). Since $\{x^k\}$ is bounded by (3) and $\{\lambda^k\}$ is bounded by (2), every subsequence of $(x^k, \lambda^k)$ has a weakly convergent subsequence, and every weak cluster point $(\bar{x}, \bar{\lambda})$ satisfies $0 \in \mathcal{T}_{\mathrm{KKT}}(\bar{x}, \bar{\lambda})$ by weak–strong graph closedness, proving (a). Consequently, every weak cluster point of $(\lambda^k, u_2^k, u_3^k)$ is the image-dual projection $(\bar{\lambda}, A_2\bar{x}_2, A_3\bar{x}_3)$ of a KKT point $(\bar{x}, \bar{\lambda})$. For every KKT point $(x^*, \lambda^*)$, monotonicity of $V_k(x^*, \lambda^*)$ together with $(r^k, v_2^k, v_3^k, \tilde{h}_i^k) \to 0$ implies that $\|(\lambda^k - \lambda^*, u_2^k - u_2^*, u_3^k - u_3^*)\|_{P_{\mathrm{lim}}}^2$ converges as $k \to \infty$. By Opial's lemma in the Hilbert norm $\|\cdot\|_{P_{\mathrm{lim}}}$, $(\lambda^k, u_2^k, u_3^k)$ converges weakly to a single KKT image-dual point $(\bar{\lambda}, \bar{u}_2, \bar{u}_3)$, and $u_1^k = b - u_2^k - u_3^k + r^k \rightharpoonup b - \bar{u}_2 - \bar{u}_3 = \bar{u}_1$. $\square$

> **Remark (Why Boundedness of $\{x^k\}$ Is Necessary for KKT Lifts):** Without boundedness of the non-strong primal iterates $\{x^k\}$, boundedness of the image-dual sequence $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ and strong residual decay $r^k, v_i^k \to 0$ still hold unconditionally, but an image-dual limit need not admit a KKT primal lift when an unregularized block drifts to infinity along a flat or asymptotic boundary (e.g., $f_1(x) = \frac{c}{2}x^2$, $f_2 = \iota_{\{(s, y): s > 0,\, y \ge 1/s\}}$ with $A_2(s, y) = s$, $f_3 \equiv 0$, where $x_2^k = (q^k, q^{-k})$ can drift to infinity as $s_k = q^k \to 0$ while the image-dual limit has no finite primal lift; an analogous non-liftable boundary phenomenon occurs in $\mathcal{M}$ for 2-block strongly monotone pairs). Thus we keep the unconditional residual/strong-block/image-dual-boundedness guarantees strictly separated from the conditional KKT-lift statement of Lemma 3.

---

## 2. Theorem 1 — Exact Sharp 1-Block Strongly Convex Frontier ($c_{i_0} > \tau / 4$)

**Theorem 1.** *Let $\tau \in (0, 1]$ and $i_0 \in \{1, 2, 3\}$.*
1. *(Sufficiency — Unconditional Residual & Strong-Block Convergence for $c_{i_0} > \frac{\tau}{4}$, Conditional KKT Lift):* *For every instance in $\mathcal{C}(c_1, c_2, c_3)$ with $c_{i_0} = \frac{\tau}{4} + \varepsilon$ ($\varepsilon > 0$) and $c_j \ge 0$ ($j \ne i_0$), without assuming injectivity or full column rank of any $A_i$, direct 3-block ADMM satisfies:*
   - *A strictly coercive Lyapunov energy $V_k \ge \gamma_0 (\|p^k\|^2 + \|d_2^k\|^2 + \|d_3^k\|^2 + \|r^k\|^2 + \|v_3^k\|^2 + \delta_\eta \sum_{i=1}^3 \tilde{h}_i^k)$ (plus $\|v_2^k\|^2$ for $i_0 \in \{1, 2\}$) decreases monotonically for all $k \ge 1$, keeping the full image-dual trajectory $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ bounded and obeying strict dissipation:*
     $$\sum_{k=1}^{\infty} \left(\|r^{k+1}\|^2 + \sum_{j=1}^3 \|v_j^{k+1}\|^2 + \|d_{i_0}^{k+1}\|^2 + \sum_{j=1}^3 \tilde{h}_j^{k+1}\right) \le C(\tau, \varepsilon)\,V_1 < \infty.$$
   - *Consequently, both the best-iterate and Cesàro-ergodic squared primal-feasibility and step residuals decay at rate $O(1/K)$:*
     $$\min_{1 \le k \le K}\!\left(\|r^{k+1}\|^2 + \sum_{j=1}^3 \|v_j^{k+1}\|^2\right) \le \frac{1}{K}\sum_{k=1}^K \left(\|r^{k+1}\|^2 + \sum_{j=1}^3 \|v_j^{k+1}\|^2\right) = O\!\left(\frac{1}{K}\right),$$
     *$\|\frac{1}{K}\sum_{k=1}^K r^{k+1}\|^2 = O(1/K)$, and the strongly convex block converges **strongly** in $\mathcal{X}_{i_0}$:*
     $$\|x_{i_0}^k - x_{i_0}^*\|^2 \le \frac{2}{\mu_{i_0}}\Big(\tilde{h}_{i_0}^k + \frac{\tilde{c}_{i_0}}{2}\|d_{i_0}^k\|^2\Big) \longrightarrow 0.$$
   - *(Conditional KKT convergence): Whenever the primal sequence $\{x^k\}$ is bounded (e.g., via coercivity of $f_i$ or full column rank of $A_i$), Lemma 3 applies: every weak cluster point of $\{(x^k, \lambda^k)\}$ is a KKT point, and $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ converges weakly to a KKT image-dual point.*
2. *(Exact Sharpness Converse — Exponential Divergence for Every $0 < c_{i_0} < \frac{\tau}{4}$ and Every $\tau \in (0, 2)$):* *For every $\tau \in (0, 2)$, every block position $i_0 \in \{1, 2, 3\}$, and every $0 < c < \frac{\tau}{4}$, there exists $\varepsilon_0(\tau, c) \in (0, 1)$ such that for all $\varepsilon \in (0, \varepsilon_0)$, direct 3-block ADMM on $\mathcal{X}_i = \mathbb{R}$, $\mathcal{Y} = \mathbb{R}^3$, $A^T A = R_\varepsilon := (1 - \varepsilon)\mathbf{1}\mathbf{1}^T + \varepsilon I_3 \succ 0$, $b = 0$, $f_{i_0}(x_{i_0}) = \frac{c}{2} x_{i_0}^2$, and $f_j \equiv 0$ ($j \ne i_0$) has spectral radius strictly greater than $1$ and diverges exponentially from generic initializations. Hence $c_{i_0}^*(\tau) = \frac{\tau}{4}$ is the exact sharp threshold for the scoped convergence guarantee on $\tau \in (0, 1]$: for every $c_{i_0} > \frac{\tau}{4}$, strict coercivity gives the quantitative $O(1/K)$ squared-residual rate above; at boundary equality $c_{i_0} = \frac{\tau}{4}$, the boundary Lyapunov functions and explicit kernel bases below still imply unconditional qualitative residual convergence ($r^k \to 0$, $v_j^k \to 0$, $d_{i_0}^k \to 0$, $x_{i_0}^k \to x_{i_0}^*$, plus Lemma 3's conditional KKT lift when $\{x^k\}$ is bounded), while every $0 < c_{i_0} < \frac{\tau}{4}$ admits exponential divergence.*

### 2.1 Proof of Part 1: Closed-Form $\mathbb{Q}(\tau)$ Lyapunov Matrices, Symbolic $LDL^T$, and Exact Kernel-Basis Perturbations

Set the boundary parameter $\delta := \frac{1}{\tau} - \frac{1}{2}$ (note $\delta \ge \frac{1}{2} > 0$ for all $\tau \in (0, 1]$) and boundary certified moduli $\tilde{c}_{i_0} = \frac{\tau}{4}$, $\tilde{c}_j = 0$ ($j \ne i_0$). All symbolic $LDL^T$ decompositions, Bernstein positivity checks, and exact kernel-basis perturbation restrictions below are verified identically over $\mathbb{Q}(\tau)$ in Section 1 of [verify.py](./verify.py).

#### Case 1A: Block 3 ($\tilde{c}_3 = \frac{\tau}{4}$)

Choose $d = \big(0,\; \frac{1}{\tau},\; \frac{1}{\tau} + \frac{1}{4}\big)$ and $V_k^{(3)} = \frac{1}{2}\|d_2^k\|^2 + [p^k, d_3^k, r^k, v_3^k]^T P_{\mathrm{red}}^{(3)}(\tau) [p^k, d_3^k, r^k, v_3^k] + \delta \sum_{i=1}^3 \tilde{h}_i^k$, where in the 6-vector basis $s_k = [p^k, d_2^k, d_3^k, r^k, v_2^k, v_3^k]$,
$$P^{(3)}(\tau) = \begin{pmatrix}
\frac{1}{2\tau} & 0 & 0 & -\frac{\delta}{2} & 0 & 0 \\
0 & \frac{1}{2} & 0 & 0 & 0 & 0 \\
0 & 0 & \frac{3}{8}+\frac{\tau}{16} & \frac{\tau}{8} & 0 & \frac{1}{4} \\
-\frac{\delta}{2} & 0 & \frac{\tau}{8} & \frac{\delta}{2} & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0 & \frac{1}{4} & 0 & 0 & \frac{1}{2\tau}
\end{pmatrix}.$$
Its exact symbolic $LDL^T$ diagonal pivots over $\mathbb{Q}(\tau)$ are:
$$\left(\frac{1}{2\tau},\;\; \frac{1}{2},\;\; \frac{6+\tau}{16},\;\; \frac{12 - 4\tau - 3\tau^2}{8(6+\tau)},\;\; 0,\;\; \frac{12 - 8\tau - \tau^2}{2\tau(12 - 4\tau - 3\tau^2)}\right).$$
Every numerator and denominator is strictly positive on $(0, 1]$ (e.g., $12 - 4\tau - 3\tau^2 \ge 5$ and $12 - 8\tau - \tau^2 \ge 3$ on $[0, 1]$).

In $D^{(3)}(\tau)$, the coordinates $p^k, d_2^k, v_2^k$ vanish identically, leaving the $6 \times 6$ active submatrix on $[d_3^k, r^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$. Its exact symbolic $LDL^T$ has rank $4$ with nonzero pivots:
$$\frac{\tau}{4},\qquad \frac{8 - 4\tau - \tau^2}{16\tau},\qquad \frac{4 - 2\tau - \tau^2}{2\tau(8 - 4\tau - \tau^2)},\qquad \frac{16 - 4\tau - 7\tau^2 - \tau^3}{8\tau(4 - 2\tau - \tau^2)}.$$
Every numerator is strictly positive on $(0, 1]$ ($8 - 4\tau - \tau^2 \ge 3$, $4 - 2\tau - \tau^2 \ge 1$, $16 - 4\tau - 7\tau^2 - \tau^3 \ge 4$; in fact this boundary certificate remains positive up to the positive root $\tau_3^* \approx 1.175544387$ of $t^3 + 7t^2 + 4t - 16 = 0$). At $\tau = 1$, $D^{(3)}(1)$ admits the elementary 4-square decomposition
$$e_k^T D^{(3)}(1) e_k = \frac{1}{4}\left\|r^k - r^{k+1} + \frac{1}{2}d_3^k + v_2^{k+1} + v_3^{k+1}\right\|^2 + \frac{1}{2}\|v_3^{k+1}\|^2 + \frac{1}{2}\left\|v_3^k + \frac{1}{2}d_3^k + v_2^{k+1}\right\|^2 + \frac{1}{16}\|d_3^k + 2 v_2^{k+1}\|^2.$$

#### Case 1B: Block 2 ($\tilde{c}_2 = \frac{\tau}{4}$)

Choose $d = \big(0,\; \frac{1}{\tau} - \frac{1}{4},\; \frac{1}{\tau}\big)$ and
$$P^{(2)}(\tau) = \begin{pmatrix}
\frac{1}{2\tau} & 0 & 0 & -\frac{\delta}{2} & 0 & 0 \\
0 & \frac{7}{8}+\frac{3\tau}{16} & \frac{1}{2} & -\frac{\tau}{8} & 0 & -\frac{1}{4} \\
0 & \frac{1}{2} & \frac{1}{2} & 0 & 0 & 0 \\
-\frac{\delta}{2} & -\frac{\tau}{8} & 0 & \frac{\delta}{2} & 0 & 0 \\
0 & 0 & 0 & 0 & \frac{1}{4\tau} & 0 \\
0 & -\frac{1}{4} & 0 & 0 & 0 & \frac{1}{2\tau}
\end{pmatrix}.$$
Its exact symbolic $LDL^T$ pivots (rank 6, strictly positive on $(0, 1]$) are:
$$\frac{1}{2\tau},\quad \frac{14 + 3\tau}{16},\quad \frac{6 + 3\tau}{28 + 6\tau},\quad \frac{12 - 5\tau^2}{48 + 24\tau},\quad \frac{1}{4\tau},\quad \frac{12 - 4\tau - 3\tau^2}{2\tau(12 - 5\tau^2)}.$$
In $D^{(2)}(\tau)$, coordinates $p^k$ and $d_3^k$ vanish identically; the $7 \times 7$ active submatrix on $[d_2^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$ has rank $5$ with exact nonzero pivots:
$$\frac{\tau}{4},\quad \frac{8 - 4\tau - \tau^2}{16\tau},\quad \frac{1}{4\tau},\quad \frac{4 - 2\tau - \tau^2}{2\tau(8 - 4\tau - \tau^2)},\quad \frac{32 + 32\tau - 92\tau^2 + 36\tau^3 - 3\tau^4}{32\tau(4 - 2\tau - \tau^2)}.$$
The quartic numerator $q_2(\tau) := 32 + 32\tau - 92\tau^2 + 36\tau^3 - 3\tau^4$ has exact Bernstein coefficients on $[0, 1]$ equal to $(32,\; 40,\; \frac{98}{3},\; 19,\; 5)$—all strictly positive—proving $q_2(\tau) > 0$ for all $\tau \in [0, 1]$.

#### Case 1C: Block 1 ($\tilde{c}_1 = \frac{\tau}{4}$)

Choose $d = \big(0,\; \frac{1}{\tau} - \frac{1}{4},\; \frac{2}{\tau} - \frac{1}{4}\big)$ and express $P^{(1)}(\tau)$ in the natural basis $\tilde{s}_k = [p^k, d_3^k, d_1^k, r^k, v_2^k, v_3^k]$ (with $d_1^k = r^k - d_2^k - d_3^k$):
$$P_{\mathrm{nat}}^{(1)}(\tau) = \begin{pmatrix}
\frac{1}{2\tau} & 0 & 0 & -\frac{\delta}{2} & 0 & 0 \\
0 & \frac{1}{2} & 0 & 0 & 0 & 0 \\
0 & 0 & \frac{3}{8}+\frac{\tau}{8} & -\frac{1}{2}+\frac{\tau}{8} & -\frac{1}{8} & 0 \\
-\frac{\delta}{2} & 0 & -\frac{1}{2}+\frac{\tau}{8} & \frac{\delta}{2}+\frac{1}{2}-\frac{\tau}{8} & 0 & 0 \\
0 & 0 & -\frac{1}{8} & 0 & \frac{1}{4\tau} & 0 \\
0 & 0 & 0 & 0 & 0 & \frac{1}{2\tau}-\frac{1}{8}
\end{pmatrix}.$$
Its exact symbolic $LDL^T$ pivots (rank 6, strictly positive on $(0, 1]$) are:
$$\frac{1}{2\tau},\quad \frac{1}{2},\quad \frac{3+\tau}{8},\quad \frac{2 + 8\tau - 3\tau^2}{8(3+\tau)},\quad \frac{2 + 5\tau - 2\tau^2}{4\tau(2 + 8\tau - 3\tau^2)},\quad \frac{4 - \tau}{8\tau}.$$
In the corresponding natural step basis $[p^k, d_3^k, d_1^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$, coordinates $p^k$ and $d_3^k$ vanish identically, and the $7 \times 7$ active submatrix of $D_{\mathrm{nat}}^{(1)}(\tau)$ has rank $5$ with exact nonzero pivots:
$$\frac{\tau}{4},\quad \frac{16 + 16\tau - 9\tau^2}{64\tau},\quad \frac{8 + 14\tau - 7\tau^2}{4\tau(16 + 16\tau - 9\tau^2)},\quad \frac{4 - \tau}{8\tau},\quad \frac{(1 - \tau)(104 - 32\tau + 3\tau^2)}{8(8 + 14\tau - 7\tau^2)}.$$
Every pivot is strictly positive on $(0, 1)$, and at $\tau = 1$ the fifth pivot vanishes cleanly ($D_{\mathrm{nat}}^{(1)}(1)$ is exact rank-4 PSD on the 7 active coordinates).

#### Strict Coercivity for Every $c_{i_0} = \frac{\tau}{4} + \varepsilon$ ($\varepsilon > 0$) via Exact Kernel-Basis Schur Complements

Given any $c_{i_0} = \frac{\tau}{4} + \varepsilon$ with $\varepsilon > 0$, by Lemma 1 we may certify any smaller excess modulus $0 < \varepsilon' \le \varepsilon$ (using $\tilde{c}_{i_0} = \frac{\tau}{4} + \varepsilon' \le c_{i_0}$ and $\tilde{c}_j = 0$ for $j \ne i_0$). Replacing $\delta$ by $\delta_\eta := \frac{1}{\tau} - \frac{1}{2} - \eta$ (preserving $P_{0,3} = P_{3,0} = -\frac{\delta_\eta}{2}$ and shifting $P_{3,3}$ by $-\frac{\eta}{2}$ so $p^k$-cancellation remains exact) and adding $+\frac{\delta_\eta \varepsilon'}{2}\|d_{i_0}^k\|^2$ to $P$ modifies the active dissipation matrix to
$$D_{\mathrm{act}}^{(i_0)}(\tau; \varepsilon', \eta) = D_{\mathrm{act}}^{(i_0)}(\tau) + \varepsilon'\,\Delta D_{\varepsilon'}^{(i_0)}(\tau) + \eta\,\Delta D_{\eta}^{(i_0)}(\tau) - \frac{\varepsilon'\eta}{2}\|v_{i_0}^{k+1}\|^2,$$
where the $\varepsilon'$-perturbation at $\eta = 0$ is exact and positive semidefinite:
$$\Delta D_{\varepsilon'}^{(i_0)}(\tau) = \|d_{i_0}^{k+1}\|^2 + \left(\frac{\delta}{2} + d_{i_0}\right)\|v_{i_0}^{k+1}\|^2 \succeq 0.$$
(In $C_{1,i_0} + (\delta_\eta + d_{i_0})C_{2a,i_0} + d_{i_0}C_{2b,i_0}$, the coefficient of $-\varepsilon'(\|d_{i_0}^{k+1}\|^2 - \|d_{i_0}^k\|^2)$ is $\frac{\delta_\eta}{2}$, which cancels $+\frac{\delta_\eta\varepsilon'}{2}(\|d_{i_0}^k\|^2 - \|d_{i_0}^{k+1}\|^2)$ from $P$, leaving $+\varepsilon'\|d_{i_0}^{k+1}\|^2 + \varepsilon'(\frac{\delta_\eta}{2} + d_{i_0})\|v_{i_0}^{k+1}\|^2$.)

We now prove strict positive definiteness on the entire active step subspace (rank $6$ for $i_0 = 3$, rank $7$ for $i_0 \in \{1, 2\}$) via exact symbolic kernel bases verified over $\mathbb{Q}(\tau)$ in Section 1 of [verify.py](./verify.py):

1. **Blocks 2 & 3 (all $\tau \in (0, 1]$) and Block 1 ($\tau \in (0, 1)$):** In each of these regimes, the boundary dissipation matrix $D_{\mathrm{act}}^{(i_0)}(\tau) \succeq 0$ has a 2-dimensional kernel spanned over $\mathbb{Q}(\tau)$ by $K^{(i_0)}(\tau) = [k_0^{(i_0)},\, k_1^{(i_0)}(\tau)]$, explicitly:
   - *Block 3* on $[d_3^k, r^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$:
     $$k_0^{(3)} = (0,\; 1,\; 0,\; 1,\; 0,\; 0)^T, \qquad k_1^{(3)}(\tau) = \left(-\frac{2}{\tau},\; 0,\; 0,\; 0,\; 1,\; 0\right)^T.$$
   - *Block 2* on $[d_2^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$:
     $$k_0^{(2)} = (0,\; 1,\; 0,\; 0,\; 1,\; 0,\; 0)^T, \qquad k_1^{(2)}(\tau) = \left(\frac{2}{\tau},\; 0,\; 0,\; 1,\; 0,\; 0,\; 1\right)^T.$$
   - *Block 1* ($\tau \in (0, 1)$) on $[d_1^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$:
     $$k_0^{(1)} = (0,\; 1,\; 0,\; 0,\; 1,\; 0,\; 0)^T, \qquad k_1^{(1)}(\tau) = \left(-\frac{2}{\tau},\; 0,\; -1,\; 1,\; 0,\; -1,\; 1\right)^T.$$
   Notice that $v_{i_0}^{k+1}$ vanishes identically on both $k_0^{(i_0)}$ and $k_1^{(i_0)}(\tau)$ (for Block 1, $v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1} = 0$). Direct symbolic multiplication over $\mathbb{Q}(\tau)$ yields the identical diagonal restrictions for all three blocks:
   $$K^{(i_0)}(\tau)^T \Delta D_{\varepsilon'}^{(i_0)}(\tau)\, K^{(i_0)}(\tau) = \operatorname{diag}\!\left(0,\; \frac{4}{\tau^2}\right), \qquad K^{(i_0)}(\tau)^T \Delta D_{\eta}^{(i_0)}(\tau)\, K^{(i_0)}(\tau) = \operatorname{diag}(\tau,\; -1),$$
   so the full $(\varepsilon', \eta)$-perturbation restricts on the 2D boundary kernel to $\operatorname{diag}\!\left(\eta\tau,\; \frac{4\varepsilon'}{\tau^2} - \eta\right)$.
   To certify strict positive definiteness globally without cross-term cancellation, apply the updates in two stages for any fixed $0 < \varepsilon' \le \varepsilon$:
   - *Stage 1 ($\eta = 0$):* Since both $D_{\mathrm{act}}^{(i_0)}(\tau) \succeq 0$ and $\varepsilon' \Delta D_{\varepsilon'}^{(i_0)}(\tau) \succeq 0$, their sum $M_0(\tau, \varepsilon') := D_{\mathrm{act}}^{(i_0)}(\tau) + \varepsilon' \Delta D_{\varepsilon'}^{(i_0)}(\tau) \succeq 0$ has kernel $\ker D_{\mathrm{act}}^{(i_0)}(\tau) \cap \ker \Delta D_{\varepsilon'}^{(i_0)}(\tau) = \operatorname{span}\{k_0^{(i_0)}\}$ (exactly 1-dimensional, because $(k_1^{(i_0)})^T \Delta D_{\varepsilon'}^{(i_0)} k_1^{(i_0)} = \frac{4}{\tau^2} > 0$).
   - *Stage 2 (small $\eta > 0$):* Perturbing $\delta \mapsto \delta_\eta = \delta - \eta$ gives $D_{\mathrm{act}}^{(i_0)}(\tau; \varepsilon', \eta) = M_0(\tau, \varepsilon') + \eta B(\tau, \varepsilon')$, where $B(\tau, \varepsilon') := \Delta D_\eta^{(i_0)}(\tau) - \frac{\varepsilon'}{2}\|v_{i_0}^{k+1}\|^2$. On the 1D kernel $\operatorname{span}\{k_0^{(i_0)}\}$, $(k_0^{(i_0)})^T B(\tau, \varepsilon') k_0^{(i_0)} = \tau > 0$. Decomposing the active space as $U \oplus \operatorname{span}\{k_0^{(i_0)}\}$ where $U := (\operatorname{span}\{k_0^{(i_0)}\})^\perp$ (so $M_{UU} := M_0|_U \succ 0$), the block Schur complement of $M_0 + \eta B$ is
     $$\eta\tau - \eta^2 B_{kU}\big(M_{UU} + \eta B_{UU}\big)^{-1} B_{Uk} = \eta\tau - O(\eta^2) > 0$$
     for all sufficiently small $\eta \in (0, \eta_0(\tau, \varepsilon'))$, while $M_{UU} + \eta B_{UU} \succ 0$, $\delta_\eta > 0$, and $P^{(i_0)}(\tau; \varepsilon', \eta) = P^{(i_0)}(\tau; \varepsilon', 0) + O(\eta) \succ 0$ on the active state subspace. Hence $D_{\mathrm{act}}^{(i_0)}(\tau; \varepsilon', \eta) \succ 0$!

2. **Block 1 at $\tau = 1$ ($\delta = \frac{1}{2}$):** Here $D_{\mathrm{nat,act}}^{(1)}(1) \succeq 0$ has rank $4$ on the 7 active natural coordinates $[d_1^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$ and a **3-dimensional** kernel spanned by $K = [k_0, k_1, k_2]$:
   $$k_0 = (0, 1, 0, 0, 1, 0, 0)^T, \qquad k_1 = (0, -1, 0, -1, 0, 1, 0)^T, \qquad k_2 = (-2, -1, -1, 0, 0, 0, 1)^T.$$
   Given any $c_1 = \frac{1}{4} + \varepsilon$ ($\varepsilon > 0$), select a sufficiently small certified excess modulus $0 < \varepsilon' \le \varepsilon$ (by Lemma 1, capping $\varepsilon'$ avoids the large-$\varepsilon$ indefiniteness that occurs if raw $\varepsilon$ is inserted directly into $+\frac{\varepsilon}{2}\|v_3^k\|^2$, e.g., at $\varepsilon = 2$ on $(0, 0, 0, 0, 1, 0, 1)$). Set $\eta = \frac{\varepsilon'}{2}$ (so $\delta_{\varepsilon'} = \frac{1}{2} - \frac{\varepsilon'}{2} > 0$) and add $+\frac{\delta_{\varepsilon'}\varepsilon'}{2}\|d_1^k\|^2 + \frac{\varepsilon'}{2}\|v_3^k\|^2$ to $P_{\mathrm{nat}}^{(1)}(1)$ (updating $P_{0,3} = -\frac{\delta_{\varepsilon'}}{2}$ and $P_{3,3} = \frac{\delta_{\varepsilon'}}{2} + \frac{3}{8}$). Then
   $$D_{\mathrm{nat,act}}^{(1)}(1; \varepsilon') = D_0 + \varepsilon' D_{\mathrm{lin}} + (\varepsilon')^2 D_{\mathrm{quad}},$$
   where $D_0 := D_{\mathrm{nat,act}}^{(1)}(1)$, $D_{\mathrm{lin}} := \Delta D_{\varepsilon'}^{(1)}(1) + \frac{1}{2}\Delta D_\eta^{(1)}(1) + \frac{1}{2}(\|v_3^k\|^2 - \|v_3^{k+1}\|^2)$, and $D_{\mathrm{quad}} := -\frac{1}{4}\|v_1^{k+1}\|^2$. Exact rational multiplication gives
   $$K^T D_{\mathrm{lin}} K = \operatorname{diag}\!\left(\frac{1}{2},\; \frac{1}{4},\; \frac{13}{4}\right) \succ 0,$$
   so the first-order perturbation restricts to $\varepsilon' \operatorname{diag}(\frac{1}{2}, \frac{1}{4}, \frac{13}{4}) \succ 0$ on $\ker D_0$. Decomposing $\mathbb{R}^7 = U \oplus \ker D_0$ with $U := (\ker D_0)^\perp$ (4-dimensional, where $A_{UU} := D_0|_U \succ 0$), the $4 \times 4$ top-left block $A_{UU} + O(\varepsilon')$ is strictly positive definite and the $3 \times 3$ Schur complement is
   $$\varepsilon' \operatorname{diag}\!\left(\frac{1}{2},\; \frac{1}{4},\; \frac{13}{4}\right) + (\varepsilon')^2\Big(C_{KK} - \big(B_{KU} + \varepsilon' C_{KU}\big)\big(A_{UU} + O(\varepsilon')\big)^{-1}\big(B_{UK} + \varepsilon' C_{UK}\big)\Big) = \varepsilon'\operatorname{diag}\!\left(\frac{1}{2},\; \frac{1}{4},\; \frac{13}{4}\right) + O((\varepsilon')^2) \succ 0$$
   for all sufficiently small $\varepsilon' \in (0, \min(\varepsilon, 1))$ (and $P_{\mathrm{nat}}^{(1)}(1; \varepsilon') = P_{\mathrm{nat}}^{(1)}(1) + O(\varepsilon') \succ 0$). Therefore $D_{\mathrm{nat,act}}^{(1)}(1; \varepsilon') \succ 0$ for every $c_1 > \frac{1}{4}$!

Hence in every case $e_k^T D_{\mathrm{strict}}^{(i_0)} e_k \ge \alpha(\tau, \varepsilon)\big(\|r^{k+1}\|^2 + \sum_{j=1}^3 \|v_j^{k+1}\|^2 + \|d_{i_0}^{k+1}\|^2\big)$ with $\alpha(\tau, \varepsilon) > 0$, because $v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1}$ lies in the span of the active coordinates. Telescoping (1) from $k = 1$ to $K$ yields unconditional $\ell^2$ summability, $O(1/K)$ best-iterate and ergodic residual decay, boundedness of $(u_1^k, u_2^k, u_3^k, \lambda^k)$, and strong convergence $x_{i_0}^k \to x_{i_0}^*$.

#### Qualitative Residual Convergence at Boundary Equality ($c_{i_0} = \frac{\tau}{4}$)

At exact boundary equality $c_{i_0} = \frac{\tau}{4}$ ($\varepsilon = \eta = 0$), monotone descent of the coercive boundary Lyapunov function $V_k^{(i_0)} \ge 0$ keeps the entire image-dual trajectory $(p^k, d_1^k, d_2^k, d_3^k, r^k, v_1^k, v_2^k, v_3^k)$ uniformly bounded in $\mathcal{Y}$, gives $\tilde{h}_j^{k+1} \to 0$, and forces $e_k^T D_{\mathrm{act}}^{(i_0)}(\tau) e_k \to 0$. Since $D_{\mathrm{act}}^{(i_0)}(\tau) \succeq 0$ has a positive spectral gap on $(\ker D_{\mathrm{act}}^{(i_0)}(\tau))^\perp$, the active step vector $w^k$ satisfies $\operatorname{dist}(w^k, \ker D_{\mathrm{act}}^{(i_0)}(\tau) \otimes \mathcal{Y}) \to 0$:
- *Blocks 2 & 3 ($\tau \in (0, 1]$) and Block 1 ($\tau \in (0, 1)$):* Write $w^k = \alpha_0^k k_0^{(i_0)} + \alpha_1^k k_1^{(i_0)}(\tau) + \rho^k$ with $\|\rho^k\| \to 0$. In all three cases, $v_{i_0}^{k+1} \to 0$ (directly for $i_0 \in \{2, 3\}$, and via $v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1} \to 0$ for $i_0 = 1$) while $d_{i_0}^k = \pm\frac{2}{\tau}\alpha_1^k + o(1)$, so $\alpha_1^{k+1} - \alpha_1^k = \pm\frac{\tau}{2} v_{i_0}^{k+1} + o(1) \to 0$. Simultaneously, a complementary block increment satisfies $d_m^{k+1} - d_m^k = v_m^{k+1} = \alpha_1^k + o(1)$ (with $m = 2$ for Block 3 and $m = 3$ for Blocks 1 & 2) where $\{d_m^k\}$ is uniformly bounded ($\|d_m^k\| \le B_m$). For any fixed integer window $M \ge 1$, summing $j = k, \dots, k + M - 1$ gives $d_m^{k+M} - d_m^k = M \alpha_1^k + \sum_{j=k}^{k+M-1}(\alpha_1^j - \alpha_1^k) + o_k(1) = M\alpha_1^k + o_k(1)$; taking $\limsup_{k\to\infty}$ yields $M\limsup_{k\to\infty}\|\alpha_1^k\| \le 2B_m$ for every $M \ge 1$, hence $\alpha_1^k \to 0$. Thus $d_{i_0}^k \to 0$ and all $v_j^{k+1} \to 0$. Next, $r^k = \alpha_0^k + o(1)$ and $r^{k+1} = \alpha_0^k + o(1)$ give $r^{k+1} - r^k \to 0$; since $p^{k+1} - p^k = -\tau r^{k+1}$ with $\{p^k\}$ bounded ($\|p^k\| \le B_p$), the same window-averaging argument yields $\tau M \limsup_{k\to\infty}\|r^k\| \le 2B_p$ for all $M \ge 1$, hence $r^k \to 0$.
- *Block 1 at $\tau = 1$:* Write $w^k = \alpha_0^k k_0 + \alpha_1^k k_1 + \alpha_2^k k_2 + \rho^k$ with $\|\rho^k\| \to 0$, giving $d_1^k = -2\alpha_2^k + o(1)$, $r^k = \alpha_0^k - \alpha_1^k - \alpha_2^k + o(1)$, $v_2^k = -\alpha_2^k + o(1)$, $r^{k+1} = \alpha_0^k + o(1)$, $v_2^{k+1} = \alpha_1^k + o(1)$, and $v_3^{k+1} = \alpha_2^k + o(1)$. Hence $v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1} \to 0$, so $\alpha_2^{k+1} - \alpha_2^k = -\frac{1}{2}v_1^{k+1} + o(1) \to 0$. Since $d_3^{k+1} - d_3^k = v_3^{k+1} = \alpha_2^k + o(1)$ with $\{d_3^k\}$ bounded, window averaging gives $\alpha_2^k \to 0$. Consistency of $v_2^{k+1}$ between consecutive steps ($\alpha_1^k + o(1) = v_2^{k+1} = -\alpha_2^{k+1} + o(1)$) then forces $\alpha_1^k \to 0$, leaving $r^k = \alpha_0^k + o(1)$ and $r^{k+1} = \alpha_0^k + o(1)$, so $r^{k+1} - r^k \to 0$; window averaging on $p^{k+1} - p^k = -r^{k+1}$ with bounded $\{p^k\}$ yields $r^k \to 0$ (and $d_1^k \to 0$, $v_j^{k+1} \to 0$).

In every boundary case, $r^k \to 0$, $v_j^k \to 0$, $d_{i_0}^k \to 0$, and $\|x_{i_0}^k - x_{i_0}^*\|^2 \le \frac{2}{\mu_{i_0}}(\tilde{h}_{i_0}^k + \frac{\tau}{8}\|d_{i_0}^k\|^2) \to 0$ (while the $O(1/K)$ quantitative rate uses strict coercivity for $c_{i_0} > \frac{\tau}{4}$). Whenever $\{x^k\}$ is bounded, Lemma 3 applies directly (since the leading $3 \times 3$ block of $P^{(i_0)}$ on $(p^k, d_2^k, d_3^k)$ is strictly PD modulo $r^k \to 0$) to yield KKT cluster points and weak image-dual convergence. $\square$

### 2.2 Proof of Part 2: Exact 3×3 Isospectrality and Hurwitz Determinant Converse

Consider $\mathcal{X}_i = \mathbb{R}$, $\mathcal{Y} = \mathbb{R}^3$, $b = 0$, $A = [A_1, A_2, A_3] \in \mathbb{R}^{3 \times 3}$ with Gram matrix
$$R_\varepsilon := A^T A = (1 - \varepsilon)\mathbf{1}\mathbf{1}^T + \varepsilon I_3 \succ 0 \qquad (\varepsilon \in (0, 1)),$$
so $\|A_i\| = 1$ ($i = 1, 2, 3$), $q := \langle A_i, A_j \rangle = 1 - \varepsilon$ ($i \ne j$), $f_{i_0}(x_{i_0}) = \frac{c}{2} x_{i_0}^2$, and $f_j \equiv 0$ ($j \ne i_0$). Thus $\mu_{i_0} = c$ and $c_{i_0} = c$.

Writing $y^k := A^T \lambda^k \in \mathbb{R}^3$, the direct 3-block ADMM iteration is a linear operator $(x^{k+1}, y^{k+1}) = T(x^k, y^k)$ on $\mathbb{R}^6$:
$$(c_i + 1) x_i^{k+1} + \sum_{j < i} q x_j^{k+1} + \sum_{j > i} q x_j^k = y_i^k, \qquad y^{k+1} = y^k - \tau R_\varepsilon x^{k+1}.$$
Seeking an eigenmode $(x^k, y^k) = r^k (x, y)$ with $r \notin \{0, 1\}$, we eliminate $y = -\frac{\tau r}{r - 1} R_\varepsilon x$ and multiply each row by $(r - 1)$ to obtain $M_3(r) x = 0$, where
$$M_3(r)_{ij} = \begin{cases}
A(r) + c_i G(r), & i = j, \\
q A(r), & j < i, \\
q B(r), & j > i,
\end{cases}$$
with $A(r) := r(r + \tau - 1)$, $B(r) := (\tau + 1)r - 1$, and $G(r) := r(r - 1)$.

Expanding $\det(M_3(r))$ directly when only one $c_{i_0} = c$ is nonzero (and the other two are $0$), all three block positions $i_0 \in \{1, 2, 3\}$ yield the **identical** cofactor $A(r)^2 - q^2 A(r) B(r)$ multiplying $c G(r)$, and dividing by the leading coefficient $1 + c$ gives the exact monic real characteristic polynomial of the 6-state linear operator $T$:
$$\det(r I_6 - T) = \frac{1}{1 + c}\det(M_3(r)) = \frac{1}{1 + c} A(r)\,Q_\varepsilon(r),$$
$$Q_\varepsilon(r) := A^2 - 3 q^2 A B + q^3 B(A + B) + c G\big(A - q^2 B\big).$$
Since $Q_\varepsilon(r)$ is a quartic polynomial in $r$ with leading coefficient $1 + c > 0$, apply the Möbius transformation $r = \frac{1+s}{1-s}$ (mapping $|r| > 1$ bijectively to $\operatorname{Re}(s) > 0$, with pole at $s = 1$):
$$H_\varepsilon(s) := (1 - s)^4 Q_\varepsilon\!\left(\frac{1 + s}{1 - s}\right) = h_0(\varepsilon) + h_1(\varepsilon) s + h_2(\varepsilon) s^2 + h_3(\varepsilon) s^3 + h_4(\varepsilon) s^4.$$
Expanding in powers of $\varepsilon = 1 - q$ yields the exact leading coefficients (verified identically as bivariate polynomials over $\mathbb{Q}[\tau, c]$ in Section 2 of [verify.py](./verify.py)):
$$\begin{aligned}
h_0(\varepsilon) &= 3\tau^2 \varepsilon^2 + O(\varepsilon^3), \\
h_1(\varepsilon) &= 4\tau c\,\varepsilon + O(\varepsilon^2), \\
h_2(\varepsilon) &= \big(12\tau + (8 + 4\tau)c\big)\varepsilon + O(\varepsilon^2), \\
h_3(\varepsilon) &= 8c + O(\varepsilon), \\
h_4(\varepsilon) &= 16 + 8c + O(\varepsilon).
\end{aligned}$$
For every $\tau \in (0, 2)$ and $c > 0$, all five coefficients $h_0, \dots, h_4$ are strictly positive for small $\varepsilon > 0$. Computing the third Hurwitz determinant $\Delta_3 := h_1(h_3 h_2 - h_4 h_1) - h_3^2 h_0$:
$$\begin{aligned}
\Delta_3(\tau, c, \varepsilon) &= (4\tau c\varepsilon)\Big((8c)(12\tau + (8+4\tau)c)\varepsilon - (16+8c)(4\tau c\varepsilon)\Big) - (8c)^2(3\tau^2\varepsilon^2) + O(\varepsilon^3) \\
&= 64\,\tau\,c^2\,(4c - \tau)\,\varepsilon^2 + O(\varepsilon^3).
\end{aligned}$$
Whenever $0 < c < \frac{\tau}{4}$, we have $4c - \tau < 0$, so $\Delta_3(\tau, c, \varepsilon) < 0$ for all sufficiently small $\varepsilon > 0$. By the Routh–Hurwitz criterion, $H_\varepsilon(s)$ possesses a root $s$ with $\operatorname{Re}(s) > 0$. Since $H_\varepsilon(1) = 16(1 + c) \ne 0$, we have $s \ne 1$, so $r = \frac{1+s}{1-s}$ is a finite root of $Q_\varepsilon(r)$ with $|r| > 1$ (and $r \ne 1$ since $Q_\varepsilon(1) = h_0(\varepsilon) = \tau^2 \varepsilon^2(3 - 2\varepsilon) > 0$). Therefore the linear 3-block ADMM operator $T$ has spectral radius $\rho(T) > 1$ and diverges exponentially from generic initial points. $\square$

---

## 3. Theorem 2 — Exact Sharp 1-Block Maximally Monotone Frontier ($c_{i_0} > 1/2$) & Factor-of-2 Separation

**Theorem 2.** *Consider direct 3-block ADMM on the maximally monotone inclusion class $\mathcal{M}(c_1, c_2, c_3)$.*
1. *(Sufficiency at $\tau = 1$ for $c_{i_0} > \frac{1}{2}$):* *For every block position $i_0 \in \{1, 2, 3\}$ and every $c_{i_0} > \frac{1}{2}$ (with $c_j \ge 0$ for $j \ne i_0$ and no injectivity assumption on $A_1, A_2, A_3$), direct 3-block ADMM at $\tau = 1$ satisfies exact 3-term sum-of-squares Lyapunov descent, unconditional boundedness of $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$, unconditional residual summability $\sum_{k=1}^\infty (\|r^{k+1}\|^2 + \sum_{j=1}^3 \|v_j^{k+1}\|^2 + \|d_{i_0}^{k+1}\|^2) < \infty$, $O(1/K)$ ergodic and best-iterate residual decay, and strong convergence $x_{i_0}^k \to x_{i_0}^*$. Whenever $\{x^k\}$ is bounded, Lemma 3 guarantees that every weak cluster point of $\{(x^k, \lambda^k)\}$ is a KKT point and $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ converges weakly to a KKT image-dual point.*
2. *(Universal Sharpness Converse — Every $\tau > 0$, Every $i_0 \in \{1, 2, 3\}$, Every $0 < c < \frac{1}{2}$):* *On $\mathcal{X}_i = \mathcal{Y} = \mathbb{R}^2 \cong \mathbb{C}$ with $A_1 = A_2 = A_3 = I_2$ and linear maximal monotone operators $T_j = z_j I$ ($z_j = c_j + i s_j$, $c_j \ge 0$), setting $z_{i_0} = c \in (0, \frac{1}{2})$ (symmetric positive definite!) and $z_j = i\varepsilon$ ($j \ne i_0$, skew-symmetric maximal monotone) yields, for **every** $\tau > 0$ and all sufficiently small $\varepsilon > 0$, a spectral radius strictly greater than $1$ with exact asymptotic expansion $|r|^2 = 1 + \frac{2(1 - 2c)}{c}\varepsilon^2 + O(\varepsilon^3) > 1$. Hence $c_{i_0}^* = \frac{1}{2}$ is the sharp **infimal** threshold at $\tau = 1$ for the scoped convergence guarantee (boundary equality $c_{i_0} = \frac{1}{2}$ yields monotone Lyapunov descent and image-dual boundedness, leaving strict residual convergence at equality open).*
3. *(Exact Factor-of-2 Convex-vs-Monotone Separation):* *At $\tau = 1$, for every block position $i_0 \in \{1, 2, 3\}$ and every $c_{i_0} \in (\frac{1}{4}, \frac{1}{2})$ (i.e., $\frac{2\mu_{i_0}}{\|A_{i_0}\|^2} < \beta < \frac{4\mu_{i_0}}{\|A_{i_0}\|^2}$), every convex optimization problem in $\mathcal{C}$ satisfies the unconditional residual, strong-block, and image-dual-boundedness guarantees of Theorem 1 (and KKT convergence whenever $\{x^k\}$ is bounded), whereas an explicit 2D linear maximal monotone inclusion in $\mathcal{M}$ diverges exponentially (Theorem 2).*

### 3.1 Proof of Part 1: Three Parameter-Free 3-Term SOS Identities ($\tau = 1, \delta = 0$)

At $\tau = 1$ with $\delta = 0$ (using ONLY $I_{1,i}$ and $I_{2,i}$, zero objective values), we adopt the lower-bound monotonicity convention of Lemma 1: set the certified moduli of the two non-strong blocks to $\tilde{c}_j = 0 \le c_j$ ($j \ne i_0$) while keeping $\tilde{c}_{i_0} = c_{i_0}$ (equivalently, any nonzero $c_j$ on the other blocks simply adds nonnegative excess squares $\sum_{j \ne i_0} c_j(\|d_j^{k+1}\|^2 + d_j \|v_j^{k+1}\|^2) \ge 0$ to the right-hand side). Direct algebraic expansion (verified identically in Section 3 of [verify.py](./verify.py)) yields three elementary identities for all $k \ge 1$ (writing $I_{1,i} := I_{1,i}(\tilde{c}_i)$ and $I_{2,i} := I_{2,i}(\tilde{c}_i)$):

- **Block 1 ($\tilde{c}_1 = c_1 \ge \frac{1}{2}$, $\tilde{c}_2 = \tilde{c}_3 = 0$, multipliers $d = (0, 0, 1)$):** With $V_k^{\mathrm{mon},1} := \frac{1}{2}\|p^k\|^2 + \frac{1}{2}\|d_2^k + d_3^k\|^2 + \frac{1}{2}\|d_3^k\|^2$,
  $$V_k^{\mathrm{mon},1} - V_{k+1}^{\mathrm{mon},1} = \big(I_{1,1} + I_{1,2} + I_{1,3} + I_{2,3}\big) + \frac{1}{2}\|d_1^{k+1} + v_3^{k+1}\|^2 + \frac{1}{2}\|r^{k+1} - v_2^{k+1} - v_3^{k+1}\|^2 + \left(c_1 - \frac{1}{2}\right)\|d_1^{k+1}\|^2.$$
- **Block 2 ($\tilde{c}_2 = c_2 \ge \frac{1}{2}$, $\tilde{c}_1 = \tilde{c}_3 = 0$, multipliers $d = (0, 0, 1)$):** With $V_k^{\mathrm{mon},2} := \frac{1}{2}\|p^k\|^2 + \frac{1}{2}\|d_2^k + d_3^k\|^2 + \frac{1}{2}\|d_2^k\|^2$,
  $$V_k^{\mathrm{mon},2} - V_{k+1}^{\mathrm{mon},2} = \big(I_{1,1} + I_{1,2} + I_{1,3} + I_{2,3}\big) + \frac{1}{2}\|d_2^k - v_3^{k+1}\|^2 + \frac{1}{2}\|r^{k+1} - v_2^{k+1}\|^2 + \left(c_2 - \frac{1}{2}\right)\|d_2^{k+1}\|^2.$$
- **Block 3 ($\tilde{c}_3 = c_3 \ge \frac{1}{2}$, $\tilde{c}_1 = \tilde{c}_2 = 0$, multipliers $d = (0, 1, 1)$):** With $V_k^{\mathrm{mon},3} := \frac{1}{2}\|p^k\|^2 + \frac{1}{2}\|d_2^k\|^2 + \frac{1}{2}\|d_3^k + v_3^k\|^2$,
  $$V_k^{\mathrm{mon},3} - V_{k+1}^{\mathrm{mon},3} = \big(I_{1,1} + I_{1,2} + I_{1,3} + I_{2,2} + I_{2,3}\big) + \frac{1}{2}\|d_3^k + v_3^k + v_2^{k+1}\|^2 + \frac{1}{2}\|r^{k+1}\|^2 + \left(c_3 - \frac{1}{2}\right)\big(\|d_3^{k+1}\|^2 + \|v_3^{k+1}\|^2\big).$$

When $c_{i_0} > \frac{1}{2}$, each identity directly drives all residuals to $0$ with $\ell^2$ summability (and $O(1/K)$ ergodic and best-iterate decay):
- *Block 1:* Summability gives $d_1^{k+1} \to 0$, $d_1^{k+1} + v_3^{k+1} \to 0 \implies v_3^{k+1} \to 0$, and $r^{k+1} - v_2^{k+1} - v_3^{k+1} \to 0$. Moreover, $d_1^{k+1} - d_1^k = v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1} \to 0$, whence $r^k = (r^{k+1} - v_2^{k+1} - v_3^{k+1}) - v_1^{k+1} \to 0$ and $v_2^{k+1} = r^{k+1} - v_3^{k+1} - (r^{k+1} - v_2^{k+1} - v_3^{k+1}) \to 0$ (all in $\ell^2$).
- *Block 2:* Summability gives $d_2^{k+1} \to 0 \implies v_2^{k+1} = d_2^{k+1} - d_2^k \to 0$, $d_2^k - v_3^{k+1} \to 0 \implies v_3^{k+1} \to 0$, $r^{k+1} - v_2^{k+1} \to 0 \implies r^{k+1} \to 0$, and hence $v_1^{k+1} = r^{k+1} - r^k - v_2^{k+1} - v_3^{k+1} \to 0$ (all in $\ell^2$).
- *Block 3:* Summability gives $d_3^{k+1} \to 0$, $v_3^{k+1} \to 0$, $r^{k+1} \to 0$, $d_3^k + v_3^k + v_2^{k+1} \to 0 \implies v_2^{k+1} \to 0$, and hence $v_1^{k+1} \to 0$ (all in $\ell^2$).

In every case $V_k^{\mathrm{mon}, i_0} \le V_1^{\mathrm{mon}, i_0}$ bounds $(p^k, d_2^k, d_3^k)$ (and since $r^k \to 0$, bounds $(u_1^k, u_2^k, u_3^k, \lambda^k)$), while $\mu_{i_0}\|x_{i_0}^{k+1} - x_{i_0}^*\|^2 \le I_{1,i_0} + c_{i_0}\|d_{i_0}^{k+1}\|^2 \to 0$ proves strong convergence $x_{i_0}^k \to x_{i_0}^*$. Whenever $\{x^k\}$ is bounded, Lemma 3 applies (the limiting quadratic metrics on $(p^k, d_2^k, d_3^k)$ are strictly positive definite for all three blocks) to give KKT cluster points and weak image-dual convergence. $\square$

### 3.2 Proof of Part 2: Exact Permutation Symmetry and Universal $\tau > 0$ Divergence

Identify $\mathbb{R}^2 \cong \mathbb{C}$ so that $T_j(x) = z_j x$ with $z_j = c_j + i s_j$ ($c_j \ge 0, s_j \in \mathbb{R}$) is a $c_j$-strongly maximal monotone linear operator on $\mathbb{R}^2$ (its skew part $i s_j$ corresponds to $s_j \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$). Taking $A_1 = A_2 = A_3 = I_2$ ($q = 1$), the eigenmode matrix $M_{\mathrm{mono}}(r)$ equals $M_3(r)$ with $q = 1$ and $c_i$ replaced by $z_i$. Direct determinant expansion (verified identically as a polynomial in $(z_1, z_2, z_3, \tau, r)$ in Section 3 of [verify.py](./verify.py)) yields the **exact permutation-symmetric factorization**
$$\det\big(M_{\mathrm{mono}}(r)\big) = r\,(r - 1)^2\,P(r),$$
$$P(r) := (r - 1 + \tau)\Big[(1 + e_1 + e_2) r^2 - (2 + e_1) r + 1\Big] + (r - 1)\,e_3\,r^2, \tag{2}$$
where $e_1 = z_1 + z_2 + z_3$, $e_2 = z_1 z_2 + z_1 z_3 + z_2 z_3$, and $e_3 = z_1 z_2 z_3$ are the elementary symmetric polynomials in $(z_1, z_2, z_3)$.

Now set $z_{i_0} = c \in (0, \frac{1}{2})$ and $z_j = i\varepsilon$ ($j \ne i_0$, $\varepsilon > 0$ small). By permutation symmetry, $P(r)$ is identical for all $i_0 \in \{1, 2, 3\}$, with $e_1 = c + 2i\varepsilon$, $e_2 = 2c i\varepsilon - \varepsilon^2$, $e_3 = -c\varepsilon^2$. At $\varepsilon = 0$, $P(r) = (r - 1 + \tau)(r - 1)((1+c)r - 1)$ has a simple root at $r = 1$ (since $P'(1)\big|_{\varepsilon=0} = \tau c \ne 0$ for every $\tau > 0$ and $c > 0$). By the analytic implicit function theorem, there is a unique analytic branch $r(\varepsilon) = 1 + a_1 \varepsilon + a_2 \varepsilon^2 + O(\varepsilon^3)$ solving $P(r(\varepsilon)) = 0$. Substituting into (2) and equating coefficients of $\varepsilon^1$ and $\varepsilon^2$ gives (independent of $\tau > 0$):
$$a_1 = -2i, \qquad a_2 = -4 + \frac{1}{c}.$$
Therefore, for **every** $\tau > 0$ and **every** $0 < c < \frac{1}{2}$,
$$|r(\varepsilon)|^2 = \left(1 + \left(-4 + \frac{1}{c}\right)\varepsilon^2\right)^2 + (-2\varepsilon)^2 + O(\varepsilon^3) = 1 + \frac{2(1 - 2c)}{c}\,\varepsilon^2 + O(\varepsilon^3) > 1$$
for all sufficiently small $\varepsilon > 0$. Thus direct 3-block ADMM diverges exponentially for every $0 < c < \frac{1}{2}$ and every $\tau > 0$. $\square$

---

## 4. Theorem 3 — Certified 2-Block & 3-Block Maximally Monotone Brackets and $>2\times$ Convex Breaking ($\tau = 1$)

**Theorem 3.** *Set $\tau = 1$. For each pair $\mathcal{S} \in \{(1,2), (1,3), (2,3)\}$, let $c_{\mathcal{S}}^*$ denote the infimal equal modulus $c \ge 0$ guaranteeing residual decay and strong convergence of the strong blocks over $\mathcal{M}$ when the two blocks in $\mathcal{S}$ have modulus $\ge c$ (and the remaining block has modulus $\ge 0$); likewise let $c_{3,\mathrm{eq}}^*$ denote the corresponding infimal threshold when all three blocks have modulus $\ge c$.*
1. *(Certified Monotone Threshold Brackets):* *Each of the three 2-block pair thresholds satisfies the identical certified rational bracket, and the 3-block equal-modulus threshold is bracketed as follows:*
   $$c_{(1,2)}^*,\; c_{(1,3)}^*,\; c_{(2,3)}^* \in \left(\frac{14978}{100000},\; \frac{3}{20}\right) = (0.14978,\; 0.15), \qquad c_{3,\mathrm{eq}}^* \in \left(\frac{9287}{100000},\; \frac{93}{1000}\right) = (0.09287,\; 0.093).$$
   *(Note: while the scalar identity-map divergence witnesses are permutation-symmetric across the three pairs, permutation symmetry of those scalar witnesses alone does not imply exact equality of the three universal pair thresholds $c_{(1,2)}^*, c_{(1,3)}^*, c_{(2,3)}^*$ over general operators; rather, each pair is individually certified to lie inside $(0.14978, 0.15)$.)*
2. *($>2\times$ Convex Breaking):* *On the convex optimization class $\mathcal{C}$ (with arbitrary proper closed convex remaining block(s) and arbitrary nonzero $A_1, A_2, A_3$, no injectivity required), direct 3-block ADMM at $\tau = 1$ admits strictly positive-definite $6 \times 6$ $P \succ 0$ and $8 \times 8$ active dissipation $D_{\mathrm{act}} \succ 0$—yielding unconditional $O(1/K)$ ergodic and best-iterate residual decay, strong convergence of ALL image trajectories $A_i x_i^k \to A_i x_i^*$ ($i = 1, 2, 3$), vanishing objective excess gaps $\tilde{h}_i^k \to 0$ (hence $f_i(x_i^k) \to f_i(x_i^*)$ directly even without bounded primal lifts), boundedness of $\lambda^k$, strong convergence $x_i^k \to x_i^*$ of every strongly convex block, and conditional KKT / weak dual-image convergence via Lemma 3 whenever $\{x^k\}$ is bounded (excluding arbitrary drift in $\ker A_j$ on flat blocks)—whenever:*
   - *(All three 2-block pairs $(1,2), (1,3), (2,3)$):* $c_i, c_j \ge \frac{7}{100} = 0.07 < \frac{1}{2} \cdot \frac{14978}{100000}$ ($28.57\times$ sharper than Lin–Ma–Zhang 2015's $c_2, c_3 \ge 2$);
   - *(All three blocks strongly convex):* $c_1, c_2, c_3 \ge \frac{9}{200} = 0.045 < \frac{1}{2} \cdot \frac{9287}{100000}$ ($\approx 66.7\times$ sharper than Han–Yuan 2012's 3-block benchmark $c_i > 3$).

### 4.1 Proof of Part 1: Exact Schur–Cohn Margin and Lower-Bound Witnesses

At $\tau = 1$, dividing (2) by $r$ yields the exact permutation-symmetric complex quadratic
$$A r^2 - (A + 1 - e_2) r + 1 = 0, \qquad A := (1 + z_1)(1 + z_2)(1 + z_3) = 1 + e_1 + e_2 + e_3.$$
By the Schur–Cohn theorem, a quadratic $A r^2 + B r + 1 = 0$ has both roots strictly inside the unit disk iff $|A|^2 - 1 > 0$ and $(|A|^2 - 1)^2 - |\bar{A} B - \bar{B}|^2 > 0$. Setting $B = -(A + 1 - e_2)$ gives $\bar{A} B - \bar{B} = -( |A|^2 - 1 ) + (\bar{A} e_2 - \bar{e}_2) = -M + D$ where
$$M := |A|^2 - 1, \qquad D := \bar{A}\,e_2 - \bar{e}_2.$$
Thus the Schur–Cohn stability margin simplifies cleanly to
$$S(z_1, z_2, z_3) := M^2 - |M - D|^2 = 2 M \operatorname{Re}(D) - |D|^2 > 0 \quad \text{and} \quad M > 0.$$
Whenever $M > 0$ and $S(z_1, z_2, z_3) < 0$, the quadratic has a root with $|r| > 1$ (exponential divergence on $\mathbb{R}^2$ with $A_1 = A_2 = A_3 = I_2$). In Section 4 of [verify.py](./verify.py), we verify in exact Gaussian-rational arithmetic:
- **2-block lower bound (verified for each pair $(1,2), (1,3), (2,3)$):** At $c = \frac{14978}{100000} = 0.14978$ and skew parameters $s_{\mathrm{sc}} = -\frac{4096}{10000}$ (on the two strongly monotone blocks), $s_0 = -\frac{3382}{10000}$ (on the remaining block), $M > 0$ and $S < 0$.
- **3-block lower bound:** At $c = \frac{9287}{100000} = 0.09287$ and $s_1 = s_2 = s_3 = -\frac{3954}{10000}$, $M > 0$ and $S < 0$.

### 4.2 Proof of Parts 1 & 2 (Upper Bounds): Strictly PD Exact Rational Lyapunov Certificates

For all 8 regimes below, [verify.py](./verify.py) embeds explicit exact rational $6 \times 6$ matrices $P$, scalar $\delta \ge 0$, and multipliers $d = (d_1, d_2, d_3) \ge 0$, verifies exact $p^k$-cancellation ($D_{0,\cdot} = 0$), and certifies via exact rational $LDL^T$ (`require_pd=True`) that **both** $P \succ 0$ (rank 6) **and** the $8 \times 8$ active dissipation matrix $D_{\mathrm{act}} \succ 0$ on $[d_2^k, d_3^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$ (rank 8):

| Regime | Class | Certified Moduli $(\tilde{c}_1, \tilde{c}_2, \tilde{c}_3)$ | $\delta$ | Multipliers $(d_1, d_2, d_3)$ | $P$ rank | $D_{\mathrm{act}}$ rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2-block $(1,2)$ | $\mathcal{M}$ | $(\frac{3}{20}, \frac{3}{20}, 0)$ | $0$ | $(\frac{34}{625}, \frac{163}{400}, \frac{5727}{5000})$ | 6 (PD) | 8 (PD) |
| 2-block $(1,3)$ | $\mathcal{M}$ | $(\frac{3}{20}, 0, \frac{3}{20})$ | $0$ | $(\frac{19}{1250}, \frac{3167}{5000}, \frac{2881}{2000})$ | 6 (PD) | 8 (PD) |
| 2-block $(2,3)$ | $\mathcal{M}$ | $(0, \frac{3}{20}, \frac{3}{20})$ | $0$ | $(\frac{223}{10000}, \frac{803}{1250}, \frac{10963}{10000})$ | 6 (PD) | 8 (PD) |
| 3-block $(1,2,3)$ | $\mathcal{M}$ | $(\frac{93}{1000}, \frac{93}{1000}, \frac{93}{1000})$ | $0$ | $(\frac{51}{2000}, \frac{5461}{10000}, \frac{1209}{1000})$ | 6 (PD) | 8 (PD) |
| 2-block $(1,2)$ | $\mathcal{C}$ | $(\frac{7}{100}, \frac{7}{100}, 0)$ | $\frac{49}{100}$ | $(\frac{47}{2000}, \frac{1563}{2500}, \frac{103}{80})$ | 6 (PD) | 8 (PD) |
| 2-block $(1,3)$ | $\mathcal{C}$ | $(\frac{7}{100}, 0, \frac{7}{100})$ | $\frac{49}{100}$ | $(0, \frac{4479}{5000}, \frac{3923}{2500})$ | 6 (PD) | 8 (PD) |
| 2-block $(2,3)$ | $\mathcal{C}$ | $(0, \frac{7}{100}, \frac{7}{100})$ | $\frac{49}{100}$ | $(\frac{97}{5000}, \frac{4607}{5000}, \frac{11587}{10000})$ | 6 (PD) | 8 (PD) |
| 3-block $(1,2,3)$ | $\mathcal{C}$ | $(\frac{9}{200}, \frac{9}{200}, \frac{9}{200})$ | $\frac{49}{100}$ | $(\frac{963}{10000}, \frac{9003}{10000}, \frac{359}{250})$ | 6 (PD) | 8 (PD) |

By the lower-bound monotonicity convention of Lemma 1, every certificate proved for certified moduli $\tilde{c}_i$ automatically applies to every instance whose actual moduli satisfy $c_i \ge \tilde{c}_i$ ($i = 1, 2, 3$). Because $D_{\mathrm{act}} \succ 0$ is full-rank $8 \times 8$ positive definite on $[d_2^k, d_3^k, r^k, v_2^k, v_3^k, r^{k+1}, v_2^{k+1}, v_3^{k+1}]$, every one of these 8 certificates immediately implies:
- unconditional $\ell^2$ summability of $\|r^{k+1}\|^2 + \sum_{j=1}^3 \|v_j^{k+1}\|^2 + \sum_{j=1}^3 \|d_j^{k+1}\|^2$ (plus $\sum_{j=1}^3 \tilde{h}_j^{k+1}$ in $\mathcal{C}$),
- unconditional $O(1/K)$ ergodic and best-iterate residual decay, boundedness of $\lambda^k$, and strong convergence of all image trajectories $u_j^k \to u_j^*$ ($j = 1, 2, 3$),
- strong convergence $x_i^k \to x_i^*$ for every strongly convex / strongly monotone block $i$ (without injectivity of $A_i$),
- in the convex class $\mathcal{C}$, vanishing objective gaps $\tilde{h}_j^k \to 0$ together with $d_j^k \to 0$ yield $f_j(x_j^k) \to f_j(x_j^*)$ directly even without bounded primal lifts (while full primal convergence on flat $c_j = 0$ blocks requires excluding arbitrary drift in $\ker A_j$), and
- conditional KKT cluster points and weak image-dual convergence via Lemma 3 whenever $\{x^k\}$ is bounded. $\square$

---

## 5. Literature Context, Scope Caveats, and Open Problems

### 5.1 Comparison with Prior Work

- **Chen, He, Ye, & Yuan (2016, *Math. Program.* 155:57–79, DOI `10.1007/s10107-014-0826-5`):** Established divergence of direct 3-block ADMM when no block is strongly convex ($c_1 = c_2 = c_3 = 0$) and gave orthogonality conditions ($A_i^T A_j = 0$). Our Theorems 1–3 pin down the exact strong-convexity and strong-monotonicity frontiers restoring unconditional residual and strong-block convergence for arbitrary non-orthogonal $A_1, A_2, A_3$.
- **Han & Yuan (2012, *J. Optim. Theory Appl.* 155:227–238, DOI `10.1007/s10957-012-0003-z`) & Han (2022 survey, *J. Oper. Res. Soc. China*, DOI `10.1007/s40305-021-00368-3`):** Established convergence of direct multi-block ADMM when all blocks are strongly convex with a conservative penalty restriction corresponding to $c_i > 3$ in the 3-block benchmark. Our Theorem 3 certifies 3-block convex convergence down to $c_i \ge \frac{9}{200} = 0.045$ ($\approx 66.7\times$ sharper than the benchmark of $3$), and Theorem 1 shows a single strongly convex block at $c_{i_0} > \frac{\tau}{4}$ already suffices.
- **Chen, Shen, & You (2013, *Abstract and Applied Analysis*, DOI `10.1155/2013/183961`):** Provided an earlier convergence analysis for direct 3-block ADMM under two strongly convex blocks with restricted penalty parameters.
- **Lin, Ma, & Zhang (2015, 2018):**
  - *JORSC* 2015 (`arXiv:1408.4265`, DOI `10.1007/s40305-015-0092-0`, Lemma 3.1, Theorems 3.2 & 4.2) proved sublinear $O(1/t)$ convergence under strong convexity of two blocks $(f_2, f_3)$ with penalty bound $c_2, c_3 \ge 2$. Our Theorem 3 certifies all three 2-block pairs down to $c_i, c_j \ge \frac{7}{100}$ ($28.57\times$ sharper than $2$), and Theorem 1 requires only a single strongly convex block with $c_{i_0} > \frac{\tau}{4}$.
  - *SIOPT* 2015 (`arXiv:1408.4266`, DOI `10.1137/140971178`) established global linear convergence of multi-block ADMM under additional regularity / error-bound assumptions.
  - *J. Sci. Comput.* 2018 (`arXiv:1505.04252`) analyzed regularized least squares under additional smoothness assumptions, proving parameter-free convergence when the smooth strongly convex block has condition number $\kappa \in [1, 1.0798)$.
- **Li, Sun, & Toh (2015, *Asia-Pacific J. Oper. Res.* 32(4):1550024, DOI `10.1142/S0217595915500244`, `arXiv:1410.7933`):** Analyzed 3-block semi-proximal ADMM with one strongly convex block, with their main theorem treating a strongly convex **second** block (and direct specialization using injectivity of the first and third linear maps together with a restricted penalty bound; their concrete $\approx 0.015$ penalty illustration is a 3-strong-block example credited to Chen, He, Ye, & Yuan 2016).
- **Cai, Han, & Yuan (2017, *Comput. Optim. Appl.* 66:39–73, DOI `10.1007/s10589-016-9860-y`; public preprint `optimization-online.org/wp-content/uploads/2014/11/4644.pdf`):** Proved convergence of direct 3-block ADMM when only $f_3$ is strongly convex; Theorem 3.1 of their public preprint assumes full column rank of **both** $A_2$ and $A_3$ and requires $\beta < \frac{6\mu_3}{13\|A_3^T A_3\|}$ (i.e., $c_3 > \frac{13}{6}$). Theorem 1 removes the full-column-rank assumptions on $A_2$ and $A_3$, covers all three block positions $i_0 \in \{1, 2, 3\}$ and all $\tau \in (0, 1]$, and sharpens the threshold to the exact infimal frontier $c_{i_0} > \frac{\tau}{4}$ ($\frac{26}{3}\times$ sharper at $\tau = 1$) matching the Hurwitz divergence converse. Related one-block sub-strong-monotonicity analysis also appears in the 2016 literature (DOI `10.1186/s13660-016-1173-2`).
- **Davis & Yin (2017, *Set-Valued Var. Anal.* 25:829–858, DOI `10.1007/s11228-017-0421-z`):** Developed three-operator splitting (a distinct algorithm from direct 3-block ADMM).
- **Upadhyaya, Das Gupta, Taylor, Banert, & Giselsson (AutoLyap, `arXiv:2506.24076`):** Methodological prior art for automated SDP Lyapunov search in first-order optimization, without deriving the sharp 3-block ADMM convex-vs-monotone frontiers of Theorems 1–3.
- **Kenan Xu & Xiangfeng Wang (`arXiv:2608.14396`, Aug 2026; Lean 4 archive DOI `10.5281/zenodo.24658161`):** Constructed period-66 and period-23 non-convergent orbits for direct 3-block ADMM even with $A_3 = I$ (or $A_1 = A_2 = A_3 = I$) and two strongly convex quadratic blocks $(f_1, f_2)$ whose moduli lie below the convergence threshold. Theorem 3 complements this by certifying unconditional residual, image, and strong-block convergence whenever $c_1, c_2 \ge \frac{7}{100}$ (for arbitrary proper closed convex $f_3$ and arbitrary $A_1, A_2, A_3$).

### 5.2 Exact Scope Caveats

1. **Initialization ($k \ge 1$):** The inequalities $I_{2,i}, C_{2a,i}, C_{2b,i}$ use $A_i^* g_i^k \in T_i(x_i^k)$, which holds automatically for all $k \ge 1$ after a single ADMM sweep from any initial $(x_2^0, x_3^0, \lambda^0)$.
2. **Unconditional Guarantees vs. Conditional KKT Lift:** Residual summability, $O(1/K)$ ergodic and best-iterate residual decay, image-dual boundedness, and strong convergence $x_i^k \to x_i^*$ of every strongly convex / strongly monotone block (plus strong convergence of all image sequences $A_j x_j^k \to A_j x_j^*$ and objective values in Theorem 3(b)) hold **unconditionally** without injectivity of $A_i$ or boundedness of non-strong primal blocks. Guaranteeing that weak cluster points admit a KKT primal lift and weak convergence of $(A_1 x_1^k, A_2 x_2^k, A_3 x_3^k, \lambda^k)$ to a KKT image-dual point is explicitly **conditional** on boundedness of $\{x^k\}$ (Lemma 3).
3. **Strict-Coercivity Rates vs. Boundary Equality:** In Theorem 1, $c_{i_0} > \frac{\tau}{4}$ yields strict coercivity and the quantitative $O(1/K)$ squared-residual rate, while exact boundary equality $c_{i_0} = \frac{\tau}{4}$ already implies unconditional qualitative residual convergence ($r^k \to 0, v_j^k \to 0, x_{i_0}^k \to x_{i_0}^*$) via the kernel-basis averaging argument in §2.1. In Theorem 2, $c_{i_0} > \frac{1}{2}$ is the sharp **infimal** threshold for the scoped residual-convergence guarantee at $\tau = 1$ (at boundary equality $c_{i_0} = \frac{1}{2}$, our 3-term SOS proves monotone Lyapunov descent and image-dual boundedness, while qualitative residual convergence at equality remains open).
4. **Dimension Requirements for Converses:** Theorem 1's real-quadratic converse uses $\dim \mathcal{Y} \ge 3$ ($A^T A = R_\varepsilon \succ 0$); Theorem 2 and Theorem 3's skew-monotone converses use $\dim \mathcal{Y} \ge 2$ ($A_i = I_2$).

### 5.3 Open Directions

- **Over-relaxed dual step $\tau \in (1, \frac{1+\sqrt{5}}{2})$:** Theorem 1's Hurwitz converse proves $c_{i_0} \ge \frac{\tau}{4}$ is necessary for all $\tau \in (0, 2)$, and Block 3's boundary Lyapunov $P^{(3)}(\tau)$ remains PSD up to the positive root $\tau_3^* \approx 1.175544387$ of $t^3 + 7t^2 + 4t - 16 = 0$; determining the exact 1-block convex frontier across the full over-relaxed regime $\tau \in (1, 2)$ remains open.
- **Exact convex 2-block and 3-block thresholds:** While Theorem 3 brackets the maximally monotone thresholds to $(0.14978, 0.15)$ (each 2-block pair) and $(0.09287, 0.093)$ (3-block) and breaks both lower bounds by $>2\times$ in $\mathcal{C}$ ($0.07$ and $0.045$), determining the exact sharp convex lower-vs-upper thresholds for 2-block and 3-block strong convexity—and resolving whether the three universal monotone pair thresholds $c_{(1,2)}^*, c_{(1,3)}^*, c_{(2,3)}^*$ are strictly equal over general operators—remains an attractive open question.
