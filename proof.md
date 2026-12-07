# Exact Performance Estimation, Epoch-Wise Stability Frontiers, Parity Phase Transitions, Permutation-Order Duality, and Non-Quadratic Obstructions for Random Reshuffling, Shuffle-Once, Incremental Gradient, and SGD

## 1. Setup, Algorithms, and Positioning

We study finite-sum minimization over a real Euclidean space $\mathbb{R}^d$ ($d \ge 1$) with $n \ge 2$ smooth convex component functions:
$$
F(x) := \frac{1}{n} \sum_{i=1}^{n} f_i(x), \qquad x \in \mathbb{R}^d, \tag{1.1}
$$
where each $f_i \in \mathcal{F}_{\mu_i, L_i}(\mathbb{R}^d)$ is continuously differentiable, $\mu_i$-strongly convex, and $L_i$-smooth ($0 \le \mu_i \le L_i \le L$), with $F \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ ($\mu \ge 0$) attaining its minimum at $x_\star \in \mathbb{R}^d$. Throughout, we write $h := \eta L > 0$ for the dimensionless per-step step size, $r := 1 - h$, and $\kappa := L/\mu \ge 1$ ($q := \mu/L = 1/\kappa \in (0, 1]$) whenever $\mu > 0$.

Starting from an epoch-start iterate $x^{(k)} = x_{k,0} \in \mathbb{R}^d$, one epoch of $n$ stochastic or incremental gradient steps with constant per-step step size $\eta > 0$ updates
$$
x_{k,t} = x_{k,t-1} - \eta \nabla f_{i_{k,t}}(x_{k,t-1}), \qquad t = 1, \dots, n, \qquad x^{(k+1)} := x_{k,n}. \tag{1.2}
$$
We compare five canonical component-selection rules:
1. **Incremental Gradient (`IG`):** a fixed deterministic permutation $\pi \in S_n$ is reused every epoch ($i_{k,t} = \pi(t)$).
2. **Random Reshuffling (`RR`):** an independent uniform random permutation $\pi_k \sim \mathrm{Unif}(S_n)$ is drawn at the start of each epoch ($i_{k,t} = \pi_k(t)$).
3. **Shuffle-Once (`SO`):** a single uniform random permutation $\pi \sim \mathrm{Unif}(S_n)$ is drawn once at initialization and reused for every epoch ($i_{k,t} = \pi(t)$).
4. **Alternating Reversal (`FlipFlop`):** given $\pi \in S_n$, even epochs use $\pi$ and odd epochs use the reversed order $\pi^{\mathrm{rev}}(t) := \pi(n + 1 - t)$, forming a 2-epoch super-cycle of length $2n$.
5. **With-Replacement `SGD`:** $i_{k,t} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}([n])$ independently at every inner step $t = 1, \dots, n$.

**Literature Positioning.** Classical and recent analyses of without-replacement gradient methods — including Nedic & Bertsekas (2001), Recht & Re (2012), Lessard, Recht, & Packard (2016, `arXiv:1408.3595`, exact 1-step gradient contraction factor), Ying, Yuan, Vlaski, & Sayed (*IEEE Trans. Signal Process.* 2019, `doi:10.1109/TSP.2018.2878551`, exact normalized least-squares constant-stepsize RR variance), Gurbuzbalaban, Ozdaglar, & Parrilo (2021, `arXiv:1510.08560v4`, $\Theta(k^{-2s})$ almost-sure averaged-iterate convergence for $s \in (1/2, 1)$ and refined $O(k^{-2})$ rates), Safran & Shamir (2020, 2021), Rajput, Gupta, & Papailiopoulos (2020), Lai & Lim (2020), Mishchenko, Khaled, & Richtarik (2020), Ahn, Yun, & Sra (2020), De Sa (2020), Yun, Sra, & Jadbabaie (2021), Rajput, Lee, & Papailiopoulos (2022, `arXiv:2102.09718v2`, FlipFlop and 1D nonquadratic permutation advantage), Domingo-Enrich (`arXiv:2206.00632v1`, exact stationary variance representations via power spectral density), Lu, Guo, & De Sa (2022, `arXiv:2205.10733v3`, online gradient-balancing GraB), Cha, Lee, & Yun (2023), Koloskova et al. (2024), Evron et al. (`arXiv:2504.04579v3`, continual linear models / cyclic vs. random Kaczmarz), and Kim, Cha, & Yun (2025, `arXiv:2506.04126v1`) — establish asymptotic rates, stationary variance representations, lower bounds, and operator-norm comparisons. Recent 2026 preprints further sharpen these frontiers: Liu (`arXiv:2611.07406v1`, extended version of COLT 2026 `arXiv:2606.32005v1`) proves that averaged-iterate `RR` dominates worst-case `SGD` upper bounds up to universal constants for all $\eta_k < 2/\hat{L}$; Li (`arXiv:2609.04578v1`) proves $\widetilde{O}(T^{-2} + n^2 T^{-3})$ last-epoch rates under Lipschitz/Holder average Hessians and composite ProxRR splitting bounds; Chen & Zhang (`arXiv:2610.19444v1`) and Liu, Guo, & Han (`arXiv:2610.29166v2`) derive relaxed-stepsize last-iterate bounds; Mordukhovich & Perez-Aros (`arXiv:2611.15916v1`) analyze pathwise proximal inexact RR for nonconvex composite problems; Peng (`arXiv:2607.22620v1`) resolves the SS--RS--GD expected-iterate operator-norm inequalities; Nguyen, Phan, & Kalagnanam (`arXiv:2604.00260v1`) show paired reversal cancels the leading $O(\eta^2)$ bias as $\eta \to 0$; and Zenodo preprints (including `doi:10.5281/zenodo.22974195`, `doi:10.5281/zenodo.21757895`, and `zenodo.org/records/22037371`) study specific two-component stationary means, common-Hessian orderings, and metric-aware sampling dynamics.

Building on and explicitly crediting these results, Theorems 1–5 establish five self-contained, exact, zero-gap algebraic and Performance Estimation Problem (PEP) results — covering the exact $\kappa_\star = 3 + 2\sqrt{2}$ re-entrant stability-island bifurcation and non-commuting 3-matrix `LDL^T` instability witnesses, the complete even/odd parity phase diagram and odd-$n$ pole-cancellation limit for `SO` alongside the general-$(L,\mu,g)$ `FlipFlop`/`RR`/`SO` variance progression, exact all-$n$ static order comparisons with the $h = 1$ worst-order duality switch and 4-way Kaczmarz identity, the $d \ge 2$ exact 1-step intra-epoch rebound ceiling $\Lambda_n(h)$ and 4-phase 3-matrix ordering, and the globally $C^{1,1}$ non-quadratic four-way stability-threshold collapse — with every algebraic identity, `LDL^T` certificate, quadratic-field root, and rational witness independently certified with zero floating-point arithmetic in `verify.py`.

---

## 2. Theorem 1 — Exact Finite-$n$ $L^2$ Stability Frontiers, Re-Entrant Stability Islands, and Non-Commuting Instability Separations

For an interpolating quadratic finite sum $f_i(x) = \frac{1}{2} x^\top A_i x$ ($0 \preceq A_i \preceq L I$, $\bar{A} = \frac{1}{n}\sum_{i=1}^n A_i \succ 0$), define the step matrices $M_i := I - \eta A_i$, the epoch matrices $P_\pi := M_{\pi(n)} \cdots M_{\pi(1)}$, and the second-moment linear operators on symmetric matrices $\mathcal{S}^d$:
$$
\mathcal{T}_{\mathrm{SGD}}(X) := \frac{1}{n}\sum_{i=1}^n M_i^\top X M_i, \qquad
\mathcal{T}_{\mathrm{RR}}(X) := \frac{1}{n!}\sum_{\pi \in S_n} P_\pi^\top X P_\pi. \tag{2.1}
$$
An algorithm is **homogeneously $L^2$-stable** at step size $\eta$ if the difference $\Delta^{(K)} := x^{(K)} - \tilde{x}^{(K)}$ of any two trajectories driven by the same index sequence satisfies $\lim_{K \to \infty} \mathbb{E}[\|\Delta^{(K)}\|^2] = 0$ for all $x^{(0)}, \tilde{x}^{(0)} \in \mathbb{R}^d$; for interpolating quadratics ($\nabla f_i(x_\star) = 0$, i.e., $f_i(x) = \frac{1}{2}(x - x_\star)^\top A_i (x - x_\star)$), this coincides with $\lim_{K \to \infty} \mathbb{E}[\|x^{(K)} - x_\star\|^2] = 0$ (whereas general non-interpolating affine quadratics $f_i(x) = \frac{1}{2}x^\top A_i x - \langle b_i, x\rangle$ retain persistent forcing and converge to a nonzero stationary MSE as in Theorem 2). Homogeneous $L^2$-stability is equivalent to $\rho(\mathcal{T}_{\mathrm{SGD}}) < 1$ for `SGD`, $\rho(\mathcal{T}_{\mathrm{RR}}) < 1$ for `RR`, $\rho(P_\pi) < 1$ for `IG` with permutation $\pi$, and $\max_{\pi \in S_n} \rho(P_\pi) < 1$ for `SO`.

### Theorem 1
1. **(Universal Commuting Homogeneous Stability Inclusion & Super-$1/(nL)$ Stability.)** Let $f_i(x) = \frac{1}{2} x^\top A_i x - \langle b_i, x \rangle$ with pairwise commuting matrices $0 \preceq A_i \preceq L I$ and $\bar{A} \succ 0$ (reducing to $\lim_{K\to\infty}\mathbb{E}[\|x^{(K)} - x_\star\|^2] = 0$ when all $f_i$ share a common minimizer $x_\star$, and characterizing homogeneous trajectory-difference stability $\lim_{K\to\infty}\mathbb{E}[\|x^{(K)} - \tilde{x}^{(K)}\|^2] = 0$ in general). On every joint eigenmode with component eigenvalues $a_1, \dots, a_n \in [0, L]$ ($\bar{a} := \frac{1}{n}\sum_i a_i > 0$, $\overline{a^2} := \frac{1}{n}\sum_i a_i^2$), for every $\eta > 0$:
   $$
   P(\eta)^2 := \prod_{i=1}^{n} (1 - \eta a_i)^2 \;\le\; \left(\frac{1}{n}\sum_{i=1}^{n} (1 - \eta a_i)^2\right)^n = \rho_{\mathrm{SGD}}(\eta)^n, \tag{2.2}
   $$
   with strict inequality whenever $(1 - \eta a_1)^2, \dots, (1 - \eta a_n)^2$ are not all equal. Consequently, `SGD` is homogeneously $L^2$-stable if and only if
   $$
   0 < \eta < \eta_{\mathrm{stab}}^{\mathrm{SGD}} := \min_{\text{modes}} \frac{2\bar{a}}{\overline{a^2}} \;\ge\; \frac{2}{L}, \tag{2.3}
   $$
   every $\eta \in (0, \eta_{\mathrm{stab}}^{\mathrm{SGD}}]$ is strictly inside the `IG`/`RR`/`SO` homogeneous $L^2$-stability set whenever $(1 - \eta_{\mathrm{stab}}^{\mathrm{SGD}} a_i)^2$ are not all equal on **every** critical mode attaining $\eta_{\mathrm{stab}}^{\mathrm{SGD}} = 2\bar{a}/\overline{a^2}$ (if a tied critical mode has all $(1 - \eta_{\mathrm{stab}}^{\mathrm{SGD}} a_i)^2$ equal, such as $A_1 = \mathrm{diag}(1, 5/6), A_2 = \mathrm{diag}(1/2, 5/6)$ at $\eta = 12/5$, that mode has epoch multiplier $1$), and all four algorithms are homogeneously $L^2$-stable on $(0, 2/L)$ (a $2n\times$ factor beyond the classical $1/(nL)$ stepsize restriction).

2. **(Exact Condition-Number Bifurcation at $\kappa_\star = 3 + 2\sqrt{2}$ and Re-Entrant Stability Island.)** Consider the canonical 1D two-curvature finite sum $f_1(x) = \frac{L}{2}x^2$, $f_2(x) = \frac{\mu}{2}x^2$ ($0 < \mu < L$, $\kappa = L/\mu > 1$, $q = \mu/L = 1/\kappa$, $h = \eta L > 0$). Then:
   - `SGD` is $L^2$-stable if and only if $0 < h < h_{\mathrm{SGD}}(\kappa) := \frac{2\kappa(\kappa + 1)}{\kappa^2 + 1} \in (2, 1 + \sqrt{2}]$.
   - The `IG`/`RR`/`SO` epoch multiplier $P(h) = (1 - h)(1 - q h)$ satisfies the exact identity
     $$
     P\!\big(h_{\mathrm{SGD}}(\kappa)\big) = -1 + \frac{8\kappa^2}{(\kappa^2 + 1)^2} = 1 - \frac{2(\kappa^2 - 1)^2}{(\kappa^2 + 1)^2} \in (-1, 1) \qquad \forall \kappa > 1, \tag{2.4}
     $$
     so `IG`, `RR`, and `SO` are strictly stable at and strictly beyond $h_{\mathrm{SGD}}(\kappa)$.
   - The exact $L^2$-stability set $\mathcal{I}(\kappa) := \{h > 0 : |P(h)| < 1\}$ undergoes a **codimension-1 tangent bifurcation at $\kappa_\star := 3 + 2\sqrt{2} = (1 + \sqrt{2})^2$**:
     - For $1 < \kappa < 3 + 2\sqrt{2}$: $\mathcal{I}(\kappa) = (0, \kappa + 1)$ is a single connected interval (reaching width approaching $4 + 2\sqrt{2}$ in $h = \eta L$).
     - For $\kappa = 3 + 2\sqrt{2}$: $P(h)$ is tangent to $-1$ at $h_{\mathrm{tan}} = 2 + \sqrt{2}$, so $\mathcal{I}(\kappa_\star) = (0, 2+\sqrt{2}) \cup (2+\sqrt{2}, 4 + 2\sqrt{2})$.
     - For $\kappa > 3 + 2\sqrt{2}$: $\mathcal{I}(\kappa)$ splits into **two disjoint stability islands**,
       $$
       \mathcal{I}(\kappa) = \big(0,\, h_-(\kappa)\big) \;\cup\; \big(h_+(\kappa),\, \kappa + 1\big), \qquad h_\pm(\kappa) := \frac{\kappa + 1 \pm \sqrt{\kappa^2 - 6\kappa + 1}}{2}, \tag{2.5}
       $$
       separated by an exponential-blowup band $(h_-(\kappa), h_+(\kappa))$ where $P(h) < -1$, while the upper re-entrant island $(h_+(\kappa), \kappa + 1)$ contains exact 1-epoch deadbeat convergence $P(\kappa) = 0$ at $h = \kappa$ ($\eta = 1/\mu$).

3. **(Exact Non-Commuting 3-Component Instability Separations via Rational `LDL^T` Lyapunov Certificates.)** Let $n = 3$, $d = 2$, $L = 1$, $u = (3/5, 4/5)^\top$, and
   $$
   A_1 = \frac{1}{2} u u^\top = \begin{pmatrix} 9/50 & 6/25 \\ 6/25 & 8/25 \end{pmatrix}, \qquad A_2 = A_3 = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}. \tag{2.6}
   $$
   Every $f_i(x) = \frac{1}{2}x^\top A_i x \in \mathcal{F}_{0, 1}(\mathbb{R}^2)$ is smooth convex and interpolating, and $\bar{A} = \frac{1}{3}(A_1 + 2 A_2) \succ 0$ is strictly strongly convex. Moreover, all six permutations $\pi \in S_3$ yield mutually similar epoch matrices $P_\pi \in \{M_1 M_2^2, M_2 M_1 M_2, M_2^2 M_1\}$ sharing the same eigenvalues. Then:
   - **At $\eta = 21/10$ (`IG`/`SO` are $L^2$-unstable while `RR` and `SGD` converge):** Every $\pi \in S_3$ has characteristic polynomial $p_\pi(\lambda) = \lambda^2 - \frac{54031}{50000}\lambda - \frac{121}{2000}$ satisfying $p_\pi(1) = -\frac{7056}{50000} < 0$ (and $p_\pi(11/10) < 0$), with one unstable eigenvalue $\lambda_{\max}(P_\pi) > 11/10 > 1$ and one contracting eigenvalue $\lambda_{\min}(P_\pi) \in (-1, 0)$ (corresponding to a 1D contracting eigenline for each of the three distinct $P_\pi$). Thus `IG` (for every $\pi \in S_3$) and `SO` are **$L^2$-unstable**: cyclic `IG` diverges exponentially for every $x_0$ outside the 1D contracting eigenline of $P_\pi$, and `SO` diverges exponentially with probability $1$ for every $x_0$ outside the union of those three 1D contracting eigenlines (and still diverges in $L^2$ with probability $\ge 2/3$ from any $x_0 \neq 0$ on one of those lines). Simultaneously, the exact integer Lyapunov matrices
     $$
     P_{\mathrm{RR}}^{(1)} = \begin{pmatrix} 10 & -4 \\ -4 & 6 \end{pmatrix} \succ 0, \qquad P_{\mathrm{SGD}}^{(1)} = \begin{pmatrix} 25 & -2 \\ -2 & 9 \end{pmatrix} \succ 0
     $$
     satisfy $P_{\mathrm{RR}}^{(1)} - \mathcal{T}_{\mathrm{RR}}(P_{\mathrm{RR}}^{(1)}) \succ 0$ and $P_{\mathrm{SGD}}^{(1)} - \mathcal{T}_{\mathrm{SGD}}(P_{\mathrm{SGD}}^{(1)}) \succ 0$, certifying exponential $L^2$ convergence to $0$ for both `RR` and `SGD`.
   - **At $\eta = 17/8$ (`IG`, `SO`, and `SGD` are all $L^2$-unstable while `RR` alone converges):** Every $\pi \in S_3$ has $p_\pi(\lambda) = \lambda^2 - \frac{28199}{25600}\lambda - \frac{81}{1024}$ satisfying $p_\pi(1) = -\frac{4624}{25600} < 0$ (again with $\lambda_{\max}(P_\pi) > 1$ and $\lambda_{\min}(P_\pi) \in (-1, 0)$), so `IG` (every $\pi \in S_3$, for every $x_0$ outside $P_\pi$'s 1D contracting eigenline) and `SO` (with probability $1$ outside the union of the three 1D contracting eigenlines, and in $L^2$ for every $x_0 \neq 0$) diverge exponentially. Simultaneously, the self-adjoint positive-definite anti-Lyapunov matrix
     $$
     V_{\mathrm{div}} = \begin{pmatrix} 100 & -8 \\ -8 & 30 \end{pmatrix} \succ 0
     $$
     satisfies $\mathcal{T}_{\mathrm{SGD}}(V_{\mathrm{div}}) - \frac{1001}{1000} V_{\mathrm{div}} \succ 0$, proving $\mathbb{E}[x_t^\top V_{\mathrm{div}} x_t] \ge (1001/1000)^t (x_0^\top V_{\mathrm{div}} x_0) \to +\infty$ for **every** $x_0 \neq 0$ under `SGD` (with no contracting eigenline). Yet the exact integer Lyapunov matrix
     $$
     P_{\mathrm{RR}}^{(2)} = \begin{pmatrix} 10 & -5 \\ -5 & 7 \end{pmatrix} \succ 0
     $$
     satisfies $P_{\mathrm{RR}}^{(2)} - \mathcal{T}_{\mathrm{RR}}(P_{\mathrm{RR}}^{(2)}) \succ 0$, certifying exponential $L^2$ convergence to $0$ for `RR` alone!

### Proof of Theorem 1
*(Part 1.)* On any two trajectories $x^{(k)}, \tilde{x}^{(k)}$ driven by the same index sequence on $f_i(x) = \frac{1}{2}x^\top A_i x - \langle b_i, x\rangle$, the forcing terms $b_i$ cancel in the difference $\Delta^{(k)} = x^{(k)} - \tilde{x}^{(k)}$, which evolves linearly by $M_i = I - \eta A_i$. On any shared eigenmode with curvatures $a_1, \dots, a_n \ge 0$, the non-negative numbers $y_i := (1 - \eta a_i)^2 \ge 0$ satisfy the arithmetic-geometric mean inequality $\prod_{i=1}^n y_i \le \big(\frac{1}{n}\sum_{i=1}^n y_i\big)^n$, which is exactly (2.2), with equality iff all $y_i$ coincide. Since $\rho_{\mathrm{SGD}}(\eta) = 1 - 2\eta\bar{a} + \eta^2\overline{a^2} = 1 - \eta(2\bar{a} - \eta\overline{a^2})$, we have $\rho_{\mathrm{SGD}}(\eta) < 1$ iff $0 < \eta < 2\bar{a}/\overline{a^2}$. Since $a_i \in [0, L]$ implies $a_i^2 \le L a_i$, we have $\overline{a^2} \le L \bar{a}$ and hence $2\bar{a}/\overline{a^2} \ge 2/L$. At $\eta = \eta_{\mathrm{stab}}^{\mathrm{SGD}}$, $\rho_{\mathrm{SGD}}(\eta) = 1$ on every critical mode and $< 1$ on all non-critical modes; hence if $y_1, \dots, y_n$ are not all equal on **every** critical mode, (2.2) gives $|P(\eta)| < 1$ on every mode simultaneously, and by continuity $P(\eta)^2 < 1$ extends strictly beyond $\eta_{\mathrm{stab}}^{\mathrm{SGD}}$.

*(Part 2.)* For $a_1 = L, a_2 = \mu = q L$, $\eta_{\mathrm{stab}}^{\mathrm{SGD}} = \frac{2(L+\mu)}{L^2+\mu^2}$, so $h_{\mathrm{SGD}}(\kappa) = \frac{2(1+q)}{1+q^2} = \frac{2\kappa(\kappa+1)}{\kappa^2+1}$. Direct rational substitution yields
$$
1 - h_{\mathrm{SGD}} = \frac{q^2 - 2q - 1}{1 + q^2}, \qquad 1 - q h_{\mathrm{SGD}} = \frac{1 - 2q - q^2}{1 + q^2},
$$
and multiplying gives $P(h_{\mathrm{SGD}}) = \frac{4q^2 - (1 - q^2)^2}{(1+q^2)^2} = \frac{6q^2 - 1 - q^4}{(1+q^2)^2}$, whence $1 + P(h_{\mathrm{SGD}}) = \frac{8q^2}{(1+q^2)^2} = \frac{8\kappa^2}{(\kappa^2+1)^2} > 0$ and $1 - P(h_{\mathrm{SGD}}) = \frac{2(1-q^2)^2}{(1+q^2)^2} > 0$, proving (2.4). Next, $P(h) = 1 - (1+q)h + q h^2 < 1 \iff 0 < h < (1+q)/q = \kappa + 1$. Its unique global minimum is attained at $h_{\min} = \frac{\kappa+1}{2}$, with minimum value
$$
P(h_{\min}) = 1 - \frac{(\kappa + 1)^2}{4\kappa} = -\frac{(\kappa - 1)^2}{4\kappa}.
$$
Hence $P(h_{\min}) > -1 \iff (\kappa - 1)^2 < 4\kappa \iff \kappa^2 - 6\kappa + 1 < 0 \iff 1 \le \kappa < 3 + 2\sqrt{2}$. For $\kappa > 3 + 2\sqrt{2}$, the quadratic $P(h) + 1 = q h^2 - (1+q) h + 2 = 0$ has positive discriminant $(1+q)^2 - 8q = q^2(\kappa^2 - 6\kappa + 1) > 0$ and two real roots $h_\pm(\kappa) = \frac{\kappa + 1 \pm \sqrt{\kappa^2 - 6\kappa + 1}}{2}$ satisfying $0 < h_-(\kappa) < \frac{\kappa+1}{2} < h_+(\kappa) < \kappa < \kappa + 1$ (since $P(\kappa) = 0 > -1$), establishing (2.5) and deadbeat convergence at $h = \kappa$.

*(Part 3.)* Because $A_2 = A_3$, the six permutations of $(1, 2, 3)$ produce two copies each of $P_1 = M_1 M_2^2$, $P_2 = M_2 M_1 M_2$, and $P_3 = M_2^2 M_1$. Since $M_2$ is invertible at $\eta = 21/10$ and $\eta = 17/8$ ($1 - \eta \neq 0$), $P_2 = M_2 P_1 M_2^{-1}$ and $P_3 = M_2^2 P_1 M_2^{-2}$ are similar to $P_1$, so all six permutations share the exact same characteristic polynomial $p_\pi(\lambda) = \lambda^2 - \mathrm{tr}(P_1)\lambda + \det(P_1)$. Since $p_\pi$ is monic of degree $2$, $p_\pi(1) < 0$, and $p_\pi(0) = \det(P_1) < 0$ with $p_\pi(-1) > 0$ at both step sizes, $P_\pi$ has two distinct real eigenvalues $\lambda_{\max}(P_\pi) > 1$ and $\lambda_{\min}(P_\pi) \in (-1, 0)$. Hence $\|P_\pi^K x_0\| \to \infty$ exponentially for every $x_0$ outside the 1D contracting eigenline of $P_\pi$. Moreover, both off-diagonal entries of $P_1 = M_1 M_2^2$ are nonzero at both $\eta = 21/10$ and $\eta = 17/8$ (since $M_1$ has nonzero off-diagonal entry $-\frac{\eta}{2}$ and $M_2 = \mathrm{diag}(1-\eta, 1)$ is invertible), so no coordinate axis is an eigenvector of $P_1$; thus the 1D contracting eigenline $E_1 = \mathrm{span}\{(1, s)^\top\}$ of $P_1$ has finite, nonzero slope $s \neq 0$. By similarity, the contracting eigenlines of $P_2 = M_2 P_1 M_2^{-1}$ and $P_3 = M_2^2 P_1 M_2^{-2}$ are $E_2 = M_2 E_1 = \mathrm{span}\{(1, \frac{s}{1-\eta})^\top\}$ and $E_3 = M_2^2 E_1 = \mathrm{span}\{(1, \frac{s}{(1-\eta)^2})^\top\}$. Since $1 - \eta \in \{-11/10, -9/8\}$ has $|1 - \eta| > 1$, the three slopes $s$, $s/(1-\eta)$, and $s/(1-\eta)^2$ are pairwise distinct, so $E_1, E_2, E_3$ are three distinct 1D lines. Hence `SO` diverges exponentially with probability $1$ for every $x_0 \notin E_1 \cup E_2 \cup E_3$, and diverges in $L^2$ from **every** $x_0 \neq 0$ (since no nonzero vector lies in more than one of $E_1, E_2, E_3$, so at least $4/6$ of the uniform permutations satisfy $\|P_\pi^K x_0\| \to \infty$ exponentially). For `RR` and `SGD`, a strict discrete Lyapunov inequality $P \succ 0$ and $P - \mathcal{T}(P) \succ 0$ implies $\mathcal{T}(P) \preceq (1 - \delta) P$ for some $\delta > 0$, whence $\mathbb{E}[x^{(K)\top} P x^{(K)}] \le (1-\delta)^K x^{(0)\top} P x^{(0)} \to 0$. Conversely, for `SGD` at $\eta = 17/8$, because $M_1, M_2$ are symmetric, $\mathcal{T}_{\mathrm{SGD}}(V_{\mathrm{div}}) \succeq \frac{1001}{1000} V_{\mathrm{div}}$ gives $\mathbb{E}[x_t^\top V_{\mathrm{div}} x_t] = \mathbb{E}[x_{t-1}^\top \mathcal{T}_{\mathrm{SGD}}(V_{\mathrm{div}}) x_{t-1}] \ge \frac{1001}{1000}\mathbb{E}[x_{t-1}^\top V_{\mathrm{div}} x_{t-1}]$, so by induction $\mathbb{E}[x_t^\top V_{\mathrm{div}} x_t] \ge (1001/1000)^t (x_0^\top V_{\mathrm{div}} x_0) \to +\infty$ for every $x_0 \neq 0$. All exact matrix entries and pivoted `LDL^T` PSD factorizations of $P_{\mathrm{RR}}^{(1)}, P_{\mathrm{RR}}^{(1)} - \mathcal{T}_{\mathrm{RR}}(P_{\mathrm{RR}}^{(1)}), P_{\mathrm{SGD}}^{(1)}, P_{\mathrm{SGD}}^{(1)} - \mathcal{T}_{\mathrm{SGD}}(P_{\mathrm{SGD}}^{(1)}), P_{\mathrm{RR}}^{(2)}, P_{\mathrm{RR}}^{(2)} - \mathcal{T}_{\mathrm{RR}}(P_{\mathrm{RR}}^{(2)}), V_{\mathrm{div}}$, and $\mathcal{T}_{\mathrm{SGD}}(V_{\mathrm{div}}) - \frac{1001}{1000}V_{\mathrm{div}}$ are verified identically over $\mathbb{Q}$ in `verify.py`. $\square$

---

## 3. Theorem 2 — Exact Rational Stationary MSE Laws, Universal $h = 1$ Reversal, Even/Odd Parity Pole Cancellation, and Heterogeneous Mean-Bias Floors

### Theorem 2
1. **(Exact Distribution-Free Stationary MSE on Homogeneous Finite Sums in Arbitrary Dimension $d$.)** Let $n \ge 2$, $L > 0$, and $f_i(x) = \frac{L}{2}\|x\|^2 - \langle b_i, x \rangle$ on $\mathbb{R}^d$ where $b_1, \dots, b_n \in \mathbb{R}^d$ satisfy $\sum_{i=1}^n b_i = 0$ and $\frac{1}{n}\sum_{i=1}^n \|b_i\|^2 = \sigma^2 > 0$ (so $x_\star = 0$ and $F(x) = \frac{L}{2}\|x\|^2$). For every $h = \eta L \in (0, 2)$ ($r := 1 - h \in (-1, 1)$), the stationary mean-square errors $\mathrm{MSE}_{\mathrm{Alg}} := \lim_{K \to \infty} \mathbb{E}[\|x^{(K)}\|^2]$ depend on $(b_1, \dots, b_n)$ **only** through $\sigma^2$ and are given by the exact rational laws:
   $$
   \mathrm{MSE}_{\mathrm{SGD}}(h) = \frac{\sigma^2}{L^2}\,\frac{1 - r}{1 + r} = \frac{\sigma^2}{L^2}\,\frac{h}{2 - h}, \tag{3.1}
   $$
   $$
   \mathrm{MSE}_{\mathrm{RR}}(h, n) = \frac{\sigma^2}{L^2(n - 1)}\left(\frac{n(1 - r)}{1 + r} - \frac{1 - r^n}{1 + r^n}\right), \tag{3.2}
   $$
   $$
   \mathrm{MSE}_{\mathrm{SO}}(h, n) = \frac{1 + r^n}{1 - r^n}\,\mathrm{MSE}_{\mathrm{RR}}(h, n) = \frac{\sigma^2}{L^2(n - 1)}\left(\frac{n(1 - r)(1 + r^n)}{(1 + r)(1 - r^n)} - 1\right), \tag{3.3}
   $$
   with exact objective suboptimality $\mathbb{E}[F(x_\infty) - F(x_\star)] = \frac{L}{2}\mathrm{MSE}_{\mathrm{Alg}}$. (Formula (3.2) at $L = 1$ matches Ying, Yuan, Vlaski, and Sayed 2019, Eq. (59), and the shared-Hessian stationary variance representations match Domingo-Enrich 2022, `arXiv:2206.00632v1`.) As $h \to 0^+$ at fixed $n$, they exhibit an exact three-tier order separation:
   $$
   \mathrm{MSE}_{\mathrm{RR}}(h, n) = \frac{\sigma^2}{L^2}\left(\frac{n(n+1)}{24}\,h^3 + O(h^4)\right), \quad
   \mathrm{MSE}_{\mathrm{SO}}(h, n) = \frac{\sigma^2}{L^2}\left(\frac{n+1}{12}\,h^2 + O(h^3)\right), \quad
   \mathrm{MSE}_{\mathrm{SGD}}(h) = \frac{\sigma^2}{L^2}\left(\frac{1}{2}\,h + O(h^2)\right). \tag{3.4}
   $$

2. **(Universal `RR`-vs-`SGD` Reversal at $h = 1$ and Exact Even/Odd Parity Phase Diagram for `SO`.)** For every $n \ge 2$ and every $h \in (0, 2)$ ($r = 1 - h \in (-1, 1)$):
   - **Exact `RR`-vs-`SGD` sign-change identity:**
     $$
     \mathrm{MSE}_{\mathrm{RR}}(h, n) - \mathrm{MSE}_{\mathrm{SGD}}(h) = \frac{\sigma^2}{L^2(n - 1)}\cdot\frac{2(r^n - r)}{(1 + r)(1 + r^n)}. \tag{3.5}
     $$
     Hence `RR` strictly beats `SGD` for all $h \in (0, 1)$, all three coincide identically at $h = 1$ ($\mathrm{MSE}_{\mathrm{RR}} = \mathrm{MSE}_{\mathrm{SO}} = \mathrm{MSE}_{\mathrm{SGD}} = \sigma^2/L^2$), and **`SGD` strictly beats `RR` for every $n \ge 2$ and every $h \in (1, 2)$**.
   - **Exact `SO`-vs-`SGD` factorization and parity dichotomy:**
     $$
     \mathrm{MSE}_{\mathrm{SO}}(h, n) - \mathrm{MSE}_{\mathrm{SGD}}(h) = \frac{\sigma^2}{L^2(n - 1)}\cdot\frac{-2 r (1 - r)^2 P_n(r)}{(1 + r)(1 - r^n)}, \qquad P_n(r) := \sum_{k=0}^{n-2}(k + 1) r^k, \tag{3.6}
     $$
     where $(1 - r)^2 P_n(r) = 1 - n r^{n-1} + (n - 1) r^n$.
     - **Even $n = 2m \ge 2$:** Writing $r = -u$ ($u \in (0, 1)$), $(1 + u)^2 P_{2m}(-u) = 1 + 2m u^{2m-1} + (2m - 1) u^{2m} > 1 > 0$. Thus the phase ordering is strictly **`RR < SO < SGD`** on $h \in (0, 1)$ and strictly **`SGD < RR < SO`** on $h \in (1, 2)$, with $\mathrm{MSE}_{\mathrm{SO}}$ diverging as a **double pole** $\frac{4\sigma^2}{L^2(n-1)(2-h)^2} + O((2-h)^{-1})$ as $h \to 2^-$ while `SGD` and `RR` diverge as simple poles $\Theta((2-h)^{-1})$.
     - **Odd $n = 2m + 1 \ge 3$:** $(1 + u)^2 P_{2m+1}(-u) = 1 - (2m+1) u^{2m} - 2m u^{2m+1}$ is strictly decreasing on $[0, 1]$ from $+1$ to $-4m$, yielding a **unique second crossover** $h_{\mathrm{SO}}^{\mathrm{cross}}(n) := 1 + u_\star(n) \in (1, 2)$ (for $n = 3$, exact rational $u_\star(3) = 1/2$, $h_{\mathrm{SO}}^{\mathrm{cross}}(3) = 3/2$) and **three strict phases** on $(0, 2)$:
       - $h \in (0, 1)$: **`RR < SO < SGD`**,
       - $h \in (1, 1 + u_\star(n))$: **`SGD < SO < RR`**,
       - $h \in (1 + u_\star(n), 2)$: **`SO < SGD < RR`**.
       Moreover, the pole $(1 + r)$ cancels identically with $1 + r^{2m+1}$, yielding the **exact finite boundary limit**:
       $$
       \lim_{h \to 2^-} \mathrm{MSE}_{\mathrm{SO}}(h, 2m + 1) = (2m + 2)\frac{\sigma^2}{L^2} = (n + 1)\frac{\sigma^2}{L^2} \;<\; \infty, \tag{3.7}
       $$
       while both $\mathrm{MSE}_{\mathrm{SGD}}$ and $\mathrm{MSE}_{\mathrm{RR}}$ explode to $+\infty$ as $\Theta((2-h)^{-1})$!

3. **(Heterogeneous-Curvature Nonzero Mean-Bias Floor, Order Degradation $\Theta(h^3) \to \Theta(h^2)$, and Exact `FlipFlop`/`RR`/`SO` Variance Progression.)** On the 1D heterogeneous two-component quadratic $f_1(x) = \frac{L}{2}x^2 - g x$, $f_2(x) = \frac{\mu}{2}x^2 + g x$ ($0 < \mu < L$, $q = \mu/L = 1/\kappa$, $g > 0$, $x_\star = 0$, $P = (1 - h)(1 - q h)$):
   - For $0 < h < h_{\mathrm{SGD}}(\kappa)$, `SGD` is asymptotically unbiased ($\mathbb{E}[x_\infty^{\mathrm{SGD}}] = 0$) with
     $$
     \mathrm{MSE}_{\mathrm{SGD}}(h, q) = \frac{g^2}{L^2}\cdot\frac{2 h}{2(1 + q) - h(1 + q^2)}. \tag{3.8}
     $$
   - For every $h \in \mathcal{I}(\kappa)$ ($|P| < 1$), cyclic `IG` has exact fixed points $x_\infty(1, 2) = -\frac{g}{L}\frac{q h^2}{1 - P}$ (high curvature first) and $x_\infty(2, 1) = +\frac{g}{L}\frac{h^2}{1 - P}$ (low curvature first), giving the exact $\kappa^2$-separation
     $$
     \frac{\mathrm{MSE}_{\mathrm{IG}}(2, 1)}{\mathrm{MSE}_{\mathrm{IG}}(1, 2)} = \kappa^2 \qquad \forall h \in \mathcal{I}(\kappa). \tag{3.9}
     $$
   - `RR`, `SO`, and phase-averaged `FlipFlop` (where deterministic `FlipFlop` converges to a 2-epoch limit cycle $\{x_{\mathrm{even}}, x_{\mathrm{odd}}\}$ with generally distinct phases, and we define its stationary mean and MSE by the 2-epoch phase average $\overline{m}_{\mathrm{FF}} := \frac{x_{\mathrm{even}} + x_{\mathrm{odd}}}{2}$ and $\mathrm{MSE}_{\mathrm{FF}} := \frac{x_{\mathrm{even}}^2 + x_{\mathrm{odd}}^2}{2}$, equivalently the expectation under a uniform random starting phase) all share the **identical nonzero asymptotic mean bias** (specializing at $L = 2, \mu = 1, g = 1$ to Mazzini `doi:10.5281/zenodo.22974195`, Eq. (3), while Proposition 1 therein gives the general small-step expansion)
     $$
     m_{\mathrm{RR}}(h, q) = \frac{g}{L}\cdot\frac{h^2(1 - q)}{2(1 - P)} = \frac{g}{L}\cdot\frac{h(1 - q)}{2(1 + q - q h)} \neq 0, \tag{3.10}
     $$
     and their stationary MSEs decompose with the exact same mean term $m_{\mathrm{RR}}^2$ plus excess variances forming an **exact geometric progression** with ratio $\frac{1 + P}{1 - P}$:
     $$
     \mathrm{MSE}_{\mathrm{FF}} = m_{\mathrm{RR}}^2 + \frac{V}{(1 + P)^2}, \qquad
     \mathrm{MSE}_{\mathrm{RR}} = m_{\mathrm{RR}}^2 + \frac{V}{1 - P^2}, \qquad
     \mathrm{MSE}_{\mathrm{SO}} = m_{\mathrm{RR}}^2 + \frac{V}{(1 - P)^2}, \qquad
     V := \frac{g^2}{L^2}\cdot\frac{h^4(1 + q)^2}{4}. \tag{3.11}
     $$
     Consequently:
     - **Order degradation:** As $h \to 0^+$, $\mathrm{MSE}_{\mathrm{RR}} = \frac{g^2}{L^2}\left(\frac{\kappa - 1}{2(\kappa + 1)}\right)^2 h^2 + O(h^3)$ degrades from $\Theta(h^3)$ to $\Theta(h^2)$ solely due to $m_{\mathrm{RR}}^2$, with exact limiting small-step ratio $\lim_{h \to 0^+} \frac{\mathrm{MSE}_{\mathrm{RR}}(h, q)}{\mathrm{MSE}_{\mathrm{IG}}(1, 2)(h, q)} = \frac{(\kappa - 1)^2}{4}$ (so optimal cyclic `IG(1, 2)` beats `RR` by $\Theta(\kappa^2)$ for all $\kappa > 3$; at $\kappa = 3$ the **limiting small-step ratio** equals $1$, while at every positive stable $h > 0$ the positive variance term $V/(1 - P^2) > 0$ keeps $\mathrm{MSE}_{\mathrm{RR}}/\mathrm{MSE}_{\mathrm{IG}}(1, 2) > 1$ strictly; and `RR` beats `IG(1, 2)` for sufficiently small $h$ whenever $1 < \kappa < 3$, e.g., limiting ratio $1/4$ at $\kappa = 2$).
     - **Exact three-way variance inversion at $P = 0$:** `FF < RR < SO` whenever $P > 0$ ($h \in (0, 1) \cup (\kappa, \kappa + 1)$), `FF = RR = SO` when $P = 0$ ($h \in \{1, \kappa\}$), and **`SO < RR < FF`** whenever $P < 0$ ($h \in (1, \kappa) \cap \mathcal{I}(\kappa)$), where at $h = 2$ (for $\kappa > 2$, $P = -(1 - 2/\kappa)$, $1 - P = 2(1 - q)$, $1 + P = 2q$) `FlipFlop` suffers resonant $\Theta(\kappa^2)$ blowup:
       $$
       \mathrm{MSE}_{\mathrm{FF}}(2, q) = \frac{g^2}{L^2}\left(1 + \frac{(1 + q)^2}{q^2}\right) = \frac{g^2}{L^2}\big(\kappa^2 + 2\kappa + 2\big) = \Theta(\kappa^2), \tag{3.12}
       $$
       versus $\mathrm{MSE}_{\mathrm{SO}}(2, q) = \frac{g^2}{L^2}\cdot\frac{2(1+q^2)}{(1-q)^2} = O(1)$!

### Proof of Theorem 2
*(Part 1.)* Under `SGD`, $x_{t+1} = r x_t + \eta b_{i_t}$ with $\mathbb{E}[b_i] = 0$, $\mathbb{E}[\|b_i\|^2] = \sigma^2$, so $\mathbb{E}[\|x_{t+1}\|^2] = r^2 \mathbb{E}[\|x_t\|^2] + \eta^2 \sigma^2$, giving $\mathrm{MSE}_{\mathrm{SGD}} = \frac{\eta^2\sigma^2}{1 - r^2} = \frac{\sigma^2}{L^2}\frac{h^2}{h(2-h)} = \frac{\sigma^2}{L^2}\frac{1-r}{1+r}$.

For any permutation $\pi \in S_n$, one epoch yields $x^{(k+1)} = r^n x^{(k)} + \eta B_\pi$, where $B_\pi := \sum_{t=1}^n r^{n-t} b_{\pi(t)}$. Since $\pi \sim \mathrm{Unif}(S_n)$ and $\sum_{i=1}^n b_i = 0$, we have $\mathbb{E}_\pi[B_\pi] = 0$, $\mathbb{E}_\pi[\|b_{\pi(t)}\|^2] = \sigma^2$, and for every $t \neq s$,
$$
\mathbb{E}_\pi[\langle b_{\pi(t)}, b_{\pi(s)} \rangle] = \frac{1}{n(n - 1)}\sum_{i \neq j} \langle b_i, b_j \rangle = \frac{1}{n(n - 1)}\left(\left\|\sum_{i=1}^n b_i\right\|^2 - \sum_{i=1}^n \|b_i\|^2\right) = -\frac{\sigma^2}{n - 1}.
$$
Let $S_1 := \sum_{j=0}^{n-1} r^j = \frac{1 - r^n}{1 - r}$ and $S_2 := \sum_{j=0}^{n-1} r^{2j} = \frac{1 - r^{2n}}{1 - r^2}$. Expanding $\|B_\pi\|^2$ yields
$$
\mathbb{E}_\pi[\|B_\pi\|^2] = \sigma^2 S_2 - \frac{\sigma^2}{n - 1}\big(S_1^2 - S_2\big) = \frac{\sigma^2}{n - 1}\big(n S_2 - S_1^2\big). \tag{3.13}
$$
Under `RR`, $\pi_k$ is independent of $x^{(k)}$ and $\mathbb{E}[B_{\pi_k}] = 0$, so $\mathbb{E}[\|x^{(k+1)}\|^2] = r^{2n}\mathbb{E}[\|x^{(k)}\|^2] + \eta^2\mathbb{E}_\pi[\|B_\pi\|^2]$, giving
$$
\mathrm{MSE}_{\mathrm{RR}}(h, n) = \frac{\eta^2 \mathbb{E}_\pi[\|B_\pi\|^2]}{1 - r^{2n}} = \frac{\eta^2 \sigma^2}{n - 1}\left(\frac{n}{1 - r^2} - \frac{1 - r^n}{(1 + r^n)(1 - r)^2}\right) = \frac{\sigma^2}{L^2(n - 1)}\left(\frac{n(1 - r)}{1 + r} - \frac{1 - r^n}{1 + r^n}\right),
$$
since $\eta^2 = h^2/L^2 = (1 - r)^2/L^2$ and $1 - r^2 = (1 - r)(1 + r)$. Under `SO`, for fixed $\pi$ the unique epoch fixed point is $x_\infty(\pi) = \frac{\eta B_\pi}{1 - r^n}$, so $\mathrm{MSE}_{\mathrm{SO}}(h, n) = \frac{\eta^2 \mathbb{E}_\pi[\|B_\pi\|^2]}{(1 - r^n)^2} = \frac{1 + r^n}{1 - r^n}\mathrm{MSE}_{\mathrm{RR}}(h, n)$, proving (3.2)–(3.3). For (3.4), write $\frac{1 - r^n}{1 + r^n} = \tanh\!\big(-\frac{n}{2}\ln(1 - h)\big)$; expanding $-\frac{n}{2}\ln(1 - h) = \frac{n}{2}(h + \frac{h^2}{2} + \frac{h^3}{3} + O(h^4))$ and $\tanh(z) = z - \frac{z^3}{3} + O(z^5)$ gives
$$
\frac{1 - r^n}{1 + r^n} = \frac{n}{2}h + \frac{n}{4}h^2 + \frac{n(4 - n^2)}{24}h^3 + O(h^4), \qquad \frac{n h}{2 - h} = \frac{n}{2}h + \frac{n}{4}h^2 + \frac{n}{8}h^3 + O(h^4).
$$
Subtracting and dividing by $n - 1$ gives $\frac{1}{n-1}\cdot\frac{n(n^2 - 1)}{24} h^3 = \frac{n(n+1)}{24} h^3$, and multiplying by $\frac{1 + r^n}{1 - r^n} = \frac{2}{n h} + O(1)$ yields $\frac{n + 1}{12} h^2 + O(h^3)$ for `SO`.

*(Part 2.)* Subtracting (3.1) from (3.2):
$$
\mathrm{MSE}_{\mathrm{RR}} - \mathrm{MSE}_{\mathrm{SGD}} = \frac{\sigma^2}{L^2(n - 1)}\left(\frac{1 - r}{1 + r} - \frac{1 - r^n}{1 + r^n}\right) = \frac{\sigma^2}{L^2(n - 1)}\cdot\frac{2(r^n - r)}{(1 + r)(1 + r^n)}.
$$
For $r \in (0, 1)$, $r^n < r$ so the difference is strictly negative; at $r = 0$ ($h = 1$), $r^n = r = 0$; for $r \in (-1, 0)$, $|r|^n < |r|$ implies $r^n \ge -|r|^n > -|r| = r$, so $r^n - r > 0$ for every $n \ge 2$ (both even and odd). Next, subtracting (3.1) from (3.3) over common denominator $(n-1)(1+r)(1-r^n)$ gives numerator
$$
n(1 - r)(1 + r^n) - (1 + r)(1 - r^n) - (n - 1)(1 - r)(1 - r^n) = 2\big(n r^n - (n - 1) r^{n+1} - r\big) = -2 r\big(1 - n r^{n-1} + (n - 1) r^n\big).
$$
Expanding $(1 - r)^2 \sum_{k=0}^{n-2}(k + 1) r^k = 1 - n r^{n-1} + (n - 1) r^n$ proves (3.6). Substituting $r = -u$ ($u \in (0, 1)$):
- For even $n = 2m$, $(1+u)^2 P_{2m}(-u) = 1 + 2m u^{2m-1} + (2m-1)u^{2m} > 1$, so the sign of (3.6) matches $\mathrm{sgn}(-r) = \mathrm{sgn}(h - 1)$, and as $u \to 1^-$, $1 - u^{2m} \sim 2m(1 - u)$ produces the double pole $\frac{1}{(1-u)^2} = \frac{1}{(2-h)^2}$.
- For odd $n = 2m + 1$, $g_{2m+1}(u) := (1+u)^2 P_{2m+1}(-u) = 1 - (2m+1)u^{2m} - 2m u^{2m+1}$ satisfies $g_{2m+1}(0) = 1$, $g_{2m+1}(1) = -4m < 0$, and $g'_{2m+1}(u) = -2m(2m+1)u^{2m-1}(1+u) < 0$ on $(0, 1)$, so it has a unique root $u_\star(n) \in (0, 1)$. For $n = 3$, $g_3(u) = (1+u)^2(1 - 2u) = 0 \implies u_\star(3) = 1/2$. Finally, for odd $n = 2m + 1$, $\frac{1 + r^n}{1 + r} = \sum_{j=0}^{n-1}(-r)^j \to n$ as $r \to -1^+$, while $\frac{1 - r}{1 - r^n} \to \frac{2}{2} = 1$, giving $\lim_{r \to -1^+} \mathrm{MSE}_{\mathrm{SO}} = \frac{\sigma^2}{L^2(n-1)}(n^2 - 1) = (n + 1)\frac{\sigma^2}{L^2}$.

*(Part 3.)* Under `SGD`, $\mathbb{E}[x_{t+1}] = (1 - \frac{h(1+q)}{2})\mathbb{E}[x_t] + \eta \mathbb{E}[b_i] = (1 - \frac{h(1+q)}{2})\mathbb{E}[x_t]$; since $0 < h < h_{\mathrm{SGD}}(\kappa) = \frac{2(1+q)}{1+q^2} \le \frac{4}{1+q}$, we have $|1 - \frac{h(1+q)}{2}| < 1$ and hence $\mathbb{E}[x_t] \to 0$ ($\mathbb{E}[x_\infty^{\mathrm{SGD}}] = 0$). Taking the exact second-moment expectation over $i_t \in \{1, 2\}$ gives $\mathbb{E}[x_{t+1}^2] = \frac{(1-h)^2 + (1-qh)^2}{2}\mathbb{E}[x_t^2] + \eta g h (q - 1)\mathbb{E}[x_t] + \eta^2 g^2$; since $\rho_{\mathrm{SGD}} = \frac{(1-h)^2 + (1-qh)^2}{2} \in (0, 1)$ and the transient cross-term $\eta g h (q - 1)\mathbb{E}[x_t] \to 0$ exponentially, passing to the $t \to \infty$ limit yields $\mathrm{MSE}_{\mathrm{SGD}} = \frac{\eta^2 g^2}{1 - \rho_{\mathrm{SGD}}}$, which simplifies identically to (3.8). For one epoch of $(1, 2)$ ($L$ first, $\mu$ second): $x_1 = (1-h)x_0 + \eta g$, $x_2 = (1-qh)x_1 - \eta g = P x_0 + B_{12}$ with $B_{12} = -\frac{g}{L} q h^2$. For $(2, 1)$: $x_2 = P x_0 + B_{21}$ with $B_{21} = +\frac{g}{L} h^2$. Dividing by $1 - P$ gives $x_\infty(1, 2)$ and $x_\infty(2, 1)$ and (3.9). Their mean is $\bar{B} = \frac{B_{12}+B_{21}}{2} = \frac{g}{L}\frac{h^2(1-q)}{2}$ and variance is $V = \frac{(B_{21}-B_{12})^2}{4} = \frac{g^2}{L^2}\frac{h^4(1+q)^2}{4}$, giving $m_{\mathrm{RR}} = \frac{\bar{B}}{1 - P}$ (since $1 - P = h(1 + q - q h)$). Since $\mathrm{Var}(x_\infty^{\mathrm{RR}}) = \frac{V}{1 - P^2}$ and $\mathrm{MSE}_{\mathrm{SO}} = \frac{B_{12}^2 + B_{21}^2}{2(1-P)^2} = \frac{\bar{B}^2 + V}{(1-P)^2} = m_{\mathrm{RR}}^2 + \frac{V}{(1-P)^2}$, we obtain the `RR` and `SO` formulas in (3.11). For `FlipFlop` alternating $(1, 2)$ and $(2, 1)$, the unique 2-epoch limit cycle satisfies $x_{\mathrm{even}} = \frac{P B_{12} + B_{21}}{1 - P^2} = m_{\mathrm{RR}} + \frac{B_{21} - B_{12}}{2(1 + P)}$ and $x_{\mathrm{odd}} = \frac{P B_{21} + B_{12}}{1 - P^2} = m_{\mathrm{RR}} - \frac{B_{21} - B_{12}}{2(1 + P)}$; averaging their squares by the parallelogram law gives $\mathrm{MSE}_{\mathrm{FF}} = \frac{x_{\mathrm{even}}^2 + x_{\mathrm{odd}}^2}{2} = m_{\mathrm{RR}}^2 + \frac{V}{(1 + P)^2}$, completing (3.11). Evaluating (3.11) at $h = 2$ (where $P = -(1 - 2q)$, $1 - P = 2(1 - q)$, $1 + P = 2q$, $m_{\mathrm{RR}} = g/L$, $V = 4(1+q)^2 g^2/L^2$) gives $\mathrm{MSE}_{\mathrm{FF}}(2, q) = \frac{g^2}{L^2}(1 + \frac{(1+q)^2}{q^2}) = \frac{g^2}{L^2}(\kappa^2 + 2\kappa + 2)$. $\square$

---

## 4. Theorem 3 — Exact Finite-$n$ Permutation-Order, Alternating Balanced, Thue-Morse Palindromic, and `FlipFlop` Separations & Global Worst-Order Duality

### Theorem 3
1. **(Exact All-$n$, All-$h$ Closed-Form Stationary Formulas on Balanced Sign-Noise Finite Sums.)** Let $n = 2m \ge 2$, $f_i(x) = \frac{L}{2}x^2 - b_i x$ on $\mathbb{R}$ with $m$ entries $+g$ and $m$ entries $-g$ ($\sum b_i = 0$, $\sigma^2 = g^2 > 0$), and $h = \eta L \in (0, 2)$ ($r = 1 - h \in (-1, 1)$). Then:
   - **Grouped order $\pi_{\mathrm{grp}} = (+^m, -^m)$:**
     $$
     x_\infty^{\mathrm{grp}}(h, 2m) = -\frac{g}{L}\,\frac{1 - r^m}{1 + r^m}, \qquad
     |x_{\mathrm{FF}}^{\mathrm{grp}}(h, 2m)| = \frac{g}{L}\,\frac{(1 - r^m)^2}{1 + r^{2m}}. \tag{4.1}
     $$
   - **Prescribed static alternating order $\pi_{\mathrm{alt}} = (+, -)^m$:** (completely independent of $n = 2m$ for cyclic `IG`! Note that online `GraB`, Lu–Guo–De Sa 2022 Algorithm 4, adapts permutations from past gradients; here we analyze the prescribed static cyclic order $\pi_{\mathrm{alt}} = (+, -)^m$ directly without claiming algorithmic equivalence to online `GraB`.)
     $$
     x_\infty^{\mathrm{alt}}(h, 2m) = -\frac{g}{L}\,\frac{h}{2 - h} = -\frac{g}{L}\,\frac{1 - r}{1 + r}, \qquad
     |x_{\mathrm{FF}}^{\mathrm{alt}}(h, 2m)| = \frac{g}{L}\,\frac{h\,|1 - r^{2m}|}{(2 - h)(1 + r^{2m})}. \tag{4.2}
     $$
   - **Static cyclic block-4 palindromic (Thue-Morse) order $\pi_{\mathrm{TM}} = (+, -, -, +)^m$ ($n = 4m \ge 4$):** (equivalently the 2-component alternating order followed by its reverse, repeated $m$ times — completely independent of $n = 4m$, requiring zero randomness and zero epoch-to-epoch reversal!)
     $$
     x_\infty^{\mathrm{TM}}(h, 4m) = \frac{g}{L}\,\frac{h^2}{1 + (1 - h)^2} = \frac{g}{L}\,\frac{h^2}{2 - 2h + h^2}. \tag{4.3}
     $$
     Consequently, as $h \to 0^+$, $\mathrm{MSE}_{\mathrm{TM}} = \frac{g^2}{4 L^2} h^4 + O(h^5)$ achieves **$\Theta(h^4)$**, strictly beating static alternating $\pi_{\mathrm{alt}}$ ($\frac{g^2}{4L^2}h^2$), `SO` ($\Theta(n h^2)$), and even fresh `RR` ($\Theta(n^2 h^3)$)!

2. **(Exact Separation Ratios & Exact Global Worst-Order Duality Across $h = 1$.)** Over all $\binom{2m}{m}$ balanced sign permutations $\pi$ of $(+^m, -^m)$:
   - **Small-step regime $h \in (0, 1)$ ($r \in (0, 1)$):** By the Rearrangement Inequality, $\pi_{\mathrm{grp}}$ (and its reverse) is the **exact global maximizer** of $|x_\infty(\pi)|$, with exact small-step MSE ratios:
     $$
     \lim_{h \to 0^+} \frac{\mathrm{MSE}_{\mathrm{grp}}}{\mathrm{MSE}_{\mathrm{alt}}} = m^2 = \frac{n^2}{4}, \qquad
     \lim_{h \to 0^+} \frac{\mathrm{MSE}_{\mathrm{grp}}}{\mathrm{MSE}_{\mathrm{SO}}} = \frac{3 n^2}{4(n + 1)}, \qquad
     \lim_{h \to 0^+} \frac{\mathrm{MSE}_{\mathrm{SO}}}{\mathrm{MSE}_{\mathrm{alt}}} = \frac{n + 1}{3}. \tag{4.4}
     $$
   - **Large-step regime $h \in (1, 2)$ ($r \in (-1, 0)$): Complete Duality Inversion.** Because the weights $r^{2m - t} = (-1)^{2m - t}|r|^{2m - t}$ alternate in sign, the Rearrangement Inequality **inverts completely**: the static alternating order $\pi_{\mathrm{alt}}$ (and its reverse) becomes the **exact global maximizer (worst-case order)** of $|x_\infty(\pi)|$ over all $\binom{2m}{m}$ balanced sign permutations, exploding as $\mathrm{MSE}_{\mathrm{alt}} = \frac{g^2}{L^2}\left(\frac{h}{2-h}\right)^2 \to +\infty$ as $h \to 2^-$. Meanwhile, for every $n = 4m$, the grouped order $\pi_{\mathrm{grp}}$ satisfies
     $$
     |x_\infty^{\mathrm{grp}}(h, 4m)| = \frac{g}{L}\,\frac{1 - r^{2m}}{1 + r^{2m}} < \frac{g}{L} \qquad \forall h \in (1, 2), \tag{4.5}
     $$
     strictly beating static alternating $\pi_{\mathrm{alt}}$ (e.g. by $25\times$ in MSE at $n = 4, h = 3/2$), `FlipFlop(alt)`, `RR`, and block-4 palindromic $\pi_{\mathrm{TM}}$!

3. **(Exact Non-Commuting $2\times 2$ Interpolating 4-Way Ordering on Rank-1 Kaczmarz.)** Let $n = 2$, $d = 2$, $f_1(x) = \frac{L}{2}(u_1^\top x)^2$, $f_2(x) = \frac{L}{2}(u_2^\top x)^2$ with unit vectors $u_1, u_2 \in \mathbb{R}^2$ satisfying $c := u_1^\top u_2 \in (0, 1)$ (so $\bar{A} = \frac{L}{2}(u_1 u_1^\top + u_2 u_2^\top)$ has eigenvalues $\frac{L}{2}(1 \pm c)$). At $\eta = 1/L$ ($h = 1$), the exact per-epoch asymptotic $L^2$ contraction factors satisfy the strict four-way hierarchy:
   $$
   \rho_{\mathrm{IG}}^2 = \rho_{\mathrm{SO}}^2 = c^4 \;<\; \rho_{\mathrm{RR}} = c^2\,\frac{1 + c^2}{2} \;<\; \rho_{\mathrm{FlipFlop}} = c^2 \;<\; \rho_{\mathrm{SGD}}^2 = \left(\frac{1 + c^2}{2}\right)^2. \tag{4.6}
   $$
   In particular, $\rho_{\mathrm{RR}} = \sqrt{\rho_{\mathrm{IG}}^2 \cdot \rho_{\mathrm{SGD}}^2}$ is the **exact geometric mean** of `IG`/`SO` and `SGD`, whereas `FlipFlop` is strictly slower than both `IG` and `RR` (because reversing the permutation repeats the orthogonal projection $M_2^2 = M_2$ across the epoch boundary!).

### Proof of Theorem 3
*(Part 1.)* Setting $g/L = 1$ by homogeneity, for $\pi_{\mathrm{grp}}$:
$$
B_{\mathrm{grp}} = \sum_{t=1}^{m} r^{2m-t} - \sum_{t=m+1}^{2m} r^{2m-t} = (r^m - 1)\frac{1 - r^m}{1 - r} = -\frac{(1 - r^m)^2}{h}.
$$
Hence $x_\infty^{\mathrm{grp}} = \frac{h B_{\mathrm{grp}}}{1 - r^{2m}} = -\frac{(1 - r^m)^2}{(1 - r^m)(1 + r^m)} = -\frac{1 - r^m}{1 + r^m}$. Since $\pi_{\mathrm{grp}}^{\mathrm{rev}} = -\pi_{\mathrm{grp}}$ gives $B_{\mathrm{grp,rev}} = -B_{\mathrm{grp}}$, under the Section 1 phase convention (even epochs apply $\pi_{\mathrm{grp}}$, odd epochs apply $\pi_{\mathrm{grp}}^{\mathrm{rev}}$), the 2-epoch `FlipFlop` limit cycle satisfies $x_{\mathrm{odd}} = r^{2m} x_{\mathrm{even}} + h B_{\mathrm{grp}}$ and $x_{\mathrm{even}} = r^{2m} x_{\mathrm{odd}} - h B_{\mathrm{grp}}$, giving $x_{\mathrm{odd}} = -x_{\mathrm{even}} = \frac{h B_{\mathrm{grp}}}{1 + r^{2m}}$, proving (4.1). For $\pi_{\mathrm{alt}}$:
$$
B_{\mathrm{alt}} = \sum_{j=0}^{m-1} (r^{2j+1} - r^{2j}) = -(1 - r)\frac{1 - r^{2m}}{1 - r^2} = -\frac{1 - r^{2m}}{1 + r},
$$
so $x_\infty^{\mathrm{alt}} = \frac{h B_{\mathrm{alt}}}{1 - r^{2m}} = -\frac{h}{1 + r} = -\frac{h}{2 - h}$, and $B_{\mathrm{alt,rev}} = -B_{\mathrm{alt}}$ gives $|x_{\mathrm{FF}}^{\mathrm{alt}}| = \frac{h|B_{\mathrm{alt}}|}{1 + r^{2m}}$, proving (4.2). For $\pi_{\mathrm{TM}} = (+,-,-,+)^m$ with $n = 4m$: each 4-block contributes $r^3 - r^2 - r + 1 = (1 - r)^2(1 + r) = h^2(2 - h)$, so
$$
B_{\mathrm{TM}} = h^2(2 - h)\frac{1 - r^{4m}}{1 - r^4}.
$$
Using $1 - r^4 = (1 - r)(1 + r)(1 + r^2) = h(2 - h)(1 + r^2)$, we obtain $x_\infty^{\mathrm{TM}} = \frac{h B_{\mathrm{TM}}}{1 - r^{4m}} = \frac{h^3(2 - h)}{h(2 - h)(1 + r^2)} = \frac{h^2}{1 + (1 - h)^2}$, proving (4.3).

*(Part 2.)* For any permutation $\pi$ of $(+^m, -^m)$, $|x_\infty(\pi)| = \frac{h}{|1 - r^{2m}|}\left|\sum_{t=1}^{2m} w_t s_t\right|$ with $w_t = r^{2m-t}$ and $s_t \in \{+1, -1\}$, $\sum_{t=1}^{2m} s_t = 0$.
- When $r \in (0, 1)$, $0 < w_1 < w_2 < \dots < w_{2m}$ is strictly increasing. By the Rearrangement Inequality, $\sum w_t s_t$ is maximized when the $m$ largest weights $w_{m+1}, \dots, w_{2m}$ carry $+1$ and the $m$ smallest carry $-1$ (i.e. $\pi_{\mathrm{grp}}^{\mathrm{rev}}$, with minimum at $\pi_{\mathrm{grp}}$), so $\max_\pi |x_\infty(\pi)| = |x_\infty^{\mathrm{grp}}|$. Expanding (4.1), (4.2), and (3.4) as $h \to 0^+$ gives $|x_\infty^{\mathrm{grp}}| = \frac{m}{2}h + O(h^2)$, $|x_\infty^{\mathrm{alt}}| = \frac{1}{2}h + O(h^2)$, and $\mathrm{MSE}_{\mathrm{SO}} = \frac{2m+1}{12}h^2 + O(h^3)$, yielding (4.4).
- When $r \in (-1, 0)$, the weights alternate strictly in sign: $w_{2m - 2j} = +|r|^{2j} > 0$ for all $j = 0, \dots, m - 1$ (exactly $m$ positive weights) and $w_{2m - 2j - 1} = -|r|^{2j+1} < 0$ for all $j = 0, \dots, m - 1$ (exactly $m$ negative weights). Hence $\left|\sum_{t=1}^{2m} w_t s_t\right| \le \sum_{t=1}^{2m} |w_t| = \sum_{k=0}^{2m-1}|r|^k = \frac{1 - |r|^{2m}}{1 - |r|} = \frac{1 - r^{2m}}{1 + r}$, with equality **if and only if** $s_t = \pm \mathrm{sgn}(w_t)$ for all $t$, which is uniquely $\pi_{\mathrm{alt}}$ (and $\pi_{\mathrm{alt}}^{\mathrm{rev}}$)! For $n = 4m$, $r^{2m} = |r|^{2m} \in (0, 1)$, giving (4.5).

*(Part 3.)* In the eigenbasis of $\bar{A}$, write $u_1 = (\cos\alpha, \sin\alpha)^\top$ and $u_2 = (\cos\alpha, -\sin\alpha)^\top$ with $p := \cos^2\alpha = \frac{1+c}{2}$, $q := \sin^2\alpha = \frac{1-c}{2}$, so $p - q = c$, $p + q = 1$, and $p^2 + q^2 = \frac{1+c^2}{2}$. At $h = 1$, $M_i = I - u_i u_i^\top$ are orthogonal projections onto $u_i^\perp$.
- **`IG`/`SO`:** $M_2 M_1$ maps $u_1 \mapsto 0$ and $u_1^\perp \mapsto c\, u_2^\perp$ (up to sign), so its eigenvalues are $0$ and $c^2$, giving $\rho_{\mathrm{IG}}^2 = \rho_{\mathrm{SO}}^2 = c^4$.
- **`FlipFlop`:** The 2-epoch super-cycle is $M_1 M_2 M_2 M_1 = M_1 M_2 M_1$ (since $M_2^2 = M_2$). Since $M_1 M_2 M_1$ is symmetric PSD with eigenvalues $0$ and $c^2$, the 2-epoch squared norm contraction is $c^4$, hence per 1 epoch $\rho_{\mathrm{FlipFlop}} = \sqrt{c^4} = c^2$.
- **`SGD`:** On diagonal matrices $X = \mathrm{diag}(x, y)$ (preserved by reflection symmetry $e_2 \mapsto -e_2$), $\mathcal{T}_{\mathrm{SGD}}$ acts by the rank-1 matrix $B_{\mathrm{SGD}} = \begin{pmatrix} q^2 & pq \\ pq & p^2 \end{pmatrix}$ with eigenvalues $0$ and $p^2 + q^2 = \frac{1+c^2}{2}$; on the off-diagonal subspace $E_{12} = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$, direct multiplication gives $\mathcal{T}_{\mathrm{SGD}}(E_{12}) = 2pq\, E_{12}$ (strictly subdominant since $2pq = \frac{1 - c^2}{2} < \frac{1 + c^2}{2}$ for all $c \in (0, 1)$). Hence $\rho(\mathcal{T}_{\mathrm{SGD}}) = \frac{1+c^2}{2}$ and per 2-step epoch $\rho_{\mathrm{SGD}}^2 = \left(\frac{1+c^2}{2}\right)^2$.
- **`RR`:** Direct multiplication at $h = 1$ gives $M_2 M_1 = c \begin{pmatrix} -q & \sqrt{pq} \\ -\sqrt{pq} & p \end{pmatrix}$ (and $M_1 M_2$ flips the sign of $\sqrt{pq}$), so on diagonal matrices $\mathcal{T}_{\mathrm{RR}}$ acts by the rank-1 matrix $B_{\mathrm{RR}} = c^2 \begin{pmatrix} q^2 & pq \\ pq & p^2 \end{pmatrix}$ with eigenvalues $0$ and $c^2(p^2 + q^2) = c^2\frac{1+c^2}{2}$, while on $E_{12}$ it satisfies $\mathcal{T}_{\mathrm{RR}}(E_{12}) = -2 c^2 pq\, E_{12}$ (strictly subdominant in magnitude since $2 c^2 pq = c^2\frac{1 - c^2}{2} < c^2\frac{1 + c^2}{2}$ for all $c \in (0, 1)$). Since $0 < c^2 < \frac{1+c^2}{2} < 1$ for all $c \in (0, 1)$, (4.6) holds strictly. $\square$

---

## 5. Theorem 4 — Exact Interpolating Finite-Sum PEP `LDL^T` Certificates, Four-Phase Ordering on a Single $\frac{1}{2}\mathbb{Z}$ Family, Zero-Gap Intra-Epoch Ceiling $\Lambda_n(h)$, and Full-Epoch Rebound Witness

### Theorem 4
1. **(Exact `LDL^T`-Certified 1-Epoch Contraction on Interpolating $\mathcal{F}_{\mu, L}$ Finite Sums.)** Let $f_1, \dots, f_n \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ ($0 \le \mu < L$) share a minimizer $x_\star$ ($\nabla f_i(x_\star) = 0$). For every $\eta > 0$, define $\rho_1(\eta; \mu, L) := \max(|1 - \eta \mu|, |1 - \eta L|)$. Then an exact rank-at-most-1 `LDL^T` PEP Gram certificate (rank $0$ at $\eta = \frac{2}{L+\mu}$ and rank $1$ away from it; recovering the classical 1-step factor of Lessard, Recht, and Packard 2016 and `PEPit`'s `gradient_descent_contraction.py`) proves the sharp 1-step bound $\|x - \eta \nabla f_i(x) - x_\star\|^2 \le \rho_1(\eta; \mu, L)^2 \|x - x_\star\|^2$, and composing $n$ steps yields for **every** permutation $\pi \in S_n$ (`IG`, `SO`, `RR`) and for `SGD` in expectation:
   $$
   \mathbb{E}\big[\|x^{(1)} - x_\star\|^2\big] \;\le\; \rho_1(\eta; \mu, L)^{2n} \|x^{(0)} - x_\star\|^2, \tag{5.1}
   $$
   with equality attained on $f_1 = \dots = f_n = \frac{\mu}{2}\|x\|^2$ (for $\eta \le \frac{2}{L+\mu}$) and $f_1 = \dots = f_n = \frac{L}{2}\|x\|^2$ (for $\eta \ge \frac{2}{L+\mu}$).

2. **(All Four Strict `IG`/`RR`/`SGD` $L^2$ Orderings on a Single 3-Matrix $\frac{1}{2}\mathbb{Z}$ Interpolating Quadratic Inside $h \in (0, 2)$.)** Consider $n = 3$, $d = 2$, $L = 1$:
   $$
   f_1(x, y) = \frac{1}{2}x^2, \qquad f_2(x, y) = \frac{1}{2}y^2, \qquad f_3(x, y) = \frac{1}{4}(x + y)^2. \tag{5.2}
   $$
   Every $f_i \in \mathcal{F}_{0, 1}(\mathbb{R}^2)$ is smooth convex and interpolating ($x_\star = 0$), and $F = \frac{1}{3}(f_1 + f_2 + f_3) \in \mathcal{F}_{1/3, 2/3}(\mathbb{R}^2)$ has condition number $\kappa = 2$. Then:
   - Every single permutation $\pi \in S_3$ has exact epoch eigenvalues $\{1 - h, (1 - h)^2\}$, so $\rho_{\mathrm{IG}}^2(h) = \rho_{\mathrm{SO}}^2(h) = (1 - h)^2$ for all $h \in (0, 2)$ (with exact nilpotent termination in **at most** 2 epochs at $h = 1$: all six permutations satisfy $P_\pi^2 = 0$, while those with a zero epoch matrix terminate in 1 epoch).
   - In the symmetry-adapted basis $\big(E_+ = \frac{1}{2}\binom{1\;1}{1\;1},\; E_- = \frac{1}{2}\binom{1\;-1}{-1\;1},\; E_\times = \binom{1\;0}{0\;-1}\big)$, both $\mathcal{T}_{\mathrm{SGD}}$ and $\mathcal{T}_{\mathrm{RR}}$ block-diagonalize over $\mathbb{Q}$ into a symmetric $2\times 2$ block $B(h)$ plus a $1\times 1$ block, with exact closed forms:
     $$
     B_{\mathrm{SGD}}(h) = \frac{1}{6}\begin{pmatrix} 6 - 8h + 3h^2 & h^2 \\ h^2 & 6 - 4h + h^2 \end{pmatrix}, \qquad
     \rho_{\mathrm{SGD}}(h) = 1 - h + \frac{h^2}{3} + \frac{h}{6}\sqrt{2\big((h - 1)^2 + 1\big)}, \tag{5.3}
     $$
     and $B_{\mathrm{RR}}(1 - r) = \frac{1}{48}\begin{pmatrix} 1 - 6r + 7r^2 + 4r^3 + 39r^4 + 2r^5 + r^6 & 1 - 2r - r^2 + 4r^3 - r^4 - 2r^5 + r^6 \\ 1 - 2r - r^2 + 4r^3 - r^4 - 2r^5 + r^6 & 1 + 2r + 39r^2 + 4r^3 + 7r^4 - 6r^5 + r^6 \end{pmatrix}$.
   - As $h$ varies strictly inside the standard stable range $(0, 2)$, **all four distinct strict $L^2$-rate orderings** occur on this single interpolating quadratic:
     - **$h = 1$:** $\rho_{\mathrm{IG}}^2 = \rho_{\mathrm{SO}}^2 = 0 < \rho_{\mathrm{RR}} = \frac{1}{24} < \rho_{\mathrm{SGD}}^3 = \left(\frac{2 + \sqrt{2}}{6}\right)^3 \approx 0.1843$ (**`IG = SO < RR < SGD`**).
     - **$h = 3/2$:** $\rho_{\mathrm{RR}} = \frac{187 + \sqrt{1305}}{1024} \approx 0.2179 < \rho_{\mathrm{IG}}^2 = \frac{1}{4} < \rho_{\mathrm{SGD}}^3 = \left(\frac{2 + \sqrt{10}}{8}\right)^3 \approx 0.2687$ (**`RR < IG = SO < SGD`**).
     - **$h = 8/5$:** $\rho_{\mathrm{RR}} \approx 0.3065 < \rho_{\mathrm{SGD}}^3 \approx 0.3330 < \rho_{\mathrm{IG}}^2 = \frac{9}{25} = 0.36$ (**`RR < SGD < IG = SO`**).
     - **$h = 9/5$:** $\rho_{\mathrm{SGD}}^3 = \left(\frac{14 + 3\sqrt{82}}{50}\right)^3 \approx 0.5581 < \rho_{\mathrm{RR}} \approx 0.5720 < \rho_{\mathrm{IG}}^2 = \frac{16}{25} = 0.64$ (**`SGD < RR < IG = SO`**), establishing an explicit instance-specific asymptotic expected last-iterate $L^2$ dominance of `SGD` over `RR` inside $(0, 2/L)$ (complementing De Sa 2020 and the distinct discussion of De Sa's instance at $1/\hat{L}$ in Liu `arXiv:2611.07406v1`, Section 3.3).

3. **(Zero-Gap Exact 1-Step Intra-Epoch Objective Rebound Ceiling $\Lambda_n(h)$ for $d \ge 2$ and Full-Epoch Rebound Witness $1 + h^4$.)**
   - **Exact 1-step intra-epoch PEP ceiling:** For **every** $n \ge 2$, **every** $h = \eta L > 0$, **every** dimension $d \ge 1$, and **every** interpolating finite sum $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathbb{R}^d)$ with $\nabla f_i(x_\star) = 0$ and $F(x_0) > F(x_\star)$, the exact upper bound
     $$
     \frac{F(x_0 - \eta \nabla f_1(x_0)) - F(x_\star)}{F(x_0) - F(x_\star)} \;\le\; \Lambda_n(h) := 1 + \frac{h(n h - 2)}{2} + \frac{h}{2}\sqrt{(n h - 2)^2 + 4(n - 1)} \tag{5.4}
     $$
     holds (certified by an exact $(n - 1)$-rank `LDL^T` sum-of-squares PEP proof), and for **every dimension $d \ge 2$** the supremum equals $\Lambda_n(h)$ with zero gap (attained as $s \to 0^+$ on the 2D interpolating quadratic $f_1(x, y) = \frac{L}{2}x^2$, $f_2 = \dots = f_n = \frac{L}{2}(c x + s y)^2$, $c^2 + s^2 = 1$). In particular, at $\eta = 1/L$ ($h = 1$), $\Lambda_n(1) = n$ is the exact sharp integer ceiling for all $d \ge 2$ and $n \ge 2$ (whereas in $d = 1$ at $h = 1$, convexity and $L$-smoothness place $x_0 - \nabla f_1(x_0)/L$ on the segment between $x_0$ and $x_\star$, bounding the 1D ratio by $1 < n$, attained by $f_1 \equiv 0$).
   - **Full-epoch ($n = 2$) objective rebound witness (lower bound):** Even after a full epoch ($n = 2$), on the 2D interpolating quadratic $f_1(x, y) = \frac{L}{2}(c x + s y)^2$, $f_2(x, y) = \frac{L}{2}(c x - s y)^2$ starting at the specific initialization $x_0 = (0, 1)$, the end-of-epoch objective ratio satisfies
     $$
     \lim_{s \to 0^+} \frac{F(x^{(1)}) - F(x_\star)}{F(x^{(0)}) - F(x_\star)} = 1 + h^4 \qquad \forall h \in (0, 2) \tag{5.5}
     $$
     (reaching $2$ at $\eta = 1/L$ and $17$ as $\eta \to (2/L)^-$, with explicit rational witness $(c, s) = (40/41, 9/41)$ giving $F(x^{(1)})/F(x^{(0)}) > 1.47$ at $h = 1$ and $> 8.23$ at $h = 9/5$). Note that (5.5) is an explicit lower bound for $x_0 = (0, 1)$, **not** a universal full-epoch ceiling: other initializations on the same family achieve strictly larger ratios (e.g., at $h = 9/5$ with $(c, s) = (999999, 2000)/1000001$ and $(c x_0, s y_0) = (1/10, 1)$, the ratio exceeds $11.79 > 1 + (9/5)^4 = 11.4976$).

### Proof of Theorem 4
*(Part 1.)* For $f_i \in \mathcal{F}_{\mu, L}$ with $\nabla f_i(x_\star) = 0$, the Taylor-Hendrickx-Glineur co-coercivity inequality between $x$ and $x_\star$ reads
$$
C_i := (L + \mu)\langle g_i, r \rangle - \mu L \|r\|^2 - \|g_i\|^2 \ge 0, \qquad r := x - x_\star.
$$
Set $\rho = \rho_1(\eta; \mu, L) = \max(|1 - \eta\mu|, |1 - \eta L|)$.
- If $0 < \eta \le \frac{2}{L + \mu}$, then $\rho = 1 - \eta\mu$, both $\frac{2\eta(1 - \eta\mu)}{L - \mu} > 0$ and $\frac{\eta(2 - \eta(L+\mu))}{L - \mu} \ge 0$ are non-negative, and direct expansion verifies the exact rank-1 `LDL^T` Gram identity
  $$
  (1 - \eta\mu)^2 \|r\|^2 - \|r - \eta g_i\|^2 = \frac{2\eta(1 - \eta\mu)}{L - \mu}\,C_i + \frac{\eta\big(2 - \eta(L+\mu)\big)}{L - \mu}\|g_i - \mu r\|^2 \ge 0.
  $$
- Symmetrically, if $\eta \ge \frac{2}{L + \mu}$ (which implies $\eta L > 1$), then $\rho = \eta L - 1$, both $\frac{2\eta(\eta L - 1)}{L - \mu} > 0$ and $\frac{\eta(\eta(L+\mu) - 2)}{L - \mu} \ge 0$ are non-negative, and direct expansion verifies the exact rank-1 `LDL^T` Gram identity
  $$
  (\eta L - 1)^2 \|r\|^2 - \|r - \eta g_i\|^2 = \frac{2\eta(\eta L - 1)}{L - \mu}\,C_i + \frac{\eta\big(\eta(L+\mu) - 2\big)}{L - \mu}\|g_i - L r\|^2 \ge 0.
  $$
Composing $n$ steps proves (5.1), and sharpness is immediate on $f_i(x) = \frac{\mu}{2}\|x\|^2$ or $\frac{L}{2}\|x\|^2$.

*(Part 2.)* Direct multiplication of $M_1 = \mathrm{diag}(1-h, 1)$, $M_2 = \mathrm{diag}(1, 1-h)$, $M_3 = I - h E_+$ over all six $\pi \in S_3$ yields $\mathrm{tr}(P_\pi) = (1-h)(2-h)$ and $\det(P_\pi) = (1-h)^3$ for every $\pi \in S_3$, whose characteristic polynomial factors identically as $(\lambda - (1-h))(\lambda - (1-h)^2) = 0$. Reflection symmetry $(x, y) \mapsto (y, x)$ swaps $M_1 \leftrightarrow M_2$ and fixes $M_3$, forcing both $\mathcal{T}_{\mathrm{SGD}}$ and $\mathcal{T}_{\mathrm{RR}}$ to preserve $\mathrm{span}(E_+, E_-)$ and $\mathrm{span}(E_\times)$ separately. Evaluating the $2\times 2$ blocks gives (5.3) and $B_{\mathrm{RR}}(1-r)$, while the $1\times 1$ eigenvalue on $E_\times$ has strictly smaller magnitude than the dominant $2\times 2$ eigenvalue at $h \in \{3/2, 8/5, 9/5\}$ and ties it in magnitude for `RR` at $h = 1$ (where $\mathcal{T}_{\mathrm{RR}}(E_\times) = -\frac{1}{24} E_\times$ and $\rho(\mathcal{T}_{\mathrm{RR}}) = \frac{1}{24}$). The four strict orderings are verified in exact quadratic-field (`QQuad`) and outward-rounded rational interval arithmetic in `verify.py`.

*(Part 3.)* Let $\lambda := \Lambda_n(h) > 1$. Direct expansion verifies that $\lambda - 1 > 0$ is the unique positive root of the quadratic
$$
(\lambda - 1)^2 - h(n h - 2)(\lambda - 1) - (n - 1) h^2 = 0. \tag{5.6}
$$
Without loss of generality set $x_\star = 0$ and $f_i(0) = 0$. Using $L$-smoothness of $f_1$ (descent lemma: $f_1(x_1) \le f_1(x_0) - \eta(1 - h/2)\|g_1\|^2$), $L$-smoothness of $f_2, \dots, f_n$ ($f_j(x_1) \le f_j(x_0) - \eta\langle g_j, g_1\rangle + \frac{L}{2}\eta^2\|g_1\|^2$), and co-coercivity at $x_\star = 0$ ($f_i(x_0) \ge \frac{1}{2L}\|g_i\|^2$ for all $i = 1, \dots, n$), we form the non-negative PEP slack:
$$
\begin{aligned}
n\big(\lambda F(x_0) - F(x_1)\big)
&= (\lambda - 1)\sum_{i=1}^{n} f_i(x_0) - \big(f_1(x_1) - f_1(x_0)\big) - \sum_{j=2}^{n}\big(f_j(x_1) - f_j(x_0)\big) \\
&\ge \frac{\lambda - 1}{2L}\sum_{i=1}^{n}\|g_i\|^2 + \eta\left(1 - \frac{n h}{2}\right)\|g_1\|^2 + \eta\sum_{j=2}^{n}\langle g_j, g_1\rangle \\
&= \frac{\lambda - 1}{2L}\sum_{j=2}^{n}\left\|g_j + \frac{h}{\lambda - 1} g_1\right\|^2 + \underbrace{\frac{(\lambda - 1)^2 - h(n h - 2)(\lambda - 1) - (n - 1) h^2}{2L(\lambda - 1)}}_{=\, 0 \text{ by (5.6)}}\|g_1\|^2 \;\ge\; 0!
\end{aligned}
$$
For sharpness, take $f_1(x, y) = \frac{L}{2}x^2$ and $f_2 = \dots = f_n = \frac{L}{2}(c x + s y)^2$ ($c^2 + s^2 = 1$). Setting $a := x_0$ and $b := \sqrt{n - 1}(c x_0 + s y_0)$, we have $n F(x_0) = \frac{L}{2}(a^2 + b^2)$, $x_1 = (1 - h)a$, $c x_1 + s y_1 = \frac{b}{\sqrt{n-1}} - h c a$, and
$$
n F(x_1) = \frac{L}{2}\Big(\big((1 - h)^2 + (n - 1) h^2 c^2\big) a^2 - 2 h c \sqrt{n - 1}\, a b + b^2\Big).
$$
As $c \to 1^-$ ($s \to 0^+$), the $2\times 2$ quadratic form matrix converges to $\begin{pmatrix} 1 + h(n h - 2) & -h\sqrt{n - 1} \\ -h\sqrt{n - 1} & 1 \end{pmatrix}$, whose largest eigenvalue is identically $\Lambda_n(h)$, proving zero gap (5.4). Finally, for (5.5), on $f_1(x, y) = \frac{L}{2}(c x + s y)^2$, $f_2(x, y) = \frac{L}{2}(c x - s y)^2$ starting at $x_0 = (0, 1)$, two exact steps yield $x_1 = (-h c s,\; 1 - h s^2)$ and
$$
x_2 = \Big(h^2 c s(c^2 - s^2),\;\; 1 - h s^2\big(2 + h(c^2 - s^2)\big)\Big),
$$
so $\frac{F(x_2)}{F(x_0)} = h^4 c^4 (c^2 - s^2)^2 + \big(1 - h s^2(2 + h(c^2 - s^2))\big)^2 \to 1 + h^4$ as $s \to 0^+$. $\square$

---

## 6. Theorem 5 — Exact Globally Strongly Convex $C^{1,1}$ Non-Quadratic Finite-Sum Obstructions: Limit-Cycle Continuum, Three-Way Stability Collapse, and 1D Permutation-Dependent Stability

### Theorem 5
Let $0 < \mu < L$ ($\kappa = L/\mu > 1$, $q = 1/\kappa$, $h = \eta L$) and define the pair of globally $\mu$-strongly convex, $L$-smooth, interpolating ($f_\pm'(0) = 0$) piecewise-quadratic functions on $\mathbb{R}$:
$$
f_+(x) := \begin{cases} \frac{L}{2}x^2, & x \ge 0, \\ \frac{\mu}{2}x^2, & x < 0, \end{cases}
\qquad
f_-(x) := \begin{cases} \frac{\mu}{2}x^2, & x \ge 0, \\ \frac{L}{2}x^2, & x < 0. \end{cases} \tag{6.1}
$$
Both $f_+, f_- \in \mathcal{F}_{\mu, L}(\mathbb{R})$ are globally $C^{1,1}$ with Lipschitz continuous gradients, and their average
$$
F(x) = \frac{1}{2}\big(f_+(x) + f_-(x)\big) = \frac{L + \mu}{4} x^2 \qquad \forall x \in \mathbb{R} \tag{6.2}
$$
is an **exact 1D quadratic** (for which full-batch gradient descent is stable up to $\eta < \frac{4}{L+\mu}$).

1. **(Exact Limit-Cycle Continuum & Strict Four-Way Stability Collapse Strictly Inside the Quadratic and `SGD` Regions.)** On the 2-component finite sum $(f_1, f_2) = (f_+, f_-)$:
   - **Exact limit-cycle continuum at $\eta = 2/L$ ($h = 2$):** For every $\kappa > 1$, every $x_0 > 0$ under `IG(+, -)` (and every $x_0 < 0$ under `IG(-, +)`) enters an exact non-convergent period-2 intra-epoch (period-1 epoch-end) oscillation $x_0 \mapsto -x_0 \mapsto x_0$ forever. On the opposite half-line: when $\kappa > 2$ ($h < \kappa$), every $x_0 < 0$ under `IG(+, -)` jumps into the positive cycle after 1 epoch at $x^{(1)} = -(1 - 2q) x_0 > 0$ (so `IG` and `SO` cycle from every $x_0 \neq 0$ with probability $1$); when $\kappa = 2$ ($h = \kappa$), $x_0 < 0$ terminates to $0$ in 1 epoch; and when $1 < \kappa < 2$ ($h > \kappa$), $x_0 < 0$ contracts exponentially by $(1 - 2q)^2 \in (0, 1)$ per epoch (while `SO` still cycles with probability $1/2$ from every $x_0 \neq 0$, hence fails to converge in $L^2$). Yet at $h = 2$, both `RR` and `SGD` contract exponentially in $L^2$ with exact per-epoch factors $\rho_{\mathrm{RR}}^{\mathrm{pw}}(2) < 1$ and $\rho_{\mathrm{SGD}}^{\mathrm{pw}}(2)^2 < 1$.
   - **Strict four-way $L^2$-stability hierarchy for ALL $0 < \mu < L$:** For $h \in (1, h_{\mathrm{SGD}}(\kappa)]$, the exact `RR` $L^2$ growth factor is
     $$
     \rho_{\mathrm{RR}}^{\mathrm{pw}}(h, q) = \begin{cases} \frac{1}{2}\Big((1 - h)^4 + (1 - h)^2(1 - q h)^2\Big), & h \le \kappa, \\ \frac{1}{2}\Big((1 - h)^4 + (1 - q h)^4\Big), & h > \kappa, \end{cases} \tag{6.3}
     $$
     while the exact `SGD` 1-step $L^2$ growth factor is $\rho_{\mathrm{SGD}}^{\mathrm{pw}}(h, q) = \frac{1}{2}((1 - h)^2 + (1 - q h)^2)$. Consequently, the $L^2$-stability thresholds satisfy the **strict four-way collapse**
     $$
     \frac{2}{L} \;=\; \eta_{\mathrm{stab}}^{\mathrm{IG}} \;=\; \eta_{\mathrm{stab}}^{\mathrm{SO}} \;<\; \eta_{\mathrm{stab}}^{\mathrm{RR}}(\mu, L) \;<\; \eta_{\mathrm{stab}}^{\mathrm{SGD}}(\mu, L) \;=\; \frac{2(L + \mu)}{L^2 + \mu^2} \;<\; \eta_{\mathrm{stab}}^{\mathrm{quad}}(\mu, L), \tag{6.4}
     $$
     where $h_{\mathrm{stab}}^{\mathrm{RR}}(q) = \eta_{\mathrm{stab}}^{\mathrm{RR}} L$ is the unique root in $(2, h_{\mathrm{SGD}}(\kappa))$ of $\rho_{\mathrm{RR}}^{\mathrm{pw}}(h, q) = 1$. Specifically, for every $\eta > 2/L$:
     - On $h \in (2, \kappa)$ (which covers the entire range $(2, h_{\mathrm{SGD}}(\kappa))$ whenever $\kappa \ge 1 + \sqrt{2}$), `IG` (both orders) and `SO` (with probability $1$) blow up exponentially from **every** $x_0 \neq 0$; at $h = \kappa$ (when $2 < \kappa < 1 + \sqrt{2}$), one half-line blows up as $(1-h)^{2K}$ and the opposite terminates in 1 epoch; and on $h \in (\kappa, h_{\mathrm{SGD}}(\kappa))$ (when $1 < \kappa < 1 + \sqrt{2}$), each fixed order has one invariant blowing-up half-line with multiplier $(1 - h)^2 > 1$ and one invariant contracting half-line with multiplier $(1 - q h)^2 \in (0, 1)$, so `IG` is $L^2$-unstable (blowing up on half of $\mathbb{R} \setminus \{0\}$) while `SO` still diverges exponentially in mean square from **every** $x_0 \neq 0$ ($\mathbb{E}[(x^{(K)})^2] = \frac{1}{2}((1-h)^{4K} + (1-qh)^{4K})x_0^2 \to +\infty$ because it selects the unstable order with probability $1/2$).
     - For every $\eta \in \big(2/L,\; \eta_{\mathrm{stab}}^{\mathrm{RR}}(\mu, L)\big)$: `IG` and `SO` are $L^2$-unstable (with `SO` diverging exponentially in $L^2$ from every $x_0 \neq 0$), while `RR` and `SGD` converge exponentially to $0$ in $L^2$.
     - For every $\eta \in \big(\eta_{\mathrm{stab}}^{\mathrm{RR}}(\mu, L),\; \frac{2(L+\mu)}{L^2+\mu^2}\big)$: **`IG`, `SO`, and `RR` are ALL $L^2$-unstable (with both `SO` and `RR` diverging exponentially in $L^2$ from every $x_0 \neq 0$, and `IG` blowing up from every $x_0 \neq 0$ when $h < \kappa$ and on its unstable half-line when $h \ge \kappa$)**, while **with-replacement `SGD` converges exponentially to $0$ in $L^2$**!
   - **Sub-$2/L$ deadbeat obstruction:** Whenever $1 < \kappa < 2$ and $\eta = 1/\mu \in (1/L, 2/L)$, the matched-curvature quadratic $(L, \mu)$ terminates in 1 epoch ($x^{(1)} = 0$), whereas `IG(1, 2)` on $(f_+, f_-)$ from $x_0 > 0$ only contracts by $(\kappa - 1)^2 \in (0, 1)$ (arbitrarily slow as $\kappa \to 2^-$).

2. **(1D Permutation-Dependent Stability Breaking for $n = 2m \ge 4$.)** Let $n = 2m \ge 4$ with $m$ copies of $f_+$ and $m$ copies of $f_-$ (still $f_i \in \mathcal{F}_{\mu, L}(\mathbb{R})$ and exact quadratic average $F(x) = \frac{L+\mu}{4}x^2$). For every $\kappa > 2$ and every $h \in (2, \kappa)$ such that $|1 - h|(1 - q h)^{m-1} < 1$ (in particular, when $m \ge 2$, this holds for every $h \in (2, \kappa) \cap \mathcal{I}(\kappa)$ — i.e., all $h \in (2, \kappa)$ if $2 < \kappa < 3 + 2\sqrt{2}$, all $h \in (2, 2 + \sqrt{2}) \cup (2 + \sqrt{2}, \kappa)$ at the tangent threshold $\kappa = 3 + 2\sqrt{2}$, and all $h \in (2, h_-(\kappa)) \cup (h_+(\kappa), \kappa)$ if $\kappa > 3 + 2\sqrt{2}$ — since $(h - 1)(1 - q h)^{m-1} \le (h - 1)(1 - q h) = -P(h) < 1$):
   - **Alternating cyclic order $(+, -)^m$** flips sign at every single inner step from $x_0 > 0$, multiplying by $(1 - h)$ at every step and **blowing up exponentially** as
     $$
     x^{(K)} = (1 - h)^{2m K} x_0 \longrightarrow +\infty \qquad (|1 - h| > 1). \tag{6.5}
     $$
   - **Grouped cyclic order $(+^m, -^m)$** flips sign only twice per epoch (at steps $1$ and $m + 1$), yielding exact epoch contraction directly from every $x_0 > 0$ as
     $$
     x^{(K)} = \Big((1 - h)(1 - q h)^{m - 1}\Big)^{2 K} x_0 \longrightarrow 0 \qquad \text{exponentially!} \tag{6.6}
     $$
     (And from every $x_0 < 0$, the first epoch maps into the positive half-line at $x^{(1)} = (1 - h)(1 - q h)^{2m - 1} x_0 > 0$, after which all subsequent epochs $K \ge 1$ obey (6.6) starting from $x^{(1)}$, i.e., $x^{(K)} = ((1 - h)(1 - q h)^{m - 1})^{2(K - 1)} x^{(1)} \to 0$ exponentially.)
   Thus non-quadraticity breaks 1D permutation invariance of stability — an obstruction algebraically impossible on 1D quadratics, where every permutation shares the identical epoch multiplier $\prod_{i=1}^n (1 - \eta a_i)$ (complementing Rajput, Lee, and Papailiopoulos 2022, who showed permutation-induced exponential rate separations on 1D strongly convex nonquadratics).

### Proof of Theorem 5
Both $f_+$ and $f_-$ are continuously differentiable at $0$ ($f_\pm'(0^+) = f_\pm'(0^-) = 0$) with slope $\mu \le f_\pm''(x) \le L$ on $\mathbb{R} \setminus \{0\}$, so $f_+, f_- \in \mathcal{F}_{\mu, L}(\mathbb{R})$ and $f_+(x) + f_-(x) = \frac{L+\mu}{2}x^2$ for all $x \in \mathbb{R}$.

*(Part 1.)* Fix $h \in (1, h_{\mathrm{SGD}}(\kappa)]$, so $1 - h < 0$. Starting from any $x_0 > 0$ under permutation $(+, -)$: $x_1 = (1 - h) x_0 < 0$, so $f_-'(x_1) = L x_1$ and $x_2 = (1 - h)^2 x_0 > 0$ for **all** $h > 1$ (regardless of $h$ vs. $\kappa$). Starting from $x_0 < 0$ under $(+, -)$: $x_1 = (1 - q h) x_0$, giving three exact cases:
- **Case $h < \kappa$ ($1 - q h > 0$):** $x_1 < 0$, so $f_-'(x_1) = L x_1$ and $x_2 = (1 - h)(1 - q h) x_0 > 0$, entering the positive half-line after 1 epoch and thereafter multiplying by $(1 - h)^2$ every epoch. By symmetry $x \mapsto -x$ (swapping $f_+ \leftrightarrow f_-$), $(-, +)$ multiplies every $x_0 < 0$ by $(1 - h)^2$ and sends every $x_0 > 0$ to $x_2 = (1 - h)(1 - q h)x_0 < 0$, thereafter multiplying by $(1 - h)^2$ every epoch.
- **Case $h = \kappa$ ($1 - q h = 0$):** $x_1 = 0$ and $x_2 = 0$ (exact 1-epoch termination on $x_0 < 0$ under $(+, -)$, and on $x_0 > 0$ under $(-, +)$), while the opposite half-line multiplies by $(1 - h)^2$ every epoch.
- **Case $h > \kappa$ ($1 - q h < 0$):** $x_1 = (1 - q h)x_0 > 0$, so $f_-'(x_1) = \mu x_1$ and $x_2 = (1 - q h)^2 x_0 < 0$; since $h \le h_{\mathrm{SGD}}(\kappa) = \frac{2\kappa(\kappa+1)}{\kappa^2+1} < 2\kappa$, we have $0 < (1 - q h)^2 < 1$, so the negative half-line is invariant and contracts geometrically under $(+, -)$ while the positive half-line is invariant and expands by $(1 - h)^2$ (with the opposite half-line roles under $(-, +)$).
- At $h = 2$, $(1 - h)^2 = 1$, establishing the exact limit-cycle continuum on the active half-line (all $x_0 \neq 0$ after $\le 1$ epoch when $\kappa > 2$, and with probability $1/2$ under `SO` for $1 < \kappa \le 2$); for $h > 2$, $(1 - h)^2 > 1$, so `IG` is $L^2$-unstable (blowing up from every $x_0 \neq 0$ when $h < \kappa$ and on one invariant half-line when $h \ge \kappa$) and `SO` diverges exponentially in $L^2$ from every $x_0 \neq 0$ ($\mathbb{E}[(x^{(K)})^2] \ge \frac{1}{2}(1-h)^{4K} x_0^2 \to +\infty$).
- Under `RR`, by sign symmetry $x \mapsto -x$, at every epoch start $x^{(k)} \neq 0$, one of the two permutations gives $|x^{(k+1)}| = (1 - h)^2 |x^{(k)}|$ and the other gives $|x^{(k+1)}| = |1 - h|(1 - q h)|x^{(k)}|$ when $h \le \kappa$, or $(1 - q h)^2 |x^{(k)}|$ when $h > \kappa$, each with probability $1/2$. Squaring and taking expectation yields (6.3) in both branches.
- Under `SGD`, at every $x \neq 0$, one component has derivative $L x$ and the other has derivative $\mu x$, so $\mathbb{E}[x_{t+1}^2 \mid x_t] = \rho_{\mathrm{SGD}}^{\mathrm{pw}}(h, q) x_t^2$ with $\rho_{\mathrm{SGD}}^{\mathrm{pw}}(h, q) = \frac{(1-h)^2 + (1-qh)^2}{2}$, which is strictly less than $1$ iff $0 < h < h_{\mathrm{SGD}}(\kappa) = \frac{2(1+q)}{1+q^2}$. Notice that $h_{\mathrm{SGD}}(\kappa) \le \kappa \iff \kappa^2 - 2\kappa - 1 \ge 0 \iff \kappa \ge 1 + \sqrt{2}$, giving two smooth branches for $\rho_{\mathrm{RR}}^{\mathrm{pw}}(h, q)$ on $[2, h_{\mathrm{SGD}}(\kappa)]$:
  - **Branch 1 ($h \in [2, \min(\kappa, h_{\mathrm{SGD}}(\kappa))]$ when $\kappa \ge 2$):** Here $1 - q h \ge 0$, so (6.3) gives $\rho_{\mathrm{RR}}^{\mathrm{pw}}(h, q) = (1 - h)^2 \cdot \rho_{\mathrm{SGD}}^{\mathrm{pw}}(h, q)$. Both factors $(1 - h)^2$ and $\rho_{\mathrm{SGD}}^{\mathrm{pw}}(h, q)$ are positive and strictly increasing for all $h \ge 2 > \frac{1+q}{1+q^2}$, so $\rho_{\mathrm{RR}}^{\mathrm{pw}}$ is strictly increasing on this interval. At $h = 2$, $\rho_{\mathrm{RR}}^{\mathrm{pw}}(2, q) = \frac{1 + (1 - 2q)^2}{2} < 1$ (since $0 < 2q \le 1 < 2$). When $\kappa \ge 1 + \sqrt{2}$, evaluating at $h = h_{\mathrm{SGD}}(\kappa)$ gives $\rho_{\mathrm{RR}}^{\mathrm{pw}}(h_{\mathrm{SGD}}, q) = (1 - h_{\mathrm{SGD}})^2 \cdot 1 > 1$.
  - **Branch 2 ($1 < \kappa < 1 + \sqrt{2}$ and $h \in (\max(2, \kappa), h_{\mathrm{SGD}}(\kappa)]$, plus $h = 2$ when $1 < \kappa \le 2$):** Here $1 - q h \le 0$, so $\rho_{\mathrm{RR}}^{\mathrm{pw}}(h, q) = \frac{1}{2}\big((1 - h)^4 + (1 - q h)^4\big)$, which connects continuously to Branch 1 at $h = \kappa$ (when $2 \le \kappa < 1 + \sqrt{2}$, where both equal $\frac{1}{2}(1 - \kappa)^4$), satisfies $\rho_{\mathrm{RR}}^{\mathrm{pw}}(2, q) = \frac{1 + (1 - 2q)^4}{2} < 1$ when $1 < \kappa < 2$ (since $0 < 2q - 1 < 1$), is strictly increasing on $[\max(2, \kappa), h_{\mathrm{SGD}}(\kappa)]$ (both $(h - 1)^4$ and $(q h - 1)^4$ increase), and satisfies at $h = h_{\mathrm{SGD}}(\kappa)$ (where $\frac{u + v}{2} = 1$ with $u = (1 - h)^2 > 1 > v = (1 - q h)^2$):
    $$
    \rho_{\mathrm{RR}}^{\mathrm{pw}}(h_{\mathrm{SGD}}, q) = \frac{u^2 + v^2}{2} > \left(\frac{u + v}{2}\right)^2 = 1.
    $$
  In all cases, $\rho_{\mathrm{RR}}^{\mathrm{pw}}$ is continuous and strictly increasing on $[2, h_{\mathrm{SGD}}(\kappa)]$ from $< 1$ to $> 1$, proving the existence of a unique threshold $\eta_{\mathrm{stab}}^{\mathrm{RR}}(\mu, L) \in \big(2/L,\; \frac{2(L+\mu)}{L^2+\mu^2}\big)$ and establishing (6.4) unconditionally for every $0 < \mu < L$.
  Finally, for the sub-$2/L$ deadbeat obstruction when $1 < \kappa < 2$ and $\eta = 1/\mu \in (1/L, 2/L)$ ($h = \kappa \in (1, 2)$), the quadratic $(L, \mu)$ has $P(\kappa) = (1 - \kappa)(1 - 1) = 0$, whereas `IG(1, 2)` on $(f_+, f_-)$ from $x_0 > 0$ has $x_1 = (1 - \kappa)x_0 < 0$ and $x_2 = (1 - \kappa)^2 x_0 = (\kappa - 1)^2 x_0 > 0$.

*(Part 2.)* Fix $n = 2m \ge 4$ and $h \in (2, \kappa)$ with $|1 - h|(1 - q h)^{m-1} < 1$ (note $1 - h < -1 < 0$ and $1 - q h \in (0, 1)$).
- Under alternating order $(+, -)^m$ from $x_0 > 0$: step 1 ($f_+$) maps $x_0 > 0 \mapsto (1 - h) x_0 < 0$; step 2 ($f_-$) maps $(1 - h) x_0 < 0 \mapsto (1 - h)^2 x_0 > 0$; repeating $m$ pairs yields $x^{(1)} = (1 - h)^{2m} x_0 > 0$, proving (6.5).
- Under grouped order $(+^m, -^m)$ from $x_0 > 0$: step 1 ($f_+$) gives $x_1 = (1 - h) x_0 < 0$; steps $2, \dots, m$ ($f_+$ on the negative half-line) each multiply by $1 - q h > 0$, keeping the iterate negative and giving $x_m = (1 - h)(1 - q h)^{m-1} x_0 < 0$; step $m + 1$ ($f_-$ on the negative half-line) multiplies by $(1 - h) < 0$ to flip positive, $x_{m+1} = (1 - h)^2 (1 - q h)^{m-1} x_0 > 0$; steps $m + 2, \dots, 2m$ ($f_-$ on the positive half-line) each multiply by $1 - q h > 0$, giving $x^{(1)} = (1 - h)^2 (1 - q h)^{2m - 2} x_0 > 0$. From $x_0 < 0$, steps $1, \dots, m$ give $(1 - q h)^m x_0 < 0$, step $m+1$ flips positive to $(1 - h)(1 - q h)^m x_0 > 0$, and steps $m+2, \dots, 2m$ give $x^{(1)} = (1 - h)(1 - q h)^{2m-1} x_0 > 0$, after which all subsequent epochs obey (6.6). $\square$

---

## 7. Independent Exact Verification Summary

The accompanying verifier `verify.py` (pure Python 3 standard library only; zero floating-point/complex literals or operations; zero `assert`, `/`, or `**` operators; `-O`-safe) independently audits:
1. Its own AST hygiene and the full `step0-prior-art-v2` schema of `prior-art.json` (RFC-1123 HTTPS hostnames, ASCII Gregorian ISO dates, 5-venue coverage `A`–`E`, unique IDs, zero `"quote"` fields).
2. **Theorem 1:** AM-GM stability inclusion across grids; exact identity (2.4), bifurcation at $\kappa_\star = 3 + 2\sqrt{2}$ in `QQuad(2)`, and re-entrant island / deadbeat convergence; exact pivoted rational `LDL^T` Lyapunov certificates for $P_{\mathrm{RR}}^{(1)}, P_{\mathrm{SGD}}^{(1)}, P_{\mathrm{RR}}^{(2)}, V_{\mathrm{div}}$ and characteristic-polynomial blowup proofs on the 3-matrix witness (2.6).
3. **Theorem 2:** Exact permutation-enumeration verification of (3.1)–(3.3) across $n \in \{2, 3, 4, 5\}$ and arbitrary multi-dimensional vectors $b_i$; exact factorizations (3.5)–(3.6), even/odd parity phase transitions, exact $n=3$ crossover $h = 3/2$, odd-$n$ pole cancellation limit (3.7), and heterogeneous-curvature formulas (3.8)–(3.12).
4. **Theorem 3:** Exact all-$n$ formulas (4.1)–(4.3) for grouped, static alternating $\pi_{\mathrm{alt}}$, `FlipFlop`, and static block-4 palindromic $(+,-,-,+)^m$ across $n \in \{2, 4, 6, 8\}$; exhaustive permutation search confirming global worst-order duality across $h = 1$; and exact 4-way non-commuting rank-1 Kaczmarz ordering (4.6) including both dominant and off-diagonal ($2pq$ and $-2c^2 pq$) eigenvalues.
5. **Theorem 4:** Exact pivoted `LDL^T` PEP Gram certificates for (5.1) and THG interpolation checks; exact block-diagonalization of the 3-matrix family (5.2) and `QQuad` / exact interval proofs of all four strict orderings at $h \in \{1, 3/2, 8/5, 9/5\}$; exact $(n-1)$-rank `LDL^T` PEP certificates for $\Lambda_n(h)$ across rational and `QQuad` points plus $d \ge 2$ witness convergence to $\Lambda_n(h)$ and the $1 + h^4$ full-epoch rebound witness.
6. **Theorem 5:** Exact piecewise-quadratic trajectory verification of the limit-cycle continuum at $h = 2$ (across $\kappa > 2$, $\kappa = 2$, and $1 < \kappa < 2$), exact monotonicity and strict four-way collapse (6.4) in BOTH regimes $\kappa \ge 1 + \sqrt{2}$ and $1 < \kappa < 1 + \sqrt{2}$ (including the invariant contracting/expanding half-lines for $h \ge \kappa$), sub-$2/L$ deadbeat obstruction, and $n = 2m \in \{4, 6, 8\}$ permutation-dependent stability breaking (6.5)–(6.6) with THG interpolation checks.
7. **Fail-Closed Negative Controls:** Indefinite/zero-pivot `LDL^T` rejections, THG violations, `QQuad` square-discriminant rejection, strict JSON float/NaN/duplicate-key rejections, malformed RFC-3986/RFC-1123 URLs (including bracketed hosts, `<x>`, `[x]`, `%ZZ`, raw `/é`, Kelvin sign, empty port, userinfo `@`, backslash `\`, NUL `\x00`, tab, invalid port), invalid calendar/non-ASCII ISO dates (`2026-02-31`, `2026-\u00b91-01`), unhashable `verdict`/`classification`/`venue`, aliased/malformed `pedigree_verification` and `primary_sources`, deprecated `KNOWN` enum, single-venue collapse, duplicate IDs, and `"quote"` field rejection.
