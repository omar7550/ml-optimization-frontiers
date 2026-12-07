# Unified Composite Local-Curvature Frontiers, Memoryless Growth Dichotomy, Exact Viète and Plastic-Number Thresholds, and Zero-Knowledge $Q$-Linear Convergence for Adaptive Gradient Descent without Descent

## 1. Problem Formulation, Pedigree, and Summary of Main Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and induced norm $\|\cdot\|$. We consider the composite convex minimization problem
$$
\min_{x \in \mathcal{H}} \; F(x) := f(x) + g(x), \tag{1}
$$
where:
1. $f \colon \mathcal{H} \to \mathbb{R}$ is convex and Fréchet differentiable with **locally Lipschitz continuous gradient** $\nabla f$ (that is, $\nabla f$ is Lipschitz continuous on every bounded subset of $\mathcal{H}$; no global Lipschitz constant $L$ is assumed to exist or be known);
2. $g \colon \mathcal{H} \to (-\infty, +\infty]$ is proper, closed (lower semicontinuous), and convex, with computable proximal operator $\operatorname{prox}_{\alpha g}(z) := \arg\min_{w \in \mathcal{H}} \{ g(w) + \frac{1}{2\alpha}\|w - z\|^2 \}$ for $\alpha > 0$ (the unconstrained smooth case corresponds to $g \equiv 0$, where $\operatorname{prox}_{\alpha g} = \operatorname{id}$);
3. The optimal solution set $\mathcal{X}^\star := \arg\min_{x \in \mathcal{H}} F(x)$ is nonempty, with optimal value $F^\star := \min_{x \in \mathcal{H}} F(x)$.

Starting from $x^0 \in \operatorname{dom} g$, $\alpha_0 > 0$, $\theta_0 \ge 0$, and $x^1 := \operatorname{prox}_{\alpha_0 g}(x^0 - \alpha_0 \nabla f(x^0))$, a linesearch-free adaptive proximal gradient method performs, for $k \ge 1$:
$$
x^{k+1} = \operatorname{prox}_{\alpha_k g}\bigl(x^k - \alpha_k \nabla f(x^k)\bigr), \qquad \theta_k := \frac{\alpha_k}{\alpha_{k-1}}, \tag{2}
$$
where $\alpha_k > 0$ is computed solely from the previously observed iterate and gradient differences
$$
\Delta x_k := x^k - x^{k-1}, \qquad \Delta g_k := \nabla f(x^k) - \nabla f(x^{k-1}),
$$
via the local curvature moduli defined whenever $\Delta x_k \neq 0$:
$$
L_k := \frac{\|\Delta g_k\|}{\|\Delta x_k\|}, \qquad
\ell_k := \frac{\langle \Delta g_k, \Delta x_k \rangle}{\|\Delta x_k\|^2}, \qquad
c_k := \begin{cases}
\dfrac{\|\Delta g_k\|^2}{\langle \Delta g_k, \Delta x_k \rangle}, & \langle \Delta g_k, \Delta x_k \rangle > 0, \\[6pt]
0, & \Delta g_k = 0.
\end{cases} \tag{3}
$$
Because $f$ is convex and $\nabla f$ is locally Lipschitz on $\mathcal{H}$, consider the enlarged closed ball $\mathcal{B}_k := \overline{B}(m_k, \frac{3}{2}\|\Delta x_k\|)$ centered at the midpoint $m_k := \frac{1}{2}(x^{k-1} + x^k)$, and let $L_k^{\mathrm{ext}} \ge 0$ be the Lipschitz constant of $\nabla f$ on $\mathcal{B}_k$. If $L_k^{\mathrm{ext}} = 0$, then $\Delta g_k = 0$ immediately; if $L_k^{\mathrm{ext}} > 0$, then $\|\Delta g_k\| \le L_k^{\mathrm{ext}}\|\Delta x_k\|$, so both $z_k := x^k - \frac{1}{L_k^{\mathrm{ext}}}\Delta g_k$ and $z_k' := x^{k-1} + \frac{1}{L_k^{\mathrm{ext}}}\Delta g_k$ satisfy $\|z_k - m_k\|, \|z_k' - m_k\| \le \frac{1}{2}\|\Delta x_k\| + \|\Delta x_k\| = \frac{3}{2}\|\Delta x_k\|$ and hence lie in $\mathcal{B}_k$. Applying the descent lemma on $[x^k, z_k] \subset \mathcal{B}_k$ to $\phi(u) := f(u) - \langle \nabla f(x^{k-1}), u \rangle$ (globally minimized at $x^{k-1}$) and symmetrically on $[x^{k-1}, z_k'] \subset \mathcal{B}_k$, then adding, yields the local Baillon–Haddad co-coercivity bound $\langle \Delta g_k, \Delta x_k \rangle \ge \frac{1}{L_k^{\mathrm{ext}}}\|\Delta g_k\|^2$, so $\langle \Delta g_k, \Delta x_k \rangle = 0 \iff \Delta g_k = 0$. Consequently, $c_k$ is well-defined on flat secants ($\Delta g_k = 0$, avoiding any $0/0$ indeterminacy), and $0 \le \ell_k \le L_k \le c_k$ together with $L_k^2 = \ell_k c_k$ holds unconditionally for every $\Delta x_k \neq 0$. We adopt the convention $1/\sqrt{0} := +\infty$ and $1/0 := +\infty$ inside every $\min\{\cdot, \cdot\}$ step-size formula.

**Exact-termination convention.** If $x^k = x^{k-1}$ at some index $k \ge 1$, then $0 \in \partial F(x^k)$ (see (6)–(8)), so $x^k \in \mathcal{X}^\star$ is already an exact minimizer. By convention we extend the sequence stationarily via $x^j := x^k$ for all $j \ge k$, with $\alpha_j$ updated purely by the growth bound ($\alpha_j := \sqrt{c + \theta_{j-1}}\alpha_{j-1}$ in Theorem 1, $\alpha_j := \rho\alpha_{j-1}$ in Theorem 2, $\alpha_j := \sqrt{\eta c + \tau\theta_{j-1}}\alpha_{j-1}$ in Theorem 4; equivalently, curvature cap $+\infty$). Under this convention, $F(x^j) - F^\star = 0$, $\mathcal{G}_{\alpha_j}(x^j) = 0$, $\omega_{j-1} = 0$, and the step-size floor holds for all $j \ge k$, so every arbitrary-$K$ bound and sequence-convergence statement in Theorems 1–5 holds verbatim without qualification.

### Primary Source Pedigree, Prior-Art Attribution, and Explicit Open Questions Addressed

1. **Y. Malitsky and K. Mishchenko (2020)**, *"Adaptive Gradient Descent without Descent"*, *Proceedings of the 37th International Conference on Machine Learning (ICML 2020)*, PMLR **119**:6702–6712 (expanded preprint `arXiv:1910.09529v2`, OpenAlex `W2980452942`; **205** live OpenAlex citations on 2026-12-04):
   - Introduced smooth ($g \equiv 0$) **AdGD** (Algorithm 1): $\alpha_k = \min\{\sqrt{1 + \theta_{k-1}}\,\alpha_{k-1},\; \frac{1}{2 L_k}\}$.
   - In the expanded **`arXiv:1910.09529v2`** version (distinct from the ICML proceedings cut), **Section 7.1 (*More general update*)** explicitly posed the flexibility question: *"is it necessary to upper bound the stepsize with $\sqrt{1+\theta_k}\lambda_{k-1}$ and put $2$ in the denominator of $\frac{\|x^k-x^{k-1}\|}{2\|\nabla f(x^k)-\nabla f(x^{k-1})\|}$?"* — giving only the partial smooth extension **Algorithm 4**: $\alpha_k = \min\{\sqrt{2(1-\gamma) + \theta_{k-1}}\,\alpha_{k-1},\; \frac{\gamma}{L_k}\}$ for $\gamma \in (0, 1)$, whose growth constant $2(1-\gamma)$ vanishes linearly as $\gamma \to 1^-$.
   - **Theorem 2** established local $O(\kappa \log(1/\varepsilon))$ linear convergence only for smooth $g \equiv 0$ under a modified growth bound.
2. **Y. Malitsky and K. Mishchenko (2024)**, *"Adaptive Proximal Gradient Method for Convex Optimization"*, *Advances in Neural Information Processing Systems (NeurIPS 2024)* (`arXiv:2308.02261v2`, OpenAlex `W4415796096`; **94** live OpenAlex citations on 2026-12-04):
   - **Section 2** explicitly posed two structural questions:
     - *(Q1 — Growth bound):* *"Do we really need to control the growth rate of $\alpha_k$ or is it an artifact of our analysis?"* Theorem 1 refuted only completely unconstrained growth ($\rho = +\infty$) on a smooth convex 1D objective.
     - *(Q2 — Curvature bound):* *"For the second bound, it is not clear whether $2$ in the denominator is necessary."*
   - Improved Type-I smooth AdGD to $\gamma = \frac{1}{\sqrt{2}}$ (Algorithm 1, initialized with $\theta_0 = 0$) and proposed pure-$L_k$ coupled **AdGD-2** (Algorithm 2) and composite **AdProxGD** (Algorithm 3):
     $$
     \alpha_k = \min\left\{\sqrt{\frac{2}{3} + \theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\alpha_{k-1}}{\sqrt{[2\alpha_{k-1}^2 L_k^2 - 1]_+}}\right\}, \tag{4}
     $$
     which encompasses fixed-step $\alpha = \frac{1}{L}$ on constant curvature $L_k = L$, still a factor of $2$ below the centralized gradient descent barrier $\frac{2}{L}$. **Section 3.2, Remark 5** explicitly noted: *"It is obvious that our analysis was not optimal."*
   - **Section 5 (*Small gradient*)** specifically left open the derivation of a **last-iterate** $O(1/k)$ gradient-norm rate in the absence of monotonic descent.
   - We explicitly credit Malitsky and Mishchenko (2024, `arXiv:2308.02261v2`) for **Lemma 12** (composite gradient-mapping contraction via $\partial g$-monotonicity) and for the **proof of Theorem 3** (the composite $\delta_k$ telescoping step yielding weighted squared proximal-gradient-mapping summability $\sum \frac{1}{\alpha_k}\|x^{k+1} - x^k\|^2 < \infty$, which directly yields the best-iterate $O(1/\sqrt{K})$ rate given a positive step-size floor).
3. **P. Latafat, A. Themelis, L. Stella, and P. Patrinos (2025, online 2024)**, *"Adaptive proximal algorithms for convex optimization under local Lipschitz continuity of the gradient"*, *Mathematical Programming* **213**:433–471 (`arXiv:2301.04431v4`, DOI `10.1007/s10107-024-02143-7`, OpenAlex `W4403842409`; **76** live OpenAlex / **25** Crossref / **11** OpenCitations citations on 2026-12-04):
   - Introduced the local secant/cocoercivity moduli $(\ell_k, c_k)$ and the exact forward-operator norm identity $\|(\operatorname{id} - \gamma_k \nabla f)(x^{k-1}) - (\operatorname{id} - \gamma_k \nabla f)(x^k)\|^2 = (1 - \gamma_k\ell_k(2 - \gamma_k c_k))\|x^{k-1} - x^k\|^2$ (explicitly credited here; see §2, Remark 2.4 for oscillatory step-size phases), yielding **adaPGM**:
     $$
     \alpha_k = \min\left\{\sqrt{1 + \theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\alpha_{k-1}}{2\sqrt{[\alpha_{k-1}\ell_k(\alpha_{k-1}c_k - 1)]_+}}\right\}. \tag{5}
     $$
   - Because its Lyapunov function fixes the step-difference weight at $a = \frac{1}{2}$, `adaPGM` has fixed-curvature equilibrium $\frac{1 + \sqrt{2}}{2 L} \approx \frac{1.2071}{L}$ and guaranteed step-size floor $\frac{1}{2 L_{\mathrm{loc}}}$.
4. **P. Latafat, A. Themelis, and P. Patrinos (2024)**, *"On the convergence of adaptive first order methods: proximal gradient and alternating minimization algorithms"* (`arXiv:2311.18431v2`, v1 Nov. 2023 / v2 May 2024):
   - **Explicit prior-art overlap with Theorem 1 on $\lambda \ge 1$:** Via the reparameterization $q = \frac{\lambda(1+a)}{2}$ and $r = \frac{\lambda}{2}$, **Eq. (1.3a)** and **Theorem 1.1** already introduce update (14) across the entire $\lambda \in [1, 2]$ ($r \ge \frac{1}{2}$) slice and explicitly report the $(a, \lambda) = (1, 1)$ $\sqrt{2}$ upgrade over `adaPGM`. Moreover, **Lemma 2.1** establishes the firm-nonexpansiveness composite inequality behind our Lemma 1, **Theorems 2.3–2.4** establish the curvature polynomial and finite-dimensional convergence framework on $r \ge \frac{1}{2}$, and **Definition 2.6** introduces the finite-step growth-floor product $\Pi$.
5. **K. A. Oikonomidis, E. Laude, P. Latafat, A. Themelis, and P. Patrinos (2024)**, *"Adaptive proximal gradient methods are universal without approximation"*, *ICML 2024* (`arXiv:2402.06271v2`, v1 Feb. 2024 / v2 Jul. 2024):
   - **Algorithm 1** and **Lemma 3.3** also cover the $a = 1, \lambda \in [1, 2]$ composite family (extending to local Hölder gradient continuity) and discuss damped growth under strong convexity.
6. **D. Zhou, S. Ma, and J. Yang (2024)**, *"AdaBB: Adaptive Barzilai-Borwein Method for Convex Optimization"* (`arXiv:2401.08024v1`, Jan. 2024):
   - **Theorem 3.2** establishes the smooth best-iterate $O(1/\sqrt{K})$ gradient-norm rate order and **Theorem 5.4, Eq. (82)** provides the composite proximal-gradient summability analogue (directly overlapping the rate order of Theorem 5(1)).
7. **S. Kagawa and N. Yamashita (2026)**, *"Extension of the safeguarding stepsize interval in Adaptive Gradient Descent"* (`arXiv:2607.12478v1`, July 2026): added a summable perturbation $\gamma_k$ ($\sum \gamma_k < \infty$) to Malitsky–Mishchenko's smooth `AdGD-1`/`AdGD-2` bounds to project Barzilai–Borwein steps; this leaves all asymptotic curvature and growth ceilings unchanged.

### Summary of Main Results and Novelty Scope

1. **Theorem 1 (Unified $(a, \lambda)$ Composite Local-Curvature Family — Partial Overlap on $\lambda \ge 1$, Incremental Extension to $\lambda \in (\frac{1}{1+a}, 1)$ Reaching $2/L^-$):** Using a one-line exact Hilbert-space composite SOS identity (Lemma 1, expressing the explicit nonnegative residual behind Latafat–Themelis–Patrinos `arXiv:2311.18431v2`, Lemma 2.1 uniformly for all $a > 0$) and a $\lambda$-parameterized local-curvature identity (Lemma 2), we prove global $O(1/K)$ ergodic convergence, an exact invariant positive step-size floor on the $x^0$-inclusive local ball $\mathcal{B} = \overline{B}(x^\star, R)$ with $R = \max\{\|x^0 - x^\star\|, \sqrt{V_1(x^\star)}\}$, and full weak Hilbert-space iterate convergence for `AdProxGD(a, \lambda)` across all $a > 0$ and $\lambda \in (\frac{1}{1+a}, 2]$.
   - *Overlap vs. incremental scope:* On the $\lambda \in [1, 2]$ slice (equivalently $r = \lambda/2 \ge \frac{1}{2}$, $q = \lambda(1+a)/2$), update (14), the $(1, 1)$ $\sqrt{2}$ upgrade over `adaPGM`, the finite-dimensional convergence framework, and the floor product overlap Latafat–Themelis–Patrinos (`arXiv:2311.18431v2`, Eq. (1.3a), Theorem 1.1, Theorems 2.3–2.4, Definition 2.6) and Oikonomidis et al. (*ICML* 2024, Algorithm 1 & Lemma 3.3 for $a = 1, \lambda \in [1, 2]$). Our incremental contributions in Theorem 1 are:
     - **(i) Extension into $\lambda \in (\frac{1}{1+a}, 1)$ ($r < \frac{1}{2}$) approaching $2/L$ with zero gap:** On constant curvature $\ell_k = L_k = L$, the equilibrium step size $t_{\max}(a, \lambda) = \frac{(2-\lambda) + \sqrt{(2-\lambda)^2 + 4(\lambda - \frac{1}{1+a})}}{2}$ satisfies $\sup_{a > 0,\, \lambda \in (\frac{1}{1+a}, 2]} t_{\max}(a, \lambda) = 2$ (attained inside $\lambda < 1$ along $\lambda = \frac{1+\delta}{1+a}$ as $a \to \infty$, while maintaining $c = \frac{2}{1+\delta} \ge 1$ and $\Pi(c) = 1$), matching the centralized $2/L$ gradient descent barrier;
     - **(ii) Unified infinite-dimensional Hilbert-space weak convergence** across the full $(a, \lambda)$ range with an explicit $x^0$-inclusive local Lipschitz ball $\mathcal{B}$ (ensuring $L_k \le L_{\mathrm{loc}}$ at $k = 1$ as well as $k \ge 2$);
     - **(iii) Strict composite upgrade of Malitsky–Mishchenko (2020, `arXiv:1910.09529v2`) Algorithm 4:** Enlarging Type-I growth constant $2(1-\gamma)$ to $2(1-\gamma^2)$ (factor $1+\gamma \in (1, 2)$) on all $\gamma \in (0, 1)$ and extending from $g \equiv 0$ to arbitrary proper closed convex $g$;
     - **(iv) Explicit recovery of the $\lambda = 1$ (`adaPGM` $\sqrt{2}\times$ upgrade) and $\lambda = 2$ (pure-$L_k$ dominance over `AdGD-2`/`AdProxGD`) slices** inside the same framework.
2. **Theorem 2 (Memoryless Multiplicative Convergence vs. Exact $\rho = 2$ Huber Wall — Partial Resolution of Q1):** Addressing specific memoryless regimes of Malitsky–Mishchenko (2024, §2 Q1), we prove that $\theta_{k-1}$-memory is not necessary in the convergent regimes $1 < \rho \le \sqrt{2(1-\gamma^2)}$ (Type-I, $\gamma < \frac{1}{\sqrt{2}}$) and $1 < \rho \le \sqrt{\frac{2}{\lambda(1+a)}}$ (coupled `AdProxGD(a, \lambda)`, $\lambda \in (\frac{1}{1+a}, \frac{2}{1+a})$ — still approaching $2/L^-$ with zero $\theta_{k-1}$-memory). Conversely, on the $1$-smooth convex Huber function $H_1(x)$, memoryless Type-I `AdGD` diverges exponentially on an explicit open basin for every $(\rho, \gamma)$ in any nonempty multi-step resonance window $\gamma \in (\frac{2}{\rho^m}, \frac{2(\rho-1)}{\rho^m - 1})$ ($m \ge 1$; including all $\rho > 2/\gamma$ at $m = 1$, finite-$m$ windows for $\rho \in (1, 2)$ such as $(\rho, \gamma, m) = (\frac{9}{5}, \frac{2}{3}, 2)$, and infinitely many open windows accumulating at $\gamma = 0^+$ for every $\rho \ge 2$, with exact period-$2(m+1)$ limit cycles at each left endpoint $\gamma = 2/\rho^m$ where $S_m < 1$). The remaining memoryless region outside both the convergent regime and these proven multi-step divergence/cycle windows remains open.
3. **Theorem 3 (Growth–Curvature Phase Diagram, Exact Viète Boundary Closure at $(c, d) = (2, 1)$, and Plastic-Number Ceiling $\gamma_{\mathrm{plastic}} \approx 1.509755 < 2$):** For generalized Type-I `AdGD` $\alpha_k = \min\{\sqrt{c + d\,\theta_{k-1}}\,\alpha_{k-1},\; \frac{\gamma}{L_k}\}$:
   - Whenever $d\gamma^3 + 2c\gamma^2 > 8$, `AdGD` diverges exponentially on an explicit open basin $\mathcal{U}_1 \subset \mathbb{R} \times \mathbb{R}_{>0} \times \mathbb{R}_{\ge 0}$ on $H_1(x)$ (period-4 limit cycle on $d\gamma^3 + 2c\gamma^2 = 8$). For canonical growth $(c, d) = (1, 1)$, this yields the exact **plastic-number ceiling** $\gamma_{\mathrm{plastic}} = \frac{2}{\rho_{\mathrm{plastic}}} \approx 1.50975533 < 2$ ($\rho_{\mathrm{plastic}}^3 - \rho_{\mathrm{plastic}} - 1 = 0$), proving that pure Type-I `AdGD` with $\sqrt{1+\theta_{k-1}}$ is strictly bounded away from $2/L$;
   - At $(c, d) = (2, 1)$ — the upper endpoint of Theorem 1(4)(iv)'s $c = 2(1-\gamma^2)$ curve — the growth recurrence solves in closed form via Viète's half-angle cosine identity $\theta_j = 2\cos(\phi_1/2^{j-1})$ ($\phi_1 = \arccos(\gamma/4)$), yielding $S_m/r_m = \cos(\phi_1/2^m) - \sin(\phi_1/2^m)\cot(\phi_1) < 1$ for **every** $m \ge 1$ (and by strict monotonicity for every $c > 2, d = 1$), closing $c^\star(d = 1) = 2$ with zero gap;
   - Across the entire $(c, d)$-plane ($c, d \ge 0, \theta_\infty(c, d) > 1$, including the edges $c = 0, d > 1$ and $c > 1, d = 0$), $c + 2d = 4$ ($\theta_\infty(c, d) = 2$) is the universal multi-flat-step phase-transition line.
4. **Theorem 4 (Zero-Knowledge Global One-Step $Q$-Linear Convergence for Composite `AdProxGD` Under Local $\mu$-Strong Convexity):** Under the explicit positive-floor condition $\eta c + \tau > 1$ ($\eta \in (0, 1)$, $\tau \in [0, 1)$, including memoryless $\tau = 0$ when $\eta c > 1$), damped-growth `AdProxGD(a, \lambda; \eta, \tau)` admits a purely analytical lifted Lyapunov weight $\tilde{a} = \frac{1+a}{\sqrt{\eta}} - 1 > a$ and $r = \eta^{1/4}$ certifying strict one-step $Q$-linear contraction $V_{k+1}^{(r)} \le q_k V_k^{(r)}$ with uniform $q_\star(\alpha_0) < 1$ for all $k \ge 1$, an explicit finite transient $k_1 = O(\log_+(1/(\alpha_0 L_{\mathrm{loc}})))$ into the $\alpha_0$-independent steady-state contraction regime $q_{\mathrm{ss}} = 1 - \Theta(1/\kappa_{\mathrm{loc}})$, and total complexity $O(\log_+(1/(\alpha_0 L_{\mathrm{loc}})) + \kappa_{\mathrm{loc}}\log(V_1^{(r)}/\varepsilon))$ ($O(\kappa_{\mathrm{loc}}\log(1/\varepsilon))$ for $\alpha_0 = \Omega(1/L_{\mathrm{loc}})$) without knowing $\mu$ or $L$.
5. **Theorem 5 (Composite Best-Iterate Gradient-Mapping Rate $O(1/\sqrt{K})$ and Unbounded 1-Step Gradient-Norm Spike Obstruction):** Theorem 5(1) records the non-asymptotic composite best-iterate bound $\min_{1 \le k \le K} \|\mathcal{G}_{\alpha_k}(x^k)\| = O(1/\sqrt{K})$ across all of Theorem 1 (following Malitsky–Mishchenko `arXiv:2308.02261v2`, Theorem 3, and overlapping Zhou–Ma–Yang `arXiv:2401.08024v1`, Theorems 3.2 & 5.4; this does **not** resolve Malitsky–Mishchenko 2024 §5's open **last-iterate** $O(1/k)$ question). Theorem 5(2) constructs an explicit 1D witness on $H_1(x)$ proving that for **every** target amplification $M \ge 2$ (under $\theta_0 = 1$, or for canonical `AdGD` $\gamma = \frac{1}{2}$ with $\theta_0 = 0$; and for every $M \ge 2 + \sqrt{2}$ under *NeurIPS* 2024 Algorithm 1's $\gamma = \frac{1}{\sqrt{2}}, \theta_0 = 0$ initialization), exact 1-step spikes $|H_1'(x^2)| / |H_1'(x^1)| = M$ and $(H_1(x^2) - H_1^\star)/(H_1(x^1) - H_1^\star) \ge M^2$ occur unconditionally, ruling out monotone gradient-norm descent.

---

## 2. Structural Lemmas: Exact Composite SOS and $\lambda$-Curvature Identities

For each iteration $k \ge 1$ of (2) with $x^k \neq x^{k-1}$, define the implicit proximal subgradients $\tilde{g}^k \in \partial g(x^k)$ and $\tilde{g}^{k+1} \in \partial g(x^{k+1})$ by the first-order optimality condition of the proximal map:
$$
\tilde{g}^k := \frac{x^{k-1} - x^k}{\alpha_{k-1}} - \nabla f(x^{k-1}) \in \partial g(x^k), \qquad
\tilde{g}^{k+1} := \frac{x^k - x^{k+1}}{\alpha_k} - \nabla f(x^k) \in \partial g(x^{k+1}). \tag{6}
$$
Note that $x^k = x^{k-1}$ implies $0 = \nabla f(x^{k-1}) + \tilde{g}^k = \nabla f(x^k) + \tilde{g}^k \in \partial F(x^k)$, so $x^k \in \mathcal{X}^\star$. Assuming $x^k \neq x^{k-1}$, define the forward-difference vector $v_k$, the current step $u_k$, and the scaled forward step $w_k \in \mathcal{H}$:
$$
v_k := (x^k - x^{k-1}) - \alpha_{k-1}\bigl(\nabla f(x^k) - \nabla f(x^{k-1})\bigr), \qquad
u_k := x^{k+1} - x^k, \qquad
w_k := \theta_k v_k. \tag{7}
$$
From (6) and (7), two exact algebraic relations follow immediately:
$$
\nabla f(x^k) + \tilde{g}^k = -\frac{1}{\alpha_{k-1}} v_k \in \partial F(x^k), \qquad
\tilde{g}^{k+1} - \tilde{g}^k = \frac{1}{\alpha_k}(w_k - u_k). \tag{8}
$$

### Lemma 1 (One-Line Exact Composite SOS Identity)
*For every $a > 0$, every real Hilbert space $\mathcal{H}$, every proper closed convex $g \colon \mathcal{H} \to (-\infty, +\infty]$, and every $k \ge 1$ of (2) with $x^k \neq x^{k-1}$, the vectors $u_k, w_k$ in (7) satisfy the exact Hilbert-space identity*
$$
(1 + a)\|w_k\|^2 - \Bigl((a - 1)\|u_k\|^2 + 2\langle w_k, u_k \rangle\Bigr)
= (1 + a)\|w_k - u_k\|^2 + 2a\,\alpha_k\langle \tilde{g}^{k+1} - \tilde{g}^k,\, x^{k+1} - x^k \rangle \ge 0. \tag{9}
$$
*In particular, $(a - 1)\|u_k\|^2 + 2\langle w_k, u_k \rangle \le (1 + a)\|w_k\|^2$ holds uniformly for all $a > 0$, with equality whenever $g \equiv 0$ (since $u_k = w_k$).*

**Proof.** By (8), $\alpha_k \langle \tilde{g}^{k+1} - \tilde{g}^k, x^{k+1} - x^k \rangle = \langle w_k - u_k, u_k \rangle = \langle w_k, u_k \rangle - \|u_k\|^2 \ge 0$ by monotonicity of $\partial g$. Expanding the right-hand side of (9) yields
$$
\begin{aligned}
(1 + a)\|w_k - u_k\|^2 + 2a\bigl(\langle w_k, u_k \rangle - \|u_k\|^2\bigr)
&= (1 + a)\bigl(\|w_k\|^2 - 2\langle w_k, u_k \rangle + \|u_k\|^2\bigr) + 2a\langle w_k, u_k \rangle - 2a\|u_k\|^2 \\
&= (1 + a)\|w_k\|^2 - 2\langle w_k, u_k \rangle + (1 - a)\|u_k\|^2 \\
&= (1 + a)\|w_k\|^2 - \bigl((a - 1)\|u_k\|^2 + 2\langle w_k, u_k \rangle\bigr).
\end{aligned}
$$
Because $1 + a > 0$, $2a > 0$, and $\langle \tilde{g}^{k+1} - \tilde{g}^k, x^{k+1} - x^k \rangle \ge 0$, the right-hand side is nonnegative for every $a > 0$. $\square$

> *Remark (Attribution and comparison with prior composite analyses).* In Latafat et al. (2025, online 2024; `arXiv:2301.04431v4`), Young's inequality $2\langle w_k, u_k \rangle \le (1 - a)\|u_k\|^2 + \frac{1}{1-a}\|w_k\|^2$ was applied without $\partial g$-monotonicity, restricting $a \in (0, 1)$ and capping the curvature coefficient at $\max_{a \in (0,1)} a(1-a) = \frac{1}{4}$. Subsequently, **Latafat, Themelis, and Patrinos (`arXiv:2311.18431v2`, Lemma 2.1)** established the firm-nonexpansiveness composite inequality behind Lemma 1, eliminating the $a < 1$ barrier, while Malitsky and Mishchenko (2024, Lemma 12) noted $\|u_k\| \le \|w_k\|$ (a consequence of $\langle w_k, u_k \rangle \ge \|u_k\|^2$) for fixed $a = 1, \lambda = \frac{3}{2}$. Equation (9) displays the exact Hilbert-space SOS residual $\mathcal{R}_k := (1+a)\|w_k - u_k\|^2 + 2a\alpha_k\langle \tilde{g}^{k+1} - \tilde{g}^k, u_k \rangle \ge 0$ explicitly for every $a > 0$.

### Lemma 2 (Exact $\lambda$-Parameterized Local-Curvature Identity)
*For every $k \ge 1$ with $x^k \neq x^{k-1}$ and every $\lambda \ge 0$, with $\ell_k, L_k$ as in (3):*
$$
\|v_k\|^2 - \lambda\langle v_k, x^k - x^{k-1} \rangle
= P_\lambda(\alpha_{k-1}, \ell_k, L_k)\,\|x^k - x^{k-1}\|^2, \tag{10}
$$
*where*
$$
P_\lambda(\alpha_{k-1}, \ell_k, L_k) := 1 - \lambda - (2 - \lambda)\alpha_{k-1}\ell_k + \alpha_{k-1}^2 L_k^2. \tag{11}
$$
*Moreover, $\langle v_k, x^k - x^{k-1} \rangle \le \alpha_{k-1}(F(x^{k-1}) - F(x^k))$, and if $f$ is $\mu$-strongly convex on the segment $[x^{k-1}, x^k]$ ($\mu \ge 0$), then*
$$
\langle v_k, x^k - x^{k-1} \rangle \le \alpha_{k-1}\Bigl(F(x^{k-1}) - F(x^k) - \frac{\mu}{2}\|x^k - x^{k-1}\|^2\Bigr). \tag{12}
$$
*Finally, by convexity of $f$, $\langle v_k, x^k - x^{k-1} \rangle = (1 - \alpha_{k-1}\ell_k)\|x^k - x^{k-1}\|^2 \le \|x^k - x^{k-1}\|^2$, so for every $s \in [0, 2]$:*
$$
\|v_k\|^2 \le \bigl(\alpha_{k-1}^2 L_k^2 + (s - 1)\bigr)\|x^k - x^{k-1}\|^2 + (2 - s)\alpha_{k-1}\bigl(F(x^{k-1}) - F(x^k)\bigr). \tag{13}
$$

**Proof.** Expanding $\|v_k\|^2$ (cf. Latafat et al. 2025, `arXiv:2301.04431v4`, Lemma 2.1) and $\langle v_k, \Delta x_k \rangle$ directly from (7) and (3) gives
$$
\|v_k\|^2 = (1 - 2\alpha_{k-1}\ell_k + \alpha_{k-1}^2 L_k^2)\|\Delta x_k\|^2, \qquad
\langle v_k, \Delta x_k \rangle = (1 - \alpha_{k-1}\ell_k)\|\Delta x_k\|^2,
$$
whose linear combination $\|v_k\|^2 - \lambda\langle v_k, \Delta x_k \rangle$ is immediately (10)–(11). Since $\nabla f(x^k) + \tilde{g}^k = -\frac{1}{\alpha_{k-1}}v_k \in \partial F(x^k)$ by (8), $\mu$-strong convexity of $f$ on $[x^{k-1}, x^k]$ and convexity of $g$ yield
$$
F(x^{k-1}) - F(x^k) \ge \langle \nabla f(x^k) + \tilde{g}^k, x^{k-1} - x^k \rangle + \frac{\mu}{2}\|x^k - x^{k-1}\|^2
= \frac{1}{\alpha_{k-1}}\langle v_k, x^k - x^{k-1} \rangle + \frac{\mu}{2}\|x^k - x^{k-1}\|^2,
$$
proving (12). For (13), set $\lambda = 2 - s \in [0, 2]$ in (10)–(11): since $2 - \lambda = s \ge 0$ and $\ell_k \ge 0$, we have $P_{2-s}(\alpha_{k-1}, \ell_k, L_k) = s - 1 - s\alpha_{k-1}\ell_k + \alpha_{k-1}^2 L_k^2 \le \alpha_{k-1}^2 L_k^2 + s - 1$, and applying (12) with $\mu = 0$ yields (13). $\square$

---

## 3. Theorem 1: Unified $(a, \lambda)$ Composite Family Breaking $1/L$ All the Way to $2/L$

For any parameters $a > 0$ and $\lambda \in (\frac{1}{1+a}, 2]$, define `AdProxGD(a, \lambda)` by (2) together with the step-size update
$$
\alpha_k := \min\left\{\sqrt{c + \theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\alpha_{k-1}}{\sqrt{\frac{1+a}{a}\bigl[P_\lambda(\alpha_{k-1}, \ell_k, L_k)\bigr]_+}}\right\},
\qquad c := \frac{2}{\lambda(1+a)} > 0, \tag{14}
$$
where $[t]_+ := \max\{t, 0\}$ and $P_\lambda$ is given by (11). Define the finite-step growth-floor factor $\Pi(c) \in (0, 1]$ (cf. Latafat, Themelis, & Patrinos `arXiv:2311.18431v2`, Definition 2.6) by letting $\phi_c(t) := \sqrt{c + t}$ and
$$
\Pi(c) := \begin{cases}
1, & c \ge 1, \\
\displaystyle\prod_{\substack{j \ge 1 \\ \phi_c^{(j)}(0) < 1}} \phi_c^{(j)}(0), & c \in (0, 1).
\end{cases} \tag{15}
$$
Because $\phi_c$ is strictly increasing on $[0, \infty)$ with unique positive fixed point $\theta_\infty(c, 1) = \frac{1 + \sqrt{1 + 4c}}{2} > 1$, the product in (15) has finitely many factors (at most $\lceil 2/c \rceil$, and exactly one factor $\Pi(c) = \sqrt{c}$ whenever $c \in [\frac{3 - \sqrt{5}}{2}, 1)$).

> *Prior-art relationship (`PARTIAL_OVERLAP` on $\lambda \ge 1$).* Under the reparameterization $q = \frac{\lambda(1+a)}{2} = \frac{1}{c}$ and $r = \frac{\lambda}{2}$, the $\lambda \in [1, 2]$ ($r \ge \frac{1}{2}$) slice of (14) coincides with **Latafat, Themelis, and Patrinos (`arXiv:2311.18431v2`, Eq. (1.3a), Theorem 1.1, Theorems 2.3–2.4, Definition 2.6)** (and for $a = 1, \lambda \in [1, 2]$ with **Oikonomidis et al., *ICML* 2024, `arXiv:2402.06271v2`, Algorithm 1 & Lemma 3.3**), which already reported the $(a, \lambda) = (1, 1)$ $\sqrt{2}$ improvement over `adaPGM`. Theorem 1 below unifies that regime with the **sub-unit slice $\lambda \in (\frac{1}{1+a}, 1)$** ($r < \frac{1}{2}$, which pushes $t_{\max}(a, \lambda)$ all the way to $2^-$), establishes infinite-dimensional Hilbert-space weak convergence on the $x^0$-inclusive local ball $\mathcal{B}$, and yields the strict composite enlargement of Malitsky–Mishchenko (2020, `arXiv:1910.09529v2`) Algorithm 4.

### Theorem 1 (Global Composite Convergence, Exact Step-Size Floor, and $2/L$-Approaching Regime)
*Let $a > 0$ and $\lambda \in (\frac{1}{1+a}, 2]$, and set $b := \frac{\lambda(1+a)}{2} = \frac{1}{c}$. Consider `AdProxGD(a, \lambda)` (2)–(14) applied to (1) from any $x^0 \in \operatorname{dom} g$, $\alpha_0 > 0$, $\theta_0 \ge 0$. For any $x^\star \in \mathcal{X}^\star$, define the composite Lyapunov sequence*
$$
V_k(x^\star) := \|x^k - x^\star\|^2 + a\|x^k - x^{k-1}\|^2 + 2\alpha_{k-1}(1 + b\,\theta_{k-1})\bigl(F(x^{k-1}) - F^\star\bigr), \qquad k \ge 1. \tag{16}
$$
*Then:*
1. *(Exact One-Step Descent and Boundedness):* For every $k \ge 1$, letting $\omega_k := 2\alpha_k(1 + b\theta_k) - 2b\alpha_{k+1}\theta_{k+1} \ge 0$ denote the scalar ergodic weight and $w_k := \theta_k v_k \in \mathcal{H}$ the scaled forward vector in (7) (with $w_k = u_k = 0$ and $\tilde{g}^{k+1} = \tilde{g}^k$ after exact termination),
   $$
   V_{k+1}(x^\star) + \omega_{k-1}\bigl(F(x^{k-1}) - F^\star\bigr) + (1+a)\|w_k - u_k\|^2 + 2a\alpha_k\langle \tilde{g}^{k+1} - \tilde{g}^k, x^{k+1} - x^k \rangle \le V_k(x^\star). \tag{17}
   $$
   Consequently, setting
   $$
   R := \max\bigl\{\|x^0 - x^\star\|,\; \sqrt{V_1(x^\star)}\bigr\}, \qquad \mathcal{B} := \{x \in \mathcal{H} : \|x - x^\star\| \le R\},
   $$
   every iterate satisfies $x^k \in \mathcal{B}$ for **all $k \ge 0$** (including $x^0$), so $\nabla f$ admits a finite local Lipschitz constant $L_{\mathrm{loc}} \ge 0$ on the closed convex ball $\mathcal{B}$, and $0 \le \ell_k \le L_k \le L_{\mathrm{loc}}$ holds for **all $k \ge 1$** (including $k = 1$).
2. *(Exact Invariant Step-Size Lower Bound):* If $L_{\mathrm{loc}} > 0$, set $\alpha_\star := \frac{\sqrt{\min(1, \lambda) - \frac{1}{1+a}}}{L_{\mathrm{loc}}} > 0$. Then for every $k \ge 0$,
   $$
   \alpha_k \ge \alpha_{\min}(a, \lambda; L_{\mathrm{loc}}) := \Pi(c)\,\min\{\alpha_0, \alpha_\star\} > 0. \tag{18}
   $$
   *(If $L_{\mathrm{loc}} = 0$, then $\alpha_k \ge \Pi(c)\alpha_0 > 0$ for all $k \ge 0$.)*
3. *(Non-Asymptotic $O(1/K)$ Objective Rate and Full Weak Convergence):* For every $K \ge 1$, the ergodic average $\hat{x}^K := \frac{1}{S_K}\bigl(2\alpha_K(1+b\theta_K)x^K + \sum_{k=1}^{K-1} \omega_k x^k\bigr)$ with $S_K := 2\sum_{k=1}^K \alpha_k + 2b\alpha_1\theta_1$ satisfies
   $$
   \min_{1 \le k \le K}\bigl(F(x^k) - F^\star\bigr) \le F(\hat{x}^K) - F^\star \le \frac{V_1(x^\star)}{2\sum_{k=1}^K \alpha_k + 2b\alpha_1\theta_1} \le \frac{V_1(x^\star)}{2 K\,\alpha_{\min}(a, \lambda; L_{\mathrm{loc}})}. \tag{19}
   $$
   Moreover, the entire iterate sequence $\{x^k\}$ converges weakly in $\mathcal{H}$ (strongly when $\dim \mathcal{H} < \infty$) to a solution $x^\infty \in \mathcal{X}^\star$.
4. *(Constant-Curvature Equilibrium, Approach to $2/L$, and Special Slices):*
   - **(i) Approaching $2/L$ via $\lambda \in (\frac{1}{1+a}, 1)$:** On constant curvature $\ell_k = L_k = L$, the exact equilibrium step size $t = \alpha L$ solving $\frac{1+a}{a} P_\lambda(t/L, L, L) = 1$ is
     $$
     t_{\max}(a, \lambda) = \frac{(2 - \lambda) + \sqrt{(2 - \lambda)^2 + 4\bigl(\lambda - \frac{1}{1+a}\bigr)}}{2} \in (1, 2), \tag{20}
     $$
     satisfying $\sup_{a > 0,\, \lambda \in (\frac{1}{1+a}, 2]} t_{\max}(a, \lambda) = 2$ (attained inside the sub-unit regime $\lambda = \frac{1 + \delta}{1 + a} < 1$ as $a \to \infty$ for any fixed $\delta \in (0, 1]$, which simultaneously preserves $c = \frac{2}{1+\delta} \ge 1$ and $\Pi(c) = 1$). No adaptive rule admitting constant step $\alpha$ on $f(x) = \frac{L}{2}x^2$ can exceed $2/L$.
   - **(ii) Recovery of the $\sqrt{2}\times$ Upgrade over `adaPGM` ($\lambda = 1$):** Setting $a = 1, \lambda = 1$ recovers the $\sqrt{2}\times$ upgrade of `adaPGM` already reported in Latafat–Themelis–Patrinos (`arXiv:2311.18431v2`, Theorem 1.1): it preserves the growth bound $\sqrt{1 + \theta_{k-1}}$ ($c = 1$) while replacing `adaPGM`'s curvature denominator $2\sqrt{[\alpha_{k-1}\ell_k(\alpha_{k-1}c_k - 1)]_+}$ by $\sqrt{2[\alpha_{k-1}\ell_k(\alpha_{k-1}c_k - 1)]_+}$, raising the step-size floor from $\frac{1}{2L_{\mathrm{loc}}}$ to $\frac{1}{\sqrt{2}L_{\mathrm{loc}}}$ and equilibrium from $\frac{1+\sqrt{2}}{2L} \approx \frac{1.2071}{L}$ to $\frac{1+\sqrt{3}}{2L} \approx \frac{1.3660}{L}$.
   - **(iii) Pure-$L_k$ Dominance over `AdGD-2`/`AdProxGD` ($\lambda = 2$):** Setting $\lambda = 2$ eliminates $\ell_k$ completely (overlapping the $r = 1$ slice of `arXiv:2311.18431v2`):
     $$
     \alpha_k = \min\left\{\sqrt{\frac{1}{1+a} + \theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\alpha_{k-1}}{\sqrt{\frac{1+a}{a}[\alpha_{k-1}^2 L_k^2 - 1]_+}}\right\}, \qquad t_{\max}(a, 2) = \sqrt{1 + \frac{a}{1+a}} \to \sqrt{2}. \tag{21}
     $$
     At $a = \frac{1}{2}$ (identical growth constant $c = \frac{2}{3}$ as `AdGD-2`/`AdProxGD`), $t_{\max}(\frac{1}{2}, 2) = \frac{2}{\sqrt{3}} \approx 1.1547 > 1$, and at $a = 1$, $t_{\max}(1, 2) = \sqrt{\frac{3}{2}} \approx 1.2247 > 1$.
   - **(iv) Composite Type-I Dominance over Algorithm 4 (Malitsky–Mishchenko 2020, `arXiv:1910.09529v2`):** For every $\gamma \in (0, 1)$, setting $a = \frac{\gamma^2}{1-\gamma^2}$ and using (13) at $s = 1$ certifies global composite convergence (with all conclusions (1)–(3) on $\mathcal{B} = \overline{B}(x^\star, R)$ and $\alpha_{\min} = \Pi(2(1-\gamma^2))\min\{\alpha_0, \frac{\gamma}{L_{\mathrm{loc}}}\}$) for
     $$
     \alpha_k = \min\left\{\sqrt{2(1 - \gamma^2) + \theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\gamma}{L_k}\right\}, \tag{22}
     $$
     strictly enlarging Algorithm 4's growth constant $2(1-\gamma)$ by $1+\gamma \in (1, 2)$ across all $\gamma \in (0, 1)$ and generalizing it from $g \equiv 0$ to arbitrary proper closed convex $g$.

**Proof.**
*Part 1.* If $x^k = x^{k-1}$, then $x^k \in \mathcal{X}^\star$ and (17) holds with equality under the exact-termination convention ($V_{k+1}(x^\star) = \|x^k - x^\star\|^2 \le V_k(x^\star)$, $\omega_{k-1} = 0$). Assume $x^k \neq x^{k-1}$. From (6), $x^{k+1} - x^k = -\alpha_k(\nabla f(x^k) + \tilde{g}^{k+1})$, so expanding $\|x^{k+1} - x^\star\|^2$ around $x^k - x^\star$ gives
$$
\|x^{k+1} - x^\star\|^2 = \|x^k - x^\star\|^2 - \|u_k\|^2 - 2\alpha_k\langle \nabla f(x^k) + \tilde{g}^{k+1}, x^{k+1} - x^\star \rangle. \tag{23}
$$
Splitting $\langle \nabla f(x^k), x^{k+1} - x^\star \rangle = \langle \nabla f(x^k), x^k - x^\star \rangle + \langle \nabla f(x^k) + \tilde{g}^k, u_k \rangle - \langle \tilde{g}^k, u_k \rangle$ and applying convexity of $f$ at $(x^\star, x^k)$, convexity of $g$ at $(x^\star, x^{k+1})$ and $(x^{k+1}, x^k)$ (canceling $g(x^{k+1})$ exactly, as in Malitsky–Mishchenko 2024, §4), together with $\alpha_k(\nabla f(x^k) + \tilde{g}^k) = -\theta_k v_k = -w_k$ from (8), yields
$$
\|x^{k+1} - x^\star\|^2 + 2\alpha_k\bigl(F(x^k) - F^\star\bigr) \le \|x^k - x^\star\|^2 - \|u_k\|^2 + 2\langle w_k, u_k \rangle. \tag{24}
$$
Adding $a\|u_k\|^2$ to both sides of (24) and substituting Lemma 1 (identity (9)) gives
$$
\|x^{k+1} - x^\star\|^2 + a\|u_k\|^2 + 2\alpha_k\bigl(F(x^k) - F^\star\bigr) + \mathcal{R}_k \le \|x^k - x^\star\|^2 + (1 + a)\theta_k^2\|v_k\|^2, \tag{25}
$$
where $\mathcal{R}_k := (1+a)\|w_k - u_k\|^2 + 2a\alpha_k\langle \tilde{g}^{k+1} - \tilde{g}^k, u_k \rangle \ge 0$. Applying Lemma 2 (eqs. (10)–(12) with $\mu = 0$) to $\|v_k\|^2$ in (25) gives
$$
(1 + a)\theta_k^2\|v_k\|^2 \le (1 + a)\theta_k^2 P_\lambda(\alpha_{k-1}, \ell_k, L_k)\,\|\Delta x_k\|^2 + 2b\alpha_k\theta_k\bigl(F(x^{k-1}) - F(x^k)\bigr). \tag{26}
$$
By the curvature cap in (14), $(1 + a)\theta_k^2 P_\lambda(\alpha_{k-1}, \ell_k, L_k) \le a$. By the growth cap in (14), $\theta_k^2 \le c + \theta_{k-1} = \frac{1}{b} + \theta_{k-1}$, hence $2b\alpha_k\theta_k = 2b\alpha_{k-1}\theta_k^2 \le 2\alpha_{k-1}(1 + b\theta_{k-1})$, i.e., $\omega_{k-1} = 2\alpha_{k-1}(1 + b\theta_{k-1}) - 2b\alpha_k\theta_k \ge 0$. Substituting (26) into (25) and moving $2b\alpha_k\theta_k(F(x^k) - F^\star)$ to the left-hand side immediately yields (17). By induction from (17), $\|x^k - x^\star\|^2 \le V_k(x^\star) \le V_1(x^\star) \le R^2$ for all $k \ge 1$, while $\|x^0 - x^\star\| \le R$ by definition of $R$; hence $x^k \in \mathcal{B}$ for all $k \ge 0$.

*Part 2.* Because **both** $x^{k-1}$ and $x^k$ lie in $\mathcal{B}$ for every $k \ge 1$ (explicitly including $k = 1$, since $x^0 \in \mathcal{B}$), we have $0 \le \ell_k \le L_k \le L_{\mathrm{loc}}$ for all $k \ge 1$ (whenever $x^k \neq x^{k-1}$; at exact termination the curvature cap is $+\infty$). Assume $L_{\mathrm{loc}} > 0$. First observe two properties of the curvature cap $\alpha_k^{\mathrm{curv}} := \alpha_{k-1} / \sqrt{\frac{1+a}{a}[P_\lambda(\alpha_{k-1}, \ell_k, L_k)]_+}$ valid for every $k \ge 1$:
- If $\lambda \in (\frac{1}{1+a}, 1]$: since $2 - \lambda > 0$ and $\ell_k \ge 0$, $P_\lambda \le 1 - \lambda + \alpha_{k-1}^2 L_{\mathrm{loc}}^2$. Whenever $P_\lambda > 0$, $(\alpha_k^{\mathrm{curv}})^{-2} = \frac{1+a}{a}\frac{P_\lambda}{\alpha_{k-1}^2} \le \frac{1+a}{a}(\frac{1-\lambda}{\alpha_{k-1}^2} + L_{\mathrm{loc}}^2)$. Because $1 - \lambda \ge 0$, the right-hand side is nonincreasing in $\alpha_{k-1}$; at $\alpha_\star = \sqrt{\lambda - \frac{1}{1+a}}/L_{\mathrm{loc}}$, the exact identity
  $$
  \frac{1+a}{a}\left(\frac{1-\lambda}{\alpha_\star^2} + L_{\mathrm{loc}}^2\right)
  = \frac{1+a}{a} L_{\mathrm{loc}}^2 \frac{\frac{a}{1+a}}{\lambda - \frac{1}{1+a}} = \frac{1}{\alpha_\star^2} \tag{27}
  $$
  shows that $\alpha_{k-1} \ge \alpha_\star \implies \alpha_k^{\mathrm{curv}} \ge \alpha_\star$ (regardless of how large $\alpha_{k-1}$ is), whereas $\alpha_{k-1} < \alpha_\star \implies \frac{1+a}{a}P_\lambda < 1 \implies \alpha_k^{\mathrm{curv}} > \alpha_{k-1}$.
- If $\lambda \in (1, 2]$: since $1 - \lambda < 0$ and $2 - \lambda \ge 0$, $P_\lambda < \alpha_{k-1}^2 L_{\mathrm{loc}}^2$, so $\alpha_k^{\mathrm{curv}} > \frac{\sqrt{a/(1+a)}}{L_{\mathrm{loc}}} = \alpha_\star$ for every $\alpha_{k-1} > 0$.

Now let $M_0 := \min\{\alpha_0, \alpha_\star\} > 0$ and fix any $k \ge 0$. If $\alpha_k \ge M_0$, (18) holds trivially since $\Pi(c) \le 1$. Otherwise, let $j < k$ be the largest index such that $\alpha_j \ge M_0$ (which exists because $\alpha_0 \ge M_0$). Then $\alpha_i < M_0 \le \alpha_\star$ for every $i \in \{j+1, \dots, k\}$. At $i = j + 1$ (valid even for $j = 0$, because $x^0 \in \mathcal{B}$ guarantees $L_1 \le L_{\mathrm{loc}}$), if $\alpha_j \ge \alpha_\star$ then $\alpha_{j+1}^{\mathrm{curv}} \ge \alpha_\star \ge M_0$, and if $\alpha_j < \alpha_\star$ then $\alpha_{j+1}^{\mathrm{curv}} > \alpha_j \ge M_0$; in either case $\alpha_{j+1} < M_0$ forces the growth bound to be active at $i = j + 1$, so $\theta_{j+1} = \sqrt{c + \theta_j} \ge \sqrt{c} = \phi_c^{(1)}(0)$. For every subsequent index $i \in \{j+2, \dots, k\}$, since $\alpha_{i-1} < M_0 \le \alpha_\star$ we have $\alpha_i^{\mathrm{curv}} > \alpha_{i-1}$, so either (a) the curvature bound is active and $\theta_i > 1$, or (b) the growth bound is active and $\theta_i = \sqrt{c + \theta_{i-1}} = \phi_c(\theta_{i-1})$. By induction on $r = i - j \ge 1$, $\theta_{j+r} \ge \min\{1, \phi_c^{(r)}(0)\}$ (indeed, once $\theta_{i-1} \ge 1$, both $\alpha_i^{\mathrm{curv}}/\alpha_{i-1} > 1$ and $\sqrt{c + \theta_{i-1}} > 1$, so $\theta$ stays $> 1$ thereafter). Hence
$$
\frac{\alpha_k}{\alpha_j} = \prod_{r=1}^{k-j} \theta_{j+r} \ge \prod_{r=1}^{k-j} \min\bigl\{1, \phi_c^{(r)}(0)\bigr\} \ge \Pi(c),
$$
proving $\alpha_k \ge \Pi(c)\alpha_j \ge \Pi(c)M_0$. The case $L_{\mathrm{loc}} = 0$ is identical with $\alpha_\star = +\infty$. *(Notice why including $x^0$ in $\mathcal{B}$ is essential: if $\mathcal{B}$ were restricted to $\overline{B}(x^\star, \sqrt{V_1})$, $x^0$ could lie outside that ball and $L_1$ could exceed its local Lipschitz constant, breaking the $k = 1$ floor.)*

*Part 3.* Summing (17) from $k = 1$ to $K$, dropping the nonnegative $\omega_0(F(x^0) - F^\star)$ term, and noting $\sum_{k=1}^{K-1} \omega_k + 2\alpha_K(1 + b\theta_K) = 2\sum_{k=1}^K \alpha_k + 2b\alpha_1\theta_1 = S_K$ gives $S_K(F(\hat{x}^K) - F^\star) \le V_1(x^\star)$ by convexity of $F$, proving (19). For full weak convergence in $\mathcal{H}$, assume $L_{\mathrm{loc}} > 0$ (if $L_{\mathrm{loc}} = 0$, $\nabla f(x^k) \equiv \nabla f(x^\star)$ identically on $\mathcal{B}$). For each $k \ge 1$, set $\tilde{z}_k := x^\star - \frac{1}{L_{\mathrm{loc}}}(\nabla f(x^\star) - \nabla f(x^k))$; since $x^k, x^\star \in \mathcal{B}$ and $\nabla f$ is $L_{\mathrm{loc}}$-Lipschitz on $\mathcal{B}$, $\|\tilde{z}_k - x^\star\| \le \|x^k - x^\star\| \le R$, so $\tilde{z}_k \in \mathcal{B}$ and the segment $[x^\star, \tilde{z}_k] \subset \mathcal{B}$. Applying the descent lemma on $[x^\star, \tilde{z}_k]$ to the convex function $\tilde{\phi}_k(w) := f(w) - \langle \nabla f(x^k), w \rangle$ (globally minimized at $x^k$) yields the local Baillon–Haddad bound on $\mathcal{B}$ without enlarging the radius:
$$
f(x^\star) - f(x^k) \ge \langle \nabla f(x^k), x^\star - x^k \rangle + \frac{1}{2 L_{\mathrm{loc}}}\|\nabla f(x^k) - \nabla f(x^\star)\|^2.
$$
Using this in place of plain convexity of $f$ at $(x^\star, x^k)$ in (24) appends $+\frac{\alpha_k}{L_{\mathrm{loc}}}\|\nabla f(x^k) - \nabla f(x^\star)\|^2$ to the left-hand side of (17), whence $\sum_{k=1}^\infty \alpha_k\|\nabla f(x^k) - \nabla f(x^\star)\|^2 \le L_{\mathrm{loc}} V_1(x^\star) < \infty$. Because $\alpha_k \ge \alpha_{\min} > 0$, $\|\nabla f(x^k) - \nabla f(x^\star)\| \to 0$ strongly, and hence $\|\nabla f(x^k) - \nabla f(x^{k+1})\| \le \|\nabla f(x^k) - \nabla f(x^\star)\| + \|\nabla f(x^{k+1}) - \nabla f(x^\star)\| \to 0$ as well. Next, applying the composite $\delta_k$ telescoping inequality of Malitsky and Mishchenko (2024, `arXiv:2308.02261v2`, proof of Theorem 3) — setting $x = x^k$ in $\langle \frac{x^{k+1}-x^k}{\alpha_k} + \nabla f(x^k), x - x^{k+1} \rangle \ge g(x^{k+1}) - g(x)$ and applying Young's inequality — yields
$$
\frac{1}{2\alpha_k}\|x^{k+1} - x^k\|^2 \le \frac{\alpha_k}{2}\|\nabla f(x^k) - \nabla f(x^\star)\|^2 + \psi(x^k) - \psi(x^{k+1}), \tag{28}
$$
where $\psi(x) := g(x) - g(x^\star) + \langle \nabla f(x^\star), x - x^\star \rangle \ge 0$ (since $-\nabla f(x^\star) \in \partial g(x^\star)$). Summing (28) over $k \ge 1$ gives $\sum_{k=1}^\infty \frac{1}{\alpha_k}\|x^{k+1} - x^k\|^2 \le L_{\mathrm{loc}} V_1(x^\star) + 2\psi(x^1) < \infty$, and since $\alpha_k \ge \alpha_{\min} > 0$,
$$
\frac{\|x^{k+1} - x^k\|}{\alpha_k} \le \frac{1}{\sqrt{\alpha_{\min}}}\sqrt{\frac{\|x^{k+1} - x^k\|^2}{\alpha_k}} \longrightarrow 0. \tag{29}
$$
Consequently, in the prox-convexity inequality $\frac{1}{\alpha_k}\langle x^{k+1} - x^k, x - x^{k+1}\rangle + \langle \nabla f(x^k) - \nabla f(x^{k+1}), x - x^{k+1}\rangle \ge F(x^{k+1}) - F(x)$ (valid for every $x \in \mathcal{H}$), the left-hand side converges to $0$ as $k \to \infty$ (since $\{x^k\}$ is bounded and both $\frac{\|x^{k+1}-x^k\|}{\alpha_k} \to 0$ and $\|\nabla f(x^k) - \nabla f(x^{k+1})\| \to 0$). By weak sequential lower semicontinuity of $F$, every weak cluster point $\bar{x}$ of $\{x^k\}$ satisfies $F(\bar{x}) \le \liminf F(x^{k_j}) \le F(x)$ for all $x$, so $\bar{x} \in \mathcal{X}^\star$. Finally, $V_k(x^\star) = \|x^k - x^\star\|^2 + B_k$ is nonincreasing and bounded below, where $B_k := a\|x^k - x^{k-1}\|^2 + 2\alpha_{k-1}(1+b\theta_{k-1})(F(x^{k-1}) - F^\star)$ is **independent of $x^\star$**. Hence for any two weak cluster points $\bar{x}_1, \bar{x}_2 \in \mathcal{X}^\star$, the difference $V_k(\bar{x}_1) - V_k(\bar{x}_2) = 2\langle x^k, \bar{x}_2 - \bar{x}_1\rangle + \|\bar{x}_1\|^2 - \|\bar{x}_2\|^2$ has a finite limit as $k \to \infty$, forcing $\langle \bar{x}_1, \bar{x}_2 - \bar{x}_1\rangle = \langle \bar{x}_2, \bar{x}_2 - \bar{x}_1\rangle$, i.e., $\|\bar{x}_1 - \bar{x}_2\|^2 = 0$. Therefore $\{x^k\}$ has a unique weak cluster point $x^\infty \in \mathcal{X}^\star$, so $x^k \rightharpoonup x^\infty$.

*Part 4.* Solving $P_\lambda(t/L, L, L) = \frac{a}{1+a}$, i.e., $t^2 - (2-\lambda)t + (\frac{1}{1+a} - \lambda) = 0$, gives the unique positive root (20). Setting $u := \frac{1}{1+a} \to 0^+$ along $\lambda = (1+\delta)u$ ($\delta \in (0, 1]$), the discriminant in (20) expands as $(2 - (1+\delta)u)^2 + 4\delta u = 4 - 4u + (1+\delta)^2 u^2$, so its square root is $2 - u + O(u^2)$, and hence
$$
t_{\max}\!\left(a, \frac{1+\delta}{1+a}\right) = \frac{\bigl(2 - (1+\delta)u\bigr) + \bigl(2 - u + O(u^2)\bigr)}{2} = 2 - \frac{1 + \delta/2}{1 + a} + O\!\left((1 + a)^{-2}\right) \longrightarrow 2^-
$$
as $a \to \infty$, while $c = \frac{2}{1+\delta} \ge 1$. Items (ii)–(iii) are direct substitutions of $(a, \lambda) = (1, 1)$ and $\lambda = 2$. Item (iv) follows by replacing (10)–(11) with (13) at $s = 1$ (giving $(1+a)\alpha_k^2 L_k^2 \le a$, i.e., $\alpha_k L_k \le \gamma$ for $a = \frac{\gamma^2}{1-\gamma^2}$, with $b = \frac{1+a}{2} = \frac{1}{2(1-\gamma^2)}$ and $c = \frac{1}{b} = 2(1-\gamma^2)$; since $L_k \le L_{\mathrm{loc}}$ on $\mathcal{B}$ for all $k \ge 1$, $\alpha_k^{\mathrm{curv}} = \frac{\gamma}{L_k} \ge \frac{\gamma}{L_{\mathrm{loc}}} = \alpha_\star$ for all $k \ge 1$, so the floor proof of Part 2 applies verbatim). $\square$

---

## 4. Theorem 2: Memoryless Multiplicative Growth and the Exact $\rho = 2$ Wall

To partially address Question 1 of Malitsky and Mishchenko (2024, §2) — which asks whether growth control is needed at all — we analyze **memoryless** constant multiplicative step-size growth $\alpha_k \le \rho\,\alpha_{k-1}$ ($\rho > 1$, with zero dependence on $\theta_{k-1}$), establishing exact convergent regimes and exact multi-step Huber divergence/limit-cycle windows (leaving the complementary intermediate region outside those multi-step windows open; see §8). Throughout Sections 4–5, let $H_1 \colon \mathbb{R} \to \mathbb{R}$ denote the standard $1$-smooth convex **Huber function**, which is $1$-strongly convex on $[-1, 1]$ (around its unique minimizer $x^\star = 0$) and affine on the tails $|x| \ge 1$:
$$
H_1(x) := \begin{cases} \frac{1}{2}x^2, & |x| \le 1, \\ |x| - \frac{1}{2}, & |x| > 1, \end{cases}
\qquad
H_1'(x) = \begin{cases} x, & |x| \le 1, \\ \operatorname{sign}(x), & |x| > 1. \end{cases} \tag{30}
$$

### Theorem 2 (Memoryless Multiplicative Convergence vs. Exact $\rho\gamma = 2$ and $\rho = 2$ Converses)
1. *(Positive Half — Zero $\theta_{k-1}$-Memory Suffices in Convergent Regimes, Even Up to $2/L$):* Let $R := \max\{\|x^0 - x^\star\|, \sqrt{V_1(x^\star)}\}$ and let $L_{\mathrm{loc}}$ be the Lipschitz constant of $\nabla f$ on $\mathcal{B} := \overline{B}(x^\star, R)$.
   - **(a) Memoryless Type-I `AdProxGD`:** For every $\gamma \in (0, \frac{1}{\sqrt{2}})$ and every constant growth factor $1 < \rho \le \sqrt{2(1 - \gamma^2)}$, the memoryless rule $\alpha_k := \min\{\rho\,\alpha_{k-1},\; \frac{\gamma}{L_k}\}$ applied to composite (1) enjoys all guarantees of Theorem 1(1)–(3) with $\alpha_{\min} = \min\{\alpha_0, \frac{\gamma}{L_{\mathrm{loc}}}\}$ (or $\alpha_0$ if $L_{\mathrm{loc}} = 0$).
   - **(b) Memoryless Coupled `AdProxGD(a, \lambda)` Approaching $2/L$:** For every $a > 0$, $\lambda \in (\frac{1}{1+a}, \frac{2}{1+a})$, and constant growth factor $1 < \rho \le \sqrt{\frac{2}{\lambda(1+a)}}$, the memoryless rule
     $$
     \alpha_k := \min\left\{\rho\,\alpha_{k-1},\;\; \frac{\alpha_{k-1}}{\sqrt{\frac{1+a}{a}[P_\lambda(\alpha_{k-1}, \ell_k, L_k)]_+}}\right\} \tag{31}
     $$
     enjoys all guarantees of Theorem 1(1)–(3) with $\alpha_{\min} = \min\{\alpha_0, \alpha_\star\}$, and along $\lambda = \frac{1+\delta}{1+a}$ ($\delta \in (0, 1)$, $\rho = \sqrt{\frac{2}{1+\delta}} \in (1, \sqrt{2})$) satisfies $t_{\max}(a, \lambda) \to 2^-$ as $a \to \infty$.
2. *(Negative Half — Exact Sharp Huber Converses for Memoryless Type-I `AdGD`):* Consider $\alpha_k = \min\{\rho\,\alpha_{k-1}, \frac{\gamma}{L_k}\}$ on $H_1 \in \mathcal{F}_{0, 1}(\mathbb{R})$ with $\gamma \in (0, 2)$ and $\rho > 1$:
   - **(a) Single-flat-step boundary $\rho\gamma = 2$:** Whenever $\rho\gamma > 2$, setting $r := \frac{\rho\gamma}{2} > 1$, for every $\alpha_0 > \frac{2(r+1)}{2-\gamma}$ and $x^0 = -a_0 := -\frac{1 - \gamma/2}{r + 1}\alpha_0 < -1$, $x^1 = b_0 := \frac{r + \gamma/2}{r + 1}\alpha_0 > 1$, the iterates satisfy the exact self-similar law
     $$
     x^{2j} = (-1)^{j+1} r^j a_0, \qquad x^{2j+1} = (-1)^j r^j b_0, \qquad \alpha_{2j} = r^j \alpha_0, \qquad |x^{2j}| \to +\infty \quad (j \ge 0). \tag{32}
     $$
     At $\rho\gamma = 2$ ($r = 1$), (32) yields an exact non-convergent period-4 limit cycle $(-a_0, b_0, a_0, -b_0)$ for every $\alpha_0 > \frac{4}{2-\gamma}$.
   - **(b) Universal $\rho = 2$ Wall Across Arbitrarily Small $\gamma \to 0^+$:** Whenever $\rho \ge 2$, for **every integer $m \ge 1$** and every $\gamma$ in the nonempty open interval
     $$
     \gamma \in \left(\frac{2}{\rho^m},\;\; \frac{2(\rho - 1)}{\rho^m - 1}\right) \qquad \left(\text{at }\rho = 2:\; \gamma \in \left(\frac{2}{2^m},\; \frac{2}{2^m - 1}\right)\right), \tag{33}
     $$
     setting $r_m := \frac{\gamma}{2}\rho^m > 1$ and $S_m := \frac{\gamma}{2}\frac{\rho^m - 1}{\rho - 1} \in (0, 1)$, for every $\alpha_0 > \frac{r_m + 1}{1 - S_m}$ and $x^0 = -a_0 := -\frac{1 - S_m}{r_m + 1}\alpha_0 < -1$, $x^1 = b_0 := \alpha_0 - a_0 > 1$, the iterates execute an exact $(m+1)$-step half-cycle with $1$ curvature-active step followed by $m$ flat growth-active steps, multiplying $(|x|, \alpha)$ by $r_m > 1$ every $m+1$ iterations:
     $$
     x^{j(m+1)} = (-1)^{j+1} r_m^j a_0, \qquad x^{j(m+1)+1} = (-1)^j r_m^j b_0, \qquad \alpha_{j(m+1)} = r_m^j \alpha_0 \to +\infty. \tag{34}
     $$
     Furthermore, whenever $r_m > 1$ (including Part 2(a)), exponential divergence $|x^{j(m+1)}| \sim \frac{1 - S_m}{r_m + 1} r_m^j \alpha_0 \to +\infty$ holds on the entire open basin of $(x^0, \alpha_0)$ given in Theorem 3(1) (taking $c = \rho^2, d = 0$). At each left endpoint $\gamma = \frac{2}{\rho^m}$ ($r_m = 1$, $S_m = \frac{1 - \rho^{-m}}{\rho - 1} < 1$), (34) yields an exact period-$2(m+1)$ limit cycle bounded away from $x^\star = 0$.

**Proof.**
*Part 1.* Because $\theta_{k-1} \ge 0$, replacing $\sqrt{c + \theta_{k-1}}$ by the smaller constant $\rho \le \sqrt{c}$ ensures $\theta_k^2 \le \rho^2 \le c \le c + \theta_{k-1}$, so Theorem 1(1) holds verbatim and $\{x^k\}_{k \ge 0} \subset \mathcal{B}$, giving $0 \le \ell_k \le L_k \le L_{\mathrm{loc}}$ for every $k \ge 1$ (including $k = 1$). For the step-size floor (assuming $L_{\mathrm{loc}} > 0$), set $M_0 := \min\{\alpha_0, \alpha_\star\} > 0$ (with $\alpha_\star = \gamma/L_{\mathrm{loc}}$ in (a) and $\alpha_\star = \sqrt{\min(1, \lambda) - \frac{1}{1+a}}/L_{\mathrm{loc}}$ in (b)). We prove $\alpha_k \ge M_0$ by induction on $k \ge 0$: the base $k = 0$ holds by definition. Given $\alpha_{k-1} \ge M_0$:
- If $\alpha_{k-1} \ge \alpha_\star$, then $\rho\alpha_{k-1} > \alpha_{k-1} \ge \alpha_\star$ and $\alpha_k^{\mathrm{curv}} \ge \alpha_\star$ (by Theorem 1(2) / $\gamma/L_k \ge \gamma/L_{\mathrm{loc}}$), so $\alpha_k \ge \alpha_\star \ge M_0$.
- If $M_0 \le \alpha_{k-1} < \alpha_\star$, then $\rho\alpha_{k-1} > \alpha_{k-1} \ge M_0$ and $\alpha_k^{\mathrm{curv}} > \alpha_{k-1} \ge M_0$, so $\alpha_k > \alpha_{k-1} \ge M_0$.

Thus $\alpha_k \ge M_0 = \min\{\alpha_0, \alpha_\star\}$ for all $k \ge 0$, and Theorem 1(3) follows verbatim.

*Part 2.* We prove the general $(m+1)$-step self-similar orbit for any $\rho > 1$, $m \ge 1$, and $\gamma \in (0, 2)$ with $r_m := \frac{\gamma}{2}\rho^m \ge 1$ and $S_m := \frac{\gamma}{2}\frac{\rho^m - 1}{\rho - 1} \in (0, 1)$, i.e., $\gamma \in [\frac{2}{\rho^m}, \frac{2(\rho-1)}{\rho^m - 1})$ (Part 2(a) is the $m = 1$ specialization, where $S_1 = \frac{\gamma}{2} < 1$ holds automatically for all $\gamma \in (0, 2)$). Compute the window width:
$$
\frac{2(\rho - 1)}{\rho^m - 1} - \frac{2}{\rho^m} = \frac{2\bigl(\rho^m(\rho - 2) + 1\bigr)}{\rho^m(\rho^m - 1)}.
$$
This interval is nonempty whenever $\rho^m(\rho - 2) + 1 > 0$: for $\rho \ge 2$ this holds for **all** $m \ge 1$ (giving infinitely many windows accumulating at $0^+$), while for $1 < \rho < 2$ it holds for finitely many $m \ge 1$ (for instance, at $(\rho, \gamma, m) = (\frac{9}{5}, \frac{2}{3}, 2)$ we have $r_2 = \frac{27}{25} > 1$ and $S_2 = \frac{14}{15} < 1$, already certifying exponential divergence strictly inside $\rho < \min(2, 2/\gamma)$).
For any $\gamma \in [\frac{2}{\rho^m}, \frac{2(\rho-1)}{\rho^m - 1})$, we have $r_m = \frac{\gamma}{2}\rho^m \ge 1$ and $S_m = \frac{\gamma}{2}\frac{\rho^m - 1}{\rho - 1} < 1$. Because $\alpha_0 > \frac{r_m + 1}{1 - S_m}$, we have $a_0 = \frac{1 - S_m}{r_m + 1}\alpha_0 > 1$ and
$$
b_0 - S_m\alpha_0 = (\alpha_0 - a_0) - S_m\alpha_0 = (1 - S_m)\alpha_0 - a_0 = (r_m + 1)a_0 - a_0 = r_m a_0 \ge a_0 > 1.
$$
Now trace one half-cycle from $x^0 = -a_0 < -1$ ($H_1'(x^0) = -1$) and $x^1 = x^0 - \alpha_0(-1) = b_0 > 1$ ($H_1'(x^1) = +1$):
- *Crossing step ($k = 1$):* $\Delta x_1 = b_0 + a_0 = \alpha_0$ and $\Delta g_1 = 2$, so $L_1 = \frac{2}{\alpha_0}$. Since $\frac{\gamma}{2} < 1 < \rho$, $\alpha_1 = \min\{\rho\alpha_0, \frac{\gamma}{2}\alpha_0\} = \frac{\gamma}{2}\alpha_0$, and $x^2 = b_0 - \alpha_1 \ge b_0 - S_m\alpha_0 = r_m a_0 \ge a_0 > 1$.
- *Induction over the $m$ flat steps ($k = 1, \dots, m$):* We show by induction on $i \in \{1, \dots, m\}$ that $x^1, \dots, x^{i+1} > 1$ and $\alpha_j = \frac{\gamma}{2}\rho^{j-1}\alpha_0$ for all $1 \le j \le i$. The base case $i = 1$ was just verified. For $1 \le i \le m$, given $x^1, \dots, x^{i+1} > 1$ and $\alpha_j = \frac{\gamma}{2}\rho^{j-1}\alpha_0$ ($1 \le j \le i$), we have $H_1'(x^{i+1}) = H_1'(x^i) = +1$, so $\Delta g_{i+1} = 0$, $L_{i+1} = 0$ (curvature cap $+\infty$), and therefore $\alpha_{i+1} = \rho\alpha_i = \frac{\gamma}{2}\rho^i\alpha_0$. If $i < m$, then $\sum_{j=1}^{i+1}\alpha_j \le \sum_{j=1}^m \frac{\gamma}{2}\rho^{j-1}\alpha_0 = S_m\alpha_0$, so $x^{i+2} = b_0 - \sum_{j=1}^{i+1}\alpha_j \ge b_0 - S_m\alpha_0 = r_m a_0 \ge a_0 > 1$, completing the induction.
- *End of half-cycle ($k = m + 1$):* We have $x^{m+1} = b_0 - S_m\alpha_0 = r_m a_0 > 1$, $\alpha_{m+1} = \frac{\gamma}{2}\rho^m \alpha_0 = r_m \alpha_0$, and $x^{m+2} = x^{m+1} - \alpha_{m+1}(+1) = r_m a_0 - r_m(a_0 + b_0) = -r_m b_0 < -1$.

Thus $(x^{m+1}, x^{m+2}, \alpha_{m+1}) = (-r_m x^0, -r_m x^1, r_m \alpha_0)$ with $r_m \ge 1$. By odd symmetry of $H_1'$ and induction on $j \ge 0$, (34) holds for all $j \ge 0$. The open-basin extension when $r_m > 1$ is proved in Theorem 3(1) below. $\square$

---

## 5. Theorem 3: Growth–Curvature Phase Diagram, Viète Closure of $c^\star(1) = 2$, and the Plastic-Number Ceiling

Consider generalized Type-I `AdGD`:
$$
\alpha_k = \min\left\{\sqrt{c + d\,\theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\gamma}{L_k}\right\}, \qquad c \ge 0,\; d \ge 0,\; c + d > 0,\; \gamma \in (0, 2). \tag{35}
$$
Let $\theta_\infty(c, d) := \frac{d + \sqrt{d^2 + 4c}}{2}$ denote the unique positive fixed point of $\phi_{c, d}(t) := \sqrt{c + d\,t}$. For any $m \ge 1$ and $\gamma \in (0, 2)$, define
$$
\theta_1 := \frac{\gamma}{2}, \qquad \theta_{j+1} := \sqrt{c + d\,\theta_j} \;\; (j \ge 1), \qquad
r_m(\gamma) := \prod_{j=1}^{m+1} \theta_j, \qquad
S_m(\gamma) := \sum_{i=1}^m \prod_{j=1}^i \theta_j. \tag{36}
$$
Notice that both $r_m(\gamma)$ and $S_m(\gamma)$ are strictly increasing continuous functions of $\gamma \in (0, 2)$ with $\lim_{\gamma \to 0^+} r_m(\gamma) = \lim_{\gamma \to 0^+} S_m(\gamma) = 0$ (since $\theta_1 = \gamma/2 \to 0^+$ and $\theta_j$ is bounded above for $j \ge 2$). Denote by $\gamma_m^{\mathrm{lo}}(c, d)$ the unique root of $r_m(\gamma) = 1$ in $(0, 2)$ (when $r_m(2^-) > 1$) and by $\gamma_m^{\mathrm{hi}}(c, d)$ the unique root of $S_m(\gamma) = 1$ in $(0, 2)$ (or $2$ if $S_m(2^-) \le 1$).

### Theorem 3 (Plastic-Number Ceiling, Exact Viète Boundary Closure, and Universal $c + 2d = 4$ Transition)
1. *(Exact $m = 1$ Cubic Frontier, Open Basin of Exponential Divergence, and Canonical Plastic-Number Ceiling):* For any $(c, d)$ and $\gamma \in (0, 2)$ with $m \ge 1$ satisfying $r_m(\gamma) > 1$ and $S_m(\gamma) < 1$ (note $\theta_{m+1} > 1 > \frac{\gamma}{2}$ automatically), method (35) applied to $H_1$ diverges exponentially at rate $r_m(\gamma)^{k/(m+1)}$ from **every** initialization in the nonempty open basin
   $$
   \mathcal{U}_m := \left\{(x^0, \alpha_0, \theta_0) \in \mathbb{R} \times \mathbb{R}_{>0} \times \mathbb{R}_{\ge 0} \;:\;
   \alpha_0 > \frac{2(r_m + 1)}{1 - S_m},\;
   \left|\frac{-x^0}{\alpha_0} - \frac{1 - S_m}{r_m + 1}\right| < \frac{1 - S_m}{2(r_m + 1)},\;
   c + d\theta_0 > \frac{\gamma^2}{4}\right\}, \tag{37a}
   $$
   with normalized half-cycle coordinate $\xi_j := \frac{(-1)^{j+1} x^{j(m+1)}}{\alpha_{j(m+1)}} \to \xi^\star := \frac{1 - S_m}{r_m + 1} > 0$ at geometric rate $|\xi_j - \xi^\star| = r_m^{-j}|\xi_0 - \xi^\star|$ and $\alpha_{j(m+1)} = r_m^j \alpha_0 \to +\infty$. In particular, for $m = 1$ (where $S_1(\gamma) = \frac{\gamma}{2} < 1$ holds for all $\gamma \in (0, 2)$),
   $$
   d\,\gamma^3 + 2c\,\gamma^2 > 8 \qquad \Longleftrightarrow \qquad r_1(\gamma) = \frac{\gamma}{2}\sqrt{c + d\,\frac{\gamma}{2}} > 1 \tag{37}
   $$
   yields exponential divergence on the open basin $\mathcal{U}_1$ (and an exact period-4 limit cycle on the ray $\xi_0 = \xi^\star$ when $d\gamma^3 + 2c\gamma^2 = 8$, $\alpha_0 > \frac{4}{2-\gamma}$, $c + d\theta_0 \ge \frac{\gamma^2}{4}$). For canonical Malitsky–Mishchenko growth $(c, d) = (1, 1)$, the exact $m = 1$ threshold is
   $$
   \gamma_{\mathrm{plastic}} := \frac{2}{\rho_{\mathrm{plastic}}} \approx 1.50975533 < 2, \qquad \rho_{\mathrm{plastic}}^3 - \rho_{\mathrm{plastic}} - 1 = 0 \;\; (\rho_{\mathrm{plastic}} \approx 1.32471796), \tag{38}
   $$
   proving that pure Type-I `AdGD` with $\sqrt{1+\theta_{k-1}}$ can never approach the centralized $2/L$ barrier.
2. *(Exact Viète Half-Angle Cosine Closure of $c^\star(d = 1) = 2$ and All-$m$ Extension to $c > 2$):* Along the canonical slice $d = 1$, Theorem 1(4)(iv) establishes global composite convergence for every $c \in (0, 2)$ (for all $\gamma \le \sqrt{1 - c/2}$). Right at the boundary $(c, d) = (2, 1)$, for every $\gamma \in (0, 2)$ set $\phi_1 := \arccos(\gamma/4) \in (\frac{\pi}{3}, \frac{\pi}{2})$. Then the exact iterates (36) satisfy
   $$
   \theta_j = 2\cos\!\left(\frac{\phi_1}{2^{j-1}}\right) \;\; (j \ge 1), \qquad
   r_m(\gamma) = \frac{\sin(2\phi_1)}{\sin(\phi_1/2^m)}, \qquad
   \frac{S_m(\gamma)}{r_m(\gamma)} = \cos\!\left(\frac{\phi_1}{2^m}\right) - \sin\!\left(\frac{\phi_1}{2^m}\right)\cot(\phi_1) < 1 \quad \forall m \ge 1. \tag{39}
   $$
   Consequently, at $(c, d) = (2, 1)$ — and by strict monotonicity of $\theta_j$ for **every** $c > 2, d = 1$ — **every** integer $m \ge 1$ admits a nonempty open exponential-divergence window $\gamma \in (\gamma_m^{\mathrm{lo}}, \gamma_m^{\mathrm{hi}}) \subset (0, 2)$ on $H_1$ accumulating at $0^+$ (at $(2, 1)$: $\gamma_1^{\mathrm{lo}} = \sqrt{5} - 1 = 2\varphi^{-1} \approx 1.236068$, $\gamma_m^{\mathrm{lo}} \sim \frac{\pi}{2^m}$), closing $c^\star(d = 1) = 2$ with **zero gap**.
3. *(Universal $c + 2d = 4$ Phase Transition Across the $(c, d)$-Plane):* For any $(c, d) \in \mathbb{R}_{\ge 0}^2$ with $\theta_\infty(c, d) > 1$ (including the boundary edges $c = 0, d > 1$ and $c > 1, d = 0$):
   $$
   \lim_{m \to \infty} S_m\bigl(\gamma_m^{\mathrm{lo}}(c, d)\bigr) = \frac{1}{\theta_\infty(c, d) - 1}. \tag{40}
   $$
   Therefore:
   - If $c + 2d > 4$ (equivalently $\theta_\infty(c, d) > 2$), then $\frac{1}{\theta_\infty - 1} < 1$, so there exists $m_0(c, d)$ such that for every $m \ge m_0(c, d)$, $\gamma_m^{\mathrm{lo}} < \gamma_m^{\mathrm{hi}}$ and method (35) diverges exponentially on $H_1$ across infinitely many open windows $(\gamma_m^{\mathrm{lo}}, \gamma_m^{\mathrm{hi}}) \downarrow 0^+$;
   - If $c + 2d < 4$ (equivalently $\theta_\infty(c, d) < 2$), then $\frac{1}{\theta_\infty - 1} > 1$, so only finitely many $m$ can satisfy $S_m(\gamma_m^{\mathrm{lo}}) < 1$ on $H_1$. In particular, for canonical $(c, d) = (1, 1)$ ($\theta_\infty = \varphi = \frac{1+\sqrt{5}}{2}$), $m = 1$ is the **unique** resonant index on $H_1$ among all $m \ge 1$: for every $m \ge 2$ and every $\gamma \in (0, 2)$, $S_m(\gamma)/r_m(\gamma) > \varphi(1 - \varphi^{-m}) \ge \varphi(1 - \varphi^{-2}) = 1$, so every $m \ge 2$ resonance window is empty.

**Proof.**
*Part 1.* Assume $r_m(\gamma) > 1$ and $S_m(\gamma) < 1$ for some $m \ge 1$ and $\gamma \in (0, 2)$. First verify that $\theta_{m+1} > 1 > \frac{\gamma}{2}$ and $c + d\theta_{m+1} = \theta_{m+2}^2 > 1 > \frac{\gamma^2}{4}$: if $d = 0$, then $\theta_j = \sqrt{c}$ is constant for every $j \ge 2$, so $r_m = \frac{\gamma}{2} c^{m/2} > 1$ with $\frac{\gamma}{2} < 1$ forces $\theta_{m+1} = \theta_{m+2} = \sqrt{c} > 1 > \frac{\gamma}{2}$. If $d > 0$, then $\max_{1 \le j \le m+1}\theta_j > 1$ implies $\theta_\infty(c, d) > 1 > \theta_1$; because $\phi_{c,d}$ is strictly increasing on $[0, \infty)$ with $\phi_{c,d}(t) > t$ on $(0, \theta_\infty)$, the sequence $\theta_1 < \theta_2 < \dots < \theta_{m+1} < \theta_{m+2}$ is strictly increasing, so $\theta_{m+2} > \theta_{m+1} > 1 > \frac{\gamma}{2}$. In either case, $c + d\theta_{m+1} = \theta_{m+2}^2 > 1 > \frac{\gamma^2}{4}$.

Now let $(x^0, \alpha_0, \theta_0) \in \mathcal{U}_m$, set $\xi^\star := \frac{1 - S_m}{r_m + 1}$, $\delta := \frac{1}{2}\xi^\star$, $a_0 := -x^0$, $\alpha^{(0)} := \alpha_0$, and $\xi_0 := a_0/\alpha^{(0)}$. Because $|\xi_0 - \xi^\star| < \delta$ and $r_m > 1$, note that $\xi^\star - \delta = \frac{1 - S_m}{2(r_m + 1)}$ and $\xi^\star + \delta = \frac{3(1 - S_m)}{2(r_m + 1)} < \frac{3}{4}(1 - S_m) < 1 - S_m$. We prove by induction on the half-cycle index $j \ge 0$ that, writing $a_j := (-1)^{j+1} x^{j(m+1)}$, $\alpha^{(j)} := \alpha_{j(m+1)}$, and $\xi_j := a_j/\alpha^{(j)}$:
1. $\alpha^{(j)} = r_m^j \alpha_0$, $\xi_j - \xi^\star = (-r_m)^{-j}(\xi_0 - \xi^\star)$ (so $|\xi_j - \xi^\star| < \delta$ and $a_j = \xi_j \alpha^{(j)} > (\xi^\star - \delta)\alpha_0 > 1$),
2. $x^{j(m+1)+1} = (-1)^j b_j$ where $b_j := (1 - \xi_j)\alpha^{(j)} > 1$, and
3. $c + d\theta_{j(m+1)} > \frac{\gamma^2}{4}$.

For $j = 0$, items (1) and (3) hold by definition of $\mathcal{U}_m$, and since $x^0 = -a_0 < -1$, $H_1'(x^0) = -1$ gives $x^1 = -a_0 + \alpha_0 = (1 - \xi_0)\alpha_0 = b_0$; moreover $b_0 - S_m\alpha_0 = (1 - S_m - \xi_0)\alpha_0 = (1 - S_m - \xi^\star + \xi^\star - \xi_0)\alpha_0 = r_m(\xi^\star - \frac{\xi_0 - \xi^\star}{r_m})\alpha_0 > r_m(\xi^\star - \delta)\alpha_0 > 1$, so $b_0 > 1$. For the inductive step $j \to j + 1$ (by odd symmetry of $H_1'$, take $(-1)^j = +1$ without loss of generality, so $x^{j(m+1)} = -a_j < -1$ and $x^{j(m+1)+1} = b_j > 1$):
- At the crossing step $k = j(m+1) + 1$: $\Delta x_k = b_j + a_j = \alpha^{(j)}$ and $\Delta g_k = 2$, so $L_k = \frac{2}{\alpha^{(j)}}$. By (3), $\frac{\gamma}{2} < \sqrt{c + d\theta_{j(m+1)}}$, so the curvature cap is active: $\alpha_k = \frac{\gamma}{2}\alpha^{(j)} = \theta_1 \alpha^{(j)}$ and $\theta_k = \theta_1$ (independent of $\xi_j$!).
- Define $\xi_{j+1} := \frac{1 - S_m - \xi_j}{r_m}$. Algebraically, $\xi_{j+1} - \xi^\star = -\frac{1}{r_m}(\xi_j - \xi^\star)$, so $|\xi_{j+1} - \xi^\star| < \frac{\delta}{r_m} < \delta$, whence $a_{j+1} := \xi_{j+1} r_m \alpha^{(j)} = (1 - S_m - \xi_j)\alpha^{(j)} = b_j - S_m\alpha^{(j)} > (\xi^\star - \delta) r_m^{j+1}\alpha_0 > 1$.
- By the exact same $m$-step induction as in Theorem 2(2), for $i = 1, \dots, m$ the iterates $x^{j(m+1)+1+i} = b_j - \sum_{\ell=1}^i \alpha_{j(m+1)+\ell} \ge b_j - S_m\alpha^{(j)} = a_{j+1} > 1$ all stay strictly in $(1, \infty)$ with $H_1' \equiv +1$ and $L = 0$, forcing $\theta_{j(m+1)+1+i} = \theta_{i+1}$ and $\alpha_{(j+1)(m+1)} = r_m \alpha^{(j)} = r_m^{j+1}\alpha_0 = \alpha^{(j+1)}$.
- At the end of the half-cycle: $x^{(j+1)(m+1)} = a_{j+1} > 1$, $\theta_{(j+1)(m+1)} = \theta_{m+1}$ satisfies $c + d\theta_{m+1} = \theta_{m+2}^2 > 1 > \frac{\gamma^2}{4}$, and $x^{(j+1)(m+1)+1} = a_{j+1} - \alpha^{(j+1)} = -(1 - \xi_{j+1})\alpha^{(j+1)} = -b_{j+1}$, with $b_{j+1} > b_{j+1} - S_m\alpha^{(j+1)} = r_m(\xi^\star - \frac{\xi_{j+1} - \xi^\star}{r_m})\alpha^{(j+1)} > 1$.

This closes the induction and proves exponential divergence on the entire open basin $\mathcal{U}_m$. For $m = 1$, $S_1(\gamma) = \frac{\gamma}{2} < 1$ automatically on $(0, 2)$, so $r_1(\gamma) > 1 \iff d\gamma^3 + 2c\gamma^2 > 8$; at $(c, d) = (1, 1)$, setting $\rho := 2/\gamma$ turns $\gamma^3 + 2\gamma^2 = 8$ into $\rho^3 - \rho - 1 = 0$, giving (38).

*Part 2.* At $(c, d) = (2, 1)$, $\theta_1 = \frac{\gamma}{2} = 2\cos\phi_1$ with $\phi_1 = \arccos(\gamma/4) \in (\frac{\pi}{3}, \frac{\pi}{2})$. By induction and the half-angle identity $\sqrt{2 + 2\cos\alpha} = 2\cos(\alpha/2)$ for $\alpha \in (0, \pi)$, we obtain $\theta_j = 2\cos(\phi_1 / 2^{j-1})$ for all $j \ge 1$. Multiplying $r_m$ by $\sin(\phi_1 / 2^m)$ telescopes via $\sin(2\alpha) = 2\sin\alpha\cos\alpha$:
$$
\sin\!\left(\frac{\phi_1}{2^m}\right) \prod_{j=1}^{m+1} 2\cos\!\left(\frac{\phi_1}{2^{j-1}}\right) = \sin(2\phi_1),
$$
proving the formula for $r_m(\gamma)$. Similarly, setting $\psi := \phi_1/2^m \in (0, \frac{\pi}{4})$, for each $i \in \{1, \dots, m\}$ we have $\frac{1}{r_m}\prod_{j=1}^i \theta_j = \bigl(\prod_{j=i+1}^{m+1}\theta_j\bigr)^{-1} = \frac{\sin\psi}{\sin(2^{m+1-i}\psi)}$. Summing $k := m + 1 - i$ from $1$ to $m$ via the elementary identity $\frac{1}{\sin(2x)} = \cot(x) - \cot(2x)$ telescopes to
$$
\frac{S_m(\gamma)}{r_m(\gamma)} = \sin\psi \sum_{k=1}^m \frac{1}{\sin(2^k \psi)} = \sin\psi\,\bigl(\cot\psi - \cot(2^m \psi)\bigr) = \cos\psi - \sin\psi\,\cot\phi_1.
$$
Since $\psi \in (0, \frac{\pi}{4})$ and $\phi_1 \in (\frac{\pi}{3}, \frac{\pi}{2})$, $\cos\psi < 1$ and $\sin\psi\,\cot\phi_1 > 0$, whence $S_m(\gamma)/r_m(\gamma) < 1$ strictly for every $m \ge 1$ and every $\gamma \in (0, 2)$. Moreover, $r_m(2^-) = \frac{\sin(2\pi/3)}{\sin(\pi/(3\cdot 2^m))} \ge \frac{\sqrt{3}/2}{1/2} = \sqrt{3} > 1$, so $\gamma_m^{\mathrm{lo}}(2, 1) \in (0, 2)$ exists uniquely for every $m \ge 1$, and $S_m(\gamma_m^{\mathrm{lo}}) < r_m(\gamma_m^{\mathrm{lo}}) = 1$ implies $\gamma_m^{\mathrm{lo}} < \gamma_m^{\mathrm{hi}}$. For $m = 1$, $r_1 = 1 \iff \gamma^3 + 4\gamma^2 - 8 = (\gamma + 2)(\gamma^2 + 2\gamma - 4) = 0 \implies \gamma_1^{\mathrm{lo}} = \sqrt{5} - 1$.

To extend to **every** $c > 2, d = 1$ and every $m \ge 1$: fix $c > 2$, $m \ge 1$, and $\gamma \in (0, 2)$. Since $\theta_1(c, 1; \gamma) = \frac{\gamma}{2} = \theta_1(2, 1; \gamma)$, immediate induction on $j \ge 2$ gives $\theta_j(c, 1; \gamma) = \sqrt{c + \theta_{j-1}(c, 1; \gamma)} > \sqrt{2 + \theta_{j-1}(2, 1; \gamma)} = \theta_j(2, 1; \gamma) > 0$. Because every index $j$ in
$$
\frac{S_m(c, 1; \gamma)}{r_m(c, 1; \gamma)} = \sum_{k=1}^m \prod_{j=m+2-k}^{m+1} \frac{1}{\theta_j(c, 1; \gamma)}
$$
satisfies $j \ge m + 2 - m = 2$, every term is strictly smaller at $(c, 1)$ than at $(2, 1)$, so $\frac{S_m(c, 1; \gamma)}{r_m(c, 1; \gamma)} < \frac{S_m(2, 1; \gamma)}{r_m(2, 1; \gamma)} < 1$ for all $\gamma \in (0, 2)$. Since $r_m(c, 1; 2^-) > r_m(2, 1; 2^-) > 1$, $\gamma_m^{\mathrm{lo}}(c, 1) \in (0, 2)$ exists uniquely and satisfies $S_m(c, 1; \gamma_m^{\mathrm{lo}}) < 1$, proving $\gamma_m^{\mathrm{lo}}(c, 1) < \gamma_m^{\mathrm{hi}}(c, 1)$ for every $m \ge 1$.

*Part 3.* Fix $(c, d) \in \mathbb{R}_{\ge 0}^2$ with $\theta_\infty = \theta_\infty(c, d) > 1$. Note that for all $\gamma \in (0, 2)$, $\theta_1 = \frac{\gamma}{2} < 1 < \theta_\infty$, so $\theta_j(\gamma) < \theta_\infty$ for all $j \ge 1$, and for all sufficiently large $m$, $r_m(2^-) > 1$ so $\gamma_m^{\mathrm{lo}} \in (0, 2)$ exists uniquely with $r_m(\gamma_m^{\mathrm{lo}}) = 1$. Write
$$
S_m(\gamma_m^{\mathrm{lo}}) = \frac{S_m(\gamma_m^{\mathrm{lo}})}{r_m(\gamma_m^{\mathrm{lo}})} = \sum_{k=1}^m \prod_{j=m+2-k}^{m+1} \frac{1}{\theta_j(\gamma_m^{\mathrm{lo}})}.
$$
We verify (40) separately across the three exhaustive regimes:
- *Case 1 ($d = 0, c > 1$, so $\theta_\infty = \sqrt{c} > 1$):* Here $\theta_j(\gamma) = \sqrt{c}$ identically for every $j \ge 2$ and every $\gamma \in (0, 2)$. Because every factor in the sum above has $j \ge 2$, we obtain the exact identity $S_m(\gamma_m^{\mathrm{lo}}) = \sum_{k=1}^m c^{-k/2} = \frac{1 - c^{-m/2}}{\sqrt{c} - 1} \to \frac{1}{\sqrt{c} - 1} = \frac{1}{\theta_\infty - 1}$.
- *Case 2 ($c > 0, d > 0$, $\theta_\infty > 1$):* For every $t \in [0, \theta_\infty]$, $|\phi_{c,d}(t) - \theta_\infty| = \frac{d}{\phi_{c,d}(t) + \theta_\infty}|t - \theta_\infty| \le \frac{d}{\sqrt{c} + \theta_\infty}|t - \theta_\infty|$ with strict contraction factor $\frac{d}{\sqrt{c} + \theta_\infty} < 1$ (since $c > 0$ and $\theta_\infty > d$). Thus $\phi_{c,d}^{(j-1)}(0) \le \theta_j(\gamma) \le \theta_\infty$ converges uniformly over $\gamma \in (0, 2)$ to $\theta_\infty$, and moreover $\theta_j(\gamma) \ge \sqrt{c} > 0$ uniformly for all $j \ge 2$. Given any $\varepsilon \in (0, \theta_\infty - 1)$, choose $J$ (independent of $\gamma$) such that $\theta_\infty - \varepsilon \le \theta_j(\gamma) \le \theta_\infty$ for all $j > J$. Splitting the sum at $k \le m - J$ vs. $m - J < k \le m$: the first part lies between $\sum_{k=1}^{m-J} \theta_\infty^{-k}$ and $\sum_{k=1}^{m-J} (\theta_\infty - \varepsilon)^{-k}$, while each of the $J$ tail terms ($k > m - J$) contains at least $m - J + 1$ factors with $j > J$ and at most $J - 1$ factors with $2 \le j \le J$, so the entire tail is bounded by $J \max\{1, c^{-(J-1)/2}\}(\theta_\infty - \varepsilon)^{-(m - J + 1)} \to 0$ as $m \to \infty$. Letting $m \to \infty$ and then $\varepsilon \downarrow 0$ yields (40).
- *Case 3 ($c = 0, d > 1$, so $\theta_\infty = d > 1$):* Here the contraction bound equals $1$ and $\theta_j(\gamma) \to 0$ as $\gamma \downarrow 0$ for fixed $j$, so we use the exact closed-form solution of $\theta_{j+1} = \sqrt{d\theta_j}$: by induction, $\theta_j(\gamma) = d(\frac{\gamma}{2d})^{2^{-(j-1)}}$ for all $j \ge 1$. Multiplying over $j = 1, \dots, m + 1$ gives $r_m(\gamma) = d^{m+1}(\frac{\gamma}{2d})^{2 - 2^{-m}}$, so $r_m(\gamma_m^{\mathrm{lo}}) = 1$ solves explicitly to $\frac{\gamma_m^{\mathrm{lo}}}{2d} = d^{-(m+1)/(2 - 2^{-m})}$ (giving $\gamma_m^{\mathrm{lo}} = 2 d^{1 - (m+1)/(2 - 2^{-m})} < 2$ for all $m \ge 1$). Substituting this into each term $T_{m, k} := \prod_{j=m+2-k}^{m+1} \theta_j(\gamma_m^{\mathrm{lo}})^{-1}$ and using $\sum_{j=m+2-k}^{m+1} 2^{-(j-1)} = (2^k - 1)/2^m$ yields the exact expression
  $$
  T_{m, k} = d^{h_m(k)}, \qquad h_m(k) := -k + (m + 1)\frac{2^k - 1}{2^{m+1} - 1} \qquad (1 \le k \le m).
  $$
  Note that $\frac{2^k - 1}{2^{m+1} - 1} < \frac{2^k}{2^{m+1}} = 2^{k - m - 1}$ for every $1 \le k \le m$. Splitting at $k_0 := \lfloor m/2 \rfloor$:
  - For $1 \le k \le k_0$: $0 < (m+1)\frac{2^k - 1}{2^{m+1} - 1} < (m+1) 2^{-m/2 - 1} =: \delta_m \to 0$, so $\sum_{k=1}^{k_0} d^{-k} \le \sum_{k=1}^{k_0} T_{m, k} \le d^{\delta_m}\sum_{k=1}^{k_0} d^{-k} \to \frac{1}{d - 1}$.
  - For $k_0 + 1 \le k \le m$ ($m \ge 4$): the function $k \mapsto h_m(k)$ is convex on $[k_0 + 1, m]$, so its maximum on $[k_0 + 1, m]$ is attained at an endpoint. At $k = m$, $h_m(m) < -m + \frac{m+1}{2} = -\frac{m - 1}{2}$; at $k = k_0 + 1 \in [\frac{m+1}{2}, \frac{m}{2} + 1]$, $h_m(k_0 + 1) < -\frac{m+1}{2} + (m+1)2^{-m/2} \le -\frac{m+1}{4}$ (since $m \ge 4 \implies 2^{-m/2} \le \frac{1}{4}$). Thus $h_m(k) \le -\frac{m - 1}{4}$ for all $k_0 + 1 \le k \le m$, so $\sum_{k=k_0 + 1}^m T_{m, k} \le m\,d^{-(m-1)/4} \to 0$ as $m \to \infty$.

  Combining both halves yields $\lim_{m \to \infty} S_m(\gamma_m^{\mathrm{lo}}) = \frac{1}{d - 1} = \frac{1}{\theta_\infty(0, d) - 1}$, completing the proof of (40) in all cases.

The $c + 2d = 4 \iff \theta_\infty(c, d) = 2$ dichotomy follows immediately from (40). Finally, at $(c, d) = (1, 1)$ we have $\theta_\infty = \varphi = \frac{1+\sqrt{5}}{2}$ ($\varphi^2 = \varphi + 1$, $\varphi^{-1} = \varphi - 1$) and $\theta_j < \varphi$ strictly for every $j \ge 1$ and every $\gamma \in (0, 2)$ (since $\theta_1 = \gamma/2 < 1 < \varphi$). Hence for every $m \ge 2$ and every $\gamma \in (0, 2)$,
$$
\frac{S_m(\gamma)}{r_m(\gamma)} = \sum_{k=1}^m \prod_{j=m+2-k}^{m+1} \frac{1}{\theta_j} > \sum_{k=1}^m \frac{1}{\varphi^k} = \varphi(1 - \varphi^{-m}) \ge \varphi(1 - \varphi^{-2}) = \varphi - \varphi^{-1} = 1,
$$
proving that $S_m(\gamma_m^{\mathrm{lo}}) > 1$ (no open resonance window) for **all** $m \ge 2$. $\square$

---

## 6. Theorem 4: Zero-Knowledge Global One-Step $Q$-Linear Convergence for Composite `AdProxGD`

Under local $\mu$-strong convexity of $f$ (unknown $\mu > 0$, unknown $L$), consider damped-growth `AdProxGD(a, \lambda; \eta, \tau)` with parameters $a > 0$, $\lambda \in (\frac{1}{1+a}, 2]$, $\eta \in (0, 1)$, and $\tau \in [0, 1)$ satisfying the **positive-floor condition**
$$
\eta c + \tau > 1, \qquad c := \frac{2}{\lambda(1+a)}. \tag{41a}
$$
(Note that (41a) is always feasible for every $a > 0, \lambda \in (\frac{1}{1+a}, 2]$ by choosing any $\eta \in (0, 1)$ and $\tau \in (\max\{0, 1 - \eta c\}, 1)$; whenever $c > 1$, even memoryless $\tau = 0$ is feasible for any $\eta \in (1/c, 1)$.) Define the step-size update
$$
\alpha_k := \min\left\{\sqrt{\eta c + \tau\,\theta_{k-1}}\,\alpha_{k-1},\;\; \frac{\alpha_{k-1}}{\sqrt{\frac{1+a}{a}\bigl[P_\lambda(\alpha_{k-1}, \ell_k, L_k)\bigr]_+}}\right\}, \tag{41}
$$
whose curvature cap is **completely unmodified** relative to Theorem 1. *(Role of (41a) and subcritical failure for $\eta c + \tau < 1$: the strict inequality $\eta c + \tau > 1$ ensures $\theta_\infty(\eta c, \tau) > 1$, which yields both the finite-product floor $\Pi_\tau(\eta c)$ and the finite transient bound $K_{\mathrm{tr}}$ in Part 2 into the $\alpha_0$-independent steady-state floor. At the critical boundary $\eta c + \tau = 1$ with $\tau > 0$, the ratio deficits satisfy $1 - \phi_{\eta c,\tau}(t) = \frac{\tau(1-t)}{1 + \phi_{\eta c,\tau}(t)}$ on $[0, 1]$ and are geometrically summable, so an infinite-product floor remains positive, although $\theta_\infty = 1$ does not provide the geometric growth used for $K_{\mathrm{tr}}$. By contrast, in the **subcritical regime $\eta c + \tau < 1$**, the step sizes can decay geometrically to $0$ and the iterates can converge to a nonminimizer; e.g., on $f(x) = \frac{1}{2}x^2$, $g \equiv 0$, $x^0 = 1$, $\alpha_0 = \frac{1}{2}$, $\theta_0 = 0$, $(a, \lambda, \eta, \tau) = (1, 1, \frac{1}{16}, 0)$, we have $\eta c + \tau = \frac{1}{16} < 1$, $\alpha_k = \frac{1}{2}\cdot 4^{-k}$, and $x^k = \frac{1}{2}\prod_{j=1}^{k-1}(1 - \frac{1}{2}\cdot 4^{-j}) > \frac{5}{12}$ for all $k \ge 1$, so $x^\infty \ge \frac{5}{12} \neq 0$.)*

Define the damped finite-step floor factor $\Pi_\tau(\eta c) \in (0, 1]$ by letting $\phi_{\eta c, \tau}(t) := \sqrt{\eta c + \tau t}$ and
$$
\Pi_\tau(\eta c) := \begin{cases}
1, & \eta c \ge 1, \\
\displaystyle\prod_{\substack{j \ge 1 \\ \phi_{\eta c, \tau}^{(j)}(0) < 1}} \phi_{\eta c, \tau}^{(j)}(0), & \eta c < 1 \text{ and } \eta c + \tau > 1.
\end{cases}
$$
Because $\eta c + \tau > 1 \iff \theta_\infty(\eta c, \tau) > 1$ (evaluating $t^2 - \tau t - \eta c$ at $t = 1$ gives $1 - \tau - \eta c < 0$), when $\eta c < 1$ we have $\tau > 1 - \eta c > 0$, so $\phi_{\eta c, \tau}^{(j)}(0)$ increases strictly to $\theta_\infty(\eta c, \tau) > 1$ and exceeds $1$ in a finite number of steps $J_0 := \min\{j \ge 1 : \phi_{\eta c, \tau}^{(j)}(0) \ge 1\}$ (set $J_0 := 1$ if $\eta c \ge 1$); hence $\Pi_\tau(\eta c) \in (0, 1]$ is strictly positive.

### Theorem 4 (Composite One-Step $Q$-Linear Contraction Without Knowing $\mu$ or $L$)
*Let $a > 0$, $\lambda \in (\frac{1}{1+a}, 2]$, $\eta \in (0, 1)$, and $\tau \in [0, 1)$ satisfy the positive-floor condition $\eta c + \tau > 1$ (41a). Suppose $f$ is convex with locally Lipschitz gradient, $g$ is proper, closed, and convex, and let $\mathcal{B} := \overline{B}(x^\star, R)$ with $R := \max\{\|x^0 - x^\star\|, \sqrt{V_1(x^\star)}\}$ (so $\{x^k\}_{k \ge 0} \subset \mathcal{B}$ by Theorem 1, since $\eta c + \tau\theta_{k-1} \le c + \theta_{k-1}$). Suppose $f$ is $\mu$-strongly convex ($\mu > 0$) on $\mathcal{B}$ with local Lipschitz constant $L_{\mathrm{loc}} \ge \mu$ on $\mathcal{B}$ and local condition number $\kappa_{\mathrm{loc}} := L_{\mathrm{loc}}/\mu$. Define the purely analytical lifted Lyapunov parameters*
$$
\tilde{a} := \frac{1 + a}{\sqrt{\eta}} - 1 > a, \qquad
\tilde{b} := \frac{\lambda(1 + \tilde{a})}{2} = \frac{b}{\sqrt{\eta}}, \qquad
r := \eta^{1/4} \in (\sqrt{\eta}, 1), \qquad
\sigma := \frac{a}{1 + a - \sqrt{\eta}} \in (0, 1), \tag{42}
$$
*and the composite Lyapunov function*
$$
V_k^{(r)} := \|x^k - x^\star\|^2 + \tilde{a}\|x^k - x^{k-1}\|^2 + 2\alpha_{k-1}\bigl(r + \tilde{b}\,\theta_{k-1}\bigr)\bigl(F(x^{k-1}) - F^\star\bigr). \tag{43}
$$
*Then:*
1. *(Global One-Step $Q$-Linear Contraction):* With $\alpha_\star := \frac{\sqrt{\min(1, \lambda) - \frac{1}{1+a}}}{L_{\mathrm{loc}}} > 0$, the step sizes satisfy the uniform positive floor $\alpha_k \ge \alpha_{\min}^{\mathrm{sc}} := \Pi_\tau(\eta c)\min\{\alpha_0, \alpha_\star\} > 0$ for every $k \ge 0$, and for every $k \ge 1$,
   $$
   V_{k+1}^{(r)} \le q_k\,V_k^{(r)}, \qquad
   q_k := \max\Bigl\{1 - (2 - \eta^{1/4})\alpha_k\mu,\;\; \sigma,\;\; \eta^{1/4},\;\; \tau\Bigr\} \le q_\star(\alpha_0) < 1, \tag{44}
   $$
   where $q_\star(\alpha_0) := \max\bigl\{1 - (2 - \eta^{1/4})\alpha_{\min}^{\mathrm{sc}}\mu,\; \sigma,\; \eta^{1/4},\; \tau\bigr\} < 1$.
2. *(Finite Initialization Transient and $\alpha_0$-Independent Steady-State Complexity):* Set $\rho_{\mathrm{curv}} := 2$ if $\lambda \in (1, 2]$ and $\rho_{\mathrm{curv}} := \bigl(1 - \frac{3(1+a)}{4a}(\lambda - \frac{1}{1+a})\bigr)^{-1/2} \in (1, 2]$ if $\lambda \in (\frac{1}{1+a}, 1]$, and let $\rho_{\mathrm{tr}} := \min\{\sqrt{\eta c + \tau}, \rho_{\mathrm{curv}}\} > 1$. Then there exists an index
   $$
   k_1 \le K_{\mathrm{tr}} := \begin{cases}
   0, & \alpha_0 \ge \frac{1}{2}\alpha_\star, \\[4pt]
   J_0 + \max\left\{0,\; \left\lceil \dfrac{\log\bigl(\alpha_\star / (2\Pi_\tau(\eta c)\alpha_0)\bigr)}{\log \rho_{\mathrm{tr}}} \right\rceil\right\}, & \alpha_0 < \frac{1}{2}\alpha_\star,
   \end{cases} \tag{44b}
   $$
   such that $\alpha_k \ge \frac{1}{2}\Pi_\tau(\eta c)\alpha_\star$ for **every $k \ge k_1$**. Consequently, for every $k \ge k_1$, $V_{k+1}^{(r)} \le q_{\mathrm{ss}}\,V_k^{(r)}$ with the $\alpha_0$-independent steady-state contraction factor
   $$
   q_{\mathrm{ss}} := \max\left\{1 - \frac{2 - \eta^{1/4}}{2}\Pi_\tau(\eta c)\frac{\sqrt{\min(1, \lambda) - \frac{1}{1+a}}}{\kappa_{\mathrm{loc}}},\;\; \sigma,\;\; \eta^{1/4},\;\; \tau\right\} < 1, \tag{44c}
   $$
   giving total iteration complexity $O\bigl(\log_+(1/(\alpha_0 L_{\mathrm{loc}})) + \kappa_{\mathrm{loc}} \log(V_1^{(r)}/\varepsilon)\bigr)$ (pure $O(\kappa_{\mathrm{loc}} \log(1/\varepsilon))$ whenever $\alpha_0 = \Omega(1/L_{\mathrm{loc}})$) for composite $F = f + g$, without knowing $\mu$ or $L$.

*(Remark: Oikonomidis et al., *ICML* 2024, `arXiv:2402.06271v2`, discuss damped growth under strong convexity; Theorem 4 supplies an explicit lifted one-step composite $Q$-linear Lyapunov contraction (42)–(44c) across all $(a, \lambda)$ and $\eta c + \tau > 1$, including memoryless $\tau = 0$ when $\eta c > 1$.)*

**Proof.**
*Part 1.* Because $\eta < 1$ and $\tau < 1$, update (41) satisfies Theorem 1's caps, so Theorem 1(1) yields $\{x^k\}_{k \ge 0} \subset \mathcal{B}$, whence $0 \le \ell_k \le L_k \le L_{\mathrm{loc}}$ for all $k \ge 1$. Under exact termination $x^k = x^{k-1}$, uniqueness of the minimizer under $\mu$-strong convexity gives $x^k = x^\star$ and $V_{k+1}^{(r)} = 0 \le q_k V_k^{(r)}$. For $x^k \neq x^{k-1}$, $\mu$-strong convexity of $f$ on $\mathcal{B}$ strengthens (24) by $-\alpha_k\mu\|x^k - x^\star\|^2$:
$$
\|x^{k+1} - x^\star\|^2 + 2\alpha_k\bigl(F(x^k) - F^\star\bigr) \le (1 - \alpha_k\mu)\|x^k - x^\star\|^2 - \|u_k\|^2 + 2\langle w_k, u_k \rangle. \tag{45}
$$
Split $2\alpha_k(F(x^k) - F^\star) = 2r\alpha_k(F(x^k) - F^\star) + 2(1 - r)\alpha_k(F(x^k) - F^\star)$ and use $\mu$-strong convexity of $F = f + g$ at $x^\star$ ($F(x^k) - F^\star \ge \frac{\mu}{2}\|x^k - x^\star\|^2$) on the $(1-r)$ piece to obtain
$$
\|x^{k+1} - x^\star\|^2 + 2r\alpha_k\bigl(F(x^k) - F^\star\bigr) \le \bigl(1 - (2 - r)\alpha_k\mu\bigr)\|x^k - x^\star\|^2 - \|u_k\|^2 + 2\langle w_k, u_k \rangle. \tag{46}
$$
Add $\tilde{a}\|u_k\|^2$ to both sides of (46) and apply Lemma 1 with weight $\tilde{a} > 0$, followed by Lemma 2 (eqs. (10)–(12) with $\mu = 0$):
$$
\|x^{k+1} - x^\star\|^2 + \tilde{a}\|u_k\|^2 + 2\alpha_k(r + \tilde{b}\theta_k)\bigl(F(x^k) - F^\star\bigr)
\le \bigl(1 - (2 - r)\alpha_k\mu\bigr)\|x^k - x^\star\|^2
+ (1 + \tilde{a})\theta_k^2 P_\lambda\,\|\Delta x_k\|^2
+ 2\tilde{b}\alpha_k\theta_k\bigl(F(x^{k-1}) - F^\star\bigr). \tag{47}
$$
Verify the contraction factor of each of the last two terms directly from (41) and (42):
- *Step-difference term:* By (41), $\theta_k^2 [P_\lambda]_+ \le \frac{a}{1+a}$, so
  $$
  (1 + \tilde{a})\theta_k^2 P_\lambda \le \frac{1 + a}{\sqrt{\eta}} \cdot \frac{a}{1 + a} = \frac{a}{\sqrt{\eta}} = \frac{a}{1 + a - \sqrt{\eta}}\cdot\frac{1 + a - \sqrt{\eta}}{\sqrt{\eta}} = \sigma\,\tilde{a},
  $$
  with $\sigma = \frac{a}{1 + a - \sqrt{\eta}} < \frac{a}{a} = 1$ since $\sqrt{\eta} < 1$.
- *Objective-gap term:* By (41), $\theta_k^2 \le \eta c + \tau\theta_{k-1}$. Multiplying by $\tilde{b} = \frac{b}{\sqrt{\eta}}$ and using $b c = 1$ gives
  $$
  \tilde{b}\,\theta_k^2 \le \frac{b}{\sqrt{\eta}}\eta c + \tau\tilde{b}\theta_{k-1} = \sqrt{\eta} + \tau\tilde{b}\theta_{k-1} = \frac{\sqrt{\eta}}{r}\cdot r + \tau\cdot\tilde{b}\theta_{k-1} \le \max\bigl\{\eta^{1/4}, \tau\bigr\}\bigl(r + \tilde{b}\theta_{k-1}\bigr),
  $$
  since $\frac{\sqrt{\eta}}{r} = \frac{\sqrt{\eta}}{\eta^{1/4}} = \eta^{1/4} < 1$.

Substituting both bounds into (47) yields $V_{k+1}^{(r)} \le q_k V_k^{(r)}$.

Now we prove $\alpha_k \ge \Pi_\tau(\eta c)\min\{\alpha_{k_0}, \alpha_\star\}$ for all $k \ge k_0$ from **any** starting index $k_0 \ge 0$ (applying this first at $k_0 = 0$ for Part 1, and then at $k_0 = k_1$ for Part 2). Set $M_{k_0} := \min\{\alpha_{k_0}, \alpha_\star\} > 0$ and fix $k \ge k_0$. If $\alpha_k \ge M_{k_0}$, done; otherwise let $j \in \{k_0, \dots, k - 1\}$ be the largest index with $\alpha_j \ge M_{k_0}$. Then $\alpha_i < M_{k_0} \le \alpha_\star$ for all $i \in \{j+1, \dots, k\}$. Because $L_i \le L_{\mathrm{loc}}$ for all $i \ge 1$, the curvature-cap properties from Theorem 1(2) give $\alpha_{j+1}^{\mathrm{curv}} \ge M_{k_0}$ and $\alpha_i^{\mathrm{curv}} > \alpha_{i-1}$ for all $i \in \{j+2, \dots, k\}$. Hence at $i = j + 1$, $\alpha_{j+1} < M_{k_0}$ forces the growth bound to be active: $\theta_{j+1} = \sqrt{\eta c + \tau\theta_j} \ge \sqrt{\eta c} = \phi_{\eta c, \tau}^{(1)}(0)$. For $i \in \{j+2, \dots, k\}$, we verify by induction on $r = i - j \ge 1$ that $\theta_{j+r} \ge \min\{1, \phi_{\eta c, \tau}^{(r)}(0)\}$: if $\theta_{i-1} \ge 1$, then **by hypothesis (41a)** $\phi_{\eta c, \tau}(\theta_{i-1}) = \sqrt{\eta c + \tau\theta_{i-1}} \ge \sqrt{\eta c + \tau} > 1$ while $\alpha_i^{\mathrm{curv}}/\alpha_{i-1} > 1$, so $\theta_i > 1$; if $\theta_{i-1} < 1$, then $\theta_{i-1} \ge \phi_{\eta c, \tau}^{(r-1)}(0)$, so either the curvature bound gives $\theta_i > 1$ or monotonicity of $\phi_{\eta c, \tau}$ gives $\theta_i = \phi_{\eta c, \tau}(\theta_{i-1}) \ge \phi_{\eta c, \tau}^{(r)}(0)$. Multiplying over $r = 1, \dots, k - j$ yields $\alpha_k / \alpha_j \ge \Pi_\tau(\eta c)$, so $\alpha_k \ge \Pi_\tau(\eta c) M_{k_0}$. At $k_0 = 0$, this gives $\alpha_k \ge \alpha_{\min}^{\mathrm{sc}} > 0$ for all $k \ge 0$ and hence $q_k \le q_\star(\alpha_0) < 1$ for all $k \ge 1$.

*Part 2.* If $\alpha_0 \ge \frac{1}{2}\alpha_\star$, take $k_1 = 0$; applying the floor bound at $k_0 = 0$ immediately gives $\alpha_k \ge \frac{1}{2}\Pi_\tau(\eta c)\alpha_\star$ for all $k \ge 0$. Suppose $\alpha_0 < \frac{1}{2}\alpha_\star$, and suppose $\alpha_0, \alpha_1, \dots, \alpha_{K-1} < \frac{1}{2}\alpha_\star$ for some $K > J_0$. Because $\alpha_{j-1} < \frac{1}{2}\alpha_\star < \alpha_\star$ implies $\alpha_j^{\mathrm{curv}}/\alpha_{j-1} > 1$ for every $1 \le j \le K$, the same induction as in Part 1 gives $\theta_j \ge \min\{1, \phi_{\eta c, \tau}^{(j)}(0)\}$ for all $1 \le j \le J_0$, and in particular $\theta_{J_0} \ge 1$ by definition of $J_0$. Now for every $k \in \{J_0 + 1, \dots, K\}$, $\theta_{k-1} \ge 1$ gives growth ratio $\sqrt{\eta c + \tau\theta_{k-1}} \ge \sqrt{\eta c + \tau} > 1$, while for the curvature ratio (since $\alpha_{k-1} < \frac{1}{2}\alpha_\star$):
- If $\lambda \in (1, 2]$, $\alpha_k^{\mathrm{curv}} > \alpha_\star > 2\alpha_{k-1}$, so $\alpha_k^{\mathrm{curv}}/\alpha_{k-1} > 2 = \rho_{\mathrm{curv}}$.
- If $\lambda \in (\frac{1}{1+a}, 1]$, $\alpha_{k-1}^2 L_{\mathrm{loc}}^2 < \frac{1}{4}(\lambda - \frac{1}{1+a})$, so $P_\lambda \le 1 - \lambda + \frac{1}{4}(\lambda - \frac{1}{1+a}) = \frac{a}{1+a} - \frac{3}{4}(\lambda - \frac{1}{1+a})$ (note $\frac{3(1+a)}{4a}(\lambda - \frac{1}{1+a}) \le \frac{3}{4} < 1$), giving $\alpha_k^{\mathrm{curv}}/\alpha_{k-1} \ge \rho_{\mathrm{curv}} > 1$ whenever $P_\lambda > 0$.

Thus $\theta_k \ge \rho_{\mathrm{tr}} = \min\{\sqrt{\eta c + \tau}, \rho_{\mathrm{curv}}\} > 1$ for every $k \in \{J_0 + 1, \dots, K\}$. Together with $\alpha_{J_0} \ge \Pi_\tau(\eta c)\alpha_0$ (from Part 1), this yields $\alpha_K \ge \rho_{\mathrm{tr}}^{K - J_0}\Pi_\tau(\eta c)\alpha_0$. Hence the first index $k_1$ with $\alpha_{k_1} \ge \frac{1}{2}\alpha_\star$ must satisfy (44b). Applying the invariant floor bound from Part 1 at starting index $k_0 = k_1$ (where $M_{k_1} = \min\{\alpha_{k_1}, \alpha_\star\} \ge \frac{1}{2}\alpha_\star$) proves $\alpha_k \ge \frac{1}{2}\Pi_\tau(\eta c)\alpha_\star$ for all $k \ge k_1$, yielding (44c) and the stated complexity. $\square$

---

## 7. Theorem 5: Composite Gradient-Mapping Rate and Unbounded 1-Step Gradient-Norm Spike

Define the proximal gradient mapping $\mathcal{G}_{\alpha_k}(x^k) := \frac{1}{\alpha_k}(x^k - x^{k+1}) = \nabla f(x^k) + \tilde{g}^{k+1}$ (which equals $\nabla f(x^k)$ when $g \equiv 0$).

### Theorem 5 (Best-Iterate $O(1/\sqrt{K})$ Gradient-Mapping Rate and Unbounded 1-Step Spike Witness)
1. *(Non-Asymptotic Composite Best-Iterate Gradient-Mapping Rate — Overlapping Prior Summability Arguments):* Under the hypotheses of Theorem 1 (with $L_{\mathrm{loc}}$ and $\alpha_{\min}$ on the $x^0$-inclusive ball $\mathcal{B} = \overline{B}(x^\star, R)$), for every $K \ge 1$,
   $$
   \sum_{k=1}^K \alpha_k \|\mathcal{G}_{\alpha_k}(x^k)\|^2 = \sum_{k=1}^K \frac{1}{\alpha_k}\|x^{k+1} - x^k\|^2 \le L_{\mathrm{loc}} V_1(x^\star) + 2\psi(x^1), \tag{48}
   $$
   where $\psi(x^1) := g(x^1) - g(x^\star) + \langle \nabla f(x^\star), x^1 - x^\star \rangle \ge 0$ (zero when $g \equiv 0$). Consequently,
   $$
   \min_{1 \le k \le K} \|\mathcal{G}_{\alpha_k}(x^k)\| \le \sqrt{\frac{L_{\mathrm{loc}} V_1(x^\star) + 2\psi(x^1)}{\sum_{k=1}^K \alpha_k}} \le \sqrt{\frac{L_{\mathrm{loc}} V_1(x^\star) + 2\psi(x^1)}{\alpha_{\min}\,K}} = O\!\left(\frac{1}{\sqrt{K}}\right). \tag{49}
   $$
   *(Prior-art note: (48)–(49) directly follows the weighted squared proximal-gradient-mapping summability argument in **Malitsky & Mishchenko, `arXiv:2308.02261v2`, proof of Theorem 3**, and matches the best-iterate $O(1/\sqrt{K})$ order and composite summability analogue of **Zhou, Ma, & Yang, `arXiv:2401.08024v1`, Theorem 3.2 & Theorem 5.4, Eq. (82)**. It does **not** resolve Malitsky & Mishchenko (2024, §5)'s open problem of establishing a **last-iterate** $O(1/k)$ gradient-norm rate.)*
2. *(Unbounded 1-Step Gradient-Norm and Suboptimality Spikes on $H_1$):* Let $\gamma \in (0, 1]$ and $c, d \ge 0$, $\theta_0 \ge 0$ satisfy $\sqrt{c + d\theta_0} > \gamma$. For **every** target amplification
   $$
   M \ge M_0(\gamma, c, d, \theta_0) := \max\left\{2,\;\; \frac{\sqrt{c + d\theta_0}}{\sqrt{c + d\theta_0} - \gamma}\right\},
   $$
   choose
   $$
   \varepsilon := \frac{1}{M} \in \Bigl(0, \frac{1}{2}\Bigr], \qquad
   R := \varepsilon + \frac{(M + 1)(1 - \varepsilon)}{\gamma} > 1, \qquad
   x^0 := R, \qquad
   \alpha_0 := R - \varepsilon > 0. \tag{50}
   $$
   Then Type-I `AdGD` $\alpha_k = \min\{\sqrt{c + d\theta_{k-1}}\alpha_{k-1}, \frac{\gamma}{L_k}\}$ applied to $H_1 \in \mathcal{F}_{0, 1}(\mathbb{R})$ produces $x^1 = \varepsilon = \frac{1}{M}$, $\alpha_1 = \gamma\frac{R - \varepsilon}{1 - \varepsilon} = M + 1$, and $x^2 = -1$, achieving the exact simultaneous spikes
   $$
   \frac{|H_1'(x^2)|}{|H_1'(x^1)|} = M, \qquad \frac{H_1(x^2) - H_1^\star}{H_1(x^1) - H_1^\star} = M^2. \tag{51}
   $$
   Specifically:
   - For canonical `AdGD` ($\gamma = \frac{1}{2}, c = d = 1$), $M_0 = 2$ for **both** $\theta_0 = 1$ and $\theta_0 = 0$, and $(x^0, \alpha_0)$ in (50) is **purely rational** for every rational $M \ge 2$.
   - For *NeurIPS* 2024 `AdGD-1` ($\gamma = \frac{1}{\sqrt{2}}, c = d = 1$), (50) uses the irrational initialization $R = \varepsilon + \sqrt{2}(M + 1)(1 - \varepsilon)$ and holds for every **$M \ge 2$** when $\theta_0 = 1$ ($\sqrt{1 + \theta_0} = \sqrt{2} = 2\gamma$), and for every **$M \ge 2 + \sqrt{2}$** (in particular every integer $M \ge 4$) under *NeurIPS* 2024 Algorithm 1's $\theta_0 = 0$ initialization ($\sqrt{1 + 0} = 1$). Moreover, for every **rational** target $M \in \mathbb{Q}$ satisfying $M \ge 2$ (when $\theta_0 = 1$) or $M \ge 2 + \sqrt{2}$ (e.g., every rational $M \ge 4$ when $\theta_0 = 0$), $\varepsilon = 1/M \in \mathbb{Q}$, so choosing any rational $x^0 = R_{\mathrm{rat}} \ge R$ and $\alpha_0 = R_{\mathrm{rat}} - \varepsilon \in \mathbb{Q}$ yields $x^1 = \varepsilon \in \mathbb{Q}$ and $x^2 \le -1$, giving a **purely rational initialization** achieving exact $|H_1'(x^2)|/|H_1'(x^1)| = M$ and $(H_1(x^2) - H_1^\star)/(H_1(x^1) - H_1^\star) \ge M^2$ for both $\theta_0 = 1$ ($M \in \mathbb{Q}_{\ge 2}$) and $\theta_0 = 0$ ($M \in \mathbb{Q}$, $M \ge 2 + \sqrt{2}$).

**Proof.**
*Part 1.* Summing (28) from $k = 1$ to $K$ and using $\sum_{k=1}^K \alpha_k\|\nabla f(x^k) - \nabla f(x^\star)\|^2 \le L_{\mathrm{loc}} V_1(x^\star)$ (from the proof of Theorem 1(3)) plus $\psi(x^{K+1}) \ge 0$ immediately yields (48); dividing by $\sum_{k=1}^K \alpha_k \ge K\alpha_{\min}$ gives (49).

*Part 2.* Because $x^0 = R > 1$, $H_1'(x^0) = 1$, so $x^1 = x^0 - \alpha_0(1) = \varepsilon \in (0, \frac{1}{2}]$, whence $H_1'(x^1) = \varepsilon$ and $H_1(x^1) = \frac{1}{2}\varepsilon^2$. Thus $L_1 = \frac{1 - \varepsilon}{R - \varepsilon}$, and the curvature cap is $\frac{\gamma}{L_1} = \gamma\frac{R - \varepsilon}{1 - \varepsilon} = \frac{\gamma}{1-\varepsilon}\alpha_0$. The condition $M \ge \frac{\sqrt{c + d\theta_0}}{\sqrt{c + d\theta_0} - \gamma}$ is algebraically equivalent to $\frac{\gamma}{1 - 1/M} \le \sqrt{c + d\theta_0}$, so the curvature cap is active: $\alpha_1 = \gamma\frac{R - \varepsilon}{1 - \varepsilon} = M + 1$. Therefore $x^2 = x^1 - \alpha_1 H_1'(x^1) = \frac{1}{M} - (M + 1)\frac{1}{M} = -1$, so $H_1'(x^2) = -1$ and $H_1(x^2) = \frac{1}{2}$, yielding (51) identically. If $R$ is replaced by any $R_{\mathrm{rat}} \ge R$ with $\alpha_0 = R_{\mathrm{rat}} - \varepsilon$, the ratio $\frac{\gamma}{L_1}/\alpha_0 = \frac{\gamma}{1-\varepsilon}$ is unchanged (so the curvature cap remains active) and $\alpha_1 = \gamma\frac{R_{\mathrm{rat}} - \varepsilon}{1 - \varepsilon} \ge M + 1$, whence $x^2 = \frac{1}{M} - \frac{\alpha_1}{M} \le -1$, giving $H_1'(x^2) = -1$ (exact ratio $M$) and $H_1(x^2) = |x^2| - \frac{1}{2} \ge \frac{1}{2}$ (suboptimality ratio $\ge M^2$). $\square$

---

## 8. Honest Scope and Remaining Open Problems

1. **Exact Type-I `AdGD` curvature ceiling at $(c, d) = (1, 1)$:** Theorem 1(4)(iv) (and Malitsky–Mishchenko 2024, Alg. 1) proves global convergence up to $\gamma = \frac{1}{\sqrt{2}}$ (and up to $\gamma < 1$ with $c = 2(1-\gamma^2) < 1$), while Theorem 3(1) proves exponential divergence on $H_1$ for all $\gamma > \gamma_{\mathrm{plastic}} \approx 1.509755$. Determining the exact convergence threshold of pure Type-I `AdGD` $\alpha_k = \min\{\sqrt{1+\theta_{k-1}}\alpha_{k-1}, \frac{\gamma}{L_k}\}$ inside the gap $\gamma \in (\frac{1}{\sqrt{2}}, \gamma_{\mathrm{plastic}}]$ remains open.
2. **Memoryless Type-I intermediate region (remaining part of MM24 §2 Q1):** Theorem 2 proves memoryless convergence for $\rho \le \sqrt{2(1-\gamma^2)}$ ($\gamma < \frac{1}{\sqrt{2}}$) and Huber explosion (or exact limit cycles at the left endpoints) on every nonempty multi-step resonance window $\gamma \in [\frac{2}{\rho^m}, \frac{2(\rho-1)}{\rho^m - 1})$ ($m \ge 1$, including all $\rho > 2/\gamma$ at $m = 1$, finitely many windows for $1 < \rho < 2$ such as $(\rho, \gamma, m) = (\frac{9}{5}, \frac{2}{3}, 2)$ where $r_2 = \frac{27}{25} > 1, S_2 = \frac{14}{15} < 1$, and infinitely many windows accumulating at $0^+$ for all $\rho \ge 2$). Closing the remaining complementary region $\bigl\{(\rho, \gamma) : \sqrt{2(1-\gamma^2)} < \rho < \min(2, 2/\gamma)\bigr\} \setminus \bigcup_{m \ge 1}\bigl\{(\rho, \gamma) : \frac{2}{\rho^m} \le \gamma < \frac{2(\rho-1)}{\rho^m - 1}\bigr\}$ for memoryless Type-I `AdGD` — and determining whether non-multiplicative memoryless growth controls exist — remains open.
3. **Last-iterate $O(1/K)$ gradient-norm rate (MM24 §5):** Theorem 5(1) records the best-iterate $O(1/\sqrt{K})$ bound (overlapping MM24 Theorem 3 and Zhou–Ma–Yang Theorems 3.2 & 5.4) and Theorem 5(2) rules out monotone last-iterate gradient-norm decrease via an exact $M$-fold 1-step spike witness on $H_1$; establishing (or refuting) whether $\min_{1 \le k \le K} \|\nabla f(x^k)\| = O(1/K)$ or last-iterate $\|\nabla f(x^K)\| = O(1/K)$ holds globally for `AdGD` on $\mathcal{F}_{0, L}(\mathcal{H})$ remains open.
4. **Pareto trade-off near $2/L$:** In Theorem 1(4)(i), approaching $t_{\max}(a, \lambda) \to 2^-$ requires $a \to \infty$ and $\lambda \downarrow \frac{1}{1+a}$, which increases the initial transient term $a\|x^1 - x^0\|^2$ in $V_1$ and lowers the worst-case floor $\alpha_\star L_{\mathrm{loc}} = \sqrt{\lambda - \frac{1}{1+a}} \to 0^+$. Moderate choices such as $(a, \lambda) = (1, 1)$ ($t_{\max} = \frac{1+\sqrt{3}}{2} \approx 1.366$, $\alpha_\star L = \frac{1}{\sqrt{2}}$), $(a, \lambda) = (1, \frac{3}{4})$ ($t_{\max} \approx 1.425$, memoryless $\rho = \frac{2}{\sqrt{3}}$, $\alpha_\star L = \frac{1}{2}$), and $(a, \lambda) = (2, \frac{1}{2})$ ($t_{\max} \approx 1.604$, memoryless $\rho = \frac{2}{\sqrt{3}}$, $\alpha_\star L = \frac{1}{\sqrt{6}}$) give strong practical trade-offs.

---

## References

- **Y. Malitsky and K. Mishchenko (2020).** Adaptive Gradient Descent without Descent. *Proc. 37th Int. Conf. on Machine Learning (ICML 2020)*, PMLR **119**:6702–6712 (expanded version with §7.1 and Algorithm 4: `arXiv:1910.09529v2`, Aug. 2020).
- **Y. Malitsky and K. Mishchenko (2024).** Adaptive Proximal Gradient Method for Convex Optimization. *Advances in Neural Information Processing Systems (NeurIPS 2024)* (`arXiv:2308.02261v2`, Feb. 2024; DOI `10.52202/079017-3193`).
- **P. Latafat, A. Themelis, L. Stella, and P. Patrinos (2025, online 2024).** Adaptive proximal algorithms for convex optimization under local Lipschitz continuity of the gradient. *Mathematical Programming* **213**:433–471 (`arXiv:2301.04431v4`, Mar. 2024; DOI `10.1007/s10107-024-02143-7`).
- **P. Latafat, A. Themelis, and P. Patrinos (2024).** On the convergence of adaptive first order methods: proximal gradient and alternating minimization algorithms. `arXiv:2311.18431v2` (v1 Nov. 2023; v2 May 2024).
- **D. Zhou, S. Ma, and J. Yang (2024).** AdaBB: Adaptive Barzilai-Borwein Method for Convex Optimization. `arXiv:2401.08024v1` (Jan. 2024).
- **K. A. Oikonomidis, E. Laude, P. Latafat, A. Themelis, and P. Patrinos (2024).** Adaptive proximal gradient methods are universal without approximation. *Proc. 41st Int. Conf. on Machine Learning (ICML 2024)* (`arXiv:2402.06271v2`, v1 Feb. 2024; v2 Jul. 2024).
- **S. Kagawa and N. Yamashita (2026).** Extension of the safeguarding stepsize interval in Adaptive Gradient Descent. `arXiv:2607.12478v1` (Jul. 2026).
