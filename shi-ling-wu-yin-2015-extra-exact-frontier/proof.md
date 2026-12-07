# Complete Exact Step-Size Frontiers, Cocoercive-vs-Gradient Popov Separation, Strongly Convex Overshooting Acceleration, and Indefinite-Mixing Phase Diagram for Generalized EXTRA and Exact Diffusion

## 1. Problem Formulation, Pedigree, and Summary of Main Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and induced norm $\|\cdot\|$, and consider an undirected, connected network of $n \ge 2$ agents solving the decentralized consensus optimization problem
$$
\min_{x \in \mathcal{H}} \; \bar{f}(x) := \frac{1}{n} \sum_{i=1}^n f_i(x), \tag{1}
$$
or more generally the decentralized consensus monotone inclusion
$$
\text{find } x_\star \in \mathcal{H} \quad \text{such that} \quad 0 = \frac{1}{n} \sum_{i=1}^n B_i(x_\star), \tag{2}
$$
where each agent $i \in \{1, \dots, n\}$ holds a local operator $B_i \colon \mathcal{H} \to \mathcal{H}$. We distinguish three standard operator classes with $L > 0$ and $\mu \in [0, L)$:
- **$\frac{1}{L}$-cocoercive operators** $\mathcal{C}_{1/L}(\mathcal{H})$: single-valued $B_i \colon \mathcal{H} \to \mathcal{H}$ satisfying
  $$
  \langle B_i(u) - B_i(v),\, u - v \rangle \ge \frac{1}{L}\|B_i(u) - B_i(v)\|^2 \qquad \forall u, v \in \mathcal{H}. \tag{3}
  $$
- **Smooth convex gradients** $\nabla \mathcal{F}_{0, L}(\mathcal{H}) \subsetneq \mathcal{C}_{1/L}(\mathcal{H})$: $B_i = \nabla f_i$ where $f_i \colon \mathcal{H} \to \mathbb{R}$ is convex and $L$-smooth, so that for every $u, v \in \mathcal{H}$ the Bregman co-coercivity identity holds:
  $$
  f_i(v) - f_i(u) - \langle \nabla f_i(u),\, v - u \rangle \ge \frac{1}{2L}\|\nabla f_i(v) - \nabla f_i(u)\|^2. \tag{4}
  $$
- **Smooth strongly convex gradients** $\nabla \mathcal{F}_{\mu, L}(\mathcal{H})$ ($0 < \mu < L$, $q := \mu/L \in (0, 1)$): $B_i = \nabla f_i$ with $f_i \in \mathcal{F}_{\mu, L}(\mathcal{H})$, equivalently $B_i - \mu I \in \nabla \mathcal{F}_{0, L - \mu}(\mathcal{H})$ and
  $$
  \langle B_i(u) - B_i(v) - \mu(u - v),\, L(u - v) - (B_i(u) - B_i(v)) \rangle \ge 0 \qquad \forall u, v \in \mathcal{H}. \tag{5}
  $$

Throughout, we assume that the solution set $\mathcal{X}_\star := \{x_\star \in \mathcal{H} : \sum_{i=1}^n B_i(x_\star) = 0\}$ is nonempty (a singleton whenever $\mu > 0$). Stacking agent states as $\mathbf{x} = (x_1, \dots, x_n)^\top \in \mathcal{H}^n$ and operators as $\mathbf{B}(\mathbf{x}) = (B_1(x_1), \dots, B_n(x_n))^\top \in \mathcal{H}^n$ (with $\mathbf{F}(\mathbf{x}) := \sum_{i=1}^n f_i(x_i)$ when $B_i = \nabla f_i$), we equip $\mathcal{H}^n$ with the standard inner product $\langle \mathbf{u}, \mathbf{v} \rangle = \sum_{i=1}^n \langle u_i, v_i \rangle$ and apply any $n \times n$ matrix $M$ via $M \otimes I_{\mathcal{H}}$ (abbreviated $M$).

### Commuting Mixing Pair and Generalized EXTRA

Let $W, \widetilde{W} \in \mathbb{S}^n$ be a pair of **commuting, symmetric, doubly stochastic** mixing matrices ($W\mathbf{1} = \widetilde{W}\mathbf{1} = \mathbf{1}$) sharing an orthonormal eigenbasis $\{v_1, \dots, v_n\}$ with $v_1 = \frac{1}{\sqrt{n}}\mathbf{1}$ and corresponding eigenvalue pairs $(1, 1)$ on $\operatorname{span}(\mathbf{1})$ and $(\lambda_i, \tilde{\lambda}_i)$ ($i = 2, \dots, n$) on $\mathbf{1}^\perp$. The natural Schur stability triangle for each non-consensus eigenmode $(\lambda, \tilde{\lambda})$ is
$$
\mathcal{T}_{\mathrm{Schur}} := \bigl\{(\lambda, \tilde{\lambda}) \in \mathbb{R}^2 : -1 \le \lambda < \tilde{\lambda} < 1 \bigr\}. \tag{6}
$$
In particular, $\mathcal{T}_{\mathrm{Schur}}$ includes the **one-parameter affine family**
$$
\widetilde{W}_\theta := \theta I + (1 - \theta) W, \qquad \theta \in (0, 1), \tag{7}
$$
for any connected symmetric doubly stochastic $W$ with spectrum $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, \lambda_2] \subset [-1, 1)$, where $\tilde{\lambda}_i = \theta + (1 - \theta)\lambda_i$ satisfies $\tilde{\lambda}_i - \lambda_i = \theta(1 - \lambda_i) > 0$ and $|\tilde{\lambda}_i| < 1$ whenever $-1 \le \underline{\lambda} < 1$ and $\theta \in (0, 1)$. Notice that (6) **drops both** of the classical restrictions $\widetilde{W} \succ 0$ (allowing **indefinite** $\tilde{\lambda} < 0$ and **singular** $\tilde{\lambda} = 0$) and $\widetilde{W} \preceq \frac{I + W}{2}$ (allowing **overshot** $\theta \in (\frac{1}{2}, 1)$).

With constant step size $\alpha > 0$ (normalized dimensionlessly as $h := \alpha L > 0$), **Generalized EXTRA** (Shi, Ling, Wu, and Yin 2015) is given by
$$
\begin{aligned}
\mathbf{x}^1 &= W \mathbf{x}^0 - \alpha \mathbf{B}(\mathbf{x}^0), \\
\mathbf{x}^{k+2} &= (I + W) \mathbf{x}^{k+1} - \widetilde{W} \mathbf{x}^k - \alpha\bigl(\mathbf{B}(\mathbf{x}^{k+1}) - \mathbf{B}(\mathbf{x}^k)\bigr), \qquad k \ge 0.
\end{aligned} \tag{EXTRA}
$$
Its sister **Generalized Exact Diffusion / NIDS** (Yuan, Ying, Zhao, and Sayed 2019; Li, Shi, and Yan 2019) replaces the gradient difference by $\widetilde{W}(\mathbf{B}(\mathbf{x}^{k+1}) - \mathbf{B}(\mathbf{x}^k))$:
$$
\begin{aligned}
\mathbf{x}^1 &= W \mathbf{x}^0 - \alpha \widetilde{W} \mathbf{B}(\mathbf{x}^0), \\
\mathbf{x}^{k+2} &= (I + W) \mathbf{x}^{k+1} - \widetilde{W} \mathbf{x}^k - \alpha \widetilde{W}\bigl(\mathbf{B}(\mathbf{x}^{k+1}) - \mathbf{B}(\mathbf{x}^k)\bigr), \qquad k \ge 0.
\end{aligned} \tag{ED/NIDS}
$$
*(Note: The standard Exact Diffusion initialization $\mathbf{x}^1 = \widetilde{W}(\mathbf{x}^0 - \alpha \mathbf{B}(\mathbf{x}^0))$ is obtained by shifting the dual variable by $U\mathbf{x}^0$, i.e. starting from $\mathbf{y}^0 = 0$ instead of $\mathbf{y}^0 = U\mathbf{x}^0$; both share the identical primal-dual fixed points and recursion (9) below.)*

### Primary Source Pedigree and Explicit Open Questions Addressed

1. **W. Shi, Q. Ling, G. Wu, and W. Yin (2015)**, *"EXTRA: An Exact First-Order Algorithm for Decentralized Consensus Optimization"*, *SIAM Journal on Optimization* **25**(2):944–966 (DOI `10.1137/14096668X`, `arXiv:1404.6264v4`; live-verified citations on 2026-12-04: **1,545** OpenAlex, **1,086** Crossref, **987** OpenCitations).
   - **Assumption 1 (part 4)** imposed $\widetilde{W} \succ 0$ and $\frac{I + W}{2} \succeq \widetilde{W} \succeq W$.
   - **Theorem 3.3** (`arXiv:1404.6264v4` numbering) proved convergence under $0 < \alpha < \frac{2\lambda_{\min}(\widetilde{W})}{L}$, which for canonical $\widetilde{W} = \frac{I + W}{2}$ reduces to $\alpha L < 1 + \underline{\lambda}$ and collapses to $0$ as $\underline{\lambda} \to -1^+$.
   - **Remark 2 ("Acceleration by overshooting $\widetilde{W}$")** in `arXiv:1404.6264v4` (referring to **Theorems 3.5 and 3.7** for the strongly convex linear-rate guarantees) explicitly highlighted an unresolved analytical phenomenon: the condition $\frac{I + W}{2} \succeq \widetilde{W}$ in part 4 of Assumption 1 can be relaxed in the strongly convex setting, noting that certain "overshot" choices $\widetilde{W} \succeq \frac{I + W}{2}$ such as $\widetilde{W} = \frac{1.5I + W}{2.5}$ ($\theta = \frac{3}{5}$) still give linear convergence and were empirically observed to slightly accelerate EXTRA.
   - **Remark 3 ("Step size optimization")** in `arXiv:1404.6264v4` explicitly noted that deriving an optimal step size and corresponding explicit linear convergence rate by optimizing the quantities in their proof becomes quite tricky and messy.
2. **Z. Li and M. Yan (2021)**, *"New convergence analysis of a primal-dual algorithm with large stepsizes"*, *Advances in Computational Mathematics* **47**, Article 9 (DOI `10.1007/s10444-020-09840-9`, `arXiv:1711.06785v2`; **34** OpenAlex citations) analyzed the **single canonical slice** $\widetilde{W} = \frac{I+W}{2}$ ($\theta = \frac{1}{2}$) of PG-EXTRA, improving Shi et al.'s $1 + \underline{\lambda}$ to $\alpha L < \frac{5 + 3\underline{\lambda}}{4}$ (requiring $5I + 3W \succ 0$).
3. **Y. Li and M. Yan (2021)**, *"On linear convergence of two decentralized algorithms"*, *Journal of Optimization Theory and Applications* **189**(1):271–290 (DOI `10.1007/s10957-021-01833-y`, `arXiv:1906.07225`, OpenAlex `W3134851553`, **9** citations) already relaxed $\widetilde{W} \succ 0$ in **Assumption 1 and Theorems 4.1–4.2** (under restricted strong convexity for linear rates): for EXTRA under the classical upper ordering $\widetilde{W} \preceq \frac{I+W}{2}$, they allowed $\widetilde{W} \succ -\frac{1}{3} I$ with a general-mixing step-size theorem, and for smooth canonical NIDS they proved $\alpha L < 2$ under $W \succ -\frac{5}{3} I$ (permitting indefinite $(I+W)/2$ in signed mixing). Our contributions strictly beyond Li–Yan (*JOTA* 2021) are: (i) covering the **entire** Schur triangle $\mathcal{T}_{\mathrm{Schur}} = \{-1 \le \lambda < \tilde{\lambda} < 1\}$, including arbitrary overshooting $\widetilde{W} \not\preceq \frac{I+W}{2}$ and arbitrarily negative indefinite eigenvalues $\tilde{\lambda} \in (-1, -\frac{1}{3}]$; (ii) the exact necessary-and-sufficient $\mathcal{C}_{1/L}$ frontier (Regimes I & II, phase-transition parabola $\Gamma = 0$, and exact bipartite overshooting $\theta_\star(-1) = 6 - 3\sqrt{3}$); (iii) the Bregman–Popov functional Lyapunov proving unbounded $\nabla\mathcal{F}_{0, L}$-vs-$\mathcal{C}_{1/L}$ separation; and (iv) the complete Exact Diffusion / NIDS full-$2/L$ phase diagram across all $-1 \le \lambda < \tilde{\lambda} \le \frac{2+\lambda}{3}$ (including arbitrary indefinite $\tilde{\lambda} \in (-1, 0]$ and overshooting up to the sharp breakpoint $\theta = \frac{2}{3}$).
4. **K. Yuan, B. Ying, X. Zhao, and A. H. Sayed (2019)**, *"Exact Diffusion for Distributed Optimization and Learning—Part I & II"*, *IEEE Trans. Signal Process.* **67**(3):708–739 (DOIs `10.1109/TSP.2018.2875898` and `10.1109/TSP.2018.2875883`; **286** and **102** OpenAlex citations) and **Z. Li, W. Shi, and M. Yan (2019)**, *"A Decentralized Proximal-Gradient Method with Network Independent Step-Sizes and Separated Convergence Rates"*, *IEEE Trans. Signal Process.* **67**(17):4494–4506 (DOI `10.1109/TSP.2019.2926022`, `arXiv:1704.07807v2`; **307** OpenAlex citations) established Exact Diffusion / NIDS under $\widetilde{W} \succ 0$ and $\widetilde{W} \preceq \frac{I+W}{2}$ (specifically $\alpha L < 2$ at $\widetilde{W} = \frac{I+W}{2}$), arguing that Exact Diffusion has a strictly wider stability range than EXTRA.
5. **J. Xu, Y. Tian, Y. Sun, and G. Scutari (2021)**, *"Distributed Algorithms for Composite Optimization: Unified Framework and Convergence Analysis"*, *IEEE Trans. Signal Process.* **69**:3555–3570 (DOI `10.1109/TSP.2021.3086579`, `arXiv:2002.11534v2`; **117** OpenAlex citations): their unified ABC framework (**Assumption 20**) permits singular positive semidefinite $B \succeq 0$, and specializing to Exact Diffusion ($A = B = \widetilde{W} \succeq 0, C = \widetilde{W} - W$) yields precisely $2I + W - 3\widetilde{W} \succeq 0$ (i.e., $0 \le \tilde{\lambda} \le \frac{2 + \lambda}{3}$, restricted to the PSD portion $\widetilde{W} \succeq 0$); moreover, their convex **Theorem 24** proves only $\alpha L \le 1$ in that specialization. Our Theorem 4 both extends to strictly indefinite mixing $\tilde{\lambda} \in (-1, 0)$ and upgrades the step-size bound to the **sharp full centralized ceiling $\alpha L < 2$** on all $\mathcal{C}_{1/L}(\mathcal{H})$ across the entire region $-1 \le \lambda < \tilde{\lambda} \le \frac{2+\lambda}{3}$ via a single elementary diagonal Lyapunov, while proving $\theta = \frac{2}{3}$ is the exact sharp breakpoint beyond which $h_{\max}^{\mathrm{ED}} < 2$.
6. Other related unified/automated/non-convex frameworks: **W. Shi, Q. Ling, G. Wu, and W. Yin (2015)** (PG-EXTRA, DOI `10.1109/TSP.2015.2461520`, **369** OpenAlex citations), **S. A. Alghunaim, E. K. Ryu, K. Yuan, and A. H. Sayed (2021)** (DOI `10.1109/TAC.2020.3009363`, **157** OpenAlex citations), **A. Sundararajan, B. Van Scoy, and L. Lessard (2020)** (DOI `10.1109/TCNS.2020.2988009`, **65** OpenAlex citations), **S. Colla and J. M. Hendrickx (2023, 2026)** (DOI `10.1109/TAC.2023.3251902`, **17** OpenAlex citations; and *Open J. Math. Optim.* **7**, Article 1, DOI `10.5802/ojmo.49`, symmetry-reduced decentralized PEP), and **L. Qin and Y. Pu (2025)** (`arXiv:2503.11104`, dynamical-systems analysis of EXTRA in non-convex optimization).

### Summary of Main Results

- **Theorem 1 (Complete Exact $\mathcal{C}_{1/L}$ Step-Size Frontier of Generalized EXTRA on $\mathcal{T}_{\mathrm{Schur}}$):** We determine the **exact necessary and sufficient** constant step-size convergence frontier $h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda})$ of Generalized EXTRA across the entire Schur mixing triangle $\mathcal{T}_{\mathrm{Schur}}$ (going beyond both $\widetilde{W} \succ -\frac{1}{3} I$ and $\widetilde{W} \preceq \frac{I+W}{2}$ even for $\mu = 0$). A simple parabola
  $$
  \Gamma(\lambda, \tilde{\lambda}) := (\tilde{\lambda} - \lambda)^2 + 4\lambda - 12\tilde{\lambda} + 8 = 0 \quad \Longleftrightarrow \quad \tilde{\lambda} = \tilde{\lambda}_{\mathrm{crit}}(\lambda) := \lambda + 6 - 2\sqrt{7 + 2\lambda}
  $$
  partitions $\mathcal{T}_{\mathrm{Schur}}$ into:
  - **Regime I ($\Gamma(\lambda, \tilde{\lambda}) \ge 0$, covering every indefinite $\tilde{\lambda} \le 0$ down to $-1$, every under-relaxed $\tilde{\lambda} \le \frac{1+\lambda}{2}$, and an explicit overshot band):** $h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) = 1 + \frac{\lambda + \tilde{\lambda}}{2}$, certified by an explicit rational $2 \times 2$ Lyapunov matrix $P_{\mathrm{I}} \succ 0$ whose dissipation minor equals $\frac{\Gamma(\lambda, \tilde{\lambda})}{(2 + \lambda + \tilde{\lambda})^2} \ge 0$, and matched by 1D homogeneous quadratics under the prescribed EXTRA initialization.
  - **Regime II ($\Gamma(\lambda, \tilde{\lambda}) < 0$, heavily overshot):** $h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) = \frac{2(1 - \tilde{\lambda})(2s - 3 - \lambda)}{(2 - s)^2} < 1 + \frac{\lambda + \tilde{\lambda}}{2}$ where $s := \sqrt{2 + \lambda + \tilde{\lambda}}$, certified by an explicit rank-1 Lyapunov matrix $P_{\mathrm{II}} \succ 0$ with $\det(P_{\mathrm{II}}) = \frac{1}{\tilde{\lambda} - \lambda}$, and matched **exactly** (for $\dim\mathcal{H} \ge 2$) by explicit 2D linear $\frac{1}{L}$-cocoercive rotated operators exhibiting unit-circle oscillation at $h = h_{\mathcal{C}_{1/L}}$ and exponential divergence for every $h > h_{\mathcal{C}_{1/L}}$ under the prescribed EXTRA initialization.
  - **Exact Optimal Overshooting on $\mathcal{C}_{1/L}$:** Maximizing $h_{\mathcal{C}_{1/L}}$ over $\theta \in (0, 1)$ strictly beats Li–Yan's canonical $\theta = \frac{1}{2}$ limit $\frac{5 + 3\underline{\lambda}}{4}$ for every $\underline{\lambda} \in [-1, 1)$; at the bipartite limit $\underline{\lambda} = -1$, the exact optimum is $\theta_\star(-1) = 6 - 3\sqrt{3} \approx 0.80385$ with $h_{\mathcal{C}_{1/L}}^\star(-1) = 12\sqrt{3} - 20 \approx 0.78461$ (**+56.92%** above Li–Yan's $\frac{1}{2}$ and infinitely above Shi et al.'s $0$).
- **Theorem 2 (Exact Popov Functional Lyapunov & Strict $\nabla\mathcal{F}_{0, L}$-vs-$\mathcal{C}_{1/L}$ Separation):** Adding the Bregman–Popov functional term $\eta \alpha D_{\mathbf{F}}(\mathbf{x}^{k-1}, \mathbf{x}_\star)$ separates smooth convex gradients $\nabla \mathcal{F}_{0, L}(\mathcal{H})$ from general $\frac{1}{L}$-cocoercive operators $\mathcal{C}_{1/L}(\mathcal{H})$ throughout Regime II:
  - **(a) Single-Mode Exact Closure:** For every $(\lambda, \tilde{\lambda}) \in \mathcal{T}_{\mathrm{Schur}}$ (all the way to $\tilde{\lambda} \to 1^-$), an explicit closed-form completing-the-square SOS identity certifies global convergence on $\nabla \mathcal{F}_{0, L}(\mathcal{H})$ for **every** $0 < \alpha L < 1 + \frac{\lambda + \tilde{\lambda}}{2}$, proving an **unbounded separation** $h_{\nabla \mathcal{F}_{0, L}} / h_{\mathcal{C}_{1/L}} \to +\infty$ as $\tilde{\lambda} \to 1^-$ (with concrete strictly positive rational $3 \times 3$ time-domain Popov Lyapunov matrices $P_{\mathrm{Pop}} \in \mathbb{Q}^{3 \times 3}$).
  - **(b) Network-Uniform Multi-Mode Popov Frontier & Asymptotics:** For arbitrary $n$-node connected networks with $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, 1)$ and $\widetilde{W}_\theta = \theta I + (1 - \theta)W$, Theorem 1 ($\eta = 0$) covers $\theta \in (0, \frac{2}{3}]$ and the single uniform scalar weight $\eta = \frac{2 - \theta}{\theta}$ yields an exact algebraic discriminant $\Delta_{\mathrm{Pop}}(x, \theta) = 4x^2[(2-\theta)^2 x^2 - 8\theta(2-\theta)(1-\theta)x - 32\theta(1-\theta)]$ certifying global convergence on $\nabla\mathcal{F}_{0,L}(\mathcal{H})$ for **every** $\lambda \in [\underline{\lambda}, 1)$ simultaneously up to $0 < \alpha L < 1 + \frac{\theta + (2-\theta)\underline{\lambda}}{2}$ across all $\theta \in [\frac{1}{2}, \theta_{\mathrm{unif}}(\underline{\lambda})]$ — hence across the entire interval $\theta \in (0, \theta_{\mathrm{unif}}(\underline{\lambda})]$ (e.g., up to $\theta_{\mathrm{unif}}(-1) \approx 0.88819$ with $\alpha L < 0.88819$ for arbitrary bipartite-admitting $W$, **+77.64%** above Li–Yan, and up to $\theta_{\mathrm{unif}}(0) \approx 0.97305$ with $\alpha L < 1.4865$ for all $W \succeq 0$). We also establish the exact slow-mode dynamic-term limit $\frac{1-s}{\theta s^2}[2(1-\theta) + \theta(1-\eta)s]$ (whose step-size-independent nonnegativity threshold is $\eta \le \frac{2}{\theta} - 1$, whereas small $h > 0$ can compensate $\eta > \frac{2}{\theta} - 1$, as demonstrated explicitly at $\theta = \frac{1}{2}, \eta = 4, h = \frac{1}{40}$) and the universal EXTRA upper bound $\sup_{\theta \in (0, 1)} h_{\mathrm{EXTRA}}(\underline{\lambda}, \theta) \le \frac{3 + \underline{\lambda}}{2} < 2$ (attained with equality on the single-mode frontier as $\theta \to 1^-$).
- **Theorem 3 (Analytical Resolution of Shi–Ling–Wu–Yin Remark 2 — Strongly Convex Overshooting Acceleration):** For $f_i \in \mathcal{F}_{\mu, L}(\mathcal{H})$ ($q = \mu/L \in (0, 1)$) and attained extremal eigenvalues $\underline{\lambda} = \lambda_{\min}(W|_{\mathbf{1}^\perp})$, $\lambda_2 = \lambda_{\max}(W|_{\mathbf{1}^\perp})$, we prove the exact universal worst-case Q-linear contraction lower bound $\rho \ge \max\{\rho_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q), \sqrt{\max(0, \tilde{\lambda}_2 - q h)}\}$, where $\rho_\star$ is the unique root in $(0, 1)$ of $(1+q)\rho^2 + q(1+\underline{\lambda})\rho + q\tilde{\lambda}_{\min} - 1 = 0$, with $\frac{\partial \rho_\star}{\partial \theta} < 0$. Using exact bivariate Bernstein positivity/semidefiniteness of the $\rho$-contraction Circle-Criterion polynomial $P_\rho(c; \lambda)$ across $[\underline{\lambda}, \lambda_2] \times [-1, 1]$, nonstrict KYP with observability-enforced strict $P_{\rho_\star, i} \succ 0$, and concrete loop-shifted rational $2 \times 2$ Lyapunov matrices $P_\rho \in \mathbb{Q}^{2 \times 2}$, we prove **zero-gap attainment** of $\rho_\star(\theta)$ and **strict worst-case Q-linear acceleration** of overshot $\widetilde{W}_\theta$ (including Shi–Ling–Wu–Yin's exact example $\theta = \frac{3}{5}$, i.e., $\widetilde{W} = \frac{1.5I+W}{2.5}$, as well as $\theta = \frac{7}{10}$) over canonical $\theta = \frac{1}{2}$, together with a certified **step-size-optimized reversal** showing that excessive overshooting ($\theta \to 1^-$) strictly degrades the optimal Q-linear rate below an achievable intermediate-$\theta$ rate.
- **Theorem 4 (Complete Exact Phase Diagram of Generalized Exact Diffusion / NIDS vs. Generalized EXTRA):** Using the **single elementary diagonal Lyapunov matrix** $P_{\mathrm{ED}}(\lambda, \tilde{\lambda}) = \operatorname{diag}\bigl(1, \frac{2}{(\tilde{\lambda}-\lambda)(2 - (\tilde{\lambda}-\lambda))}\bigr)$, we prove that Generalized Exact Diffusion / NIDS achieves the **full centralized step-size frontier** $\alpha L < 2$ on all $\mathcal{C}_{1/L}(\mathcal{H})$ across the entire region $-1 \le \lambda < \tilde{\lambda} \le \frac{2 + \lambda}{3}$ — extending Yuan et al. (2019), Li–Shi–Yan (2019), Li–Yan (*JOTA* 2021, canonical signed NIDS), and Xu et al. (2021, Assumption 20 / Theorem 24, upgrading $h \le 1$ to sharp $h < 2$) to cover every indefinite ($\tilde{\lambda} \in (-1, 0)$) and singular ($\tilde{\lambda} = 0$) mixing matrix as well as overshooting up to the **exact sharp breakpoint** $\theta = \frac{2}{3}$. Beyond $\tilde{\lambda} > \frac{2 + \lambda}{3}$ ($\theta > \frac{2}{3}$), Exact Diffusion / NIDS strictly loses $\alpha L < 2$, dropping to $\frac{2 + \lambda + \tilde{\lambda}}{2\tilde{\lambda}} < 2$ on $\nabla\mathcal{F}_{0, L}$ and $\frac{1}{\tilde{\lambda}} h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) \to 0$ on $\mathcal{C}_{1/L}$.

---

## 2. Preliminaries: Primal–Dual Lifting, Exact Fixed Points, and Modal Decomposition

Because $W, \widetilde{W} \in \mathbb{S}^n$ commute and satisfy $\widetilde{W} - W \succeq 0$ with $\ker(\widetilde{W} - W) = \operatorname{span}(\mathbf{1})$ on $\mathcal{T}_{\mathrm{Schur}}$, the unique positive semidefinite square root $U := (\widetilde{W} - W)^{1/2} \in \mathbb{S}_+^n$ commutes with $W, \widetilde{W}$ and satisfies $\ker(U) = \operatorname{span}(\mathbf{1})$ and $\operatorname{range}(U) = \mathbf{1}^\perp$.

### Lemma 2.1 (Primal–Dual Equivalence and Fixed-Point Invariance — Including Indefinite and Singular $\widetilde{W}$)
Let $(W, \widetilde{W}) \in \mathbb{S}^n \times \mathbb{S}^n$ be commuting, symmetric, doubly stochastic matrices whose non-consensus eigenvalues satisfy $(\lambda_i, \tilde{\lambda}_i) \in \mathcal{T}_{\mathrm{Schur}}$ for $i = 2, \dots, n$.
1. **(EXTRA lifting):** Defining $\mathbf{y}^0 := U \mathbf{x}^0$ and
   $$
   \mathbf{x}^{k+1} = \widetilde{W} \mathbf{x}^k - \alpha \mathbf{B}(\mathbf{x}^k) - U \mathbf{y}^k, \qquad \mathbf{y}^{k+1} = \mathbf{y}^k + U \mathbf{x}^{k+1}, \qquad k \ge 0, \tag{8}
   $$
   generates the exact sequence $\{\mathbf{x}^k\}_{k \ge 0}$ of (EXTRA).
2. **(ED/NIDS lifting):** Defining $\mathbf{y}^0 := U \mathbf{x}^0$ and
   $$
   \mathbf{x}^{k+1} = \widetilde{W}\bigl(\mathbf{x}^k - \alpha \mathbf{B}(\mathbf{x}^k)\bigr) - U \mathbf{y}^k, \qquad \mathbf{y}^{k+1} = \mathbf{y}^k + U \mathbf{x}^{k+1}, \qquad k \ge 0, \tag{9}
   $$
   generates the exact sequence $\{\mathbf{x}^k\}_{k \ge 0}$ of (ED/NIDS).
3. **(Exact fixed points — even when $\widetilde{W}$ is singular or indefinite):** For any $x_\star \in \mathcal{X}_\star$, set $\mathbf{x}_\star := \mathbf{1} \otimes x_\star$. Then $\mathbf{1}^\top \mathbf{B}(\mathbf{x}_\star) = 0$ and $\mathbf{1}^\top \widetilde{W} \mathbf{B}(\mathbf{x}_\star) = \mathbf{1}^\top \mathbf{B}(\mathbf{x}_\star) = 0$, so both $-\alpha \mathbf{B}(\mathbf{x}_\star)$ and $-\alpha \widetilde{W}\mathbf{B}(\mathbf{x}_\star)$ lie in $\mathbf{1}^\perp = \operatorname{range}(U)$. Because $U|_{\mathbf{1}^\perp}$ is invertible, there exist unique $\mathbf{y}_\star^{\mathrm{EX}}, \mathbf{y}_\star^{\mathrm{ED}} \in \mathbf{1}^\perp \otimes \mathcal{H}$ such that
   $$
   U \mathbf{y}_\star^{\mathrm{EX}} = -\alpha \mathbf{B}(\mathbf{x}_\star), \qquad U \mathbf{y}_\star^{\mathrm{ED}} = -\alpha \widetilde{W}\mathbf{B}(\mathbf{x}_\star), \qquad U \mathbf{x}_\star = 0. \tag{10}
   $$
   Conversely, any fixed point $(\mathbf{x}_\star, \mathbf{y}_\star)$ of (8) or (9) satisfies $U \mathbf{x}_\star = 0$ (hence $\mathbf{x}_\star = \mathbf{1} \otimes x_\star$) and $\mathbf{1}^\top \mathbf{B}(\mathbf{x}_\star) = 0$ (hence $x_\star \in \mathcal{X}_\star$).

*Proof.* For (8), at $k = 0$: $\mathbf{x}^1 = \widetilde{W}\mathbf{x}^0 - \alpha\mathbf{B}(\mathbf{x}^0) - U^2\mathbf{x}^0 = W\mathbf{x}^0 - \alpha\mathbf{B}(\mathbf{x}^0)$. For $k \ge 0$, subtracting step $k$ from step $k+1$ gives $\mathbf{x}^{k+2} - \mathbf{x}^{k+1} = \widetilde{W}(\mathbf{x}^{k+1} - \mathbf{x}^k) - \alpha(\mathbf{B}(\mathbf{x}^{k+1}) - \mathbf{B}(\mathbf{x}^k)) - U^2 \mathbf{x}^{k+1}$, and adding $\mathbf{x}^{k+1}$ using $\widetilde{W} - U^2 = W$ yields (EXTRA). The proof for (9) is identical with $\mathbf{B}$ replaced by $\widetilde{W}\mathbf{B}$. For (10), observe that neither existence nor uniqueness of $\mathbf{y}_\star \in \mathbf{1}^\perp \otimes \mathcal{H}$ requires invertibility or positive definiteness of $\widetilde{W}$: it relies solely on $\operatorname{range}(U) = \mathbf{1}^\perp$ and $\mathbf{1}^\top \widetilde{W} = \mathbf{1}^\top$. Conversely, at a fixed point of (8) or (9), $\mathbf{y}_\star = \mathbf{y}_\star + U\mathbf{x}_\star \implies \mathbf{x}_\star = \mathbf{1} \otimes x_\star$, and left-multiplying the primal fixed-point equation by $\mathbf{1}^\top$ yields $0 = -\alpha \mathbf{1}^\top \mathbf{B}(\mathbf{x}_\star)$ since $\mathbf{1}^\top U = 0$ and $\mathbf{1}^\top \widetilde{W} = \mathbf{1}^\top$. $\square$

### Error Coordinates and Modal Block Decomposition

Fix $x_\star \in \mathcal{X}_\star$, and introduce the shifted variables
$$
\Delta \mathbf{x}^k := \mathbf{x}^k - \mathbf{x}_\star, \qquad \Delta \mathbf{z}^k := U(\mathbf{y}^k - \mathbf{y}_\star), \qquad \mathbf{g}^k := \alpha\bigl(\mathbf{B}(\mathbf{x}^k) - \mathbf{B}(\mathbf{x}_\star)\bigr). \tag{11}
$$
Note that $\mathbf{y}^k - \mathbf{y}_\star \in \mathbf{1}^\perp \otimes \mathcal{H}$ for all $k \ge 0$ (since $\mathbf{y}^0 = U\mathbf{x}^0 \in \operatorname{range}(U)$ and $\mathbf{y}^{k+1} - \mathbf{y}^k = U\mathbf{x}^{k+1} \in \operatorname{range}(U)$), so $\Delta \mathbf{z}^k = U(\mathbf{y}^k - \mathbf{y}_\star)$ is a bijection on $\mathbf{1}^\perp \otimes \mathcal{H}$. Expanding in the common orthonormal eigenbasis $\{v_1, \dots, v_n\}$ of $(W, \widetilde{W})$ as $\Delta \mathbf{x}^k = \sum_{i=1}^n v_i \otimes x_i^k$, $\Delta \mathbf{z}^k = \sum_{i=2}^n v_i \otimes z_i^k$, $\mathbf{g}^k = \sum_{i=1}^n v_i \otimes g_i^k$ (with $u_i^2 := \tilde{\lambda}_i - \lambda_i > 0$ for $i \ge 2$):
- **Consensus mode ($i = 1$, $\lambda_1 = \tilde{\lambda}_1 = 1$, $u_1 = 0$):** Both (EXTRA) and (ED/NIDS) obey
  $$
  x_1^{k+1} = x_1^k - g_1^k. \tag{12}
  $$
- **Non-consensus modes ($i \in \{2, \dots, n\}$, $(\lambda_i, \tilde{\lambda}_i) \in \mathcal{T}_{\mathrm{Schur}}$, $u_i^2 = \tilde{\lambda}_i - \lambda_i \in (0, 2)$):**
  - For **(EXTRA)**:
    $$
    x_i^{k+1} = \tilde{\lambda}_i x_i^k - z_i^k - g_i^k, \qquad z_i^{k+1} = u_i^2 \tilde{\lambda}_i x_i^k + (1 - u_i^2) z_i^k - u_i^2 g_i^k. \tag{13}
    $$
  - For **(ED/NIDS)**:
    $$
    x_i^{k+1} = \tilde{\lambda}_i x_i^k - z_i^k - \tilde{\lambda}_i g_i^k, \qquad z_i^{k+1} = u_i^2 \tilde{\lambda}_i x_i^k + (1 - u_i^2) z_i^k - u_i^2 \tilde{\lambda}_i g_i^k. \tag{14}
    $$

Crucially, because $\{v_1, \dots, v_n\}$ is orthonormal, Parseval's identity transfers the node-by-node operator inequalities directly to the modal sum with **uniform scalar weight** across all modes $i = 1, \dots, n$:
$$
\sum_{i=1}^n \Bigl(2\langle g_i^k, x_i^k \rangle - \frac{2}{h}\|g_i^k\|^2\Bigr) = 2\langle \mathbf{g}^k, \Delta\mathbf{x}^k \rangle - \frac{2}{h}\|\mathbf{g}^k\|^2 = 2\alpha \sum_{j=1}^n \Bigl(\langle B_j(x_j^k) - B_j(x_\star),\, x_j^k - x_\star \rangle - \frac{1}{L}\|B_j(x_j^k) - B_j(x_\star)\|^2\Bigr) \ge 0. \tag{15}
$$
Hence, if we construct a consensus quadratic form $V_1(x_1) = \|x_1\|^2$ and, for each non-consensus mode $i \ge 2$, a $2 \times 2$ positive definite matrix $P_i \succ 0$ whose $3 \times 3$ dissipation matrix $S_i \succeq 0$ uses the **same unit scalar multiplier** on $2\langle g_i^k, x_i^k \rangle - \frac{2}{h}\|g_i^k\|^2$, then summing $i = 1, \dots, n$ yields a **global** Hilbert-space Lyapunov inequality valid for arbitrary heterogeneous local operators $B_1, \dots, B_n \in \mathcal{C}_{1/L}(\mathcal{H})$.

---

## 3. Theorem 1: Complete Exact $\mathcal{C}_{1/L}$ Step-Size Frontier of Generalized EXTRA on $\mathcal{T}_{\mathrm{Schur}}$

For any $(\lambda, \tilde{\lambda}) \in \mathcal{T}_{\mathrm{Schur}}$, define $u^2 := \tilde{\lambda} - \lambda \in (0, 2)$, $D := 2 + \lambda + \tilde{\lambda} \in (0, 4)$, $s := \sqrt{D} \in (0, 2)$, and the **phase-transition parabola**
$$
\Gamma(\lambda, \tilde{\lambda}) := (\tilde{\lambda} - \lambda)^2 + 4\lambda - 12\tilde{\lambda} + 8. \tag{16}
$$
Note that for fixed $\lambda \in [-1, 1)$, $\Gamma(\lambda, \tilde{\lambda})$ is strictly decreasing in $\tilde{\lambda} \in (\lambda, 1)$ (its partial derivative is $2(\tilde{\lambda} - \lambda - 6) < -8 < 0$), with $\Gamma(\lambda, \lambda) = 8(1 - \lambda) > 0$ and $\Gamma(\lambda, 1) = (\lambda - 1)^2 + 4\lambda - 4 = (\lambda - 1)(\lambda + 3) < 0$. Thus $\Gamma(\lambda, \tilde{\lambda}) = 0$ has a unique root in $(\lambda, 1)$:
$$
\tilde{\lambda}_{\mathrm{crit}}(\lambda) := \lambda + 6 - 2\sqrt{7 + 2\lambda} \in \Bigl(\frac{2 + \lambda}{3},\; 1\Bigr), \tag{17}
$$
where the lower bound follows from $\Gamma(\lambda, \frac{2 + \lambda}{3}) = \frac{4(1 - \lambda)^2}{9} > 0$. Define the piecewise frontier function on $\mathcal{T}_{\mathrm{Schur}}$:
$$
h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) := \begin{cases}
\dfrac{2 + \lambda + \tilde{\lambda}}{2} = \dfrac{s^2}{2}, & \text{if } \Gamma(\lambda, \tilde{\lambda}) \ge 0 \quad (\text{Regime I}), \\[10pt]
\dfrac{2(1 - \tilde{\lambda})\bigl(2s - 3 - \lambda\bigr)}{(2 - s)^2}, & \text{if } \Gamma(\lambda, \tilde{\lambda}) < 0 \quad (\text{Regime II}).
\end{cases} \tag{18}
$$

### Theorem 1 (Exact $\mathcal{C}_{1/L}$ Step-Size Frontier, Explicit Closed-Form Lyapunov Certificates, and Optimal Overshooting for Generalized EXTRA)
Let $(W, \widetilde{W}) \in \mathbb{S}^n \times \mathbb{S}^n$ be commuting, symmetric, doubly stochastic matrices with non-consensus eigenvalue pairs $(\lambda_i, \tilde{\lambda}_i) \in \mathcal{T}_{\mathrm{Schur}}$ ($i = 2, \dots, n$), and set
$$
h_{\mathcal{C}_{1/L}}(W, \widetilde{W}) := \min_{2 \le i \le n} h_{\mathcal{C}_{1/L}}(\lambda_i, \tilde{\lambda}_i) \in (0, 2). \tag{19}
$$
1. **(Global convergence sufficiency via explicit closed-form $2 \times 2$ Lyapunov certificates):** For every $0 < \alpha L < h_{\mathcal{C}_{1/L}}(W, \widetilde{W})$ and every tuple of heterogeneous operators $B_1, \dots, B_n \in \mathcal{C}_{1/L}(\mathcal{H})$ with $\mathcal{X}_\star \neq \emptyset$, there exist explicit closed-form $2 \times 2$ positive definite matrices $P_i \succ 0$ ($i = 2, \dots, n$) such that the global Lyapunov function
   $$
   V_k := \|x_1^k\|^2 + \sum_{i=2}^n \begin{pmatrix} x_i^k \\ z_i^k \end{pmatrix}^{\!\top} P_i \begin{pmatrix} x_i^k \\ z_i^k \end{pmatrix}
   $$
   satisfies the strict Fejér-type descent inequality
   $$
   V_{k} - V_{k+1} \ge \delta_0 \|\mathbf{g}^k\|^2 + \sum_{i=2}^n \bigl\|L_i(x_i^k, z_i^k, g_i^k)\bigr\|^2, \qquad \delta_0 := \frac{2}{\alpha L} - \frac{2}{h_{\mathcal{C}_{1/L}}(W, \widetilde{W})} > 0. \tag{20}
   $$
   Consequently, $\mathbf{B}(\mathbf{x}^k) \to \mathbf{B}(\mathbf{x}_\star)$ strongly, $\mathbf{x}^{k+1} - \mathbf{x}^k \to 0$ strongly, the consensus violation $\|(I - \frac{1}{n}\mathbf{1}\mathbf{1}^\top)\mathbf{x}^k\| \to 0$ strongly, the ergodic squared residual decays as $O(1/k)$, and $\{\mathbf{x}^k\}$ converges weakly to $\mathbf{1} \otimes x_\star$ for some $x_\star \in \mathcal{X}_\star$ (strongly whenever $\dim \mathcal{H} < \infty$).
2. **(Exact $100\%$ sharpness on $\mathcal{C}_{1/L}(\mathcal{H})$ — Regime I & Regime II):**
   - If the minimum in (19) is attained at a mode $(\lambda_i, \tilde{\lambda}_i)$ in **Regime I** ($\Gamma(\lambda_i, \tilde{\lambda}_i) \ge 0$), then for $\dim \mathcal{H} \ge 1$ the homogeneous 1D quadratic $f_j(x) = \frac{L}{2}\|x\|^2$ ($B_j = L I \in \nabla \mathcal{F}_{L, L} \subset \mathcal{C}_{1/L}$), started from $\mathbf{x}^0 = v_i \otimes e_1$ with the prescribed EXTRA initialization $\mathbf{x}^1 = W\mathbf{x}^0 - \alpha \mathbf{B}(\mathbf{x}^0)$, converges exponentially to a non-decaying period-2 oscillation of strictly positive amplitude at $\alpha L = h_{\mathcal{C}_{1/L}}(W, \widetilde{W})$ and diverges exponentially ($\|\mathbf{x}^k\| = \Theta(|z_1|^k) \to \infty$ with $z_1 < -1$) for every $\alpha L > h_{\mathcal{C}_{1/L}}(W, \widetilde{W})$.
   - If the minimum in (19) is attained at a mode $(\lambda_i, \tilde{\lambda}_i)$ in **Regime II** ($\Gamma(\lambda_i, \tilde{\lambda}_i) < 0$), then for **Hilbert-space dimension $\dim \mathcal{H} \ge 2$**:
     - at $\alpha L = h_{\mathcal{C}_{1/L}}(W, \widetilde{W})$, there exists an explicit homogeneous 2D linear $\frac{1}{L}$-cocoercive rotated operator $B_\star(x) = L \cos(\phi_\star) R(\phi_\star) x \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ (with $\sin\phi_\star \neq 0$, where $R(\phi)$ is counterclockwise rotation by $\phi$) whose closed-loop modal polynomial has a simple unit-circle root $z_\star$ ($|z_\star| = 1$) and second root strictly inside $|z| < 1$, so the prescribed EXTRA trajectory converges exponentially to a persistent non-decaying unit-circle orbit (and $B_\star$ itself diverges exponentially on a right-neighborhood $h \in (h_{\mathcal{C}_{1/L}}, h_{\mathcal{C}_{1/L}} + \delta)$);
     - for **every** $h = \alpha L > h_{\mathcal{C}_{1/L}}(W, \widetilde{W})$, there exists a ($h$-dependent) homogeneous 2D linear strictly $\frac{1}{L}$-cocoercive rotated operator $B_{\varepsilon, h} \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ whose prescribed EXTRA trajectory diverges exponentially ($\|\mathbf{x}^k\| = \Theta(r^k) \to \infty$ with $r = 1 + \varepsilon > 1$).
3. **(Exact continuity, strict sub-period-2 gap, and optimal overshooting):** On $\mathcal{T}_{\mathrm{Schur}}$, $h_{\mathcal{C}_{1/L}}$ is $C^1$-continuous across $\Gamma = 0$, satisfies $0 < h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) < \frac{2 + \lambda + \tilde{\lambda}}{2}$ strictly throughout Regime II, and vanishes as $\tilde{\lambda} \to 1^-$. For the affine family $\widetilde{W}_\theta = \theta I + (1 - \theta)W$, the maximal $\mathcal{C}_{1/L}$ step size over $\theta \in (0, 1)$ is attained strictly inside Regime II ($\theta_\star(\underline{\lambda}) > \frac{\tilde{\lambda}_{\mathrm{crit}}(\underline{\lambda}) - \underline{\lambda}}{1 - \underline{\lambda}} > \frac{2}{3} > \frac{1}{2}$). At the bipartite limit $\underline{\lambda} = -1$, the unique maximizer is
   $$
   s_\star(-1) = 3 - \sqrt{3}, \qquad \tilde{\lambda}_\star(-1) = 11 - 6\sqrt{3}, \qquad \theta_\star(-1) = 6 - 3\sqrt{3} \approx 0.803848,
   $$
   yielding $h_{\mathcal{C}_{1/L}}^\star(-1) = 12\sqrt{3} - 20 \approx 0.784610$, a **+56.92%** increase over Li–Yan's canonical $\theta = \frac{1}{2}$ limit $\frac{1}{2}$ (and infinite gain over Shi et al.'s $0$).

#### Proof of Theorem 1

For each mode $i \ge 2$, write $(\lambda, \tilde{\lambda}) = (\lambda_i, \tilde{\lambda}_i)$, $u^2 = \tilde{\lambda} - \lambda \in (0, 2)$, and let
$$
A = \begin{pmatrix} \tilde{\lambda} & -1 \\ u^2 \tilde{\lambda} & 1 - u^2 \end{pmatrix}, \qquad B = \begin{pmatrix} -1 \\ -u^2 \end{pmatrix}.
$$
Given $P = \begin{pmatrix} p & q \\ q & r \end{pmatrix} \succ 0$ and a target step-size bound $h_0 > 0$, define the $3 \times 3$ symmetric dissipation matrix in coordinates $(x_i^k, z_i^k, g_i^k)$:
$$
S(P, h_0) := \begin{pmatrix} p & q & -1 \\ q & r & 0 \\ -1 & 0 & 2/h_0 \end{pmatrix} - \begin{pmatrix} A & B \end{pmatrix}^{\!\top} P \begin{pmatrix} A & B \end{pmatrix}. \tag{21}
$$
If $P \succ 0$ and $S(P, h_0) \succeq 0$, then for any $0 < h < h_0$,
$$
(s_i^k)^\top P s_i^k - (s_i^{k+1})^\top P s_i^{k+1} - \Bigl(2\langle g_i^k, x_i^k \rangle - \frac{2}{h}\|g_i^k\|^2\Bigr) = \begin{pmatrix} x_i^k \\ z_i^k \\ g_i^k \end{pmatrix}^{\!\top} S(P, h_0) \begin{pmatrix} x_i^k \\ z_i^k \\ g_i^k \end{pmatrix} + \Bigl(\frac{2}{h} - \frac{2}{h_0}\Bigr)\|g_i^k\|^2. \tag{22}
$$
For the consensus mode $i = 1$, (12) gives directly
$$
\|x_1^k\|^2 - \|x_1^{k+1}\|^2 - \Bigl(2\langle g_1^k, x_1^k \rangle - \frac{2}{h}\|g_1^k\|^2\Bigr) = \Bigl(\frac{2}{h} - 1\Bigr)\|g_1^k\|^2 \ge \Bigl(\frac{2}{h} - \frac{2}{h_{\mathcal{C}_{1/L}}}\Bigr)\|g_1^k\|^2,
$$
since $h_{\mathcal{C}_{1/L}}(W, \widetilde{W}) < 2$ (as $\frac{2+\lambda+\tilde{\lambda}}{2} < 2$ on $\mathcal{T}_{\mathrm{Schur}}$). We now construct $P \succ 0$ with $S(P, h_{\mathcal{C}_{1/L}}) \succeq 0$ explicitly in both regimes.

**Case 1 (Regime I: $\Gamma(\lambda, \tilde{\lambda}) \ge 0$, $h_0 = \frac{D}{2} = 1 + \frac{\lambda + \tilde{\lambda}}{2}$).**
Set
$$
q_{\mathrm{I}} := -\frac{2(1 - \tilde{\lambda})}{D}, \qquad r_{\mathrm{I}} := \frac{1 - 2 q_{\mathrm{I}}}{u^2} = \frac{6 + \lambda - 3\tilde{\lambda}}{u^2 D}, \qquad p_{\mathrm{I}} := 1 - \frac{u^2(1 + q_{\mathrm{I}})}{2} = \frac{4 + 2\lambda + 2\tilde{\lambda} - u^2(\lambda + 3\tilde{\lambda})}{2D}. \tag{23}
$$
We verify $P_{\mathrm{I}} \succ 0$ on all of $\mathcal{T}_{\mathrm{Schur}}$ (in fact even without $\Gamma \ge 0$):
- Clearly $r_{\mathrm{I}} > 0$ since $6 + \lambda - 3\tilde{\lambda} > 6 - 1 - 3 = 2 > 0$, $u^2 > 0$, and $D > 0$.
- Moreover, $q_{\mathrm{I}} = -\frac{2(1-\tilde{\lambda})}{D} < 0$, so $1 - 2 q_{\mathrm{I}} > 1 > 0$. Substituting $p_{\mathrm{I}} = 1 - \frac{u^2(1 + q_{\mathrm{I}})}{2}$ and $r_{\mathrm{I}} = \frac{1 - 2 q_{\mathrm{I}}}{u^2}$ directly into $\det(P_{\mathrm{I}}) = p_{\mathrm{I}} r_{\mathrm{I}} - q_{\mathrm{I}}^2$ yields
  $$
  \det(P_{\mathrm{I}}) = \frac{(1 - 2 q_{\mathrm{I}})\bigl(2 - u^2 - u^2 q_{\mathrm{I}}\bigr) - 2 u^2 q_{\mathrm{I}}^2}{2 u^2} = \frac{(2 - u^2)(1 - 2 q_{\mathrm{I}}) - u^2 q_{\mathrm{I}}}{2 u^2} > 0, \tag{24}
  $$
  because $2 - u^2 = 2 - (\tilde{\lambda} - \lambda) > 0$, $1 - 2 q_{\mathrm{I}} > 0$, and $-u^2 q_{\mathrm{I}} > 0$. Hence $\det(P_{\mathrm{I}}) > 0$ and $p_{\mathrm{I}} = (\det(P_{\mathrm{I}}) + q_{\mathrm{I}}^2)/r_{\mathrm{I}} > 0$ identically across **all** of $\mathcal{T}_{\mathrm{Schur}}$.

Now evaluate $S_{\mathrm{I}} := S(P_{\mathrm{I}}, \frac{D}{2})$. First, the period-2 vector $v_0 := (1,\, \frac{u^2}{2},\, \frac{D}{2})^\top$ satisfies $A(1, \frac{u^2}{2})^\top + B\frac{D}{2} = -(1, \frac{u^2}{2})^\top$ and
$$
B^\top P_{\mathrm{I}} \begin{pmatrix} 1 \\ u^2/2 \end{pmatrix} = -\Bigl(p_{\mathrm{I}} + \frac{3}{2} u^2 q_{\mathrm{I}} + \frac{1}{2} u^4 r_{\mathrm{I}}\Bigr) = -1,
\qquad
\begin{pmatrix} -1 & 2 - u^2 \end{pmatrix} P_{\mathrm{I}} \begin{pmatrix} 1 \\ u^2/2 \end{pmatrix} = 0,
$$
which directly implies $S_{\mathrm{I}} v_0 = 0$ (exact nullspace!). Because $S_{\mathrm{I}} v_0 = 0$ with $v_{0,0} = 1 \neq 0$, $S_{\mathrm{I}} \succeq 0$ holds if and only if the trailing $2 \times 2$ principal submatrix $S_{\mathrm{I}}[1{:}2, 1{:}2]$ is positive semidefinite! A direct rational calculation yields
$$
(S_{\mathrm{I}})_{22} = \frac{4}{D} - \bigl(p_{\mathrm{I}} + 2 u^2 q_{\mathrm{I}} + u^4 r_{\mathrm{I}}\bigr) = \frac{4}{D} - 1 - \frac{u^2(1 - q_{\mathrm{I}})}{2} = \frac{\Gamma(\lambda, \tilde{\lambda}) + u^4}{4 D} > 0, \tag{25}
$$
and the trailing $2 \times 2$ determinant equals identically
$$
(S_{\mathrm{I}})_{11}(S_{\mathrm{I}})_{22} - (S_{\mathrm{I}})_{12}^2 = \frac{\Gamma(\lambda, \tilde{\lambda})}{D^2} \ge 0. \tag{26}
$$
Therefore $S_{\mathrm{I}} \succeq 0$ for every $(\lambda, \tilde{\lambda}) \in \mathcal{T}_{\mathrm{Schur}}$ with $\Gamma(\lambda, \tilde{\lambda}) \ge 0$.

**Case 2 (Regime II: $\Gamma(\lambda, \tilde{\lambda}) < 0$, $h_0 = h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) = \frac{2(1-\tilde{\lambda})(2s - 3 - \lambda)}{(2-s)^2}$).**
First verify that $0 < h_0 < \frac{D}{2} = \frac{s^2}{2} < 2\tilde{\lambda}$ whenever $\Gamma(\lambda, \tilde{\lambda}) < 0$:
- Writing $\tilde{\lambda} = s^2 - 2 - \lambda$ gives $1 - \tilde{\lambda} = 3 + \lambda - s^2 > 0$. Set $X := s(2 - s) > 0$ and $w := 2s - 3 - \lambda$, so $1 - \tilde{\lambda} = X - w$ and $X - 2w = 2s - s^2 - (4s - 6 - 2\lambda) = (4 + \lambda - \tilde{\lambda}) - 2s$. Consequently,
  $$
  \frac{s^2}{2} - h_0 = \frac{X^2 - 4(X - w) w}{2(2 - s)^2} = \frac{(X - 2w)^2}{2(2 - s)^2} = \frac{\bigl(4 + \lambda - \tilde{\lambda} - 2s\bigr)^2}{2(2 - s)^2}. \tag{27}
  $$
  Now observe the exact identity $(4 + \lambda - \tilde{\lambda})^2 - 4 s^2 = (4 + \lambda - \tilde{\lambda})^2 - 4(2 + \lambda + \tilde{\lambda}) = \Gamma(\lambda, \tilde{\lambda})$. Since $4 + \lambda - \tilde{\lambda} > 4 - 1 - 1 = 2 > 0$, the Regime II condition $\Gamma(\lambda, \tilde{\lambda}) < 0$ is equivalent to $4 + \lambda - \tilde{\lambda} < 2s$, i.e., $X - 2w < 0$. This immediately forces $2w > X > 0$ (hence $w = 2s - 3 - \lambda > 0$ and $h_0 > 0$) and $\frac{s^2}{2} - h_0 > 0$ strictly! Moreover, at $\Gamma = 0$ we have $X - 2w = 0$, so $\frac{s^2}{2} - h_0$ has a double zero along $\Gamma = 0$, proving $C^1$-continuity across the phase boundary. Finally, by (17), $\Gamma < 0 \implies \tilde{\lambda} > \frac{2 + \lambda}{3} \ge \frac{1}{3} > 0$, whence $2\tilde{\lambda} - \frac{D}{2} = \frac{3\tilde{\lambda} - \lambda - 2}{2} > 0$ and therefore $0 < h_0 < \frac{D}{2} < 2\tilde{\lambda}$.

Now define $u_{\mathrm{inv}} := \frac{1}{h_0} > \frac{2}{D} > \frac{1}{2\tilde{\lambda}} > 0$. Consider the frequency-domain quadratic
$$
F_u(c) := (1 - c)(2c - \lambda - \tilde{\lambda}) + u\Bigl(4\tilde{\lambda} c^2 - 2(1+\lambda)(1+\tilde{\lambda}) c + (1-\tilde{\lambda})^2 + (1+\lambda)^2\Bigr) = A(u) c^2 + B(u) c + C(u),
$$
whose discriminant $\Delta(u) := B(u)^2 - 4 A(u) C(u) = Q_2 u^2 + Q_1 u + Q_0$ has coefficients
$$
Q_2 = 4(1 - \tilde{\lambda})^2\bigl((1 + \lambda)^2 - 4\tilde{\lambda}\bigr), \qquad
Q_1 = 4(1 - \tilde{\lambda})\bigl(2 + \lambda - 5\tilde{\lambda} + \lambda^2 + \lambda\tilde{\lambda}\bigr), \qquad
Q_0 = (2 - \lambda - \tilde{\lambda})^2,
$$
and exact factored discriminant
$$
Q_1^2 - 4 Q_2 Q_0 = 64\, u^4 (1 - \tilde{\lambda})^2 (2 + \lambda + \tilde{\lambda}) = \bigl(8 u^2 (1 - \tilde{\lambda}) s\bigr)^2. \tag{28}
$$
A direct substitution confirms $\Delta(u_{\mathrm{inv}}) = 0$ (since $4\tilde{\lambda} - (1+\lambda)^2 = (2s)^2 - (3+\lambda)^2 = (2s - 3 - \lambda)(2s + 3 + \lambda) > 0$, making $u_{\mathrm{inv}}$ the unique positive root of $\Delta(u) = 0$). Furthermore, $A(u_{\mathrm{inv}}) = 4\tilde{\lambda} u_{\mathrm{inv}} - 2 > 0$, while at $u = \frac{2}{D}$ the endpoint derivatives simplify identically to
$$
F'_{2/D}(-1) = \frac{\Gamma(\lambda, \tilde{\lambda})}{D} < 0, \qquad
F'_{2/D}(1) = \frac{2 u^4 - \Gamma(\lambda, \tilde{\lambda})}{D} > 0,
$$
and for $u_{\mathrm{inv}} > \frac{2}{D}$ we have $\frac{\partial F'_u(-1)}{\partial u} = -2\bigl((1+\lambda)(1+\tilde{\lambda}) + 4\tilde{\lambda}\bigr) < 0$ and $\frac{\partial F'_u(1)}{\partial u} = 2\bigl((3\tilde{\lambda} - \lambda - 2) + (1 - \lambda\tilde{\lambda})\bigr) > 0$, whence $F'_{u_{\mathrm{inv}}}(-1) < 0 < F'_{u_{\mathrm{inv}}}(1)$. Consequently, the unique double root $c_\star := -\frac{B(u_{\mathrm{inv}})}{2 A(u_{\mathrm{inv}})}$ of $F_{u_{\mathrm{inv}}}(c) = 0$ lies strictly in $(-1, 1)$ (with $F_{u_{\mathrm{inv}}}(-1) = D^2(u_{\mathrm{inv}} - \frac{2}{D}) > 0$ and $F_{u_{\mathrm{inv}}}(1) = u_{\mathrm{inv}} u^4 > 0$).

Set the explicit closed-form quantities in $\mathbb{Q}(s)$:
$$
\alpha_B := 1 + 2(1 - \tilde{\lambda}) u_{\mathrm{inv}} > 0, \qquad
S_{22} := 2\tilde{\lambda} u_{\mathrm{inv}} - 1 > 0, \tag{29}
$$
and define the $2 \times 2$ symmetric matrix $P_{\mathrm{II}} = \begin{pmatrix} p_{\mathrm{II}} & q_{\mathrm{II}} \\ q_{\mathrm{II}} & r_{\mathrm{II}} \end{pmatrix}$ directly by
$$
p_{\mathrm{II}} := 2\tilde{\lambda} - 1 + 2\tilde{\lambda}(1 - \tilde{\lambda}) u_{\mathrm{inv}}, \qquad
q_{\mathrm{II}} := \frac{(2 + \lambda - 3\tilde{\lambda}) + 2(1 - \tilde{\lambda})(1 + \lambda - 2\tilde{\lambda}) u_{\mathrm{inv}}}{2 u^2}, \qquad
r_{\mathrm{II}} := \frac{\alpha_B}{u^2}. \tag{30}
$$
We verify every entry of $S_{\mathrm{II}} := S(P_{\mathrm{II}}, h_0)$ and $\det(P_{\mathrm{II}})$ directly by elementary algebra:
1. $p_{\mathrm{II}} = \tilde{\lambda}^2 \alpha_B + (1 - \tilde{\lambda})^2 S_{22} > 0$ as a sum of two strictly positive terms.
2. Since $(1 - u^2)\alpha_B - p_{\mathrm{II}} = 2 u^2 q_{\mathrm{II}}$ and $u^2 r_{\mathrm{II}} = \alpha_B$, we have $B^\top P_{\mathrm{II}} B = p_{\mathrm{II}} + 2 u^2 q_{\mathrm{II}} + u^4 r_{\mathrm{II}} = \alpha_B$, giving $(S_{\mathrm{II}})_{22} = 2 u_{\mathrm{inv}} - \alpha_B = S_{22} > 0$.
3. Because the columns of $A$ satisfy $A_0 = -\tilde{\lambda} B$ and $A_1 = B + e_2$ (where $e_2 = (0, 1)^\top$):
   - $(S_{\mathrm{II}})_{02} = -1 - A_0^\top P_{\mathrm{II}} B = -1 + \tilde{\lambda} \alpha_B = (1 - \tilde{\lambda}) S_{22}$ and $(S_{\mathrm{II}})_{00} = p_{\mathrm{II}} - \tilde{\lambda}^2 \alpha_B = (1 - \tilde{\lambda})^2 S_{22}$;
   - $A_1^\top P_{\mathrm{II}} B = \alpha_B + e_2^\top P_{\mathrm{II}} B = \alpha_B - (q_{\mathrm{II}} + u^2 r_{\mathrm{II}}) = -q_{\mathrm{II}}$, whence $(S_{\mathrm{II}})_{12} = q_{\mathrm{II}}$, $(S_{\mathrm{II}})_{01} = q_{\mathrm{II}} + \tilde{\lambda} B^\top P_{\mathrm{II}} A_1 = (1 - \tilde{\lambda}) q_{\mathrm{II}}$, and $(S_{\mathrm{II}})_{11} = r_{\mathrm{II}} - (B + e_2)^\top P_{\mathrm{II}} (B + e_2) = \alpha_B + 2 q_{\mathrm{II}}$.
4. Direct polynomial expansion in $(\lambda, \tilde{\lambda}, u_{\mathrm{inv}})$ yields the **exact algebraic identities**
   $$
   4 u^4 \bigl((S_{\mathrm{II}})_{11} S_{22} - q_{\mathrm{II}}^2\bigr) = -\Delta(u_{\mathrm{inv}}), \qquad
   4 u^2 \bigl(u^2 \det(P_{\mathrm{II}}) - 1\bigr) = -\Delta(u_{\mathrm{inv}}). \tag{31}
   $$
   Evaluating (31) at $u_{\mathrm{inv}} = 1/h_0$, where $\Delta(u_{\mathrm{inv}}) = 0$, gives **simultaneously**:
   - $(S_{\mathrm{II}})_{11} = q_{\mathrm{II}}^2 / S_{22}$, so $S(P_{\mathrm{II}}, h_0)$ has **exact rank 1** and is positive semidefinite:
     $$
     S(P_{\mathrm{II}}, h_0) = \frac{1}{S_{22}} \begin{pmatrix} (1 - \tilde{\lambda}) S_{22} \\ q_{\mathrm{II}} \\ S_{22} \end{pmatrix} \begin{pmatrix} (1 - \tilde{\lambda}) S_{22} & q_{\mathrm{II}} & S_{22} \end{pmatrix} \succeq 0; \tag{32}
     $$
   - $\det(P_{\mathrm{II}}) = \frac{1}{u^2} = \frac{1}{\tilde{\lambda} - \lambda} > 0$, which together with $p_{\mathrm{II}} > 0$ proves $P_{\mathrm{II}} \succ 0$.

**Global Convergence from (20):** Summing (22) over $i = 1, \dots, n$ and using (15) yields (20) for any $0 < h < h_{\mathcal{C}_{1/L}}(W, \widetilde{W})$. Thus $\{V_k\}$ is nonincreasing and bounded below by $0$, so $\sum_{k=0}^\infty \|\mathbf{g}^k\|^2 < \infty$ (hence $\mathbf{g}^k \to 0$ strongly and $\min_{0 \le t < k} \|\mathbf{g}^t\|^2 = O(1/k)$), and $\{(\Delta\mathbf{x}^k, \Delta\mathbf{z}^k)\}$ is bounded. Since the open-loop matrix $A_i$ for each mode $i \ge 2$ is Schur stable ($\det(zI - A_i) = z^2 - (1 + \lambda_i)z + \tilde{\lambda}_i$ has $p(1) = u_i^2 > 0$, $p(-1) = D_i > 0$, $|\tilde{\lambda}_i| < 1$), the forcing $\mathbf{g}^k \to 0$ drives $(x_i^k, z_i^k) \to (0, 0)$ strongly for every $i \ge 2$, proving strong consensus $\|(I - \frac{1}{n}\mathbf{1}\mathbf{1}^\top)\mathbf{x}^k\| \to 0$ and $\mathbf{x}^{k+1} - \mathbf{x}^k \to 0$ strongly. Weak convergence of $\mathbf{x}^k \rightharpoonup \mathbf{1} \otimes x_\star$ then follows by Opial's lemma: every weak cluster point $\mathbf{1} \otimes \bar{x}$ of $\{\mathbf{x}^k\}$ satisfies $\mathbf{B}(\mathbf{1} \otimes \bar{x}) = \mathbf{B}(\mathbf{x}_\star)$ by weak-strong closedness of the maximally monotone operator $\mathbf{B}$ (since $\mathbf{B}(\mathbf{x}^k) \to \mathbf{B}(\mathbf{x}_\star)$ strongly), hence $\bar{x} \in \mathcal{X}_\star$; and because $V_k(\mathbf{x}_\star)$ has a finite limit for every $x_\star \in \mathcal{X}_\star$ and $(x_i^k, z_i^k) \to 0$ ($i \ge 2$), $\|x_1^k - \sqrt{n} x_\star\|^2$ has a finite limit for every $x_\star \in \mathcal{X}_\star$, forcing a unique weak cluster point.

**Sharpness under Prescribed EXTRA Initialization (Part 2):**
For any homogeneous linear operator $B_j(x) = b x$ ($b \in \mathbb{R}$ on $\mathbb{R}$, or $b \in \mathbb{C}$ on $\mathbb{R}^2 \cong \mathbb{C}$), starting from $\mathbf{x}^0 = v_i \otimes x^0$ ($x^0 \neq 0$) on the minimizing eigenmode $(\lambda, \tilde{\lambda}) = (\lambda_i, \tilde{\lambda}_i) \in \mathcal{T}_{\mathrm{Schur}}$ with the prescribed EXTRA first step $x^1 = \lambda x^0 - \alpha b x^0 = m x^0$, where
$$
\gamma := \frac{h b}{L}, \qquad m := \lambda - \gamma,
$$
yields the scalar modal recurrence $x^{k+2} - (1 + \lambda - \gamma) x^{k+1} + (\tilde{\lambda} - \gamma) x^k = 0$ with characteristic polynomial $p(z) := z^2 - (1 + \lambda - \gamma) z + (\tilde{\lambda} - \gamma)$. Crucially, evaluating $p(z)$ at the initialization multiplier $z = m$ gives the universal identity
$$
p(m) = (\lambda - \gamma)^2 - (1 + \lambda - \gamma)(\lambda - \gamma) + (\tilde{\lambda} - \gamma) = \tilde{\lambda} - \lambda = u^2 > 0, \tag{33a}
$$
completely independent of $\gamma$! Consequently, whenever $p(z) = (z - z_1)(z - z_2)$ has distinct roots $z_1 \neq z_2$, the unique solution matching $(x^0, x^1) = (x^0, m x^0)$ is $x^k = c_1 z_1^k + c_2 z_2^k$ with
$$
c_1 = \frac{m - z_2}{z_1 - z_2} x^0 \neq 0, \qquad c_2 = \frac{z_1 - m}{z_1 - z_2} x^0 \neq 0,
$$
because $(m - z_1)(m - z_2) = p(m) = \tilde{\lambda} - \lambda > 0$ forces **strictly nonzero projection onto both roots** (note that pure single-root trajectories $x^k = z_1^k x^0$ cannot occur under the prescribed initialization $\mathbf{x}^1 = W\mathbf{x}^0 - \alpha \mathbf{B}(\mathbf{x}^0)$; e.g., at $(\lambda, \tilde{\lambda}) = (-1, 0), h = \frac{1}{2}, b = L, x^0 = 1$, one has $x^1 = -\frac{3}{2}$ and $x^k = \frac{4}{3}(-1)^k - \frac{1}{3}(\frac{1}{2})^k$).
- *Regime I ($\Gamma \ge 0$, $\dim \mathcal{H} \ge 1$):* Take $B_j(x) = L x$ ($f_j(x) = \frac{L}{2}\|x\|^2$, so $\gamma = h$ and $m = \lambda - h$).
  - At $h = \frac{D}{2} = \frac{2 + \lambda + \tilde{\lambda}}{2}$, $p(z) = (z + 1)(z - z_2)$ with $z_1 = -1$ and $z_2 = \frac{2 + \lambda - \tilde{\lambda}}{2} \in (0, 1)$ (distinct since $u^2 \in (0, 2)$). By (33a), $c_1 = \frac{4}{4 + \lambda - \tilde{\lambda}} x^0 \neq 0$ and $c_2 = -\frac{\tilde{\lambda} - \lambda}{4 + \lambda - \tilde{\lambda}} x^0 \neq 0$, so $x^k = c_1(-1)^k + c_2 z_2^k$ approaches a non-decaying period-2 oscillation of strictly positive amplitude $|c_1| > 0$.
  - For every $h > \frac{D}{2}$, $p(-1) = 2 + \lambda + \tilde{\lambda} - 2h < 0$ separates two distinct real roots $z_1 < -1 < z_2$. Moreover, $z_1 + z_2 = 1 + \lambda - h < 1 + \lambda - \frac{2 + \lambda + \tilde{\lambda}}{2} = -\frac{\tilde{\lambda} - \lambda}{2} < 0$, which forces $|z_2| < |z_1|$. Since $c_1 \neq 0$ by (33a), $|x^k| = |c_1|\,|z_1|^k\bigl(1 + O(|z_2/z_1|^k)\bigr) \to \infty$ exponentially.
- *Regime II ($\Gamma < 0$, $\dim \mathcal{H} \ge 2$):* On $\mathbb{R}^2 \cong \mathbb{C}$, any nonzero complex scalar $b = r e^{i\phi}$ defines $B(x) := r R(\phi) x \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ if and only if $\langle B x, x \rangle \ge \frac{1}{L}\|B x\|^2$, i.e., $\operatorname{Re}(b) \ge \frac{1}{L}|b|^2 \iff \operatorname{Re}(1/b) \ge \frac{1}{L}$. At the minimizing mode $(\lambda, \tilde{\lambda})$ with interior double-root frequency $z_\star = e^{i\omega_\star} = c_\star + i\sqrt{1 - c_\star^2}$ ($c_\star \in (-1, 1)$), the Schur-stable transfer function $H(z) = \frac{z - 1}{z^2 - (1+\lambda)z + \tilde{\lambda}}$ is holomorphic on $\{|z| \ge 1\}$ and satisfies $\operatorname{Re}(H(z_\star)) = -\frac{1}{h_0} < 0$ with $\operatorname{Im}(H(z_\star)) \neq 0$.
  - At $h = h_0$, set $b_\star := -\frac{L}{h_0 H(z_\star)} \in \mathbb{C}$ (so $\operatorname{Re}(1/b_\star) = \frac{1}{L}$, $B_\star \in \mathcal{C}_{1/L}(\mathbb{R}^2)$, and $\gamma_\star = \frac{h_0 b_\star}{L} = -\frac{1}{H(z_\star)}$). Then $p(z) = D_0(z)(1 + \gamma_\star H(z))$ has root $z_1 = z_\star$ on $|z| = 1$. Because $\operatorname{Re} H(z)$ is harmonic on $\{|z| \ge 1\} \cup \{\infty\}$ with $\operatorname{Re} H(\infty) = 0 > -\frac{1}{h_0}$ and attains its global minimum $-\frac{1}{h_0}$ on $\{|z| \ge 1\}$ only at $z_\star$ and $\bar{z}_\star$, we have $\operatorname{Re} H(z) > -\frac{1}{h_0}$ for every $|z| > 1$, while $H(\bar{z}_\star) = \overline{H(z_\star)} \neq H(z_\star)$ (as $\operatorname{Im} H(z_\star) \neq 0$). Furthermore, stationarity $\operatorname{Im}(z_\star H'(z_\star)) = 0$ and the Hopf boundary-point lemma $\operatorname{Re}(z_\star H'(z_\star)) > 0$ give $\beta := z_\star H'(z_\star) \in (0, \infty)$, so $p'(z_\star) = D_0(z_\star) \gamma_\star H'(z_\star) \neq 0$ (making $z_\star$ a simple root, and proving that the root branch $z(h)$ for fixed $B_\star$ crosses strictly outside $|z| = 1$ with positive radial speed $\left.\frac{d}{dh}\ln|z(h)|\right|_{h=h_0} = \frac{1}{h_0^2 \beta} > 0$). Hence the second root $z_2$ necessarily satisfies $|z_2| < 1$ (so $z_2 \neq z_\star$). By (33a), $c_1 \neq 0$, and the prescribed EXTRA trajectory $x^k = c_1 z_\star^k + c_2 z_2^k$ converges exponentially to the non-decaying unit-circle orbit $c_1 z_\star^k$.
  - For **every** $h > h_0$ (unconditionally, with $h$-dependent operator $B_{\varepsilon, h}$), since $\operatorname{Re}(H(z_\star)) = -\frac{1}{h_0} < -\frac{1}{h}$ and the second root $z_2(r)$ of $1 - \frac{H(z)}{H(r z_\star)} = 0$ depends continuously on $r$ with $|z_2(1)| < 1$, we can choose $r = 1 + \varepsilon > 1$ sufficiently close to $1$ so that **both** $\operatorname{Re}(H(r z_\star)) < -\frac{1}{h} < 0$ and $|z_2(r)| < 1 < r$. Choosing the ($h$-dependent) homogeneous operator $B_j \equiv B_{\varepsilon, h}$ defined by
    $$
    b_{\varepsilon, h} := -\frac{L}{h H(r z_\star)} \in \mathbb{C} \tag{33b}
    $$
    satisfies $\operatorname{Re}(1/b_{\varepsilon, h}) = -\frac{h}{L}\operatorname{Re}(H(r z_\star)) > \frac{1}{L}$ (hence $B_{\varepsilon, h} \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ strictly) and yields distinct roots $z_1 = r z_\star$ ($|z_1| = r > 1$) and $z_2(r)$ ($|z_2(r)| < 1$). By (33a), $c_1 = \frac{m - z_2(r)}{r z_\star - z_2(r)} x^0 \neq 0$, so the prescribed EXTRA trajectory diverges exponentially as $\|\mathbf{x}^k\| = |c_1|\, r^k\bigl(1 + O((|z_2(r)|/r)^k)\bigr) \to \infty$.

**Optimal Overshooting at $\underline{\lambda} = -1$ (Part 3):** Writing $\tilde{\lambda} = s^2 - 2 - \lambda$ in (18) gives $h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) = \frac{2(3 + \lambda - s^2)(2s - 3 - \lambda)}{(2 - s)^2}$. At $\lambda = -1$, $h(s) = \frac{4(2 - s^2)(s - 1)}{(2 - s)^2}$ has derivative
$$
h'(s) = \frac{4 s (s^2 - 6s + 6)}{(2 - s)^3},
$$
whose unique root in $(1, \sqrt{2})$ is $s_\star(-1) = 3 - \sqrt{3}$ (with $h'(s) > 0$ on $(1, 3-\sqrt{3})$ and $h'(s) < 0$ on $(3-\sqrt{3}, \sqrt{2})$). Substituting $s_\star = 3 - \sqrt{3}$ yields $\tilde{\lambda}_\star = (3-\sqrt{3})^2 - 1 = 11 - 6\sqrt{3}$, $\theta_\star = \frac{\tilde{\lambda}_\star + 1}{2} = 6 - 3\sqrt{3}$, and $h(s_\star) = 12\sqrt{3} - 20$. $\square$

---

## 4. Theorem 2: Exact Popov Functional Lyapunov & Strict $\nabla\mathcal{F}_{0, L}$-vs-$\mathcal{C}_{1/L}$ Separation

We now restrict to smooth convex gradients $B_j = \nabla f_j \in \nabla \mathcal{F}_{0, L}(\mathcal{H})$ and incorporate the **Bregman divergence**
$$
D_{\mathbf{F}}(\mathbf{x}, \mathbf{x}_\star) := \sum_{j=1}^n \bigl(f_j(x_j) - f_j(x_\star) - \langle \nabla f_j(x_\star),\, x_j - x_\star \rangle\bigr) \ge \frac{1}{2L}\|\nabla \mathbf{F}(\mathbf{x}) - \nabla \mathbf{F}(\mathbf{x}_\star)\|^2 = \frac{1}{2\alpha h}\|\mathbf{g}\|^2. \tag{34}
$$
By (4), every step $k \ge 1$ satisfies the **Popov descent inequality**
$$
\alpha\bigl(D_{\mathbf{F}}(\mathbf{x}^k, \mathbf{x}_\star) - D_{\mathbf{F}}(\mathbf{x}^{k-1}, \mathbf{x}_\star)\bigr) \le \langle \mathbf{g}^k,\, \Delta\mathbf{x}^k - \Delta\mathbf{x}^{k-1} \rangle - \frac{1}{2h}\|\mathbf{g}^k - \mathbf{g}^{k-1}\|^2. \tag{35}
$$
Because $\mathbf{F}$ is a sum over nodes, multiplying (35) by a **single scalar Popov weight** $\eta \ge 0$ decomposes orthogonally across all modes $i = 1, \dots, n$:
$$
\alpha \eta\bigl(D_{\mathbf{F}}(\mathbf{x}^k, \mathbf{x}_\star) - D_{\mathbf{F}}(\mathbf{x}^{k-1}, \mathbf{x}_\star)\bigr) \le \sum_{i=1}^n \eta \Bigl(\langle g_i^k,\, x_i^k - x_i^{k-1} \rangle - \frac{1}{2h}\|g_i^k - g_i^{k-1}\|^2\Bigr). \tag{36}
$$
In 2-step state coordinates $\mathbf{s}_i^k := (x_i^k, x_i^{k-1}, g_i^{k-1})^\top$ with input $g_i^k$ ($k \ge 1$), the non-consensus EXTRA dynamics (13) read
$$
\mathbf{s}_i^{k+1} = \underbrace{\begin{pmatrix} 1 + \lambda_i & -\tilde{\lambda}_i & 1 \\ 1 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix}}_{=: \widehat{A}_i} \mathbf{s}_i^k + \underbrace{\begin{pmatrix} -1 \\ 0 \\ 1 \end{pmatrix}}_{=: \widehat{B}} g_i^k, \tag{37}
$$
whose characteristic polynomial $\det(zI - \widehat{A}_i) = z(z^2 - (1 + \lambda_i)z + \tilde{\lambda}_i)$ is Schur stable on $\mathcal{T}_{\mathrm{Schur}}$, and the pair $(\widehat{A}_i, \widehat{B})$ is controllable (since $[\widehat{B},\, \widehat{A}_i\widehat{B},\, \widehat{A}_i^2\widehat{B}]$ has determinant $\tilde{\lambda}_i - \lambda_i = u_i^2 \neq 0$). For a given scalar $\eta \ge 0$, the modal Popov supply rate is
$$
\sigma_i(\mathbf{s}_i^k, g_i^k) := 2\langle g_i^k, x_i^k \rangle - \frac{2}{h}\|g_i^k\|^2 + \eta\Bigl(\langle g_i^k, x_i^k - x_i^{k-1} \rangle - \frac{1}{2h}\|g_i^k - g_i^{k-1}\|^2\Bigr). \tag{38}
$$

### Lemma 4.1 (Exact Consensus-Mode Popov Identity and Zero-Input Positivity of $P_{\mathrm{eff}}$)
1. **(Consensus mode $i = 1$):** For every $h \in (0, 2)$ and every $\eta \ge 0$, setting $c_0^\star := \frac{1}{2}\bigl(\frac{2}{h} - 1\bigr) > 0$ yields the exact quadratic identity along $x_1^{k+1} = x_1^k - g_1^k$:
   $$
   \Bigl(\|x_1^k\|^2 + c_0^\star \|g_1^{k-1}\|^2\Bigr) - \Bigl(\|x_1^{k+1}\|^2 + c_0^\star \|g_1^k\|^2\Bigr) - \sigma_1(\mathbf{s}_1^k, g_1^k) = \begin{pmatrix} g_1^k \\ g_1^{k-1} \end{pmatrix}^{\!\top} M_{\mathrm{cons}}(h, \eta) \begin{pmatrix} g_1^k \\ g_1^{k-1} \end{pmatrix}, \tag{39}
   $$
   where
   $$
   M_{\mathrm{cons}}(h, \eta) := \begin{pmatrix} \frac{1}{2}\bigl(\frac{2}{h} - 1 + \frac{\eta}{h}\bigr) & \frac{\eta}{2}\bigl(1 - \frac{1}{h}\bigr) \\ \frac{\eta}{2}\bigl(1 - \frac{1}{h}\bigr) & \frac{1}{2}\bigl(\frac{2}{h} - 1 + \frac{\eta}{h}\bigr) \end{pmatrix} \succ 0, \tag{40}
   $$
   with minimum eigenvalue $\frac{1}{2}\bigl(\frac{2}{h} - 1\bigr)(1 + \eta) > 0$ for $h \in [1, 2)$ and $\frac{1}{2}\bigl(\frac{2}{h} - 1 + \eta\bigr) > 0$ for $h \in (0, 1]$.
2. **(Zero-input coercivity of $P_{\mathrm{eff}}$ for $i \ge 2$):** Suppose $P_i \in \mathbb{S}^3$ satisfies the strict Popov LMI
   $$
   (\mathbf{s}_i^k)^\top P_i \mathbf{s}_i^k - (\mathbf{s}_i^{k+1})^\top P_i \mathbf{s}_i^{k+1} - \sigma_i(\mathbf{s}_i^k, g_i^k) \ge \varepsilon\bigl(\|\mathbf{s}_i^k\|^2 + \|g_i^k\|^2\bigr) \qquad \forall (\mathbf{s}_i^k, g_i^k) \in \mathcal{H}^4 \tag{41}
   $$
   for some $\varepsilon > 0$. Then the **effective potential matrix** $P_{\mathrm{eff}, i} := P_i + \operatorname{diag}\bigl(0, 0, \frac{\eta}{2h}\bigr)$ satisfies $P_{\mathrm{eff}, i} \succeq \varepsilon I_3 \succ 0$.

*Proof.* Part 1 is an immediate algebraic expansion using $x_1^k - x_1^{k-1} = -g_1^{k-1}$ and $\|x_1^k\|^2 - \|x_1^{k+1}\|^2 = 2\langle g_1^k, x_1^k\rangle - \|g_1^k\|^2$; the two eigenvalues of the symmetric $2 \times 2$ Toeplitz matrix $M_{\mathrm{cons}}$ are $\frac{1}{2}(\frac{2}{h} - 1 + \frac{\eta}{h}) \pm \frac{\eta}{2}|1 - \frac{1}{h}|$, both strictly positive for $h \in (0, 2)$ and $\eta \ge 0$. For Part 2, take any initial vector $\mathbf{s}_i^0 = (x^0, x^{-1}, g^{-1})^\top \in \mathbb{R}^3$ and set the forced input $g_i^k \equiv 0$ for all $k \ge 0$. Then $\mathbf{s}_i^{k+1} = \widehat{A}_i \mathbf{s}_i^k \to 0$ exponentially (by Schur stability of $\widehat{A}_i$), while $\sigma_i(\mathbf{s}_i^0, 0) = -\frac{\eta}{2h}(g^{-1})^2$ and $\sigma_i(\mathbf{s}_i^k, 0) = 0$ for all $k \ge 1$. Summing (41) over $k = 0, 1, \dots$ yields $(\mathbf{s}_i^0)^\top P_i \mathbf{s}_i^0 + \frac{\eta}{2h}(g^{-1})^2 \ge \varepsilon \sum_{k=0}^\infty \|\mathbf{s}_i^k\|^2 \ge \varepsilon \|\mathbf{s}_i^0\|^2$. $\square$

### Theorem 2 (Exact Popov Closure, Strict $\nabla\mathcal{F}_{0, L}$-vs-$\mathcal{C}_{1/L}$ Separation, Network-Uniform Popov Frontier, and Universal EXTRA Ceiling)
Let $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ with $\mathcal{X}_\star \neq \emptyset$.
1. **(Part (a) — Single-mode exact closure & unbounded $\nabla\mathcal{F}_{0, L}$-vs-$\mathcal{C}_{1/L}$ separation):** Suppose $(W, \widetilde{W})$ has a single distinct non-consensus eigenvalue pair $(\lambda, \tilde{\lambda}) \in \mathcal{T}_{\mathrm{Schur}}$ (e.g., any 2-node network or complete/regular graph with uniform mixing weights). Then Generalized EXTRA converges globally (strong residual and consensus convergence, $O(1/k)$ ergodic rate, weak iterate convergence to $\mathbf{1} \otimes x_\star$) for **every**
   $$
   0 < \alpha L < 1 + \frac{\lambda + \tilde{\lambda}}{2}. \tag{42}
   $$
   This bound is **exact** (necessary and sufficient on $\nabla\mathcal{F}_{0, L}(\mathcal{H})$) and, for $\dim\mathcal{H} \ge 2$ (noting that on $\mathbb{R}$ every $\frac{1}{L}$-cocoercive map is nondecreasing and $L$-Lipschitz and hence already the gradient of a smooth convex potential), **strictly separates** smooth convex gradients from general $\frac{1}{L}$-cocoercive operators at every point of Regime II ($\Gamma(\lambda, \tilde{\lambda}) < 0$), with the separation ratio diverging as $\frac{1 + (\lambda + \tilde{\lambda})/2}{h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda})} \to +\infty$ as $\tilde{\lambda} \to 1^-$.
2. **(Part (b) — Network-uniform multi-mode Popov frontier):** For **any** connected $n$-node network with $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, 1)$ ($\underline{\lambda} \in [-1, 1)$) and $\widetilde{W}_\theta = \theta I + (1 - \theta)W$, let $x_{\max} := 1 - \underline{\lambda} \in (0, 2]$ and let $\theta_{\mathrm{unif}}(\underline{\lambda}) \in (\frac{2}{3}, 1)$ denote the unique root in $(\frac{1}{2}, 1)$ of
   $$
   (2 - \theta)^2 x_{\max}^2 - 8\theta(2 - \theta)(1 - \theta) x_{\max} - 32\theta(1 - \theta) = 0. \tag{43}
   $$
   Then for **every** $\theta \in (0, \theta_{\mathrm{unif}}(\underline{\lambda})]$ and **every**
   $$
   0 < \alpha L < 1 + \frac{\theta + (2 - \theta)\underline{\lambda}}{2}, \tag{44}
   $$
   Generalized EXTRA converges globally on $\nabla\mathcal{F}_{0, L}(\mathcal{H})$ simultaneously across **all** eigenvalues $\lambda \in [\underline{\lambda}, 1)$: specifically via Theorem 1 ($\eta = 0$, valid even on $\mathcal{C}_{1/L}$) for $\theta \in (0, \frac{2}{3}]$, and via the single uniform Popov weight $\eta = \frac{2 - \theta}{\theta}$ for $\theta \in [\frac{1}{2}, \theta_{\mathrm{unif}}(\underline{\lambda})]$. In particular:
   - For arbitrary symmetric doubly stochastic $W$ (even bipartite $\underline{\lambda} = -1$, $x_{\max} = 2$): $\theta_{\mathrm{unif}}(-1) \approx 0.888189$ (root of $-4\theta^3 + 21\theta^2 - 20\theta + 4 = 0$), certifying $\alpha L < 0.888189$ (**+77.64%** above Li–Yan's $\frac{1}{2}$);
   - For $\underline{\lambda} = -\frac{1}{2}$: $\theta_{\mathrm{unif}}(-\frac{1}{2}) \approx 0.939833$, certifying $\alpha L < 1.204875$ (**+37.70%** above Li–Yan's $\frac{7}{8}$);
   - For all PSD $W \succeq 0$ ($\underline{\lambda} = 0$, $x_{\max} = 1$): $\theta_{\mathrm{unif}}(0) \approx 0.973049$, certifying $\alpha L < 1.486525$ (**+18.92%** above Li–Yan's $\frac{5}{4}$).
3. **(Part (c) — Exact slow-mode dynamic-term threshold and universal EXTRA upper bound):**
   - For fixed $\theta \in (0, 1)$, along the slow-mode sub-resonant scaling $1 - \lambda = \varepsilon \to 0^+$, $\tilde{\lambda}_\theta = \theta + (1 - \theta)\lambda$, $\omega^2 = \theta \varepsilon(1 - s)$ with fixed $s \in (0, 1)$, the dynamic part of the Popov frequency function obeys the exact asymptotic limit
     $$
     \lim_{\varepsilon \to 0^+} \Bigl(2\operatorname{Re} H(e^{i\omega}) + \eta \operatorname{Re}\bigl((1 - e^{-i\omega}) H(e^{i\omega})\bigr)\Bigr) = \frac{1 - s}{\theta s^2}\Bigl[2(1 - \theta) + \theta(1 - \eta) s\Bigr], \tag{45a}
     $$
     which is nonnegative for all $s \in (0, 1)$ **if and only if** $\eta \le 1 + \frac{2(1 - \theta)}{\theta} = \frac{2}{\theta} - 1$. Thus $\eta \le \frac{2}{\theta} - 1$ is the exact threshold for **step-size-independent nonnegativity** of the slow-mode dynamic term as $\lambda \to 1^-$ (explaining why $\eta = \frac{2-\theta}{\theta}$ is tight in the $h \to \infty$ / dynamic-passivity limit, whereas for fixed sufficiently small $h > 0$, the $+2/h$ sector term in $\Phi$ can compensate $\eta > \frac{2}{\theta} - 1$; e.g., at $\theta = \frac{1}{2}$, $\eta = 4 > \frac{2}{\theta} - 1 = 3$, and $h = \frac{1}{40}$, one has $\Phi > 0$ strictly for every $\lambda \in [\frac{3}{4}, 1)$ and every $c \in [-1, 1]$).
   - Across **all** $\theta \in (0, 1)$ and any connected network with $\underline{\lambda} \in \operatorname{spec}(W|_{\mathbf{1}^\perp})$, Generalized EXTRA obeys the universal upper bound
     $$
     \sup_{\theta \in (0, 1)} h_{\mathrm{EXTRA}}(\underline{\lambda}, \theta) \le \frac{3 + \underline{\lambda}}{2} < 2 \qquad \forall \underline{\lambda} \in [-1, 1), \tag{45b}
     $$
     enforced by 1D homogeneous quadratics $f_j(x) = \frac{L}{2}\|x\|^2$ on the $\underline{\lambda}$-eigenvector (which diverge for every $h > 1 + \frac{\theta + (2-\theta)\underline{\lambda}}{2} < \frac{3+\underline{\lambda}}{2}$). For single-mode networks (Theorem 2(a)), (45b) holds with **exact equality** as $\theta \to 1^-$.

#### Proof of Theorem 2

For a non-consensus mode $(\lambda, \tilde{\lambda}) \in \mathcal{T}_{\mathrm{Schur}}$ with step-size parameter $h > 0$ and Popov weight $\eta \ge 0$, the frequency-domain Popov inequality associated with $(\widehat{A}, \widehat{B}, \sigma)$ on the unit circle $z = e^{i\omega}$ ($c := \cos\omega \in [-1, 1]$) is
$$
\Phi(c; \lambda, \tilde{\lambda}, h, \eta) := 2\Bigl(\operatorname{Re} H(z) + \frac{1}{h}\Bigr) + \eta\Bigl(\operatorname{Re}\bigl((1 - z^{-1}) H(z)\bigr) + \frac{1 - c}{h}\Bigr) \ge 0 \qquad \forall c \in [-1, 1], \tag{46}
$$
where $H(z) = \frac{z - 1}{z^2 - (1 + \lambda)z + \tilde{\lambda}}$. Since $(z - 1)(1 - z^{-1}) = -2(1 - c) \in \mathbb{R}$, multiplying $\Phi$ by $D(c) := |z^2 - (1 + \lambda)z + \tilde{\lambda}|^2 = 4\tilde{\lambda} c^2 - 2(1+\lambda)(1+\tilde{\lambda}) c + (1-\tilde{\lambda})^2 + (1+\lambda)^2 > 0$ yields the exact cubic polynomial
$$
P_{\mathrm{Pop}}(c) := D(c)\Phi(c) = 2(1 - c)\Bigl[(2c - \lambda - \tilde{\lambda}) - \eta\bigl(2c^2 - (1 + \lambda)c + \tilde{\lambda} - 1\bigr)\Bigr] + \frac{2 + \eta(1 - c)}{h} D(c). \tag{47}
$$
Notice that for any $0 < h < h_{\mathrm{quad}} := \frac{2 + \lambda + \tilde{\lambda}}{2}$, replacing $h$ by $h_{\mathrm{quad}}$ strictly decreases $P_{\mathrm{Pop}}(c)$ by $\bigl(\frac{1}{h} - \frac{1}{h_{\mathrm{quad}}}\bigr)(2 + \eta(1 - c)) D(c) > 0$. At $h = h_{\mathrm{quad}}$, we have $P_{\mathrm{Pop}}(-1) = 0$, so $(1 + c)$ divides $P_{\mathrm{Pop}}(c)$ identically. Changing variables to $t := \frac{1 - c}{2} \in [0, 1]$ (so $1 + c = 2(1 - t)$) and defining $r(t) := \frac{h_{\mathrm{quad}} P_{\mathrm{Pop}}(1 - 2t)}{1 + c}$ gives the **exact quadratic decomposition**
$$
r(t) = r_0(t) + \eta\, r_1(t), \tag{48}
$$
where (verified identically over $\mathbb{Q}[\lambda, \tilde{\lambda}, t]$):
$$
r_0(t) = u^4 (1 - t) + \Gamma(\lambda, \tilde{\lambda})\, t = u^4 + (4\lambda - 12\tilde{\lambda} + 8) t, \qquad
r_1(t) = 2 t \bigl(4(2 + \lambda - \tilde{\lambda}) t - (1 + \lambda) u^2\bigr). \tag{49}
$$

**Proof of Part (a):** If $\Gamma(\lambda, \tilde{\lambda}) \ge 0$, Theorem 1 already proves (42) with $\eta = 0$. Suppose $\Gamma(\lambda, \tilde{\lambda}) < 0$; then $\tilde{\lambda} > \tilde{\lambda}_{\mathrm{crit}}(\lambda) > \frac{2 + \lambda}{3}$, so $3\tilde{\lambda} - \lambda - 2 > 0$ and $u^4 - \Gamma(\lambda, \tilde{\lambda}) = 4(3\tilde{\lambda} - \lambda - 2) > 0$.
- *Subcase $\lambda > -1$:* Set $t_0 := \frac{(1 + \lambda) u^2}{4(2 + \lambda - \tilde{\lambda})} \in (0, \frac{1}{2})$ (the unique positive root of $r_1(t) = 0$) and choose
  $$
  \eta_\star(\lambda, \tilde{\lambda}) := \frac{u^4 - \Gamma(\lambda, \tilde{\lambda})}{2(1 + \lambda) u^2} = \frac{2(3\tilde{\lambda} - \lambda - 2)}{(1 + \lambda)(\tilde{\lambda} - \lambda)} > 0. \tag{50}
  $$
  Because $r_0(t_0) = u^4 - 4(3\tilde{\lambda} - \lambda - 2)t_0$ simplifies identically to
  $$
  r_0(t_0) = \frac{u^2 (1 - \tilde{\lambda})(2 + \lambda + \tilde{\lambda})}{2 + \lambda - \tilde{\lambda}} > 0, \tag{51}
  $$
  and $\eta_\star$ makes $r'(t_0) = 0$, completing the square yields the **exact sum-of-squares identity**
  $$
  r_0(t) + \eta_\star r_1(t) = \frac{u^2 (1 - \tilde{\lambda})(2 + \lambda + \tilde{\lambda})}{2 + \lambda - \tilde{\lambda}} + 8\eta_\star(2 + \lambda - \tilde{\lambda})(t - t_0)^2 > 0 \qquad \forall t \in \mathbb{R}! \tag{52}
  $$
- *Subcase $\lambda = -1$:* Here $t_0 = 0$, $r_1(t) = 8(1 - \tilde{\lambda}) t^2$, $u^2 = 1 + \tilde{\lambda}$, and $3\tilde{\lambda} - 1 > 0$. Choosing $\eta_\star(-1, \tilde{\lambda}) := \frac{(3\tilde{\lambda} - 1)^2}{(1 - \tilde{\lambda})(1 + \tilde{\lambda})^2} > 0$ yields the exact sum-of-squares identity
  $$
  r_0(t) + \eta_\star r_1(t) = \frac{(1 + \tilde{\lambda})^2}{2} + 8\eta_\star(1 - \tilde{\lambda})\!\left(t - \frac{(1 + \tilde{\lambda})^2}{4(3\tilde{\lambda} - 1)}\right)^2 > 0 \qquad \forall t \in \mathbb{R}! \tag{53}
  $$
Thus for every $0 < h < h_{\mathrm{quad}}$, $\Phi(c; \lambda, \tilde{\lambda}, h, \eta_\star) > 0$ strictly for all $c \in [-1, 1]$. By the discrete-time Kalman–Yakubovich–Popov (KYP) Lemma applied to the controllable, Schur-stable $3$-dimensional LTI pair $(\widehat{A}, \widehat{B})$, there exist $\varepsilon > 0$ and a symmetric matrix $P \in \mathbb{S}^3$ satisfying the strict Popov LMI (41). By Lemma 4.1(2), $P_{\mathrm{eff}} = P + \operatorname{diag}(0, 0, \frac{\eta_\star}{2h}) \succeq \varepsilon I_3 \succ 0$. Combining the consensus identity (39) with (41) and (36) yields for the global potential
$$
\Psi_k := \|x_1^k\|^2 + c_0^\star \|g_1^{k-1}\|^2 + \sum_{i=2}^n (\mathbf{s}_i^k)^\top P_i \mathbf{s}_i^k + \eta_\star \alpha D_{\mathbf{F}}(\mathbf{x}^{k-1}, \mathbf{x}_\star) \ge \|x_1^k\|^2 + c_0^\star \|g_1^{k-1}\|^2 + \sum_{i=2}^n (\mathbf{s}_i^k)^\top P_{\mathrm{eff}, i} \mathbf{s}_i^k
$$
(where the lower bound follows from (34), $D_{\mathbf{F}}(\mathbf{x}^{k-1}, \mathbf{x}_\star) \ge \frac{1}{2\alpha h}\|\mathbf{g}^{k-1}\|^2$, together with $P_{\mathrm{eff}, i} \succ 0$ on $\mathbf{1}^\perp$ and $c_0^\star > 0$ on $\mathbf{1}$) the strict descent
$$
\Psi_k - \Psi_{k+1} \ge \delta\bigl(\|\mathbf{g}^k\|^2 + \sum_{i=2}^n \|\mathbf{s}_i^k\|^2\bigr), \qquad \delta > 0. \tag{54}
$$
Summing (54) implies $\mathbf{g}^k \to 0$ strongly, $\mathbf{s}_i^k \to 0$ strongly for all $i \ge 2$ (strong consensus and $\mathbf{x}^{k+1} - \mathbf{x}^k \to 0$), $O(1/k)$ ergodic residual decay, and weak convergence $\mathbf{x}^k \rightharpoonup \mathbf{1} \otimes x_\star$ via Opial's lemma (since $\Psi_k(\mathbf{x}_\star) - \|x_1^k - \sqrt{n}x_\star\|^2 \to 0$ because $\mathbf{s}_i^k \to 0$, $g_1^{k-1} \to 0$, and $D_{\mathbf{F}}(\mathbf{x}^{k-1}, \mathbf{x}_\star) \le \langle \mathbf{g}^{k-1}/\alpha, \Delta\mathbf{x}^{k-1} \rangle \to 0$ as $\mathbf{g}^{k-1} \to 0$ and $\Delta\mathbf{x}^{k-1}$ is bounded!).

**Proof of Part (b):** For $\theta \in (0, \frac{2}{3}]$ and any $\lambda \in [\underline{\lambda}, 1)$ ($x := 1 - \lambda \in (0, x_{\max}]$), we have $\Gamma(\lambda, \tilde{\lambda}_\theta) = x(\theta^2 x + 8 - 12\theta) \ge x(8 - 12\theta) \ge 0$, so Theorem 1 (Regime I, $\eta = 0$) already certifies global convergence up to (44) even on $\mathcal{C}_{1/L}(\mathcal{H})$. Now consider $\theta \in [\frac{1}{2}, 1)$ with $\tilde{\lambda} = \theta + (1 - \theta)\lambda$ and the single uniform Popov weight $\eta := \frac{2 - \theta}{\theta} > 0$. Substituting $u^2 = \theta x$, $1 + \lambda = 2 - x$, $2 + \lambda - \tilde{\lambda} = 2 - \theta x$, and $\Gamma(\lambda, \tilde{\lambda}) = x(\theta^2 x + 8 - 12\theta)$ into (49) yields
$$
r(t) = \frac{8(2 - \theta)}{\theta}(2 - \theta x)\, t^2 + x\bigl(2(2 - \theta) x - 8\theta\bigr)\, t + \theta^2 x^2. \tag{55}
$$
Its quadratic discriminant in $t$ factors identically as
$$
\Delta_{\mathrm{Pop}}(x, \theta) = 4 x^2 \Bigl[(2 - \theta)^2 x^2 - 8\theta(2 - \theta)(1 - \theta) x - 32\theta(1 - \theta)\Bigr]. \tag{56}
$$
Since the bracket $q_\theta(x) := (2 - \theta)^2 x^2 - 8\theta(2 - \theta)(1 - \theta) x - 32\theta(1 - \theta)$ is a strictly convex quadratic in $x$ with $q_\theta(0) = -32\theta(1 - \theta) < 0$, we have $q_\theta(x) \le 0$ for **all** $x \in (0, x_{\max}]$ if and only if $q_\theta(x_{\max}) \le 0$. Substituting $v := 1 - \theta \in [0, \frac{1}{2}]$ turns $q_{1-v}(x_{\max})$ into the cubic
$$
f_{x_{\max}}(v) := 8 x_{\max} v^3 + (x_{\max}^2 + 32) v^2 + (2 x_{\max}^2 - 8 x_{\max} - 32) v + x_{\max}^2,
$$
which is **strictly convex** on $[0, \frac{1}{2}]$ because $f''_{x_{\max}}(v) = 48 x_{\max} v + 2(x_{\max}^2 + 32) > 0$ for all $v \ge 0$ and $x_{\max} > 0$. Moreover, $f_{x_{\max}}(0) = x_{\max}^2 > 0$, $f_{x_{\max}}(\frac{1}{3}) = \frac{16}{27}(3 x_{\max}^2 - 4 x_{\max} - 12) \le -\frac{128}{27} < 0$, and $f_{x_{\max}}(\frac{1}{2}) = (\frac{3 x_{\max}}{2} - 1)^2 - 9 \le -5 < 0$ for every $x_{\max} \in (0, 2]$. By strict convexity, $f_{x_{\max}}$ has a unique root $v_{\mathrm{unif}} \in (0, \frac{1}{3})$ — equivalently, $q_\theta(x_{\max}) = 0$ has a unique root $\theta_{\mathrm{unif}}(\underline{\lambda}) = 1 - v_{\mathrm{unif}} \in (\frac{2}{3}, 1)$ — and $q_\theta(x_{\max}) \le 0$ holds for **every** $\theta \in [\frac{1}{2}, \theta_{\mathrm{unif}}(\underline{\lambda})]$. Whenever $\theta \in [\frac{1}{2}, \theta_{\mathrm{unif}}(\underline{\lambda})]$ and $0 < h < h_{\mathrm{quad}}(\underline{\lambda}, \theta) \le h_{\mathrm{quad}}(\lambda, \theta)$, we have $r(t) \ge 0$ at $h_{\mathrm{quad}}(\lambda, \theta)$, hence $\Phi(c; \lambda, \tilde{\lambda}_\theta, h, \eta) > 0$ strictly for every $\lambda \in [\underline{\lambda}, 1)$ and $c \in [-1, 1]$, giving strict Popov Lyapunov matrices $P_i \in \mathbb{S}^3$ with $P_{\mathrm{eff}, i} \succ 0$ for every mode $i = 2, \dots, n$ simultaneously and global convergence via (54).

**Proof of Part (c):** Write $1 - \lambda = \varepsilon \to 0^+$, $\tilde{\lambda} = \theta + (1 - \theta)\lambda = 1 - (1 - \theta)\varepsilon$, and evaluate at $z = e^{i\omega}$ along $\omega^2 = \theta \varepsilon (1 - s)$ with fixed $s \in (0, 1)$, so $c := \cos\omega = 1 - \frac{\theta(1-s)}{2}\varepsilon + O(\varepsilon^2)$. Using the exact trigonometric expressions in $c$ (keeping all $O(\varepsilon)$ terms without truncating the imaginary cubic term in $z^2 - (1+\lambda)z + \tilde{\lambda}$):
- $1 - c = \frac{\theta(1-s)}{2}\varepsilon + O(\varepsilon^2)$ and $2c - \lambda - \tilde{\lambda} = \bigl(2(1 - \theta) + \theta s\bigr)\varepsilon + O(\varepsilon^2)$;
- $2c^2 - (1 + \lambda)c + \tilde{\lambda} - 1 = \theta s \varepsilon + O(\varepsilon^2)$;
- $D(c) = |e^{2i\omega} - (1 + \lambda)e^{i\omega} + \tilde{\lambda}|^2 = \bigl((1 + \tilde{\lambda})c - (1 + \lambda)\bigr)^2 + (1 - \tilde{\lambda})^2 \sin^2\omega = (\theta s \varepsilon)^2 + O(\varepsilon^3)$.

Substituting into $\operatorname{Re} H(e^{i\omega}) = \frac{(1-c)(2c-\lambda-\tilde{\lambda})}{D(c)}$ and $\operatorname{Re}((1 - e^{-i\omega})H(e^{i\omega})) = \frac{-2(1-c)(2c^2 - (1+\lambda)c + \tilde{\lambda} - 1)}{D(c)}$ yields
$$
\operatorname{Re} H(e^{i\omega}) = \frac{(1 - s)\bigl(2(1 - \theta) + \theta s\bigr)}{2 \theta s^2} + O(\varepsilon), \qquad
\operatorname{Re}\bigl((1 - e^{-i\omega}) H(e^{i\omega})\bigr) = -\frac{1 - s}{s} + O(\varepsilon),
$$
and therefore
$$
\lim_{\varepsilon \to 0^+} \Bigl(2\operatorname{Re} H(e^{i\omega}) + \eta \operatorname{Re}\bigl((1 - e^{-i\omega}) H(e^{i\omega})\bigr)\Bigr) = \frac{1 - s}{\theta s^2}\Bigl[2(1 - \theta) + \theta(1 - \eta) s\Bigr],
$$
proving (45a). Because $2(1 - \theta) + \theta(1 - \eta) s$ is affine in $s$, equals $2(1-\theta) > 0$ at $s = 0$, and equals $2 - \theta(1 + \eta)$ at $s = 1$, this limit is nonnegative for all $s \in (0, 1)$ if and only if $\eta \le \frac{2}{\theta} - 1$. Crucially, the full Popov frequency function $\Phi$ retains the positive sector term $\frac{2 + \eta(1-c)}{h} \ge \frac{2}{h}$, so $\eta > \frac{2}{\theta} - 1$ can still yield $\Phi > 0$ at sufficiently small $h > 0$: specifically, at $(\theta, \eta, h) = (\frac{1}{2}, 4, \frac{1}{40})$ (where $\eta = 4 > \frac{2}{\theta} - 1 = 3$), substituting $x := 1 - \lambda \in (0, \frac{1}{4}]$ and $t := \frac{1 - c}{2} \in [0, 1]$ into (47) yields the exact identity
$$
P_{\mathrm{Pop}}\!\left(1 - 2t;\, 1 - x,\, 1 - \tfrac{x}{2},\, \tfrac{1}{40},\, 4\right)
= \bigl(20 x^2 - 322 x t + 1328 t^2\bigr) + t\bigl(240 x^2 - 1888 x t + 4352 t^2\bigr) + 640 t^2\bigl(x^2 + (1 - 4x)t\bigr) > 0,
$$
where the first quadratic form has discriminant $322^2 - 4(20)(1328) = -2556 < 0$ (strictly positive for every $x > 0, t \in [0, 1]$), the second has discriminant $1888^2 - 4(240)(4352) = -613376 < 0$, and the third is $\ge 0$ for all $x \in (0, \frac{1}{4}], t \in [0, 1]$. Hence $\Phi > 0$ strictly for every $\lambda \in [\frac{3}{4}, 1)$ and every $c \in [-1, 1]$. Finally, for any $\theta \in (0, 1)$ and any network with $\underline{\lambda} \in \operatorname{spec}(W|_{\mathbf{1}^\perp})$, 1D homogeneous quadratics $f_j(x) = \frac{L}{2}\|x\|^2$ on the $\underline{\lambda}$-eigenvector diverge for every $h > 1 + \frac{\underline{\lambda} + \tilde{\lambda}_{\min}}{2} = 1 + \frac{\theta + (2 - \theta)\underline{\lambda}}{2} < \frac{3 + \underline{\lambda}}{2}$, proving the universal upper bound (45b) (with exact equality for single-mode networks by Part (a) as $\theta \to 1^-$). $\square$

---

## 5. Theorem 3: Analytical Proof of Shi–Ling–Wu–Yin Remark 2 — Strongly Convex Overshooting Acceleration

Now let $f_1, \dots, f_n \in \mathcal{F}_{\mu, L}(\mathcal{H})$ with $0 < \mu < L$ and inverse condition number $q := \mu/L \in (0, 1)$, and let $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, \lambda_2] \subset [-1, 1)$ with $\widetilde{W}_\theta = \theta I + (1 - \theta)W$. Given $\rho \in (0, 1)$, we say Generalized EXTRA achieves worst-case Q-linear contraction factor $\rho$ on $\mathcal{F}_{\mu, L}(\mathcal{H})$ if there exist a consensus weight $c_1 > 0$ and modal positive definite matrices $P_i \succ 0$ ($i = 2, \dots, n$) such that the global Lyapunov function $V_k = c_1\|x_1^k\|^2 + \sum_{i=2}^n (s_i^k)^\top P_i s_i^k$ satisfies $V_{k+1} \le \rho^2 V_k$ for all $k \ge 0$ and all $f_1, \dots, f_n \in \mathcal{F}_{\mu, L}(\mathcal{H})$.

For any $(\underline{\lambda}, \tilde{\lambda}_{\min}, q)$ with $-1 \le \underline{\lambda} < \tilde{\lambda}_{\min} < 1$ and $q \in (0, 1)$, define $\rho_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q) \in (0, 1)$ to be the unique positive root of the quadratic equation
$$
(1 + q)\rho^2 + q(1 + \underline{\lambda})\rho + q\tilde{\lambda}_{\min} - 1 = 0, \tag{57}
$$
explicitly
$$
\rho_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q) := \frac{-q(1 + \underline{\lambda}) + \sqrt{q^2(1 + \underline{\lambda})^2 + 4(1 + q)(1 - q\tilde{\lambda}_{\min})}}{2(1 + q)} \in (0, 1), \qquad
h_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q) := \frac{1 - \rho_\star}{q}. \tag{58}
$$

### Theorem 3 (Exact Strongly Convex Lower Bound, Zero-Gap Attainment, Overshooting Acceleration, and Slow-Mode Reversal)
Let $W \in \mathbb{S}^n$ be symmetric doubly stochastic with $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, \lambda_2] \subset [-1, 1)$, let $\widetilde{W}_\theta = \theta I + (1 - \theta)W$ ($\theta \in (0, 1)$), and let $q = \mu/L \in (0, 1)$.
1. **(Universal worst-case lower bound for every $\alpha > 0$ under attained extremal eigenvalues):** Suppose $\underline{\lambda} = \lambda_{\min}(W|_{\mathbf{1}^\perp})$ and $\lambda_2 = \lambda_{\max}(W|_{\mathbf{1}^\perp})$ are **attained eigenvalues** of $W|_{\mathbf{1}^\perp}$. Then for **every** constant step size $\alpha > 0$, the worst-case asymptotic convergence factor of Generalized EXTRA over homogeneous 1D quadratics $f_j \in \mathcal{F}_{\mu, L}(\mathbb{R})$ satisfies
   $$
   \rho_{\mathrm{worst}}(W, \widetilde{W}_\theta, \alpha; \mu, L) \ge \max\Bigl\{\rho_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q),\; \sqrt{\max(0,\, \tilde{\lambda}_2 - q h)}\Bigr\}, \tag{59}
   $$
   where $\tilde{\lambda}_{\min} = \theta + (1 - \theta)\underline{\lambda}$ and $\tilde{\lambda}_2 = \theta + (1 - \theta)\lambda_2$ (specifically, attainment of $\underline{\lambda} \in \operatorname{spec}(W|_{\mathbf{1}^\perp})$ yields the $\rho_\star$ branch, and attainment of $\lambda_2 \in \operatorname{spec}(W|_{\mathbf{1}^\perp})$ yields the $\sqrt{\max(0, \tilde{\lambda}_2 - q h)}$ branch). Moreover,
   $$
   \frac{\partial \rho_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q)}{\partial \theta} = -\frac{q(1 - \underline{\lambda})}{2(1 + q)\rho_\star + q(1 + \underline{\lambda})} < 0, \tag{60}
   $$
   so the period-2/consensus lower bound $\rho_\star$ is **strictly decreasing** in $\theta \in (0, 1)$.
2. **(Exact Circle-Criterion bivariate certificate & loop-shifted $2 \times 2$ Lyapunov contraction — strict and zero-gap nonstrict KYP):** For any $h > 0$ and $\rho \in (0, 1)$ satisfying $\max\{|1 - q h|, |1 - h|\} \le \rho$, define the closed-loop $\rho$-scaled polynomial $p_{\mathrm{cl}, \rho}(w; \lambda) := w^2 - \frac{1 + \lambda - q h}{\rho} w + \frac{\tilde{\lambda}_\theta - q h}{\rho^2}$ and the bivariate quadratic Circle-Criterion polynomial
   $$
   \begin{aligned}
   P_\rho(c; \lambda) &:= A_\rho(\lambda) c^2 + B_\rho(\lambda) c + C_\rho(\lambda), \\
   A_\rho(\lambda) &= 2\rho^2\bigl(2\tilde{\lambda}_\theta - (1 + q)h\bigr), \\
   B_\rho(\lambda) &= -2(1+\lambda)\rho(\rho^2 + \tilde{\lambda}_\theta) + (1+q)h\rho(\rho^2 + 1 + \lambda + \tilde{\lambda}_\theta) - 2 q h^2 \rho, \\
   C_\rho(\lambda) &= (\rho^2 - \tilde{\lambda}_\theta)^2 + (1+\lambda)^2 \rho^2 + (1+q)h(-\lambda \rho^2 - \tilde{\lambda}_\theta) + q h^2(\rho^2 + 1).
   \end{aligned} \tag{61}
   $$
   If $p_{\mathrm{cl}, \rho}(\cdot; \lambda)$ is strictly Schur stable for $\lambda \in \{\underline{\lambda}, \lambda_2\}$ (hence on all of $[\underline{\lambda}, \lambda_2]$ by linearity in $\lambda$) and $P_\rho(c; \lambda) \ge 0$ on $[\underline{\lambda}, \lambda_2] \times [-1, 1]$ (either strictly $> 0$ via standard KYP, or nonstrictly $\ge 0$ via nonstrict KYP), then Generalized EXTRA achieves global Q-linear contraction factor $\rho$ on $\mathcal{F}_{\mu, L}(\mathcal{H})$ for **every** connected graph $W$ with $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, \lambda_2]$ (without requiring attainment), certified mode-by-mode via a strictly positive definite loop-shifted ($g = q h x + \tilde{g}$) $2 \times 2$ Lyapunov matrix $P_{\rho, i} \succ 0$ satisfying $\rho^2 s^\top P_{\rho, i} s - (s^+)^\top P_{\rho, i} s^+ \ge 2\langle \tilde{g}, x \rangle - \frac{2}{h(1-q)}\|\tilde{g}\|^2$.
3. **(Rigorous proof of Shi–Ling–Wu–Yin Remark 2 — zero-gap attainment, strict overshooting acceleration, and certified optimized-rate reversal):**
   - For $[\underline{\lambda}, \lambda_2] = [-\frac{1}{2}, \frac{1}{2}]$, $q = \frac{1}{10}$: canonical EXTRA ($\theta = \frac{1}{2}$) has exact optimal rate $\rho_\star(\frac{1}{2}) = \frac{-1 + \sqrt{1717}}{44} \approx 0.919016$ (attained with zero gap at $(h_\star, \rho_\star)$ via nonstrict KYP + nonnegative $8 \times 8$ Bernstein coefficients with exact single zero at $(\underline{\lambda}, -1)$, and no $\alpha > 0$ can beat it when $\underline{\lambda} = -\frac{1}{2}$ is attained). By contrast, **Shi–Ling–Wu–Yin's overshot choice $\theta = \frac{3}{5}$ ($\widetilde{W} = \frac{1.5I+W}{2.5}$)** attains its exact zero-gap rate $\rho_\star(\frac{3}{5}) \approx 0.911748$ at $(h_\star, \rho_\star)$ and is strictly certified over $\mathbb{Q}$ at $\rho = \frac{9125}{10000} = 0.9125 < \rho_\star(\frac{1}{2})$ ($h = \frac{22}{25}$); and **$\theta = \frac{7}{10}$** attains its exact zero-gap rate $\rho_\star(\frac{7}{10}) \approx 0.904423$ and is strictly certified over $\mathbb{Q}$ at $\rho = \frac{9055}{10000} = 0.9055 < \rho_\star(\frac{3}{5})$ ($h = \frac{19}{20}$).
   - For $[\underline{\lambda}, \lambda_2] = [-\frac{4}{5}, \frac{1}{2}]$, $q = \frac{1}{10}$: canonical $\theta = \frac{1}{2}$ has exact lower bound $\rho_\star(\frac{1}{2}) \approx 0.939636$, while overshot $\theta = \frac{7}{10}$ attains its exact zero-gap rate $\rho_\star(\frac{7}{10}) \approx 0.922228$ and is strictly certified over $\mathbb{Q}$ at $\rho = \frac{9235}{10000} = 0.9235 < \rho_\star(\frac{1}{2})$ ($h = \frac{77}{100}$, a **+29.9%** faster exponential decay rate $-\ln\rho_\star$).
   - **Certified Optimized-Rate Slow-Mode Reversal:** Whenever $\lambda_2$ is attained and $\tilde{\lambda}_2 - q h_\star > \rho_\star^2$, the second branch of (59) strictly exceeds $\rho_\star$ at $h_\star$ (e.g., on $[\underline{\lambda}, \lambda_2] = [0, \frac{4}{5}], q = \frac{1}{20}$ at $\theta = \frac{7}{10}$, $\sqrt{\tilde{\lambda}_2 - q h_\star} \approx 0.935498 > \rho_\star(\frac{7}{10}) \approx 0.935156$). More strongly, for the **step-size-optimized** worst-case rate $\inf_{\alpha > 0} \rho_{\mathrm{worst}}(W, \widetilde{W}_\theta, \alpha; \mu, L)$ on $[0, \frac{4}{5}], q = \frac{1}{20}$ (with attained $\underline{\lambda} = 0, \lambda_2 = \frac{4}{5}$): at $\theta = \frac{1}{2}$ ($h = \frac{23}{20}$), Part 2 certifies an achievable global rate $\rho = \frac{943}{1000} = 0.943$ (via strict $8 \times 8$ Bernstein positivity and strict endpoint Jury), whereas for every $\theta \in [\frac{9}{10}, 1)$ and **every** step size $\alpha > 0$, either $h = 1 + \frac{\theta}{2}$ (yielding a nondecaying period-two trajectory with $\rho_{\mathrm{worst}} \ge 1$ on $\underline{\lambda} = 0$), or $h > 1 + \frac{\theta}{2}$ (diverging exponentially on $\underline{\lambda} = 0$), or $0 < h < 1 + \frac{\theta}{2}$, in which case (59) forces
     $$
     \rho_{\mathrm{worst}}(W, \widetilde{W}_\theta, \alpha; \mu, L) > \sqrt{\frac{30 + 7\theta}{40}} \ge \sqrt{\frac{363}{400}} \approx 0.952628 > \frac{943}{1000}
     $$
     (rising to $\sqrt{\frac{37}{40}} \approx 0.961769$ as $\theta \to 1^-$), rigorously proving that excessive overshooting reverses the optimized Q-linear rate.

#### Proof of Theorem 3
1. For any $h = \alpha L > 0$: if $h \le h_\star$, then on the consensus mode $\lambda = 1$ with homogeneous quadratic $f_j(x) = \frac{\mu}{2}\|x\|^2$, the linear eigenvalue is $1 - q h \ge 1 - q h_\star = \rho_\star$. If $h \ge h_\star$, then using the attained $\underline{\lambda}$-eigenvector of $W|_{\mathbf{1}^\perp}$ with homogeneous quadratic $f_j(x) = \frac{L}{2}\|x\|^2$, the characteristic polynomial $p_L(z) = z^2 - (1 + \underline{\lambda} - h)z + (\tilde{\lambda}_{\min} - h)$ satisfies
   $$
   p_L(-\rho_\star) = \rho_\star^2 + (1 + \underline{\lambda})\rho_\star + \tilde{\lambda}_{\min} - h(1 + \rho_\star) \le \rho_\star^2 + (1 + \underline{\lambda})\rho_\star + \tilde{\lambda}_{\min} - h_\star(1 + \rho_\star) = 0,
   $$
   where the last equality is identically (57) divided by $q$! Since $p_L(-\infty) = +\infty$, $p_L$ has a real root $z \le -\rho_\star$, so $|z| \ge \rho_\star$ (and as in (33a), $p_L(\underline{\lambda} - h) = \tilde{\lambda}_{\min} - \underline{\lambda} > 0$ guarantees nonzero excitation of the dominant root under the prescribed EXTRA initialization). Using the attained slow-mode eigenvector $\lambda_2 \in \operatorname{spec}(W|_{\mathbf{1}^\perp})$ with $f_j(x) = \frac{\mu}{2}\|x\|^2$, the product of the two roots of $z^2 - (1 + \lambda_2 - q h)z + (\tilde{\lambda}_2 - q h) = 0$ is $\tilde{\lambda}_2 - q h$, so the larger modulus is at least $\sqrt{\max(0, \tilde{\lambda}_2 - q h)}$ (again with nonzero excitation by (33a)). Differentiating (57) implicitly with respect to $\theta$ gives $(2(1+q)\rho_\star + q(1+\underline{\lambda}))\frac{\partial \rho_\star}{\partial \theta} + q(1 - \underline{\lambda}) = 0$, proving (60).
2. Under the loop shift $\tilde{\mathbf{g}}^k := \mathbf{g}^k - q h \mathbf{x}^k$ (i.e., $g_i^k = q h x_i^k + \tilde{g}_i^k$ in modal coordinates), the node-wise sector condition (5) summed across all $n$ agents transfers by Parseval's identity (12) to the **summed** modal cocoercivity inequality $\sum_{i=1}^n \bigl(2\langle \tilde{g}_i^k, x_i^k \rangle - \frac{2}{h(1-q)}\|\tilde{g}_i^k\|^2\bigr) \ge 0$ (note that for heterogeneous agent objectives, the individual modal summands need not be nonnegative separately, while their sum with uniform unit multiplier is always nonnegative). The modal dynamics (13) become $s_i^{k+1} = A_{q, i} s_i^k + B_i \tilde{g}_i^k$ where $\det(zI - A_{q, i}) = z^2 - (1 + \lambda_i - q h) z + (\tilde{\lambda}_i - q h) = \rho^2 p_{\mathrm{cl}, \rho}(z/\rho; \lambda_i)$. Note that the three Jury conditions for $p_{\mathrm{cl}, \rho}(w; \lambda)$ — namely $p_{\mathrm{cl}, \rho}(1; \lambda) > 0$, $p_{\mathrm{cl}, \rho}(-1; \lambda) > 0$, and $|\tilde{\lambda}_\theta - q h| < \rho^2$ — are **affine functions of $\lambda$**, so checking them strictly at the endpoints $\lambda \in \{\underline{\lambda}, \lambda_2\}$ guarantees strict Schur stability of $\widetilde{A}_i := A_{q, i}/\rho$ for every $\lambda_i \in [\underline{\lambda}, \lambda_2]$. Moreover, the pair $(\widetilde{A}_i, \widetilde{B}_i)$ ($\widetilde{B}_i := B_i/\rho$) is controllable because $\det([B_i, A_{q, i} B_i]) = u_i^2 = \tilde{\lambda}_i - \lambda_i > 0$ identically. Setting $z = \rho e^{i\omega}$ ($c = \cos\omega$), the loop-shifted transfer function is $H_q(z) = \frac{H(z)}{1 + q h H(z)}$, and the $\rho$-scaled Circle Criterion $\operatorname{Re}(H_q(\rho e^{i\omega})) + \frac{1}{h(1-q)} \ge 0$ rearranges identically to
   $$
   \frac{P_\rho(c; \lambda)}{(1 - q) h \bigl|z^2 - (1 + \lambda - q h)z + (\tilde{\lambda}_\theta - q h)\bigr|^2} \ge 0 \iff P_\rho(c; \lambda) \ge 0.
   $$
   - When $P_\rho(c; \lambda) > 0$ strictly, the strict discrete-time KYP lemma on the controllable Schur-stable pair $(\widetilde{A}_i, \widetilde{B}_i)$ directly yields $P_{\rho, i} \succ 0$ solving the strict $\rho$-contraction LMI for every $\lambda_i \in [\underline{\lambda}, \lambda_2]$.
   - **Zero-gap attainment via nonstrict KYP:** When $P_\rho(c; \lambda) \ge 0$ nonstrictly (as occurs at $(h_\star, \rho_\star)$, where $P_{\rho_\star}(-1; \underline{\lambda}) = 0$) while $\widetilde{A}_i = A_{q, i}/\rho$ remains **strictly** Schur stable (no eigenvalues on $|z| = 1$) and $(\widetilde{A}_i, \widetilde{B}_i)$ is controllable, the **nonstrict discrete-time KYP lemma** yields a symmetric matrix $P_{\rho, i} \in \mathbb{S}^2$ solving the nonstrict $3 \times 3$ LMI $S_3(P_{\rho, i}) \succeq 0$. Setting $\tilde{g} = 0$ gives $s^\top P_{\rho, i} s \ge (\widetilde{A}_i s)^\top P_{\rho, i} (\widetilde{A}_i s)$, so Schur stability of $\widetilde{A}_i$ forces $P_{\rho, i} \succeq 0$. Furthermore, $P_{\rho, i}$ is **automatically strictly positive definite ($P_{\rho, i} \succ 0$)**: if $P_{\rho, i} s_0 = 0$, then $(s_0, 0)^\top S_3(P_{\rho, i})(s_0, 0) = -(A_{q, i} s_0)^\top P_{\rho, i}(A_{q, i} s_0) \le 0$ together with $S_3(P_{\rho, i}) \succeq 0$ forces both $P_{\rho, i} A_{q, i} s_0 = 0$ and $(s_0, 0) \in \ker(S_3(P_{\rho, i}))$, whose third-column orthogonality reads $0 = s_0^\top(-e_1 - A_{q, i}^\top P_{\rho, i} B_i) = -e_1^\top s_0$. Thus $\ker(P_{\rho, i})$ is an $A_{q, i}$-invariant subspace inside $\ker(e_1^\top)$. Because the observability matrix of $(e_1^\top, A_{q, i})$ is $\mathcal{O} = \begin{pmatrix} 1 & 0 \\ \tilde{\lambda}_i - q h & -1 \end{pmatrix}$ with $\det(\mathcal{O}) = -1 \neq 0$, we obtain $\ker(P_{\rho, i}) = \{0\}$ and hence $P_{\rho, i} \succ 0$!
   On the consensus mode $x_1^{k+1} = (1 - q h) x_1^k - \tilde{g}_1^k$, write $a := 1 - q h$, $b := \frac{2}{h(1-q)} > 0$, and $r_0 := \rho^2 - a^2 \ge 0$. For any scalar consensus weight $c_1 > 0$,
   $$
   c_1\bigl(\rho^2 \|x_1^k\|^2 - \|a x_1^k - \tilde{g}_1^k\|^2\bigr) - \Bigl(2\langle \tilde{g}_1^k, x_1^k \rangle - b\|\tilde{g}_1^k\|^2\Bigr)
   = \begin{pmatrix} x_1^k \\ \tilde{g}_1^k \end{pmatrix}^{\!\top} \begin{pmatrix} c_1 r_0 & c_1 a - 1 \\ c_1 a - 1 & b - c_1 \end{pmatrix} \begin{pmatrix} x_1^k \\ \tilde{g}_1^k \end{pmatrix}. \tag{62}
   $$
   Its determinant as a concave quadratic in $c_1$ is $\det(c_1) = -\rho^2 c_1^2 + (b r_0 + 2a) c_1 - 1$, maximized at $c_1^\star := \frac{b(\rho^2 - a^2) + 2a}{2\rho^2}$ with value
   $$
   \det(c_1^\star) = \frac{\bigl(b(\rho^2 - a^2) + 2a\bigr)^2 - 4\rho^2}{4\rho^2}. \tag{63}
   $$
   A direct factorization yields
   $$
   b(\rho^2 - a^2) + 2a - 2\rho = (\rho - a)\bigl(b(\rho + a) - 2\bigr) = \frac{2\bigl(\rho - (1 - q h)\bigr)\bigl(\rho - (h - 1)\bigr)}{h(1 - q)} \ge 0 \tag{64}
   $$
   whenever $\rho \ge \max\{|1 - q h|, |1 - h|\} = \max\{1 - q h, h - 1\}$ (since $h > 0$ and $q \in (0, 1) \implies 1 - q h > 1 - h$). Hence $b(\rho^2 - a^2) + 2a \ge 2\rho > 0$, which forces $c_1^\star > 0$ and $\det(c_1^\star) \ge 0$. Moreover, $b - c_1^\star \ge 0$: if $r_0 > 0$, then $b - c_1^\star \ge \frac{(c_1^\star a - 1)^2}{c_1^\star r_0} \ge 0$; if $r_0 = 0$ (so $\rho = a = 1 - q h > 0$), then $c_1^\star = \frac{1}{a} > 0$ and $b - c_1^\star = \frac{2 - (1 + q)h}{h(1 - q)(1 - q h)} \ge 0$ because $h - 1 \le 1 - q h \iff (1 + q)h \le 2$. Thus the $2 \times 2$ matrix in (62) is positive semidefinite with zero slack for every $\rho \ge \max\{|1 - q h|, |1 - h|\}$, completing the global Lyapunov contraction $V_{k+1} \le \rho^2 V_k$.
3. The benchmarks in Part 3 are certified in exact arithmetic in `verify.py`: (i) exact zero-gap attainment at $(h_\star, \rho_\star)$ over $\mathbb{Q}(\sqrt{D})$ for the canonical benchmark and all three overshot benchmarks via strict endpoint Jury stability, exact consensus feasibility $\rho_\star = 1 - q h_\star \ge h_\star - 1$, and $8 \times 8$ bivariate Bernstein expansion of $P_{\rho_\star}(c; \lambda)$ on $[\underline{\lambda}, \lambda_2] \times [-1, 1]$ yielding 576 exact coefficients with 0 negative, 1 exact zero (at $(\underline{\lambda}, -1)$), and 575 strictly positive; (ii) strict rational overshooting acceleration certificates via $8 \times 8$ strict Bernstein positivity, strict endpoint Jury, and explicit strictly positive rational $2 \times 2$ loop-shifted Lyapunov matrices $P_\rho \in \mathbb{Q}^{2 \times 2}$ at the extremal eigenvalues; and (iii) the certified optimized-rate reversal on $[0, \frac{4}{5}], q = \frac{1}{20}$ comparing the strictly certified $\theta = \frac{1}{2}$ rate $\rho = \frac{943}{1000}$ against the universal lower bound $\rho > \sqrt{\frac{363}{400}} \approx 0.952628$ for all $\theta \in [\frac{9}{10}, 1)$ and all $\alpha > 0$. $\square$

---

## 6. Theorem 4: Complete Exact Phase Diagram of Generalized Exact Diffusion / NIDS vs. Generalized EXTRA

We now analyze Generalized Exact Diffusion / NIDS (ED/NIDS) across the entire Schur mixing triangle $\mathcal{T}_{\mathrm{Schur}} = \{-1 \le \lambda < \tilde{\lambda} < 1\}$, including **indefinite** ($\tilde{\lambda} < 0$), **singular** ($\tilde{\lambda} = 0$), and **overshot** ($\tilde{\lambda} > \frac{1+\lambda}{2}$) mixing matrices.

### Theorem 4 (Indefinite-$\widetilde{W}$ Full-$2/L$ Theorem and Exact $\theta = \frac{2}{3}$ Breakpoint for Generalized Exact Diffusion / NIDS)
Let $(W, \widetilde{W}) \in \mathbb{S}^n \times \mathbb{S}^n$ be commuting, symmetric, doubly stochastic matrices with non-consensus eigenvalue pairs $(\lambda_i, \tilde{\lambda}_i) \in \mathcal{T}_{\mathrm{Schur}}$ ($i = 2, \dots, n$). Define
$$
h_{\mathcal{C}_{1/L}}^{\mathrm{ED}}(\lambda, \tilde{\lambda}) := \begin{cases}
2, & \text{if } -1 \le \lambda < \tilde{\lambda} \le \dfrac{2 + \lambda}{3}, \\[8pt]
\dfrac{1}{\tilde{\lambda}}\, h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) < 2, & \text{if } \dfrac{2 + \lambda}{3} < \tilde{\lambda} < 1,
\end{cases}
\qquad
h_{\nabla\mathcal{F}_{0, L}}^{\mathrm{ED}}(\lambda, \tilde{\lambda}) := \begin{cases}
2, & \text{if } -1 \le \lambda < \tilde{\lambda} \le \dfrac{2 + \lambda}{3}, \\[8pt]
\dfrac{2 + \lambda + \tilde{\lambda}}{2\tilde{\lambda}} < 2, & \text{if } \dfrac{2 + \lambda}{3} < \tilde{\lambda} < 1,
\end{cases} \tag{65}
$$
where $h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda})$ is the Generalized EXTRA frontier (18).
1. **(Universal full-$2/L$ convergence across ALL indefinite, singular, canonical, and $\theta \le \frac{2}{3}$ overshot mixing matrices — via ONE explicit diagonal Lyapunov!):** Suppose $\tilde{\lambda}_i \le \frac{2 + \lambda_i}{3}$ for every $i = 2, \dots, n$ (equivalently, for $\widetilde{W}_\theta = \theta I + (1 - \theta)W$, **every** $\theta \in (0, \frac{2}{3}]$ — regardless of whether $\widetilde{W}$ is positive definite, singular, or indefinite!). Then for **every** $0 < \alpha L < 2$ and every $B_1, \dots, B_n \in \mathcal{C}_{1/L}(\mathcal{H})$ with $\mathcal{X}_\star \neq \emptyset$, the diagonal modal Lyapunov matrices
   $$
   P_{\mathrm{ED}, i} := \operatorname{diag}\!\left(1,\; \frac{2}{u_i^2 (2 - u_i^2)}\right) \succ 0 \qquad (u_i^2 := \tilde{\lambda}_i - \lambda_i \in (0, 2)) \tag{66}
   $$
   certify
   $$
   V_k^{\mathrm{ED}} - V_{k+1}^{\mathrm{ED}} \ge \Bigl(\frac{2}{\alpha L} - 1\Bigr)\|\mathbf{g}^k\|^2 + \sum_{i=2}^n \Bigl\|L_{\mathrm{ED}, i}(x_i^k - g_i^k, z_i^k)\Bigr\|^2, \tag{67}
   $$
   proving global convergence of Generalized Exact Diffusion / NIDS for all $0 < \alpha L < 2$! This bound is exact (attained on the consensus mode $i = 1$ by $f_j(x) = \frac{L}{2}\|x\|^2$).
2. **(Exact sharp breakpoint at $\theta = \frac{2}{3}$ / $\tilde{\lambda} = \frac{2 + \lambda}{3}$ and heavy-overshoot degradation):** Whenever some mode satisfies $\tilde{\lambda}_i > \frac{2 + \lambda_i}{3}$ (for $\widetilde{W}_\theta$, whenever $\theta \in (\frac{2}{3}, 1)$):
   - On $\mathcal{C}_{1/L}(\mathcal{H})$, the step-size frontier drops strictly below $2$ to $\min_i h_{\mathcal{C}_{1/L}}^{\mathrm{ED}}(\lambda_i, \tilde{\lambda}_i) < 2$ (sufficient on every $\mathcal{H}$ via $P_i^{\mathrm{ED}} := \frac{1}{\tilde{\lambda}_i} P_i^{\mathrm{EXTRA}}$ from Theorem 1, and exact — necessary and sufficient — matched by 1D quadratics for $\frac{2+\lambda_i}{3} < \tilde{\lambda}_i \le \tilde{\lambda}_{\mathrm{crit}}(\lambda_i)$ and, for $\dim\mathcal{H} \ge 2$, by 2D rotated cocoercive operators for $\tilde{\lambda}_i > \tilde{\lambda}_{\mathrm{crit}}(\lambda_i)$, collapsing to $0$ as $\tilde{\lambda}_i \to 1^-$).
   - On $\nabla\mathcal{F}_{0, L}(\mathcal{H})$, for single-mode networks (and for multi-mode networks inside the Popov uniform region), the exact frontier drops strictly below $2$ to $\frac{2 + \lambda_i + \tilde{\lambda}_i}{2\tilde{\lambda}_i} \in (1, 2)$ (approaching $\frac{3 + \lambda_i}{2} < 2$ as $\tilde{\lambda}_i \to 1^-$, matching 1D homogeneous quadratics).
3. **(Exact algebraic explanation of why indefinite $\widetilde{W}$ preserves $\alpha L < 2$):** Across all of $\mathcal{T}_{\mathrm{Schur}}$, the quadratic discriminant $\Delta(u) = Q_2 u^2 + Q_1 u + Q_0$ from (28) factors explicitly as $\Delta(u) = \bigl(2(1-\tilde{\lambda})(3+\lambda+2s)u + (2+s)^2\bigr)\bigl(2(1-\tilde{\lambda})(3+\lambda-2s)u + (2-s)^2\bigr)$, and the **algebraically largest negative root** $u_+(s) := -\frac{(2+s)^2}{2(1-\tilde{\lambda})(3+\lambda+2s)} < 0$ (the unique negative root when $3 + \lambda \le 2s$, and strictly larger than the second negative root $u_-(s) = -\frac{(2-s)^2}{2(1-\tilde{\lambda})(3+\lambda-2s)}$ whenever $3 + \lambda > 2s$, e.g., at $(\lambda, \tilde{\lambda}) = (-1, -\frac{1}{2})$) yields the exact frequency-domain maximum of the EXTRA transfer function on $\mathcal{T}_{\mathrm{Schur}}$:
   $$
   \max_{\omega \in [0, \pi]} \operatorname{Re} H(e^{i\omega}) = -u_+(s) = \frac{(2 + s)^2}{2(1 - \tilde{\lambda})(3 + \lambda + 2s)}, \qquad s := \sqrt{2 + \lambda + \tilde{\lambda}}. \tag{68}
   $$
   For every indefinite mode $-1 \le \lambda < \tilde{\lambda} < 0$, multiplying (68) by $|\tilde{\lambda}| = -\tilde{\lambda}$ obeys the exact sum-of-squares margin
   $$
   \frac{1}{|\tilde{\lambda}| \max_\omega \operatorname{Re} H(e^{i\omega})} - 2 = \frac{2(s + 1 + \tilde{\lambda})^2}{|\tilde{\lambda}|(2 + s)^2} > 0, \tag{69}
   $$
   proving why the sign flip of $H_{\mathrm{ED}}(z) = \tilde{\lambda} H(z)$ for $\tilde{\lambda} < 0$ **never** violates the centralized $2/L$ barrier!

#### Proof of Theorem 4
1. Fix any mode $(\lambda, \tilde{\lambda}) \in \mathcal{T}_{\mathrm{Schur}}$ with $u^2 = \tilde{\lambda} - \lambda \in (0, 2)$, and let $P_{\mathrm{ED}} = \operatorname{diag}(1, r)$ with $r := \frac{2}{u^2(2 - u^2)} > 0$. By (14), $x^+ = \tilde{\lambda}(x - g) - z$ and $z^+ = u^2 \tilde{\lambda}(x - g) + (1 - u^2) z$ depend on $(x, g)$ solely through $w := x - g$! At $h_0 = 2$, note $x^2 - 2\langle g, x \rangle + \frac{2}{2}\|g\|^2 = \|w\|^2$. Therefore,
   $$
   \Bigl(\|x\|^2 + r\|z\|^2\Bigr) - \Bigl(\|x^+\|^2 + r\|z^+\|^2\Bigr) - \Bigl(2\langle g, x \rangle - \|g\|^2\Bigr) = a_w \|w\|^2 + 2 b_{wz} \langle w, z \rangle + c_z \|z\|^2, \tag{70}
   $$
   where, writing $s_r := r u^2 = \frac{2}{2 - u^2}$,
   $$
   a_w = 1 - \tilde{\lambda}^2(1 + u^2 s_r), \qquad b_{wz} = \tilde{\lambda}\bigl(1 - (1 - u^2) s_r\bigr), \qquad c_z = (2 - u^2) s_r - 1 = 1!
   $$
   The determinant of this $2 \times 2$ quadratic form is identically
   $$
   a_w c_z - b_{wz}^2 = -\tilde{\lambda}^2 s_r^2 + (2 - u^2) s_r - 1 = 1 - \frac{4\tilde{\lambda}^2}{(2 - u^2)^2} = \frac{(2 - u^2 - 2\tilde{\lambda})(2 - u^2 + 2\tilde{\lambda})}{(2 - u^2)^2} = \frac{(2 + \lambda - 3\tilde{\lambda})(2 + \lambda + \tilde{\lambda})}{(2 - u^2)^2}. \tag{71}
   $$
   Since $2 + \lambda + \tilde{\lambda} > 0$ on $\mathcal{T}_{\mathrm{Schur}}$, we have $a_w c_z - b_{wz}^2 \ge 0$ (and hence $a_w = (a_w c_z - b_{wz}^2) + b_{wz}^2 \ge 0$, so (70) is positive semidefinite!) **if and only if** $2 + \lambda - 3\tilde{\lambda} \ge 0 \iff \tilde{\lambda} \le \frac{2 + \lambda}{3}$! For any $0 < h < 2$, adding $(\frac{2}{h} - 1)\|g_i^k\|^2 > 0$ on every mode $i = 1, \dots, n$ yields (67) and global convergence exactly as in Theorem 1.
2. When $\tilde{\lambda}_i > \frac{2 + \lambda_i}{3} > 0$, substituting $\tilde{g}_i^k := \tilde{\lambda}_i g_i^k$ converts (14) identically into the EXTRA recursion (13) with rescaled step size $h_{\mathrm{eff}} := \tilde{\lambda}_i h$! Hence for $\tilde{\lambda}_i > 0$, the exact modal frontier of (ED/NIDS) is precisely $\min\{2,\, \frac{1}{\tilde{\lambda}_i} h_{\mathrm{EXTRA}}(\lambda_i, \tilde{\lambda}_i)\}$ on both $\mathcal{C}_{1/L}$ and $\nabla\mathcal{F}_{0, L}$, with the exact same 1D quadratic / 2D rotated cocoercive sharpness witnesses and Lyapunov matrix $P_i^{\mathrm{ED}} = \frac{1}{\tilde{\lambda}_i} P_i^{\mathrm{EXTRA}}$. Since $\Gamma(\lambda, \frac{2+\lambda}{3}) = \frac{4(1-\lambda)^2}{9} > 0$, the crossover $\frac{1}{\tilde{\lambda}} h_{\mathcal{C}_{1/L}}(\lambda, \tilde{\lambda}) = 2$ occurs strictly inside Regime I at $\frac{2+\lambda+\tilde{\lambda}}{2\tilde{\lambda}} = 2 \iff \tilde{\lambda} = \frac{2 + \lambda}{3}$.
3. For (68)–(69), direct expansion using $s^2 = 2 + \lambda + \tilde{\lambda}$ yields the exact factorization of the discriminant $\Delta(u) = Q_2 u^2 + Q_1 u + Q_0$ from (28) across all of $\mathcal{T}_{\mathrm{Schur}}$:
   $$
   \Delta(u) = \Bigl(2(1 - \tilde{\lambda})(3 + \lambda + 2s)\, u + (2 + s)^2\Bigr)\Bigl(2(1 - \tilde{\lambda})(3 + \lambda - 2s)\, u + (2 - s)^2\Bigr). \tag{72}
   $$
   The first factor always gives the strictly negative root $u_+(s) := -\frac{(2+s)^2}{2(1-\tilde{\lambda})(3+\lambda+2s)} < 0$. When $3 + \lambda - 2s \le 0$, the second factor has either no finite root (when $3+\lambda = 2s$) or a positive root $u_-(s) > 0$, so $u_+(s)$ is the unique negative root. When $3 + \lambda - 2s > 0$ (which includes every indefinite $\tilde{\lambda} \le 0$, e.g., $(\lambda, \tilde{\lambda}) = (-1, -\frac{1}{2})$), **both** roots $u_+(s)$ and $u_-(s) := -\frac{(2-s)^2}{2(1-\tilde{\lambda})(3+\lambda-2s)}$ are strictly negative, with exact gap
   $$
   u_+(s) - u_-(s) = \frac{2 s (\tilde{\lambda} - \lambda)}{(1 - \tilde{\lambda})\bigl((3 + \lambda)^2 - 4 s^2\bigr)} > 0,
   $$
   so $u_-(s) < u_+(s) < 0$ ($u_+(s)$ is always the **algebraically largest negative root**). Now, $\operatorname{Re} H(e^{i\omega}) = \frac{(1-c)(2c-\lambda-\tilde{\lambda})}{D(c)}$ vanishes at $c = 1$, is strictly positive on $(\frac{\lambda+\tilde{\lambda}}{2}, 1)$, and is negative at $c = -1$, so its maximum $M := \max_{\omega \in [0,\pi]} \operatorname{Re} H(e^{i\omega}) > 0$ is attained at an interior point $c_{\max} \in (\frac{\lambda+\tilde{\lambda}}{2}, 1)$. For every $u \in (-M, 0)$, $F_u(c) = D(c)(\operatorname{Re} H(e^{i\omega}) + u)$ is positive at $c_{\max}$ and negative at $c = \pm 1$, hence has two distinct real roots in $(-1, 1)$, so $\Delta(u) > 0$ on the entire interval $(-M, 0)$, while $\Delta(-M) = 0$ (the two roots coalesce at $c_{\max}$). Therefore $-M$ **must be the algebraically largest negative root of $\Delta(u) = 0$**, i.e., $-M = u_+(s)$ unconditionally across all of $\mathcal{T}_{\mathrm{Schur}}$ (whereas when $3 + \lambda - 2s > 0$, the smaller negative root $u_-(s)$ corresponds to a spurious double root $c(u_-(s)) > 1$ outside $[-1, 1]$), proving (68). Finally, substituting $3 + \lambda = s^2 + 1 - \tilde{\lambda}$ yields
   $$
   (1 - \tilde{\lambda})(3 + \lambda + 2s) + \tilde{\lambda}(2 + s)^2 = (1 - \tilde{\lambda})\bigl((s + 1)^2 - \tilde{\lambda}\bigr) + \tilde{\lambda}(s + 2)^2 = (s + 1 + \tilde{\lambda})^2,
   $$
   which is strictly positive on $-1 \le \lambda < \tilde{\lambda} < 0$ since $s + 1 + \tilde{\lambda} > 0 + 1 - 1 = 0$, proving (69). $\square$

---

## 7. Honest Scope, Structural Caveats, and Limitations

To maintain strict mathematical precision, we record five explicit boundaries of our results:
1. **Commuting symmetric doubly stochastic mixing matrices:** Theorems 1–4 assume $W, \widetilde{W} \in \mathbb{S}^n$ commute and satisfy $W\mathbf{1} = \widetilde{W}\mathbf{1} = \mathbf{1}$ with non-consensus eigenvalues in $\mathcal{T}_{\mathrm{Schur}}$. Directed/row-stochastic (push-sum), non-commuting $(W, \widetilde{W})$, and time-varying mixing sequences do not admit a shared orthogonal modal basis and are outside the scope of this work.
2. **Smooth / cocoercive setting (not nonsmooth PG-EXTRA):** Theorems 1–4 treat smooth EXTRA ($\mathbf{B} \in \mathcal{C}_{1/L}$ or $\nabla\mathcal{F}_{\mu, L}$) and smooth Exact Diffusion / NIDS without a nonsmooth proximal term $r(\mathbf{x})$. Extending the overshot Popov frontier (Theorem 2) and indefinite-$\widetilde{W}$ Exact Diffusion diagonal certificate (Theorem 4) to nonsmooth composite PG-EXTRA / proximal NIDS remains open (note that Li–Yan 2021 proved $\frac{5+3\underline{\lambda}}{4L}$ for canonical $\theta = \frac{1}{2}$ PG-EXTRA).
3. **Multi-mode Popov gap for extreme overshooting $\theta \in (\theta_{\mathrm{unif}}(\underline{\lambda}), 1)$:** Theorem 2(a) proves exact closure up to $1 + \frac{\lambda + \tilde{\lambda}}{2}$ for single-mode networks across all $\theta \in (0, 1)$, and Theorem 2(b) proves network-uniform multi-mode closure for all $\theta \in (0, \theta_{\mathrm{unif}}(\underline{\lambda})]$ (e.g., $\theta \le 0.888189$ for $\underline{\lambda} = -1$ and $\theta \le 0.973049$ for $W \succeq 0$). Whether arbitrary multi-mode networks with both $\lambda \approx -1$ and $\lambda_2 \to 1^-$ remain globally convergent on $\nabla\mathcal{F}_{0, L}$ at $\theta \in (\theta_{\mathrm{unif}}(\underline{\lambda}), 1)$ via higher-order Zames–Falb multipliers (beyond 1-step Popov) is left open.
4. **Strongly convex Theorem 3 Popov refinement:** Theorem 3 establishes exact zero-gap Q-linear rates via the Circle Criterion (valid on all of $\mathcal{F}_{\mu, L}$ and all sector-bounded operators) in the optimization-dominated regime where $\rho_\star(\theta)$ is attained without gap; in the extreme heavily overshot Regime II ($\theta$ close to $1$), the Circle Criterion rate can detach from homogeneous quadratics just as in Theorem 1, whereas adding a $\rho$-scaled Popov term could tighten the upper bound on $\nabla\mathcal{F}_{\mu, L}$.
5. **Exact-oracle verification scope:** Our standalone pure-stdlib script `verify.py` runs **185 exact-oracle checks** (0 failed) with **zero floating-point or complex arithmetic in any mathematical check**, zero float/complex AST literals or constructors, and **zero `assert` statements** (safe under `python3 -I -O`; the sole runtime float `1 / 2` appears exclusively inside Section 0 negative control `S0.3f` to verify that `eval_bivariate` rejects float coefficients with `TypeError`), separating three distinct verification layers:
   - *Domain-wide exact polynomial / Bernstein / algebraic proofs:* subdivided $8 \times 8$ bivariate Bernstein positivity and zero-gap semidefiniteness of $P_\rho(c; \lambda)$ across continuous rectangles $[\underline{\lambda}, \lambda_2] \times [-1, 1]$ (both over $\mathbb{Q}$ and over $\mathbb{Q}(\sqrt{D})$ at $(h_\star, \rho_\star)$), affine endpoint Jury stability, the exact 3-term SOS identity certifying the $(\theta, \eta, h) = (\frac{1}{2}, 4, \frac{1}{40})$ slow-mode witness across $[\frac{3}{4}, 1) \times [-1, 1]$, the exact bipartite optimum in $\mathbb{Q}(\sqrt{3})$, the exact cubic brackets for $\theta_{\mathrm{unif}}(\underline{\lambda})$, and the exact canonical radical $\frac{-1 + \sqrt{1717}}{44}$.
   - *Finite-grid exact-arithmetic spot checks (complementing the symbolic proofs in Sections 3–6):* exact rational and $\mathbb{Q}(\sqrt{D})$ `LDL^T` PD/PSD checks of the closed-form Lyapunov matrices $P_{\mathrm{I}}$, $P_{\mathrm{II}}$, $P_{\mathrm{ED}}$, concrete rational $3 \times 3$ time-domain Popov matrices $P_{\mathrm{Pop}}$ and $2 \times 2$ loop-shifted matrices $P_\rho$, initialized-trajectory identities $p(m) = \tilde{\lambda} - \lambda$, 2D rotated cocoercive sharpness witnesses, Popov/discriminant factorizations, and indefinite-$\widetilde{W}$ SOS margins on representative rational parameter grids.
   - *Fixed-horizon exact rational trajectory replays and fail-closed negative controls:* finite-step 2-node and 3-node exact rational dynamical replays (Section 5) and input-validation / fail-closed negative controls (Section 0, including ragged matrices, rejected float coefficients, and invalid Bernstein subdivision counts).

---

## 8. References

1. W. Shi, Q. Ling, G. Wu, and W. Yin (2015), *"EXTRA: An Exact First-Order Algorithm for Decentralized Consensus Optimization"*, *SIAM Journal on Optimization* **25**(2):944–966, DOI `10.1137/14096668X`, `arXiv:1404.6264v4`.
2. W. Shi, Q. Ling, G. Wu, and W. Yin (2015), *"A Proximal Gradient Algorithm for Decentralized Composite Optimization"*, *IEEE Transactions on Signal Processing* **63**(22):6013–6023, DOI `10.1109/TSP.2015.2461520`.
3. K. Yuan, B. Ying, X. Zhao, and A. H. Sayed (2019), *"Exact Diffusion for Distributed Optimization and Learning—Part I: Algorithm Development"*, *IEEE Transactions on Signal Processing* **67**(3):708–723, DOI `10.1109/TSP.2018.2875898`, `arXiv:1702.05122v2`.
4. K. Yuan, B. Ying, X. Zhao, and A. H. Sayed (2019), *"Exact Diffusion for Distributed Optimization and Learning—Part II: Convergence Analysis"*, *IEEE Transactions on Signal Processing* **67**(3):724–739, DOI `10.1109/TSP.2018.2875883`, `arXiv:1702.05142v2`.
5. Z. Li, W. Shi, and M. Yan (2019), *"A Decentralized Proximal-Gradient Method with Network Independent Step-Sizes and Separated Convergence Rates"*, *IEEE Transactions on Signal Processing* **67**(17):4494–4506, DOI `10.1109/TSP.2019.2926022`, `arXiv:1704.07807v2`.
6. Z. Li and M. Yan (2021), *"New convergence analysis of a primal-dual algorithm with large stepsizes"*, *Advances in Computational Mathematics* **47**, Article 9, DOI `10.1007/s10444-020-09840-9`, `arXiv:1711.06785v2`.
7. Y. Li and M. Yan (2021), *"On linear convergence of two decentralized algorithms"*, *Journal of Optimization Theory and Applications* **189**(1):271–290, DOI `10.1007/s10957-021-01833-y`, `arXiv:1906.07225`.
8. S. A. Alghunaim, E. K. Ryu, K. Yuan, and A. H. Sayed (2021), *"Decentralized Proximal Gradient Algorithms With Linear Convergence Rates"*, *IEEE Transactions on Automatic Control* **66**(6):2787–2794, DOI `10.1109/TAC.2020.3009363`, `arXiv:1909.06479v3`.
9. J. Xu, Y. Tian, Y. Sun, and G. Scutari (2021), *"Distributed Algorithms for Composite Optimization: Unified Framework and Convergence Analysis"*, *IEEE Transactions on Signal Processing* **69**:3555–3570, DOI `10.1109/TSP.2021.3086579`, `arXiv:2002.11534v2`.
10. A. Sundararajan, B. Van Scoy, and L. Lessard (2020), *"Analysis and Design of First-Order Distributed Optimization Algorithms over Time-Varying Graphs"*, *IEEE Transactions on Control of Network Systems* **7**(4):1597–1608, DOI `10.1109/TCNS.2020.2988009`, `arXiv:1907.05448v2`.
11. S. Colla and J. M. Hendrickx (2023), *"Automatic Performance Estimation for Decentralized Optimization"*, *IEEE Transactions on Automatic Control* **68**(12):7136–7150, DOI `10.1109/TAC.2023.3251902`, `arXiv:2203.05963v3`.
12. L. Qin and Y. Pu (2025), *"Convergence Analysis of EXTRA in Non-convex Distributed Optimization"*, `arXiv:2503.11104`.
13. S. Colla and J. M. Hendrickx (2026), *"Exploiting Agent Symmetries for Performance Analysis of Distributed Optimization Methods"*, *Open Journal of Mathematical Optimization* **7**, Article 1, pp. 1–42, DOI `10.5802/ojmo.49`.
