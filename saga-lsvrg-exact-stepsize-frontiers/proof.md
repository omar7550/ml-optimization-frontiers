# Exact Step-Size Stability Frontiers, Shifted-Snapshot Lyapunov Theory, and Super-$\frac{1}{L}$ / Super-$\frac{1}{2L}$ Convergence for Loopless SVRG and SAGA

## 1. Problem Formulation, Pedigree, and Summary of Results

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and induced norm $\|\cdot\|$. Consider the finite-sum convex optimization problem
$$\min_{x \in \mathcal{H}} \; f(x) := \frac{1}{n}\sum_{i=1}^n f_i(x), \qquad n \in \mathbb{Z}_{\ge 2}, \tag{P}$$
where each component $f_i \colon \mathcal{H} \to \mathbb{R}$ belongs to $\mathcal{F}_{0, L}(\mathcal{H})$ — the class of convex, Fréchet-differentiable functions with $L$-Lipschitz continuous gradient ($L > 0$) — and the minimizer set $X_\star := \arg\min_{x \in \mathcal{H}} f(x)$ is nonempty, with $x_\star \in X_\star$ and $f_\star := f(x_\star)$. In the strongly convex regime (Theorem 2), we assume in addition that the average objective $f$ belongs to $\mathcal{F}_{\mu, L}(\mathcal{H})$ with $\mu > 0$ ($q := \mu/L \in (0, 1]$, condition number $\kappa := L/\mu = 1/q$), while each individual component $f_i$ is only required to lie in $\mathcal{F}_{0, L}(\mathcal{H})$.

We resolve the exact step-size stability frontiers and sharpest closed-form Lyapunov guarantees for the two flagship single-loop finite-sum variance-reduction methods:

1. **Loopless SVRG (`L-SVRG`)** — introduced in the uniform-memorization framework of **Thomas Hofmann, Aurélien Lucchi, Simon Lacoste-Julien, and Brian McWilliams (2015)** (*NeurIPS 2015*; `arXiv:1506.03662v4`; 135 OpenAlex citations) and popularized in its clean coin-flip form by **Dmitry Kovalev, Samuel Horváth, and Peter Richtárik (2020)** (*ALT 2020*, PMLR 117:451–467; `arXiv:1901.08689v2`; 163 OpenAlex citations), building on the epoch-based SVRG of **Rie Johnson and Tong Zhang (2013)** (*NeurIPS 2013*): given constant step size $\gamma > 0$ ($u := \gamma L > 0$), snapshot refresh probability $p \in (0, 1]$, and initial iterates $(x_0, w_0) \in \mathcal{H}^2$, at each iteration $k \ge 0$ sample $i_k \sim \mathrm{Unif}\{1, \dots, n\}$ independently of a $\mathrm{Bernoulli}(p)$ coin flip and the past $\sigma$-algebra $\mathcal{F}_k$, and set
   $$g_k := \nabla f_{i_k}(x_k) - \nabla f_{i_k}(w_k) + \nabla f(w_k), \qquad x_{k+1} = x_k - \gamma g_k, \qquad w_{k+1} = \begin{cases} x_k & \text{w.p. } p, \\ w_k & \text{w.p. } 1 - p. \end{cases} \tag{L-SVRG}$$
2. **SAGA** — introduced by **Aaron Defazio, Francis Bach, and Simon Lacoste-Julien (2014)** (*NeurIPS 2014*; `arXiv:1407.0202v3`; 1,076 OpenAlex citations): given $\gamma > 0$ ($u := \gamma L > 0$), $x_0 \in \mathcal{H}$, and table points $\phi_1^0, \dots, \phi_n^0 \in \mathcal{H}$ (canonically $\phi_i^0 = x_0$), at each iteration $k \ge 0$ sample $i_k \sim \mathrm{Unif}\{1, \dots, n\}$ independently of $\mathcal{F}_k$ and set
   $$g_k := \nabla f_{i_k}(x_k) - \nabla f_{i_k}(\phi_{i_k}^k) + \frac{1}{n}\sum_{j=1}^n \nabla f_j(\phi_j^k), \qquad x_{k+1} = x_k - \gamma g_k, \qquad \phi_j^{k+1} = \begin{cases} x_k & j = i_k, \\ \phi_j^k & j \neq i_k. \end{cases} \tag{SAGA}$$

### Prior State of the Art and Open Gaps

Throughout, theorem and lemma references for prior papers follow the published and arXiv editions cited below:
- **L-SVRG step sizes and rates:** Hofmann et al. (`arXiv:1506.03662v4`, Theorem 1 and Corollary 3) required $\gamma < \frac{1}{4L}$ (giving rate $\min\{\frac{1}{3} p, \frac{\mu}{5L}\}$ at $\gamma = \frac{1}{5L}$). Kovalev, Horváth, and Richtárik (`arXiv:1901.08689v2`, Lemma 3.4 and Theorem 3.5; *ALT 2020*, PMLR 117:451–467) proved linear convergence under $f \in \mathcal{F}_{\mu, L}, f_i \in \mathcal{F}_{0, L}$ for $\gamma \le \frac{1}{6L}$, obtaining contraction factor $\rho_{\mathrm{KHR}} = \min\{\frac{\mu}{6L}, \frac{p}{2}\}$ and iteration complexity $\max\{2n, 6\kappa\}\log\frac{1}{\varepsilon}$ at $p = 1/n$. Qian, Qu, and Richtárik (*JMLR* **22**(112):1–47, 2021; `arXiv:1906.01481v1`, Theorems 3.1 and 4.1) similarly required $\gamma \le \frac{1}{6L}$ (strongly convex) and $\gamma \le \frac{1}{8L}$ (convex). **Morin and Giselsson** (*J. Optim. Theory Appl.* **205**(3), article 58, 2025; DOI `10.1007/s10957-025-02671-y`, Theorem 4.2 and Corollary 5.2) analyzed uniformly sampled strongly convex L-SVRG up to the curvature-dependent step-size ceiling $\gamma < \frac{2}{(4 - 3\mu/L)L}$ (which exceeds $\frac{1}{L}$ only when $\mu/L > \frac{2}{3}$, and yields an explicit rate that can exceed $\rho_\star$ at large $q$, e.g., $p = 1, q = \frac{9}{10}$). Most recently, Fareed and Lodhi (`arXiv:2611.32751v1`, November 2026, Theorem 1) used $\gamma = \frac{1}{8L}$ with rate $\min\{\frac{\mu}{8L}, \frac{p}{2}\}$. None of these analyses broke $\gamma = \frac{1}{L}$ across all $\mu \ge 0$ (in particular for convex $\mu = 0$ or small $q = \mu/L \le \frac{2}{3}$), and the exact step-size stability frontier of (L-SVRG) over $\mathcal{F}_{0, L}(\mathcal{H})$ uniformly across finite-sum sizes $n$ remained unknown.
- **SAGA step sizes and sharpness:** Defazio, Bach, and Lacoste-Julien (`arXiv:1407.0202v3`, Theorem 2) proved convex ($\mu = 0$) ergodic convergence of (SAGA) at $\gamma = \frac{1}{3L}$, and strongly convex linear convergence at $\gamma = \frac{1}{2(\mu n + L)}$ (Theorem 1 and Corollary 1) and $\gamma = \frac{1}{3L}$ (rate $\min\{\frac{1}{4n}, \frac{\mu}{3L}\}$). Gazagnadou, Gower, and Salmon (`arXiv:1902.00071v3`, Theorem 1, Eq. (14)) gave step size $\gamma = \frac{1}{4 L_{\max} + n\mu}$ at mini-batch $b = 1$ (without additional regularization, reducing to $\frac{1}{4L}$ as $\mu \to 0$). Hu, Seiler, and Rantzer (COLT 2017; `arXiv:1706.08141v1`, Corollary 3, items 1–2) proved linear convergence of (SAGA) via jump-system LMIs for strongly convex $f$ ($m > 0$) on the open range $0 < \gamma < \frac{1}{2L}$ (at $\gamma = \frac{1}{2L}$ their contraction factor vanishes). **Morin and Giselsson** (*Numer. Algorithms* **91**(2):749–772, 2022; DOI `10.1007/s11075-022-01280-4`, Theorem 3.8) proved convex ($\mu = 0$) SAGA convergence on $0 < \gamma < \frac{1}{2L}$ with an $O(1/k)$ best-iterate objective bound in Euclidean space. Zhu, Heath, and Mitra (`arXiv:2602.05304v2`, 21 May 2026, Theorem 3.9 for SAG/SAGA and Theorem 4.1 for IAG) analyzed SAG/SAGA/IAG at $\gamma = \frac{1}{16 L \tau}$. Neither convex ($\mu = 0$) convergence strictly beyond $\frac{1}{2L}$ for finite $n \ge 2$ nor the exact $1$-active quadratic step-size ceiling of (SAGA) as a function of $n$ had been established.

### Summary of Main Theorems

- **Theorem 1 (Exact Necessary and Sufficient Nonlinear Stability Frontier of L-SVRG across All $p \in (0, 1]$):**
  Define
  $$u_{\mathrm{LSVRG}}^\star(p) := 1 - \frac{3}{2} p + \sqrt{2 p (1 + p)} \in \Bigl(1,\; \frac{3}{2}\Bigr] \qquad \forall p \in (0, 1].$$
  1. *(Zero-slack shifted-snapshot Lyapunov identity and global Hilbert-space $O(1/K)$ convergence):* For every $p \in (0, 1]$, every $n \ge 1$, every collection $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ on any real Hilbert space $\mathcal{H}$, and every $0 < u = \gamma L < u_{\mathrm{LSVRG}}^\star(p)$, the shifted-snapshot Lyapunov potential
     $$V_k(\theta) := (1 - \theta)\|x_k - x_\star\|^2 + \theta\Bigl\|x_k - w_k + \frac{\gamma}{2\theta}\nabla f(w_k)\Bigr\|^2 + 2 c\bigl(f(w_k) - f_\star\bigr) - \beta \|\nabla f(w_k)\|^2$$
     with $c = \frac{\gamma(2\theta(1 - p) + p)}{2 p}$, $\beta = \frac{\gamma^2(2\theta(1 - p) + p)}{4 p \theta}$, and any $\theta \in \bigl(\max\{\frac{u}{2}, \theta_{\min}(p, u)\},\; 1\bigr)$ satisfies $V_k(\theta) \ge (1 - \theta)\|x_k - x_\star\|^2 + \frac{2\theta(1 - p) + p}{p}\gamma(1 - \frac{u}{2\theta})(f(w_k) - f_\star) \ge 0$ and
     $$\mathbb{E}\bigl[V_{k+1}(\theta) \mid \mathcal{F}_k\bigr] + 2(1 - \theta)\gamma\bigl(f(x_k) - f_\star\bigr) \le V_k(\theta).$$
     Hence $\mathbb{E}[f(\bar{x}_K) - f_\star] \le \frac{V_0(\theta)}{2(1 - \theta)\gamma K}$ (for $\bar{x}_K := \frac{1}{K}\sum_{k=0}^{K-1} x_k$) and $\sup_{k \ge 0} \mathbb{E}[\|x_k - x_\star\|^2] \le \frac{V_0(\theta)}{1 - \theta} < \infty$ across the **entire** open frontier $0 < \gamma L < u_{\mathrm{LSVRG}}^\star(p)$ — strictly exceeding $\gamma = \frac{1}{L}$ for every $p \in (0, 1]$ and improving Kovalev–Horváth–Richtárik's $\frac{1}{6L}$ ceiling by $6\times$ to $9\times$.
  2. *(Exact necessity over varying finite-sum sizes $n$, canonical-initialization exponential divergence, and boundary last-iterate non-convergence):* For every $p \in (0, 1]$ and every $u > u_{\mathrm{LSVRG}}^\star(p)$, there exists an explicit 1D Bernoulli-quadratic finite sum (with $n$ allowed to vary: $m$ copies of $\frac{L}{2} x^2$ and $n - m$ copies of $0$, unique minimizer $x_\star = 0$) whose exact $3 \times 3$ second-moment transition matrix $M_{\mathrm{LSVRG}}(m/n, p, u)$ has $\det(I_3 - M_{\mathrm{LSVRG}}) < 0$, forcing a real eigenvalue $\rho > 1$ with a strictly positive definite $2 \times 2$ adjoint eigenmatrix $Q_\star \succ 0$ and exponential mean-square divergence $\limsup_{k \to \infty} \mathbb{E}[x_k^2]^{1/k} \ge \rho > 1$ from **every** nonzero deterministic initialization $(x_0, w_0) \neq (0, 0)$ (including the canonical initialization $w_0 = x_0 \neq 0$). At every exact boundary point $(p, u_{\mathrm{LSVRG}}^\star(p))$ where $x^\star(p) := \frac{\sqrt{2p/(1+p)}}{u_{\mathrm{LSVRG}}^\star(p)} \in \mathbb{Q}$ (for example $p = 1, u^\star = \frac{3}{2}, n = 3, m = 2$, and $p = \frac{1}{7}, u^\star = \frac{19}{14}, n = 19, m = 7$), $\rho(M_{\mathrm{LSVRG}}) = 1$, giving an explicit strictly positive definite stationary covariance $\Sigma^\star \succ 0$ and strict failure of **last-iterate** mean-square convergence ($\limsup_{k \to \infty} \mathbb{E}[x_k^2] > 0$) from every nonzero deterministic initialization (while retaining bounded second moments and $O(1/K)$ ergodic objective decay; when $x^\star(p) \notin \mathbb{Q}$, rational fractions $m/n \to x^\star(p)$ establish sharpness of the supremum over $n$ within this 1D family).

- **Theorem 2 (Strongly Convex L-SVRG — All-$q$ Feasible Step-Size Interval Beyond $\frac{1}{L}$ and Named Rate Comparisons):**
  Assume $f_i \in \mathcal{F}_{0, L}(\mathcal{H})$ for all $i \in \{1, \dots, n\}$ and $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ with $\mu > 0$, $q := \mu/L \in (0, 1]$, and let $V_k(\theta; c, \beta_{\mathrm{eq}})$ denote the $\rho$-dependent shifted-snapshot potential (4.1)–(4.4).
  1. *(Closed-form all-$(p, q)$ linear contraction at $\gamma = \frac{1}{2L}$):* For **every** $(p, q) \in (0, 1]^2$, taking $\gamma = \frac{1}{2L}$, $\theta = \frac{1}{2}$, and
     $$\rho_\star(p, q) := \min\left\{\frac{p}{2},\;\; \frac{p q}{p + q}\right\}$$
     certifies $\mathbb{E}[V_{k+1}(\frac{1}{2}; c, \beta_{\mathrm{eq}}) \mid \mathcal{F}_k] \le (1 - \rho_\star(p, q)) V_k(\frac{1}{2}; c, \beta_{\mathrm{eq}})$ via an exact $3 \times 3$ Schur identity $N(p, t p) = p^2[2(1 - t)(4 - t) - p t(2 - t^2)] \ge \frac{21}{8} p^2 > 0$ ($t := \rho_\star/p \le \frac{1}{2}$), yielding $\mathbb{E}[\|x_k - x_\star\|^2] \le 2 V_0(\frac{1}{2}; c, \beta_{\mathrm{eq}})(1 - \rho_\star)^k$ and iteration complexity $\max\{2n, n + \kappa\}\log\frac{1}{\varepsilon}$ at $p = 1/n$. This **strictly dominates** Kovalev–Horváth–Richtárik (`arXiv:1901.08689v2`, Theorem 3.5, $\min\{\frac{q}{6}, \frac{p}{2}\}$) for all $q < 3p$ (by up to $6\times$ as $q/p \to 0^+$), Hofmann et al. (`arXiv:1506.03662v4`, Corollary 3, $\min\{\frac{q}{5}, \frac{p}{3}\}$) everywhere on $(0, 1]^2$ (by up to $5\times$ in $q$ and $1.5\times$ in $p$), and Fareed–Lodhi (`arXiv:2611.32751v1`, Theorem 1, $\min\{\frac{q}{8}, \frac{p}{2}\}$) by up to $8\times$ (while noting that Morin & Giselsson 2025 Theorem 4.2 / Corollary 5.2 yields a faster rate in large-$q$ regimes such as $p = 1, q = \frac{9}{10}$).
  2. *(Exact all-$(p, u, q)$ contraction criterion across the full frontier, including $\gamma = \frac{1}{L}$ and $\gamma > \frac{1}{L}$ for every $q > 0$):* For every $p \in (0, 1]$, **every** $q \in (0, 1]$, and every $0 < u < u_{\mathrm{LSVRG}}^\star(p)$, an explicit 4-inequality rational Schur criterion certifies $\mathbb{E}[V_{k+1}(\theta; c, \beta_{\mathrm{eq}})] \le (1 - \rho) V_k(\theta; c, \beta_{\mathrm{eq}})$ with $\rho > 0$ — proving global nonlinear linear convergence **at and strictly beyond $\gamma = \frac{1}{L}$** across all $q > 0$ (extending past Morin & Giselsson 2025's curvature-dependent $\frac{2}{(4 - 3q)L}$ ceiling for all $q \le \frac{2}{3}$, and explicitly achieving $\rho = \frac{83}{1000} = 1.66 q \approx 9.96\times \rho_{\mathrm{KHR}}$ at $p = \frac{1}{2}, q = \frac{1}{20}, u = 1$, and $\rho = \frac{84}{1000} = 1.68 q \approx 10.08\times \rho_{\mathrm{KHR}}$ at $p = \frac{1}{2}, q = \frac{1}{20}, u = \frac{11}{10}$).

- **Theorem 3 (Exact $1$-Active Quadratic Stability Frontier of SAGA, the Golden-Ratio Conjugate Ceiling $\varphi^{-1}$, and Quantitative L-SVRG vs. SAGA Separation):**
  For every integer $n \ge 2$, on the $1$-active 1D quadratic finite sum $f_1(x) = \frac{L}{2} x^2$, $f_2(x) = \dots = f_n(x) = 0$ ($x_\star = 0$):
  1. The exact $3 \times 3$ second-moment operator $M_{\mathrm{SAGA}}(n, u)$ satisfies the closed-form identity
     $$\det\bigl(I_3 - M_{\mathrm{SAGA}}(n, u)\bigr) = \frac{u}{n^5}\Bigl[2n^2 - n(2n - 1) u - (2n - 1)(n - 1) u^2\Bigr],$$
     whose unique positive root is
     $$u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) := \frac{n}{2(n - 1)}\left(\sqrt{\frac{10n - 9}{2n - 1}} - 1\right) \xrightarrow{n \to \infty} \frac{\sqrt{5} - 1}{2} = \varphi^{-1} \approx 0.618034.$$
  2. *(Exact stability trichotomy on the $1$-active quadratic family):* For every $0 < u < u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, $\rho(M_{\mathrm{SAGA}}(n, u)) < 1$ (exponential mean-square convergence, excluding any earlier negative or complex unit-circle crossing); at $u = u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, $\rho(M_{\mathrm{SAGA}}(n, u)) = 1$, yielding an explicit strictly positive definite stationary covariance $\Sigma^\star \succ 0$ and strict failure of last-iterate mean-square convergence $\limsup_{k \to \infty} \mathbb{E}[x_k^2] > 0$ from every nonzero deterministic initialization; and for every $u > u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, $\det(I_3 - M_{\mathrm{SAGA}}) < 0$ yields a real eigenvalue $\rho > 1$ with a strictly positive definite adjoint eigenmatrix $Q_\star \succ 0$, forcing exponential mean-square divergence $\limsup_{k \to \infty} \mathbb{E}[x_k^2]^{1/k} \ge \rho > 1$ from **every** nonzero deterministic initialization $(x_0, \phi_1^0) \neq (0, 0)$ (including canonical $\phi_i^0 = x_0 \neq 0$). In particular, $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$ is the exact stability threshold for the $1$-active 1D quadratic family and an upper bound on the universal SAGA stability threshold over $\mathcal{F}_{0, L}(\mathcal{H})$.
  3. *(Exact all-$n$ L-SVRG vs. SAGA step-size separation):* For every $n \ge 2$,
     $$u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) < 1 < u_{\mathrm{LSVRG}}^\star(1/n), \qquad \lim_{n \to \infty} \frac{u_{\mathrm{LSVRG}}^\star(1/n)}{u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)} = \varphi = \frac{1 + \sqrt{5}}{2} \approx 1.618034.$$
     Thus, on the entire open band $\gamma L \in \bigl(u_{\mathrm{SAGA}}^{\mathrm{quad}}(n),\; u_{\mathrm{LSVRG}}^\star(1/n)\bigr)$ (which contains $\gamma = \frac{1}{L}$ for every $n \ge 2$), L-SVRG with $p = 1/n$ converges globally on all $L$-smooth convex finite sums in any real Hilbert space while SAGA diverges exponentially even on a 1D quadratic.

- **Theorem 4 (Variance-Cancelling Nonlinear Convergence of Convex SAGA Strictly Beyond $\frac{1}{2L}$ for Every Finite $n \ge 2$):**
  For every integer $n \ge 2$, every collection $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ on any real Hilbert space $\mathcal{H}$ (with zero strong convexity $\mu = 0$), and every step size satisfying
  $$0 < \gamma L < u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) := \frac{2 n^2 - 6 n + 3 + \sqrt{12 n^2 - 20 n + 9}}{4(n - 1)^2} > \frac{1}{2},$$
  the variance-cancelling Lyapunov potential
  $$V_k^{\mathrm{SAGA}} := \|x_k - x_\star\|^2 + 2 c\,\Phi_k - \beta \|\bar{v}_k\|^2, \qquad \Phi_k := \frac{1}{n}\sum_{i=1}^n D_{f_i}(\phi_i^k, x_\star), \quad \bar{v}_k := \frac{1}{n}\sum_{i=1}^n \nabla f_i(\phi_i^k),$$
  with explicit parameters $(s, a, c/\gamma, L\beta/\gamma)$ given as rational functions of $(n, u)$ (hence rational values for every rational normalized step size $u = \gamma L$) satisfying $0 \le L\beta < c$ obeys $V_k^{\mathrm{SAGA}} \ge \|x_k - x_\star\|^2 + 2(c - L\beta)\Phi_k \ge 0$ and
  $$\mathbb{E}\bigl[V_{k+1}^{\mathrm{SAGA}} \mid \mathcal{F}_k\bigr] + \delta_{\mathrm{SAGA}}(n, u)\bigl(f(x_k) - f_\star\bigr) \le V_k^{\mathrm{SAGA}}$$
  with explicit $\delta_{\mathrm{SAGA}}(n, u) > 0$, proving $\mathbb{E}[f(\bar{x}_K) - f_\star] = O(1/K)$ and $\sup_{k \ge 0} \mathbb{E}[\|x_k - x_\star\|^2] \le V_0^{\mathrm{SAGA}} < \infty$. In particular, convex SAGA strictly advances past the uniform $\frac{1}{2L}$ ceiling of Morin–Giselsson (2022, Theorem 3.8) and Defazio–Bach–Lacoste-Julien's $\frac{1}{3L}$ bound for every finite $n \ge 2$ (yielding $u_{\mathrm{SAGA}}^{\mathrm{nl}}(2) = \frac{\sqrt{17} - 1}{4} \approx 0.780776$, $u_{\mathrm{SAGA}}^{\mathrm{nl}}(3) = \frac{3 + \sqrt{57}}{16} \approx 0.659365$, exact rational $u_{\mathrm{SAGA}}^{\mathrm{nl}}(4) = \frac{11}{18} \approx 0.611111$, and $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) = \frac{1}{2} + \frac{\sqrt{3} - 1}{2n} + O(n^{-2})$ as $n \to \infty$; uniformly for all $n \ge 2$ at $\beta = 0$, $0 < \gamma L < \frac{1}{2}$ holds with $\delta = \frac{2\gamma(1 - 2\gamma L)}{1 - \gamma L}$).

### Honest Scope Boundaries

- **Exactness vs. remaining open gap for SAGA:** Theorem 1 completely closes the step-size stability frontier of **L-SVRG** with zero gap between 1D quadratics (with $n$ allowed to vary) and general Hilbert-space $L$-smooth convex functions. For **SAGA**, Theorems 3 and 4 tightly bracket the nonlinear stability threshold for every $n \ge 2$ inside $\bigl[u_{\mathrm{SAGA}}^{\mathrm{nl}}(n),\; u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)\bigr]$, which narrows to $\bigl[\frac{1}{2},\; \frac{\sqrt{5} - 1}{2}\bigr]$ as $n \to \infty$. Whether the exact nonlinear convex SAGA threshold equals $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$ or lies strictly below it remains open; numerical SDP exploration with full table-point coupling $(\phi_i^k, \nabla f_i(\phi_i^k))$ suggests values above $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n)$ for small $n$ (e.g., $\approx 0.875$ at $n = 2$) while remaining below $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$.
- **Exactness of the verifier:** All algebraic identities, matrix factorizations, and positivity criteria in `verify.py` are verified over exact rational arithmetic (`fractions.Fraction`, zero floats) via a self-contained multivariate polynomial ring over $\mathbb{Q}$ (certifying the underlying identities for **all** parameter values symbolically), complemented by exact rational $LDL^\top$ and quadratic-field boundary checks across dense parameter grids, finite-time second-moment trajectory corroboration from canonical initialization, and adversarial negative controls.

---

## 2. Preliminaries: Smooth Convex Interpolation, Exact Variance Decompositions, and Cone-Adjoint Divergence

### Lemma 2.1 (Averaged Bregman Interpolation and Exact Variance Identities)
Let $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ ($L > 0$), $f := \frac{1}{n}\sum_{i=1}^n f_i$, and $x_\star \in X_\star$ (so $\nabla f(x_\star) = 0$). For any $x \in \mathcal{H}$ and any points $y_1, \dots, y_n \in \mathcal{H}$, define the shifted component gradients
$$u_i := \nabla f_i(x) - \nabla f_i(x_\star), \qquad v_i := \nabla f_i(y_i) - \nabla f_i(x_\star),$$
their averages $\bar{u} := \frac{1}{n}\sum_{i=1}^n u_i = \nabla f(x)$, $\bar{v} := \frac{1}{n}\sum_{i=1}^n v_i$, and their centered residuals $\tilde{u}_i := u_i - \bar{u}$, $\tilde{v}_i := v_i - \bar{v}$, with $\tilde{U} := \frac{1}{n}\sum_{i=1}^n \|\tilde{u}_i\|^2$, $\tilde{V} := \frac{1}{n}\sum_{i=1}^n \|\tilde{v}_i\|^2$, and $\tilde{D} := \frac{1}{n}\sum_{i=1}^n \|\tilde{u}_i - \tilde{v}_i\|^2$. Let $D_{f_i}(a, b) := f_i(a) - f_i(b) - \langle \nabla f_i(b), a - b \rangle$ denote the Bregman divergence of $f_i$, and set
$$F_x := f(x) - f_\star = \frac{1}{n}\sum_{i=1}^n D_{f_i}(x, x_\star), \qquad F_y := \frac{1}{n}\sum_{i=1}^n D_{f_i}(y_i, x_\star).$$
Then:
1. *(Exact variance identity for $g := \nabla f_{i_k}(x) - \nabla f_{i_k}(y_{i_k}) + \frac{1}{n}\sum_{j=1}^n \nabla f_j(y_j)$ with $i_k \sim \mathrm{Unif}\{1, \dots, n\}$):* Since $\frac{1}{n}\sum_{j=1}^n \nabla f_j(x_\star) = \nabla f(x_\star) = 0$, we have $g = u_{i_k} - v_{i_k} + \bar{v} = \bar{u} + (\tilde{u}_{i_k} - \tilde{v}_{i_k})$, so $\mathbb{E}[g] = \bar{u}$ and
   $$\mathbb{E}\bigl[\|g\|^2\bigr] = \|\bar{u}\|^2 + \tilde{D}, \qquad \frac{1}{n}\sum_{i=1}^n \|u_i - v_i\|^2 = \|\bar{u} - \bar{v}\|^2 + \tilde{D}. \tag{2.1}$$
2. *(Coercivity and Bregman interpolation to $x_\star$):*
   $$\mathcal{I}_1 := F_x - \frac{1}{2L}\bigl(\|\bar{u}\|^2 + \tilde{U}\bigr) \ge 0, \qquad \mathcal{I}_2 := F_y - \frac{1}{2L}\bigl(\|\bar{v}\|^2 + \tilde{V}\bigr) \ge 0, \tag{2.2}$$
   $$\mathcal{I}_3 := \langle \bar{u}, x - x_\star \rangle - F_x - \frac{1}{2L}\bigl(\|\bar{u}\|^2 + \tilde{U}\bigr) \ge 0. \tag{2.3}$$
   In particular, $F_y \ge \frac{1}{2L}\|\bar{v}\|^2$.
3. *(Common-snapshot interpolation when $y_1 = \dots = y_n = w$, so $F_y = F_w := f(w) - f_\star$ and $\bar{v} = \nabla f(w)$):* Setting $d := x - w$,
   $$\mathcal{I}_5 := F_x - F_w - \langle \bar{v}, d \rangle - \frac{1}{2L}\bigl(\|\bar{u} - \bar{v}\|^2 + \tilde{D}\bigr) \ge 0, \tag{2.4}$$
   $$\mathcal{I}_6 := F_w - F_x + \langle \bar{u}, d \rangle - \frac{1}{2L}\bigl(\|\bar{u} - \bar{v}\|^2 + \tilde{D}\bigr) \ge 0. \tag{2.5}$$
4. *(Strong convexity of $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$):* When $f$ is $\mu$-strongly convex ($\mu \ge 0$),
   $$\mathcal{S}_1 := F_x - \frac{\mu}{2}\|x - x_\star\|^2 \ge 0, \qquad \mathcal{S}_3 := \langle \bar{u}, x - x_\star \rangle - F_x - \frac{\mu}{2}\|x - x_\star\|^2 \ge 0. \tag{2.6}$$

**Proof.** For each $f_i \in \mathcal{F}_{0, L}(\mathcal{H})$, the classical smooth-convex co-coercivity identity $D_{f_i}(a, b) \ge \frac{1}{2L}\|\nabla f_i(a) - \nabla f_i(b)\|^2$ holds for all $a, b \in \mathcal{H}$. Applying it to $(x, x_\star)$, $(y_i, x_\star)$, $(x_\star, x)$, $(x, w)$, and $(w, x)$, averaging over $i = 1, \dots, n$, and using the exact bias-variance decomposition $\frac{1}{n}\sum_{i=1}^n \|a_i\|^2 = \|\bar{a}\|^2 + \frac{1}{n}\sum_{i=1}^n \|a_i - \bar{a}\|^2$ yields (2.1)–(2.5) immediately. Part (2.6) is the definition of $\mu$-strong convexity of $f$ applied at $(x, x_\star)$ and $(x_\star, x)$ using $\nabla f(x_\star) = 0$. $\square$

### Lemma 2.2 (Positive-Cone Adjoint Criterion for Universal Deterministic Divergence and Boundary Non-Convergence)
Let $A_1, \dots, A_r \in \mathbb{R}^{2 \times 2}$ be real matrices with probabilities $\pi_1, \dots, \pi_r > 0$ ($\sum_{j=1}^r \pi_j = 1$), and consider the random linear recurrence $z_{k+1} = A_{\xi_k} z_k$ ($\xi_k \sim \pi$ i.i.d.) on $\mathbb{R}^2$. Define the second-moment operator $\mathcal{T}(\Sigma) := \sum_{j=1}^r \pi_j A_j \Sigma A_j^\top$ and its Hilbert–Schmidt adjoint $\mathcal{T}^\star(Q) := \sum_{j=1}^r \pi_j A_j^\top Q A_j$ on the $3$-dimensional space $\mathbb{S}^2$ of symmetric $2 \times 2$ matrices, represented in coordinates $s(\Sigma) := (\Sigma_{11}, \Sigma_{12}, \Sigma_{22})^\top \in \mathbb{R}^3$ by a matrix $M \in \mathbb{R}^{3 \times 3}$. Assume that:
1. $A_1, \dots, A_r$ share **no** common $1$-dimensional invariant subspace in $\mathbb{R}^2$ (equivalently, no nonzero $v \in \mathbb{R}^2$ is an eigenvector of all $A_j$ simultaneously);
2. The second component obeys the scalar moving-average recursion $\mathbb{E}[(z_{k+1}^{(2)})^2] = (1 - \alpha)\mathbb{E}[(z_k^{(2)})^2] + \alpha\,\mathbb{E}[(z_k^{(1)})^2]$ for some $\alpha \in (0, 1]$.

Let $\rho := \rho(M) = \rho(\mathcal{T}) = \rho(\mathcal{T}^\star)$. Then:
1. *(Strictly positive definite adjoint eigenmatrix):* $\rho$ is an eigenvalue of $\mathcal{T}^\star$ with a **strictly positive definite** eigenmatrix $Q_\star \in \mathbb{S}_{++}^2$ satisfying $\mathcal{T}^\star(Q_\star) = \rho Q_\star$.
2. *(Exponential divergence for $\det(I_3 - M) < 0$):* If $\det(I_3 - M) < 0$, then $\rho > 1$, and for **every** nonzero deterministic initial vector $z_0 \in \mathbb{R}^2 \setminus \{0\}$,
   $$\limsup_{k \to \infty} \mathbb{E}\bigl[(z_k^{(1)})^2\bigr]^{1/k} \ge \rho > 1, \qquad \text{so } \sup_{k \ge 0} \mathbb{E}\bigl[(z_k^{(1)})^2\bigr] = +\infty.$$
3. *(Strict non-convergence at $\rho = 1$):* If $\rho = 1$, then for **every** nonzero deterministic initial vector $z_0 \in \mathbb{R}^2 \setminus \{0\}$, $\limsup_{k \to \infty} \mathbb{E}[(z_k^{(1)})^2] > 0$.

**Proof.**
1. Because $\mathcal{T}^\star$ maps the proper, closed, self-dual cone $\mathbb{S}_+^2$ into itself, the finite-dimensional Krein–Rutman / Birkhoff–Vandergraft theorem ensures that $\rho = \rho(\mathcal{T}^\star)$ is an eigenvalue of $\mathcal{T}^\star$ with a nonzero eigenmatrix $Q_\star \in \mathbb{S}_+^2 \setminus \{0\}$. Suppose for contradiction that $Q_\star$ is singular, so there exists $v \in \mathbb{R}^2 \setminus \{0\}$ with $Q_\star v = 0$. Since $\pi_j > 0$ and $Q_\star \succeq 0$,
   $$0 = \rho\, v^\top Q_\star v = v^\top \mathcal{T}^\star(Q_\star) v = \sum_{j=1}^r \pi_j (A_j v)^\top Q_\star (A_j v) \implies Q_\star (A_j v) = 0 \quad \forall j \in \{1, \dots, r\}.$$
   Hence $\ker(Q_\star)$ is a nontrivial proper subspace ($1$-dimensional, since $Q_\star \neq 0$) invariant under every $A_j$, contradicting hypothesis (1). Thus $Q_\star \succ 0$.
2. Let $P(\lambda) := \det(\lambda I_3 - M)$. Since $P$ is monic cubic, $\lim_{\lambda \to +\infty} P(\lambda) = +\infty$, while $P(1) = \det(I_3 - M) < 0$. By the intermediate value theorem, $M$ has a real eigenvalue $\lambda_1 > 1$, so $\rho \ge \lambda_1 > 1$. Because $Q_\star \succ 0$, there exist $0 < c_{\min} \le c_{\max}$ with $c_{\min} \|z\|^2 \le z^\top Q_\star z \le c_{\max} \|z\|^2$ for all $z \in \mathbb{R}^2$. By induction,
   $$\mathbb{E}\bigl[z_k^\top Q_\star z_k\bigr] = z_0^\top (\mathcal{T}^\star)^k(Q_\star) z_0 = \rho^k (z_0^\top Q_\star z_0) \ge c_{\min} \|z_0\|^2 \rho^k,$$
   so $a_k + b_k \ge C_0 \rho^k$, where $a_k := \mathbb{E}[(z_k^{(1)})^2]$, $b_k := \mathbb{E}[(z_k^{(2)})^2]$, and $C_0 := \frac{c_{\min}}{c_{\max}}\|z_0\|^2 > 0$. By hypothesis (2), $b_k = (1 - \alpha)^k b_0 + \alpha \sum_{j=0}^{k-1} (1 - \alpha)^{k-1-j} a_j$. If $\limsup_{k \to \infty} a_k^{1/k} < \rho$, pick $r \in (\max\{\limsup a_k^{1/k}, 1 - \alpha\}, \rho)$ and $C_1 > 0$ with $a_j \le C_1 r^j$ for all $j \ge 0$; then $b_k \le (1 - \alpha)^k b_0 + \frac{\alpha C_1}{r - (1 - \alpha)} r^k = O(r^k)$, contradicting $a_k + b_k \ge C_0 \rho^k$.
3. If $\rho = 1$, then $a_k + b_k \ge C_0 > 0$ for all $k \ge 0$. If $a_k \to 0$, then the geometric moving average $b_k = (1 - \alpha)^k b_0 + \alpha \sum_{j=0}^{k-1} (1 - \alpha)^{k-1-j} a_j$ also converges to $0$ (since $0 \le 1 - \alpha < 1$), contradicting $a_k + b_k \ge C_0 > 0$. Hence $\limsup_{k \to \infty} a_k > 0$. $\square$

---

## 3. Theorem 1: Exact Necessary and Sufficient Nonlinear Stability Frontier of L-SVRG

### Theorem 1 (Complete Characterization of L-SVRG Stability across All $p \in (0, 1]$)
For every $p \in (0, 1]$, define the threshold
$$u_{\mathrm{LSVRG}}^\star(p) := 1 - \frac{3}{2} p + \sqrt{2 p (1 + p)}. \tag{3.1}$$
Then $u_{\mathrm{LSVRG}}^\star$ is strictly increasing on $(0, 1]$ with $\lim_{p \to 0^+} u_{\mathrm{LSVRG}}^\star(p) = 1$ and $u_{\mathrm{LSVRG}}^\star(1) = \frac{3}{2}$ (in particular, $1 < u_{\mathrm{LSVRG}}^\star(p) \le \frac{3}{2} < 2$ for every $p \in (0, 1]$). Furthermore:

- **(a) Zero-slack shifted-snapshot Lyapunov identity ($\theta \in (0, 1]$):** For any $\theta \in (0, 1]$, define the shifted-snapshot Lyapunov potential
  $$V_k(\theta) := (1 - \theta)\|x_k - x_\star\|^2 + \theta\Bigl\|x_k - w_k + \frac{\gamma}{2\theta}\nabla f(w_k)\Bigr\|^2 + 2 c(\theta)\bigl(f(w_k) - f_\star\bigr) - \beta(\theta)\|\nabla f(w_k)\|^2, \tag{3.2}$$
  where
  $$c(\theta) := \frac{\gamma\bigl(2\theta(1 - p) + p\bigr)}{2 p}, \qquad \beta(\theta) := \frac{\gamma^2\bigl(2\theta(1 - p) + p\bigr)}{4 p \theta}. \tag{3.3}$$
  Whenever $u = \gamma L \in (0, 2\theta)$, $V_k(\theta)$ is nonnegative (and coercive in $x_k - x_\star$ whenever $\theta \in (0, 1)$, while at $\theta = 1$ it remains nonnegative and controls $x_k - w_k$ and $f(w_k) - f_\star$, vanishing along $x_k = w_k$ for $f \equiv 0$):
  $$V_k(\theta) \ge (1 - \theta)\|x_k - x_\star\|^2 + \theta\Bigl\|x_k - w_k + \frac{\gamma}{2\theta}\nabla f(w_k)\Bigr\|^2 + \frac{2\theta(1 - p) + p}{p}\gamma\Bigl(1 - \frac{u}{2\theta}\Bigr)\bigl(f(w_k) - f_\star\bigr) \ge 0. \tag{3.4}$$
  Moreover, for every $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ and every $0 < u \le u_{\mathrm{LSVRG}}(\theta, p) := \theta(1 - p) - \frac{p}{2} + \sqrt{2 p \theta (1 + p)}$ with $u < 2\theta$, the iterates of (L-SVRG) satisfy the **exact** one-step identity:
  - *High-step regime $u \ge \theta(1 - p) + \frac{p}{2}$:* Setting $\lambda_5 = \frac{u^2 - u(\theta(1 - p) + p/2)}{L} \ge 0$, $\lambda_6 = \frac{u^2 + u(\theta(1 - p) + p/2)}{L} > 0$, $\Delta_\theta := u^2 - u(\theta(1 - p) - \frac{p}{2})$, and $w_{\mathrm{hi}}(\theta, p, u) := \frac{1 + p}{2} u^2 - \frac{\Delta_\theta^2}{4 p \theta} \ge 0$,
    $$\begin{aligned}
    \mathbb{E}\bigl[V_{k+1}(\theta) \mid \mathcal{F}_k\bigr] - V_k(\theta) &+ 2(1 - \theta)\gamma\bigl(f(x_k) - f_\star\bigr) + 2(1 - \theta)\gamma \mathcal{S}_3^0 + \lambda_5 \mathcal{I}_5 + \lambda_6 \mathcal{I}_6 \\
    &= -\frac{1}{p\theta}\Bigl\|p\theta(x_k - w_k) - \frac{\Delta_\theta}{2L}\bigl(\nabla f(x_k) - \nabla f(w_k)\bigr)\Bigr\|^2 - \frac{w_{\mathrm{hi}}(\theta, p, u)}{L^2}\bigl\|\nabla f(x_k) - \nabla f(w_k)\bigr\|^2 \le 0,
    \end{aligned} \tag{3.5}$$
    where $\mathcal{S}_3^0 := \langle \nabla f(x_k), x_k - x_\star \rangle - (f(x_k) - f_\star) \ge 0$.
  - *Low-step regime $0 < u < \theta(1 - p) + \frac{p}{2}$:* Setting $\lambda_5 = 0$, $\lambda_6 = \frac{u(2\theta(1 - p) + p)}{L} > \frac{2 u^2}{L}$, and $w_{\mathrm{lo}}(\theta, p, u) := \frac{u(2\theta(1 - p) + p)(2\theta - u)}{4\theta} > 0$,
    $$\begin{aligned}
    \mathbb{E}\bigl[V_{k+1}(\theta) \mid \mathcal{F}_k\bigr] - V_k(\theta) &+ 2(1 - \theta)\gamma\bigl(f(x_k) - f_\star\bigr) + 2(1 - \theta)\gamma \mathcal{S}_3^0 + \lambda_6 \mathcal{I}_6 \\
    &= -\frac{1}{p\theta}\Bigl\|p\theta(x_k - w_k) - \frac{p u}{2L}\bigl(\nabla f(x_k) - \nabla f(w_k)\bigr)\Bigr\|^2 - \frac{w_{\mathrm{lo}}(\theta, p, u)}{L^2}\bigl\|\nabla f(x_k) - \nabla f(w_k)\bigr\|^2 \\
    &\quad - \frac{u\bigl(\theta(1 - p) + \frac{p}{2} - u\bigr)}{L^2}\tilde{D}_k \le 0.
    \end{aligned} \tag{3.6}$$

- **(b) Global Hilbert-space $O(1/K)$ ergodic convergence across the entire open frontier:** For every $p \in (0, 1]$ and every $0 < u = \gamma L < u_{\mathrm{LSVRG}}^\star(p)$, there exists an explicit $\theta \in (\frac{u}{2}, 1)$ satisfying $u < u_{\mathrm{LSVRG}}(\theta, p)$ — specifically, defining $\theta_{\min}(p, u) := \inf\{\theta \in (\frac{u}{2}, 1] : u_{\mathrm{LSVRG}}(\theta, p) \ge u\} < 1$ and taking $\theta := \frac{1 + \max\{u/2,\, \theta_{\min}(p, u)\}}{2} \in (\frac{u}{2}, 1)$ (or any rational $\theta \in (\max\{\frac{u}{2}, \theta_{\min}(p, u)\}, 1)$). Consequently, for $\bar{x}_K := \frac{1}{K}\sum_{k=0}^{K-1} x_k$,
  $$\mathbb{E}\bigl[f(\bar{x}_K) - f_\star\bigr] \le \frac{V_0(\theta)}{2(1 - \theta)\gamma K}, \qquad \sup_{k \ge 0} \mathbb{E}\bigl[\|x_k - x_\star\|^2\bigr] \le \frac{V_0(\theta)}{1 - \theta} < \infty. \tag{3.7}$$

- **(c) Exact sharpness, universal canonical-initialization divergence, and boundary non-convergence:** Consider the 1D Bernoulli-quadratic family on $\mathcal{H} = \mathbb{R}$ consisting of $m$ copies of $f_i(x) = \frac{L}{2} x^2$ and $n - m$ copies of $f_i(x) = 0$ ($1 \le m \le n - 1$, curvature fraction $x := m/n \in (0, 1)$, unique minimizer $x_\star = 0$). In normalized coordinates $z_k = (x_k, w_k)^\top$, the exact $3 \times 3$ second-moment transition matrix on $s_k = (\mathbb{E}[x_k^2], \mathbb{E}[x_k w_k], \mathbb{E}[w_k^2])^\top$ is
  $$M_{\mathrm{LSVRG}}(x, p, u) = \begin{pmatrix} (1 - u x)^2 + u^2 x(1 - x) & -2 u^2 x(1 - x) & u^2 x(1 - x) \\ p(1 - u x) & (1 - p)(1 - u x) & 0 \\ p & 0 & 1 - p \end{pmatrix}, \tag{3.8}$$
  with exact cleared determinant
  $$\det\bigl(I_3 - M_{\mathrm{LSVRG}}(x, p, u)\bigr) = p\, u x\Bigl[2 p + u(2 - 3p - 2u) x + (1 + p) u^2 x^2\Bigr]. \tag{3.9}$$
  1. For every $p \in (0, 1]$ and every $u > u_{\mathrm{LSVRG}}^\star(p)$, the quadratic $Q_{p,u}(x) := 2p + u(2 - 3p - 2u) x + (1 + p) u^2 x^2$ attains its global minimum at
     $$x_{\mathrm{opt}}(p, u) := \frac{2u - (2 - 3p)}{2(1 + p) u} \in (0, 1),$$
     with strictly negative minimum value $Q_{p,u}(x_{\mathrm{opt}}) = -\frac{(2u - (2 - 3p))^2 - 8p(1+p)}{4(1 + p)} < 0$. Hence there is a nonempty open interval $(x_-(p, u), x_+(p, u)) \cap (0, 1)$ of unstable fractions; for every rational $x = m/n$ in this interval, $\det(I_3 - M_{\mathrm{LSVRG}}(m/n, p, u)) < 0$, and Lemma 2.2 yields $\rho(M_{\mathrm{LSVRG}}) > 1$ and exponential divergence $\limsup_{k \to \infty} \mathbb{E}[x_k^2]^{1/k} \ge \rho > 1$ from every nonzero deterministic initialization $(x_0, w_0) \neq (0, 0)$ (including $w_0 = x_0 \neq 0$).
  2. At the exact boundary $u = u_{\mathrm{LSVRG}}^\star(p)$, the unique double root of $Q_{p, u^\star}(x) = 0$ is $x^\star(p) := \frac{\sqrt{2p/(1+p)}}{u_{\mathrm{LSVRG}}^\star(p)} \in (0, 1)$, satisfying $u^\star(p) x^\star(p) = \sqrt{\frac{2p}{1+p}} \in (0, 1]$ and $c^\star := 1 - u^\star(p) x^\star(p) \in [0, 1)$. Whenever $x^\star(p) = m/n \in \mathbb{Q}$ (for example $p = 1 \implies u^\star = \frac{3}{2}, x^\star = \frac{2}{3}$ with $(n, m) = (3, 2)$, and $p = \frac{1}{7} \implies u^\star = \frac{19}{14}, x^\star = \frac{7}{19}$ with $(n, m) = (19, 7)$), $M_{\mathrm{LSVRG}}(x^\star, p, u^\star)$ has spectral radius $\rho = 1$ with an explicit strictly positive definite stationary covariance $\Sigma^\star = \begin{pmatrix} 1 & s_{xw}^\star \\ s_{xw}^\star & 1 \end{pmatrix} \succ 0$ where $s_{xw}^\star = \frac{p c^\star}{1 - (1 - p) c^\star} \in [0, 1)$, and Lemma 2.2 yields strict failure of **last-iterate** mean-square convergence ($\limsup_{k \to \infty} \mathbb{E}[x_k^2] > 0$) from every nonzero deterministic initialization (while retaining bounded second moments and $O(1/K)$ ergodic objective decay, since $\mathbb{E}[x_i x_j] = (c^\star)^{j-i}\mathbb{E}[x_i^2]$ for $j \ge i$). When $x^\star(p) \notin \mathbb{Q}$, every rational 1D Bernoulli-quadratic instance has $\det(I_3 - M_{\mathrm{LSVRG}}) > 0$ and $\rho \le 1$ (by the endpoint potential $V_k(1)$), hence $\rho < 1$ since $\rho$ is a real eigenvalue by Lemma 2.2, while rational fractions $m/n \to x^\star(p)$ establish sharpness of the supremum over varying $n$ within the 1D family.

### Proof of Theorem 1

**Monotonicity of $u_{\mathrm{LSVRG}}^\star(p)$.** For $p \in (0, 1]$,
$$\frac{d}{dp} u_{\mathrm{LSVRG}}^\star(p) = -\frac{3}{2} + \frac{1 + 2p}{\sqrt{2p(1 + p)}} = \frac{2(1 + 2p)^2 - 9 p(1 + p)}{2\sqrt{2p(1+p)}\bigl(1 + 2p + \frac{3}{2}\sqrt{2p(1+p)}\bigr)} = \frac{(1 - p)(2 + p)}{2\sqrt{2p(1+p)}\bigl(1 + 2p + \frac{3}{2}\sqrt{2p(1+p)}\bigr)},$$
which is strictly positive on $(0, 1)$ and zero at $p = 1$. Since $u_{\mathrm{LSVRG}}^\star(0^+) = 1$ and $u_{\mathrm{LSVRG}}^\star(1) = \frac{3}{2}$, we have $1 < u_{\mathrm{LSVRG}}^\star(p) \le \frac{3}{2} < 2$ for all $p \in (0, 1]$.

**Part (a).** Rescale coordinates without loss of generality so $L = 1$ and $\gamma = u$ (restoring $L$ divides gradients by $L$ and multiplies $f - f_\star$ by $1/L$). Let $X := x_k - x_\star$, $d := x_k - w_k$, $\bar{u} := \nabla f(x_k)$, $\bar{v} := \nabla f(w_k)$, $F_x := f(x_k) - f_\star$, $F_w := f(w_k) - f_\star$, and $\alpha := \frac{u}{2\theta}$.

1. *Coercivity (3.4):* Since $F_w \ge \frac{1}{2}\|\bar{v}\|^2$ by Lemma 2.1(2) and $\beta(\theta) = \frac{u}{2\theta} c(\theta)$,
   $$2 c(\theta) F_w - \beta(\theta)\|\bar{v}\|^2 = 2\bigl(c(\theta) - \beta(\theta)\bigr) F_w + \beta(\theta)\bigl(2 F_w - \|\bar{v}\|^2\bigr) \ge 2 c(\theta)\Bigl(1 - \frac{u}{2\theta}\Bigr) F_w \ge 0$$
   whenever $u < 2\theta$.

2. *Exact conditional expectation of $V_{k+1}(\theta)$:* Write $g_k = \bar{u} + \delta_k$ with $\mathbb{E}[\delta_k \mid \mathcal{F}_k] = 0$ and $\mathbb{E}[\|\delta_k\|^2 \mid \mathcal{F}_k] = \tilde{D}_k$ (Lemma 2.1(1)). Because the refresh coin flip is independent of $i_k$:
   - $\mathbb{E}[\|x_{k+1} - x_\star\|^2 \mid \mathcal{F}_k] = \|X\|^2 - 2 u \langle \bar{u}, X \rangle + u^2\|\bar{u}\|^2 + u^2 \tilde{D}_k$.
   - On a refresh ($w_{k+1} = x_k$, prob. $p$), $x_{k+1} - w_{k+1} + \alpha \nabla f(w_{k+1}) = (\alpha - u)\bar{u} - u\delta_k$, so its conditional squared norm expectation is $(\alpha - u)^2 \|\bar{u}\|^2 + u^2 \tilde{D}_k$.
   - On no refresh ($w_{k+1} = w_k$, prob. $1 - p$), $x_{k+1} - w_{k+1} + \alpha \nabla f(w_{k+1}) = (d + \alpha \bar{v} - u\bar{u}) - u\delta_k$, so its conditional squared norm expectation is $\|d + \alpha\bar{v}\|^2 - 2u\langle d, \bar{u}\rangle - 2\alpha u \langle \bar{u}, \bar{v} \rangle + u^2 \|\bar{u}\|^2 + u^2 \tilde{D}_k$.
   - Also $\mathbb{E}[2 c F_{w_{k+1}} - \beta \|\nabla f(w_{k+1})\|^2 \mid \mathcal{F}_k] = 2 c F_w - \beta\|\bar{v}\|^2 + 2 c p (F_x - F_w) - p\beta(\|\bar{u}\|^2 - \|\bar{v}\|^2)$.

   Summing with weights $(1 - \theta)$ and $\theta$, the total coefficient of $\tilde{D}_k$ is $(1 - \theta) u^2 + \theta u^2 = u^2$ (independent of $\theta$!), and using $\theta \alpha = \frac{u}{2}$ and $\theta \alpha^2 = \frac{u^2}{4\theta}$:
   $$\begin{aligned}
   \mathbb{E}[V_{k+1}(\theta) \mid \mathcal{F}_k] - V_k(\theta) &= -2(1 - \theta) u \langle \bar{u}, X \rangle - p\theta\|d\|^2 - p u \langle d, \bar{v} \rangle - 2\theta(1 - p) u \langle d, \bar{u} \rangle \\
   &\quad + \Bigl(u^2(1 - p + \tfrac{p}{4\theta}) - p\beta\Bigr)\|\bar{u}\|^2 - (1 - p) u^2 \langle \bar{u}, \bar{v} \rangle + p\Bigl(\beta - \tfrac{u^2}{4\theta}\Bigr)\|\bar{v}\|^2 \\
   &\quad + 2 c p (F_x - F_w) + u^2 \tilde{D}_k.
   \end{aligned}$$
   Now add $2(1 - \theta) u F_x + 2(1 - \theta) u \mathcal{S}_3^0 + \lambda_5 \mathcal{I}_5 + \lambda_6 \mathcal{I}_6$, where $\lambda_6 - \lambda_5 = 2 c p = u(2\theta(1 - p) + p)$ and $S_d := \lambda_5 + \lambda_6 = \max\{2 u^2,\; 2 c p\}$. Observe that:
   - $2(1 - \theta) u (F_x + \mathcal{S}_3^0) = 2(1 - \theta) u \langle \bar{u}, X \rangle$, cancelling $-2(1 - \theta) u \langle \bar{u}, X \rangle$ identically;
   - $2 c p (F_x - F_w) + (\lambda_5 - \lambda_6)(F_x - F_w) = 0$, cancelling $F_x$ and $F_w$ identically;
   - The coefficient of $\tilde{D}_k$ is $u^2 - \frac{S_d}{2} \le 0$ (identically $0$ in the high-step regime, and $-u(\theta(1 - p) + \frac{p}{2} - u)$ in the low-step regime);
   - The remaining quadratic form in $(d, \bar{u}, \bar{v})$ equals $-z^\top S z$, where $z = (d, \bar{u}, \bar{v})^\top$ and
     $$S = \begin{pmatrix} p\theta & \theta(1 - p) u - \frac{\lambda_6}{2} & \frac{p u + \lambda_5}{2} \\ \theta(1 - p) u - \frac{\lambda_6}{2} & \frac{S_d}{2} - u^2(1 - p + \frac{p}{4\theta}) + p\beta & \frac{1 - p}{2} u^2 - \frac{S_d}{2} \\ \frac{p u + \lambda_5}{2} & \frac{1 - p}{2} u^2 - \frac{S_d}{2} & \frac{S_d}{2} + p(\frac{u^2}{4\theta} - \beta) \end{pmatrix}.$$
   Substituting $p\beta = \frac{u^2(2\theta(1 - p) + p)}{4\theta} = \frac{1 - p}{2} u^2 + \frac{p u^2}{4\theta}$ collapses the diagonal entries identically:
   $$S_{22} = S_{33} = \frac{S_d}{2} - \frac{1 - p}{2} u^2 = -S_{23}!!$$
   And since $\lambda_6 - \lambda_5 = u(2\theta(1 - p) + p)$, we also have $S_{12} + S_{13} = \theta(1 - p) u + \frac{p u}{2} - \frac{\lambda_6 - \lambda_5}{2} = 0$, so $S_{12} = -a_0$ and $S_{13} = +a_0$, where $a_0 := \frac{\lambda_6}{2} - \theta(1 - p) u$ equals $\frac{\Delta_\theta}{2}$ in the high-step regime ($S_d = 2 u^2$) and $\frac{p u}{2}$ in the low-step regime ($S_d = u(2\theta(1 - p) + p)$). Therefore, completing the square on $d$ gives the **exact** rank-2 decomposition
   $$z^\top S z = \frac{1}{p\theta}\|p\theta d - a_0(\bar{u} - \bar{v})\|^2 + \Bigl(S_{22} - \frac{a_0^2}{p\theta}\Bigr)\|\bar{u} - \bar{v}\|^2.$$
   - In the high-step regime ($S_d = 2 u^2$, $a_0 = \frac{\Delta_\theta}{2}$): $S_{22} - \frac{a_0^2}{p\theta} = \frac{1 + p}{2} u^2 - \frac{\Delta_\theta^2}{4 p \theta} = w_{\mathrm{hi}}(\theta, p, u)$, which is nonnegative precisely when $|\Delta_\theta| \le u\sqrt{2p\theta(1 + p)}$. Since $u \ge \theta(1 - p) + \frac{p}{2} > \theta(1 - p) - \frac{p}{2}$, $\Delta_\theta > 0$, so this is equivalent to $u \le u_{\mathrm{LSVRG}}(\theta, p)$, establishing (3.5).
   - In the low-step regime ($S_d = u(2\theta(1 - p) + p)$, $a_0 = \frac{p u}{2}$): $S_{22} - \frac{a_0^2}{p\theta} = \frac{u(2\theta(1 - p) + p)}{2} - \frac{1 - p}{2} u^2 - \frac{p u^2}{4\theta} = \frac{u(2\theta(1 - p) + p)(2\theta - u)}{4\theta} = w_{\mathrm{lo}}(\theta, p, u) > 0$, establishing (3.6).

**Part (b).** For fixed $p \in (0, 1]$, the function $\theta \mapsto u_{\mathrm{LSVRG}}(\theta, p) = \theta(1 - p) - \frac{p}{2} + \sqrt{2 p \theta (1 + p)}$ is continuous and strictly increasing on $[0, 1]$ with $u_{\mathrm{LSVRG}}(0, p) = -\frac{p}{2} < 0$ and $u_{\mathrm{LSVRG}}(1, p) = u_{\mathrm{LSVRG}}^\star(p)$. Given any $u \in (0, u_{\mathrm{LSVRG}}^\star(p))$, note $\frac{u}{2} < \frac{3}{4} < 1$ and $\theta_{\min}(p, u) < 1$, so any $\theta \in (\max\{\frac{u}{2}, \theta_{\min}(p, u)\}, 1)$ satisfies both $u < 2\theta$ and $u < u_{\mathrm{LSVRG}}(\theta, p)$. Taking total expectations in (3.5)/(3.6) and telescoping $k = 0, \dots, K - 1$ gives
$$2(1 - \theta)\gamma \sum_{k=0}^{K-1} \mathbb{E}[f(x_k) - f_\star] + \mathbb{E}[V_K(\theta)] \le V_0(\theta).$$
Applying Jensen's inequality to $f(\bar{x}_K)$ and using (3.4) ($\mathbb{E}[V_k(\theta)] \ge (1 - \theta)\mathbb{E}[\|x_k - x_\star\|^2]$) immediately yields (3.7).

**Part (c).** On the 1D Bernoulli-quadratic finite sum with fraction $x = m/n \in (0, 1)$ (so $\bar{L} = x L$, variance $v = x(1 - x)$), rescaling $L = 1$ gives $x_{k+1} = (1 - u L_{i_k}) x_k + u(L_{i_k} - x) w_k$ with $\mathbb{E}[x_{k+1} \mid x_k, w_k] = (1 - u x) x_k$, $\mathrm{Var}(x_{k+1} \mid x_k, w_k) = u^2 x(1 - x)(x_k - w_k)^2$, and $w_{k+1} = x_k$ w.p. $p$ or $w_k$ w.p. $1 - p$ independently of $i_k$. Expanding $\mathbb{E}[x_{k+1}^2]$, $\mathbb{E}[x_{k+1} w_{k+1}]$, and $\mathbb{E}[w_{k+1}^2]$ produces (3.8). Factoring $p$ from row 3 of $I_3 - M_{\mathrm{LSVRG}}$ and adding column 3 to column 1 yields:
$$\det(I_3 - M_{\mathrm{LSVRG}}) = p\bigl[(1 - c^2 - 2 u^2 v)(1 - (1 - p) c) + 2 p c u^2 v\bigr] = p(1 - c)\bigl[(1 + c)(1 - (1 - p) c) - 2 u^2 v\bigr],$$
where $c = 1 - u x$, $1 - c = u x$, and $v = x(1 - x)$; expanding gives (3.9) identically.

Next we verify Hypothesis (1) of Lemma 2.2 (no common $1$-dimensional invariant subspace). Let $v = (v_1, v_2)^\top \in \mathbb{R}^2 \setminus \{0\}$. Among the realizations with refresh ($w_{k+1} = x_k$, probability $p > 0$), the active ($L_i = 1$) and inactive ($L_i = 0$) matrices are
$$A_{1,\mathrm{ref}} = \begin{pmatrix} 1 - u & u(1 - x) \\ 1 & 0 \end{pmatrix}, \qquad A_{0,\mathrm{ref}} = \begin{pmatrix} 1 & -u x \\ 1 & 0 \end{pmatrix},$$
with $A_{0,\mathrm{ref}} - A_{1,\mathrm{ref}} = \begin{pmatrix} u & -u \\ 0 & 0 \end{pmatrix}$. If $\mathrm{span}\{v\}$ were invariant under both $A_{1,\mathrm{ref}}$ and $A_{0,\mathrm{ref}}$, then $(A_{0,\mathrm{ref}} - A_{1,\mathrm{ref}}) v = (u(v_1 - v_2), 0)^\top \in \mathrm{span}\{v\}$. If $v_1 \neq v_2$, then $e_1 = (1, 0)^\top \in \mathrm{span}\{v\}$, so $A_{0,\mathrm{ref}} e_1 = (1, 1)^\top \in \mathrm{span}\{e_1\}$, impossible. If $v_1 = v_2 \neq 0$, then $A_{0,\mathrm{ref}}(1, 1)^\top = (1 - u x, 1)^\top \in \mathrm{span}\{(1, 1)^\top\}$, impossible since $u x > 0$. Hypothesis (2) of Lemma 2.2 holds directly from row 3 of (3.8) with $\alpha = p \in (0, 1]$.

1. When $u > u_{\mathrm{LSVRG}}^\star(p)$, we have $2u - (2 - 3p) > 2\sqrt{2p(1+p)} > 0$, so $x_{\mathrm{opt}}(p, u) > 0$. Moreover, $x_{\mathrm{opt}}(p, u) < 1 \iff 2u - 2 + 3p < 2(1 + p) u \iff 2pu + 2 - 3p > 0$; since $u > u_{\mathrm{LSVRG}}^\star(p) > 1$, $2pu + 2 - 3p > 2 - p > 0$, so $x_{\mathrm{opt}}(p, u) \in (0, 1)$ for **all** $p \in (0, 1]$ and $u > u_{\mathrm{LSVRG}}^\star(p)$. Since $Q_{p,u}(x_{\mathrm{opt}}) < 0$, the open interval $(x_-, x_+) \cap (0, 1)$ is nonempty and contains rational $x = m/n$; Lemma 2.2(2) gives $\rho > 1$ and universal exponential divergence.
2. At $u = u_{\mathrm{LSVRG}}^\star(p)$, $Q_{p, u^\star}(x) = (1 + p) u^{\star 2}(x - x^\star(p))^2$ vanishes at $x^\star(p) = \frac{\sqrt{2p/(1+p)}}{u^\star(p)} \in (0, 1)$, so $\det(I_3 - M_{\mathrm{LSVRG}}) = 0$ and $\lambda = 1$ is an eigenvalue of $M_{\mathrm{LSVRG}}$. Furthermore, by Theorem 1(a) at $\theta = 1$, $V_k(1) \ge 0$ is a supermartingale for all $f_i \in \mathcal{F}_{0, 1}$ at $u = u^\star(p)$, and $V_k(1)$ cannot blow up exponentially, so $\rho(M_{\mathrm{LSVRG}}) \le 1$ (indeed if $\rho > 1$, Lemma 2.2(2) would contradict boundedness of $\mathbb{E}[V_k(1)]$ — let us also verify directly via Jury/Routh or $\mathbb{E}[V_k(1)]$: in 1D with $f(x) = \frac{x^\star}{2} x^2$, $V_k(1) = \|x_k - w_k + \frac{u^\star}{2} x^\star w_k\|^2 + \frac{2 - p}{2p} u^\star x^\star (1 - \frac{u^\star x^\star}{2}) w_k^2$ is a **strictly positive definite** quadratic form in $(x_k, w_k)$ because $u^\star x^\star = \sqrt{\frac{2p}{1+p}} \le 1 < 2$, so $\mathbb{E}[V_k(1)] \le V_0(1)$ immediately forces $\sup_k (\mathbb{E}[x_k^2] + \mathbb{E}[w_k^2]) < \infty$, hence $\rho(M_{\mathrm{LSVRG}}) \le 1$!). Thus $\rho(M_{\mathrm{LSVRG}}) = 1$ identically. Solving $(I_3 - M_{\mathrm{LSVRG}}) s^\star = 0$ with $s_1^\star = 1$ gives $s_3^\star = 1$ and $s_2^\star = \frac{p c^\star}{1 - (1 - p) c^\star} \in [0, 1)$ (since $c^\star = 1 - \sqrt{\frac{2p}{1+p}} \in [0, 1)$), so $\Sigma^\star = \begin{pmatrix} 1 & s_2^\star \\ s_2^\star & 1 \end{pmatrix} \succ 0$. Lemma 2.2(3) gives universal boundary non-convergence. $\square$

---

## 4. Theorem 2: Strongly Convex L-SVRG — Global Domination and Super-$\frac{1}{L}$ Linear Convergence

### Theorem 2 (Exact Shifted-Snapshot Linear Contraction for Strongly Convex L-SVRG)
Assume $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ and $f = \frac{1}{n}\sum_{i=1}^n f_i \in \mathcal{F}_{\mu, L}(\mathcal{H})$ with $\mu > 0$, $q := \mu/L \in (0, 1]$, and $p \in (0, 1]$. For any $u = \gamma L > 0$, $\theta \in (0, 1)$, and $\rho \in (0, p)$, define
$$c := \frac{\gamma\bigl(2\theta(1 - p) + p - \rho\bigr)}{2(p - \rho)}, \qquad \beta_{\mathrm{eq}} := \frac{\gamma^2}{4\theta} + \frac{(1 - p)\gamma^2}{2p - \rho}, \qquad S_d := \max\bigl\{2 u^2,\; u\bigl(2\theta(1 - p) + p - \rho\bigr)\bigr\}, \tag{4.1}$$
$$\lambda_5 := \frac{S_d - u(2\theta(1 - p) + p - \rho)}{2 L} \ge 0, \qquad \lambda_6 := \frac{S_d + u(2\theta(1 - p) + p - \rho)}{2 L} > 0, \tag{4.2}$$
$$m_3 := 2(1 - \theta) u, \qquad m_1 := 2(1 - \theta) u - 2 c L \rho = 2(1 - \theta) u - \frac{u\rho\bigl(2\theta(1 - p) + p - \rho\bigr)}{p - \rho}, \tag{4.3}$$
$$S_{12} := \theta(1 - p) u - \frac{L \lambda_6}{2}, \qquad W_- := S_d - \frac{(1 - p) u^2(4p - 3\rho)}{2(2p - \rho)} - \frac{2 S_{12}^2}{\theta(p - \rho)}, \tag{4.4}$$
and the shifted-snapshot potential $V_k(\theta; c, \beta_{\mathrm{eq}}) := (1 - \theta)\|x_k - x_\star\|^2 + \theta\|x_k - w_k + \frac{\gamma}{2\theta}\nabla f(w_k)\|^2 + 2 c(f(w_k) - f_\star) - \beta_{\mathrm{eq}}\|\nabla f(w_k)\|^2$.

- **(a) Exact 4-Inequality Contraction Criterion:** Whenever the four scalar inequalities
  $$(1)\; L\beta_{\mathrm{eq}} \le c, \qquad (2)\; m_1 \ge 0, \qquad (3)\; (m_3 + m_1)\frac{q}{2} \ge (1 - \theta)\rho, \qquad (4)\; W_- \ge 0 \tag{4.5}$$
  hold, $V_k(\theta; c, \beta_{\mathrm{eq}}) \ge (1 - \theta)\|x_k - x_\star\|^2 \ge 0$ and the iterates of (L-SVRG) satisfy
  $$\mathbb{E}\bigl[V_{k+1}(\theta; c, \beta_{\mathrm{eq}}) \mid \mathcal{F}_k\bigr] \le (1 - \rho)\, V_k(\theta; c, \beta_{\mathrm{eq}}), \qquad \mathbb{E}\bigl[\|x_k - x_\star\|^2\bigr] \le \frac{V_0(\theta; c, \beta_{\mathrm{eq}})}{1 - \theta}(1 - \rho)^k. \tag{4.6}$$

- **(b) Closed-form All-$(p, q)$ Domination at $\gamma = \frac{1}{2L}$:** For **every** $(p, q) \in (0, 1]^2$, setting $u = \frac{1}{2}$ ($\gamma = \frac{1}{2L}$), $\theta = \frac{1}{2}$, and
  $$\rho_\star(p, q) := \min\left\{\frac{p}{2},\;\; \frac{p q}{p + q}\right\} \tag{4.7}$$
  satisfies all four conditions (4.5) strictly, certifying $\mathbb{E}[V_{k+1}] \le (1 - \rho_\star(p, q)) V_k$ and iteration complexity $\max\{2n, n + \kappa\}\log\frac{1}{\varepsilon}$ at $p = 1/n$. In particular, for every $(p, q) \in (0, 1]^2$:
  - $\rho_\star(p, q) \ge \rho_{\mathrm{KHR}}(p, q) := \min\{\frac{q}{6}, \frac{p}{2}\}$, with strict domination for every $q < 3p$ and asymptotic speedup $\frac{\rho_\star(p, q)}{\rho_{\mathrm{KHR}}(p, q)} \to 6$ as $q/p \to 0^+$;
  - $\rho_\star(p, q) > \rho_{\mathrm{Hof}}(p, q) := \min\{\frac{q}{5}, \frac{p}{3}\}$ everywhere on $(0, 1]^2$ (speedup up to $5\times$ in $q$ and $1.5\times$ in $p$);
  - $\rho_\star(p, q) \ge \rho_{\mathrm{FL}}(p, q) := \min\{\frac{q}{8}, \frac{p}{2}\}$, with speedup up to $8\times$ as $q/p \to 0^+$.

- **(c) Global Nonlinear Linear Convergence at and Strictly Beyond $\gamma = \frac{1}{L}$:** For **every** $p \in (0, 1]$, $q \in (0, 1]$, and $0 < u < u_{\mathrm{LSVRG}}^\star(p)$ (in particular at $\gamma = \frac{1}{L}$ and on the super-$\frac{1}{L}$ interval $1 < \gamma L < u_{\mathrm{LSVRG}}^\star(p)$), choosing any $\theta \in (\max\{\frac{u}{2}, \theta_{\min}(p, u)\}, 1)$ renders all four inequalities (4.5) strictly feasible for all sufficiently small $\rho > 0$ (and explicitly achieves $> 9\times$ to $10\times$ the KHR contraction rate at $u = 1$ and $u = \frac{11}{10}$).

### Proof of Theorem 2

**Part (a).** Rescale $L = 1$ ($\gamma = u$, $\mu = q$). Since $c \ge \beta_{\mathrm{eq}}$ by (4.5)(1) and $2 F_w \ge \|\bar{v}\|^2$, we have $2 c F_w - \beta_{\mathrm{eq}}\|\bar{v}\|^2 \ge 0$, hence $V_k \ge (1 - \theta)\|X\|^2 \ge 0$. Expanding $\mathbb{E}[V_{k+1} \mid \mathcal{F}_k] - (1 - \rho) V_k + m_3 \mathcal{S}_3 + m_1 \mathcal{S}_1 + \lambda_5 \mathcal{I}_5 + \lambda_6 \mathcal{I}_6$ using Lemma 2.1:
- Coefficient of $\|X\|^2$: $(1 - \theta)\rho - (m_3 + m_1)\frac{q}{2} \le 0$ by (4.5)(3);
- Coefficient of $\langle \bar{u}, X \rangle$: $-2(1 - \theta) u + m_3 = 0$;
- Coefficient of $F_x$: $2 c p - m_3 + m_1 + (\lambda_5 - \lambda_6) = 2 c p - 2 c \rho - 2 c(p - \rho) = 0$;
- Coefficient of $F_w$: $-2 c(p - \rho) + (\lambda_6 - \lambda_5) = 0$;
- Coefficient of $\tilde{D}_k$: $u^2 - \frac{S_d}{2} \le 0$;
- Remaining quadratic form in $z = (d, \bar{u}, \bar{v})^\top$ equals $-z^\top S z$, where
  $$S = \begin{pmatrix} \theta(p - \rho) & \theta(1 - p) u - \frac{\lambda_6}{2} & \frac{(p - \rho) u + \lambda_5}{2} \\ \theta(1 - p) u - \frac{\lambda_6}{2} & \frac{S_d}{2} - u^2(1 - p + \frac{p}{4\theta}) + p\beta_{\mathrm{eq}} & \frac{1 - p}{2} u^2 - \frac{S_d}{2} \\ \frac{(p - \rho) u + \lambda_5}{2} & \frac{1 - p}{2} u^2 - \frac{S_d}{2} & \frac{S_d}{2} + (p - \rho)(\frac{u^2}{4\theta} - \beta_{\mathrm{eq}}) \end{pmatrix}.$$
A direct algebraic check confirms the three exact structural identities:
1. $S_{12} + S_{13} = \theta(1 - p) u + \frac{p - \rho}{2} u - \frac{\lambda_6 - \lambda_5}{2} = 0$, so $S_{13} = -S_{12}$;
2. Substituting $\beta_{\mathrm{eq}} = \frac{u^2}{4\theta} + \frac{(1 - p) u^2}{2p - \rho}$ makes the two gradient diagonal entries **identically equal**:
   $$S_{22} = S_{33} = \frac{S_d}{2} - (1 - p) u^2 \frac{p - \rho}{2p - \rho};$$
3. Forming the $2 \times 2$ Schur complement $W := S_{2:3, 2:3} - \frac{1}{S_{11}} \begin{pmatrix} S_{12} \\ -S_{12} \end{pmatrix} \begin{pmatrix} S_{12} & -S_{12} \end{pmatrix}$ gives a bisymmetric matrix ($W_{11} = W_{22}$) whose two eigenvalues are
   $$W_{11} + W_{12} = S_{22} + S_{23} = \frac{(1 - p) u^2 \rho}{2(2p - \rho)} \ge 0 \qquad (\text{automatically } \ge 0\text{!}),$$
   $$W_{11} - W_{12} = S_{22} - S_{23} - \frac{2 S_{12}^2}{S_{11}} = S_d - \frac{(1 - p) u^2(4p - 3\rho)}{2(2p - \rho)} - \frac{2 S_{12}^2}{\theta(p - \rho)} = W_- \ge 0 \quad \text{by (4.5)(4)}.$$
Hence $S \succeq 0$, proving (4.6).

**Part (b).** Set $u = \frac{1}{2}$, $\theta = \frac{1}{2}$, and write $\rho = t p$ with $t := \rho_\star(p, q)/p \in (0, \frac{1}{2}]$. Then $c = \frac{1 - \rho}{4(p - \rho)}$, $2 c (p - \rho) = \frac{1 - \rho}{2} < \frac{1}{2} = 2 u^2$, so $S_d = \frac{1}{2}$, $\lambda_5 = \frac{\rho}{4}$, $\lambda_6 = \frac{2 - \rho}{4}$, $S_{12} = -\frac{2p - \rho}{8}$, and $\beta_{\mathrm{eq}} = \frac{1}{8} + \frac{1 - p}{4(2p - \rho)}$. We verify all four conditions (4.5) identically for all $p \in (0, 1]$ and $t \in (0, \frac{1}{2}]$:
1. $8(p - \rho)(2p - \rho)(c - \beta_{\mathrm{eq}}) = p(2 - 3\rho) + \rho^2 = p(2 - 3 t p) + t^2 p^2 \ge \frac{p}{2} + t^2 p^2 > 0$.
2. $m_1 = \frac{1}{2} - \frac{\rho(1 - \rho)}{2(p - \rho)} = \frac{1 - 2t + p t^2}{2(1 - t)} \ge \frac{p t^2}{2(1 - t)} > 0$.
3. Condition (4.5)(3) reads $\bigl(1 - \frac{t(1 - p t)}{2(1 - t)}\bigr) q \ge t p$.
   - If $q \le p$, then $t = \frac{q}{p + q} \le \frac{1}{2}$ and
     $$\left(1 - \frac{t(1 - p t)}{2(1 - t)}\right) q - t p = \frac{q}{2}\left(1 - \frac{q}{p}\right) + \frac{p t^2 q}{2(1 - t)} > 0.$$
   - If $q > p$, then $t = \frac{1}{2}$ and $\bigl(1 - \frac{1/2(1 - p/2)}{1}\bigr) q - \frac{p}{2} = (\frac{1}{2} + \frac{p}{4}) q - \frac{p}{2} > \frac{p^2}{4} > 0$.
4. Clearing the positive denominator $16(p - \rho)(2p - \rho)$ in $W_-$ yields the exact polynomial identity
   $$16(p - \rho)(2p - \rho)\, W_- = 2(p - \rho)(4p + 4p^2 - \rho - 3p\rho) - (2p - \rho)^3 = p^2\Bigl[2(1 - t)(4 - t) - p\, t(2 - t^2)\Bigr].$$
   Since $0 < p \le 1$ and $0 < t \le \frac{1}{2}$, we have $2(1 - t)(4 - t) \ge \frac{7}{2}$ and $p t(2 - t^2) \le \frac{7}{8}$, so the bracket is at least $\frac{21}{8} > 0$, giving $W_- > 0$.

**Part (c).** Fix $p \in (0, 1]$, $q \in (0, 1]$, $u \in (0, u_{\mathrm{LSVRG}}^\star(p))$, and $\theta \in (\max\{\frac{u}{2}, \theta_{\min}(p, u)\}, 1)$. Evaluating the four quantities of (4.5) at $\rho = 0$ gives:
- $c - \beta_{\mathrm{eq}} = \frac{u(2\theta(1 - p) + p)}{2p}(1 - \frac{u}{2\theta}) > 0$;
- $m_1 = 2(1 - \theta) u > 0$;
- $(m_3 + m_1)\frac{q}{2} - (1 - \theta)\cdot 0 = 2(1 - \theta) u q > 0$;
- $W_-|_{\rho = 0} = 2 w_{\mathrm{hi}}(\theta, p, u) > 0$ (high-step) or $2 w_{\mathrm{lo}}(\theta, p, u) > 0$ (low-step), by Theorem 1(a).

Since all four expressions are continuous rational functions of $\rho$ on $[0, p)$, all four hold strictly on an open interval $(0, \rho_{\max}(p, u, q, \theta))$ with $\rho_{\max} > 0$. $\square$

---

## 5. Theorem 3: Exact Quadratic Stability Frontier of SAGA and Exact L-SVRG vs. SAGA Separation

### Theorem 3 (Exact Closed-Form SAGA Quadratic Frontier and Golden-Ratio Separation from L-SVRG)
Fix any integer $n \ge 2$ and consider (SAGA) on the $1$-active 1D quadratic finite sum $f_1(x) = \frac{L}{2} x^2$, $f_2(x) = \dots = f_n(x) = 0$ on $\mathcal{H} = \mathbb{R}$ ($f_i \in \mathcal{F}_{0, L}(\mathbb{R})$, unique minimizer $x_\star = 0$). In normalized variables $z_k := (x_k, g_k)^\top$ where $g_k := \nabla f_1(\phi_1^k)/L = \phi_1^k$ (noting $\nabla f_j \equiv 0$ for all $j \ge 2$), the exact $3 \times 3$ second-moment transition matrix on $s_k = (\mathbb{E}[x_k^2], \mathbb{E}[x_k g_k], \mathbb{E}[g_k^2])^\top$ is
$$M_{\mathrm{SAGA}}(n, u) = \begin{pmatrix} \frac{1}{n}(1 - u)^2 + 1 - \frac{1}{n} & \frac{2 u}{n}\bigl((1 - u)(1 - \frac{1}{n}) - (1 - \frac{1}{n})\bigr) & \frac{u^2}{n}(1 - \frac{1}{n})^2 + (1 - \frac{1}{n})\frac{u^2}{n^2} \\ \frac{1 - u}{n} & \frac{u}{n}(1 - \frac{1}{n}) + 1 - \frac{1}{n} & -\frac{u}{n}(1 - \frac{1}{n}) \\ \frac{1}{n} & 0 & 1 - \frac{1}{n} \end{pmatrix}. \tag{5.1}$$
Then:
1. *(Exact determinant and golden-ratio conjugate threshold):* For every $n \ge 2$ and every $u \in \mathbb{R}$,
   $$\det\bigl(I_3 - M_{\mathrm{SAGA}}(n, u)\bigr) = \frac{u}{n^5}\Bigl[2 n^2 - n(2n - 1) u - (2n - 1)(n - 1) u^2\Bigr]. \tag{5.2}$$
   The unique positive root of $\det(I_3 - M_{\mathrm{SAGA}}(n, u)) = 0$ is
   $$u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) := \frac{n}{2(n - 1)}\left(\sqrt{\frac{10 n - 9}{2 n - 1}} - 1\right), \tag{5.3}$$
   which is strictly decreasing in $n \ge 2$ from $u_{\mathrm{SAGA}}^{\mathrm{quad}}(2) = \sqrt{\frac{11}{3}} - 1 \approx 0.914854$ to
   $$\lim_{n \to \infty} u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) = \frac{\sqrt{5} - 1}{2} = \varphi^{-1} \approx 0.618034.$$
2. *(Exact stability trichotomy on the $1$-active 1D quadratic family):*
   - For every $0 < u < u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, $\rho(M_{\mathrm{SAGA}}(n, u)) < 1$ (exponential mean-square convergence, excluding any earlier negative real or complex unit-circle crossing).
   - At $u = u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, $\rho(M_{\mathrm{SAGA}}(n, u)) = 1$, admitting the explicit strictly positive definite stationary covariance $\Sigma^\star = \begin{pmatrix} 1 & s_{xg}^\star \\ s_{xg}^\star & 1 \end{pmatrix} \succ 0$ with $s_{xg}^\star = \frac{n - (2n - 1) u^\star}{n - (n - 1) u^\star} \in (-1, 1)$, and **every** nonzero deterministic initialization satisfies $\limsup_{k \to \infty} \mathbb{E}[x_k^2] > 0$ (strict failure of last-iterate mean-square convergence).
   - For every $u > u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, $\det(I_3 - M_{\mathrm{SAGA}}(n, u)) < 0$, so $\rho(M_{\mathrm{SAGA}}(n, u)) > 1$ and **every** nonzero deterministic initialization $(x_0, \phi_1^0) \neq (0, 0)$ (including canonical $\phi_i^0 = x_0 \neq 0$) satisfies $\limsup_{k \to \infty} \mathbb{E}[x_k^2]^{1/k} \ge \rho > 1$.
   In particular, $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$ is the exact stability threshold of (SAGA) on the $1$-active 1D quadratic family and an upper bound on the universal stability threshold of (SAGA) over $\mathcal{F}_{0, L}(\mathcal{H})$.
3. *(Exact all-$n$ step-size separation between L-SVRG and SAGA):* For every $n \ge 2$,
   $$u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) < 1 < u_{\mathrm{LSVRG}}^\star(1/n), \qquad \lim_{n \to \infty} \frac{u_{\mathrm{LSVRG}}^\star(1/n)}{u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)} = \varphi = \frac{1 + \sqrt{5}}{2}. \tag{5.4}$$

### Proof of Theorem 3

1. **Exact transition matrix and determinant.** When $i_k = 1$ (prob. $1/n$), $x_{k+1} = (1 - u) x_k + u(1 - \frac{1}{n}) g_k$ and $g_{k+1} = x_k$, i.e., $z_{k+1} = A_1 z_k$ with $A_1 = \begin{pmatrix} 1 - u & u(1 - 1/n) \\ 1 & 0 \end{pmatrix}$. When $i_k \in \{2, \dots, n\}$ (prob. $1 - \frac{1}{n}$), $x_{k+1} = x_k - \frac{u}{n} g_k$ and $g_{k+1} = g_k$, i.e., $z_{k+1} = A_2 z_k$ with $A_2 = \begin{pmatrix} 1 & -u/n \\ 0 & 1 \end{pmatrix}$. Computing $\frac{1}{n} \mathcal{S}(A_1) + (1 - \frac{1}{n}) \mathcal{S}(A_2)$ on $(x^2, x g, g^2)$ produces (5.1) identically, and note $M_{12} = -\frac{2 u^2(n - 1)}{n^2}$, $M_{13} = \frac{u^2(n - 1)}{n^2}$. Factoring $\frac{1}{n}$ from row 3 of $I_3 - M_{\mathrm{SAGA}}$ and adding column 3 to column 1 yields the determinant identity
   $$\det\bigl(I_3 - M_{\mathrm{SAGA}}(n, u)\bigr) = \frac{1}{n}\det\begin{pmatrix} \frac{u(2 - u)}{n} - \frac{u^2(n - 1)}{n^2} & \frac{2 u^2(n - 1)}{n^2} & -\frac{u^2(n - 1)}{n^2} \\ \frac{u - 1}{n} + \frac{u(n - 1)}{n^2} & \frac{1}{n} - \frac{u(n - 1)}{n^2} & \frac{u(n - 1)}{n^2} \\ 0 & 0 & 1 \end{pmatrix}.$$
   Expanding the upper-left $2 \times 2$ determinant directly gives
   $$\det(I_3 - M_{\mathrm{SAGA}}) = \frac{1}{n}\left[\frac{u(2n - (2n - 1)u)}{n^2}\cdot \frac{n - (n - 1)u}{n^2} - \frac{2 u^2(n - 1)}{n^2}\cdot \frac{u(2n - 1) - n}{n^2}\right] = \frac{u}{n^5}\Bigl[2 n^2 - n(2n - 1) u - (2n - 1)(n - 1) u^2\Bigr],$$
   proving (5.2). Solving the quadratic in $u$ for its unique positive root gives (5.3). For strict monotonicity in $n \ge 2$, note $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$ is the unique positive root of $F_n(u) := (2 - \frac{1}{n})(1 - \frac{1}{n}) u^2 + (2 - \frac{1}{n}) u - 2 = 0$; since every positive-power coefficient of $F_n(u)$ is strictly increasing in $n$, $F_{n+1}(u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)) > F_n(u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)) = 0$, hence $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n + 1) < u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$ for all $n \ge 2$. As $n \to \infty$, $F_n(u) \to 2 u^2 + 2 u - 2 = 0$, whose positive root is $\frac{\sqrt{5} - 1}{2} = \varphi^{-1}$.

2. **Common-kernel obstruction and spectral radius at $u = u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$.** For $A_2 = \begin{pmatrix} 1 & -u/n \\ 0 & 1 \end{pmatrix}$ ($u > 0$), the unique $1$-dimensional invariant subspace is $\mathrm{span}\{e_1\}$. Since $A_1 e_1 = (1 - u, 1)^\top \notin \mathrm{span}\{e_1\}$, $A_1$ and $A_2$ share no common $1$-dimensional invariant subspace. Hypothesis (2) of Lemma 2.2 holds from row 3 of (5.1) with $\alpha = \frac{1}{n} \in (0, 1)$. Thus for $u > u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, Lemma 2.2(2) proves universal exponential divergence.

   At any $u \in (0, u^\star]$ (where $u^\star := u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$), set $D(u) := n - (n - 1) u$ and define the symmetric matrix $\Sigma(u) := \begin{pmatrix} 1 & s_2(u) \\ s_2(u) & 1 \end{pmatrix}$ with
   $$s_2(u) := \frac{n - (2n - 1) u}{D(u)} = 1 - \frac{n u}{D(u)}. \tag{5.5}$$
   Since $u \le u^\star < 1$ (proved in Part 3 below), $D(u) > 1 > 0$, so $s_2(u) < 1$; moreover,
   $$1 + s_2(u) = \frac{2n - (3n - 2) u}{D(u)} > 0$$
   because evaluating $P_n(u) := 2n^2 - n(2n - 1) u - (2n - 1)(n - 1) u^2$ at $u = \frac{2n}{3n - 2}$ yields the exact identity
   $$P_n\Bigl(\frac{2n}{3n - 2}\Bigr) = -\frac{2 n^3(n - 1)}{(3n - 2)^2} < 0 \qquad \forall n \ge 2,$$
   proving $u \le u^\star < \frac{2n}{3n - 2}$ and hence $s_2(u) \in (-1, 1)$ and $\Sigma(u) \succ 0$ throughout $(0, u^\star]$. Direct algebraic expansion of $(I_3 - M_{\mathrm{SAGA}}(n, u))(1, s_2(u), 1)^\top$ shows that rows 2 and 3 vanish identically, while row 1 equals
   $$\frac{u(2n - (2n - 1)u)}{n^2} + \frac{2 u^2(n - 1)}{n^2} s_2(u) - \frac{u^2(n - 1)}{n^2} = \frac{u\, P_n(u)}{n^2 D(u)},$$
   so $(I - \mathcal{T})(\Sigma(u)) = \frac{u\, P_n(u)}{n^2 D(u)}\, e_1 e_1^\top$. Pairing this identity with the strictly positive definite adjoint eigenmatrix $Q_\star \succ 0$ from Lemma 2.2(1) ($\mathcal{T}^\star(Q_\star) = \rho Q_\star$, where $\rho := \rho(M_{\mathrm{SAGA}}(n, u))$) gives
   $$\bigl(1 - \rho\bigr)\langle Q_\star, \Sigma(u) \rangle = \bigl\langle Q_\star,\, (I - \mathcal{T})(\Sigma(u)) \bigr\rangle = \frac{u\, P_n(u)}{n^2 D(u)}\, (Q_\star)_{11}.$$
   Since $\langle Q_\star, \Sigma(u) \rangle > 0$ and $(Q_\star)_{11} > 0$:
   - For every subcritical $u \in (0, u^\star)$, $P_n(u) > 0$, forcing $1 - \rho > 0$ and hence $\rho(M_{\mathrm{SAGA}}(n, u)) < 1$ (excluding any earlier negative real or complex unit-circle crossing).
   - At the exact boundary $u = u^\star$, $P_n(u^\star) = 0$, forcing $\rho(M_{\mathrm{SAGA}}(n, u^\star)) = 1$ identically, with stationary covariance $\Sigma^\star := \Sigma(u^\star) \succ 0$ ($\mathcal{T}(\Sigma^\star) = \Sigma^\star$); Lemma 2.2(3) then proves universal boundary last-iterate non-convergence.

3. **All-$n$ separation (5.4).** Evaluating the quadratic $P_n(u) := 2n^2 - n(2n - 1) u - (2n - 1)(n - 1) u^2$ at $u = 1$ gives $P_n(1) = 2n^2 - 2n^2 + n - (2n^2 - 3n + 1) = -(2n^2 - 4n + 1) \le -1 < 0$ for every $n \ge 2$, proving $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) < 1$. Meanwhile, by Theorem 1, $u_{\mathrm{LSVRG}}^\star(1/n) > 1$ for every $n \ge 2$, and $\lim_{n \to \infty} u_{\mathrm{LSVRG}}^\star(1/n)/u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) = 1 / \varphi^{-1} = \varphi$. $\square$

---

## 6. Theorem 4: Variance-Cancelling Nonlinear Convergence of Convex SAGA Strictly Beyond $\frac{1}{3L}$ and $\frac{1}{2L}$

### Theorem 4 (Exact Variance-Cancelling Lyapunov Convergence of Convex SAGA for Every $n \ge 2$)
For every integer $n \ge 2$, define
$$u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) := \frac{2 n^2 - 6 n + 3 + \sqrt{12 n^2 - 20 n + 9}}{4(n - 1)^2}. \tag{6.1}$$
Then $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) > \frac{1}{2}$ for every $n \ge 2$ (with $u_{\mathrm{SAGA}}^{\mathrm{nl}}(2) = \frac{\sqrt{17} - 1}{4} \approx 0.780776$, $u_{\mathrm{SAGA}}^{\mathrm{nl}}(3) = \frac{3 + \sqrt{57}}{16} \approx 0.659365$, $u_{\mathrm{SAGA}}^{\mathrm{nl}}(4) = \frac{11}{18} \approx 0.611111$, and $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) = \frac{1}{2} + \frac{\sqrt{3} - 1}{2n} + O(n^{-2})$ as $n \to \infty$).

For every $f_1, \dots, f_n \in \mathcal{F}_{0, L}(\mathcal{H})$ on any real Hilbert space $\mathcal{H}$ ($\mu = 0$) and every $0 < u = \gamma L < u_{\mathrm{SAGA}}^{\mathrm{nl}}(n)$, choose the parameter $s \in (0, \frac{1}{2})$ as an explicit rational function of $(n, u)$ (rational for every rational $u$) as follows:
- If $0 < u < \frac{1}{2}$: set $s := u \in (0, \frac{1}{2})$, $a := \frac{u}{1 - u} \in (0, 1)$, $c := \frac{n \gamma u}{1 - u}$, $\beta := 0$;
- If $\frac{1}{2} \le u < u_{\mathrm{SAGA}}^{\mathrm{nl}}(n)$: set $Q_n(u) := 4(n - 1)^2 u^2 - 2(2n^2 - 6n + 3) u + n(n - 4) < 0$, $g_{1/2} := -\frac{Q_n(u)}{4} > 0$, $B := 1 + (2n - 1) u + (n - 1)^2(2u - 1) > 0$,
  $$\delta_s := \min\left\{\frac{1}{4},\;\; \frac{g_{1/2}}{B + \frac{n^2}{2}}\right\} \in \Bigl(0, \frac{1}{4}\Bigr], \qquad s := \frac{1}{2} - \delta_s \in \Bigl[\frac{1}{4}, \frac{1}{2}\Bigr), \qquad a := \frac{s}{1 - s} \in \Bigl[\frac{1}{3}, 1\Bigr), \tag{6.2}$$
  $$c := n a \gamma, \qquad \beta := \frac{n^2 \gamma(u - s)}{L}. \tag{6.3}$$

Define the variance-cancelling SAGA potential
$$V_k^{\mathrm{SAGA}} := \|x_k - x_\star\|^2 + 2 c\,\Phi_k - \beta \|\bar{v}_k\|^2, \qquad \Phi_k := \frac{1}{n}\sum_{i=1}^n D_{f_i}(\phi_i^k, x_\star), \quad \bar{v}_k := \frac{1}{n}\sum_{i=1}^n \nabla f_i(\phi_i^k). \tag{6.4}$$
Then $0 \le L\beta < c$, so $V_k^{\mathrm{SAGA}} \ge \|x_k - x_\star\|^2 + 2(c - L\beta)\Phi_k \ge 0$, and the iterates of (SAGA) satisfy
$$\mathbb{E}\bigl[V_{k+1}^{\mathrm{SAGA}} \mid \mathcal{F}_k\bigr] + 2\gamma(1 - a)\bigl(f(x_k) - f_\star\bigr) \le V_k^{\mathrm{SAGA}}. \tag{6.5}$$
Consequently, $\bar{x}_K := \frac{1}{K}\sum_{k=0}^{K-1} x_k$ obeys
$$\mathbb{E}\bigl[f(\bar{x}_K) - f_\star\bigr] \le \frac{V_0^{\mathrm{SAGA}}}{2\gamma(1 - a) K}, \qquad \sup_{k \ge 0} \mathbb{E}\bigl[\|x_k - x_\star\|^2\bigr] \le V_0^{\mathrm{SAGA}} < \infty. \tag{6.6}$$

### Proof of Theorem 4

First check $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) > \frac{1}{2}$ for all $n \ge 2$: the quadratic $Q_n(u) = 4(n - 1)^2 u^2 - 2(2n^2 - 6n + 3) u + n(n - 4)$ has positive leading coefficient $4(n - 1)^2 > 0$, discriminant $4(12n^2 - 20n + 9) = 4\bigl(12(n - 1)^2 + 4(n - 1) + 1\bigr) \ge 68 > 0$ for all $n \ge 2$, and value at $u = \frac{1}{2}$:
$$Q_n\Bigl(\frac{1}{2}\Bigr) = (n - 1)^2 - (2n^2 - 6n + 3) + n^2 - 4n = -2 < 0 \qquad \forall n \ge 2! \tag{6.7}$$
Hence its larger root $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n)$ strictly exceeds $\frac{1}{2}$ for every $n \ge 2$, and $Q_n(u) < 0$ holds for every $u \in [\frac{1}{2}, u_{\mathrm{SAGA}}^{\mathrm{nl}}(n))$.

Rescale $L = 1$ ($\gamma = u$) and write $p := \frac{1}{n}$. Using Lemma 2.1(1) for $x_{k+1} = x_k - u(\bar{u}_k + \tilde{u}_{i_k} - \tilde{v}_{i_k})$, the table average $\Phi_{k+1}$ satisfies $\mathbb{E}[\Phi_{k+1} \mid \mathcal{F}_k] - \Phi_k = p(F_x - \Phi_k)$, and the table gradient mean obeys the exact update
$$\bar{v}_{k+1} = \bar{v}_k + p(u_{i_k} - v_{i_k}) = \bigl((1 - p)\bar{v}_k + p\bar{u}_k\bigr) + p(\tilde{u}_{i_k} - \tilde{v}_{i_k}),$$
whose conditional squared norm expectation is
$$\mathbb{E}\bigl[\|\bar{v}_{k+1}\|^2 \mid \mathcal{F}_k\bigr] = \bigl\|(1 - p)\bar{v}_k + p\bar{u}_k\bigr\|^2 + p^2 \tilde{D}_k. \tag{6.8}$$
The key variance-cancelling phenomenon is that $-\beta \|\bar{v}_{k+1}\|^2$ contributes $-\beta p^2 \tilde{D}_k$ to $\mathbb{E}[V_{k+1}^{\mathrm{SAGA}} \mid \mathcal{F}_k]$, directly cancelling part of the $+u^2 \tilde{D}_k$ variance of $\|x_{k+1} - x_\star\|^2$!

Adding $2 u(1 - a) F_x + 2 u\,\mathcal{I}_3 + 2 a u\,\mathcal{I}_2$ (from Lemma 2.1(2)–(3), where $2 c p = 2 a u$ cancels $\Phi_k$ and $F_x$ identically):
1. **Centered residual block on $(\tilde{u}_i, \tilde{v}_i)$:** Its contribution is
   $$(u^2 - \beta p^2)\tilde{D}_k - u \tilde{U}_k - a u \tilde{V}_k.$$
   By the exact Hilbert-space identity $u \tilde{U}_k + a u \tilde{V}_k - \frac{a u}{1 + a}\tilde{D}_k = \frac{u}{1 + a}\cdot \frac{1}{n}\sum_{i=1}^n \|\tilde{u}_i + a\tilde{v}_i\|^2 \ge 0$, this block is $\le 0$ whenever
   $$u^2 - \beta p^2 \le \frac{a u}{1 + a} = s u. \tag{6.9}$$
   - In Regime 1 ($0 < u < \frac{1}{2}$, $s = u$, $\beta = 0$): $u^2 - 0 = s u$ holds with equality, and the mean $(\bar{u}_k, \bar{v}_k)$ block is $-(u(1 - u)\|\bar{u}_k\|^2 + a u \|\bar{v}_k\|^2) \le 0$ immediately!
   - In Regime 2 ($\frac{1}{2} \le u < u_{\mathrm{SAGA}}^{\mathrm{nl}}(n)$, $\beta = n^2 u(u - s)$): $u^2 - \beta p^2 = u^2 - u(u - s) = s u$, so (6.9) holds with **exact equality**!

2. **Mean block on $(\bar{u}_k, \bar{v}_k)$ in Regime 2:** Let $t := \beta p = n u(u - s) > 0$. Negating the $(\bar{u}_k, \bar{v}_k)$ quadratic form yields the $2 \times 2$ matrix
   $$M_{\mathrm{mean}} = \begin{pmatrix} u - u^2 + p t & (1 - p) t \\ (1 - p) t & a u - (2 - p) t \end{pmatrix} = \begin{pmatrix} u(1 - s) & (n - 1) u(u - s) \\ (n - 1) u(u - s) & u\bigl(\frac{s}{1 - s} - (2n - 1)(u - s)\bigr) \end{pmatrix}. \tag{6.10}$$
   Clearly $M_{11} = u(1 - s) > 0$, and its determinant factors as
   $$\det(M_{\mathrm{mean}}) = u^2\, g_n(s; u), \qquad g_n(s; u) := s - (2n - 1)(1 - s)(u - s) - (n - 1)^2(u - s)^2. \tag{6.11}$$
   Writing $s = \frac{1}{2} - \delta_s$ with $\delta_s \in (0, \frac{1}{4}]$, expanding $g_n(\frac{1}{2} - \delta_s; u)$ in powers of $\delta_s$ gives the exact polynomial identity
   $$g_n\Bigl(\frac{1}{2} - \delta_s;\, u\Bigr) = g_{1/2} - B\,\delta_s - n^2 \delta_s^2, \tag{6.12}$$
   where $g_{1/2} = -\frac{Q_n(u)}{4} > 0$ and $B = 1 + (2n - 1) u + (n - 1)^2(2u - 1) > 0$. Since $0 < \delta_s \le \frac{1}{4} < \frac{1}{2}$, we have $n^2 \delta_s^2 < \frac{n^2}{2}\delta_s$, and by (6.2),
   $$g_n(s; u) > g_{1/2} - \Bigl(B + \frac{n^2}{2}\Bigr)\delta_s \ge 0.$$
   Thus $\det(M_{\mathrm{mean}}) > 0$ and $M_{11} > 0$, which forces $M_{\mathrm{mean}} \succ 0$ and in particular $M_{22} > 0$, i.e.,
   $$(2n - 1)(u - s) < \frac{s}{1 - s} = a \implies \beta = n^2 u(u - s) < \frac{n^2}{2n - 1} a u < n a u = c \qquad (\text{since } 2n - 1 > n\ \forall n \ge 2)!$$
   Therefore $0 < \beta < c$ (so $V_k^{\mathrm{SAGA}} \ge \|x_k - x_\star\|^2 + 2(c - \beta)\Phi_k \ge 0$ by Lemma 2.1(2)) and (6.5) holds! Taking total expectations and telescoping gives (6.6). $\square$

---

## 7. Exact Machine Verification Summary

The accompanying pure-Python stdlib verifier `verify.py` executes with zero `float`/`complex` arithmetic, zero `assert` statements (passing cleanly under `python3 -I -O verify.py`), and a self-contained exact multivariate polynomial ring over $\mathbb{Q}$ (`Poly`):
1. **All-parameter symbolic proofs** over $\mathbb{Q}[p, u, \theta, \rho, n, s, \delta_s]$: verifies the core algebraic identities in Theorems 1–4 identically as exact polynomials (including the shifted-snapshot $3 \times 3$ Schur decomposition in Theorem 1(a) for both high- and low-step regimes, the exact $3 \times 3$ determinants (3.9) and (5.2), the bisymmetric Schur complement and $N(p, tp) = p^2[2(1-t)(4-t) - pt(2-t^2)]$ identity in Theorem 2(a)–(b), and the exact SAGA variance-cancelling determinant (6.11)–(6.12) in Theorem 4).
2. **Exact rational $LDL^\top$, boundary covariance, and super-$\frac{1}{L}$ certificates:** verifies exact rational $LDL^\top$ decompositions for Theorem 1(b), Theorem 2(b) (across $(p, q)$ grids), Theorem 2(c) (concrete $\gamma = \frac{1}{L}$ and $\gamma = \frac{11}{10 L}$ certificates achieving up to $10.08\times \rho_{\mathrm{KHR}}$), Theorem 4(a) (across $n \in \{2, 3, 4, 5, 10, 50, 100\}$, including upper-vs.-lower certified ordering $u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) < u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$), exact rational boundary stationary covariances $\Sigma^\star \succ 0$ for L-SVRG ($p = 1, n = 3, m = 2$; $p = \frac{1}{7}, n = 19, m = 7$) and exact quadratic-field boundary checks plus subcritical residual checks for SAGA ($n \in \{2, 3, 4, 5, 10, 50, 100\}$), complemented by finite-time exact rational second-moment trajectory corroboration from canonical deterministic initialization $s_0 = (1, 1, 1)^\top$ past $u_{\mathrm{LSVRG}}^\star(p)$ and $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$.
3. **Strong adversarial negative controls & helper edge-case tests:** confirms failure when perturbing $u$ past $u_{\mathrm{LSVRG}}^\star(p)$ or $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n)$, when dropping $\theta > \frac{u}{2}$ (producing explicit negative potential $V = -\frac{19}{64} < 0$ on unit-curvature quadratics at $(x, w) = (-\frac{1}{8}, 1)$), when pushing Theorem 2(b)'s rate too high inside the admissible domain $\rho < p$ ($t = \frac{19}{20}$ at $p = \frac{1}{2}$ giving $m_1 < 0$ and $W_- < 0$), and when flipping the sign of $\beta$ in Theorem 4, plus exact integer square-root/quadratic-field helper unit tests on zero, square, and boundary radicands.

---

## References

1. A. Defazio, F. Bach, and S. Lacoste-Julien (2014). *SAGA: A Fast Incremental Gradient Method With Support for Non-Strongly Convex Composite Objectives*. Advances in Neural Information Processing Systems 27 (NeurIPS 2014), pp. 1646–1654. `arXiv:1407.0202v3`; DOI `10.48550/arXiv.1407.0202`.
2. D. Kovalev, S. Horváth, and P. Richtárik (2020). *Don't Jump Through Hoops and Remove Those Loops: SVRG and Katyusha are Better Without the Outer Loop*. Proceedings of the 31st International Conference on Algorithmic Learning Theory (ALT 2020), PMLR 117:451–467. `arXiv:1901.08689v2`; DOI `10.48550/arXiv.1901.08689`.
3. R. Johnson and T. Zhang (2013). *Accelerating Stochastic Gradient Descent using Predictive Variance Reduction*. Advances in Neural Information Processing Systems 26 (NeurIPS 2013), pp. 315–323.
4. T. Hofmann, A. Lucchi, S. Lacoste-Julien, and B. McWilliams (2015). *Variance Reduced Stochastic Gradient Descent with Neighbors*. Advances in Neural Information Processing Systems 28 (NeurIPS 2015), pp. 2305–2313. `arXiv:1506.03662v4`; DOI `10.48550/arXiv.1506.03662`.
5. B. Hu, P. Seiler, and A. Rantzer (2017). *A Unified Analysis of Stochastic Optimization Methods Using Jump System Theory and Quadratic Constraints*. Proceedings of Machine Learning Research (COLT 2017), PMLR 65:1157–1189. `arXiv:1706.08141v1`.
6. N. Gazagnadou, R. M. Gower, and J. Salmon (2019). *Optimal Mini-Batch and Step Sizes for SAGA*. Proceedings of the 36th International Conference on Machine Learning (ICML 2019), PMLR 97:2142–2150. `arXiv:1902.00071v3`.
7. X. Qian, Z. Qu, and P. Richtárik (2021). *L-SVRG and L-Katyusha with Arbitrary Sampling*. Journal of Machine Learning Research 22(112):1–47. `arXiv:1906.01481v1`.
8. M. Morin and P. Giselsson (2022). *Cocoercivity, smoothness and bias in variance-reduced stochastic gradient methods*. Numerical Algorithms 91(2):749–772. DOI `10.1007/s11075-022-01280-4`.
9. M. Morin and P. Giselsson (2025). *Sampling and Update Frequencies in Proximal Variance-Reduced Stochastic Gradient Methods*. Journal of Optimization Theory and Applications 205(3), article 58. DOI `10.1007/s10957-025-02671-y`.
10. F. Zhu, R. W. Heath, and A. Mitra (2026). *A Short and Unified Convergence Analysis of the SAG, SAGA, and IAG Algorithms*. `arXiv:2602.05304v2` (21 May 2026).
11. K. Fareed and A. Lodhi (2026). *Variance Reduction Note 5: The Convergence of Loopless SVRG*. `arXiv:2611.32751v1` (November 2026).
