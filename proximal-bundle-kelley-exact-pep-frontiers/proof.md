# Exact Performance Estimation, Null-Step and Serious-Step Phase Transitions, Memory-Truncation Sharpness, Bidirectional Separations, Inexact-Oracle Thresholds, and Smooth Adaptation for Proximal Bundle, Kelley Cutting-Plane, and Subgradient Methods

## 1. Introduction, Function Classes, and Algorithmic Definitions

We establish five exact performance estimation, model-update phase-transition, memory-truncation, separation, and inexact-oracle robustness theorems comparing three foundational families of first-order convex optimization methods: the **Proximal Bundle Method (`PBM`)** (Lemaréchal, 1975; Kiwiel, 1983, 1985, 1990, 2000, 2006; de Oliveira, Sagastizábal, & Lemaréchal, 2014; Liang & Monteiro, 2021, 2024; Díaz & Grimmer, 2023), **Kelley's Cutting-Plane Method (`KCP`)** (Kelley, 1960), and the **Subgradient Method (`SM` / `PSG`)** (cf. Millán & Machado, 2019). Every upper bound is proved via an explicit algebraic, quadratic-duality, or rank-1 `LDL^T` Performance Estimation Problem (PEP) certificate; every sharpness claim and separation is realized by an explicit rational witness verified without floating-point arithmetic in [`verify.py`](verify.py).

### 1.1 Hilbert Space and Function Classes

Let $(\mathcal{H}, \langle \cdot, \cdot \rangle, \|\cdot\|)$ be a real Hilbert space (with finite-dimensional specializations $\mathcal{H} = \mathbb{R}^d$). We study the following standard convex function classes:

1. **Nonsmooth $M$-Lipschitz convex functions $\mathcal{C}_{0, M}(\mathcal{H})$** ($M > 0$): proper convex functions $f : \mathcal{H} \to \mathbb{R}$ satisfying $|f(x) - f(y)| \le M\|x - y\|$ for all $x, y \in \mathcal{H}$, equivalently $\|g\| \le M$ for every $x \in \mathcal{H}$ and every $g \in \partial f(x)$. By the exact nonsmooth interpolation theorem of Taylor, Hendrickx, & Glineur (*SIAM J. Optim.* 2017, `doi:10.1137/16M108104X`), a finite dataset $\{(x_i, f_i, g_i)\}_{i \in I}$ is $\mathcal{C}_{0, M}$-interpolable if and only if
   $$
   f_i - f_j - \langle g_j, x_i - x_j \rangle \ge 0 \quad \forall i, j \in I, \qquad \text{and} \qquad \|g_i\| \le M \quad \forall i \in I, \tag{1}
   $$
   realized globally by the piecewise-linear $M$-Lipschitz function $f(x) = \max_{j \in I}\big(f_j + \langle g_j, x - x_j \rangle\big)$.

2. **$\mu$-Strongly convex functions $\mathcal{C}_{\mu}(\mathcal{H})$ and bounded-subgradient restrictions $\mathcal{C}_{\mu, M}(\mathcal{D})$** ($\mu > 0$): proper convex functions $f : \mathcal{H} \to \mathbb{R}$ such that $f - \frac{\mu}{2}\|\cdot\|^2$ is convex, i.e.,
   $$
   f(y) \ge f(x) + \langle g, y - x \rangle + \frac{\mu}{2}\|y - x\|^2 \qquad \forall x, y \in \mathcal{H},\; g \in \partial f(x). \tag{2}
   $$
   Because no globally $\mu$-strongly convex function on $\mathcal{H}$ can be globally $M$-Lipschitz on all of $\mathcal{H}$, whenever an $M$-Lipschitz bound is combined with $\mu > 0$, we state explicitly the domain $\mathcal{C}_{\mu, M}(\mathcal{D}) := \{f \in \mathcal{C}_\mu(\mathcal{H}) : \|g\| \le M \text{ for all } x \in \mathcal{D},\, g \in \partial f(x)\}$ on a closed convex set $\mathcal{D}$ containing the algorithm's trajectory.

3. **Smooth (strongly) convex functions $\mathcal{F}_{\mu, L}(\mathcal{H})$** ($0 \le \mu < L < \infty$): continuously differentiable $\mu$-strongly convex functions $f : \mathcal{H} \to \mathbb{R}$ with $L$-Lipschitz continuous gradient $\nabla f$, characterized by the Taylor–Hendrickx–Glineur interpolation inequality (*Math. Program.* 2017, `doi:10.1007/s10107-016-1009-3`):
   $$
   f(x) - f(y) - \langle \nabla f(y), x - y \rangle \ge \frac{1}{2(L - \mu)}\|\nabla f(x) - \nabla f(y)\|^2 + \frac{\mu L}{2(L - \mu)}\|x - y\|^2 - \frac{\mu}{L - \mu}\langle \nabla f(x) - \nabla f(y), x - y \rangle. \tag{3}
   $$
   For $\mu = 0$, (3) reduces to $f(x) - f(y) - \langle \nabla f(y), x - y \rangle \ge \frac{1}{2L}\|\nabla f(x) - \nabla f(y)\|^2$, and the descent lemma reads $f(x) \le f(y) + \langle \nabla f(y), x - y \rangle + \frac{L}{2}\|x - y\|^2$.

Throughout, whenever $f$ attains a global minimizer $x^* \in \arg\min_{x \in \mathcal{H}} f(x)$ (or on a compact convex domain $\mathcal{D}$), we denote $f^* := f(x^*)$ and the primal suboptimality $\Delta(x) := f(x) - f^*$.

### 1.2 Exact Definitions of `PBM`, `KCP`, and `SM`

1. **Proximal Bundle Method (`PBM`)** with proximal parameter $\rho > 0$ (stepsize $t = 1/\rho$) and descent parameter $\beta \in (0, 1)$:
   At iteration $k \ge 0$, `PBM` maintains a **serious center** $\hat{x}_k \in \mathcal{H}$ and a closed convex piecewise-linear **lower model** $\hat{f}_k(x) := \max_{i \in \mathcal{B}_k}(a_i + \langle s_i, x \rangle)$ built from a finite bundle $\mathcal{B}_k$ of valid linear minorants $\hat{f}_k \le f$ (with $\|s_i\| \le M$ when $f \in \mathcal{C}_{0, M}$).
   - *Proximal subproblem (strictly unique minimizer):*
     $$
     x_{k+1} := \arg\min_{x \in \mathcal{H}} \phi_k(x), \qquad \phi_k(x) := \hat{f}_k(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2, \qquad m_k := \phi_k(x_{k+1}). \tag{4}
     $$
     Strong convexity of $\phi_k$ guarantees $x_{k+1}$ is strictly unique (zero tie-breaking ambiguity in the QP). By KKT optimality, there exist simplex weights $\lambda \in \Delta(\mathcal{B}_k)$ supported on active cuts ($a_i + \langle s_i, x_{k+1} \rangle = \hat{f}_k(x_{k+1})$ for $\lambda_i > 0$) defining the **aggregate subgradient** and **aggregate linear model**:
     $$
     \bar{s}_{k+1} := \sum_{i \in \mathcal{B}_k} \lambda_i s_i = -\rho(x_{k+1} - \hat{x}_k) \in \partial \hat{f}_k(x_{k+1}), \qquad \bar{\ell}_{k+1}(x) := \hat{f}_k(x_{k+1}) + \langle \bar{s}_{k+1}, x - x_{k+1} \rangle \le \hat{f}_k(x) \le f(x). \tag{5}
     $$
   - *Exact Algebraic Aggregate Identities:* Completing the square using $\bar{s}_{k+1} + \rho(x_{k+1} - \hat{x}_k) = 0$ yields
     $$
     \bar{\ell}_{k+1}(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2 \;=\; m_k + \frac{\rho}{2}\|x - x_{k+1}\|^2 \qquad \forall x \in \mathcal{H}. \tag{6}
     $$
     Define the **predicted model decrease** $v_k := f(\hat{x}_k) - \hat{f}_k(x_{k+1})$, the **regularized proximal gap** $\tilde{v}_k := f(\hat{x}_k) - m_k$, and the **aggregate linearization error** $e_k := f(\hat{x}_k) - \bar{\ell}_{k+1}(\hat{x}_k) \ge 0$. Evaluating (6) at $x = \hat{x}_k$ gives the exact identities
     $$
     v_k = e_k + \rho\|x_{k+1} - \hat{x}_k\|^2 = e_k + \frac{\|\bar{s}_{k+1}\|^2}{\rho}, \qquad \tilde{v}_k = e_k + \frac{\rho}{2}\|x_{k+1} - \hat{x}_k\|^2 = e_k + \frac{\|\bar{s}_{k+1}\|^2}{2\rho}, \qquad v_k = \tilde{v}_k + \frac{\|\bar{s}_{k+1}\|^2}{2\rho}. \tag{7}
     $$
   - *Oracle query and descent test:* Query $(f(x_{k+1}), g_{k+1})$ with $g_{k+1} \in \partial f(x_{k+1})$, forming the new cut $\ell_{k+1}(x) := f(x_{k+1}) + \langle g_{k+1}, x - x_{k+1} \rangle \le f(x)$.
     * **Serious step:** If $f(\hat{x}_k) - f(x_{k+1}) \ge \beta v_k$, set $\hat{x}_{k+1} := x_{k+1}$.
     * **Null step:** If $f(\hat{x}_k) - f(x_{k+1}) < \beta v_k$ (equivalently $r_k := f(x_{k+1}) - \hat{f}_k(x_{k+1}) > (1 - \beta) v_k$), keep $\hat{x}_{k+1} := \hat{x}_k$.
   - *Model-update variants:*
     * **Full-memory `PBM`:** $\hat{f}_{k+1} = \max\{\hat{f}_k, \ell_{k+1}\}$ (retains all past cuts; after a serious step, either retains all cuts or resets to $\{\ell_{k+1}\}$ — we specify both explicitly where relevant).
     * **Two-cut aggregate `PBM` (Kiwiel, 1990):** $\hat{f}_{k+1} = \max\{\bar{\ell}_{k+1}, \ell_{k+1}\}$ on null steps (minimal two-cut memory), and resets to $\hat{f}_{k+1} = \ell_{k+1}$ (or $\max\{\bar{\ell}_{k+1}, \ell_{k+1}\}$) on serious steps.
     * **One-cut `PBM` (no aggregation):** $\hat{f}_{k+1} = \ell_{k+1}$ after every step.

2. **Kelley's Cutting-Plane Method (`KCP`)** (Kelley, 1960): On a compact convex domain $\mathcal{D} \subset \mathbb{R}^d$, `KCP` maintains the full cutting-plane model $\hat{f}_k(x) = \max_{0 \le i \le k} \ell_i(x)$ and selects any global minimizer $x_{k+1} \in \arg\min_{x \in \mathcal{D}} \hat{f}_k(x)$ (formally $\rho = 0$ on $\mathcal{D}$; in constrained convex programming $\min\{c^\top x : g(x) \le 0,\, x \in \mathcal{D}\}$, `KCP` minimizes $c^\top x$ over $\{x \in \mathcal{D} : \ell_{g, i}(x) \le 0,\, i \le k\}$).

3. **Subgradient Method (`SM` / `PSG`):** Starting from $x_0 \in \mathcal{D}$, `SM` updates $x_{k+1} = \Pi_{\mathcal{D}}(x_k - \eta_k g_k)$ with $g_k \in \partial f(x_k)$ and stepsize $\eta_k > 0$.

### 1.3 Summary of Contributions and Prior-Art Attribution

| Result | Scope & Classification | Main Exact Statements |
|---|---|---|
| **Theorem 1** | `PARTIAL_OVERLAP` (Kiwiel 1983, 1990, 2000; Díaz–Grimmer 2023 Eq. (2.7)/Claim 1/Thm. 2.1; Lin–Zhang 2026 Lemma 4.1/Prop. 4.1; Liao–Zheng 2026) | Exact 4-regime 1-update model-update PEP frontier $\Phi_{\mathrm{null}}(\tau; \beta)$ over arbitrary valid lower models on $\mathcal{C}_{0, M}$ with exact phase transition at $\beta_c = \frac{1}{2}$ (Regimes I–II govern center-cut PBM where $\tau \le \frac{1}{2}$; $4\times$ sharper than $\frac{(1-\beta)^2}{8}\tau^2$ as $\tau \to 0^+$); exact universal 1-update collapse $\tilde{v}_1 \le \frac{5 M^2}{2\rho}$ over arbitrary initial lower models; telescoping potential $\Psi(u) = \frac{1}{u} - \ln u$ with exact ceiling first-passage bound $\lceil B \rceil$; sharp piecewise predicted-decrease bound $v_k \ge \frac{\Delta_k^2}{\rho R^2}$ ($\Delta_k \le \frac{\rho R^2}{2}$) / $\Delta_k - \frac{\rho R^2}{4}$ ($\Delta_k \ge \frac{\rho R^2}{2}$) on $\mathcal{C}_{0, M}$ and $\Delta_{k+1} \le (1 - \frac{2\beta\mu}{2\mu+\rho})\Delta_k$ on $\mathcal{C}_\mu$ (zero-gap tight for $\beta \in (0, \frac{3\mu+2\rho}{2(2\mu+\rho)}]$, $2\times$ sharper than Díaz–Grimmer and $8\times$ sharper than Lin–Zhang Prop. 4.1 for $\rho \gg \mu$); exact upper-bound minimizer $\beta^\star = \frac{1}{3}$ ($C(\frac{1}{3}) = \frac{27}{4}$). |
| **Theorem 2** | `PARTIAL_OVERLAP` (Kiwiel 1983, 1985, 1990; Liang–Monteiro 2021, 2024; Lin–Zhang 2026) | Exact 1-cut `PBM` = `SM` identity when the 1-cut model is the center cut $\ell_{\hat{x}_k}$, plus exact $x_0 = \frac{1+\beta}{2}\frac{M}{\rho}$ phase transition separating 1-cut `PBM` permanent period-2 null-step cycling from 2-cut arrival at $x^* = 0$; exact 2-cut vs. full-memory equivalence regimes ($K \le 1$ null steps and identical 1-update model-update PEP frontier); exact minimal $(K = 2, d = 1)$ all-$\beta \in (0, 1)$ separation where 3-cut `PBM` reaches $x^*$ with gap $0$ while 2-cut `PBM` takes a null step with exact suboptimality $\frac{5\beta^2}{8(2+\beta)}$; finite 2D Pythagorean 3-facet cone separation at $k = 2$ (3-cut reaches $(0, 0)$ while 2-cut takes a serious step with suboptimality $\frac{24531}{438500} > 0$). |
| **Theorem 3** | `PARTIAL_OVERLAP` (Kelley 1960; Nemirovski 1995; Nesterov 2018; Drori–Teboulle 2016) | Exact zero-gap universal proximal-stabilization threshold $\rho_{\mathrm{stab}} = \frac{L}{2(1-\beta)}$ on $\mathcal{F}_{0, L}(\mathcal{H})$ (zero null steps ever iff $\rho \ge \rho_{\mathrm{stab}}$) and 1D V-function thresholds $\frac{M}{2x_0}, \frac{(1+\beta)M}{2x_0}$; explicit pure-rational box-constrained hypercube witness $f_d \in \mathcal{C}_{0,1}(\mathbb{R}^{d+1})$ on $\mathcal{D}_d = [-1,1]^d\times[0,1]$ where `KCP` (under extreme-point selection) executes $2^d$ strictly differentiable vertex steps with zero decrease ($f_d = \frac{2}{d}$) while box-projected `PBM`/`SM` reach $f_d = 0$ in $1$ step ($\rho = \frac{2}{d}$) or $\lceil d/2 \rceil$ steps ($\rho = 1$); exact finite polyhedral termination lemma ($\le m+1$ calls) and reverse $(d+1)$-facet cone pre-crossing separation ($\le d+2$ calls for `KCP` vs. $\Omega(MR/\varepsilon)$ for fixed-$\rho$ `PBM`/`SM` before crossing $0$ and $\Omega(M^2R^2/\varepsilon^2)$ for diminishing `SM`). |
| **Theorem 4** | `PARTIAL_OVERLAP` (Kiwiel 2006; de Oliveira–Sagastizábal–Lemaréchal 2014; Devolder–Glineur–Nesterov 2014; Millán–Machado 2019 Lemma 2) | Exact parallelogram `LDL^T` `PBM` nonpositive-observed-gap ceilings under $|\tilde{f} - f| \le \delta$: $\sqrt{2\rho R^2 \delta}$ ($\delta \le \frac{\rho R^2}{8}$) / $2\delta + \frac{\rho R^2}{4}$ on $\mathcal{C}_{0,M}$ (sharp when witness slope $s \le M$) and $(2 + \frac{\rho}{\mu})\delta$ on $\mathcal{C}_\mu$ (zero gap!) plus exact 1-step noisy-test failure threshold $\delta_{\mathrm{crit}} = \frac{1-\beta}{2-\beta} v_k^{\mathrm{true}}$ (and $\frac{1-\beta}{2} v_k^{\mathrm{true}}$ for frozen exact RHS, yielding piecewise necessary rejection bound $\Delta_k < \sqrt{\rho R^2 C}$ for $C \le \frac{\rho R^2}{4}$ and $\Delta_k < C + \frac{\rho R^2}{4}$ above, $C = \frac{2-\beta}{1-\beta}\delta$); exact constrained `KCP` LP-infeasibility / $\frac{\delta}{\alpha}$-collapse and box-constrained `KCP` single-cut $\delta_g R$ overcut collapse; contrasted with `SM`'s zero value-noise sensitivity and exact $1\cdot\delta$ additive floor in the horizon-tuned or non-summable diminishing-stepsize limit ($\eta_k \to 0, \sum \eta_k = \infty$). |
| **Theorem 5** | `PARTIAL_OVERLAP` (Taylor–Hendrickx–Glineur 2018 Thm. 3.3; Díaz–Grimmer 2023; Liao–Zheng 2026 Lemma 4, Cor. 1–2, Prop. 1 & 3) | Exact 3-regime $C^1$-smooth zero-gap 1-update model-update PEP contraction frontier $\gamma_{\mathrm{smooth}}(\rho/L)$ over arbitrary valid lower models ($\delta_j > 0$) on $\mathcal{F}_{0,L}(\mathcal{H})$ and $\mathcal{F}_{\mu,L}(\mathcal{H})$: $\frac{L}{L+\rho}$ ($\rho \le L$), $\frac{3L-\rho}{4L}$ ($L \le \rho \le 2L$), $\frac{L^2}{\rho^2}$ ($\rho \ge 2L$) — strictly sharpening Liao–Zheng (2026) for all $\rho > L$ by up to $\Theta(\rho/L)$; exact candidate-iterate overshoot ceiling $(\frac{L}{\rho}-1)^2$ ($0 < \rho \le \frac{L}{2}$) and $1$ ($\rho \ge \frac{L}{2}$, $\mu=0$) plus valid multi-cut contraction bound for $\mu > 0, \rho > \frac{L}{2}$ vs. strict monotonicity of $\hat{x}_k$; explicit parameter-free smooth linear-convergence bound on $\mathcal{F}_{\mu, L}$. |

---

## 2. Theorem 1: Exact Null-Step & Serious-Step PEP Frontiers and Exact $\beta$-Phase Transitions

**Theorem 1 (Exact 4-Regime 1-Null-Step PEP Frontier, Universal $\frac{5}{2}$ Gap Collapse, Exact 1-Serious-Step Contraction, and $\beta$-Phase Transitions).**
*Let $\mathcal{H}$ be a real Hilbert space, $M > 0$, $\rho > 0$, and $\beta \in (0, 1)$. Consider `PBM` with any valid lower-model sequence $\hat{f}_j \le f$ whose subgradients lie in $B_M(0)$ (when $f \in \mathcal{C}_{0, M}$) and whose null-step updates satisfy $\hat{f}_{j+1} \ge \max\{\bar{\ell}_{j+1}, \ell_{j+1}\}$ (covering both two-cut aggregate `PBM` and full-memory `PBM`).*

1. **(Exact 4-Regime 1-Null-Step PEP Frontier on $\mathcal{C}_{0, M}(\mathcal{H})$ and Critical Transition $\beta_c = \frac{1}{2}$).**
   *Let $f \in \mathcal{C}_{0, M}(\mathcal{H})$ and define the dimensionless regularized proximal gap $\tau_j := \frac{\rho \tilde{v}_j}{M^2} > 0$, where $\tilde{v}_j = f(\hat{x}) - m_j$. If iteration $j$ is a null step ($f(\hat{x}) - f(x_{j+1}) < \beta v_j$, or its closure $\le \beta v_j$), then*
   $$
   \tau_j - \tau_{j+1} \;=\; \frac{\rho (m_{j+1} - m_j)}{M^2} \;\ge\; \Phi_{\mathrm{null}}(\tau_j; \beta), \tag{8}
   $$
   *where $\Phi_{\mathrm{null}}(\tau; \beta)$ is the exact continuous 4-regime function*
   $$
   \Phi_{\mathrm{null}}(\tau; \beta) :=
   \begin{cases}
   \dfrac{(1 - \beta)^2}{2}\big(\sqrt{1 + 2\tau} - 1\big)^2, & \text{(Regime I)}\;\; 0 < \tau \le \min\!\left(\dfrac{3}{2},\; \dfrac{1 - \beta^2}{2\beta^2}\right), \\[12pt]
   \dfrac{(1 - \beta)^2}{2\beta^2}\left(\dfrac{1 - \sqrt{1 - 2\beta^2 \tau}}{1 + \beta - \sqrt{1 - 2\beta^2 \tau}}\right)^{\!2}, & \text{(Regime II, only for }\beta > \tfrac{1}{2}\text{)}\;\; \dfrac{1 - \beta^2}{2\beta^2} < \tau < \dfrac{2 - \beta}{2\beta}, \\[12pt]
   \dfrac{1}{8}\,\tilde{r}(\tau; \beta)^2, & \text{(Regime III)}\;\; \tau \ge \tau_{\mathrm{III}}(\beta) \;\text{ and }\; \tilde{r}(\tau; \beta) \le 4, \\[10pt]
   \tilde{r}(\tau; \beta) - 2, & \text{(Regime IV)}\;\; \tau \ge \tau_{\mathrm{III}}(\beta) \;\text{ and }\; \tilde{r}(\tau; \beta) > 4,
   \end{cases} \tag{9}
   $$
   *with $\tau_{\mathrm{III}}(\beta) := \min\!\left(\frac{3}{2},\, \frac{2-\beta}{2\beta}\right)$ (equivalently $\tau_{\mathrm{III}}(\beta) = \frac{3}{2}$ for $\beta \le \frac{1}{2}$ and $\tau_{\mathrm{III}}(\beta) = \frac{2-\beta}{2\beta}$ for $\beta > \frac{1}{2}$), and $\tilde{r}(\tau; \beta) := \max\!\left((1 - \beta)(\tau + \frac{1}{2}),\; \tau - \frac{1}{2}\right)$.*
   *The threshold $\beta_c = \frac{1}{2}$ is an exact phase transition: Regime II exists if and only if $\beta > \frac{1}{2}$ (where $\frac{1-\beta^2}{2\beta^2} < \frac{2-\beta}{2\beta} < \frac{3}{2}$). As $\tau \to 0^+$, $\Phi_{\mathrm{null}}(\tau; \beta) = \frac{(1-\beta)^2}{2}\tau^2(1 - \tau + O(\tau^2))$, which is **exactly $4\times$ sharper** than the classical bound $\frac{(1-\beta)^2}{8}\tau^2$.*
   *Moreover, (8) is **zero-gap tight as a 1-update model-update frontier over arbitrary valid convex lower models $\hat{f}_j \le f$** (with subgradients in $B_M(0)$): for every $(\tau, \beta) \in (0, \infty) \times (0, 1)$, there is an explicit 1D 3-piece piecewise-linear function $f \in \mathcal{C}_{0, M}(\mathbb{R})$ and a valid lower minorant $\hat{f}_j = \bar{\ell} \le f$ attaining equality in (8) on the null-step closure $f(\hat{x}) - f(x_{j+1}) \le \beta v_j$ (and coming arbitrarily close for strict $< \beta v_j$). Note that in a conventionally initialized `PBM` run whose model includes a center cut $\ell_{\hat{x}}$ at initialization and after every serious step, $\tilde{v}_0 \le \frac{M^2}{2\rho}$ ($\tau_0 \le \frac{1}{2}$) at the start of every null streak, and retaining the aggregate makes $m_j$ nondecreasing within the streak, so $\tau_j \le \frac{1}{2}$ throughout every null streak (thus Regimes I–II govern conventionally initialized trajectories, whereas Regimes III–IV and the $\frac{5}{2}$ attainment below describe arbitrary valid initial lower models $\hat{f}_0 \le f$).*

2. **(Universal 1-Update Gap Collapse and Telescoping $K$-Null-Step Ceiling).**
   - *(a) Universal 1-update collapse (over arbitrary valid lower models):* For **every** $\beta \in (0, 1)$, **every** $\rho > 0$, **every** $M > 0$, and **every** initial regularized model gap $\tilde{v}_0 \in (0, \infty)$ arising from any valid lower model $\hat{f}_0 \le f$ with subgradients in $B_M(0)$, a single null step reduces $\tilde{v}_1$ to
     $$
     \tilde{v}_1 \;\le\; \frac{5 M^2}{2\rho} \qquad \Longleftrightarrow \qquad \tau_1 \;\le\; \frac{5}{2}, \tag{10}
     $$
     *and this constant $\frac{5}{2}$ is exact over arbitrary valid initial lower models: it is attained with zero gap on the null-step closure for every $\tau_0 \ge \max(\frac{9}{2},\, \frac{2-\beta}{2\beta})$ (and approached arbitrarily closely on strict null steps when $\tau_0 = \frac{2-\beta}{2\beta}$ is the active lower threshold).*
   - *(b) Telescoping $K$-null-step potential and first-passage ceiling:* Along any null-step streak remaining in Regime I, let $u_j := \sqrt{1 + 2\tau_j} - 1 \in (0, \min(1, \frac{1-\beta}{\beta})]$ (so $\tau_j = u_j + \frac{1}{2}u_j^2$). Then the exact rational difference and logarithmic potential $\Psi(u) := \frac{1}{u} - \ln u$ satisfy
     $$
     \Psi(u_{j+1}) - \Psi(u_j) \;\ge\; \left(\frac{1}{u_{j+1}} - \frac{1}{u_j}\right) + \frac{u_j - u_{j+1}}{u_j} \;=\; \frac{(u_j - u_{j+1})(1 + u_{j+1})}{u_j u_{j+1}} \;>\; \frac{\tau_j - \tau_{j+1}}{u_j^2} \;\ge\; \frac{(1 - \beta)^2}{2}. \tag{11}
     $$
     *Consequently, setting $B := \frac{2}{(1 - \beta)^2}\left(\frac{1}{u_{\mathrm{end}}} - \frac{1}{u_a} + \ln\frac{u_a}{u_{\mathrm{end}}}\right) > 0$, the strict per-step increment (11) implies that the number of consecutive Regime-I null steps remaining strictly above $\tau_{\mathrm{end}} \in (0, \tau_a)$ is strictly less than $B$—hence at most $\lceil B \rceil - 1$—so first passage to $\tau_j \le \tau_{\mathrm{end}}$ requires at most*
     $$
     N_{\mathrm{I}}(\tau_a \to \tau_{\mathrm{end}}; \beta) \;\le\; \left\lceil \frac{2}{(1 - \beta)^2}\left(\frac{1}{u_{\mathrm{end}}} - \frac{1}{u_a} + \ln\frac{u_a}{u_{\mathrm{end}}}\right) \right\rceil \;=\; \frac{2}{(1 - \beta)^2 \tau_{\mathrm{end}}} + O\!\left(\frac{\ln(1/\tau_{\mathrm{end}})}{(1-\beta)^2}\right) \tag{12}
     $$
     *null steps (sharpening the classical $\frac{8}{(1-\beta)^2\tau_{\mathrm{end}}}$ upper-bound leading constant by a factor of $4$; note this is a telescoping upper bound from 1-step sharpness rather than an attained multi-step single-oracle trajectory lower bound).*

3. **(Exact Parallelogram `LDL^T` 1-Serious-Step Frontiers on $\mathcal{C}_{0, M}$ and $\mathcal{C}_{\mu}$ and Exact Upper-Bound $\beta^\star = \frac{1}{3}$ Minimizer).**
   - *(a) Convex $\mathcal{C}_{0, M}$:* For any $f \in \mathcal{C}_{0, M}(\mathcal{H})$ with $\|\hat{x}_k - x^*\| \le R$ and $\Delta_k := f(\hat{x}_k) - f^* > 0$,
     $$
     v_k \;\ge\;
     \begin{cases}
     \dfrac{\Delta_k^2}{\rho R^2}, & \Delta_k \le \dfrac{\rho R^2}{2}, \\[10pt]
     \Delta_k - \dfrac{\rho R^2}{4}, & \Delta_k \ge \dfrac{\rho R^2}{2},
     \end{cases} \tag{13}
     $$
     *exactly $2\times$ sharper than the classical $\tilde{v}_k \ge \frac{\Delta_k^2}{2\rho R^2}$ bound. Equality for the **predicted decrease $v_k$** in (13) is attained with zero gap in $d = 1$ on $f(x) = \max\{0, \frac{\Delta_k}{R}x\}$ (whenever $\frac{\Delta_k}{R} \le M$), yielding the valid accepted-step objective bound $\Delta_{k+1} \le \Delta_k - \beta v_k$ (note that on $\mathcal{C}_{0, M}$, the accepted-step bound $\Delta_{k+1} \le \Delta_k - \beta v_k$ is not simultaneously sharp at equality in (13) for small $\beta$: e.g., at $M = \rho = R = \Delta_k = 1, \beta = \frac{1}{2}$, equality in (13) forces $x_{k+1}$ to the midpoint $\frac{\hat{x}_k + x^*}{2}$ by (21), where Lipschitz saturation at both endpoints forces actual decrease $\to \frac{1}{2} > \frac{3}{8} = \beta\cdot\frac{3}{4}$).*
   - *(b) Strongly convex $\mathcal{C}_{\mu}$:* For any $f \in \mathcal{C}_{\mu}(\mathcal{H})$ ($\mu > 0$) and any serious step $x_{k+1}$ of `PBM`,
     $$
     v_k \;\ge\; \frac{2\mu}{2\mu + \rho}\,\Delta_k \qquad \Longrightarrow \qquad \Delta_{k+1} \;\le\; \left(1 - \frac{2\beta\mu}{2\mu + \rho}\right)\Delta_k, \tag{14}
     $$
     *certified by a rank-1 `LDL^T` parallelogram square (cf. Lin & Zhang `arXiv:2609.11480v2`, Lemma 4.1 for the aggregate midpoint completion). For $\rho \gg \mu$, (14) improves Díaz & Grimmer (2023, $1 - \frac{\beta\mu}{\mu+\rho}$) by a factor of $2$ and Lin & Zhang (`arXiv:2609.11480v2`, Prop. 4.1, $1 - \frac{\beta}{\max(2, 4\rho/\mu)}$) by a factor of $8$. On $\beta \in \big(0, \frac{3\mu+2\rho}{2(2\mu+\rho)}\big]$ (which always contains $(0, \frac{3}{4}]$), (14) is **zero-gap tight**: it is attained identically in $d = 1$ at $\beta = \frac{3\mu+2\rho}{2(2\mu+\rho)}$ on $f(x) = \frac{\mu}{2}x^2$, and approached to $O(\varepsilon^2)$ for every $\beta < \frac{3\mu+2\rho}{2(2\mu+\rho)}$ in $d \ge 2$ on the globally $\mu$-strongly convex witness $f_\varepsilon(x_1, x_2) = \frac{\mu}{2}(x_1^2 + x_2^2) + c_\varepsilon|x_2|$ (whereas in $d = 1$, convexity along $[x^*, \hat{x}_k]$ forces a strictly better contraction when $\beta < \frac{3\mu+2\rho}{2(2\mu+\rho)}$).*
   - *(c) Exact minimizer of the telescoping total-oracle upper-bound factor:* Balancing the telescoping null-step upper-bound factor $\frac{2}{(1-\beta)^2}$ against the serious-step progress factor $\beta$ yields the upper-bound product factor (cf. Díaz & Grimmer, 2023, Theorem 2.1, which already exhibits $\frac{1}{\beta(1-\beta)^2}$ in its null-step bound)
     $$
     C(\beta) := \frac{1}{\beta(1 - \beta)^2}, \qquad \beta \in (0, 1), \tag{15}
     $$
     *which is strictly convex on $(0, 1)$, blows up as $\beta^{-1}$ as $\beta \to 0^+$ and as $(1-\beta)^{-2}$ as $\beta \to 1^-$, and achieves its unique global minimum at the exact rational threshold*
     $$
     \beta^\star = \frac{1}{3}, \qquad C(\beta^\star) = \frac{27}{4} \qquad \text{(with exact polynomial certificate } \frac{4}{27} - \beta(1-\beta)^2 = \left(\beta - \frac{1}{3}\right)^2\left(\frac{4}{3} - \beta\right) \ge 0\text{)}. \tag{16}
     $$

### Proof of Theorem 1

**Proof of Part 1.** Translate coordinates so $\hat{x} = 0$ and $f(\hat{x}) = 0$. Write $s := \|\bar{s}_{j+1}\| \in [0, M]$. By (7), $e_j = \tilde{v}_j - \frac{s^2}{2\rho} \ge 0$, so $s \le s_{\max} := \min(M, \sqrt{2\rho\tilde{v}_j})$ and $v_j = \tilde{v}_j + \frac{s^2}{2\rho}$.
Because $\hat{f}_{j+1} \ge \max\{\bar{\ell}_{j+1}, \ell_{j+1}\}$, we have $m_{j+1} \ge \min_{x \in \mathcal{H}} \big\{\max\{\bar{\ell}_{j+1}(x), \ell_{j+1}(x)\} + \frac{\rho}{2}\|x\|^2\big\}$. Set $u := x - x_{j+1}$, $d_j := g_{j+1} - \bar{s}_{j+1} = g_{j+1} + \rho x_{j+1}$, and $r_j := f(x_{j+1}) - \hat{f}_j(x_{j+1}) \ge 0$. Using (6), $\bar{\ell}_{j+1}(x) + \frac{\rho}{2}\|x\|^2 = m_j + \frac{\rho}{2}\|u\|^2$ and $\ell_{j+1}(x) + \frac{\rho}{2}\|x\|^2 = m_j + r_j + \langle d_j, u \rangle + \frac{\rho}{2}\|u\|^2$. By strong Lagrangian duality on the two-piece convex quadratic program,
$$
m_{j+1} - m_j \;\ge\; \max_{\alpha \in [0, 1]} \min_{u \in \mathcal{H}} \left\{\alpha r_j + \alpha\langle d_j, u \rangle + \frac{\rho}{2}\|u\|^2\right\} \;=\; \max_{\alpha \in [0, 1]} \left\{\alpha r_j - \frac{\alpha^2}{2\rho}\|d_j\|^2\right\} \;=\; \Psi_\rho(r_j, \|d_j\|), \tag{17}
$$
where $\Psi_\rho(r, D) = r$ if $D = 0$ (optimal $\alpha^* = 1$), $\Psi_\rho(r, D) = \frac{\rho r^2}{2 D^2}$ if $D > 0$ and $r \le \frac{D^2}{\rho}$ (optimal $\alpha^* = \frac{\rho r}{D^2}$), and $\Psi_\rho(r, D) = r - \frac{D^2}{2\rho}$ if $D > 0$ and $r > \frac{D^2}{\rho}$ ($\alpha^* = 1$; cf. Díaz & Grimmer 2023, Eq. (2.7), Claim 1, and §5.3 for the clipped two-plane dual multiplier and quadratic gain). Notice $\Psi_\rho(r, D)$ is nondecreasing in $r \ge 0$ and nonincreasing in $D \ge 0$.

We bound $D = \|d_j\|$ from above and $r_j$ from below:
1. By triangle inequality, $\|d_j\| = \|g_{j+1} - \bar{s}_{j+1}\| \le \|g_{j+1}\| + \|\bar{s}_{j+1}\| \le M + s$.
2. By the null-step condition (closure), $0 - f(x_{j+1}) \le \beta v_j$, so $r_j = v_j + f(x_{j+1}) \ge (1 - \beta) v_j$.
3. By $M$-Lipschitzness of $f$ between $\hat{x} = 0$ and $x_{j+1} = -\frac{1}{\rho}\bar{s}_{j+1}$, $f(x_{j+1}) \ge f(0) - M\|x_{j+1}\| = -\frac{Ms}{\rho}$, so $r_j = v_j + f(x_{j+1}) \ge v_j - \frac{Ms}{\rho}$.

Switch to dimensionless variables $\tau = \frac{\rho\tilde{v}_j}{M^2}$, $\sigma := \frac{s}{M} \in [0, \sigma_{\max}]$ with $\sigma_{\max} = \min(1, \sqrt{2\tau})$, $\bar{v}(\sigma) := \tau + \frac{\sigma^2}{2}$, and $\bar{r}(\sigma) := \max\big((1-\beta)\bar{v}(\sigma),\; \bar{v}(\sigma) - \sigma\big)$. Then
$$
\tau_j - \tau_{j+1} \;\ge\; \min_{\sigma \in [0, \sigma_{\max}]} \psi\big(\bar{r}(\sigma),\, 1 + \sigma\big), \qquad \psi(r, D) := \begin{cases} \frac{r^2}{2 D^2}, & r \le D^2, \\ r - \frac{D^2}{2}, & r > D^2. \end{cases}
$$
Observe first that on the unsaturated domain, minimizing $\psi(\bar{r}(\sigma), 1+\sigma)$ is equivalent to minimizing $q(\sigma) := \frac{\bar{r}(\sigma)}{1 + \sigma} = \max\{h_1(\sigma), h_2(\sigma)\}$, where $h_1(\sigma) := (1-\beta)\frac{\tau + \sigma^2/2}{1+\sigma}$ and $h_2(\sigma) := \frac{\tau + \sigma^2/2 - \sigma}{1+\sigma}$. Their derivatives satisfy
$$
h_1'(\sigma) = \frac{1 - \beta}{2(1+\sigma)^2}\big((\sigma + 1)^2 - (1 + 2\tau)\big), \qquad h_2'(\sigma) = \frac{1}{2(1+\sigma)^2}\big((\sigma + 1)^2 - (3 + 2\tau)\big).
$$
- *Case 1 (Regime I: $0 < \tau \le \min(\frac{3}{2}, \frac{1-\beta^2}{2\beta^2})$):* The unique stationary point of $h_1$ is $\sigma_1 := \sqrt{1 + 2\tau} - 1$. Since $\tau \le \frac{3}{2}$, $\sigma_1 \le 1$; moreover $\sigma_1^2 = 2 + 2\tau - 2\sqrt{1+2\tau} \le 2\tau$, so $\sigma_1 \in (0, \sigma_{\max}]$. At $\sigma_1$, $\bar{v}(\sigma_1) = \sigma_1(1 + \sigma_1)$, so $h_1(\sigma_1) = (1 - \beta)\sigma_1$. Furthermore, $\tau \le \frac{1-\beta^2}{2\beta^2} \iff \sqrt{1+2\tau} \le \frac{1}{\beta} \iff \sigma_1 \le \frac{1-\beta}{\beta} \iff \beta \bar{v}(\sigma_1) = \beta \sigma_1(1 + \sigma_1) \le \sigma_1$, so $h_1(\sigma_1) \ge h_2(\sigma_1)$. Hence $q(\sigma) \ge h_1(\sigma) \ge h_1(\sigma_1) = (1-\beta)\sigma_1$ for all $\sigma \in [0, \sigma_{\max}]$. At $\sigma_1$, $\bar{r}(\sigma_1)/(1+\sigma_1)^2 = (1-\beta)\frac{\sigma_1}{1+\sigma_1} < 1$, giving $\psi(\bar{r}(\sigma_1), 1+\sigma_1) = \frac{1}{2}(1-\beta)^2\sigma_1^2 < \frac{1}{2}$. For any $\sigma \in [0, \sigma_{\max}]$ where saturation $\bar{r}(\sigma) > (1+\sigma)^2$ occurs, $\psi(\bar{r}(\sigma), 1+\sigma) = \bar{r}(\sigma) - \frac{1}{2}(1+\sigma)^2 > \frac{1}{2}(1+\sigma)^2 \ge \frac{1}{2}$, strictly above the value at $\sigma_1$. Hence $\Phi_{\mathrm{null}}(\tau; \beta) = \frac{1}{2}(1-\beta)^2(\sqrt{1+2\tau}-1)^2$.
- *Case 2 (Regime II: $\beta > \frac{1}{2}$ and $\frac{1-\beta^2}{2\beta^2} < \tau < \frac{2-\beta}{2\beta}$):* Here $2\beta^2\tau < 2\beta - \beta^2 < 1$, so the kink equation $P(\sigma) := \frac{\beta}{2}\sigma^2 - \sigma + \beta\tau = 0$ has a unique root $\sigma_{\mathrm{kink}} = \frac{1 - \sqrt{1 - 2\beta^2\tau}}{\beta} \in (\sigma_1, 1)$. Moreover, $P(0) = \beta\tau > 0$ and $P(\sqrt{2\tau}) = \sqrt{2\tau}(\beta\sqrt{2\tau} - 1) < 0$ (since $2\beta^2\tau < 1$), so $\sigma_{\mathrm{kink}} \in (0, \sqrt{2\tau}) \subset (0, \sigma_{\max}]$. On $[0, \sigma_{\mathrm{kink}}]$, $h_2 \ge h_1$ and $\tau = \frac{\sigma_{\mathrm{kink}}}{\beta} - \frac{\sigma_{\mathrm{kink}}^2}{2} > \sigma_{\mathrm{kink}} - \frac{\sigma_{\mathrm{kink}}^2}{2}$, whence $3 + 2\tau > 3 + 2\sigma_{\mathrm{kink}} - \sigma_{\mathrm{kink}}^2 = (\sigma_{\mathrm{kink}} + 1)^2 + 2(1 - \sigma_{\mathrm{kink}}^2) > (\sigma + 1)^2$ for all $\sigma \in [0, \sigma_{\mathrm{kink}}]$, so $h_2'(\sigma) < 0$. On $[\sigma_{\mathrm{kink}}, \sigma_{\max}]$, $h_1 \ge h_2$ and $\sigma \ge \sigma_{\mathrm{kink}} > \sigma_1$, so $h_1'(\sigma) > 0$. Thus $\sigma_{\mathrm{kink}}$ uniquely minimizes $q(\sigma)$. At $\sigma_{\mathrm{kink}}$, $\bar{r}(\sigma_{\mathrm{kink}}) = \frac{1-\beta}{\beta}\sigma_{\mathrm{kink}} < 1 < (1+\sigma_{\mathrm{kink}})^2$ (since $\beta > \frac{1}{2}$), giving $\psi(\bar{r}(\sigma_{\mathrm{kink}}), 1+\sigma_{\mathrm{kink}}) = \frac{1}{2}q(\sigma_{\mathrm{kink}})^2 < \frac{1}{2}$; again any saturated $\sigma$ has $\psi(\bar{r}(\sigma), 1+\sigma) > \frac{1}{2}$, so $\Phi_{\mathrm{null}}(\tau; \beta) = \frac{(1-\beta)^2}{2\beta^2}\big(\frac{\sigma_{\mathrm{kink}}}{1+\sigma_{\mathrm{kink}}}\big)^2$.
- *Case 3 & 4 (Regimes III–IV: $\tau \ge \tau_{\mathrm{III}}(\beta)$):* Note $\sigma_{\max} = 1$ (since $\tau_{\mathrm{III}}(\beta) > \frac{1}{2}$ always, as $\frac{2-\beta}{2\beta} > \frac{1}{2}$ for all $\beta \in (0, 1)$). If $\beta \le \frac{1}{2}$ and $\tau \ge \frac{3}{2}$, then $\sigma_1 \ge 1$ so $h_1'(\sigma) \le 0$ and $h_2'(\sigma) < 0$ on all of $[0, 1]$. If $\beta > \frac{1}{2}$ and $\tau \ge \frac{2-\beta}{2\beta}$, then $\beta(\tau + \frac{\sigma^2}{2}) - \sigma$ is convex in $\sigma$ with minimum at $1/\beta > 1$ and value $\ge 0$ at $\sigma = 1$, hence $h_2 \ge h_1$ on all of $[0, 1]$, and $3 + 2\tau > 4 \ge (\sigma+1)^2$ gives $h_2'(\sigma) < 0$ on $[0, 1]$. In the saturated case $\bar{r}(\sigma) > (1+\sigma)^2$, the derivative of $\bar{r}(\sigma) - \frac{1}{2}(1+\sigma)^2$ is $(1-\beta)\sigma - (1+\sigma) = -1 - \beta\sigma < 0$ (on branch 1) or $\sigma - 1 - (1+\sigma) = -2 < 0$ (on branch 2). Therefore $\sigma \mapsto \psi(\bar{r}(\sigma), 1+\sigma)$ is strictly decreasing on $[0, 1]$ across both unsaturated and saturated subregions, attaining its unique minimum at $\sigma^* = 1$ with value $\psi(\tilde{r}(\tau; \beta), 2)$.

*Zero-gap 1D matching witness:* Given any $(\tau, \beta) \in (0, \infty) \times (0, 1)$, let $\sigma^* \in (0, 1]$ be the minimizer above, $s^* = M\sigma^*$, $v_0 = (\tau + \frac{(\sigma^*)^2}{2})\frac{M^2}{\rho}$, $r_0 = \bar{r}(\sigma^*)\frac{M^2}{\rho}$, and $f_1 = r_0 - v_0$. Define on $\mathbb{R}$:
$$
\bar{\ell}(x) = \left(-\tau + \frac{(\sigma^*)^2}{2}\right)\frac{M^2}{\rho} + s^* x, \qquad \ell_1(x) = f_1 - M\left(x + \frac{s^*}{\rho}\right), \qquad \ell_0(x) = M x, \qquad f(x) := \max\big\{\bar{\ell}(x),\, \ell_1(x),\, \ell_0(x)\big\}.
$$
Every piece has slope in $[-M, M]$, so $f \in \mathcal{C}_{0, M}(\mathbb{R})$. At $\hat{x} = 0$: $\bar{\ell}(0) = (-\tau + \frac{(\sigma^*)^2}{2})\frac{M^2}{\rho} \le 0 = \ell_0(0)$ (since $(\sigma^*)^2 \le 2\tau$) and $r_0 = \max((1-\beta)v_0, v_0 - \frac{Ms^*}{\rho}) \le v_0$ implies $f_1 = r_0 - v_0 \le 0$, whence $\ell_1(0) = f_1 - \frac{M s^*}{\rho} \le 0$ and $f(0) = 0$. At $x_1 = -\frac{s^*}{\rho}$: $\ell_0(x_1) = -\frac{Ms^*}{\rho} \le f_1$ (by $r_0 \ge v_0 - \frac{Ms^*}{\rho}$) and $\bar{\ell}(x_1) = -v_0 \le f_1$, hence $f(x_1) = f_1$ with valid subgradient $g_1 = -M \in \partial f(x_1)$. Finally $f(0) - f(x_1) = -f_1 = v_0 - r_0 \le \beta v_0$ (null-step closure; raising $f_1$ by any $\eta > 0$ gives strict null step $< \beta v_0$), and solving the exact 2-cut QP $\min_x \{\max(\bar{\ell}(x), \ell_1(x)) + \frac{\rho}{2}x^2\}$ yields $m_1 - m_0 = \frac{M^2}{\rho}\Phi_{\mathrm{null}}(\tau; \beta)$ identically.

**Proof of Part 2.**
*(a)* If $\tau \le \frac{5}{2}$, then $\tau - \Phi_{\mathrm{null}}(\tau; \beta) < \tau \le \frac{5}{2}$. If $\tau \ge \frac{5}{2}$, then $\tau > \frac{3}{2} \ge \tau_{\mathrm{III}}(\beta)$ for every $\beta \in (0, 1)$, so we are in Regime III or IV and $\tilde{r}(\tau; \beta) \ge \tau - \frac{1}{2}$. If $\tilde{r}(\tau; \beta) > 4$ (which holds automatically for all $\tau > \frac{9}{2}$), then $\tau - \Phi_{\mathrm{null}}(\tau; \beta) = \tau - (\tilde{r} - 2) \le \tau - (\tau - \frac{1}{2} - 2) = \frac{5}{2}$. If $\tilde{r}(\tau; \beta) \le 4$ (so $\tau \in [\frac{5}{2}, \frac{9}{2}]$), then $\Phi_{\mathrm{null}}(\tau; \beta) \ge \frac{1}{8}(\tau - \frac{1}{2})^2$, yielding the exact sum-of-squares certificate
$$
\frac{5}{2} - \big(\tau - \Phi_{\mathrm{null}}(\tau; \beta)\big) \;\ge\; \frac{5}{2} - \tau + \frac{(\tau - 1/2)^2}{8} \;=\; \frac{(\tau - 9/2)^2}{8} \;\ge\; 0. \tag{18}
$$
For any $\tau_0 \ge \max(\frac{9}{2}, \frac{2-\beta}{2\beta})$, $\tilde{r}(\tau_0; \beta) = \tau_0 - \frac{1}{2} \ge 4$, so the witness of Part 1 achieves $\tau_1 = \tau_0 - (\tau_0 - \frac{5}{2}) = \frac{5}{2}$ identically.

*(b)* In Regime I, $\tau_j = u_j + \frac{1}{2}u_j^2$ gives $\tau_j - \tau_{j+1} = (u_j - u_{j+1})(1 + \frac{u_j + u_{j+1}}{2})$ with $0 < u_{j+1} < u_j$. Since $\ln(1 - z) \le -z$ for $z = \frac{u_j - u_{j+1}}{u_j} \in (0, 1)$, we have $\ln\frac{u_j}{u_{j+1}} \ge \frac{u_j - u_{j+1}}{u_j}$. Therefore
$$
\Psi(u_{j+1}) - \Psi(u_j) \ge \frac{1}{u_{j+1}} - \frac{1}{u_j} + \frac{u_j - u_{j+1}}{u_j} = \frac{(u_j - u_{j+1})(1 + u_{j+1})}{u_j u_{j+1}}.
$$
Comparing against $\frac{\tau_j - \tau_{j+1}}{u_j^2}$ yields the exact pure-rational identity
$$
\frac{(u_j - u_{j+1})(1 + u_{j+1})}{u_j u_{j+1}} - \frac{(u_j - u_{j+1})\big(1 + \frac{u_j + u_{j+1}}{2}\big)}{u_j^2} \;=\; \frac{(u_j - u_{j+1})^2\big(1 + \frac{u_{j+1}}{2}\big)}{u_j^2 u_{j+1}} \;>\; 0. \tag{19}
$$
Hence $\Psi(u_{j+1}) - \Psi(u_j) > \frac{\tau_j - \tau_{j+1}}{u_j^2} \ge \frac{(1-\beta)^2}{2}$. Summing over any $k$ steps that remain strictly above $u_{\mathrm{end}}$ gives $k\frac{(1-\beta)^2}{2} < \Psi(u_k) - \Psi(u_a) < \Psi(u_{\mathrm{end}}) - \Psi(u_a)$, so $k < B := \frac{2}{(1-\beta)^2}(\Psi(u_{\mathrm{end}}) - \Psi(u_a))$; since $k$ is an integer, $k \le \lceil B \rceil - 1$, and allowing the crossing step yields the exact ceiling first-passage bound $N_{\mathrm{I}} \le \lceil B \rceil$ in (12).

**Proof of Part 3.**
By $\rho$-strong convexity of $\phi_k(x) = \hat{f}_k(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2$ around its minimizer $x_{k+1}$, for every $x \in \mathcal{H}$,
$$
\hat{f}_k(x_{k+1}) + \frac{\rho}{2}\|x_{k+1} - \hat{x}_k\|^2 + \frac{\rho}{2}\|x - x_{k+1}\|^2 \;\le\; \hat{f}_k(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2 \;\le\; f(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2.
$$
Applying the exact parallelogram (`LDL^T` rank-1) identity
$$
\|x_{k+1} - \hat{x}_k\|^2 + \|x - x_{k+1}\|^2 - \|x - \hat{x}_k\|^2 \;=\; -\frac{1}{2}\|x - \hat{x}_k\|^2 + 2\left\|x_{k+1} - \frac{\hat{x}_k + x}{2}\right\|^2 \tag{20}
$$
rearranges immediately to the **exact universal model-gap identity**
$$
v_k \;=\; f(\hat{x}_k) - \hat{f}_k(x_{k+1}) \;=\; \big(f(\hat{x}_k) - f(x)\big) - \frac{\rho}{4}\|x - \hat{x}_k\|^2 + \big(f(x) - \hat{f}_k(x)\big) + \rho\left\|x_{k+1} - \frac{\hat{x}_k + x}{2}\right\|^2 + \text{(subproblem slack)} \;\ge\; f(\hat{x}_k) - f(x) - \frac{\rho}{4}\|x - \hat{x}_k\|^2. \tag{21}
$$
- For *(a)* ($\mathcal{C}_{0, M}$): set $x_t = (1-t)\hat{x}_k + t x^*$ ($t \in [0, 1]$). Convexity gives $f(\hat{x}_k) - f(x_t) \ge t\Delta_k$, so $v_k \ge t\Delta_k - \frac{\rho R^2}{4} t^2$. Maximizing over $t \in [0, 1]$ gives $t^* = \min(1, \frac{2\Delta_k}{\rho R^2})$, proving (13). On $f(x) = \max\{0, \frac{\Delta_k}{R} x\}$ with $\hat{x}_k = R$, the single cut $\hat{f}_k(x) = s_0 x$ with $s_0 = \min(\frac{\Delta_k}{R}, \frac{\rho R}{2})$ achieves $x_{k+1} = R - \frac{s_0}{\rho}$ and exact equality in (13).
- For *(b)* ($\mathcal{C}_\mu$): at $x_t = (1-t)\hat{x}_k + t x^*$, $\mu$-strong convexity gives $f(\hat{x}_k) - f(x_t) \ge t\Delta_k + \frac{\mu}{2}t(1-t)\|\hat{x}_k - x^*\|^2$. Substituting into (21) yields
  $$
  v_k \;\ge\; t\Delta_k + \left(\frac{\mu}{2}t(1-t) - \frac{\rho}{4}t^2\right)\|\hat{x}_k - x^*\|^2 + \rho\left\|x_{k+1} - \frac{\hat{x}_k + x_t}{2}\right\|^2. \tag{22}
  $$
  Setting $t^* := \frac{2\mu}{2\mu + \rho} \in (0, 1)$ cancels the $\|\hat{x}_k - x^*\|^2$ coefficient identically, proving $v_k \ge \frac{2\mu}{2\mu + \rho}\Delta_k$ and (14). For tightness: on $f(x) = \frac{\mu}{2}x^2$ with $\hat{x}_k = R$ and the single tangent cut $\hat{f}_k$ at $x_{t^*} = \frac{\rho}{2\mu+\rho}R$, we get $x_{k+1} = \frac{\mu+\rho}{2\mu+\rho}R = \frac{\hat{x}_k + x_{t^*}}{2}$, $v_k = \frac{2\mu}{2\mu+\rho}\Delta_k$, and $f(\hat{x}_k) - f(x_{k+1}) = \frac{3\mu+2\rho}{2(2\mu+\rho)}v_k$ — exact attainment at $\beta = \frac{3\mu+2\rho}{2(2\mu+\rho)}$ in $d = 1$. For any $\beta < \frac{3\mu+2\rho}{2(2\mu+\rho)}$ in $d \ge 2$, define $f_\varepsilon(x_1, x_2) = \frac{\mu}{2}(x_1^2 + x_2^2) + c_\varepsilon |x_2| \in \mathcal{C}_\mu(\mathbb{R}^2)$ with $\hat{x}_k = (R, 0)$ and single cut $\hat{f}_k(x_1, x_2) = \frac{\mu}{2}x_{t^*}^2 + \mu x_{t^*}(x_1 - x_{t^*}) - \rho\varepsilon x_2 \le f_\varepsilon$ (valid whenever $c_\varepsilon \ge \rho\varepsilon$). Its minimizer is $x_{k+1} = (\frac{\mu+\rho}{2\mu+\rho}R,\, \varepsilon)$, with $v_k(\varepsilon) = \frac{2\mu}{2\mu+\rho}\Delta_k + \rho\varepsilon^2$. Choosing $c_\varepsilon := \frac{1}{\varepsilon}\big(\Delta_k - \beta v_k(\varepsilon) - \frac{\mu}{2}x_{k+1,1}^2 - \frac{\mu}{2}\varepsilon^2\big) = \Theta(\varepsilon^{-1}) \ge \rho\varepsilon$ for small $\varepsilon > 0$ gives an exact serious step with $\frac{\Delta_{k+1}}{\Delta_k} = 1 - \frac{2\beta\mu}{2\mu+\rho} - \frac{\beta\rho}{\Delta_k}\varepsilon^2 \to 1 - \frac{2\beta\mu}{2\mu+\rho}$ as $\varepsilon \to 0^+$.
- For *(c)*: the exact polynomial identity $\frac{4}{27} - \beta(1-\beta)^2 = (\beta - \frac{1}{3})^2(\frac{4}{3} - \beta)$ is strictly positive for all $\beta \in (0, 1) \setminus \{\frac{1}{3}\}$ and zero iff $\beta = \frac{1}{3}$, proving (16). $\square$

---

## 3. Theorem 2: Exact Two-Cut Aggregation vs. Full-Memory `PBM` vs. One-Cut `PBM` (`SM`) Separations

**Theorem 2 (One-Cut Collapse, Exact Two-Cut Equivalence Regimes, and Minimal $(K = 2, d = 1)$ & 2D Cone Separations).**
*Let $\rho > 0$, $M > 0$, and $\beta \in (0, 1)$.*

1. **(Exact 1-Cut `PBM` = `SM` Identity Under Center-Cut Models and Period-2 Null-Step Collapse Phase Transition).**
   - *(a)* Whenever the current 1-cut model is the center cut $\hat{f}_k = \ell_{\hat{x}_k}$ (in particular at initialization and after any serious step that resets the 1-cut model to the new center cut), 1-cut `PBM` produces $x_{k+1} = \hat{x}_k - \frac{1}{\rho} g_k$, coinciding identically with the constant-stepsize Subgradient Method (`SM`) at $\eta = 1/\rho$. *(Note: if a serious step follows a null step without resetting to the center cut, the replacement cut yields a distinct step, e.g. on $f(x) = \max\{-1, x, 3x-5\}$ from $x_0 = 3, \rho = 1, \beta = \frac{1}{2}$, where the center cut sends `PBM` to $0$ [null] and the replacement cut $x$ sends it to $2$ [serious], whereas `SM` from $3$ moves to $0$.)*
   - *(b)* On the 1D $M$-Lipschitz function $f(x) = M|x| \in \mathcal{C}_{0, M}(\mathbb{R})$ ($x^* = 0, f^* = 0$) initialized at $\hat{x}_0 = x_0 > 0$:
     $$
     x_0^{\mathrm{crit}} \;:=\; \frac{1 + \beta}{2}\,\frac{M}{\rho} \tag{23}
     $$
     *is an exact phase transition:*
     * For every $x_0 \ge x_0^{\mathrm{crit}}$, step $0$ is a serious step for 1-cut, 2-cut, and full-memory `PBM`.
     * For every $x_0 \in (0, x_0^{\mathrm{crit}})$, step $0$ is a strict null step; **1-cut `PBM` enters a permanent period-2 infinite null-step cycle** $x_{2m+1} = x_0 - \frac{M}{\rho} < 0 \leftrightarrow x_{2m+2} = x_0 + \frac{M}{\rho} > x_0$ with zero center progress forever ($f(\hat{x}_k) = M x_0$ for all $k \ge 0$, stalling up to $\frac{1+\beta}{2}\frac{M^2}{\rho}$), whereas **two-cut aggregate `PBM`** reconstructs $\hat{f}_1(x) = M|x| = f(x)$ on step $1$ and **reaches the exact global minimizer $x_2 = 0 = x^*$ on its 2nd post-initialization trial** (passing the serious-step test with $f(x_2) = f^* = 0$).

2. **(Exact Equivalence Regimes of Two-Cut Aggregate and Full-Memory `PBM`).**
   - *(a) Finite-horizon equivalence ($K \le 1$):* Starting from any single cut $\hat{f}_0 = \ell_0$ in any Hilbert space $\mathcal{H}$, $\bar{\ell}_1 \equiv \ell_0$, so two-cut aggregate `PBM` and full-memory `PBM` produce identical models $\hat{f}_1^{\mathrm{2cut}} \equiv \hat{f}_1^{\mathrm{full}}$ and identical iterates $x_1, x_2$ for all $K \le 1$ null steps.
   - *(b) Exact 1-update model-update PEP equivalence:* Across all $\mathcal{H}$, $\tau > 0$, and $\beta \in (0, 1)$, over arbitrary valid initial lower models $\hat{f}_0 \le f$ (with subgradients in $B_M(0)$), two-cut aggregate `PBM` and full-memory `PBM` share the **identical** exact 1-update worst-case frontier $\Phi_{\mathrm{null}}^{\mathrm{2cut}}(\tau; \beta) = \Phi_{\mathrm{null}}^{\mathrm{full}}(\tau; \beta) = \Phi_{\mathrm{null}}(\tau; \beta)$ of Theorem 1.

3. **(Exact Minimal $(K = 2, d = 1)$ Zero-Gap Separation Between 3-Cut Full-Memory and 2-Cut Aggregate `PBM` for All $\beta \in (0, 1)$).**
   *Because two-cut and full-memory `PBM` are identical for $K \le 1$, the pair $(K = 2, d = 1)$ is the **exact minimal iteration count and dimension** where keeping $m \ge 3$ cuts can strictly outperform two-cut aggregation. This minimal pair is achieved for **every** $\beta \in (0, 1)$: on the 1D 3-piece function*
   $$
   f_\beta(x) \;:=\; \max\!\left\{\, x,\;\; -x,\;\; \frac{\beta}{2} x + \left(1 - \frac{3\beta}{4}\right)\frac{\beta}{4} \,\right\} \;\in\; \mathcal{C}_{0, 1}(\mathbb{R}), \tag{24}
   $$
   *which has unique global minimizer $x^* = -\frac{\beta(4 - 3\beta)}{8(2 + \beta)}$ and $f^* = -x^*$, initialized at $\hat{x}_0 = \frac{\beta}{4}$ with $\rho = 1$ (strictly differentiable at every query prior to arriving at the kink minimizer $x^*$ — zero tie-breaking ambiguity along the trajectory):*
   - *Steps $k = 0$ and $k = 1$ are strict null steps with identical iterates $x_1 = \frac{\beta}{4} - 1$ and $x_2 = 0$ for both methods.*
   - *At step $k = 2$ (yielding the 3rd post-initialization trial $x_3$):*
     * **Full-memory ($3$-cut) `PBM`** arrives at the exact global minimizer $x_3^{\mathrm{full}} = x^*$ with **$f_\beta(x_3^{\mathrm{full}}) - f^* = 0$** and passes the serious-step test;
     * **Two-cut aggregate `PBM`** aggregates $\{x, -x\}$ into $\bar{\ell}_2(x) = \frac{\beta}{4} x$, lands at $x_3^{\mathrm{2cut}} = -\frac{\beta}{4} < x^*$ with **zero objective progress** $f_\beta(x_3^{\mathrm{2cut}}) = f_\beta(\hat{x}_0) = \frac{\beta}{4}$ (**strict null step!**), and suffers the exact strictly positive suboptimality
       $$
       f_\beta(x_3^{\mathrm{2cut}}) - f^* \;=\; \frac{5\beta^2}{8(2 + \beta)} \;>\; 0 \qquad \forall \beta \in (0, 1). \tag{25}
       $$

4. **(Finite 2D Pythagorean 3-Facet Cone Exact Separation at $k = 2$).**
   *On the unit-Lipschitz 3-facet cone in $\mathbb{R}^2$*
   $$
   f_{\mathrm{cone}}(x_1, x_2) \;:=\; \max\!\left\{\, x_1,\;\; -\frac{3}{5} x_1 + \frac{4}{5} x_2,\;\; -\frac{3}{5} x_1 - \frac{4}{5} x_2 \,\right\} \;\in\; \mathcal{C}_{0, 1}(\mathbb{R}^2) \tag{26}
   $$
   *(unique global minimizer $x^* = (0, 0)$, $f^* = 0$, every facet normal having exact Euclidean norm $1$), initialized at $\hat{x}_0 = (\frac{1}{4}, \frac{1}{20})$ with $\rho = 1, \beta = \frac{1}{2}$:*
   - *Every query point prior to arriving at the apex $(0, 0)$ — namely $\hat{x}_0$, $x_1 = (-\frac{3}{4}, \frac{1}{20})$, $x_2 = (-\frac{13}{100}, -\frac{13}{50})$, and $x_3^{\mathrm{2cut}} = (\frac{24531}{438500}, -\frac{10829}{219250})$ — is strictly differentiable (zero subgradient ties).*
   - *At $k = 2$ (3rd post-initialization trial), **3-cut full-memory `PBM`** holds all three facets, satisfies exact strictly-positive KKT multipliers $(\lambda_0, \lambda_1, \lambda_2) = (\frac{17}{32}, \frac{17}{64}, \frac{13}{64})$ at $(0, 0)$, and arrives at **$x_3^{\mathrm{full}} = (0, 0)$ with suboptimality $0$** (serious step).*
   - *At $k = 2$, **two-cut aggregate `PBM`** compresses facets 0 and 1 with weights $(\frac{49}{80}, \frac{31}{80})$ and takes a serious step to $x_3^{\mathrm{2cut}} = (\frac{24531}{438500}, -\frac{10829}{219250})$ with exact strictly positive suboptimality $\frac{24531}{438500} > 0$, establishing an exact finite 3-trial separation in $\mathbb{R}^2$. (More generally, at any step whose active two-cut normal segment $\operatorname{conv}\{\bar{s}_k, g_k\}$ does not contain $\rho \hat{x}_k$, the 2-cut trial cannot land on $(0, 0)$.)*

### Proof of Theorem 2

**Proof of Part 1.** *(a)* For $\hat{f}_k(x) = f(\hat{x}_k) + \langle g_k, x - \hat{x}_k \rangle$, $\nabla\phi_k(x) = g_k + \rho(x - \hat{x}_k) = 0 \iff x_{k+1} = \hat{x}_k - \frac{1}{\rho}g_k$. *(b)* On $f(x) = M|x|$ at $x_0 > 0$: $g_0 = M$, $x_1 = x_0 - \frac{M}{\rho}$, $\hat{f}_0(x_1) = M x_0 - \frac{M^2}{\rho}$, $v_0 = \frac{M^2}{\rho}$. If $x_0 \ge \frac{M}{\rho}$, $x_1 \ge 0$ and $f(x_0) - f(x_1) = v_0 > \beta v_0$ (serious). If $0 < x_0 < \frac{M}{\rho}$, $x_1 < 0$ so $f(x_1) = M(\frac{M}{\rho} - x_0)$ and $f(x_0) - f(x_1) = 2M x_0 - \frac{M^2}{\rho} \ge \beta \frac{M^2}{\rho} \iff x_0 \ge \frac{1+\beta}{2}\frac{M}{\rho}$. For $x_0 \in (0, x_0^{\mathrm{crit}})$, step 0 is a strict null step with $g_1 = -M$. Under 1-cut `PBM`, $\hat{f}_1(x) = \ell_1(x) = -M x$, giving $x_2 = x_0 + \frac{M}{\rho} > x_0$, $f(x_2) = M x_0 + \frac{M^2}{\rho} > f(x_0)$ (strict null step), $g_2 = +M$, $\hat{f}_2(x) = \ell_2(x) = M x = \hat{f}_0(x)$, and $x_3 = x_1$, repeating forever. Under 2-cut `PBM`, $\hat{f}_1(x) = \max\{\ell_0(x), \ell_1(x)\} = M|x| = f(x)$; since $0 < \rho x_0 < \frac{1+\beta}{2}M < M$, $\rho x_0 \in [-M, M] = \partial f(0)$, so $x_2 = 0 = x^*$ with $f(x_2) = \hat{f}_1(x_2) = 0$ and $f(x_0) - f(x_2) = v_1 > \beta v_1$ (exact serious termination).

**Proof of Part 2.** *(a)* When $|\mathcal{B}_0| = 1$, $\lambda_0 = 1$ so $\bar{\ell}_1 = \ell_0$ and $\max\{\bar{\ell}_1, \ell_1\} = \max\{\ell_0, \ell_1\}$. *(b)* Since $\hat{f}_{j+1}^{\mathrm{full}} \ge \hat{f}_{j+1}^{\mathrm{2cut}}$, $\Phi_{\mathrm{null}}^{\mathrm{full}} \ge \Phi_{\mathrm{null}}^{\mathrm{2cut}} \ge \Phi_{\mathrm{null}}$; conversely, the 1-step witness of Theorem 1 begins with a single aggregate cut $\hat{f}_0 = \bar{\ell}$, where $\hat{f}_1^{\mathrm{full}} \equiv \hat{f}_1^{\mathrm{2cut}}$, yielding $\Phi_{\mathrm{null}}^{\mathrm{full}} \le \Phi_{\mathrm{null}}$.

**Proof of Part 3.** Set $c := (1 - \frac{3\beta}{4})\frac{\beta}{4} > 0$, $s_2 := \frac{\beta}{2} \in (0, \frac{1}{2})$, $\hat{x}_0 := \frac{\beta}{4}$. Every slope belongs to $\{-1, s_2, 1\} \subset [-1, 1]$, so $f_\beta \in \mathcal{C}_{0, 1}(\mathbb{R})$. Direct evaluation gives:
- At $\hat{x}_0 = \frac{\beta}{4}$: $\hat{x}_0 - (s_2 \hat{x}_0 + c) = \frac{\beta^2}{16} > 0$ and $\hat{x}_0 > -\hat{x}_0$, so facet $x$ is strictly active, $f_\beta(\hat{x}_0) = \frac{\beta}{4}$, $\ell_0(x) = x$.
- *Step $k = 0$:* $x_1 = \frac{\beta}{4} - 1 < 0$. Comparing $-x_1 = 1 - \frac{\beta}{4}$ against $s_2 x_1 + c = -\frac{\beta}{4} - \frac{\beta^2}{16}$ gives $(-x_1) - (s_2 x_1 + c) = 1 + \frac{\beta^2}{16} > 0$, so facet $-x$ is strictly active, $\ell_1(x) = -x$. Also $f_\beta(\hat{x}_0) - f_\beta(x_1) = \frac{\beta}{2} - 1 < 0 < \beta = \beta v_0$ (strict null step).
- *Step $k = 1$:* Both methods minimize $\max\{x, -x\} + \frac{1}{2}(x - \frac{\beta}{4})^2$. Since $\frac{\beta}{4} \in (-1, 1)$, the unique minimizer is $x_2 = 0$, with exact KKT weights $\lambda_0 = \frac{1 + \beta/4}{2}, \lambda_1 = \frac{1 - \beta/4}{2} \in (0, 1)$ and aggregate cut $\bar{\ell}_2(x) = \frac{\beta}{4} x$. At $x_2 = 0$, $c > 0$ makes facet $\ell_2(x) = \frac{\beta}{2}x + c$ strictly active, and $f_\beta(\hat{x}_0) - f_\beta(0) = \frac{3\beta}{4}\cdot\frac{\beta}{4} < \beta\cdot\frac{\beta}{4} = \beta v_1$ (strict null step).
- *Step $k = 2$:* The unique global minimizer of $f_\beta$ is the intersection of $-x$ and $\frac{\beta}{2}x + c$, namely $x^* = -\frac{c}{1 + \beta/2} = -\frac{\beta(4 - 3\beta)}{8(2+\beta)}$ with $f^* = -x^*$.
  * For **3-cut full-memory `PBM`**, $\hat{f}_2^{\mathrm{full}} \equiv f_\beta$. Checking KKT at $x^*$: $\rho(\hat{x}_0 - x^*) = \frac{\beta}{4} + \frac{\beta(4-3\beta)}{8(2+\beta)} = \frac{\beta}{2} - \frac{5\beta^2}{8(2+\beta)} \in (-1, \frac{\beta}{2}) = \operatorname{int}(\partial f_\beta(x^*))$, proving $x_3^{\mathrm{full}} = x^*$ uniquely with $f_\beta(x_3^{\mathrm{full}}) - f^* = 0$ and $f_\beta(\hat{x}_0) - f_\beta(x^*) = v_2^{\mathrm{full}} > \beta v_2^{\mathrm{full}}$ (serious step).
  * For **2-cut aggregate `PBM`**, $\hat{f}_2^{\mathrm{2cut}}(x) = \max\{\frac{\beta}{4}x,\; \frac{\beta}{2}x + c\}$. The unconstrained minimizer of $\frac{\beta}{2}x + c + \frac{1}{2}(x - \frac{\beta}{4})^2$ is $x_3^{\mathrm{2cut}} = \frac{\beta}{4} - \frac{\beta}{2} = -\frac{\beta}{4}$. At $x = -\frac{\beta}{4}$, $(\frac{\beta}{2}x + c) - \frac{\beta}{4}x = c - \frac{\beta^2}{16} = \frac{\beta(1 - \beta)}{4} > 0$, so $\ell_2$ alone is strictly active ($\lambda = (0, 1)$), certifying $x_3^{\mathrm{2cut}} = -\frac{\beta}{4}$. Since $-\frac{\beta}{4} < x^* < 0$, facet $-x$ is strictly active at $x_3^{\mathrm{2cut}}$ with $f_\beta(-\frac{\beta}{4}) = \frac{\beta}{4} = f_\beta(\hat{x}_0)$ (zero decrease, strict null step!), giving $f_\beta(x_3^{\mathrm{2cut}}) - f^* = \frac{\beta}{4} - \frac{\beta(4-3\beta)}{8(2+\beta)} = \frac{5\beta^2}{8(2+\beta)} > 0$.

**Proof of Part 4.** Direct exact rational computation (verified step-by-step in `verify.py`):
- At $\hat{x}_0 = (\frac{1}{4}, \frac{1}{20})$, the three facet values are $(\frac{1}{4}, -\frac{11}{100}, -\frac{19}{100})$ (facet 0 strictly maximal).
- At $k = 0$: $x_1 = (-\frac{3}{4}, \frac{1}{20})$, facet values $(-\frac{3}{4}, \frac{49}{100}, \frac{41}{100})$ (facet 1 strictly maximal); $f(\hat{x}_0) - f(x_1) = -\frac{6}{25} < \frac{1}{2} = \beta v_0$ (null step).
- At $k = 1$: two-cut QP over facets 0 and 1 has exact KKT multipliers $(\frac{49}{80}, \frac{31}{80})$ giving $\bar{s}_2 = (\frac{19}{50}, \frac{31}{100})$, $x_2 = (-\frac{13}{100}, -\frac{13}{50})$, facet values $(-\frac{13}{100}, -\frac{13}{100}, \frac{143}{500})$ (facet 2 strictly maximal); $f(\hat{x}_0) - f(x_2) = -\frac{9}{250} < \frac{19}{100} = \beta v_1$ (null step).
- At $k = 2$:
  * **3-cut full-memory `PBM`** holds all three facets ($\hat{f}_2^{\mathrm{full}} \equiv f_{\mathrm{cone}}$). Since $\frac{17}{32}(1, 0) + \frac{17}{64}(-\frac{3}{5}, \frac{4}{5}) + \frac{13}{64}(-\frac{3}{5}, -\frac{4}{5}) = (\frac{1}{4}, \frac{1}{20}) = \rho \hat{x}_0$ with $\frac{17}{32} + \frac{17}{64} + \frac{13}{64} = 1$, exact KKT optimality certifies $x_3^{\mathrm{full}} = (0, 0)$ with $f_{\mathrm{cone}}(x_3^{\mathrm{full}}) = 0$ (exact serious termination).
  * **2-cut aggregate `PBM`** solves $\min_x \{\max(\bar{\ell}_2(x), \ell_2(x)) + \frac{1}{2}\|x - \hat{x}_0\|^2\}$ with exact KKT multipliers $(\frac{3553}{4385}, \frac{832}{4385})$, giving $x_3^{\mathrm{2cut}} = (\frac{24531}{438500}, -\frac{10829}{219250})$ where facet 0 is strictly active with exact suboptimality $\frac{24531}{438500} > 0$. $\square$

---

## 4. Theorem 3: Kelley's Cutting-Plane Method (`KCP`) Instability, Exact Proximal Stabilization Thresholds, and Bidirectional Separations

**Theorem 3 (Exact Proximal Stabilization Threshold $\rho_{\mathrm{stab}}$, Exponential Hypercube Slowdown of `KCP` vs. `PBM`/`SM`, and Exact Reverse Polyhedral Separation).**

1. **(Exact Zero-Gap Proximal Stabilization Thresholds).**
   - *(a) Smooth class $\mathcal{F}_{0, L}(\mathcal{H})$:* Let $L > 0$ and $\beta \in (0, 1)$, and consider `PBM` with any valid lower model satisfying $\ell_{\hat{x}_k} \le \hat{f}_k \le f$. The exact universal threshold
     $$
     \rho_{\mathrm{stab}}(L, \beta) \;:=\; \frac{L}{2(1 - \beta)} \tag{27}
     $$
     *separates zero-null-step global stability from null-step triggering:*
     * For every $\rho \ge \rho_{\mathrm{stab}}(L, \beta)$ and every $f \in \mathcal{F}_{0, L}(\mathcal{H})$, **every iteration of `PBM` is automatically a serious step (zero null steps ever)**, with $f(\hat{x}_k) - f(x_{k+1}) \ge (1 - \frac{L}{2\rho})v_k \ge \beta v_k$.
     * Conversely, for every $\rho \in (0, \rho_{\mathrm{stab}}(L, \beta))$, the 1D quadratic $f(x) = \frac{L}{2}x^2 \in \mathcal{F}_{0, L}(\mathbb{R})$ initialized at any $\hat{x}_0 \neq 0$ with $\hat{f}_0 = \ell_{\hat{x}_0}$ **strictly fails the serious-step test on step $0$** (and strictly ascends $f(x_1) > f(\hat{x}_0)$ iff $\rho < \frac{L}{2}$, matching `KCP`'s $\rho = 0$ full-domain jump to $-R$).
   - *(b) Nonsmooth 1D V-function $f(x) = M|x|$ on $[-R, R]$ from $x_0 \in (0, R]$:* Unregularized `KCP` ($\rho = 0$) jumps to $x_1 = -R$ (ascent $M(R - x_0)$), whereas regularized `PBM` ($\rho > 0$) achieves strict 1-step descent iff $\rho > \frac{M}{2 x_0}$, immediate serious-step acceptance iff $\rho \ge \frac{(1+\beta)M}{2 x_0}$, and exact 1-step termination at $x_1 = 0$ at $\rho = \frac{M}{x_0}$.

2. **(Explicit Pure-Rational Box-Constrained Exponential Slowdown of `KCP` vs. `PBM` and `SM` on $\mathcal{D}_d \subset \mathbb{R}^{d+1}$).**
   *For every integer $d \ge 2$, define on the compact rational box $\mathcal{D}_d := [-1, 1]^d \times [0, 1] \subset \mathbb{R}^{d+1}$ the convex piecewise-linear function*
   $$
   f_d(x, t) \;:=\; \max\!\left\{\, \frac{2}{d}\, t,\;\; \frac{1}{d}\|x\|_1 - \left(1 - \frac{2}{d}\right) \,\right\} \;=\; \max\!\left\{\, \frac{2}{d}\, t,\;\; \max_{v \in \{-1, +1\}^d} \left(\frac{1}{d}\langle v, x \rangle - \left(1 - \frac{2}{d}\right)\right) \,\right\}. \tag{28}
   $$
   *Then $f_d \in \mathcal{C}_{0, 1}(\mathbb{R}^{d+1})$, and **on the constrained box $\mathcal{D}_d$** its global minimum is $f_d^* = 0$ attained at $(0, 0) \in \mathcal{D}_d$ (note that the constraint $t \ge 0$ of $\mathcal{D}_d$ is essential for $d > 2$, as unrestricted $t < 0$ allows negative values down to $-(1 - 2/d)$). Starting from $(x_0, t_0) = (0, 1)$ (where $f_d(0, 1) = \frac{2}{d}$):*
   - **`KCP` Exponential Slowdown (under extreme-point LP selection):** *Let $v_1, v_2, \dots, v_{2^d}$ be ANY enumeration of all $2^d$ hypercube vertices $\{-1, +1\}^d$. For every $k = 1, \dots, 2^d$, the point $(v_k, 0)$ is an exact extreme-point global minimizer of Kelley's LP subproblem $\min_{\mathcal{D}_d} \hat{f}_{k-1}(x, t) = 0$ (selecting $(v_k, 0)$ among the tied LP minimizers on $\mathcal{D}_d$), $f_d$ is strictly differentiable at $(v_k, 0)$ (zero subgradient tie-breaking), and*
     $$
     f_d(v_k, 0) - f_d^* \;=\; \frac{2}{d} \;=\; f_d(x_0, t_0) - f_d^* \qquad \forall k = 0, 1, \dots, 2^d \quad \text{(zero progress for } 2^d \text{ iterations!)}. \tag{29}
     $$
   - **Box-Constrained `PBM` and `SM` Dimension-Free / Linear Convergence:** *On the exact same constrained problem $\min_{\mathcal{D}_d} f_d$ from $(0, 1)$, both box-constrained `PBM` and projected `SM` move straight along the $t$-axis (projecting $t \ge 0$ onto $\mathcal{D}_d$):*
     * At $\rho = \frac{2}{d}$ (resp. $\eta = \frac{d}{2}$): **both `PBM` and `SM` reach the exact global minimizer $(0, 0)$ with $f_d = 0$ in $1$ iteration** ($2^d$-to-$1$ exact separation!).
     * At fixed dimension-independent $\rho = 1$ (resp. $\eta = 1$): **both `PBM` and `SM` reach $f_d = 0$ in $\lceil d/2 \rceil$ iterations** ($2^d$-to-$\lceil d/2 \rceil$ exponential separation!).

3. **(Exact Finite Polyhedral Termination Lemma for `KCP` and Exact Reverse Separation vs. `PBM` and `SM`).**
   - *(a) Finite polyhedral termination of `KCP`:* For any compact convex $\mathcal{D} \subset \mathbb{R}^d$ and any $m$-facet polyhedral convex function $f(x) = \max_{1 \le j \le m} (a_j + \langle s_j, x \rangle)$ with deterministic facet-selection oracle, **`KCP` terminates at an exact global minimizer $x^* \in \arg\min_{\mathcal{D}} f$ in at most $m$ cuts ($\le m + 1$ oracle calls)**, independent of Lipschitz constants, domain diameter, condition ratio, or target accuracy $\varepsilon$.
   - *(b) Exact reverse separation:* For any $d \ge 1$, $M > 0$, $R > 0$, and $0 < \alpha < \frac{M}{\sqrt{d}}$, define the $(d+1)$-facet asymmetric simplex cone on $\mathcal{D} = [-R, R]^d$:
     $$
     f_{\mathrm{rev}}(x) \;:=\; \max\!\left\{\, \alpha x_1,\;\; \dots,\;\; \alpha x_d,\;\; -\frac{M}{\sqrt{d}}\sum_{i=1}^d x_i \,\right\} \;\in\; \mathcal{C}_{0, M}(\mathbb{R}^d), \tag{30}
     $$
     *with unique global minimizer $x^* = 0$ ($f^* = 0$). Initialized at $x_0 = (R, 0, \dots, 0)$:*
     * **`KCP` terminates at $x^* = 0$ ($f = 0$) in at most $d + 2$ oracle calls** (and **exactly $2$ steps** in $d = 1$ for every $\alpha, M, R > 0$).
     * **Fixed-$\rho$ `PBM` (for any $\rho \ge \frac{\alpha}{R}$, initialized with the standard center cut $\hat{f}_0 = \ell_{x_0}$) and constant-stepsize `SM` ($\eta = 1/\rho$)** execute the identical positive-axis affine step $x_{k+1} = x_k - \frac{\alpha}{\rho} e_1$ on every iteration while $x_{k, 1} > \frac{\alpha}{\rho}$ (prior to crossing the origin), so **both** require at least
       $$
       \min\big(K_{\mathrm{PBM}}(\varepsilon),\; K_{\mathrm{SM}}(\varepsilon)\big) \;\ge\; \left\lceil \frac{\rho(\alpha R - \varepsilon)}{\alpha^2} \right\rceil \tag{31}
       $$
       *steps to reach $f_{\mathrm{rev}}(x_k) \le \varepsilon$ (note that once the iterate crosses $0$, multi-cut `PBM` retains both facets and can reach $0$ immediately while constant-step `SM` can cycle forever; thus $K_{\mathrm{PBM}}(\varepsilon)$ and $K_{\mathrm{SM}}(\varepsilon)$ share the exact pre-crossing lower bound (31) rather than being equal for all $(\rho, \varepsilon)$). Setting $\alpha = \frac{2\varepsilon}{R}$ (for any $0 < \varepsilon < \frac{MR}{2\sqrt{d}}$) and standard scale $\rho = \frac{M}{R}$ yields $\min(K_{\mathrm{PBM}}(\varepsilon), K_{\mathrm{SM}}(\varepsilon)) \ge \left\lceil \frac{M R}{4\varepsilon} \right\rceil = \Omega(M R/\varepsilon)$, while diminishing-stepsize `SM` ($\eta_k = \frac{R}{M\sqrt{k+1}}$) requires $\Omega(M^2 R^2 / \varepsilon^2)$ iterations — versus $\le d + 2$ exact steps for `KCP`!*

### Proof of Theorem 3

**Proof of Part 1.** *(a)* Since $\hat{f}_k \ge \ell_{\hat{x}_k}$, $\hat{f}_k(x_{k+1}) \ge f(\hat{x}_k) + \langle \nabla f(\hat{x}_k), x_{k+1} - \hat{x}_k \rangle$. Combined with $L$-smoothness $f(x_{k+1}) \le \ell_{\hat{x}_k}(x_{k+1}) + \frac{L}{2}\|x_{k+1} - \hat{x}_k\|^2$ and (7) ($\rho\|x_{k+1} - \hat{x}_k\|^2 \le v_k$), we obtain
$$
f(\hat{x}_k) - f(x_{k+1}) \;=\; v_k - \big(f(x_{k+1}) - \hat{f}_k(x_{k+1})\big) \;\ge\; v_k - \frac{L}{2}\|x_{k+1} - \hat{x}_k\|^2 \;\ge\; \left(1 - \frac{L}{2\rho}\right) v_k. \tag{32}
$$
When $\rho \ge \frac{L}{2(1-\beta)}$, $1 - \frac{L}{2\rho} \ge \beta$, so the serious-step test holds at every iteration. Conversely, on $f(x) = \frac{L}{2}x^2$ at $\hat{x}_0 \neq 0$ with $\hat{f}_0 = \ell_{\hat{x}_0}$, $x_1 = (1 - \frac{L}{\rho})\hat{x}_0$, $v_0 = \frac{L^2}{\rho}\hat{x}_0^2$, and $f(\hat{x}_0) - f(x_1) = (1 - \frac{L}{2\rho}) v_0 < \beta v_0$ strictly for every $\rho < \frac{L}{2(1-\beta)}$. *(b)* follows directly from $x_1 = \max(-R, x_0 - \frac{M}{\rho})$ on $f(x) = M|x|$ (matching Theorem 2 Part 1).

**Proof of Part 2.** For every $d \ge 2$, $\|\nabla(\frac{2}{d}t)\|_2 = \frac{2}{d} \le 1$ and $\|\nabla(\frac{1}{d}\langle v, x \rangle)\|_2 = \frac{\sqrt{d}}{d} = \frac{1}{\sqrt{d}} < 1$, so $f_d \in \mathcal{C}_{0, 1}(\mathbb{R}^{d+1})$. Clearly $f_d(x, t) \ge \frac{2}{d} t \ge 0$ on $\mathcal{D}_d$ and $f_d(0, 0) = 0$. At $(x_0, t_0) = (0, 1)$, $\frac{1}{d}\|0\|_1 - (1 - \frac{2}{d}) \le 0 < \frac{2}{d}$, so $\ell_0(x, t) = \frac{2}{d}t \ge 0$ on $\mathcal{D}_d$; hence $\min_{\mathcal{D}_d} \hat{f}_{k-1} \ge 0$ for all $k \ge 1$. For any distinct $v_j, v_k \in \{-1, +1\}^d$, they differ in $h \ge 1$ coordinates, so $\langle v_j, v_k \rangle = d - 2h \le d - 2$, giving
$$
\ell_j(v_k, 0) \;=\; \frac{1}{d}\langle v_j, v_k \rangle - \left(1 - \frac{2}{d}\right) \;\le\; \frac{d - 2}{d} - \frac{d - 2}{d} \;=\; 0, \qquad \ell_0(v_k, 0) = 0. \tag{33}
$$
Thus $\hat{f}_{k-1}(v_k, 0) = 0 = \min_{\mathcal{D}_d} \hat{f}_{k-1}$ is an exact LP minimizer. At $(v_k, 0)$, facet $v_k$ evaluates to $\frac{d}{d} - (1 - \frac{2}{d}) = \frac{2}{d} > 0$, strictly exceeding $\ell_0(v_k, 0) = 0$ and every other facet $w \neq v_k$ ($\le 0$), so $f_d$ is strictly differentiable at $(v_k, 0)$ with value $\frac{2}{d}$ for all $k = 1, \dots, 2^d$. For `PBM`/`SM` starting at $(0, 1)$, $g_0 = (0, \dots, 0, \frac{2}{d})$ keeps $x_k \equiv 0$ and updates $t_{k+1} = \max(0, t_k - \frac{2}{\rho d})$, reaching $(0, 0)$ in $\lceil \frac{\rho d}{2} \rceil$ steps ($1$ step at $\rho = \frac{2}{d}$, $\lceil d/2 \rceil$ steps at $\rho = 1$).

**Proof of Part 3.** *(a)* At any `KCP` iteration $k$, if $f(x_k) = \hat{f}_{k-1}(x_k)$, then $f(x_k) = \hat{f}_{k-1}(x_k) = \min_{\mathcal{D}} \hat{f}_{k-1} \le \min_{\mathcal{D}} f = f^*$, so $x_k$ is an exact global minimizer. Otherwise $f(x_k) > \hat{f}_{k-1}(x_k)$, which means the facet $j_k \in \{1, \dots, m\}$ returned by the oracle at $x_k$ cannot belong to $\{j_0, \dots, j_{k-1}\}$ (else $\hat{f}_{k-1}(x_k) \ge a_{j_k} + \langle s_{j_k}, x_k \rangle = f(x_k)$, contradiction). Since there are only $m$ facets, strict inequality can occur at most $m$ times, forcing exact termination by oracle call $m + 1$. *(b)* The $(d+1)$-facet cone $f_{\mathrm{rev}}$ has facet norms $\alpha < M$ and $\|-\frac{M}{\sqrt{d}}\mathbf{1}\|_2 = M$, so $f_{\mathrm{rev}} \in \mathcal{C}_{0, M}(\mathbb{R}^d)$, and by *(a)* `KCP` terminates at $x^* = 0$ in at most $d + 2$ calls ($2$ steps in $d = 1$: $x_0 = R \to x_1 = -R \to x_2 = 0$). From $x_0 = (R, 0, \dots, 0)$, while $x_{k, 1} > \frac{\alpha}{\rho}$, facet $\alpha x_1$ is strictly active with gradient $\alpha e_1$, so `PBM` ($\rho \ge \frac{\alpha}{R}$) and `SM` ($\eta = 1/\rho$) execute $x_{k+1} = x_k - \frac{\alpha}{\rho}e_1$ (each step being serious for `PBM` since $f(x_k) - f(x_{k+1}) = \frac{\alpha^2}{\rho} = v_k > \beta v_k$), proving (31). For diminishing `SM` with $\eta_k = \frac{R}{M\sqrt{k+1}}$, $\sum_{k=0}^{T-1} \frac{\alpha R}{M\sqrt{k+1}} \le \frac{2\alpha R\sqrt{T}}{M}$, which requires $\sqrt{T} \ge \frac{M(R - \varepsilon/\alpha)}{2\alpha R}$, i.e., $T = \Omega(M^2 R^2/\varepsilon^2)$ at $\alpha = \frac{2\varepsilon}{R}$. $\square$

---

## 5. Theorem 4: Exact Inexact-Oracle Robustness & Breakdown Frontiers for `PBM`, `KCP`, and `SM`

Consider two clean, standard $\delta$-inexact first-order oracle models (Kiwiel, 2006; de Oliveira, Sagastizábal, & Lemaréchal, 2014; Devolder, Glineur, & Nesterov, 2014; Millán & Machado, 2019):
- **Additive $\delta$-value oracle** ($\delta \ge 0$): at each query $x$, the oracle returns $\tilde{f}(x) = f(x) + \eta(x)$ with $|\eta(x)| \le \delta$ and an exact subgradient $\tilde{g}(x) \in \partial f(x)$ (so every cut $\tilde{\ell}_x(y) := \tilde{f}(x) + \langle \tilde{g}(x), y - x \rangle$ satisfies $\tilde{\ell}_x(y) \le f(y) + \delta$ everywhere on $\mathcal{H}$).
- **Additive $\delta_g$-subgradient oracle** ($\delta_g \ge 0$): $\tilde{f}(x) = f(x)$ and $\|\tilde{g}(x) - g(x)\| \le \delta_g$ for some $g(x) \in \partial f(x)$.
- **$(\delta, M)$-Approximate subgradient oracle** for `SM`: $\tilde{g}_k \in \partial_\delta f(x_k)$ (i.e., $f(y) \ge f(x_k) + \langle \tilde{g}_k, y - x_k \rangle - \delta$ for all $y$) with $\|\tilde{g}_k\| \le M$.

**Theorem 4 (Exact `PBM` Nonpositive-Gap Floors, `KCP` Overcutting Collapse, and `SM` Graceful Additive Floor).**

1. **(Exact `PBM` Nonpositive-Observed-Gap Ceilings & 1-Step Rejection Threshold Under Additive $\delta$-Value Error).**
   *Run unmodified `PBM` ($\rho > 0, \beta \in (0, 1)$) with observed model gap $\tilde{v}_k^{\mathrm{mod}} := \tilde{f}(\hat{x}_k) - \hat{f}_k(x_{k+1})$ and descent test $\tilde{f}(\hat{x}_k) - \tilde{f}(x_{k+1}) \ge \beta \tilde{v}_k^{\mathrm{mod}}$.*
   - *(a) Nonpositive-observed-gap ceiling on $\mathcal{C}_{0, M}(\mathcal{H})$:* Whenever `PBM` encounters $\tilde{v}_k^{\mathrm{mod}} \le 0$ (triggering premature termination under any stopping rule $\tilde{v}_k^{\mathrm{mod}} \le \varepsilon_{\mathrm{tol}}$ whenever the true suboptimality satisfies $\Delta_k > \varepsilon_{\mathrm{tol}}$) at a center $\hat{x}_k$ with $\|\hat{x}_k - x^*\| \le R$, its true suboptimality $\Delta_k = f(\hat{x}_k) - f^*$ satisfies the **universal upper bound** (further bounded by $M R$ on $\mathcal{C}_{0, M}$)
     $$
     \Delta_k \;\le\; \Delta_{\mathrm{stall}}^{\mathrm{PBM}}(\delta, \rho, R) \;:=\;
     \begin{cases}
     \sqrt{2\rho R^2 \delta}, & 0 \le \delta \le \dfrac{\rho R^2}{8}, \\[10pt]
     2\delta + \dfrac{\rho R^2}{4}, & \delta \ge \dfrac{\rho R^2}{8},
     \end{cases} \tag{34}
     $$
     *attained with **zero gap** on the 1D function $f(x) = \max\{0, s x\} \in \mathcal{C}_{0, M}(\mathbb{R})$ whenever the witness slope satisfies $s \le M$ (namely $s = \sqrt{2\rho\delta} \le M$ when $\delta \le \frac{\rho R^2}{8}$, and $s = \frac{2\delta}{R} + \frac{\rho R}{4} \le M$ above) with $\tilde{f}(\hat{x}_k) = f(\hat{x}_k) - \delta$ and lifted cut $\tilde{\ell}(x) = \ell(x) + \delta$ (at $\delta = 0$, the proof takes $t \downarrow 0$). In particular, for fixed $\rho > 0$ and small $\delta > 0$, `PBM`'s nonpositive-gap floor degrades as **$\Theta(\sqrt{\delta})$** rather than $O(\delta)$.*
   - *(b) Exact nonpositive-observed-gap ceiling on $\mathcal{C}_{\mu}(\mathcal{H})$:* For every $f \in \mathcal{C}_{\mu}(\mathcal{H})$ ($\mu > 0$), $\tilde{v}_k^{\mathrm{mod}} \le 0$ implies the **exact zero-gap ceiling**
     $$
     \Delta_k \;\le\; \left(2 + \frac{\rho}{\mu}\right)\delta, \tag{35}
     $$
     *attained with **zero gap** on $f(x) = \frac{\mu}{2}x^2$ at $\hat{x}_k = R$ with $\tilde{f}(\hat{x}_k) = \frac{\mu}{2}R^2 - \delta$ and the single tangent cut at $x_{t^*} = \frac{\rho}{2\mu+\rho}R$ lifted by $+\delta$.*
   - *(c) Exact 1-step $\beta$-amplified serious-step rejection threshold:* At any center $\hat{x}_k$ with uncorrupted model $\hat{f}_k$, true actual decrease $A_k := f(\hat{x}_k) - f(x_{k+1})$, and true predicted decrease $v_k^{\mathrm{true}} := f(\hat{x}_k) - \hat{f}_k(x_{k+1}) > 0$, adversarial value errors $-\delta$ at $\hat{x}_k$ and $+\delta$ at $x_{k+1}$ make the observed test compare $A_k - 2\delta$ against $\beta(v_k^{\mathrm{true}} - \delta)$. In the exact-model case $A_k = v_k^{\mathrm{true}}$, step $k$ strictly fails the noisy descent test if and only if
     $$
     \delta \;>\; \delta_{\mathrm{crit}}(\beta, v_k^{\mathrm{true}}) \;:=\; \frac{1 - \beta}{2 - \beta}\, v_k^{\mathrm{true}} \tag{36}
     $$
     *(whereas if the RHS predicted decrease $v_k^{\mathrm{true}}$ is separately held exact/uncorrupted, rejection occurs iff $\delta > \frac{1-\beta}{2} v_k^{\mathrm{true}}$). Consequently, setting $C := \frac{2-\beta}{1-\beta}\delta$, rejection under $A_k = v_k^{\mathrm{true}}$ requires $v_k^{\mathrm{true}} < C$: inverting (14) on $\mathcal{C}_\mu$ gives the necessary condition $\Delta_k < \frac{2\mu+\rho}{2\mu}C = \frac{(2-\beta)(2\mu+\rho)}{2(1-\beta)\mu}\delta$, and inverting both branches of (13) on $\mathcal{C}_{0, M}$ gives the piecewise necessary rejection condition*
     $$
     \Delta_k \;<\;
     \begin{cases}
     \sqrt{\rho R^2 C} \;=\; \sqrt{\dfrac{(2-\beta)\rho R^2 \delta}{1-\beta}}, & C \le \dfrac{\rho R^2}{4}, \\[10pt]
     C + \dfrac{\rho R^2}{4} \;=\; \dfrac{2-\beta}{1-\beta}\delta + \dfrac{\rho R^2}{4}, & C > \dfrac{\rho R^2}{4},
     \end{cases} \tag{36b}
     $$
     *both of which blow up as $\beta \to 1^-$ (amplifying the suboptimality rejection band by $\frac{2-\beta}{1-\beta}$ on $\mathcal{C}_\mu$ and $\sqrt{\frac{2-\beta}{1-\beta}}$ in the small-noise regime $C \le \frac{\rho R^2}{4}$ on $\mathcal{C}_{0, M}$).*

2. **(Exact `KCP` Collapse for ANY $\delta > 0$ or $\delta_g > 0$).**
   - *(a) Constrained `KCP` (Kelley, 1960) under additive $\delta$-value error:* Consider the constrained convex program $\min\{-x : g(x) \le 0,\, x \in [-R, R]\}$. For **any $\delta > 0$**:
     * On $g(x) = x^2 - s_0$ with $0 \le s_0 < \delta$ (strictly feasible with Slater margin $s_0 > 0$ on $[-\sqrt{s_0}, \sqrt{s_0}]$, or feasible with zero slack / no Slater point at $s_0 = 0$), a single $+\delta$-overestimated cut at $x_0 = 0$ yields $(\delta - s_0) + 0\cdot x \le 0$, rendering Kelley's LP **strictly infeasible ($\emptyset$)** permanently.
     * On $g(x) = \alpha x$ ($\alpha > 0$, exact optimum $x^* = 0$, Slater point $x = -R$ has $g(-R) = -\alpha R$), a single $+\delta$-cut at $x_0 = 0$ forces $\alpha x + \delta \le 0 \implies x \le -\frac{\delta}{\alpha}$: if $\delta > \alpha R$, Kelley's LP becomes **strictly infeasible ($\emptyset$)**; if $0 < \delta \le \alpha R$, $x^* = 0$ is permanently excluded and every feasible iterate suffers **permanent suboptimality at least $\frac{\delta}{\alpha}$** — arbitrarily close to the full domain radius $R$ as $\alpha \downarrow \delta/R$, regardless of how small $\delta > 0$ is.
   - *(b) Box-constrained `KCP` under $\delta_g$-subgradient error:* On $f(x) = \max\{\frac{\delta_g}{2} x,\; -M x\} \in \mathcal{C}_{0, M}(\mathbb{R})$ over the box $[-R, R]$ ($x^* = 0, f^* = 0$) initialized at $x_0 = R$, for **any $\delta_g \in (0, 2M)$**, a single $\delta_g$-perturbed subgradient $\tilde{g}_0 = -\frac{\delta_g}{2}$ (exact error $|\tilde{g}_0 - g_0| = \delta_g$) produces the cut $\tilde{\ell}_0(x) = \delta_g R - \frac{\delta_g}{2} x$, whose unique minimizer on the box $[-R, R]$ is $x_1 = R = x_0$, trapping `KCP` at $x_0 = R$ forever while overcutting $x^* = 0$ by $+\delta_g R$! Likewise, on $f(x) = M|x|$ over $[-R, R]$ with $\tilde{g}_0 = M - \delta_g$, the single cut $\tilde{\ell}_0$ overcuts $x^* = 0$ by $+\delta_g R$.

3. **(Exact `SM` Immunity to Value Noise and Graceful $1\cdot\delta$ Additive Floor).**
   - *(a)* Because `SM` never queries function values $f(x_k)$, its iterate trajectory is **identically invariant** to any additive value noise $|\tilde{f}(x) - f(x)| \le \delta$ (zero degradation).
   - *(b)* Under any $(\delta, M)$-approximate subgradient oracle $\tilde{g}_k \in \partial_\delta f(x_k)$ with $\|\tilde{g}_k\| \le M$ on $\mathcal{C}_{0, M}(\mathcal{H})$ with $\|x_0 - x^*\| \le R$ and constant stepsize $\eta > 0$ (cf. Millán & Machado, 2019, Lemma 2),
     $$
     \min_{0 \le k < T} \big(f(x_k) - f^*\big) \;\le\; \delta + \frac{R^2}{2\eta T} + \frac{\eta M^2}{2}. \tag{37}
     $$
     *At fixed $\eta > 0$, the term $\frac{\eta M^2}{2}$ remains as $T \to \infty$; with horizon-tuned stepsize $\eta = \frac{R}{M\sqrt{T}}$ (yielding $\delta + \frac{M R}{\sqrt{T}} \to \delta$), or under any non-summable diminishing schedule ($\eta_k \to 0$ with $\sum_{k=0}^\infty \eta_k = \infty$, e.g. $\eta_k = \frac{R}{M\sqrt{k+1}}$, via the standard weighted average $\min_{k < T}(f(x_k) - f^*) \le \delta + \frac{R^2 + M^2\sum_{k<T}\eta_k^2}{2\sum_{k<T}\eta_k} \to \delta$), `SM` achieves the exact additive floor $1\cdot\delta$ (zero $\sqrt{\delta}$ or $\rho/\mu$ amplification), attained with **zero gap** whenever $R \ge \frac{2\delta}{M}$ on $f(x) = \max\{0, M|x| - \delta\}$ with $x_0 = \frac{2\delta}{M}$ and $\tilde{g}_k = 0 \in \partial_\delta f(x_k)$ (where $f(x_k) - f^* = \delta$ forever). (Note that summable schedules $\sum_k \eta_k < \infty$ can stall strictly above $f^*$ even at $\delta = 0$.)*

### Proof of Theorem 4

**Proof of Part 1.** By hypothesis, $\tilde{f}(\hat{x}_k) \ge f(\hat{x}_k) - \delta$ and $\hat{f}_k(x) \le f(x) + \delta$ for all $x \in \mathcal{H}$. If $\tilde{v}_k^{\mathrm{mod}} = \tilde{f}(\hat{x}_k) - \hat{f}_k(x_{k+1}) \le 0$, then $\hat{f}_k(x_{k+1}) \ge \tilde{f}(\hat{x}_k) \ge f(\hat{x}_k) - \delta$. Applying the exact parallelogram identity (20) to $\phi_k(x_{k+1}) + \frac{\rho}{2}\|x - x_{k+1}\|^2 \le \hat{f}_k(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2 \le f(x) + \delta + \frac{\rho}{2}\|x - \hat{x}_k\|^2$ yields
$$
f(\hat{x}_k) - f(x) \;\le\; 2\delta + \frac{\rho}{4}\|x - \hat{x}_k\|^2 - \rho\left\|x_{k+1} - \frac{\hat{x}_k + x}{2}\right\|^2 \;\le\; 2\delta + \frac{\rho}{4}\|x - \hat{x}_k\|^2 \qquad \forall x \in \mathcal{H}. \tag{38}
$$
- For *(a)*: put $x_t = (1-t)\hat{x}_k + t x^*$ ($t \in (0, 1]$). Convexity gives $t\Delta_k \le f(\hat{x}_k) - f(x_t) \le 2\delta + \frac{\rho R^2}{4}t^2$, so $\Delta_k \le \min_{t \in (0, 1]}(\frac{2\delta}{t} + \frac{\rho R^2}{4}t)$. The unconstrained minimizer $t^* = \sqrt{\frac{8\delta}{\rho R^2}}$ lies in $(0, 1]$ iff $\delta \le \frac{\rho R^2}{8}$, giving $\Delta_k \le \sqrt{2\rho R^2 \delta}$; for $\delta \ge \frac{\rho R^2}{8}$, $t^* = 1$ gives $\Delta_k \le 2\delta + \frac{\rho R^2}{4}$, proving (34). *Matching witnesses:* on $f(x) = \max\{0, s x\}$ at $\hat{x}_k = R$ with $\tilde{f}(R) = s R - \delta$ and single cut $\tilde{\ell}(x) = s_0 x + \delta$:
  * If $\delta \le \frac{\rho R^2}{8}$, set $s = s_0 = \sqrt{2\rho\delta}$: $x_{k+1} = R - \frac{s}{\rho} \ge 0$, $\tilde{\ell}(x_{k+1}) = s R - \frac{s^2}{\rho} + \delta = s R - \delta = \tilde{f}(R)$, so $\tilde{v}_k^{\mathrm{mod}} = 0$ and $\Delta_k = s R = \sqrt{2\rho R^2 \delta}$ identically!
  * If $\delta \ge \frac{\rho R^2}{8}$, set $s = \frac{2\delta}{R} + \frac{\rho R}{4}$ and $s_0 = \frac{\rho R}{2} \le s$: $x_{k+1} = R - \frac{s_0}{\rho} = \frac{R}{2}$, $\tilde{\ell}(\frac{R}{2}) = \frac{\rho R^2}{4} + \delta = s R - \delta = \tilde{f}(R)$, so $\tilde{v}_k^{\mathrm{mod}} = 0$ and $\Delta_k = s R = 2\delta + \frac{\rho R^2}{4}$ identically!
- For *(b)*: put $x_t = (1-t)\hat{x}_k + t x^*$ into (38) and use $\mu$-strong convexity $f(\hat{x}_k) - f(x_t) \ge t\Delta_k + \frac{\mu}{2}t(1-t)\|\hat{x}_k - x^*\|^2$:
  $$
  t\Delta_k + \left(\frac{\mu}{2}t(1-t) - \frac{\rho}{4}t^2\right)\|\hat{x}_k - x^*\|^2 \;\le\; 2\delta.
  $$
  Setting $t^* = \frac{2\mu}{2\mu+\rho}$ cancels the quadratic term and yields $\Delta_k \le \frac{2\delta}{t^*} = (2 + \frac{\rho}{\mu})\delta$, proving (35). *Matching witness:* on $f(x) = \frac{\mu}{2}x^2$ at $\hat{x}_k = R$ with $\Delta_k = \frac{\mu}{2}R^2 = (2 + \frac{\rho}{\mu})\delta$, $\tilde{f}(R) = \Delta_k - \delta$, and the tangent cut at $x_{t^*} = \frac{\rho}{2\mu+\rho}R$ lifted by $+\delta$, Theorem 1 Part 3 gives $v_k^{\mathrm{true}} = \frac{2\mu}{2\mu+\rho}\Delta_k = 2\delta$, whence $\tilde{v}_k^{\mathrm{mod}} = v_k^{\mathrm{true}} - 2\delta = 0$ identically!
- For *(c)*: with uncorrupted model $\hat{f}_k$, $\tilde{f}(\hat{x}_k) = f(\hat{x}_k) - \delta$, $\tilde{f}(x_1) = f(x_1) + \delta$, and $A_k = f(\hat{x}_k) - f(x_1) = v_k^{\mathrm{true}}$, the observed decrease is $v_k^{\mathrm{true}} - 2\delta$ while the observed predicted decrease is $\tilde{v}_k^{\mathrm{mod}} = v_k^{\mathrm{true}} - \delta$. Thus $v_k^{\mathrm{true}} - 2\delta < \beta(v_k^{\mathrm{true}} - \delta) \iff (1 - \beta) v_k^{\mathrm{true}} < (2 - \beta)\delta \iff \delta > \frac{1-\beta}{2-\beta} v_k^{\mathrm{true}}$, proving (36) (while holding the RHS fixed at uncorrupted $v_k^{\mathrm{true}}$ gives $v_k^{\mathrm{true}} - 2\delta < \beta v_k^{\mathrm{true}} \iff \delta > \frac{1-\beta}{2} v_k^{\mathrm{true}}$). Setting $C := \frac{2-\beta}{1-\beta}\delta$, rejection implies $v_k^{\mathrm{true}} < C$: on $\mathcal{C}_\mu$, (14) yields $\frac{2\mu}{2\mu+\rho}\Delta_k \le v_k^{\mathrm{true}} < C \implies \Delta_k < \frac{2\mu+\rho}{2\mu}C$; on $\mathcal{C}_{0, M}$, if $C \le \frac{\rho R^2}{4}$ then $\Delta_k \ge \frac{\rho R^2}{2}$ would force $v_k^{\mathrm{true}} \ge \frac{\rho R^2}{4} \ge C$ by the second branch of (13), so $\Delta_k < \frac{\rho R^2}{2}$ and the first branch gives $\frac{\Delta_k^2}{\rho R^2} < C \implies \Delta_k < \sqrt{\rho R^2 C}$; if $C > \frac{\rho R^2}{4}$, then either $\Delta_k < \frac{\rho R^2}{2} < C + \frac{\rho R^2}{4}$ or the second branch of (13) gives $\Delta_k - \frac{\rho R^2}{4} \le v_k^{\mathrm{true}} < C \implies \Delta_k < C + \frac{\rho R^2}{4}$, proving (36b).

**Proof of Part 2.** *(a)* On $\min\{-x : x^2 - s_0 \le 0,\, x \in [-R, R]\}$ with $0 \le s_0 < \delta$, querying $x_0 = 0$ with $+\delta$ error yields the cut $(\delta - s_0) + 0\cdot x \le 0$, which has empty feasible set. On $\min\{-x : \alpha x \le 0,\, x \in [-R, R]\}$ ($x^* = 0$), querying $x_0 = 0$ with $+\delta$ error yields $\alpha x + \delta \le 0$, restricting every subsequent iterate to $[-R, -\frac{\delta}{\alpha}]$ (or $\emptyset$ if $\delta > \alpha R$), with permanent suboptimality $\frac{\delta}{\alpha}$. *(b)* On $f(x) = \max\{\frac{\delta_g}{2}x, -M x\}$ at $x_0 = R$, $g_0 = \frac{\delta_g}{2}$ and $\tilde{g}_0 = -\frac{\delta_g}{2}$ satisfies $|\tilde{g}_0 - g_0| = \delta_g$; $\tilde{\ell}_0(x) = \frac{\delta_g}{2}R - \frac{\delta_g}{2}(x - R) = \delta_g R - \frac{\delta_g}{2}x$ is strictly decreasing in $x$, so $\arg\min_{[-R, R]} \tilde{\ell}_0 = \{R\} = \{x_0\}$ forever, and $\tilde{\ell}_0(0) = \delta_g R > 0 = f(0)$.

**Proof of Part 3.** Expanding $\|x_{k+1} - x^*\|^2 \le \|x_k - \eta \tilde{g}_k - x^*\|^2 = \|x_k - x^*\|^2 - 2\eta\langle \tilde{g}_k, x_k - x^* \rangle + \eta^2\|\tilde{g}_k\|^2$ and substituting $\langle \tilde{g}_k, x_k - x^* \rangle \ge f(x_k) - f^* - \delta$ (from $\tilde{g}_k \in \partial_\delta f(x_k)$) and $\|\tilde{g}_k\| \le M$ yields $2\eta(f(x_k) - f^* - \delta) \le \|x_k - x^*\|^2 - \|x_{k+1} - x^*\|^2 + \eta^2 M^2$. Summing $k = 0, \dots, T-1$ and dividing by $2\eta T$ yields (37). On $f(x) = \max\{0, M|x| - \delta\}$ at $x_0 = \frac{2\delta}{M}$: $f(x_0) = \delta$, $f^* = 0$, and $0 \in \partial_\delta f(x_0)$ (since $f(y) \ge 0 = f(x_0) + 0\cdot(y - x_0) - \delta$ for all $y$), so `SM` with $\tilde{g}_k = 0$ stays at $x_k = x_0$ with exact suboptimality $\delta$. $\square$

---

## 6. Theorem 5: Exact 3-Regime Smooth Null-Step PEP Frontier, Candidate-vs.-Center Iterate Frontier, and Parameter-Free Smooth Adaptation

Let $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ ($0 \le \mu < L < \infty$). For any fixed proximal center $\hat{x} \in \mathcal{H}$ and $\rho > 0$, define the strongly convex smooth proximal objective
$$
F(x) \;:=\; f(x) + \frac{\rho}{2}\|x - \hat{x}\|^2 \;\in\; \mathcal{F}_{\mu + \rho,\, L + \rho}(\mathcal{H}), \qquad x^*_\rho := \arg\min_{x \in \mathcal{H}} F(x), \qquad m^* := F(x^*_\rho), \tag{39}
$$
and the **proximal-subproblem value gap** $\delta_j := m^* - m_j \ge 0$ (where $m_j = \min_x(\hat{f}_j(x) + \frac{\rho}{2}\|x - \hat{x}\|^2)$).

**Theorem 5 (Exact 3-Regime $C^1$ Smooth 1-Null-Step Contraction, Exact Candidate-Iterate Overshoot vs. Center Monotonicity, and Parameter-Free Smooth Adaptation).**

1. **(Exact 3-Regime Zero-Gap 1-Update Smooth Model-Update PEP Contraction on $\mathcal{F}_{0, L}(\mathcal{H})$ and $\mathcal{F}_{\mu, L}(\mathcal{H})$).**
   *For every $0 \le \mu < L < \infty$, every $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$, every $\rho > 0$, every center $\hat{x} \in \mathcal{H}$, and every valid lower model $\hat{f}_j \le f$ with $\delta_j > 0$ updated via $\hat{f}_{j+1} \ge \max\{\bar{\ell}_{j+1}, \ell_{j+1}\}$ (where the supremum is taken over arbitrary valid lower models $\hat{f}_j \le f$ with $\delta_j > 0$ and includes the least permitted update $\hat{f}_{j+1} = \max\{\bar{\ell}_{j+1}, \ell_{j+1}\}$):*
   $$
   \sup_{\substack{f \in \mathcal{F}_{\mu, L}(\mathcal{H}),\, \hat{f}_j \le f,\, \delta_j > 0}} \frac{\delta_{j+1}}{\delta_j} \;=\; \gamma_{\mathrm{smooth}}\!\left(\frac{\rho}{L}\right) \;:=\;
   \begin{cases}
   \dfrac{L}{L + \rho}, & \text{(Regime A)}\;\; 0 < \rho \le L, \\[10pt]
   \dfrac{3L - \rho}{4L}, & \text{(Regime B)}\;\; L \le \rho \le 2L, \\[10pt]
   \dfrac{L^2}{\rho^2}, & \text{(Regime C)}\;\; \rho \ge 2L.
   \end{cases} \tag{40}
   $$
   *The exact curve $r \mapsto \gamma_{\mathrm{smooth}}(r)$ ($r = \rho/L$) is $C^1$-smooth across both phase transitions $r = 1$ ($\gamma = \frac{1}{2}$, $\gamma' = -\frac{1}{4}$) and $r = 2$ ($\gamma = \frac{1}{4}$, $\gamma' = -\frac{1}{4}$). It proves that Liao & Zheng's (`arXiv:2609.15806v1`, Lemma 4 & Corollaries 1–2) bound $\frac{L}{L + \rho}$ is exact on $(0, L]$ over arbitrary valid lower models, and **strictly sharpens it for every $\rho > L$** — by an unbounded factor $\Theta(\rho/L)$ in Regime C ($\frac{L^2}{\rho^2}$ vs. $\frac{L}{L+\rho}$). Equality in (40) is attained with **zero gap** in all three regimes on $f(x) = \frac{L}{2}x^2 \in \mathcal{F}_{\mu, L}(\mathbb{R})$ at $\hat{x} = 0$ with valid lower models missing the center tangent (note that along conventionally initialized `PBM` carrying the center tangent $\ell_{\hat{x}}$, $\delta_j = 0$ at $x^*$, and by Theorem 3(1a) zero null steps occur whenever $\rho \ge \frac{L}{2(1-\beta)}$).*

2. **(Candidate-Iterate $x_{k+1}$ Overshoot Ceiling vs. Monotonicity of Serious Centers $\hat{x}_k$).**
   *Let $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ ($0 \le \mu < L$) attain a global minimizer $x^*$ with $\Delta_k := f(\hat{x}_k) - f^* > 0$, and consider any valid multi-cut bundle model satisfying $\ell_{\hat{x}_k} \le \hat{f}_k \le f$.*
   - *(a) Universal overshoot ceiling on $\mathcal{F}_{0, L}(\mathcal{H})$ and valid contraction bound on $\mathcal{F}_{\mu, L}(\mathcal{H})$:*
     $$
     \frac{f(x_{k+1}) - f^*}{f(\hat{x}_k) - f^*} \;\le\;
     \begin{cases}
     \left(\dfrac{L}{\rho} - 1\right)^{\!2}, & 0 < \rho \le \dfrac{L}{2}, \\[10pt]
     1 - \left(1 - \dfrac{L}{2\rho}\right)\dfrac{2\mu}{2\mu + \rho}, & \rho > \dfrac{L}{2}.
     \end{cases} \tag{41}
     $$
     *For $0 < \rho \le \frac{L}{2}$, the ceiling $(\frac{L}{\rho} - 1)^2$ is **zero-gap tight** on both $\mathcal{F}_{0, L}$ and $\mathcal{F}_{\mu, L}$ (attained on $f(x) = \frac{L}{2}x^2$ with $\hat{f}_k = \ell_{\hat{x}_k}$), demonstrating unbounded candidate-iterate ascent $\Theta((L/\rho)^2)$ as $\rho/L \to 0^+$ while serious centers $\hat{x}_k$ stay fixed on null steps and decrease strictly on nonstationary serious steps ($f(\hat{x}_{k+1}) \le f(\hat{x}_k) - \beta v_k$).*
     *For $\rho \ge \frac{L}{2}$ on $\mathcal{F}_{0, L}$ ($\mu = 0$), the ceiling $1$ is **zero-gap tight** (approached by shallow positive-curvature quadratics as curvature $\to 0^+$). For $\rho > \frac{L}{2}$ on $\mathcal{F}_{\mu, L}$ ($\mu > 0$), single-cut steps ($\hat{f}_k = \ell_{\hat{x}_k}$) attain the exact Taylor–Hendrickx–Glineur (2018, Theorem 3.3) gradient-descent contraction $\max((1-\frac{\mu}{\rho})^2, (1-\frac{L}{\rho})^2)$, whereas (41) is a valid multi-cut upper bound strictly separated from the true multi-cut supremum for fixed positive $(\mu, L, \rho)$ (since smoothness and validity of $\bar{\ell}_{k+1}$ imply $\|\nabla f(\hat{x}_k) - \bar{s}_{k+1}\|^2 \le 2 L e_k$, preventing $v_k/\Delta_k \to \frac{2\mu}{2\mu+\rho}$ and $e_k/\Delta_k \to 0$ simultaneously).*

3. **(Parameter-Free Smooth Adaptation of Classical `PBM` on $\mathcal{F}_{\mu, L}(\mathcal{H})$ Without Knowing $L$ or $\mu$).**
   *Run unmodified classical `PBM` with any fixed $\rho > 0$ and $\beta \in (0, 1)$ (carrying a center cut $\ell_{\hat{x}_k}$ at initialization and after each serious step, with aggregate-preserving null updates) on any $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ ($\mu > 0$, condition number $\kappa := L/\mu$). Let $\Delta_\rho^* := f(\hat{x}_k) - m^* \ge \frac{\mu}{\mu + \rho}\Delta_k > 0$.*
   - *(a) Forced serious-step threshold (cf. Liao & Zheng `arXiv:2609.15806v1`, Propositions 1 and 3):* Every null step satisfies $\delta_j > \frac{(1 - \beta)\rho}{L + \rho}\,\Delta_\rho^*$. Consequently, starting from any $\hat{f}_0 \ge \ell_{\hat{x}_k}$ (for which $\delta_0 \le \frac{1}{2\rho}\|\nabla f(\hat{x}_k)\|^2 \le \frac{L}{\rho}\Delta_k$), the number of consecutive null steps before a serious step is forced satisfies
     $$
     N_{\mathrm{null}}^{\mathrm{smooth}}(\rho, \beta, \mu, L) \;\le\;
     \begin{cases}
     0, & \rho \ge \dfrac{L}{2(1 - \beta)}, \\[10pt]
     \left\lceil \dfrac{\ln\!\left(\dfrac{L(L + \rho)(\mu + \rho)}{(1 - \beta)\mu \rho^2}\right)}{\ln\!\left(1 / \gamma_{\mathrm{smooth}}(\rho/L)\right)} \right\rceil, & 0 < \rho < \dfrac{L}{2(1 - \beta)}.
     \end{cases} \tag{42}
     $$
   - *(b) Global parameter-free linear convergence:* Combining (42) with Theorem 1 (14) yields $\Delta(\hat{x}_S) \le \varepsilon$ after at most $S \le \left\lceil \frac{\ln(\Delta_0/\varepsilon)}{\ln\left(\frac{2\mu+\rho}{2\mu(1-\beta)+\rho}\right)} \right\rceil$ serious steps and at most
     $$
     (1 + N_{\mathrm{null}}^{\mathrm{smooth}}) S \;=\; O\!\left(\frac{1}{\beta}\left(1 + \frac{\rho}{\mu}\right)\left(1 + \frac{L}{\rho}\right)\log\!\left(\frac{\kappa(1 + L/\rho)(1 + \rho/\mu)}{1 - \beta}\right)\log\!\left(\frac{\Delta_0}{\varepsilon}\right)\right)
     $$
     *total oracle calls (contrasting with Díaz & Grimmer 2023, Theorem 2.1, which gives $O(\varepsilon^{-3})$ at fixed $\rho$ on nonsmooth $\mathcal{C}_{0, M}$ and $O(\varepsilon^{-2})$ when $\rho = \Theta(\varepsilon/D^2)$).*

### Proof of Theorem 5

**Proof of Part 1.**
*Upper bound (exact quadratic completion of squares + two-cut duality):* Since $F(x) = f(x) + \frac{\rho}{2}\|x - \hat{x}\|^2 \in \mathcal{F}_{\mu+\rho, L+\rho}(\mathcal{H})$ has unique global minimizer $x^*_\rho$ with $\nabla F(x^*_\rho) = 0$ and $F(x^*_\rho) = m^*$, $(L + \rho)$-smoothness of $F$ gives $F(x) \le m^* + \frac{L + \rho}{2}\|x - x^*_\rho\|^2$ for all $x \in \mathcal{H}$. On the other hand, by (6), $m_j + \frac{\rho}{2}\|x - x_{j+1}\|^2 = \bar{\ell}_{j+1}(x) + \frac{\rho}{2}\|x - \hat{x}\|^2 \le F(x)$ for all $x \in \mathcal{H}$. Subtracting and completing the square in $x$ yields the exact identity
$$
\delta_j \;=\; m^* - m_j \;\ge\; \sup_{x \in \mathcal{H}} \left\{\frac{\rho}{2}\|x - x_{j+1}\|^2 - \frac{L + \rho}{2}\|x - x^*_\rho\|^2\right\} \;=\; \frac{\rho(L + \rho)}{2 L}\|x_{j+1} - x^*_\rho\|^2, \tag{43}
$$
attained at $x = \frac{(L + \rho)x^*_\rho - \rho x_{j+1}}{L}$ (exact rank-1 `LDL^T` certificate: $\frac{L+\rho}{2}\|x - x^*_\rho\|^2 - \frac{\rho}{2}\|x - x_{j+1}\|^2 = \frac{L}{2}\|x - \frac{(L+\rho)x^*_\rho - \rho x_{j+1}}{L}\|^2 - \frac{\rho(L+\rho)}{2L}\|x_{j+1} - x^*_\rho\|^2$).

Set $t := F(x_{j+1}) - m^* \ge 0$. By $(L + \rho)$-smoothness of $F$ at $x_{j+1}$ together with (43), we obtain both
$$
t \;=\; F(x_{j+1}) - m^* \;\le\; \frac{L + \rho}{2}\|x_{j+1} - x^*_\rho\|^2 \;\le\; \frac{L}{\rho}\,\delta_j, \qquad \text{and} \qquad \|d_j\|^2 \;=\; \|\nabla F(x_{j+1})\|^2 \;\le\; 2(L + \rho)\, t, \tag{44}
$$
where $d_j = g_{j+1} - \bar{s}_{j+1} = \nabla f(x_{j+1}) + \rho(x_{j+1} - \hat{x}) = \nabla F(x_{j+1})$ identically.
Moreover $r_j = f(x_{j+1}) - \hat{f}_j(x_{j+1}) = F(x_{j+1}) - m_j = \delta_j + t$. Substituting $r_j = \delta_j + t$ and $\|d_j\|^2 \le 2(L + \rho) t$ into our exact two-cut dual bound (17) yields
$$
\delta_j - \delta_{j+1} \;=\; m_{j+1} - m_j \;\ge\; \max_{\alpha \in [0, 1]} \left\{\alpha(\delta_j + t) - \alpha^2\frac{L + \rho}{\rho}\, t\right\} \qquad \text{for } t \in \left[0, \frac{L}{\rho}\delta_j\right]. \tag{45}
$$
Now choose a fixed $\alpha \in (0, 1]$ for each regime (an exact linear-in-$t$ dual certificate):
- **Regime A ($0 < \rho \le L$):** Set $\alpha = \frac{\rho}{L + \rho} \in (0, \frac{1}{2}]$. The coefficient of $t$ in (45) is $\alpha - \alpha^2\frac{L+\rho}{\rho} = 0$ identically, giving $\delta_j - \delta_{j+1} \ge \frac{\rho}{L + \rho}\delta_j \iff \delta_{j+1} \le \frac{L}{L + \rho}\delta_j$.
- **Regime B ($L \le \rho \le 2L$):** Set $\alpha = \frac{\rho}{2L} \in [\frac{1}{2}, 1]$. The coefficient of $t$ in (45) is $\alpha(1 - \frac{L+\rho}{2L}) = \frac{\rho(L - \rho)}{4 L^2} \le 0$. Since $t \le \frac{L}{\rho}\delta_j$, substituting $t = \frac{L}{\rho}\delta_j$ yields
  $$
  \delta_j - \delta_{j+1} \;\ge\; \frac{\rho}{2L}\delta_j + \frac{\rho(L - \rho)}{4 L^2}\cdot\frac{L}{\rho}\delta_j \;=\; \frac{L + \rho}{4L}\,\delta_j \quad \Longleftrightarrow \quad \delta_{j+1} \;\le\; \frac{3L - \rho}{4L}\,\delta_j.
  $$
- **Regime C ($\rho \ge 2L$):** Set $\alpha = 1$. The coefficient of $t$ in (45) is $1 - \frac{L+\rho}{\rho} = -\frac{L}{\rho} < 0$. Substituting $t \le \frac{L}{\rho}\delta_j$ yields
  $$
  \delta_j - \delta_{j+1} \;\ge\; \delta_j - \frac{L}{\rho}\cdot\frac{L}{\rho}\delta_j \;=\; \left(1 - \frac{L^2}{\rho^2}\right)\delta_j \quad \Longleftrightarrow \quad \delta_{j+1} \;\le\; \frac{L^2}{\rho^2}\,\delta_j.
  $$

*Zero-gap pure-rational 1D witnesses across all three regimes:* Let $f(x) = \frac{L}{2}x^2 \in \mathcal{F}_{\mu, L}(\mathbb{R})$ (valid for every $0 \le \mu < L$) with $\hat{x} = 0$ ($x^*_\rho = 0, m^* = 0$).
- **Regime A ($0 < \rho \le L$):** Take the exact convex combination $\hat{f}_0(x) = \frac{L+\rho}{2L}\ell_{+1}(x) + \frac{L-\rho}{2L}\ell_{-1}(x) = \rho x - \frac{L}{2}$ of the two exact tangent cuts $\ell_{\pm 1}(x) = \pm L x - \frac{L}{2}$ at $x = \pm 1$. Then $x_1 = -1$, $m_0 = -\frac{L+\rho}{2}$, $\delta_0 = \frac{L+\rho}{2}$, and the new cut at $x_1 = -1$ is $\ell_1(x) = -L x - \frac{L}{2}$. The 2-cut QP $\min_x \{\max(\rho x - \frac{L}{2}, -L x - \frac{L}{2}) + \frac{\rho}{2}x^2\}$ has unique minimizer $x_2 = 0$ with exact KKT weights $(\frac{L}{L+\rho}, \frac{\rho}{L+\rho})$ and $m_1 = -\frac{L}{2}$, giving $\delta_1 / \delta_0 = \frac{L}{L + \rho}$ identically.
- **Regimes B & C ($\rho \ge L$):** Take the single exact tangent cut at $x_{\mathrm{tan}} = 1$, $\hat{f}_0(x) = L x - \frac{L}{2}$. Then $x_1 = -\frac{L}{\rho}$, $m_0 = -\frac{L(L+\rho)}{2\rho}$, $\delta_0 = \frac{L(L+\rho)}{2\rho}$, and the new cut at $x_1$ is $\ell_1(x) = -\frac{L^2}{\rho} x - \frac{L^3}{2\rho^2}$.
  * In **Regime B ($L \le \rho \le 2L$)**: the two cuts intersect at $x_2 = \frac{\rho - L}{2\rho}$, where $-\rho x_2 = -\frac{\rho - L}{2} \in [-\frac{L^2}{\rho}, L]$ (since $\rho(\rho - L) \le 2L^2 \iff (\rho - 2L)(\rho + L) \le 0 \iff \rho \le 2L$), certifying $x_2$ as the unique QP minimizer with $m_1 = -\frac{(3L-\rho)(L+\rho)}{8\rho}$, so $\delta_1 / \delta_0 = \frac{3L - \rho}{4L}$ identically.
  * In **Regime C ($\rho \ge 2L$)**: $\ell_1$ alone is active with minimizer $x_2 = \frac{L^2}{\rho^2}$, certified by the exact polynomial identity
    $$
    \ell_1(x_2) - \hat{f}_0(x_2) \;=\; \frac{L}{2} - \frac{3 L^3}{2\rho^2} - \frac{L^4}{\rho^3} \;=\; \frac{L(\rho + L)^2(\rho - 2L)}{2\rho^3} \;\ge\; 0 \qquad \forall \rho \ge 2L,
    $$
    giving $m_1 = -\frac{L^3(L+\rho)}{2\rho^3}$ and $\delta_1 / \delta_0 = \frac{L^2}{\rho^2}$ identically.

**Proof of Part 2.** Because $\ell_{\hat{x}_k} \le \hat{f}_k \le f$, we have $-\langle \nabla f(\hat{x}_k), x_{k+1} - \hat{x}_k \rangle = f(\hat{x}_k) - \ell_{\hat{x}_k}(x_{k+1}) \ge f(\hat{x}_k) - \hat{f}_k(x_{k+1}) = v_k \ge \rho\|x_{k+1} - \hat{x}_k\|^2$. By Cauchy–Schwarz, $\|x_{k+1} - \hat{x}_k\| \le \frac{1}{\rho}\|\nabla f(\hat{x}_k)\|$. Inserting both into $L$-smoothness at $\hat{x}_k$ yields
$$
f(x_{k+1}) - f(\hat{x}_k) \;\le\; \langle \nabla f(\hat{x}_k), x_{k+1} - \hat{x}_k \rangle + \frac{L}{2}\|x_{k+1} - \hat{x}_k\|^2 \;\le\; \left(\frac{L}{2} - \rho\right)\|x_{k+1} - \hat{x}_k\|^2. \tag{46}
$$
- If $0 < \rho \le \frac{L}{2}$, then $\frac{L}{2} - \rho \ge 0$, so $f(x_{k+1}) - f(\hat{x}_k) \le \frac{L - 2\rho}{2\rho^2}\|\nabla f(\hat{x}_k)\|^2 \le \frac{L(L - 2\rho)}{\rho^2}\Delta_k$ (using $\|\nabla f(\hat{x}_k)\|^2 \le 2L\Delta_k$), giving $\frac{\Delta(x_{k+1})}{\Delta_k} \le 1 + \frac{L(L-2\rho)}{\rho^2} = (\frac{L}{\rho} - 1)^2$, attained identically on $f(x) = \frac{L}{2}x^2$ with $\hat{f}_k = \ell_{\hat{x}_k}$.
- If $\rho > \frac{L}{2}$, then (32) and Theorem 1 (14) combine immediately to give $f(\hat{x}_k) - f(x_{k+1}) \ge (1 - \frac{L}{2\rho})v_k \ge (1 - \frac{L}{2\rho})\frac{2\mu}{2\mu + \rho}\Delta_k$, proving (41).

**Proof of Part 3.** If iteration $j$ is a null step, then $(1 - \beta)\Delta_\rho^* \le (1 - \beta)\tilde{v}_j \le (1 - \beta)v_j < r_j = \delta_j + t \le \big(1 + \frac{L}{\rho}\big)\delta_j$ by (44), so $\delta_j > \frac{(1-\beta)\rho}{L + \rho}\Delta_\rho^*$. At $j = 0$ with $\hat{f}_0 \ge \ell_{\hat{x}_k}$, $m_0 \ge \min_x(\ell_{\hat{x}_k}(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2) = f(\hat{x}_k) - \frac{1}{2\rho}\|\nabla f(\hat{x}_k)\|^2$, whence $\delta_0 = m^* - m_0 \le f(\hat{x}_k) - m_0 \le \frac{1}{2\rho}\|\nabla f(\hat{x}_k)\|^2 \le \frac{L}{\rho}\Delta_k$. Meanwhile $\Delta_\rho^* = f(\hat{x}_k) - \min_x(f(x) + \frac{\rho}{2}\|x - \hat{x}_k\|^2) \ge \frac{\mu}{\mu + \rho}\Delta_k$ (by optimizing $x_t = (1-t)\hat{x}_k + t x^*$ at $t = \frac{\mu}{\mu+\rho}$). Combining with $\delta_j \le \gamma_{\mathrm{smooth}}(\rho/L)^j \delta_0$ and Theorem 3 Part 1(a) (for $\rho \ge \frac{L}{2(1-\beta)}$) yields (42) and the stated global linear complexity. $\square$

---

## 7. Independent Exact Verification Summary

All algebraic identities, rank-1 `LDL^T` PSD certificates, KKT optimality conditions, exact piecewise-linear / quadratic witness evaluations across all regimes of Theorems 1–5, AST zero-float hygiene checks, and strict `prior-art.json` schema and negative-control checks are independently verified in [`verify.py`](verify.py) using pure Python 3 standard-library exact integer and `fractions.Fraction` arithmetic (zero `float`, zero `complex`, zero `assert`, zero `/` or `**` operators, running cleanly under `python3 -B -I -O -W error`).
