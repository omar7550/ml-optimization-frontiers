# Exact Deterministic Convergence Frontiers, Overshoot-to-Descent Phase Transitions, Limiting-Accumulator Contraction Laws, and Two-Sided Coordinate-vs-Norm Separations for AdaGrad and AdaGrad-Norm on $\mathcal{F}_{0,L}$ and $\mathcal{F}_{\mu,L}$

**Date:** 2026-12-07  
**Status:** Complete self-contained mathematical paper with zero-float exact rational / `LDL^T` / interval-bracketed verification in [`verify.py`](./verify.py) and live 5-venue Step-0 audit in [`prior-art.json`](./prior-art.json).

---

## 1. Introduction, Problem Setup, and Algorithmic Conventions

Adaptive gradient methods—originating with **AdaGrad** (Duchi, Hazan, & Singer, *JMLR* 2011; McMahan & Streeter, *COLT* 2010) and its rotationally invariant norm variant **AdaGrad-Norm** (Ward, Wu, & Bottou, *ICML* 2019 / *JMLR* 2020)—automatically adapt step sizes from accumulated squared gradient norms without prior knowledge of the smoothness constant $L$. While their asymptotic and high-probability convergence orders are extensively studied (Li & Orabona, *AISTATS* 2019; Xie, Wu, & Ward, *AISTATS* 2020; Défossez et al., *TMLR* 2022; Traoré & Pauwels, *ORL* 2021; Faw et al., *COLT* 2022; Liu, Nguyen, Ene, & Nguyen, *ICLR* 2023; Attia & Koren, *COLT* 2023; Zamani & Glineur, 2023; Liu, Pan, & Zhang, 2024; Jiang, Maladkar, & Mokhtari, 2024; Jin & Wang, 2026; Preobrazhenskaia et al., 2026), exact worst-case Performance Estimation Problem (PEP) frontiers, sharp transient blowup laws, exact limiting-accumulator phase diagrams, sharp last-iterate smooth-convex constants for the unmodified recursion, and exact deterministic two-sided separations between Coordinate AdaGrad and AdaGrad-Norm remain largely unquantified. Notably, live repository tree audits of both `PerformanceEstimation/PEPit` (299 entries) and `AutoLyap/AutoLyap` (381 entries) found zero AdaGrad or AdaGrad-Norm files by name/path.

### 1.1 Function Classes

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$ (in particular $\mathbb{R}^d$ with the Euclidean norm). For $0 \le \mu < L < \infty$, let $\mathcal{F}_{\mu, L}(\mathcal{H})$ denote the class of continuously differentiable $\mu$-strongly convex functions $f : \mathcal{H} \to \mathbb{R}$ with $L$-Lipschitz gradient attaining a finite minimum $f^* = f(x^*)$ at some $x^* \in \mathcal{H}$ (unique when $\mu > 0$). When $\mu > 0$, define the condition number $\kappa := L/\mu > 1$ and inverse condition number $q := \mu/L = 1/\kappa \in (0, 1)$; when $\mu = 0$, $q = 0$.

By Taylor, Hendrickx, & Glineur (*Math. Program.* 2017), every $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ satisfies the smooth strongly convex interpolation inequality at all pairs $(x, y) \in \mathcal{H}^2$:
$$
f(y) \ge f(x) + \langle \nabla f(x), y - x \rangle + \frac{1}{2(L - \mu)}\|\nabla f(y) - \nabla f(x)\|^2 + \frac{\mu L}{2(L - \mu)}\|y - x\|^2 - \frac{\mu}{L - \mu}\langle \nabla f(y) - \nabla f(x), y - x \rangle,
$$
and summing this inequality at $(x, y)$ and $(y, x)$ gives the exact co-coercivity inequality
$$
\mathcal{C}_{\mu, L}(x, y) := (L + \mu)\langle \nabla f(x) - \nabla f(y), x - y \rangle - \mu L \|x - y\|^2 - \|\nabla f(x) - \nabla f(y)\|^2 \ge 0. \tag{1.1}
$$
In the smooth convex case $\mu = 0$, interpolation at $(x, x^*)$ reduces to
$$
\langle \nabla f(x), x - x^* \rangle \ge f(x) - f^* + \frac{1}{2L}\|\nabla f(x)\|^2, \qquad \langle \nabla f(x), x - x^* \rangle \ge \frac{1}{L}\|\nabla f(x)\|^2. \tag{1.2}
$$
For any iterate sequence $(x_k)_{k \ge 0}$, we write $g_k := \nabla f(x_k)$, $r_k := x_k - x^*$, $D_0 := \|x_0 - x^*\|$, and $\Delta_k := f(x_k) - f^*$.

### 1.2 Explicit Update Conventions

Given a base step size $\eta > 0$ and initial accumulator $b_0 > 0$ (or coordinate vector $b_0 = (b_{0,1}, \dots, b_{0,d}) \in (0, \infty)^d$), we explicitly distinguish three deterministic schemes:

1. **Post-update (same-step / canonical) AdaGrad-Norm** (scalar norm specialization of the adaptive-regularization lineage of Duchi–Hazan–Singer 2011; directly introduced and analyzed by Ward–Wu–Bottou 2019/2020, Xie–Wu–Ward 2020, and Traoré–Pauwels 2021):
   $$
   b_{k+1} := \sqrt{b_k^2 + \|g_k\|^2}, \qquad \alpha_k := \frac{\eta}{b_{k+1}}, \qquad x_{k+1} := x_k - \alpha_k g_k. \tag{1.3}
   $$
   Crucially, every post-update step is **self-bounded**: $\|x_{k+1} - x_k\| = \frac{\eta \|g_k\|}{\sqrt{b_k^2 + \|g_k\|^2}} < \eta$ for all $k \ge 0$.
2. **Pre-update (lagged / predictable) AdaGrad-Norm** (square-root $\varepsilon = 0$ specialization of the lagged step-size convention of Li & Orabona 2019, whose almost-sure Theorem 1 uses exponent $\frac{1}{2} + \varepsilon$ with $\varepsilon > 0$):
   $$
   \tilde{\alpha}_k := \frac{\eta}{\tilde{b}_k}, \qquad x_{k+1} := x_k - \tilde{\alpha}_k g_k, \qquad \tilde{b}_{k+1} := \sqrt{\tilde{b}_k^2 + \|g_k\|^2}, \qquad \tilde{b}_0 := b_0. \tag{1.4}
   $$
   Here step lengths $\|x_{k+1} - x_k\| = \frac{\eta \|g_k\|}{\tilde{b}_k}$ are **not** bounded by $\eta$.
3. **Coordinate AdaGrad (post-update canonical)** in $\mathbb{R}^d$ (Duchi–Hazan–Singer 2011; McMahan–Streeter 2010):
   $$
   b_{k+1, i} := \sqrt{b_{k, i}^2 + g_{k, i}^2}, \qquad \alpha_{k, i} := \frac{\eta}{b_{k+1, i}}, \qquad x_{k+1, i} := x_{k, i} - \alpha_{k, i} g_{k, i} \quad (i = 1, \dots, d). \tag{1.5}
   $$

We define the dimensionless **initial mistuning ratio**, **critical accumulator threshold**, and **normalized effective step sizes**:
$$
\rho_0 := \frac{\eta L}{b_0} > 0, \qquad c := b_{\mathrm{crit}} := \frac{\eta L}{2}, \qquad h_k := L \alpha_k = \frac{\eta L}{b_{k+1}}, \qquad \tilde{h}_k := L \tilde{\alpha}_k = \frac{\eta L}{\tilde{b}_k}. \tag{1.6}
$$
Whenever $b_k$ converges monotonically upward as $k \to \infty$, we denote the limiting accumulator and limiting effective step size by $b_\infty := \lim_{k \to \infty} b_k \in [b_0, \infty]$ and $\eta_\infty := \eta / b_\infty$ (and coordinatewise $b_{\infty, i}$, $\eta_{\infty, i} := \eta / b_{\infty, i}$).

### 1.3 Summary of Main Results and Honest Novelty Positioning

| Result | Summary | Novelty Classification | Prior Art Credited |
| :--- | :--- | :--- | :--- |
| **Theorem 1** | Exact `LDL^T` 1-step PEP worst-case frontiers across $\|x_1 - x^*\|^2$, $\|g_1\|^2$, $f(x_1) - f^*$ at $b_{\mathrm{crit}} = \eta L/2$; closed-form coupled post-update 1-step blowup $< \eta^2$ (exact for $\dim(\mathcal{H}) \ge 2$); exact 1D cap $|x_k - x^*| \le \max(D_0, \eta)$ vs. matching multi-D $\Omega(\eta^2 \log \rho_0)$ diagonal-quadratic relay; all-time function-blowup upper bound $\eta^2 L(\ln(\rho_0/2) - 1 + 2/\rho_0)$; exact $\Theta(\rho_0^2)$ pre-update vs. post-update separation in 2 steps in 1D. | `PARTIAL_OVERLAP` (classical fixed-step contraction, qualitative descent at $b > \eta L/2$, and $O(\eta^2 \log(C^2/b_0^2))$ upper bound); novel coupled $\dim \ge 2$ PEP frontier, 1D-vs-multi-D separation & matching lower bound, smooth function-blowup bound, and pre-vs-post separation. | Polyak (1987); Taylor–Hendrickx–Glineur (2017); Xie–Wu–Ward (*AISTATS* 2020, Lemmas `descent` & `boundset`). |
| **Theorem 2** | Universal convexity lower bound $b_\infty \ge b_0 + \frac{f(x_0) - f^*}{2\eta}$; exact rational quadratic-potential upper bound $\frac{(b_\infty - c)_+^2}{b_\infty} \le S_{\mathrm{ub}}$ (extending the logarithm-free regime from $b_0 \ge \eta L$ down to $b_0 \ge \eta L/2$ and tightening the large-$\Delta_0$ leading factor $2\times$ vs. deterministic Liu et al. App. A.1); universal strict top-eigenmode lower bound $b_\infty > \eta L/2$ on quadratics; under-damped / optimal / over-damped frozen-class asymptotic phase diagram around $b_{\mathrm{opt}} = \frac{\eta(L+\mu)}{2}$ with far-initialization class penalty $\kappa_{\mathrm{eff}} \ge \frac{b_0}{\eta\mu} + \frac{f(x_0) - f^*}{2\eta^2\mu}$. | `PARTIAL_OVERLAP` (finiteness, prior upper bounds on $b_\infty$, and classical minimax multiplier); novel universal convexity lower bound, rational quadratic potential & crossing cancellation, strict top-eigenmode bound, and phase diagram. | Xie–Wu–Ward (2020, Lemma `bmax`); Traoré–Pauwels (*ORL* 2021); Liu–Nguyen–Ene–Nguyen (*ICLR* 2023, App. A.1). |
| **Theorem 3** | Exact `LDL^T` 1-step progress inequality for $b_0 > \eta L/2$; explicit **last-iterate** $O(1/T)$ rate directly for unmodified post-update AdaGrad-Norm (strictly $> 3\times$ tighter than Liu et al. *ICLR* 2023 Thm. A.1 for all $D_0/\eta > 0$, recovering the standard $\frac{L D_0^2}{2T}$ GD Lyapunov constant as $\eta/D_0 \to \infty$ at $b_0 = \eta L$); exact rank-1 `LDL^T` simultaneous monotonicity restoration of $(f, \|x - x^*\|^2, \|g\|^2)$ for $b_0 \ge \eta L/2$ vs. multi-step simultaneous strict-increase witnesses for any $M \ge 1$ when $b_0 < \eta L/2$. | `PARTIAL_OVERLAP` ($O(1/T)$ smooth-convex rates and descent-implied safe-regime last-iterate rate); novel `LDL^T` progress & monotonicity certificates, tightened explicit last-iterate constant, and arbitrary-horizon simultaneous non-monotonicity witnesses. | Drori–Teboulle (2014); Ward–Wu–Bottou (2020); Traoré–Pauwels (2021); Liu–Nguyen–Ene–Nguyen (*ICLR* 2023, Thm. A.1); Zamani–Glineur (2023). |
| **Theorem 4** | Axis-aligned anisotropic $\Theta(\kappa)$ speedup of Coordinate AdaGrad over AdaGrad-Norm on $f_{\mathrm{diag}}(x,y) = \frac{L}{2}x^2 + \frac{\mu}{2}y^2$: from identical $(x_0, y_0) = (\eta, \eta)$ and $b_0 = \eta\mu$, for all $\kappa \ge 2$, $\frac{\eta_{\infty,x}}{\eta_{\infty,y}} \in (\frac{2}{3\kappa}, \frac{5}{3\kappa})$, $\|z_k^{\mathrm{coord}}\| \le \sqrt{2}\,\eta(\frac{2}{5})^k$ ($k \ge 0$), while $\|z_k^{\mathrm{norm}}\| > \eta(1 - \frac{1}{\kappa})^k$ ($k \ge 1$), $\rho_\infty^{\mathrm{norm}} \ge \frac{\kappa - 1}{\kappa + 1}$, and $\frac{1 - \rho_\infty^{\mathrm{coord}}}{1 - \rho_\infty^{\mathrm{norm}}} \in (\frac{3}{5}\kappa, \frac{9}{4}\kappa)$. | `PARTIAL_OVERLAP` (anisotropic coordinate advantages in stochastic/online settings and coordinate-AdaGrad distance bounds); novel deterministic limiting-stepsize curvature rescaling and all-$\kappa$, all-$k$ $\Theta(\kappa)$ speedup. | Duchi–Hazan–Singer (2011); Défossez et al. (*TMLR* 2022); Liu–Pan–Zhang (2024); Jiang–Maladkar–Mokhtari (2024). |
| **Theorem 5** | Rotated-basis collapse and exact $\Theta(\kappa)$ reversal in favor of AdaGrad-Norm: (a) $2\times 2$ rotated expression of optimal diagonal scaling $\frac{(\kappa_{\mathrm{eff}}(D)-1)^2}{\kappa_{\mathrm{eff}}(D)} \ge \sin^2(2\theta)\frac{(\kappa-1)^2}{\kappa}$; (b) exact rational transient blowup reversal on $H_{\pi/4}$; (c) exact all-$\kappa \ge 2$ trajectory reversal on Pythagorean-rotated $H_{4/5, 3/5}$ ($\|z_k^{\mathrm{norm}}\| \le \eta(\frac{2}{5})^k$ vs. $\|z_k^{\mathrm{coord}}\| > \frac{\eta}{28}(1 - \frac{1}{\kappa})^{k-1}$ for all $k \ge 1$, giving strict superiority for all $k \ge 12$ and $\Omega(\kappa)$ speedup at tolerance $\varepsilon < \eta/28$); (d) exact 1-step termination vs. symmetry-breaking slow-mode injection witness. | `PARTIAL_OVERLAP` (Part (a) overlaps Forsythe–Straus 1955 optimal diagonal scaling); Parts (b)–(d) adaptive trajectory reversals are novel. | Forsythe & Straus (*Proc. AMS* 1955). |

---

## 2. Theorem 1: Exact 1-Step PEP Frontiers, Overshoot-to-Descent Phase Transition, Dimensional Separation, and Post-Update vs. Pre-Update Blowup Laws

### Theorem 1
Let $0 \le \mu < L < \infty$, $q := \mu / L \in [0, 1)$, $\eta > 0$, $b_0 > 0$, $\rho_0 := \eta L / b_0$, and $c := \eta L / 2$.

**(a) Exact 1-Step PEP Worst-Case Frontiers and Universal Critical Boundary $b_{\mathrm{crit}} = \eta L / 2$.**  
For any single gradient step $x_1 = x_0 - \alpha g_0$ with normalized step size $h := L \alpha > 0$ on any $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$:
1. *(Distance squared, $\mathcal{F}_{\mu, L}$)* Letting $\sigma(h, q) := \max(|1 - qh|, |1 - h|)$,
   $$
   \|x_1 - x^*\|^2 \le \sigma(h, q)^2 \|x_0 - x^*\|^2, \tag{2.1}
   $$
   certified by exact rank-1 `LDL^T` identities using $\mathcal{C}_{\mu, L}(x_0, x^*) \ge 0$, and attained on 1D quadratics $f(x) = \frac{\lambda}{2} x^2$ with $\lambda \in \{\mu, L\}$.
2. *(Gradient norm squared, $\mathcal{F}_{0, L}$)*
   $$
   \|g_1\|^2 \le \max\!\big(1,\; (h - 1)^2\big)\,\|g_0\|^2, \tag{2.2}
   $$
   certified by exact rank-1 `LDL^T` identities using $\mathcal{C}_{0, L}(x_0, x_1) \ge 0$. For $h \ge 2$, equality with $\|g_0\| > 0$ is attained on $f(x) = \frac{L}{2} x^2$; for $0 < h < 2$, equality with $\|g_0\| > 0$ is attained by a 1D Huber function $f_\delta(x)$ (quadratic $\frac{L}{2} x^2$ on $|x| \le \delta$, affine with slope $\pm L\delta$ on $|x| > \delta$) whenever both $x_0$ and $x_1 = x_0 - h\delta$ remain in the affine tail ($x_0 > (1 + h)\delta$).
3. *(Function suboptimality, $\mathcal{F}_{0, L}$)*
   $$
   f(x_1) - f^* \le \max\!\big(1,\; (h - 1)^2\big)\,(f(x_0) - f^*), \tag{2.3}
   $$
   attained with equality on $f(x) = \frac{L}{2} x^2$ for all $h \ge 2$; for $0 < h < 2$ and $f(x_0) - f^* > 0$, (2.14) implies strict decrease $f(x_1) < f(x_0)$ whenever $g_0 \ne 0$, and the ratio $1$ is the exact supremum approached by $f_\lambda(x) = \frac{\lambda}{2} x^2$ as $\lambda \downarrow 0^+$.

Consequently, for both post-update and pre-update AdaGrad-Norm, $b_{\mathrm{crit}} = \frac{\eta L}{2}$ ($\rho_0 = 2$) is the **exact universal critical boundary** separating guaranteed 1-step non-expansion of all three metrics $(\|x_k - x^*\|^2, \|g_k\|^2, f(x_k) - f^*)$ for all initializations ($\rho_0 \le 2$) from the existence of initializations achieving strict 1-step simultaneous blowup of all three metrics ($\rho_0 > 2$; note that for post-update AdaGrad-Norm, a prescribed large-gradient start with $b_1 \ge \eta L/2$ is already non-expansive on step $0$ — with equality possible at $b_1 = \eta L / 2$, where the $L$-quadratic multiplier is $-1$ — whereas any sufficiently small nonzero start on $f(x) = \frac{L}{2}x^2$ satisfies $b_1 < \eta L/2$ and strictly increases all three metrics).

Moreover, for **post-update AdaGrad-Norm** on $\mathcal{F}_{0, L}(\mathcal{H})$ with fixed $D_0 = \|x_0 - x^*\| > 0$ and $s_0 := L D_0 / b_0$, writing $z := b_0 / \sqrt{b_0^2 + \|g_0\|^2} \in [z_{\min}, 1]$ where $z_{\min} := (1 + s_0^2)^{-1/2}$, the coupled 1-step distance-squared upper bound holds in every real Hilbert space $\mathcal{H}$ and is an **exact equality whenever $\dim(\mathcal{H}) \ge 2$**:
$$
\sup_{f \in \mathcal{F}_{0, L}(\mathcal{H}),\, \|x_0 - x^*\| = D_0} \big(\|x_1 - x^*\|^2 - D_0^2\big) = \eta^2 \max_{z \in [z_{\min}, 1]} (1 - z^2)\!\left(1 - \frac{2}{\rho_0 z}\right) < \eta^2 \qquad (\dim(\mathcal{H}) \ge 2,\; \rho_0 > 2), \tag{2.4}
$$
with every point $z \in [z_{\min}, 1]$ attained exactly on the 2D quadratic $f(x, y) = \frac{L}{2} x^2 \in \mathcal{F}_{0, L}(\mathbb{R}^2)$ (extended constantly to orthogonal coordinates when $\dim(\mathcal{H}) > 2$). Likewise, for $0 < \mu < L$, the upper bound $D_0^2[1 + t^2 h_0(t)(h_0(t) - \frac{2}{1+q}) - \frac{2q}{1+q} h_0(t)]$ is attained for every interior $t = \|g_0\|/(L D_0) \in [q, 1]$ whenever $\dim(\mathcal{H}) \ge 2$ on $f(x, y) = \frac{L}{2}x^2 + \frac{\mu}{2}y^2$ (extended by $\frac{\mu}{2}\|w\|^2$ on $\mathcal{H}_\perp$). *(In fixed dimension $d = 1$, convexity forces the step toward $x^*$ and (2.5) implies $\|x_1 - x^*\|^2 - D_0^2 \le 0$ whenever $D_0 \ge \eta$, so (2.4) is strictly an upper bound in $d = 1$.)*

**(b) Exact 1D vs. Multi-Dimensional Blowup Phase Separation for Post-Update AdaGrad-Norm.**
1. *(1D Universal Cap — Zero $\rho_0$-Dependence)* For **every** $f \in \mathcal{F}_{0, L}(\mathbb{R})$, every $\eta > 0$, every $b_0 > 0$, and every $k \ge 0$, post-update AdaGrad-Norm satisfies
   $$
   |x_k - x^*| \le \max\!\big(|x_0 - x^*|,\; \eta\big). \tag{2.5}
   $$
   In particular, $f(x_k) - f^* \le \frac{L}{2}\max(D_0^2, \eta^2)$ for all $k \ge 0$ in 1D, independent of $\rho_0$.
2. *(Multi-D Sharp $\Theta(\eta^2 \log \rho_0)$ Blowup and Matching Lower Bound)* In arbitrary Hilbert space $\mathcal{H}$, post-update AdaGrad-Norm satisfies for all $k \ge 0$ (sharpening Xie–Wu–Ward 2020, Lemma `boundset`, from $C = \eta L$ to $C = \eta L/2$):
   $$
   \|x_k - x^*\|^2 \le D_0^2 + 2\eta^2 \ln_+(\rho_0 / 2), \qquad \ln_+(u) := \max(0, \ln u). \tag{2.6}
   $$
   Conversely, for every integer $K \ge 1$ and every $\eta > 0$, there exist $b_0 = \eta / 100$, a diagonal quadratic $f_K(x) = \frac{1}{2}\sum_{j=0}^{K-1} \lambda_j x_j^2 \in \mathcal{F}_{0, L}(\mathbb{R}^K)$ (and $\in \mathcal{F}_{\lambda_0, L}(\mathbb{R}^K)$ for all $K \ge 2$) with $\lambda_j = 10 \cdot 100^j$ (so $L = 10 \cdot 100^{K-1}$ and $\rho_0 = \eta L / b_0 = 10 \cdot 100^K$), and an initial point $x_0 \in \mathbb{R}^K$ with $\|x_0\|^2 < \frac{1}{98}\eta^2$ such that after exactly $K$ steps of post-update AdaGrad-Norm:
   $$
   \|x_K\|^2 \ge \frac{9}{16} K \eta^2 = \frac{9}{32 \ln 10}\,\eta^2 \ln\!\left(\frac{\rho_0}{10}\right). \tag{2.7}
   $$

**(c) All-Time Function-Value Blowup Upper Bound for Post-Update AdaGrad-Norm.**  
For every $f \in \mathcal{F}_{0, L}(\mathcal{H})$, every $\eta > 0$, every $b_0 > 0$, and every $T \ge 0$, post-update AdaGrad-Norm satisfies
$$
f(x_T) - f^* \le \big(f(x_0) - f^*\big) + \eta^2 L \cdot \Phi\!\left(\frac{\rho_0}{2}\right), \qquad \Phi(u) := \begin{cases} 0, & 0 < u \le 1, \\ \ln u - 1 + \frac{1}{u}, & u > 1. \end{cases} \tag{2.8}
$$
In particular, this upper-bound overshoot excess vanishes identically for $\rho_0 \le 2$ and to second order ($\sim \frac{1}{2}(\frac{\rho_0 - 2}{2})^2$) as $\rho_0 \downarrow 2$ (for $\rho_0 > 2$, (2.8) is a strict upper bound rather than an attained envelope).

**(d) Exact Post-Update vs. Pre-Update Blowup Separation.**  
For every $L > 0$, $\eta > 0$, and $b_0 > 0$ with $\rho_0 = \eta L / b_0 > 2$, on the 1D quadratic $f(x) = \frac{L}{2} x^2 \in \mathcal{F}_{0, L}(\mathbb{R})$:
1. *(1-step separation)* From any $x_0 \ne 0$, pre-update AdaGrad-Norm achieves $\|x_1\|^2 = (\rho_0 - 1)^2 \|x_0\|^2$ and $f(x_1) - f^* = (\rho_0 - 1)^2 (f(x_0) - f^*)$ (unbounded $\Theta(\rho_0^2)$ blowup in one step), whereas post-update AdaGrad-Norm satisfies $\|x_1\|^2 \le \max(\|x_0\|^2, \eta^2)$.
2. *(2-step absolute-scale separation from tiny $D_0$)* Choosing the exact Pythagorean initialization $x_0 := \frac{3 b_0}{4 L} = \frac{3\eta}{4\rho_0}$ (rational whenever $b_0 / L \in \mathbb{Q}$, with exact rational normalized multiplier $\frac{3}{4}$), pre-update AdaGrad-Norm produces $\tilde{b}_1 = \frac{5}{4} b_0$ and
   $$
   x_1 = -\frac{3(\rho_0 - 1)}{4\rho_0}\eta, \qquad x_2 = \frac{3(\rho_0 - 1)(4\rho_0 - 5)}{20\rho_0}\eta, \tag{2.9}
   $$
   giving $\|x_2\|^2 = \frac{9(\rho_0 - 1)^2(4\rho_0 - 5)^2}{400\rho_0^2}\eta^2 = \Theta(\rho_0^2 \eta^2)$ and $f(x_2) - f^* = \Theta(\rho_0^2 \eta^2 L)$ (a ratio $\|x_2\|^2 / \|x_0\|^2 = \frac{(\rho_0 - 1)^2(4\rho_0 - 5)^2}{25} = \Theta(\rho_0^4)$), whereas from the identical $x_0$ post-update AdaGrad-Norm obeys $\|x_k\|^2 \le \eta^2$ and $f(x_k) - f^* \le \frac{1}{2}\eta^2 L$ for all $k \ge 0$ (and $\le D_0^2 + O(\eta^2 \log \rho_0)$ in any dimension).

---

### Proof of Theorem 1

#### Proof of Part (a)
Set $r_0 := x_0 - x^*$, $g_0 := \nabla f(x_0)$, $\alpha = h / L$, and $x_1 - x^* = r_0 - (h/L) g_0$.

*1. Distance squared (2.1).* By (1.1) at $(x_0, x^*)$,
$$
\mathcal{C}_{\mu, L}(x_0, x^*) = L(1 + q)\langle g_0, r_0 \rangle - q L^2 \|r_0\|^2 - \|g_0\|^2 \ge 0.
$$
We verify two exact rank-1 `LDL^T` algebraic identities in the Gram variables $(L r_0, g_0)$:
- **Regime $h \ge \frac{2}{1+q}$** ($\sigma(h, q) = h - 1$): Set $\lambda_A := \frac{2h(h-1)}{1-q} \ge 0$ (noting $h \ge \frac{2}{1+q} > 1$ since $q < 1$). Direct expansion yields
  $$
  L^2\big((h-1)^2 \|r_0\|^2 - \|r_0 - \tfrac{h}{L} g_0\|^2\big) - \lambda_A \mathcal{C}_{\mu, L}(x_0, x^*) = \frac{h\big((1+q)h - 2\big)}{1 - q}\,\|L r_0 - g_0\|^2 \ge 0. \tag{2.10}
  $$
  Indeed, checking the three Gram coefficients of $(L r_0, g_0)$:
  - $\|L r_0\|^2$: $(h-1)^2 - 1 + \frac{2q h(h-1)}{1-q} = h(h-2) + \frac{2q h(h-1)}{1-q} = \frac{h((1+q)h - 2)}{1-q}$;
  - $\langle L r_0, g_0 \rangle$: $2h - \frac{2h(h-1)(1+q)}{1-q} = -\frac{2h((1+q)h - 2)}{1-q}$;
  - $\|g_0\|^2$: $-h^2 + \frac{2h(h-1)}{1-q} = \frac{h((1+q)h - 2)}{1-q}$.
- **Regime $0 < h \le \frac{2}{1+q}$** ($\sigma(h, q) = 1 - qh$): Set $\lambda_B := \frac{2h(1 - qh)}{1-q} \ge 0$ (since $qh \le \frac{2q}{1+q} < 1$). Direct expansion yields
  $$
  L^2\big((1 - qh)^2 \|r_0\|^2 - \|r_0 - \tfrac{h}{L} g_0\|^2\big) - \lambda_B \mathcal{C}_{\mu, L}(x_0, x^*) = \frac{h\big(2 - (1+q)h\big)}{1 - q}\,\|q L r_0 - g_0\|^2 \ge 0. \tag{2.11}
  $$
  Checking the three Gram coefficients:
  - $\|L r_0\|^2$: $(1 - qh)^2 - 1 + \frac{2q h(1 - qh)}{1 - q} = q^2 h \frac{2 - (1+q)h}{1 - q}$;
  - $\langle L r_0, g_0 \rangle$: $2h - \frac{2h(1 - qh)(1+q)}{1 - q} = -2 q h \frac{2 - (1+q)h}{1 - q}$;
  - $\|g_0\|^2$: $-h^2 + \frac{2h(1 - qh)}{1 - q} = h \frac{2 - (1+q)h}{1 - q}$.
Both bounds are attained on $f(x) = \frac{L}{2}x^2$ (for $h \ge \frac{2}{1+q}$) and $f(x) = \frac{\mu}{2}x^2$ (for $h \le \frac{2}{1+q}$).

*2. Gradient norm squared (2.2).* By (1.1) with $\mu = 0$ at $(x_0, x_1)$ and $x_1 - x_0 = -(h/L) g_0$,
$$
\mathcal{C}_0(x_0, x_1) := -h\langle g_1 - g_0, g_0 \rangle - \|g_1 - g_0\|^2 \ge 0.
$$
- For $0 < h \le 2$: direct expansion confirms the exact rank-1 identity
  $$
  \|g_0\|^2 - \|g_1\|^2 = \frac{2}{h}\,\mathcal{C}_0(x_0, x_1) + \left(\frac{2}{h} - 1\right)\|g_1 - g_0\|^2 \ge 0. \tag{2.12}
  $$
- For $h > 2$: direct expansion confirms the exact rank-1 identity
  $$
  (h - 1)^2 \|g_0\|^2 - \|g_1\|^2 = \frac{2(h - 1)}{h}\,\mathcal{C}_0(x_0, x_1) + \frac{h - 2}{h}\,\|(h - 1) g_0 + g_1\|^2 \ge 0. \tag{2.13}
  $$
Indeed, in (2.13) the coefficient of $\|g_1\|^2$ is $-\frac{2(h-1)}{h} + \frac{h-2}{h} = -1$; the coefficient of $\langle g_1, g_0 \rangle$ is $\frac{2(h-1)}{h}(-h + 2 + h - 2) = 0$; and the coefficient of $\|g_0\|^2$ is $\frac{h-1}{h}(2h - 2 + (h-2)(h-1)) = (h - 1)^2$. Equality holds on $f(x) = \frac{L}{2} x^2$ where $g_1 = -(h - 1) g_0$.

*3. Function suboptimality (2.3).* By $L$-smoothness,
$$
f(x_1) - f(x_0) \le \langle g_0, x_1 - x_0 \rangle + \frac{L}{2}\|x_1 - x_0\|^2 = \frac{h(h - 2)}{2L}\|g_0\|^2. \tag{2.14}
$$
For $0 < h \le 2$, the right-hand side is $\le 0$, giving $f(x_1) - f^* \le f(x_0) - f^*$. For $h > 2$, combining (2.14) with the smooth-convex interpolation bound $\frac{1}{2L}\|g_0\|^2 \le f(x_0) - f^*$ (from (1.2) at $(x^*, x_0)$) yields
$$
f(x_1) - f^* \le (f(x_0) - f^*) + h(h - 2)(f(x_0) - f^*) = (h - 1)^2(f(x_0) - f^*),
$$
with equality on $f(x) = \frac{L}{2} x^2$.

*4. Coupled post-update 1-step frontier (2.4).* For fixed $D_0 = \|r_0\| > 0$ and $t := \|g_0\|/(L D_0) \in [q, 1]$, we have $h_0(t) = \frac{\eta L}{\sqrt{b_0^2 + t^2 L^2 D_0^2}} = \frac{\rho_0}{\sqrt{1 + s_0^2 t^2}}$. Substituting the co-coercivity bound $\langle g_0, r_0 \rangle \ge \frac{q + t^2}{1 + q} L D_0^2$ into $\|x_1 - x^*\|^2 = D_0^2 - \frac{2 h_0(t)}{L}\langle g_0, r_0 \rangle + \frac{h_0(t)^2}{L^2}\|g_0\|^2$ gives
$$
\|x_1 - x^*\|^2 \le D_0^2\!\left[1 + t^2 h_0(t)\!\left(h_0(t) - \frac{2}{1 + q}\right) - \frac{2q}{1 + q} h_0(t)\right]. \tag{2.15}
$$
Equality in $\langle g_0, r_0 \rangle = \frac{q + t^2}{1 + q} L D_0^2$ is attained for every $t \in [q, 1]$ by $f(x, y) = \frac{L}{2} x^2 + \frac{\mu}{2} y^2 \in \mathcal{F}_{\mu, L}(\mathbb{R}^2)$ at $(x_0, y_0) = \left(\sqrt{\frac{t^2 - q^2}{1 - q^2}} D_0,\, \sqrt{\frac{1 - t^2}{1 - q^2}} D_0\right)$ (and for $q = 0$, by $f(x, y) = \frac{L}{2} x^2$ at $(t D_0, \sqrt{1 - t^2} D_0)$ with minimizer $x^* = (0, 0)$). When $q = 0$, substituting $z := (1 + s_0^2 t^2)^{-1/2} \in [z_{\min}, 1]$ gives $t^2 = \frac{1 - z^2}{s_0^2 z^2}$, $h_0 = \rho_0 z$, and $\frac{\rho_0^2}{s_0^2} = \frac{\eta^2}{D_0^2}$, so (2.15) becomes
$$
\|x_1 - x^*\|^2 - D_0^2 \le D_0^2 \cdot \frac{1 - z^2}{s_0^2 z^2} \cdot \rho_0 z (\rho_0 z - 2) = \eta^2 (1 - z^2)\!\left(1 - \frac{2}{\rho_0 z}\right) < \eta^2.
$$
For $\rho_0 \le 2$, $1 - \frac{2}{\rho_0 z} \le 0$ for all $z \in (0, 1]$, so $\|x_1 - x^*\|^2 \le D_0^2$; for $\rho_0 > 2$, choosing $z \in (\max(z_{\min}, 2/\rho_0), 1)$ yields strict blowup $> 0$, bounded strictly below $\eta^2$ uniformly over all $b_0, L, D_0 > 0$.

#### Proof of Part (b)
*1. 1D universal cap (2.5).* Translate so $x^* = 0$. By convexity of $f \in \mathcal{F}_{0, L}(\mathbb{R})$, $x_k g_k \ge 0$ for every $k \ge 0$. Let $s_k := \frac{\eta |g_k|}{\sqrt{b_k^2 + g_k^2}} \in [0, \eta)$. Then $x_{k+1} = x_k - \operatorname{sgn}(g_k)\, s_k$:
- If $s_k \le |x_k|$, then $|x_{k+1}| = |x_k| - s_k \le |x_k|$.
- If $s_k > |x_k|$, then $x_{k+1}$ flips sign and $|x_{k+1}| = s_k - |x_k| < \eta - |x_k| \le \eta$.

In both cases $|x_{k+1}| \le \max(|x_k|, \eta)$. Induction on $k$ yields $|x_k| \le \max(|x_0|, \eta)$ for all $k \ge 0$, and $L$-smoothness gives $f(x_k) - f^* \le \frac{L}{2}\max(D_0^2, \eta^2)$.

*2. Multi-D upper bound (2.6).* For any $f \in \mathcal{F}_{0, L}(\mathcal{H})$, co-coercivity $\langle g_k, r_k \rangle \ge \frac{1}{L}\|g_k\|^2$ gives
$$
\|r_{k+1}\|^2 - \|r_k\|^2 \le \frac{\eta^2 \|g_k\|^2}{b_{k+1}^2} - \frac{2\eta}{L}\frac{\|g_k\|^2}{b_{k+1}} = \frac{\eta^2 (b_{k+1}^2 - b_k^2)}{b_{k+1}^2}\left(1 - \frac{b_{k+1}}{c}\right). \tag{2.16}
$$
For every step with $b_{k+1} \ge c$, the right-hand side is $\le 0$. Let $\tau := \inf\{k \ge 1 : b_k \ge c\}$ (with $\tau = \infty$ if $b_k < c$ for all $k$).
- If $b_0 \ge c$ ($\rho_0 \le 2$), then $b_{k+1} \ge c$ for all $k \ge 0$, so $\|r_m\|^2 \le D_0^2$ for all $m \ge 0$.
- If $b_0 < c$ ($\rho_0 > 2$), fix any finite index $m \ge 0$ and set the finite index $m' := \min(m, \tau - 1)$ (so $m' = m$ if $\tau = \infty$ or $m \le \tau - 1$, and $m' = \tau - 1$ if $\tau < \infty$ and $m \ge \tau$; in every case $m' < \infty$ and $b_{m'} < c$). Using $1 - u^2 \le 2\ln(1/u)$ for $u = b_k / b_{k+1} \in (0, 1]$ (since $h(u) = -2\ln u - (1 - u^2)$ satisfies $h(1) = 0$ and $h'(u) = \frac{2(u^2 - 1)}{u} \le 0$), summing (2.16) over $0 \le k \le m' - 1$ gives
  $$
  \|r_{m'}\|^2 - D_0^2 \le \eta^2 \sum_{k=0}^{m' - 1} \frac{b_{k+1}^2 - b_k^2}{b_{k+1}^2} \le 2\eta^2 \sum_{k=0}^{m' - 1} \ln\frac{b_{k+1}}{b_k} = 2\eta^2 \ln\frac{b_{m'}}{b_0} < 2\eta^2 \ln\frac{\rho_0}{2}.
  $$
  If $m > m'$ (which occurs only when $\tau < \infty$ and $m \ge \tau$), every step $k \ge \tau - 1$ has $b_{k+1} \ge c$ and hence $\|r_{k+1}\|^2 \le \|r_k\|^2$, so $\|r_m\|^2 \le \|r_{\tau - 1}\|^2 = \|r_{m'}\|^2$. Note that no extra $+\eta^2$ crossing-step term is incurred because $b_\tau \ge c$ already renders step $\tau - 1$ non-expansive. This proves (2.6).

*3. Matching $\Omega(\eta^2 \log \rho_0)$ lower bound (2.7) via the $K$-Step Sequential-Freeze Diagonal Quadratic Relay.*  
By scale invariance of post-update AdaGrad-Norm under $(x, \eta, b_0) \mapsto (\eta x, \eta, \eta b_0)$, set $\eta = 1$ without loss of generality. Fix any integer $K \ge 1$, set $M := 100$, $b_0 := M^{-1} = 1/100$, and define
$$
\lambda_j := 10 M^j \quad (j = 0, 1, \dots, K - 1), \qquad f_K(x) := \frac{1}{2}\sum_{j=0}^{K-1} \lambda_j x_j^2 \in \mathcal{F}_{0, L}(\mathbb{R}^K),
$$
where $L = \lambda_{K-1} = 10 M^{K-1}$ and $\rho_0 = \eta L / b_0 = 10 M^K$. Consider the compact convex hypercube
$$
\mathcal{B} := \prod_{t=0}^{K-1} \left[M^t,\; \frac{21}{20} M^t\right] \subset (0, \infty)^K.
$$
For any vector $\hat{b} = (\hat{b}_1, \dots, \hat{b}_K) \in \mathcal{B}$ and any indices $t \in \{0, \dots, K\}$ and $j \in \{0, \dots, K-1\}$, define the auxiliary trajectory $\hat{x}(\hat{b})$ explicitly by
$$
\hat{x}_{t, j}(\hat{b}) := \begin{cases}
\displaystyle \frac{1}{10} \prod_{r=t}^{j-1} \left(1 - \frac{\lambda_j}{\hat{b}_{r+1}}\right)^{-1}, & 0 \le t \le j, \\[10pt]
\displaystyle \frac{1}{10} \prod_{r=j}^{t-1} \left(1 - \frac{\lambda_j}{\hat{b}_{r+1}}\right), & j \le t \le K.
\end{cases} \tag{2.17}
$$
For every $r < j$, since $\hat{b}_{r+1} \le \frac{21}{20} M^r$ and $j - r \ge 1$, we have
$$
\frac{\lambda_j}{\hat{b}_{r+1}} \ge \frac{10 M^j}{\frac{21}{20} M^r} = \frac{200}{21} M^{j - r} \ge \frac{20000}{21} > 901 \implies \left|1 - \frac{\lambda_j}{\hat{b}_{r+1}}\right| = \frac{\lambda_j}{\hat{b}_{r+1}} - 1 \ge 9 M^{j - r} > 0, \tag{2.18}
$$
so every denominator in (2.17) is strictly nonzero and $\hat{x}(\hat{b})$ depends continuously on $\hat{b} \in \mathcal{B}$, satisfying the exact recurrence $\hat{x}_{t+1, j} = (1 - \lambda_j / \hat{b}_{t+1}) \hat{x}_{t, j}$ for all $t = 0, \dots, K-1$. Define the continuous map $\Psi : \mathcal{B} \to (0, \infty)^K$ by
$$
\big(\Psi(\hat{b})\big)_{t+1} := \sqrt{b_0^2 + \sum_{s=0}^{t} \sum_{j=0}^{K-1} \lambda_j^2 \hat{x}_{s, j}(\hat{b})^2} \qquad (t = 0, \dots, K - 1).
$$
We verify $\Psi(\mathcal{B}) \subseteq \mathcal{B}$:
- *Lower bound:* At $s = t$ and $j = t$, $\hat{x}_{t, t} = \frac{1}{10}$, so $\lambda_t^2 \hat{x}_{t, t}^2 = (10 M^t)^2 / 100 = M^{2t}$. Hence $(\Psi(\hat{b}))_{t+1} \ge M^t$.
- *Upper bound:* Fix $s \in \{0, \dots, t\}$ and split $\sum_{j=0}^{K-1} \lambda_j^2 \hat{x}_{s, j}^2$ into three parts:
  1. $j = s$: $\lambda_s^2 \hat{x}_{s, s}^2 = M^{2s}$.
  2. $j > s$: write $j = s + m$ ($m \ge 1$). By (2.18), $|\hat{x}_{s, s+m}| \le \frac{1}{10} \prod_{r=s}^{s+m-1} (9 M^{s+m-r})^{-1} = \frac{1}{10} 9^{-m} M^{-m(m+1)/2}$, so
     $$
     \lambda_{s+m} |\hat{x}_{s, s+m}| \le M^{s + m - m(m+1)/2} 9^{-m} = M^{s - m(m-1)/2} 9^{-m} \le 9^{-m} M^s.
     $$
     Hence $\sum_{j > s} \lambda_j^2 \hat{x}_{s, j}^2 \le M^{2s} \sum_{m=1}^\infty 81^{-m} = \frac{1}{80} M^{2s}$.
  3. $j < s$: at $r = j$, $\hat{b}_{j+1} \ge M^j$ implies $|\hat{x}_{j+1, j}| = \frac{1}{10}\left(\frac{10 M^j}{\hat{b}_{j+1}} - 1\right) \le \frac{9}{10}$; for every $r > j$, $0 < \frac{\lambda_j}{\hat{b}_{r+1}} \le \frac{10 M^j}{M^r} \le \frac{1}{10} < 1$, so $|\hat{x}_{s, j}| \le \frac{9}{10}$. Hence
     $$
     \sum_{j < s} \lambda_j^2 \hat{x}_{s, j}^2 \le \frac{81}{100} \sum_{j=0}^{s-1} 100 M^{2j} = 81 \frac{M^{2s} - 1}{M^2 - 1} \le \frac{81}{9999} M^{2s} < \frac{1}{120} M^{2s}.
     $$
  Combining the three parts gives $\sum_{j=0}^{K-1} \lambda_j^2 \hat{x}_{s, j}^2 \le \left(1 + \frac{1}{80} + \frac{1}{120}\right) M^{2s} = \frac{49}{48} M^{2s}$. Summing over $s = 0, \dots, t$ and adding $b_0^2 = M^{-2} \le M^{-2} M^{2t}$ gives
  $$
  \big(\Psi(\hat{b})\big)_{t+1}^2 \le M^{2t}\left(\frac{1}{10000} + \frac{49}{48}\cdot\frac{10000}{9999}\right) < \frac{11}{10} M^{2t} < \frac{441}{400} M^{2t} = \left(\frac{21}{20} M^t\right)^2.
  $$
Thus $\Psi(\mathcal{B}) \subseteq \mathcal{B}$. By Brouwer's fixed-point theorem, there exists $\hat{b}^* \in \mathcal{B}$ with $\Psi(\hat{b}^*) = \hat{b}^*$. Setting $x_0 := \hat{x}_0(\hat{b}^*)$, the trajectory generated by $K$ steps of post-update AdaGrad-Norm on $f_K$ equals $x_t = \hat{x}_t(\hat{b}^*)$ with accumulators $b_t = \hat{b}^*_t$ for all $1 \le t \le K$. Finally:
- By (2.18), $|x_{0, j}| \le \frac{1}{10} \cdot 9^{-j}$ for $j \ge 1$ and $x_{0, 0} = \frac{1}{10}$, so
  $$
  \|x_0\|^2 \le \frac{1}{100}\sum_{j=0}^\infty 81^{-j} = \frac{81}{8000} < \frac{1}{98}.
  $$
- For every $j \in \{0, \dots, K-1\}$, since $\hat{b}^*_{j+1} \le \frac{21}{20} M^j$, we have $|\hat{x}_{j+1, j}| = \frac{1}{10}\left(\frac{10 M^j}{\hat{b}^*_{j+1}} - 1\right) \ge \frac{1}{10}\left(\frac{200}{21} - 1\right) = \frac{179}{210}$. For every subsequent step $r = j+1, \dots, K-1$, $0 < \frac{\lambda_j}{\hat{b}^*_{r+1}} \le 10 M^{-(r-j)}$, so by Bernoulli's inequality $\prod_{m=1}^{K-1-j}(1 - 10 M^{-m}) \ge 1 - \sum_{m=1}^\infty 10 M^{-m} = 1 - \frac{10}{99} = \frac{89}{99}$. Therefore
  $$
  |x_{K, j}| \ge \frac{179}{210} \cdot \frac{89}{99} = \frac{15931}{20790} > \frac{3}{4} \implies \|x_K\|^2 = \sum_{j=0}^{K-1} x_{K, j}^2 \ge \frac{9}{16} K.
  $$
Rescaling by $\eta > 0$ and substituting $K = \frac{\ln(\rho_0/10)}{2\ln 10}$ yields (2.7).

#### Proof of Part (c)
We first establish an elementary exact differential inequality: for all $0 < a \le b \le 2c$,
$$
\frac{b^2 - a^2}{b}\left(\frac{c}{b} - 1\right) \le 2c \ln\frac{b}{a} - 2(b - a). \tag{2.19}
$$
Indeed, fixing $a > 0$ and defining $G(b) := 2c \ln(b/a) - 2(b - a) - \frac{(b^2 - a^2)(c - b)}{b^2}$, we have $G(a) = 0$ and
$$
G'(b) = \frac{2c}{b} - 1 - \frac{2c a^2}{b^3} + \frac{a^2}{b^2} = \frac{(b^2 - a^2)(2c - b)}{b^3} \ge 0 \qquad \forall b \in [a, 2c],
$$
proving (2.19). Now for post-update AdaGrad-Norm on $f \in \mathcal{F}_{0, L}(\mathcal{H})$, $L$-smoothness (2.14) gives
$$
f(x_{k+1}) - f(x_k) \le \eta\left(\frac{c}{b_{k+1}} - 1\right)\frac{b_{k+1}^2 - b_k^2}{b_{k+1}}. \tag{2.20}
$$
If $b_0 \ge c$, the right-hand side is $\le 0$ for all $k$, giving $f(x_T) \le f(x_0)$. If $b_0 < c$, let $\tau := \inf\{k \ge 1 : b_k \ge c\}$ (with $\tau = \infty$ if $b_k < c$ for all $k$). Every step $k \ge \tau - 1$ has $b_{k+1} \ge c$ and hence $f(x_{k+1}) \le f(x_k)$. Thus for any $T \ge 0$, letting $m := \min(T, \tau - 1)$ (so $b_m < c$ if $m \ge 1$), summing (2.20) over $0 \le k \le m - 1$ and applying (2.19) yields
$$
f(x_T) - f(x_0) \le f(x_m) - f(x_0) \le \eta\left[2c \ln\frac{b_m}{b_0} - 2(b_m - b_0)\right].
$$
Since $\psi(b) := 2c \ln(b/b_0) - 2(b - b_0)$ satisfies $\psi'(b) = 2\left(\frac{c}{b} - 1\right) \ge 0$ on $(0, c]$, we have $\psi(b_m) \le \psi(c) = 2c \ln(c/b_0) - 2(c - b_0) = \eta L (\ln(\rho_0/2) - 1 + 2/\rho_0)$, proving (2.8).

#### Proof of Part (d)
On $f(x) = \frac{L}{2} x^2$ with $\rho_0 = \eta L / b_0 > 2$, pre-update step 0 gives $x_1 = (1 - \rho_0) x_0$, proving (1). Setting $x_0 = \frac{3 b_0}{4 L} = \frac{3\eta}{4\rho_0}$ gives $g_0 = \frac{3}{4} b_0$, hence $\tilde{b}_1 = \sqrt{b_0^2 + \frac{9}{16} b_0^2} = \frac{5}{4} b_0$, $x_1 = (1 - \rho_0) x_0 = -\frac{3(\rho_0 - 1)}{4\rho_0}\eta$, $g_1 = L x_1$, and
$$
x_2 = \left(1 - \frac{\eta L}{\tilde{b}_1}\right) x_1 = \left(1 - \frac{4}{5}\rho_0\right) x_1 = \frac{3(\rho_0 - 1)(4\rho_0 - 5)}{20\rho_0}\eta,
$$
proving (2.9) and the $\Theta(\rho_0^2)$ separation against (2.5). $\square$

---

## 3. Theorem 2: Exact Limiting-Accumulator $b_\infty$ Two-Sided Sandwich, Top-Eigenmode Lower Bound, and Asymptotic Contraction Phase Diagram on $\mathcal{F}_{\mu, L}$

### Theorem 2
Consider post-update AdaGrad-Norm (1.3) with $\eta > 0$, $b_0 > 0$, $c := \eta L / 2$, and $\rho_0 := \eta L / b_0$.

**(a) Universal Convexity Lower Bound on $b_\infty$.**  
For every $f \in \mathcal{F}_{0, L}(\mathcal{H})$ (where $\lim_{k \to \infty} f(x_k) = f^*$ holds in arbitrary real Hilbert spaces directly from (2.6) and Part (b) below; cf. Traoré & Pauwels 2021 for iterate convergence in $\mathbb{R}^n$),
$$
b_\infty \ge b_0 + \frac{f(x_0) - f^*}{2\eta}. \tag{3.1}
$$

**(b) Exact Rational Quadratic-Potential Upper Bound on $b_\infty$.**  
Define the overshoot-adjusted potential budget
$$
S_{\mathrm{ub}} := \begin{cases}
\displaystyle \frac{(b_0 - c)^2}{b_0} + \frac{f(x_0) - f^*}{\eta}, & b_0 \ge c, \\[10pt]
\displaystyle \frac{f(x_0) - f^*}{\eta} + 2c \ln\!\left(\frac{c}{b_0}\right) - 2(c - b_0), & 0 < b_0 < c.
\end{cases} \tag{3.2}
$$
Then for **every** $f \in \mathcal{F}_{0, L}(\mathcal{H})$,
$$
\frac{(b_\infty - c)_+^2}{b_\infty} \le S_{\mathrm{ub}}, \qquad \text{equivalently} \qquad b_\infty \le b_{\mathrm{ub}} := c + \frac{S_{\mathrm{ub}}}{2} + \sqrt{c S_{\mathrm{ub}} + \frac{S_{\mathrm{ub}}^2}{4}} \le 2c + S_{\mathrm{ub}}. \tag{3.3}
$$
In particular:
- For all $b_0 \ge c = \frac{\eta L}{2}$, (3.3) is **logarithm-free** (extending the $b_0 \ge \eta L$ logarithm-free range of Liu et al., *ICLR* 2023, Appendix A.1 down to $b_0 \ge \frac{\eta L}{2}$), satisfies $b_{\mathrm{ub}} = b_0$ identically at $x_0 = x^*$, and obeys $b_\infty \le b_0 + \frac{\eta^2 L^2}{4 b_0} + \frac{f(x_0) - f^*}{\eta}$ (halving the $2\Delta_0/\eta$ leading slope of Liu et al. Appendix A.1).
- At $b_0 = \eta L = 2c$, letting $\delta := (f(x_0) - f^*)/\eta \ge 0$, the radical $b_{\mathrm{ub}}$ obeys the exact piecewise-linear envelope
  $$
  b_\infty \le b_{\mathrm{ub}} \le \min\!\left(\eta L + \frac{4}{3}\frac{f(x_0) - f^*}{\eta},\;\; \frac{5}{4}\eta L + \frac{f(x_0) - f^*}{\eta}\right). \tag{3.4}
  $$
- Combined with (3.1), for any fixed $\eta, L, b_0 > 0$, as the initial suboptimality $\Delta_0 = f(x_0) - f^* \to \infty$ (specifically $\Delta_0 \gg \eta(b_0 + 2c + 2c\ln_+(c/b_0))$), the ratio $b_{\mathrm{ub}} / b_{\mathrm{lb}}$ approaches $2$ asymptotically.

**(c) Universal Strict Top-Eigenmode Lower Bound on Quadratics.**  
Let $f(x) = \frac{1}{2}(x - x^*)^\top H (x - x^*)$ with $H = H^\top \succeq 0$ and $\lambda_{\max}(H) = L > 0$, and let $P_{E_L}$ be the orthogonal projection onto the top eigenspace $E_L := \ker(H - L I)$. Whenever $P_{E_L}(x_0 - x^*) \ne 0$, for **every** $\eta > 0$ and **every** $b_0 > 0$:
$$
b_\infty > \frac{\eta L}{2} \quad (\text{strict inequality}), \qquad \text{equivalently} \qquad \eta_\infty := \frac{\eta}{b_\infty} < \frac{2}{L}. \tag{3.5}
$$
This lower bound is exact: $\inf\{b_\infty : b_0 > 0,\; P_{E_L}(x_0 - x^*) \ne 0\} = \frac{\eta L}{2}$ (already approached at fixed $b_0 = \frac{\eta L}{2}$ as $\|x_0 - x^*\| \to 0^+$; for fixed $b_0 > \frac{\eta L}{2}$, trivially $b_\infty \ge b_0 > \frac{\eta L}{2}$). Conversely, if $P_{E_L}(x_0 - x^*) = 0$ (e.g., $x_0 - x^* \in E_\mu$ on $f(x, y) = \frac{L}{2}x^2 + \frac{\mu}{2}y^2$), then $b_\infty$ can lie arbitrarily close to $\frac{\eta \mu}{2} < \frac{\eta L}{2}$.

**(d) Frozen-Class Under-Damped vs. Over-Damped Asymptotic Phase Diagram and Far-Initialization Class Penalty on $\mathcal{F}_{\mu, L}$.**  
For $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ with $0 < \mu < L$ and $\kappa = L/\mu$, define the **optimal limiting accumulator** $b_{\mathrm{opt}} := \frac{\eta(L + \mu)}{2}$ and the frozen-step class contraction factor over $\mathcal{F}_{\mu, L}(\mathcal{H})$ (cf. (2.1)):
$$
\rho_\infty := \max\!\big(|1 - \mu \eta_\infty|,\; |1 - L \eta_\infty|\big) = \begin{cases}
\displaystyle \frac{\eta L}{b_\infty} - 1 \ge 1 & (\text{non-contractive class regime: } 0 < b_\infty \le \frac{\eta L}{2}), \\[8pt]
\displaystyle \frac{\eta L}{b_\infty} - 1 \in \big(\tfrac{\kappa - 1}{\kappa + 1}, 1\big) & (\text{under-damped: } \frac{\eta L}{2} < b_\infty < b_{\mathrm{opt}}), \\[8pt]
\displaystyle \frac{\kappa - 1}{\kappa + 1} & (\text{critical optimal: } b_\infty = b_{\mathrm{opt}}), \\[8pt]
\displaystyle 1 - \frac{\eta \mu}{b_\infty} \in \big(\tfrac{\kappa - 1}{\kappa + 1}, 1\big) & (\text{over-damped: } b_\infty > b_{\mathrm{opt}}).
\end{cases} \tag{3.6}
$$
*(Note: $0 < b_\infty \le \frac{\eta L}{2}$ occurs at stationary starts $x_0 = x^*$ with $b_0 \le c$ or on trajectories with $P_{E_L}(x_0 - x^*) = 0$ such as $x_0 - x^* \in E_\mu$, whereas Part (c) rules it out on quadratics whenever $P_{E_L}(x_0 - x^*) \ne 0$.)*
1. *(Guaranteed Over-Damping & Far-Initialization Frozen-Class Penalty)* Whenever $f(x_0) - f^* > \eta^2(L + \mu) - 2\eta b_0$, **every** trajectory on **every** $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ is strictly over-damped ($b_\infty > b_{\mathrm{opt}}$), and the frozen-step **class** effective condition number $\kappa_{\mathrm{eff}} := (1 - \rho_\infty)^{-1}$ obeys the lower bound
   $$
   \kappa_{\mathrm{eff}} = \frac{b_\infty}{\eta \mu} \ge \frac{b_0}{\eta \mu} + \frac{f(x_0) - f^*}{2\eta^2 \mu}. \tag{3.7}
   $$
   *(For any quadratic trajectory with a **surviving** $\mu$-eigenmode, i.e., $P_{E_\mu}(x_k - x^*) \ne 0$ for all $k \ge 0$ — guaranteed e.g. whenever $P_{E_\mu}(x_0 - x^*) \ne 0$ and $b_1 > \eta\mu$ so no step annihilates the $\mu$-component — (3.7) governs its actual slowest-mode inverse spectral gap. More generally, a quadratic trajectory that terminates in finitely many steps ($x_k = x^*$ for all sufficiently large $k$) has no surviving nonzero eigenmode, whereas any non-terminating trajectory with surviving eigenvalues $\Lambda_{\mathrm{surv}} \subseteq [\mu, L]$ has actual asymptotic contraction factor $\rho_{\mathrm{surv}} = \max_{\lambda \in \Lambda_{\mathrm{surv}}} |1 - \frac{\eta\lambda}{b_\infty}|$: whenever $b_\infty \ge \frac{\eta(\lambda_{\max}^{\mathrm{surv}} + \lambda_{\min}^{\mathrm{surv}})}{2}$ its slowest surviving mode is $\lambda_{\min}^{\mathrm{surv}}$ with inverse spectral gap $b_\infty/(\eta\lambda_{\min}^{\mathrm{surv}})$ — reducing to $b_\infty/(\eta L)$ specifically when $L$ is the sole surviving eigenvalue and $b_\infty \ge \eta L$ — while for $\frac{\eta\lambda_{\max}^{\mathrm{surv}}}{2} < b_\infty < \frac{\eta(\lambda_{\max}^{\mathrm{surv}} + \lambda_{\min}^{\mathrm{surv}})}{2}$ the slowest surviving mode is the oscillatory $\lambda_{\max}^{\mathrm{surv}}$-mode with multiplier $1 - \frac{\eta\lambda_{\max}^{\mathrm{surv}}}{b_\infty} < 0$.)*
2. *(Guaranteed Under-Damping)* On any quadratic $f(x) = \frac{1}{2}(x - x^*)^\top H (x - x^*) \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ with $\lambda_{\max}(H) = L$ and $P_{E_L}(x_0 - x^*) \ne 0$, whenever $b_0 \ge c = \frac{\eta L}{2}$ and
   $$
   \frac{(b_0 - c)^2}{b_0} + \frac{f(x_0) - f^*}{\eta} < \frac{\eta \mu^2}{2(L + \mu)}, \tag{3.8}
   $$
   the trajectory is guaranteed strictly under-damped: $\frac{\eta L}{2} < b_\infty < b_{\mathrm{opt}}$, so the slowest mode is the sign-alternating $L$-eigenmode with asymptotic multiplier $1 - \frac{\eta L}{b_\infty} \in (-1, -\frac{\kappa - 1}{\kappa + 1})$.
3. *(Exact Critical Crossing Radius)* On $f(x) = \frac{1}{2} x^\top H x \in \mathcal{F}_{\mu, L}(\mathbb{R}^d)$ along any ray $x_0 = r v$ ($r > 0$, $\|v\| = 1$, $P_{E_L} v \ne 0$) with fixed $b_0 \in [\frac{\eta L}{2}, b_{\mathrm{opt}})$, the map $r \mapsto b_\infty(r)$ is continuous on $(0, \infty)$ with $\lim_{r \downarrow 0} b_\infty(r) = b_0 < b_{\mathrm{opt}}$ and $\lim_{r \to \infty} b_\infty(r) = \infty$; hence there exists a critical initial radius $r_{\mathrm{opt}} > 0$ attaining exact optimal limiting accumulation $b_\infty(r_{\mathrm{opt}}) = b_{\mathrm{opt}}$, with guaranteed under-damping on the open ball $0 < r < r_{\mathrm{under}}$ defined by (3.8) and guaranteed over-damping on the exterior $r > r_{\mathrm{over}}$ defined by (3.7).

---

### Proof of Theorem 2

#### Proof of Part (a)
First, note that Part (b) below (proved using only (2.20), (3.9), (3.10), and Theorem 1(c), without invoking Part (a)) establishes $b_\infty \le b_{\mathrm{ub}} < \infty$ in every real Hilbert space $\mathcal{H}$. Hence $\sum_{k=0}^\infty \|g_k\|^2 = b_\infty^2 - b_0^2 < \infty$, so $\|g_k\| \to 0$. Meanwhile, Theorem 1(b) (equation (2.6)) bounds $\|r_k\| \le R := \sqrt{D_0^2 + 2\eta^2 \ln_+(\rho_0/2)}$ uniformly for all $k \ge 0$. By convexity, $0 \le f(x_k) - f^* \le \langle g_k, r_k \rangle \le R \|g_k\| \to 0$, proving $\lim_{k \to \infty} f(x_k) = f^*$ in arbitrary $\mathcal{H}$ for every $b_0 > 0$. Now, by convexity of $f$ at $x_k$,
$$
f(x_k) - f(x_{k+1}) \le \langle g_k, x_k - x_{k+1} \rangle = \frac{\eta \|g_k\|^2}{b_{k+1}} = \eta \frac{b_{k+1}^2 - b_k^2}{b_{k+1}} = \eta(b_{k+1} - b_k)\!\left(1 + \frac{b_k}{b_{k+1}}\right) \le 2\eta(b_{k+1} - b_k).
$$
Summing from $k = 0$ to $T - 1$ gives $f(x_0) - f(x_T) \le 2\eta(b_T - b_0)$. Letting $T \to \infty$ (with $f(x_T) \to f^*$) gives (3.1).

#### Proof of Part (b)
We prove two exact rational algebraic identities for $c = \eta L / 2 > 0$:
1. *(Post-crossing rational identity)* For all $b \ge a \ge c > 0$,
   $$
   \frac{b^2 - a^2}{b}\left(1 - \frac{c}{b}\right) - \left[\frac{(b - c)^2}{b} - \frac{(a - c)^2}{a}\right] = \frac{(b - a)\big[c^2(b - a) + a(a - c)(b - c)\big]}{a b^2} \ge 0. \tag{3.9}
   $$
   *Exact verification:* Note $\frac{(b-c)^2}{b} - \frac{(a-c)^2}{a} = (b - a)\left(1 - \frac{c^2}{ab}\right)$ and $\frac{b^2 - a^2}{b}\left(1 - \frac{c}{b}\right) = (b - a)\frac{(b + a)(b - c)}{b^2}$. Factoring out $\frac{b - a}{a b^2}$, the remaining numerator is
   $$
   a(b + a)(b - c) - a b^2 + b c^2 = a^2 b - a b c - a^2 c + b c^2 = c^2(b - a) + a(a - c)(b - c),
   $$
   which is manifestly $\ge 0$ for all $b \ge a \ge c > 0$.
2. *(Crossing-step cancellation identity)* For all $0 < a < c \le b$,
   $$
   \frac{b^2 - a^2}{b}\left(1 - \frac{c}{b}\right) - \frac{(b - c)^2}{b} = \frac{(b - c)(b c - a^2)}{b^2} \ge 0, \tag{3.10}
   $$
   since $b \ge c > a > 0 \implies b c \ge c^2 > a^2$.

Now fix any $T \ge 1$. If $b_T \le c$, then $\frac{(b_T - c)_+^2}{b_T} = 0 \le S_{\mathrm{ub}}$ holds trivially. Suppose $b_T > c$:
- **Case 1 ($b_0 \ge c$):** Summing $f(x_k) - f(x_{k+1}) \ge \eta\left(1 - \frac{c}{b_{k+1}}\right)\frac{b_{k+1}^2 - b_k^2}{b_{k+1}}$ (from (2.20)) over $0 \le k \le T - 1$ and applying (3.9) gives
  $$
  \frac{f(x_0) - f^*}{\eta} \ge \frac{f(x_0) - f(x_T)}{\eta} \ge \frac{(b_T - c)^2}{b_T} - \frac{(b_0 - c)^2}{b_0} \implies \frac{(b_T - c)^2}{b_T} \le S_{\mathrm{ub}}.
  $$
- **Case 2 ($0 < b_0 < c$):** Let $\tau := \inf\{k \ge 1 : b_k \ge c\} \le T$, so $b_{\tau - 1} < c \le b_\tau \le b_T$. Applying (3.10) at $k = \tau - 1$ and (3.9) for $\tau \le k \le T - 1$ gives
  $$
  \frac{f(x_{\tau - 1}) - f^*}{\eta} \ge \frac{f(x_{\tau - 1}) - f(x_T)}{\eta} \ge \frac{(b_\tau - c)^2}{b_\tau} + \sum_{k=\tau}^{T-1} \left[\frac{(b_{k+1} - c)^2}{b_{k+1}} - \frac{(b_k - c)^2}{b_k}\right] = \frac{(b_T - c)^2}{b_T}.
  $$
  By Theorem 1(c) (equation (2.8)), $\frac{f(x_{\tau - 1}) - f^*}{\eta} \le \frac{f(x_0) - f^*}{\eta} + 2c \ln(c/b_0) - 2(c - b_0) = S_{\mathrm{ub}}$, so $\frac{(b_T - c)^2}{b_T} \le S_{\mathrm{ub}}$.

Taking $T \to \infty$ gives $\frac{(b_\infty - c)_+^2}{b_\infty} \le S_{\mathrm{ub}}$. For $b_\infty > c$, rearranging $b_\infty^2 - (2c + S_{\mathrm{ub}}) b_\infty + c^2 \le 0$ gives the upper root bound $b_\infty \le c + \frac{S_{\mathrm{ub}}}{2} + \sqrt{c S_{\mathrm{ub}} + \frac{S_{\mathrm{ub}}^2}{4}} = b_{\mathrm{ub}}$, and since $c S_{\mathrm{ub}} + \frac{S_{\mathrm{ub}}^2}{4} \le (c + \frac{S_{\mathrm{ub}}}{2})^2$, $b_{\mathrm{ub}} \le 2c + S_{\mathrm{ub}}$.

Finally, at $b_0 = \eta L = 2c$ with $\delta = (f(x_0) - f^*)/\eta \ge 0$, we have $S_{\mathrm{ub}} = \frac{c}{2} + \delta$, so $b_{\mathrm{ub}} = \frac{5c}{4} + \frac{\delta}{2} + \frac{1}{4}\sqrt{9c^2 + 20 c \delta + 4\delta^2}$. Since $(3c + \frac{10}{3}\delta)^2 - (9c^2 + 20 c \delta + 4\delta^2) = \frac{64}{9}\delta^2 \ge 0$, we get $\sqrt{9c^2 + 20 c \delta + 4\delta^2} \le 3c + \frac{10}{3}\delta$ and thus $b_{\mathrm{ub}} \le 2c + \frac{4}{3}\delta = \eta L + \frac{4}{3}\delta$; combined with $b_{\mathrm{ub}} \le 2c + S_{\mathrm{ub}} = \frac{5}{2}c + \delta$, this proves (3.4).

#### Proof of Part (c)
Without loss of generality $x^* = 0$. Let $u_k := P_{E_L} x_k$, so $u_0 \ne 0$. Since $H$ commutes with $P_{E_L}$ and acts as $L I$ on $E_L$,
$$
u_{k+1} = \left(1 - \frac{\eta L}{b_{k+1}}\right) u_k \qquad \forall k \ge 0. \tag{3.11}
$$
Suppose for contradiction that $b_\infty \le \frac{\eta L}{2}$. Because $b_k$ is non-decreasing and bounded by $b_\infty \le \frac{\eta L}{2}$, we have $b_{k+1} \le \frac{\eta L}{2}$ for all $k \ge 0$, hence $\frac{\eta L}{b_{k+1}} \ge 2$ and
$$
\left|1 - \frac{\eta L}{b_{k+1}}\right| = \frac{\eta L}{b_{k+1}} - 1 \ge 1 \qquad \forall k \ge 0.
$$
By induction from (3.11), $\|u_k\| \ge \|u_0\| > 0$ for every $k \ge 0$. Therefore $\|g_k\|^2 = \|H x_k\|^2 \ge L^2 \|u_k\|^2 \ge L^2 \|u_0\|^2 > 0$ for every $k \ge 0$, so $b_T^2 = b_0^2 + \sum_{k=0}^{T-1} \|g_k\|^2 \ge b_0^2 + T L^2 \|u_0\|^2 \to \infty$, contradicting $b_\infty < \infty$ (from Part (b)). Hence $b_\infty > \frac{\eta L}{2}$ strictly!

Sharpness of the infimum $\frac{\eta L}{2}$ follows immediately from Part (b): at $b_0 = c = \frac{\eta L}{2}$, as $\|x_0\| \to 0^+$ we have $S_{\mathrm{ub}} = \frac{f(x_0)}{\eta} \to 0^+$, so $b_{\mathrm{ub}} \to c = \frac{\eta L}{2}$. On the other hand, if $x_0 \in E_\mu$ on $f(x, y) = \frac{L}{2} x^2 + \frac{\mu}{2} y^2$ with $b_0 = \frac{\eta\mu}{2}$, then the first coordinate stays identically zero ($x_{k, 1} \equiv 0$) and $b_\infty \to \frac{\eta\mu}{2} < \frac{\eta L}{2}$ as $|y_0| \to 0^+$.

#### Proof of Part (d)
Formula (3.6) follows directly from comparing $|1 - \mu \eta_\infty|$ and $|1 - L \eta_\infty|$ across $\eta_\infty \in (0, 2/L)$, which intersect at $\eta_\infty = \frac{2}{L + \mu}$ (i.e., $b_\infty = b_{\mathrm{opt}} = \frac{\eta(L + \mu)}{2}$).
1. By (3.1), $f(x_0) - f^* > \eta^2(L + \mu) - 2\eta b_0$ implies $b_\infty \ge b_0 + \frac{f(x_0) - f^*}{2\eta} > \frac{\eta(L + \mu)}{2} = b_{\mathrm{opt}}$, so $\rho_\infty = 1 - \frac{\eta\mu}{b_\infty}$ and $\kappa_{\mathrm{eff}} = \frac{b_\infty}{\eta\mu} \ge \frac{b_0}{\eta\mu} + \frac{f(x_0) - f^*}{2\eta^2\mu}$.
2. Since $b \mapsto \frac{(b - c)^2}{b}$ is strictly increasing on $[c, \infty)$ (derivative $1 - c^2/b^2 > 0$ for $b > c$), condition (3.8) says $S_{\mathrm{ub}} < \frac{(b_{\mathrm{opt}} - c)^2}{b_{\mathrm{opt}}} = \frac{(\eta\mu/2)^2}{\eta(L+\mu)/2} = \frac{\eta\mu^2}{2(L + \mu)}$, which implies $b_\infty \le b_{\mathrm{ub}} < b_{\mathrm{opt}}$. Combined with (3.5), $\frac{\eta L}{2} < b_\infty < b_{\mathrm{opt}}$.
3. Fix $b_0 \in [\frac{\eta L}{2}, b_{\mathrm{opt}})$ and consider $x_0 = r v$ ($r > 0$, $\|v\| = 1$, $P_{E_L} v \ne 0$) on $f(x) = \frac{1}{2} x^\top H x$. On any compact interval $[r_1, r_2] \subset (0, \infty)$, step $0$ satisfies $b_1(r) = \sqrt{b_0^2 + r^2 \|H v\|^2} \ge \sqrt{b_0^2 + r_1^2 \|H v\|^2} > \frac{\eta L}{2}$ uniformly, while Theorem 2(b) bounds $b_\infty(r) \le b_{\mathrm{ub}}(r_2) < \infty$ uniformly. Therefore every step $k \ge 1$ contracts the iterate norm uniformly with factor $\bar{\rho} := \max(|1 - \eta L / b_1(r_1)|, |1 - \eta \mu / b_{\mathrm{ub}}(r_2)|) < 1$ across all $r \in [r_1, r_2]$, so the series $b_\infty(r)^2 = b_0^2 + \sum_{k=0}^\infty \|g_k(r)\|^2$ converges uniformly on $[r_1, r_2]$ by the Weierstrass $M$-test. Hence $r \mapsto b_\infty(r)$ is continuous on $(0, \infty)$. By (3.3), $\lim_{r \downarrow 0} b_\infty(r) = b_0 < b_{\mathrm{opt}}$, and by (3.1), $b_\infty(r) \ge b_0 + \frac{r^2 v^\top H v}{4\eta} \to \infty$ as $r \to \infty$. By the Intermediate Value Theorem, there exists $r_{\mathrm{opt}} > 0$ with $b_\infty(r_{\mathrm{opt}}) = b_{\mathrm{opt}}$, while (3.8) and (3.7) give explicit inner under-damped and outer over-damped regions. $\square$

---

## 4. Theorem 3: Sharp Last-Iterate $O(1/T)$ Rate on $\mathcal{F}_{0,L}$ with Exact `LDL^T` Certificates and Simultaneous Non-Monotonicity Obstructions

### Theorem 3
Consider unmodified post-update AdaGrad-Norm (1.3) on $f \in \mathcal{F}_{0, L}(\mathcal{H})$ with $\eta > 0$, $b_0 > 0$, $\rho_0 := \eta L / b_0$, and $D_0 := \|x_0 - x^*\|$.

**(a) Exact `LDL^T`-Certified 1-Step Progress Inequality.**  
For every step $k$ with $b_{k+1} \ge \frac{\eta L}{2}$ (equivalently $h_k := \frac{\eta L}{b_{k+1}} \in (0, 2]$),
$$
\|x_k - x^*\|^2 - \|x_{k+1} - x^*\|^2 \ge 2\alpha_k \min(1,\, 2 - h_k)\,\big(f(x_k) - f^*\big). \tag{4.1}
$$

**(b) Explicit Last-Iterate $O(1/T)$ Rate for Unmodified Post-Update AdaGrad-Norm.**  
Whenever $b_0 > \frac{\eta L}{2}$ (i.e., $\rho_0 < 2$), set $S_0 := S_{\mathrm{ub}} = \frac{(b_0 - c)^2}{b_0} + \frac{f(x_0) - f^*}{\eta}$ and $b_{\mathrm{ub}} := c + \frac{S_0}{2} + \sqrt{c S_0 + \frac{S_0^2}{4}}$ from Theorem 2(b). Then for every $T \ge 1$,
$$
f(x_T) - f^* \le \frac{1}{T}\sum_{k=0}^{T-1}\big(f(x_k) - f^*\big) \le \frac{b_{\mathrm{ub}}\, D_0^2}{2\eta \min(1,\, 2 - \rho_0)\, T}. \tag{4.2}
$$
In particular, at the canonical scale $b_0 = \eta L$ ($\rho_0 = 1$), using (3.4):
$$
f(x_T) - f^* \le \frac{L D_0^2}{2 T}\left(1 + \frac{4}{3}\frac{f(x_0) - f^*}{\eta^2 L}\right) \le \frac{L D_0^2}{2 T}\left(1 + \frac{2 D_0^2}{3\eta^2}\right) \qquad \forall T \ge 1. \tag{4.3}
$$
As $\eta / D_0 \to \infty$ (with $b_0 = \eta L$), (4.3) recovers the standard $\frac{L D_0^2}{2T}$ Lyapunov descent constant for fixed-step $1/L$ gradient descent (asymptotically within a factor of $2$ of Drori & Teboulle's tight $\frac{L D_0^2}{4T + 2}$ PEP bound, with exact finite-$T$ ratio $2 + 1/T$). Moreover, writing $u := D_0^2 / \eta^2 > 0$, on an $L$-quadratic at $b_0 = \eta L$ the deterministic ergodic bound of Liu, Nguyen, Ene, & Nguyen (*ICLR* 2023, `arXiv:2209.14827v4`, Theorem A.1) equals $\frac{\eta^2 L}{T}(u + 1)(u + 2\ln 2)$, so its ratio to (4.3) equals $\frac{(u + 1)(u + 2\ln 2)}{\frac{u}{2}(1 + 2u/3)}$, which strictly exceeds $3$ for **every** $u > 0$: indeed, $(u + 1)(u + 2\ln 2) - 3 \cdot \frac{u}{2}(1 + \frac{2u}{3}) = (2\ln 2 - \frac{1}{2}) u + 2\ln 2 > 0$ because $2\ln 2 = 4\operatorname{atanh}(\frac{1}{3}) > 4(\frac{1}{3} + \frac{1}{81}) = \frac{112}{81} > \frac{1}{2}$ (approaching $3^+$ as $u \to \infty$ and diverging as $\frac{4\ln 2}{u} \to \infty$ as $u \downarrow 0$), while (4.3) holds directly for the **last iterate** of unmodified AdaGrad-Norm.

**(c) Exact Simultaneous Non-Monotonicity Obstructions and Restoration.**
1. *(Exact Restoration for $b_0 \ge \frac{\eta L}{2}$)* For every $f \in \mathcal{F}_{0, L}(\mathcal{H})$ and every $k \ge 0$, all three sequences $f(x_k)$, $\|x_k - x^*\|^2$, and $\|g_k\|^2$ are simultaneously monotonically non-increasing:
   $$
   f(x_{k+1}) \le f(x_k), \qquad \|x_{k+1} - x^*\|^2 \le \|x_k - x^*\|^2, \qquad \|g_{k+1}\|^2 \le \|g_k\|^2. \tag{4.4}
   $$
2. *(Arbitrary-Horizon Simultaneous Strict Increase for $b_0 < \frac{\eta L}{2}$)* Conversely, for every $L > 0$, $\eta > 0$, $b_0 > 0$ with $\rho_0 = \eta L / b_0 > 2$, and every horizon $M \ge 1$, there exists an explicit rational initial point $x_0 > 0$ on $f(x) = \frac{L}{2} x^2 \in \mathcal{F}_{0, L}(\mathbb{R})$ such that **all three sequences strictly increase for $M$ consecutive steps**:
   $$
   f(x_0) < f(x_1) < \dots < f(x_M), \quad \|x_0\|^2 < \|x_1\|^2 < \dots < \|x_M\|^2, \quad \|g_0\|^2 < \|g_1\|^2 < \dots < \|g_M\|^2, \tag{4.5}
   $$
   before $b_k$ crosses $\frac{\eta L}{2}$ and restores simultaneous monotonicity (4.4).

---

### Proof of Theorem 3

#### Proof of Part (a)
Let $r_k := x_k - x^*$ and $h_k := L \alpha_k \in (0, 2]$. Taking the convex combination $(1 - \theta)$ of the first inequality in (1.2) and $\theta$ of the second inequality in (1.2), for any $\theta \in [0, 1]$:
$$
\langle g_k, r_k \rangle \ge (1 - \theta)\big(f(x_k) - f^*\big) + \frac{1 + \theta}{2L}\|g_k\|^2.
$$
Substituting into $\|r_k\|^2 - \|r_{k+1}\|^2 = 2\alpha_k \langle g_k, r_k \rangle - \alpha_k^2 \|g_k\|^2$ yields
$$
\|r_k\|^2 - \|r_{k+1}\|^2 \ge 2(1 - \theta)\alpha_k \big(f(x_k) - f^*\big) + \frac{\alpha_k}{L}(1 + \theta - h_k)\|g_k\|^2. \tag{4.6}
$$
Choosing $\theta := \max(0, h_k - 1) \in [0, 1]$ gives $1 + \theta - h_k = \max(1 - h_k, 0) \ge 0$ and $1 - \theta = \min(1, 2 - h_k)$, proving (4.1). (In the exact Gram representation with variables $(r_k, g_k)$, the residual on the right-hand side of (4.6) is the nonnegative rank-1 term $\frac{\alpha_k}{L}\max(1 - h_k, 0)\|g_k\|^2$ plus nonnegative multipliers $2(1-\theta)\alpha_k$ and $2\theta\alpha_k$ on the two $\mathcal{F}_{0,L}$ interpolation inequalities.)

#### Proof of Part (b)
When $b_0 > \frac{\eta L}{2}$ ($\rho_0 < 2$), we have $b_{k+1} \ge b_0 > \frac{\eta L}{2}$ and $h_k = \frac{\eta L}{b_{k+1}} \le \rho_0 < 2$ for every $k \ge 0$. Hence:
1. By (2.14), $f(x_{k+1}) \le f(x_k)$ for all $k \ge 0$, so $f(x_T) - f^* \le \frac{1}{T}\sum_{k=0}^{T-1}(f(x_k) - f^*)$.
2. By (4.1) and $b_{k+1} \le b_T \le b_{\mathrm{ub}}$ (from Theorem 2(b)), for every $0 \le k \le T - 1$,
   $$
   \|r_k\|^2 - \|r_{k+1}\|^2 \ge \frac{2\eta}{b_{\mathrm{ub}}} \min(1,\, 2 - \rho_0)\,\big(f(x_k) - f^*\big).
   $$
Summing from $k = 0$ to $T - 1$ and dropping $\|r_T\|^2 \ge 0$ gives
$$
\frac{2\eta}{b_{\mathrm{ub}}} \min(1,\, 2 - \rho_0) \sum_{k=0}^{T-1}\big(f(x_k) - f^*\big) \le D_0^2,
$$
which rearranges to (4.2). At $b_0 = \eta L$ ($\rho_0 = 1$), $\min(1, 2 - \rho_0) = 1$, and substituting $b_{\mathrm{ub}} \le \eta L + \frac{4}{3}\frac{f(x_0) - f^*}{\eta}$ from (3.4) together with $f(x_0) - f^* \le \frac{L}{2} D_0^2$ yields (4.3).

#### Proof of Part (c)
1. For $b_0 \ge \frac{\eta L}{2}$, every step has $h_k = \frac{\eta L}{b_{k+1}} \in (0, 2]$, so (4.4) follows immediately from (2.14) for $f(x_k)$, (2.16) for $\|x_k - x^*\|^2$, and the exact rank-1 `LDL^T` identity (2.12) for $\|g_k\|^2$.
2. Fix $\rho_0 = \eta L / b_0 > 2$ and any integer $M \ge 1$. Since $(1, \rho_0 - 1)$ is a nonempty open interval, pick any rational $r \in (1, \rho_0 - 1)$ (for instance, the explicit dyadic choice $r := 1 + 2^{-p}$ with $p := \max(1, \lceil \log_2 \frac{2}{\rho_0 - 2} \rceil)$, or $r = \frac{\rho_0}{2}$ whenever $\rho_0 \in \mathbb{Q}$) and set $b_* := \frac{\eta L}{1 + r} \in (b_0, \frac{\eta L}{2})$. Define any explicit rational (e.g., dyadic) positive initial point $x_0 \in \mathbb{Q}_{>0}$ satisfying
   $$
   0 < x_0 \le \frac{b_* - b_0}{L \sum_{j=0}^{M-1} (\rho_0 - 1)^j} \qquad \Big(\text{for instance, } x_0 := 2^{-q} \text{ with } 2^q \ge \frac{L \sum_{j=0}^{M-1}(\rho_0 - 1)^j}{b_* - b_0}\Big). \tag{4.7}
   $$
   We prove by induction on $k = 0, \dots, M - 1$ that $b_{k+1} \le b_*$ and $|x_{k+1}| \ge r |x_k| > |x_k|$:
   - For all $0 \le j \le k$, $|x_j| \le (\rho_0 - 1)^j x_0$ (since at every step $|1 - \eta L / b_{j+1}| \le \rho_0 - 1$ because $b_{j+1} \ge b_0$ and $\rho_0 > 2$).
   - By the triangle inequality for $\ell_2$,
     $$
     b_{k+1} = \sqrt{b_0^2 + \sum_{j=0}^k L^2 x_j^2} \le b_0 + \sum_{j=0}^k L |x_j| \le b_0 + L x_0 \sum_{j=0}^{M-1} (\rho_0 - 1)^j \le b_*.
     $$
   - Consequently, $h_k = \frac{\eta L}{b_{k+1}} \ge \frac{\eta L}{b_*} = 1 + r > 2$, so $|x_{k+1}| = (h_k - 1)|x_k| \ge r |x_k| > |x_k|$.
   Since $f(x_k) = \frac{L}{2} x_k^2$ and $\|g_k\|^2 = L^2 x_k^2$, all three sequences strictly increase on $k = 0, 1, \dots, M$. Eventually, by Theorem 2(c), $b_k$ crosses $\frac{\eta L}{2}$, after which (4.4) restores simultaneous monotonicity. $\square$

---

## 5. Theorem 4: Axis-Aligned Anisotropic $\Theta(\kappa)$ Asymptotic and Non-Asymptotic Speedup of Coordinate AdaGrad over AdaGrad-Norm on $\mathcal{F}_{\mu, L}(\mathbb{R}^2)$

### Theorem 4
Let $0 < \mu < L$ with $\kappa := L / \mu \ge 2$, and consider the axis-aligned diagonal quadratic
$$
f_{\mathrm{diag}}(x, y) := \frac{L}{2} x^2 + \frac{\mu}{2} y^2 \in \mathcal{F}_{\mu, L}(\mathbb{R}^2). \tag{5.1}
$$
Compare post-update Coordinate AdaGrad (1.5) and post-update AdaGrad-Norm (1.3) initialized from the **exact same** starting point $z_0 = (x_0, y_0) = (\eta, \eta)$, the same $\eta > 0$, and the same isotropic initial accumulator $b_0 = \eta \mu$ (i.e., $b_{0, x} = b_{0, y} = \eta \mu$ for Coordinate AdaGrad and scalar $b_0 = \eta \mu$ for AdaGrad-Norm). Then for **every** $\kappa \ge 2$:

1. *(Exact Curvature Rescaling of Coordinate AdaGrad)* The limiting accumulators and effective step sizes of Coordinate AdaGrad satisfy
   $$
   \eta L < b_{\infty, x} < \frac{3}{2}\eta L, \qquad \sqrt{2}\,\eta\mu < b_{\infty, y} \le \frac{5}{3}\eta\mu, \tag{5.2}
   $$
   and hence Coordinate AdaGrad automatically rescales its limiting step sizes inversely with curvature:
   $$
   \frac{2}{3\kappa} < \frac{\eta_{\infty, x}}{\eta_{\infty, y}} = \frac{b_{\infty, y}}{b_{\infty, x}} < \frac{5}{3\kappa}. \tag{5.3}
   $$
2. *(Condition-Number-Independent Contraction of Coordinate AdaGrad)* For **every** iteration $k \ge 0$,
   $$
   \rho_\infty^{\mathrm{coord}} = \max\!\big(|1 - L\eta_{\infty, x}|,\; |1 - \mu\eta_{\infty, y}|\big) \le \frac{2}{5}, \qquad \|z_k^{\mathrm{coord}}\| \le \sqrt{2}\,\eta\left(\frac{2}{5}\right)^k. \tag{5.4}
   $$
3. *(Unavoidable $\Omega(\kappa)$ Slowdown of AdaGrad-Norm)* From the identical initialization $(z_0, \eta, b_0)$, AdaGrad-Norm satisfies $\eta L < b_1^{\mathrm{norm}} \le b_\infty^{\mathrm{norm}} < \frac{9}{4}\eta L$, hence
   $$
   1 - \frac{1}{\kappa} < \rho_\infty^{\mathrm{norm}} < 1 - \frac{4}{9\kappa}, \qquad \|z_k^{\mathrm{norm}}\| \ge y_k^{\mathrm{norm}} > \eta\left(1 - \frac{1}{\kappa}\right)^k \quad (\forall k \ge 1), \tag{5.5}
   $$
   with equality $y_0^{\mathrm{norm}} = \eta$ at $k = 0$. Moreover, over **all** choices of $\eta > 0$, $b_0 > 0$, and $(x_0, y_0)$ with $x_0 \ne 0, y_0 \ne 0$, AdaGrad-Norm universally satisfies $\rho_\infty^{\mathrm{norm}} \ge \frac{\kappa - 1}{\kappa + 1}$.
4. *(Exact $\Theta(\kappa)$ Spectral-Gap Speedup)* From the identical initialization,
   $$
   \frac{3}{5}\,\kappa < \frac{1 - \rho_\infty^{\mathrm{coord}}}{1 - \rho_\infty^{\mathrm{norm}}} < \frac{9}{4}\,\kappa \qquad \forall \kappa \ge 2. \tag{5.6}
   $$

### Proof of Theorem 4
On $f_{\mathrm{diag}}(x, y) = \frac{L}{2} x^2 + \frac{\mu}{2} y^2$, Coordinate AdaGrad decouples into two independent 1D AdaGrad recursions for $x$ (with curvature $L$) and $y$ (with curvature $\mu$).

- **$y$-coordinate ($\mu$-mode):** Here $b_{0, y} = \eta\mu = 2 c_y$ (where $c_y = \frac{\eta\mu}{2}$) and $f_y(y_0) = \frac{\mu}{2}\eta^2$. On step $0$, $g_{0, y} = \mu\eta$, so $b_{1, y} = \sqrt{2}\,\eta\mu > \eta\mu$. Applying Theorem 2(b) (equation (3.4)) at $k = 0$ gives
  $$
  \sqrt{2}\,\eta\mu < b_{\infty, y} \le \eta\mu + \frac{4}{3}\frac{\frac{1}{2}\mu\eta^2}{\eta} = \frac{5}{3}\eta\mu.
  $$
  Hence for every $k \ge 0$, $\frac{3}{5\mu} \le \frac{\eta}{b_{k+1, y}} \le \frac{1}{\sqrt{2}\mu}$, so $0 < 1 - \frac{\eta\mu}{b_{k+1, y}} \le \frac{2}{5}$ and $|y_k| \le \eta(\frac{2}{5})^k$.
- **$x$-coordinate ($L$-mode):** On step $0$, $g_{0, x} = L\eta$ and $b_{0, x} = \eta\mu$, so
  $$
  b_{1, x} = \sqrt{\eta^2 \mu^2 + \eta^2 L^2} = \eta L \sqrt{1 + \kappa^{-2}} > \eta L = 2 c_x,
  $$
  and
  $$
  x_1 = \eta\left(1 - \frac{1}{\sqrt{1 + \kappa^{-2}}}\right) \in \left(0,\, \frac{\eta}{2\kappa^2}\right)
  $$
  (since $(1 - \frac{1}{2\kappa^2})^2(1 + \kappa^{-2}) = 1 - \frac{3}{4\kappa^4} + \frac{1}{4\kappa^6} < 1$ for all $\kappa \ge 2$). Applying Theorem 2(b) from $k = 1$ (where $b_{1, x} > \eta L = 2 c_x$, so $b_{\infty, x} \le b_{1, x} + \frac{c_x^2}{b_{1, x}} + \frac{L x_1^2}{2\eta}$) and using $\kappa \ge 2$ ($\sqrt{1 + \kappa^{-2}} \le \sqrt{5/4} < \frac{9}{8}$, $\frac{c_x^2}{b_{1,x}} < \frac{1}{4}\eta L$, $\frac{L x_1^2}{2\eta} < \frac{\eta L}{8\kappa^4} \le \frac{\eta L}{128}$):
  $$
  \eta L < b_{1, x} < b_{\infty, x} < \left(\frac{9}{8} + \frac{1}{4} + \frac{1}{128}\right)\eta L = \frac{177}{128}\eta L < \frac{3}{2}\eta L.
  $$
  Hence for every $k \ge 0$, $\frac{2}{3L} < \frac{\eta}{b_{k+1, x}} < \frac{1}{L}$, so $0 < 1 - \frac{\eta L}{b_{k+1, x}} < \frac{1}{3} < \frac{2}{5}$ and $|x_k| \le \eta(\frac{1}{3})^k \le \eta(\frac{2}{5})^k$.

Combining the $x$ and $y$ bounds establishes (5.2), (5.3), and (5.4).

- **AdaGrad-Norm:** On step $0$, $g_0 = (L\eta, \mu\eta)$, so $b_1^{\mathrm{norm}} = \sqrt{\eta^2\mu^2 + \eta^2 L^2 + \eta^2\mu^2} = \eta\sqrt{L^2 + 2\mu^2} > \eta L = 2c$. Therefore for every $k \ge 0$, $b_{k+1}^{\mathrm{norm}} > \eta L$, so $1 - \frac{\eta\mu}{b_{k+1}^{\mathrm{norm}}} > 1 - \frac{\mu}{L} = 1 - \frac{1}{\kappa}$, yielding $y_k^{\mathrm{norm}} > \eta(1 - 1/\kappa)^k$ for all $k \ge 1$ (with $y_0^{\mathrm{norm}} = \eta$) and $\rho_\infty^{\mathrm{norm}} > 1 - 1/\kappa$. For the matching upper side of $\Theta(\kappa)$, note $b_1^{\mathrm{norm}} > 2c$ implies step $0$ decreases $f$, so $f(z_1^{\mathrm{norm}}) \le f(z_0) = \frac{L+\mu}{2}\eta^2 \le \frac{3}{4}L\eta^2$ (for $\kappa \ge 2$). Restarting Theorem 2(b) (equation (3.3)) at $k = 1$ gives $b_\infty^{\mathrm{norm}} \le 2c + \frac{(b_1^{\mathrm{norm}} - c)^2}{b_1^{\mathrm{norm}}} + \frac{f(z_1^{\mathrm{norm}})}{\eta} = b_1^{\mathrm{norm}} + \frac{c^2}{b_1^{\mathrm{norm}}} + \frac{f(z_1^{\mathrm{norm}})}{\eta} < (\sqrt{3/2} + \frac{1}{4} + \frac{3}{4})\eta L < \frac{9}{4}\eta L$ (since $\sqrt{3/2} < \frac{5}{4}$). Thus $1 - \rho_\infty^{\mathrm{norm}} = \frac{\eta\mu}{b_\infty^{\mathrm{norm}}} > \frac{4}{9\kappa}$, and since $1 - \rho_\infty^{\mathrm{coord}} \in [\frac{3}{5}, 1)$, combining with (5.4) yields (5.6). For arbitrary $(\eta, b_0, x_0 \ne 0, y_0 \ne 0)$, Theorem 2(c) forces $b_\infty^{\mathrm{norm}} > \eta L / 2$, and minimizing $\max(|1 - L\eta_\infty|, |1 - \mu\eta_\infty|)$ over $\eta_\infty \in (0, 2/L)$ gives $\frac{\kappa - 1}{\kappa + 1}$. $\square$

---

## 6. Theorem 5: Rotated-Basis Collapse and Exact $\Theta(\kappa)$ Reversal — Provable Superiority of AdaGrad-Norm over Coordinate AdaGrad on Rotated Quadratics in $\mathcal{F}_{\mu, L}(\mathbb{R}^2)$

For any rotation angle $\theta \in \mathbb{R}$, let $R_\theta := \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix}$ and consider the rotated quadratic
$$
f_\theta(z) := \frac{1}{2} z^\top H_\theta z \in \mathcal{F}_{\mu, L}(\mathbb{R}^2), \qquad H_\theta := R_\theta^\top \operatorname{diag}(L, \mu) R_\theta = \begin{pmatrix} L c^2 + \mu s^2 & (L - \mu) c s \\ (L - \mu) c s & L s^2 + \mu c^2 \end{pmatrix}, \tag{6.1}
$$
where $c := \cos\theta$ and $s := \sin\theta$. Two canonical cases are the $45^\circ$ rotation $H_{\pi/4}$ ($c = s = 1/\sqrt{2}$) and the **exact rational Pythagorean rotation** $H_{4/5, 3/5}$ ($c = 4/5, s = 3/5$).

### Theorem 5
Let $0 < \mu < L$ with $\kappa := L / \mu > 1$.

**(a) Rotated $2\times 2$ Diagonal-Preconditioning Collapse Law (Explicit Specialization of Forsythe & Straus 1955).**  
For every rotation angle $\theta \in \mathbb{R}$ and **every** positive diagonal preconditioner $D = \operatorname{diag}(d_1, d_2) \succ 0$ (in particular, the limiting step-size matrix $D_\infty = \operatorname{diag}(\eta_{\infty, 1}, \eta_{\infty, 2})$ of Coordinate AdaGrad), let $\kappa_{\mathrm{eff}}(D) := \lambda_{\max}(D^{1/2} H_\theta D^{1/2}) / \lambda_{\min}(D^{1/2} H_\theta D^{1/2}) \ge 1$. Then
$$
\frac{\big(\kappa_{\mathrm{eff}}(D) - 1\big)^2}{\kappa_{\mathrm{eff}}(D)} \ge \sin^2(2\theta)\,\frac{(\kappa - 1)^2}{\kappa}, \tag{6.2}
$$
with equality iff $d_1 h_{11} = d_2 h_{22}$. In particular:
- At $\theta = \pi/4$: $\kappa_{\mathrm{eff}}(D) \ge \kappa$ for every $D \succ 0$, with **strict worsening** $\kappa_{\mathrm{eff}}(D) > \kappa$ whenever $d_1 \ne d_2$ (specifically $\frac{\operatorname{tr}(D H_{\pi/4})^2}{\det(D H_{\pi/4})} = \frac{(d_1 + d_2)^2}{4 d_1 d_2}\frac{(\kappa + 1)^2}{\kappa}$), so Coordinate AdaGrad's asymptotic spectral radius satisfies $\rho(I - D_\infty H_{\pi/4}) \ge \frac{\kappa - 1}{\kappa + 1}$ universally.
- At the exact rational Pythagorean rotation $(c, s) = (4/5, 3/5)$: $\sin^2(2\theta) = 576/625$, so Coordinate AdaGrad loses at least $92.16\%$ of the condition-number reduction achievable in the axis-aligned basis.

**(b) Exact Rational Transient Blowup Reversal on $H_{\pi/4}$.**  
On $H_{\pi/4}$ with $L = 12, \mu = 1, \eta = 1, b_0 = 3$, initialized from the identical rational point $z_0 = (\frac{1}{3}, \frac{1}{3})$:
- **AdaGrad-Norm** computes $(b_1^{\mathrm{norm}})^2 = 41 > 36 = (\eta L / 2)^2$, immediately enters the safe descent regime on step $0$, and **strictly decreases** $f(z_k)$, $\|z_k\|^2$, and $\|g_k\|^2$ monotonically for all $k \ge 0$ (with $f(z_1^{\mathrm{norm}})/f(z_0) = (12/\sqrt{41} - 1)^2 < \frac{4}{5} < 1$).
- **Coordinate AdaGrad** computes exact rational $b_{1, 1} = b_{1, 2} = 5 < 6 = \eta L / 2$, giving $z_1^{\mathrm{coord}} = -\frac{7}{5} z_0$, and **strictly blows up all three metrics** on step $0$ by the exact rational factor
  $$
  \frac{f(z_1^{\mathrm{coord}})}{f(z_0)} = \frac{\|z_1^{\mathrm{coord}}\|^2}{\|z_0\|^2} = \frac{\|g_1^{\mathrm{coord}}\|^2}{\|g_0\|^2} = \frac{49}{25} > 1. \tag{6.3}
  $$

**(c) Exact All-$\kappa \ge 2$ $\Theta(\kappa)$ Trajectory Contraction Reversal on $H_{4/5, 3/5}$.**  
On the exact rational Pythagorean rotated quadratic $f_{\mathrm{Pyth}}(z) = \frac{1}{2} z^\top H_{4/5, 3/5} z \in \mathcal{F}_{\mu, L}(\mathbb{R}^2)$ with any $\kappa = L / \mu \ge 2$, compare post-update AdaGrad-Norm and post-update Coordinate AdaGrad from the **exact same** initial point $z_0 = \eta(\frac{4}{5}, \frac{3}{5})$ of norm $\|z_0\| = \eta$, same $\eta > 0$, and same isotropic $b_0 = \eta L$:
1. **AdaGrad-Norm** preserves the $L$-eigenspace and contracts at a **$\kappa$-independent** rate for all $k \ge 0$:
   $$
   \|z_k^{\mathrm{norm}}\| \le \eta\left(\frac{2}{5}\right)^k \qquad \forall k \ge 0,\; \forall \kappa \ge 2. \tag{6.4}
   $$
2. **Coordinate AdaGrad** breaks rotational symmetry on step $0$, maintains strictly unequal accumulators $b_{k, 1}^2 - b_{k, 2}^2 > \frac{1}{4}\eta^2 L^2$ for all $k \ge 1$, injects a strictly negative $\mu$-eigenmode component $v_1 < -\frac{1}{28}\eta$, and remains permanently trapped in the invariant cone $\{u_k > 0, v_k < 0\}$ (preserving a mixed state with a nonzero slow $\mu$-component) for **every** $k \ge 1$:
   $$
   \|z_k^{\mathrm{coord}}\| \ge |v_k| > \frac{\eta}{28}\left(1 - \frac{1}{\kappa}\right)^{k - 1} \qquad \forall k \ge 1,\; \forall \kappa \ge 2. \tag{6.5}
   $$
*(Iteration-regime note: At $k = 1$, $\|z_1^{\mathrm{coord}}\| < \eta\sqrt{\frac{1}{25} + \frac{1}{484}} < \frac{\eta}{4} < \eta(1 - \frac{1}{\sqrt{2}}) = \|z_1^{\mathrm{norm}}\|$. However, because $\frac{5}{2}(1 - \frac{1}{\kappa}) \ge \frac{5}{4}$ for every $\kappa \ge 2$ and $(\frac{4}{5})^{12} < \frac{1}{14}$, (6.4)–(6.5) guarantee strict superiority $\|z_k^{\mathrm{norm}}\| < \|z_k^{\mathrm{coord}}\|$ for **every** $k \ge 12$ uniformly across all $\kappa \ge 2$, and to reach any target accuracy $\varepsilon \in (0, \eta/28)$ AdaGrad-Norm requires $O(\log(\eta/\varepsilon))$ iterations whereas Coordinate AdaGrad requires $\Omega(\kappa \log(\frac{\eta}{28\varepsilon}))$ iterations.)*

**(d) Exact 1-Step Termination vs. Rotational Symmetry-Breaking & Slow-Mode Injection Witness.**  
On $H_{4/5, 3/5}$ with any $\kappa = L / \mu \ge 2$, $\eta > 0$, $b_0 = \frac{12}{13}\eta L$, and $z_0 = \frac{\eta}{13}(4, 3)$:
- **AdaGrad-Norm** computes exact rational $b_1^{\mathrm{norm}} = \eta L$ and terminates at the exact minimizer $z_1^{\mathrm{norm}} = (0, 0)$ in **one single step** ($f(z_1^{\mathrm{norm}}) = 0$).
- **Coordinate AdaGrad** computes $b_{1,1} = \frac{\sqrt{160}}{13}\eta L > \frac{\sqrt{153}}{13}\eta L = b_{1,2}$ and exits the $L$-eigenspace on step $0$ with strictly nonzero $\mu$-eigenmode component $v_1 = -\frac{12}{5}\left(\frac{1}{\sqrt{153}} - \frac{1}{\sqrt{160}}\right)\eta < 0$.

---

### Proof of Theorem 5

#### Proof of Part (a)
Let $M := D H_\theta$, which is similar to the symmetric positive definite matrix $D^{1/2} H_\theta D^{1/2}$ and therefore has the same eigenvalues $\lambda_1 \ge \lambda_2 > 0$ with $\kappa_{\mathrm{eff}} = \lambda_1 / \lambda_2$. Note that
$$
\frac{\operatorname{tr}(M)^2}{\det(M)} = \frac{(\lambda_1 + \lambda_2)^2}{\lambda_1 \lambda_2} = 4 + \frac{(\kappa_{\mathrm{eff}} - 1)^2}{\kappa_{\mathrm{eff}}}.
$$
On the other hand, $\operatorname{tr}(M) = d_1 h_{11} + d_2 h_{22}$ and $\det(M) = d_1 d_2 \det(H_\theta) = d_1 d_2 L \mu$. By AM-GM, $(d_1 h_{11} + d_2 h_{22})^2 \ge 4 d_1 d_2 h_{11} h_{22}$ (with equality iff $d_1 h_{11} = d_2 h_{22}$), hence
$$
4 + \frac{(\kappa_{\mathrm{eff}} - 1)^2}{\kappa_{\mathrm{eff}}} = \frac{(d_1 h_{11} + d_2 h_{22})^2}{d_1 d_2 L \mu} \ge \frac{4 h_{11} h_{22}}{L \mu}.
$$
Computing $h_{11} h_{22} = (L c^2 + \mu s^2)(L s^2 + \mu c^2) = c^2 s^2 (L^2 + \mu^2) + L\mu(c^4 + s^4)$ and using $c^4 + s^4 = 1 - 2 c^2 s^2$ and $4 c^2 s^2 = \sin^2(2\theta)$ gives
$$
\frac{4 h_{11} h_{22}}{L \mu} = 4 + 4 c^2 s^2 \left(\frac{L}{\mu} + \frac{\mu}{L} - 2\right) = 4 + \sin^2(2\theta)\frac{(\kappa - 1)^2}{\kappa},
$$
proving (6.2). At $\theta = \pi/4$, $h_{11} = h_{22} = \frac{L+\mu}{2}$, so $\frac{\operatorname{tr}(M)^2}{\det(M)} = \frac{(d_1 + d_2)^2}{4 d_1 d_2}\frac{(\kappa + 1)^2}{\kappa} \ge \frac{(\kappa + 1)^2}{\kappa}$ with strict inequality whenever $d_1 \ne d_2$, and $\rho(I - D_\infty H_{\pi/4}) = \max(|1 - \lambda_1|, |1 - \lambda_2|) \ge \frac{\kappa_{\mathrm{eff}} - 1}{\kappa_{\mathrm{eff}} + 1} \ge \frac{\kappa - 1}{\kappa + 1}$. At $(c, s) = (4/5, 3/5)$, $\sin(2\theta) = 2cs = 24/25$ and $\sin^2(2\theta) = 576/625$.

#### Proof of Part (b)
At $L = 12, \mu = 1, \eta = 1, b_0 = 3$, and $z_0 = (\frac{1}{3}, \frac{1}{3})$, note $H_{\pi/4} z_0 = L z_0 = (4, 4)$, so $g_0 = (4, 4)$ and $\|g_0\|^2 = 32$.
- For AdaGrad-Norm: $(b_1^{\mathrm{norm}})^2 = 3^2 + 32 = 41 > 36 = (\eta L / 2)^2$. Since $z_0$ is an $L$-eigenvector of $H_{\pi/4}$, every iterate stays on the $L$-eigenline with step-$k$ multiplier $1 - \frac{12}{b_{k+1}^{\mathrm{norm}}}$. At step $0$, $\sqrt{41} > \frac{32}{5} \implies \frac{12}{\sqrt{41}} - 1 < \frac{7}{8} \implies (\frac{12}{\sqrt{41}} - 1)^2 < \frac{49}{64} < \frac{4}{5}$, so $f(z_1^{\mathrm{norm}}) < \frac{49}{64} \cdot \frac{4}{3} = \frac{49}{48} < \frac{16}{15}$. Restarting Theorem 2(b) (equation (3.3)) at $k = 1$ with $c = 6$ and $b_1^{\mathrm{norm}} = \sqrt{41} \in (6, \frac{13}{2})$ gives potential budget $S_{\mathrm{ub}}^{(1)} = \frac{(\sqrt{41} - 6)^2}{\sqrt{41}} + f(z_1^{\mathrm{norm}}) < \frac{1}{24} + \frac{49}{48} = \frac{51}{48} < 3 = \frac{(12 - 6)^2}{12}$. Since $b \mapsto \frac{(b - 6)^2}{b}$ is strictly increasing on $[6, \infty)$, this certifies $6 < b_1^{\mathrm{norm}} \le b_{k+1}^{\mathrm{norm}} \le b_\infty^{\mathrm{norm}} < 12$ for **all** $k \ge 0$. Hence every step multiplier lies strictly in $(-1, 0)$ (never $0$, so $z_k^{\mathrm{norm}} \ne 0$ for all $k \ge 0$), proving that $f(z_k^{\mathrm{norm}})$, $\|z_k^{\mathrm{norm}}\|^2$, and $\|g_k^{\mathrm{norm}}\|^2$ **strictly decrease** at every step $k \ge 0$.
- For Coordinate AdaGrad: $b_{1,1} = b_{1,2} = \sqrt{3^2 + 4^2} = 5$, so $z_1^{\mathrm{coord}} = (1 - \frac{12}{5}) z_0 = -\frac{7}{5} z_0$, giving (6.3).

#### Proof of Part (c)
Set $c = 4/5$, $s = 3/5$, and rotate into the eigenbasis $(u_k, v_k)^\top := R z_k$ with $R = \frac{1}{5}\begin{pmatrix} 4 & 3 \\ -3 & 4 \end{pmatrix}$, so $u_0 = \eta$, $v_0 = 0$, $f_{\mathrm{Pyth}}(z_k) = \frac{L}{2} u_k^2 + \frac{\mu}{2} v_k^2$, and $g_k = R^\top (L u_k, \mu v_k)^\top = \frac{1}{5}(4 L u_k - 3 \mu v_k,\; 3 L u_k + 4 \mu v_k)^\top$.

*1. AdaGrad-Norm bound (6.4).* By rotational invariance, $v_k^{\mathrm{norm}} = 0$ for all $k \ge 0$, and $u_k^{\mathrm{norm}}$ evolves as 1D post-update AdaGrad-Norm on $\frac{L}{2} u^2$ with $u_0 = \eta$ and $b_0 = \eta L$. By Theorem 2(b) (equation (3.4)), $\sqrt{2}\,\eta L = b_1^{\mathrm{norm}} \le b_\infty^{\mathrm{norm}} \le \eta L + \frac{4}{3}\frac{\frac{1}{2} L \eta^2}{\eta} = \frac{5}{3}\eta L$. Hence for every $k \ge 0$, $0 < 1 - \frac{\eta L}{b_{k+1}^{\mathrm{norm}}} \le 1 - \frac{3}{5} = \frac{2}{5}$, proving (6.4).

*2. Coordinate AdaGrad universal bound $b_{\infty, i} \le 2\eta L$.* For Coordinate AdaGrad with $b_{0,1} = b_{0,2} = \eta L$, $L$-smoothness gives at every step $k \ge 0$:
$$
f(z_k) - f(z_{k+1}) \ge \langle g_k, z_k - z_{k+1} \rangle - \frac{L}{2}\|z_k - z_{k+1}\|^2 = \sum_{i=1}^2 \frac{\eta g_{k, i}^2}{b_{k+1, i}}\left(1 - \frac{\eta L}{2 b_{k+1, i}}\right) \ge \frac{\eta}{2}\sum_{i=1}^2 \frac{g_{k, i}^2}{b_{k+1, i}}. \tag{6.6}
$$
Since $\frac{g_{k, i}^2}{b_{k+1, i}} = \frac{b_{k+1, i}^2 - b_{k, i}^2}{b_{k+1, i}} \ge b_{k+1, i} - b_{k, i}$, summing (6.6) from $k = 0$ to $\infty$ yields
$$
\sum_{i=1}^2 (b_{\infty, i} - \eta L) \le \frac{2 f(z_0)}{\eta} = \frac{2 \cdot \frac{1}{2} L \eta^2}{\eta} = \eta L \implies \eta L < b_{k+1, i} \le b_{\infty, i} \le 2\eta L \quad (\forall k \ge 0,\, i \in \{1, 2\}). \tag{6.7}
$$
In particular, $\alpha_{k, i} := \frac{\eta}{b_{k+1, i}} \in [\frac{1}{2L}, \frac{1}{L})$ for all $k \ge 0$ and $i \in \{1, 2\}$, and summing (6.6) from $k = 1$ to $\infty$ with $b_{k+1, i} \le 2\eta L$ gives
$$
\sum_{k=1}^\infty \|g_k\|^2 = \sum_{k=1}^\infty (g_{k,1}^2 + g_{k,2}^2) \le 2\eta L \sum_{k=1}^\infty \sum_{i=1}^2 \frac{g_{k, i}^2}{b_{k+1, i}} \le 4 L f(z_1). \tag{6.8}
$$

*3. Exact step-0 computation.* At $k = 0$, $g_0 = \eta L (\frac{4}{5}, \frac{3}{5})$, so
$$
b_{1, 1} = \frac{\sqrt{41}}{5}\eta L, \qquad b_{1, 2} = \frac{\sqrt{34}}{5}\eta L, \qquad g_{0,1}^2 - g_{0,2}^2 = \frac{7}{25}\eta^2 L^2.
$$
In the eigenbasis, with $D_k := \operatorname{diag}(\alpha_{k, 1}, \alpha_{k, 2})$, direct multiplication gives
$$
R D_k R^\top = \begin{pmatrix} a_k & e_k \\ e_k & d_k \end{pmatrix}, \qquad a_k := \frac{16}{25}\alpha_{k,1} + \frac{9}{25}\alpha_{k,2}, \quad d_k := \frac{9}{25}\alpha_{k,1} + \frac{16}{25}\alpha_{k,2}, \quad e_k := \frac{12}{25}(\alpha_{k,2} - \alpha_{k,1}),
$$
so the exact eigenbasis recursion is
$$
u_{k+1} = (1 - L a_k) u_k - \mu e_k v_k, \qquad v_{k+1} = -L e_k u_k + (1 - \mu d_k) v_k. \tag{6.9}
$$
Note that $a_k, d_k \in [\frac{1}{2L}, \frac{1}{L})$, so $1 - L a_k > 0$ and $1 - \mu d_k > 1 - \frac{1}{\kappa} > 0$ for all $k \ge 0$. At $k = 0$, using the elementary integer-square brackets
$$
\frac{32}{5} < \sqrt{41} < \frac{161}{25} < \frac{13}{2}, \qquad \frac{29}{5} < \sqrt{34} < \frac{35}{6} < \frac{59}{10}:
$$
- $L a_0 = \frac{16}{5\sqrt{41}} + \frac{9}{5\sqrt{34}} > \frac{80}{161} + \frac{18}{59} = \frac{7618}{9499} > \frac{4}{5}$, hence $0 < u_1 = (1 - L a_0)\eta < \frac{1}{5}\eta$.
- $|v_1| = -v_1 = L e_0 \eta = \frac{12}{5}\left(\frac{1}{\sqrt{34}} - \frac{1}{\sqrt{41}}\right)\eta$ satisfies
  $$
  |v_1| > \frac{12}{5}\left(\frac{6}{35} - \frac{5}{32}\right)\eta = \frac{51}{1400}\eta > \frac{1}{28}\eta, \qquad |v_1| < \frac{12}{5}\left(\frac{5}{29} - \frac{2}{13}\right)\eta = \frac{84}{1885}\eta < \frac{1}{22}\eta. \tag{6.10}
  $$
- Therefore, since $\mu < L$,
  $$
  f(z_1) = \frac{L}{2} u_1^2 + \frac{\mu}{2} v_1^2 < \frac{L}{2}\left(\frac{1}{25} + \frac{1}{484}\right)\eta^2 = \frac{509}{24200} L \eta^2 < \frac{1}{45} L \eta^2. \tag{6.11}
  $$

*4. Exact invariant-cone induction for all $T \ge 1$.* We prove by induction on $T \ge 1$ that $b_{T, 1}^2 - b_{T, 2}^2 > \frac{1}{4}\eta^2 L^2$, $u_T > 0$, $v_T < 0$, and $|v_T| \ge |v_1|(1 - \frac{1}{\kappa})^{T - 1}$:
- *Base case $T = 1$:* $b_{1,1}^2 - b_{1,2}^2 = \frac{7}{25}\eta^2 L^2 > \frac{1}{4}\eta^2 L^2$, $u_1 > 0$, and $v_1 < 0$.
- *Inductive step:* Assume the claim holds for all $1 \le k \le T$. For every $1 \le k \le T$, since $u_k > 0$ and $v_k = -|v_k| < 0$, direct expansion of $g_{k, 1}^2 - g_{k, 2}^2$ gives
  $$
  g_{k, 1}^2 - g_{k, 2}^2 = \frac{1}{25}\Big((4 L u_k + 3\mu |v_k|)^2 - (3 L u_k - 4\mu |v_k|)^2\Big) = \frac{7}{25} L^2 u_k^2 + \frac{48}{25} L \mu u_k |v_k| - \frac{7}{25} \mu^2 v_k^2 \ge -\frac{7}{25}\|g_k\|^2.
  $$
  Summing from $k = 1$ to $T$ and applying (6.8) and (6.11) gives
  $$
  b_{T+1, 1}^2 - b_{T+1, 2}^2 = \frac{7}{25}\eta^2 L^2 + \sum_{k=1}^T (g_{k,1}^2 - g_{k,2}^2) \ge \frac{7}{25}\eta^2 L^2 - \frac{7}{25}\cdot 4 L f(z_1) > \left(\frac{7}{25} - \frac{28}{1125}\right)\eta^2 L^2 = \frac{287}{1125}\eta^2 L^2 > \frac{1}{4}\eta^2 L^2.
  $$
  Thus $b_{T+1, 1} > b_{T+1, 2}$, so $e_T = \frac{12}{25}(\alpha_{T, 2} - \alpha_{T, 1}) > 0$. Substituting $u_T > 0$, $v_T < 0$, $e_T > 0$, $1 - L a_T > 0$, and $1 - \mu d_T > 1 - \frac{1}{\kappa}$ into (6.9) yields
  $$
  u_{T+1} = (1 - L a_T) u_T + \mu e_T |v_T| > 0, \qquad -v_{T+1} = L e_T u_T + (1 - \mu d_T) |v_T| > \left(1 - \frac{1}{\kappa}\right) |v_T| > 0.
  $$
  This closes the induction for all $T \ge 1$. Combining $|v_k| \ge |v_1|(1 - \frac{1}{\kappa})^{k-1}$ with (6.10) and $\|z_k^{\mathrm{coord}}\| = \sqrt{u_k^2 + v_k^2} \ge |v_k|$ proves (6.5).

#### Proof of Part (d)
At $b_0 = \frac{12}{13}\eta L$ and $z_0 = \frac{\eta}{13}(4, 3)$, $z_0$ is an $L$-eigenvector of $H_{4/5, 3/5}$, so $g_0 = \frac{\eta L}{13}(4, 3)$ and $\|g_0\| = \frac{5}{13}\eta L$. Thus $b_1^{\mathrm{norm}} = \frac{\sqrt{144 + 25}}{13}\eta L = \eta L$ and $z_1^{\mathrm{norm}} = z_0 - \frac{1}{L}(L z_0) = (0, 0)$. For Coordinate AdaGrad, $b_{1,1} = \frac{\sqrt{144 + 16}}{13}\eta L = \frac{\sqrt{160}}{13}\eta L$, $b_{1,2} = \frac{\sqrt{144 + 9}}{13}\eta L = \frac{\sqrt{153}}{13}\eta L$, and $v_1 = -L e_0 u_0 = -\frac{12}{5}\left(\frac{1}{\sqrt{153}} - \frac{1}{\sqrt{160}}\right)\eta < 0$. $\square$

---

## 7. Honest Verification Scope Summary

All finite-dimensional algebraic identities, rank-1 `LDL^T` Gram PSD certificates, Taylor–Hendrickx–Glineur interpolation checks, exact rational witnesses, and exact zero-float rational interval-bracketed square-root trajectory certifications for Theorems 1–5 are verified independently in [`verify.py`](./verify.py) under `python3 -B -I -O -W error` with strict AST hygiene (zero floats, zero complex numbers, zero `assert`, zero `/`, zero `**`, allowlisted stdlib imports only) and fail-closed `EXPECTED_COUNTS` enforcement.

**What `verify.py` verifies vs. what rests on mathematical proof:**
- **Machine-checked in exact rational / `LDL^T` / interval arithmetic (`verify.py`):** All rank-1 `LDL^T` PEP Gram decompositions (2.10)–(2.13) and (4.6) across rational grids; exact 2D quadratic attainment of (2.4) and (2.15) with certified interval width $< 10^{-20}$; exact Brouwer box self-mapping inequalities and explicit interval-bracketed $K$-step relay trajectories ($K = 1, 2, 3, 4$) achieving $\|x_K\|^2 \ge \frac{9}{16} K \eta^2$; exact rational pre-update Pythagorean blowup (2.9); exact rational quadratic-potential and crossing-step identities (3.9)–(3.10) and piecewise-linear radical envelope (3.4); exact non-overlapping interval-bracketed trajectories certifying under-damped and over-damped regimes of Theorem 2(d), strict monotonicity and Theorem A.1 $> 3\times$ improvement in Theorem 3(b), and multi-step simultaneous non-monotonicity of Theorem 3(c); exact rational bracket and tail-enclosure verification of every step in Theorems 4 and 5 (including (5.2)–(5.6) with true infinite-horizon tail enclosures, (6.2)–(6.3) with $b_\infty^{\mathrm{norm}} < 12$, (6.10)–(6.11), exact interval-bracketed $H_{4/5, 3/5}$ multi-step trajectories across multiple $\kappa$, and Theorem 5(d)); strict `prior-art.json` schema checks using `urlsplit`; and fail-closed negative controls.
- **Analytic arguments verified by hand in `proof.md`:** Continuity/differentiation steps (monotonicity of $G(b)$ in (2.19), $h(u) = -2\ln u - (1 - u^2)$ in (2.6)), Brouwer's fixed-point theorem for arbitrary $K \ge 1$ in Theorem 1(b), the Intermediate Value Theorem for $r_{\mathrm{opt}}$ in Theorem 2(d), and all-$\kappa$/all-$k$ inductions in Theorems 1(b), 2(c), 3, 4, and 5(c).

---

## 8. References

1. **Duchi, J., Hazan, E., & Singer, Y.** (2011). *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*. Journal of Machine Learning Research, 12(61), 2121–2159.
2. **McMahan, H. B., & Streeter, M.** (2010). *Adaptive Bound Optimization for Online Convex Optimization*. COLT 2010 (`arXiv:1002.4908v2`).
3. **Taylor, A. B., Hendrickx, J. M., & Glineur, F.** (2017). *Smooth Strongly Convex Interpolation and Exact Worst-Case Performance of First-Order Methods*. Mathematical Programming, 161, 307–345 (`arXiv:1502.05666`).
4. **Li, X., & Orabona, F.** (2019). *On the Convergence of Stochastic Gradient Descent with Adaptive Stepsizes*. AISTATS 2019 (`arXiv:1805.08114v3`).
5. **Ward, R., Wu, X., & Bottou, L.** (2019/2020). *AdaGrad stepsizes: Sharp convergence over nonconvex landscapes*. ICML 2019 / JMLR, 21(219), 1–30 (`arXiv:1806.01811v8`).
6. **Xie, Y., Wu, X., & Ward, R.** (2020). *Linear Convergence of Adaptive Stochastic Gradient Descent*. AISTATS 2020 (`arXiv:1908.10525v2`).
7. **Ene, A., Nguyen, H. L., & Vladu, A.** (2021). *Adaptive Gradient Methods for Constrained Convex Optimization and Variational Inequalities*. AAAI 2021 (`arXiv:2007.08840v3`).
8. **Traoré, C., & Pauwels, E.** (2021). *Sequential convergence of AdaGrad algorithm for smooth convex optimization*. Operations Research Letters, 49(4), 452–458 (`arXiv:2011.12341v3`, DOI `10.1016/j.orl.2021.04.011`).
9. **Faw, M., Tziotis, I., Caramanis, C., Mokhtari, A., Shakkottai, S., & Ward, R.** (2022). *The Power of Adaptivity in SGD: Self-Tuning Step Sizes with Unbounded Gradients and Affine Variance*. COLT 2022 (`arXiv:2202.05791v2`).
10. **Liu, Z., Nguyen, T. D., Ene, A., & Nguyen, H. L.** (2023). *On the Convergence of AdaGrad(Norm) on $\mathbb{R}^d$: Beyond Convexity, Non-Asymptotic Rate and Acceleration*. ICLR 2023 (`arXiv:2209.14827v4`).
11. **Attia, A., & Koren, T.** (2023). *SGD with AdaGrad Stepsizes: Full Adaptivity with High Probability to Unknown Parameters, Unbounded Gradients and Affine Variance*. COLT 2023 (`arXiv:2302.08783v2`).
12. **Collins-Woodfin, E., Seroussi, I., García Malaxechebarría, B., Mackenzie, A. W., Paquette, E., & Paquette, C.** (2024). *The High Line: Exact Risk and Learning Rate Curves of Stochastic Adaptive Learning Rate Algorithms* (`arXiv:2405.19585v2`).
13. **Jiang, R., Maladkar, D., & Mokhtari, A.** (2024). *Provable Complexity Improvement of AdaGrad over SGD: Upper and Lower Bounds in Stochastic Non-Convex Optimization* (`arXiv:2406.04592v3`).
14. **Liu, Y., Pan, R., & Zhang, T.** (2024). *AdaGrad under Anisotropic Smoothness* (`arXiv:2406.15244v2`).
15. **Jin, R., & Wang, X.** (2026). *Long-Run Dynamics of AdaGrad-Norm: Trajectory Stability and Asymptotic Stationarity* (`arXiv:2601.01853v2`).
16. **Preobrazhenskaia, M., Sidorov, M., Preobrazhenskii, I., & Gorbunov, E.** (2026). *Last Iterate Convergence of AdaGrad-Norm for Convex Non-Smooth Optimization* (`arXiv:2604.10728v1`; projected, bounded-subgradient, horizon-tuned setting).
17. **Mazumder, A., Mohd, A., Rawat, H., Roy, A., Baranwal, M., & Rathore, P.** (2026). *Why Clipping Matters in AdaGrad? Toward a High-Probability Theory under Generalized Smoothness* (`arXiv:2609.30276v1`).
18. **Ou, W., & Wang, X.** (2026). *Revisiting AdaGrad in Stochastic Convex Optimization: Last Iterates, High Probability, and Lower Bounds* (`arXiv:2609.32729v1`).
19. **Forsythe, G. E., & Straus, E. G.** (1955). *On Best Conditioned Matrices*. Proceedings of the American Mathematical Society, 6(3), 340–345 (`doi:10.1090/S0002-9939-1955-0069585-4`).
20. **Polyak, B. T.** (1987). *Introduction to Optimization*. Optimization Software, New York.
21. **Drori, Y., & Teboulle, M.** (2014). *Performance of First-Order Methods for Smooth Convex Minimization: A Novel Approach*. Mathematical Programming, 145, 451–482 (`arXiv:1206.3209`).
22. **Défossez, A., Bottou, L., Bach, F., & Usunier, N.** (2022). *A Simple Convergence Proof of Adam and Adagrad*. Transactions on Machine Learning Research (`arXiv:2003.02395`).
23. **Zamani, M., & Glineur, F.** (2023). *Exact Convergence Rate of the Last Iterate in Subgradient Methods* (`arXiv:2307.11134`).
