# Exact KL Contraction Phase Transitions, Quantitative Semigroup Bounds, and Sharpening of $f_\alpha$-Divergence Contraction for Moment-Constrained Additive-Noise Channels

**Primary Anchor:** Y. Polyanskiy and Y. Wu, *"Dissipation of Information in Channels With Input Constraints"*, *IEEE Transactions on Information Theory*, Vol. 62, No. 1, pp. 35–55, Jan. 2016 (online 2015; DOI `10.1109/TIT.2015.2482978`; `arXiv:1405.3629v3`; 114 live OpenAlex citations as of 2026-12-04), **Section 3.2, Theorem 9, and Remark 6**.

---

## 1. Executive Summary

Polyanskiy and Wu (2016) introduced the nonlinear $f$-divergence contraction curve $F_f(t)$ for input-constrained channels and analyzed the Rényi-monotone family $f_\alpha$ on the scalar AWGN channel $Y = X + Z$ ($Z \sim \mathcal{N}(0, 1)$) under the average $p$-th moment constraint $\mathcal{G}_{a,p} = \{(P, Q) : \mathbb{E}_P[|X|^p] + \mathbb{E}_Q[|X|^p] \le 2a\}$. Their Theorem 9 and Remark 6(2) established that for $p = 2$:
- $F_{f_\alpha}(t) = t$ for all $t > 0$ when $\alpha > 1$ (and similarly for all $p > 2$);
- $F_{\mathrm{KL}}(t) = t$ for $t < a/8$ when $\alpha = 1$ (KL divergence); and
- an explicit contraction bound Eq. (74) for $\alpha \in (0, 1)$,
while explicitly leaving open (**Remark 6(2)**) whether $F_{\mathrm{KL}}(t) = t$ holds in a neighborhood of $t = 0$ for the $p$-th moment constraint with $p > 2$.

We resolve the explicit open question in **Remark 6(2)** ($p > 2$), refine **Theorem 9(2)** by establishing the exact sharp critical phase transition at $p = 2$, diagnose and sharpen the non-triviality loss in **Theorem 9(1)** Eq. (74)/(77), and extend the entire phase diagram to isotropic $\mathbb{R}^d$ exponential-power additive noise $f_Z(z) = C_{\beta, \lambda, d} e^{-\lambda \|z\|_2^\beta}$ ($\beta \ge 1$):

1. **Theorem 1 (Non-Triviality Analysis & Sharpening of Theorem 9(1), $\alpha \in (0, 1)$):** In deriving Eq. (77) of Polyanskiy & Wu (2016, §3.2, pp. 18–19), the valid upper bound relaxes the small-$E_\gamma$ integral coefficient from $2\mathsf{Q}(\sqrt{a/\delta})$ to $1$, which sacrifices strict contraction: **every** $\delta \in (0, 1)$ in their infimum bound—including the published explicit bound Eq. (74) for every $\epsilon > 0$—is **strictly greater than $t$** (causing the infimum over $\delta \in (0, 1)$ to collapse identically to the trivial DPI $t$) on a neighborhood of $t = 0$, and on the entire domain $t \in (0, 1)$ whenever $a \ge 2\alpha/e$. Retaining the exact smaller coefficient $2\mathsf{Q}(\cdot)$ sharpens Eq. (77) to restore strict contraction, and combining it with the tightened small-$E_\gamma$ tail bound (Lemma 1(3), reducing the leading coefficient from $1 + \alpha - \alpha^2$ to $1$) yields a genuinely strict contraction bound $F_{f_\alpha}(t; a, p) \le t\big(1 - \mathsf{Q}(a^{1/p}\sigma^{-1}(2/t)^{1/(p\alpha)})\big) < t$ for every $d \ge 1, \sigma > 0, p \ge 1, a > 0, \alpha \in (0, 1), t \in (0, 1)$.
2. **Theorem 2 (Resolution of the Open Question in Remark 6(2), $p > 2$):** For every $d \ge 1, \sigma > 0, p > 2, a > 0$:
   - **(a) Strict contraction & extremal attainment:** $(P, Q) \mapsto D(P * \mathcal{N}(0, \sigma^2 I_d) \| Q * \mathcal{N}(0, \sigma^2 I_d))$ is sequentially weakly continuous on the weakly compact set $\mathcal{G}_{a, p}$, so $F_{\mathrm{KL}}(t; a, p)$ is attained by an extremal pair $(P^*, Q^*) \in \mathcal{G}_{a, p}$ and satisfies **$F_{\mathrm{KL}}(t; a, p) < t$ strictly for every $t > 0$**.
   - **(b) Explicit non-asymptotic quantitative bound:** Splitting the Gaussian channel via the convolution semigroup $\mathcal{N}(0, \sigma^2 I_d) = \mathcal{N}(0, \frac{\sigma^2}{2} I_d) * \mathcal{N}(0, \frac{\sigma^2}{2} I_d)$ yields a closed-form strict bound $F_{\mathrm{KL}}(t; a, p) \le t\big(1 - \mathsf{Q}(\frac{\sqrt{2}}{\sigma}(\widetilde{a} S(1+\log S))^{1/p})\big) < t$ valid for all $t > 0$, whose argument scales as $\Theta(t^{-1/(p-2)}(\log(1/t))^{1/p})$ as $t \downarrow 0$ (blowing up at the exact critical exponent $p \downarrow 2$).
   - **(c) Nonlinear-vs-linear separation:** Despite strict nonlinear contraction at every $t > 0$, the linear SDPI constant remains unity: $\lim_{t \downarrow 0} F_{\mathrm{KL}}(t; a, p) / t = 1$ (matching Calmon, Polyanskiy, & Wu 2018's observation that $\eta_{\mathrm{KL}} = 1$ under moment constraints), with explicit stretched-exponential upper bound on the contraction gap $t - F_{\mathrm{KL}}(t; a, p) \le O(t \exp(-c t^{-2/p}))$ (equivalently, lower bound $F_{\mathrm{KL}}(t; a, p) \ge t(1 - O(\exp(-c t^{-2/p})))$).
3. **Theorem 3 (Refinement of Theorem 9(2): Exact Sharp Critical Phase Transition at $p = 2$):** Under Polyanskiy & Wu's sum constraint $\mathcal{G}_{a, 2}$ on $\mathbb{R}^d$ with $Z \sim \mathcal{N}(0, \sigma^2 I_d)$:
   $$F_{\mathrm{KL}}(t; a, 2) = t \quad \Longleftrightarrow \quad 0 \le t \le \frac{a}{\sigma^2}.$$
   Asymmetric thresholding $y_1 \ge c b$ ($c \uparrow 1$) refines Theorem 9(2)'s $t < a/8$ by an exact **$8\times$** (for $\sigma = 1$) and closes the boundary $t = a/\sigma^2$; spatial-truncation rigidity plus tail second-moment energy conservation proves $F_{\mathrm{KL}}(t; a, 2) < t$ strictly for every $t > a/\sigma^2$. Globally, $F_{\mathrm{KL}}(t; a, 2) < 2a/\sigma^2$ strictly for every finite $t \ge 0$ (strengthening the product-coupling upper bound of Wang, Gao, & Calmon 2021/2023) while $\lim_{t \to \infty} F_{\mathrm{KL}}(t; a, 2) = 2a/\sigma^2$. Under the separate constraint $\widetilde{\mathcal{G}}_{a, 2} = \{\mathbb{E}_P[\|X\|_2^2] \le a,\; \mathbb{E}_Q[\|X\|_2^2] \le a\}$, the exact critical threshold is $t^\star_{\mathrm{sep}} = a/(2\sigma^2)$ while the asymptotic ceiling remains $2a/\sigma^2$.
4. **Theorem 4 (Universal $(p, \beta)$ Trichotomy & Exact Closed-Form Laplace Curve):** For exponential-power additive noise $f_Z(z) = C_{\beta, \lambda, d} e^{-\lambda \|z\|_2^\beta}$ ($\beta \ge 1, \lambda > 0$) under $\mathcal{G}_{a, p}$ ($p > 0$):
   - $0 < p < \beta$: $F_{\mathrm{KL}}(t; a, p) = t$ for all $t \in [0, \infty)$;
   - $p = \beta$: $F_{\mathrm{KL}}(t; a, \beta) = t \iff 0 \le t \le 2a\lambda$;
   - $p > \beta$: $F_{\mathrm{KL}}(t; a, p) < t$ strictly for all $t > 0$ (attained), while $\lim_{t \downarrow 0} F_{\mathrm{KL}}(t; a, p)/t = 1$.
   In particular, for scalar Laplace noise ($\beta = 1, d = 1, p = 1$), combining the known scalar translate KL formula (Mironov 2017, Proposition 6 as $\alpha \to 1$; Wang, Gao, & Calmon 2021/2023, Appendix B.3 and Lemma 4) with the critical threshold $t^\star = 2a\lambda$ shows that the critical threshold equals the global ceiling, yielding the **exact closed-form curve** $F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(t; a, 1) = \min(t, 2a\lambda)$ on all of $[0, \infty)$.

---

## 2. Preliminaries and Exact Conventions

Throughout this paper, $\log$ denotes the natural logarithm (so KL divergence is measured in nats), matching Polyanskiy & Wu (2016, Theorem 9). Let $\mathcal{P}(\mathbb{R}^d)$ be the space of Borel probability measures on $\mathbb{R}^d$ ($d \ge 1$) equipped with the Euclidean norm $\|\cdot\|_2$ and the topology of weak convergence.

For $p > 0$ and $a > 0$, define the Polyanskiy–Wu sum-constrained pair set (Eq. (34) of `arXiv:1405.3629v3`) and its separate-constraint counterpart:
$$\mathcal{G}_{a, p} \triangleq \Big\{(P, Q) \in \mathcal{P}(\mathbb{R}^d)^2 : \mathbb{E}_P[\|X\|_2^p] + \mathbb{E}_Q[\|X\|_2^p] \le 2a\Big\},$$
$$\widetilde{\mathcal{G}}_{a, p} \triangleq \Big\{(P, Q) \in \mathcal{P}(\mathbb{R}^d)^2 : \mathbb{E}_P[\|X\|_2^p] \le a,\; \mathbb{E}_Q[\|X\|_2^p] \le a\Big\} \subset \mathcal{G}_{a, p}.$$

For any convex function $f : (0, \infty) \to \mathbb{R}$ with $f(1) = 0$ (extended continuously to $f(0) := \lim_{u \downarrow 0} f(u) \in (-\infty, \infty]$ and $f'(\infty) := \lim_{u \to \infty} f(u)/u \in (-\infty, \infty]$), the Csiszár $f$-divergence is
$$D_f(P \| Q) \triangleq \int_{\mathbb{R}^d} f\!\left(\frac{dP_a}{dQ}\right) dQ + f'(\infty) P_s(\mathbb{R}^d),$$
where $P = P_a + P_s$ is the Lebesgue decomposition of $P$ with respect to $Q$ ($P_a \ll Q$, $P_s \perp Q$). We specialize to the family of Polyanskiy & Wu (2016, Eq. (73)):
$$f_\alpha(x) = \begin{cases} 1 - x^\alpha, & \alpha \in (0, 1), \\ x \log x, & \alpha = 1, \\ x^\alpha - 1, & \alpha > 1. \end{cases}$$
For $\alpha = 1$, $D_{f_1}(P \| Q) = D(P \| Q)$ is the Kullback–Leibler divergence; for $\alpha \in (0, 1)$, $D_{f_\alpha}(P \| Q) = 1 - \int (dP/d\nu)^\alpha (dQ/d\nu)^{1-\alpha} d\nu \in [0, 1]$ (for any dominating measure $\nu \gg P + Q$). For Bernoulli distributions $\mathrm{Bern}(u)$ and $\mathrm{Bern}(v)$ with $u, v \in (0, 1)$, we write $d(u \| v) := u \log(u/v) + (1-u)\log((1-u)/(1-v))$.

For an additive-noise channel $P_{Y|X}(\cdot \mid x) = \mu_Z(\cdot - x)$ with noise law $\mu_Z \in \mathcal{P}(\mathbb{R}^d)$, the output laws are convolutions $P * \mu_Z$ and $Q * \mu_Z$. We denote $\mathcal{N}_\sigma := \mathcal{N}(0, \sigma^2 I_d)$ ($\sigma > 0$) with density $\varphi_\sigma(z) = (2\pi \sigma^2)^{-d/2} \exp(-\|z\|_2^2 / (2\sigma^2))$, and write $\mathsf{Q}(u) := \frac{1}{\sqrt{2\pi}} \int_u^\infty e^{-s^2/2} ds$ for the standard Gaussian tail function. The nonlinear $f$-divergence contraction curve (Polyanskiy & Wu 2016, Eq. (71)) is
$$F_f(t; a, p) \triangleq \sup\Big\{ D_f(P * \mu_Z \,\|\, Q * \mu_Z) : (P, Q) \in \mathcal{G}_{a, p},\; D_f(P \| Q) \le t \Big\}, \qquad t \ge 0.$$
We write $F_{\mathrm{KL}}(t; a, p) := F_{f_1}(t; a, p)$ and $F_{\mathrm{TV}}(t; a, p)$ for total variation $\mathrm{TV}(P, Q) = \frac{1}{2}\int |dP - dQ|$. By the data-processing inequality (DPI), $0 \le F_f(t; a, p) \le t$ for all $t \ge 0$, and $t \mapsto F_f(t; a, p)$ is nondecreasing on $[0, \infty)$. Following Polyanskiy & Wu (2016, Section 3.2), the channel **contracts** $D_f$ under $\mathcal{G}_{a, p}$ if $F_f(t; a, p) < t$ for all $t$ in a punctured neighborhood $(0, t_0)$ of zero.

For $\gamma \ge 0$, the hockey-stick divergence (Polyanskiy & Wu 2016, Eq. (62)) is
$$E_\gamma(P \| Q) \triangleq \frac{1}{2} \int |dP - \gamma dQ| - \frac{1}{2}|1 - \gamma| = \begin{cases} \int (\gamma dQ - dP)_+, & 0 \le \gamma \le 1, \\ \int (dP - \gamma dQ)_+, & \gamma \ge 1. \end{cases}$$

---

## 3. Core Technical Lemmas

### Lemma 1 (Exact $E_\gamma$ Representation and Small-$E_\gamma$ Tail Bounds)
Let $P, Q \in \mathcal{P}(\mathbb{R}^d)$.
1. **(Integral representation; Cohen–Kemperman–Zbăganu 1998, Cor. 3.7; Polyanskiy & Wu 2016, Eq. (72)):** For every $\alpha \in (0, 1)$,
   $$D_{f_\alpha}(P \| Q) = \alpha(1 - \alpha) \int_0^\infty E_\gamma(P \| Q)\, \gamma^{\alpha - 2}\, d\gamma,$$
   and for KL divergence ($\alpha = 1$),
   $$D(P \| Q) = \int_0^\infty \frac{E_\gamma(P \| Q)}{\gamma}\, d\gamma \in [0, \infty].$$
2. **(Universal bounds on $E_\gamma$):** For all $\gamma \ge 0$, $0 \le E_\gamma(P \| Q) \le \min(\gamma, 1)$.
3. **(Small-$E_\gamma$ integral bounds):** For every $\alpha \in (0, 1)$ and every $\delta \in (0, 1]$,
   $$\alpha(1 - \alpha) \int_0^\infty E_\gamma(P \| Q)\, \gamma^{\alpha - 2}\, \mathbf{1}_{\{E_\gamma(P \| Q) \le \delta\}}\, d\gamma \le (1 - \alpha)\delta^\alpha + \alpha\delta \le \delta^\alpha.$$
   In particular, for any fixed $\delta \in (0, 1)$ the tighter bound $(1 - \alpha)\delta^\alpha + \alpha\delta < \delta^\alpha$ holds strictly (with $(1 - \alpha)\delta^\alpha$ attained by mutually singular $P \perp Q$, showing sharpness of the leading coefficient $1 - \alpha$ as $\delta \downarrow 0$), whereas the uniform constant $1$ in $\delta^\alpha$ over $\delta \in (0, 1]$ is sharp at the endpoint $\delta = 1$ (attained by $P \perp Q$, where $D_{f_\alpha}(P \| Q) = 1$).
   Moreover, for KL divergence ($\alpha = 1$), every $\delta \in (0, 1)$, and every $\Lambda > \delta$,
   $$\int_0^\Lambda \frac{E_\gamma(P \| Q)}{\gamma}\, \mathbf{1}_{\{E_\gamma(P \| Q) \le \delta\}}\, d\gamma \le \delta\left(1 + \log\frac{\Lambda}{\delta}\right).$$

*Proof.* Let $P = P_a + P_s$ with $r = dP_a/dQ \ge 0$ and $s_0 = P_s(\mathbb{R}^d) \in [0, 1]$. For $\gamma \in [0, 1]$, $E_\gamma(P\|Q) = \int (\gamma - r)_+ dQ \le \int \gamma dQ = \gamma$; for $\gamma \ge 1$, $E_\gamma(P\|Q) = s_0 + \int (r - \gamma)_+ dQ \le s_0 + \int r dQ = 1$. This proves (2). For (1), Tonelli's theorem gives for any $C^2$ convex $f$ with $f(1)=0$ and $f'' \ge 0$:
$$\int_0^\infty E_\gamma(P\|Q) f''(\gamma)\, d\gamma = \int_{\{r < 1\}} \left(\int_r^1 (\gamma - r) f''(\gamma)\, d\gamma\right) dQ + \int_{\{r > 1\}} \left(\int_1^r (r - \gamma) f''(\gamma)\, d\gamma\right) dQ + s_0 \int_1^\infty f''(\gamma)\, d\gamma.$$
Integration by parts evaluates the first two inner integrals to $f(r) - f'(1)(r - 1)$, and $\int_1^\infty f''(\gamma)\, d\gamma = f'(\infty) - f'(1)$. Since $\int (r - 1) dQ = -s_0$, the $f'(1)$ terms cancel identically: $-f'(1)(-s_0) - s_0 f'(1) = 0$. Taking $f = f_\alpha$ ($\alpha \in (0,1)$, where $f_\alpha'(\infty)=0$) and $f = f_1$ ($f_1'(\infty) = +\infty$, with $0 \cdot \infty = 0$ if $s_0 = 0$) yields (1).

For (3) with $\alpha \in (0, 1)$, write $g(\gamma) := E_\gamma(P \| Q)$ and split $(0, \infty) = (0, 1] \cup (1, \infty)$. On $[0, 1]$, $g(\gamma) = \int (\gamma - r)_+ dQ$ is continuous, nondecreasing, and convex with $g(0) = 0$ and $g(\gamma) \le \gamma$. Set $\gamma_0 := \sup\{\gamma \in [0, 1] : g(\gamma) \le \delta\} \in [\delta, 1]$ (since $g(\delta) \le \delta$). By continuity and monotonicity, $g(\gamma_0) \le \delta$ and $\{g \le \delta\} \cap (0, 1] = (0, \gamma_0]$; by convexity on $[0, \gamma_0]$ with $g(0) = 0$, $g(\gamma) \le \frac{g(\gamma_0)}{\gamma_0}\gamma \le \frac{\delta}{\gamma_0}\gamma$ for all $\gamma \in [0, \gamma_0]$. Since $\alpha - 1 < 0$ and $\gamma_0 \ge \delta$,
$$\alpha(1 - \alpha)\int_0^1 g(\gamma) \gamma^{\alpha - 2}\mathbf{1}_{\{g(\gamma) \le \delta\}}\, d\gamma \le \alpha(1 - \alpha)\frac{\delta}{\gamma_0}\int_0^{\gamma_0} \gamma^{\alpha - 1}\, d\gamma = (1 - \alpha)\delta \gamma_0^{\alpha - 1} \le (1 - \alpha)\delta^\alpha.$$
On $(1, \infty)$, bounding $g(\gamma)\mathbf{1}_{\{g(\gamma) \le \delta\}} \le \delta$ gives
$$\alpha(1 - \alpha)\int_1^\infty g(\gamma) \gamma^{\alpha - 2}\mathbf{1}_{\{g(\gamma) \le \delta\}}\, d\gamma \le \alpha(1 - \alpha)\delta \int_1^\infty \gamma^{\alpha - 2}\, d\gamma = \alpha\delta.$$
Adding the two pieces yields $(1 - \alpha)\delta^\alpha + \alpha\delta \le \delta^\alpha$, with strict inequality for every $\delta \in (0, 1)$ since $\delta < \delta^\alpha$. (Note that the elementary split $(0, \delta] \cup (\delta, \infty)$ without convexity directly gives $\alpha(1-\alpha)(\frac{\delta^\alpha}{\alpha} + \frac{\delta^\alpha}{1-\alpha}) = \delta^\alpha$.) For mutually singular $P \perp Q$, $g(\gamma) = \min(\gamma, 1)$, so the left-hand side equals $(1 - \alpha)\delta^\alpha$ for $\delta \in (0, 1)$ and equals $1 = 1^\alpha$ at $\delta = 1$.
For KL ($\alpha = 1$) on $(0, \Lambda)$ with $\Lambda > \delta$:
$$\int_0^\Lambda \frac{E_\gamma}{\gamma}\mathbf{1}_{\{E_\gamma \le \delta\}}\, d\gamma \le \int_0^\delta 1\, d\gamma + \int_\delta^\Lambda \frac{\delta}{\gamma}\, d\gamma = \delta + \delta\log\frac{\Lambda}{\delta}. \qquad \square$$

---

### Lemma 2 (Strict Data-Processing Inequality for Strictly Positive Kernels)
Let $\mu_Z \in \mathcal{P}(\mathbb{R}^d)$ have a Borel density $f_Z : \mathbb{R}^d \to (0, \infty)$ that is strictly positive everywhere on $\mathbb{R}^d$. If $P, Q \in \mathcal{P}(\mathbb{R}^d)$ satisfy $0 < D(P \| Q) < \infty$, then
$$D(P * \mu_Z \,\|\, Q * \mu_Z) < D(P \| Q).$$

*Proof.* Since $0 < D(P \| Q) < \infty$, we have $P \ll Q$ with Radon–Nikodym derivative $r := dP/dQ \in L^1(Q)$, and $r$ is not $Q$-a.s. constant (otherwise $r = 1$ $Q$-a.s. and $D(P\|Q) = 0$). Let $p(y) = \int f_Z(y-x) P(dx)$ and $q(y) = \int f_Z(y-x) Q(dx)$ be the Lebesgue densities of $P * \mu_Z$ and $Q * \mu_Z$. Because $f_Z > 0$ everywhere, $q(y) \in (0, \infty)$ for Lebesgue-a.e. $y \in \mathbb{R}^d$ (indeed $\int q(y) dy = 1$). On the full-measure set $\Omega := \{y \in \mathbb{R}^d : 0 < q(y) < \infty\}$, define the posterior probability measure
$$Q_{X|Y=y}(dx) := \frac{f_Z(y - x)}{q(y)}\, Q(dx).$$
Since $f_Z(y-x)/q(y) > 0$ for all $x \in \mathbb{R}^d$, $Q_{X|Y=y}$ is mutually absolutely continuous with $Q$ for every $y \in \Omega$, so $r$ is not $Q_{X|Y=y}$-a.s. constant. Moreover, $\frac{p(y)}{q(y)} = \int r(x)\, Q_{X|Y=y}(dx) = \mathbb{E}_{Q_{X|Y=y}}[r(X)]$.

Define the nonnegative strictly convex function $\tilde{\psi}(u) := u \log u - u + 1 \ge 0$ on $[0, \infty)$ (with $0 \log 0 := 0$). By Tonelli's theorem,
$$\int_\Omega q(y)\, \mathbb{E}_{Q_{X|Y=y}}[\tilde{\psi}(r(X))]\, dy = \int_{\mathbb{R}^d} \tilde{\psi}(r(x)) \left(\int_{\mathbb{R}^d} f_Z(y - x)\, dy\right) Q(dx) = D(P \| Q) < \infty.$$
Hence $\mathbb{E}_{Q_{X|Y=y}}[\tilde{\psi}(r(X))] < \infty$ for Lebesgue-a.e. $y \in \Omega$. At every such $y$, strict convexity of $\tilde{\psi}$ and non-constancy of $r$ under $Q_{X|Y=y}$ give strict Jensen's inequality:
$$\Delta(y) := \mathbb{E}_{Q_{X|Y=y}}[\tilde{\psi}(r(X))] - \tilde{\psi}\!\left(\frac{p(y)}{q(y)}\right) > 0.$$
Since $q(y) > 0$ and $\Delta(y) > 0$ for Lebesgue-a.e. $y \in \mathbb{R}^d$, integrating against $q(y) dy$ yields
$$D(P \| Q) - D(P * \mu_Z \,\|\, Q * \mu_Z) = \int_\Omega q(y)\, \Delta(y)\, dy > 0. \qquad \square$$

---

### Lemma 3 (Exponential-Power Density Envelope and Exact Tail Bound)
Fix $d \ge 1$, $\beta \ge 1$, $\lambda > 0$, and let $\mu_Z \in \mathcal{P}(\mathbb{R}^d)$ have density $f_Z(z) = C_{\beta, \lambda, d} e^{-\lambda \|z\|_2^\beta}$, where $C_{\beta, \lambda, d}^{-1} = \int_{\mathbb{R}^d} e^{-\lambda \|z\|_2^\beta}\, dz \in (0, \infty)$.
1. **(Convexity envelope):** For all $A, B \ge 0$: if $\beta = 1$, then $(A + B)^1 = A + B$; if $\beta > 1$ and $\delta > 0$, then
   $$(A + B)^\beta \le (1 + \delta)^{\beta - 1} A^\beta + \left(1 + \frac{1}{\delta}\right)^{\beta - 1} B^\beta.$$
2. **(Pointwise log-likelihood bound):** Let $P, Q \in \mathcal{P}(\mathbb{R}^d)$ have $m_{\beta, Q} := \mathbb{E}_Q[\|X\|_2^\beta] < \infty$, and let $p = P * f_Z$, $q = Q * f_Z$. Then for all $y \in \mathbb{R}^d$:
   - In the Gaussian case ($\beta = 2, \lambda = \frac{1}{2\sigma^2}$), letting $\mu_Q := \mathbb{E}_Q[X]$ and $m_{2, Q} := \mathbb{E}_Q[\|X\|_2^2]$:
     $$\log\frac{p(y)}{q(y)} \le \frac{\|y\|_2^2}{2\sigma^2} - \frac{\langle y, \mu_Q\rangle}{\sigma^2} + \frac{m_{2, Q}}{2\sigma^2} \le \frac{\|y\|_2^2}{\sigma^2} + \frac{m_{2, Q}}{\sigma^2}.$$
   - For general $\beta \ge 1$ and any $\varepsilon > 0$, defining $K(\beta, \varepsilon) := 1$ if $\beta = 1$ and $K(\beta, \varepsilon) := \big(1 + ((1+\varepsilon)^{1/(\beta-1)} - 1)^{-1}\big)^{\beta - 1}$ if $\beta > 1$:
     $$\log\frac{p(y)}{q(y)} \le \lambda(1 + \varepsilon)\|y\|_2^\beta + \lambda K(\beta, \varepsilon)\, m_{\beta, Q}.$$
   Consequently, the nonnegative KL integrand $h(y) := p(y)\log\frac{p(y)}{q(y)} - p(y) + q(y) \ge 0$ satisfies $0 \le h(y) \le q(y) + p(y)\big(\lambda(1+\varepsilon)\|y\|_2^\beta + \lambda K(\beta, \varepsilon) m_{\beta, Q}\big)$ everywhere on $\mathbb{R}^d$.
3. **(Exact exponential-power tail bound):** For every $\eta \in (0, 1)$ and every $u \ge 0$,
   $$\mathbb{P}(\langle Z, e_1\rangle \ge u) \le \mathbb{P}(\|Z\|_2 \ge u) \le \eta^{-d/\beta} \exp\!\big(-(1 - \eta)\lambda u^\beta\big).$$

*Proof.* For (1) with $\beta > 1$, write $A + B = \frac{1}{1+\delta}((1+\delta)A) + \frac{\delta}{1+\delta}(\frac{1+\delta}{\delta}B)$ and apply convexity of $u \mapsto u^\beta$ on $[0, \infty)$. For (2), $p(y) = \int f_Z(y-x) P(dx) \le C_{\beta, \lambda, d}$ everywhere, while Jensen's inequality on the concave logarithm gives
$$\log q(y) = \log\left(C_{\beta, \lambda, d} \int e^{-\lambda \|y - x\|_2^\beta} Q(dx)\right) \ge \log C_{\beta, \lambda, d} - \lambda \int \|y - x\|_2^\beta Q(dx).$$
Expanding $\|y - x\|_2^2 = \|y\|_2^2 - 2\langle y, x\rangle + \|x\|_2^2 \le 2\|y\|_2^2 + 2\|x\|_2^2$ gives the Gaussian formula; applying $\|y - x\|_2^\beta \le (\|y\|_2 + \|x\|_2)^\beta$ and (1) with $(1+\delta)^{\beta - 1} = 1 + \varepsilon$ gives the general-$\beta$ formula. Since $u\log u - u + 1 \ge 0$ for all $u \ge 0$ and $-p(y) \le 0$, $0 \le h(y) \le q(y) + p(y)\log(p(y)/q(y))$.

For (3), in spherical coordinates ($\omega_{d-1}$ the surface area of $S^{d-1}$), since $r \mapsto e^{-(1-\eta)\lambda r^\beta}$ is nonincreasing on $[0, \infty)$:
$$\mathbb{P}(\|Z\|_2 \ge u) = C_{\beta, \lambda, d}\, \omega_{d-1} \int_u^\infty r^{d-1} e^{-(1-\eta)\lambda r^\beta} e^{-\eta\lambda r^\beta}\, dr \le e^{-(1-\eta)\lambda u^\beta} C_{\beta,\lambda,d}\,\omega_{d-1}\int_0^\infty r^{d-1} e^{-\eta\lambda r^\beta}\, dr.$$
Substituting $s = \eta^{1/\beta} r$ evaluates $C_{\beta,\lambda,d}\omega_{d-1}\int_0^\infty r^{d-1} e^{-\eta\lambda r^\beta}\, dr = \eta^{-d/\beta} \int_{\mathbb{R}^d} f_Z(z)\, dz = \eta^{-d/\beta}$. $\square$

---

### Lemma 4 (Weak Continuity on $p > \beta$ and Spatial-Truncation Rigidity)
Let $\mu_Z$ have exponential-power density $f_Z(z) = C_{\beta, \lambda, d} e^{-\lambda \|z\|_2^\beta}$ ($\beta \ge 1, \lambda > 0$).
1. **(Sequential weak continuity for $p > \beta$):** Fix $p > \beta$ and $a > 0$. If $(P_n, Q_n) \in \mathcal{G}_{a, p}$ converges weakly to $(P, Q) \in \mathcal{P}(\mathbb{R}^d)^2$, then $(P, Q) \in \mathcal{G}_{a, p}$ and
   $$\lim_{n \to \infty} D(P_n * \mu_Z \,\|\, Q_n * \mu_Z) = D(P * \mu_Z \,\|\, Q * \mu_Z) < \infty.$$
2. **(Spatial-truncation rigidity for all $p > 0$):** Fix $p > 0$, $a > 0$, and $t \in [0, \infty)$. Suppose $(P_n, Q_n) \in \mathcal{G}_{a, p}$ converges weakly to $(P, Q)$, satisfies $D(P_n \| Q_n) \le t$ for all $n$, and satisfies
   $$\lim_{n \to \infty} \big(D(P_n \| Q_n) - D(P_n * \mu_Z \,\|\, Q_n * \mu_Z)\big) = 0.$$
   Then $P = Q$.

*Proof.*
**(1)** By Fatou's lemma for the continuous nonnegative function $\|x\|_2^p$, $\mathbb{E}_P[\|X\|_2^p] + \mathbb{E}_Q[\|X\|_2^p] \le \liminf_{n\to\infty}(\mathbb{E}_{P_n}[\|X\|_2^p] + \mathbb{E}_{Q_n}[\|X\|_2^p]) \le 2a$, so $(P, Q) \in \mathcal{G}_{a, p}$. By Hölder's inequality, $m_{\beta, Q_n} := \mathbb{E}_{Q_n}[\|X\|_2^\beta] \le (2a)^{\beta/p}$ uniformly in $n$, and by convexity of $u \mapsto u^p$ ($p > \beta \ge 1$), $\mathbb{E}_{P_n * \mu_Z}[\|Y\|_2^p] \le 2^{p-1}(2a + \mathbb{E}[\|Z\|_2^p]) =: M_p < \infty$ uniformly in $n$ (and likewise for $Q_n * \mu_Z$ and $P * \mu_Z$).

Let $p_n = P_n * f_Z$, $q_n = Q_n * f_Z$, $p = P * f_Z$, $q = Q * f_Z$, and define the nonnegative integrands $h_n(y) := p_n(y)\log\frac{p_n(y)}{q_n(y)} - p_n(y) + q_n(y) \ge 0$ and $h(y) := p(y)\log\frac{p(y)}{q(y)} - p(y) + q(y) \ge 0$, so $\int_{\mathbb{R}^d} h_n = D(P_n * \mu_Z \| Q_n * \mu_Z)$ and $\int_{\mathbb{R}^d} h = D(P * \mu_Z \| Q * \mu_Z)$.
Since $f_Z \in C_0(\mathbb{R}^d)$ is bounded and uniformly continuous, the family $\{x \mapsto f_Z(y - x) : y \in B_R\}$ on any compact ball $B_R := \{y \in \mathbb{R}^d : \|y\|_2 \le R\}$ ($R > 0$) is uniformly bounded and equicontinuous, so weak convergence $P_n \Rightarrow P, Q_n \Rightarrow Q$ implies $p_n \to p$ and $q_n \to q$ uniformly on $B_R$. Moreover, by Lemma 3(2) (with $\varepsilon = 1$), $\log q_n(y) \ge \log C_{\beta, \lambda, d} - 2\lambda R^\beta - \lambda K(\beta, 1)(2a)^{\beta/p}$ uniformly on $B_R$, so $q_n$ and $q$ are uniformly bounded away from $0$ on $B_R$. Thus $h_n \to h$ uniformly on $B_R$, whence $\lim_{n\to\infty} \int_{B_R} h_n(y)\, dy = \int_{B_R} h(y)\, dy$.

On $B_R^c = \{\|y\|_2 > R\}$, Lemma 3(2) (with $\varepsilon = 1$) and Markov's inequality give, uniformly in $n$ (and for $h$ itself):
$$\int_{\|y\|_2 > R} h_n(y)\, dy \le \int_{\|y\|_2 > R} q_n(y)\, dy + 2\lambda \int_{\|y\|_2 > R} \|y\|_2^\beta p_n(y)\, dy + \lambda K(\beta, 1)(2a)^{\beta/p}\int_{\|y\|_2 > R} p_n(y)\, dy$$
$$\le \frac{M_p}{R^p} + \frac{2\lambda M_p}{R^{p - \beta}} + \frac{\lambda K(\beta, 1)(2a)^{\beta/p} M_p}{R^p} \xrightarrow{R \to \infty} 0,$$
because $p - \beta > 0$. Combining the $B_R$ and $B_R^c$ regions proves $\lim_{n\to\infty} \int h_n = \int h < \infty$.

**(2)** By lower semicontinuity of KL divergence under weak convergence (Posner 1975, Theorem 1), $D(P \| Q) \le \liminf_{n\to\infty} D(P_n \| Q_n) \le t < \infty$, so $P \ll Q$. Choose an increasing sequence $M_k \to \infty$ such that $P(\partial B_{M_k}) = Q(\partial B_{M_k}) = 0$ and $P(B_{M_k}) > 0$ (possible because a probability measure assigns positive mass to at most countably many spheres $\partial B_M$). Since $P \ll Q$, $P(B_{M_k}) > 0$ implies $Q(B_{M_k}) > 0$.

Fix $M = M_k$, and let $\alpha_n := P_n(B_M)$ and $\beta_n := Q_n(B_M)$. By the Portmanteau theorem, $\alpha_n \to P(B_M) > 0$ and $\beta_n \to Q(B_M) > 0$. Hence for all sufficiently large $n$, $\alpha_n > 0$ and $\beta_n > 0$, so the restricted probability measures $P_n^{\mathrm{in}}(\cdot) := P_n(\cdot \cap B_M)/\alpha_n$ and $Q_n^{\mathrm{in}}(\cdot) := Q_n(\cdot \cap B_M)/\beta_n$ are well defined, supported on the compact ball $B_M$, and converge weakly to $P^{\mathrm{in}}(\cdot) := P(\cdot \cap B_M)/P(B_M)$ and $Q^{\mathrm{in}}(\cdot) := Q(\cdot \cap B_M)/Q(B_M)$.

Let $E_M := \mathbf{1}_{\{\|X\|_2 > M\}}$, and consider the Markov chain $X \mapsto (E_M, X) \mapsto (E_M, Y) \mapsto Y$ where $Y = X + Z$. Because $D(P_n \| Q_n) \le t < \infty$, $P_n \ll Q_n$, so whenever $1 - \alpha_n > 0$ we also have $1 - \beta_n > 0$ and $P_n^{\mathrm{out}}(\cdot) := P_n(\cdot \cap B_M^c)/(1-\alpha_n)$, $Q_n^{\mathrm{out}}(\cdot) := Q_n(\cdot \cap B_M^c)/(1-\beta_n)$ are well defined. Adopting the convention $0 \cdot D(\cdot \| \cdot) = 0$ when $\alpha_n = 1$, the KL chain rule gives the exact identities
$$D(P_n \| Q_n) = D(P_{n, E_M, X} \| Q_{n, E_M, X}) = d(\alpha_n \| \beta_n) + \alpha_n D(P_n^{\mathrm{in}} \| Q_n^{\mathrm{in}}) + (1 - \alpha_n) D(P_n^{\mathrm{out}} \| Q_n^{\mathrm{out}}),$$
$$D(P_{n, E_M, Y} \| Q_{n, E_M, Y}) = d(\alpha_n \| \beta_n) + \alpha_n D(P_n^{\mathrm{in}} * \mu_Z \| Q_n^{\mathrm{in}} * \mu_Z) + (1 - \alpha_n) D(P_n^{\mathrm{out}} * \mu_Z \| Q_n^{\mathrm{out}} * \mu_Z),$$
where $d(1 \| \beta_n) := \log(1/\beta_n) < \infty$ if $\alpha_n = 1$. By DPI for $(E_M, Y) \mapsto Y$, $D(P_n * \mu_Z \| Q_n * \mu_Z) \le D(P_{n, E_M, Y} \| Q_{n, E_M, Y})$; subtracting and using $D(P_n^{\mathrm{out}} \| Q_n^{\mathrm{out}}) \ge D(P_n^{\mathrm{out}} * \mu_Z \| Q_n^{\mathrm{out}} * \mu_Z)$ yields
$$D(P_n \| Q_n) - D(P_n * \mu_Z \| Q_n * \mu_Z) \ge \alpha_n \Big[D(P_n^{\mathrm{in}} \| Q_n^{\mathrm{in}}) - D(P_n^{\mathrm{in}} * \mu_Z \| Q_n^{\mathrm{in}} * \mu_Z)\Big] \ge 0.$$
Notice also that $\alpha_n D(P_n^{\mathrm{in}} \| Q_n^{\mathrm{in}}) \le D(P_n \| Q_n) \le t$, so $D(P^{\mathrm{in}} \| Q^{\mathrm{in}}) \le \liminf_{n\to\infty} D(P_n^{\mathrm{in}} \| Q_n^{\mathrm{in}}) \le t / P(B_M) < \infty$. Because $P_n^{\mathrm{in}}, Q_n^{\mathrm{in}}$ are supported on the compact ball $B_M$, they belong to $\mathcal{G}_{M^{\beta+1}, \beta + 1}$, so part (1) implies $\lim_{n\to\infty} D(P_n^{\mathrm{in}} * \mu_Z \| Q_n^{\mathrm{in}} * \mu_Z) = D(P^{\mathrm{in}} * \mu_Z \| Q^{\mathrm{in}} * \mu_Z)$. Taking $\liminf_{n\to\infty}$ of the inequality above yields
$$0 \ge P(B_M)\Big[D(P^{\mathrm{in}} \| Q^{\mathrm{in}}) - D(P^{\mathrm{in}} * \mu_Z \| Q^{\mathrm{in}} * \mu_Z)\Big] \ge 0.$$
Hence $D(P^{\mathrm{in}} \| Q^{\mathrm{in}}) = D(P^{\mathrm{in}} * \mu_Z \| Q^{\mathrm{in}} * \mu_Z) < \infty$. By Lemma 2, $D(P^{\mathrm{in}} \| Q^{\mathrm{in}}) = 0$, so $P^{\mathrm{in}} = Q^{\mathrm{in}}$. Thus for every Borel set $A \subseteq B_{M_k}$, $P(A) / P(B_{M_k}) = Q(A) / Q(B_{M_k})$. Letting $k \to \infty$ gives $P(A) = Q(A)$ for every bounded Borel set $A \subset \mathbb{R}^d$, hence $P = Q$. $\square$

---

## 4. Main Theorems

### Theorem 1 (Non-Triviality Loss and Sharpening of Polyanskiy & Wu 2016 Theorem 9(1) for $\alpha \in (0, 1)$)
Consider the isotropic AWGN channel $Z \sim \mathcal{N}(0, \sigma^2 I_d)$ ($d \ge 1, \sigma > 0$) under $\mathcal{G}_{a, p}$ ($p \ge 1, a > 0$) and $f_\alpha(x) = 1 - x^\alpha$ for $\alpha \in (0, 1)$, with $c_\alpha := 1 + \alpha - \alpha^2 \in (1, \frac{5}{4}]$.

1. **(Non-triviality loss in Polyanskiy & Wu 2016 Eq. (74)/(77) and its infimum bound):** For $d = 1, \sigma = 1, p = 2$, let
   $$\Psi_{\mathrm{PW}}(t, \delta; a, \alpha) := \left(1 - 2\mathsf{Q}\!\left(\sqrt{\frac{a}{\delta}}\right)\right) t + c_\alpha \delta^\alpha, \qquad \Phi_{\mathrm{PW}}(t; a, \alpha) := \inf_{\delta \in (0, 1)} \Psi_{\mathrm{PW}}(t, \delta; a, \alpha),$$
   and for any $\epsilon > 0$, let $\Phi_{\mathrm{PW}}^{(\epsilon)}(t; a, \alpha) := \Psi_{\mathrm{PW}}\big(t, t^{(1+\epsilon)/\alpha}; a, \alpha\big) = t\big(1 - 2\mathsf{Q}(\sqrt{a}\, t^{-(1+\epsilon)/(2\alpha)})\big) + c_\alpha t^{1+\epsilon}$ be the explicit right-hand side of Polyanskiy & Wu (2016, Theorem 9(1), Eq. (74)). Although Eq. (77) is a valid upper bound (obtained by relaxing the small-$E_\gamma$ integral coefficient to $1$), for every $\alpha \in (0, 1)$ and every $a > 0$, setting $t_0(a, \alpha) := \min\!\left(1,\, c_\alpha\left(\frac{ae}{2\alpha}\right)^\alpha\right) > 0$:
   - **(a)** For every $t \in (0, t_0(a, \alpha))$ and **every** $\delta \in (0, 1)$,
     $$\Psi_{\mathrm{PW}}(t, \delta; a, \alpha) > t \qquad \text{strictly},$$
     and taking $\delta \downarrow 0$ yields $\Phi_{\mathrm{PW}}(t; a, \alpha) = t$ identically on $(0, t_0(a, \alpha))$ (recovering only the trivial DPI $F_{f_\alpha}(t) \le t$ and sacrificing strict contraction near $t = 0$). In particular, whenever $a \ge \frac{2\alpha}{e}$, $t_0(a, \alpha) = 1$, so $\Psi_{\mathrm{PW}}(t, \delta; a, \alpha) > t$ for all $(t, \delta) \in (0, 1)^2$ and $\Phi_{\mathrm{PW}}(t; a, \alpha) = t$ on the **entire domain** $t \in (0, 1)$.
   - **(b)** For every $\epsilon > 0$ and every $t \in (0, t_0(a, \alpha))$, since $t^{(1+\epsilon)/\alpha} \in (0, 1)$,
     $$\Phi_{\mathrm{PW}}^{(\epsilon)}(t; a, \alpha) > t \qquad \text{strictly}.$$
2. **(Sharpened quantitative contraction bound):** Retaining the exact smaller coefficient $2\mathsf{Q}(\cdot)$ on $\{E_\gamma \le \delta\}$ (rather than relaxing it to $1$ as in Eq. (77)) sharpens Eq. (77) to restore strict contraction; combined with Lemma 1(3), for every $d \ge 1, \sigma > 0, p \ge 1, a > 0, \alpha \in (0, 1)$, and $t \in (0, 1)$,
   $$F_{f_\alpha}(t; a, p) \le \inf_{\theta \in (0, 1)} t\left(1 - 2(1 - \theta)\mathsf{Q}\!\left(\frac{a^{1/p}}{\sigma (\theta t)^{1/(p\alpha)}}\right)\right) \le t\left(1 - \mathsf{Q}\!\left(\frac{a^{1/p}}{\sigma}\left(\frac{2}{t}\right)^{\frac{1}{p\alpha}}\right)\right) < t.$$
   More generally, for any additive noise $\mu_Z \in \mathcal{P}(\mathbb{R}^d)$ whose concave TV envelope $\theta_c$ (Polyanskiy & Wu 2016, Theorem 4) satisfies $\theta_c(s) < 1$ for all $s > 0$,
   $$F_{f_\alpha}(t; a, p) \le \inf_{\theta \in (0, 1)} t\left(1 - (1 - \theta)\left(1 - \theta_c\!\left(2\left(\frac{a}{(\theta t)^{1/\alpha}}\right)^{1/p}\right)\right)\right) < t.$$

*Proof.*
**(1)** By the standard Gaussian tail bound $2\mathsf{Q}(u) \le e^{-u^2/2}$ for all $u \ge 0$ (indeed $\frac{d}{du}(e^{u^2/2}\mathsf{Q}(u)) = u e^{u^2/2}\mathsf{Q}(u) - \frac{1}{\sqrt{2\pi}} < 0$ since $\mathsf{Q}(u) < \frac{1}{u\sqrt{2\pi}} e^{-u^2/2}$ for $u > 0$, with value $\frac{1}{2}$ at $u = 0$), we have for every $\delta \in (0, 1)$:
$$\frac{c_\alpha \delta^\alpha}{2\mathsf{Q}(\sqrt{a/\delta})} > c_\alpha \delta^\alpha e^{a/(2\delta)}.$$
Differentiating $\psi(\delta) := \alpha \log \delta + \frac{a}{2\delta}$ gives $\psi'(\delta) = \frac{\alpha}{\delta} - \frac{a}{2\delta^2}$, which vanishes uniquely at $\delta_* = \frac{a}{2\alpha}$ with $\psi''(\delta_*) > 0$. Therefore, for every $\delta > 0$,
$$\delta^\alpha e^{a/(2\delta)} \ge \left(\frac{a}{2\alpha}\right)^\alpha e^\alpha = \left(\frac{a e}{2\alpha}\right)^\alpha.$$
Thus for every $t \in (0, t_0(a, \alpha))$ and every $\delta \in (0, 1)$,
$$\Psi_{\mathrm{PW}}(t, \delta; a, \alpha) = t + 2\mathsf{Q}\!\left(\sqrt{\frac{a}{\delta}}\right)\left(\frac{c_\alpha \delta^\alpha}{2\mathsf{Q}(\sqrt{a/\delta})} - t\right) > t.$$
Since $\lim_{\delta \downarrow 0} \Psi_{\mathrm{PW}}(t, \delta; a, \alpha) = t$, it follows that $\Phi_{\mathrm{PW}}(t; a, \alpha) = \inf_{\delta \in (0, 1)} \Psi_{\mathrm{PW}}(t, \delta; a, \alpha) = t$ identically on $(0, t_0(a, \alpha))$. When $a \ge 2\alpha/e$, $c_\alpha > 1$ implies $c_\alpha(ae/(2\alpha))^\alpha > 1$, so $t_0(a, \alpha) = 1$, establishing (a). Part (b) follows immediately by specializing $\delta = t^{(1+\epsilon)/\alpha} \in (0, 1)$ for $t \in (0, t_0(a, \alpha))$.

**(2)** Fix $(P, Q) \in \mathcal{G}_{a, p}$ with $s := D_{f_\alpha}(P \| Q) \in (0, t]$. By Polyanskiy & Wu (2016, Theorem 4 and Proposition 8), for every $\gamma > 0$, writing $E_\gamma := E_\gamma(P \| Q)$ and $\eta_p(u) := 1 - \theta_c(2(a/u)^{1/p}) \in (0, 1)$ (which equals $2\mathsf{Q}(\sigma^{-1}(a/u)^{1/p})$ for $\mathcal{N}(0, \sigma^2 I_d)$, since $\theta(x) = 1 - 2\mathsf{Q}(\|x\|_2/(2\sigma))$ is already concave in $\|x\|_2$):
$$E_\gamma(P * \mu_Z \,\|\, Q * \mu_Z) \le E_\gamma\big(1 - \eta_p(E_\gamma)\big).$$
Since $u \mapsto \eta_p(u)$ is nondecreasing on $(0, 1]$, for any $\delta \in (0, 1)$:
- On $\{E_\gamma > \delta\}$: $1 - \eta_p(E_\gamma) \le 1 - \eta_p(\delta)$;
- On $\{E_\gamma \le \delta\}$: $1 - \eta_p(E_\gamma) \le 1 = \big(1 - \eta_p(\delta)\big) + \eta_p(\delta)$.
Substituting into Lemma 1(1) and keeping the exact coefficient $\eta_p(\delta)$ on the $\{E_\gamma \le \delta\}$ integral (rather than bounding it above by $1$ as in Eq. (77)) gives:
$$D_{f_\alpha}(P * \mu_Z \,\|\, Q * \mu_Z) \le \big(1 - \eta_p(\delta)\big) s + \eta_p(\delta) \cdot \alpha(1-\alpha)\int_0^\infty E_\gamma \gamma^{\alpha - 2}\mathbf{1}_{\{E_\gamma \le \delta\}}\, d\gamma \le s - \eta_p(\delta)(s - \delta^\alpha)_+,$$
where the final inequality applies Lemma 1(3) (and DPI $D_{f_\alpha}(P*\mu_Z\|Q*\mu_Z) \le s$ when $s \le \delta^\alpha$). For fixed $\delta \in (0, 1)$, the function $s \mapsto s - \eta_p(\delta)(s - \delta^\alpha)_+$ is continuous and strictly increasing on $[0, 1]$ (with slope $1$ on $[0, \delta^\alpha]$ and slope $1 - \eta_p(\delta) > 0$ on $[\delta^\alpha, 1]$). Hence for all $s \in (0, t]$ and all $\delta = (\theta t)^{1/\alpha}$ ($\theta \in (0, 1)$),
$$D_{f_\alpha}(P * \mu_Z \,\|\, Q * \mu_Z) \le t - \eta_p\big((\theta t)^{1/\alpha}\big)(1 - \theta)t = t\Big(1 - (1 - \theta)\eta_p\big((\theta t)^{1/\alpha}\big)\Big) < t.$$
Taking the supremum over $(P, Q) \in \mathcal{G}_{a, p}$ with $D_{f_\alpha}(P\|Q) \le t$ and setting $\theta = \frac{1}{2}$ yields (2). $\square$

---

### Theorem 2 (Complete Resolution of Polyanskiy & Wu 2016 Remark 6(2): $p > 2$ KL Contraction)
Let $d \ge 1$, $\sigma > 0$, $p > 2$, and $a > 0$, and consider the isotropic AWGN channel $Z \sim \mathcal{N}(0, \sigma^2 I_d)$ under $\mathcal{G}_{a, p}$.

1. **(Extremal attainment and strict nonlinear KL contraction):** For every $t > 0$, the supremum defining $F_{\mathrm{KL}}(t; a, p)$ is attained by some extremal pair $(P^*, Q^*) \in \mathcal{G}_{a, p}$ with $D(P^* \| Q^*) \le t$, and
   $$F_{\mathrm{KL}}(t; a, p) < t.$$
   In particular, the AWGN channel strictly contracts KL divergence under $\mathcal{G}_{a, p}$ for every $p > 2$, resolving Remark 6(2) of Polyanskiy & Wu (2016).
2. **(Explicit non-asymptotic quantitative bound via Gaussian semigroup splitting):** Let $k := \lceil p/2 \rceil \in \mathbb{Z}_{\ge 2}$, define the exact $\chi^2_d$-moment upper bound
   $$\overline{\mu}_{p, d} := \left(\prod_{j=0}^{k-1}(d + 2j)\right)^{\frac{p}{2k}} \ge \mathbb{E}_{W \sim \mathcal{N}(0, I_d)}[\|W\|_2^p],$$
   and set
   $$\widetilde{a} := 2^{p-1}\!\left(a + \overline{\mu}_{p, d}\left(\frac{\sigma}{\sqrt{2}}\right)^p\right), \qquad B := \frac{2(2a)^{2/p}}{\sigma^2}, \qquad C := \frac{2^{2 + p/2}\,\widetilde{a}}{(p - 2)\sigma^p}.$$
   For any $t > 0$, set
   $$L(t) := 1 + B + \left(\frac{8 C}{t}\right)^{\frac{2}{p - 2}}, \qquad S(t) := \max\!\left(2,\, \frac{16 L(t)}{t},\, \frac{32}{t}\right).$$
   Then
   $$F_{\mathrm{KL}}(t; a, p) \le t\left(1 - \mathsf{Q}\!\left(\frac{\sqrt{2}}{\sigma}\Big(\widetilde{a}\, S(t)\big(1 + \log S(t)\big)\Big)^{1/p}\right)\right) < t \qquad \forall\, t > 0.$$
   As $t \downarrow 0$, the argument of $\mathsf{Q}$ scales as $\Theta\!\big(t^{-\frac{1}{p-2}}(\log(1/t))^{1/p}\big)$, exhibiting the exact blowup exponent $\frac{1}{p-2}$ as $p \downarrow 2$.
3. **(Sharp nonlinear-vs-linear separation):** Despite strict nonlinear contraction $F_{\mathrm{KL}}(t; a, p) < t$ for every $t > 0$, the linear contraction coefficient remains $1$:
   $$\lim_{t \downarrow 0} \frac{F_{\mathrm{KL}}(t; a, p)}{t} = 1.$$
   Specifically, for every $\tau \in (0, \frac{1}{2})$, setting $b = (4a/(3\tau))^{1/p}$, $P_\tau = (1-\tau)\delta_0 + \tau \delta_{b e_1}$, and $Q_\tau = (1-\frac{\tau}{2})\delta_0 + \frac{\tau}{2}\delta_{b e_1}$ yields $(P_\tau, Q_\tau) \in \mathcal{G}_{a, p}$ with $t(\tau) := D(P_\tau \| Q_\tau) = (\log 2 - \frac{1}{2})\tau + O(\tau^2)$ and
   $$F_{\mathrm{KL}}(t(\tau); a, p) \ge d(p'_\tau \| q'_\tau) = t(\tau)\Big(1 - O\!\big(\exp(-c_{a, p, \sigma}\, t(\tau)^{-2/p})\big)\Big)$$
   as $\tau \downarrow 0$, where $p'_\tau = \tau + (1-2\tau)\mathsf{Q}(b/(2\sigma))$ and $q'_\tau = \frac{\tau}{2} + (1-\tau)\mathsf{Q}(b/(2\sigma))$.

*Proof.*
**(1)** By Markov's inequality, for every $(P, Q) \in \mathcal{G}_{a, p}$ and $R > 0$, $P(\|X\|_2 > R) + Q(\|X\|_2 > R) \le 2a / R^p$, so $\mathcal{G}_{a, p}$ is tight in $\mathcal{P}(\mathbb{R}^d)^2$. By Prokhorov's theorem and Fatou's lemma (Lemma 4(1)), $\mathcal{G}_{a, p}$ is sequentially weakly compact. By lower semicontinuity of KL divergence (Posner 1975, Theorem 1), the sublevel set $\mathcal{K}_t := \{(P, Q) \in \mathcal{G}_{a, p} : D(P \| Q) \le t\}$ is weakly closed, hence sequentially weakly compact. By Lemma 4(1) (with $\beta = 2 < p$), the objective $(P, Q) \mapsto D(P * \mathcal{N}_\sigma \| Q * \mathcal{N}_\sigma)$ is sequentially weakly continuous on $\mathcal{K}_t$, so it attains its maximum at some $(P^*, Q^*) \in \mathcal{K}_t$. If $D(P^* \| Q^*) = 0$, then $F_{\mathrm{KL}}(t; a, p) = 0 < t$. If $0 < D(P^* \| Q^*) \le t$, then Lemma 2 gives $F_{\mathrm{KL}}(t; a, p) = D(P^* * \mathcal{N}_\sigma \| Q^* * \mathcal{N}_\sigma) < D(P^* \| Q^*) \le t$.

**(2)** Fix $(P, Q) \in \mathcal{G}_{a, p}$ with $D(P \| Q) \le t$. Using the Gaussian convolution semigroup $\mathcal{N}_\sigma = \mathcal{N}_{\sigma/\sqrt{2}} * \mathcal{N}_{\sigma/\sqrt{2}}$, define the halfway laws $\widetilde{P} := P * \mathcal{N}_{\sigma/\sqrt{2}}$ and $\widetilde{Q} := Q * \mathcal{N}_{\sigma/\sqrt{2}}$, and let $\widetilde{t} := D(\widetilde{P} \| \widetilde{Q}) \le D(P \| Q) \le t$. Set
$$x(t) := \frac{\sqrt{2}}{\sigma}\Big(\widetilde{a}\, S(t)\big(1 + \log S(t)\big)\Big)^{1/p} > 0,$$
and note $0 < \mathsf{Q}(x(t)) < \frac{1}{2}$, so $\frac{1}{2} < 1 - \mathsf{Q}(x(t))$.

- *Case 1 ($\widetilde{t} \le t/2$):* By DPI on the second half-channel,
  $$D(P * \mathcal{N}_\sigma \| Q * \mathcal{N}_\sigma) = D(\widetilde{P} * \mathcal{N}_{\sigma/\sqrt{2}} \| \widetilde{Q} * \mathcal{N}_{\sigma/\sqrt{2}}) \le \widetilde{t} \le \frac{t}{2} < t\big(1 - \mathsf{Q}(x(t))\big).$$
- *Case 2 ($t/2 < \widetilde{t} \le t$):*
  First, for $W \sim \mathcal{N}(0, I_d)$, $\|W\|_2^2 \sim \chi^2_d$ has $k$-th raw moment $\prod_{j=0}^{k-1}(d + 2j)$ for $k = \lceil p/2 \rceil$, so Jensen's inequality for the concave function $u \mapsto u^{p/(2k)}$ gives $\mathbb{E}[\|W\|_2^p] \le \overline{\mu}_{p, d}$. By convexity of $u \mapsto u^p$ ($p > 2$), $\|x + z\|_2^p \le 2^{p-1}(\|x\|_2^p + \|z\|_2^p)$, so
  $$\mathbb{E}_{\widetilde{P}}[\|Y\|_2^p] + \mathbb{E}_{\widetilde{Q}}[\|Y\|_2^p] \le 2^{p-1}\Big(\mathbb{E}_P[\|X\|_2^p] + \mathbb{E}_Q[\|X\|_2^p] + 2\mathbb{E}[\|\tfrac{\sigma}{\sqrt{2}} W\|_2^p]\Big) \le 2\widetilde{a}.$$
  Hence $(\widetilde{P}, \widetilde{Q}) \in \mathcal{G}_{\widetilde{a}, p}$ and $\mathbb{E}_{\widetilde{P}}[\|Y\|_2^p] \le 2\widetilde{a}$.

  Second, by Lemma 3(2) applied to $\mathcal{N}_{\sigma/\sqrt{2}}$ (variance $\sigma^2/2$) and Hölder's inequality $m_{2, Q} \le (2a)^{2/p}$, the densities $\widetilde{p}, \widetilde{q}$ of $\widetilde{P}, \widetilde{Q}$ satisfy
  $$\log\frac{\widetilde{p}(y)}{\widetilde{q}(y)} \le \frac{2\|y\|_2^2}{\sigma^2} + \frac{2 m_{2, Q}}{\sigma^2} \le \frac{2\|y\|_2^2}{\sigma^2} + B \qquad \forall\, y \in \mathbb{R}^d.$$
  Therefore, for every $\gamma > e^B$, Markov's inequality yields
  $$E_\gamma(\widetilde{P} \| \widetilde{Q}) = \int_{\{\widetilde{p} > \gamma \widetilde{q}\}} (\widetilde{p} - \gamma\widetilde{q})\, dy \le \widetilde{P}\!\left(\|Y\|_2^2 > \frac{\sigma^2}{2}(\log\gamma - B)\right) \le \frac{2\widetilde{a}}{\big(\frac{\sigma^2}{2}(\log\gamma - B)\big)^{p/2}} = \frac{2^{1 + p/2}\widetilde{a}}{\sigma^p(\log\gamma - B)^{p/2}}.$$
  Setting $\log\Lambda := B + (8C/t)^{2/(p-2)} > B$ (so $\Lambda > 1$) and substituting $u = \log\gamma - B$ gives
  $$\int_\Lambda^\infty \frac{E_\gamma(\widetilde{P} \| \widetilde{Q})}{\gamma}\, d\gamma \le \frac{2^{1 + p/2}\widetilde{a}}{\sigma^p}\int_{\log\Lambda - B}^\infty u^{-p/2}\, du = \frac{C}{(\log\Lambda - B)^{(p-2)/2}} = \frac{t}{8}.$$

  Third, set $\delta := \frac{1}{S(t)(1 + \log S(t))}$. Since $S(t) \ge 2$, we have $\log S(t) \ge \log 2 > 0$, hence $0 < \delta < \frac{1}{2} < 1 < \Lambda$. Moreover, using $1 + \log\Lambda = L(t)$, $S(t) \ge 16 L(t)/t$, $S(t) \ge 32/t$, and the elementary inequality $\log(1 + u) \le u$ ($u \ge 0$):
  $$\delta\left(1 + \log\frac{\Lambda}{\delta}\right) = \delta L(t) + \delta\log\frac{1}{\delta} = \frac{L(t)}{S(t)(1+\log S(t))} + \frac{\log S(t) + \log(1 + \log S(t))}{S(t)(1 + \log S(t))} < \frac{L(t)}{S(t)} + \frac{2}{S(t)} \le \frac{t}{16} + \frac{t}{16} = \frac{t}{8}.$$
  Now apply Lemma 1(1), Polyanskiy & Wu (2016, Theorem 4 & Proposition 8) to the second half-channel $\mathcal{N}_{\sigma/\sqrt{2}}$ acting on $(\widetilde{P}, \widetilde{Q}) \in \mathcal{G}_{\widetilde{a}, p}$, and the fixed split at $\delta$ (retaining the contraction factor $2\mathsf{Q}(x(t))$ on $\{E_\gamma(\widetilde{P}\|\widetilde{Q}) > \delta\}$ and using DPI on $\{E_\gamma(\widetilde{P}\|\widetilde{Q}) \le \delta\}$):
  $$D(\widetilde{P} * \mathcal{N}_{\sigma/\sqrt{2}} \| \widetilde{Q} * \mathcal{N}_{\sigma/\sqrt{2}}) \le \widetilde{t} - 2\mathsf{Q}(x(t))\int_0^\infty \frac{E_\gamma(\widetilde{P}\|\widetilde{Q})}{\gamma}\mathbf{1}_{\{E_\gamma(\widetilde{P}\|\widetilde{Q}) > \delta\}}\, d\gamma.$$
  By Lemma 1(3) on $(0, \Lambda)$ plus our $\int_\Lambda^\infty$ tail bound,
  $$\int_0^\infty \frac{E_\gamma(\widetilde{P}\|\widetilde{Q})}{\gamma}\mathbf{1}_{\{E_\gamma \le \delta\}}\, d\gamma \le \delta\left(1 + \log\frac{\Lambda}{\delta}\right) + \int_\Lambda^\infty \frac{E_\gamma(\widetilde{P}\|\widetilde{Q})}{\gamma}\, d\gamma < \frac{t}{8} + \frac{t}{8} = \frac{t}{4}.$$
  Since $\widetilde{t} > \frac{t}{2} > \frac{t}{4}$, subtracting gives $\int_0^\infty \frac{E_\gamma}{\gamma}\mathbf{1}_{\{E_\gamma > \delta\}}\, d\gamma > \widetilde{t} - \frac{t}{4} > 0$, and because $1 - 2\mathsf{Q}(x(t)) > 0$ and $\widetilde{t} \le t$:
  $$D(P * \mathcal{N}_\sigma \| Q * \mathcal{N}_\sigma) \le \big(1 - 2\mathsf{Q}(x(t))\big)\widetilde{t} + \frac{t}{2}\mathsf{Q}(x(t)) \le \big(1 - 2\mathsf{Q}(x(t))\big)t + \frac{t}{2}\mathsf{Q}(x(t)) = t\left(1 - \frac{3}{2}\mathsf{Q}(x(t))\right) < t\big(1 - \mathsf{Q}(x(t))\big).$$
  Both cases satisfy the same upper bound; taking the supremum over $(P, Q)$ proves (2).

**(3)** For $\tau \in (0, \frac{1}{2})$ and $b = (4a/(3\tau))^{1/p}$, $\mathbb{E}_{P_\tau}[\|X\|_2^p] + \mathbb{E}_{Q_\tau}[\|X\|_2^p] = (\tau + \frac{\tau}{2}) b^p = 2a$, so $(P_\tau, Q_\tau) \in \mathcal{G}_{a, p}$. By direct Taylor expansion,
$$t(\tau) = D(P_\tau \| Q_\tau) = \tau\log 2 + (1-\tau)\log\frac{1-\tau}{1-\tau/2} = \left(\log 2 - \frac{1}{2}\right)\tau + O(\tau^2).$$
Applying DPI to the half-space test $T(y) := \mathbf{1}_{\{\langle y, e_1\rangle \ge b/2\}}$ gives $D(P_\tau * \mathcal{N}_\sigma \| Q_\tau * \mathcal{N}_\sigma) \ge d(p'_\tau \| q'_\tau)$ with $p'_\tau = \tau + (1-2\tau)\mathsf{Q}(b/(2\sigma))$ and $q'_\tau = \frac{\tau}{2} + (1-\tau)\mathsf{Q}(b/(2\sigma))$. Writing $\rho_\tau := \mathsf{Q}(b/(2\sigma)) \le \frac{1}{2}\exp(-b^2/(8\sigma^2)) = \frac{1}{2}\exp(-\frac{1}{8\sigma^2}(4a/(3\tau))^{2/p}) = o(\tau^2)$ as $\tau \downarrow 0$, we have $p'_\tau = \tau + \rho_\tau(1-2\tau)$ and $q'_\tau = \frac{\tau}{2} + \rho_\tau(1-\tau)$, so by the mean value theorem on $(u, v) \mapsto d(u \| v)$ around $(\tau, \tau/2)$ (where $\partial_u d = \log\frac{u(1-v)}{(1-u)v} = \log 2 + O(\tau)$ and $\partial_v d = \frac{1-u}{1-v} - \frac{u}{v} = -1 + O(\tau)$),
$$d(p'_\tau \| q'_\tau) = d(\tau \| \tfrac{\tau}{2}) + \big(\log 2 - 1 + O(\tau)\big)\rho_\tau + O(\rho_\tau^2 / \tau) = t(\tau)\Big(1 - O\big(\rho_\tau / \tau\big)\Big).$$
Hence $\liminf_{\tau \downarrow 0} F_{\mathrm{KL}}(t(\tau); a, p) / t(\tau) \ge 1$. Since $F_{\mathrm{KL}}(t; a, p) \le t$ and $t(\tau)$ is continuous on $(0, \frac{1}{2})$ with $t(\tau) \downarrow 0$ as $\tau \downarrow 0$, we obtain $\lim_{t \downarrow 0} F_{\mathrm{KL}}(t; a, p) / t = 1$. $\square$

---

### Theorem 3 (Refinement of Theorem 9(2): Exact Sharp Critical Phase Transition at $p = 2$, $8\times$ Improvement, and Global Ceiling)
Let $d \ge 1$, $\sigma > 0$, $a > 0$, and $Z \sim \mathcal{N}(0, \sigma^2 I_d)$.
1. **(Exact non-contraction interval under $\mathcal{G}_{a, 2}$):**
   $$F_{\mathrm{KL}}(t; a, 2) = t \quad \text{for every } t \in \left[0,\, \frac{a}{\sigma^2}\right],$$
   improving Polyanskiy & Wu (2016, Theorem 9(2))'s range $t < a/8$ (at $\sigma = 1$) by an exact factor of $8$ and closing the boundary $t = a/\sigma^2$.
2. **(Exact strict-contraction converse under $\mathcal{G}_{a, 2}$):**
   $$F_{\mathrm{KL}}(t; a, 2) < t \quad \text{for every } t > \frac{a}{\sigma^2}.$$
3. **(Exact global ceiling):**
   $$F_{\mathrm{KL}}(t; a, 2) < \frac{2a}{\sigma^2} \quad \text{for every finite } t \ge 0, \qquad \text{and} \qquad \lim_{t \to \infty} F_{\mathrm{KL}}(t; a, 2) = \frac{2a}{\sigma^2}.$$
4. **(Separate-constraint threshold under $\widetilde{\mathcal{G}}_{a, 2}$):** Defining $\widetilde{F}_{\mathrm{KL}}(t; a, 2) := \sup\{D(P*\mathcal{N}_\sigma \| Q*\mathcal{N}_\sigma) : (P, Q) \in \widetilde{\mathcal{G}}_{a, 2},\; D(P\|Q) \le t\}$, we have the exact characterization
   $$\widetilde{F}_{\mathrm{KL}}(t; a, 2) = t \iff 0 \le t \le \frac{a}{2\sigma^2}, \qquad \widetilde{F}_{\mathrm{KL}}(t; a, 2) < \frac{2a}{\sigma^2}\;\; (\forall\, t \ge 0), \qquad \lim_{t \to \infty} \widetilde{F}_{\mathrm{KL}}(t; a, 2) = \frac{2a}{\sigma^2}.$$

*Proof.*
**(1)** The case $t = 0$ is trivial. Fix $t \in (0, a/\sigma^2)$ and choose $c \in \big(\sqrt{\sigma^2 t / a}, 1\big)$. For $q \in (0, e^{-2t})$ sufficiently small so that $q < \tau := t / \log(1/q) < 1$, set
$$b := \sqrt{\frac{2a}{\tau + q}}, \qquad P_q := (1 - \tau)\delta_0 + \tau \delta_{b e_1}, \qquad Q_q := (1 - q)\delta_0 + q \delta_{b e_1}.$$
Then $\mathbb{E}_{P_q}[\|X\|_2^2] + \mathbb{E}_{Q_q}[\|X\|_2^2] = (\tau + q)b^2 = 2a$, so $(P_q, Q_q) \in \mathcal{G}_{a, 2}$. Moreover, since $0 < q < \tau < 1$, both $\tau \log \tau < 0$ and $(1-\tau)\log\frac{1-\tau}{1-q} < 0$, so
$$D(P_q \| Q_q) = \tau\log\frac{1}{q} + \tau\log\tau + (1-\tau)\log\frac{1-\tau}{1-q} = t + \tau\log\tau + (1-\tau)\log\frac{1-\tau}{1-q} < t$$
strictly (hence $(P_q, Q_q)$ is feasible for $F_{\mathrm{KL}}(t; a, 2)$ directly without rescaling!), while $D(P_q \| Q_q) \to t$ as $q \downarrow 0$.

Apply DPI to the asymmetric threshold test $T_c(y) := \mathbf{1}_{\{\langle y, e_1\rangle \ge c b\}}$, obtaining $D(P_q * \mathcal{N}_\sigma \| Q_q * \mathcal{N}_\sigma) \ge d(p'_q \| q'_q)$ where
$$p'_q = \tau\left(1 - \mathsf{Q}\!\left(\frac{(1-c)b}{\sigma}\right)\right) + (1-\tau)\mathsf{Q}\!\left(\frac{cb}{\sigma}\right), \qquad q'_q = q\left(1 - \mathsf{Q}\!\left(\frac{(1-c)b}{\sigma}\right)\right) + (1-q)\mathsf{Q}\!\left(\frac{cb}{\sigma}\right).$$
As $q \downarrow 0$, we have $\tau \to 0$, $q/\tau = \frac{q\log(1/q)}{t} \to 0$, and $b \to \infty$. Since $1 - c > 0$, $\mathsf{Q}((1-c)b/\sigma) \to 0$, so $p'_q = \tau(1 + o(1))$. For $\mathsf{Q}(cb/\sigma)$,
$$\mathsf{Q}\!\left(\frac{cb}{\sigma}\right) \le \frac{1}{2}\exp\!\left(-\frac{c^2 b^2}{2\sigma^2}\right) = \frac{1}{2}\exp\!\left(-\frac{c^2 a}{\sigma^2(\tau + q)}\right) = \frac{1}{2}\, q^{\frac{c^2 a}{\sigma^2 t (1 + q/\tau)}}.$$
Because $\frac{c^2 a}{\sigma^2 t} > 1$ and $q/\tau \to 0$, the exponent exceeds $1 + \eta$ for a fixed $\eta > 0$ and all small $q$, so $\mathsf{Q}(cb/\sigma) = o(q)$ and hence $q'_q = q(1 + o(1))$. Thus
$$d(p'_q \| q'_q) = p'_q \log\frac{1}{q'_q} + p'_q \log p'_q + (1 - p'_q)\log\frac{1 - p'_q}{1 - q'_q} = \tau(1 + o(1))\big(\log(1/q) + O(1)\big) + o(1) = t + o(1) \to t.$$
Hence $F_{\mathrm{KL}}(t; a, 2) = t$ for all $t \in (0, a/\sigma^2)$. At the exact boundary $t = a/\sigma^2$, monotonicity of $F_{\mathrm{KL}}(\cdot; a, 2)$ and DPI give
$$\frac{a}{\sigma^2} = \sup_{0 < s < a/\sigma^2} F_{\mathrm{KL}}(s; a, 2) \le F_{\mathrm{KL}}\!\left(\frac{a}{\sigma^2}; a, 2\right) \le \frac{a}{\sigma^2},$$
so $F_{\mathrm{KL}}(a/\sigma^2; a, 2) = a/\sigma^2$.

**(2)** Suppose for contradiction that $F_{\mathrm{KL}}(t; a, 2) = t$ for some $t > a/\sigma^2$. Then there exists a sequence $(P_n, Q_n) \in \mathcal{G}_{a, 2}$ with $D(P_n \| Q_n) \le t$ and $D(P_n * \mathcal{N}_\sigma \| Q_n * \mathcal{N}_\sigma) \to t$. Since $D(P_n * \mathcal{N}_\sigma \| Q_n * \mathcal{N}_\sigma) \le D(P_n \| Q_n) \le t$, we have $D(P_n \| Q_n) - D(P_n * \mathcal{N}_\sigma \| Q_n * \mathcal{N}_\sigma) \to 0$. By tightness of $\mathcal{G}_{a, 2}$ and boundedness of $\mathbb{E}_{P_n}[\|X\|_2^2] \in [0, 2a]$, pass to a subsequence along which $P_n \Rightarrow P$, $Q_n \Rightarrow Q$, and $\mathbb{E}_{P_n}[\|X\|_2^2] \to L_P \in [0, 2a]$. By Lemma 4(2), $P = Q$. By Fatou's lemma applied to both $P_n$ and $Q_n$ (using $P = Q$):
$$L_P + \mathbb{E}_P[\|X\|_2^2] \le \lim_{n\to\infty} \mathbb{E}_{P_n}[\|X\|_2^2] + \liminf_{n\to\infty} \mathbb{E}_{Q_n}[\|X\|_2^2] \le 2a,$$
so $\Delta_P := L_P - \mathbb{E}_P[\|X\|_2^2] \le 2a - 2\mathbb{E}_P[\|X\|_2^2] \le 2a$.

Let $p_n = P_n * \varphi_\sigma$, $q_n = Q_n * \varphi_\sigma$, $p = P * \varphi_\sigma$, and $h_n(y) := p_n(y)\log\frac{p_n(y)}{q_n(y)} - p_n(y) + q_n(y) \ge 0$. Fix any $R > 0$. Since $P_n \Rightarrow P$ and $Q_n \Rightarrow P$, $p_n \to p$ and $q_n \to p$ uniformly on $B_R = \{\|y\|_2 \le R\}$ with $q_n$ uniformly bounded below on $B_R$, so $\lim_{n\to\infty} \int_{B_R} h_n(y)\, dy = 0$. On $B_R^c = \{\|y\|_2 > R\}$, Lemma 3(2) (Gaussian formula) gives
$$0 \le h_n(y) \le q_n(y) + p_n(y)\left(\frac{\|y\|_2^2}{2\sigma^2} + \frac{\|\mu_{Q_n}\|_2 \|y\|_2}{\sigma^2} + \frac{m_{2, Q_n}}{2\sigma^2}\right).$$
Since $m_{2, Q_n} \le 2a$, $\|\mu_{Q_n}\|_2 \le \sqrt{2a}$, and $\mathbb{E}_{P_n * \mathcal{N}_\sigma}[\|Y\|_2^2] = \mathbb{E}_{P_n}[\|X\|_2^2] + d\sigma^2 \le 2a + d\sigma^2$ (and likewise for $Q_n * \mathcal{N}_\sigma$), Markov's inequality yields
$$\int_{\|y\|_2 > R} h_n(y)\, dy \le \frac{1}{2\sigma^2}\int_{\|y\|_2 > R} \|y\|_2^2 p_n(y)\, dy + \frac{\sqrt{2a}(2a + d\sigma^2)}{\sigma^2 R} + \frac{(1 + a/\sigma^2)(2a + d\sigma^2)}{R^2}.$$
Rewrite the quadratic tail integral via the exact identity
$$\int_{\|y\|_2 > R} \|y\|_2^2 p_n(y)\, dy = \mathbb{E}_{P_n}[\|X\|_2^2] + d\sigma^2 - \int_{\|y\|_2 \le R} \|y\|_2^2 p_n(y)\, dy.$$
Since $\|y\|_2^2 p_n(y) \to \|y\|_2^2 p(y)$ uniformly on $B_R$, sending $n \to \infty$ (with $R$ fixed) gives
$$t = \lim_{n\to\infty} \int_{\mathbb{R}^d} h_n(y)\, dy \le \frac{1}{2\sigma^2}\left(L_P + d\sigma^2 - \int_{\|y\|_2 \le R} \|y\|_2^2 p(y)\, dy\right) + O\!\left(\frac{1}{R}\right).$$
Now let $R \to \infty$. By the monotone convergence theorem, $\int_{\|y\|_2 \le R} \|y\|_2^2 p(y)\, dy \uparrow \mathbb{E}_{P * \mathcal{N}_\sigma}[\|Y\|_2^2] = \mathbb{E}_P[\|X\|_2^2] + d\sigma^2$. Thus $d\sigma^2$ cancels identically, leaving
$$t \le \frac{L_P - \mathbb{E}_P[\|X\|_2^2]}{2\sigma^2} = \frac{\Delta_P}{2\sigma^2} \le \frac{a}{\sigma^2},$$
contradicting $t > a/\sigma^2$.

**(3)** For any $(P, Q) \in \mathcal{G}_{a, 2}$, applying the coupling inequality and translated Gaussian KL formula (cf. Wang, Gao, & Calmon 2021/2023, `arXiv:2102.02976`, Lemma 4 and Appendix B.3) via joint convexity of KL divergence on the product coupling $P \otimes Q$ gives
$$D(P * \mathcal{N}_\sigma \| Q * \mathcal{N}_\sigma) \le \iint D(\mathcal{N}(x, \sigma^2 I_d) \| \mathcal{N}(y, \sigma^2 I_d))\, dP(x)\, dQ(y) = \frac{1}{2\sigma^2}\big(m_{2, P} + m_{2, Q} - 2\langle \mu_P, \mu_Q\rangle\big).$$
Since $-2\langle \mu_P, \mu_Q\rangle \le \|\mu_P\|_2^2 + \|\mu_Q\|_2^2 \le m_{2, P} + m_{2, Q}$, we obtain
$$D(P * \mathcal{N}_\sigma \| Q * \mathcal{N}_\sigma) \le \frac{m_{2, P} + m_{2, Q}}{\sigma^2} \le \frac{2a}{\sigma^2}.$$
To show $F_{\mathrm{KL}}(t; a, 2) < \frac{2a}{\sigma^2}$ strictly for every finite $t \ge 0$, suppose $(P_n, Q_n) \in \mathcal{G}_{a, 2}$ has $D(P_n \| Q_n) \le t$ and $D(P_n * \mathcal{N}_\sigma \| Q_n * \mathcal{N}_\sigma) \to \frac{2a}{\sigma^2}$. Then in the exact nonnegative decomposition
$$\frac{2a}{\sigma^2} - \frac{m_{2, P_n} + m_{2, Q_n} - 2\langle \mu_{P_n}, \mu_{Q_n}\rangle}{2\sigma^2} = \frac{2a - (m_{2, P_n} + m_{2, Q_n})}{\sigma^2} + \frac{\operatorname{Var}(P_n) + \operatorname{Var}(Q_n) + \|\mu_{P_n} + \mu_{Q_n}\|_2^2}{2\sigma^2} \to 0,$$
where $\operatorname{Var}(P) := \mathbb{E}_P[\|X - \mu_P\|_2^2] = m_{2, P} - \|\mu_P\|_2^2 \ge 0$, every term vanishes: $\operatorname{Var}(P_n) \to 0$, $\operatorname{Var}(Q_n) \to 0$, $\|\mu_{P_n} + \mu_{Q_n}\|_2 \to 0$, and $\|\mu_{P_n}\|_2^2 + \|\mu_{Q_n}\|_2^2 \to 2a$, forcing $\|\mu_{P_n}\|_2 \to \sqrt{a}$. Passing to a subsequence with $\mu_{P_n} \to u$ ($\|u\|_2 = \sqrt{a} > 0$), we get $\mu_{Q_n} \to -u$, and by Chebyshev's inequality $P_n \Rightarrow \delta_u$ and $Q_n \Rightarrow \delta_{-u}$. Lower semicontinuity of KL divergence then yields $t \ge \liminf_{n\to\infty} D(P_n \| Q_n) \ge D(\delta_u \| \delta_{-u}) = +\infty$, a contradiction.

For the $t \to \infty$ limit, set $P_\varepsilon := \delta_{\sqrt{a} e_1}$ and $Q_\varepsilon := (1 - \varepsilon)\delta_{-\sqrt{a} e_1} + \varepsilon \delta_{\sqrt{a} e_1}$ ($\varepsilon \in (0, 1)$). Then $(P_\varepsilon, Q_\varepsilon) \in \widetilde{\mathcal{G}}_{a, 2} \subset \mathcal{G}_{a, 2}$, $D(P_\varepsilon \| Q_\varepsilon) = \log(1/\varepsilon) < \infty$, and by Lemma 4(1) (compact support $\{-\sqrt{a} e_1, \sqrt{a} e_1\}$), $\lim_{\varepsilon \downarrow 0} D(P_\varepsilon * \mathcal{N}_\sigma \| Q_\varepsilon * \mathcal{N}_\sigma) = D(\mathcal{N}(\sqrt{a} e_1, \sigma^2 I_d) \| \mathcal{N}(-\sqrt{a} e_1, \sigma^2 I_d)) = \frac{2a}{\sigma^2}$.

**(4)** Under $\widetilde{\mathcal{G}}_{a, 2}$, the proof of (1) with $b := \sqrt{a / \tau}$ (so $\mathbb{E}_{P_q}[\|X\|_2^2] = a$ and $\mathbb{E}_{Q_q}[\|X\|_2^2] = (q/\tau)a < a$) replaces $2a$ by $a$, yielding $\widetilde{F}_{\mathrm{KL}}(t; a, 2) = t$ for all $t \in [0, a/(2\sigma^2)]$. In the proof of (2), $L_P \le a$ gives $\Delta_P \le a$, hence $t \le \Delta_P / (2\sigma^2) \le a/(2\sigma^2)$, proving $\widetilde{F}_{\mathrm{KL}}(t; a, 2) < t$ for all $t > a/(2\sigma^2)$. The ceiling pair $(P_\varepsilon, Q_\varepsilon)$ above already lies in $\widetilde{\mathcal{G}}_{a, 2}$, completing (4). $\square$

---

### Theorem 4 (Universal $(p, \beta)$ Trichotomy for Exponential-Power Noise and Exact Closed-Form Laplace Curve)
Let $d \ge 1$, $\beta \ge 1$, $\lambda > 0$, $p > 0$, $a > 0$, and let $\mu_Z \in \mathcal{P}(\mathbb{R}^d)$ have density $f_Z(z) = C_{\beta, \lambda, d} e^{-\lambda \|z\|_2^\beta}$.
1. **(Subcritical regime, $0 < p < \beta$):** $F_{\mathrm{KL}}(t; a, p) = t$ for **every** $t \in [0, \infty)$.
2. **(Critical regime, $p = \beta$):**
   $$F_{\mathrm{KL}}(t; a, \beta) = t \quad \Longleftrightarrow \quad 0 \le t \le 2a\lambda.$$
3. **(Supercritical regime, $p > \beta$):** For every $t > 0$, $F_{\mathrm{KL}}(t; a, p)$ is attained by an extremal pair $(P^*, Q^*) \in \mathcal{G}_{a, p}$ and satisfies $F_{\mathrm{KL}}(t; a, p) < t$ strictly, while $\lim_{t \downarrow 0} F_{\mathrm{KL}}(t; a, p) / t = 1$.
4. **(Exact closed-form curve for scalar Laplace noise, $\beta = 1, d = 1, p = 1$):** For $f_Z(z) = \frac{\lambda}{2} e^{-\lambda |z|}$ on $\mathbb{R}$,
   $$F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(t; a, 1) = \min(t,\, 2a\lambda) \qquad \text{for every } t \in [0, \infty).$$

*Proof.*
**(1)** Fix any $t > 0$. For small $q > 0$, set $\tau := t / \log(1/q)$, $b := (2a / (\tau + q))^{1/p}$, $P_q := (1-\tau)\delta_0 + \tau \delta_{b e_1}$, and $Q_q := (1-q)\delta_0 + q \delta_{b e_1}$. Then $(P_q, Q_q) \in \mathcal{G}_{a, p}$ and $D(P_q \| Q_q) < t$ with $D(P_q \| Q_q) \to t$. Applying DPI to $T_{1/2}(y) = \mathbf{1}_{\{\langle y, e_1\rangle \ge b/2\}}$ and Lemma 3(3) with $\eta = \frac{1}{2}$:
$$\mathbb{P}(\langle Z, e_1\rangle \ge b/2) \le 2^{d/\beta} \exp\!\left(-\frac{\lambda}{2}\left(\frac{b}{2}\right)^\beta\right) = 2^{d/\beta}\exp\!\left(-c_0 (\tau + q)^{-\beta/p}\right),$$
where $c_0 := \frac{\lambda}{2}(2a)^{\beta/p} 2^{-\beta} > 0$. Since $\beta / p > 1$, $(\tau + q)^{-\beta/p} \gg \tau^{-1} = \frac{\log(1/q)}{t}$ as $q \downarrow 0$, so $\mathbb{P}(\langle Z, e_1\rangle \ge b/2) = o(q)$ and $\mathbb{P}(\langle Z, e_1\rangle < -b/2) \to 0$. Thus $p'_q = \tau(1 + o(1))$, $q'_q = q(1 + o(1))$, and $d(p'_q \| q'_q) = t + o(1) \to t$.

**(2)** *Achievability ($0 \le t \le 2a\lambda$):* For $t \in (0, 2a\lambda)$, pick $c \in \big((t/(2a\lambda))^{1/\beta}, 1\big)$ and $\eta \in (0, 1)$ such that $(1-\eta) c^\beta (2a\lambda) > t$. With $\tau = t/\log(1/q)$, $b = (2a/(\tau + q))^{1/\beta}$, and $T_c(y) = \mathbf{1}_{\{\langle y, e_1\rangle \ge cb\}}$, Lemma 3(3) yields
$$\mathbb{P}(\langle Z, e_1\rangle \ge c b) \le \eta^{-d/\beta}\exp\!\big(-(1-\eta)\lambda c^\beta b^\beta\big) = \eta^{-d/\beta} q^{\frac{(1-\eta)c^\beta (2a\lambda)}{t(1+q/\tau)}} = o(q),$$
while $\mathbb{P}(\langle Z, e_1\rangle < -(1-c)b) \to 0$, so $d(p'_q \| q'_q) \to t$. Monotonicity closes the exact endpoint $t = 2a\lambda$.

*Converse ($t > 2a\lambda$):* Suppose $(P_n, Q_n) \in \mathcal{G}_{a, \beta}$ satisfies $D(P_n \| Q_n) \le t$ and $D(P_n * \mu_Z \| Q_n * \mu_Z) \to t$. Pass to a weakly convergent subsequence $P_n \Rightarrow P$, $Q_n \Rightarrow Q$ with $\mathbb{E}_{P_n}[\|X\|_2^\beta] \to L_P \in [0, 2a]$. By Lemma 4(2), $P = Q$, and Fatou's lemma gives $\Delta_{P, \beta} := L_P - \mathbb{E}_P[\|X\|_2^\beta] \le 2a - 2\mathbb{E}_P[\|X\|_2^\beta] \le 2a$.

Fix any $\varepsilon > 0$ (if $\beta = 1$, take $\varepsilon = 0$ and $K(1, 0) = 1$), any continuity radius $M > 0$ of $P$ (i.e. $P(\partial B_M) = 0$), and any $R > 2M$. Let $h_n(y) := p_n(y)\log(p_n(y)/q_n(y)) - p_n(y) + q_n(y) \ge 0$. Since $P = Q$, $\lim_{n\to\infty} \int_{B_R} h_n(y)\, dy = 0$. On $B_R^c$, Lemma 3(2) gives
$$\int_{\|y\|_2 > R} h_n(y)\, dy \le \lambda(1 + \varepsilon)\mathbb{E}\big[\|X_n + Z\|_2^\beta \mathbf{1}_{\{\|X_n + Z\|_2 > R\}}\big] + \big(1 + 2a\lambda K(\beta, \varepsilon)\big)\left(\mathbb{P}(\|Y_{Q_n}\|_2 > R) + \mathbb{P}(\|Y_{P_n}\|_2 > R)\right),$$
where $X_n \sim P_n$ is independent of $Z$. Applying Lemma 3(1) to $\|X_n + Z\|_2^\beta \le (1 + \varepsilon)\|X_n\|_2^\beta + K(\beta, \varepsilon)\|Z\|_2^\beta$:
- For the $Z$-term, splitting on $\{\|X_n\|_2 \le R/2\}$ vs. $\{\|X_n\|_2 > R/2\}$ and using independence of $X_n$ and $Z$:
  $$\mathbb{E}\big[\|Z\|_2^\beta \mathbf{1}_{\{\|X_n + Z\|_2 > R\}}\big] \le \mathbb{E}\big[\|Z\|_2^\beta \mathbf{1}_{\{\|Z\|_2 > R/2\}}\big] + \mathbb{E}[\|Z\|_2^\beta]\,\mathbb{P}(\|X_n\|_2 > R/2) \le \mathbb{E}\big[\|Z\|_2^\beta \mathbf{1}_{\{\|Z\|_2 > R/2\}}\big] + \frac{2a\,\mathbb{E}[\|Z\|_2^\beta]}{(R/2)^\beta}.$$
- For the $X_n$-term, splitting on $\{\|X_n\|_2 \le M\}$ vs. $\{\|X_n\|_2 > M\}$:
  $$\mathbb{E}\big[\|X_n\|_2^\beta \mathbf{1}_{\{\|X_n + Z\|_2 > R\}}\big] \le M^\beta \mathbb{P}(\|Z\|_2 > R - M) + \mathbb{E}[\|X_n\|_2^\beta] - \mathbb{E}\big[\|X_n\|_2^\beta \mathbf{1}_{\{\|X_n\|_2 \le M\}}\big].$$
- For the tail probabilities, Markov's inequality bounds $\mathbb{P}(\|Y_{P_n}\|_2 > R)$ and $\mathbb{P}(\|Y_{Q_n}\|_2 > R)$ uniformly by $2^{\beta - 1}(2a + \mathbb{E}[\|Z\|_2^\beta]) / R^\beta$.

Now take limits in the exact order: (i) $n \to \infty$ (with $\varepsilon, M, R$ fixed), using $\int_{B_R} h_n \to 0$, $\mathbb{E}[\|X_n\|_2^\beta] \to L_P$, and $\mathbb{E}[\|X_n\|_2^\beta \mathbf{1}_{\{\|X_n\|_2 \le M\}}] \to \mathbb{E}_P[\|X\|_2^\beta \mathbf{1}_{\{\|X\|_2 \le M\}}]$ (bounded continuous on $B_M$ with $P(\partial B_M) = 0$); (ii) $R \to \infty$ (with $\varepsilon, M$ fixed), which eliminates all $R^{-\beta}$, $M^\beta \mathbb{P}(\|Z\|_2 > R - M)$, and $\mathbb{E}[\|Z\|_2^\beta \mathbf{1}_{\{\|Z\|_2 > R/2\}}]$ terms; (iii) $M \to \infty$ along continuity radii of $P$ (monotone convergence gives $\mathbb{E}_P[\|X\|_2^\beta \mathbf{1}_{\{\|X\|_2 \le M\}}] \uparrow \mathbb{E}_P[\|X\|_2^\beta]$); and (iv) $\varepsilon \downarrow 0$. This yields
$$t \le \lambda\big(L_P - \mathbb{E}_P[\|X\|_2^\beta]\big) = \lambda \Delta_{P, \beta} \le 2a\lambda,$$
contradicting $t > 2a\lambda$.

**(3)** Weak compactness of $\mathcal{K}_t$, Lemma 4(1) (weak continuity on $p > \beta$), and Lemma 2 give extremal attainment and $F_{\mathrm{KL}}(t; a, p) < t$ for every $t > 0$. For $\lim_{t\downarrow 0} F_{\mathrm{KL}}(t; a, p)/t = 1$, use the exact construction of Theorem 2(3) with $b = (4a/(3\tau))^{1/p}$; by Lemma 3(3) with $\eta = \frac{1}{2}$, $\mathbb{P}(\langle Z, e_1\rangle \ge b/2) \le 2^{d/\beta}\exp(-c_1 \tau^{-\beta/p}) = o(\tau^2)$ for every $p > 0$, so $d(p'_\tau \| q'_\tau) / t(\tau) \to 1$.

**(4)** For scalar Laplace noise $f_Z(z) = \frac{\lambda}{2} e^{-\lambda |z|}$ and any $x, y \in \mathbb{R}$, writing $\Delta := |x - y| \ge 0$, the exact translated Laplace KL formula (established in Wang, Gao, & Calmon 2021/2023, `arXiv:2102.02976`, Appendix B.3, and also obtained as the $\alpha \to 1$ KL limit of Mironov 2017, Proposition 6 for shifted Laplace Rényi divergence) gives
$$D(\mathrm{Lap}(\lambda, x) \| \mathrm{Lap}(\lambda, y)) = \int_{-\infty}^\infty \frac{\lambda}{2} e^{-\lambda |z|} \lambda\big(|z + \Delta| - |z|\big)\, dz = \lambda \Delta + e^{-\lambda \Delta} - 1 \le \lambda \Delta \le \lambda(|x| + |y|).$$
(Verify directly: for $z \ge 0$, $|z+\Delta| - |z| = \Delta$; for $-\Delta \le z < 0$, $|z+\Delta| - |z| = \Delta + 2z$; for $z < -\Delta$, $|z+\Delta| - |z| = -\Delta$. Integrating against $\frac{\lambda}{2} e^{-\lambda |z|}$ gives $\frac{\lambda\Delta}{2} + \frac{\lambda}{2}\int_0^\Delta (\Delta - 2u) e^{-\lambda u} du - \frac{\lambda\Delta}{2} e^{-\lambda\Delta} = \lambda\Delta + e^{-\lambda\Delta} - 1$, and $e^{-s} - 1 \le 0$ for all $s \ge 0$.)
Applying the coupling bound (cf. Wang, Gao, & Calmon 2021/2023, `arXiv:2102.02976`, Lemma 4) via joint convexity of KL divergence on the product coupling $P \otimes Q$, for every $(P, Q) \in \mathcal{G}_{a, 1}$:
$$D(P * \mathrm{Lap}(\lambda) \| Q * \mathrm{Lap}(\lambda)) \le \iint D(\mathrm{Lap}(\lambda, x) \| \mathrm{Lap}(\lambda, y))\, dP(x)\, dQ(y) \le \lambda\big(\mathbb{E}_P[|X|] + \mathbb{E}_Q[|X|]\big) \le 2a\lambda.$$
Combining this global ceiling with DPI ($F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(t; a, 1) \le t$), part (2) ($F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(t; a, 1) = t$ for $0 \le t \le 2a\lambda$), and monotonicity ($F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(t; a, 1) \ge F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(2a\lambda; a, 1) = 2a\lambda$ for $t \ge 2a\lambda$) yields $F_{\mathrm{KL}}^{\mathrm{Lap}(\lambda)}(t; a, 1) = \min(t, 2a\lambda)$ for every $t \in [0, \infty)$. $\square$

---

## 5. Exact Scope Caveats and Open Questions

1. **Quantitative exponent gap for $p > 2$ as $t \downarrow 0$:** Theorem 2(2) proves the explicit non-asymptotic lower bound on the contraction gap $t - F_{\mathrm{KL}}(t; a, p) \ge t\,\mathsf{Q}(\Theta(t^{-1/(p-2)}(\log(1/t))^{1/p}))$ (from the upper bound on $F_{\mathrm{KL}}(t; a, p)$, with stretched-exponential exponent $-\frac{2}{p-2}$), while Theorem 2(3) establishes the two-point upper bound on the gap $t - F_{\mathrm{KL}}(t; a, p) \le O(t\exp(-c t^{-2/p}))$ (from the lower bound on $F_{\mathrm{KL}}(t; a, p)$, with exponent $-\frac{2}{p}$). Determining the exact asymptotic stretched-exponential rate of $t - F_{\mathrm{KL}}(t; a, p)$ as $t \downarrow 0$ for $p > 2$ remains an open quantitative sharpening.
2. **Intermediate critical profile for Gaussian $p = 2$ on $(a/\sigma^2, \infty)$:** Unlike scalar Laplace noise ($\beta = 1$), where the critical threshold and global ceiling coincide ($2a\lambda$), Gaussian noise ($\beta = 2$) has a factor-of-$2$ separation between $t^\star = a/\sigma^2$ and $F_{\mathrm{KL}}(\infty; a, 2) = 2a/\sigma^2$. While Theorem 3 proves $F_{\mathrm{KL}}(t; a, 2) < \min(t, 2a/\sigma^2)$ strictly for every $t > a/\sigma^2$, the exact closed-form value of $F_{\mathrm{KL}}(t; a, 2)$ on $(a/\sigma^2, \infty)$ remains open.
3. **Sub-exponential heavy-tailed noise ($0 < \beta < 1$):** Theorem 4 requires $\beta \ge 1$ so that $u \mapsto u^\beta$ is convex in Lemma 3(1)–(2); sub-exponential noise ($0 < \beta < 1$, where $(A+B)^\beta \le A^\beta + B^\beta$ holds without any $(1+\varepsilon)$ factor) is not treated here.
4. **Executable verification scope (`verify.py`):** [verify.py](./verify.py) is a pure Python 3 standard-library exact `Fraction` interval-arithmetic check suite (zero floats, zero `assert`s, immutable `Interval` with fail-closed validation and negative controls). It checks finite rational grids, selected identities, and concrete witnesses—it does **not** mechanically establish universal inequalities, limiting arguments, converses, or exact curves (all of which are proved analytically above). Specifically, `verify.py` executes:
   - *Section 0:* fail-closed helper validation, negative controls (including rejected `Interval` mutation, inverted/non-`Fraction`/uninitialized/spoofed `Interval` checks in both `require_iv` and `iv_pow_int(..., 0)`), and basic transcendental enclosures ($\pi, e, \ln 2, \mathsf{Q}(1), \mathsf{Q}(5)$, and $2\mathsf{Q}(u) < e^{-u^2/2}$ on five rational $u$).
   - *Section 1:* finite-grid evaluations of $\Psi_{\mathrm{PW}}(t, \delta) > t$ and $\Phi_{\mathrm{PW}}^{(\epsilon)}(t) > t$ when $a > 2\alpha/e$, the Lemma 1(3) constant identity on five $\alpha$ values and strictness of $(1-\alpha)\delta^\alpha + \alpha\delta < \delta^\alpha$ on a finite $(\alpha, \delta)$ grid, and the sharpened Theorem 1(2) bound on a finite $(p, \sigma, \alpha, a, t)$ grid (evaluating `iv_Q` directly for arguments $\le 40$ and checking positive finite argument bounds above $40$).
   - *Section 2:* six concrete $(p, d, \sigma, a, t)$ instances of the Theorem 2(2) semigroup split—using a conservative upper rational substitute $S_{\mathrm{val}} = \max(2, 16 L_{\mathrm{hi}}/t, 32/t)$ for $S(t)$ and a $10^{-12}$ interval slack on the `tail_check` equality around $t/8$ (and on the upper ratio bound in Section 2(b))—plus three concrete two-point witnesses ($p \in \{3, 4, 6\}$) achieving output/input KL ratio $> 0.999999$.
   - *Section 3:* seven concrete asymmetric-threshold witnesses in $(a/(8\sigma^2), a/\sigma^2)$ under $\mathcal{G}_{a, 2}$, three exponent checks illustrating failure of symmetric $b/2$ thresholding for $t > a/4$, one separate-constraint witness under $\widetilde{\mathcal{G}}_{a, 2}$ at $t = 9/20$, and three concrete rational instances of the global ceiling algebraic decomposition identity (not the ceiling-approaching family).
   - *Section 4:* finite-grid checks of Lemma 3(1) for $\beta \in \{1, 2, 3, 4\}$ with sharpness at $B = \delta A$, two subcritical $p = 1, \beta = 2$ witnesses at $t \in \{10, 50\}$, evaluations of the closed-form scalar Laplace translate KL formula $\lambda\Delta + e^{-\lambda\Delta} - 1 \in (0, \lambda\Delta)$ on a $3 \times 3$ $(\lambda, \Delta)$ grid, and three Laplace asymmetric-threshold witnesses below the corner ($t = 0.99 \cdot 2a\lambda$, achieving output KL in $(0.98 \cdot 2a\lambda, 2a\lambda]$).

---

## References

- Y. Polyanskiy and Y. Wu (2016), *"Dissipation of Information in Channels With Input Constraints"*, *IEEE Trans. Inf. Theory* **62**(1):35–55 (online 2015), DOI `10.1109/TIT.2015.2482978`, `arXiv:1405.3629v3`.
- Y. Polyanskiy and Y. Wu (2017), *"Strong Data-Processing Inequalities for Channels and Bayesian Networks"*, in *Convexity and Concentration* (IMA Vol. 161), Springer, pp. 211–249, DOI `10.1007/978-1-4939-7005-6_7`, `arXiv:1508.06025`.
- F. P. Calmon, Y. Polyanskiy, and Y. Wu (2018), *"Strong Data Processing Inequalities for Input Constrained Additive Noise Channels"*, *IEEE Trans. Inf. Theory* **64**(3):1879–1892 (online 2017), DOI `10.1109/TIT.2017.2782359`, `arXiv:1512.06429v2`.
- H. Wang, R. Gao, and F. P. Calmon (2023), *"Generalization Bounds for Noisy Iterative Algorithms Using Properties of Additive Noise Channels"*, *J. Mach. Learn. Res.* **24**(26):1–43, `arXiv:2102.02976` (2021).
- I. Mironov (2017), *"Rényi Differential Privacy"*, in *Proc. IEEE 30th Computer Security Foundations Symposium (CSF)*, pp. 263–275, DOI `10.1109/CSF.2017.11`, `arXiv:1702.07476`.
- I. Sason and S. Verdú (2016), *"$f$-Divergence Inequalities"*, *IEEE Trans. Inf. Theory* **62**(11):5973–6006, DOI `10.1109/TIT.2016.2603151`, `arXiv:1508.00335`.
- M. Raginsky (2016), *"Strong Data Processing Inequalities and $\Phi$-Sobolev Inequalities for Discrete Channels"*, *IEEE Trans. Inf. Theory* **62**(6):3355–3389, DOI `10.1109/TIT.2016.2549542`, `arXiv:1411.3575`.
- B. Klartag and O. Ordentlich (2025), *"The Strong Data Processing Inequality Under the Heat Flow"*, *IEEE Trans. Inf. Theory* **71**(5):3317–3333, DOI `10.1109/TIT.2025.3548961`, `arXiv:2406.03427`.
- E. C. Posner (1975), *"Random Coding Strategies for Minimum Entropy"*, *IEEE Trans. Inf. Theory* **21**(4):388–391, DOI `10.1109/TIT.1975.1055416`.
- J. E. Cohen, J. H. B. Kemperman, and G. Zbăganu (1998), *Comparisons of Stochastic Matrices, with Applications in Information Theory, Statistics, Economics, and Population Sciences*, Birkhäuser, ISBN `978-0-8176-4082-8`.
