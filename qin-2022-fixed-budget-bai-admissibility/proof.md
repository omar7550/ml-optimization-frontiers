# Strict Pointwise Dominance Over Uniform Sampling on Multi-Arm Bernoulli and Binomial Bandits, Unconditional BAE Collapse, and Open-Gate Elimination Obstruction Across One-Parameter Exponential Families

## 0. Problem Statement, Pedigree, and Attribution

### 0.1 Primary Target Problems

We resolve **Open Problem 2** of Chao Qin (COLT 2022) and the open multi-arm Bernoulli question of Wang, Ariu, and Proutiere (ICML 2024) affirmatively (with strict pointwise dominance everywhere) for all $K \ge 3$ Bernoulli and Binomial$(M, p)$ bandits, and characterize unconditional and open-gate elimination across one-parameter natural exponential families (NEFs):

1. **Chao Qin (COLT 2022)**, *"Open Problem: Optimal Best Arm Identification with Fixed Budget"*, *Proceedings of the 35th Annual Conference on Learning Theory (COLT 2022)*, PMLR Vol. 178, pp. 5650–5654 (`arXiv:2303.00950`, Section 3, p. 3):
   > **Open Problem 2** (paraphrased faithfully from Section 3): Determine whether there exists an adaptive fixed-budget best-arm identification algorithm, other than uniform sampling itself, that performs uniformly no worse than uniform sampling across all instances.
   *(Note: our `AGE` algorithm in Theorem 2 achieves the strictly stronger property of strictly improving upon uniform sampling's large-deviation exponent at every single instance for $K \ge 3$ Bernoulli and Binomial$(M, p)$ bandits.)*
2. **Po-An Wang, Kaito Ariu, and Alexandre Proutiere (ICML 2024)**, *"On Universally Optimal Algorithms for A/B Testing"*, PMLR Vol. 235 (`arXiv:2308.12000v4`, Section 5 and Conclusion):
   - Resolved Open Problem 2 negatively for **$K = 2$ Bernoulli bandits** (proving uniform sampling is large-deviation admissible for two-armed Bernoulli bandits).
   - Characterized the exact asymptotic error exponent of **Successive Rejects (SR)** for $K \ge 3$ Bernoulli bandits, proved that uniform sampling strictly outperforms SR on Bernoulli instances (e.g., $\mu = (0.5, 0.3, 0.3)$ at $K = 3$), and explicitly left open in their conclusion whether any adaptive algorithm dominates uniform sampling in the multi-arm ($K \ge 3$) Bernoulli setting.

### 0.2 Attribution of Prior Partial Overlaps and Exact Novelty Breakdown

We attribute prior partial resolutions explicitly and distinguish our new theorems:

- **Fixed-budget complexity non-existence (Open Problem 1):** Rémy Degenne (COLT 2023, `arXiv:2303.09468`) and Motti Goldberger (`arXiv:2607.11635v1`, July 2026) resolved Qin's Open Problem 1 negatively (no adaptive algorithm uniformly attains the static-oracle error exponent $\Gamma^*_{\mathrm{na}}(\mu)$ across all instances).
- **Large-deviation analysis of monitored elimination (Continuous Rejects):** Po-An Wang, Ruo-Chun Tzeng, and Alexandre Proutiere (NeurIPS 2023, *"Best Arm Identification with Fixed Budget: A Large Deviation Perspective"*) developed a large-deviation framework for Successive Rejects and Continuous Rejects (CR), a continuously monitored elimination policy. Whereas CR uses a general empirical-gap/Chernoff-style elimination criterion designed around asymptotic optimality heuristics and does not establish uniform dominance over uniform sampling on $K \ge 3$ Bernoulli bandits, our `AGE` algorithm uses the explicit closed-form Bernoulli top-two KL-ratio gate $\alpha \cdot \min(\frac{1 - x_r}{1 - x_{[2]}}, 2) \ge 1$ certified by Lemma 2.1's exact integral remainder to guarantee strict dominance at every instance.
- **$K = 2$ Bernoulli admissibility and $K \ge 3$ SR failure:** Wang, Ariu, and Proutiere (ICML 2024, `arXiv:2308.12000v4`) proved large-deviation admissibility of uniform sampling for $K = 2$ Bernoulli bandits and exact SR analysis for $K \ge 3$.
- **$K \ge 3$ homoscedastic equal-variance Gaussian dominance:** Guido Imbens, Chao Qin, and Stefan Wager (EC'25 abstract; `arXiv:2506.05329`, June 2025, Example 1) resolved Qin's Open Problem 2 affirmatively **solely under homoscedastic equal-variance Gaussian rewards** $\mathcal{N}(\mu_i, \sigma^2)$ using unconditional Batched Arm Elimination (BAE) under the strict first-batch inequality $\beta_K > \frac{K}{2(K-1)}$ (with weak dominance at equality $\beta_K = \frac{K}{2(K-1)}$ following from our Theorem 1(1) endpoint analysis).

**What this paper establishes for the first time:**

1. **Theorem 1 (Universal Impossibility of Unconditional BAE on Seven Canonical NEFs & Explicit Compact-Domain Lower Bound):** We define the elimination-to-Chernoff infimum $\kappa_K(\mathcal{F}) := \inf_{\mu \in \mathcal{S}_K(\mathcal{F})} \Gamma_K(\mu)/\Gamma_2(\mu)$, prove $\kappa_K(\mathcal{F}) \in [1, \frac{2(K-1)}{K}]$ for every regular one-parameter natural exponential family (NEF), and prove $\kappa_K(\mathcal{F}) = 1$ for **Bernoulli, Binomial$(M, p)$, Poisson, Exponential, Gamma$(r)$, Geometric, and Negative Binomial$(r)$** bandits. Consequently, **every** unconditional Batched Arm Elimination schedule with first-batch fraction $\beta_K < 1$ (including Imbens–Qin–Wager BAE for every $\beta_K < 1$ and Audibert–Bubeck–Munos Successive Rejects) **fails** to perform uniformly no worse than uniform sampling on all seven families for all $K \ge 3$. Conversely, on any compact mean subdomain $[L, U] \Subset \mathcal{M}$ with variance bounds $0 < v_{\min} \le V(\mu) \le v_{\max} < \infty$ ($r := v_{\min}/v_{\max}$, $c := \frac{K-2}{K}$), we prove the explicit closed-form lower bound
   $$\kappa_K(\mathcal{F}_{[L, U]}) \;\ge\; 1 + c r + \frac{2 c r (1 - r)}{K^2} \;\ge\; 1 + \frac{K - 2}{K} \cdot \frac{v_{\min}}{v_{\max}},$$
   recovering the exact homoscedastic Gaussian ceiling $\frac{2(K-1)}{K}$ when $r = 1$ with zero loss (without claiming sharpness for $0 < r < 1$). **Corollary 1.1** proves that standard Successive Rejects satisfies $\beta_K^{\mathrm{SR}} = 1/\overline{\log}(K) < \frac{K}{2(K-1)}$ for every $K \ge 4$ (strict failure even on homoscedastic Gaussians for $K \ge 4$; exact weak tie at $K = 3$ on Gaussian and strict failure on Bernoulli already at $K = 3$).
2. **Theorem 2 (Strict Pointwise Dominance Everywhere on Bernoulli and Binomial$(M, p)$ Bandits for All $K \ge 3$):** Despite Theorem 1, uniform sampling is **large-deviation inadmissible** on $\mathcal{S}_K^{\mathrm{Ber}}$ and $\mathcal{S}_K^{\mathrm{Bin}(M)}$ for every $K \ge 3$. We construct the elementary, completely parameter-free **Adaptive KL-Gated Elimination (`AGE`)** algorithm, governed by the closed-form top-two gate $\alpha \cdot \min\!\big(\frac{1 - x_r}{1 - x_{[2]}},\, 2\big) \ge 1$, and give an entirely self-contained, elementary proof (method of types, an exact one-line integral inequality for binary KL in Lemma 2.1, and $4$-strong convexity of binary KL in Lemma 2.2) that `AGE` achieves **strictly higher efficiency exponent than uniform sampling at every single instance** $\mu \in \mathcal{S}_K^{\mathrm{Ber}}$ (including equal-gap instances $\mu_2 = \dots = \mu_K$):
   $$\forall K \ge 3,\quad \forall \mu \in \mathcal{S}_K^{\mathrm{Ber}}:\qquad \mathfrak{e}^{\mathrm{AGE}}(\mu) \;\ge\; \mathfrak{e}^{\mathrm{Unif}}(\mu) + \Delta_*(\mu) \;>\; \mathfrak{e}^{\mathrm{Unif}}(\mu),$$
   with an explicit closed-form strict improvement margin $\Delta_*(\mu) > 0$. **Corollary 2.1** extends this directly to $\mathrm{Binomial}(M, p)$ and introduces a $K$-arm early-elimination enhancement down to $\alpha = 1/(K-1)$.
3. **Theorem 3 (Upper-Tail Divergence-to-Chernoff Criterion $\Lambda_+(\mathcal{F})$ and Open-Gate Elimination Obstruction for Unbounded Non-Gaussian NEFs):** We introduce the family invariant
   $$\Lambda_+(\mathcal{F}) := \sup_{x_1 < m \in \mathcal{M}} \liminf_{\theta_1 \to \theta_+^-} \frac{d(x_1, \mu(\theta_1))}{d_{\mathrm{Ch}}(\mu(\theta_1), m)},$$
   compute it in closed form across all canonical NEFs ($\Lambda_+ = +\infty$ for Bernoulli/Binomial; $\Lambda_+ = 2$ for homoscedastic Gaussian; $\Lambda_+ = (1 - 2^{1-p})^{-1}$ for power-law log-partition functions $A(\theta) \sim c\theta^p$, $p > 1$; and $\Lambda_+ = 1$ for **Poisson, Exponential, Gamma$(r)$, Geometric, and Negative Binomial$(r)$**), and prove that whenever $\Lambda_+(\mathcal{F}) = 1$, **no uniform-prefix open-gate arm-elimination policy** (eliminating any arm on any nonempty open empirical-mean set at any budget fraction $\alpha < 1$) can perform uniformly no worse than uniform sampling.
4. **Theorem 4 (Sharpness Converses, Reflected-Poisson Counterexample, and Exact Rational Negative Controls):** Establishes exact sharpness of $\inf_{\mu_1 \in (b, 1)} d_{\mathrm{Ber}}(a, \mu_1) / d_{\mathrm{Ber}}(b, \mu_1) = \frac{1-a}{1-b}$ for Lemma 2.1 and the pairwise KL safety certificate in the active unclipped gate regime, necessity of $K \ge 3$ (vacuity of the top-two gate for $K = 2$, matching Wang–Ariu–Proutiere ICML 2024), and an exact reflected-Poisson example ($A(\theta) = e^{-\theta}, V(\mu) = -\mu$ on $(-\infty, 0)$) proving that a positive variance ratio $v_{\min}/v_{\max} > 0$ is sufficient for $\kappa_K > 1$ (Theorem 1(3), attaining the Gaussian ceiling $\frac{2(K-1)}{K}$ at $r = 1$) but **not necessary** even for attaining $\kappa_K = \frac{2(K-1)}{K}$—all verified with zero-float, zero-tolerance exact rational interval arithmetic in `verify.py`.

---

## 1. Preliminaries and Information-Geometric Setup

### 1.1 Regular One-Parameter Natural Exponential Families

Let $\mathcal{F} = \{P_\theta : \theta \in \Theta\}$ be a regular one-parameter natural exponential family (NEF) on $\mathbb{R}$ with density $dP_\theta(y) = \exp(\theta y - A(\theta))\, d\nu(y)$ relative to a non-degenerate reference measure $\nu$ on $\mathbb{R}$, where $\Theta = (\theta_-, \theta_+) \subseteq \mathbb{R}$ is an open interval ($-\infty \le \theta_- < \theta_+ \le +\infty$) and the log-partition function $A : \Theta \to \mathbb{R}$ is $C^\infty$ and strictly convex ($A''(\theta) > 0$ for all $\theta \in \Theta$). Let
$$\mathcal{M} := A'(\Theta) = (M_-, M_+) \subseteq \mathbb{R}$$
be the open mean-parameter domain, with smooth strictly increasing inverse $\theta : \mathcal{M} \to \Theta$ and variance function $V(\mu) := A''(\theta(\mu)) > 0$. Let $\phi : \overline{\mathcal{M}} \to (-\infty, +\infty]$ be the Legendre–Fenchel conjugate of $A$:
$$\phi(x) := \sup_{\theta \in \Theta} \big(\theta x - A(\theta)\big),$$
so that for $x \in \mathcal{M}$, $\phi(x) = \theta(x) x - A(\theta(x))$, $\phi'(x) = \theta(x)$, and $\phi''(x) = 1/V(x) > 0$.

For any $x \in \overline{\mathcal{M}}$ and $\mu \in \mathcal{M}$, the Kullback–Leibler divergence from $P_{\theta(x)}$ to $P_{\theta(\mu)}$ coincides with the Bregman divergence generated by $\phi$:
$$d(x, \mu) := \phi(x) + A(\theta(\mu)) - \theta(\mu) x = \phi(x) - \phi(\mu) - \phi'(\mu)(x - \mu) \ge 0, \tag{1.1}$$
with equality if and only if $x = \mu$. Moreover, $x \mapsto d(x, \mu)$ is strictly convex on $\overline{\mathcal{M}}$ (strictly decreasing on $[M_-, \mu]$ and strictly increasing on $[\mu, M_+]$), and $\mu \mapsto d(x, \mu)$ is strictly decreasing on $(M_-, x]$ and strictly increasing on $[x, M_+)$ because $\frac{\partial}{\partial \mu} d(x, \mu) = (\mu - x) / V(\mu)$.

| Family $\mathcal{F}$ | $\Theta = (\theta_-, \theta_+)$ | $A(\theta)$ | $\mathcal{M} = (M_-, M_+)$ | $V(\mu)$ | $d(x, \mu)$ |
|---|---|---|---|---|---|
| Gaussian $\mathcal{N}(\mu, \sigma^2)$ | $(-\infty, +\infty)$ | $\frac{\sigma^2}{2}\theta^2$ | $(-\infty, +\infty)$ | $\sigma^2$ | $\frac{(x-\mu)^2}{2\sigma^2}$ |
| Bernoulli $\mathrm{Ber}(\mu)$ | $(-\infty, +\infty)$ | $\log(1 + e^\theta)$ | $(0, 1)$ | $\mu(1-\mu)$ | $x\log\frac{x}{\mu} + (1-x)\log\frac{1-x}{1-\mu}$ |
| Binomial $\mathrm{Bin}(M, p)$ | $(-\infty, +\infty)$ | $M\log(1 + e^\theta)$ | $(0, M)$ | $\mu(1 - \mu/M)$ | $M\, d_{\mathrm{Ber}}(x/M, \mu/M)$ |
| Poisson $\mathrm{Poi}(\mu)$ | $(-\infty, +\infty)$ | $e^\theta$ | $(0, +\infty)$ | $\mu$ | $x\log\frac{x}{\mu} - x + \mu$ |
| Exponential $\mathrm{Exp}(1/\mu)$ | $(-\infty, 0)$ | $-\log(-\theta)$ | $(0, +\infty)$ | $\mu^2$ | $\frac{x}{\mu} - 1 - \log\frac{x}{\mu}$ |
| Gamma $\mathrm{Gam}(r, r/\mu)$ | $(-\infty, 0)$ | $-r\log(-\theta)$ | $(0, +\infty)$ | $\mu^2/r$ | $r\!\left(\frac{x}{\mu} - 1 - \log\frac{x}{\mu}\right)$ |
| Geometric / NegBin$(r)$ | $(-\infty, 0)$ | $-r\log(1 - e^\theta)$ | $(0, +\infty)$ | $\mu + \mu^2/r$ | $x\log\frac{x}{\mu} - (x+r)\log\frac{x+r}{\mu+r}$ |

### 1.2 Fixed-Budget Best-Arm Identification, Efficiency Exponents, and Admissibility

Fix an integer $K \ge 2$ and let
$$\mathcal{S}_K(\mathcal{F}) := \Big\{ \mu = (\mu_1, \dots, \mu_K) \in \mathcal{M}^K : \exists!\, I^*(\mu) \in [K] \text{ with } \mu_{I^*(\mu)} > \max_{j \neq I^*(\mu)} \mu_j \Big\}$$
be the class of $K$-armed bandit instances in $\mathcal{F}$ with a unique optimal arm. Given a fixed budget $T \in \mathbb{N}$, a fixed-budget best-arm identification (FB-BAI) policy $\pi$ sequentially selects an arm $A_t \in [K]$ at each round $t = 1, \dots, T$ based on the history $\mathcal{H}_{t-1} = (A_1, Y_1, \dots, A_{t-1}, Y_{t-1})$, observes an independent reward $Y_t \sim P_{\theta(\mu_{A_t})}$, and outputs a recommendation $\hat{I}_T \in [K]$. Its misidentification probability and **large-deviation efficiency exponent** (Imbens, Qin, and Wager 2025; reciprocal of Qin's asymptotic complexity $\limsup_{T\to\infty} T/\log(1/p_{\mu, T})$) are
$$p_{\mu, T}^\pi := \mathbb{P}_\mu^\pi\!\big(\hat{I}_T \neq I^*(\mu)\big), \qquad \mathfrak{e}^\pi(\mu) := \liminf_{T \to \infty} -\frac{1}{T} \log p_{\mu, T}^\pi.$$

**Definition 1.1 (Large-Deviation Dominance and Admissibility).** Let $\mathcal{S} \subseteq \mathcal{S}_K(\mathcal{F})$. A policy $\tilde{\pi}$ *uniformly dominates* $\pi$ on $\mathcal{S}$ if $\mathfrak{e}^{\tilde{\pi}}(\mu) \ge \mathfrak{e}^\pi(\mu)$ for all $\mu \in \mathcal{S}$ and there exists $\mu_0 \in \mathcal{S}$ with $\mathfrak{e}^{\tilde{\pi}}(\mu_0) > \mathfrak{e}^\pi(\mu_0)$. It *strictly dominates $\pi$ everywhere* on $\mathcal{S}$ if $\mathfrak{e}^{\tilde{\pi}}(\mu) > \mathfrak{e}^\pi(\mu)$ for every $\mu \in \mathcal{S}$. A policy $\pi$ is *large-deviation admissible* on $\mathcal{S}$ if no policy $\tilde{\pi}$ uniformly dominates $\pi$ on $\mathcal{S}$.

### 1.3 Pairwise Chernoff Information and $K$-Arm Elimination Exponents

For any $\mu_1, \mu_2 \in \mathcal{M}$ with $\theta_1 = \theta(\mu_1)$, $\theta_2 = \theta(\mu_2)$, the **pairwise Chernoff information** is
$$d_{\mathrm{Ch}}(\mu_1, \mu_2) := \inf_{z \in \overline{\mathcal{M}}} \big(d(z, \mu_1) + d(z, \mu_2)\big). \tag{1.2}$$

**Lemma 1.1 (Exact Natural-Parameter Formula for Generalized $m$-Arm Chernoff Information).** *For any integer $m \ge 2$ and any $\mu_1 > \mu_0$ in $\mathcal{M}$ with $\theta_1 = \theta(\mu_1) > \theta_0 = \theta(\mu_0)$, the unique minimizer of $z \mapsto d(z, \mu_1) + (m - 1)\, d(z, \mu_0)$ over $\overline{\mathcal{M}}$ is*
$$z_m^*(\mu_1, \mu_0) = A'\!\left(\frac{\theta_1 + (m - 1)\theta_0}{m}\right) \in (\mu_0, \mu_1),$$
*with exact minimum value*
$$\Psi_m(\mu_1, \mu_0) := \inf_{z \in \overline{\mathcal{M}}} \big(d(z, \mu_1) + (m - 1)\, d(z, \mu_0)\big) = A(\theta_1) + (m - 1) A(\theta_0) - m A\!\left(\frac{\theta_1 + (m - 1)\theta_0}{m}\right). \tag{1.3}$$
*In particular, $d_{\mathrm{Ch}}(\mu_1, \mu_0) = \Psi_2(\mu_1, \mu_0) = A(\theta_1) + A(\theta_0) - 2 A\!\left(\frac{\theta_1 + \theta_0}{2}\right)$.*

*Proof.* Using (1.1),
$$\begin{aligned}
\inf_{z \in \overline{\mathcal{M}}} \big(d(z, \mu_1) + (m - 1)\, d(z, \mu_0)\big)
&= A(\theta_1) + (m - 1) A(\theta_0) - m \sup_{z \in \overline{\mathcal{M}}} \left( \frac{\theta_1 + (m - 1)\theta_0}{m}\, z - \phi(z) \right) \\
&= A(\theta_1) + (m - 1) A(\theta_0) - m A\!\left(\frac{\theta_1 + (m - 1)\theta_0}{m}\right),
\end{aligned}$$
where the last equality holds by Legendre–Fenchel biconjugacy $\phi^* = A$ on the open interval $\Theta$. Differentiating $z \mapsto d(z, \mu_1) + (m-1)d(z, \mu_0)$ gives $m\phi'(z) - \theta_1 - (m-1)\theta_0 = 0$, uniquely solved by $z_m^* = A'((\theta_1 + (m-1)\theta_0)/m)$, which lies strictly in $(\mu_0, \mu_1)$ because $A'$ is strictly increasing. $\square$

For any $\mu \in \mathcal{S}_K(\mathcal{F})$ with unique best arm $I^*(\mu) = 1$ (without loss of generality, $\mu_1 > \mu_2 \ge \dots \ge \mu_K$), define
$$\Gamma_2(\mu) := \min_{j \neq 1} d_{\mathrm{Ch}}(\mu_1, \mu_j) = d_{\mathrm{Ch}}(\mu_1, \mu_2), \qquad \Gamma_K(\mu) := \inf_{\substack{\lambda \in \overline{\mathcal{M}}^K \\ \lambda_1 \le \min_{j \ge 2} \lambda_j}} \sum_{i=1}^K d(\lambda_i, \mu_i). \tag{1.4}$$
By Glynn and Juneja (2004) and Kaufmann, Cappé, and Garivier (2016), uniform sampling (pulling each arm $\lfloor T/K \rfloor$ times and returning the empirical best arm) achieves the exact efficiency exponent
$$\mathfrak{e}^{\mathrm{Unif}}(\mu) = \frac{1}{K} \Gamma_2(\mu). \tag{1.5}$$

For the four canonical families of primary interest, Lemma 1.1 gives the exact closed forms:
- **Gaussian $\mathcal{N}(\mu, \sigma^2)$:** $\Psi_m(\mu_1, \mu_0) = \frac{m-1}{2m\sigma^2}(\mu_1 - \mu_0)^2$, so $\frac{\Psi_K}{\Psi_2} = \frac{2(K-1)}{K}$ identically.
- **Bernoulli $\mathrm{Ber}(\mu)$:** Using $A(\theta) = -\log(1 - \mu)$ and $e^\theta = \frac{\mu}{1-\mu}$,
  $$\Psi_m^{\mathrm{Ber}}(\mu_1, \mu_0) = -m \log\!\left((1 - \mu_1)^{1/m}(1 - \mu_0)^{(m-1)/m} + \mu_1^{1/m}\mu_0^{(m-1)/m}\right). \tag{1.6}$$
- **Poisson $\mathrm{Poi}(\mu)$:** Using $A(\theta) = e^\theta = \mu$,
  $$\Psi_m^{\mathrm{Poi}}(\mu_1, \mu_0) = \mu_1 + (m - 1)\mu_0 - m\, \mu_1^{1/m}\mu_0^{(m-1)/m}, \qquad d_{\mathrm{Ch}}^{\mathrm{Poi}}(\mu_1, \mu_0) = \big(\sqrt{\mu_1} - \sqrt{\mu_0}\big)^2. \tag{1.7}$$
- **Exponential $\mathrm{Exp}(1/\mu)$ (and Gamma$(r)$ scaled by $r$):** Using $\theta = -1/\mu$ and $A(\theta) = -\log(-\theta) = \log \mu$,
  $$\Psi_m^{\mathrm{Exp}}(\mu_1, \mu_0) = \log\frac{\mu_1}{\mu_0} + m \log\!\left(\frac{m - 1 + \mu_0/\mu_1}{m}\right), \qquad d_{\mathrm{Ch}}^{\mathrm{Exp}}(\mu_1, \mu_0) = 2\log\!\left(\frac{\mu_1 + \mu_0}{2\sqrt{\mu_1 \mu_0}}\right). \tag{1.8}$$

---

## 2. Theorem 1: Universal Impossibility of Unconditional Batched Arm Elimination on Seven Canonical NEFs and Compact-Domain Variance-Ratio Lower Bound

An **unconditional Batched Arm Elimination policy** $\mathrm{BAE}(\beta)$ with batch-weight vector $\beta = (\beta_K, \beta_{K-1}, \dots, \beta_2) \in \Sigma_{K-1}$ ($\beta_K \in (0, 1)$, $\sum_{m=2}^K \beta_m = 1$) pulls all $K$ arms uniformly for $m_1 = \lfloor \beta_K T / K \rfloor$ rounds per arm in Phase 1, unconditionally eliminates the empirical worst arm $\ell_K := \arg\min_{i \in [K]} \hat{\mu}_i(m_1)$, and proceeds with arbitrary subsequent elimination phases on the surviving $K - 1$ arms. This class includes all two-batch and multi-batch designs of Imbens, Qin, and Wager (2025) as well as Audibert, Bubeck, and Munos (2010) Successive Rejects ($\beta_K^{\mathrm{SR}} = 1/\overline{\log}(K)$ where $\overline{\log}(K) = \frac{1}{2} + \sum_{j=2}^K \frac{1}{j}$).

For any non-empty open or compact interval $\mathcal{M}_0 \subseteq \mathcal{M}$, define the **elimination-to-Chernoff infimum**
$$\kappa_K(\mathcal{F}_{\mathcal{M}_0}) := \inf_{\mu \in \mathcal{S}_K(\mathcal{F}_{\mathcal{M}_0})} \frac{\Gamma_K(\mu)}{\Gamma_2(\mu)}. \tag{2.1}$$

**Theorem 1 (Unconditional BAE Characterization, Universal Collapse, and Compact-Domain Variance-Ratio Bound).** *Let $\mathcal{F}$ be any regular one-parameter NEF and let $K \ge 3$.*

1. **(Universal Range and Necessity of $\beta_K \ge 1/\kappa_K$):** *For every non-degenerate interval $\mathcal{M}_0 \subseteq \mathcal{M}$,*
   $$1 \;\le\; \kappa_K(\mathcal{F}_{\mathcal{M}_0}) \;\le\; \frac{2(K - 1)}{K}. \tag{2.2}$$
   *For every unconditional $\mathrm{BAE}(\beta)$ policy with $\beta_K \in (0, 1)$ and every $\mu \in \mathcal{S}_K(\mathcal{F})$,*
   $$\mathfrak{e}^{\mathrm{BAE}(\beta)}(\mu) \;\le\; \frac{\beta_K}{K} \Gamma_K(\mu) \;=\; \beta_K \cdot \frac{\Gamma_K(\mu)}{\Gamma_2(\mu)} \cdot \mathfrak{e}^{\mathrm{Unif}}(\mu). \tag{2.3}$$
   *Hence $\beta_K \ge 1/\kappa_K(\mathcal{F}_{\mathcal{M}_0})$ is **necessary** for $\mathrm{BAE}(\beta)$ to perform uniformly no worse than uniform sampling on $\mathcal{S}_K(\mathcal{F}_{\mathcal{M}_0})$. Conversely, for two-batch BAE (eliminating one arm at $\beta_K T$ and allocating $(1 - \beta_K)T$ uniformly among the $K - 1$ survivors), $\beta_K \in [1/\kappa_K(\mathcal{F}_{\mathcal{M}_0}),\, 1)$ is **both necessary and sufficient** to uniformly dominate uniform sampling on $\mathcal{S}_K(\mathcal{F}_{\mathcal{M}_0})$.*

2. **(Universal Collapse $\kappa_K(\mathcal{F}) = 1$ and Impossibility on Seven Canonical NEFs):** *Whenever either*
   - *(a) $\lim_{\theta \to \theta_-^+} A(\theta) = A_- \in \mathbb{R}$ is finite (with $\theta_- = -\infty$), or*
   - *(b) $A(\theta) = -r\log(-\theta)$ on $(-\infty, 0)$ ($r > 0$),*

   *we have $\kappa_K(\mathcal{F}) = 1$. In particular, $\kappa_K(\mathcal{F}) = 1$ for **Bernoulli, Binomial$(M, p)$, Poisson, Exponential, Gamma$(r)$, Geometric, and Negative Binomial$(r)$** bandits for every $K \ge 3$. Consequently, on all seven families, **no** unconditional $\mathrm{BAE}(\beta)$ policy with $\beta_K < 1$ performs uniformly no worse than uniform sampling:*
   $$\inf_{\mu \in \mathcal{S}_K(\mathcal{F})} \frac{\mathfrak{e}^{\mathrm{BAE}(\beta)}(\mu)}{\mathfrak{e}^{\mathrm{Unif}}(\mu)} \;\le\; \beta_K \;<\; 1. \tag{2.4}$$

3. **(Explicit Compact-Domain Variance-Ratio Lower Bound):** *Let $[L, U] \Subset \mathcal{M}$ be any compact interval, with $0 < v_{\min} := \min_{\mu \in [L, U]} V(\mu) \le \max_{\mu \in [L, U]} V(\mu) =: v_{\max} < \infty$. Set $r := v_{\min}/v_{\max} \in (0, 1]$ and $c := \frac{K - 2}{K}$. Then for every $K \ge 3$,*
   $$\kappa_K(\mathcal{F}_{[L, U]}) \;\ge\; 1 + c r + \frac{2 c r (1 - r)}{K^2} \;\ge\; 1 + \frac{K - 2}{K} \cdot \frac{v_{\min}}{v_{\max}} \;>\; 1. \tag{2.5}$$
   *In particular, at $r = 1$ (homoscedastic Gaussian), (2.5) attains the universal ceiling $\frac{2(K-1)}{K}$ with zero loss, recovering the exact threshold $\beta_K = \frac{K}{2(K-1)}$ of Imbens, Qin, and Wager (2025) (whose Example 1 proves strict sufficiency for $\beta_K > \frac{K}{2(K-1)}$, while weak dominance at equality follows from Part 1). For $0 < r < 1$, (2.5) is an explicit closed-form lower bound rather than a sharp global infimum over all NEFs with variance ratio $r$.*

### Proof of Theorem 1

**Proof of Part 1.** First, for any $\mu \in \mathcal{S}_K(\mathcal{F})$ ($I^*(\mu) = 1$, $\mu_1 > \mu_2 \ge \dots \ge \mu_K$) and any $\lambda \in \overline{\mathcal{M}}^K$ with $\lambda_1 \le \min_{j \ge 2} \lambda_j$, dropping all terms $j \ge 3$ gives $\sum_{i=1}^K d(\lambda_i, \mu_i) \ge d(\lambda_1, \mu_1) + d(\lambda_2, \mu_2) \ge d_{\mathrm{Ch}}(\mu_1, \mu_2) = \Gamma_2(\mu)$, because $\lambda_1 \le \lambda_2$ implies $\inf_{\lambda_1 \le \lambda_2} (d(\lambda_1, \mu_1) + d(\lambda_2, \mu_2)) = d_{\mathrm{Ch}}(\mu_1, \mu_2)$ (since $\mu_1 > \mu_2$, any minimizer satisfies $\lambda_1 = \lambda_2$). Taking the infimum over $\lambda$ yields $\Gamma_K(\mu) \ge \Gamma_2(\mu)$, so $\kappa_K(\mathcal{F}_{\mathcal{M}_0}) \ge 1$.

For the universal upper bound $\kappa_K(\mathcal{F}_{\mathcal{M}_0}) \le \frac{2(K-1)}{K}$, fix any interior point $\mu_0 \in \mathrm{int}(\mathcal{M}_0)$ with $\theta_0 = \theta(\mu_0)$ and $v_0 = A''(\theta_0) > 0$. Set $\theta_1(\varepsilon) = \theta_0 + \varepsilon$ ($\varepsilon > 0$ small enough that $\mu_1(\varepsilon) = A'(\theta_1(\varepsilon)) \in \mathcal{M}_0$) and consider $\mu^{(\varepsilon)} = (\mu_1(\varepsilon), \mu_0, \dots, \mu_0)$. By Lemma 1.1 and Taylor's theorem,
$$\Gamma_2(\mu^{(\varepsilon)}) = A(\theta_0 + \varepsilon) + A(\theta_0) - 2 A(\theta_0 + \varepsilon/2) = \frac{v_0}{4} \varepsilon^2 + O(\varepsilon^3),$$
$$\Gamma_K(\mu^{(\varepsilon)}) = A(\theta_0 + \varepsilon) + (K - 1) A(\theta_0) - K A(\theta_0 + \varepsilon/K) = \frac{v_0}{2}\!\left(1 - \frac{1}{K}\right) \varepsilon^2 + O(\varepsilon^3).$$
Dividing and letting $\varepsilon \to 0^+$ yields $\lim_{\varepsilon \to 0^+} \frac{\Gamma_K(\mu^{(\varepsilon)})}{\Gamma_2(\mu^{(\varepsilon)})} = \frac{2(K-1)}{K}$, proving (2.2).

To prove (2.3), observe that in Phase 1 of $\mathrm{BAE}(\beta)$ the $K$ arms are pulled independently $m_1 = \lfloor \beta_K T / K \rfloor$ times each. If $\ell_K = 1$, arm $1$ is permanently discarded and $\hat{I}_T \neq 1$ is certain. Consider the open subset $\mathcal{U} := \{\lambda \in \mathcal{M}^K : \lambda_1 < \min_{j \ge 2} \lambda_j\}$. For every $\lambda \in \mathcal{U}$, the empirical mean vector falling in $\mathcal{U}$ forces $\ell_K = 1$. Since $P_{\theta(\mu_i)}$ belongs to a regular NEF, Cramér's theorem for independent one-dimensional averages (Dembo and Zeitouni, Theorem 2.2.3) gives for any open product box $\prod_{i=1}^K (a_i, b_i) \subseteq \mathcal{U}$ containing any point $\lambda \in \mathcal{U}$,
$$\liminf_{T \to \infty} \frac{1}{T} \log \mathbb{P}_\mu^{\mathrm{BAE}(\beta)}(\ell_K = 1) \;\ge\; \liminf_{T \to \infty} \frac{1}{T} \sum_{i=1}^K \log \mathbb{P}_{\mu_i}\!\big(\hat{\mu}_i(m_1) \in (a_i, b_i)\big) \;\ge\; -\frac{\beta_K}{K} \sum_{i=1}^K d(\lambda_i, \mu_i).$$
Since $\overline{\mathcal{U}} = \{\lambda \in \overline{\mathcal{M}}^K : \lambda_1 \le \min_{j \ge 2} \lambda_j\}$ and $d(\cdot, \mu_i)$ is continuous on $\overline{\mathcal{M}}$ (with $d$ finite on $\mathcal{M}$ and lower semicontinuous to $\partial\mathcal{M}$, and $\inf_{\lambda \in \mathcal{U}} \sum d(\lambda_i, \mu_i) = \Gamma_K(\mu)$ by convexity and continuity along rays into $\mathcal{M}^K$), taking the supremum over $\lambda \in \mathcal{U}$ yields
$$\mathfrak{e}^{\mathrm{BAE}(\beta)}(\mu) = \liminf_{T \to \infty} -\frac{1}{T} \log p_{\mu, T}^{\mathrm{BAE}(\beta)} \le \limsup_{T \to \infty} -\frac{1}{T} \log \mathbb{P}_\mu^{\mathrm{BAE}(\beta)}(\ell_K = 1) \le \frac{\beta_K}{K} \Gamma_K(\mu),$$
establishing (2.3). Necessity of $\beta_K \ge 1/\kappa_K(\mathcal{F}_{\mathcal{M}_0})$ follows immediately upon dividing by $\mathfrak{e}^{\mathrm{Unif}}(\mu) = \frac{1}{K}\Gamma_2(\mu)$ and taking the infimum over $\mu \in \mathcal{S}_K(\mathcal{F}_{\mathcal{M}_0})$.

For sufficiency of two-batch BAE when $\beta_K \in [1/\kappa_K(\mathcal{F}_{\mathcal{M}_0}), 1)$, the misidentification event is contained in $\{\ell_K = 1\} \cup \bigcup_{r \neq 1} \bigcup_{j \notin \{1, r\}} \{\hat{\mu}_1(N_1) \le \hat{\mu}_j(N_j)\}$, where each surviving arm receives $N_i = m_1 + \lfloor (T - K m_1)/(K-1) \rfloor + O(1) = \frac{K - \beta_K}{K(K-1)} T + O(1)$ deterministic pulls. By Cramér's upper bound for a fixed number of i.i.d. draws, the Phase-1 failure probability has exponent at least $\frac{\beta_K}{K}\Gamma_K(\mu) \ge \frac{\beta_K \kappa_K}{K}\Gamma_2(\mu) \ge \mathfrak{e}^{\mathrm{Unif}}(\mu)$, and every Phase-2 pairwise comparison has exponent at least $\frac{K - \beta_K}{K(K-1)}\Gamma_2(\mu) = \frac{1}{K}\big(1 + \frac{1 - \beta_K}{K-1}\big)\Gamma_2(\mu) > \mathfrak{e}^{\mathrm{Unif}}(\mu)$. Moreover, on any instance where $\mu_K$ is strictly separated so that $\Gamma_K(\mu) > \frac{1}{\beta_K} \Gamma_2(\mu)$ (which always holds when $\mu_1$ is close to $\mu_2$ and $\mu_K$ is far below $\mu_2$), the Phase-1 exponent is also strictly greater than $\mathfrak{e}^{\mathrm{Unif}}(\mu)$.

**Proof of Part 2.** Fix any $\theta_1 \in \Theta$ and let $\theta_0 \to \theta_-^+$ with $\mu^{(\theta_0)} = (A'(\theta_1), A'(\theta_0), \dots, A'(\theta_0)) \in \mathcal{S}_K(\mathcal{F})$.
- Under condition (a) ($\theta_- = -\infty$ and $\lim_{\theta \to -\infty} A(\theta) = A_- \in \mathbb{R}$), both $\frac{\theta_1 + \theta_0}{2} \to -\infty$ and $\frac{\theta_1 + (K-1)\theta_0}{K} \to -\infty$ as $\theta_0 \to -\infty$. Hence by Lemma 1.1,
  $$\lim_{\theta_0 \to -\infty} \Gamma_2(\mu^{(\theta_0)}) = A(\theta_1) + A_- - 2 A_- = A(\theta_1) - A_- > 0,$$
  $$\lim_{\theta_0 \to -\infty} \Gamma_K(\mu^{(\theta_0)}) = A(\theta_1) + (K - 1) A_- - K A_- = A(\theta_1) - A_- > 0,$$
  where $A(\theta_1) > A_-$ because $A$ is strictly convex and bounded below as $\theta \to -\infty$, hence strictly increasing. Therefore $\lim_{\theta_0 \to -\infty} \frac{\Gamma_K(\mu^{(\theta_0)})}{\Gamma_2(\mu^{(\theta_0)})} = 1$. Condition (a) holds with $A_- = 0$ for **Bernoulli** ($A(\theta) = \log(1+e^\theta)$), **Binomial$(M, p)$** ($M\log(1+e^\theta)$), **Poisson** ($e^\theta$), and **Geometric / Negative Binomial$(r)$** ($-r\log(1 - e^\theta)$).
- Under condition (b) ($A(\theta) = -r\log(-\theta)$ on $(-\infty, 0)$, covering **Exponential** at $r = 1$ and **Gamma$(r)$** for all $r > 0$), fix $\mu_1 = 1$ and send $\mu_0 \to 0^+$. By (1.8),
  $$\frac{\Gamma_K(\mu^{(\mu_0)})}{\Gamma_2(\mu^{(\mu_0)})} = \frac{\log(1/\mu_0) + K\log\!\left(\frac{K - 1 + \mu_0}{K}\right)}{\log(1/\mu_0) + 2\log\!\left(\frac{1 + \mu_0}{2}\right)} \;\xrightarrow{\mu_0 \to 0^+}\; 1.$$

Combining $\kappa_K(\mathcal{F}) = 1$ with (2.3) immediately gives (2.4).

**Proof of Part 3.** Let $\mu \in \mathcal{S}_K(\mathcal{F}_{[L, U]})$ with $\mu_1 > \mu_2 \ge \dots \ge \mu_K$ in $[L, U]$, and set $\theta_i = \theta(\mu_i)$, $\theta^* = \frac{\theta_1 + \theta_2}{2}$, and $h := \frac{\theta_1 - \theta_2}{2} > 0$. Take any $\lambda \in \overline{\mathcal{M}}^K$ with $\lambda_1 \le \min_{j \ge 2} \lambda_j$. We split into two exhaustive cases:

- **Case 1 ($\lambda_1 \le \mu_2$).** Since $x \mapsto d(x, \mu_1)$ is strictly decreasing on $[M_-, \mu_1]$ and $\lambda_1 \le \mu_2 < \mu_1$, we have $\sum_{i=1}^K d(\lambda_i, \mu_i) \ge d(\lambda_1, \mu_1) \ge d(\mu_2, \mu_1)$. By (1.1) and Lemma 1.1,
  $$d(\mu_2, \mu_1) - \Gamma_2(\mu) = \big(A(\theta_1) - A(\theta_2) - 2h A'(\theta_2)\big) - \big(A(\theta_1) + A(\theta_2) - 2 A(\theta^*)\big) = 2\big(A(\theta^*) - A(\theta_2) - h A'(\theta_2)\big).$$
  By Taylor's theorem with integral remainder,
  $$d(\mu_2, \mu_1) - \Gamma_2(\mu) = 2 \int_{\theta_2}^{\theta^*} (\theta^* - u) A''(u)\, du \ge 2 \cdot \frac{v_{\min}}{2} h^2 = v_{\min} h^2,$$
  since $A''(u) = V(A'(u)) \ge v_{\min}$ for all $u \in [\theta_2, \theta_1]$. Meanwhile,
  $$\Gamma_2(\mu) = \big(A(\theta_1) - A(\theta^*) - h A'(\theta^*)\big) + \big(A(\theta_2) - A(\theta^*) + h A'(\theta^*)\big) = \int_{\theta^*}^{\theta_1} (\theta_1 - u) A''(u)\, du + \int_{\theta_2}^{\theta^*} (u - \theta_2) A''(u)\, du \le v_{\max} h^2. \tag{2.6}$$
  Thus $\frac{\sum_{i=1}^K d(\lambda_i, \mu_i)}{\Gamma_2(\mu)} \ge 1 + r > 1 + c r + \frac{2 c r (1 - r)}{K^2}$ (since $1 - c - \frac{2 c (1 - r)}{K^2} = \frac{2}{K} - \frac{2(K-2)(1-r)}{K^3} > \frac{2(K^2 - K + 2)}{K^3} > 0$ for all $K \ge 3$ and $r \in (0, 1]$).

- **Case 2 ($\lambda_1 > \mu_2$).** For every $j \in \{2, \dots, K\}$, $\lambda_j \ge \lambda_1 > \mu_2 \ge \mu_j$, so by monotonicity of $d$ in both arguments, $d(\lambda_j, \mu_j) \ge d(\lambda_1, \mu_j) \ge d(\lambda_1, \mu_2)$. Hence
  $$\sum_{i=1}^K d(\lambda_i, \mu_i) \;\ge\; d(\lambda_1, \mu_1) + (K - 1)\, d(\lambda_1, \mu_2) \;\ge\; \Psi_K(\mu_1, \mu_2).$$
  Let $\theta_K := \frac{\theta_1 + (K-1)\theta_2}{K} = \theta_2 + \frac{2h}{K} = \theta^* - \frac{K-2}{K} h$, and $z_K := A'(\theta_K) \in (\mu_2, \mu_1)$. Decompose
  $$\Psi_K(\mu_1, \mu_2) - \Gamma_2(\mu) = \Big(d(z_K, \mu_1) + d(z_K, \mu_2) - \Gamma_2(\mu)\Big) + (K - 2)\, d(z_K, \mu_2).$$
  Using $\phi(z_K) = \theta_K z_K - A(\theta_K)$ and $\theta_1 + \theta_2 = 2\theta^*$, the first bracket simplifies identically to
  $$d(z_K, \mu_1) + d(z_K, \mu_2) - \Gamma_2(\mu) = 2\Big(A(\theta^*) - A(\theta_K) - (\theta^* - \theta_K) A'(\theta_K)\Big) = 2 \int_{\theta_K}^{\theta^*} (\theta^* - u) A''(u)\, du \ge v_{\min} c^2 h^2.$$
  For the second term, let $I_1 := d(z_K, \mu_2) = \int_{\theta_2}^{\theta_K} (u - \theta_2) A''(u)\, du$, which is **shared** as the $[\theta_2, \theta_K]$ sub-integral of $\Gamma_2(\mu)$ in (2.6). Since $\int_{\theta_2}^{\theta_K} (u - \theta_2)\, du = \frac{2 h^2}{K^2}$, we have $I_1 \ge \frac{2}{K^2} v_{\min} h^2$ while $\Gamma_2(\mu) - I_1 \le \left(1 - \frac{2}{K^2}\right) v_{\max} h^2$. Keeping this overlap explicitly (with $K - 2 - c r > 0$ since $c r \le \frac{K-2}{K} < K - 2$):
  $$\begin{aligned}
  \Psi_K(\mu_1, \mu_2) - (1 + c r)\,\Gamma_2(\mu)
  &= \big(K - 2 - c r\big) I_1 + 2\int_{\theta_K}^{\theta^*} (\theta^* - u) A''(u)\, du - c r\big(\Gamma_2(\mu) - I_1\big) \\
  &\ge \left[(K - 2 - c r)\frac{2 r}{K^2} + c^2 r - c r\left(1 - \frac{2}{K^2}\right)\right] v_{\max} h^2 \\
  &= \left[\left(\frac{2(K - 2)}{K^2} + \frac{(K - 2)^2}{K^2}\right) r - c r + \frac{2 c r (1 - r)}{K^2}\right] v_{\max} h^2 \\
  &= \frac{2 c r (1 - r)}{K^2}\, v_{\max} h^2 \;\ge\; \frac{2 c r (1 - r)}{K^2}\, \Gamma_2(\mu),
  \end{aligned}$$
  using $\frac{2(K-2) + (K-2)^2}{K^2} = \frac{K-2}{K} = c$ and (2.6) ($\Gamma_2(\mu) \le v_{\max} h^2$). Dividing by $\Gamma_2(\mu)$ gives $\frac{\sum_{i=1}^K d(\lambda_i, \mu_i)}{\Gamma_2(\mu)} \ge 1 + c r + \frac{2 c r (1 - r)}{K^2} \ge 1 + c r$ in Case 2 as well. Taking the infimum over $\lambda$ and $\mu \in \mathcal{S}_K(\mathcal{F}_{[L, U]})$ proves (2.5). $\square$

**Corollary 1.1 (Exact Failure Threshold of Standard Successive Rejects).** *Let $\overline{\log}(K) = \frac{1}{2} + \sum_{j=2}^K \frac{1}{j}$ be the phase normalizer of Audibert–Bubeck–Munos Successive Rejects (SR), whose Phase-1 budget weight is $\beta_K^{\mathrm{SR}} = 1/\overline{\log}(K)$.*
1. *For $K = 3$, $\beta_3^{\mathrm{SR}} = \frac{3}{4} = \frac{K}{2(K-1)}$: SR ties uniform sampling in the worst case on homoscedastic Gaussians, whereas on Bernoulli bandits it strictly fails whenever $\Gamma_3(\mu)/\Gamma_2(\mu) < 4/3$ (explaining the Wang–Ariu–Proutiere 2024 witness $\mu = (1/2, 3/10, 3/10)$, where $\Gamma_3/\Gamma_2 \approx 1.3194 < 4/3$).*
2. *For every $K \ge 4$, $\overline{\log}(K) > \frac{2(K-1)}{K}$ strictly (equivalently $\beta_K^{\mathrm{SR}} < \frac{K}{2(K-1)}$), so SR strictly fails to dominate uniform sampling **even on homoscedastic Gaussian bandits** for all $K \ge 4$.*

*Proof.* At $K = 3$, $\overline{\log}(3) = \frac{1}{2} + \frac{1}{2} + \frac{1}{3} = \frac{4}{3} = \frac{2(3-1)}{3}$. At $K = 4$, $\overline{\log}(4) = \frac{19}{12} > \frac{18}{12} = \frac{2(4-1)}{4}$. For every $K \ge 4$, incrementing $K \mapsto K + 1$ increases $\overline{\log}(K)$ by $\frac{1}{K+1}$ and increases $2 - \frac{2}{K}$ by $\frac{2}{K(K+1)} < \frac{1}{K+1}$ since $K > 2$. Thus $\overline{\log}(K) > \frac{2(K-1)}{K}$ for all $K \ge 4$ by induction, and (2.3) gives $\inf_\mu \mathfrak{e}^{\mathrm{SR}}(\mu)/\mathfrak{e}^{\mathrm{Unif}}(\mu) \le \frac{2(K-1)}{K\,\overline{\log}(K)} < 1$ even for homoscedastic Gaussians. $\square$

---

## 3. Theorem 2: Strict Pointwise Dominance Everywhere on Bernoulli and Binomial$(M, p)$ Bandits for All $K \ge 3$

Theorem 1 shows that **every** unconditional batch-elimination algorithm fails on Bernoulli bandits. We now show that replacing unconditional elimination with a **data-dependent closed-form KL gate** completely overturns this barrier, yielding **strict pointwise dominance over uniform sampling at every single Bernoulli instance** for all $K \ge 3$.

### 3.1 The Parameter-Free Adaptive KL-Gated Elimination (`AGE`) Algorithm

Fix $K \ge 3$ and budget $T \ge 2K$. For any vector $x = (x_1, \dots, x_K) \in [0, 1]^K$, let $x_{[2]}$ denote the **second-largest** coordinate of $x$ (counted with multiplicity, so $|\{i \in [K] : x_i \ge x_{[2]}\}| \ge 2$). For any $\alpha \in (0, 1)$ and $r \in [K]$, define the **safe-elimination gate region**
$$\mathcal{R}_r(\alpha) := \left\{ x \in [0, 1]^K : x_r < x_{[2]} \;\text{ and }\; \alpha \cdot \min\!\left(\frac{1 - x_r}{1 - x_{[2]}},\; 2\right) \ge 1 \right\}, \tag{3.1}$$
with the convention that if $x_{[2]} = 1$ and $x_r < 1$, then $\frac{1 - x_r}{1 - x_{[2]}} = +\infty$, so $\min(\frac{1-x_r}{1-x_{[2]}}, 2) = 2$ and $x \in \mathcal{R}_r(\alpha) \iff \alpha \ge 1/2$. Note that $\mathcal{R}_r(\alpha) = \emptyset$ whenever $\alpha < 1/2$.

**Algorithm `AGE` (Adaptive KL-Gated Elimination):**
1. **Stage 1 (Monitored uniform exploration):** For blocks $m = 1, 2, \dots, \lfloor T/K \rfloor$:
   - Pull each of the $K$ arms once (so after block $m$, every arm has $m$ samples and total spent budget is $m K$, with fraction $\alpha_m := m K / T$).
   - If $m K < T$ and the set $E_m := \{r \in [K] : \hat{\mu}(m) \in \mathcal{R}_r(\alpha_m)\}$ is non-empty, choose $r^* := \arg\min_{r \in E_m} \hat{\mu}_r(m)$ (breaking ties by smallest index), **permanently eliminate $r^*$**, and jump to Stage 2.
2. **Stage 2 (Uniform refinement on survivors):** If an arm $r^*$ was eliminated at block $m$, allocate the remaining $T - m K$ pulls round-robin across the $K - 1$ surviving arms $[K] \setminus \{r^*\}$ and return $\hat{I}_T := \arg\max_{i \in [K] \setminus \{r^*\}} \hat{\mu}_i(N_i(T))$ (breaking ties deterministically by smallest arm index, using all samples collected across both stages). If Stage 1 finished without eliminating any arm, spend any remaining $T - K\lfloor T/K \rfloor < K$ pulls round-robin and return $\hat{I}_T := \arg\max_{i \in [K]} \hat{\mu}_i(N_i(T))$ (again breaking ties deterministically by smallest arm index).

Notice that `AGE` requires **zero prior knowledge** of the arm means, gaps, or boundary margins, uses $O(K)$ memory, and performs $O(K)$ arithmetic operations per block.

### 3.2 Two Elementary Structural Lemmas

**Lemma 2.1 (Exact Bernoulli Ratio Inequality with Explicit Integral Remainder).** *For all $0 \le a < b < 1$ and all $\mu_1 \in (b, 1)$,*
$$d_{\mathrm{Ber}}(a, \mu_1) - \frac{1 - a}{1 - b}\, d_{\mathrm{Ber}}(b, \mu_1) \;>\; \left(\frac{1 - a}{1 - b} - 1\right) \log\frac{1}{\mu_1} \;>\; 0. \tag{3.2}$$

*Proof.* Define $g(\xi) := (1 - b)\, d_{\mathrm{Ber}}(a, \xi) - (1 - a)\, d_{\mathrm{Ber}}(b, \xi)$ for $\xi \in [b, 1)$. Using $\frac{\partial}{\partial \xi} d_{\mathrm{Ber}}(x, \xi) = \frac{\xi - x}{\xi(1 - \xi)}$, we obtain for every $\xi \in (b, 1)$:
$$g'(\xi) = \frac{(1 - b)(\xi - a) - (1 - a)(\xi - b)}{\xi(1 - \xi)} = \frac{-(b - a)(1 - \xi)}{\xi(1 - \xi)} = -\frac{b - a}{\xi} < 0.$$
Expanding $d_{\mathrm{Ber}}$ directly, the singular $\log(1 - \xi)$ terms cancel identically:
$$\begin{aligned}
g(\xi) &= (1 - b)\!\left[a\log\frac{a}{\xi} + (1 - a)\log(1 - a)\right] - (1 - a)\!\left[b\log\frac{b}{\xi} + (1 - b)\log(1 - b)\right] \\
&\quad + \big[(1 - b)(1 - a) - (1 - a)(1 - b)\big] \log\frac{1}{1 - \xi}.
\end{aligned}$$
Hence $g$ extends continuously to $\xi = 1$ with limit
$$g(1^-) = (1 - a) H(b) - (1 - b) H(a) = (1 - a)(1 - b)\!\left(\frac{H(b)}{1 - b} - \frac{H(a)}{1 - a}\right),$$
where $H(p) := -p\log p - (1-p)\log(1-p)$ is binary entropy (with $0\log 0 = 0$). Since the function $f(p) := \frac{H(p)}{1 - p}$ is continuous on $[0, 1)$ with $f(0) = 0$ and derivative
$$f'(p) = \frac{(1 - p)\log\frac{1-p}{p} + H(p)}{(1 - p)^2} = \frac{-\log p}{(1 - p)^2} > 0 \qquad \forall p \in (0, 1),$$
$f$ is strictly increasing on $[0, 1)$, so $g(1^-) > 0$ for all $0 \le a < b < 1$. Integrating $g'(\xi) = -\frac{b - a}{\xi}$ over $[\mu_1, 1]$ gives
$$g(\mu_1) = g(1^-) + \int_{\mu_1}^{1} \frac{b - a}{\xi}\, d\xi = g(1^-) + (b - a)\log\frac{1}{\mu_1} > (b - a)\log\frac{1}{\mu_1}.$$
Dividing by $1 - b > 0$ and noting $\frac{b - a}{1 - b} = \frac{1 - a}{1 - b} - 1$ yields (3.2). $\square$

**Lemma 2.2 (Uniform Strict Safety Gap for `AGE` Wrong Elimination).** *Let $K \ge 3$ and $\mu \in \mathcal{S}_K^{\mathrm{Ber}}$ with $1 > \mu_1 > \mu_2 \ge \dots \ge \mu_K > 0$. Define*
$$\gamma_3(\mu) := \min\!\big(\Psi_3^{\mathrm{Ber}}(\mu_1, \mu_2),\; d_{\mathrm{Ber}}(\mu_2, \mu_1)\big) > \Gamma_2(\mu), \qquad \alpha_*(\mu) := \frac{\Gamma_2(\mu) + \gamma_3(\mu)}{2\gamma_3(\mu)} \in \left(\frac{1}{2},\; 1\right), \tag{3.3}$$
*and*
$$\Delta_{\mathrm{bad}}(\mu) := \min\!\left(\frac{\gamma_3(\mu) - \Gamma_2(\mu)}{2},\;\; d_{\mathrm{Ber}}(\mu_1, \mu_2) - \Gamma_2(\mu),\;\; \big(1 - \alpha_*(\mu)\big)\log\frac{1}{\mu_1}\right) > 0. \tag{3.4}$$
*Then for every $\alpha \in [1/2, 1)$ and every $x \in \mathcal{R}_1(\alpha)$,*
$$\alpha \sum_{i=1}^K d_{\mathrm{Ber}}(x_i, \mu_i) \;\ge\; \Gamma_2(\mu) + \Delta_{\mathrm{bad}}(\mu). \tag{3.5}$$

*Proof.* First verify positivity of every term in (3.3)–(3.4). Since $z_2^*(\mu_1, \mu_2) \in (\mu_2, \mu_1)$ uniquely minimizes $z \mapsto d_{\mathrm{Ber}}(z, \mu_1) + d_{\mathrm{Ber}}(z, \mu_2)$, evaluating at $z = \mu_2$ gives $d_{\mathrm{Ber}}(\mu_2, \mu_1) > \Gamma_2(\mu)$, and evaluating at $z = \mu_1$ gives $d_{\mathrm{Ber}}(\mu_1, \mu_2) > \Gamma_2(\mu)$. At the unique minimizer $z_3^* = z_3^*(\mu_1, \mu_2) \in (\mu_2, \mu_1)$ of $\Psi_3^{\mathrm{Ber}}(\mu_1, \mu_2)$, we have $\Psi_3^{\mathrm{Ber}}(\mu_1, \mu_2) = (d_{\mathrm{Ber}}(z_3^*, \mu_1) + d_{\mathrm{Ber}}(z_3^*, \mu_2)) + d_{\mathrm{Ber}}(z_3^*, \mu_2) \ge \Gamma_2(\mu) + d_{\mathrm{Ber}}(z_3^*, \mu_2) > \Gamma_2(\mu)$. Hence $\gamma_3(\mu) > \Gamma_2(\mu)$, $\alpha_*(\mu) \in (\frac{1}{2}, 1)$, and $\Delta_{\mathrm{bad}}(\mu) > 0$.

Now fix $\alpha \in [1/2, 1)$ and $x \in \mathcal{R}_1(\alpha)$. Set $a := x_1$ and $b := x_{[2]}$, so $0 \le a < b \le 1$. By definition of $x_{[2]}$, there exist two distinct indices $u, v \in \{2, \dots, K\}$ such that $x_u \ge b$ and $x_v \ge b$. Let $m' := \max(\mu_u, \mu_v) \le \mu_2 < \mu_1$. Dropping the remaining $K - 3$ nonnegative terms gives
$$\sum_{i=1}^K d_{\mathrm{Ber}}(x_i, \mu_i) \;\ge\; S(x) := d_{\mathrm{Ber}}(x_1, \mu_1) + d_{\mathrm{Ber}}(x_u, \mu_u) + d_{\mathrm{Ber}}(x_v, \mu_v).$$

**Case A ($\alpha \in [\alpha_*(\mu), 1)$).** We claim $S(x) \ge \gamma_3(\mu)$:
- If $b \le \mu_2$, then $x_1 < b \le \mu_2 < \mu_1$, so $S(x) \ge d_{\mathrm{Ber}}(x_1, \mu_1) \ge d_{\mathrm{Ber}}(\mu_2, \mu_1) \ge \gamma_3(\mu)$.
- If $\mu_2 < b \le \mu_1$, then $\mu_u, \mu_v \le \mu_2 < b \le x_u, x_v$ implies $d_{\mathrm{Ber}}(x_u, \mu_u) \ge d_{\mathrm{Ber}}(b, \mu_2)$ and $d_{\mathrm{Ber}}(x_v, \mu_v) \ge d_{\mathrm{Ber}}(b, \mu_2)$, while $x_1 < b \le \mu_1$ implies $d_{\mathrm{Ber}}(x_1, \mu_1) \ge d_{\mathrm{Ber}}(b, \mu_1)$. Hence $S(x) \ge d_{\mathrm{Ber}}(b, \mu_1) + 2 d_{\mathrm{Ber}}(b, \mu_2) \ge \Psi_3^{\mathrm{Ber}}(\mu_1, \mu_2) \ge \gamma_3(\mu)$.
- If $b > \mu_1$, then $\mu_u, \mu_v \le \mu_2 < \mu_1 < b \le x_u, x_v$ implies $S(x) \ge 2 d_{\mathrm{Ber}}(b, \mu_2) > 2 d_{\mathrm{Ber}}(\mu_1, \mu_2)$. Evaluating $\Psi_3^{\mathrm{Ber}}(\mu_1, \mu_2) = \inf_z (d_{\mathrm{Ber}}(z, \mu_1) + 2 d_{\mathrm{Ber}}(z, \mu_2))$ at $z = \mu_1$ yields $2 d_{\mathrm{Ber}}(\mu_1, \mu_2) \ge \Psi_3^{\mathrm{Ber}}(\mu_1, \mu_2) \ge \gamma_3(\mu)$, so $S(x) > \gamma_3(\mu)$.

Thus in all three subcases $S(x) \ge \gamma_3(\mu)$, and multiplying by $\alpha \ge \alpha_*(\mu) = \frac{\Gamma_2(\mu) + \gamma_3(\mu)}{2\gamma_3(\mu)}$ yields
$$\alpha S(x) \ge \frac{\Gamma_2(\mu) + \gamma_3(\mu)}{2} = \Gamma_2(\mu) + \frac{\gamma_3(\mu) - \Gamma_2(\mu)}{2} \ge \Gamma_2(\mu) + \Delta_{\mathrm{bad}}(\mu).$$

**Case B ($\alpha \in [1/2, \alpha_*(\mu)]$).** Because $x \in \mathcal{R}_1(\alpha)$, we have $2\alpha \ge 1$ and $\alpha \frac{1 - a}{1 - b} \ge 1$ (including $b = 1$, where the ratio is $+\infty$). In particular, whenever $b < 1$,
$$\alpha\left(\frac{1 - a}{1 - b} - 1\right) \ge 1 - \alpha \ge 1 - \alpha_*(\mu) > 0.$$
We consider three exhaustive subcases:
- **Subcase B1 ($b \ge \mu_1$, including $b = 1$).** Then $\mu_u, \mu_v \le \mu_2 < \mu_1 \le b \le x_u, x_v$, so $d_{\mathrm{Ber}}(x_u, \mu_u) \ge d_{\mathrm{Ber}}(\mu_1, \mu_2)$ and $d_{\mathrm{Ber}}(x_v, \mu_v) \ge d_{\mathrm{Ber}}(\mu_1, \mu_2)$. Since $\alpha \ge 1/2$,
  $$\alpha S(x) \ge \frac{1}{2} \cdot 2\, d_{\mathrm{Ber}}(\mu_1, \mu_2) = \Gamma_2(\mu) + \big(d_{\mathrm{Ber}}(\mu_1, \mu_2) - \Gamma_2(\mu)\big) \ge \Gamma_2(\mu) + \Delta_{\mathrm{bad}}(\mu).$$
- **Subcase B2 ($b < \mu_1$ and $b \le m'$).** Then $0 \le a < b \le m' \le \mu_2 < \mu_1 < 1$. By Lemma 2.1,
  $$\begin{aligned}
  \alpha S(x) &\ge \alpha\, d_{\mathrm{Ber}}(a, \mu_1)
  > \alpha \cdot \frac{1 - a}{1 - b}\, d_{\mathrm{Ber}}(b, \mu_1) + \alpha\left(\frac{1 - a}{1 - b} - 1\right)\log\frac{1}{\mu_1} \\
  &\ge d_{\mathrm{Ber}}(b, \mu_1) + \big(1 - \alpha_*(\mu)\big)\log\frac{1}{\mu_1}
  \ge d_{\mathrm{Ber}}(m', \mu_1) + \Delta_{\mathrm{bad}}(\mu) \\
  &\ge d_{\mathrm{Ch}}(\mu_1, m') + \Delta_{\mathrm{bad}}(\mu) \ge \Gamma_2(\mu) + \Delta_{\mathrm{bad}}(\mu),
  \end{aligned}$$
  using $d_{\mathrm{Ber}}(b, \mu_1) \ge d_{\mathrm{Ber}}(m', \mu_1) \ge d_{\mathrm{Ch}}(\mu_1, m') \ge d_{\mathrm{Ch}}(\mu_1, \mu_2) = \Gamma_2(\mu)$.
- **Subcase B3 ($m' < b < \mu_1$).** Here $\mu_u, \mu_v \le m' < b \le x_u, x_v$, so $d_{\mathrm{Ber}}(x_u, \mu_u) \ge d_{\mathrm{Ber}}(b, m')$ and $d_{\mathrm{Ber}}(x_v, \mu_v) \ge d_{\mathrm{Ber}}(b, m')$. Applying Lemma 2.1 to $d_{\mathrm{Ber}}(a, \mu_1)$ and using $\alpha\frac{1-a}{1-b} \ge 1$ and $2\alpha \ge 1$,
  $$\begin{aligned}
  \alpha S(x) &\ge \alpha\, d_{\mathrm{Ber}}(a, \mu_1) + 2\alpha\, d_{\mathrm{Ber}}(b, m') \\
  &> \alpha\cdot\frac{1 - a}{1 - b}\, d_{\mathrm{Ber}}(b, \mu_1) + \alpha\left(\frac{1 - a}{1 - b} - 1\right)\log\frac{1}{\mu_1} + 2\alpha\, d_{\mathrm{Ber}}(b, m') \\
  &\ge \big(d_{\mathrm{Ber}}(b, \mu_1) + d_{\mathrm{Ber}}(b, m')\big) + \big(1 - \alpha_*(\mu)\big)\log\frac{1}{\mu_1} \\
  &\ge d_{\mathrm{Ch}}(\mu_1, m') + \Delta_{\mathrm{bad}}(\mu) \ge \Gamma_2(\mu) + \Delta_{\mathrm{bad}}(\mu).
  \end{aligned}$$

This exhausts all cases and proves (3.5). $\square$

### 3.3 Main Positive Theorem (Bernoulli and Binomial$(M, p)$ Bandits)

**Theorem 2 (Strict Pointwise Dominance Everywhere for $K \ge 3$ Bernoulli Bandits).** *For every $K \ge 3$ and every Bernoulli bandit instance $\mu \in \mathcal{S}_K^{\mathrm{Ber}}$ (ordered without loss of generality as $1 > \mu_1 > \mu_2 \ge \dots \ge \mu_K > 0$), the parameter-free `AGE` algorithm strictly outperforms uniform sampling:*
$$\mathfrak{e}^{\mathrm{AGE}}(\mu) \;\ge\; \mathfrak{e}^{\mathrm{Unif}}(\mu) + \Delta_*(\mu) \;>\; \mathfrak{e}^{\mathrm{Unif}}(\mu), \tag{3.6}$$
*where, setting $z^* := z_2^*(\mu_1, \mu_2) = \frac{\sqrt{\mu_1 \mu_2}}{\sqrt{\mu_1 \mu_2} + \sqrt{(1-\mu_1)(1-\mu_2)}} \in (\mu_2, \mu_1)$, $\rho_*(\mu) := \min\!\big(\frac{1 - \mu_2}{1 - z^*}, 2\big) > 1$, $\bar{\alpha}(\mu) := \frac{1 + 1/\rho_*(\mu)}{2} \in (\frac{1}{2}, 1)$, and $\gamma_0(\mu) := \bar{\alpha}(\mu)(1 - \mu_2) - (1 - z^*) > 0$, the explicit strict margin is*
$$\Delta_*(\mu) := \frac{1}{K} \min\!\left(\Delta_{\mathrm{bad}}(\mu),\;\; \frac{1 - \bar{\alpha}(\mu)}{K - 1}\,\Gamma_2(\mu),\;\; \min_{j : \mu_j < \mu_2} \big(d_{\mathrm{Ch}}(\mu_1, \mu_j) - \Gamma_2(\mu)\big),\;\; \frac{\bar{\alpha}(\mu)\,\gamma_0(\mu)^2}{6}\right) > 0 \tag{3.7}$$
*(with the convention that the minimum over $\{j : \mu_j < \mu_2\}$ is $+\infty$ if $\mu_2 = \dots = \mu_K$). Consequently, uniform sampling is **large-deviation inadmissible** on $\mathcal{S}_K^{\mathrm{Ber}}$ for every $K \ge 3$.*

*Proof.* First recall the elementary non-asymptotic method-of-types upper bound for $n$ i.i.d. $\mathrm{Ber}(p)$ draws ($p \in (0, 1)$): for any $k \in \{0, \dots, n\}$ and $x = k/n$, $\binom{n}{k} x^k (1-x)^{n-k} \le (x + (1-x))^n = 1$, hence
$$\mathbb{P}_p\!\left(\frac{1}{n}\sum_{s=1}^n Y_s = x\right) = \binom{n}{k} p^k (1 - p)^{n - k} \le \exp\!\big(-n\, d_{\mathrm{Ber}}(x, p)\big). \tag{3.8}$$

Fix $\mu \in \mathcal{S}_K^{\mathrm{Ber}}$ and verify $\gamma_0(\mu) > 0$: since $\rho_*(\mu) \le \frac{1 - \mu_2}{1 - z^*}$ and $\bar{\alpha}(\mu) > 1/\rho_*(\mu)$, we have $\bar{\alpha}(\mu)(1 - \mu_2) > \frac{1 - \mu_2}{\rho_*(\mu)} \ge 1 - z^*$, so $\gamma_0(\mu) > 0$ and $\Delta_*(\mu) > 0$. Let $\bar{m} := \lfloor \bar{\alpha}(\mu) T / K \rfloor$, so $\alpha_{\bar{m}} = \bar{m} K / T \to \bar{\alpha}(\mu)$ as $T \to \infty$.

Partition the misidentification event $\{\hat{I}_T \neq 1\}$ into three exhaustive events (writing $m_{\max} := \lfloor (T - 1)/K \rfloor$, the largest integer block $m$ with $m K < T$, which equals $\lfloor T/K \rfloor$ when $K \nmid T$ and $T/K - 1$ when $K \mid T$):
$$\{\hat{I}_T \neq 1\} \;\subseteq\; E_{\mathrm{bad}} \cup E_{\mathrm{early}} \cup E_{\mathrm{late}},$$
where:
- $E_{\mathrm{bad}}$: arm $1$ is eliminated at some block $m \in \{1, \dots, m_{\max}\}$;
- $E_{\mathrm{early}}$: some suboptimal arm $r \in \{2, \dots, K\}$ is eliminated at some block $m \le \bar{m}$, and arm $1$ loses to some surviving arm $j \in [K] \setminus \{1, r\}$ at round $T$;
- $E_{\mathrm{late}}$: no arm is eliminated at any block $m \le \bar{m}$, and arm $1$ loses to some arm $j \in \{2, \dots, K\}$ at round $T$ (either with no elimination at all, or after a late elimination of some $r \in \{2, \dots, K\} \setminus \{j\}$ at some block $m \in (\bar{m}, m_{\max}]$).

We bound each event separately using only (3.8) and finite union bounds.

**Bound on $E_{\mathrm{bad}}$.** By a union bound over all $m < T/K$ with $\alpha_m = m K / T \ge 1/2$, (3.8), and Lemma 2.2 (note $m \cdot \sum d = \frac{T}{K} \cdot \alpha_m \sum d$ identically with zero rounding slack):
$$\mathbb{P}_\mu(E_{\mathrm{bad}}) \le \sum_{\substack{m < T/K \\ \alpha_m \ge 1/2}} \mathbb{P}_\mu\!\big(\hat{\mu}(m) \in \mathcal{R}_1(\alpha_m)\big) \le T (T + 1)^K \exp\!\left(-\frac{T}{K}\big(\Gamma_2(\mu) + \Delta_{\mathrm{bad}}(\mu)\big)\right),$$
so
$$\liminf_{T \to \infty} -\frac{1}{T}\log \mathbb{P}_\mu(E_{\mathrm{bad}}) \;\ge\; \mathfrak{e}^{\mathrm{Unif}}(\mu) + \frac{\Delta_{\mathrm{bad}}(\mu)}{K}. \tag{3.9}$$

**Bound on $E_{\mathrm{early}}$.** Fix $r \in \{2, \dots, K\}$, $m \le \bar{m}$, and $j \in [K] \setminus \{1, r\}$. Conditional on eliminating $r$ at block $m$, the total pull counts $N_1(m), N_j(m)$ of arms $1$ and $j$ by round $T$ are deterministic integers satisfying
$$N_1(m),\; N_j(m) \;\ge\; N_{\mathrm{min}}(m) := m + \left\lfloor \frac{T - m K}{K - 1} \right\rfloor \ge \frac{K T - m K}{K(K - 1)} - 1 \ge \frac{K - \bar{\alpha}(\mu)}{K(K - 1)} T - 1.$$
By (3.8) applied to the independent first $N_1(m)$ draws of arm $1$ and first $N_j(m)$ draws of arm $j$,
$$\begin{aligned}
\mathbb{P}_\mu\!\big(\hat{\mu}_1(N_1(m)) \le \hat{\mu}_j(N_j(m))\big)
&\le (T + 1)^2 \exp\!\left(-\inf_{z_1 \le z_j}\big(N_1(m)\, d_{\mathrm{Ber}}(z_1, \mu_1) + N_j(m)\, d_{\mathrm{Ber}}(z_j, \mu_j)\big)\right) \\
&\le (T + 1)^2 \exp\!\big(-N_{\mathrm{min}}(m)\, \Gamma_2(\mu)\big).
\end{aligned}$$
Summing over at most $K^2 T$ triples $(r, m, j)$ and noting $\frac{K - \bar{\alpha}}{K(K-1)} = \frac{1}{K}\big(1 + \frac{1 - \bar{\alpha}}{K-1}\big)$ yields
$$\liminf_{T \to \infty} -\frac{1}{T}\log \mathbb{P}_\mu(E_{\mathrm{early}}) \;\ge\; \mathfrak{e}^{\mathrm{Unif}}(\mu) + \frac{1 - \bar{\alpha}(\mu)}{K(K - 1)}\,\Gamma_2(\mu). \tag{3.10}$$

**Bound on $E_{\mathrm{late}}$.** Decompose $E_{\mathrm{late}}$ by the deterministic outcome $(r, m, j)$, where $r = 0$ denotes no elimination (with $m = \lfloor T/K \rfloor$) and $r \in \{2, \dots, K\}$ denotes elimination of $r$ at block $m \in (\bar{m}, m_{\max}]$, and $j \in [K] \setminus \{1, r\}$ satisfies $\hat{\mu}_1(N_1) \le \hat{\mu}_j(N_j)$ at time $T$. There are at most $K^2 T$ such triples $(r, m, j)$, and for each triple the final pull counts $N_1, N_j$ are deterministic integers satisfying $N_1, N_j \ge N_{\mathrm{min}} := \min(N_1, N_j) \ge \lfloor T/K \rfloor \ge \bar{m}$.

- **Subcase 1 ($\mu_j < \mu_2$).** Dropping the non-elimination constraint entirely, (3.8) gives
  $$\mathbb{P}_\mu\!\big(\hat{\mu}_1(N_1) \le \hat{\mu}_j(N_j)\big) \le (T + 1)^2 \exp\!\big(-N_{\mathrm{min}}\, d_{\mathrm{Ch}}(\mu_1, \mu_j)\big),$$
  whose exponent is at least $\frac{1}{K} d_{\mathrm{Ch}}(\mu_1, \mu_j) = \mathfrak{e}^{\mathrm{Unif}}(\mu) + \frac{1}{K}\big(d_{\mathrm{Ch}}(\mu_1, \mu_j) - \Gamma_2(\mu)\big)$.
- **Subcase 2 ($\mu_j = \mu_2$).** Because $K \ge 3$, choose a third arm $q \in [K] \setminus \{1, j\}$; then $\mu_q \le \mu_2 < z^*$. Let $n_{2, i} := N_i - \bar{m} \ge 0$ and $\lambda_i := \bar{m}/N_i \in (0, 1]$ for $i \in \{1, j\}$. Split the reward stream of arm $i \in \{1, j\}$ into the independent empirical averages $X_i^{(1)} := \hat{\mu}_i(\bar{m})$ (first $\bar{m}$ pulls) and $X_i^{(2)}$ (next $n_{2, i}$ pulls, omitted if $n_{2, i} = 0$), and let $X_q^{(1)} := \hat{\mu}_q(\bar{m})$. Then the final mean is $\bar{X}_i = \lambda_i X_i^{(1)} + (1 - \lambda_i) X_i^{(2)}$ for $i \in \{1, j\}$. On the event $E_{\mathrm{late}}(r, m, j)$, both of the following hold:
  $$(a)\; \hat{\mu}(\bar{m}) \notin \mathcal{R}_q(\alpha_{\bar{m}}), \qquad (b)\; \bar{X}_1 \le \bar{X}_j.$$
  By (3.8) applied to the independent empirical averages $(X_1^{(1)}, X_j^{(1)}, X_q^{(1)}, X_1^{(2)}, X_j^{(2)})$, the probability of any feasible tuple $(x_1, x_j, x_q, y_1, y_j)$ (with $\bar{x}_i := \lambda_i x_i + (1 - \lambda_i) y_i$) is at most $\exp(-E_{\mathrm{tot}})$, where
  $$E_{\mathrm{tot}} := \bar{m}\big(d_{\mathrm{Ber}}(x_1, \mu_1) + d_{\mathrm{Ber}}(x_j, \mu_2) + d_{\mathrm{Ber}}(x_q, \mu_q)\big) + n_{2, 1}\, d_{\mathrm{Ber}}(y_1, \mu_1) + n_{2, j}\, d_{\mathrm{Ber}}(y_j, \mu_2).$$
  Because $\phi_{\mathrm{Ber}}''(t) = \frac{1}{t(1-t)} \ge 4$ on $(0, 1)$, $t \mapsto d_{\mathrm{Ber}}(t, p)$ is $4$-strongly convex on $[0, 1]$. We apply $4$-strong convexity in three places:
  1. For each $i \in \{1, j\}$, $\lambda_i d_{\mathrm{Ber}}(x_i, \mu_i) + (1 - \lambda_i) d_{\mathrm{Ber}}(y_i, \mu_i) \ge d_{\mathrm{Ber}}(\bar{x}_i, \mu_i) + 2\lambda_i(1 - \lambda_i)(x_i - y_i)^2$. Since $x_i - \bar{x}_i = (1 - \lambda_i)(x_i - y_i)$, whenever $\lambda_i < 1$ we have $2\lambda_i(1 - \lambda_i)(x_i - y_i)^2 = \frac{2\lambda_i}{1 - \lambda_i}(x_i - \bar{x}_i)^2 \ge 2\lambda_i (x_i - \bar{x}_i)^2$, and when $\lambda_i = 1$, $x_i = \bar{x}_i$ identically. Multiplying by $N_i$ gives
     $$\bar{m}\, d_{\mathrm{Ber}}(x_i, \mu_i) + n_{2, i}\, d_{\mathrm{Ber}}(y_i, \mu_i) \;\ge\; N_i\, d_{\mathrm{Ber}}(\bar{x}_i, \mu_i) + 2\bar{m}(x_i - \bar{x}_i)^2.$$
  2. The function $(\bar{x}_1, \bar{x}_j) \mapsto d_{\mathrm{Ber}}(\bar{x}_1, \mu_1) + d_{\mathrm{Ber}}(\bar{x}_j, \mu_2)$ is $4$-strongly convex on the convex halfspace $\{(\bar{x}_1, \bar{x}_j) \in [0, 1]^2 : \bar{x}_1 \le \bar{x}_j\}$ and achieves its unique constrained minimum at $(z^*, z^*)$ with value $\Gamma_2(\mu)$. By first-order optimality on a convex domain plus $4$-strong convexity,
     $$d_{\mathrm{Ber}}(\bar{x}_1, \mu_1) + d_{\mathrm{Ber}}(\bar{x}_j, \mu_2) \;\ge\; \Gamma_2(\mu) + 2(\bar{x}_1 - z^*)^2 + 2(\bar{x}_j - z^*)^2.$$
  3. By $4$-strong convexity at $x_q = \mu_q$ (Pinsker's inequality), $d_{\mathrm{Ber}}(x_q, \mu_q) \ge 2(x_q - \mu_q)^2$.

  Combining (1)–(3) with $N_1, N_j \ge N_{\mathrm{min}} \ge \bar{m}$ and $2(\bar{x}_i - z^*)^2 + 2(x_i - \bar{x}_i)^2 \ge (x_i - z^*)^2$ gives
  $$E_{\mathrm{tot}} \;\ge\; N_{\mathrm{min}}\, \Gamma_2(\mu) + \bar{m}\Big((x_1 - z^*)^2 + (x_j - z^*)^2 + 2(x_q - \mu_q)^2\Big). \tag{3.11}$$
  Finally, for all $T$ large enough that $\alpha_{\bar{m}} \ge \max\!\big(\frac{1}{2},\; \bar{\alpha}(\mu) - \frac{\gamma_0(\mu)}{2(1 - \mu_2)}\big)$, we have $\alpha_{\bar{m}}(1 - \mu_q) - (1 - z^*) \ge \alpha_{\bar{m}}(1 - \mu_2) - (1 - z^*) \ge \frac{\gamma_0(\mu)}{2}$. Because $x_1$ and $x_j$ are two distinct coordinates of $\hat{\mu}(\bar{m})$, $x_{[2]} \ge w := \min(x_1, x_j)$. Since $\alpha_{\bar{m}} \ge 1/2$, condition $(a)$ ($\hat{\mu}(\bar{m}) \notin \mathcal{R}_q(\alpha_{\bar{m}})$) forces $\alpha_{\bar{m}}(1 - x_q) \le 1 - w$: indeed, if $w = 1$, then $x_{[2]} = 1$ so $\hat{\mu}(\bar{m}) \notin \mathcal{R}_q(\alpha_{\bar{m}})$ forces $x_q = 1$, giving $0 \le 0$; if $w < 1$ and $\alpha_{\bar{m}}(1 - x_q) \ge 1 - w$, then $x_q < w \le x_{[2]}$ and $\alpha_{\bar{m}}\frac{1 - x_q}{1 - x_{[2]}} \ge \alpha_{\bar{m}}\frac{1 - x_q}{1 - w} \ge 1$, triggering the gate, contradiction. Therefore $\alpha_{\bar{m}}(1 - x_q) \le 1 - w$, which rearranges to
  $$\alpha_{\bar{m}}(x_q - \mu_q) + (z^* - w) \;\ge\; \alpha_{\bar{m}}(1 - \mu_q) - (1 - z^*) \;\ge\; \frac{\gamma_0(\mu)}{2}.$$
  Since $(x_1 - z^*)^2 + (x_j - z^*)^2 \ge (z^* - w)^2$, Cauchy–Schwarz with $\alpha_{\bar{m}} < 1$ yields
  $$(z^* - w)^2 + 2(x_q - \mu_q)^2 \;\ge\; \frac{\big(\alpha_{\bar{m}}(x_q - \mu_q) + (z^* - w)\big)^2}{1 + \alpha_{\bar{m}}^2 / 2} \;\ge\; \frac{(\gamma_0(\mu)/2)^2}{3/2} \;=\; \frac{\gamma_0(\mu)^2}{6}.$$
  Substituting into (3.11) and summing over at most $K^2 T (T + 1)^5$ feasible tuples gives
  $$\liminf_{T \to \infty} -\frac{1}{T}\log \mathbb{P}_\mu(E_{\mathrm{late}}) \;\ge\; \mathfrak{e}^{\mathrm{Unif}}(\mu) + \frac{1}{K}\min\!\left(\min_{j : \mu_j < \mu_2} \big(d_{\mathrm{Ch}}(\mu_1, \mu_j) - \Gamma_2(\mu)\big),\;\; \frac{\bar{\alpha}(\mu)\,\gamma_0(\mu)^2}{6}\right). \tag{3.12}$$

Combining (3.9), (3.10), and (3.12) via $\mathbb{P}_\mu(\hat{I}_T \neq 1) \le \mathbb{P}_\mu(E_{\mathrm{bad}}) + \mathbb{P}_\mu(E_{\mathrm{early}}) + \mathbb{P}_\mu(E_{\mathrm{late}})$ establishes (3.6)–(3.7). $\square$

**Corollary 2.1 (Binomial$(M, p)$ Extension and $K$-Arm Early-Elimination Enhancement).**
1. *(Binomial$(M, p)$):* For any fixed integer $M \ge 1$, running `AGE` on the normalized empirical means $\hat{p}_i(m) = \hat{\mu}_i(m)/M \in [0, 1]$ satisfies $\mathfrak{e}^{\mathrm{AGE}}(\mu) \ge \mathfrak{e}^{\mathrm{Unif}}(\mu) + M \cdot \Delta_*(\mu/M) > \mathfrak{e}^{\mathrm{Unif}}(\mu)$ for every $K \ge 3$ and every $\mu \in \mathcal{S}_K^{\mathrm{Bin}(M)}$ (because $d_{\mathrm{Bin}(M)}(x, \mu) = M\, d_{\mathrm{Ber}}(x/M, \mu/M)$ and each Bernoulli reward block of size $M$ has at most $Mm + 1$ types).
2. *(Early elimination down to $\alpha = 1/(K-1)$ for $K \ge 4$):* Augmenting the gate $\mathcal{R}_r(\alpha)$ with the $K$-arm minimum clause
   $$\mathcal{R}_r^{\mathrm{enh}}(\alpha) := \mathcal{R}_r(\alpha) \cup \left\{x \in [0, 1]^K : x_r < \min_{i \neq r} x_i \;\text{ and }\; \alpha \cdot \min\!\left(\frac{1 - x_r}{1 - \min_{i \neq r} x_i},\; K - 1\right) \ge 1\right\}$$
   preserves strict safety (3.5) (applying the identical proof of Lemma 2.2 to all $K - 1$ arms $j \neq 1$, where the multiplier $2\alpha \ge 1$ improves to $(K - 1)\alpha \ge 1$) while enabling elimination as early as $\alpha = \frac{1}{K - 1}$ on instances with a single well-separated worst arm.

---

## 4. Theorem 3: Upper-Tail Divergence-to-Chernoff Criterion and Open-Gate Elimination Obstruction for Unbounded Non-Gaussian NEFs

Why did the parameter-free adaptive gate `AGE` succeed globally on Bernoulli and Binomial$(M, p)$ bandits despite Theorem 1's collapse $\kappa_K = 1$, and does the same adaptive elimination mechanism work on unbounded non-Gaussian NEFs such as Poisson, Exponential, Gamma, Geometric, and Negative Binomial? Theorem 3 reveals a **sharp information-geometric dichotomy** governed by a single upper-tail invariant.

For a regular one-parameter NEF $\mathcal{F}$ with natural parameter space $\Theta = (\theta_-, \theta_+)$, define its **upper-tail divergence-to-Chernoff ratio**:
$$\Lambda_+(\mathcal{F}) := \sup_{\substack{x_1, m \in \mathcal{M} \\ x_1 < m}} \liminf_{\theta_1 \to \theta_+^-} \frac{d(x_1, A'(\theta_1))}{d_{\mathrm{Ch}}(A'(\theta_1), m)} \;=\; \sup_{\substack{x_1, m \in \mathcal{M} \\ x_1 < m}} \liminf_{\theta_1 \to \theta_+^-} \frac{\phi(x_1) + A(\theta_1) - \theta_1 x_1}{A(\theta_1) + A(\theta(m)) - 2 A\!\left(\frac{\theta_1 + \theta(m)}{2}\right)}. \tag{4.1}$$

**Definition 4.1 (Uniform-Prefix Open-Gate Arm-Elimination Policy).** A fixed-budget BAI policy $\pi$ for $K$ arms has a *strictly sub-horizon uniform-prefix open-gate elimination event* if there exist an arm $r \in [K]$, budget fractions $0 < \alpha_0 \le \alpha < 1$, and a non-empty open set $U \subseteq \mathcal{M}^K$ such that for all sufficiently large $T$, the policy pulls all $K$ arms uniformly for at least $m_0 = \lfloor \alpha_0 T / K \rfloor$ rounds per arm without eliminating any arm, and on the coupled i.i.d. reward tape whenever the empirical mean trajectory satisfies $\hat{\mu}(m) \in U$ for all $m \in [m_0, m_1]$ (where $m_1 = \lfloor \alpha T / K \rfloor$), the policy eliminates arm $r$ by block $m_1$ without first eliminating another arm (hence $\hat{I}_T \neq r$). This class strictly contains (i) all fixed-checkpoint open-gate policies—including every unconditional BAE policy and Successive Rejects—with $\alpha_0 = \alpha$, and (ii) all continuously monitored uniform-prefix elimination policies (such as `AGE`-type policies with earliest active gate fraction $\alpha_0 > 0$) whenever their open gate region for some arm $r$ at $\alpha \in (\alpha_0, 1)$ contains a point outside the closure of the earlier-active gates of the other arms (for instance, any $x \in U_r(\alpha)$ with $x_r < \min_{j \neq r} x_j$ under any worst-arm-eliminating gate).

**Theorem 3 (Upper-Tail Classification and Impossibility for $\Lambda_+(\mathcal{F}) = 1$ NEFs).** *Let $\mathcal{F}$ be a regular one-parameter NEF.*

1. **(General Structural Evaluation of $\Lambda_+(\mathcal{F})$):**
   - *(Bounded upper mean with linear asymptotics — Bernoulli, Binomial$(M, p)$):* If $\theta_+ = +\infty$ and $A(\theta) = M_+\theta + o(1)$ as $\theta \to +\infty$ (so $M_+ < \infty$), then for every $x_1 < m$ in $\mathcal{M}$, $\lim_{\theta_1 \to +\infty} \frac{d(x_1, A'(\theta_1))}{d_{\mathrm{Ch}}(A'(\theta_1), m)} = +\infty$, so $\Lambda_+(\mathcal{F}) = +\infty$.
   - *(Power-law log-partition — Homoscedastic Gaussian at $p = 2$):* If $\theta_+ = +\infty$ and $A(\theta) \sim c\theta^p$ ($c > 0, p > 1$) as $\theta \to +\infty$, then $\Lambda_+(\mathcal{F}) = \frac{1}{1 - 2^{1-p}} \in (1, \infty)$; for homoscedastic Gaussian ($p = 2$), $\Lambda_+(\mathcal{N}) = 2$.
   - *(Finite upper pole — Exponential, Gamma$(r)$, Geometric, Negative Binomial$(r)$):* If $\theta_+ < +\infty$ and $\lim_{\theta \to \theta_+^-} A(\theta) = +\infty$, then for every $x_1 < m$ in $\mathcal{M}$, $\lim_{\theta_1 \to \theta_+^-} \frac{d(x_1, A'(\theta_1))}{d_{\mathrm{Ch}}(A'(\theta_1), m)} = 1$, hence $\Lambda_+(\mathcal{F}) = 1$.
   - *(Super-exponential growth — Poisson):* If $\theta_+ = +\infty$, $\lim_{\theta \to +\infty} \theta / A(\theta) = 0$, and $\lim_{\theta \to +\infty} A(\theta/2 + c) / A(\theta) = 0$ for every $c \in \mathbb{R}$, then for every $x_1 < m$ in $\mathcal{M}$, $\lim_{\theta_1 \to +\infty} \frac{d(x_1, A'(\theta_1))}{d_{\mathrm{Ch}}(A'(\theta_1), m)} = 1$, hence $\Lambda_+(\mathcal{F}) = 1$.

2. **(Open-Gate Elimination Obstruction when $\Lambda_+(\mathcal{F}) = 1$):** *Suppose $\mathcal{F}$ satisfies $\Lambda_+(\mathcal{F}) = 1$ (in particular, **Poisson, Exponential, Gamma$(r)$, Geometric, or Negative Binomial$(r)$**), and let $K \ge 2$. Then **no** policy $\pi$ possessing a strictly sub-horizon uniform-prefix open-gate elimination event at fraction $\alpha \in (0, 1)$ performs uniformly no worse than uniform sampling on $\mathcal{S}_K(\mathcal{F})$:*
   $$\inf_{\mu \in \mathcal{S}_K(\mathcal{F})} \frac{\mathfrak{e}^\pi(\mu)}{\mathfrak{e}^{\mathrm{Unif}}(\mu)} \;\le\; \alpha \;<\; 1. \tag{4.2}$$

*Proof.* **Part 1:** Fix any $x_1 < m$ in $\mathcal{M}$ and write $\theta_2 = \theta(m) \in \Theta$.
- *Linear asymptotics:* Numerator $\phi(x_1) + A(\theta_1) - \theta_1 x_1 = (M_+ - x_1)\theta_1 + \phi(x_1) + o(1) \to +\infty$ since $x_1 < m < M_+$. Denominator $A(\theta_1) + A(\theta_2) - 2 A((\theta_1 + \theta_2)/2) = M_+\theta_1 + A(\theta_2) - M_+(\theta_1 + \theta_2) + o(1) = A(\theta_2) - M_+\theta_2 + o(1) < \infty$. Hence the ratio diverges to $+\infty$.
- *Power-law $A(\theta) \sim c\theta^p$ ($p > 1$):* Numerator $A(\theta_1)(1 + o(1))$; denominator $A(\theta_1)(1 - 2 \cdot 2^{-p} + o(1)) = A(\theta_1)(1 - 2^{1-p} + o(1))$; ratio converges to $(1 - 2^{1-p})^{-1}$.
- *Finite upper pole $\theta_+ < \infty$ with $A(\theta_+^-) = +\infty$:* Since $\theta_2 < \theta_+$, the midpoint $\frac{\theta_1 + \theta_2}{2} \to \frac{\theta_+ + \theta_2}{2} < \theta_+$, so $A((\theta_1 + \theta_2)/2) \to A((\theta_+ + \theta_2)/2) < \infty$ and $\theta_1 x_1 \to \theta_+ x_1 < \infty$. Hence both numerator and denominator equal $A(\theta_1) + O(1)$, so their ratio converges to $1$.
- *Super-exponential growth:* Dividing numerator and denominator by $A(\theta_1) \to +\infty$ gives $\frac{1 + o(1)}{1 + o(1) - 2 o(1)} \to 1$. For Poisson, $A(\theta) = e^\theta$ satisfies $\theta e^{-\theta} \to 0$ and $e^{\theta/2 + c - \theta} = e^{c - \theta/2} \to 0$.

**Part 2:** Let $r \in [K]$, $0 < \alpha_0 \le \alpha < 1$, and non-empty open $U \subseteq \mathcal{M}^K$ be as in Definition 4.1, and pick $x = (x_1, \dots, x_K) \in U$. Set $m := \max_{i \neq r} x_i \in \mathcal{M}$. For any $\theta_1 \in \Theta$ sufficiently close to $\theta_+$ that $A'(\theta_1) > \max_{i \in [K]} x_i$, define the instance $\mu^{(\theta_1)} \in \mathcal{S}_K(\mathcal{F})$ by $\mu^{(\theta_1)}_r := A'(\theta_1)$ and $\mu^{(\theta_1)}_i := x_i$ for all $i \neq r$, so $I^*(\mu^{(\theta_1)}) = r$ and $\mathfrak{e}^{\mathrm{Unif}}(\mu^{(\theta_1)}) = \frac{1}{K} d_{\mathrm{Ch}}(A'(\theta_1), m)$.

Fix any $\delta > 0$. Because $U$ is open, choose $\varepsilon > 0$ small enough that $B_\varepsilon := \prod_{i=1}^K (x_i - \varepsilon, x_i + \varepsilon) \subseteq U$ and $|\theta_1 - \theta(x_r)|\varepsilon \le \delta$. On the coupled i.i.d. reward tape $(Y_{i, s})_{i \in [K], s \ge 1}$ with $m_0 = \lfloor \alpha_0 T / K \rfloor$ and $m_1 = \lfloor \alpha T / K \rfloor$, define the independent events
$$E_i := \big\{\forall s \in [m_0, m_1],\; |\hat{\mu}_i(s) - x_i| < \varepsilon\big\} \qquad (i = 1, \dots, K).$$
On $\bigcap_{i=1}^K E_i$, the uniform-prefix trajectory satisfies $\hat{\mu}(s) \in B_\varepsilon \subseteq U$ for all $s \in [m_0, m_1]$, so Definition 4.1 implies $\hat{I}_T \neq r$. For every $i \neq r$, $Y_{i, s} \stackrel{\mathrm{i.i.d.}}{\sim} P_{\theta(x_i)}$ has finite mean $x_i$ and $m_0 \to \infty$, so the Strong Law of Large Numbers yields $\mathbb{P}_{\mu^{(\theta_1)}}(E_i) \to 1$ as $T \to \infty$. For arm $r$, let $Q := P_{\theta(x_r)}^{\otimes m_1}$; by SLLN under $Q$, $Q(E_r) \to 1$ as $T \to \infty$. Moreover, on every sample path in $E_r$ we have $|\hat{\mu}_r(m_1) - x_r| < \varepsilon$, so the exact NEF log-likelihood ratio satisfies
$$\log \frac{dP_{\theta_1}^{\otimes m_1}}{dQ} = m_1\Big((\theta_1 - \theta(x_r))\hat{\mu}_r(m_1) - \big(A(\theta_1) - A(\theta(x_r))\big)\Big) = -m_1\, d(x_r, A'(\theta_1)) + m_1(\theta_1 - \theta(x_r))(\hat{\mu}_r(m_1) - x_r) \ge -m_1\big(d(x_r, A'(\theta_1)) + \delta\big).$$
Integrating over $E_r$ yields $\mathbb{P}_{\mu^{(\theta_1)}}(E_r) \ge Q(E_r) \exp\big(-m_1(d(x_r, A'(\theta_1)) + \delta)\big)$. By independence across arms,
$$\mathfrak{e}^\pi(\mu^{(\theta_1)}) \;\le\; \limsup_{T \to \infty} -\frac{1}{T} \log \prod_{i=1}^K \mathbb{P}_{\mu^{(\theta_1)}}(E_i) \;\le\; \frac{\alpha}{K}\big(d(x_r, A'(\theta_1)) + \delta\big).$$
Since $\delta > 0$ was arbitrary and $\mu^{(\theta_1)}$ does not depend on $\delta$, letting $\delta \to 0^+$ yields $\mathfrak{e}^\pi(\mu^{(\theta_1)}) \le \frac{\alpha}{K} d(x_r, A'(\theta_1))$. Finally, since $\mathcal{M}$ is an open interval, pick any $x' \in \mathcal{M}$ with $x' < m$ and set $\tilde{x} := \min(x_r, x') < m$. Because $\tilde{x} \le x_r < A'(\theta_1)$ and $z \mapsto d(z, A'(\theta_1))$ is decreasing on $(M_-, A'(\theta_1)]$, we have $d(x_r, A'(\theta_1)) \le d(\tilde{x}, A'(\theta_1))$. Sending $\theta_1 \to \theta_+^-$ gives
$$\liminf_{\theta_1 \to \theta_+^-} \frac{\mathfrak{e}^\pi(\mu^{(\theta_1)})}{\mathfrak{e}^{\mathrm{Unif}}(\mu^{(\theta_1)})} \;\le\; \alpha \cdot \liminf_{\theta_1 \to \theta_+^-} \frac{d(\tilde{x}, A'(\theta_1))}{d_{\mathrm{Ch}}(A'(\theta_1), m)} \;\le\; \alpha \cdot \Lambda_+(\mathcal{F}) \;=\; \alpha \;<\; 1,$$
proving (4.2). $\square$

### 4.1 Complete Classification Table Across Regular One-Parameter NEFs ($K \ge 3$)

| Family $\mathcal{F}$ | $\kappa_K(\mathcal{F})$ | $\Lambda_+(\mathcal{F})$ | Unconditional BAE ($\beta_K < 1$)? | Open-Gate Adaptive Elimination (`AGE`)? |
|---|---|---|---|---|
| Homoscedastic Gaussian $\mathcal{N}(\mu, \sigma^2)$ | $\frac{2(K-1)}{K} > 1$ | $2$ | **YES** ($\beta_K \ge \frac{K}{2(K-1)}$; IQW 2025) | **YES** (strictly everywhere) |
| Bernoulli $\mathrm{Ber}(p)$ / Binomial$(M, p)$ | $1$ | $+\infty$ | **NO** (Impossible $\forall \beta_K < 1$, Thm. 1) | **YES** (`AGE` strictly everywhere, Thm. 2) |
| Compact NEF subdomain $[L, U] \Subset \mathcal{M}$ | $\ge 1 + \frac{K-2}{K}\frac{v_{\min}}{v_{\max}} > 1$ | $+\infty$ (bounded) | **YES** ($\beta_K \ge 1/\kappa_K$, Thm. 1) | **YES** (strictly everywhere) |
| Poisson $\mathrm{Poi}(\mu)$ | $1$ | $1$ | **NO** (Impossible $\forall \beta_K < 1$, Thm. 1) | **NO** ($\forall$ open-gate elimination $\alpha < 1$, Thm. 3) |
| Exponential / Gamma$(r)$ | $1$ | $1$ | **NO** (Impossible $\forall \beta_K < 1$, Thm. 1) | **NO** ($\forall$ open-gate elimination $\alpha < 1$, Thm. 3) |
| Geometric / Negative Binomial$(r)$ | $1$ | $1$ | **NO** (Impossible $\forall \beta_K < 1$, Thm. 1) | **NO** ($\forall$ open-gate elimination $\alpha < 1$, Thm. 3) |

---

## 5. Theorem 4: Sharpness Converses, Exact Rational Negative Controls, and Scope Boundaries

**Theorem 4 (Sharpness of Main Constants, Reflected-Poisson Sufficiency/Non-Necessity Dichotomy, and Scope Boundaries).**
1. *(Exact sharpness of $\frac{1-a}{1-b}$ in Lemma 2.1):* For every $0 \le a < b < 1$,
   $$\inf_{\mu_1 \in (b, 1)} \frac{d_{\mathrm{Ber}}(a, \mu_1)}{d_{\mathrm{Ber}}(b, \mu_1)} \;=\; \frac{1 - a}{1 - b}.$$
   Hence no constant strictly larger than $\frac{1-a}{1-b}$ can replace it in Lemma 2.1, nor can any strictly larger replacement inside the active unclipped regime $\frac{1-a}{1-b} < 2$ preserve the pairwise KL safety certificate $\alpha\, d_{\mathrm{Ber}}(a, \mu_1) \ge d_{\mathrm{Ber}}(b, \mu_1)$ uniformly over $\mu_1 \in (b, 1)$ (note that increasing a ratio already $\ge 2$ leaves the capped expression $\min(\cdot, 2)$ unchanged).
2. *(Necessity of $K \ge 3$):* For $K = 2$, $x_{[2]} = \min(x_1, x_2)$, so $x_r < x_{[2]}$ is impossible for both $r \in \{1, 2\}$ and $\mathcal{R}_r(\alpha) = \emptyset$; `AGE` reduces identically to uniform sampling, matching the ICML 2024 admissibility theorem of Wang, Ariu, and Proutiere for $K = 2$ Bernoulli bandits.
3. *(Variance-ratio collapse vs. Reflected-Poisson non-necessity for unconditional BAE):* On Bernoulli $[L, 1-L]$, Poisson $[L, 1]$, and Exponential $[L, 1]$, letting $L \to 0^+$ drives $v_{\min}/v_{\max} \to 0$ and $\kappa_K(\mathcal{F}_{[L, U]}) \to 1$, so the compact-domain hypothesis in Theorem 1(3) cannot be removed for those families. Conversely, $v_{\min}/v_{\max} > 0$ is **not necessary** across arbitrary regular NEFs: for **reflected Poisson** rewards ($-X$ with $X \sim \mathrm{Poi}(a)$, log-partition $A(\theta) = e^{-\theta}$ on $\Theta = \mathbb{R}$, mean $\mu = -e^{-\theta} \in (-\infty, 0)$, variance $V(\mu) = -\mu$), the global variance ratio is $\inf V / \sup V = 0$, yet $\kappa_K = \frac{2(K - 1)}{K}$ attains the full homoscedastic Gaussian ceiling!
4. *(Honest scope boundary for $\Lambda_+(\mathcal{F}) = 1$ families):* Theorem 3 rules out every uniform-prefix open-gate arm-elimination policy (Definition 4.1, including all unconditional BAE and `AGE`-type policies) on Poisson, Exponential, Gamma, Geometric, and Negative Binomial bandits. Whether a *non-elimination* adaptive policy (which continuously tilts sampling proportions strictly away from $1/K$ without ever permanently discarding an arm on an open empirical-mean set) can dominate uniform sampling on $K \ge 3$ Poisson or Exponential bandits remains an open problem.

*Proof.* For (1), as $\mu_1 \to 1^-$, $d_{\mathrm{Ber}}(a, \mu_1) = (1 - a)\log\frac{1}{1-\mu_1} + O(1)$ and $d_{\mathrm{Ber}}(b, \mu_1) = (1 - b)\log\frac{1}{1-\mu_1} + O(1)$, so $\lim_{\mu_1 \to 1^-} \frac{d_{\mathrm{Ber}}(a, \mu_1)}{d_{\mathrm{Ber}}(b, \mu_1)} = \frac{1-a}{1-b}$, matching Lemma 2.1's lower bound; in the active regime $\frac{1-a}{1-b} < 2$, taking $\alpha$ strictly between the reciprocal of the inflated factor and $\frac{1-b}{1-a}$ admits $\mu_1 \to 1^-$ where $\alpha\, d_{\mathrm{Ber}}(a, \mu_1) < d_{\mathrm{Ber}}(b, \mu_1)$. Part (2) follows directly from (3.1). For (3), the three collapse examples follow from Theorem 1(2). For reflected Poisson, fix any $\mu = (-a, -b, -\mu_3, \dots, -\mu_K)$ with $0 < a < b \le \mu_3 \le \dots \le \mu_K$. Since increasing $-\mu_j$ to $-b$ ($j \ge 3$) only decreases $\Gamma_K(\mu)$ while preserving $\Gamma_2(\mu)$, it suffices to bound the symmetric ratio $\Psi_K(-a, -b) / \Psi_2(-a, -b)$. By Lemma 1.1 with $A(\theta) = e^{-\theta}$ ($\theta_1 = -\log a$, $\theta_2 = -\log b$), setting $t := \sqrt{a/b} \in (0, 1)$ gives
$$\Psi_2(-a, -b) = a + b - 2\sqrt{ab} = b(1 - t)^2, \qquad \Psi_K(-a, -b) = a + (K - 1)b - K a^{1/K} b^{(K-1)/K} = b\, F(t),$$
where $F(t) := t^2 + K - 1 - K t^{2/K}$. Clearly $F(1) = 0$, $F'(t) = 2t - 2 t^{2/K - 1}$ satisfies $F'(1) = 0$, and for every $t \in (0, 1)$ and $K \ge 3$ (so $\frac{2}{K} - 2 < 0$ and $t^{2/K - 2} > 1$),
$$F''(t) = 2 + 2\left(1 - \frac{2}{K}\right) t^{\frac{2}{K} - 2} \;>\; 2 + 2\left(1 - \frac{2}{K}\right) = \frac{4(K - 1)}{K}.$$
Integrating $F''$ twice from $t$ to $1$ yields $F(t) > \frac{2(K - 1)}{K}(1 - t)^2$ for all $t \in (0, 1)$, so $\Gamma_K(\mu)/\Gamma_2(\mu) \ge \frac{2(K - 1)}{K}$ on every instance, while the small-gap limit $t \to 1^-$ matches the universal upper bound (2.2), proving $\kappa_K = \frac{2(K - 1)}{K}$. $\square$

---

## 6. Machine Verification Summary (`verify.py`)

The standalone pure-Python-stdlib verifier `verify.py` (using **zero floats**, **zero complex literals**, **zero `assert` statements**, and **zero tolerance slack** via certified exact rational interval arithmetic over `fractions.Fraction` and `math.isqrt`) independently certifies:

1. **Theorem 1(2) Unconditional BAE Impossibility Witnesses:** Certified zero-tolerance disjoint rational intervals showing $\beta_K \Gamma_K(\mu) < \Gamma_2(\mu)$ across $K \in \{3, 4, 5\}$ and $\beta_K \in \{1/2, 2/3, 3/4, 9/10, 99/100\}$ for Bernoulli, Poisson, and Exponential bandits, plus exact reproduction of Wang–Ariu–Proutiere's $\mu = (1/2, 3/10, 3/10)$ SR failure witness.
2. **Theorem 1(3) & Corollary 1.1 Exact Rational Checks:** Certified verification of $\overline{\log}(K) > 2(K-1)/K$ for all $K \in \{4, \dots, 200\}$ (and exact equality at $K = 3$), exact Gaussian ceiling $\Psi_K/\Psi_2 = 2(K-1)/K$, and compact-domain lower bound $\Gamma_K/\Gamma_2 \ge 1 + \frac{K-2}{K}\frac{v_{\min}}{v_{\max}}$ across Bernoulli $[a, 1-a]$, Poisson $[L, U]$, and Exponential $[L, U]$ grids.
3. **Lemma 2.1, Lemma 2.2, and Theorem 2 (`AGE` Strict Pointwise Dominance Everywhere):** Certified zero-tolerance verification of the integral remainder inequality (3.2) across diverse rational $(a, b, \mu_1)$ (including boundary $a = 0$), exact verification of the uniform strict safety gap (3.5) across rational $(K, \mu, \alpha, x)$ covering Case A and Subcases B1–B3 (including $b = 1$), and certified strict positivity $\Delta_*(\mu) > 0$ on diverse $K \in \{3, 4, 5\}$ Bernoulli instances (both symmetric $\mu_2 = \dots = \mu_K$ and asymmetric $\mu_2 > \mu_K$, interior and near-boundary).
4. **Theorem 3 Open-Gate Elimination Obstruction Witnesses:** Certified zero-tolerance rational intervals demonstrating $\alpha\, d(x_1, M) < d_{\mathrm{Ch}}(M, 1)$ for Poisson, Exponential, and Geometric families across $\alpha \in \{1/2, 3/4, 9/10, 19/20\}$.
5. **Theorem 4 Negative Controls:** Sharpness counterexamples refuting any inflated constant $\frac{1-a}{1-b} + \frac{1}{100}$ in Lemma 2.1, vacuity of the top-two gate at $K = 2$, and exact rational-interval monotonicity/ordering checks with fail-closed disjoint-endpoint enforcement.
