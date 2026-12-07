# Joint Differential Privacy for Free in Adversarial Linear Contextual Bandits: Preconditioned Multi-Scale AdaC-OFUL, Algorithmic Tightness, and Direct JDP Coupling Lower Bounds

**Target Open Problem:** Achraf Azize and Debabrota Basu, *"Open Problem: What is the Complexity of Joint Differential Privacy in Linear Contextual Bandits?"*, Proceedings of the 37th Annual Conference on Learning Theory (**COLT 2024**), PMLR 247:5306–5311 (PDF pp. 1–6).

**Verification Status:** Concrete rational and outward-rounded rational-interval checks for the algebraic identities, Bun–Steinke conversion, replacement-case sensitivity bounds, Kiefer matrix-convexity witnesses, Theorem 1 step-size/invariant/finite-replay checks, Theorem 2(a)–(b) exact algebraic bounds (including the $T = 16$ edge case, saturated branch, and stopping-time epoch ratios), Theorem 3 exhaustive $d \le 4$ coupling & horizon-capped constant checks, and Proposition 4 harmonic sums are independently certified in zero-float arithmetic by [`verify.py`](./verify.py) (strict pure Python 3 standard library, `python3 -B -I -O -W error verify.py`). All asymptotic and probabilistic proofs in this document are referee-grade mathematical proofs audited alongside those finite rational checks (not Lean kernel-verified).

---

## Executive Summary and Resolution Map

Azize and Basu (COLT 2024, p. 2) pose three open questions regarding linear contextual bandits under Joint Differential Privacy (JDP) with adversarial contexts:

- **Q1:** *Is it possible to derive matching upper and lower bounds on regret, for linear contextual bandits, under JDP and adversarial contexts?*
- **Q2:** *Is JDP achievable for free in this setting?* (i.e., can the additive privacy penalty avoid any $\mathrm{poly}(T)$ / $\sqrt{T}/\sqrt{\varepsilon}$ dependence on $T$, growing only polylogarithmically in $T$?)
- **Q3:** *If not, what is the minimal set of assumptions on context generation to achieve JDP for free?*

They further highlight two concrete technical bottlenecks (COLT 2024, p. 4):
1. Whether **AdaC-OFUL** (Azize & Basu, IEEE SaTML 2024)—an adaptive-epoch, parallel-composition extension of Rarely Switching OFUL (Abbasi-Yadkori, Pál, & Szepesvári, NeurIPS 2011) previously analyzed only for *public, stochastic* contexts—can be extended to *private, adversarial* contexts with negligible regret overhead; and
2. Whether **direct JDP regret lower bounds** can be derived via the sequential coupling/KL framework of Azize and Basu (NeurIPS 2022; IEEE SaTML 2024), complementing He, Zhang, and Zhang (ICML 2022, Proposition 4.3).

### Summary of Main Results

| Question / Topic | Result in This Work | Exact Rate / Statement |
|---|---|---|
| **Q2** (*JDP for free?*) & **AdaC-OFUL question** | **Resolved affirmatively (Theorem 1)** via binary-tree-free centered bucketed **Preconditioned Multi-Scale AdaC-OFUL (`PMS-AdaC-OFUL`)**: fixed-stream JDP privacy (Definition 1.1) + regret against fully adaptive contexts under enlarged-filtration subgaussian noise. Establishes **pure $\varepsilon$-JDP ($\delta = 0$)** for free alongside $\rho$-zCDP and $(\varepsilon,\delta)$-JDP. | For fixed $(S, \sigma)$ (exact $(S, \sigma)$-explicit bound in Theorem 1(2)):<br>- **$\rho$-zCDP-JDP:** $O\bigl(d\sqrt{T}\log^{3/2} T + \frac{d^3 \log^{7/2} T + d^{5/2}\log^{9/2} T + d^2 \log^5 T}{\sqrt{\rho}}\bigr)$<br>- **$(\varepsilon,\delta)$-JDP:** $O\bigl(d\sqrt{T}\log^{3/2} T + \frac{\sqrt{\log(1/\delta)+\varepsilon}}{\varepsilon}(d^3\log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T)\bigr)$<br>- **Pure $\varepsilon$-JDP ($\delta=0$):** $O\bigl(d\sqrt{T}\log^{3/2} T + \frac{d^{9/2}\log^{7/2} T + d^{7/2}\log^{9/2} T + d^{5/2}\log^{11/2} T}{\varepsilon}\bigr)$ |
| **Structural mechanism of the un-whitened $\sqrt{\lambda T}$ bottleneck** | **Exact surrogate algorithmic lower bounds (Theorem 2)** on unit-scale adversarial contexts $\|a\|_2 \in [1/\sqrt{2}, 1]$ defeating naive norm-bucketing | - **Deterministic un-whitened ridge-LinUCB surrogate (Thm. 2(a)):** exact $R_T = \sqrt{2 d \lambda T}$ (diagonal, all $d \ge 1$) and $R_T = \sqrt{d \lambda T / 2}$ (unit-scale anisotropic, all $d \ge 2$)<br>- **Fresh-noise rare-switching un-whitened LinUCB (Thm. 2(b)):** unconditional $\mathbb{E}[R_T] \ge \frac{4\sqrt{2}\,p_0}{9(1+4p_0)} T\alpha = \Omega\bigl(\min\{T, \sqrt{\min(\lambda,\sigma_\xi)T}\}\bigr)$ for all $T \ge 2, \lambda \ge 1$ at $d = 2$ via stopping-time Tower Property |
| **Q1** (*Matching bounds?*) & **direct JDP coupling question** | **Direct bounded-action JDP sequential-coupling lower bounds (Theorem 3)** | - **$\rho$-zCDP-JDP:** $\Omega\bigl(\max(d\sqrt{T}, \frac{d}{\sqrt{\rho}})\bigr)$<br>- **$(\varepsilon,\delta)$-JDP:** $\Omega\bigl(\max(d\sqrt{T}, \frac{d}{\varepsilon+\delta})\bigr)$ (pure $\varepsilon$-JDP at $\delta = 0$)<br>- **$K=2$ bounded round-robin:** $\Omega\bigl(\max(\sqrt{dT}, \frac{d}{\varepsilon+\delta})\bigr)$ (and $\frac{d}{\sqrt{\rho}}$, $\frac{d}{\varepsilon}$)<br>Matches Theorem 1 up to $\mathrm{polylog}(T)$ for fixed $(S,\sigma)$ whenever $T \ge \widetilde{\Omega}(d^4/\rho)$ (resp. $T \ge \widetilde{\Omega}(d^7/\varepsilon^2)$). |
| **Q3** (*Minimal context assumptions?*) | **Resolved for $T$-dependence (Theorem 1) + Harmonic Prediction-Error Lemma (Proposition 4)** | **No** stochasticity, diversity, or margin condition is required for JDP for free ($\|a\|_2 \le 1$ suffices). Under an explicit realized Gram eigenvalue floor $\lambda_{\min}(V_t) \ge \kappa(t-1)$ on a high-probability event $\mathcal{G}$, Proposition 4 gives the exact harmonic privacy prediction-error bound $2St_0 + \frac{\Xi_{\mathrm{priv}} + 3\Lambda_{\mathrm{priv}} S}{\kappa}\ln(1 + \frac{\kappa T}{\Lambda_{\mathrm{priv}}})$. |

### Literature Positioning and Transparent Concurrent-Work Attribution

We explicitly credit and position against all prior and concurrent literature recorded in [`prior-art.json`](./prior-art.json):
- **Shariff and Sheffet (NeurIPS 2018, `arXiv:1810.00068`):** Introduced $(\varepsilon,\delta)$-JDP for linear contextual bandits, proved standard DP forces $\Omega(T)$ regret (Claim 13), and proposed Tree-Based JDP-LinUCB (Algorithm 1; Corollaries 10 and 12 for Gaussian-shift and Wishart matrix mechanisms) with regret $\widetilde{O}(d\sqrt{T} + d^{3/4}\sqrt{T\log(1/\delta)}/\sqrt{\varepsilon})$. Theorem 1 eliminates the $\sqrt{T}/\sqrt{\varepsilon}$ term; Theorem 2(a) analyzes the deterministic un-whitened ridge-LinUCB surrogate to expose the structural anisotropic mechanism behind the $\sqrt{\lambda T}$ regularization barrier.
- **He, Zhang, and Zhang (ICML 2022, PMLR 162:8660–8677, Proposition 4.3):** Already proved $\Omega(\sqrt{dT\log K} + d/(\varepsilon+\delta))$ under stochastic contexts via reduction to estimation error using a two-Gaussian-action construction (which also specializes to pure $\varepsilon$-JDP at $\delta = 0$, while the classical $\Omega(d\sqrt{T})$ statistical term matches $\sqrt{dT\log K}$ at $K = 2^d$). Theorem 3 provides a distinct **bounded-action direct JDP sequential-coupling proof** covering $\rho$-zCDP-JDP, $(\varepsilon,\delta)$-JDP, pure $\varepsilon$-JDP, and bounded $K = 2$ round-robin contexts without unbounded Gaussian actions.
- **Azize and Basu (NeurIPS 2022, `arXiv:2209.02570`; IEEE SaTML 2024, `arXiv:2309.00557`):** NeurIPS 2022 established pure $\varepsilon$-DP finite-armed bandit algorithms and sequential-coupling lower bounds; IEEE SaTML 2024 closed non-contextual $\rho$-zCDP linear bandits, proposed AdaC-OFUL (Algorithm 3, with cumulative Gaussian score noise and strict determinant trigger), and used a realized eigenvalue floor for public stochastic contexts (Theorem 5 & Appendix G). Theorem 1 extends the adaptive-epoch parallel-composition paradigm to private adversarial contexts via centered bucketed preconditioning.
- **Zhou (`arXiv:2612.04644`, Dec. 2, 2026 — concurrent/prior preprint; see also Zhou `arXiv:2605.23131`, May 2026):** Theorem 3.3 and Appendix D already establish binary-tree-free private rare switching achieving an additive $\widetilde{O}(d^{5/2}\sqrt{\log(2/\delta)}/\varepsilon)$ approximate $(\varepsilon, \delta)$-JDP regret bound using AboveThreshold, continuous geometry-dependent weighting, fresh disjoint-block releases, and the same equal-probability survival and unchanged-suffix induction as Lemma 2.4. Our `PMS-AdaC-OFUL` differs in two concrete respects: (i) it uses a **centered, dyadically bucketed** whitened release rather than continuous weighting; and (ii) it establishes **pure $\varepsilon$-JDP ($\delta = 0$)** for free alongside $\rho$-zCDP and $(\varepsilon, \delta)$-JDP.
- **Saha, Abernethy, Li, and Ziani (`arXiv:2611.40126`, Nov. 2026 — concurrent/prior preprint):** Corollary 20 already answers Q2 for approximate $(\varepsilon, \delta)$-JDP at $\widetilde{O}(d\sqrt{T} + d^2\sqrt{\log(1/\delta)}/\varepsilon)$ via a zCDP binary-tree private online confidence oracle (explicitly separating non-adaptive-coalition JDP privacy from adaptive-adversary regret). Neither Zhou (`arXiv:2612.04644`) nor Saha et al. (`arXiv:2611.40126`) establishes pure $\varepsilon$-JDP ($\delta = 0$) for free.
- **Other related trust/context models:** Chen, Li, Rakhlin, and Simchi-Levi (`arXiv:2502.13115`, 2025, *Beyond Covariance Matrix: The Statistical Complexity of Private Linear Regression*) introduce Information-Weighted Regression for private linear regression under unknown covariate distributions and apply it to private linear contextual bandits, reporting rate-optimal $\sqrt{T} + 1/\alpha$ regret under joint $\alpha$-privacy (near-free JDP) in response to Azize and Basu (2024); Hanna et al. (`arXiv:2207.03445`, 2022) treat non-contextual stochastic linear bandits; Chowdhury and Zhou (ICML 2022, `arXiv:2202.05567`) and Zhou and Chowdhury (`arXiv:2302.13945`, 2023) study shuffle-DP and federated settings; Garcelon et al. (NeurIPS 2021, `arXiv:2010.07778`) study local DP; Dubey and Pentland (NeurIPS 2020) and Sarmasarkar (`arXiv:2602.00417`, 2026) retain $\sqrt{T}/\sqrt{\varepsilon}$ privacy penalties under adversarial contexts; Roy, Chakraborty, and Basu (AISTATS 2025, PMLR 258, *FLIPHAT: Joint Differential Privacy for High Dimensional Linear Bandits*) require sparsity and stochastic contexts.

---

## 1. Problem Formulation and Privacy Preliminaries

Let $d \in \mathbb{Z}_{\ge 1}$, $T \in \mathbb{Z}_{\ge 2}$, $S \ge 1$, and $\sigma > 0$. An unknown parameter $\theta^\star \in B_2^d(S) \triangleq \{\theta \in \mathbb{R}^d : \|\theta\|_2 \le S\}$ governs rewards. We explicitly separate the **regret model** (which allows a fully adaptive adversary) from the **privacy model** (fixed neighboring user streams, matching Shariff & Sheffet 2018 and Azize & Basu COLT 2024 Definitions 1–2):

**Regret model (fully adaptive contexts & enlarged-filtration noise):** At each round $t \in [T] \triangleq \{1, \dots, T\}$, let $\mathcal{R}_{t-1}$ denote all internal randomness generated by the learner prior to observing $r_t$:
1. A (possibly **fully adaptive**) adversary chooses a nonempty compact decision set $\mathcal{A}_t \subset B_2^d(1) \triangleq \{a \in \mathbb{R}^d : \|a\|_2 \le 1\}$, measurable with respect to $\sigma(\mathcal{H}_{t-1}, \mathcal{R}_{t-1})$, where $\mathcal{H}_{t-1} = (\mathcal{A}_1, a_1, r_1, \dots, \mathcal{A}_{t-1}, a_{t-1}, r_{t-1})$.
2. The learner chooses an action $a_t \in \mathcal{A}_t$.
3. The learner observes a reward $r_t = \langle \theta^\star, a_t \rangle + \eta_t$, where $\eta_t$ is conditionally $\sigma$-subgaussian given the **enlarged filtration** $\widetilde{\mathcal{F}}_{t-1} \triangleq \sigma(\mathcal{H}_{t-1}, \mathcal{A}_t, a_t, \mathcal{R}_{t-1})$ (which holds automatically when reward noise $\eta_t$ is exogenous given $(\mathcal{H}_{t-1}, \mathcal{A}_t, a_t)$ and independent of the learner's internal randomness $\mathcal{R}_{t-1}$):
   $$\mathbb{E}\bigl[e^{\lambda \eta_t} \mid \widetilde{\mathcal{F}}_{t-1}\bigr] \le \exp\!\left(\frac{\lambda^2 \sigma^2}{2}\right) \qquad \forall \lambda \in \mathbb{R}.$$

The cumulative expected regret is
$$R_T \triangleq \mathbb{E}\!\left[\sum_{t=1}^T \max_{a \in \mathcal{A}_t} \langle \theta^\star, a - a_t \rangle\right].$$

### Definition 1.1 ($t$-Neighbouring Fixed Streams and JDP Variants; Shariff & Sheffet 2018; Azize & Basu COLT 2024, Defs. 1–2)

Two **fixed** (non-adaptive) context-reward streams $S = \{(\mathcal{A}_1, r_1), \dots, (\mathcal{A}_T, r_T)\}$ and $S' = \{(\mathcal{A}'_1, r'_1), \dots, (\mathcal{A}'_T, r'_T)\}$ (where each $r_s : \mathcal{A}_s \to \mathbb{R}$ denotes user $s$'s reward response map) are **$t$-neighbours** if $(\mathcal{A}_s, r_s) = (\mathcal{A}'_s, r'_s)$ for all $s \in [T] \setminus \{t\}$. Let $\pi(S)_{>t} \triangleq (a_{t+1}, \dots, a_T)$ denote the future action sequence produced by a randomized policy $\pi$ interacting with $S$ (probability over internal randomness of $\pi$).
1. **$(\varepsilon, \delta)$-JDP ($\varepsilon \ge 0, \delta \in [0, 1)$):** For every $t \in [T]$, every pair of $t$-neighbours $S, S'$, and every measurable event $E_{>t} \subset \mathcal{A}_{t+1} \times \cdots \times \mathcal{A}_T$,
   $$\Pr\bigl[\pi(S)_{>t} \in E_{>t}\bigr] \le e^\varepsilon \Pr\bigl[\pi(S')_{>t} \in E_{>t}\bigr] + \delta.$$
2. **Pure $\varepsilon$-JDP ($\varepsilon > 0$):** $(\varepsilon, 0)$-JDP.
3. **$\rho$-zCDP-JDP ($\rho > 0$):** For every $t \in [T]$, every pair of $t$-neighbours $S, S'$, and every Rényi order $\alpha \in (1, \infty)$,
   $$D_\alpha\bigl(\pi(S)_{>t} \,\|\, \pi(S')_{>t}\bigr) \le \alpha \rho,$$
   where $D_\alpha(P \| Q) \triangleq \frac{1}{\alpha - 1} \ln \int \bigl(\frac{dP}{dQ}\bigr)^\alpha dQ$.

*Remark 1.1 (Why JDP privacy requires fixed / non-adaptive neighboring streams).* No valid policy $\pi$ (which must play $a_t \in \mathcal{A}_t$) can satisfy nontrivial JDP against an adversary that observes user $1$'s realized action $a_1$ and adapts subsequent contexts to it: in $d = 1$, presenting $\mathcal{A}_1 = \{b\}$ ($b \in \{0, 1\}$) with zero rewards forces $a_1 = b$, and setting $\mathcal{A}_2 = \{a_1\}$ forces $\Pr[a_2 = 1] = b$, ruling out pure JDP, $(\varepsilon, \delta)$-JDP for every $\delta < 1$, and any finite $\rho$-zCDP. Thus, as in Shariff & Sheffet (2018), Azize & Basu (COLT 2024, Defs. 1–2), and Saha et al. (`arXiv:2611.40126`), privacy holds for fixed neighboring streams (non-adaptive coalitions), while regret holds even against fully adaptive context sequences.

### Lemma 1.2 (Exact zCDP-to-$(\varepsilon,\delta)$-DP Conversion; Bun & Steinke, TCC 2016, `arXiv:1605.02065`)
1. Any pure $\varepsilon_0$-DP mechanism satisfies $\frac{1}{2}\varepsilon_0^2$-zCDP.
2. Any $\rho$-zCDP mechanism satisfies $(\varepsilon, \delta)$-DP for every $\delta \in (0, 1)$ with $\varepsilon = \rho + 2\sqrt{\rho \ln(1/\delta)}$.
3. Conversely, for every $\varepsilon > 0$ and $\delta \in (0, 1)$, setting
   $$\rho(\varepsilon, \delta) \triangleq \Bigl(\sqrt{\ln(1/\delta) + \varepsilon} - \sqrt{\ln(1/\delta)}\Bigr)^2$$
   satisfies $\rho(\varepsilon, \delta) + 2\sqrt{\rho(\varepsilon, \delta)\ln(1/\delta)} = \varepsilon$ identically and
   $$\frac{1}{\sqrt{\rho(\varepsilon, \delta)}} = \frac{\sqrt{\ln(1/\delta) + \varepsilon} + \sqrt{\ln(1/\delta)}}{\varepsilon} \le \frac{2\sqrt{\ln(1/\delta) + \varepsilon}}{\varepsilon}.$$

*Proof.* Set $a \triangleq \ln(1/\delta) > 0$ and $u \triangleq \sqrt{a + \varepsilon} - \sqrt{a} > 0$. Then $u^2 + 2\sqrt{a}\,u = (a + \varepsilon + a - 2\sqrt{a(a+\varepsilon)}) + 2\sqrt{a(a+\varepsilon)} - 2a = \varepsilon$. Rationalizing gives $u = \frac{(a+\varepsilon)-a}{\sqrt{a+\varepsilon}+\sqrt{a}} = \frac{\varepsilon}{\sqrt{a+\varepsilon}+\sqrt{a}}$, so $1/u = \frac{\sqrt{a+\varepsilon}+\sqrt{a}}{\varepsilon} \le \frac{2\sqrt{a+\varepsilon}}{\varepsilon}$. $\square$

### Lemma 1.3 (Billboard Lemma for JDP; Hsu et al. 2014; Shariff & Sheffet 2018, Lemma 9)
Suppose a randomized policy $\pi$ produces a public billboard transcript $\mathcal{B} = (B_1, \dots, B_m)$ from $S$ such that, for every round $s \in [T]$, the action $a_s = \phi_s(\mathcal{B}_{<s}, \mathcal{A}_s)$ depends only on the current context $\mathcal{A}_s$ and the portion $\mathcal{B}_{<s}$ of the billboard published strictly before round $s$. If the full transcript $\mathcal{B}$ satisfies $(\varepsilon, \delta)$-DP (resp. pure $\varepsilon$-DP, resp. $\rho$-zCDP) with respect to every pair of $t$-neighbouring sequences $S, S'$, then $\pi$ satisfies $(\varepsilon, \delta)$-JDP (resp. pure $\varepsilon$-JDP, resp. $\rho$-zCDP-JDP).

*Proof.* Fix $t \in [T]$ and $t$-neighbours $S, S'$. For all $s > t$, $(\mathcal{A}_s, r_s) = (\mathcal{A}'_s, r'_s)$ is identical under $S$ and $S'$. Hence the future action tuple $(a_{t+1}, \dots, a_T)$ is a deterministic post-processing of $(\mathcal{B}, \mathcal{A}_{t+1}, \dots, \mathcal{A}_T)$. By the data-processing inequality for $(\varepsilon,\delta)$-DP, pure $\varepsilon$-DP, and Rényi divergence $D_\alpha$, $\pi(S)_{>t}$ and $\pi(S')_{>t}$ inherit the exact privacy guarantee of $\mathcal{B}$. $\square$

---

## 2. Elementary Matrix, SVT, and Adaptive Parallel Composition Lemmas

### Lemma 2.1 (Kiefer Matrix-Convexity Inequality)
Let $m \ge 1$, let $A_1, \dots, A_m \in \mathbb{S}_{++}^d$ be symmetric positive definite matrices, let $z_1, \dots, z_m \in \mathbb{R}^d$, and let $W \in \mathbb{S}_{++}^d$ satisfy $W \succeq \sum_{i=1}^m A_i$. Then
$$\Bigl(\sum_{i=1}^m z_i\Bigr)^\top W^{-1} \Bigl(\sum_{i=1}^m z_i\Bigr) \le \sum_{i=1}^m z_i^\top A_i^{-1} z_i.$$

*Proof.* Let $A \triangleq \sum_{i=1}^m A_i \succ 0$. Since $W \succeq A \succ 0$, Löwner monotonicity of matrix inversion gives $W^{-1} \preceq A^{-1}$, so $z^\top W^{-1} z \le z^\top A^{-1} z$ for $z \triangleq \sum_{i=1}^m z_i$. For each $i \in [m]$ and every $v \in \mathbb{R}^d$, positive definiteness of $A_i$ yields
$$0 \le (v - A_i^{-1} z_i)^\top A_i (v - A_i^{-1} z_i) = v^\top A_i v - 2 v^\top z_i + z_i^\top A_i^{-1} z_i,$$
hence $2 v^\top z_i - v^\top A_i v \le z_i^\top A_i^{-1} z_i$. Summing over $i = 1, \dots, m$ gives $2 v^\top z - v^\top A v \le \sum_{i=1}^m z_i^\top A_i^{-1} z_i$. Substituting $v = A^{-1} z$ gives $z^\top A^{-1} z \le \sum_{i=1}^m z_i^\top A_i^{-1} z_i$. $\square$

### Lemma 2.2 (Trace-to-Determinant Inequality)
For every symmetric positive semidefinite matrix $A \in \mathbb{S}_+^d$,
$$\det(I_d + A) \ge 1 + \mathrm{tr}(A).$$

*Proof.* Let $\lambda_1, \dots, \lambda_d \ge 0$ be the eigenvalues of $A$. Expanding the product of nonnegative terms yields $\det(I_d + A) = \prod_{i=1}^d (1 + \lambda_i) = 1 + \sum_{i=1}^d \lambda_i + \sum_{|S| \ge 2} \prod_{i \in S} \lambda_i \ge 1 + \sum_{i=1}^d \lambda_i = 1 + \mathrm{tr}(A)$. $\square$

### Lemma 2.3 (Exact Pure-DP AboveThreshold; Lyu, Su, & Li, VLDB 2017, `arXiv:1603.01699`)
Let $q_1, \dots, q_Q$ be a stream of real-valued queries with $\max_{i \in [Q]} |q_i(D) - q_i(D')| \le 1$ on every pair of neighbouring datasets $D, D'$. Given $\varepsilon_1 > 0$, draw $\rho \sim \mathrm{Lap}(2/\varepsilon_1)$ once and $\nu_i \sim \mathrm{Lap}(4/\varepsilon_1)$ independently for $i = 1, \dots, Q$, and output the first index $I \in [Q]$ satisfying $q_I(D) + \nu_I \ge \rho$, or $\bot$ if none exists. Then:
1. **(Pure $\varepsilon_1$-DP):** For every $i^\star \in [Q] \cup \{\bot\}$ and all neighbouring $D, D'$, $\Pr[I(D) = i^\star] \le e^{\varepsilon_1} \Pr[I(D') = i^\star]$.
2. **(Tail bound):** For every $\gamma \in (0, 1)$, with probability at least $1 - \gamma$,
   $$|\rho| + \max_{i \in [Q]} |\nu_i| \le \frac{6}{\varepsilon_1} \ln\!\left(\frac{2 Q}{\gamma}\right).$$

*Proof.* (1) Fix $i^\star \in [Q]$. Denote the density of $\rho \sim \mathrm{Lap}(2/\varepsilon_1)$ by $f_\rho(z) = \frac{\varepsilon_1}{4} e^{-\varepsilon_1 |z|/2}$. By independence of $\nu_1, \dots, \nu_Q$ given $\rho = z$,
$$\Pr[I(D) = i^\star] = \int_{-\infty}^{\infty} f_\rho(z) \left(\prod_{i < i^\star} \Pr[\nu_i < z - q_i(D)]\right) \Pr[\nu_{i^\star} \ge z - q_{i^\star}(D)] \, dz.$$
Since $|q_i(D) - q_i(D')| \le 1$ for all $i$, we have $z - q_i(D) \le (z + 1) - q_i(D')$ for all $i < i^\star$ (so $\Pr[\nu_i < z - q_i(D)] \le \Pr[\nu_i < (z+1) - q_i(D')]$), and $z - q_{i^\star}(D) \ge (z + 1) - q_{i^\star}(D') - 2$. For $\nu \sim \mathrm{Lap}(b)$ with $b = 4/\varepsilon_1$, $\Pr[\nu \ge u - 2] \le e^{2/b} \Pr[\nu \ge u] = e^{\varepsilon_1/2} \Pr[\nu \ge u]$ for all $u \in \mathbb{R}$, and $f_\rho(z) \le e^{\varepsilon_1/2} f_\rho(z+1)$ for all $z \in \mathbb{R}$. Substituting $w = z + 1$ yields
$$\Pr[I(D) = i^\star] \le e^{\varepsilon_1/2} \cdot e^{\varepsilon_1/2} \int_{-\infty}^{\infty} f_\rho(w) \left(\prod_{i < i^\star} \Pr[\nu_i < w - q_i(D')]\right) \Pr[\nu_{i^\star} \ge w - q_{i^\star}(D')] \, dw = e^{\varepsilon_1} \Pr[I(D') = i^\star].$$
For $i^\star = \bot$, the same shift $w = z + 1$ without the final factor gives $\Pr[I(D) = \bot] \le e^{\varepsilon_1/2} \Pr[I(D') = \bot] \le e^{\varepsilon_1} \Pr[I(D') = \bot]$.

(2) For $X \sim \mathrm{Lap}(b)$, $\Pr[|X| > t] = e^{-t/b}$. Hence $\Pr[|\rho| > \frac{2}{\varepsilon_1} \ln(2/\gamma)] = \gamma/2$ and $\Pr[\max_{i \in [Q]} |\nu_i| > \frac{4}{\varepsilon_1} \ln(2Q/\gamma)] \le Q \cdot \frac{\gamma}{2Q} = \gamma/2$. Since $Q \ge 1$, $\ln(2/\gamma) \le \ln(2Q/\gamma)$, and a union bound gives $|\rho| + \max_i |\nu_i| \le \frac{6}{\varepsilon_1} \ln(2Q/\gamma)$ with probability $\ge 1 - \gamma$. $\square$

### Lemma 2.4 (Exact Adaptive Parallel Composition for Sequential Epochs)
Suppose a billboard protocol executes at most $E_{\max} \ge 1$ sequential epochs $e = 1, \dots, E_{\max}$ on a stream $S = \{(\mathcal{A}_1, r_1), \dots, (\mathcal{A}_T, r_T)\}$ starting at $t_0^{\mathrm{ep}} = 0$. In epoch $e$, given the previous billboard transcript $B_{<e}$ (which determines the start index $t_{e-1} + 1$ and frozen policy parameters):
1. A stopping mechanism $\mathcal{M}_{\mathrm{trig}}$ runs on the suffix stream $S_{(t_{e-1}, T]}$ and outputs a stopping time $t_e \in \{t_{e-1}+1, \dots, T\} \cup \{\bot\}$ (with $t_e = \bot$ meaning no trigger before $T$, terminating the protocol) satisfying **pure $\varepsilon_1$-DP** for single-user changes in $S_{(t_{e-1}, T]}$, and such that for any $s \le T$, the event $\{t_e < s\}$ depends only on $S_{(t_{e-1}, s-1]}$ and internal randomness of $\mathcal{M}_{\mathrm{trig}}$.
2. If $t_e \ne \bot$, a release mechanism $\mathcal{M}_{\mathrm{stat}}$ runs with **fresh independent randomness** on the epoch slice $S_{(t_{e-1}, t_e]}$ and publishes $Y_e$; set $B_e \triangleq (t_e, Y_e)$ (or $B_e = \bot$ if $t_e = \bot$). Suppose $\mathcal{M}_{\mathrm{stat}}$ satisfies pure $\varepsilon_2$-DP (Mode A), or $(\varepsilon_2, \delta)$-DP (Mode B), or $\rho_2$-zCDP (Mode C) for single-user changes in $S_{(t_{e-1}, t_e]}$.

Then the **entire** $E_{\max}$-epoch transcript $\mathcal{B} = (B_1, \dots, B_{E_{\max}})$ satisfies, with **zero dependence on $E_{\max}$**:
- **Mode A:** pure $(\varepsilon_1 + \varepsilon_2)$-DP;
- **Mode B:** $(\varepsilon_1 + \varepsilon_2, \delta)$-DP;
- **Mode C:** $(\frac{1}{2}\varepsilon_1^2 + \rho_2)$-zCDP.

*Proof.* Fix any $t_0 \in [T]$ and any $t_0$-neighbouring sequences $S, S'$. For each $e \in \{1, \dots, E_{\max} + 1\}$ and every realizable prefix $b_{<e}$, let $F_e(b_{<e})$ (resp. $F'_e(b_{<e})$) denote the conditional distribution of the suffix $(B_e, \dots, B_{E_{\max}})$ given $B_{<e} = b_{<e}$ under $S$ (resp. $S'$). We prove by **backward induction** on $e = E_{\max} + 1, E_{\max}, \dots, 1$ that:
- if $t_{e-1} \ge t_0$ (or $t_{e-1} = \bot$), then $F_e(b_{<e}) = F'_e(b_{<e})$ identically;
- if $t_{e-1} < t_0$, then $(F_e(b_{<e}), F'_e(b_{<e}))$ satisfies the target privacy bound (Mode A, B, or C).

**Base case ($e = E_{\max} + 1$):** The suffix is empty, so $F_{E_{\max}+1} = F'_{E_{\max}+1}$.

**Inductive step ($e \le E_{\max}$):** Fix $b_{<e}$. If $t_{e-1} \ge t_0$ or $t_{e-1} = \bot$, then $S_{(t_{e-1}, T]} = S'_{(t_{e-1}, T]}$ identically, so $F_e(b_{<e}) = F'_e(b_{<e})$. Now suppose $t_{e-1} < t_0$. Partition the outcome space of $B_e$ into two disjoint measurable regions:
- **Region $A \triangleq \{t_e < t_0\}$:** On $A$, epoch $e$ halts strictly before $t_0$. Since both the event $\{t_e < t_0\}$ and the slice $S_{(t_{e-1}, t_e]}$ depend only on $S_{< t_0} = S'_{< t_0}$, the marginal densities of $B_e$ on $A$ are **identical**:
  $$p_S(b_e \mid b_{<e}) = p_{S'}(b_e \mid b_{<e}) \quad \forall b_e \in A, \qquad \text{and hence} \quad \Pr_S[A \mid b_{<e}] = \Pr_{S'}[A \mid b_{<e}] \triangleq p_A.$$
  Moreover, for every $b_e \in A$, we have $t_e < t_0$, so by the inductive hypothesis at $e + 1$, $(F_{e+1}(b_{\le e}), F'_{e+1}(b_{\le e}))$ satisfies the target privacy bound.
- **Region $B \triangleq \{t_e \ge t_0\} \cup \{t_e = \bot\}$:** First, $\Pr_S[B \mid b_{<e}] = 1 - p_A = \Pr_{S'}[B \mid b_{<e}] \triangleq p_B$. If $p_B = 0$, Region $B$ contributes zero mass. If $p_B > 0$, define the conditional distributions $q_S(\cdot) \triangleq p_S(\cdot \mid B, b_{<e})$ and $q_{S'}(\cdot) \triangleq p_{S'}(\cdot \mid B, b_{<e})$ of $B_e$ on Region $B$. Because $\mathcal{M}_{\mathrm{trig}}$ is **pure $\varepsilon_1$-DP** pointwise on all outcomes $t_e$ and $\Pr_S[B \mid b_{<e}] = \Pr_{S'}[B \mid b_{<e}] = p_B > 0$, dividing the pointwise inequality $p_S(t_e \mid b_{<e}) \le e^{\varepsilon_1} p_{S'}(t_e \mid b_{<e})$ by $p_B$ shows that $t_e \mid (B, b_{<e})$ is **still exact pure $\varepsilon_1$-DP** (and hence $\frac{1}{2}\varepsilon_1^2$-zCDP by Lemma 1.2). Conditioned on any $t_e \in B$, $\mathcal{M}_{\mathrm{stat}}$ uses fresh independent randomness on $S_{(t_{e-1}, t_e]}$ vs. $S'_{(t_{e-1}, t_e]}$ (which differ only at $t_0$), so $Y_e \mid (t_e, b_{<e})$ satisfies Mode A / B / C. For any measurable event $E_B \subseteq B$:
  - In **Mode B**:
    $$\Pr_{q_S}[(t_e, Y_e) \in E_B] = \sum_{\tau \in B} q_S(\tau) \Pr_S[Y_e \in E_{B,\tau} \mid \tau] \le \sum_{\tau \in B} q_S(\tau)\bigl(e^{\varepsilon_2} \Pr_{S'}[Y_e \in E_{B,\tau} \mid \tau] + \delta\bigr)$$
    $$\le e^{\varepsilon_2} \sum_{\tau \in B} e^{\varepsilon_1} q_{S'}(\tau) \Pr_{S'}[Y_e \in E_{B,\tau} \mid \tau] + \delta \sum_{\tau \in B} q_S(\tau) = e^{\varepsilon_1 + \varepsilon_2} \Pr_{q_{S'}}[(t_e, Y_e) \in E_B] + \delta.$$
  - Setting $\delta = 0$ gives **Mode A** (pure $(\varepsilon_1+\varepsilon_2)$-DP).
  - In **Mode C**, sequential composition of $\frac{1}{2}\varepsilon_1^2$-zCDP ($t_e \mid B$) with conditional $\rho_2$-zCDP ($Y_e \mid t_e$) gives $D_\alpha(q_S \| q_{S'}) \le \alpha(\frac{1}{2}\varepsilon_1^2 + \rho_2)$ for all $\alpha > 1$.
  - Finally, for every $b_e \in B$, we have $t_e \ge t_0$ (or $t_e = \bot$), so by the base/first case at $e+1$, $F_{e+1}(b_{\le e}) = F'_{e+1}(b_{\le e})$ identically! Thus $(B_e, B_{>e}) \mid (B, b_{<e})$ is a post-processing of $B_e \mid (B, b_{<e})$ and retains the exact same Mode A / B / C guarantee.

**Combining Regions $A$ and $B$:** Since $F_e(b_{<e}) = p_A \mu_A + p_B \mu_B$ and $F'_e(b_{<e}) = p_A \mu'_A + p_B \mu'_B$ are mixtures with the **same** weights $(p_A, p_B)$ where $p_A + p_B = 1$, and both pairs $(\mu_A, \mu'_A)$ and $(\mu_B, \mu'_B)$ satisfy the target bound:
- In **Mode B** (and **Mode A** with $\delta = 0$), for any event $E$:
  $$\Pr_{F_e}[E] = p_A \mu_A(E) + p_B \mu_B(E) \le p_A\bigl(e^{\varepsilon_1+\varepsilon_2}\mu'_A(E) + \delta\bigr) + p_B\bigl(e^{\varepsilon_1+\varepsilon_2}\mu'_B(E) + \delta\bigr) = e^{\varepsilon_1+\varepsilon_2}\Pr_{F'_e}[E] + \delta.$$
- In **Mode C**, since $\mu_A, \mu'_A$ are supported on $A \times \mathcal{Y}$ and $\mu_B, \mu'_B$ are supported on the **disjoint** set $B \times \mathcal{Y}$, for every $\alpha > 1$:
  $$\int \Bigl(\frac{dF_e}{dF'_e}\Bigr)^\alpha dF'_e = p_A \int \Bigl(\frac{d\mu_A}{d\mu'_A}\Bigr)^\alpha d\mu'_A + p_B \int \Bigl(\frac{d\mu_B}{d\mu'_B}\Bigr)^\alpha d\mu'_B \le (p_A + p_B) \exp\bigl(\alpha(\alpha - 1)(\tfrac{1}{2}\varepsilon_1^2 + \rho_2)\bigr),$$
  so $D_\alpha(F_e \| F'_e) \le \alpha(\frac{1}{2}\varepsilon_1^2 + \rho_2)$.

At $e = 1$, $t_0^{\mathrm{ep}} = 0 < t_0$ for every $t_0 \in [T]$, completing the induction. $\square$

### Lemma 2.5 (Bucketed Matrix and Vector Sensitivities and Explicit Concentration Bounds)
Inside a single epoch $e$ with frozen billboard $(W_{e-1}, \hat{\theta}_{e-1})$, each round $s \in (t_{e-1}, t_e]$ is assigned to at most one bucket $k(s) \in \{0, 1, \dots, L\}$ with whitened feature $x_s \in \mathbb{R}^d$ satisfying $\|x_s\|_2 \le 1$ and clipped residual $\bar{r}_s \in [-R_{k(s)}, R_{k(s)}]$ ($R_k > 0$). Let $G_{e,k} = \sum_{s \in B_{e,k}} x_s x_s^\top$ and $g_{e,k} = \sum_{s \in B_{e,k}} x_s \bar{r}_s$, and let $N_{\mathrm{slots}} \triangleq E_{\max}(L + 1)$ and $\delta_{\mathrm{fail}} \in (0, 1/4]$.

1. **Gaussian Mechanism ($\rho$-zCDP, budget $\rho_2 = \rho_3 = \rho/3$):**
   - Represent each symmetric $G_{e,k}$ by its $\frac{d(d+1)}{2}$-dimensional vectorization $\mathrm{svec}(G_{e,k})$ with diagonal entries $(G_{e,k})_{ii}$ and scaled strictly upper-triangular entries $\sqrt{2}(G_{e,k})_{ij}$ ($i < j$). For any $x$ with $\|x\|_2 \le 1$, $\|\mathrm{svec}(xx^\top)\|_2^2 = \sum_i x_i^4 + 2\sum_{i<j} x_i^2 x_j^2 = \|x\|_2^4 \le 1$. Changing one user $t_0$ either alters two distinct buckets (contributing $\|x_{t_0}\|_2^4 + \|x'_{t_0}\|_2^4 \le 2$) or replaces $x_{t_0}x_{t_0}^\top$ by $x'_{t_0}(x'_{t_0})^\top$ in the **same** bucket (contributing $\|x_{t_0}x_{t_0}^\top - x'_{t_0}(x'_{t_0})^\top\|_F^2 = \|x_{t_0}\|_2^4 + \|x'_{t_0}\|_2^4 - 2\langle x_{t_0}, x'_{t_0}\rangle^2 \le 2$ since $\langle x_{t_0}, x'_{t_0}\rangle^2 \ge 0$), so in **both** cases the joint $\ell_2$-sensitivity of $(\mathrm{svec}(G_{e,0}), \dots, \mathrm{svec}(G_{e,L}))$ is at most $\Delta_{2,G} = \sqrt{2}$. Adding independent $N_{e,k} = \frac{1}{2}(Z_{e,k} + Z_{e,k}^\top)$ with $Z_{e,k,ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_G^2)$ yields independent $\mathcal{N}(0, \sigma_G^2)$ entries in $\mathrm{svec}(N_{e,k})$, hence $\sigma_G^2 = \frac{\Delta_{2,G}^2}{2\rho_2} = \frac{3}{\rho}$ achieves **exact $\rho/3$-zCDP**. By Davidson and Szarek (2001, Thm. II.13), $\Pr[\|N_{e,k}\|_{\mathrm{op}} > \sigma_G(2\sqrt{d} + u)] \le \Pr[\|Z_{e,k}\|_{\mathrm{op}} > \sigma_G(2\sqrt{d} + u)] \le e^{-u^2/2}$ for all $u > 0$. A union bound over all $N_{\mathrm{slots}}$ pairs $(e, k)$ gives, with probability $\ge 1 - \delta_{\mathrm{fail}}/8$,
     $$\max_{e, k} \|N_{e,k}\|_{\mathrm{op}} \le \Lambda_{\mathrm{priv}}^{\mathrm{G}} \triangleq \sqrt{\frac{3}{\rho}}\left(2\sqrt{d} + \sqrt{2\ln\!\left(\frac{8 N_{\mathrm{slots}}}{\delta_{\mathrm{fail}}}\right)}\right).$$
   - For the normalized score tuple $(g_{e,0}/R_0, \dots, g_{e,L}/R_L)$, each user contributes a vector $v = x_s(\bar{r}_s/R_k)$ with $\|v\|_2 \le 1$. Changing one user $t_0$ either modifies two distinct buckets (squared $\ell_2$-change $\|v\|_2^2 + \|v'\|_2^2 \le 2$) or replaces $v$ by $v'$ in the **same** bucket (giving $\|v - v'\|_2 \le \|v\|_2 + \|v'\|_2 \le 2$, attained at $v' = -v$ with $\|v\|_2 = 1$). Hence the exact worst-case joint $\ell_2$-sensitivity is $\Delta_{2,g} = 2$. Adding independent $\xi_{e,k} \sim \mathcal{N}(0, \sigma_g^2 R_k^2 I_d)$ with $\sigma_g^2 = \frac{\Delta_{2,g}^2}{2\rho_3} = \frac{6}{\rho}$ achieves **exact $\rho/3$-zCDP**. By Laurent and Massart (2000, Lemma 1), for $\chi^2_d$, $\Pr[\|\xi_{e,k}\|_2 > \sigma_g R_k(\sqrt{d} + \sqrt{2u})] \le e^{-u}$. A union bound over $N_{\mathrm{slots}}$ pairs gives, with probability $\ge 1 - \delta_{\mathrm{fail}}/8$,
     $$\forall (e, k), \quad \|\xi_{e,k}\|_2 \le \Xi_{\mathrm{priv}}^{\mathrm{G}}(k) \triangleq R_k \Xi_0^{\mathrm{G}}, \qquad \Xi_0^{\mathrm{G}} \triangleq \sqrt{\frac{6}{\rho}}\left(\sqrt{d} + \sqrt{2\ln\!\left(\frac{8 N_{\mathrm{slots}}}{\delta_{\mathrm{fail}}}\right)}\right).$$

2. **Laplace Mechanism (Pure $\varepsilon$-DP, budget $\varepsilon_2 = \varepsilon_3 = \varepsilon/3$):**
   - For any $x \in \mathbb{R}^d$ with $\|x\|_2 \le 1$, the $\ell_1$-norm of the upper triangle $\{x_i^2 : i \in [d]\} \cup \{x_i x_j : i < j\}$ satisfies
     $$\sum_{i=1}^d x_i^2 + \sum_{1 \le i < j \le d} |x_i x_j| = \frac{1}{2}\Bigl(\sum_{i=1}^d |x_i|\Bigr)^2 + \frac{1}{2}\sum_{i=1}^d x_i^2 \le \frac{d + 1}{2}\|x\|_2^2 \le \frac{d + 1}{2}.$$
     Changing one user alters at most two buckets, so the joint upper-triangular $\ell_1$-sensitivity across all $L+1$ buckets is at most $\Delta_{1,G} = d + 1$. Adding independent $\mathrm{Lap}(b_G)$ with $b_G = \frac{3(d+1)}{\varepsilon}$ to each upper-triangular entry $(i \le j)$ and symmetrizing $N_{e,k,ji} = N_{e,k,ij}$ achieves **exact pure $\varepsilon/3$-DP**. For any fixed row $i$, $\sum_{j=1}^d |N_{e,k,ij}| / b_G = \sum_{j=1}^d E_j$ where $E_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(1)$. By Markov on $e^{\frac{1}{2}\sum_j E_j}$ ($\mathbb{E}[e^{E_j/2}] = 2$), $\Pr[\sum_{j=1}^d E_j > t] \le 2^d e^{-t/2}$. By Gershgorin's circle theorem, $\|N_{e,k}\|_{\mathrm{op}} \le \max_{i \in [d]} \sum_{j=1}^d |N_{e,k,ij}|$. Union-bounding over $d N_{\mathrm{slots}}$ rows gives, with probability $\ge 1 - \delta_{\mathrm{fail}}/8$,
     $$\max_{e, k} \|N_{e,k}\|_{\mathrm{op}} \le \Lambda_{\mathrm{priv}}^{\mathrm{L}} \triangleq \frac{3(d+1)}{\varepsilon}\left(2 d \ln 2 + 2\ln\!\left(\frac{8 d N_{\mathrm{slots}}}{\delta_{\mathrm{fail}}}\right)\right).$$
   - For the normalized vectors $g_{e,k}/R_k$, each user contributes $\|x_s \bar{r}_s / R_k\|_1 \le \|x_s\|_1 \le \sqrt{d}\|x_s\|_2 \le \sqrt{d}$, so joint $\ell_1$-sensitivity across two buckets is $\Delta_{1,g} = 2\sqrt{d}$. Adding independent $\mathrm{Lap}(b_g R_k)$ entries with $b_g = \frac{6\sqrt{d}}{\varepsilon}$ achieves **exact pure $\varepsilon/3$-DP**. Using $\|\xi_{e,k}\|_2 \le \|\xi_{e,k}\|_1$ and the same $\mathrm{Gamma}(d, 1)$ Chernoff bound across $N_{\mathrm{slots}}$ slots gives, with probability $\ge 1 - \delta_{\mathrm{fail}}/8$,
     $$\forall (e, k), \quad \|\xi_{e,k}\|_2 \le \Xi_{\mathrm{priv}}^{\mathrm{L}}(k) \triangleq R_k \Xi_0^{\mathrm{L}}, \qquad \Xi_0^{\mathrm{L}} \triangleq \frac{6\sqrt{d}}{\varepsilon}\left(2 d \ln 2 + 2\ln\!\left(\frac{8 N_{\mathrm{slots}}}{\delta_{\mathrm{fail}}}\right)\right).$$

---

## 3. Theorem 1: `PMS-AdaC-OFUL` Achieves JDP for Free Under Fully Adaptive Adversarial Contexts

### Algorithm 1: Preconditioned Multi-Scale AdaC-OFUL (`PMS-AdaC-OFUL`)

**Inputs:** $d \ge 1$, $T \ge 2$, $S \ge 1$, $\sigma > 0$, failure probability $\delta_{\mathrm{fail}} \in (0, 1/4]$, and privacy specification:
- **Mode (a) ($\rho$-zCDP-JDP, $\rho > 0$):** set $\varepsilon_1 = \sqrt{2\rho/3}$, $(\Lambda_{\mathrm{priv}}, \Xi_0) = (\Lambda_{\mathrm{priv}}^{\mathrm{G}}, \Xi_0^{\mathrm{G}})$.
- **Mode (b) ($(\varepsilon, \delta)$-JDP, $\varepsilon > 0, \delta \in (0, 1)$):** run Mode (a) with $\rho = \rho(\varepsilon, \delta) = (\sqrt{\ln(1/\delta)+\varepsilon} - \sqrt{\ln(1/\delta)})^2$.
- **Mode (c) (Pure $\varepsilon$-JDP, $\varepsilon > 0$):** set $\varepsilon_1 = \varepsilon/3$, $(\Lambda_{\mathrm{priv}}, \Xi_0) = (\Lambda_{\mathrm{priv}}^{\mathrm{L}}, \Xi_0^{\mathrm{L}})$.

**Public Derived Constants (data-independent):**
1. $E_{\max} \triangleq \lceil d \log_2(2 + 2T/d) \rceil + 1$.
2. $\beta_0 \triangleq \sigma \sqrt{d \ln(1 + T/d) + 2\ln(8/\delta_{\mathrm{fail}})} + S$, and $\beta \triangleq 2\beta_0$.
3. $L \triangleq \lceil \log_2(2\beta T) \rceil$, $N_{\mathrm{slots}} \triangleq E_{\max}(L + 1)$.
4. $R_{\mathrm{noise}} \triangleq \sigma \sqrt{2\ln(16T / \delta_{\mathrm{fail}})}$ (or $B_\eta$ if $|\eta_t| \le B_\eta$ deterministically), $R_k \triangleq \beta 2^{-k} + R_{\mathrm{noise}}$, and $\Xi_{\mathrm{priv}}(k) \triangleq R_k \Xi_0$ for $k = 0, \dots, L$.
5. $\tau_{\mathrm{SVT}} \triangleq \frac{6}{\varepsilon_1} \ln\bigl(\frac{16 N_{\mathrm{slots}} T}{\delta_{\mathrm{fail}}}\bigr)$.
6. For each bucket $k \in \{0, 1, \dots, L\}$:
   $$\lambda_k \triangleq \max\!\left(2\Lambda_{\mathrm{priv}},\; \frac{2^{k+1}\Xi_{\mathrm{priv}}(k)}{\beta}\right), \qquad \omega_k \triangleq \min\!\left(1,\; \frac{2^{2k}}{24 N_{\mathrm{slots}} \lambda_k},\; \frac{\beta^2 \lambda_k}{32 N_{\mathrm{slots}} \Xi_{\mathrm{priv}}(k)^2}\right) \in (0, 1],$$
   $$M_k \triangleq \left\lceil \frac{4}{\omega_k} 2^{2k} \right\rceil + \lceil \tau_{\mathrm{SVT}} \rceil.$$

**Execution:**
- Initialize $e \leftarrow 1$, $W_0 \leftarrow I_d$, $U_0 \leftarrow 0_d$, $\hat{\theta}_0 \leftarrow 0_d$. Draw $\rho_1 \sim \mathrm{Lap}(2/\varepsilon_1)$ and set $m_{1,k} \leftarrow 0$, $G_{1,k} \leftarrow 0_{d\times d}$, $g_{1,k} \leftarrow 0_d$ for all $k \in \{0, \dots, L\}$.
- For $t = 1, \dots, T$:
  1. Observe $\mathcal{A}_t \subset B_2^d(1)$ and select
     $$a_t \in \arg\max_{a \in \mathcal{A}_t} \Bigl(\langle \hat{\theta}_{e-1}, a \rangle + \beta \|a\|_{W_{e-1}^{-1}}\Bigr).$$
  2. Play $a_t$ and observe $r_t$.
  3. If $e \le E_{\max}$:
     - Compute $w_t \triangleq \|a_t\|_{W_{e-1}^{-1}} \in [0, 1]$.
     - If $w_t > 2^{-L-1}$, let $k(t) \in \{0, \dots, L\}$ be the unique index with $w_t \in (2^{-k(t)-1}, 2^{-k(t)}]$ (mapping $w_t = 1$ to $k(t) = 0$). Set $x_t \triangleq 2^{k(t)} W_{e-1}^{-1/2} a_t$ (so $\|x_t\|_2 \in (1/2, 1]$) and $\bar{r}_t \triangleq \mathrm{clip}_{[-R_{k(t)}, R_{k(t)}]}(r_t - \langle \hat{\theta}_{e-1}, a_t \rangle)$, and increment $m_{e,k(t)} \leftarrow m_{e,k(t)} + 1$, $G_{e,k(t)} \leftarrow G_{e,k(t)} + x_t x_t^\top$, $g_{e,k(t)} \leftarrow g_{e,k(t)} + x_t \bar{r}_t$.
     - For $k = 0, 1, \dots, L$ in order: draw fresh $\nu_{e,t,k} \sim \mathrm{Lap}(4/\varepsilon_1)$; if $(m_{e,k} - M_k) + \nu_{e,t,k} \ge \rho_e$, set $k_e \leftarrow k$, $t_e \leftarrow t$, and **trigger epoch end**:
       - For every $k \in \{0, \dots, L\}$, draw independent noise $(N_{e,k}, \xi_{e,k})$ per Lemma 2.5, set $\tilde{G}_{e,k} \triangleq G_{e,k} + N_{e,k}$, $\tilde{g}_{e,k} \triangleq g_{e,k} + \xi_{e,k}$, and apply the unconditional PSD projection $\bar{G}_{e,k} \triangleq \mathrm{Proj}_{\succeq \frac{1}{2}\lambda_k I_d}(\tilde{G}_{e,k} + \lambda_k I_d)$ (replacing any eigenvalue below $\frac{1}{2}\lambda_k$ by $\frac{1}{2}\lambda_k$).
       - Back-transform and update the billboard:
         $$\widehat{V}_{e,k} \triangleq 2^{-2k} W_{e-1}^{1/2} \bar{G}_{e,k} W_{e-1}^{1/2}, \qquad \widehat{u}_{e,k} \triangleq \widehat{V}_{e,k} \hat{\theta}_{e-1} + 2^{-k} W_{e-1}^{1/2} \tilde{g}_{e,k},$$
         $$W_e \triangleq W_{e-1} + \sum_{k=0}^L \omega_k \widehat{V}_{e,k}, \qquad U_e \triangleq U_{e-1} + \sum_{k=0}^L \omega_k \widehat{u}_{e,k}, \qquad \hat{\theta}_e \triangleq W_e^{-1} U_e.$$
       - Increment $e \leftarrow e + 1$; if $e \le E_{\max}$, draw fresh $\rho_e \sim \mathrm{Lap}(2/\varepsilon_1)$ and reset accumulators to zero. Break out of the $k$-loop.

### Theorem 1 (JDP for Free Under Adaptive Regret & Fixed-Stream JDP Privacy)
For all $d \ge 1$, $T \ge 2$, $S \ge 1$, $\sigma > 0$, and $\delta_{\mathrm{fail}} \in (0, 1/4]$:
1. **(Unconditional Privacy for Fixed Neighboring Streams, Definition 1.1):** Over all pairs of $t$-neighbouring fixed context-reward streams $S, S'$ with $\mathcal{A}_s \subset B_2^d(1)$, `PMS-AdaC-OFUL` satisfies exact $\rho$-zCDP-JDP in Mode (a), exact $(\varepsilon, \delta)$-JDP in Mode (b), and exact pure $\varepsilon$-JDP ($\delta = 0$) in Mode (c).
2. **(High-Probability Regret Against Fully Adaptive Contexts):** Against any fully adaptive adversarial context sequence $\mathcal{A}_1, \dots, \mathcal{A}_T \subset B_2^d(1)$ under the enlarged-filtration $\sigma$-subgaussian noise model of §1, with probability at least $1 - \delta_{\mathrm{fail}}$, the realized cumulative regret satisfies
   $$\sum_{t=1}^T \max_{a \in \mathcal{A}_t} \langle \theta^\star, a - a_t \rangle \le 1 + 4\beta\sqrt{N_{\mathrm{slots}} T} + 768 \beta E_{\max} N_{\mathrm{slots}} \Lambda_{\mathrm{priv}} + 384 E_{\max} N_{\mathrm{slots}}\bigl(2\beta + (L+1) R_{\mathrm{noise}}\bigr)\Xi_0 + 4\beta E_{\max}(2\tau_{\mathrm{SVT}} + 4).$$
3. **(Expected Regret — JDP for Free):** Setting $\delta_{\mathrm{fail}} = \min(\frac{1}{4}, \frac{1}{2ST})$ adds at most $2ST \delta_{\mathrm{fail}} \le 1$ to expected regret. For fixed scale parameters $(S, \sigma)$ (note that the exact non-asymptotic bound in Part 2 displays the explicit polynomial dependence on $(S, \sigma)$, which cannot be reduced to $\log S$ since already at $T = 2$ with $\mathcal{A}_1 = \{-1, +1\}$ the first-round worst-case regret is at least $S$):
   - **Mode (a) ($\rho$-zCDP-JDP):**
     $$R_T = O\!\left(d\sqrt{T}\log^{3/2} T + \frac{d^3 \log^{7/2} T + d^{5/2} \log^{9/2} T + d^2 \log^5 T}{\sqrt{\rho}}\right);$$
   - **Mode (b) ($(\varepsilon, \delta)$-JDP, all $\varepsilon > 0, \delta \in (0, 1)$):**
     $$R_T = O\!\left(d\sqrt{T}\log^{3/2} T + \frac{\sqrt{\log(1/\delta) + \varepsilon}}{\varepsilon}\Bigl(d^3 \log^{7/2} T + d^{5/2} \log^{9/2} T + d^2 \log^5 T\Bigr)\right);$$
   - **Mode (c) (Pure $\varepsilon$-JDP, $\delta = 0$):**
     $$R_T = O\!\left(d\sqrt{T}\log^{3/2} T + \frac{d^{9/2} \log^{7/2} T + d^{7/2} \log^{9/2} T + d^{5/2} \log^{11/2} T}{\varepsilon}\right).$$

*Proof.*

**Step 1: Unconditional Privacy (Fixed Neighboring Streams).**
Fix any $t_0 \in [T]$ and any pair of $t_0$-neighbouring fixed context-reward streams $S, S'$. In every epoch $e \le E_{\max}$, the frozen billboard $(W_{e-1}, \hat{\theta}_{e-1})$ satisfies $W_{e-1} \succeq I_d$ unconditionally (because $\bar{G}_{j,k} \succeq \frac{1}{2}\lambda_k I_d \succ 0$ for all $j < e$). Hence every bucketed vector satisfies $\|x_s\|_2 \le 1$ and $|\bar{r}_s| \le R_{k(s)}$ unconditionally for all worst-case inputs. Changing user $t_0$'s entry $(\mathcal{A}_{t_0}, r_{t_0})$ inside epoch $e$ alters $a_{t_0}$ only (because all other rounds $s \ne t_0$ in the fixed stream have identical $(\mathcal{A}_s, r_s)$ and choose $a_s$ deterministically from $\mathcal{A}_s$ and the frozen billboard $(W_{e-1}, \hat{\theta}_{e-1})$). Thus each query $q_{e,t,k} = m_{e,k}(t) - M_k$ has sensitivity at most $1$, so by Lemma 2.3 the stopping output $(t_e, k_e)$ is pure $\varepsilon_1$-DP (hence $\frac{1}{2}\varepsilon_1^2$-zCDP in Mode (a), where $\frac{1}{2}\varepsilon_1^2 = \rho/3$). Conditioned on $(t_e, k_e)$, Lemma 2.5 gives exact $(\rho/3 + \rho/3) = \frac{2}{3}\rho$-zCDP in Mode (a) and exact $(\varepsilon/3 + \varepsilon/3) = \frac{2}{3}\varepsilon$-DP in Mode (c) for releasing $\{(\tilde{G}_{e,k}, \tilde{g}_{e,k})\}_{k=0}^L$. By Lemma 2.4 (Adaptive Parallel Composition across $e = 1, \dots, E_{\max}$), the full billboard transcript $\mathcal{B}$ satisfies exact $\rho$-zCDP in Mode (a) and exact pure $\varepsilon$-DP in Mode (c); Mode (b) follows from Mode (a) by Lemma 1.2. Finally, $a_t$ depends only on $(W_{e-1}, \hat{\theta}_{e-1})$ and $\mathcal{A}_t$, so Lemma 1.3 (Billboard Lemma) establishes exact JDP in all three modes.

**Step 2: Good Event $\mathcal{G}$ (Under Enlarged-Filtration Subgaussian Noise).**
By §1, $\eta_s$ is conditionally $\sigma$-subgaussian given the enlarged filtration $\widetilde{\mathcal{F}}_{s-1} = \sigma(\mathcal{H}_{s-1}, \mathcal{A}_s, a_s, \mathcal{R}_{s-1})$. Crucially, at round $s$, the active epoch $e(s)$, whether $s$ is bucketed ($w_s > 2^{-L-1}$), its bucket index $k(s)$, and its weight $\omega_{k(s)}$ are all determined **before** $r_s$ (and hence $\eta_s$) is revealed—so $\tilde{a}_s \triangleq \mathbf{1}\{e(s) \le E_{\max},\, w_s > 2^{-L-1}\} \omega_{k(s)} a_s$ is **$\widetilde{\mathcal{F}}_{s-1}$-measurable** even against a fully adaptive adversary! Let $V_t^{\mathrm{mart}} \triangleq I_d + \sum_{s=1}^t \tilde{a}_s \tilde{a}_s^\top$ and $M_t \triangleq \sum_{s=1}^t \tilde{a}_s \eta_s$. Since $\|\tilde{a}_s\|_2 \le 1$, $\mathrm{tr}(V_t^{\mathrm{mart}}) \le d + T$, so AM-GM gives $\det(V_t^{\mathrm{mart}}) \le (1 + T/d)^d$. Consider the intersection $\mathcal{G} = \mathcal{G}_1 \cap \mathcal{G}_2 \cap \mathcal{G}_3 \cap \mathcal{G}_4 \cap \mathcal{G}_5$:
- $\mathcal{G}_1$: For all $t \in [T]$, $\|M_t\|_{(V_t^{\mathrm{mart}})^{-1}} \le \sigma \sqrt{d\ln(1 + T/d) + 2\ln(8/\delta_{\mathrm{fail}})}$. By Abbasi-Yadkori, Pál, and Szepesvári (2011, Theorem 1), $\Pr[\mathcal{G}_1^c] \le \delta_{\mathrm{fail}}/8$.
- $\mathcal{G}_2$: For all $t \in [T]$, $|\eta_t| \le R_{\mathrm{noise}} = \sigma\sqrt{2\ln(16T/\delta_{\mathrm{fail}})}$. By two-sided $\sigma$-subgaussian tails and a union bound over $T$ rounds, $\Pr[\mathcal{G}_2^c] \le T \cdot 2 e^{-R_{\mathrm{noise}}^2/(2\sigma^2)} = \delta_{\mathrm{fail}}/8$.
- $\mathcal{G}_3$: Across all $E_{\max}$ epochs, $|\rho_e| + \max_{t, k} |\nu_{e,t,k}| \le \tau_{\mathrm{SVT}}$. By Lemma 2.3(2) with $Q = (L+1)T$ and a union bound over $E_{\max}$ epochs ($\gamma = \delta_{\mathrm{fail}}/(8 E_{\max})$), $\Pr[\mathcal{G}_3^c] \le \delta_{\mathrm{fail}}/8$.
- $\mathcal{G}_4$: $\max_{e,k} \|N_{e,k}\|_{\mathrm{op}} \le \Lambda_{\mathrm{priv}}$. By Lemma 2.5, $\Pr[\mathcal{G}_4^c] \le \delta_{\mathrm{fail}}/8$.
- $\mathcal{G}_5$: For all $(e,k)$, $\|\xi_{e,k}\|_2 \le \Xi_{\mathrm{priv}}(k)$. By Lemma 2.5, $\Pr[\mathcal{G}_5^c] \le \delta_{\mathrm{fail}}/8$.

Thus $\Pr[\mathcal{G}] \ge 1 - \frac{5}{8}\delta_{\mathrm{fail}} > 1 - \delta_{\mathrm{fail}}$. All remaining steps hold deterministically on $\mathcal{G}$.

**Step 3: Confidence-Ellipsoid Invariant by Induction on Epoch $e$.**
We prove by induction on $e \in \{0, 1, \dots, E\}$ (where $E \le E_{\max}$ is the number of completed epochs) that $\|\hat{\theta}_e - \theta^\star\|_{W_e} \le \beta$.
- **Base case ($e = 0$):** $\|\hat{\theta}_0 - \theta^\star\|_{W_0} = \|\theta^\star\|_2 \le S \le \beta_0 < \beta$.
- **Inductive step ($1 \le e \le E$):** Assume $\|\hat{\theta}_{j-1} - \theta^\star\|_{W_{j-1}} \le \beta$ for all $1 \le j \le e$.
  First, for every round $s$ in epoch $j \le e$ assigned to bucket $k$,
  $$|r_s - \langle \hat{\theta}_{j-1}, a_s \rangle| \le |\langle \theta^\star - \hat{\theta}_{j-1}, a_s \rangle| + |\eta_s| \le \|\theta^\star - \hat{\theta}_{j-1}\|_{W_{j-1}} \|a_s\|_{W_{j-1}^{-1}} + R_{\mathrm{noise}} \le \beta 2^{-k} + R_{\mathrm{noise}} = R_k,$$
  so the clipping in $\bar{r}_s$ is **inactive**: $\bar{r}_s = r_s - \langle \hat{\theta}_{j-1}, a_s \rangle$ identically!
  Second, since $\lambda_k \ge 2\Lambda_{\mathrm{priv}}$ and $\|N_{j,k}\|_{\mathrm{op}} \le \Lambda_{\mathrm{priv}} \le \frac{1}{2}\lambda_k$, we have
  $$\frac{1}{2}\lambda_k I_d \preceq N_{j,k} + \lambda_k I_d \preceq \frac{3}{2}\lambda_k I_d,$$
  so $\tilde{G}_{j,k} + \lambda_k I_d = G_{j,k} + (N_{j,k} + \lambda_k I_d) \succeq \frac{1}{2}\lambda_k I_d$ and the PSD projection is the **identity**: $\bar{G}_{j,k} = G_{j,k} + N_{j,k} + \lambda_k I_d$.
  Writing $V_{j,k}^{\mathrm{true}} \triangleq \sum_{s \in B_{j,k}} a_s a_s^\top = 2^{-2k} W_{j-1}^{1/2} G_{j,k} W_{j-1}^{1/2}$, $u_{j,k}^{\mathrm{true}} \triangleq \sum_{s \in B_{j,k}} a_s r_s$, $E_{j,k} \triangleq 2^{-2k} W_{j-1}^{1/2}(N_{j,k} + \lambda_k I_d) W_{j-1}^{1/2}$, and $\zeta_{j,k} \triangleq 2^{-k} W_{j-1}^{1/2}\xi_{j,k}$, we obtain the exact identities:
  $$\widehat{V}_{j,k} = V_{j,k}^{\mathrm{true}} + E_{j,k}, \qquad \frac{1}{2}\lambda_k 2^{-2k} W_{j-1} \preceq E_{j,k} \preceq \frac{3}{2}\lambda_k 2^{-2k} W_{j-1},$$
  $$\widehat{u}_{j,k} = (V_{j,k}^{\mathrm{true}} + E_{j,k})\hat{\theta}_{j-1} + \sum_{s \in B_{j,k}} a_s (r_s - \langle \hat{\theta}_{j-1}, a_s \rangle) + \zeta_{j,k} = u_{j,k}^{\mathrm{true}} + E_{j,k}\hat{\theta}_{j-1} + \zeta_{j,k}.$$
  Summing over $j = 1, \dots, e$ and $k = 0, \dots, L$ and using $u_{j,k}^{\mathrm{true}} - V_{j,k}^{\mathrm{true}}\theta^\star = \sum_{s \in B_{j,k}} a_s \eta_s$:
  $$W_e(\hat{\theta}_e - \theta^\star) = U_e - W_e\theta^\star = \underbrace{\sum_{j=1}^e \sum_{k=0}^L \sum_{s \in B_{j,k}} (\omega_k a_s)\eta_s}_{M_{t_e}} - I_d\theta^\star + \sum_{j=1}^e \sum_{k=0}^L \omega_k \zeta_{j,k} + \sum_{j=1}^e \sum_{k=0}^L \omega_k E_{j,k}(\hat{\theta}_{j-1} - \theta^\star).$$
  We bound the $W_e^{-1}$-norm of each of the four pieces:
  1. **Martingale + prior:** Since $\omega_k \in (0, 1]$, $\omega_k^2 a_s a_s^\top \preceq \omega_k a_s a_s^\top$, hence $W_e \succeq I_d + \sum_{j=1}^e \sum_{k=0}^L \omega_k V_{j,k}^{\mathrm{true}} \succeq V_{t_e}^{\mathrm{mart}}$. On $\mathcal{G}_1$, $\|M_{t_e}\|_{W_e^{-1}} + \|I_d \theta^\star\|_{W_e^{-1}} \le \|M_{t_e}\|_{(V_{t_e}^{\mathrm{mart}})^{-1}} + \|\theta^\star\|_2 \le \beta_0 = \frac{1}{2}\beta$.
  2. **Privacy vector noise:** Since $W_e \succeq \sum_{j=1}^e \sum_{k=0}^L \omega_k E_{j,k}$ and $E_{j,k}^{-1} \preceq \frac{2}{\lambda_k} 2^{2k} W_{j-1}^{-1}$, Lemma 2.1 (Kiefer's inequality) with $A_{j,k} = \omega_k E_{j,k}$ and $z_{j,k} = \omega_k \zeta_{j,k}$ yields
     $$\Bigl\|\sum_{j=1}^e \sum_{k=0}^L \omega_k \zeta_{j,k}\Bigr\|_{W_e^{-1}}^2 \le \sum_{j=1}^e \sum_{k=0}^L \omega_k \zeta_{j,k}^\top E_{j,k}^{-1} \zeta_{j,k} \le \sum_{j=1}^e \sum_{k=0}^L \omega_k \frac{2\|\xi_{j,k}\|_2^2}{\lambda_k} \le \sum_{j=1}^e \sum_{k=0}^L \frac{\beta^2}{16 N_{\mathrm{slots}}} \le \frac{\beta^2}{16},$$
     because $\omega_k \le \frac{\beta^2 \lambda_k}{32 N_{\mathrm{slots}} \Xi_{\mathrm{priv}}(k)^2}$ and $e(L+1) \le N_{\mathrm{slots}}$. Taking square roots gives $\le \frac{1}{4}\beta$.
  3. **Centered Gram-matrix bias:** Applying Lemma 2.1 with $A_{j,k} = \omega_k E_{j,k}$ and $z_{j,k} = \omega_k E_{j,k}(\hat{\theta}_{j-1} - \theta^\star)$ and using the induction hypothesis $\|\hat{\theta}_{j-1} - \theta^\star\|_{W_{j-1}}^2 \le \beta^2$ yields
     $$\Bigl\|\sum_{j=1}^e \sum_{k=0}^L \omega_k E_{j,k}(\hat{\theta}_{j-1} - \theta^\star)\Bigr\|_{W_e^{-1}}^2 \le \sum_{j=1}^e \sum_{k=0}^L \omega_k (\hat{\theta}_{j-1} - \theta^\star)^\top E_{j,k} (\hat{\theta}_{j-1} - \theta^\star)$$
     $$\le \sum_{j=1}^e \sum_{k=0}^L \omega_k \frac{3}{2}\lambda_k 2^{-2k} \|\hat{\theta}_{j-1} - \theta^\star\|_{W_{j-1}}^2 \le \sum_{j=1}^e \sum_{k=0}^L \frac{1}{16 N_{\mathrm{slots}}}\beta^2 \le \frac{\beta^2}{16},$$
     because $\omega_k \le \frac{2^{2k}}{24 N_{\mathrm{slots}} \lambda_k}$. Taking square roots gives $\le \frac{1}{4}\beta$.

  By the triangle inequality, $\|\hat{\theta}_e - \theta^\star\|_{W_e} \le \frac{1}{2}\beta + \frac{1}{4}\beta + \frac{1}{4}\beta = \beta$, closing the induction.

**Step 4: Proof that $E < E_{\max}$ on $\mathcal{G}$ (Algorithm Never Exhausts Epochs).**
For each completed epoch $j \in \{1, \dots, E\}$, let $k_j$ be the triggering bucket. On $\mathcal{G}_3$, triggering implies $m_{j, k_j} \ge M_{k_j} - \tau_{\mathrm{SVT}} \ge \frac{4}{\omega_{k_j}} 2^{2k_j}$. Since every vector $x_s \in B_{j, k_j}$ satisfies $\|x_s\|_2^2 > 1/4$, we have $\mathrm{tr}(G_{j, k_j}) > m_{j, k_j}/4 \ge \frac{2^{2k_j}}{\omega_{k_j}}$. Since $W_j \succeq W_{j-1} + \omega_{k_j} V_{j, k_j}^{\mathrm{true}} = W_{j-1}^{1/2}(I_d + \omega_{k_j} 2^{-2k_j} G_{j, k_j}) W_{j-1}^{1/2}$, Lemma 2.2 gives
$$\frac{\det(W_j)}{\det(W_{j-1})} \ge \det\bigl(I_d + \omega_{k_j} 2^{-2k_j} G_{j, k_j}\bigr) \ge 1 + \omega_{k_j} 2^{-2k_j} \mathrm{tr}(G_{j, k_j}) > 2.$$
Conversely, since $\omega_k E_{j,k} \preceq \omega_k \frac{3}{2}\lambda_k 2^{-2k} W_{j-1} \preceq \frac{1}{16 N_{\mathrm{slots}}} W_{j-1}$, summing over $k = 0, \dots, L$ gives $\sum_{k=0}^L \omega_k E_{j,k} \preceq \frac{1}{16 E_{\max}} W_{j-1}$, so
$$W_j \preceq \left(1 + \frac{1}{16 E_{\max}}\right) W_{j-1} + \sum_{k=0}^L V_{j,k}^{\mathrm{true}}.$$
Iterating from $j = 1$ to $E \le E_{\max}$ and using $\bigl(1 + \frac{1}{16 E_{\max}}\bigr)^E \le e^{1/16} < 2$ gives
$$W_E \preceq 2\left(I_d + \sum_{j=1}^E \sum_{k=0}^L V_{j,k}^{\mathrm{true}}\right) \preceq 2\left(I_d + \sum_{t=1}^T a_t a_t^\top\right).$$
Therefore $\mathrm{tr}(W_E) \le 2(d + T)$, so by AM-GM,
$$2^E < \det(W_E) \le \left(\frac{\mathrm{tr}(W_E)}{d}\right)^d \le \left(2 + \frac{2T}{d}\right)^d,$$
yielding $E < d \log_2(2 + 2T/d) < E_{\max}$. Hence every round $t \in [T]$ executes while $e(t) \le E_{\max}$.

**Step 5: Regret Decomposition on $\mathcal{G}$.**
At every round $t \in [T]$ (in epoch $e \le E_{\max}$), let $a_t^\star \in \arg\max_{a \in \mathcal{A}_t} \langle \theta^\star, a \rangle$. By Step 3 and optimistic arm selection,
$$\langle \theta^\star, a_t^\star \rangle \le \langle \hat{\theta}_{e-1}, a_t^\star \rangle + \beta \|a_t^\star\|_{W_{e-1}^{-1}} \le \langle \hat{\theta}_{e-1}, a_t \rangle + \beta \|a_t\|_{W_{e-1}^{-1}} \le \langle \theta^\star, a_t \rangle + 2\beta \|a_t\|_{W_{e-1}^{-1}},$$
so instantaneous regret satisfies $\langle \theta^\star, a_t^\star - a_t \rangle \le 2\beta w_t$.
- **Unbucketed tiny-width rounds ($w_t \le 2^{-L-1}$):** Since $L \ge \log_2(2\beta T)$, each such round incurs regret $\le 2\beta \cdot 2^{-L-1} \le 1/T$; summing over all $t \le T$ contributes at most **$1$**.
- **Bucketed rounds:** Let $T_{e,k}$ be the number of rounds in epoch $e \in \{1, \dots, E_{\max}\}$ assigned to bucket $k \in \{0, \dots, L\}$ (so $\sum_{e,k} T_{e,k} \le T$). On $\mathcal{G}_3$, before triggering in epoch $e$, no bucket exceeds $M_k + \tau_{\mathrm{SVT}}$, and the triggering round adds at most $1$, so
  $$T_{e,k} \le M_k + \lceil \tau_{\mathrm{SVT}} \rceil + 1 \le \frac{4}{\omega_k} 2^{2k} + 2\tau_{\mathrm{SVT}} + 4.$$
  We bound $1/\omega_k$: by definition of $\lambda_k = \max(2\Lambda_{\mathrm{priv}}, \frac{2^{k+1}\Xi_{\mathrm{priv}}(k)}{\beta})$,
  $$\frac{24 N_{\mathrm{slots}} \lambda_k}{2^{2k}} \le \max\!\left(\frac{48 N_{\mathrm{slots}}\Lambda_{\mathrm{priv}}}{2^{2k}},\; \frac{48 N_{\mathrm{slots}}\Xi_{\mathrm{priv}}(k)}{\beta 2^k}\right), \qquad \frac{32 N_{\mathrm{slots}}\Xi_{\mathrm{priv}}(k)^2}{\beta^2 \lambda_k} \le \frac{16 N_{\mathrm{slots}}\Xi_{\mathrm{priv}}(k)}{\beta 2^k},$$
  and therefore
  $$\frac{1}{\omega_k} \le 1 + \frac{48 N_{\mathrm{slots}}\Lambda_{\mathrm{priv}}}{2^{2k}} + \frac{48 N_{\mathrm{slots}}\Xi_{\mathrm{priv}}(k)}{\beta 2^k}.$$
  Substituting into $T_{e,k}$ and using $\min(T_{e,k}, 4 \cdot 2^{2k}) \cdot 2^{-k} \le 2\sqrt{T_{e,k}}$ (since $(\min(u, 4c^2)/c)^2 \le (u \cdot 4c^2)/c^2 = 4u$ for all $u, c > 0$):
  $$2\beta 2^{-k} T_{e,k} \le 4\beta \sqrt{T_{e,k}} + 384 \beta N_{\mathrm{slots}} \Lambda_{\mathrm{priv}} 2^{-k} + 384 N_{\mathrm{slots}} \Xi_{\mathrm{priv}}(k) + 2\beta 2^{-k}(2\tau_{\mathrm{SVT}} + 4).$$
  Summing over all $e \in \{1, \dots, E_{\max}\}$ and $k \in \{0, \dots, L\}$, using Cauchy–Schwarz $\sum_{e,k} \sqrt{T_{e,k}} \le \sqrt{N_{\mathrm{slots}} T}$, $\sum_{k=0}^L 2^{-k} < 2$, and $\sum_{k=0}^L R_k = \sum_{k=0}^L (\beta 2^{-k} + R_{\mathrm{noise}}) < 2\beta + (L+1) R_{\mathrm{noise}}$ yields
  $$\sum_{t=1}^T \langle \theta^\star, a_t^\star - a_t \rangle \le 1 + 4\beta \sqrt{N_{\mathrm{slots}} T} + 768 \beta E_{\max} N_{\mathrm{slots}} \Lambda_{\mathrm{priv}} + 384 E_{\max} N_{\mathrm{slots}}\bigl(2\beta + (L+1)R_{\mathrm{noise}}\bigr)\Xi_0 + 4\beta E_{\max}(2\tau_{\mathrm{SVT}} + 4).$$

**Step 6: Exact Asymptotic Orders (Fixed $(S, \sigma)$).**
Split by $d > T$ versus $d \le T$:
- **If $d > T$:** Since $\|\theta^\star\|_2 \le S$ and $\|a\|_2 \le 1$, the deterministic bound $R_T \le 2 S T = O(T)$ is already strictly smaller than $d\sqrt{T}\log^{3/2} T$ (as $d > T \implies d\sqrt{T} > T^{3/2} > T$), so all three asymptotic claims hold immediately.
- **If $d \le T$:** With $\delta_{\mathrm{fail}} = \min(\frac{1}{4}, \frac{1}{2ST})$ and fixed $(S, \sigma)$ ($T \ge 2$), we have $1 + T/d \in [2, 1+T]$, $2 + 2T/d \in [4, 4T]$, and $\ln(8/\delta_{\mathrm{fail}}) = O(\log T)$. Using uniform $O(\cdot)$ upper bounds across all $1 \le d \le T$ (noting that at $d = T$ the logarithmic factors $\log_2(2 + 2T/d) = 2$ and $\ln(1 + T/d) = \ln 2$ are constant, giving $E_{\max} = 2T + 1 = O(d \log T)$ and $\beta = \Theta(\sqrt{T}) = O(\sqrt{d\log T})$), we obtain $E_{\max} = O(d \log T)$, $\beta = O(\sqrt{d\log T})$, $L = O(\log T)$ (since $2\beta T = O(T^{3/2}\sqrt{\log T})$), $N_{\mathrm{slots}} = E_{\max}(L + 1) = O(d \log^2 T)$, $E_{\max} N_{\mathrm{slots}} = O(d^2 \log^3 T)$, $\ln(16 N_{\mathrm{slots}} T / \delta_{\mathrm{fail}}) = O(\log T)$, $R_{\mathrm{noise}} = O(\sqrt{\log T})$, and $(L+1) R_{\mathrm{noise}} = O(\log^{3/2} T)$:
  - **Leading statistical term + privacy-independent SVT constant:** $4\beta\sqrt{N_{\mathrm{slots}} T} = O(d\sqrt{T}\log^{3/2} T)$, and the privacy-independent SVT term $16\beta E_{\max} = O(d^{3/2}\log^{3/2} T) \le O(d\sqrt{T}\log^{3/2} T)$ (since $d \le T \implies \sqrt{d} \le \sqrt{T}$) is absorbed into the statistical term.
  - **Mode (a) ($\rho$-zCDP-JDP):** $\Lambda_{\mathrm{priv}}^{\mathrm{G}}, \Xi_0^{\mathrm{G}} = O\bigl(\frac{\sqrt{d} + \sqrt{\log T}}{\sqrt{\rho}}\bigr)$ and $\tau_{\mathrm{SVT}} = O\bigl(\frac{\log T}{\sqrt{\rho}}\bigr)$.
    - Matrix-noise term: $768 \beta E_{\max} N_{\mathrm{slots}} \Lambda_{\mathrm{priv}}^{\mathrm{G}} = O\bigl(d^{5/2}\log^{7/2} T \cdot \frac{\sqrt{d} + \sqrt{\log T}}{\sqrt{\rho}}\bigr) = O\bigl(\frac{d^3 \log^{7/2} T + d^{5/2}\log^4 T}{\sqrt{\rho}}\bigr)$.
    - Vector-noise term: $384 E_{\max} N_{\mathrm{slots}}(2\beta + (L+1) R_{\mathrm{noise}})\Xi_0^{\mathrm{G}} = O\bigl(d^2\log^3 T (\sqrt{d\log T} + \log^{3/2} T)\frac{\sqrt{d}+\sqrt{\log T}}{\sqrt{\rho}}\bigr) = O\bigl(\frac{d^3 \log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T}{\sqrt{\rho}}\bigr)$.
    - Privacy-dependent SVT term: $8\beta E_{\max}\tau_{\mathrm{SVT}} = O\bigl(\frac{d^{3/2}\log^{5/2} T}{\sqrt{\rho}}\bigr)$ (strictly lower order).
    Combining gives $R_T = O\bigl(d\sqrt{T}\log^{3/2} T + \frac{d^3 \log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T}{\sqrt{\rho}}\bigr)$.
  - **Mode (b) ($(\varepsilon, \delta)$-JDP):** Substituting $1/\sqrt{\rho(\varepsilon,\delta)} \le \frac{2\sqrt{\ln(1/\delta)+\varepsilon}}{\varepsilon}$ from Lemma 1.2 yields $R_T = O\bigl(d\sqrt{T}\log^{3/2} T + \frac{\sqrt{\log(1/\delta)+\varepsilon}}{\varepsilon}(d^3 \log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T)\bigr)$.
  - **Mode (c) (Pure $\varepsilon$-JDP):** $\Lambda_{\mathrm{priv}}^{\mathrm{L}} = O(\frac{d^2 + d\log T}{\varepsilon})$, $\Xi_0^{\mathrm{L}} = O(\frac{d^{3/2} + \sqrt{d}\log T}{\varepsilon})$, and $\tau_{\mathrm{SVT}} = O(\frac{\log T}{\varepsilon})$.
    - Matrix-noise term: $O\bigl(d^{5/2}\log^{7/2} T \cdot \frac{d^2 + d\log T}{\varepsilon}\bigr) = O\bigl(\frac{d^{9/2}\log^{7/2} T + d^{7/2}\log^{9/2} T}{\varepsilon}\bigr)$.
    - Vector-noise term: $O\bigl(d^2\log^3 T (\sqrt{d\log T} + \log^{3/2} T)\frac{d^{3/2} + \sqrt{d}\log T}{\varepsilon}\bigr) = O\bigl(\frac{d^4\log^{7/2} T + d^{7/2}\log^{9/2} T + d^{5/2}\log^{11/2} T}{\varepsilon}\bigr)$.
    - Privacy-dependent SVT term: $O\bigl(\frac{d^{3/2}\log^{5/2} T}{\varepsilon}\bigr)$ (strictly lower order).
    Combining gives $R_T = O\bigl(d\sqrt{T}\log^{3/2} T + \frac{d^{9/2} \log^{7/2} T + d^{7/2} \log^{9/2} T + d^{5/2} \log^{11/2} T}{\varepsilon}\bigr)$. $\square$

---

## 4. Theorem 2: Exact Algorithmic Lower Bounds for Un-Whitened Regularized & Rare-Switching LinUCB Surrogates

Why do un-whitened regularized LinUCB and un-whitened rare-switching algorithms incur $\Omega(\sqrt{\lambda T})$ regret on adversarial contexts? Theorem 2 proves exact lower bounds for two clean un-whitened surrogates on **unit-scale** adversarial contexts $\|a\|_2 \in [1/\sqrt{2}, 1]$ (which also defeat naive $\ell_2$-norm bucketing).

### Theorem 2(a) (Exact Lower Bound for Deterministic Un-Whitened Ridge-LinUCB Surrogate)
Consider the deterministic noiseless ($\eta_t \equiv 0$, $N_t \equiv 0$, $\xi_t \equiv 0$) un-whitened ridge-LinUCB surrogate with fixed isotropic regularization $\lambda \ge 1$ and confidence radius $\beta_{\mathrm{SS}}$: at round $t$, it computes $M_t = \lambda I_d + \sum_{s=1}^{t-1} a_s a_s^\top$, $\hat{\theta}_t = M_t^{-1}\sum_{s=1}^{t-1} a_s r_s$, and chooses $a_t \in \arg\max_{a \in \mathcal{A}_t} \bigl(\langle \hat{\theta}_t, a \rangle + \beta_{\mathrm{SS}}\|a\|_{M_t^{-1}}\bigr)$.

1. **(Diagonal instance, all $d \ge 1$):** Suppose $\beta_{\mathrm{SS}} \ge 2\sqrt{\lambda}$, $T \ge 2 d^2 \lambda$ with $d \mid T$, $\theta^\star = (-\frac{1}{\sqrt{d}}, \dots, -\frac{1}{\sqrt{d}}) \in B_2^d(1)$, and $\mathcal{A}_t = \{0, \alpha e_{j(t)}\}$ where $j(t) = ((t-1) \bmod d) + 1$ and $\alpha \triangleq \sqrt{\frac{2 d^2 \lambda}{T}} \in (0, 1]$. Then deterministic un-whitened ridge-LinUCB plays the suboptimal arm $\alpha e_{j(t)}$ on **every** round $t \in [T]$, incurring exact regret
   $$R_T = \sqrt{2 d \lambda T}.$$
2. **(Unit-scale anisotropic instance defeating norm-bucketing, all $d \ge 2$):** Suppose $\beta_{\mathrm{SS}} \ge 14\sqrt{\lambda}$, $T \ge 16 d(d-1)\lambda$ with $4(d-1) \mid T$, $\theta^\star = (0, -\frac{1}{\sqrt{d-1}}, \dots, -\frac{1}{\sqrt{d-1}}) \in B_2^d(1)$, and $\alpha \triangleq \sqrt{\frac{16 d(d-1)\lambda}{T}} \in (0, 1]$. Present $\mathcal{A}_t = \{e_1\}$ (singleton warmup, zero regret) for $t = 1, \dots, \frac{3}{4}T$, and $\mathcal{A}_t = \{a_0, a_{j(t)}\}$ where
   $$a_0 \triangleq \frac{1}{\sqrt{2}} e_1, \qquad a_j \triangleq \frac{1}{\sqrt{2}}(e_1 + \alpha e_j), \qquad \|a_0\|_2 = \frac{1}{\sqrt{2}}, \quad \|a_j\|_2 = \sqrt{\frac{1+\alpha^2}{2}} \in \left[\frac{1}{\sqrt{2}}, 1\right],$$
   cycling $j(t) \in \{2, \dots, d\}$ round-robin for $t = \frac{3}{4}T + 1, \dots, T$. Then deterministic un-whitened ridge-LinUCB plays the suboptimal arm $a_{j(t)}$ on **every** active round $t \in \{\frac{3}{4}T + 1, \dots, T\}$, incurring exact regret
   $$R_T = \sqrt{\frac{d \lambda T}{2}}.$$

*Remark 2.1 (Relation to Shariff & Sheffet, NeurIPS 2018, Algorithm 1 & Corollaries 10 and 12).* Theorem 2(a) is an exact lower bound for the **deterministic ridge-LinUCB surrogate** (it is not a lower bound on Shariff & Sheffet's randomized binary-tree algorithms, which add time-varying correlated Gaussian or Wishart matrix/score perturbations and carry additional tree-depth $\mathrm{polylog}(T)$ and utility-confidence factors in their regularization floor and confidence radius). Nonetheless, it isolates the exact geometric mechanism why adding an isotropic regularization floor $\lambda I_d$ without ellipsoidal whitening induces $\Theta(\sqrt{d\lambda T})$ regret even when all arms have unit scale $\|a\|_2 \in [1/\sqrt{2}, 1]$ (where $\lambda = \widetilde{\Theta}(\sqrt{d\log(1/\delta)}/\varepsilon)$ in the Gaussian-shift regularization produces the $\widetilde{\Theta}(d^{3/4}\sqrt{T}/\sqrt{\varepsilon})$ scaling).

*Proof.*
**(1) Diagonal instance:** Let $n_j \le T/d$ be the number of pulls of $\alpha e_j$ before round $t$. Then $M_t = \mathrm{diag}(\lambda + n_1 \alpha^2, \dots, \lambda + n_d \alpha^2)$ and $\hat{\theta}_{t,j} = -\frac{1}{\sqrt{d}} \frac{n_j \alpha^2}{\lambda + n_j \alpha^2}$. Since $n_j \alpha^2 \le \frac{T}{d} \cdot \frac{2 d^2 \lambda}{T} = 2 d \lambda$, we have $\lambda + n_j \alpha^2 \le (2d + 1)\lambda \le 3 d \lambda < 4 d \lambda \le d \beta_{\mathrm{SS}}^2$. Therefore
$$\mathrm{UCB}_t(\alpha e_j) - \mathrm{UCB}_t(0) = -\frac{\alpha}{\sqrt{d}}\frac{n_j \alpha^2}{\lambda + n_j \alpha^2} + \beta_{\mathrm{SS}} \frac{\alpha}{\sqrt{\lambda + n_j \alpha^2}} > \alpha\left(\frac{\beta_{\mathrm{SS}}}{\sqrt{d \beta_{\mathrm{SS}}^2}} - \frac{1}{\sqrt{d}}\right) = 0.$$
Thus $\alpha e_{j(t)}$ is chosen on all $T$ rounds, giving $R_T = T \cdot \frac{\alpha}{\sqrt{d}} = \sqrt{2 d \lambda T}$.

**(2) Unit-scale anisotropic instance:** Let $\tilde{\alpha} \triangleq \alpha/\sqrt{2}$, so $a_0 = \frac{1}{\sqrt{2}} e_1$ and $a_j = \frac{1}{\sqrt{2}} e_1 + \tilde{\alpha} e_j$, with true gap $\Delta \triangleq \langle \theta^\star, a_0 - a_j \rangle = \frac{\tilde{\alpha}}{\sqrt{d-1}} = \frac{\alpha}{\sqrt{2(d-1)}}$. At any active round $t > \frac{3}{4}T$, let $n_0$ be the pulls of $a_0$ (plus $T_1 = \frac{3}{4}T$ warmup pulls of $e_1$) and $n_j$ ($j = 2, \dots, d$) be the pulls of $a_j$. Note $n_j \le \frac{T}{4(d-1)}$ since $j(t)$ cycles round-robin over $\frac{T}{4}$ rounds. The Gram matrix is block-structured:
$$M_t = \begin{pmatrix} A & b^\top \\ b & D \end{pmatrix}, \qquad A = \lambda + \frac{3}{4}T + \frac{1}{2}n_0 + \frac{1}{2}\sum_{i=2}^d n_i, \quad b_i = \frac{\tilde{\alpha}}{\sqrt{2}} n_i, \quad D = \mathrm{diag}(\lambda + \tilde{\alpha}^2 n_i)_{i=2}^d.$$
Its Schur complement is
$$S_1 \triangleq A - b^\top D^{-1} b = \lambda + \frac{3}{4}T + \frac{1}{2}n_0 + \frac{1}{2}\sum_{i=2}^d \frac{\lambda n_i}{\lambda + \tilde{\alpha}^2 n_i} \ge \frac{3}{4}T.$$
Using the exact block inverse $M_t^{-1} = \begin{pmatrix} S_1^{-1} & -S_1^{-1} b^\top D^{-1} \\ -D^{-1} b S_1^{-1} & D^{-1} + S_1^{-1} D^{-1} b b^\top D^{-1} \end{pmatrix}$:
1. **Ridge shrinkage favors $a_j$:** Because $\eta_t \equiv 0$, $\theta^\star - \hat{\theta}_t = \lambda M_t^{-1}\theta^\star$. Since $\theta^\star_1 = 0$ and $\theta^\star_i = -\frac{1}{\sqrt{d-1}} < 0$ for all $i \ge 2$, and every entry of $D^{-1} + S_1^{-1} D^{-1} b b^\top D^{-1}$ is nonnegative with diagonal entry $\ge D_{jj}^{-1} > 0$, we have $e_j^\top M_t^{-1}\theta^\star < 0$. Hence
   $$\langle \hat{\theta}_t, a_j - a_0 \rangle = \langle \theta^\star, \tilde{\alpha} e_j \rangle - \lambda \tilde{\alpha} (e_j^\top M_t^{-1}\theta^\star) > -\Delta.$$
2. **Ellipsoidal bonus dominates $\Delta$:** By block inversion,
   $$\|a_0\|_{M_t^{-1}}^2 = \frac{1}{2 S_1} \le \frac{2}{3T}, \qquad \|a_j\|_{M_t^{-1}}^2 = \frac{1}{2 S_1}\left(\frac{\lambda}{\lambda + \tilde{\alpha}^2 n_j}\right)^2 + \frac{\tilde{\alpha}^2}{\lambda + \tilde{\alpha}^2 n_j} \ge \frac{\tilde{\alpha}^2}{\lambda + \tilde{\alpha}^2 n_j}.$$
   Since $n_j \le \frac{T}{4(d-1)}$ and $\tilde{\alpha}^2 = \frac{8 d(d-1)\lambda}{T}$, we have $\tilde{\alpha}^2 n_j \le 2 d \lambda$, so $\lambda + \tilde{\alpha}^2 n_j \le (2d + 1)\lambda \le 3 d \lambda$ (for all $d \ge 1$). Therefore
   $$\|a_j\|_{M_t^{-1}}^2 \ge \frac{8 d(d-1)\lambda / T}{3 d \lambda} = \frac{8(d-1)}{3T} \ge \frac{8}{3T} = 4 \cdot \frac{2}{3T} \ge 4 \|a_0\|_{M_t^{-1}}^2$$
   for every $d \ge 2$! Taking square roots gives $\|a_0\|_{M_t^{-1}} \le \frac{1}{2}\|a_j\|_{M_t^{-1}}$, so
   $$\|a_j\|_{M_t^{-1}} - \|a_0\|_{M_t^{-1}} \ge \frac{1}{2}\|a_j\|_{M_t^{-1}} \ge \frac{\tilde{\alpha}}{2\sqrt{3 d \lambda}}.$$
   Multiplying by $\beta_{\mathrm{SS}} \ge 14\sqrt{\lambda}$ and using $\frac{d-1}{d} \ge \frac{1}{2}$ (for all $d \ge 2$):
   $$\beta_{\mathrm{SS}}\bigl(\|a_j\|_{M_t^{-1}} - \|a_0\|_{M_t^{-1}}\bigr) \ge \frac{14\sqrt{\lambda} \cdot \tilde{\alpha}}{2\sqrt{3 d \lambda}} = \frac{7}{\sqrt{3}}\sqrt{\frac{d-1}{d}}\,\Delta \ge \frac{7}{\sqrt{6}}\,\Delta > \Delta,$$
   since $7^2 = 49 > 6$. (Indeed, any $\beta_{\mathrm{SS}} \ge 5\sqrt{\lambda}$ already satisfies $(5/2)^2 / 6 = 25/24 > 1$.)

Combining (1) and (2), $\mathrm{UCB}_t(a_j) - \mathrm{UCB}_t(a_0) > -\Delta + \Delta = 0$ on every active round $t \in \{\frac{3}{4}T + 1, \dots, T\}$. Thus $R_T = \frac{T}{4} \cdot \Delta = \frac{T}{4}\sqrt{\frac{8 d \lambda}{T}} = \sqrt{\frac{d \lambda T}{2}}$. $\square$

### Theorem 2(b) (Unconditional $\Omega\bigl(\min\{T, \sqrt{\min(\lambda, \sigma_\xi)T}\}\bigr)$ Lower Bound for Fresh-Noise Rare-Switching Un-Whitened LinUCB at $d = 2$)
Let $d = 2$, $\lambda \ge 1$, $\sigma_\xi > 0$, $T \ge 2$, and $\theta^\star = (0, -1) \in B_2^2(1)$ with noiseless rewards ($\eta_t \equiv 0$). Present the constant unit-scale decision set $\mathcal{A}_t = \{a_-, a_+\}$ for all $t \in [T]$, where
$$a_\pm \triangleq \frac{1}{\sqrt{2}}(e_1 \pm \alpha e_2), \qquad \alpha \triangleq \min\!\left(\frac{1}{2},\; \sqrt{\frac{\min(\lambda, \sigma_\xi)}{4 T}}\right).$$
Consider an un-whitened rare-switching LinUCB surrogate with an **exact** determinant-doubling trigger (starting epoch $1$ at $S_1 = 1$, and starting epoch $e + 1$ at the first round $t > S_e$ where $\det(\lambda I_2 + V_t) > 2 \det(\lambda I_2 + V_{S_e})$, or $\ge 2\det(\lambda I_2 + V_{S_e})$, with zero Gram noise $N_t \equiv 0$), where at the start $S_e$ of each epoch $e$ an independent **fresh** isotropic vector perturbation $\xi^{(e)} \sim \mathcal{N}(0, \sigma_\xi^2 I_2)$ (or $\xi_1^{(e)}, \xi_2^{(e)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Lap}(\sigma_\xi)$) is added to $u_{S_e} = \sum_{s < S_e} a_s r_s$, and throughout epoch $e$ the policy plays $a_t \in \arg\max_{a \in \mathcal{A}_t} \bigl(\langle \tilde{\theta}^{(e)}, a \rangle + \beta_e \|a\|_{M_{S_e}^{-1}}\bigr)$ for any $\mathcal{F}_{S_e^-}$-measurable $\beta_e \ge 0$ (where $\tilde{\theta}^{(e)} = M_{S_e}^{-1}(u_{S_e} + \xi^{(e)})$). *(Attribution note: Azize & Basu's IEEE SaTML 2024 Algorithm 3 uses **cumulative** Gaussian score noise across epochs rather than fresh-only per-epoch noise; Theorem 2(b) applies specifically to the fresh-noise per-epoch surrogate.)* Then unconditionally for **every** $T \ge 2$:
$$\mathbb{E}[R_T] \ge \frac{4\sqrt{2}\,p_0}{9(1 + 4 p_0)}\, T \alpha = \Omega\!\left(\min\!\left\{T,\; \sqrt{\min(\lambda, \sigma_\xi)\,T}\right\}\right),$$
where $p_0 = \frac{1}{14}$ for Gaussian noise (giving $\frac{2\sqrt{2}}{81} T\alpha$, using $\Pr[|\mathcal{N}(0,1)| \le 1] > \frac{1}{2}$ and $\Pr[\mathcal{N}(0,1) > 1] > \frac{1}{7}$) and $p_0 = \frac{1}{10}$ for Laplace noise (giving $\frac{2\sqrt{2}}{63} T\alpha$, using $\Pr[|\mathrm{Lap}(1)| \le 1] > \frac{3}{5}$ and $\Pr[\mathrm{Lap}(1) > 1] > \frac{1}{6}$). In particular, whenever $\lambda, \sigma_\xi = \Theta(1/\varepsilon)$ in the non-saturated regime $\min(\lambda, \sigma_\xi) \le T$ (i.e., $T \gtrsim 1/\varepsilon$), this yields $\mathbb{E}[R_T] = \Omega(\sqrt{T/\varepsilon})$ (which becomes sublinear when $\min(\lambda, \sigma_\xi) = o(T)$, and saturates at linear $\Omega(T)$ when $\min(\lambda, \sigma_\xi) > T$).

*Proof.* Let $c_t \triangleq \sum_{s=1}^{t-1} \sigma_s \in [-(t-1), t-1]$ where $\sigma_s \in \{-1, +1\}$ indicates whether $a_-$ or $a_+$ was played at round $s$. Then
$$V_t = \frac{1}{2}\begin{pmatrix} t-1 & c_t \alpha \\ c_t \alpha & (t-1)\alpha^2 \end{pmatrix}, \qquad M_t \triangleq \lambda I_2 + V_t,$$
$$\det(M_t) = \left(\lambda + \frac{t-1}{2}\right)\left(\lambda + \frac{t-1}{2}\alpha^2\right) - \frac{c_t^2 \alpha^2}{4}.$$
Since $|c_t| \le t-1$ and $(t-1)\alpha^2 \le T \alpha^2 \le \frac{1}{4}\lambda$:
$$\lambda\left(\lambda + \frac{t-1}{2}\right) \le \det(M_t) \le \left(\lambda + \frac{t-1}{2}\right)\left(\lambda + \frac{\lambda}{8}\right) = \frac{9}{8}\lambda\left(\lambda + \frac{t-1}{2}\right).$$

For each deterministic epoch index $e \in \{1, \dots, T\}$, let $S_e \in \{1, \dots, T\} \cup \{\infty\}$ be the starting round of epoch $e$ (with $S_1 = 1$, and $S_e = \infty$ if fewer than $e$ epochs occur), and let $\mathcal{F}_{S_e^-}$ be the $\sigma$-algebra generated by all actions and noise realizations strictly prior to drawing epoch $e$'s fresh perturbation $\xi^{(e)}$. Crucially, $S_e$, $c_{S_e}$, $M_{S_e}$, $u_{S_e}$, and $\mathbf{1}\{S_e \le T\}$ are all $\mathcal{F}_{S_e^-}$-measurable, and $\xi^{(e)}$ is independent of $\mathcal{F}_{S_e^-}$. On $\{S_e \le T\}$, let $S_{e+1}^{\mathrm{cap}} \triangleq \min(S_{e+1}, T + 1)$ and let $L_e \triangleq S_{e+1}^{\mathrm{cap}} - S_e \ge 1$ be the realized duration of epoch $e$.

1. **Deterministic two-sided duration sandwich ($D_e \le L_e \le \frac{9}{4} D_e$):** Define the $\mathcal{F}_{S_e^-}$-measurable quantities
   $$U_e \triangleq \frac{7}{9}(S_e - 1) + \frac{14}{9}\lambda, \qquad D_e \triangleq \min\!\left(T + 1 - S_e,\; \lceil U_e \rceil\right) \ge 1.$$
   - *Lower bound ($L_e \ge D_e$):* For any round $t \in \{S_e, \dots, T\}$ with $t - S_e < U_e$, we have $t - 1 < \frac{16}{9}(S_e - 1) + \frac{14}{9}\lambda$, so the determinant sandwich yields
     $$\frac{\det(M_t)}{\det(M_{S_e})} \le \frac{\frac{9}{8}(\lambda + \frac{t-1}{2})}{\lambda + \frac{S_e - 1}{2}} < \frac{\frac{9}{8}\lambda + (S_e - 1) + \frac{7}{8}\lambda}{\lambda + \frac{S_e - 1}{2}} = 2.$$
     Hence no doubling trigger (whether $>$ or $\ge$) can fire while $t - S_e < U_e$. Thus either $S_{e+1}^{\mathrm{cap}} = T + 1$ (giving $L_e = T + 1 - S_e \ge D_e$) or $L_e \ge \lceil U_e \rceil \ge D_e$.
   - *Upper bound ($L_e \le \frac{9}{4} D_e$):* If $L_e = 1$, then $L_e \le D_e < \frac{9}{4} D_e$. If $L_e \ge 2$, then at round $t^\star \triangleq S_{e+1}^{\mathrm{cap}} - 1 \in \{S_e + 1, \dots, T\}$ doubling has not fired strictly before $S_{e+1}^{\mathrm{cap}}$, so $\det(M_{t^\star}) \le 2 \det(M_{S_e})$. By the determinant sandwich,
     $$\lambda + \frac{t^\star - 1}{2} \le \frac{9}{4}\left(\lambda + \frac{S_e - 1}{2}\right) \implies t^\star - 1 \le \frac{5}{2}\lambda + \frac{9}{4}(S_e - 1).$$
     Since $L_e = (t^\star - 1) - (S_e - 1) + 1$ and $\lambda \ge 1$,
     $$L_e \le \frac{5}{4}(S_e - 1) + \frac{5}{2}\lambda + 1 \le \frac{5}{4}(S_e - 1) + \frac{7}{2}\lambda \le \frac{9}{4}\left(\frac{7}{9}(S_e - 1) + \frac{14}{9}\lambda\right) = \frac{9}{4} U_e \le \frac{9}{4}\lceil U_e \rceil.$$
     Since also $L_e \le T + 1 - S_e < \frac{9}{4}(T + 1 - S_e)$, we obtain $L_e \le \frac{9}{4} D_e$ deterministically.

2. **Deterministic bound on epochs with $c_{S_e} > 0$:** Each pull of $a_+$ incurs gap $\Delta = \langle \theta^\star, a_- - a_+ \rangle = \sqrt{2}\alpha$, so the realized regret is $R_T^{\mathrm{real}} = \sqrt{2}\alpha\, N_+(T)$. For $e = 1$, $S_1 = 1$ gives $c_{S_1} = 0 \le 0$. For every $e \ge 2$ with $S_e \le T$, Step 1 gives $S_e - 1 \ge L_1 \ge \frac{14}{9}\lambda$, i.e., $\lambda \le \frac{9}{14}(S_e - 1)$. Let $e^\star$ be the largest index with $S_e \le T$ and $c_{S_e} > 0$ (if none exists, the sum below is $0$). Then $e^\star \ge 2$, and Step 1's upper bound yields
   $$\sum_{e : S_e \le T,\, c_{S_e} > 0} L_e \le (S_{e^\star} - 1) + L_{e^\star} \le \left(1 + \frac{5}{4} + \frac{7}{2}\cdot\frac{9}{14}\right)(S_{e^\star} - 1) = \frac{9}{2}(S_{e^\star} - 1).$$
   Meanwhile $c_{S_{e^\star}} > 0$ implies $N_+(T) \ge N_+(S_{e^\star}) = \frac{(S_{e^\star} - 1) + c_{S_{e^\star}}}{2} > \frac{1}{2}(S_{e^\star} - 1)$, so $S_{e^\star} - 1 < 2 N_+(T) = \frac{2}{\sqrt{2}\alpha} R_T^{\mathrm{real}}$, giving deterministically
   $$\sum_{e : S_e \le T,\, c_{S_e} > 0} L_e \le \frac{9}{\sqrt{2}\alpha}\, R_T^{\mathrm{real}}.$$

3. **Fresh-noise conditional regret on epochs with $c_{S_e} \le 0$:** Fix any deterministic epoch index $e \in \{1, \dots, T\}$ and condition on $\mathcal{F}_{S_e^-}$ on the event $\{S_e \le T,\; c_{S_e} \le 0\}$. First, $\|a_+\|_{M_{S_e}^{-1}}^2 - \|a_-\|_{M_{S_e}^{-1}}^2 = 2\alpha (M_{S_e}^{-1})_{12} = \frac{-c_{S_e} \alpha^2}{\det(M_{S_e})} \ge 0$, so the UCB bonus weakly favors $a_+$. Second, with $u_{S_e} = -\frac{1}{2}\begin{pmatrix} c_{S_e}\alpha \\ (S_e-1)\alpha^2 \end{pmatrix}$, exact $2 \times 2$ inversion gives
   $$\frac{\det(M_{S_e})}{\lambda + \frac{S_e - 1}{2}}\,\tilde{\theta}_2^{(e)} = -\frac{\alpha^2}{2}\left(S_e - 1 - \frac{c_{S_e}^2}{2(\lambda + \frac{S_e - 1}{2})}\right) + \xi_2^{(e)} - \frac{c_{S_e}\alpha}{2(\lambda + \frac{S_e - 1}{2})}\xi_1^{(e)}.$$
   Since $0 \le S_e - 1 - \frac{c_{S_e}^2}{2\lambda + S_e - 1} \le T$, $\bigl|\frac{c_{S_e}\alpha}{2\lambda + S_e - 1}\bigr| \le \alpha \le \frac{1}{2}$, and $\frac{1}{2}T\alpha^2 \le \frac{1}{8}\sigma_\xi$, the fresh-noise event $E_{\mathrm{bad}}^{(e)} \triangleq \{|\xi_1^{(e)}| \le \sigma_\xi,\; \xi_2^{(e)} > \sigma_\xi\}$ implies $\tilde{\theta}_2^{(e)} > 0$ (its scaled left-hand side exceeds $-\frac{1}{8}\sigma_\xi + \sigma_\xi - \frac{1}{2}\sigma_\xi = \frac{3}{8}\sigma_\xi > 0$). Hence $\mathrm{UCB}(a_+) > \mathrm{UCB}(a_-)$ on every round of epoch $e$, incurring epoch-$e$ regret $R^{(e)} = \sqrt{2}\alpha L_e \ge \sqrt{2}\alpha D_e$. Because $\xi^{(e)}$ is independent of $\mathcal{F}_{S_e^-}$ and $D_e$ is $\mathcal{F}_{S_e^-}$-measurable,
   $$\mathbb{E}\bigl[R^{(e)} \mid \mathcal{F}_{S_e^-}\bigr] \ge p_0 \sqrt{2}\alpha\,\mathbf{1}\{S_e \le T,\; c_{S_e} \le 0\}\, D_e.$$

4. **Combining via the Tower Property:** Partitioning $T = \sum_{e=1}^T \mathbf{1}\{S_e \le T\} L_e$ by the sign of $c_{S_e}$ and applying Steps 1 and 2 gives deterministically
   $$T \le \frac{9}{\sqrt{2}\alpha}\, R_T^{\mathrm{real}} + \frac{9}{4} \sum_{e=1}^T \mathbf{1}\{S_e \le T,\; c_{S_e} \le 0\}\, D_e.$$
   Taking expectations and using Step 3 ($\sum_{e=1}^T \mathbb{E}[\mathbf{1}\{S_e \le T, c_{S_e} \le 0\} D_e] \le \frac{1}{p_0\sqrt{2}\alpha} \sum_{e=1}^T \mathbb{E}[R^{(e)}] = \frac{1}{p_0\sqrt{2}\alpha}\mathbb{E}[R_T]$) yields
   $$T \le \left(9 + \frac{9}{4 p_0}\right)\frac{\mathbb{E}[R_T]}{\sqrt{2}\alpha} \implies \mathbb{E}[R_T] \ge \frac{4\sqrt{2}\,p_0}{9(1 + 4 p_0)}\, T\alpha.$$
   $\square$

---

## 5. Theorem 3: Direct JDP Sequential-Coupling Minimax Lower Bounds

Answering Azize and Basu (COLT 2024, p. 4)'s lower-bound question directly, we prove minimax lower bounds across all three JDP models using an **exact action-independent mixture coupling** plus **group JDP on single-round future events $E_{m+1}$**.

### Lemma 5.1 (Exact Action-Independent Hypercube Mixture Coupling)
Let $d \ge 1$, $\Delta \in (0, 1/\sqrt{d}]$, and $\mathcal{A} = \{-1/\sqrt{d}, +1/\sqrt{d}\}^d \subset B_2^d(1)$. For any $\theta \in \{-\Delta, +\Delta\}^d$ and $j \in [d]$, let $\theta^{(j)}$ agree with $\theta$ on all coordinates $i \ne j$ and satisfy $\theta^{(j)}_j = -\theta_j$. Consider Bernoulli rewards $r \in \{-1, +1\}$ with $\Pr_\theta[r = +1 \mid a] = \frac{1 + \langle \theta, a \rangle}{2}$ (mean $\langle \theta, a \rangle$, $1$-subgaussian).

Then for each round $t$, there exists a coupling of the reward maps $\{r_t(a)\}_{a \in \mathcal{A}}$ under $\theta$ and $\{r'_t(a)\}_{a \in \mathcal{A}}$ under $\theta^{(j)}$ driven by an **action-independent** indicator $Z_t \sim \mathrm{Ber}(\Delta/\sqrt{d})$ such that $Z_t = 0 \implies r_t(a) = r'_t(a)$ for **every** $a \in \mathcal{A}$.

*Proof.* Set $q \triangleq \Delta/\sqrt{d} \in (0, 1/d]$. For every $a \in \mathcal{A}$, define
$$p_{\mathrm{base}}(a) \triangleq \frac{1}{2} + \frac{1}{2}\sum_{i \ne j} \theta_i a_i - \frac{q}{2}.$$
Because $|\sum_{i \ne j} \theta_i a_i| \le (d - 1) q$, we verify both bounds $0 \le p_{\mathrm{base}}(a) \le 1 - q$:
- Lower bound: $p_{\mathrm{base}}(a) \ge \frac{1}{2} - \frac{d-1}{2}q - \frac{q}{2} = \frac{1 - d q}{2} = \frac{1 - \sqrt{d}\Delta}{2} \ge 0$.
- Upper bound: $p_{\mathrm{base}}(a) \le \frac{1}{2} + \frac{d-1}{2}q - \frac{q}{2} = \frac{1 + d q}{2} - q \le 1 - q$ (since $d q = \sqrt{d}\Delta \le 1$).

Draw $Z_t \sim \mathrm{Ber}(q)$ and $U_t \sim \mathrm{Unif}[0, 1]$ independently:
- If $Z_t = 0$, set $r_t(a) = r'_t(a) \triangleq 2\cdot\mathbf{1}\bigl\{U_t \le \frac{p_{\mathrm{base}}(a)}{1 - q}\bigr\} - 1$ for every $a \in \mathcal{A}$ (if $q = 1$, i.e. $d = 1, \Delta = 1$, $Z_t = 1$ a.s.).
- If $Z_t = 1$, set $r_t(a) \triangleq \mathrm{sign}(\theta_j a_j) \in \{-1, +1\}$ and $r'_t(a) \triangleq -\mathrm{sign}(\theta_j a_j)$.

Check the marginal probability $\Pr[r_t(a) = +1]$:
- If $\theta_j a_j = +q$, $\Pr[r_t(a) = +1] = (1-q)\cdot\frac{p_{\mathrm{base}}(a)}{1-q} + q\cdot 1 = p_{\mathrm{base}}(a) + q = \frac{1 + \langle \theta, a \rangle}{2}$.
- If $\theta_j a_j = -q$, $\Pr[r_t(a) = +1] = (1-q)\cdot\frac{p_{\mathrm{base}}(a)}{1-q} + q\cdot 0 = p_{\mathrm{base}}(a) = \frac{1 + \langle \theta, a \rangle}{2}$.

The exact same verification holds for $r'_t(a)$ under $\theta^{(j)}$. $\square$

### Lemma 5.2 (Group JDP on Single-Round Future Events)
Let $\pi$ be a randomized policy, let $m \in \{0, 1, \dots, T-1\}$, and let $S, S'$ be two context-reward sequences that differ on at most $k$ rounds, all contained in $\{1, \dots, m\}$. For any measurable event $E_{m+1}$ depending **only** on the action $a_{m+1}$ chosen at round $m + 1$:
1. If $\pi$ is $(\varepsilon, \delta)$-JDP, then $\Pr[\pi(S) \in E_{m+1}] \le e^{k\varepsilon}\Pr[\pi(S') \in E_{m+1}] + \bigl(\sum_{r=0}^{k-1} e^{r\varepsilon}\bigr)\delta$.
2. If $\pi$ is pure $\varepsilon$-JDP, then $\Pr[\pi(S) \in E_{m+1}] \le e^{k\varepsilon}\Pr[\pi(S') \in E_{m+1}]$.
3. If $\pi$ is $\rho$-zCDP-JDP, then $|\Pr[\pi(S) \in E_{m+1}] - \Pr[\pi(S') \in E_{m+1}]| \le k\sqrt{\rho/2}$.

*Proof.* Construct a chain of sequences $S = S^{(0)}, S^{(1)}, \dots, S^{(k)} = S'$ changing one differing index $t_i \le m$ at each step. Since $E_{m+1}$ depends only on round $m + 1 > t_i$ for every $i$, each step is an application of JDP at index $t_i$:
- (1)–(2) follow by induction on $k$: $\Pr[\pi(S^{(0)}) \in E_{m+1}] \le e^\varepsilon \Pr[\pi(S^{(1)}) \in E_{m+1}] + \delta \le \cdots \le e^{k\varepsilon}\Pr[\pi(S^{(k)}) \in E_{m+1}] + (\sum_{r=0}^{k-1} e^{r\varepsilon})\delta$.
- (3) By group privacy of $\rho$-zCDP (Bun & Steinke, TCC 2016, `arXiv:1605.02065`), $D_\alpha(\pi(S)_{m+1} \| \pi(S')_{m+1}) \le \alpha k^2 \rho$ for all $\alpha > 1$. Letting $\alpha \to 1^+$ gives $\mathrm{KL}(\pi(S)_{m+1} \| \pi(S')_{m+1}) \le k^2 \rho$, and Pinsker's inequality yields $\mathrm{TV}(\pi(S)_{m+1}, \pi(S')_{m+1}) \le \sqrt{\frac{1}{2} k^2 \rho} = k\sqrt{\rho/2}$. $\square$

### Theorem 3 (Direct JDP Sequential-Coupling Minimax Lower Bounds)
Let $d \ge 1$ and $\sigma = 1$ (Bernoulli rewards in $\{-1, +1\}$).

1. **Hypercube contexts ($\mathcal{A}_t \equiv \{-1/\sqrt{d}, +1/\sqrt{d}\}^d \subset B_2^d(1)$):**
   - **(a) $\rho$-zCDP-JDP:** For every $\rho \in (0, 1/8]$ and $T \ge \max(\frac{d^2}{3}, \frac{d}{\sqrt{2\rho}})$, every $\rho$-zCDP-JDP policy $\pi$ satisfies
     $$\sup_{\theta^\star \in B_2^d(1)} \mathbb{E}_{\theta^\star}[R_T] \ge \max\!\left(\frac{d\sqrt{T}}{4\sqrt{3}},\; \frac{d}{4\sqrt{2\rho}}\right).$$
   - **(b) $(\varepsilon, \delta)$-JDP:** For every $\varepsilon, \delta \ge 0$ with $0 < \varepsilon + \delta \le \frac{1}{20}$ and $T \ge \max(\frac{d^2}{3}, \frac{d}{20(\varepsilon+\delta)})$, every $(\varepsilon, \delta)$-JDP policy $\pi$ satisfies
     $$\sup_{\theta^\star \in B_2^d(1)} \mathbb{E}_{\theta^\star}[R_T] \ge \max\!\left(\frac{d\sqrt{T}}{4\sqrt{3}},\; \frac{d}{160(\varepsilon + \delta)}\right).$$
   - **(c) Pure $\varepsilon$-JDP:** Setting $\delta = 0$ in (b) gives $\sup_{\theta^\star \in B_2^d(1)} \mathbb{E}_{\theta^\star}[R_T] \ge \max\bigl(\frac{d\sqrt{T}}{4\sqrt{3}},\; \frac{d}{160\varepsilon}\bigr)$ for $\varepsilon \in (0, 1/20]$ and $T \ge \max(\frac{d^2}{3}, \frac{d}{20\varepsilon})$.
2. **$K = 2$ Round-Robin Adversarial Contexts ($\mathcal{A}_t = \{-e_{j(t)}, +e_{j(t)}\}$, $j(t) = ((t-1) \bmod d) + 1$):**
   For $d \mid T$, the exact same coupling with $q_j = \Delta = 1/\sqrt{d}$ on the $T/d$ rounds of each coordinate yields:
   - $\rho$-zCDP-JDP ($\rho \in (0, 1/8]$, $T \ge \max(\frac{d^2}{3}, \frac{d^{3/2}}{\sqrt{2\rho}})$):
     $$\sup_{\theta^\star \in B_2^d(1)} \mathbb{E}_{\theta^\star}[R_T] \ge \max\!\left(\frac{\sqrt{dT}}{4\sqrt{3}},\; \frac{d}{4\sqrt{2\rho}}\right);$$
   - $(\varepsilon, \delta)$-JDP ($0 < \varepsilon + \delta \le \frac{1}{20}$, $T \ge \max(\frac{d^2}{3}, \frac{d^{3/2}}{20(\varepsilon+\delta)})$):
     $$\sup_{\theta^\star \in B_2^d(1)} \mathbb{E}_{\theta^\star}[R_T] \ge \max\!\left(\frac{\sqrt{dT}}{4\sqrt{3}},\; \frac{d}{160(\varepsilon + \delta)}\right)$$
     (and setting $\delta = 0$ yields $\max\bigl(\frac{\sqrt{dT}}{4\sqrt{3}},\; \frac{d}{160\varepsilon}\bigr)$ for pure $\varepsilon$-JDP).

*Proof.*
**Part 1 (Hypercube contexts):** For any $\theta \in \{-\Delta, +\Delta\}^d$, each round $t$ with $\mathrm{sign}(a_{t,j}) \ne \mathrm{sign}(\theta_j)$ contributes $\frac{2\Delta}{\sqrt{d}}$ to regret. Averaging over uniform $\theta \in \{-\Delta, +\Delta\}^d$ and pairing each $\theta$ with $\theta^{(j)}$ (noting there are $2^{d-1}$ pairs, each carrying total weight $1/2^d$ across its two elements) gives the exact Assouad identity
$$\sup_{\theta \in \{-\Delta, +\Delta\}^d} \mathbb{E}_\theta[R_T] \ge \sum_{j=1}^d \sum_{t=1}^T \frac{2\Delta}{\sqrt{d}} \cdot \frac{1}{2^d} \sum_{\theta : \theta_j = +\Delta} \Bigl(\Pr_\theta[a_{t,j} < 0] + \Pr_{\theta^{(j)}}[a_{t,j} > 0]\Bigr).$$

*Privacy lower bound:* Set $\Delta = 1/\sqrt{d}$, so $q = \Delta/\sqrt{d} = 1/d$. Fix any round $t = m + 1$ ($m \in \{0, \dots, T-1\}$) and pair $(\theta, \theta^{(j)})$ with $\theta_j = +\Delta$. By causality, $a_{m+1}$ depends only on rounds $\{1, \dots, m\}$. Under Lemma 5.1's coupling, let $K_m \triangleq \sum_{s=1}^m Z_s \sim \mathrm{Binomial}(m, q)$ be the number of differing rounds in $\{1, \dots, m\}$; $\mathbb{E}[K_m] = m q = m/d$. Let $E \triangleq \{a_{m+1, j} > 0\}$.
- **$\rho$-zCDP-JDP:** Conditioned on $(Z_{1:m}, U_{1:m})$, Lemma 5.2(3) gives $\Pr_\theta[E \mid Z, U] - \Pr_{\theta^{(j)}}[E \mid Z, U] \le K_m\sqrt{\rho/2}$. Taking expectation yields $\Pr_\theta[E] - \Pr_{\theta^{(j)}}[E] \le \frac{m}{d}\sqrt{\rho/2}$. For all $m < M \triangleq \min(T, \lfloor \frac{d}{\sqrt{2\rho}} \rfloor)$, $\frac{m}{d}\sqrt{\rho/2} \le \frac{1}{2}$, so $\Pr_\theta[E^c] + \Pr_{\theta^{(j)}}[E] \ge \frac{1}{2}$. Since $\rho \le 1/8$, $\frac{d}{\sqrt{2\rho}} \ge 2d \ge 2$, so $M \ge \frac{d}{2\sqrt{2\rho}}$. Summing over $t = 1, \dots, M$ and $j = 1, \dots, d$:
  $$\sup_\theta \mathbb{E}_\theta[R_T] \ge \frac{1}{2}\cdot d \cdot M \cdot \frac{2}{d} \cdot \frac{1}{2} = \frac{M}{2} \ge \frac{d}{4\sqrt{2\rho}}.$$
- **$(\varepsilon, \delta)$-JDP (and pure $\varepsilon$-JDP):** Set $k_0 \triangleq \lfloor \frac{1}{5(\varepsilon+\delta)} \rfloor$. Since $\varepsilon + \delta \le \frac{1}{20}$, we have $k_0 \ge 4$, $k_0 \varepsilon \le \frac{1}{5} \implies e^{k_0 \varepsilon} \le e^{1/5} < \frac{5}{4}$, and $\bigl(\sum_{r=0}^{k_0-1} e^{r\varepsilon}\bigr)\delta \le k_0 e^{k_0\varepsilon}\delta \le \frac{5}{4} k_0 \delta \le \frac{1}{4}$. Splitting on $\{K_m > k_0\}$ vs. $\{K_m \le k_0\}$ and applying Lemma 5.2(1) plus Markov's inequality $\Pr[K_m > k_0] \le \frac{\mathbb{E}[K_m]}{k_0+1} = \frac{m q}{k_0+1}$:
  $$\Pr_\theta[E] \le \frac{m q}{k_0 + 1} + e^{k_0\varepsilon}\Pr_{\theta^{(j)}}[E] + \frac{1}{4} \le \frac{m q}{k_0 + 1} + \Pr_{\theta^{(j)}}[E] + \frac{1}{4}\Pr_{\theta^{(j)}}[E] + \frac{1}{4} \le \Pr_{\theta^{(j)}}[E] + \frac{m q}{k_0+1} + \frac{1}{2}.$$
  For all $m < M \triangleq \min\bigl(T, \lfloor \frac{d(k_0+1)}{4} \rfloor\bigr)$, $\frac{m q}{k_0+1} \le \frac{1}{4}$, so $\Pr_\theta[E^c] + \Pr_{\theta^{(j)}}[E] \ge \frac{1}{4}$. Since $k_0 + 1 > \frac{1}{5(\varepsilon+\delta)} \ge 4$, we have $\frac{d(k_0+1)}{4} \ge d \ge 1$ and $M \ge \frac{d(k_0+1)}{8} \ge \frac{d}{40(\varepsilon+\delta)}$. Summing over $t = 1, \dots, M$ and $j = 1, \dots, d$:
  $$\sup_\theta \mathbb{E}_\theta[R_T] \ge \frac{1}{2}\cdot d \cdot M \cdot \frac{2}{d} \cdot \frac{1}{4} = \frac{M}{4} \ge \frac{d}{160(\varepsilon + \delta)}.$$

*Non-private statistical lower bound:* Set $\Delta \triangleq \sqrt{\frac{d}{12 T}}$. Since $T \ge \frac{d^2}{3}$, $\sqrt{d}\Delta = \frac{d}{\sqrt{12T}} \le \frac{1}{2}$, so every arm mean satisfies $\frac{1+\langle\theta, a\rangle}{2} \in [\frac{1}{4}, \frac{3}{4}]$. Using the elementary inequality $\mathrm{KL}(\mathrm{Ber}(p) \| \mathrm{Ber}(q)) \le \frac{(p-q)^2}{q(1-q)}$ (from $\ln x \le x - 1$), each round contributes KL at most $\frac{(\Delta/\sqrt{d})^2}{3/16} = \frac{16\Delta^2}{3d} \le \frac{6\Delta^2}{d}$. By the KL chain rule and Pinsker's inequality, $\mathrm{TV}(\mathbb{P}_\theta, \mathbb{P}_{\theta^{(j)}}) \le \sqrt{\frac{1}{2}\cdot\frac{6 T \Delta^2}{d}} = \sqrt{\frac{3 T \Delta^2}{d}} = \frac{1}{2}$, so $\Pr_\theta[a_{t,j} < 0] + \Pr_{\theta^{(j)}}[a_{t,j} > 0] \ge \frac{1}{2}$ for all $t \in [T]$. Summing gives
$$\sup_\theta \mathbb{E}_\theta[R_T] \ge \frac{1}{2}\cdot d \cdot T \cdot \frac{2\Delta}{\sqrt{d}} \cdot \frac{1}{2} = \frac{1}{2} T \sqrt{d}\,\Delta = \frac{d\sqrt{T}}{4\sqrt{3}}.$$

**Part 2 ($K = 2$ round-robin contexts):** Each coordinate $j \in [d]$ is presented $T/d$ times with $\mathcal{A}_t = \{-e_j, +e_j\}$. For the privacy lower bound, set $\Delta = 1/\sqrt{d}$ (maximizing $\|\theta\|_2 \le 1$); flipping $\theta_j$ changes rewards only on rounds of coordinate $j$, with per-round coupling difference probability $q_j = \Delta = 1/\sqrt{d}$ and mismatch regret $2\Delta = 2/\sqrt{d}$. Over the first $m_j < M_j$ rounds of coordinate $j$:
- Under $\rho$-zCDP-JDP, set $M_j \triangleq \min\bigl(T/d,\; \lfloor \frac{\sqrt{d}}{\sqrt{2\rho}} \rfloor\bigr)$. Since $T/d \ge \frac{\sqrt{d}}{\sqrt{2\rho}} \ge 2\sqrt{d} \ge 2$, we have $M_j = \lfloor \frac{\sqrt{d}}{\sqrt{2\rho}} \rfloor \ge \frac{\sqrt{d}}{2\sqrt{2\rho}}$, giving regret per coordinate $\ge \frac{1}{2} M_j \cdot 2\Delta \cdot \frac{1}{2} = \frac{M_j}{2\sqrt{d}} \ge \frac{1}{4\sqrt{2\rho}}$, and summed over $d$ coordinates $\ge \frac{d}{4\sqrt{2\rho}}$.
- Under $(\varepsilon, \delta)$-JDP, set $M_j \triangleq \min\bigl(T/d,\; \lfloor \frac{k_0 + 1}{4 q_j} \rfloor\bigr)$. On the first branch ($M_j = T/d$), the horizon hypothesis $T/d \ge \frac{\sqrt{d}}{20(\varepsilon+\delta)}$ gives total regret $\ge d \cdot \frac{1}{2} M_j \cdot \frac{2}{\sqrt{d}} \cdot \frac{1}{4} = \frac{\sqrt{d} M_j}{4} \ge \frac{d}{80(\varepsilon+\delta)} \ge \frac{d}{160(\varepsilon+\delta)}$. On the second branch ($M_j = \lfloor \frac{(k_0+1)\sqrt{d}}{4} \rfloor$), since $k_0 + 1 > \frac{1}{5(\varepsilon+\delta)} \ge 4$, we have $\frac{(k_0+1)\sqrt{d}}{4} \ge \sqrt{d} \ge 1$, so $M_j \ge \frac{(k_0+1)\sqrt{d}}{8} \ge \frac{\sqrt{d}}{40(\varepsilon+\delta)}$, giving total regret $\ge \frac{\sqrt{d} M_j}{4} \ge \frac{d}{160(\varepsilon+\delta)}$.
- For the statistical term, set $\Delta \triangleq \sqrt{\frac{d}{12 T}}$. Since $T \ge \frac{d^2}{3}$, we have $\|\theta\|_2 = \sqrt{d}\Delta = \frac{d}{\sqrt{12 T}} \le \frac{1}{2} < 1$ (so $\theta \in B_2^d(1)$ and $\Delta \le \frac{1}{2}$). Flipping $\theta_j$ alters rewards only on the $T/d$ rounds of coordinate $j$, each contributing KL at most $\frac{\Delta^2}{3/16} = \frac{16\Delta^2}{3} \le 6\Delta^2$. Thus total KL is at most $\frac{T}{d} \cdot 6\Delta^2 = \frac{1}{2}$, so Pinsker's inequality gives $\mathrm{TV}(\mathbb{P}_\theta, \mathbb{P}_{\theta^{(j)}}) \le \sqrt{\frac{1}{4}} = \frac{1}{2}$. Summing over $d$ coordinates and $T/d$ rounds per coordinate gives $\sup_\theta \mathbb{E}_\theta[R_T] \ge \frac{1}{2}\cdot d \cdot \frac{T}{d} \cdot 2\Delta \cdot \frac{1}{2} = \frac{1}{2}T\Delta = \frac{\sqrt{dT}}{4\sqrt{3}}$. $\square$

---

## 6. Proposition 4: Harmonic Prediction-Error Bound Under a Realized Eigenvalue Floor

Theorem 1 resolves **Q3** on the $T$-dependence side: **zero** stochasticity, margin, or diversity assumption is needed to achieve JDP for free. Earlier, Azize and Basu (IEEE SaTML 2024, Theorem 5 & Appendix G) leveraged a realized Gram-matrix eigenvalue floor to achieve an additive privacy penalty for public stochastic contexts. Proposition 4 isolates the exact **harmonic privacy-induced prediction-error bound** under such a realized eigenvalue floor on the *played* Gram matrices $V_t$ (note that an eigenvalue floor on the *played* Gram matrix $V_t = \sum_{s=1}^{t-1} a_s a_s^\top$ is an additional trajectory-level assumption, not an automatic consequence of isotropic candidate sets without a separate diversity/margin argument).

### Proposition 4 (Harmonic Privacy-Induced Prediction-Error Bound Under a Realized Eigenvalue Floor)
Suppose a private ridge estimator produces iterates $\tilde{V}_t = V_t + \lambda_{\mathrm{priv}} I_d + N_t$ and $\tilde{u}_t = u_t + \xi_t$ satisfying $\|N_t\|_{\mathrm{op}} \le \Lambda_{\mathrm{priv}}$, $\lambda_{\mathrm{priv}} = 2\Lambda_{\mathrm{priv}} > 0$, and $\|\xi_t\|_2 \le \Xi_{\mathrm{priv}}$ on an event $\mathcal{G}$, and suppose on $\mathcal{G}$ the realized Gram matrices $V_t = \sum_{s=1}^{t-1} a_s a_s^\top$ satisfy the **eigenvalue floor**
$$\lambda_{\min}(V_t) \ge \kappa (t - 1) \qquad \forall t \in \{t_0 + 1, \dots, T\}$$
for some $\kappa \in (0, 1/d]$ and burn-in $t_0 \ge 1$. Then on $\mathcal{G}$, the cumulative **privacy-induced prediction error** over all $t \in [T]$ satisfies
$$\sum_{t=1}^T \min\!\left(2S,\; \bigl|\langle a_t, \tilde{V}_t^{-1}(\xi_t - (\lambda_{\mathrm{priv}} I_d + N_t)\theta^\star)\rangle\bigr|\right) \le 2 S t_0 + \frac{\Xi_{\mathrm{priv}} + 3\Lambda_{\mathrm{priv}} S}{\kappa}\ln\!\left(1 + \frac{\kappa T}{\Lambda_{\mathrm{priv}}}\right).$$

*Proof.* On $\mathcal{G}$, $\tilde{V}_t = V_t + (2\Lambda_{\mathrm{priv}} I_d + N_t) \succeq V_t + \Lambda_{\mathrm{priv}} I_d \succ 0$. For every $t \ge t_0 + 1$, $\lambda_{\min}(\tilde{V}_t) \ge \Lambda_{\mathrm{priv}} + \kappa(t - 1)$. Using $\|a_t\|_2 \le 1$, $\|2\Lambda_{\mathrm{priv}} I_d + N_t\|_{\mathrm{op}} \le 3\Lambda_{\mathrm{priv}}$, and $\|\theta^\star\|_2 \le S$:
$$\bigl|\langle a_t, \tilde{V}_t^{-1}(\xi_t - (\lambda_{\mathrm{priv}} I_d + N_t)\theta^\star)\rangle\bigr| \le \|a_t\|_2 \|\tilde{V}_t^{-1}\|_{\mathrm{op}}\bigl(\|\xi_t\|_2 + 3\Lambda_{\mathrm{priv}} S\bigr) \le \frac{\Xi_{\mathrm{priv}} + 3\Lambda_{\mathrm{priv}} S}{\Lambda_{\mathrm{priv}} + \kappa(t - 1)}.$$
For $t \le t_0$, each term is bounded by $2S$. For $t \ge t_0 + 1$, monotonicity of $x \mapsto \frac{1}{\Lambda_{\mathrm{priv}} + \kappa x}$ gives the exact integral upper bound
$$\sum_{t = t_0 + 1}^T \frac{1}{\Lambda_{\mathrm{priv}} + \kappa(t - 1)} \le \int_0^T \frac{dx}{\Lambda_{\mathrm{priv}} + \kappa x} = \frac{1}{\kappa}\ln\!\left(1 + \frac{\kappa T}{\Lambda_{\mathrm{priv}}}\right).$$
(Check: for $t \ge 2$, $\frac{1}{\Lambda_{\mathrm{priv}} + \kappa(t-1)} \le \int_{t-2}^{t-1} \frac{dx}{\Lambda_{\mathrm{priv}} + \kappa x}$, and summing $t = t_0 + 1 \dots T$ with $t_0 \ge 1$ is bounded by $\int_0^{T-1} \le \int_0^T$.) Multiplying by $\Xi_{\mathrm{priv}} + 3\Lambda_{\mathrm{priv}} S$ and adding $2 S t_0$ yields the stated inequality. $\square$

*Remark 4.1 (Implied Dimension Scaling vs. Multi-Scale Preconditioning).* Proposition 4 is a deterministic-on-$\mathcal{G}$ prediction-error bound (converting it into an end-to-end private regret theorem additionally requires specifying a concrete continual-release or frozen-epoch mechanism achieving $(\Lambda_{\mathrm{priv}}, \Xi_{\mathrm{priv}})$ with high probability, handling any burn-in $t_0$, and bounding the frozen-vs-current Gram ratio). In regimes where a private mechanism attains $\Lambda_{\mathrm{priv}}, \Xi_{\mathrm{priv}} = \widetilde{O}(\sqrt{d/\rho})$ (resp. $\widetilde{O}(d^2/\varepsilon)$ for pure DP) and $\kappa = \Theta(1/d)$, the harmonic bound scales as $\widetilde{O}(d^{3/2}/\sqrt{\rho})$ (resp. $\widetilde{O}(d^3/\varepsilon)$)—explaining both why diversity lowers the additive $d$-exponent relative to Theorem 1 and why un-whitened single-scale analysis breaks down as $\kappa \to 0$ on anisotropic instances like Theorem 2.

---

## 7. Scope and Remaining Open Questions

### What Is Resolved
1. **Q2 & AdaC-OFUL Question (Affirmative — Pure $\varepsilon$-JDP Novelty + Centered Bucketed Binary-Tree-Free Design):** Theorem 1 establishes **JDP for free** (polylog($T$) additive privacy cost) under fixed-stream JDP privacy (Definition 1.1) and fully adaptive regret contexts (with enlarged-filtration subgaussian noise) simultaneously across **$\rho$-zCDP-JDP**, **$(\varepsilon, \delta)$-JDP**, and **pure $\varepsilon$-JDP ($\delta = 0$)** using binary-tree-free centered bucketed `PMS-AdaC-OFUL`. While concurrent preprints by Saha et al. (`arXiv:2611.40126`, binary-tree zCDP oracle) and Zhou (`arXiv:2612.04644`, continuous-weight rare switching) establish approximate $(\varepsilon, \delta)$-JDP for free, neither proves pure $\varepsilon$-JDP ($\delta = 0$) for free or uses our centered bucketed release.
2. **Un-Whitened Surrogate Bottleneck (Theorem 2):** Proves exact $\sqrt{2d\lambda T}$ and $\sqrt{d\lambda T/2}$ lower bounds for deterministic un-whitened ridge-LinUCB on unit-scale anisotropic arms (Theorem 2(a)) and an unconditional stopping-time $\Omega(\min\{T, \sqrt{\min(\lambda,\sigma_\xi)T}\})$ lower bound for fresh-noise rare-switching un-whitened LinUCB at $d = 2$ (Theorem 2(b)).
3. **Q1 (Direct Bounded-Action JDP Coupling Lower Bounds & Large-$T$ Matching):** Theorem 3 gives direct bounded-action JDP sequential-coupling lower bounds across all three privacy regimes (including $K = 2$ bounded round-robin), matching Theorem 1 up to $\mathrm{polylog}(T)$ for fixed $(S, \sigma)$ whenever $T \ge \widetilde{\Omega}(d^4/\rho)$ (under $\rho$-zCDP-JDP) or $T \ge \widetilde{\Omega}(d^7/\varepsilon^2)$ (under pure $\varepsilon$-JDP).
4. **Q3:** Theorem 1 proves no context-generation assumption beyond $\|a\|_2 \le 1$ is needed for JDP for free, and Proposition 4 quantifies the exact harmonic privacy prediction-error improvement under a realized Gram eigenvalue floor.

### Remaining Open Questions
1. **Tight dimension exponent and polylog($T$) exponent of the additive privacy term under adversarial contexts:** Between Theorem 3's lower bound $\Omega(d/\sqrt{\rho})$ (resp. $\Omega(d/\varepsilon)$) and Theorem 1's upper bound $O((d^3\log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T)/\sqrt{\rho})$ (resp. $O((d^{9/2}\log^{7/2} T + d^{7/2}\log^{9/2} T + d^{5/2}\log^{11/2} T)/\varepsilon)$), closing the $\mathrm{poly}(d)$ and $\mathrm{polylog}(T)$ gaps in the small-horizon / strong-privacy regime remains open.
2. **Sharp $\delta$-dependence in $(\varepsilon, \delta)$-JDP:** Theorem 1 pays $\sqrt{\log(1/\delta)}$ in the additive privacy term while Theorem 3 (and He et al. 2022, Prop. 4.3) gives $\Omega(d/(\varepsilon + \delta))$. Whether a fingerprinting-code lower bound forces a super-constant $\delta$-factor in the additive privacy regret for $\delta \ll 1/T$ remains open.
3. **Eliminating the extra $\sqrt{\log T}$ factor in the statistical term:** Theorem 1 achieves $O(d\sqrt{T}\log^{3/2} T)$ vs. non-private OFUL's $O(d\sqrt{T}\log T)$ (and $\Omega(d\sqrt{T})$). Removing the extra $\sqrt{\log T}$ factor from bucket-level Cauchy–Schwarz remains open.
