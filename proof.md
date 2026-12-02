# Refutation of Grünwald & Kotłowski (COLT 2011, Question 2): Exact Individual Risk Concentration and Universal Realizability for Countable-Model Bayesian Log-Loss Predictors

## 1. Official Target Problem and Verbatim Statement

- **Official Publication:** Peter D. Grünwald and Wojciech Kotłowski, *"Bounds on Individual Risk for Log-loss Predictors"*, **Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011)**, JMLR Workshop and Conference Proceedings, Vol. 19 (2011), pp. 813–816.
- **Official PMLR Page:** `https://proceedings.mlr.press/v19/grunwald11b.html`
- **Official PMLR PDF:** `https://proceedings.mlr.press/v19/grunwald11b/grunwald11b.pdf`

### Verbatim Problem Setup and Questions (PMLR 19:813–816)

Let $\mathcal{X}$ be a sample space and $\mathcal{M}$ a model (reference set of probability distributions on $\mathcal{X}$). Data $X_1, X_2, \dots \stackrel{\text{i.i.d.}}{\sim} P^*$ are drawn from an unknown true distribution $P^* \in \mathcal{M}$. For any sequential prediction strategy $\hat{P}(\cdot \mid x^n)$ (where $x^n = (x_1, \dots, x_n) \in \mathcal{X}^n$), we define the **individual risk** (or instantaneous redundancy) at sample size $n$ directly as the expected conditional KL divergence / expected log-density ratio:
$$\mathrm{RISK}_n(\hat{P}, P^*) := \mathbb{E}_{X^n \sim (P^*)^{\otimes n}}\!\left[D_{\mathrm{KL}}\!\left(P^*(\cdot) \,\big\|\, \hat{P}(\cdot \mid X^n)\right)\right] = \mathbb{E}_{X^{n+1} \sim (P^*)^{\otimes(n+1)}}\!\left[\log\frac{dP^*}{d\hat{P}(\cdot \mid X^n)}(X_{n+1})\right],$$
which coincides with the expected excess log-loss $\mathbb{E}_{X^{n+1} \sim (P^*)^{\otimes(n+1)}}[-\log \hat{P}(X_{n+1} \mid X^n)] - \mathbb{E}_{X \sim P^*}[-\log P^*(X)]$ of Grünwald & Kotłowski (p. 814) whenever $P^*$ has finite Shannon entropy, while remaining unconditionally well-defined even when $P^*$ has infinite Shannon entropy (as in Theorem 4 below).
(Throughout, $\log$ denotes the natural logarithm; using any other base $b > 1$ scales both $\mathrm{RISK}_n$ and $-\log W(P^*)$ by the same factor $1/\ln b$ and leaves every theorem invariant.)

When $\mathcal{M}$ is countable and $\hat{P}$ is the **Bayesian predictive distribution** based on a prior $W$ on $\mathcal{M}$ with $W(P^*) > 0$, denote the $n$-fold joint marginal mixture by
$$M_n := \sum_{P \in \mathcal{M}} W(P) P^{\otimes n}, \qquad \hat{P}(\cdot \mid x^n) := \sum_{P \in \mathcal{M}} W(P \mid x^n) P(\cdot)$$
(equivalently $\hat{P}(x_{n+1} \mid x^n) = M_{n+1}(x^{n+1}) / M_n(x^n)$ for discrete laws, with posterior weights $W(P \mid x^n) := W(P) \frac{dP^{\otimes n}}{dM_n}(x^n)$). Then the cumulative risk satisfies the classical individual-sequence regret bound (p. 814):
$$\sum_{i=0}^{n} \mathrm{RISK}_i(\hat{P}, P^*) = D_{\mathrm{KL}}\!\left((P^*)^{\otimes(n+1)} \,\big\|\, M_{n+1}\right) \le -\log W(P^*),$$
and in particular $\sum_{i=1}^{n} \mathrm{RISK}_i(\hat{P}, P^*) \le -\log W(P^*)$.

Grünwald and Kotłowski (COLT 2011, p. 814) pose two explicit open questions for the Bayesian predictive distribution $\hat{P}$:

> **Question 1:** *"When the model is a $k$-parameter exponential family, is a bound of the form $\frac{k}{2n} + O(1/n^2)$ possible?"*
>
> **Question 2:** *"When the model is countably infinite, is it possible to obtain a bound on the individual risk of the form $\frac{-\log W(P^*)}{n^\gamma}$ for some $\gamma > 0$ (preferrably $\gamma \ge 1$)?"*

Furthermore, in Section *"4. Decreasing risk!?"* (pp. 815–816), they note that while small non-monotonicity can occur at $n=1 \to 2$ for Bernoulli($1/2$) under a uniform prior, *"Still, no examples are known of substantially increasing risk at large $n$. Thus, maybe one might prove that some tight enough upper bound on the risk is still decreasing..."*

---

## 2. Summary of Main Results and Honest Scope

We **decisively refute Question 2 for arbitrary admissible priors** (i.e., no universal power-law bound of the form $C(-\log W(P^*))/n^\gamma$ holds across all countably infinite models $\mathcal{M} \ni P^*$ and admissible priors $W$ with $W(P^*) > 0$) and **decisively refute the large-$n$ near-monotonicity heuristic of Section 4**, using an elementary finite-field linear-regression / parity-masking construction over $\mathbb{F}_q^d$.

> **Important quantifier remark (arbitrary admissible priors vs. model-tailored priors):** If one instead fixes an arbitrary countable family $\mathcal{M} = \{P_1, P_2, \dots\}$ of pairwise distinct laws first and is permitted to **choose** a specially engineered prior $W$ depending on the pairwise Hellinger affinities $\rho_{ij} = \int \sqrt{dP_i\, dP_j} < 1$ of $\mathcal{M}$, then selecting positive weights with $\sqrt{w_j} \propto 2^{-j} \min_{i < j}(1 - \rho_{ij})$ (with the empty minimum at $j = 1$ equal to $1$) yields by posterior dominance $\mathrm{RISK}_n(\hat{P}, P_i) \le 2\sum_{j \ne i} \sqrt{w_j / w_i}\,\rho_{ij}^n = o(1/n)$ for every fixed $i$ (since $n \rho^n \le (1-\rho)^{-1}$ allows dominated convergence). Accordingly, our results refute any power-law guarantee for **arbitrary admissible priors**, and each asymptotic lower bound in Theorems 2–4 applies to the constructed fixed model $\mathcal{M}$ and prior $W$ (with prescribed $W(P^*) = w_0$).

1. **Theorem 1 (Exact Finite-Model Formula, Total Budget Concentration, and Exponential Non-Monotonicity at Arbitrarily Large $n$):**
   For every prime power $q \ge 2$, every integer $d \ge 1$, and every prior mass $w_0 = W(P^*) \in (0, 1)$, we construct an explicit finite i.i.d. model $\mathcal{M}_{q, d}$ of size $q^d + 1$ on the finite alphabet $\mathcal{X}_{q, d} = \mathbb{F}_q^d \times \mathbb{F}_q$ with $P^* = \mathrm{Unif}(\mathcal{X}_{q, d}) \in \mathcal{M}_{q, d}$ and derive the **exact closed-form formula** for $\mathrm{RISK}_n(\hat{P}, P^*)$ for every $n \ge 0$. As $q \to \infty$ (for fixed $d$ and $w_0$):
   $$\lim_{q \to \infty} \mathrm{RISK}_d(\hat{P}, P^*) = -\log W(P^*), \qquad \lim_{q \to \infty} \sum_{n \ne d} \mathrm{RISK}_n(\hat{P}, P^*) = 0.$$
   Thus **100% of the cumulative risk budget $-\log W(P^*)$ can concentrate into a single sample size $n = d$** at arbitrarily large $d$, while for all $0 \le n \le d$, $\mathrm{RISK}_n(\hat{P}, P^*) \le q^{-(d - n)}(-\log w_0 + e^{-1})$. This refutes any universal bound $\mathrm{RISK}_n(\hat{P}, P^*) \le C(-\log W(P^*)) / n^\gamma$ (for any $\gamma > 0$, $C > 0$) across finite or countable models with arbitrary admissible priors, and exhibits an arbitrarily large exponential upward jump in $\mathrm{RISK}_n$ at arbitrarily large $n$.

2. **Theorem 2 (Coordinatewise Domination of Every Sub-Budget Sequence on a Single Fixed Countably Infinite Model and Prior):**
   On $\mathcal{X} = \{0, 1\}^{\mathbb{N}}$ with $P^* = \mathrm{Bern}(1/2)^{\otimes \mathbb{N}}$ (measure-theoretically isomorphic to $([0, 1], \mathcal{B}([0, 1]), \mathrm{Leb})$ with $P^* = \mathrm{Unif}([0, 1])$ and every $Q \in \mathcal{M}$ having a bounded piecewise-constant Lebesgue density), for **any** $w_0 \in (0, 1)$ and **any** nonnegative sequence $(v_n)_{n=1}^\infty$ satisfying $\sum_{n=1}^\infty v_n < -\log w_0$, there exists a **single fixed countably infinite** i.i.d. model $\mathcal{M} \ni P^*$ and prior $W$ with $W(P^*) = w_0$ such that
   $$\mathrm{RISK}_n(\hat{P}, P^*) \ge v_n \qquad \text{for every } n \ge 1.$$
   Consequently (**Corollary 2.1**), for every positive sequence $\varepsilon_n \to 0$ (no matter how slowly decaying), there is a single fixed countably infinite model $\mathcal{M} \ni P^*$ and prior $W$ with $W(P^*) = w_0$ satisfying $\mathrm{RISK}_n(\hat{P}, P^*) > \varepsilon_n$ for infinitely many $n$; in particular, for that constructed model and prior, $\limsup_{n \to \infty} n^\gamma \mathrm{RISK}_n(\hat{P}, P^*) / (-\log W(P^*)) = +\infty$ for **every** $\gamma > 0$. Thus Theorem 2 establishes **coordinatewise domination of every nonnegative sequence strictly below the cumulative risk budget** $-\log W(P^*)$.

3. **Theorem 3 (Refutation Persists Under Strictly Positive Equivalent Densities / Finite KL Divergence Everywhere):**
   Using convex mixtures $\tilde{Q}_{k, s} = (1 - \beta_k) P^* + \beta_k Q_{k, s}$ with $\beta_k = 1 - 1/q_k \in (0, 1)$, we prove that even when **every** $Q \in \mathcal{M}$ is mutually absolutely continuous with $P^*$ (strictly positive density everywhere on $[0, 1]$, so $D_{\mathrm{KL}}(P^* \| Q) < \infty$ and $D_{\mathrm{KL}}(Q \| P^*) < \infty$ for all $Q \in \mathcal{M}$), for any $w_0 \in (0, 1)$ and any $\varepsilon_n \to 0$ there exists a single fixed countably infinite model $\mathcal{M} \ni P^*$ and prior $W$ with $W(P^*) = w_0$ satisfying $\mathrm{RISK}_{d_k}(\hat{P}, P^*) > \varepsilon_{d_k}$ for infinitely many $k$.

4. **Theorem 4 (Refutation on a Purely Discrete Countable Alphabet $\mathcal{X} \cong \mathbb{N}$ for All $\gamma > 1/2$, Including $\gamma \ge 1$):**
   On a purely discrete countable sample space $\mathcal{X} = \bigsqcup_{k=1}^\infty (\{k\} \times \mathbb{F}_{q_k}^{d_k} \times \mathbb{F}_{q_k}) \cong \mathbb{N}$ (probability mass functions only), for any $w_0 \in (0, 1)$ we construct a single fixed countably infinite model $\mathcal{M} \ni P^*$ and prior $W$ with $W(P^*) = w_0$ such that for every $\gamma > 1/2$ (including the authors' target regime $\gamma \ge 1$),
   $$\limsup_{n \to \infty} \frac{n^\gamma \, \mathrm{RISK}_n(\hat{P}, P^*)}{-\log W(P^*)} = +\infty.$$

### Transparent Scope & Remaining Open Parts
- **Question 1** of Grünwald & Kotłowski (COLT 2011) — whether a non-asymptotic bound $\mathrm{RISK}_n(\hat{P}, P^*) = \frac{k}{2n} + O(1/n^2)$ holds for a $k$-parameter exponential family — is **outside the scope of this work** (note that classical second-order Bayesian predictive asymptotics for regular finite-dimensional models already exist; see e.g. Komaki, *Biometrika* 83:299–313, 1996).
- **Refined Open Sub-Questions for Question 2:**
  1. *Uniformly bounded density ratios:* In Theorem 3, every pair $(P, Q) \in \mathcal{M}^2$ has finite density ratio $\sup_x (dP/dQ)(x) < \infty$, but the global density ratio $\sup_{x \in \mathcal{X},\, P, Q \in \mathcal{M}} (dP/dQ)(x)$ is unbounded (already on a single smoothed block $k$, distinct alternatives $\tilde{Q}_{k,s}$ and $\tilde{Q}_{k,s'}$ attain ratio $(q_k - 1 + 1/q_k)/(1/q_k) = q_k^2 - q_k + 1$, while $P^*$ vs. $\tilde{Q}_{k,s}$ attains ratio $q_k$). Whether a uniform global bound $\sup_{x, P, Q \in \mathcal{M}} (dP/dQ)(x) \le B < \infty$ (the hypothesis used by Zhang (2006) for 2-part MDL) yields $\mathrm{RISK}_n(\hat{P}, P^*) = O(-\log W(P^*)/n)$ for the Bayesian predictive distribution under arbitrary priors remains open.
  2. *Single fixed model on a discrete countable alphabet $\mathcal{X} = \mathbb{N}$ for $0 < \gamma \le 1/2$:* Theorem 1 refutes every $\gamma > 0$ uniformly across finite alphabets and finite models, and Theorems 2–3 refute every $\gamma > 0$ on a single fixed countable model over $[0, 1]$, while Theorem 4 refutes every $\gamma > 1/2$ on a single fixed countable model over $\mathcal{X} \cong \mathbb{N}$. Closing $0 < \gamma \le 1/2$ for a single fixed model on $\mathcal{X} = \mathbb{N}$ remains open.
- **Prior-art honesty:** To the best of our search across PMLR, OpenAlex (including all forward citations of Grünwald & Kotłowski 2011), arXiv, COLT, NeurIPS, ICML, and surveys of learning-curve monotonicity through December 2026 (see `prior-art.json`), no published refutation of Grünwald & Kotłowski (2011) Question 2 using this finite-field construction or proving coordinatewise sub-budget realizability was found. (The 1997 Catoni preprint was not directly inspected and comprehensive rStation coverage remains unverified.)

---

## 3. Preliminary Lemmas

### Lemma 1 (Properties of the Spike KL Function $\Phi_q$)
For any integer $q \ge 2$ and $\alpha \in [0, 1)$, let $[q] := \{0, 1, \dots, q-1\}$ be a $q$-symbol alphabet (specializing to $\mathbb{F}_q$ when $q$ is a prime power), and let $\nu_{q, \alpha}$ be the probability distribution on $[q]$ defined by $\nu_{q, \alpha}(y^*) = \frac{1-\alpha}{q} + \alpha = \frac{1 + (q-1)\alpha}{q}$ for a distinguished $y^* \in [q]$ and $\nu_{q, \alpha}(y) = \frac{1-\alpha}{q}$ for all $y \ne y^*$. Define
$$\Phi_q(\alpha) := D_{\mathrm{KL}}\!\left(\mathrm{Unif}([q]) \,\|\, \nu_{q, \alpha}\right) = -\frac{1}{q}\log\!\left(1 + (q - 1)\alpha\right) - \left(1 - \frac{1}{q}\right)\log(1 - \alpha).$$
Then for all integers $q \ge 2$ and all $\alpha \in (0, 1)$:
1. *(Exact rearrangement & lower bound):*
   $$\Phi_q(\alpha) = -\log(1 - \alpha) - \frac{1}{q}\log\!\left(\frac{1 + (q - 1)\alpha}{1 - \alpha}\right) > -\log(1 - \alpha) - \frac{1}{q}\log\!\left(\frac{q}{1 - \alpha}\right).$$
2. *(Upper bound):* $\Phi_q(\alpha) \le -\log(1 - \alpha)$.
3. *(Strict monotonicity):* $\Phi_q'(\alpha) = \frac{(q - 1)\alpha}{(1 - \alpha)(1 + (q - 1)\alpha)} > 0$, so $\Phi_q$ is strictly increasing on $[0, 1)$ with $\Phi_q(0) = 0$.
4. *(Pinsker quadratic lower bound):* $\Phi_q(\alpha) \ge 2\left(1 - \frac{1}{q}\right)^2 \alpha^2$.

**Proof.**
By direct expansion,
$$D_{\mathrm{KL}}\!\left(\mathrm{Unif}([q]) \,\|\, \nu_{q, \alpha}\right) = \frac{1}{q}\log\frac{1/q}{(1+(q-1)\alpha)/q} + \frac{q-1}{q}\log\frac{1/q}{(1-\alpha)/q} = -\frac{1}{q}\log(1+(q-1)\alpha) - \left(1 - \frac{1}{q}\right)\log(1-\alpha).$$
For (1), writing $-\left(1 - \frac{1}{q}\right)\log(1-\alpha) = -\log(1-\alpha) + \frac{1}{q}\log(1-\alpha)$ gives the exact identity, and $1 + (q-1)\alpha = q - (q-1)(1-\alpha) < q$ gives the strict lower bound.
For (2), $1 + (q-1)\alpha > 1$ implies $-\frac{1}{q}\log(1+(q-1)\alpha) < 0$, and $1 - \frac{1}{q} < 1$ with $-\log(1-\alpha) > 0$ gives $\Phi_q(\alpha) < -\log(1-\alpha)$.
For (3), differentiating yields
$$\Phi_q'(\alpha) = \frac{q-1}{q}\left(\frac{1}{1-\alpha} - \frac{1}{1+(q-1)\alpha}\right) = \frac{q-1}{q}\cdot\frac{q\alpha}{(1-\alpha)(1+(q-1)\alpha)} = \frac{(q-1)\alpha}{(1-\alpha)(1+(q-1)\alpha)} > 0.$$
For (4), the total variation distance between $\mathrm{Unif}([q])$ and $\nu_{q, \alpha}$ is $\mathrm{TV}(\mathrm{Unif}([q]), \nu_{q, \alpha}) = \nu_{q,\alpha}(y^*) - \frac{1}{q} = \alpha\left(1 - \frac{1}{q}\right)$, so Pinsker's inequality $D_{\mathrm{KL}}(P \| Q) \ge 2\,\mathrm{TV}(P, Q)^2$ yields $\Phi_q(\alpha) \ge 2\left(1 - \frac{1}{q}\right)^2 \alpha^2$. $\blacksquare$

---

### Lemma 2 (Rank Distribution and Linear Independence Over $\mathbb{F}_q^d$)
Let $q \ge 2$ be a prime power and $d \ge 1$ an integer. Let $U_1, \dots, U_n \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\mathbb{F}_q^d)$, and define
$$p_{q, d, n}(r) := \Pr\!\left(\dim \mathrm{span}_{\mathbb{F}_q}(U_1, \dots, U_n) = r\right), \qquad r \in \{0, 1, \dots, \min(n, d)\}.$$
Then:
1. $p_{q, d, 0}(0) = 1$, and for all $n \ge 0$ and $0 \le r \le d$:
   $$p_{q, d, n+1}(r) = q^{r - d}\, p_{q, d, n}(r) + \left(1 - q^{r - 1 - d}\right) p_{q, d, n}(r - 1)$$
   (with the convention $p_{q, d, n}(-1) = 0$).
2. For all $1 \le k \le d$, the probability that $U_1, \dots, U_k$ are linearly independent over $\mathbb{F}_q$ is
   $$p_{q, d, k}(k) = \prod_{i=0}^{k-1} \left(1 - q^{i - d}\right).$$
3. For every $q \ge 2$ and $1 \le k \le d$:
   $$1 - p_{q, d, k}(k) \le \sum_{i=0}^{k-1} q^{i - d} < \frac{q^{k - d}}{q - 1} \le \frac{1}{q - 1}.$$
   In particular, for $q \ge 3$, $p_{q, d, k}(k) > 1 - \frac{1}{q - 1}$; and for $q = 2$ and all $d \ge 1$,
   $$p_{2, d, d}(d) = \prod_{j=1}^d \left(1 - 2^{-j}\right) > \frac{147}{512} > \frac{2}{7}.$$

**Proof.**
(1)–(2): Any $r$-dimensional subspace $V \subseteq \mathbb{F}_q^d$ has $|V| = q^r$, so an independent uniform vector $U_{n+1} \in \mathbb{F}_q^d$ falls inside $V$ with probability $q^r / q^d = q^{r-d}$ (keeping dimension $r$) and outside $V$ with probability $1 - q^{r-d}$ (increasing dimension to $r+1$). Inducting on $n$ gives (1), and specializing to $r = n = k \le d$ gives (2).

(3): By the elementary Weierstrass inequality $\prod_{i=1}^m (1 - a_i) \ge 1 - \sum_{i=1}^m a_i$ (valid for all $a_i \in [0, 1]$ by induction: $(1 - S)(1 - a) = 1 - S - a + Sa \ge 1 - (S + a)$),
$$1 - p_{q, d, k}(k) \le \sum_{i=0}^{k-1} q^{i - d} = q^{k - 1 - d} \sum_{m=0}^{k-1} q^{-m} < q^{k - 1 - d} \cdot \frac{1}{1 - q^{-1}} = \frac{q^{k - d}}{q - 1} \le \frac{1}{q - 1}.$$
For $q = 2$: direct check gives $p_{2, 1, 1}(1) = \frac{1}{2} = \frac{256}{512}$, $p_{2, 2, 2}(2) = \frac{3}{8} = \frac{192}{512}$, $p_{2, 3, 3}(3) = \frac{21}{64} = \frac{168}{512}$; and for $d \ge 4$,
$$p_{2, d, d}(d) = \frac{21}{64} \prod_{j=4}^d (1 - 2^{-j}) \ge \frac{21}{64}\left(1 - \sum_{j=4}^d 2^{-j}\right) > \frac{21}{64}\left(1 - \frac{1}{8}\right) = \frac{147}{512} > \frac{2}{7}$$
since $147 \times 7 = 1029 > 1024 = 512 \times 2$. $\blacksquare$

---

## 4. Theorem 1: Exact Finite-Model Risk Formula, Budget Concentration, and Exponential Non-Monotonicity

### Construction $\mathcal{M}_{q, d}$
Fix a prime power $q \ge 2$, an integer $d \ge 1$, and a prior mass $w_0 \in (0, 1)$, and set $w := 1 - w_0 \in (0, 1)$.
Let $\mathcal{X}_{q, d} := \mathbb{F}_q^d \times \mathbb{F}_q$ (a finite alphabet of size $q^{d+1}$). Define the finite i.i.d. model $\mathcal{M}_{q, d} := \{P^*\} \cup \{Q_s : s \in \mathbb{F}_q^d\}$ of size $q^d + 1$:
- $P^*(u, y) := q^{-(d+1)}$ for all $(u, y) \in \mathbb{F}_q^d \times \mathbb{F}_q$ (uniform distribution).
- For each $s \in \mathbb{F}_q^d$, $Q_s(u, y) := q^{-d}\,\mathbf{1}\{y = \langle s, u \rangle\}$, where $\langle s, u \rangle := \sum_{m=1}^d s_m u_m \in \mathbb{F}_q$.

Define the prior $W$ on $\mathcal{M}_{q, d}$ by $W(P^*) := w_0 = 1 - w$ and $W(Q_s) := w q^{-d}$ for every $s \in \mathbb{F}_q^d$. Let $\hat{P}(\cdot \mid x^n)$ be the exact Bayesian predictive distribution.

### Theorem 1
For every prime power $q \ge 2$, every integer $d \ge 1$, every $w_0 = 1 - w \in (0, 1)$, and every $n \ge 0$:

1. *(Exact closed-form individual risk):*
   $$\mathrm{RISK}_n(\hat{P}, P^*) = \sum_{r=0}^{\min(n, d)} p_{q, d, n}(r)\, q^{-(n - r)}\, q^{-(d - r)}\, \Phi_q\!\left(\alpha_{q, w}(n - r)\right), \qquad \alpha_{q, w}(k) := \frac{w q^k}{1 - w + w q^k}.$$
2. *(Near-total budget concentration at $n = d$):*
   $$\mathrm{RISK}_d(\hat{P}, P^*) \ge p_{q, d, d}(d)\, \Phi_q(w).$$
   In particular, for every fixed $d \ge 1$ and $w_0 \in (0, 1)$,
   $$\lim_{q \to \infty} \mathrm{RISK}_d(\hat{P}, P^*) = -\log W(P^*), \qquad \lim_{q \to \infty} \sum_{n \ne d} \mathrm{RISK}_n(\hat{P}, P^*) = 0.$$
   Even for binary $q = 2$ and $w_0 = 1/2$, for **every** $d \ge 1$,
   $$\mathrm{RISK}_d(\hat{P}, P^*) > \frac{147}{512} \cdot \frac{1}{2}\log\frac{4}{3} > \frac{1}{25} > 0, \qquad \text{with } -\log W(P^*) = \log 2.$$
3. *(Exponential smallness before $n = d$ and arbitrarily large upward jumps at arbitrarily large $n$):*
   For all $0 \le n \le d$,
   $$\mathrm{RISK}_n(\hat{P}, P^*) \le q^{-(d - n)}\left(-\log w_0 + e^{-1}\right), \qquad \text{and exactly } \mathrm{RISK}_0(\hat{P}, P^*) = q^{-d} \Phi_q(w).$$
   Consequently, for every $n \ge 1$ and every gap $\Delta \ge 1$, choosing $d = n + \Delta$, $q = 2$, $w_0 = 1/2$ yields
   $$\frac{\mathrm{RISK}_{n + \Delta}(\hat{P}, P^*)}{\mathrm{RISK}_n(\hat{P}, P^*)} > \frac{\frac{147}{1024}\log(4/3)}{\log 2 + e^{-1}}\, 2^\Delta > \frac{2^\Delta}{26}.$$

### Proof of Theorem 1
Fix $n \ge 0$ and a sample $x^n = ((u_1, y_1), \dots, (u_n, y_n)) \in \mathcal{X}_{q, d}^n$. Let $A \in \mathbb{F}_q^{n \times d}$ be the matrix with rows $u_1^\top, \dots, u_n^\top$, and let $r := \mathrm{rank}(A) = \dim \mathrm{span}_{\mathbb{F}_q}(u_1, \dots, u_n) \in \{0, \dots, \min(n, d)\}$. Write $y = (y_1, \dots, y_n)^\top \in \mathbb{F}_q^n$.

For any $s \in \mathbb{F}_q^d$,
$$\frac{Q_s^{\otimes n}(x^n)}{(P^*)^{\otimes n}(x^n)} = \begin{cases} q^n & \text{if } As = y, \\ 0 & \text{otherwise.} \end{cases}$$
Let $S(x^n) := \{s \in \mathbb{F}_q^d : As = y\}$ be the set of consistent parameter vectors.
- **Case 1 ($y \notin \mathrm{im}(A)$, i.e. $S(x^n) = \emptyset$):**
  Every $Q_s$ has zero likelihood on $x^n$, so $W(P^* \mid x^n) = 1$ and $\hat{P}(\cdot \mid x^n) = P^*$. Thus $D_{\mathrm{KL}}(P^* \| \hat{P}(\cdot \mid x^n)) = 0$.
- **Case 2 ($y \in \mathrm{im}(A)$, i.e. $S(x^n) \ne \emptyset$):**
  Since $\dim \mathrm{im}(A) = r$ and $Y^n \sim \mathrm{Unif}(\mathbb{F}_q^n)$ independently of $A$, we have $\Pr(Y^n \in \mathrm{im}(A) \mid A) = q^r / q^n = q^{-(n-r)}$. Fix any $s_0 \in S(x^n)$; then $S(x^n) = s_0 + \ker(A)$, and by rank-nullity $|S(x^n)| = |\ker(A)| = q^{d - r}$. Therefore,
  $$\frac{M_n(x^n)}{(P^*)^{\otimes n}(x^n)} = (1 - w) + \sum_{s \in S(x^n)} w q^{-d} \cdot q^n = (1 - w) + w q^{n - r}.$$
  Hence the total posterior mass on $\{Q_s : s \in S(x^n)\}$ is $\alpha_{q, w}(n - r) = \frac{w q^{n - r}}{1 - w + w q^{n - r}}$, distributed uniformly across all $q^{d - r}$ vectors $s \in s_0 + \ker(A)$, while $W(P^* \mid x^n) = 1 - \alpha_{q, w}(n - r)$.

  Now condition on the next covariate $U_{n+1} = u \in \mathbb{F}_q^d$:
  - **Subcase 2a ($u \notin \mathrm{rowspace}(A) = \mathrm{span}(u_1, \dots, u_n)$):**
    Since $\mathrm{rowspace}(A) = \{v \in \mathbb{F}_q^d : \langle z, v \rangle = 0 \ \forall z \in \ker(A)\} = \ker(A)^\perp$ (both have dimension $r$ and $\mathrm{rowspace}(A) \subseteq \ker(A)^\perp$), $u \notin \mathrm{rowspace}(A)$ implies the linear functional $z \mapsto \langle z, u \rangle$ on $\ker(A)$ is nonzero, hence surjective onto $\mathbb{F}_q$. Its kernel in $\ker(A)$ has size $|\ker(A)| / q$, so as $s$ ranges uniformly over $s_0 + \ker(A)$, $\langle s, u \rangle$ is uniformly distributed on $\mathbb{F}_q$. Thus $\hat{P}(y' \mid u, x^n) = (1 - \alpha_{q, w}(n-r)) q^{-1} + \alpha_{q, w}(n-r) q^{-1} = q^{-1} = P^*(y' \mid u)$ for all $y' \in \mathbb{F}_q$, contributing $0$ to the KL divergence.
  - **Subcase 2b ($u \in \mathrm{rowspace}(A)$):**
    Since $U_{n+1} \sim \mathrm{Unif}(\mathbb{F}_q^d)$ independently of $X^n$, this event has conditional probability $q^r / q^d = q^{-(d - r)}$. For every $z \in \ker(A)$, $\langle z, u \rangle = 0$, so $\langle s, u \rangle = \langle s_0, u \rangle =: y^*(u)$ for **every** $s \in S(x^n)$. Hence $\hat{P}(\cdot \mid u, x^n) = \nu_{q, \alpha_{q, w}(n - r)}$ (with distinguished symbol $y^*(u)$), whose KL divergence from $\mathrm{Unif}(\mathbb{F}_q)$ is $\Phi_q(\alpha_{q, w}(n - r))$.

Taking the expectation over $U_{n+1}$, then over $Y^n \mid A$, and finally over $\mathrm{rank}(A) = r$ (with distribution $p_{q, d, n}(r)$) yields the exact identity (1).

For (2), keeping only the $r = d$ term at $n = d$ (all terms are nonnegative) gives $\mathrm{RISK}_d(\hat{P}, P^*) \ge p_{q, d, d}(d)\,\Phi_q(\alpha_{q, w}(0)) = p_{q, d, d}(d)\,\Phi_q(w)$. By Lemma 1(1) and Lemma 2(3), for $q \ge 3$:
$$\mathrm{RISK}_d(\hat{P}, P^*) \ge \left(1 - \frac{1}{q - 1}\right)\left(-\log w_0 - \frac{1}{q}\log\frac{q}{w_0}\right) \xrightarrow{q \to \infty} -\log w_0 = -\log W(P^*).$$
Since $\mathrm{RISK}_n \ge 0$ for all $n \ge 0$ and $\sum_{n=0}^\infty \mathrm{RISK}_n(\hat{P}, P^*) \le -\log W(P^*)$, it follows immediately that
$$0 \le \sum_{n \ne d} \mathrm{RISK}_n(\hat{P}, P^*) \le -\log W(P^*) - \mathrm{RISK}_d(\hat{P}, P^*) \xrightarrow{q \to \infty} 0.$$
For $q = 2$ and $w_0 = w = 1/2$, $\Phi_2(1/2) = -\frac{1}{2}\log(3/2) - \frac{1}{2}\log(1/2) = \frac{1}{2}\log\frac{4}{3}$, and by Lemma 2(3), $p_{2, d, d}(d) > \frac{147}{512}$, giving $\mathrm{RISK}_d(\hat{P}, P^*) > \frac{147}{1024}\log\frac{4}{3} > \frac{1}{25}$ (since $\log(4/3) > \frac{2}{7}$ and $\frac{147}{1024}\cdot\frac{2}{7} = \frac{42}{1024} > \frac{1}{25}$ as $42 \times 25 = 1050 > 1024$).

For (3), at $n = 0$ we have $p_{q, d, 0}(0) = 1$, so (1) gives $\mathrm{RISK}_0(\hat{P}, P^*) = q^{-d}\Phi_q(w)$. For any $0 \le n \le d$ and any $0 \le r \le n$, we have $q^{-(d-r)} \le q^{-(d-n)}$. Setting $k := n - r \ge 0$, Lemma 1(2) and $1 - \alpha_{q, w}(k) = \frac{w_0}{w_0 + w q^k} \ge w_0 q^{-k}$ yield
$$q^{-k}\Phi_q(\alpha_{q, w}(k)) \le q^{-k}\left(-\log(1 - \alpha_{q, w}(k))\right) \le q^{-k}\left(-\log w_0 + k\log q\right) \le -\log w_0 + e^{-1},$$
where we used $q^{-k} \le 1$ and $x e^{-x} \le e^{-1}$ for $x = k\log q \ge 0$. Summing over $r = 0, \dots, n$ with $\sum_r p_{q, d, n}(r) = 1$ gives $\mathrm{RISK}_n(\hat{P}, P^*) \le q^{-(d-n)}(-\log w_0 + e^{-1})$. Finally, substituting $q = 2$, $w_0 = 1/2$, $d = n + \Delta$ and using the certified rational brackets $\log(4/3) > \frac{2876}{10000}$, $\log 2 < \frac{6932}{10000}$, and $e^{-1} < \frac{3679}{10000}$ gives
$$\frac{\frac{147}{1024}\log(4/3)}{\log 2 + e^{-1}} > \frac{147 \times 2876}{1024 \times 10611} = \frac{422772}{10865664} > \frac{1}{26}$$
since $422772 \times 26 = 10992072 > 10865664$. $\blacksquare$

---

## 5. Theorem 2: Universal Realizability of Every Summable Sequence on a Single Countably Infinite Model

### Theorem 2 (Complete Refutation of Question 2)
Let $\mathcal{X} = \{0, 1\}^{\mathbb{N}}$ equipped with its product $\sigma$-algebra and fair-coin product measure $P^* = \mathrm{Bern}(1/2)^{\otimes \mathbb{N}}$ (equivalently, $\mathcal{X} = [0, 1]$ with Borel $\sigma$-algebra and $P^* = \mathrm{Unif}([0, 1])$).
Fix any prior mass $w_0 \in (0, 1)$ and **any** sequence of nonnegative real numbers $(v_n)_{n=1}^\infty$ such that
$$\sum_{n=1}^\infty v_n < -\log w_0.$$
Then there exists a **single fixed countably infinite** i.i.d. model $\mathcal{M} = \{P^*\} \cup \bigcup_{j=1}^\infty \mathcal{Q}_j$ on $\mathcal{X}$ (where every $Q \in \mathcal{M}$ has a bounded piecewise-constant density with respect to $P^*$) and a probability prior $W$ on $\mathcal{M}$ with $W(P^*) = w_0$ such that the exact Bayesian predictive distribution $\hat{P}$ satisfies:
$$\mathrm{RISK}_n(\hat{P}, P^*) \ge v_n \qquad \text{for every } n \ge 1.$$

### Corollary 2.1 (Arbitrarily Slow Decay)
Fix any $w_0 \in (0, 1)$ and **any** sequence of positive real numbers $(\varepsilon_n)_{n=1}^\infty$ with $\lim_{n \to \infty} \varepsilon_n = 0$. Then there exists a single fixed countably infinite i.i.d. model $\mathcal{M} \ni P^*$ on $\mathcal{X} = [0, 1]$ and prior $W$ with $W(P^*) = w_0$ such that $\mathrm{RISK}_n(\hat{P}, P^*) > \varepsilon_n$ for infinitely many $n$. In particular, for **every** $\gamma > 0$,
$$\limsup_{n \to \infty} \frac{n^\gamma \, \mathrm{RISK}_n(\hat{P}, P^*)}{-\log W(P^*)} = +\infty.$$

### Proof of Theorem 2
Set $\Sigma := \sum_{n=1}^\infty v_n < -\log w_0$. Choose $\delta \in (0, 1/4)$ small enough that $(1 - 2\delta)(-\log w_0) > \Sigma$, and set
$$\eta := \frac{1}{2}\left((1 - 2\delta)(-\log w_0) - \Sigma\right) > 0, \qquad \tilde{v}_n := v_n + \eta 2^{-n} > 0 \quad (n \ge 1).$$
Then $\sum_{n=1}^\infty \tilde{v}_n = \Sigma + \eta < (1 - 2\delta)(-\log w_0)$. Define the scaling factor
$$c := \frac{-\log w_0}{\sum_{n=1}^\infty \tilde{v}_n} > \frac{1}{1 - 2\delta} > 1, \qquad t_n := c \tilde{v}_n > \frac{\tilde{v}_n}{1 - 2\delta} > 0 \quad (n \ge 1),$$
so that $\sum_{n=1}^\infty t_n = -\log w_0$ **exactly**.

Define the tail sums and block prior weights:
$$S_k := \exp\!\left(-\sum_{j=1}^{k-1} t_j\right) \quad (k \ge 1, \text{ with } S_1 = 1), \qquad w_k := S_k - S_{k+1} = S_k\left(1 - e^{-t_k}\right) > 0.$$
Notice that $\lim_{k \to \infty} S_k = \exp(-\sum_{j=1}^\infty t_j) = w_0$, hence:
1. $\sum_{k=1}^\infty w_k = S_1 - \lim_{k \to \infty} S_k = 1 - w_0$, so $(w_0, w_1, w_2, \dots)$ is a valid probability vector.
2. For every $k \ge 1$, $w_0 + \sum_{j=k}^\infty w_j = w_0 + (S_k - w_0) = S_k$.
3. Setting $\alpha_k := \frac{w_k}{S_k} = 1 - e^{-t_k} \in (0, 1)$, we have $-\log(1 - \alpha_k) = t_k$ exactly.

Next, for each $k \ge 1$, choose an integer $m_k \ge 2$ such that the power of two $q_k := 2^{m_k}$ satisfies
$$q_k \ge \max\!\left(4, \; 1 + \frac{2^k}{\delta}, \; \frac{2(1 - \delta)}{\delta}, \; \frac{4(1 - \delta)^2}{\delta^2 t_k^2}\right).$$
Observe two immediate consequences for every $k \ge 1$:
- **(a)** $\frac{1}{q_k - 1} \le \delta 2^{-k}$, so $\sum_{j=1}^\infty \frac{1}{q_j - 1} \le \delta$.
- **(b)** Since $\log x < \sqrt{x}$ for all $x > 0$ (the function $g(x) = \sqrt{x} - \log x$ achieves its unique global minimum at $x = 4$ with $g(4) = 2(1 - \log 2) > 0$), we have
  $$\frac{1}{q_k}\log\!\left(\frac{q_k}{1 - \alpha_k}\right) = \frac{\log q_k + t_k}{q_k} < \frac{1}{\sqrt{q_k}} + \frac{t_k}{q_k} \le \frac{\delta t_k}{2(1-\delta)} + \frac{\delta t_k}{2(1-\delta)} = \frac{\delta}{1 - \delta}\, t_k.$$
  Combining with Lemma 1(1) gives
  $$\Phi_{q_k}(\alpha_k) > t_k - \frac{\delta}{1 - \delta}\, t_k = \frac{1 - 2\delta}{1 - \delta}\, t_k.$$

**Model Construction.** Partition $\mathbb{N}$ into pairwise disjoint finite bit blocks $I_1, I_2, \dots$, where block $I_j$ has length $(j + 1) m_j$. Fixing any bijection $\{0, 1\}^{m_j} \leftrightarrow \mathbb{F}_{q_j}$, the restriction of $x \in \{0, 1\}^{\mathbb{N}}$ to block $I_j$ encodes a pair $\pi_j(x) = (u^{(j)}(x), y^{(j)}(x)) \in \mathbb{F}_{q_j}^j \times \mathbb{F}_{q_j}$. Under $P^* = \mathrm{Bern}(1/2)^{\otimes \mathbb{N}}$, the pairs $(\pi_j(X))_{j=1}^\infty$ are mutually independent with $\pi_j(X) \sim \mathrm{Unif}(\mathbb{F}_{q_j}^j \times \mathbb{F}_{q_j})$.

For each $j \ge 1$ and $s \in \mathbb{F}_{q_j}^j$, define the probability measure $Q_{j, s} \ll P^*$ via its Radon–Nikodym density
$$f_{j, s}(x) := \frac{dQ_{j, s}}{dP^*}(x) := q_j \, \mathbf{1}\!\left\{y^{(j)}(x) = \langle s, u^{(j)}(x) \rangle\right\}.$$
Clearly $\int f_{j, s}\, dP^* = q_j \cdot q_j^{-1} = 1$, and because $f_{j, s}$ depends only on block $I_j$, for every $j' \ne j$ the pushforward $(\pi_{j'})_\# Q_{j, s} = \mathrm{Unif}(\mathbb{F}_{q_{j'}}^{j'} \times \mathbb{F}_{q_{j'}})$ agrees identically with $(\pi_{j'})_\# P^*$. (Under the standard binary isomorphism $\iota: \{0, 1\}^{\mathbb{N}} \to [0, 1]$, which is bijective outside the measure-zero set of dyadic rationals, each $f_{j, s}$ is piecewise constant on dyadic intervals of length $2^{-\max I_j}$, taking only values $0$ and $q_j$.)

Set $\mathcal{Q}_j := \{Q_{j, s} : s \in \mathbb{F}_{q_j}^j\}$ and $\mathcal{M} := \{P^*\} \cup \bigcup_{j=1}^\infty \mathcal{Q}_j$ (countably infinite). Assign prior $W(P^*) := w_0$ and $W(Q_{j, s}) := w_j q_j^{-j}$.

**Lower Bound at Sample Size $n = k$.** Fix any $k \ge 1$ and draw $X^k = (X_1, \dots, X_k) \stackrel{\text{i.i.d.}}{\sim} P^*$. Define the measurable event $\mathcal{E}_k := \mathcal{A}_k \cap \mathcal{B}_k \cap \mathcal{C}_k$, where:
- $\mathcal{A}_k := \bigcap_{j=1}^{k-1} \left\{\nexists s \in \mathbb{F}_{q_j}^j : \langle s, U_i^{(j)} \rangle = Y_i^{(j)} \ \forall i = 1, \dots, k\right\}$ (empty intersection if $k = 1$, hence probability $1$);
- $\mathcal{B}_k := \left\{U_1^{(k)}, \dots, U_k^{(k)} \text{ are linearly independent in } \mathbb{F}_{q_k}^k\right\}$;
- $\mathcal{C}_k := \bigcap_{j=k+1}^{\infty} \left\{U_1^{(j)}, \dots, U_k^{(j)} \text{ are linearly independent in } \mathbb{F}_{q_j}^j\right\}$.

*Step 1: Probability of $\mathcal{E}_k$.*
- For $k = 1$, $\mathcal{A}_1^c = \emptyset$ has probability $0$. For $k \ge 2$, each $1 \le j < k$ and each fixed $s \in \mathbb{F}_{q_j}^j$ satisfies $\Pr(\langle s, U_i^{(j)} \rangle = Y_i^{(j)} \ \forall i \le k) = q_j^{-k}$ (since $Y_1^{(j)}, \dots, Y_k^{(j)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\mathbb{F}_{q_j})$ independently of $U_1^{(j)}, \dots, U_k^{(j)}$). Summing over all $q_j^j$ vectors $s \in \mathbb{F}_{q_j}^j$ gives, for every $k \ge 1$,
  $$\Pr(\mathcal{A}_k^c) \le \sum_{j=1}^{k-1} q_j^j \cdot q_j^{-k} = \sum_{j=1}^{k-1} q_j^{-(k - j)} \le \sum_{j=1}^{k-1} q_j^{-1} \le \sum_{j=1}^{k-1} \frac{1}{q_j - 1}$$
  (with equality $0 = 0$ at $k = 1$ and strict inequality for $k \ge 2$).
- By Lemma 2(3), $\Pr(\mathcal{B}_k^c) < \frac{1}{q_k - 1}$ and, for every $j > k$, $\Pr(U_1^{(j)}, \dots, U_k^{(j)} \text{ linearly dependent}) < \frac{1}{q_j - 1}$.
- By countable subadditivity and property (a):
  $$\Pr(\mathcal{E}_k^c) \le \sum_{j=1}^{\infty} \frac{1}{q_j - 1} \le \delta \implies \Pr(\mathcal{E}_k) \ge 1 - \delta.$$

*Step 2: Exact Posterior on $\mathcal{E}_k$.*
Fix any $x^k \in \mathcal{E}_k$. By Tonelli's theorem, the Radon–Nikodym ratio of the marginal $M_k$ to $(P^*)^{\otimes k}$ is
$$\frac{dM_k}{d(P^*)^{\otimes k}}(x^k) = w_0 + \sum_{j=1}^{\infty} w_j Z_{j, k}(x^k), \qquad Z_{j, k}(x^k) := \frac{1}{q_j^j} \sum_{s \in \mathbb{F}_{q_j}^j} \prod_{i=1}^k f_{j, s}(x_i).$$
- For every $1 \le j < k$: by $\mathcal{A}_k$, every term in $Z_{j, k}(x^k)$ vanishes, so $Z_{j, k}(x^k) = 0$.
- For $j = k$: by $\mathcal{B}_k$, $u_1^{(k)}, \dots, u_k^{(k)}$ form a basis of $\mathbb{F}_{q_k}^k$, so there is a **unique** $s^* = s^*(x^k) \in \mathbb{F}_{q_k}^k$ satisfying $\langle s^*, u_i^{(k)} \rangle = y_i^{(k)}$ for all $i = 1, \dots, k$. Thus $Z_{k, k}(x^k) = q_k^{-k} \cdot q_k^k = 1$, and all posterior mass in $\mathcal{Q}_k$ sits on the single element $Q_{k, s^*}$.
- For every $j > k$: by $\mathcal{C}_k$, $u_1^{(j)}, \dots, u_k^{(j)}$ are linearly independent in $\mathbb{F}_{q_j}^j$, so by rank-nullity there are exactly $q_j^{j - k}$ consistent vectors $s \in \mathbb{F}_{q_j}^j$, each with likelihood ratio $q_j^k$. Thus $Z_{j, k}(x^k) = q_j^{-j} \cdot q_j^{j - k} \cdot q_j^k = 1$.

Summing gives $\frac{dM_k}{d(P^*)^{\otimes k}}(x^k) = w_0 + \sum_{j=k}^{\infty} w_j = S_k$, and therefore on $\mathcal{E}_k$:
$$W(Q_{k, s^*} \mid x^k) = \frac{w_k}{S_k} = \alpha_k, \qquad W\!\left(\{P^*\} \cup \bigcup_{j > k} \mathcal{Q}_j \,\Big|\, x^k\right) = 1 - \alpha_k.$$

*Step 3: Data Processing Inequality on Block $k$.*
Since $(\pi_k)_\# Q_{j, s} = (\pi_k)_\# P^* = \mathrm{Unif}(\mathbb{F}_{q_k}^k \times \mathbb{F}_{q_k})$ for all $j \ne k$, the pushforward of $\hat{P}(\cdot \mid x^k)$ under $\pi_k$ on $\mathcal{E}_k$ is
$$(\pi_k)_\# \hat{P}(\cdot \mid x^k) = (1 - \alpha_k)\,\mathrm{Unif}(\mathbb{F}_{q_k}^k \times \mathbb{F}_{q_k}) + \alpha_k \, (\pi_k)_\# Q_{k, s^*}.$$
By the Data Processing Inequality for KL divergence, for every $x^k \in \mathcal{E}_k$:
$$D_{\mathrm{KL}}\!\left(P^* \,\big\|\, \hat{P}(\cdot \mid x^k)\right) \ge D_{\mathrm{KL}}\!\left((\pi_k)_\# P^* \,\big\|\, (\pi_k)_\# \hat{P}(\cdot \mid x^k)\right) = \Phi_{q_k}(\alpha_k).$$
Since $D_{\mathrm{KL}}(P^* \| \hat{P}(\cdot \mid x^k)) \ge 0$ for all $x^k \notin \mathcal{E}_k$, taking expectations and applying property (b) gives:
$$\mathrm{RISK}_k(\hat{P}, P^*) \ge \Pr(\mathcal{E}_k)\, \Phi_{q_k}(\alpha_k) \ge (1 - \delta) \cdot \frac{1 - 2\delta}{1 - \delta}\, t_k = (1 - 2\delta) t_k > \tilde{v}_k > v_k.$$
This holds simultaneously for every $k \ge 1$. $\blacksquare$

### Proof of Corollary 2.1
Given $\varepsilon_n \to 0$, inductively select integers $1 \le n_1 < n_2 < \dots$ such that $\varepsilon_{n_k} < \frac{1}{2}(-\log w_0) 2^{-k}$ for every $k \ge 1$. Define $v_{n_k} := \frac{1}{2}(-\log w_0) 2^{-k}$ and $v_n := 0$ for $n \notin \{n_1, n_2, \dots\}$. Then $\sum_{n=1}^\infty v_n = \frac{1}{2}(-\log w_0) < -\log w_0$. Applying Theorem 2 yields a single fixed countably infinite model $\mathcal{M} \ni P^*$ with $W(P^*) = w_0$ such that $\mathrm{RISK}_{n_k}(\hat{P}, P^*) \ge v_{n_k} > \varepsilon_{n_k}$ for all $k \ge 1$. Taking $\varepsilon_n = \frac{-\log w_0}{\log(n+2)}$ (or any sequence dominating $n^{-\gamma}$ for every $\gamma > 0$) gives $\limsup_{n \to \infty} n^\gamma \mathrm{RISK}_n(\hat{P}, P^*) / (-\log W(P^*)) = +\infty$ for every $\gamma > 0$. $\blacksquare$

---

## 6. Theorem 3: Refutation Under Strictly Positive Equivalent Densities (Finite KL Everywhere)

A natural question is whether Theorems 1–2 rely on $Q_{j, s}$ assigning zero density to half (or $1 - 1/q_j$) of the sample space (which makes $D_{\mathrm{KL}}(P^* \| Q_{j, s}) = +\infty$). Theorem 3 shows that **arbitrarily slow decay persists even when every distribution in $\mathcal{M}$ is strictly positive and equivalent to $P^*$**, so that $D_{\mathrm{KL}}(P^* \| Q) < \infty$ and $D_{\mathrm{KL}}(Q \| P^*) < \infty$ for all $Q \in \mathcal{M}$.

### Theorem 3
Let $\mathcal{X} = \{0, 1\}^{\mathbb{N}}$ with $P^* = \mathrm{Bern}(1/2)^{\otimes \mathbb{N}}$ (equivalently $\mathcal{X} = [0, 1]$, $P^* = \mathrm{Unif}([0, 1])$). Fix any $w_0 \in (0, 1)$ and any positive sequence $(\varepsilon_n)_{n=1}^\infty$ with $\lim_{n \to \infty} \varepsilon_n = 0$.
Then there exists a single fixed countably infinite i.i.d. model $\mathcal{M} = \{P^*\} \cup \bigcup_{k=1}^\infty \widetilde{\mathcal{Q}}_k$ and prior $W$ with $W(P^*) = w_0$ such that:
1. Every $Q \in \mathcal{M}$ is mutually absolutely continuous with $P^*$ with bounded, strictly positive Radon–Nikodym density $\frac{dQ}{dP^*}(x) \in [c_Q, C_Q] \subset (0, \infty)$ (hence $D_{\mathrm{KL}}(P^* \| Q) < \infty$ and $D_{\mathrm{KL}}(Q \| P^*) < \infty$ for all $Q \in \mathcal{M}$); and
2. There exist infinitely many $n$ with $\mathrm{RISK}_n(\hat{P}, P^*) > \varepsilon_n$.

### Proof of Theorem 3
Set $w_k := (1 - w_0) 2^{-k}$ for $k \ge 1$ (so $\sum_{k=1}^\infty w_k = 1 - w_0$). Since $\varepsilon_n \to 0$, inductively choose integers $1 \le d_1 < d_2 < \dots$ such that:
$$d_1 \ge 1, \qquad d_k \ge 2 d_{k-1} + 2k \quad (k \ge 2), \qquad \varepsilon_{d_k} < \frac{11}{128} w_k^2 \quad (k \ge 1).$$
For each $k \ge 1$, choose an integer $m_k \ge 4$ such that $q_k := 2^{m_k}$ satisfies
$$q_k \ge \max\!\left(16, \; 2^{k+3}, \; 4(d_k + 1), \; \frac{8}{w_k}\right),$$
and define $\beta_k := 1 - \frac{1}{q_k} \in \left[\frac{15}{16}, 1\right)$.

Partition $\mathbb{N}$ into disjoint finite bit blocks $I_1, I_2, \dots$ of lengths $(d_j + 1) m_j$, encoding $\pi_j(x) = (u^{(j)}(x), y^{(j)}(x)) \in \mathbb{F}_{q_j}^{d_j} \times \mathbb{F}_{q_j}$. For each $j \ge 1$ and $s \in \mathbb{F}_{q_j}^{d_j}$, define $\tilde{Q}_{j, s} := (1 - \beta_j) P^* + \beta_j Q_{j, s}$, whose Radon–Nikodym density w.r.t. $P^*$ is
$$\tilde{f}_{j, s}(x) := \frac{d\tilde{Q}_{j, s}}{dP^*}(x) = (1 - \beta_j) + \beta_j q_j \mathbf{1}\!\left\{y^{(j)}(x) = \langle s, u^{(j)}(x) \rangle\right\} \in \left\{\frac{1}{q_j}, \; q_j - 1 + \frac{1}{q_j}\right\}.$$
Clearly $\frac{1}{q_j} \le \tilde{f}_{j, s}(x) < q_j$ everywhere, establishing (1) with $D_{\mathrm{KL}}(P^* \| \tilde{Q}_{j, s}) \le \log q_j < \infty$ and $D_{\mathrm{KL}}(\tilde{Q}_{j, s} \| P^*) \le \log q_j < \infty$. Set $\widetilde{\mathcal{Q}}_j := \{\tilde{Q}_{j, s} : s \in \mathbb{F}_{q_j}^{d_j}\}$, $\mathcal{M} := \{P^*\} \cup \bigcup_{j=1}^\infty \widetilde{\mathcal{Q}}_j$, $W(P^*) := w_0$, and $W(\tilde{Q}_{j, s}) := w_j q_j^{-d_j}$.

**Key Exact Cancellation Identity.** For any $j \ge 1$ and $n \ge 1$, define
$$\tilde{Z}_{j, n}(x^n) := \frac{1}{q_j^{d_j}} \sum_{s \in \mathbb{F}_{q_j}^{d_j}} \prod_{i=1}^n \tilde{f}_{j, s}(x_i).$$
Expanding the product over subsets $I \subseteq \{1, \dots, n\}$ yields
$$\tilde{Z}_{j, n}(x^n) = \sum_{I \subseteq \{1, \dots, n\}} (1 - \beta_j)^{n - |I|} \beta_j^{|I|} q_j^{|I|} \left(\frac{1}{q_j^{d_j}} \sum_{s \in \mathbb{F}_{q_j}^{d_j}} \prod_{i \in I} \mathbf{1}\!\left\{y_i^{(j)} = \langle s, u_i^{(j)} \rangle\right\}\right).$$
Whenever $u_1^{(j)}, \dots, u_n^{(j)}$ are linearly independent in $\mathbb{F}_{q_j}^{d_j}$, every sub-collection $\{u_i^{(j)} : i \in I\}$ is also linearly independent, so the inner average equals $q_j^{-|I|}$ identically, and therefore
$$\tilde{Z}_{j, n}(x^n) = \sum_{I \subseteq \{1, \dots, n\}} (1 - \beta_j)^{n - |I|} \beta_j^{|I|} = ((1 - \beta_j) + \beta_j)^n = 1 \qquad \text{identically!}$$

**Hellinger Decay for Earlier Blocks ($j < k$).** For each $j \ge 1$ and $s \in \mathbb{F}_{q_j}^{d_j}$, the Hellinger affinity is
$$\rho_j := \mathbb{E}_{P^*}\!\left[\sqrt{\tilde{f}_{j, s}(X)}\right] = \frac{1}{q_j}\sqrt{q_j - 1 + \frac{1}{q_j}} + \left(1 - \frac{1}{q_j}\right)\frac{1}{\sqrt{q_j}} < \frac{\sqrt{q_j}}{q_j} + \frac{1}{\sqrt{q_j}} = \frac{2}{\sqrt{q_j}}.$$
Using subadditivity $\sqrt{\sum a_s} \le \sum \sqrt{a_s}$ for $a_s \ge 0$ and independence across $i = 1, \dots, d_k$, for every $1 \le j < k$:
$$\mathbb{E}\!\left[\tilde{Z}_{j, d_k}^{1/2}\right] \le \sum_{s \in \mathbb{F}_{q_j}^{d_j}} q_j^{-d_j / 2} \mathbb{E}\!\left[\prod_{i=1}^{d_k} \sqrt{\tilde{f}_{j, s}(X_i)}\right] = q_j^{d_j / 2} \rho_j^{d_k} < 2^{d_k} q_j^{-(d_k - d_j)/2}.$$
Because $q_j \ge 16 \implies q_j^{-1/2} \le 2^{-2}$ and $d_k \ge 2 d_{k-1} + 2k \ge 2 d_j + 2k$, we obtain
$$\mathbb{E}\!\left[\tilde{Z}_{j, d_k}^{1/2}\right] < 2^{d_k - 2(d_k - d_j)} = 2^{2 d_j - d_k} \le 2^{-2k}.$$
Hence, applying subadditivity of $\sqrt{\cdot}$ and Markov's inequality, for every $k \ge 1$ (with the empty sum at $k = 1$ equal to $0 \le 1$, giving probability $0$),
$$\Pr\!\left(\sum_{j=1}^{k-1} w_j \tilde{Z}_{j, d_k} > 1\right) \le \mathbb{E}\!\left[\left(\sum_{j=1}^{k-1} w_j \tilde{Z}_{j, d_k}\right)^{1/2}\right] \le \sum_{j=1}^{k-1} \sqrt{w_j}\,\mathbb{E}\!\left[\tilde{Z}_{j, d_k}^{1/2}\right] \le (k - 1) 2^{-2k} \le \frac{1}{16}$$
(strict inequality for $k \ge 2$; exact check: $0$ at $k=1$, $1/16$ at $k=2$, and strictly decreasing for $k \ge 2$).

**Lower Bound at $n = d_k$.** Fix any $k \ge 1$ and define the good event
$$\tilde{\mathcal{E}}_k := \left\{\sum_{j=1}^{k-1} w_j \tilde{Z}_{j, d_k} \le 1\right\} \cap \mathcal{B}_k \cap \mathcal{C}_k,$$
where $\mathcal{B}_k := \{U_1^{(k)}, \dots, U_{d_k}^{(k)} \text{ lin. indep. in } \mathbb{F}_{q_k}^{d_k}\}$ and $\mathcal{C}_k := \bigcap_{j=k+1}^\infty \{U_1^{(j)}, \dots, U_{d_k}^{(j)} \text{ lin. indep. in } \mathbb{F}_{q_j}^{d_j}\}$.
By Lemma 2(3) and $q_j \ge 2^{j+3}$, $\Pr(\mathcal{B}_k^c) + \Pr(\mathcal{C}_k^c) \le \sum_{j=k}^\infty \frac{1}{q_j - 1} < \sum_{j=1}^\infty 2^{-(j+2)} = \frac{1}{4}$. Thus
$$\Pr(\tilde{\mathcal{E}}_k) > 1 - \frac{1}{16} - \frac{1}{4} = \frac{11}{16}.$$

On $\tilde{\mathcal{E}}_k$, the cancellation identity gives $\tilde{Z}_{j, d_k}(X^{d_k}) = 1$ for all $j \ge k$, so
$$\frac{dM_{d_k}}{d(P^*)^{\otimes d_k}}(X^{d_k}) = w_0 + \sum_{j=1}^{k-1} w_j \tilde{Z}_{j, d_k}(X^{d_k}) + \sum_{j=k}^\infty w_j \le 1 + 1 = 2.$$
Moreover, by $\mathcal{B}_k$, there is a unique $s^* = s^*(X^{d_k}) \in \mathbb{F}_{q_k}^{d_k}$ satisfying $\langle s^*, U_i^{(k)} \rangle = Y_i^{(k)}$ for all $i = 1, \dots, d_k$. Since $1 + (q_k - 1)\beta_k = q_k \beta_k + (1 - \beta_k) > q_k \beta_k$, its posterior weight satisfies
$$W(\tilde{Q}_{k, s^*} \mid X^{d_k}) = \frac{w_k q_k^{-d_k} (1 + (q_k - 1)\beta_k)^{d_k}}{\frac{dM_{d_k}}{d(P^*)^{\otimes d_k}}(X^{d_k})} > \frac{w_k \beta_k^{d_k}}{2}.$$
Consider the binary measurable statistic $B(x) := \mathbf{1}\{y^{(k)}(x) = \langle s^*, u^{(k)}(x) \rangle\}$ on $X_{d_k + 1}$. Under $P^*$, $p := P^*(B = 1) = \frac{1}{q_k} \le \frac{1}{8} w_k$. Under $\tilde{Q}_{k, s^*}$, $\tilde{Q}_{k, s^*}(B = 1) = \beta_k + \frac{1 - \beta_k}{q_k} > \beta_k$. Since every other component in the posterior assigns nonnegative probability to $\{B = 1\}$,
$$\hat{p} := \hat{P}(B = 1 \mid X^{d_k}) \ge W(\tilde{Q}_{k, s^*} \mid X^{d_k})\, \tilde{Q}_{k, s^*}(B = 1) > \frac{w_k \beta_k^{d_k + 1}}{2}.$$
By Bernoulli's inequality and $q_k \ge 4(d_k + 1)$, $\beta_k^{d_k + 1} = (1 - 1/q_k)^{d_k + 1} \ge 1 - \frac{d_k + 1}{q_k} \ge \frac{3}{4}$, so $\hat{p} > \frac{3}{8} w_k$, hence $\hat{p} - p > \frac{1}{4} w_k$. By the Data Processing Inequality (applied to $B$) and Pinsker's inequality:
$$D_{\mathrm{KL}}\!\left(P^* \,\big\|\, \hat{P}(\cdot \mid X^{d_k})\right) \ge D_{\mathrm{KL}}\!\left(\mathrm{Bern}(p) \,\big\|\, \mathrm{Bern}(\hat{p})\right) \ge 2(\hat{p} - p)^2 > \frac{w_k^2}{8}.$$
Taking expectations over $X^{d_k}$ yields, for every $k \ge 1$,
$$\mathrm{RISK}_{d_k}(\hat{P}, P^*) > \frac{11}{16} \cdot \frac{w_k^2}{8} = \frac{11}{128} w_k^2 > \varepsilon_{d_k}. \qquad \blacksquare$$

---

## 7. Theorem 4: Refutation on a Purely Discrete Countable Alphabet $\mathcal{X} \cong \mathbb{N}$ for All $\gamma > 1/2$

### Theorem 4
Fix any $w_0 \in (0, 1)$. There exists a **purely discrete countable** sample space $\mathcal{X} \cong \mathbb{N}$, a single fixed countably infinite i.i.d. model $\mathcal{M}$ of probability mass functions on $\mathcal{X}$ containing $P^*$, and a prior $W$ on $\mathcal{M}$ with $W(P^*) = w_0$, such that for **every** $\gamma > 1/2$ (and in particular for $\gamma \ge 1$, the regime highlighted by Grünwald & Kotłowski):
$$\limsup_{n \to \infty} \frac{n^\gamma \, \mathrm{RISK}_n(\hat{P}, P^*)}{-\log W(P^*)} = +\infty.$$

### Proof of Theorem 4
For each $k \ge 1$, define the parameters:
$$r_k := 2^{-k}, \qquad w_k := (1 - w_0) 2^{-k}, \qquad d_k := 2^{2^k}, \qquad q_k := 2^{k + 4}, \qquad n_k := 2^k d_k = 2^{2^k + k}.$$
Define the countable discrete sample space
$$\mathcal{X} := \bigsqcup_{k=1}^{\infty} \left(\{k\} \times \mathbb{F}_{q_k}^{d_k} \times \mathbb{F}_{q_k}\right).$$
Define $P^*$ on $\mathcal{X}$ by $P^*(k, u, y) := r_k q_k^{-(d_k + 1)}$ (pick block $K = k$ with probability $r_k$, then $(U, Y) \sim \mathrm{Unif}(\mathbb{F}_{q_k}^{d_k} \times \mathbb{F}_{q_k})$). For each $k \ge 1$ and $s \in \mathbb{F}_{q_k}^{d_k}$, define $Q_{k, s}$ on $\mathcal{X}$ by
$$Q_{k, s}(j, u, y) := \begin{cases} P^*(j, u, y) & \text{if } j \ne k, \\ r_k q_k^{-d_k} \mathbf{1}\{y = \langle s, u \rangle\} & \text{if } j = k. \end{cases}$$
Set $\mathcal{M} := \{P^*\} \cup \bigcup_{k=1}^\infty \{Q_{k, s} : s \in \mathbb{F}_{q_k}^{d_k}\}$, with prior $W(P^*) = w_0$ and $W(Q_{k, s}) = w_k q_k^{-d_k}$.

Fix any $k \ge 2$ and consider $X^{n_k} \stackrel{\text{i.i.d.}}{\sim} P^*$. For each $j \ge 1$, let $N_j := \#\{i \in \{1, \dots, n_k\} : K_i = j\}$.

*Step 1: Lower bound on $\Pr(N_k = d_k)$.*
Note $N_k \sim \mathrm{Binomial}(m d, 1/m)$ with $m := 2^k \ge 4$ and $d := d_k \ge 16$. By Robbins' (1955) factorial bounds $\sqrt{2\pi N}(N/e)^N e^{1/(12N+1)} < N! < \sqrt{2\pi N}(N/e)^N e^{1/(12N)}$ (valid for all $N \ge 1$),
$$\Pr(N_k = d) = \frac{(md)!}{d!\,((m-1)d)!}\frac{(m-1)^{(m-1)d}}{m^{md}} > \sqrt{\frac{m}{2\pi d(m-1)}} \exp\!\left(\frac{1}{12md + 1} - \frac{1}{12d} - \frac{1}{12(m-1)d}\right).$$
Since $\frac{m}{m-1} > 1$ and $\frac{1}{12d} + \frac{1}{12(m-1)d} \le \frac{1}{6}$, we have $\Pr(N_k = d_k) > \frac{e^{-1/6}}{\sqrt{2\pi d_k}} > \frac{1}{3\sqrt{d_k}}$ (using $2\pi e^{1/3} < 2 \cdot \frac{355}{113} \cdot \frac{7}{5} = \frac{994}{113} < 9 = 3^2$).

*Step 2: Conditional probability of the good event given $N_k = d_k$.*
Conditioned on $\{N_k = d_k\}$, the $N_k = d_k$ samples in block $k$ have i.i.d. uniform covariates $U_1^{(k)}, \dots, U_{d_k}^{(k)} \in \mathbb{F}_{q_k}^{d_k}$ independent of the remaining $n_k - d_k = (2^k - 1) d_k$ samples, which are i.i.d. from $P^*$ conditioned on $\{K \ne k\}$. Hence for every $j \ne k$,
$$N_j \mid (N_k = d_k) \sim \mathrm{Binomial}\!\left((2^k - 1) d_k, \; \frac{2^{-j}}{1 - 2^{-k}}\right) = \mathrm{Binomial}\!\left((2^k - 1) d_k, \; \frac{2^{k - j}}{2^k - 1}\right),$$
whose conditional mean is **exact**: $\mu_{j, k} := \mathbb{E}[N_j \mid N_k = d_k] = 2^{k - j} d_k$, and whose conditional variance satisfies $\mathrm{Var}(N_j \mid N_k = d_k) \le \mu_{j, k}$.

Define the good event $\mathcal{E}_k$ as the intersection of:
- For every $1 \le j < k$: $N_j \ge d_j + 1$ and no $s \in \mathbb{F}_{q_j}^{d_j}$ is consistent with the $N_j$ samples in block $j$;
- For $j = k$: $U_1^{(k)}, \dots, U_{d_k}^{(k)}$ are linearly independent in $\mathbb{F}_{q_k}^{d_k}$;
- For every $j > k$: $N_j \le d_j - 1$ and the $N_j$ covariates in block $j$ are linearly independent in $\mathbb{F}_{q_j}^{d_j}$.

We bound $\Pr(\mathcal{E}_k^c \mid N_k = d_k)$:
- For $1 \le j < k$: since $k \ge 2$, $d_j \le d_{k-1} = \sqrt{d_k} \le \frac{1}{4} d_k \le \frac{1}{8} \mu_{j, k}$, so $\mu_{j, k} - d_j \ge \frac{7}{8} \mu_{j, k}$. By Chebyshev's inequality,
  $$\Pr(N_j \le d_j \mid N_k = d_k) \le \frac{\mu_{j, k}}{(\frac{7}{8}\mu_{j, k})^2} = \frac{64}{49 \cdot 2^{k - j} d_k} < \frac{2}{2^{k - j} d_k}.$$
  Summing over $j = 1, \dots, k - 1$ gives $< \frac{2}{d_k} \le \frac{2}{16} = \frac{1}{8}$. Given $N_j \ge d_j + 1$, the probability that some $s \in \mathbb{F}_{q_j}^{d_j}$ is consistent is at most $q_j^{d_j - N_j} \le q_j^{-1} < \frac{1}{q_j - 1}$.
- For $j > k$: since $d_j = 2^{2^j} \ge d_k^2$, Markov's inequality gives
  $$\sum_{j=k+1}^{\infty} \Pr(N_j \ge d_j \mid N_k = d_k) \le \sum_{j=k+1}^{\infty} \frac{2^{k - j} d_k}{d_j} \le \frac{1}{d_k} \sum_{j=k+1}^{\infty} 2^{k - j} = \frac{1}{d_k} \le \frac{1}{16}.$$
  Given $N_j \le d_j - 1$ (including $N_j = 0$, where the empty set of vectors is linearly independent with failure probability $0$ and empty-product ratio $1$), Lemma 2(3) bounds the linear-dependence probability by $< \frac{1}{q_j - 1}$.
- For $j = k$: Lemma 2(3) bounds the linear-dependence probability by $< \frac{1}{q_k - 1}$.

Since $\sum_{j=1}^{\infty} \frac{1}{q_j - 1} = \sum_{j=1}^{\infty} \frac{1}{2^{j+4} - 1} < \sum_{j=1}^{\infty} 2^{-(j+3)} = \frac{1}{8}$, countable subadditivity yields
$$\Pr(\mathcal{E}_k^c \mid N_k = d_k) < \frac{1}{8} + \frac{1}{16} + \frac{1}{8} = \frac{5}{16} \implies \Pr(\mathcal{E}_k \mid N_k = d_k) > \frac{11}{16} > \frac{1}{2}.$$

*Step 3: Conditional KL and asymptotic divergence.*
On $\mathcal{E}_k \cap \{N_k = d_k\}$, the same exact marginal calculation as in Theorem 2 shows $M_{n_k}(X^{n_k}) / (P^*)^{\otimes n_k}(X^{n_k}) = w_0 + \sum_{j \ge k} w_j \le 1$, so the unique consistent $Q_{k, s^*}$ has posterior weight $\alpha_k \ge w_k$. On the next draw $X_{n_k + 1}$, all components share the same block-index probabilities $(r_j)_{j \ge 1}$, and every surviving component other than $Q_{k, s^*}$ agrees with $P^*$ **on block $k$** (while later blocks $j > k$ retain positive posterior weight and may contribute additional nonnegative conditional KL terms on $\{K = j\}$). By the chain rule for KL divergence across the disjoint blocks, $D_{\mathrm{KL}}(P^* \,\|\, \hat{P}(\cdot \mid X^{n_k})) = \sum_{j=1}^\infty r_j D_{\mathrm{KL}}(P^*(\cdot \mid K=j) \,\|\, \hat{P}(\cdot \mid K=j, X^{n_k}))$; retaining only the block-$k$ term (where the conditional KL equals $\Phi_{q_k}(\alpha_k)$) and applying Lemma 1(3)–(4) with $q_k \ge 32$ gives:
$$D_{\mathrm{KL}}\!\left(P^* \,\big\|\, \hat{P}(\cdot \mid X^{n_k})\right) \ge r_k \Phi_{q_k}(\alpha_k) \ge r_k \Phi_{q_k}(w_k) \ge r_k \cdot 2\left(\frac{31}{32}\right)^2 w_k^2 > r_k w_k^2$$
(since $2 \cdot 31^2 = 1922 > 1024 = 32^2$).

Combining Steps 1–3 gives, for every $k \ge 2$,
$$\mathrm{RISK}_{n_k}(\hat{P}, P^*) > \Pr(N_k = d_k)\,\Pr(\mathcal{E}_k \mid N_k = d_k)\, r_k w_k^2 > \frac{1}{3\sqrt{d_k}} \cdot \frac{1}{2} \cdot r_k w_k^2 = \frac{(1 - w_0)^2}{6} \cdot 2^{-2^{k-1} - 3k}.$$
Since $n_k = 2^{2^k + k}$, for every $\gamma > 1/2$:
$$\frac{n_k^\gamma \, \mathrm{RISK}_{n_k}(\hat{P}, P^*)}{-\log w_0} > \frac{(1 - w_0)^2}{6(-\log w_0)} \cdot 2^{(\gamma - 1/2) 2^k + (\gamma - 3)k} \xrightarrow{k \to \infty} +\infty. \qquad \blacksquare$$

---

## 8. Scope of Verification (`verify.py`)

The independent zero-float Python verifier `verify.py` (using strictly `int` and `fractions.Fraction`, enforced by an AST self-audit rejecting float literals, `float()`, and floating-point libraries) verifies the following finite and exact-rational certificates (while all infinite-horizon, asymptotic, and measure-theoretic theorems are proved analytically in Sections 3–7):

| Component | What `verify.py` Actually Certifies (Exact Rational / Exhaustive) |
|---|---|
| **AST & Hygiene Audit** | Zero float literals/calls, zero float-module imports (`math`, `cmath`, `numpy`, `scipy`, `torch`, `mpmath`, `decimal`, `statistics`, `random`, `sympy`), zero machine-specific host paths across all deliverable files (zero line exemptions), and valid `prior-art.json`. |
| **Theorem 1 (Exhaustive Exact Match)** | Exhaustively enumerates all $q^{(d+1)(n+1)}$ predictive sequences $X^{n+1}$ (13,740 total) across five exact per-regime tuples $(q, d, w_0, n_{\max}) \in \{(2, 1, 1/2, 3), (2, 2, 1/2, 3), (2, 2, 1/3, 2), (3, 1, 1/3, 3), (3, 2, 1/2, 1)\}$ and certifies exact rational equality of both the marginal ratio distribution $M_n(X^n)/(P^*)^{\otimes n}(X^n)$ and the predictive ratio distribution $\hat{P}(X_{n+1}\mid X^n)/P^*(X_{n+1})$ against the closed-form rank recurrence of Theorem 1(1), plus a tight ($< 10^{-10}$) interval consistency check of the chain rule $D_{n+1} - D_n = \mathrm{RISK}_n$. |
| **Theorem 1 (Exact Risk Bounds & Non-Monotonicity)** | Using certified exact rational series brackets for $\log$ and $\exp$ with strict endpoint directions, verifies Lemma 1(1), (2), (4) and Lemma 2(3), exact $\mathrm{RISK}_n(\hat{P}, P^*)$ intervals, cumulative budget $\sum_{n=0}^{d+2} \mathrm{RISK}_n \le -\log w_0$, concentration $\mathrm{RISK}_d / (-\log w_0) > 0.99$ ($q = 2048, d = 5, w_0 = 1/2$), $> 0.995$ ($q = 4096, d = 8, w_0 = 1/10$), and $> 0.97$ ($q = 2048, d = 1, w_0 = 9/10$), binary lower bound $\frac{147}{512} > \frac{2}{7}$ and $\mathrm{RISK}_d > 1/25$, and exponential non-monotonicity ratio $\mathrm{RISK}_{n+\Delta} / \mathrm{RISK}_n > 2^\Delta / 26$ on concrete instances ($(n,\Delta) \in \{(1,10),(5,10),(10,12)\}$). |
| **Theorem 2 (Multi-Block Exhaustive & Parameter Certificate)** | Exhaustively verifies the exact 2-block coupling ($(d_1=1, d_2=2)$ over $\mathbb{F}_2$) across all $32^2 = 1024$ sample pairs $X^2$ and confirms exact marginal ratio $S_2 = 3/4$ and exact block-2 pushforward $(\pi_2)_\# \hat{P}(\cdot \mid X^2)$ on $\mathcal{E}_2$; verifies the explicit closed-form $q_k = 2^{m_k}$ schedule, $\sum_{j=1}^{15} \frac{1}{q_j-1} \le \delta$, and certified lower bound $\mathrm{RISK}_k \ge v_k$ on the slow-decay sequence $v_k = \frac{1}{5k(k+1)}$ ($k = 1, \dots, 15$). |
| **Theorem 3 (Noisy Parity Exact Cancellation & Pinsker Certificate)** | Exhaustively verifies $\tilde{Z}_{j, n}(x^n) = 1$ on every linearly independent tuple for $(q=2, d=2, \beta \in \{1/2, 3/4\})$ and $(q=3, d=2, \beta=2/3)$; certifies the Hellinger affinity bound $\rho_j < 2/\sqrt{q_j}$, $(k-1) 2^{-2k} \le 1/16$, Bernoulli's inequality $\beta_k^{d_k+1} \ge 3/4$, and $\Pr(\tilde{\mathcal{E}}_k) \cdot \frac{w_k^2}{8} > \frac{11}{128} w_k^2$ across concrete schedules ($k = 1, \dots, 10$). |
| **Theorem 4 (Discrete Countable Alphabet Finite Checks)** | Certifies the exact rational inequality $2\pi e^{1/3} < 9$ (proving $e^{-1/6}/\sqrt{2\pi} > 1/3$), verifies exact central binomial probability $\binom{md}{d} m^{-d} (1-1/m)^{(m-1)d} > \frac{1}{3\sqrt{d}}$ for 6 concrete $(m, d)$ pairs, certifies $2(31/32)^2 > 1$, exact conditional mean cancellation $\mu_{j, k} = 2^{k-j} d_k$ ($k = 2, \dots, 8$), and runs four finite threshold checks certifying $n_k^\gamma \mathrm{RISK}_{n_k} / (-\log w_0) > 10^{10}$ at concrete $k$ for $\gamma \in \{51/100, 3/4, 1, 2\}$ (asymptotic divergence as $k \to \infty$ is proved analytically in Section 7). |
| **Analytical Proofs (Not Mechanized)** | All infinite-horizon, asymptotic, and measure-theoretic steps on $\{0, 1\}^{\mathbb{N}}$ and $\mathcal{X} \cong \mathbb{N}$ (Tonelli's theorem, countable subadditivity, Data Processing Inequality, Pinsker's inequality, Robbins' factorial bounds, and the $k \to \infty$ divergence limits) are proved analytically in Sections 3–7 rather than in a formal theorem prover. |

---

## 9. References

1. Peter D. Grünwald and Wojciech Kotłowski. *Bounds on Individual Risk for Log-loss Predictors.* Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011), PMLR 19:813–816, 2011.
2. Fumiyasu Komaki. *On asymptotic properties of predictive distributions.* Biometrika 83(2):299–313, 1996.
3. Andrew R. Barron. *Information-theoretic characterization of Bayes performance and the choice of priors in parametric and nonparametric problems.* Bayesian Statistics 6:27–52, Oxford University Press, 1998.
4. Yuhong Yang and Andrew Barron. *Information-theoretic determination of minimax rates of convergence.* The Annals of Statistics 27(5):1564–1599, 1999.
5. Yuhong Yang. *Mixing strategies for density estimation.* The Annals of Statistics 28(1):75–87, 2000.
6. Olivier Catoni. *Statistical Learning Theory and Stochastic Optimization.* École d'Été de Probabilités de Saint-Flour XXXI – 2001, Lecture Notes in Mathematics 1851, Springer, 2004.
7. Tong Zhang. *From $\epsilon$-entropy to KL-entropy: Analysis of minimum information complexity density estimation.* The Annals of Statistics 34(5):2180–2210, 2006.
8. Peter D. Grünwald. *The Minimum Description Length Principle.* MIT Press, 2007.
9. Steven de Rooij, Tim van Erven, Peter D. Grünwald, and Wouter M. Koolen. *Follow the Leader If You Can, Hedge If You Must.* Journal of Machine Learning Research 15(37):1281–1316, 2014.
10. Peter D. Grünwald and Nishant A. Mehta. *Fast Rates for General Unbounded Loss Functions: From ERM to Generalized Bayes.* Journal of Machine Learning Research 21(56):1–80, 2020 (arXiv:1605.00252).
11. Jaouad Mourtada and Stéphane Gaïffas. *An improper estimator with optimal excess risk in misspecified density estimation and logistic regression.* Journal of Machine Learning Research 23(31):1–49, 2022 (arXiv:1912.10784); see also Jaouad Mourtada, *Statistical and sequential estimation: minimaxity, adaptivity and robustness*, PhD Thesis, École Polytechnique, 2020.
12. Blair Bilodeau, Dylan J. Foster, and Daniel M. Roy. *Minimax Rates for Conditional Density Estimation via Empirical Entropy.* The Annals of Statistics 51(2):762–790, 2023 (arXiv:2109.10461).
13. Herbert Robbins. *A remark on Stirling's formula.* The American Mathematical Monthly 62(1):26–29, 1955.
14. Zakaria Mhammedi. *Risk-Monotonicity in Statistical Learning.* Advances in Neural Information Processing Systems (NeurIPS 2021), 2021.
15. Tom J. Viering and Marco Loog. *The Shape of Learning Curves: A Review.* IEEE Transactions on Pattern Analysis and Machine Intelligence 45(6):7799–7819, 2023 (arXiv:2103.10948).
16. Dirk van der Hoeven, Nikita Zhivotovskiy, and Nicolò Cesa-Bianchi. *High-Probability Risk Bounds via Sequential Predictors.* arXiv:2308.07588, 2023.
17. Yaniv Fogel and Meir Feder. *Leave-One-Out Learning with Log-Loss.* arXiv:2511.12718, 2025.
