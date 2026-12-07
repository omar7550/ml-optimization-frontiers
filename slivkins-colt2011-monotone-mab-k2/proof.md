# Resolution of Slivkins (COLT 2011) on Ex-Post Monotone Multi-Armed Bandit Allocations for $k = 2$ Arms, Sharp Unmixed/Super-Threshold EXP3 Counterexamples, and a $k = 3$ Spillover Obstruction

## 1. Official Citation and Verbatim Problem Statement

- **Author:** Aleksandrs Slivkins
- **Title:** *Monotone multi-armed bandit allocations*
- **Venue:** Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011), JMLR: Workshop and Conference Proceedings (PMLR), Volume 19, pp. 829–833 (note: the official PDF is paginated 829–833 while the PMLR landing-page metadata exports 829–834)
- **Official PMLR URL:** `https://proceedings.mlr.press/v19/slivkins11b.html`
- **Official PDF URL:** `https://proceedings.mlr.press/v19/slivkins11b/slivkins11b.pdf`

### Verbatim Definitions and Open Questions (Slivkins, 2011, pp. 829–831)

> **Definition 2 (MAB allocation rule):** An MAB allocation rule is an MAB algorithm which initially inputs a vector of bids $b_i \in [0, 1]$ for each arm $i$; the rewards received from arm $i$ (raw rewards) are then scaled by a factor of $b_i$. An MAB allocation rule is called *monotone* (resp., *ex-post monotone*) if for each agent arm $i$, increasing $b_i$ and keeping all other bids fixed cannot decrease the raw reward from arm $i$, in expectation over the realization (resp., for every realization).
>
> **Problem 1:** For a given MAB domain, design an MAB allocation rule so as to maximize the total reward subject to the constraint of (ex-post) monotonicity.
>
> **Section 3 (Adversarial rewards, pp. 830–831):** For all other MAB domains the problem is open. One particularly appealing target is adversarial rewards. [Footnote 2: Note that for adversarial rewards, the notions of ex-post monotonicity and monotonicity coincide.] Babaioff et al. (2009) exhibit an ex-post monotone MAB allocation rule (based on the MAB algorithm in Awerbuch and Kleinberg (2008)) which separates exploration and exploitation and has regret $\tilde{O}(T^{2/3})$. This is in contrast to optimal MAB algorithms such as EXP3 (Auer et al., 2002b) that achieve regret $\tilde{O}(\sqrt{T})$. **We conjecture that EXP3-based MAB allocation rule is not ex-post monotone. It is not clear whether an MAB allocation rule with regret $\tilde{O}(\sqrt{T})$ can be ex-post monotone.**

*(The same open problem for adversarial rewards was reiterated in Section 9, p. 0:34 of the journal version of Babaioff, Kleinberg & Slivkins, J. ACM 2015, arXiv:1004.3630.)*

---

## 2. Summary of Main Results and Honest Framing

In our literature sweep across PMLR, arXiv, OpenAlex, Semantic Scholar, ACM EC, STOC, FOCS, COLT, NeurIPS, ICML, Zenodo, Evidence Press, and the author's website through late November 2026 (documented in `prior-art.json`, subject to the coverage limits of those queried sources and indexed databases), we found no prior resolution of either the EXP3 ex-post monotonicity conjecture or the $\tilde{O}(\sqrt{T})$ adversarial monotone allocation problem.

Our main contributions establish a sharp dichotomy for $k = 2$ arms and a structural obstruction at $k = 3$:

1. **Theorem 1 (Complete Resolution for $k = 2$ Arms — Refuting Slivkins's Conjecture for Canonical Mixed Gain-Form 2-Arm EXP3 and Achieving $O(\sqrt{T})$ Adversarial Regret):**
   For $k = 2$ arms in the fixed-table oblivious adversarial specialization of Problem 1, the classical **mixed gain-form EXP3** allocation rule of Auer, Cesa-Bianchi, Freund & Schapire (2002b) with forced exploration $\gamma \in (0, 1)$ and learning rate $\eta > 0$ is **ex-post monotone** for every horizon $T \ge 1$ and every realization $\rho \in [0, 1]^{2 \times T}$ whenever
   $$\eta \;\le\; \eta^*(\gamma) \;:=\; \frac{\gamma(2 - \gamma)}{1 - \gamma}.$$
   In fact, it satisfies the strictly stronger **sample-path round-by-round monotonicity** under common-uniform coupling (which also implies the earlier Babaioff–Sharma–Slivkins pointwise monotonicity of roundwise selection probabilities). The proof reduces to an elementary, exact perfect-square identity:
   $$\left((1-\gamma)s + \frac{\gamma}{2}\right)^2 - \gamma(2-\gamma)\,s(1-s) \;=\; \left(s - \frac{\gamma}{2}\right)^2 \;\ge\; 0 \qquad \forall s \in [0, 1].$$
   In particular, **Auer et al. (2002b)'s canonical parameterization** $\eta = \gamma/2$ satisfies $\eta / \eta^*(\gamma) = \frac{1-\gamma}{2(2-\gamma)} < \frac{1}{4}$ for every $\gamma \in (0, 1)$, so setting $\gamma = \min\!\left(1, \sqrt{\frac{2 \ln 2}{(e - 1)T}}\right)$ simultaneously:
   - **refutes** Slivkins's (2011) conjecture that the EXP3-based MAB allocation rule is not ex-post monotone specifically for **canonical mixed gain-form EXP3 with $k = 2$ arms**, and
   - **resolves** Slivkins's (2011) adversarial open problem for $k = 2$ arms, yielding an ex-post monotone adversarial MAB allocation rule with minimax-optimal worst-case expected regret $O(\sqrt{T \ln 2})$ (and, via Babaioff, Kleinberg & Slivkins 2010/2015's single-call implicit payment reduction with resampling rate $\mu = \frac{1}{2\sqrt{T}}$, a randomized adversarial MAB mechanism that is truthful in expectation over mechanism randomness for every fixed reward table with $O(\sqrt{T})$ regret, breaking the $\tilde{O}(T^{2/3})$ barrier of Babaioff, Sharma & Slivkins 2009/2014).
   - **Corollary 1.2 (Anytime Monotonicity Extension):** Because the coupling holds round-by-round, any deterministic time-varying schedule $(\gamma_t, \eta_t)$ with $\gamma_t \in (0, 1)$ and $0 < \eta_t \le \eta^*(\gamma_t)$ is likewise ex-post monotone without knowing $T$ in advance (and running canonical 2-arm EXP3 in fixed, bid-independent doubling epochs preserves ex-post monotonicity while giving $O(\sqrt{T})$ anytime expected regret).

2. **Theorem 2 (Sharpness of the All-State Update-Map Threshold and Non-Monotonicity Counterexamples for Unmixed, Super-Threshold, and Loss-Form EXP3):**
   The threshold $\eta^*(\gamma) = \frac{\gamma(2-\gamma)}{1-\gamma}$ is exact for monotonicity of the all-state update maps $\Phi_{1,t}, \Phi_{2,t}$ (for any $\eta > \eta^*(\gamma)$, $\partial \Phi_{1,t}/\partial z < 0$ at $\sigma(z) = \gamma/2$ when $b_1 = \rho_{1,t} = 1$). Moreover, concrete finite-game and one-step witnesses show that forced exploration and gain-form updates play an essential role:
   - **(a) Finite-Game Failure of Unmixed Gain-Form EXP3 ($\gamma = 0$):** On the $T = 3$ binary realization $\rho = ((1,0), (0,1), (1,0))$ with $\eta = 5$ and $b_2 = 1/5000$, increasing $b_1$ from $9/10$ to $23/25$ strictly *decreases* Arm 1's expected raw reward $R_1(b_1, b_2; \rho)$.
   - **(b) Universal Small-$\eta$ One-Step State-Map Failure of Unmixed Gain-Form EXP3 ($\gamma = 0$):** For *every* $x = \eta b_2 \in \left(0, \frac{7}{e^7 + 1}\right)$ (in particular every $\eta \in (0, 1/200]$ at $b_2 = 1$), the one-step state transition map $q \mapsto \mathbb{E}[p_{1,t+1} \mid p_{1,t} = q]$ on a single $(0, 1)$ round has strictly negative derivative at the unique root $\epsilon^* \in (0, x/7)$ (equivalently $u^* = x/\epsilon^* > 7$, $q^* = 1 - \epsilon^* \in (1 - x/7, 1)$) of $\epsilon e^{x/\epsilon} = 1 - \epsilon$, with $f'_x(q^*) \le \frac{7}{4} - \frac{u^*}{4} \to -\infty$ as $x \to 0^+$. *(This proves non-monotonicity of the one-step state map for arbitrarily small $\eta$; lifting it to an equal-initialization bid counterexample for all small $\eta$ is not claimed here.)*
   - **(c) Super-Threshold Mixed Gain-Form EXP3 Witness ($\eta > \eta^*(\gamma)$):** On the same $T = 3$ binary realization with $\gamma = 10^{-5}$ and $\eta = 5 > \eta^*(\gamma) = \frac{199999}{9999900000}$, $R_1(23/25, 1/5000; \rho) < R_1(9/10, 1/5000; \rho)$, showing that a tiny nonzero $\gamma$ does not prevent allocation non-monotonicity above $\eta^*(\gamma)$.
   - **(d) Exact $T = 4$ Failure of Unmixed Loss-Form EXP3 ($\gamma = 0$):** Under loss-form EXP3 ($\ell_{i,t} = 1 - b_i \rho_{i,t}$, $\hat{\ell}_{i,t} = \ell_{i,t}\mathbf{1}[I_t = i]/p_{i,t}$), on the $T = 4$ binary realization $\rho = ((1,0), (0,0), (0,0), (1,0))$ with $\eta = 1$ and $b_2 = 1/2$, Arm 1 gets $R_1(0, 1/2; \rho) = 1$ exactly by symmetry, whereas $R_1(1/2, 1/2; \rho) < 991/1000 < 1$. Structurally, on the split coupling event $p(Z_t) < U_t \le p(Z_t')$, positive losses move the two states toward each other and invert the order $Z_{t+1}' \ge Z_{t+1}$ whenever the combined loss decrements exceed $Z_t' - Z_t$.

3. **Theorem 3 (Exact $k = 3$ Cross-Arm Spillover Obstruction for Coordinatewise Antitonicity under Canonical Auer et al. EXP3):**
   For $k = 3$ arms under canonical Auer et al. (2002b) EXP3 ($\eta = \gamma/3$), the $k = 2$ coordinatewise value-function antitonicity invariant ($\partial V_t / \partial u_j \le 0$ for all $j \ge 2$) **provably fails**. Explicitly, at $\gamma = 7/10$, $\eta = 7/30$, $b = (1, 1, 1)$, after $m = 13$ rounds of $(0, 1, 0)$, raising Arm 3's initial log-weight from $u_3 = 0$ to $u_3 = 1$ at $(u_1, u_2) = (0, 3)$ strictly *increases* Arm 1's expected future selection probability $\mathbb{E}[p_{1,14}]$ (by starving Arm 2 of pulls). This rules out the coordinatewise antitonicity invariant for $k = 3$ canonical EXP3 while leaving own-bid ex-post monotonicity from equal initial weights ($u_1 = \dots = u_k = 0$) and alternative $k$-arm rules open for $k \ge 3$.

---

## 3. Formal Model

Fix $k \ge 2$ arms and horizon $T \ge 1$. A **realization** is a fixed reward matrix $\rho = (\rho_{i,t})_{i \in [k],\, t \in [T]} \in [0, 1]^{k \times T}$. An **MAB allocation rule** $\mathcal{A}$ receives a bid vector $b = (b_1, \dots, b_k) \in [0, 1]^k$ at the start. At each round $t = 1, \dots, T$, $\mathcal{A}$ selects a (possibly randomized) arm $I_t \in [k]$ based on $b$ and past history $(I_1, \rho_{I_1, 1}, \dots, I_{t-1}, \rho_{I_{t-1}, t-1})$, observes $\rho_{I_t, t}$, and accrues scaled reward $b_{I_t}\rho_{I_t, t}$.

The expected **raw reward** collected from arm $i$ on realization $\rho$ under bids $b$ is
$$R_i(b; \rho) \;:=\; \mathbb{E}_{\mathcal{A}}\!\left[\sum_{t=1}^T \mathbf{1}[I_t = i]\,\rho_{i,t}\right] \;=\; \sum_{t=1}^T \Pr_{\mathcal{A}}[I_t = i \mid b, \rho]\,\rho_{i,t}.$$
The **adversarial regret** of $\mathcal{A}$ on $(b, \rho)$ is
$$\mathrm{Regret}_T(\mathcal{A}, b; \rho) \;:=\; \max_{i \in [k]} \sum_{t=1}^T b_i \rho_{i,t} \;-\; \sum_{i=1}^k b_i R_i(b; \rho).$$
The rule $\mathcal{A}$ is **ex-post monotone** (equivalent to monotone in the adversarial domain) if for every $\rho \in [0, 1]^{k \times T}$, every $i \in [k]$, every $b_{-i} \in [0, 1]^{k-1}$, and all $0 \le b_i \le b_i' \le 1$,
$$R_i(b_i', b_{-i}; \rho) \;\ge\; R_i(b_i, b_{-i}; \rho).$$

### Mixed Gain-Form EXP3 (Auer, Cesa-Bianchi, Freund & Schapire, 2002b)

Given $\gamma \in [0, 1)$ and $\eta > 0$ (or a deterministic schedule $(\gamma_t, \eta_t)_{t=1}^T$), initialize log-weights $u_{i,1} = 0$ (i.e., $w_{i,1} = 1$) for all $i \in [k]$. At round $t = 1, \dots, T$:
1. Set softmax probabilities $\sigma_{i,t} = \frac{e^{u_{i,t}}}{\sum_{j=1}^k e^{u_{j,t}}}$ and mixed sampling probabilities
   $$p_{i,t} \;=\; (1 - \gamma_t)\,\sigma_{i,t} + \frac{\gamma_t}{k}.$$
2. Draw $I_t \sim p_{\cdot, t}$ independently of past randomness, observe $\rho_{I_t, t}$, and update
   $$u_{i, t+1} \;=\; u_{i,t} + \eta_t\,\frac{b_i \rho_{i,t}}{p_{i,t}}\,\mathbf{1}[I_t = i] \qquad (i \in [k]).$$

Auer et al. (2002b, Theorem 3.1) set $\eta = \gamma / k$, achieving for all $b \in [0, 1]^k$ and $\rho \in [0, 1]^{k \times T}$:
$$\mathrm{Regret}_T(\mathrm{EXP3}, b; \rho) \;\le\; (e - 1)\gamma\, G^* + \frac{k \ln k}{\gamma}, \qquad G^* := \max_{i \in [k]} \sum_{t=1}^T b_i \rho_{i,t} \le T,$$
which for $\gamma = \min\!\left(1, \sqrt{\frac{k \ln k}{(e - 1)T}}\right)$ yields $\mathrm{Regret}_T \le 2\sqrt{(e - 1) k T \ln k}$.

---

## 4. Theorem 1: Complete Resolution for $k = 2$ Arms

### Lemma 1.1 (Exact Perfect-Square Derivative Bound)

For any $\gamma \in (0, 1)$, let $\sigma(z) = (1 + e^{-z})^{-1}$ and $p_\gamma(z) := (1 - \gamma)\sigma(z) + \frac{\gamma}{2}$. Then for all $z \in \mathbb{R}$,
$$0 \;<\; \frac{p_\gamma'(z)}{p_\gamma(z)^2} \;\le\; \frac{1 - \gamma}{\gamma(2 - \gamma)}, \qquad\text{and}\qquad 0 \;<\; \frac{p_\gamma'(z)}{(1 - p_\gamma(z))^2} \;\le\; \frac{1 - \gamma}{\gamma(2 - \gamma)},$$
with equality attained uniquely at $\sigma(z) = \gamma/2$ (for the first bound) and $\sigma(z) = 1 - \gamma/2$ (for the second bound).

**Proof.** Let $s = \sigma(z) \in (0, 1)$. Since $\sigma'(z) = s(1-s)$, we have $p_\gamma'(z) = (1-\gamma)s(1-s) > 0$ and $p_\gamma(z) = (1-\gamma)s + \frac{\gamma}{2} > 0$. Consider the polynomial identity
$$\begin{aligned}
\left((1-\gamma)s + \frac{\gamma}{2}\right)^2 - \gamma(2-\gamma)\,s(1-s)
&= \big((1-\gamma)^2 + \gamma(2-\gamma)\big)s^2 + \big(\gamma(1-\gamma) - \gamma(2-\gamma)\big)s + \frac{\gamma^2}{4} \\
&= s^2 - \gamma s + \frac{\gamma^2}{4} \\
&= \left(s - \frac{\gamma}{2}\right)^2 \;\ge\; 0.
\end{aligned}$$
Hence $\gamma(2-\gamma)\,s(1-s) \le \left((1-\gamma)s + \frac{\gamma}{2}\right)^2$, with equality if and only if $s = \gamma/2$. Multiplying both sides by $\frac{1-\gamma}{\gamma(2-\gamma)\,p_\gamma(z)^2} > 0$ yields
$$\frac{p_\gamma'(z)}{p_\gamma(z)^2} = \frac{(1-\gamma)s(1-s)}{\left((1-\gamma)s + \gamma/2\right)^2} \;\le\; \frac{1-\gamma}{\gamma(2-\gamma)}.$$
For the second inequality, note that $1 - p_\gamma(z) = p_\gamma(-z)$ and $p_\gamma'(-z) = p_\gamma'(z)$, so applying the first inequality at $-z$ immediately yields $\frac{p_\gamma'(z)}{(1 - p_\gamma(z))^2} \le \frac{1-\gamma}{\gamma(2-\gamma)}$ with unique equality at $\sigma(-z) = \gamma/2 \iff \sigma(z) = 1 - \gamma/2$. $\square$

### Theorem 1 (Sample-Path Ex-Post Monotonicity of $k = 2$ Mixed Gain-Form EXP3)

Let $k = 2$, let $T \ge 1$, and let $(\gamma_t, \eta_t)_{t=1}^T$ be any deterministic schedule satisfying $\gamma_t \in (0, 1)$ and
$$0 \;<\; \eta_t \;\le\; \eta^*(\gamma_t) \;:=\; \frac{\gamma_t(2 - \gamma_t)}{1 - \gamma_t} \qquad \forall t \in [T].$$
Then the $k = 2$ mixed gain-form EXP3 allocation rule is **ex-post monotone** on $[0, 1]^2 \times [0, 1]^{2 \times T}$. More strongly, for every realization $\rho \in [0, 1]^{2 \times T}$, every $b_2 \in [0, 1]$, and all $0 \le b_1 \le b_1' \le 1$, under the common-uniform coupling $I_t = 1 \iff U_t \le p_{\gamma_t}(Z_t)$ with independent $U_1, \dots, U_T \sim \mathrm{Unif}[0, 1]$, the log-weight differences $Z_t := u_{1,t} - u_{2,t}$ and $Z_t' := u_{1,t}' - u_{2,t}'$ satisfy **pointwise for every $(U_1, \dots, U_T) \in [0, 1]^T$ and every $t \in [T]$**:
$$Z_t' \;\ge\; Z_t \qquad\text{and}\qquad \mathbf{1}[I_t' = 1] \;\ge\; \mathbf{1}[I_t = 1].$$
By symmetry of the two arms, the analogous statement holds for Arm 2 as $b_2$ increases with $b_1$ fixed.

**Proof.** Fix $\rho \in [0, 1]^{2 \times T}$, $b_2 \in [0, 1]$, $0 \le b_1 \le b_1' \le 1$, and an arbitrary realization of the uniform random variables $(U_1, \dots, U_T) \in [0, 1]^T$. For each round $t \in [T]$, define the two update maps on $\mathbb{R}$:
$$\Phi_{1,t}(z; b) \;:=\; z + \frac{\eta_t b \rho_{1,t}}{p_{\gamma_t}(z)}, \qquad \Phi_{2,t}(z; b_2) \;:=\; z - \frac{\eta_t b_2 \rho_{2,t}}{1 - p_{\gamma_t}(z)}.$$
By Lemma 1.1, since $b, b_2, \rho_{1,t}, \rho_{2,t} \in [0, 1]$ and $\eta_t \le \eta^*(\gamma_t) = \frac{\gamma_t(2-\gamma_t)}{1-\gamma_t}$:
$$\frac{\partial \Phi_{1,t}}{\partial z}(z; b) \;=\; 1 - \eta_t b \rho_{1,t}\,\frac{p_{\gamma_t}'(z)}{p_{\gamma_t}(z)^2} \;\ge\; 1 - \eta_t\,\frac{1-\gamma_t}{\gamma_t(2-\gamma_t)} \;\ge\; 0,$$
$$\frac{\partial \Phi_{2,t}}{\partial z}(z; b_2) \;=\; 1 - \eta_t b_2 \rho_{2,t}\,\frac{p_{\gamma_t}'(z)}{(1 - p_{\gamma_t}(z))^2} \;\ge\; 1 - \eta_t\,\frac{1-\gamma_t}{\gamma_t(2-\gamma_t)} \;\ge\; 0.$$
Therefore, for every $t \in [T]$, both $z \mapsto \Phi_{1,t}(z; b)$ and $z \mapsto \Phi_{2,t}(z; b_2)$ are non-decreasing on $\mathbb{R}$. Furthermore, $\Phi_{1,t}(z; b)$ is non-decreasing in $b$ since $\eta_t \rho_{1,t} / p_{\gamma_t}(z) \ge 0$.

We now prove $Z_t' \ge Z_t$ and $\mathbf{1}[I_t' = 1] \ge \mathbf{1}[I_t = 1]$ by induction on $t = 1, \dots, T$.
- **Base case ($t = 1$):** $Z_1' = 0 = Z_1$.
- **Inductive step:** Assume $Z_t' \ge Z_t$. Because $p_{\gamma_t}(z) = (1 - \gamma_t)\sigma(z) + \gamma_t/2$ is strictly increasing in $z$, we have $p_{\gamma_t}(Z_t') \ge p_{\gamma_t}(Z_t)$. Consequently,
  $$\mathbf{1}[I_t' = 1] \;=\; \mathbf{1}[U_t \le p_{\gamma_t}(Z_t')] \;\ge\; \mathbf{1}[U_t \le p_{\gamma_t}(Z_t)] \;=\; \mathbf{1}[I_t = 1].$$
  To verify $Z_{t+1}' \ge Z_{t+1}$, we check the three exhaustive regimes of $U_t \in [0, 1]$:
  1. **$U_t \le p_{\gamma_t}(Z_t)$ (both runs pull Arm 1):**
     $$Z_{t+1}' \;=\; \Phi_{1,t}(Z_t'; b_1') \;\ge\; \Phi_{1,t}(Z_t'; b_1) \;\ge\; \Phi_{1,t}(Z_t; b_1) \;=\; Z_{t+1}.$$
  2. **$p_{\gamma_t}(Z_t) < U_t \le p_{\gamma_t}(Z_t')$ (the $b_1'$ run pulls Arm 1; the $b_1$ run pulls Arm 2):**
     $$Z_{t+1}' \;=\; Z_t' + \frac{\eta_t b_1' \rho_{1,t}}{p_{\gamma_t}(Z_t')} \;\ge\; Z_t' \;\ge\; Z_t \;\ge\; Z_t - \frac{\eta_t b_2 \rho_{2,t}}{1 - p_{\gamma_t}(Z_t)} \;=\; Z_{t+1}.$$
  3. **$U_t > p_{\gamma_t}(Z_t')$ (both runs pull Arm 2):**
     $$Z_{t+1}' \;=\; \Phi_{2,t}(Z_t'; b_2) \;\ge\; \Phi_{2,t}(Z_t; b_2) \;=\; Z_{t+1}.$$

Thus $Z_t' \ge Z_t$ and $\mathbf{1}[I_t' = 1] \ge \mathbf{1}[I_t = 1]$ hold pointwise for all $t \in [T]$. Multiplying by $\rho_{1,t} \ge 0$, summing over $t = 1, \dots, T$, and taking expectation over $(U_1, \dots, U_T)$ gives
$$R_1(b_1', b_2; \rho) \;=\; \mathbb{E}\!\left[\sum_{t=1}^T \mathbf{1}[I_t' = 1]\,\rho_{1,t}\right] \;\ge\; \mathbb{E}\!\left[\sum_{t=1}^T \mathbf{1}[I_t = 1]\,\rho_{1,t}\right] \;=\; R_1(b_1, b_2; \rho). \qquad \square$$

### Corollary 1.1 (Resolution of Slivkins 2011 for $k = 2$ Arms)

For $k = 2$ arms, Auer et al. (2002b)'s canonical EXP3 with $\eta = \gamma/2$ satisfies
$$\frac{\eta}{\eta^*(\gamma)} \;=\; \frac{1 - \gamma}{2(2 - \gamma)} \;<\; \frac{1}{4} \;<\; 1 \qquad \forall \gamma \in (0, 1).$$
Setting $\gamma = \min\!\left(1, \sqrt{\frac{2\ln 2}{(e-1)T}}\right)$ (note: when $\gamma = 1$, $p_{1,t} \equiv 1/2$ is constant and trivially ex-post monotone; for $k = 2$, $\sqrt{\frac{2\ln 2}{(e-1)T}} < 1$ already holds for all $T \ge 1$) produces an **ex-post monotone** adversarial MAB allocation rule with worst-case adversarial expected regret
$$\mathrm{Regret}_T(\mathrm{EXP3}, b; \rho) \;\le\; 2\sqrt{(e-1)\cdot 2\ln 2 \cdot T} \;<\; 3.09\sqrt{T}$$
for all $b \in [0, 1]^2$ and all $\rho \in [0, 1]^{2 \times T}$. Combined with the single-call implicit payment transformation of Babaioff, Kleinberg & Slivkins (EC 2010 / JACM 2015, arXiv:1004.3630, Theorem 4.5) using resampling parameter $\mu = \frac{1}{2\sqrt{T}}$ (which alters welfare by at most $2\mu T = \sqrt{T}$ on any fixed reward table since the total resampling probability is at most $2\mu$), this yields a randomized adversarial MAB mechanism for $k = 2$ agents that is **truthful in expectation over mechanism randomness for every fixed reward table** with $O(\sqrt{T})$ regret.

### Corollary 1.2 (Anytime $k = 2$ Ex-Post Monotonicity)

For any deterministic horizon-free schedule $\gamma_t \in (0, 1)$ and $\eta_t \in (0, \eta^*(\gamma_t)]$ (e.g., $\gamma_t = \min(1, \sqrt{\frac{2\ln 2}{(e-1)t}})$, $\eta_t = \gamma_t/2$, or a rational schedule $\gamma_t = \frac{1}{\lceil \sqrt{t} \rceil + 1}$), Theorem 1 applies unchanged because $\eta_t \le \eta^*(\gamma_t)$ at every round $t \ge 1$. Thus any such anytime $k = 2$ mixed EXP3 schedule is ex-post monotone on every realization. *(To obtain an anytime $O(\sqrt{T})$ expected regret guarantee as well, one may run canonical 2-arm EXP3 in fixed, bid-independent doubling epochs $T_m = 2^m$, which inherits ex-post monotonicity on every epoch by Theorem 1 and sums to $O(\sqrt{T})$ regret.)*

---

## 5. Theorem 2: Sharpness of the All-State Update-Map Threshold and Non-Monotonicity Counterexamples

### Theorem 2 (Exactness of $\eta^*(\gamma)$ for All-State Update Maps and Concrete Counterexamples)

Notice first that the threshold $\eta^*(\gamma) = \frac{\gamma(2-\gamma)}{1-\gamma}$ is exact for monotonicity of the all-state update maps $\Phi_{1,t}, \Phi_{2,t}$: by Lemma 1.1, whenever $\eta > \eta^*(\gamma)$, setting $b_1 = \rho_{1,t} = 1$ gives $\frac{\partial \Phi_{1,t}}{\partial z}(z; 1) = 1 - \eta \frac{1-\gamma}{\gamma(2-\gamma)} < 0$ at $\sigma(z) = \gamma/2$ (and similarly for $\Phi_{2,t}$ at $\sigma(z) = 1 - \gamma/2$). In addition:

1. **(a) Finite-Game Refutation of Unmixed Gain-Form EXP3 ($\gamma = 0$):**
   Let $k = 2$, $T = 3$, $\gamma = 0$, $\eta = 5$, $b_2 = \frac{1}{5000}$, and $\rho = ((1, 0), (0, 1), (1, 0)) \in \{0, 1\}^{2 \times 3}$. Then
   $$R_1\!\left(\tfrac{23}{25}, \tfrac{1}{5000}; \rho\right) \;<\; R_1\!\left(\tfrac{9}{10}, \tfrac{1}{5000}; \rho\right),$$
   with a strict drop exceeding $4.66 \times 10^{-6}$.
2. **(b) Universal Small-$\eta$ One-Step State-Map Non-Monotonicity of Unmixed Gain-Form EXP3 ($\gamma = 0$):**
   Consider a single $(0, 1)$ round of unmixed gain-form EXP3 ($\gamma = 0$) with $x := \eta b_2 > 0$, mapping pre-round Arm-1 probability $q \in (0, 1)$ to post-round expected Arm-1 probability
   $$f_x(q) \;:=\; q^2 + (1 - q)\,\frac{q}{q + (1 - q) e^{x/(1-q)}}.$$
   For **every** $x \in \left(0, \frac{7}{e^7 + 1}\right)$ (in particular for every $\eta \in (0, 1/200]$ when $b_2 = 1$, since $e^7 < 1097$ gives $\frac{7}{e^7 + 1} > \frac{7}{1098} > \frac{1}{200}$), the equation $\epsilon e^{x/\epsilon} = 1 - \epsilon$ has a **unique root $\epsilon^* \in (0, x/7)$** (equivalently $u^* := x/\epsilon^* > 7$ and $q^* := 1 - \epsilon^* \in (1 - x/7, 1)$; note that strict convexity $h''(\epsilon) = x^2 e^{x/\epsilon}/\epsilon^3 > 0$ produces a second root in $(x/7, 1/2)$), and at this steep root $q^*$,
   $$f_x'(q^*) \;=\; 2q^* - \frac{1}{2} + \frac{1}{4q^*} - \frac{u^*}{4} \;\le\; \frac{7}{4} - \frac{u^*}{4} \;<\; 0.$$
   Moreover, as $x \to 0^+$, $u^* = \ln(1/x) - \ln\ln(1/x) + o(1)$, so $f_x'(q^*) \sim -\frac{1}{4}\ln(1/x) \to -\infty$. *(This establishes non-monotonicity of the one-step state transition map $q \mapsto f_x(q)$ at all small $\eta$; lifting it to an equal-initialization bid comparison across earlier histories is not proved here.)*
3. **(c) Super-Threshold Mixed Gain-Form EXP3 Finite-Game Witness ($\eta > \eta^*(\gamma)$):**
   On the same $T = 3$ binary realization $\rho = ((1, 0), (0, 1), (1, 0))$ with $\gamma = 10^{-5}$, $\eta = 5 > \eta^*(\gamma) = \frac{199999}{9999900000}$, and $b_2 = \frac{1}{5000}$,
   $$R_1\!\left(\tfrac{23}{25}, \tfrac{1}{5000}; \rho\right) \;<\; R_1\!\left(\tfrac{9}{10}, \tfrac{1}{5000}; \rho\right),$$
   with a strict drop exceeding $3.65 \times 10^{-6}$.
4. **(d) Finite-Game Refutation of Unmixed Loss-Form EXP3 ($\gamma = 0$):**
   Consider $k = 2$ unmixed loss-form EXP3 ($p_{1,t} = \sigma(Z_t)$, $\ell_{i,t} = 1 - b_i \rho_{i,t}$, $Z_{t+1} = Z_t - \eta \frac{\ell_{1,t}}{p_{1,t}}\mathbf{1}[I_t = 1] + \eta \frac{\ell_{2,t}}{1 - p_{1,t}}\mathbf{1}[I_t = 2]$). On the $T = 4$ binary realization $\rho = ((1, 0), (0, 0), (0, 0), (1, 0)) \in \{0, 1\}^{2 \times 4}$ with $\eta = 1$ and $b_2 = 1/2$:
   $$R_1\!\left(0, \tfrac{1}{2}; \rho\right) \;=\; 1 \;>\; \frac{991}{1000} \;>\; R_1\!\left(\tfrac{1}{2}, \tfrac{1}{2}; \rho\right)$$
   (a strict drop exceeding $9.21 \times 10^{-3}$).

**Proof of (a) and (c).** For $\rho = ((1, 0), (0, 1), (1, 0))$, Round 1 has $p_{1,1} = 1/2$ independent of $b_1$. If Arm 2 is pulled in Round 1 (probability $1/2$), Arm 1 receives $0$ and $Z_2 = 0$, so Rounds 2–3 do not depend on $b_1$. If Arm 1 is pulled in Round 1 (probability $1/2$), Arm 1 receives $1$ and $Z_2 = 2\eta b_1$, yielding $q = p_\gamma(2\eta b_1)$ and $p_2 = 1 - q$. In Round 2 ($(0, 1)$), Arm 1 receives $0$ and $Z_3$ stays $Z_2$ with probability $q$ or drops to $Z_2 - \eta b_2 / p_2$ with probability $p_2$. In Round 3 ($(1, 0)$), Arm 1's expected raw reward equals $\mathbb{E}[p_\gamma(Z_3)]$. Thus
$$R_1(b_1, b_2; \rho) \;=\; C(b_2, \eta, \gamma) + \frac{1}{2}\Big(1 + q^2 + (1-q)\,p_\gamma\!\big(2\eta b_1 - \tfrac{\eta b_2}{1 - q}\big)\Big),$$
where $C(b_2, \eta, \gamma) = \frac{1}{2}\big(\frac{1}{4} + \frac{1}{2} p_\gamma(-2\eta b_2)\big)$ is independent of $b_1$. Evaluating this exact closed form via rigorous zero-float rational interval enclosures of $\exp$ (`verify.py`, Check 4) certifies $R_1(23/25, 1/5000; \rho) < R_1(9/10, 1/5000; \rho)$ at both $\gamma = 0$ and $\gamma = 10^{-5}$. $\square$

**Proof of (b).** Fix any $x \in \left(0, \frac{7}{e^7 + 1}\right)$ and consider $h(\epsilon) := \epsilon e^{x/\epsilon} - (1 - \epsilon)$ on $(0, x/7]$. Since $x < \frac{7}{e^7 + 1}$, we have $x/7 < \frac{1}{e^7 + 1} < \frac{1}{2}$. For every $\epsilon \in (0, x/7]$, we have $x/\epsilon \ge 7$ and therefore
$$h'(\epsilon) \;=\; e^{x/\epsilon}\!\left(1 - \frac{x}{\epsilon}\right) + 1 \;\le\; 1 - 6 e^7 \;<\; 0,$$
so $h$ is strictly decreasing on $(0, x/7]$. Moreover, $\lim_{\epsilon \to 0^+} h(\epsilon) = +\infty$, while at the right endpoint $\epsilon = x/7$,
$$h(x/7) \;=\; \frac{x}{7}(e^7 + 1) - 1 \;<\; 0.$$
By the Intermediate Value Theorem and strict monotonicity, $h$ has a unique root $\epsilon^* \in (0, x/7)$. Setting $q^* := 1 - \epsilon^* \in (1 - x/7, 1) \subset (1/2, 1)$ and $u^* := x/\epsilon^* > 7$, we have $e^{u^*} = q^*/\epsilon^*$ and $D := q^* + \epsilon^* e^{u^*} = 2q^*$.

Now differentiate $f_x(q) = q^2 + \frac{\epsilon q}{D}$ with respect to $q$ (using $\epsilon = 1 - q$, $u = x/\epsilon$, $\frac{d\epsilon}{dq} = -1$, $\frac{du}{dq} = \frac{x}{\epsilon^2} = \frac{u}{\epsilon}$, and $\frac{dD}{dq} = 1 - e^u + \epsilon e^u \frac{u}{\epsilon} = 1 + e^u(u - 1)$):
$$f_x'(q) \;=\; 2q + \frac{(1 - 2q)D - \epsilon q\big(1 + e^u(u - 1)\big)}{D^2}.$$
Substituting $e^{u^*} = q^*/\epsilon^*$ and $D = 2q^*$ at $q = q^*$ gives
$$\begin{aligned}
f_x'(q^*)
&= 2q^* + \frac{(1 - 2q^*)(2q^*) - (1 - q^*)q^* - (q^*)^2(u^* - 1)}{4(q^*)^2} \\
&= 2q^* + \frac{2 - 4q^* - 1 + q^* - q^* u^* + q^*}{4q^*} \\
&= 2q^* - \frac{1}{2} + \frac{1}{4q^*} - \frac{u^*}{4}.
\end{aligned}$$
Finally, for every $q \in [1/2, 1]$, the exact algebraic identity
$$\frac{7}{4} - \left(2q - \frac{1}{2} + \frac{1}{4q}\right) \;=\; \frac{(1 - q)(8q - 1)}{4q} \;\ge\; 0$$
implies $2q^* - \frac{1}{2} + \frac{1}{4q^*} \le \frac{7}{4}$. Since $u^* > 7$, we obtain $f_x'(q^*) \le \frac{7 - u^*}{4} < 0$. Because $\epsilon^* = x/u^*$ solves $u^* e^{u^*} = q^*/x$ with $q^* \to 1$, we have $u^* = \ln(1/x) - \ln\ln(1/x) + o(1)$ and hence $f_x'(q^*) \sim -\frac{1}{4}\ln(1/x) \to -\infty$ as $x \to 0^+$. $\square$

*(Note: The domain of Theorem 2(b) is precisely $0 < x < \frac{7}{e^7 + 1} \approx 0.006377$, which strictly contains $(0, 1/200]$.)*

**Proof of (d).** On $\rho = ((1, 0), (0, 0), (0, 0), (1, 0))$ with $\eta = 1$ and $b_2 = 1/2$:
- When $b_1 = 0$, every round $t \in \{1, 2, 3, 4\}$ has $\ell_{1,t} = 1 - 0 \cdot \rho_{1,t} = 1$ and $\ell_{2,t} = 1 - \frac{1}{2} \cdot 0 = 1$. Because the loss vector is $(1, 1)$ in every round and $Z_1 = 0$, the distribution of $Z_t$ is symmetric around $0$ for every $t$, so $\mathbb{E}[p_{1,t}] = \mathbb{E}[\sigma(Z_t)] = \frac{1}{2}$ for all $t \in \{1, 2, 3, 4\}$. Hence $R_1(0, 1/2; \rho) = \frac{1}{2} \cdot 1 + 0 + 0 + \frac{1}{2} \cdot 1 = 1$ exactly.
- When $b_1 = 1/2$, Arm 1 has loss $\ell_{1,1} = 1/2$ in Round 1 and $(1, 1)$ in Rounds 2–3, yielding $2^3 = 8$ trajectories before Round 4. Exact zero-float rational interval evaluation over all 8 trajectories (`verify.py`, Check 6) certifies $R_1(1/2, 1/2; \rho) < 991/1000 < 1$ (specifically $R_1(1/2, 1/2; \rho) \approx 0.990785$).

*Structural insight:* In loss-form EXP3, pulling Arm 1 *decreases* $Z_t$ while pulling Arm 2 *increases* $Z_t$. Consequently, on the Case-2 split event $p(Z_t) < U_t \le p(Z_t')$, the two trajectories move toward each other, changing the gap from $Z_t' - Z_t$ to $(Z_t' - Z_t) - \eta\!\left(\frac{\ell_{1,t}'}{p_1(Z_t')} + \frac{\ell_{2,t}}{1 - p_1(Z_t)}\right)$, which inverts the order $Z_{t+1}' \ge Z_{t+1}$ whenever the combined loss decrements exceed $Z_t' - Z_t$. $\square$

---

## 6. Theorem 3: Exact $k = 3$ Cross-Arm Spillover Obstruction for Canonical Auer et al. EXP3

Why does the $k = 2$ proof of Theorem 1 not immediately extend to $k \ge 3$ arms? For general $k \ge 2$, the natural multidimensional generalization of the $k = 2$ monotonicity invariant on the future expected raw reward $V_t(u_1, \dots, u_k)$ of Arm 1 is:
$$\frac{\partial V_t}{\partial u_1}(u) \;\ge\; 0 \qquad\text{and}\qquad \frac{\partial V_t}{\partial u_j}(u) \;\le\; 0 \quad \forall j \in \{2, \dots, k\}.$$
Differentiating the Bellman recursion $V_t(u) = p_1(u)\rho_{1,t} + \sum_{j=1}^k p_j(u) V_{t+1}(u + \frac{\eta b_j \rho_{j,t}}{p_j(u)} e_j)$ with respect to $u_m$ ($m \ge 2$) produces a probability-derivative cross-arm spillover contribution on any round where $\rho_{m,t} = 0$ and some other arm $j \in \{2, \dots, k\} \setminus \{m\}$ has $\rho_{j,t} > 0$:
$$-\frac{\partial p_j}{\partial u_m}\Big(V_{t+1}(u) - V_{t+1}\!\big(u + \tfrac{\eta b_j \rho_{j,t}}{p_j(u)} e_j\big)\Big) \;=\; +(1-\gamma)\sigma_j \sigma_m\,\Big(V_{t+1}(u) - V_{t+1}\!\big(u + \tfrac{\eta b_j \rho_{j,t}}{p_j(u)} e_j\big)\Big),$$
which is strictly positive whenever $V_{t+1}(u) > V_{t+1}\!\big(u + \tfrac{\eta b_j \rho_{j,t}}{p_j(u)} e_j\big)$ (alongside the jump-location derivative term in the full Bellman derivative). Economically, raising Arm $m$'s weight steals probability from Arm $j$, starving Arm $j$ of updates that would otherwise suppress Arm 1. Theorem 3 exhibits an explicit $k = 3$ witness showing that this spillover genuinely reverses the sign of $V_t(u_1, u_2, u_3)$ as a function of $u_3$ even for **canonical Auer et al. (2002b) EXP3** ($\eta = \gamma/3$).

### Theorem 3 (Cross-Arm Spillover Reversal at $k = 3$ under Canonical $\eta = \gamma/3$)

Consider $k = 3$ canonical Auer et al. (2002b) EXP3 with $\gamma = \frac{7}{10}$, $\eta = \frac{\gamma}{3} = \frac{7}{30}$, and $b = (1, 1, 1)$. Starting from log-weight vector $u = (u_1, u_2, u_3)$, run $m = 13$ consecutive rounds with raw reward vector $(0, 1, 0)$, and let $E(u_1, u_2, u_3) := \mathbb{E}[p_{1, 14} \mid u_{\cdot, 1} = u]$ denote Arm 1's expected selection probability on Round 14. Then
$$E(0, 3, 1) \;>\; E(0, 3, 0),$$
with $E(0, 3, 1) - E(0, 3, 0) > 10^{-6}$ (specifically $\approx 1.4355 \times 10^{-6}$).

**Proof.** Because $\rho_{1,t} = \rho_{3,t} = 0$ for all $t \in \{1, \dots, 13\}$, only $u_2$ evolves across the $m = 13$ rounds: at each round, with probability $p_2(u)$ Arm 2 is pulled and $u_2 \mapsto u_2 + \frac{\eta}{p_2(u)}$, and with probability $1 - p_2(u)$ Arm 2 is not pulled and $u_2$ is unchanged. This produces a binary decision tree of exactly $2^{13} = 8{,}192$ trajectories. Evaluating all $8{,}192$ trajectories in pure-integer fixed-scale interval arithmetic at scale $10^{15}$ (`verify.py`, Check 7) rigorously certifies $\mathrm{lo}(E(0, 3, 1)) > \mathrm{hi}(E(0, 3, 0))$ with gap exceeding $10^{-6}$. $\square$

*Remark on the $k \ge 3$ frontier:* Theorem 3 proves that any proof of ex-post monotonicity for $k \ge 3$ canonical EXP3 (if true) cannot rely on the coordinatewise value-function monotonicity invariant $\partial V_t / \partial u_j \le 0$ ($j \ge 2$) or on 1-dominance path coupling $u' \succeq_1 u$. Resolving whether $\partial R_1 / \partial b_1 \ge 0$ nevertheless holds for $k \ge 3$ canonical EXP3 starting from $u_1 = \dots = u_k = 0$ (or constructing a distinct $k$-arm ex-post monotone $\tilde{O}(\sqrt{kT})$ rule) is the precise remaining frontier of Slivkins (COLT 2011).

---

## 7. Scope of Verification (`verify.py`)

The strictly zero-float verifier `verify.py` (using only Python `int` and `fractions.Fraction`, with AST self-audit rejecting all float/complex literals and float-capable libraries) performs the following checks, distinguishing certified strict interval inequalities, finite sample / interval-overlap consistency checks, and analytic proofs:

| Check | Claim Checked | Exact Scope in `verify.py` |
|---|---|---|
| Check 0a | Zero-float code hygiene | AST walk rejecting float/complex constants, `float()`/`complex()`, and float-capable modules |
| Check 0b | Deliverable & prior-art hygiene | Verifies `proof.md`, `verify.py`, `prior-art.json` exist, contain zero host-path prefixes, and `prior-art.json` parses cleanly |
| Check 1 | Lemma 1.1 algebraic identity & $\eta^*(\gamma)$ ratio | Finite-grid exact `Fraction` checks of the perfect-square identity, exact equality at $s = \gamma/2$, and $\eta_{\text{Auer}}/\eta^*(\gamma) = \frac{1-\gamma}{2(2-\gamma)} < \frac{1}{4}$ |
| Check 2 | Theorem 1 finite-game consistency checks ($k = 2$) | Finite sample check of 972 coupled paths at $\eta = \gamma/2$ and $\eta = \eta^*(\gamma)$ (certifying `a_lo == 1 => a_hi == 1` and non-separation of $Z_t'$ vs. $Z_t$ intervals), plus all $64$ binary $T = 3$ realizations at canonical $\eta = \gamma/2$ (non-separation + strict increase on nontrivial tables) |
| Check 3 | Corollary 1.2 anytime schedule consistency check | Exact rational check $\eta_t < \eta^*(\gamma_t)$ plus 32 coupled sample paths on a $T = 5$ alternating table (certifying `a_lo == 1 => a_hi == 1` and interval non-separation) |
| Check 4 | Theorem 2(a) & 2(c) ($T = 3$ unmixed $\gamma = 0$ & super-threshold $\gamma = 10^{-5}$ gain-EXP3 witnesses) | **Certified strict interval inequalities** (`hi(R_1(23/25)) < lo(R_1(9/10))`, drop $> 3 \times 10^{-6}$) on $\rho = ((1,0),(0,1),(1,0))$, $\eta = 5$, $b_2 = 1/5000$ |
| Check 5 | Theorem 2(b) small-$\eta$ one-step derivative witness ($\gamma = 0$) | Finite-grid check of $\frac{7}{4} - (2q - \frac{1}{2} + \frac{1}{4q}) = \frac{(1-q)(8q-1)}{4q} \ge 0$ plus **certified strict interval proof** of $f'_x(q) < 0$ at four explicit rational points $(x, u)$ down to $x = 10^{-6}$ |
| Check 6 | Theorem 2(d) ($T = 4$ unmixed loss-form EXP3 witness) | **Certified strict interval inequality** over all $2^3 = 8$ trajectories: $R_1(0, 1/2) = 1 > 991/1000 > \mathrm{hi}(R_1(1/2, 1/2))$ |
| Check 7 | Theorem 3 ($k = 3$ canonical Auer et al. EXP3 spillover witness) | **Certified strict integer-interval inequality** ($S = 10^{15}$) over all $2^{13} = 8{,}192$ paths: $\mathrm{lo}(E(0, 3, 1)) > \mathrm{hi}(E(0, 3, 0))$ with gap $> 10^{-6}$ |

*Note on Scope:* Checks 4, 5 (at four scales), 6, and 7 certify strict rational interval inequalities for the explicit counterexample/witness claims. Checks 1, 2, and 3 are finite consistency and sample-path checks (where overlapping intervals confirm non-violation rather than proving a universal inequality). The universal quantifiers over all real $z \in \mathbb{R}$, all $T \ge 1$, all $\rho \in [0, 1]^{2 \times T}$, and all $x \in (0, \frac{7}{e^7+1})$, as well as the regret bounds and implicit-payment reduction, are established by the analytic proofs in Sections 4–5 above.

---

## References

- Archer, A. and Tardos, E. (2001). Truthful mechanisms for one-parameter agents. *42nd IEEE FOCS*, pp. 482–491.
- Auer, P., Cesa-Bianchi, N., Freund, Y., and Schapire, R. E. (2002b). The nonstochastic multiarmed bandit problem. *SIAM Journal on Computing*, 32(1):48–77.
- Awerbuch, B. and Kleinberg, R. (2008). Online linear optimization and adaptive routing. *Journal of Computer and System Sciences*, 74(1):97–114.
- Babaioff, M., Kleinberg, R., and Slivkins, A. (2010 / 2015). Truthful mechanisms with implicit payment computation. *11th ACM EC* (2010), pp. 43–52; *Journal of the ACM*, 62(2), 2015. `arXiv:1004.3630`.
- Babaioff, M., Sharma, Y., and Slivkins, A. (2009 / 2014). Characterizing truthful multi-armed bandit mechanisms. *10th ACM EC* (2009), pp. 79–88; *SIAM Journal on Computing*, 2014. `arXiv:0812.2291`.
- Devanur, N. and Kakade, S. M. (2009). The price of truthfulness for pay-per-click auctions. *10th ACM EC*, pp. 99–106.
- Myerson, R. B. (1981). Optimal auction design. *Mathematics of Operations Research*, 6(1):58–73.
- Slivkins, A. (2011). Monotone multi-armed bandit allocations. *Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011)*, PMLR Vol. 19, pp. 829–833.
