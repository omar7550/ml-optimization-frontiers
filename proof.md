# Exact Stability Frontier, Tribonacci Phase Transition, and Davis–Yin Separation for Generalized Forward–Backward Splitting

## 1. Anchor Problem, Historical Context, and Summary of Breakthroughs

### 1.1 Primary Anchor Paper

This work resolves the exact step-size and relaxation convergence frontier on $[t_c, \infty)$ for smooth convex optimization and across all $(0, \infty)^2$ for general cocoercive operators (including boundary convergence at $\lambda = 2 - t/2$ for $t \in (0, 4) \setminus \{2\}$), establishes an explicit sufficient super-cocoercive two-step lifted curve on $(0, t_c)$, proves strict gradient-versus-cocoercive and GFB-versus-Davis–Yin separations on $(0, \infty) \setminus \{2\}$, and proves unbounded-stepsize linear convergence for the **Generalized Forward–Backward Splitting (`GFB`)** algorithm introduced in the landmark paper:

> **Hugo Raguet, Jalal Fadili, and Gabriel Peyré**, *"A Generalized Forward-Backward Splitting,"* **SIAM Journal on Imaging Sciences**, vol. 6, no. 3, pp. 1199–1226, 2013.
> **DOI:** `10.1137/120872802` · **arXiv:** `1108.4404` · **OpenAlex ID:** `W2030254567` (**412 citations**, verified live via OpenAlex API; 284 via Crossref).

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$. We consider the composite monotone inclusion and convex minimization problem
$$
0 \;\in\; C(x) + \sum_{i=1}^n B_i(x), \qquad n \ge 1, \tag{1}
$$
where $B_1, \dots, B_n \colon \mathcal{H} \rightrightarrows \mathcal{H}$ are maximally monotone operators with $\operatorname{zer}\!\bigl(C + \sum_{i=1}^n B_i\bigr) \neq \emptyset$, and $C \colon \mathcal{H} \to \mathcal{H}$ is either:
- **(Optimization / Gradient Class $\mathcal{F}_{0,L}$):** $C = \nabla f$ for a convex, Fréchet differentiable function $f \colon \mathcal{H} \to \mathbb{R}$ with $L$-Lipschitz continuous gradient ($L > 0$), or
- **(General Cocoercive Class $\mathcal{C}_{1/L}$):** $C$ is $L^{-1}$-cocoercive, i.e., $\langle C(x) - C(y), x - y\rangle \ge L^{-1}\|C(x) - C(y)\|^2$ for all $x, y \in \mathcal{H}$.

Given positive weights $\boldsymbol{\omega} = (\omega_1, \dots, \omega_n) \in \Delta_n^{++} := \{\omega \in (0, 1]^n : \sum_{i=1}^n \omega_i = 1\}$, step size $\gamma > 0$ (dimensionless step size $t := \gamma L > 0$), and relaxation parameter $\lambda > 0$, `GFB` initializes $z^0 = (z_1^0, \dots, z_n^0) \in \mathcal{H}^n$ and iterates for $k = 0, 1, 2, \dots$:
$$
\begin{aligned}
x^k &\;:=\; \sum_{i=1}^n \omega_i z_i^k, \\
y_i^k &\;:=\; J_{\frac{\gamma}{\omega_i} B_i}\!\bigl(2 x^k - z_i^k - \gamma C(x^k)\bigr), \qquad i = 1, \dots, n, \\
z_i^{k+1} &\;:=\; z_i^k + \lambda\,(y_i^k - x^k), \qquad\qquad\qquad\;\;\, i = 1, \dots, n,
\end{aligned}
\tag{2}
$$
where $J_{\tau B} := (\operatorname{Id} + \tau B)^{-1}$ is the resolvent. Note that $n = 1$ ($\omega_1 = 1$, $z_1^k = x^k$) reduces identically to **Relaxed Forward–Backward Splitting** (`RFB` / relaxed proximal gradient): $x^{k+1} = x^k + \lambda\bigl(J_{\gamma B}(x^k - \gamma C(x^k)) - x^k\bigr)$.

### 1.2 Evolution of Prior Parameter Bounds

In the published *SIIMS* edition (Theorems 2.1 and 4.17; corresponding to Theorems 2.1 and 4.1 in `arXiv:1108.4404`, with $\beta = 1/L$), Raguet, Fadili, and Peyré proved convergence via Ogura–Yamada averagedness composition strictly inside:
$$
0 < \gamma L < 2, \qquad 0 < \lambda < \min\!\left(\frac{3}{2},\; \frac{1}{2} + \frac{1}{\gamma L}\right), \tag{RFP-2013}
$$
and explicitly noted in Section 7 (Conclusion) of `arXiv:1108.4404v3` that *"establishing convergence rates (on the objective) and designing multistep accelerations are possible perspectives that we leave to a future work"* (note that the published *SIIMS* journal manuscript, `hal-00613637`, uses Section 5 for its conclusion and omits this sentence). Subsequent milestones enlarged the guaranteed $(t, \lambda)$-region and probed its tightness across cocoercive and quadratic subclasses:
1. **Liang, Fadili & Peyré (*EUSIPCO* 2014, `arXiv:1310.6636`, Proposition 2.1):** Established $\frac{2}{4 - \gamma L}$-averagedness of the composed `GFB` operator on $0 < \gamma L < 2$ — already yielding the sharper `GFB` relaxation bound $0 < \lambda < 2 - \frac{\gamma L}{2}$ for $0 < \gamma L < 2$ — together with $O(1/\sqrt{K})$ pointwise and $O(1/K)$ ergodic fixed-point residual rates (with the ergodic rate restricted to $\lambda \in (0, 1)$).
2. **Combettes & Yamada (*JMAA* 2015, `10.1016/j.jmaa.2014.11.044`, `arXiv:1407.5100`, 128 cites):** Tight averagedness of compositions on $0 < \gamma L < 2$, $0 < \lambda < 2 - \frac{\gamma L}{2}$.
3. **Davis & Yin (*Set-Valued Var. Anal.* 2017, `10.1007/s11228-017-0421-z`, 436 cites) & Raguet (*Optim. Lett.* 2019, `arXiv:1704.06948`):** Three-operator splitting (`DYS`) / Forward–Douglas–Rachford yielding $0 < \gamma L < 2$, $0 < \lambda < 2 - \frac{\gamma L}{2}$.
4. **Condat, Kitahara, Contreras & Hirabayashi (*SIAM Rev.* 2023, `10.1137/20M1379344`, `arXiv:1912.00137`, Theorem 3.8):** Established a gradient-specific relaxed forward–backward ($n = 1$) convergence guarantee for **convex quadratic** smooth objectives on $0 < \gamma L \le 1$ and $0 < \lambda < 2$ (including $t = 1, \, 0 < \lambda < 2$), already exceeding $\lambda < 2 - \frac{\gamma L}{2}$ in the $n = 1$ quadratic subclass.
5. **Huang, Ryu & Yin (*JMAA* 2020, `10.1016/j.jmaa.2020.124211`, `arXiv:1912.01593`; Xinmeng Huang, Ernest K. Ryu, Wotao Yin):** Via scaled relative graphs (complex disk-product constructions), established tight averagedness coefficients for forward–backward and Davis–Yin splitting on $0 < \gamma L < 2$, implying the strict-exterior forward–backward converse $\lambda > 2 - \frac{\gamma L}{2}$ for $0 < \gamma L < 2$ (which transfers to `GFB` for arbitrary weights $\boldsymbol{\omega} \in \Delta_n^{++}$ via diagonal initialization) and general cocoercive sharpness for `DYS` on that range.
6. **Giselsson & Moursi (*Fixed Point Theory Algorithms Sci. Eng.* 2021, `10.1186/s13663-021-00709-0`, `arXiv:1912.13165`, §8.2):** Characterized exact 2D composition regions of firmly nonexpansive and cocoercive-forward operators and showed that for $\gamma L > 4$ the exact forward–backward composition region extends to the right of $1$, which yields planar divergence for every positive relaxation $\lambda > 0$ (transferring to `GFB` via diagonal initialization).
7. **Dao & Phan (*Fixed Point Theory Algorithms Sci. Eng.* 2021, `10.1186/s13663-021-00701-8`, `arXiv:2104.05460`, Corollary 4.2):** Established $\frac{2\lambda}{4 - \gamma L}$-averagedness and weak convergence of constant-relaxation `DYS` across the full open region $0 < \gamma L < 4$, $0 < \lambda < 2 - \frac{\gamma L}{2}$, which transfers directly to relaxed `GFB` via the product-space reduction.
8. **Aragón-Artacho & Torregrosa-Belén (*Set-Valued Var. Anal.* 2022, `10.1007/s11228-022-00631-6`, `arXiv:2108.01318`, Theorem 3.3):** Gave a direct proof (without relying on operator averagedness) of weak convergence of `DYS` on the same open region, likewise transferring to relaxed `GFB` via the product-space reformulation:
$$
0 < \gamma L < 4, \qquad 0 < \lambda < 2 - \frac{\gamma L}{2}. \tag{DP-2021 / ATB-2022}
$$

Outside the $n = 1$ convex quadratic subclass covered on $0 < \gamma L \le 1$ by Condat et al. (Theorem 3.8), prior `GFB` and `DYS` convergence analyses treated $C = \nabla f$ solely through its $L^{-1}$-cocoercivity and treated `GFB` as a special case of `DYS` in product space. Consequently, for **general (non-quadratic) smooth convex optimization $f \in \mathcal{F}_{0,L}$ and multi-operator `GFB` ($n \ge 1$)**, two barriers remained open: (i) the **step-size ceiling $\gamma L < 4$** (and $\gamma L < 2$ in the original `GFB` theorem), and (ii) the **cocoercive relaxation ceiling $\lambda < 2 - \frac{\gamma L}{2}$** (e.g., $\lambda < \frac{3}{2}$ at $\gamma = 1/L$); moreover, for general cocoercive operators $C \in \mathcal{C}_{1/L}$, convergence on the exact constant-relaxation boundary $\lambda = 2 - \frac{\gamma L}{2}$ for $\gamma L \in (0, 4) \setminus \{2\}$ and a single unified converse covering $t \in [2, 4]$ alongside $(0, 2)$ and $(4, \infty)$ remained unresolved.

### 1.3 Summary of Main Results

We shatter both barriers simultaneously by exploiting two structures that prior operator-averagedness proofs discarded: **(I)** the **gradient / Bregman potential structure** of $C = \nabla f$, and **(II)** the **exact linear consensus subspace** of `GFB` ($x^k = \sum_i \omega_i z_i^k$), which decouples the centered coordinates $\tilde{z}_i^k = z_i^k - x^k$ from the mean coordinate $x^k$.

Let $T \approx 1.839286755214$ denote the **Tribonacci constant** (unique real root of $T^3 = T^2 + T + 1$), and set $s_c := T^{-1} \approx 0.543689012692$ (unique real root of $1 - s - s^2 - s^3 = 0$),
$$
t_c \;:=\; 1 + T^{-2} \;=\; \frac{2}{1 + T^{-1}} \;\approx\; 1.295597742522, \qquad \lambda_c \;:=\; 1 + T^{-1} \;=\; \frac{2}{t_c} \;\approx\; 1.543689012692.
$$
Define the continuous, strictly decreasing algebraic curve $\lambda_{\mathrm{lift}} \colon (0, t_c] \to [\lambda_c, 2)$ as the unique inverse of
$$
t_{\max}(\lambda) \;:=\; \frac{2 - \lambda}{2}\!\left(\sqrt{\lambda^2 + 1} + \lambda - 1\right)^2 \qquad (\lambda \in [\lambda_c, 2)), \tag{3}
$$
equivalently characterized as the larger-$t$ branch of the quartic-in-$\lambda$, quadratic-in-$t$ equation
$$
\bigl(t - \lambda(2 - \lambda)\bigr)^2 \;=\; 2\,t\,(2 - \lambda)\,(\lambda - 1)^2, \qquad \lambda \in [\lambda_c, 2), \quad t > \lambda(2 - \lambda), \tag{4}
$$
and assemble the piecewise guaranteed boundary
$$
\lambda^\star(t) \;:=\; \begin{cases}
\lambda_{\mathrm{lift}}(t), & 0 < t \le t_c, \\[4pt]
\dfrac{2}{t}, & t \ge t_c.
\end{cases}
\tag{5}
$$

| Theorem | Regime / Problem Class | Exact Result Established |
|---|---|---|
| **Theorem 1** | $C = \nabla f \in \mathcal{F}_{0,L}$, arbitrary $n \ge 1$, **$t \ge 2$** | **Zero-gap necessary & sufficient frontier $0 < \lambda < \frac{2}{t}$ for ALL $t \ge 2$** (completely abolishing the $2/L$ and $4/L$ walls!), with 1-step function-augmented Lyapunov $V_k = \|z^k - z^*\|_{\boldsymbol{\omega}}^2 + \frac{2(\gamma L - 2)}{L} D_f(x^k, x^*)$, $O(1/K)$ best-iterate squared residual norm & ergodic Bregman rates, and Hilbert-space weak convergence. |
| **Theorem 2** | $C = \nabla f \in \mathcal{F}_{0,L}$, arbitrary $n \ge 1$, **$0 < t < 2$** | **Two-step lifted GFB Lyapunov** certifying global Hilbert-space weak convergence and $O(1/K)$ best-iterate squared residual norm decay for **all $0 < \lambda < \lambda^\star(t)$**: zero-gap necessary & sufficient $\lambda^\star(t) = \frac{2}{t}$ on $[t_c, 2)$ (single-interval Bernstein certificate on $[0, 5/9]$), and an explicit **sufficient** rank-1 algebraic curve $\lambda_{\mathrm{lift}}(t) > 2 - \frac{t}{2}$ on $(0, t_c]$ (strictly certifying $0 < \lambda < \lambda_{\mathrm{lift}}(t)$) with **$\lambda_{\mathrm{lift}}(1) = \sqrt{3} \approx 1.73205$** (vs. $1.50$) and small-$t$ slope $-\frac{3-\sqrt{5}}{4} = -\frac{1}{2\varphi^2} \approx -0.19098$ (vs. $-0.50$). |
| **Theorem 3** | General non-gradient $C \in \mathcal{C}_{1/L}$, arbitrary $n \ge 1$ | **Complete necessary & sufficient cocoercive convergence region (uniform over Hilbert spaces with $\dim \mathcal{H} \ge 2$):** $\mathcal{R}_{\mathrm{coc}} = \{0 < t < 4,\; 0 < \lambda \le 2 - \frac{t}{2}\} \setminus \{(2, 1)\}$ — combining prior open-region sufficiency (Dao–Phan 2021 Cor. 4.2; Aragón-Artacho–Torregrosa-Belén 2022 Thm. 3.3) with a **new proof of boundary weak convergence at constant relaxation $\lambda = 2 - \frac{t}{2}$ for every $t \in (0, 4) \setminus \{2\}$**, the isolated quadratic two-cycle at $(2, 1)$, and a unified 2D strict-exterior converse across all $t \in (0, \infty)$ (bridging Huang–Ryu–Yin 2020 on $0 < t < 2$ and Giselsson–Moursi 2021 §8.2 on $t > 4$, and covering $t \in [2, 4]$). Gradient structure strictly enlarges GFB stability at **every** $t \in (0, \infty) \setminus \{2\}$ (sharing $\lambda < 1$ at $t = 2$). |
| **Theorem 4** | **GFB vs. General Davis–Yin (`DYS`)** with $C = \nabla f$ | **Strict separation for every $t \in (0, \infty) \setminus \{2\}$** (both methods share the exact sharp ceiling $\lambda < 1$ at $t = 2$): **(a) Pure convex optimization on $(0, 2)$:** 2-subspace + rank-1 quadratic DYS hits exact eigenvalue $\mu_1 = -\frac{4}{4 - t}$ ($\cos\phi = \frac{t}{4-t}$, $\theta = \frac{\phi}{2}$), **already cycling (period 2) at equality $\lambda = 2 - \frac{t}{2}$** along its displayed eigenvector and diverging exponentially for $\lambda > 2 - \frac{t}{2}$, while GFB converges for all $0 < \lambda < \lambda^\star(t)$ with $\lambda^\star(t) > 2 - \frac{t}{2}$. **(b) Monotone $A, B$ + quadratic $f(x) = \frac{L}{2}\|x\|^2$ on $(0, \infty) \setminus \{2\}$:** for each exterior pair $(t, \lambda)$, DYS with $A = B = \frac{s}{\gamma} J$ (for $s > 0$ sufficiently large) diverges exponentially, so DYS cannot exceed $0 < t < 4, \, \lambda \le 2 - \frac{t}{2}$. |
| **Theorem 5** | Strongly convex $f \in \mathcal{F}_{\mu, L}$, **$t \ge 2$**, $0 < \lambda < \frac{2}{t}$ | **Unbounded-stepsize global linear contraction** $V_{k+1} \le (1 - \eta) V_k$ for all $t \ge 2, \; 0 < \lambda < \frac{2}{t}$: (a) for $n = 1$ (`RFB`) with arbitrary maximally monotone $B$, and (b) for arbitrary $n \ge 2$ (`GFB`) with $L_i$-Lipschitz maximally monotone $B_i$ (plus sharp counterexample showing regularity on $B_i$ is necessary for $z^k$-contraction when $n \ge 2$). |

**Delineation of prior partial overlaps vs. new contributions:** Prior literature already establishes six specific pieces that overlap with subsets of the parameter space: (a) **Liang, Fadili & Peyré (`arXiv:1310.6636`, Proposition 2.1)** already gave the sharper `GFB` relaxation bound $0 < \lambda < 2 - t/2$ on $0 < t < 2$ via $\frac{2}{4-t}$-averagedness; (b) **Dao & Phan (`arXiv:2104.05460`, Corollary 4.2)** established the full constant-relaxation open `DYS` convergence region $0 < t < 4, \, 0 < \lambda < 2 - t/2$ (transferring to `GFB` via the product-space reduction); (c) **Aragón-Artacho & Torregrosa-Belén (`arXiv:2108.01318`, Theorem 3.3)** gave a direct proof of the same open convergence region; (d) **Condat, Kitahara, Contreras & Hirabayashi (`arXiv:1912.00137`, Theorem 3.8)** gave a gradient-specific relaxed forward–backward ($n = 1$) convergence result for **convex quadratic** smooth objectives on $0 < t \le 1, \, 0 < \lambda < 2$ (including $t = 1, \, 0 < \lambda < 2$); (e) **Huang, Ryu & Yin (`arXiv:1912.01593`, `10.1016/j.jmaa.2020.124211`)** established tight scaled-relative-graph averagedness on $0 < t < 2$ implying the strict-exterior forward–backward converse (lifting diagonally to `GFB`) and general cocoercive sharpness for `DYS` on $0 < t < 2$; and (f) **Giselsson & Moursi (`arXiv:1912.13165`, §8.2)** showed that the exact forward–backward composition region extends to the right of $1$ for $t > 4$, yielding planar divergence for every positive relaxation $\lambda > 0$. Narrowing our novelty claims strictly around these prior results, the genuinely new contributions established here are: (1) **Theorem 1** (exact all-$t \ge 2$ gradient frontier $0 < \lambda < 2/t$ for general non-quadratic $f \in \mathcal{F}_{0,L}$ and arbitrary $n \ge 1$) and the **Tribonacci guarantee** (zero-gap exactness $0 < \lambda < 2/t$ across $[t_c, \infty)$ via exact Region IIb null-vector and single-interval Bernstein certificates), (2) **Theorem 2** (sufficient super-cocoercive gradient curve $0 < \lambda < \lambda_{\mathrm{lift}}(t)$ with $\lambda_{\mathrm{lift}}(t) > 2 - t/2$ on $(0, t_c]$ for general non-quadratic $f \in \mathcal{F}_{0,L}$ and arbitrary $n \ge 1$, certified via exact Region IIa rank-1 and coercivity algebraic identities), (3) **Theorem 3** (exact boundary weak convergence at constant relaxation $\lambda = 2 - t/2$ on both sides of $t = 2$, i.e., for all $t \in (0, 4) \setminus \{2\}$, isolating the $(2, 1)$ two-cycle and closing the complete cocoercive region together with a unified 2D converse covering $t \in [2, 4]$ as well as $(0, 2)$ and $(4, \infty)$), (4) **Theorem 4** (strict GFB-vs-Davis–Yin separation for all $t \in (0, \infty) \setminus \{2\}$ under $C = \nabla f$, with exact rational-function eigenvalues and explicit skew-symmetric converse), and (5) **Theorem 5** (unbounded-stepsize strongly convex global linear contraction for $t \ge 2$), all backed by zero-float exact rational machine verification in `verify.py`.

---

## 2. Preliminaries and Exact Mean–Centered Decomposition

Equip the product space $\mathcal{H}^n$ with the weighted inner product and norm
$$
\langle u, v \rangle_{\boldsymbol{\omega}} \;:=\; \sum_{i=1}^n \omega_i \langle u_i, v_i \rangle, \qquad \|u\|_{\boldsymbol{\omega}}^2 \;:=\; \sum_{i=1}^n \omega_i \|u_i\|^2.
$$
For any vector $v = (v_1, \dots, v_n) \in \mathcal{H}^n$, define its $\boldsymbol{\omega}$-mean $\bar{v} := \sum_{i=1}^n \omega_i v_i \in \mathcal{H}$ and centered component $\tilde{v} := (v_1 - \bar{v}, \dots, v_n - \bar{v}) \in \mathcal{H}^n$. Because $\sum_{i=1}^n \omega_i \tilde{v}_i = 0$, the orthogonal decomposition
$$
\langle u, v \rangle_{\boldsymbol{\omega}} \;=\; \langle \bar{u}, \bar{v} \rangle + \langle \tilde{u}, \tilde{v} \rangle_{\boldsymbol{\omega}}, \qquad \|v\|_{\boldsymbol{\omega}}^2 \;=\; \|\bar{v}\|^2 + \|\tilde{v}\|_{\boldsymbol{\omega}}^2 \tag{6}
$$
holds identically for all $u, v \in \mathcal{H}^n$.

Define the forward and backward operators on $\mathcal{H}^n$ (Raguet–Fadili–Peyré 2013, Section 4):
$$
T_f(z) \;:=\; \bigl(z_i - \gamma C(\bar{z})\bigr)_{i=1}^n, \qquad \bigl(T_b(w)\bigr)_i \;:=\; J_{\frac{\gamma}{\omega_i} B_i}\!\bigl(2\bar{w} - w_i\bigr) + w_i - \bar{w}, \qquad T_{\mathrm{GFB}} := T_b \circ T_f.
$$
A direct check shows $T_f(z^k)_i = z_i^k - \gamma C(x^k)$, $\overline{T_f(z^k)} = x^k - \gamma C(x^k)$, and $2\overline{T_f(z^k)} - (T_f(z^k))_i = 2x^k - z_i^k - \gamma C(x^k)$, so $(T_{\mathrm{GFB}}(z^k))_i = y_i^k + z_i^k - x^k$ and iteration (2) reads $z^{k+1} = z^k + \lambda\bigl(T_{\mathrm{GFB}}(z^k) - z^k\bigr)$.

### Lemma 2.0 (Fixed-Point Existence, Linear Consensus Update, and Orthogonal $B$-Monotonicity)

Under the standing solvability assumption $\operatorname{zer}(C + \sum_{i=1}^n B_i) \neq \emptyset$, the fixed-point set $\operatorname{Fix}(T_{\mathrm{GFB}})$ is nonempty (explicitly, for any primal solution $x^* \in \operatorname{zer}(C + \sum_{i=1}^n B_i)$ and witnesses $u_i^* \in B_i(x^*)$ with $\sum_{i=1}^n u_i^* = -C(x^*)$, setting $z_i^* := x^* - \gamma C(x^*) - \frac{\gamma}{\omega_i} u_i^*$ gives $\bar{z}^* = x^*$ and $2\bar{z}^* - z_i^* - \gamma C(\bar{z}^*) = x^* + \frac{\gamma}{\omega_i} u_i^* \in (\operatorname{Id} + \frac{\gamma}{\omega_i} B_i)(x^*)$, so $y_i^* = x^*$ and $z^* \in \operatorname{Fix}(T_{\mathrm{GFB}})$). Consequently, every convergence proof below validly begins by selecting $z^* \in \operatorname{Fix}(T_{\mathrm{GFB}})$. Let $z^* = (z_1^*, \dots, z_n^*) \in \operatorname{Fix}(T_{\mathrm{GFB}})$ with $x^* := \bar{z}^* = \sum_{i=1}^n \omega_i z_i^*$. Then:
1. *(Fixed-point characterization, Raguet–Fadili–Peyré 2013: Propositions 4.1–4.3 in `arXiv:1108.4404v3`; Propositions 4.9, 4.11, and 4.12 in the published SIIMS journal manuscript):* $\operatorname{zer}(C + \sum_{i=1}^n B_i) = \{\bar{z} : z \in \operatorname{Fix}(T_{\mathrm{GFB}})\}$, $T_b$ is firmly nonexpansive on $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$, and
   $$
   u_i^* \;:=\; \frac{\omega_i}{\gamma}\bigl(x^* - z_i^* - \gamma C(x^*)\bigr) \;\in\; B_i(x^*) \quad (i=1,\dots,n), \qquad \sum_{i=1}^n u_i^* = -C(x^*).
   $$
2. *(Exact mean–centered recurrence):* Letting $r_k := \bar{y}^k - x^k$, $d_k := x^{k+1} - x^k = \lambda r_k$, $e_k := x^k - x^*$, and $g_k := \gamma\bigl(C(x^k) - C(x^*)\bigr)$, iteration (2) decouples linearly as
   $$
   x^{k+1} = x^k + \lambda r_k = x^k + d_k, \qquad \tilde{z}^{k+1} = \tilde{z}^k + \lambda \tilde{y}^k. \tag{7}
   $$
3. *(Orthogonal $B$-monotonicity splitting):* Defining $u_i^k := \frac{\omega_i}{\gamma}\bigl(2x^k - z_i^k - \gamma C(x^k) - y_i^k\bigr) \in B_i(y_i^k)$, the two monotonicity inequalities $\gamma\sum_{i=1}^n \langle y_i^k - x^*, u_i^k - u_i^*\rangle \ge 0$ and $\gamma\sum_{i=1}^n \langle y_i^k - y_i^{k-1}, u_i^k - u_i^{k-1}\rangle \ge 0$ split orthogonally with zero mean–centered cross terms as:
   $$
   \begin{aligned}
   0 &\;\le\; M_{B2}^k + C_{B2}^k, \\
   M_{B2}^k &\;:=\; \langle e_k + r_k,\; -r_k - g_k\rangle, &
   C_{B2}^k &\;:=\; \langle \tilde{y}^k,\; -(\tilde{z}^k - \tilde{z}^*) - \tilde{y}^k\rangle_{\boldsymbol{\omega}},
   \end{aligned}
   \tag{8}
   $$
   and (for $k \ge 1$, writing $r_k = d_k/\lambda$ and $\tilde{z}^k - \tilde{z}^{k-1} = \lambda \tilde{y}^{k-1}$):
   $$
   \begin{aligned}
   0 &\;\le\; M_{B3}^k + C_{B3}^k, \\
   M_{B3}^k &\;:=\; \left\langle \frac{\lambda - 1}{\lambda} d_{k-1} + \frac{1}{\lambda} d_k,\; \frac{1}{\lambda}(d_{k-1} - d_k) + (g_{k-1} - g_k)\right\rangle, \\
   C_{B3}^k &\;:=\; \bigl\langle \tilde{y}^k - \tilde{y}^{k-1},\; -\tilde{y}^k + (1 - \lambda)\tilde{y}^{k-1}\bigr\rangle_{\boldsymbol{\omega}}.
   \end{aligned}
   \tag{9}
   $$

*Proof.* By definition of $y_i^k = J_{(\gamma/\omega_i) B_i}(2x^k - z_i^k - \gamma C(x^k))$, we have $u_i^k \in B_i(y_i^k)$. Taking the $\boldsymbol{\omega}$-mean of $z_i^{k+1} = z_i^k + \lambda(y_i^k - x^k)$ gives $x^{k+1} = x^k + \lambda(\bar{y}^k - x^k) = x^k + \lambda r_k$, and subtracting this from $z_i^{k+1}$ gives $\tilde{z}_i^{k+1} = \tilde{z}_i^k + \lambda(y_i^k - \bar{y}^k) = \tilde{z}_i^k + \lambda \tilde{y}_i^k$, proving (7). Next,
$$
y_i^k - x^* = (e_k + r_k) + \tilde{y}_i^k, \qquad \frac{\gamma}{\omega_i}(u_i^k - u_i^*) = 2e_k - (e_k + \tilde{z}_i^k - \tilde{z}_i^*) - g_k - (e_k + r_k + \tilde{y}_i^k) = (-r_k - g_k) - (\tilde{z}_i^k - \tilde{z}_i^*) - \tilde{y}_i^k.
$$
Applying the orthogonal decomposition (6) to $\sum_{i=1}^n \omega_i \langle y_i^k - x^*, \frac{\gamma}{\omega_i}(u_i^k - u_i^*)\rangle \ge 0$ immediately yields (8). Subtracting step $k-1$ from step $k$ gives
$$
y_i^k - y_i^{k-1} = (d_{k-1} + r_k - r_{k-1}) + (\tilde{y}_i^k - \tilde{y}_i^{k-1}) = \left(\frac{\lambda - 1}{\lambda} d_{k-1} + \frac{1}{\lambda} d_k\right) + (\tilde{y}_i^k - \tilde{y}_i^{k-1}),
$$
$$
\frac{\gamma}{\omega_i}(u_i^k - u_i^{k-1}) = \bigl(-(r_k - r_{k-1}) - (g_k - g_{k-1})\bigr) - (\tilde{z}_i^k - \tilde{z}_i^{k-1}) - (\tilde{y}_i^k - \tilde{y}_i^{k-1}).
$$
Substituting $r_j = d_j / \lambda$ and $\tilde{z}_i^k - \tilde{z}_i^{k-1} = \lambda \tilde{y}_i^{k-1}$ and applying (6) gives (9). $\square$

When $C = \nabla f$ with $f \in \mathcal{F}_{0,L}(\mathcal{H})$, denote the Bregman divergence $D_f(x, y) := f(x) - f(y) - \langle \nabla f(y), x - y\rangle \ge 0$ and scaled value $F_k := \gamma D_f(x^k, x^*) \ge 0$. Standard $L$-smooth convex interpolation gives, for all $x, y \in \mathcal{H}$:
$$
D_f(y, x^*) - D_f(x, x^*) - \langle \nabla f(x) - \nabla f(x^*), y - x\rangle \;=\; D_f(y, x) \;\in\; \left[\frac{1}{2L}\|\nabla f(y) - \nabla f(x)\|^2,\; \frac{L}{2}\|y - x\|^2\right]. \tag{10}
$$
In scaled variables ($t = \gamma L$), (10) yields the three fundamental inequalities used throughout:
$$
\begin{aligned}
I_{f2}^k &\;:=\; \langle g_k, e_k\rangle - F_k - \frac{1}{2t}\|g_k\|^2 \;\ge\; 0, \\
I_{f3}^k &\;:=\; F_{k-1} - \frac{1}{2t}\|g_{k-1}\|^2 \;\ge\; 0, \\
I_{f5}^k &\;:=\; F_{k-1} - F_k + \langle g_k, d_{k-1}\rangle - \frac{1}{2t}\|g_k - g_{k-1}\|^2 \;\ge\; 0,
\end{aligned}
\tag{11}
$$
as well as upper smoothness $F_{k+1} - F_k \le \langle g_k, d_k\rangle + \frac{t}{2}\|d_k\|^2$ and $L^{-1}$-cocoercivity $\langle g_k, e_k\rangle \ge \frac{1}{t}\|g_k\|^2$ (the sum of $I_{f2}^k$ and $F_k - \frac{1}{2t}\|g_k\|^2 \ge 0$).

---

## 3. Theorem 1 — Exact Zero-Gap Unbounded-Stepsize Frontier for $t = \gamma L \ge 2$

### Theorem 1 (Exact All-$t \ge 2$ Frontier for Convex Optimization GFB)

Let $f \in \mathcal{F}_{0,L}(\mathcal{H})$ ($L > 0$), let $B_1, \dots, B_n \colon \mathcal{H} \rightrightarrows \mathcal{H}$ ($n \ge 1$) be maximally monotone with $\operatorname{zer}(\nabla f + \sum_{i=1}^n B_i) \neq \emptyset$, and let $\boldsymbol{\omega} \in \Delta_n^{++}$. Fix any step size $\gamma > 0$ with $t := \gamma L \ge 2$ and any relaxation parameter $0 < \lambda < \frac{2}{t}$. For any fixed point $z^* \in \operatorname{Fix}(T_{\mathrm{GFB}})$ with $x^* = \bar{z}^*$, define the function-augmented Lyapunov energy
$$
V_k(z^*) \;:=\; \|z^k - z^*\|_{\boldsymbol{\omega}}^2 + \frac{2(\gamma L - 2)}{L}\, D_f(x^k, x^*) \;=\; \|z^k - z^*\|_{\boldsymbol{\omega}}^2 + 2\!\left(1 - \frac{2}{t}\right) F_k \;\ge\; \|z^k - z^*\|_{\boldsymbol{\omega}}^2 \;\ge\; 0. \tag{12}
$$
Then for every $k \ge 0$:
1. *(Exact 1-step sum-of-three-squares descent):*
   $$
   V_{k+1}(z^*) - V_k(z^*) \;\le\; -\lambda(2 - \lambda)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 - \frac{2\lambda}{t}\|g_k + r_k\|^2 - \lambda(t - 1)\!\left(\frac{2}{t} - \lambda\right)\|r_k\|^2. \tag{13}
   $$
2. *(Exact 1-step Bregman descent and $O(1/K)$ ergodic Bregman rate):* With
   $$
   \theta^\star \;:=\; \min\!\left(1,\; \frac{2(t - 1)\bigl(\frac{2}{t} - \lambda\bigr)}{2 - \lambda(t - 1)}\right) \;\in\; (0, 1], \tag{14}
   $$
   we have
   $$
   V_{k+1}(z^*) - V_k(z^*) \;\le\; -2\lambda\theta^\star F_k - \lambda(2 - \lambda)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 - \frac{\lambda(2 - \theta^\star)}{t}\left\|g_k + \frac{2}{2 - \theta^\star} r_k\right\|^2. \tag{15}
   $$
   Consequently, for all $K \ge 1$, the ergodic average $\bar{x}^K := \frac{1}{K}\sum_{k=0}^{K-1} x^k$ satisfies
   $$
   D_f(\bar{x}^K, x^*) \;\le\; \frac{V_0(z^*)}{2\lambda\gamma\theta^\star K} \;=\; O\!\left(\frac{1}{K}\right), \qquad \min_{0 \le k < K} \|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 \;\le\; \frac{\lambda V_0(z^*)}{\min\!\bigl(2 - \lambda,\; (t - 1)(\frac{2}{t} - \lambda)\bigr) K} \;=\; O\!\left(\frac{1}{K}\right). \tag{16}
   $$
3. *(Full Hilbert-space weak convergence):* $(z^k)_{k \ge 0}$ converges weakly in $\mathcal{H}^n$ to a fixed point $z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$, and $(x^k)_{k \ge 0}$ converges weakly in $\mathcal{H}$ to a solution $x^\dagger \in \operatorname{zer}(\nabla f + \sum_{i=1}^n B_i)$.
4. *(Zero-gap necessity):* For every $n \ge 1$, every $\boldsymbol{\omega} \in \Delta_n^{++}$, every $t > 0$, and every $\lambda \ge \frac{2}{t}$, there exists a 1D quadratic $f \in \mathcal{F}_{0,L}(\mathbb{R})$ with $B_1 = \dots = B_n = 0$ on which GFB fails to converge (period-2 oscillation at $\lambda = 2/t$, exponential divergence for $\lambda > 2/t$).

### Proof of Theorem 1

Set $c := 2\bigl(1 - \frac{2}{t}\bigr) \ge 0$ (since $t \ge 2$). By (6) and (7), $\|z^{k+1} - z^*\|_{\boldsymbol{\omega}}^2 - \|z^k - z^*\|_{\boldsymbol{\omega}}^2$ splits orthogonally into:
- **Centered part:** $\|\tilde{z}^{k+1} - \tilde{z}^*\|_{\boldsymbol{\omega}}^2 - \|\tilde{z}^k - \tilde{z}^*\|_{\boldsymbol{\omega}}^2 = 2\lambda\langle \tilde{z}^k - \tilde{z}^*, \tilde{y}^k\rangle_{\boldsymbol{\omega}} + \lambda^2 \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2$. Adding $2\lambda C_{B2}^k = -2\lambda\langle \tilde{z}^k - \tilde{z}^*, \tilde{y}^k\rangle_{\boldsymbol{\omega}} - 2\lambda\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2$ gives identically $-\lambda(2 - \lambda)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2$.
- **Mean part:** Using $\|e_{k+1}\|^2 - \|e_k\|^2 = 2\lambda\langle e_k, r_k\rangle + \lambda^2\|r_k\|^2$, upper smoothness $F_{k+1} - F_k \le \lambda\langle g_k, r_k\rangle + \frac{t}{2}\lambda^2\|r_k\|^2$, and adding $2\lambda M_{B2}^k = -2\lambda\langle e_k, r_k\rangle - 2\lambda\langle e_k, g_k\rangle - 2\lambda\|r_k\|^2 - 2\lambda\langle r_k, g_k\rangle$, the $\langle e_k, r_k\rangle$ terms cancel identically. Since $1 + \frac{c t}{2} = t - 1$ and $c - 2 = -\frac{4}{t}$, summing the mean and centered parts and using $2\lambda(M_{B2}^k + C_{B2}^k) \ge 0$ from (8) yields
  $$
  V_{k+1}(z^*) - V_k(z^*) \;\le\; -\lambda(2 - \lambda)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 + \lambda\bigl(\lambda(t - 1) - 2\bigr)\|r_k\|^2 - \frac{4\lambda}{t}\langle g_k, r_k\rangle - 2\lambda\langle e_k, g_k\rangle. \tag{17}
  $$

For **Part 1**, substitute $\langle e_k, g_k\rangle \ge \frac{1}{t}\|g_k\|^2$ into (17) and complete the square:
$$
\lambda\bigl(\lambda(t - 1) - 2\bigr)\|r_k\|^2 - \frac{4\lambda}{t}\langle g_k, r_k\rangle - \frac{2\lambda}{t}\|g_k\|^2 \;=\; -\frac{2\lambda}{t}\|g_k + r_k\|^2 - \lambda(t - 1)\!\left(\frac{2}{t} - \lambda\right)\|r_k\|^2,
$$
which is (13). Note that $\lambda < \frac{2}{t} \le 1 < 2$ ensures every coefficient is strictly positive.

For **Part 2**, note that for any $\theta \in [0, 1]$, combining $(1-\theta)$ times $\langle e_k, g_k\rangle \ge \frac{1}{t}\|g_k\|^2$ with $\theta$ times $I_{f2}^k \ge 0$ gives $2\lambda\langle e_k, g_k\rangle \ge 2\lambda\theta F_k + \frac{\lambda(2 - \theta)}{t}\|g_k\|^2$. Substituting into (17) and completing the square in $g_k$ yields
$$
\lambda\bigl(\lambda(t - 1) - 2\bigr)\|r_k\|^2 - \frac{4\lambda}{t}\langle g_k, r_k\rangle - \frac{\lambda(2-\theta)}{t}\|g_k\|^2 \;=\; -\frac{\lambda(2-\theta)}{t}\left\|g_k + \frac{2}{2-\theta} r_k\right\|^2 + \lambda\left(\lambda(t - 1) - 2 + \frac{4}{t(2-\theta)}\right)\|r_k\|^2.
$$
Because $\lambda < \frac{2}{t}$ and $t \ge 2$, we have $2 - \lambda(t - 1) > 2 - \frac{2(t-1)}{t} = \frac{2}{t} > 0$, so the $\|r_k\|^2$ bracket is nonpositive iff $2 - \theta \ge \frac{4}{t(2 - \lambda(t-1))}$, i.e.,
$$
\theta \;\le\; 2 - \frac{4}{t(2 - \lambda(t-1))} \;=\; \frac{2(t - 1)\bigl(\frac{2}{t} - \lambda\bigr)}{2 - \lambda(t - 1)}.
$$
Thus $\theta^\star$ in (14) lies in $(0, 1]$ and yields (15). Summing (15) over $k = 0, \dots, K - 1$ gives $2\lambda\theta^\star \gamma \sum_{k=0}^{K-1} D_f(x^k, x^*) \le V_0(z^*)$, and convexity of $x \mapsto D_f(x, x^*)$ gives the ergodic bound in (16). Similarly, summing (13) and noting $\|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 = \lambda^2(\|r_k\|^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2)$ gives the best-iterate squared residual norm bound in (16).

For **Part 3**, (13) and (15) show that for every $z^* \in \operatorname{Fix}(T_{\mathrm{GFB}})$, $(V_k(z^*))_{k \ge 0}$ is nonincreasing and $\sum_{k=0}^\infty D_f(x^k, x^*) < \infty$, $\sum_{k=0}^\infty (\|r_k\|^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2) < \infty$, $\sum_{k=0}^\infty \|g_k + r_k\|^2 < \infty$. Hence $D_f(x^k, x^*) \to 0$, $y_i^k - x^k = r_k + \tilde{y}_i^k \to 0$ strongly, and $\nabla f(x^k) \to \nabla f(x^*)$ strongly. Consequently,
$$
\lim_{k \to \infty} \|z^k - z^*\|_{\boldsymbol{\omega}}^2 \;=\; \lim_{k \to \infty} V_k(z^*) \qquad \text{exists for every } z^* \in \operatorname{Fix}(T_{\mathrm{GFB}}).
$$
In particular, $(z^k)_{k \ge 0}$ is bounded. Let $\bar{z} \in \mathcal{H}^n$ be any weak sequential cluster point of $(z^k)$, say $z^{k_j} \rightharpoonup \bar{z}$, with $\bar{x} := \sum_{i=1}^n \omega_i \bar{z}_i$. Since $D_f(\cdot, x^*)$ is convex and continuous (hence weakly lower semicontinuous), $0 \le D_f(\bar{x}, x^*) \le \liminf_j D_f(x^{k_j}, x^*) = 0$, so $\frac{1}{2L}\|\nabla f(\bar{x}) - \nabla f(x^*)\|^2 \le D_f(\bar{x}, x^*) = 0$, giving $\nabla f(\bar{x}) = \nabla f(x^*)$. Set $w^{k_j} := T_f(z^{k_j}) = (z_i^{k_j} - \gamma \nabla f(x^{k_j}))_i$. Since $\nabla f(x^{k_j}) \to \nabla f(\bar{x})$ strongly, $w^{k_j} \rightharpoonup \bar{w} := T_f(\bar{z})$ weakly, while
$$
(\operatorname{Id} - T_b)(w^{k_j}) \;=\; w^{k_j} - T_{\mathrm{GFB}}(z^{k_j}) \;=\; -\gamma \mathbf{1}\nabla f(x^{k_j}) - (y^{k_j} - \mathbf{1} x^{k_j}) \;\longrightarrow\; -\gamma \mathbf{1}\nabla f(\bar{x}) \quad \text{strongly},
$$
where $\mathbf{1} := (1, \dots, 1) \in \mathbb{R}^n$. Because $T_b$ is nonexpansive on $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$, Browder's demiclosedness principle implies $(\operatorname{Id} - T_b)(\bar{w}) = -\gamma \mathbf{1}\nabla f(\bar{x})$, i.e., $T_{\mathrm{GFB}}(\bar{z}) = T_b(\bar{w}) = \bar{w} + \gamma \mathbf{1}\nabla f(\bar{x}) = \bar{z}$, so $\bar{z} \in \operatorname{Fix}(T_{\mathrm{GFB}})$. By Opial's lemma in $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$, $(z^k)$ converges weakly to some $z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$, and by continuity of averaging, $x^k = \bar{z}^k \rightharpoonup \bar{z}^\dagger \in \operatorname{zer}(\nabla f + \sum_{i=1}^n B_i)$.

For **Part 4**, take $\mathcal{H} = \mathbb{R}$, $f(x) = \frac{L}{2}x^2$, $B_1 = \dots = B_n = 0$, and $z_i^0 = x^0 \neq 0$ for all $i$. Then $y_i^k = (1 - t)x^k$ and $z_i^{k+1} = x^{k+1} = (1 - \lambda t)x^k$ for all $k \ge 0$, so $|1 - \lambda t| \ge 1$ whenever $\lambda \ge 2/t$. $\square$

### Remark 3.1 (Immediate Coverage of $0 < t < 2$, $0 < \lambda < 1$)

Because the GFB iteration (2) does not depend on $L$ and $\mathcal{F}_{0,L}(\mathcal{H}) \subset \mathcal{F}_{0,L'}(\mathcal{H})$ for every $L' \ge L$, applying Theorem 1 with $L' := 2/\gamma \ge L$ (so $t' := \gamma L' = 2$, $V_k(z^*) = \|z^k - z^*\|_{\boldsymbol{\omega}}^2$) immediately proves weak convergence and $O(1/K)$ rates for all $0 < t \le 2$ and $0 < \lambda < 1$.

---

## 4. Theorem 2 — Two-Step Lifted GFB Convergence on $t \in (0, 2)$ and Tribonacci Phase Transition

To penetrate the over-relaxed regime $\lambda \in [1, 2)$ on $t \in (0, 2)$ and strictly beat $\lambda < 2 - \frac{t}{2}$, we introduce a 2-step lifted Lyapunov functional and prove that its centered block reduces identically for every $n \ge 1$.

### Lemma 4.1 (Exact Centered-Block Reduction for Arbitrary $n \ge 1$)

For every $n \ge 1$, every $\boldsymbol{\omega} \in \Delta_n^{++}$, every $\lambda \in (0, 2)$, and every multiplier $\lambda_{B3} \ge 0$, define the centered energy
$$
V_c^k(z^*) \;:=\; \|\tilde{z}^k - \tilde{z}^*\|_{\boldsymbol{\omega}}^2 + \frac{\lambda}{2}(2 - \lambda + \lambda_{B3})\,\|\tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2 \qquad (k \ge 1). \tag{18}
$$
Then along every GFB trajectory (2), the following exact three-square identity holds:
$$
V_c^{k+1}(z^*) - V_c^k(z^*) + 2\lambda C_{B2}^k + \lambda_{B3} C_{B3}^k \;=\; -\frac{\lambda(2 - \lambda)}{2}\bigl(\|\tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2\bigr) - \frac{(2 - \lambda)\lambda_{B3}}{2}\,\|\tilde{y}^k - \tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2 \;\le\; 0. \tag{19}
$$

*Proof.* Using $\tilde{z}^{k+1} = \tilde{z}^k + \lambda \tilde{y}^k$ from (7) together with $C_{B2}^k = -\langle \tilde{z}^k - \tilde{z}^*, \tilde{y}^k\rangle_{\boldsymbol{\omega}} - \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2$ and $C_{B3}^k = -\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 + (2 - \lambda)\langle \tilde{y}^k, \tilde{y}^{k-1}\rangle_{\boldsymbol{\omega}} + (\lambda - 1)\|\tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2$ from (8)–(9), the $\langle \tilde{z}^k - \tilde{z}^*, \tilde{y}^k\rangle_{\boldsymbol{\omega}}$ term cancels identically ($2\lambda - 2\lambda = 0$). Writing $c_y := \frac{\lambda}{2}(2 - \lambda + \lambda_{B3})$, the remaining quadratic form in $(\tilde{y}^{k-1}, \tilde{y}^k)$ has exact coefficients:
- $\|\tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2$: $-c_y + (\lambda - 1)\lambda_{B3} = -\frac{\lambda(2-\lambda)}{2} - \frac{(2-\lambda)\lambda_{B3}}{2}$;
- $\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2$: $\lambda^2 + c_y - 2\lambda - \lambda_{B3} = -\frac{\lambda(2-\lambda)}{2} - \frac{(2-\lambda)\lambda_{B3}}{2}$;
- $\langle \tilde{y}^k, \tilde{y}^{k-1}\rangle_{\boldsymbol{\omega}}$: $(2 - \lambda)\lambda_{B3}$.

Collecting squares yields (19). $\square$

### Lemma 4.2 (Exact 2-Step Mean-Block Identity and Leftward $t$-Monotonicity)

Fix $\lambda \in [1, 2)$, $t = \gamma L > 0$, and real scalars $(p_{dd}, B, C, \lambda_{f5}, \lambda_{B3})$ with $\lambda_{f5} \ge 0$ and $\lambda_{B3} \ge 0$. Define the 2-step mean energy ($k \ge 1$)
$$
V_m^k(z^*) \;:=\; \|e_k\|^2 + p_{dd}\|d_{k-1}\|^2 + 2 B \langle d_{k-1}, g_{k-1}\rangle + C \|g_{k-1}\|^2 + (2\lambda + \lambda_{f5}) F_{k-1}, \tag{20}
$$
and the $4 \times 4$ symmetric matrix $Q(t, \lambda) = Q(t, \lambda; p_{dd}, B, C, \lambda_{f5}, \lambda_{B3})$ with entries
$$
Q(t, \lambda) \;:=\; \begin{pmatrix}
-p_{dd} + \frac{\lambda - 1}{\lambda^2}\lambda_{B3} & \frac{2 - \lambda}{2\lambda^2}\lambda_{B3} & -B + \frac{\lambda - 1}{2\lambda}\lambda_{B3} & \frac{\lambda_{f5}}{2} - \frac{\lambda - 1}{2\lambda}\lambda_{B3} \\[6pt]
\frac{2 - \lambda}{2\lambda^2}\lambda_{B3} & 1 - \frac{2}{\lambda} + p_{dd} - \frac{1}{\lambda^2}\lambda_{B3} & \frac{1}{2\lambda}\lambda_{B3} & -1 + B - \frac{1}{2\lambda}\lambda_{B3} \\[6pt]
-B + \frac{\lambda - 1}{2\lambda}\lambda_{B3} & \frac{1}{2\lambda}\lambda_{B3} & -\frac{\lambda}{t} - C - \frac{\lambda_{f5}}{2t} & \frac{\lambda_{f5}}{2t} \\[6pt]
\frac{\lambda_{f5}}{2} - \frac{\lambda - 1}{2\lambda}\lambda_{B3} & -1 + B - \frac{1}{2\lambda}\lambda_{B3} & \frac{\lambda_{f5}}{2t} & -\frac{\lambda}{t} + C - \frac{\lambda_{f5}}{2t}
\end{pmatrix}.
\tag{21}
$$
Let $\xi_k := (d_{k-1}, d_k, g_{k-1}, g_k)^\top \in \mathcal{H}^4$. Then:
1. *(Exact mean identity):* Along every GFB trajectory (2),
   $$
   V_m^{k+1}(z^*) - V_m^k(z^*) + 2\lambda M_{B2}^k + \lambda_{B3} M_{B3}^k + 2\lambda I_{f2}^k + 2\lambda I_{f3}^k + \lambda_{f5} I_{f5}^k \;=\; \langle \xi_k,\, (Q(t, \lambda) \otimes I_{\mathcal{H}})\,\xi_k\rangle. \tag{22}
   $$
2. *(Exact leftward $t$-monotonicity):* For any $0 < t < t'$, holding $(p_{dd}, B, C, \lambda_{f5}, \lambda_{B3})$ fixed,
   $$
   Q(t, \lambda) \;=\; Q(t', \lambda) - \left(\frac{1}{t} - \frac{1}{t'}\right) \begin{pmatrix} 0 & 0 \\ 0 & E(\lambda, \lambda_{f5}) \end{pmatrix}, \qquad E(\lambda, \lambda_{f5}) := \begin{pmatrix} \lambda + \frac{\lambda_{f5}}{2} & -\frac{\lambda_{f5}}{2} \\ -\frac{\lambda_{f5}}{2} & \lambda + \frac{\lambda_{f5}}{2} \end{pmatrix} \succ 0. \tag{23}
   $$
3. *(Coercivity of $V_m^k$):* If $p_{dd} > 0$ and $S_0(t) := C + \frac{2\lambda + \lambda_{f5}}{2t} - \frac{B^2}{p_{dd}} > 0$, then
   $$
   V_m^k(z^*) \;\ge\; \|e_k\|^2 + p_{dd}\left\|d_{k-1} + \frac{B}{p_{dd}} g_{k-1}\right\|^2 + S_0(t)\,\|g_{k-1}\|^2 \;\ge\; \|e_k\|^2. \tag{24}
   $$
   Moreover, $S_0(t)$ is strictly increasing as $t$ decreases (since $2\lambda + \lambda_{f5} > 0$).

*Proof.* In the LHS of (22), expand $\|e_{k+1}\|^2 - \|e_k\|^2 = 2\langle e_k, d_k\rangle + \|d_k\|^2$:
- $\langle e_k, d_k\rangle$: $2 - \frac{2\lambda}{\lambda} = 0$ (from $2\lambda M_{B2}^k$).
- $\langle e_k, g_k\rangle$: $-2\lambda + 2\lambda = 0$ (from $2\lambda M_{B2}^k$ and $2\lambda I_{f2}^k$).
- $F_k$: $(2\lambda + \lambda_{f5}) - 2\lambda - \lambda_{f5} = 0$ (from $V_m^{k+1}$, $2\lambda I_{f2}^k$, and $\lambda_{f5} I_{f5}^k$).
- $F_{k-1}$: $-(2\lambda + \lambda_{f5}) + 2\lambda + \lambda_{f5} = 0$ (from $-V_m^k$, $2\lambda I_{f3}^k$, and $\lambda_{f5} I_{f5}^k$).

Collecting the exact quadratic coefficients in $(d_{k-1}, d_k, g_{k-1}, g_k)$ gives (21)–(22) entry-by-entry. Equation (23) follows immediately from inspecting the $t$-dependence of (21), and $E(\lambda, \lambda_{f5})$ has eigenvalues $\lambda > 0$ and $\lambda + \lambda_{f5} > 0$. Finally, substituting $F_{k-1} \ge \frac{1}{2t}\|g_{k-1}\|^2$ into (20) and completing the square in $d_{k-1}$ gives (24). $\square$

### Theorem 2 (Two-Step Lifted Convergence Region on $0 < t < 2$ Breaking $\lambda < 2 - \frac{t}{2}$)

Let $f \in \mathcal{F}_{0,L}(\mathcal{H})$ ($L > 0$), $B_1, \dots, B_n \colon \mathcal{H} \rightrightarrows \mathcal{H}$ ($n \ge 1$) be maximally monotone with $\operatorname{zer}(\nabla f + \sum_{i=1}^n B_i) \neq \emptyset$, and $\boldsymbol{\omega} \in \Delta_n^{++}$. Let $\lambda^\star(t)$ be defined by (3)–(5). Then:
1. *(Strict domination of classical bounds everywhere on $(0, 2)$):* The map $t_{\max} \colon [\lambda_c, 2) \to (0, t_c]$ in (3) is strictly decreasing and bijective, satisfies $t_{\max}(\lambda_c) = t_c = \frac{2}{\lambda_c}$, and
   $$
   \lambda^\star(t) \;>\; 2 - \frac{t}{2} \qquad \text{for every } t \in (0, 2). \tag{25}
   $$
   In particular, $\lambda^\star(1) = \lambda_{\mathrm{lift}}(1) = \sqrt{3} \approx 1.7320508$ (versus $\frac{3}{2}$ in (RFP-2013)/(DP-2021)/(ATB-2022)), $\lambda^\star(t) = \frac{2}{t}$ is **zero-gap necessary and sufficient** for all $t \in [t_c, 2)$, $\lambda_{\mathrm{lift}}(t)$ provides an explicit **sufficient** super-cocoercive convergence curve on $t \in (0, t_c]$ certifying all $0 < \lambda < \lambda_{\mathrm{lift}}(t)$ (without claiming optimality over all two-step Lyapunov certificates), and as $t \to 0^+$,
   $$
   \lambda_{\mathrm{lift}}(t) \;=\; 2 - \frac{3 - \sqrt{5}}{4}\,t + O(t^2) \;=\; 2 - \frac{1}{2\varphi^2}\,t + O(t^2) \;\approx\; 2 - 0.190983\,t + O(t^2), \tag{26}
   $$
   where $\varphi = \frac{1 + \sqrt{5}}{2}$ is the golden ratio.
2. *(Global convergence & $O(1/K)$ best-iterate squared residual norm decay across the entire strict interior $0 < \lambda < \lambda^\star(t)$):* For every $t \in (0, 2)$ and every $0 < \lambda < \lambda^\star(t)$, there exists a positive-definite lifted Lyapunov functional $\widetilde{V}_k(z^*) \ge \|z^k - z^*\|_{\boldsymbol{\omega}}^2$ and an explicit constant $\kappa(t, \lambda) > 0$ such that
   $$
   \widetilde{V}_{k+1}(z^*) - \widetilde{V}_k(z^*) \;\le\; -\kappa(t, \lambda)\,\|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 \qquad \forall k \ge 1. \tag{27}
   $$
   Consequently, $\min_{1 \le k \le K} \|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 \le \frac{\widetilde{V}_1(z^*)}{\kappa(t, \lambda) K} = O(1/K)$, $(z^k)_{k \ge 0}$ converges weakly in $\mathcal{H}^n$ to a fixed point $z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$, and $(x^k)_{k \ge 0}$ converges weakly in $\mathcal{H}$ to a solution $x^\dagger \in \operatorname{zer}(\nabla f + \sum_{i=1}^n B_i)$.

### Proof of Theorem 2

**Step 1: Analytic properties of $t_{\max}$, $t_c$, and (25)–(26).**
Set $g(\lambda) := \sqrt{\lambda^2 + 1} + \lambda - 1 > 0$. Differentiating $t_{\max}(\lambda) = \frac{2 - \lambda}{2} g(\lambda)^2$ gives
$$
t_{\max}'(\lambda) \;=\; \frac{g(\lambda)}{2}\left[-g(\lambda) + 2(2 - \lambda)\!\left(1 + \frac{\lambda}{\sqrt{\lambda^2 + 1}}\right)\right].
$$
For $s_c = T^{-1}$, the polynomial $p(s) := 1 - s - s^2 - s^3$ satisfies $p(\frac{1}{2}) = \frac{1}{8} > 0$ and $p(\frac{5}{9}) = -\frac{26}{729} < 0$, so $s_c \in (\frac{1}{2}, \frac{5}{9})$ and $\lambda_c = 1 + s_c > \frac{3}{2}$. For every $\lambda \in [\frac{3}{2}, 2)$, we have $g(\lambda) > 2\lambda - 1$, $2 - \lambda \le \frac{1}{2}$, and $\frac{\lambda}{\sqrt{\lambda^2+1}} < 1$, whence the bracket in $t_{\max}'(\lambda)$ is strictly less than $-(2\lambda - 1) + 2(\frac{1}{2})(2) = 3 - 2\lambda \le 0$. Thus $t_{\max}$ is strictly decreasing on $[\lambda_c, 2)$ with $\lim_{\lambda \to 2^-} t_{\max}(\lambda) = 0$.

To verify the Tribonacci intersection $t_{\max}(\lambda_c) = \frac{2}{\lambda_c}$ and equivalence of (3)–(4), define
$$
u(\lambda) \;:=\; \frac{\sqrt{\lambda^2 + 1} - (\lambda - 1)}{\lambda} \;=\; \frac{2}{g(\lambda)} \;>\; 0, \tag{28}
$$
which is the unique positive root of the quadratic
$$
\lambda u^2 + 2(\lambda - 1) u - 2 \;=\; 0. \tag{29}
$$
Clearly $t_{\max}(\lambda) = \frac{2(2 - \lambda)}{u^2}$, so $u = \sqrt{\frac{2(2-\lambda)}{t_{\max}}}$. Substituting $u$ into (29) gives $\frac{2\lambda(2-\lambda)}{t} - 2 = -2(\lambda - 1)\sqrt{\frac{2(2-\lambda)}{t}}$, i.e., $t - \lambda(2 - \lambda) = (\lambda - 1)\sqrt{2t(2-\lambda)}$. Because $\lambda \in [\lambda_c, 2)$ implies $\lambda - 1 > 0$ and $\sqrt{2t(2-\lambda)} > 0$, this holds if and only if both the branch condition $t > \lambda(2 - \lambda)$ and the squared equation $\bigl(t - \lambda(2 - \lambda)\bigr)^2 = 2t(2-\lambda)(\lambda - 1)^2$ hold, establishing the equivalence of (3) and (4). Now set $t = \frac{2}{\lambda}$ with $s := \lambda - 1 \in (0, 1)$ in (4):
$$
\left(\frac{2}{1 + s} - (1 + s)(1 - s)\right)^2 - \frac{4(1 - s)s^2}{1 + s} \;=\; \frac{\bigl(2 - (1 + s)^2(1 - s)\bigr)^2 - 4(1 + s)(1 - s)s^2}{(1 + s)^2}.
$$
Expanding the numerator gives $(1 - s + s^2 + s^3)^2 - 4s^2 + 4s^4 = (1 - s - s^2 - s^3)^2$, so the entire difference equals $\frac{(1 - s - s^2 - s^3)^2}{(1 + s)^2}$! Thus $t_{\max}(\lambda) = 2/\lambda$ on $(1, 2)$ iff $1 - s - s^2 - s^3 = 0$, i.e., $s = s_c = T^{-1}$, $\lambda = \lambda_c = 1 + T^{-1}$, and $t_c = \frac{2}{1 + s_c} = 1 + s_c^2 = 1 + T^{-2}$ (since $(1+s_c)(1+s_c^2) = 1 + s_c + s_c^2 + s_c^3 = 2$).

For (25): on $t \in [t_c, 2)$, $\frac{2}{t} - (2 - \frac{t}{2}) = \frac{(2 - t)^2}{2t} > 0$. On $t \in (0, t_c]$, strict monotonicity of $t_{\max}$ implies $\lambda_{\mathrm{lift}}(t) > 2 - \frac{t}{2} \iff t_{\max}(\lambda) > 4 - 2\lambda$ for all $\lambda \in [\lambda_c, 2)$. Indeed,
$$
t_{\max}(\lambda) - 2(2 - \lambda) \;=\; \frac{2 - \lambda}{2}\bigl(g(\lambda)^2 - 4\bigr) \;>\; 0 \;\Longleftrightarrow\; \sqrt{\lambda^2 + 1} > 3 - \lambda \;\Longleftrightarrow\; 6\lambda > 8 \;\Longleftrightarrow\; \lambda > \frac{4}{3},
$$
which holds for all $\lambda \ge \lambda_c > \frac{3}{2} > \frac{4}{3}$. At $\lambda = \sqrt{3}$, $g(\sqrt{3}) = \sqrt{4} + \sqrt{3} - 1 = 1 + \sqrt{3}$, so $t_{\max}(\sqrt{3}) = \frac{2 - \sqrt{3}}{2}(4 + 2\sqrt{3}) = (2 - \sqrt{3})(2 + \sqrt{3}) = 1$, proving $\lambda_{\mathrm{lift}}(1) = \sqrt{3}$. Finally, as $\varepsilon := 2 - \lambda \to 0^+$, $g(2 - \varepsilon) = \sqrt{5} + 1 + O(\varepsilon) = 2\varphi + O(\varepsilon)$, hence $t_{\max}(2 - \varepsilon) = 2\varphi^2 \varepsilon + O(\varepsilon^2) = (3 + \sqrt{5})\varepsilon + O(\varepsilon^2)$, inverting to (26).

---

**Step 2: Proof of convergence on Region IIb ($0 < t < 2$, $1 \le \lambda < \min(\lambda_c, 2/t)$).**
Write $s := \lambda - 1 \in [0, s_c) \subset [0, \frac{5}{9}]$ and $p(s) := 1 - s - s^2 - s^3 > 0$. Set the explicit integer-coefficient polynomials:
$$
\begin{aligned}
B(s) &\;:=\; 2 + s + s^2 - (1 + 2s)\,p(s) \;=\; 1 + 4s^2 + 3s^3 + 2s^4, \\
\lambda_{B3}(s) &\;:=\; 5 + 4s + 3s^2 - (4 + 6s)\,p(s) \;=\; 1 + 2s + 13s^2 + 10s^3 + 6s^4,
\end{aligned}
\tag{30}
$$
and define $(\lambda_{f5}(s), p_{dd}(s), C(s))$ by the three exact null-vector relations at $t' := \frac{2}{\lambda}$:
$$
\lambda_{f5} := \frac{2(2-\lambda)}{\lambda}\lambda_{B3} - 2(\lambda - 1), \quad
p_{dd} := \frac{1}{\lambda}\!\left(B + \frac{2-\lambda}{2\lambda}\lambda_{B3} - (\lambda - 1)\right), \quad
C := \lambda B - \frac{2-\lambda}{2}\lambda_{B3} - \frac{\lambda(2-\lambda)}{2}. \tag{31}
$$
Direct row multiplication verifies identically that $Q\!\bigl(\frac{2}{\lambda}, \lambda\bigr)\,v_{\mathrm{null}} = 0$ for the period-2 cycle vector $v_{\mathrm{null}} := (\lambda, -\lambda, -1, 1)^\top$. Because $v_{\mathrm{null}, 4} = 1 \neq 0$, Sylvester's law of inertia implies $Q(\frac{2}{\lambda}, \lambda) \preceq 0$ with rank $3$ if and only if its leading $3 \times 3$ principal submatrix $M(s) := Q_{1:3, 1:3}(\frac{2}{\lambda}, \lambda)$ is strictly negative definite ($-M(s) \succ 0$). Clearing the denominator $2\lambda^2 > 0$, define $N(s) := 2\lambda^2 M(s) \in \mathbb{Z}[s]^{3 \times 3}$. Its three leading principal minors $D_1(s) := -N_{11}(s)$, $D_2(s) := \det(-N_{1:2, 1:2}(s))$, $D_3(s) := \det(-N(s))$, together with the numerators $\lambda \lambda_{f5}(s)$, $2\lambda^2 p_{dd}(s)$, and the $S_0(2/\lambda)$ numerator $4\lambda^2 p_{dd}\bigl(C + \frac{2\lambda + \lambda_{f5}}{2(2/\lambda)}\bigr) - 4\lambda^2 B^2 = (2\lambda^2 p_{dd})\,\lambda(2B + s) - 4\lambda^2 B^2$, factor exactly in $\mathbb{Z}[s]$ as:
$$
D_2(s) \;=\; p(s)\,q_2(s), \qquad D_3(s) \;=\; p(s)^2 (1 + s)^3\,q_3(s), \tag{32}
$$
where every one of the six polynomials $\{\lambda \lambda_{f5}, \, 2\lambda^2 p_{dd}, \, D_1, \, q_2, \, q_3, \, S_{0,\mathrm{num}}\}$ has **all Bernstein basis coefficients strictly positive ($\ge 1$) on the single interval $[0, \frac{5}{9}] \supset [0, s_c]$** (exact rational Bernstein certificates are machine-verified in `verify.py`). Since $p(s) > 0$ on $[0, s_c)$, this proves unconditionally for every $s \in [0, s_c)$:
$$
\lambda_{f5}(s) > 0, \qquad p_{dd}(s) > 0, \qquad S_0\!\left(\frac{2}{\lambda}\right) > 0, \qquad Q\!\left(\frac{2}{\lambda}, \lambda\right) \preceq 0 \text{ with } \ker Q\!\left(\frac{2}{\lambda}, \lambda\right) = \operatorname{span}(v_{\mathrm{null}}).
$$
Now for any $t \in (0, \frac{2}{\lambda})$, Lemma 4.2(2) gives
$$
Q(t, \lambda) \;=\; Q\!\left(\frac{2}{\lambda}, \lambda\right) - \left(\frac{1}{t} - \frac{\lambda}{2}\right)\begin{pmatrix} 0 & 0 \\ 0 & E(\lambda, \lambda_{f5}) \end{pmatrix}.
$$
Since $\frac{1}{t} - \frac{\lambda}{2} > 0$, $E(\lambda, \lambda_{f5}) \succ 0$, and $v_{\mathrm{null}} = (\lambda, -\lambda, -1, 1)^\top$ has nonzero $(g_0, g_1)$-block $(-1, 1)^\top$ (with $(-1, 1) E (-1, 1)^\top = 2(\lambda + \lambda_{f5}) > 0$), we conclude that **$Q(t, \lambda) \prec 0$ is strictly negative definite** (all 4 eigenvalues strictly negative)! Combining Lemma 4.1 and Lemma 4.2 with $V_k(z^*) := V_c^k(z^*) + V_m^k(z^*) \ge \|z^k - z^*\|_{\boldsymbol{\omega}}^2$, we obtain $\eta_Q := -\lambda_{\max}(Q(t, \lambda)) > 0$ and
$$
V_{k+1}(z^*) - V_k(z^*) \;\le\; -\frac{\lambda(2 - \lambda)}{2}\bigl(\|\tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2\bigr) - \eta_Q\bigl(\|d_{k-1}\|^2 + \|d_k\|^2 + \|g_{k-1}\|^2 + \|g_k\|^2\bigr). \tag{33}
$$

---

**Step 3: Proof of convergence on Region IIa ($0 < t < t_c$, $\lambda \in [\lambda_c, \lambda_{\mathrm{lift}}(t))$).**
Fix any $t \in (0, t_c)$ and $\lambda \in [\lambda_c, \lambda_{\mathrm{lift}}(t))$, so $t < t_{\max}(\lambda)$. Let $u = u(\lambda) > 0$ be given by (28)–(29) and $s_1 := \sqrt{\frac{2 - \lambda}{\lambda}} > 0$. Define the rank-1 vector $w = (w_0, w_1, w_2, w_3)^\top$ and multipliers:
$$
\begin{aligned}
w_0 &:= s_1\frac{1 + u}{\lambda} > 0, &
w_1 &:= -s_1\frac{1 + \lambda + u}{\lambda} = -(w_0 + s_1) < 0, \\
w_2 &:= s_1\frac{1 + u}{2 - \lambda} > s_1 > 0, &
w_3 &:= -s_1\frac{1 - (\lambda - 1)u}{2 - \lambda} = -\frac{u^2}{2 s_1} < 0,
\end{aligned}
\tag{34}
$$
and
$$
\begin{aligned}
\lambda_{f5} &:= 2(1 + u) > 0, \qquad \lambda_{B3} := -2\lambda w_1 w_2 = \frac{2}{\lambda}(1 + u)(1 + \lambda + u) > 0, \\
p_{dd} &:= w_0^2 + \frac{\lambda - 1}{\lambda^2}\lambda_{B3} > 0, \qquad B := w_0 w_2 + \frac{\lambda - 1}{2\lambda}\lambda_{B3}, \qquad C := w_2^2 - \frac{\lambda}{t_{\max}} - \frac{\lambda_{f5}}{2 t_{\max}}.
\end{aligned}
\tag{35}
$$
**Claim A (Exact rank-1 factorization):** $Q(t_{\max}(\lambda), \lambda) = -w w^\top$ identically.

*Proof of Claim A:* Note that $s_1^2 = \frac{2-\lambda}{\lambda}$ and $\frac{1}{t_{\max}} = \frac{u^2}{2(2-\lambda)} = \frac{1 - (\lambda - 1)u}{\lambda(2-\lambda)}$ by (29). Thus every entry of $Q(t_{\max}(\lambda), \lambda) + w w^\top$ lies in $\mathbb{Q}(\lambda)[u]/(\lambda u^2 + 2(\lambda - 1)u - 2)$ and vanishes identically:
- $(0,0)$: $-p_{dd} + \frac{\lambda - 1}{\lambda^2}\lambda_{B3} + w_0^2 = 0$ by definition of $p_{dd}$.
- $(0,1)$: $\frac{2-\lambda}{2\lambda^2}\lambda_{B3} + w_0 w_1 = \frac{2-\lambda}{\lambda}(-w_1 w_2) + \frac{2-\lambda}{\lambda} w_2 w_1 = 0$ since $w_0 = \frac{2-\lambda}{\lambda} w_2$.
- $(1,1)$: $1 - \frac{2}{\lambda} + w_0^2 + \frac{\lambda-2}{\lambda^2}\lambda_{B3} + w_1^2 = -s_1^2 + w_0^2 + 2\frac{2-\lambda}{\lambda} w_1 w_2 + w_1^2 = -s_1^2 + w_0^2 + 2 w_0 w_1 + w_1^2 = (w_0 + w_1)^2 - s_1^2 = (-s_1)^2 - s_1^2 = 0$.
- $(0,2)$: $-B + \frac{\lambda-1}{2\lambda}\lambda_{B3} + w_0 w_2 = 0$ by definition of $B$.
- $(1,2)$: $\frac{1}{2\lambda}\lambda_{B3} + w_1 w_2 = -w_1 w_2 + w_1 w_2 = 0$.
- $(2,2)$: $-\frac{\lambda}{t_{\max}} - C - \frac{\lambda_{f5}}{2 t_{\max}} + w_2^2 = 0$ by definition of $C$.
- $(2,3)$: $\frac{\lambda_{f5}}{2 t_{\max}} + w_2 w_3 = \frac{1 + u}{t_{\max}} + \bigl(s_1\frac{1+u}{2-\lambda}\bigr)\bigl(-\frac{u^2}{2s_1}\bigr) = \frac{1+u}{t_{\max}} - \frac{u^2(1+u)}{2(2-\lambda)} = 0$.
- $(0,3)$: $\frac{\lambda_{f5}}{2} - \frac{\lambda-1}{2\lambda}\lambda_{B3} + w_0 w_3 = (1+u) + (\lambda - 1)w_1 w_2 + \frac{2-\lambda}{\lambda}w_2 w_3$. Using $w_2 w_3 = -\frac{1+u}{t_{\max}}$ and $w_1 w_2 = -\frac{1}{\lambda^2}(1+u)(1+\lambda+u)$, simplifying modulo (29) yields $0$.
- $(1,3)$: $-1 + B - \frac{1}{2\lambda}\lambda_{B3} + w_1 w_3 = -1 + w_2\bigl(w_0 + (\lambda - 2)w_1\bigr) + w_1 w_3 = 0$ modulo (29).
- $(3,3)$: $-\frac{\lambda}{t_{\max}} + C - \frac{\lambda_{f5}}{2 t_{\max}} + w_3^2 = w_2^2 + w_3^2 - \frac{2\lambda + \lambda_{f5}}{t_{\max}} = 0$ modulo (29).

(All 10 symmetric entries of $Q(t_{\max}(\lambda), \lambda) + w w^\top = 0$ and the Claim B coercivity identity below hold identically in $\mathbb{Q}(\lambda)[u]/(\lambda u^2 + 2(\lambda - 1)u - 2)$. **Cleared-denominator degree bound:** In $R := \mathbb{Q}(\lambda)[u]/(\lambda u^2 + 2(\lambda - 1)u - 2)$, each product reduces $u^2 = \frac{2 - 2(\lambda - 1)u}{\lambda}$, contributing at most one factor of $\lambda$ to the denominator and $+1$ to each component degree. Tracking denominators from $r_0, r_1 \in \lambda^{-1}(\mathbb{Q}[\lambda]_{\le 1} + \mathbb{Q}[\lambda]_{\le 0}u)$, $r_2, r_3 \in (2-\lambda)^{-1}(\mathbb{Q}[\lambda]_{\le 0} + \mathbb{Q}[\lambda]_{\le 1}u)$, $s_1^2 = \frac{2-\lambda}{\lambda}$, $\frac{1}{t_{\max}} = \frac{1 - (\lambda-1)u}{\lambda(2-\lambda)}$, and $\lambda_{f5} = 2 + 2u$ gives denominators dividing $\lambda^2$ for $\lambda_{B3}$ (deg $\le 2$), $\lambda^4$ for $p_{dd}$ (deg $\le 3$), $\lambda^3$ for $B$ (deg $\le 3$), and $\lambda^2(2-\lambda)$ for $C$ (deg $\le 2$). Consequently, every entry of $\lambda^4(2-\lambda)\bigl(Q(t_{\max}(\lambda), \lambda) + w w^\top\bigr)$ lies in $\mathbb{Q}[\lambda]_{\le 5} + \mathbb{Q}[\lambda]_{\le 5} u$, and the Claim B coercivity difference multiplied by $\lambda^7(2-\lambda)$ lies in $\mathbb{Q}[\lambda]_{\le 8} + \mathbb{Q}[\lambda]_{\le 8} u$. By univariate polynomial uniqueness, vanishing at $18 \ge 9 = 8 + 1$ distinct rational values of $\lambda \in (1, 2)$ — checked in exact arithmetic by `verify.py` — certifies all 16 entries of $Q + ww^\top = 0$ and the Claim B identity identically over $\mathbb{Q}(\lambda)[u]/(\lambda u^2 + 2(\lambda - 1)u - 2)$.)

**Claim B (Strict coercivity $S_0(t) > S_0(t_{\max}) > 0$):**
By definition of $C$ in (35), $C + \frac{2\lambda + \lambda_{f5}}{2 t_{\max}} = w_2^2$. Setting $\kappa := \frac{\lambda - 1}{\lambda}\lambda_{B3} = -2(\lambda - 1)w_1 w_2 > 0$ and recalling $w_0 = \frac{2 - \lambda}{\lambda} w_2$ and $w_1 = -s_1 - w_0$:
$$
p_{dd}\!\left(C + \frac{2\lambda + \lambda_{f5}}{2 t_{\max}}\right) - B^2 \;=\; \left(w_0^2 + \frac{\kappa}{\lambda}\right)w_2^2 - \left(w_0 w_2 + \frac{\kappa}{2}\right)^2 \;=\; \kappa\left(\frac{\lambda - 1}{\lambda}w_2^2 - \frac{\kappa}{4}\right) \;=\; \frac{\kappa(\lambda - 1)}{2}\,w_2(w_2 - s_1) \;>\; 0,
$$
since $w_2 = s_1\frac{1 + u}{2 - \lambda} > s_1$ for all $\lambda \in (1, 2)$ and $u > 0$. By Lemma 4.2(3), $S_0(t) > S_0(t_{\max}) > 0$ and $V_m^k(z^*) \ge \|e_k\|^2$.

**Claim C (Strict residual dissipation and weak convergence on $t < t_{\max}(\lambda)$):**
Set $\delta := \frac{1}{t} - \frac{1}{t_{\max}(\lambda)} > 0$. By Claim A and Lemma 4.2(2),
$$
\langle \xi_k, (Q(t, \lambda) \otimes I_{\mathcal{H}})\xi_k\rangle \;=\; -\|w_0 d_{k-1} + w_1 d_k + w_2 g_{k-1} + w_3 g_k\|^2 - \delta\left(\lambda\|g_{k-1}\|^2 + \lambda\|g_k\|^2 + \frac{\lambda_{f5}}{2}\|g_k - g_{k-1}\|^2\right).
$$
Notice $w_2 = s_1\frac{1 + u}{2 - \lambda} > s_1\frac{1 - (\lambda - 1)u}{2 - \lambda} = |w_3|$, so $\|w_2 g_{k-1} + w_3 g_k\|^2 \le 2 w_2^2(\|g_{k-1}\|^2 + \|g_k\|^2)$. Applying the identity $\|A + B\|^2 \ge \alpha\|A\|^2 - \frac{\alpha}{1-\alpha}\|B\|^2$ with $\alpha := \frac{\delta\lambda}{\delta\lambda + 4 w_2^2} \in (0, 1)$ (so $\frac{\alpha}{1-\alpha} \cdot 2 w_2^2 = \frac{\delta\lambda}{2}$) yields
$$
\langle \xi_k, (Q(t, \lambda) \otimes I_{\mathcal{H}})\xi_k\rangle \;\le\; -\alpha\|w_0 d_{k-1} + w_1 d_k\|^2 - \frac{\delta\lambda}{2}\bigl(\|g_{k-1}\|^2 + \|g_k\|^2\bigr).
$$
Now use $w_1 = -(w_0 + s_1)$ in the exact algebraic identity:
$$
\|w_0 d_{k-1} - (w_0 + s_1) d_k\|^2 \;=\; s_1^2 \|d_k\|^2 + w_0(w_0 + s_1)\|d_k - d_{k-1}\|^2 + s_1 w_0\bigl(\|d_k\|^2 - \|d_{k-1}\|^2\bigr). \tag{36}
$$
Defining the augmented potential $\widetilde{V}_k(z^*) := V_c^k(z^*) + V_m^k(z^*) + \alpha s_1 w_0 \|d_{k-1}\|^2 \ge \|z^k - z^*\|_{\boldsymbol{\omega}}^2$ and adding Lemma 4.1 gives
$$
\widetilde{V}_{k+1}(z^*) - \widetilde{V}_k(z^*) \;\le\; -\alpha s_1^2 \|d_k\|^2 - \frac{\delta\lambda}{2}\bigl(\|g_{k-1}\|^2 + \|g_k\|^2\bigr) - \frac{\lambda(2-\lambda)}{2}\bigl(\|\tilde{y}^{k-1}\|_{\boldsymbol{\omega}}^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2\bigr). \tag{37}
$$

**Step 4: Unified Hilbert-space weak convergence (Regions IIa, IIb, and Remark 3.1).**
For $0 < \lambda < 1$, Remark 3.1 applies directly. For $\lambda \in [1, \lambda^\star(t))$, either (33) (Region IIb, $\widetilde{V}_k := V_k$) or (37) (Region IIa) holds, yielding (27) with $\kappa(t, \lambda) > 0$, hence $\min_{1 \le k \le K}\|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 \le \frac{\widetilde{V}_1(z^*)}{\kappa(t, \lambda)K} = O(1/K)$ and $\sum_{k=1}^\infty (\|d_k\|^2 + \|g_k\|^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2) < \infty$. In particular, $d_{k-1} \to 0$, $\tilde{y}^{k-1} \to 0$, and $g_{k-1} \to 0$ strongly, and $(z^k)$ is bounded (since $\|z^k - z^*\|_{\boldsymbol{\omega}}^2 \le \widetilde{V}_k(z^*) \le \widetilde{V}_1(z^*)$). By convexity of $f$,
$$
0 \;\le\; F_{k-1} \;=\; \gamma D_f(x^{k-1}, x^*) \;\le\; \langle g_{k-1}, e_{k-1}\rangle \;\le\; \|g_{k-1}\|\,\|e_{k-1}\| \;\longrightarrow\; 0.
$$
Thus every auxiliary term in $\widetilde{V}_k(z^*) - \|z^k - z^*\|_{\boldsymbol{\omega}}^2$ vanishes as $k \to \infty$, so $\lim_{k \to \infty} \|z^k - z^*\|_{\boldsymbol{\omega}}^2 = \lim_{k \to \infty} \widetilde{V}_k(z^*)$ exists for every $z^* \in \operatorname{Fix}(T_{\mathrm{GFB}})$. The exact same Browder demiclosedness + Opial argument from Theorem 1 (Part 3) concludes that $z^k \rightharpoonup z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$ and $x^k \rightharpoonup \bar{z}^\dagger \in \operatorname{zer}(\nabla f + \sum_{i=1}^n B_i)$ weakly. $\square$

---

## 5. Theorem 3 — Exact Non-Gradient Cocoercive Convergence Region (Including the Boundary $\lambda = 2 - \frac{t}{2}$)

### Theorem 3 (Complete Necessary and Sufficient Convergence Region for General $C \in \mathcal{C}_{1/L}$)

Let $n \ge 1$ and $\boldsymbol{\omega} \in \Delta_n^{++}$. Across the class of general $L^{-1}$-cocoercive operators $C \in \mathcal{C}_{1/L}(\mathcal{H})$ and maximally monotone operators $B_1, \dots, B_n \colon \mathcal{H} \rightrightarrows \mathcal{H}$ with $\operatorname{zer}(C + \sum_{i=1}^n B_i) \neq \emptyset$, the **exact necessary and sufficient weak-convergence region** of constant-relaxation GFB (2) — with sufficiency holding in every real Hilbert space $\mathcal{H}$ and necessity holding **uniformly over real Hilbert spaces** (specifically, in every real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$, via a planar $\mathbb{R}^2$ instance extended by zero on its orthogonal complement) — is
$$
\mathcal{R}_{\mathrm{coc}} \;:=\; \left\{(t, \lambda) \in (0, \infty)^2 \;:\; 0 < t < 4,\quad 0 < \lambda \le 2 - \frac{t}{2}\right\} \setminus \{(2, 1)\}. \tag{38}
$$
Specifically:
1. *(Open interior sufficiency — Dao & Phan 2021 Cor. 4.2, Aragón-Artacho & Torregrosa-Belén 2022 Thm. 3.3, and direct pairwise descent):* For every $0 < t < 4$ and $0 < \lambda < 2 - \frac{t}{2}$, $(z^k)$ converges weakly in $\mathcal{H}^n$ to a fixed point $z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$ with $x^k = \bar{z}^k \rightharpoonup \bar{z}^\dagger \in \operatorname{zer}(C + \sum_{i=1}^n B_i)$ and $\sum_{k=0}^\infty \|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 < \infty$ (yielding $O(1/K)$ best-iterate squared residual norm decay).
2. *(Boundary weak convergence at $\lambda = 2 - \frac{t}{2}$ for all $t \in (0, 4) \setminus \{2\}$):* For every $t \in (0, 4) \setminus \{2\}$ and constant relaxation $\lambda = 2 - \frac{t}{2} \in (0, 2) \setminus \{1\}$, $(z^k)$ converges weakly in $\mathcal{H}^n$ to a fixed point $z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$, and $(x^k)$ converges weakly in $\mathcal{H}$ to a solution $x^\dagger \in \operatorname{zer}(C + \sum_{i=1}^n B_i)$.
3. *(Exact zero-gap converse — isolated boundary point $(2, 1)$ and strict exterior):*
   - At the unique excluded boundary point $(t, \lambda) = (2, 1)$, GFB fails to converge (in every real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 1$) on the 1D quadratic $f(x) = \frac{L}{2}x^2$ ($C(x) = Lx \in \mathcal{C}_{1/L}(\mathbb{R})$), $B_1 = \dots = B_n = 0$ via the exact period-2 cycle $z_i^k = x^k = (-1)^k x^0$ (Theorem 1, Part 4).
   - For every strict-exterior point $(t, \lambda) \notin \overline{\mathcal{R}_{\mathrm{coc}}}$ — i.e., either ($0 < t < 4$ and $\lambda > 2 - \frac{t}{2}$) or ($t \ge 4$ and any $\lambda > 0$) — there exists an explicit linear instance on $\mathbb{R}^2$ (hence embedding into every real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge 2$) with $C \in \mathcal{C}_{1/L}(\mathbb{R}^2)$ and skew-symmetric maximally monotone $B_1, \dots, B_n$ for which GFB diverges exponentially from every nonzero diagonal initialization $z_1^0 = \dots = z_n^0 = x^0 \neq 0$. *(Note: for $0 < t < 2$, the strict-exterior forward–backward converse already follows from the scaled-relative-graph construction of Huang, Ryu & Yin, `arXiv:1912.01593`, and for $t > 4$, planar divergence for every $\lambda > 0$ already follows from the exact forward–backward composition region of Giselsson & Moursi, `arXiv:1912.13165` §8.2, both upon diagonal lift to GFB; the explicit construction below covers all $t \in (0, \infty)$ uniformly, including $t \in [2, 4]$.)*

### Proof of Theorem 3

**Pairwise nonexpansive descent bound (Parts 1 & 2):** Let $U(z) := z + \lambda(T_{\mathrm{GFB}}(z) - z)$ denote the relaxed GFB operator on $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$, so $\operatorname{Fix}(U) = \operatorname{Fix}(T_{\mathrm{GFB}})$ for every $\lambda > 0$. Take any two points $z, z' \in \mathcal{H}^n$ with associated variables $(x, y, r, \tilde{y}, u)$ and $(x', y', r', \tilde{y}', u')$ as in Lemma 2.0, and set $\Delta z := z - z'$, $\Delta x := x - x'$, $\Delta \tilde{z} := \tilde{z} - \tilde{z}'$, $\Delta r := r - r'$, $\Delta \tilde{y} := \tilde{y} - \tilde{y}'$, and $\Delta g := \gamma(C(x) - C(x'))$. Since $y_i - y_i' = (\Delta x + \Delta r) + \Delta \tilde{y}_i$ and $\frac{\gamma}{\omega_i}(u_i - u_i') = (-\Delta r - \Delta g) - (\Delta \tilde{z}_i + \Delta \tilde{y}_i)$, monotonicity of each $B_i$ and orthogonality (6) yield
$$
0 \;\le\; \gamma\sum_{i=1}^n \langle y_i - y_i',\; u_i - u_i'\rangle \;=\; \langle \Delta x + \Delta r,\; -\Delta r - \Delta g\rangle + \langle \Delta \tilde{y},\; -\Delta \tilde{z} - \Delta \tilde{y}\rangle_{\boldsymbol{\omega}}.
$$
Expanding $\|U(z) - U(z')\|_{\boldsymbol{\omega}}^2 - \|z - z'\|_{\boldsymbol{\omega}}^2 = 2\lambda\langle \Delta x, \Delta r\rangle + \lambda^2\|\Delta r\|^2 + 2\lambda\langle \Delta \tilde{z}, \Delta \tilde{y}\rangle_{\boldsymbol{\omega}} + \lambda^2\|\Delta \tilde{y}\|_{\boldsymbol{\omega}}^2$, adding $2\lambda$ times the pairwise $B$-monotonicity inequality above (which cancels $2\lambda\langle \Delta x, \Delta r\rangle$ and $2\lambda\langle \Delta \tilde{z}, \Delta \tilde{y}\rangle_{\boldsymbol{\omega}}$ identically), applying $L^{-1}$-cocoercivity $\langle \Delta x, \Delta g\rangle \ge \frac{1}{t}\|\Delta g\|^2$, and completing the square in $\Delta g$ gives, for **all** $t > 0$, $\lambda > 0$, and $z, z' \in \mathcal{H}^n$:
$$
\|U(z) - U(z')\|_{\boldsymbol{\omega}}^2 \;\le\; \|z - z'\|_{\boldsymbol{\omega}}^2 - \lambda(2 - \lambda)\|\Delta \tilde{y}\|_{\boldsymbol{\omega}}^2 - \frac{2\lambda}{t}\left\|\Delta g + \frac{t}{2}\Delta r\right\|^2 - \lambda\!\left(2 - \frac{t}{2} - \lambda\right)\|\Delta r\|^2. \tag{38a}
$$

**Proof of Part 1 (Open interior $0 < t < 4$, $0 < \lambda < 2 - \frac{t}{2}$):** All three coefficients $\lambda(2 - \lambda)$, $\frac{2\lambda}{t}$, and $\lambda(2 - \frac{t}{2} - \lambda)$ in (38a) are strictly positive, so $U$ is nonexpansive on $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$. Evaluating (38a) at $(z^k, z^*)$ for any $z^* \in \operatorname{Fix}(U)$ shows $\|z^k - z^*\|_{\boldsymbol{\omega}}$ is nonincreasing and $\sum_{k=0}^\infty (\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 + \|r_k\|^2) < \infty$, whence $(I - U)(z^k) = -\lambda(r_k \mathbf{1} + \tilde{y}^k) \to 0$ strongly. By Browder's demiclosedness principle for the nonexpansive operator $U$ and Opial's lemma in $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$, $z^k \rightharpoonup z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$ and $x^k \rightharpoonup \bar{z}^\dagger \in \operatorname{zer}(C + \sum_{i=1}^n B_i)$. (This matches Dao & Phan 2021 Cor. 4.2 and Aragón-Artacho & Torregrosa-Belén 2022 Thm. 3.3 on the open interior.)

**Proof of Part 2 (Boundary $\lambda = 2 - \frac{t}{2}$ for $t \in (0, 4) \setminus \{2\}$):** Set $\lambda = 2 - \frac{t}{2} \in (0, 2) \setminus \{1\}$, so $\lambda(2 - \lambda) = \frac{t(4 - t)}{4} > 0$, $\frac{2\lambda}{t} = \frac{4 - t}{t} > 0$, and $2 - \frac{t}{2} - \lambda = 0$. Inequality (38a) becomes
$$
\|U(z) - U(z')\|_{\boldsymbol{\omega}}^2 \;\le\; \|z - z'\|_{\boldsymbol{\omega}}^2 - \lambda(2 - \lambda)\|\Delta \tilde{y}\|_{\boldsymbol{\omega}}^2 - \frac{2\lambda}{t}\left\|\Delta g + \frac{t}{2}\Delta r\right\|^2 \qquad \forall z, z' \in \mathcal{H}^n. \tag{38b}
$$
In particular, $U$ is **nonexpansive** on $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$. We proceed in five elementary steps:

1. *Fejér monotonicity and vanishing residuals:* Fix any $z^* \in \operatorname{Fix}(U)$ and evaluate (38b) at $(z^k, z^*)$ (where $r^* = 0$ and $\tilde{y}^* = 0$):
   $$
   \|z^{k+1} - z^*\|_{\boldsymbol{\omega}}^2 \;\le\; \|z^k - z^*\|_{\boldsymbol{\omega}}^2 - \lambda(2 - \lambda)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 - \frac{2\lambda}{t}\left\|g_k + \frac{t}{2}r_k\right\|^2.
   $$
   Hence $\|z^k - z^*\|_{\boldsymbol{\omega}}$ is nonincreasing (so $\lim_{k\to\infty}\|z^k - z^*\|_{\boldsymbol{\omega}}$ exists for every $z^* \in \operatorname{Fix}(U)$, and $\{z^k\}$, $\{x^k\}$, $\{r_k\}$ are bounded with $\|x^k - x^*\| \le \|z^k - z^*\|_{\boldsymbol{\omega}} \le \|z^0 - z^*\|_{\boldsymbol{\omega}} =: R_0$), and telescoping gives $\sum_{k=0}^\infty \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 < \infty$ and $\sum_{k=0}^\infty \|q_k\|^2 < \infty$, where $q_k := g_k + \frac{t}{2}r_k$. In particular,
   $$
   \tilde{y}^k \;\longrightarrow\; 0 \quad \text{strongly in } \mathcal{H}^n, \qquad q_k := g_k + \frac{t}{2}r_k \;\longrightarrow\; 0 \quad \text{strongly in } \mathcal{H}.
   $$

2. *Convergence of $\|r_k\|$:* Applying nonexpansiveness of $U$ to consecutive iterates $(z^k, z^{k-1})$ ($k \ge 1$) yields
   $$
   \|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 \;=\; \|U(z^k) - U(z^{k-1})\|_{\boldsymbol{\omega}}^2 \;\le\; \|z^k - z^{k-1}\|_{\boldsymbol{\omega}}^2,
   $$
   so $\|z^{k+1} - z^k\|_{\boldsymbol{\omega}}^2 = \lambda^2(\|r_k\|^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2)$ converges to a finite limit as $k \to \infty$. Since $\lambda > 0$ and $\|\tilde{y}^k\|_{\boldsymbol{\omega}} \to 0$, there exists $\rho \ge 0$ such that
   $$
   \lim_{k \to \infty} \|r_k\| \;=\; \rho.
   $$

3. *Asymptotic regularity of $r_k$ ($r_k - r_{k-1} \to 0$ strongly) on both halves of $(0, 4) \setminus \{2\}$:*
   - **Case 1: $0 < t < 2$ (so $\lambda = 2 - \frac{t}{2} \in (1, 2)$ and $1 - \frac{t}{2} = \lambda - 1 > 0$).** Use the consecutive-iterate backward monotonicity inequality $0 \le M_{B3}^k + C_{B3}^k$ from Lemma 2.0 (9), written in terms of $r_k = d_k / \lambda$:
     $$
     M_{B3}^k \;=\; \bigl\langle (\lambda - 1)r_{k-1} + r_k,\; (r_{k-1} - r_k) + (g_{k-1} - g_k)\bigr\rangle.
     $$
     Substituting $g_j = -\frac{t}{2}r_j + q_j$ and $1 - \frac{t}{2} = \lambda - 1$ gives $(r_{k-1} - r_k) + (g_{k-1} - g_k) = (\lambda - 1)(r_{k-1} - r_k) + (q_{k-1} - q_k)$. Expanding $\langle (\lambda - 1)r_{k-1} + r_k, r_{k-1} - r_k\rangle = \frac{\lambda}{2}(\|r_{k-1}\|^2 - \|r_k\|^2) - \frac{2 - \lambda}{2}\|r_k - r_{k-1}\|^2$ yields the exact identity
     $$
     M_{B3}^k \;=\; \frac{\lambda(\lambda - 1)}{2}\bigl(\|r_{k-1}\|^2 - \|r_k\|^2\bigr) - \frac{(\lambda - 1)(2 - \lambda)}{2}\|r_k - r_{k-1}\|^2 + \bigl\langle (\lambda - 1)r_{k-1} + r_k,\; q_{k-1} - q_k\bigr\rangle.
     $$
     Since $M_{B3}^k + C_{B3}^k \ge 0$, rearranging gives
     $$
     \frac{(\lambda - 1)(2 - \lambda)}{2}\|r_k - r_{k-1}\|^2 \;\le\; \frac{\lambda(\lambda - 1)}{2}\bigl(\|r_{k-1}\|^2 - \|r_k\|^2\bigr) + \bigl\langle (\lambda - 1)r_{k-1} + r_k,\; q_{k-1} - q_k\bigr\rangle + C_{B3}^k. \tag{38c}
     $$
     As $k \to \infty$, $\|r_{k-1}\|^2 - \|r_k\|^2 \to \rho^2 - \rho^2 = 0$, $\{r_k\}$ is bounded while $q_{k-1} - q_k \to 0$, and $C_{B3}^k = \langle \tilde{y}^k - \tilde{y}^{k-1}, -\tilde{y}^k + (1-\lambda)\tilde{y}^{k-1}\rangle_{\boldsymbol{\omega}} \to 0$ since $\tilde{y}^k \to 0$. Because $\frac{(\lambda - 1)(2 - \lambda)}{2} = \frac{t(2 - t)}{8} > 0$, it follows that $\|r_k - r_{k-1}\| \to 0$.
   - **Case 2: $2 < t < 4$ (so $\lambda = 2 - \frac{t}{2} \in (0, 1)$ and $1 - \lambda = \frac{t - 2}{2} > 0$).** Use forward $L^{-1}$-cocoercivity of $C$ between consecutive iterates $x^k, x^{k-1}$ (where $x^k - x^{k-1} = \lambda r_{k-1}$ and $\gamma(C(x^k) - C(x^{k-1})) = g_k - g_{k-1}$):
     $$
     0 \;\le\; \lambda\langle r_{k-1},\; g_k - g_{k-1}\rangle - \frac{1}{t}\|g_k - g_{k-1}\|^2.
     $$
     Substituting $g_k - g_{k-1} = -\frac{t}{2}(r_k - r_{k-1}) + (q_k - q_{k-1})$ and using $\langle r_{k-1}, r_k - r_{k-1}\rangle = \frac{1}{2}(\|r_k\|^2 - \|r_{k-1}\|^2 - \|r_k - r_{k-1}\|^2)$ yields the exact algebraic identity
     $$
     \lambda\langle r_{k-1},\; g_k - g_{k-1}\rangle - \frac{1}{t}\|g_k - g_{k-1}\|^2 \;=\; \frac{\lambda t}{4}\bigl(\|r_{k-1}\|^2 - \|r_k\|^2\bigr) - \frac{t(1 - \lambda)}{4}\|r_k - r_{k-1}\|^2 + \bigl\langle r_k - (1 - \lambda)r_{k-1},\; q_k - q_{k-1}\bigr\rangle - \frac{1}{t}\|q_k - q_{k-1}\|^2.
     $$
     Rearranging gives
     $$
     \frac{t(1 - \lambda)}{4}\|r_k - r_{k-1}\|^2 \;\le\; \frac{\lambda t}{4}\bigl(\|r_{k-1}\|^2 - \|r_k\|^2\bigr) + \bigl\langle r_k - (1 - \lambda)r_{k-1},\; q_k - q_{k-1}\bigr\rangle. \tag{38d}
     $$
     As $k \to \infty$, the right-hand side vanishes because $\|r_{k-1}\|^2 - \|r_k\|^2 \to 0$, $\{r_k\}$ is bounded, and $q_k - q_{k-1} \to 0$. Because $\frac{t(1 - \lambda)}{4} = \frac{t(t - 2)}{8} > 0$, it follows again that $\|r_k - r_{k-1}\| \to 0$.

4. *Fixed-window mean-step averaging ($\rho = 0$):* Fix any integer $M \ge 1$. Telescoping the exact mean update $x^{j+1} - x^j = \lambda r_j$ from (7) over $j = k, \dots, k + M - 1$ gives
   $$
   x^{k+M} - x^k \;=\; \lambda \sum_{j=k}^{k+M-1} r_j \;=\; \lambda M r_k + \lambda \sum_{j=k}^{k+M-1} (r_j - r_k).
   $$
   By the triangle inequality and $\|x^{k+M} - x^k\| \le \|x^{k+M} - x^*\| + \|x^k - x^*\| \le 2 R_0$,
   $$
   \lambda M \|r_k\| \;\le\; 2 R_0 + \lambda \sum_{j=k}^{k+M-1} \sum_{m=k+1}^{j} \|r_m - r_{m-1}\|.
   $$
   Since $\|r_m - r_{m-1}\| \to 0$ and $M$ is fixed, the double sum vanishes as $k \to \infty$. Passing to the limit $k \to \infty$ gives $\lambda M \rho \le 2 R_0$ for every integer $M \ge 1$, hence $\rho = 0$, i.e., $r_k \to 0$ strongly in $\mathcal{H}$.

5. *Weak convergence via demiclosedness and Opial's lemma:* Combining $\tilde{y}^k \to 0$ and $r_k \to 0$ yields $\|(I - U)(z^k)\|_{\boldsymbol{\omega}}^2 = \lambda^2(\|r_k\|^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2) \to 0$. Since $U$ is nonexpansive on $(\mathcal{H}^n, \|\cdot\|_{\boldsymbol{\omega}})$, Browder's demiclosedness principle guarantees that every weak sequential cluster point of $(z^k)$ lies in $\operatorname{Fix}(U) = \operatorname{Fix}(T_{\mathrm{GFB}})$. Together with the existence of $\lim_{k\to\infty}\|z^k - z^*\|_{\boldsymbol{\omega}}$ for every $z^* \in \operatorname{Fix}(U)$ (Step 1), Opial's lemma implies $z^k \rightharpoonup z^\dagger \in \operatorname{Fix}(T_{\mathrm{GFB}})$ weakly in $\mathcal{H}^n$, and hence $x^k = \bar{z}^k \rightharpoonup \bar{z}^\dagger \in \operatorname{zer}(C + \sum_{i=1}^n B_i)$ weakly in $\mathcal{H}$.

**Proof of Part 3 (Converse):** At $(t, \lambda) = (2, 1)$, the 1D quadratic example of Theorem 1 (Part 4) gives $z_i^{k+1} = x^{k+1} = -x^k$, a non-convergent period-2 cycle. For every strict-exterior point, identify $\mathbb{R}^2 \cong \mathbb{C}$ via the $90^\circ$ rotation matrix $J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix} \leftrightarrow i$. For any $\delta \in (0, 1)$, define
$$
C \;:=\; L\,\delta\bigl(\delta I + \sqrt{1 - \delta^2}\, J\bigr) \;\longleftrightarrow\; L\,\delta\bigl(\delta + i\sqrt{1 - \delta^2}\bigr), \qquad B_j \;:=\; \frac{\omega_j}{\gamma}\,\varepsilon J \;\longleftrightarrow\; \frac{\omega_j}{\gamma}\, i\varepsilon \quad (j = 1, \dots, n),
$$
where $\varepsilon \in \mathbb{R}$ is chosen below. Since $|C z|^2 = L^2 \delta^2 |z|^2$ and $\langle C z, z\rangle = L \delta^2 |z|^2 = L^{-1}|C z|^2$, $C$ is **exact $L^{-1}$-cocoercive** on $\mathbb{R}^2$; since $\langle B_j x, x\rangle = 0$, each $B_j$ is maximally monotone.

For any diagonal initialization $z_1^0 = \dots = z_n^0 = x^0$, by symmetry all $z_j^k = x^k$ remain identical for all $k \ge 0$, with $J_{(\gamma/\omega_j) B_j} = (I + \varepsilon J)^{-1} \leftrightarrow \frac{1}{1 + i\varepsilon}$. Hence GFB reduces to the exact scalar complex iteration $x^{k+1} = \mu\, x^k$ with
$$
\mu \;=\; 1 + \lambda\left(\frac{1 - t\delta(\delta + i\sqrt{1 - \delta^2})}{1 + i\varepsilon} - 1\right) \;=\; 1 + \lambda\,\zeta, \qquad \zeta := -\frac{t\delta^2 + i\bigl(\varepsilon + t\delta\sqrt{1 - \delta^2}\bigr)}{1 + i\varepsilon}.
$$
We have $|\mu|^2 - 1 = \lambda|\zeta|^2\bigl(\lambda + 2\operatorname{Re}(\zeta^{-1})\bigr)$. Compute $\operatorname{Re}(-\zeta^{-1})$ explicitly:
$$
\operatorname{Re}(-\zeta^{-1}) \;=\; \frac{(1)\bigl(t\delta^2\bigr) + \varepsilon\bigl(\varepsilon + t\delta\sqrt{1 - \delta^2}\bigr)}{t^2\delta^4 + \bigl(\varepsilon + t\delta\sqrt{1 - \delta^2}\bigr)^2}. \tag{39}
$$
Set $\varepsilon := \alpha \delta$ with $\alpha \in \mathbb{R}$ fixed satisfying $\alpha + t \neq 0$, and let $\delta \to 0^+$ (at the excluded value $\alpha = -t$, $\varepsilon + t\delta\sqrt{1-\delta^2} = O(\delta^3)$, so the denominator of (39) is $O(\delta^4)$ while the numerator is $t\delta^2 + O(\delta^4)$, giving $-2\operatorname{Re}(\zeta^{-1}) \to +\infty$). For $\alpha + t \neq 0$, dividing numerator and denominator of (39) by $\delta^2$ gives
$$
\lim_{\delta \to 0^+} \bigl(-2\operatorname{Re}(\zeta^{-1})\bigr) \;=\; \frac{2\bigl(\alpha^2 + \alpha t + t\bigr)}{(\alpha + t)^2} \;=\; \left(2 - \frac{t}{2}\right) + \frac{t\,(\alpha + t - 2)^2}{2(\alpha + t)^2}.
$$
In particular, evaluating directly at the unique minimizer $\alpha := 2 - t$ (so $\alpha + t = 2 \neq 0$) gives:
$$
\frac{2\bigl((2 - t)^2 + t(2 - t) + t\bigr)}{2^2} \;=\; \frac{2(4 - 2t + t)}{4} \;=\; 2 - \frac{t}{2}. \tag{40}
$$
For $0 < t < 4$ and any $\lambda > 2 - \frac{t}{2}$, choosing $\alpha = 2 - t$ and $\delta \in (0, 1)$ sufficiently small makes $-2\operatorname{Re}(\zeta^{-1}) < \lambda$, hence $|\mu| > 1$. For $t = 4$ and any $\lambda > 0$, choosing $\alpha = -2$ makes $-2\operatorname{Re}(\zeta^{-1}) \to 0 < \lambda$, hence $|\mu| > 1$ for small $\delta > 0$. For $t > 4$, choosing $\alpha = 2 - t$ makes $\lim_{\delta \to 0^+} (-2\operatorname{Re}(\zeta^{-1})) = 2 - \frac{t}{2} < 0$, so $|\mu| > 1$ for **every** $\lambda > 0$ once $\delta > 0$ is sufficiently small. $\square$

### Corollary 3.1 (Strict Gradient-vs.-Cocoercive Separation Everywhere on $(0, \infty) \setminus \{2\}$)

Comparing Theorems 1–2 against Theorem 3, gradient structure $C = \nabla f$ **strictly enlarges** the GFB stability frontier at every $t \in (0, \infty) \setminus \{2\}$: finitely on $(0, 4) \setminus \{2\}$ (e.g., $\frac{3}{2} \to \sqrt{3}$ at $t = 1$, $\frac{5}{4} \to \frac{4}{3}$ at $t = \frac{3}{2}$, $\frac{1}{2} \to \frac{2}{3}$ at $t = 3$) and **infinitely** on $[4, \infty)$ ($0 \to \frac{2}{t} > 0$). At the unique tangent point $t = 2$, both $\mathcal{F}_{0,L}$ and $\mathcal{C}_{1/L}$ share the exact same necessary and sufficient relaxation range $0 < \lambda < 1$ (both failing at $\lambda = 1$ via the 1D quadratic two-cycle).

---

## 6. Theorem 4 — Exact Separation Between `GFB` and General Davis–Yin Three-Operator Splitting (`DYS`)

Recall Davis–Yin three-operator splitting (`DYS`, Davis & Yin 2017) for $0 \in A(x) + B(x) + C(x)$:
$$
x^k := J_{\gamma B}(z^k), \qquad y^k := J_{\gamma A}\bigl(2x^k - z^k - \gamma C(x^k)\bigr), \qquad z^{k+1} := z^k + \lambda(y^k - x^k). \tag{41}
$$
Although GFB can be embedded as a special case of DYS in $\mathcal{H}^n$, the converse fails drastically: **even when $C = \nabla f$ is a smooth convex quadratic gradient**, general DYS cannot break the classical ceiling $\lambda < 2 - \frac{t}{2}$!

### Theorem 4 (Exact Quantitative Separation of GFB over General DYS Under Gradient Structure $C = \nabla f$)

Under gradient structure $C = \nabla f$ ($\mathcal{F}_{0,L}$), GFB strictly outperforms general DYS at **every $t = \gamma L \in (0, \infty) \setminus \{2\}$** (while at the unique point $t = 2$, both methods share the exact same sharp relaxation ceiling $\lambda < 1$, failing at $\lambda = 1$ via the 1D quadratic two-cycle):
1. *(Pure convex optimization separation on all $t \in (0, 2)$):* For every $t = \gamma L \in (0, 2)$, let $c := \frac{t}{4 - t} \in (0, 1)$, $\phi := \arccos(c) \in (0, \frac{\pi}{2})$, $e_B := (1, 0)^\top$, $e_A := (\cos\phi, \sin\phi)^\top$, and $u := (\cos\frac{\phi}{2}, \sin\frac{\phi}{2})^\top$ on $\mathcal{H} = \mathbb{R}^2$. Define the pure convex quadratic / subspace problem
   $$
   A := N_{\operatorname{span}(e_A)}, \qquad B := N_{\operatorname{span}(e_B)}, \qquad f(x) := \frac{L}{2}\langle u, x\rangle^2 \in \mathcal{F}_{0,L}(\mathbb{R}^2). \tag{42}
   $$
   Then the DYS update (41) is linear $z^{k+1} = (I + \lambda G_{\mathrm{DYS}}) z^k$, where $G_{\mathrm{DYS}}$ has exact eigenvalues (rational functions of $t$)
   $$
   \mu_1 \;=\; -\frac{4}{4 - t}, \qquad \mu_2 \;=\; -\frac{2(2 - t)}{4 - t}. \tag{43}
   $$
   Hence $I + \lambda G_{\mathrm{DYS}}$ has the real eigenvalue $1 - \frac{4\lambda}{4 - t}$ along the explicit eigenvector $v_1 = \bigl(1, \frac{\sin\phi}{1 + c}\bigr)^\top$: it **already equals $-1$ at equality $\lambda = 2 - \frac{t}{2}$** (producing a non-convergent period-2 cycle $z^k = (-1)^k v_1$) and satisfies $1 - \frac{4\lambda}{4 - t} < -1$ (exponential divergence) for every $\lambda > 2 - \frac{t}{2}$. By contrast, on $(0, 2)$ GFB converges weakly at $\lambda = 2 - \frac{t}{2}$ (Theorem 3) and converges globally for every $0 < \lambda < \lambda^\star(t)$ where $\lambda^\star(t) > 2 - \frac{t}{2}$ (Theorem 2).
2. *(Monotone $A, B$ + strongly convex quadratic $f$ separation on all $t \in (0, \infty) \setminus \{2\}$):* For every $t = \gamma L > 0$ and every $s > 0$, consider on $\mathcal{H} = \mathbb{R}^2$ the strongly convex quadratic $f(x) = \frac{L}{2}\|x\|^2 \in \mathcal{F}_{L,L}(\mathbb{R}^2)$ ($C = \nabla f = L I$) and skew-symmetric maximally monotone operators $A = B = \frac{s}{\gamma} J$ (matching the exact operator hypotheses of Theorems 1 and 2). Then DYS (41) acts on $\mathbb{R}^2 \cong \mathbb{C}$ as $z^{k+1} = (1 + \lambda\mu_s) z^k$ with
   $$
   \mu_s \;=\; -\frac{t + 2is}{(1 + is)^2}, \qquad |1 + \lambda\mu_s|^2 - 1 \;=\; \lambda|\mu_s|^2\left(\lambda - \frac{2\bigl(t + (4 - t)s^2\bigr)}{t^2 + 4s^2}\right). \tag{44}
   $$
   As $s \to \infty$, $\frac{2(t + (4-t)s^2)}{t^2 + 4s^2} \to 2 - \frac{t}{2}$. Consequently, for each exterior pair $(t, \lambda)$ with ($0 < t < 4, \, \lambda > 2 - \frac{t}{2}$) or ($t \ge 4, \, \lambda > 0$), choosing $s > 0$ sufficiently large (depending on $(t, \lambda)$) yields $|1 + \lambda\mu_s| > 1$ and hence exponential divergence of DYS, whereas GFB converges globally across all $t \in (0, \infty), \, 0 < \lambda < \lambda^\star(t)$ on the exact same operator class — strictly exceeding DYS's ceiling at every $t \in (0, \infty) \setminus \{2\}$ (and sharing the exact sharp ceiling $\lambda < 1$ at $t = 2$).

### Proof of Theorem 4

**Part 1:** With $J_{\gamma B} = e_B e_B^\top$, $J_{\gamma A} = e_A e_A^\top$, and $\gamma \nabla f = t u u^\top$, writing $s_\phi := \sin\phi = \sqrt{1 - c^2}$ and noting $\langle u, e_B\rangle \langle u, e_A\rangle = \cos^2(\frac{\phi}{2}) = \frac{1 + c}{2}$, we have for any $z = (z_1, z_2)^\top$:
$$
\langle e_A,\, (2 J_{\gamma B} - I - t u u^\top J_{\gamma B}) z\rangle \;=\; a z_1 - s_\phi z_2, \qquad a := c - \frac{t(1 + c)}{2}.
$$
Hence $G_{\mathrm{DYS}} = \begin{pmatrix} a c - 1 & -s_\phi c \\ a s_\phi & -s_\phi^2 \end{pmatrix}$, whose determinant and trace are
$$
\det(G_{\mathrm{DYS}}) \;=\; -(a c - 1) s_\phi^2 + a c s_\phi^2 \;=\; s_\phi^2 \;=\; 1 - c^2, \qquad
\operatorname{tr}(G_{\mathrm{DYS}}) \;=\; a c - 1 - s_\phi^2 \;=\; -2(1 - c^2) - \frac{t}{2} c(1 + c).
$$
Substituting $c = \frac{t}{4 - t}$ (so $1 + c = \frac{4}{4 - t}$ and $1 - c = \frac{4 - 2t}{4 - t}$) yields directly:
$$
\det(G_{\mathrm{DYS}}) \;=\; \frac{8(2 - t)}{(4 - t)^2} \;=\; \left(-\frac{4}{4 - t}\right)\!\left(-\frac{2(2 - t)}{4 - t}\right),
$$
$$
\operatorname{tr}(G_{\mathrm{DYS}}) \;=\; -\frac{16(2 - t)}{(4 - t)^2} - \frac{2t^2}{(4 - t)^2} \;=\; -\frac{32 - 16t + 2t^2}{(4 - t)^2} \;=\; -\frac{2(4 - t)^2}{(4 - t)^2} \;=\; -2 \;=\; -\frac{4}{4 - t} - \frac{2(2 - t)}{4 - t},
$$
establishing (43). Moreover, $G_{\mathrm{DYS}} v_1 = \mu_1 v_1$ for the explicit nonzero eigenvector $v_1 = \bigl(1,\; \frac{s_\phi}{1 + c}\bigr)^\top$; at equality $\lambda = 2 - \frac{t}{2} = \frac{4 - t}{2}$, $(I + \lambda G_{\mathrm{DYS}}) v_1 = \bigl(1 + \frac{4 - t}{2}\cdot(-\frac{4}{4 - t})\bigr) v_1 = -v_1$, so initializing $z^0 = v_1$ produces an exact period-2 cycle $z^k = (-1)^k v_1$ already on the boundary $\lambda = 2 - \frac{t}{2}$, and exponential divergence for every $\lambda > 2 - \frac{t}{2}$.

**Part 2:** On $\mathbb{C} \cong \mathbb{R}^2$, $J_{\gamma A} = J_{\gamma B} = \frac{1}{1 + is}$ and $\gamma \nabla f = t$, so
$$
\mu_s \;=\; \frac{1}{1 + is}\left(\frac{2 - t}{1 + is} - 1\right) - \frac{1}{1 + is} \;=\; \frac{(2 - t) - 2(1 + is)}{(1 + is)^2} \;=\; -\frac{t + 2is}{(1 + is)^2}.
$$
Hence $-\mu_s^{-1} = \frac{(1 - s^2) + 2is}{t + 2is} = \frac{((1 - s^2) + 2is)(t - 2is)}{t^2 + 4s^2}$, whose real part is $\operatorname{Re}(-\mu_s^{-1}) = \frac{t(1 - s^2) + 4s^2}{t^2 + 4s^2} = \frac{t + (4 - t)s^2}{t^2 + 4s^2}$, giving the divergence threshold $\tau_s := 2\operatorname{Re}(-\mu_s^{-1}) = \frac{2\bigl(t + (4 - t)s^2\bigr)}{t^2 + 4s^2}$ in (44) (so $|1 + \lambda\mu_s| > 1 \iff \lambda > \tau_s$). For $t > 4$ and any $s > \sqrt{\frac{t}{t - 4}}$, the divergence threshold $\tau_s = 2\operatorname{Re}(-\mu_s^{-1})$ is strictly negative, so $|1 + \lambda\mu_s| > 1$ for every $\lambda > 0$; for $t = 4$ and any $\lambda > 0$, the divergence threshold equals $\tau_s = 2\operatorname{Re}(-\mu_s^{-1}) = \frac{2}{4 + s^2}$, so choosing any $s > 0$ with $\tau_s = \frac{2}{4 + s^2} < \lambda$ (which holds for every $s > 0$ when $\lambda \ge \frac{1}{2}$, and for every $s > \sqrt{\frac{2}{\lambda} - 4}$ when $0 < \lambda < \frac{1}{2}$) yields $|1 + \lambda\mu_s| > 1$; for $0 < t < 4$ and any $\lambda > 2 - \frac{t}{2}$, since $\lim_{s \to \infty} \tau_s = 2 - \frac{t}{2}$, choosing $s > 0$ sufficiently large (depending on $(t, \lambda)$) makes the divergence threshold $\tau_s = 2\operatorname{Re}(-\mu_s^{-1}) < \lambda$, hence $|1 + \lambda\mu_s| > 1$. $\square$

---

## 7. Theorem 5 — Unbounded-Stepsize Strongly Convex Linear Contraction ($t \ge 2$)

### Theorem 5 (Global Linear Contraction of GFB Beyond $2/L$ and $4/L$)

Let $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ with $0 < \mu \le L$, fix any $t := \gamma L \ge 2$ (with $m := \gamma \mu = \frac{\mu}{L} t \in (0, t]$) and any $0 < \lambda < \frac{2}{t}$, and let $V_k(z^*) = \|z^k - z^*\|_{\boldsymbol{\omega}}^2 + 2(1 - \frac{2}{t}) F_k$ be the Theorem 1 potential (12).
1. *($n = 1$, Relaxed Forward–Backward with arbitrary maximally monotone $B_1$):* With $\theta^\star \in (0, 1]$ from (14),
   $$
   V_{k+1}(z^*) \;\le\; (1 - \eta_1)\, V_k(z^*), \qquad \eta_1 \;:=\; \frac{\lambda \theta^\star}{\frac{1}{m} + 1 - \frac{2}{t}} \;\in\; (0, 1). \tag{45}
   $$
2. *(Arbitrary $n \ge 2$ GFB with $L_i$-Lipschitz maximally monotone $B_i$):* Suppose each $B_i \colon \mathcal{H} \to \mathcal{H}$ is single-valued and $L_i$-Lipschitz continuous, and set $\tau_{\max} := \max_{1 \le i \le n} \frac{\gamma L_i}{\omega_i} \ge 0$. Set $\theta := \frac{1}{2}\theta^\star \in (0, \frac{1}{2}]$,
   $$
   c_F := 2\lambda\theta > 0, \qquad c_r := \lambda\!\left(2 - \lambda(t - 1) - \frac{4}{t(2 - \theta)}\right) > 0, \qquad c_y := \lambda(2 - \lambda) > 0,
   $$
   $$
   A_F := \frac{2}{m}(1 + 4\tau_{\max}^2) + 2\!\left(1 - \frac{2}{t}\right) > 0, \qquad A_r := 4\tau_{\max}^2, \qquad A_y := 2(1 + \tau_{\max}^2) > 0.
   $$
   Then for all $k \ge 0$,
   $$
   V_{k+1}(z^*) \;\le\; (1 - \eta_n)\, V_k(z^*), \qquad \eta_n \;:=\; \begin{cases} \min\!\bigl(\frac{c_F}{A_F},\; \frac{c_r}{A_r},\; \frac{c_y}{A_y}\bigr), & \tau_{\max} > 0, \\ \min\!\bigl(\frac{c_F}{A_F},\; \frac{c_y}{A_y}\bigr), & \tau_{\max} = 0, \end{cases} \quad \eta_n \in (0, 1). \tag{46}
   $$
3. *(Necessity of $B_i$-regularity for $z^k$-contraction when $n \ge 2$):* For $n = 2$, $\omega_1 = \omega_2 = \frac{1}{2}$, $f(x) = \frac{L}{2}x^2 \in \mathcal{F}_{L,L}(\mathbb{R})$, and $B_1 = B_2 = N_{\{0\}}$, every $z = (v, -v)$ ($v \in \mathbb{R}$) is a fixed point of GFB ($x^k = y_1^k = y_2^k = 0$), so $z^k$ cannot contract to a unique fixed point $z^*$ without regularity on $B_i$.

### Proof of Theorem 5

**Part 1:** For $n = 1$, $\tilde{z}^k = 0$ identically, so $V_k(z^*) = \|e_k\|^2 + 2(1 - \frac{2}{t}) F_k$. By $\mu$-strong convexity of $f$, $F_k = \gamma D_f(x^k, x^*) \ge \frac{m}{2}\|e_k\|^2$, whence $\|e_k\|^2 \le \frac{2}{m} F_k$ and $V_k(z^*) \le 2\bigl(\frac{1}{m} + 1 - \frac{2}{t}\bigr) F_k$. Substituting into Theorem 1(2), $V_{k+1}(z^*) - V_k(z^*) \le -2\lambda\theta^\star F_k \le -\eta_1 V_k(z^*)$. To verify $\eta_1 < 1$ directly: $\frac{1}{m} + 1 - \frac{2}{t} \ge \frac{1}{t} + 1 - \frac{2}{t} = 1 - \frac{1}{t}$. If $t \ge 3$, then $\lambda \theta^\star \le \lambda < \frac{2}{t} \le \frac{2}{3} \le 1 - \frac{1}{t}$, so $\eta_1 < 1$. If $2 \le t < 3$, set $a := \lambda(t - 1) \in (0, 2 - \frac{2}{t})$; then $\lambda\theta^\star \le \frac{2a(2(t-1) - ta)}{t(t-1)(2-a)}$, and $\frac{2a(2(t-1) - ta)}{t(t-1)(2-a)} < 1 - \frac{1}{t} = \frac{t-1}{t}$ is equivalent to $2ta^2 - (t-1)(t+3)a + 2(t-1)^2 > 0$, whose discriminant in $a$ is $(t-1)^2[(t+3)^2 - 16t] = (t-1)^3(t - 9) < 0$ for all $t \in [2, 9)$. Thus $\eta_1 \in (0, 1)$ unconditionally for all $t \ge 2$, $0 < \lambda < \frac{2}{t}$, and $0 < m \le t$.

**Part 2:** Because $\theta = \frac{1}{2}\theta^\star < \theta_{\max} := \frac{2(t-1)(2/t - \lambda)}{2 - \lambda(t-1)}$, we have $2 - \theta > 2 - \theta_{\max} = \frac{4}{t(2 - \lambda(t-1))}$, so $c_r > 0$. The proof of Theorem 1(2) at this $\theta$ directly retains the $\|r_k\|^2$ dissipation term:
$$
V_{k+1}(z^*) - V_k(z^*) \;\le\; -c_F F_k - c_r \|r_k\|^2 - c_y \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2. \tag{47}
$$
Now use the $L_i$-Lipschitzness of $B_i$: $\|u_i^k - u_i^*\| \le L_i \|y_i^k - x^*\|$, i.e.,
$$
\bigl\|(-r_k - g_k) - (\tilde{z}_i^k - \tilde{z}_i^*) - \tilde{y}_i^k\bigr\|^2 \;\le\; \tau_{\max}^2 \|e_k + r_k + \tilde{y}_i^k\|^2.
$$
Multiplying by $\omega_i$, summing over $i = 1, \dots, n$, and applying orthogonality (6) yields
$$
\|r_k + g_k\|^2 + \|(\tilde{z}^k - \tilde{z}^*) + \tilde{y}^k\|_{\boldsymbol{\omega}}^2 \;\le\; \tau_{\max}^2\bigl(\|e_k + r_k\|^2 + \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2\bigr).
$$
Hence, by $\|a\|^2 \le 2\|a + b\|^2 + 2\|b\|^2$ applied twice:
$$
\begin{aligned}
\|\tilde{z}^k - \tilde{z}^*\|_{\boldsymbol{\omega}}^2 &\;\le\; 2\|(\tilde{z}^k - \tilde{z}^*) + \tilde{y}^k\|_{\boldsymbol{\omega}}^2 + 2\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 \\
&\;\le\; 2\tau_{\max}^2 \|e_k + r_k\|^2 + 2(1 + \tau_{\max}^2)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2 \\
&\;\le\; 4\tau_{\max}^2 \|e_k\|^2 + 4\tau_{\max}^2 \|r_k\|^2 + 2(1 + \tau_{\max}^2)\|\tilde{y}^k\|_{\boldsymbol{\omega}}^2.
\end{aligned}
$$
Using $\|e_k\|^2 \le \frac{2}{m} F_k$, we obtain
$$
V_k(z^*) \;=\; \|e_k\|^2 + \|\tilde{z}^k - \tilde{z}^*\|_{\boldsymbol{\omega}}^2 + 2\!\left(1 - \frac{2}{t}\right) F_k \;\le\; A_F F_k + A_r \|r_k\|^2 + A_y \|\tilde{y}^k\|_{\boldsymbol{\omega}}^2.
$$
Comparing term-by-term with (47) yields $V_{k+1}(z^*) - V_k(z^*) \le -\eta_n V_k(z^*)$, and $\frac{c_y}{A_y} = \frac{\lambda(2 - \lambda)}{2(1 + \tau_{\max}^2)} \le \frac{1}{2} < 1$ ensures $\eta_n \in (0, 1)$.

**Part 3:** Direct substitution into (2) with $J_{2\gamma N_{\{0\}}} \equiv 0$ gives $x^k = \frac{1}{2}(v - v) = 0$, $y_1^k = y_2^k = 0$, and $z_i^{k+1} = z_i^k$ for all $k \ge 0$. $\square$

---

## 8. Honest Scope Boundary, Open Questions, and Verification Coverage

- **Exactness across $[t_c, \infty)$:** For every $t = \gamma L \in [t_c, \infty)$ ($t_c = 1 + T^{-2} \approx 1.29560$), Theorems 1 and 2 together establish the **exact, zero-gap necessary and sufficient** GFB convergence frontier $0 < \lambda < \frac{2}{t}$ (matching the 1D quadratic converse).
- **Remaining open gap on $(0, t_c)$:** On $t \in (0, t_c)$, Theorem 2 proves global convergence for every $0 < \lambda < \lambda_{\mathrm{lift}}(t)$ strictly below the explicit rank-1 two-step lifted **sufficient** curve $\lambda_{\mathrm{lift}}(t)$ (which strictly beats $\lambda < 2 - \frac{t}{2}$ everywhere on $(0, t_c]$, e.g., $\sqrt{3} \approx 1.73205$ vs. $1.50$ at $t = 1$). On the necessity side, combining the 1D quadratic converse ($\lambda < \frac{2}{t}$, Theorem 1 Part 4) with the separate 1D normal-cone converse ($\lambda < 2$: taking $\mathcal{H} = \mathbb{R}$, $f \equiv 0 \in \mathcal{F}_{0,L}(\mathbb{R})$, $B_1 = \dots = B_n = N_{\{0\}}$, and $z_1^0 = \dots = z_n^0 = x^0 \neq 0$ gives $y_i^k = 0$ and $z_i^k = x^k = (1 - \lambda)^k x^0$, which oscillates with period 2 at $\lambda = 2$ and diverges exponentially for $\lambda > 2$, for every $t > 0$ and $\boldsymbol{\omega} \in \Delta_n^{++}$) yields the necessary condition $\lambda < \min(2, \frac{2}{t})$. We make no claim that $\lambda_{\mathrm{lift}}(t)$ is optimal over all two-step Lyapunov certificates; whether the true worst-case GFB convergence boundary on $(0, t_c)$ extends further into $[\lambda_{\mathrm{lift}}(t), \min(2, \frac{2}{t}))$ via richer two-step or $K \ge 3$-step lifted Lyapunov functionals, or whether a nonlinear counterexample already diverges strictly below $\min(2, \frac{2}{t})$, remains a sharp open problem.
- **Non-gradient $C \in \mathcal{C}_{1/L}$:** Theorem 3 closes this class completely with zero gap across all $(t, \lambda) \in (0, \infty)^2$ (with sufficiency in any real Hilbert space $\mathcal{H}$ and necessity uniformly across real Hilbert spaces of dimension $\dim \mathcal{H} \ge 2$): weak convergence holds on $\mathcal{R}_{\mathrm{coc}} = \{0 < t < 4,\; 0 < \lambda \le 2 - \frac{t}{2}\} \setminus \{(2, 1)\}$ (combining the open-region sufficiency of Dao & Phan 2021 Cor. 4.2 and Aragón-Artacho & Torregrosa-Belén 2022 Thm. 3.3 with our new boundary weak-convergence proof for $t \in (0, 4) \setminus \{2\}$), fails via a period-2 cycle at $(2, 1)$, and diverges exponentially at every strict-exterior point (unifying and bridging Huang–Ryu–Yin 2020 on $0 < t < 2$ and Giselsson–Moursi 2021 §8.2 on $t > 4$, and covering $t \in [2, 4]$).
- **Honest breakdown of machine verification coverage in `verify.py`:** All checks in `verify.py` execute in exact pure-stdlib integer/rational arithmetic (`fractions.Fraction`, zero floats, zero `assert` statements), partitioned into two distinct tiers:
  1. **Symbolic / all-parameter exact certificates:**
     - *Coefficientwise univariate polynomial arithmetic in $\mathbb{Q}[s]$ (Region IIb):* exact Tribonacci intersection polynomial identity, exact polynomial definitions of $B(s), \lambda_{B3}(s), N(s)$, exact polynomial factorizations $D_2(s) = p(s)q_2(s)$ and $D_3(s) = p(s)^2(1+s)^3 q_3(s)$, and exact single-interval Bernstein positivity ($\ge 1$ on $[0, \frac{5}{9}]$) for all six polynomials $\{\lambda\lambda_{f5}, 2\lambda^2 p_{dd}, D_1, q_2, q_3, S_{0,\mathrm{num}}\}$.
     - *Degree-bounded exact rational Lagrange interpolation:* (i) Region IIb verification of $2\lambda^2 Q_{1:3,1:3}(2/\lambda, \lambda) = N(s)$ and $2\lambda^2 Q(2/\lambda, \lambda) v_{\mathrm{null}} = 0$ (cleared polynomial degree $\le 7$ in $s$, certified identically in $\mathbb{Q}[s]$ by $10 \ge 8 = 7 + 1$ distinct rational points $s = k/20$); and (ii) Region IIa verification of all 16 entries of $Q(t_{\max}(\lambda), \lambda) + w w^\top = 0$ (cleared denominator $\lambda^4(2-\lambda)$, degree $\le 5$) and the Claim B coercivity identity (cleared denominator $\lambda^7(2-\lambda)$, degree $\le 8$), certified identically over $\mathbb{Q}(\lambda)[u]/(\lambda u^2 + 2(\lambda - 1)u - 2)$ by $18 \ge 9 = 8 + 1$ distinct rational values $\lambda = (20+k)/20 \in (1, 2)$.
     - *Exact quadratic-field point identities:* $(t, \lambda) = (1, \sqrt{3})$ in $\mathbb{Q}(\sqrt{3})$ and the small-$t$ asymptotic slope $-\frac{3-\sqrt{5}}{4}$ in $\mathbb{Q}(\sqrt{5})$.
  2. **Exact rational spot checks on finite parameter grids and trajectories** (corroborating the analytical proofs in Sections 2–7, which hold for all continuous parameter values): Theorem 1 three-square identity, $LDL^\top$ negative definiteness, and $\theta^\star$ range on a $7 \times 5$ interior grid of $(t, \lambda)$ with $t \ge 2$, together with the 1D quadratic converse at two relaxation values per $t$ ($\lambda = \frac{2}{t}$ and $\lambda = \frac{2}{t} + \frac{1}{100}$) across those 7 values of $t$ and the separate normal-cone converse at $\lambda \in \{2, \frac{201}{100}\}$; Lemma 4.1, Lemma 4.2, and square-splitting identity (36) on finite rational test vectors; Region IIb interior $LDL^\top$ negative definiteness on 8 rational grid points; Theorem 3 pairwise descent identity (38a) across 3 open-interior points ($0 < t < 4, \, 0 < \lambda < 2 - \frac{t}{2}$), 5 boundary points ($\lambda = 2 - \frac{t}{2}$), and 1 exterior point ($t = 5, \, \lambda = \frac{1}{3}$), boundary consecutive-iterate identities (38c)–(38d) on both halves $t \in (0, 2)$ and $t \in (2, 4)$, the $(2, 1)$ period-2 cycle, and strict-exterior Pythagorean 2D converses on finite rational grids; Theorem 4(a) two-subspace + rank-1 quadratic DYS construction (eigenvalues, eigenvector, boundary 2-cycle at $\lambda = 2 - \frac{t}{2}$, and divergence for $\lambda > 2 - \frac{t}{2}$) on 5 Pythagorean parameters $m \in \{2, 3, 4, 5, 10\}$ and Theorem 4(b) skew-monotone DYS identity on 9 values of $t \in [\frac{1}{2}, 10]$; Theorem 5 contraction rates $\eta_1, \eta_n \in (0, 1)$ on finite rational grids, the Theorem 5(3) non-unique fixed-point counterexample, and exact rational 3-operator 2D GFB trajectories covering Theorems 1, 2b, 2a (in $\mathbb{Q}(\sqrt{389})$), 3 (boundary), and 5.
