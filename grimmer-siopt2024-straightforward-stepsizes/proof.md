# Exact Characterization and Full Real-Domain Optimality of Length-2 and Length-3 Straightforward Stepsize Patterns for Smooth Convex Gradient Descent

**Target Conjecture:** Benjamin Grimmer, *"Provably Faster Gradient Descent via Long Steps"*, SIAM Journal on Optimization **34**(3), 2588–2608 (2024), DOI `10.1137/23M1588408` (`arXiv:2307.06324v5`, Feb 5, 2024), Section 3.3 Conjecture (arXiv v5, p. 14).

> *"Based on numerical exploration, we conjecture that patterns of the form $(3 - \eta, 1.5)$ are the longest straightforward patterns of length two and $(1.5, 5 - \eta, 1.5)$ are the longest of length three."*

---

## 1. Problem Statement, Prior Art, and Main Results

Let $\mathcal{F}_{0,L}(\mathbb{R}^n)$ denote the class of convex, differentiable, $L$-smooth functions $f : \mathbb{R}^n \to \mathbb{R}$ attaining a finite global minimum $f(x_\star) = \inf_{x \in \mathbb{R}^n} f(x)$ at some $x_\star \in \mathbb{R}^n$ with $\nabla f(x_\star) = 0$. Given a real stepsize pattern $h = (h_0, \dots, h_{t-1}) \in \mathbb{R}^t$ of length $t \ge 1$ (following Grimmer 2024, where stepsizes are not a priori restricted to be positive), one cycle of gradient descent with normalized stepsizes $h$ produces iterates
$$x_{k+1} = x_k - \frac{h_k}{L} \nabla f(x_k), \qquad k = 0, 1, \dots, t-1.$$
Following Grimmer (SIOPT 2024, Section 2, eq. (2.1)), for fixed $L, D > 0$, dimension $n \ge 1$, and initial objective gap bound $\delta \ge 0$, define the worst-case one-cycle objective gap
$$p_{L,D}^{(n)}(\delta) := \sup \Big\{ f(x_t) - f(x_\star) : f \in \mathcal{F}_{0,L}(\mathbb{R}^n),\ \|x_0 - x_\star\|_2 \le D,\ f(x_0) - f(x_\star) \le \delta,\ \nabla f(x_\star) = 0 \Big\},$$
and let $p_{L,D}(\delta) := \sup_{n \ge 1} p_{L,D}^{(n)}(\delta)$ denote the dimension-free Performance Estimation Problem (PEP) value. Let $S(h) := \sum_{i=0}^{t-1} h_i$ and $\operatorname{avg}(h) := S(h)/t$.

**Definition 1.1 (Straightforward Stepsize Pattern; Grimmer 2024, Section 2, p. 7).** A stepsize pattern $h \in \mathbb{R}^t$ is *straightforward* (in the dimension-free PEP sense; respectively, in fixed dimension $n \ge 1$) if there exists $\Delta \in (0, 1/2]$ such that for all $L, D > 0$,
$$p_{L,D}(\delta) \le \delta - \frac{S(h)}{L D^2} \delta^2 \qquad \forall \delta \in [0, L D^2 \Delta] \tag{1.1}$$
(respectively, with $p_{L,D}^{(n)}(\delta)$ in place of $p_{L,D}(\delta)$). Let $\mathcal{S}_t \subset \mathbb{R}^t$ denote the set of all dimension-free straightforward stepsize patterns of length $t$, let $\mathcal{S}_t^{(n)} \subset \mathbb{R}^t$ denote the corresponding set in fixed dimension $n \ge 1$ (so $\mathcal{S}_t \subseteq \mathcal{S}_t^{(n)}$ for all $n \ge 1$), let $\mathcal{S}_t^+ := \mathcal{S}_t \cap \mathbb{R}_{>0}^t$ denote the positive-orthant subset, and let $\overline{\mathcal{S}_t} \subset \mathbb{R}^t$ (resp. $\overline{\mathcal{S}_t^{(n)}}$) denote the closure in $\mathbb{R}^t$.

By Grimmer's Theorem 2.1 (p. 8), every $h \in \mathcal{S}_t$ with $S(h) > 0$ guarantees that cyclic gradient descent satisfies $f(x_T) - f(x_\star) \le \frac{L D^2}{\operatorname{avg}(h)\, T} + O(1/T^2)$ for all $T = s t$, so maximizing $S(h) = \sum_{i=0}^{t-1} h_i$ over $\mathcal{S}_t$ determines the optimal cyclic rate among straightforward patterns of length $t$.

### Relationship to Prior Work

In Section 3.3 (pp. 13–14), Grimmer proved analytically that $(3 - \eta, 3/2) \in \mathcal{S}_2^+$ for all $\eta \in (0, 3)$ (Theorem 3.2), provided an exact single-instance certificate (explicit exact multiplier tables) for the length-3 pattern $(1.5, 4.9, 1.5) \in \mathcal{S}_3^+$ with $\Delta = 10^{-4}$ (Theorem 3.3), and conjectured that $(3 - \eta, 3/2)$ and $(3/2, 5 - \eta, 3/2)$ are the longest straightforward patterns of lengths two and three, respectively.

Subsequently, Grimmer, Shu, and Wang (*"Accelerated Gradient Descent via Long Steps"*, `arXiv:2309.09961v2`, and the published follow-up *"Accelerated Objective Gap and Gradient Norm Convergence for Gradient Descent via Long Steps"*, *INFORMS Journal on Optimization*, 2025, DOI `10.1287/ijoo.2024.0057`, `arXiv:2403.14045v4`) resolved Grimmer's asymptotic Conjecture 1.1 and established important partial results for $t = 3$ in `arXiv:2309.09961v2`:
- Lemma 3.1 of `2309.09961v2` proved straightforwardness of the uniformly scaled family $(1 - \eta)(3/2, 5, 3/2)$ for $\eta \in (0, 1)$, approaching the same endpoint $(3/2, 5, 3/2)$;
- Theorem 3.4 of `2309.09961v2` proved the sharp upper bound $h_0 + h_1 + h_2 < 8$ over *symmetric* length-3 patterns ($h_0 = h_2$);
- Propositions 3.4 and 3.6 of `2309.09961v2` gave the quadratic product obstruction and antecedents of the $1$-dimensional half-Huber bounds $P_4$–$P_6$ (with $P_6$ arising from the cyclic pair $(2, 0)$).

What remained open—and is established here—are the three complete, unrestricted results closing Grimmer's Section 3.3 Conjecture:
1. Exact characterization of $\mathcal{S}_2^+$ together with the global real-domain optimality bound $\sup_{\mathcal{S}_2}(h_0 + h_1) = 9/2$ and exact uniqueness of both boundary maximizers $(3, 3/2)$ and $(3/2, 3)$ over all of $\overline{\mathcal{S}_2} \subset \mathbb{R}^2$.
2. An exact, closed-form, entrywise-nonnegative analytical certificate for the *middle-step-only* family $(3/2, 5 - \eta, 3/2)$ for all $\eta \in (0, 5)$ directly as posed in Grimmer's Section 3.3 Conjecture.
3. The unrestricted length-3 global upper bound $h_0 + h_1 + h_2 < 8$ and uniqueness of the closure maximizer $(3/2, 5, 3/2)$ over Grimmer's full real domain $\mathcal{S}_3 \subset \mathbb{R}^3$ (removing both the symmetry restriction $h_0 = h_2$ of `2309.09961v2` Theorem 3.4 and any positivity assumption on coordinates).

### Summary of Theorems

- **Master Reduction Theorem (Theorem 2.2, arbitrary $t \ge 1$, real domain $h \in \mathbb{R}^t$ with $S(h) > 0$).** If $h \in \mathbb{R}^t$ has $S(h) > 0$ and admits a nonnegative dual flow $\lambda$ on $\{0, \dots, t\}^2$ with $\sum_{i,j} \lambda_{i,j}(e_j - e_i) = e_t - e_0$, $M_h(\lambda) \succ 0$, and $c := 2 M_h(\lambda)\mathbf{1} \ge 0$ entrywise, then setting $\gamma_{\star, 0} = c_0$ and $\gamma_{\star, k} = \gamma_{k, 0} = c_k$ ($1 \le k \le t$) yields an entrywise-nonnegative certificate $(\lambda, \gamma) \in S_{h, 0, \Delta}$ with an explicit positive real threshold $\Delta \in (0, 1/2]$ (rational whenever $h$ and $\lambda$ are rational), proving $h \in \mathcal{S}_t$.
- **Theorem 1 (Exact Positive-Orthant Characterization & Full Real-Domain Optimality for $t = 2$, Section 3).** Define the open semialgebraic region
  $$\mathcal{R}_2 := \Big\{ (h_0, h_1) \in \mathbb{R}_{>0}^2 : (h_0 - 1)^2 < 2 h_1 + 1,\ (h_1 - 1)^2 < 2 h_0 + 1,\ |(1 - h_0)(1 - h_1)| < 1 \Big\}.$$
  Then:
  - (a) $\mathcal{S}_2^+ = \mathcal{S}_2^{(n)} \cap \mathbb{R}_{>0}^2 = \mathcal{R}_2$ for every fixed dimension $n \ge 1$ (and hence in the dimension-free setting). In contrast, $\mathcal{S}_2 \subset \mathbb{R}^2$ strictly contains $\mathcal{S}_2^+$: for example, $h = (-1/4, 1) \in \mathcal{S}_2 \setminus \mathcal{S}_2^+$.
  - (b) Over Grimmer's full real domain $\mathcal{S}_2 \subset \mathbb{R}^2$ (and likewise over $\mathcal{S}_2^{(n)}$ for every fixed $n \ge 1$),
    $$\sup_{(h_0, h_1) \in \mathcal{S}_2} (h_0 + h_1) = \frac{9}{2},$$
    with exact unique boundary maximizers $(3, 3/2)$ and $(3/2, 3)$ on $\overline{\mathcal{S}_2}$ (and $\overline{\mathcal{S}_2^{(n)}}$). In particular, both $(3 - \eta, 3/2)$ and its time-reversal $(3/2, 3 - \eta)$ belong to $\mathcal{S}_2^+$ for all $\eta \in (0, 3)$ and approach the global supremum $9/2$ as $\eta \to 0^+$.
- **Theorem 2 (Exact Analytical Certificate for $(3/2, 5 - \eta, 3/2)$ for All $\eta \in (0, 5)$, Section 4).** For every $\eta \in (0, 5)$, the pattern $h(\eta) = (3/2, 5 - \eta, 3/2)$ belongs to $\mathcal{S}_3^+$, certified by an explicit linear-in-$\eta$, entrywise-nonnegative pair $(\lambda(\eta), \gamma(\eta)) \in S_{h(\eta), 0, \Delta(\eta)}$ with $\Delta(\eta) = \eta / 2^{18} \in (0, 1/2]$. Consequently, cycling $h(\eta)$ achieves $f(x_T) - f(x_\star) \le \frac{L D^2}{\frac{8-\eta}{3} T} + O(1/T^2)$ for every $\eta \in (0, 5)$, approaching $\frac{L D^2}{(8/3) T}$ as $\eta \to 0^+$.
- **Theorem 3 (Full Real-Domain Length-3 Upper Bound & Unique Closure Maximizer, Section 5).** Over Grimmer's full real domain $\mathcal{S}_3 \subset \mathbb{R}^3$—and more generally over $\mathcal{S}_3^{(n)}$ for every fixed dimension $n \ge 2$—every straightforward pattern $h = (h_0, h_1, h_2)$ satisfies strictly
  $$h_0 + h_1 + h_2 < 8.$$
  Combined with Theorem 2, $\sup_{h \in \mathcal{S}_3} (h_0 + h_1 + h_2) = \sup_{h \in \mathcal{S}_3^{(n)}} (h_0 + h_1 + h_2) = 8$ for every $n \ge 2$, and $(3/2, 5, 3/2)$ is the unique maximizer of $h_0 + h_1 + h_2$ on $\overline{\mathcal{S}_3}$ (and on $\overline{\mathcal{S}_3^{(n)}}$ for every $n \ge 2$).

**Remark 1.2 (Role of the $2$-Dimensional Witnesses $P_8, P_9$).** Theorem 1 uses only $1$-dimensional witnesses (so it holds for every fixed $n \ge 1$). In contrast, Theorem 3 combines seven explicit $1$-dimensional $C^1$ convex $1$-smooth witnesses ($P_1$–$P_7$), a $1$-dimensional signed/zero-coordinate Huber witness ($\phi_{1, b}$), and two explicit $5$-point $2$-dimensional witnesses ($P_8$ and $P_9$, via Taylor–Hendrickx–Glineur, Math. Prog. 2017, Theorem 4). The $2$-dimensional witnesses strictly strengthen the seven displayed $1$-dimensional bounds $P_1$–$P_7$: for instance, the asymmetric pattern $h = (8/5, 5, 141/100)$ (with sum $801/100 > 8$) satisfies all seven bounds $P_1$–$P_7$ strictly, yet our explicit $2$-dimensional witness $P_8$ achieves $f(x_3) = f(x_0) > f(x_\star)$ in $\mathbb{R}^2$ (and similarly $P_9$ refutes $h = (141/100, 5, 8/5)$). Because our proofs of Lemmas 5.1 and 5.2 are self-contained $5$-point $2$-dimensional constructions, we establish $P_8$ and $P_9$ independently without assuming time-reversal symmetry of $\mathcal{S}_3$.

---

## 2. Preliminaries: Scale-Invariant Rescaling and Master Reduction Theorem

By rescaling $x \mapsto D x$ and $f(\cdot) \mapsto (L D^2)^{-1} f(D \cdot)$, condition (1.1) for all $L, D > 0$ is equivalent to the normalized condition at $L = 1, D = 1$:
$$p_{1,1}(\delta) \le \delta - S(h)\, \delta^2 \qquad \forall \delta \in [0, \Delta] \tag{2.1}$$
(and analogously for $p_{1,1}^{(n)}(\delta)$ in fixed dimension $n$).

### Lemma 2.1 (Scale-Invariant Strict Descent Necessary Condition for $h \in \mathbb{R}^t$ with $S(h) > 0$)
Let $t \ge 1$, $n \ge 1$, and $h \in \mathcal{S}_t^{(n)} \subset \mathbb{R}^t$ with $S(h) > 0$. Then for every $f \in \mathcal{F}_{0,1}(\mathbb{R}^n)$ with $f(x_\star) = 0$, $\nabla f(x_\star) = 0$, and every $x_0 \in \mathbb{R}^n$ with $f(x_0) > 0$, one cycle of gradient descent with stepsizes $h$ satisfies strictly
$$f(x_t) < f(x_0).$$
Moreover, if $h \in \overline{\mathcal{S}_t^{(n)}}$ has $S(h) > 0$, then no $f \in \mathcal{F}_{0,1}(\mathbb{R}^n)$ with $f(x_\star) = 0, \nabla f(x_\star) = 0$ can satisfy $f(x_t) > f(x_0) > 0$ at $h$.

*Proof.* Translate so $x_\star = 0$ and suppose $h \in \mathcal{S}_t^{(n)}$ has $S(h) > 0$, while $f \in \mathcal{F}_{0,1}(\mathbb{R}^n)$ satisfies $f(0) = 0$, $\nabla f(0) = 0$, $f(x_0) > 0$, and $f(x_t) \ge f(x_0)$. For any $\alpha > 0$, define
$$f_\alpha(x) := \alpha^2 f(x / \alpha), \qquad x_{0,\alpha} := \alpha x_0.$$
Then $\nabla f_\alpha(x) = \alpha \nabla f(x / \alpha)$ has Lipschitz constant $1$, so $f_\alpha \in \mathcal{F}_{0,1}(\mathbb{R}^n)$ with $f_\alpha(0) = 0$ and $\nabla f_\alpha(0) = 0$. By induction on $k = 0, \dots, t$ (valid for arbitrary real stepsizes $h_k \in \mathbb{R}$), the iterates on $f_\alpha$ from $x_{0,\alpha}$ are $x_{k,\alpha} = \alpha x_k$, giving $f_\alpha(x_{0,\alpha}) = \alpha^2 f(x_0)$ and $f_\alpha(x_{t,\alpha}) = \alpha^2 f(x_t) \ge \alpha^2 f(x_0)$.

Choose $\alpha > 0$ small enough that $\|x_{0,\alpha}\|_2 = \alpha \|x_0\|_2 \le 1$ and $\delta := \alpha^2 f(x_0) \in (0, \Delta]$, where $\Delta \in (0, 1/2]$ is the straightforwardness parameter of $h$. Then $(f_\alpha, x_{0,\alpha}, 0)$ is feasible for $p_{1,1}^{(n)}(\delta)$, whence
$$p_{1,1}^{(n)}(\delta) \ge f_\alpha(x_{t,\alpha}) \ge \alpha^2 f(x_0) = \delta > \delta - S(h)\, \delta^2,$$
since $S(h) > 0$ and $\delta > 0$, contradicting (2.1).

For the closure statement, if $h \in \overline{\mathcal{S}_t^{(n)}}$ satisfies $S(h) > 0$ and some fixed $f \in \mathcal{F}_{0,1}(\mathbb{R}^n)$ achieves $f(x_t(h)) > f(x_0) > 0$, then since $f$ and $\nabla f$ are continuous, the map $h' \mapsto f(x_t(h'))$ is continuous on $\mathbb{R}^t$. Hence $S(h') > 0$ and $f(x_t(h')) > f(x_0) > 0$ persist on an open neighborhood of $h$, which must contain some $h' \in \mathcal{S}_t^{(n)}$, contradicting the first part. $\square$

**Corollary 2.1a (Weak Quadratic Product Obstruction).** Applying Lemma 2.1 to the $1$-dimensional quadratic $f_\mu(x) = \frac{\mu}{2} x^2 \in \mathcal{F}_{0,1}(\mathbb{R})$ ($\mu \in (0, 1]$) from $x_0 = 1$ gives $x_t = \prod_{k=0}^{t-1}(1 - \mu h_k)$ and $f_\mu(x_t) = \frac{\mu}{2} \prod_{k=0}^{t-1}(1 - \mu h_k)^2$. Thus every $h \in \mathcal{S}_t^{(n)}$ with $S(h) > 0$ satisfies $\big|\prod_{k=0}^{t-1}(1 - \mu h_k)\big| < 1$ for all $\mu \in (0, 1]$, and every $h \in \overline{\mathcal{S}_t^{(n)}}$ with $S(h) > 0$ satisfies
$$\left|\prod_{k=0}^{t-1} (1 - \mu h_k)\right| \le 1 \qquad \forall \mu \in [0, 1]. \tag{2.2}$$

### PEP Notation and Grimmer's Certificate Set $S_{h, 0, \Delta}$

Index the points $I_t^\star := \{\star, 0, 1, \dots, t\}$. For any $f \in \mathcal{F}_{0,1}(\mathbb{R}^n)$, write $f_i := f(x_i)$, $g_i := \nabla f(x_i)$ (with $g_\star = 0$), and $x_k - x_\star = (x_0 - x_\star) - \sum_{r=0}^{k-1} h_r g_r$ for $k = 0, \dots, t$. Collect the basis vectors in $V := [x_0 - x_\star,\, g_0,\, g_1,\, \dots,\, g_t] \in \mathbb{R}^{n \times (t+2)}$ and let $G := V^T V \in \mathbb{S}_+^{t+2}$ be the Gram matrix. For each ordered pair $(i, j) \in I_t^\star \times I_t^\star$ with $i \neq j$, convexity and $1$-smoothness yield the exact cocoercivity inequality (Taylor–Hendrickx–Glineur 2017, Theorem 4)
$$f_j - f_i + \langle g_j, x_i - x_j \rangle + \frac{1}{2} \|g_i - g_j\|_2^2 \le 0. \tag{2.3}$$
Writing the quadratic form as $\langle g_j, x_i - x_j \rangle + \frac{1}{2}\|g_i - g_j\|_2^2 = \operatorname{tr}(Q_{i,j}(h)\, G)$ for a unique symmetric matrix $Q_{i,j}(h) \in \mathbb{S}^{t+2}$, and letting $a_{i,j} := e_j - e_i \in \mathbb{R}^{t+2}$ represent the linear functional $f_j - f_i$, any multiplier table $\mu = (\mu_{i,j})_{i \neq j}$ defines
$$Q(\mu) := \sum_{i \neq j} \mu_{i,j} Q_{i,j}(h) =: \begin{bmatrix} 0 & m_h(\mu)^T \\ m_h(\mu) & M_h(\mu) \end{bmatrix},$$
where $m_h(\mu) \in \mathbb{R}^{t+1}$ and $M_h(\mu) \in \mathbb{S}^{t+1}$ are linear in $\mu$.

By Grimmer (2024, Theorem 3.1, p. 12), $h \in \mathbb{R}^t$ with $S(h) > 0$ belongs to $\mathcal{S}_t$ whenever there exist $\Delta \in (0, \min(1/2, 1/(2S(h)))]$ and $(\lambda, \gamma) \in S_{h, 0, \Delta}$, meaning:
1. $\sum_{i \neq j} \lambda_{i,j} a_{i,j} = a_{\star, t} - a_{\star, 0} = e_t - e_0$,
2. $\sum_{i \neq j} \gamma_{i,j} a_{i,j} = 2 S(h)\, a_{\star, 0} = 2 S(h)(e_0 - e_\star)$,
3. $m_h(\lambda) = 0$,
4. $\lambda \ge 0$ and $\lambda + \Delta \gamma \ge 0$ entrywise,
5. $Z_0 := \begin{bmatrix} S(h) & m_h(\gamma)^T \\ m_h(\gamma) & M_h(\lambda) \end{bmatrix} \succeq 0$ and $Z(\Delta) := \begin{bmatrix} S(h) & m_h(\gamma)^T \\ m_h(\gamma) & M_h(\lambda) + \Delta M_h(\gamma) \end{bmatrix} \succeq 0$.

Indeed, for every $\delta \in (0, \Delta]$, setting $\lambda(\delta) := \lambda + \delta \gamma \ge 0$ yields $Z(\delta) = (1 - \delta/\Delta) Z_0 + (\delta/\Delta) Z(\Delta) \succeq 0$; conjugating by $\operatorname{diag}(\delta, I_{t+1})$ gives $S(h)\delta^2 \|x_0 - x_\star\|_2^2 + \operatorname{tr}(Q(\lambda + \delta \gamma) G) \ge 0$, while (2.3) summed against $\lambda + \delta \gamma \ge 0$ yields $(f_t - f_0) + 2 S(h)\delta(f_0 - f_\star) + \operatorname{tr}(Q(\lambda + \delta \gamma) G) \le 0$. Combining these with $f_0 - f_\star \le \delta$, $\|x_0 - x_\star\|_2 \le 1$, and $w(\delta) := 1 - 2 S(h)\delta \ge 0$ (which holds for all $\delta \in [0, \Delta]$ since $\Delta \le \frac{1}{2 S(h)}$) yields $f_t - f_\star \le \delta - S(h)\delta^2$.

### Theorem 2.2 (Master Reduction Theorem for General Length $t \ge 1$)
Let $h = (h_0, \dots, h_{t-1}) \in \mathbb{R}^t$ satisfy $S := S(h) = \sum_{r=0}^{t-1} h_r > 0$. Suppose $\lambda \ge 0$ is supported on $\{0, \dots, t\}^2$ (i.e., $\lambda_{\star, k} = \lambda_{k, \star} = 0$ for all $k$) and satisfies flow conservation $\sum_{i \neq j} \lambda_{i,j} (e_j - e_i) = e_t - e_0$. Then:

1. **(Exact Row-Sum Identities)** $m_h(\lambda) = 0$ and $\mathbf{1}^T M_h(\lambda) \mathbf{1} = S$, where $\mathbf{1} = (1, \dots, 1)^T \in \mathbb{R}^{t+1}$.
2. **(Canonical Nonnegative Lift)** Define $c := 2 M_h(\lambda)\mathbf{1} \in \mathbb{R}^{t+1}$. If $c \ge 0$ entrywise, define the multiplier table $\gamma \ge 0$ supported on $\{(\star, 0)\} \cup \{(\star, k), (k, 0) : 1 \le k \le t\}$ by
   $$\gamma_{\star, 0} := c_0, \qquad \gamma_{\star, k} := c_k \quad\text{and}\quad \gamma_{k, 0} := c_k \quad (k = 1, \dots, t),$$
   and all other entries $0$. Then:
   - $\sum_{i \neq j} \gamma_{i,j} a_{i,j} = 2 S\, a_{\star, 0}$,
   - $m_h(\gamma) = -M_h(\lambda)\mathbf{1}$,
   - $\mathbf{1}^T M_h(\gamma) \mathbf{1} = S$,
   - $Z_0 = \begin{bmatrix} S & m_h(\gamma)^T \\ m_h(\gamma) & M_h(\lambda) \end{bmatrix} = \begin{bmatrix} \mathbf{1}^T \\ -I_{t+1} \end{bmatrix} M_h(\lambda) \begin{bmatrix} \mathbf{1} & -I_{t+1} \end{bmatrix}$.
3. **(Explicit Positive Threshold)** If moreover $M_h(\lambda) \succ 0$ and $c = 2 M_h(\lambda)\mathbf{1} \ge 0$, let $B := M_h(\gamma) - \frac{1}{S} (M_h(\gamma)\mathbf{1})(M_h(\gamma)\mathbf{1})^T \in \mathbb{S}^{t+1}$ and set
   $$\Delta := \min\!\left(\frac{1}{2},\ \frac{1}{2S},\ \frac{1}{\operatorname{tr}\!\big(M_h(\lambda)^{-1}\big)\,\big(1 + \operatorname{tr}(B^2)\big)}\right) \in \left(0, \frac{1}{2}\right]. \tag{2.4}$$
   Then $\Delta$ is an explicit positive real threshold (which is rational whenever $h$ and $\lambda$ are rational, and any positive rational $\Delta' \in (0, \Delta]$ satisfies the same conclusion for general real $h, \lambda$), and $(\lambda, \gamma) \in S_{h, 0, \Delta}$ (with $\lambda \ge 0$, $\gamma \ge 0$, $Z_0 \succeq 0$, and $Z(\delta) \succ 0$ for all $\delta \in (0, \Delta]$). In particular, $h \in \mathcal{S}_t$.

*Proof.*
**(1)** For every pair $(i, j) \in \{0, \dots, t\}^2$, the difference $x_i - x_j = -\sum_{r=0}^{i-1} h_r g_r + \sum_{r=0}^{j-1} h_r g_r$ does not involve $x_0 - x_\star$, so $m_h(\lambda) = 0$. Evaluating $g^T M_h(\lambda) g$ at $g_0 = \dots = g_t = 1$ (so $x_k = -\sum_{r=0}^{k-1} h_r$ with $x_0 = 0$) gives $g_j(x_i - x_j) + \frac{1}{2}(g_i - g_j)^2 = -(x_j - x_i)$ for every $(i, j)$, whence flow conservation applied to $(x_0, \dots, x_t)$ yields
$$\mathbf{1}^T M_h(\lambda)\mathbf{1} = -\sum_{i \neq j} \lambda_{i,j}(x_j - x_i) = -(x_t - x_0) = \sum_{r=0}^{t-1} h_r = S.$$

**(2)** Since $\sum_{k=0}^t c_k = 2 \mathbf{1}^T M_h(\lambda)\mathbf{1} = 2 S$,
$$\sum_{i \neq j} \gamma_{i,j} a_{i,j} = c_0 (e_0 - e_\star) + \sum_{k=1}^t c_k \big((e_k - e_\star) + (e_0 - e_k)\big) = 2 S\, a_{\star, 0}.$$
Because $x_0 - x_\star$ appears in $Q(\gamma)$ exclusively through the pairs $(\star, k)$ ($0 \le k \le t$) with symmetric coefficient $-1/2$ on $\langle x_0 - x_\star, g_k \rangle$, we obtain $(m_h(\gamma))_k = -\frac{1}{2} c_k = -(M_h(\lambda)\mathbf{1})_k$. Setting $x_0 - x_\star = 0$ and $g_0 = \dots = g_t = 1$, the pair $(\star, k)$ contributes $\sum_{r=0}^{k-1} h_r + \frac{1}{2}$ while $(k, 0)$ ($k \ge 1$) contributes $-\sum_{r=0}^{k-1} h_r$; the step sums cancel term-by-term, giving $\mathbf{1}^T M_h(\gamma)\mathbf{1} = \frac{1}{2} \sum_{k=0}^t c_k = S$. The block factorization of $Z_0$ is immediate.

**(3)** Assume $M_h(\lambda) \succ 0$ and $c \ge 0$. Then $Z_0 \succeq 0$ by (2). Let $T := \begin{bmatrix} 1 & 0 \\ \mathbf{1} & I_{t+1} \end{bmatrix}$ ($\det T = 1$). Using $\mathbf{1}^T M_h(\lambda)\mathbf{1} = S$, $m_h(\gamma) = -M_h(\lambda)\mathbf{1}$, and $\mathbf{1}^T M_h(\gamma)\mathbf{1} = S$,
$$T^T Z(\delta) T = \begin{bmatrix} \delta S & \delta (M_h(\gamma)\mathbf{1})^T \\ \delta M_h(\gamma)\mathbf{1} & M_h(\lambda) + \delta M_h(\gamma) \end{bmatrix}.$$
Because $\delta S > 0$, the Schur complement shows $Z(\delta) \succ 0 \iff M_h(\lambda) + \delta B \succ 0$. Since $M_h(\lambda) \succ 0$, $\lambda_{\min}(M_h(\lambda)) = (\lambda_{\max}(M_h(\lambda)^{-1}))^{-1} \ge (\operatorname{tr}(M_h(\lambda)^{-1}))^{-1} > 0$. By AM–GM, $\|B\|_2 \le \|B\|_F = \sqrt{\operatorname{tr}(B^2)} \le \frac{1}{2}(1 + \operatorname{tr}(B^2))$. Hence for every $\delta \in (0, \Delta]$ with $\Delta$ given by (2.4),
$$\delta \|B\|_2 \le \frac{\Delta}{2}(1 + \operatorname{tr}(B^2)) \le \frac{1}{2 \operatorname{tr}(M_h(\lambda)^{-1})} \le \frac{1}{2} \lambda_{\min}(M_h(\lambda)),$$
so $M_h(\lambda) + \delta B \succeq \frac{1}{2} M_h(\lambda) \succ 0$. Thus $Z(\delta) \succ 0$ for all $\delta \in (0, \Delta]$, proving $(\lambda, \gamma) \in S_{h, 0, \Delta}$ and $h \in \mathcal{S}_t$. $\square$

---

## 3. Exact Positive-Orthant Characterization and Full Real-Domain Optimality for Length $t = 2$ (Theorem 1)

Write $u := h_0 - 1$ and $v := h_1 - 1$. Recall
$$\mathcal{R}_2 := \Big\{ (h_0, h_1) \in \mathbb{R}_{>0}^2 : u^2 < 2 h_1 + 1,\ v^2 < 2 h_0 + 1,\ |u v| < 1 \Big\}.$$

### 3.1 Necessity in the Positive Orthant: $\mathcal{S}_2^{(1)} \cap \mathbb{R}_{>0}^2 \subseteq \mathcal{R}_2$

For any $a, b > 0$, define the $1$-dimensional two-sided asymmetric Huber function
$$\phi_{a,b}(x) := \begin{cases} a x - \tfrac{1}{2} a^2 & x \ge a, \\ \tfrac{1}{2} x^2 & -b \le x \le a, \\ -b x - \tfrac{1}{2} b^2 & x \le -b. \end{cases} \tag{3.1}$$
Its derivative $\phi'_{a,b}(x) = \operatorname{clip}(x, -b, a)$ is continuous, nondecreasing, and $1$-Lipschitz on $\mathbb{R}$, with $\phi_{a,b}(0) = 0$ and $\phi'_{a,b}(0) = 0$; hence $\phi_{a,b} \in \mathcal{F}_{0,1}(\mathbb{R})$.

Suppose $(h_0, h_1) \in \mathcal{S}_2^{(1)} \cap \mathbb{R}_{>0}^2$ (so $u, v > -1$ and $S = h_0 + h_1 > 0$). By Lemma 2.1, every $f \in \mathcal{F}_{0,1}(\mathbb{R})$ with $f(0) = f'(0) = 0$ and $f(x_0) > 0$ satisfies $f(x_2) < f(x_0)$.

1. **Quadratic witness ($|u v| < 1$).** Corollary 2.1a at $\mu = 1$ gives $|(1 - h_0)(1 - h_1)| = |u v| < 1$.

2. **Forward asymmetric Huber witness ($u^2 < 2 h_1 + 1$).** Trivial if $u \le 0$ (since $u^2 < 1 < 2 h_1 + 1$). Assume $u > 0$ and suppose $u^2 \ge 2 h_1 + 1$. Set $a := 1$, $b := \frac{u}{2 h_1 + 1} > 0$, $f := \phi_{1, b}$, and $x_0 := 1$. Then $f(x_0) = \frac{1}{2} > 0$, $g_0 = 1$, $x_1 = -u$ satisfies $-b - x_1 = \frac{2 h_1 u}{2 h_1 + 1} > 0 \implies g_1 = -b$, and $x_2 = -u + h_1 b$ satisfies $-b - x_2 = \frac{h_1 u}{2 h_1 + 1} > 0$. Evaluating $\phi_{1,b}(x_2) = -b x_2 - \frac{1}{2} b^2$ yields
   $$f(x_2) - f(x_0) = b u - \left(h_1 + \frac{1}{2}\right) b^2 - \frac{1}{2} = \frac{u^2 - (2 h_1 + 1)}{2(2 h_1 + 1)} \ge 0,$$
   contradicting Lemma 2.1. Thus $u^2 < 2 h_1 + 1$.

3. **Backward asymmetric Huber witness ($v^2 < 2 h_0 + 1$).** Trivial if $v \le 0$. Assume $v > 0$ and suppose $v^2 \ge 2 h_0 + 1$. Set $a := \frac{v}{2 h_0 + 1} > 0$, $b := 1$, $f := \phi_{a, 1}$, and $x_0 := a(1 + h_0) > a$. Then $g_0 = a$, $f(x_0) = a^2(h_0 + \frac{1}{2}) > 0$, $x_1 = a \implies g_1 = a$, and $x_2 = -a v$ satisfies $-1 - x_2 = \frac{v^2 - (2 h_0 + 1)}{2 h_0 + 1} \ge 0$. Evaluating $\phi_{a,1}(x_2) = a v - \frac{1}{2}$ yields
   $$f(x_2) - f(x_0) = \frac{v^2 - (2 h_0 + 1)}{2(2 h_0 + 1)} \ge 0,$$
   contradicting Lemma 2.1. Thus $v^2 < 2 h_0 + 1$.

Hence $\mathcal{S}_2^+ \subseteq \mathcal{S}_2^{(n)} \cap \mathbb{R}_{>0}^2 \subseteq \mathcal{S}_2^{(1)} \cap \mathbb{R}_{>0}^2 \subseteq \mathcal{R}_2$.

### 3.2 Sufficiency: $\mathcal{R}_2 \subseteq \mathcal{S}_2^+$ (and Signed Example $(-1/4, 1) \in \mathcal{S}_2 \setminus \mathcal{S}_2^+$)

Consider the $2$-parameter nonnegative dual flow $\lambda(\theta, s)$ on $\{0, 1, 2\}^2$ given by
$$\lambda_{0,1} = \theta + s, \qquad \lambda_{1,0} = s, \qquad \lambda_{1,2} = \theta, \qquad \lambda_{0,2} = 1 - \theta,$$
with all other entries $0$, where $\theta \in [0, 1]$ and $s \ge 0$. Flow conservation holds identically, and direct calculation gives
$$c := 2 M_h(\lambda)\mathbf{1} = \begin{pmatrix} h_0(1 - s) \\ h_0(s + \theta) + h_1 \\ h_0(1 - \theta) + h_1 \end{pmatrix}.$$
Let $d_1, d_2, d_3$ denote the three leading principal minors of $2 M_h(\lambda)$. By Theorem 2.2(3), for any $(h_0, h_1) \in \mathbb{R}^2$ with $h_0 + h_1 > 0$, exhibiting $\theta \in [0, 1]$, $s \ge 0$ with $c \ge 0$ and $d_1, d_2, d_3 > 0$ proves $(h_0, h_1) \in \mathcal{S}_2$.

**Signed example outside $\mathbb{R}_{>0}^2$.** At $h = (-1/4, 1)$ ($S = 3/4 > 0$), setting $(\theta, s) = (1, 1)$ gives $\lambda_{0,1} = 2$, $\lambda_{1,0} = \lambda_{1,2} = 1$, $c = (0, 1/2, 1)^T \ge 0$, and $d_1 = 7/2$, $d_2 = 7/4$, $d_3 = 7/4$ (all strictly positive). Theorem 2.2(3) certifies $(-1/4, 1) \in \mathcal{S}_2 \setminus \mathcal{S}_2^+$.

Now let $(h_0, h_1) \in \mathcal{R}_2$ (so $h_0, h_1 > 0$, $u^2 < 2 h_1 + 1 = 2v + 3$, $v^2 < 2 h_0 + 1 = 2u + 3$, and $u^2 v^2 < 1$). We partition $\mathcal{R}_2$ into four exhaustive cases, verifying $c \ge 0$ and $d_1, d_2, d_3 > 0$ in each:

- **Case 1: $0 < h_0 \le 1$ ($-1 < u \le 0$).** Set $\theta = 1$, $s = 1$. Then $c = (0,\, 2 h_0 + h_1,\, h_1)^T \ge 0$ and
  $$d_1 = 3 - 2 h_0 \ge 1 > 0, \qquad d_2 = (3 - 2 h_0)(2 h_0 + 1) > 0, \qquad d_3 = (3 - 2 h_0)(2 h_0 + 1 - v^2) > 0.$$

- **Case 2a: $1 < h_0 \le 2$ ($0 < u \le 1$) and $u v^2 - u^2 - u + 1 \le 0$.** Set $\theta = 1$, $s = 0$. Then $c = (h_0,\, h_0 + h_1,\, h_1)^T > 0$, $d_1 = 1 > 0$, $d_2 = 2 - u^2 \ge 1 > 0$, and $d_3 = 2 - u^2 - v^2 > 0$: if $u = 1$, then $u^2 v^2 < 1 \implies d_3 = 1 - v^2 > 0$; if $0 < u < 1$, then
  $$u\, d_3 = -(u v^2 - u^2 - u + 1) + (1 - u)(1 + u)^2 > 0.$$

- **Case 2b: $1 < h_0 \le 2$ ($0 < u \le 1$) and $u v^2 - u^2 - u + 1 > 0$.** Set $\theta = 1$ and $s := \frac{u v^2 - u^2 - u + 1}{(1 + u)^2}$. Then $s > 0$ and $1 - s = \frac{u(2 u + 3 - v^2)}{(1 + u)^2} > 0$, so $s \in (0, 1)$, hence $c_0 = h_0(1 - s) > 0$, $c_1 = h_0(s + 1) + h_1 > 0$, $c_2 = h_1 > 0$. The leading minors satisfy:
  $$d_1 = \frac{(1 - u^2 v^2) + u^2(2 u + 3 - v^2)}{(1 + u)^2} > 0, \qquad d_2 = \frac{2 u + 3 - u^2 v^4}{(1 + u)^2} > 0 \quad (\text{since } u^2 v^4 = (u^2 v^2) v^2 < 2 u + 3),$$
  $$d_3 = \frac{(1 - u^2 v^2)(2 u + 3 - v^2)}{(1 + u)^2} > 0.$$

- **Case 3: $h_0 > 2$ ($u > 1$).** Set $s = 0$ and $\theta := \frac{h_1(u^2 + 1) - u^2 + 1}{D}$, where $D := 2 h_1 u^2 - u^2 + 1$. Since $D = (2 h_1 + 1 - u^2) + 2 h_1(u^2 - 1) > 0$, $\text{num}(\theta) = (2 h_1 + 1 - u^2) + h_1(u^2 - 1) > 0$, and $D - \text{num}(\theta) = h_1(u^2 - 1) > 0$, we have $\theta \in (0, 1)$, so $c_0 = h_0 > 0$, $c_1 = h_0 \theta + h_1 > 0$, and $c_2 = h_0(1 - \theta) + h_1 > 0$. The leading minors satisfy:
  $$d_1 = 1 > 0, \qquad d_3 = \frac{(2 h_1 + 1 - u^2)(1 - u^2 v^2)}{D} > 0, \qquad d_2 = \frac{\text{num}(\theta)\,\big(2 + 3 u^2 v - u^4 v\big)}{D^2}.$$
  For $Q := 2 + 3 u^2 v - u^4 v$: if $v \ge 0$, then $Q = 2(1 - u^2 v^2) + u^2 v(2v + 3 - u^2) > 0$; if $-1 < v < 0$, then $u^2 < 2v + 3 < 3$ and $-u v < 1$ imply $-u^2 v < u$, whence $Q = 2 - (-u^2 v)(3 - u^2) > 2 - u(3 - u^2) = (u - 1)^2(u + 2) > 0$.

Thus $\mathcal{R}_2 \subseteq \mathcal{S}_2^+$, establishing $\mathcal{S}_2^+ = \mathcal{S}_2^{(n)} \cap \mathbb{R}_{>0}^2 = \mathcal{R}_2$ for every $n \ge 1$.

### 3.3 Full Real-Domain Global Optimality on $\mathcal{S}_2 \subset \mathbb{R}^2$ and $\overline{\mathcal{S}_2}$

Let $(h_0, h_1) \in \overline{\mathcal{S}_2^{(1)}} \subset \mathbb{R}^2$ (which contains $\overline{\mathcal{S}_2^{(n)}}$ and $\overline{\mathcal{S}_2}$ for every $n \ge 1$). We prove $h_0 + h_1 \le \frac{9}{2}$, with equality if and only if $(h_0, h_1) \in \{(3, 3/2), (3/2, 3)\}$.

- **Case A (Signed or zero coordinate: $\min(h_0, h_1) \le 0$).** If $h_0 + h_1 \le 0$, then $h_0 + h_1 < \frac{9}{2}$ trivially. Suppose $h_0 + h_1 > 0$ and let $a \le 0 < b$ denote the two steps. By Corollary 2.1a at $\mu = 1$, $|(1 - a)(1 - b)| \le 1$. Since $1 - a \ge 1$, if $b > 2$ then $|(1 - a)(1 - b)| = (1 - a)(b - 1) \ge b - 1 > 1$, contradiction. Hence $b \le 2$, so
  $$h_0 + h_1 = a + b \le 0 + 2 = 2 < \frac{9}{2}.$$

- **Case B (Positive orthant: $h_0 > 0, h_1 > 0$).** Here $(h_0, h_1) \in \overline{\mathcal{R}_2}$, so $u, v \ge -1$, $u^2 \le 2v + 3$, $v^2 \le 2u + 3$, and $|u v| \le 1$. By symmetry, assume $u \ge v \ge -1$:
  1. If $v \le 0$: $u^2 \le 2v + 3 \le 3 \implies u + v \le \sqrt{3} < \frac{5}{2}$.
  2. If $0 < v \le \frac{1}{2}$: then $\frac{5}{2} - v \ge 2 > 0$ and $\big(\frac{5}{2} - v\big)^2 - (2v + 3) = \frac{(1 - 2v)(13 - 2v)}{4} \ge 0$, so $u \le \sqrt{2v + 3} \le \frac{5}{2} - v$, i.e., $u + v \le \frac{5}{2}$, with equality iff $(u, v) = (2, 1/2)$.
  3. If $v > \frac{1}{2}$: since $u \ge v > \frac{1}{2}$, $|u v| \le 1$ gives $v \in (\frac{1}{2}, 1]$ and $u \le 1/v$, whence $\frac{5}{2} - (u + v) \ge \frac{5}{2} - (v + 1/v) = \frac{(2v - 1)(2 - v)}{2v} > 0$.

Since $(3, 3/2)$ and $(3/2, 3)$ violate $|u v| < 1$ and $u^2 < 2h_1 + 1$ (resp. $v^2 < 2h_0 + 1$), neither lies in $\mathcal{S}_2^{(1)}$; hence $h_0 + h_1 < \frac{9}{2}$ on $\mathcal{S}_2$ (and on $\mathcal{S}_2^{(n)}$ for all $n \ge 1$). Both rays $(3 - \eta, 3/2)$ and $(3/2, 3 - \eta)$ lie in $\mathcal{R}_2 = \mathcal{S}_2^+$ for all $\eta \in (0, 3)$ and approach the exact unique maximizers $(3, 3/2)$ and $(3/2, 3)$ on $\overline{\mathcal{S}_2}$. This completes the proof of Theorem 1. $\square$

---

## 4. Exact Analytical Certificate for $(3/2, 5 - \eta, 3/2)$ for All $\eta \in (0, 5)$ (Theorem 2)

Let $h(\eta) := \big(\frac{3}{2},\, 5 - \eta,\, \frac{3}{2}\big)$ for $\eta \in (0, 5)$, so $S := S(h(\eta)) = 8 - \eta \in (3, 8)$. Define the linear-in-$\eta$ dual flow $\lambda(\eta)$ on $\{0, 1, 2, 3\}^2$ by setting $s := 1 - \frac{\eta}{8} \in \big(\frac{3}{8}, 1\big)$ and
$$\lambda_{0,1} = 1 + s = 2 - \frac{\eta}{8}, \qquad \lambda_{1,0} = s = 1 - \frac{\eta}{8}, \qquad \lambda_{1,2} = \lambda_{1,3} = \lambda_{2,3} = \frac{1}{2},$$
with all other entries $0$. Every entry is strictly positive on $\eta \in (0, 5)$, and flow conservation holds identically:
$$(1 + s)(e_1 - e_0) + s(e_0 - e_1) + \frac{1}{2}(e_2 - e_1) + \frac{1}{2}(e_3 - e_1) + \frac{1}{2}(e_3 - e_2) = e_3 - e_0.$$
By Theorem 2.2(1), $m_h(\lambda) = 0$ and $\mathbf{1}^T M_h(\lambda)\mathbf{1} = 8 - \eta$. Explicit evaluation gives
$$M_h(\lambda) = \begin{bmatrix} \frac{\eta}{16} & \frac{\eta}{32} & 0 & 0 \\ \frac{\eta}{32} & 2 - \frac{\eta}{8} & 1 - \frac{\eta}{4} & 1 - \frac{\eta}{4} \\ 0 & 1 - \frac{\eta}{4} & \frac{1}{2} & \frac{1}{2} \\ 0 & 1 - \frac{\eta}{4} & \frac{1}{2} & \frac{1}{2} \end{bmatrix}, \qquad c := 2 M_h(\lambda)\mathbf{1} = \begin{pmatrix} \frac{3\eta}{16} \\ 8 - \frac{19\eta}{16} \\ \frac{8 - \eta}{2} \\ \frac{8 - \eta}{2} \end{pmatrix}.$$
For every $\eta \in (0, 5)$, all four entries of $c$ are strictly positive (since $128 - 19\eta > 33 > 0$ and $8 - \eta > 3 > 0$). Define $\gamma(\eta) \ge 0$ by the canonical lift of Theorem 2.2(2):
$$\gamma_{\star, 0} = c_0, \qquad \gamma_{\star, k} = \gamma_{k, 0} = c_k \quad (k = 1, 2, 3),$$
with all other entries $0$. Then $\sum_{i \neq j} \gamma_{i,j} a_{i,j} = 2(8 - \eta)\, a_{\star, 0}$, $m_h(\gamma) = -M_h(\lambda)\mathbf{1} = -\frac{1}{2} c$, and $\lambda + \Delta \gamma \ge 0$ for every $\Delta > 0$.

### Step 1: Exact Symbolic $L D L^T$ Factorization of $Z_0(\eta) \succeq 0$

Exact Gaussian elimination over $\mathbb{Q}(\eta)$ gives $Z_0(\eta) = L(\eta) \operatorname{diag}(d_0, d_1, d_2, 0, 0) L(\eta)^T$, where
$$d_0 = 8 - \eta, \qquad d_1 = \frac{\eta(512 - 73\eta)}{1024(8 - \eta)}, \qquad d_2 = \frac{2\eta(55 - 8\eta)}{512 - 73\eta},$$
and
$$L(\eta) = \begin{bmatrix}
1 & 0 & 0 & 0 & 0 \\
-\frac{3\eta}{32(8-\eta)} & 1 & 0 & 0 & 0 \\
-\frac{128 - 19\eta}{32(8-\eta)} & -\frac{128 - 25\eta}{512 - 73\eta} & 1 & 0 & 0 \\
-\frac{1}{4} & -\frac{24(8-\eta)}{512 - 73\eta} & -\frac{1}{2} & 1 & 0 \\
-\frac{1}{4} & -\frac{24(8-\eta)}{512 - 73\eta} & -\frac{1}{2} & 0 & 1
\end{bmatrix}.$$
For all $\eta \in (0, 5)$ we have $8 - \eta > 3$, $512 - 73\eta > 147$, and $55 - 8\eta > 15$, so $d_0, d_1, d_2 > 0$ and $Z_0(\eta) \succeq 0$ with exact rank $3$. Its $\eta$-independent $2$-dimensional nullspace is spanned by the columns of
$$V := \begin{bmatrix} \frac{1}{2} & \frac{1}{2} \\ \frac{1}{2} & \frac{1}{2} \\ \frac{1}{2} & \frac{1}{2} \\ 1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad Z_0(\eta) V = 0, \qquad V^T E_\gamma(\eta) V = \frac{8 - \eta}{16} \begin{bmatrix} 2 & 3 \\ 3 & 8 \end{bmatrix} \succ 0,$$
where $E_\gamma(\eta) := \begin{bmatrix} 0 & 0 \\ 0 & M_h(\gamma(\eta)) \end{bmatrix}$ and $\det(V^T E_\gamma(\eta) V) = \frac{7(8 - \eta)^2}{256} > 0$.

### Step 2: Explicit Linear Threshold $\Delta(\eta) = \frac{\eta}{2^{18}}$ and Exact Möbius–Bernstein Certificate

Explicit evaluation of $M_h(\gamma(\eta))$ yields
$$M_h(\gamma(\eta)) = \begin{bmatrix}
\frac{73\eta}{32} - 16 & -\frac{\eta^2}{2} + \frac{397\eta}{64} - 18 & \frac{\eta}{4} - 2 & 1 - \frac{\eta}{8} \\
-\frac{\eta^2}{2} + \frac{397\eta}{64} - 18 & 8 - \frac{19\eta}{16} & \frac{(8-\eta)(5-\eta)}{4} & \frac{(8-\eta)(5-\eta)}{4} \\
\frac{\eta}{4} - 2 & \frac{(8-\eta)(5-\eta)}{4} & 4 - \frac{\eta}{2} & 3 - \frac{3\eta}{8} \\
1 - \frac{\eta}{8} & \frac{(8-\eta)(5-\eta)}{4} & 3 - \frac{3\eta}{8} & 4 - \frac{\eta}{2}
\end{bmatrix}.$$
Set $\Delta(\eta) := \frac{\eta}{2^{18}}$. For every $\eta \in (0, 5)$, $0 < \Delta(\eta) < \frac{5}{262144} < \frac{1}{16} < \min\!\big(\frac{1}{2}, \frac{1}{2(8-\eta)}\big)$. Let $\Delta_1(\eta), \dots, \Delta_5(\eta)$ denote the five leading principal minors of $Z(\Delta(\eta)) = Z_0(\eta) + \Delta(\eta) E_\gamma(\eta)$. Expanding in $\mathbb{Q}[\eta]$, each minor factors as
$$\Delta_k(\eta) = \frac{\eta^{k-1}}{C_k}\, Q_k(\eta), \qquad k = 1, 2, 3, 4, 5,$$
where $C_k \in \mathbb{Z}_{>0}$ and $Q_k(\eta) \in \mathbb{Z}[\eta]$ has degree $d_k \in \{1, 2, 5, 6, 7\}$. Under the Möbius bijection $\eta = \frac{5t}{1 + t}$ mapping $t \in (0, \infty)$ onto $\eta \in (0, 5)$, define
$$P_k(t) := (1 + t)^{d_k} Q_k\!\left(\frac{5t}{1 + t}\right) \in \mathbb{Z}[t].$$
Exact integer-arithmetic expansion (verified symbolically in `verify.py`) confirms that **every coefficient of $P_k(t)$ for $k = 1, 2, 3, 4, 5$ is strictly positive** (minimum integer coefficients $3$, $1\,203\,783$, $8\,243\,638\,054\,005$, $6\,172\,032\,669\,183$, and $129\,511\,226\,813\,643$, respectively). Hence $P_k(t) > 0$ for all $t > 0$, so $\Delta_k(\eta) > 0$ for all $\eta \in (0, 5)$ and $k = 1, \dots, 5$. By Sylvester's criterion, $Z(\Delta(\eta)) \succ 0$ for every $\eta \in (0, 5)$.

Thus $(\lambda(\eta), \gamma(\eta)) \in S_{h(\eta), 0, \Delta(\eta)}$ for every $\eta \in (0, 5)$. By Grimmer's Theorems 3.1 and 2.1, $h(\eta) = (3/2, 5 - \eta, 3/2) \in \mathcal{S}_3^+$ for all $\eta \in (0, 5)$ and achieves $f(x_T) - f(x_\star) \le \frac{L D^2}{\frac{8-\eta}{3} T} + O(1/T^2)$. This proves Theorem 2. $\square$

---

## 5. Full Real-Domain Length-3 Upper Bound and Unique Closure Maximizer (Theorem 3)

Fix any dimension $n \ge 2$ (which covers both $\mathcal{S}_3^{(n)}$ and $\mathcal{S}_3 \subseteq \mathcal{S}_3^{(2)}$). For any $h = (h_0, h_1, h_2) \in \mathbb{R}^3$, write
$$u := h_0 - 1, \qquad v := h_1 - 1, \qquad w := h_2 - 1, \qquad S(h) = h_0 + h_1 + h_2 = u + v + w + 3.$$
We prove that every $h \in \overline{\mathcal{S}_3^{(n)}} \subset \mathbb{R}^3$ satisfies $h_0 + h_1 + h_2 \le 8$, with equality if and only if $h = (3/2, 5, 3/2)$; and since $(3/2, 5, 3/2) \notin \mathcal{S}_3^{(n)}$, every $h \in \mathcal{S}_3^{(n)}$ (and every $h \in \mathcal{S}_3$) satisfies strictly $h_0 + h_1 + h_2 < 8$.

### 5.1 Exclusion of All Signed and Zero-Coordinate Patterns with $S(h) \ge 8$ (Already in Dimension $n = 1$)

#### Lemma 5.0 (Signed and Zero-Coordinate Exclusion)
Suppose $h = (h_0, h_1, h_2) \in \mathbb{R}^3$ satisfies $S(h) = h_0 + h_1 + h_2 \ge 8$ and $\min(h_0, h_1, h_2) \le 0$. Then $h \notin \overline{\mathcal{S}_3^{(1)}}$ (and hence $h \notin \overline{\mathcal{S}_3^{(n)}}$ for every $n \ge 1$ and $h \notin \overline{\mathcal{S}_3}$).

*Proof.* Assume for contradiction that $h \in \overline{\mathcal{S}_3^{(1)}}$ with $S := S(h) \ge 8$ and $\min(h_0, h_1, h_2) \le 0$. Sort the coordinates of $h$ as $r \le q \le H$, so $r \le 0$ and $H + q + r = S \ge 8$. Let $q_+ := \max(q, 0) \ge 0$.
- **Lower bound on $H$:** If $q \le 0$, then $H = S - q - r \ge S \ge 8 > 4$. If $q > 0$, then $2H \ge H + q = S - r \ge 8 \implies H \ge 4$. Hence $H \ge 4$ in all cases.
- **Upper bound on $q_+$ via Corollary 2.1a ($\mu = 1$):** Since $S > 0$, eq. (2.2) at $\mu = 1$ gives $|(1 - H)(1 - q)(1 - r)| \le 1$. Because $H - 1 \ge 3$ and $1 - r \ge 1$, if $q \ge \frac{3}{2}$ then $|(1 - H)(1 - q)(1 - r)| = (H - 1)(q - 1)(1 - r) \ge 3 \cdot \frac{1}{2} \cdot 1 = \frac{3}{2} > 1$, contradiction. Therefore $0 \le q_+ < \frac{3}{2} < 2$. In particular $H > 4 > \frac{3}{2} > q \ge r$, so $H$ occurs at a unique index $i^\star \in \{0, 1, 2\}$.

Now let
$$A := \sum_{k < i^\star} h_k, \qquad B := \sum_{k > i^\star} h_k, \qquad P := \max_{0 \le m \le i^\star} \sum_{k < m} h_k$$
(where the empty sum $m = 0$ is $0$). Observe that $\{h_k : k \neq i^\star\} = \{q, r\}$ with $r \le 0$, so **every** subset sum of $\{h_k : k \neq i^\star\}$ is at most $\max(0, q, r, q+r) = q_+$. In particular:
1. $0 \le P \le q_+$;
2. $P$ is the sum of some subset $T_1 \subseteq \{k < i^\star\}$ while $B$ is the sum of $T_2 := \{k > i^\star\}$, which are disjoint subsets of $\{0, 1, 2\} \setminus \{i^\star\}$, so $P + B \le q_+$;
3. every partial sum $S_{\mathrm{suf}}(m) := \sum_{k = i^\star + 1}^{i^\star + m} h_k$ ($0 \le m \le 2 - i^\star$) of the suffix after $i^\star$ is a subset sum of $\{q, r\}$, so $S_{\mathrm{suf}}(m) \le q_+$.

Define $U := H - 1 - P + A$. Since $H + A = S - B$, property (2) gives
$$U = (S - B) - 1 - P = S - 1 - (P + B) \ge 8 - 1 - q_+ = 7 - q_+ > \frac{11}{2} > 0.$$
Set $b := \frac{U}{2 q_+ + 1} > 0$, take the two-sided asymmetric Huber function $f := \phi_{1, b} \in \mathcal{F}_{0,1}(\mathbb{R})$ from (3.1), and start gradient descent at $x_0 := 1 + P \ge 1$.
- **Prefix ($0 \le m \le i^\star$):** By induction, while $x_k \ge 1$ we have $f'(x_k) = 1$, so $x_m = 1 + P - \sum_{k < m} h_k \ge 1 + P - P = 1$. Thus $x_m \ge 1$ and $g_m = 1$ for every $0 \le m \le i^\star$, with $f(x_0) = P + \frac{1}{2} \le q_+ + \frac{1}{2} = \frac{2 q_+ + 1}{2}$.
- **Long step ($k = i^\star$):** $x_{i^\star + 1} = x_{i^\star} - H = (1 + P - A) - H = -U$. Since $2 q_+ + 1 \ge 1$, $-U \le -b$.
- **Suffix ($i^\star + 1 \le m \le 3$):** By induction, while iterates remain $\le -b$ we have $f'(x_k) = -b$, so for $m = 0, \dots, 2 - i^\star$, property (3) gives
  $$x_{i^\star + 1 + m} = -U + b\, S_{\mathrm{suf}}(m) \le -U + b\, q_+ = -U + \frac{q_+}{2 q_+ + 1} U = -\frac{q_+ + 1}{2 q_+ + 1} U \le -\frac{U}{2 q_+ + 1} = -b.$$
  Hence every suffix iterate (including $x_3 = -U + b B$) satisfies $x \le -b$.

Evaluating $f(x_3) = -b x_3 - \frac{1}{2} b^2$ and using $B \le q_+$ gives
$$f(x_3) = b U - b^2\!\left(B + \frac{1}{2}\right) \ge b U - b^2\!\left(q_+ + \frac{1}{2}\right) = \frac{U^2}{2(2 q_+ + 1)}.$$
Because $q_+ < \frac{3}{2}$, we have $U - (2 q_+ + 1) \ge (7 - q_+) - (2 q_+ + 1) = 3(2 - q_+) > \frac{3}{2} > 0$, hence $U^2 > (2 q_+ + 1)^2$ and
$$f(x_3) - f(x_0) \ge \frac{U^2 - (2 q_+ + 1)^2}{2(2 q_+ + 1)} > 0.$$
Since $f(x_0) = P + \frac{1}{2} > 0$, this strict inequality $f(x_3) > f(x_0) > 0$ contradicts the closure statement of Lemma 2.1. Hence $h \notin \overline{\mathcal{S}_3^{(1)}}$. $\square$

---

### 5.2 Positive-Orthant Witnesses: Seven 1D Witnesses ($P_1$–$P_7$) and Two 2D Witnesses ($P_8, P_9$)

By Lemma 5.0, any $h \in \overline{\mathcal{S}_3^{(n)}}$ with $S(h) \ge 8$ must lie in the strictly positive orthant $\mathbb{R}_{>0}^3$ (so $u, v, w > -1$).

#### Seven 1D Necessary Conditions on $\mathcal{S}_3^{(1)} \cap \mathbb{R}_{>0}^3$ ($P_1$–$P_7$)

Using $\phi_{a,b} \in \mathcal{F}_{0,1}(\mathbb{R})$ from (3.1), $\psi_+(x) := \frac{1}{2} x^2$ ($x \le 1$), $x - \frac{1}{2}$ ($x \ge 1$), and $\psi_{-,b}(x) := \frac{1}{2} x^2$ ($x \ge -b$), $-b x - \frac{1}{2} b^2$ ($x \le -b$), Lemma 2.1 forces every $h = (1+u, 1+v, 1+w) \in \mathcal{S}_3^{(1)} \cap \mathbb{R}_{>0}^3$ to satisfy:

- **$(P_1)$ $v^2 < (2 u + 3)(2 w + 3) = (2 h_0 + 1)(2 h_2 + 1)$.**
  Trivial if $v \le 0$. If $v > 0$ and $v^2 \ge (2 h_0 + 1)(2 h_2 + 1)$, set $a := \frac{v}{2 h_0 + 1} > 0$, $f := \phi_{a, 1}$, $x_0 := a(1 + h_0) > a$. Then $x_1 = a$, $g_0 = g_1 = a$, $x_2 = -a v < -1$ (since $a v - 1 \ge 2 h_2 > 0$), $g_2 = -1$, and $x_3 = -a v + h_2 < -1$ (since $a v - h_2 - 1 \ge h_2 > 0$), giving $f(x_3) - f(x_0) = \frac{v^2 - (2 h_0 + 1)(2 h_2 + 1)}{2(2 h_0 + 1)} \ge 0$, contradiction.

- **$(P_2)$ $u^2 < 2(v + w) + 5 = 2(h_1 + h_2) + 1$.**
  Trivial if $u \le 0$. If $u > 0$ and $u^2 \ge 2(h_1 + h_2) + 1$, set $b := \frac{u}{2(h_1 + h_2) + 1} > 0$, $f := \phi_{1, b}$, $x_0 := 1$. Then $x_1 = -u < x_2 < x_3 = -u + (h_1 + h_2)b < -b$ (as $-b - x_3 = \frac{(h_1 + h_2)u}{2(h_1 + h_2) + 1} > 0$), giving $f(x_3) - f(x_0) = \frac{u^2 - (2(h_1 + h_2) + 1)}{2(2(h_1 + h_2) + 1)} \ge 0$, contradiction.

- **$(P_3)$ $w^2 < 2(u + v) + 5 = 2(h_0 + h_1) + 1$.**
  Trivial if $w \le 0$. If $w > 0$ and $w^2 \ge 2(h_0 + h_1) + 1$, set $a := \frac{w}{2(h_0 + h_1) + 1} > 0$, $f := \phi_{a, 1}$, $x_0 := a(1 + h_0 + h_1) > a$. Then $x_1 = a(1 + h_1) > a$, $x_2 = a$, $g_0 = g_1 = g_2 = a$, and $x_3 = -a w \le -1$, giving $f(x_3) - f(x_0) = \frac{w^2 - (2(h_0 + h_1) + 1)}{2(2(h_0 + h_1) + 1)} \ge 0$, contradiction.

- **$(P_4)$ If $u > 0$ and $v > 0$, then $u v < w + 2 = h_2 + 1$.**
  If $u v \ge h_2 + 1$, take $f := \psi_+$ and $x_0 := 1$: $x_1 = -u < 1$, $x_2 = u v \ge h_2 + 1 > 1$, $x_3 = u v - h_2 \ge 1$, giving $f(x_3) - f(x_0) = u v - (w + 2) \ge 0$, contradiction.

- **$(P_5)$ If $v > 0$ and $w > 0$, then $v w < u + 2 = h_0 + 1$.**
  If $v w \ge h_0 + 1$, take $f := \psi_+$ and $x_0 := 1 + h_0 > 1$: $x_1 = 1$, $x_2 = -v < 1$, $x_3 = v w \ge h_0 + 1 > 1$, giving $f(x_3) - f(x_0) = v w - (u + 2) \ge 0$, contradiction.

- **$(P_6)$ If $u > 0$ and $w > 0$, then $u w < v + 2 = h_1 + 1$.**
  If $u w \ge h_1 + 1$, set $b := \frac{u}{h_1 + 1} > 0$, $f := \psi_{-, b}$, $x_0 := 1 > -b$: $x_1 = -u < -b$, $x_2 = -u + h_1 b = -b$, and $x_3 = -b + h_2 b = b w = \frac{u w}{v + 2} \ge 1 > -b$, giving $f(x_3) - f(x_0) = \frac{1}{2}\big((u w)^2 - (v + 2)^2\big)/(v + 2)^2 \ge 0$, contradiction.

- **$(P_7)$ $|u v w| < 1$.**
  Take $f(x) = \frac{1}{2} x^2$ and $x_0 = 1$: $x_3 = -u v w$, giving $f(x_3) - f(x_0) = \frac{1}{2}(u^2 v^2 w^2 - 1)$, so $|u v w| < 1$.

#### Two Explicit $5$-Point $2$-Dimensional Witnesses ($P_8$ and $P_9$)

By Taylor–Hendrickx–Glineur (Math. Prog. 2017, Theorem 4), a finite set $\{(x_i, g_i, f_i)\}_{i \in \{\star, 0, 1, 2, 3\}} \subset \mathbb{R}^2 \times \mathbb{R}^2 \times \mathbb{R}$ is $\mathcal{F}_{0,1}(\mathbb{R}^2)$-interpolable (and hence $\mathcal{F}_{0,1}(\mathbb{R}^n)$-interpolable for every $n \ge 2$ by embedding $\mathbb{R}^2 \hookrightarrow \mathbb{R}^n$ with $0$ on extra coordinates) if and only if all $20$ ordered pairwise cocoercivity slacks
$$\sigma_{i,j} := f_i - f_j - \langle g_j, x_i - x_j \rangle - \frac{1}{2}\|g_i - g_j\|_2^2 \qquad (i, j \in \{\star, 0, 1, 2, 3\},\ i \neq j)$$
are nonnegative. If moreover $x_{k+1} = x_k - h_k g_k$ ($k = 0, 1, 2$), $g_\star = 0$, and $f_3 = f_0 > f_\star$, then shifting any interpolant by $-f_\star$ contradicts Lemma 2.1, proving $h \notin \mathcal{S}_3^{(n)}$ for every $n \ge 2$.

#### Lemma 5.1 (2D Witness $P_8$)
Fix any $n \ge 2$. If $h = (1+u, 1+v, 1+w) \in \mathcal{S}_3^{(n)} \cap \mathbb{R}_{>0}^3$ satisfies $0 < u \le 1$ and $v \ge w + 2$, then strictly
$$u^2 + u v - u w - 2 u - 1 < 0. \tag{$P_8$}$$

*Proof.* Suppose for contradiction that $0 < u \le 1$, $v \ge w + 2$ (hence $v > 1$ since $w > -1$), and $q_8 := u^2 + u v - u w - 2 u - 1 \ge 0$. Set $s := 2(u + v - w) - 5$. Then
$$u(s - 1) = 2 u(u + v - w - 3) = 2\big(q_8 + (1 - u)\big) \ge 0 \implies s - 1 \ge 0,$$
so $a := \sqrt{s - 1} \in \mathbb{R}_{\ge 0}$ is well-defined and satisfies $a^2 = s - 1 = 2(u + v - w - 3)$. Define the five points in $\mathbb{R}^2$ by $x_0 := (0, 0)$,
$$g_0 := (a, 1), \quad g_1 := (0, -1), \quad g_2 := (0, 1), \quad g_3 := (0, 1), \quad x_{k+1} := x_k - h_k g_k\ (k=0,1,2),$$
$$x_\star := (-(1+u)a,\, -u), \quad g_\star := (0, 0),$$
and function values $f_0 := 0$, $f_1 := -(v - w - 2)$, $f_2 := w + 1$, $f_3 := 0$, $f_\star := w - v + \frac{3}{2}$. Note $f_0 - f_\star = v - w - \frac{3}{2} \ge \frac{1}{2} > 0$ and $f_3 = f_0 = 0$. Exact algebraic evaluation gives all $20$ pairwise cocoercivity slacks:
- **Nine identically zero slacks:** $\sigma_{\star, 1} = \sigma_{\star, 2} = \sigma_{\star, 3} = \sigma_{0, 1} = \sigma_{1, \star} = \sigma_{1, 2} = \sigma_{1, 3} = \sigma_{2, 3} = \sigma_{3, 2} = 0$.
- **Three $(1 - u)$-slacks:** $\sigma_{0, \star} = 1 - u \ge 0$, $\sigma_{0, 2} = \sigma_{0, 3} = 2(1 - u) \ge 0$.
- **Two $(v - 1)$-slacks:** $\sigma_{2, \star} = v - 1 > 0$, $\sigma_{2, 1} = 2(v - 1) > 0$.
- **Two $(v - w - 2)$-slacks:** $\sigma_{3, \star} = v - w - 2 \ge 0$, $\sigma_{3, 1} = 2(v - w - 2) \ge 0$.
- **Four $q_8$-slacks:** $\sigma_{\star, 0} = \sigma_{1, 0} = \sigma_{2, 0} = \sigma_{3, 0} = 2(u^2 + u v - u w - 2 u - 1) = 2 q_8 \ge 0$.

Every slack is nonnegative, so Taylor–Hendrickx–Glineur (2017, Theorem 4) yields $f \in \mathcal{F}_{0,1}(\mathbb{R}^2)$ with $f(x_3) = f(x_0) > f(x_\star)$, contradicting Lemma 2.1. $\square$

#### Lemma 5.2 (2D Witness $P_9$)
Fix any $n \ge 2$. For $h = (1+u, 1+v, 1+w) \in \mathbb{R}_{>0}^3$, define
$$\begin{aligned}
c_1 &:= u + v - 3w - 1, & c_2 &:= 6vw + v - 2u - 12w - 7, \\
c_3 &:= 4vw + v - u - 9w - 5, & c_4 &:= 2uw - v + 5w + 2, \\
A_9 &:= 2vw - u - 3w - 2, & B_9 &:= uw - vw - v + 3w^2 + 6w + 2.
\end{aligned}$$
If $h \in \mathcal{S}_3^{(n)} \cap \mathbb{R}_{>0}^3$ satisfies $w > 0$ and $c_1, c_2, c_3, c_4 \ge 0$, then strictly
$$\min(A_9, B_9) < 0. \tag{$P_9$}$$

*Proof.* Suppose for contradiction that $w > 0$ (so $2w + 1 > 1$) and $c_1, c_2, c_3, c_4, A_9, B_9 \ge 0$. Set $s := \frac{2 c_1}{2w + 1} \ge 0$ and $a := \sqrt{s} \in \mathbb{R}_{\ge 0}$. Define the five points in $\mathbb{R}^2$ by $x_0 := (0, 0)$,
$$g_0 := (0, 1), \quad g_1 := (0, 1), \quad g_2 := (-a, -3), \quad g_3 := (a, 1), \quad x_{k+1} := x_k - h_k g_k\ (k=0,1,2),$$
$$x_\star := (0,\, -u - 2), \quad g_\star := (0, 0),$$
and $f_0 := 0$, $f_1 := -(u + 1)$, $f_2 := \frac{6vw + 2v - 2uw - 2u - 9w - 5}{2w + 1}$, $f_3 := 0$, $f_\star := -u - \frac{3}{2}$. Note $f_0 - f_\star = u + \frac{3}{2} > \frac{1}{2} > 0$ and $f_3 = f_0 = 0$. Exact algebraic evaluation gives all $20$ pairwise cocoercivity slacks:
- **Ten identically zero slacks:** $\sigma_{\star, 0} = \sigma_{\star, 1} = \sigma_{\star, 2} = \sigma_{\star, 3} = \sigma_{0, 1} = \sigma_{0, 3} = \sigma_{1, \star} = \sigma_{1, 0} = \sigma_{1, 2} = \sigma_{1, 3} = 0$.
- **Two automatically positive slacks:** $\sigma_{0, \star} = u + 1 > 0$, $\sigma_{0, 2} = 4(u + 1) > 0$.
- **Eight slacks controlled by $c_1, c_2, c_3, c_4, A_9, B_9$:**
  $$\sigma_{3, 0} = \sigma_{3, 1} = \frac{2 w\, c_1}{2w + 1} \ge 0, \qquad \sigma_{2, \star} = \frac{c_2}{2w + 1} \ge 0, \qquad \sigma_{2, 0} = \sigma_{2, 1} = \frac{2 c_3}{2w + 1} \ge 0,$$
  $$\sigma_{3, \star} = \frac{c_4}{2w + 1} \ge 0, \qquad \sigma_{2, 3} = \frac{4 A_9}{2w + 1} \ge 0, \qquad \sigma_{3, 2} = \frac{4 B_9}{2w + 1} \ge 0.$$

All $20$ slacks are nonnegative, so Taylor–Hendrickx–Glineur (2017, Theorem 4) produces $f \in \mathcal{F}_{0,1}(\mathbb{R}^2)$ with $f(x_3) = f(x_0) > f(x_\star)$, contradicting Lemma 2.1. $\square$

---

### 5.3 Completion of the Proof of Theorem 3

Let $h = (h_0, h_1, h_2) \in \overline{\mathcal{S}_3^{(n)}} \subset \mathbb{R}^3$ ($n \ge 2$) satisfy $S(h) = h_0 + h_1 + h_2 \ge 8$, i.e., $u + v + w \ge 5$. By Lemma 5.0, we must have $h_0, h_1, h_2 > 0$, i.e., $u, v, w > -1$. Because $h \in \overline{\mathcal{S}_3^{(n)}} \cap \mathbb{R}_{>0}^3$, $h$ is a limit of points in $\mathcal{S}_3^{(n)} \cap \mathbb{R}_{>0}^3$, so by continuity of the constraints:
- the non-strict versions of $(P_1)$–$(P_7)$ hold at $h$;
- if $0 < u < 1$ and $v > w + 2$ at $h$, then the non-strict version of $(P_8)$ holds at $h$;
- if $w > 0$ and $c_1, c_2, c_3, c_4 > 0$ at $h$, then we cannot have both $A_9 > 0$ and $B_9 > 0$ at $h$ (otherwise all six inequalities would remain strictly positive in a neighborhood, contradicting Lemma 5.2 on $\mathcal{S}_3^{(n)} \cap \mathbb{R}_{>0}^3$).

We deduce $(u, v, w) = (1/2, 4, 1/2)$.

#### Case 1: At least one of $u, v, w$ is $\le 0$ (with $u, v, w > -1$)

- **Subcase 1a ($v \le 0$).** If $u \le 0$, then $(P_3)$ gives $w^2 \le 2(u + v) + 5 \le 5$, so $u + v + w \le \sqrt{5} < 5$. Symmetrically if $w \le 0$, then $(P_2)$ gives $u + v + w \le \sqrt{5} < 5$. If $u > 0$ and $w > 0$, then $(P_2)$, $(P_3)$, and $(P_6)$ hold, so
  $$(u + w)^2 = u^2 + w^2 + 2 u w \le \big(2(v+w) + 5\big) + \big(2(u+v) + 5\big) + 2(v + 2) = 2(u + w) + 6v + 14 \le 2(u + w) + 14,$$
  giving $(u + w - 1)^2 \le 15$, hence $u + v + w \le u + w \le 1 + \sqrt{15} < 5$.

- **Subcase 1b ($u \le 0$, $v > 0$, $w > 0$).** Here $(P_1)$, $(P_3)$, and $(P_5)$ hold: $v^2 \le 3(2w + 3) = 6w + 9$, $w^2 \le 2v + 5$, and $v w \le 2$.
  - If $v \le 3$ and $w < 2$: then $u + v + w \le v + w < 5$.
  - If $v \le 3$ and $w \ge 2$: then $(P_5)$ gives $v \le 2/w \le 1$, so $(P_3)$ gives $w^2 \le 7$, whence $u + v + w \le 1 + \sqrt{7} < 4 < 5$.
  - If $v > 3$: then $(P_5)$ gives $w \le 2/v < 2/3$, so $(P_1)$ gives $v^2 \le 13$, whence $u + v + w \le \sqrt{13} + 2/3 < 4.3 < 5$.

- **Subcase 1c ($w \le 0$, $u > 0$, $v > 0$).** Identical to Subcase 1b upon swapping $(u, P_2, P_4) \leftrightarrow (w, P_3, P_5)$.

Hence Case 1 cannot satisfy $u + v + w \ge 5$.

#### Case 2: $u > 0$, $v > 0$, and $w > 0$

Here all seven non-strict inequalities $(P_1)$–$(P_7)$ hold together with
$$u + v + w \ge 5. \tag{5.1}$$
Set $m := \min(u, w) > 0$ and $M := \max(u, w) > 0$. By $(P_7)$, $m^2 \le u w \le 1/v$, so $m \le 1/\sqrt{v}$. By $(P_4)$ and $(P_5)$, $M \le (m + 2)/v$.

- **Subcase 2a ($0 < v \le 1$).** By $(P_2)$ or $(P_3)$, $M^2 \le 2(v + m) + 5$. If $v + m < 2$, then $M \le \sqrt{2(v+m)+5} < 3$, contradicting $M + v + m \ge 5$. Thus $v + m \ge 2$, which with $v \le 1$ forces $m \ge 1$. Then $(P_7)$ gives $v \le 1/m^2$, so $m + 1/m^2 \ge 2$, i.e., $(m - 1)(m^2 - m - 1) \ge 0$. If $m = 1$, then $v = 1$ and $u, w \ge 1$ with $u v w \le 1$ forces $u = v = w = 1$ ($u + v + w = 3 < 5$). Thus $m \ge \frac{1+\sqrt{5}}{2}$, so $m^2 \ge \frac{3+\sqrt{5}}{2}$, while $(P_6)$ gives $m^2 \le u w \le v + 2 \le 1/m^2 + 2 \implies m^2 \le 1 + \sqrt{2} < \frac{3+\sqrt{5}}{2}$, contradiction.

- **Subcase 2b ($1 < v \le \frac{19}{5}$).** Using $m \le 1/\sqrt{v}$ and $M \le (m + 2)/v$,
  $$u + v + w = v + m + M \le \varphi(v) := v + \frac{1 + 1/v}{\sqrt{v}} + \frac{2}{v}.$$
  Since $\varphi''(v) = \frac{3v + 15}{4 v^{7/2}} + \frac{4}{v^3} > 0$ for all $v > 0$, $\varphi$ is strictly convex on $(0, \infty)$, with $\varphi(1) = 5$ and (using $\frac{19}{5} > (\frac{19}{10})^2$)
  $$\varphi\!\left(\frac{19}{5}\right) < \frac{19}{5} + \frac{1 + 5/19}{19/10} + \frac{10}{19} = \frac{19}{5} + \frac{240}{361} + \frac{10}{19} = \frac{9009}{1805} < 5 \qquad (9009 < 9025).$$
  By strict convexity, $\varphi(v) < 5$ for all $v \in (1, 19/5]$, contradicting (5.1).

- **Subcase 2c ($v \ge \frac{41}{10}$).** Combining $(P_1)$ ($v^2 \le 4 u w + 6(u + w) + 9$) with $(P_7)$ ($4 u w \le 4/v$) and $u + w \le \frac{1 + 1/v}{\sqrt{v}} + \frac{2}{v}$ yields
  $$\psi(v) := v^2 - 9 - \frac{16}{v} - \frac{6(1 + 1/v)}{\sqrt{v}} \le 0.$$
  Clearly $\psi$ is strictly increasing on $(0, \infty)$, and using $\frac{41}{10} > 2^2$,
  $$\psi\!\left(\frac{41}{10}\right) > \frac{1681}{100} - 9 - \frac{160}{41} - 3\left(1 + \frac{10}{41}\right) = \frac{721}{4100} > 0,$$
  contradicting $\psi(v) \le 0$.

- **Subcase 2d ($\frac{19}{5} < v < \frac{41}{10}$).** First, derive explicit box bounds on $u$ and $w$:
  1. Since $v > \frac{19}{5} > (\frac{19}{10})^2$, we have $m \le \frac{1}{\sqrt{v}} < \frac{10}{19}$, so $M \le \frac{m + 2}{v} < \frac{2 + 10/19}{19/5} = \frac{240}{361} < \frac{2}{3}$. Thus $u, w < \frac{2}{3} < 1$.
  2. From (5.1), $5 - v \le m(1 + 1/v) + 2/v \implies m \ge \frac{5v - v^2 - 2}{v + 1}$. Since $\frac{d}{dv}\left(\frac{5v - v^2 - 2}{v + 1}\right) = \frac{7 - v^2 - 2v}{(v+1)^2} < 0$ for $v > 3$, we have $m > \frac{5(41/10) - (41/10)^2 - 2}{41/10 + 1} = \frac{169}{510} > \frac{3}{10}$. Thus $\frac{3}{10} < u, w < \frac{2}{3}$.

  **Step 1: Apply $(P_8)$ and $(P_7)$ to prove $u \le \frac{1}{2}$ (strict unless $v = 4, u = \frac{1}{2}$).**
  Because $0 < u < \frac{2}{3} < 1$ and $v > \frac{19}{5} > \frac{2}{3} + 2 > w + 2$, Lemma 5.1 (by continuity) gives $w \ge u + v - 2 - \frac{1}{u}$. Combined with $(P_7)$ ($w \le \frac{1}{u v}$), multiplying by $u v > 0$ gives
  $$Q_{78}(u, v) := 1 + v + 2 u v - u^2 v - u v^2 \ge 0. \tag{5.2}$$
  Substituting $w \ge 5 - u - v$ from (5.1) into $(P_7)$ gives
  $$P_{7,5}(u, v) := v u^2 - v(5 - v) u + 1 \ge 0. \tag{5.3}$$
  Adding (5.2) and (5.3) yields
  $$Q_{78}(u, v) + P_{7,5}(u, v) = v + 2 - 3 u v \ge 0 \implies u \le \frac{v + 2}{3 v}. \tag{5.4}$$
  - If $v \ge 4$: (5.4) immediately gives $u \le \frac{v + 2}{3v} \le \frac{1}{2}$ (strict if $v > 4$).
  - If $\frac{19}{5} < v < 4$: then $\frac{1}{2} < \frac{v + 2}{3v}$. Since $u \mapsto P_{7,5}(u, v)$ is a convex quadratic and
    $$P_{7,5}\!\left(\frac{1}{2}, v\right) = \frac{(v - 4)(2v - 1)}{4} < 0, \qquad P_{7,5}\!\left(\frac{v + 2}{3v}, v\right) = \frac{(v - 4)(3v^2 + 4v - 1)}{9v} < 0,$$
    we have $P_{7,5}(u, v) < 0$ on $\big[\frac{1}{2}, \frac{v+2}{3v}\big]$, so (5.3)–(5.4) force $u < \frac{1}{2}$.

  Hence $u \le \frac{1}{2}$, with strict inequality unless $u = \frac{1}{2}$ and $v = 4$.

  **Step 2: Establish $w \ge \frac{1}{2}$ and strict positivity of $c_1, c_2, c_3, c_4$ in $(P_9)$.**
  - If $\frac{19}{5} < v \le 4$: (5.1) and $u \le \frac{1}{2}$ give $w \ge 5 - v - u \ge \frac{1}{2}$.
  - If $4 < v < \frac{41}{10}$: $(P_1)$ and $u < \frac{1}{2}$ give $2w + 3 \ge \frac{v^2}{2u + 3} > 4 \implies w > \frac{1}{2}$.

  On $u \in (\frac{3}{10}, \frac{1}{2}]$, $v \in (\frac{19}{5}, \frac{41}{10})$, $w \in [\frac{1}{2}, \frac{2}{3})$, all four side conditions of Lemma 5.2 are strictly positive:
  $$\begin{aligned}
  c_1 &= u + v - 3w - 1 > \frac{3}{10} + \frac{19}{5} - 2 - 1 = \frac{11}{10} > 0, \\
  c_2 &= (6v - 12)w + v - 2u - 7 > \left(\frac{114}{5} - 12\right)\frac{1}{2} + \frac{19}{5} - 1 - 7 = \frac{6}{5} > 0, \\
  c_3 &= (4v - 9)w + v - u - 5 > \left(\frac{76}{5} - 9\right)\frac{1}{2} + \frac{19}{5} - \frac{1}{2} - 5 = \frac{7}{5} > 0, \\
  c_4 &= 2uw + 5w + 2 - v > 2\left(\frac{3}{10}\right)\left(\frac{1}{2}\right) + \frac{5}{2} + 2 - \frac{41}{10} = \frac{7}{10} > 0.
  \end{aligned}$$
  Therefore, by Lemma 5.2, we cannot have both $A_9 > 0$ and $B_9 > 0$ at $h$.

  **Step 3: Show both $A_9 > 0$ and $B_9 > 0$ unless $(u, v, w) = (\frac{1}{2}, 4, \frac{1}{2})$.**
  On our box, $\frac{\partial A_9}{\partial w} = 2v - 3 > 0$ and $\frac{\partial B_9}{\partial w} = u - v + 6 + 6w > \frac{26}{5} > 0$, so both $A_9$ and $B_9$ are strictly increasing in $w$.

  - **Branch A ($\frac{19}{5} < v \le 4$):** Substituting $w \ge 5 - v - u$ from (5.1):
    $$A_9(u, v, w) \ge -(2v - 2)u - 2v^2 + 13v - 17 \ge 2(4 - v)(v - 2) \ge 0$$
    (using $u \le \frac{1}{2}$), and
    $$B_9(u, v, w) \ge 2u^2 + 6uv - 31u + 4v^2 - 42v + 107 \ge (4 - v)(23 - 4v) \ge 0$$
    (since $\frac{\partial}{\partial u} = 4u + 6v - 31 \le -5 < 0$ on $u \le \frac{1}{2}, v \le 4$). Both inequalities are strict unless $u = \frac{1}{2}$, $v = 4$, and $w = \frac{1}{2}$.

  - **Branch B ($4 < v < \frac{41}{10}$):** Here $u < \frac{1}{2}$, and we substitute $w \ge w_{P_1}(u, v) := \frac{1}{2}\big(\frac{v^2}{2u + 3} - 3\big)$ from $(P_1)$:
    1. $A_9(u, v, w) \ge \frac{(2v - 3)v^2}{2(2u + 3)} - \frac{3(2v - 3)}{2} - u - 2 > \frac{(v - 4)(2v^2 + 5v - 4)}{8} > 0$ (strictly decreasing in $u > 0$, evaluated at $u = \frac{1}{2}$).
    2. Writing $t := \frac{1}{2} - u > 0$ and $s := v - 4 > 0$, exact expansion gives
       $$4(2u + 3)^2\, B_9\!\big(u, v, w_{P_1}(u, v)\big) = 8t\big(3t^2 - 2t + 40\big) + s\big(256 + 176 t + 40 t^2\big) + s^2\big(172 + 50 t + 4 t^2\big) + s^3(40 + 4 t) + 3 s^4 > 0,$$
       since $3t^2 - 2t + 40 = 3(t - \frac{1}{3})^2 + \frac{119}{3} > 0$. Thus $B_9(u, v, w) > 0$.

    Hence both $A_9 > 0$ and $B_9 > 0$ throughout Branch B, contradicting Lemma 5.2.

Thus every $h \in \overline{\mathcal{S}_3^{(n)}}$ ($n \ge 2$) satisfies $h_0 + h_1 + h_2 \le 8$, with equality if and only if $h = (3/2, 5, 3/2)$. Since $(3/2, 5, 3/2) \notin \mathcal{S}_3^{(n)}$ (violating $(P_1)$ and $(P_7)$), every $h \in \mathcal{S}_3^{(n)}$ (and in particular every $h \in \mathcal{S}_3$) satisfies $h_0 + h_1 + h_2 < 8$. This completes the proof of Theorem 3. $\square$

---

## 6. Scope, Open Directions, and Verification Summary

### What Is Proved vs. What Remains Open

1. **Length $t = 2$ (Completely Closed on $\mathbb{R}_{>0}^2$ and Global Supremum Closed on $\mathbb{R}^2$):** Theorem 1 completely characterizes $\mathcal{S}_2^+ = \mathcal{R}_2$ in every fixed dimension $n \ge 1$, exhibits a certified signed straightforward pair $(-1/4, 1) \in \mathcal{S}_2 \setminus \mathcal{S}_2^+$, proves $\sup_{\mathcal{S}_2}(h_0 + h_1) = 9/2$ over Grimmer's full real domain $\mathcal{S}_2 \subset \mathbb{R}^2$, and identifies the exact two closure maximizers $(3, 3/2)$ and $(3/2, 3)$ on $\overline{\mathcal{S}_2}$.
2. **Length $t = 3$ (Full Real-Domain Optimality Conjecture Closed for All $n \ge 2$):** Theorems 2 and 3 prove $\sup_{\mathcal{S}_3}(h_0 + h_1 + h_2) = 8$ over Grimmer's full real domain $\mathcal{S}_3 \subset \mathbb{R}^3$ (and over $\mathcal{S}_3^{(n)}$ for every fixed $n \ge 2$), certify the middle-step-only family $(3/2, 5 - \eta, 3/2) \in \mathcal{S}_3^+$ analytically for all $\eta \in (0, 5)$ with explicit $\Delta(\eta) = \eta/2^{18}$, and prove $(3/2, 5, 3/2)$ is the unique maximizer of $h_0 + h_1 + h_2$ on $\overline{\mathcal{S}_3}$.
3. **Open Directions Outside the Scope of This Paper:**
   - Exact semialgebraic characterization of the signed part $\mathcal{S}_2 \setminus \mathcal{S}_2^+$ and of the full $3$-dimensional boundary $\partial \mathcal{S}_3$ away from the global maximizer $(3/2, 5, 3/2)$.
   - Whether the strictly $1$-dimensional restriction $\mathcal{S}_3^{(1)}$ allows length-3 patterns with $h_0 + h_1 + h_2 > 8$ (our $1$-dimensional bounds $P_1$–$P_7$ and Lemma 5.0 already exclude all signed/zero patterns and bound $h_0 + h_1 + h_2 < 8.03$ on $\mathcal{S}_3^{(1)}$).
   - Exact maximal sums $\sup_{\mathcal{S}_t} \sum_{i=0}^{t-1} h_i$ for lengths $t \ge 4$, and constrained/composite proximal variants discussed in Grimmer (2024, Section 4).

### Independent Exact-Rational Verification (`verify.py`)

The standalone pure-Python verifier `verify.py` (using only `fractions.Fraction` and exact integer arithmetic—zero floating-point operations, zero external libraries, zero `assert` statements so it executes identically under `python3 -I -O`) independently checks:
1. Exact symbolic verification of Theorem 2.2 on the parameterized $t = 2$ symbolic family over $\mathbb{Q}[h_0, h_1, \theta, s, \delta]$, plus concrete $t = 3$ Master Reduction certificates at $h = (1, 1, 1)$ and $h = (3/2, 2, 3/2)$ and the signed length-2 example $h = (-1/4, 1) \in \mathcal{S}_2 \setminus \mathcal{S}_2^+$.
2. Exact symbolic verification over $\mathbb{Q}[u, v]$ for Theorem 1: all four piecewise regimes (both $d_1, d_2, d_3$ AND row sums $c_0, c_1, c_2$), global optimality identities (including the signed case), and 1D Huber witness identities, plus exact rational $L D L^T$ factorizations on 24 rational points in $\mathcal{R}_2$.
3. Exact symbolic verification over $\mathbb{Q}[\eta]$ for Theorem 2: rank-3 $L(\eta) D(\eta) L(\eta)^T = Z_0(\eta)$, $Z_0(\eta) V = 0$, $V^T E_\gamma(\eta) V$, and Möbius–Bernstein strict positivity of all five leading principal minors of $Z_0(\eta) + (\eta/2^{18}) E_\gamma(\eta)$ across the entire continuum $\eta \in (0, 5)$, plus exact rational $5 \times 5$ $L D L^T$ checks at 10 rational values of $\eta \in (0, 5)$.
4. Exact symbolic verification over $\mathbb{Q}[u, v, w]$ for Theorem 3: all seven 1D witnesses ($P_1$–$P_7$, including genuine trajectory replays for $P_6$ and $P_7$), all $20$ pairwise cocoercivity slacks of both 2D witnesses $P_8$ and $P_9$, the signed/zero-coordinate Lemma 5.0 inequalities (symbolic + exhaustive 6-permutation rational trajectories), all Section 5.3 algebraic elimination & positive $(t, s)$-expansion identities, and full 5-point 2D reconstruction checks (exact GD steps + all 20 THG cocoercivity slacks + $f_3 = f_0 > f_\star$ over $\mathbb{Q}[\sqrt{a^2}]$) at $h = (8/5, 5, 141/100)$ and $h = (141/100, 5, 8/5)$.
