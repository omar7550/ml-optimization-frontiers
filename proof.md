# Exact Worst-Case Convergence Rates, Non-Monotonicity Rebound Ceilings, Subspace-vs-Convex Separation Frontiers, and Over-Relaxation Limit-Cycle Obstructions for Dykstra's Cyclic Projections Algorithm

## 0. Setup, Primal-Dual Invariants, and Energy Identity

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$. Let $C_1, \dots, C_m \subseteq \mathcal{H}$ ($m \ge 2$) be nonempty closed convex sets with nonempty intersection $C := \bigcap_{i=1}^m C_i \neq \emptyset$. Given $x_0 \in \mathcal{H}$, let $x^\star := P_C(x_0)$ denote the unique metric projection of $x_0$ onto $C$.

**Dykstra's cyclic projections algorithm** (Boyle & Dykstra 1986; Bauschke & Borwein 1996) initializes $x_0^{(m)} := x_0$ and $q_0^{(i)} := 0$ ($i = 1, \dots, m$), and for each cycle $k = 1, 2, \dots$ sets $x_k^{(0)} := x_{k-1}^{(m)}$ and updates sequentially for $i = 1, \dots, m$:
$$x_k^{(i)} = P_{C_i}\!\left(x_k^{(i-1)} + q_{k-1}^{(i)}\right), \qquad q_k^{(i)} = x_k^{(i-1)} + q_{k-1}^{(i)} - x_k^{(i)}. \tag{0.1}$$

### Lemma 0.1 (Primal-Dual Coupling, Dual Gap, and Exact Energy Identity)
For every cycle $k \ge 1$ and substep $i \in \{1, \dots, m\}$, let $q_{k,i} := (q_k^{(1)}, \dots, q_k^{(i)}, q_{k-1}^{(i+1)}, \dots, q_{k-1}^{(m)})$ and $q_k := q_{k,m}$. Define the Fenchel-Rockafellar dual objective (Gaffke & Mathar 1989)
$$\Phi(q^{(1)}, \dots, q^{(m)}) := \frac{1}{2}\left\|x_0 - \sum_{j=1}^m q^{(j)}\right\|^2 + \sum_{j=1}^m \sigma_{C_j}(q^{(j)}), \qquad \sigma_{C_j}(q) := \sup_{z \in C_j} \langle q, z \rangle, \tag{0.2}$$
where $x(q) := x_0 - \sum_{j=1}^m q^{(j)}$, and define the **primal-dual gap** relative to $x^\star$ by
$$G(q) := \Phi(q) - \left(\frac{1}{2}\|x_0\|^2 - \frac{1}{2}\|x_0 - x^\star\|^2\right) = \frac{1}{2}\|x(q) - x^\star\|^2 + \sum_{j=1}^m \Big(\sigma_{C_j}(q^{(j)}) - \langle q^{(j)}, x^\star \rangle\Big). \tag{0.3}$$
Then:
1. *(Coupling & Normal-Cone Optimality)* $x_k^{(i)} = x(q_{k,i})$ and $q_k^{(i)} \in N_{C_i}(x_k^{(i)})$, hence $\sigma_{C_i}(q_k^{(i)}) = \langle q_k^{(i)}, x_k^{(i)} \rangle < \infty$.
2. *(Nonnegativity & Initialization)* For every $q \in \prod_{j=1}^m \mathrm{dom}\,\sigma_{C_j}$, $G(q) \ge \frac{1}{2}\|x(q) - x^\star\|^2 \ge 0$, with $G(q_0) = \frac{1}{2}\|x_0 - x^\star\|^2$. Whenever a dual optimum $q^\star = (q^{\star(1)}, \dots, q^{\star(m)})$ exists (i.e., $q^{\star(j)} \in N_{C_j}(x^\star)$ and $\sum_{j=1}^m q^{\star(j)} = x_0 - x^\star$), $G(q^\star) = 0$.
3. *(Exact One-Substep Descent Identity)* For every $k \ge 1$ and $i \in \{1, \dots, m\}$ (with $q_{k,0} := q_{k-1,m}$),
   $$G(q_{k,i-1}) - G(q_{k,i}) = \frac{1}{2}\|x_k^{(i)} - x_k^{(i-1)}\|^2 + \underbrace{\Big(\sigma_{C_i}(q_{k-1}^{(i)}) - \langle q_{k-1}^{(i)}, x_k^{(i)} \rangle\Big)}_{\ge\, 0}. \tag{0.4}$$
4. *(Exact Telescoping Energy Identity for Arbitrary $p \in C$)* For every $p \in C$, $N \ge 1$, and $r \in \{1, \dots, m\}$,
   $$\|x_N^{(r)} - p\|^2 + \sum_{(k,i) \preceq (N,r)} \|x_k^{(i)} - x_k^{(i-1)}\|^2 + 2\sum_{(k,i) \preceq (N,r)} \Big(\sigma_{C_i}(q_{k-1}^{(i)}) - \langle q_{k-1}^{(i)}, x_k^{(i)} \rangle\Big) + 2\sum_{j=1}^m \Big(\sigma_{C_j}(q_{N,r}^{(j)}) - \langle q_{N,r}^{(j)}, p \rangle\Big) = \|x_0 - p\|^2. \tag{0.5}$$

*Proof.*
(1) By induction on $(k, i)$ in lexicographic order: $x_0^{(m)} = x_0 - \sum_{j=1}^m 0 = x(q_0)$, and $x_k^{(i)} = x_k^{(i-1)} + q_{k-1}^{(i)} - q_k^{(i)} = x(q_{k,i})$. By the metric projection characterization, $\langle (x_k^{(i-1)} + q_{k-1}^{(i)}) - x_k^{(i)}, z - x_k^{(i)} \rangle \le 0$ for all $z \in C_i$, so $q_k^{(i)} \in N_{C_i}(x_k^{(i)})$ and $\sigma_{C_i}(q_k^{(i)}) = \langle q_k^{(i)}, x_k^{(i)} \rangle$.

(2) Expanding $\|x(q)\|^2 = \|x(q) - x^\star + x^\star\|^2 = \|x(q) - x^\star\|^2 + 2\langle x_0 - x^\star, x^\star \rangle - 2\langle \sum_{j=1}^m q^{(j)}, x^\star \rangle + \|x^\star\|^2$ and noting $\langle x_0 - x^\star, x^\star \rangle + \frac{1}{2}\|x^\star\|^2 = \frac{1}{2}\|x_0\|^2 - \frac{1}{2}\|x_0 - x^\star\|^2$ yields (0.3). Since $x^\star \in C_j$, $\sigma_{C_j}(q^{(j)}) \ge \langle q^{(j)}, x^\star \rangle$, so $G(q) \ge \frac{1}{2}\|x(q) - x^\star\|^2 \ge 0$. At $q_0 = 0$, $\sigma_{C_j}(0) = 0$ gives $G(q_0) = \frac{1}{2}\|x_0 - x^\star\|^2$.

(3) Letting $x_- = x_k^{(i-1)}$, $x_+ = x_k^{(i)}$, $q_- = q_{k-1}^{(i)}$, $q_+ = q_k^{(i)}$, we have $q_+ - q_- = x_- - x_+$ and $\sigma_{C_i}(q_+) = \langle q_+, x_+ \rangle$. Hence
$$\Phi(q_{k,i-1}) - \Phi(q_{k,i}) = \frac{1}{2}\|x_-\|^2 - \frac{1}{2}\|x_+\|^2 + \sigma_{C_i}(q_-) - \langle q_+, x_+ \rangle = \frac{1}{2}\|x_+ - x_-\|^2 + \langle x_+, x_- - x_+ - q_+ \rangle + \sigma_{C_i}(q_-).$$
Since $x_- - x_+ - q_+ = -q_-$, this equals $\frac{1}{2}\|x_+ - x_-\|^2 + (\sigma_{C_i}(q_-) - \langle q_-, x_+ \rangle)$, proving (0.4).

(4) For any $p \in C$, expanding $\frac{1}{2}\|x(q) - p\|^2 = \frac{1}{2}\|x(q)\|^2 - \langle x_0 - \sum_{j=1}^m q^{(j)}, p \rangle + \frac{1}{2}\|p\|^2$ gives
$$\Phi(q) - \langle x_0, p \rangle + \frac{1}{2}\|p\|^2 = \frac{1}{2}\|x(q) - p\|^2 + \sum_{j=1}^m \Big(\sigma_{C_j}(q^{(j)}) - \langle q^{(j)}, p \rangle\Big),$$
which equals $\frac{1}{2}\|x_0 - p\|^2$ at $q = q_0$. Summing (0.4) over all substeps up to $(N, r)$ and multiplying by $2$ yields (0.5). $\square$

---

## 1. Theorem 1: Exact Non-Asymptotic Worst-Case Dual-Gap, Primal-Error, and Feasibility-Residual Rates

For $m = 2$, index the half-step dual gaps by $T \ge 1$:
$$G_{2k-1} := G(q_k^{(1)}, q_{k-1}^{(2)}) \quad (k \ge 1), \qquad G_{2k} := G(q_k^{(1)}, q_k^{(2)}) \quad (k \ge 1), \tag{1.1}$$
and define the half-step increments (for $k \ge 1$)
$$s_{k-1} := q_{k-1}^{(2)} - q_k^{(2)} = x_k^{(2)} - x_k^{(1)}, \qquad w_k := q_{k+1}^{(1)} - q_k^{(1)} = x_k^{(2)} - x_{k+1}^{(1)}. \tag{1.2}$$
Note that $G_{2N+1} = F(q_N^{(2)}) - F^*$ where $F(q^{(2)}) := \min_{q^{(1)}} \Phi(q^{(1)}, q^{(2)}) = f(q^{(2)}) + \sigma_{C_2}(q^{(2)})$ with $f(q^{(2)}) := \frac{1}{2}\|x_0 - q^{(2)}\|^2 - \frac{1}{2}\mathrm{dist}^2(x_0 - q^{(2)}, C_1)$, which is convex and $1$-smooth ($\nabla f(q^{(2)}) = -P_{C_1}(x_0 - q^{(2)})$ is $1$-cocoercive by firm nonexpansiveness of $P_{C_1}$). Thus $m = 2$ Dykstra is algebraically isomorphic to composite proximal gradient descent $q_{k+1}^{(2)} = \mathrm{prox}_{\sigma_{C_2}}(q_k^{(2)} - \nabla f(q_k^{(2)}))$ with step size $\gamma = 1$.

### Theorem 1 (Exact $m = 2$ Worst-Case Rates, Strict Separation from General Composite PGD, Primal-Only Residual Rate, and General-$m$ Rate)
Let $C_1, \dots, C_m \subseteq \mathcal{H}$ be closed convex sets with $C = \bigcap_{i=1}^m C_i \neq \emptyset$ and $x^\star = P_C(x_0)$.

**(a) Exact Zero-Gap Half-Step Dual-Gap Rate & Tightened Primal-Error Rate ($m = 2$).**
Suppose $m = 2$ and $(q^{\star(1)}, q^{\star(2)})$ is a dual optimum ($q^{\star(i)} \in N_{C_i}(x^\star)$, $q^{\star(1)} + q^{\star(2)} = x_0 - x^\star$). Set $e_k := q_k^{(1)} - q^{\star(1)}$ and $d_k := q_k^{(2)} - q^{\star(2)}$. Then:
1. *(Exact Substep Norm Monotonicity)* For every $k \ge 1$,
   $$\|s_{k-1}\| \ge \|w_k\| \ge \|s_k\|, \qquad\text{so}\qquad \|s_0\| \ge \|w_1\| \ge \|s_1\| \ge \|w_2\| \ge \dots \tag{1.3}$$
2. *(Exact Full-Cycle and Half-Cycle Potential Identities)* For every $N \ge 1$,
   $$4N\, G(q_N^{(1)}, q_N^{(2)}) + \|e_N + N s_{N-1}\|^2 + N\|x_N^{(2)} - x^\star\|^2 + \sum_{k=1}^{N-1}\|x_k^{(2)} - x^\star\|^2 \;\le\; \|q^{\star(2)}\|^2, \tag{1.4}$$
   $$(4N + 2)\, G(q_{N+1}^{(1)}, q_N^{(2)}) + \|e_{N+1} + N w_N\|^2 + N\|x_N^{(2)} - x^\star\|^2 + \sum_{k=1}^N \|x_k^{(2)} - x^\star\|^2 \;\le\; \|q^{\star(2)}\|^2. \tag{1.5}$$
   Consequently, for every half-step $T \ge 1$,
   $$\sup_{\mathcal{H},\, C_1, C_2,\, x_0:\, q^{\star(2)} \neq 0} \frac{G_T}{\|q^{\star(2)}\|^2} \;=\; \frac{1}{2T} \qquad \left(\text{exact } \frac{1}{4N} \text{ at } T = 2N,\; \text{exact } \frac{1}{4N+2} \text{ at } T = 2N+1,\; \text{with } T=1 \text{ from (1.13)}\right), \tag{1.6}$$
   attained identically with zero gap on $\mathcal{H} = \mathbb{R}$, $C_1 = (-\infty, \frac{1}{T}]$, $C_2 = \{0\}$, $x_0 = 1$ (where $x^\star = 0$, $q^{\star(1)} = 0$, $q^{\star(2)} = 1$, and $G_T = \frac{1}{2T}$). Moreover, for $F(q_N^{(2)}) - F^* = G_{2N+1}$ ($N \ge 1$), Dykstra's exact rate $\frac{\|q^{\star(2)}\|^2}{4N+2}$ **strictly beats** the exact worst-case rate $\frac{\|q_0 - q^\star\|^2}{4N}$ of general $1$-smooth convex composite proximal gradient descent (upper bound in Teboulle & Vaisbourd 2023, `doi:10.1007/s10107-022-01899-0`; matching lower witness $f \equiv 0$, $g(q) = \frac{1}{2N}|q - 1|$, $q_0 = 0$) because, after translating coordinates by $-x^\star$ (which leaves all dual iterates $q_k^{(i)}$, primal errors $x_k^{(i)} - x^\star$, and dual gaps $G_T$ invariant and places $0 \in C_1 \cap C_2$), Dykstra's shifted support-function dual satisfies $g(q) = \sigma_{C_2 - x^\star}(q) \ge 0$ with $g(q_0^{(2)}) = g(0) = 0 = g(q^{\star(2)}) = \min g$.
3. *(Tightened Primal-Error Rate)* Combining $4N G_{2N} \ge 2N\|x_N^{(2)} - x^\star\|^2$ with the $+N\|x_N^{(2)} - x^\star\|^2$ term in (1.4) yields
   $$\|x_N^{(2)} - x^\star\|^2 \;\le\; \frac{\|q^{\star(2)}\|^2}{3N} \qquad \forall\, N \ge 1. \tag{1.7}$$

**(b) Universal Primal-Only Last-Iterate Feasibility Residual Rate & Slow-Rate Impossibility ($m = 2$).**
Without any dual-optimum assumption:
1. For every $N \ge 1$,
   $$\|x_N^{(2)} - x_N^{(1)}\|^2 \;\le\; \frac{\|x_0 - x^\star\|^2}{2N - 1}, \tag{1.8}$$
   which is exact at $N = 1$ (attained on $C_1 = \mathbb{R}$, $C_2 = (-\infty, 0]$, $x_0 = 1$) and matched asymptotically up to the factor $e$ as $N \to \infty$ (with exact finite-$N$ ratio $(1 - \frac{1}{2N})^{-2N} \in (e, 4]$ decreasing monotonically from $4$ at $N = 1$ to $e$ as $N \to \infty$) on two lines at angle $\theta_N$ with $\cos^2\theta_N = \frac{2N-1}{2N}$, yielding $\|x_N^{(2)} - x_N^{(1)}\|^2 / \|x_0 - x^\star\|^2 = \frac{(2N-1)^{2N-1}}{(2N)^{2N}} \sim \frac{1}{2eN}$.
2. *(Primal-Only Slow-Rate Impossibility — cf. Bauschke–Deutsch–Hundal 2009, `arXiv:0710.2387`, via affine equivalence, and Pinto 2025, `arXiv:2306.09791`)* For every fixed $N \ge 1$ and every $\varepsilon \in (0, 1)$, there exist two closed lines $C_1, C_2 \subseteq \mathbb{R}^2$ and $x_0 \in C_2 \setminus \{0\}$ (with rational cosine $c = \frac{t^2 - 1}{t^2 + 1} \in (0, 1)$, $s = \frac{2t}{t^2 + 1}$ for integer $t \ge 2$) such that
   $$\frac{\|x_N^{(2)} - x^\star\|^2}{\|x_0 - x^\star\|^2} = c^{4N} > 1 - \varepsilon, \qquad \text{while}\qquad \frac{\|q^{\star(2)}\|^2}{\|x_0 - x^\star\|^2} = \frac{1}{1 - c^2} \to \infty \quad (c \uparrow 1). \tag{1.9}$$
   Hence no universal $o(1)$ rate on $\|x_N^{(2)} - x^\star\|^2 / \|x_0 - x^\star\|^2$ can exist independent of the dual radius.

**(c) General $m \ge 2$ Dual-Gap Rate.**
For any $m \ge 2$ closed convex sets with a dual optimum $q^\star$ *(a genuine qualification: e.g., for the horizontal axis and the epigraph of $u \mapsto u^2$ meeting only at $(0, 0)$ with $x_0 = (1, 0)$, the normal-cone sum at $(0, 0)$ is vertical and cannot contain $x_0 - x^\star$)* and finite dual trajectory radius $R_m := \sup_{k \ge 1} \left(\sum_{i=1}^{m-1}\|q_k^{(i)} - q^{\star(i)}\|^2\right)^{1/2} < \infty$, set $M_m := \max\!\big(2 m(m - 1) R_m^2,\; G(q_0)\big)$. Then
$$G(q_N) \;\le\; \frac{M_m}{N + 1} \qquad \forall\, N \ge 0. \tag{1.10}$$

*Proof of Theorem 1.*
**Part (a.1):** Since $q_k^{(1)} \in N_{C_1}(x_k^{(1)})$ and $q_{k+1}^{(1)} \in N_{C_1}(x_{k+1}^{(1)})$, monotonicity of $N_{C_1}$ gives
$$0 \le \langle q_{k+1}^{(1)} - q_k^{(1)},\, x_{k+1}^{(1)} - x_k^{(1)} \rangle = \langle w_k,\, (x_{k+1}^{(1)} - x_k^{(2)}) + (x_k^{(2)} - x_k^{(1)}) \rangle = \langle w_k,\, s_{k-1} - w_k \rangle.$$
Hence $\|w_k\|^2 \le \langle w_k, s_{k-1} \rangle \le \|w_k\|\|s_{k-1}\|$, so $\|w_k\| \le \|s_{k-1}\|$. Similarly, since $q_k^{(2)} \in N_{C_2}(x_k^{(2)})$ and $q_{k+1}^{(2)} \in N_{C_2}(x_{k+1}^{(2)})$,
$$0 \le \langle q_{k+1}^{(2)} - q_k^{(2)},\, x_{k+1}^{(2)} - x_k^{(2)} \rangle = \langle -s_k,\, (x_{k+1}^{(2)} - x_{k+1}^{(1)}) + (x_{k+1}^{(1)} - x_k^{(2)}) \rangle = \langle -s_k,\, s_k - w_k \rangle,$$
so $\|s_k\|^2 \le \langle s_k, w_k \rangle \le \|s_k\|\|w_k\|$, giving $\|s_k\| \le \|w_k\|$. This proves (1.3).

**Part (a.2):** Write $S_{1,k} := \sigma_{C_1}(q_k^{(1)}) - \langle q_k^{(1)}, x^\star \rangle = \langle q_k^{(1)}, x_k^{(1)} - x^\star \rangle \ge 0$ and $S_{2,k} := \sigma_{C_2}(q_k^{(2)}) - \langle q_k^{(2)}, x^\star \rangle = \langle q_k^{(2)}, x_k^{(2)} - x^\star \rangle \ge 0$ (with $S_{2,0} = 0$). Note that $x_k^{(1)} - x^\star = -(e_k + d_{k-1})$ and $x_k^{(2)} - x^\star = -(e_k + d_k)$. Because $x_k^{(1)} \in C_1$ and $q^{\star(1)} \in N_{C_1}(x^\star)$, we have $\langle q^{\star(1)}, x_k^{(1)} - x^\star \rangle \le 0$, hence
$$S_{1,k} \le \langle q_k^{(1)} - q^{\star(1)},\, x_k^{(1)} - x^\star \rangle = -\langle e_k + d_{k-1},\, e_k \rangle \qquad (k \ge 1). \tag{1.11}$$
Similarly, for $k \ge 1$, $\langle q^{\star(2)}, x_k^{(2)} - x^\star \rangle \le 0$, hence
$$S_{2,k} \le \langle q_k^{(2)} - q^{\star(2)},\, x_k^{(2)} - x^\star \rangle = -\langle e_k + d_k,\, d_k \rangle \qquad (k \ge 1). \tag{1.12}$$
We now derive three exact variational inequalities:
- *(Base $T = 1$)* Using $S_{2,0} = 0$ and (1.11) at $k = 1$,
  $$2 G_1 = \|e_1 + d_0\|^2 + 2 S_{1,1} \le \|e_1 + d_0\|^2 - 2\langle e_1 + d_0, e_1 \rangle = \|d_0\|^2 - \|e_1\|^2. \tag{1.13}$$
- *(Odd step $T = 2k + 1$, $k \ge 1$)* Using (1.11) at $k + 1$ and (1.12) at $k$,
  $$2 G_{2k+1} = \|e_{k+1} + d_k\|^2 + 2 S_{1,k+1} + 2 S_{2,k} \le \|e_{k+1} + d_k\|^2 - 2\langle e_{k+1} + d_k, e_{k+1} \rangle - 2\langle e_k + d_k, d_k \rangle$$
  $$= -\|e_{k+1}\|^2 - \|d_k\|^2 - 2\langle e_k, d_k \rangle = \|e_k\|^2 - \|e_{k+1}\|^2 - \|e_k + d_k\|^2. \tag{1.14}$$
  Moreover, substituting $e_k = e_{k+1} - w_k$ into $\|e_k\|^2 - \|e_{k+1}\|^2$ gives
  $$2 G_{2k+1} \le -2\langle e_{k+1}, w_k \rangle + \|w_k\|^2 - \|x_k^{(2)} - x^\star\|^2. \tag{1.15}$$
- *(Even step $T = 2k$, $k \ge 1$)* Using (1.11) and (1.12) at $k$, and substituting $d_{k-1} = d_k + s_{k-1}$,
  $$2 G_{2k} = \|e_k + d_k\|^2 + 2 S_{1,k} + 2 S_{2,k} \le \|e_k + d_k\|^2 - 2\langle e_k + d_{k-1}, e_k \rangle - 2\langle e_k + d_k, d_k \rangle$$
  $$= -\|e_k\|^2 - \|d_k\|^2 - 2\langle d_k + s_{k-1}, e_k \rangle = -2\langle s_{k-1}, e_k \rangle - \|x_k^{(2)} - x^\star\|^2. \tag{1.16}$$

*Proof of (1.4) (Even $T = 2N$):* Summing (1.13) and (1.14) for $k = 1, \dots, N - 1$ telescopes $\|e_k\|^2$ to give
$$2\sum_{j=0}^{N-1} G_{2j+1} + \|e_N\|^2 + \sum_{k=1}^{N-1} \|x_k^{(2)} - x^\star\|^2 \;\le\; \|d_0\|^2 = \|q^{\star(2)}\|^2.$$
By Lemma 0.1(3) and substep monotonicity (1.3), for every $0 \le j \le N - 1$ there are $2(N - 1 - j) + 1$ half-steps between $G_{2j+1}$ and $G_{2N}$, each dropping $G$ by at least $\frac{1}{2}\|s_{N-1}\|^2$, so
$$2\big(G_{2j+1} - G_{2N}\big) \;\ge\; \big(2(N - 1 - j) + 1\big)\|s_{N-1}\|^2.$$
Summing over $j = 0, \dots, N - 1$ uses $\sum_{j=0}^{N-1}(2(N - 1 - j) + 1) = N^2$, yielding
$$2N\, G_{2N} + N^2 \|s_{N-1}\|^2 + \|e_N\|^2 + \sum_{k=1}^{N-1} \|x_k^{(2)} - x^\star\|^2 \;\le\; \|q^{\star(2)}\|^2.$$
Adding $N$ times (1.16) at $k = N$ ($2N\, G_{2N} \le -2N\langle s_{N-1}, e_N \rangle - N\|x_N^{(2)} - x^\star\|^2$) completes the exact square $\|e_N\|^2 + 2N\langle s_{N-1}, e_N \rangle + N^2\|s_{N-1}\|^2 = \|e_N + N s_{N-1}\|^2$, proving (1.4).

*Proof of (1.5) (Odd $T = 2N + 1$):* Summing (1.13) and (1.14) for $k = 1, \dots, N$ yields
$$2\sum_{j=0}^{N} G_{2j+1} + \|e_{N+1}\|^2 + \sum_{k=1}^{N} \|x_k^{(2)} - x^\star\|^2 \;\le\; \|q^{\star(2)}\|^2.$$
By Lemma 0.1(3) and (1.3), $2(G_{2j+1} - G_{2N+1}) \ge 2(N - j)\|w_N\|^2$ for each $0 \le j \le N$, and $\sum_{j=0}^{N} 2(N - j) = N(N + 1)$, so
$$(2N + 2)\, G_{2N+1} + N(N + 1)\|w_N\|^2 + \|e_{N+1}\|^2 + \sum_{k=1}^{N}\|x_k^{(2)} - x^\star\|^2 \;\le\; \|q^{\star(2)}\|^2.$$
Adding $N$ times (1.15) at $k = N$ ($2N\, G_{2N+1} \le -2N\langle e_{N+1}, w_N \rangle + N\|w_N\|^2 - N\|x_N^{(2)} - x^\star\|^2$) cancels $N\|w_N\|^2$ from $N(N+1)\|w_N\|^2$ to leave $N^2\|w_N\|^2$, completing the exact square $\|e_{N+1} + N w_N\|^2$ and proving (1.5).

*Sharpness of (1.6):* Set $\mathcal{H} = \mathbb{R}$, $b := \frac{1}{T}$, $C_1 = (-\infty, b]$, $C_2 = \{0\}$, $x_0 = 1$. Then $C = \{0\}$, $x^\star = 0$, $q^{\star(1)} = 0$, $q^{\star(2)} = 1$. By induction for $1 \le k \le \lfloor T/2 \rfloor$, $x_k^{(1)} = b$, $q_k^{(1)} = 1 - k b$, $x_k^{(2)} = 0$, $q_k^{(2)} = k b$, since $x_{k-1}^{(2)} + q_{k-1}^{(1)} = 1 - (k-1)b \ge b$ whenever $k b \le 1$.
- If $T = 2N$: $G_{2N} = \frac{1}{2}\cdot 0^2 + b(1 - N b) + 0 = \frac{1}{2N}\cdot\frac{1}{2} = \frac{1}{4N} = \frac{1}{2T}$.
- If $T = 2N + 1$ ($N \ge 0$): at half-step $2N+1$, $x_{N+1}^{(1)} = P_{C_1}(1 - N b) = b$ (since $1 - N b = \frac{N+1}{2N+1} \ge \frac{1}{2N+1} = b$, with equality at $N = 0$), $q_{N+1}^{(1)} = 1 - (N+1)b = \frac{N}{2N+1}$, so $G_{2N+1} = \frac{1}{2} b^2 + b(1 - (N+1)b) = \frac{1}{2(2N+1)^2} + \frac{N}{(2N+1)^2} = \frac{2N+1}{2(2N+1)^2} = \frac{1}{4N+2} = \frac{1}{2T}$.

For general composite PGD with $f \equiv 0$, $g(q) = \frac{1}{2N}|q - 1|$, $q_0 = 0$, $q^\star = 1$, each step yields $q_k = \mathrm{prox}_g(q_{k-1}) = \frac{k}{2N}$ ($k \le N$), so $F(q_N) - F^* = \frac{1}{2N}(1 - \frac{1}{2}) = \frac{1}{4N} > \frac{1}{4N+2}$.

**Part (a.3):** By Lemma 0.1(2), $4N G_{2N} \ge 2N \|x_N^{(2)} - x^\star\|^2$. Substituting into (1.4) gives $(2N + N)\|x_N^{(2)} - x^\star\|^2 \le \|q^{\star(2)}\|^2$, proving (1.7).

**Part (b):** From Lemma 0.1(4) with $p = x^\star$ and $r = 2$,
$$\|x_1^{(1)} - x_0\|^2 + \sum_{k=1}^N \|s_{k-1}\|^2 + \sum_{k=1}^{N-1} \|w_k\|^2 + \|x_N^{(2)} - x^\star\|^2 \;\le\; \|x_0 - x^\star\|^2.$$
By substep monotonicity (1.3), each of the $2N - 1$ terms $\|s_0\|^2, \|w_1\|^2, \dots, \|s_{N-1}\|^2$ is at least $\|s_{N-1}\|^2 = \|x_N^{(2)} - x_N^{(1)}\|^2$, proving (1.8). On two lines $C_1 = \mathrm{span}\{(1, 0)\}$, $C_2 = \mathrm{span}\{(c, s)\}$ ($c^2 + s^2 = 1$, $c, s > 0$) with $x_0 = (c, s) \in C_2$, Dykstra coincides with MAP (Theorem 3(a)), giving $\|x_N^{(1)}\| = c^{2N-1}$, $\|x_N^{(2)}\| = c^{2N}$, $\|x_N^{(2)} - x_N^{(1)}\|^2 = c^{4N-2}(1 - c^2)$, and $q^{\star(2)} = \frac{1}{s}(s, -c)$ with $\|q^{\star(2)}\|^2 = \frac{1}{s^2} = \frac{1}{1 - c^2}$. Setting $c^2 = \frac{2N-1}{2N}$ maximizes $c^{4N-2}(1 - c^2)$ at $\frac{(2N-1)^{2N-1}}{(2N)^{2N}}$; letting $c = \frac{t^2 - 1}{t^2 + 1} \uparrow 1$ as $t \to \infty$ yields (1.9).

**Part (c):** For general $m \ge 2$, using $q_k^{(i)} \in N_{C_i}(x_k^{(i)})$ and $q^{\star(i)} \in N_{C_i}(x^\star)$, we have $\sigma_{C_i}(q_k^{(i)}) - \langle q_k^{(i)}, x^\star \rangle \le \langle x_k^{(i)} - x^\star, q_k^{(i)} - q^{\star(i)} \rangle$. Summing over $i = 1, \dots, m$ and using $\sum_{i=1}^m (q_k^{(i)} - q^{\star(i)}) = -(x_k^{(m)} - x^\star)$ gives
$$G(q_k) \le \frac{1}{2}\|x_k^{(m)} - x^\star\|^2 + \sum_{i=1}^m \langle x_k^{(i)} - x^\star, q_k^{(i)} - q^{\star(i)} \rangle = -\frac{1}{2}\|x_k^{(m)} - x^\star\|^2 + \sum_{i=1}^{m-1} \langle x_k^{(i)} - x_k^{(m)}, q_k^{(i)} - q^{\star(i)} \rangle.$$
If $R_m = 0$, then $q_k^{(i)} = q^{\star(i)}$ for all $i \le m - 1$ and $k \ge 1$, so the preceding inequality immediately gives $0 \le G(q_k) \le -\frac{1}{2}\|x_k^{(m)} - x^\star\|^2 \le 0$, hence $G(q_k) = 0 \le \frac{M_m}{k+1}$ for every $k \ge 1$ (and $G(q_0) \le M_m$ at $N = 0$). Assume now $R_m > 0$. Since $x_k^{(i)} - x_k^{(m)} = \sum_{j=i+1}^m (q_k^{(j)} - q_{k-1}^{(j)})$, Cauchy-Schwarz gives $\|x_k^{(i)} - x_k^{(m)}\|^2 \le (m - i)\sum_{j=i+1}^m \|q_k^{(j)} - q_{k-1}^{(j)}\|^2$. Summing over $i = 1, \dots, m - 1$ yields
$$\sum_{i=1}^{m-1}\|x_k^{(i)} - x_k^{(m)}\|^2 \le \sum_{j=2}^m \left(\sum_{i=1}^{j-1}(m - i)\right) \|q_k^{(j)} - q_{k-1}^{(j)}\|^2 \le \frac{m(m - 1)}{2}\sum_{j=1}^m \|q_k^{(j)} - q_{k-1}^{(j)}\|^2,$$
since $\sum_{i=1}^{j-1}(m - i) \le \sum_{i=1}^{m-1}(m - i) = \frac{m(m-1)}{2}$ for all $2 \le j \le m$. Applying Cauchy-Schwarz again gives $G(q_k)^2 \le \frac{m(m-1)}{2} R_m^2 \sum_{j=1}^m \|q_k^{(j)} - q_{k-1}^{(j)}\|^2$. Combining with Lemma 0.1(3) summed over cycle $k$, $G(q_{k-1}) - G(q_k) \ge \frac{1}{2}\sum_{j=1}^m \|q_k^{(j)} - q_{k-1}^{(j)}\|^2$, yields
$$G(q_{k-1}) - G(q_k) \ge c\, G(q_k)^2, \qquad c := \frac{1}{m(m - 1) R_m^2}.$$
We now prove $G(q_N) \le \frac{M_m}{N+1}$ by induction on $N \ge 0$. Base $N = 0$: $G(q_0) \le M_m$ by definition. Step $N - 1 \to N$ ($N \ge 1$): if $G(q_N) > \frac{M_m}{N+1}$, then since $c M_m \ge 2$,
$$G(q_{N-1}) \ge G(q_N) + c G(q_N)^2 > \frac{M_m}{N+1} + \frac{2 M_m}{(N+1)^2} = M_m \frac{N + 3}{(N+1)^2} \ge \frac{M_m}{N},$$
because $N(N + 3) - (N + 1)^2 = N - 1 \ge 0$ for every $N \ge 1$, contradicting the induction hypothesis. $\square$

---

## 2. Theorem 2: Exact Non-Monotonicity Rebound Ceilings and Full-Cycle Monotonicity Dichotomy

Unlike MAP, Dykstra's algorithm is not Fejér-monotone step-to-step (Bauschke & Borwein 1996; Kohlenbach & Pinto 2023). Theorem 2 establishes the exact quantitative limits of this non-monotonicity and proves a sharp geometric dichotomy separating monotone from non-monotone constraint families.

### Theorem 2 (Global Ceiling, Exact $1/2$ Substep Rebound Ceiling, and Full-Cycle Dichotomy)
*(The energy identity (0.5) and arbitrary-$p$ global ceiling in Part (a) also appear in normal-cone form in Pinto, `arXiv:2306.09791`, Lemma 3.3 eqs. (6)–(7) at $n = 0$; ordinary Fejér non-monotonicity is noted in Bauschke & Borwein 1996 and Kohlenbach & Pinto, `arXiv:2310.06528`; two-halfspace analysis connects to Deutsch & Hundal 1994. Below we adopt the extended-real convention $c/0 := +\infty$ for $c > 0$ when reporting relative overshoot ratios.)*

**(a) Exact Global Ceiling from $x_0$ (All $m \ge 2$).**
For every $m \ge 2$, every family of closed convex sets $C_1, \dots, C_m \subseteq \mathcal{H}$, every $p \in C$, and every fixed substep $(k, i)$,
$$\|x_k^{(i)} - p\| \;\le\; \|x_0 - p\|, \qquad \text{and}\qquad \sup_{\mathcal{H},\, C_1,\dots,C_m,\, x_0 \neq x^\star} \frac{\|x_k^{(i)} - x^\star\|}{\|x_0 - x^\star\|} = 1. \tag{2.1}$$

**(b) Exact Universal Substep Non-Monotonicity Rebound Ceiling ($m = 2$, All Substeps $t \ge 1$).**
Let $x_0 \neq x^\star$, and let $z_0 = x_0$, $z_1 = x_1^{(1)}$, $z_2 = x_1^{(2)}$, $z_3 = x_2^{(1)}$, $z_4 = x_2^{(2)}, \dots$ denote the sequential substep iterates of $m = 2$ Dykstra. Then:
1. At $t = 1$ ($x_1^{(1)} \to x_1^{(2)}$): $\|z_2 - x^\star\| \le \|z_1 - x^\star\|$ (zero rebound).
2. At $t = 2$ ($x_1^{(2)} \to x_2^{(1)}$):
   $$\frac{\|z_3 - x^\star\| - \|z_2 - x^\star\|}{\|x_0 - x^\star\|} \;\le\; \frac{1}{2}. \tag{2.2}$$
3. For every $t \ge 3$:
   $$\frac{\|z_{t+1} - x^\star\| - \|z_t - x^\star\|}{\|x_0 - x^\star\|} \;\le\; \frac{1}{\sqrt{t + 1}} \;\le\; \frac{1}{2}. \tag{2.3}$$
4. *(Zero-Gap Sharpness & Infinite Relative Overshoot)* Across all substeps $t \ge 1$,
   $$\sup_{t \ge 1} \sup_{\mathcal{H},\, C_1, C_2,\, x_0 \neq x^\star} \frac{\|z_{t+1} - x^\star\| - \|z_t - x^\star\|}{\|x_0 - x^\star\|} \;=\; \frac{1}{2}, \tag{2.4}$$
   attained identically at $t = 2$ on $\mathcal{H} = \mathbb{R}$, $C_1 = (-\infty, 1]$, $C_2 = (-\infty, 0]$, $x_0 = 2$ ($x^\star = 0$), where $z_1 = 1$, $z_2 = 0 = x^\star$, $z_3 = 1$, giving $\frac{\|z_3 - x^\star\| - \|z_2 - x^\star\|}{\|x_0 - x^\star\|} = \frac{1 - 0}{2} = \frac{1}{2}$ and $\frac{\|z_3 - x^\star\|}{\|z_2 - x^\star\|} = +\infty$.

**(c) Exact Full-Cycle Primal-Distance Monotonicity Dichotomy.**
Consider the full-cycle distance sequence $d_k := \|x_k^{(m)} - x^\star\|$ ($k \ge 0$).
1. *(Affine Subspaces, All $m \ge 2$)* For any $m \ge 2$ closed affine subspaces $C_i = a_i + U_i \subseteq \mathcal{H}$, $\|x_k^{(i)} - p\|$ is monotonically non-increasing at every substep and every cycle for every $p \in C$.
2. *(Two Closed Halfspaces, Arbitrary Hilbert Space)* For any $m = 2$ closed halfspaces $H_1, H_2 \subseteq \mathcal{H}$ with $H_1 \cap H_2 \neq \emptyset$ and any $x_0 \in \mathcal{H}$, the full-cycle distance $d_k = \|x_k^{(2)} - x^\star\|$ is **always monotonically non-increasing**: $d_{k+1} \le d_k$ for all $k \ge 0$ (even though substep $x_1^{(2)} \to x_2^{(1)}$ can rebound by up to $\frac{1}{2}\|x_0 - x^\star\|$).
3. *(Three Closed Halfspaces in $\mathbb{R}^2$ — Infinite-Ratio Full-Cycle Rebound)* For $m = 3$ closed halfspaces $C_1 = \{x_2 \le 1\}$, $C_2 = \{s x_1 + c x_2 \le 0\}$, $C_3 = \{x_2 \le 0\}$ ($c^2 + s^2 = 1$, $c, s > 0$) with $x_0 = (s/c, 2)$ ($x^\star = (0, 0)$), cycle 1 hits $x_1^{(3)} = (0, 0) = x^\star$ ($d_1 = 0$), while cycle 2 rebounds to $x_2^{(3)} = (-c s, 0)$ ($d_2 = c s > 0$, giving $d_2 / d_1 = +\infty$).
4. *(Two Closed Convex Polytopes in $\mathbb{R}^2$ — Infinite-Ratio Full-Cycle Rebound)* For $m = 2$ closed convex polytopes $C_1 = \{z \in \mathbb{R}^2 : |z_1 + 1| + |z_2 - 4| \le 5\}$ ($\ell_1$-diamond) and $C_2 = [0, 3] \times [-1, 2]$ ($\ell_\infty$-box) with $x_0 = (-3, -1)$ ($x^\star = (0, 0)$, $d_0 = \sqrt{10}$), cycle 1 hits $x_1^{(2)} = (0, 0) = x^\star$ ($d_1 = 0$), while cycle 2 rebounds to $x_2^{(2)} = (0, -1)$ ($d_2 = 1$, giving $d_2 / d_1 = +\infty$ and $(d_2 - d_1)/d_0 = 1/\sqrt{10}$).

*Proof of Theorem 2.*
**Part (a):** Immediate from Lemma 0.1(4) equation (0.5). Equality $= 1$ is attained at $(k, i) = (1, 1)$ whenever $x_0 \in C_1 \setminus C_2$; for any fixed substep $(k, i)$ and any $m \ge 2$, taking two closed lines in $\mathbb{R}^2$ at angle $\theta \to 0^+$ (and appending $m - 2$ copies of $\mathcal{H}$ when $m > 2$) with $x_0 \in C_2 \setminus \{0\}$ yields $\|x_k^{(i)} - x^\star\| / \|x_0 - x^\star\| = (\cos\theta)^{2k - 1 + \mathbf{1}_{i \ge 2}} \to 1$, proving $\sup = 1$ at every fixed $(k, i)$.

**Part (b):**
1. Since $q_0^{(2)} = 0$, $z_2 = P_{C_2}(z_1)$ and $x^\star \in C_2$, firm nonexpansiveness of $P_{C_2}$ gives $\|z_2 - x^\star\| \le \|z_1 - x^\star\|$.
2. Let $R := \|x_0 - x^\star\| > 0$, $a := \|z_2 - x^\star\| \in [0, R]$ (using $a \le R$ from Part (a)), and $D := \|z_3 - x^\star\| - \|z_2 - x^\star\|$. If $D \le 0$, (2.2) holds trivially; assume $D > 0$. By triangle inequality and $a \le R$, $\|z_3 - z_2\| \ge D$ and $\|z_0 - z_2\| \ge R - a \ge 0$, whence $\|z_1 - z_0\|^2 + \|z_2 - z_1\|^2 \ge \frac{1}{2}\|z_2 - z_0\|^2 \ge \frac{1}{2}(R - a)^2$ by Cauchy-Schwarz. Substituting into Lemma 0.1(4) at $(N, r) = (2, 1)$ ($z_3 = x_2^{(1)}$) gives
   $$(a + D)^2 + D^2 + \frac{1}{2}(R - a)^2 \;\le\; \|z_3 - x^\star\|^2 + \|z_3 - z_2\|^2 + \|z_1 - z_0\|^2 + \|z_2 - z_1\|^2 \;\le\; R^2.$$
   Multiplying by $2$ and rearranging yields the exact algebraic identity
   $$0 \;\ge\; 3 a^2 + 4 a D + 4 D^2 - 2 a R - R^2 \;=\; 3 a^2 + 2 a (2 D - R) + (2 D - R)(2 D + R). \tag{2.5}$$
   If $2 D > R$, then every term on the right-hand side of (2.5) is nonnegative and $(2 D - R)(2 D + R) > 0$, a contradiction. Hence $D \le \frac{1}{2} R$, proving (2.2).
3. For $t \ge 3$, assume $D_t := \|z_{t+1} - x^\star\| - \|z_t - x^\star\| > 0$. Then $\|z_{t+1} - x^\star\| \ge D_t$ and $\|z_{t+1} - z_t\| \ge D_t$. By substep monotonicity (1.3), all $t$ consecutive step norms $\|z_2 - z_1\|, \|z_3 - z_2\|, \dots, \|z_{t+1} - z_t\|$ are at least $\|z_{t+1} - z_t\| \ge D_t$. Plugging into Lemma 0.1(4) yields $(t + 1) D_t^2 \le \|z_{t+1} - x^\star\|^2 + \sum_{j=1}^t \|z_{j+1} - z_j\|^2 \le R^2$, proving (2.3).
4. On $C_1 = (-\infty, 1]$, $C_2 = (-\infty, 0]$, $x_0 = 2$: $z_1 = 1$, $q_1^{(1)} = 1$, $z_2 = 0 = x^\star$, $q_1^{(2)} = 1$, $z_3 = P_{C_1}(0 + 1) = 1$, attaining (2.4) with equality.

**Part (c):**
1. Follows from Theorem 3(a) (Dykstra $\equiv$ MAP on affine subspaces) and firm nonexpansiveness of every $P_{C_i}$.
2. Let $H_1 = \{x : \langle a_1, x \rangle \le b_1\}$ and $H_2 = \{x : \langle a_2, x \rangle \le b_2\}$ with unit normals $\|a_1\| = \|a_2\| = 1$. If $a_1 = \pm a_2$ (parallel/antiparallel halfspaces), Dykstra reduces to a 1D problem where $x_k^{(2)} = x^\star$ for all $k \ge 1$ (since $q_k^{(1)}, q_k^{(2)}$ are collinear with $a_1$, so at cycle $k=1$ either $x_1^{(2)} = x^\star$ directly or $x_1^{(2)} \in H_1 \cap H_2$ is already optimal). Assume $c := \langle a_1, a_2 \rangle \in (-1, 1)$. For every $k \ge 1$, $q_k^{(1)} = t_{1,k} a_1$ and $q_k^{(2)} = t_{2,k} a_2$ with scalars $t_{1,k}, t_{2,k} \ge 0$ satisfying
   $$t_{1,k} = \max(r_1 - c\, t_{2,k-1}, 0), \qquad t_{2,k} = \max(r_2 - c\, t_{1,k}, 0), \qquad r_i := \langle a_i, x_0 \rangle - b_i,$$
   with $t_{1,0} = t_{2,0} = 0$, and $x_k^{(2)} = x_0 - t_{1,k} a_1 - t_{2,k} a_2$. Let $t_1^\star, t_2^\star \ge 0$ be the unique dual optimum ($x^\star = x_0 - t_1^\star a_1 - t_2^\star a_2$, $t_2^\star = \max(r_2 - c t_1^\star, 0)$). Define $\phi(u) := \max(r_1 - c \max(r_2 - c u, 0), 0)$, so $t_{1,k+1} = \phi(t_{1,k})$ and $\phi(t_1^\star) = t_1^\star$. Observe that for BOTH $c \ge 0$ (composition of two non-increasing functions) and $c < 0$ (composition of two non-decreasing functions), $\phi$ is **monotonically non-decreasing** on $\mathbb{R}$, and is a $c^2$-contraction ($|\phi(u) - \phi(v)| \le c^2|u - v|$). Therefore the sequence $\{t_{1,k}\}_{k \ge 1}$ is **monotone** and never crosses $t_1^\star$: either $t_{1,1} \le t_{1,2} \le \dots \le t_1^\star$ or $t_{1,1} \ge t_{1,2} \ge \dots \ge t_1^\star$.
   Now consider the continuous piecewise-quadratic function $g(u) := \|(u - t_1^\star) a_1 + (\max(r_2 - c u, 0) - t_2^\star) a_2\|^2$, so $d_k^2 = g(t_{1,k})$ for all $k \ge 1$ (and $d_1 \le d_0$ by Part (a)). We show $g$ is non-increasing on $(-\infty, t_1^\star]$ and non-decreasing on $[t_1^\star, \infty)$:
   - In the degenerate case $c = 0$ and $r_2 = 0$, we have $\max(r_2 - c u, 0) \equiv 0$ and $t_2^\star = 0$, so $g(u) = (u - t_1^\star)^2$ directly.
   - Otherwise, $\{u \in \mathbb{R} : r_2 - c u = 0\}$ contains at most one point, so continuity of $g$ reduces monotonicity to the two open regions:
     - On $\{u : r_2 - c u > 0\}$, writing $r_2 - c u - t_2^\star = (r_2 - c t_1^\star - t_2^\star) - c(u - t_1^\star)$ and using $\langle a_1 - c a_2, a_2 \rangle = 0$ gives the orthogonal decomposition
       $$g(u) = (1 - c^2)(u - t_1^\star)^2 + (r_2 - c t_1^\star - t_2^\star)^2,$$
       whose derivative $g'(u) = 2(1 - c^2)(u - t_1^\star)$ has the exact sign of $(u - t_1^\star)$.
     - On $\{u : r_2 - c u < 0\}$, $g(u) = (u - t_1^\star)^2 - 2 c t_2^\star (u - t_1^\star) + (t_2^\star)^2$, with $g'(u) = 2(u - t_1^\star) - 2 c t_2^\star$. If $t_2^\star = 0$, $g'(u) = 2(u - t_1^\star)$ directly. If $t_2^\star > 0$, then $r_2 - c t_1^\star = t_2^\star > 0$, so $r_2 - c u < 0$ implies $c(u - t_1^\star) > t_2^\star > 0$. Thus $u - t_1^\star$ has the same sign as $c$ and $|u - t_1^\star| > t_2^\star / |c|$, whence
       $$(u - t_1^\star)\, g'(u) = 2(u - t_1^\star)^2 - 2 c t_2^\star (u - t_1^\star) > 2(u - t_1^\star)^2 - 2 c^2 (u - t_1^\star)^2 = 2(1 - c^2)(u - t_1^\star)^2 > 0.$$
   Hence $g$ is unimodal with unique minimum at $t_1^\star$. Since $t_{1,k}$ moves monotonically toward $t_1^\star$ without crossing it, $d_{k+1}^2 = g(t_{1,k+1}) \le g(t_{1,k}) = d_k^2$ for all $k \ge 1$, and $d_1 \le d_0$ by Part (a).
3. Direct exact calculation (verified for general Pythagorean $(c, s)$ in Theorem 3(c) below): $x_1^{(1)} = (s/c, 1)$, $x_1^{(2)} = (0, 0)$, $x_1^{(3)} = (0, 0) = x^\star$, while $x_2^{(1)} = (0, 1)$, $x_2^{(2)} = (-cs, s^2)$, $x_2^{(3)} = (-cs, 0)$.
4. For $C_1 = \{|z_1 + 1| + |z_2 - 4| \le 5\}$ and $C_2 = [0, 3] \times [-1, 2]$ with $x_0 = (-3, -1)$: $(0, 0) \in C_1 \cap C_2$ (with $|0+1| + |0-4| = 5$ on the boundary face $z_1 + 1 \ge 0, z_2 - 4 \le 0$ of $C_1$, outward normal $(1, -1)$), and $x_0 - (0, 0) = (-3, -1) = (1, -1) + (-4, 0) \in N_{C_1}(0, 0) + N_{C_2}(0, 0)$, so $x^\star = (0, 0)$. Tracing cycle 1: $x_1^{(1)} = (-2, 0) \in C_1$ (since $|-2+1| + |0-4| = 5$ on the face $z_1 + 1 \le 0, z_2 - 4 \le 0$ with outward normal $(-1, -1) = x_0 - x_1^{(1)} = q_1^{(1)}$), $x_1^{(2)} = P_{C_2}(-2, 0) = (0, 0) = x^\star$, $q_1^{(2)} = (-2, 0)$. Tracing cycle 2: $y_2^{(1)} = (0, 0) + (-1, -1) = (-1, -1) \in C_1$ (since $|-1+1| + |-1-4| = 5$), so $x_2^{(1)} = (-1, -1)$, $q_2^{(1)} = (0, 0)$, $y_2^{(2)} = (-1, -1) + (-2, 0) = (-3, -1)$, and $x_2^{(2)} = P_{C_2}(-3, -1) = (0, -1)$ ($\|x_2^{(2)} - x^\star\| = 1 > 0$). $\square$

---

## 3. Theorem 3: Subspace-vs-Convex Convergence Frontiers and Bidirectional Dykstra-vs-MAP Separation

### Theorem 3 (Affine-Subspace Equivalence, $m = 3$ Non-Normal Complex Spectrum, and Bidirectional Halfspace Rate Separation)
**(a) Exact Affine-Subspace Equivalence (All $m \ge 2$) & $m = 3$ Non-Normal Complex-Spectrum Separation.**
1. For any $m \ge 2$ closed affine subspaces $C_i = a_i + U_i \subseteq \mathcal{H}$ with nonempty intersection, standard ($\omega = 1$) Dykstra's primal iterates satisfy $x_k^{(i),\mathrm{Dykstra}} = x_k^{(i),\mathrm{MAP}}$ identically for all $k \ge 1$ and $i \in \{1, \dots, m\}$.
2. While for $m = 2$ linear subspaces with Friedrichs angle $\theta_F \in (0, \pi/2)$, the reduced cycle operator $T_2 := P_{U_2} P_{U_1} - P_{U_1 \cap U_2}$ has nonnegative real spectrum with $\rho(T_2) = \cos^2\theta_F$ and operator norm $\|T_2\|_2 = \cos\theta_F$ (hence $\|T_2\|_2^2 = \rho(T_2)$), for $m = 3$ planes in $\mathbb{R}^3$ given by $U_1 = (1, 1, 0)^\perp$, $U_2 = (1, 0, 1)^\perp$, $U_3 = (0, 1, 1)^\perp$ (with $U_1 \cap U_2 \cap U_3 = \{0\}$), the exact cyclic operator $T = P_{U_3} P_{U_2} P_{U_1}$ is strictly non-normal with
   $$\chi_T(\lambda) = \lambda\left(\lambda^2 - \frac{5}{8}\lambda + \frac{1}{8}\right), \qquad \chi_{T^T T}(\mu) = \mu\left(\mu^2 - \frac{9}{16}\mu + \frac{1}{16}\right). \tag{3.1}$$
   Its nonzero eigenvalues $\lambda_\pm = \frac{5 \pm i\sqrt{7}}{16}$ are strictly complex conjugates with exact spectral radius squared $\rho(T)^2 = \frac{1}{8}$, whereas $\|T\|_2^2 = \frac{9 + \sqrt{17}}{32} > \frac{3}{8} = 3\rho(T)^2$ (with $e_3 = (0, 0, 1)$ witnessing $\|T e_3\|^2 / \|e_3\|^2 = \frac{3}{8} = 3\rho(T)^2$, and the largest eigenvalue of $T^T T$ proving the strict inequality $\|T\|_2^2 > 3\rho(T)^2$).

**(b) Exact $m = 2$ Halfspace Feasibility-vs-Best-Approximation Separation.**
On $C_1 = \{s x_1 + c x_2 \le 0\}$ and $C_2 = \{x_2 \le 0\}$ ($c^2 + s^2 = 1$, $c, s > 0$) with $x_0 = (s, 1 + c)$, the best approximation is $x^\star = (0, 0)$. MAP terminates in $1$ cycle at the strictly non-optimal feasible point $x_k^{\mathrm{MAP}} = (-c s, 0)$ for all $k \ge 1$ (permanent best-approximation error $\|x_\infty^{\mathrm{MAP}} - x^\star\| = c s > 0$), whereas Dykstra converges linearly to $x^\star = (0, 0)$ at exact rate $\rho_{\mathrm{Dykstra}} = c^2$ with $x_k^{(2)} = (-c^{2k-1} s, 0)$ for all $k \ge 1$.

**(c) Exact Bidirectional Linear-Rate Separation on $m = 3$ Halfspaces (Both Converging to $x^\star = (0, 0)$).**
Let $c, s > 0$ satisfy $c^2 + s^2 = 1$.
1. *(Dykstra Arbitrarily Faster than MAP)* On $H_1 = \{x_1 \le 0\}$, $H_2 = \{-c x_1 + s x_2 \le 0\}$, $H_3 = \{-c x_1 - s x_2 \le 0\}$ in $\mathbb{R}^2$ with $c > s > 0$ (intersection $C = \{(0, 0)\}$) and $x_0 = (-1, 0)$, BOTH algorithms converge to $x^\star = (0, 0)$, with exact per-cycle contraction ratios for all $k \ge 1$:
   $$\rho_{\mathrm{MAP}} = c^2, \qquad \rho_{\mathrm{Dykstra}} = c^2(c^2 - s^2) < \rho_{\mathrm{MAP}}, \qquad \frac{\rho_{\mathrm{MAP}}}{\rho_{\mathrm{Dykstra}}} = \frac{1}{c^2 - s^2} \to \infty \quad (c \downarrow 1/\sqrt{2}). \tag{3.2}$$
2. *(MAP Infinitely Faster than Dykstra)* On $C_1 = \{x_2 \le 1\}$, $C_2 = \{s x_1 + c x_2 \le 0\}$, $C_3 = \{x_2 \le 0\}$ in $\mathbb{R}^2$ with $x_0 = (s/c, 2)$ ($x^\star = (0, 0)$), BOTH algorithms converge to $x^\star = (0, 0)$, yet MAP terminates at $x^\star$ in $1$ cycle ($\rho_{\mathrm{MAP}} = 0$, $x_k^{\mathrm{MAP}} = (0, 0)$ for all $k \ge 1$), whereas Dykstra rebounds at cycle 2 and converges linearly at exact rate $\rho_{\mathrm{Dykstra}} = c^2 \to 1$ ($x_k^{(3)} = (-c^{2k-3} s, 0)$ for all $k \ge 2$).

*Proof of Theorem 3.*
**Part (a):** For an affine subspace $C_i = a_i + U_i$, $N_{C_i}(x) = U_i^\perp$ for all $x \in C_i$, and $P_{C_i}(y + q) = a_i + P_{U_i}(y - a_i) + P_{U_i}(q) = P_{C_i}(y)$ for all $q \in U_i^\perp$. Inductively, $q_0^{(i)} = 0 \in U_i^\perp$ and $q_k^{(i)} = (x_k^{(i-1)} - P_{C_i}(x_k^{(i-1)})) + q_{k-1}^{(i)} \in U_i^\perp$, so $x_k^{(i)} = P_{C_i}(x_k^{(i-1)})$ identically for all $k, i$. For the 3-plane triple, $P_{U_i} = I - \frac{1}{2} n_i n_i^T$ has exact rational entries; direct matrix multiplication gives
$$T = P_{U_3} P_{U_2} P_{U_1} = \frac{1}{8}\begin{pmatrix} 2 & -2 & -4 \\ -1 & 1 & -2 \\ 1 & -1 & 2 \end{pmatrix}, \qquad T^T T = \frac{1}{32}\begin{pmatrix} 3 & -3 & -2 \\ -3 & 3 & 2 \\ -2 & 2 & 12 \end{pmatrix}.$$
Computing traces, $2\times 2$ principal minors, and determinants yields (3.1). Since $(5/8)^2 - 4(1/8) = -7/64 < 0$, the two nonzero eigenvalues of $T$ are complex conjugates with $|\lambda_\pm|^2 = 1/8$, while the $(3,3)$ entry of $T^T T$ gives $\|T e_3\|^2 = 12/32 = 3/8 = 3\rho(T)^2$.

**Part (b):** Since $x_0 = (s, 1+c) = 1\cdot(s, c) + 1\cdot(0, 1) \in N_{C_1}(0) + N_{C_2}(0)$, $x^\star = (0, 0)$ with $q^{\star(1)} = (s, c)$, $q^{\star(2)} = (0, 1)$. For MAP, $P_{C_1}(x_0) = (s, 1+c) - (s^2 + c + c^2)(s, c) = (-cs, s^2)$, and $P_{C_2}(-cs, s^2) = (-cs, 0) \in C_1 \cap C_2$, so MAP stays at $(-cs, 0)$ for all $k \ge 1$. For Dykstra, $r_1 = \langle (s, c), x_0 \rangle = 1 + c$ and $r_2 = \langle (0, 1), x_0 \rangle = 1 + c$; the dual scalar recurrence $t_{1,k} = \max(1 + c - c t_{2,k-1}, 0)$ and $t_{2,k} = \max(1 + c - c t_{1,k}, 0)$ has the exact closed form $t_{1,k} = 1 + c^{2k-1} > 0$ and $t_{2,k} = 1 - c^{2k} > 0$ for all $k \ge 1$ (by induction: $1 + c - c(1 - c^{2k-2}) = 1 + c^{2k-1} > 0$ and $1 + c - c(1 + c^{2k-1}) = 1 - c^{2k} > 0$). Hence $x_k^{(2)} = x_0 - t_{1,k}(s, c) - t_{2,k}(0, 1) = (-c^{2k-1} s, 0)$ for all $k \ge 1$.

**Part (c.1):** For $H_1, H_2, H_3$ with $a_1 = (1, 0)$, $a_2 = (-c, s)$, $a_3 = (-c, -s)$ ($c > s > 0$) and $x_0 = (-1, 0)$:
- *Cycle 1 (shared by MAP and Dykstra):* $x_1^{(1)} = (-1, 0)$ ($H_1$ inactive, $q_1^{(1)} = 0$), $x_1^{(2)} = (-1, 0) - c(-c, s) = (-s^2, -cs)$, $q_1^{(2)} = c(-c, s)$. Next, $a_3^T x_1^{(2)} = 2 c s^2 > 0$, so $x_1^{(3)} = (-s^2, -cs) - 2 c s^2 (-c, -s) = s(c^2 - s^2)(s, -c)$, with $q_1^{(3)} = 2 c s^2 (-c, -s)$.
- *MAP ($k \ge 2$):* Writing $x_k^{(3)} = \alpha_k (s, -c)$ with $\alpha_k > 0$ ($\alpha_1 = s(c^2 - s^2) > 0$), $P_{H_1}(x_k^{(3)}) = (0, -\alpha_k c)$. Since $a_2^T (0, -\alpha_k c) = -\alpha_k c s < 0$, $H_2$ is strictly inactive. Then $a_3^T (0, -\alpha_k c) = \alpha_k c s > 0$, giving $x_{k+1}^{(3)} = (0, -\alpha_k c) - \alpha_k c s(-c, -s) = c^2 \alpha_k (s, -c) = c^2 x_k^{(3)}$ for all $k \ge 1$. Hence $\rho_{\mathrm{MAP}} = c^2$.
- *Dykstra ($k \ge 2$):* Set $\gamma := c^2(c^2 - s^2) \in (0, c^2)$ and $\beta_k := s(c^2 - s^2)\gamma^{k-1} > 0$, and write $q_k^{(i)} = t_{i,k} a_i$. At $k = 1$, $t_{1,1} = 0$, $t_{2,1} = c$, $t_{3,1} = 2 c s^2$, and $x_1^{(3)} = \beta_1 (s, -c)$. Inductively, assuming $x_k^{(3)} = \beta_k (s, -c)$, $t_{1,k} \ge 0$, $t_{2,k} = c - c s \sum_{j=1}^{k-1} \beta_j$, and $t_{3,k} > 0$, all three halfspaces remain active at cycle $k + 1$:
  - $H_1$: $\Delta t_1 = a_1^T x_k^{(3)} = \beta_k s > 0$, so $t_{1,k+1} = t_{1,k} + \beta_k s > 0$ and $x_{k+1}^{(1)} = P_{a_1^\perp}(x_k^{(3)}) = (0, -\beta_k c)$.
  - $H_2$: $\Delta t_2 = a_2^T x_{k+1}^{(1)} = -\beta_k c s$; since $t_{2,k} - \beta_k c s = c - c s \sum_{j=1}^{k} \beta_j > c - c s \sum_{j=1}^{\infty} \beta_j = c - \frac{c s^2(c^2 - s^2)}{1 - c^2(c^2 - s^2)} = \frac{2 c s^2}{1 - \gamma} > 0$, we have $t_{2,k+1} = t_{2,k} - \beta_k c s = c - c s \sum_{j=1}^{k} \beta_j > 0$, so $H_2$ stays active and $x_{k+1}^{(2)} = P_{a_2^\perp}(x_{k+1}^{(1)}) = \beta_k c^2(-s, -c)$.
  - $H_3$: $\Delta t_3 = a_3^T x_{k+1}^{(2)} = 2\beta_k c^3 s > 0$, so $t_{3,k+1} = t_{3,k} + 2\beta_k c^3 s > 0$ and $x_{k+1}^{(3)} = P_{a_3^\perp}(x_{k+1}^{(2)}) = \beta_k c^2(c^2 - s^2)(s, -c) = \beta_{k+1}(s, -c)$.
  Hence $x_k^{(3)} = \gamma^{k-1} x_1^{(3)}$ identically for all $k \ge 1$, proving $\rho_{\mathrm{Dykstra}} = \gamma = c^2(c^2 - s^2)$.

**Part (c.2):** On $C_1 = \{x_2 \le 1\}$, $C_2 = \{s x_1 + c x_2 \le 0\}$, $C_3 = \{x_2 \le 0\}$ with $x_0 = (s/c, 2)$: $x_0 = \frac{1}{c}(s, c) + 1\cdot(0, 1) \in N_{C_2}(0) + N_{C_3}(0)$ and $(0, 0) \in \mathrm{int}(C_1)$, so $x^\star = (0, 0)$. Cycle 1 gives $x_1^{(1)} = (s/c, 1) = \frac{1}{c}(s, c)$, $q_1^{(1)} = (0, 1)$, $x_1^{(2)} = (0, 0)$, $q_1^{(2)} = (s/c, 1)$, $x_1^{(3)} = (0, 0) = x^\star$, $q_1^{(3)} = (0, 0)$. Thus MAP terminates at $x^\star$ at $k = 1$ ($\rho_{\mathrm{MAP}} = 0$). For Dykstra, at $k = 2$: $x_2^{(1)} = P_{C_1}(0, 1) = (0, 1)$, $q_2^{(1)} = (0, 0)$; then $y_2^{(2)} = (0, 1) + (s/c, 1) = (s/c, 2)$, giving $x_2^{(2)} = (-cs, s^2)$, $q_2^{(2)} = (\frac{1}{c} + c)(s, c)$, $x_2^{(3)} = (-cs, 0)$, $q_2^{(3)} = (0, s^2)$. For all $k \ge 2$, $x_k^{(3)} + q_k^{(1)} = (-c^{2k-3} s, 0) \in C_1$, so $C_1$ remains permanently inactive ($q_k^{(1)} = 0$) and the $(C_2, C_3)$ recurrence yields $t_{2,k} = \frac{1}{c} + c^{2k-3}$, $t_{3,k} = 1 - c^{2k-2}$, and $x_k^{(3)} = (-c^{2k-3} s, 0)$ for all $k \ge 2$, giving $\rho_{\mathrm{Dykstra}} = c^2$. $\square$

---

## 4. Theorem 4: Exact Over-Relaxed & Damped Dykstra Stability Frontiers, Attracting Period-3 Obstruction at $\omega \ge 3/2$, SOR Acceleration, and Dual-Projected Repair

For a relaxation parameter $\omega > 0$, define **primal-dual relaxed Dykstra** by initializing $x_0^{(m)} = x_0$, $q_0^{(i)} = 0$ and updating at each substep $(k, i)$:
$$\hat{x}_k^{(i)} = P_{C_i}\!\left(x_k^{(i-1)} + q_{k-1}^{(i)}\right), \qquad \hat{q}_k^{(i)} = x_k^{(i-1)} + q_{k-1}^{(i)} - \hat{x}_k^{(i)},$$
$$x_k^{(i)} = (1 - \omega) x_k^{(i-1)} + \omega \hat{x}_k^{(i)}, \qquad q_k^{(i)} = q_{k-1}^{(i)} + x_k^{(i-1)} - x_k^{(i)}. \tag{4.1}$$

### Theorem 4 (Relaxed Dykstra Descent & Convergence Frontiers, SOR Acceleration, $\omega \in (3/2, 2)$ Attracting Period-3 Obstruction, and Dual-Projected Repair)
**(a) Primal-Dual Equivalence & Universal Damped Lyapunov Descent ($\omega \in (0, 1]$).**
Update (4.1) is algebraically equivalent to the relaxed dual block coordinate update $q_k^{(i)} = (1 - \omega) q_{k-1}^{(i)} + \omega \hat{q}_k^{(i)}$ with $x_k^{(i)} = x(q_{k,i})$. For **every** $m \ge 2$, **every** family of closed convex sets $C_1, \dots, C_m \subseteq \mathcal{H}$, and **every** $\omega \in (0, 1]$, we have $q_k^{(i)} \in \mathrm{dom}\,\sigma_{C_i}$, exact dual Lyapunov descent
$$G(q_{k,i-1}) - G(q_{k,i}) \;\ge\; \frac{\omega(2 - \omega)}{2}\|x_k^{(i-1)} - \hat{x}_k^{(i)}\|^2 + \omega\Big(\sigma_{C_i}(q_{k-1}^{(i)}) - \langle q_{k-1}^{(i)}, \hat{x}_k^{(i)} \rangle\Big) \;=\; \frac{2 - \omega}{2\omega}\|x_k^{(i)} - x_k^{(i-1)}\|^2 + \omega\Big(\sigma_{C_i}(q_{k-1}^{(i)}) - \langle q_{k-1}^{(i)}, \hat{x}_k^{(i)} \rangle\Big), \tag{4.2}$$
and hence square-summability of substep increments $\sum_{k=1}^\infty \sum_{i=1}^m \|x_k^{(i)} - x_k^{(i-1)}\|^2 \le \frac{2\omega}{2 - \omega} G(q_0) < \infty$.

**(b) Exact Affine-Subspace Frontier $\omega \in (0, 2)$ & Optimal SOR Acceleration (cf. Fält & Giselsson, `arXiv:1703.10547`, Thms. 2–3).**
For **any** $m \ge 2$ closed affine subspaces $C_i = a_i + U_i \subseteq \mathcal{H}$, $\sigma_{C_i}$ is linear on $U_i^\perp$ and (4.2) holds with equality (and zero slack) for **every $\omega \in (0, 2)$**, with strong global convergence $x_k^{(m)} \to x^\star = P_C(x_0)$ for every $\omega \in (0, 2)$. For $m = 2$ linear subspaces with Friedrichs angle $\theta_F \in (0, \pi/2)$, on every 2D principal-angle block of angle $\theta \in [\theta_F, \pi/2]$ ($c = \cos\theta$, $s = \sin\theta$), the cycle operator $T_\omega = ((1-\omega)I + \omega P_2)((1-\omega)I + \omega P_1)$ has exact characteristic polynomial
$$\chi_{T_\omega}(\lambda) = \lambda^2 - \big(\omega^2 c^2 - 2(\omega - 1)\big)\lambda + (\omega - 1)^2, \tag{4.3}$$
whose roots lie strictly inside the open unit disk iff $\omega \in (0, 2)$. Taking the supremum over the principal-angle spectrum $\theta \in [\theta_F, \pi/2]$ (as in Fält & Giselsson 2017, Theorems 2–3), the reduced spectral radius $\rho(T_\omega - P_{U_1 \cap U_2})$ is uniquely minimized at
$$\omega^*(\theta_F) = \frac{2}{1 + \sin\theta_F} \in (1, 2), \qquad \rho\!\left(T_{\omega^*} - P_{U_1 \cap U_2}\right) = \omega^* - 1 = \frac{1 - \sin\theta_F}{1 + \sin\theta_F} < \cos^2\theta_F = \rho(T_1 - P_{U_1 \cap U_2}). \tag{4.4}$$

**(c) Exact Boundary Period-2 Orbit ($\omega = 2$) & Exponential Divergence ($\omega > 2$).**
On $\mathcal{H} = \mathbb{R}$, $C_1 = (-\infty, 0]$, $C_2 = \mathbb{R}$, $x_0 = 1$ ($x^\star = 0$), relaxed Dykstra produces $x_k^{(2)} = (1 - \omega)^k$ for all $k \ge 0$: an exact non-convergent period-2 orbit $(-1)^k$ at $\omega = 2$ and exponential divergence $|x_k^{(2)}| = (\omega - 1)^k \to \infty$ for every $\omega > 2$.

**(d) Sharp Subspace-vs-Convex Over-Relaxation Obstruction ($\omega \in (3/2, 2)$ Attracting Period-3 Limit Cycle, $\omega = 3/2$ Unstable Bifurcation Boundary, & Zero-Init Trapping).**
On two identical 1D closed half-lines $C_1 = C_2 = (-\infty, 0]$ with $x_0 = 1$ ($x^\star = 0$):
1. For **every $\omega \in [\frac{3}{2}, 2)$** — strictly inside the affine-subspace stability interval $(0, 2)$ — unprojected over-relaxed Dykstra (4.1) possesses the exact non-convergent **period-3 orbit**
   $$(q_1, q_2): \quad (a^2, b^2) \longrightarrow (-a b, a^2) \longrightarrow (b^2, -a b) \longrightarrow (a^2, b^2), \qquad a := \frac{1}{2 - \omega},\quad b := \frac{\omega - 1}{2 - \omega}, \tag{4.5}$$
   along which the primal iterate oscillates periodically among $1 - a^2 - b^2$, $1 + a b - a^2$, and $1 - b^2 + a b$ (never converging to $x^\star = 0$).
2. *(Strict Local Asymptotic Stability on $(\frac{3}{2}, 2)$ vs. Boundary Instability at $\omega = \frac{3}{2}$)* Setting $s := \omega - 1 \in (\frac{1}{2}, 1)$, the 3-cycle Jacobian $J_3$ along (4.5) has exact characteristic polynomial
   $$\chi_{J_3}(\lambda) = \lambda^2 - s^2(1 + s^2)\lambda + s^6, \tag{4.6}$$
   which satisfies the strict Jury conditions $1 - \det = 1 - s^6 > 0$, $1 - \mathrm{tr} + \det = (1 - s^2)(1 - s^4) > 0$, and $1 + \mathrm{tr} + \det = 1 + s^2 + s^4 + s^6 > 0$ for **every $\omega \in (\frac{3}{2}, 2)$**. Hence the period-3 limit cycle is **strictly locally asymptotically stable** throughout $(\frac{3}{2}, 2)$. At the bifurcation endpoint $\omega = \frac{3}{2}$ ($b = 1$, where the orbit lies on the switching hyperplanes), the orbit is **Lyapunov unstable** (an adjacent active-set branch $(1, 0) \to (1, 1) \to (0, 1)$ at phase $(1, -2)$ has exact eigenvalue $1 + \frac{3\sqrt{7}}{8} > 1$ along a feasible ray). *(Note: $\omega = \frac{3}{2}$ is the exact existence threshold of the 3-cycle family (4.5), not a claimed universal zero-initialization failure threshold.)*
3. *(Trapping from Canonical Zero Initialization $q_0 = (0, 0)$)* On $C_1 = (-\infty, \frac{1}{2}]$, $C_2 = (-\infty, 0]$, $x_0 = 1$ ($x^\star = 0$) at $\omega = \frac{7}{4} \in (\frac{3}{2}, 2)$, starting from the canonical Dykstra initialization $q_0 = (0, 0)$, the exact rational orbit enters at cycle $k = 15$ the ellipsoid
   $$\mathcal{E} := \left\{ q \in \mathbb{R}^2 : (q - q^*)^T P (q - q^*) \le 2000 \right\}, \qquad q^* = \left(\frac{333}{50}, -\frac{228}{25}\right), \quad P = \begin{pmatrix} 30 & 33 \\ 33 & 65 \end{pmatrix} \succ 0, \tag{4.7}$$
   which is **positively invariant and strictly contracting under the 3-cycle return map $T_\omega^3$** ($P - J_3^T P J_3 \succ 0$ and all six active-set switching hyperplanes have strictly positive margins $m_i(q^*)^2 > 2000\, g_i^T P^{-1} g_i$). Consequently $q_{15 + 3j} \to q^*$ geometrically and $x_{15 + 3j}^{(2)} \to \frac{173}{50} \neq 0 = x^\star$, rigorously proving failure of convergence from $q_0 = (0, 0)$.

**(e) Dual-Projected Over-Relaxation Repair on Halfspaces ($\omega \in (0, 2)$; PSOR Equivalence for $\omega \ge 1$).**
For any $m \ge 2$ closed halfspaces $H_i = \{x : \langle a_i, x \rangle \le b_i\}$ ($\|a_i\| = 1$), replacing the unprojected dual update by the dual-feasible projected update (equivalent for $\omega \ge 1$ to Cryer's 1971 projected SOR on the nonnegative dual QP, since $[t + \omega([y]_+ - t)]_+ = [t + \omega(y - t)]_+$)
$$q_k^{(i)} = P_{\mathbb{R}_+ a_i}\!\left((1 - \omega) q_{k-1}^{(i)} + \omega \hat{q}_k^{(i)}\right), \qquad x_k^{(i)} = x_k^{(i-1)} - (q_k^{(i)} - q_{k-1}^{(i)}) \tag{4.8}$$
restores exact dual Lyapunov descent and square-summability of dual increments $\sum_{k=1}^\infty \sum_{i=1}^m \|q_k^{(i)} - q_{k-1}^{(i)}\|^2 \le \frac{2\omega}{2 - \omega} G(q_0) < \infty$ across the **entire** interval $\omega \in (0, 2)$ (unconditionally, including linearly dependent halfspace normals):
$$G(q_{k,i-1}) - G(q_{k,i}) \;\ge\; \frac{2 - \omega}{2\omega}\|q_k^{(i)} - q_{k-1}^{(i)}\|^2 \qquad \forall\, \omega \in (0, 2). \tag{4.9}$$
Moreover, whenever $a_1, \dots, a_m$ are linearly independent (symmetric positive-definite dual Gram matrix $A^T A \succ 0$), (4.8) converges globally to the unique dual optimum $q^\star$ and best approximation $x_k^{(m)} \to x^\star$ for **every** $\omega \in (0, 2)$ (recovering Cryer 1971 on $\omega \in [1, 2)$ and extending directly to under-relaxation $\omega \in (0, 1)$).

*Proof of Theorem 4.*
**Part (a):** From $q_k^{(i)} = q_{k-1}^{(i)} + x_k^{(i-1)} - x_k^{(i)} = q_{k-1}^{(i)} + \omega(x_k^{(i-1)} - \hat{x}_k^{(i)}) = (1 - \omega) q_{k-1}^{(i)} + \omega \hat{q}_k^{(i)}$, primal and dual relaxations coincide identically, and $x_k^{(i)} = x(q_{k,i})$ by induction. For $\omega \in (0, 1]$, convexity of $\sigma_{C_i}$ yields $\sigma_{C_i}(q_k^{(i)}) \le (1 - \omega)\sigma_{C_i}(q_{k-1}^{(i)}) + \omega \sigma_{C_i}(\hat{q}_k^{(i)})$. Writing $x_- = x_k^{(i-1)}$, $\hat{x} = \hat{x}_k^{(i)}$, $x_+ = x_- - \omega(x_- - \hat{x})$, $\sigma_{C_i}(\hat{q}) = \langle \hat{q}, \hat{x} \rangle = \langle x_- - \hat{x} + q_-, \hat{x} \rangle$, we compute
$$\Phi(q_{k,i-1}) - \Phi(q_{k,i}) \ge \frac{1}{2}\|x_-\|^2 - \frac{1}{2}\|x_- - \omega(x_- - \hat{x})\|^2 + \omega\big(\sigma_{C_i}(q_-) - \langle x_- - \hat{x} + q_-, \hat{x} \rangle\big)$$
$$= \omega\langle x_-, x_- - \hat{x} \rangle - \frac{\omega^2}{2}\|x_- - \hat{x}\|^2 - \omega\langle \hat{x}, x_- - \hat{x} \rangle + \omega\big(\sigma_{C_i}(q_-) - \langle q_-, \hat{x} \rangle\big)$$
$$= \frac{\omega(2 - \omega)}{2}\|x_- - \hat{x}\|^2 + \omega\big(\sigma_{C_i}(q_-) - \langle q_-, \hat{x} \rangle\big),$$
which equals (4.2) since $x_+ - x_- = -\omega(x_- - \hat{x})$.

**Part (b):** On an affine subspace $C_i = a_i + U_i$, $\sigma_{C_i}(q) = \langle a_i, q \rangle$ for all $q \in U_i^\perp$, so $\sigma_{C_i}((1-\omega)q_- + \omega \hat{q}) = (1-\omega)\sigma_{C_i}(q_-) + \omega\sigma_{C_i}(\hat{q})$ holds with equality for **all** $\omega \in \mathbb{R}$, extending (4.2) to all $\omega \in (0, 2)$. Translating by a feasible point $p \in C$ reduces to linear subspaces $U_i$ with intersection $U := \bigcap_{i=1}^m U_i$. For $\omega \in (0, 2)$, each relaxed projection $R_i = (1 - \omega)I + \omega P_{U_i}$ is $\frac{\omega}{2}$-averaged, so their product $T_\omega = R_m \cdots R_1$ is averaged (and nonexpansive) with $\mathrm{Fix}(T_\omega) = \mathrm{Fix}(T_\omega^*) = U$. Asymptotic regularity gives $T_\omega^k (I - T_\omega) y \to 0$ for every $y \in \mathcal{H}$; since $\overline{\mathrm{ran}(I - T_\omega)} = (\ker(I - T_\omega^*))^\perp = U^\perp$ and $\|T_\omega^k\| \le 1$, we obtain $T_\omega^k y \to 0$ for all $y \in U^\perp$, proving strong convergence $x_k^{(m)} \to P_C(x_0)$ for every $\omega \in (0, 2)$. For a 2D principal-angle block at angle $\theta \in [\theta_F, \pi/2]$ ($c = \cos\theta$, $s = \sin\theta$), restricting to $P_1 = \mathrm{diag}(1, 0)$ and $P_2 = \begin{pmatrix} c^2 & cs \\ cs & s^2 \end{pmatrix}$ gives
$$T_\omega = \begin{pmatrix} 1 - \omega + \omega c^2 & \omega cs \\ \omega cs & 1 - \omega + \omega s^2 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ 0 & 1 - \omega \end{pmatrix} = \begin{pmatrix} 1 - \omega s^2 & \omega(1-\omega)cs \\ \omega cs & (1-\omega)(1 - \omega c^2) \end{pmatrix},$$
with $\mathrm{tr}(T_\omega) = 1 - \omega s^2 + (1-\omega)(1 - \omega c^2) = \omega^2 c^2 - 2\omega + 2$ and $\det(T_\omega) = (1-\omega)^2$, proving (4.3). The exact Jury inequalities are $1 - \det = \omega(2 - \omega)$, $1 - \mathrm{tr} + \det = \omega^2 s^2$, and $1 + \mathrm{tr} + \det = (2 - \omega)^2 + \omega^2 c^2$, all strictly positive iff $\omega \in (0, 2)$. For every non-orthogonal block $\theta \in [\theta_F, \pi/2)$ ($c > 0$), the discriminant of (4.3) is $\Delta(\omega) = \omega^2 c^2\big(\omega^2 c^2 - 4(\omega - 1)\big)$, which vanishes at $\omega^*(\theta) = \frac{2}{1 + s} \in (1, 2)$ (repeated real root $\omega^*(\theta) - 1$): for $\omega \in (\omega^*(\theta), 2)$, the roots are strictly complex conjugates with $|\lambda| = \omega - 1$ (strictly increasing in $\omega$), while for $\omega \in (0, \omega^*(\theta)]$, the larger real root $\lambda_+(\omega, \theta) = \left(\frac{\omega c + \sqrt{\omega^2 c^2 - 4(\omega - 1)}}{2}\right)^2$ is strictly decreasing in $\omega$ and increasing in $c = \cos\theta$. On the orthogonal block $\theta = \pi/2$ ($c = 0, s = 1$), $T_\omega = (1 - \omega)I$ has repeated real root $1 - \omega$ throughout (with block optimum $\omega = 1$); its spectral radius $|1 - \omega|$ satisfies $|1 - \omega| < \lambda_+(\omega, \theta_F)$ for $\omega \in (0, \omega^*(\theta_F))$ (since $\lambda_+ \lambda_- = (1-\omega)^2$ and $\lambda_+ + \lambda_- = 2(1-\omega) + \omega^2\cos^2\theta_F > 2(1-\omega)$ for $\omega \le 1$, and $\lambda_+ > \sqrt{\lambda_+\lambda_-} = \omega - 1$ for $\omega \in (1, \omega^*(\theta_F))$) and $|1 - \omega| = \omega - 1 = \rho(T_\omega|_{\theta_F})$ for $\omega \in [\omega^*(\theta_F), 2)$. Taking the supremum over all $\theta \in [\theta_F, \pi/2]$ therefore yields $\rho(T_\omega - P_{U_1 \cap U_2}) = \rho(T_\omega|_{\theta_F})$, uniquely minimized at $\omega^*(\theta_F) = \frac{2}{1 + \sin\theta_F}$ (Fält & Giselsson 2017, Theorems 2–3).

**Part (c):** For $C_1 = (-\infty, 0]$, $C_2 = \mathbb{R}$, $x_0 = 1$, $q_k^{(2)} = 0$ identically; by induction $x_k^{(1)} + q_k^{(1)} = x_0 = 1 > 0$, so $\hat{x}_k^{(1)} = 0$, $\hat{q}_k^{(1)} = 1$, $q_k^{(1)} = 1 - (1 - \omega)^k$, and $x_k^{(2)} = x_k^{(1)} = (1 - \omega)^k$.

**Part (d):** Let $s := \omega - 1 \in [\frac{1}{2}, 1)$, so $1 - \omega = -s$, $\omega = 1 + s$, $a = \frac{1}{1 - s} > 1$, $b = \frac{s}{1 - s} = s a \ge 1$ (iff $\omega \ge \frac{3}{2}$). Note the exact identity $(1 + s) + s a^2(1 + s - s^2) = \frac{(1+s)(1-s)^2 + s(1 + s - s^2)}{(1-s)^2} = \frac{1}{(1-s)^2} = a^2$. Tracing (4.1) on $C_1 = C_2 = (-\infty, 0]$, $x_0 = 1$:
- From $(b^2, -ab)$: $y_1 = 1 + ab > 0 \implies q_1' = -s b^2 + (1+s)(1+ab) = a^2$; $y_2 = 1 - a^2 < 0 \implies q_2' = -s(-ab) = b^2$. Pattern: $(1, 0)$.
- From $(a^2, b^2)$: $y_1 = 1 - b^2 \le 0$ (since $b \ge 1 \iff \omega \ge \frac{3}{2}$) $\implies q_1'' = -s a^2 = -ab$; $y_2 = 1 + ab > 0 \implies q_2'' = -s b^2 + (1+s)(1+ab) = a^2$. Pattern: $(0, 1)$.
- From $(-ab, a^2)$: $y_1 = 1 - a^2 < 0 \implies q_1''' = -s(-ab) = b^2$; $y_2 = 1 - b^2 \le 0 \implies q_2''' = -s a^2 = -ab$. Pattern: $(0, 0)$, closing (4.5).

For $\omega \in (\frac{3}{2}, 2)$ ($b > 1$), all six inequalities are strict, so the 3-cycle map is locally affine with Jacobian
$$J_3 = (-s I)\begin{pmatrix} -s & 0 \\ s(1+s) & -s \end{pmatrix}\begin{pmatrix} -s & -(1+s) \\ 0 & -s \end{pmatrix} = \begin{pmatrix} -s^3 & -s^2(1+s) \\ s^3(1+s) & s^2(1 + s + s^2) \end{pmatrix} = \begin{pmatrix} -s^3 & -s^2(1+s) \\ s^3(1+s) & s^2(1 + s^2) + s^3 \end{pmatrix},$$
whose trace is $s^2(1 + s^2)$ and determinant is $s^6$, proving (4.6) and the Jury certificates. At the boundary $\omega = \frac{3}{2}$ ($a = 2, b = 1$), writing a small perturbation of phase $(b^2, -ab) = (1, -2)$ as $(1 + u, -2 + v)$ with $v > 0$ and $u + 6v > 0$, tracing the three cycles yields the active-set itinerary $(1, 0) \to (1, 1) \to (0, 1)$ with exact linear return matrix
$$J_{\mathrm{inst}} = \begin{pmatrix} -\frac{1}{2} & 0 \\ \frac{3}{4} & -\frac{1}{2} \end{pmatrix} \begin{pmatrix} -\frac{1}{2} & -\frac{3}{2} \\ \frac{3}{4} & \frac{7}{4} \end{pmatrix} \begin{pmatrix} -\frac{1}{2} & -\frac{3}{2} \\ 0 & -\frac{1}{2} \end{pmatrix} = \begin{pmatrix} -\frac{1}{8} & -\frac{3}{4} \\ \frac{3}{8} & \frac{17}{8} \end{pmatrix},$$
whose characteristic polynomial $\lambda^2 - 2\lambda + \frac{1}{64}$ has real eigenvalue $\lambda_+ = 1 + \frac{3\sqrt{7}}{8} > 1$ with eigenvector satisfying $u/v = -\frac{3/4}{\lambda_+ + 1/8} > -6$, lying strictly inside the feasible sector $\{v > 0,\, u + 6v > 0\}$. Thus arbitrarily small perturbations along this ray grow geometrically by $\lambda_+ > 1$ until exiting a fixed neighborhood, proving Lyapunov instability at $\omega = \frac{3}{2}$. For (4.7) at $\omega = \frac{7}{4}$, $b_1 = \frac{1}{2}$, $x_0 = 1$: $P \succ 0$ and $P - J_3^T P J_3 \succ 0$ are certified via exact rational $LDL^T$; for each of the six linear switching margins $m_i(q^* + e) = m_i(q^*) + g_i^T e$, Cauchy-Schwarz in the $P$-norm guarantees $|g_i^T e| \le \sqrt{e^T P e}\sqrt{g_i^T P^{-1} g_i} < m_i(q^*)$ on $\mathcal{E}$ whenever $2000\, g_i^T P^{-1} g_i < m_i(q^*)^2$. Hence $T_\omega^3$ is strictly affine and strictly $P$-contractive on $\mathcal{E}$, so $\mathcal{E}$ is positively invariant under the 3-cycle return map $T_\omega^3$ and every orbit entering $\mathcal{E}$ converges geometrically along $q_{k + 3j}$ to $q^*$. Exact rational iteration from $q_0 = (0, 0)$ yields $(q_{15} - q^*)^T P (q_{15} - q^*) < 2000$ at $k = 15$, proving non-convergence to $x^\star = 0$.

**Part (e):** Along unit normal $a_i$, let $t \ge 0$ be the old scalar coordinate ($q_{k-1}^{(i)} = t a_i$), $y := \langle a_i, x_k^{(i-1)} + q_{k-1}^{(i)} \rangle - b_i$, $\hat{t} = \max(y, 0)$, and $t^+ = \max(t + \omega(\hat{t} - t), 0)$. Holding all other blocks fixed, $G(q_{k,i-1}) - G(q_{k,i}) = \frac{1}{2}(t - y)^2 - \frac{1}{2}(t^+ - y)^2 = (t - t^+)\big(t - y - \frac{1}{2}(t - t^+)\big)$.
- *Case 1 (unclipped, $t^+ = t + \omega(\hat{t} - t) \ge 0$):* Since $t - t^+ = \omega(t - \hat{t})$, if $y \ge 0$ then $\hat{t} = y$ so $t - y = \frac{1}{\omega}(t - t^+)$, giving equality $\frac{2 - \omega}{2\omega}(t - t^+)^2$; if $y < 0$ then $\hat{t} = 0$, $t - t^+ = \omega t \ge 0$, and $t - y > t = \frac{1}{\omega}(t - t^+)$, giving $\ge \frac{2 - \omega}{2\omega}(t - t^+)^2$.
- *Case 2 (clipped, $t^+ = 0$):* Then $t + \omega(\hat{t} - t) < 0$ forces $t > 0$ and $t - \hat{t} > \frac{t}{\omega}$. Since $\hat{t} \ge y$, $t - y \ge t - \hat{t} > \frac{t}{\omega}$, hence $t(t - y - \frac{t}{2}) > t(\frac{t}{\omega} - \frac{t}{2}) = \frac{2 - \omega}{2\omega} t^2 = \frac{2 - \omega}{2\omega}(t - t^+)^2$.
This proves (4.9) and, by telescoping against $G \ge 0$, square-summability of dual increments $\sum_{k,i}\|q_k^{(i)} - q_{k-1}^{(i)}\|^2 \le \frac{2\omega}{2 - \omega} G(q_0) < \infty$ for every $\omega \in (0, 2)$. When $a_1, \dots, a_m$ are linearly independent ($A^T A \succ 0$), the dual objective $\Phi(t) = \frac{1}{2}\|x_0 - \sum_i t_i a_i\|^2 + \sum_i b_i t_i$ on $\mathbb{R}_+^m$ is strongly convex with unique minimizer $t^\star$, so by (4.9) the sequence $\{t_k\} \subset \mathbb{R}_+^m$ is bounded and satisfies $t_k^{(i)} - t_{k-1}^{(i)} \to 0$ for every $i$. Passing to the limit along any convergent subsequence $t_{k_j} \to \bar{t} \in \mathbb{R}_+^m$ in the continuous update $t_{k_j}^{(i)} = \max\big((1-\omega)t_{k_j-1}^{(i)} + \omega\max(y_{k_j}^{(i)}, 0),\, 0\big)$ yields $\bar{t}_i = \max\big((1-\omega)\bar{t}_i + \omega\max(\bar{y}_i, 0),\, 0\big)$, where $\bar{y}_i = \bar{t}_i - \frac{\partial \Phi}{\partial t_i}(\bar{t})$. Since $\omega > 0$, if $\bar{t}_i > 0$ this implies $\bar{t}_i = \max(\bar{y}_i, 0)$ and hence $\frac{\partial \Phi}{\partial t_i}(\bar{t}) = 0$, while if $\bar{t}_i = 0$ it implies $\max(\bar{y}_i, 0) = 0$ and hence $\frac{\partial \Phi}{\partial t_i}(\bar{t}) = -\bar{y}_i \ge 0$. Thus every cluster point $\bar{t}$ satisfies the KKT optimality conditions, forcing $\bar{t} = t^\star$, $t_k \to t^\star$, and $x_k^{(m)} \to x^\star$ for every $\omega \in (0, 2)$. $\square$

---

## 5. Verification and Scope

Run the standalone zero-float exact rational verification suite under strict `-O` and warning-as-error isolation:
```bash
python3 -B -I -O -W error verify.py
```
The script uses only allowlisted Python standard-library modules (`ast`, `json`, `os`, `sys`, `fractions.Fraction`), enforces an AST self-audit rejecting floats, complex numbers, `assert`, `/` true division, and `**`, strictly validates [prior-art.json](prior-art.json), executes fail-closed negative controls, and enforces exact per-section check counts (`EXPECTED_COUNTS`). It certifies exact rational `LDL^T` Gram factorizations for Theorem 1 ($N = 1, \dots, 5$) and Theorem 2 ($t = 2$), exact rational trajectories and KKT witnesses for Theorems 1–4, the $\omega = \frac{3}{2}$ instability branch and $\omega = \frac{7}{4}$ $k = 15$ 3-cycle-return ellipsoid trapping certificate, and the finite dual-projected replay, while universal quantifiers over all $N, m, \mathcal{H}$ and asymptotic convergence statements rest on the analytic proofs above.
