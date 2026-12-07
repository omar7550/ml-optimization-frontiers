# Complete Resolution of the Kim–Fessler (SIOPT 2018) FISTA and FPGM-OCG Performance Estimation Conjectures

## 1. Primary Source, Exact Setup, and Main Results

In their foundational Performance Estimation Problem (PEP) analysis of composite convex optimization, Donghwan Kim and Jeffrey A. Fessler formulated two relaxed SDP step-size design problems—**(HD)** for objective suboptimality and **(HD')** for the composite gradient mapping norm—and posed two explicit global-optimality conjectures supported by numerical SDP solves:

> **Primary Source:** Donghwan Kim and Jeffrey A. Fessler, *"Another Look at the Fast Iterative Shrinkage/Thresholding Algorithm (FISTA)"*, *SIAM Journal on Optimization*, Vol. 28, No. 1, pp. 223–250, 2018 (`DOI: 10.1137/16M108940X`, `arXiv:1608.03861v5`, OpenAlex `W2512211375`, 104 citations verified `2026-12-03`).

### 1.1 Exact Problem Formulations (`arXiv:1608.03861v5`, Sections 2–4)

Consider composite convex minimization $\min_{x \in \mathbb{R}^d} \{F(x) := f(x) + \phi(x)\}$ where $f \in \mathcal{C}_L^{1,1}(\mathbb{R}^d)$ is convex with $L$-Lipschitz gradient ($L > 0$), $\phi : \mathbb{R}^d \to \mathbb{R} \cup \{+\infty\}$ is proper, closed, and convex, and $X_*(F) := \arg\min_{x \in \mathbb{R}^d} F(x) \neq \emptyset$, with $\|x_0 - x_*\| \le R$ ($R > 0$) for some $x_* \in X_*(F)$. Denote the proximal gradient map by $p_L(y) := \arg\min_{x \in \mathbb{R}^d} \bigl\{f(y) + \langle x - y, \nabla f(y)\rangle + \frac{L}{2}\|x - y\|^2 + \phi(x)\bigr\}$ and the composite gradient mapping by $\tilde{\nabla} F(y) := -L(p_L(y) - y)$.

A fixed-step first-order method (**FSFOM**) with horizon $N \ge 1$ and step coefficients $\mathbf{h} = \{h_{i+1,k}\}_{0 \le k \le i \le N-1} \in \mathbb{R}^{N(N+1)/2}$ sets $y_0 = x_0$ and iterates, for $i = 0, \dots, N-1$:
$$x_{i+1} = p_L(y_i), \qquad y_{i+1} = y_i + \sum_{k=0}^i h_{i+1,k}(x_{k+1} - y_k) = y_i - \frac{1}{L}\sum_{k=0}^i h_{i+1,k}\tilde{\nabla} F(y_k).$$
Observe that $x_N = p_L(y_{N-1})$ and $\Omega := \{y_0, \dots, y_{N-1}, x_N\}$ depend **only** on the $N(N-1)/2$ active coefficients
$$\mathbf{h}_{\mathrm{act}} := \bigl\{h_{i,k} \;:\; 1 \le i \le N-1,\; 0 \le k \le i-1\bigr\} \in \mathbb{R}^{N(N-1)/2},$$
while the $N$ terminal entries $\{h_{N,k}\}_{k=0}^{N-1}$ (which would form an unused point $y_N$) never enter either PEP relaxation below. For $N = 1$, $\mathbf{h}_{\mathrm{act}}$ is empty.

Let $u_i = e_{i+1} \in \mathbb{R}^N$ ($i = 0, \dots, N-1$) and $v_i = e_{i+1} \in \mathbb{R}^{N+1}$ ($i = 0, \dots, N$) denote standard basis vectors. Define the symmetric $N \times N$ matrices (Eq. `(eq:ABCDF)`):
$$\check{A}_{i-1,i}(\mathbf{h}) := \frac{1}{2} u_i u_i^\top - \frac{1}{2}(u_{i-1} u_i^\top + u_i u_{i-1}^\top) + \frac{1}{2}\sum_{k=0}^{i-1} h_{i,k}(u_i u_k^\top + u_k u_i^\top) \quad (i = 1, \dots, N-1),$$
$$\check{D}_i(\mathbf{h}) := \frac{1}{2} u_i u_i^\top + \frac{1}{2}\sum_{j=1}^i \sum_{k=0}^{j-1} h_{j,k}(u_i u_k^\top + u_k u_i^\top) \quad (i = 0, \dots, N-1),$$
with the empty double sum equal to $0$ when $i = 0$, and let $\bar{A}_{i-1,i}(\mathbf{h}) := \operatorname{diag}(\check{A}_{i-1,i}(\mathbf{h}), 0)$ and $\bar{D}_i(\mathbf{h}) := \operatorname{diag}(\check{D}_i(\mathbf{h}), 0)$ be their $(N+1)\times(N+1)$ zero-padded lifts (Eq. `(eq:AD_)`).

#### Cost-Function Relaxed PEP `(D)` and Design Problem `(HD)` (Section 3.1 & 3.4)
Let $\Lambda \subset \mathbb{R}_{\ge 0}^{2N-1}$ denote the set of pairs $(\boldsymbol{\lambda}, \boldsymbol{\tau})$ with $\boldsymbol{\lambda} = (\lambda_1, \dots, \lambda_{N-1})^\top \in \mathbb{R}_{\ge 0}^{N-1}$ and $\boldsymbol{\tau} = (\tau_0, \dots, \tau_{N-1})^\top \in \mathbb{R}_{\ge 0}^N$ satisfying
$$\tau_0 = \lambda_1, \qquad \lambda_i - \lambda_{i+1} + \tau_i = 0 \;\; (i = 1, \dots, N-2), \qquad \lambda_{N-1} + \tau_{N-1} = 1$$
(for $N = 1$, $\Lambda$ reduces to $\tau_0 = 1$). Equivalently, $(\boldsymbol{\lambda}, \boldsymbol{\tau}) \in \Lambda$ if and only if
$$\tau_i \ge 0 \;\; (0 \le i \le N-1), \qquad \sum_{l=0}^{N-1} \tau_l = 1, \qquad \lambda_i = \sum_{l=0}^{i-1} \tau_l \;\; (1 \le i \le N-1). \tag{1}$$
With $\mathbf{S}(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}) := \sum_{i=1}^{N-1} \lambda_i \check{A}_{i-1,i}(\mathbf{h}) + \sum_{i=0}^{N-1} \tau_i \check{D}_i(\mathbf{h})$, the relaxed cost-function PEP dual (Eq. `(eq:D)`) and step-coefficient design problem (Eq. `(eq:HD)`) are:
$$\mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R) := \inf_{\substack{(\boldsymbol{\lambda}, \boldsymbol{\tau}) \in \Lambda \\ \gamma \in \mathbb{R}}} \left\{\frac{1}{2} L R^2 \gamma \;:\; M(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \gamma) := \begin{pmatrix} \mathbf{S}(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}) & \frac{1}{2}\boldsymbol{\tau} \\ \frac{1}{2}\boldsymbol{\tau}^\top & \frac{1}{2}\gamma \end{pmatrix} \succeq 0\right\}, \tag{D}$$
$$\hat{\mathbf{h}}_{\mathrm{D}} \in \arg\min_{\mathbf{h} \in \mathbb{R}^{N(N+1)/2}} \mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R). \tag{HD}$$

#### Composite-Gradient-Mapping Relaxed PEP `(D')` and Design Problem `(HD')` (Section 4.1 & 4.3)
Let $\Lambda' \subset \mathbb{R}_{\ge 0}^{3N+1}$ be the set of tuples $(\boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) \in \mathbb{R}_{\ge 0}^{N-1} \times \mathbb{R}_{\ge 0}^N \times \mathbb{R}_{\ge 0} \times \mathbb{R}_{\ge 0}^{N+1}$ satisfying
$$\tau_0 = \lambda_1, \qquad \lambda_i - \lambda_{i+1} + \tau_i = 0 \;\; (i = 1, \dots, N-2), \qquad \lambda_{N-1} + \tau_{N-1} = \eta, \qquad \sum_{i=0}^N \beta_i = 1$$
(for $N = 1$, $\tau_0 = \eta$ and $\beta_0 + \beta_1 = 1$). Equivalently,
$$\tau_i \ge 0, \qquad \lambda_i = \sum_{l=0}^{i-1} \tau_l \;\; (1 \le i \le N-1), \qquad \eta = \sum_{l=0}^{N-1} \tau_l, \qquad \beta_i \ge 0, \qquad \sum_{i=0}^N \beta_i = 1. \tag{2}$$
With $\mathbf{S}'(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) := \sum_{i=1}^{N-1} \lambda_i \bar{A}_{i-1,i}(\mathbf{h}) + \sum_{i=0}^{N-1} \tau_i \bar{D}_i(\mathbf{h}) + \frac{1}{2}\eta v_N v_N^\top - \sum_{i=0}^N \beta_i v_i v_i^\top$, the composite-gradient-mapping PEP dual (Eq. `(eq:D__)`) and design problem (Eq. `(eq:HD__)`) are:
$$\mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R) := \inf_{\substack{(\boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) \in \Lambda' \\ \gamma \in \mathbb{R}}} \left\{\frac{1}{2} L^2 R^2 \gamma \;:\; M'(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}, \gamma) := \begin{pmatrix} \mathbf{S}'(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) & \frac{1}{2}[\boldsymbol{\tau}^\top, 0]^\top \\ \frac{1}{2}[\boldsymbol{\tau}^\top, 0] & \frac{1}{2}\gamma \end{pmatrix} \succeq 0\right\}, \tag{D'}$$
$$\hat{\mathbf{h}}_{\mathrm{D'}} \in \arg\min_{\mathbf{h} \in \mathbb{R}^{N(N+1)/2}} \mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R). \tag{HD'}$$

#### Generalized FPGM (GFPGM) Family and the FISTA Sequence
Given any positive sequence $\mathbf{t} = (t_0, \dots, t_{N-1})^\top \in \mathbb{R}_{>0}^N$ with partial sums $T_i := \sum_{l=0}^i t_l$ satisfying
$$t_0 = 1, \qquad t_i > 0, \qquad t_i^2 \le T_i \quad (i = 0, \dots, N-1), \tag{3}$$
the GFPGM step-coefficient matrix $\mathbf{h}(\mathbf{t})$ is defined recursively (Eq. `(eq:h_gen_fpgm)`) for $1 \le i \le N-1$ by
$$h_{i,k}(\mathbf{t}) := \begin{cases}
\dfrac{t_i}{T_i}\left(t_k - \displaystyle\sum_{j=k+1}^{i-1} h_{j,k}(\mathbf{t})\right), & 0 \le k \le i-2, \\[10pt]
1 + \dfrac{(t_{i-1} - 1) t_i}{T_i}, & k = i-1.
\end{cases} \tag{4}$$
The **FISTA sequence** $\{t_i^{\mathrm{F}}\}_{i \ge 0}$ is defined by $t_0^{\mathrm{F}} := 1$ and $t_i^{\mathrm{F}} := \frac{1 + \sqrt{1 + 4(t_{i-1}^{\mathrm{F}})^2}}{2}$ for $i \ge 1$, so that $(t_i^{\mathrm{F}})^2 = T_i^{\mathrm{F}} := \sum_{l=0}^i t_l^{\mathrm{F}}$ for all $i \ge 0$.

### 1.2 Verbatim Statements of the Two Conjectures and Summary of Resolution

1. **Conjecture 1 (Section 3.4, `(HD)`):** Kim and Fessler conjectured that the FISTA choice $\mathbf{t}^{\mathrm{F}}$ (with $(t_i^{\mathrm{F}})^2 = T_i^{\mathrm{F}}$) in Lemma 3.1 is a global minimizer of `(HD)`, leaving a global optimality proof over all feasible points of `(HD)` as future work.
   - **Resolution (Theorem 1 — Confirmed & Strengthened to Strict Uniqueness):** We prove for every $N \ge 1$ that $\mathbf{h}^{\mathrm{FISTA}} := \mathbf{h}(\mathbf{t}^{\mathrm{F}})$ is the **unique** global minimizer of `(HD)` (on all active coefficients $\mathbf{h}_{\mathrm{act}} \in \mathbb{R}^{N(N-1)/2}$, with unique dual certificate $(\boldsymbol{\lambda}^{\mathrm{F}}, \boldsymbol{\tau}^{\mathrm{F}}, \gamma^{\mathrm{F}})$ and strict inequality $\mathcal{B}_{\mathrm{D}}(\mathbf{h}) > \mathcal{B}_{\mathrm{D}}(\mathbf{h}^{\mathrm{FISTA}})$ whenever $\mathbf{h}_{\mathrm{act}} \neq \mathbf{h}_{\mathrm{act}}^{\mathrm{FISTA}}$). We also establish strict Slater strong duality with the primal Gram SDP `(P2)`.

2. **Conjecture 2 (Section 4.3, `(HD')` and FPGM-OCG):** Kim and Fessler observed numerically that `(HD')` appears equivalent to the constrained quadratic program
   $$Q_N^* := \max_{\mathbf{t} \in \mathcal{T}_N} Q_N(\mathbf{t}), \qquad Q_N(\mathbf{t}) := \sum_{k=0}^{N-1}(T_k - t_k^2) + T_{N-1} = \sum_{i=0}^{N-1}\bigl((N - i + 1) t_i - t_i^2\bigr), \tag{QP}$$
   over $\mathcal{T}_N := \{\mathbf{t} \in \mathbb{R}_{\ge 0}^N : t_i^2 \le \sum_{l=0}^i t_l \;\; \forall i = 0, \dots, N-1\}$, and conjectured that the global minimizer $\hat{\mathbf{h}}_{\mathrm{D'}}$ of `(HD')` is $\mathbf{h}(\mathbf{t}^{\mathrm{KF}})$ (named **FPGM-OCG**), where
   $$t_i^{\mathrm{KF}} := \begin{cases} t_i^{\mathrm{F}}, & 0 \le i \le \lfloor N/2 \rfloor - 1, \\ \dfrac{N - i + 1}{2}, & \lfloor N/2 \rfloor \le i \le N-1. \end{cases} \tag{5}$$
   - **Resolution (Theorems 2 & 3 — Exact Reduction Proved; Conjecture 2 Confirmed on 120 Horizons and Refuted for All Even $N \ge 26$ and All $N \ge 216$):**
     - **Theorem 2** proves exact zero-gap equivalence between `(HD')` and `(QP)` for every $N \ge 1$, derives the **unique** global maximizer $\mathbf{t}^* \in \mathcal{T}_N$ with exact switching index
       $$m^*(N) := \#\bigl\{i \in \{0, \dots, N-1\} \;:\; 2 t_i^{\mathrm{F}} + i \le N + 1\bigr\}, \tag{6}$$
       certifies it via a closed-form algebraic Lagrangian identity $Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}) \ge \|\mathbf{t} - \mathbf{t}^*\|_2^2$, and proves that **FPGM-OCG$^\star$** ($\mathbf{h}^* := \mathbf{h}(\mathbf{t}^*)$) is the **unique** global minimizer of `(HD')` for every $N \ge 1$.
     - **Theorem 3** proves that $m^*(N) \le \lfloor N/2 \rfloor$ for all $N \ge 2$, and that Conjecture 2 (`m_{\mathrm{KF}} = \lfloor N/2 \rfloor`) holds **if and only if** $\Delta_{\lfloor N/2 \rfloor - 1} \le 3$ ($N$ even) or $\le 4$ ($N$ odd), where $\Delta_k := 2 t_k^{\mathrm{F}} - k$ is strictly increasing and grows as $\frac{1}{2}\ln(k+1) + \Theta(1)$. Exact rational arithmetic certifies $\Delta_{11} < 3 < \Delta_{12}$ and $\Delta_{106} < 4 < \Delta_{107}$: Conjecture 2 holds on the 120 horizons $\{1, \dots, 25\} \cup \{27, 29, \dots, 215\}$ and is **strictly false** ($\mathcal{B}_{\mathrm{D'}}(\mathbf{h}^{\mathrm{KF}}) > \mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*)$, certified by an explicit constructive lower bound) for **every even $N \ge 26$** and **every odd $N \ge 217$** (hence all $N \ge 216$), with switching-index deficit $\lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln(N/2) + O(1) \to \infty$ and quadratic-program gap $Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}^{\mathrm{KF}}) = \frac{1}{192}(\ln N)^3 + O((\ln N)^2) \to \infty$.

> **Scope Distinction:** Our theorems resolve Kim and Fessler's explicit conjectures for the **relaxed** composite PEP problems `(HD)` and `(HD')`. For the distinct **unrelaxed** composite PEP `(HP)` (using full smooth-convex interpolation and subgradient monotonicity), Jang, Das Gupta, and Ryu (*Math. Prog.* 2025, `arXiv:2305.15704`) constructed OptISTA achieving a factor-2 smaller constant than FISTA; similarly, for stronger composite gradient-mapping relaxations, Lee, Park, and Ryu (*NeurIPS* 2021, `arXiv:2106.10439`) achieved $O(1/N^4)$ on $\|\tilde{\nabla} F\|^2$. Those works operate on different PEP formulations and do not resolve `(HD)` or `(HD')`.

---

## 2. Structural Matrix Entries and Feasibility Preliminaries

**Lemma 1 (Exact Matrix Entries of $\mathbf{S}$ and $\mathbf{S}'$).**
*Let $N \ge 1$ and $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$.*
1. *For any $(\boldsymbol{\lambda}, \boldsymbol{\tau}) \in \Lambda$, the symmetric matrix $\mathbf{S} = \mathbf{S}(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}) \in \mathbb{S}^N$ has diagonal entries independent of $\mathbf{h}$:*
   $$S_{i,i} = \frac{1}{2}\sum_{l=0}^i \tau_l \qquad (i = 0, \dots, N-1), \tag{7}$$
   *and strictly lower-triangular entries ($0 \le k < i \le N-1$):*
   $$S_{i,k} = \begin{cases}
   \dfrac{1}{2}\Bigl(\bigl(\sum_{l=0}^i \tau_l\bigr) h_{i,i-1} - \sum_{l=0}^{i-1} \tau_l\Bigr), & k = i-1, \\[8pt]
   \dfrac{1}{2}\Bigl(\bigl(\sum_{l=0}^i \tau_l\bigr) h_{i,k} + \tau_i \displaystyle\sum_{j=k+1}^{i-1} h_{j,k}\Bigr), & 0 \le k \le i-2.
   \end{cases} \tag{8}$$
2. *For any $(\boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) \in \Lambda'$, the symmetric matrix $\mathbf{S}' = \mathbf{S}'(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) \in \mathbb{S}^{N+1}$ has diagonal entries independent of $\mathbf{h}$:*
   $$S'_{i,i} = \frac{1}{2}\sum_{l=0}^i \tau_l - \beta_i \quad (i = 0, \dots, N-1), \qquad S'_{N,N} = \frac{1}{2}\sum_{l=0}^{N-1} \tau_l - \beta_N, \tag{9}$$
   *while its off-diagonal entries satisfy $S'_{N,k} = 0$ for $0 \le k \le N-1$, and $S'_{i,k}$ for $0 \le k < i \le N-1$ is given verbatim by the right-hand side of `(8)`.*

*Proof.* By definition of $\check{A}_{i-1,i}(\mathbf{h})$ and $\check{D}_i(\mathbf{h})$, the coefficient of $u_i u_i^\top$ comes only from $\check{D}_0$ (weight $\frac{1}{2}\tau_0$) when $i = 0$, and from $\check{A}_{i-1,i}$ (weight $\frac{1}{2}\lambda_i$) plus $\check{D}_i$ (weight $\frac{1}{2}\tau_i$) when $1 \le i \le N-1$. By `(1)` (resp. `(2)`), $\lambda_i + \tau_i = \sum_{l=0}^i \tau_l$ for all $1 \le i \le N-1$ (and $\lambda_i = \sum_{l=0}^{i-1} \tau_l$), giving `(7)` and `(9)`. For $0 \le k < i \le N-1$, the term $u_i u_k^\top + u_k u_i^\top$ appears in $\check{A}_{i-1,i}$ with coefficient $\frac{1}{2}(h_{i,i-1} - 1)$ if $k = i-1$ and $\frac{1}{2} h_{i,k}$ if $k \le i-2$, and in $\check{D}_i$ with coefficient $\frac{1}{2}\sum_{j=k+1}^i h_{j,k}$ (since the inner sum over $k' < j$ hits $k' = k$ exactly for $j \in \{k+1, \dots, i\}$). Multiplying by $\lambda_i$ and $\tau_i$, summing, and substituting $\lambda_i + \tau_i = \sum_{l=0}^i \tau_l$ yields `(8)`. Padding by $0$ and adding $\frac{1}{2}\eta v_N v_N^\top - \sum_{i=0}^N \beta_i v_i v_i^\top$ yields `(9)` and $S'_{N,k} = 0$. $\square$

**Lemma 2 (Unique Triangular Reconstruction of $\mathbf{h}_{\mathrm{act}}$).**
*Let $N \ge 1$, $\gamma > 0$, $\mathbf{t} \in \mathbb{R}_{>0}^N$ with partial sums $T_i = \sum_{l=0}^i t_l$, $\tau_i = \gamma t_i$, and $\lambda_i = \gamma T_{i-1}$. Then a matrix $\mathbf{h}_{\mathrm{act}} \in \mathbb{R}^{N(N-1)/2}$ satisfies*
$$S_{i,k}(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}) = \frac{\gamma}{2} t_i t_k \qquad \forall\, 0 \le k < i \le N-1 \tag{10}$$
*if and only if $\mathbf{h}_{\mathrm{act}} = \mathbf{h}_{\mathrm{act}}(\mathbf{t})$ as defined in `(4)`.*

*Proof.* Dividing `(8)` by $\frac{\gamma}{2} > 0$, equation `(10)` becomes:
- For $k = i-1$ ($1 \le i \le N-1$): $T_i h_{i,i-1} - T_{i-1} = t_i t_{i-1}$. Since $T_i > 0$ and $T_{i-1} = T_i - t_i$, this has the unique solution $h_{i,i-1} = \frac{T_{i-1} + t_i t_{i-1}}{T_i} = 1 + \frac{(t_{i-1}-1)t_i}{T_i}$.
- For fixed $k \in \{0, \dots, N-3\}$ and $i = k+2, \dots, N-1$ inductively: $T_i h_{i,k} + t_i \sum_{j=k+1}^{i-1} h_{j,k} = t_i t_k$. Since $T_i > 0$, this uniquely determines $h_{i,k} = \frac{t_i}{T_i}\bigl(t_k - \sum_{j=k+1}^{i-1} h_{j,k}\bigr)$. $\square$

---

## 3. Theorem 1: Global Optimality and Strict Uniqueness of FISTA in `(HD)`

**Theorem 1 (Complete Resolution of Conjecture 1 — Section 3.4, Problem `(HD)`).**
*Let $N \ge 1$, $L > 0$, $R > 0$. Then:*
1. *(Global lower bound):* *For every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$,*
   $$\mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R) \ge \frac{L R^2}{2 T_{N-1}^{\mathrm{F}}} = \frac{L R^2}{2 (t_{N-1}^{\mathrm{F}})^2}. \tag{11}$$
2. *(Attainment by FISTA):* *The FISTA step-coefficient matrix $\mathbf{h}^{\mathrm{FISTA}} = \mathbf{h}(\mathbf{t}^{\mathrm{F}})$ with dual variables $\lambda_i^{\mathrm{F}} = T_{i-1}^{\mathrm{F}}/T_{N-1}^{\mathrm{F}}$, $\tau_i^{\mathrm{F}} = t_i^{\mathrm{F}}/T_{N-1}^{\mathrm{F}}$, and $\gamma^{\mathrm{F}} = 1/T_{N-1}^{\mathrm{F}}$ is feasible for `(D)` and attains equality in `(11)`.*
3. *(Strict global uniqueness):* *If $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$ has $\mathbf{h}_{\mathrm{act}} \neq \mathbf{h}_{\mathrm{act}}^{\mathrm{FISTA}}$, then*
   $$\mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R) > \frac{L R^2}{2 T_{N-1}^{\mathrm{F}}} \tag{12}$$
   *strictly (with an explicit positive lower bound on the gap). Moreover, at $\mathbf{h} = \mathbf{h}^{\mathrm{FISTA}}$, $(\boldsymbol{\lambda}^{\mathrm{F}}, \boldsymbol{\tau}^{\mathrm{F}}, \gamma^{\mathrm{F}})$ is the unique optimal dual certificate of `(D)`.*
4. *(Strong duality with primal Gram SDP `(P2)`):* *For every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$, the Gram SDP relaxation `(P2)` of `(P1)` admits an explicit strictly feasible Slater point, so $\mathcal{B}_{\mathrm{P2}}(\mathbf{h}, N, L, R) = \mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R)$; in particular, $\mathbf{h}^{\mathrm{FISTA}}$ is the unique global minimizer of $\mathcal{B}_{\mathrm{P2}}(\cdot, N, L, R)$.*

### Proof of Theorem 1

**Step 1 (Strict positivity $\gamma > 0$ and $2 \times 2$ minor reduction).**
Let $(\boldsymbol{\lambda}, \boldsymbol{\tau}) \in \Lambda$ and $\gamma \in \mathbb{R}$ be any feasible point of `(D)` for a given $\mathbf{h}$. From $M(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \gamma) \succeq 0$, the $(N, N)$ entry gives $\frac{1}{2}\gamma \ge 0$. If $\gamma = 0$, then for every $i \in \{0, \dots, N-1\}$ the $2 \times 2$ principal minor of $M$ on indices $\{i, N\}$ has determinant $-\frac{1}{4}\tau_i^2 \ge 0$, forcing $\tau_i = 0$ for all $i$, contradicting $\sum_{l=0}^{N-1} \tau_l = 1$. Hence $\gamma > 0$.

Define $t_i := \tau_i / \gamma \ge 0$ and $T_i := \sum_{l=0}^i t_l = \frac{1}{\gamma}\sum_{l=0}^i \tau_l$ for $i = 0, \dots, N-1$. By `(1)`, $\gamma T_{N-1} = \sum_{l=0}^{N-1} \tau_l = 1$, so $T_{N-1} > 0$ and $\gamma = 1/T_{N-1}$. Taking the Schur complement of the strictly positive corner $\frac{1}{2}\gamma$ in $M \succeq 0$ gives
$$\mathbf{W} := \mathbf{S}(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}) - \frac{1}{2\gamma}\boldsymbol{\tau}\boldsymbol{\tau}^\top \succeq 0. \tag{13}$$
By Lemma 1 (`(7)`), the diagonal entries of $\mathbf{W}$ are independent of $\mathbf{h}$:
$$W_{i,i} = \frac{1}{2}\sum_{l=0}^i \tau_l - \frac{\tau_i^2}{2\gamma} = \frac{\gamma}{2}(T_i - t_i^2) \ge 0 \qquad (i = 0, \dots, N-1). \tag{14}$$
Since $\gamma > 0$, this yields $t_i^2 \le T_i = \sum_{l=0}^i t_l$ for every $i \in \{0, \dots, N-1\}$, i.e., $\mathbf{t} \in \mathcal{T}_N$.

**Step 2 (Exact induction $t_i \le t_i^{\mathrm{F}}$ and $T_i \le T_i^{\mathrm{F}}$).**
We show by induction on $i = 0, \dots, N-1$ that $t_i \le t_i^{\mathrm{F}}$ and $T_i \le T_i^{\mathrm{F}}$, with $T_i = T_i^{\mathrm{F}}$ if and only if $t_l = t_l^{\mathrm{F}}$ for all $0 \le l \le i$:
- *Base case $i = 0$:* $t_0^2 \le t_0$ and $t_0 \ge 0$ give $t_0(t_0 - 1) \le 0$, so $t_0 \le 1 = t_0^{\mathrm{F}}$ and $T_0 \le 1 = T_0^{\mathrm{F}}$, with equality iff $t_0 = 1$.
- *Inductive step ($i \ge 1$):* Assuming $T_{i-1} \le T_{i-1}^{\mathrm{F}}$, the constraint $t_i^2 - t_i \le T_{i-1}$ and the FISTA recurrence $(t_i^{\mathrm{F}})^2 - t_i^{\mathrm{F}} = T_{i-1}^{\mathrm{F}}$ imply
  $$(t_i - t_i^{\mathrm{F}})(t_i + t_i^{\mathrm{F}} - 1) = (t_i^2 - t_i) - \bigl((t_i^{\mathrm{F}})^2 - t_i^{\mathrm{F}}\bigr) \le T_{i-1} - T_{i-1}^{\mathrm{F}} \le 0.$$
  Since $t_i \ge 0$ and $t_i^{\mathrm{F}} > 1$ for all $i \ge 1$, the factor $t_i + t_i^{\mathrm{F}} - 1 > 0$ is strictly positive. Therefore $t_i \le t_i^{\mathrm{F}}$, and consequently $T_i = T_{i-1} + t_i \le T_{i-1}^{\mathrm{F}} + t_i^{\mathrm{F}} = T_i^{\mathrm{F}}$, with $T_i = T_i^{\mathrm{F}}$ iff both $T_{i-1} = T_{i-1}^{\mathrm{F}}$ and $t_i = t_i^{\mathrm{F}}$.

Thus $\gamma = 1/T_{N-1} \ge 1/T_{N-1}^{\mathrm{F}}$, proving `(11)`. Part 2 follows immediately from Kim and Fessler's Lemma 3.1: at $\mathbf{h}^{\mathrm{FISTA}}$ and $(\boldsymbol{\lambda}^{\mathrm{F}}, \boldsymbol{\tau}^{\mathrm{F}}, \gamma^{\mathrm{F}})$, $M = \frac{1}{2 T_{N-1}^{\mathrm{F}}} [\mathbf{t}^{\mathrm{F}}; 1][\mathbf{t}^{\mathrm{F}}; 1]^\top \succeq 0$.

**Step 3 (Strict global uniqueness of $\mathbf{h}_{\mathrm{act}}^{\mathrm{FISTA}}$ and dual certificate).**
Let $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$ and let $(\boldsymbol{\lambda}, \boldsymbol{\tau}, \gamma)$ be any feasible point of `(D)` for $\mathbf{h}$. Set $\varepsilon := \gamma T_{N-1}^{\mathrm{F}} - 1 \ge 0$. Since $\gamma = 1/T_{N-1}$ and $0 \le t_l^{\mathrm{F}} - t_l$ for every $l \in \{0, \dots, N-1\}$,
$$\sum_{l=0}^{N-1} (t_l^{\mathrm{F}} - t_l) = T_{N-1}^{\mathrm{F}} - T_{N-1} = T_{N-1}\varepsilon \le T_{N-1}^{\mathrm{F}} \varepsilon.$$
Hence, for every $i \in \{0, \dots, N-1\}$,
$$0 \le t_i^{\mathrm{F}} - t_i \le T_{N-1}^{\mathrm{F}} \varepsilon, \qquad 0 \le T_i^{\mathrm{F}} - T_i \le T_{N-1}^{\mathrm{F}} \varepsilon, \tag{15}$$
and, using $T_i \le T_i^{\mathrm{F}} = (t_i^{\mathrm{F}})^2$ and $t_i \le t_i^{\mathrm{F}}$,
$$0 \le \frac{2}{\gamma} W_{i,i} = T_i - t_i^2 \le (t_i^{\mathrm{F}})^2 - t_i^2 = (t_i^{\mathrm{F}} + t_i)(t_i^{\mathrm{F}} - t_i) \le 2 t_i^{\mathrm{F}} T_{N-1}^{\mathrm{F}} \varepsilon. \tag{16}$$
Because $\mathbf{W} \succeq 0$, every off-diagonal entry satisfies $|W_{i,k}| \le \sqrt{W_{i,i} W_{k,k}}$, hence
$$\left|\frac{2}{\gamma} W_{i,k}\right| \le 2 \sqrt{t_i^{\mathrm{F}} t_k^{\mathrm{F}}}\, T_{N-1}^{\mathrm{F}} \varepsilon \qquad \forall\, 0 \le k < i \le N-1. \tag{17}$$
In particular:
- At $\varepsilon = 0$, `(15)` forces $\mathbf{t} = \mathbf{t}^{\mathrm{F}}$ (unique dual certificate) and `(17)` forces $\mathbf{W} = \mathbf{0}$, which by Lemma 2 forces $\mathbf{h}_{\mathrm{act}} = \mathbf{h}_{\mathrm{act}}^{\mathrm{FISTA}}$.
- Now suppose $\mathbf{h}_{\mathrm{act}} \neq \mathbf{h}_{\mathrm{act}}^{\mathrm{FISTA}}$ (possible only for $N \ge 2$). Let $(i, k)$ be the lexicographically smallest pair (smallest $k \in \{0, \dots, N-2\}$, then smallest $i \in \{k+1, \dots, N-1\}$) such that $\delta_h := |h_{i,k} - h_{i,k}^{\mathrm{FISTA}}| > 0$. Because $h_{j,k} = h_{j,k}^{\mathrm{FISTA}}$ for all $k+1 \le j \le i-1$, Lemma 1 and Lemma 2 give:
  - If $k = i-1$: $\frac{2}{\gamma} W_{i,i-1} = T_i h_{i,i-1} - T_{i-1} - t_i t_{i-1} = T_i^{\mathrm{F}}(h_{i,i-1} - h_{i,i-1}^{\mathrm{FISTA}}) - (T_i^{\mathrm{F}} - T_i) h_{i,i-1} + (T_{i-1}^{\mathrm{F}} - T_{i-1}) + (t_i^{\mathrm{F}} t_{i-1}^{\mathrm{F}} - t_i t_{i-1})$.
  - If $k \le i-2$: setting $H_{i,k} := \sum_{j=k+1}^{i-1} h_{j,k}^{\mathrm{FISTA}}$, $\frac{2}{\gamma} W_{i,k} = T_i h_{i,k} + t_i H_{i,k} - t_i t_k = T_i^{\mathrm{F}}(h_{i,k} - h_{i,k}^{\mathrm{FISTA}}) - (T_i^{\mathrm{F}} - T_i) h_{i,k} - (t_i^{\mathrm{F}} - t_i) H_{i,k} + (t_i^{\mathrm{F}} t_k^{\mathrm{F}} - t_i t_k)$.
  In both cases, using `(15)`, $0 \le t_i^{\mathrm{F}} t_k^{\mathrm{F}} - t_i t_k = t_i^{\mathrm{F}}(t_k^{\mathrm{F}} - t_k) + t_k(t_i^{\mathrm{F}} - t_i) \le (t_i^{\mathrm{F}} + t_k^{\mathrm{F}}) T_{N-1}^{\mathrm{F}} \varepsilon$, and `(17)` yields
  $$T_i^{\mathrm{F}} \delta_h \le K_{i,k}(\mathbf{h})\, T_{N-1}^{\mathrm{F}}\, \varepsilon, \tag{18}$$
  with explicit positive constant
  $$K_{i,k}(\mathbf{h}) := 2\sqrt{t_i^{\mathrm{F}} t_k^{\mathrm{F}}} + |h_{i,k}| + t_i^{\mathrm{F}} + t_k^{\mathrm{F}} + \begin{cases} 1, & k = i-1, \\ |H_{i,k}|, & k \le i-2. \end{cases}$$
  Therefore every feasible point of `(D)` at $\mathbf{h}$ satisfies $\varepsilon \ge \frac{T_i^{\mathrm{F}} \delta_h}{K_{i,k}(\mathbf{h}) T_{N-1}^{\mathrm{F}}} > 0$. Taking the infimum yields
  $$\mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R) \ge \left(1 + \frac{T_i^{\mathrm{F}} |h_{i,k} - h_{i,k}^{\mathrm{FISTA}}|}{K_{i,k}(\mathbf{h})\, T_{N-1}^{\mathrm{F}}}\right) \frac{L R^2}{2 T_{N-1}^{\mathrm{F}}} > \frac{L R^2}{2 T_{N-1}^{\mathrm{F}}},$$
  proving `(12)` constructively.

**Step 4 (Strict Slater feasibility of primal Gram SDP `(P2)`).**
Lifting $\mathbf{G} \in \mathbb{R}^{N \times d}$ in `(P1)` via $\mathbf{Z} := \mathbf{G}\mathbf{G}^\top \in \mathbb{S}_+^N$ and $\mathbf{g} := \mathbf{G}\boldsymbol{\nu} \in \mathbb{R}^N$ with $\begin{pmatrix} \mathbf{Z} & \mathbf{g} \\ \mathbf{g}^\top & 1 \end{pmatrix} \succeq 0$ gives the convex SDP `(P2)` whose exact conic dual is `(D)`:
$$\max_{\mathbf{Z}, \mathbf{g}, \boldsymbol{\delta}} \bigl\{L R^2 \delta_{N-1} \;:\; \operatorname{Tr}(\check{A}_{i-1,i}(\mathbf{h})\mathbf{Z}) \le \delta_{i-1} - \delta_i,\; \operatorname{Tr}(\check{D}_i(\mathbf{h})\mathbf{Z}) + g_i \le -\delta_i,\; \begin{pmatrix}\mathbf{Z}&\mathbf{g}\\\mathbf{g}^\top&1\end{pmatrix} \succeq 0\bigr\}.$$
For any $\mathbf{h}$, let $B(\mathbf{h}) := 1 + \max\bigl(\{|\operatorname{Tr}(\check{A}_{i-1,i}(\mathbf{h}))|\}_{i=1}^{N-1} \cup \{|\operatorname{Tr}(\check{D}_i(\mathbf{h}))|\}_{i=0}^{N-1}\bigr)$, and choose $\mathbf{Z} = \frac{1}{2 B(\mathbf{h})} \mathbf{I}_N$, $\mathbf{g} = \mathbf{0}$, and $\delta_i = -(i + 1)$ for $i = 0, \dots, N-1$. Then $\delta_{i-1} - \delta_i = +1 > \frac{1}{2} > \operatorname{Tr}(\check{A}_{i-1,i}(\mathbf{h})\mathbf{Z})$ for every $i = 1, \dots, N-1$, and $-\delta_i = i + 1 \ge 1 > \frac{1}{2} > \operatorname{Tr}(\check{D}_i(\mathbf{h})\mathbf{Z}) + g_i$ for every $i = 0, \dots, N-1$, while $\begin{pmatrix}\mathbf{Z} & \mathbf{0} \\ \mathbf{0}^\top & 1\end{pmatrix} \succ 0$ strictly. By Slater's theorem, strong duality $\mathcal{B}_{\mathrm{P2}}(\mathbf{h}, N, L, R) = \mathcal{B}_{\mathrm{D}}(\mathbf{h}, N, L, R)$ holds for every $\mathbf{h}$. $\square$

---

## 4. Theorem 2: Exact Reduction of `(HD')` to `(QP)` and Unique Global Optimizer FPGM-OCG$^\star$

**Theorem 2 (Exact Global Solution and Uniqueness for Problem `(HD')` — Section 4.3).**
*Let $N \ge 1$, $L > 0$, $R > 0$. Recall $\mathcal{T}_N := \{\mathbf{t} \in \mathbb{R}_{\ge 0}^N : t_i^2 \le \sum_{l=0}^i t_l \;\; \forall i = 0, \dots, N-1\}$ and $Q_N(\mathbf{t}) := \sum_{i=0}^{N-1}((N - i + 1) t_i - t_i^2)$.*
1. *(Exact reduction to `(QP)`):* *For every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$,*
   $$\mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R) \ge \frac{L^2 R^2}{Q_N^*}, \qquad Q_N^* := \max_{\mathbf{t} \in \mathcal{T}_N} Q_N(\mathbf{t}). \tag{19}$$
2. *(Exact closed-form unique maximizer of `(QP)`):* *Define the switching index*
   $$m^*(N) := \#\bigl\{i \in \{0, \dots, N-1\} \;:\; 2 t_i^{\mathrm{F}} + i \le N + 1\bigr\} \in \{1, \dots, N\} \tag{20}$$
   *and the vector $\mathbf{t}^* = (t_0^*, \dots, t_{N-1}^*)^\top \in \mathbb{R}_{>0}^N$ by*
   $$t_i^* := \begin{cases} t_i^{\mathrm{F}}, & 0 \le i \le m^*(N) - 1, \\ \dfrac{N - i + 1}{2}, & m^*(N) \le i \le N-1. \end{cases} \tag{21}$$
   *Then $\mathbf{t}^* \in \mathcal{T}_N$ satisfies $t_i^* \ge 1 > 0$ for all $i$. Define multipliers $\mu_i := 0$ for $m^*(N) \le i \le N-1$, and backward recursively for $i = m^*(N) - 1, \dots, 0$:*
   $$\mu_i := \frac{(N - i + 1) - 2 t_i^{\mathrm{F}} + \sum_{j=i+1}^{m^*(N)-1} \mu_j}{2 t_i^{\mathrm{F}} - 1}. \tag{22}$$
   *Then $\mu_i \ge 0$ for all $i$ (with $\mu_i > 0$ strictly for $0 \le i \le m^*(N) - 2$), and for **every** $\mathbf{t} \in \mathbb{R}^N$ the exact algebraic identity holds:*
   $$Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}) = \sum_{i=0}^{N-1} (1 + \mu_i)(t_i - t_i^*)^2 + \sum_{j=0}^{m^*(N)-1} \mu_j \left(\sum_{l=0}^j t_l - t_j^2\right). \tag{23}$$
   *In particular, for every $\mathbf{t} \in \mathcal{T}_N$,*
   $$Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}) \ge \|\mathbf{t} - \mathbf{t}^*\|_2^2 \ge 0, \tag{24}$$
   *so $\mathbf{t}^*$ is the unique global maximizer of `(QP)`.*
3. *(Attainment and strict global uniqueness of FPGM-OCG$^\star$ in `(HD')`):* *The GFPGM step-coefficient matrix $\mathbf{h}^* := \mathbf{h}(\mathbf{t}^*)$ (FPGM-OCG$^\star$) with the Lemma 4.1 dual variables $(\boldsymbol{\lambda}^*, \boldsymbol{\tau}^*, \eta^*, \boldsymbol{\beta}^*, \gamma^*)$ ($\gamma^* = \tau_0^* = 2/Q_N(\mathbf{t}^*)$) attains equality in `(19)`:*
   $$\mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*, N, L, R) = \frac{L^2 R^2}{Q_N(\mathbf{t}^*)} = \frac{L^2 R^2}{Q_N^*}. \tag{25}$$
   *Moreover, for every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$ with $\mathbf{h}_{\mathrm{act}} \neq \mathbf{h}_{\mathrm{act}}^*$, we have strict inequality $\mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R) > \mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*, N, L, R)$, and at $\mathbf{h} = \mathbf{h}^*$ the Lemma 4.1 dual certificate is unique.*
4. *(Strong duality with primal Gram SDP `(P2')`):* *For every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$, the Gram SDP relaxation `(P2')` of `(P1')` admits an explicit strictly feasible Slater point, so $\mathcal{B}_{\mathrm{P2'}}(\mathbf{h}, N, L, R) = \mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R)$.*

### Proof of Theorem 2

**Step 1 (Strict positivity $\gamma > 0$ and reduction to `(QP)`).**
Let $(\boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) \in \Lambda'$ and $\gamma \in \mathbb{R}$ be any feasible point of `(D')` for a given $\mathbf{h}$. From $M' \succeq 0$, the $(N+1, N+1)$ corner gives $\frac{1}{2}\gamma \ge 0$. If $\gamma = 0$, the $2 \times 2$ principal minors of $M'$ on $\{i, N+1\}$ force $\tau_i = 0$ for all $0 \le i \le N-1$; then `(2)` gives $\eta = \sum_{l=0}^{N-1} \tau_l = 0$, so Lemma 1 (`(9)`) gives $S'_{i,i} = -\beta_i \ge 0$ for all $0 \le i \le N$, forcing $\beta_i = 0$ for all $i$, contradicting $\sum_{i=0}^N \beta_i = 1$. Hence $\gamma > 0$.

Define $t_i := \tau_i / \gamma \ge 0$ and $T_i := \sum_{l=0}^i t_l$ for $i = 0, \dots, N-1$. Taking the Schur complement of the strictly positive scalar corner $\frac{1}{2}\gamma$ in $M' \succeq 0$ yields the $(N+1) \times (N+1)$ PSD matrix
$$\mathbf{W}' := \mathbf{S}'(\mathbf{h}, \boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}) - \frac{1}{2\gamma}\begin{pmatrix}\boldsymbol{\tau} \\ 0\end{pmatrix}\begin{pmatrix}\boldsymbol{\tau}^\top & 0\end{pmatrix} \succeq 0. \tag{26}$$
By Lemma 1 (`(9)`), the diagonal entries of $\mathbf{W}'$ are independent of $\mathbf{h}$:
$$W'_{i,i} = \frac{\gamma}{2}(T_i - t_i^2) - \beta_i \ge 0 \quad (0 \le i \le N-1), \qquad W'_{N,N} = \frac{\gamma}{2} T_{N-1} - \beta_N \ge 0. \tag{27}$$
Because $\beta_i \ge 0$ and $\gamma > 0$, `(27)` implies $T_i - t_i^2 \ge \frac{2}{\gamma}\beta_i \ge 0$ for all $0 \le i \le N-1$, so $\mathbf{t} \in \mathcal{T}_N$. Summing `(27)` over $i = 0, \dots, N$ and using $\sum_{i=0}^N \beta_i = 1$ gives the exact identity
$$\sum_{i=0}^N W'_{i,i} = \frac{\gamma}{2}\left[\sum_{k=0}^{N-1}(T_k - t_k^2) + T_{N-1}\right] - 1 = \frac{\gamma}{2} Q_N(\mathbf{t}) - 1 \ge 0, \tag{28}$$
where we reindexed $\sum_{k=0}^{N-1} \sum_{l=0}^k t_l + \sum_{l=0}^{N-1} t_l = \sum_{l=0}^{N-1}(N - l + 1) t_l$. Hence $Q_N(\mathbf{t}) > 0$ and $\frac{1}{2}\gamma \ge \frac{1}{Q_N(\mathbf{t})} \ge \frac{1}{Q_N^*}$, proving `(19)`.

**Step 2 (Properties of $m^*(N)$, feasibility of $\mathbf{t}^*$, and nonnegativity of $\boldsymbol{\mu}$).**
Define $s_i := 2 t_i^{\mathrm{F}} + i$ for $i \ge 0$. Since $(t_{i+1}^{\mathrm{F}} - \frac{1}{2})^2 = (t_i^{\mathrm{F}})^2 + \frac{1}{4} > (t_i^{\mathrm{F}})^2$ and $t_{i+1}^{\mathrm{F}} > \frac{1}{2}$, we have $t_{i+1}^{\mathrm{F}} - t_i^{\mathrm{F}} > \frac{1}{2}$, so
$$s_{i+1} - s_i = 2(t_{i+1}^{\mathrm{F}} - t_i^{\mathrm{F}}) + 1 > 2 \qquad \forall\, i \ge 0. \tag{29}$$
Hence $\{s_i\}_{i \ge 0}$ is strictly increasing with $s_0 = 2 \le N + 1$ for every $N \ge 1$. For $N = 1$, $m^*(1) = 1$, $\mathbf{t}^* = (1)$, $\mu_0 = 0$, and `(23)` reduces to $1 - (2 t_0 - t_0^2) = (t_0 - 1)^2$.

Now let $N \ge 2$. Since $s_0 = 2 < N + 1$ and $s_{N-1} = 2 t_{N-1}^{\mathrm{F}} + N - 1 > N + 1$ (as $t_{N-1}^{\mathrm{F}} > 1$ for $N \ge 2$), the integer $m := m^*(N)$ satisfies $1 \le m \le N-1$ and is uniquely characterized by
$$2 t_{m-1}^{\mathrm{F}} + (m - 1) \le N + 1 < 2 t_m^{\mathrm{F}} + m, \quad \text{equivalently} \quad t_{m-1}^{\mathrm{F}} \le \frac{N - m + 2}{2} \;\text{ and }\; \frac{N - m + 1}{2} < t_m^{\mathrm{F}}. \tag{30}$$
Verify feasibility $\mathbf{t}^* \in \mathcal{T}_N$ and $t_i^* \ge 1$:
- For $0 \le i \le m-1$: $t_i^* = t_i^{\mathrm{F}} \ge 1$ and $(t_i^*)^2 = T_i^*$.
- For $i = m$: $t_m^* = \frac{N - m + 1}{2} \ge 1$ (since $m \le N-1$). By `(30)`, $t_m^* < t_m^{\mathrm{F}}$, and since $T_{m-1}^* = T_{m-1}^{\mathrm{F}} = (t_m^{\mathrm{F}})^2 - t_m^{\mathrm{F}}$ and $t_m^* + t_m^{\mathrm{F}} - 1 > 1 > 0$,
  $$(t_m^*)^2 - T_m^* = \bigl((t_m^*)^2 - t_m^*\bigr) - \bigl((t_m^{\mathrm{F}})^2 - t_m^{\mathrm{F}}\bigr) = (t_m^* - t_m^{\mathrm{F}})(t_m^* + t_m^{\mathrm{F}} - 1) < 0.$$
- For $m+1 \le i \le N-1$: $t_i^* = \frac{N - i + 1}{2} \ge 1$ strictly decreases with $i$ while $T_i^*$ strictly increases, so $(t_i^*)^2 < (t_m^*)^2 < T_m^* < T_i^*$.

Verify dual feasibility $\mu_i \ge 0$ in `(22)` by backward induction from $i = m-1$ down to $0$:
- Denominators satisfy $2 t_i^{\mathrm{F}} - 1 \ge 1 > 0$ for all $i \ge 0$.
- At $i = m-1$: $(N - m + 2) - 2 t_{m-1}^{\mathrm{F}} = (N + 1) - s_{m-1} \ge 0$ by `(30)`, so $\mu_{m-1} \ge 0$.
- For $0 \le i \le m-2$: by `(29)` and `(30)`, $(N - i + 1) - 2 t_i^{\mathrm{F}} = (N + 1) - s_i > (N + 1) - s_{m-1} \ge 0$, and by the inductive hypothesis $\sum_{j=i+1}^{m-1} \mu_j \ge 0$, so $\mu_i > 0$ strictly.

**Step 3 (Exact algebraic Lagrangian identity `(23)`).**
Define $\mathcal{L}(\mathbf{t}) := Q_N(\mathbf{t}) - \sum_{j=0}^{m-1} \mu_j\bigl(t_j^2 - \sum_{l=0}^j t_l\bigr)$. Expanding $\mathcal{L}(\mathbf{t})$ coordinatewise:
$$\mathcal{L}(\mathbf{t}) = \sum_{i=0}^{N-1}\left[\Bigl((N - i + 1) + \sum_{j=i}^{m-1} \mu_j\Bigr) t_i - (1 + \mu_i) t_i^2\right],$$
where empty sums equal $0$ (so $\mu_i = 0$ and $\sum_{j=i}^{m-1} \mu_j = 0$ for $i \ge m$). Check the linear coefficient of $t_i$ in $\mathcal{L}(\mathbf{t})$:
- For $m \le i \le N-1$: $N - i + 1 = 2 t_i^* = 2(1 + \mu_i) t_i^*$.
- For $0 \le i \le m-1$: by `(22)`, $(N - i + 1) + \sum_{j=i+1}^{m-1} \mu_j = 2 t_i^{\mathrm{F}} + \mu_i(2 t_i^{\mathrm{F}} - 1)$, so adding $\mu_i$ to both sides gives
  $$(N - i + 1) + \sum_{j=i}^{m-1} \mu_j = 2(1 + \mu_i) t_i^{\mathrm{F}} = 2(1 + \mu_i) t_i^*.$$
Therefore every coordinate $i \in \{0, \dots, N-1\}$ completes the square identically:
$$\mathcal{L}(\mathbf{t}^*) - \mathcal{L}(\mathbf{t}) = \sum_{i=0}^{N-1} (1 + \mu_i)\bigl[(t_i^*)^2 - 2 t_i^* t_i + t_i^2\bigr] = \sum_{i=0}^{N-1} (1 + \mu_i)(t_i - t_i^*)^2.$$
Since $(t_j^*)^2 = T_j^*$ for every $0 \le j \le m-1$, we have $\mathcal{L}(\mathbf{t}^*) = Q_N(\mathbf{t}^*)$. Substituting $\mathcal{L}(\mathbf{t}) = Q_N(\mathbf{t}) + \sum_{j=0}^{m-1} \mu_j(\sum_{l=0}^j t_l - t_j^2)$ gives `(23)` identically for all $\mathbf{t} \in \mathbb{R}^N$. When $\mathbf{t} \in \mathcal{T}_N$, every term $\mu_j(\sum_{l=0}^j t_l - t_j^2) \ge 0$ and $1 + \mu_i \ge 1$, yielding `(24)`.

**Step 4 (Attainment and strict global uniqueness in `(HD')`).**
Since $\mathbf{t}^* \in \mathcal{T}_N$ has $t_0^* = 1$ and $t_i^* \ge 1 > 0$, Kim and Fessler's Lemma 4.1 applies directly to $\mathbf{h}^* = \mathbf{h}(\mathbf{t}^*)$ with $\gamma^* = \tau_0^* = 2/Q_N(\mathbf{t}^*)$, $\tau_i^* = t_i^* \tau_0^*$, $\lambda_i^* = T_{i-1}^* \tau_0^*$, $\eta^* = T_{N-1}^* \tau_0^*$, $\beta_i^* = \frac{1}{2}(T_i^* - (t_i^*)^2)\tau_0^*$ ($0 \le i \le N-1$), and $\beta_N^* = \frac{1}{2} T_{N-1}^* \tau_0^*$, producing $M' = \frac{\tau_0^*}{2} [\mathbf{t}^*; 0; 1][\mathbf{t}^*; 0; 1]^\top \succeq 0$ and proving `(25)`.

Now let $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$ and let $(\boldsymbol{\lambda}, \boldsymbol{\tau}, \eta, \boldsymbol{\beta}, \gamma)$ be any feasible point of `(D')` for $\mathbf{h}$. Set
$$\varepsilon := \frac{\gamma}{2} Q_N(\mathbf{t}^*) - 1 \ge 0, \qquad r := \sqrt{Q_N(\mathbf{t}^*)\,\varepsilon}.$$
Combining `(28)` and `(24)` yields
$$\sum_{i=0}^N W'_{i,i} = \frac{\gamma}{2} Q_N(\mathbf{t}) - 1 = \varepsilon - \frac{\gamma}{2}\bigl(Q_N(\mathbf{t}^*) - Q_N(\mathbf{t})\bigr) \le \varepsilon - \frac{\gamma}{2}\|\mathbf{t} - \mathbf{t}^*\|_2^2. \tag{29b}$$
Since $W'_{i,i} \ge 0$ for all $i$ and $\frac{\gamma}{2} \ge \frac{1}{Q_N(\mathbf{t}^*)}$, `(29b)` immediately implies both:
1. $\|\mathbf{t} - \mathbf{t}^*\|_2 \le \sqrt{\frac{2}{\gamma}\varepsilon} \le r$, and
2. $W'_{i,i} \le \varepsilon$ for all $i$ and $W'_{i,i} + W'_{k,k} \le \varepsilon$ for all $i \neq k$, so by AM-GM and $\mathbf{W}' \succeq 0$,
   $$|W'_{i,k}| \le \sqrt{W'_{i,i} W'_{k,k}} \le \frac{W'_{i,i} + W'_{k,k}}{2} \le \frac{\varepsilon}{2} \implies \left|\frac{2}{\gamma} W'_{i,k}\right| \le \frac{\varepsilon}{\gamma} \le \frac{Q_N(\mathbf{t}^*)}{2}\varepsilon = \frac{1}{2} r^2 \qquad (i \neq k). \tag{31}$$

At $\varepsilon = 0$, $r = 0$ forces $\mathbf{t} = \mathbf{t}^*$ and $\mathbf{W}' = \mathbf{0}$, which forces $\beta_i = \beta_i^*$ via `(27)` (unique dual certificate) and $\mathbf{h}_{\mathrm{act}} = \mathbf{h}_{\mathrm{act}}^*$ via Lemma 2.

If $\mathbf{h}_{\mathrm{act}} \neq \mathbf{h}_{\mathrm{act}}^*$ ($N \ge 2$), let $(i, k)$ be the lexicographically smallest pair (smallest $k$, then smallest $i > k$) with $h_{i,k} \neq h_{i,k}^*$. Write $\delta t_l := t_l - t_l^*$ and $\delta T_s := \sum_{l=0}^s \delta t_l$, so $|\delta t_l| \le r$, $|\delta t_i \delta t_k| \le \frac{1}{2}(\delta t_i^2 + \delta t_k^2) \le \frac{1}{2} r^2$, and by Cauchy–Schwarz $|\delta T_s| \le \sqrt{s+1}\, r$. Subtracting Lemma 2's identity at $(\mathbf{h}^*, \mathbf{t}^*)$ from Lemma 1's entry $\frac{2}{\gamma} W'_{i,k}$ gives:
- If $k = i-1$:
  $$T_i^*(h_{i,i-1} - h_{i,i-1}^*) = \frac{2}{\gamma} W'_{i,i-1} - \delta T_i h_{i,i-1} + \delta T_{i-1} + t_i^* \delta t_{i-1} + t_{i-1}^* \delta t_i + \delta t_i \delta t_{i-1}.$$
- If $k \le i-2$ (with $H_{i,k}^* := \sum_{j=k+1}^{i-1} h_{j,k}^* = \sum_{j=k+1}^{i-1} h_{j,k}$):
  $$T_i^*(h_{i,k} - h_{i,k}^*) = \frac{2}{\gamma} W'_{i,k} - \delta T_i h_{i,k} - \delta t_i H_{i,k}^* + t_i^* \delta t_k + t_k^* \delta t_i + \delta t_i \delta t_k.$$
Applying the triangle inequality and `(31)` gives in both cases
$$c_0 := T_i^* |h_{i,k} - h_{i,k}^*| \le r^2 + C_1 r, \tag{32}$$
where
$$C_1 := \sqrt{i+1}\,|h_{i,k}| + t_i^* + t_k^* + \begin{cases} \sqrt{i}, & k = i-1, \\ |H_{i,k}^*|, & k \le i-2. \end{cases} \tag{33}$$
Solving the quadratic $r^2 + C_1 r \ge c_0$ for $r \ge 0$ gives $r \ge \frac{2 c_0}{C_1 + \sqrt{C_1^2 + 4 c_0}} > 0$, hence
$$\varepsilon = \frac{\gamma}{2} Q_N(\mathbf{t}^*) - 1 = \frac{r^2}{Q_N(\mathbf{t}^*)} \ge \frac{1}{Q_N(\mathbf{t}^*)}\left(\frac{2 c_0}{C_1 + \sqrt{C_1^2 + 4 c_0}}\right)^2 =: \varepsilon_{\min}(\mathbf{h}) > 0. \tag{34}$$
Taking the infimum over all feasible dual points yields the constructive strict gap
$$\mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R) \ge \bigl(1 + \varepsilon_{\min}(\mathbf{h})\bigr)\, \mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*, N, L, R) > \mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*, N, L, R). \tag{35}$$

**Step 5 (Strict Slater feasibility of primal Gram SDP `(P2')`).**
Lifting $\bar{\mathbf{G}} \in \mathbb{R}^{(N+1) \times d}$ in `(P1')` via $\bar{\mathbf{Z}} = \bar{\mathbf{G}}\bar{\mathbf{G}}^\top \in \mathbb{S}_+^{N+1}$ and $\bar{\mathbf{g}} = \bar{\mathbf{G}}\boldsymbol{\nu} \in \mathbb{R}^{N+1}$ with $\begin{pmatrix}\bar{\mathbf{Z}} & \bar{\mathbf{g}} \\ \bar{\mathbf{g}}^\top & 1\end{pmatrix} \succeq 0$ gives the convex SDP `(P2')` whose exact conic dual is `(D')`:
$$\max_{\bar{\mathbf{Z}}, \bar{\mathbf{g}}, \boldsymbol{\delta}, \alpha} \left\{L^2 R^2 \alpha \;:\; \begin{array}{l}
\operatorname{Tr}(\bar{A}_{i-1,i}(\mathbf{h})\bar{\mathbf{Z}}) \le \delta_{i-1} - \delta_i \;\; (1 \le i \le N-1), \\
\operatorname{Tr}(\bar{D}_i(\mathbf{h})\bar{\mathbf{Z}}) + \bar{g}_i \le -\delta_i \;\; (0 \le i \le N-1), \\
\frac{1}{2}\bar{Z}_{N,N} \le \delta_{N-1},\quad -\bar{Z}_{i,i} \le -\alpha \;\; (0 \le i \le N), \quad \begin{pmatrix}\bar{\mathbf{Z}}&\bar{\mathbf{g}}\\\bar{\mathbf{g}}^\top&1\end{pmatrix} \succeq 0
\end{array}\right\}.$$
For any $\mathbf{h}$, let $B'(\mathbf{h}) := 1 + \max\bigl(\{\|\bar{A}_{i-1,i}(\mathbf{h})\|_F\}_{i=1}^{N-1} \cup \{\|\bar{D}_i(\mathbf{h})\|_F\}_{i=0}^{N-1}\bigr)$. Pick a small rational $\rho \in (0, 1)$ with $\rho \le \frac{1}{8 (N + 2)^2 B'(\mathbf{h})}$, and set
$$\bar{\mathbf{g}} = (-\rho, \dots, -\rho, 0)^\top \in \mathbb{R}^{N+1}, \qquad \bar{\mathbf{Z}} = \bar{\mathbf{g}}\bar{\mathbf{g}}^\top + \rho^3 \mathbf{I}_{N+1}, \qquad \alpha = -1,$$
$$\delta_i := \frac{\rho}{4} + (N - 1 - i)\cdot \frac{\rho}{4 N} \qquad (i = 0, \dots, N-1).$$
Verify strict feasibility:
- $\begin{pmatrix}\bar{\mathbf{Z}} & \bar{\mathbf{g}} \\ \bar{\mathbf{g}}^\top & 1\end{pmatrix}$ has Schur complement $\bar{\mathbf{Z}} - \bar{\mathbf{g}}\bar{\mathbf{g}}^\top = \rho^3 \mathbf{I}_{N+1} \succ 0$, hence is strictly positive definite.
- $\|\bar{\mathbf{Z}}\|_F \le \|\bar{\mathbf{g}}\|_2^2 + \sqrt{N+1}\,\rho^3 \le (N + 1)\rho^2$.
- For $1 \le i \le N-1$: $\operatorname{Tr}(\bar{A}_{i-1,i}(\mathbf{h})\bar{\mathbf{Z}}) \le B'(\mathbf{h})(N+1)\rho^2 \le \frac{\rho}{8(N+2)} < \frac{\rho}{4N} = \delta_{i-1} - \delta_i$.
- For $0 \le i \le N-1$: $\delta_i \le \frac{\rho}{2}$, so $\operatorname{Tr}(\bar{D}_i(\mathbf{h})\bar{\mathbf{Z}}) + \bar{g}_i \le B'(\mathbf{h})(N+1)\rho^2 - \rho \le -\frac{7}{8}\rho < -\frac{\rho}{2} \le -\delta_i$.
- $\frac{1}{2}\bar{Z}_{N,N} = \frac{1}{2}\rho^3 < \frac{\rho}{4} = \delta_{N-1}$.
- $-\bar{Z}_{i,i} < 0 < 1 = -\alpha$ for all $0 \le i \le N$.

Hence Slater's condition holds for every $\mathbf{h}$, yielding strong duality $\mathcal{B}_{\mathrm{P2'}}(\mathbf{h}, N, L, R) = \mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R)$. $\square$

---

## 5. Theorem 3: Exact Threshold Dichotomy and Refutation of Conjecture 2 (`FPGM-OCG`)

Define the FISTA excess sequence
$$\Delta_k := 2 t_k^{\mathrm{F}} - k \qquad (k \ge 0). \tag{36}$$

**Theorem 3 (Sharp Resolution of Conjecture 2 — Section 4.3, `FPGM-OCG`).**
*Let $\mathbf{t}^{\mathrm{KF}}$ be Kim and Fessler's conjectured FPGM-OCG parameter sequence `(5)` with switching index $m_{\mathrm{KF}} = \lfloor N/2 \rfloor$, and $\mathbf{h}^{\mathrm{KF}} := \mathbf{h}(\mathbf{t}^{\mathrm{KF}})$.*
1. *(Strict monotonicity and upper bound $m^*(N) \le \lfloor N/2 \rfloor$):* *The sequence $\{\Delta_k\}_{k \ge 0}$ satisfies $\Delta_0 = 2$ and*
   $$\Delta_{k+1} - \Delta_k = \sqrt{1 + 4(t_k^{\mathrm{F}})^2} - 2 t_k^{\mathrm{F}} = \frac{1}{\sqrt{1 + 4(t_k^{\mathrm{F}})^2} + 2 t_k^{\mathrm{F}}} > 0 \qquad \forall\, k \ge 0. \tag{37}$$
   *For every $N \ge 2$, $m^*(N) \le \lfloor N/2 \rfloor$, and $m^*(N) = \lfloor N/2 \rfloor$ holds if and only if*
   $$\Delta_{\lfloor N/2 \rfloor - 1} \le \begin{cases} 3, & N \text{ even}, \\ 4, & N \text{ odd}. \end{cases} \tag{38}$$
2. *(Exact rational threshold separation):* *The exact values satisfy*
   $$\Delta_{11} < 3 < \Delta_{12}, \qquad \Delta_{106} < 4 < \Delta_{107}, \qquad \Delta_{813} < 5 < \Delta_{814}. \tag{39}$$
   *(Specifically, $\Delta_{11} \approx 2.964855$, $\Delta_{12} \approx 3.000613$, $\Delta_{106} \approx 3.996698$, $\Delta_{107} \approx 4.001243$, $\Delta_{813} \approx 4.999902$, $\Delta_{814} \approx 5.000513$, each certified with exact rational interval bounds of width $< 10^{-23}$ in `verify.py`.)*
3. *(Complete horizon classification):*
   - **Conjecture 2 holds** ($\mathbf{h}^{\mathrm{KF}} = \mathbf{h}^*$, uniquely globally optimal for `(HD')`) **if and only if**
     $$N \in \{1, 2, \dots, 25\} \cup \{27, 29, 31, \dots, 215\} \qquad (120\text{ horizons in total}).$$
   - **Conjecture 2 is FALSE** for **every even $N \ge 26$** and **every odd $N \ge 217$** (hence for **all integers $N \ge 216$**): for every such $N$, $m^*(N) \le \lfloor N/2 \rfloor - 1$ (with the first deficit $\lfloor N/2 \rfloor - m^*(N) = 2$ occurring at $N = 1632$), the active step-coefficient matrix satisfies
     $$h_{m^*(N), m^*(N)-1}^{\mathrm{KF}} - h_{m^*(N), m^*(N)-1}^* = \frac{\bigl(t_{m^*(N)-1}^{\mathrm{F}} - 1\bigr)\, T_{m^*(N)-1}^{\mathrm{F}}\, \bigl(t_{m^*(N)}^{\mathrm{F}} - t_{m^*(N)}^*\bigr)}{\bigl(T_{m^*(N)-1}^{\mathrm{F}} + t_{m^*(N)}^{\mathrm{F}}\bigr)\bigl(T_{m^*(N)-1}^{\mathrm{F}} + t_{m^*(N)}^*\bigr)} > 0, \tag{40}$$
     the quadratic-program `(QP)` objective suffers the exact strictly positive deficit
     $$Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}^{\mathrm{KF}}) = \frac{1}{4}\sum_{i = m^*(N)}^{\lfloor N/2 \rfloor - 1} \bigl(2 t_i^{\mathrm{F}} + i - N - 1\bigr)^2 > 0, \tag{41}$$
     and the relaxed PEP value `(D')` is **strictly suboptimal**:
     $$\mathcal{B}_{\mathrm{D'}}(\mathbf{h}^{\mathrm{KF}}, N, L, R) \ge \bigl(1 + \varepsilon_{\min}(\mathbf{h}^{\mathrm{KF}})\bigr)\,\mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*, N, L, R) > \mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*, N, L, R), \tag{42}$$
     where $\varepsilon_{\min}(\mathbf{h}^{\mathrm{KF}}) > 0$ is given explicitly by `(32)`–`(34)` evaluated at $(i, k) = (m^*(N), m^*(N)-1)$.

### Proof of Theorem 3

**Part 1.** By the FISTA recurrence $2 t_{k+1}^{\mathrm{F}} = 1 + \sqrt{1 + 4(t_k^{\mathrm{F}})^2}$, subtracting $(k + 1) + (2 t_k^{\mathrm{F}} - k)$ gives `(37)`. Since $s_k = 2 t_k^{\mathrm{F}} + k = 2k + \Delta_k$, we have $s_1 = 2 + \sqrt{5} > 4$. Because $s_{k+1} - s_k > 2$ (`(29)`), induction gives for every $p \ge 1$:
$$s_p \ge s_1 + 2(p - 1) = 2p + \sqrt{5} > 2p + 2.$$
Taking $p = \lfloor N/2 \rfloor \ge 1$ (valid for every $N \ge 2$) gives $s_{\lfloor N/2 \rfloor} > 2\lfloor N/2 \rfloor + 2 \ge N + 1$. By `(20)`, this implies $m^*(N) \le \lfloor N/2 \rfloor$ for every $N \ge 2$. Moreover, $m^*(N) = \lfloor N/2 \rfloor$ iff $s_{\lfloor N/2 \rfloor - 1} \le N + 1$, i.e.,
$$2(\lfloor N/2 \rfloor - 1) + \Delta_{\lfloor N/2 \rfloor - 1} \le N + 1 \iff \Delta_{\lfloor N/2 \rfloor - 1} \le N + 3 - 2\lfloor N/2 \rfloor = \begin{cases} 3, & N \text{ even}, \\ 4, & N \text{ odd}. \end{cases}$$

**Part 2.** Since $t \mapsto \frac{1 + \sqrt{1 + 4t^2}}{2}$ is strictly increasing on $[0, \infty)$, exact rational brackets $a_k \le t_k^{\mathrm{F}} \le b_k$ propagate cleanly: any $a_{k+1} > \frac{1}{2}$ with $(2 a_{k+1} - 1)^2 \le 1 + 4 a_k^2$ satisfies $a_{k+1} \le t_{k+1}^{\mathrm{F}}$, and any $b_{k+1} > \frac{1}{2}$ with $(2 b_{k+1} - 1)^2 \ge 1 + 4 b_k^2$ satisfies $b_{k+1} \ge t_{k+1}^{\mathrm{F}}$. Propagating rational brackets with precision $10^{-25}$ (executed with exact integer arithmetic in `verify.py`) proves $2 b_{11} - 11 < 3 < 2 a_{12} - 12$, $2 b_{106} - 106 < 4 < 2 a_{107} - 107$, and $2 b_{813} - 813 < 5 < 2 a_{814} - 814$, establishing `(39)`.

**Part 3.** By monotonicity of $\Delta_k$ (`(37)`), `(38)`, and `(39)`:
- For even $N = 2p$: $\lfloor N/2 \rfloor - 1 = p - 1$, so $\Delta_{p-1} \le 3 \iff p - 1 \le 11 \iff N \le 24$. Thus Conjecture 2 holds for even $N \in \{2, 4, \dots, 24\}$ and fails for every even $N \ge 26$.
- For odd $N = 2p + 1$: $\lfloor N/2 \rfloor - 1 = p - 1$, so $\Delta_{p-1} \le 4 \iff p - 1 \le 106 \iff N \le 215$. Thus Conjecture 2 holds for odd $N \in \{1, 3, \dots, 215\}$ and fails for every odd $N \ge 217$.
- For gap $\ge 2$ on even $N = 2p$: $m^*(2p) \le p - 2 \iff s_{p-2} > 2p + 1 \iff \Delta_{p-2} > 5 \iff p - 2 \ge 814 \iff N \ge 1632$.

Now suppose $m := m^*(N) \le \lfloor N/2 \rfloor - 1$ (so $N \ge 26$ and $m \ge 12$, hence $t_{m-1}^{\mathrm{F}} > 1$). Since $t_j^{\mathrm{KF}} = t_j^* = t_j^{\mathrm{F}}$ for all $0 \le j \le m-1$, we have $T_{m-1}^{\mathrm{KF}} = T_{m-1}^* = T_{m-1}^{\mathrm{F}} > 0$ and $t_m^{\mathrm{KF}} = t_m^{\mathrm{F}} > \frac{N - m + 1}{2} = t_m^*$. By `(4)`,
$$h_{m, m-1}^{\mathrm{KF}} - h_{m, m-1}^* = (t_{m-1}^{\mathrm{F}} - 1)\left(\frac{t_m^{\mathrm{F}}}{T_{m-1}^{\mathrm{F}} + t_m^{\mathrm{F}}} - \frac{t_m^*}{T_{m-1}^{\mathrm{F}} + t_m^*}\right) = \frac{(t_{m-1}^{\mathrm{F}} - 1) T_{m-1}^{\mathrm{F}} (t_m^{\mathrm{F}} - t_m^*)}{(T_{m-1}^{\mathrm{F}} + t_m^{\mathrm{F}})(T_{m-1}^{\mathrm{F}} + t_m^*)} > 0,$$
proving `(40)`. Note that $\mathbf{h}^{\mathrm{KF}}$ and $\mathbf{h}^*$ agree on all pairs $(i, k)$ with $i < m$, so $(m, m-1)$ is an entry where $h_{m, m-1}^{\mathrm{KF}} \neq h_{m, m-1}^*$ and all earlier entries on column $m-1$ are vacuous; therefore `(32)`–`(35)` apply directly at $(i, k) = (m, m-1)$, proving `(42)`. Finally, completing the square in $Q_N(\mathbf{t})$ gives
$$Q_N(\mathbf{t}) = \sum_{i=0}^{N-1}\left[\left(\frac{N - i + 1}{2}\right)^2 - \left(t_i - \frac{N - i + 1}{2}\right)^2\right].$$
Since $\mathbf{t}^*$ and $\mathbf{t}^{\mathrm{KF}}$ agree on $0 \le i \le m-1$ and on $\lfloor N/2 \rfloor \le i \le N-1$, while $t_i^* = \frac{N - i + 1}{2}$ and $t_i^{\mathrm{KF}} = t_i^{\mathrm{F}}$ on $m \le i \le \lfloor N/2 \rfloor - 1$, subtracting yields `(41)`. $\square$

> **Remark (Magnitude of the First Counterexamples).** At the first counterexample $N = 26$, $t_{12}^{\mathrm{F}} = 7.5003066\dots$ exceeds $\frac{15}{2}$ by only $3.07 \times 10^{-4}$, producing a quadratic-program gap $Q_{26}(\mathbf{t}^*) - Q_{26}(\mathbf{t}^{\mathrm{KF}}) \approx 9.40 \times 10^{-8}$ out of $Q_{26}(\mathbf{t}^*) \approx 1041.0643893$—a relative difference of $9.03 \times 10^{-11}$, which is tiny relative to standard interior-point SDP tolerances ($\sim 10^{-7}$–$10^{-8}$). Even at $N = 40$, the relative QP gap is only $\approx 2.83 \times 10^{-6}$, and on odd horizons Conjecture 2 holds up to $N = 215$ (with first odd counterexample at $N = 217$, where $Q_{217}(\mathbf{t}^*) - Q_{217}(\mathbf{t}^{\mathrm{KF}}) \approx 3.86 \times 10^{-7}$ out of $Q_{217}(\mathbf{t}^*) \approx 451268.5904$).

---

## 6. Proposition 4: Exact Logarithmic Growth and the Corrected Algorithm FPGM-OCG$^\star$

**Proposition 4 (Two-Sided Logarithmic Bounds, Asymptotic Divergence, and FPGM-OCG$^\star$ Rates).**
1. *(Explicit two-sided logarithmic bounds on $\Delta_k$):* *For every integer $k \ge 0$,*
   $$\frac{3 - \ln 2}{2} + \frac{1}{2}\ln(k + 1) < \Delta_k \le 2 + \frac{1}{2}\ln(k + 1), \tag{43}$$
   *(with strict upper inequality for every $k \ge 1$), and the limit $C_{\mathrm{F}} := \lim_{k \to \infty} (\Delta_k - \frac{1}{2}\ln(k + 1)) \in \bigl[\frac{3 - \ln 2}{2}, 2\bigr]$ exists ($C_{\mathrm{F}} \approx 1.6465$; $\Delta_k - \frac{1}{2}\ln(k+1)$ decreases monotonically to $C_{\mathrm{F}}$, reaching $\approx 1.6464781$ at $k = 500{,}000$). Consequently, as $N \to \infty$,*
   $$\lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln\left(\frac{N}{2}\right) + O(1) \longrightarrow +\infty, \tag{44}$$
   $$Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}^{\mathrm{KF}}) = \frac{1}{192}(\ln N)^3 + O\bigl((\ln N)^2\bigr) \longrightarrow +\infty. \tag{45}$$
2. *(Corrected $O(1)$-memory algorithm **FPGM-OCG$^\star$** and convergence guarantees):* *Running GFPGM with the unique optimal sequence `(21)`—i.e., $y_0 = x_0$, $t_0^* = T_0^* = 1$, and for $i = 0, \dots, N-1$: $x_{i+1} = p_L(y_i)$ and (for $i \le N-2$)*
   $$y_{i+1} = x_{i+1} + \frac{(T_i^* - t_i^*) t_{i+1}^*}{t_i^* T_{i+1}^*}(x_{i+1} - x_i) + \frac{((t_i^*)^2 - T_i^*) t_{i+1}^*}{t_i^* T_{i+1}^*}(x_{i+1} - y_i),$$
   *where the second momentum term vanishes identically for all $0 \le i \le m^*(N) - 1$—generates the exact FSFOM iterates for $\hat{\mathbf{h}}_{\mathrm{D'}} = \mathbf{h}(\mathbf{t}^*)$ (Proposition 3.2) and satisfies, for every $F \in \mathcal{F}_L(\mathbb{R}^d)$ and $\|x_0 - x_*\| \le R$:*
   $$F(x_N) - F(x_*) \le \frac{L R^2}{2 T_{N-1}^*} \le \frac{4 L R^2}{N^2 + 5N + \frac{7}{4}} < \frac{4 L R^2}{N(N + 4)} \qquad (\forall\, N \ge 1), \tag{46}$$
   $$\min_{i \in \{0, \dots, N\}} \|\tilde{\nabla} F(x_i)\| \le \min_{x \in \Omega} \|\tilde{\nabla} F(x)\| \le \frac{L R}{\sqrt{Q_N(\mathbf{t}^*)}} \le \frac{L R}{\sqrt{Q_N(\mathbf{t}^{\mathrm{KF}})}} \le \frac{2\sqrt{6}\, L R}{N\sqrt{N - 2}} \qquad (\forall\, N \ge 3), \tag{47}$$
   *with strict improvement $\frac{LR}{\sqrt{Q_N(\mathbf{t}^*)}} < \frac{LR}{\sqrt{Q_N(\mathbf{t}^{\mathrm{KF}})}}$ for every even $N \ge 26$ and every odd $N \ge 217$.*

### Proof of Proposition 4

**Part 1.** Since $\Delta_0 = 2$ and $\Delta_j$ is strictly increasing (`(37)`), we have $2 t_j^{\mathrm{F}} = j + \Delta_j \ge j + 2$ for all $j \ge 0$. Thus
$$\Delta_{j+1} - \Delta_j = \frac{1}{\sqrt{1 + 4(t_j^{\mathrm{F}})^2} + 2 t_j^{\mathrm{F}}} < \frac{1}{4 t_j^{\mathrm{F}}} \le \frac{1}{2(j + 2)} < \frac{1}{2}\int_{j+1}^{j+2} \frac{dx}{x} = \frac{1}{2}\ln\frac{j+2}{j+1}.$$
Summing over $j = 0, \dots, k-1$ gives $\Delta_k < 2 + \frac{1}{2}\ln(k + 1)$ for all $k \ge 1$ (and equality at $k = 0$).

For the lower bound, write $\sqrt{1 + 4(t_j^{\mathrm{F}})^2} + 2 t_j^{\mathrm{F}} = 2(j + 2) + 2(\Delta_j - 2) + (\Delta_{j+1} - \Delta_j)$. Hence
$$0 < \frac{1}{2(j + 2)} - (\Delta_{j+1} - \Delta_j) = \frac{2(\Delta_j - 2) + (\Delta_{j+1} - \Delta_j)}{2(j + 2)\bigl(\sqrt{1 + 4(t_j^{\mathrm{F}})^2} + 2 t_j^{\mathrm{F}}\bigr)} \le \frac{\ln(j + 1) + 1}{4(j + 2)^2},$$
using $2(\Delta_j - 2) \le \ln(j+1)$, $\Delta_{j+1} - \Delta_j < \frac{1}{2(j+2)} < 1$, and $\sqrt{1 + 4(t_j^{\mathrm{F}})^2} + 2 t_j^{\mathrm{F}} \ge 2(j + 2)$. Since $g(x) := \frac{\ln x + 1}{x^2}$ has $g'(x) = \frac{-1 - 2\ln x}{x^3} < 0$ on $[1, \infty)$ and exact antiderivative $-\frac{\ln x + 2}{x}$,
$$\sum_{j=0}^{k-1}\left(\frac{1}{2(j + 2)} - (\Delta_{j+1} - \Delta_j)\right) \le \frac{1}{4}\sum_{m=2}^{\infty} \frac{\ln m + 1}{m^2} \le \frac{1}{4}\int_1^{\infty} \frac{\ln x + 1}{x^2}\,dx = \frac{1}{4}\cdot 2 = \frac{1}{2}.$$
Because $\sum_{j=0}^{k-1} \frac{1}{j+2} > \int_2^{k+2}\frac{dx}{x} = \ln\frac{k+2}{2} > \ln(k+1) - \ln 2$ (for all $k \ge 0$, checking $k = 0$ directly: $2 > \frac{3 - \ln 2}{2}$), we obtain
$$\Delta_k \ge 2 + \frac{1}{2}\sum_{j=0}^{k-1}\frac{1}{j+2} - \frac{1}{2} > \frac{3 - \ln 2}{2} + \frac{1}{2}\ln(k + 1) \qquad \forall\, k \ge 0.$$
Because the tail series converges absolutely and $\sum_{j=0}^{k-1} \frac{1}{j+2} - \ln(k+1)$ converges to $\gamma_{\mathrm{EM}} - 1$, $C_{\mathrm{F}} = \lim_{k \to \infty}(\Delta_k - \frac{1}{2}\ln(k+1))$ exists.

For `(44)`, `(30)` states $2(m^* - 1) + \Delta_{m^* - 1} \le N + 1 < 2 m^* + \Delta_{m^*}$. Subtracting $2 m^*$ and dividing by $2$ gives
$$\frac{\Delta_{m^* - 1} - 3}{2} \le \frac{N}{2} - m^*(N) < \frac{\Delta_{m^*} - 1}{2}.$$
Since $m^*(N) = \frac{N}{2} - O(\ln N)$, we have $\Delta_{m^*} = \frac{1}{2}\ln(N/2) + C_{\mathrm{F}} + o(1)$, yielding `(44)`. For `(45)`, set $K := \lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln N + O(1)$. For $i = m^* + r$ ($r = 0, \dots, K-1$), `(29)` and `(30)` give $2 t_i^{\mathrm{F}} + i - (N + 1) = 2 r + O(1)$ uniformly in $r$, so `(41)` evaluates to
$$Q_N(\mathbf{t}^*) - Q_N(\mathbf{t}^{\mathrm{KF}}) = \frac{1}{4}\sum_{r=0}^{K-1} (2r + O(1))^2 = \frac{1}{3} K^3 + O(K^2) = \frac{1}{192}(\ln N)^3 + O\bigl((\ln N)^2\bigr).$$

**Part 2.** By `(21)`, $(t_i^*)^2 = T_i^*$ for all $0 \le i \le m^*(N) - 1$, killing the $(x_{i+1} - y_i)$ term on those iterations. (Note also that the published Algorithm FPGM-OCG box in Section 4.3 of Kim and Fessler has a minor indexing typo `i = 1, ..., floor(N/2) - 2` where `i = 0, ..., floor(N/2) - 2` is intended so that $t_1$ is computed; Eq. `(eq:ti_rule__)` has the correct range.) For `(46)`, let $m := m^*(N) \in \{1, \dots, N\}$. Since $t_{m-1}^{\mathrm{F}} = \frac{m - 1 + \Delta_{m-1}}{2} \ge \frac{m + 1}{2}$,
$$T_{N-1}^* = (t_{m-1}^{\mathrm{F}})^2 + \sum_{k=m}^{N-1} \frac{N - k + 1}{2} \ge \frac{(m + 1)^2}{4} + \frac{(N - m + 1)(N - m + 2)}{4} - \frac{1}{2}.$$
Completing the square in $m$:
$$4 T_{N-1}^* \ge 2 m^2 - (2N + 1)m + N^2 + 3N + 1 = 2\left(m - \frac{2N + 1}{4}\right)^2 + \frac{N^2 + 5N + \frac{7}{4}}{2} \ge \frac{N^2 + 5N + \frac{7}{4}}{2},$$
so $2 T_{N-1}^* \ge \frac{N^2 + 5N + 7/4}{4} > \frac{N(N + 4)}{4}$, giving `(46)` via Theorem 3.3 of Kim and Fessler. Finally, `(47)` follows from Theorem 4.2 of Kim and Fessler, Theorem 2 (`Q_N(\mathbf{t}^*) \ge Q_N(\mathbf{t}^{\mathrm{KF}})` with strict inequality whenever $m^*(N) < \lfloor N/2 \rfloor$), and Kim and Fessler's Theorem 4.3 (`Q_N(\mathbf{t}^{\mathrm{KF}}) \ge \frac{1}{24} N^2(N - 2)` for $N \ge 3$). $\square$

---

## 7. Exact Rational and Symbolic Verification Summary

The standalone verifier `verify.py` (zero floats, zero `assert` statements, `-O`-safe, pure Python standard library) independently certifies every theorem and identity above:
1. **Exact rational matrix & `LDL^T` identities over $\mathbb{Q}$:** Exact assembly of $\check{A}_{i-1,i}$, $\check{D}_i$, $\mathbf{S}$, $\mathbf{S}'$, $M$, and $M'$ for rational GFPGM sequences across $N = 1, \dots, 12$, exact `LDL^T` PSD certification over $\mathbb{Q}$, exact recursive FSFOM–GFPGM equivalence, and exact strict-PD `LDL^T` certification of the Slater points for `(P2)` and `(P2')` ($N = 1, \dots, 8$).
2. **Exact symbolic verification over $\mathbb{Q}$ and $\mathbb{Q}(\sqrt{5})$:** Exact zero-residual verification of Theorem 1's rank-1 primal–dual saddle point for $N = 2$ over $\mathbb{Q}(\sqrt{5})$ ($\delta_1 = \frac{1}{2\phi^2} = \frac{3 - \sqrt{5}}{4}$), and exact zero-residual verification of Theorem 2's full `(HD')` solution, `LDL^T` PSD certificate, and Lagrangian identity `(23)` over $\mathbb{Q}$ ($N = 1, 2, 3$) and over $\mathbb{Q}(\sqrt{5})$ ($N = 4, 5$).
3. **Exact rational interval certification (`Fraction` brackets of width $< 10^{-23}$):** Verification of Theorem 1 (unique reconstruction and `(18)` gap bound) for $N = 1, \dots, 30$; Theorem 2 (unique $m^*(N)$, strictly positive $\mu_i$, exact `(23)` identity) for $N = 1, \dots, 45$ and $N \in \{100, 215, 216, 217, 220\}$; Theorem 3 ($\Delta_{11} < 3 < \Delta_{12}$, $\Delta_{106} < 4 < \Delta_{107}$, $\Delta_{813} < 5 < \Delta_{814}$, strict `(40)`–`(42)` counterexample bounds $\varepsilon_{\min}(\mathbf{h}^{\mathrm{KF}}) > 0$ at $N \in \{26, 28, 30, 40, 50, 100, 216, 217, 220\}$); and Proposition 4 (`(43)` and `(46)` across $k, N \le 200$).
4. **AST & hygiene self-audit:** Confirms zero `float`/`complex` constants or calls, zero `ast.Assert` nodes, zero host paths, and zero forbidden attribution strings across all deliverables.
