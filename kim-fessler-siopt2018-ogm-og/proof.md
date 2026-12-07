# Complete Resolution of the Kim–Fessler (SIOPT 2018) OGM-OG / $(\mathrm{HD}'')$ Conjectures

## 1. Problem Statement and Verbatim Source Definitions

**Primary source.** Donghwan Kim and Jeffrey A. Fessler, *"Generalizing the Optimized Gradient Method for Smooth Convex Minimization"*, **SIAM Journal on Optimization**, Vol. 28, No. 2, pp. 1920–1950 (2018); DOI `10.1137/17M112124X`; `arXiv:1607.06764v4`.

Let $\mathcal{F}_{0,L}(\mathbb{R}^d)$ denote the class of convex, continuously differentiable functions $f : \mathbb{R}^d \to \mathbb{R}$ with $L$-Lipschitz continuous gradient ($L > 0$) attaining a minimizer $x_* \in \arg\min_{x \in \mathbb{R}^d} f(x)$ with $\|x_0 - x_*\| \le R$ ($R > 0$). Fix an iteration horizon $N \ge 1$. A fixed-step first-order method ($\mathrm{FO}$) parameterized by lower-triangular step coefficients $\mathbf{h} = \{h_{i,k}\}_{0 \le k < i \le N} \in \mathbb{R}^{N(N+1)/2}$ generates iterates $x_0, \dots, x_N \in \mathbb{R}^d$ and primary iterates $y_i = x_{i-1} - \frac{1}{L}\nabla f(x_{i-1})$ via
$$
x_{i+1} = x_i - \frac{1}{L}\sum_{k=0}^{i} h_{i+1,k}\,\nabla f(x_k), \qquad i = 0, \dots, N-1.
$$

### 1.1 The Relaxed Gradient-Norm PEP $(\mathrm{P2}'')$, Its Dual $(\mathrm{D}'')$, and $(\mathrm{HD}'')$

Following Kim and Fessler (2018, Sections 4.1 and 5.1, labels `eq:ABCDF`, `eq:pPEP__`, `eq:S__`, `eq:D__`, `eq:Lam__`), let $u_i = e_{i+1} \in \mathbb{R}^{N+1}$ ($i = 0, \dots, N$) be the standard basis vectors and define the symmetric matrices in $\mathbb{S}^{N+1}$:
$$
\begin{aligned}
A_{i-1,i}(\mathbf{h}) &:= \frac{1}{2}(u_{i-1} - u_i)(u_{i-1} - u_i)^\top + \frac{1}{2}\sum_{k=0}^{i-1} h_{i,k}\bigl(u_i u_k^\top + u_k u_i^\top\bigr), && i = 1, \dots, N, \\
C_N &:= \frac{1}{2} u_N u_N^\top, \\
D_i(\mathbf{h}) &:= \frac{1}{2} u_i u_i^\top + \frac{1}{2}\sum_{j=1}^{i}\sum_{k=0}^{j-1} h_{j,k}\bigl(u_i u_k^\top + u_k u_i^\top\bigr), && i = 0, \dots, N.
\end{aligned}
$$
For any given unit vector $\nu \in \mathbb{R}^d$ ($\|\nu\| = 1$) and arbitrary $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$, the relaxed gradient-norm Performance Estimation Problem $(\mathrm{P2}'')$ (`eq:pPEP__`), taking extended values in $(-\infty, +\infty]$ (with $+\infty$ when unbounded, e.g., at $N = 1$, $h_{1,0} = -2$ for $d \ge 2$), is
$$
\mathcal{B}_{\mathrm{P2}''}(\mathbf{h}, N, d, L, R) := \sup_{\substack{G \in \mathbb{R}^{(N+1)\times d},\\ \delta \in \mathbb{R}^{N+1},\; \alpha \in \mathbb{R}}} L^2 R^2 \alpha
$$
subject to
$$
\begin{aligned}
\operatorname{Tr}\bigl(G^\top A_{i-1,i}(\mathbf{h}) G\bigr) &\le \delta_{i-1} - \delta_i, && i = 1, \dots, N, \\
\operatorname{Tr}\bigl(G^\top C_N G\bigr) &\le \delta_N, \\
\operatorname{Tr}\bigl(G^\top D_i(\mathbf{h}) G + \nu u_i^\top G\bigr) &\le -\delta_i, && i = 0, \dots, N, \\
\operatorname{Tr}\bigl(G^\top (-u_i u_i^\top) G\bigr) &\le -\alpha, && i = 0, \dots, N.
\end{aligned}
$$
(Note that in Kim–Fessler's notation $\mathbf{G} = [g_0, \dots, g_N]^\top \in \mathbb{R}^{(N+1)\times d}$ has rows $g_i^\top \in \mathbb{R}^{1\times d}$, so $\operatorname{Tr}(\mathbf{G}^\top M \mathbf{G}) = \operatorname{Tr}(M \mathbf{G}\mathbf{G}^\top)$ and $\operatorname{Tr}(\nu u_i^\top \mathbf{G}) = \langle \nu, g_i \rangle$; in the Gram-matrix lifted form $Z = \begin{pmatrix} \mathcal{G} & g \\ g^\top & 1 \end{pmatrix} \in \mathbb{S}_+^{N+2}$ with $\mathcal{G} = \mathbf{G}\mathbf{G}^\top$ and $g_i = \langle \nu, g_i \rangle$, every $Z \succeq 0$ of rank $\le d$ is realizable by some $(\mathbf{G}, \nu)$ in $\mathbb{R}^d$ with $\|\nu\| = 1$, and for $d \ge N + 1$ the relaxation is exact for all $Z \succeq 0$ of rank $\le N + 1$.)

Its Lagrangian dual SDP $(\mathrm{D}'')$ (`eq:D__`, `eq:Lam__`, `eq:S__`), taking extended values in $(-\infty, +\infty]$ (with $+\infty$ when infeasible, e.g., at $N = 1$, $h_{1,0} = -2$), is
$$
\mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R) := \inf_{\substack{(\lambda, \eta, \tau, \beta) \in \Lambda'',\; \gamma \in \mathbb{R}}} \left\{ \frac{1}{2} L^2 R^2 \gamma \;:\; M(\mathbf{h}, \lambda, \eta, \tau, \beta, \gamma) := \begin{pmatrix} S''(\mathbf{h}, \lambda, \eta, \tau, \beta) & \frac{1}{2}\tau \\ \frac{1}{2}\tau^\top & \frac{1}{2}\gamma \end{pmatrix} \succeq 0 \right\},
$$
where
$$
S''(\mathbf{h}, \lambda, \eta, \tau, \beta) := \sum_{i=1}^{N} \lambda_i A_{i-1,i}(\mathbf{h}) + \sum_{i=0}^{N} \tau_i D_i(\mathbf{h}) + \frac{1}{2}\eta\, u_N u_N^\top - \sum_{i=0}^{N} \beta_i u_i u_i^\top,
$$
and the dual polyhedron $\Lambda''$ is
$$
\Lambda'' := \left\{ (\lambda, \eta, \tau, \beta) \in \mathbb{R}_+^{N} \times \mathbb{R}_+ \times \mathbb{R}_+^{N+1} \times \mathbb{R}_+^{N+1} \;:\;
\begin{aligned}
&\tau_0 = \lambda_1, \quad \lambda_N + \tau_N = \eta, \quad \sum_{i=0}^N \beta_i = 1, \\
&\lambda_i - \lambda_{i+1} + \tau_i = 0 \quad (i = 1, \dots, N-1)
\end{aligned}
\right\}.
$$
Every feasible point of $(\mathrm{D}'')$ certifies $\min_{0 \le i \le N} \|\nabla f(x_i)\|^2 \le \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}, N, d, L, R) \le \mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R)$.

### 1.2 The $\mathrm{GOGM}'$ Family and the Two Conjectures of Section 5.4

Define the $\mathrm{GOGM}'$ parameter domain (`eq:gen_ogm_rule_`)
$$
\mathcal{T}_N := \left\{ t = (t_0, \dots, t_N) \in \mathbb{R}^{N+1} \;:\; t_0 = 1,\; t_i > 0,\; t_i^2 \le T_i := \sum_{l=0}^{i} t_l \quad (i = 0, \dots, N) \right\},
$$
and its enlarged relaxation (dropping $t_0 = 1$ and $t_i > 0$)
$$
\overline{\mathcal{T}}_N := \left\{ t \in \mathbb{R}_+^{N+1} \;:\; t_i^2 \le \sum_{l=0}^{i} t_l \quad (i = 0, \dots, N) \right\} \supset \mathcal{T}_N.
$$
For any $t \in \mathcal{T}_N$, the $\mathrm{GOGM}'$ step coefficients $\mathbf{h}^{\mathrm{GOGM}'}(t) \in \mathbb{R}^{N(N+1)/2}$ (`eq:hh_gen_ogm_`) are defined recursively for $i = 0, \dots, N-1$ by
$$
h_{i+1,k}(t) := \begin{cases}
\dfrac{t_{i+1}}{T_{i+1}}\left(2 t_k - \displaystyle\sum_{j=k+1}^{i} h_{j,k}(t)\right), & k = 0, \dots, i-1, \\[10pt]
1 + \dfrac{(2 t_i - 1) t_{i+1}}{T_{i+1}}, & k = i.
\end{cases}
$$
Whenever $\Phi(t) := \sum_{k=0}^N (T_k - t_k^2) > 0$, Kim and Fessler (Lemma 5.3 / Theorem 5.4, `lem:gogm_feas_`, `eq:gogm_g`) show that choosing $\tau_0 = \Phi(t)^{-1}$, $\gamma = \frac{1}{2}\tau_0$, $\tau_i = t_i \tau_0$, $\lambda_i = T_{i-1}\tau_0$, $\eta = T_N \tau_0$, $\beta_i = (T_i - t_i^2)\tau_0$ yields a rank-$1$ dual certificate $M = \tau_0 \mathbf{v}\mathbf{v}^\top \succeq 0$ with $\mathbf{v} = (t_0, \dots, t_N, \frac{1}{2})^\top$, proving
$$
\mathcal{B}_{\mathrm{D}''}\!\bigl(\mathbf{h}^{\mathrm{GOGM}'}(t), N, L, R\bigr) \le \frac{L^2 R^2}{4\,\Phi(t)}.
$$

In Section 5.4 (`sec:opt,grad,pep`), Kim and Fessler formulate the bilinear SDP optimization problem over all fixed-step methods (`eq:HD__`)
$$
\hat{\mathbf{h}}_{\mathrm{D}''} := \arg\min_{\mathbf{h} \in \mathbb{R}^{N(N+1)/2}} \mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R) \tag{$\mathrm{HD}''$}
$$
and the constrained concave quadratic program over $\mathcal{T}_N$ (`eq:quad`)
$$
\Phi^*(N) := \max_{t \in \mathcal{T}_N} \Phi(t), \qquad \Phi(t) := \sum_{k=0}^{N}\left(\sum_{l=0}^{k} t_l - t_k^2\right) = \sum_{i=0}^{N}\bigl((N - i + 1)\,t_i - t_i^2\bigr). \tag{QP}
$$
Let $\{a_k\}_{k \ge 0}$ denote the Nesterov sequence
$$
a_0 := 1, \qquad a_k := \frac{1 + \sqrt{1 + 4 a_{k-1}^2}}{2} \quad (k \ge 1),
$$
so that $a_k^2 = \sum_{l=0}^k a_l$ for all $k \ge 0$, and let $t^{\mathrm{KF}}(N)$ denote Kim and Fessler's candidate (`eq:opt_t`, defining OGM-OG):
$$
t^{\mathrm{KF}}_i(N) := \begin{cases}
a_i, & i = 0, 1, \dots, \lfloor N/2 \rfloor - 1, \\
\dfrac{N - i + 1}{2}, & i = \lfloor N/2 \rfloor, \dots, N.
\end{cases}
$$
Kim and Fessler pose two explicit conjectures in Section 5.4:
1. **Conjecture 1 (`eq:opt_t` optimality):** For all $N \ge 1$, $\hat{\mathbf{h}}_{\mathrm{D}''}$ in $(\mathrm{HD}'')$ — and equivalently the maximizer of $(\mathrm{QP})$ — is given by $\mathbf{h}^{\mathrm{KF}}(N) := \mathbf{h}^{\mathrm{GOGM}'}(t^{\mathrm{KF}}(N))$ with parameter sequence $t^{\mathrm{KF}}(N)$.
2. **Conjecture 2 (Equivalence of $(\mathrm{HD}'')$ and $(\mathrm{QP})$):** For all $N \ge 1$, solving the $(N+1)$-variable constrained quadratic program $(\mathrm{QP})$ over $\mathrm{GOGM}'$ is equivalent to solving the full $N(N+1)/2$-variable bilinear SDP $(\mathrm{HD}'')$.

---

## 2. Main Results

We completely resolve both conjectures for all $N \ge 1$:
- **Conjecture 2 is TRUE for all $N \ge 1$**, with **exact uniqueness** of the global minimizer $\hat{\mathbf{h}}_{\mathrm{D}''} = \mathbf{h}^*(N)$ in $\mathbb{R}^{N(N+1)/2}$, **zero-gap strong duality** $\mathcal{B}_{\mathrm{P2}''}(\mathbf{h}^*(N), N, d, L, R) = \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^*(N), N, L, R) = \frac{L^2 R^2}{4\Phi^*(N)}$ for all $d \ge N+1$ via a universal orthogonal primal witness, and **strict primal suboptimality** for every $\mathbf{h} \neq \mathbf{h}^*(N)$ (Theorems 1 and 2).
- **Conjecture 1 is REFUTED** for all even $N \ge 26$ and all odd $N \ge 217$ (hence for **every** $N \ge 216$), **PROVED EXACT** for all remaining horizons $N \in \{1, \dots, 25\} \cup \{27, 29, \dots, 215\}$, and **completely repaired** by an exact closed-form switchover index $m^*(N) = \min\{m \ge 1 : 2 a_m + m > N + 1\}$ whose lag $\lfloor N/2 \rfloor - m^*(N) \to +\infty$ logarithmically as $N \to \infty$ (Theorem 3).

---

## 3. Preliminary Properties of the Nesterov Sequence

**Lemma 1 (Exact monotonicity and unbounded drift of $d_k := 2 a_k - k$).**
*Define $d_k := 2 a_k - k$ and $S_k := 2 a_k + k = d_k + 2k$ for all $k \ge 0$. Then:*
1. *For every $k \ge 0$, $a_k \ge \frac{k+2}{2}$, $a_k \le k + 1$, and $a_k^2 = \sum_{l=0}^k a_l$.*
2. *For every $k \ge 0$, $d_k$ satisfies the exact telescoping identity*
   $$
   d_{k+1} - d_k = \sqrt{1 + 4 a_k^2} - 2 a_k = \frac{1}{\sqrt{1 + 4 a_k^2} + 2 a_k} > 0.
   $$
   *Hence $d_k$ is strictly increasing with $d_0 = 2$, $d_1 = \sqrt{5} > 2$, and $S_k$ is strictly increasing with $S_0 = 2$, $S_{k+1} - S_k > 2$.*
3. *For every $k \ge 0$, $d_{k+1} - d_k > \frac{1}{4k+5}$, so $d_n > 2 + \sum_{k=0}^{n-1} \frac{1}{4k+5} \to +\infty$ as $n \to \infty$. More sharply, $d_k = \frac{1}{2}\ln k + O(1)$.*

*Proof.*
(1) At $k = 0$, $a_0 = 1 = \frac{0+2}{2} \le 1$ and $a_0^2 = 1$. Inductively, $a_{k+1}^2 - a_{k+1} = a_k^2$ gives $a_{k+1}^2 = a_k^2 + a_{k+1} = \sum_{l=0}^{k+1} a_l$. Also $1 + 4 a_k^2 > (2 a_k)^2$ gives $a_{k+1} > a_k + \frac{1}{2}$, so $a_{k+1} \ge \frac{(k+1)+2}{2}$; and $1 + 4 a_k^2 < (2 a_k + 1)^2$ gives $a_{k+1} < a_k + 1 \le (k+1) + 1$.

(2) Since $2 a_{k+1} = 1 + \sqrt{1 + 4 a_k^2}$,
$$
d_{k+1} - d_k = \bigl(2 a_{k+1} - (k+1)\bigr) - (2 a_k - k) = \sqrt{1 + 4 a_k^2} - 2 a_k = \frac{(1 + 4 a_k^2) - 4 a_k^2}{\sqrt{1 + 4 a_k^2} + 2 a_k} = \frac{1}{\sqrt{1 + 4 a_k^2} + 2 a_k} > 0.
$$
Thus $S_{k+1} - S_k = (d_{k+1} - d_k) + 2 > 2$.

(3) Since $a_k \le k + 1$, $\sqrt{1 + 4 a_k^2} + 2 a_k < (2 a_k + 1) + 2 a_k = 4 a_k + 1 \le 4k + 5$, giving $d_{k+1} - d_k > \frac{1}{4k+5}$ and divergence of $d_n$ by the harmonic series. For the logarithmic rate, since $a_k \ge \frac{k+2}{2}$, we also have $d_{k+1} - d_k < \frac{1}{4 a_k} \le \frac{1}{2(k+2)}$, whence $d_k \le 2 + \frac{1}{2}\ln(k+2)$ and therefore $a_k = \frac{k}{2} + \frac{d_k}{2} = \frac{k}{2} + O(\ln k)$. Substituting $a_k = \frac{k}{2} + O(\ln k)$ back into $\frac{1}{\sqrt{1+4a_k^2}+2a_k} = \frac{1}{2k} + O\!\bigl(\frac{\ln k}{k^2}\bigr)$ and summing gives $d_k = \frac{1}{2}\ln k + C + o(1)$. $\square$

---

## 4. Theorem 1: Exact Global Solution of $(\mathrm{QP})$ for All $N \ge 1$

**Theorem 1 (Exact solution of $(\mathrm{QP})$ via algebraic sum-of-squares certificate).**
*For every integer $N \ge 1$, there exists a unique integer $m^*(N) \in \{1, \dots, N\}$ such that*
$$
S_{m^*(N)-1} \le N + 1 < S_{m^*(N)}, \qquad \text{equivalently } m^*(N) = \min\bigl\{m \ge 1 : 2 a_m + m > N + 1\bigr\}.
$$
*Define $t^*(N) \in \mathbb{R}^{N+1}$ by*
$$
t_i^*(N) := \begin{cases}
a_i, & i = 0, 1, \dots, m^*(N) - 1, \\
\dfrac{N - i + 1}{2}, & i = m^*(N), \dots, N.
\end{cases}
$$
*Then:*
1. *$t^*(N) \in \mathcal{T}_N \subset \overline{\mathcal{T}}_N$, with active constraints $T_i^* - (t_i^*)^2 = 0$ for $0 \le i \le m^*(N) - 1$ and strict slack $T_i^* - (t_i^*)^2 > 0$ for $m^*(N) \le i \le N$. In particular $\Phi^*(N) := \Phi(t^*(N)) > 0$.*
2. *Define multipliers $\mu^* = (\mu_0^*, \dots, \mu_N^*)$ by $\mu_i^* := 0$ for $i = m^*(N), \dots, N$ and backward recursion*
   $$
   \mu_j^* := \frac{(N - j + 1 - 2 a_j) + \sum_{k=j+1}^{m^*(N)-1} \mu_k^*}{2 a_j - 1}, \qquad j = m^*(N) - 1, \dots, 0.
   $$
   *Then $\mu_j^* \ge 0$ for all $j = 0, \dots, N$ (specifically $\mu_j^* > 0$ for all $0 \le j \le m^*(N) - 2$ and $\mu_{m^*(N)-1}^* \ge 0$, with $\mu_0^* = 0$ at $N = 1$).*
3. *For EVERY $t \in \mathbb{R}^{N+1}$ (without any constraint assumption), the exact algebraic identity*
   $$
   \Phi\bigl(t^*(N)\bigr) - \Phi(t) = \sum_{j=0}^{N} (1 + \mu_j^*)\bigl(t_j - t_j^*(N)\bigr)^2 + \sum_{i=0}^{N} \mu_i^* \left(\sum_{l=0}^{i} t_l - t_i^2\right)
   $$
   *holds identically. Consequently, $t^*(N)$ is the **unique global maximizer** of $\Phi$ over the entire relaxed domain $\overline{\mathcal{T}}_N$ (and hence over $\mathcal{T}_N$).*

*Proof.*
**Existence and uniqueness of $m^*(N)$.** Since $S_0 = 2 \le N + 1$ and $S_k$ is strictly increasing with $S_N = 2 a_N + N \ge 2 N + 2 > N + 1$, there is a unique $m^* = m^*(N) \in \{1, \dots, N\}$ satisfying $S_{m^*-1} \le N + 1 < S_{m^*}$.

**(1) Feasibility and active set.** Clearly $t_0^* = a_0 = 1$ and $t_i^* > 0$ for all $i$. For $0 \le i \le m^* - 1$, $t_i^* = a_i$ gives $T_i^* = \sum_{l=0}^i a_l = a_i^2 = (t_i^*)^2$. At $i = m^*$, $t_{m^*}^* = \frac{N - m^* + 1}{2}$, and the strict inequality $N + 1 < S_{m^*} = 2 a_{m^*} + m^*$ is equivalent to $t_{m^*}^* < a_{m^*}$. Because $x \mapsto x^2 - x$ is strictly increasing on $[\frac{1}{2}, \infty)$ and $a_{m^*} > t_{m^*}^* \ge \frac{1}{2}$,
$$
(t_{m^*}^*)^2 - t_{m^*}^* < a_{m^*}^2 - a_{m^*} = a_{m^*-1}^2 = T_{m^*-1}^*,
$$
which rearranges to $T_{m^*}^* - (t_{m^*}^*)^2 > 0$. For $m^* < i \le N$, we have $0 < t_i^* < t_{i-1}^*$ and $T_i^* > T_{i-1}^*$, so $T_i^* - (t_i^*)^2 > T_{i-1}^* - (t_{i-1}^*)^2 > 0$ inductively. Thus $t^*(N) \in \mathcal{T}_N$ and $\Phi^*(N) \ge T_N^* - (t_N^*)^2 > 0$.

**(2) Nonnegativity of $\mu^*$.** For every $0 \le j \le m^* - 1$, $a_j \ge 1$ so $2 a_j - 1 \ge 1 > 0$. Set $r_j := N - j + 1 - 2 a_j = (N + 1) - S_j$. By $S_{m^*-1} \le N + 1$, we have $r_{m^*-1} = N + 1 - S_{m^*-1} \ge 0$ (at $N = 1$, $m^* = 1$ and $S_0 = 2 = N + 1$, giving $r_0 = \mu_0^* = 0$), while for all $0 \le j \le m^* - 2$, strict monotonicity $S_j < S_{m^*-1} \le N + 1$ yields $r_j > 0$ strictly. By backward induction on $j = m^* - 1, \dots, 0$, $\mu_{m^*-1}^* = \frac{r_{m^*-1}}{2 a_{m^*-1} - 1} \ge 0$, and for $j \le m^* - 2$, both $r_j > 0$ and $\sum_{k=j+1}^{m^*-1} \mu_k^* \ge 0$, so $\mu_j^* > 0$.

**(3) Exact algebraic identity.** Observe that for EVERY $j \in \{0, \dots, N\}$, the multipliers satisfy the exact linear stationarity equation
$$
2(1 + \mu_j^*) t_j^* = N - j + 1 + \sum_{i=j}^{N} \mu_i^*. \tag{S}
$$
Indeed, for $j \ge m^*$, $\mu_i^* = 0$ for all $i \ge j$ and $2 t_j^* = N - j + 1$; for $0 \le j \le m^* - 1$, rearranging the defining backward recursion gives $(2 a_j - 1)\mu_j^* = (N - j + 1 - 2 a_j) + \sum_{i=j+1}^{N} \mu_i^*$, i.e. $2(1 + \mu_j^*) a_j = N - j + 1 + \sum_{i=j}^{N} \mu_i^*$.

Now expand the right-hand side $Q(t)$ of the claimed identity using $\sum_{i=0}^N \mu_i^* \sum_{l=0}^i t_l = \sum_{j=0}^N \bigl(\sum_{i=j}^N \mu_i^*\bigr) t_j$:
$$
\begin{aligned}
Q(t) &:= \sum_{j=0}^{N} (1 + \mu_j^*)(t_j - t_j^*)^2 + \sum_{i=0}^{N} \mu_i^* \left(\sum_{l=0}^{i} t_l - t_i^2\right) \\
&= \sum_{j=0}^{N} \Bigl[ (1 + \mu_j^* - \mu_j^*) t_j^2 + \Bigl(-2(1 + \mu_j^*) t_j^* + \sum_{i=j}^{N} \mu_i^*\Bigr) t_j + (1 + \mu_j^*)(t_j^*)^2 \Bigr].
\end{aligned}
$$
By $(\mathrm{S})$, the coefficient of $t_j$ is identically $-(N - j + 1)$, so
$$
Q(t) = -\Phi(t) + \sum_{j=0}^{N} (1 + \mu_j^*)(t_j^*)^2.
$$
Evaluating at $t = t^*$ gives $Q(t^*) = \sum_{i=0}^N \mu_i^*(T_i^* - (t_i^*)^2) = 0$ by complementary slackness ($\mu_i^* = 0$ for $i \ge m^*$ and $T_i^* - (t_i^*)^2 = 0$ for $i < m^*$). Hence $\sum_{j=0}^N (1 + \mu_j^*)(t_j^*)^2 = \Phi(t^*)$, and $Q(t) = \Phi(t^*) - \Phi(t)$ identically for all $t \in \mathbb{R}^{N+1}$.

Finally, for any $t \in \overline{\mathcal{T}}_N$, every term $(1 + \mu_j^*)(t_j - t_j^*)^2 \ge 0$ (with $1 + \mu_j^* \ge 1 > 0$) and $\mu_i^*(\sum_{l=0}^i t_l - t_i^2) \ge 0$, so $\Phi(t^*) \ge \Phi(t)$, with equality if and only if $t_j = t_j^*$ for all $j = 0, \dots, N$. $\square$

### Boundary Cases ($N = 1, 2, 3, 4, 5$)

| $N$ | $m^*(N)$ | Exact $t^*(N)$ | Exact $\mu^*(N)$ | Exact $\Phi^*(N)$ | Exact $\alpha^*(N) = \frac{1}{4\Phi^*(N)}$ |
|---|---|---|---|---|---|
| $1$ | $1$ | $(1, \frac{1}{2})$ | $(0, 0)$ | $\frac{5}{4}$ | $\frac{1}{5}$ |
| $2$ | $1$ | $(1, 1, \frac{1}{2})$ | $(1, 0, 0)$ | $\frac{13}{4}$ | $\frac{1}{13}$ |
| $3$ | $1$ | $(1, \frac{3}{2}, 1, \frac{1}{2})$ | $(2, 0, 0, 0)$ | $\frac{13}{2}$ | $\frac{1}{26}$ |
| $4$ | $2$ | $(1, \varphi, \frac{3}{2}, 1, \frac{1}{2})$ | $(2 + \frac{3\sqrt{5}}{5}, -1 + \frac{3\sqrt{5}}{5}, 0, 0, 0)$ | $\frac{16 + 3\sqrt{5}}{2}$ | $\frac{16 - 3\sqrt{5}}{422}$ |

*(Here $\varphi = \frac{1+\sqrt{5}}{2}$ satisfies $\varphi^2 = \varphi + 1$; for $N = 1, 2, 3$, all objects are purely rational; for $N = 4, 5$, all objects live exactly in $\mathbb{Q}(\sqrt{5})$; for $N = 6, 7$, $m^* = 3$ and all objects live exactly in the quartic field $\mathbb{Q}(a_2)$ with minimal polynomial $a_2^4 - 2 a_2^3 - 2 a_2^2 + 3 a_2 + 1 = 0$.)*

---

## 5. Theorem 2: Exact Equivalence of $(\mathrm{HD}'')$ and $(\mathrm{QP})$, Uniqueness, Strong Duality, and Direct Primal Strict Suboptimality

**Theorem 2 (Affirmative resolution of Conjecture 2 for all $N \ge 1$).**
*Fix any $N \ge 1$, $L > 0$, $R > 0$ (at $R = 0$, all gradients vanish identically and objective uniqueness does not extend), and define $\mathbf{h}^*(N) := \mathbf{h}^{\mathrm{GOGM}'}(t^*(N)) \in \mathbb{R}^{N(N+1)/2}$ and $\alpha^*(N) := \frac{1}{4\Phi^*(N)}$. Then:*
1. **(Dimension-independent global dual lower bound and uniqueness in $(\mathrm{HD}'')$.)** *For every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$ (with extended values in $(-\infty, +\infty]$),*
   $$
   \mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R) \ge \frac{L^2 R^2}{4\,\Phi^*(N)},
   $$
   *with equality **if and only if** $\mathbf{h} = \mathbf{h}^*(N)$. Moreover, at $\mathbf{h} = \mathbf{h}^*(N)$ the optimal dual tuple $(\lambda^*, \eta^*, \tau^*, \beta^*, \gamma^*)$ is unique and equals the rank-$1$ certificate of Kim–Fessler Lemma 5.3 evaluated at $t^*(N)$.*
2. **(Universal orthogonal primal witness and zero-gap strong duality.)** *For every $d \ge N + 1$, define*
   $$
   d_i^* := \alpha^*(N)(1 + \mu_i^*) > 0, \qquad g_i^* := -\sum_{j=i}^{N} d_j^* = -2 d_i^* t_i^*(N), \qquad \delta_i^* := \frac{1}{2} d_i^* + \sum_{j=i+1}^{N} d_j^* \qquad (i = 0, \dots, N),
   $$
   *and set $G^* := \operatorname{diag}(\sqrt{d_0^*}, \dots, \sqrt{d_N^*}) \in \mathbb{R}^{(N+1)\times (N+1)}$ (padded with zeros if $d > N + 1$) and $\nu^* := \sum_{i=0}^N \frac{g_i^*}{\sqrt{d_i^*}} e_i \in \mathbb{R}^d$. Then $\|\nu^*\| = 1$, and $(G^*, \delta^*, \alpha^*(N))$ is **simultaneously feasible** for $(\mathrm{P2}'')$ for **every** $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$. In particular, strong duality holds with zero gap at $\mathbf{h}^*(N)$:*
   $$
   \mathcal{B}_{\mathrm{P2}''}\bigl(\mathbf{h}^*(N), N, d, L, R\bigr) = \mathcal{B}_{\mathrm{D}''}\bigl(\mathbf{h}^*(N), N, L, R\bigr) = \frac{L^2 R^2}{4\,\Phi^*(N)} \qquad (\forall d \ge N + 1).
   $$
3. **(Direct primal strict suboptimality for every $\mathbf{h} \neq \mathbf{h}^*(N)$.)** *For every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2} \setminus \{\mathbf{h}^*(N)\}$ and every $d \ge N + 1$, an explicit single-entry off-diagonal perturbation of the Gram matrix $Z^*(N)$ yields*
   $$
   \mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R) \ge \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}, N, d, L, R) > \frac{L^2 R^2}{4\,\Phi^*(N)}.
   $$
   *Thus $\mathbf{h}^*(N)$ is the unique global minimizer of both $\min_{\mathbf{h}} \mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R)$ and $\min_{\mathbf{h}} \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}, N, d, L, R)$ ($d \ge N + 1$).*

*Proof.*
### Proof of Part (1)
Let $(\mathbf{h}, \lambda, \eta, \tau, \beta, \gamma)$ be any feasible point of $(\mathrm{HD}'')$, so $(\lambda, \eta, \tau, \beta) \in \Lambda''$ and $M = \begin{pmatrix} S'' & \frac{1}{2}\tau \\ \frac{1}{2}\tau^\top & \frac{1}{2}\gamma \end{pmatrix} \succeq 0$.

**Step 1 ($\mathbf{h}$-invariance of the diagonal of $S''$).** From the flow-balance equalities in $\Lambda''$, setting $T_i := \sum_{l=0}^i \tau_l$ ($i = 0, \dots, N$) yields $\lambda_i = T_{i-1}$ ($i = 1, \dots, N$) and $\eta = T_N$. In the definitions of $A_{i-1,i}(\mathbf{h})$ and $D_i(\mathbf{h})$, every term containing $h_{j,k}$ multiplies $u_i u_k^\top + u_k u_i^\top$ with $k < i$, which has identically zero diagonal. Hence the diagonal of $S''(\mathbf{h}, \lambda, \eta, \tau, \beta)$ is completely independent of $\mathbf{h}$:
$$
S''_{ii} = \begin{cases}
\frac{1}{2}\lambda_1 + \frac{1}{2}\tau_0 - \beta_0 = \tau_0 - \beta_0 = T_0 - \beta_0, & i = 0, \\
\frac{1}{2}\lambda_i + \frac{1}{2}\lambda_{i+1} + \frac{1}{2}\tau_i - \beta_i = \lambda_{i+1} - \beta_i = T_i - \beta_i, & 1 \le i \le N-1, \\
\frac{1}{2}\lambda_N + \frac{1}{2}\tau_N + \frac{1}{2}\eta - \beta_N = \eta - \beta_N = T_N - \beta_N, & i = N.
\end{cases}
$$
Thus $S''_{ii} = T_i - \beta_i$ for all $i = 0, \dots, N$ and all $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$.

**Step 2 (Strict positivity $\gamma > 0$).** Since $M \succeq 0$, $\gamma \ge 0$. If $\gamma = 0$, every $2 \times 2$ principal minor $\begin{pmatrix} S''_{ii} & \frac{1}{2}\tau_i \\ \frac{1}{2}\tau_i & 0 \end{pmatrix} \succeq 0$ forces $\tau_i = 0$ for all $i$, hence $T_i = 0$, hence $0 \le S''_{ii} = -\beta_i \le 0$, so $\beta_i = 0$ for all $i$, contradicting $\sum_{i=0}^N \beta_i = 1$. Therefore $\gamma > 0$.

**Step 3 ($2 \times 2$ principal minors and reduction to $(\mathrm{QP})$).** Define
$$
t_i := \frac{\tau_i}{2\gamma} \ge 0, \qquad \widetilde{T}_i := \sum_{l=0}^i t_l = \frac{T_i}{2\gamma} \qquad (i = 0, \dots, N).
$$
For each $i \in \{0, \dots, N\}$, positive semidefiniteness of the $2 \times 2$ principal submatrix $\begin{pmatrix} T_i - \beta_i & \frac{1}{2}\tau_i \\ \frac{1}{2}\tau_i & \frac{1}{2}\gamma \end{pmatrix} \succeq 0$ gives
$$
\frac{1}{2}\gamma (T_i - \beta_i) \ge \frac{1}{4}\tau_i^2 \iff \beta_i \le T_i - \frac{\tau_i^2}{2\gamma} = 2\gamma\bigl(\widetilde{T}_i - t_i^2\bigr). \tag{M$_i$}
$$
Because $\beta_i \ge 0$ and $\gamma > 0$, $(\mathrm{M}_i)$ implies $t_i^2 \le \widetilde{T}_i$ for all $i = 0, \dots, N$, so $t \in \overline{\mathcal{T}}_N$. Summing $(\mathrm{M}_i)$ over $i = 0, \dots, N$ and using $\sum_{i=0}^N \beta_i = 1$ gives
$$
1 = \sum_{i=0}^N \beta_i \le 2\gamma \sum_{i=0}^N \bigl(\widetilde{T}_i - t_i^2\bigr) = 2\gamma\,\Phi(t) \le 2\gamma\,\Phi^*(N),
$$
where the final inequality is Theorem 1(3). Hence $\gamma \ge \frac{1}{2\Phi^*(N)}$, i.e. $\frac{1}{2} L^2 R^2 \gamma \ge \frac{L^2 R^2}{4\Phi^*(N)}$. Conversely, Lemma 5.3 of Kim–Fessler applied to $t^*(N) \in \mathcal{T}_N$ yields equality at $\mathbf{h} = \mathbf{h}^*(N)$.

**Step 4 (Exact uniqueness of $\mathbf{h}^*(N)$ and the optimal dual variables).** Suppose $(\mathbf{h}, \lambda, \eta, \tau, \beta, \gamma)$ attains $\gamma = \frac{1}{2\Phi^*(N)}$. Then equality must hold throughout Step 3:
1. $\Phi(t) = \Phi^*(N)$ with $t \in \overline{\mathcal{T}}_N$, so by Theorem 1(3) we must have $t = t^*(N)$. Consequently $\tau_i = 2\gamma t_i^*(N)$, $\lambda_i = 2\gamma T_{i-1}^*$, and $\eta = 2\gamma T_N^*$ are uniquely determined.
2. Equality in $\sum_{i=0}^N \beta_i = \sum_{i=0}^N 2\gamma(T_i^* - (t_i^*)^2)$ forces equality in every $(\mathrm{M}_i)$, so $\beta_i = 2\gamma(T_i^* - (t_i^*)^2)$ is uniquely determined, and therefore $S''_{ii} = T_i - \beta_i = 2\gamma (t_i^*)^2$ for every $i = 0, \dots, N$.
3. Because $\frac{1}{2}\gamma > 0$, the Schur complement $W := S'' - \frac{1}{2\gamma}\tau\tau^\top$ satisfies $W \succeq 0$. Yet every diagonal entry of $W$ vanishes:
   $$
   W_{ii} = S''_{ii} - \frac{\tau_i^2}{2\gamma} = 2\gamma(t_i^*)^2 - \frac{(2\gamma t_i^*)^2}{2\gamma} = 0 \qquad (i = 0, \dots, N).
   $$
   A positive semidefinite matrix with zero diagonal is identically zero, so $S''(\mathbf{h}, \lambda, \eta, \tau, \beta) = 2\gamma\, t^*(t^*)^\top$ entrywise.
4. Substituting Kim–Fessler's entrywise formula for $S''$ (`eq:SS__`, verified directly from `eq:ABCDF` and `eq:S__`):
   - For $i = 1, \dots, N$ and $k = i - 1$:
     $$
     \frac{1}{2}\bigl(T_i h_{i,i-1} - T_{i-1}\bigr) = 2\gamma\, t_i^* t_{i-1}^* \iff T_i^* h_{i,i-1} = T_{i-1}^* + 2 t_i^* t_{i-1}^* = T_i^* + (2 t_{i-1}^* - 1) t_i^*,
     $$
     which, since $T_i^* \ge t_0^* = 1 > 0$, uniquely determines $h_{i,i-1} = 1 + \frac{(2 t_{i-1}^* - 1) t_i^*}{T_i^*} = h_{i,i-1}^*(N)$.
   - For $i = 2, \dots, N$ and $0 \le k \le i - 2$, by induction on $i$:
     $$
     \frac{1}{2}\left(T_i h_{i,k} + \tau_i \sum_{j=k+1}^{i-1} h_{j,k}\right) = 2\gamma\, t_i^* t_k^* \iff T_i^* h_{i,k} = t_i^* \left(2 t_k^* - \sum_{j=k+1}^{i-1} h_{j,k}\right),
     $$
     which uniquely determines $h_{i,k} = h_{i,k}^*(N)$.

Thus $\mathbf{h} = \mathbf{h}^*(N)$ uniquely.

### Proof of Part (2)
Since $\mu_i^* \ge 0$ and $\alpha^* = \frac{1}{4\Phi^*(N)} > 0$, we have $d_i^* = \alpha^*(1 + \mu_i^*) \ge \alpha^* > 0$. By stationarity $(\mathrm{S})$ of Theorem 1,
$$
-g_i^* = \sum_{j=i}^{N} d_j^* = \alpha^* \left(N - i + 1 + \sum_{j=i}^{N} \mu_j^*\right) = 2 \alpha^*(1 + \mu_i^*) t_i^* = 2 d_i^* t_i^*.
$$
Therefore, using $\sum_{i=0}^N (1 + \mu_i^*)(t_i^*)^2 = \Phi^*(N)$ (proved in Theorem 1(3)),
$$
\|\nu^*\|^2 = \sum_{i=0}^{N} \frac{(g_i^*)^2}{d_i^*} = \sum_{i=0}^{N} 4 d_i^* (t_i^*)^2 = 4 \alpha^*(N) \sum_{i=0}^{N} (1 + \mu_i^*)(t_i^*)^2 = 4 \alpha^*(N) \Phi^*(N) = 1.
$$
Thus $\nu^*$ is an exact unit vector in $\mathbb{R}^d$ ($d \ge N + 1$), and $G^* \nu^* = g^*$ (with $G^* \in \mathbb{R}^{(N+1)\times d}$ padded with zeros on columns $> N + 1$) while $G^*(G^*)^\top = \operatorname{diag}(d_0^*, \dots, d_N^*)$ is **diagonal**. Because every off-diagonal entry of $G^*(G^*)^\top$ is zero, every $\mathbf{h}$-dependent term in $A_{i-1,i}(\mathbf{h})$ and $D_i(\mathbf{h})$ has zero trace against $G^*(G^*)^\top$. Consequently, for **every** $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$:
- $\operatorname{Tr}\bigl((G^*)^\top A_{i-1,i}(\mathbf{h}) G^*\bigr) = \frac{1}{2}(d_{i-1}^* + d_i^*) = \delta_{i-1}^* - \delta_i^*$ ($i = 1, \dots, N$),
- $\operatorname{Tr}\bigl((G^*)^\top C_N G^*\bigr) = \frac{1}{2} d_N^* = \delta_N^*$,
- $\operatorname{Tr}\bigl((G^*)^\top D_i(\mathbf{h}) G^* + \nu^* u_i^\top G^*\bigr) = \frac{1}{2} d_i^* + g_i^* = \frac{1}{2} d_i^* - \sum_{j=i}^N d_j^* = -\delta_i^*$ ($i = 0, \dots, N$),
- $\operatorname{Tr}\bigl((G^*)^\top u_i u_i^\top G^*\bigr) = d_i^* = \alpha^*(N)(1 + \mu_i^*) \ge \alpha^*(N)$ ($i = 0, \dots, N$).

Hence $(G^*, \delta^*, \alpha^*(N))$ is feasible for the relaxed primal $(\mathrm{P2}'')$ for every $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$, proving $\mathcal{B}_{\mathrm{P2}''}(\mathbf{h}, N, d, L, R) \ge L^2 R^2 \alpha^*(N) = \frac{L^2 R^2}{4\Phi^*(N)}$. Combined with weak duality and Part (1), strong duality holds with zero gap at $\mathbf{h}^*(N)$. *(Note that this witness certifies the relaxed PEP $(\mathrm{P2}'')$, not the full smooth-convex interpolation constraints: for instance, at $N = 1$ the rank-$2$ orthogonal witness violates the omitted reverse smooth-convex interpolation inequality $f(x_1) - f(x_0) \ge \langle \nabla f(x_0), x_1 - x_0 \rangle + \frac{1}{2L}\|\nabla f(x_1) - \nabla f(x_0)\|^2$, whose left- and right-hand sides equal $-\frac{1}{5}$ and $-\frac{1}{15}$ in normalized units, a violation of $\frac{2}{15}$.)*

### Proof of Part (3)
Let $\mathbf{h} \in \mathbb{R}^{N(N+1)/2} \setminus \{\mathbf{h}^*(N)\}$. Choose an index pair $(p, q)$ with $0 \le q < p \le N$ and $h_{p,q} \neq h_{p,q}^*(N)$ minimizing $p$, so that $h_{j,q} = h_{j,q}^*(N)$ for all $q + 1 \le j \le p - 1$.

Consider the one-parameter Gram perturbation $\mathcal{G}(\varepsilon) := \operatorname{diag}(d_0^*, \dots, d_N^*) + \varepsilon (u_p u_q^\top + u_q u_p^\top)$ for $|\varepsilon| < \sqrt{d_p^* d_q^*}$ (so $\mathcal{G}(\varepsilon) \succ 0$ strictly!). Because $\mathcal{G}(\varepsilon)$ has a single off-diagonal entry at $(p, q)$, only $A_{p-1,p}(\mathbf{h})$ and $D_p(\mathbf{h})$ change relative to $\varepsilon = 0$:
- $\operatorname{Tr}(A_{p-1,p}(\mathbf{h}) \mathcal{G}(\varepsilon)) - \operatorname{Tr}(A_{p-1,p}(\mathbf{h}) \mathcal{G}(0)) = \sigma_A \varepsilon$, where $\sigma_A := h_{p,p-1} - 1$ if $q = p - 1$ and $\sigma_A := h_{p,q}$ if $q \le p - 2$;
- $\operatorname{Tr}(D_p(\mathbf{h}) \mathcal{G}(\varepsilon)) - \operatorname{Tr}(D_p(\mathbf{h}) \mathcal{G}(0)) = \sigma_D \varepsilon$, where $\sigma_D := \sum_{j=q+1}^p h_{j,q}$;
- all other constraints $A_{i-1,i}$ ($i \neq p$), $C_N$, $D_i$ ($i \neq p$), and diagonal norms $\mathcal{G}_{ii}(\varepsilon) = d_i^* \ge \alpha^*$ are unchanged.

Define shifted vectors
$$
\delta_i(\varepsilon) := \delta_i^* + \sigma_A \varepsilon\,\mathbf{1}_{i < p}, \qquad g_i(\varepsilon) := g_i^* - \sigma_A \varepsilon\,\mathbf{1}_{i < p} - \sigma_D \varepsilon\,\mathbf{1}_{i = p}.
$$
Then $(\mathcal{G}(\varepsilon), g(\varepsilon), \delta(\varepsilon), \alpha^*(N))$ satisfies every linear constraint of $(\mathrm{P2}'')$ at $\mathbf{h}$ with equality (and $\mathcal{G}_{ii}(\varepsilon) \ge \alpha^*(N)$). Set $\psi(\varepsilon) := g(\varepsilon)^\top \mathcal{G}(\varepsilon)^{-1} g(\varepsilon)$. At $\varepsilon = 0$, $\psi(0) = 1$ and $\mathcal{G}(0)^{-1} g(0) = -2 t^*$ (entry $i$ equals $g_i^* / d_i^* = -2 t_i^*$). Differentiating at $\varepsilon = 0$:
$$
\psi'(0) = 2\, g'(0)^\top \mathcal{G}(0)^{-1} g(0) - \bigl(\mathcal{G}(0)^{-1} g(0)\bigr)^\top \mathcal{G}'(0) \bigl(\mathcal{G}(0)^{-1} g(0)\bigr).
$$
Evaluating both terms:
- First term: $2\bigl[\sum_{i=0}^{p-1}(-\sigma_A)(-2 t_i^*) + (-\sigma_D)(-2 t_p^*)\bigr] = 4\bigl(\sigma_A T_{p-1}^* + \sigma_D t_p^*\bigr)$.
- Second term: $-2(-2 t_p^*)(-2 t_q^*) = -8 t_p^* t_q^*$.

In both cases ($q = p - 1$ and $q \le p - 2$), substituting the minimality of $p$ (so $h_{j,q} = h_{j,q}^*$ for $j < p$) and the defining recurrence of $h_{p,q}^*$:
- If $q = p - 1$: $\sigma_A T_{p-1}^* + \sigma_D t_p^* - 2 t_p^* t_{p-1}^* = (h_{p,p-1} - 1) T_{p-1}^* + h_{p,p-1} t_p^* - 2 t_p^* t_{p-1}^* = T_p^*(h_{p,p-1} - h_{p,p-1}^*)$.
- If $q \le p - 2$: $\sigma_A T_{p-1}^* + \sigma_D t_p^* - 2 t_p^* t_q^* = h_{p,q} T_{p-1}^* + t_p^*\bigl(h_{p,q} + \sum_{j=q+1}^{p-1} h_{j,q}^*\bigr) - 2 t_p^* t_q^* = T_p^*(h_{p,q} - h_{p,q}^*)$.

In every case,
$$
\psi'(0) = 4\, T_p^*(N)\,\bigl(h_{p,q} - h_{p,q}^*(N)\bigr) \neq 0.
$$
Choosing $\varepsilon \neq 0$ sufficiently small with the opposite sign of $h_{p,q} - h_{p,q}^*(N)$ ensures $\mathcal{G}(\varepsilon) \succ 0$ and $0 < \psi(\varepsilon) < 1$. Rescaling by $\rho := \psi(\varepsilon)^{-1} > 1$ produces $(\widetilde{\mathcal{G}}, \widetilde{g}, \widetilde{\delta}, \widetilde{\alpha}) := \rho(\mathcal{G}(\varepsilon), g(\varepsilon), \delta(\varepsilon), \alpha^*(N))$, which satisfies all constraints of $(\mathrm{P2}'')$ at $\mathbf{h}$ by positive homogeneity, has Gram matrix $\widetilde{Z} = \begin{pmatrix} \widetilde{\mathcal{G}} & \widetilde{g} \\ \widetilde{g}^\top & 1 \end{pmatrix} \succeq 0$ of rank $N + 1$ (since $\widetilde{g}^\top \widetilde{\mathcal{G}}^{-1} \widetilde{g} = \rho\,\psi(\varepsilon) = 1$, hence realizable in $\mathbb{R}^d$ for every $d \ge N + 1$), and attains objective $\widetilde{\alpha} = \rho\,\alpha^*(N) > \alpha^*(N)$. $\square$

---

## 6. Theorem 3: Complete Classification and Refutation of Conjecture 1 (`eq:opt_t`)

**Theorem 3 (Exact classification, first counterexamples, and unbounded drift of Kim–Fessler's `eq:opt_t`).**
*For every $N \ge 1$, let $m_{\mathrm{KF}} := \lfloor N/2 \rfloor$ and $p := N - 2 m_{\mathrm{KF}} \in \{0, 1\}$. Then:*
1. **(Universal feasibility of `eq:opt_t`.)** *$t^{\mathrm{KF}}(N) \in \mathcal{T}_N$ for all $N \ge 1$.*
2. **(Exact parity characterization.)** *At $N = 1$, $t^{\mathrm{KF}}(1) = t^*(1) = (1, \frac{1}{2})$ (even though $m_{\mathrm{KF}} = 0$ and $m^*(1) = 1$, since $a_0 = 1 = \frac{1 - 0 + 1}{2}$). For every $N \ge 2$,*
   $$
   m^*(N) \le m_{\mathrm{KF}}, \qquad\text{and}\qquad t^{\mathrm{KF}}(N) = t^*(N) \iff m^*(N) = m_{\mathrm{KF}} \iff d_{m_{\mathrm{KF}} - 1} \le 3 + p.
   $$
   *More generally, for every integer shift $0 \le r \le m_{\mathrm{KF}}$,*
   $$
   m^*(N) \le m_{\mathrm{KF}} - r \iff d_{m_{\mathrm{KF}} - r} > 2r + 1 + p.
   $$
3. **(Exact threshold certification and refutation of Conjecture 1.)** *By exact integer-bracketed certification (denominator $2^{160}$, zero floating-point arithmetic):*
   - *$d_{11} \in (2.96485482, 2.96485484) < 3 < (3.00061321, 3.00061323) \ni d_{12}$. Therefore, for **even** $N$, Conjecture 1 is **exact** for $N \in \{2, 4, \dots, 24\}$ and **FALSE** for **every even** $N \ge 26$ (**first counterexample: $N = 26$**, where $m^*(26) = 12 < 13 = \lfloor 26/2 \rfloor$).*
   - *$d_{106} \in (3.99669780, 3.99669782) < 4 < (4.00124329, 4.00124331) \ni d_{107}$. Therefore, for **odd** $N$, Conjecture 1 is **exact** for $N \in \{1, 3, \dots, 215\}$ and **FALSE** for **every odd** $N \ge 217$ (**first odd counterexample: $N = 217$**, where $m^*(217) = 107 < 108 = \lfloor 217/2 \rfloor$). In particular, Conjecture 1 fails for **every** integer $N \ge 216$.*
   - *$d_{813} \in (4.99990203, 4.99990205) < 5 < (5.00051328, 5.00051330) \ni d_{814}$. Therefore, for all even $N \ge 1632$, the switchover error reaches $\lfloor N/2 \rfloor - m^*(N) \ge 2$.*
4. **(Exact closed-form gap, strict suboptimality in both $(\mathrm{QP})$ and $(\mathrm{HD}'')$, and unbounded divergence.)** *Whenever $m^*(N) < \lfloor N/2 \rfloor$ (i.e. every even $N \ge 26$ and every odd $N \ge 217$):*
   - *The exact suboptimality gap in $(\mathrm{QP})$ is*
     $$
     \Phi\bigl(t^*(N)\bigr) - \Phi\bigl(t^{\mathrm{KF}}(N)\bigr) = \frac{1}{4}\sum_{i = m^*(N)}^{\lfloor N/2 \rfloor - 1} \bigl(S_i - (N + 1)\bigr)^2 > 0.
     $$
   - *At the earliest differing index $i = m^*(N)$, $h^{\mathrm{KF}}_{m^*, m^*-1}(N) > h^*_{m^*, m^*-1}(N)$ strictly, so $\mathbf{h}^{\mathrm{KF}}(N) \neq \mathbf{h}^*(N)$ and by Theorem 2(1,3), for all $d \ge N + 1$,*
     $$
     \mathcal{B}_{\mathrm{D}''}\bigl(\mathbf{h}^{\mathrm{KF}}(N), N, L, R\bigr) \ge \mathcal{B}_{\mathrm{P2}''}\bigl(\mathbf{h}^{\mathrm{KF}}(N), N, d, L, R\bigr) > \frac{L^2 R^2}{4\,\Phi^*(N)} = \mathcal{B}_{\mathrm{D}''}\bigl(\mathbf{h}^*(N), N, L, R\bigr).
     $$
   - *As $N \to \infty$, $\lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln N + O(1) \to +\infty$ and $\Phi^*(N) - \Phi(t^{\mathrm{KF}}(N)) = \Theta\bigl((\ln N)^3\bigr) \to +\infty$.*

*Proof.*
**(1)** For $0 \le i < m_{\mathrm{KF}}$, $t^{\mathrm{KF}}_i = a_i$ satisfies $(t^{\mathrm{KF}}_i)^2 = T^{\mathrm{KF}}_i$. For $i \ge m_{\mathrm{KF}}$, $t^{\mathrm{KF}}_i = \frac{N - i + 1}{2}$ is strictly decreasing while $T^{\mathrm{KF}}_i$ is increasing, so feasibility for all $i \ge m_{\mathrm{KF}}$ is equivalent to feasibility at $i = m_{\mathrm{KF}}$, i.e. $t^{\mathrm{KF}}_{m_{\mathrm{KF}}} \le a_{m_{\mathrm{KF}}} \iff N + 1 \le S_{m_{\mathrm{KF}}} \iff 1 + p \le d_{m_{\mathrm{KF}}}$. Since $d_0 = 2 \ge 2$ and $d_m \ge d_1 = \sqrt{5} > 2$ for all $m \ge 1$, this holds for every $N \ge 1$.

**(2)** Since $S_k$ is strictly increasing and $m^*(N)$ is the unique index with $S_{m^*(N)-1} \le N + 1 < S_{m^*(N)}$, for any integer $M \ge 0$ we have $m^*(N) \le M \iff N + 1 < S_M$. Substituting $M = m_{\mathrm{KF}} - r$ and $N = 2 m_{\mathrm{KF}} + p$ gives
$$
2 m_{\mathrm{KF}} + p + 1 < S_{m_{\mathrm{KF}} - r} = d_{m_{\mathrm{KF}} - r} + 2(m_{\mathrm{KF}} - r) \iff d_{m_{\mathrm{KF}} - r} > 2r + 1 + p.
$$
At $r = 0$, $N \ge 2 \implies m_{\mathrm{KF}} \ge 1 \implies d_{m_{\mathrm{KF}}} \ge d_1 = \sqrt{5} > 2 \ge 1 + p$, so $m^*(N) \le m_{\mathrm{KF}}$ always. Setting $r = 1$ gives $m^*(N) = m_{\mathrm{KF}} \iff d_{m_{\mathrm{KF}} - 1} \le 3 + p$. Moreover, since $a_{m^*} > \frac{N - m^* + 1}{2}$, $t^{\mathrm{KF}}(N) = t^*(N)$ if and only if $m^*(N) = m_{\mathrm{KF}}$ (for $N \ge 2$).

**(3)** Follows immediately from (2), strict monotonicity of $d_k$ (Lemma 1(2)), and the exact integer-bracketed certifications of $d_{11}, d_{12}, d_{106}, d_{107}, d_{813}, d_{814}$ verified in `verify.py` (Stage 4).

**(4)** Whenever $m^* < m_{\mathrm{KF}}$, $t^*(N)$ and $t^{\mathrm{KF}}(N)$ agree outside $\{m^*, \dots, m_{\mathrm{KF}} - 1\}$, while on each $i \in \{m^*, \dots, m_{\mathrm{KF}} - 1\}$ we have $t_i^* = \frac{N - i + 1}{2}$ (the vertex of the parabola $x \mapsto (N - i + 1) x - x^2$) and $t^{\mathrm{KF}}_i = a_i$. Completing the square yields
$$
\bigl((N - i + 1) t_i^* - (t_i^*)^2\bigr) - \bigl((N - i + 1) a_i - a_i^2\bigr) = (a_i - t_i^*)^2 = \frac{1}{4}\bigl(2 a_i + i - (N + 1)\bigr)^2 = \frac{1}{4}\bigl(S_i - (N + 1)\bigr)^2 > 0,
$$
proving the exact gap sum. Next, at $i = m^*$, both sequences share $t_0, \dots, t_{m^*-1}$ with $t_{m^*-1} = a_{m^*-1} \ge 1 > \frac{1}{2}$ (so $2 a_{m^*-1} - 1 > 0$) and $T_{m^*-1} = a_{m^*-1}^2 > 0$. Because $x \mapsto \frac{x}{a_{m^*-1}^2 + x}$ is strictly increasing on $x > 0$ and $a_{m^*} > t_{m^*}^*$,
$$
h^{\mathrm{KF}}_{m^*, m^*-1}(N) = 1 + (2 a_{m^*-1} - 1)\frac{a_{m^*}}{a_{m^*-1}^2 + a_{m^*}} > 1 + (2 a_{m^*-1} - 1)\frac{t_{m^*}^*}{a_{m^*-1}^2 + t_{m^*}^*} = h^*_{m^*, m^*-1}(N).
$$
Hence $\mathbf{h}^{\mathrm{KF}}(N) \neq \mathbf{h}^*(N)$, and Theorem 2(1,3) gives strict suboptimality in both $(\mathrm{P2}'')$ and $(\mathrm{D}'')$. Finally, by Lemma 1(3), $d_k = \frac{1}{2}\ln k + O(1) \to +\infty$, so the threshold condition $d_{m_{\mathrm{KF}} - r} > 2r + 1 + p$ yields $r = \lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln N + O(1) \to +\infty$. Writing $i = m^* + j$ for $0 \le j < r$, we have $S_{m^*+j} - (N+1) = 2j + O(1)$ uniformly across $0 \le j < r$ (since $S_{m^*} - (N+1) \in (0, 2 + O(1/N))$ and $S_{k+1} - S_k = 2 + O(1/k)$), so
$$
\Phi^*(N) - \Phi\bigl(t^{\mathrm{KF}}(N)\bigr) = \frac{1}{4}\sum_{j=0}^{r-1}\bigl(2j + O(1)\bigr)^2 = \sum_{j=0}^{r-1} j^2 + O(r^2) = \frac{1}{3}\,r^3 + O(r^2) = \frac{1}{192}(\ln N)^3 + O\bigl((\ln N)^2\bigr) = \Theta\bigl((\ln N)^3\bigr). \quad \square
$$

### Concrete Zero-Float Rational Refutation at $N = 26$ and $N = 30$

At $N = 26$ (the first counterexample), $S_{12} - 27 = 2 a_{12} - 15 \approx 6.1322 \times 10^{-4}$, giving $\Phi^*(26) - \Phi(t^{\mathrm{KF}}(26)) = \frac{1}{4}(S_{12} - 27)^2 \approx 9.4009 \times 10^{-8}$. Because the resulting gap in $\mathcal{B}_{\mathrm{D}''}$ is $\sim 10^{-14}$ (well below standard interior-point SDP solver tolerances), numerical experiments could not detect it. In `verify.py` (Stage 5), we certify the strict refutation at both $N = 26$ and $N = 30$ with **zero floating-point arithmetic**:
1. We construct an explicit purely rational feasible sequence $t^{\mathrm{rat}}(N) \in \mathcal{T}_N \cap \mathbb{Q}^{N+1}$ and verify entrywise over $\mathbb{Q}$ that its dual matrix $M^{\mathrm{rat}}(N) \in \mathbb{Q}^{(N+2)\times(N+2)}$ equals the exact rank-$1$ PSD outer product $\tau_0^{\mathrm{rat}} \mathbf{v}\mathbf{v}^\top \succeq 0$ ($\mathbf{v} = (t^{\mathrm{rat}}_0, \dots, t^{\mathrm{rat}}_N, \frac{1}{2})^\top$), proving the exact rational **upper bound** $\mathcal{B}_{\mathrm{D}''}(\mathbf{h}^*(N), N, 1, 1) \le \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{rat}}(N), N, 1, 1) \le U_{\mathrm{rat}}(N) := \frac{1}{4\Phi(t^{\mathrm{rat}}(N))}$.
2. Using the certified rational lower bound $h_{\mathrm{lo}} \le h^{\mathrm{KF}}_{m^*, m^*-1}(N)$ and a negative perturbation $\varepsilon < 0$ (which monotonically relaxes both $A_{m^*-1, m^*}$ and $D_{m^*}$ as $h_{m^*, m^*-1}$ increases), we construct an explicit purely rational primal Gram matrix $Z_{\mathrm{sc}}(N) \in \mathbb{Q}^{(N+2)\times(N+2)}$ certified PSD by **exact rational $LDL^\top$ over $\mathbb{Q}$**, satisfying every $(\mathrm{P2}'')$ constraint of $\mathbf{h}^{\mathrm{KF}}(N)$ and certifying the strict rational separation $\mathcal{B}_{\mathrm{D}''}(\mathbf{h}^*(N)) \le \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{rat}}(N)) \le U_{\mathrm{rat}}(N) < \alpha_{\mathrm{sc}}(N) \le \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}^{\mathrm{KF}}(N)) \le \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{KF}}(N))$ (with strictly outward-rounded 15-digit decimals below):
   - **$N = 26$:** $\mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{KF}}(26), 26, 1, 1) \ge \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}^{\mathrm{KF}}(26), 26, 27, 1, 1) \ge \alpha_{\mathrm{sc}}(26) \ge 0.000240081192174 > 0.000240081192165 \ge U_{\mathrm{rat}}(26) \ge \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{rat}}(26), 26, 1, 1) \ge \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^*(26), 26, 1, 1)$ (exact $\mathbb{Q}$ margin $\alpha_{\mathrm{sc}}(26) - U_{\mathrm{rat}}(26) \ge 9332 \times 10^{-18} > 9.33 \times 10^{-15}$).
   - **$N = 30$:** $\mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{KF}}(30), 30, 1, 1) \ge \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}^{\mathrm{KF}}(30), 30, 31, 1, 1) \ge \alpha_{\mathrm{sc}}(30) \ge 0.000162457288553 > 0.000162457247022 \ge U_{\mathrm{rat}}(30) \ge \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{rat}}(30), 30, 1, 1) \ge \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^*(30), 30, 1, 1)$ (exact $\mathbb{Q}$ margin $\alpha_{\mathrm{sc}}(30) - U_{\mathrm{rat}}(30) \ge 41532596 \times 10^{-18} > 4.15 \times 10^{-11}$).

---

## 7. Proposition 4: The Repaired Optimal Algorithm $\mathrm{OGM\text{-}OG}^*$ and Explicit Universal Bounds

Define $\mathrm{OGM\text{-}OG}^*$ to be the $\mathrm{GOGM}'$ method (Kim–Fessler 2018, Section 4.5, Proposition 4.4) instantiated with the exact optimal parameter sequence $t^*(N)$ from Theorem 1. Its efficient 3-sequence implementation uses $x_0 = y_0 = z_0$, $T_0^* = 1$, and for $i = 0, \dots, N-1$:
$$
y_{i+1} = x_i - \frac{1}{L}\nabla f(x_i), \qquad z_{i+1} = z_i - \frac{2 t_i^*(N)}{L}\nabla f(x_i), \qquad x_{i+1} = \left(1 - \frac{t_{i+1}^*(N)}{T_{i+1}^*(N)}\right) y_{i+1} + \frac{t_{i+1}^*(N)}{T_{i+1}^*(N)} z_{i+1}.
$$

**Proposition 4 (Explicit universal bounds for $\mathrm{OGM\text{-}OG}^*$ for all $N \ge 1$).**
*For every $N \ge 1$, every $f \in \mathcal{F}_{0,L}(\mathbb{R}^d)$, and every $x_0 \in \mathbb{R}^d$ with $\|x_0 - x_*\| \le R$, the iterates of $\mathrm{OGM\text{-}OG}^*$ satisfy:*
1. *(Gradient-norm guarantee — strictly sharper than Kim–Fessler `eq:ogmog_g`):*
   $$
   \min_{0 \le i \le N+1} \|\nabla f(y_i)\| \le \min_{0 \le i \le N} \|\nabla f(x_i)\| \le \frac{LR}{2\sqrt{\Phi^*(N)}} \le \frac{\sqrt{6}\,LR}{\sqrt{N^3 + 9 N^2 + 14 N + 6}} < \frac{\sqrt{6}\,LR}{N\sqrt{N+1}},
   $$
   *where $y_{N+1} = x_N - \frac{1}{L}\nabla f(x_N)$.*
2. *(Function-value guarantee — matching Kim–Fessler `eq:ogmog_fv` cleanly without the index-$m$-vs-$(m-1)$ slip in their Theorem 5.5 proof [Theorem 8 in arXiv v4]):*
   $$
   f(y_{N+1}) - f(x_*) \le \frac{L R^2}{4\, T_N^*(N)} \le \frac{8 L R^2}{4 N^2 + 20 N + 23} < \frac{2 L R^2}{(N + 2)^2}.
   $$

*Proof.*
**(1)** Consider the elementary rational test sequence $t^{\mathrm{lin}}(N) \in \mathbb{Q}^{N+1}$ defined with $m := \lfloor N/2 \rfloor$ by $t^{\mathrm{lin}}_i := \frac{i+2}{2}$ for $0 \le i \le m - 1$ and $t^{\mathrm{lin}}_i := \frac{N - i + 1}{2}$ for $m \le i \le N$. For $0 \le i \le m - 1$, $T^{\mathrm{lin}}_i = \sum_{l=0}^i \frac{l+2}{2} = \frac{(i+1)(i+4)}{4} = \bigl(\frac{i+2}{2}\bigr)^2 + \frac{i}{4} \ge (t^{\mathrm{lin}}_i)^2$. At the switch point $i = m$, direct subtraction using $T^{\mathrm{lin}}_m = \frac{m(m+3)}{4} + t^{\mathrm{lin}}_m$ yields exact nonnegative slack for both parities:
- for even $N = 2m$ ($m \ge 1$), $t^{\mathrm{lin}}_m = \frac{m + 1}{2}$ and $T^{\mathrm{lin}}_m - (t^{\mathrm{lin}}_m)^2 = \frac{m(m+3) + 2(m+1) - (m+1)^2}{4} = \frac{3m + 1}{4} > 0$;
- for odd $N = 2m + 1$ ($m \ge 0$), $t^{\mathrm{lin}}_m = \frac{m + 2}{2}$ and $T^{\mathrm{lin}}_m - (t^{\mathrm{lin}}_m)^2 = \frac{m(m+3) + 2(m+2) - (m+2)^2}{4} = \frac{m}{4} \ge 0$.

Since $t^{\mathrm{lin}}_i > 0$ decreases for $i \ge m$ while $T^{\mathrm{lin}}_i$ increases, $T^{\mathrm{lin}}_i - (t^{\mathrm{lin}}_i)^2 \ge 0$ for all $i \ge m$, so $t^{\mathrm{lin}}(N) \in \mathcal{T}_N$ for every $N \ge 1$. A direct polynomial summation (valid for both even $N = 2m$ and odd $N = 2m + 1$ identically!) yields
$$
\Phi\bigl(t^{\mathrm{lin}}(N)\bigr) = \frac{N^3 + 9 N^2 + 14 N + 6}{24} > \frac{N^2(N + 1)}{24}.
$$
By Theorem 1(3), $\Phi^*(N) \ge \Phi(t^{\mathrm{lin}}(N))$, and Kim–Fessler (SIOPT 2018, Theorem 5.4 for general $\mathrm{GOGM}'$ [Theorem 7 in arXiv v4]; Theorem 5.5 for OGM-OG [Theorem 8 in arXiv v4]) gives the gradient-norm bound.

**(2)** Set $r := N - m^*(N) + 1 \ge 1$ and $x := m^*(N) + 1$, so $r = N + 2 - x$. Using $T_N^*(N) = a_{m^*-1}^2 + \sum_{l=m^*}^N \frac{N - l + 1}{2} = a_{m^*-1}^2 + \frac{r(r+1)}{4}$ together with $a_{m^*-1} \ge \frac{(m^*-1)+2}{2} = \frac{x}{2}$ (Lemma 1(1)), we obtain by completing the square:
$$
\begin{aligned}
4\,T_N^*(N) &\ge x^2 + (N + 2 - x)(N + 3 - x) \\
&= 2\left(x - \frac{2N + 5}{4}\right)^2 + (N + 2)(N + 3) - \frac{(2N + 5)^2}{8} \\
&\ge \frac{4 N^2 + 20 N + 23}{8} = \frac{(N + 2)^2}{2} + \frac{4N + 7}{8} > \frac{(N + 2)^2}{2}.
\end{aligned}
$$
Dividing by $4$ gives $T_N^*(N) \ge \frac{4 N^2 + 20 N + 23}{32} > \frac{(N+2)^2}{8}$, and Kim–Fessler (SIOPT 2018, Theorem 4.4 [Theorem 5 in arXiv v4], `f(y_{N+1}) - f_* <= L R^2 / (4 T_N)`) yields (2). $\square$

---

## 8. Correspondence Between Proof and `verify.py`

The script `verify.py` checks the finite-horizon algebraic identities, exact number-field certificates, threshold brackets, and rational counterexample matrices of Theorems 1–3 and Proposition 4 with zero floating-point operations (including pure-integer `time.perf_counter_ns()` timing) and zero `assert` statements (run via `python3 -I -O verify.py`). Note that all-$N$ analytic arguments (induction, convexity, and asymptotic scaling) are proved in Sections 3–7 above rather than deduced from finite checks:

| Proof component | Verification stage in `verify.py` | Arithmetic domain |
|---|---|---|
| Theorem 2(1), Step 1 ($\mathbf{h}$-invariance of $\operatorname{diag}(S'')$) | `stage1_diagonal_invariance` ($N = 1, \dots, 10$, arbitrary $\mathbf{h}$) | Exact $\mathbb{Q}$ (`Fraction`) |
| Theorem 1 (SOS identity, KKT multipliers, boundary case $N=1$) | `stage2_exact_number_field_theorems` ($N = 1, \dots, 7$) | Exact $\mathbb{Q}$, $\mathbb{Q}(\sqrt{5})$, $\mathbb{Q}(a_2)$ |
| Theorem 2(1,2) (Rank-$1$ $M^*$, orthogonal $Z^*$, $LDL^\top$, $M^* Z^* = 0$, strong duality) | `stage2_exact_number_field_theorems` ($N = 1, \dots, 7$) | Exact $\mathbb{Q}$, $\mathbb{Q}(\sqrt{5})$, $\mathbb{Q}(a_2)$ |
| Theorem 2(3) (1-entry primal perturbation, adjacent & non-adjacent $(p,q)$) | `stage3_primal_perturbation_uniqueness` (8 exact cases, $N = 1, \dots, 5$) | Exact $\mathbb{Q}$, $\mathbb{Q}(\sqrt{5})$ |
| Lemma 1 & Theorem 3(1–4) (Telescoping $d_k$, thresholds $N=26, 217, 1632$, gap sum) | `stage4_thresholds_and_classification` ($a_0, \dots, a_{820}$) | Exact $2^{-160}$ integer brackets (`QInt`) |
| Theorem 3 (End-to-end refutation of `eq:opt_t` at $N=26$ and $N=30$) | `stage5_end_to_end_counterexamples` (entrywise rank-$1$ $M^{\mathrm{rat}}$ + generic $LDL^\top$ on $Z_{\mathrm{un}}, Z_{\mathrm{sc}}$) | Exact $\mathbb{Q}$ + $2^{-160}$ `h_lo` |
| Proposition 4 (Cubic $\Phi(t^{\mathrm{lin}})$ & $T_N^*(N) > (N+2)^2/8$) | `stage6_proposition4_explicit_bounds` ($N = 1, \dots, 60$ & $N = 1, \dots, 220$) | Exact $\mathbb{Q}$ + $2^{-160}$ brackets |
