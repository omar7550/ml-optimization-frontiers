# Complete All-$N$ Resolution of the Remaining Open Entries of Table 1 in Taylor–Hendrickx–Glineur (SIOPT 2017) for FPGM1 and FPGM2

## Abstract & Main Results

We prove for every integer horizon $N \ge 1$ the remaining open all-horizon tight worst-case secondary-iterate upper bounds in Table 1 (`\label{Tab:PFGM_Conj}`, Section 4.2.2) of Adrien B. Taylor, Julien M. Hendrickx, and François Glineur, *"Exact Worst-Case Performance of First-Order Methods for Composite Convex Optimization"*, SIAM Journal on Optimization 27(3):1283–1313, 2017 (`DOI: 10.1137/16M108104X`, `arXiv:1512.07516v4`), together with an explicit threshold refinement and exact 1D witnesses for the FPGM1 secondary-iterate pathologies, for the Fast Proximal Gradient Methods **FPGM1** (FISTA) and **FPGM2** with the rational inertial parameter $\alpha_k = \frac{k-1}{k+2}$ ($k = 1, \dots, N$). Taylor, Hendrickx, and Glineur (2017, Section 4.2.2) already identified these conjectured constants, gave matching lower-bound constructions, and observed the qualitative FPGM1 infeasibility/unboundedness pathology; Suh et al. (`arXiv:2609.35762v1`) proved the primary-iterate $y_N$ column (which already implies the $N=1$ secondary-iterate value via $x_1 = y_1$); and Wang and Peypouquet (`arXiv:2604.26420`) analyzed FPGM2 (under its proximal-step initialization) with a non-tight $O(1/N^2)$ rate and weak convergence. Taylor's 2017 PhD thesis (Table 5.1) reproduces the same conjectural Table 1 constants, and Jang–Das Gupta–Ryu (OptISTA, `arXiv:2305.15704`) quote the composite constant $2LR^2/(N^2+7N)$ from that thesis for comparison while proving OptISTA's own bound. To our knowledge, no earlier work proves the all-$N$ tight secondary-iterate upper bounds of Theorems 1–2 or establishes the exact $N \ge 2$ threshold and closed-form witnesses of Theorem 3.

Let $\mathbb{E}$ be a finite-dimensional real vector space with dual $\mathbb{E}^*$, positive definite self-adjoint linear operator $B: \mathbb{E} \to \mathbb{E}^*$, primal norm $\|x\|_B := \langle Bx, x\rangle^{1/2}$, and dual norm $\|g\|_{B^{-1}} := \langle g, B^{-1}g\rangle^{1/2}$ (more generally, any real Hilbert space $(\mathcal{H}, \langle\cdot,\cdot\rangle)$). Consider the composite minimization problem
$$\min_{x \in \mathbb{E}} \Big\{ F(x) \equiv F^{(1)}(x) + F^{(2)}(x) \Big\},$$
where $F^{(1)} \in \mathcal{F}_{0,L}(\mathbb{E})$ ($L > 0$, convex and $L$-smooth in $\|\cdot\|_B$), $F^{(2)} \in \mathcal{F}_{0,\infty}(\mathbb{E})$ (proper, closed, convex; with the constrained indicator subclass $\mathcal{I}_\infty(\mathbb{E}) \subset \mathcal{F}_{0,\infty}(\mathbb{E})$), and $x_* \in \mathbb{E}$ is a minimizer satisfying $0 \in \nabla F^{(1)}(x_*) + \partial F^{(2)}(x_*)$ with $F_* := F(x_*)$ and $\|x_0 - x_*\|_B \le R$ ($R \ge 0$).

- **FPGM1** (FISTA with $\alpha_k = \frac{k-1}{k+2}$): initialize $y_0 = x_0$, and for $k = 1, \dots, N$,
  $$y_k = \operatorname{prox}_{F^{(2)}/L}\!\left(x_{k-1} - \frac{1}{L}B^{-1}\nabla F^{(1)}(x_{k-1})\right), \qquad x_k = y_k + \alpha_k (y_k - y_{k-1}).$$
- **FPGM2** (with $\alpha_k = \frac{k-1}{k+2}$ and $\gamma_k = \frac{\alpha_k + 1}{L} = \frac{2k+1}{L(k+2)}$): initialize $z_0 = y_0 = x_0$, and for $k = 1, \dots, N$,
  $$y_k = x_{k-1} - \frac{1}{L}B^{-1}\nabla F^{(1)}(x_{k-1}), \qquad z_k = y_k + \alpha_k(y_k - y_{k-1}) + \frac{\alpha_k}{L\gamma_{k-1}}(z_{k-1} - x_{k-1}), \qquad x_k = \operatorname{prox}_{\gamma_k F^{(2)}}(z_k),$$
  where the third term in $z_1$ is identically zero since $\alpha_1 = 0$.

| Regime | FPGM1 ($y_N$, Col. 1) | FPGM1 ($x_N$, Col. 2) | FPGM2 ($x_N$, Col. 3) |
| :--- | :--- | :--- | :--- |
| Unconstrained ($F^{(2)} = 0$) | $\dfrac{2 L R^2}{(N+2)(N+3)}$ *(prior art: Suh et al., 2026)* | **$\dfrac{2 L R^2}{N^2 + 7N + 4}$ (Theorem 1)** | **$\dfrac{2 L R^2}{N^2 + 7N + 4}$ (Theorem 1)** |
| Constrained ($F^{(2)} \in \mathcal{I}_\infty$) | $\dfrac{2 L R^2}{N^2 + 5N + 2}$ *(prior art: Suh et al., 2026)* | **$\dfrac{L R^2}{4}$ ($N=1$); $+\infty$ ($N \ge 2$) (Theorem 3)** | **$\dfrac{2 L R^2}{N(N+7)}$ (Theorem 2)** |
| Nonsmooth ($F^{(2)} \in \mathcal{F}_{0,\infty}$) | $\dfrac{2 L R^2}{N^2 + 5N + 2}$ *(prior art: Suh et al., 2026)* | **$\dfrac{L R^2}{4}$ ($N=1$); $+\infty$ ($N \ge 2$) (Theorem 3)** | **$\dfrac{2 L R^2}{N(N+7)}$ (Theorem 2)** |

All symbolic polynomial identities and positivity certificates over $\mathbb{Z}_{\ge 0}[u, m]$ and $\mathbb{Z}_{\ge 0}[n]$, together with exact rational finite-$N$ checks and attainment witnesses, are independently verified without floating-point arithmetic in [`verify.py`](verify.py).

---

## 1. Preliminaries, Exact Structural Reductions, and Dual Weights

### 1.1 Metric Reduction to a Real Hilbert Space and Normalization $L = 1$

Endow $\mathcal{H} := (\mathbb{E}, \langle\cdot,\cdot\rangle_B)$ with the inner product $\langle u, v\rangle_B := \langle Bu, v\rangle$ and induced norm $\|u\| := \|u\|_B$. For any $x \in \mathcal{H}$, the Riesz representers of $\nabla F^{(1)}(x) \in \mathbb{E}^*$ and $\tilde{\nabla} F^{(2)}(x) \in \partial F^{(2)}(x) \subset \mathbb{E}^*$ are $\hat{g} := B^{-1}\nabla F^{(1)}(x)$ and $\hat{s} := B^{-1}\tilde{\nabla} F^{(2)}(x)$. With these representers, the proximal operator is $\operatorname{prox}_{\gamma F^{(2)}}(z) = \arg\min_x \{\gamma F^{(2)}(x) + \frac{1}{2}\|x - z\|^2\}$, the cocoercivity interpolation inequality for $F^{(1)} \in \mathcal{F}_{0,L}(\mathcal{H})$ reads
$$\mathcal{I}_{F^{(1)}}(x, y) := F^{(1)}(y) - F^{(1)}(x) - \langle g_y, y - x\rangle + \frac{1}{2L}\|g_y - g_x\|^2 \le 0 \qquad \forall x, y \in \mathcal{H},$$
and the subgradient inequality for $F^{(2)} \in \mathcal{F}_{0,\infty}(\mathcal{H})$ reads
$$\mathcal{I}_{F^{(2)}}(x, y) := F^{(2)}(y) - F^{(2)}(x) - \langle s_y, y - x\rangle \le 0 \qquad \forall x \in \operatorname{dom} F^{(2)},\; y \in \operatorname{dom} \partial F^{(2)},\; s_y \in \partial F^{(2)}(y).$$
All proofs below hold in any real Hilbert space $(\mathcal{H}, \langle\cdot,\cdot\rangle)$ (including infinite-dimensional spaces) and immediately specialize to $(\mathbb{E}, \|\cdot\|_B)$. By rescaling $F \mapsto F/L$ (and $x \mapsto x - x_*$), we may assume without loss of generality that $L = 1$ and $x_* = 0$; restoring $L > 0$ multiplies every objective bound by $L$ and divides every gradient norm term by $L$.

### 1.2 Exact Three-Sequence Rewrite and Linear-Tilt Invariance of FPGM2

For FPGM2 (with $L = 1$), proximal optimality $x_k = \operatorname{prox}_{\gamma_k F^{(2)}}(z_k)$ produces a subgradient
$$s_k := \frac{1}{\gamma_k}(z_k - x_k) \in \partial F^{(2)}(x_k), \qquad k = 1, \dots, N.$$
Let $g_k := \nabla F^{(1)}(x_k)$ ($k = 0, \dots, N$) and define the composite step direction
$$u_k := g_k + s_{k+1}, \qquad k = 0, \dots, N-1.$$

**Lemma 1.1 (Exact Three-Sequence Form of FPGM2).** *Define $\theta_k := \frac{k+2}{2}$ ($k \ge 0$), $\tilde{y}_0 = \tilde{z}_0 = x_0$, and for $k = 0, \dots, N-1$:*
$$\tilde{y}_{k+1} := x_k - u_k, \qquad \tilde{z}_{k+1} := \tilde{z}_k - \theta_k u_k, \qquad \boldsymbol{w}_k := \begin{bmatrix} \tilde{z}_k - x_* \\ x_k - x_* \end{bmatrix} \in \mathcal{H}^2.$$
*Then the FPGM2 iterates $\{x_k\}_{k=0}^N$ satisfy identically:*
1. $x_1 = \tilde{y}_1 = \tilde{z}_1 = x_0 - u_0$, and for all $k = 0, \dots, N-1$,
   $$x_{k+1} = \left(1 - \frac{1}{\theta_{k+1}}\right)\tilde{y}_{k+1} + \frac{1}{\theta_{k+1}}\tilde{z}_{k+1} = \tilde{y}_{k+1} + \alpha_{k+1}(\tilde{y}_{k+1} - \tilde{y}_k),$$
   or equivalently in matrix form
   $$\boldsymbol{w}_{k+1} = M_k \boldsymbol{w}_k - \boldsymbol{c}_k u_k, \qquad M_k := \begin{pmatrix} 1 & 0 \\ \frac{2}{k+3} & \frac{k+1}{k+3} \end{pmatrix}, \qquad \boldsymbol{c}_k := \begin{bmatrix} \frac{k+2}{2} \\ \frac{2k+3}{k+3} \end{bmatrix}.$$
2. *Backward step identity*: for every $k = 1, \dots, N$,
   $$x_k - x_{k-1} = \frac{2}{k}(\tilde{z}_k - x_k) - u_{k-1} \qquad (\text{for } k = 1,\; \tilde{z}_1 = x_1 \implies x_1 - x_0 = -u_0).$$
3. *Explicit step weights*: for every $k = 1, \dots, N$,
   $$x_k = x_0 - \sum_{j=0}^{k-1} h_{k, j} u_j, \qquad h_{k, j} := \frac{(j+2)\big(k(k+3) - j^2 - j + 2\big)}{2(k+1)(k+2)},$$
   *with partial sums ($0 \le k \le N-1$)*
   $$H(N, k) := \sum_{j=0}^k h_{N, j} = \frac{(k+1)\big(2N(N+3)(k+4) - k^3 - 5k^2 - 2k + 16\big)}{8(N+1)(N+2)}, \qquad H(N, N-1) = \frac{N(N+7)}{8}.$$

*Proof.* For $k = 0$, $\alpha_1 = 0$, $\gamma_1 = 1$, $z_1 = y_1 = x_0 - g_0$, and $x_1 = z_1 - s_1 = x_0 - u_0 = \tilde{y}_1 = \tilde{z}_1$. For $k \ge 1$, substituting $y_{k+1} = x_k - g_k$, $y_k = x_{k-1} - g_{k-1}$, $z_k - x_k = \gamma_k s_k$, and $\gamma_{k+1} = 1 + \alpha_{k+1}$ into FPGM2 gives
$$x_{k+1} = z_{k+1} - \gamma_{k+1} s_{k+1} = (x_k - g_k) + \alpha_{k+1}(x_k - g_k - x_{k-1} + g_{k-1}) + \alpha_{k+1} s_k - (1 + \alpha_{k+1})s_{k+1} = \tilde{y}_{k+1} + \alpha_{k+1}(\tilde{y}_{k+1} - \tilde{y}_k),$$
since $\tilde{y}_{k+1} = x_k - u_k$ and $\tilde{y}_k = x_{k-1} - u_{k-1}$. Moreover, $\theta_k = \frac{k+2}{2}$ satisfies $\alpha_{k+1} = \frac{k}{k+3} = \frac{\theta_k - 1}{\theta_{k+1}}$, so $x_{k+1} - \tilde{y}_{k+1} = \frac{1}{\theta_{k+1}}(\tilde{z}_{k+1} - \tilde{y}_{k+1})$ holds inductively:
$$\theta_{k+1}(x_{k+1} - \tilde{y}_{k+1}) = (\theta_k - 1)(\tilde{y}_{k+1} - \tilde{y}_k) = \theta_k(x_k - \tilde{y}_k) - \theta_k u_k - (\tilde{y}_{k+1} - \tilde{y}_k) = (\tilde{z}_k - \theta_k u_k) - \tilde{y}_{k+1} = \tilde{z}_{k+1} - \tilde{y}_{k+1},$$
using $\tilde{y}_{k+1} - \tilde{y}_k = (x_k - \tilde{y}_k) - u_k$ and $\theta_k(x_k - \tilde{y}_k) = \tilde{z}_k - \tilde{y}_k$. Substituting $\tilde{y}_{k+1} = x_k - u_k$ and $\tilde{z}_{k+1} = \tilde{z}_k - \frac{k+2}{2}u_k$ yields $x_{k+1} = \frac{2}{k+3}\tilde{z}_k + \frac{k+1}{k+3}x_k - \frac{2k+3}{k+3}u_k$, giving $(M_k, \boldsymbol{c}_k)$. For (2), replacing $\tilde{z}_{k-1} = \tilde{z}_k + \frac{k+1}{2}u_{k-1}$ in $x_k = \frac{2}{k+2}\tilde{z}_{k-1} + \frac{k}{k+2}x_{k-1} - \frac{2k+1}{k+2}u_{k-1}$ yields $x_k = \frac{2}{k+2}\tilde{z}_k + \frac{k}{k+2}x_{k-1} - \frac{k}{k+2}u_{k-1}$, whence $x_k - x_{k-1} = \frac{2}{k}(\tilde{z}_k - x_k) - u_{k-1}$. For (3), multiplying $x_{m+1} - \frac{m+1}{m+3}x_m = \frac{2}{m+3}\tilde{z}_m - \frac{2m+3}{m+3}u_m$ by $(m+2)(m+3)$ telescopes $(m+2)(m+3)x_{m+1} - (m+1)(m+2)x_m = 2(m+2)\tilde{z}_m - (m+2)(2m+3)u_m$; summing $m = 0, \dots, k-1$ with $\tilde{z}_m = x_0 - \sum_{j=0}^{m-1}\frac{j+2}{2}u_j$ yields $h_{k, j}$ and $H(N, k)$ directly (checked symbolically in `verify.py`). $\square$

**Lemma 1.2 (Exact Linear-Tilt Invariance of FPGM2).** *Let $g_* := \nabla F^{(1)}(x_*)$ so that $-g_* \in \partial F^{(2)}(x_*)$. Define the tilted functions*
$$\widehat{F}^{(1)}(x) := F^{(1)}(x) - \langle g_*, x - x_*\rangle, \qquad \widehat{F}^{(2)}(x) := F^{(2)}(x) + \langle g_*, x - x_*\rangle.$$
*Then $\widehat{F}^{(1)} \in \mathcal{F}_{0,L}(\mathcal{H})$, $\widehat{F}^{(2)} \in \mathcal{F}_{0,\infty}(\mathcal{H})$, $\widehat{F}^{(1)} + \widehat{F}^{(2)} = F$, $\nabla\widehat{F}^{(1)}(x_*) = 0 \in \partial\widehat{F}^{(2)}(x_*)$, and FPGM2 initialized at $x_0$ on $(\widehat{F}^{(1)}, \widehat{F}^{(2)})$ produces the exact same iterate sequence $\{x_k\}_{k=0}^N$ (with $\hat{y}_k = y_k + \frac{1}{L}g_*$, $\hat{z}_k = z_k + \gamma_k g_*$, $\hat{g}_k = g_k - g_*$, $\hat{s}_k = s_k + g_*$, and invariant $u_k = \hat{g}_k + \hat{s}_{k+1} = g_k + s_{k+1}$).*

*Proof.* Adding a linear functional preserves $\mathcal{F}_{0,L}$ and $\mathcal{F}_{0,\infty}$ and leaves $F$ unchanged. By induction on $k \ge 1$: for $k = 1$ ($\alpha_1 = 0, \gamma_1 = 1/L$), $\hat{z}_1 = \hat{y}_1 = x_0 - \frac{1}{L}(g_0 - g_*) = z_1 + \gamma_1 g_*$; for $k \ge 2$, assuming $\hat{x}_j = x_j$, $\hat{y}_j = y_j + \frac{1}{L}g_*$, $\hat{z}_j = z_j + \gamma_j g_*$ for $1 \le j \le k-1$, we have $\hat{y}_k = y_k + \frac{1}{L}g_*$, $\hat{y}_k - \hat{y}_{k-1} = y_k - y_{k-1}$, and $\frac{\alpha_k}{L\gamma_{k-1}}(\hat{z}_{k-1} - \hat{x}_{k-1}) = \frac{\alpha_k}{L\gamma_{k-1}}(z_{k-1} - x_{k-1}) + \frac{\alpha_k}{L}g_*$, hence $\hat{z}_k = z_k + \frac{1+\alpha_k}{L}g_* = z_k + \gamma_k g_*$. In all steps $k \ge 1$,
$$\operatorname{prox}_{\gamma_k \widehat{F}^{(2)}}(z_k + \gamma_k g_*) = \arg\min_{x \in \mathcal{H}}\left\{\gamma_k F^{(2)}(x) + \gamma_k\langle g_*, x - x_*\rangle + \frac{1}{2}\|x - z_k - \gamma_k g_*\|^2\right\} = \arg\min_{x \in \mathcal{H}}\left\{\gamma_k F^{(2)}(x) + \frac{1}{2}\|x - z_k\|^2\right\} = x_k. \quad \square$$

By Lemma 1.2, in proving Theorem 2 we may assume without loss of generality that $\nabla F^{(1)}(x_*) = 0 \in \partial F^{(2)}(x_*)$ (and $F^{(1)}(x_*) = F^{(2)}(x_*) = 0$).

### 1.3 Closed-Form Dual Multipliers and Positivity Lemma

Fix any integer $N \ge 1$. Define the numerator polynomial $P_H(N, k)$ and denominator sequence $D_k$:
$$P_H(N, k) := (k+1)\big(2N(N+3)(k+4) - k^3 - 5k^2 - 2k + 16\big) = 8(N+1)(N+2) H(N, k),$$
$$D_k := 2N(N+7) - k(k+7) \qquad (0 \le k \le N).$$
Define the **smooth consecutive-chain weights** (shared by both Theorem 1 and Theorem 2):
$$a_{-1} := 0, \qquad a_k := \frac{8 H(N, k)}{D_k} = \frac{P_H(N, k)}{(N+1)(N+2) D_k} \quad (0 \le k \le N-1), \qquad a_N := 1, \qquad b_k := a_k - a_{k-1} \quad (0 \le k \le N).$$
For Theorem 2, define the **baseline nonsmooth weights**, the **consecutive subdifferential monotonicity weights** $\rho_k$, and the **shifted nonsmooth weights**:
$$\tilde{a}_0^{(0)} := 0, \qquad \tilde{a}_k^{(0)} := \frac{8 H(N, k-1)}{D_k} = \frac{P_H(N, k-1)}{(N+1)(N+2) D_k} \quad (1 \le k \le N), \qquad \tilde{a}_N^{(0)} = 1,$$
$$\rho_0 := 0, \qquad \rho_k := \frac{k+1}{k+3}\tilde{a}_k^{(0)} \quad (1 \le k \le N-1), \qquad \rho_N := 0,$$
$$\tilde{a}_0 := 0, \qquad \tilde{a}_k := \tilde{a}_k^{(0)} - \rho_k \frac{D_k - D_{k+1}}{D_k} = \tilde{a}_k^{(0)}\left(1 - \frac{2(k+1)(k+4)}{(k+3) D_k}\right) \quad (1 \le k \le N-1), \qquad \tilde{a}_N := 1,$$
$$\tilde{b}_k := \tilde{a}_k - \tilde{a}_{k-1} \quad (1 \le k \le N), \qquad \mu_{k, k+1} := \tilde{a}_k + \rho_k, \qquad \mu_{k+1, k} := \rho_k \quad (1 \le k \le N-1).$$
Note the key identity $D_k a_k = D_{k+1} \tilde{a}_{k+1}^{(0)} = 8 H(N, k)$ for all $0 \le k \le N-1$, and at $k = 0$: $P_H(N, 0) = 8(N+1)(N+2)$, so $a_0 = \frac{8}{2N(N+7)} = \frac{4}{N(N+7)}$.

**Lemma 1.3 (Strict Positivity of All Multipliers).** *For every integer $N \ge 1$:*
1. $D_k > 0$ for all $0 \le k \le N$, $a_k > 0$ for all $0 \le k \le N-1$, and $b_k > 0$ for all $0 \le k \le N$.
2. $\tilde{a}_k^{(0)} > 0$ ($1 \le k \le N$), $\rho_k > 0$ ($1 \le k \le N-1$), $\tilde{a}_k > 0$ ($1 \le k \le N$), $\mu_{k, k+1} > 0$ ($1 \le k \le N-1$), and $\tilde{b}_k > 0$ ($1 \le k \le N$).

*Proof.* Substituting nonnegatively parameterized indices $(u, m) \in \mathbb{Z}_{\ge 0}^2$ (specifically $k = u, N = u+m+1$ for $a_k$; $k = u+1, N = u+m+2$ for $b_k$ and $\tilde{a}_k$; $k = u+2, N = u+m+3$ for $\tilde{b}_k$; and $N = n+1$ or $n+2$ for boundary indices), every numerator and every denominator factor expands as a polynomial with strictly positive constant term and **zero negative coefficients** in $\mathbb{Z}_{\ge 0}[u, m]$ or $\mathbb{Z}_{\ge 0}[n]$ (explicitly verified in `verify.py`). $\square$

---

## 2. Theorem 1: Tight Bound for Unconstrained Secondary Iterate $x_N$ (FPGM1 & FPGM2)

**Theorem 1.** *Let $F^{(1)} \in \mathcal{F}_{0,L}(\mathcal{H})$ with minimizer $x_*$ ($\nabla F^{(1)}(x_*) = 0$) and $F^{(2)} \equiv 0$. For any $x_0 \in \mathcal{H}$ with $\|x_0 - x_*\| \le R$ ($R \ge 0$) and every integer $N \ge 1$, the secondary iterate $x_N$ of FPGM1 and FPGM2 (which coincide identically when $F^{(2)} = 0$) satisfies*
$$F^{(1)}(x_N) - F^{(1)}(x_*) \le \frac{2 L R^2}{N^2 + 7N + 4}.$$
*Moreover, for every $N \ge 1$, $L > 0$, and $R \ge 0$ on any real Hilbert space $\mathcal{H}$ with $\dim(\mathcal{H}) \ge 1$, this bound is attained with equality by embedding the one-dimensional Huber function (for $\mathcal{H} = \{0\}$ the gap is trivially $0$).*

### 2.1 Exact Dual Slack and Decoupling of Consecutive Gradients

Set $L = 1$, $x_* = 0$, $F^{(1)}(x_*) = 0$, $\tau_N^{\mathrm{unc}} := \frac{2}{N^2 + 7N + 4}$, and $c := 2\tau_N^{\mathrm{unc}} = \frac{4}{N^2 + 7N + 4}$. With $a_k, b_k > 0$ from Section 1.3, summing the nonpositive smooth interpolation residuals telescopes the function value identically:
$$\sum_{k=0}^N b_k \mathcal{I}_{F^{(1)}}(x_*, x_k) + \sum_{k=0}^{N-1} a_k \mathcal{I}_{F^{(1)}}(x_k, x_{k+1}) = F^{(1)}(x_N) - F^{(1)}_* - \sum_{k=0}^N b_k\langle g_k, x_k\rangle - \sum_{k=0}^{N-1} a_k\langle g_{k+1}, x_{k+1} - x_k\rangle + \sum_{k=0}^N \frac{b_k}{2}\|g_k\|^2 + \sum_{k=0}^{N-1} \frac{a_k}{2}\|g_{k+1} - g_k\|^2 \le 0.$$
Thus $F^{(1)}(x_N) - F^{(1)}_* \le \frac{c}{2}\|x_0\|^2$ follows from $S_{\mathrm{unc}}(N) \ge 0$, where
$$S_{\mathrm{unc}}(N) := \frac{c}{2}\|x_0\|^2 + \sum_{k=0}^N \frac{b_k}{2}\|g_k\|^2 + \sum_{k=0}^{N-1}\frac{a_k}{2}\|g_{k+1} - g_k\|^2 - \sum_{k=0}^N b_k\langle g_k, x_k\rangle - \sum_{k=0}^{N-1} a_k\langle g_{k+1}, x_{k+1} - x_k\rangle.$$
By Lemma 1.1(2) with $u_{k-1} = g_{k-1}$, we have $x_k - x_{k-1} = \frac{2}{k}(\tilde{z}_k - x_k) - g_{k-1}$ for every $1 \le k \le N$. Substituting this into each consecutive term produces an exact cancellation of the cross-gradient inner product $\langle g_k, g_{k-1}\rangle$:
$$\frac{a_{k-1}}{2}\|g_k - g_{k-1}\|^2 - a_{k-1}\langle g_k, x_k - x_{k-1}\rangle = \frac{a_{k-1}}{2}\|g_k\|^2 + \frac{a_{k-1}}{2}\|g_{k-1}\|^2 - \frac{2a_{k-1}}{k}\langle g_k, \tilde{z}_k - x_k\rangle.$$
Since $b_k + a_{k-1} + a_k = 2a_k$ for $0 \le k \le N-1$ and $b_N + a_{N-1} = a_N = 1$, defining
$$\boldsymbol{d}_0 := \begin{bmatrix} 0 \\ \frac{a_0}{2} \end{bmatrix}, \qquad \boldsymbol{d}_k := \begin{bmatrix} \frac{a_{k-1}}{k} \\ \frac{1}{2}\left(a_k - \frac{k+2}{k}a_{k-1}\right) \end{bmatrix} \quad (1 \le k \le N),$$
collapses $S_{\mathrm{unc}}(N)$ identically to
$$S_{\mathrm{unc}}(N) = \frac{c}{2}\|x_0\|^2 + \sum_{k=0}^{N-1}\Big(a_k\|g_k\|^2 - 2\langle g_k, \boldsymbol{d}_k^\top \boldsymbol{w}_k\rangle\Big) + \frac{1}{2}\|g_N - 2\boldsymbol{d}_N^\top \boldsymbol{w}_N\|^2 - 2\|\boldsymbol{d}_N^\top \boldsymbol{w}_N\|^2.$$
Setting $Q_N := 2\boldsymbol{d}_N \boldsymbol{d}_N^\top$, the remaining sum over $k = 0, \dots, N-1$ telescopes via any sequence of symmetric $2 \times 2$ matrices $Q_1, \dots, Q_{N-1}$:
$$S_{\mathrm{unc}}(N) = \frac{1}{2}\|g_N - 2\boldsymbol{d}_N^\top \boldsymbol{w}_N\|^2 + \sum_{k=0}^{N-1} \begin{bmatrix} \boldsymbol{w}_k \\ g_k \end{bmatrix}^\top S_k \begin{bmatrix} \boldsymbol{w}_k \\ g_k \end{bmatrix},$$
where at $k = 0$ ($\boldsymbol{w}_0 = x_0[1, 1]^\top$) and $k = 1$ ($\boldsymbol{w}_1 = x_1[1, 1]^\top$ since $\tilde{z}_1 = x_1$), the state is one-dimensional ($Q_0$ only acts on $[1,1]^\top$ with $[1,1]Q_0[1,1]^\top = \frac{c}{2}$, and $Q_1$ only acts on $[1,1]^\top$ with scalar $q_1$), and for every $2 \le k \le N-1$,
$$S_k := \begin{pmatrix} Q_k - M_k^\top Q_{k+1} M_k & M_k^\top Q_{k+1} \boldsymbol{c}_k - \boldsymbol{d}_k \\ (M_k^\top Q_{k+1} \boldsymbol{c}_k - \boldsymbol{d}_k)^\top & a_k - \boldsymbol{c}_k^\top Q_{k+1} \boldsymbol{c}_k \end{pmatrix}.$$

### 2.2 Explicit Cases $N = 1$ and $N = 2$

- **$N = 1$** ($c = \frac{1}{3}, a_0 = \frac{1}{2}, b_0 = b_1 = \frac{1}{2}$): $S_{\mathrm{unc}}(1)$ is the exact two-square identity
  $$S_{\mathrm{unc}}(1) = \frac{1}{2}\left\|g_1 - \frac{1}{2}x_1\right\|^2 + \frac{1}{24}\|x_0 - 3 g_0\|^2 \ge 0.$$
- **$N = 2$** ($c = \frac{2}{11}, a_0 = \frac{2}{9}, a_1 = \frac{9}{14}, q_1 = \frac{7}{81}$): $S_{\mathrm{unc}}(2)$ is the exact three-square identity
  $$S_{\mathrm{unc}}(2) = \frac{11}{81}\left\|g_0 - \frac{2}{11}x_0\right\|^2 + \frac{719}{1568}\left\|g_1 - \frac{2}{9}x_1\right\|^2 + \frac{1}{2}\|g_2 - 2\boldsymbol{d}_2^\top \boldsymbol{w}_2\|^2 \ge 0.$$

### 2.3 Closed-Form Lyapunov Matrices $Q_k$ and Symbolic Positivity for All $N \ge 3$

Along the worst-case trajectory $g_k \equiv c$, $x_0 = 1$, the state is
$$\boldsymbol{w}_k^{\mathrm{wc}} := \begin{bmatrix} 1 - \frac{c}{4}k(k+3) \\ 1 - \frac{c}{8}k(k+7) \end{bmatrix}, \qquad \boldsymbol{v}_k := \begin{bmatrix} (\boldsymbol{w}_k^{\mathrm{wc}})_2 \\ -(\boldsymbol{w}_k^{\mathrm{wc}})_1 \end{bmatrix} \perp \boldsymbol{w}_k^{\mathrm{wc}}.$$
Enforcing $S_k \begin{bmatrix} \boldsymbol{w}_k^{\mathrm{wc}} \\ c \end{bmatrix} = 0$ defines $\boldsymbol{p}_k := Q_k \boldsymbol{w}_k^{\mathrm{wc}}$ via the backward linear recurrence $\boldsymbol{p}_N = c\boldsymbol{d}_N$, $\boldsymbol{p}_k = M_k^\top \boldsymbol{p}_{k+1} + c\boldsymbol{d}_k$, which has the exact closed form (verified symbolically for all $N, k$ in `verify.py`):
$$\boldsymbol{p}_k = \frac{c}{2(N+1)(N+2) D_{k-1}} \begin{bmatrix} P_1(N, k) \\ P_2(N, k) \end{bmatrix},$$
where $P_1(N, k) = 2N^4 + 20N^3 - 3N^2 k^2 - 7N^2 k + 60N^2 - 17N k^2 - 45N k + 54N + k^4 + 6k^3 + 5k^2 - 8k + 28$ and $P_2(N, k) = -4(k+2)(N^2 - 2Nk + N + k^2 + k + 2)$.
At $k = 1$, $q_1 := \frac{\boldsymbol{p}_1^\top \boldsymbol{w}_1^{\mathrm{wc}}}{((\boldsymbol{w}_1^{\mathrm{wc}})_1)^2}$ satisfies $S_0 \begin{bmatrix} 1 \\ c \end{bmatrix} = 0$ and $S_1 \begin{bmatrix} (\boldsymbol{w}_1^{\mathrm{wc}})_1 \\ c \end{bmatrix} = 0$. For every $2 \le k \le N-1$, define the symmetric matrix $\overline{Q}_k$ satisfying $\overline{Q}_k \boldsymbol{w}_k^{\mathrm{wc}} = \boldsymbol{p}_k$ by
$$\overline{Q}_k := \frac{(\boldsymbol{p}_k)_1}{(\boldsymbol{w}_k^{\mathrm{wc}})_2}\begin{pmatrix} 0 & 1 \\ 1 & \frac{(\boldsymbol{p}_k)_2}{(\boldsymbol{p}_k)_1} - \frac{(\boldsymbol{w}_k^{\mathrm{wc}})_1}{(\boldsymbol{w}_k^{\mathrm{wc}})_2} \end{pmatrix},$$
and determine the unique scalar $t_k$ forcing $(S_{k-1})_{1,3} = \boldsymbol{e}_1^\top (M_{k-1}^\top Q_k \boldsymbol{c}_{k-1} - \boldsymbol{d}_{k-1}) = 0$:
$$Q_k := \overline{Q}_k + t_k \boldsymbol{v}_k \boldsymbol{v}_k^\top, \qquad t_k := \frac{(\boldsymbol{d}_{k-1})_1 - \boldsymbol{e}_1^\top M_{k-1}^\top \overline{Q}_k \boldsymbol{c}_{k-1}}{(\boldsymbol{e}_1^\top M_{k-1}^\top \boldsymbol{v}_k)(\boldsymbol{v}_k^\top \boldsymbol{c}_{k-1})}.$$

**Proposition 2.1 (PSD Verification for All $N \ge 3$).** *With the above closed-form $\{Q_k\}_{k=1}^N$, every step matrix $S_k$ ($0 \le k \le N-1$) is positive semidefinite for all $N \ge 3$:*
1. *Step $k = 0$*: $S_0 = \mathrm{br}_0 [c, -1]^\top [c, -1]$ with $\mathrm{br}_0 := a_0 - q_1 > 0$ (in $n = N-1 \ge 0$, reduced rational form $\frac{2(N^2+7N+4)}{N^2(N+7)^2}$ of degrees $2/4$, checked in `verify.py` in common-denominator factored form of degrees $6/8$ with zero negative coefficients).
2. *Step $k = 1$*: $S_1 = \mathrm{br}_1 \left[\frac{c}{1-c}, -1\right]^\top \left[\frac{c}{1-c}, -1\right]$ with $\mathrm{br}_1 := a_1 - \boldsymbol{c}_1^\top Q_2 \boldsymbol{c}_1 > 0$ (univariate in $n = N-3 \ge 0$, zero negative coefficients).
3. *Interior steps $2 \le k \le N-2$ ($N \ge 4$)*: By construction $(S_k)_{1,3} = 0$ and $S_k[\boldsymbol{w}_k^{\mathrm{wc}}; c] = 0$, so $\det(S_k) = 0$ implies $(S_k)_{2,2} = \frac{(S_k)_{1,2}^2}{(S_k)_{1,1}} + \frac{(S_k)_{2,3}^2}{(S_k)_{3,3}}$ and hence the exact rank-2 two-square decomposition
   $$S_k = \frac{1}{s_{11}}\begin{bmatrix} s_{11} \\ s_{12} \\ 0 \end{bmatrix}\begin{bmatrix} s_{11} & s_{12} & 0 \end{bmatrix} + \frac{1}{s_{33}}\begin{bmatrix} 0 \\ s_{23} \\ s_{33} \end{bmatrix}\begin{bmatrix} 0 & s_{23} & s_{33} \end{bmatrix}.$$
   Substituting $k = u + 2$, $N = u + m + 4$ ($u, m \ge 0$), both $s_{11} = (S_k)_{1,1}$ and $s_{33} = (S_k)_{3,3}$ have numerators and denominators with **zero negative coefficients** in $\mathbb{Z}_{\ge 0}[u, m]$, so $s_{11} > 0, s_{33} > 0 \implies S_k \succeq 0$.
4. *Terminal step $k = N-1$ ($N \ge 3$)*: Since $S_{N-1}[\boldsymbol{w}_{N-1}^{\mathrm{wc}}; c] = 0$, $S_{N-1} \succeq 0$ iff its restriction to the complementary 2D basis $([\boldsymbol{v}_{N-1}; 0], [0; 1])$ is PSD, i.e., $\mathrm{br}_{N-1} := a_{N-1} - \boldsymbol{c}_{N-1}^\top Q_N \boldsymbol{c}_{N-1} > 0$ and $\det_2(S_{N-1}) := \mathrm{tl}_{N-1}\mathrm{br}_{N-1} - \mathrm{tr}_{N-1}^2 > 0$. Substituting $N = n + 3$ ($n \ge 0$), both $\mathrm{br}_{N-1}$ and $\det_2(S_{N-1})$ have numerators and denominators with **zero negative coefficients** in $\mathbb{Z}_{\ge 0}[n]$.

Thus $S_{\mathrm{unc}}(N) \ge 0$ for all $N \ge 1$, proving the upper bound (including $R = 0$ since $S_{\mathrm{unc}}(N)$ uses $\|x_0 - x_*\|^2 \le R^2$ directly).

### 2.4 Tightness Proof (1D Huber Attainment)

For any $N \ge 1$, $L > 0$, and $R \ge 0$, set $c := \frac{4 L R}{N^2 + 7N + 4}$, $x_0 := R$, $x_* := 0$, and define the 1D Huber function $F^{(1)} \in \mathcal{F}_{0,L}(\mathbb{R})$ by
$$F^{(1)}(x) := \begin{cases} \frac{L}{2}x^2, & |x| \le c/L, \\ c|x| - \frac{c^2}{2L}, & |x| > c/L. \end{cases}$$
If $R = 0$, equality holds trivially. For $R > 0$, induction on $k = 0, \dots, N$ using Lemma 1.1(3) shows that as long as $x_j \ge c/L$ for $j < k$, we have $g_j = c$ and
$$x_k = R - \frac{c}{L}H(k, k-1) = R\left(1 - \frac{k(k+7)}{2(N^2 + 7N + 4)}\right) \ge R\left(1 - \frac{N(N+7)}{2(N^2 + 7N + 4)}\right) = \frac{N^2 + 7N + 8}{2(N^2 + 7N + 4)} R > \frac{4 R}{N^2 + 7N + 4} = \frac{c}{L},$$
since $N^2 + 7N + 8 > 8$ for all $N \ge 1$. Hence $g_k = c$ for every $k = 0, \dots, N$ and
$$F^{(1)}(x_N) - F^{(1)}(0) = c x_N - \frac{c^2}{2L} = c R\left(1 - \frac{N(N+7)}{2(N^2+7N+4)} - \frac{2}{N^2+7N+4}\right) = \frac{c R}{2} = \frac{2 L R^2}{N^2 + 7N + 4}. \quad \square$$

---

## 3. Theorem 2: Tight Bound for Constrained & Nonsmooth Composite FPGM2 Iterate $x_N$

**Theorem 2.** *Let $F^{(1)} \in \mathcal{F}_{0,L}(\mathcal{H})$, $F^{(2)} \in \mathcal{F}_{0,\infty}(\mathcal{H})$ (and in particular $F^{(2)} \in \mathcal{I}_\infty(\mathcal{H})$), and $x_* \in \mathcal{H}$ satisfy $0 \in \nabla F^{(1)}(x_*) + \partial F^{(2)}(x_*)$. For any $x_0 \in \mathcal{H}$ with $\|x_0 - x_*\| \le R$ ($R \ge 0$) and every integer $N \ge 1$, the iterate $x_N$ of FPGM2 with $\alpha_k = \frac{k-1}{k+2}$ and $\gamma_k = \frac{\alpha_k + 1}{L} = \frac{2k+1}{L(k+2)}$ satisfies*
$$F(x_N) - F(x_*) \le \frac{2 L R^2}{N(N+7)}.$$
*Moreover, for every $N \ge 1$, $L > 0$, and $R \ge 0$ on any real Hilbert space $\mathcal{H}$ with $\dim(\mathcal{H}) \ge 1$, this bound is attained with equality in BOTH the constrained subclass $\mathcal{I}_\infty(\mathcal{H})$ and the nonsmooth composite class $\mathcal{F}_{0,\infty}(\mathcal{H})$ by embedding the one-dimensional witnesses below (for $\mathcal{H} = \{0\}$ the gap is trivially $0$).*

### 3.1 Dual Slack with Consecutive Subdifferential Monotonicity and Exact Gradient Elimination

Set $L = 1$, $x_* = 0$, $\tau_N^{\mathrm{comp}} := \frac{2}{N(N+7)}$, and $c := 2\tau_N^{\mathrm{comp}} = \frac{4}{N(N+7)}$. By Lemma 1.2, assume $\nabla F^{(1)}(x_*) = 0 \in \partial F^{(2)}(x_*)$ and $F^{(1)}(x_*) = F^{(2)}(x_*) = 0$.

> **Structural insight (overcoming the pure-forward-chain barrier at $N \ge 8$):** Using only the forward consecutive chain $(*, k)$ and $(k, k+1)$ on $F^{(1)}$ and $F^{(2)}$ yields a PSD PEP slack matrix for $1 \le N \le 7$, while the baseline forward-only slack matrix becomes indefinite on the checked horizons $8 \le N \le 15$. Adding the consecutive **reverse** subgradient inequality $(k+1, k)$ on $F^{(2)}$ with weight $\rho_k = \frac{k+1}{k+3}\tilde{a}_k^{(0)}$ (equivalently, increasing the forward weight on $(k, k+1)$ from $\tilde{a}_k$ to $\mu_{k,k+1} = \tilde{a}_k + \rho_k$ and pairing it with $\mu_{k+1,k} = \rho_k$ to add $\rho_k \langle s_{k+1} - s_k, x_{k+1} - x_k\rangle \ge 0$) both restores exact tightness for all $N \ge 1$ and allows **exact elimination of all smooth gradients $g_0, \dots, g_N$**.

Form the nonnegatively weighted sum of interpolation residuals (with all weights strictly positive by Lemma 1.3):
$$\mathcal{R}_{\mathrm{comp}} := \sum_{k=0}^N b_k \mathcal{I}_{F^{(1)}}(x_*, x_k) + \sum_{k=0}^{N-1} a_k \mathcal{I}_{F^{(1)}}(x_k, x_{k+1}) + \sum_{k=1}^N \tilde{b}_k \mathcal{I}_{F^{(2)}}(x_*, x_k) + \sum_{k=1}^{N-1} \Big((\tilde{a}_k + \rho_k)\mathcal{I}_{F^{(2)}}(x_k, x_{k+1}) + \rho_k \mathcal{I}_{F^{(2)}}(x_{k+1}, x_k)\Big) \le 0.$$
Notice that the $F^{(1)}$ function values telescope to $F^{(1)}(x_N) - F^{(1)}_*$ and the $F^{(2)}$ function values telescope to $F^{(2)}(x_N) - F^{(2)}_*$ (since $(\tilde{a}_k + \rho_k)(F^{(2)}(x_{k+1}) - F^{(2)}(x_k)) + \rho_k(F^{(2)}(x_k) - F^{(2)}(x_{k+1})) = \tilde{a}_k(F^{(2)}(x_{k+1}) - F^{(2)}(x_k))$ and $\tilde{a}_0 = 0, \tilde{a}_N = 1$). Thus $F(x_N) - F_* \le \frac{c}{2}\|x_0\|^2$ follows from $S_{\mathrm{comp}}(N) \ge 0$, where
$$\begin{aligned}
S_{\mathrm{comp}}(N) &:= \frac{c}{2}\|x_0\|^2 + \sum_{k=0}^N \frac{b_k}{2}\|g_k\|^2 + \sum_{k=0}^{N-1}\frac{a_k}{2}\|g_{k+1} - g_k\|^2 - \sum_{k=0}^N b_k\langle g_k, x_k\rangle - \sum_{k=0}^{N-1} a_k\langle g_{k+1}, x_{k+1} - x_k\rangle \\
&\quad - \sum_{k=1}^N \tilde{b}_k \langle s_k, x_k\rangle - \sum_{k=1}^{N-1}\tilde{a}_k\langle s_{k+1}, x_{k+1} - x_k\rangle - \sum_{k=1}^{N-1}\rho_k\langle s_{k+1} - s_k, x_{k+1} - x_k\rangle.
\end{aligned}$$
Substitute $s_{k+1} = u_k - g_k$ ($0 \le k \le N-1$). Grouping all terms linear in $g_0, \dots, g_N$ yields an exact summation-by-parts identity:
$$-\sum_{k=0}^N b_k\langle g_k, x_k\rangle - \sum_{k=0}^{N-1} a_k\langle g_{k+1}, x_{k+1} - x_k\rangle + \sum_{k=0}^{N-1}\langle g_k, \tilde{a}_{k+1}x_{k+1} - \tilde{a}_k x_k\rangle + \sum_{k=1}^{N-1}\rho_k\langle g_k - g_{k-1}, x_{k+1} - x_k\rangle = \sum_{k=0}^{N-1} \langle g_{k+1} - g_k,\; r_k\rangle,$$
where
$$r_k := a_k x_k - \tilde{a}_{k+1} x_{k+1} + \rho_{k+1}(x_{k+2} - x_{k+1}) \quad (0 \le k \le N-2), \qquad r_{N-1} := a_{N-1} x_{N-1} - x_N.$$
Completing the square in $g_{k+1} - g_k$ for every $k = 0, \dots, N-1$ eliminates **every smooth gradient $g_0, \dots, g_N$** identically:
$$S_{\mathrm{comp}}(N) = \sum_{k=0}^N \frac{b_k}{2}\|g_k\|^2 + \sum_{k=0}^{N-1}\frac{a_k}{2}\left\|g_{k+1} - g_k + \frac{1}{a_k}r_k\right\|^2 + R(x_0, u_0, \dots, u_{N-1}),$$
where the remaining quadratic form depends **only** on $(x_0, u_0, \dots, u_{N-1})$:
$$R := \frac{c}{2}\|x_0\|^2 - \sum_{k=0}^{N-1}\frac{1}{2a_k}\|r_k\|^2 - \sum_{k=0}^{N-1}\langle u_k, \tilde{a}_{k+1}x_{k+1} - \tilde{a}_k x_k\rangle - \sum_{k=1}^{N-1}\rho_k\langle u_k - u_{k-1}, x_{k+1} - x_k\rangle.$$

### 3.2 Exact Step-by-Step Decoupling of $R$ into a Rank-2 State

For each $k = 1, \dots, N$, define $\boldsymbol{\ell}_k \in \mathbb{R}^2$ by
$$\boldsymbol{\ell}_k := \begin{bmatrix} -\frac{2}{k}a_{k-1} \\ \frac{k+2}{k}a_{k-1} - \tilde{a}_k \end{bmatrix}.$$
By Lemma 1.1(2), $a_{k-1} x_{k-1} - \tilde{a}_k x_k = a_{k-1} u_{k-1} + \boldsymbol{\ell}_k^\top \boldsymbol{w}_k$ for every $1 \le k \le N$ (at $k = 1$, since $\tilde{z}_1 = x_1$, $\boldsymbol{\ell}_1^\top \boldsymbol{w}_1 = (a_0 - \tilde{a}_1)x_1$ and $x_0 = x_1 + u_0$). Therefore $r_{k-1} = a_{k-1} u_{k-1} + \boldsymbol{\ell}_k^\top \boldsymbol{w}_k + \rho_k(x_{k+1} - x_k)$, and expanding $-\frac{1}{2a_{k-1}}\|r_{k-1}\|^2$ yields the **exact cross-term cancellation**
$$-\frac{1}{2a_{k-1}}\|r_{k-1}\|^2 + \rho_k\langle u_{k-1}, x_{k+1} - x_k\rangle = -\frac{a_{k-1}}{2}\|u_{k-1}\|^2 - \langle u_{k-1}, \boldsymbol{\ell}_k^\top \boldsymbol{w}_k\rangle - \frac{1}{2a_{k-1}}\|\boldsymbol{\ell}_k^\top \boldsymbol{w}_k + \rho_k(x_{k+1} - x_k)\|^2,$$
completely removing every coupling between $u_{k-1}$ and $(x_{k+1} - x_k)$! Moreover, at $k = 0$ ($x_0 = x_1 + u_0$, $\tilde{a}_0 = 0$, and $a_0 = c = \frac{4}{N(N+7)}$),
$$\frac{c}{2}\|x_0\|^2 - \frac{a_0}{2}\|u_0\|^2 - \langle u_0, (a_0 - \tilde{a}_1)x_1\rangle - \langle u_0, \tilde{a}_1 x_1\rangle = \frac{c}{2}\|x_1\|^2,$$
so $(x_0, u_0)$ cancels out completely and $R$ depends only on $(x_1, u_1, \dots, u_{N-1})$!
Specifically, for $N = 1$, $R \equiv 0$, yielding the immediate **3-square identity**
$$S_{\mathrm{comp}}(1) = \frac{1}{4}\|g_0\|^2 + \frac{1}{4}\|g_1\|^2 + \frac{1}{4}\|g_1 - g_0 + x_0 - 2x_1\|^2 \ge 0.$$
For $N \ge 2$, setting $Q_N^{\mathrm{comp}} := \frac{1}{2a_{N-1}}\boldsymbol{\ell}_N \boldsymbol{\ell}_N^\top$, we obtain the exact additive decomposition
$$R(x_1, u_1, \dots, u_{N-1}) = \frac{c}{2}\|x_1\|^2 + \sum_{k=1}^{N-1} \begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix}^\top C_k \begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix} - (\boldsymbol{w}_N)^\top Q_N^{\mathrm{comp}} \boldsymbol{w}_N,$$
where for each $1 \le k \le N-1$, writing $\boldsymbol{\beta}_k := \left[\frac{2}{k+3}, -\frac{2}{k+3}\right]^\top$, $\gamma_k' := \frac{2k+3}{k+3}$ (so $x_{k+1} - x_k = \boldsymbol{\beta}_k^\top \boldsymbol{w}_k - \gamma_k' u_k$), and $\boldsymbol{v}_{A,k} := \begin{bmatrix} \boldsymbol{\ell}_k + \rho_k \boldsymbol{\beta}_k \\ -\rho_k \gamma_k' \end{bmatrix}$, the $3 \times 3$ stage matrix $C_k$ is defined by
$$\begin{aligned}
\begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix}^\top C_k \begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix} &:= -\frac{1}{2a_{k-1}}\left\|\boldsymbol{v}_{A,k}^\top \begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix}\right\|^2 - \rho_k\langle u_k, \boldsymbol{\beta}_k^\top \boldsymbol{w}_k - \gamma_k' u_k\rangle \\
&\quad - \langle u_k, \tilde{a}_{k+1}x_{k+1} - \tilde{a}_k x_k\rangle - \frac{a_k}{2}\|u_k\|^2 - \langle u_k, \boldsymbol{\ell}_{k+1}^\top (M_k \boldsymbol{w}_k - \boldsymbol{c}_k u_k)\rangle.
\end{aligned}$$
Introducing symmetric $2 \times 2$ matrices $Q_2^{\mathrm{comp}}, \dots, Q_{N-1}^{\mathrm{comp}}$ (and $Q_1^{\mathrm{comp}}$ acting on $\boldsymbol{w}_1 = x_1[1,1]^\top$ with $[1,1]Q_1^{\mathrm{comp}}[1,1]^\top = \frac{c}{2}$),
$$R = \sum_{k=1}^{N-1} \begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix}^\top S_k^{\mathrm{comp}} \begin{bmatrix} \boldsymbol{w}_k \\ u_k \end{bmatrix}, \qquad S_k^{\mathrm{comp}} := \begin{pmatrix} Q_k^{\mathrm{comp}} - M_k^\top Q_{k+1}^{\mathrm{comp}} M_k & M_k^\top Q_{k+1}^{\mathrm{comp}} \boldsymbol{c}_k \\ \boldsymbol{c}_k^\top Q_{k+1}^{\mathrm{comp}} M_k & -\boldsymbol{c}_k^\top Q_{k+1}^{\mathrm{comp}} \boldsymbol{c}_k \end{pmatrix} + C_k.$$
For **$N = 2$** ($c = \frac{2}{9}$), $S_1^{\mathrm{comp}}$ on $(x_1, u_1)$ annihilates $[1-c, c]^\top = [\frac{7}{9}, \frac{2}{9}]^\top$ and equals $\frac{3995}{28224}\left\|u_1 - \frac{2}{7}x_1\right\|^2 \ge 0$, yielding an explicit 6-square identity for $S_{\mathrm{comp}}(2)$.

### 3.3 Closed-Form Lyapunov Matrices $Q_k^{\mathrm{comp}}$ and Symbolic Positivity for All $N \ge 3$

Along the worst-case trajectory $u_k \equiv c$, $x_0 = 1$, we have $\boldsymbol{w}_k^{\mathrm{wc}} = \left[1 - \frac{c}{4}k(k+3),\; \frac{D_k}{D_0}\right]^\top$ and $r_{k-1}^{\mathrm{wc}} = \frac{a_{k-1}D_{k-1} - \tilde{a}_k D_k + \rho_k(D_{k+1}-D_k)}{D_0} = 0$, whence $\boldsymbol{v}_{A,k}^\top [\boldsymbol{w}_k^{\mathrm{wc}}; c] = -a_{k-1} c$ and $\boldsymbol{\ell}_N^\top \boldsymbol{w}_N^{\mathrm{wc}} = -a_{N-1} c$. Consequently, the backward recurrence $S_k^{\mathrm{comp}}[\boldsymbol{w}_k^{\mathrm{wc}}; c] = 0$ for $\boldsymbol{p}_k^{\mathrm{comp}} := Q_k^{\mathrm{comp}}\boldsymbol{w}_k^{\mathrm{wc}}$ simplifies via exact cancellation of $\rho_k$ and $\tilde{a}_k$ to the closed form
$$\boldsymbol{p}_k^{\mathrm{comp}} = \frac{c}{2}\begin{bmatrix} 1 - \frac{(k+1)(k+2)}{(N+1)(N+2)} + \frac{2}{k}a_{k-1} \\ \frac{(k+1)(k+2)}{(N+1)(N+2)} - \frac{k+2}{k}a_{k-1} \end{bmatrix} \qquad (1 \le k \le N),$$
satisfying $(\boldsymbol{p}_1^{\mathrm{comp}})^\top \boldsymbol{w}_1^{\mathrm{wc}} = \frac{c}{2}(1-c)^2$ and $\boldsymbol{p}_N^{\mathrm{comp}} = Q_N^{\mathrm{comp}}\boldsymbol{w}_N^{\mathrm{wc}} = -\frac{c}{2}\boldsymbol{\ell}_N$ identically.
For $2 \le k \le N-1$, define $\overline{Q}_k^{\mathrm{comp}}$ from $(\boldsymbol{p}_k^{\mathrm{comp}}, \boldsymbol{w}_k^{\mathrm{wc}})$ by the same rank-2 formula as in Section 2.3 (satisfying $\overline{Q}_k^{\mathrm{comp}}\boldsymbol{w}_k^{\mathrm{wc}} = \boldsymbol{p}_k^{\mathrm{comp}}$), let $\boldsymbol{v}_k := [(\boldsymbol{w}_k^{\mathrm{wc}})_2, -(\boldsymbol{w}_k^{\mathrm{wc}})_1]^\top$, and set
$$Q_k^{\mathrm{comp}} := \overline{Q}_k^{\mathrm{comp}} + t_k^{\mathrm{comp}} \boldsymbol{v}_k \boldsymbol{v}_k^\top, \qquad t_k^{\mathrm{comp}} := \frac{-\boldsymbol{e}_1^\top (M_{k-1}^\top \overline{Q}_k^{\mathrm{comp}} \boldsymbol{c}_{k-1}) - (C_{k-1})_{1,3}}{(\boldsymbol{e}_1^\top M_{k-1}^\top \boldsymbol{v}_k)(\boldsymbol{v}_k^\top \boldsymbol{c}_{k-1})} + \frac{6 c}{k(k-1)}.$$

**Proposition 3.1 (PSD Verification for All $N \ge 3$).** *With the above closed-form $\{Q_k^{\mathrm{comp}}\}_{k=2}^{N}$, every step matrix $S_k^{\mathrm{comp}}$ ($1 \le k \le N-1$) satisfies $S_k^{\mathrm{comp}}[\boldsymbol{w}_k^{\mathrm{wc}}; c] = 0$ identically and is positive semidefinite for all $N \ge 3$:*
1. *Step $k = 1$*: $\mathrm{br}_1 := (S_1^{\mathrm{comp}})_{3,3} > 0$ (univariate in $n = N-3 \ge 0$: numerator degree $24$, all $14$ factored denominator polynomials positive, zero negative coefficients).
2. *Interior steps $2 \le k \le N-2$ ($N \ge 4$)*: Substituting $k = u + 2$, $N = u + m + 4$ ($u, m \ge 0$), both $\mathrm{br}_k := (S_k^{\mathrm{comp}})_{3,3}$ (numerator degree $39$, $15$ denominator factors) and the $2 \times 2$ complementary-basis determinant $\det_2(S_k^{\mathrm{comp}}) := \mathrm{tl}_k \mathrm{br}_k - \mathrm{tr}_k^2$ (numerator degree $104$, $21$ denominator factors) have **zero negative coefficients** in $\mathbb{Z}_{\ge 0}[u, m]$ and strictly positive factored denominators.
3. *Terminal step $k = N-1$ ($N \ge 3$)*: Substituting $N = n + 3$ ($n \ge 0$), both $\mathrm{br}_{N-1}$ (numerator degree $21$, $7$ denominator factors) and $\det_2(S_{N-1}^{\mathrm{comp}})$ (numerator degree $76$, $15$ denominator factors) have **zero negative coefficients** in $\mathbb{Z}_{\ge 0}[n]$ and strictly positive factored denominators.

Hence $S_{\mathrm{comp}}(N) \ge 0$ for all $N \ge 1$, proving the upper bound for all $F^{(2)} \in \mathcal{F}_{0,\infty}(\mathcal{H})$ (and hence also for the subclass $F^{(2)} \in \mathcal{I}_\infty(\mathcal{H})$).

### 3.4 Tightness Proofs (Constrained and Nonsmooth Attainment)

Fix $N \ge 1$ and $L > 0$. If $R = 0$, then $x_0 = x_*$ and equality $0 = 0$ holds trivially on $F^{(1)} \equiv 0, F^{(2)} \equiv 0$. Now fix $R > 0$ (embedding $\mathbb{R} \hookrightarrow \mathcal{H}$ along any unit vector when $\dim(\mathcal{H}) \ge 1$) and set $c := \frac{4 L R}{N(N+7)}$, $x_0 := R$, $x_* := 0$.
- **Witness 2A (Constrained subclass $\mathcal{I}_\infty(\mathbb{R})$):** Take $F^{(1)}(x) := c x \in \mathcal{F}_{0,L}(\mathbb{R})$ and $F^{(2)}(x) := \iota_{[0, \infty)}(x) \in \mathcal{I}_\infty(\mathbb{R})$. Then $0 \in c + \partial \iota_{[0,\infty)}(0) = (-\infty, c]$, so $x_* = 0$ is optimal with $F_* = 0$. Since $\nabla F^{(1)} \equiv c$ and $x_k = R - \frac{c}{L}H(k, k-1) = R\left(1 - \frac{k(k+7)}{2N(N+7)}\right) \ge \frac{R}{2} > 0$ for all $k = 0, \dots, N$, inductively $z_k = x_k > 0$, so $\operatorname{prox}_{\gamma_k \iota_{[0,\infty)}}(z_k) = \max(0, z_k) = z_k$ ($s_k = 0$). Hence $F(x_N) - F_* = c x_N = c \cdot \frac{R}{2} = \frac{2 L R^2}{N(N+7)}$.
- **Witness 2B (Nonsmooth composite class $\mathcal{F}_{0,\infty}(\mathbb{R})$):** Take $F^{(1)}(x) := 0 \in \mathcal{F}_{0,L}(\mathbb{R})$ and $F^{(2)}(x) := c|x| \in \mathcal{F}_{0,\infty}(\mathbb{R})$. Then $x_* = 0$ is optimal with $F_* = 0$. For $k = 1, \dots, N$, assuming $x_j = R(1 - \frac{j(j+7)}{2N(N+7)}) > 0$ and $s_j = c$ for $1 \le j \le k-1$, we have $z_k = x_k^{\mathrm{wc}} + \gamma_k c \ge \frac{R}{2} + \gamma_k c > \gamma_k c$, so $\operatorname{prox}_{\gamma_k F^{(2)}}(z_k) = \operatorname{sign}(z_k)\max(0, |z_k| - \gamma_k c) = z_k - \gamma_k c = x_k^{\mathrm{wc}} > 0$ and $s_k = c$. Thus $F(x_N) - F_* = c|x_N| = c \cdot \frac{R}{2} = \frac{2 L R^2}{N(N+7)}$. $\square$

---

## 4. Theorem 3: FPGM1 Secondary Iterate $x_N$ Boundary Refinement and Infeasibility / Unboundedness

**Theorem 3.** *Consider FPGM1 with $\alpha_k = \frac{k-1}{k+2}$ ($k = 1, \dots, N$), $L > 0$, and $R > 0$ on any real Hilbert space $\mathcal{H}$ with $\dim(\mathcal{H}) \ge 1$.*
1. **Exact $N = 1$ boundary:** *For $N = 1$, $\alpha_1 = 0$, so $x_1 = y_1 = \operatorname{prox}_{F^{(2)}/L}(x_0 - \frac{1}{L}B^{-1}\nabla F^{(1)}(x_0)) \in \operatorname{dom} F^{(2)}$ is always feasible, and satisfies the tight worst-case bound*
   $$F(x_1) - F_* = F(y_1) - F_* \le \frac{L R^2}{4}$$
   *over both $F^{(2)} \in \mathcal{I}_\infty(\mathcal{H})$ and $F^{(2)} \in \mathcal{F}_{0,\infty}(\mathcal{H})$ (already implied by the primary-iterate $y_1$ bound and attained by Witnesses 2A and 2B at $N = 1$, where FPGM1 and FPGM2 coincide identically).*
2. **Strict infeasibility and unboundedness for every $N \ge 2$:** *For every integer $N \ge 2$, set $c_0 := \frac{8 L R}{N^2 + 5N + 2}$, $x_0 := R$, $x_* := 0$, and $F^{(1)}(x) := c_0 x \in \mathcal{F}_{0,L}(\mathbb{R})$.*
   - *For $F^{(2)} := \iota_{[0, \infty)} \in \mathcal{I}_\infty(\mathbb{R})$ ($x_* = 0$ optimal), FPGM1 generates $y_N = 0$ and*
     $$x_N = -\frac{2(N-1)}{N^2 + 5N + 2} R < 0 \notin [0, \infty),$$
     *so $x_N$ is strictly infeasible and $F(x_N) - F_* = +\infty$.*
   - *For $F^{(2)}_M(x) := M \max(0, -x) \in \mathcal{F}_{0,\infty}(\mathbb{R})$ with any $M > c_0$ ($x_* = 0$ optimal with $F_* = 0$), FPGM1 generates the exact same iterate sequence $\{y_k, x_k\}_{k=0}^N$ with $x_N = -\frac{2(N-1)}{N^2 + 5N + 2} R < 0$, yielding*
     $$F(x_N) - F_* = (M - c_0)\frac{2(N-1)}{N^2 + 5N + 2} R \xrightarrow{M \to +\infty} +\infty.$$

*Proof.* Part (1) follows immediately from $\alpha_1 = 0 \implies x_1 = y_1$, at which FPGM1 coincides with FPGM2 (Theorem 2 at $N = 1$: $\frac{2 L R^2}{1 \cdot 8} = \frac{L R^2}{4}$). Note that this refines the prose remark in Section 4.2.2 of Taylor–Hendrickx–Glineur (2017) (*"for any $N \ge 1$"*) to the exact threshold $N \ge 2$.

For Part (2), let $N \ge 2$. Define $S_y(0) := 0$, $S_y(k) := \frac{k^2 + 5k + 2}{8}$ ($k \ge 1$), and $S_x(k) := \frac{k(k+7)}{8}$ ($k \ge 0$). Direct substitution verifies the recurrences $S_y(k) = S_x(k-1) + 1$ and $S_x(k) = S_y(k) + \frac{k-1}{k+2}(S_y(k) - S_y(k-1))$ for all $k \ge 1$ (since $S_x(k-1) + 1 = \frac{(k-1)(k+6)+8}{8} = \frac{k^2+5k+2}{8} = S_y(k)$, and $S_y(k) - S_y(k-1) = \frac{2k+4}{8} = \frac{k+2}{4}$ for $k \ge 2$ gives $S_y(k) + \frac{k-1}{k+2}\frac{k+2}{4} = \frac{k^2+5k+2+2k-2}{8} = \frac{k(k+7)}{8} = S_x(k)$, while at $k=1$, $\alpha_1=0$ gives $S_x(1) = S_y(1) = 1$).
Observe that for every $z \ge 0$, both $\operatorname{prox}_{\iota_{[0,\infty)}/L}(z) = \max(0, z) = z$ and $\operatorname{prox}_{F^{(2)}_M/L}(z) = z$ (since $F^{(2)}_M(y) \ge 0 = F^{(2)}_M(z)$ and $\frac{L}{2}(y-z)^2 > 0$ for all $y \ne z$). For each $k = 1, \dots, N$,
$$x_{k-1} - \frac{c_0}{L} = R\left(1 - \frac{8 S_y(k)}{N^2 + 5N + 2}\right) = R\left(1 - \frac{k^2 + 5k + 2}{N^2 + 5N + 2}\right) \ge 0,$$
with strict inequality for $1 \le k \le N-1$ and equality ($= 0$) at $k = N$. By induction, $y_k = x_{k-1} - \frac{c_0}{L} = R(1 - \frac{k^2+5k+2}{N^2+5N+2})$ and $x_k = R(1 - \frac{k(k+7)}{N^2+5N+2})$ for $1 \le k \le N-1$, and at $k = N$:
$$y_N = 0, \qquad y_{N-1} = R \cdot \frac{(N^2 + 5N + 2) - ((N-1)^2 + 5(N-1) + 2)}{N^2 + 5N + 2} = \frac{2(N+2)}{N^2 + 5N + 2} R,$$
whence
$$x_N = y_N + \frac{N-1}{N+2}(y_N - y_{N-1}) = -\frac{N-1}{N+2} \cdot \frac{2(N+2)}{N^2 + 5N + 2} R = -\frac{2(N-1)}{N^2 + 5N + 2} R < 0.$$
Since $x_N < 0$, $\iota_{[0,\infty)}(x_N) = +\infty$ and $F^{(1)}(x_N) + F^{(2)}_M(x_N) = (c_0 - M)x_N = (M - c_0)\frac{2(N-1)}{N^2+5N+2} R \to +\infty$ as $M \to +\infty$, while $0 \in c_0 + [-M, 0] = \partial(F^{(1)} + F^{(2)}_M)(0)$ for all $M > c_0$ confirms $x_* = 0$ is a global minimizer with $F_* = 0$. $\square$
