# All-$N$ Interior Tightness, Minimum-Dimension Bounds, and Mixed-Schedule Tightness & Obstruction for Theorem 2.5 of Rotaru, Glineur, and Patrinos (*Mathematical Programming*, 2026)

## Primary Source & Target Problem

- **Authors:** Teodor Rotaru, François Glineur, and Panagiotis Patrinos
- **Title:** *Exact worst-case convergence rates of gradient descent: a complete analysis for all constant stepsizes over nonconvex and convex functions*
- **Venue / Preprint:** *Mathematical Programming* (2026), DOI `10.1007/s10107-025-02313-1`; `arXiv:2406.17506v2` (January 2026); earlier hypoconvex preprint `arXiv:2203.00775` (§4.1 records numerical higher-dimensional witnesses); also reproduced in T. Rotaru's PhD dissertation (*Exact Performance Analysis of Fundamental First-Order Optimization Methods*, KU Leuven / UCLouvain, February 2026, Conjecture 3.6.1).
- **Target Theorem (Section 2.4, Theorem 2.5, eq. (2.9); Sections 4.1, 5.2, 5.3):**
  Let $L > 0$, $\mu \in (-\infty, 0)$, curvature ratio $\kappa := \mu/L < 0$, and normalized stepsize threshold
  $$\overline{\gamma L}_1(\kappa) := \frac{3}{1 + \kappa + \sqrt{1 - \kappa + \kappa^2}} \in \left(\frac{3}{2}, 2\right).$$
  For $N$ iterations of gradient descent $x_{i+1} = x_i - \gamma_i \nabla f(x_i)$ on $f \in \mathcal{F}_{\mu, L}$ with arbitrary variable stepsizes $h_i := \gamma_i L \in (0, \overline{\gamma L}_1(\kappa)]$, **Theorem 2.5** establishes
  $$\frac{1}{2L}\min_{0 \le i \le N} \|\nabla f(x_i)\|^2 \le \frac{f(x_0) - f_*}{1 + \sum_{i=0}^{N-1} \phi(h_i, \kappa)}, \qquad \frac{1}{2L}\min_{0 \le i \le N} \|\nabla f(x_i)\|^2 \le \frac{f(x_0) - f(x_N)}{\sum_{i=0}^{N-1} \phi(h_i, \kappa)},$$
  where the piecewise per-step gain is
  $$\phi(h, \kappa) := \begin{cases} h\left(2 + \dfrac{\kappa h}{1 - \kappa}\right) = \dfrac{h(2 - 2\kappa + \kappa h)}{1 - \kappa}, & h \in (0, 1], \\[10pt] \dfrac{h(2 - h)(2 - \kappa h)}{2 - h - \kappa h}, & h \in (1, \overline{\gamma L}_1(\kappa)]. \end{cases}$$
  Rotaru, Glineur, and Patrinos proved 1D tightness on $(0, 1]^N$ (Proposition 5.7) and 2D tightness for constant stepsizes in $(1, \overline{\gamma L}_1(\kappa)]$ (Proposition 5.10), leaving variable-stepsize tightness on $(1, \overline{\gamma L}_1(\kappa)]^N$ open via **Conjecture 1** (asserting 2D attainment). In our prior baseline (`research/pep_breakthrough/rotaru_conj1_resolution/`), we disproved Conjecture 1's $d = 2$ assertion for every $\kappa < 0$ and every $N \ge 5$ (and $N \ge 3$ for $\kappa > \kappa_3 \approx -2.052472835$), proved boundary alternating tightness in dimension $d = \lfloor N/2 \rfloor + 2$, and gave a single strictly interior rank-3 witness at $\kappa = -1, N = 3$, explicitly leaving **general all-$N$, all-$\kappa < 0$ strictly interior variable-stepsize schedules**, **exact minimum-dimension bounds $d_{\min}(N, \kappa, h)$**, and **mixed short/long schedules across $(0, \overline{\gamma L}_1(\kappa)]^N$** open.

---

## Executive Summary of Main Results

We establish the all-$N$ interior tightness, minimum-dimension bounds, and mixed-schedule tightness/obstruction structure of Theorem 2.5 across its variable-stepsize domain $(0, \overline{\gamma L}_1(\kappa)]^N$ for every $N \ge 1$ and every $\kappa = \mu/L \in (-\infty, 0)$:

1. **Theorem 1 (Complete All-$N$, All-$\kappa < 0$, All-Schedule Tightness on $[1, \overline{\gamma L}_1(\kappa)]^N$):**
   For **every** $N \ge 1$, **every** $\kappa \in (-\infty, 0)$, and **every** variable-stepsize schedule $h = (h_0, \dots, h_{N-1}) \in [1, \overline{\gamma L}_1(\kappa)]^N$—including **every strictly interior schedule** $h \in (1, \overline{\gamma L}_1(\kappa))^N$ (non-alternating, monotone, oscillatory, or arbitrary)—Theorem 2.5 is **100% exact (tight)** in both the $f(x_0) - f(x_N)$ and global-minimum $f(x_0) - f_*$ forms.
   We construct an explicit closed-form rational **Backward-Tight Exact 2-Markov Gram matrix** $M^{\mathrm{2M}}(h, \kappa) \in \mathbb{Q}(\kappa, h_0, \dots, h_{N-1})^{(N+1)\times(N+1)}$ (with pentadiagonal inverse) whose `LDL^T` innovation pivots $d_t$ are strictly positive in closed form, on which **all $\binom{N+1}{2}$ backward interpolation slacks vanish identically** ($I_{j, i} \equiv 0$ for every $j > i$), **all $\binom{N+1}{2}$ forward interpolation slacks satisfy $I_{i, j} \ge 0$** (strictly $> 0$ for $j - i \ge 2$, proved via an unconditional 2-step strong induction certified by an exact all-positive-monomial multivariate polynomial certificate), and appending the explicit stationary point $(x_*, g_*, f_*) = (x_N - g_N, 0, 0)$ satisfies all $2(N+1)$ minimizer interpolation inequalities (invoking Source Lemma 5.5 for global $f_* = 0$ attainment).

2. **Theorem 2 (Minimum-Dimension Characterization & Bounds $d_{\min}(N, \kappa, h)$ on $(1, \overline{\gamma L}_1(\kappa)]^N$):**
   Let $d_{\min}(N, \kappa, h)$ denote the minimum Euclidean dimension $d \ge 1$ in which a positive-gap worst-case function $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$ attains Theorem 2.5 at equality. For every $\kappa \in (-\infty, 0)$:
   - **($N = 1$):** $d_{\min}(1, \kappa, h) = 2$ for every strictly interior $h \in (1, \overline{\gamma L}_1(\kappa))$, and **$d_{\min}(1, \kappa, \overline{\gamma L}_1(\kappa)) = 1$** at the upper endpoint $h = \overline{\gamma L}_1(\kappa)$ (attained by the 1D quadratic of Rotaru et al., Proposition 5.2, where $p_0 = 0$ no longer forces $\|g_0\| = \|g_1\|$).
   - **($N = 2$):** $d_{\min}(2, \kappa, h) = 2$ for **every** $h \in (1, \overline{\gamma L}_1(\kappa)]^2$ (Conjecture 1 holds unconditionally for $N \le 2$; thus $N = 3$ is the sharpest possible horizon where $d = 2$ breaks down).
   - **($N \ge 3$ Universal Corner-Shift Rank Reduction):** Raising the single corner entry $M_{0, N}$ of $M^{\mathrm{2M}}$ to its upper PSD boundary $v_{\mathrm{hi}}^{(N)} = M_{0, N}^{\mathrm{2M}} + \sqrt{r_1 d_N}$ preserves all $(N+2)(N+1)$ iterate and minimizer interpolation inequalities and yields **exact rank $N$**, proving $d_{\min}(N, \kappa, h) \le N$ universally for every $N \ge 3$, $\kappa < 0$, and $h \in [1, \overline{\gamma L}_1(\kappa)]^N$ (certified over all $\kappa < 0$ by 7 exact all-positive-monomial certificates split at $u = 12$).
   - **($N = 3$ Range & Established Regions):** $d_{\min}(3, \kappa, h) \in \{2, 3\}$ for **every** $\kappa < 0$ and **every** $h \in (1, \overline{\gamma L}_1(\kappa)]^3$, attaining $d_{\min} = 2$ on constant schedules (Proposition 5.10) and $d_{\min} = 3$ on every 2D-impossible schedule (including an open neighborhood of strictly interior alternating schedules for every $\kappa > \kappa_3 \approx -2.052472835$).
   - **($N \ge 4$):** $2 \le d_{\min}(N, \kappa, h) \le N$ universally (with $d_{\min} \ge 3$ on strictly interior alternating schedules for all $\kappa < 0$ and $N \ge 5$, and $d_{\min} \le \lfloor N/2 \rfloor + 2$ on the boundary alternating family). Whether $d_{\min}(N, \kappa, h) \le 3$ holds universally for all $N \ge 4$ remains an open dimension-reduction question.

3. **Theorem 3 (Mixed-Schedule Tightness & Infinite-Dimensional Obstruction on $(0, \overline{\gamma L}_1(\kappa)]^N$):**
   Theorem 2.5 is stated across $(0, \overline{\gamma L}_1(\kappa)]^N$ without requiring all steps to lie on the same side of $1$. We establish an order-dependent tightness/obstruction phenomenon:
   - **(Short-then-Long Tightness):** Every schedule in $(0, 1]^m \times (1, \overline{\gamma L}_1(\kappa)]^{N-m}$ ($0 \le m \le N$) is **100% tight** for all $N \ge 1$ and $\kappa < 0$ in dimension $d \le \max(1, N - m + 1)$ (and $d \le \max(1, N - m)$ when $N - m \ge 3$), achieved by setting $g_0 = \dots = g_m$ followed by the Exact 2-Markov chain on $(g_m, \dots, g_N)$.
   - **(Long-then-Short Infinite-Dimensional Obstruction):** For every $\kappa < 0$ and every schedule containing an adjacent long-then-short pair $h_i \in (1, \overline{\gamma L}_1(\kappa))$ followed by $h_{i+1} \in (0, 1)$ with
     $$h_{i+1} < h_{\mathrm{crit}}(h_i, \kappa) := \frac{h_i(h_i - 1)(2 - \kappa h_i)}{2 - h_i - \kappa h_i},$$
     **Theorem 2.5 is STRICTLY NOT TIGHT in ANY dimension $d \in [1, \infty]$ (not even as an infimum in infinite-dimensional Hilbert space)**; by contrast, selected long-then-short pairs above $h_{\mathrm{crit}}$ remain tight (e.g., $\kappa = -1, h = (\frac{6}{5}, \frac{1}{2})$ is tight in $\mathbb{R}^2$). At $\kappa = -1, N = 2, h = (\frac{3}{2}, \frac{1}{2})$, we exhibit an explicit zero-float rational PEP dual certificate (with $\lambda_{2,0} = \frac{9}{250} > 0$ and exact rank-2 `LDL^T` PSD slack matrix) strictly improving Theorem 2.5's rate constant from $\frac{35}{32}$ to $\frac{405841}{370000}$ (a strict gain of $+\frac{2307}{740000}$ on $(f_0 - f_2)/U^2$).

---

## 1. Setup, Convexified Interpolation Identity, and Rational Bijection

By rescaling $f \mapsto f/L$ and translating $x_N = 0$, we set $L = 1$ and $\mu = \kappa < 0$ without loss of generality. Write $h_i := \gamma_i L$, $g_i := \nabla f(x_i)$, $f_i := f(x_i)$, and $x_i = \sum_{m=i}^{N-1} h_m g_m$ (so $x_{i+1} - x_i = -h_i g_i$). By Theorem 3.2 and Remark 5.11 of Rotaru, Glineur, and Patrinos (`arXiv:2406.17506v2`, extending the interpolation method of Taylor–Hendrickx–Glineur, 2017, to hypoconvex functions $\mu < 0$), a finite set $\{(x_i, g_i, f_i)\}_{i=0}^N$ with $g_i \in \mathbb{R}^d$ is $\mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$-interpolable if and only if for all $i \ne j$,
$$I_{i, j} := f_i - f_j - \langle g_j, x_i - x_j \rangle - \frac{1}{2(1-\kappa)}\Bigl(\|g_i - g_j\|^2 + \kappa\|x_i - x_j\|^2 - 2\kappa\langle g_i - g_j, x_i - x_j\rangle\Bigr) \ge 0.$$

Introducing the **convexified variables** $y_i := g_i - \kappa x_i$ and $\tilde{f}_i := f_i - \frac{\kappa}{2}\|x_i\|^2$ (corresponding to $\tilde{f}(x) := f(x) - \frac{\kappa}{2}\|x\|^2 \in \mathcal{F}_{0, 1-\kappa}$), direct algebraic expansion gives the exact identity
$$I_{i, j} \equiv \tilde{f}_i - \tilde{f}_j - \langle y_j, x_i - x_j\rangle - \frac{1}{2(1-\kappa)}\|y_i - y_j\|^2 \qquad (\forall\, i, j). \tag{1}$$
For every step $t \in \{0, \dots, N-1\}$, define the **primal-dual step vectors**
$$w_t := y_{t+1} - y_t = g_{t+1} - (1 - \kappa h_t) g_t, \qquad z_t := g_{t+1} - (1 - h_t) g_t. \tag{2}$$
Observe the exact identity connecting them to the gradient step $x_t - x_{t+1} = h_t g_t$:
$$z_t - w_t = (1 - \kappa) h_t g_t = (1 - \kappa)(x_t - x_{t+1}). \tag{3}$$

### Lemma 1 (Exact Rational Bijection & Single-Step Dual Identities)
1. **Rationalization of $\kappa \in (-\infty, 0)$:** The map $u \in (0, \infty) \mapsto \kappa(u) := -\frac{4u + 3}{4u(u + 1)}$ is a strictly increasing bijection from $(0, \infty)$ onto $(-\infty, 0)$ satisfying
   $$\sqrt{1 - \kappa(u) + \kappa(u)^2} = \frac{4u^2 + 6u + 3}{4u(u + 1)}, \qquad \overline{\gamma L}_1(\kappa(u)) = \frac{6(u + 1)}{4u + 3}.$$
2. **Long-Step Necessary Conditions (Lemma 4.3 & Proposition 5.9 of `arXiv:2406.17506v2`):** For $h_t \in [1, \overline{\gamma L}_1(\kappa)]$, define
   $$c_t := \frac{1 + (1 - h_t)(1 - \kappa h_t)}{2 - h_t - \kappa h_t} \in (-1, 1), \qquad \Delta_t := \frac{h_t(1 + c_t)}{2} = \frac{h_t(2 - h_t)(2 - \kappa h_t)}{2(2 - h_t - \kappa h_t)} = \frac{1}{2}\phi(h_t, \kappa).$$
   With $\alpha_t = \frac{1 - \kappa h_t}{2 - h_t - \kappa h_t}$, $\beta_t = \frac{h_t - 1}{2 - h_t - \kappa h_t}$, $p_t = \frac{h_t(3 - 2(1+\kappa)h_t + \kappa h_t^2)}{2(2 - h_t - \kappa h_t)}$, $q_t = \frac{h_t}{2(2 - h_t - \kappa h_t)}$, we have identically
   $$\alpha_t I_{t, t+1} + \beta_t I_{t+1, t} \equiv (f_t - f_{t+1}) - p_t \|g_t\|^2 - q_t \|g_{t+1}\|^2.$$
   Whenever $h_t \in (1, \overline{\gamma L}_1(\kappa))$ strictly, $\alpha_t, \beta_t, p_t, q_t > 0$ strictly. At unit scale $\|g_t\|^2 = \|g_{t+1}\|^2 = 1$, $I_{t, t+1} = I_{t+1, t} = 0$ holds if and only if $\langle g_t, g_{t+1}\rangle = c_t$ and $f_t - f_{t+1} = \Delta_t$.
3. **Short-Step Exact Dual Identity (Lemma 4.2 of `arXiv:2406.17506v2`):** For $h_t \in (0, 1]$, we have identically
   $$(f_t - f_{t+1}) - I_{t, t+1} \equiv \frac{h_t(1 - 2\kappa + \kappa h_t)}{2(1-\kappa)}\|g_t\|^2 + \frac{h_t}{2(1-\kappa)}\|g_{t+1}\|^2 + \frac{1 - h_t}{2(1-\kappa)}\|g_t - g_{t+1}\|^2.$$
   For $h_t \in (0, 1)$ strictly, all three coefficients are strictly positive; hence equality at unit scale forces $\|g_t\|^2 = \|g_{t+1}\|^2 = 1$, $g_{t+1} = g_t$, and $f_t - f_{t+1} = \frac{1}{2}\phi(h_t, \kappa) = \frac{h_t(2 - 2\kappa + \kappa h_t)}{2(1-\kappa)}$.
4. **Global Minimum Augmentation (Lemma 5.5 of `arXiv:2406.17506v2`):** Whenever $\{(x_i, g_i, f_i)\}_{i=0}^N$ is $\mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$-interpolable with $\|g_i\|^2 = 1$, $f_N = \frac{1}{2}$, and $f_i \ge \frac{1}{2}$ for all $i$, appending $(x_*, g_*, f_*) := (x_N - g_N, 0, 0) \in \mathrm{span}\{g_0, \dots, g_N\}$ preserves dimension $d$ and satisfies the exact algebraic identities
   $$I_{*, i} \equiv I_{N, i} \ge 0, \qquad I_{i, *} = \left(f_i - \frac{1}{2}\|g_i\|^2\right) + \frac{|\kappa|}{2(1-\kappa)}\|x_i - x_* - g_i\|^2 \ge 0 \qquad (\forall\, 0 \le i \le N).$$
   By Lemma 5.5 of `arXiv:2406.17506v2`, an interpolating function $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$ with global minimum $f_* = 0$ exists. $\square$

---

## 2. Theorem 1: Complete All-$N$, All-$\kappa < 0$, All-Schedule Tightness on $[1, \overline{\gamma L}_1(\kappa)]^N$

**Theorem 1.** *Let $N \ge 1$, $\kappa = \mu/L \in (-\infty, 0)$, and let $h = (h_0, \dots, h_{N-1}) \in [1, \overline{\gamma L}_1(\kappa)]^N$ be ANY variable-stepsize schedule (in particular, any strictly interior schedule $h \in (1, \overline{\gamma L}_1(\kappa))^N$). Define the positive scaling function*
$$\sigma(h) := \frac{h(2 - h)}{2 - h - \kappa h} > 0,$$
*and for $t = 1, \dots, N - 1$ define the rational transfer ratios and innovation pivots*
$$\lambda_t := \frac{\sigma(h_t)}{\sigma(h_{t-1})(1 - \kappa h_{t-1})} > 0, \qquad P_+(a, b, \kappa) := (2 - b)\,a\bigl(3 - 2(1+\kappa)a + \kappa a^2\bigr) + b(2 - a)(1 - \kappa a)^2 > 0,$$
$$d_{t+1} := \frac{|\kappa|(1 - \kappa)\, h_t^2 (2 - h_t)\, P_+(h_{t-1}, h_t, \kappa)}{(2 - h_{t-1})(1 - \kappa h_{t-1})^2 (2 - h_t - \kappa h_t)^2} > 0.$$
*Construct vectors $g_0, g_1, \dots, g_N \in \mathbb{R}^{N+1}$ recursively from an orthonormal basis $\{e_0, \dots, e_N\}$ by*
$$g_0 := e_0, \qquad g_1 := c_0 e_0 + \sqrt{1 - c_0^2}\, e_1, \qquad z_t := g_{t+1} - (1 - h_t) g_t = \lambda_t z_{t-1} + \sqrt{d_{t+1}}\, e_{t+1} \quad (t = 1, \dots, N-1), \tag{4}$$
*with Gram matrix $M^{\mathrm{2M}}_{i, j} := \langle g_i, g_j\rangle \in \mathbb{Q}(\kappa, h_0, \dots, h_{N-1})$, iterates $x_i = \sum_{m=i}^{N-1} h_m g_m$, and values $f_N = \frac{1}{2}$, $f_i = \frac{1}{2} + \sum_{m=i}^{N-1} \Delta_m$. Then:*
1. *(Exact Closed-Form `LDL^T` Positive Definiteness)* $\|g_i\|^2 = 1$ for all $0 \le i \le N$, $\langle g_i, g_{i+1}\rangle = c_i$ for all $0 \le i \le N-1$, and $M^{\mathrm{2M}}$ has the exact unit-lower-triangular `LDL^T` factorization with strictly positive diagonal pivots $\bigl(1,\, 1 - c_0^2,\, d_2,\, \dots,\, d_N\bigr)$, hence $M^{\mathrm{2M}} \succ 0$. Equivalently, $M^{\mathrm{2M}}$ is the unique maximum-determinant (pentadiagonal-inverse / 2-Markov) completion with $M^{\mathrm{2M}}_{i, i+2} = w_{\mathrm{lo}}(h_i, h_{i+1}, \kappa)$.
2. *(All Backward Slacks Vanish Identically)* $I_{j, i} \equiv 0$ for **every** $0 \le i < j \le N$.
3. *(All Forward Slacks Are Nonnegative)* $I_{i, i+1} \equiv 0$ for all $i < N$, and $I_{i, j} > 0$ strictly for **every** $0 \le i, \; j \ge i + 2$.
4. *(Global Attainment)* Appending $(x_*, g_*, f_*) = (x_N - g_N, 0, 0)$ yields $I_{*, i} \equiv 0$ and $I_{i, *} \ge 0$ for all $0 \le i \le N$. Hence by Lemma 5.5 of `arXiv:2406.17506v2`, there exists $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^{N+1})$ with global minimum $f_* = 0$ attaining Theorem 2.5 at exact equality in both its $f_0 - f_N$ and $f_0 - f_*$ forms.

*Proof.*

### Step 1: Exact Consistency, Rationality, and Strict Positive Definiteness of (4)
First, note that for every $a, b \in [1, \overline{\gamma L}_1(\kappa)] \subset [1, 2)$ and $\kappa < 0$:
- $3 - 2(1+\kappa)a + \kappa a^2 \ge 0$ (since its unique root in $(1, 2)$ is $\overline{\gamma L}_1(\kappa)$),
- $2 - a > 0$, $2 - b > 0$, $1 - \kappa a > 1$, $2 - b - \kappa b > 0$, $|\kappa| > 0$, $1 - \kappa > 1$.

Hence $P_+(a, b, \kappa) > 0$ strictly (the first term is $\ge 0$ and the second term $b(2-a)(1-\kappa a)^2 > 0$), so $d_{t+1} > 0$ strictly for every $t = 1, \dots, N-1$. Also $1 - c_0^2 = \frac{|\kappa| h_0^2(2 - h_0)(2 - \kappa h_0)}{(2 - h_0 - \kappa h_0)^2} > 0$.

Next, let $w_{\mathrm{lo}}(h_{t-1}, h_t, \kappa) := c_{t-1} c_t + \frac{h_{t-1} h_t \kappa (h_{t-1} - 1)(h_t - 2)(\kappa h_{t-1} - 2)}{(\kappa h_{t-1} - 1)(\kappa h_{t-1} + h_{t-1} - 2)(\kappa h_t + h_t - 2)}$, and let $(b_{t+1}, a_{t+1})$ solve the $2 \times 2$ normal equations
$$\begin{pmatrix} 1 & c_{t-1} \\ c_{t-1} & 1 \end{pmatrix} \begin{pmatrix} b_{t+1} \\ a_{t+1} \end{pmatrix} = \begin{pmatrix} w_{\mathrm{lo}}(h_{t-1}, h_t, \kappa) \\ c_t \end{pmatrix}.$$
Direct rational algebra (verified identically in `verify.py`) yields the exact identities
$$b_{t+1} \equiv (h_{t-1} - 1)\bigl(a_{t+1} - (1 - h_t)\bigr), \qquad a_{t+1} - (1 - h_t) \equiv \frac{\sigma(h_t)}{\sigma(h_{t-1})(1 - \kappa h_{t-1})} = \lambda_t, \qquad 1 - b_{t+1} w_{\mathrm{lo}} - a_{t+1} c_t \equiv d_{t+1}. \tag{5}$$
Therefore (4) is algebraically identical to the 2-step linear-plus-innovation recurrence
$$g_{t+1} = b_{t+1} g_{t-1} + a_{t+1} g_t + \sqrt{d_{t+1}}\, e_{t+1}, \qquad e_{t+1} \perp \mathrm{span}\{g_0, \dots, g_t\}. \tag{6}$$
By induction on $t$: taking inner products of (6) with $g_{t-1}$, $g_t$, and $g_{t+1}$ gives $\langle g_{t-1}, g_{t+1}\rangle = w_{\mathrm{lo}}(h_{t-1}, h_t, \kappa)$, $\langle g_t, g_{t+1}\rangle = c_t$, and $\|g_{t+1}\|^2 = b_{t+1} w_{\mathrm{lo}} + a_{t+1} c_t + d_{t+1} = 1$. Since $e_{t+1} \perp \mathrm{span}\{g_0, \dots, g_t\}$, every entry $M^{\mathrm{2M}}_{j, t+1} = b_{t+1} M^{\mathrm{2M}}_{j, t-1} + a_{t+1} M^{\mathrm{2M}}_{j, t}$ ($j \le t - 2$) is rational in $(\kappa, h_0, \dots, h_{N-1})$, and the vectors $\{g_0, \dots, g_N\}$ are obtained from $\{e_0, \dots, e_N\}$ by a lower-triangular basis matrix whose diagonal entries are $\bigl(1, \sqrt{1 - c_0^2}, \sqrt{d_2}, \dots, \sqrt{d_N}\bigr)$. Hence $M^{\mathrm{2M}} = L\,\mathrm{diag}(1, 1 - c_0^2, d_2, \dots, d_N)\,L^\top \succ 0$!

### Step 2: Telescoping Proof that $I_{j, i} \equiv 0$ for ALL $0 \le i < j \le N$
Using (1) and (2), for any $0 \le i < t < N$ we compute the exact 3-point difference:
$$I_{t+1, i} - I_{t, i} - I_{t+1, t} = \langle y_t - y_i,\; x_{t+1} - x_t\rangle - \frac{1}{1-\kappa}\langle y_{t+1} - y_t,\; y_t - y_i\rangle = -\frac{1}{1-\kappa}\langle y_t - y_i,\; z_t\rangle,$$
where we used $(1-\kappa)(x_{t+1} - x_t) - (y_{t+1} - y_t) = -(1-\kappa)h_t g_t - w_t = -z_t$ by (3). Since $I_{t+1, t} = 0$ for all $t$ (by Lemma 1(2)) and $y_t - y_i = \sum_{s=i}^{t-1} w_s$, summing over $t = i + 1, \dots, j - 1$ gives the exact identity
$$I_{j, i} \equiv -\frac{1}{1 - \kappa} \sum_{t=i+1}^{j-1} \sum_{s=i}^{t-1} \langle w_s, z_t\rangle \qquad (\forall\, 0 \le i < j \le N). \tag{7}$$
Now check $\langle w_s, z_t \rangle$ for $0 \le s \le t \le N - 1$:
- For $s = t$: $\langle w_t, z_t\rangle = \langle g_{t+1} - (1 - \kappa h_t) g_t,\; g_{t+1} - (1 - h_t) g_t\rangle = 1 - (2 - h_t - \kappa h_t) c_t + (1 - h_t)(1 - \kappa h_t) \equiv 0$ identically!
- For $s < t$: by induction on $t$, since $z_t = \lambda_t z_{t-1} + \sqrt{d_{t+1}}\,e_{t+1}$ and $w_s \in \mathrm{span}\{g_0, \dots, g_t\} \perp e_{t+1}$, we have $\langle w_s, z_t\rangle = \lambda_t \langle w_s, z_{t-1}\rangle = 0$!

Hence $\langle w_s, z_t\rangle \equiv 0$ for **all** $0 \le s \le t \le N - 1$, and (7) gives **$I_{j, i} \equiv 0$ identically for all $0 \le i < j \le N$**.

### Step 3: Exact Telescoping & Unconditional 2-Step Induction for $I_{i, j} > 0$ ($j \ge i + 2$)
Adding (1) for $(i, j)$ and $(j, i)$ yields
$$I_{i, j} + I_{j, i} = \langle y_i - y_j,\; x_i - x_j\rangle - \frac{1}{1-\kappa}\|y_i - y_j\|^2 = \frac{1}{1-\kappa}\Bigl\langle y_i - y_j,\; (1-\kappa)(x_i - x_j) - (y_i - y_j)\Bigr\rangle.$$
By (2)–(3), $y_i - y_j = -\sum_{s=i}^{j-1} w_s$ and $(1-\kappa)(x_i - x_j) - (y_i - y_j) = \sum_{t=i}^{j-1}\bigl((z_t - w_t) + w_t\bigr) = \sum_{t=i}^{j-1} z_t$. Since $I_{j, i} \equiv 0$ and $\langle w_s, z_t\rangle \equiv 0$ for all $s \le t$, we obtain the exact representation
$$I_{i, j} = \frac{1}{1 - \kappa} \sum_{t=i}^{j-2} F_{t, j}, \qquad F_{t, j} := -\sum_{s=t+1}^{j-1} \langle w_s, z_t\rangle \qquad (\forall\, 0 \le i, \; j \ge i + 2). \tag{8}$$

Fix any $t \in \{0, \dots, N-2\}$ and set $G_{t, s} := \langle g_s, z_t\rangle$ for $s \ge t + 1$. Direct computation gives
$$\|z_t\|^2 = (1 - \kappa) h_t \sigma(h_t), \qquad G_{t, t+1} = 1 - (1 - h_t) c_t = \sigma(h_t)(1 - \kappa h_t) > 0.$$
Because $z_s = \lambda_s z_{s-1} + \sqrt{d_{s+1}}\,e_{s+1}$ with $e_{s+1} \perp z_t$, the telescoping product of $\lambda_m = \frac{\sigma(h_m)}{\sigma(h_{m-1})(1 - \kappa h_{m-1})}$ yields, for every $s \ge t + 1$,
$$\langle z_s, z_t\rangle = \left(\prod_{m=t+1}^s \lambda_m\right) \|z_t\|^2 = (1 - \kappa)\, h_t\, \sigma(h_s) \prod_{m=t}^{s-1} \frac{1}{1 - \kappa h_m} > 0. \tag{9}$$
From $g_{s+1} = z_s + (1 - h_s) g_s$, the scalars $G_{t, s}$ satisfy the exact 1-step linear recurrence
$$G_{t, s+1} = \langle z_s, z_t\rangle + (1 - h_s) G_{t, s} \qquad \Longleftrightarrow \qquad h_s G_{t, s} = \langle z_s, z_t\rangle + G_{t, s} - G_{t, s+1}. \tag{10}$$
Substituting $w_s = z_s - (1 - \kappa) h_s g_s$ (from (3)) and (10) into $-\langle w_s, z_t\rangle$ gives
$$-\langle w_s, z_t\rangle = (1 - \kappa) h_s G_{t, s} - \langle z_s, z_t\rangle = |\kappa|\langle z_s, z_t\rangle + (1 - \kappa)\bigl(G_{t, s} - G_{t, s+1}\bigr).$$
Summing from $s = t + 1$ to $j - 1$ telescopes immediately to
$$F_{t, j} = |\kappa|\sum_{s=t+1}^{j-1} \langle z_s, z_t\rangle + (1 - \kappa)\bigl(G_{t, t+1} - G_{t, j}\bigr). \tag{11}$$

**Claim:** $G_{t, s} \le G_{t, t+1}$ for **every** $s \ge t + 1$.
*Proof of Claim (Unconditional 2-Step Strong Induction).*
First observe two elementary inequalities valid for all $h_t, h_s \in [1, \overline{\gamma L}_1(\kappa)]$ and $\kappa < 0$:
$$G_{t, t+1} - \frac{h_t}{1 - \kappa h_t} = \frac{|\kappa| h_t^2\bigl(3 - 2(1+\kappa)h_t + \kappa h_t^2\bigr)}{(1 - \kappa h_t)(2 - h_t - \kappa h_t)} \ge 0, \tag{12}$$
and since $\frac{2 - h_s}{2 - h_s - \kappa h_s} = \frac{1}{1 + |\kappa| h_s/(2 - h_s)}$ is decreasing in $h_s \in [1, 2)$ and $\frac{1}{1 - \kappa h_m} \in (0, 1)$,
$$\frac{\langle z_s, z_t\rangle}{h_s} = (1 - \kappa)\frac{h_t}{1 - \kappa h_t}\cdot\frac{2 - h_s}{2 - h_s - \kappa h_s}\prod_{m=t+1}^{s-1}\frac{1}{1 - \kappa h_m} \le (1 - \kappa)\frac{h_t}{1 - \kappa h_t}\cdot\frac{1}{1 - \kappa} = \frac{h_t}{1 - \kappa h_t} \le G_{t, t+1}. \tag{13}$$
- **Base $s = t + 1$:** $G_{t, t+1} \le G_{t, t+1}$ holds trivially.
- **Base $s = t + 2$:** By (10) and (13), $G_{t, t+2} = \langle z_{t+1}, z_t\rangle + (1 - h_{t+1}) G_{t, t+1} \le h_{t+1} G_{t, t+1} + (1 - h_{t+1}) G_{t, t+1} = G_{t, t+1}$.
- **Inductive step ($s \ge t + 2$, assuming $G_{t, s-1} \le G_{t, t+1}$):** Apply (10) twice (with NO case split on the sign of $G_{t, s}$!):
  $$G_{t, s+1} = \langle z_s, z_t\rangle - (h_s - 1)\langle z_{s-1}, z_t\rangle + (h_s - 1)(h_{s-1} - 1)\, G_{t, s-1}.$$
  Because $h_s, h_{s-1} \in [1, 2)$, we have $(h_s - 1)(h_{s-1} - 1) \in [0, 1)$. Using the inductive hypothesis $G_{t, s-1} \le G_{t, t+1}$ and then (12) (since $1 - (h_s - 1)(h_{s-1} - 1) > 0$), set $P_{s-1} := \prod_{m=t+1}^{s-2}\frac{1}{1 - \kappa h_m} \in (0, 1]$ (empty product $= 1$ when $s = t + 2$):
  $$G_{t, t+1} - G_{t, s+1} \ge \bigl(1 - (h_s - 1)(h_{s-1} - 1)\bigr) G_{t, t+1} + (h_s - 1)\langle z_{s-1}, z_t\rangle - \langle z_s, z_t\rangle$$
  $$\ge \frac{h_t}{1 - \kappa h_t}\Bigl[(1 - P_{s-1})\bigl(1 - (h_s - 1)(h_{s-1} - 1)\bigr) + P_{s-1}\, E(h_{s-1}, h_s, \kappa)\Bigr],$$
  where
  $$E(a, b, \kappa) := \bigl(1 - (a - 1)(b - 1)\bigr) + (1 - \kappa)\left((b - 1)\sigma(a) - \frac{\sigma(b)}{1 - \kappa a}\right).$$
  Under the exact bijection $\kappa = \kappa(u) = -\frac{4u+3}{4u(u+1)}$ ($u > 0$) and the Möbius parameterizations $a = \frac{1 + x\,\overline{\gamma L}_1(\kappa(u))}{1 + x}$, $b = \frac{1 + y\,\overline{\gamma L}_1(\kappa(u))}{1 + y}$ ($x, y \ge 0$, covering $[1, \overline{\gamma L}_1(\kappa(u)))$ directly and reaching the upper endpoints $a = \overline{\gamma L}_1$ or $b = \overline{\gamma L}_1$ in the limit $x \to +\infty$ or $y \to +\infty$, where the leading-$x$/leading-$y$ polynomial faces are strictly positive), every single monomial coefficient of both numerator and denominator of $E(a, b, \kappa(u))$ in $\mathbb{Z}[u, x, y]$ is **strictly positive** (930 numerator and 980 denominator terms, verified identically in `verify.py`). Thus $E(a, b, \kappa) > 0$ for all $\kappa < 0$ and all $a, b \in [1, \overline{\gamma L}_1(\kappa)]$, giving $G_{t, t+1} - G_{t, s+1} > 0$ and completing the induction!

Combining (9), (11), and the Claim gives $F_{t, j} \ge |\kappa|\sum_{s=t+1}^{j-1}\langle z_s, z_t\rangle > 0$ strictly for every $t \le j - 2$, so by (8), $I_{i, j} > 0$ strictly for every $j \ge i + 2$. Part 4 follows immediately from Lemma 1(4) (with $I_{*, i} \equiv I_{N, i} \equiv 0$). $\square$

---

## 3. Theorem 2: Minimum-Dimension Characterization & Bounds $d_{\min}(N, \kappa, h)$

**Theorem 2.** *Let $N \ge 1$, $\kappa \in (-\infty, 0)$, and $h \in (1, \overline{\gamma L}_1(\kappa)]^N$. Let $d_{\min}(N, \kappa, h)$ be the smallest Euclidean dimension $d \ge 1$ in which there exists $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$ with strictly positive objective gap attaining Theorem 2.5 at equality (in either the $f_0 - f_N$ or $f_0 - f_*$ form). Then:*
1. *($N = 1$ and $N = 2$: Exact Minimum Dimension)* For **every** $\kappa < 0$:
   - At $N = 1$: $d_{\min}(1, \kappa, h) = 2$ for every strictly interior $h \in (1, \overline{\gamma L}_1(\kappa))$, whereas **$d_{\min}(1, \kappa, \overline{\gamma L}_1(\kappa)) = 1$** at the upper endpoint $h = \overline{\gamma L}_1(\kappa)$ (attained by the 1D quadratic of Rotaru et al., Proposition 5.2).
   - At $N = 2$: $d_{\min}(2, \kappa, h) = 2$ for **every** $h \in (1, \overline{\gamma L}_1(\kappa)]^2$.
2. *($N \ge 3$: Universal Corner-Shift Rank Reduction)* For **every** $N \ge 3$, **every** $\kappa < 0$, and **every** $h \in [1, \overline{\gamma L}_1(\kappa)]^N$,
   $$d_{\min}(N, \kappa, h) \le N.$$
   Specifically, modifying ONLY the single corner entry $(0, N)$ of $M^{\mathrm{2M}}$ from $M^{\mathrm{2M}}_{0, N}$ to its upper PSD boundary $v_{\mathrm{hi}}^{(N)} := M^{\mathrm{2M}}_{0, N} + \sqrt{r_1 d_N}$ yields an exact rank-$N$ PSD Gram matrix $M^{\mathrm{rk-}N} \succeq 0$ satisfying all $N(N+1)$ iterate and all $2(N+1)$ augmented minimizer interpolation inequalities.
3. *($N = 3$: Range & Established Regions)* For **every** $\kappa < 0$ and **every** $h \in (1, \overline{\gamma L}_1(\kappa)]^3$,
   $$d_{\min}(3, \kappa, h) \in \{2, 3\},$$
   with $d_{\min}(3, \kappa, h) = 2$ on constant schedules (Proposition 5.10) and $d_{\min}(3, \kappa, h) = 3$ on every 2D-impossible schedule (e.g., an open neighborhood of strictly interior alternating schedules for every $\kappa > \kappa_3 \approx -2.052472835$, including $\kappa = -1$).

*Proof.*

### Part 1 ($N \in \{1, 2\}$)
At $N = 1$: for strictly interior $h \in (1, \overline{\gamma L}_1(\kappa))$, Lemma 1(2) has $p_0 > 0$ and $q_0 > 0$, forcing $\|g_0\| = \|g_1\| = U > 0$ and $\langle g_0, g_1\rangle = c_0 U^2$ with $c_0 \in (-1, 1)$, so $g_0, g_1$ are non-collinear and $d_{\min}(1, \kappa, h) = 2$. At the upper endpoint $h = \overline{\gamma L}_1(\kappa)$, however, $p_0 = 0$, so the equality identity no longer forces $\|g_0\| = U$; indeed the 1D quadratic $f(x) = \frac{1}{2}(x - 1)^2 \in \mathcal{F}_{\kappa, 1}(\mathbb{R})$ (Rotaru et al., Proposition 5.2) with $x_0 = \frac{h}{h - 1}$ gives $x_1 = 0$, $g_0 = \frac{1}{h - 1}$, $g_1 = -1$ (so $\min(\|g_0\|, \|g_1\|) = 1$, $f_0 - f_1 = \frac{h(2-h)}{2(h-1)^2} = \frac{1}{2}\phi(\overline{\gamma L}_1, \kappa)$, and $f_0 - f_* = \frac{1}{2} + \frac{1}{2}\phi(\overline{\gamma L}_1, \kappa)$), proving $d_{\min}(1, \kappa, \overline{\gamma L}_1(\kappa)) = 1$ (e.g., at $\kappa = -\frac{7}{8}$, $\overline{\gamma L}_1 = \frac{12}{7}$, $x_0 = \frac{12}{5}$, giving $g_0 = \frac{7}{5}, g_1 = -1, f_0 - f_1 = \frac{12}{25}, f_0 - f_* = \frac{49}{50}$, checked in `verify.py`).

At $N = 2$ and ANY $h = (h_0, h_1) \in (1, \overline{\gamma L}_1(\kappa)]^2$, Lemma 1(2) still has $q_0 > 0$ and $q_1 > 0$ (even if $p_0 = 0$ or $p_1 = 0$), which forces $\|g_1\| = \|g_2\| = U > 0$ and $\langle g_1, g_2\rangle = c_1 U^2$ with $c_1 \in (-1, 1)$ (non-collinear vectors), so $d_{\min}(2, \kappa, h) \ge 2$ unconditionally! For the upper bound $d_{\min} \le 2$, set $w_{\mathrm{2D}} := c_0 c_1 + \sqrt{(1 - c_0^2)(1 - c_1^2)} \in (-1, 1]$, giving the exact rank-2 PSD Gram matrix $M$ with $M_{0, 2} = w_{\mathrm{2D}}$. From Theorem 1(1), the innovation pivot $d_2 = \frac{(1-c_0^2)(1-c_1^2) - (w_{\mathrm{lo}} - c_0 c_1)^2}{1 - c_0^2} > 0$ strictly, which immediately implies $w_{\mathrm{lo}} < w_{\mathrm{2D}} \le 1$. Since $I_{2, 0}(w)$ is affine in $w$ with positive slope $\frac{1 - \kappa h_0}{1 - \kappa} > 0$, we get $I_{2, 0}(w_{\mathrm{2D}}) > I_{2, 0}(w_{\mathrm{lo}}) = 0$. Since $I_{0, 2}(w)$ is affine in $w$ with nonpositive slope $-\frac{h_0 - 1}{1 - \kappa} \le 0$, we get $I_{0, 2}(w_{\mathrm{2D}}) \ge I_{0, 2}(1)$. Substituting $\kappa = \kappa(u)$ ($u > 0$) and $h_0 = \frac{1 + x\overline{\gamma L}_1}{1+x}$, $h_1 = \frac{1 + y\overline{\gamma L}_1}{1+y}$ ($x, y \ge 0$, with upper endpoints reached by $x, y \to +\infty$ on strictly positive leading faces) into $I_{0, 2}(1)$ produces numerator and denominator polynomials in $\mathbb{Z}[u, x, y]$ whose monomial coefficients all share the same strict sign (56,206 numerator and 57,024 denominator terms, verified identically in `verify.py`), proving $I_{0, 2}(1) > 0$. Lemma 1(4) gives global $f_* = 0$ attainment in $\mathbb{R}^2$.

### Part 2 (Universal $N \ge 3$ Corner-Shift Rank Reduction: $d_{\min} \le N$)
Let $N \ge 3$ and partition $M^{\mathrm{2M}} \succ 0$ with interior block $M_{\mathrm{mid}} := M^{\mathrm{2M}}_{[1..N-1,\, 1..N-1]} \succ 0$ and boundary vectors $u_{\mathrm{bd}} := M^{\mathrm{2M}}_{0, 1..N-1}$, $v_{\mathrm{bd}} := M^{\mathrm{2M}}_{N, 1..N-1}$. By Schur complements, the matrix $M(v)$ obtained by replacing ONLY $M^{\mathrm{2M}}_{0, N} = M^{\mathrm{2M}}_{N, 0}$ with $v \in \mathbb{R}$ is PSD if and only if
$$|v - v_c| \le \sqrt{r_1 r_2}, \qquad v_c := u_{\mathrm{bd}}^\top M_{\mathrm{mid}}^{-1} v_{\mathrm{bd}}, \qquad r_1 := 1 - u_{\mathrm{bd}}^\top M_{\mathrm{mid}}^{-1} u_{\mathrm{bd}} > 0, \qquad r_2 := 1 - v_{\mathrm{bd}}^\top M_{\mathrm{mid}}^{-1} v_{\mathrm{bd}} > 0,$$
with exact rank $N$ at the endpoints $v = v_c \pm \sqrt{r_1 r_2}$. Because $g_N$ depends only on $(g_{N-2}, g_{N-1})$ plus the orthogonal innovation $\sqrt{d_N}\,e_N$ in the 2-Markov chain (6), we have $v_c = M^{\mathrm{2M}}_{0, N}$ and $r_2 = d_N = d(h_{N-2}, h_{N-1}, \kappa)$ identically! Moreover, projecting $g_0$ onto $\mathrm{span}\{g_1, \dots, g_{N-1}\}$ has squared residual no larger than projecting onto $\mathrm{span}\{g_1\}$ alone, so $r_1 \le 1 - c_0^2$.

Set $v_{\mathrm{hi}}^{(N)} := M^{\mathrm{2M}}_{0, N} + \sqrt{r_1 d_N}$ and $M^{\mathrm{rk-}N} := M(v_{\mathrm{hi}}^{(N)}) \succeq 0$ (exact rank $N$). Because $x_i = \sum_{m=i}^{N-1} h_m g_m$ never involves $g_N$, the corner entry $M_{0, N}$ enters ONLY the two corner inequalities $I_{N, 0}$ and $I_{0, N}$ (and the minimizer identity $I_{*, 0} \equiv I_{N, 0}$), leaving every other iterate slack $I_{i, j}$ unchanged!
- For $I_{N, 0}$: $\frac{\partial I_{N, 0}}{\partial M_{0, N}} = +\frac{1 - \kappa h_0}{1 - \kappa} > 0$, so $I_{N, 0}(v_{\mathrm{hi}}^{(N)}) = \frac{1 - \kappa h_0}{1 - \kappa}\sqrt{r_1 d_N} > 0$ (hence $I_{*, 0} = I_{N, 0} > 0$ as well).
- For $I_{0, N}$: $\frac{\partial I_{0, N}}{\partial M_{0, N}} = -\frac{h_0 - 1}{1 - \kappa} \le 0$. From (8), since $N \ge 3$ ($0 < N - 2$),
  $$I_{0, N}(M^{\mathrm{2M}}) = \sum_{t=0}^{N-2} \frac{F_{t, N}}{1 - \kappa} \ge \frac{F_{N-2, N}}{1 - \kappa} + \frac{F_{0, N}}{1 - \kappa} \ge I_{N-2, N}(M^{\mathrm{2M}}) + \frac{|\kappa|}{1 - \kappa}\langle z_1, z_0\rangle,$$
  using $G_{0, 1} - G_{0, N} \ge 0$ and $\langle z_s, z_0\rangle > 0$ in (11). Thus $I_{0, N}(v_{\mathrm{hi}}^{(N)}) > 0$ is guaranteed whenever
  $$I_{N-2, N}(M^{\mathrm{2M}}) + \frac{|\kappa|\, h_0\, \sigma(h_1)}{1 - \kappa h_0} > \frac{h_0 - 1}{1 - \kappa}\sqrt{(1 - c_0^2)\, d_N}. \tag{14}$$
Setting $(a, b) := (h_{N-2}, h_{N-1})$, exact cancellation of $\frac{|\kappa|}{1 - \kappa}$ gives the two separated rational functions
$$\frac{I_{N-2, N}(M^{\mathrm{2M}})^2}{d(a, b, \kappa)} = \frac{|\kappa|}{1 - \kappa}\, L_{\mathrm{red}}(a, b, \kappa), \qquad \left(\frac{h_0 - 1}{1 - \kappa}\right)^2 (1 - c_0^2) = \frac{|\kappa|}{1 - \kappa}\, R_{\mathrm{red}}(h_0, \kappa),$$
where
$$L_{\mathrm{red}}(a, b, \kappa) := \frac{a^2(2 - a)\, P_+(a, b, \kappa)}{(2 - b)(2 - a - \kappa a)^2}, \qquad R_{\mathrm{red}}(h_0, \kappa) := \frac{h_0^2(h_0 - 1)^2(2 - h_0)(2 - \kappa h_0)}{(1 - \kappa)(2 - h_0 - \kappa h_0)^2}.$$
We verify (14) across ALL $u > 0$ ($\kappa = \kappa(u) \in (-\infty, 0)$) via two regimes split at $u = 12$, certified by 7 exact all-positive-monomial multivariate polynomial certificates in `verify.py`:
- **Regime 1 ($u \in (0, 12]$, i.e. $u = \frac{12}{1 + v}$ with $v \ge 0$):** With separator $M_{12}(u) := \frac{63 + u}{36}\left(\frac{u}{u+1}\right)^2$,
  $$L_{\mathrm{red}}(a, b, \kappa(u)) > M_{12}(u) > R_{\mathrm{red}}(h_0, \kappa(u)),$$
  so the single term $I_{N-2, N}(M^{\mathrm{2M}})$ alone strictly exceeds $\frac{h_0 - 1}{1 - \kappa}\sqrt{(1 - c_0^2)\, d_N}$.
- **Regime 2 ($u \ge 12$, i.e. $u = 12 + v$ with $v \ge 0$):** Exact all-positive-monomial certificates prove:
  $$L_{\mathrm{red}}(a, b, \kappa(u)) > \left(\frac{13}{10}\right)^2, \quad R_{\mathrm{red}}(h_0, \kappa(u)) < \left(\frac{3}{2}\right)^2, \quad d(a, b, \kappa(u)) < 9|\kappa(u)|, \quad \sigma(h_1) > \frac{4}{5}, \quad 1 - \kappa(u) h_0 < \frac{6}{5}.$$
  Dividing (14) by $\sqrt{d_N}$ and using $h_0 \ge 1$ and $\sqrt{|\kappa|} > \sqrt{|\kappa|/(1-\kappa)}$ yields
  $$\frac{I_{N-2, N}(M^{\mathrm{2M}})}{\sqrt{d_N}} + \frac{|\kappa|\, h_0\, \sigma(h_1)}{(1 - \kappa h_0)\sqrt{d_N}} > \frac{13}{10}\sqrt{\frac{|\kappa|}{1-\kappa}} + \frac{4/5}{(6/5)\cdot 3}\sqrt{|\kappa|} > \left(\frac{13}{10} + \frac{2}{9}\right)\sqrt{\frac{|\kappa|}{1-\kappa}} = \frac{137}{90}\sqrt{\frac{|\kappa|}{1-\kappa}} > \frac{3}{2}\sqrt{\frac{|\kappa|}{1-\kappa}} > \frac{h_0 - 1}{1-\kappa}\sqrt{1 - c_0^2}.$$

Thus $I_{0, N}(v_{\mathrm{hi}}^{(N)}) > 0$ for all $N \ge 3$, all $\kappa < 0$, and all $h \in [1, \overline{\gamma L}_1(\kappa)]^N$. Lemma 1(4) preserves exact rank $N$ and guarantees global minimum attainment $f_* = 0$ in $\mathbb{R}^N$. Part 3 follows immediately by combining Part 2 at $N = 3$ with Proposition 5.10 and the $N = 3$ 2D-impossibility theorem from `rotaru_conj1_resolution`. $\square$

---

## 4. Theorem 3: Mixed-Schedule Tightness & Infinite-Dimensional Obstruction on $(0, \overline{\gamma L}_1(\kappa)]^N$

**Theorem 3.** *Consider the full variable-stepsize domain $(0, \overline{\gamma L}_1(\kappa)]^N$ of Theorem 2.5 for $\kappa \in (-\infty, 0)$:*
1. *(All Short-then-Long Schedules Are 100% Tight)* For every $N \ge 1$, every $m \in \{0, \dots, N\}$, and every schedule $h = (h_0, \dots, h_{m-1}, h_m, \dots, h_{N-1}) \in (0, 1]^m \times (1, \overline{\gamma L}_1(\kappa)]^{N-m}$, Theorem 2.5 is **100% exact (tight)** in both the $f_0 - f_N$ and $f_0 - f_*$ forms in dimension $d \le \max(1, N - m + 1)$ (and $d \le \max(1, N - m)$ when $N - m \ge 3$).
2. *(Sufficient Long-then-Short Infinite-Dimensional Obstruction)* For every $\kappa < 0$ and every schedule $h \in (0, \overline{\gamma L}_1(\kappa)]^N$ containing an adjacent long-then-short pair $h_i \in (1, \overline{\gamma L}_1(\kappa))$, $h_{i+1} \in (0, 1)$ satisfying
   $$h_{i+1} < h_{\mathrm{crit}}(h_i, \kappa) := \frac{h_i(h_i - 1)(2 - \kappa h_i)}{2 - h_i - \kappa h_i}, \tag{15}$$
   **Theorem 2.5 is strictly non-tight in ANY finite- or infinite-dimensional Hilbert space $\mathcal{H}$**: there exists $\delta = \delta(h, \kappa) > 0$ such that every $f \in \mathcal{F}_{\kappa, 1}(\mathcal{H})$ satisfies $f_0 - f_N \ge \left(\frac{1}{2}\sum_{r=0}^{N-1}\phi(h_r, \kappa) + \delta\right)\min_{0 \le r \le N}\|g_r\|^2$ (and likewise with $+\frac{1}{2}$ for $f_0 - f_*$). By contrast, long-then-short transitions with $h_{i+1} \ge h_{\mathrm{crit}}(h_i, \kappa)$ can remain tight (e.g., at $\kappa = -1, h = (\frac{6}{5}, \frac{1}{2})$, $h_1 = \frac{1}{2} > h_{\mathrm{crit}}(\frac{6}{5}, -1) = \frac{48}{125}$ and Theorem 2.5 is tight in $\mathbb{R}^2$, verified in `verify.py`). Moreover, at $\kappa = -1, N = 2, h = (\frac{3}{2}, \frac{1}{2})$, the exact rational PEP dual certificate with $(\lambda_{0,1}, \lambda_{1,0}, \lambda_{1,2}, \lambda_{2,0}) = (\frac{613}{500}, \frac{19}{100}, \frac{259}{250}, \frac{9}{250})$ proves the sharper rate
   $$\frac{1}{2L}\min_{0 \le i \le 2}\|\nabla f(x_i)\|^2 \le \frac{f(x_0) - f(x_2)}{\frac{405841}{185000}}, \qquad \frac{1}{2L}\min_{0 \le i \le 2}\|\nabla f(x_i)\|^2 \le \frac{f(x_0) - f_*}{1 + \frac{405841}{185000}},$$
   which strictly improves Theorem 2.5's denominators $\frac{35}{16}$ and $1 + \frac{35}{16}$ whenever $f(x_0) - f(x_2) > 0$ (respectively $f(x_0) - f_* > 0$).

*Proof.*

### Part 1 (Short-then-Long Tightness)
If $m = N$ (all short), Proposition 5.7 gives $d = 1$ tightness. If $m = 0$ (all long), Theorem 1 (and Theorem 2(2)) apply directly. For $1 \le m \le N - 1$, construct $(g_m, g_{m+1}, \dots, g_N)$ via the Exact 2-Markov construction of Theorem 1 (or the rank-$(N-m)$ corner-shifted matrix $M^{\mathrm{rk-}(N-m)}$ when $N - m \ge 3$) for the long suffix $(h_m, \dots, h_{N-1})$, and set $g_0 = g_1 = \dots = g_m$ with $f_N = \frac{1}{2}$ and $f_i - f_{i+1} = \frac{1}{2}\phi(h_i, \kappa)$.
- **Long-long pairs ($m \le i, j \le N$):** Already proved $\ge 0$ by Theorem 1 (and Theorem 2(2)).
- **Short-short pairs ($0 \le i, j \le m$):** For $0 \le i < j \le m$, $g_i = g_j = g_m$, $x_i - x_j = H_{ij} g_m$ with $H_{ij} := \sum_{r=i}^{j-1} h_r$, $S_{2, ij} := \sum_{r=i}^{j-1} h_r^2 \le H_{ij}^2$, and $f_i - f_j = H_{ij} + \frac{\kappa}{2(1-\kappa)} S_{2, ij}$, yielding $I_{i, j} = \frac{|\kappa|}{2(1-\kappa)}(H_{ij}^2 - S_{2, ij}) \ge 0$ and $I_{j, i} = \frac{|\kappa|}{2(1-\kappa)}(H_{ij}^2 + S_{2, ij}) > 0$.
- **Cross pairs ($0 \le i < m < j \le N$):** Let $H := \sum_{r=i}^{m-1} h_r > 0$, $S_2 := \sum_{r=i}^{m-1} h_r^2 \le H^2$, and $D := x_m - x_j = \sum_{t=m}^{j-1} h_t g_t$. Since $x_i - x_j = H g_m + D$ and $g_i = g_m$, exact expansion (verified in `verify.py`) yields
  $$I_{j, i} - I_{j, m} = \frac{|\kappa|}{2(1-\kappa)}\Bigl(H^2 + S_2 + 2H\bigl(\langle g_m, D\rangle + \langle g_m, g_j\rangle - 1\bigr)\Bigr), \tag{16}$$
  $$I_{i, j} - I_{m, j} = \frac{1}{2(1-\kappa)}\Bigl(2H(1 - \langle g_m, g_j\rangle) + |\kappa|\bigl(H^2 - S_2 + 2H\langle g_m, D\rangle\bigr)\Bigr). \tag{17}$$
  Now telescope $h_t g_t = z_t - (g_{t+1} - g_t)$ over $t = m, \dots, j - 1$:
  $$D = \sum_{t=m}^{j-1} z_t - (g_j - g_m) \qquad \Longrightarrow \qquad \langle g_m, D\rangle + \langle g_m, g_j\rangle - 1 = \sum_{t=m}^{j-1} \langle g_m, z_t\rangle.$$
  In the 2-Markov chain, $\langle g_m, z_m\rangle = c_m - (1 - h_m) = \sigma(h_m) > 0$ and by (4), $\langle g_m, z_t\rangle = \sigma(h_t)\prod_{r=m}^{t-1}\frac{1}{1-\kappa h_r} > 0$ for every $t \ge m$. (If the rank-$(N-m)$ corner shift is applied at $j = N$, $D$ does not involve $g_N$, so $\langle g_m, D\rangle = \sum_{t=m}^{N-1}\langle g_m, z_t^{\mathrm{2M}}\rangle + (1 - M^{\mathrm{2M}}_{m, N}) > 0$ is unchanged, $\langle g_m, g_N\rangle$ increases by $\Delta v > 0$ while staying $\le 1$, so both (16) and (17) remain strictly positive!) Thus $I_{j, i} > I_{j, m} \ge 0$ and $I_{i, j} > I_{m, j} \ge 0$ (where $I_{m, j} = 0$ at $j = m + 1$ and $I_{m, j} > 0$ for $j \ge m + 2$). Lemma 1(4) completes global $f_* = 0$ attainment.

### Part 2 (Long-then-Short Infinite-Dimensional Non-Tightness, Compactness & Strict Rational PEP Dual Certificate)
First, suppose $f \in \mathcal{F}_{\kappa, 1}(\mathcal{H})$ attains Theorem 2.5 with positive gap $U^2 := \min_{0 \le r \le N}\|g_r\|^2 > 0$ on a schedule containing $h_i \in (1, \overline{\gamma L}_1(\kappa))$ and $h_{i+1} \in (0, 1)$. Summing the dual identities of Lemma 1(2) and Lemma 1(3) across all $N$ steps produces a nonnegative combination of interpolation slacks and squared gradient norms whose coefficients on steps $i$ and $i+1$—namely $\alpha_i, \beta_i, p_i, q_i > 0$ and $c_{g_1}, c_{g_2}, c_{\mathrm{diff}} = \frac{1 - h_{i+1}}{2(1-\kappa)} > 0$—are ALL strictly positive. At equality, every nonnegative term must vanish: therefore $\|g_i\| = \|g_{i+1}\| = \|g_{i+2}\| = U$, $\langle g_i, g_{i+1}\rangle = c_i U^2$, $g_{i+2} = g_{i+1}$, $f_i - f_{i+1} = \frac{1}{2}\phi(h_i, \kappa) U^2$, and $f_{i+1} - f_{i+2} = \frac{1}{2}\phi(h_{i+1}, \kappa) U^2$. This uniquely determines the $3 \times 3$ Gram matrix of $(g_i, g_{i+1}, g_{i+2})$ in ANY Hilbert space $\mathcal{H}$. Evaluating $I_{i+2, i}$ directly on this forced Gram matrix gives the exact identity
$$I_{i+2, i} = \frac{|\kappa|\, h_{i+1}}{(1-\kappa)(2 - h_i - \kappa h_i)}\Bigl[h_{i+1}(2 - h_i - \kappa h_i) - h_i(h_i - 1)(2 - \kappa h_i)\Bigr] U^2 < 0$$
whenever (15) holds—contradicting $\mathcal{F}_{\kappa, 1}$-interpolability in every dimension $d \in [1, \infty]$!

To upgrade non-attainment to a **strict gap** ($\delta > 0$): suppose for contradiction there exists a minimizing sequence $f^{(m)} \in \mathcal{F}_{\kappa, 1}(\mathcal{H}_m)$ normalized by $U_m^2 := \min_{0 \le r \le N}\|g_r^{(m)}\|^2 = 1$ with $\sum_{r=0}^{N-1} D_r^{(m)} = f_0^{(m)} - f_N^{(m)} \to \frac{1}{2}\sum_{r=0}^{N-1}\phi(h_r, \kappa)$, where $D_r^{(m)} := f_r^{(m)} - f_{r+1}^{(m)}$. Because $h_r \in (0, 2)$, the $1$-smooth descent inequality gives $D_r^{(m)} \ge \frac{1}{2} h_r(2 - h_r)\|g_r^{(m)}\|^2 \ge 0$ for every $0 \le r \le N - 1$, so every $D_r^{(m)}$ is nonnegative and uniformly bounded, which immediately uniformly bounds $\|g_r^{(m)}\|$ for every $0 \le r \le N - 1$ (even when $p_r = 0$). For the final gradient $\|g_N^{(m)}\|$, the last-step dual identity of Lemma 1(2) (if $h_{N-1} > 1$, with strictly positive coefficient $q_{N-1} > 0$ on $\|g_N^{(m)}\|^2$) or Lemma 1(3) (if $h_{N-1} \le 1$, with strictly positive coefficient $\frac{h_{N-1}}{2(1-\kappa)} > 0$ on $\|g_N^{(m)}\|^2$) bounds $\|g_N^{(m)}\|^2$ directly in terms of $D_{N-1}^{(m)}$. Therefore all gradient norms $\|g_r^{(m)}\|$ ($0 \le r \le N$) and value differences $D_r^{(m)}$ stay uniformly bounded! Passing to a convergent subsequence of the finite $(N+1)\times(N+1)$ PSD Gram matrices $G^{(m)} \to G^\infty \succeq 0$ and differences $D_r^{(m)} \to D_r^\infty$ preserves $\min_{0 \le r \le N}\|g_r^\infty\|^2 = 1$ and all interpolation inequalities, yielding a limiting feasible $\mathcal{F}_{\kappa, 1}(\mathbb{R}^{N+1})$ dataset attaining equality—contradicting the non-attainment proof above! Adding $f_N - f_* \ge \frac{1}{2}\|g_N\|^2 \ge \frac{1}{2} U^2$ immediately yields the same strict gap $\delta > 0$ for the global-minimum form $f_0 - f_*$.

For the concrete strict dual certificate at $\kappa = -1$, $N = 2$, $h = (\frac{3}{2}, \frac{1}{2})$ (where Theorem 2.5 gives $f_0 - f_2 \ge \frac{35}{32} U^2$), set $\lambda_{0,1} = \frac{613}{500}$, $\lambda_{1,0} = \frac{19}{100}$, $\lambda_{1,2} = \frac{259}{250}$, $\lambda_{2,0} = \frac{9}{250}$ and diagonal weights $w = (\frac{73}{250}, \frac{246741}{370000}, \frac{69}{500})$ with $\sum_{r=0}^2 w_r = \frac{405841}{370000} = \frac{35}{32} + \frac{2307}{740000}$. Exact rational arithmetic (verified via zero-residual `LDL^T` in `verify.py`) establishes the identity
$$(f_0 - f_2) - \sum_{r=0}^2 w_r \|g_r\|^2 \equiv \lambda_{0,1} I_{0,1} + \lambda_{1,0} I_{1,0} + \lambda_{1,2} I_{1,2} + \lambda_{2,0} I_{2,0} + \langle S, G\rangle,$$
where $G$ is the Gram matrix of $(g_0, g_1, g_2)$ and $S \in \mathbb{Q}^{3 \times 3}$ is symmetric positive semidefinite of exact rank 2 ($D_0, D_1 > 0, D_2 = 0$). Hence $f_0 - f_2 \ge \frac{405841}{370000}\min_{0 \le r \le 2}\|g_r\|^2$, and adding $f_2 - f_* \ge \frac{1}{2}\|g_2\|^2$ gives $f_0 - f_* \ge (\frac{1}{2} + \frac{405841}{370000})\min_{0 \le r \le 2}\|g_r\|^2$. $\square$

---

## 5. Honest Scope of Verification (`verify.py`)

Every verification claim below is executed by the standalone 100% pure-stdlib zero-float script `verify.py` (AST-enforced zero float literals, zero `float()` calls, zero floating-point/CAS imports):

| Component | Exact Method in `verify.py` | Scope Verified |
|---|---|---|
| Lemma 1 (Bijection & Lemmas 4.2/4.3) | Exact multivariate rational-function identities in $\mathbb{Q}(\text{vars})$ | **All** $u > 0$ ($\kappa < 0$) and **all** $h, \|g_0\|^2, \|g_1\|^2, \langle g_0, g_1\rangle$ identically |
| Theorem 1a (All-$N$, All-$\kappa$, All-Schedule 2-Markov) | Exact $\mathbb{Q}(k, h_0, h_1)$ identities ($\langle w_0, z_0\rangle = \langle w_0, z_1\rangle = 0$, $b_2 = (h_0-1)\lambda$, $d_2$ factorization, $G_{0,1} \ge \frac{h_0}{1-\kappa h_0}$) + exact all-positive-monomial certificate for $E(a, b, \kappa(u)) > 0$ in $\mathbb{Z}[u, x, y]$ (930 num / 980 den terms, paired with analytical telescoping & Lemma 5.5) | **All** $N \ge 1$, **all** $\kappa \in (-\infty, 0)$, and **all** $h \in [1, \overline{\gamma L}_1(\kappa)]^N$ |
| Theorem 1b (Concrete Strictly Interior Sweep) | Exact `Fraction` `LDL^T` (zero residual, pivots match closed-form $d_t$) + ALL $N(N+1)$ iterate slacks ($I_{j,i} \equiv 0$ for $j > i$, $I_{i,j} > 0$ for $j \ge i+2$) + ALL $2(N+1)$ minimizer slacks at $(x_N - g_N, 0, 0)$ | 18 concrete instances (16 strictly interior non-alternating/monotone/alternating + 2 boundary) across $N \in \{1..16\}$ and $\kappa \in [-20, -1/100]$ |
| Theorem 2a ($N = 1$ endpoint $d_{\min} = 1$, $N = 2$ $d_{\min} = 2$, $N \ge 3$ $d_{\min} \le N$) | Exact all-positive-monomial certificates in $\mathbb{Z}[u, x, y]$ / $\mathbb{Z}[v, x, y]$: $I_{0,2}(1) > 0$ (56,206 num / 57,024 den terms) on ALL $u > 0$ plus all 7 certificates covering $u \in (0, 12]$ and $u \ge 12$ + exact $\frac{137}{90} > \frac{3}{2}$ closure + exact $N=1$ upper-endpoint 1D quadratic regression ($\kappa = -7/8, h = 12/7$) | **All** $N \ge 1$, **all** $\kappa \in (-\infty, 0)$, and **all** $h \in (1, \overline{\gamma L}_1(\kappa)]^N$ |
| Theorem 2b (Concrete Exact Rank-$N$ Witnesses) | Exact `Quad` ($\mathbb{Q}(\sqrt{D})$) `LDL^T` factorization (exact rank $N$, zero residual, $D_N = 0$) + ALL $(N+2)(N+1)$ iterate & minimizer slacks $\ge 0$ | 8 strictly interior schedules spanning $N \in \{2, 3, 4, 5, 6\}$ and $\kappa \in [-5, -1/20]$ (including 2D-impossible $N = 3$ at $\kappa = -1$) |
| Theorem 3 (Mixed-Schedule Tightness, Obstruction & Strict Dual Improvement) | Exact symbolic cross-pair identities (16)–(17) + 6 concrete short-then-long exact `Fraction` sweeps + tight long-then-short regression ($\kappa=-1, h=(6/5, 1/2)$) + symbolic $I_{2,0}^{\mathrm{L}\to\mathrm{S}}$ + exact rank-2 `LDL^T` rational PEP dual certificate strictly beating Theorem 2.5 at $\kappa = -1, h = (\frac{3}{2}, \frac{1}{2})$ | **All** $N \ge 1, \kappa < 0$ analytically; concrete sweeps & strict $+\frac{2307}{740000}$ dual gap verified with zero residuals |
| Hygiene & Zero-Float Enforcement | AST walk + JSON syntax parse + regex host-path scan | `verify.py`, `proof.md`, `prior-art.json` |
