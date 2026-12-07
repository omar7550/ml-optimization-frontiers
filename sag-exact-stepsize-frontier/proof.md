# Closing the Step-Size Frontier for the Stochastic Average Gradient (SAG): Exact Bregman Energy, Global $O(1/K)$ and Linear Convergence for All $\alpha \in (0, 1/L)$, Super-$1/L$ Certification for $n = 2$, Tight Quadratic Frontier $2n/((2n-1)L)$, and Golden-Ratio Separation from SAGA

**Primary Anchor Papers & Benchmarks:**
- M. Schmidt, N. Le Roux, and F. Bach, *"Minimizing finite sums with the stochastic average gradient"*, *Mathematical Programming* **162**(1–2):83–112, 2017 (`doi:10.1007/s10107-016-1030-6`, `arXiv:1309.2388v2`; 1,255 live OpenAlex citations on `W1791038712`).
- M. Morin and P. Giselsson, *"Cocoercivity, smoothness and bias in variance-reduced stochastic gradient methods"*, *Numerical Algorithms* **91**(2):749–772, 2022 (`doi:10.1007/s11075-022-01280-4`, `https://link.springer.com/article/10.1007/s11075-022-01280-4`).
- Conference predecessor: N. Le Roux, M. Schmidt, and F. Bach, *"A Stochastic Gradient Method with an Exponential Convergence Rate for Finite Training Sets"*, *NeurIPS* 2012 (`arXiv:1202.6258`; 702 live OpenAlex citations on `W2105875671`).
- Related benchmark & survey anchors: A. Defazio, F. Bach, and S. Lacoste-Julien, *"SAGA: A Fast Incremental Gradient Method With Support for Non-Strongly Convex Composite Objectives"*, *NeurIPS* 2014 (`arXiv:1407.0202`; 1,076 live OpenAlex citations on `W2952215077`); D. Driggs, J. Liang, and C.-B. Schönlieb, *"On Biased Stochastic Gradient Estimation"*, *Journal of Machine Learning Research* **23**(24):1–43, 2022 (preprint 2019, `arXiv:1906.01133`); R. M. Gower, M. Schmidt, F. Bach, and P. Richtárik, *"Variance-Reduced Methods for Machine Learning"*, *Proceedings of the IEEE* **108**(11):1968–1995, 2020 (`doi:10.1109/JPROC.2020.3028013`, `arXiv:2010.00892`; 216 live OpenAlex citations on `W3090105697`); F. Zhu, R. W. Heath Jr., and A. Mitra, *"A Short and Unified Convergence Analysis of the SAG, SAGA, and IAG Algorithms"*, *ICML* 2026, *PMLR* **306** (`https://proceedings.mlr.press/v306/zhu26r.html`, `arXiv:2602.05304v2`).

---

## 1. Problem Setup & Resolution of the Step-Size Gap up to $\alpha = 1/L$

Let $\mathcal{H}$ be a real Hilbert space and consider the finite-sum convex minimization problem
$$
\min_{x \in \mathcal{H}} \; g(x) := \frac{1}{n} \sum_{i=1}^{n} f_i(x), \qquad n \ge 1,
$$
where each component $f_i : \mathcal{H} \to \mathbb{R}$ is convex and differentiable with $L_i$-Lipschitz continuous gradient, $L := \max_{1 \le i \le n} L_i > 0$, and $g$ attains its minimum at some $x^\star \in \mathcal{H}$ ($\nabla g(x^\star) = 0$).

Given an initial point $x^0 \in \mathcal{H}$, initial gradient table $(y_1^0, \dots, y_n^0) \in \mathcal{H}^n$ with average $\bar{y}^0 := \frac{1}{n}\sum_{i=1}^n y_i^0$, and constant step size $\alpha > 0$, the **Stochastic Average Gradient (SAG)** algorithm samples $i_k \sim \mathrm{Unif}\{1, \dots, n\}$ independently at each iteration $k \ge 0$ and updates:
$$
y_j^{k+1} =
\begin{cases}
\nabla f_{i_k}(x^k), & j = i_k, \\
y_j^k, & j \neq i_k,
\end{cases}
\qquad
\bar{y}^{k+1} = \frac{1}{n}\sum_{j=1}^n y_j^{k+1} = \bar{y}^k + \frac{1}{n}\bigl(\nabla f_{i_k}(x^k) - y_{i_k}^k\bigr),
\qquad
x^{k+1} = x^k - \alpha \bar{y}^{k+1}.
$$

### The Open Step-Size Gap in Prior Literature

Because $\mathbb{E}_{i_k}[\bar{y}^{k+1} \mid \mathcal{F}_k] = (1 - \frac{1}{n})\bar{y}^k + \frac{1}{n}\nabla g(x^k) \neq \nabla g(x^k)$, the SAG step direction is **biased**. In Theorem 1 of Schmidt, Le Roux & Bach (2017, *Math. Program.*), convergence was proved only up to the conservative step size $\alpha = \frac{1}{16L}$ via a lengthy computer-assisted polynomial-positivity proof, yielding ergodic rate $\frac{32n}{K} C_0$ in the convex case and linear contraction factor $1 - \min\{\frac{\mu}{16L}, \frac{1}{8n}\}$ when $g$ is $\mu$-strongly convex. In **Section 4.5 of both *Math. Program.* (2017, `https://www.di.ens.fr/~fbach/sag_mathprog.pdf`) and `arXiv:1309.2388v2` (`Larger step sizes`)**, the authors explicitly recorded the unresolved theory–practice gap up to $1/L$:

> *"In our experiments we have observed that utilizing a step size of $1/L$, as in standard FG methods, always converged and often performed better than the step size of $1/16L$ suggested by our analysis. Thus, in our experiments we used $\alpha_k = 1/L$ even though we do not have a formal analysis of the method under this step size."*

Gower, Schmidt, Bach & Richtárik (2020, §III-A) reiterated that *"the convergence proof by [Schmidt, Le Roux & Bach 2017] is notoriously difficult, and relies on computer verified steps. What specifically makes SAG hard to analyze is that $\overline{g}_k$ is a biased estimate of the gradient."* Subsequent progress narrowed but did not close this frontier: Driggs, Liang & Schönlieb (2022, preprint 2019, *JMLR* **23**(24):1–43, `arXiv:1906.01133`) developed the unified B-SAGA biased variance-reduction analysis covering SAG (and proximal extensions), whose SAG step-size bound stays far below $\frac{1}{L}$ and leaves our advance intact; Morin & Giselsson (2022, *Numer. Algorithms* **91**(2):749–772, Theorem 3.8 with $\theta = 1$, where their SVAG family specializes to SAG) proved convex SAG convergence for every $0 < \alpha < \frac{1}{2L}$ in finite dimensions (summing expected objective gaps, so Jensen's inequality yields an ergodic $O(1/K)$ bound on $(0, \frac{1}{2L})$); and the unified high-probability analysis of Zhu, Heath & Mitra (ICML 2026, *PMLR* **306**, `arXiv:2602.05304v2`) requires a delay-shrunk step size $\alpha = \frac{1}{16 L \tau}$. **No prior proof covers the full $0 < \alpha < \frac{1}{L}$ interval for general smooth convex SAG**, nor establishes energy monotonicity at $\alpha = \frac{1}{L}$, universal $\mu$-strongly convex linear convergence across $(0, \frac{1}{L})$, or super-$\frac{1}{L}$ nonlinear certification.

### Summary of Main Results

We close the remaining step-size gap completely with five tightly linked exact theorems — **2× over Morin & Giselsson (2022)** ($\frac{1}{2L} \to \frac{1}{L}$, closing the entire remaining gap up to the standard gradient-descent step size $\frac{1}{L}$ and the threshold for our SAG Bregman–Lyapunov certificate, while noting that deterministic GD decreases strictly on $(0, \frac{2}{L})$ and Theorem 3 strictly breaks $\frac{1}{L}$ on smooth convex $n = 2$) and **16× over Schmidt, Le Roux & Bach (2017)** ($\frac{1}{16L} \to \frac{1}{L}$) — via a **three-line algebraic Bregman identity** with exact cancellation in the conditional drift, paired with exact matching lower bounds and phase transitions:

| Result | Setting | Exact Guarantee / Frontier | Improvement over Prior Art |
| :--- | :--- | :--- | :--- |
| **Theorem 1(a)** | Convex $L_i$-smooth $f_i$, all $n \ge 1$ | Exact Bregman energy supermartingale $\mathcal{E}^k$ (exact cancellation in conditional drift) for **all $\alpha \in (0, \frac{1}{L}]$** (including $\alpha = \frac{1}{L}$); $\sum_k \mathbb{E}[D_g(x^{k-1}, x^k)] \le \mathcal{E}^0$ | First exact energy monotonicity at $\alpha = \frac{1}{L}$ (3-line Hilbert-space proof) |
| **Theorem 1(b)** | Convex $L$-smooth $f_i$, all $n \ge 1$ | Global $O(1/K)$ ergodic & gradient-norm convergence for **all $\alpha \in (0, \frac{1}{L})$**: $\mathbb{E}[g(\bar{x}^K) - g(x^\star)] \le \frac{n \mathcal{V}^0}{\alpha K}$ | **2×** over Morin–Giselsson (2022) ($\frac{1}{2L} \to \frac{1}{L}$) & **16×** over Schmidt–Le Roux–Bach (2017) ($\frac{1}{16L} \to \frac{1}{L}$); zero computer-assisted steps |
| **Theorem 2** | Convex $L$-smooth $f_i$, $\mu$-strongly convex $g$, all $n \ge 1$ | Exact diagonal $3\times 3$ Lyapunov certifying geometric rate $\rho = \min\{\alpha\mu, \frac{r^\star(\alpha L)}{n}\} \ge \min\{\alpha\mu, \frac{1 - \alpha L}{2n}\}$ for **all $\alpha \in (0, \frac{1}{L})$**; optimizing the simpler closed-form rate (21) gives $\alpha^\star = \frac{1}{L + 2n\mu} \implies \rho^\star = \frac{1}{\kappa + 2n}$ | **16× faster** in $\kappa$ and **4× faster** in $n$ than Schmidt–Le Roux–Bach (2017) $\min\{\frac{\mu}{16L}, \frac{1}{8n}\}$ |
| **Theorem 3** | Convex $L$-smooth $f_i$, $n = 2$, stored-gradient init $y_i^0 = \nabla f_i(\phi_i^0)$ | Continuous super-$\frac{1}{L}$ global $O(1/K)$ convergence on **all $\alpha \in (0, \frac{9}{8L}]$** via 15 exact rational `LDL^T`-certified Bernstein matrices | Strictly breaks $\alpha = \frac{1}{L}$ by $+12.5\%$ on general nonlinear convex $f_i$ |
| **Theorem 4** | Quadratics ($0 \preceq A_i \preceq L I$), all $n \ge 1$ | Exact mean-square frontier $\alpha^\star_{\mathrm{quad}}(n) = \frac{2n}{(2n-1)L} \to \frac{1}{L}$ for the rank-1/orthonormal family (upper bound for general quadratics) vs. homogeneous $\frac{2}{L}$ | Proves $\frac{1}{L}$ is the **exact asymptotic ceiling**; heterogeneity halves stability |
| **Theorem 5** | Biased SAG vs. Unbiased SAGA & $L^2$-vs-$L^1$ renewal | Exact SAGA 1-active quadratic ceiling $t^\star_{\mathrm{SAGA}}(n) = \frac{n}{2(n-1)}(\sqrt{\frac{10n-9}{2n-1}} - 1) \to \varphi^{-1} \approx 0.6180$; exact ratio $\to \varphi = \frac{1+\sqrt{5}}{2}$ on the quadratic family (and lower bound $\ge \varphi$ on universal ceilings); limiting $L^1$ renewal threshold $t^\star_{L^1}(\infty) = \frac{1}{\ln 2} \approx 1.4427 > 1$ | Rigorously proves biased SAG has strictly wider universal stability than unbiased SAGA, and explains empirical stability above $\frac{1}{L}$ |

---

## 2. Notation & Fenchel–Bregman Preliminaries

For any convex differentiable $L_i$-smooth function $f_i : \mathcal{H} \to \mathbb{R}$, let $f_i^*(y) := \sup_{u \in \mathcal{H}} \{\langle y, u \rangle - f_i(u)\}$ be its Fenchel conjugate and define the **Fenchel–Bregman divergence**
$$
D_{f_i}^*(x, y) := f_i(x) + f_i^*(y) - \langle y, x \rangle \qquad (x \in \mathcal{H}, \; y \in \mathrm{dom}(f_i^*)).
$$
Recall the standard identity and strong-convexity bound (Baillon–Haddad / Fenchel duality):
1. Whenever $y = \nabla f_i(\phi)$ for some $\phi \in \mathcal{H}$, Fenchel's equality $f_i(\phi) + f_i^*(\nabla f_i(\phi)) = \langle \nabla f_i(\phi), \phi \rangle$ gives the ordinary Bregman divergence
   $$
   D_{f_i}^*(x, \nabla f_i(\phi)) = f_i(x) - f_i(\phi) - \langle \nabla f_i(\phi), x - \phi \rangle =: D_{f_i}(x, \phi).
   $$
2. Whenever $\inf_{u \in \mathcal{H}} f_i(u) > -\infty$, we have $0 \in \mathrm{dom}(f_i^*)$ with $f_i^*(0) = -\inf f_i$, so $D_{f_i}^*(x, 0) = f_i(x) - \inf f_i$. (Note that existence of a minimizer $x^\star$ of the average $g = \frac{1}{n}\sum_i f_i$ alone does **not** guarantee $\inf f_i > -\infty$ for each individual component, so zero initialization $y_i^0 = 0$ requires $\inf f_i > -\infty$ as a separate hypothesis.)
3. Because $f_i$ is convex and $L_i$-smooth: whenever $L_i > 0$, $f_i^*$ is $\frac{1}{L_i}$-strongly convex and for every $x \in \mathcal{H}$ and every $y \in \mathrm{dom}(f_i^*)$,
   $$
   D_{f_i}^*(x, y) \ge \frac{1}{2 L_i} \|\nabla f_i(x) - y\|^2 \ge \frac{1}{2L}\|\nabla f_i(x) - y\|^2.
   \tag{1}
   $$
   If a component is affine ($L_i = 0$), then $\nabla f_i(x) \equiv c_i$ is constant on $\mathcal{H}$ and $\mathrm{dom}(f_i^*) = \{c_i\}$; hence every $y \in \mathrm{dom}(f_i^*)$ satisfies $y = c_i = \nabla f_i(x)$ identically, so $D_{f_i}^*(x, y) = 0 = \|\nabla f_i(x) - y\|^2$ and the common-$L$ bound $D_{f_i}^*(x, y) \ge \frac{1}{2L}\|\nabla f_i(x) - y\|^2$ still holds trivially without dividing by $L_i$.
4. For any $u, v \in \mathcal{H}$ and any $y \in \mathrm{dom}(f_i^*)$, $f_i^*(y)$ cancels in the **exact three-point difference identity**:
   $$
   D_{f_i}^*(u, y) - D_{f_i}^*(v, y) = f_i(u) - f_i(v) - \langle y, u - v \rangle.
   \tag{2}
   $$

Throughout Theorems 1–3, we assume $y_i^0 \in \mathrm{dom}(f_i^*)$ for all $i = 1, \dots, n$ (automatically satisfied by full-gradient initialization $y_i^0 = \nabla f_i(x^0)$, by any stored-iterate initialization $y_i^0 = \nabla f_i(\phi_i^0)$, and by zero initialization $y_i^0 = 0$ whenever $\inf f_i > -\infty$), which inductively implies $y_i^k \in \mathrm{dom}(f_i^*)$ for all $k \ge 0$ and all $i$. We also define the virtual index-$({-1})$ point
$$
x^{-1} := x^0 + \alpha \bar{y}^0,
$$
so that by SAG's update $x^k = x^{k-1} - \alpha \bar{y}^k$ ($k \ge 1$), the relation
$$
x^{k-1} - x^k = \alpha \bar{y}^k
\tag{3}
$$
holds **for every $k \ge 0$**. We write $g_i^k := \nabla f_i(x^k)$, $\bar{g}^k := \frac{1}{n}\sum_{i=1}^n g_i^k = \nabla g(x^k)$, and $\mathcal{F}_k := \sigma(i_0, \dots, i_{k-1})$.

---

## 3. Theorem 1 — Three-Line Exact Bregman Energy & Global $O(1/K)$ Convergence for All $\alpha \in (0, 1/L)$

Define for all $k \ge 0$ the **backward-anchored Bregman memory**, the **exact Bregman energy**, and the **canonical unbiased shadow iterate**:
$$
\Psi^k := \frac{1}{n}\sum_{i=1}^n D_{f_i}^*(x^{k-1}, y_i^k),
\qquad
\mathcal{E}^k := \Psi^k + \frac{n \alpha}{2}\|\bar{y}^k\|^2,
\qquad
w^k := x^k - (n - 1)\alpha \bar{y}^k.
$$

### Theorem 1 (Universal Bregman Supermartingale & Global $O(1/K)$ Convergence for All $\alpha \in (0, 1/L)$)
Let each $f_i : \mathcal{H} \to \mathbb{R}$ be convex and $L_i$-smooth with $L = \max_i L_i > 0$, let $g = \frac{1}{n}\sum_{i=1}^n f_i$ attain its minimum at $x^\star \in \mathcal{H}$, and let $y_i^0 \in \mathrm{dom}(f_i^*)$ for all $i \in \{1, \dots, n\}$ (for zero initialization $y_i^0 = 0$, this explicitly requires the separate assumption $\inf_{u \in \mathcal{H}} f_i(u) > -\infty$ for every $i$, as existence of a minimizer of $g$ alone does not ensure each $f_i$ is bounded below).

**(a) Exact Universal Bregman Energy Identity & Boundary Stability at $\alpha = \frac{1}{L}$.**
For every $n \ge 1$, every $\alpha > 0$, and every $k \ge 0$,
$$
\mathbb{E}_{i_k}\bigl[\mathcal{E}^{k+1} \mid \mathcal{F}_k\bigr] - \mathcal{E}^k
= -D_g(x^{k-1}, x^k) - \frac{1}{n^2}\sum_{i=1}^n \Bigl(D_{f_i}^*(x^k, y_i^k) - \frac{\alpha}{2}\|g_i^k - y_i^k\|^2\Bigr).
\tag{4}
$$
Consequently, for **every $\alpha \in (0, \frac{1}{L}]$** (including the exact boundary $\alpha = \frac{1}{L}$), $\mathcal{E}^k \ge 0$ is a supermartingale satisfying (noting that any affine component with $L_i = 0$ has $y_i^k = g_i^k = \nabla f_i(x^\star)$ identically, so both $D_{f_i}^*(x^k, y_i^k)$ and $\|g_i^k - y_i^k\|^2$ vanish):
$$
\mathbb{E}_{i_k}\bigl[\mathcal{E}^{k+1} \mid \mathcal{F}_k\bigr]
\le \mathcal{E}^k - D_g(x^{k-1}, x^k) - \frac{1}{n^2}\sum_{i : L_i > 0} \frac{1 - \alpha L_i}{2 L_i}\|g_i^k - y_i^k\|^2
\le \mathcal{E}^k - D_g(x^{k-1}, x^k) - \frac{1 - \alpha L}{2 L n^2}\sum_{i=1}^n \|g_i^k - y_i^k\|^2.
\tag{5}
$$
In particular, even at $\alpha = \frac{1}{L}$, $\sum_{k=0}^{\infty} \mathbb{E}[D_g(x^{k-1}, x^k)] \le \mathcal{E}^0 < \infty$, $\sup_{k \ge 0}\mathbb{E}[\|\bar{y}^k\|^2] \le \frac{2L}{n}\mathcal{E}^0$, and $\mathbb{E}[\|\nabla g(x^k) - \nabla g(x^{k-1})\|^2] \to 0$.

**(b) Exact Shadow-Iterate Lyapunov & Global $O(1/K)$ Convergence for All $\alpha \in (0, \frac{1}{L})$.**
For every $n \ge 1$ and every $\alpha \in (0, \frac{1}{L})$, define
$$
\mathcal{V}^k := \frac{1}{2n}\|w^k - x^\star\|^2 + \alpha\bigl(g(x^{k-1}) - g(x^\star)\bigr) + \frac{\alpha^2 L}{1 - \alpha L}\mathcal{E}^k \ge 0.
\tag{6}
$$
Then for every $k \ge 0$,
$$
\mathbb{E}_{i_k}\bigl[\mathcal{V}^{k+1} \mid \mathcal{F}_k\bigr]
\le \mathcal{V}^k - \frac{\alpha}{n}\bigl(g(x^k) - g(x^\star)\bigr)
- \frac{\alpha}{2 L n^2}\sum_{i=1}^n \|g_i^k - \nabla f_i(x^\star)\|^2
- \frac{\alpha^2}{2n}\|\bar{y}^k\|^2
- \frac{\alpha}{1 - \alpha L} D_g(x^{k-1}, x^k).
\tag{7}
$$
Summing (7) from $k = 0$ to $K - 1$ and applying Jensen's inequality to $\bar{x}^K := \frac{1}{K}\sum_{k=0}^{K-1} x^k$ yields
$$
\mathbb{E}\bigl[g(\bar{x}^K) - g(x^\star)\bigr] \le \frac{n \mathcal{V}^0}{\alpha K},
\qquad
\frac{1}{K}\sum_{k=0}^{K-1} \mathbb{E}\bigl[\|\nabla g(x^k)\|^2\bigr] \le \frac{2 L n \mathcal{V}^0}{\alpha K}.
\tag{8}
$$
Moreover, $\mathcal{V}^0$ is explicitly bounded for both standard initializations:
- **Zero initialization** ($y_i^0 = 0$, under the separate assumption $\inf_{u \in \mathcal{H}} f_i(u) > -\infty$ for every $i = 1, \dots, n$, which is not implied by the existence of a minimizer of $g$ alone): $\bar{y}^0 = 0$, $x^{-1} = x^0$, $w^0 = x^0$, and
  $$
  \mathcal{V}^0 = \frac{1}{2n}\|x^0 - x^\star\|^2 + \alpha\bigl(g(x^0) - g(x^\star)\bigr) + \frac{\alpha^2 L}{1 - \alpha L}\cdot\frac{1}{n}\sum_{i=1}^n \bigl(f_i(x^0) - \inf f_i\bigr).
  $$
- **Full-gradient initialization** ($y_i^0 = \nabla f_i(x^0)$): $\bar{y}^0 = \nabla g(x^0)$, $x^{-1} = x^0 + \alpha \nabla g(x^0)$, $D_{f_i}(x^{-1}, x^0) \le \frac{L\alpha^2}{2}\|\nabla g(x^0)\|^2$, and using $g(x^{-1}) - g(x^0) \le \alpha(1 + \frac{\alpha L}{2})\|\nabla g(x^0)\|^2$ and $\|\nabla g(x^0)\|^2 \le 2L(g(x^0) - g(x^\star))$,
  $$
  \mathcal{V}^0 \le \frac{1}{n}\|x^0 - x^\star\|^2 + \alpha\Bigl(1 + 2\alpha L\Bigl(\frac{(n-1)^2}{n} + 1 + \frac{\alpha L}{2} + \frac{\alpha L(n + \alpha L)}{2(1 - \alpha L)}\Bigr)\Bigr)\bigl(g(x^0) - g(x^\star)\bigr).
  $$

### Proof of Theorem 1

**Proof of (a).** Let $B^k := \frac{1}{n}\sum_{j=1}^n D_{f_j}^*(x^k, y_j^k)$. Because $y_{i_k}^{k+1} = g_{i_k}^k$ implies $D_{f_{i_k}}^*(x^k, y_{i_k}^{k+1}) = D_{f_{i_k}}(x^k, x^k) = 0$ while $y_j^{k+1} = y_j^k$ for all $j \neq i_k$, taking expectation over $i_k \sim \mathrm{Unif}\{1, \dots, n\}$ yields the exact identity (with no smoothness approximation or remainder term):
$$
\mathbb{E}_{i_k}\bigl[\Psi^{k+1} \mid \mathcal{F}_k\bigr]
= \mathbb{E}_{i_k}\Bigl[\frac{1}{n}\sum_{j=1}^n D_{f_j}^*(x^k, y_j^{k+1}) \,\Big|\, \mathcal{F}_k\Bigr]
= \Bigl(1 - \frac{1}{n}\Bigr) B^k.
\tag{9}
$$
Applying the exact three-point difference identity (2) with $u = x^k$, $v = x^{k-1}$, and $x^k - x^{k-1} = -\alpha \bar{y}^k$ (from (3)), and averaging over $j = 1, \dots, n$:
$$
B^k - \Psi^k
= \frac{1}{n}\sum_{j=1}^n \bigl(f_j(x^k) - f_j(x^{k-1}) - \langle y_j^k, -\alpha \bar{y}^k \rangle\bigr)
= g(x^k) - g(x^{k-1}) + \alpha \|\bar{y}^k\|^2.
\tag{10}
$$
Combining (9) and (10):
$$
\mathbb{E}_{i_k}\bigl[\Psi^{k+1} \mid \mathcal{F}_k\bigr] - \Psi^k
= (B^k - \Psi^k) - \frac{1}{n} B^k
= g(x^k) - g(x^{k-1}) + \alpha \|\bar{y}^k\|^2 - \frac{1}{n} B^k.
\tag{11}
$$
Next, expanding $\bar{y}^{k+1} = \bar{y}^k + \frac{1}{n}(g_{i_k}^k - y_{i_k}^k)$ and taking conditional expectation over $i_k$:
$$
\frac{n\alpha}{2}\Bigl(\mathbb{E}_{i_k}\bigl[\|\bar{y}^{k+1}\|^2 \mid \mathcal{F}_k\bigr] - \|\bar{y}^k\|^2\Bigr)
= \alpha \langle \bar{y}^k, \bar{g}^k - \bar{y}^k \rangle + \frac{\alpha}{2 n^2}\sum_{i=1}^n \|g_i^k - y_i^k\|^2.
\tag{12}
$$
Adding (11) and (12), the $+\alpha\|\bar{y}^k\|^2$ and $-\alpha\|\bar{y}^k\|^2$ terms cancel identically, and since $x^{k-1} - x^k = \alpha\bar{y}^k$,
$$
g(x^k) - g(x^{k-1}) + \alpha \langle \bar{g}^k, \bar{y}^k \rangle = -\bigl(g(x^{k-1}) - g(x^k) - \langle \nabla g(x^k), x^{k-1} - x^k \rangle\bigr) = -D_g(x^{k-1}, x^k).
$$
This proves the exact identity (4) (note that while the sampled energy $\mathcal{E}^{k+1}$ itself generally has positive conditional variance, the conditional drift enjoys exact algebraic cancellation of all cross and $\|\bar{y}^k\|^2$ terms). Applying (1) to each summand with $L_i > 0$ gives $D_{f_i}^*(x^k, y_i^k) \ge \frac{1}{2 L_i}\|g_i^k - y_i^k\|^2 \ge \frac{1}{2L}\|g_i^k - y_i^k\|^2$, while any affine component ($L_i = 0$) satisfies $y_i^k = g_i^k = \nabla f_i(x^\star)$ and hence $D_{f_i}^*(x^k, y_i^k) = \|g_i^k - y_i^k\|^2 = 0$; this yields (5). At $\alpha = \frac{1}{L}$, telescoping $\mathbb{E}[\mathcal{E}^{k+1}] \le \mathbb{E}[\mathcal{E}^k] - \mathbb{E}[D_g(x^{k-1}, x^k)]$ and using $D_g(x^{k-1}, x^k) \ge \frac{1}{2L}\|\nabla g(x^{k-1}) - \nabla g(x^k)\|^2$ gives all boundary claims.

**Proof of (b).** Observe the **exact unbiased shadow-iterate recursion**:
$$
w^{k+1} = x^{k+1} - (n - 1)\alpha \bar{y}^{k+1}
= x^k - n \alpha \bar{y}^{k+1}
= x^k - (n - 1)\alpha \bar{y}^k - \alpha\bigl(g_{i_k}^k - y_{i_k}^k + \bar{y}^k\bigr)
= w^k - \alpha\bigl(g_{i_k}^k - y_{i_k}^k + \bar{y}^k\bigr).
\tag{13}
$$
Its conditional expectation is unbiased: $\mathbb{E}_{i_k}[w^{k+1} - w^k \mid \mathcal{F}_k] = -\alpha \bar{g}^k$. Expanding $\frac{1}{2n}\|w^{k+1} - x^\star\|^2 - \frac{1}{2n}\|w^k - x^\star\|^2$ and taking conditional expectation over $i_k$:
$$
\begin{aligned}
\frac{1}{2n}\mathbb{E}_{i_k}\bigl[\|w^{k+1} - x^\star\|^2 - \|w^k - x^\star\|^2 \mid \mathcal{F}_k\bigr]
&= -\frac{\alpha}{n}\langle w^k - x^\star, \bar{g}^k \rangle + \frac{\alpha^2}{2n}\mathbb{E}_{i_k}\bigl[\|g_{i_k}^k - y_{i_k}^k + \bar{y}^k\|^2 \mid \mathcal{F}_k\bigr] \\
&= -\frac{\alpha}{n}\langle x^k - x^\star, \bar{g}^k \rangle + \frac{n - 1}{n}\alpha^2 \langle \bar{y}^k, \bar{g}^k \rangle \\
&\quad + \frac{\alpha^2}{2n}\Bigl(\frac{1}{n}\sum_{i=1}^n \|g_i^k - y_i^k\|^2 + 2\langle \bar{g}^k - \bar{y}^k, \bar{y}^k \rangle + \|\bar{y}^k\|^2\Bigr) \\
&= -\frac{\alpha}{n}\langle x^k - x^\star, \bar{g}^k \rangle + \alpha^2 \langle \bar{y}^k, \bar{g}^k \rangle - \frac{\alpha^2}{2n}\|\bar{y}^k\|^2 + \frac{\alpha^2}{2n^2}\sum_{i=1}^n \|g_i^k - y_i^k\|^2.
\end{aligned}
\tag{14}
$$
Now define $U^k := \frac{1}{2n}\|w^k - x^\star\|^2 + \alpha(g(x^{k-1}) - g(x^\star))$. Since $g(x^k) - g(x^{k-1}) = -D_g(x^{k-1}, x^k) - \alpha \langle \bar{g}^k, \bar{y}^k \rangle$, adding $\alpha(g(x^k) - g(x^{k-1}))$ to (14) **cancels $+\alpha^2\langle \bar{y}^k, \bar{g}^k \rangle$ identically**:
$$
\mathbb{E}_{i_k}\bigl[U^{k+1} \mid \mathcal{F}_k\bigr] - U^k
= -\frac{\alpha}{n}\langle x^k - x^\star, \bar{g}^k \rangle - \alpha D_g(x^{k-1}, x^k) - \frac{\alpha^2}{2n}\|\bar{y}^k\|^2 + \frac{\alpha^2}{2n^2}\sum_{i=1}^n \|g_i^k - y_i^k\|^2.
\tag{15}
$$
For any $\alpha \in (0, \frac{1}{L})$, multiply (5) by $\beta := \frac{\alpha^2 L}{1 - \alpha L} > 0$ and add to (15). The variance sum $\frac{\alpha^2}{2n^2}\sum_{i=1}^n \|g_i^k - y_i^k\|^2$ cancels identically, while $\alpha + \beta = \frac{\alpha}{1 - \alpha L}$. Finally, since each $f_i$ is convex and $L$-smooth and $\sum_{i=1}^n \nabla f_i(x^\star) = 0$,
$$
\langle x^k - x^\star, \bar{g}^k \rangle
= \frac{1}{n}\sum_{i=1}^n \langle x^k - x^\star, g_i^k - \nabla f_i(x^\star) \rangle
\ge \bigl(g(x^k) - g(x^\star)\bigr) + \frac{1}{2 L n}\sum_{i=1}^n \|g_i^k - \nabla f_i(x^\star)\|^2,
$$
which gives (7). Summing (7) from $k = 0$ to $K - 1$ and using $\mathcal{V}^K \ge 0$ and $\|\nabla g(x^k)\|^2 = \|\frac{1}{n}\sum_i (g_i^k - \nabla f_i(x^\star))\|^2 \le \frac{1}{n}\sum_i \|g_i^k - \nabla f_i(x^\star)\|^2$ yields (8). For full-gradient initialization, $\|w^0 - x^\star\|^2 \le 2\|x^0 - x^\star\|^2 + 2(n-1)^2\alpha^2 \|\nabla g(x^0)\|^2$, $\frac{n\alpha}{2}\|\bar{y}^0\|^2 = \frac{n\alpha}{2}\|\nabla g(x^0)\|^2$, and $\|\nabla g(x^0)\|^2 \le 2L(g(x^0) - g(x^\star))$ give the explicit $\mathcal{V}^0$ bound. $\square$

---

## 4. Theorem 2 — Closed-Form Global Linear Convergence Under $\mu$-Strong Convexity of $g$ for All $\alpha \in (0, 1/L)$

We now impose the exact strong-convexity assumption of Schmidt, Le Roux & Bach (2017, Theorem 1): each component $f_i$ is convex and $L$-smooth, while the **average** $g = \frac{1}{n}\sum_{i=1}^n f_i$ is $\mu$-strongly convex ($\mu \in (0, L]$, condition number $\kappa := L/\mu \ge 1$). Individual $f_i$ need **not** be strongly convex.

### Theorem 2 (Exact Diagonal $\rho$-Tilted Bregman–Lyapunov & Universal Linear Rate for All $\alpha \in (0, 1/L)$)
Let each $f_i : \mathcal{H} \to \mathbb{R}$ be convex and $L$-smooth, let $g = \frac{1}{n}\sum_{i=1}^n f_i$ be $\mu$-strongly convex with unique minimizer $x^\star$, and let $y_i^0 \in \mathrm{dom}(f_i^*)$ for all $i$. Fix any $n \ge 1$, any step size $\alpha \in (0, \frac{1}{L})$ with dimensionless step size $t := \alpha L \in (0, 1)$, and any contraction rate $\rho \in (0, \frac{1}{n})$ with $r := n \rho \in (0, \frac{1}{2})$ satisfying:
$$
\rho \le \alpha \mu \cdot \frac{1 - \rho}{1 - n\rho}
\qquad \text{and} \qquad
(1 - \rho)\, t \le \frac{(1 - 2r)(1 - r)(2 - r)}{2 - 4r + r^2}.
\tag{16}
$$
Define the positive tilted Lyapunov parameters
$$
a_\rho := \frac{n - 1}{1 - r}, \qquad
\gamma_\rho := \frac{1 - \rho}{1 - r}, \qquad
\theta_\rho := \frac{1 - \rho}{1 - r/2}, \qquad
\beta_\rho := \frac{\gamma_\rho^2 t^2}{(1 - r) - \theta_\rho t} > 0, \qquad
c_{gz} := \frac{\gamma_\rho^2 t}{1 - \rho} + \beta_\rho \frac{r/2}{1 - r/2} > 0,
\tag{17}
$$
and the four-term $\rho$-tilted Bregman–Lyapunov function
$$
\mathcal{V}_\rho^k := \frac{1}{2n}\bigl\|x^k - a_\rho \alpha \bar{y}^k - x^\star\bigr\|^2 + \frac{c_{gz}}{L}\bigl(g(x^{k-1}) - g(x^\star)\bigr) + \frac{\beta_\rho}{L}\Bigl(\Psi^k + \theta_\rho \frac{n \alpha}{2}\|\bar{y}^k\|^2\Bigr) \ge 0.
\tag{18}
$$
Then for every $k \ge 0$, the conditional drift $\mathbb{E}_{i_k}[\mathcal{V}_\rho^{k+1} \mid \mathcal{F}_k] - (1 - \rho)\mathcal{V}_\rho^k$ admits an **exact diagonal $3 \times 3$ certificate** and satisfies
$$
\mathbb{E}_{i_k}\bigl[\mathcal{V}_\rho^{k+1} \mid \mathcal{F}_k\bigr] \le (1 - \rho)\,\mathcal{V}_\rho^k.
\tag{19}
$$
Consequently, for all $k \ge 0$,
$$
\mathbb{E}\bigl[g(x^k) - g(x^\star)\bigr] \le \frac{L}{c_{gz}}(1 - \rho)^{k+1}\mathcal{V}_\rho^0,
\qquad
\mathbb{E}\bigl[\|x^k - x^\star\|^2\bigr] \le \Bigl(4n + \frac{4 a_\rho^2 t}{\beta_\rho \theta_\rho n}\Bigr)(1 - \rho)^k \mathcal{V}_\rho^0.
\tag{20}
$$

**Corollary 2.1 (Universal Closed-Form Linear Rate, Root $r^\star(t)$, & Optimal Step Size for (21)).**
Define $h(r) := \frac{(1 - 2r)(1 - r)(2 - r)}{2 - 4r + r^2}$ on $[0, \frac{1}{2}]$. Then $h$ is strictly decreasing from $h(0) = 1$ to $h(\frac{1}{2}) = 0$, so for every $t \in (0, 1)$ the equation $h(r) = t$ (obtained by setting the right-hand side of (16) equal to $t$) defines a unique root $r^\star(t) \in (0, \frac{1}{2})$. Notice that the admissible region of (16) strictly excludes $r = \frac{1}{2}$ (where $h(\frac{1}{2}) = 0$) and that $t \uparrow 1$ forces $r \downarrow 0$ for every $n \ge 1$ (since $1 - \rho = 1 - \frac{r}{n} \ge 1 - r > h(r)$ on $(0, \frac{1}{2})$). For **every** $n \ge 1$, **every** $\alpha \in (0, \frac{1}{L})$ ($t = \alpha L$), and **every** $\mu \in (0, L]$, both the sharper root-based rate $\rho_{\mathrm{root}}(\alpha) := \min\{\alpha\mu, \frac{r^\star(t)}{n}\}$ and the simpler closed-form lower bound
$$
\rho(\alpha) := \min\Bigl\{\alpha \mu, \; \frac{1 - \alpha L}{2n}\Bigr\}
\tag{21}
$$
satisfy (16) — the first inequality holds with $\le$ (equality can occur, e.g., at $n = 1$, where $a_\rho = 0$ and $\frac{1-\rho}{1-n\rho} = 1$, whenever $\alpha\mu \le \frac{1-\alpha L}{2}$), while the second inequality holds strictly for every $n \ge 1$ and $\alpha \in (0, \frac{1}{L})$ — and therefore certify (19)–(20). In particular:
1. At the $\mu$-agnostic step size $\alpha = \frac{1}{2L}$: (21) gives $\rho = \min\{\frac{\mu}{2L}, \frac{1}{4n}\}$, while the root $r^\star(1/2) \in (\frac{3200}{10000}, \frac{3201}{10000})$ ($r^\star(1/2) \approx 0.32004 > \frac{3}{10}$) yields the sufficient rate $\rho = \min\{\frac{\mu}{2L}, \frac{3}{10n}\}$ (**8× faster in $\kappa$ and 2.4× faster in $n$** than Schmidt–Le Roux–Bach's $\min\{\frac{\mu}{16L}, \frac{1}{8n}\}$).
2. Optimizing the simpler closed-form rate (21) over $\alpha \in (0, \frac{1}{L})$ gives the closed-form step size and rate
   $$
   \alpha^\star = \frac{1}{L + 2 n \mu}, \qquad \rho^\star = \frac{\mu}{L + 2 n \mu} = \frac{1}{\kappa + 2n},
   \tag{22}
   $$
   which is **16× faster in $\kappa$** (matching full gradient descent at $\alpha = \frac{1}{L}$ when $\kappa \gg n$) and **4× faster in $n$** than Theorem 1 of Schmidt, Le Roux & Bach (2017).

### Proof of Theorem 2 and Corollary 2.1

Without loss of generality set $L = 1$ (so $\alpha = t$), $x^\star = 0$, $g(0) = 0$. Note first that $(1 - r)(1 - r/2) - (1 - \rho)t > 0$ follows automatically from (16): since $r \in (0, \frac{1}{2})$, $2 - 4r + r^2 > 2 - 4r = 2(1 - 2r) > 0$, hence
$$
(1 - \rho)t \le \frac{(1 - 2r)(1 - r)(2 - r)}{2 - 4r + r^2} < \frac{(1 - 2r)(1 - r)(2 - r)}{2(1 - 2r)} = (1 - r)\Bigl(1 - \frac{r}{2}\Bigr),
$$
so $(1 - r) - \theta_\rho t = \frac{(1-r)(1-r/2) - (1-\rho)t}{1 - r/2} > 0$ and $\beta_\rho > 0$, $c_{gz} > 0$.

Now write the **exact one-step conditional drift** of each of the four terms in $\mathcal{V}_\rho^k$, decomposing the step variance as $S_{\mathrm{var}} := \frac{1}{n}\sum_{i=1}^n \|(g_i^k - \bar{g}^k) - (y_i^k - \bar{y}^k)\|^2 = \frac{1}{n}\sum_{i=1}^n \|g_i^k - y_i^k\|^2 - \|\bar{g}^k - \bar{y}^k\|^2$:

1. **Tilted shadow distance** $U_0^k := \frac{1}{2n}\|x^k - a_\rho t \bar{y}^k\|^2$. Observe two algebraic identities:
   $$
   \frac{1 + a_\rho}{n} = \frac{1 - r + n - 1}{n(1 - r)} = \frac{1 - \rho}{1 - r} = \gamma_\rho,
   \qquad
   (1 + a_\rho)\Bigl(1 - \frac{1}{n}\Bigr) = (n - 1)\gamma_\rho = (1 - \rho) a_\rho.
   $$
   Hence $x^{k+1} - a_\rho t \bar{y}^{k+1} = x^k - (1 + a_\rho)t\bar{y}^{k+1}$ has conditional mean $x^k - (1 - \rho)a_\rho t \bar{y}^k - \gamma_\rho t \bar{g}^k$ and centered noise $-\gamma_\rho t((g_{i_k}^k - \bar{g}^k) - (y_{i_k}^k - \bar{y}^k))$. Therefore:
   $$
   \begin{aligned}
   \mathbb{E}_{i_k}[U_0^{k+1} \mid \mathcal{F}_k] - (1 - \rho)U_0^k
   &= \frac{\rho}{2n}\|x^k\|^2
   + \underbrace{\frac{1}{n}\bigl(-(1-\rho)a_\rho t + (1-\rho)a_\rho t\bigr)}_{=\; 0}\langle x^k, \bar{y}^k \rangle
   - \frac{\gamma_\rho t}{n}\langle x^k, \bar{g}^k \rangle \\
   &\quad - \frac{\rho(1-\rho)a_\rho^2 t^2}{2n}\|\bar{y}^k\|^2
   + \frac{(1-\rho)a_\rho \gamma_\rho t^2}{n}\langle \bar{y}^k, \bar{g}^k \rangle
   + \frac{\gamma_\rho^2 t^2}{2n}\bigl(\|\bar{g}^k\|^2 + S_{\mathrm{var}}\bigr).
   \end{aligned}
   \tag{23}
   $$

2. **Backward Bregman memory** $\Psi^k$. Using (9) and (10), $\Psi^k = B^k - (g(x^k) - g(x^{k-1}) + t\|\bar{y}^k\|^2)$, so
   $$
   \mathbb{E}_{i_k}[\Psi^{k+1} \mid \mathcal{F}_k] - (1 - \rho)\Psi^k
   = (1 - \rho)\bigl(g(x^k) - g(x^{k-1}) + t\|\bar{y}^k\|^2\bigr) - \Bigl(\frac{1}{n} - \rho\Bigr) B^k.
   \tag{24}
   $$

3. **Tilted gradient-average energy** $\theta_\rho \frac{nt}{2}\|\bar{y}^k\|^2$. By (12),
   $$
   \begin{aligned}
   \theta_\rho \frac{nt}{2}\Bigl(\mathbb{E}_{i_k}[\|\bar{y}^{k+1}\|^2 \mid \mathcal{F}_k] - (1 - \rho)\|\bar{y}^k\|^2\Bigr)
   &= -\theta_\rho t\Bigl(1 - \frac{r}{2}\Bigr)\|\bar{y}^k\|^2
   + \theta_\rho t \langle \bar{y}^k, \bar{g}^k \rangle
   + \frac{\theta_\rho t}{2n}\bigl(\|\bar{g}^k - \bar{y}^k\|^2 + S_{\mathrm{var}}\bigr).
   \end{aligned}
   \tag{25}
   $$
   By the exact choice $\theta_\rho = \frac{1 - \rho}{1 - r/2}$, the coefficient of $\|\bar{y}^k\|^2$ in $\beta_\rho((24) + (25))$ vanishes identically: $(1-\rho)t - \theta_\rho t(1 - r/2) = 0$.

4. **Function-value anchor** $c_{gz} g(x^{k-1})$: since $x^{(k+1)-1} = x^k$,
   $$
   c_{gz}\bigl(g(x^k) - (1 - \rho)g(x^{k-1})\bigr).
   \tag{26}
   $$

Now sum $(23) + \beta_\rho((24) + (25)) + (26)$ and apply just **three** elementary inequalities:
- **Bregman lower bound:** $B^k \ge \frac{1}{2}(\|\bar{g}^k - \bar{y}^k\|^2 + S_{\mathrm{var}})$ with multiplier $\lambda_7 := \beta_\rho(\frac{1}{n} - \rho) > 0$. By the definition of $\beta_\rho$ in (17),
  $$
  \frac{\gamma_\rho^2 t^2}{2n} + \frac{\beta_\rho \theta_\rho t}{2n} - \frac{\beta_\rho(1/n - \rho)}{2}
  = \frac{\gamma_\rho^2 t^2 - \beta_\rho((1 - r) - \theta_\rho t)}{2n} = 0,
  $$
  so the $S_{\mathrm{var}}$ coefficient vanishes identically! Moreover, on $\|\bar{g}^k - \bar{y}^k\|^2$, the sum of the $\|\bar{g}^k - \bar{y}^k\|^2$ terms from (25) and $-\frac{\lambda_7}{2}\|\bar{g}^k - \bar{y}^k\|^2$ equals $-\frac{\gamma_\rho^2 t^2}{2n}\|\bar{g}^k - \bar{y}^k\|^2 = -\frac{\gamma_\rho^2 t^2}{2n}\|\bar{g}^k\|^2 + \frac{\gamma_\rho^2 t^2}{n}\langle \bar{y}^k, \bar{g}^k \rangle - \frac{\gamma_\rho^2 t^2}{2n}\|\bar{y}^k\|^2$. Hence:
  - the $\|\bar{g}^k\|^2$ term cancels $+\frac{\gamma_\rho^2 t^2}{2n}\|\bar{g}^k\|^2$ from (23) **identically to zero**;
  - the total $\langle \bar{y}^k, \bar{g}^k \rangle$ coefficient is
    $$
    \frac{(1 - \rho)a_\rho + \gamma_\rho}{n}\gamma_\rho t^2 + \beta_\rho \theta_\rho t
    = \gamma_\rho^2 t^2 + \beta_\rho \theta_\rho t =: \lambda_1 t,
    $$
    using $(1-\rho)a_\rho + \gamma_\rho = (n-1)\gamma_\rho + \gamma_\rho = n \gamma_\rho$.
- **$\mu$-Strong convexity of $g$ between $x^k$ and $x^{k-1} = x^k + t\bar{y}^k$:** $g(x^{k-1}) - g(x^k) \ge t\langle \bar{g}^k, \bar{y}^k \rangle + \frac{\mu}{2} t^2 \|\bar{y}^k\|^2$, multiplied by $\lambda_1 := \gamma_\rho^2 t + \beta_\rho \theta_\rho > 0$. This **cancels $\langle \bar{y}^k, \bar{g}^k \rangle$ identically to zero**, and by the definition of $c_{gz} = \frac{\lambda_1}{1-\rho} - \beta_\rho$ in (17), the coefficient of $g(x^{k-1})$ vanishes identically: $-(1-\rho)(c_{gz} + \beta_\rho) + \lambda_1 = 0$.
- **$\mu$-Strong convexity of $g$ at $x^\star = 0$:** $\langle x^k, \bar{g}^k \rangle \ge g(x^k) + \frac{\mu}{2}\|x^k\|^2$, multiplied by $\lambda_2 := \frac{\gamma_\rho t}{n} > 0$. This **cancels $\langle x^k, \bar{g}^k \rangle$ identically to zero**.

Every off-diagonal entry of the $3 \times 3$ quadratic form in $(x^k, \bar{y}^k, \bar{g}^k)$, every variance term, and every $g(x^{k-1})$ and $B^k$ term vanishes identically, leaving purely:
$$
\begin{aligned}
\mathbb{E}_{i_k}[\mathcal{V}_\rho^{k+1} \mid \mathcal{F}_k] - (1 - \rho)\mathcal{V}_\rho^k
&\le \frac{\rho - \mu \gamma_\rho t}{2n}\|x^k\|^2
- \Bigl(\frac{\rho(1-\rho)a_\rho^2 + \gamma_\rho^2}{2n} + \frac{\mu \lambda_1}{2}\Bigr) t^2 \|\bar{y}^k\|^2 \\
&\quad + \Bigl(\rho c_{gz} - \frac{\gamma_\rho t}{n}\Bigr) g(x^k).
\end{aligned}
\tag{27}
$$
- The $\|x^k\|^2$ coefficient is $\le 0$ by the first inequality in (16).
- The $\|\bar{y}^k\|^2$ coefficient is strictly negative.
- For the $g(x^k)$ coefficient, dividing $r c_{gz} \le \gamma_\rho t$ by $\gamma_\rho t$ and using $\frac{\gamma_\rho}{1-\rho} = \frac{1}{1-r}$ gives
  $$
  \frac{r}{1 - r} + \frac{r^2 (1 - \rho) t}{2(1 - r)\bigl((1 - r)(1 - r/2) - (1 - \rho)t\bigr)} \le 1
  \iff (1 - 2r)\Bigl((1 - r)\Bigl(1 - \frac{r}{2}\Bigr) - (1 - \rho)t\Bigr) \ge \frac{r^2}{2}(1 - \rho)t
  $$
  $$
  \iff (1 - \rho)t(2 - 4r + r^2) \le (1 - 2r)(1 - r)(2 - r),
  $$
  which is **exactly** the second inequality in (16)! Hence $\mathbb{E}_{i_k}[\mathcal{V}_\rho^{k+1} \mid \mathcal{F}_k] \le (1-\rho)\mathcal{V}_\rho^k$, establishing (19). Bound (20) follows immediately from $\frac{c_{gz}}{L}(g(x^k) - g(x^\star)) \le \mathcal{V}_\rho^{k+1}$ and $\|x^k - x^\star\|^2 \le 2\|x^k - a_\rho \alpha \bar{y}^k - x^\star\|^2 + 2 a_\rho^2 \alpha^2 \|\bar{y}^k\|^2 \le (4n + \frac{4 a_\rho^2 t}{\beta_\rho \theta_\rho n})\mathcal{V}_\rho^k$.

**Proof of Corollary 2.1.** Write $h(r) = N(r)/D(r)$ with $N(r) = (1 - 2r)(1 - r)(2 - r) = 2 - 7r + 7r^2 - 2r^3$ and $D(r) = 2 - 4r + r^2 > 0$ on $[0, \frac{1}{2}]$. Direct differentiation gives $N'(r)D(r) - N(r)D'(r) = -6 + 24r - 33r^2 + 16r^3 - 2r^4$, whose degree-4 Bernstein coefficients on $r = \frac{s}{2} \in [0, \frac{1}{2}]$ are $(-6, -3, -\frac{11}{8}, -\frac{5}{8}, -\frac{3}{8})$ — all strictly negative (verified in `verify.py`). Hence $h'(r) < 0$ on $[0, \frac{1}{2}]$, so $h$ decreases strictly from $h(0) = 1$ to $h(\frac{1}{2}) = 0$, defining the unique root $r^\star(t) = h^{-1}(t) \in (0, \frac{1}{2})$. Moreover, for every $n \ge 1$ and $r \in (0, \frac{1}{2})$, $1 - \rho = 1 - \frac{r}{n} \ge 1 - r$ while $(1 - r)D(r) - N(r) = (1 - r)[(2 - 4r + r^2) - (1 - 2r)(2 - r)] = r(1 - r)^2 > 0$, so $h(r) < 1 - r \le 1 - \rho$; hence $(1 - \rho)t \le h(r)$ forces $r \downarrow 0$ as $t \uparrow 1$ (and excludes $r = \frac{1}{2}$ where $h(\frac{1}{2}) = 0$).

For $\rho_{\mathrm{root}} = \min\{\alpha\mu, \frac{r^\star(t)}{n}\}$, we have $\rho_{\mathrm{root}} \le \alpha\mu \le \alpha\mu\frac{1-\rho_{\mathrm{root}}}{1-n\rho_{\mathrm{root}}}$ (with equality possible when $n = 1$ and $\alpha\mu \le r^\star(t)$), and $r = n\rho_{\mathrm{root}} \le r^\star(t) \implies (1 - \rho_{\mathrm{root}})t < t = h(r^\star(t)) \le h(r)$, so (16) holds with strict slack in the second inequality. Similarly, for the simpler closed-form rate $\rho = \min\{\alpha\mu, \frac{1-t}{2n}\}$, we have $\rho \le \alpha\mu \le \alpha\mu \frac{1-\rho}{1-n\rho}$ (since $n \ge 1 \implies 1 - \rho \ge 1 - n\rho > 0$, with equality at $n = 1$ when $\alpha\mu \le \frac{1-t}{2}$), and $r = n\rho \le \frac{1-t}{2} \in (0, \frac{1}{2})$, so $t \le 1 - 2r$. Since $1 - \rho < 1$, the one-line polynomial identity at $t = 1 - 2r$:
$$
(1 - 2r)(1 - r)(2 - r) - (1 - 2r)(2 - 4r + r^2)
= (1 - 2r)\bigl[(2 - 3r + r^2) - (2 - 4r + r^2)\bigr]
= r(1 - 2r) > 0 \qquad \forall r \in \Bigl(0, \frac{1}{2}\Bigr)
\tag{28}
$$
gives $t \le 1 - 2r < h(r)$ (hence $(1 - \rho)t < h(r)$ with strict slack, and $r^\star(t) > \frac{1 - t}{2}$), verifying (16) for all $n \ge 1$ and all $t \in (0, 1)$. Setting $\alpha\mu = \frac{1-\alpha L}{2n}$ optimizes (21) and yields (22). $\square$

---

## 5. Theorem 3 — Continuous Super-$1/L$ Nonlinear Convergence for $n = 2$ on $(0, \frac{9}{8L}]$ & Honest Scope Boundary

Theorem 1 proves convergence of SAG for all $n \ge 1$ and all $\alpha \in (0, \frac{1}{L})$, and Theorem 4 below shows $\frac{1}{L}$ is the exact asymptotic ceiling as $n \to \infty$. A natural question is whether for **finite $n$**, general nonlinear $L$-smooth convex SAG can provably break the $\frac{1}{L}$ barrier. We answer affirmatively for $n = 2$ across the **entire continuous super-$\frac{1}{L}$ interval** $\alpha \in [\frac{1}{L}, \frac{9}{8L}]$, certified by an exact rational Bernstein–`LDL^T` certificate over $\mathbb{Q}$.

### Theorem 3 (Continuous Super-$\frac{1}{L}$ Convergence for $n = 2$ on $\alpha \in (0, \frac{9}{8L}]$)
Let $n = 2$, let $f_1, f_2 : \mathcal{H} \to \mathbb{R}$ be convex and $L$-smooth with minimizer $x^\star$ of $g = \frac{1}{2}(f_1 + f_2)$, and assume stored-gradient initialization $y_i^0 = \nabla f_i(\phi_i^0)$ for $i \in \{1, 2\}$ (e.g., full-gradient initialization $\phi_i^0 = x^0$). Then for **every** step size $\alpha \in (0, \frac{9}{8L}]$ (combining Theorem 1 on $(0, \frac{1}{L})$ with a single continuously parametrized rational Bregman–Lyapunov on $[\frac{1}{L}, \frac{9}{8L}]$), SAG converges globally at rate $O(1/K)$:
$$
\mathbb{E}\bigl[g(\bar{x}^K) - g(x^\star)\bigr]
= L\,\mathbb{E}\bigl[\tilde{g}(\bar{\tilde{x}}^K)\bigr]
\le \frac{L \, \mathcal{W}_t^0}{|c_{\mathrm{gx}}(s)| K}
= \frac{L \, C(t) \, \mathcal{W}_t^0}{K},
\qquad t = 1 + \frac{s}{8} := \alpha L \in \Bigl[1, \frac{9}{8}\Bigr],
$$
where $C(t) := 1 / |c_{\mathrm{gx}}(s)| \le 2574$ is bounded uniformly on $[1, \frac{9}{8}]$, and $\mathcal{W}_t^k \ge 0$ (having units of squared iterate distance) is defined below on the $\frac{1}{L}$-normalized, tangent-shifted $1$-smooth functions $\tilde{f}_i$ and rescaled stored gradients $\tilde{y}_i^k$.

### Proof (Exact Rational Degree-4 Bernstein Certificate Over $\mathbb{Q}$)

Pass to the $\frac{1}{L}$-normalized, tangent-shifted $1$-smooth functions and rescaled states around $x^\star$:
$$
\tilde{f}_i(u) := \frac{1}{L}\Bigl(f_i(x^\star + u) - f_i(x^\star) - \langle \nabla f_i(x^\star), u \rangle\Bigr), \qquad
\tilde{x}^k := x^k - x^\star, \quad
\tilde{\phi}_i^k := \phi_i^k - x^\star, \quad
\tilde{y}_i^k := \frac{1}{L}\bigl(y_i^k - \nabla f_i(x^\star)\bigr) = \nabla \tilde{f}_i(\tilde{\phi}_i^k).
$$
Because $\sum_{i=1}^2 \nabla f_i(x^\star) = 2\nabla g(x^\star) = 0$, the average normalized gradient table is $\bar{\tilde{y}}^k := \frac{1}{2}\sum_{i=1}^2 \tilde{y}_i^k = \frac{1}{L}\bar{y}^k$ and $\tilde{g}(u) := \frac{1}{2}(\tilde{f}_1(u) + \tilde{f}_2(u)) = \frac{1}{L}(g(x^\star + u) - g(x^\star))$, so the SAG recursion becomes $\tilde{x}^{k+1} = \tilde{x}^k - \alpha \bar{y}^{k+1} = \tilde{x}^k - t \bar{\tilde{y}}^{k+1}$ with dimensionless step size $t = \alpha L$, $\tilde{\phi}_{i_k}^{k+1} = \tilde{x}^k$, and $\tilde{x}^{-1} := \tilde{x}^0 + t\bar{\tilde{y}}^0 = x^{-1} - x^\star$. Moreover, each $\tilde{f}_i$ is convex and $1$-smooth with $\tilde{f}_i(0) = 0$ and $\nabla \tilde{f}_i(0) = 0$, hence $\tilde{f}_i(u) \ge 0$ for all $u \in \mathcal{H}$ and $\tilde{f}_1, \tilde{f}_2$ satisfy all four $1$-smooth convex interpolation inequalities $(I_1), (I_2), (I_6), (I_7)$ below. Dropping tildes temporarily inside the normalized-coordinate algebra ($L = 1$, $x^\star = 0$, $f_i(0) = 0$, $\nabla f_i(0) = 0$, $f_i \ge 0$), parameterize $t(s) = 1 + \frac{s}{8}$ for $s \in [0, 1]$ and linearly interpolate $u(s) = (1 - s) u^{(0)} + s u^{(1)}$ between the two exact rational 12-tuples $u = (p_{00}, p_{01}, p_{02}, p_{22}, q_{00}, q_{01}, q_{11}, c_{gz}, c_\Phi, c_\Psi, \lambda_1, \lambda_6)$:
$$
\begin{aligned}
u^{(0)} &= \Bigl(1, -\frac{11}{16}, \frac{1}{10}, \frac{11}{12}, \frac{15}{16}, -\frac{1}{16}, \frac{1}{16}, \frac{3}{10}, \frac{1}{16}, \frac{4}{15}, \frac{6}{11}, \frac{9}{10}\Bigr), \\
u^{(1)} &= \Bigl(1, -\frac{8}{11}, \frac{52}{237}, \frac{601}{494}, \frac{423}{460}, \frac{2}{399}, \frac{1}{512}, \frac{43}{212}, \frac{37}{361}, \frac{31}{259}, \frac{287}{468}, \frac{266}{267}\Bigr).
\end{aligned}
\tag{29}
$$
From $u(s)$ and $t(s)$ define five dependent exact polynomials in $\mathbb{Q}[s]$ enforcing the exact kernel and scalar cancellations:
$$
\begin{aligned}
p_{11}(s) &:= -p_{01}(s) - q_{00}(s), \qquad
\lambda_2(s) := 2 t(s)\bigl(p_{00}(s) + p_{01}(s)\bigr), \\
p_{12}(s) &:= -p_{02}(s) - q_{01}(s) - \tfrac{1}{2} c_\Phi(s) - t(s)\bigl(p_{00}(s) + p_{01}(s)\bigr), \\
c_F(s) &:= c_\Phi(s) + c_\Psi(s) + 2\lambda_6(s), \qquad
\lambda_7(s) := c_{gz}(s) + c_\Psi(s).
\end{aligned}
\tag{30}
$$
Define the Lyapunov function (using no descent lemma at all)
$$
\mathcal{W}_t^k := c_{gz} g(x^{k-1}) + c_F F_{\mathrm{mem}}^k + c_\Phi \Phi^k + c_\Psi \Psi^k
+ \begin{bmatrix} x^k \\ \bar{\phi}^k \\ \bar{y}^k \end{bmatrix}^{\!\top} Q_{m,\mathrm{tot}} \begin{bmatrix} x^k \\ \bar{\phi}^k \\ \bar{y}^k \end{bmatrix}
+ \frac{1}{2}\sum_{i=1}^2 \begin{bmatrix} \phi_i^k - \bar{\phi}^k \\ y_i^k - \bar{y}^k \end{bmatrix}^{\!\top} Q_v \begin{bmatrix} \phi_i^k - \bar{\phi}^k \\ y_i^k - \bar{y}^k \end{bmatrix},
\tag{31}
$$
where $F_{\mathrm{mem}}^k := \frac{1}{2}\sum_{i=1}^2 f_i(\phi_i^k) \ge 0$, $\Phi^k := \frac{1}{2}\sum_{i=1}^2 D_{f_i}(0, \phi_i^k) = \frac{1}{2}\sum_{i=1}^2 \langle \phi_i^k, y_i^k \rangle - F_{\mathrm{mem}}^k \ge 0$, $\Psi^k = \frac{1}{2}\sum_{i=1}^2 D_{f_i}(x^{k-1}, \phi_i^k) \ge 0$, $Q_m = \begin{pmatrix} p_{00} & p_{01} & p_{02} \\ p_{01} & p_{11} & p_{12} \\ p_{02} & p_{12} & p_{22} \end{pmatrix}$, $Q_v = \begin{pmatrix} q_{00} & q_{01} \\ q_{01} & q_{11} \end{pmatrix}$, and $Q_{m,\mathrm{tot}} := Q_m + \mathrm{diag}(0, Q_v)$.

Let $S_g := \frac{1}{2}\sum_{i=1}^2 \|g_i^k\|^2 = \|\bar{g}^k\|^2 + \frac{1}{2}\sum_{i=1}^2 \|g_i^k - \bar{g}^k\|^2$ in normalized coordinates ($n = 2, L = 1$). Using only the four standard $1$-smooth convex interpolation inequalities (with nonnegative multipliers $\lambda_1, \lambda_2, \lambda_6, \lambda_7 > 0$ on $s \in [0, 1]$):
- $(I_1)$ $g(x^k) - \frac{1}{2} S_g \ge 0$ (multiplier $\lambda_1$),
- $(I_2)$ $\langle x^k, \bar{g}^k \rangle - g(x^k) - \frac{1}{2} S_g \ge 0$ (multiplier $\lambda_2$),
- $(I_6)$ $F_{\mathrm{mem}}^k - g(x^k) + \frac{1}{2}\sum_{i=1}^2 \langle x^k - \phi_i^k, g_i^k \rangle - \frac{1}{4}\sum_{i=1}^2 \|g_i^k - y_i^k\|^2 \ge 0$ (multiplier $\lambda_6$),
- $(I_7)$ $g(x^{k-1}) - g(x^k) - t \langle \bar{g}^k, \bar{y}^k \rangle \ge 0$ (multiplier $\lambda_7$),

the conditional drift plus $\lambda_1 I_1 + \lambda_2 I_2 + \lambda_6 I_6 + \lambda_7 I_7$ decomposes **exactly** into:
1. Scalar $F_{\mathrm{mem}}^k$ and $g(x^{k-1})$ terms that vanish identically by (30);
2. A scalar $g(x^k)$ term $c_{\mathrm{gx}}(s) g(x^k)$, where $c_{\mathrm{gx}}(s) := c_{gz} + \frac{1}{2} c_\Psi + \frac{1}{2}(c_F - c_\Phi) + \lambda_1 - \lambda_2 - \lambda_6 - \lambda_7 \in \mathbb{Q}[s]$ has degree 2 and strictly negative Bernstein coefficients on $s \in [0, 1]$ (bounded above by the exact rational $-\frac{1}{2574} < 0$, yielding $C(t) \le 2574$ uniformly on $[1, \frac{9}{8}]$);
3. A $4 \times 4$ mean quadratic form $M_m(s)$ in $(x^k, \bar{\phi}^k, \bar{g}^k, \bar{y}^k)$ satisfying the **exact kernel identity** $M_m(s)[1, 1, 0, 0]^\top \equiv 0 \in \mathbb{Q}[s]^4$ (enforced by $p_{11}, p_{12}, \lambda_2$ in (30)), so $M_m(s) \preceq 0$ is equivalent to $-B_\perp^\top M_m(s) B_\perp \succeq 0$ for the $4 \times 3$ complement basis $B_\perp = \bigl(\begin{smallmatrix} 1 & 0 & 0 \\ -1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{smallmatrix}\bigr)$;
4. A $3 \times 3$ centered variance quadratic form $M_v(s)$ in $(\phi_i^k - \bar{\phi}^k, g_i^k - \bar{g}^k, y_i^k - \bar{y}^k)$.

As polynomial matrices in $\mathbb{Q}[s]$, $Q_{m,\mathrm{tot}}(s)$ has degree 2 (3 Bernstein matrices), $Q_v(s)$ has degree 1 (2 Bernstein matrices), and $-B_\perp^\top M_m(s) B_\perp$ and $-M_v(s)$ each have degree 4 (5 Bernstein matrices each). By exact $\mathbb{Q}[s]$ polynomial arithmetic and exact rational `LDL^T` factorization verified in `verify.py`:
- All 3 Bernstein matrices of $Q_{m,\mathrm{tot}}(s)$ and all 2 of $Q_v(s)$ are **strictly positive definite** over $\mathbb{Q}$, proving $\mathcal{W}_t^k \ge 0$ for every $t \in [1, \frac{9}{8}]$;
- All 5 Bernstein matrices of $-B_\perp^\top M_m(s) B_\perp$ and all 5 of $-M_v(s)$ are **strictly positive definite** over $\mathbb{Q}$, proving $M_m(s) \preceq 0$ and $M_v(s) \preceq 0$ for every $t \in [1, \frac{9}{8}]$;
- All scalar multipliers $c_{gz}, c_F, c_\Phi, c_\Psi, \lambda_1, \lambda_2, \lambda_6, \lambda_7$ are strictly positive and all 3 degree-2 Bernstein coefficients of $c_{\mathrm{gx}}(s)$ are strictly negative on $[0, 1]$.

Hence, restoring tildes, $\mathbb{E}_{i_k}[\mathcal{W}_t^{k+1} \mid \mathcal{F}_k] \le \mathcal{W}_t^k - |c_{\mathrm{gx}}(s)|\,\tilde{g}(\tilde{x}^k)$ for every $t = 1 + \frac{s}{8} \in [1, \frac{9}{8}]$. Telescoping from $k = 0$ to $K - 1$, applying Jensen's inequality to $\bar{\tilde{x}}^K = \bar{x}^K - x^\star$, and multiplying both sides by $L$ via $g(\bar{x}^K) - g(x^\star) = L\,\tilde{g}(\bar{\tilde{x}}^K)$ yields $\mathbb{E}[g(\bar{x}^K) - g(x^\star)] \le \frac{L\,\mathcal{W}_t^0}{|c_{\mathrm{gx}}(s)| K} = \frac{L\,C(t)\,\mathcal{W}_t^0}{K}$, completing the proof. $\square$

### Honest Scope Boundary (General Nonlinear $L$-Smooth Convex SAG)
For general nonlinear $L$-smooth convex finite sums, global $O(1/K)$ convergence in $\mathbb{E}[g(\bar{x}^K) - g(x^\star)]$ remains open in the finite-$n$ gap $\alpha \in [\frac{1}{L}, \frac{2n}{(2n-1)L})$ for $n \ge 3$ and $\alpha \in (\frac{9}{8L}, \frac{4}{3L})$ for $n = 2$ (our 1-step Bregman–Lyapunov SDP reaches $\approx 1.1291/L$ for $n = 2$ and $1/L$ for $n \ge 3$, while Theorem 1(a) certifies supermartingale energy monotonicity and $\mathbb{E}[\|\nabla g(x^k) - \nabla g(x^{k-1})\|^2] \to 0$ at $\alpha = \frac{1}{L}$ for all $n \ge 1$). As Theorem 4 proves next, the gap vanishes completely as $n \to \infty$, where $\frac{2n}{(2n-1)L} \to \frac{1}{L}$.

---

## 6. Theorem 4 — Exact Heterogeneous Quadratic Frontier $\alpha^\star_{\mathrm{quad}}(n) = \frac{2n}{(2n-1)L}$ for the Rank-1/Orthonormal Family, Exponential Divergence Converse, and Factor-of-2 Heterogeneity Drop

### Theorem 4 (Exact Heterogeneous vs. Homogeneous Quadratic Frontiers & Asymptotic Tightness of $\frac{1}{L}$)

**(a) Heterogeneous Rank-1 / Orthonormal Strongly Convex Quadratic Exact Trichotomy (Upper Bound for General Quadratics).**
Fix any $n \ge 1$ and $L > 0$, and consider either the 1D convex $L$-smooth quadratic $f_1(x) = \frac{L}{2} x^2$, $f_2(x) = \dots = f_n(x) = 0$ (or equivalently the $\frac{L}{n}$-strongly convex orthonormal $n$-dimensional quadratic $f_i(x) = \frac{L}{2}(e_i^\top x)^2$ on $\mathbb{R}^n$, which decouples into $n$ identical copies of the 1D problem). Let $t := \alpha L > 0$, write $y_1^k = L z^k$, and track the second-moment vector $m^k := (\mathbb{E}[(x^k)^2], \mathbb{E}[x^k z^k], \mathbb{E}[(z^k)^2])^\top \in \mathbb{R}^3$. Then $m^{k+1} = M_{\mathrm{SAG}}(n, t) m^k$, where
$$
M_{\mathrm{SAG}}(n, t) =
\begin{pmatrix}
\frac{1}{n}(1 - \frac{t}{n})^2 + (1 - \frac{1}{n}) & -\frac{2(n-1)t}{n^2} & \frac{(n-1)t^2}{n^3} \\[4pt]
\frac{1}{n}(1 - \frac{t}{n}) & 1 - \frac{1}{n} & -\frac{(n-1)t}{n^2} \\[4pt]
\frac{1}{n} & 0 & 1 - \frac{1}{n}
\end{pmatrix}
\tag{32}
$$
satisfies the **exact determinant identity**
$$
\det\bigl(I - M_{\mathrm{SAG}}(n, t)\bigr) = \frac{t\bigl(2n - (2n - 1)t\bigr)}{n^4},
\tag{33}
$$
and the quadratic form $V_{\mathrm{q}}(x, z) := \bigl(x - \frac{n-1}{n} t z\bigr)^2 + \frac{n-1}{n} t^2 z^2$ (which is **strictly positive definite for all $n \ge 2$** and $t > 0$, and reduces to $V_{\mathrm{q}}(x, z) = x^2$ for $n = 1$) satisfies the **exact one-step identity**
$$
\mathbb{E}_{i_k}\bigl[V_{\mathrm{q}}(x^{k+1}, z^{k+1}) \mid x^k, z^k\bigr] - V_{\mathrm{q}}(x^k, z^k)
= \frac{t\bigl((2n - 1)t - 2n\bigr)}{n^2} (x^k)^2.
\tag{34}
$$
Consequently, $\alpha^\star_{\mathrm{quad}}(n) := \frac{2n}{(2n-1)L}$ is the **exact mean-square stability frontier for this displayed quadratic family** (and therefore an **upper bound** on the worst-case mean-square stability ceiling over general $L$-smooth convex quadratics):
- For $n = 1$ ($\frac{2n}{2n-1} = 2$), SAG reduces directly to deterministic gradient descent $x^{k+1} = (1 - t) x^k$, giving geometric convergence for $0 < t < 2$, constant oscillation $|x^k| = |x^0|$ at $t = 2$, and exponential divergence $|x^k| = |1 - t|^k |x^0| \to \infty$ for $t > 2$ whenever $x^0 \neq 0$.
- For every $n \ge 2$:
  1. **Stability ($0 < \alpha < \frac{2n}{(2n-1)L}$):** $\rho(M_{\mathrm{SAG}}(n, t)) < 1$ and $\mathbb{E}[g(x^k) - g(x^\star)] \to 0$ geometrically.
  2. **Exact Boundary ($\alpha = \frac{2n}{(2n-1)L}$):** $v^\star(n) := \bigl(1, -\frac{1}{2n-1}, 1\bigr)^\top$ satisfies $M_{\mathrm{SAG}}(n, \frac{2n}{2n-1}) v^\star(n) = v^\star(n)$ and corresponds to the strictly positive-definite $2 \times 2$ stationary covariance matrix $X^\star(n) := \bigl(\begin{smallmatrix} 1 & -1/(2n-1) \\ -1/(2n-1) & 1 \end{smallmatrix}\bigr)$ ($\det X^\star(n) = \frac{4n(n-1)}{(2n-1)^2} > 0$), while $\mathbb{E}[V_{\mathrm{q}}(x^k, z^k)] \equiv V_{\mathrm{q}}(x^0, z^0)$ is an exact martingale; hence for every nonzero $(x^0, z^0) \neq (0, 0)$, the 2-step covariance matrix satisfies $X^2 \succ 0$, so covariance domination by $X^\star(n)$ forces $\mathbb{E}[g(x^k) - g(x^\star)]$ to stay **uniformly bounded away from $0$ for all $k \ge 1$** (and identically constant along any $X^\star(n)$-distributed start).
  3. **Exponential Divergence ($\alpha > \frac{2n}{(2n-1)L}$):** $M_{\mathrm{SAG}}(n, t)$ has a real eigenvalue $\lambda_{\max} > 1$, and starting from **either** deterministic cold start $(x^0 = 1, y_1^0 = 0)$ **or** deterministic full-gradient start $(x^0 = 1, y_1^0 = L)$, $\mathbb{E}[g(x^k) - g(x^\star)] = \frac{L}{2n}\mathbb{E}[(x^k)^2]$ **diverges exponentially to $+\infty$**.

**Corollary 4.1 (Exact Asymptotic Tightness of Theorem 1).**
Since $\lim_{n \to \infty} \frac{2n}{(2n-1)L} = \frac{1}{L}$, **no $n$-independent step size $\alpha > \frac{1}{L}$** can guarantee $\mathbb{E}[g(x^k) - g(x^\star)] \to 0$ across all $n \ge 1$, even on $L$-smooth strongly convex quadratics. Thus Theorem 1's universal ceiling $\alpha < \frac{1}{L}$ is **asymptotically exact**.

**(b) Homogeneous Zero-Heterogeneity Quadratic Frontier $\alpha^\star_{\mathrm{ident}}(n) = \frac{2}{L}$.**
When all $n$ components are identical, $f_1(x) = \dots = f_n(x) = \frac{L}{2} x^2$, the exact $4 \times 4$ second-moment transition matrix $M_{\mathrm{ident}}(n, t)$ in the permutation-invariant moment basis $u^k := (\mathbb{E}[(x^k)^2], \mathbb{E}[x^k \bar{z}^k], \mathbb{E}[(\bar{z}^k)^2], \frac{1}{n}\sum_{i=1}^n \mathbb{E}[(z_i^k)^2])^\top$ satisfies
$$
\det\bigl(I - M_{\mathrm{ident}}(n, t)\bigr) = \frac{2 t (2 - t)}{n^3}.
\tag{35}
$$
- For every $n \ge 2$, we have $\rho(M_{\mathrm{ident}}(n, t)) < 1$ (geometric mean-square convergence from every initial state) for **all $0 < \alpha < \frac{2}{L}$**, $\rho(M_{\mathrm{ident}}(n, 2)) = 1$ at $\alpha = \frac{2}{L}$, and $\rho(M_{\mathrm{ident}}(n, t)) > 1$ (exponential mean-square instability) for **all $\alpha > \frac{2}{L}$**.
- For $n = 1$, every physical state satisfies $y_1^k = \bar{y}^k$ (hence $z_1^k = \bar{z}^k$ and $u_2^k = u_3^k$), and on the invariant physical subspace $\{u \in \mathbb{R}^4 : u_2 = u_3\}$ the recursion reduces directly to deterministic gradient descent $x^{k+1} = (1 - t) x^k$ ($u_0^{k+1} = (1-t)^2 u_0^k$, $u_1^{k+1} = (1-t)u_0^k$, $u_2^{k+1} = u_3^{k+1} = u_0^k$), which strictly contracts for $0 < t < 2$, oscillates with $|x^k| = |x^0|$ at $t = 2$, and diverges exponentially for $t > 2$ whenever $x^0 \neq 0$ (whereas the unrestricted $4 \times 4$ matrix $M_{\mathrm{ident}}(1, t)$ carries an extraneous eigenvalue $-1$ on the unphysical mode $u_2 - u_3$, since $u_2' - u_3' = -(u_2 - u_3)$).

Thus zero heterogeneity restores the full-GD stability ceiling $\frac{2}{L}$ for all $n \ge 1$, whereas component heterogeneity cuts the frontier by $\frac{2n-1}{n} \to 2$ down to $\frac{2n}{(2n-1)L} \to \frac{1}{L}$.

### Proof of Theorem 4

**(a)** For $n = 1$, SAG is deterministic gradient descent $x^{k+1} = (1 - t) x^k$, $z^{k+1} = x^k$, for which all three regimes around $t = 2$ are immediate. Now fix any $n \ge 2$. When $i_k = 1$ (probability $p = \frac{1}{n}$), $(x^{k+1}, z^{k+1}) = ((1 - \frac{t}{n})x^k, x^k) = A_1 (x^k, z^k)^\top$; when $i_k \neq 1$ (probability $q = 1 - \frac{1}{n}$), $(x^{k+1}, z^{k+1}) = (x^k - \frac{t}{n} z^k, z^k) = A_2 (x^k, z^k)^\top$. Computing $\mathbb{E}[(x^{k+1})^2]$, $\mathbb{E}[x^{k+1} z^{k+1}]$, and $\mathbb{E}[(z^{k+1})^2]$ directly produces $M_{\mathrm{SAG}}(n, t)$ in (32).

Direct expansion of $\det(I - M_{\mathrm{SAG}}(n, t))$ yields (33) (also verified as an exact bivariate polynomial identity in $\mathbb{Q}[p, t]$ with $p = 1/n$ in `verify.py`):
$$
I - M_{\mathrm{SAG}}(n, t) = \frac{1}{n}
\begin{pmatrix}
\frac{2t}{n} - \frac{t^2}{n^2} & \frac{2(n-1)t}{n} & -\frac{(n-1)t^2}{n^2} \\[3pt]
-(1 - \frac{t}{n}) & 1 & \frac{(n-1)t}{n} \\[3pt]
-1 & 0 & 1
\end{pmatrix}
\implies \det\bigl(I - M_{\mathrm{SAG}}(n, t)\bigr) = \frac{t\bigl(2n - (2n-1)t\bigr)}{n^4}.
$$
Similarly, letting $p_{\mathrm{q}} = \bigl(1, -\frac{2(n-1)t}{n}, \frac{(n-1)(2n-1)t^2}{n^2}\bigr)^\top$ represent $V_{\mathrm{q}}(x, z) = (x - \frac{n-1}{n}tz)^2 + \frac{n-1}{n}t^2 z^2$, direct multiplication gives $(M_{\mathrm{SAG}}(n, t)^\top - I) p_{\mathrm{q}} = \bigl(\frac{t((2n-1)t - 2n)}{n^2}, 0, 0\bigr)^\top$, proving (34). Notice that for $n \ge 2$ and $t > 0$, the Hessian discriminant of $V_{\mathrm{q}}$ is $4 p_{\mathrm{q},0} p_{\mathrm{q},2} - p_{\mathrm{q},1}^2 = \frac{4(n-1)t^2}{n} > 0$, so $V_{\mathrm{q}}$ is strictly positive definite on $\mathbb{R}^2$.

Let $\mathcal{M}(X) := \frac{1}{n} A_1 X A_1^\top + (1 - \frac{1}{n}) A_2 X A_2^\top$ be the linear second-moment operator on the proper cone $\mathcal{S}_+^2$ of $2 \times 2$ PSD matrices (whose matrix representation on $(X_{11}, X_{12}, X_{22})^\top$ is $M_{\mathrm{SAG}}(n, t)$). Because $A_2 = \bigl(\begin{smallmatrix} 1 & -t/n \\ 0 & 1 \end{smallmatrix}\bigr)$ is invertible and $1 - \frac{1}{n} > 0$, $\mathcal{M}$ maps strictly positive-definite matrices into strictly positive-definite matrices ($\mathcal{S}_{++}^2 \to \mathcal{S}_{++}^2$).

1. **Subcritical ($0 < t < \frac{2n}{2n-1}$, $n \ge 2$):** $V_{\mathrm{q}}$ is strictly positive definite and strictly decreases whenever $x^k \neq 0$; if $x^k = 0$ and $z^k \neq 0$, then with probability $1 - \frac{1}{n} > 0$, $x^{k+1} = -\frac{t}{n} z^k \neq 0$, so the two-step map $\mathbb{E}[V_{\mathrm{q}}(x^{k+2}, z^{k+2}) \mid x^k, z^k] \le (1 - c) V_{\mathrm{q}}(x^k, z^k)$ strictly contracts for some $c > 0$, forcing $\rho(M_{\mathrm{SAG}}(n, t)) < 1$.
2. **Exact boundary ($t = \frac{2n}{2n-1}$, $n \ge 2$):** Direct multiplication verifies $\mathcal{M}(X^\star(n)) = X^\star(n)$ (equivalently $M_{\mathrm{SAG}}(n, \frac{2n}{2n-1}) v^\star(n) = v^\star(n)$), where $X^\star(n) \succ 0$ ($\det X^\star(n) = \frac{4n(n-1)}{(2n-1)^2} > 0$), and (34) makes $V_{\mathrm{q}}(x^k, z^k)$ an exact martingale. Now fix any deterministic nonzero start $u = (x^0, z^0)^\top \neq 0$ and set $c := \frac{t}{n} = \frac{2}{2n-1} \in (0, 1)$ (since $n \ge 2 \implies 2n - 1 \ge 3$). Observe that the two 1-step outcomes $A_1 u = ((1 - c)x^0, x^0)^\top$ and $A_2 u = (x^0 - c z^0, z^0)^\top$ have determinant
   $$
   \det[A_1 u,\; A_2 u] = (1 - c)x^0 z^0 - x^0(x^0 - c z^0) = x^0(z^0 - x^0).
   $$
   - If $x^0 \neq 0$ and $z^0 \neq x^0$, then $\det[A_1 u, A_2 u] \neq 0$, so $X^1 \succ 0$ and hence $X^2 = \mathcal{M}(X^1) \succ 0$.
   - If $x^0 = 0$ and $z^0 \neq 0$, then $u' := A_2 u = (-c z^0, z^0)^\top$ (reached with probability $1 - \frac{1}{n} > 0$) has $x' = -c z^0 \neq 0$ and $z' - x' = (1 + c) z^0 \neq 0$, so $\det[A_1 u', A_2 u'] = -c(1 + c)(z^0)^2 \neq 0$, giving $X^2 \succ 0$.
   - If $x^0 = z^0 \neq 0$, then $u' := A_1 u = ((1 - c)x^0, x^0)^\top$ (reached with probability $\frac{1}{n} > 0$) has $x' = (1 - c)x^0 \neq 0$ (since $c < 1$) and $z' - x' = c x^0 \neq 0$, so $\det[A_1 u', A_2 u'] = c(1 - c)(x^0)^2 \neq 0$, giving $X^2 \succ 0$.

   In all cases $X^2 \succ 0$, so there exists $\varepsilon > 0$ such that $X^2 \succeq \varepsilon X^\star(n)$. By cone-monotonicity of $\mathcal{M}$ and invariance $\mathcal{M}(X^\star(n)) = X^\star(n)$, induction gives $X^{k+2} = \mathcal{M}^k(X^2) \succeq \varepsilon X^\star(n)$ for all $k \ge 0$, whence $\mathbb{E}[(x^{k+2})^2] \ge \varepsilon X^\star(n)_{11} = \varepsilon > 0$ for all $k \ge 0$. Moreover, $\mathbb{E}[(x^1)^2] > 0$ for every nonzero $(x^0, z^0)$ (if $x^0 = 0, z^0 \neq 0$, $\mathbb{E}[(x^1)^2] = (1 - \frac{1}{n})c^2(z^0)^2 > 0$; if $x^0 \neq 0$, $\mathbb{E}[(x^1)^2] \ge \frac{1}{n}(1 - c)^2(x^0)^2 > 0$ since $c < 1$). Thus $\mathbb{E}[g(x^k) - g(x^\star)] = \frac{L}{2n}\mathbb{E}[(x^k)^2]$ is uniformly bounded away from $0$ for all $k \ge 1$.
3. **Supercritical ($t > \frac{2n}{2n-1}$, $n \ge 2$):** The characteristic polynomial $p(\lambda) := \det(\lambda I - M_{\mathrm{SAG}}(n, t))$ satisfies $p(1) = \det(I - M_{\mathrm{SAG}}(n, t)) < 0$ by (33) and $\lim_{\lambda \to +\infty} p(\lambda) = +\infty$, so by the Intermediate Value Theorem there exists a real eigenvalue $\lambda_{\max} > 1$. By the Krein–Rutman / Perron–Frobenius theorem on the proper cone $\mathcal{S}_+^2$, $\rho(\mathcal{M}) \ge \lambda_{\max} > 1$ is itself an eigenvalue of $\mathcal{M}$ with a nonzero PSD eigenvector $X^\star \in \mathcal{S}_+^2$. Moreover, $X^\star_{11} > 0$: if $X^\star_{11} = 0$, PSDness forces $X^\star = \kappa e_2 e_2^\top$ ($\kappa > 0$), giving $\mathcal{M}(X^\star)_{11} = (1 - \frac{1}{n})\frac{t^2}{n^2} \kappa > 0 \neq 0$, contradiction. Finally, from cold start $(x^0, z^0) = (1, 0)$, the 1-step moment matrix $X^1 = \mathcal{M}(e_1 e_1^\top)$ has $\det(X^1) = \frac{n-1}{n^2} > 0$ (strictly positive definite for all $n \ge 2$ and all $t > 0$); from full-gradient start $(x^0, z^0) = (1, 1)$, $X^2$ has $\det(X^2) \ge \frac{n-1}{n^3}(\frac{t(n-t)}{n^2})^2 > 0$ for all $t \neq n$, and at $t = n$, $X^3$ has support including $(0, -1)$ and $(-2, 1)$ (determinant $-2 \neq 0$), so $X^3 \succ 0$. In every case there exists $k_0 \in \{1, 2, 3\}$ and $\varepsilon > 0$ with $X^{k_0} \succeq \varepsilon X^\star$. By cone-monotonicity of $\mathcal{M}$,
   $$
   \mathbb{E}\bigl[(x^{k + k_0})^2\bigr] = \mathcal{M}^k(X^{k_0})_{11} \ge \varepsilon \, \mathcal{M}^k(X^\star)_{11} = \varepsilon \, X^\star_{11} \rho(\mathcal{M})^k \to +\infty
   $$
   exponentially fast! (The companion i.i.d. refresh-time renewal calculation for $z^{\tau_{m+1}}$ is developed in Theorem 5(b).)

**(b)** For $n = 1$, every physical state has $y_1^k = \bar{y}^k$ (hence $z_1^k = \bar{z}^k$ and $u_2^k = u_3^k$). Substituting $n = 1$ ($A = 1 - t$, $B = -t$, $C = t$, $D = E = 1$, $F = -1$) into $M_{\mathrm{ident}}(1, t)$ gives $u_0' = (1-t)^2 u_0 - t^2(u_2 - u_3)$, $u_1' = (1-t)u_0 + t(u_2 - u_3)$, $u_2' = u_0 - (u_2 - u_3)$, and $u_3' = u_0$. Thus the unphysical mode satisfies $u_2' - u_3' = -(u_2 - u_3)$ (left eigenvector $(0, 0, 1, -1)$ with eigenvalue $-1$, independent of $t$, matching $\det(I - M_{\mathrm{ident}}(1, t)) = (1 - (1-t)^2) \cdot 1^2 \cdot (1 - (-1)) = 2t(2 - t)$), while on the invariant physical subspace $\{u_2 = u_3\}$ the recursion reduces verbatim to deterministic gradient descent $x^{k+1} = (1 - t)x^k$ ($u_0' = (1-t)^2 u_0$, $u_1' = (1-t)u_0$, $u_2' = u_3' = u_0$), which strictly contracts for $0 < t < 2$, oscillates at $t = 2$, and diverges exponentially for $t > 2$ whenever $x^0 \neq 0$. Now fix any $n \ge 2$ and set $p := \frac{1}{n}$, $q := 1 - p = \frac{n-1}{n}$, $c := \frac{t}{n} = pt$. On $f_1 = \dots = f_n = \frac{L}{2} x^2$, the state $s^k := (x^k, z_1^k, \dots, z_n^k)^\top \in \mathbb{R}^{n+1}$ evolves as $s^{k+1} = T_{i_k}(t) s^k$ with $x^{k+1} = A x^k + B \bar{z}^k + C z_{i_k}^k$ and $\bar{z}^{k+1} = D x^k + E \bar{z}^k + F z_{i_k}^k$, where $A = 1 - c$, $B = -t$, $C = c$, $D = p$, $E = 1$, $F = -p$ (so $B + C = -qt$ and $E + F = q$).

**Step 1 (Exact algebraic derivation of (35)).** Taking conditional expectations over $i_k \sim \mathrm{Unif}\{1, \dots, n\}$ on the 4-vector $u^k = (\mathbb{E}[(x^k)^2], \mathbb{E}[x^k\bar{z}^k], \mathbb{E}[(\bar{z}^k)^2], \frac{1}{n}\sum_i \mathbb{E}[(z_i^k)^2])^\top$ gives $u^{k+1} = M_{\mathrm{ident}}(n, t) u^k$, where
$$
M_{\mathrm{ident}}(n, t) =
\begin{pmatrix}
A^2 & 2A(B + C) & B^2 + 2BC & C^2 \\
AD & A(E + F) + (B + C)D & B(E + F) + CE & CF \\
D^2 & 2D(E + F) & E^2 + 2EF & F^2 \\
p & 0 & 0 & 1 - p
\end{pmatrix}.
$$
In $I - M_{\mathrm{ident}}(n, t)$, the last row is $[-p,\; 0,\; 0,\; p]$. Adding column 3 (0-indexed) to column 0 zeros out entry $(3, 0)$, giving $\det(I - M_{\mathrm{ident}}(n, t)) = p \det(S)$, where the $3 \times 3$ matrix $S$ (rows $0, 1, 2$ with $\mathrm{col}_0 \leftarrow \mathrm{col}_0 + \mathrm{col}_3$) has entries
$$
S =
\begin{pmatrix}
2pt - 2p^2 t^2 & 2(1 - pt)qt & (2p - 1)t^2 \\
p(2pt - 1) & p + 2pqt & (q - p)t \\
-2p^2 & -2pq & 2p
\end{pmatrix}.
$$
Its last row is $2p [-p,\; -q,\; 1]$. Replacing $\mathrm{col}_0 \leftarrow \mathrm{col}_0 + p\,\mathrm{col}_2$ and $\mathrm{col}_1 \leftarrow \mathrm{col}_1 + q\,\mathrm{col}_2$ zeros out entries $(2, 0)$ and $(2, 1)$, yielding $\det(S) = 2p \det(R)$ where the remaining $2 \times 2$ block simplifies identically to
$$
R =
\begin{pmatrix}
p\, t(2 - t) & q\, t(2 - t) \\
p(t - 1) & p + q t
\end{pmatrix}.
$$
Hence $\det(R) = p\, t(2 - t)\bigl[(p + qt) - q(t - 1)\bigr] = p\, t(2 - t)(p + q) = p\, t(2 - t)$, and therefore
$$
\det\bigl(I - M_{\mathrm{ident}}(n, t)\bigr) = p \cdot 2p \cdot p\, t(2 - t) = 2 p^3 t(2 - t) = \frac{2 t (2 - t)}{n^3},
$$
proving (35) algebraically (also independently certified as an exact bivariate polynomial identity in $\mathbb{Q}[p, t]$ in `verify.py`).

**Step 2 (Rigorous subcritical stability on $0 < t < 2$ via Krein–Rutman & continuity).** Let $\mathcal{M}_{\mathrm{ident}}(t)[X] := \frac{1}{n}\sum_{i=1}^n T_i(t) X T_i(t)^\top$ denote the covariance operator on $\mathcal{S}^{n+1}$, and let $\mathcal{S}_{\mathrm{sym}}^{n+1} \subset \mathcal{S}^{n+1}$ be the 4-dimensional subspace of matrices invariant under all permutations of the $n$ gradient-table coordinates $(z_1, \dots, z_n)$. Every $X \in \mathcal{S}_{\mathrm{sym}}^{n+1}$ has the form $X = \bigl(\begin{smallmatrix} a & b\mathbf{1}^\top \\ b\mathbf{1} & d I_n + e(\mathbf{1}\mathbf{1}^\top - I_n) \end{smallmatrix}\bigr)$, and the linear map $X \mapsto u(X) = (a, b, \frac{d + (n-1)e}{n}, d)^\top \in \mathbb{R}^4$ is a bijection for every $n \ge 2$ (recovering $e = \frac{n u_2 - u_3}{n - 1}$). Because $\mathcal{M}_{\mathrm{ident}}(t)$ commutes with every permutation of $(z_1, \dots, z_n)$, it preserves $\mathcal{S}_{\mathrm{sym}}^{n+1}$ with matrix representation $M_{\mathrm{ident}}(n, t)$ in the $u$-basis, and preserves the **proper cone** $\mathcal{K}_{\mathrm{sym}} := \mathcal{S}_+^{n+1} \cap \mathcal{S}_{\mathrm{sym}}^{n+1}$ (which is closed, convex, pointed, and has nonempty interior since $I_{n+1} \in \mathrm{int}(\mathcal{K}_{\mathrm{sym}})$). Moreover, for any arbitrary (not necessarily permutation-invariant) initialization $X^0 \in \mathcal{S}_+^{n+1}$, the 4-vector $u^k = u(\mathcal{P}_{\mathrm{sym}}(X^k))$ of the permutation-symmetrized covariance still satisfies $u^{k+1} = M_{\mathrm{ident}}(n, t) u^k$.
- *Small-step stability ($0 < t < 1$):* Here $g(x) = \frac{L}{2} x^2$ is $L$-strongly convex ($\mu = L$), so by Theorem 2, for every $t \in (0, 1)$ and every initial state, $u_0^k = \mathbb{E}[(x^k)^2] \to 0$ geometrically. From the last row of $M_{\mathrm{ident}}(n, t)$, $u_3^{k+1} = \frac{1}{n} u_0^k + (1 - \frac{1}{n}) u_3^k$, so $u_3^k = \frac{1}{n}\sum_i \mathbb{E}[(z_i^k)^2] \to 0$ geometrically as well, and Cauchy–Schwarz forces $|u_1^k| \le \sqrt{u_0^k u_3^k} \to 0$ and $0 \le u_2^k \le u_3^k \to 0$. Since $\mathcal{K}_{\mathrm{sym}}$ spans $\mathcal{S}_{\mathrm{sym}}^{n+1}$, $M_{\mathrm{ident}}(n, t)^k \to 0$ and thus $\rho(M_{\mathrm{ident}}(n, t)) < 1$ for every $t \in (0, 1)$.
- *Extension to all $t \in (0, 2)$:* The map $t \mapsto \rho(M_{\mathrm{ident}}(n, t))$ is continuous on $(0, \infty)$. If $\rho(M_{\mathrm{ident}}(n, t_1)) \ge 1$ for some $t_1 \in (0, 2)$, then by the Intermediate Value Theorem there exists $t_0 \in [1, t_1] \subset (0, 2)$ with $\rho(M_{\mathrm{ident}}(n, t_0)) = 1$. Because $\mathcal{M}_{\mathrm{ident}}(t_0)$ preserves the proper cone $\mathcal{K}_{\mathrm{sym}}$, the Krein–Rutman / Perron–Frobenius theorem guarantees that $\lambda = \rho(M_{\mathrm{ident}}(n, t_0)) = 1$ is itself an **eigenvalue** of $M_{\mathrm{ident}}(n, t_0)$, forcing $\det(I - M_{\mathrm{ident}}(n, t_0)) = 0$ — contradicting (35), since $\frac{2 t_0 (2 - t_0)}{n^3} > 0$ on $(0, 2)$. Therefore $\rho(M_{\mathrm{ident}}(n, t)) < 1$ for every $t \in (0, 2)$, guaranteeing geometric convergence $u^k \to 0$ from every initialization.
- *Boundary and instability ($t \ge 2$):* At $t = 2$, continuity from $(0, 2)$ gives $\rho(M_{\mathrm{ident}}(n, 2)) \le 1$, while $\det(I - M_{\mathrm{ident}}(n, 2)) = 0$ gives eigenvalue $1$, so $\rho(M_{\mathrm{ident}}(n, 2)) = 1$. For $t > 2$, $\det(I - M_{\mathrm{ident}}(n, t)) = \frac{2t(2-t)}{n^3} < 0$ while $\lim_{\lambda \to +\infty}\det(\lambda I - M_{\mathrm{ident}}(n, t)) = +\infty$, so $M_{\mathrm{ident}}(n, t)$ has a real eigenvalue $> 1$ and hence $\rho(M_{\mathrm{ident}}(n, t)) > 1$. $\square$

---

## 7. Theorem 5 — Exact Golden-Ratio Separation Between Biased SAG and Unbiased SAGA, and Exact $L^2$-vs-$L^1$/Almost-Sure Renewal Phase Transition

### Theorem 5 (Golden-Ratio Dominance of Biased SAG over Unbiased SAGA & $L^2$-vs-$L^1$ Phase Transition)

**(a) Exact Golden-Ratio Stability Separation vs. Unbiased SAGA.**
Consider unbiased **SAGA** (Defazio, Bach & Lacoste-Julien, *NeurIPS* 2014; the standalone 1-active quadratic ceiling $t^\star_{\mathrm{SAGA}}(n) \to \varphi^{-1}$ below was also established alongside L-SVRG in the companion study `https://github.com/omar7550/saga-lsvrg-exact-stepsize-frontiers`, 2026-12-04, and is included here in self-contained form to establish the biased-SAG vs. unbiased-SAGA separation against Theorem 1):
$$
x^{k+1} = x^k - \alpha\bigl(\nabla f_{i_k}(x^k) - y_{i_k}^k + \bar{y}^k\bigr),
\qquad
y_{i_k}^{k+1} = \nabla f_{i_k}(x^k), \quad y_j^{k+1} = y_j^k \; (j \neq i_k),
$$
on the exact same heterogeneous rank-1 / orthonormal strongly convex quadratic of Theorem 4(a) ($f_1(x) = \frac{L}{2}x^2, f_2 = \dots = f_n = 0$, or $f_i(x) = \frac{L}{2}(e_i^\top x)^2$). Its exact $3 \times 3$ second-moment transition matrix $M_{\mathrm{SAGA}}(n, t)$ ($t := \alpha L$) satisfies
$$
\det\bigl(I - M_{\mathrm{SAGA}}(n, t)\bigr) = \frac{t}{n^5}\Bigl(2 n^2 - n(2n - 1) t - (n - 1)(2n - 1) t^2\Bigr).
\tag{36}
$$
For every $n \ge 2$, the unique positive root of (36) is
$$
t^\star_{\mathrm{SAGA}}(n) = \frac{n}{2(n - 1)}\Bigl(\sqrt{\frac{10n - 9}{2n - 1}} - 1\Bigr) \in \Bigl(\frac{1}{2}, 1\Bigr),
\qquad
\lim_{n \to \infty} t^\star_{\mathrm{SAGA}}(n) = \frac{\sqrt{5} - 1}{2} = \varphi^{-1} \approx 0.618034,
\tag{37}
$$
and $\alpha^\star_{\mathrm{SAGA,quad}}(n) := \frac{t^\star_{\mathrm{SAGA}}(n)}{L}$ is the **exact mean-square stability frontier** of SAGA on this displayed quadratic family:
- **Subcritical ($0 < t < t^\star_{\mathrm{SAGA}}(n)$):** $\rho(M_{\mathrm{SAGA}}(n, t)) < 1$ and $\mathbb{E}[g(x^k) - g(x^\star)] \to 0$ exponentially from every initial state.
- **Exact Boundary ($t = t^\star_{\mathrm{SAGA}}(n)$):** $\rho(M_{\mathrm{SAGA}}(n, t^\star_{\mathrm{SAGA}}(n))) = 1$ with an explicit strictly positive-definite stationary covariance matrix $X^\star_{\mathrm{SAGA}}(n) \succ 0$, and for every nonzero $(x^0, z^0) \neq (0, 0)$ the 2-step covariance satisfies $X^2 \succ 0$, bounding $\mathbb{E}[g(x^k) - g(x^\star)]$ uniformly away from $0$ for all $k \ge 1$.
- **Supercritical ($t > t^\star_{\mathrm{SAGA}}(n)$):** $\rho(M_{\mathrm{SAGA}}(n, t)) > 1$, and $\mathbb{E}[g(x^k) - g(x^\star)]$ diverges exponentially to $+\infty$ from both deterministic cold start $(x^0 = 1, y_1^0 = 0)$ and full-gradient start $(x^0 = 1, y_1^0 = L)$.

Consequently:
1. For **every $n \ge 2$** and **every $\alpha \in \bigl(\frac{t^\star_{\mathrm{SAGA}}(n)}{L}, \frac{1}{L}\bigr)$**, **biased SAG provably converges globally on every $L$-smooth convex finite sum** (Theorem 1), whereas **unbiased SAGA diverges exponentially in $\mathbb{E}[g(x^k) - g(x^\star)]$** from both deterministic cold start $(x^0 = 1, y_1^0 = 0)$ and full-gradient start $(x^0 = 1, y_1^0 = L)$!
2. On the displayed rank-1 / orthonormal quadratic family, the asymptotic stability-window ratio between SAG ($\alpha^\star_{\mathrm{SAG,quad}}(n) = \frac{2n}{(2n-1)L}$) and SAGA ($\alpha^\star_{\mathrm{SAGA,quad}}(n) = \frac{t^\star_{\mathrm{SAGA}}(n)}{L}$) equals the **exact golden ratio**:
   $$
   \lim_{n \to \infty} \frac{\alpha^\star_{\mathrm{SAG,quad}}(n)}{\alpha^\star_{\mathrm{SAGA,quad}}(n)} = \frac{1}{\varphi^{-1}} = \varphi = \frac{1 + \sqrt{5}}{2} \approx 1.618034,
   \tag{38}
   $$
   and because $\alpha^\star_{\mathrm{SAG,univ}}(n) \ge \frac{1}{L}$ (Theorem 1) while $\alpha^\star_{\mathrm{SAGA,univ}}(n) \le \alpha^\star_{\mathrm{SAGA,quad}}(n)$ (by the displayed quadratic family), (38) yields the asymptotic **lower bound** $\liminf_{n \to \infty} \frac{\alpha^\star_{\mathrm{SAG,univ}}(n)}{\alpha^\star_{\mathrm{SAGA,univ}}(n)} \ge \varphi$ on the universal $L$-smooth convex SAG-to-SAGA step-size ceiling ratio.

**(b) Exact $L^2$-vs-$L^1$/Almost-Sure Renewal Phase Transition for SAG.**
On $f_1(x) = \frac{L}{2} x^2$, $f_2 = \dots = f_n = 0$ with arbitrary initial state $(x^0, z^0) \in \mathbb{R}^2$, let $0 \le \sigma_1 < \sigma_2 < \dots$ be the iteration indices at which $i_k = 1$ is sampled, and let $\tau_r := \sigma_r + 1 \ge 1$ be the **post-refresh times** immediately following the $r$-th refresh of $f_1$. Starting at the **first actual refresh** $\tau_1$ (where $z^{\tau_1} = x^{\sigma_1}$ and $x^{\tau_1} = (1 - \frac{t}{n}) z^{\tau_1}$), the inter-refresh times $T_r := \tau_{r+1} - \tau_r = \sigma_{r+1} - \sigma_r \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Geom}_1(1/n)$ ($r \ge 1$, independent of $\mathcal{F}_{\tau_1}$) satisfy
$$
z^{\tau_{m+1}} = \Bigl(\prod_{r=1}^{m} R_r\Bigr) z^{\tau_1} \quad (m \ge 0),
\qquad
x^{\tau_r + j} = \Bigl(1 - (j + 1)\frac{t}{n}\Bigr) z^{\tau_r} \quad (0 \le j \le T_r - 1),
$$
with i.i.d. multipliers $R_r := 1 - T_r \frac{t}{n}$, whose exact second and first absolute moments are
$$
\mathbb{E}\bigl[R_1^2\bigr] = 1 - 2t + \frac{2n - 1}{n} t^2,
\qquad
\mathbb{E}\bigl[|R_1|\bigr] = 1 - t + 2\Bigl(1 - \frac{1}{n}\Bigr)^{m}\Bigl(t - 1 + \frac{m t}{n}\Bigr),
\quad m := \Bigl\lfloor \frac{n}{t} \Bigr\rfloor.
\tag{39}
$$
In the large-$n$ limit, $\lim_{n \to \infty} \mathbb{E}[|R_1|] = 1 - t + 2 t e^{-1/t}$, which crosses $1$ at the exact **limiting $L^1$ renewal threshold**
$$
t^\star_{L^1}(\infty) = \frac{1}{\ln 2} \approx 1.442695 > 1 = t^\star_{L^2}(\infty).
\tag{40}
$$
*(Note that $t^\star_{L^1}(\infty)$ is specifically the limiting $L^1$-moment threshold for $\mathbb{E}[|R_1|] < 1$, not a sharp finite-$n$ almost-sure divergence threshold: whenever $\frac{n}{t} \in \mathbb{Z}_{\ge 1}$, a zero multiplier $R_r = 0$ occurs with positive probability $\mathbb{P}(T_r = n/t) > 0$, causing exact finite-time absorption $x^k \equiv 0$ almost surely — for example at $n = 4, t = 2$, where $\mathbb{E}[|R_1|] = \frac{5}{4} > 1$ yet $\mathbb{P}(R_1 = 0) = \frac{3}{16} > 0$ forces finite-time absorption to $0$ a.s.!)*

In particular, for every $n \ge 2$, the finite-$n$ $L^2$-vs-$L^1$ separation set $\{t > t^\star_{\mathrm{het}}(n) : \mathbb{E}[|R_1(n, t)|] < 1\}$ (where $t^\star_{\mathrm{het}}(n) := \frac{2n}{2n-1}$ is the exact $L^2$ divergence threshold) is non-empty — explicitly witnessed by $t = \frac{3}{2}$ for $n = 2$, $t = \frac{13}{10}$ for $n = 3$, and $t = \frac{7}{5}$ for all $n \ge 4$ — and for every $t$ satisfying both $t > \frac{2n}{2n-1}$ and $\mathbb{E}[|R_1(n, t)|] < 1$, we have **simultaneously**:
1. $\mathbb{E}[|R_1|] < 1$, which implies $\mathbb{E}[|z^{\tau_{m+1}}|] = \mathbb{E}[|R_1|]^m \mathbb{E}[|z^{\tau_1}|] \to 0$ geometrically and **exponential almost-sure convergence in iteration time $k$**:
   $$
   \limsup_{k \to \infty} \frac{1}{k}\log |x^k| \le \frac{\log \mathbb{E}[|R_1|]}{n} < 0 \qquad \text{almost surely}
   $$
   (with exact finite-time absorption $x^k = 0$ eventually a.s., i.e., $\limsup = -\infty$, whenever $\frac{n}{t} \in \mathbb{Z}_{\ge 1}$, such as the $n = 7, t = \frac{7}{5}$ witness where $T_r = 5$ yields $R_r = 0$);
2. $\mathbb{E}[R_1^2] > 1$, whence **expected suboptimality $\mathbb{E}[g(x^k) - g(x^\star)] \to +\infty$ exponentially fast** from both cold start and full-gradient start!

### Proof of Theorem 5

**(a)** Fix any $n \ge 2$ and write $p := \frac{1}{n} \in (0, \frac{1}{2}]$, $q := 1 - p = \frac{n-1}{n} \in [\frac{1}{2}, 1)$. For SAGA on $f_1(x) = \frac{L}{2}x^2, f_2 = \dots = f_n = 0$, when $i_k = 1$ (prob $p$), $(x^{k+1}, z^{k+1}) = ((1 - t)x^k + q t z^k, x^k) = A_1^{\mathrm{SAGA}}(x^k, z^k)^\top$; when $i_k \neq 1$ (prob $q$), $(x^{k+1}, z^{k+1}) = (x^k - p t z^k, z^k) = A_2(x^k, z^k)^\top$. Let $\mathcal{M}_{\mathrm{SAGA}}(t)[X] := p A_1^{\mathrm{SAGA}} X (A_1^{\mathrm{SAGA}})^\top + q A_2 X A_2^\top$ be the linear covariance operator on the proper cone $\mathcal{S}_+^2$ of $2 \times 2$ PSD matrices (matrix representation $M_{\mathrm{SAGA}}(n, t)$ in the basis $(X_{11}, X_{12}, X_{22})^\top$); because $A_2$ is invertible and $q > 0$, $\mathcal{M}_{\mathrm{SAGA}}(t)$ maps $\mathcal{S}_{++}^2 \to \mathcal{S}_{++}^2$. Direct expansion of $\det(I - M_{\mathrm{SAGA}}(n, t))$ yields (36) (also verified symbolically in $\mathbb{Q}[p, t]$ in `verify.py`).

Let $Q_n(t) := 2n^2 - n(2n-1)t - (n-1)(2n-1)t^2$. For every $n \ge 2$:
- $Q_n(0) = 2n^2 > 0$ and $Q_n(\frac{1}{2}) = \frac{2n^2 + 5n - 1}{4} > 0$,
- $Q_n(1) = 2n^2 - (2n-1)^2 = -(2(n-1)^2 - 1) < 0$ (since $n \ge 2 \implies 2(n-1)^2 \ge 2 > 1$),
- $Q_n'(t) = -n(2n-1) - 2(n-1)(2n-1)t < 0$ for all $t > 0$.
Hence $Q_n$ has a unique positive root $t^\star_{\mathrm{SAGA}}(n)$ given by the quadratic formula (37), strictly satisfying $\frac{1}{2} < t^\star_{\mathrm{SAGA}}(n) < 1$ for every $n \ge 2$, and $\det(I - M_{\mathrm{SAGA}}(n, t)) = \frac{t}{n^5} Q_n(t)$ is **strictly positive** on $(0, t^\star_{\mathrm{SAGA}}(n))$ (no positive zero below $t^\star_{\mathrm{SAGA}}(n)$), zero at $t^\star_{\mathrm{SAGA}}(n)$, and **strictly negative** on $(t^\star_{\mathrm{SAGA}}(n), \infty)$.

1. **Subcritical ($0 < t < t^\star_{\mathrm{SAGA}}(n)$):** First consider small steps $0 < t < \frac{1}{2}$ and the explicit positive-definite Lyapunov function $V(x, z) := x^2 + t z^2$. Direct computation of the conditional expectation over $i_k$ gives the exact identity (also verified symbolically in $\mathbb{Q}[p, t]$ in `verify.py`):
   $$
   \mathbb{E}_{i_k}\bigl[V(x^{k+1}, z^{k+1}) \mid x^k, z^k\bigr] - V(x^k, z^k)
   = -p t \Bigl[(1 - t)(x^k)^2 + 2 q t x^k z^k + (1 - q t)(z^k)^2\Bigr].
   $$
   Since $|2 q t x^k z^k| \le q t ((x^k)^2 + (z^k)^2)$, the bracketed quadratic form satisfies
   $$
   (1 - t)(x^k)^2 + 2 q t x^k z^k + (1 - q t)(z^k)^2
   \ge \bigl(1 - (2 - p)t\bigr)(x^k)^2 + \bigl(1 - 2 q t\bigr)(z^k)^2.
   $$
   For every $n \ge 2$ and every $t \in (0, \frac{1}{2})$, both $1 - (2 - p)t = (1 - 2t) + p t > 0$ and $1 - 2 q t = (1 - 2t) + 2 p t > 0$, so setting $c(n, t) := p t \min\{1 - (2-p)t, \frac{1 - 2qt}{t}\} > 0$ gives the one-step strict contraction $\mathbb{E}[V(x^{k+1}, z^{k+1}) \mid x^k, z^k] \le (1 - c(n, t)) V(x^k, z^k)$. Thus $M_{\mathrm{SAGA}}(n, t)^k \to 0$ on the spanning cone $\mathcal{S}_+^2$ and $\rho(M_{\mathrm{SAGA}}(n, t)) < 1$ for all $t \in (0, \frac{1}{2})$. Now $t \mapsto \rho(M_{\mathrm{SAGA}}(n, t))$ is continuous on $(0, \infty)$ and $\frac{1}{2} < t^\star_{\mathrm{SAGA}}(n)$. If $\rho(M_{\mathrm{SAGA}}(n, t_1)) \ge 1$ for some $t_1 \in (0, t^\star_{\mathrm{SAGA}}(n))$, then by the Intermediate Value Theorem there exists $t_0 \in [\frac{1}{2}, t_1] \subset (0, t^\star_{\mathrm{SAGA}}(n))$ with $\rho(M_{\mathrm{SAGA}}(n, t_0)) = 1$; because $\mathcal{M}_{\mathrm{SAGA}}(t_0)$ preserves the proper cone $\mathcal{S}_+^2$, the Krein–Rutman / Perron–Frobenius theorem forces $\lambda = 1$ to be an eigenvalue of $M_{\mathrm{SAGA}}(n, t_0)$, hence $\det(I - M_{\mathrm{SAGA}}(n, t_0)) = 0$, contradicting $\det(I - M_{\mathrm{SAGA}}(n, t)) > 0$ on $(0, t^\star_{\mathrm{SAGA}}(n))$. Therefore $\rho(M_{\mathrm{SAGA}}(n, t)) < 1$ (exponential $L^2$ convergence) for all $0 < t < t^\star_{\mathrm{SAGA}}(n)$.
2. **Exact boundary ($t = t^\star_{\mathrm{SAGA}}(n)$):** Continuity from $(0, t^\star_{\mathrm{SAGA}}(n))$ gives $\rho(M_{\mathrm{SAGA}}(n, t^\star_{\mathrm{SAGA}}(n))) \le 1$, while $\det(I - M_{\mathrm{SAGA}}(n, t^\star_{\mathrm{SAGA}}(n))) = 0$ exhibits eigenvalue $1$, so $\rho(M_{\mathrm{SAGA}}(n, t^\star_{\mathrm{SAGA}}(n))) = 1$. Moreover, direct matrix multiplication (verified symbolically in $\mathbb{Q}[p, t]$ in `verify.py`) yields the exact identity
   $$
   \bigl(I - M_{\mathrm{SAGA}}(n, t)\bigr)
   \begin{pmatrix} 1 - q t \\ 1 - (1 + q) t \\ 1 - q t \end{pmatrix}
   = \begin{pmatrix} \frac{t\, Q_n(t)}{n^3} \\ 0 \\ 0 \end{pmatrix}.
   $$
   At $t = t^\star := t^\star_{\mathrm{SAGA}}(n) \in (\frac{1}{2}, 1)$, we have $Q_n(t^\star) = 0$ and $1 - q t^\star > 0$, so $X^\star_{\mathrm{SAGA}}(n) := \bigl(\begin{smallmatrix} 1 & v_1^\star \\ v_1^\star & 1 \end{smallmatrix}\bigr)$ with $v_1^\star := \frac{1 - (1 + q)t^\star}{1 - q t^\star}$ satisfies $\mathcal{M}_{\mathrm{SAGA}}(t^\star)[X^\star_{\mathrm{SAGA}}(n)] = X^\star_{\mathrm{SAGA}}(n)$. To see that $X^\star_{\mathrm{SAGA}}(n) \succ 0$ (i.e., $|v_1^\star| < 1$), note that $v_1^\star < 1$ immediately from $t^\star > 0$, while $v_1^\star > -1 \iff t^\star < \frac{2}{1 + 2q} = \frac{2n}{3n - 2}$, which holds for every $n \ge 2$ because
   $$
   Q_n\Bigl(\frac{2n}{3n - 2}\Bigr) = -\frac{2 n^3 (n - 1)}{(3n - 2)^2} < 0
   $$
   and $Q_n$ is strictly decreasing on $(0, \infty)$. Finally, for any nonzero deterministic start $u = (x^0, z^0)^\top \neq (0, 0)$ and $t = t^\star$, the two 1-step outcomes have exact determinant
   $$
   \det\bigl[A_1^{\mathrm{SAGA}} u,\; A_2 u\bigr] = \bigl((1 - t) x^0 + q t z^0\bigr) z^0 - x^0(x^0 - p t z^0) = (z^0 - x^0)(x^0 + q t z^0).
   $$
   - If $x^0 \neq z^0$ and $x^0 \neq -q t z^0$, then $\det[A_1^{\mathrm{SAGA}} u, A_2 u] \neq 0$, so $X^1 \succ 0$ and hence $X^2 = \mathcal{M}_{\mathrm{SAGA}}(t)[X^1] \succ 0$.
   - If $x^0 = z^0 \neq 0$, both 1-step outcomes equal $u' = ((1 - pt)x^0, x^0)^\top$, where $\det[A_1^{\mathrm{SAGA}} u', A_2 u'] = p t(1 + (q - p)t)(x^0)^2 > 0$ (since $q \ge p$ for $n \ge 2$), giving $X^2 \succ 0$.
   - If $x^0 = -q t z^0$ ($z^0 \neq 0$), then $u' := A_2 u = (-t z^0, z^0)^\top$ (reached with probability $q > 0$) gives $\det[A_1^{\mathrm{SAGA}} u', A_2 u'] = -p t(1 + t)(z^0)^2 < 0$, so $X^2 \succ 0$.

   In every case $X^2 \succ 0$, so $X^2 \succeq \varepsilon X^\star_{\mathrm{SAGA}}(n)$ for some $\varepsilon > 0$; cone-monotonicity and invariance yield $X^{k+2} \succeq \varepsilon X^\star_{\mathrm{SAGA}}(n)$ and hence $\mathbb{E}[(x^{k+2})^2] \ge \varepsilon > 0$ for all $k \ge 0$. Moreover, $\mathbb{E}[(x^1)^2] > 0$ for every nonzero $(x^0, z^0)$, since the linear forms $(1 - t)x^0 + q t z^0$ and $x^0 - p t z^0$ have determinant $-t(1 - p t) < 0$ (as $p t < \frac{1}{2}$). Hence $\mathbb{E}[g(x^k) - g(x^\star)] = \frac{L}{2n}\mathbb{E}[(x^k)^2]$ stays uniformly bounded away from $0$ for all $k \ge 1$.
3. **Supercritical ($t > t^\star_{\mathrm{SAGA}}(n)$):** Here $\det(I - M_{\mathrm{SAGA}}(n, t)) < 0$, so $\rho(M_{\mathrm{SAGA}}(n, t)) > 1$, and by the exact same cone-monotonicity argument as in Theorem 4(a):
   - from cold start $(1, 0)$, the 1-step moment matrix has $\det(X^1) = \frac{n-1}{n^2} > 0$, so $X^1 \succ 0$;
   - from full-gradient start $(1, 1)$, letting $c := \frac{t}{n}$, both 1-step outcomes equal $(1 - c, 1)^\top$, and the two 2-step support vectors $v_1 = A_1^{\mathrm{SAGA}}(1 - c, 1)^\top = (1 - 2c + tc, 1 - c)^\top$ and $v_2 = A_2(1 - c, 1)^\top = (1 - 2c, 1)^\top$ have exact determinant
     $$
     \det[v_1,\; v_2] = (1 - 2c + tc) - (1 - 2c)(1 - c) = c(1 + t - 2c) = \frac{t}{n}\Bigl(1 + \frac{n - 2}{n} t\Bigr) > 0
     $$
     for **every $n \ge 2$ and every $t > 0$** (including $t = n$, where $c = 1$ gives $\det[v_1, v_2] = n - 1 > 0$), so $X^2 \succ 0$ unconditionally!
   Hence $\mathbb{E}[(x^k)^2] \to +\infty$ exponentially fast from both initializations.

Taking $n \to \infty$ gives $\sqrt{\frac{10n-9}{2n-1}} \to \sqrt{5}$, proving (37)–(38) and the universal lower bound $\liminf_{n\to\infty} \alpha^\star_{\mathrm{SAG,univ}}(n)/\alpha^\star_{\mathrm{SAGA,univ}}(n) \ge \varphi$.

**(b)** At the first refresh iteration $k = \sigma_1$ ($i_{\sigma_1} = 1$), the post-refresh state at $\tau_1 = \sigma_1 + 1$ satisfies $z^{\tau_1} = x^{\sigma_1}$ and $x^{\tau_1} = (1 - \frac{t}{n}) z^{\tau_1}$. Inductively, between the $r$-th post-refresh time $\tau_r$ and the $(r+1)$-th refresh iteration $\sigma_{r+1} = \tau_r + T_r - 1$, there are $T_r - 1$ non-refresh steps ($i_k \neq 1$), each holding $z$ fixed at $z^{\tau_r}$ and decrementing $x$ by $\frac{t}{n} z^{\tau_r}$. Hence for every $0 \le j \le T_r - 1$,
$$
z^{\tau_r + j} = z^{\tau_r}, \qquad x^{\tau_r + j} = \Bigl(1 - (j + 1)\frac{t}{n}\Bigr) z^{\tau_r}.
$$
At $k = \sigma_{r+1} = \tau_r + T_r - 1$, sampling $i_k = 1$ yields $z^{\tau_{r+1}} = x^{\sigma_{r+1}} = (1 - T_r \frac{t}{n}) z^{\tau_r} = R_r z^{\tau_r}$ and $x^{\tau_{r+1}} = (1 - \frac{t}{n}) z^{\tau_{r+1}}$. Because $i_k$ are i.i.d., $T_1, T_2, \dots \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Geom}_1(1/n)$ are independent of $\mathcal{F}_{\tau_1}$, and $z^{\tau_{m+1}} = (\prod_{r=1}^m R_r) z^{\tau_1}$ for all $m \ge 0$.

For $T \sim \mathrm{Geom}_1(1/n)$ with $q := 1 - \frac{1}{n}$, we have $\mathbb{P}(T = k) = \frac{1}{n} q^{k-1}$ ($k \ge 1$), $\mathbb{E}[T] = n$, and $\mathbb{E}[T^2] = n(2n - 1)$, giving immediately $\mathbb{E}[R_1^2] = 1 - 2t + \frac{2n-1}{n} t^2$. For $\mathbb{E}[|R_1|]$, let $m = \lfloor n/t \rfloor$. Since $1 - \frac{kt}{n} \ge 0$ for $1 \le k \le m$ and $1 - \frac{kt}{n} < 0$ for $k \ge m + 1$,
$$
\begin{aligned}
\mathbb{E}\bigl[|1 - T \tfrac{t}{n}|\bigr]
&= \mathbb{E}\bigl[T \tfrac{t}{n} - 1\bigr] + 2\sum_{k=1}^m \frac{1}{n} q^{k-1}\Bigl(1 - \frac{kt}{n}\Bigr) \\
&= (t - 1) + 2\Bigl((1 - q^m) - t\bigl(1 - q^m - \frac{m}{n} q^m\bigr)\Bigr) \\
&= 1 - t + 2 q^m \Bigl(t - 1 + \frac{m t}{n}\Bigr),
\end{aligned}
$$
using the exact finite geometric-series identities $\sum_{k=1}^m \frac{1}{n} q^{k-1} = 1 - q^m$ and $\sum_{k=1}^m \frac{k}{n^2} q^{k-1} = 1 - q^m - \frac{m}{n} q^m$. As $n \to \infty$, $m t / n \to 1$ and $q^m = (1 - \frac{1}{n})^{\lfloor n/t \rfloor} \to e^{-1/t}$, giving $1 - t + 2t e^{-1/t}$, which equals $1$ uniquely at $2 e^{-1/t} = 1 \iff t = \frac{1}{\ln 2}$.

To prove $\mathbb{E}[|R_1|] < 1$ at $t = \frac{7}{5}$ for **every** integer $n \ge 4$: since $\frac{m t}{n} \le 1$, we have $t - 1 + \frac{mt}{n} \le t = \frac{7}{5}$, so $\mathbb{E}[|R_1|] \le 1 - t + 2 t q^m = 1 - t(1 - 2 q^m)$. Thus it suffices that $q^m < \frac{1}{2}$, i.e., $(1 - \frac{1}{n})^{\lfloor 5n/7 \rfloor} < \frac{1}{2}$. For $4 \le n \le 49$, $\mathbb{E}[|R_1|] < 1$ holds by direct exact rational evaluation in `verify.py`. For all $n \ge 50$, since $1 - \frac{1}{n} < e^{-1/n}$ and $m = \lfloor \frac{5n}{7} \rfloor > \frac{5n}{7} - 1$, we have $\frac{m}{n} > \frac{5}{7} - \frac{1}{50} = \frac{243}{350}$, and by the elementary Taylor lower bound $e^x > 1 + x + \frac{x^2}{2} + \frac{x^3}{6} + \frac{x^4}{24}$ evaluated at $x = \frac{243}{350}$ (which exceeds $2$ strictly in exact rational arithmetic, verified in `verify.py`), $(1 - \frac{1}{n})^m < e^{-m/n} < e^{-243/350} < \frac{1}{2}$, hence $\mathbb{E}[|R_1|] < 1$ for every $n \ge 4$. Meanwhile, $t = \frac{7}{5} > \frac{8}{7} \ge \frac{2n}{2n-1}$ for all $n \ge 4$, so $\mathbb{E}[R_1^2] > 1$.

Finally, we deduce exponential almost-sure convergence in **iteration time $k$** whenever $\eta := \mathbb{E}[|R_1|] < 1$, handling zero multipliers ($\frac{n}{t} \in \mathbb{Z}_{\ge 1}$) without ever taking $\log 0$:
- First, note that whenever $d := \frac{n}{t} \in \mathbb{Z}_{\ge 1}$, we have $\mathbb{P}(R_r = 0) = \mathbb{P}(T_r = d) = \frac{1}{n}(1 - \frac{1}{n})^{d-1} > 0$, so by independence $\mathbb{P}(\forall r \le m,\, R_r \neq 0) = (1 - \mathbb{P}(T_1 = d))^m \to 0$; hence almost surely there exists a finite $r^\star$ with $R_{r^\star} = 0$, giving $z^{\tau_{r^\star+1}} = 0$ and exact finite-time absorption $x^k = z^k = 0$ for all $k \ge \tau_{r^\star+1}$.
- In full generality (covering both zero and nonzero multipliers uniformly whenever $\eta = \mathbb{E}[|R_1|] \in (0, 1)$), fix any $\gamma \in (\eta, 1)$. Since $z^{\tau_1} = x^0 - \sigma_1 \frac{t}{n} z^0$ has finite first moment $\mathbb{E}[|z^{\tau_1}|] \le |x^0| + (n - 1)\frac{t}{n}|z^0| < \infty$ and $R_1, R_2, \dots$ are i.i.d. and independent of $\mathcal{F}_{\tau_1}$, we have $\mathbb{E}[|z^{\tau_{m+1}}|] = \eta^m \mathbb{E}[|z^{\tau_1}|]$ for every $m \ge 0$. By Markov's inequality,
  $$
  \sum_{m=1}^{\infty} \mathbb{P}\bigl(|z^{\tau_{m+1}}| > \gamma^m\bigr) \le \mathbb{E}\bigl[|z^{\tau_1}|\bigr]\sum_{m=1}^{\infty} \Bigl(\frac{\eta}{\gamma}\Bigr)^m < \infty,
  $$
  and $\sum_{m=1}^{\infty} \mathbb{P}(T_{m+1} > m) = \sum_{m=1}^{\infty} (1 - \frac{1}{n})^m < \infty$. By the first Borel–Cantelli lemma, almost surely there exists $M_0(\omega) < \infty$ such that for all $m \ge M_0(\omega)$ and every intermediate iteration $k \in [\tau_{m+1}, \tau_{m+2} - 1]$:
  $$
  |x^k| \le \Bigl(1 + T_{m+1}\frac{t}{n}\Bigr) |z^{\tau_{m+1}}| \le \Bigl(1 + m \frac{t}{n}\Bigr) \gamma^m.
  $$
  For every $k \ge \tau_1$, let $m(k) \ge 0$ be the unique renewal index satisfying $\tau_{m(k)+1} \le k < \tau_{m(k)+2}$. Since $\tau_{m+1} = \tau_1 + \sum_{r=1}^m T_r$ with $\mathbb{E}[T_1] = n$, the Strong Law of Large Numbers gives $\frac{\tau_{m+1}}{m} \to n$ and $\frac{\tau_{m+2}}{m} \to n$ almost surely, whence $\frac{m(k)}{k} \to \frac{1}{n}$ almost surely as $k \to \infty$. Consequently, almost surely,
  $$
  \limsup_{k \to \infty} \frac{1}{k}\log |x^k|
  \le \limsup_{k \to \infty} \frac{m(k)}{k}\Bigl(\log \gamma + \frac{\log(1 + m(k)\frac{t}{n})}{m(k)}\Bigr)
  = \frac{\log \gamma}{n} < 0.
  $$
  Taking a countable sequence $\gamma \downarrow \eta = \mathbb{E}[|R_1|]$ yields $\limsup_{k \to \infty} \frac{1}{k}\log|x^k| \le \frac{\log\mathbb{E}[|R_1|]}{n} < 0$ almost surely (with the convention $\log 0 = -\infty$). $\square$
