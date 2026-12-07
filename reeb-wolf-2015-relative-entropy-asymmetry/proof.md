# Affirmative Resolution of Conjecture 12 of Reeb and Wolf (2015): Strict Asymmetry of the Tight Relative-Entropy Bound, Dual Rényi Extremal Dominance, and the Exact State-Swap Breakdown Threshold

## Abstract

In their 2015 *IEEE Transactions on Information Theory* paper *"Tight Bound on Relative Entropy by Entropy Difference"* (Vol. 61, No. 3, pp. 1458–1473; `arXiv:1304.0036v3`), David Reeb and Michael M. Wolf proved that for all $d$-dimensional classical or quantum states $\sigma, \rho$ ($2 \le d < \infty$) with entropy difference $\Delta = S(\sigma) - S(\rho) \in [-\log d, \log d]$, the relative entropy satisfies the tight lower bound $D(\sigma \| \rho) \ge M(\Delta, d)$, where
$$M(\Delta, d) := \min_{0 \le s, r \le (d-1)/d} \Big\{ D_2(s \| r) \;:\; H(s) - H(r) + (s - r)\log(d - 1) = \Delta \Big\}.$$
In Section 3.2.1 (p. 14 of `arXiv:1304.0036v3`), they formulated **Conjecture 12**: for every $d \ge 2$ and every $\Delta \in [0, \log d]$, $M(\Delta, d) \ge M(-\Delta, d)$, noting that numerical plots support the inequality whereas the naive state-swap $D_2(s \| r) \ge D_2(r \| s)$ fails at $(d, \Delta) = (1000, 6)$ (`arXiv:1304.0036v3`, p. 15).

We completely resolve Conjecture 12 in the affirmative, establishing the **strict** inequality
$$M(\Delta, d) > M(-\Delta, d) \qquad \text{for all real } d > 1 \text{ and all } \Delta \in (0, \log d],$$
with equality on $[0, \log d]$ if and only if $\Delta = 0$ (Theorem 1). Our proof is completely self-contained and proceeds in Fenchel–Legendre dual space:
1. We evaluate the exact convex conjugate $M^*(\lambda, d)$ in closed form for all $\lambda \in \mathbb{R}$, uncover a unified positive-weight integral representation for both $M^*(+\lambda, d)$ and $M^*(-\lambda, d)$ (including across the piecewise transition $\lambda = -1$), prove global strict unimodality of both dual objectives via two exact reciprocal/cancellation identities, and establish exact biconjugation $M = M^{**}$ and convexity of $M(\cdot, d)$ without relying on the proof sketch in Reeb and Wolf's Section 4.2.
2. We prove a **Two-Branch Coupling Lemma** (Lemma 3.1) for any strictly positive, even, unimodal integrable kernel $\rho$ with $\psi''(t) = \rho(t - D)$, coupling any positive-slope parameter $a > 0$ to $\tilde{a} = a$ when the interval midpoint $m = (1 + \frac{\lambda}{2})a \ge D$ (Branch 1) and to the reflection $\tilde{a} = 2D - (1+\lambda)a$ when $m < D$ (Branch 2, where the reflected weight difference collapses identically to $2\lambda(s - D)$). This yields global strict dual dominance $M^*(-\lambda, d) > M^*(+\lambda, d)$ for all $\lambda > 0$.
3. Translating strict dual dominance back to state space yields an **exact Rényi entropy extremal asymmetry** (Theorem 2): for every integer $d \ge 2$ and every conjugate pair $\frac{1}{\alpha} + \frac{1}{\beta} = 2$ ($\frac{1}{2} < \alpha < 1 < \beta < \infty$),
   $$\sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(S_\alpha(\rho) - S(\rho)\big) \;<\; \sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(S(\rho) - S_\beta(\rho)\big),$$
   along with the min-entropy counterpart for $\alpha \in (0, \frac{1}{2}]$.
4. Theorem 1 immediately establishes all three information-theoretic bounds left conditional on Conjecture 12 in Reeb and Wolf (Sections 3.2.1–3.2.2): tight unsigned relative-entropy bounds, universal coding minimax redundancy, classical Shannon channel capacity (and the Holevo quantity), and classical binary Chernoff information, with strict improvement whenever $S_{\max} > S_{\min}$ (Theorem 3).
5. Finally, we prove that the seam $m = D$ of our two-branch coupling is **geometrically identical** to the naive state-swap boundary $s_+ + r_+ = 1$, yielding the exact closed-form threshold
   $$D_{\mathrm{crit}} := \min_{x > 0} \frac{x(\sinh x + x)}{\sinh x - x} \approx 5.3572356486, \qquad d_{\mathrm{crit}} := 1 + e^{D_{\mathrm{crit}}} \approx 213.137712.$$
   Naive state-swap holds globally for every integer $2 \le d \le 213$ and fails on a nonempty open interval of $\Delta \in (0, \log d)$ for every integer $d \ge 214$ (Theorem 4(a)). Moreover, neither branch of the coupling lemma suffices alone: Branch 1 fails even at true dual maximizers $a_+^*(\lambda, d)$ (e.g., $(d, \lambda) = (1000, 5)$ and $(10000, 1)$), while Branch 2 fails for $m > D$ (Theorem 4(b)).

The standalone pure Python 3 standard-library verifier (`verify.py`, using exact rational interval arithmetic with zero floating-point operations, zero `assert` statements, and zero tolerance slack) independently machine-certifies the exact algebraic identities, the exact integer state-swap breakdown threshold $d_{\min} = 214$ and exact $(d = 1000, \Delta = 6)$ state-swap failure, both branch-necessity witnesses, sampled finite instances of Theorems 1–3 (including certified upper and lower bounds for Theorem 3), and strict negative controls.

---

## 1. Setup, Notation, and Preliminaries

Throughout this manuscript, $\log$ denotes the natural logarithm. For $x \in [0, 1]$, the binary entropy is
$$H(x) := -x \log x - (1 - x)\log(1 - x)$$
with the standard continuity convention $0 \log 0 := 0$. For $s, r \in [0, 1]$, the binary relative entropy (Kullback–Leibler divergence) is
$$D_2(s \| r) := s \log\frac{s}{r} + (1 - s)\log\frac{1 - s}{1 - r} \in [0, +\infty],$$
with $0 \log(0/y) := 0$ for all $y \in [0, 1]$, $D_2(s \| 0) := +\infty$ for $s > 0$, and $D_2(s \| 1) := +\infty$ for $s < 1$.

Fix any real number $d > 1$ (in particular any integer dimension $d \ge 2$) and set
$$D := \log(d - 1) \in \mathbb{R}, \qquad s_{\max}(d) := \frac{d - 1}{d} \in (0, 1).$$
Note that $D \ge 0$ when $d \ge 2$ (with $D = 0$ at $d = 2$) and $D < 0$ when $d \in (1, 2)$. Define
$$g_d(x) := H(x) + x D \qquad \text{for } x \in [0, s_{\max}(d)].$$
Since $g_d'(x) = \log\frac{1 - x}{x} + D = \log\frac{(1 - x)(d - 1)}{x} > 0$ on $(0, s_{\max}(d))$ and $g_d'(s_{\max}(d)) = 0$, the function $g_d$ is continuous, strictly concave, and strictly increasing from $g_d(0) = 0$ to $g_d(s_{\max}(d)) = \log d$, so $g_d : [0, s_{\max}(d)] \to [0, \log d]$ is a homeomorphism.

Following Reeb and Wolf (2015, Eq. (6)), define $M(\cdot, d) : [-\log d, \log d] \to [0, +\infty]$ by
$$M(\Delta, d) := \min_{0 \le s, r \le s_{\max}(d)} \Big\{ D_2(s \| r) \;:\; g_d(s) - g_d(r) = \Delta \Big\}, \tag{1.1}$$
and extend $M(\Delta, d) := +\infty$ for $\Delta \notin [-\log d, \log d]$. For integer $d \ge 2$, $\mathcal{D}(\mathbb{C}^d)$ denotes the set of $d$-dimensional density operators (positive semidefinite matrices of trace $1$), $S(\rho) := -\operatorname{tr}(\rho \log \rho)$ is the von Neumann (or Shannon) entropy, and $D(\sigma \| \rho) := \operatorname{tr}(\sigma(\log \sigma - \log \rho))$ (with $+\infty$ if $\operatorname{supp}\sigma \not\subseteq \operatorname{supp}\rho$) is the relative entropy. By Reeb and Wolf (2015, Theorem 1), for all integer $d \ge 2$ and all $\Delta \in [-\log d, \log d]$,
$$\min_{\substack{\sigma, \rho \in \mathcal{D}(\mathbb{C}^d) \\ S(\sigma) - S(\rho) = \Delta}} D(\sigma \| \rho) \;=\; M(\Delta, d), \tag{1.2}$$
attained by commuting states $\sigma = \operatorname{diag}(1-s, \frac{s}{d-1}, \dots, \frac{s}{d-1})$ and $\rho = \operatorname{diag}(1-r, \frac{r}{d-1}, \dots, \frac{r}{d-1})$.

### Lemma 1.1 (Attainment, Continuity, and Boundary Values of $M(\cdot, d)$)
*For every real $d > 1$, the minimum in (1.1) is attained for every $\Delta \in [-\log d, \log d]$. Moreover:*
1. *$M(0, d) = 0$, $M(-\log d, d) = \log d$, $M(\log d, d) = +\infty$, and $0 < M(\Delta, d) < +\infty$ for every $\Delta \in [-\log d, \log d) \setminus \{0\}$.*
2. *$M(\cdot, d)$ is continuous on $[-\log d, \log d)$ and $\lim_{\Delta \uparrow \log d} M(\Delta, d) = +\infty$.*

**Proof.**
*Attainment and lower semicontinuity.* For each $\Delta \in [-\log d, \log d]$, the feasible set $K(\Delta) := \{(s, r) \in [0, s_{\max}(d)]^2 : g_d(s) - g_d(r) = \Delta\}$ is nonempty and compact. Since $(s, r) \mapsto D_2(s \| r)$ is lower semicontinuous on $[0, 1]^2$, the infimum in (1.1) is attained on $K(\Delta)$, and $M(\cdot, d)$ is lower semicontinuous on $[-\log d, \log d]$: if $\Delta_n \to \Delta$ and $(s_n, r_n) \in K(\Delta_n)$ attains $M(\Delta_n, d)$, any limit point $(s, r)$ lies in $K(\Delta)$ and satisfies $M(\Delta, d) \le D_2(s \| r) \le \liminf_n M(\Delta_n, d)$.

*Values and positivity.* At $\Delta = 0$, $(s, r) = (\frac{s_{\max}(d)}{2}, \frac{s_{\max}(d)}{2})$ gives $M(0, d) = 0$. For $\Delta \neq 0$, every $(s, r) \in K(\Delta)$ has $s \neq r$, so $D_2(s \| r) > 0$, hence $M(\Delta, d) > 0$. At $\Delta = -\log d$, the unique feasible pair is $(s, r) = (0, s_{\max}(d))$, giving $M(-\log d, d) = -\log(1 - s_{\max}(d)) = \log d$. At $\Delta = \log d$, the unique feasible pair is $(s, r) = (s_{\max}(d), 0)$, giving $M(\log d, d) = +\infty$. By lower semicontinuity, $\liminf_{\Delta \uparrow \log d} M(\Delta, d) \ge M(\log d, d) = +\infty$. For $\Delta \in [-\log d, \log d)$, choosing $r = s_{\max}(d) > 0$ and $s = g_d^{-1}(\log d + \Delta)$ if $\Delta \le 0$, or $s = s_{\max}(d)$ and $r = g_d^{-1}(\log d - \Delta) > 0$ if $\Delta \in (0, \log d)$, gives a feasible pair with $r \in (0, s_{\max}(d)]$ and thus $M(\Delta, d) < +\infty$.

*Upper semicontinuity on $[-\log d, \log d)$.* Fix $\Delta \in [-\log d, \log d)$. Choose a minimizer $(s_0, r_0) \in K(\Delta)$ with $r_0 \in (0, s_{\max}(d)]$: for $\Delta = 0$ take $s_0 = r_0 = \frac{s_{\max}(d)}{2} > 0$; for $\Delta \neq 0$, any minimizer satisfies $D_2(s_0 \| r_0) = M(\Delta, d) < +\infty$, which forces $r_0 > 0$ (since $r_0 = 0$ and $D_2(s_0 \| 0) < +\infty$ would force $s_0 = 0$ and hence $\Delta = 0$). Let $\Delta_n \to \Delta$ in $[-\log d, \log d)$. Define $(u_n, v_n) \in [0, \log d]^2$ with $u_n - v_n = \Delta_n$ by:
- If $\Delta_n \ge \Delta$: $u_n := \min(\log d, g_d(s_0) + \Delta_n - \Delta)$ and $v_n := u_n - \Delta_n$. Since $\Delta_n < \log d$ and $g_d(s_0) - \Delta = g_d(r_0) > 0$, we have $u_n \in [0, \log d]$ and $v_n \in (0, \log d]$.
- If $\Delta_n < \Delta$: $v_n := \min(\log d, g_d(r_0) + \Delta - \Delta_n)$ and $u_n := v_n + \Delta_n$. Since $\Delta_n \ge -\log d$, we have $v_n \in (0, \log d]$ and $u_n \in [0, \log d]$.

In both cases $(u_n, v_n) \to (g_d(s_0), g_d(r_0))$, so $(s_n, r_n) := (g_d^{-1}(u_n), g_d^{-1}(v_n)) \in K(\Delta_n)$ converges to $(s_0, r_0)$. Because $r_0 \in (0, s_{\max}(d)] \subset (0, 1)$ (specifically $1 - r_0 \ge 1/d > 0$), $D_2$ is continuous at $(s_0, r_0)$, giving
$$\limsup_{n \to \infty} M(\Delta_n, d) \le \lim_{n \to \infty} D_2(s_n \| r_n) = D_2(s_0 \| r_0) = M(\Delta, d).$$
Combining upper and lower semicontinuity establishes continuity on $[-\log d, \log d)$. $\square$

### Lemma 1.2 (Exponential-Family Parameterization and Kernel Symmetry)
*Fix real $d > 1$ with $D = \log(d - 1) \in \mathbb{R}$, and define on $\mathbb{R}$:*
$$\psi(t) := \log(1 + e^{D - t}), \qquad r(t) := -\psi'(t) = \frac{1}{1 + e^{t - D}}, \qquad \rho(x) := \frac{1}{4\cosh^2(x/2)} = \frac{e^x}{(1 + e^x)^2}. \tag{1.3}$$
*Then:*
1. *$r : [0, \infty) \to (0, s_{\max}(d)]$ is a strictly decreasing $C^\infty$ bijection, with $r(0) = s_{\max}(d)$, $\lim_{t \to \infty} r(t) = 0$, and inverse $t(r) = D + \log\frac{1 - r}{r} = g_d'(r)$.*
2. *For every $t \ge 0$,*
   $$g_d(r(t)) = \psi(t) - t\psi'(t) = \psi(t) + t r(t), \qquad \psi''(t) = r(t)\big(1 - r(t)\big) = \rho(t - D). \tag{1.4}$$
3. *The kernel $\rho : \mathbb{R} \to (0, \frac{1}{4}]$ is strictly positive, even ($\rho(-x) = \rho(x)$), strictly decreasing on $[0, \infty)$, and satisfies $\psi''(2D - t) = \psi''(t)$ for all $t \in \mathbb{R}$.*
4. *For all $t \ge 0$, $\psi(t) = \int_t^\infty (u - t)\psi''(u)\,du$, and the variance-maximizing constant*
   $$N(d) := \sup_{t \ge 0} t^2 \psi''(t) = \max_{0 < r \le s_{\max}(d)} r(1 - r)\left(D + \log\frac{1 - r}{r}\right)^2 \tag{1.5}$$
   *is finite and strictly positive (and for $d \ge 2$ coincides with Reeb and Wolf Eq. (7), $\max_{0 < r < 1/2} r(1-r)(\log\frac{1-r}{r}(d-1))^2$).*

**Proof.** Direct differentiation gives $\psi'(t) = -\frac{e^{D-t}}{1+e^{D-t}} = -\frac{1}{1+e^{t-D}} = -r(t)$ and $\psi''(t) = r(t)(1-r(t)) = \frac{e^{t-D}}{(1+e^{t-D})^2} = \rho(t-D)$. Since $1 - r(t) = \frac{1}{1+e^{D-t}} = e^{-\psi(t)}$ and $\frac{1-r(t)}{r(t)} = e^{t-D}$, we have
$$g_d(r(t)) = r(t)\log\frac{1 - r(t)}{r(t)} - \log(1 - r(t)) + r(t) D = r(t)(t - D) + \psi(t) + r(t) D = \psi(t) + t r(t) = \psi(t) - t\psi'(t).$$
Evenness and monotonicity of $\rho$ follow from $\cosh(x/2) = \cosh(-x/2)$ being strictly increasing on $[0, \infty)$, giving $\psi''(2D - t) = \rho(D - t) = \rho(t - D) = \psi''(t)$. Integrating by parts twice using $\psi(u) = O(e^{-u})$ and $u\psi'(u) = O(u e^{-u})$ as $u \to \infty$ gives $\int_t^\infty (u - t)\psi''(u)\,du = [(u-t)\psi'(u)]_t^\infty - \int_t^\infty \psi'(u)\,du = \psi(t)$. Finally, for $d \ge 2$ ($D \ge 0$) and any $x = t - D \in [-D, 0)$ (corresponding to $r \in (\frac{1}{2}, s_{\max}(d)]$): $0 \le D + x < D - x$ while $\rho(x) = \rho(-x)$, so $(D+x)^2\rho(x) < (D-x)^2\rho(-x)$; hence the supremum in (1.5) is achieved at $x > 0$, i.e., $r \in (0, \frac{1}{2})$. $\square$

---

## 2. Exact Fenchel–Legendre Conjugate, Global Unimodality, and Self-Contained Exact Biconjugation

Define the Fenchel–Legendre conjugate of $M(\cdot, d)$ for $\lambda \in \mathbb{R}$ by
$$M^*(\lambda, d) := \sup_{\Delta \in [-\log d, \log d]} \big\{ \lambda\Delta - M(\Delta, d) \big\} = \sup_{0 \le s, r \le s_{\max}(d)} \big\{ \lambda\big(g_d(s) - g_d(r)\big) - D_2(s \| r) \big\}. \tag{2.1}$$

### Lemma 2.1 (Closed-Form Conjugate, Unified Integral Representation, and Two-Line Proof of Lemma 14)
*Fix real $d > 1$. Then $M^*(0, d) = 0$, and for every $\lambda > 0$:*
$$M^*(+\lambda, d) = \sup_{a \ge 0} \Phi_+(a; \lambda), \qquad M^*(-\lambda, d) = \sup_{c \ge 0} \Phi_-(c; \lambda), \tag{2.2}$$
*where for all $a \ge 0$ and $c \ge 0$:*
$$\Phi_+(a; \lambda) := (1 + \lambda)\big[\psi(a) - \psi((1+\lambda)a)\big] + \lambda(1+\lambda)a\,\psi'((1+\lambda)a) = (1 + \lambda)\int_a^{(1+\lambda)a} (t - a)\psi''(t)\,dt, \tag{2.3}$$
$$\Phi_-(c; \lambda) := \begin{cases} (1 - \lambda)\!\left[\psi\!\left(\frac{c}{1-\lambda}\right) - \psi(c)\right] - \lambda c\,\psi'(c) & (0 < \lambda < 1), \\[6pt] (\lambda - 1)\psi(c) - \lambda c\,\psi'(c) & (\lambda \ge 1), \end{cases} \tag{2.4}$$
*which admits the single unified integral representation across all $\lambda > 0$:*
$$\Phi_-(c; \lambda) = \int_c^{b_-(c, \lambda)} \big(c - (1 - \lambda)t\big)\,\psi''(t)\,dt, \qquad b_-(c, \lambda) := \begin{cases} \frac{c}{1 - \lambda} & (0 < \lambda < 1), \\[4pt] +\infty & (\lambda \ge 1). \end{cases} \tag{2.5}$$
*Furthermore, for every $\lambda > -1$,*
$$0 \le M^*(\lambda, d) \le N(d)\big[(1 + \lambda)\log(1 + \lambda) - \lambda\big], \tag{2.6}$$
*which implies $(M^*)'(0, d) = 0$ and recovers Reeb and Wolf's Lemma 14 (Eq. (11)): $M(\Delta, d) \ge N(d)(e^{\Delta/N(d)} - 1 - \Delta/N(d))$ for all $\Delta \in [-\log d, \log d]$.*

**Proof.**
At $\lambda = 0$, $M^*(0, d) = -\inf_\Delta M(\Delta, d) = 0$ since $M \ge 0$ and $M(0, d) = 0$. Now fix any $\lambda \in \mathbb{R} \setminus \{0\}$. In (2.1), the boundary $r = 0$ yields finite objective only at $s = 0$, where the value is $0 \le M^*(\lambda, d)$ (attained as $r \to 0$ with $s = r$). Thus we may restrict to $r \in (0, s_{\max}(d)]$ and parameterize $r = r(\beta)$ with $\beta \in [0, \infty)$ via Lemma 1.2. For fixed $\beta \ge 0$, define on $s \in [0, s_{\max}(d)]$:
$$J_\beta(s) := \lambda g_d(s) - D_2(s \| r(\beta)) = (\lambda + 1)H(s) + \lambda D s + s\log r(\beta) + (1 - s)\log(1 - r(\beta)).$$
Using $\log(1 - r(\beta)) = -\psi(\beta)$ and $\log\frac{r(\beta)}{1 - r(\beta)} = D - \beta$, we simplify:
$$J_\beta(s) = (\lambda + 1)H(s) + s\big((\lambda + 1)D - \beta\big) - \psi(\beta), \qquad J_\beta''(s) = -\frac{\lambda + 1}{s(1 - s)}. \tag{2.7}$$

*Case 1: $\lambda > -1$.* Here $J_\beta$ is strictly concave on $[0, 1]$ with derivative
$$J_\beta'(s) = (\lambda + 1)\left(\log\frac{1 - s}{s} + D\right) - \beta.$$
The unique stationary point is $s^* = r\!\left(\frac{\beta}{1+\lambda}\right)$. Crucially, because $\beta \ge 0$ and $1 + \lambda > 0$, we have $\frac{\beta}{1+\lambda} \ge 0$ and therefore $s^* \in (0, s_{\max}(d)]$ **automatically lies inside the domain** $[0, s_{\max}(d)]$. Evaluating $J_\beta(s^*)$ via Lemma 1.2(2) ($H(s^*) + s^* D = g_d(s^*) = \psi(\frac{\beta}{1+\lambda}) + \frac{\beta}{1+\lambda} s^*$):
$$J_\beta(s^*) = (1 + \lambda)\psi\!\left(\frac{\beta}{1+\lambda}\right) - \psi(\beta).$$
Subtracting $\lambda g_d(r(\beta)) = \lambda(\psi(\beta) - \beta\psi'(\beta))$ gives
$$\max_{0 \le s \le s_{\max}(d)} \big\{\lambda(g_d(s) - g_d(r(\beta))) - D_2(s \| r(\beta))\big\} = (1+\lambda)\psi\!\left(\frac{\beta}{1+\lambda}\right) - (1+\lambda)\psi(\beta) + \lambda\beta\psi'(\beta). \tag{2.8}$$
- For $\lambda > 0$, setting $a := \frac{\beta}{1+\lambda} \ge 0$ (so $\beta = (1+\lambda)a$) in (2.8) yields $\Phi_+(a; \lambda)$ in (2.3). Integrating by parts:
  $$(1+\lambda)\int_a^{(1+\lambda)a} (t - a)\psi''(t)\,dt = (1+\lambda)\Big[(t-a)\psi'(t)\Big]_a^{(1+\lambda)a} - (1+\lambda)\int_a^{(1+\lambda)a}\psi'(t)\,dt = \lambda(1+\lambda)a\psi'((1+\lambda)a) + (1+\lambda)\big[\psi(a) - \psi((1+\lambda)a)\big].$$
- For $\lambda \in (-1, 0)$, writing $-\lambda \in (0, 1)$ in place of $\lambda$ and setting $c := \beta \ge 0$ in (2.8) yields the first line of (2.4). Integrating by parts:
  $$\int_c^{c/(1-\lambda)} \big(c - (1-\lambda)t\big)\psi''(t)\,dt = \Big[\big(c - (1-\lambda)t\big)\psi'(t)\Big]_c^{c/(1-\lambda)} + (1-\lambda)\int_c^{c/(1-\lambda)} \psi'(t)\,dt = -\lambda c\psi'(c) + (1-\lambda)\!\left[\psi\!\left(\frac{c}{1-\lambda}\right) - \psi(c)\right].$$

*Case 2: $\lambda = -\mu \le -1$ ($\mu \ge 1$).* By (2.7), $J_\beta''(s) = \frac{\mu - 1}{s(1-s)} \ge 0$, so $J_\beta$ is convex on $[0, s_{\max}(d)]$ and attains its maximum at an endpoint $s \in \{0, s_{\max}(d)\}$:
- At $s = s_{\max}(d)$, $g_d(s_{\max}(d)) - g_d(r(\beta)) = \log d - g_d(r(\beta)) \ge 0$, so $-\mu(g_d(s_{\max}(d)) - g_d(r(\beta))) - D_2(s_{\max}(d) \| r(\beta)) \le 0$.
- At $s = 0$, $J_\beta(0) - (-\mu)g_d(r(\beta)) = -\psi(\beta) + \mu(\psi(\beta) - \beta\psi'(\beta)) = (\mu - 1)\psi(\beta) - \mu\beta\psi'(\beta) \ge 0$ (since $\mu \ge 1$, $\psi > 0$, and $\psi' < 0$).

Hence $s^* = 0$ always attains the maximum, yielding the second line of (2.4) (with $c := \beta \ge 0$ and $\lambda := \mu \ge 1$). Integrating (2.5) by parts for $\lambda \ge 1$ (using $t\psi'(t) \to 0$ and $\psi(t) \to 0$ exponentially as $t \to \infty$):
$$\int_c^\infty \big(c + (\lambda - 1)t\big)\psi''(t)\,dt = \Big[\big(c + (\lambda - 1)t\big)\psi'(t)\Big]_c^\infty - (\lambda - 1)\int_c^\infty \psi'(t)\,dt = -\lambda c\psi'(c) + (\lambda - 1)\psi(c),$$
confirming the unified integral formula (2.5) for all $\lambda > 0$.

*Proof of (2.6) and Lemma 14.* By (1.5), $\psi''(t) \le \frac{N(d)}{t^2}$ for all $t > 0$. For $\lambda > 0$ and $a > 0$, substituting into (2.3) gives
$$\Phi_+(a; \lambda) \le (1+\lambda)N(d)\int_a^{(1+\lambda)a}\left(\frac{1}{t} - \frac{a}{t^2}\right)dt = N(d)\big[(1+\lambda)\log(1+\lambda) - \lambda\big].$$
For $\mu \in (0, 1)$ ($\lambda = -\mu$) and $c > 0$, substituting into (2.5) gives
$$\Phi_-(c; \mu) \le N(d)\int_c^{c/(1-\mu)}\left(\frac{c}{t^2} - \frac{1-\mu}{t}\right)dt = N(d)\big[\mu + (1-\mu)\log(1-\mu)\big] = N(d)\big[(1+\lambda)\log(1+\lambda) - \lambda\big].$$
Since $(1+\lambda)\log(1+\lambda) - \lambda = \frac{1}{2}\lambda^2 + O(\lambda^3)$ as $\lambda \to 0$, (2.6) forces $\lim_{\lambda \to 0} M^*(\lambda, d)/\lambda = 0$, i.e., $(M^*)'(0, d) = 0$. Finally, by Fenchel–Young and (2.6), for every $\Delta \in [-\log d, \log d]$:
$$M(\Delta, d) \ge \sup_{\lambda > -1}\Big\{\lambda\Delta - N(d)\big[(1+\lambda)\log(1+\lambda) - \lambda\big]\Big\} = N(d)\!\left(e^{\Delta/N(d)} - 1 - \frac{\Delta}{N(d)}\right),$$
attained at $1 + \lambda = e^{\Delta/N(d)} > 0$. $\square$

### Lemma 2.2 (Global Strict Unimodality of $\Phi_\pm$ and $C^1$ Differentiability of $M^*(\cdot, d)$)
*Fix real $d > 1$.*
1. *For every $\lambda > 0$, $\Phi_+(\cdot; \lambda)$ has a unique critical point $a_+^*(\lambda, d) \in (0, \infty)$; it is strictly increasing on $[0, a_+^*(\lambda, d)]$ and strictly decreasing on $[a_+^*(\lambda, d), \infty)$, with $M^*(\lambda, d) = \Phi_+(a_+^*(\lambda, d); \lambda)$.*
2. *For every $\mu > 0$, $\Phi_-(\cdot; \mu)$ has a unique critical point $c_-^*(\mu, d) \in (0, \infty)$; it is strictly increasing on $[0, c_-^*(\mu, d)]$ and strictly decreasing on $[c_-^*(\mu, d), \infty)$, with $M^*(-\mu, d) = \Phi_-(c_-^*(\mu, d); \mu)$.*
3. *$M^*(\cdot, d)$ is continuously differentiable on all of $\mathbb{R}$.*

**Proof.**
*Part 2 ($\Phi_-$ for $\mu \ge 1$).* Differentiating (2.4) for $\mu \ge 1$ gives
$$\frac{\partial \Phi_-}{\partial c}(c; \mu) = (\mu - 1)\psi'(c) - \mu\psi'(c) - \mu c\psi''(c) = r(c)\big[1 - \mu c(1 - r(c))\big]. \tag{2.9}$$
Since $r(c) > 0$ and $c(1 - r(c)) = \frac{c}{1 + e^{D - c}}$ is strictly increasing from $0$ (at $c = 0$) to $+\infty$ (as $c \to \infty$), $\frac{\partial \Phi_-}{\partial c}(c; \mu)$ changes sign from $+$ to $-$ at a unique root $c_-^*(\mu, d) \in (0, \infty)$.

*Part 2 ($\Phi_-$ for $0 < \mu < 1$).* Set $p := \frac{1}{1 - \mu} > 1$ (so $\mu = \frac{p - 1}{p}$). Differentiating (2.4) gives
$$\frac{\partial \Phi_-}{\partial c}(c; \mu) = \psi'(pc) - \psi'(c) - \mu c\psi''(c) = r(c) - r(pc) - \frac{p - 1}{p} c\,r(c)\big(1 - r(c)\big).$$
Write $u := e^{c - D} > 0$ and $v := e^{(p - 1)c} > 1$, so $r(c) = \frac{1}{1+u}$, $r(pc) = \frac{1}{1 + uv}$, and $r(c) - r(pc) = \frac{u(v - 1)}{(1+u)(1+uv)}$. Factoring out $\frac{u}{(1+u)^2} = r(c)(1-r(c)) > 0$:
$$\frac{\partial \Phi_-}{\partial c}(c; \mu) = r(c)(1 - r(c))\left[\frac{(1 + u)(v - 1)}{1 + uv} - \frac{p - 1}{p} c\right].$$
Using the exact reciprocal identity
$$\frac{1 + uv}{(1 + u)(v - 1)} = \frac{(1 + u) + u(v - 1)}{(1 + u)(v - 1)} = \frac{1}{v - 1} + \frac{u}{1 + u} = \frac{1}{e^{(p-1)c} - 1} + \big(1 - r(c)\big), \tag{2.10}$$
the sign of $\frac{\partial \Phi_-}{\partial c}(c; \mu)$ on $(0, \infty)$ is the sign of $\frac{p}{p-1} - G(c)$, where
$$G(c) := \frac{c}{e^{(p-1)c} - 1} + c\,q(c), \qquad q(c) := 1 - r(c) = \frac{1}{1 + e^{D - c}} \in (0, 1). \tag{2.11}$$
As $c \to 0^+$, $G(c) \to \frac{1}{p - 1} < \frac{p}{p - 1}$; as $c \to \infty$, $G(c) \sim c \to +\infty$. Now let $c > 0$ be *any* root of $G(c) = \frac{p}{p-1}$. Setting $x := (p - 1)c > 0$, the elementary inequality $e^x - 1 > x$ implies:
1. $\frac{c}{e^{(p-1)c} - 1} = \frac{1}{p - 1}\frac{x}{e^x - 1} < \frac{1}{p - 1}$, whence
   $$c\,q(c) = \frac{p}{p - 1} - \frac{c}{e^{(p-1)c} - 1} > \frac{p}{p - 1} - \frac{1}{p - 1} = 1;$$
2. $\frac{d}{dc}\!\left(\frac{c}{e^{(p-1)c} - 1}\right) = \frac{e^x - 1 - x e^x}{(e^x - 1)^2} > -1$ (since $e^x - 1 - x e^x + (e^x - 1)^2 = e^x(e^x - 1 - x) > 0$);
3. because $q'(c) = q(c)(1 - q(c)) > 0$ and $c\,q(c) > 1$,
   $$\frac{d}{dc}\big(c\,q(c)\big) = q(c) + \big(c\,q(c)\big)\big(1 - q(c)\big) > q(c) + 1 \cdot \big(1 - q(c)\big) = 1.$$

Adding (2) and (3), we obtain $G'(c) > -1 + 1 = 0$ at **every** zero of $G(c) - \frac{p}{p-1}$. Therefore $G(c) = \frac{p}{p-1}$ has a unique solution $c_-^*(\mu, d) \in (0, \infty)$, with $\frac{\partial \Phi_-}{\partial c} > 0$ on $(0, c_-^*(\mu, d))$ and $< 0$ on $(c_-^*(\mu, d), \infty)$.

*Part 1 ($\Phi_+$ for $\lambda > 0$).* Set $p := \frac{1}{1+\lambda} \in (0, 1)$, $\beta := (1+\lambda)a > 0$, and $y := \lambda a = (1 - p)\beta > 0$. Differentiating (2.3) gives
$$\frac{\partial \Phi_+}{\partial a}(a; \lambda) = (1+\lambda)\big[r(\beta) - r(p\beta) + \lambda\beta\, r(\beta)(1 - r(\beta))\big].$$
Write $u := e^{\beta - D} > 0$ and $w := e^y = e^{(1-p)\beta} > 1$, so $r(p\beta) - r(\beta) = \frac{u(w-1)}{(1+u)(w+u)}$. Factoring out $(1+\lambda)r(\beta)(1-r(\beta)) > 0$ and using the reciprocal identity
$$\frac{w + u}{(1 + u)(w - 1)} = \frac{1}{w - 1} + \frac{1}{1 + u} = \frac{1}{e^y - 1} + r(\beta), \tag{2.12}$$
we see that $\frac{\partial \Phi_+}{\partial a}(a; \lambda) > 0$ (resp. $= 0$, $< 0$) if and only if
$$\frac{y}{e^y - 1} + y\,r(\beta) > p \quad (\text{resp. } = p,\; < p). \tag{2.13}$$
Let $y_0(p) > 0$ be the unique root of $\frac{y}{e^y - 1} = p$ (which exists uniquely since $y \mapsto \frac{y}{e^y - 1}$ decreases strictly from $1$ to $0$ on $(0, \infty)$). For $y \in (0, y_0(p)]$, $\frac{y}{e^y - 1} + y\,r(\beta) > p$, so $\frac{\partial \Phi_+}{\partial a} > 0$ strictly. For $y > y_0(p)$, define
$$R(y) := \frac{p}{y} - \frac{1}{e^y - 1}.$$
For all $y > y_0(p)$, we have $R(y) > 0$ and $R(y) < 1$ (since $p < 1 < \frac{y e^y}{e^y - 1} = y + \frac{y}{e^y - 1}$ for all $y > 0$). Thus (2.13) is equivalent on $(y_0(p), \infty)$ to $r(\beta) = R(y)$, i.e., $e^{\beta - D} = \frac{1 - R(y)}{R(y)}$, i.e.,
$$K(y) := \frac{y}{1 - p} - \log\frac{1 - R(y)}{R(y)} = D. \tag{2.14}$$
Clearly $\lim_{y \downarrow y_0(p)} K(y) = -\infty$ (since $R(y) \downarrow 0$) and $\lim_{y \to \infty} K(y) = +\infty$ (since $R(y) \sim p/y$, so $\log\frac{1-R}{R} = O(\log y)$). Differentiating (2.14) yields
$$(1 - p) R(y)\big(1 - R(y)\big) K'(y) = R(y)\big(1 - R(y)\big) + (1 - p) R'(y).$$
Setting $B := \frac{1}{e^y - 1} > 0$, we have $R = \frac{p}{y} - B$ and $R' = -\frac{p}{y^2} + B(1 + B)$. Expanding in powers of $p$, **both the $p^2$ term and the $p^0$ term cancel identically**:
- coefficient of $p^2$: $-\frac{1}{y^2} + \frac{1}{y^2} = 0$;
- coefficient of $p^0$: $-B - B^2 + B + B^2 = 0$;
- coefficient of $p^1$: $\frac{1 + 2B}{y} - \frac{1}{y^2} - B(1 + B)$.

Using $1 + 2B = \coth(y/2)$ and $B(1 + B) = \frac{1}{4\sinh^2(y/2)}$ together with $2\sinh(y/2)\cosh(y/2) = \sinh y$ and $2\sinh^2(y/2) = \cosh y - 1$:
$$R(1 - R) + (1 - p)R' \;=\; p\left(\frac{\coth(y/2)}{y} - \frac{1}{y^2} - \frac{1}{4\sinh^2(y/2)}\right) \;=\; p\,\frac{y\sinh y - \cosh y + 1 - \frac{1}{2}y^2}{2 y^2 \sinh^2(y/2)}. \tag{2.15}$$
By the Taylor series of $\sinh y$ and $\cosh y$, for every $y > 0$:
$$y\sinh y - \cosh y + 1 - \frac{1}{2}y^2 = \sum_{n=2}^\infty \frac{2n - 1}{(2n)!}\,y^{2n} > 0. \tag{2.16}$$
Hence $K'(y) > 0$ strictly for all $y > y_0(p)$. Therefore $K(y) = D$ has a unique solution $y^* > y_0(p)$, corresponding to the unique critical point $a_+^*(\lambda, d) = y^*/\lambda \in (0, \infty)$, with $\frac{\partial \Phi_+}{\partial a} > 0$ on $(0, a_+^*)$ and $< 0$ on $(a_+^*, \infty)$.

*Part 3 ($C^1$ differentiability of $M^*(\cdot, d)$ on $\mathbb{R}$).* We already showed $(M^*)'(0, d) = 0$ in Lemma 2.1.
- For $\lambda < 0$ (write $\lambda = -\mu$, $\mu > 0$): fix any compact interval $[\mu_1, \mu_2] \subset (0, \infty)$. From Part 2, every maximizer $c = c_-^*(\mu, d)$ for $\mu \in [\mu_1, \mu_2]$ satisfies $c(1-r(c)) \ge \min(1, \frac{1}{\mu_2})$ (giving $c \ge \min(1, \frac{1}{\mu_2}) > 0$) and $c(1-r(c)) \le \frac{1}{\mu_1}$ (giving $c \le \max(|D| + 2, \frac{2}{\mu_1})$ since $1 - r(c) > \frac{1}{2}$ for $c > D$). Thus $c_-^*(\mu, d)$ stays inside a fixed compact interval $[c_{\min}, c_{\max}] \subset (0, \infty)$. Moreover, on $[c_{\min}, c_{\max}] \times [\mu_1, \mu_2]$, $\Phi_-(c; \mu)$ and $\frac{\partial \Phi_-}{\partial \mu}(c; \mu)$ are jointly continuous — including smoothly across the seam $\mu = 1$, because for $c \ge c_{\min} > 0$ the extra term $(1 - \mu)\psi(\frac{c}{1-\mu})$ and its $\mu$-derivative $-\psi(\frac{c}{1-\mu}) + \frac{c}{1-\mu}\psi'(\frac{c}{1-\mu})$ vanish faster than every power of $(1 - \mu)$ as $\mu \uparrow 1$.
- For $\lambda > 0$: fix any compact $[\lambda_1, \lambda_2] \subset (0, \infty)$. Since $y^* > y_0(\frac{1}{1+\lambda}) \ge y_0(\frac{1}{1+\lambda_1}) > 0$ and $\beta = \frac{1+\lambda}{\lambda}y^*$ satisfies $r(\beta) = R(y^*) < 1$ with $K(y^*) = D$, the continuous unique root $a_+^*(\lambda, d)$ lies in a fixed compact interval $[a_{\min}, a_{\max}] \subset (0, \infty)$, on which $\Phi_+$ and $\frac{\partial \Phi_+}{\partial \lambda}$ are jointly $C^\infty$.

Now apply the elementary envelope argument (Danskin's theorem): let $f(\theta) = \max_{x \in K} \phi(x, \theta)$ on a compact interval $K$ with $\phi, \partial_\theta \phi$ jointly continuous and a unique maximizer $x(\theta) \in K$ for each $\theta$. By compactness and uniqueness, $\theta \mapsto x(\theta)$ is continuous. For any $\theta_n \to \theta$,
$$\phi(x(\theta), \theta_n) - \phi(x(\theta), \theta) \le f(\theta_n) - f(\theta) \le \phi(x(\theta_n), \theta_n) - \phi(x(\theta_n), \theta).$$
Dividing by $\theta_n - \theta$ and applying the mean-value theorem to both sides gives $\lim_{\theta_n \to \theta} \frac{f(\theta_n) - f(\theta)}{\theta_n - \theta} = \partial_\theta \phi(x(\theta), \theta)$, which is continuous in $\theta$. Thus $M^*(\cdot, d)$ is differentiable everywhere on $\mathbb{R}$, and since a convex function differentiable on $\mathbb{R}$ is automatically $C^1$, $M^*(\cdot, d) \in C^1(\mathbb{R})$. $\square$

### Lemma 2.3 (Differentiability-of-Conjugate Lemma and Exact Biconjugation $M = M^{**}$)
*Let $a < b$ be real numbers and let $f : [a, b] \to (-\infty, +\infty]$ be continuous on $[a, b)$ with $f(b) = \lim_{x \uparrow b} f(x) \in (-\infty, +\infty]$. Suppose $f^*(\lambda) := \sup_{x \in [a, b]} \{\lambda x - f(x)\}$ is finite and differentiable at every $\lambda \in \mathbb{R}$. Then $f$ is convex on $[a, b]$ and $f(x) = f^{**}(x) := \sup_{\lambda \in \mathbb{R}} \{\lambda x - f^*(\lambda)\}$ for every $x \in [a, b]$.*

**Proof.**
By Fenchel–Young, $f^{**} \le f$ everywhere on $[a, b]$, and $f^{**}$ is convex, lower semicontinuous, and finite on $[a, b)$ (since $f^{**}(x) \ge -f^*(0) > -\infty$). Hence $f^{**}$ is continuous on $(a, b)$.

Suppose for contradiction that $f^{**}(x_0) < f(x_0)$ for some $x_0 \in (a, b)$. Then $U := \{x \in (a, b) : f^{**}(x) < f(x)\}$ is open and nonempty; let $(u, v) \subseteq (a, b)$ be the connected component of $U$ containing $x_0$, so $a \le u < x_0 < v \le b$. We claim $f^{**}$ is affine on $(u, v)$. If not, there exist $u < x_1 < x_2 < x_3 < v$ such that $f^{**}(x_2) < L(x_2)$, where $L$ is the affine chord connecting $(x_1, f^{**}(x_1))$ and $(x_3, f^{**}(x_3))$. Set $\tau := \max_{x \in [x_1, x_3]} (L(x) - f^{**}(x)) > 0$ and $\ell(x) := L(x) - \tau$. Then $\ell(x) \le f^{**}(x)$ on $[x_1, x_3]$ with equality at some $x_* \in (x_1, x_3)$, while $f^{**}(x_1) - \ell(x_1) = f^{**}(x_3) - \ell(x_3) = \tau > 0$. By convexity of $f^{**}$, for every $x < x_1$ writing $x_1 = (1-t)x + t x_*$ ($t \in (0, 1)$) gives $\tau = f^{**}(x_1) - \ell(x_1) \le (1-t)(f^{**}(x) - \ell(x))$, so $f^{**}(x) - \ell(x) > \tau$; symmetrically $f^{**}(x) - \ell(x) > \tau$ for all $x > x_3$. Meanwhile on compact $[x_1, x_3] \subset (u, v)$, $\delta := \min_{x \in [x_1, x_3]} (f(x) - f^{**}(x)) > 0$. Setting $\varepsilon := \min(\tau, \delta) > 0$, the affine function $\tilde{\ell}(x) := \ell(x) + \varepsilon$ satisfies $\tilde{\ell}(x) \le f(x)$ for all $x \in [a, b]$. Therefore $f^{**}(x_*) \ge \tilde{\ell}(x_*) = f^{**}(x_*) + \varepsilon > f^{**}(x_*)$, a contradiction.

Thus $f^{**}$ is affine on $(u, v)$ with some slope $\lambda_0 \in \mathbb{R}$. Because $f^{**}$ is convex on $[a, b]$, for every $x \in (u, v)$ the line $y \mapsto f^{**}(x) + \lambda_0(y - x)$ supports $f^{**}$ globally on $[a, b]$, meaning $\lambda_0 x - f^{**}(x) = (f^{**})^*(\lambda_0) = f^*(\lambda_0)$. Consequently, for every $\lambda \in \mathbb{R}$,
$$f^*(\lambda) \ge \lambda x - f^{**}(x) = f^*(\lambda_0) + x(\lambda - \lambda_0),$$
so every $x \in (u, v)$ belongs to the subdifferential $\partial f^*(\lambda_0)$. Since $u < v$, $\partial f^*(\lambda_0)$ is not a singleton, contradicting differentiability of $f^*$ at $\lambda_0$.

Hence $f^{**}(x) = f(x)$ on $(a, b)$. By continuity of $f$ on $[a, b)$, lower semicontinuity of $f^{**}$, and $f^{**} \le f$:
$$f(a) = \lim_{x \downarrow a} f(x) = \lim_{x \downarrow a} f^{**}(x) \ge f^{**}(a),$$
while convexity of $f^{**}$ on $[a, b]$ implies $f^{**}(a) \ge \lim_{x \downarrow a} f^{**}(x) = f(a)$ (for any $y \in (a, b)$, $(1-t)f^{**}(a) + t f^{**}(y) \ge f^{**}((1-t)a + ty) \to f(a)$ as $t \downarrow 0$, forcing $f^{**}(a) \ge f(a)$); hence $f^{**}(a) = f(a)$. Symmetrically $f^{**}(b) = \lim_{x \uparrow b} f^{**}(x) = \lim_{x \uparrow b} f(x) = f(b)$. $\square$

### Corollary 2.4 (Self-Contained Convexity and Exact Strong Duality for $M(\cdot, d)$)
*For every real $d > 1$, $M(\cdot, d)$ is convex on $[-\log d, \log d]$ and satisfies $M(\Delta, d) = M^{**}(\Delta, d)$ for every $\Delta \in [-\log d, \log d]$. Moreover, $M(\cdot, d)$ is strictly decreasing on $[-\log d, 0]$ and strictly increasing on $[0, \log d]$.*

**Proof.** Lemmas 1.1, 2.2(3), and 2.3 directly yield convexity and $M = M^{**}$ on $[-\log d, \log d]$. Since $M(0, d) = 0$ and $M(\Delta, d) > 0$ for $\Delta \neq 0$, convexity forces strict monotonicity on $[-\log d, 0]$ and $[0, \log d]$: for $0 < \Delta_1 < \Delta_2 \le \log d$, $M(\Delta_1, d) \le \frac{\Delta_1}{\Delta_2} M(\Delta_2, d) < M(\Delta_2, d)$, and analogously on $[-\log d, 0]$. $\square$

---

## 3. The Two-Branch Coupling Lemma and Main Theorems

### Lemma 3.1 (Two-Branch Coupling Lemma for Symmetric Unimodal Kernels)
*Let $\rho : \mathbb{R} \to (0, \infty)$ be any strictly positive, even ($\rho(-x) = \rho(x)$), integrable function that is non-increasing on $[0, \infty)$ and satisfies $\int_0^\infty t\rho(t)\,dt < \infty$. Fix any $D \in \mathbb{R}$, set $\psi''(t) := \rho(t - D)$, and define $\Phi_+(a; \lambda)$ and $\Phi_-(c; \lambda)$ for $a, c > 0$ and $\lambda > 0$ by the integrals (2.3) and (2.5). Let $m := (1 + \frac{\lambda}{2})a$ be the midpoint of $[a, (1+\lambda)a]$, and define the coupled negative-slope parameter*
$$\tilde{a} := \begin{cases} a & \text{if } m \ge D \quad (\text{Branch 1: identity coupling}), \\[4pt] 2D - (1 + \lambda)a & \text{if } m < D \quad (\text{Branch 2: reflection coupling}). \end{cases} \tag{3.1}$$
*Then $\tilde{a} > 0$, and **strictly**:*
$$\Phi_-(\tilde{a}; \lambda) \;>\; \Phi_+(a; \lambda). \tag{3.2}$$

**Proof.**
Set $L := \lambda a > 0$, so $[a, (1+\lambda)a] = [m - L/2, m + L/2]$. Notice that for every $c > 0$ and $\lambda > 0$, the integrand weight $w_-(t; c) := c - (1 - \lambda)t$ in (2.5) is **strictly positive** on the entire open interval $(c, b_-(c, \lambda))$: if $0 < \lambda < 1$, then $w_-(t; c) = (1-\lambda)(b_-(c,\lambda) - t) > 0$; if $\lambda \ge 1$, then $w_-(t; c) = c + (\lambda - 1)t > 0$ for all $t > c$.

*Branch 1 ($m \ge D$, $\tilde{a} = a > 0$).* Check that the upper limit $b_-(a, \lambda)$ strictly exceeds $(1 + \lambda)a$:
- if $0 < \lambda < 1$: $b_-(a, \lambda) - (1+\lambda)a = \frac{a}{1-\lambda} - (1+\lambda)a = \frac{\lambda^2 a}{1 - \lambda} > 0$;
- if $\lambda \ge 1$: $b_-(a, \lambda) = +\infty > (1 + \lambda)a$.

Splitting $\Phi_-(a; \lambda)$ at $t = (1 + \lambda)a$ and subtracting $\Phi_+(a; \lambda)$ yields
$$\Phi_-(a; \lambda) - \Phi_+(a; \lambda) = \int_a^{(1+\lambda)a} \Big[\big(a - (1 - \lambda)t\big) - (1 + \lambda)(t - a)\Big]\psi''(t)\,dt + \int_{(1+\lambda)a}^{b_-(a, \lambda)} w_-(t; a)\psi''(t)\,dt. \tag{3.3}$$
The bracketed weight simplifies identically to
$$\big(a - (1 - \lambda)t\big) - (1 + \lambda)(t - a) = (2 + \lambda)a - 2t = 2(m - t). \tag{3.4}$$
Substituting $t = m \pm u$ for $u \in [0, L/2]$ into the first integral of (3.3):
$$\int_a^{(1+\lambda)a} 2(m - t)\psi''(t)\,dt = \int_0^{L/2} 2u\big[\rho(m - D - u) - \rho(m - D + u)\big]\,du.$$
Because $m - D \ge 0$ and $u \ge 0$, we have $|m - D - u| \le (m - D) + u$. Since $\rho$ is even and non-increasing on $[0, \infty)$, $\rho(m - D - u) = \rho(|m - D - u|) \ge \rho(m - D + u)$ for all $u \in [0, L/2]$. Thus the first integral in (3.3) is $\ge 0$. The second (tail) integral in (3.3) integrates the strictly positive integrand $w_-(t; a)\psi''(t) > 0$ over the nonempty open interval $((1+\lambda)a, b_-(a, \lambda))$, so it is **strictly positive**. Hence $\Phi_-(a; \lambda) > \Phi_+(a; \lambda)$.

*Branch 2 ($m < D$, $\tilde{a} = 2D - (1 + \lambda)a$).* Let $h := D - m > 0$. Then
$$\tilde{a} = 2D - (m + L/2) = 2(m + h) - (m + L/2) = (m - L/2) + 2h = a + 2h > a > 0,$$
and $\tilde{a} + L = 2D - a$. Reflecting the integral (2.3) via $s = 2D - t$ ($t \in [a, a + L] \leftrightarrow s \in [\tilde{a}, \tilde{a} + L]$, $t - a = \tilde{a} + L - s$) and using the symmetry $\psi''(2D - s) = \rho(D - s) = \rho(s - D) = \psi''(s)$:
$$\Phi_+(a; \lambda) = (1 + \lambda)\int_{\tilde{a}}^{\tilde{a} + L} (\tilde{a} + L - s)\,\psi''(s)\,ds. \tag{3.5}$$
Check that $b_-(\tilde{a}, \lambda) > \tilde{a} + L$:
- if $0 < \lambda < 1$: $b_-(\tilde{a}, \lambda) - (\tilde{a} + L) = \frac{\lambda}{1 - \lambda}\tilde{a} - \lambda a = \frac{\lambda(\lambda a + 2h)}{1 - \lambda} > 0$;
- if $\lambda \ge 1$: $b_-(\tilde{a}, \lambda) = +\infty > \tilde{a} + L$.

Splitting $\Phi_-(\tilde{a}; \lambda)$ at $s = \tilde{a} + L$ and subtracting (3.5) gives
$$\Phi_-(\tilde{a}; \lambda) - \Phi_+(a; \lambda) = \int_{\tilde{a}}^{\tilde{a} + L} \Big[\big(\tilde{a} - (1 - \lambda)s\big) - (1 + \lambda)(\tilde{a} + L - s)\Big]\psi''(s)\,ds + \int_{\tilde{a} + L}^{b_-(\tilde{a}, \lambda)} w_-(s; \tilde{a})\psi''(s)\,ds. \tag{3.6}$$
Substitute $\tilde{a} + L = 2D - a$ and $\tilde{a} = 2D - (1 + \lambda)a$ into the bracketed weight:
$$\big(\tilde{a} - (1 - \lambda)s\big) - (1 + \lambda)(\tilde{a} + L - s) = 2\lambda s - \lambda \tilde{a} - (1 + \lambda)L = 2\lambda s - \lambda\big(\tilde{a} + (1 + \lambda)a\big) = 2\lambda(s - D). \tag{3.7}$$
Setting $x := s - D$, the integration interval $[\tilde{a}, \tilde{a} + L]$ becomes $[h - L/2, h + L/2]$ (centered at $h > 0$). Thus the first integral in (3.6) equals
$$2\lambda \int_{h - L/2}^{h + L/2} x\,\rho(x)\,dx > 0:$$
- if $h \ge L/2$, then $h - L/2 \ge 0$ and $x\,\rho(x) > 0$ on $(h - L/2, h + L/2)$;
- if $0 < h < L/2$, then by oddness of $x\,\rho(x)$ the symmetric subinterval $[h - L/2, L/2 - h]$ integrates to $0$, leaving $2\lambda \int_{L/2 - h}^{L/2 + h} x\,\rho(x)\,dx > 0$.

The second (tail) integral in (3.6) is also strictly positive. Hence $\Phi_-(\tilde{a}; \lambda) > \Phi_+(a; \lambda)$ strictly. $\square$

---

### Theorem 1 (Affirmative Resolution of Conjecture 12 with Strict Inequality and Exact Leading Asymmetry)
*For every real $d > 1$ (in particular every integer dimension $d \ge 2$) and every $\Delta \in (0, \log d]$,*
$$M(\Delta, d) \;>\; M(-\Delta, d), \tag{3.8}$$
*with equality on $[0, \log d]$ if and only if $\Delta = 0$. Moreover, as $\Delta \to 0^+$,*
$$M(\Delta, d) - M(-\Delta, d) = \frac{\Delta^3}{3\,N(d)^2} + O(\Delta^5), \tag{3.9}$$
*matching the cubic Taylor expansion of $M(\Delta, d)$ around $\Delta = 0$ noted in Reeb and Wolf (2015, Remark 4).*

**Proof.**
*Step 1: Strict dual dominance $M^*(-\lambda, d) > M^*(+\lambda, d)$ for all $\lambda > 0$.* Fix real $d > 1$ and $\lambda > 0$. By Lemma 2.2(1), $M^*(\lambda, d)$ is attained at the unique finite maximizer $a_* := a_+^*(\lambda, d) > 0$. Applying Lemma 3.1 to the logistic kernel $\rho(x) = \frac{1}{4\cosh^2(x/2)}$ (which satisfies all hypotheses of Lemma 3.1 by Lemma 1.2(3)) at $a = a_*$ yields $\tilde{a}_* > 0$ such that
$$M^*(+\lambda, d) = \Phi_+(a_*; \lambda) < \Phi_-(\tilde{a}_*; \lambda) \le M^*(-\lambda, d). \tag{3.10}$$

*Step 2: Primal strict inequality (3.8).*
- At $\Delta = 0$: $M(0, d) = 0 = M(-0, d)$.
- At $\Delta = \log d$: $M(\log d, d) = +\infty > \log d = M(-\log d, d)$ by Lemma 1.1(1).
- Fix any $\Delta \in (0, \log d)$. By Corollary 2.4, $M(\cdot, d)$ is finite and convex on $[-\log d, 0]$, so its subdifferential $\partial M(-\Delta, d)$ is nonempty at the interior point $-\Delta \in (-\log d, 0)$. Pick any $\lambda_0 \in \partial M(-\Delta, d)$. By the subgradient inequality at $0$:
  $$0 = M(0, d) \ge M(-\Delta, d) + \lambda_0\big(0 - (-\Delta)\big) = M(-\Delta, d) + \lambda_0 \Delta \implies \lambda_0 \le -\frac{M(-\Delta, d)}{\Delta} < 0,$$
  since $M(-\Delta, d) > 0$ by Lemma 1.1(1). Set $\lambda_* := -\lambda_0 > 0$. By Corollary 2.4 (exact biconjugation) and the subgradient characterization of equality in Fenchel–Young,
  $$M(-\Delta, d) = (-\lambda_*)(-\Delta) - M^*(-\lambda_*, d) = \lambda_* \Delta - M^*(-\lambda_*, d).$$
  On the other hand, by Fenchel–Young at $+\Delta$,
  $$M(+\Delta, d) \ge \lambda_* \Delta - M^*(+\lambda_*, d).$$
  Subtracting these two relations and applying (3.10) at $\lambda_* > 0$ gives
  $$M(\Delta, d) - M(-\Delta, d) \ge M^*(-\lambda_*, d) - M^*(+\lambda_*, d) > 0.$$

*Step 3: Exact cubic leading asymmetry (3.9) via real-analyticity through $\lambda = 0$.* Define the single function
$$H(a, \lambda) := (1 + \lambda) a^2 \int_0^1 u\,\psi''(a + \lambda a u)\,du \qquad \big((a, \lambda) \in (0, \infty) \times (-1, \infty)\big).$$
Since $\psi''(t) = \rho(t - D) = \frac{e^{t-D}}{(1 + e^{t-D})^2}$ is real-analytic on $\mathbb{R}$, $H(a, \lambda)$ is jointly real-analytic on $(0, \infty) \times (-1, \infty)$. Moreover, comparing (2.3) and (2.8) with $\beta = (1 + \lambda)a$ shows that $\lambda^2 H(a, \lambda)$ equals $\Phi_+(a; \lambda)$ for $\lambda > 0$ and equals $\Phi_-((1+\lambda)a; -\lambda)$ for $\lambda \in (-1, 0)$! At $\lambda = 0$, $H(a, 0) = \frac{1}{2} h(a)$ where $h(a) := a^2 \psi''(a)$. Note that $\log h(a) = 2\log a + (a - D) - 2\log(1 + e^{a-D})$ satisfies
$$(\log h)''(a) = -\frac{2}{a^2} - 2 q(a)\big(1 - q(a)\big) < 0 \qquad \forall a > 0,$$
with $(\log h)'(0^+) = +\infty$ and $(\log h)'(\infty) = -1 < 0$. Hence $h(a)$ has a unique critical point $a_0 > 0$ (where $a_0^2 \psi''(a_0) = N(d)$ and $a_0\psi'''(a_0) = -2\psi''(a_0)$), which is strictly non-degenerate: $\frac{\partial^2 H}{\partial a^2}(a_0, 0) = \frac{1}{2} h''(a_0) = \frac{1}{2} h(a_0)(\log h)''(a_0) < 0$. By the real-analytic implicit function theorem, $\frac{\partial H}{\partial a}(a, \lambda) = 0$ defines a unique real-analytic branch $a(\lambda) = a_0 + a_1 \lambda + O(\lambda^2)$ on a neighborhood $(-\varepsilon, \varepsilon) \subset (-1, 1)$ of $\lambda = 0$. By global strict unimodality (Lemma 2.2), this branch coincides with $a_+^*(\lambda, d)$ for $\lambda \in (0, \varepsilon)$ and with $\frac{c_-^*(-\lambda, d)}{1+\lambda}$ for $\lambda \in (-\varepsilon, 0)$, so $M^*(\lambda, d) = \lambda^2 H(a(\lambda), \lambda)$ is **real-analytic** on $(-\varepsilon, \varepsilon)$! Expanding $H(a, \lambda)$ around $\lambda = 0$ gives
$$H(a, \lambda) = a^2\!\left[\frac{1}{2}\psi''(a) + \lambda\left(\frac{1}{2}\psi''(a) + \frac{1}{3}a\psi'''(a)\right) + O(\lambda^2)\right].$$
Since $\frac{\partial H}{\partial a}(a_0, 0) = 0$, the shift $a(\lambda) - a_0 = O(\lambda)$ contributes only $O(\lambda^2)$ to $H(a(\lambda), \lambda)$, giving the convergent power series on $(-\varepsilon, \varepsilon)$
$$M^*(\lambda, d) = \frac{1}{2} N(d)\lambda^2 + a_0^2\left(\frac{1}{2} - \frac{2}{3}\right)\psi''(a_0)\lambda^3 + c_4 \lambda^4 + O(\lambda^5) = \frac{1}{2}N(d)\lambda^2 - \frac{1}{6}N(d)\lambda^3 + c_4 \lambda^4 + O(\lambda^5),$$
with a single common even coefficient $c_4 \in \mathbb{R}$ for both signs of $\lambda$. Since $\Delta(\lambda) := (M^*)'(\lambda, d) = N(d)\lambda - \frac{1}{2}N(d)\lambda^2 + 4 c_4 \lambda^3 + O(\lambda^4)$ is real-analytic with $\Delta'(0) = N(d) > 0$, real-analytic inversion yields a real-analytic inverse $\lambda(\Delta) = \frac{\Delta}{N(d)} + \frac{\Delta^2}{2N(d)^2} + b_3 \Delta^3 + O(\Delta^4)$ near $\Delta = 0$, whence $M(\Delta, d) = \Delta\lambda(\Delta) - M^*(\lambda(\Delta), d) = \frac{\Delta^2}{2N(d)} + \frac{\Delta^3}{6N(d)^2} + d_4 \Delta^4 + O(\Delta^5)$ is real-analytic near $\Delta = 0$ (independently confirming Remark 4 of Reeb and Wolf 2015). Subtracting $M(-\Delta, d)$ cancels both even terms $\Delta^2$ and $d_4 \Delta^4$ identically, establishing (3.9) with rigorous $O(\Delta^5)$ remainder. $\square$

---

### Theorem 2 (Exact Dual Rényi Entropy Extremal Asymmetry)
*For integer $d \ge 2$ and $\gamma \in (0, \infty) \setminus \{1\}$, let $S_\gamma(\rho) := \frac{1}{1-\gamma}\log\operatorname{tr}(\rho^\gamma)$ denote the Rényi entropy of order $\gamma$ of $\rho \in \mathcal{D}(\mathbb{C}^d)$, and let $S_\infty(\rho) := -\log\|\rho\|_\infty$ denote the min-entropy.*
1. *For every integer $d \ge 2$ and every conjugate pair $(\alpha, \beta)$ satisfying $\frac{1}{\alpha} + \frac{1}{\beta} = 2$ with $\alpha \in (\frac{1}{2}, 1)$ and $\beta \in (1, \infty)$:*
   $$\sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(S_\alpha(\rho) - S(\rho)\big) \;<\; \sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(S(\rho) - S_\beta(\rho)\big). \tag{3.11}$$
2. *For every integer $d \ge 2$ and every $\alpha \in (0, \frac{1}{2}]$ (with $\lambda := \frac{1-\alpha}{\alpha} \ge 1$):*
   $$\sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \lambda\big(S_\alpha(\rho) - S(\rho)\big) \;<\; \sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(\lambda S(\rho) - S_\infty(\rho)\big). \tag{3.12}$$
*Identical strict inequalities hold when $\mathcal{D}(\mathbb{C}^d)$ is replaced by the classical probability simplex $\Delta_d$, and (3.11)–(3.12) are the exact Fenchel-dual reformulation of $M^*(+\lambda, d) < M^*(-\lambda, d)$.*

**Proof.**
By Reeb and Wolf (2015, Theorem 1; Eq. (1.2)), for every $\lambda \in \mathbb{R}$,
$$M^*(\lambda, d) = \sup_{\Delta \in [-\log d, \log d]} \Big\{\lambda\Delta - \min_{\substack{\sigma, \rho \in \mathcal{D}(\mathbb{C}^d) \\ S(\sigma) - S(\rho) = \Delta}} D(\sigma \| \rho)\Big\} = \sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \sup_{\sigma \in \mathcal{D}(\mathbb{C}^d)} \big\{\lambda(S(\sigma) - S(\rho)) - D(\sigma \| \rho)\big\}. \tag{3.13}$$
Fix $\rho \in \mathcal{D}(\mathbb{C}^d)$. For $\sigma \in \mathcal{D}(\mathbb{C}^d)$ with $\operatorname{supp}\sigma \subseteq \operatorname{supp}\rho$, we have $D(\sigma \| \rho) = -S(\sigma) - \operatorname{tr}(\sigma\log\rho)$.
- If $\lambda > -1$ and $\lambda \neq 0$, set $\gamma := \frac{1}{1+\lambda} > 0$ ($\gamma \neq 1$, so $1 - \gamma = \frac{\lambda}{1+\lambda}$). Then
  $$\lambda S(\sigma) - D(\sigma \| \rho) = (1+\lambda)\left[\log\operatorname{tr}(\rho^\gamma) - D\!\left(\sigma \,\Big\|\, \frac{\rho^\gamma}{\operatorname{tr}(\rho^\gamma)}\right)\right] \le (1+\lambda)\log\operatorname{tr}(\rho^\gamma) = \lambda S_\gamma(\rho),$$
  with equality uniquely at $\sigma = \rho^\gamma / \operatorname{tr}(\rho^\gamma)$. Subtracting $\lambda S(\rho)$ gives $\sup_\sigma \{\lambda(S(\sigma) - S(\rho)) - D(\sigma \| \rho)\} = \lambda(S_\gamma(\rho) - S(\rho))$.
- If $\lambda = -\mu \le -1$ ($\mu \ge 1$), then
  $$-\mu S(\sigma) - D(\sigma \| \rho) = -(\mu - 1)S(\sigma) + \operatorname{tr}(\sigma\log\rho) \le \log\|\rho\|_\infty = -S_\infty(\rho),$$
  with equality attained at any pure state $\sigma = |\psi\rangle\langle\psi|$ supported on the maximal eigenspace of $\rho$. Adding $\mu S(\rho)$ gives $\sup_\sigma \{-\mu(S(\sigma) - S(\rho)) - D(\sigma \| \rho)\} = \mu S(\rho) - S_\infty(\rho)$.

Substituting these exact inner maxima into (3.13) and applying (3.10):
- For $\lambda \in (0, 1)$, setting $\alpha = \frac{1}{1+\lambda} \in (\frac{1}{2}, 1)$ and $\beta = \frac{1}{1-\lambda} \in (1, \infty)$ (which satisfy $\frac{1}{\alpha} + \frac{1}{\beta} = (1+\lambda) + (1-\lambda) = 2$):
  $$\lambda \sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(S_\alpha(\rho) - S(\rho)\big) = M^*(+\lambda, d) < M^*(-\lambda, d) = \lambda \sup_{\rho \in \mathcal{D}(\mathbb{C}^d)} \big(S(\rho) - S_\beta(\rho)\big);$$
  dividing by $\lambda > 0$ gives (3.11).
- For $\lambda \ge 1$, setting $\alpha = \frac{1}{1+\lambda} \in (0, \frac{1}{2}]$ gives $M^*(+\lambda, d) = \sup_\rho \lambda(S_\alpha(\rho) - S(\rho)) < M^*(-\lambda, d) = \sup_\rho (\lambda S(\rho) - S_\infty(\rho))$, proving (3.12).

Since the optimizers in (1.2) are diagonal density matrices (note that the two-level reduction of fixed-Shannon Rényi extrema is also established directly by Sakai and Iwata 2016, `arXiv:1601.07678`), the suprema over $\mathcal{D}(\mathbb{C}^d)$ and $\Delta_d$ coincide identically. $\square$

---

### Theorem 3 (Immediate Resolution of Reeb and Wolf's Conjectured Information-Theoretic Bounds)
*Let $2 \le d < \infty$. Theorem 1 immediately establishes all bounds left conditional on Conjecture 12 in Reeb and Wolf (2015, Sections 3.2.1–3.2.2):*
1. *(Tight unsigned entropy-difference lower bound.) For all $\sigma, \rho \in \mathcal{D}(\mathbb{C}^d)$,*
   $$D(\sigma \| \rho) \;\ge\; M\big(-|S(\sigma) - S(\rho)|,\, d\big), \tag{3.14}$$
   *and this bound is tight for every value of $|S(\sigma) - S(\rho)| \in [0, \log d]$ (attained when $S(\sigma) - S(\rho) = -|\Delta|$).*
2. *(Universal coding minimax redundancy, strengthening Eq. (51).) For any collection of $d$-dimensional classical or quantum states $\{\rho_\theta\}_\theta$ with $S_{\min} := \inf_\theta S(\rho_\theta)$ and $S_{\max} := \sup_\theta S(\rho_\theta)$,*
   $$R^* := \inf_{\sigma \in \mathcal{D}(\mathbb{C}^d)} \sup_\theta D(\rho_\theta \| \sigma) \;\ge\; M\!\left(-\frac{S_{\max} - S_{\min}}{2},\, d\right), \tag{3.15}$$
   *with **strict** inequality whenever $S_{\max} > S_{\min}$. More precisely, writing $\delta := \frac{S_{\max} - S_{\min}}{2} > 0$ and letting $x_* \in (0, \delta)$ be the unique solution of $M(x_*, d) = M(x_* - 2\delta, d)$, we have $R^* \ge M(x_*, d) > M(-\delta, d)$.*
3. *(Classical Shannon channel capacity and quantum Holevo quantity, strengthening Proposition 13 / Eq. (52).) For any discrete memoryless channel $T : \mathcal{X} \to \mathcal{Y}$ with finite output alphabet $|\mathcal{Y}| \ge 2$ and output-column entropy extrema $S_{\min} = \min_x S(T(\cdot | x))$, $S_{\max} = \max_x S(T(\cdot | x))$,*
   $$C(T) \;\ge\; M\!\left(-\frac{S_{\max} - S_{\min}}{2},\, |\mathcal{Y}|\right), \tag{3.16}$$
   *strictly when $S_{\max} > S_{\min}$. The same bound holds for the Holevo capacity $\chi(\mathcal{E})$ of a quantum channel $\mathcal{E}$ with $d$-dimensional output space.*
4. *(Classical binary Chernoff information, strengthening Eq. (54).) For any two commuting states (classical probability distributions) $\rho_1, \rho_2$ on a $d$-element alphabet,*
   $$\xi(\rho_1, \rho_2) := -\log \min_{0 \le s \le 1} \operatorname{tr}\big(\rho_1^s \rho_2^{1-s}\big) \;\ge\; M\!\left(-\frac{|S(\rho_1) - S(\rho_2)|}{2},\, d\right), \tag{3.17}$$
   *strictly whenever $S(\rho_1) \neq S(\rho_2)$.*

**Proof.**
1. By Reeb and Wolf Theorem 1, $D(\sigma \| \rho) \ge M(\Delta, d)$ where $\Delta = S(\sigma) - S(\rho)$. If $\Delta \le 0$, then $\Delta = -|\Delta|$ and (3.14) is immediate. If $\Delta > 0$, Theorem 1 gives $M(\Delta, d) > M(-\Delta, d) = M(-|\Delta|, d)$. Tightness for every $\delta \in [0, \log d]$ follows from Reeb and Wolf (2015, Theorem 1) applied to $\Delta = -\delta$.
2. As in Reeb and Wolf Eqs. (48)–(49), for any $\sigma \in \mathcal{D}(\mathbb{C}^d)$ with $S := S(\sigma) \in [0, \log d]$, monotonicity of $M(\cdot, d)$ (Corollary 2.4) gives
   $$R^* \ge \min_{S \in [S_{\min}, S_{\max}]} \max\big(M(S_{\max} - S, d),\, M(S_{\min} - S, d)\big) = \min_{x \in [0, 2\delta]} \max\big(M(x, d),\, M(x - 2\delta, d)\big).$$
   If $\delta = 0$, the right-hand side equals $M(0, d) = 0 \le R^*$ (note $R^*$ can still be strictly positive when $S_{\max} = S_{\min}$, e.g., $R^* = \log 2 > 0$ for two distinct point masses). If $\delta > 0$, then $x \mapsto M(x, d)$ is continuous and strictly increasing from $0$ to $M(2\delta, d)$ on $[0, 2\delta]$, while $x \mapsto M(x - 2\delta, d)$ is continuous and strictly decreasing from $M(-2\delta, d)$ to $0$. Hence their maximum is uniquely minimized at the unique crossing point $x_* \in (0, 2\delta)$ where $M(x_*, d) = M(x_* - 2\delta, d)$. At $x = \delta$, Theorem 1 gives $M(\delta, d) > M(-\delta, d)$, which forces $x_* < \delta$, and therefore $x_* - 2\delta < -\delta$ and $M(x_*, d) = M(x_* - 2\delta, d) > M(-\delta, d)$.
3. By the classical minimax capacity-redundancy theorem (Gallager 1979; Ryabko 1979; Cover and Thomas 2006, Theorem 13.1.1), $C(T) = R^*$ for the family $\{T(\cdot | x)\}_{x \in \mathcal{X}}$ on $|\mathcal{Y}|$ outcomes; similarly the Holevo quantity equals the relative-entropy radius of the channel output set (Ohya–Petz–Watanabe 1997; Schumacher–Westmoreland 2000). Applying (2) yields (3.16).
4. Work in a common eigenbasis where $\rho_1 = p, \rho_2 = q \in \Delta_d$, and let $E := \{i : p_i > 0 \text{ and } q_i > 0\}$ be their common support. If $E = \emptyset$, then $\xi(p, q) = +\infty > M(-|S(p) - S(q)|/2, d)$ trivially (since $|S(p) - S(q)|/2 \le \frac{1}{2}\log d < \log d$). Assume $E \neq \emptyset$. Define the continuous convex function $\psi(s) := \log\sum_{i \in E} p_i^s q_i^{1-s}$ on $[0, 1]$ (with $\psi(0) = \log q(E)$, $\psi(1) = \log p(E)$), so $\xi(p, q) = -\min_{s \in [0, 1]} \psi(s)$. For $s \in (0, 1)$, the exponentially tilted distribution $\sigma_s(i) := p_i^s q_i^{1-s} e^{-\psi(s)}$ supported on $E$ extends continuously to $[0, 1]$ (with $\sigma_0(i) = q_i/q(E)$ and $\sigma_1(i) = p_i/p(E)$ on $E$) and satisfies
   $$D(\sigma_s \| p) = -\psi(s) - (1 - s)\psi'(s), \qquad D(\sigma_s \| q) = -\psi(s) + s\psi'(s) \qquad \forall s \in (0, 1).$$
   Let $s_* \in [0, 1]$ minimize $\psi$ on $[0, 1]$ and set $\sigma := \sigma_{s_*}$. If $s_* \in (0, 1)$, then $\psi'(s_*) = 0$ gives $D(\sigma \| p) = D(\sigma \| q) = \xi(p, q)$. If $s_* = 0$, then $\psi'(0^+) \ge 0$, so by continuity on $E$, $D(\sigma_0 \| q) = -\psi(0) = \xi(p, q)$ and $D(\sigma_0 \| p) = -\psi(0) - \psi'(0^+) \le \xi(p, q)$ (note equality can fail here, e.g., $p = (1, 0), q = (\frac{1}{2}, \frac{1}{2})$ gives $D(\sigma_0 \| p) = 0 < \log 2 = D(\sigma_0 \| q) = \xi(p, q)$). Symmetrically, if $s_* = 1$, then $\psi'(1^-) \le 0$ gives $D(\sigma_1 \| p) = \xi(p, q)$ and $D(\sigma_1 \| q) = -\psi(1) + \psi'(1^-) \le \xi(p, q)$. Thus in every case $\max(D(\sigma \| p), D(\sigma \| q)) = \xi(p, q)$. Writing $S_{\min} = \min(S(p), S(q))$, $S_{\max} = \max(S(p), S(q))$, $\delta = (S_{\max} - S_{\min})/2$, and $S = S(\sigma)$, Reeb and Wolf Theorem 1 yields
   $$\xi(p, q) = \max\big(D(\sigma \| p),\, D(\sigma \| q)\big) \ge \max\big(M(S - S_{\max}, d),\, M(S - S_{\min}, d)\big).$$
   If $\delta = 0$, the bound $0 \le \xi(p, q)$ is trivial. If $\delta > 0$: when $S \in [S_{\min}, S_{\max}]$, setting $x := S - S_{\min} \in [0, 2\delta]$ gives $\max(M(x, d), M(x - 2\delta, d)) \ge M(x_*, d) > M(-\delta, d)$ as in (2); when $S > S_{\max}$, $M(S - S_{\min}, d) > M(2\delta, d) > M(-\delta, d)$; when $S < S_{\min}$, $M(S - S_{\max}, d) > M(-2\delta, d) > M(-\delta, d)$. This proves (3.17) strictly whenever $S(p) \neq S(q)$. $\square$

---

## 4. Structural Sharpness: Exact State-Swap Breakdown Threshold and Necessity of Both Coupling Branches

Reeb and Wolf (`arXiv:1304.0036v3`, p. 15) observed that a natural primal attempt at Conjecture 12 — swapping the optimal pair $(s_+, r_+)$ of $M(\Delta, d)$ to obtain a feasible pair $(r_+, s_+)$ for $M(-\Delta, d)$ and hoping that $D_2(s_+ \| r_+) \ge D_2(r_+ \| s_+)$ — fails at $d = 1000, \Delta = 6$. We now prove that this breakdown occurs **precisely** when our Two-Branch Coupling Lemma crosses its seam $m = D$, and we determine the exact sharp dimension threshold.

### Lemma 4.1 (Exact Sign Criterion for Binary KL State-Swap; cf. Audenaert 2013)
*For all $0 < r < s < 1$,*
$$D_2(s \| r) < D_2(r \| s) \;\Longleftrightarrow\; s + r > 1, \qquad D_2(s \| r) = D_2(r \| s) \;\Longleftrightarrow\; s + r = 1, \qquad D_2(s \| r) > D_2(r \| s) \;\Longleftrightarrow\; s + r < 1. \tag{4.1}$$
*(Note: this fixed-gap binary-KL sign criterion is already implied by K. M. R. Audenaert's 2013 fixed-gap binary-KL monotonicity analysis, `arXiv:1304.0409`; we include a 4-line self-contained Hermite–Hadamard proof below.)*

**Proof.**
Fix $\delta := s - r \in (0, 1)$ and parameterize $s(u) := \frac{1 + u + \delta}{2}$, $r(u) := \frac{1 + u - \delta}{2}$ for $u = s + r - 1 \in (-1 + \delta, 1 - \delta)$. Define $f(u) := D_2(s(u) \| r(u)) - D_2(r(u) \| s(u))$. At $u = 0$, $r(0) = 1 - s(0)$, so $D_2(s(0) \| r(0)) = D_2(r(0) \| s(0))$ and $f(0) = 0$. Differentiating with respect to $u$ ($\frac{ds}{du} = \frac{dr}{du} = \frac{1}{2}$):
$$\frac{d}{du} D_2(s(u) \| r(u)) = \frac{1}{2}\left[\log\frac{s(1 - r)}{r(1 - s)} - \frac{s - r}{r(1 - r)}\right], \qquad \frac{d}{du} D_2(r(u) \| s(u)) = \frac{1}{2}\left[-\log\frac{s(1 - r)}{r(1 - s)} + \frac{s - r}{s(1 - s)}\right].$$
Subtracting gives
$$f'(u) = \log\frac{s(1 - r)}{r(1 - s)} - \frac{s - r}{2}\left(\frac{1}{r(1 - r)} + \frac{1}{s(1 - s)}\right) = \int_r^s \frac{dt}{t(1 - t)} - \frac{s - r}{2}\left(\frac{1}{r(1 - r)} + \frac{1}{s(1 - s)}\right).$$
Since $t \mapsto \frac{1}{t(1 - t)} = \frac{1}{t} + \frac{1}{1 - t}$ is strictly convex on $(0, 1)$, the strict Hermite–Hadamard (trapezoid) inequality gives $f'(u) < 0$ for all $u \in (-1 + \delta, 1 - \delta)$. Because $f(0) = 0$, the sign of $f(u)$ is strictly opposite to the sign of $u = s + r - 1$. $\square$

### Theorem 4 (Exact State-Swap Breakdown Threshold $d_{\min} = 214$ and Strict Necessity of Both Coupling Branches)
1. **(Exact state-swap breakdown threshold.)** *Fix real $d > 1$ with $D = \log(d - 1)$. For each $\Delta \in (0, \log d)$, let $(s_+(\Delta), r_+(\Delta))$ be the unique optimal pair attaining $M(\Delta, d)$ in (1.1). Then there exists $\Delta \in (0, \log d)$ with $D_2(s_+(\Delta) \| r_+(\Delta)) < D_2(r_+(\Delta) \| s_+(\Delta))$ **if and only if***
   $$D > D_{\mathrm{crit}} := \min_{x > 0} F(x), \qquad F(x) := \frac{x(\sinh x + x)}{\sinh x - x} = x + \frac{2 x^2}{\sinh x - x}, \tag{4.2}$$
   *equivalently $d > d_{\mathrm{crit}} := 1 + e^{D_{\mathrm{crit}}}$. Numerically, $D_{\mathrm{crit}} \approx 5.3572356486$ (attained near $x_* \approx 3.7579518667$) and $d_{\mathrm{crit}} \approx 213.137712$, with machine-certified strict rational bounds $\log(212) < D_{\mathrm{crit}} < \log(213)$ (i.e., $213 < d_{\mathrm{crit}} < 214$). Consequently, among integer dimensions $d \ge 2$:*
   - *For every integer $2 \le d \le 213$, naive state-swap $D_2(s_+(\Delta) \| r_+(\Delta)) \ge D_2(r_+(\Delta) \| s_+(\Delta))$ holds for **every** $\Delta \in (0, \log d)$.*
   - *For every integer $d \ge 214$, naive state-swap **strictly fails** on a nonempty open interval of $\Delta \in (0, \log d)$.*
2. **(Strict necessity of both coupling branches.)** *Neither branch of Lemma 3.1 alone suffices globally:*
   - *Branch 1 ($\tilde{a} = a$) alone fails even at true dual maximizers $a_+^*(\lambda, d)$ when $m_+^* < D$; for example, at $(d, \lambda) = (1000, 5)$ and $(d, \lambda) = (10000, 1)$, we have $\Phi_-(a_+^*; \lambda) < \Phi_+(a_+^*; \lambda) < \Phi_-(\tilde{a}_*; \lambda)$.*
   - *Branch 2 ($\tilde{a} = 2D - (1 + \lambda)a$) alone fails when $m > D$, both by domain violation $\tilde{a} \le 0$ (for every $a > 0$ at $d = 2$ where $D = 0$) and strictly inside the positive domain $\tilde{a} > 0$; for example, at $(d, \lambda, a) = (10, \frac{1}{4}, 2)$ and $(100, \frac{1}{2}, \frac{39}{10})$, we have $\tilde{a} > 0$ yet $\Phi_-(\tilde{a}; \lambda) < \Phi_+(a; \lambda) < \Phi_-(a; \lambda)$.*

**Proof.**
*Part 1.* By Lemma 2.1, Lemma 2.2(1), and Corollary 2.4, as $\lambda$ varies over $(0, \infty)$ the unique positive-slope optimal pairs $(s_+(\lambda), r_+(\lambda)) = (r(a), r((1+\lambda)a))$ with $a = a_+^*(\lambda, d)$ sweep out all optimal pairs $(s_+(\Delta), r_+(\Delta))$ for $\Delta \in (0, \log d)$: specifically, since $M^*(\cdot, d)$ is $C^1$ on $(0, \infty)$ and $M = M^{**}$ is continuous and convex with $\lim_{\Delta \uparrow \log d} M(\Delta, d) = +\infty$, every $\Delta \in (0, \log d)$ has a supporting slope $\lambda \in \partial M(\Delta, d) \subset (0, \infty)$, and by uniqueness of $a_+^*(\lambda, d)$ (Lemma 2.2(1)) the pair $(r(a_+^*(\lambda, d)), r((1+\lambda)a_+^*(\lambda, d)))$ is the unique maximizer of $\lambda(g_d(s) - g_d(r)) - D_2(s \| r)$ and therefore the unique minimizer of (1.1) at $\Delta = g_d(s_+(\lambda)) - g_d(r_+(\lambda))$.

Now compute $s_+(\lambda) + r_+(\lambda) - 1$ for $a = a_+^*(\lambda, d)$ and $m = (1 + \frac{\lambda}{2})a$:
$$s_+(\lambda) + r_+(\lambda) - 1 = \frac{1}{1 + e^{a - D}} + \frac{1}{1 + e^{(1+\lambda)a - D}} - 1 = \frac{1 - e^{(2+\lambda)a - 2D}}{(1 + e^{a-D})(1 + e^{(1+\lambda)a - D})} = \frac{1 - e^{2(m - D)}}{(1 + e^{a-D})(1 + e^{(1+\lambda)a - D})}. \tag{4.3}$$
By Lemma 4.1, $D_2(s_+(\lambda) \| r_+(\lambda)) < D_2(r_+(\lambda) \| s_+(\lambda))$ holds if and only if $s_+(\lambda) + r_+(\lambda) > 1$, which by (4.3) holds if and only if $m < D$, i.e., $a_+^*(\lambda, d) < a_{\mathrm{seam}}(\lambda) := \frac{2D}{2 + \lambda}$. If $D \le 0$, then $m > 0 \ge D$ always, so no such $\lambda > 0$ exists (consistent with $D \le 0 < D_{\mathrm{crit}}$). Assume $D > 0$. By strict unimodality of $\Phi_+(\cdot; \lambda)$ (Lemma 2.2(1)), $a_+^*(\lambda, d) < a_{\mathrm{seam}}(\lambda)$ holds if and only if
$$\frac{\partial \Phi_+}{\partial a}\big(a_{\mathrm{seam}}(\lambda); \lambda\big) < 0. \tag{4.4}$$
Set $x := \frac{\lambda D}{2 + \lambda} \in (0, D)$, so $\lambda \mapsto x$ is a bijection from $(0, \infty)$ onto $(0, D)$ with inverse $\lambda = \frac{2x}{D - x}$, $a_{\mathrm{seam}} = D - x$, and $(1 + \lambda)a_{\mathrm{seam}} = D + x$. At $a = a_{\mathrm{seam}}$:
- $r(a_{\mathrm{seam}}) = \frac{1}{1 + e^{-x}}$, $r((1+\lambda)a_{\mathrm{seam}}) = \frac{1}{1 + e^x}$, so $r(a_{\mathrm{seam}}) - r((1+\lambda)a_{\mathrm{seam}}) = \tanh(x/2)$;
- $r((1+\lambda)a_{\mathrm{seam}})(1 - r((1+\lambda)a_{\mathrm{seam}})) = \frac{1}{4\cosh^2(x/2)}$;
- $\lambda(1 + \lambda)a_{\mathrm{seam}} = \frac{2x}{D - x} \cdot (D + x)$.

Therefore, using $\frac{\partial \Phi_+}{\partial a}(a; \lambda) = (1+\lambda)[r((1+\lambda)a) - r(a) + \lambda(1+\lambda)a\,r((1+\lambda)a)(1-r((1+\lambda)a))]$, condition (4.4) becomes
$$\frac{2x(D + x)}{D - x} \cdot \frac{1}{4\cosh^2(x/2)} < \tanh(x/2) \;\Longleftrightarrow\; \frac{x(D + x)}{D - x} < 2\sinh(x/2)\cosh(x/2) = \sinh x \;\Longleftrightarrow\; D > \frac{x(\sinh x + x)}{\sinh x - x} = F(x).$$
Notice that for every $x > 0$, $\sinh x > x$ implies $F(x) > x$, so any $x > 0$ satisfying $D > F(x)$ **automatically** satisfies $x \in (0, D)$ and thus defines a valid slope $\lambda = \frac{2x}{D - x} > 0$. Consequently, there exists $\lambda > 0$ with $m_+^*(\lambda, d) < D$ if and only if $D > \inf_{x > 0} F(x)$. Since $\lim_{x \downarrow 0} F(x) = +\infty$ ($F(x) \sim 12/x$) and $F(x) > x \to +\infty$ as $x \to \infty$, the infimum is attained as a minimum $D_{\mathrm{crit}} = \min_{x > 0} F(x) > 0$.

To rigorously bracket $D_{\mathrm{crit}}$ between $\log(212)$ and $\log(213)$:
- For $x \in (0, 1]$, $\sinh x - x = \sum_{k=1}^\infty \frac{x^{2k+1}}{(2k+1)!} < \frac{x^3}{6}\sum_{j=0}^\infty (x^2/20)^j \le \frac{10 x^3}{57}$, whence $F(x) > \frac{2x^2}{10x^3/57} = \frac{57}{5x} \ge \frac{57}{5} = 11.4 > 6 > \log(212)$.
- For $x \ge 6$, $F(x) > x \ge 6 > \log(212)$.
- On $[1, 6]$, $x \mapsto x$, $x \mapsto 2x^2$, and $x \mapsto \sinh x - x$ are all strictly positive and strictly increasing, so on every subinterval $[u, v] \subseteq [1, 6]$ we have the unconditional lower bound $F(x) \ge u + \frac{2 u^2}{\sinh v - v}$. Adaptive exact rational interval subdivision of $[1, 6]$ in `verify.py` certifies $F(x) > \log(212)$ for every $x \in [1, 6]$ (hence every $x > 0$), proving $D_{\mathrm{crit}} > \log(212)$ and $d_{\mathrm{crit}} > 213$.
- At the explicit rational point $x = \frac{1879}{500}$, exact rational interval evaluation in `verify.py` certifies $F(\frac{1879}{500}) < \log(213)$, proving $D_{\mathrm{crit}} < \log(213)$ and $d_{\mathrm{crit}} < 214$.

*Part 2.* All four explicit witnesses are certified with strict disjoint exact rational intervals in `verify.py` (Suite 7). $\square$

---

## 5. Honest Scope Caveats and Verification Summary

- **Finite-dimensional scope:** As noted in Reeb and Wolf (2015, Remark 7), $M(\Delta, d)$ is strictly decreasing in $d$ for $\Delta \neq 0$ and converges to $0$ as $d \to \infty$ for any fixed $\Delta \in \mathbb{R}$; hence no nontrivial dimension-independent asymmetry bound exists on infinite-dimensional Hilbert spaces.
- **Non-commuting quantum Chernoff information:** Theorem 3(d) applies to commuting (classical) states $\rho_1, \rho_2$. As explicitly noted by Reeb and Wolf (2015, Section 3.2.2, p. 16), the existence of a quantum state $\sigma$ satisfying $\xi(\rho_1, \rho_2) = D(\sigma \| \rho_1) = D(\sigma \| \rho_2)$ is not known for general non-commuting quantum states, so extending (3.17) to non-commuting quantum states remains open.
- **Monotonicity of the asymmetry gap:** Theorem 1 proves $M(\Delta, d) - M(-\Delta, d) > 0$ for every $\Delta \in (0, \log d]$ and every real $d > 1$. We do not claim monotonicity of the difference $\Delta \mapsto M(\Delta, d) - M(-\Delta, d)$ (nor monotonicity of $d \mapsto M(\Delta, d) - M(-\Delta, d)$); establishing the exact monotonicity properties of the gap itself is left for future work.
- **Independent machine verification:** The standalone verifier `verify.py` (pure Python 3 stdlib, zero floating-point literals or calls, zero `assert` statements, exact rational interval arithmetic with strict zero-tolerance disjoint endpoint separation) performs exact arithmetic checks on the covered cases: selected algebraic and hyperbolic identities of Sections 2–3 at fixed rational inputs (plus interval overlap for Eq. (2.15)), sampled strict dual dominance $M^*(-\lambda, d) > M^*(\lambda, d)$ across $d \in \{2, 3, 5, 10, 100, 213, 214, 1000, 10000, 100000\}$ and $\lambda \in \{\frac{1}{4}, \frac{1}{2}, 1, 2, 5\}$, sampled primal strict inequality $M(\Delta, d) > M(-\Delta, d)$ and dual Rényi inequalities (Theorem 2), the dual cubic leading ratio at $\lambda = \frac{1}{100}$ and Lemma 14 dual bound across four dimensions (while the analytic proof of Proposition 2.6 establishes the primal $O(\Delta^5)$ asymptotic remainder), Theorem 3 applications (certifying both lower and upper bounds on $M(-\frac{1}{2}\log d, d)$ strictly separated from both the Reeb–Wolf polynomial bound and the exact trial mutual information / Chernoff values at $d \in \{2, 4, 10, 50\}$), the global exact state-swap breakdown threshold $d_{\min} = 214$ (via 579 adaptive rational subintervals on $[1, 6]$) and exact $(d = 1000, \Delta = 6)$ state-swap failure (via certified interval enclosure of the exact $\Delta = 6$ slope $\lambda_6$), necessity of both coupling branches (Theorem 4(b)), and message-checked exact negative controls (including `exp_rat_iv` guard).

---

## References

1. D. Reeb and M. M. Wolf, *"Tight Bound on Relative Entropy by Entropy Difference,"* IEEE Transactions on Information Theory, Vol. 61, No. 3, pp. 1458–1473, March 2015. DOI: `10.1109/TIT.2014.2387822`; `arXiv:1304.0036v3`.
2. K. M. R. Audenaert, *"On the asymmetry of the relative entropy,"* `arXiv:1304.0409`, 2013.
3. Y. Sakai and K. Iwata, *"Extremal Relations Between Shannon Entropy and $\ell_\alpha$-Norm,"* `arXiv:1601.07678`, 2016.
4. T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley-Interscience, 2006.
5. R. T. Rockafellar, *Convex Analysis*, Princeton University Press, 1970.
6. J. M. Danskin, *The Theory of Max-Min and its Application to Weapons Allocation Problems*, Springer, 1967.
7. R. G. Gallager, *"Source coding with side information and universal coding,"* MIT LIDS Technical Report LIDS-P-937, 1979.
8. B. Ya. Ryabko, *"Encoding of a source with unknown but ordered probabilities,"* Problems of Information Transmission, Vol. 15, pp. 71–77, 1979.
9. H. Chernoff, *"A measure of asymptotic efficiency for tests of a hypothesis based on the sum of observations,"* Annals of Mathematical Statistics, Vol. 23, pp. 493–507, 1952.
10. M. Ohya, D. Petz, and N. Watanabe, *"On capacities of quantum channels,"* Probability and Mathematical Statistics, Vol. 17, pp. 179–196, 1997.
11. B. Schumacher and M. D. Westmoreland, *"Relative entropy in quantum information theory,"* in *Quantum Computation and Quantum Information: A Millennium Volume*, S. Lomonaco (ed.), AMS Contemporary Mathematics, 2000 (`arXiv:quant-ph/0004045`).
12. A. A. Fedotov, P. Harremoës, and F. Topsøe, *"Refinements of Pinsker's inequality,"* IEEE Transactions on Information Theory, Vol. 49, No. 6, pp. 1491–1498, 2003.
