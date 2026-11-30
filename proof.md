# Complete Resolution of Conjecture 1 of Rotaru, Glineur, and Patrinos (*Mathematical Programming*, 2026)

## Primary Source & Verbatim Open Conjecture

- **Authors:** Teodor Rotaru, François Glineur, and Panagiotis Patrinos
- **Title:** *Exact worst-case convergence rates of gradient descent: a complete analysis for all constant stepsizes over nonconvex and convex functions*
- **Venue / Preprint:** *Mathematical Programming* (2026); `arXiv:2406.17506v2` (January 2026)
- **Target Statement (Section 5.3, Conjecture 1; see also Theorem 2.5 and Proposition 5.9):**
  Let $L > 0$, $\mu \in (-\infty, 0)$, curvature ratio $\kappa := \mu/L < 0$, and normalized stepsize threshold
  $$\overline{\gamma L}_1(\kappa) := \frac{3}{1 + \kappa + \sqrt{1 - \kappa + \kappa^2}} \in \left(\frac{3}{2}, 2\right).$$
  For $N$ steps of gradient descent $x_{i+1} = x_i - \gamma_i \nabla f(x_i)$ on $f \in \mathcal{F}_{\mu, L}$ with variable stepsizes $\gamma_i L \in (0, \overline{\gamma L}_1(\kappa)]$, **Theorem 2.5** (eq. (2.7)) establishes
  $$\frac{1}{2L} \min_{0 \le i \le N} \|\nabla f(x_i)\|^2 \le \frac{f(x_0) - f_*}{1 + \sum_{i=0}^{N-1} \phi(\gamma_i L, \kappa)}$$
  where the piecewise per-step gain is $\phi(h, \kappa) = h(2 - h)$ for $h \in (0, 1]$ and $\phi(h, \kappa) = \frac{h(2 - h)(2 - \kappa h)}{2 - h - \kappa h}$ for $h \in (1, \overline{\gamma L}_1(\kappa)]$ (and without the $+1$ when $f_*$ is replaced by $f(x_N)$). In Section 5.3, Rotaru, Glineur, and Patrinos prove 2D tightness for constant stepsizes (Proposition 5.10) and leave the variable-stepsize lower bound for $\gamma_i L \in (1, \overline{\gamma L}_1(\kappa)]$ as **Conjecture 1**:
  > **Conjecture 1 (Lower bound for $\gamma_i L \in (1, \overline{\gamma L}_1]$):** *There exists a two-dimensional function $f \in \mathcal{F}_{\mu, L}$ interpolating the triplets defined in Proposition 5.9, satisfying*
  > $$\frac{1}{2L}\min_{0 \le i \le N} \|\nabla f(x_i)\|^2 = \frac{f(x_0) - f(x_N)}{\sum_{i=0}^{N-1} \frac{\gamma_i L (2 - \gamma_i L)(2 - \gamma_i \mu)}{2 - \gamma_i L - \gamma_i \mu}}.$$

---

## Executive Summary of Results

We refute Conjecture 1 across **all** weakly convex curvature ratios $\kappa = \mu/L \in (-\infty, 0)$ (for all $N \ge 5$, and all $N \ge 3$ for $\kappa > \kappa_3 \approx -2.052472835$), establish exact higher-dimensional tightness on the boundary alternating family for **all** $N \ge 1$ and **all** $\kappa < 0$, and exhibit an exact strict $d = 2$ vs. $d = 3$ separation on a strictly interior three-step schedule, backed by a 100% zero-float exact rational / polynomial verifier (`verify.py`):

1. **Theorem 1 (Exact Zero-Residual Rational PEP Dual Identity & Strict Necessity):**
   For every $N \ge 1$, every $\kappa < 0$, and every variable schedule $h_i = \gamma_i L \in (1, \overline{\gamma L}_1(\kappa)]$, the slack form of the dual combination in Rotaru–Glineur–Patrinos (Lemma 4.3) yields an explicit zero-residual rational PEP dual identity using only consecutive interpolation slacks $I_{i, i+1}, I_{i+1, i}$ with closed-form multipliers $\alpha_i, \beta_i, p_i, q_i$. Whenever $h_i \in (1, \overline{\gamma L}_1(\kappa))$ strictly and the objective gap is strictly positive ($f(x_0) - f(x_N) > 0$, resp. $f(x_0) - f_* > 0$), all four quantities are strictly positive, proving that **every** worst-case function $f \in \mathcal{F}_{\mu, L}$ in **any** dimension $d \ge 1$ must satisfy Proposition 5.9's norm and consecutive inner-product equalities (with $f_N - f_* = \frac{1}{2}U^2$ for the $f_*$ bound).

2. **Theorem 2 (Complete Refutation of Conjecture 1 for All $\kappa \in (-\infty, 0)$ and All $N \ge 5$, and All $N \ge 3$ for $\kappa > \kappa_3$):**
   **Conjecture 1 is FALSE in every weakly convex regime $\kappa \in (-\infty, 0)$.** Not only does Proposition 5.9's specific alternating-rotation 2D construction fail—**no two-dimensional function $f: \mathbb{R}^2 \to \mathbb{R}$ in $\mathcal{F}_{\mu, L}$** with nonzero gap (under **any** of the $2^{N-1}$ rotation sign sequences) can attain Theorem 2.5 at equality on strictly interior alternating schedules $[h_a, h_b, h_a, h_b, h_a, \dots] \subset (1, \overline{\gamma L}_1(\kappa))^N$ for all $N \ge 5$ (and already for all $N \ge 3$ whenever $\kappa > \kappa_3 \approx -2.052472835$, including standard $L$-smooth nonconvex optimization $\kappa = -1$).

3. **Theorem 3 (Exact All-$N$, All-$\kappa < 0$ Boundary Higher-Dimensional Tightness via Block-Markov `LDL^T` & Strict Interior $d = 2$ vs. $d = 3$ Separation):**
   On the **boundary** alternating family ($h_a = \overline{\gamma L}_1(\kappa), h_b = 1$), Theorem 2.5 **remains exactly tight** for **every** $N \ge 1$ and **every** $\kappa \in (-\infty, 0)$ in dimension $d = \lfloor N/2 \rfloor + 2$ (specifically, **$d = 3$ for $N = 3$**). We construct an explicit closed-form rational **Block-Markov Gram matrix** $M(u) \in \mathbb{Q}(u)^{(N+1)\times(N+1)}$ with an exact block-`LDL^T` factorization $M = \mathcal{L}\,\operatorname{blkdiag}(A, S, \dots, S)\,\mathcal{L}^\top \succeq 0$ (where $S$ has exact rank $1$), prove via 24 all-positive-monomial polynomial identities in $u > 0$ that all $N(N+1)$ pairwise $\mathcal{F}_{\mu, L}$-interpolation inequalities hold, and append the explicit minimizer $(x_*, g_*, f_*) = (x_N - g_N, 0, 0)$ (which satisfies $I_{*, i} \equiv I_{N, i} \ge 0$ and $I_{i, *} \ge 0$, invoking Lemma 5.5 of Rotaru–Glineur–Patrinos for global $f_* = 0$ attainment). Separately, on the strictly interior three-step schedule at $\kappa = -1$, $N = 3$, $h = [\frac{43}{25}, \frac{101}{100}, \frac{43}{25}] \subset (1, \sqrt{3})^3$, an explicit rank-3 rational witness establishes a **strict $d = 2$ vs. $d = 3$ dimension separation** (all-$N$ higher-dimensional tightness for strictly interior schedules remains open).

---

## Setup & Exact Rational Parameterization of All $\kappa \in (-\infty, 0)$

By rescaling $f \mapsto f/L$ and translating $x_N = 0$, we set $L = 1$ and $\mu = \kappa < 0$ without loss of generality. Writing $h_i := \gamma_i L$, $g_i := \nabla f(x_i)$, $f_i := f(x_i)$, the gradient descent iterates satisfy $x_i = \sum_{m=i}^{N-1} h_m g_m$. By the Taylor–Hendrickx–Glineur (2017) interpolation theorem (extended to $\mu < 0$ via minimal curvature subtraction; see Theorem 3.2 and Remark 5.11 of Rotaru–Glineur–Patrinos 2026), a finite set of triplets $\{(x_i, g_i, f_i)\}_{i=0}^N$ with $g_i \in \mathbb{R}^d$ is $\mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$-interpolable if and only if for all $i \ne j$,
$$I_{i, j} := f_i - f_j - \langle g_j, x_i - x_j \rangle - \frac{1}{2(1-\kappa)}\Big(\|g_i - g_j\|^2 + \kappa\|x_i - x_j\|^2 - 2\kappa \langle g_i - g_j, x_i - x_j\rangle\Big) \ge 0.$$
Moreover, when $\|g_i\|^2 = 1$ for all $i$, $f_N = \frac{1}{2}$, and $f_i \ge \frac{1}{2}$ for all $0 \le i \le N$, appending the stationary point $(x_*, g_*, f_*) := (x_N - g_N, 0, 0)$ (which lies in the same span $\mathrm{span}\{g_0, \dots, g_N\}$, preserving ambient dimension $d$) satisfies the exact algebraic identities
$$I_{*, i} \equiv I_{N, i} \ge 0, \qquad I_{i, *} = \left(f_i - \frac{1}{2}\|g_i\|^2\right) + \frac{-\kappa}{2(1-\kappa)}\|x_i - x_* - g_i\|^2 \ge 0 \qquad (\forall\, 0 \le i \le N).$$
Applying Lemma 5.5 of Rotaru–Glineur–Patrinos (`arXiv:2406.17506v2`) to this augmented $(N+2)$-point dataset guarantees an interpolant $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$ attaining its global minimum $f_* = 0$ at $x_* = x_N - g_N$.

### Lemma 1 (Exact Rational Bijection for $\kappa \in (-\infty, 0)$)
The map $u \in (0, \infty) \mapsto \kappa(u) \in (-\infty, 0)$ defined via $r(u) := \frac{1 + 2u}{2 + 2u} \in (\frac{1}{2}, 1)$ by
$$\kappa(u) := \frac{r^2 - 1}{2r - 1} = -\frac{4u + 3}{4u(u + 1)}$$
is a strictly increasing bijection from $(0, \infty)$ onto $(-\infty, 0)$, completely rationalizing $\sqrt{1 - \kappa + \kappa^2}$ and $\overline{\gamma L}_1(\kappa)$:
$$\sqrt{1 - \kappa + \kappa^2} = \frac{4u^2 + 6u + 3}{4u(u + 1)}, \qquad \overline{\gamma L}_1(\kappa(u)) = \frac{3}{r + 1} = \frac{6(u + 1)}{4u + 3}.$$

*Proof.* Direct rational algebra gives $\kappa'(u) = \frac{4u^2 + 6u + 3}{4u^2(u+1)^2} > 0$ for all $u > 0$, with $\lim_{u \to 0^+} \kappa(u) = -\infty$ and $\lim_{u \to \infty} \kappa(u) = 0^-$. Squaring $\frac{4u^2+6u+3}{4u(u+1)}$ yields
$$\frac{(4u^2+6u+3)^2}{16u^2(u+1)^2} = 1 + \frac{4u+3}{4u(u+1)} + \frac{(4u+3)^2}{16u^2(u+1)^2} = 1 - \kappa + \kappa^2.$$
Substituting into $\overline{\gamma L}_1(\kappa) = \frac{3}{1 + \kappa + \sqrt{1-\kappa+\kappa^2}}$ simplifies immediately to $\frac{6(u+1)}{4u+3} = \frac{3}{r+1}$. $\square$

---

## Theorem 1: Exact Zero-Residual Rational PEP Dual Identity & Strict Necessity

**Theorem 1.** *Let $N \ge 1$, $\kappa < 0$, and $h_i \in (1, \overline{\gamma L}_1(\kappa)]$ for $i = 0, \dots, N-1$. Define*
$$\alpha_i := \frac{1 - \kappa h_i}{2 - h_i - \kappa h_i}, \qquad \beta_i := \frac{h_i - 1}{2 - h_i - \kappa h_i}, \qquad p_i := \frac{h_i\bigl(3 - 2(1+\kappa)h_i + \kappa h_i^2\bigr)}{2(2 - h_i - \kappa h_i)}, \qquad q_i := \frac{h_i}{2(2 - h_i - \kappa h_i)}.$$
*Then:*
1. *(Sign & Denominator Positivity)* $2 - h_i - \kappa h_i > 0$, $\alpha_i > 0$, $\beta_i > 0$, $q_i > 0$, and $p_i \ge 0$ (with $p_i > 0$ strictly whenever $h_i < \overline{\gamma L}_1(\kappa)$, and $p_i = 0$ at $h_i = \overline{\gamma L}_1(\kappa)$). Moreover,
   $$p_i + q_i = \Delta_i := \frac{h_i(2 - h_i)(2 - \kappa h_i)}{2(2 - h_i - \kappa h_i)} = \frac{h_i(1 + c_i)}{2}, \qquad c_i := \frac{1 + (1 - h_i)(1 - \kappa h_i)}{2 - h_i - \kappa h_i} \in (-1, 1).$$
2. *(Exact Zero-Residual PEP Dual Identity)* For every sequence $(x_i, g_i, f_i)$ with $x_{i+1} = x_i - h_i g_i$,
   $$f_0 - f_N - \sum_{i=0}^{N-1} \left(p_i \|g_i\|^2 + q_i \|g_{i+1}\|^2\right) \equiv \sum_{i=0}^{N-1}\left(\alpha_i I_{i, i+1} + \beta_i I_{i+1, i}\right).$$
   In particular, for every $f \in \mathcal{F}_{\kappa, 1}$,
   $$f_0 - f_N \ge \Big(\sum_{i=0}^{N-1} \Delta_i\Big)\min_{0 \le i \le N}\|g_i\|^2, \qquad f_0 - f_* \ge \Big(\frac{1}{2} + \sum_{i=0}^{N-1} \Delta_i\Big)\min_{0 \le i \le N}\|g_i\|^2.$$
3. *(Strict Necessity of Proposition 5.9)* Whenever $h_i \in (1, \overline{\gamma L}_1(\kappa))$ strictly for all $i = 0, \dots, N-1$, any function $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^d)$ (in any dimension $d \ge 1$) with strictly positive gap ($f_0 - f_N > 0$, resp. $f_0 - f_* > 0$) achieving equality in the corresponding bound must satisfy, with $U^2 := \min_{0 \le i \le N} \|g_i\|^2 > 0$:
   $$\|g_i\|^2 = U^2 \quad (\forall i), \qquad \langle g_i, g_{i+1} \rangle = c_i U^2 \quad (\forall i < N), \qquad f_i - f_{i+1} = \Delta_i U^2 \quad (\forall i < N)$$
   (and additionally $f_N - f_* = \frac{1}{2} U^2$ for the $f_0 - f_*$ bound).

*Proof.*
For a single step $x_0 - x_1 = h g_0$, note that $I_{0,1} = (f_0 - f_1) - h\langle g_0, g_1\rangle - Q$ and $I_{1,0} = -(f_0 - f_1) + h\|g_0\|^2 - Q$, where
$$Q = \frac{\|g_0\|^2 - 2\langle g_0, g_1\rangle + \|g_1\|^2 + \kappa h^2 \|g_0\|^2 - 2\kappa h(\|g_0\|^2 - \langle g_0, g_1\rangle)}{2(1-\kappa)}.$$
Since $\alpha - \beta = \frac{(1 - \kappa h) - (h - 1)}{2 - h - \kappa h} = 1$, forming $\alpha I_{0,1} + \beta I_{1,0}$ gives coefficient $1$ on $f_0 - f_1$. The coefficient of $\langle g_0, g_1\rangle$ is
$$-\alpha h + (\alpha + \beta)\frac{1 - \kappa h}{1 - \kappa} = \frac{-(1-\kappa h)h + \frac{h(1-\kappa)}{1-\kappa}(1-\kappa h)}{2 - h - \kappa h} = 0$$
identically. Collecting $\|g_0\|^2$ and $\|g_1\|^2$ yields
$$\alpha I_{0,1} + \beta I_{1,0} \equiv (f_0 - f_1) - p \|g_0\|^2 - q \|g_1\|^2,$$
with zero quadratic residual. Since $h \in (1, \overline{\gamma L}_1(\kappa)] \subset (1, 2)$ and $\kappa < 0$, we have $2 - h - \kappa h = (2-h) + |\kappa|h > 0$, $1 - \kappa h > 1 > 0$, $h - 1 > 0$, and the concave quadratic $3 - 2(1+\kappa)h + \kappa h^2$ vanishes at its unique root in $(1, 2)$, namely $\overline{\gamma L}_1(\kappa)$, so $p \ge 0$ (strictly $> 0$ for $h < \overline{\gamma L}_1(\kappa)$). Summing over $i = 0, \dots, N-1$ proves (2), and adding $f_N - f_* \ge \frac{1}{2}\|g_N\|^2$ yields the $f_0 - f_*$ bound.

For (3), if $h_i \in (1, \overline{\gamma L}_1(\kappa))$ strictly, then $\alpha_i, \beta_i, p_i, q_i > 0$ strictly at every step. At equality, every nonnegative term in the difference between the left- and right-hand sides must vanish: hence $\|g_i\|^2 = U^2$ for every $i = 0, \dots, N$, and $I_{i, i+1} = I_{i+1, i} = 0$ for every $i = 0, \dots, N-1$. Adding $I_{i, i+1} = 0$ and $I_{i+1, i} = 0$ eliminates $f_i - f_{i+1}$ and yields a linear equation in $\langle g_i, g_{i+1}\rangle$ whose unique solution is $c_i U^2$; substituting back into $I_{i, i+1} = 0$ gives $f_i - f_{i+1} = \Delta_i U^2$. $\square$

---

## Theorem 2: Complete All-$\kappa < 0$, All-$N$ Refutation of Conjecture 1

**Theorem 2.** *Conjecture 1 of Rotaru, Glineur, and Patrinos (`arXiv:2406.17506v2`, Mathematical Programming 2026) is **FALSE** for every curvature ratio $\kappa = \mu/L \in (-\infty, 0)$ and every horizon $N \ge 5$ (and already for every $N \ge 3$ whenever $\kappa > \kappa_3 \approx -2.052472835$, which includes standard $L$-smooth nonconvex optimization $\kappa = -1$). Specifically, for every $\kappa < 0$ and every $N \ge 5$, there exists an open neighborhood of strictly interior alternating schedules $h = (h_a, h_b, h_a, h_b, h_a, \dots) \in (1, \overline{\gamma L}_1(\kappa))^N$ on which **no two-dimensional function $f: \mathbb{R}^2 \to \mathbb{R}$ in $\mathcal{F}_{\kappa, 1}$** with positive objective gap (under any of the $2^{N-1}$ possible rotation sign patterns) attains Theorem 2.5 at equality.*

*Proof.* By scaling $U = 1$ and working in the exact rational parameterization $\kappa = \kappa(u) = -\frac{4u+3}{4u(u+1)}$ ($u > 0$) of Lemma 1, consider first the boundary alternating 5-step schedule $(h_0, h_1, h_2, h_3, h_4) = (h_a, h_b, h_a, h_b, h_a)$ where
$$h_a = \overline{\gamma L}_1(\kappa(u)) = \frac{6(u + 1)}{4u + 3}, \qquad h_b = 1.$$
Its exact consecutive cosines and function drops are
$$c_a = \frac{4u^2 - 6u - 9}{(2u + 3)^2}, \qquad c_b = \frac{4u(u + 1)}{(2u + 1)(2u + 3)}, \qquad \Delta_a = \frac{6u(u + 1)}{(2u + 3)^2}, \qquad \Delta_b = \frac{8u^2 + 12u + 3}{2(2u + 1)(2u + 3)}.$$
Set $S := \sin\theta_a \sin\theta_b = \sqrt{(1 - c_a^2)(1 - c_b^2)} > 0$, where
$$S^2(u) = \frac{36u(u + 1)(4u + 3)^2(8u^2 + 12u + 3)}{(2u + 1)^2 (2u + 3)^6} > 0 \qquad (\forall u > 0).$$
In $\mathbb{R}^2$, any unit gradient sequence $(g_0, \dots, g_5)$ satisfying $\langle g_i, g_{i+1}\rangle = c_i$ is determined up to orthogonal isometry by $g_0 = (1, 0)$, $g_1 = (\cos\theta_a, \sin\theta_a)$, and a sign vector $(s_1, s_2, s_3, s_4) \in \{+1, -1\}^4$ giving cumulative angles $\phi_0 = 0$, $\phi_1 = \theta_a$, $\phi_{i+1} = \phi_i + s_i \theta_i$ (with $\theta_i = \theta_a$ for even $i$ and $\theta_b$ for odd $i$). There are exactly $2^4 = 16$ possible 2D configurations.

**Step 1 (Distance-2 Sign Forcing — Eliminating 15 of 16 Patterns Without Square Roots).**
For any distance-2 backward pair $(i+2, i)$ with steps $(h_i, h_{i+1})$ and inner product $w := \langle g_i, g_{i+2}\rangle$, the interpolation slack $I_{i+2, i}$ is affine in $w$ with strictly positive slope $\frac{1 - \kappa h_i}{1 - \kappa} > 0$. Evaluating $I_{i+2, i}$ at $w = c_a c_b$ yields exact rational identities in $u > 0$:
- For $(h_i, h_{i+1}) = (h_a, h_b)$ (i.e., pairs $(2, 0)$ and $(4, 2)$):
  $$I_{2, 0}\big|_{w = c_a c_b} = -\frac{3(1-r^2)(2r-1)}{r(2-r)^3} \cdot \frac{1 - \kappa h_a}{1 - \kappa} = -\frac{24 u(u + 1)^2(4u + 3)}{(2u + 1)^2(2u + 3)^3} < 0.$$
  (Equivalently, $I_{2, 0} \ge 0 \iff w \ge u_{\mathrm{lo}}^{(a,b)} = \frac{8u^2(u+1)}{(2u+1)(2u+3)^2}$, with $u_{\mathrm{lo}}^{(a,b)} - c_a c_b = \frac{12u(u+1)(4u+3)}{(2u+1)(2u+3)^3} > 0$ and slope $\frac{1 - \kappa h_a}{1 - \kappa} = \frac{2(u+1)}{2u+1} > 0$.)
- For $(h_i, h_{i+1}) = (h_b, h_a)$ (i.e., pairs $(3, 1)$ and $(5, 3)$):
  $$I_{3, 1}\big|_{w = c_a c_b} \equiv 0 \qquad (\text{equivalently, } u_{\mathrm{lo}}^{(b,a)} \equiv c_a c_b).$$

Now suppose any consecutive pair of rotation steps fails to alternate (i.e., $s_1 = +1$, or $s_2 = -1$ when $s_1 = -1$, etc.: specifically, $s_1 = +1$ gives $\phi_2 - \phi_0 = \theta_a + \theta_b$; $s_2 = s_1$ gives $|\phi_3 - \phi_1| = \theta_a + \theta_b$; $s_3 = s_2$ gives $|\phi_4 - \phi_2| = \theta_a + \theta_b$; $s_4 = s_3$ gives $|\phi_5 - \phi_3| = \theta_a + \theta_b$). In every such case, the corresponding distance-2 inner product is
$$w = \cos(\theta_a + \theta_b) = c_a c_b - S < c_a c_b,$$
strictly violating $I_{i+2, i} \ge 0$ because $I_{i+2, i}(c_a c_b) \le 0$ and the slope in $w$ is strictly positive! Hence **15 of the 16 sign patterns strictly fail** for every $u > 0$, leaving only the unique alternating pattern $(s_1, s_2, s_3, s_4) = (-1, +1, -1, +1)$.

**Step 2 (Eliminating the Unique Surviving Pattern $(-1, +1, -1, +1)$ via $I_{5, 0} < 0$).**
On $(s_1, s_2, s_3, s_4) = (-1, +1, -1, +1)$, every Gram entry $\langle g_i, g_j\rangle = \cos(m\theta_a - n\theta_b)$ lies in $\mathbb{Q}(u)[S]/(S^2 - S^2(u))$. Exact algebraic expansion of $I_{5, 0}$ gives
$$I_{5, 0}(u) = A(u) + B(u)\, S(u),$$
where:
$$A(u) = -\frac{157696u^{10} + 803840u^9 + 1883136u^8 + 3035904u^7 + 4118400u^6 + 4552416u^5 + 3604176u^4 + 1866240u^3 + 589032u^2 + 100602u + 6561}{(2u+1)^3(2u+3)^8} < 0,$$
and
$$A(u)^2 - B(u)^2 S^2(u) = \frac{N_{15}(u)}{(2u+1)^5(2u+3)^{12}} > 0,$$
where every single one of the 16 coefficients of $N_{15}(u)$ is strictly positive:
$$N_{15}(u) = 210305024u^{15} + 1682833408u^{14} + 6138322944u^{13} + 13856649216u^{12} + 22739447808u^{11} + 30724540416u^{10} + 36539334144u^9 + 37492492032u^8 + 31165274880u^7 + 19890759168u^6 + 9403820064u^5 + 3195994320u^4 + 752992848u^3 + 116680824u^2 + 10983114u + 531441.$$
Since $A(u) < 0$ and $A(u)^2 > B(u)^2 S^2(u)$ for every $u > 0$, it follows that $|A(u)| > |B(u)| S(u)$ and therefore
$$I_{5, 0}(u) = A(u) + B(u)\, S(u) < 0 \qquad \forall\, u > 0.$$
Thus all 16 2D sign patterns strictly violate $\mathcal{F}_{\kappa, 1}$-interpolability for every $\kappa \in (-\infty, 0)$.

**Step 3 (Continuity to Strictly Interior Schedules & Extension to All $N \ge 5$).**
For each fixed $u > 0$, the quantity $\max_{\mathbf{s} \in \{\pm 1\}^4} \min_{i \ne j} I_{i,j}(\mathbf{s}; h_a, h_b)$ is continuous in $(h_a, h_b) \in [1, \overline{\gamma L}_1(\kappa)]^2$ and strictly negative at $(\overline{\gamma L}_1(\kappa), 1)$. Hence there exists $\varepsilon(\kappa) > 0$ such that for all strictly interior stepsizes $h_a \in (\overline{\gamma L}_1(\kappa) - \varepsilon, \overline{\gamma L}_1(\kappa))$ and $h_b \in (1, 1 + \varepsilon)$, all 16 2D patterns remain strictly infeasible. By Theorem 1(3), every 2D function attaining Theorem 2.5 on $(h_a, h_b, h_a, h_b, h_a)$ must realize one of these 16 patterns—a contradiction. For any $N > 5$, appending arbitrary steps $h_5, \dots, h_{N-1} \in (1, \overline{\gamma L}_1(\kappa))$ preserves the infeasible 5-step prefix, proving impossibility for all $N \ge 5$.

**Remark ($N \ge 3$ Threshold for $\kappa > \kappa_3$).** At $N = 3$ on $(h_a, h_b, h_a)$, Step 1 already eliminates 3 of the 4 2D sign patterns for all $u > 0$, leaving $(-1, +1)$, on which $I_{3, 0}(u) = A_3(u) + B_3(u) S(u)$ has $A_3(u) < 0$ for all $u > 0$ and
$$A_3(u)^2 - B_3(u)^2 S^2(u) = \frac{36 u(u+1)\bigl(2944u^7 + 11968u^6 + 19168u^5 + 14544u^4 + 4104u^3 - 1188u^2 - 1134u - 243\bigr)}{(2u+1)^3(2u+3)^8}.$$
Shifting $u = \frac{1}{2} + v$ ($v \ge 0$) produces strictly positive coefficients for every power of $v$, proving $I_{3, 0} < 0$ for all $u \ge \frac{1}{2}$ (i.e., all $\kappa \in [-\frac{5}{3}, 0)$; in fact all $u > u_3 \approx 0.400228286$, i.e. $\kappa > \kappa_3 \approx -2.052472835$, which includes $\kappa = -1$ where $u = \frac{\sqrt{3}}{2} \approx 0.866$). $\square$

---

## Theorem 3: Exact All-$N$, All-$\kappa < 0$ Higher-Dimensional Tightness via Block-Markov `LDL^T` Witness

**Theorem 3.** *For every $\kappa = \kappa(u) \in (-\infty, 0)$ ($u > 0$) and every horizon $N \ge 1$, consider the alternating schedule $h = (h_a, h_b, h_a, h_b, \dots)$ with $h_a = \overline{\gamma L}_1(\kappa(u)) = \frac{6(u+1)}{4u+3}$ and $h_b = 1$. Let $r = \frac{1+2u}{2+2u}$, $\rho = \frac{2u}{2u+3} \in (0, 1)$, and $\lambda = \frac{4u^2+6u+3}{(2u+1)(2u+3)} \in (\frac{3}{4}, 1)$, and define the $2 \times 2$ blocks*
$$A := \begin{pmatrix} 1 & c_a \\ c_a & 1 \end{pmatrix}, \qquad B := w_1 w_2^\top = \frac{\rho}{r}\begin{pmatrix} \rho & \rho^2 \\ 1 & \rho \end{pmatrix}, \qquad w_1 := \begin{pmatrix} \rho \\ 1 \end{pmatrix}, \qquad w_2 := \frac{\rho}{r}\begin{pmatrix} 1 \\ \rho \end{pmatrix}.$$
*Let $M^{(2m)} \in \mathbb{Q}(u)^{2m \times 2m}$ ($m = \lceil(N+1)/2\rceil$) be the symmetric Block-Markov matrix with $2 \times 2$ blocks*
$$M^{(2m)}_{[p, q]} := \begin{cases} A & p = q, \\ \lambda^{q - p - 1} B & q > p, \\ \lambda^{p - q - 1} B^\top & p > q, \end{cases}$$
*and let $M_N$ be its leading $(N+1) \times (N+1)$ principal submatrix. Then:*
1. *(Exact Block-`LDL^T` PSD & Exact Rank)* $M^{(2m)} \succeq 0$ with exact rank $m + 1$, and $M_N \succeq 0$ with exact rank $\lfloor N/2 \rfloor + 2$ (in particular, **exact rank $3$ at $N = 3$**).
2. *(Exact All-Pairs $\mathcal{F}_{\kappa, 1}$-Interpolability & Global Attainment)* With $f_N = \frac{1}{2}$ and $f_i = f_{i+1} + \Delta_i$, all $N(N+1)$ pairwise interpolation inequalities $I_{i, j} \ge 0$ hold (with exact equality for $|i - j| = 1$) and $f_i - \frac{1}{2}\|g_i\|^2 \ge 0$ for all $0 \le i \le N$ (attaining $f_* = 0$ at $i = N$). Thus there exists an explicit function $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^{\lfloor N/2 \rfloor + 2})$ attaining Theorem 2.5 with **exact equality** (in both the $f_0 - f_N$ and $f_0 - f_*$ forms).

*Proof.*

### Part 1: Exact Block-`LDL^T` Factorization of $M^{(2m)}$
First, $\det A = 1 - c_a^2 = \frac{36u(u+1)(4u+3)}{(2u+3)^4} > 0$, so $A \succ 0$ for all $u > 0$. Next, direct rational computation gives
$$w_1^\top A^{-1} w_1 = \frac{r(2 - r)}{2r - 1}, \qquad w_2^\top A^{-1} w_2 = \frac{2r - 1}{r(2 - r)}, \qquad w_2^\top A^{-1} w_1 = \frac{r^2 - r + 1}{r(2 - r)} = \lambda.$$
Notice two exact algebraic miracles:
1. Because $B = w_1 w_2^\top$ has rank 1, the transfer matrix $T := A^{-1} B = (A^{-1} w_1) w_2^\top$ satisfies $T^2 = (w_2^\top A^{-1} w_1) T = \lambda T$, so $A T^s = \lambda^{s-1} B$ for all $s \ge 1$.
2. The Schur complement $S := A - B^\top A^{-1} B = A - (w_1^\top A^{-1} w_1) w_2 w_2^\top$ satisfies
   $$\det S = \det A \cdot \bigl(1 - (w_1^\top A^{-1} w_1)(w_2^\top A^{-1} w_2)\bigr) = \det A \cdot (1 - 1) = 0,$$
   and $S_{0,0} = \frac{1 - r^2}{r(2-r)} = \frac{4u + 3}{(2u+1)(2u+3)} > 0$. Thus $S \succeq 0$ has **exact rank $1$** for every $u > 0$.

Now define the stationary Gaussian / block-Markov innovation operator $\mathcal{L}$ whose inverse $\mathcal{L}^{-1}$ is unit lower block-bidiagonal with $I_2$ on the diagonal and $-T^\top = -B^\top A^{-1}$ on the first block subdiagonal. Because $M^{(2m)}_{[p, q]} = A T^{q-p}$ for $q \ge p$, induction on $p$ gives the exact block-`LDL^T` congruence
$$M^{(2m)} = \mathcal{L}\,\operatorname{blkdiag}(A,\, S,\, S,\, \dots,\, S)\,\mathcal{L}^\top \succeq 0.$$
Since $\operatorname{rank}(A) = 2$ and $\operatorname{rank}(S) = 1$, $\operatorname{rank}(M^{(2m)}) = 2 + (m - 1) = m + 1$. Taking the leading $(N+1)\times(N+1)$ principal submatrix preserves positive semidefiniteness (and at $N = 2k$, omitting the last row/column of the final rank-1 innovation block retains rank $k + 2 = \lfloor N/2 \rfloor + 2$; at $N = 2k+1$, $\operatorname{rank}(M_N) = m + 1 = k + 2 = \lfloor N/2 \rfloor + 2$).

### Part 2: Exact All-Pairs Interpolation Proof ($I_{i, j} \ge 0$ for All $0 \le i, j \le N$)
First, $B_{1, 0} = \frac{\rho}{r} = c_b$ and $A_{0, 1} = c_a$, so every consecutive pair $|i - j| = 1$ satisfies $I_{i, j} = 0$ identically by construction. For any non-consecutive pair with block indices $p < q$ ($s := q - p \ge 1$) and parities $a, b \in \{0, 1\}$, set $i = 2p + a$ and $j = 2q + b$. Writing block displacements $u_t := h_a g_{2t} + h_b g_{2t+1}$, we have
$$x_i - x_j = \sum_{t=0}^{s-1} u_{p+t} - a h_a g_{2p} + b h_a g_{2q}.$$
Because $M_{[t, t']} = \lambda^{t' - t - 1} B$ for all $t' > t$, every sum appearing in $\|x_i - x_j\|^2$, $\langle g_i, x_i - x_j\rangle$, $\langle g_j, x_i - x_j\rangle$, and $\|g_i - g_j\|^2$ reduces via the two exact geometric-series identities
$$\sum_{t=0}^{s-1} \lambda^t = \frac{1 - \lambda^s}{1 - \lambda}, \qquad \sum_{0 \le t < t' \le s-1} \lambda^{t' - t - 1} = \frac{s(1 - \lambda) - (1 - \lambda^s)}{(1 - \lambda)^2}$$
to an exact affine-geometric function of $(s, \lambda^{s-1})$:
$$I_{(a, b, \mathrm{dir})}(u, s) = c_0(u) + c_1(u)\, s + c_2(u)\, \lambda(u)^{s-1} \qquad (\forall\, s \ge 1).$$
Its forward difference in $s$ is
$$I(u, s+1) - I(u, s) = c_1(u) - (1 - \lambda(u)) c_2(u) \lambda(u)^{s-1} = \bigl(1 - \lambda(u)^{s-1}\bigr) c_1(u) + \lambda(u)^{s-1}\,\Delta I(u, 1),$$
where $\Delta I(u, 1) := I(u, 2) - I(u, 1) = c_1(u) - (1 - \lambda(u)) c_2(u)$. Since $0 < \lambda(u) < 1$ for all $u > 0$, positivity of $I(u, 1) \ge 0$, $c_1(u) > 0$, and $\Delta I(u, 1) > 0$ implies $I(u, s) \ge 0$ for **all** integers $s \ge 1$ by induction!

Exact symbolic computation in $\mathbb{Q}(u)$ (verified in `verify.py` with independent $s = 4$ cross-checks) yields the following **all-positive-monomial** closed forms across all 8 parity/direction classes:
- For all 4 forward classes: $c_1^{\mathrm{fwd}}(u) = \dfrac{120u^3 + 272u^2 + 198u + 45}{(2u+1)(2u+3)^2} > 0$.
- For all 4 backward classes: $c_1^{\mathrm{bwd}}(u) = \dfrac{4(u+1)(4u+3)(5u+3)}{(2u+1)(2u+3)^2} > 0$.

| Class $(a, b, \mathrm{dir})$ | Exact $I(u, 1)$ | Exact $\Delta I(u, 1) = I(u, 2) - I(u, 1)$ |
|---|---|---|
| $(0, 0, \mathrm{fwd})$ | $\dfrac{12u(u+1)}{(2u+1)(2u+3)^2} > 0$ | $\dfrac{(4u+3)(88u^3+156u^2+78u+9)}{(2u+1)^2(2u+3)^3} > 0$ |
| $(0, 0, \mathrm{bwd})$ | $0$ | $\dfrac{8u(u+1)(4u+3)(5u+3)}{(2u+1)^2(2u+3)^3} > 0$ |
| $(0, 1, \mathrm{fwd})$ | $\dfrac{6(u+1)(32u^2+42u+9)}{(2u+1)(2u+3)^3} > 0$ | $\dfrac{1184u^5+4368u^4+6072u^3+3888u^2+1080u+81}{(2u+1)^2(2u+3)^4} > 0$ |
| $(0, 1, \mathrm{bwd})$ | $\dfrac{12u(u+1)(4u+3)}{(2u+1)(2u+3)^3} > 0$ | $\dfrac{4u(u+1)(4u+3)^2(8u+9)}{(2u+1)^2(2u+3)^4} > 0$ |
| $(1, 0, \mathrm{fwd})$ | $0$ (adjacent pair) | $\dfrac{208u^4+552u^3+516u^2+198u+27}{(2u+1)^2(2u+3)^3} > 0$ |
| $(1, 0, \mathrm{bwd})$ | $0$ (adjacent pair) | $\dfrac{8u(u+1)(4u+3)(5u+3)}{(2u+1)^2(2u+3)^3} > 0$ |
| $(1, 1, \mathrm{fwd})$ | $\dfrac{6(u+1)(4u+3)^2}{(2u+1)(2u+3)^3} > 0$ | $\dfrac{896u^5+3408u^4+4824u^3+3096u^2+864u+81}{(2u+1)^2(2u+3)^4} > 0$ |
| $(1, 1, \mathrm{bwd})$ | $\dfrac{12u(u+1)(4u+3)}{(2u+1)(2u+3)^3} > 0$ | $\dfrac{4u(u+1)(4u+3)^2(8u+9)}{(2u+1)^2(2u+3)^4} > 0$ |

Every single numerator and denominator polynomial has **only strictly nonnegative coefficients in $u > 0$**. Therefore $I_{i, j} \ge 0$ for every $0 \le i, j \le N$, every $N \ge 1$, and every $\kappa \in (-\infty, 0)$. Finally, shifting $f_N = \frac{1}{2}$ yields $f_i \ge \frac{1}{2} = \frac{1}{2}\|g_i\|^2$ for all $0 \le i \le N$; appending $(x_*, g_*, f_*) = (x_N - g_N, 0, 0)$ preserves the ambient span $\mathrm{span}\{g_0, \dots, g_N\}$ (dimension $\lfloor N/2 \rfloor + 2$) and satisfies $I_{*, i} \equiv I_{N, i} \ge 0$ and $I_{i, *} = (f_i - \frac{1}{2}) + \frac{-\kappa}{2(1-\kappa)}\|x_i - x_* - g_i\|^2 \ge 0$ for every $i \in \{0, \dots, N\}$. Applying Lemma 5.5 of Rotaru–Glineur–Patrinos (`arXiv:2406.17506v2`) to this augmented dataset guarantees an interpolant $f \in \mathcal{F}_{\kappa, 1}(\mathbb{R}^{\lfloor N/2 \rfloor + 2})$ with global minimum $f_* = 0$ attaining Theorem 2.5 at exact equality (in both the $f_0 - f_N$ and $f_0 - f_*$ forms). $\square$

### Corollary (Strictly Interior Exact Rational $d = 2$ vs. $d = 3$ Separation at $\kappa = -1, N = 3$)
For standard $L$-smooth nonconvex optimization ($\kappa = -1$, $\overline{\gamma L}_1(-1) = \sqrt{3}$) and the strictly interior rational schedule $h = \left(\frac{43}{25}, \frac{101}{100}, \frac{43}{25}\right) \in (1, \sqrt{3})^3$:
- By Theorem 1(3), Proposition 5.9's conditions are strictly necessary for positive-gap attainment; exact $\mathbb{Q}(\sqrt{D})$ verification proves all $4/4$ possible 2D sign patterns strictly violate $\mathcal{F}_{-1, 1}$-interpolability (**no 2D worst-case function exists**).
- Yet the explicit persymmetric rational Gram matrix $M_3$ with $M_{0,2} = M_{1,3} = \frac{1}{5}$ and $M_{0,3} = \frac{609217}{6375625}$ has exact `LDL^T` rank $3$ ($D_0, D_1, D_2 > 0, D_3 = 0$) and satisfies all $12$ iterate interpolation inequalities $I_{i, j} \ge 0$ plus all $8$ augmented minimizer inequalities $I_{i, *}, I_{*, i} \ge 0$ at $(x_3 - g_3, 0, 0)$, proving **exact attainment in $\mathbb{R}^3$** (via Lemma 5.5 of Rotaru–Glineur–Patrinos).

---

## Honest Scope of Verification (`verify.py`)

Every verification claim below is executed by the standalone zero-float script `verify.py` (AST-enforced zero float literals, zero `float()` calls, zero floating-point library imports):

| Component | Exact Method in `verify.py` | Scope Verified |
|---|---|---|
| Theorem 1 (PEP Dual Identity) | Exact `Fraction` Gram-matrix identity & `LDL^T` slack check (`S_slack == 0`) | 8 diverse finite variable schedules across $N \in \{1, 2, 3, 4, 5, 6, 12, 16\}$ and $\kappa \in [-5, -1/10]$ (all-$N$ proof is analytical in Section 2) |
| Lemma 1 (Rational Bijection) | Exact polynomial/rational arithmetic in $\mathbb{Q}(u)$ | **All** $u > 0$ ($\kappa \in (-\infty, 0)$) identically |
| Theorem 2a (All-$\kappa$ 2D Refutation) | Exact $\mathbb{Q}(u)[S]$ distance-2 sign forcing + all-positive-monomial $N_{15}(u) > 0$, $A(u) < 0$ | **All** $u > 0$ ($\kappa \in (-\infty, 0)$), $N \ge 5$ (and $N \ge 3$ for all $u \ge \frac{1}{2}$, i.e. $\kappa \in [-\frac{5}{3}, 0)$) |
| Theorem 2b (Strictly Interior 2D Refutations) | Exact $\mathbb{Q}(\sqrt{D})$ norm comparisons across all $2^{N-1}$ sign patterns | 4 strictly interior rational schedules: $(N=3, \kappa=-1)$ and $(N=5, \kappa \in \{-1/2, -1, -5\})$ |
| Theorem 3a (All-$N$, All-$\kappa$ Boundary Block-Markov Witness) | Exact $\mathbb{Q}(u)$ block-`LDL^T` identities ($\det S \equiv 0$, $T^2 \equiv \lambda T$) + all 24 positive-monomial certificates + $s=4$ cross-check (paired with analytical geometric-sum derivation & Lemma 5.5) | **All** $u > 0$ ($\kappa \in (-\infty, 0)$) and **all** $N \ge 1$ on the boundary alternating family |
| Theorem 3b (Concrete Rational `LDL^T` Sweep) | Exact `Fraction` `LDL^T` factorization (`0` residual) + all $N(N+1)$ pairs $I_{i,j} \ge 0$ + all $2(N+1)$ minimizer slacks $I_{i,*}, I_{*,i} \ge 0$ (invoking Lemma 5.5) | 49 concrete boundary instances ($7$ rational $u \in [\frac{1}{10}, 10]$ $\times$ $7$ horizons $N \in \{3, 4, 5, 7, 8, 11, 15\}$) |
| Theorem 3c (Strictly Interior Rank-3 Separation) | Exact `Fraction` `LDL^T` (rank $3$, $D_3 = 0$) + all 12 iterate pairs $I_{i,j} \ge 0$ + all 8 minimizer slacks $I_{i,*}, I_{*,i} \ge 0$ (invoking Lemma 5.5) | $\kappa = -1, N = 3, h = (\frac{43}{25}, \frac{101}{100}, \frac{43}{25})$ |
| Hygiene & Zero-Float Enforcement | AST walk + JSON syntax parse + regex host-path scan | `verify.py`, `proof.md`, `prior-art.json` |
