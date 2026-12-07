# Exact Rényi–Pinsker Phase Transitions and Sixth-Order Rational Lower Bounds: Complete Resolution of Gilardoni's Open Questions

## Abstract

In his foundational work on Pinsker- and Vajda-type inequalities for Csiszár $f$-divergences (*IEEE Trans. Inf. Theory* **56**(11):5377–5386, 2010, DOI `10.1109/TIT.2010.2068710`; preprint `arXiv:cs/0603097v2`, 2006), Gustavo L. Gilardoni established the generalized Rényi–Pinsker inequality $D_\alpha(P \| Q) \ge \frac{\alpha}{2} V(P, Q)^2$ (with $V(P, Q) = \int |dP - dQ| \in [0, 2]$) for all orders $\alpha \in (0, 1]$ (Corollaries 6 and 9 of the 2010 article, with Corollary 9 stating the Rényi quartic bound for $0 < \alpha < 1$ and $\alpha = 1$ following by limit or the separate KL bound), showed that it fails for every $\alpha > \alpha_1^\star := \frac{1}{2} + \frac{3}{10}\sqrt{5} = \frac{5 + 3\sqrt{5}}{10} \approx 1.17082039$, and explicitly left three problems open:

1. **Remark 2 (`arXiv:cs/0603097v2`, Section 3; retained as Remark 2 in the 2010 IEEE article):** whether $D_\alpha(P \| Q) \ge \frac{\alpha}{2} V(P, Q)^2$ holds globally for $1 < \alpha \le \frac{5 + 3\sqrt{5}}{10}$;
2. **Rational sixth-order generator conjecture (`arXiv:cs/0603097v2`, Section 5, Eq. (14), label `ineq.log.6`; retained as Eq. (15) in the 2010 IEEE article):** the conjectured sixth-order rational lower bound for $u - 1 - \log u$; and
3. **Asymptotic weight-mismatch surplus conjecture (`arXiv:cs/0603097v2`, Section 5, following Eq. (15), label `eqn.surplus`; Section V of the 2010 IEEE article discusses the weight mismatch while omitting this explicit asymptotic conjecture):** the conjectured sixth-order asymptotic surplus $\bigl(\frac{1}{270} - \frac{41}{12150}\bigr) v^6 = \frac{2}{6075} v^6$ for the coupled rational $f$-divergence $J(P, Q)$.

We resolve all three open problems completely and affirmatively, and determine the exact optimal Rényi–Pinsker constant $c(\alpha) := \inf_{P \neq Q} D_\alpha(P \| Q) / V(P, Q)^2$ across all orders $\alpha \in (0, \infty]$:

- **Theorem 1 (Exact Critical Threshold $\alpha_1^\star = \frac{5 + 3\sqrt{5}}{10}$):** For positive finite orders $\alpha \in (0, \infty)$, $D_\alpha(P \| Q) \ge \frac{\alpha}{2} V(P, Q)^2$ holds for all probability measures $P, Q$ **if and only if** $0 < \alpha \le \alpha_1^\star$. Our proof introduces a pure-rational log-derivative reduction that eliminates irrational powers $u^\alpha$ and produces an exact rational bivariate Bernstein positivity certificate on $\alpha \in [1, \frac{6}{5}]$, yielding the uniform sixth-order power-divergence bound $D_{(1-\alpha)}(P, Q) \ge \frac{1}{2}V^2 + \frac{2 - \alpha(\alpha-1)}{72}V^4 + \frac{1}{600}V^6$ and the exact critical expansion $L_{\alpha_1^\star}(v) = \frac{\alpha_1^\star}{2}v^2 + \frac{\alpha_1^\star}{375}v^6 + O(v^8)$.
- **Theorem 2 (Exact Parametric Rényi–TV Curve & Complete Three-Phase Classification of $c(\alpha)$):** Building on the binary reduction and implicit frontier of Gilardoni (2006/2010) and Sason (2015, `arXiv:1501.03616`), together with the pointwise boundary transition $t \ge 1/\alpha$ (already implied by Gilardoni's 2010 *C. R. Math.* corrigendum case (i) applied to $f(r) = r^\alpha - 1$ with base measure $Q$, and stated explicitly for Rényi divergence by Grosse et al. 2025, `arXiv:2501.11473`), we obtain for every $\alpha \in (1, \infty)$ an exact elementary closed-form parametrization of the interior optimal curve in terms of the likelihood-ratio parameter $s = r_2 / r_1 \in (1, \infty)$ (noting that inverting $s = s(t)$ for prescribed $t$ remains implicit), and prove that $c(\alpha)$ exhibits three exact phases separated by $\alpha_1^\star = \frac{5+3\sqrt{5}}{10}$ and $\alpha_2^\star := 1/t_\star \approx 1.39795255$ (where $t_\star \approx 0.71533186$ is the unique root of $2\log(1-t) + \frac{t}{1-t} = 0$ on $(\frac{1}{2}, 1)$):
  - **Phase I ($0 < \alpha \le \alpha_1^\star$):** $c(\alpha) = \frac{\alpha}{2}$ (unattained local $V \to 0$ infimum);
  - **Phase II ($\alpha_1^\star < \alpha < \alpha_2^\star$):** $c(\alpha) < \min(\frac{\alpha}{2}, c_\infty)$ strictly, attained at an interior binary pair;
  - **Phase III ($\alpha_2^\star \le \alpha \le \infty$):** universal boundary saturation $c(\alpha) \equiv c_\infty := \frac{-\log(1 - t_\star)}{4 t_\star^2} = \frac{1}{8 t_\star(1 - t_\star)} \approx 0.6138518706$ (improving the classical $\frac{1}{2}V^2$ constant by $+22.77\%$, and extending the $\alpha \ge 2$ saturation already implied by Sason's $\alpha = 2$ curve all the way down to the sharp onset $\alpha_2^\star$). On general probability spaces, for $P \neq Q$, equality $D_\alpha(P \| Q) = c_\infty V(P, Q)^2$ holds if and only if $P = Q(\cdot \mid A)$ for a measurable event $A$ with $Q(A) = 1 - t_\star$ (equivalently $dP/dQ = \frac{1}{1 - t_\star}\mathbf{1}_A$ $Q$-a.e., while $P = Q$ gives trivial equality $0 = 0$); among binary distributions on a $2$-point space, $(P, Q) = ((0, 1), (t_\star, 1 - t_\star))$ is unique up to relabeling.
- **Theorem 3 (Resolution of Conjecture `ineq.log.6`):** Proves Gilardoni's sixth-order rational bound for $u - 1 - \log u$ on all $u > 0$ via an exact rational derivative factorization whose numerator polynomial $Q_6(u)$ has all seven rational coefficients strictly positive.
- **Theorem 4 (Resolution of Conjecture `eqn.surplus`, General Non-Asymptotic Weight-Mismatch Bound, and Recovery of Topsøe's $\frac{1}{270}$):** Proves for arbitrary $c_2, c_4 > 0$ and $a_2, a_4 \in (0, 1)$ the global non-asymptotic bound $J_{c_2,a_2;c_4,a_4}(P, Q) \ge c_2 V^2 + c_4 V^4 + \frac{6 c_2 c_4 (a_2 - a_4)^2}{c_2 + 6 c_4 V^2} V^6$ and exact expansion through $O(v^8)$, confirming Gilardoni's $\frac{2}{6075} v^6$ surplus, proving that the eighth-order coefficient $-\frac{266}{2460375}$ is strictly negative (so the uncorrected sixth-order polynomial $\frac{1}{2}V^2 + \frac{1}{36}V^4 + \frac{2}{6075}V^6$ fails globally, whereas the denominator $1 + \frac{1}{3}V^2$ provides a clean global correction and via $\frac{1}{1+x} \ge 1 - x$ yields the denominator-free global eighth-order polynomial bound $J \ge \frac{1}{2}V^2 + \frac{1}{36}V^4 + \frac{2}{6075}V^6 - \frac{2}{18225}V^8$), and combining with Theorem 3 to recover via Gilardoni's decomposition the sixth-order KL constant $\frac{41}{12150} + \frac{2}{6075} = \frac{1}{270}$ (proved by Topsøe 2001, Thm. 1.3, who also stated the $\frac{221}{340200}V^8$ term, with the exact KL frontier and full eighth-order proof given by Fedotov–Harremoës–Topsøe 2003, Thms. 1 & 7).

All algebraic identities, Bernstein certificates, interval enclosures, and witnesses are machine-verified in exact zero-float rational arithmetic by `verify.py`.

---

## 1. Setup, Conventions, and Core Lemmas

Throughout, $P$ and $Q$ are probability measures on a measurable space $(\Omega, \mathcal{F})$ with Radon–Nikodym densities $p = dP/d\mu$ and $q = dQ/d\mu$ with respect to a common $\sigma$-finite dominating measure $\mu$ (e.g., $\mu = P + Q$). Following Gilardoni (2006, 2010), van Erven & Harremoës (2014), and Sason & Verdú (2016), we define:

- **Variational ($L^1$) distance:**
  $$V(P, Q) := \int_\Omega |p - q|\,d\mu \in [0, 2], \qquad \mathrm{TV}(P, Q) := \frac{1}{2} V(P, Q) \in [0, 1].$$
- **Csiszár $f$-divergence:** For a convex function $f : (0, \infty) \to \mathbb{R}$ with $f(1) = 0$,
  $$D_f(P, Q) := \int_\Omega p\, f\!\left(\frac{q}{p}\right) d\mu,$$
  with standard perspective conventions $0 \cdot f(0/0) := 0$, $p \cdot f(0) := p \lim_{u \downarrow 0} f(u)$, and $0 \cdot f(q/0) := q \lim_{u \to \infty} f(u)/u$.
- **Kullback–Leibler divergence:** Taking $f_{\mathrm{KL}}(u) = u - 1 - \log u$ gives $D(P \| Q) = D_{f_{\mathrm{KL}}}(P, Q) = \int_\Omega p \log(p/q)\,d\mu$ (natural logarithm throughout).
- **Relative information of type $(1 - \alpha)$:** For $\alpha \in \mathbb{R} \setminus \{0, 1\}$,
  $$D_{(1 - \alpha)}(P, Q) := \frac{1}{\alpha(\alpha - 1)}\left[\int_\Omega p^\alpha q^{1 - \alpha}\,d\mu - 1\right] = D_{f_\alpha}(P, Q), \qquad f_\alpha(u) := \frac{u^{1 - \alpha} - 1 - (1 - \alpha)(u - 1)}{\alpha(\alpha - 1)}.$$
  By continuity as $\alpha \to 1$, we define $f_1(u) := \lim_{\alpha \to 1} f_\alpha(u) = u - 1 - \log u = f_{\mathrm{KL}}(u)$ and $D_{(0)}(P, Q) := D_{f_1}(P, Q) = D(P \| Q)$ (the Kullback–Leibler divergence). Note that for all $\alpha > 0$ (including $\alpha = 1$), $f_\alpha(1) = f_\alpha'(1) = 0$, $f_\alpha'(u) = \frac{1 - u^{-\alpha}}{\alpha}$, $f_\alpha''(u) = u^{-\alpha - 1} > 0$, and $f_\alpha^{(k)}(1) = (-1)^k \prod_{j=1}^{k-2}(\alpha + j)$ for all $k \ge 2$ (with empty product equal to $1$ at $k = 2$).
- **Rényi divergence of order $\alpha$:** For $\alpha \in (0, \infty) \setminus \{1\}$,
  $$D_\alpha(P \| Q) := \frac{1}{\alpha - 1}\log\int_\Omega p^\alpha q^{1 - \alpha}\,d\mu = \frac{1}{\alpha - 1}\log\!\Bigl(1 + \alpha(\alpha - 1) D_{(1 - \alpha)}(P, Q)\Bigr)$$
  (denoted $\mathcal{I}_\alpha(P, Q)$ in Gilardoni 2006/2010), with $D_1(P \| Q) := D(P \| Q)$ and $D_\infty(P \| Q) := \log \operatorname*{ess\,sup}_P (p/q)$. For $\alpha > 1$, if $P \not\ll Q$ then $D_\alpha(P \| Q) = D_{(1-\alpha)}(P, Q) = +\infty$.
- **Optimal Rényi–Pinsker curve and constant:** For $\alpha \in (0, \infty]$ and $v \in (0, 2)$,
  $$L_\alpha(v) := \inf_{V(P, Q) = v} D_\alpha(P \| Q), \qquad c(\alpha) := \inf_{P \neq Q} \frac{D_\alpha(P \| Q)}{V(P, Q)^2} = \inf_{v \in (0, 2)} \frac{L_\alpha(v)}{v^2}.$$

### Lemma 1.1 (Rational-Generator Convexity and Hölder Lower Bound; cf. Gilardoni 2006/2010)

For any even integer $k \ge 2$ and any weight $a \in (0, 1)$, define
$$g_{k, a}(u) := \frac{(u - 1)^k}{\bigl[1 + a(u - 1)\bigr]^{k - 1}}, \qquad u > 0.$$
Then:
1. For all $u > 0$,
   $$g_{k, a}'(u) = \frac{(u - 1)^{k - 1}\bigl(k + a(u - 1)\bigr)}{\bigl[1 + a(u - 1)\bigr]^k}, \qquad g_{k, a}''(u) = \frac{k(k - 1)(u - 1)^{k - 2}}{\bigl[1 + a(u - 1)\bigr]^{k + 1}} \ge 0$$
   (strictly positive for $u \neq 1$), so $g_{k, a}$ is strictly convex on $(0, \infty)$ with $g_{k, a}(1) = g_{k, a}'(1) = 0$.
2. Its perspective function extends continuously to $[0, \infty)^2 \setminus \{(0, 0)\}$ via
   $$p\, g_{k, a}\!\left(\frac{q}{p}\right) = \frac{(q - p)^k}{\bigl((1 - a) p + a q\bigr)^{k - 1}}.$$
3. For all probability measures $P, Q$,
   $$D_{g_{k, a}}(P, Q) = \int_\Omega \frac{(q - p)^k}{\bigl((1 - a) p + a q\bigr)^{k - 1}}\,d\mu \;\ge\; V(P, Q)^k,$$
   with equality if and only if $|q - p| = V(P, Q)\bigl((1 - a)p + a q\bigr)$ $\mu$-a.e.

**Proof.** Writing $x = u - 1$ and $d = 1 + a x = (1 - a) + a u > 0$, differentiation yields
$$g_{k, a}'(u) = \frac{k x^{k-1}(1 + a x) - (k - 1)a x^k}{d^k} = \frac{x^{k-1}(k + a x)}{d^k},$$
and differentiating once more gives
$$g_{k, a}''(u) = \frac{\bigl[k(k-1)x^{k-2} + k a x^{k-1}\bigr](1 + a x) - k a x^{k-1}(k + a x)}{d^{k+1}} = \frac{k(k-1)x^{k-2}}{d^{k+1}}.$$
All $x^{k-1}$ and $x^k$ terms cancel identically; since $k - 2$ is even and $d > 0$, $g_{k, a}''(u) > 0$ for all $u \neq 1$. Part (2) follows by multiplying numerator and denominator of $p g_{k, a}(q/p)$ by $p^{k-1}$ and noting $(1 - a)p + a q > 0$ whenever $(p, q) \neq (0, 0)$ and $a \in (0, 1)$. For Part (3), let $m := (1 - a)p + a q$; then $\int_\Omega m\,d\mu = 1$ and Hölder's inequality with conjugate exponents $k$ and $k/(k-1)$ gives
$$V(P, Q) = \int_\Omega \frac{|q - p|}{m^{(k-1)/k}} \cdot m^{(k-1)/k}\,d\mu \;\le\; \left(\int_\Omega \frac{(q - p)^k}{m^{k-1}}\,d\mu\right)^{1/k} \left(\int_\Omega m\,d\mu\right)^{(k-1)/k} = D_{g_{k, a}}(P, Q)^{1/k},$$
with equality iff $|q - p|/m$ is constant $\mu$-a.e., which forces the constant to be $V(P, Q)$. $\square$

### Lemma 1.2 (Pure-Rational Log-Derivative Reduction for Power Divergences)

Let $\alpha > 0$ and let $R : (0, \infty) \to \mathbb{R}$ be $C^2$ with $R(1) = R'(1) = 0$. Suppose that for all $u > 0$:
$$(i)\;\; 1 - \alpha R'(u) > 0, \qquad (ii)\;\; 1 - \alpha R'(u) - u R''(u) > 0 \quad \text{for all } u \in (0, \infty) \setminus \{1\}.$$
Then $f_\alpha(u) > R(u)$ for all $u \in (0, \infty) \setminus \{1\}$ (where $f_1(u) := u - 1 - \log u$). Moreover, if $R = \sum_{j=1}^m c_j g_{k_j, a_j}$ with $c_j > 0$, even $k_j \ge 2$, and $a_j \in (0, 1)$, then $D_{f_\alpha}(P, Q) \ge D_R(P, Q)$ for all probability measures $P, Q$.

**Proof.** Define $\Phi(u) := \alpha \log u + \log\bigl(1 - \alpha R'(u)\bigr)$ on $(0, \infty)$. By $(i)$, $\Phi$ is well-defined and $C^1$ on $(0, \infty)$ with $\Phi(1) = 0$ and
$$\Phi'(u) = \frac{\alpha}{u} - \frac{\alpha R''(u)}{1 - \alpha R'(u)} = \alpha\,\frac{1 - \alpha R'(u) - u R''(u)}{u\bigl(1 - \alpha R'(u)\bigr)}.$$
By $(i)$ and $(ii)$, $\Phi'(u) > 0$ for all $u \neq 1$, so $\Phi(u) < 0$ on $(0, 1)$ and $\Phi(u) > 0$ on $(1, \infty)$. Exponentiating and dividing by $\alpha u^\alpha > 0$ shows that
$$f_\alpha'(u) - R'(u) = \frac{1 - u^{-\alpha}}{\alpha} - R'(u) = \frac{u^\alpha(1 - \alpha R'(u)) - 1}{\alpha u^\alpha}$$
is strictly negative on $(0, 1)$ and strictly positive on $(1, \infty)$. Since $f_\alpha(1) - R(1) = 0$, we obtain $f_\alpha(u) > R(u)$ for all $u \neq 1$. Finally, for $R = \sum_{j=1}^m c_j g_{k_j, a_j}$: as $u \downarrow 0$, $R(0) < \infty$ while $f_\alpha(0) \ge R(0)$ by continuity (with $f_\alpha(0) = +\infty$ for $\alpha \ge 1$); as $u \to \infty$, $\lim_{u\to\infty} f_\alpha(u)/u \ge \lim_{u\to\infty} R(u)/u$ by dividing $f_\alpha(u) > R(u)$ by $u$ and taking $u \to \infty$. Thus $p f_\alpha(q/p) \ge p R(q/p)$ holds pointwise everywhere on $\Omega$, and integrating yields $D_{f_\alpha}(P, Q) \ge D_R(P, Q)$. $\square$

### Lemma 1.3 (Exact Binary Reduction and Boundary Threshold for $\alpha > 1$; cf. Gilardoni 2006/2010, Sason 2015, Grosse et al. 2025)

Let $\alpha \in (1, \infty)$ and $v = 2t \in (0, 2)$. For $p \in [0, 1 - t]$, define
$$\psi_\alpha(p, t) := \begin{cases} p^\alpha (p + t)^{1 - \alpha} + (1 - p)^\alpha (1 - p - t)^{1 - \alpha}, & p \in [0, 1 - t), \\ +\infty, & p = 1 - t, \end{cases}$$
with the boundary conventions $0^\alpha t^{1-\alpha} := 0$ at $p = 0$ and $\frac{1}{\alpha - 1}\log(+\infty) := +\infty$. Then:
1. $L_\alpha(2t) = \inf_{p \in [0, 1 - t)} \frac{1}{\alpha - 1}\log \psi_\alpha(p, t)$, and for every $P, Q$ with $V(P, Q) = 2t$, setting $A := \{p > q\}$ and $p_0 := P(A^c) \in [0, 1 - t]$ gives $Q(A^c) = p_0 + t$ and $D_\alpha(P \| Q) \ge \frac{1}{\alpha - 1}\log \psi_\alpha(p_0, t)$.
2. For each fixed $t \in (0, 1)$, $p \mapsto \psi_\alpha(p, t)$ is strictly convex on $[0, 1 - t)$ with derivative
   $$\frac{\partial \psi_\alpha}{\partial p}(p, t) = \phi_\alpha(r_1) - \phi_\alpha(r_2), \qquad r_1 := \frac{p}{p + t} \in [0, 1 - t), \quad r_2 := \frac{1 - p}{1 - p - t} \in \left[\frac{1}{1 - t}, \infty\right),$$
   where $\phi_\alpha(r) := \alpha r^{\alpha - 1} - (\alpha - 1) r^\alpha$.
3. If $t \ge \frac{1}{\alpha}$, then $\psi_\alpha(\cdot, t)$ attains its unique minimum on $[0, 1 - t)$ at $p^\star(t, \alpha) = 0$, yielding $L_\alpha(2t) = -\log(1 - t)$ (implied by Gilardoni's 2010 *C. R. Math.* corrigendum case (i) with base measure $Q$ and $f(r) = r^\alpha - 1$, where the tangent ordinate $-g$ at $r = 1$ satisfies $-g(0) = -g(\alpha/(\alpha - 1)) = -1$, i.e., $g(0) = g(\alpha/(\alpha - 1)) = 1$, giving $V \ge 2/\alpha$ with the endpoint by continuity, and stated explicitly for Rényi divergence in Grosse et al. 2025, `arXiv:2501.11473`, Theorem 8 and Remark 9).
4. If $0 < t < \frac{1}{\alpha}$, then $\psi_\alpha(\cdot, t)$ attains its unique minimum at an interior point $p^\star(t, \alpha) \in (0, 1 - t)$ uniquely characterized by $\phi_\alpha(r_1) = \phi_\alpha(r_2)$.

**Proof.** (1) Let $A = \{p > q\}$. Since $P(A) - Q(A) = \frac{1}{2}\int |p - q|\,d\mu = t$, we have $Q(A^c) - P(A^c) = t$. Applying the Data Processing Inequality for Rényi divergence (van Erven & Harremoës 2014, Theorem 9; see also Gilardoni 2006, *C. R. Math.*, Prop. 2.1, and Sason 2015, Lemma 2) to the binary partition $\{A^c, A\}$ gives $D_\alpha(P \| Q) \ge D_\alpha(\mathrm{Bern}(p_0) \| \mathrm{Bern}(p_0 + t)) = \frac{1}{\alpha - 1}\log \psi_\alpha(p_0, t)$ (if $p_0 = 1 - t$, then $Q(A) = 0 < P(A) = t$ so $P \not\ll Q$ and $D_\alpha(P \| Q) = +\infty = \frac{1}{\alpha - 1}\log \psi_\alpha(1 - t, t)$). Conversely, for any $p \in [0, 1 - t)$, the binary pair $\mathrm{Bern}(p), \mathrm{Bern}(p + t)$ achieves $V = 2t$ and $D_\alpha = \frac{1}{\alpha - 1}\log \psi_\alpha(p, t)$.

(2) Direct differentiation of $x^\alpha y^{1-\alpha}$ gives $\frac{\partial}{\partial p}[p^\alpha(p+t)^{1-\alpha}] = \phi_\alpha(r_1)$ and $\frac{\partial}{\partial p}[(1-p)^\alpha(1-p-t)^{1-\alpha}] = -\phi_\alpha(r_2)$. Since $\phi_\alpha'(r) = \alpha(\alpha - 1) r^{\alpha - 2}(1 - r)$, $\phi_\alpha$ is strictly increasing on $(0, 1)$ (from $0$ to $1$) and strictly decreasing on $(1, \infty)$ (from $1$ to $-\infty$). Because $\frac{\partial r_1}{\partial p} = \frac{t}{(p+t)^2} > 0$ and $\frac{\partial r_2}{\partial p} = \frac{t}{(1-p-t)^2} > 0$, we have $\frac{\partial^2 \psi_\alpha}{\partial p^2}(p, t) = \phi_\alpha'(r_1)\frac{\partial r_1}{\partial p} - \phi_\alpha'(r_2)\frac{\partial r_2}{\partial p} > 0$ on $(0, 1 - t)$.

(3)–(4) As $p \downarrow 0$, $r_1 \downarrow 0$ and $r_2 \downarrow (1 - t)^{-1}$, so
$$\lim_{p \downarrow 0} \frac{\partial \psi_\alpha}{\partial p}(p, t) = 0 - \phi_\alpha\!\left(\frac{1}{1 - t}\right) = \frac{\alpha t - 1}{(1 - t)^\alpha}.$$
As $p \uparrow 1 - t$, $\psi_\alpha(p, t) \to +\infty$. By strict convexity, $p^\star = 0$ iff $\alpha t \ge 1$ (giving $\psi_\alpha(0, t) = (1 - t)^{1 - \alpha}$ and $L_\alpha(2t) = -\log(1 - t)$), and $p^\star \in (0, 1 - t)$ is the unique root of $\phi_\alpha(r_1) = \phi_\alpha(r_2)$ iff $\alpha t < 1$. $\square$

### Lemma 1.4 (Exact Universal Boundary Constant $c_\infty$ and Threshold $\alpha_2^\star$)

Define $\eta(t) := 2\log(1 - t) + \frac{t}{1 - t}$ and $\varphi(t) := \frac{-\log(1 - t)}{4 t^2}$ for $t \in (0, 1)$. Then:
1. $\eta$ has a unique zero $t_\star \in (0, 1)$, which lies in $(\frac{1}{2}, 1)$ and satisfies the exact outward-rounded rational enclosure
   $$t_\star \in \left[\frac{715331862959}{10^{12}},\; \frac{715331862960}{10^{12}}\right] \quad (t_\star \approx 0.715331862959).$$
2. $\varphi(t)$ is strictly decreasing on $(0, t_\star]$ and strictly increasing on $[t_\star, 1)$, attaining its unique global minimum on $(0, 1)$ at $t = t_\star$ with exact value
   $$c_\infty := \varphi(t_\star) = \frac{-\log(1 - t_\star)}{4 t_\star^2} = \frac{1}{8 t_\star(1 - t_\star)} \approx 0.613851870571,$$
   and $\alpha_2^\star := \frac{1}{t_\star} \approx 1.397952547316$.
3. For every $\alpha \in (0, \infty]$, $c(\alpha) \le c_\infty$.

**Proof.** We compute $\eta'(t) = -\frac{2}{1 - t} + \frac{1}{(1 - t)^2} = \frac{2t - 1}{(1 - t)^2}$, so $\eta(0) = 0$, $\eta$ strictly decreases on $(0, \frac{1}{2}]$ to $\eta(\frac{1}{2}) = 1 - 2\log 2 < 0$, and strictly increases on $[\frac{1}{2}, 1)$ to $+\infty$. Hence $\eta$ has a unique zero $t_\star \in (\frac{1}{2}, 1)$, enclosed by evaluating $\eta$ in outward-rounded rational interval arithmetic (`verify.py`, Section 2). Next, $\varphi'(t) = \frac{\eta(t)}{4 t^3}$, which is strictly negative on $(0, t_\star)$ and strictly positive on $(t_\star, 1)$. Since $\eta(t_\star) = 0$ implies $-\log(1 - t_\star) = \frac{t_\star}{2(1 - t_\star)}$, substituting gives $c_\infty = \frac{1}{8 t_\star(1 - t_\star)}$. Finally, for $P = (0, 1)$ and $Q = (t_\star, 1 - t_\star)$ we have $V(P, Q) = 2 t_\star$ and $D_\alpha(P \| Q) = -\log(1 - t_\star)$ identically for all $\alpha \in (0, \infty]$, so $c(\alpha) \le \frac{-\log(1 - t_\star)}{4 t_\star^2} = c_\infty$. $\square$

---

## 2. Theorem 1: Complete Resolution of Gilardoni's Remark 2 and Exact Threshold $\alpha_1^\star = \frac{5 + 3\sqrt{5}}{10}$

### Theorem 1 (Sharp Rényi–Pinsker Threshold and Uniform Sixth-Order Power-Divergence Bound)

Let $\alpha_1^\star := \frac{5 + 3\sqrt{5}}{10} = \frac{1}{2} + \frac{3}{10}\sqrt{5} \approx 1.170820393250$ (the unique positive root of $5\alpha^2 - 5\alpha - 1 = 0$, equivalently $\alpha_1^\star(\alpha_1^\star - 1) = \frac{1}{5}$).

1. **(Uniform Sixth-Order Power-Divergence Bound on $[1, \frac{6}{5}]$):** For every $\alpha \in [1, \frac{6}{5}]$ and all probability measures $P, Q$,
   $$D_{(1 - \alpha)}(P, Q) \;\ge\; \frac{1}{2} V(P, Q)^2 + \frac{(\alpha + 1)(2 - \alpha)}{72} V(P, Q)^4 + \frac{1}{600} V(P, Q)^6.$$
2. **(Complete Affirmative Resolution of Gilardoni's Remark 2):** For any positive finite order $\alpha \in (0, \infty)$, the generalized Pinsker inequality
   $$D_\alpha(P \| Q) \;\ge\; \frac{\alpha}{2} V(P, Q)^2$$
   holds for all probability measures $P, Q$ **if and only if** $0 < \alpha \le \alpha_1^\star$. Moreover, for every $\alpha \in (0, \alpha_1^\star]$ and every $P \neq Q$, the inequality is strict: $D_\alpha(P \| Q) > \frac{\alpha}{2} V(P, Q)^2$. *(At the endpoint orders outside $(0, \infty)$: under the standard support-mass convention $D_0(P \| Q) = -\log Q(\mathrm{supp}(P))$, $c(0) = 0$ is trivially attained by any distinct mutually absolutely continuous pair $P \neq Q$ with $P \ll Q \ll P$; at $\alpha = \infty$, the exact frontier is $L_\infty(2t) = -\log(1 - t)$, giving $c(\infty) = c_\infty$ in Theorem 2.)*
3. **(Exact Critical Expansion at $\alpha = \alpha_1^\star$):** At the threshold $\alpha = \alpha_1^\star$, the quartic term vanishes identically and the exact minimal curve satisfies
   $$L_{\alpha_1^\star}(v) = \frac{\alpha_1^\star}{2} v^2 + \frac{\alpha_1^\star}{375} v^6 + O(v^8) = \frac{5 + 3\sqrt{5}}{20} v^2 + \frac{5 + 3\sqrt{5}}{3750} v^6 + O(v^8) \qquad (v \downarrow 0).$$

**Proof.**

**Step 1 (Proof of Part 1 via Lemma 1.2 and exact bivariate Bernstein positivity).** For $\alpha \in [1, \frac{6}{5}]$, set
$$a_2(\alpha) := \frac{\alpha + 1}{3} \in \left[\frac{2}{3}, \frac{11}{15}\right], \qquad c_4(\alpha) := \frac{(\alpha + 1)(2 - \alpha)}{72} > 0, \qquad a_4(\alpha) := \frac{11\alpha + 17}{45} \in \left[\frac{28}{45}, \frac{151}{225}\right],$$
and define the rational lower-bound generator (reusing $B_\alpha(u)$ for the sixth-order term with constant weight $\gamma = \frac{1}{600}$):
$$R_\alpha(u) := \frac{1}{2} g_{2, a_2(\alpha)}(u) + c_4(\alpha) g_{4, a_4(\alpha)}(u) + \frac{1}{600} g_{6, a_4(\alpha)}(u).$$
Let $A_\alpha(u) := 1 + a_2(\alpha)(u - 1) > 0$ and $B_\alpha(u) := 1 + a_4(\alpha)(u - 1) > 0$ for $u > 0$. By Lemma 1.1(1), clearing denominators gives exact polynomial expressions
$$1 - \alpha R_\alpha'(u) = \frac{S(u, \alpha)}{A_\alpha(u)^2 B_\alpha(u)^6}, \qquad 1 - \alpha R_\alpha'(u) - u R_\alpha''(u) = \frac{(u - 1)^4\, Q(u, \alpha)}{A_\alpha(u)^3 B_\alpha(u)^7},$$
where $S(u, \alpha) = \sum_{j=0}^8 s_j(\alpha) u^j$ (each $s_j$ of degree $\le 8$ in $\alpha$) and $Q(u, \alpha) = \sum_{j=0}^6 q_j(\alpha) u^j$ (each $q_j$ of degree $\le 10$ in $\alpha$). The exact divisibility by $(u - 1)^4$ holds because $R_\alpha$ matches the Taylor expansion of $f_\alpha$ at $u = 1$ through order $5$ (by Gilardoni's matching choice of $a_2, c_4, a_4$).

Reparameterizing $\alpha = 1 + \frac{1}{5}\tau$ with $\tau \in [0, 1]$ and expanding every coefficient polynomial $s_j(1 + \frac{1}{5}\tau)$ (degree $8$) and $q_j(1 + \frac{1}{5}\tau)$ (degree $10$) in the Bernstein basis $\binom{d}{i}\tau^i(1-\tau)^{d-i}$ over $\mathbb{Q}$, exact rational computation (`verify.py`, Section 1) certifies that:
- All $9 \times 9 = 81$ Bernstein coefficients of $S(u, 1 + \frac{1}{5}\tau)$ are **strictly positive** (minimum $> 2.56 \times 10^{-3}$);
- All $7 \times 11 = 77$ Bernstein coefficients of $Q(u, 1 + \frac{1}{5}\tau)$ are **strictly positive** (minimum $> 2.24 \times 10^{-4}$).

Since the Bernstein basis functions are nonnegative and sum to $1$ on $[0, 1]$, every $s_j(\alpha) > 0$ and $q_j(\alpha) > 0$ for all $\alpha \in [1, \frac{6}{5}]$, hence $S(u, \alpha) > 0$ and $Q(u, \alpha) > 0$ for all $u > 0$ and $\alpha \in [1, \frac{6}{5}]$. By Lemma 1.2 and Lemma 1.1(3),
$$D_{(1 - \alpha)}(P, Q) \ge D_{R_\alpha}(P, Q) \ge \frac{1}{2} V(P, Q)^2 + c_4(\alpha) V(P, Q)^4 + \frac{1}{600} V(P, Q)^6.$$

**Step 2 (Proof of Part 2 — Sufficiency on $0 < \alpha \le \alpha_1^\star$).** For $\alpha \in (0, 1]$, Gilardoni (2010, Corollaries 6 and 9, with Corollary 9 stating the Rényi quartic bound for $0 < \alpha < 1$, and $\alpha = 1$ following by limit or the separate KL quartic bound) proved $D_\alpha(P \| Q) \ge \frac{\alpha}{2} V^2 + \frac{\alpha(1 + 5\alpha - 5\alpha^2)}{36} V^4 > \frac{\alpha}{2} V^2$ for all $P \neq Q$. Now let $\alpha \in (1, \alpha_1^\star]$ and $P \neq Q$ with $V = V(P, Q) = 2t \in (0, 2]$. Note $\alpha_1^\star < \frac{6}{5}$, and $s := \alpha(\alpha - 1) \in (0, \frac{1}{5}]$ (with $s = \frac{1}{5}$ iff $\alpha = \alpha_1^\star$). Notice the identity $(\alpha + 1)(2 - \alpha) = 2 - \alpha(\alpha - 1) = 2 - s$.

- *Case A ($V \in (0, 2/\alpha]$):* Set $x := \frac{s}{2} V^2$. Since $V \le 2/\alpha$ and $\alpha < \frac{6}{5}$, we have
  $$0 < x \le \frac{2(\alpha - 1)}{\alpha} = 2\left(1 - \frac{1}{\alpha}\right) < 2\left(1 - \frac{5}{6}\right) = \frac{1}{3}.$$
  For all $x \in (0, \frac{1}{3}]$, the exponential remainder satisfies
  $$\frac{e^x - 1 - x - \frac{1}{2}x^2}{x^3} = \sum_{m=0}^\infty \frac{x^m}{(m+3)!} \le \frac{1}{6}\sum_{m=0}^\infty \left(\frac{x}{4}\right)^m = \frac{1}{6(1 - x/4)} \le \frac{1}{6(1 - 1/12)} = \frac{2}{11} < \frac{1}{5}.$$
  Consequently,
  $$\frac{e^{\frac{s}{2}V^2} - 1}{s} < \frac{1}{2} V^2 + \frac{s}{8} V^4 + \frac{s^2}{40} V^6.$$
  Subtracting from Part 1 (valid since $\alpha \in (1, \alpha_1^\star] \subset [1, \frac{6}{5}]$) yields
  $$D_{(1 - \alpha)}(P, Q) - \frac{e^{\frac{s}{2}V^2} - 1}{s} > \left(\frac{2 - s}{72} - \frac{s}{8}\right) V^4 + \left(\frac{1}{600} - \frac{s^2}{40}\right) V^6 = \frac{1 - 5s}{36} V^4 + \frac{1 - 15 s^2}{600} V^6.$$
  Because $s \in (0, \frac{1}{5}]$, we have $1 - 5s \ge 0$ and $1 - 15 s^2 \ge 1 - \frac{15}{25} = \frac{2}{5} > 0$, so the right-hand side is at least $\frac{1}{1500} V^6 > 0$. Multiplying by $s = \alpha(\alpha - 1) > 0$, adding $1$, and taking $\frac{1}{\alpha - 1}\log(\cdot)$ gives $D_\alpha(P \| Q) > \frac{\alpha}{2} V^2$.
- *Case B ($V \in [2/\alpha, 2)$):* Here $t = V/2 \ge 1/\alpha$, so Lemma 1.3(3) and Lemma 1.4(2) yield
  $$D_\alpha(P \| Q) \ge -\log(1 - t) \ge 4 c_\infty t^2 = c_\infty V^2 > \frac{\alpha_1^\star}{2} V^2 \ge \frac{\alpha}{2} V^2,$$
  since $c_\infty > \frac{61}{100} > \frac{6}{10} > \frac{\alpha_1^\star}{2}$.
- *Case C ($V = 2$):* Then $P \perp Q$, so $D_\alpha(P \| Q) = +\infty > 2\alpha$.

**Step 3 (Proof of Part 2 — Necessity for $\alpha > \alpha_1^\star$).** Fix any $\alpha > \alpha_1^\star$ and consider the binary family $P_v = (\frac{1}{2} - a_2 \frac{v}{2}, \frac{1}{2} + a_2 \frac{v}{2})$, $Q_v = (\frac{1}{2} + (1 - a_2)\frac{v}{2}, \frac{1}{2} - (1 - a_2)\frac{v}{2})$ with $a_2 = \frac{\alpha + 1}{3}$, which is valid for all sufficiently small $v > 0$ and satisfies $V(P_v, Q_v) = v$. Expanding $p^\alpha q^{1-\alpha} + (1-p)^\alpha(1-q)^{1-\alpha}$ around $v = 0$ yields
$$D_{(1 - \alpha)}(P_v, Q_v) = \frac{1}{2} v^2 + \frac{(\alpha + 1)(2 - \alpha)}{72} v^4 + O(v^6),$$
and substituting into $D_\alpha = \frac{1}{\alpha - 1}\log(1 + \alpha(\alpha - 1) D_{(1-\alpha)})$ gives
$$D_\alpha(P_v \| Q_v) = \frac{\alpha}{2} v^2 + \frac{\alpha(1 + 5\alpha - 5\alpha^2)}{36} v^4 + O(v^6).$$
Since $1 + 5\alpha - 5\alpha^2 < 0$ for every $\alpha > \alpha_1^\star$, we have $D_\alpha(P_v \| Q_v) < \frac{\alpha}{2} v^2$ for all sufficiently small $v > 0$, hence $c(\alpha) < \frac{\alpha}{2}$.

**Step 4 (Proof of Part 3 — Exact Critical Constant at $\alpha = \alpha_1^\star$).** At $\alpha = \alpha_1^\star$, where $s = \alpha_1^\star(\alpha_1^\star - 1) = \frac{1}{5}$ (so $\alpha_1^\star$ satisfies the minimal polynomial $\alpha^2 - \alpha - \frac{1}{5} = 0$, generating $\mathbb{Q}[\alpha]/(\alpha^2 - \alpha - \frac{1}{5}) \cong \mathbb{Q}(\sqrt{5})$) and $(\alpha_1^\star + 1)(2 - \alpha_1^\star) = 2 - s = \frac{9}{5}$, we have $c_4 = \frac{1}{40}$, $a_2 = \frac{\alpha_1^\star + 1}{3}$, and $a_4 = \frac{11\alpha_1^\star + 17}{45}$.

*Upper bound via the explicit binary witness:* For the binary pair $P_v = \bigl(\frac{1}{2}(1 - a_2 v), \frac{1}{2}(1 + a_2 v)\bigr)$ and $Q_v = \bigl(\frac{1}{2}(1 + (1 - a_2) v), \frac{1}{2}(1 - (1 - a_2) v)\bigr)$ from Step 3 (with $V(P_v, Q_v) = v$ and $1 - a_2 = \frac{2 - \alpha}{3}$), we have
$$\int_\Omega p^\alpha q^{1 - \alpha}\,d\mu = \frac{1}{2}\Bigl[(1 - a_2 v)^\alpha\bigl(1 + (1 - a_2) v\bigr)^{1 - \alpha} + (1 + a_2 v)^\alpha\bigl(1 - (1 - a_2) v\bigr)^{1 - \alpha}\Bigr],$$
which is the even-power part of the binomial series of $(1 - a_2 v)^\alpha(1 + (1 - a_2) v)^{1 - \alpha}$. Exact polynomial expansion in $\alpha$ (verified in `verify.py`, Section 1) yields, for all $\alpha \in (0, \infty) \setminus \{1\}$ and $s = \alpha(\alpha - 1)$,
$$D_{(1 - \alpha)}(P_v, Q_v) = \frac{1}{2} v^2 + \frac{2 - s}{72} v^4 + \frac{(2 - s)(4 + s)}{2160} v^6 + O(v^8).$$
Reducing modulo $\alpha^2 - \alpha - \frac{1}{5} = 0$ (i.e., substituting $s = \frac{1}{5}$) gives the exact rational coefficients $\frac{1}{2}$, $\frac{9/5}{72} = \frac{1}{40}$, and $\frac{(9/5)(21/5)}{2160} = \frac{7}{2000}$:
$$D_{(1 - \alpha_1^\star)}(P_v, Q_v) = \frac{1}{2} v^2 + \frac{1}{40} v^4 + \frac{7}{2000} v^6 + O(v^8).$$

*Matching lower bound via the sixth-order rational generator $R_{6,\alpha_1^\star}$ and Theorem 4:* Let $R_{4,\alpha_1^\star}(u) := \frac{1}{2} g_{2, a_2}(u) + \frac{1}{40} g_{4, a_4}(u)$, and define the Taylor-matching sixth-order rational generator at $\alpha_1^\star$ by
$$R_{6, \alpha_1^\star}(u) := R_{4, \alpha_1^\star}(u) + c_{6, \mathrm{rem}} g_{6, a_6}(u),$$
where $c_{6, \mathrm{rem}}$ and the seventh-order matching weight $a_6 = a_6(\alpha_1^\star)$ are determined from the Taylor coefficients $f_k := f_{\alpha_1^\star}^{(k)}(1)/k!$ ($f_6 = \frac{1}{720}\prod_{j=1}^4(\alpha_1^\star + j)$, $f_7 = -\frac{1}{5040}\prod_{j=1}^5(\alpha_1^\star + j)$) and $g_{k, a}(1 + x) = x^k \sum_{m=0}^\infty \binom{k - 2 + m}{m}(-a)^m x^m$:
$$c_{6, \mathrm{rem}} := f_6 - \frac{1}{2} a_2^4 - 6 c_4 a_4^2 = \frac{89}{30000}, \qquad a_6(\alpha_1^\star) := \frac{r_{4, 7} - f_7}{5 c_{6, \mathrm{rem}}} = \frac{33751 + 16603\,\alpha_1^\star}{84105} \in (0, 1),$$
with $r_{4, 7} := -\frac{1}{2} a_2^5 - 10 c_4 a_4^3$ denoting the $(u - 1)^7$ coefficient of $R_{4, \alpha_1^\star}(u)$. Exact $\mathbb{Q}(\sqrt{5})$ polynomial arithmetic (`verify.py`, Section 1) certifies that in
$$1 - \alpha_1^\star R_{6, \alpha_1^\star}'(u) = \frac{S_{\alpha_1^\star}(u)}{A^2 B^4 C^6}, \qquad 1 - \alpha_1^\star R_{6, \alpha_1^\star}'(u) - u R_{6, \alpha_1^\star}''(u) = \frac{(u - 1)^6 Q_{\alpha_1^\star}(u)}{A^3 B^5 C^7},$$
all $13$ coefficients of $S_{\alpha_1^\star}$ (degree $12$) and all $10$ coefficients of $Q_{\alpha_1^\star}$ (degree $9$) are strictly positive in $\mathbb{Q}(\sqrt{5})$. Hence Lemma 1.2 gives $D_{(1 - \alpha_1^\star)}(P, Q) \ge D_{R_{4, \alpha_1^\star}}(P, Q) + c_{6, \mathrm{rem}} D_{g_{6, a_6}}(P, Q)$ for all $P, Q$. Applying Lemma 1.1(3) to $D_{g_{6, a_6}}$ and Theorem 4(1) to $D_{R_{4, \alpha_1^\star}} = J_{\frac{1}{2}, a_2; \frac{1}{40}, a_4}$ (whose sixth-order weight-mismatch surplus is
$$c_{6, \mathrm{surp}}(\alpha_1^\star) = 6 c_4 (a_2 - a_4)^2 = \frac{3}{20}\left(\frac{2(2\alpha_1^\star - 1)}{45}\right)^2 = \frac{3}{20}\cdot\frac{4 \cdot (9/5)}{2025} = \frac{16}{30000},$$
since $(2\alpha_1^\star - 1)^2 = (3/\sqrt{5})^2 = \frac{9}{5}$) yields the global lower bound
$$D_{(1 - \alpha_1^\star)}(P, Q) \;\ge\; \frac{1}{2} V^2 + \frac{1}{40} V^4 + \left(\frac{89}{30000} + \frac{16}{30000\bigl(1 + \frac{3}{10} V^2\bigr)}\right) V^6 = \frac{1}{2} V^2 + \frac{1}{40} V^4 + \frac{7}{2000} V^6 + O(V^8),$$
since $\frac{89}{30000} + \frac{16}{30000} = \frac{105}{30000} = \frac{7}{2000}$.

Combining the matching upper and lower bounds gives $\inf_{V(P, Q) = v} D_{(1 - \alpha_1^\star)}(P, Q) = \frac{1}{2} v^2 + \frac{1}{40} v^4 + \frac{7}{2000} v^6 + O(v^8)$. Since $\frac{1}{\alpha_1^\star - 1} = 5\alpha_1^\star$ and $\alpha_1^\star(\alpha_1^\star - 1) = \frac{1}{5}$, setting $y := \frac{1}{5}\inf_{V = v} D_{(1 - \alpha_1^\star)} = \frac{1}{10} v^2 + \frac{1}{200} v^4 + \frac{7}{10000} v^6 + O(v^8)$ in $L_{\alpha_1^\star}(v) = 5\alpha_1^\star \log(1 + y) = 5\alpha_1^\star(y - \frac{1}{2}y^2 + \frac{1}{3}y^3 + O(v^8))$ gives
$$L_{\alpha_1^\star}(v) = 5\alpha_1^\star\left(\frac{1}{10}v^2 + \left(\frac{1}{200} - \frac{1}{200}\right)v^4 + \left(\frac{7}{10000} - \frac{1}{2000} + \frac{1}{3000}\right)v^6 + O(v^8)\right) = \frac{\alpha_1^\star}{2} v^2 + \frac{\alpha_1^\star}{375} v^6 + O(v^8). \qquad \square$$

---

## 3. Theorem 2: Exact Parametric Rényi–TV Curve and Complete Three-Phase Classification of $c(\alpha)$

### Theorem 2 (Exact Parametric Frontier and Three-Phase Trichotomy on $(0, \infty]$)

1. **(Exact Elementary Parametric Optimal Rényi–TV Curve for All $\alpha > 1$):** Fix $\alpha \in (1, \infty)$.
   - For $v = 2t \in [\frac{2}{\alpha}, 2)$, $L_\alpha(v) = -\log(1 - t)$ (the boundary regime of Grosse et al., `arXiv:2501.11473`, Theorem 8 in both v1 and v4, and also implied by Gilardoni's 2010 *C. R. Math.* corrigendum). On a general probability space $(\Omega, \mathcal{F})$, a pair $(P, Q)$ with $V(P, Q) = 2t$ attains $D_\alpha(P \| Q) = -\log(1 - t)$ **if and only if** $P = Q(\cdot \mid A)$ for a measurable event $A \in \mathcal{F}$ with $Q(A) = 1 - t$ (equivalently, $P \ll Q$ with $\frac{dP}{dQ} = \frac{1}{1 - t}\mathbf{1}_A$ $Q$-a.e.; e.g., the $3$-point pair $P = (0, \frac{1}{2}, \frac{1}{2})$, $Q = (t, \frac{1-t}{2}, \frac{1-t}{2})$ attains equality for every $\alpha \in (0, \infty]$). Among binary distributions on a $2$-point space, the optimizer $(P, Q) = ((0, 1), (t, 1 - t))$ is unique up to relabeling.
   - For $v = 2t \in (0, \frac{2}{\alpha})$, the exact optimal binary curve $(p^\star(t), t, L_\alpha(2t))$ admits an elementary closed-form parametrization in the likelihood-ratio parameter $s := r_2/r_1 \in (1, \infty)$ (extending the implicit binary frontier of Gilardoni 2006/2010 and Sason 2015, and complementing Appendix B in v1 and Remark 9 in v4 of Grosse et al. 2025, while noting that inverting $s = s(t)$ for prescribed $t$ remains implicit):
     $$r_1(s) = \frac{\alpha}{\alpha - 1}\,\frac{s^{\alpha - 1} - 1}{s^\alpha - 1}, \qquad r_2(s) = s\, r_1(s) = \frac{\alpha}{\alpha - 1}\,\frac{s^\alpha - s}{s^\alpha - 1},$$
     $$q(s) = \frac{r_2(s) - 1}{r_2(s) - r_1(s)}, \qquad p(s) = r_1(s) q(s), \qquad t(s) = \frac{(1 - r_1(s))(r_2(s) - 1)}{r_2(s) - r_1(s)},$$
     $$\psi_\alpha(s) = q(s) r_1(s)^\alpha + (1 - q(s)) r_2(s)^\alpha, \qquad L_\alpha(2 t(s)) = \frac{1}{\alpha - 1}\log \psi_\alpha(s).$$
     Moreover, on $s \in (1, \infty)$: $r_1(s)$ is strictly decreasing from $1$ to $0$; $r_2(s)$ is strictly increasing from $1$ to $\frac{\alpha}{\alpha - 1}$; $t(s)$ is a strictly increasing homeomorphism from $(1, \infty)$ onto $(0, \frac{1}{\alpha})$; and $\psi_\alpha(s)$ is strictly increasing from $1$ to $(1 - \frac{1}{\alpha})^{1 - \alpha}$. Along this curve, the exact first and second derivatives of $h_\alpha(t) := \psi_\alpha(p^\star(t), t)$ and $D_\alpha(t) := L_\alpha(2t)$ with respect to $t \in (0, \frac{1}{\alpha})$ are
     $$D_\alpha'(t) = \frac{r_2^\alpha - r_1^\alpha}{\psi_\alpha}, \qquad D_\alpha''(t) = \frac{\alpha(r_2 - r_1)^3}{\psi_\alpha\bigl[(1 - r_1)^3 r_2^{2 - \alpha} + (r_2 - 1)^3 r_1^{2 - \alpha}\bigr]} - (\alpha - 1)\bigl(D_\alpha'(t)\bigr)^2.$$
2. **(Complete Three-Phase Classification of $c(\alpha)$):** With $\alpha_1^\star = \frac{5 + 3\sqrt{5}}{10}$, $\alpha_2^\star = \frac{1}{t_\star} \approx 1.397952547316$, and $c_\infty = \frac{1}{8 t_\star(1 - t_\star)} \approx 0.613851870571$:
   - **Phase I ($0 < \alpha \le \alpha_1^\star$):** $c(\alpha) = \frac{\alpha}{2}$, never attained at any $P \neq Q$ (approached as $V \to 0$).
   - **Phase II ($\alpha_1^\star < \alpha < \alpha_2^\star$):** $c(\alpha) < \min(\frac{\alpha}{2}, c_\infty)$ strictly, and $c(\alpha)$ is attained at an interior binary pair $P = (p_\alpha, 1 - p_\alpha)$, $Q = (p_\alpha + t_\alpha, 1 - p_\alpha - t_\alpha)$ with $0 < p_\alpha < 1 - t_\alpha$ and $0 < t_\alpha < \frac{1}{\alpha}$.
   - **Phase III ($\alpha_2^\star \le \alpha \le \infty$):** $c(\alpha) \equiv c_\infty$, identically constant and independent of $\alpha$ (extending the $\alpha \ge 2$ saturation already implied by Sason's 2015 exact $\alpha = 2$ curve all the way down to the sharp onset $\alpha_2^\star$). On a general probability space, $D_\alpha(P \| Q) = c_\infty V(P, Q)^2$ with $P \neq Q$ holds **if and only if** $P = Q(\cdot \mid A)$ for a measurable event $A$ with $Q(A) = 1 - t_\star$ (equivalently $\frac{dP}{dQ} = \frac{1}{1 - t_\star}\mathbf{1}_A$ $Q$-a.e.); among binary distributions on a $2$-point space, the optimizer $(P, Q) = ((0, 1), (t_\star, 1 - t_\star))$ is unique up to relabeling.

**Proof.**

**Step 1 (Proof of Part 1 — Boundary equality characterization, closed-form parametrization, monotonicity, and Schur-complement curvature).**

*Boundary equality characterization ($t \in [\frac{1}{\alpha}, 1)$):* First, if $P = Q(\cdot \mid A)$ for a measurable event $A$ with $Q(A) = 1 - t \in (0, 1)$ (equivalently $P \ll Q$ with $f := \frac{dP}{dQ} = \frac{1}{1 - t}\mathbf{1}_A$ $Q$-a.e.), then direct integration gives
$$V(P, Q) = \int_A \left(\frac{1}{1 - t} - 1\right) dQ + \int_{A^c} 1\,dQ = \frac{t}{1 - t}(1 - t) + t = 2t$$
and $\int_\Omega f^\alpha\,dQ = \int_A (1 - t)^{-\alpha}\,dQ = (1 - t)^{1 - \alpha}$, so $D_\alpha(P \| Q) = -\log(1 - t)$ (and the same value $-\log(1 - t)$ holds at $\alpha = 1$ and $\alpha = \infty$; in particular, on a $3$-point space, $P = (0, \frac{1}{2}, \frac{1}{2})$ and $Q = (t, \frac{1-t}{2}, \frac{1-t}{2})$ satisfy $P = Q(\cdot \mid \{2, 3\})$ with $Q(\{2, 3\}) = 1 - t$ and attain $V = 2t$, $D_\alpha = -\log(1 - t)$ for every $\alpha \in (0, \infty]$). Conversely, suppose $\alpha \in (1, \infty)$, $V(P, Q) = 2t$ with $t \ge \frac{1}{\alpha}$, and $D_\alpha(P \| Q) = -\log(1 - t) < \infty$. Then $P \ll Q$; let $f := \frac{dP}{dQ}$ and $A := \{f > 1\}$, so $P(A) - Q(A) = t$ and $p_0 := P(A^c) \in [0, 1 - t]$. By Lemma 1.3(1) and (3),
$$-\log(1 - t) = D_\alpha(P \| Q) \ge \frac{1}{\alpha - 1}\log \psi_\alpha(p_0, t) \ge \frac{1}{\alpha - 1}\log \psi_\alpha(0, t) = -\log(1 - t),$$
with $p = 0$ the unique minimizer of $\psi_\alpha(\cdot, t)$ on $[0, 1 - t)$ by strict convexity. Hence $p_0 = P(A^c) = 0$, which forces $f = 0$ $Q$-a.e. on $A^c$, $P(A) = 1$, and $Q(A) = 1 - t$. Then
$$(1 - t)^{1 - \alpha} = \int_\Omega f^\alpha\,dQ = Q(A)\int_A f^\alpha\,dQ(\cdot \mid A) \ge Q(A)\left(\int_A f\,dQ(\cdot \mid A)\right)^\alpha = Q(A)\left(\frac{P(A)}{Q(A)}\right)^\alpha = (1 - t)^{1 - \alpha}.$$
Since $x \mapsto x^\alpha$ is strictly convex on $[0, \infty)$ for $\alpha \in (1, \infty)$, equality in Jensen's inequality holds if and only if $f$ is constant $Q$-a.e. on $A$, i.e., $f = \frac{1}{1 - t}\mathbf{1}_A$ $Q$-a.e., which is $P = Q(\cdot \mid A)$ with $Q(A) = 1 - t$. On a $2$-point space $\Omega = \{0, 1\}$, $Q(A) = 1 - t \in (0, 1)$ forces $A$ to be a singleton, so $(P, Q) = ((0, 1), (t, 1 - t))$ up to relabeling.

*Interior parametrization ($t \in (0, \frac{1}{\alpha})$):* By Lemma 1.3(4), for $t \in (0, 1/\alpha)$ the unique minimizer $p^\star(t)$ satisfies $\phi_\alpha(r_1) = \phi_\alpha(r_2)$ with $0 < r_1 < 1 < r_2$. Setting $s = r_2 / r_1 > 1$ in $\alpha r_1^{\alpha - 1} - (\alpha - 1) r_1^\alpha = \alpha (s r_1)^{\alpha - 1} - (\alpha - 1)(s r_1)^\alpha$ and dividing by $r_1^{\alpha - 1} > 0$ yields a linear equation in $r_1$:
$$(\alpha - 1)(s^\alpha - 1)\, r_1 = \alpha(s^{\alpha - 1} - 1) \iff r_1(s) = \frac{\alpha}{\alpha - 1}\,\frac{s^{\alpha - 1} - 1}{s^\alpha - 1}, \quad r_2(s) = s\, r_1(s).$$
From $p = r_1 q$ and $1 - p = r_2(1 - q)$, solving linearly for $q, p, t = q - p$ gives $q = \frac{r_2 - 1}{r_2 - r_1}$, $p = r_1 q$, $t = \frac{(1 - r_1)(r_2 - 1)}{r_2 - r_1}$, and $\psi_\alpha(p, t) = q r_1^\alpha + (1 - q) r_2^\alpha$.

*Monotonicity of $r_1$ and $r_2$:* Differentiating gives
$$\frac{d}{ds}\left(\frac{s^{\alpha - 1} - 1}{s^\alpha - 1}\right) = \frac{s^{\alpha - 2}\bigl[-s^\alpha + \alpha s - (\alpha - 1)\bigr]}{(s^\alpha - 1)^2} < 0 \quad (s > 1),$$
because $\zeta(s) := s^\alpha - \alpha s + (\alpha - 1)$ has $\zeta(1) = 0$ and $\zeta'(s) = \alpha(s^{\alpha - 1} - 1) > 0$. Similarly, writing $r_2(s) = \frac{\alpha}{\alpha - 1}\frac{1 - s^{1 - \alpha}}{1 - s^{-\alpha}}$,
$$\frac{d}{ds}\left(\frac{1 - s^{1 - \alpha}}{1 - s^{-\alpha}}\right) = \frac{s^{-\alpha - 1}\bigl[(\alpha - 1)s - \alpha + s^{1 - \alpha}\bigr]}{(1 - s^{-\alpha})^2} > 0 \quad (s > 1),$$
because $\xi(s) := (\alpha - 1)s - \alpha + s^{1 - \alpha}$ has $\xi(1) = 0$ and $\xi'(s) = (\alpha - 1)(1 - s^{-\alpha}) > 0$. By L'Hôpital's rule, $\lim_{s \downarrow 1} r_1(s) = \lim_{s \downarrow 1} r_2(s) = 1$, while $\lim_{s \to \infty} r_1(s) = 0$ and $\lim_{s \to \infty} r_2(s) = \frac{\alpha}{\alpha - 1}$. Consequently $0 < r_1(s) < 1 < r_2(s) < \frac{\alpha}{\alpha - 1}$ for all $s > 1$, so $t(s) \in (0, 1/\alpha)$ with $\lim_{s\downarrow 1} t(s) = 0$ and $\lim_{s\to\infty} t(s) = 1 - \frac{\alpha - 1}{\alpha} = \frac{1}{\alpha}$.

*Homeomorphism $s \mapsto t(s)$:* By Lemma 1.3(4), each $t \in (0, 1/\alpha)$ determines a unique minimizer $p^\star(t)$ and hence a unique ratio $s = r_2/r_1 \in (1, \infty)$; conversely each $s \in (1, \infty)$ uniquely determines $(r_1, r_2)$ and hence $t(s) \in (0, 1/\alpha)$. Thus $s \mapsto t(s)$ is a continuous bijection from $(1, \infty)$ onto $(0, 1/\alpha)$ with limits $0$ and $1/\alpha$ at the endpoints, so by the Intermediate Value Theorem it is strictly increasing.

*Exact derivatives $D_\alpha'(t)$ and $D_\alpha''(t)$:* Since $h_\alpha(t) = \min_{p \in (0, 1-t)} \psi_\alpha(p, t)$ and $\partial_p \psi_\alpha(p^\star(t), t) = 0$ with $\partial_{pp} \psi_\alpha > 0$, the Envelope Theorem gives
$$h_\alpha'(t) = \frac{\partial \psi_\alpha}{\partial t}(p^\star(t), t) = (1 - \alpha)(r_1^\alpha - r_2^\alpha) = (\alpha - 1)(r_2^\alpha - r_1^\alpha) > 0,$$
hence $D_\alpha'(t) = \frac{h_\alpha'(t)}{(\alpha - 1)\psi_\alpha} = \frac{r_2^\alpha - r_1^\alpha}{\psi_\alpha} > 0$, which also proves that $s \mapsto \psi_\alpha(s) = h_\alpha(t(s))$ is strictly increasing on $(1, \infty)$. Differentiating the first-order condition $\psi_{pp} \frac{dp^\star}{dt} + \psi_{pt} = 0$ gives the standard Schur-complement formula $h_\alpha''(t) = \psi_{tt} - \psi_{pt}^2/\psi_{pp}$. Setting $w_1 := \frac{\alpha(\alpha - 1)}{q} r_1^{\alpha - 2}$ and $w_2 := \frac{\alpha(\alpha - 1)}{1 - q} r_2^{\alpha - 2}$, direct differentiation of $p^\alpha(p+t)^{1-\alpha} + (1-p)^\alpha(1-p-t)^{1-\alpha}$ yields
$$\psi_{pp} = w_1(1 - r_1)^2 + w_2(r_2 - 1)^2, \qquad \psi_{pt} = -w_1 r_1(1 - r_1) + w_2 r_2(r_2 - 1), \qquad \psi_{tt} = w_1 r_1^2 + w_2 r_2^2.$$
Thus $\psi_{pp}\psi_{tt} - \psi_{pt}^2 = w_1 w_2\bigl[(1 - r_1)r_2 + (r_2 - 1)r_1\bigr]^2 = w_1 w_2(r_2 - r_1)^2$. Substituting $q = \frac{r_2 - 1}{r_2 - r_1}$ and $1 - q = \frac{1 - r_1}{r_2 - r_1}$ simplifies the quotient to
$$h_\alpha''(t) = \frac{\alpha(\alpha - 1)(r_2 - r_1)^3}{(1 - r_1)^3 r_2^{2 - \alpha} + (r_2 - 1)^3 r_1^{2 - \alpha}},$$
and $D_\alpha''(t) = \frac{1}{\alpha - 1}\left(\frac{h_\alpha''(t)}{\psi_\alpha} - \frac{h_\alpha'(t)^2}{\psi_\alpha^2}\right)$ gives the claimed formula.

**Step 2 (Proof of Part 2 — Phase I and Phase II).**
- *Phase I ($0 < \alpha \le \alpha_1^\star$):* By Theorem 1(2), $D_\alpha(P \| Q) > \frac{\alpha}{2} V(P, Q)^2$ for every $P \neq Q$, so $c(\alpha) \ge \frac{\alpha}{2}$ and the value $\frac{\alpha}{2}$ is never attained. For the matching upper limit as $v \downarrow 0$, take the common-support binary pair $P_v = (\frac{1 - v}{2}, \frac{1 + v}{2})$ and $Q = (\frac{1}{2}, \frac{1}{2})$ ($v \in (0, 1)$), which has $V(P_v, Q) = v$. For $\alpha \in (0, \infty) \setminus \{1\}$,
  $$\int_\Omega p^\alpha q^{1 - \alpha}\,d\mu = \frac{1}{2}\bigl[(1 - v)^\alpha + (1 + v)^\alpha\bigr] = 1 + \frac{\alpha(\alpha - 1)}{2} v^2 + O(v^4),$$
  so $D_\alpha(P_v \| Q) = \frac{1}{\alpha - 1}\log\bigl(1 + \frac{\alpha(\alpha - 1)}{2} v^2 + O(v^4)\bigr) = \frac{\alpha}{2} v^2 + O(v^4)$ (and for $\alpha = 1$, $D_1(P_v \| Q) = \frac{1 - v}{2}\log(1 - v) + \frac{1 + v}{2}\log(1 + v) = \frac{1}{2} v^2 + O(v^4)$). Hence $\frac{\alpha}{2} \le \frac{L_\alpha(v)}{v^2} \le \frac{D_\alpha(P_v \| Q)}{v^2} = \frac{\alpha}{2} + O(v^2)$, yielding $\lim_{v \to 0^+} L_\alpha(v)/v^2 = \frac{\alpha}{2}$ and $c(\alpha) = \frac{\alpha}{2}$.
- *Phase II ($\alpha_1^\star < \alpha < \alpha_2^\star$):* By Theorem 1(2) necessity, $c(\alpha) < \frac{\alpha}{2}$. Since $\alpha < \alpha_2^\star = \frac{1}{t_\star}$, we have $\alpha t_\star < 1$, so by Lemma 1.3(4) the right-hand derivative at $p = 0$ is $\lim_{p \downarrow 0} \partial_p \psi_\alpha(p, t_\star) = \frac{\alpha t_\star - 1}{(1 - t_\star)^\alpha} < 0$. Hence there exists $p > 0$ sufficiently small such that $\psi_\alpha(p, t_\star) < \psi_\alpha(0, t_\star) = (1 - t_\star)^{1 - \alpha}$, giving
  $$c(\alpha) \le \frac{D_\alpha(\mathrm{Bern}(p) \| \mathrm{Bern}(p + t_\star))}{4 t_\star^2} < \frac{-\log(1 - t_\star)}{4 t_\star^2} = c_\infty.$$
  For $t \in [\frac{1}{\alpha}, 1)$, Lemma 1.3(3) and Lemma 1.4(2) give $\frac{L_\alpha(2t)}{4 t^2} = \varphi(t) \ge c_\infty > c(\alpha)$. To evaluate the small-$t$ limit directly from Part 1, write $s = 1 + \varepsilon$ with $\varepsilon \downarrow 0$. Expanding $s^{\alpha - 1} - 1 = (\alpha - 1)\varepsilon[1 + \frac{\alpha - 2}{2}\varepsilon + O(\varepsilon^2)]$ and $s^\alpha - 1 = \alpha\varepsilon[1 + \frac{\alpha - 1}{2}\varepsilon + O(\varepsilon^2)]$ in the displayed formulas of Part 1 gives
  $$r_1(1 + \varepsilon) = 1 - \frac{1}{2}\varepsilon + O(\varepsilon^2), \qquad r_2(1 + \varepsilon) = (1 + \varepsilon) r_1(1 + \varepsilon) = 1 + \frac{1}{2}\varepsilon + O(\varepsilon^2),$$
  whence $q(1 + \varepsilon) = \frac{r_2 - 1}{r_2 - r_1} = \frac{1}{2} + O(\varepsilon)$ and $t(1 + \varepsilon) = \frac{(1 - r_1)(r_2 - 1)}{r_2 - r_1} = \frac{1}{4}\varepsilon + O(\varepsilon^2)$ (so $\varepsilon = 4t + O(t^2)$). Expanding $r_i^\alpha = 1 + \alpha(r_i - 1) + \frac{\alpha(\alpha - 1)}{2}(r_i - 1)^2 + O(\varepsilon^3)$ and using the identity $q(r_1 - 1) + (1 - q)(r_2 - 1) = 0$ together with $q(1 - r_1)^2 + (1 - q)(r_2 - 1)^2 = (1 - r_1)(r_2 - 1) = \frac{1}{4}\varepsilon^2 + O(\varepsilon^3)$, we obtain
  $$\psi_\alpha(1 + \varepsilon) = 1 + \frac{\alpha(\alpha - 1)}{8}\varepsilon^2 + O(\varepsilon^3) = 1 + 2\alpha(\alpha - 1) t^2 + O(t^3),$$
  and therefore $L_\alpha(2t) = \frac{1}{\alpha - 1}\log \psi_\alpha = 2\alpha t^2 + O(t^3)$, proving $\lim_{t \downarrow 0} \frac{L_\alpha(2t)}{4 t^2} = \frac{\alpha}{2} > c(\alpha)$. Because $t \mapsto \frac{L_\alpha(2t)}{4 t^2}$ is continuous on $(0, \frac{1}{\alpha}]$, its global infimum $c(\alpha)$ is attained at an interior point $t_\alpha \in (0, \frac{1}{\alpha})$ with $p_\alpha = p^\star(t_\alpha, \alpha) \in (0, 1 - t_\alpha)$.

**Step 3 (Proof of Part 2 — Phase III, $\alpha \ge \alpha_2^\star$).** Because $D_\alpha(P \| Q)$ is non-decreasing in $\alpha \in (0, \infty]$ (van Erven & Harremoës 2014, Theorem 3), $c(\alpha)$ is non-decreasing in $\alpha$. Together with Lemma 1.4(3) ($c(\alpha) \le c_\infty$), it suffices to prove that at the finite threshold $\alpha = \alpha_2^\star = \frac{1}{t_\star} \in (1, \infty)$ we have
$$\frac{L_{\alpha_2^\star}(2t)}{4 t^2} > c_\infty \qquad \forall t \in (0, 1) \setminus \{t_\star\},$$
with equality at $t = t_\star$ giving $L_{\alpha_2^\star}(2 t_\star) = -\log(1 - t_\star) = 4 c_\infty t_\star^2$. Indeed, once this is established, for any $\alpha \in [\alpha_2^\star, \infty]$ (including $\alpha = \infty$) and any $P \neq Q$ with $V(P, Q) = 2t \in (0, 2]$,
$$D_\alpha(P \| Q) \;\ge\; D_{\alpha_2^\star}(P \| Q) \;\ge\; L_{\alpha_2^\star}(2t) \;\ge\; c_\infty V(P, Q)^2$$
(with $D_\alpha = +\infty > 4 c_\infty$ when $t = 1$), so $c(\alpha) = c_\infty$. Moreover, equality $D_\alpha(P \| Q) = c_\infty V(P, Q)^2$ forces $t = t_\star$ and $D_{\alpha_2^\star}(P \| Q) = -\log(1 - t_\star)$ at the finite order $\alpha_2^\star \in (1, \infty)$ where $t_\star = 1/\alpha_2^\star$. By Step 1's boundary equality characterization at $\alpha_2^\star$, this holds **if and only if** $P = Q(\cdot \mid A)$ for a measurable event $A$ with $Q(A) = 1 - t_\star$ (equivalently $\frac{dP}{dQ} = \frac{1}{1 - t_\star}\mathbf{1}_A$ $Q$-a.e., which indeed yields $D_\alpha(P \| Q) = -\log(1 - t_\star) = c_\infty V(P, Q)^2$ for every $\alpha \in (0, \infty]$); on a $2$-point space this reduces uniquely up to relabeling to $((0, 1), (t_\star, 1 - t_\star))$. We split $t \in (0, 1)$ into three exhaustive regimes at $\alpha = \alpha_2^\star$:

1. *Outer boundary regime $t \in [t_\star, 1)$:* Since $\alpha_2^\star t = t/t_\star \ge 1$, Lemma 1.3(3) gives $L_{\alpha_2^\star}(2t) = -\log(1 - t)$, and Lemma 1.4(2) gives $\frac{L_{\alpha_2^\star}(2t)}{4 t^2} = \varphi(t) \ge c_\infty$ with unique equality at $t = t_\star$.

2. *Small-to-moderate regime $t \in (0, \frac{16}{25}]$ ($V \in (0, \frac{32}{25}]$):* Fix the exact rational order $\alpha_0 := \frac{279}{200} = 1.395 < \alpha_2^\star$. Define the exact sixth-order rational generator at $\alpha_0$:
   $$R_{6, \alpha_0}(u) := \frac{1}{2} g_{2, a_2}(u) + c_4 g_{4, a_4}(u) + c_6 g_{6, a_6}(u),$$
   where $a_2 = \frac{\alpha_0 + 1}{3} = \frac{479}{600}$, $c_4 = \frac{(\alpha_0 + 1)(2 - \alpha_0)}{72} = \frac{57959}{2880000}$, $a_4 = \frac{11\alpha_0 + 17}{45} = \frac{6469}{9000}$, and $c_6, a_6 \in \mathbb{Q}_{>0}$ are the exact Taylor-matching rational parameters through order $7$ ($c_6 \approx 0.0022887$, $a_6 \approx 0.677614$). Exact rational computation (`verify.py`, Section 2) certifies that in
   $$1 - \alpha_0 R_{6, \alpha_0}'(u) = \frac{S_{\alpha_0}(u)}{A^2 B^4 C^6}, \qquad 1 - \alpha_0 R_{6, \alpha_0}'(u) - u R_{6, \alpha_0}''(u) = \frac{(u - 1)^6 Q_{\alpha_0}(u)}{A^3 B^5 C^7},$$
   all $13$ rational coefficients of $S_{\alpha_0}(u)$ (degree $12$) and all $10$ rational coefficients of $Q_{\alpha_0}(u)$ (degree $9$) are **strictly positive**. By Lemma 1.2, Lemma 1.1(3), and Theorem 4(1) (which adds the exact non-asymptotic mismatch surplus of the first two terms),
   $$D_{(1 - \alpha_0)}(P, Q) \ge \frac{1}{2} V^2 + c_4 V^4 + \left(c_6 + \frac{3 c_4 (a_2 - a_4)^2}{\frac{1}{2} + 6 c_4 V^2}\right) V^6 \qquad \forall P, Q.$$
   Writing $y = V^2 \in (0, \frac{1024}{625}]$ and $\lambda = (\alpha_0 - 1)\overline{c}_\infty$ (where $\overline{c}_\infty$ is the certified rational upper endpoint of $c_\infty$), $u_{\max} := \lambda \cdot \frac{1024}{625} < 0.4$, so
   $$\frac{e^{\lambda y} - 1}{\alpha_0(\alpha_0 - 1) y} \le \frac{\overline{c}_\infty}{\alpha_0}\left(1 + \frac{\lambda y}{2} + \frac{\lambda^2 y^2}{6} + \frac{\lambda^3 y^3}{24} + \frac{\lambda^4 y^4}{120(1 - u_{\max}/6)}\right).$$
   Clearing the positive denominator $\frac{1}{2} + 6 c_4 y$, the difference between $\frac{1}{y}$ times our lower bound and this degree-$4$ upper bound is a degree-$5$ polynomial in $y$ whose $6$ exact rational Bernstein coefficients on $[0, \frac{1024}{625}]$ are all **strictly positive** (`verify.py`, Section 2). Hence for all $t \in (0, \frac{16}{25}]$,
   $$D_{\alpha_2^\star}(P \| Q) \ge D_{\alpha_0}(P \| Q) > \overline{c}_\infty V^2 \ge c_\infty V^2.$$

3. *Transition regime $t \in [\frac{16}{25}, t_\star)$:* Define $M(t) := 2 D_{\alpha_2^\star}(t) - t D_{\alpha_2^\star}'(t)$, so that
   $$\frac{d}{dt}\left(\frac{D_{\alpha_2^\star}(t)}{4 t^2}\right) = -\frac{M(t)}{4 t^3}, \qquad M'(t) = D_{\alpha_2^\star}'(t) - t D_{\alpha_2^\star}''(t).$$
   As $t \uparrow t_\star$ ($s \to \infty$), $r_1 \to 0$, $r_2 \to R := \frac{\alpha_2^\star}{\alpha_2^\star - 1} = \frac{1}{1 - t_\star}$, $\psi_{\alpha_2^\star} \to R^{\alpha_2^\star - 1} = (1 - t_\star)^{1 - \alpha_2^\star}$, and $D_{\alpha_2^\star}'(t) \to R = \frac{1}{1 - t_\star}$, so
   $$\lim_{t \uparrow t_\star} M(t) = -2\log(1 - t_\star) - \frac{t_\star}{1 - t_\star} = -\eta(t_\star) = 0.$$
   Outward-rounded rational interval evaluation (`verify.py`, Section 2) certifies that $t(80) < 0.63996 < \frac{16}{25}$, so $[\frac{16}{25}, t_\star) \subset [t(80), t_\star) = t([80, \infty))$. It therefore suffices to certify $M'(t(s)) < 0$ for all $s \in [80, \infty)$, since then $M(t) > M(t_\star) = 0$ on $[t(80), t_\star)$ and $t \mapsto D_{\alpha_2^\star}(t)/(4 t^2)$ is strictly decreasing down to $c_\infty$:
   - *Infinite tail $s \in [1200, \infty)$:* Using Part 1's proven monotonicity ($r_2(s) \in [r_2(1200), R]$, $r_1(s) \in (0, r_1(1200)]$, $t(s) \in [t(1200), t_\star)$, $\psi_{\alpha_2^\star}(s) \in [\psi_{\alpha_2^\star}(1200), R^{\alpha_2^\star - 1}]$), a single outward-rounded interval evaluation of
     $$M'(t) = D'(t) + (\alpha_2^\star - 1) t (D'(t))^2 - \frac{\alpha_2^\star t (r_2 - r_1)^3}{\psi_{\alpha_2^\star}\bigl[(1 - r_1)^3 r_2^{2 - \alpha_2^\star} + (r_2 - 1)^3 r_1^{2 - \alpha_2^\star}\bigr]}$$
     yields a strict negative upper bound $M'(t(s)) < -\frac{1}{2} < 0$ for all $s \ge 1200$ (`verify.py`, Section 2).
   - *Compact segment $s \in [80, 1200]$:* Partitioning $[80, 1200]$ into $40$ exact rational subintervals and applying Part 1's endpoint monotonicity enclosures for $r_1, r_2, t, \psi_{\alpha_2^\star}$ on each subinterval certifies $M'(t(s)) < 0$ uniformly across $[80, 1200]$ (`verify.py`, Section 2).

Combining regimes (1)–(3) proves $c(\alpha_2^\star) = c_\infty$, and monotonicity in $\alpha$ completes Phase III. $\square$

---

## 4. Theorem 3: Complete Affirmative Resolution of Gilardoni's Conjecture `ineq.log.6`

### Theorem 3 (Sixth-Order Rational Lower Bound for $u - 1 - \log u$)

For every $u > 0$,
$$u - 1 - \log u \;\ge\; \frac{1}{2}\,\frac{(u - 1)^2}{1 + \frac{2}{3}(u - 1)} + \frac{1}{36}\,\frac{(u - 1)^4}{\bigl[1 + \frac{28}{45}(u - 1)\bigr]^3} + \frac{41}{12150}\,\frac{(u - 1)^6}{\bigl[1 + \frac{23186}{38745}(u - 1)\bigr]^5},$$
with equality if and only if $u = 1$. Consequently, for all probability measures $P, Q$,
$$D(P \| Q) \;\ge\; J(P, Q) + \frac{41}{12150} V(P, Q)^6 \;\ge\; \frac{1}{2} V(P, Q)^2 + \frac{1}{36} V(P, Q)^4 + \frac{41}{12150} V(P, Q)^6,$$
where $J(P, Q) := \frac{1}{2} D_{g_{2, 2/3}}(P, Q) + \frac{1}{36} D_{g_{4, 28/45}}(P, Q)$.

**Proof.** Let $A(u) := 1 + \frac{2}{3}(u - 1)$, $B(u) := 1 + \frac{28}{45}(u - 1)$, and $C(u) := 1 + \frac{23186}{38745}(u - 1)$, all strictly positive on $(0, \infty)$, and let
$$h(u) := (u - 1 - \log u) - \frac{1}{2} g_{2, 2/3}(u) - \frac{1}{36} g_{4, 28/45}(u) - \frac{41}{12150} g_{6, 23186/38745}(u).$$
Since $\frac{d}{du}(u - 1 - \log u) = \frac{u - 1}{u}$ is already rational, Lemma 1.1(1) expresses $h'(u)$ directly as a single rational function:
$$h'(u) = \frac{(u - 1)^7\, Q_6(u)}{u\, A(u)^2 B(u)^4 C(u)^6},$$
where $Q_6(u) = \sum_{j=0}^6 q_j u^j \in \mathbb{Q}[u]$ has exact degree $6$. Exact rational polynomial division (`verify.py`, Section 3) confirms zero remainder modulo $(u - 1)^7$ and certifies that **all seven rational coefficients $q_0, q_1, \dots, q_6$ are strictly positive** (specifically $q_0 \approx 9.491 \times 10^{-6}$, $q_1 \approx 1.004 \times 10^{-4}$, $q_2 \approx 4.416 \times 10^{-4}$, $q_3 \approx 1.034 \times 10^{-3}$, $q_4 \approx 1.360 \times 10^{-3}$, $q_5 \approx 9.527 \times 10^{-4}$, $q_6 \approx 2.776 \times 10^{-4}$). Hence $Q_6(u) > 0$ for all $u > 0$, so $h'(u) < 0$ on $(0, 1)$, $h'(1) = 0$, and $h'(u) > 0$ on $(1, \infty)$. Since $h(1) = 0$, we conclude $h(u) > 0$ for all $u \in (0, \infty) \setminus \{1\}$. Passing to perspective functions and integrating against $d\mu$ (with Lemma 1.1(3) applied to the third term and to $J$) yields the stated divergence inequalities. $\square$

---

## 5. Theorem 4: Complete Resolution of Gilardoni's Surplus Conjecture `eqn.surplus`, General Weight-Mismatch Law, and Recovery of Topsøe's $\frac{1}{270}$

### Theorem 4 (Exact Non-Asymptotic Weight-Mismatch Bound and Resolution of `eqn.surplus`)

Let $c_2 > 0$, $c_4 > 0$, and $a_2, a_4 \in (0, 1)$, and consider the coupled rational $f$-divergence
$$J_{c_2, a_2; c_4, a_4}(P, Q) := c_2 \int_\Omega \frac{(q - p)^2}{(1 - a_2) p + a_2 q}\,d\mu + c_4 \int_\Omega \frac{(q - p)^4}{\bigl((1 - a_4) p + a_4 q\bigr)^3}\,d\mu.$$
1. **(Exact Global Non-Asymptotic Lower Bound):** For all probability measures $P, Q$ with $V = V(P, Q) \in [0, 2]$,
   $$J_{c_2, a_2; c_4, a_4}(P, Q) \;\ge\; c_2 V^2 + c_4 V^4 + \frac{6 c_2 c_4 (a_2 - a_4)^2}{c_2 + 6 c_4 V^2}\, V^6,$$
   with strict inequality whenever $V > 0$ and $a_2 \neq a_4$.
2. **(Exact Sixth- and Eighth-Order Asymptotics):** Let $L_J(v) := \inf_{V(P, Q) = v} J_{c_2, a_2; c_4, a_4}(P, Q)$. As $v \downarrow 0$,
   $$L_J(v) = c_2 v^2 + c_4 v^4 + 6 c_4 (a_2 - a_4)^2\, v^6 + \left[15 c_4 (a_2 - a_4)^4 - \frac{36 c_4^2 (a_2 - a_4)^2}{c_2}\right] v^8 + O(v^{10}).$$
3. **(Resolution of Gilardoni's `eqn.surplus`, Failure of the Uncorrected Sixth-Order Polynomial, Denominator-Free Eighth-Order Corollary, and Recovery of Topsøe's $\frac{1}{270}$):** For Gilardoni's parameters $(c_2, a_2; c_4, a_4) = (\frac{1}{2}, \frac{2}{3}; \frac{1}{36}, \frac{28}{45})$:
   - The exact sixth-order surplus coefficient is $6 c_4 (a_2 - a_4)^2 = \frac{1}{6}(\frac{2}{45})^2 = \frac{2}{6075} = \frac{1}{270} - \frac{41}{12150}$, affirmatively resolving Conjecture (`eqn.surplus`);
   - The exact eighth-order coefficient is $-\frac{266}{2460375} < 0$, proving that the uncorrected sixth-order polynomial bound $J(P, Q) \ge \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075} V^6$ fails globally (for all sufficiently small $V > 0$, witnessed explicitly on binary pairs), whereas the denominator $1 + \frac{1}{3}V^2$ in Part 1 provides one clean global correction; moreover, using $\frac{1}{1 + x} \ge 1 - x$ ($x \ge 0$), Part 1 immediately yields the denominator-free global eighth-order polynomial bound
     $$J(P, Q) \;\ge\; \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075} V^6 - \frac{2}{18225} V^8 \qquad \forall P, Q;$$
   - Combining Part 1 with Theorem 3 yields the global closed-form Kullback–Leibler inequality
     $$D(P \| Q) \;\ge\; \frac{1}{2} V^2 + \frac{1}{36} V^4 + \left(\frac{41}{12150} + \frac{2}{6075\bigl(1 + \frac{1}{3}V^2\bigr)}\right) V^6 \qquad \forall P, Q,$$
     whose $V^6$ prefactor approaches $\frac{41}{12150} + \frac{2}{6075} = \frac{1}{270}$ as $V \to 0$, recovering via Gilardoni's rational decomposition the sharp sixth-order KL constant $\frac{1}{270}$ proved by Topsøe (2001, *JIPAM*, Thm. 1.3, which also states the $\frac{221}{340200} V^8$ term while leaving the eighth-order proof to the reader), with the exact KL frontier and full proof of the globally stronger polynomial $D(P \| Q) \ge \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{1}{270} V^6 + \frac{221}{340200} V^8$ provided by Fedotov–Harremoës–Topsøe (2003, Thms. 1 & 7).

**Proof.**

**Step 1 (Binary reduction and exact algebraic identities).** By Lemma 1.1(1), $f_J := c_2 g_{2, a_2} + c_4 g_{4, a_4}$ is strictly convex on $(0, \infty)$ with continuous finite perspective on $[0, \infty)^2 \setminus \{(0, 0)\}$. Applying the Data Processing Inequality for $f$-divergences to the binary partition $\{A^c, A\}$ where $A = \{p > q\}$, and setting $t = V/2 \in (0, 1]$ and $p_0 = P(A^c) \in [0, 1 - t]$, we obtain $Q(A^c) = p_0 + t$ and
$$J(P, Q) \ge J\bigl(\mathrm{Bern}(p_0), \mathrm{Bern}(p_0 + t)\bigr) = c_2 t^2\left(\frac{1}{y_2} + \frac{1}{1 - y_2}\right) + c_4 t^4\left(\frac{1}{y_4^3} + \frac{1}{(1 - y_4)^3}\right),$$
where $y_2 := p_0 + a_2 t \in (0, 1)$ and $y_4 := p_0 + a_4 t \in (0, 1)$ (both strictly inside $(0, 1)$ even when $p_0 = 0$ or $p_0 = 1 - t$ because $a_2, a_4 \in (0, 1)$ and $t \in (0, 1]$). Let $\delta := y_2 - \frac{1}{2} \in (-\frac{1}{2}, \frac{1}{2})$, $\eta := (a_4 - a_2)t$, and $z := y_4 - \frac{1}{2} = \delta + \eta \in (-\frac{1}{2}, \frac{1}{2})$. Using $V = 2t$, we have the two exact rational identities:
$$\frac{1}{\frac{1}{2} + \delta} + \frac{1}{\frac{1}{2} - \delta} = \frac{4}{1 - 4\delta^2} = 4 + 16\delta^2 + \frac{64\delta^4}{1 - 4\delta^2} \ge 4(1 + 4\delta^2),$$
$$\frac{1}{(\frac{1}{2} + z)^3} + \frac{1}{(\frac{1}{2} - z)^3} = 16\,\frac{1 + 12 z^2}{(1 - 4 z^2)^3}.$$
Observe the exact algebraic difference:
$$(1 + 12 z^2) - (1 + 24 z^2)(1 - 4 z^2)^3 = 16 z^4 (15 - 68 z^2 + 96 z^4) = 16 z^4 \left[96\left(z^2 - \frac{17}{48}\right)^2 + \frac{71}{24}\right] \ge 0,$$
with strict inequality for all $z \neq 0$! Hence for all $z \in (-\frac{1}{2}, \frac{1}{2})$,
$$\frac{1}{(\frac{1}{2} + z)^3} + \frac{1}{(\frac{1}{2} - z)^3} \ge 16(1 + 24 z^2),$$
with equality iff $z = 0$. Substituting both inequalities into $J(\mathrm{Bern}(p_0), \mathrm{Bern}(p_0 + t))$ gives
$$J(P, Q) \ge c_2 V^2 + c_4 V^4 + 4 c_2 V^2 \delta^2 + 24 c_4 V^4 (\delta + \eta)^2.$$
Minimizing the strictly convex quadratic $\delta \mapsto 4 c_2 V^2 \delta^2 + 24 c_4 V^4(\delta + \eta)^2$ over all $\delta \in \mathbb{R}$ gives $\delta_{\mathrm{opt}} = -\frac{6 c_4 V^2}{c_2 + 6 c_4 V^2}\eta$ and minimum value
$$\frac{4 c_2 V^2 \cdot 24 c_4 V^4}{4 c_2 V^2 + 24 c_4 V^4} \eta^2 = \frac{24 c_2 c_4 V^4}{c_2 + 6 c_4 V^2} \cdot \frac{(a_4 - a_2)^2 V^2}{4} = \frac{6 c_2 c_4 (a_2 - a_4)^2}{c_2 + 6 c_4 V^2}\, V^6.$$
If $V > 0$ and $a_2 \neq a_4$, then $\delta$ and $z = \delta + \eta$ cannot both vanish, so at least one of the two algebraic inequalities above is strict. This proves Part 1.

**Step 2 (Proof of Part 2 — Exact sixth- and eighth-order asymptotics).** For $v = 2t \in (0, 2)$, the binary reduction in Step 1 expresses $L_J(v) = \min_{\delta \in I_v} \Phi_v(\delta)$ over the compact feasible interval $I_v := \bigl[-\frac{1}{2} + a_2\frac{v}{2},\; \frac{1}{2} - (1 - a_2)\frac{v}{2}\bigr]$ (corresponding to $p_0 \in [0, 1 - \frac{v}{2}]$), where
$$\Phi_v(\delta) := \frac{c_2 v^2}{1 - 4\delta^2} + c_4 v^4\,\frac{1 + 12(\delta + \eta)^2}{(1 - 4(\delta + \eta)^2)^3}, \qquad \eta = \frac{(a_4 - a_2) v}{2}.$$
Setting $\delta_0(v) := -\frac{6 c_4}{c_2} v^2 \eta = -\frac{3 c_4 (a_4 - a_2)}{c_2} v^3$ (which lies strictly inside $I_v$ for all sufficiently small $v > 0$), we expand $\Phi_v(\delta_0(v))$:
- First term: $\frac{c_2 v^2}{1 - 4\delta_0^2} = c_2 v^2 + 4 c_2 v^2 \delta_0^2 + O(v^{14}) = c_2 v^2 + \frac{36 c_4^2 (a_2 - a_4)^2}{c_2} v^8 + O(v^{14})$.
- Second term: $\delta_0 + \eta = \eta\bigl(1 - \frac{6 c_4}{c_2} v^2\bigr)$, so $4(\delta_0 + \eta)^2 = w\bigl(1 - \frac{12 c_4}{c_2} v^2 + O(v^4)\bigr)$ where $w := (a_2 - a_4)^2 v^2$. Using $\frac{1 + 3u}{(1 - u)^3} = 1 + 6u + 15u^2 + O(u^3)$,
  $$c_4 v^4\Bigl[1 + 6 w\Bigl(1 - \frac{12 c_4}{c_2} v^2\Bigr) + 15 w^2 + O(v^6)\Bigr] = c_4 v^4 + 6 c_4(a_2 - a_4)^2 v^6 + \left[15 c_4(a_2 - a_4)^4 - \frac{72 c_4^2 (a_2 - a_4)^2}{c_2}\right] v^8 + O(v^{10}).$$
Adding the two terms gives the exact upper bound
$$L_J(v) \le \Phi_v(\delta_0(v)) = c_2 v^2 + c_4 v^4 + 6 c_4(a_2 - a_4)^2 v^6 + \left[15 c_4(a_2 - a_4)^4 - \frac{36 c_4^2 (a_2 - a_4)^2}{c_2}\right] v^8 + O(v^{10}).$$
For the matching lower bound, let $\delta_\star(v) \in I_v$ be any global minimizer of the continuous function $\Phi_v$ on the compact interval $I_v$. First—*before* invoking first-order optimality—we apply Step 1's global quadratic estimate to $\delta_\star(v)$ and compare with $\Phi_v(\delta_0(v))$:
$$c_2 v^2 + c_4 v^4 + 4 c_2 v^2 \delta_\star^2 \;\le\; \Phi_v(\delta_\star) \;\le\; \Phi_v(\delta_0(v)) = c_2 v^2 + c_4 v^4 + 6 c_4(a_2 - a_4)^2 v^6 + O(v^8),$$
whence $4 c_2 v^2 \delta_\star^2 \le 6 c_4(a_2 - a_4)^2 v^6 + O(v^8)$ and therefore $|\delta_\star(v)| = O(v^2)$. Since the boundary endpoints of $I_v$ remain at distance $\frac{1}{2} - O(v)$ from $0$, for all sufficiently small $v > 0$ we have $|\delta_\star(v)| < \frac{1}{2} - \max(a_2, 1 - a_2)\frac{v}{2}$, so $\delta_\star(v)$ is guaranteed to lie strictly in the **interior** of $I_v$. First-order stationarity $\Phi_v'(\delta_\star) = 0$ is therefore rigorously justified:
$$\Phi_v'(\delta_\star) = \frac{8 c_2 v^2 \delta_\star}{(1 - 4\delta_\star^2)^2} + 48 c_4 v^4 (\delta_\star + \eta)\frac{1 + 4(\delta_\star + \eta)^2}{(1 - 4(\delta_\star + \eta)^2)^4} = 0.$$
Because $\delta_\star = O(v^2)$ and $\eta = O(v)$, this yields $8 c_2 v^2 \delta_\star(1 + O(v^4)) + 48 c_4 v^4(\delta_\star + \eta)(1 + O(v^2)) = 0$, giving first $\delta_\star = -\frac{6 c_4}{c_2} v^2 \eta + O(v^4) = O(v^3)$, and upon substituting $\delta_\star = O(v^3)$ back into the second term, $\delta_\star = -\frac{6 c_4}{c_2} v^2 \eta + O(v^5)$. Finally, using the exact positive remainder in $\frac{1 + 3u}{(1 - u)^3} = 1 + 6u + 15 u^2 + \frac{u^3(28 - 39u + 15u^2)}{(1 - u)^3} \ge 1 + 6u + 15u^2$ (valid for all $u \in [0, 1)$ since $28 - 39u + 15u^2 = 15(u - \frac{13}{10})^2 + \frac{53}{20} > 0$) and $\frac{1}{1 - 4\delta^2} \ge 1 + 4\delta^2$ yields
$$\Phi_v(\delta_\star) \ge c_2 v^2 + c_4 v^4 + 4 c_2 v^2 \delta_\star^2 + 24 c_4 v^4(\delta_\star + \eta)^2 + 240 c_4 v^4(\delta_\star + \eta)^4.$$
Minimizing the quadratic part gives $\ge \frac{6 c_2 c_4(a_2 - a_4)^2}{c_2 + 6 c_4 v^2} v^6 = 6 c_4(a_2 - a_4)^2 v^6 - \frac{36 c_4^2(a_2 - a_4)^2}{c_2} v^8 + O(v^{10})$, while at $\delta_\star = O(v^3)$, $240 c_4 v^4(\delta_\star + \eta)^4 = 15 c_4(a_2 - a_4)^4 v^8 + O(v^{10})$. Thus upper and lower bounds match identically through $v^8$.

**Step 3 (Proof of Part 3).** Substituting $(c_2, a_2; c_4, a_4) = (\frac{1}{2}, \frac{2}{3}; \frac{1}{36}, \frac{28}{45})$ gives $a_2 - a_4 = \frac{2}{45}$, $6 c_4 / c_2 = \frac{1}{3}$,
$$6 c_4 (a_2 - a_4)^2 = \frac{1}{6} \cdot \frac{4}{2025} = \frac{2}{6075} = \frac{1}{270} - \frac{41}{12150},$$
and
$$15 c_4(a_2 - a_4)^4 - \frac{36 c_4^2 (a_2 - a_4)^2}{c_2} = \frac{5}{12}\cdot\frac{16}{4100625} - \frac{1}{18}\cdot\frac{4}{2025} = \frac{4 - 270}{2460375} = -\frac{266}{2460375} < 0.$$
Therefore $\Phi_v(\delta_0(v)) < \frac{1}{2}v^2 + \frac{1}{36}v^4 + \frac{2}{6075}v^6$ for all sufficiently small $v > 0$, disproving the uncorrected sixth-order polynomial bound $J(P, Q) \ge \frac{1}{2}V^2 + \frac{1}{36}V^4 + \frac{2}{6075}V^6$. Applying $\frac{1}{1 + x} \ge 1 - x$ (valid for all $x \ge 0$ since $\frac{1}{1 + x} - (1 - x) = \frac{x^2}{1 + x} \ge 0$) with $x = \frac{1}{3} V^2$ in Part 1 immediately yields the denominator-free global eighth-order polynomial bound
$$J(P, Q) \;\ge\; \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075}\left(1 - \frac{1}{3} V^2\right) V^6 = \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075} V^6 - \frac{2}{18225} V^8.$$
Finally, combining Part 1 with Theorem 3 gives $D(P \| Q) \ge J(P, Q) + \frac{41}{12150} V^6 \ge \frac{1}{2} V^2 + \frac{1}{36} V^4 + \bigl(\frac{41}{12150} + \frac{2}{6075(1 + \frac{1}{3}V^2)}\bigr) V^6$, recovering the sixth-order KL constant $\frac{1}{270}$ via Gilardoni's decomposition. $\square$

---

## 6. Open Scope Caveats

1. **Uniqueness and closed-form formula of the Phase II interior minimizer $t_\alpha$:** Theorem 2(2) proves rigorously that for every $\alpha \in (\alpha_1^\star, \alpha_2^\star)$, $c(\alpha) < \min(\frac{\alpha}{2}, c_\infty)$ is attained at an interior binary pair $(p_\alpha, t_\alpha) \in (0, 1 - t_\alpha) \times (0, 1/\alpha)$. While numerical evidence indicates that $M_\alpha'(t) = D_\alpha'(t) - t D_\alpha''(t)$ changes sign exactly once on $(0, 1/\alpha)$ for every $\alpha \in (\alpha_1^\star, \alpha_2^\star)$—which, provided the stationary point $M_\alpha(t_\alpha) = 0$ is nondegenerate ($M_\alpha'(t_\alpha) < 0$, equivalently $\left.\frac{d^2}{dt^2}\!\left(\frac{D_\alpha(t)}{4 t^2}\right)\right|_{t = t_\alpha} = -\frac{M_\alpha'(t_\alpha)}{4 t_\alpha^3} > 0$, so that the Implicit Function Theorem applies), would imply uniqueness of $t_\alpha$ and smoothness of $\alpha \mapsto c(\alpha)$ across Phase II—we do **not** claim a global proof of interior minimizer uniqueness or nondegeneracy across the open interval $(\alpha_1^\star, \alpha_2^\star)$; our interval-certified proof of $M'(t) < 0$ on $[t(80), t_\star)$ is executed specifically at the critical boundary $\alpha = \alpha_2^\star$ where it is needed to establish Phase III.
2. **Higher-order ($2n \ge 8$) rational hierarchies for $u - 1 - \log u$:** Theorems 3 and 4 resolve Gilardoni's exact sixth-order conjectures (`ineq.log.6` and `eqn.surplus`) and quantify the general two-term weight-mismatch surplus. Whether analogous $2n$-th order rational Padé-like expansions remain globally valid for all $n \ge 4$ is left open.
3. **Quantum / non-commutative Rényi divergences:** Theorems 1 and 2 are stated and proved for classical probability measures (including continuous alphabets via binary data processing). Extension to Petz or sandwiched quantum Rényi divergences under trace distance requires non-commutative reductions outside the scope of this work.

---

## 7. Exact Machine Verification Summary (`verify.py`)

`verify.py` (pure Python 3 standard library, zero floats, zero `assert` statements, passes `python3 -I -O verify.py`) independently certifies:
- **Section 0:** Fail-closed negative-control tests of the core exact-type, polynomial, Bernstein, interval, and parametric-point helpers (rejecting `bool`, `str`, reversed intervals, zero denominators, invalid precision/iteration counts, non-positive logarithm arguments, and near-$1$ degenerate enclosures in `eval_param_point_iv` raising explicit `ValueError`; `as_frac`'s type guard likewise rejects `float` inputs, while the zero-float script itself contains no float literals).
- **Section 1 (Theorem 1):** Exact bivariate rational polynomial construction and divisibility check modulo $(u - 1)^4$ for $R_\alpha$, strict positivity of all $81$ Bernstein coefficients of $S(u, \alpha)$ and all $77$ Bernstein coefficients of $Q(u, \alpha)$ on $\alpha \in [1, \frac{6}{5}]$, exact exponential-tail inequality on $(0, \frac{1}{3}]$, exact $\mathbb{Q}[\alpha]/(\alpha^2 - \alpha - \frac{1}{5}) \cong \mathbb{Q}(\sqrt{5})$ algebra for the binary witness expansion ($\frac{1}{2}, \frac{1}{40}, \frac{7}{2000}$), $a_6(\alpha_1^\star)$, $R_{6,\alpha_1^\star}$ positivity, and critical sixth-order coefficient $\frac{\alpha_1^\star}{375}$, plus explicit certified counterexamples showing $D_\alpha(P \| Q) < \frac{\alpha}{2} V^2$ for $\alpha > \alpha_1^\star$.
- **Section 2 (Theorem 2):** Exact pure-`Fraction` outward-rounded interval enclosures for $t_\star$, $\alpha_2^\star = 1/t_\star$, and $c_\infty = \frac{1}{8 t_\star(1 - t_\star)}$; exact positivity of all $13$ coefficients of $S_{\alpha_0}$ and $10$ coefficients of $Q_{\alpha_0}$ at $\alpha_0 = \frac{279}{200}$; exact positivity of all $6$ degree-$5$ Bernstein coefficients on $[0, \frac{1024}{625}]$; exact certification that $t(80) < \frac{16}{25}$; exact one-shot tail certification $\frac{dM}{dt}\big|_{t = t(s)} < -\frac{1}{2} < 0$ for all $s \ge 1200$; complete finite-segment certification $\frac{dM}{dt}\big|_{t = t(s)} < 0$ across all $40$ subintervals covering $[80, 1200]$; sampled interval consistency checks confirming that $\phi_\alpha(r_1(s)) - \phi_\alpha(r_2(s))$ enclosures contain zero (complementing the exact algebraic proof in Theorem 2, Step 1, plus exact rational verification at $\alpha = 2$); exact verification of the $3$-point equality family $P = (0, \frac{1}{2}, \frac{1}{2}), Q = (t, \frac{1-t}{2}, \frac{1-t}{2})$ confirming $V = 2t$ and $D_\alpha = -\log(1 - t)$; and Phase II strict separation witnesses $c(\alpha) < \min(\frac{\alpha}{2}, c_\infty)$ at sample $\alpha \in (\alpha_1^\star, \alpha_2^\star)$.
- **Section 3 (Theorem 3):** Exact rational polynomial division of $h'(u)$'s numerator by $(u - 1)^7$ (zero remainder) and strict positivity of all $7$ rational coefficients of $Q_6(u)$, plus outward-rounded interval spot checks of $h(u) > 0$ across $u \in (0, \infty) \setminus \{1\}$.
- **Section 4 (Theorem 4):** Exact symbolic verification of the quartic positivity identity $15 - 68 z^2 + 96 z^4 = 96(z^2 - \frac{17}{48})^2 + \frac{71}{24} > 0$, exact verification of $c_6 = \frac{2}{6075} = \frac{1}{270} - \frac{41}{12150}$ and $c_8 = -\frac{266}{2460375} < 0$, explicit rational binary witness disproving the uncorrected sixth-order polynomial bound $J(P, Q) \ge \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075} V^6$, exact verification of the denominator-free global eighth-order polynomial bound $J(P, Q) \ge \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075} V^6 - \frac{2}{18225} V^8$, and exact non-asymptotic verification across arbitrary $(c_2, a_2; c_4, a_4)$ tuples.

---

## 8. References

1. **G. L. Gilardoni (2006):** *On Pinsker's Type Inequalities and Csiszár's $f$-divergences. Part I: Second and Fourth-Order Inequalities*, `arXiv:cs/0603097v2` (Remark 2, Eq. (14) `ineq.log.6`, Eq. (15) `eqn.surplus`).
2. **G. L. Gilardoni (2006, 2010):** *On the minimum $f$-divergence for given total variation*, *Comptes Rendus Mathématique* **343**(11–12):763–766, 2006 (DOI `10.1016/j.crma.2006.10.027`, Prop. 2.1, Eqs. (2)–(4)); Corrigendum, *Comptes Rendus Mathématique* **348**(5–6):299, 2010 (DOI `10.1016/j.crma.2010.02.006`).
3. **G. L. Gilardoni (2010):** *On Pinsker's and Vajda's Type Inequalities for Csiszár's $f$-Divergences*, *IEEE Trans. Inf. Theory* **56**(11):5377–5386, 2010 (DOI `10.1109/TIT.2010.2068710`, Remark 2, Corollaries 6 and 9, Eq. (15), Section V).
4. **F. Topsøe (2001):** *Bounds for entropy and divergence for distributions over a two-element set*, *J. Inequal. Pure Appl. Math. (JIPAM)* **2**(2), Art. 25, 2001 (Theorem 1.3).
5. **A. A. Fedotov, P. Harremoës, and F. Topsøe (2003):** *Refinements of Pinsker's Inequality*, *IEEE Trans. Inf. Theory* **49**(6):1491–1498, 2003 (Theorems 1 and 7).
6. **M. D. Reid and R. C. Williamson (2011):** *Information, Divergence and Risk for Binary Experiments*, *J. Mach. Learn. Res.* **12**:731–817, 2011 (Theorems 30–31).
7. **D. Berend, P. Harremoës, and A. Kontorovich (2014):** *Minimum KL-Divergence on Complements of $L_1$ Balls*, *IEEE Trans. Inf. Theory* **60**(6):3172–3177, 2014 (DOI `10.1109/TIT.2014.2301446`, `arXiv:1206.6544`, Theorem 1).
8. **T. van Erven and P. Harremoës (2014):** *Rényi Divergence and Kullback–Leibler Divergence*, *IEEE Trans. Inf. Theory* **60**(7):3797–3820, 2014 (`arXiv:1206.2459`, Theorems 3, 9, and 31).
9. **I. Sason (2015):** *On the Rényi Divergence, Joint Range of Relative Entropies, and a Channel Coding Theorem*, `arXiv:1501.03616` (Lemma 2, Propositions 1 and 2).
10. **I. Sason and S. Verdú (2016):** *$f$-Divergence Inequalities*, *IEEE Trans. Inf. Theory* **62**(11):5973–6006, 2016 (`arXiv:1508.00335`, Eq. (21)).
11. **J. Melbourne, S. Talukdar, S. Bhaban, M. Madiman, and M. V. Salapaka (2018/2022):** *The Differential Entropy of Mixtures: New Bounds and Applications*, `arXiv:1805.11257` (*IEEE Trans. Inf. Theory* **68**(4):2123–2146, 2022).
12. **J. Melbourne (2020):** *Strongly Convex Divergences*, *Entropy* **22**(11):1327, 2020.
13. **L. Grosse, S. Saeidian, T. J. Oechtering, and M. Skoglund (2025):** `arXiv:2501.11473v1` (*Strong Data Processing Properties of Rényi-divergences via Pinsker-type Inequalities*) and `arXiv:2501.11473v4` (*Bounds on the privacy amplification of arbitrary channels via the contraction of $f_\alpha$-divergence*) (boundary transition in Theorem 8 and Remark 9 in both versions; interior $p^\star(t)$ remark in Appendix B in v1 and Remark 9 in v4).
