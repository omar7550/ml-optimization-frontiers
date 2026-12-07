# Direct Sharp Equivalence Between the Valiant–Valiant $\ell_{2/3}$-Quasinorm and Peetre's $K$-Functional for Instance-Optimal Identity Testing

**Target Open Problem:** Clément Canonne, *"Open Problem: Tight Characterization of Instance-Optimal Identity Testing"*, Proceedings of Thirty Seventh Conference on Learning Theory (COLT 2024), **PMLR 247:5312–5316**, 2024 ([PMLR page](https://proceedings.mlr.press/v247/canonne24a.html), [PDF](https://proceedings.mlr.press/v247/canonne24a/canonne24a.pdf)).

**Open Question Resolved:** **Open Question 2** (Canonne, COLT 2024, Section 5):
> *"Put together, (1) and (3) imply a relation (and some inequalities) between the '2/3-quasinorm' involved in $\Phi_{\mathrm{VV}}$ and the $K$-functional appearing in $\Phi_{\mathrm{BCG}}$. However, this relation goes through a very contrived argument, involved a statistical hypothesis testing problem! Is there a direct, non-contrived proof that these two quantities are related?"*

---

## 1. Verbatim Definitions and Summary of Main Results

Following Canonne (COLT 2024, Sections 1.1 and 2) verbatim, identify any discrete probability distribution $p \in \Delta(\mathbb{N})$ with its probability mass function $p \in [0, 1]^{\mathbb{N}}$ satisfying $\|p\|_1 = \sum_{i=1}^\infty p_i = 1$.

1. **Valiant–Valiant functional $\Phi_{\mathrm{VV}}(p, \varepsilon)$** (Valiant and Valiant, 2014, 2017; Canonne, 2024, Section 1.1):
   For any $p \in \Delta(\mathbb{N})$ and $\varepsilon \in (0, 1]$:
   - Let $v(p) = (v_1, v_2, \dots) \in [0, 1]^{\mathbb{N}}$ be the non-increasing rearrangement of the positive masses of $p$ (breaking ties arbitrarily), padded with trailing zeros when $|\mathrm{supp}(p)| < \infty$.
   - Let $v(p)^{-\max} = (v_2, v_3, \dots) \in [0, 1]^{\mathbb{N}}$ be obtained from $v(p)$ by removing its largest element $v_1 = \|p\|_\infty$.
   - Let $v(p)^{-\max}_{-\varepsilon} \in [0, 1]^{\mathbb{N}}$ be obtained from $v(p)^{-\max}$ by zeroing out all entries $(v(p)^{-\max})_i$ for $i > i(\varepsilon)$, where
     $$i(\varepsilon) := \min\left\{ j \ge 0 : \sum_{i=j+1}^\infty \bigl(v(p)^{-\max}\bigr)_i \le \varepsilon \right\}.$$
   - Set
     $$\Phi_{\mathrm{VV}}(p, \varepsilon) := \bigl\|v(p)^{-\max}_{-\varepsilon}\bigr\|_{2/3} = \left( \sum_{i=1}^{i(\varepsilon)} \bigl(v(p)^{-\max}_i\bigr)^{2/3} \right)^{3/2} = \left( \sum_{i=2}^{i(\varepsilon)+1} v_i^{2/3} \right)^{3/2},$$
     with the empty sum equal to $0$ when $i(\varepsilon) = 0$.

2. **Blais–Canonne–Gur functional $\Phi_{\mathrm{BCG}}(p, \varepsilon)$** (Blais, Canonne, and Gur, 2017; Canonne, 2024, Section 2):
   For any sequence $a \in \ell_1 + \ell_2$, Peetre's $K$-functional $\kappa_a : (0, \infty) \to [0, \infty)$ is defined by
   $$\kappa_a(t) := \inf_{\substack{(a', a'') \in \ell_1 \times \ell_2 \\ a' + a'' = a}} \bigl(\|a'\|_1 + t\|a''\|_2\bigr). \tag{2}$$
   For any $p \in \Delta(\mathbb{N})$ and $\varepsilon \in (0, 1/2]$, set
   $$\Phi_{\mathrm{BCG}}(p, \varepsilon) := \kappa_p^{-1}(1 - 2\varepsilon)$$
   (with the continuous boundary extension $\kappa_p(0^+) = 0$, so $\Phi_{\mathrm{BCG}}(p, 1/2) = 0$; throughout the theorems below we focus on the non-degenerate range $\varepsilon \in (0, 1/2)$ where $1 - 2\varepsilon \in (0, 1)$).

3. **Indirect relations implied by hypothesis testing** (Canonne, 2024, Eqs. (1) and (3); note Canonne §1.1 fn. 4 and §4 separately flag a near-point-mass caveat in Valiant–Valiant's statistical lower-bound proof, whereas Theorem 4 compares the displayed functionals directly):
   Combining the Valiant–Valiant sample-complexity bounds
   $$\Omega\!\left(\max\!\left\{\frac{1}{\varepsilon},\, \frac{\Phi_{\mathrm{VV}}(q, \varepsilon)}{\varepsilon^2}\right\}\right) \le n(q, \varepsilon) \le O\!\left(\max\!\left\{\frac{1}{\varepsilon},\, \frac{\Phi_{\mathrm{VV}}(q, \varepsilon/16)}{\varepsilon^2}\right\}\right) \tag{1}$$
   with the Blais–Canonne–Gur sample-complexity bounds
   $$\Omega\!\left(\frac{\Phi_{\mathrm{BCG}}(q, \varepsilon)}{\varepsilon}\right) \le n(q, \varepsilon) \le O\!\left(\max\!\left\{\frac{1}{\varepsilon},\, \frac{\Phi_{\mathrm{BCG}}(q, \varepsilon/18)}{\varepsilon^2}\right\}\right) \tag{3}$$
   indirectly implies two coarse inequalities with unspecified universal constants and large parameter shifts ($\varepsilon/18$ and $\varepsilon/16$):
   $$\Phi_{\mathrm{VV}}(q, \varepsilon) \le O\!\left(\max\!\left\{\varepsilon,\, \Phi_{\mathrm{BCG}}(q, \varepsilon/18)\right\}\right), \qquad \Phi_{\mathrm{BCG}}(q, \varepsilon) \le O\!\left(\max\!\left\{1,\, \frac{\Phi_{\mathrm{VV}}(q, \varepsilon/16)}{\varepsilon}\right\}\right).$$

### Overview of Our Direct Resolution

We resolve Open Question 2 completely through an elementary primal–dual analysis of Peetre's $K$-functional—using no hypothesis testing, Poissonization, or communication complexity—and obtain **strictly stronger inequalities with exact sharp constants and exact critical parameter-shift thresholds in both directions**:

| Theorem | Statement | Sharp Constant | Exact Shift Phase Transition |
|---|---|---|---|
| **Theorem 1** | Exact primal–dual parametric characterization of $\kappa_p$ and closed-form $O(k\log k)$ exact rational formula for $\Phi_{\mathrm{BCG}}(p, \varepsilon)^2$ | Exact identity | Applies to all $p \in \Delta(\mathbb{N})$, $\varepsilon \in (0, 1/2)$ |
| **Theorem 2** | $\Phi_{\mathrm{VV}}(p, \varepsilon) \le \Phi_{\mathrm{BCG}}(p, \varepsilon/2)$ for all $p \in \Delta(\mathbb{N})$, $\varepsilon \in (0, 1)$ (strict when $\Phi_{\mathrm{VV}} > 0$) | **$1$** (sharp via $U_k$) | **$c = 1/2$** (fails with unbounded ratio for every $c > 1/2$) |
| **Theorem 3** | $\Phi_{\mathrm{BCG}}(p, \varepsilon) \le \sqrt{1 + \frac{1}{16(2-c)^2}\left(\frac{\Phi_{\mathrm{VV}}(p, c\varepsilon)}{\varepsilon}\right)^2}$ for all $p \in \Delta(\mathbb{N})$, $\varepsilon \in (0, 1/2)$, $c \in (0, 2)$ | **$\frac{1}{4(2-c)}$** (sharp for every $c \in (0, 2)$) | **$c = 2$** (fails with unbounded ratio for every $c \ge 2$) |
| **Theorem 4** | Structural comparison of (1) and (3): VV's lower bound universally dominates BCG's lower bound with **exact sharp constant $1$**, while the two upper bounds are genuinely incomparable in both directions | **$1$** (sharp via point masses as $\varepsilon \to 0^+$) | Upper-bound dominance occurs iff $c_{\mathrm{BCG}} \le \frac{1}{2} c_{\mathrm{VV}}$ |

---

## 2. Theorem 1: Exact Primal–Dual Parametric Characterization of Peetre's $K$-Functional

**Theorem 1 (Primal–Dual Parametrization and Closed-Form Evaluation of $\Phi_{\mathrm{BCG}}$).**
*Let $p \in \Delta(\mathbb{N})$ be any discrete probability distribution with support size $K := |\mathrm{supp}(p)| \in \mathbb{N} \cup \{\infty\}$, and let $p_{\min} := \inf\{p_i : p_i > 0\} \ge 0$. For each $\tau \in (0, \infty)$, define*
$$E_p(\tau) := \sum_{i=1}^\infty p_i \left(1 - \frac{p_i}{\tau}\right)_+, \qquad N_p(\tau) := \sum_{i=1}^\infty \min\!\left(\frac{p_i}{\tau},\, 1\right)^2,$$
*where $(x)_+ := \max(x, 0)$. Then:*
1. *(Strong duality) For every $\tau \in (0, \infty)$, $N_p(\tau) < \infty$, and setting $t(\tau) := \sqrt{N_p(\tau)}$,*
   $$\kappa_p\bigl(t(\tau)\bigr) = 1 - E_p(\tau),$$
   *attained by the primal decomposition $a'_i = (p_i - \tau)_+$, $a''_i = \min(p_i, \tau)$ and certified by the dual vector $u_i = \min(p_i/\tau, 1)$. Moreover, whenever $\tau > p_{\min}$, this primal decomposition is unique (whereas for finite $K$ and $\tau \le p_{\min}$, $t(\tau) = \sqrt{K}$ and every split $b'' = \lambda\mathbf{1}_{\mathrm{supp}(p)}$, $b' = p - b''$ with $\lambda \in [0, p_{\min}]$ attains $\kappa_p(\sqrt{K}) = 1$).*
2. *(Well-posedness of $\Phi_{\mathrm{BCG}}$) On $(p_{\min}, \infty)$, the map $\tau \mapsto E_p(\tau)$ is continuous and strictly increasing onto $(0, 1)$, and $\tau \mapsto t(\tau)$ is continuous and strictly decreasing onto $(0, \sqrt{K})$. Consequently, $\kappa_p$ restricts to a strictly increasing bijection from $(0, \sqrt{K})$ onto $(0, 1)$ (and $\kappa_p(t) = 1$ for $t \ge \sqrt{K}$ when $K < \infty$). For every $\varepsilon \in (0, 1/2)$, there is a unique $\tau^\star \in (p_{\min}, \infty)$ solving $E_p(\tau^\star) = 2\varepsilon$, and*
   $$\Phi_{\mathrm{BCG}}(p, \varepsilon) = \kappa_p^{-1}(1 - 2\varepsilon) = \sqrt{N_p(\tau^\star)}.$$
3. *(Closed-form $O(k \log k)$ exact rational formula for finite support) Suppose $p$ has finite support with sorted positive probabilities $v_1 \ge v_2 \ge \dots \ge v_k > 0$. Define suffix moments $S_1(m) := \sum_{i=m+1}^k v_i$ and $S_2(m) := \sum_{i=m+1}^k v_i^2$ for $0 \le m \le k-1$, and breakpoints $E(m) := S_1(m) - S_2(m)/v_{m+1}$. Then $E(0) \ge E(1) \ge \dots \ge E(k-1) = 0$. For any $\varepsilon \in (0, 1/2)$:*
   - *If $2\varepsilon \ge E(0)$, then $\tau^\star = \frac{S_2(0)}{1 - 2\varepsilon} \ge v_1$ and $\Phi_{\mathrm{BCG}}(p, \varepsilon)^2 = \frac{(1 - 2\varepsilon)^2}{S_2(0)}$.*
   - *Otherwise, letting $m \in \{1, \dots, k-1\}$ be the unique index with $E(m) \le 2\varepsilon < E(m-1)$, we have $\tau^\star = \frac{S_2(m)}{S_1(m) - 2\varepsilon} \in [v_{m+1}, v_m)$ and*
     $$\Phi_{\mathrm{BCG}}(p, \varepsilon)^2 = m + \frac{\bigl(S_1(m) - 2\varepsilon\bigr)^2}{S_2(m)}.$$
   *In particular, whenever $p_1, \dots, p_k, \varepsilon \in \mathbb{Q}$, both $\tau^\star$ and $\Phi_{\mathrm{BCG}}(p, \varepsilon)^2$ are exact rational numbers computable in $O(k \log k)$ arithmetic operations.*

### Proof of Theorem 1

**(1) Strong duality.** Fix $\tau \in (0, \infty)$. Since $\sum_{i=1}^\infty p_i = 1$ and $p_i \ge 0$, at most $\lfloor 1/\tau \rfloor$ indices satisfy $p_i > \tau$, and $\sum_{i: p_i \le \tau} (p_i/\tau)^2 \le \tau^{-2} \sum_i p_i^2 \le \tau^{-2} < \infty$; hence $N_p(\tau) < \infty$ and $t := t(\tau) = \sqrt{N_p(\tau)} \in (0, \infty)$.

*Upper bound (primal feasibility):* Define $a'_i := (p_i - \tau)_+$ and $a''_i := \min(p_i, \tau)$. Clearly $a'_i + a''_i = p_i$ for all $i$, $a' \in \ell_1$ (finite support), and $\|a''\|_2 = \sqrt{\sum_i \min(p_i, \tau)^2} = \tau \sqrt{N_p(\tau)} = \tau t$. Therefore,
$$\kappa_p(t) \le \|a'\|_1 + t\|a''\|_2 = \sum_{i: p_i > \tau} (p_i - \tau) + \tau t^2 = \sum_{i: p_i > \tau} (p_i - \tau) + \tau\left(|\{i : p_i > \tau\}| + \frac{1}{\tau^2}\sum_{i: p_i \le \tau} p_i^2\right) = \sum_{i: p_i > \tau} p_i + \frac{1}{\tau}\sum_{i: p_i \le \tau} p_i^2.$$
Subtracting from $1 = \sum_{i=1}^\infty p_i$ gives
$$\sum_{i: p_i > \tau} p_i + \frac{1}{\tau}\sum_{i: p_i \le \tau} p_i^2 = 1 - \sum_{i: p_i \le \tau} p_i\left(1 - \frac{p_i}{\tau}\right) = 1 - E_p(\tau),$$
so $\kappa_p(t) \le 1 - E_p(\tau)$.

*Lower bound (dual certificate):* Define $u_i := \min(p_i/\tau, 1) \in [0, 1]$. Then $\|u\|_\infty \le 1$ and $\|u\|_2 = \sqrt{N_p(\tau)} = t$. For any decomposition $p = b' + b''$ with $b' \in \ell_1$ and $b'' \in \ell_2$, Hölder's inequality and the Cauchy–Schwarz inequality yield
$$\|b'\|_1 + t\|b''\|_2 \ge \|b'\|_1 \|u\|_\infty + \|b''\|_2 \|u\|_2 \ge \langle b', u \rangle + \langle b'', u \rangle = \langle p, u \rangle = \sum_{i: p_i > \tau} p_i + \sum_{i: p_i \le \tau} \frac{p_i^2}{\tau} = 1 - E_p(\tau).$$
Taking the infimum over $(b', b'')$ gives $\kappa_p(t) \ge 1 - E_p(\tau)$, completing the proof of $\kappa_p(t(\tau)) = 1 - E_p(\tau)$.

*Primal uniqueness for $\tau > p_{\min}$:* Suppose $\tau > p_{\min}$ and $(b', b'')$ attains $\kappa_p(t(\tau)) = 1 - E_p(\tau)$. Then every inequality in the dual chain above must be an equality. If $\|u\|_\infty < 1$ (i.e., $\tau > \|p\|_\infty$), equality in $\|b'\|_1 \ge \|b'\|_1 \|u\|_\infty$ forces $b' = 0$, hence $b'' = p = \min(p, \tau)$. Otherwise $\|u\|_\infty = 1$, so equality in $\|b'\|_1 = \langle b', u \rangle$ forces $b'_i = 0$ for every index $i$ with $u_i < 1$ (i.e., $p_i < \tau$), and equality in Cauchy–Schwarz $\|b''\|_2 \|u\|_2 = \langle b'', u \rangle$ forces $b'' = \lambda u$ for some $\lambda \ge 0$. Because $\tau > p_{\min}$, there exists an index $j$ with $0 < p_j < \tau$, so $b'_j = 0$ and $\lambda (p_j/\tau) = b''_j = p_j$, forcing $\lambda = \tau$. Hence $b''_i = \tau u_i = \min(p_i, \tau)$ and $b'_i = p_i - b''_i = (p_i - \tau)_+$ for all $i$ (even if some coordinates satisfy $p_i = \tau$). Conversely, when $K < \infty$ and $\tau \le p_{\min}$, $t(\tau) = \sqrt{K}$ and any $b'' = \lambda\mathbf{1}_{\mathrm{supp}(p)}$, $b' = p - b''$ with $\lambda \in [0, p_{\min}]$ satisfies $\|b'\|_1 + \sqrt{K}\|b''\|_2 = (1 - K\lambda) + \sqrt{K}(\sqrt{K}\lambda) = 1 = \kappa_p(\sqrt{K})$.

**(2) Monotonicity and bijectivity.** Each term $f_i(\tau) := p_i(1 - p_i/\tau)_+$ is continuous, non-decreasing on $(0, \infty)$, and bounded by $p_i$ with $\sum_i p_i = 1$; by the Weierstrass M-test and dominated convergence, $E_p$ is continuous on $(0, \infty)$ with $\lim_{\tau \to 0^+} E_p(\tau) = 0$ and $\lim_{\tau \to \infty} E_p(\tau) = 1$. If $K < \infty$, then $p_{\min} = v_K > 0$ and $E_p(\tau) = 0$, $N_p(\tau) = K$ for $\tau \in (0, p_{\min}]$; if $K = \infty$, $p_{\min} = 0$. For every $\tau > p_{\min}$, there exists an index $j$ with $0 < p_j < \tau$, on which $f_j(\tau) = p_j(1 - p_j/\tau)$ is strictly increasing and $\min(p_j/\tau, 1)^2 = p_j^2/\tau^2$ is strictly decreasing. Moreover, on any half-line $[\tau_0, \infty)$ with $\tau_0 > 0$, $\min(p_i/\tau, 1)^2 \le \min(p_i/\tau_0, 1)^2$ is summable, so $N_p$ is continuous on $(0, \infty)$ by dominated convergence. Thus on $(p_{\min}, \infty)$, $E_p$ is continuous and strictly increasing onto $(0, 1)$, and $t(\tau) = \sqrt{N_p(\tau)}$ is continuous and strictly decreasing onto $(0, \sqrt{K})$ (with $\lim_{\tau \to \infty} t(\tau) = 0$ by dominated convergence and $\lim_{\tau \to p_{\min}^+} t(\tau) = \sqrt{K}$ by monotone convergence). Since $\kappa_p$ is non-decreasing in $t$, satisfies $\kappa_p(t) \le \|p\|_1 = 1$ for all $t > 0$, and satisfies $\kappa_p(\sqrt{K}) = \kappa_p(t(p_{\min})) = 1 - E_p(p_{\min}) = 1$ when $K < \infty$, we have $\kappa_p(t) = 1$ for all $t \ge \sqrt{K}$. Therefore, for any $\varepsilon \in (0, 1/2)$, $2\varepsilon \in (0, 1)$ has a unique preimage $\tau^\star \in (p_{\min}, \infty)$ under $E_p$, and $\Phi_{\mathrm{BCG}}(p, \varepsilon) = \kappa_p^{-1}(1 - 2\varepsilon) = t(\tau^\star) = \sqrt{N_p(\tau^\star)}$.

**(3) Closed-form finite-support formula.** At $\tau = v_{m+1}$, every $i \le m$ has $v_i \ge v_{m+1}$ (contributing $0$ to $E_p$) and every $i \ge m+1$ has $v_i \le v_{m+1}$, so $E_p(v_{m+1}) = S_1(m) - S_2(m)/v_{m+1} = E(m)$. Monotonicity of $E_p$ gives $E(0) \ge E(1) \ge \dots \ge E(k-1) = 0$. On $[v_{m+1}, v_m]$ (or $[v_1, \infty)$ when $m=0$), the active set $\{i : v_i \le \tau\}$ contains $\{m+1, \dots, k\}$ (with any ties $v_i = \tau$ contributing $0$ to $E_p$ and $1$ to $N_p$), so $E_p(\tau) = S_1(m) - S_2(m)/\tau$. Solving $E_p(\tau^\star) = 2\varepsilon$ directly gives $1/\tau^\star = (S_1(m) - 2\varepsilon)/S_2(m)$ and $N_p(\tau^\star) = m + S_2(m)/(\tau^\star)^2 = m + (S_1(m) - 2\varepsilon)^2/S_2(m)$. $\blacksquare$

---

## 3. Theorem 2: Direct Exact Upper Bound on $\Phi_{\mathrm{VV}}$ via $\Phi_{\mathrm{BCG}}$ and Phase Transition at $c = 1/2$

**Theorem 2 (Sharp Direct Bound $\Phi_{\mathrm{VV}} \le \Phi_{\mathrm{BCG}}$).**
1. *(Universal inequality with exact constant $1$ and shift $c = 1/2$)* For **every** discrete probability distribution $p \in \Delta(\mathbb{N})$ and **every** $\varepsilon \in (0, 1)$,
   $$\Phi_{\mathrm{VV}}(p, \varepsilon) \le \Phi_{\mathrm{BCG}}(p, \varepsilon/2),$$
   with strict inequality whenever $\Phi_{\mathrm{VV}}(p, \varepsilon) > 0$.
2. *(Sharpness of the constant $1$)* For the uniform distribution $U_k$ on $k$ elements and any $\varepsilon \in (0, 1)$,
   $$\lim_{k \to \infty} \frac{\Phi_{\mathrm{VV}}(U_k, \varepsilon)}{\Phi_{\mathrm{BCG}}(U_k, \varepsilon/2)} = \sqrt{1 - \varepsilon},$$
   and hence $\sup_{p \in \Delta(\mathbb{N}),\, \varepsilon \in (0, 1)} \frac{\Phi_{\mathrm{VV}}(p, \varepsilon)}{\Phi_{\mathrm{BCG}}(p, \varepsilon/2)} = 1$.
3. *(Exact phase transition at $c = 1/2$)* For **every** $c > 1/2$ and **every** $\varepsilon \in (0, \frac{1}{2c})$ (note $\frac{1}{2c} < 1$), the family $p^{(k)} \in \Delta([k])$ defined by
   $$p^{(k)}_1 := 1 - 2c\varepsilon, \qquad p^{(k)}_2 = \dots = p^{(k)}_k := \frac{2c\varepsilon}{k - 1}$$
   satisfies $\Phi_{\mathrm{BCG}}(p^{(k)}, c\varepsilon) \le 1$ for all $k \ge 2$, whereas
   $$\Phi_{\mathrm{VV}}(p^{(k)}, \varepsilon) = \frac{(2c - 1)^{3/2}}{\sqrt{2c}}\,\varepsilon\sqrt{k - 1} + O(\varepsilon) \xrightarrow{k \to \infty} \infty.$$
   Consequently, no bound of the form $\Phi_{\mathrm{VV}}(p, \varepsilon) \le C(\varepsilon)\max\{1, \Phi_{\mathrm{BCG}}(p, c\varepsilon)\}$ can hold for any $c > 1/2$.

### Proof of Theorem 2

**(1) Proof of $\Phi_{\mathrm{VV}}(p, \varepsilon) \le \Phi_{\mathrm{BCG}}(p, \varepsilon/2)$.**
Let $v_1 \ge v_2 \ge \dots \ge 0$ be the sorted entries of $p$ with $\sum_{i=1}^\infty v_i = 1$. Since $\varepsilon \in (0, 1)$, we have $\varepsilon/2 \in (0, 1/2)$, so by Theorem 1 there exists a unique $\tau \in (p_{\min}, \infty)$ with
$$E_p(\tau) = \sum_{i=1}^\infty v_i\left(1 - \frac{v_i}{\tau}\right)_+ = \varepsilon, \qquad t := \Phi_{\mathrm{BCG}}(p, \varepsilon/2) = \sqrt{N_p(\tau)} = \sqrt{\sum_{i=1}^\infty \min\!\left(\frac{v_i}{\tau}, 1\right)^2} > 0.$$
Since $\sum_{i=2}^\infty v_i = 1 - v_1 < \infty$, the tail sums vanish and $i(\varepsilon) = \min\{j \ge 0 : \sum_{i=j+2}^\infty v_i \le \varepsilon\}$ is finite. If $i(\varepsilon) = 0$, then $\Phi_{\mathrm{VV}}(p, \varepsilon) = 0 < t$ and we are done.

Assume now that $i(\varepsilon) \ge 1$, and set $k := i(\varepsilon) + 1 \ge 2$ and $S := \{2, 3, \dots, k\}$. By the minimality of $i(\varepsilon)$,
$$\sum_{i=k+1}^\infty v_i \le \varepsilon < \sum_{i=k}^\infty v_i = v_k + \sum_{i=k+1}^\infty v_i, \tag{A}$$
which in particular forces $v_k > 0$.

*Claim 1: $v_k < \tau$.*
Suppose for contradiction that $v_k \ge \tau$. Then $v_i \ge v_k \ge \tau$ for all $i \le k$, so $(1 - v_i/\tau)_+ = 0$ for all $i \le k$. Hence
$$\varepsilon = E_p(\tau) = \sum_{i=k+1}^\infty v_i\left(1 - \frac{v_i}{\tau}\right)_+ \le \sum_{i=k+1}^\infty v_i \le \varepsilon.$$
Since $\varepsilon > 0$, there exists at least one index $j \ge k + 1$ with $v_j > 0$, for which $v_j(1 - v_j/\tau)_+ < v_j$ strictly; this yields $E_p(\tau) < \sum_{i=k+1}^\infty v_i \le \varepsilon$, a contradiction. Thus $v_k < \tau$.

*Claim 2: $\sum_{i \in S} \max(v_i, \tau) < 1$.*
Set $L := \{i \ge 1 : v_i \le \tau\}$ and $L_S := S \cap L$. Because $v_1 \ge v_2 \ge \dots$ and $v_k < \tau$, every index $i > k$ belongs to $L$, giving the disjoint partition $L = (\{1\} \cap L) \sqcup L_S \sqcup \{i : i > k\}$. Multiplying $E_p(\tau) = \varepsilon$ by $\tau > 0$ gives
$$v_1(\tau - v_1)_+ + \sum_{i \in L_S} v_i(\tau - v_i) + \sum_{i > k} v_i(\tau - v_i) = \tau\varepsilon.$$
For every $i \in L_S$ we have $v_i \ge v_k$ and $\tau - v_i \ge 0$, so $v_i(\tau - v_i) \ge v_k(\tau - v_i)$; likewise $v_1 \ge v_k$ gives $v_1(\tau - v_1)_+ \ge v_k(\tau - v_1)_+$. On the right-hand side, (A) yields $\tau\varepsilon < \tau v_k + \tau \sum_{i > k} v_i$. Subtracting $\sum_{i > k} v_i(\tau - v_i)$ from both sides, the $\tau \sum_{i > k} v_i$ terms cancel identically:
$$v_k(\tau - v_1)_+ + v_k \sum_{i \in L_S} (\tau - v_i) < \tau v_k + \sum_{i > k} v_i^2.$$
Since $v_i \le v_k$ for all $i > k$, we have $\sum_{i > k} v_i^2 \le v_k \sum_{i > k} v_i$. Dividing both sides by $v_k > 0$ and using $\tau - (\tau - v_1)_+ = \min(\tau, v_1) \le v_1$ gives
$$\sum_{i \in L_S} (\tau - v_i) < \tau - (\tau - v_1)_+ + \sum_{i > k} v_i \le v_1 + \sum_{i > k} v_i.$$
Adding $\sum_{i \in S} v_i$ to both sides yields Claim 2:
$$\sum_{i \in S} \max(v_i, \tau) = \sum_{i \in S} v_i + \sum_{i \in L_S} (\tau - v_i) < v_1 + \sum_{i \in S} v_i + \sum_{i > k} v_i = 1.$$

*Conclusion via Hölder's inequality:* For each $i \in S$, set $u_i := \min(v_i/\tau, 1) > 0$, noting that $v_i / u_i = \max(v_i, \tau)$. Applying Hölder's inequality with conjugate exponents $(3, 3/2)$ and Claim 2,
$$\sum_{i \in S} v_i^{2/3} = \sum_{i \in S} \bigl(u_i^2\bigr)^{1/3} \bigl(\max(v_i, \tau)\bigr)^{2/3} \le \left(\sum_{i \in S} u_i^2\right)^{1/3} \left(\sum_{i \in S} \max(v_i, \tau)\right)^{2/3} < \bigl(N_p(\tau)\bigr)^{1/3} \cdot 1^{2/3} = t^{2/3}.$$
Raising both sides to the $3/2$ power gives $\Phi_{\mathrm{VV}}(p, \varepsilon) < t = \Phi_{\mathrm{BCG}}(p, \varepsilon/2)$.

**(2) Sharpness of the constant $1$.** For $U_k = (1/k, \dots, 1/k)$, $S_2(0) = 1/k$ and $E(0) = 0$, so Theorem 1(3) gives $\Phi_{\mathrm{BCG}}(U_k, \varepsilon/2) = (1 - \varepsilon)\sqrt{k}$. Meanwhile, $v(U_k)^{-\max}$ has $k - 1$ entries equal to $1/k$, so removing the $\varepsilon$-tail keeps $i(\varepsilon) = (k - 1) - \lfloor \varepsilon k \rfloor = (1 - \varepsilon)k + O(1)$ entries (for $k > 1/(1-\varepsilon)$), giving $\Phi_{\mathrm{VV}}(U_k, \varepsilon) = \frac{i(\varepsilon)^{3/2}}{k} = (1 - \varepsilon)^{3/2}\sqrt{k} + O(k^{-1/2})$. Hence $\Phi_{\mathrm{VV}}(U_k, \varepsilon)/\Phi_{\mathrm{BCG}}(U_k, \varepsilon/2) \to \sqrt{1 - \varepsilon}$ as $k \to \infty$, and taking $\varepsilon \to 0^+$ approaches $1$.

**(3) Phase transition at $c = 1/2$.** Fix $c > 1/2$ and $\varepsilon \in (0, \frac{1}{2c})$. For $p^{(k)} = (1 - 2c\varepsilon, \frac{2c\varepsilon}{k-1}, \dots, \frac{2c\varepsilon}{k-1})$, we have $\|p^{(k)}\|_2 \ge p^{(k)}_1 = 1 - 2c\varepsilon$. Since $\|u\|_2 \le 1 \implies \|u\|_\infty \le 1$, Cauchy–Schwarz gives $\kappa_{p^{(k)}}(1) = \|p^{(k)}\|_2 \ge 1 - 2c\varepsilon$, whence $\Phi_{\mathrm{BCG}}(p^{(k)}, c\varepsilon) = \kappa_{p^{(k)}}^{-1}(1 - 2c\varepsilon) \le 1$ for all $k \ge 2$. On the other hand, for $k$ large enough that $\frac{2c\varepsilon}{k-1} < 1 - 2c\varepsilon$, $v(p^{(k)})^{-\max}$ consists of $k - 1$ copies of $\frac{2c\varepsilon}{k-1}$ of total mass $2c\varepsilon > \varepsilon$. Removing the $\varepsilon$-tail keeps $i(\varepsilon) = (k - 1) - \lfloor \frac{\varepsilon(k-1)}{2c\varepsilon} \rfloor = \lceil \frac{2c - 1}{2c}(k - 1) \rceil$ entries, yielding
$$\Phi_{\mathrm{VV}}(p^{(k)}, \varepsilon) = i(\varepsilon)^{3/2} \cdot \frac{2c\varepsilon}{k - 1} = \frac{(2c - 1)^{3/2}}{\sqrt{2c}}\,\varepsilon\sqrt{k - 1} + O(\varepsilon) \to \infty. \qquad \blacksquare$$

---

## 4. Theorem 3: Direct Sharp Reverse Bound on $\Phi_{\mathrm{BCG}}$ via $\Phi_{\mathrm{VV}}$ and Phase Transition at $c = 2$

**Theorem 3 (Sharp Direct Reverse Bound $\Phi_{\mathrm{BCG}} \le \sqrt{1 + O((\Phi_{\mathrm{VV}}/\varepsilon)^2)}$).**
1. *(Universal exact reverse bound for all $c \in (0, 2)$)* For **every** discrete probability distribution $p \in \Delta(\mathbb{N})$, **every** $\varepsilon \in (0, 1/2)$, and **every** $c \in (0, 2)$,
   $$\Phi_{\mathrm{BCG}}(p, \varepsilon) \le \sqrt{1 + \frac{1}{16(2 - c)^2}\left(\frac{\Phi_{\mathrm{VV}}(p, c\varepsilon)}{\varepsilon}\right)^2}.$$
   In particular, at $c = 1$ (zero parameter shift in $\varepsilon$),
   $$\Phi_{\mathrm{BCG}}(p, \varepsilon) \le \sqrt{1 + \frac{1}{16}\left(\frac{\Phi_{\mathrm{VV}}(p, \varepsilon)}{\varepsilon}\right)^2} \le 1 + \frac{\Phi_{\mathrm{VV}}(p, \varepsilon)}{4\varepsilon}.$$
2. *(Exact sharpness of the constant $\frac{1}{4(2-c)}$ for every $c \in (0, 2)$)* For every $c \in (0, 2)$ and every $\varepsilon \in (0, \frac{1}{12 - 5c})$, consider the $(K+2)$-point distribution
   $$p^{(K)} := \left(1 - (4 - c)\varepsilon,\; 2(2 - c)\varepsilon,\; \underbrace{\frac{c\varepsilon}{K}, \dots, \frac{c\varepsilon}{K}}_{K}\right).$$
   For all sufficiently large $K$, $\Phi_{\mathrm{VV}}(p^{(K)}, c\varepsilon) = 2(2 - c)\varepsilon$ and
   $$\Phi_{\mathrm{BCG}}(p^{(K)}, \varepsilon)^2 - 1 = \frac{1}{4 + \frac{c^2}{(2 - c)^2 K}},$$
   so that
   $$\lim_{K \to \infty} \frac{\varepsilon\sqrt{\Phi_{\mathrm{BCG}}(p^{(K)}, \varepsilon)^2 - 1}}{\Phi_{\mathrm{VV}}(p^{(K)}, c\varepsilon)} = \frac{1}{4(2 - c)}.$$
3. *(Persistence of the $1/\varepsilon$ factor for diffuse distributions with $\|p\|_\infty \to 0$ and $\Phi_{\mathrm{BCG}} \to \infty$)* For every $\varepsilon \in (0, 1/3)$ and every integer $m \ge 1$, the two-block distribution $q^{(m, K)}$ consisting of $m$ atoms of mass $\frac{1 - 3\varepsilon}{m}$ and $K$ atoms of mass $\frac{3\varepsilon}{K}$ satisfies $\|q^{(m, K)}\|_\infty = \frac{1 - 3\varepsilon}{m} < \frac{1}{m}$ for all $K > \frac{3\varepsilon m}{1 - 3\varepsilon}$, satisfies $\Phi_{\mathrm{BCG}}(q^{(m, K)}, \varepsilon) = \sqrt{m + K/9} \to \infty$ for all $K \ge \frac{9\varepsilon m}{1 - 3\varepsilon}$, and
   $$\lim_{K \to \infty} \frac{\Phi_{\mathrm{BCG}}(q^{(m, K)}, \varepsilon)}{\Phi_{\mathrm{VV}}(q^{(m, K)}, \varepsilon)} = \frac{1}{2\sqrt{6}\,\varepsilon}.$$
4. *(Exact phase transition at $c = 2$)* For any $\varepsilon \in (0, 1/2)$:
   - If $c > 2$ (with $c\varepsilon < 1$), $p^{(k)} = (1 - c\varepsilon, \frac{c\varepsilon}{k-1}, \dots, \frac{c\varepsilon}{k-1})$ satisfies $\Phi_{\mathrm{VV}}(p^{(k)}, c\varepsilon) = 0$ for all $k > 1 + \frac{c\varepsilon}{1 - c\varepsilon}$ while $\Phi_{\mathrm{BCG}}(p^{(k)}, \varepsilon) = \sqrt{1 + (\frac{c-2}{c})^2 (k-1)} \to \infty$ for all $k > 1 + \frac{c^2\varepsilon}{(c - 2)(1 - c\varepsilon)}$.
   - Even at the critical boundary $c = 2$, the family $p^{(k, \delta)} = (1 - 2\varepsilon - \delta, \frac{2\varepsilon+\delta}{k-1}, \dots, \frac{2\varepsilon+\delta}{k-1})$ with $\delta \in (0, 1 - 2\varepsilon)$ satisfies $\lim_{k \to \infty} \frac{\Phi_{\mathrm{BCG}}(p^{(k, \delta)}, \varepsilon)}{\Phi_{\mathrm{VV}}(p^{(k, \delta)}, 2\varepsilon)} = \frac{1}{\sqrt{\delta(2\varepsilon + \delta)}} \to \infty$ as $\delta \to 0^+$.
   Hence $c < 2$ is both necessary and sufficient.

### Proof of Theorem 3

**(1) Proof of the universal exact reverse bound.**
Let $v_1 \ge v_2 \ge \dots \ge 0$ be the sorted entries of $p$, fix $\varepsilon \in (0, 1/2)$ and $c \in (0, 2)$, and let $t := \Phi_{\mathrm{BCG}}(p, \varepsilon)$. If $t \le 1$, the claimed bound holds trivially since the right-hand side is at least $1$. Assume therefore that $t > 1$.

*Step 1: Non-emptiness of $S$ and $v_k < \tau$.*
Because $t > 1$, we must have $v_1 < 1 - 2\varepsilon$; otherwise $\|p\|_2 \ge v_1 \ge 1 - 2\varepsilon$, so $\kappa_p(1) = \|p\|_2 \ge 1 - 2\varepsilon$, contradicting $t = \kappa_p^{-1}(1 - 2\varepsilon) > 1$. Hence $1 - v_1 > 2\varepsilon > c\varepsilon$, which implies $i(c\varepsilon) \ge 1$. Set $k := i(c\varepsilon) + 1 \ge 2$, $S := \{2, \dots, k\}$ (with $v_k > 0$), and $T := \{i : i > k\}$, so that $\sum_{i \in T} v_i \le c\varepsilon$.

Let $\tau \in (p_{\min}, \infty)$ be the unique threshold from Theorem 1 with $E_p(\tau) = 2\varepsilon$ and $t^2 = N_p(\tau)$. We must have $v_k < \tau$: if $v_k \ge \tau$, then $v_i \ge \tau$ for all $i \le k$, yielding the contradiction $2\varepsilon = E_p(\tau) = \sum_{i \in T} v_i(1 - v_i/\tau)_+ \le \sum_{i \in T} v_i \le c\varepsilon < 2\varepsilon$. Consequently, $v_i \le v_k < \tau$ for every $i \in T$.

*Step 2: Exact normalization by $\tau$.*
Define $y_i := v_i / \tau \ge 0$ and $x_i := \min(y_i, 1) \in [0, 1]$ for all $i \ge 1$ (noting $y_i > 0$ and $x_i \in (0, 1]$ for every $i \le k$). For every $i \in T$, $y_i = x_i \in [0, 1)$. Moreover, for every $i \ge 1$, the identity $y_i(1 - x_i) = x_i(1 - x_i)$ holds (both sides equal $0$ when $y_i > 1$, and $y_i = x_i$ when $y_i \le 1$). Set
$$A := \sum_{i \in S} x_i(1 - x_i), \qquad D := \sum_{i \in S} x_i^2, \qquad B := \sum_{i \in T} x_i^2, \qquad \tilde{S} := \sum_{i \in S} x_i^{2/3}, \qquad \delta := 1 - x_1 \in [0, 1], \qquad w := t^2 - 1 > 0.$$
Note that $S \neq \emptyset$ and $x_i > 0$ on $S$ imply $\tilde{S} > 0$, $D > 0$, and $0 \le B \le t^2 < \infty$.

From $2\varepsilon = E_p(\tau) = \tau\bigl(x_1(1 - x_1) + A + \sum_{i \in T} x_i(1 - x_i)\bigr)$ and $\sum_{i \in T} x_i = \frac{1}{\tau}\sum_{i \in T} v_i \le \frac{c\varepsilon}{\tau}$, we obtain
$$\frac{(2 - c)\varepsilon}{\tau} \le \frac{2\varepsilon - \sum_{i \in T} v_i}{\tau} = x_1(1 - x_1) + A - B. \tag{B}$$
From $t^2 = N_p(\tau) = x_1^2 + D + B$, we obtain
$$w = t^2 - 1 = D + B - (1 - x_1^2) = D + B - \delta(2 - \delta). \tag{C}$$
Two immediate consequences of (C) are:
1. $D = w + \delta(2 - \delta) - B \le w + 2\delta$ (since $B \ge 0$ and $\delta^2 \ge 0$);
2. $x_1(1 - x_1) + A - B = (A + D) - \bigl(D + B - (1 - x_1^2)\bigr) - (1 - x_1) = (A + D) - w - \delta$, using the identity $x_1(1 - x_1) + (1 - x_1) = 1 - x_1^2$.

*Step 3: Hölder's inequality and exact polynomial optimization.*
By Hölder's inequality with conjugate exponents $(4/3, 4)$ on $S$,
$$A + D = \sum_{i \in S} x_i = \sum_{i \in S} \bigl(x_i^{2/3}\bigr)^{3/4} \bigl(x_i^2\bigr)^{1/4} \le \tilde{S}^{3/4} D^{1/4} \le \tilde{S}^{3/4} (w + 2\delta)^{1/4}.$$
Substituting this and (2) into (B), and setting $r := w/\tilde{S} > 0$ and $d := \delta/\tilde{S} \ge 0$, yields
$$0 < \frac{(2 - c)\varepsilon}{\tau}\sqrt{w} \le \bigl((A + D) - w - \delta\bigr)\sqrt{w} \le \tilde{S}^{3/2}\Bigl((r + 2d)^{1/4} - r - d\Bigr)\sqrt{r}. \tag{D}$$

We now show purely algebraically that $\bigl((r + 2d)^{1/4} - r - d\bigr)\sqrt{r} \le \frac{1}{4}$ for all $r > 0$ and $d \ge 0$:
- First, for any $u \ge 0$, the exact polynomial factorization
  $$(3 + u)^4 - 256 u = (u - 1)^2 (u^2 + 14 u + 81) \ge 0$$
  (since $u^2 + 14 u + 81 = (u + 7)^2 + 32 > 0$) yields $u^{1/4} \le \frac{3 + u}{4}$. Setting $u := 2^{4/3}(r + 2d) > 0$ gives
  $$(r + 2d)^{1/4} \le 3 \cdot 2^{-7/3} + \frac{r + 2d}{2} \implies (r + 2d)^{1/4} - r - d \le 3 \cdot 2^{-7/3} - \frac{r}{2},$$
  with the variable $d$ cancelling identically!
- Second, if $(r + 2d)^{1/4} - r - d \le 0$ the desired inequality $\le \frac{1}{4}$ is trivial; otherwise, by (D) the left-hand side is strictly positive, so $s := 2^{4/3} r$ satisfies $0 < s < 3$, and $3 \cdot 2^{-7/3} - \frac{r}{2} = 2^{-7/3}(3 - s) > 0$. By the exact polynomial factorization
  $$4 - s(3 - s)^2 = (1 - s)^2 (4 - s) \ge 0 \qquad (\forall s \in [0, 4]),$$
  we obtain
  $$\left(3 \cdot 2^{-7/3} - \frac{r}{2}\right)^2 r = 2^{-14/3}(3 - s)^2 \cdot 2^{-4/3} s = \frac{s(3 - s)^2}{64} \le \frac{4}{64} = \frac{1}{16},$$
  and taking square roots gives $\bigl((r + 2d)^{1/4} - r - d\bigr)\sqrt{r} \le \frac{1}{4}$.

*Step 4: Completion.*
Since $x_i = \min(y_i, 1) \le y_i$ for every $i \in S$, we have
$$\tilde{S}^{3/2} = \left(\sum_{i \in S} x_i^{2/3}\right)^{3/2} \le \left(\sum_{i \in S} y_i^{2/3}\right)^{3/2} = \frac{1}{\tau}\left(\sum_{i \in S} v_i^{2/3}\right)^{3/2} = \frac{\Phi_{\mathrm{VV}}(p, c\varepsilon)}{\tau}.$$
Combining this with (D) and cancelling $\tau > 0$ yields $(2 - c)\varepsilon\sqrt{t^2 - 1} \le \frac{1}{4}\Phi_{\mathrm{VV}}(p, c\varepsilon)$, i.e.,
$$\Phi_{\mathrm{BCG}}(p, \varepsilon) = t \le \sqrt{1 + \frac{1}{16(2 - c)^2}\left(\frac{\Phi_{\mathrm{VV}}(p, c\varepsilon)}{\varepsilon}\right)^2}.$$

**(2) Exact sharpness of $\frac{1}{4(2 - c)}$.**
Fix $c \in (0, 2)$ and $\varepsilon \in (0, \frac{1}{12 - 5c})$. Set $p_2 := 2(2 - c)\varepsilon > 0$ and $p_1 := 1 - (4 - c)\varepsilon$. The condition $\varepsilon < \frac{1}{12 - 5c}$ is equivalent to $p_1 > 2 p_2$. For every $K > \frac{c}{2(2-c)}$, the entries of $p^{(K)}$ are strictly sorted: $p_1 > p_2 > \frac{c\varepsilon}{K} > 0$, with total mass $p_1 + p_2 + c\varepsilon = 1$. Since $\sum_{i \ge 3} p^{(K)}_i = c\varepsilon$ while $\sum_{i \ge 2} p^{(K)}_i = p_2 + c\varepsilon > c\varepsilon$, we have $i(c\varepsilon) = 1$, $S = \{2\}$, and $\Phi_{\mathrm{VV}}(p^{(K)}, c\varepsilon) = p_2 = 2(2 - c)\varepsilon$ exactly.

For $\Phi_{\mathrm{BCG}}(p^{(K)}, \varepsilon)$, in Theorem 1(3) we have $E(1) = c\varepsilon(1 - \frac{c\varepsilon}{K p_2}) < c\varepsilon < 2\varepsilon$, while
$$E(0) = p_2\left(1 - \frac{p_2}{p_1}\right) + c\varepsilon\left(1 - \frac{c\varepsilon}{K p_1}\right) \xrightarrow{K \to \infty} p_2\left(1 - \frac{p_2}{p_1}\right) + c\varepsilon > \frac{p_2}{2} + c\varepsilon = 2\varepsilon$$
(since $p_1 > 2 p_2 \implies 1 - p_2/p_1 > 1/2$). Hence for all sufficiently large $K$, $E(1) < 2\varepsilon < E(0)$, so $m = 1$ in Theorem 1(3), with $S_1(1) = p_2 + c\varepsilon = (4 - c)\varepsilon$ and $S_2(1) = p_2^2 + c^2\varepsilon^2/K$. Therefore
$$\Phi_{\mathrm{BCG}}(p^{(K)}, \varepsilon)^2 - 1 = \frac{\bigl(S_1(1) - 2\varepsilon\bigr)^2}{S_2(1)} = \frac{(2 - c)^2 \varepsilon^2}{4(2 - c)^2 \varepsilon^2 + c^2\varepsilon^2/K} = \frac{1}{4 + \frac{c^2}{(2 - c)^2 K}} \xrightarrow{K \to \infty} \frac{1}{4},$$
giving $\frac{\varepsilon\sqrt{\Phi_{\mathrm{BCG}}(p^{(K)}, \varepsilon)^2 - 1}}{\Phi_{\mathrm{VV}}(p^{(K)}, c\varepsilon)} \to \frac{\varepsilon \cdot (1/2)}{2(2 - c)\varepsilon} = \frac{1}{4(2 - c)}$.

**(3) Diffuse persistence of the $1/\varepsilon$ factor.**
For $q^{(m, K)}$ with $K > \frac{3\varepsilon m}{1 - 3\varepsilon}$, the $m$ atoms of mass $a = \frac{1 - 3\varepsilon}{m}$ strictly exceed the $K$ atoms of mass $b = \frac{3\varepsilon}{K}$. At $\tau = 3b = \frac{9\varepsilon}{K}$ (which satisfies $b < \tau < a$ for large $K$), $E_{q^{(m,K)}}(\tau) = K b(1 - b/\tau) = 3\varepsilon(1 - 1/3) = 2\varepsilon$ and $N_{q^{(m,K)}}(\tau) = m + K(b/\tau)^2 = m + K/9$, so $\Phi_{\mathrm{BCG}}(q^{(m, K)}, \varepsilon) = \sqrt{m + K/9}$ exactly. Meanwhile, removing one heavy atom and the $\varepsilon$-tail leaves $m - 1$ heavy atoms and $K - \lfloor K/3 \rfloor = \frac{2}{3}K + O(1)$ light atoms, giving
$$\Phi_{\mathrm{VV}}(q^{(m, K)}, \varepsilon) = \left((m - 1)a^{2/3} + \left(\frac{2}{3}K + O(1)\right)\left(\frac{3\varepsilon}{K}\right)^{2/3}\right)^{3/2} = \left(\frac{2}{3}\right)^{3/2} (3\varepsilon)\sqrt{K} + O(K^{1/6}) = 2\sqrt{\frac{2}{3}}\,\varepsilon\sqrt{K} + O(K^{1/6}).$$
Hence $\Phi_{\mathrm{BCG}}(q^{(m, K)}, \varepsilon) / \Phi_{\mathrm{VV}}(q^{(m, K)}, \varepsilon) \to \frac{1/3}{2\sqrt{2/3}\,\varepsilon} = \frac{1}{2\sqrt{6}\,\varepsilon}$.

**(4) Phase transition at $c = 2$.**
For $c > 2$ with $c\varepsilon < 1$ and $p^{(k)} = (1 - c\varepsilon, \frac{c\varepsilon}{k-1}, \dots, \frac{c\varepsilon}{k-1})$, $1 - p^{(k)}_1 = c\varepsilon \le c\varepsilon$ so $i(c\varepsilon) = 0$ and $\Phi_{\mathrm{VV}}(p^{(k)}, c\varepsilon) = 0$. Meanwhile, for large $k$, taking $m = 1$ in Theorem 1(3) yields $S_1(1) = c\varepsilon$, $S_2(1) = \frac{c^2\varepsilon^2}{k-1}$, and $\Phi_{\mathrm{BCG}}(p^{(k)}, \varepsilon)^2 = 1 + (\frac{c-2}{c})^2(k - 1) \to \infty$.

At $c = 2$, for $p^{(k, \delta)} = (1 - 2\varepsilon - \delta, \frac{2\varepsilon+\delta}{k-1}, \dots, \frac{2\varepsilon+\delta}{k-1})$ with $\delta \in (0, 1 - 2\varepsilon)$ and large $k$:
- Theorem 1(3) with $m = 1$ gives $\Phi_{\mathrm{BCG}}(p^{(k, \delta)}, \varepsilon) = \sqrt{1 + \left(\frac{\delta}{2\varepsilon + \delta}\right)^2 (k - 1)} \sim \frac{\delta}{2\varepsilon + \delta}\sqrt{k}$;
- Removing $p_1$ and the $2\varepsilon$-tail leaves $\lceil \frac{\delta}{2\varepsilon+\delta}(k-1) \rceil$ atoms of mass $\frac{2\varepsilon+\delta}{k-1}$, so $\Phi_{\mathrm{VV}}(p^{(k, \delta)}, 2\varepsilon) \sim \frac{\delta^{3/2}}{(2\varepsilon + \delta)^{1/2}}\sqrt{k}$.
Hence $\lim_{k \to \infty} \frac{\Phi_{\mathrm{BCG}}(p^{(k,\delta)}, \varepsilon)}{\Phi_{\mathrm{VV}}(p^{(k,\delta)}, 2\varepsilon)} = \frac{1}{\sqrt{\delta(2\varepsilon + \delta)}} \to \infty$ as $\delta \to 0^+$. $\blacksquare$

---

## 5. Theorem 4: Structural Comparison of Canonne's Sample-Complexity Bounds (1) and (3)

Canonne (COLT 2024, Section 2) notes that the BCG bounds (3) are *"incomparable to those of (1) (see Blais et al. (2017, Section 6.3))"*. Theorems 1–3 clarify the exact asymmetry between the lower bounds and upper bounds of (1) and (3):

**Theorem 4 (Lower-Bound Dominance vs. Two-Way Upper-Bound Incomparability).**
1. *(Universal dominance of the Valiant–Valiant lower bound over the BCG lower bound with sharp constant $1$)* For **every** $q \in \Delta(\mathbb{N})$ and **every** $\varepsilon \in (0, 1/2)$,
   $$\frac{\Phi_{\mathrm{BCG}}(q, \varepsilon)}{\varepsilon} \le \max\!\left\{\frac{1}{\varepsilon},\, \frac{\Phi_{\mathrm{VV}}(q, \varepsilon)}{\varepsilon^2}\right\},$$
   and constant $1$ is sharp (on a point mass, $\Phi_{\mathrm{BCG}}(\delta_1, \varepsilon)/\varepsilon = (1 - 2\varepsilon)/\varepsilon \to 1/\varepsilon$ as $\varepsilon \to 0^+$; also cf. Theorem 3(1) at $c=1$, giving $\frac{\Phi_{\mathrm{BCG}}(q, \varepsilon)}{\varepsilon} \le \sqrt{(1/\varepsilon)^2 + \frac{1}{16}(\Phi_{\mathrm{VV}}(q,\varepsilon)/\varepsilon^2)^2}$).
   Conversely, on $q^{(k)} = \bigl(1 - 2\varepsilon, \frac{2\varepsilon}{k-1}, \dots, \frac{2\varepsilon}{k-1}\bigr)$, $\frac{\Phi_{\mathrm{BCG}}(q^{(k)}, \varepsilon)}{\varepsilon} \le \frac{1}{\varepsilon}$, whereas $\frac{\Phi_{\mathrm{VV}}(q^{(k)}, \varepsilon)}{\varepsilon^2} = \frac{\sqrt{k-1}}{\sqrt{2}\,\varepsilon} + O(1/\varepsilon)$, so the VV lower bound in (1) exceeds the BCG lower bound in (3) by an unbounded factor $\Theta(\sqrt{k})$.
2. *(Strict two-way incomparability of the upper bounds in (1) and (3))*
   - *(BCG upper bound beats VV upper bound by an unbounded factor in $k$)* For any $\varepsilon \in (0, 1/2)$, on $q^{(k)} = \bigl(1 - \frac{\varepsilon}{9}, \frac{\varepsilon/9}{k-1}, \dots, \frac{\varepsilon/9}{k-1}\bigr)$, $\Phi_{\mathrm{BCG}}(q^{(k)}, \varepsilon/18) \le 1$, so the BCG upper bound in (3) is $O(1/\varepsilon^2)$ (independent of $k$), whereas $\frac{\varepsilon}{9} > \frac{\varepsilon}{16}$ gives $\Phi_{\mathrm{VV}}(q^{(k)}, \varepsilon/16) = \Theta(\varepsilon\sqrt{k})$ and a VV upper bound of $\Theta(\sqrt{k}/\varepsilon) \to \infty$. Similarly, on the Harmonic distribution $H_k(i) \propto 1/i$ ($1 \le i \le k$, recovering the asymptotics of Blais–Canonne–Gur, 2017, §6.3, Eqs. (13)–(14)), $\Phi_{\mathrm{BCG}}(H_k, \varepsilon/18) = \Theta\bigl(k^{\frac{1 - \varepsilon/9}{2}}\bigr)$ while $\Phi_{\mathrm{VV}}(H_k, \varepsilon/16) = \Theta\bigl(\frac{k^{(1 - \varepsilon/16)/2}}{\ln k}\bigr)$, so BCG beats VV by $\Theta(k^{\frac{7}{288}\varepsilon}/\ln k) \to \infty$.
   - *(VV upper bound beats BCG upper bound by $\Theta(1/\varepsilon)$)* For any $\varepsilon \in (0, 1/3)$, on $q^{(k)} = \bigl(1 - 3\varepsilon, \frac{3\varepsilon}{k-1}, \dots, \frac{3\varepsilon}{k-1}\bigr)$ as $k \to \infty$, $\frac{\Phi_{\mathrm{VV}}(q^{(k)}, \varepsilon/16)}{\varepsilon^2} = \Theta(\sqrt{k}/\varepsilon)$ whereas $\frac{\Phi_{\mathrm{BCG}}(q^{(k)}, \varepsilon/18)}{\varepsilon^2} = \Theta(\sqrt{k}/\varepsilon^2)$, so VV beats BCG by $\Theta(1/\varepsilon)$ (unbounded as $\varepsilon \to 0^+$).
   - *(Exact criterion for upper-bound dominance)* By Theorem 2, for any pair of shift constants $c_{\mathrm{VV}}, c_{\mathrm{BCG}} > 0$ and any fixed $\varepsilon > 0$ with $\max(c_{\mathrm{VV}}, 2 c_{\mathrm{BCG}})\varepsilon < 1$, a uniform bound $\Phi_{\mathrm{VV}}(q, c_{\mathrm{VV}}\varepsilon) \le C(\varepsilon)\,\max\{1, \Phi_{\mathrm{BCG}}(q, c_{\mathrm{BCG}}\varepsilon)\}$ holds over all $q \in \Delta(\mathbb{N})$ if and only if $c_{\mathrm{BCG}} \le \frac{1}{2} c_{\mathrm{VV}}$. In particular, BCG's upper bound in (3) can outperform VV's upper bound in (1) precisely because $\frac{1}{18} > \frac{1}{2} \cdot \frac{1}{16} = \frac{1}{32}$.

### Proof of Theorem 4

**(1)** Let $t := \Phi_{\mathrm{BCG}}(q, \varepsilon)$. If $t \le 1$, then $t/\varepsilon \le 1/\varepsilon \le \max\{1/\varepsilon, \Phi_{\mathrm{VV}}(q,\varepsilon)/\varepsilon^2\}$ trivially. If $t > 1$, adopt the notation of Theorem 3's proof at $c = 1$, and set $X := \sum_{i \in S} x_i = A + D$ and $Q := \bigl(\sum_{i \in S} x_i^{2/3}\bigr)^{3/2} = \tilde{S}^{3/2}$. Since $x_i \in (0, 1]$ on $S$, $x_i^{2/3} \ge x_i$ implies $Q \ge X^{3/2}$, while $\|\cdot\|_{2/3} \ge \|\cdot\|_1$ (i.e., $(\sum x_i^{2/3})^{3/2} \ge \sum x_i$) gives $Q \ge X$; hence $Q \ge \max(X, X^{3/2})$. From (B) and (2) of (C) at $c = 1$, $\varepsilon/\tau \le X - w - \delta \le X - (t^2 - 1)$ (as $\delta \ge 0$).
- If $X \ge t^2$, then $Q \ge X^{3/2} \ge t X > t\bigl(X - (t^2 - 1)\bigr) \ge t\varepsilon/\tau$.
- If $X < t^2$, then since $t > 1$ implies $X < t^2 < t(t + 1)$, we have $t\bigl(X - (t^2 - 1)\bigr) - X = (t - 1)\bigl(X - t(t + 1)\bigr) < 0$, so $t\varepsilon/\tau \le t\bigl(X - (t^2 - 1)\bigr) < X \le Q$.

In both cases, $t\varepsilon \le \tau Q \le \Phi_{\mathrm{VV}}(q, \varepsilon)$ (by Step 4 of Theorem 3), giving $\Phi_{\mathrm{BCG}}(q,\varepsilon)/\varepsilon \le \Phi_{\mathrm{VV}}(q,\varepsilon)/\varepsilon^2$. Sharpness of constant $1$ holds on a point mass $\delta_1$ since $\Phi_{\mathrm{BCG}}(\delta_1, \varepsilon)/\varepsilon = (1 - 2\varepsilon)/\varepsilon \to 1/\varepsilon$ as $\varepsilon \to 0^+$. The separation on $q^{(k)} = (1 - 2\varepsilon, \frac{2\varepsilon}{k-1}, \dots, \frac{2\varepsilon}{k-1})$ is Theorem 2(3) at $c = 1$.

**(2)**
- On $q^{(k)} = (1 - \frac{\varepsilon}{9}, \frac{\varepsilon/9}{k-1}, \dots, \frac{\varepsilon/9}{k-1})$, $1 - q^{(k)}_1 = \frac{\varepsilon}{9} = 2(\varepsilon/18)$, so $\|q^{(k)}\|_2 \ge q^{(k)}_1 = 1 - 2(\varepsilon/18)$ implies $\Phi_{\mathrm{BCG}}(q^{(k)}, \varepsilon/18) \le 1$; meanwhile, $\frac{\varepsilon}{9} > \frac{\varepsilon}{16}$ leaves $i(\varepsilon/16) = \lceil \frac{7}{16}(k-1) \rceil$ entries of mass $\frac{\varepsilon/9}{k-1}$, giving $\Phi_{\mathrm{VV}}(q^{(k)}, \varepsilon/16) = \frac{7^{3/2}}{9 \cdot 16^{3/2}}\varepsilon\sqrt{k-1} + O(\varepsilon) = \Theta(\varepsilon\sqrt{k})$.
- For the Harmonic distribution $H_k(i) = \frac{1}{Z_k i}$ ($1 \le i \le k$, $Z_k = \sum_{i=1}^k \frac{1}{i} = \ln k + O(1)$; cf. Blais–Canonne–Gur, 2017, §6.3, Eqs. (13)–(14)):
  - For $\Phi_{\mathrm{VV}}(H_k, \delta)$ (with $\delta = \varepsilon/16$), $j = i(\delta) + 1$ satisfies $\frac{1}{Z_k}\sum_{i=j+1}^k \frac{1}{i} = \frac{\ln(k/j) + O(1)}{Z_k} = \delta + O(1/(j Z_k))$, so $j = \Theta(k^{1 - \delta})$ and $\Phi_{\mathrm{VV}}(H_k, \delta) = \frac{1}{Z_k}\left(\sum_{i=2}^j i^{-2/3}\right)^{3/2} = \Theta\bigl(\frac{j^{1/2}}{\ln k}\bigr) = \Theta\bigl(\frac{k^{(1 - \delta)/2}}{\ln k}\bigr)$.
  - For $\Phi_{\mathrm{BCG}}(H_k, \delta')$ (with $\delta' = \varepsilon/18$), setting $\tau = \frac{1}{Z_k m}$ (real $m \in [1, k]$) yields $E_{H_k}(\tau) = \frac{1}{Z_k}\sum_{i=\lceil m\rceil}^k \frac{1}{i}\left(1 - \frac{m}{i}\right) = \frac{\ln(k/m) - 1 + m/k + O(1/m)}{Z_k}$, so solving $E_{H_k}(\tau) = 2\delta'$ gives $m = \Theta(k^{1 - 2\delta'})$ and $N_{H_k}(\tau) = \lfloor m\rfloor + \sum_{i=\lfloor m\rfloor + 1}^k (m/i)^2 = 2m - \frac{m^2}{k} + O(1) = \Theta(m)$ (since $m/k = \Theta(k^{-2\delta'}) = o(1)$), hence $\Phi_{\mathrm{BCG}}(H_k, \delta') = \Theta(k^{(1 - 2\delta')/2})$.
  Comparing $\delta = \varepsilon/16$ with $2\delta' = \varepsilon/9$ gives $\frac{1 - \varepsilon/16}{2} - \frac{1 - \varepsilon/9}{2} = \frac{7}{288}\varepsilon > 0$.
- For $\varepsilon \in (0, 1/3)$, on $q^{(k)} = (1 - 3\varepsilon, \frac{3\varepsilon}{k-1}, \dots, \frac{3\varepsilon}{k-1})$, removing $q_1$ and the $\frac{\varepsilon}{16}$-tail keeps $\frac{47}{48}(k - 1) + O(1)$ entries of mass $\frac{3\varepsilon}{k-1}$, giving $\Phi_{\mathrm{VV}}(q^{(k)}, \varepsilon/16) = \Theta(\varepsilon\sqrt{k})$, while Theorem 1(3) with $m = 1$ gives $\Phi_{\mathrm{BCG}}(q^{(k)}, \varepsilon/18) = \sqrt{1 + \left(1 - \frac{1}{27}\right)^2(k-1)} = \Theta(\sqrt{k})$.
- The general dominance criterion follows immediately from Theorem 2(1) (together with the fact from Theorem 1(2) that $\delta \mapsto \Phi_{\mathrm{BCG}}(q, \delta)$ is strictly decreasing on $(0, 1/2)$, so $c_{\mathrm{BCG}} \le \frac{1}{2} c_{\mathrm{VV}} \implies \Phi_{\mathrm{VV}}(q, c_{\mathrm{VV}}\varepsilon) \le \Phi_{\mathrm{BCG}}(q, \frac{1}{2} c_{\mathrm{VV}}\varepsilon) \le \Phi_{\mathrm{BCG}}(q, c_{\mathrm{BCG}}\varepsilon)$) and Theorem 2(3) applied with $\tilde{\varepsilon} = c_{\mathrm{VV}}\varepsilon$ and $\tilde{c} = c_{\mathrm{BCG}}/c_{\mathrm{VV}} > 1/2$ (which satisfies $\tilde{\varepsilon} < \frac{1}{2\tilde{c}} \iff 2c_{\mathrm{BCG}}\varepsilon < 1$). $\blacksquare$

---

## 6. Scope of Verification

This section distinguishes what is established by complete analytical proof versus what is checked deterministically in exact arithmetic by [`verify.py`](verify.py).

### Analytical Proofs (Universal over all $p \in \Delta(\mathbb{N})$ and all real parameters)
- **Theorem 1** (Strong duality for Peetre's $K$-functional $\kappa_p$, continuity/strict monotonicity on $(p_{\min}, \infty)$ including infinite-support distributions, and exact finite-support closed form).
- **Theorem 2(1)–(3)** (Universal inequality $\Phi_{\mathrm{VV}}(p, \varepsilon) \le \Phi_{\mathrm{BCG}}(p, \varepsilon/2)$ for all $p \in \Delta(\mathbb{N})$ and $\varepsilon \in (0, 1)$, asymptotic sharpness of constant $1$ via $U_k$, and phase transition for every $c > 1/2$).
- **Theorem 3(1)–(4)** (Universal inequality $\Phi_{\mathrm{BCG}}(p, \varepsilon) \le \sqrt{1 + \frac{1}{16(2-c)^2}(\Phi_{\mathrm{VV}}(p, c\varepsilon)/\varepsilon)^2}$ for all $p \in \Delta(\mathbb{N})$, $\varepsilon \in (0, 1/2)$, $c \in (0, 2)$; exact sharpness of $\frac{1}{4(2-c)}$ for every $c \in (0, 2)$; diffuse $1/\varepsilon$ persistence; and phase transition for every $c \ge 2$).
- **Theorem 4(1)–(2)** (Universal lower-bound dominance with exact sharp constant $1$, two-way upper-bound incomparability on spike and Harmonic families, and exact shift criterion $c_{\mathrm{BCG}} \le \frac{1}{2} c_{\mathrm{VV}}$).

### Deterministic Exact Arithmetic Checks in `verify.py` (Exit 0, Python stdlib `fractions.Fraction` + Exact Integer Cube Roots)
`verify.py` uses **zero floating-point arithmetic** in any assertion, combining exact `Fraction` computation of $\tau^\star$ and $\Phi_{\mathrm{BCG}}(p, \varepsilon)^2$ with certified 30-digit exact rational interval enclosures $[L, U]$ ($L^3 \le x \le U^3$) for individual terms of $\Phi_{\mathrm{VV}}(p, \varepsilon)^2$ on finite-support distributions:
1. **Primal–dual strong duality & universal inequalities** across 432 diverse rational $(p, \varepsilon)$ instances (point mass, uniform, Harmonic, geometric, cube-rational, near-point-mass spikes, tied distributions, and pseudo-random rational distributions), verifying primal value $= $ dual value $= 1 - 2\varepsilon$ identically as `Fraction`, Claim 2 ($\sum_{i \in S} \max(v_i, \tau^\star) < 1$), Theorem 2(1) for both $\varepsilon \in (0, 1/2)$ and $\varepsilon \in (1/2, 1)$, Theorem 3(1) across $c \in \{1/2, 1, 3/2, 9/5\}$, and Theorem 4(1) (both exact sharp constant $1$ and the $\frac{\sqrt{17}}{4}$ bound).
2. **Sharpness & phase-transition certificates** in exact block `Fraction` arithmetic up to support sizes $k = 10^{15}$: constant $1$ tightness on $U_{10^8}$ ($> 0.9998$); $c > 1/2$ unbounded separation for $c \in \{0.51, 0.6, 0.75, 1, 2\}$; exact closed-form identity $\Phi_{\mathrm{BCG}}(p^{(K)}, \varepsilon)^2 - 1 = \frac{1}{4 + c^2/((2-c)^2 K)}$ matching $\frac{1}{16(2-c)^2}$ to $< 0.1\%$ across $c \in \{1/2, 1, 3/2, 9/5, 19/10\}$; diffuse $1/\varepsilon$ persistence at $m = 10, 100$ and $K = 10^{15}$; and $c \ge 2$ phase-transition blow-ups (both $c > 2$ and $c = 2, \delta \to 0^+$).
3. **Sample-complexity comparison certificates** (Theorem 4): lower-bound separation ($k = 10^7$), BCG-beats-VV upper-bound separation ($k = 10^8$), VV-beats-BCG upper-bound separation ($\varepsilon = 10^{-3}, k = 10^9$), and Canonne Section 4 corner case ($q_1 = 1 - \frac{3}{2}\varepsilon$).
4. **Core polynomial SOS factorizations** used in Theorem 3: $(3 + u)^4 - 256 u = (u - 1)^2(u^2 + 14 u + 81)$ (with negative quadratic discriminant $-128$), $4 - s(3 - s)^2 = (1 - s)^2(4 - s)$, and the Harmonic exponent arithmetic identity $\frac{1}{2}(\frac{1}{9} - \frac{1}{16}) = \frac{7}{288}$ (note: the Harmonic asymptotic derivation itself is analytical).

---

## References

- Eric Blais, Clément L. Canonne, and Tom Gur. *Distribution testing lower bounds via reductions from communication complexity.* In CCC 2017, LIPIcs vol. 79, pp. 28:1–28:40, 2017 (Section 6.3, Eqs. (13)–(14), for uniform and Harmonic asymptotics).
- Clément Canonne. *Relation between two different functionals ($\|p^{-\max}_{-\varepsilon}\|_{2/3}$ vs. $\kappa_p^{-1}(1-2\varepsilon)$).* MathOverflow Question 332062, 2019 (precursor question; note point-mass floor obstruction in the answer).
- Clément Canonne. *Open Problem: Tight Characterization of Instance-Optimal Identity Testing.* In Proceedings of Thirty Seventh Conference on Learning Theory (COLT 2024), PMLR 247:5312–5316, 2024.
- Gregory Valiant and Paul Valiant. *An automatic inequality prover and instance optimal identity testing.* In FOCS 2014, pp. 51–60, 2014; full version in *SIAM J. Comput.*, 46(1):429–455, 2017.
