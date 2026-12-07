# Resolution of the Gan–Kim Weak Log-Majorization Conjecture and Sharp Power-Scaling Laws for the Bures–Wasserstein Matrix Mean

## 0. Pedigree, Notation, and Summary of Results

### 0.1 Pedigree and Problem Origin

Let $\mathbb{P}_m$ denote the open cone of $m \times m$ Hermitian positive definite matrices, and let $\mathbb{H}_m$ denote the real vector space of $m \times m$ Hermitian matrices equipped with the Löwner partial order $X \le Y \iff Y - X \succeq 0$ and the Frobenius norm $\|X\|_F = (\operatorname{Tr}(X^2))^{1/2}$.

In their landmark study of the Bures–Wasserstein geometry on $\mathbb{P}_m$, **Bhatia, Jain, and Lim** (*Expositiones Mathematicae* **37**(2):165–191, 2019, DOI `10.1016/j.exmath.2018.01.002`, `arXiv:1712.01504`; companion paper *"Inequalities for the Wasserstein mean of positive definite matrices"*, *Linear Algebra Appl.* **576**:108–123, 2019, DOI `10.1016/j.laa.2018.03.017`, `arXiv:1803.03357`)—building on the Gaussian Wasserstein barycenter theory of **Agueh and Carlier** (*SIAM J. Math. Anal.* **43**(2):904–924, 2011, DOI `10.1137/100805741`)—defined the **multivariable Bures–Wasserstein barycenter** $W = \Omega(\omega; A_1, \dots, A_n) \in \mathbb{P}_m$ of matrices $A_1, \dots, A_n \in \mathbb{P}_m$ with strictly positive probability weights $\omega = (\omega_1, \dots, \omega_n) \in \Delta_n$ ($\omega_i > 0$, $\sum_{i=1}^n \omega_i = 1$) as the unique minimizer in $\mathbb{P}_m$ of
$$
F(X) := \sum_{i=1}^n \omega_i \, d_{\mathrm{BW}}^2(X, A_i) = \sum_{i=1}^n \omega_i \Bigl[\operatorname{Tr}(X) + \operatorname{Tr}(A_i) - 2\operatorname{Tr}\bigl((X^{1/2} A_i X^{1/2})^{1/2}\bigr)\Bigr],
$$
equivalently the unique solution in $\mathbb{P}_m$ of the nonlinear matrix fixed-point equation
$$
W = \sum_{i=1}^n \omega_i \bigl(W^{1/2} A_i W^{1/2}\bigr)^{1/2}. \tag{0.1}
$$
For $n = 2$ and $\omega = (1-t, t)$ with $t \in [0, 1]$, this barycenter admits the closed form
$$
A \diamond_t B := (1-t)^2 A + t^2 B + t(1-t)\bigl[A(A^{-1}\# B) + (A^{-1}\# B)A\bigr] = \bigl((1-t)I + t(A^{-1}\# B)\bigr)\, A\, \bigl((1-t)I + t(A^{-1}\# B)\bigr), \tag{0.2}
$$
where $X \# Y := X^{1/2} (X^{-1/2} Y X^{-1/2})^{1/2} X^{1/2}$ is the Kubo–Ando geometric mean.

For the Kubo–Ando weighted geometric mean $A \#_t B$, the classical **Ando–Hiai log-majorization theorem** (*Linear Algebra Appl.* **197–198**:113–131, 1994, DOI `10.1016/0024-3795(94)90484-7`) establishes that the power-scaled map $p \mapsto (A^p \#_t B^p)^{1/p}$ is monotonically **decreasing** in log-majorization on $(0, \infty)$ (increasing toward $\exp((1-t)\log A + t\log B)$ as $p \searrow 0^+$), whereas for the spectral geometric mean $A \natural_t B$ the map $p \mapsto (A^p \natural_t B^p)^{1/p}$ is monotonically **increasing** in log-majorization on $(0, \infty)$ (**Gan & Tam**, 2022; see Gan & Kim 2024, §5). Motivated by these log-majorization monotonicity laws and by **Hwang and Kim** (*J. Math. Anal. Appl.* **475**(2):1744–1753, 2019, DOI `10.1016/j.jmaa.2019.03.049`), **Gan and Kim** (*J. Math. Anal. Appl.* **530**(2):127711, 2024, DOI `10.1016/j.jmaa.2023.127711`, `arXiv:2301.07934v4`) posed the following explicit open conjecture at the end of Section 5:

> **Conjecture 5.7 (Gan & Kim, 2024).** *For all $A, B \in \mathbb{P}_m$, $t \in (0, 1)$, and $0 < p \le q$,*
> $$
> (A^p \diamond_t B^p)^{1/p} \prec_{w\log} (A^q \diamond_t B^q)^{1/q},
> $$
> *meaning that for every $k \in \{1, \dots, m\}$, $\prod_{j=1}^k \lambda_j\!\bigl((A^p \diamond_t B^p)^{1/p}\bigr) \le \prod_{j=1}^k \lambda_j\!\bigl((A^q \diamond_t B^q)^{1/q}\bigr)$, where $\lambda_1(X) \ge \dots \ge \lambda_m(X) > 0$ denote the eigenvalues of $X \in \mathbb{P}_m$ in nonincreasing order.*

*Prior refutation on the $q = 2p$ slice.* A public counterexample posted on October 19, 2026 (`https://github.com/the-omega-institute/trureturing/issues/19050`), accompanied by a pinned Lean formalization (`D5/S3/Quantum/Matrix/GanKimConjectureRefutation.lean`, dated November 15, 2026, commit `a857237bedcc80d56d3b670cd7418bfc91c54199`), establishes the all-weight determinant reversal at $(p = 1/2, q = 1)$ for every $t \in (0, 1)$. By power rescaling $(A, B) \mapsto (A^{1/(2p)}, B^{1/(2p)})$, that refutation immediately extends to the entire ratio-2 slice $q = 2p$, and by block-diagonal lifting extends to every leading index $2 \le k \le m$ on that $q = 2p$ slice. Crediting that October/November 2026 refutation and its immediate $q = 2p$ / block-lift consequences, the results below extend the refutation to **arbitrary exponent ratios** $0 < p < q$ (including arbitrarily close exponents $q/p \to 1^+$ and arbitrarily large $q/p$) across every $2 \le k \le m$ and $m \ge 2$ (Theorem 1), establishing the commuting collapse of Gan & Kim Theorems 5.3 & 5.6 and the exact fixed-vs.-simultaneous-weight analysis of Proposition 5.2 / Lemma 5.1(i) (Theorem 2), deriving the exact second-order Lie–Trotter variance coefficient and local monotonicity theorem (Theorem 3), proving the universal multivariable trace-power inequality and its equality characterization (Theorem 4 & Corollary 4.1), and establishing the sharp Schatten-$r$ derivative failure above the endpoint-dominance threshold $p_{\mathrm{crit}}(r) = r$ together with refutation of additive weak submajorization $\prec_w$ for $p > 1$ (Theorem 5).

Similarly, we write $X \prec_w Y$ for **additive weak submajorization**: $\sum_{j=1}^k \lambda_j(X) \le \sum_{j=1}^k \lambda_j(Y)$ for every $k \in \{1, \dots, m\}$. For $r \in (0, \infty)$, we denote $\|X\|_r := (\operatorname{Tr}(X^r))^{1/r}$ for $X \in \mathbb{P}_m$ (the Schatten-$r$ norm for $r \ge 1$ and Schatten-$r$ quasi-norm for $0 < r < 1$). Throughout, we abbreviate
$$
W_p := \Omega(\omega; A_1^p, \dots, A_n^p), \qquad M_p := W_p^{1/p} \qquad (p > 0),
$$
and for $n = 2$, $W_p = A^p \diamond_t B^p$ and $M_p = (A^p \diamond_t B^p)^{1/p}$.

### 0.2 Summary of Main Results

We completely resolve Gan & Kim's Conjecture 5.7 in the negative across **all** dimensions, indices $k \ge 2$, weights, and exponent pairs, diagnose the exact structural collapse and proof defect in Gan & Kim's Section 5 partial results, and establish the sharp positive and negative power-scaling laws governing the multivariable Bures–Wasserstein barycenter:

1. **Theorem 1 (Extension of the Refutation of Gan & Kim Conjecture 5.7 to Arbitrary Exponent Ratios).** Extending the October/November 2026 all-weight refutation at $(p = 1/2, q = 1)$ (which via power rescaling and block lifting already covers the ratio-2 slice $q = 2p$ for all $2 \le k \le m$) to **arbitrary exponent ratios** $q/p \in (1, \infty)$, for **every** $m \ge 2$, **every** $k \in \{2, \dots, m\}$, **every** $t \in (0, 1)$, and **every** $0 < p < q$, there exist explicit pairs $A, B \in \mathbb{P}_m$ such that $\prod_{j=1}^k \lambda_j(M_p) > \prod_{j=1}^k \lambda_j(M_q)$. In particular, Conjecture 5.7 fails globally for every non-trivial parameter tuple. We give closed-form $2 \times 2$ invariants (Lemma 1.1) and exact rational witnesses, including a pair where $W_1 = A \diamond_{1/2} B \in \mathbb{Q}^{2\times 2}$ has zero square roots and $D_1^2 / D_2^2 = \det(W_1)^2 / \det(W_2) > 4$ (so $D_1 > 2 D_2$).
2. **Theorem 2 (Commuting Collapse of Gan & Kim Theorems 5.3 & 5.6; Fixed-vs.-Simultaneous-Weight Analysis and Repair of Proposition 5.2 & Lemma 5.1(i)).** Gan & Kim (`arXiv:2301.07934v4`, §5) assume the square inequality $(A^{-1}\# B)^2 \le A^{-2}\# B^2$ in Theorem 5.3 and the family of comparisons $(A^{-p}\# B^p)^{1/p} \le (A^{-q}\# B^q)^{1/q}$ ($0 < p \le q \le 1$, Eq. (5.15), which at $(p, q) = (1/2, 1)$ gives the square inequality $(A^{-1/2}\# B^{1/2})^2 \le A^{-1}\# B$ directly and collapses there) in Theorem 5.6. Generalizing to **every** real $r > 1$ (building on Gan & Kim Remark 5.5 for the $r = 2$ equality case and Hiai's trace-equality criterion, `arXiv:2402.16067v3`, Appendix A), $(A^{-1}\# B)^r \le A^{-r}\# B^r$ holds **if and only if** $AB = BA$, so both Theorems 5.3 and 5.6 collapse to commuting pairs. Moreover, for Proposition 5.2 ($q = 2$ on specified weight intervals), Step 2 and the fixed-weight inference from Lemma 5.1(i) fail already for $1 \times 1$ positive scalars ($A = 1/2, B = 4, t = 1/10$, and more generally $A = \frac{1}{4(1-t)^2}, B = \frac{1}{4t^2}$ for every $t \in (0, 1) \setminus \{1/2\}$); we establish the exact validity conditions ($t = 1/2$ at fixed weight, or the simultaneous hypothesis over all $t \in (0, 1)$) and give clean proofs of the repaired statements.
3. **Theorem 3 (Exact Second-Order Multivariable Lie–Trotter Expansion & Local-vs-Global Dichotomy).** As $p \to 0^+$,
   $$
   \frac{1}{p}\log \Omega(\omega; e^{p H_1}, \dots, e^{p H_n}) = \bar{H} + \frac{p}{4}\sum_{i=1}^n \omega_i (H_i - \bar{H})^2 + O(p^2), \qquad \bar{H} := \sum_{i=1}^n \omega_i H_i.
   $$
   Consequently, whenever $\sum_{i=1}^n \omega_i (H_i - \bar{H})^2 > 0$, $p \mapsto M_p$ is strictly increasing in **every** individual eigenvalue (hence in both $\prec_{w\log}$ and $\prec_w$) on a right neighborhood $(0, p_0)$ of $0$, explaining why global monotonicity fails despite universal local monotonicity near $p = 0^+$.
4. **Theorem 4 (Universal Multivariable Bures–Wasserstein Trace Power Inequality).** For all $n \ge 2$, $m \ge 1$, $A_1, \dots, A_n \in \mathbb{P}_m$, $\omega \in \Delta_n$ with $\omega_i > 0$, and all $q \ge 1$,
   $$
   \operatorname{Tr}\!\bigl(\Omega(\omega; A_1, \dots, A_n)^q\bigr) \le \operatorname{Tr}\!\bigl(\Omega(\omega; A_1^q, \dots, A_n^q)\bigr),
   $$
   with equality for $q > 1$ **if and only if** $A_1 = \dots = A_n$. Combined with Bhatia–Jain–Lim (`arXiv:1803.03357`, Theorem 1), this yields the full multivariable Schatten-$r$ endpoint-dominance chain $\|\exp(\sum_i \omega_i \log A_i)\|_r \le \|M_p\|_r \le \|M_r\|_r$ for **every** $n \ge 2$ and $0 < p \le r$, as well as a one-line proof of $\lambda_1(W_1)^q \le \lambda_1(W_q)$ and $W_1^q \prec_w W_q$ in $m = 2$ whenever $\det(W_1)^q \ge \det(W_q)$ (Corollary 4.1).
5. **Theorem 5 (Sharp Endpoint-Dominance Threshold $p_{\mathrm{crit}}(r) = r$ for Schatten-$r$ Norms & Non-Monotonicity / Refutation of Additive Weak Submajorization for $p > 1$).** For every $r \in (0, \infty)$ and every $p > r$, endpoint dominance $\|M_p\|_r \le \|M_r\|_r$ fails already on distinct positive scalar multiples of the identity $A = a_1 I_m, B = a_2 I_m$ ($0 < a_1 < a_2$), where $M_u = ((1 - t) a_1^{u/2} + t a_2^{u/2})^{2/u} I_m$ is a strictly increasing weighted power mean of order $u/2$ so $\|M_p\|_r > \|M_r\|_r$; paired with Corollary 4.1(i), this establishes $p_{\mathrm{crit}}(r) = r$ as the sharp threshold for **endpoint dominance** $\|M_p\|_r \le \|M_r\|_r$. Independently, for every $r \in (0, \infty)$, every $m \ge 2$, and every $p_0 > r$, Theorem 5 constructs non-commuting pairs $A, B \in \mathbb{P}_m$ where $p \mapsto \|(A^p \diamond_{1/2} B^p)^{1/p}\|_r$ has strictly negative derivative at $p_0$ (refuting monotonicity across nearby exponents above $r$; intermediate monotonicity on $(0, r)$ remains open, see Section 6). Setting $r = 1$ proves that even **additive weak submajorization** $M_p \prec_w M_q$ fails for every $p_0 > 1$, certified by exact rational witnesses for both trace ($r = 1$: $p = 2$ vs. $q = 4$) and Frobenius norm ($r = 2$: $p = 4$ vs. $q = 8$).

---

## 1. Complete Global Refutation of Gan & Kim (2024) Conjecture 5.7

We begin with exact, symmetric $2 \times 2$ closed-form formulas for the trace and determinant of $A \diamond_t B$.

### Lemma 1.1 (Exact Symmetric $2 \times 2$ Bures–Wasserstein Invariants)
*Let $A, B \in \mathbb{P}_2$ and $t \in [0, 1]$, and define the Bures–Wasserstein fidelity*
$$
F := \operatorname{Tr}\!\bigl((A^{1/2} B A^{1/2})^{1/2}\bigr) = \sqrt{\operatorname{Tr}(AB) + 2\sqrt{\det A \det B}} > 0.
$$
*Then:*
$$
\operatorname{Tr}(A \diamond_t B) = (1-t)^2 \operatorname{Tr}(A) + t^2 \operatorname{Tr}(B) + 2t(1-t) F, \tag{1.1}
$$
$$
\sqrt{\det(A \diamond_t B)} = (1-t)^2 \sqrt{\det A} + t^2 \sqrt{\det B} + t(1-t)\,\frac{\sqrt{\det B}\,\operatorname{Tr}(A) + \sqrt{\det A}\,\operatorname{Tr}(B)}{F}. \tag{1.2}
$$

**Proof.** Set $M := (A^{1/2} B A^{1/2})^{1/2} \in \mathbb{P}_2$ and $G := A^{-1} \# B = A^{-1/2} M A^{-1/2} \in \mathbb{P}_2$.
Since $M^2 = A^{1/2} B A^{1/2}$, we have $\operatorname{Tr}(M^2) = \operatorname{Tr}(AB)$ and $\det(M) = \sqrt{\det(M^2)} = \sqrt{\det A \det B}$. By the $2 \times 2$ Cayley–Hamilton identity $M^2 - \operatorname{Tr}(M) M + \det(M) I = 0$, taking traces yields $\operatorname{Tr}(M)^2 = \operatorname{Tr}(M^2) + 2\det(M) = \operatorname{Tr}(AB) + 2\sqrt{\det A \det B}$; since $M \in \mathbb{P}_2$ has $\operatorname{Tr}(M) > 0$, this gives $F = \operatorname{Tr}(M) = \sqrt{\operatorname{Tr}(AB) + 2\sqrt{\det A \det B}}$.

For (1.1), cyclicity of trace gives $\operatorname{Tr}(A G) = \operatorname{Tr}(G A) = \operatorname{Tr}(A^{1/2} M A^{-1/2}) = \operatorname{Tr}(M) = F$. Taking the trace of (0.2) immediately yields (1.1).

For (1.2), the factored form in (0.2) gives
$$
\det(A \diamond_t B) = \det(A)\,\bigl(\det((1-t)I + t G)\bigr)^2,
$$
which is the $m = 2$ case of the determinant formula of Bhatia–Jain–Lim (2019) and Gan–Huang (2024, *Electron. J. Linear Algebra* **40**:491–505). Since $G \in \mathbb{P}_2$ and $t \in [0, 1]$, $(1-t)I + t G \in \mathbb{P}_2$, so $\det((1-t)I + t G) > 0$. Expanding the $2 \times 2$ characteristic polynomial gives
$$
\det((1-t)I + t G) = (1-t)^2 + t(1-t)\operatorname{Tr}(G) + t^2 \det(G).
$$
Since $\det(G) = \det(A)^{-1}\det(M) = \sqrt{\det B / \det A}$, multiplying by $\sqrt{\det A}$ gives
$$
\sqrt{\det(A \diamond_t B)} = (1-t)^2 \sqrt{\det A} + t^2 \sqrt{\det B} + t(1-t)\sqrt{\det A}\,\operatorname{Tr}(G). \tag{1.3}
$$
To evaluate $\operatorname{Tr}(G)$, conjugate the Cayley–Hamilton identity $M^2 - F M + \sqrt{\det A \det B}\, I = 0$ by $A^{-1/2}$:
$$
B = A^{-1/2} M^2 A^{-1/2} = F G - \sqrt{\det A \det B}\, A^{-1}.
$$
In dimension $2$, $\operatorname{Tr}(A^{-1}) = \operatorname{Tr}(A)/\det(A)$. Taking the trace of the previous display yields
$$
\operatorname{Tr}(B) = F \operatorname{Tr}(G) - \sqrt{\frac{\det B}{\det A}}\,\operatorname{Tr}(A) \implies \sqrt{\det A}\,\operatorname{Tr}(G) = \frac{\sqrt{\det B}\,\operatorname{Tr}(A) + \sqrt{\det A}\,\operatorname{Tr}(B)}{F}.
$$
Substituting this into (1.3) establishes (1.2). $\square$

---

### Theorem 1 (Complete Global Refutation of Gan & Kim Conjecture 5.7)
*Let $A(r) := \operatorname{diag}(r, r^{-1}) \in \mathbb{P}_2$ and $B(r, \theta) := R_\theta \operatorname{diag}(r^{-1}, r) R_\theta^\top \in \mathbb{P}_2$ for $r > 1$ and $\theta \in (0, \pi/2)$, where $R_\theta = \begin{pmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{pmatrix}$.*

**(a) Exact Anti-Aligned Determinant Profile.** *For every $r > 1$, $\theta \in (0, \pi/2)$, $t \in (0, 1)$, and $p > 0$, writing $c_t := 2t(1-t) \in (0, 1/2]$ and $s := \sin\theta \in (0, 1)$,*
$$
D_p(r, \theta, t) := \det\!\bigl((A(r)^p \diamond_t B(r, \theta)^p)^{1/p}\bigr) = \left(1 - c_t + c_t\,\frac{r^p + r^{-p}}{\sqrt{4 + (r^p - r^{-p})^2 s^2}}\right)^{2/p}. \tag{1.4}
$$
*For every fixed $(r, \theta, t) \in (1, \infty) \times (0, \pi/2) \times (0, 1)$:*
1. $D_p(r, \theta, t) > 1$ *strictly for all $p > 0$;*
2. $\lim_{p \searrow 0} D_p(r, \theta, t) = 1$ *(with $\left.\frac{d}{dp}\right|_{p=0^+} \ln D_p = c_t(1 - s^2)(\ln r)^2 > 0$);*
3. $\lim_{p \to \infty} D_p(r, \theta, t) = 1$.

*Consequently, the endpoint limits together with $D_p > 1$ establish **failure of monotonicity** (non-monotonicity of the determinant curve): $p \mapsto D_p(r, \theta, t)$ rises strictly above $1$ and returns to $1$ as $p \to \infty$, so it is **never** nondecreasing on $(0, \infty)$ (making no claim about the number of local peaks or extrema).*

**(b) Universal Failure for Every $(m, k, t, p, q)$.** *For **every** integer $m \ge 2$, **every** $k \in \{2, \dots, m\}$, **every** $t \in (0, 1)$, and **every** real pair $0 < p < q$, there exist $A, B \in \mathbb{P}_m$ such that*
$$
\prod_{j=1}^k \lambda_j\!\bigl((A^p \diamond_t B^p)^{1/p}\bigr) > \prod_{j=1}^k \lambda_j\!\bigl((A^q \diamond_t B^q)^{1/q}\bigr). \tag{1.5}
$$
*Explicitly, fix any $s = \sin\theta \in (0, 1)$, set $L := 1 + c_t(s^{-1} - 1) > 1$ and $\tau := \frac{L^{p/q} - (1 - c_t)}{c_t} \in (1, s^{-1})$. Then for every $r > 1$ satisfying*
$$
r^p - r^{-p} > \frac{2\sqrt{\tau^2 - 1}}{\sqrt{1 - \tau^2 s^2}} \qquad \left(\text{in particular, } r^p > 1 + \frac{2\sqrt{\tau^2 - 1}}{\sqrt{1 - \tau^2 s^2}}\right), \tag{1.6}
$$
*the $2 \times 2$ pair $(A(r), B(r, \theta))$ satisfies $D_p(r, \theta, t) > D_q(r, \theta, t)$. Lifting to any $(m, k)$ with $m \ge 2$ and $2 \le k \le m$ via*
$$
A_m := A(r) \oplus \gamma_{\mathrm{hi}} I_{k-2} \oplus \gamma_{\mathrm{lo}} I_{m-k}, \qquad B_m := B(r, \theta) \oplus \gamma_{\mathrm{hi}} I_{k-2} \oplus \gamma_{\mathrm{lo}} I_{m-k} \tag{1.7}
$$
*with $\gamma_{\mathrm{hi}} > \max\{\lambda_1(M_p^{(2)}), \lambda_1(M_q^{(2)})\}$ and $0 < \gamma_{\mathrm{lo}} < \min\{\lambda_2(M_p^{(2)}), \lambda_2(M_q^{(2)})\}$ yields (1.5).*

**(c) Exact Rational Witnesses ($m = 2, t = 1/2, p = 1, q = 2$).**
1. *Small-integer Pythagorean witness:* $r = 4$, $\sin\theta = 3/5$, $\cos\theta = 4/5$ directly certifies $D_1 > D_2$ (equivalently $D_1^2 > D_2^2$ since $D_1, D_2 > 0$, i.e., $\det(A \diamond_{1/2} B)^2 > \det(A^2 \diamond_{1/2} B^2)$), with squared ratio $D_1^2 / D_2^2 = \det(W_1)^2 / \det(W_2) \approx 1.2098 > 1$ and direct ratio $D_1 / D_2 = \sqrt{D_1^2 / D_2^2} \approx 1.0999 > 1$. (This is an explicit small-integer witness rather than a minimal-$r$ witness: the same rotation and weight already satisfy $D_1 - D_2 > 1/50$ at $r = 3$.)
2. *Zero-square-root $W_1$ witness:* $r = 13$, $\sin\theta = 9/41$, $\cos\theta = 40/41$ satisfies $4 + (13 - 1/13)^2 (9/41)^2 = (1850/533)^2$, so $F_1 = 1850/533 \in \mathbb{Q}$ and $W_1 = A \diamond_{1/2} B \in \mathbb{Q}^{2\times 2}$ is **purely rational** with $D_1 = \det(W_1) = \left(\frac{441}{185}\right)^2 = \frac{194481}{34225}$, while $D_1^2 / D_2^2 = \det(W_1)^2 / \det(W_2) \approx 4.1943 > 4$ (equivalently $D_1 / D_2 = \sqrt{D_1^2 / D_2^2} \approx 2.0480 > 2$, so $D_1 > 2 D_2$).

**Proof.**
**(a)** For any $p > 0$, $A(r)^p = \operatorname{diag}(r^p, r^{-p})$ and
$$
B(r, \theta)^p = R_\theta \operatorname{diag}(r^{-p}, r^p) R_\theta^\top = \begin{pmatrix} r^{-p}\cos^2\theta + r^p\sin^2\theta & (r^{-p} - r^p)\sin\theta\cos\theta \\ (r^{-p} - r^p)\sin\theta\cos\theta & r^{-p}\sin^2\theta + r^p\cos^2\theta \end{pmatrix}.
$$
Hence $\det(A^p) = \det(B^p) = 1$, $\operatorname{Tr}(A^p) = \operatorname{Tr}(B^p) = r^p + r^{-p}$, and
$$
\operatorname{Tr}(A^p B^p) = 2\cos^2\theta + (r^{2p} + r^{-2p})\sin^2\theta = 2 + (r^p - r^{-p})^2 s^2.
$$
Thus $F_p = \sqrt{\operatorname{Tr}(A^p B^p) + 2} = \sqrt{4 + (r^p - r^{-p})^2 s^2}$. Substituting into Lemma 1.1 eq. (1.2) and using $(1-t)^2 + t^2 = 1 - 2t(1-t) = 1 - c_t$ gives
$$
\sqrt{\det(A^p \diamond_t B^p)} = 1 - c_t + c_t\,\frac{r^p + r^{-p}}{\sqrt{4 + (r^p - r^{-p})^2 s^2}}.
$$
Raising to the power $2/p$ yields (1.4).

Now define for $x > 0$:
$$
h(x) := \frac{e^x + e^{-x}}{\sqrt{4 + (e^x - e^{-x})^2 s^2}}, \qquad g(x) := 1 - c_t + c_t h(x).
$$
Since $(e^x + e^{-x})^2 = 4 + (e^x - e^{-x})^2$, we have the identity
$$
h(x)^2 = \frac{4 + (e^x - e^{-x})^2}{4 + (e^x - e^{-x})^2 s^2} = \frac{1}{s^2} - \frac{4(s^{-2} - 1)}{4 + (e^x - e^{-x})^2 s^2}. \tag{1.8}
$$
Because $s \in (0, 1)$, $s^{-2} - 1 > 0$, and $x \mapsto (e^x - e^{-x})^2$ is strictly increasing from $0$ to $+\infty$ on $(0, \infty)$, eq. (1.8) shows immediately that $h$ is strictly increasing on $(0, \infty)$ with $1 < h(x) < s^{-1}$, $\lim_{x \searrow 0} h(x) = 1$, and $\lim_{x \to \infty} h(x) = s^{-1}$. Therefore $g$ is strictly increasing on $(0, \infty)$ with
$$
1 < g(x) < L := 1 + c_t(s^{-1} - 1), \qquad \lim_{x \searrow 0} g(x) = 1, \qquad \lim_{x \to \infty} g(x) = L.
$$
Since $D_p(r, \theta, t) = g(p \ln r)^{2/p}$ and $r > 1$ implies $\ln r > 0$:
1. $g(p \ln r) > 1$ gives $D_p > 1$ strictly for every $p > 0$.
2. As $x \searrow 0$, $(e^x - e^{-x})^2 = 4x^2 + O(x^4)$, so $h(x)^2 = 1 + (1 - s^2)x^2 + O(x^4)$, $h(x) = 1 + \frac{1 - s^2}{2} x^2 + O(x^4)$, and $g(p \ln r) = 1 + \frac{c_t(1 - s^2)}{2}(\ln r)^2 p^2 + O(p^4)$. Hence $\ln D_p = \frac{2}{p}\ln g(p \ln r) = c_t(1 - s^2)(\ln r)^2 p + O(p^3) \to 0$ as $p \searrow 0$, giving $\lim_{p \searrow 0} D_p = 1$ with right derivative $c_t(1 - s^2)(\ln r)^2 > 0$.
3. As $p \to \infty$, $1 < D_p = g(p \ln r)^{2/p} < L^{2/p} \to 1$, so $\lim_{p \to \infty} D_p = 1$.

**(b)** Let $0 < p < q$ and $t \in (0, 1)$, and fix any $s = \sin\theta \in (0, 1)$. Because $L > 1$ and $0 < p/q < 1$, we have $1 < L^{p/q} < L$, so $\tau = \frac{L^{p/q} - (1 - c_t)}{c_t}$ satisfies $1 < \tau < s^{-1}$, hence $\tau^2 - 1 > 0$ and $1 - \tau^2 s^2 > 0$. By (1.8), with $D := r^p - r^{-p} > 0$,
$$
h(p \ln r) > \tau \iff \frac{4 + D^2}{4 + D^2 s^2} > \tau^2 \iff D^2(1 - \tau^2 s^2) > 4(\tau^2 - 1) \iff D > \frac{2\sqrt{\tau^2 - 1}}{\sqrt{1 - \tau^2 s^2}}.
$$
(For $r > 1$, $r^{-p} < 1$, so $r^p > 1 + \frac{2\sqrt{\tau^2 - 1}}{\sqrt{1 - \tau^2 s^2}}$ implies (1.6).) Under (1.6), $g(p \ln r) > 1 - c_t + c_t \tau = L^{p/q}$, and therefore
$$
D_p(r, \theta, t) = g(p \ln r)^{2/p} > \bigl(L^{p/q}\bigr)^{2/p} = L^{2/q} > g(q \ln r)^{2/q} = D_q(r, \theta, t).
$$
For arbitrary $m \ge 2$ and $k \in \{2, \dots, m\}$, form the block-diagonal matrices $A_m, B_m \in \mathbb{P}_m$ in (1.7). Because matrix powers, inverses, square roots, and hence $A^{-1}\# B$ and $A \diamond_t B$ act blockwise on compatible direct sums,
$$
M_u^{(m)} := (A_m^u \diamond_t B_m^u)^{1/u} = M_u^{(2)} \oplus \gamma_{\mathrm{hi}} I_{k-2} \oplus \gamma_{\mathrm{lo}} I_{m-k} \qquad (u \in \{p, q\}).
$$
By choice of $\gamma_{\mathrm{hi}}$ and $\gamma_{\mathrm{lo}}$, the $k$ largest eigenvalues of $M_u^{(m)}$ are $\gamma_{\mathrm{hi}}$ (with multiplicity $k - 2$) together with $\lambda_1(M_u^{(2)})$ and $\lambda_2(M_u^{(2)})$. Therefore
$$
\prod_{j=1}^k \lambda_j(M_p^{(m)}) = \gamma_{\mathrm{hi}}^{k-2} D_p(r, \theta, t) > \gamma_{\mathrm{hi}}^{k-2} D_q(r, \theta, t) = \prod_{j=1}^k \lambda_j(M_q^{(m)}).
$$

**(c)** Direct substitution into (1.4) at $t = 1/2$ ($c_t = 1/2$), $p = 1$, $q = 2$ (noting $D_1 = \det(W_1)$ and $D_2 = \sqrt{\det(W_2)}$, so $D_1^2 / D_2^2 = \det(W_1)^2 / \det(W_2)$):
- For $r = 4, s = 3/5$, $r - r^{-1} = 15/4$, $4 + (15/4)^2(9/25) = 4 + 81/16 = 145/16$, $D_1 = \bigl(\frac{1}{2} + \frac{17/4}{2\sqrt{145}/4}\bigr)^2 = \bigl(\frac{1}{2} + \frac{17}{2\sqrt{145}}\bigr)^2$, while $r^2 - r^{-2} = 255/16$, $4 + (255/16)^2(9/25) = 4 + 23409/256 = 24433/256$, $D_2 = \frac{1}{2} + \frac{257/16}{2\sqrt{24433}/16} = \frac{1}{2} + \frac{257}{2\sqrt{24433}}$. Exact rational interval arithmetic (certified in `verify.py`) directly certifies $D_1 > D_2$ (equivalently $D_1^2 > D_2^2$ since $D_1, D_2 > 0$), with squared ratio $D_1^2 / D_2^2 = \det(W_1)^2 / \det(W_2) \approx 1.2098$ and direct ratio $D_1 / D_2 = \sqrt{D_1^2 / D_2^2} \approx 1.0999$. Likewise, at $r = 3, s = 3/5, t = 1/2$, exact rational intervals certify $D_1 - D_2 > 1/50$ ($D_1 \approx 1.3242 > 1.2998 \approx D_2$).
- For $r = 13, s = 9/41$, $r - r^{-1} = 168/13$, so $4 + (168/13)^2(9/41)^2 = 4 + (1512/533)^2 = \frac{4\cdot 533^2 + 1512^2}{533^2} = \frac{1136356 + 2286144}{533^2} = \frac{3422500}{533^2} = \left(\frac{1850}{533}\right)^2$. Hence $F_1 = 1850/533 \in \mathbb{Q}$, $M_1 = (A^{1/2} B A^{1/2})^{1/2} = \frac{1}{F_1}(A^{1/2} B A^{1/2} + I) \in \mathbb{Q}^{2\times 2}$, $W_1 = A \diamond_{1/2} B \in \mathbb{Q}^{2\times 2}$, and $\sqrt{\det W_1} = \frac{1}{2} + \frac{170/13}{2 \cdot 1850/533} = \frac{1}{2} + \frac{170 \cdot 41}{3700} = \frac{1}{2} + \frac{697}{370} = \frac{882}{370} = \frac{441}{185}$. Thus $D_1 = \det(W_1) = (441/185)^2 = 194481/34225$ and $D_1^2 = \det(W_1)^2 = (441/185)^4 \approx 32.2909$, while $D_2^2 = \det(W_2) = \bigl(\frac{1}{2} + \frac{169 + 1/169}{2 F_2}\bigr)^2 \approx 7.6987$, yielding squared ratio $D_1^2 / D_2^2 = \det(W_1)^2 / \det(W_2) \approx 4.1943 > 4$ and direct ratio $D_1 / D_2 = \sqrt{D_1^2 / D_2^2} \approx 2.0480 > 2$ ($D_1 > 2 D_2$). Every rational entry of $W_1$ and the strict inequalities $D_1 > 2 D_2$ and $\det(W_1)^2 > 4\det(W_2)$ are machine-certified in `verify.py`. $\square$

---

## 2. Structural Diagnosis of Gan & Kim (2024) Section 5

Gan & Kim (`arXiv:2301.07934v4`, §5) assume the square Löwner inequality $(A^{-1} \# B)^2 \le A^{-2} \# B^2$ in **Theorem 5.3**, and assume the family of comparisons $(A^{-p} \# B^p)^{1/p} \le (A^{-q} \# B^q)^{1/q}$ ($0 < p \le q \le 1$, Eq. (5.15)) in **Theorem 5.6**—which at $(p, q) = (1/2, 1)$ gives the exact $r = 2$ square inequality $(A^{-1/2} \# B^{1/2})^2 \le A^{-1} \# B$ (on $A^{1/2}, B^{1/2}$) and collapses there. In **Remark 5.5** (`arXiv:2301.07934v4`, §5), Gan & Kim already note (citing Hiai 1994, Theorem 3.1) that the **equality** case $(A^{-1} \# B)^2 = A^{-2} \# B^2$ at $r = 2$ is equivalent to $AB = BA$, treating equality as a "special case" of the inequality hypothesis. Below we establish as an all-real-$r > 1$ generalization that the determinant identity forces $(A^{-1} \# B)^r \le A^{-r} \# B^r$ to collapse to **equality** and hence $AB = BA$ for every real $r > 1$ (using the established Araki–Lieb–Thirring trace-equality criterion of Hiai 1994, Theorem 2.1, whose complete corrected proof appears in **Hiai**, `arXiv:2402.16067v3`, Appendix A; we also give a self-contained elementary proof for $P, Q \in \mathbb{P}_m$ below), so Theorem 5.3 and Theorem 5.6 apply *only* to commuting pairs. We then diagnose the fixed-weight failure of Gan & Kim **Proposition 5.2** (which treats $q = 2$ on specified weight intervals) in Step 2 and in the fixed-weight inference from Lemma 5.1(i), and prove the exact repaired statements under the simultaneous-weight hypothesis (and at $t = 1/2$).

### Theorem 2 (Commuting Collapse of Theorems 5.3 & 5.6; Fixed-vs.-Simultaneous-Weight Analysis and Repair of Proposition 5.2 & Lemma 5.1(i))

**(a) Commuting Collapse.** *For every $m \ge 1$, $A, B \in \mathbb{P}_m$, and real $r > 1$, the following three conditions are equivalent:*
1. $(A^{-1} \# B)^r \le A^{-r} \# B^r$;
2. $(A^{-1} \# B)^r = A^{-r} \# B^r$;
3. $AB = BA$.

*Consequently, Theorems 5.3 and 5.6 of Gan & Kim (2024) apply **only** to commuting pairs $AB = BA$.*

**(b) Scalar Refutation of the Fixed-Weight Inference in Proposition 5.2 Step 2 & Lemma 5.1(i), and Exact Repair.**
1. *Fixed-weight failure in Proposition 5.2 Step 2:* Step 2 of Gan & Kim (`arXiv:2301.07934v4`, §5, Proposition 5.2) assumes $A^2 \diamond_t B^2 \le I$ at a fixed weight $t \in (0, \frac{1}{1 + \beta_B}]$ with $B > I$ (eigenvalues in $(1, \beta_B]$) and invokes Lemma 5.1(i) to conclude $A^2 \le B^{-2}$. This fixed-weight inference is false already for $m = 1$: taking $A = 1/2$, $B = 4$ (so $\beta_B = 4$), and $t = 1/10 \le \frac{1}{1 + 4} = 1/5$ gives
   $$
   A^2 \diamond_{1/10} B^2 = \Bigl(\tfrac{9}{10}\cdot\tfrac{1}{2} + \tfrac{1}{10}\cdot 4\Bigr)^2 = \Bigl(\tfrac{17}{20}\Bigr)^2 = \tfrac{289}{400} < 1, \qquad \text{yet } A^2 = \tfrac{1}{4} > \tfrac{1}{16} = B^{-2}.
   $$
2. *Exact characterization at a single fixed weight $t \in (0, 1)$:* Both the implication $A \diamond_t B \le I \implies A \le B^{-1}$ and the equivalence $A \natural_t B \le I \iff A \le B^{-1}$ invoked in the proof of Gan & Kim Lemma 5.1(i) hold for all $A, B \in \mathbb{P}_m$ **if and only if $t = 1/2$**. Indeed, for **every** $t \in (0, 1) \setminus \{1/2\}$, the $1 \times 1$ positive scalars $A = \frac{1}{4(1-t)^2}$ and $B = \frac{1}{4t^2}$ satisfy $A \diamond_t B = 1$ and $A \natural_t B < 1$ (and scaling both by $c = \frac{1 + 4t(1-t)}{2} \in (0, 1)$ gives strict inequality $A \diamond_t B = c < 1$), yet $A B = \frac{1}{16 t^2 (1-t)^2} > 1$ (and $c^2 AB > 1$), so $A > B^{-1}$. (Concretely at $t = 9/10$, $A = 2$, $B = 2/3$ also satisfies $(A \natural_{9/10} B)^{10} = 2 \cdot (2/3)^9 = 1024/19683 < 1$ while $A = 2 > 3/2 = B^{-1}$.)
3. *Repair under the simultaneous hypothesis over all weights $t \in (0, 1)$:*
   - *(Repaired Lemma 5.1)* If $A, B \in \mathbb{P}_m$ satisfy $A \diamond_t B \le I$ **simultaneously for all $t \in (0, 1)$**, then $A \le I$ and $B \le I$, and consequently both (i) $A \le B^{-1}$ (in fact $A \le I \le B^{-1}$) and (ii) $A \le I$ hold.
   - *(Repaired Proposition 5.2)* If $A, B \in \mathbb{P}_m$ satisfy $A^2 \diamond_t B^2 \le I$ **simultaneously for all $t \in (0, 1)$**, then $A \le I$, $B \le I$, and $(A \diamond_t B)^2 \le I$ for **every** $t \in [0, 1]$. (Note that under this simultaneous hypothesis, Step 2's case $B > I$ in Gan & Kim's original proof is vacuous, explaining why Proposition 5.2 Step 2 cannot be salvaged by switching Lemma 5.1 to its simultaneous-weight reading.)

*(Scope note: Theorem 2(b) refutes the fixed-weight proof of Gan & Kim Proposition 5.2, NOT its fixed-weight target inequality $\lambda_1(A \diamond_t B)^q \le \lambda_1(A^q \diamond_t B^q)$ for $q \ge 1$, which remains an open positive conjecture in general; see Section 6 and Corollary 4.1(ii).)*

**Proof.**
**(a)** Clearly (3) $\implies$ (2) $\implies$ (1): if $AB = BA$, $A$ and $B$ are simultaneously unitarily diagonalizable, so $(A^{-1}\# B)^r = A^{-r/2} B^{r/2} = A^{-r}\# B^r$.

To prove (1) $\implies$ (2), put $X := A^{-1} \in \mathbb{P}_m$, $Y := B \in \mathbb{P}_m$, and $G := X \# Y \in \mathbb{P}_m$. Since $\det(X \# Y) = (\det X \det Y)^{1/2}$,
$$
\det(G^r) = (\det X \det Y)^{r/2} = \det(X^r \# Y^r).
$$
From $0 < G^r \le X^r \# Y^r$, conjugating by $G^{-r/2}$ gives $I \le Z := G^{-r/2}(X^r \# Y^r) G^{-r/2}$ with $\det(Z) = 1$. Every eigenvalue $\mu_j$ of $Z$ satisfies $\mu_j \ge 1$ and $\prod_{j=1}^m \mu_j = 1$, which forces $\mu_j = 1$ for all $j$, hence $Z = I$ and $G^r = X^r \# Y^r$.

To prove (2) $\implies$ (3), note first that at $r = 2$, Gan & Kim (`arXiv:2301.07934v4`, §5, Remark 5.5) already record this equivalence via Hiai (1994, Theorem 3.1). For arbitrary real $r > 1$, recall that $M = X \# Y$ is the unique positive definite solution of the Riccati equation $M X^{-1} M = Y$. Applying this to both $G = X \# Y$ and $G^r = X^r \# Y^r$ yields $G X^{-1} G = Y$ and $G^r X^{-r} G^r = Y^r$, so
$$
(G X^{-1} G)^r = G^r X^{-r} G^r.
$$
Set $P := G^2 \in \mathbb{P}_m$ and $Q := X^{-1} = A \in \mathbb{P}_m$. Taking traces of the previous equality gives
$$
\operatorname{Tr}\!\bigl((P^{1/2} Q P^{1/2})^r\bigr) = \operatorname{Tr}(G^r X^{-r} G^r) = \operatorname{Tr}(P^r Q^r) = \operatorname{Tr}\!\bigl(P^{r/2} Q^r P^{r/2}\bigr). \tag{2.1}
$$
Since $r > 1$ and $P, Q \in \mathbb{P}_m$, equality in the Araki–Lieb–Thirring trace inequality (2.1) implies $PQ = QP$ by the established trace-equality criterion of **Hiai** (1994, Theorem 2.1; complete corrected proof in **Hiai**, `arXiv:2402.16067v3`, Appendix A). For completeness, we include a short self-contained proof for $P, Q \in \mathbb{P}_m$. Define $g: (0, \infty) \to (0, \infty)$ by
$$
g(s) := \operatorname{Tr}\!\bigl((P^{s/2} Q^s P^{s/2})^{r/s}\bigr).
$$
We establish two properties of $g$:
- *Monotonicity:* For any $0 < s_1 \le s_2$, put $\alpha := s_2 / s_1 \ge 1$ and $q_0 := r / s_2 > 0$. By the Araki–Lieb–Thirring inequality (**Araki**, *Lett. Math. Phys.* **19**:167–170, 1990, DOI `10.1007/BF01045887`),
  $$
  g(s_1) = \operatorname{Tr}\!\bigl((P^{s_1/2} Q^{s_1} P^{s_1/2})^{\alpha q_0}\bigr) \le \operatorname{Tr}\!\bigl(((P^{s_1/2})^\alpha (Q^{s_1})^\alpha (P^{s_1/2})^\alpha)^{q_0}\bigr) = \operatorname{Tr}\!\bigl((P^{s_2/2} Q^{s_2} P^{s_2/2})^{r/s_2}\bigr) = g(s_2).
  $$
  Thus $g$ is nondecreasing on $(0, \infty)$.
- *Real-analyticity:* Since $P, Q \in \mathbb{P}_m$, the matrix-valued map $z \mapsto H(z) := P^{z/2} Q^z P^{z/2} = \exp(\frac{z}{2}\log P)\exp(z\log Q)\exp(\frac{z}{2}\log P)$ is entire, and for every real $s > 0$, $H(s) \in \mathbb{P}_m$ has spectrum strictly inside $(0, \infty)$. By continuity of eigenvalues, every $s_0 > 0$ has a complex neighborhood $U_{s_0} \subset \{\Re z > 0\}$ on which the spectrum of $H(z)$ stays inside a compact subset of $\{\Re w > 0\}$. Using the Riesz–Dunford holomorphic functional calculus $H(z)^{r/z} = \frac{1}{2\pi i}\oint_\Gamma w^{r/z} (w I - H(z))^{-1}\,dw$, the map $z \mapsto \operatorname{Tr}(H(z)^{r/z})$ is holomorphic on $U_{s_0}$; hence $g$ is real-analytic on $(0, \infty)$.

By (2.1), $g(1) = g(r)$ with $1 < r$. Because $g$ is nondecreasing on $[1, r]$, $g$ is constant on the non-degenerate interval $[1, r]$. By the identity theorem for real-analytic functions on the connected open set $(0, \infty)$, $g$ is constant on all of $(0, \infty)$. In particular, $g(r) = g(r/2)$:
$$
\operatorname{Tr}(P^r Q^r) = \operatorname{Tr}\!\bigl((P^{r/4} Q^{r/2} P^{r/4})^2\bigr) = \operatorname{Tr}(P^{r/2} Q^{r/2} P^{r/2} Q^{r/2}).
$$
Setting $U := P^{r/2} \in \mathbb{P}_m$ and $V := Q^{r/2} \in \mathbb{P}_m$, the commutator $[U, V] := UV - VU$ is skew-Hermitian ($[U, V]^* = -[U, V]$), so
$$
0 = \operatorname{Tr}(U^2 V^2) - \operatorname{Tr}(U V U V) = \frac{1}{2}\operatorname{Tr}\!\bigl((UV - VU)(VU - UV)\bigr) = \frac{1}{2}\operatorname{Tr}\!\bigl([U, V]^* [U, V]\bigr) = \frac{1}{2}\|[U, V]\|_F^2.
$$
Therefore $UV = VU$. Since $P = U^{2/r}$ and $Q = V^{2/r}$ are polynomials in $U$ and $V$ respectively (via Lagrange interpolation on their finite spectra), $PQ = QP$. Similarly $G = P^{1/2}$ commutes with $A = Q$, and hence $B = G A G = A G^2$ commutes with $A$.

**(b)**
1. *Scalar counterexample to Proposition 5.2 Step 2 at fixed $t$:* For $A = 1/2, B = 4, t = 1/10$, in $m = 1$ we have $A \diamond_t B = ((1-t)\sqrt{A} + t\sqrt{B})^2$, so $A^2 \diamond_{1/10} B^2 = (\frac{9}{10}\cdot\frac{1}{2} + \frac{1}{10}\cdot 4)^2 = \frac{289}{400} < 1$, $t = \frac{1}{10} \le \frac{1}{1 + 4}$, $B = 4 > 1$, while $A^2 = \frac{1}{4} > \frac{1}{16} = B^{-2}$.
2. *Exact $t = 1/2$ characterization at fixed weight:*
   - *Sufficiency at $t = 1/2$:* Suppose $A \diamond_{1/2} B \le I$ with $G := A^{-1}\# B \in \mathbb{P}_m$. By (0.2), $\frac{1}{4}(I + G) A (I + G) \le I$, so conjugating by $(I + G)^{-1}$ gives $A \le 4(I + G)^{-2}$. For every scalar $\mu > 0$, $(1 + \mu)^2 \ge 4\mu$, i.e., $4(1 + \mu)^{-2} \le \mu^{-1}$; by functional calculus on $G \in \mathbb{P}_m$, $4(I + G)^{-2} \le G^{-1} = A \# B^{-1}$. Hence $A \le A \# B^{-1} = A^{1/2}(A^{-1/2} B^{-1} A^{-1/2})^{1/2} A^{1/2}$. Conjugating by $A^{-1/2}$ gives $I \le (A^{-1/2} B^{-1} A^{-1/2})^{1/2}$; since squaring preserves the lower bound $X \ge I$ on $\mathbb{P}_m$, we obtain $I \le A^{-1/2} B^{-1} A^{-1/2}$, i.e., $A \le B^{-1}$. (Similarly, $A \natural_{1/2} B = G^{1/2} A G^{1/2} \le I \iff A \le G^{-1} = A \# B^{-1} \iff A \le B^{-1}$.)
   - *Necessity ($t \ne 1/2$):* For any $t \in (0, 1) \setminus \{1/2\}$, $4t(1-t) = 1 - (1 - 2t)^2 \in (0, 1)$. Setting $x := \frac{1}{2(1-t)} > 0$, $y := \frac{1}{2t} > 0$ (with $x \ne y$), and $1 \times 1$ scalars $A := x^2$, $B := y^2$, we have $A \diamond_t B = ((1-t)x + ty)^2 = (\frac{1}{2} + \frac{1}{2})^2 = 1$ and, by strict weighted AM–GM, $A \natural_t B = (x^{1-t} y^t)^2 < ((1-t)x + ty)^2 = 1$, yet $AB = (xy)^2 = (4t(1-t))^{-2} > 1$, so $A > B^{-1}$. Scaling $A, B$ by $c := \frac{1 + 4t(1-t)}{2} \in (4t(1-t), 1)$ yields strict inequality $(cA) \diamond_t (cB) = c < 1$ while $(cA)(cB) = \bigl(\frac{c}{4t(1-t)}\bigr)^2 > 1$, so $cA > (cB)^{-1}$. Likewise, $A = 2, B = 2/3, t = 9/10$ gives $(A \natural_{9/10} B)^{10} = 2 \cdot (2/3)^9 = 1024/19683 < 1$ while $A = 2 > 3/2 = B^{-1}$.
3. *Proof of the simultaneous-weight repairs:*
   - Suppose $A \diamond_t B \le I$ holds **simultaneously for all $t \in (0, 1)$**. From (0.2), $t \mapsto A \diamond_t B = (1-t)^2 A + t^2 B + t(1-t)[A(A^{-1}\# B) + (A^{-1}\# B)A]$ is continuous on $[0, 1]$ with $A \diamond_0 B = A$ and $A \diamond_1 B = B$. For every vector $v \in \mathbb{C}^m$, $v^*(A \diamond_t B)v \le v^* v$ for all $t \in (0, 1)$; letting $t \searrow 0^+$ yields $v^* A v \le v^* v$ (so $A \le I$, proving Lemma 5.1(ii)), and letting $t \nearrow 1^-$ yields $v^* B v \le v^* v$ (so $B \le I$). By operator inversion monotonicity on $\mathbb{P}_m$, $B \le I \implies I \le B^{-1}$, whence $A \le I \le B^{-1}$ (proving Lemma 5.1(i); alternatively, evaluating at $t = 1/2$ and applying Step (2) above directly gives $A \le B^{-1}$).
   - Now suppose $A^2 \diamond_t B^2 \le I$ holds **simultaneously for all $t \in (0, 1)$**. By the preceding paragraph applied to $(A^2, B^2)$, $A^2 \le I$ and $B^2 \le I$. By operator monotonicity of the square root map $u \mapsto u^{1/2}$ on $\mathbb{P}_m$ (Löwner–Heinz theorem), $A \le I$ and $B \le I$. By the arithmetic–Wasserstein inequality $A \diamond_t B \le (1-t) A + t B$ (Bhatia–Jain–Lim 2019), we have $A \diamond_t B \le (1-t)I + tI = I$ for every $t \in [0, 1]$. Since $0 < X \le I \implies X^2 \le I$ on $\mathbb{P}_m$ (by the spectral theorem on $X$), we conclude $(A \diamond_t B)^2 \le I$ for every $t \in [0, 1]$. $\square$

---

## 3. Exact Second-Order Multivariable Lie–Trotter Expansion and Local-vs-Global Dichotomy

Why did Conjecture 5.7 appear plausible near $p = 0$? We derive the exact second-order Lie–Trotter expansion for the multivariable Bures–Wasserstein barycenter, extending the first-order Lie–Trotter limit $\lim_{p \to 0^+} M_p = \exp(\sum_i \omega_i \log A_i)$ of Hwang & Kim (2019).

### Theorem 3 (Exact Second-Order Multivariable Lie–Trotter Expansion)
*Let $n \ge 2$, $m \ge 1$, $H_1, \dots, H_n \in \mathbb{H}_m$, and $\omega \in \Delta_n$ ($\omega_i > 0$, $\sum_{i=1}^n \omega_i = 1$). Set $\bar{H} := \sum_{i=1}^n \omega_i H_i$ and $\operatorname{Var}_\omega(H) := \sum_{i=1}^n \omega_i (H_i - \bar{H})^2 \succeq 0$. Then $W(p) := \Omega(\omega; e^{p H_1}, \dots, e^{p H_n})$ is real-analytic in a neighborhood of $p = 0$, with Taylor expansion*
$$
W(p) = I + p\bar{H} + p^2\left(\frac{1}{2}\bar{H}^2 + \frac{1}{4}\operatorname{Var}_\omega(H)\right) + O(p^3), \tag{3.1}
$$
*and consequently*
$$
\frac{1}{p}\log W(p) = \bar{H} + \frac{p}{4}\operatorname{Var}_\omega(H) + O(p^2) \qquad (p \to 0). \tag{3.2}
$$
*In particular, for $A_i = e^{H_i} \in \mathbb{P}_m$,*
$$
\left.\frac{d}{dp}\right|_{p = 0^+} \log\det\!\bigl(\Omega(\omega; A_1^p, \dots, A_n^p)^{1/p}\bigr) = \frac{1}{4}\sum_{i=1}^n \omega_i \|\log A_i - \bar{H}\|_F^2 \ge 0, \tag{3.3}
$$
*with strict inequality unless $A_1 = \dots = A_n$.*

### Corollary 3.1 (Local-vs-Global Monotonicity Dichotomy)
*For fixed $(A_1, \dots, A_n, \omega)$ with $H_i = \log A_i$, whenever $\operatorname{Var}_\omega(H) = \sum_{i=1}^n \omega_i (H_i - \bar{H})^2$ is strictly positive definite (equivalently, $\bigcap_{i=1}^n \ker(H_i - \bar{H}) = \{0\}$), there exists $p_0 = p_0(A_1, \dots, A_n, \omega) > 0$ such that for all $0 < p < q < p_0$:*
$$
\frac{1}{p}\log W(p) < \frac{1}{q}\log W(q) \qquad (\text{strict Löwner order}),
$$
*and hence by Weyl's monotonicity theorem every eigenvalue is strictly increasing:*
$$
\lambda_j(M_p) < \lambda_j(M_q) \qquad \forall j \in \{1, \dots, m\}.
$$
*In particular, both strict weak log-majorization $M_p \prec_{w\log} M_q$ and strict additive weak submajorization $M_p \prec_w M_q$ hold on $(0, p_0)$, even when global $\prec_{w\log}$ fails for every pair $0 < p < q$ on suitable $(A, B)$ (Theorem 1) and global $\prec_w$ fails for every $p > 1$ (Theorem 5).*

**Proof of Theorem 3 and Corollary 3.1.** Define $\Phi: \mathbb{R} \times \mathbb{P}_m \to \mathbb{H}_m$ by
$$
\Phi(p, X) := X - \sum_{i=1}^n \omega_i \bigl(X^{1/2} e^{p H_i} X^{1/2}\bigr)^{1/2}.
$$
Since the principal square root is real-analytic on $\mathbb{P}_m$ (via Riesz–Dunford functional calculus), $\Phi$ is real-analytic on $\mathbb{R} \times \mathbb{P}_m$, with $\Phi(0, I) = I - \sum_i \omega_i I = 0$. At $p = 0$, $\Phi(0, X) = X - X^{1/2}$, so its Fréchet derivative with respect to $X$ at $(0, I)$ is
$$
D_X \Phi(0, I)(V) = V - \frac{1}{2} V = \frac{1}{2} V \qquad (V \in \mathbb{H}_m),
$$
which is a linear isomorphism on $\mathbb{H}_m$. By the Analytic Implicit Function Theorem and uniqueness of the fixed point (0.1) in $\mathbb{P}_m$, $p \mapsto W(p)$ is real-analytic in a neighborhood of $p = 0$ with $W(0) = I$.

Write $W(p) = I + p W_1 + p^2 W_2 + O(p^3)$ with $W_1, W_2 \in \mathbb{H}_m$. Observe that for any real-analytic curve $Z(p) = I + p U + p^2 V + O(p^3)$ in $\mathbb{P}_m$ (with $U, V \in \mathbb{H}_m$ not necessarily commuting), its principal square root satisfies
$$
Z(p)^{1/2} = I + \frac{p}{2} U + p^2\left(\frac{1}{2} V - \frac{1}{8} U^2\right) + O(p^3),
$$
because squaring the right-hand side yields $I + p U + p^2\bigl(\frac{1}{4}U^2 + V - \frac{1}{4}U^2\bigr) + O(p^3) = Z(p) + O(p^3)$ without requiring $U$ and $V$ to commute.

Applying this first to $W(p)$ gives $W(p)^{1/2} = I + \frac{p}{2} W_1 + p^2(\frac{1}{2} W_2 - \frac{1}{8} W_1^2) + O(p^3)$. Multiplying with $e^{p H_i} = I + p H_i + \frac{p^2}{2} H_i^2 + O(p^3)$ yields
$$
Z_i(p) := W(p)^{1/2} e^{p H_i} W(p)^{1/2} = I + p(W_1 + H_i) + p^2\left(W_2 + \frac{1}{2}(W_1 H_i + H_i W_1) + \frac{1}{2} H_i^2\right) + O(p^3),
$$
where the $W_1^2$ terms cancel via $-\frac{1}{8} - \frac{1}{8} + \frac{1}{4} = 0$. Taking the square root of $Z_i(p)$ via the same formula gives
$$
\bigl(Z_i(p)\bigr)^{1/2} = I + \frac{p}{2}(W_1 + H_i) + p^2\left(\frac{1}{2} W_2 - \frac{1}{8} W_1^2 + \frac{1}{8}(W_1 H_i + H_i W_1) + \frac{1}{8} H_i^2\right) + O(p^3).
$$
Summing over $i$ with weights $\omega_i$ and equating coefficients of $p$ and $p^2$ in (0.1):
- Order $p$: $W_1 = \frac{1}{2}(W_1 + \bar{H}) \implies W_1 = \bar{H}$.
- Order $p^2$: $W_2 = \frac{1}{2} W_2 - \frac{1}{8}\bar{H}^2 + \frac{1}{4}\bar{H}^2 + \frac{1}{8}\sum_{i=1}^n \omega_i H_i^2$, so
  $$
  W_2 = \frac{1}{4}\bar{H}^2 + \frac{1}{4}\sum_{i=1}^n \omega_i H_i^2 = \frac{1}{2}\bar{H}^2 + \frac{1}{4}\sum_{i=1}^n \omega_i (H_i - \bar{H})^2,
  $$
  using the non-commutative variance identity $\sum_i \omega_i (H_i - \bar{H})^2 = \sum_i \omega_i H_i^2 - \bar{H}^2$. This proves (3.1).

Substituting (3.1) into $\log W(p) = (W(p) - I) - \frac{1}{2}(W(p) - I)^2 + O(p^3) = p W_1 + p^2(W_2 - \frac{1}{2} W_1^2) + O(p^3)$ yields (3.2). Taking traces gives $\frac{1}{p}\log\det W(p) = \operatorname{Tr}(\bar{H}) + \frac{p}{4}\sum_i \omega_i \|H_i - \bar{H}\|_F^2 + O(p^2)$, proving (3.3).

For Corollary 3.1, differentiate the real-analytic curve $G(p) := \frac{1}{p}\log W(p)$ (extended analytically to $G(0) = \bar{H}$): $G'(p) = \frac{1}{4}\operatorname{Var}_\omega(H) + O(p)$. If $\operatorname{Var}_\omega(H) \succ 0$, continuity implies $G'(u) \succ 0$ for all $u \in [0, p_0)$ for some $p_0 > 0$. For $0 < p < q < p_0$, $G(q) - G(p) = \int_p^q G'(u)\,du \succ 0$. By Weyl's monotonicity theorem, $\lambda_j(G(p)) < \lambda_j(G(q))$ for all $j = 1, \dots, m$, and applying the strictly increasing scalar exponential gives $\lambda_j(M_p) < \lambda_j(M_q)$ for all $j = 1, \dots, m$. $\square$

*(Note: we do NOT claim $M_p < M_q$ in Löwner order, because $\exp$ is not operator monotone; Weyl's theorem cleanly gives strict entrywise eigenvalue monotonicity without operator monotonicity of $\exp$.)*

---

## 4. Universal Multivariable Bures–Wasserstein Trace Power Inequality

Although weak log-majorization fails globally, the **trace power** inequality holds universally for any number $n \ge 2$ of matrices, any dimension $m \ge 1$, any positive weights $\omega \in \Delta_n$, and any exponent $q \ge 1$, with a sharp characterization of equality.

### Theorem 4 (Universal Multivariable Bures–Wasserstein Trace Power Inequality)
*Let $n \ge 2$, $m \ge 1$, $A_1, \dots, A_n \in \mathbb{P}_m$, and $\omega \in \Delta_n$ ($\omega_i > 0$, $\sum_{i=1}^n \omega_i = 1$). Then for every real $q \ge 1$,*
$$
\operatorname{Tr}\!\bigl(\Omega(\omega; A_1, \dots, A_n)^q\bigr) \le \operatorname{Tr}\!\bigl(\Omega(\omega; A_1^q, \dots, A_n^q)\bigr). \tag{4.1}
$$
*Moreover, for $q > 1$, equality holds in (4.1) **if and only if** $A_1 = \dots = A_n$.*

**Proof.** The case $q = 1$ is trivial equality. Assume $q > 1$. Put $W := \Omega(\omega; A_1, \dots, A_n) \in \mathbb{P}_m$, $W_q := \Omega(\omega; A_1^q, \dots, A_n^q) \in \mathbb{P}_m$, and $Y_i := (W^{1/2} A_i W^{1/2})^{1/2} \in \mathbb{P}_m$.

1. *Fixed-point trace pairing:* Multiply (0.1), $W = \sum_{i=1}^n \omega_i Y_i$, by $W^{q-1}$ and take traces:
   $$
   \operatorname{Tr}(W^q) = \sum_{i=1}^n \omega_i \operatorname{Tr}(W^{q-1} Y_i).
   $$
2. *Schatten Hölder inequality* (conjugate exponents $q/(q-1)$ and $q$): For each $i \in \{1, \dots, n\}$,
   $$
   \operatorname{Tr}(W^{q-1} Y_i) \le \|W^{q-1}\|_{q/(q-1)} \|Y_i\|_q = (\operatorname{Tr} W^q)^{1 - 1/q}\, (\operatorname{Tr} Y_i^q)^{1/q}, \tag{4.2}
   $$
   with equality if and only if $(W^{q-1})^{q/(q-1)}$ is a positive scalar multiple of $Y_i^q$, i.e., $Y_i = c_i W$ for some $c_i > 0$.
3. *Araki–Lieb–Thirring inequality* (Araki, 1990): Since $q > 1$,
   $$
   \operatorname{Tr}(Y_i^q) = \operatorname{Tr}\!\bigl((W^{1/2} A_i W^{1/2})^{q/2}\bigr) \le \operatorname{Tr}\!\bigl((W^{q/2} A_i^q W^{q/2})^{1/2}\bigr). \tag{4.3}
   $$
4. *Jensen's inequality:* Combining Steps 1–3 and dividing by $(\operatorname{Tr} W^q)^{1 - 1/q} > 0$ gives
   $$
   (\operatorname{Tr} W^q)^{1/q} \le \sum_{i=1}^n \omega_i \Bigl(\operatorname{Tr}\bigl((W^{q/2} A_i^q W^{q/2})^{1/2}\bigr)\Bigr)^{1/q}.
   $$
   Raising both sides to the power $q > 1$ and applying Jensen's inequality to the strictly convex function $u \mapsto u^q$ on $(0, \infty)$ yields
   $$
   \operatorname{Tr}(W^q) \le \sum_{i=1}^n \omega_i \operatorname{Tr}\!\bigl((W^{q/2} A_i^q W^{q/2})^{1/2}\bigr). \tag{4.4}
   $$
5. *Variational optimality of $W_q$:* Let $F_q(X) := \sum_{i=1}^n \omega_i \bigl[\operatorname{Tr}(X) + \operatorname{Tr}(A_i^q) - 2\operatorname{Tr}((X^{1/2} A_i^q X^{1/2})^{1/2})\bigr]$ for $X \in \mathbb{P}_m$. Since $W_q$ minimizes $F_q$ on $\mathbb{P}_m$ and satisfies $\sum_i \omega_i \operatorname{Tr}((W_q^{1/2} A_i^q W_q^{1/2})^{1/2}) = \operatorname{Tr}(W_q)$, we have $F_q(W_q) = \sum_{i=1}^n \omega_i \operatorname{Tr}(A_i^q) - \operatorname{Tr}(W_q)$. Evaluating $F_q(W_q) \le F_q(W^q)$ and cancelling $\sum_i \omega_i \operatorname{Tr}(A_i^q)$ yields
   $$
   -\operatorname{Tr}(W_q) \le \operatorname{Tr}(W^q) - 2\sum_{i=1}^n \omega_i \operatorname{Tr}\!\bigl((W^{q/2} A_i^q W^{q/2})^{1/2}\bigr),
   $$
   which rearranges via (4.4) to
   $$
   \operatorname{Tr}(W_q) \ge 2\sum_{i=1}^n \omega_i \operatorname{Tr}\!\bigl((W^{q/2} A_i^q W^{q/2})^{1/2}\bigr) - \operatorname{Tr}(W^q) \ge \operatorname{Tr}(W^q). \tag{4.5}
   $$

*Equality condition ($q > 1$):* If $A_1 = \dots = A_n = A$, then $W = A$ and $W_q = A^q$, giving equality. Conversely, if $\operatorname{Tr}(W^q) = \operatorname{Tr}(W_q)$, then equality must hold in (4.2), (4.3), and (4.4) for every $i = 1, \dots, n$ (as all $\omega_i > 0$). Equality in (4.2) yields $Y_i = c_i W$ ($c_i > 0$) for each $i$. Strict convexity of $u \mapsto u^q$ in (4.4) forces $\operatorname{Tr}((W^{q/2} A_i^q W^{q/2})^{1/2})$ to be independent of $i$; combined with equality in (4.3), $\operatorname{Tr}(Y_i^q) = c_i^q \operatorname{Tr}(W^q)$ is independent of $i$, so $c_1 = \dots = c_n = c$. Substituting $Y_i = c W$ into $W = \sum_{i=1}^n \omega_i Y_i$ forces $c = 1$, hence $(W^{1/2} A_i W^{1/2})^{1/2} = W$, squaring to $W^{1/2} A_i W^{1/2} = W^2$, so $A_i = W$ for all $i = 1, \dots, n$. $\square$

### Corollary 4.1 (Multivariable Endpoint Schatten-$r$ Dominance and $2 \times 2$ Spectral Consequence)
*(i) For every $n \ge 2$, $m \ge 1$, $A_1, \dots, A_n \in \mathbb{P}_m$, $\omega \in \Delta_n$ ($\omega_i > 0$), $r \in (0, \infty)$, and $p \in (0, r]$,*
$$
\left\|\exp\!\left(\sum_{i=1}^n \omega_i \log A_i\right)\right\|_r \le \bigl\|\Omega(\omega; A_1^p, \dots, A_n^p)^{1/p}\bigr\|_r \le \bigl\|\Omega(\omega; A_1^r, \dots, A_n^r)^{1/r}\bigr\|_r. \tag{4.6}
$$
*(In fact, the left-hand lower bound holds for every $p > 0$ via the multivariable weak log-majorization $\exp(\sum_{i=1}^n \omega_i \log A_i) \prec_{w\log} \Omega(\omega; A_1^p, \dots, A_n^p)^{1/p}$.)*

*(ii) For $m = 2$, $n \ge 2$, and $q \ge 1$, whenever $\det(W_1)^q \ge \det(W_q)$ (in particular, whenever a $2 \times 2$ determinant reversal $\det(W_1)^q > \det(W_q)$ occurs at $(1, q)$), both spectral-radius monotonicity $\lambda_1(W_1)^q \le \lambda_1(W_q)$ and full additive weak submajorization $W_1^q \prec_w W_q$ hold.*

**Proof.**
*(i)* For the upper bound, applying Theorem 4 to $(A_1^p, \dots, A_n^p)$ with exponent $q = r/p \ge 1$ yields $\|M_p\|_r^r = \operatorname{Tr}(W_p^{r/p}) \le \operatorname{Tr}(W_r) = \|M_r\|_r^r$, so $\|M_p\|_r \le \|M_r\|_r$. For the lower bound (valid for every $n \ge 2$ and every $p > 0$), **Bhatia, Jain, and Lim** (*Linear Algebra Appl.* **576**:108–123, 2019, `arXiv:1803.03357`, Theorem 1) prove that the log-Euclidean mean $L(\omega; X_1, \dots, X_n) := \exp(\sum_{i=1}^n \omega_i \log X_i)$ satisfies $L(\omega; X_1, \dots, X_n) \prec_{w\log} \Omega(\omega; X_1, \dots, X_n)$. Applying this directly to $X_i := A_i^p$ gives
$$
\left[\exp\!\left(\sum_{i=1}^n \omega_i \log A_i\right)\right]^p = \exp\!\left(\sum_{i=1}^n \omega_i \log(A_i^p)\right) = L(\omega; A_1^p, \dots, A_n^p) \prec_{w\log} \Omega(\omega; A_1^p, \dots, A_n^p) = W_p.
$$
Since $u \mapsto u^{1/p}$ is strictly increasing on $(0, \infty)$, taking $1/p$-th powers of eigenvalues preserves weak log-majorization:
$$
\exp\!\left(\sum_{i=1}^n \omega_i \log A_i\right) \prec_{w\log} W_p^{1/p} = M_p.
$$
Finally, weak log-majorization $X \prec_{w\log} Y$ is equivalent to $\log\lambda(X) \prec_w \log\lambda(Y)$, and because $u \mapsto e^{ru}$ is increasing and convex on $\mathbb{R}$ for every $r \in (0, \infty)$, this implies $\lambda(X)^r \prec_w \lambda(Y)^r$, hence $\operatorname{Tr}(X^r) \le \operatorname{Tr}(Y^r)$ and $\|X\|_r \le \|Y\|_r$. Thus $\|\exp(\sum_{i=1}^n \omega_i \log A_i)\|_r \le \|M_p\|_r$, completing (4.6) for every $n \ge 2$.

*(ii)* Let $\alpha_1 \ge \alpha_2 > 0$ be the eigenvalues of $W_1$ and $\beta_1 \ge \beta_2 > 0$ be the eigenvalues of $W_q$. By Theorem 4, $\beta_1 + \beta_2 \ge \alpha_1^q + \alpha_2^q$. By hypothesis, $\beta_1 \beta_2 \le \alpha_1^q \alpha_2^q$. Evaluating the characteristic polynomial $P_{W_q}(\lambda) = (\lambda - \beta_1)(\lambda - \beta_2)$ at $\lambda = \alpha_1^q$ gives
$$
(\alpha_1^q - \beta_1)(\alpha_1^q - \beta_2) = \alpha_1^{2q} - (\beta_1 + \beta_2)\alpha_1^q + \beta_1\beta_2 \le \alpha_1^{2q} - (\alpha_1^q + \alpha_2^q)\alpha_1^q + \alpha_1^q \alpha_2^q = 0.
$$
Hence $\beta_2 \le \alpha_1^q \le \beta_1$. Together with $\alpha_1^q + \alpha_2^q \le \beta_1 + \beta_2$, this proves both $\lambda_1(W_1)^q \le \lambda_1(W_q)$ and $W_1^q \prec_w W_q$. $\square$

---

## 5. Sharp Endpoint-Dominance Threshold $p_{\mathrm{crit}}(r) = r$ for Schatten-$r$ Norms and Refutation of Additive Weak Submajorization

Corollary 4.1(i) proves universal endpoint dominance $\|M_p\|_r \le \|M_r\|_r$ across $(0, r]$. We now prove that $r$ is the **sharp threshold for endpoint dominance** (and the upper boundary for Schatten-$r$ monotonicity): immediately above $p = r$, monotonicity fails at **every** $p_0 > r$ (while intermediate monotonicity for $0 < p < q < r$ remains open; see Section 6).

### Lemma 5.1 (Exact Non-Nested Eigenvalues of the Anti-Aligned $t = 1/2$ Wasserstein Mean)
*For $R > 1$ and $s = \sin\theta \in (0, 1)$, let $A = \operatorname{diag}(R, R^{-1})$ and $B = R_\theta \operatorname{diag}(R^{-1}, R) R_\theta^\top$, and set $S := R + R^{-1}$, $D := R - R^{-1}$, $Q := \sqrt{4 + D^2 s^2}$, and $y := \frac{D s}{Q} \in (0, 1)$. Then the two eigenvalues of $W := A \diamond_{1/2} B$ are*
$$
\lambda_1(W) = \frac{S + Q}{4}(1 + y), \qquad \lambda_2(W) = \frac{S + Q}{4}(1 - y), \tag{5.1}
$$
*with exact eigenvalue ratio $\frac{\lambda_1(W)}{\lambda_2(W)} = \frac{1 + y}{1 - y}$.*

**Proof.** By Lemma 1.1 at $t = 1/2$, $\operatorname{Tr}(W) = \frac{S + Q}{2}$ and $\sqrt{\det W} = \frac{1}{2} + \frac{S}{2 Q} = \frac{S + Q}{2 Q}$. The discriminant of $\lambda^2 - \operatorname{Tr}(W)\lambda + \det(W) = 0$ factors exactly as
$$
\Delta = \frac{(S + Q)^2}{4} - 4 \cdot \frac{(S + Q)^2}{4 Q^2} = \frac{(S + Q)^2 (Q^2 - 4)}{4 Q^2} = \left(\frac{(S + Q) D s}{2 Q}\right)^2 = \left(\frac{(S + Q) y}{2}\right)^2,
$$
since $Q^2 - 4 = D^2 s^2$. Thus $\lambda_{1,2}(W) = \frac{1}{2}\bigl(\frac{S + Q}{2} \pm \frac{(S + Q) y}{2}\bigr) = \frac{S + Q}{4}(1 \pm y)$, and $\frac{\lambda_1(W)}{\lambda_2(W)} = \frac{1 + y}{1 - y}$. $\square$

### Theorem 5 (Sharp Endpoint-Dominance Threshold $p_{\mathrm{crit}}(r) = r$ and Refutation of $\prec_w$ for $p > 1$)
*(a) For **every** $r \in (0, \infty)$, **every** integer $m \ge 2$, and **every** real $p_0 > r$, there exist $A, B \in \mathbb{P}_m$ such that*
$$
\left.\frac{d}{dp}\right|_{p = p_0} \bigl\|(A^p \diamond_{1/2} B^p)^{1/p}\bigr\|_r < 0. \tag{5.2}
$$
*In particular, for every $p_0 > r$ there exists $q > p_0$ (arbitrarily close to $p_0$) with $\|(A^{p_0} \diamond_{1/2} B^{p_0})^{1/p_0}\|_r > \|(A^q \diamond_{1/2} B^q)^{1/q}\|_r$.*

*(b) **Refutation of additive weak submajorization for every $p_0 > 1$.** Setting $r = 1$ in (a), for every $m \ge 2$ and every $p_0 > 1$, there exist $A, B \in \mathbb{P}_m$ and $q > p_0$ such that $\operatorname{Tr}(M_{p_0}) > \operatorname{Tr}(M_q)$; hence $(A^{p_0} \diamond_{1/2} B^{p_0})^{1/p_0} \not\prec_w (A^q \diamond_{1/2} B^q)^{1/q}$.*

*(c) **Exact Rational Witnesses (Pythagorean rotation $\sin\theta = 200/10001$, $\cos\theta = 9999/10001$, $t = 1/2$).***
1. *Trace ($r = 1$, $p = 2 < q = 4$):* $r_{\mathrm{mat}} = 9$ gives $\operatorname{Tr}(M_2) \approx 8.6181 > 8.2695 \approx \operatorname{Tr}(M_4)$ (+4.22% gap); $r_{\mathrm{mat}} = 8$ gives $\operatorname{Tr}(M_2) \approx 7.8203 > 7.5072 \approx \operatorname{Tr}(M_4)$ (+4.17% gap).
2. *Frobenius norm ($r = 2$, $p = 4 < q = 8$):* By exact power rescaling $A \leftarrow A^{1/2}, B \leftarrow B^{1/2}$, $r_{\mathrm{mat}} = 3$ gives $\|M_4\|_2^2 = \operatorname{Tr}(M_2^{\text{orig}}) > \operatorname{Tr}(M_4^{\text{orig}}) = \|M_8\|_2^2$.

**Proof.**
**(a)** First prove $m = 2$. Fix any $u > 0$ (for concreteness, $u = 3/2$, giving $Q = \sqrt{4 + u^2} = 5/2$, $y = u/Q = 3/5$, and $\rho := \frac{1 + y}{1 - y} = 4$). For any $s \in (0, u/2)$, define $D := u/s > 2$, $R := \frac{D + \sqrt{D^2 + 4}}{2} > 2$ (so $R - R^{-1} = D$), $x := \ln R > \ln 2 > 0$, and $r_{\mathrm{mat}} := e^{x / p_0} > 1$. Let $A := A(r_{\mathrm{mat}})$ and $B := B(r_{\mathrm{mat}}, \theta)$ with $\sin\theta = s$.

For $p > 0$, set $X(p) := p \ln r_{\mathrm{mat}}$ (so $X(p_0) = x$) and view $\lambda_1, \lambda_2$ in Lemma 5.1 as functions of $X = \ln R$: $S(X) = 2\cosh X$, $D(X) = 2\sinh X$, $S' = D$, $D' = S$, $Q(X) = \sqrt{4 + D(X)^2 s^2}$, $Q' = \frac{D S s^2}{Q}$, $y(X) = \frac{D s}{Q}$. Since $Q^2 - D^2 s^2 = 4$,
$$
y'(X) = \frac{S s Q - D s \cdot \frac{D S s^2}{Q}}{Q^2} = \frac{S s (Q^2 - D^2 s^2)}{Q^3} = \frac{4 S s}{Q^3}.
$$
Using $(Q + D s)(Q - D s) = 4$, we obtain the exact logarithmic derivatives:
$$
\frac{d}{dX}\ln(1 + y) = \frac{y'}{1 + y} = \frac{4 S s}{Q^2(Q + D s)} = \frac{S s(Q - D s)}{Q^2} = \frac{S}{D}\,y(1 - y),
$$
$$
\frac{d}{dX}\ln(1 - y) = \frac{-y'}{1 - y} = \frac{-4 S s}{Q^2(Q - D s)} = \frac{-S s(Q + D s)}{Q^2} = -\frac{S}{D}\,y(1 + y),
$$
and
$$
\frac{d}{dX}\ln(S + Q) = \frac{D + \frac{D S s^2}{Q}}{S + Q} = \frac{D(Q + S s^2)}{Q(S + Q)}.
$$
Therefore, writing $\ell_j(X) := \ln \lambda_j(X)$ ($j = 1, 2$),
$$
\ell_1'(X) = \frac{D(Q + S s^2)}{Q(S + Q)} + \frac{S}{D}\,y(1 - y), \qquad \ell_2'(X) = \frac{D(Q + S s^2)}{Q(S + Q)} - \frac{S}{D}\,y(1 + y). \tag{5.3}
$$
We now bound all error terms at $X = x$ quantitatively as $s \searrow 0^+$ (with $u = D s$, $Q$, $y$, $\rho$ held constant and $R > u/s \to \infty$, $x = \ln R \to \infty$):
1. Since $S - D = 2 R^{-1}$ and $R > 2$,
   $$
   0 < \frac{S}{D} - 1 = \frac{2}{R^2 - 1} < \frac{3}{R^2}.
   $$
2. Using $Q^2 = 4 + D^2 s^2 = 4 + u^2$ and $D S s^2 = D(D + 2 R^{-1}) s^2 = u^2 + 2 u s R^{-1}$,
   $$
   \frac{D(Q + S s^2)}{Q(S + Q)} - 1 = \frac{-Q(S - D) + D S s^2 - Q^2}{Q(S + Q)} = \frac{-2 Q R^{-1} - 4 + 2 u s R^{-1}}{Q(S + Q)}.
   $$
   Since $u s < Q$ and $S + Q > R$, the numerator lies in $(-(4 + 2 Q R^{-1}), 0) \subset (-(4 + Q), 0)$, hence
   $$
   -\frac{4 + Q}{Q R} < \frac{D(Q + S s^2)}{Q(S + Q)} - 1 < 0.
   $$
3. Since $\frac{S + Q}{R} = 1 + \frac{Q}{R} + \frac{1}{R^2}$ and $0 < \ln(1 + v) < v$ for $v > 0$,
   $$
   0 < \ln \lambda_j(x) - \left(x + \ln\frac{1 \pm y}{4}\right) = \ln\!\left(\frac{S + Q}{R}\right) < \frac{Q + 1}{R} \qquad (j = 1, 2).
   $$

Now define $f_j(X) := \frac{\ell_j(X)}{X}$, so $\ln\bigl(\lambda_j(X(p))^{1/p}\bigr) = (\ln r_{\mathrm{mat}})\, f_j(X(p))$, and
$$
\frac{d}{dp}\bigl(\|M_p\|_r^r\bigr)\Big|_{p = p_0} = r (\ln r_{\mathrm{mat}})^2 \Bigl(\lambda_1(x)^{r/p_0} f_1'(x) + \lambda_2(x)^{r/p_0} f_2'(x)\Bigr). \tag{5.4}
$$
Computing $x^2 f_j'(x) = x \ell_j'(x) - \ell_j(x)$ from (5.3) and bounds (1)–(3) yields
$$
x f_1'(x) = (y - y^2) + \frac{1}{x}\ln\!\left(\frac{4}{1 + y}\right) + \varepsilon_1(x), \qquad x f_2'(x) = -(y + y^2) + \frac{1}{x}\ln\!\left(\frac{4}{1 - y}\right) + \varepsilon_2(x),
$$
where $|\varepsilon_j(x)| \le \frac{4 + Q}{Q R} + \frac{3}{R^2} + \frac{Q + 1}{x R} \to 0$ exponentially in $x$ as $s \searrow 0^+$. Since $y - y^2 > 0$, we have $f_1'(x) > 0$ for all sufficiently small $s > 0$, and
$$
\lim_{s \searrow 0^+} \frac{f_2'(x)}{f_1'(x)} = -\frac{y + y^2}{y - y^2} = -\frac{1 + y}{1 - y} = -\rho.
$$
By Lemma 5.1, $\bigl(\lambda_1(x)/\lambda_2(x)\bigr)^{r/p_0} = \rho^{r/p_0}$ **identically** (zero error term). Dividing (5.4) by the strictly positive quantity $r (\ln r_{\mathrm{mat}})^2 \lambda_2(x)^{r/p_0} f_1'(x)$ therefore gives
$$
\lim_{s \searrow 0^+} \frac{\left.\frac{d}{dp}\right|_{p = p_0} \|M_p\|_r^r}{r (\ln r_{\mathrm{mat}})^2 \lambda_2(x)^{r/p_0} f_1'(x)} = \rho^{r/p_0} - \rho < 0,
$$
because $\rho > 1$ and $r/p_0 < 1$. Hence for all sufficiently small $s > 0$, $\left.\frac{d}{dp}\right|_{p = p_0}\|M_p\|_r^r < 0$, which implies (5.2) since $u \mapsto u^{1/r}$ is strictly increasing.

To lift to any $m \ge 2$, take $A_m := A \oplus I_{m-2}$ and $B_m := B \oplus I_{m-2}$. By block-diagonal equivariance, $M_p^{(m)} = M_p^{(2)} \oplus I_{m-2}$, so $\|M_p^{(m)}\|_r^r = \|M_p^{(2)}\|_r^r + (m - 2)$, whose $p$-derivative equals $\frac{d}{dp}\|M_p^{(2)}\|_r^r < 0$ at $p = p_0$.

**(b)** Setting $r = 1$ in (a) gives $\left.\frac{d}{dp}\right|_{p = p_0} \operatorname{Tr}(M_p) < 0$, so $\operatorname{Tr}(M_{p_0}) > \operatorname{Tr}(M_q)$ for $q > p_0$ sufficiently close to $p_0$, violating the $k = m$ sum condition of $M_{p_0} \prec_w M_q$.

**(c)** Note that $200^2 + 9999^2 = 40000 + 99980001 = 100020001 = 10001^2$, so $R_\theta \in \mathrm{SO}(2) \cap \mathbb{Q}^{2\times 2}$ is exact rational. Exact separating rational $n$-th-root intervals in `verify.py` certify $\operatorname{Tr}(M_2) > \operatorname{Tr}(M_4)$ for both $r_{\mathrm{mat}} = 9$ and $r_{\mathrm{mat}} = 8$. Finally, for any $r > 0$ and any $A, B \in \mathbb{P}_m$, setting $\tilde{A} := A^{1/r}$, $\tilde{B} := B^{1/r}$, $\tilde{p} := r p$, $\tilde{q} := r q$ satisfies the exact scaling identity
$$
\bigl\|(\tilde{A}^{\tilde{u}} \diamond_t \tilde{B}^{\tilde{u}})^{1/\tilde{u}}\bigr\|_r^r = \operatorname{Tr}\!\bigl((A^u \diamond_t B^u)^{r/(ru)}\bigr) = \operatorname{Tr}\!\bigl((A^u \diamond_t B^u)^{1/u}\bigr) \qquad (u \in \{p, q\}).
$$
Applying this at $r = 2$ to the $r_{\mathrm{mat}} = 9$ witness yields $\tilde{r}_{\mathrm{mat}} = 3 \in \mathbb{Z}$, $\tilde{p} = 4$, $\tilde{q} = 8$, and $\|M_4\|_2^2 > \|M_8\|_2^2$. $\square$

---

## 6. Explicit Scope Caveats and Remaining Open Questions

To preserve strict mathematical precision, we separate what is resolved above from two natural positive questions that remain open:

1. **Base-scale spectral-radius monotonicity and weak submajorization ($q \ge 1$):** For general $m \ge 3$ (and for $m = 2$ when $\det(W_1)^q < \det(W_q)$), it remains open whether $\lambda_1(\Omega(\omega; A_1, \dots, A_n))^q \le \lambda_1(\Omega(\omega; A_1^q, \dots, A_n^q))$ and full additive weak submajorization $\Omega(\omega; A_1, \dots, A_n)^q \prec_w \Omega(\omega; A_1^q, \dots, A_n^q)$ hold universally for all $q \ge 1$. Theorem 2(b) shows only that Gan & Kim's proof of Proposition 5.2 is invalid, not that the target inequality fails; Theorem 4 establishes the trace ($k = m$) inequality universally, and Corollary 4.1(ii) establishes both $\lambda_1$ monotonicity and $W_1^q \prec_w W_q$ in $m = 2$ whenever $\det(W_1)^q \ge \det(W_q)$. Note also that Theorem 5(b) does not contradict $W_1^q \prec_w W_q$, because for $p > 1$, taking $1/p$-th powers is concave and does not preserve $\prec_w$.
2. **Intermediate Schatten-$r$ monotonicity ($0 < p < q < r$):** Corollary 4.1(i) proves universal endpoint dominance $\|M_p\|_r \le \|M_r\|_r$ for all $p \in (0, r]$. Separately, for every $p > r$, distinct positive scalar multiples of the identity $A = a_1 I_m, B = a_2 I_m$ ($0 < a_1 < a_2$) yield $M_u = ((1 - t) a_1^{u/2} + t a_2^{u/2})^{2/u} I_m$—a strictly increasing weighted power mean of order $u/2$—hence $\|M_p\|_r > \|M_r\|_r$, proving that $p_{\mathrm{crit}}(r) = r$ is the sharp threshold for **endpoint dominance** $\|M_p\|_r \le \|M_r\|_r$. Independently, Theorem 5 proves that for every $p_0 > r$ there exist non-commuting $A, B \in \mathbb{P}_m$ with strictly negative derivative $\frac{d}{dp}\|M_p\|_r|_{p = p_0} < 0$ (refuting monotonicity across nearby exponents above $r$). Whether $p \mapsto \|M_p\|_r$ is monotonically nondecreasing across every intermediate pair $0 < p < q < r$ (not merely bounded by the endpoint $p = r$) remains open for general $A_1, \dots, A_n \in \mathbb{P}_m$.

---

## 7. Machine-Checked Verification Scope (`verify.py`)

The companion script `verify.py` is a pure-stdlib exact rational and interval verifier (zero floating-point or complex arithmetic, zero `assert` statements, zero integer true-division, fail-closed negative controls, and a self-AST hygiene audit) that certifies concrete witnesses and identities across all five theorems:
- **Section 1 (Theorem 1 & Lemma 1.1):** Certifies Lemma 1.1 on exact rational $2 \times 2$ SPD matrices (unit-determinant and asymmetric), certifies the explicit small-integer witnesses ($r = 3$ with $D_1 - D_2 > 1/50$; $r = 4$ with $D_1 > D_2$ and squared ratio $D_1^2/D_2^2 \approx 1.2098$) and the zero-square-root $W_1$ witness ($r = 13$ with $D_1 > 2 D_2$ and $D_1^2/D_2^2 > 4$), and checks parameter sweeps across weights $t$, exponent pairs $(p, q)$, and lifted block-diagonal dimensions $(m, k)$.
- **Section 2 (Theorem 2):** Certifies the Frobenius commutator identity on $2 \times 2$ and $3 \times 3$ non-commuting SPD pairs, indefiniteness of $G_2 - G^2$, the $t = 1/2$ positive implication $A \diamond_{1/2} B \le I \implies A \le B^{-1}$ on a non-commuting $2 \times 2$ SPD pair, and the exact scalar counterexamples to fixed-weight Proposition 5.2 Step 2 and Lemma 5.1(i) across $t \in (0, 1) \setminus \{1/2\}$.
- **Section 3 (Theorem 3):** Certifies the exact $O(p^2)$ multivariable Lie–Trotter fixed-point expansion and non-commutative variance positivity on three pairwise non-commuting $3 \times 3$ rational symmetric matrices with non-uniform weights.
- **Section 4 (Theorem 4 & Corollary 4.1):** Checks **finite $2 \times 2$, $q = 2$ examples**—including step-by-step Hölder/ALT/Jensen/variational verification on non-commuting unit-det and asymmetric pairs, independent LHS-vs.-RHS barycenter evaluation for the equality case $A_1 = A_2$, strict inequality for commuting distinct pairs $A_1 \ne A_2$, and Corollary 4.1(ii) on the $2 \times 2$ determinant-reversal witnesses. All universal conclusions of Theorem 4 and Corollary 4.1 across arbitrary matrix dimensions $m \ge 1$, numbers of inputs $n \ge 2$, weights $\omega \in \Delta_n$, and real exponents $q \ge 1$ / $r > 0$ rely on the written mathematical proofs in Section 4.
- **Section 5 (Theorem 5 & Lemma 5.1):** Certifies Lemma 5.1, the exact algebraic derivative bounds, and separating-interval witnesses for trace ($r = 1$: $p = 2$ vs. $q = 4$, including lifted dimensions $m = 3, 4, 5$) and Frobenius norm ($r = 2$: $p = 4$ vs. $q = 8$).
