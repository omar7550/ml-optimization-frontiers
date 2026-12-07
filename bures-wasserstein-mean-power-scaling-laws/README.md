# Resolution of the Gan–Kim Weak Log-Majorization Conjecture and Sharp Power-Scaling Laws for the Bures–Wasserstein Matrix Mean

This repository contains the complete analytical proof ([`proof.pdf`](proof.pdf)), prior-art record ([`prior-art.json`](prior-art.json)), and zero-dependency exact-rational / interval companion verifier ([`verify.py`](verify.py)) for power-scaling laws of the **Bures–Wasserstein matrix mean** (anchored to Bhatia, Jain, & Lim, *Expos. Math.* **37**(2):165–191, 2019 and *Linear Algebra Appl.* **576**:108–123, 2019, `arXiv:1803.03357`; and Gan & Kim, *J. Math. Anal. Appl.* **530**(2):127711, 2024, §5 Conjecture 5.7).

## Main Results

1. **Extension of the Conjecture 5.7 Refutation to Arbitrary Exponent Ratios (Theorem 1 & Lemma 1.1):** Crediting the public October/November 2026 refutation at $(p = 1/2, q = 1)$ (which via power rescaling and block lifting already covers the ratio-2 slice $q = 2p$ for all $2 \le k \le m$), extends the refutation of Gan & Kim Conjecture 5.7 to **arbitrary exponent ratios** $0 < p < q$ ($q/p \in (1, \infty)$) across every dimension $m \ge 2$, every leading index $k \in \{2, \dots, m\}$, and every weight $t \in (0, 1)$, via closed-form $2 \times 2$ invariants and exact rational witnesses (including a zero-square-root $W_1 \in \mathbb{Q}^{2\times 2}$ witness with $D_1 > 2 D_2$ and $D_1^2/D_2^2 > 4$).
2. **Commuting Collapse & Fixed-vs.-Simultaneous-Weight Analysis of Gan & Kim §5 (Theorem 2):** Proves as an all-real-$r > 1$ generalization (building on Gan & Kim Remark 5.5 and Hiai's trace-equality criterion) that $(A^{-1} \# B)^r \le A^{-r} \# B^r \iff AB = BA$, implying Gan & Kim Theorems 5.3 and 5.6 (Eq. (5.15), collapsing already at $(p, q) = (1/2, 1)$) apply only to commuting pairs; diagnoses the fixed-weight scalar failure in Proposition 5.2 Step 2 / Lemma 5.1(i) for all $t \in (0, 1) \setminus \{1/2\}$ and proves the repaired statements at $t = 1/2$ and under the simultaneous all-$t$ hypothesis.
3. **Exact Second-Order Multivariable Lie–Trotter Expansion (Theorem 3 & Corollary 3.1):** Proves $\frac{1}{p}\log\Omega(\omega; e^{p H_1}, \dots, e^{p H_n}) = \bar{H} + \frac{p}{4}\sum_i \omega_i(H_i - \bar{H})^2 + O(p^2)$ as $p \to 0^+$, establishing strict individual eigenvalue monotonicity near $p = 0^+$ whenever $\operatorname{Var}_\omega(H) > 0$.
4. **Universal Multivariable Trace-Power Inequality & Endpoint Dominance (Theorem 4 & Corollary 4.1):** Proves $\operatorname{Tr}(\Omega(\omega; A_1, \dots, A_n)^q) \le \operatorname{Tr}(\Omega(\omega; A_1^q, \dots, A_n^q))$ for all $n \ge 2, m \ge 1, q \ge 1$ with equality for $q > 1$ iff $A_1 = \dots = A_n$, yielding (via Bhatia–Jain–Lim `arXiv:1803.03357` Theorem 1) the full multivariable Schatten-$r$ endpoint-dominance chain $\|\exp(\sum_i \omega_i \log A_i)\|_r \le \|M_p\|_r \le \|M_r\|_r$ on $(0, r]$ plus a $2 \times 2$ spectral/submajorization corollary whenever $\det(W_1)^q \ge \det(W_q)$.
5. **Sharp Endpoint-Dominance Threshold $p_{\mathrm{crit}}(r) = r$ & Non-Monotonicity Above $r$ (Theorem 5):** Proves endpoint sharpness $\|M_p\|_r > \|M_r\|_r$ for every $p > r$ via distinct positive scalar multiples of the identity (strictly increasing weighted power mean of order $p/2$), constructs non-commuting $2 \times 2$ pairs with strictly negative Schatten-$r$ derivative at every $p_0 > r$, and refutes even additive weak submajorization $M_p \prec_w M_q$ for all $p_0 > 1$.

## Reproduction

Requires Python 3.10+ (standard library only, exact `fractions.Fraction` & rational interval arithmetic, zero floating-point operations, zero `assert` statements):

```bash
./verify.sh
```

Expected output: `ALL 7 SECTIONS PASSED` with exit code `0`.

## License

MIT — see [`LICENSE`](LICENSE).
