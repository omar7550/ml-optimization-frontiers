# Sharp Phase Diagram for Multi-Factor Bourin–Audenaert Norm Inequalities

Exact proofs and pure-stdlib zero-float rational verification suite studying the multi-factor ($m \ge 3$) regime of **Question 3** of Jean-Christophe Bourin (*"Matrix subadditivity inequalities and block-matrices"*, *Internat. J. Math.* **20**(6), 679–691, 2009; DOI [`10.1142/S0129167X09005509`](https://doi.org/10.1142/S0129167X09005509); `arXiv:0805.1954`) and the commuting-tuple framework of Koenraad M. R. Audenaert (*"A norm inequality for pairs of commuting positive semidefinite matrices"*, *Electron. J. Linear Algebra* **30**, 80–84, 2015; DOI [`10.13001/1081-3810.2829`](https://doi.org/10.13001/1081-3810.2829); `arXiv:1411.6234`, published Theorem 3.1 & Eqs. (3.1)–(3.3)).

## Summary of Results

For $L = \sum_{k=1}^K \prod_{i=1}^m A_{k,i}$ vs. $R = \prod_{i=1}^m (\sum_{k=1}^K A_{k,i})$ with pairwise commuting PSD $m$-tuples $\{A_{k,i}\}_{i=1}^m \subset M_d(\mathbb{C})_+$:

1. **Theorem 1 ($d = 2$ Complete Affirmative Resolution of Multi-Factor Bourin Question 3):** For all $m \ge 1$, all $A, B \in M_2(\mathbb{C})_+$, all co-monotone non-negative functions $f_i, g_i$ (in particular all $p_i, q_i \ge 0$), and every unitarily invariant norm on $M_2(\mathbb{C})$, $\|\prod f_i(A) + \prod g_i(B)\| \le \|\prod (f_i(A) + g_i(B))\|$ (via Ky Fan dominance and the $2 \times 2$ simultaneous entrywise reduction of Johnson–Hillar 2002 Fact 1.6).
2. **Theorem 2 (Universal Trace-Norm Bound at $(m, K) = (3, 2)$ in All $d \ge 1$):** $\|A_1 A_2 A_3 + B_1 B_2 B_3\|_1 \le \operatorname{Tr}(R) \le \|R\|_1$ holds for all $d \ge 1$ and all commuting PSD triples, yielding $\|L\|_p \le d^{1-1/p}\|R\|_p$ for all $p \in [1, \infty]$.
3. **Theorem 3 (Explicit Rational $M_3(\mathbb{Q})_+$ Witnesses for the Johnson–Hillar $d \ge 3, m = 4$ Obstruction):** Explicit nested projections $P_1 \le P_2, Q_1 \le Q_2 \in M_3(\mathbb{Q})_+$ with $\operatorname{Tr}(P_1 Q_1 P_2 Q_2) = -31/1782 < 0$ and rational PSD/PD matrices with $\operatorname{Tr}(A^8 B^8 A B) = -1706839/2141061120 < 0$ illustrating the qualitative negative-trace obstruction of Johnson–Hillar (*SIMAX* 2002, Theorem 1.10).
4. **Theorem 4 (Sharp Schatten-$p$ Failure Threshold at $p = 1$ for $(m, K) = (3, 2)$):** $\|L\|_p \le \|R\|_p$ fails for every $p \in (1, \infty]$ in every $d \ge 2$ via a closed-form rational family achieving $\|L\|_2/\|R\|_2 \to 2/\sqrt{3}$ and $\|L\|_\infty/\|R\|_\infty \to \sqrt{2}$.
5. **Theorem 5 (Unbounded Collapse of Every Unitarily Invariant Norm at $(3, 3)$ and $(4, 2)$):** Explicit rational families achieve $\|L\|/\|R\| \to +\infty$ simultaneously for every unitarily invariant norm (including $\|\cdot\|_1$) whenever ($m \ge 3, K \ge 3$) or ($m \ge 4, K \ge 2$).
6. **Theorem 6 (Complete $(m, K)$ Non-Vanishing Dichotomy):** $L \neq 0 \implies R \neq 0$ holds universally if and only if $m \le 3$ (any $K$) or $(m, K) = (4, 2)$, with exact zero-product witnesses ($L \neq 0, R = \mathbf{0}$) at $(4, 3)$ and $(5, 2)$.
7. **Theorem 7 (Strict PD, Identical Positive Polynomial, and All-$m \ge 3$ Signed Integer-Power Counterexamples):** Explicit squared-Lagrange polynomials strictly positive on $\mathbb{R}$ refute multi-factor Audenaert Eq. (3.2) on strictly PD matrices, and signed integer powers on $A = \operatorname{diag}(64, 2)$, $B = \frac{1}{4}\begin{pmatrix} 65 & 63 \\ 63 & 65 \end{pmatrix}$ prove strict necessity of $p_i, q_i \ge 0$ in Bourin Question 3 for all $m \ge 3$ and every $d \ge 2$.

Non-negative-power Bourin Question 3 ($p_i, q_i \ge 0$) for $m \ge 3$ in dimension $d \ge 3$ beyond the $m = 3$ trace norm remains open.

## Verification

Requires only Python 3 standard library (`fractions.Fraction`, zero floats, zero `assert` statements, `-O`-safe).

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, historical credits, and open frontier.
- `verify.py` — Pure-stdlib zero-float `-O`-safe verifier checking finite exact rational instances + negative controls.
- `prior-art.json` — Structured 5-angle prior-art audit and bibliography record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
