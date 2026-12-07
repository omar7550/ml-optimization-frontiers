# Refutation of Nikiforov Conjecture 4.42, Even-Exponent & Complete-Multipartite Resolution of Conjecture 4.48, and Exact Equality Classification

Self-contained mathematical proof and pure-Python-3 exact-rational / interval verification package addressing **Conjecture 4.42** (complex $r$-partite matrices) and **Conjecture 4.48** ($r$-partite graphs) of V. Nikiforov (*Linear Algebra Appl.* **506**:82–138, 2016; `arXiv:1510.02850v2`), with explicit attribution to overlapping boundary slices and tools of G. Arizmendi & O. Arizmendi (*Discrete Appl. Math.* **330**, 2023, Prop. 4.7), I. Lazarević (*Hacettepe J. Math. Stat.* **51**(3), 2022, Thm. 3.1), V. Božin & I. Lazarević (*Appl. Anal. Discrete Math.* **19**(2), 2025), and Y. Liu & Q. Tang (`arXiv:2605.22730`, Lemma 3.1).

## Main Results

1. **Theorem 1 ($r = 2$ Complex Resolution, Equality Correction, & Rank-$2$ Existence Dichotomy):** Extends the bipartite Schatten-$p$ bound ($p > 2$) to all complex $2$-partite matrices with exact rank-$1$ unimodular equality characterization (refuting Conjecture 4.42's equality clause for every $n \ge 4$ via a Hadamard subblock), and proves that a rank-$2$ zero-diagonal unimodular $r \times r$ matrix exists **if and only if** $r \in \{2, 3, 4\}$ (uniquely $K_2, S_3, M_4$ up to $D_1(\cdot)D_2$).
2. **Theorem 2 ($r = 3$ Refutation of Conjecture 4.42, Exact Global Max on $(2, 4]$, & Full $n = 3$ Phase Diagram):** Refutes Conjecture 4.42 for every $n \ge 3$ and $p \in (2, 4)$ via real skew-symmetric $S_3(a,b,c)$ and complex Hermitian $H_3(a,b,c) = i S_3(a,b,c)$, proves $2^{1/p}\sqrt{t_3(n)}$ is the exact global maximum over all complex $3$-partite matrices on $(2, 4]$, and establishes the complete all-$p > 2$ three-phase law at $n = r = 3$.
3. **Theorem 3 (Higher-$r$ Refutations for $r = 4$ and $r = 5$):** Refutes Conjecture 4.42 for $r = 4$ across all $n \ge 4$ on $p \in (2, 5/2]$ (and all $n = 4k$ up to $p_4^* \approx 2.73628$) via the rank-$2$ Eisenstein skew-symmetric $M_4$, for complex Hermitian $r = 4$ matrices on $p \in (2, p_{4,\mathrm{Herm}}^*)$ ($p_{4,\mathrm{Herm}}^* \approx 2.26665$) via $H_4$, and for $r = 5$ ($n = 5k$) on $p \in (2, p_5^*)$ ($p_5^* \approx 2.00445$) via the $12$th-root skew-symmetric $A_5$.
4. **Theorem 4 (All-Even-Integer Proof, Corrected Equality Classification, & Complete-Multipartite Schur-Concavity on $(2, 4]$):** Proves Conjecture 4.48 and Conjecture 4.42's inequality for all even integers $p = 2m \ge 4$ and all $n \ge r \ge 2$ via a $C_{2m}$-path decomposition, gives the complete exact equality classification at all even $p \ge 4$ (including the single-edge sign-flip refutation at $r = 3, p = 4, n \ge 4$), and proves strict Schur-concavity of $\|K_{n_1, \dots, n_r}\|_p^p$ on all real $p \in (2, 4]$ via the affine-in-$t^2$ Coulson determinant reduction and exact nonnegative polynomial decompositions $(Q_1), (Q_2)$.

## Verification

Requires only Python 3 standard library (zero external dependencies, zero float/complex literals, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and explicit scope boundaries.
- `verify.py` — Standalone exact-rational / interval verifier (`700` exact checks across Sections 0–4).
- `prior-art.json` — Five-angle prior-art survey and exact primary-source attributions.
- `verify.sh` — One-command verification wrapper (`python3 -I -O -W error verify.py`).
- `LICENSE` — MIT License.
