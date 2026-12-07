# Complete Characterization of Log-Supermajorization, Generalized Minkowski Inequalities, and Derived Anti-Norm Inequalities for Kubo–Ando Operator Means

Exact self-contained proof and pure-Python exact rational verifier resolving the three linked open problems in J.-C. Bourin and F. Hiai, *"Jensen and Minkowski inequalities for operator means and anti-norms"*, *Linear Algebra and its Applications* **456** (2014), 22–53 (DOI `10.1016/j.laa.2014.05.030`, `arXiv:1106.2213v3`).

## Main Results

- **Theorem 1 (Complete Characterization of Conjecture (1.7) [journal Eq. (1.9)] & Remark 3.8):** A nonzero Kubo–Ando operator connection $\sigma$ satisfies
  $$A^\downarrow \sigma B^\uparrow \;\prec_{w(\log)}\; A \sigma B \;\prec_{w(\log)}\; A^\downarrow \sigma B^\downarrow \qquad \forall n \ge 1,\; \forall A, B \in \mathbb{M}_n^+$$
  **if and only if** its representing function $h$ is geometrically convex on $(0, \infty)$ (proved via the Two-Flag Adapted Basis Lemma and 4-Layer Max-Flow Min-Cut Subspace Selection Lemma, with adjoint inversion yielding the dual weak log-majorization chain for $\sigma^*$).
- **Theorem 2 (Exact Characterization of Remark 3.4(i)–(ii)):** Exact necessary and sufficient characterization of the $k$-tail and $k$-head generalized Minkowski inequalities across all $n, k$ and $A, B \in \mathbb{M}_n^+$.
- **Theorem 3 (Complete Resolution of Section 4, p. 23 — Generalization of Theorem 4.7 & Corollary 4.8):** Extends Bourin & Hiai's Theorem 4.7 from geodesic means to **every** Kubo–Ando operator mean with geometrically convex representing function (including all non-geodesic operator $p$-means $\sigma_p$, $p \in [0, 1]$), **every** doubly concave function $f : \Omega \to [0, \infty)$ (monotone or unimodal), and **every** derived symmetric anti-norm $\|\cdot\|_!$:
  $$\|f(A \sigma B)\|_! \;\ge\; \|f(A^\downarrow \sigma B^\downarrow)\|_! \;\ge\; \|f(A)\|_! \,\sigma\, \|f(B)\|_!,$$
  with a matching converse via the normalized negative Schatten anti-norms $\|\cdot\|_{-r, 2} \to \det^{1/2}$ as $r \downarrow 0$.
- **Theorem 4 (Sharp Phase Boundary & Non-Geodesic Witnesses):** Proves the exact phase transition $\theta_* = \frac{1}{2}$ for $\sigma_\theta = \theta \nabla + (1 - \theta)!$ (non-geodesic on $[\frac{1}{2}, 1)$), explicit rational commuting and non-commuting negative controls for $\theta < \frac{1}{2}$, and Pell-equation exact rational non-commuting $3 \times 3$ witnesses for $\sigma_{2/3}$.
- **Prior-art relation:** Explicitly attributes Hiai & Lim (*Adv. Math.* 365:107038, 2020, `arXiv:1901.03858v1`, Eq. (7.14)/Appendix B.1 for Proposition 1.6 and Lemma 7.8 citing Bourin–Hiai Corollary 3.2 for full-determinant Minkowski bounds), Tomamichel (`arXiv:2608.08850`, Aug. 2026, aligned half for operator power means), and Zhou (`arXiv:2609.05854`, Sep. 2026, Corollary 24 eq. (86) implying Corollary 1.1).

## Files

- `proof.pdf` — Complete self-contained proofs and attributed prior-art boundaries.
- `verify.py` — Pure Python 3 standard-library exact rational/integer verifier (`fractions.Fraction` and `int` only, zero floats, zero tolerance slack, fail-closed interval endpoint ordering, zero `assert` statements).
- `prior-art.json` — Structured prior-art ledger and scope breakdown.
- `verify.sh` — Reproducibility entry point (`python3 -I -O verify.py`).

## Verification

```bash
./verify.sh
```

Requires only Python 3 (standard library only, no third-party packages).
