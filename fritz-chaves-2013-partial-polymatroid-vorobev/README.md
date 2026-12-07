# Exact Characterization of Polymatroid-Non-Contextual Marginal Scenarios (Fritz & Chaves 2013, Open Problem 1 & Open Problem 3 on PolyNC)

Self-contained mathematical proof and standalone pure-Python exact integer/rational/$\mathbb{F}_2$ verifier resolving **Open Problem 1** and both thresholds of **Open Problem 3** within the polymatroid-non-contextual class from:

- **T. Fritz & R. Chaves**, *"Entropic Inequalities and Marginal Problems"*, *IEEE Transactions on Information Theory* **59**(2):803–817, 2013 (DOI: `10.1109/TIT.2012.2222863`; `arXiv:1112.4788v2`, Section 8, p. 23).

## Main Results (`proof.pdf`)

1. **Theorem 1 (Complete Global Characterization — Resolution of Open Problem 1):**
   For any finite ground set $V$ and marginal scenario $\mathcal{M} \subseteq 2^V$ with maximal facets $\mathcal{F} = \max(\mathcal{M})$, every partial polymatroid on $\mathcal{M}$ is non-contextual ($P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V)$) **if and only if**:
   - **(C1) Vorob'ev / $\alpha$-acyclicity:** $\mathcal{M}$ is conformal with chordal 1-skeleton (equivalently, $\mathcal{F}$ admits a join tree with the Running Intersection Property); **and**
   - **(C2) Strict facet-overlap bound:** every pair of distinct facets $F, F' \in \mathcal{F}$ satisfies $|F \cap F'| \le 2$, and whenever $|F \cap F'| = 2$, both facets are triangles ($|F| = |F'| = 3$).
   - **Necessity:** Unified four-mode obstruction covering non-conformal minimal non-faces ($k \ge 3$), induced cycles ($m \ge 4$), join-tree separators $|S_e| \ge 3$ (lifting Csirmaz 2020 Thm. 10, eq. (3)), and join-tree separators $|S_e| = 2$ incident to a facet of size $\ge 4$ (lifting Matúš 2007 Remark 6 / Csirmaz 2020 Thms. 16–17), each with an explicit integer partial polymatroid and zero-slack Shannon dual certificate cancelling all unobserved subsets.
   - **Sufficiency:** Join-tree bridge decomposition combining an exact closed-form monotonization gluing operator across $|C| \le 1$ separators (Lemma A) with an explicit 8-ray $\mathbb{F}_2$-linear decomposition, inductive $\mathbb{F}_2$-subspace pushout across size-2 triangle separators, and Minkowski–Weyl rational-cone lifting from $\mathbb{Q}$ to $\mathbb{R}$ (Lemma B).

2. **Theorem 2 (Sharp Separation Threshold & Exhaustive $n \le 5$ Classification):**
   The polymatroid-non-contextual class coincides with Vorob'ev's class for all $n \le 4$ and separates strictly for all $n \ge 5$ (answering Fritz & Chaves's *"Is the answer the same as in [Vorob]?"* negatively). Exhaustive canonical classification of all $208$ unlabeled full-support marginal scenarios for $n = 1..5$ yields exact counts `(total / Vorob'ev / PolyNC / AlmostEntropic)`: `n=1: 1/1/1/1`, `n=2: 2/2/2/2`, `n=3: 5/4/4/4`, `n=4: 20/10/10/9`, `n=5: 180/27/25/22`, identifying the exact two separating Vorob'ev complexes at $n = 5$: $\mathcal{M}_{2\text{-sep}} = \overline{\{123, 1245\}}^{\subseteq}$ and $\mathcal{M}_{3\text{-sep}} = \overline{\{1234, 1235\}}^{\subseteq}$.

3. **Theorem 3 (Both Exact Entropic Thresholds Within PolyNC — Open Problem 3 on (C1)+(C2)):**
   Within the polymatroid-non-contextual class (C1)+(C2):
   - **(1) Almost-entropic / Shannon-type threshold:** $\pi_{\mathcal{M}}(\Gamma_V) = \pi_{\mathcal{M}}(\overline{\Gamma}_V^*)$ iff $\max_{F \in \mathcal{F}} |F| \le 3$; when $\max |F| \le 3$, every integer partial polymatroid admits an exact scale-1 uniform $\mathbb{F}_2$-linear entropic realization, whereas any facet of size $\ge 4$ admits a non-contextual Vámos-ray $v_4$ witness violating the Zhang–Yeung (1998, Thm. 3, eq. (21)) inequality ($2 > 1$).
   - **(2) Literal exact real-entropic threshold:** $P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V^*)$ iff $\max_{F \in \mathcal{F}} |F| \le 2$ (forests), proved via non-realizability of $\frac{1}{2} U_{2,3}$ on any facet of size $\ge 3$ and an explicit active sub-forest slab decomposition on forests.
   - Outside PolyNC (where partial polymatroids can be contextual), the general classification of all marginal scenarios (including complete graphs $K_n$ and other non-acyclic complexes) is outside the scope of this work.

## Verification

```bash
./verify.sh
```

`verify.py` uses only the Python 3 standard library (`fractions`, `itertools`, `collections`) with **zero `float`/`complex` literals or calls**, **zero `assert` statements** (safe under `python3 -I -O`), and **zero `/` true divisions**, running **54,856 exact checks** across 6 suites in under 1 second.

## Contents

- `proof.pdf` — Full self-contained proofs, honest scope caveats, and prior-art attributions.
- `verify.py` — Standalone exact integer/rational/$\mathbb{F}_2$ machine verifier.
- `prior-art.json` — Structured 5-angle prior-art audit record.
- `verify.sh` — Reproducible entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
