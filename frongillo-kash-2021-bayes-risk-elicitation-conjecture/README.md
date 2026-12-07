# Resolution of Frongillo & Kash's (*Biometrika* 2021) Bayes-Risk Elicitation Conjecture

Exact self-contained proof and pure-Python exact rational verifier resolving the Section 6 conjecture (*Tighter characterization for Bayes risks*, p. 18 of `arXiv:1506.07212v3`) of R. M. Frongillo and I. A. Kash, *"Elicitation complexity of statistical properties"*, *Biometrika* **108**(4):857–879, 2021 (DOI `10.1093/biomet/asaa093`; companion to COLT 2016 Open Problem Q3, PMLR Vol. 49, pp. 1655–1658).

## Main Results

- **Lemma 1 (Exact Convex-Dual Equivalence):** Building on Frongillo & Kash (COLT 2015, Thm. 6), without any regularity assumptions $\Gamma$ admits an eliciting loss $L$ with $\underline{L} = f \circ \Gamma$ iff $G := -\underline{L}$ is convex and every level set $\Gamma_r$ is the exact contact face of a supporting functional constant on $\Gamma_r$ (in affine coordinates, every exposed face $\Gamma_r = \partial G^*(a(r)) \cap \Omega$ is orthogonal to $a(r)$).
- **Theorem 1 (Global Affirmative Proof for $k = 1$ Identifiable Properties + Sharpness):** For every non-constant $\Gamma \in \mathcal{I}_1(\mathcal{P})$ on **any** convex set of distributions $\mathcal{P}$ (finite- or infinite-dimensional, zero regularity on $L, f, \Gamma$), $\underline{L} = f \circ \Gamma$ forces $\Gamma(p) = \phi(\mathbb{E}_p[g(Y)])$ globally on all of $\mathcal{P}$ with invertible $\phi$. Relaxing $\mathcal{I}_1$ to $\mathcal{E}_1$ breaks the conjecture already at $k = 1, n = 3$ via $\Gamma(p) = \max(p_1 - \tfrac{1}{3}, 0)$ on $\Delta_3$.
- **Theorem 2 (Sharp Refutation for All $k \ge 2$ and All $n \ge k + 2$, Inside $\mathcal{C}_{\mathrm{strong}}$):** Using an explicit full-rank integer embedding $(X, Z) : \{0, \dots, n-1\} \to \mathbb{Z}^k \times \{-2, -1\}$, the $C^\infty$, $16$-Lipschitz, $2$-strongly convex loss $L(a, \omega) = \|a\|_2^2 - \langle a, X(\omega)\rangle - Z(\omega)\|a\|_2$ on $\mathcal{A} = \{a_1 > \tfrac{1}{4}, \|a\|_2 < 4\}$ strictly elicits $\Gamma(p) = \frac{\|X(p)\|_2 + Z(p)}{2\|X(p)\|_2} X(p) \in \mathcal{C}_{\mathrm{strong}}(\Delta_n)$ with Condition 1 everywhere on $\operatorname{relint}(\Delta_n)$ and Bayes risk $\underline{L}(p) = -\|\Gamma(p)\|_2^2 = f(\Gamma(p))$, yet has non-parallel fiber directions $(w, -1)$ sweeping an open patch of $S^{k-1} \times \{-1\}$, refuting both invertible linear links and arbitrary $k$-dimensional expectation links (with Remark 1 extending to $\mathcal{Y} = \mathbb{R}$ under Condition 3).
- **Theorem 3 (Relative-Interior Threshold, Closed-$\Delta_3$ Boundary Collapse, and Local $C^2$ Conical-Gradient Characterization):** Proves $(k \ge 2, n \ge k + 2)$ is the exact sharp threshold on $\operatorname{relint}(\Delta_n)$, exhibits the smooth $1$-strongly convex boundary-collapse counterexample $L((a, b), p) = a^2 + b^2 - 2xab - 2ya$ on closed $\Delta_3$ at $k = 2, n = 3$, and proves on any constant-rank-$k$ $C^2$ locus that $\underline{L + c} = f_c \circ \Gamma$ iff $\Sigma = \nabla G(U)$ is locally a $k$-dimensional cone with apex $a_0 = c$, whereas linear links correspond to flat cones (explaining the sharp $k = 1$ vs. $k \ge 2$ dichotomy).

## Files

- `proof.pdf` — Complete self-contained proofs and attributed prior-art boundaries.
- `verify.py` — Pure Python 3 standard-library exact rational verifier (`fractions.Fraction` and `int` only, zero floats, zero `assert` statements).
- `prior-art.json` — Structured prior-art ledger and scope breakdown.
- `verify.sh` — Reproducibility entry point (`python3 -I -O verify.py`).

## Verification

```bash
./verify.sh
```

Requires only Python 3 (standard library only, no third-party packages).
