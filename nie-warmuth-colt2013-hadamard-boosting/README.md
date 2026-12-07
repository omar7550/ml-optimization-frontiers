# Universal Order-16 Hadamard Impossibility, Asymptotic Refutation of Conjecture 2, and Gold-Map Bounds for Hadamard Boosting (Nie, Warmuth, Vishwanathan & Zhang, COLT 2013)

> **Prior-Art Credit:** Qianghao Wu (`zenodo.org/records/24613532`, November 28, 2026) has priority for the finite order-16, $t = 6$ counterexample to Conjecture 2 of Nie, Warmuth, Vishwanathan, and Zhang (COLT 2013, PMLR Vol. 30, pp. 1076–1079) using an equivalent matrix (`Had.16.3`). No priority claim is made here for $(n = 16, t = 6)$; this repository focuses on the extensions below.

## Main Results

1. **Universal Normalized Order-16 Hadamard Impossibility (Theorem 2):** Proves that *no* normalized $16 \times 16$ Hadamard matrix (with its all-ones row removed) satisfies Conjecture 2 for all $1 \le t \le 16$, resolving the question left open by Wu (2026).
2. **Order-16 Separation at $t = 10$ & 11-Orbit Compression (Theorem 1):** Exact separation $-1/4 < -1/5$ at $t = 10$ via 2,688-automorphism 11-orbit compression (alongside independent confirmation of Wu's $-3/7 < -1/3$ at $t = 6$).
3. **Direct Cubic Gold-Map $O(1/\sqrt{t})$ Bound for Sylvester $\hat{H}_n$ at $t = \Theta(\sqrt{n})$ (Theorem 3):** A 10-line elementary proof establishing the $O(1/\sqrt{t})$ gap bound in the regime where SparsiBoost (ICML 2019, `arXiv:1901.10789`) does not refute Conjecture 1.
4. **Asymptotic $\Omega(\sqrt{\log n})$-Factor Refutation of Conjecture 2 (Theorem 4):** Explicit row-balanced construction with exact game value $\mathrm{val}_D(U) = 0$ achieving an unbounded $\Omega(\sqrt{\log n})$ separation over $\hat{H}_n$.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete mathematical proofs and explicit priority attribution to Wu (2026).
- `verify.py` — Standalone AST-audited zero-float verifier (8,008-subset orbits, odd-$k$ doubled matrices, exact $t = 16{,}384$ Subcase 2b tail).
- `prior-art.json` — Literature check and priority attribution record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
