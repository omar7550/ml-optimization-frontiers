# Improper Consistent Learnability of Parities Under Unbounded Masking (Michael, COLT 2011, Problem 6)

Complete proof and exact zero-float verification resolving the **parity part of Problem 6** from Loizos Michael (*Missing Information Impediments to Learnability*, COLT 2011, PMLR 19:825–827).

## Main Results
1. **Affirmative Improper Consistent Learnability (Theorem 1):** All affine parities $\mathcal{C}_{\mathrm{PAR}}$ over $\{0,1\}^n$ are consistently learnable in polynomial time under arbitrary distributions and arbitrary fixed example-dependent stochastic masks (including unbounded masking and all-star observations) by the improper class $\mathcal{H}_{\mathrm{aff\text{-}par}}$ of affine-subspace-guarded parities ($O(n^2)$ size / depth-3 boolean circuits with $O(n^3)$ exact deterministic partial-observation evaluation via Lemma 1). Our learner satisfies a **tight deterministic online mistake bound of at most $n + 1$ consistency conflicts** ($n$ for homogeneous parities) against any adaptive adversary consistent with a single target, yielding a polynomial-time consistent PAC learner.
2. **Proper vs. Improper Separation (Corollary 1):** Combined with Michael's Theorem 5, assuming $\mathrm{RP} \neq \mathrm{NP}$, parities are not properly consistently learnable even with $\le 3$ masked bits per observation, yet are improperly consistently learnable with unbounded masking.
3. **Guard Uniqueness & Hyperplane Characterization (Theorem 2):** The full parity $p_{\mathrm{full}}$ and $1 \oplus p_{\mathrm{full}}$ are the unique boolean functions abstaining on every 1-star observation, and $C(\mathrm{obs}) \setminus W$ is independent in the $k$-cube if and only if $\dim(W) = k - 1$ and $D(W) = E_K$.
4. **Sharp Degree-2 Barrier (Theorem 3):** Explicit minimal counterexamples at $(n, k) = (2, 2)$ and $(3, 3)$ show that Case (C3) soundness fails already for degree-2 $\mathbb{F}_2$-polynomials under the defined $p_{\mathrm{full}}$-guarded class.

*(Monotone-term 1-decision lists in Problem 6, as well as Problems 3 and 4, are outside the scope of this work.)*

## Independent Verification

Requires only Python 3 (pure standard library `int` and `fractions.Fraction`, zero floats):

```bash
./verify.sh
```

## Files
- `proof.pdf` — Complete proofs and prior-art attribution.
- `verify.py` — Standalone zero-float verifier (7 exact check groups).
- `prior-art.json` — Literature audit record.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
