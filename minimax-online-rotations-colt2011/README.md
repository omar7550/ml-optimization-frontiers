# Minimax Online Rotation Learning on $SO(n)$ and $O(n)$ (Kotłowski–Warmuth COLT 2011)

Self-contained mathematical proofs and an exact pure-`Fraction` Python verifier partially resolving the COLT 2011 Open Problem of W. Kotłowski and M. K. Warmuth (*Minimax Algorithm for Learning Rotations*, PMLR 19:821–823, 2011).

## Summary of Results

1. **Theorem 1 — Zero-Forgetting Moreau-Envelope & Parity-Polytope Water-Filling:**
   - Exact signed projection alignment (via signed von Neumann trace inequality) and parity-polytope water-filling matching Hazan–Kale–Warmuth's $\sqrt{nT}$ fixed-horizon bound and extending to an anytime $\sqrt{2nT}$ bound on both $SO(n)$ and $O(n)$.
2. **Theorem 2 — Spinor Matrix Exponential Weights (Spin-MEW) & Ball–Carlen–Lieb Phase Transition:**
   - Exact $O(n^3)$ real-RAM spectral collapse $s_j = (t_j + \prod_{i \neq j} t_i)/(1 + \prod_{i=1}^n t_i)$ ($t_i = \tanh(\eta \sigma_i)$) inside $\operatorname{relint}(\operatorname{conv}(SO(n)))$ via the Clifford/spinor lift of Saunderson–Parrilo–Willsky (2015), strictly beating $\sqrt{3T}$ at $n = 3$ for every $T \ge 1$ ($V_T^{SO(3)} \le \widetilde{V}_T^{SO(3)} \le \sqrt{4(\ln 2)T} < 1.6652\sqrt{T} < \sqrt{3T}$).
   - Proves the exact Ball–Carlen–Lieb Schatten-$q$ phase transition on $\mathcal{D}_{2^{n-1}}$: uniquely minimized at Euclidean $q = 2$ for $n = 2$, vs. infimum $2(n-1)\ln 2$ as $q \downarrow 1$ (attained on $[1,2]$ only at the $q = 1$ von Neumann entropy endpoint) for every $n \ge 3$.
3. **Theorem 3 — Universal Tight-Frame Lower Bound & $O(n)$ Separation:**
   - Explicit real harmonic tight frames prove $V_T^{SO(n)} \ge \sqrt{(n-1)T}$ for all $n \ge 2$ and $T \ge n - 1$, plus the $O(n)$ separation $\liminf_{T\to\infty} V_T^{O(n)}/\sqrt{T} \ge \sqrt{n - 1 + 2/\pi}$ (strictly separating $O(2)$ from $SO(2)$).
4. **Theorem 4 — General-$n$ Critical Horizon $V_n^{SO(n)} = \widetilde{V}_n^{SO(n)} = \sqrt{n(n-1)}$:**
   - Generalizes the $n = 3$ critical horizon (Athanor Lab & Kudriashov 2026) to **every dimension $n \ge 2$** and both protocols via exact rank-deficient 1-step minimax characterization and operator-norm analysis.
5. **Theorem 5 — Complete Refutation of $V_T^{SO(n)} = \sqrt{(n-1)T}$:**
   - Proves $V_T^{SO(3)} > \sqrt{2T}$ for **every integer $T \ge 4$** (via an exact Padé lower bound and degree-9 shifted polynomial with 10 strictly positive rational coefficients), certifies the asymptotic lower bound $\liminf_{T\to\infty} V_T^{SO(3)}/\sqrt{T} \ge c_3^{\mathrm{W}} \in (1.4160052, 1.4160053) > c_3^* > 1.41535 > \sqrt{2}$, and embeds $SO(3)$ unconditionally into $SO(n)$ to prove $\liminf_{T\to\infty} V_T^{SO(n)}/\sqrt{T} \ge \sqrt{n - 3 + (c_3^{\mathrm{W}})^2} > \sqrt{n - 1}$ for **every $n \ge 3$**.

## Verification

Requires only Python 3 (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

Expected output: `ALL 7 SUITES PASSED (3199 exact checks, 0 floats, 0 asserts, 0 errors).`

## Files

- `proof.pdf` — Complete mathematical proofs, exact literature attribution, and open-scope caveats.
- `verify.py` — Standalone exact rational verifier (`3,199/3,199` passing checks across 7 suites).
- `prior-art.json` — Literature verification and overlap ledger.
- `verify.sh` — Reproducible verification entrypoint.
- `LICENSE` — MIT License.
