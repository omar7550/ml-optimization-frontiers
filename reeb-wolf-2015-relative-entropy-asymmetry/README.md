# Strict Resolution of Reeb & Wolf (2015) Conjecture 12 on Relative Entropy Asymmetry, Dual Rényi Extremal Inequalities, and Exact State-Swap Threshold $d_{\min} = 214$

Self-contained mathematical proofs and an exact, zero-float, pure-stdlib Python rational-interval verifier resolving **Conjecture 12** and companion open questions from:

- **Primary anchor:** D. Reeb & M. M. Wolf, *Tight Bound on Relative Entropy by Entropy Difference*, *IEEE Trans. Inform. Theory* **61**(3):1458–1473, 2015 (`DOI:10.1109/TIT.2014.2387822`; `arXiv:1304.0036v3`, §3.2.1 p. 14 & p. 15).

## Main Results (`proof.pdf`)

1. **Theorem 1 (Affirmative Strict Resolution of Conjecture 12):**
   For every real $d > 1$ and every $\Delta \in (0, \ln d]$,
   $$M(\Delta, d) > M(-\Delta, d),$$
   proved via a self-contained Legendre biconjugation ($M = M^{**}$) and a **Two-Branch Coupling Lemma** on the dual $M^*(-\lambda, d) > M^*(\lambda, d)$ for all $\lambda > 0$, together with the real-analytic small-$\Delta$ expansion proving exact cancellation through fourth order ($O(\Delta^5)$ remainder, sharpening Reeb & Wolf Lemma 14).
2. **Theorem 2 (Exact Dual Rényi Entropy Extremal Asymmetry):**
   Establishes the exact strict extremal asymmetry between conjugate Rényi divergences/entropies for every conjugate pair $\frac{1}{\alpha} + \frac{1}{\beta} = 2$ ($\alpha \in (1, \infty)$) and every real $d > 1$.
3. **Theorem 3 (Tight Unsigned Relative-Entropy, Minimax-Redundancy, Channel-Capacity & Classical Chernoff Bounds):**
   Establishes Reeb & Wolf's conjectured tight unsigned relative-entropy bound $D(\rho \| \sigma) \ge M(-|S(\rho) - S(\sigma)|, d)$ together with its tight applications to minimax coding redundancy $R^*$, Holevo/classical channel capacity, and classical Chernoff information (via common-support exponential tilting handling boundary limits and applying Reeb & Wolf Theorem 1 directly).
4. **Theorem 4 (Exact State-Swap Breakdown Threshold $d_{\min} = 214$ & Coupling-Branch Necessity):**
   Determines the exact dimension threshold $d_{\mathrm{crit}} = 1 + e^{D_{\mathrm{crit}}} \approx 213.137712$ (minimizer $x_* \approx 3.7579518667$) separating where Reeb & Wolf's state-swap argument succeeds ($d \le 213$) from where it fails ($d \ge 214$, certifying exact failure at $d = 1000, \Delta = 6$), and proves that both branches of the Two-Branch Coupling Lemma are strictly necessary across $(0, \infty)$.

## Prior-Art Context (`prior-art.json`)

See `prior-art.json` for full literature coverage and prior-art attributions, including K. M. R. Audenaert (`arXiv:1304.0409`, 2013) for the two-level reduction / Lemma 4.1 foundation and Y. Sakai & K. Iwata (`arXiv:1601.07678`, 2016) for two-level Rényi extremal relations.

## Verification

Run the standalone pure-stdlib exact rational-interval verifier (Python 3.10+, zero third-party dependencies, zero floating-point arithmetic, zero `assert` statements):

```bash
./verify.sh
```

`verify.py` executes **349 exact rational-interval checks** (including **579 adaptive certified subintervals** on $[1, 6]$ certifying $d_{\min} = 214$, exact slope enclosure at $(d = 1000, \Delta = 6)$, two-sided Suite 5 brackets, and message-checked negative controls) under `python3 -I -O` in ~22 seconds.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and all supporting lemmas.
- `verify.py` — Standalone exact rational-interval verifier (349 certified checks).
- `prior-art.json` — Literature survey and prior-art attribution record.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
