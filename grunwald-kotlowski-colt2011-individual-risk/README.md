# Refutation of Grünwald & Kotłowski (COLT 2011, Question 2) for Arbitrary Admissible Priors

Standalone proof, prior-art record, and zero-float exact-rational verifier for **Question 2** and **Section 4 ("Decreasing risk!?")** of:

> Peter D. Grünwald and Wojciech Kotłowski, *"Bounds on Individual Risk for Log-loss Predictors"*, COLT 2011, PMLR 19:813–816 ([proceedings](https://proceedings.mlr.press/v19/grunwald11b.html)).

## Main Results

Using an elementary finite-field linear-regression / parity-masking construction over $\mathbb{F}_q^d$, we decisively refute Question 2 for **arbitrary admissible priors** (as well as the large-$n$ near-monotonicity heuristic of Section 4):

1. **Theorem 1 (Exact Finite-Model Formula, Total Budget Concentration & Exponential Non-Monotonicity):** For every prime power $q \ge 2$, $d \ge 1$, and $w_0 = W(P^*) \in (0, 1)$, we derive the exact closed-form individual risk $\mathrm{RISK}_n(\hat{P}, P^*)$ on $\mathcal{M}_{q, d}$ (size $q^d + 1$). As $q \to \infty$, $\mathrm{RISK}_d \to -\log W(P^*)$ and $\sum_{n \ne d} \mathrm{RISK}_n \to 0$ (100% budget concentration at a single arbitrarily large $n = d$), while $\mathrm{RISK}_{n+\Delta}/\mathrm{RISK}_n > 2^\Delta / 26$ for $q = 2, w_0 = 1/2$.
2. **Theorem 2 & Corollary 2.1 (Coordinatewise Sub-Budget Realizability on $[0, 1]$):** For any $w_0 \in (0, 1)$ and any nonnegative $(v_n)_{n=1}^\infty$ with $\sum_{n=1}^\infty v_n < -\log w_0$, there is a single fixed countably infinite model $\mathcal{M} \ni P^*$ and prior $W$ ($W(P^*) = w_0$) with $\mathrm{RISK}_n(\hat{P}, P^*) \ge v_n$ for all $n \ge 1$. Consequently, for every $\varepsilon_n \to 0$, $\mathrm{RISK}_n > \varepsilon_n$ infinitely often and $\limsup_{n\to\infty} n^\gamma \mathrm{RISK}_n / (-\log W(P^*)) = +\infty$ for every $\gamma > 0$.
3. **Theorem 3 (Strictly Positive Equivalent Densities / Finite KL Everywhere):** Arbitrarily slow decay ($\mathrm{RISK}_{d_k} > \varepsilon_{d_k}$ infinitely often) persists even when every $Q \in \mathcal{M}$ is mutually absolutely continuous with $P^*$ with strictly positive bounded density ($\frac{1}{q_k} \le dQ/dP^* < q_k$, hence finite two-sided KL divergence everywhere).
4. **Theorem 4 (Purely Discrete Countable Alphabet $\mathcal{X} \cong \mathbb{N}$):** On a purely discrete countable alphabet (PMFs only), there is a single fixed countably infinite model $\mathcal{M} \ni P^*$ and prior $W$ ($W(P^*) = w_0$) satisfying $\limsup_{n\to\infty} n^\gamma \mathrm{RISK}_n / (-\log W(P^*)) = +\infty$ for every $\gamma > 1/2$ (including the authors' target regime $\gamma \ge 1$).

### Scope & Remaining Open Questions
- **Prior quantifier:** Our refutation rules out universal power-law guarantees for **arbitrary admissible priors** (each asymptotic lower bound holds for the constructed model and prior). If a countable family of distinct laws is fixed first and the prior may depend on its pairwise Hellinger affinities, a model-tailored prior can achieve $o(1/n)$ individual risk for each fixed member.
- **Question 1** (non-asymptotic $k/(2n) + O(1/n^2)$ for $k$-parameter exponential families) is outside our scope.
- Uniformly bounded global density ratios $\sup_{x, P, Q} (dP/dQ)(x) \le B < \infty$ (analogous to Zhang 2006) and $0 < \gamma \le 1/2$ on a single fixed model over $\mathcal{X} \cong \mathbb{N}$ remain open.

## Quick Verification

Requires only Python 3 (pure standard library: `int` and `fractions.Fraction`, AST-audited zero floats):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, exact scope, and verification table.
- `verify.py` — Standalone zero-float exact-rational verifier (7 suites, 13,740 exhaustive Theorem 1 sequences, 1,024 Theorem 2 pairs, strict outward-rounded interval bounds).
- `prior-art.json` — Structured prior-art and OpenAlex forward-citation record.
- `verify.sh` — One-command reproducibility wrapper.
- `LICENSE` — MIT License.
