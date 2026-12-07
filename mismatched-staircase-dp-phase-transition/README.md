# Exact Algebraic Phase Transition, Clipped-Diamond Optimality, and All-Dimension Refutation for Mismatched-Norm Staircase Differential Privacy

Self-contained mathematical proof and pure-Python-3 exact-rational / interval verification package resolving the finite-budget mismatched-norm $\ell_1$-sensitivity / $\ell_2^2$-MSE optimality conjecture posed by Geng and Viswanath (*"The Optimal Mechanism in Differential Privacy: Multidimensional Setting"*, `arXiv:1312.0655v1`; *IEEE JSTSP* **9**(7):1176–1189, 2015), while explicitly crediting Koufogiannis, Han, and Pappas (`arXiv:1504.00065`, Theorem 7) for the continuous $\ell_1$-Lipschitz MSE limit and Kulesza et al. (*AISTATS* 2025) / Melbourne et al. (`arXiv:2601.14597v2`) for the matched-norm setting.

## Main Results

1. **Theorem 1 & Propositions 1.2–1.3 (Exact Single-Core Collapse for $\varepsilon \ge \varepsilon_0$ & High-Privacy Harris–FKG Extension):** Establishes exact single-core Minkowski collapse in $d = 2$ for every $\varepsilon \ge \varepsilon_0 \in (2.6703815, 2.6703816)$ (via strict monotonicity $\partial_b \lambda_{\mathrm{GV}}(b, g) > 0$) and gives a short direct Lipschitz / Harris–FKG correlation proof extending Koufogiannis–Han–Pappas's continuous $\ell_1$-Lipschitz optimality of independent Laplace to all symmetric coordinate-wise nondecreasing cost functions in every dimension $d \ge 1$.
2. **Theorem 2 & Propositions 2.3–2.4 (Exact Algebraic Phase Transition $\varepsilon_{\mathrm{crit}}$, Global Dichotomy, & Critical Scaling):** Proves an exact algebraic phase transition at $\varepsilon_{\mathrm{crit}} = \ln\!\bigl((1 + \sqrt{4v^* + 1})/(2v^*)\bigr) \approx 3.7550176\ldots$ where $v^*$ is the unique positive root of the cubic $12 y^3 + 24 y^2 + 3 y - 1 = 0$:
   - On $[\varepsilon_0, \varepsilon_{\mathrm{crit}}]$, the unclipped Geng–Viswanath diamond staircase is globally optimal and unique (centered at the origin, via Proposition 2.3 boundary saturation); on $(0, \varepsilon_{\mathrm{crit}}]$, it is uniquely optimal among all $D_4$-symmetric downward-closed single-core Minkowski staircases (while unrestricted multi-shell optimality on $(0, \varepsilon_0)$ remains open).
   - On $(\varepsilon_{\mathrm{crit}}, \infty)$, the Geng–Viswanath diamond staircase is **strictly suboptimal** and is uniquely beaten by the hybrid **shifted-disk-clipped diamond staircase** (with certified linear clip width $c_{\mathrm{clip}}\,\delta + O(\delta^2)$, quadratic axis shift $\Theta(\delta^2)$, and cubic MSE gain $c_{\mathrm{gain}}\,\delta^3 + O(\delta^4)$ as $\delta = \varepsilon - \varepsilon_{\mathrm{crit}} \downarrow 0^+$).
3. **Theorem 3 (Explicit Rational Corner-Clipped Witnesses):** Explicit $(B_1^d, \varepsilon)$-DP rational corner-clipped cross-polytope mechanisms, including an exact rational octagonal witness at $b = 1/43$ strictly beating the entire Geng–Viswanath family in $d = 2$.
4. **Theorem 4 (All-Dimension Strict Refutation & $e/\pi$ Asymptotic Ratio):** Proves analytically via exact moment ratios and Stirling's formula that the unclipped $\ell_1$-diamond staircase is strictly suboptimal for $\ell_2^2$-MSE at low privacy in **every** dimension $d \ge 2$, with worst-case cost ratio converging to $e/\pi \approx 0.865255979\ldots$ as $d \to \infty$ (with nine explicit dimensions $d \in \{2, 3, 4, 5, 6, 8, 10, 20, 50\}$ confirmed in exact rational arithmetic).

## Verification

Requires only Python 3 standard library (zero external dependencies, zero floating-point constants or operations, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and Propositions 1.2–2.4.
- `verify.py` — Standalone exact-rational / interval verifier (`419` exact checks, zero floating-point operations).
- `prior-art.json` — Five-angle prior-art survey and exact primary-source attributions.
- `verify.sh` — One-command verification wrapper (`python3 -I -O -W error verify.py`).
- `LICENSE` — MIT License.
