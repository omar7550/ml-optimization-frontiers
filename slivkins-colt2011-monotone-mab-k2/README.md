# Ex-Post Monotone Adversarial Multi-Armed Bandit Allocations for $k = 2$ Arms (Slivkins, COLT 2011)

Analytic proof and standalone zero-float rational-interval verifier resolving the $k = 2$ fixed-table oblivious adversarial case of Slivkins (*"Monotone multi-armed bandit allocations"*, COLT 2011, PMLR Vol. 19, pp. 829–833), together with exact non-monotonicity counterexamples and a $k = 3$ coordinatewise antitonicity obstruction.

## Main Results

1. **Complete $k = 2$ Resolution & Refutation of EXP3 Non-Monotonicity for Canonical 2-Arm Mixed EXP3 (Theorem 1 & Corollaries 1.1–1.2):**
   For $k = 2$ arms, mixed gain-form EXP3 (Auer et al., 2002b) is **sample-path ex-post monotone** on every realization $\rho \in [0, 1]^{2 \times T}$ under common-uniform coupling whenever
   $$0 < \eta \le \eta^*(\gamma) := \frac{\gamma(2 - \gamma)}{1 - \gamma},$$
   proved via the exact perfect-square identity $((1-\gamma)s + \gamma/2)^2 - \gamma(2-\gamma)s(1-s) = (s - \gamma/2)^2 \ge 0$. Auer et al.'s canonical parameterization $\eta = \gamma/2$ satisfies $\eta / \eta^*(\gamma) < 1/4$ for every $\gamma \in (0, 1)$, achieving $O(\sqrt{T})$ adversarial expected regret ($< 3.09\sqrt{T}$) and—via Babaioff, Kleinberg, and Slivkins's single-call implicit payment reduction with resampling rate $\mu = 1/(2\sqrt{T})$—a randomized truthful-in-expectation adversarial MAB mechanism with $O(\sqrt{T})$ regret. Any deterministic time-varying schedule obeying $\eta_t \le \eta^*(\gamma_t)$ is anytime ex-post monotone (and fixed bid-independent doubling epochs give $O(\sqrt{T})$ anytime regret).
2. **Exact All-State Update-Map Threshold and Counterexamples (Theorem 2):**
   The threshold $\eta^*(\gamma)$ is exact for monotonicity of the all-state update maps $\Phi_{1,t}, \Phi_{2,t}$. Four certified counterexamples demonstrate failure without sufficient forced exploration or under loss-form updates: unmixed gain-form EXP3 ($\gamma = 0$, $T = 3$), universal small-$\eta$ one-step state-map reversal at the unique steep root in $(0, x/7)$, super-threshold mixed gain-form EXP3 ($\gamma = 10^{-5}, \eta = 5$), and unmixed loss-form EXP3 ($\gamma = 0$, $T = 4$).
3. **$k = 3$ Coordinatewise Antitonicity Obstruction (Theorem 3):**
   Under canonical 3-arm EXP3 ($\gamma = 7/10$, $\eta = 7/30$, $m = 13$), an exact $2^{13} = 8{,}192$-path integer-interval calculation certifies $E[p_{1,14} \mid u = (0, 3, 1)] > E[p_{1,14} \mid u = (0, 3, 0)]$ by $> 1.4355 \times 10^{-6}$, refuting the multidimensional coordinatewise value-function antitonicity invariant while leaving own-bid monotonicity from equal initial weights open for $k \ge 3$.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete mathematical proof and verification scope table.
- `verify.py` — Standalone zero-float Python verifier using exact `Fraction` and outward-rounded integer intervals.
- `prior-art.json` — Literature check record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
