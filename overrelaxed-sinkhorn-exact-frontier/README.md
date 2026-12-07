# Exact Global Convergence Frontier for Over-Relaxed Sinkhorn

Self-contained proofs and exact rational verification (`python3 -I -O`) establishing the exact global convergence frontier, attracting projective limit cycles, and spectral-gap speedup law for **constant-$\omega$ Over-Relaxed Sinkhorn (OR-SK)** (Thibault, Chizat, Dossal & Papadakis, *Algorithms* 2021; Lehmann, von Renesse, Sambale & Uschmajew, *Optim. Lett.* 2022):

1. **Theorem 1 — Sharpness of $\frac{2}{1+\Lambda}$ for General $\Lambda$-Contractions:** Skew-coupled linear $\Lambda$-contractions prove Lehmann et al.'s $\omega < \frac{2}{1+\Lambda}$ barrier cannot be improved by Hilbert-metric triangle inequalities alone.
2. **Theorem 2 — Universal $\omega \in (0, \frac{3}{2}]$ Global Convergence for $2 \times 2$ and Block-$2 \times 2$ $m \times n$ Over-Relaxed Sinkhorn:** Combining an unconditional $2 \times 2$ Circle Criterion quadratic Lyapunov matrix on $(1, 4 - 2\sqrt{2}]$ (with a direct two-step geometric contraction bound covering the endpoint $\omega = 4 - 2\sqrt{2}$), a direct Hilbert-space under-relaxation proof on $(0, 1]$, and a single parameter-free two-lag Popov multiplier $f_1 + \frac{1}{6} f_3$ certified by exact 2D Bernstein positivity on $[1, \frac{3}{2}] \times [-1, 1]$ and an exact 3-square rational time-domain SOS identity at $\omega = \frac{3}{2}$ proves global convergence for every $\Lambda(K) \in [0, 1)$ and every $\omega \in (0, \frac{3}{2}]$ (breaking the $\frac{2}{1+\Lambda} \to 1^+$ barrier by a universal $+50\%$ over-relaxation window).
3. **Theorem 3 — Exact Period-3 Frontier $\Lambda < L_3(\omega) = \frac{\omega^2 - 3\omega + 3}{\omega(\omega - 1)}$ Beyond $\frac{3}{2}$:** Certified pointwise with zero gap across $\omega \in [\frac{3}{2}, \frac{89}{50}]$ for the bounded convex-smooth recurrence class ($0 \le f_i' \le \Lambda$, $\nabla F_i(0) = 0$) via the closed-form 2-term multiplier $f_1 + c_{32}(\omega)\,p_{3,2}$ and 5-rectangle 2D Bernstein positivity, matched by explicit closed-form clipped period-3 cycles on $[L_3(\omega), 1]$ for all $\omega \in [\frac{3}{2}, 2)$ (including the equality kink cycle $(\frac{1}{\omega - 1}, 1, 0)$ and exponentially attracting smooth-piece cycles on $(L_3(\omega), 1]$, complementing Seiler & Carrasco 2021, Prop. 1).
4. **Theorem 4 & Lemma 1.1 — Universal Smooth Failure Beyond $\frac{3}{2}$ in All Dimensions $m, n \ge 2$ & Global Failure of $\omega_{\mathrm{opt}}$:** Exact Banach contraction boxes around the partially saturated tropical cycle for all $\omega \in (\frac{3}{2}, 2)$ and a certified smooth Banach contraction box for the exact rational witness $a = 2^{-16}, e^{x^*} = 2^8$ ($\vartheta = \frac{16711935}{16777217}$, $\omega_{\mathrm{opt}} \in [\frac{20000}{10882}, \frac{20000}{10881}]$) lift uniquely via Lemma 1.1's exact $(1-\omega)^2 / (1-\omega)^6$ total-log-scale skew-product contraction to exponentially attracting period-3 cycles in the true 1-parameter scaling-gauge quotient $\mathcal{Q}_{m, n}$ (and transport-plan space) with a nonempty open gauge-invariant basin preimage in $\mathbb{R}_{>0}^m \times \mathbb{R}_{>0}^n$.
5. **Theorem 5 — Exact Speedup Law $\frac{\omega}{2 - \omega}$ ($3\times$ vs. $1\times$ in the High-$\vartheta$ Regime):** From the published local SOR spectral-radius formula, $\frac{1 - \rho_{\mathrm{SOR}}(\omega, \vartheta)}{1 - \vartheta^2} = \frac{\omega^2 r^2}{r^2 - (\omega - 1)^2} > \frac{\omega}{2 - \omega}$ for $\vartheta \in (\frac{2\sqrt{\omega-1}}{\omega}, 1)$, yielding a $> 3\times$ spectral-gap ratio at $\omega = \frac{3}{2}$ across the high-$\vartheta$ regime $\vartheta \in (\frac{2\sqrt{2}}{3}, 1)$ vs. vanishing $1\times$ asymptotic speedup under $\omega < \frac{2}{1+\Lambda(K)}$ as $\vartheta \to 1^-$.

## Quick Verification

Requires only Python 3.12+ standard library (`fractions.Fraction`, `math.comb` — zero third-party packages, zero floats, zero `assert` statements):

```bash
./verify.sh
```

Expected output ends with:

```text
ALL 701 EXACT RATIONAL CHECKS PASSED in ...
```

## Files

- `proof.pdf` — Complete proofs of Lemma 1.1, Theorems 1–5, and verification map.
- `verify.py` — Standalone exact rational verifier (`701` checks).
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `prior-art.json` — Structured prior-art record.
- `LICENSE` — MIT License.
