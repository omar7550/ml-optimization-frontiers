# Closing the Step-Size Frontier for the Stochastic Average Gradient (SAG)

Self-contained proofs and exact rational verification (`python3 -I -O`) for five linked theorems closing the long-standing step-size gap for the **Stochastic Average Gradient (SAG)** algorithm (Schmidt, Le Roux & Bach, *Math. Program.* 2017, §4.5; Morin & Giselsson, *Numer. Algorithms* 2022, Theorem 3.8):

1. **Theorem 1 — Exact Bregman Energy Supermartingale on $(0, 1/L]$ and Global $O(1/K)$ Convergence on $(0, 1/L)$:** A three-line algebraic Fenchel–Bregman identity with exact cancellation in the conditional drift establishes energy monotonicity across all $\alpha \in (0, 1/L]$ (including $\alpha = 1/L$) and global $O(1/K)$ ergodic and gradient-norm convergence in real Hilbert spaces for all $n \ge 1$ and all $\alpha \in (0, 1/L)$ — **2×** over Morin & Giselsson (2022) ($1/(2L) \to 1/L$) and **16×** over Schmidt, Le Roux & Bach (2017) ($1/(16L) \to 1/L$), with zero computer-assisted steps.
2. **Theorem 2 — Universal $\mu$-Strongly Convex Linear Convergence on $(0, 1/L)$:** An exact diagonal $3 \times 3$ Lyapunov certifies geometric contraction $\rho = \min\{\alpha\mu, r^\star(\alpha L)/n\} \ge \min\{\alpha\mu, (1 - \alpha L)/(2n)\}$ for all $n \ge 1$ and all $\alpha \in (0, 1/L)$ (optimizing the simpler closed-form rate at $\alpha^\star = 1/(L + 2n\mu)$ gives $\rho^\star = 1/(\kappa + 2n)$).
3. **Theorem 3 — Continuous Super-$1/L$ Certification for $n = 2$:** Fifteen exact rational `LDL^T`-certified Bernstein matrices establish global $O(1/K)$ convergence of general nonlinear $L$-smooth convex SAG across the entire super-$1/L$ interval $\alpha \in (0, \frac{9}{8L}]$ ($+12.5\%$ above $1/L$).
4. **Theorem 4 — Exact Heterogeneous ($2n/((2n-1)L) \to 1/L$) vs. Homogeneous ($2/L$) Quadratic Frontiers:** Exact symbolic $\mathbb{Q}[p, t]$ determinants, 1-line quadratic Lyapunov identity, strictly positive-definite boundary covariance domination, and Krein–Rutman cone monotonicity prove $1/L$ is the exact asymptotic mean-square ceiling as $n \to \infty$, while zero heterogeneity restores the full-GD ceiling $2/L$.
5. **Theorem 5 — Golden-Ratio Separation from Unbiased SAGA & $L^2$-vs-$L^1$ Renewal Phase Transition:** Pairing Theorem 1's biased-SAG convergence on $(0, 1/L)$ with unbiased SAGA's exact 1-active quadratic ceiling $t^\star_{\mathrm{SAGA}}(n) \to \varphi^{-1} \approx 0.6180$ establishes an exact asymptotic golden-ratio stability advantage ($\varphi = (1+\sqrt{5})/2$) on the quadratic family (and lower bound $\ge \varphi$ on universal ceilings), while an exact i.i.d. refresh-time renewal analysis yields the limiting $L^1$ threshold $1/\ln 2 \approx 1.4427 > 1$ and simultaneous $L^2$ blowup with exponential almost-sure convergence.

## Quick Verification

Requires only Python 3.12+ standard library (`fractions.Fraction`, `math.isqrt`, `math.comb` — zero third-party packages, zero floats, zero `assert` statements):

```bash
./verify.sh
```

Expected output ends with:

```text
ALL 3266/3266 EXACT CHECKS PASSED (0 failures).
```

## Files

- `proof.pdf` — Complete proofs of Theorems 1–5, corollaries, and prior-art discussion.
- `verify.py` — Standalone exact rational verifier (`3,266` checks).
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `prior-art.json` — Structured prior-art record.
- `LICENSE` — MIT License.
