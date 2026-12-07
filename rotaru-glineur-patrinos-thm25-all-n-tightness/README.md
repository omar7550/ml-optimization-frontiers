# All-N Interior Tightness, Minimum-Dimension Bounds, and Mixed-Schedule Obstruction for Theorem 2.5 of Rotaru, Glineur, and Patrinos (*Math. Prog.*, 2026)

Complete mathematical proof and zero-float symbolic/rational verification extending our earlier Conjecture 1 refutation ([rotaru-glineur-patrinos-conj1-refutation](https://github.com/omar7550/rotaru-glineur-patrinos-conj1-refutation)) to the full variable-stepsize domain $(0, \overline{\gamma L}_1(\kappa)]^N$ of Theorem 2.5 in Rotaru, Glineur, and Patrinos (*Mathematical Programming*, 2026, `arXiv:2406.17506v2`, eq. (2.9)) for all $N \ge 1$ and all hypoconvex ratios $\kappa = \mu / L \in (-\infty, 0)$.

## Main Theorems
1. **All-$N$, All-$\kappa < 0$, All-Schedule Tightness on $[1, \overline{\gamma L}_1(\kappa)]^N$ (Theorem 1):** Constructs an explicit closed-form rational Backward-Tight Exact 2-Markov Gram matrix $M^{\mathrm{2M}}(h, \kappa) \succ 0$ whose backward slacks vanish identically ($I_{j,i} \equiv 0$ for all $j > i$), whose forward slacks satisfy $I_{i,j} \ge 0$ (proved unconditionally by 2-step strong induction certified via a 930-numerator / 980-denominator-term all-positive-monomial multivariate polynomial certificate), and whose global-minimum attainment follows via Source Lemma 5.5 at $(x_N - g_N, 0, 0)$.
2. **Minimum-Dimension Bounds $d_{\min}(N, \kappa, h)$ on $(1, \overline{\gamma L}_1(\kappa)]^N$ (Theorem 2):**
   - $N = 1$: $d_{\min}(1, \kappa, h) = 2$ for $1 < h < \overline{\gamma L}_1(\kappa)$, and $d_{\min}(1, \kappa, \overline{\gamma L}_1(\kappa)) = 1$ at the upper endpoint via the 1D quadratic of Proposition 5.2.
   - $N = 2$: $d_{\min}(2, \kappa, h) = 2$ throughout $(1, \overline{\gamma L}_1(\kappa)]^2$ (certified by a 56,206-numerator / 57,024-denominator-term positive-monomial certificate).
   - $N \ge 3$: Universal corner-shift rank reduction proves $d_{\min}(N, \kappa, h) \le N$ across all $\kappa < 0$ (certified by 7 all-positive-monomial certificates split at $u = 12$), yielding $d_{\min}(3, \kappa, h) \in \{2, 3\}$ (with $d_{\min} = 2$ on constant schedules and $d_{\min} = 3$ on the 2D-impossible region).
3. **Mixed-Schedule Tightness & Infinite-Dimensional Obstruction (Theorem 3):**
   - Every short-then-long schedule in $(0, 1]^m \times (1, \overline{\gamma L}_1(\kappa)]^{N-m}$ is 100% tight.
   - Every schedule containing an adjacent long-then-short pair with $h_{i+1} < h_{\mathrm{crit}}(h_i, \kappa) = \frac{h_i(h_i - 1)(2 - \kappa h_i)}{2 - h_i - \kappa h_i}$ strictly breaks tightness in **every** finite- or infinite-dimensional Hilbert space (upgraded via compactness to a strict gap $\delta > 0$), witnessed at $\kappa = -1, h = (3/2, 1/2)$ by an explicit rank-2 rational PEP dual certificate with gain $+2307/740000$ over Theorem 2.5 (whereas selected pairs above $h_{\mathrm{crit}}$, such as $(6/5, 1/2)$ where $h_{\mathrm{crit}} = 48/125$, remain tight).

## Independent Verification

Pure Python 3 standard library (`int`, `fractions.Fraction`, exact quadratic-field arithmetic, sparse multivariate polynomials over $\mathbb{Z}$, zero floating-point operations):

```bash
./verify.sh
```

## Files
- `proof.pdf` — Complete mathematical proofs.
- `verify.py` — Standalone zero-float verifier.
- `prior-art.json` — Literature and prior-art record.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
