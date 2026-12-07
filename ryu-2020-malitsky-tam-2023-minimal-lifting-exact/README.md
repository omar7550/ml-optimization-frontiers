# Exact Stability Frontiers, Chiral Boundary Dichotomy, Even-$n$ Super-Over-Relaxation, and Tight OSPEP Contraction Separation for Ryu (2020) and Malitsky–Tam (2023) Minimal-Lifting Resolvent Splittings

Self-contained mathematical proofs and standalone pure-Python exact rational/quadratic-field/Sturm verifier analyzing minimal-lifting frugal resolvent splittings from:

- **E. K. Ryu**, *"Uniqueness of DRS as the 2 operator resolvent-splitting and impossibility of 3 operator resolvent-splitting"*, *Mathematical Programming* **182**(1–2):233–273, 2020 (DOI `10.1007/s10107-019-01403-1`, `arXiv:1802.07534`, Theorem 4, §4.1).
- **Y. Malitsky & M. K. Tam**, *"Resolvent splitting for sums of monotone operators with minimal lifting"*, *Mathematical Programming* **201**(1–2):231–262, 2023 (DOI `10.1007/s10107-022-01906-4`, `arXiv:2108.02897v2`, Lemma 4.2, Remark 4.4, Theorems 4.5 & 4.9).

## Main Results (`proof.pdf`)

1. **Theorem 1 (Hyperbolic Block-Relaxation Frontier, Universal Spectral-Divergence Converse, and Chiral Boundary Dichotomy):**
   - Builds on the weighted-matrix sufficiency criterion implied by Åkerman–Chenchene–Giselsson–Naldi (`arXiv:2504.10999`, Thm. 4.5 / Rem. 4.4) and Zelazo–Bürger (`arXiv:1408.2187`, Thm. III.3) to give the full real Hilbert-space weak-convergence extension across $\mathcal{R}_n$ (with coordinate supremum $\frac{n}{n-1}$, reaching $\frac{3}{2}$ for $n = 3$ with zero strong monotonicity).
   - **Spectral-divergence converse:** proves via an unreduced real symmetric tridiagonal Jacobi-matrix simplicity mechanism (Lemma 2.2) that every point outside $\overline{\mathcal{R}_n}$ admits 2D skew-symmetric linear operators with $\rho_{\mathrm{spec}}(T) > 1$.
   - **Chiral boundary dichotomy on Ryu's hyperbola $(2 - \theta_1)(2 - \theta_2) = 1$:** explicit 1D/2D period-2 cycles at $(1, 1)$ and on the entire upper branch $\theta_1 \in (1, \frac{3}{2})$, contrasted with complete absence of non-fixed unit-circle eigenvalues (giving instance-dependent $R$-linear convergence for all finite-dimensional linear maximally monotone triples) on the entire lower branch $\theta_1 \in (0, 1), \theta_2 \in (1, \frac{3}{2})$.

2. **Theorem 2 (Strongly Monotone Super-Over-Relaxation Spectral Converse & Sharp Even-$n$ Parity Dichotomy):**
   - Complementing sufficiency results of Bassett–Barkley (*Math. Program. Comput.* 2026), Bartz–Dao–Phan (`arXiv:1910.14185`, Cor. 5.9), and F. A. Simi & M. K. Tam (*Optimization* 75(8):2091–2116, 2026 [online 2025]), proves the universal 2D spectral-divergence converse whenever $\lambda_{\min}(\mathbf{Q}(\boldsymbol{\gamma}; \boldsymbol{\mu})) < 0$, the exact heterogeneous support characterization for $\gamma > 1$ / $\theta > 1$, and the sharp **even-$n$ threshold** $\gamma^*_{\mathrm{MT}}(2r, \mu) = 1 + \delta_{\mathrm{anti}}(2r, \mu)$ strictly inside the Schur-complement interlacing window $\big(\frac{\mu}{2\cos^2(\pi/(2n))},\, \frac{\mu}{2\cos^2(\pi/(2n-2))}\big)$ (exact $n = 4$ radical $\frac{5+4\mu-\sqrt{9+16\mu+8\mu^2}}{2}$, exact trailing spectrum $4\sin^2(m\pi/(n-1))$, strict concavity in $\mu > 0$ for every even $n = 2r \ge 4$, and strict monotonic decrease to $1 + \mu/2$).

3. **Theorem 3 (All-Parameter Exact Closed-Form 1-Step OSPEP Contraction Factors on $\mathcal{S}_{\mu, L}^3$):**
   - **Ryu (2020, $\theta = 1$):** exact $\mu$-independent 1-step Euclidean contraction factor $\rho_{\mathrm{Ryu}}(L)$ across all $0 < \mu < L$ with $\mu L \ge 1$ in every nonzero real Hilbert space, proved globally via reflected-resolvent elimination of $x_3$, positive-coefficient 3-minor certification over $\mathbb{Q}(L)[\sqrt{D_{\mathrm{Ryu}}(L)}]$, and Loewner monotonicity in $\mu$.
   - **Malitsky–Tam (2023, $n = 3$, $\gamma = 1$):** exact centered contraction factor $\rho_{\mathrm{MT3}}(L)$ on $\mathcal{S}_{1/L, L}^3$ for all $L > 1$ in every nonzero real Hilbert space, proved globally via upper-triangular complementary-slackness multipliers and exact Sturm root certification of all four scaled minors over $\mathbb{Q}[t]$ (plus four certified off-centered rational/radical $LDL^T$ points).

4. **Theorem 4 (Strict Global Dominance, $\kappa = 1$ Metric-Independent Separation, Fixed-$n$ Fiedler Expansion, and Certified Super-Over-Relaxation Acceleration):**
   - Proves $\rho_{\mathrm{Ryu}}(L) < \rho_{\mathrm{MT3}}(L)$ for every $L \ge 1$ ($\kappa = L^2 \ge 1$) via manifestly positive integer difference polynomials, with exact asymptotic speed-up ratio $\frac{1}{2 - \sqrt{2}} = 1 + \frac{\sqrt{2}}{2} \approx 1.7071\times$.
   - Proves metric-independent $\kappa = 1$ spectral separation ($\frac{5}{8} < \frac{1+\sqrt{3}}{4}$ at relaxation $1$; $\frac{5}{11} < \frac{1}{\sqrt{3}}$ at optimal super-over-relaxation), fixed-$(n, \gamma)$ large-$L$ Fiedler expansion $1 - \frac{4\gamma\sin^2(\pi/(2n))}{1+L} + O_{n,\gamma}((1+L)^{-2})$, and purely rational $LDL^T$ OSPEP certificates proving strict acceleration beyond classical $(0, 1]$ on nonlinear $\mathcal{S}_{\mu, L}^3$ for both Ryu ($\theta = \frac{6}{5}$) and Malitsky–Tam ($\gamma = \frac{7}{5}$).

## Verification

```bash
./verify.sh
```

`verify.py` imports **only `fractions.Fraction`** from the Python 3 standard library, with **zero `float`/`complex` literals or calls** and **zero `assert` statements** (safe under `python3 -I -O`), running **336 exact theorem/witness checks + 5,633 exact polynomial divisions** in under 1 second.

## Contents

- `proof.pdf` — Full self-contained proofs, honest scope caveats, and prior-art attributions.
- `verify.py` — Standalone exact rational / quadratic-field / Sturm machine verifier.
- `prior-art.json` — Structured 5-angle prior-art audit record (`PARTIAL_OVERLAP`).
- `verify.sh` — Reproducible entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
