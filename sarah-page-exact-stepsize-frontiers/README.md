# Exact Convex, PL, Nonconvex, and Epoch-Based Step-Size Frontiers for SARAH, L2S, and PAGE

This repository contains a self-contained mathematical proof (`proof.pdf`), a standalone zero-dependency exact symbolic verifier (`verify.py`, pure Python 3 standard library, zero floating-point operations, zero `assert` statements), and a structured prior-art record (`prior-art.json`) resolving exact nonlinear step-size stability frontiers, Polyak–Łojasiewicz (PL) linear convergence beyond $\eta = 1/L$, nonconvex $L$-smooth separation, and finite-$m$/infinite-$m$ epoch-based SARAH stability anchored to:

- **L. M. Nguyen, J. Liu, K. Scheinberg, and M. Takáč (2017)**, *"SARAH: A Novel Method for Machine Learning Problems Using Stochastic Recursive Gradient"*, **ICML 2017**, PMLR 70:2613–2621 (`arXiv:1703.00102`);
- **B. Li, M. Ma, and G. B. Giannakis (2020)**, *"On the Convergence of SARAH and Beyond"*, **AISTATS 2020**, PMLR 108:223–233 (`arXiv:1906.02351`, L2S);
- **Z. Li, H. Bao, X. Zhang, and P. Richtárik (2021)**, *"PAGE: A Simple and Optimal Probabilistic Gradient Estimator for Nonconvex Optimization"*, **ICML 2021**, PMLR 139:6286–6295 (`arXiv:2008.10898`).

## Summary of Main Results

1. **Theorem 1 (Exact Necessary & Sufficient Convex Step-Size Frontier of PAGE / L2S, $p = \frac{2}{3}$ Phase Transition, & Unbiased Shadow Iterate):**
   - Under individual $L$-smoothness and component convexity ($f_i \in \mathcal{F}_{0,L}(\mathcal{H})$), establishes the exact nonlinear Hilbert-space frontier
     $$h_{\mathrm{cvx}}^\star(p) = \frac{2 - 3p + 2\sqrt{2p(1-p)}}{2(1-p)} \in (1, 2) \quad (0 < p < \tfrac{2}{3}), \qquad h_{\mathrm{cvx}}^\star(p) = 2 \quad (\tfrac{2}{3} \le p \le 1),$$
     with closed-form distance-free $O(1/K)$ gradient decay, an exact unbiased shadow iterate $z_k := x_k - \frac{\eta}{p}(v_k - \nabla f(x_k))$ yielding $O(1/K)$ ergodic objective convergence and $\sup_k \mathbb{E}[\|x_k - x_\star\|^2] < \infty$, strict dominance over the exact 1D quadratic upper bound $h_{\mathrm{LSVRG}}^{\mathrm{quad}}(p) = 1 - \frac{3}{2}p + \sqrt{2p(1+p)}$ of lagged-snapshot L-SVRG (Kovalev, Horváth, & Richtárik, ALT 2020), and matching 1D $m$-active-of-$n$ quadratic necessity via Krein–Rutman strict PSD-cone positivity $M_{\mathrm{PAGE}}^2(\mathcal{K}\setminus\{0\}) \subset \operatorname{int}(\mathcal{K})$ plus the dense rational boundary family $p(m) = \frac{m^2}{m^2+2}$.
2. **Theorem 2 (Sharpened $h = \frac{1}{2}$ $\mu$-PL Contraction & First Global Super-$\frac{1}{L}$ $\mu$-PL Linear Convergence):**
   - Building on **Condat & Richtárik (`arXiv:2509.00737`)** — who established all-$(p, q)$ convex-component PL linear convergence for $\eta < 1/L$ (rate $\min\{q/4, p/3\}$ at $h = 1/2$) and $O((n+\kappa)\log(1/\varepsilon))$ complexity — provides an automatically nonnegative 3-term potential certified by 9 exact Bernstein certificates achieving $\rho_\star(p, q) = \frac{pq}{3p+4q}$ across all $(p, q) \in (0, 1]^2$ (strictly improving Condat–Richtárik on $q < p/4$, up to $4/3\times$), and proves the **first** global $\mu$-PL linear convergence across the entire super-$\frac{1}{L}$ frontier $0 < \eta L < h_{\mathrm{cvx}}^\star(p)$ (with 5 exact rational Schur certificates at $h \in \{1, \frac{5}{4}, \frac{3}{2}\}$ achieving up to $3.2\times \rho_{\mathrm{PAGE}}$ and $3.2\times$–$6.4\times \sup_{h < 1}\rho_{\mathrm{CR}}$).
3. **Theorem 3 (Exact Nonconvex $L$-Smooth Frontier on $(0, p_1] \cup [p_2, 1]$, Certified Rank-1 Intermediate Bound, Exact Constrained Witness Ceiling, & Infinite $\Theta(1/\sqrt{p})$ Separation):**
   - Identifies exact cubic transitions $p_1 \approx 0.646790$ ($p^3 - 5p^2 + 9p - 4 = 0$) and $p_2 \approx 0.933646$ ($p^3 - 4p^2 + 20p - 16 = 0$), proving **100% exact (necessary & sufficient)** nonconvex $L$-smooth frontiers $h_{\mathrm{nc}}^\star(p) = \sqrt{\frac{p}{1-p}}$ on $(0, p_1]$ and $h_{\mathrm{nc}}^\star(p) = 2$ on $[p_2, 1]$, a certified sufficient rank-1 intermediate bound $h_{\mathrm{rk1}}(p) = \frac{p\sqrt{4-p}}{2 - p - \sqrt{p(1-p)}}$ on $(p_1, p_2)$ (leaving the exact nonlinear threshold inside $[h_{\mathrm{rk1}}(p), h_{\mathrm{wit}}(p)]$ open), exact constrained $\bar{a} \in (0, 1]$ 1D signed-quadratic spectral witness ceiling $h_{\mathrm{wit}}(p)$ (with transitions at $p = \frac{2}{3}$ and $p = \frac{6}{7}$, including an explicit regression certificate at $p = \frac{9}{10}, h = \frac{19}{10}, \alpha = \frac{71}{50}$), strict all-$p$ dominance over Li et al. (ICML 2021, Theorem 1), and an infinite $\Theta(1/\sqrt{p})$ convex-vs-nonconvex separation.
4. **Theorem 4 (Exact Finite-$m$ and Infinite-$m$ Stability of Epoch-Based SARAH & Resolution of the $\eta \le \frac{1}{L}$ vs. $\eta < \frac{2}{L}$ Paradox):**
   - Proves exact closed-form finite-$m$ second-moment identities for all $h > 0$ (including $h = 1$ via suffix-product independence and exact $h = 2$ closed forms for both Last-Iterate and Random-Iterate SARAH), the exact infinite-epoch contraction law $\frac{(1-a)h}{2-h}$ on $(0, 2)$, exponential outer-epoch divergence for every $h > 1$ (explicitly $53/32 > 1$ and $103/96 > 1$ at $h = 2, a = 7/8, m = 2$; $a = 1$ for $h > 2$), exact $m = 2$ quadratic ceilings $h_{\mathrm{last}}^{\mathrm{quad}}(2) = \frac{7}{4} < h_{\mathrm{cvx}}^\star(\frac{1}{2}) = \frac{1}{2} + \sqrt{2} < h_{\mathrm{rand}}^{\mathrm{quad}}(2) = \frac{47}{24}$.

## Quick Verification

```bash
./verify.sh
```

Runs `python3 -I -O verify.py` (Python 3.10+ standard library only: `fractions.Fraction`, `math.comb`, `math.isqrt`, `sys`; zero floating-point operations, zero `assert` statements) and executes **733 exact symbolic checks**.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and honest scope caveats.
- `verify.py` — Standalone pure-stdlib exact rational/polynomial/Bernstein/Schur verifier (733 checks).
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `prior-art.json` — Structured five-angle prior-art and citation record.
- `LICENSE` — MIT License.
