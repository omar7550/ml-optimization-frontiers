# Exact Step-Size Frontiers, Bregman–Popov Separation, Strongly Convex Overshooting Acceleration, and Indefinite Exact Diffusion Phase Diagram for Generalized EXTRA

This repository contains a self-contained mathematical proof (`proof.pdf`), a standalone zero-dependency exact verifier (`verify.py`, pure Python 3 standard library, zero `assert` statements, exact `Fraction`/`Q(sqrt(D))`/Bernstein/`LDL^T` arithmetic), and a structured prior-art record (`prior-art.json`) resolving Assumption 1's $\widetilde{W} \succ 0$ and $\widetilde{W} \preceq \frac{I+W}{2}$ restrictions, **Remark 2** (*"Acceleration by overshooting $\widetilde{W}$"*), and **Remark 3** (*"Step size optimization"*) of:

> **W. Shi, Q. Ling, G. Wu, and W. Yin (2015)**, *"EXTRA: An Exact First-Order Algorithm for Decentralized Consensus Optimization"*, *SIAM Journal on Optimization* **25**(2):944–966, DOI `10.1137/14096668X` (`arXiv:1404.6264v4`).

## Summary of Main Results

1. **Theorem 1 (Complete Exact $\mathcal{C}_{1/L}$ Step-Size Frontier of Generalized EXTRA on $\mathcal{T}_{\mathrm{Schur}} = \{-1 \le \lambda < \tilde{\lambda} < 1\}$):**
   - Exact phase-transition parabola $\Gamma(\lambda, \tilde{\lambda}) = (\tilde{\lambda} - \lambda)^2 + 4\lambda - 12\tilde{\lambda} + 8 = 0$ partitioning $\mathcal{T}_{\mathrm{Schur}}$ into:
     - **Regime I ($\Gamma \ge 0$, covering every indefinite $\tilde{\lambda} \le 0$ down to $-1$, every under-relaxed and canonical matrix, and an explicit overshot band):** exact frontier $h_{\mathcal{C}_{1/L}} = 1 + \frac{\lambda + \tilde{\lambda}}{2}$, certified by an explicit rational $2 \times 2$ Lyapunov $P_{\mathrm{I}} \succ 0$ and matched by 1D homogeneous quadratics under the prescribed EXTRA initialization (via $p(m) = \tilde{\lambda} - \lambda > 0$).
     - **Regime II ($\Gamma < 0$, heavily overshot):** exact frontier $h_{\mathcal{C}_{1/L}} = \frac{2(1 - \tilde{\lambda})(2s - 3 - \lambda)}{(2 - s)^2}$ ($s = \sqrt{2 + \lambda + \tilde{\lambda}}$), certified by closed-form $P_{\mathrm{II}} \succ 0$ and matched (for $\dim\mathcal{H} \ge 2$) by explicit 2D rotated $\frac{1}{L}$-cocoercive operators.
   - **Exact Bipartite Optimal Overshooting on $\mathcal{C}_{1/L}$:** $\theta_\star(-1) = 6 - 3\sqrt{3} \approx 0.80385$ achieves $h_{\mathcal{C}_{1/L}}^\star(-1) = 12\sqrt{3} - 20 \approx 0.78461$ (**+56.92%** above Li–Yan's $\frac{1}{2}$).
2. **Theorem 2 (Exact Bregman–Popov Lyapunov, Strict $\nabla\mathcal{F}_{0,L}$-vs-$\mathcal{C}_{1/L}$ Separation, & Network-Uniform Multi-Mode Popov Frontier):**
   - **(a)** Single-mode SOS Popov closure up to $1 + \frac{\lambda + \tilde{\lambda}}{2}$ throughout $\mathcal{T}_{\mathrm{Schur}}$, establishing unbounded separation $h_{\nabla\mathcal{F}_{0,L}} / h_{\mathcal{C}_{1/L}} \to +\infty$ as $\tilde{\lambda} \to 1^-$ (for $\dim\mathcal{H} \ge 2$).
   - **(b)** Network-uniform multi-mode Popov frontier (uniform scalar weight $\eta = \frac{2-\theta}{\theta}$) certifying global convergence across arbitrary connected $n$-node networks with $\operatorname{spec}(W|_{\mathbf{1}^\perp}) \subseteq [\underline{\lambda}, 1)$ up to $\theta_{\mathrm{unif}}(-1) \approx 0.88819$ (**+77.64%** over Li–Yan) and $\theta_{\mathrm{unif}}(0) \approx 0.97305$ (**+18.92%** over Li–Yan).
   - **(c)** Exact slow-mode dynamic-term asymptotic limit $\frac{1-s}{\theta s^2}[2(1-\theta) + \theta(1-\eta)s]$ (plus exact 3-term SOS witness at $(\theta, \eta, h) = (\frac{1}{2}, 4, \frac{1}{40})$) and universal EXTRA upper bound $\sup_{\theta \in (0, 1)} h_{\mathrm{EXTRA}}(\underline{\lambda}, \theta) \le \frac{3 + \underline{\lambda}}{2} < 2$.
3. **Theorem 3 (Analytical Resolution of Shi–Ling–Wu–Yin Remark 2 — Strongly Convex Overshooting Acceleration):**
   - Exact universal worst-case Q-linear lower bound $\rho \ge \max\{\rho_\star(\underline{\lambda}, \tilde{\lambda}_{\min}, q), \sqrt{\max(0, \tilde{\lambda}_2 - q h)}\}$ (for attained $\underline{\lambda}, \lambda_2$) with $\frac{\partial \rho_\star}{\partial \theta} < 0$.
   - Zero-gap attainment of $\rho_\star(\theta)$ via nonstrict KYP + observability-enforced strict $P_{\rho_\star, i} \succ 0$ + $8 \times 8$ bivariate Bernstein semidefiniteness (canonical $\theta = \frac{1}{2}$ vs. Shi–Ling–Wu–Yin's $\theta = \frac{3}{5}$ / $\frac{1.5I+W}{2.5}$ and $\theta = \frac{7}{10}$), plus a certified **step-size-optimized slow-mode reversal** on $[0, \frac{4}{5}], q = \frac{1}{20}$ showing $\theta \in [\frac{9}{10}, 1)$ strictly degrades the optimal Q-linear rate below the certified $\theta = \frac{1}{2}$ rate $\frac{943}{1000}$.
4. **Theorem 4 (Complete Exact Phase Diagram of Generalized Exact Diffusion / NIDS vs. Generalized EXTRA):**
   - Single diagonal Lyapunov $P_{\mathrm{ED}} = \operatorname{diag}(1, \frac{2}{u^2(2 - u^2)})$ proves full centralized $\alpha L < 2$ on all $\mathcal{C}_{1/L}(\mathcal{H})$ across all $-1 \le \lambda < \tilde{\lambda} \le \frac{2 + \lambda}{3}$ (covering all indefinite $\tilde{\lambda} \in (-1, 0)$, singular $\tilde{\lambda} = 0$, canonical, and overshot matrices up to the exact sharp breakpoint $\theta = \frac{2}{3}$, beyond which Exact Diffusion strictly drops below $2$), with exact discriminant factorization and SOS margin explaining indefinite-$\widetilde{W}$ immunity.

## Quick Verification

```bash
./verify.sh
```

Runs `python3 -I -O verify.py` (Python 3.10+ standard library only: `fractions.Fraction`, `math.comb`, `math.isqrt`, `sys`, `time`; zero `assert` statements; zero floating-point operations in any mathematical check) and executes **185 exact checks**.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and honest scope caveats.
- `verify.py` — Standalone pure-stdlib exact verifier (185 checks).
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `prior-art.json` — Structured five-angle prior-art and citation record.
- `LICENSE` — MIT License.
