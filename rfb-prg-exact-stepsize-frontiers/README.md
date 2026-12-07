# Exact Step-Size Frontiers, Coupled Over-Relaxation, Three-Operator Semi-RFB Simplex, and Super-$1/(2L)$ Strongly Monotone $R$-Linear Convergence for Malitsky PRG and Cevher–Vũ RFB

This repository contains the complete analytical proof ([`proof.pdf`](proof.pdf)), prior-art record ([`prior-art.json`](prior-art.json)), and zero-dependency exact-rational / symbolic-polynomial companion verifier ([`verify.py`](verify.py)) for **Malitsky's Projected Reflected Gradient (PRG)** (*SIOPT* **25**(1):502–520, 2015, Theorems 3.2–3.3) and **Cevher–Vũ's Reflected Forward–Backward (RFB) & Semi-RFB** (*Set-Valued Var. Anal.* **29**:163–174, 2021, Theorems 2.1 & 3.3).

## Main Results

1. **Closing the 11-Year $(\sqrt{2}-1, 1/2)$ Convergence Gap & Coupled Relaxation Law (Theorem 1):** Parameter-free single-square Lyapunov proof certifying weak Hilbert-space convergence plus $O(1/K)$ best-iterate and ergodic gap rates for both PRG and RFB up to $\lambda L < \frac{1}{2}$ (matched for general RFB in $\dim \ge 2$ via $A = L J$, crediting Shehu `arXiv:2609.18373`), together with the exact coupled-relaxation law $\theta = 1/\rho$ giving global nonlinear convergence up to $\lambda L < \frac{2-\rho}{2}$ across $\rho \in [\frac{1}{2}, 2)$.
2. **Exact Sharp Cocoercive RFB/PRG Frontier $\lambda L < \frac{2}{3}$ (Theorem 2):** Closed-form 5-vector Lyapunov proof with exact rational $LDL^\top$ pivots and deflated Bernstein certification establishing global weak convergence up to $\lambda L < \frac{2}{3}$ ($+33.33\%$ over Cevher–Vũ Theorem 2.1(1) and beyond Wang–Xia–Cai `arXiv:2509.22032`'s $2/5$), matched in 1D by $A = 0, B = L I$.
3. **Exact Sharp Three-Operator Semi-RFB Simplex $2\lambda L_1 + \frac{1}{2}\lambda L_2 < 1$ (Theorem 3):** Closed-form three-square Lyapunov proof achieving simplex area $\frac{1}{2}$ — an exact $\frac{5}{2}(\sqrt{2}+1) \approx 6.0355\times$ enlargement over Cevher–Vũ Theorem 3.3 and Qin–Gibali–Zhang–Tang (`arXiv:2511.14050`)'s $\frac{\sqrt{2}-1}{5}$ triangle, matched pointwise for general 3-RFB in $\dim \ge 2$ via Cohn–Jury.
4. **Closed $q_A^\star = 3$ Unbounded-Stepsize Phase Transition & Super-$1/(2L)$ $R$-Linear Convergence (Theorem 4):** Proves global $R$-linear convergence for **every** finite $\lambda > 0$ at and above $q_A = \mu_A/L \ge 3$ (closing $q_A = 3$ via exact two-step contraction), vs. a finite step-size threshold bounded above by $\frac{2}{3-q_A}$ for $0 \le q_A < 3$ and maximal $\lambda L < \frac{2}{3}$ for Case B ($B$ strongly monotone); plus closed-form Bernstein-certified global nonlinear $R$-linear convergence at and strictly beyond $\lambda L = \frac{1}{2}$ for both Case A (all $q_A > 0$) and Case B (all $q_B \in (0, 1]$, breaking Malitsky Theorem 3.3's $\sqrt{2}-1$ ceiling).

## Reproduction

Requires Python 3.10+ (standard library only, exact `fractions.Fraction`, sparse multivariate $\mathbb{Q}[\cdot]$ polynomial ring `MPoly`, and $\mathbb{Q}(\sqrt{2})$ arithmetic; zero floating-point operations, zero `assert` statements):

```bash
./verify.sh
```

Expected output: all Sections 0–4 (including 33 fail-closed negative controls and full coefficientwise multivariate polynomial identities) passing with exit code `0`.

## License

MIT — see [`LICENSE`](LICENSE).
