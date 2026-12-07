# Exact Stability Frontier, Relaxation–Reflection Coupling Law, Three-Operator Sharpness, Half-Golden-Ratio OGDA Maximizer, and Super-$\frac{1}{2L}$ $R$-Linear Convergence for Malitsky–Tam FRB Splitting

Exact algebraic Schur–Cohn and sum-of-squares (SOS) Lyapunov proofs and matching operator witnesses characterizing the **Forward–Reflected–Backward (FRB)** splitting algorithm of **Y. Malitsky and M. K. Tam** (*SIAM Journal on Optimization* 30(2):1451–1472, 2020; DOI [`10.1137/18M1207260`](https://doi.org/10.1137/18M1207260); [`arXiv:1808.04162v4`](https://arxiv.org/abs/1808.04162v4)).

## Main Results (`proof.pdf`)

1. **Lemma 2.1 — Exact Quadratic Schur–Cohn Identity:**
   $\mathcal{J}(D, P, Q) := (|D|^2 - |Q|^2)^2 - |P\bar{D} - \bar{P} Q|^2 = |D|^4(1 - |z_1|^2)(1 - |z_2|^2)|1 - z_1\bar{z}_2|^2$.
2. **Theorem 1 — Complete $(\rho, \theta, \lambda L)$ Classification for Relaxed Generalized FRB:**
   - **(a) Unique Coupling Law:** Every $(\rho, \theta) \in \mathbb{R}^2$ outside $\{(\rho, 1/\rho) : \rho \in (0, 2)\}$ — including naive uncoupled relaxation ($\theta = 1, \rho \neq 1$) and unrelaxed non-unit reflection ($\rho = 1, \theta \neq 1$) — admits zero positive uniform step-size bound, certified non-asymptotically on $A = g_{\mathrm{mid}} L J, B = L J$ and $A = N_{\{0\}}, B = 0$.
   - **(b) Global Weak Hilbert-Space Convergence Across All $\rho \in (0, 2)$:** Along $\theta = 1/\rho$, establishes global weak convergence for all $\rho \in (0, 2)$ and $0 < \lambda L < \frac{2 - \rho}{2}$ (extending Malitsky–Tam `arXiv:1808.04162v4` Theorem 4.3 at $\alpha = 0$ across the entire over-relaxation interval $\rho \in (1, 2)$ via a monotone-term-free Lyapunov functional, removing the redundant $\frac{1}{\rho L}$ cap, and proving boundary boundedness and $\sum(\|x_{k+1} - x_k\| - \|x_k - x_{k-1}\|)^2 < \infty$ at $\lambda L = \frac{2 - \rho}{2}$).
   - **(c) Full-Curve Sharpness Across All $\rho \in (0, 2)$:** On $A = \frac{\rho}{2-\rho} L J, B = L J$, yields the exact period-4 rotation orbit $z_1 = -i$ at $\lambda L = \frac{2 - \rho}{2}$ and exponential divergence for all $\lambda L > \frac{2 - \rho}{2}$ (generalizing Shehu 2026 from $\rho = 1$ to all $\rho \in (0, 2)$).
3. **Theorem 2 — Three-Operator FRB ($0 \in A + B + C$):**
   - **(a)** Global weak Hilbert-space convergence of coupled relaxed 3-operator FRB ($\rho \in (0, 2), \theta = 1/\rho$) on $2\lambda L_1 + \frac{1}{2}\lambda L_2 < 2 - \rho$ (absorbing constant $0$-Lipschitz $B \equiv b_0$ directly when $L_1 = L_2 = 0$).
   - **(b)** Complete pointwise sharpness of Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 5.2, $\rho = 1$) at every $(L_1, L_2) \neq (0, 0)$ via $A = -L_1 J, B = -L_1 J, C = \frac{L_2}{2}(I - J)$, with exact Jury polynomial $1 - s^2 - (s - 1)^2(2\lambda L_1 + 1)^2 < 0$ for $s > 1$ and exact period-4 orbit $z_1 = +i$ at $s = 1$.
   - **(c)** Explicit rational 2D cocoercive divergence witness and polynomial identity (2.4) at $L_1 = 0$ ($\lambda L_2 < 2(2 - \rho)$) for all $\rho \in (0, 2)$, separation from $A = 0$ symmetric gradients ($\lambda L_2 < \frac{2}{\rho}$, gap $\frac{2(\rho - 1)^2}{\rho}$), and the period-4 instability locus $\frac{2b}{2-\rho} + \frac{\rho}{2} c = 1$ of an explicit 2D witness family for $\rho \neq 1$.
4. **Theorem 3 — Exact $A = a I \ge 0$ / Generalized-OGDA Dichotomy & Half-Golden-Ratio Maximizer:**
   Over all scalar $A = a I$ ($a \ge 0$) and all normal linear $L$-Lipschitz monotone $B$ on $\mathbb{R}^d$ with $\ker(A + B) = \{0\}$, unrelaxed generalized FRB is asymptotically stable **if and only if** $\theta > \frac{1}{2}$ and $0 < \lambda L < u_{\mathrm{OG}}(\theta) = \frac{1}{\theta}\sqrt{\frac{2\theta - 1}{2\theta + 1}}$, uniquely maximized at half the golden ratio $\theta^* = \frac{1 + \sqrt{5}}{4} = \frac{\varphi}{2}$ with ceiling $u_{\mathrm{OG}}(\theta^*) = 2\varphi^{-5/2} = \sqrt{10\sqrt{5} - 22} > \frac{1}{\sqrt{3}}$.
5. **Theorem 4 — Weighted-Cross-Term SOS Lyapunov & Super-$\frac{1}{2L}$ Nonlinear $R$-Linear Convergence:**
   For arbitrary nonlinear $(A, B) \in \mathcal{M}_{\mu_A}(\mathcal{H}) \times \mathcal{M}_{\mu_B}^{\mathrm{Lip}(L)}(\mathcal{H})$ with $\mu := \mu_A + \mu_B > 0$ ($q = \mu/L$), an exact zero-slack 3-square SOS identity certifies $V_{k+1}(s) \le s^{-2} V_k(s)$ whenever $s > \max(1, 2u)$ satisfies $\Phi(s; u, q) := (1 + 2 q u - s^2) s(s - 2 u) - (s^2 - 1)^2 u^2 \ge 0$. Certifies global nonlinear $R$-linear convergence on the super-$\frac{1}{2L}$ interval $u \in [\frac{1}{2}, \frac{4+q}{8+q}]$ (approaching $\frac{1}{L}$ as $q \to \infty$) with rate $\frac{8+q}{8+3q}$, strictly dominates Malitsky–Tam (`arXiv:1808.04162v4`, Theorem 2.9) everywhere on $(0, \frac{1}{2L})$, and achieves $r = 1 - \frac{q}{2} + \frac{q^{3/2}}{2} + O(q^2)$ per forward evaluation.

## Zero-Dependency Exact Verification

All 180 verification checks run in pure Python 3 stdlib using exact `fractions.Fraction`, multivariate exact rational polynomials, and $\mathbb{Q}[\sqrt{5}]$ arithmetic with **zero floating-point operations**, **zero `assert` statements**, and **zero third-party dependencies**:

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, Schur–Cohn & SOS identities, operator witnesses, scope boundaries, and verified references.
- `verify.py` — Standalone zero-float exact rational/symbolic verification suite (180 checks).
- `prior-art.json` — Literature verification and explicit partial-overlap attribution record.
- `verify.sh` — Reproducible one-command verification runner (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
