# Exact Double-Inertial Forward–Backward Frontiers, Super-$2/L$ Peaks ($9/4$ & $8/3$), and Strong-Monotonicity Dominance Reversal for Lorenz–Pock (2015) and Moudafi–Oliny (2003)

Self-contained mathematical proofs and an exact, zero-float, pure-stdlib Python verifier resolving four exact stability, sharpness, contraction, and comparison questions for two-parameter Double-Inertial Forward–Backward (DiFB) splitting on maximally monotone + cocoercive inclusions $0 \in A(x) + B(x)$:

- **Primary anchors:**
  - D. A. Lorenz & T. Pock, *An Inertial Forward–Backward Algorithm for Monotone Inclusions*, *J. Math. Imaging Vis.* **51**(2):311–325, 2015 (`DOI:10.1007/s10851-014-0523-2`, `arXiv:1403.3522v2`).
  - A. Moudafi & M. Oliny, *Convergence of a splitting inertial proximal method for monotone operators*, *J. Comput. Appl. Math.* **155**(2):447–454, 2003 (`DOI:10.1016/S0377-0427(02)00906-8`).

## Main Results (`proof.pdf`)

1. **Theorem 1 — Unified Two-Branch Frontier, Fourth-Power Ridge Coercivity, and Super-$2/L$ Barrier Breaking:**
   For every $\alpha \in (-1, 1/3)$ and $\beta \in \mathbb{R}$, establishes weak Hilbert-space convergence on $0 < \gamma L < c_{\mathrm{Lyap}}(\alpha, \beta) := \min\!\bigl(\frac{2(1 - 3\alpha)}{(1 - \beta)^2}, \frac{2(1 + \alpha)}{(1 + \beta)^2}\bigr)$ via an explicit three-term quadratic Lyapunov functional with exact fourth-power coercivity determinant identity along the ridge $\beta^*(\alpha)$ and direct coercivity on $|\beta| \ge 1$. Negative inertia breaks the classical $\gamma L < 2$ ceiling globally, reaching $\gamma L = 9/4$ for Lorenz–Pock ($\beta = \alpha = -1/3$) and uniquely peaking at $\gamma L = 8/3$ for DiFB at $(\alpha^*, \beta^*) = (-2/3, -1/2)$, enlarging Lorenz–Pock preconditioned primal–dual splitting by factors $9/8$ and $4/3$.
2. **Theorem 2 — Complete Analytical Sharpness & Exact Boundary Convergence Dichotomy:**
   Establishes exact analytical sharpness of Branch 1 everywhere it is active via an explicit 2D skew-linear operator family and exact Jury expansion, classifies the full $(\alpha, \gamma L)$-plane for both Moudafi–Oliny and Lorenz–Pock (including the $\alpha = -1$ parity split and the $c = 0$ iPPA slice), and proves global weak convergence on the entire strict Branch-1 boundary (Landau–Kolmogorov rank-1 telescoping) and at **both** crossing endpoints $\beta \in \{\beta^*(\alpha), \beta^{**}(\alpha)\}$ ($\alpha \neq 0$, including the $8/3$ peak) via cocoercivity-slack bilateral-limit telescoping, contrasting with period-2 non-convergence on the negative-inertia Moudafi–Oliny boundary.
3. **Theorem 3 — Strongly Monotone Moudafi–Oliny Exact Two-Branch Frontier & Closed-Form Contraction Factor:**
   On $\mathcal{M}_\mu(\mathcal{H}) \times \mathcal{C}_{1/L}(\mathcal{H})$ ($\tau = \gamma\mu > 0$), establishes the exact $C^1$-smooth two-branch stability frontier $c_{\mathrm{MO}}(\alpha, \tau)$ (uniquely maximized at $\alpha = 2\tau/9$ with peak $2 + \frac{4}{3}\tau$), the exact closed-form rank-1 skew-branch contraction factor $r_{\mathrm{MO}}^{\mathrm{skew}}(\alpha, \tau, c)$ with zero-slack 2D witness, and global optimality of $\alpha^*_{\mathrm{MO}}(\tau, c) > 0$ over all $\alpha \in \mathbb{R}$, strictly accelerating unaccelerated forward–backward for every $\tau > 0, c \in [0, 2)$.
4. **Theorem 4 — Exact Strong-Monotonicity Dominance Reversal & Real-Branch LP-iFB Certification:**
   Whereas Lorenz–Pock strictly dominates Moudafi–Oliny for every $\alpha \in (-1, 1/3) \setminus \{0\}$ at $\tau = 0$, for every $\tau > 0$ Moudafi–Oliny strictly overtakes and dominates Lorenz–Pock at positive inertia (gap $\ge \frac{\tau(21 + 16\tau)}{3(9 + 4\tau)} > 0$ at $\alpha = 2\tau/9$, reaching $+50\%$ at $\tau = 1, \alpha = 1/2$), while Lorenz–Pock retains strict dominance at negative inertia (globally certified at $\alpha = -1/3$ to linear convergence on $0 < c < \frac{9}{4} + \frac{3}{2}\tau$), alongside exact real-branch global certification of the 1D LP-iFB ceiling (including strong convergence at the equality threshold via an exact Bézout identity).

## Prior-Art Context (`prior-art.json`)

This work builds on Moudafi & Oliny (2003), Lorenz & Pock (2015), and F. Roldán & C. Vega (`arXiv:2412.02045v1`, Algorithm 2.3 and §5.1 eq. (5.2); *JOTA* 2025, `DOI:10.1007/s10957-025-02694-5`), who analyzed the two-extrapolation recurrence for $\alpha_n, \beta_n \in [0, 1]$ (covering the strict positive-inertia Moudafi–Oliny interior at $\beta = 0$ and the Branch-1 interior restricted to $\alpha, \beta \in [0, 1]$). See `prior-art.json` for the complete attribution breakdown.

## Verification

Run the standalone pure-stdlib exact verifier (Python 3.10+, zero third-party dependencies, zero floating-point arithmetic, zero `assert` statements):

```bash
./verify.sh
```

`verify.py` executes **2,539 exact rational, algebraic, interval, and $LDL^\top$ checks** under `python3 -I -O`.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and all supporting lemmas.
- `verify.py` — Standalone exact rational/interval/SOS/Schur–Cohn verifier (2,539 checks).
- `prior-art.json` — Literature survey and prior-art attribution record.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
