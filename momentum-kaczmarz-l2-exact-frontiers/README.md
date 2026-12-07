# Momentum Randomized Kaczmarz and Sketch-and-Project: Exact $L^2$ Stability Frontier, Zero-Slack Spectral Obstruction, Batch-Size-1 $\sqrt{\kappa}$ Acceleration, and Universal Anisotropy Law

This repository contains a self-contained mathematical proof ([`proof.pdf`](proof.pdf)), a pure-stdlib exact rational machine verifier ([`verify.py`](verify.py)), and a literature record ([`prior-art.json`](prior-art.json)) addressing the $L^2$ convergence and acceleration open problem of **Loizou & Richtárik** (*Comput. Optim. Appl.* **77**(3):653–710, 2020; `doi:10.1007/s10589-020-00220-z`; `arXiv:1712.09677v2`, Section 4.1) for heavy-ball momentum Randomized Kaczmarz (`mRK`) and sketch-and-project (`mSGD` / `mSN` / `mSPP` / `mSDSA`).

## Main Results

1. **Theorem 1 (Exact Universal $L^2$ Stability Region $\mathcal{D}_\diamond \cup \mathcal{E}_+$ & Certified Diamond Linear Rate):**
   Upgrades Loizou & Richtárik Theorem 1 from $\beta < O(\lambda_{\min}^+)$ to the entire dimension- and condition-number-free open symmetric diamond $\mathcal{D}_\diamond = \{|\beta| < 1,\, 0 < \omega < 2(1 - |\beta|)\}$ with a closed-form certified $\Omega(\lambda)$ linear contraction factor $1 - r_*(\omega, \beta, \lambda)$ (also upgrading their $O(1/k)$ Cesàro Theorem 3 to global $L^2$ linear convergence); proves strict per-instance stability ($\rho_{L^2} < 1$) on the positive-momentum edge $\mathcal{E}_+ = \{(2(1-\beta), \beta) : 0 < \beta < 1\}$ (with Bernoulli rates degrading to $1 - \frac{8\beta}{1+\beta}\lambda^2 + O(\lambda^3)$); and gives sharp non-convergence/divergence converses everywhere outside $\mathcal{D}_\diamond \cup \mathcal{E}_+$.
2. **Theorem 2 (Zero-Slack Spectral-Class & Isotropic-Frame Impossibility):**
   Proves the unconditional spectral-radius collapse $\rho(\mathcal{T}(\omega, \beta)) = \rho(M_3(\omega, \beta, \lambda))$ on every isotropic system $H = \lambda I_V$ (both orthogonal bases and non-orthogonal tight frames), establishes the exact algebraic strict inequality $\rho_{L^2}(\omega, \beta) > \max\{|\beta|, 1 - \lambda\}$ for every $\lambda \in (0, 1)$, $\omega \neq 0$, and $\beta \in (-1, 1) \setminus \{0\}$ with strict excitation from every nonzero start (including $x_1 = x_0 \neq x_*$), and gives an explicit 2-coordinate independent-Bernoulli construction matching arbitrary prescribed $(\lambda_{\min}^+, \lambda_{\max})$ endpoints.
3. **Theorem 3 (All-Dimension Exact $S_d$-Symmetry Reduction & Non-Asymptotic Batch-Size-1 $\sqrt{\kappa}$ $L^2$ Acceleration):**
   Reduces the full $d(2d+1)$-dimensional second-moment operator on the $d$-row equiangular system $A_c x = b$ to an exact $6 \times 6$ matrix $M_6(d, c, \omega, \beta)$ for all $d \ge 2$; certifies globally across all $d \ge 2$ and all $c \in [\frac{3}{4}, 1)$ (via a single unsplit 2,385-coefficient rational 2D Bernstein Liénard–Chipart certificate) that batch-size-1 `mRK` at $\omega = 1$, $\beta = 1 - \frac{5}{4}\sqrt{1 - c}$ achieves the spectral-gap lower bound $1 - \rho_{L^2} > \frac{\sqrt{1 - c}}{d} \ge \frac{\sqrt{3}}{2\sqrt{d\kappa}}$ and speedup $> \frac{1}{2\sqrt{1 - c}} > \frac{1}{2}\sqrt{\kappa / d}$ over plain RK (operating strictly outside the universal diamond for $c > \frac{21}{25}$); and derives the exact super-universal boundary, biquadratic singular-perturbation law, cubic optimum, and universal large-$d$ constant $C_0(\omega) = \frac{4\sqrt{4 - \omega}}{3\sqrt{3}}$ within $\beta = 1 - g t$.
4. **Theorem 4 (Universal First-Order $L^2$ Acceleration Law at $\omega = 1$ & Exact Isotropic-Block Dichotomy):**
   Proves for every consistent sketch-and-project system with $\rho_0 := \rho(\mathcal{S}_0) \in (0, 1)$ that the dominant plain-RK eigenspace $\mathcal{E}_{\rho_0}$ has a negative-semidefinite symmetric Kato perturbation matrix
   $$K(X, X) = -\frac{2}{\rho_0}\Big(\operatorname{tr}(S X^2)\,\mathbb{E}\big[\|(I_V - P_S) X P_S\|_F^2\big] + \operatorname{Var}_{X^2}(S)\Big) \le 0,$$
   implying that for every irreducible anisotropic consistent linear system ($\lambda_{\min}^+(H) < \lambda_{\max}(H)$), fixed-parameter `mRK` at $\omega = 1$ and sufficiently small $\beta > 0$ strictly beats unrelaxed plain RK ($\omega = 1, \beta = 0$) in $L^2$.

## Reproducing All Checks

Requires only Python 3.10+ standard library (zero third-party packages, zero floats, zero `assert` statements):

```bash
./verify.sh
```

Expected output ends with:

```text
VERIFICATION SUMMARY: 862 passed, 0 failed
```

## License

MIT License (see [`LICENSE`](LICENSE)).
