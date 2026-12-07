# Interior-Point & Self-Concordant Barrier Newton Exact PEP Frontiers

Exact zero-float Performance Estimation Problem (PEP) and self-concordant barrier Newton frontiers for standard $\mathcal{SC}_2$ functions and $\nu$-self-concordant barriers, anchored to Nesterov & Nemirovskii (1994) and Boyd & Vandenberghe (2004).

## Main Results (`proof.pdf`)

1. **Theorem 1 — Exact Self-Concordant Newton Decrement & Complete Step-Size Phase Diagram:** Establishes exact closed-form 1D contraction curves $\Lambda_{\mathrm{under}}(\lambda, s)$ and $\Lambda_{\mathrm{over}}(\lambda, s)$ over $\mathcal{SC}_2(\mathbb{R})$, exact global monotonicity thresholds ($\lambda_{\mathrm{mon}}^{\mathrm{FN}} \approx 0.683802624336$, $\lambda_{\mathrm{multid}}^{\mathrm{DN}}$, $\lambda_{\mathrm{cross}}^{\mathrm{univ}}$, $\lambda_{\mathrm{1D}}^{\mathrm{FN}} \approx 0.728163201332$, $\lambda_{\mathrm{cross}}^{\mathrm{1D}}$), and the exact optimal objective-descent damping law $\alpha_{\mathrm{dec}}^*(\lambda) = \frac{2(\sqrt{1+\lambda^3}-1)}{\lambda^3}$.
2. **Theorem 2 — Exact Central-Path Predictor–Corrector, Short-Step vs. Long-Step, & Finite-$\nu$ Dikin Exit Frontiers:** Certifies exact short-step and predictor–corrector contraction envelopes, exact critical step-size roots ($u^*$, $\beta^*$, $\delta_\infty^*$, $s_{\mathrm{mon}}^{\mathrm{exp}}$, $u_{\mathrm{crit}}^{\mathrm{DN}}$, $u_{\mathrm{crit}}^{\mathrm{FN}}$), and explicit paraboloid-cap $\nu$-barrier domain-exit witnesses across finite $\nu$.
3. **Theorem 3 — Sharp Self-Concordance Breakdown & Logistic Divergence Bifurcation:** Constructs exact $p$-barrier Dikin collapse witnesses ($p = 3$ at $\lambda = \frac{3}{8}$) and exact logistic-loss Newton divergence bifurcations (certified at $e^{x_0/2} = 12$).
4. **Theorem 4 — Exact Inexact Self-Concordant Newton Frontiers:** Proves the universal relative-residual contraction frontier $\eta_{\mathrm{crit}}^{\mathrm{univ}}(\lambda)$, exact 1D contraction threshold $\eta_{\mathrm{crit}}^{\mathrm{1D}}(\lambda)$, exact $2 \times 2$ PSD Gram-certified observed-damping descent bound $\omega(\sqrt{1-\eta^2}\lambda)$ strictly dominating a-priori damping, and exact descent breakdown at $\eta = 1$.
5. **Theorem 5 — Exact Affine Invariance & Multi-Way Bidirectional Pure-Rational Separations:** Certifies exact sheared-matrix affine invariance alongside four infinite pure-rational families separating Damped Barrier Newton, Full Barrier Newton, Dikin Primal Affine Scaling, and Euclidean Barrier Gradient Descent (including exact $\Theta(\kappa)$ anisotropy collapse and a reverse exponential $\Theta(M/\log M)$ Babylonian-GD separation).

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

The standalone verifier [`verify.py`](verify.py) uses only the Python 3 standard library (`fractions.Fraction` and exact quadratic-field arithmetic, zero floats, zero `assert`, zero `/` or `**` operators) and executes **846 exact checks** cleanly under `python3 -B -I -O -W error`.

## Files

- `proof.pdf` — Complete self-contained mathematical paper
- `verify.py` — Standalone zero-float exact rational & `LDL^T` verifier
- `verify.sh` — Reproducible verification entry point
- `prior-art.json` — Five-venue prior-art audit and claim-level novelty classification
- `CHECKSUMS.sha256` — SHA-256 digests of all module files
- `LICENSE` — MIT License
