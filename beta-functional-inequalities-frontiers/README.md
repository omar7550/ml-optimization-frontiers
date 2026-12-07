# Functional-Analytic Frontiers for Beta Sub-Gaussianity (Marchal–Arbel 2017)

Self-contained mathematical proofs and an exact pure-`Fraction` Python verifier analyzing the functional-analytic open problem posed by O. Marchal and J. Arbel (*Electronic Communications in Probability*, 22(54):1–14, 2017; DOI `10.1214/17-ECP92`, `arXiv:1705.00048v2`, Section 1).

## Summary of Results

1. **Theorem 1 — Universal Obstructions for Standard Log-Sobolev / Herbst Inequalities:**
   - For every bounded probability measure $\mu$ on $\mathbb{R}$ that is not strictly sub-Gaussian ($\sigma^2_{\mathrm{opt}}(\mu) > \operatorname{Var}(\mu)$)—and in particular for every asymmetric $\mathrm{Beta}(\alpha,\beta)$ ($\alpha \neq \beta$)—the optimal Euclidean Log-Sobolev constant satisfies $C_{\mathrm{LS}}^{\mathrm{Euc}}(\mu) \ge C_{\mathrm{exp}}(\mu) > \sigma^2_{\mathrm{opt}}(\mu)$ strictly.
   - For every symmetric $\mathrm{Beta}(\alpha,\alpha)$ ($\alpha > 0$), the Neumann-boundary cubic $g(x) = (x-\frac{1}{2}) - \frac{4}{3}(x-\frac{1}{2})^3$ yields the closed-form rational Poincaré obstruction $C_{\mathrm{LS}}^{\mathrm{Euc}}(\alpha,\alpha) \ge C_{\mathrm{P}}^{\mathrm{Euc}}(\alpha,\alpha) \ge \frac{3\alpha^2+9\alpha+5}{12\alpha(\alpha+1)(2\alpha+5)} > \sigma^2_{\mathrm{opt}}(\alpha,\alpha)$.
   - For the reversible Jacobi generator $L_{\alpha,\beta}$, the spectral gap $\lambda_1(\alpha,\beta) = \alpha+\beta$ prevents uniform-carré-du-champ Herbst bounds from reaching $\frac{1}{4(\alpha+\beta+1)}$.
2. **Theorem 2 — Tilted Stein/Kummer–Jacobi Herbst & Exact Symmetric/Asymmetric Dichotomy:**
   - Combining the Beta Stein/Kummer tilt identity $(\alpha+\beta)\psi'_{\alpha,\beta}(\lambda) = \lambda\,\mathbb{E}_{\mu_{\alpha,\beta}^{(\lambda)}}[X(1-X)]$ (Saumard 2019; Marchal & Arbel 2017) with the full-range symmetric Jacobi LSI $\rho_{\mathrm{LS}}(\alpha,\alpha) = 2\alpha$ (Mueller & Weissler 1982; Ivanisvili et al. 2022; Bakry–Gentil–Ledoux $\mathrm{CD}(2\alpha-1,2\alpha)$ for $\alpha \ge 1/2$) gives a 3-line proof of $\sigma^2_{\mathrm{opt}}(\mathrm{Beta}(\alpha,\alpha)) = \frac{1}{4(2\alpha+1)}$ for all $\alpha > 0$.
   - Conversely, for every asymmetric $\mathrm{Beta}(\alpha,\beta)$ ($\alpha \neq \beta$), $\rho_{\mathrm{LS}}(\alpha,\beta) < \alpha+\beta = \lambda_1(\alpha,\beta)$ strictly.
3. **Theorem 3 — Central-Interval Tent Domination & All-$\alpha > 0$ Symmetric Beta Talagrand $T_1$ Equality:**
   - Proves $f(X) - \mathbb{E}_\mu[f(X)] \preceq_{\mathrm{cx}} X - \mathbb{E}_\mu[X]$ for every $1$-Lipschitz $f$ and every symmetric log-concave or symmetric U-shaped law $\mu$ on $\mathbb{R}$, settling $c_{T_1}(\mathrm{Beta}(\alpha,\alpha)) = \sigma^2_{\mathrm{opt}}(\mathrm{Beta}(\alpha,\alpha)) = \frac{1}{4(2\alpha+1)}$ for all $\alpha > 0$.
4. **Theorem 4 — Exact Three-Phase Separation on $\mu_p$ and Smooth $C^\infty$ Density Lift:**
   - Establishes the exact three-phase hierarchy $0 < p_* < \frac{1}{6} < \frac{1}{4} \le \frac{1}{2}$ on $\mu_p = p\delta_0 + (1-2p)\delta_{1/2} + p\delta_1$ ($p_* \in (\frac{7749}{100000}, \frac{7750}{100000})$), proves the universal convex-order envelope $X_\nu - \frac{1}{2} \preceq_{\mathrm{cx}} X_{\mu_{\bar{p}}} - \frac{1}{2}$ on symmetric laws supported on $[0,1]$, and lifts $c_{T_1}(\rho) > \sigma^2_{\mathrm{opt}}(\rho)$ to strictly positive $C^\infty$ symmetric densities on $[0,1]$.

## Verification

Requires only Python 3 (standard library only: `fractions` and `sys`; zero floating-point arithmetic):

```bash
./verify.sh
```

Expected output: `Summary: 1478/1478 checks passed, 0 failed.`

## Files

- `proof.pdf` — Complete mathematical proofs, exact literature attribution, and open-scope caveats.
- `verify.py` — Standalone exact rational interval verifier (`1,478/1,478` passing checks).
- `prior-art.json` — Literature verification and overlap ledger.
- `verify.sh` — Reproducible verification entrypoint.
- `LICENSE` — MIT License.
