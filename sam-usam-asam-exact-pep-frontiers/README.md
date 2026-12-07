# Exact PEP Frontiers for SAM, USAM, ASAM, GD, and Extragradient

Self-contained exact-arithmetic monograph (`proof.pdf`), prior-art audit (`prior-art.json`), and zero-float pure-stdlib verification suite (`verify.py`, 1,551 exact checks) for Sharpness-Aware Minimization (`SAM`), Unnormalized `SAM` (`USAM`), Adaptive `SAM` (`ASAM`), Gradient Descent (`GD`), and Extragradient (`EG`).

## Highlights

- **Theorem 1 (`USAM` vs. `GD` vs. `EG` Spectral & Non-Quadratic $C^{1,1}$ PEP Frontiers):** Exact quadratic $K$-step contraction and strict three-way minimax ordering $\sigma_{\mathrm{EG}}^\star < (\sigma_{\mathrm{GD}}^\star)^2 < \sigma_{\mathrm{GD}}^\star < \sigma_{\mathrm{USAM}}^\star(\rho)$; exact three-regime non-quadratic `USAM` distance non-expansiveness collapse on $\mathcal{F}_{0,L}$ ($\eta_{\mathrm{nonexp}} = \frac{2}{L(1+L\rho)}$ on $[0,1]$, $\frac{3-L\rho}{2L}$ on $(1,3]$, $0$ for $L\rho > 3$) certified via rank-1 `LDL^T`; exact nonconvex $\mathcal{S}_L$ strict-ascent collapse at $L\rho > 1$; and exact 1D $C^{1,1}$ expansion of Chebyshev-optimal `EG` iff $\kappa > 2 + \sqrt{5}$.
- **Theorem 2 (Normalized `SAM` Limit-Cycle & Descent/Ascent Phase Diagrams):** Complete 5-regime 1D quadratic phase diagram and zero-hitting preimage set; exact $d$-D transverse Jacobian eigenvalues (independent of $\rho$) and unique top-mode period-2 stability; decaying-$\rho_k$ envelope vs. constant-$\rho$ floor; and exact 1-step descent/ascent threshold on $\mathcal{F}_{0,L}$ and $\mathcal{S}_L$.
- **Theorem 3 (Sharpness-Valley & Diagonal Linear Network Phase Diagrams):** Exact sharpness-reduction and escape frontiers on the quadratic-valley landscape $f(x, y) = \frac{1}{2}y^2x^2$ and exact imbalance-contraction hierarchy on the diagonal linear network $f(u, v) = \frac{1}{2}(uv - c)^2$.
- **Theorem 4 (`ASAM` Scale-Invariance & Axis-Vanishing Converse):** Exact surrogate/perturbation invariance vs. outer-Euclidean distortion vs. metric-matched trajectory invariance; exact $\Theta(M^2)$ sharpness blowup and $\Theta(M^6)$ loss explosion of `SAM` vs. $M$-invariance of `ASAM`; and exact axis-vanishing/sparse-minimum converse separating `SAM` strictly above `ASAM`.
- **Theorem 5 (Stochastic `SAM`/`m-SAM` Bias-Variance Frontier & Complete 20-Direction Separations):** Universal Hilbert-space minimax perturbation-alignment frontier for stochastic Normalized `SAM`; split-vs.-shared `USAM` variance, $C^{2,1}_M$ cubic bias, and $m$-`USAM` sharpness drift; and explicit pure-rational witnesses separating all 20/20 ordered pairs across `{SAM, USAM, ASAM, GD, EG}`.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

Requires only Python 3 (standard library only; zero floating-point arithmetic, zero external dependencies).

## License

MIT — see [LICENSE](./LICENSE).
