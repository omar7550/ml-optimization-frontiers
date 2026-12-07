# Exact Performance Estimation, Null-Step and Serious-Step Phase Transitions, Memory-Truncation Sharpness, Bidirectional Separations, Inexact-Oracle Thresholds, and Smooth Adaptation for Proximal Bundle, Kelley Cutting-Plane, and Subgradient Methods

Self-contained mathematical proofs (`proof.pdf`), structured prior-art survey (`prior-art.json`), and a pure-stdlib zero-float rational verifier (`verify.py`, 2,710 exact checks across eight sections) establishing exact Performance Estimation Problem (PEP) frontiers and sharp algorithmic separations across the **Proximal Bundle Method (`PBM`)**, **Kelley's Cutting-Plane Method (`KCP`)**, and the **Subgradient Method (`SM`)**.

## Headline Results

1. **Theorem 1 — Exact 4-Regime Null-Step PEP Frontier, Universal 5/2 Collapse, Serious-Step Parallelogram Frontiers, & Exact $\beta$-Phase Transitions (`PARTIAL_OVERLAP`):**
   - Exact continuous 4-regime 1-update model-update PEP frontier $\Phi_{\mathrm{null}}(\tau; \beta)$ over arbitrary valid lower models on $\mathcal{C}_{0, M}(\mathcal{H})$ with exact phase transition at $\beta_c = \frac{1}{2}$ (Regimes I–II govern center-cut `PBM` where $\tau \le \frac{1}{2}$, $4\times$ sharper than $\frac{(1-\beta)^2}{8}\tau^2$ as $\tau \to 0^+$).
   - Universal 1-update collapse $\tilde{v}_1 \le \frac{5M^2}{2\rho}$ over arbitrary valid initial lower models, telescoping logarithmic potential $\Psi(u) = \frac{1}{u} - \ln u$ with exact ceiling first-passage bound, sharp piecewise serious-step bound on $\mathcal{C}_{0,M}$, exact contraction $\Delta_{k+1} \le (1 - \frac{2\beta\mu}{2\mu+\rho})\Delta_k$ on $\mathcal{C}_\mu$ ($2\times$ sharper than Díaz–Grimmer and $8\times$ sharper than Lin–Zhang for $\rho \gg \mu$), and exact upper-bound minimizer $\beta^\star = \frac{1}{3}$ ($C(\frac{1}{3}) = \frac{27}{4}$).
2. **Theorem 2 — Memory-Truncation Sharpness (`PARTIAL_OVERLAP`):**
   - Exact 1-cut `PBM` = `SM` identity when the 1-cut model is the center cut $\ell_{\hat{x}_k}$ plus exact $x_0 = \frac{1+\beta}{2}\frac{M}{\rho}$ cycling threshold; exact 2-cut vs. full-memory equivalence regimes; minimal $(K=2, d=1)$ all-$\beta \in (0, 1)$ separation ($\frac{5\beta^2}{8(2+\beta)}$ vs. $0$) and 2D Pythagorean 3-facet cone separation ($\frac{24531}{438500}$ vs. $0$).
3. **Theorem 3 — Kelley Stabilization Threshold & Bidirectional Separations (`PARTIAL_OVERLAP`):**
   - Exact zero-gap universal proximal-stabilization threshold $\rho_{\mathrm{stab}} = \frac{L}{2(1-\beta)}$ on $\mathcal{F}_{0, L}(\mathcal{H})$ (zero null steps ever iff $\rho \ge \rho_{\mathrm{stab}}$); explicit box-constrained hypercube witness $f_d \in \mathcal{C}_{0,1}(\mathbb{R}^{d+1})$ where `KCP` takes $2^d$ zero-progress vertex steps while box-projected `PBM`/`SM` reach $f_d = 0$ in $1$ or $\lceil d/2 \rceil$ steps; reverse $(d+1)$-facet cone separation ($\le d+2$ calls for `KCP` vs. $\Omega(MR/\varepsilon)$ for fixed-$\rho$ `PBM`/`SM` and $\Omega(M^2R^2/\varepsilon^2)$ for diminishing `SM`).
4. **Theorem 4 — Inexact-Oracle Thresholds & Noisy-Test Ceilings (`PARTIAL_OVERLAP`):**
   - Exact parallelogram `LDL^T` `PBM` nonpositive-observed-gap ceilings under $|\tilde{f} - f| \le \delta$ on $\mathcal{C}_{0,M}$ and $\mathcal{C}_\mu$ (exact $(2 + \frac{\rho}{\mu})\delta$), exact 1-step noisy-test failure threshold $\delta_{\mathrm{crit}} = \frac{1-\beta}{2-\beta}v_k^{\mathrm{true}}$ with piecewise necessary rejection bound, constrained/box `KCP` LP-infeasibility and $\delta_g R$ overcut collapse, contrasted with `SM`'s zero value-noise sensitivity and exact $1\cdot\delta$ additive floor.
5. **Theorem 5 — Smooth Adaptation & Candidate-Iterate Overshoot (`PARTIAL_OVERLAP`):**
   - Exact 3-regime $C^1$-smooth zero-gap 1-update model-update PEP contraction frontier $\gamma_{\mathrm{smooth}}(\rho/L)$ on $\mathcal{F}_{0, L}(\mathcal{H})$ and $\mathcal{F}_{\mu, L}(\mathcal{H})$: $\frac{L}{L+\rho}$ ($\rho \le L$), $\frac{3L-\rho}{4L}$ ($L \le \rho \le 2L$), $\frac{L^2}{\rho^2}$ ($\rho \ge 2L$), strictly sharpening Liao–Zheng (2026) for all $\rho > L$ by up to $\Theta(\rho/L)$; exact candidate-iterate overshoot ceiling $(\frac{L}{\rho}-1)^2$ ($0 < \rho \le \frac{L}{2}$) and $1$ ($\rho \ge \frac{L}{2}$, $\mu=0$).

## Verification

Requires Python 3.12+ (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
```

## License

MIT License (see `LICENSE`).
