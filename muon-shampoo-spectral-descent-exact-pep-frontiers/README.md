# Exact Performance Estimation, Non-Commuting Matrix-Anisotropy Phase Transitions, Newton–Schulz Bifurcations, and Bidirectional Separations for Spectral-Norm Descent (Muon / PolarGD), Shampoo, Frobenius GD, and Elementwise SignGD

Self-contained mathematical proofs (`proof.pdf`), structured prior-art survey (`prior-art.json`), and a pure-stdlib zero-float rational verifier (`verify.py`, 1,681 exact checks across eight sections) establishing exact Performance Estimation Problem (PEP) frontiers, non-commuting matrix-anisotropy phase transitions, Newton–Schulz polynomial bifurcations, and minimax stochastic alignment bounds across **Muon / Spectral-Norm Descent (`PolarGD`)**, **Shampoo**, **Frobenius `GD`**, and **Elementwise `SignGD`**.

## Headline Results

1. **Theorem 1 — Exact Spectral vs. Frobenius 1-Step PEP Frontiers & Bilateral Trapping Radii:**
   - Exact zero-gap 1-step objective-decrease frontiers under spectral smoothness ($-\eta\|G_0\|_* + \frac{L_{\mathrm{op}}}{2}\eta^2$) versus Frobenius smoothness ($-\eta\|G_0\|_* + \frac{k L_F}{2}\eta^2$ for $\mathrm{rank}(G_0)=k$), sharp smoothness sandwich $L_F \le L_{\mathrm{op}} \le r L_F$, exact `LDL^T`-certified $K$-step and PL contraction bounds, and exact bilateral period-2 trapping radii and all-active average-objective spread $[\frac{1}{8}, \frac{1}{4})\eta^2\sum_{i=1}^r \alpha_i\beta_i$.
2. **Theorem 2 — Bi-Orthogonal Invariance & Three-Tier Frobenius-Distance Non-Descent Hierarchy:**
   - Strict bi-orthogonal invariance of `PolarGD` vs. basis-rotation collapse of `SignGD`, plus the complete necessary-and-sufficient condition-number hierarchy for universal 1-step Frobenius distance descent $\langle X - X_\star, \mathrm{msign}(\nabla f(X))\rangle > 0$: unilateral ($\kappa_{\mathrm{crit}}^{\mathrm{unil}} = +\infty$ vs. `SignGD`'s $\frac{\sqrt{m}+1}{\sqrt{m}-1}$), bilateral Kronecker ($(\kappa_A - 1)(\kappa_B - 1) = 4\sqrt{\kappa_A\kappa_B}$, symmetric $3 + 2\sqrt{2}$), and general coupled non-Kronecker ($\kappa_{\mathrm{crit}}^{\mathrm{gen}}(r) = \frac{\sqrt{r}+1}{\sqrt{r}-1}$, collapsing to $1^+$ as $r \to \infty$).
3. **Theorem 3 — Generalized Bilateral Shampoo Spectrum, Non-Kronecker Diagonal Dichotomy, & Three-Way Separations:**
   - Exact effective condition number $(\kappa_A\kappa_B)^{|1-2q|}$ and universal bilateral distance descent for `Shampoo` ($q=1/4$ vs. `Shampoo-1/2` $q=1/2$); exact $2\times 2$ vs. $\max(m, n) \ge 3$ non-Kronecker diagonal conditioning dichotomy proving canonical `Shampoo` can strictly worsen conditioning vs. `GD` for $\max(m, n) \ge 3$; and complete 3-way bidirectional pure-rational $2\times 2$ separations among `Shampoo`, `PolarGD`, and `GD`.
4. **Theorem 4 — Exact Newton–Schulz Polynomial Escape Basins, Quintic Fixed-Point Bifurcations, & Spectral-Band Distortion:**
   - Exact cubic Newton–Schulz sign-flip ($\sqrt{3}$), permanent inversion ($2$), and period-2 escape ($\sqrt{5}$) boundaries; general quintic fixed-point derivative identity and interior escape witness $p(x) = 4x - 5x^3 + 2x^5$ at $x_0 = \frac{4}{5}$; exact pure-rational certification that canonical `Muon` $(3.4445, -4.7750, 2.0315)$ has strictly repelling inner fixed point ($p_{\mathrm{Muon}}'(x_{\mathrm{fp},1}) < -\frac{3}{2} < -1$) and a rationally bracketed nontrivial 2-cycle; and exact fixed-gradient plus uniform $(\ell/u)^2$ spectral-band distortion penalty.
5. **Theorem 5 — Universal Polar Completion-of-Squares Inequality & Exact Schatten-$3/2$ Minimax Stochastic Bias:**
   - Universal matrix inequality $2t^2\|Z\|_F^2 - 4t\langle G^{[1/2]}, Z\rangle + \langle G, \mathrm{msign}(Z)\rangle + \|G\|_* \ge 0$, yielding the exact zero-gap minimax expected-alignment frontier $\frac{2\|G\|_{S_{3/2}}^3}{\|G\|_F^2 + \sigma^2} - \|G\|_*$ for $\sigma^2 \ge \sigma_{\mathrm{wf}}^2(G)$ via variance-preserving comonotonic laws, unconditional $\mathrm{SNR} > 1$ alignment reversal for every anisotropic gradient of rank $k \ge 2$, and exact $\Theta(M^2)$ rare-outlier separation vs. `SGD`.

## Verification

Requires Python 3.12+ (standard library only, zero floating-point arithmetic, `-O`-safe):

```bash
./verify.sh
```

## License

MIT License (see `LICENSE`).
