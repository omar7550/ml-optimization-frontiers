# Exact Certificate Frontiers for Restarted NAG, FISTA, and OGM

Self-contained exact-arithmetic monograph (`proof.pdf`), prior-art audit (`prior-art.json`), and zero-float pure-stdlib verification suite (`verify.py`, 1,524 exact checks) for Scheduled and Adaptive Restarted Accelerated Gradient Methods (`OGM-R`, `OGM`, `NAG-CD`, `FISTA`, `NAG-C`, `NAG-sc`, `GD`, and Triple Momentum `TM`).

## Highlights

- **Theorem 1 (Exact Single-Cycle `LDL^T` Certificates & Optimal Restart-Period Phase Diagrams):** Exact rank-1 + diagonal rational `LDL^T` single-cycle certificates for closed-form rational `OGM-R` ($b_K = \frac{(K+1)(K+3)}{2}$), `NAG-CD`/`FISTA` ($B_K = \frac{(K+1)^2}{4}$), and 1-step `GD`; exact rational switch thresholds $\kappa_{K \to K+1}^{\mathrm{OGM\text{-}R}}$ and $\kappa_{K \to K+1}^{\mathrm{NAG\text{-}CD}}$; asymptotic period inversion (rational $O(1)$ vs. irrational `FISTA`/`OGM` $-\ln\sqrt{\kappa} + O(1)$ logarithmic shift); and universal real-$\kappa$ crossovers beating `GD`($1/L$) for all $\kappa \ge 12$ (`OGM-R`) / $\kappa \ge 29$ (`NAG-CD`) and optimal `GD` for all $\kappa \ge 51$ (`OGM-R`).
- **Theorem 2 (Exact O'Donoghue–Candès Function-Restart vs. Gradient-Restart Thresholds):** Universal 1D dominance ($K_{\mathrm{grad}} \le K_{\mathrm{func}}$) on all of $\mathcal{F}_{0,L}(\mathbb{R})$; exact 1D quadratic identity; explicit underdamped period-3 anti-symmetric contraction witness ($\beta = \frac{1}{2}, q = \frac{7}{9}$, $x_{k+3} = -\frac{1}{27} x_k$) where Gradient Restart fires at $k = 1$ while Function Restart never fires; and exact step-$k = 1, 2$ firing thresholds.
- **Theorem 3 (Non-Quadratic $C^{1,1}$ Restart-Failure Bifurcations):** Explicit $C^{1,1}$ non-quadratic trajectories exhibiting finite-horizon $2M$-step premature-restart collapse and missed-restart ceilings, verified via exact Taylor–Hendrickx–Glineur interpolation slacks.
- **Theorem 4 (Sublevel Hölderian-Growth, Unknown-$\mu$ Halving / Grid Restart, & Non-Strongly-Convex $\mathcal{Q}\mathcal{G}$ Frontiers):** Exact sublevel $p$-Hölderian-growth restart contraction laws, unknown-$\mu$ halving/grid restart overhead factors, and non-strongly-convex quadratic-growth ($\mathcal{Q}\mathcal{G}_{\mu,L}$) spline separation across 8 methods.
- **Theorem 5 (Witnessed Pure-Rational Separations & Certificate Comparisons):** Exact pure-rational trajectory separations and certificate comparisons across scheduled/adaptive restarted `OGM-R`, `NAG-CD`, `NAG-C`, `NAG-sc`, `GD`, and `TM`.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

Requires only Python 3 (standard library only; zero floating-point arithmetic, zero external dependencies).

## License

MIT — see [LICENSE](./LICENSE).
