# Optimal Instance-Dependent Sample Complexity for Two-Player Zero-Sum Matrix Games (COLT 2025 Open Problem)

This repository contains a self-contained mathematical manuscript ([`proof.pdf`](./proof.pdf)), a zero-float Python 3 standard-library verifier ([`verify.py`](./verify.py)), and a literature record ([`prior-art.json`](./prior-art.json)) addressing the COLT 2025 open problem of Arnab Maiti, *"Open Problem: Optimal Instance-Dependent Sample Complexity for finding Nash Equilibrium in Two Player Zero-Sum Matrix games"* (PMLR 291:6230–6234).

## Summary of Main Results

1. **Theorem 1 (Exact Max-Gap Characteristic Time, Cross-Support Reduction & Global Lipschitz Regularity):**
   Establishes the exact closed-form single-answer verification characteristic time $T_{\mathrm{ans}}(A; x, y, \varepsilon)$ under Maiti's max-gap criterion $\max(\mathrm{gap}_r, \mathrm{gap}_c) \le \varepsilon$ on $\mathbb{R}^{n\times m}$, proves zero-weight cross-support reduction ($|\mathrm{supp}(w^\star)| \le k_r m + n k_c - k_r k_c$) whenever $f^\star > 0$, proves within-block proportional splitting minimizes individual off-support block variances (and full variances under finite core variance) yielding a canonical maximizer, gives exact PSNE waterfilling bounds for all strict PSNE ($\varepsilon \ge 0$) and weak PSNE ($\varepsilon > 0$), establishes the universal upper bound $T_{\mathrm{ans}}^\star(A, \varepsilon) \le 12(n+m)/\varepsilon^2$, and proves global $\frac{1}{\sqrt{2}}$-Lipschitz continuity of $\sqrt{T_{\mathrm{ans}}^\star(\cdot, \varepsilon)^{-1}}$ in $\|\cdot\|_\infty$.
2. **Theorem 2 (Exact Shapley–Snow Perturbation Stability & Slack Conservation):**
   Proves exact payoff-bracket, weighted-slack, weighted-residual, and off-support mass bounds for every $\varepsilon$-Nash equilibrium, plus explicit $\ell_1$ stability bounds via the augmented Shapley–Snow inverse for unique-NE games.
3. **Theorem 3 (Non-Asymptotic Disjoint-Block KL Lower Bounds for Arbitrary Support Size $k \ge 1$):**
   Establishes finite-confidence Gaussian KL lower bounds via joint convexity of binary KL on disjoint core and off-support perturbation ensembles, retaining exact $\max(\rho_c^2, \rho_r^2)$ factors for fixed $\varepsilon > 0$.
4. **Theorem 4 (Exact-Gap and Full-Support Structural Separations):**
   Constructs bounded $n \times 2$ Shapley–Snow leverage families and skewed diagonal families demonstrating unbounded separation between optimal approximate-NE verification $T_{\mathrm{ans}}^\star(A, \varepsilon)$ and naive gap-based or exact-NE verification, including direct comparisons at identical exact gap vectors ($\widetilde{A}(n, \varepsilon)$ and $I_k$).
5. **Theorem 5 & Proposition 5.2 (Burn-In + Frozen-Allocation `GLR-NE` & Matching Max-Gap Gaussian Asymptotic Lower Bound):**
   Constructs `GLR-NE`, proves $(\varepsilon, \delta)$-PAC correctness and finite expected stopping time for every $\delta \in (0, 1)$ under conditionally $1$-subgaussian noise, and proves $\limsup_{\delta\to 0}\mathbb{E}_A[\tau]/\ln(1/\delta) \le T_{\mathrm{ans}}^\star(A, \varepsilon)$, matched by Proposition 5.2 ($\liminf_{\delta\to 0}\mathbb{E}_A[\tau_\delta]/\ln(1/\delta) \ge T_{\mathrm{ans}}^\star(A, \varepsilon)$ for unit-variance Gaussian observations, explicitly specializing the compact-covering infinite-answer lower-bound method of Poiani, Bernasconi, & Celli, AISTATS 2026).
6. **Theorem 6 (Fixed-Horizon Empirical-Average No-Regret Separation for Strict PSNE):**
   Proves an $\Omega(m^{3/2}\ln m) = \Omega(\sqrt{m}\cdot H_\star(A_m)\cdot \ln m)$ lower bound inside the closed box $[-1, 1]^{2\times m}$ for fixed-horizon empirical-average outputs $(\bar{x}_T, \bar{y}_T)$ of learners satisfying uniform PAC guarantees and $m$-independent comparator-regret constants $(C_r, C_c)$ (explicitly scoped as not ruling out most-frequent-action selection, last-iterate convergence, or separate recommendation rules).

## Literature Attribution

As documented in [`proof.pdf`](./proof.pdf) and [`prior-art.json`](./prior-art.json), **Riccardo Poiani, Martino Bernasconi, and Andrea Celli** (*"Pure Exploration with Infinite Answers"*, AISTATS 2026, PMLR 300:2989–2997, `arXiv:2505.22473`, Appendix A.4 & Theorems 2–4; see also `arXiv:2505.22475`) already established the general infinite-answer characteristic-time lower bound and matching Sticky Sequence Track-and-Stop upper bound under the **sum-gap** criterion $\mathrm{gap}_r + \mathrm{gap}_c \le \varepsilon$ on bounded games ($T_{\mathrm{sum}}(\varepsilon) \ge T_{\mathrm{max}}(\varepsilon) \ge T_{\mathrm{sum}}(2\varepsilon)$ on a common domain, with no equality of leading constants). Proposition 5.2 explicitly credits their compact-covering lower-bound method; Maiti's non-asymptotic $\Theta(H_1\ln(1/\delta) + H_2)$ characterization and non-empirical-average uncoupled dynamics remain open.

## Verification

Run the standalone zero-float verifier (pure Python 3 standard library; no external packages required):

```bash
./verify.sh
```

This executes `python3 -B -I -O -W error verify.py`, running **203 exact rational and symbolic multivariate polynomial checks across 7 sections** (including an AST self-audit enforcing an exact stdlib import allowlist with `node.level == 0`, zero floats/complex literals or calls, zero `/` or `**`, zero `assert`, and 20 fail-closed negative controls).

## License

MIT — see [`LICENSE`](./LICENSE).
