# Exact PEP Contraction, Quartic Phase Transitions, All-Step-Size Truncated aProx Frontiers, Weakly Convex Bifurcations, and Complete 20-Pair Separations for Stochastic Proximal Point & Model-Based Optimization

Self-contained mathematical proofs ([`proof.pdf`](proof.pdf)), exact zero-float rational verifier ([`verify.py`](verify.py)), and structured prior-art attribution ([`prior-art.json`](prior-art.json)) for five canonical stochastic proximal and model-based optimization methods: Exact Stochastic Proximal Point (`SPP`), Truncated `aProx` (`Trunc-aProx`), Explicit Stochastic Gradient (`SGD`), Grouped Cyclic Incremental Proximal Point (`Inc-PPM`), and Stochastic Prox-Linear (`SPL`).

## Main Results

1. **Theorem 1 — Exact PEP Contraction, Stability, & Matched-Step Crossover (`SPP` vs. `SGD`):** Exact zero-float `LDL^T` THG Gram certificates (including rank-0 residual at $\alpha = \frac{2}{L+\mu}$ and isotropic limit $\mu = L$), exact matched-step crossover $\alpha_{\mathrm{cross}}^{\mathrm{PEP}} \in \mathbb{Q}(\sqrt{\kappa^2 + 6\kappa + 1})$, optimal-`SGD` beat threshold $\alpha_{\mathrm{beat}} = \frac{2}{L-\mu}$, and exact heterogeneous interpolating finite-sum contraction crossings.
2. **Theorem 2 — Exact All-$n$ Stationary Mean Bias & Variance Laws, $\varphi^2$ and $(2+\sqrt{3})$ Quartic Phase Transitions, & Five Strict Three-Way Orderings:** Exact coupled `SGD` mean/second-moment/variance recursions extending Dieuleveut–Durmus–Bach (2020, Prop. 3) to the sharp heterogeneous stability interval $\alpha < \frac{2\bar L}{\overline{L^2}}$ with unconditional divergence from every $x_0 \in \mathbb{R}$ for $\alpha \ge \frac{2\bar L}{\overline{L^2}}$; exact bivariate quartic `SPP`-vs-`SGD` phase boundaries at $\kappa_{\mathrm{MSE}}^\star = \varphi^2$ and $\kappa_{\mathrm{Var}}^\star = 2 + \sqrt{3}$; exact zero-bias characterization for $n \ge 3$ via symmetric cancellation; five strict three-way orderings across `{SGD, SPP, Trunc-aProx}`; and exact $3\times$ large-step stationary variance reduction of `Trunc-aProx` over `SPP` ($\frac{1}{12}$ vs. $\frac{1}{4}$).
3. **Theorem 3 — Exact All-$\alpha$ `Trunc-aProx` PEP Frontier, Refutation of Huang–Qi Theorem 3, & Lower-Bound Mis-Specification Trichotomy:** Complete all-$\alpha > 0$ 1-step worst-case contraction frontier (`(1-\alpha\mu)^2` on $(0, \alpha_{\mathrm{plat}}]$ and $\rho_{\mathrm{aProx}}^\infty(\mu, L) = \max(\frac{\kappa}{(\sqrt{\kappa}+1)^2}, \frac{\kappa^2-\kappa+1}{(\kappa+1)^2})$ on $[\alpha_{\mathrm{plat}}, \infty)$ for $\dim\mathcal{H} \ge 2$), exact 1D $C^{1,1}$ refutation of Huang–Qi (`arXiv:2407.04914v1`, Thm. 3) on $1 < \kappa < \kappa_{\mathrm{Polyak}}^\star$ ($\frac{1681}{4900} > \frac{1}{3}$ at $\kappa = 2$) with explicit scale-invariant piecewise-rational `LDL^T` certificates for all $\kappa \ge 3$, exact mis-specification breakdown at $\alpha \ge 2/L$ (repelling period-2 orbit and linear instability), and exact kinked-loss three-way separation on $f(x) = \max(3x-2, x, -3x)$.
4. **Theorem 4 — Weakly Convex `SPP` Uniqueness Collapse & Phase-Retrieval `SPL` vs. `SGM` Bifurcations:** Exact proximal uniqueness threshold $\alpha_{\mathrm{prox}} = 1/\rho$ on the double-well quartic and phase retrieval, exact sign-aware scalar `SPL` quadratic recursion on $|x_0| \ge 1$ ($\alpha \ge \frac{1}{2}$), exact `SGM` pairwise non-convergence bound $\max(|x_k-1|, |x_{k+1}-1|) \ge \frac{1}{5}$ and $\mathbb{Q}(\sqrt{5})$ period-3 orbit, and bidirectional `SPP` vs. `SPL` witnesses.
5. **Theorem 5 — Exact Grouped Cyclic `Inc-PPM` Law & Complete 20-Pair Separations:** Closed-form all-$m$, all-$h$ grouped cyclic `Inc-PPM` epoch-end error $\big(\frac{1-q^m}{1+q^m}\big)^2$ vs. randomized `SPP` per-update MSE $\frac{h}{2+h}$ (including $\mathbb{Q}(\sqrt{3})$ crossover $h = 1 + \sqrt{3}$ against `Trunc-aProx` and unbounded speedup under $h = 1/m \to 0$), plus all 20 ordered strict separations across `{SPP, Trunc-aProx, SGD, Inc-PPM, SPL}`.

## Verification

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

`verify.py` uses only the Python 3 standard library with exact `int` / `Fraction` arithmetic (zero floating-point operations, `2,156` exact checks across 8 sections).

## License

MIT — see [`LICENSE`](LICENSE).
