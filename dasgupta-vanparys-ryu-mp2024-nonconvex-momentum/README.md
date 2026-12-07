# Exact All-$N$ Closed-Form Rate of Anytime Stationary Momentum and Refutation of the Das Gupta–Van Parys–Ryu Nonconvex Leading-Constant Assertion

Exact zero-float rational PEP proof and verification suite addressing the smooth nonconvex gradient-reduction leading-constant assertion in Shuvomoy Das Gupta, Bart P. G. Van Parys, and Ernest K. Ryu (*Mathematical Programming* **204**, 567–639, 2024; DOI [`10.1007/s10107-023-01973-1`](https://doi.org/10.1007/s10107-023-01973-1); `arXiv:2203.07305v5`, §6.2, p. 611) and the companion varying-stepsize exactness conjecture of Abbaszadehpeivasti, de Klerk, and Zamani (*Optimization Letters* **16**(6), 1649–1661, 2022; `arXiv:2104.05468v3`, §3, Thm. 2, eq. (14)).

## Summary of Results

1. **Theorem 1 — Exact All-$N$ Closed-Form Dual Rate for Anytime Stationary Momentum $\mathrm{SM}(r)$:**
   For the one-parameter horizon-independent stationary momentum family $\mathrm{SM}(r)$ ($r \in (0, 1)$), a closed-form zero-residual dual PEP certificate ($M = \operatorname{diag}(c) \succeq 0$) establishes for every $N \ge 1$ and every $L$-smooth function $f \in \mathcal{F}_{-L,L}(\mathcal{H})$ with global minimum $f_\star$,
   $$\min_{0 \le i \le N} \|\nabla f(x_i)\|^2 \le \frac{L(f(x_0)-f_\star)}{\rho_\infty(r)\,N + c_0(r)}.$$
   At rational $r = 1/7$, $\rho_\infty(1/7) = \frac{105450}{136919} \approx 0.77016338 > \frac{4}{3\sqrt{3}} = \rho_{\mathrm{AKZ}} \approx 0.76980036$, unconditionally refuting the §6.2 assertion that (AKZ) has the exact optimal leading-order constant $\frac{3\sqrt{3}}{4} \approx 1.2990381$ (tightened at the unique root $r^\star \approx 0.14502057$ of a quintic in $\mathbb{Q}[r]$ to $C_\infty(r^\star) \approx 1.2984062$).
2. **Theorem 2 — Exact All-$N$ Primal Attainment and Minimum Dimension $d_{\min} = N + 1$:**
   Constructs an explicit piecewise-quadratic smooth nonconvex witness in $\mathbb{R}^{N+1}$ whose Gram matrix is strictly positive definite (verified via exact tridiagonalization, rational $LDL^\top$, and Gershgorin dominance) and proves no lower-dimensional witness can attain the exact worst-case rate, so the bound of Theorem 1 is exact for every $N \ge 1$ in $\dim \mathcal{H} \ge N + 1$ and in the dimension-unrestricted setting.
3. **Theorem 3 — Independent $3 \times 3$ Two-Step Block Refutation:**
   An independent cyclic 2-step block method with a rank-$3$ exact zero-residual dual certificate also strictly beats $\rho_{\mathrm{AKZ}}$ for every $N \ge 2$ ($\rho_{\mathrm{2step}} = \frac{10153}{13184} \approx 0.77010012 > \rho_{\mathrm{AKZ}}$).
4. **Theorem 4 — Exact Refutation of the AKZ (2022) Varying-Stepsize Exactness Conjecture:**
   Proves that the AKZ bound is strictly tight in 1D for all $h_k \in (0, \sqrt{3})$, while for $N = 2$ with $(h_0, h_1) = (3/2, 4/5)$ an exact $3 \times 3$ rational $LDL^\top$ dual certificate gives worst-case rate $\frac{10000}{17973} < \frac{800}{1437} = \mathrm{AKZ}(3/2, 4/5)$, strictly refuting the multi-step exactness conjecture.

## Verification

Requires only Python 3 standard library (`fractions.Fraction`, zero floating-point operations, `-O`-safe `RuntimeError` checks).

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proof of Theorems 1–4 and exact algebraic derivations.
- `verify.py` — Self-contained zero-float exact rational (`fractions.Fraction`) verification suite with negative controls `NC1`–`NC6`.
- `prior-art.json` — Structured prior-art verification record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
