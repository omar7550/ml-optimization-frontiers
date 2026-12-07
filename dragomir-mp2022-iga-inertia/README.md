# Complete Dichotomy for the Improved Interior Gradient Algorithm (IGA) under Relative Smoothness

Exact resolution of the Section 4.5.3 conjecture (*"IGA in the general relatively-smooth case: failure of inertia"*) of Radu-Alexandru Dragomir, Adrien Taylor, Alexandre d'Aspremont, and Jérôme Bolte (*"Optimal complexity and certification of Bregman first-order methods"*, *Mathematical Programming* **194**(1–2), 41–83, 2022; DOI [`10.1007/s10107-021-01618-1`](https://doi.org/10.1007/s10107-021-01618-1), [`arXiv:1911.08510v3`](https://arxiv.org/abs/1911.08510)).

## Main Results (`proof.pdf`)

For $L > 0$, $N \ge 1$, $\lambda > 0$, weights $t = (t_0, \dots, t_{N-1}) \in [1, \infty)^N$, $S_m := \sum_{k=0}^{m-1} \lambda t_k$, and general normalization $\alpha D_h(x_*, x_0) + \beta (f(x_0) - f(x_*))$ ($\alpha > 0, \beta \ge 0$):

1. **Theorem 1 (Complete Dichotomy & Exact Tight Rates in Finite Regimes):** The fixed-horizon worst-case ratio $\Theta_{\alpha,\beta}(N, L, \lambda, t) < +\infty$ **if and only if** (F1) $\lambda t_k \le 1/L$ for all $k$, (F2) $(t_k - 1)(t_{k+1} - 1) = 0$ for all $k \le N - 2$ (no two consecutive weights $> 1$), and (F4) if $\beta = 0$, either $N \ge 2$ or $t_0 = 1$. Whenever (F1), (F2), and (F4) hold,
   $$\Theta_{\alpha,\beta}(N, L, \lambda, t) = \Theta_{\alpha,\beta}^{(1)}(N, L, \lambda, t) = \max\!\left(\frac{1}{\alpha S_N + \beta},\; \frac{1 - 1/t_{N-1}}{\alpha S_{N-1} + \beta}\right)$$
   (extending Dragomir et al. 2022 §4.5.1's NoLips rate). In particular, this **refutes the universal-stepsize reading for $\lambda < 1/L$** via alternating schedules $t = (1, t_*, 1, t_*, \dots)$ with $1 < t_* \le 1/(L\lambda)$ (preserving $t_0 = 1$), which satisfy an exact $O(1/N)$ worst-case guarantee for every $N \ge 1$.
2. **Theorem 2 (Failure of Inertia — Fixed-Horizon Worst-Case Unboundedness):**
   - **(a)** Proves the canonical $\lambda = 1/L$ reading in full: if $\exists k_0$ with $\lambda t_{k_0} > 1/L$, then $\Theta_{\alpha,\beta}^{(1)} = +\infty$ via explicit 1D $C^1$ piecewise-quadratic pairs in $\mathcal{B}_L(\mathbb{R})$ (and in $\underline{\mathcal{B}_L}(\mathbb{R})$ via Remark 1).
   - **(b)** Proves fixed-horizon unboundedness for every genuinely inertial schedule containing two consecutive weights $t_{k_0} > 1, t_{k_0+1} > 1$ (including Auslender–Teboulle for $N \ge 3$) at **every** $\lambda > 0$, directly inside the smooth strongly-convex subclass $\underline{\mathcal{B}_L}(\mathbb{R}^2)$ via 2D interpolation.
   - **(c)** Proves 1D unboundedness when $\beta = 0, N = 1, t_0 > 1$.
3. **Theorem 3 (Sharp 1D vs. 2D Dimension Phase Transition):** Proves $n = 2$ in Theorem 2(b) is strictly minimal (when $\sum \lambda t_k \le 1/L$, 1D iterates stay trapped in $[x_*, x_0]$ with $\Theta_{\alpha,\beta}^{(1)} \le 1/\beta$ for all $\beta > 0$), while any contiguous block with $t_k > 1$ summing above $1/L$ already blows up in 1D.
4. **Proposition 4 (Sub-Unit Weights $t_k \in (0, 1)$):** Final-step extrapolation $t_{N-1} \in (0, 1)$ yields 1D fixed-horizon unboundedness for arbitrarily small $\lambda > 0$ ($\eta = \frac{1}{2}\lambda t_{N-1}$), whereas consecutive pairs $t_k + t_{k+1} = 1$ followed by $t_{k+2} = 1$ collapse algebraically ($y_{k+1} \equiv z_k$) to the exact finite rate $1/(\alpha S_N + \beta)$ under the interior-gradient convention.

## Verification

Requires only Python 3 standard library (`fractions`), zero external dependencies, zero floating-point arithmetic, and zero `assert` statements (`-O` safe):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proof of Theorems 1–3, Remark 1, and Proposition 4.
- `verify.py` — Standalone zero-float, `-O`-safe exact rational verifier (5 suites).
- `prior-art.json` — Literature audit record through December 3, 2026.
- `verify.sh` — One-command reproducible verification entrypoint (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
