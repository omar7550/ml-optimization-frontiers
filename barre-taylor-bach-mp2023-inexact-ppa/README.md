# Exact Worst-Case Rate of the Relatively Inexact Proximal Point Algorithm

Analytical proof and zero-float exact-rational verifier resolving the open conjecture in Section 3.5.1 (SDP (3.11) and Figure 1) of:

> Mathieu Barré, Adrien B. Taylor, and Francis Bach,
> *"Principled analyses and design of first-order methods with inexact proximal operators"*,
> *Mathematical Programming*, 201(1–2):185–230, 2023 (`DOI: 10.1007/s10107-022-01903-7`, `arXiv:2006.06041v3`).

## Main Results

Consider the relatively inexact proximal point algorithm on closed proper convex functions $h \in \mathcal{F}_{0,\infty}(\mathcal{H})$ with initial distance $\|w_0 - w_*\| \le R$, constant step size $\lambda > 0$, and relative error parameter $\sigma \in [0, 1]$:

$$w_k = w_{k-1} - \lambda (v_k + e_k), \qquad v_k \in \partial h(w_k), \qquad \|e_k\| \le \frac{\sigma}{\lambda} \|w_k - w_{k-1}\|.$$

1. **Exact Closed-Form PEP Value (Theorem 1):** For every $N \ge 1$ and $\sigma \in [0, 1)$, let $q := \sqrt{1 - \sigma^2}$, $k_* := \left\lceil \frac{\sigma}{1+\sigma} N - \frac{1}{2} \right\rceil$, $m := N - k_*$, $R_m := \sqrt{m^2 + \frac{2 k_* m}{1 - \sigma}}$, and
   $$B_{k_*} := \prod_{k=1}^{k_*} \frac{q^2}{4 k^2}\!\left(1 + \sqrt{1 + \frac{4 k (k - 1)}{q^2}}\right)^2 \qquad (B_0 := 1).$$
   Then the exact worst-case Performance Estimation Problem (PEP) value is
   $$\sup_{h \in \mathcal{F}_{0,\infty}(\mathcal{H})} \frac{h(w_N) - h(w_*)}{R^2 / \lambda} = \tau_N^*(\sigma) = \frac{(1 + \sigma)\, m}{B_{k_*}\,(m + R_m)^2},$$
   proved via a two-phase rank-1 dual Lyapunov certificate and matched with zero duality gap by an explicit separable convex witness $h(w) = \sum_{r=0}^{k_*} c_r \max(w^{(r)}, 0)$ in any Hilbert space with $\dim \mathcal{H} \ge k_* + 1$.
2. **Proof of the Barré–Taylor–Bach Conjecture (Theorem 2):** For every $N \ge 1$ and $\sigma \in [0, 1]$,
   $$h(w_N) - h(w_*) \le \frac{R^2 (1 + \sigma)}{4 \lambda N^{\sqrt{1 - \sigma^2}}},$$
   with strict inequality for every $N \ge 2$ and $\sigma \in (0, 1)$.
3. **Exact Asymptotic Constant (Theorem 3):** For every $\sigma \in (0, 1)$, $\lim_{N \to \infty} N^q \tau_N^*(\sigma) = C_*(\sigma) = \frac{\sigma^{1-q}(1+\sigma)^q}{2\, c_0(\sigma)(1+q)} < \frac{1+\sigma}{4}$, establishing that the exponent $q = \sqrt{1 - \sigma^2}$ is sharp while the conjectured leading constant $(1+\sigma)/4$ is strictly loose.
4. **Sharp Dimension Separation (Theorem 4):** In one dimension ($\dim \mathcal{H} = 1$), the exact worst-case rate is $\frac{R^2(1+\sigma)}{4 \lambda N}$ for every $N \ge 1$ and $\sigma \in [0, 1]$. For every $N \ge 2$, the 1D rate coincides with the Hilbert-space PEP value if and only if $\sigma \le \frac{1}{2N - 1}$; for every $\sigma \in \left(\frac{1}{2N - 1}, 1\right]$, an explicit 2-dimensional witness strictly exceeds $\frac{R^2(1+\sigma)}{4 \lambda N}$.

## Verification

Requires only Python 3.10+ (standard library only; zero floating-point arithmetic, `-O` safe).

```bash
./verify.sh
```

## Files

- [`proof.pdf`](proof.pdf) — Complete self-contained proofs of Theorems 1–4 and comparison against Figure 1 of Barré–Taylor–Bach (2023).
- [`verify.py`](verify.py) — Zero-float exact-rational and 50-digit integer-interval verifier (symbolic polynomial identities over $\mathbb{Q}$, exact zero-radical primal+dual Gram checks, Figure 1 $\lambda=1$ panel checks, Pythagorean-triple checks, and explicit multidimensional witnesses).
- [`prior-art.json`](prior-art.json) — Literature and prior-art sweep record.
- [`verify.sh`](verify.sh) — One-command reproduction entry point.
