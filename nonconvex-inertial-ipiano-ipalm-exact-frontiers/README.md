# Nonconvex Inertial Proximal Methods (iPiano, PGE, and iPALM): Exact Step-Size Frontiers, Super-$2/L$ Lifted Lyapunov Theory, Multi-Block Optimal Gradient Inertia, and Coercive Converses

This repository contains a self-contained mathematical proof ([`proof.pdf`](proof.pdf)), a pure-stdlib exact rational machine verifier ([`verify.py`](verify.py)), and a literature record ([`prior-art.json`](prior-art.json)) for constant-parameter nonconvex inertial proximal methods (unconstrained PGE/Heavy Ball, composite convex-prox iPiano, and multi-block alternating iPALM) on weakly convex smooth functions $h \in \mathcal{F}_{-l, L}$ ($0 \le l \le L$, $r := l / L \in [0, 1]$).

## Main Results

1. **Theorem 1 (Unconstrained Double-Inertial PGE, $\beta \ge \alpha$, $f \equiv 0$, all $r = l/L \in [0, 1]$):**
   Establishes the exact zero-gap step-size frontier
   $$\eta L < \min\!\left(\frac{2(1+\alpha)}{1+2\beta},\; \frac{2(1+r)}{r}(1-\alpha)\right)$$
   (with the second branch $+\infty$ at $r = 0$) via $\mathcal{F}_{-l, L}$ interpolation, closed-form Fejér–Riesz lifting, and an Available-Storage lower-boundedness lemma. At unit step size $\eta = 1/L$ and $\beta = \alpha$, this sharpens the Wen–Chen–Pong (2017, Lemma 3.4) barrier $\alpha < \sqrt{L/(L+l)}$ ($1/\sqrt{2}$ at $l = L$) to the exact sharp ceiling $\alpha < \frac{2L+l}{2(L+l)}$ ($\frac{3}{4}$ at $l = L$).
2. **Theorem 2 (Unconstrained Nonconvex Heavy Ball / iPiano, $\beta = 0$):**
   Derives the exact two-regime lifted Lyapunov frontier $t_{\mathrm{HB}}^\star(\alpha; r)$, breaking $\eta L = 2$ on general nonconvex $\mathcal{F}_{-L, L}$ (peaking above $2.378/L$) and doubling the classical Ochs et al. (2014) $2(1-\alpha)/L$ bound as $\alpha \to 1^-$.
3. **Theorem 3 (Full Composite Convex-Prox iPiano, $\beta = 0$, arbitrary proper closed convex $f$, $h \in \mathcal{F}_{-L, L}$):**
   Establishes global $O(1/K)$ stationarity across the analytic continuum
   $$0 < \eta L \le t_{\mathrm{N5}}(\alpha) := \frac{(1-\alpha)(2+7\alpha)}{1+2\alpha} \qquad (\alpha \in (0, 1)),$$
   strictly breaking $\eta L = 2$ on $\alpha \in (0, \frac{1}{7})$, certified globally by direct exact symbolic bivariate polynomial arithmetic over $\mathbb{Q}[u, s_{\mathrm{step}}]$ and degree-2 Bernstein positivity (no interpolation), plus seven tighter exact rational $4 \times 4$ $LDL^\top$ certificates reaching $\eta L = \frac{54}{25} = 2.16 > 2$ and $1.95\times$ Ochs.
4. **Theorem 4 (Multi-Block Alternating iPALM, $p \ge 1$ blocks, convex or nonconvex $f_i$):**
   Optimizes the $\theta$-interpolated block-separable convex-combination bound (18)–(18b), strictly dominating Pock & Sabach (2016, Lemma 4.1 & Remark 4.1) everywhere on $(0, c_i) \times (0, \frac{4}{1+r_i})$ (gains up to $\frac{55}{13} \approx 4.23\times$) while preserving finite-dimensional Kurdyka–Łojasiewicz finite-length convergence. The supremal open-interval step-size envelope over $\beta_i \ge 0$ (excluding the boundary endpoint by strict inequality in (18)) is realized at $\theta_i = 1$, attaining the sharp saw-tooth ceiling $\alpha_i < \frac{2L_i + l_i}{2(L_i + l_i)}$ at $\eta_i = 1/L_i$ via the explicit adaptive rule $\beta_i = \min\!\bigl(\alpha_i, \frac{L_i}{L_i + l_i}\bigr)$.
5. **Theorem 5 (Four Sharp Converses):**
   Constructs (a) the 1D quadratic 2-cycle (and zero-velocity instability), (b) the $\beta$-independent bounded-below 1D saw-tooth ratchet and quadratically coercive 2D regular $P$-gon limit cycles, (c) the Heavy-Ball $P$-gon resonance law $-(1 - \cos\theta)\widetilde Q(\cos\theta)$ plus a coercive rational 1D 3-cycle at $\eta L = \frac{723}{305}$, and (d) the exact nonconvex-prox 2-cycle separation at $\eta L \ge \frac{1+2\alpha}{1+2\beta}$.

## Scope Notes

- In Theorem 4(3), the closed-form step-size ceiling $t_{\mathrm{block}}^{\max}(\alpha_i; c_i, r_i) = \max_{\beta_i \ge 0} t_{\mathrm{block}}(\alpha_i, \beta_i; c_i, r_i)$ is an open-interval supremum: every $0 < t_i < t_{\mathrm{block}}^{\max}$ strictly satisfies (18), while the endpoint $t_i = t_{\mathrm{block}}^{\max}$ is excluded by strict inequality.
- In Theorem 1, the exact unconstrained PGE frontier $t = \eta L < \min\!\bigl(\frac{2(1+\alpha)}{1+2\beta}, \frac{2(1+r)}{r}(1-\alpha)\bigr)$ applies under $\beta \ge \alpha$ with the convention that the second branch equals $+\infty$ when $r = 0$.

## Reproducing All Checks

Requires only Python 3.10+ standard library (zero third-party packages, zero floats, zero `assert` statements):

```bash
./verify.sh
```

Expected output ends with:

```text
SUMMARY: 1248 passed, 0 failed.
```

## License

MIT License (see [`LICENSE`](LICENSE)).
