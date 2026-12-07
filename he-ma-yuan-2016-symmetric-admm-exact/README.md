# Exact $C^1$-Composite Convergence Domain, Golden-Ratio Sharpness, Harmonic-Mean Ceiling, and Super-$2$ Dichotomy for Symmetric ADMM

Standalone proof and pure-Python exact rational/algebraic/interval verifier for the exact global convergence domain $\mathcal{D}^\star$ and strongly monotone relaxation frontiers of **Symmetric ADMM (S-ADMM)** with dual step sizes $(r, s)$ (He, Liu, Wang & Yuan, *SIAM J. Optim.* 2014; He, Ma & Yuan, *SIAM J. Imaging Sci.* 2016; Bai, Li, Xu & Zhang, *Comput. Optim. Appl.* 2018; Glowinski & Marroco, 1975; Fortin & Glowinski, 1983).

## Main Results

1. **Theorem 1 — Complete Exact $C^1$-Composite Convergence Domain $\mathcal{D}^\star$:** Proves global weak Hilbert-space convergence and $O(1/K)$ squared-residual decay on
   $$\mathcal{D}^\star := \bigl\{(r, s) \in \mathbb{R}^2 : r + s > 0,\; r + s - rs < 2,\; (r > -\varphi^{-1} \land s > -\varphi^{-1} \implies 1 + r + s - r^2 - s^2 - rs > 0)\bigr\},$$
   whose area ($\approx 4.1674$) enlarges He–Ma–Yuan (2016) by $+89.7\%$ and Bai–Li–Xu–Zhang (2018) by $+41.5\%$, breaking both $r > -1$ (down to $-\sqrt{2}$) and $r \le 1$ (up to $5/3$) with exact $C^1$ tangency at $(-\varphi^{-1}, \varphi)$ and $(\varphi, -\varphi^{-1})$.
2. **Theorem 2 — Complete Analytical Sharpness of $\partial\mathcal{D}^\star$, Golden-Ratio Sharpness, Exact 1D Quadratic Domain, and Total Boundary Non-Convergence:** Proves $\mathcal{D}^\star$ is necessary and sufficient on $\mathcal{M}_0(\mathcal{H}) \times \mathcal{M}_0(\mathcal{H})$ ($\dim\mathcal{H} \ge 2$), certifies exact golden-ratio sharpness at $(0, \varphi)$ in $\mathbb{Q}(\sqrt{\varphi})[i]$ ($z_0 = -\varphi^{-1} + i\varphi^{-1/2}$, $|z_1| = \varphi^{-3}$), establishes the exact 1D quadratic strict stability domain $\mathcal{D}_{\mathrm{1D}}^{\mathrm{quad}} = \{S > 0,\; S \le 2,\; H \ge 0,\; (r, s) \notin \{(0, 2), (2, 0)\}\}$, and contrasts the resulting three-tier classical-ADMM threshold hierarchy ($\varphi < \Gamma_* < 2$) with Liu, Dai & Wen (`arXiv:2611.09169`, 2026).
3. **Theorem 3 — Strongly Monotone 2-Vector Domain $\mathcal{D}_2(\tau_A, \tau_B)$, Universal Harmonic-Mean Ceiling, and Open Boundary Strong Convergence:** Proves global strong convergence on $\mathcal{D}_2(\tau_A, \tau_B)$, exact sharpness of the universal sum ceiling $r + s \le 2 + \frac{2\tau_A\tau_B}{\tau_A+\tau_B}$ (tightening diagonal S-ADMM to $r = s \le 1 + \frac{\tau_A\tau_B}{\tau_A+\tau_B}$), and strong convergence along the entire open asymmetric harmonic-mean boundary segment $\{r + s = 2 + H_{\mathrm{har}}(\tau_A, \tau_B),\; r > 1,\; s > 1\}$.
4. **Theorem 4 — Strongly Monotone Classical ADMM ($r = 0$) One-Sided $s \ge 2$ Impossibility vs. Thresholded Two-Sided Super-$2$ Breaking:** Certifies second-block super-$\varphi$ convergence up to $s_{\mathrm{one}}(\tau) \in (\varphi, 2)$, proves exponential divergence at every $s \ge 2$ for every finite one-sided $\tau > 0$ (both block orders), proves positive two-sided moduli alone do not suffice at small fixed moduli ($\tau_{\mathrm{break}} \approx 0.437724326$, and exact quartic obstruction $4096 J_2(0, 2+h;\; \frac{1}{4}+i, \frac{1}{4}+i) < 0$ for all $h \ge 0$), and certifies global super-$2$ convergence both for $\tau_A\tau_B > 1$ ($s_{\mathrm{diag}}$) and strictly below $\tau = 1$ at $\tau_A = \tau_B = 1/2$ for $s \in \{2, 201/100\}$.

## Verification

Requires only Python 3 standard library (`fractions`, `math.isqrt`), zero floats, zero external dependencies:

```bash
./verify.sh
```

## Files

- `proof.pdf` — Full self-contained mathematical proofs, scope caveats, and literature attribution.
- `verify.py` — Standalone zero-float exact rational, $\mathbb{Q}(\sqrt{5})$, $\mathbb{Q}(\sqrt{\varphi})[i]$, Sylvester minor, and `QInterval` verifier (**941** checks).
- `prior-art.json` — Literature comparison and pedigree record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
