# Exact Frontiers of Adaptive Gradient and Proximal Gradient Descent (`AdGD` / `AdProxGD`)

Self-contained mathematical proofs and an exact pure-`Fraction` Python verifier analyzing open structural questions of Y. Malitsky and K. Mishchenko (*ICML* 2020, expanded `arXiv:1910.09529v2`, §7.1; *NeurIPS* 2024, `arXiv:2308.02261v2`, §2 Q1/Q2 & §5) alongside P. Latafat, A. Themelis, L. Stella, and P. Patrinos (*Math. Program.* **213**:433–471, online 2024 / issue 2025; `arXiv:2311.18431v2`) and K. A. Oikonomidis et al. (*ICML* 2024).

## Summary of Results

1. **Lemmas 1–2 & Theorem 1 — Unified $(a, \lambda)$ Composite Family `AdProxGD(a, \lambda)`:**
   - Unifies the $\lambda \in [1, 2]$ slice of Latafat–Themelis–Patrinos (`arXiv:2311.18431v2`) and Oikonomidis et al. (*ICML* 2024) with the **sub-unit slice $\lambda \in (\frac{1}{1+a}, 1)$**, pushing constant-curvature equilibrium step sizes all the way to $2/L^-$ with zero gap ($\sup t_{\max}(a, \lambda) = 2$).
   - Proves global $O(1/K)$ ergodic convergence, exact positive step-size floor $\alpha_{\min} = \Pi(c)\min\{\alpha_0, \alpha_\star\}$ on the $x^0$-inclusive local ball $\mathcal{B} = \overline{B}(x^\star, R)$, infinite-dimensional Hilbert-space weak convergence, and composite enlargement of Malitsky–Mishchenko (`arXiv:1910.09529v2`) Algorithm 4's growth constant from $2(1-\gamma)$ to $2(1-\gamma^2)$.
2. **Theorem 2 — Memoryless Multiplicative Convergence & Exact Huber Explosion Walls:**
   - Proves global composite convergence with zero $\theta_{k-1}$-memory for $1 < \rho \le \sqrt{2(1-\gamma^2)}$ (Type-I) and $1 < \rho \le \sqrt{\frac{2}{\lambda(1+a)}}$ (coupled `AdProxGD(a, \lambda)`, still approaching $2/L^-$).
   - Proves exact exponential divergence on an open basin (and exact period-$2(m+1)$ limit cycles at left endpoints) on the $1$-smooth Huber function $H_1$ across every nonempty multi-step window $\gamma \in [\frac{2}{\rho^m}, \frac{2(\rho-1)}{\rho^m - 1})$ (including all $\rho > 2/\gamma$ at $m = 1$, finite-$m$ windows for $1 < \rho < 2$, and infinitely many open windows accumulating at $0^+$ for all $\rho \ge 2$).
3. **Theorem 3 — Growth–Curvature Phase Diagram, Exact Viète Closure of $c^\star(1) = 2$, & Plastic-Number Ceiling:**
   - Proves the exact $m = 1$ cubic frontier $d\gamma^3 + 2c\gamma^2 > 8$ yielding the canonical $(1, 1)$ **plastic-number ceiling** $\gamma_{\mathrm{plastic}} = 2/\rho_{\mathrm{plastic}} \approx 1.509755 < 2$.
   - Closes $c^\star(d = 1) = 2$ with zero gap via the exact Viète half-angle cosine formula $\theta_j = 2\cos(\phi_1/2^{j-1})$ (extended to all $c > 2, d = 1$ by monotonicity), constructs the explicit open divergence basin $\mathcal{U}_m$, and proves the universal $c + 2d = 4$ phase transition across all $(c, d) \in \mathbb{R}_{\ge 0}^2$ (showing $m = 1$ is unique at $(1, 1)$).
4. **Theorem 4 — Zero-Knowledge Composite One-Step $Q$-Linear Contraction:**
   - Under local $\mu$-strong convexity (unknown $\mu, L$) and the positive-floor condition $\eta c + \tau > 1$, establishes exact one-step $Q$-linear Lyapunov contraction with an explicit finite transient $K_{\mathrm{tr}} = O(\log_+(1/(\alpha_0 L_{\mathrm{loc}})))$ into an $\alpha_0$-independent steady-state floor and contraction rate $1 - \Theta(1/\kappa_{\mathrm{loc}})$.
5. **Theorem 5 — Composite Gradient-Mapping Rate & Unbounded 1-Step Spike:**
   - Records the $O(1/\sqrt{K})$ best-iterate proximal-gradient-mapping rate (crediting Malitsky–Mishchenko `arXiv:2308.02261v2` Thm. 3 and Zhou–Ma–Yang `arXiv:2401.08024v1` Thms. 3.2 & 5.4) and proves an exact $M$-fold 1-step gradient-norm / $M^2$-fold suboptimality spike on $H_1$ for canonical `AdGD` ($M \ge 2$) and `AdGD-1` ($M \ge 2$ at $\theta_0 = 1$, $M \ge 2 + \sqrt{2}$ at $\theta_0 = 0$), with purely rational initializations for rational $M$.

## Verification

Requires only Python 3 (standard library only: `fractions`, `math.isqrt`, `sys`; zero floating-point arithmetic):

```bash
./verify.sh
```

Expected output: `ALL CHECKS PASSED: 6507 passed, 0 failed.`

## Files

- `proof.pdf` — Complete mathematical proofs, exact literature attribution, and open-scope caveats.
- `verify.py` — Standalone exact rational & certified interval verifier (`6,507/6,507` passing checks).
- `prior-art.json` — Literature verification and overlap ledger.
- `verify.sh` — Reproducible verification entrypoint.
- `LICENSE` — MIT License.
