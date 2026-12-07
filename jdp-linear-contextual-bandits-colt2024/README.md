# Joint Differential Privacy for Free in Adversarial Linear Contextual Bandits (COLT 2024 Open Problem)

This repository contains a self-contained mathematical manuscript ([`proof.pdf`](./proof.pdf)), a zero-float Python 3 standard-library verifier ([`verify.py`](./verify.py)), and a literature record ([`prior-art.json`](./prior-art.json)) addressing the COLT 2024 open problem of Achraf Azize and Debabrota Basu, *"Open Problem: What is the Complexity of Joint Differential Privacy in Linear Contextual Bandits?"* (PMLR 247:5306–5311).

## Summary of Main Results

1. **Theorem 1 (`PMS-AdaC-OFUL` — JDP for Free, Including Pure $\varepsilon$-JDP at $\delta = 0$):**
   A binary-tree-free, centered, dyadically bucketed extension of AdaC-OFUL satisfying exact fixed-stream Joint Differential Privacy (Billboard Lemma + Adaptive Parallel Composition) while achieving high-probability and expected regret against fully adaptive adversarial contexts $\mathcal{A}_t \subset B_2^d(1)$ under enlarged-filtration $\sigma$-subgaussian noise. For fixed $(S, \sigma)$ (with explicit $(S, \sigma)$ dependence given in Theorem 1(2)):
   - **$\rho$-zCDP-JDP:** $O\!\left(d\sqrt{T}\log^{3/2} T + \frac{d^3\log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T}{\sqrt{\rho}}\right)$
   - **$(\varepsilon, \delta)$-JDP:** $O\!\left(d\sqrt{T}\log^{3/2} T + \frac{\sqrt{\log(1/\delta)+\varepsilon}}{\varepsilon}\bigl(d^3\log^{7/2} T + d^{5/2}\log^{9/2} T + d^2\log^5 T\bigr)\right)$
   - **Pure $\varepsilon$-JDP ($\delta = 0$):** $O\!\left(d\sqrt{T}\log^{3/2} T + \frac{d^{9/2}\log^{7/2} T + d^{7/2}\log^{9/2} T + d^{5/2}\log^{11/2} T}{\varepsilon}\right)$
2. **Theorem 2 (Exact Algorithmic Lower Bounds for Un-Whitened Surrogates):**
   - **Theorem 2(a):** Exact deterministic ridge-LinUCB surrogate lower bounds $R_T = \sqrt{2d\lambda T}$ (diagonal, all $d \ge 1$) and $R_T = \sqrt{d\lambda T / 2}$ on unit-scale anisotropic contexts $\|a\|_2 \in [1/\sqrt{2}, 1]$ (defeating naive norm bucketing, all $d \ge 2$).
   - **Theorem 2(b):** Unconditional $\mathbb{E}[R_T] \ge \frac{4\sqrt{2}\,p_0}{9(1+4p_0)} T\alpha = \Omega\bigl(\min\{T, \sqrt{\min(\lambda, \sigma_\xi)T}\}\bigr)$ lower bound for fresh-noise rare-switching un-whitened LinUCB at $d = 2$ for every $T \ge 2$, $\lambda \ge 1$ via a stopping-time Tower-Property argument.
3. **Theorem 3 (Direct Bounded-Action JDP Sequential-Coupling Lower Bounds):**
   Direct sequential-coupling lower bounds using only bounded unit-norm actions $\|a\|_2 \le 1$, proving $\Omega(\max(d\sqrt{T}, d/\sqrt{\rho}))$ under $\rho$-zCDP-JDP, $\Omega(\max(d\sqrt{T}, d/(\varepsilon+\delta)))$ under $(\varepsilon, \delta)$-JDP (specializing to pure $\varepsilon$-JDP at $\delta = 0$), and $\Omega(\max(\sqrt{dT}, d/(\varepsilon+\delta)))$ for $K = 2$ bounded round-robin contexts.
4. **Proposition 4 (Harmonic Privacy Prediction-Error Bound Under Realized Eigenvalue Floor):**
   Under an explicit realized Gram eigenvalue floor $\lambda_{\min}(V_t) \ge \kappa(t-1)$ on a high-probability event $\mathcal{G}$, gives the exact harmonic prediction-error bound $2St_0 + \frac{\Xi_{\mathrm{priv}} + 3\Lambda_{\mathrm{priv}} S}{\kappa}\ln\!\left(1 + \frac{\kappa T}{\Lambda_{\mathrm{priv}}}\right)$.

## Concurrent & Related Literature Attribution

As documented in [`proof.pdf`](./proof.pdf) and [`prior-art.json`](./prior-art.json), concurrent preprints by Zhou (`arXiv:2612.04644`, Dec. 2026; see also `arXiv:2605.23131`) and Saha, Abernethy, Li, and Ziani (`arXiv:2611.40126`, Nov. 2026) already establish approximate $(\varepsilon, \delta)$-JDP for free (with tighter $d$-dependence in approximate JDP), while He, Zhang, and Zhang (ICML 2022, Proposition 4.3) establish stochastic-context lower bounds using Gaussian actions. Neither Zhou (`arXiv:2612.04644`) nor Saha et al. (`arXiv:2611.40126`) establishes **pure $\varepsilon$-JDP ($\delta = 0$)** for free, which is established here alongside the centered bucketed `PMS-AdaC-OFUL` mechanism, the exact un-whitened surrogate lower bounds, and the bounded-action direct JDP sequential-coupling lower bounds.

## Verification

Run the standalone zero-float verifier (pure Python 3 standard library; no external packages required):

```bash
./verify.sh
```

This executes `python3 -B -I -O -W error verify.py`, running **9,899 exact rational and outward-rounded rational-interval checks across 10 sections** (including an AST self-audit enforcing zero floating-point literals/calls, zero `/` or `**`, exact stdlib import allowlist, and fail-closed negative controls).

## License

MIT — see [`LICENSE`](./LICENSE).
