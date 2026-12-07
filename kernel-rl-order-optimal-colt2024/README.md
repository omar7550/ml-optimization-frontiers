# Order-Optimal and Universal No-Regret Learning for General Mercer Kernel-Based Reinforcement Learning (Vakili, COLT 2024)

Self-contained mathematical proof and standalone zero-float exact rational verifier addressing Parts (a) and (b) of:

> Sattar Vakili, *"Open Problem: Order Optimal Regret Bounds for Kernel-Based Reinforcement Learning"*, Proceedings of the 37th Annual Conference on Learning Theory (COLT 2024), PMLR 247:5340–5344 (`arXiv:2406.15250v1`).

## Summary of Main Results

All theorems are explicitly positioned against Hu & Simchi-Levi (`arXiv:2610.34045v2`, Nov 2026, continuous Euclidean Sobolev RKHSs with unknown rewards $B_r > 0$), Yang et al. (NeurIPS 2020), Chowdhury & Oliveira (ACML 2022 / PMLR 189, 2023), Whitehouse, Wu, & Ramdas (NeurIPS 2023), Jin, Liu, & Miryoosefi (NeurIPS 2021), Zhou, Gu, & Szepesvári (ICML 2021), and He, Zhao, Zhou, & Gu (ICML 2023):

1. **Theorem 1 & Proposition 1.2 (Measure-Theoretic Formalization of Assumption 1):** Formalizes the clarified/strengthened operator-norm model **Assumption 1-Op** ($\|[P_h V]\|_{\mathcal{H}_k} \le u \|V\|_\infty$), proves a $\Theta(S u_0 \|V\|_\infty)$ norm separation against unnormalized finite-$S$ pointwise bounds via a complete $2S \times 2S$ block-diagonal finite MDP, and proves $\Omega(T)$ linear-regret impossibility ($\ge T/2$) under a literal nonatomic singleton point-mass reading.
2. **Theorem 2 (Structural Refutation of Optimistic Closure):** Constructs explicit continuous Sobolev $H^2([0,1])$ (exact signed operator norm $\sqrt{26/3}$, $\|V_1^\star\|_{H^2} = +\infty$) and quantitative finite-grid ($u_{\mathrm{op}}(N) \le \sqrt{37/4}$, $\|V_1^\star\|_{H^2_N}^2 = 4N + 1 + \frac{7N^2+12N+2}{12N^2} = \Theta(N)$) witnesses refuting uniform optimistic closure over $\eta > 0$ (Chowdhury & Oliveira, Eq. (3) & Assumption 1) via $\eta \downarrow 0$ weak compactness / norm continuity.
3. **Theorem 3 (`SP-KLSVI` — Polynomial-Time Universal No-Regret for General Mercer Kernels):** Under Assumption 1-Op and measurable attainment (MA), achieves $\widetilde{O}((u+1) H^2 T^{\frac{\beta+5}{2\beta+4}}) = o(T)$ for **every** polynomial Mercer eigendecay $\beta > 1$, $\widetilde{O}((u+1) H^2 \sqrt{T} (\log T)^{\frac{3\alpha+2}{2}})$ for exponential decay ($\alpha > 0$), and $\widetilde{O}((u+d)\sqrt{d} H^2 \sqrt{T})$ for finite-rank kernels in polynomial time per episode (under Mercer feature/planning-oracle access or finite $|\mathcal{A}|$) without Euclidean coordinates or optimistic closure.
4. **Theorem 4 (`Spectral-GOLF` & Asymptotic $T$-Exponent Crossover at $\beta = 2$):** Combines a spectrally truncated top-$D$ Mercer version space with a floorless capped-leverage RKHS elliptical potential lemma, achieving $\widetilde{O}(H^2 C_\tau^{\frac{2\beta-1}{2\beta^2}} u^{\frac{2\beta-1}{\beta^2}} T^{\frac{\beta^2+2\beta-1}{2\beta^2}})$ for $\beta > 1$, $\widetilde{O}(H^2 \sqrt{T} (\log T)^{\alpha+1})$ for exponential decay, and $\widetilde{O}(H^2 d \sqrt{T})$ for finite-rank kernels, with exact crossover $\frac{\beta+5}{2\beta+4} - \frac{\beta^2+2\beta-1}{2\beta^2} = \frac{(\beta-1)(\beta-2)}{2\beta^2(\beta+2)}$ at $\beta = 2$.
5. **Theorem 5 (Joint $(H, T, u, \beta)$ Minimax Lower Bounds, $|\mathcal{S}| = 3$, Known Rewards):** Under bounded-diagonal normalization $k(z, z) \le 1$, proves $\Omega_\beta(u^{1/\beta} H^{\frac{3\beta+1}{2\beta}} T^{\frac{\beta+1}{2\beta}})$ for polynomial eigendecay $\beta > 1$, an airtight disjoint-indicator compact Mercer exponential-kernel lower bound $\Omega_{\alpha, c_1}(H^{3/2} \sqrt{T} (\log(u^2 H T))^{\alpha/2})$ for all $\alpha > 0$, and an exact rank-$d$ ($d \ge 6$) lower bound $\Omega(d H^{3/2} \sqrt{T})$ adapting Zhou, Gu, & Szepesvári (ICML 2021) with overlap/TV visit coupling.
6. **Theorem 6 (Complete Optimality & Exact Gap Characterization):** Establishes order-optimality in $T$ (and $d$) for exponential and finite-rank kernels and proves that for general non-Sobolev polynomial Mercer kernels ($\beta > 1$), the remaining displayed $T$-exponent gap satisfies $\Delta e(\beta) \le \frac{1}{8}$ (peaking uniquely at $\beta = 2$ and vanishing as $\beta \to 1^+, \infty$) with horizon gap $\le H^{\frac{\beta-1}{2\beta}} < \sqrt{H}$.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–6 and Proposition 1.2.
- `verify.py` — Standalone pure-stdlib exact rational/integer verifier (384 exact checks across 9 sections; AST-enforced exact stdlib import allowlist, zero floats/complex literals, zero `assert`, strict UTF-8 JSON validation).
- `prior-art.json` — Structured literature survey and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entrypoint.

## Verification

Requires Python 3.10+ (standard library only, no external dependencies):

```bash
./verify.sh
```
