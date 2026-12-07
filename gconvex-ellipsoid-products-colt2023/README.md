# Polynomial-in-$\log(1/\varepsilon)$ Geodesically Convex Optimization on Curved Products and Sharp Obstructions (Criscitiello–Martínez-Rubio–Boumal, COLT 2023)

Self-contained mathematical proof and standalone zero-float exact rational verifier addressing **Open Question 1** and the **Section 2 & Section 3 obstacles** of:

> Christopher Criscitiello, David Martínez-Rubio, and Nicolas Boumal, *"Open Problem: Polynomial linearly-convergent method for g-convex optimization?"* (arXiv v1 title: *"Open Problem: Polynomial linearly-convergent method for geodesically convex optimization?"*), Proceedings of the 36th Annual Conference on Learning Theory (COLT 2023), PMLR 195:5950–5956 (`arXiv:2307.12743v1`).

## Summary of Main Results

All theorems are explicitly positioned against constant-curvature one-shot Klein localization (Zhang, Yang, Zhu, & Zhang, `arXiv:2605.17540v4`, May 2026) and the 1D Euclidean product $\mathbb{R} \times \mathbb{H}^d$ / $\mathrm{SPD}(2)$ result of Wawrzyniak (`10.5281/zenodo.24876400`, Dec 2026):

1. **Theorem 1 ($\mathbb{R}^{d_0} \times \mathbb{H}^{d_1}_{-\kappa^2}$, $d_0 \ge 2$ new):** Deterministic first-order cutting-plane algorithm via an exact sum-of-squares dual-certificate Klein-ellipsoid method using $O(d_1^2 d_0^2(\kappa r + \log(1/\varepsilon))\log(1/\varepsilon))$ oracle queries (quadratic in $\log(1/\varepsilon)$ at fixed dimension/geometry).
2. **Theorem 2 (Genuinely Curved Higher-Rank Products $\mathbb{H}^{d_1}_{-\kappa_1^2} \times \mathbb{H}^{d_2}_{-\kappa_2^2}$ and Fixed-$k$-Factor Products):** First deterministic polynomial-in-$\log(1/\varepsilon)$ first-order algorithm on genuinely curved higher-rank products ($d_1, d_2 \ge 2$) via universal cubic log-map distortion, two-stage strongly-convex localization, and a tangent dual certificate, yielding $O(d_1^2 d_2^2(r\sqrt{K}+\log(1/\varepsilon))(r\sqrt{K}+\log(e\zeta_{r\sqrt{K}}/\varepsilon)))$ queries for two factors and fixed-depth $O_k(\cdot)$ polylogarithmic complexity for $\mathbb{R}^{d_0} \times \prod_{i=1}^k \mathbb{H}^{d_i}_{-\kappa_i^2}$.
3. **Corollary 2.3 (All Hadamard Manifolds, Section 2 Question):** Complete self-contained analysis of exponential-map tangent-ellipsoid ball chaining on arbitrary Hadamard manifolds of curvature $[-K, 0]$ (including $\mathrm{SPD}(n)$, all $n \ge 3$) at radius $R = \min(r, \frac{1}{8}\sqrt{\varepsilon/K})$, achieving $O(d^2 \zeta_{r\sqrt{K}} \varepsilon^{-1/2} \log^2(1/\varepsilon))$ oracle queries.
4. **Theorem 3 (Quantitative Section 3 Obstacle 1 — Tangent-Ellipsoid Transfer):** Exact deflection limit $\lim_{c \to 0^+} \xi_1(c, a)/c = 1 - \zeta_{a\sqrt{K}}$, linear aspect-ratio blowup $\Omega(\kappa_E)$, universal finite-$d$ single-step volume expansion for all $d \ge 2$ whenever $\zeta_{a\sqrt{K}} > 4$ (with certified finite-$b$ witness), exact cardinal-point threshold $\zeta_{a\sqrt{K}} = 2$, and mixed-point full-image necessary condition $\zeta_{a\sqrt{K}} \le 3/2$ (arbitrary center) and no contraction for any $a > 0$ (origin-centered).
5. **Theorem 4 (Section 3 Obstacle 2 — Projective-and-Volume-Preserving Rigidity):** Classification of $\mathcal{G}_{\mathrm{proj,vol}}(\mathrm{SPD}(n)) = \mathrm{Isom}(\mathrm{SPD}(n))$ for all $n \ge 2$ and $\mathcal{G}^0_{\mathrm{proj,vol}}(\mathbb{R}^{d_0} \times \prod \mathbb{H}^{d_i}) = \mathrm{SAff}^0(\mathbb{R}^{d_0}) \times \prod \mathrm{Isom}^0(\mathbb{H}^{d_i})$ via Levi-Civita trace vanishing and de Rham splitting, together with the explicit non-isometric halfspace-preserving diffeomorphism $F_\lambda(X) = (\det X)^{(\lambda-1)/n} X$ on $\mathrm{SPD}(n)$ (noting the converse $\mathcal{G}_{\mathrm{hs,vol}} \subseteq \mathcal{G}_{\mathrm{proj,vol}}$ remains open for $\mathrm{SPD}(n)$ and products).
6. **Theorem 5 (Polar Hessian Rigidity and Finite-Halfspace Topological Disconnectedness):** Explicit finite-halfspace topological disconnectedness on $\mathrm{SPD}(2)$ (3 halfspaces inside ambient radius $4\sqrt{2}$), $\mathrm{SPD}(n)$ ($n \ge 3$, $n(n+1)-3$ halfspaces giving positive-volume disconnection inside $\bar{B}_{\mathrm{SPD}(n)}(I_n, 4\sqrt{2})$), and $\mathbb{H}^{d_1} \times \mathbb{H}^{d_2}$ ($2 d_2 - 1$ genuine hyperbolic geodesic halfspaces for $d_2 \ge 3$), obstructing halfspace-to-convex-set homeomorphisms and local/feasible-chord Markov chain samplers.

Open Question 1 in full generality (linear in $\log(1/\varepsilon)$ queries with $\varepsilon$-independent $\mathrm{poly}(\zeta_{r\sqrt{K}}, d)$ arithmetic operations per iteration on general bounded-curvature manifolds including irreducible $\mathrm{SPD}(n)$, $n \ge 3$) remains open.

## Files

- `proof.pdf` — Complete self-contained proofs of Lemma 1.1, Theorems 1–5, and Corollary 2.3.
- `verify.py` — Standalone pure-stdlib exact rational/integer verifier (73 exact checks across 5 sections; AST-checked exact import allowlist, zero floats/complex literals, zero `assert`, strict UTF-8 JSON validation).
- `prior-art.json` — Structured literature survey and per-theorem novelty classification.
- `verify.sh` — Reproducible verification entrypoint.

## Verification

Requires Python 3.10+ (standard library only, no external dependencies):

```bash
./verify.sh
```
