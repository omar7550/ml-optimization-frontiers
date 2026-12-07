# Oriented Strict Identification Functions: Pointwise Characterizations, Sharp Universal $\mathrm{GL}_k^+$ Local Phase Transitions, and Four-Way Independence from Elicitability

This repository contains the complete analytical proof ([`proof.pdf`](proof.pdf)), prior-art record ([`prior-art.json`](prior-art.json)), and zero-dependency exact-rational companion verifier ([`verify.py`](verify.py)) addressing the open question on oriented strict identification functions posed in **T. Fissler & J. F. Ziegel** (*Higher order elicitability and Osband's principle*, `arXiv:1503.08123v3`, §2.1, pp. 5–6; companion preprint to *The Annals of Statistics* **44**(4):1680–1707, 2016).

## Main Results

1. **Exact $k = 1$ Zero-Regularity Characterization (Theorem 1):** On any convex class $\mathcal{F}$, a surjective strictly $1$-identifiable functional $T$ admits an oriented strict identification function **if and only if** $T$ is mixture-quasilinear (both strict sublevel and strict superlevel sets are convex), repairing Steinwart et al. (*COLT* 2014, Lemma 6) without continuity of $V$ and pairing with an explicit discontinuous strictly $1$-elicitable counterexample on $\Delta_2$.
2. **Global and Local Rank-1 Matrix-Cone Characterization ($k \ge 1$, Theorem 2):** Under fiber-spanning together with interior-image richness $0 \in \operatorname{int}\{\bar{V}(x, F) : F \in \mathcal{F}\}$ (or within the invertible Osband multiplier class), pointwise orientation reduces to invertible separation of the rank-1 matrix set $\{(x - T(F))\bar{V}(x, F)^\top\}$, yielding a uniform-angular-margin closure criterion, a Carathéodory $(\le k^2 + 1)$-term finite zero-sum impossibility certificate, an explicit singular all-ones boundary counterexample without interior-image richness, and a simultaneous level-set PSD Jacobian necessary condition.
3. **Sharp Universal Local-Orientability Phase Transitions in $\mathrm{GL}_k^+(\mathbb{R})$ (Theorem 3 & Proposition 3.1):** Every compact convex Jacobian set $\mathcal{C} \subset \mathrm{GL}_k^+(\mathbb{R})$ with $\dim \mathcal{L}_x \le 1$ (all $k \ge 1$, via real Jordan form) or $(k = 2, \dim \mathcal{L}_x \le 2)$ (any number of vertices $m \ge 3$, via simultaneous symmetrization on $\operatorname{aff}(\mathcal{C})$ and Minkowski $\mathbb{R}^{2,1}$ light-cone separation) admits a strict uniform orienting multiplier persisting locally to statistical orientability (Proposition 3.1). Above these thresholds, exact smooth rational functionals on $\operatorname{int}(\Delta_6)$ at $(k = 2, \dim \mathcal{L}_0 = 3)$ (Diananda `LDL^T` pivots `37, 5, 39/20, 358/39` + rank-4 5-term integer zero-sum) and $(k = 3, \dim \mathcal{L}_0 = 2)$ (all 10 cubic determinant coefficients $\ge 8$ + rank-9 10-term integer zero-sum), lifted to every $(k', d_L)$ above the thresholds via an outcome-splitting construction preserving $\dim \mathcal{L}_0$, rule out even discontinuous locally oriented identification functions.
4. **Complete Four-Way Independence of Orientability and Elicitability ($k \ge 2$, Theorem 4):** Populates all four quadrants for every $k \ge 2$ with zero regularity assumptions via: (1) the vector mean (both); (2) the area-preserving quartic automorphism $\psi_4(\mathbb{E}_F[Y])$ with $\mathcal{P}_1$-integrable score $\|\psi_4^{-1}(x)\|_2^2 - 2\psi_4^{-1}(x)^\top y$ and direct barycentric $p_0 = \frac{1}{3}q_1 + \frac{2}{3}q_2$ non-orientability / non-order-sensitivity proof (elicitable & locally orientable, not globally orientable); (3) the rational twisted helicoid with 4-corner convex-subgradient cancellation (uniformly globally orientable, unconditionally non-elicitable); (4) an endpoint-relabeled twisted helicoid (neither orientable nor elicitable); and a fixed-mass disjoint-outcome-block product lift to all $k \ge 3$.

## Reproduction

Requires Python 3.10+ (standard library only, exact `fractions.Fraction` arithmetic, zero floating-point operations, zero `assert` statements):

```bash
./verify.sh
```

Expected output: **3,899 exact rational checks** passing with exit code `0`.

## License

MIT — see [`LICENSE`](LICENSE).
