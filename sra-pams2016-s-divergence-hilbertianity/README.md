# Hilbertianity, Affine-Slice Classification, Wallach Thresholds, and Local Obstructions for the Matrix $S$-Divergence

Exact proofs, prior-art synthesis, and zero-float exact rational / Gaussian-rational witness verification addressing **Open Problem 1** of Suvrit Sra (*"Positive definite matrices and the $S$-divergence"*, *Proceedings of the American Mathematical Society* **144**(7), 2787–2797, 2016; DOI [`10.1090/proc/12953`](https://doi.org/10.1090/proc/12953); `arXiv:1110.1773v4`, Section 3.1, p. 10; Section 7, bullet 3): characterizing subsets $\mathcal{X} \subset \mathbb{P}_n(\mathbb{F})$ on which $e^{-\beta \delta_S^2(X, Y)}$ is positive definite for all $\beta > 0$ (equivalently, $\delta_S^2$ is conditionally negative definite, or **$\delta_S$-Hilbertian**).

## Summary of Results & Attribution

1. **Theorem 1 — Structural Closure & Intrinsic Congruence-Commuting Criterion:**
   Assembles Sra (Prop. 2.3, Lemma 3.4, Rem. 3.11) and simultaneous congruence diagonalization (Le & Nguyen, `arXiv:2007.14034`, Thms. 3–4) into closure under subsets, $GL_n(\mathbb{C})$-congruence, inversion, direct sums, and relative topological closure $\overline{\mathcal{X}} \cap \mathbb{P}_n(\mathbb{C})$, and shows $X X_0^{-1} Y = Y X_0^{-1} X$ implies $\delta_S$-Hilbertianity.
2. **Theorem 2 — Complete Dimension-by-Dimension Classification of All Affine Slices of $\mathbb{P}_2(\mathbb{R})$ and $\mathbb{P}_2(\mathbb{C})$:**
   - Every affine slice of real dimension $d \le 2$ in $\mathbb{P}_2(\mathbb{R})$ or $\mathbb{P}_2(\mathbb{C})$ is $\delta_S$-Hilbertian.
   - A 3D affine hyperplane $\{X \in \mathbb{P}_2(\mathbb{C}) : \operatorname{tr}(WX) = c\}$ is $\delta_S$-Hilbertian **if and only if** $W$ is semidefinite ($\det W \ge 0$), crediting Carlen–Lieb–Seiringer / Virosztek (`arXiv:1910.10447`, Thm. 2) for the $W \succ 0$ subcase, proving rank-1 semidefinite sufficiency, and supplying explicit exact witnesses for all indefinite normals ($\det W < 0$).
   - No subset of $\mathbb{P}_n(\mathbb{F})$ ($n \ge 2$) with nonempty interior is $\delta_S$-Hilbertian (exact 5-point integer witness in $\mathbb{P}_2(\mathbb{R})$ plus local witness in every open ball).
3. **Theorem 3 — Canonical Codimension-1 Slices Across All $n \ge 1$ & Wallach Set of $\mathcal{S}_c\mathbb{P}_2(\mathbb{C}) \cong \mathbb{H}^3$:**
   - Constant-trace hyperplanes $\mathcal{T}_{H,c}\mathbb{P}_n(\mathbb{F})$ are $\delta_S$-Hilbertian iff $n \le 2$ (synthesizing Carlen–Lieb–Seiringer/Virosztek Thm. 2 and Zhang `arXiv:2602.08164v1` Thm. 1.6 & §§8–9, paired with an explicit 5-point exact integer trace-30 witness in $\mathcal{T}_{30}\mathbb{P}_3(\mathbb{R})$).
   - Constant-determinant hypersurfaces $\mathcal{S}_c\mathbb{P}_n(\mathbb{R})$ are $\delta_S$-Hilbertian iff $n \le 2$ (giving an explicit $\ell^2(\mathbb{N}, \mathbb{C})$ Cayley–Poincaré realization of the Faraut–Harzallah 1974 Thm. 7.5 / Sra `arXiv:2112.00056v2` Cor. 3.3 kernel for $n = 2$, and an explicit 12-point $\pm 1$ integer witness on $\mathcal{S}_{46656}\mathbb{P}_3(\mathbb{R}) \cap \mathcal{T}_{189}\mathbb{P}_3(\mathbb{R})$ for $n \ge 3$), whereas $\mathcal{S}_c\mathbb{P}_n(\mathbb{C})$ is $\delta_S$-Hilbertian iff $n = 1$ (explicit 5-point Gaussian-integer regular-tetrahedron witness with exact CND violation $4\log(256/243)$).
   - Transfers the sharp reflection-positivity threshold $\{0\} \cup [\frac{1}{2}, \infty)$ of Neeb–Ólafsson (2014, Props. 6.1–6.2) and Frank–Lieb (2010, Lemma 2.1 & Rem. 2.4) to $\mathcal{S}_c\mathbb{P}_2(\mathbb{C}) \cong \mathbb{H}^3$ via the explicit upper-half-space determinant identification, with a self-contained elementary two-height proof.
4. **Theorem 4 — Higher-Dimensional Non-Commuting Rank-1 Projective Orbits $\mathcal{O}_{A,\alpha}$:**
   For every $n \ge 2$, $A \in \mathbb{P}_n(\mathbb{C})$, and $\alpha > -1$, $\mathcal{O}_{A,\alpha} = \{A^{1/2}(I_n + \alpha u u^*)A^{1/2} : \|u\|_2 = 1\}$ is $\delta_S$-Hilbertian with exact closed-form identity $\delta_S^2 = \log(1 + \frac{\alpha^2}{8(1+\alpha)}\|u u^* - v v^*\|_F^2)$; for $\alpha \in (-1, \infty)\setminus\{0\}$ this is a $(2n-2)$-real-dimensional non-commuting manifold ($\mathbb{CP}^{n-1}$).
5. **Theorem 5 — Exact 4th-Order Local Obstruction $Q_4$ & Sharp 2D-vs-3D Transition:**
   Derives the translation-invariant 4th-order Taylor obstruction $Q_4(\{H_i\}, c) = -6\|\sum c_i H_i^2\|_F^2 + \sum c_i c_j \|[H_i, H_j]\|_F^2$, proves $Q_4 \le 0$ unconditionally on every 2D affine stencil and every $m \le 4$ balanced stencil via an exact Hermitian sum-of-squares identity, and exhibits a 5-point integer stencil in 3D with $Q_4 = +614400 > 0$ ($\|H_i\|_{\mathrm{op}} = 5$, explicit finite-$\varepsilon = 1/100$ witness at operator-norm radius $1/20$), proving CND fails in every open ball of $\mathbb{P}_n(\mathbb{F})$ ($n \ge 2$).

## Verification

Requires only Python 3 standard library (`fractions.Fraction`, zero floats, zero `assert` statements, `-O`-safe). Certifies all six explicit finite CND counterexamples, algebraic identities on exact rational/Gaussian-rational examples, exact $\mathbb{Q}[t]/(t^5)$ Taylor coefficients, and four negative controls (general analytic/Fourier steps are proved in `proof.pdf`).

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, attribution, and honest scope.
- `verify.py` — Pure-stdlib zero-float `-O`-safe exact rational / Gaussian-rational verifier (`10` checks + `4` negative controls).
- `prior-art.json` — Structured prior-art verification and bibliography record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
