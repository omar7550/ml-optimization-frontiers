# Exact Resolution of Reid & Williamson's Open Problems on Extended Infimal Convolution Spectral Factorization, Self-Similar Fixed Points, and Restricted $f$-Divergence Integral Representations

Standalone proof and pure-Python exact rational / $\mathbb{Q}(\sqrt{2})$ / interval-arithmetic verifier resolving the open problems in Appendix F–G (pp. 796–800) of Mark D. Reid and Robert C. Williamson, *Information, Divergence and Risk for Binary Experiments*, *Journal of Machine Learning Research* **12** (2011), 731–817 (`arXiv:0901.0356`).

## Main Results

1. **Theorem 1 & Corollary 1.1 — Exact Fenchel–Rockafellar Duality, Refutation/Repair of Theorem 36(5), and Unconditional Composition Law:** Refutes literal Theorem 36(5) ($\mathbb{I}_{g,g}(P, Q) = 2 \neq \frac{1}{2} = \mathbb{I}_{g \Box g}(P, Q)$ for Pearson $\chi^2$, $2 \neq 1$ for TV, correcting Appendix G's printed $\frac{(\tau-1)^2}{\tau-1}$ to $\frac{(\tau-1)^2}{\tau+1}$); identifies and repairs both the dual sign error and singular-pair dual-domain admissibility $\mathcal{D}_{f,g} = \operatorname{dom}(f^*) \cap (-\operatorname{dom}(g^*))$ (with $L^1$ negative-part integrability $w_\rho^- \in L^1(\mu)$, verified on the Hellinger singular pair $P = (1, 0), Q = (0, 1)$); and proves the unconditional extended-domain Composition Law $(f \Box g)^*(a) = f^*(g^*(a))$ for all $f \in \mathcal{C}_+$ and perspective-symmetric $g = g^\diamond \in \mathcal{C}_+$.
2. **Theorem 2 — Complete Resolution of the Spectral Factorization Open Problem ($f = g \Box g$):** Proves $f = g \Box g$ on $[0, \infty)$ holds iff $f = f^\diamond$ (and $\mathbb{I}_f = \mathbb{I}_{g \Box g}$ iff $\mathbb{I}_f$ is symmetric via $f_{\mathrm{sym}} = \frac{1}{2}(f + f^\diamond)$); derives the universal closed-form canonical inversion $g_{\mathrm{can}}(t) = \frac{2-t}{2} f(\frac{t}{2-t})$ on $(0, 2)$ via a two-line Jensen identity; establishes the exact domain-finiteness dichotomy (closed $[0, \infty)$ iff $f(0) < \infty$ via $g_{\mathrm{ext}}$; open $(0, \infty)$ iff $(0, \infty) \subseteq \operatorname{dom}(f)$ via an explicit odd dual reparameterization covering Jeffreys divergence); and proves the **Strict Asymmetry Obstruction** in exact $\mathbb{Q}(\sqrt{2})$ arithmetic showing $f_{\mathrm{obs}}(\tau) = \max(2 - 6\tau, 1 - 2\tau, 0, \tau - 2, 2\tau - 6)$ admits both $g_{\mathrm{can}}$ and $g_{\mathrm{ext}}$ yet **no** perspective-symmetric convex square root $g = g^\diamond$.
3. **Theorem 3 — Self-Similar Fixed Points $\overline{g \Box g} = c\,g$, Interior Nonlinear CLT, and Conditional Uniqueness:** Classifies $c > 1$ (trivial $0, \delta_{\{1\}}$ only) and $c = 1$ (unique nontrivial Total Variation idempotents $a|t-1|$); exhibits the symmetric $\alpha$-power family $g_{\alpha, a}(t) = a|t^\alpha - 1|^{1/\alpha}$ ($\alpha = \frac{\ln 2}{\ln(2/c)}$, specializing to squared Hellinger at $c = \alpha = \frac{1}{2}$); proves an interior Nonlinear Central Limit Theorem $\lim_{k \to \infty} k^{1/\alpha - 1} g^{\Box k}(\tau) = \frac{\kappa}{\alpha^{1/\alpha}}|\tau^\alpha - 1|^{1/\alpha}$ for raw iterates $g^{\Box k}$ on $\tau > 0$; and establishes global uniqueness of $g_{\alpha, a}$ under positive finite pure-power local asymptotics at $t = 1$.
4. **Theorem 4 — Complete Resolution of the Restricted $f$-Divergence Integral Representation Open Problem:** Establishes dual-domain score admissibility $\mathbb{I}_{f,\mathcal{F}}^{\mathrm{adm}}$ (witnessed by triangular discrimination on $P = (1, 0), Q = (0, 1), \rho = (2, 0)$ giving naive $2 > 1$), proves the exact Layer-Cake Identity and universal upper bound, refutes general equality under both constant-augmented/unaugmented zero-thresholding and full thresholding (Witnesses 1–4), and proves the exact finite-space **Birkhoff distributive-lattice + straddling monotone completeness** necessary and sufficient characterization.

## Verification

Requires only Python 3 standard library (`fractions`), zero floats, zero external dependencies:

```bash
./verify.sh
```

## Files

- `proof.pdf` — Full self-contained mathematical proofs, scope caveats, and references.
- `verify.py` — Standalone zero-float exact `Fraction`, $\mathbb{Q}(\sqrt{2})$, and certified rational interval (`Iv`) verifier (**3,953** checks).
- `prior-art.json` — Literature comparison and pedigree record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
