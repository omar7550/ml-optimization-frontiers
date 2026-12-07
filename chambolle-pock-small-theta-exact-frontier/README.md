# Exact Small-$\theta$ Convergence Frontiers, Longer-Memory 3-Cycle Lyapunov Proofs, 2D Period-3 Convex Obstructions, and the Maximally Monotone Phase Transition for the Chambolle–Pock Method

This repository contains the complete analytical proof ([`proof.pdf`](proof.pdf)), prior-art record ([`prior-art.json`](prior-art.json)), and zero-dependency exact-rational companion verifier ([`verify.py`](verify.py)) for the **Chambolle–Pock primal–dual method** (Chambolle & Pock, *J. Math. Imaging Vis.* **40**(1):120–145, 2011; Banert, Upadhyaya, & Giselsson, *Optim. Lett.* **20**(3):503–520, 2026; Upadhyaya, `arXiv:2604.06423v1`/`v2`, 2026).

## Main Results

1. **Universal Operator-Norm Lifting & All-$h$ Conservation Law (Lemmas 1.1 & 2.1):** Exact equivalence between infinite-dimensional Hilbert-space operator-norm PSD inequalities over $\tau\sigma\|L\|^2 \le \beta$ and finite-dimensional polynomial matrix inequalities, paired with the exact all-memory conservation law $\sum_{i,j} (j - i)(\lambda^f_{i,j} + \lambda^g_{i,j}) = 1 - \theta$.
2. **Zero-Extra-Memory ($h = 0$) Sharp Frontier on $\theta \in [\frac{3}{7}, \frac{1}{2}]$ (Theorem 1):** Closed-form purely quadratic Lyapunov proof certifying weak Hilbert-space convergence up to the exact sharp bound $\beta < \frac{4}{1+2\theta}$ (resolving weak convergence at $\theta = \frac{1}{2}$ up to $\beta < 2$) and $O(1/K)$ ergodic gap for $\beta \le \frac{4}{1+2\theta}$, with all 11 minors Bernstein-certified on a single unsplit interval.
3. **Longer-Memory ($h = 1$) 3-Cycle Lyapunov Frontier on $\theta \in [\frac{1}{4}, \frac{1}{2}]$ (Theorem 2):** Directly addresses §5 of Upadhyaya (`arXiv:2604.06423v2`) via closed-form 3-cycle Lyapunov certificates: exact sharp $\beta < \frac{4}{1+2\theta}$ on $[\frac{8}{25}, \frac{1}{2}]$ (all 32 polynomials up to degree 21 Bernstein-certified on a single unsplit interval each) and $\beta \le \frac{20}{7+4\theta}$ on $[\frac{1}{4}, \frac{8}{25}]$ (hitting $\beta \le 2.50$ at $\theta = \frac{1}{4}$, $+42.9\%$ over $\beta_{\mathrm{U26}}(\frac{1}{4}) = \frac{7}{4}$).
4. **2D Period-3 Convex Obstruction, 2-Homogeneous Exponential Spiral, & Linear–Quadratic Contrast (Theorem 3):** Exact $\mathbb{Q}(\sqrt{3})$ period-3 polyhedral convex cycle at $\beta_{T3}(\theta)$ and proper closed 2-homogeneous convex exponential spiral strictly below $\frac{4}{1+2\theta}$ for every $0 < \theta < \theta_{2,3} = \frac{4\sqrt{5} - 5}{22} \approx 0.1793$, contrasted with Hilbert-space spectral localization ($\sigma(T_{\mathrm{LQ}}) \subseteq \mathbb{D} \cup \{1\}$, $\ker((T_{\mathrm{LQ}} - I)^2) = \ker(T_{\mathrm{LQ}} - I)$) and finite-dimensional geometric convergence for bounded PSD quadratic forms across all $\theta > 0, \beta < \frac{4}{1+2\theta}$.
5. **Exact Maximally Monotone Phase Transition at $\theta = 1$ (Theorem 4):** Proves the universal maximally monotone convergence region is exactly $(\mathbb{R} \times \{0\}) \cup (\{1\} \times (0, \frac{4}{3}))$ — combining a parameter-free 1-digit rational purely monotone Lyapunov proof at $\theta = 1, \beta < \frac{4}{3}$ with failure of universal convergence everywhere outside (including skew-adjoint generic exponential divergence for every $\theta > 0, \theta \neq 1, \beta > 0$ via $\mathcal{J} = -4\beta^3\theta(1-\theta)^2 < 0$).

## Reproduction

Requires Python 3.10+ (standard library only, exact `fractions.Fraction` arithmetic, zero floating-point operations, zero `assert` statements):

```bash
./verify.sh
```

Expected output: **858 exact rational checks** passing with exit code `0`.

## License

MIT — see [`LICENSE`](LICENSE).
