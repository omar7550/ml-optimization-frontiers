# Analytic Proof of Tian's Two-ReLU Cone Conjecture, Unconditional Critical-Point Exclusion, and Interlacing Saddle Structure

This repository contains a self-contained mathematical proof (`proof.pdf`), a standalone zero-dependency exact rational-interval verifier (`verify.py`, pure Python 3 standard library, zero floating-point operations, zero `assert` statements), and a structured prior-art record (`prior-art.json`) resolving **Conjecture 1**, upgrading **Theorem 4** unconditionally, and settling the **open interlacing critical-point question** of:

> **Yuandong Tian (2017)**, *"An Analytical Formula of Population Gradient for two-layered ReLU network and its Applications in Convergence and Critical Point Analysis"*, Proceedings of the 34th International Conference on Machine Learning (**ICML 2017**), PMLR Vol. 70, pp. 3404–3413; `arXiv:1703.00560v2`.

## Summary of Main Results

1. **Theorem 1 (Complete Analytic Proof of Conjecture 1 of Tian 2017):**
   - Establishes the exact $S^1$ integral representation $L_{12}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\}) = \frac{\sin\theta}{\pi^2 - h(\theta)^2} F_\theta(\phi)$ with $F_\theta(\phi) = 2 \int_{-\pi}^{\pi} \Psi_\theta(x) \max(0, \cos(x - \phi))\,\mathrm{d}x$, proving the exact strict sign trichotomy of both $L_{12}$ and $L_{21}$ (positive on $\operatorname{int}\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2)$, zero on $\{\mathbf{e}_1, \mathbf{e}_2\}$, negative on $S^1 \setminus \mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2)$) via elementary two-parameter sign-matching annihilation.
   - Identifies and corrects the sign typo in Tian's Supplementary Material Eq. (45) (explicitly witnessed at $(\theta, \phi) = (\pi/2, -\pi/3)$) and derives exact boundary slopes $F_\theta'(0) = 4\pi \int_{\pi-\theta}^{\pi} t\sin^2 t\,\mathrm{d}t > 0$ and $F_\theta'(\theta) \le -\pi(\pi - \theta)(\sin\theta - \theta\cos\theta) < 0$.
2. **Theorem 2 (Unconditional Theorem 4 & Degenerate-Boundary Classification):**
   - Upgrades Tian's conditional Theorem 4 to an unconditional in-plane critical-point exclusion theorem for arbitrary nonzero teacher weights (unequal norms and arbitrary angles $\alpha \in [0, \pi]$) and non-collinear students $\theta \in (0, \pi)$, including boundary-mixed placements.
   - Sharpens Tian's literal hypothesis "$\mathbf{w}_1 \ne \mathbf{w}_2$" to $\theta \in (0, \pi)$ via explicit collinear ($\theta = 0$) counterexamples with $\mathbf{w}_1 \ne \mathbf{w}_2$ both inside and strictly outside $\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$, proves strict uniqueness of the negative-cone collinear direction for all $\alpha \in (0, \pi)$ and $\lambda > 0$, and proves nonzero in-plane antiparallel ($\theta = \pi$) critical points for $\alpha \in (0, \pi)$ exist **if and only if $\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\|$**.
3. **Theorem 3 (Resolution of Tian's Open Interlacing Problem):**
   - Establishes the exact necessary-and-sufficient algebraic criterion $R(\theta, \phi_1) = R(\theta, \phi_2)$, $\lambda = -L_{12}(\theta, \phi_1)/L_{12}(\theta, \phi_2)$, $\bar{\mathbf{w}} = M_r^{-1} M_r^* \bar{\mathbf{w}}^* \in \mathbb{R}_{>0}^2$.
   - Constructs the exact closed-form opposite-bisector interlacing family for every $\theta \in (0, \pi)$ via $F_\theta(\theta/2) + F_\theta(\theta/2 - \pi) = (\pi - h(\theta))(\pi - \theta)\sin(\theta/2)(\theta - \sin\theta) > 0$, and certifies non-global interlacing critical points even for **orthogonal** ($\alpha = \pi/2$) and **acute** ($\alpha = \pi/3$) unequal-norm teachers.
4. **Theorem 4 (Certified Equal-Norm Obtuse Interlacing Witness Beyond $\alpha_\star$ & Strict-Saddle Certification):**
   - Certifies via a preconditioned 2D Poincaré–Miranda theorem (8 subdivisions per face, 16 paired face-sign checks in pure-`Fraction` interval arithmetic) an equal-norm ($\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\| = 1$) non-global interlacing witness at $\theta = \pi/2$ with $\alpha^\dagger \approx 156.124^\circ \in (\alpha_\star, \pi)$, complementing the sub-threshold equal-norm classification of Li, Li, Wu, & Wang (`arXiv:2610.42118`, Oct. 2026).
   - Certifies via the exact $O(d-2)$-block-diagonal $2d \times 2d$ population Hessian $\nabla^2 J = H_{\mathrm{in}} \oplus H_{\mathrm{out}}^{\oplus(d-2)}$ and exact rational Rayleigh quotients that all four interlacing witnesses are **strict saddle points** in every dimension $d \ge 2$ with strictly positive loss $J > 0$.

## Quick Verification

```bash
./verify.sh
```

Runs `python3 -I -O verify.py` (Python 3.10+ standard library only; zero external dependencies, zero floating-point operations, zero `assert` statements) and executes **707 exact rational-interval checks**.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4, Lemma 5.1, and honest scope caveats.
- `verify.py` — Standalone pure-stdlib exact `Fraction` interval verifier (707 checks).
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `prior-art.json` — Structured five-angle prior-art and citation record.
- `LICENSE` — MIT License.
