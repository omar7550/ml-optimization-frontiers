# Exact Worst-Case Rates, Non-Monotonicity Rebound Ceilings, and Over-Relaxation Obstructions for Dykstra's Algorithm

This repository contains the complete proofs ([proof.pdf](proof.pdf)), zero-float exact rational verification suite ([verify.py](verify.py)), and literature review ([prior-art.json](prior-art.json)) for four theorems characterizing the non-asymptotic worst-case complexity, distance non-monotonicity, subspace-vs-convex separation, and over-relaxation stability frontiers of Dykstra's cyclic projections algorithm (Boyle & Dykstra, 1986; Bauschke & Borwein, 1996).

## Main Results

1. **Theorem 1 (Exact Non-Asymptotic Dual-Gap, Primal-Error, and Feasibility-Residual Rates):**
   - For $m = 2$ closed convex sets in any Hilbert space, Dykstra's half-step dual gap satisfies the exact zero-gap worst-case bound $\sup G_T / \|q^{\star(2)}\|^2 = \frac{1}{2T}$ for every $T \ge 1$ ($\frac{1}{4N}$ at full cycles $T = 2N$ and $\frac{1}{4N+2}$ at half-cycles $T = 2N+1$), strictly improving the $\frac{1}{4N}$ worst-case rate of general $1$-smooth convex composite proximal gradient descent via translated support-function optimality, alongside the tightened primal bound $\|x_N^{(2)} - x^\star\|^2 \le \frac{\|q^{\star(2)}\|^2}{3N}$.
   - Without dual-optimum assumptions, the last-iterate feasibility residual obeys $\|x_N^{(2)} - x_N^{(1)}\|^2 \le \frac{\|x_0 - x^\star\|^2}{2N - 1}$ (exact at $N = 1$, matched asymptotically up to $e$ with finite-$N$ factor $(1 - \frac{1}{2N})^{-2N} \to e$), while primal-only error admits no universal $o(1)$ rate.
   - For general $m \ge 2$ sets with finite dual trajectory radius $R_m$, $G(q_N) \le \max(2m(m-1)R_m^2, G(q_0)) / (N + 1)$.

2. **Theorem 2 (Exact Non-Monotonicity Rebound Ceilings & Full-Cycle Dichotomy):**
   - Global distance ceiling $\|x_k^{(i)} - p\| \le \|x_0 - p\|$ with universal sharpness $\sup = 1$ at every fixed substep $(k, i)$.
   - Exact $m = 2$ universal substep rebound ceiling $\sup_{t \ge 1} (\|z_{t+1} - x^\star\| - \|z_t - x^\star\|)/\|x_0 - x^\star\| = \frac{1}{2}$ (attained at $t = 2$ on $C_1 = (-\infty, 1]$, $C_2 = (-\infty, 0]$, $x_0 = 2$ with infinite relative overshoot, and decaying as $1/\sqrt{t + 1}$ for $t \ge 3$).
   - Exact full-cycle monotonicity dichotomy: every pair of closed halfspaces in any Hilbert space is full-cycle monotone ($d_{k+1} \le d_k$), whereas both $3$ halfspaces in $\mathbb{R}^2$ and $2$ closed convex polytopes ($\ell_1$-diamond and $\ell_\infty$-box) in $\mathbb{R}^2$ exhibit infinite-ratio full-cycle rebound ($d_1 = 0 < d_2$).

3. **Theorem 3 (Subspace-vs-Convex & Bidirectional Dykstra-vs-MAP Separations):**
   - Exact $3$-plane $\mathbb{R}^3$ non-normal operator $T = P_{U_3} P_{U_2} P_{U_1}$ with complex eigenvalues ($\chi_T(\lambda) = \lambda(\lambda^2 - \frac{5}{8}\lambda + \frac{1}{8})$) and $\|T\|_2^2 > 3\rho(T)^2 = \frac{3}{8}$.
   - Two parameterized $3$-halfspace families in $\mathbb{R}^2$ where both Dykstra and MAP converge to the same best approximation $x^\star = (0, 0)$: one where Dykstra beats MAP by an arbitrarily large linear factor $1/\cos(2\theta) \to \infty$, and a second where MAP terminates in $1$ cycle ($\rho_{\mathrm{MAP}} = 0$) while Dykstra converges linearly at rate $\cos^2\theta \to 1$.

4. **Theorem 4 (Exact Over-Relaxation Stability Frontiers & Period-3 Obstruction):**
   - Primal-dual equivalence of relaxed Dykstra, universal Lyapunov descent on $\omega \in (0, 1]$, strong convergence on affine subspaces across $\omega \in (0, 2)$ (recovering the optimal $2$-subspace SOR rate at $\omega^* = \frac{2}{1 + \sin\theta_F}$), and exact period-2 boundary orbit / exponential divergence at $\omega \ge 2$.
   - Exact closed-form period-3 orbit on two identical $1$D half-lines $C_1 = C_2 = (-\infty, 0]$ for every $\omega \in [\frac{3}{2}, 2)$, strictly locally asymptotically stable on $(\frac{3}{2}, 2)$ (Jury-certified) and Lyapunov unstable at $\omega = \frac{3}{2}$, plus a zero-initialization trapping proof from $q_0 = (0, 0)$ at $\omega = \frac{7}{4}$ via an exact rational $LDL^T$-certified $3$-cycle-return ellipsoid entered at cycle $k = 15$.
   - Dual-projected over-relaxation repair on halfspaces restoring unconditional Lyapunov descent across $\omega \in (0, 2)$ and global convergence for linearly independent halfspace normals across all $\omega \in (0, 2)$ (coinciding with Cryer's PSOR on $\omega \in [1, 2)$).

## Reproducing the Verification

```bash
./verify.sh
```

The standalone verifier uses only the Python 3 standard library (`ast`, `json`, `os`, `sys`, `fractions.Fraction`) with zero floating-point arithmetic, zero `assert` statements, an AST self-audit, fail-closed negative controls, and exact section check counts (`1,104/1,104` checks).

## License

MIT License. See [LICENSE](LICENSE).
