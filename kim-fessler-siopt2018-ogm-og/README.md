# Resolution of the Kim–Fessler (SIOPT 2018) OGM-OG / `(HD'')` Conjectures

Complete analytical resolution and exact zero-float verification of both open conjectures in Section 5.4 (`sec:opt,grad,pep`) of:

> Donghwan Kim and Jeffrey A. Fessler, *"Generalizing the Optimized Gradient Method for Smooth Convex Minimization"*, **SIAM Journal on Optimization**, Vol. 28, No. 2, pp. 1920–1950 (2018), DOI [`10.1137/17M112124X`](https://doi.org/10.1137/17M112124X), [`arXiv:1607.06764v4`](https://arxiv.org/abs/1607.06764v4).

## Main Results

1. **Conjecture 2 — Proved True for All $N \ge 1$ (Theorems 1 & 2):** Minimizing the relaxed gradient-norm PEP dual $\mathcal{B}_{\mathrm{D}''}(\mathbf{h}, N, L, R)$ over all fixed-step methods $\mathbf{h} \in \mathbb{R}^{N(N+1)/2}$ is equivalent to maximizing the concave quadratic objective $\Phi(t) = \sum_{k=0}^N (T_k - t_k^2)$ over the $\mathrm{GOGM}'$ domain $\mathcal{T}_N$, with a unique global minimizer $\mathbf{h}^*(N) = \mathbf{h}^{\mathrm{GOGM}'}(t^*(N))$ (for $L > 0, R > 0$), zero-gap strong duality with $(\mathrm{P2}'')$ for every $d \ge N + 1$ via a universal orthogonal primal witness, and direct single-entry primal perturbation strict suboptimality for every $\mathbf{h} \neq \mathbf{h}^*(N)$.
2. **Conjecture 1 (`eq:opt_t`) — Refuted for Even $N \ge 26$ and Odd $N \ge 217$, Proved Exact Otherwise, and Repaired for All $N \ge 1$ (Theorem 3):** Kim and Fessler's conjectured $\lfloor N/2 \rfloor$ switchover (`OGM-OG`) is exact on the 120 horizons $N \in \{1, \dots, 25\} \cup \{27, 29, \dots, 215\}$ and **strictly suboptimal** for every even $N \ge 26$ and every odd $N \ge 217$ (all $N \ge 216$), with logarithmic lag $\lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln N + O(1)$ and exact QP gap $\frac{1}{3} r^3 + O(r^2) = \frac{1}{192}(\ln N)^3 + O((\ln N)^2)$. At $N = 26$ and $N = 30$, purely rational certificates over $\mathbb{Q}$ separate $\mathcal{B}_{\mathrm{D}''}(\mathbf{h}^*(N)) \le \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{rat}}(N)) \le U_{\mathrm{rat}}(N) < \alpha_{\mathrm{sc}}(N) \le \mathcal{B}_{\mathrm{P2}''}(\mathbf{h}^{\mathrm{KF}}(N)) \le \mathcal{B}_{\mathrm{D}''}(\mathbf{h}^{\mathrm{KF}}(N))$ with zero floating-point arithmetic.
3. **Repaired Algorithm $\mathrm{OGM\text{-}OG}^*$ (Proposition 4):** Using the exact optimal switchover $m^*(N) = \min\{m \ge 1 : 2 a_m + m > N + 1\}$ yields $\min_{0 \le i \le N} \|\nabla f(x_i)\| \le \frac{\sqrt{6}\,LR}{\sqrt{N^3 + 9N^2 + 14N + 6}}$ and $f(y_{N+1}) - f(x_*) \le \frac{8LR^2}{4N^2 + 20N + 23}$ for all $N \ge 1$.

## Verification

Requires only Python 3 standard library (`fractions`, `math`, `time`; zero external packages, zero floating-point arithmetic, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs of Lemma 1, Theorems 1–3, and Proposition 4.
- `verify.py` — Pure-stdlib zero-float `-O`-safe verifier covering all 6 computational/algebraic certification stages.
- `prior-art.json` — Structured prior-art sweep record through December 3, 2026.
- `verify.sh` — Reproducible verification entrypoint.
