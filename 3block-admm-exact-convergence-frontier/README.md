# Exact Convergence Frontiers and Convex-vs-Monotone Separation for Direct 3-Block ADMM

This repository contains the complete analytical proof ([`proof.pdf`](proof.pdf)), prior-art record ([`prior-art.json`](prior-art.json)), and zero-dependency exact-rational / symbolic-$\mathbb{Q}(\tau)$ companion verifier ([`verify.py`](verify.py)) for **direct 3-block ADMM** (anchored to Chen, He, Ye, & Yuan, *Math. Program.* **155**:57–79, 2016; `DOI: 10.1007/s10107-014-0826-5`).

## Main Results

Let $c_i := \frac{\mu_i}{\beta\|A_i\|^2}$ denote the dimensionless strong-convexity / strong-monotonicity modulus of block $i \in \{1, 2, 3\}$ and let $\tau > 0$ be the dual step size.

1. **Exact Sharp 1-Block Strongly Convex Frontier (Theorem 1):** For every $\tau \in (0, 1]$ and **every** block position $i_0 \in \{1, 2, 3\}$ (requiring no injectivity or full column rank of any $A_i$), whenever $c_{i_0} > \frac{\tau}{4}$ ($\beta < \frac{4\mu_{i_0}}{\tau\|A_{i_0}\|^2}$), closed-form $\mathbb{Q}(\tau)$ Lyapunov functions with symbolic $LDL^T$ / Bernstein positivity and kernel-basis Schur complements unconditionally certify $O(1/K)$ ergodic and best-iterate residual decay, strong convergence $x_{i_0}^k \to x_{i_0}^*$, and image-dual boundedness (with conditional KKT cluster points and weak image-dual convergence under bounded primal iterates via Lemma 3). At boundary equality $c_{i_0} = \frac{\tau}{4}$, fixed-window kernel averaging still proves unconditional qualitative residual convergence ($r^k \to 0, v_j^k \to 0, d_{i_0}^k \to 0, x_{i_0}^k \to x_{i_0}^*$). Conversely, for every $\tau \in (0, 2)$, every $i_0 \in \{1, 2, 3\}$, and every $0 < c < \frac{\tau}{4}$, an explicit 3D real quadratic instance diverges exponentially with identical characteristic polynomial across all three block positions and exact 3rd Hurwitz determinant $\Delta_3 = 64\tau c^2(4c - \tau)\varepsilon^2 + O(\varepsilon^3) < 0$.
2. **Exact 1-Block Maximally Monotone Frontier & Factor-of-2 Separation (Theorem 2):** At $\tau = 1$, three parameter-free 3-term sum-of-squares Lyapunov identities unconditionally certify $O(1/K)$ residual decay and strong $x_{i_0}^k \to x_{i_0}^*$ for every $c_{i_0} > \frac{1}{2}$, matched by a permutation-symmetric 2D skew-monotone divergence converse for every $0 < c < \frac{1}{2}$ and every $\tau > 0$ ($|r|^2 = 1 + \frac{2(1 - 2c)}{c}\varepsilon^2 + O(\varepsilon^3) > 1$), proving an exact **factor-of-2 separation** between convex optimization ($1/4$) and maximally monotone inclusions ($1/2$) on every block position.
3. **2-Block & 3-Block Maximally Monotone Brackets and $>2\times$ Convex Breaking (Theorem 3):** At $\tau = 1$, Schur–Cohn lower-bound witnesses and strictly PD rational Lyapunov certificates bracket each equal-modulus 2-block pair threshold individually inside $(0.14978, 0.15)$ and the 3-block threshold inside $(0.09287, 0.093)$. In convex optimization, strictly PD rational Lyapunov certificates break both monotone lower bounds by $>2\times$: $c_i, c_j \ge \frac{7}{100} = 0.07$ for all three 2-block pairs ($28.57\times$ sharper than Lin–Ma–Zhang's $c \ge 2$) and $c_i \ge \frac{9}{200} = 0.045$ for 3-block ($\approx 66.7\times$ sharper than Han–Yuan's benchmark $c_i > 3$).

## Reproduction

Requires Python 3.10+ (standard library only, exact `fractions.Fraction` & symbolic $\mathbb{Q}(\tau)$ arithmetic, zero floating-point operations, zero `assert` statements):

```bash
./verify.sh
```

Expected output: all 6 verification sections (including 23 fail-closed negative/regression controls, symbolic $LDL^T$ + Bernstein + kernel-basis restrictions, Hurwitz/Schur–Cohn identities, all 8 strictly PD certificates, and nonsmooth trajectory replay) passing with exit code `0`.

## License

MIT — see [`LICENSE`](LICENSE).
