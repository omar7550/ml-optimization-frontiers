# Resolution of Kim's (2021) Accelerated Proximal Point Saddle-Point Gap Conjecture and Fixed-Step Resolvent Minimax Bounds

Analytical proof and zero-float exact-rational verifier resolving the open Section 4 Eq. (32) (`eq:phi`) saddle-point gap conjecture and establishing the surrounding fixed-step resolvent minimax complexity and separation theory for:

> Donghwan Kim,
> *"Accelerated proximal point method for maximally monotone operators"*,
> *Mathematical Programming*, 190(1–2):57–87, 2021 (`DOI: 10.1007/s10107-021-01643-0`, `arXiv:1905.05149v4`).

## Main Results

1. **Resolution of Kim's Conjecture (32) & Exact 1D Tightness (Theorem 1 — Direct Corollary of Lieder's Weighted Halpern Identity):** Crediting Lieder (*Optim. Lett.* 15:405–418, 2021, Eqs. (6)–(12) & Ex. 3.1), Diakonikolas (`arXiv:2002.08872`, Eq. (2.1) & Lemma 2.2), and Park & Ryu (*ICML* 2022, Lemmas B.2–B.3) for the underlying weighted Halpern dissipation identity, completes the square in APPM coordinates to yield an exact rank-1 rational $LDL^\top$ PEP dual certificate proving
   $$\phi(u_N, v_*) - \phi(u_*, v_N) \le \langle x_N - x_*, q_N \rangle \le \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda N} \qquad (\forall N \ge 1),$$
   attained with equality for every $N \ge 1$ in $d = 1$ by $\phi(u, 0) = \frac{R}{2\lambda N}|u|$.
2. **Exact Fixed-Step $J_{\lambda M}$ Minimax Lower Bounds (Theorem 2):** Within the fixed-step resolvent oracle model ($N$ sequential calls to $J_{\lambda M}$, evaluated at the designated last reply $(x_N, q_N)$), adapting Park & Ryu (*ICML* 2022, §4) via a nilpotent sub-orthogonal shift contraction $U_N$ whose Cayley transform $A_N = (I - U_N)(I + U_N)^{-1}$ has rank-1 symmetric part $w w^\top$:
   - **(a) & (c) Monotone operator pairing:** Forces $\langle x_N - x_*, q_N \rangle \ge \frac{R^2}{4\lambda N}$ for every span-respecting algorithm ($d \ge N$) and for **every deterministic** fixed-$\lambda$ resolvent algorithm without any span assumption ($d \ge 2N - 1$, affine maximally monotone $M$).
   - **(b) Convex-concave saddle-point gap (joint-span class):** Explicit finite convex-concave $\phi_N$ on $\mathbb{R}^N \times \mathbb{R}^N$ forcing $\phi_N(u_N, v_*) - \phi_N(u_*, v_N) = \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda N}$ for every joint span-respecting fixed-$\lambda$ resolvent algorithm.
3. **Complete $N = 2$ GPPM Phase Diagram & Sharp All-$N \ge 3$ Separation from Standard PPM (Theorem 3):**
   - **(a)** Completely characterizes $c_2^*(h)$ across all five exact rational regimes for $h \in \mathbb{R}$, with unique minimizer $c_2^*(1) = \frac{1}{8}$ and strict minimal dimension $d_{\min} = 2$ on $(1, 2)$ versus $d_{\min} = 1$ on $(-\infty, 1] \cup [2, \infty)$.
   - **(b)** Proves the exact $N = 3$ Standard PPM worst-case monotone operator pairing $\frac{27}{256}\frac{R^2}{\lambda}$ (strictly exceeding $\frac{1}{12}\frac{R^2}{\lambda}$ for $R > 0$) via a rank-2 rational $LDL^\top$ dual and matching 2D witness in $\mathbb{Q}(\sqrt{7})$.
   - **(c)** Proves the universal Standard PPM upper bound $\frac{R^2}{2\lambda(\sqrt{N} + 1)}$ ($N \ge 1$) and an explicit rational 2D witness strictly exceeding $\frac{R^2}{4\lambda N}$ in the monotone operator pairing for every $N \ge 3$ ($R > 0$, ratio $> \frac{28}{27}$, approaching $2$ as $N \to \infty$).
4. **Preconditioned Operator-Splitting Transfers & Exact $\beta$-Cocoercive Forward Bound (Theorem 4):** Transfers the ordinary saddle-point gap to Accelerated PMM and Accelerated PDHG/Chambolle–Pock ($\tau\sigma\|K\|^2 < 1$) and the lifted-variable pairing to Accelerated DRS and Accelerated ADMM — explicitly correcting Kim's Corollary 6.3 initialization to the actual lifted $\nu_0 = \hat{\nu}_0 + \rho(A x_1 - c)$ with $q_N = -\rho(A x_{N+1} + B z_N - c)$ (verified on a 1D counterexample where the printed $x_0$-radius vanishes while the lifted pairing equals $\frac{1}{16}$). Also proves the exact Accelerated Forward Method bound on $\beta$-cocoercive operators ($\frac{R^2}{\beta}$ for $N=1$, $\frac{R^2}{4\beta(N-1)}$ for $N \ge 2$, tight on the 1D Huber gradient).

## Verification

Requires only Python 3.10+ (standard library only; zero floating-point arithmetic, `-O` safe).

```bash
./verify.sh
```

## Files

- [`proof.pdf`](proof.pdf) — Complete proofs of Theorems 1–4, predecessor attribution, and oracle-model scope notes.
- [`verify.py`](verify.py) — Zero-float exact-rational verifier checking 8 suites across Theorems 1–4 (including exact rank-1/rank-2 `LDL^T` duals, span & non-span resisting oracles, all 5 regimes of $N=2$ GPPM, $N=3$ $\mathbb{Q}(\sqrt{7})$ & all-$N \ge 3$ $\mathbb{Q}(i)$ Standard PPM witnesses, PDHG, ADMM lifted initialization, and Huber cocoercive witnesses).
- [`prior-art.json`](prior-art.json) — Literature and prior-art sweep record.
- [`verify.sh`](verify.sh) — One-command reproduction entry point.
