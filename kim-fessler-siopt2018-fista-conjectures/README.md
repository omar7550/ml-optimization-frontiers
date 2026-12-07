# Exact Resolution of Kim & Fessler's (SIOPT 2018) FISTA & FPGM-OCG Conjectures

Complete analytical resolution of both open conjectures of Donghwan Kim and Jeffrey A. Fessler (*"Another Look at the Fast Iterative Shrinkage/Thresholding Algorithm (FISTA)"*, *SIAM Journal on Optimization* **28**(1), 223–250, 2018; DOI [`10.1137/16M108940X`](https://doi.org/10.1137/16M108940X), [`arXiv:1608.03861v5`](https://arxiv.org/abs/1608.03861)):

- **Conjecture 1 (Section 3.4, `(HD)`):** **CONFIRMED with strict global uniqueness** — FISTA is the unique global minimizer of `(HD)` on all active step coefficients $\mathbf{h}_{\mathrm{act}}$ for every $N \ge 1$.
- **Conjecture 2 (Section 4.3, `(HD')` / `FPGM-OCG`):** **REFUTED for every even $N \ge 26$ and every odd $N \ge 217$** (valid on **exact 120 horizons** $N \in \{1,\dots,25\} \cup \{27,29,\dots,215\}$!), with exact unique global optimizer **FPGM-OCG$^\star$**.

## Main Results (`proof.pdf`)

1. **Theorem 1 (Confirmation + Strict Global Uniqueness for `(HD)`):** For every $N \ge 1$, $\mathbf{h}^{\mathrm{FISTA}}$ uniquely minimizes `(HD)` on $\mathbf{h}_{\mathrm{act}} \in \mathbb{R}^{N(N-1)/2}$ with optimal value $\frac{L R^2}{2(t_{N-1}^{\mathrm{F}})^2}$, unique dual certificate, explicit positive uniqueness gap, and strict Slater strong duality with `(P2)`.
2. **Theorem 2 (Exact Zero-Gap `(HD')` $\leftrightarrow$ `(QP)` Reduction & Unique Optimizer FPGM-OCG$^\star$):** For every $N \ge 1$, $\min_{\mathbf{h}} \mathcal{B}_{\mathrm{D'}}(\mathbf{h}, N, L, R) = L^2 R^2 / Q_N^*$, where $Q_N^* = \max_{\mathbf{t} \in \mathcal{T}_N} \sum_{i=0}^{N-1}((N - i + 1)t_i - t_i^2)$. Its unique global maximizer $\mathbf{t}^*$ switches from $t_i^{\mathrm{F}}$ to $\frac{N - i + 1}{2}$ at
   $$m^*(N) = \#\{i \in \{0, \dots, N-1\} : 2 t_i^{\mathrm{F}} + i \le N + 1\},$$
   certified by an exact algebraic Lagrangian identity with explicit nonnegative backward-recursive multipliers $\mu_i \ge 0$, making **FPGM-OCG$^\star$** ($\mathbf{h}^* = \mathbf{h}(\mathbf{t}^*)$) the unique global minimizer of `(HD')` for every $N \ge 1$.
3. **Theorem 3 (Exact Threshold Dichotomy & Refutation of Conjecture 2):** With strictly increasing $\Delta_k := 2 t_k^{\mathrm{F}} - k$, Kim–Fessler's conjectured switching index $m_{\mathrm{KF}} = \lfloor N/2 \rfloor$ is optimal **if and only if** $\Delta_{\lfloor N/2 \rfloor - 1} \le 3$ ($N$ even) or $\le 4$ ($N$ odd). Exact outward rational brackets certify $\Delta_{11} < 3 < \Delta_{12}$, $\Delta_{106} < 4 < \Delta_{107}$, and $\Delta_{813} < 5 < \Delta_{814}$:
   - Conjecture 2 holds on **exactly 120 horizons**: $N \in \{1, \dots, 25\} \cup \{27, 29, \dots, 215\}$.
   - Conjecture 2 is **strictly FALSE** for every even $N \ge 26$ and every odd $N \ge 217$ (all $N \ge 216$), with certified strict SDP suboptimality $\mathcal{B}_{\mathrm{D'}}(\mathbf{h}^{\mathrm{KF}}) > \mathcal{B}_{\mathrm{D'}}(\mathbf{h}^*)$ over **all** feasible dual assignments (at $N = 26$: $Q_{26}(\mathbf{t}^*) \approx 1041.0644$, $Q_{26}(\mathbf{t}^*) - Q_{26}(\mathbf{t}^{\mathrm{KF}}) \approx 9.40 \times 10^{-8}$, relative SDP gap $\varepsilon \ge 3.41 \times 10^{-12}$; at $N = 217$: $Q_{217}(\mathbf{t}^*) - Q_{217}(\mathbf{t}^{\mathrm{KF}}) \approx 3.86 \times 10^{-7}$, $\varepsilon \ge 1.15 \times 10^{-13}$).
4. **Proposition 4 (Logarithmic Divergence & FPGM-OCG$^\star$ Rates):** Proves $\frac{3 - \ln 2}{2} + \frac{1}{2}\ln(k+1) < \Delta_k \le 2 + \frac{1}{2}\ln(k+1)$ ($C_{\mathrm{F}} \approx 1.6465$), yielding switching deficit $\lfloor N/2 \rfloor - m^*(N) = \frac{1}{4}\ln(N/2) + O(1) \to \infty$ and QP gap $\frac{1}{192}(\ln N)^3 + O((\ln N)^2) \to \infty$, while $O(1)$-memory **FPGM-OCG$^\star$** strictly improves the composite-gradient-mapping guarantee and achieves the sharpened $O(1/N^2)$ cost bound $F(x_N) - F(x_*) \le \frac{4 L R^2}{N^2 + 5N + 7/4}$.

## Verification

Requires only Python 3 standard library (`fractions`), zero external dependencies, zero floating-point arithmetic, and zero `assert` statements (`-O` safe):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proof of Theorems 1–3 and Proposition 4.
- `verify.py` — Standalone zero-float, `-O`-safe exact rational/$\mathbb{Q}(\sqrt{5})$/outward-interval verifier (6 suites).
- `prior-art.json` — Literature audit record through December 3, 2026.
- `verify.sh` — One-command reproducible verification entrypoint.
- `LICENSE` — MIT License.
