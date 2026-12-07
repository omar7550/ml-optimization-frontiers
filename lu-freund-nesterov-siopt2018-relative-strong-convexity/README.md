# Optimal Complexity, Impossibility of Acceleration, and Exact Performance Estimation for Relatively Smooth and Relatively Strongly Convex Optimization

Exact proofs and pure-stdlib zero-float rational verification suite addressing the relatively smooth and relatively strongly convex class $\mathcal{B}_{\mu, L}$ ($0 < \mu < L$) introduced by Haihao Lu, Robert M. Freund, and Yurii Nesterov (*"Relatively-Smooth Convex Optimization by First-Order Methods, and Applications"*, *SIAM Journal on Optimization* **28**(1), 333–354, 2018; DOI [`10.1137/16M1099546`](https://doi.org/10.1137/16M1099546); `arXiv:1610.05708v3`, Section 3.1 Theorem 3.1 eq. (26), Section 3.2 Theorem 3.2 eq. (32), and Section 3.4).

## Summary of Results

1. **Theorem 1 — Explicit All-Budget Geometric BFOM Lower Bound on $\underline{\mathcal{B}}_{\mu, L}$:**
   For all $0 < \mu < L$, integers $N_p, N_m \ge 0$ ($m := 2\min(N_m, N_p + 1)$), every $x_0 \in \mathbb{R}^{m+1}$, and every $\eta \in (0, 1)$, constructs an explicit regular pair $(f, \tilde{h}) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^{m+1})$ (globally $C^{1,1}$, Euclidean smooth & strongly convex, exact $\tilde{h}$-center $x_0$) such that every affine-span BFOM (reducing verbatim to Dragomir et al. 2022 Definition 4 at $x_0 = 0$) satisfies
   $$f(\bar{x}) - f(x_\star) \;\ge\; (1 - \eta)\,\frac{\mu \left(1 - \frac{\mu}{L}\right)^{m+1}}{1 - \left(1 - \frac{\mu}{L}\right)^{m+1}}\, D_{\tilde{h}}(x_\star, x_0) \;=\; (1 - \eta)\,\frac{\mu\, D_{\tilde{h}}(x_\star, x_0)}{\left(1 + \frac{\mu}{L - \mu}\right)^{m+1} - 1}.$$
   Matches Lu–Freund–Nesterov Theorems 3.1–3.2 in exact functional form for all budgets and arbitrary accuracy $\varepsilon \to 0^+$, ruling out $\sqrt{L/\mu}$ acceleration without auxiliary kernel geometry and recovering Dragomir et al. (2022) Theorem 2 ($\frac{L}{2N+1}$) identically as $\mu \to 0^+$.
2. **Theorem 2 — Exact Fixed-Horizon PEP Bounds, Oversized-Step Blowup & 1D-vs-2D Transition (Primal Bregman Gradient, LFN Thm. 3.1 eq. (26)):**
   - **(a) $\gamma \in (0, 1/L]$:** Exact rational dual PEP identities and matching 1D $C^{1,1}$ witnesses in $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ prove exactness of $\frac{\mu q^N}{1-q^N}$ (objective gap), $q^N$ (backward Bregman distance), and $\frac{q^N}{1-q^N}$ (forward Bregman distance), where $q = 1 - \gamma\mu$, establishing zero-slack sharpness of the geometric middle term of LFN eq. (26) at $\gamma = 1/L$.
   - **(b) $\gamma > 1/L$ & Remark 4.1:** Proves fixed-horizon worst-case suboptimality across $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ is $+\infty$ for every $\gamma > 1/L$, $N \ge 1$, and $d \ge 2$ via a two-cone invariant 2D construction, contrasted with a genuine 1D-vs-2D dimensional transition: for $1 \le \gamma\mu < \gamma L < 2$ and even $N \ge 2$, the 1D supremum is strictly finite ($\frac{L(\gamma L - 1)^N}{1 - (\gamma L - 1)^N}$) while the 2D supremum is $+\infty$.
3. **Theorem 3 — Exact All-$N$ Tightness of Dual Averaging (LFN Thm. 3.2 eq. (32)):**
   Exact rational dual PEP identity and the same 1D $C^{1,1}$ witness prove exactness of $\sup_{x_\star \ne x^0} \frac{\min_{1\le i\le N} f(x^i) - f(x_\star)}{h(x_\star)} = \frac{\mu(1 - \mu/L)^N}{1 - (1 - \mu/L)^N}$ for all $d \ge 1, N \ge 1$.
4. **Theorem 4 — Finite-Point $\mathcal{B}_{\mu, L}$-Interpolation (Corollary of Dragomir et al. 2022, Corollary 1, eq. (21)):**
   Recalls and verifies the coupled linear interpolation inequalities obtained by applying Dragomir et al. Corollary 1 eq. (21) to $F = f - \mu h$ with parameter $L - \mu$.

## Verification

Requires only Python 3 standard library (`fractions.Fraction`, zero floats, zero `assert` statements, `-O`-safe).

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, predecessor credits, and scope caveats.
- `verify.py` — Pure-stdlib zero-float `-O`-safe exact rational verifier + negative controls `NC1`–`NC4`.
- `prior-art.json` — Structured prior-art verification and bibliography record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
