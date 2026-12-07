# Exact Relaxation Frontier, Half-Forward Weight Uniqueness, and Strongly Monotone Contraction Rates for Forward–Backward–Half-Forward (FBHF) Splitting

Exact algebraic sum-of-squares (SOS) proofs and matching operator witnesses characterizing the Forward–Backward–Half-Forward (FBHF) three-operator splitting algorithm of **L. M. Briceño-Arias and D. Davis** (*SIAM Journal on Optimization* 28(4):2839–2871, 2018; DOI [`10.1137/17M1120099`](https://doi.org/10.1137/17M1120099); `arXiv:1703.03436`).

## Main Results

Let $a := \gamma L_C \ge 0$, $b := \gamma L \ge 0$, $v := \gamma(\mu_A + \mu_B) \ge 0$, $v_C := \gamma \mu_C \ge 0$, and $\Delta := 1 - \frac{a}{2} - b^2$.

1. **Theorem 1 — Complete Relaxation & Stability Frontier (`proof.pdf`, Section 3):**
   - **Over-relaxation ($\rho \in [1, 2)$):** Exact 2-square rational SOS proof of weak convergence in any real Hilbert space for $\frac{a}{2} + \rho(1 + b^2) < 2$ (providing an algebraic SOS proof of the strict sufficiency overlap established at zero inertia by Maulén–Roldán–Vega 2025/2026 and at $b = 0$ by Combettes–Yamada 2015) **and** on the exact $b = 0$ boundary $0 < a < 2, \rho = 2 - \frac{a}{2}$. Conversely, explicit global 2D/1D linear witnesses establish **exponential divergence** for every $(a, b, \rho)$ strictly outside the frontier ($\frac{a}{2} + \rho(1 + b^2) > 2$), a non-convergent unit-circle rotation on the $b > 0$ boundary, and a period-2 cycle at $(a, b, \rho) = (2, 0, 1)$.
   - **Convex composite saddle-point sharpness ($\rho = 1$):** Explicit 2D convex composite saddle-point witness ($A = \partial \iota_{\mathbb{R} e_1}$, $C = \nabla(\frac{L_C}{2}\langle e, x \rangle^2)$, $B = L J$) proving the classical Briceño-Arias–Davis barrier $\gamma < \chi$ ($\frac{a}{2} + b^2 < 1$) cannot be relaxed by any $\varepsilon > 0$ even when $A$ and $C$ are subdifferentials/gradients of convex functions.
   - **Enlarged under-relaxation super-step-size frontier ($\rho \in (0, 1)$):** Exact 3-square rational SOS proof of weak convergence whenever $\rho(1 - b)^2 + \frac{a}{2} < 2(1 - b)$, strictly enlarging $\gamma < \chi$ and breaking the classical $\gamma L_C < 2$ barrier all the way up to $\gamma L_C < 4 - 2\rho \in (2, 4)$, matched strictly outside across all $0 \le b < 1$ by pairwise-PEP expansion witnesses.
2. **Theorem 2 — Exact Algebraic Uniqueness of Half-Forward Weight $\theta = 1$ (`proof.pdf`, Section 4):**
   For every $\theta \neq 1$, every relaxation $\rho \in (0, 2)$, every $L > 0$, and every step size $\gamma > 0$, explicit 2D skew-symmetric linear operators yield $|M_{\rho, \theta}| > 1$ (exponential divergence).
3. **Theorem 3 — Closed-Form Strongly Monotone Contraction Factors & Phase Transitions (`proof.pdf`, Section 5):**
   - **Phase I ($v + v_C > 0$, $a \le a_{\mathrm{crit}}$):** Exact 3-square rational SOS rate $\rho_{\mathrm{I}}(b, v, v_C)$, **100% globally attained** by an explicit 1D convex triple.
   - **Phase II ($v > 0, v_C = 0$, $\frac{a}{2} + b > 1$, $\Delta \ge 0$):** $C^1$-smoothly glued closed-form SOS rate $\rho_{\mathrm{II}}(a, b, v)$ (exact optimum of the $A_{xy} = A_{yy} = 0$ sub-family of the 4-multiplier SOS relaxation, attained on the full pairwise PEP when the rank-2 triangle condition and remaining pairwise slacks hold, with an explicit nonzero-$(A_{xy}, A_{yy})$ tightening example at $(19/10, 1/10, 10)$). Certifies strict contraction even on the monotone boundary $\Delta = 0$, where $\rho_{\mathrm{II}}(2(1-b^2), b, v) = \sqrt{\frac{1 - b^2 + 2 b^2 v}{1 - b^2 + 2 v}} < 1$ is globally attained by explicit 2D linear operators whenever $3 b^4 + 6 b^2 - 1 \ge 0$ or $v \le v_{\max}(b)$.
   - **Strongly monotone cocoercive $C$ ($v_C > 0, v = 0$, $\frac{a + v_C}{2} + b^2 \le 1$):** Exact 2-square rational SOS rate $\sqrt{1 - 2 v_C + \frac{v_C^2}{1 - b^2}}$, unconditionally globally attained along the entire boundary $\frac{a + v_C}{2} + b^2 = 1$.
4. **Theorem 4 — Strict Improvement & Optimal Step-Size Dichotomy (`proof.pdf`, Section 6):**
   Strictly beats the standard energy-inequality rate across all $\gamma \in (0, \chi]$ and proves the sharp threshold $L_C \le 2\sqrt{\mu L}$ separating Phase I optimality ($\gamma^* = \frac{1}{L + \sqrt{\mu L}}$) from strict Phase II optimality ($\gamma^* \in (\gamma_{\mathrm{I}}, \chi]$) for the certified bound $\rho_{\mathrm{FBHF}}(\gamma)$.

## Zero-Dependency Exact Verification

All 258 verification checks run in pure Python 3 stdlib using exact `fractions.Fraction` and quadratic-extension arithmetic (`Q(sqrt(D))`) with **zero floating-point operations**, **zero `assert` statements**, and **zero third-party dependencies**:

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, SOS identities, operator witnesses, scope boundaries, and references.
- `verify.py` — Standalone zero-float exact rational/algebraic verification suite (258 checks).
- `prior-art.json` — Literature verification and explicit partial-overlap attribution record.
- `verify.sh` — Reproducible one-command verification runner (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
