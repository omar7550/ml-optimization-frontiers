# Disproof of Conjecture 1 of Rotaru, Glineur & Patrinos (Mathematical Programming, 2026)

Complete disproof and exact zero-float symbolic/rational verifier resolving Section 5.3, Conjecture 1 of Rotaru, Glineur, and Patrinos (*"Exact worst-case convergence rates of gradient descent: a complete analysis for all constant stepsizes over nonconvex and convex functions"*, *Mathematical Programming*, 2026, `arXiv:2406.17506v2`, also restated as Conjecture 3.6.1 in Rotaru's 2026 PhD thesis).

## Main Results

Rotaru, Glineur, and Patrinos conjectured that their variable-stepsize worst-case gradient-norm bound (Theorem 2.5) for smooth weakly convex functions ($\kappa = \mu/L < 0$, $\gamma_i L \in (1, \bar{\gamma}^L_1(\kappa)]$) is attained by a two-dimensional function.

1. **Exact Dual Necessity (All Dimensions):** A zero-residual rational PEP dual identity (slack form of Source Lemma 4.3) proves that Proposition 5.9's equality conditions are strictly necessary on strictly interior schedules with positive objective gap in any dimension $d$.
2. **Disproof of Conjecture 1 for All $\kappa < 0$:** Exact symbolic certificates over $\mathbb{Q}(u)[S]$ and strictly interior $\mathbb{Q}(\sqrt{D})$ schedules prove that no two-dimensional function (under any of the $2^{N-1}$ rotation sign patterns) attains Theorem 2.5 for every $\kappa < 0$ and every $N \ge 5$, and for every $N \ge 3$ whenever $\kappa > \kappa_3 \approx -2.052472835$ (including $\kappa = -1$).
3. **All-$N$ Boundary Tightness in Higher Dimension:** On the boundary alternating family, an explicit rational Block-Markov Gram matrix with exact block-`LDL^T` factorization and augmented minimizer $(x_N - g_N, 0, 0)$ (via Source Lemma 5.5) proves that Theorem 2.5 remains exact for all $N \ge 1$ and $\kappa < 0$ in dimension $d = \lfloor N/2 \rfloor + 2$.
4. **Strict $d = 2$ vs. $d = 3$ Interior Separation:** An explicit rational rank-3 witness at $\kappa = -1$, $N = 3$, $h = (43/25, 101/100, 43/25)$ attains Theorem 2.5 exactly where two-dimensional attainment is impossible. (All-$N$ interior higher-dimensional tightness remains open.)

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

`verify.py` verifies the AST zero-float self-audit, exact dual identity, symbolic $\mathbb{Q}(u)[S]$ and $\mathbb{Q}(\sqrt{D})$ disproof certificates, 49 exact `Fraction` Block-Markov `LDL^T` matrices plus all minimizer slacks ($I_{i,*}, I_{*,i} \ge 0$), and the strictly interior rank-3 witness.

## Contents

- `proof.pdf` — Complete mathematical proof, exact identities, and scope statement.
- `verify.py` — Standalone zero-float Python verifier.
- `prior-art.json` — Literature check record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
