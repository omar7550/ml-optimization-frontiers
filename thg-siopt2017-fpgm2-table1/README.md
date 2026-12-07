# Exact All-N Tight Secondary-Iterate Bounds for FPGM1 and FPGM2 (Taylor–Hendrickx–Glineur, SIOPT 2017, Table 1)

Exact all-horizon (`N >= 1`) proofs and standalone zero-float rational verification certificates for the remaining open secondary-iterate (`x_N`) entries of Table 1 (`Tab:PFGM_Conj`, Section 4.2.2) in:

> Adrien B. Taylor, Julien M. Hendrickx, and François Glineur, *"Exact Worst-Case Performance of First-Order Methods for Composite Convex Optimization"*, **SIAM Journal on Optimization** 27(3):1283–1313, 2017 (`DOI: 10.1137/16M108104X`, `arXiv:1512.07516v4`).

## Main Results (`alpha_k = (k-1)/(k+2)`, `gamma_k = (alpha_k + 1)/L`)

| Regime | FPGM1 (`x_N`, Col. 2) | FPGM2 (`x_N`, Col. 3) |
| :--- | :--- | :--- |
| Unconstrained (`F^(2) = 0`) | `2 L R^2 / (N^2 + 7N + 4)` (Theorem 1) | `2 L R^2 / (N^2 + 7N + 4)` (Theorem 1) |
| Constrained (`F^(2) in I_inf`) | `L R^2 / 4` (`N = 1`); `+inf` (`N >= 2`) (Theorem 3) | `2 L R^2 / (N(N + 7))` (Theorem 2) |
| Nonsmooth (`F^(2) in F_{0,inf}`) | `L R^2 / 4` (`N = 1`); `+inf` (`N >= 2`) (Theorem 3) | `2 L R^2 / (N(N + 7))` (Theorem 2) |

- **Theorem 1 (Unconstrained Secondary Iterate `x_N`):** Tight all-horizon upper bound `2 L R^2 / (N^2 + 7N + 4)` for every `N >= 1` via closed-form Lyapunov matrices yielding an exact rank-2 two-square decomposition for every interior step (`2 <= k <= N-2`) with zero negative coefficients in `Z_{>=0}[u, m]` and `Z_{>=0}[n]`, attained by the 1D Huber function.
- **Theorem 2 (Constrained & Nonsmooth Composite FPGM2 `x_N`):** Tight all-horizon upper bound `2 L R^2 / (N(N + 7))` for every `N >= 1` by adding consecutive subdifferential monotonicity `rho_k <s_{k+1} - s_k, x_{k+1} - x_k> >= 0` (`rho_k = ((k+1)/(k+3)) ta_k^(0)`) to overcome the pure-forward-chain indefiniteness barrier (`8 <= N <= 15`), eliminating all smooth gradients `g_0, ..., g_N` identically and certifying the remaining rank-2 state Lyapunov matrices over `Z_{>=0}[u, m]` and `Z_{>=0}[n]`, with exact 1D attainment in both `I_inf` and `F_{0,inf}`.
- **Theorem 3 (FPGM1 Secondary Iterate `x_N`):** Exact `N = 1` boundary (`alpha_1 = 0 => x_1 = y_1`, tight `L R^2 / 4`, refining THG's prose remark `"for any N >= 1"` to the exact threshold `N >= 2`) and explicit closed-form 1D infeasibility (`+inf` over `I_inf`) and unboundedness (`-> +inf` over `F_{0,inf}`) witnesses for every `N >= 2`.

## Verification

Requires only Python 3 standard library (`fractions`, `time`), with zero floating-point literals/calls and zero `assert` statements (`-O`-safe):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proof of Lemmas 1.1–1.3 and Theorems 1–3.
- `verify.py` — Standalone exact rational symbolic + finite-horizon (`N = 1..12` global PEP `LDL^T`, `N = 1..25` witnesses) verifier.
- `prior-art.json` — Literature survey and scope notes through December 3, 2026.
- `verify.sh` — One-command reproduction entry point.
- `LICENSE` — MIT License.
