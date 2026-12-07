# Exact PEP Frontiers for Random Reshuffling, Incremental Gradient, and SGD

Exact, zero-floating-point mathematical proofs and rationalized verification certificates separating **Random Reshuffling (`RR`)**, **Shuffle-Once (`SO`)**, **Cyclic Incremental Gradient (`IG`)**, **FlipFlop (`FF`)**, and **with-replacement `SGD`** on finite-sum smooth strongly convex objectives.

## Highlights

1. **Theorem 1 (Exact Finite-$n$ Stability Islands & Non-Commuting `SO`-vs-`RR`-vs-`SGD` Phase Transitions):** Exact super-$2/L$ stability islands for commuting quadratics (including the exact tangent bifurcation $\kappa_\star = 3 + 2\sqrt{2}$ and deadbeat $h = \kappa$), plus a 3-matrix non-commuting 2D quadratic with integer `LDL^T`-certified discrete Lyapunov functions realizing three strict regimes: `SO` diverges in $L^2$ from every $x_0 \neq 0$ while both `RR` and `SGD` contract ($\eta = 21/10$), and `RR` alone contracts while both `SO` and `SGD` diverge exponentially in $L^2$ from every $x_0 \neq 0$ ($\eta = 17/8$).
2. **Theorem 2 (Exact Rational Stationary MSE, Universal $h = 1$ Reversal, Even/Odd Parity Pole Cancellation, & Heterogeneous Variance Progression):** Exact all-$n$, all-$h \in (0, 2)$ rational stationary MSE formulas proving universal `RR`-vs-`SGD` sign reversal at $h = 1$, exact even/odd parity dichotomy for `SO` (double-pole blowup for even $n$ vs. unique second crossover $h_{\mathrm{SO}}^{\mathrm{cross}}(n) \in (1, 2)$ and exact finite boundary limit $(n + 1)\sigma^2/L^2$ for odd $n$ as $h \to 2^-$), and the exact heterogeneous-curvature mean-bias floor with `FF`/`RR`/`SO` geometric variance progression that strictly inverts across $P = 0$.
3. **Theorem 3 (Exact Finite-$n$ Permutation-Order Duality & Static Palindromic $\Theta(h^4)$ Separation):** Exact closed-form formulas for grouped, alternating, and static block-4 palindromic (Thue–Morse) orders achieving $\Theta(h^4)$ MSE, plus exact global worst-order duality across $h = 1$.
4. **Theorem 4 (Exact `LDL^T` Interpolating PEP Rebound Ceilings & Expected $L^2$ Reversal):** Exact rationalized `LDL^T` PEP epoch rebound ceilings $\Lambda_n(h)$ on $\mathcal{F}_{\mu, L}$ and an explicit 3-matrix interpolating quadratic witness at $h = 9/5 < 2$ where with-replacement `SGD` strictly beats `RR` in asymptotic expected $L^2$ contraction rate.
5. **Theorem 5 (Exact Non-Quadratic $C^{1,1}$ Stability Collapse & 1D Permutation-Dependent Stability Breaking):** Globally $C^{1,1}$ strongly convex piecewise-quadratic witnesses whose average is an exact 1D quadratic, proving strict four-way $L^2$-stability collapse $2/L = \eta_{\mathrm{stab}}^{\mathrm{IG}} = \eta_{\mathrm{stab}}^{\mathrm{SO}} < \eta_{\mathrm{stab}}^{\mathrm{RR}} < \eta_{\mathrm{stab}}^{\mathrm{SGD}} < \eta_{\mathrm{stab}}^{\mathrm{quad}}$ for all $0 < \mu < L$ and 1D permutation-dependent stability breaking (alternating order blows up exponentially while grouped order contracts exponentially for $n = 2m \ge 4$).

## Verification

Requires Python 3.12+ (standard library only; zero floating-point operations, zero external dependencies):

```bash
./verify.sh
```

`verify.py` executes **853 exact checks** across 8 sections (`14, 47, 94, 229, 137, 127, 146, 59`) under `python3 -B -I -O -W error` using pure `int`, `fractions.Fraction`, exact quadratic field $\mathbb{Q}(\sqrt{D})$, outward-rounded rational intervals, pivoted `LDL^T` PSD factorizations, AST purity self-audits, and fail-closed negative controls.

## Files

- `proof.pdf` — Complete mathematical statements, proofs, and prior-art demarcation.
- `verify.py` — Standalone zero-float pure-stdlib exact verifier (`853` checks).
- `prior-art.json` — Structured 5-venue prior-art and pedigree manifest.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
