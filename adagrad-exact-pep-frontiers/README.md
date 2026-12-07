# AdaGrad & AdaGrad-Norm Exact PEP, Step-Size Blowup, Limiting-Accumulator Phase Diagrams, Last-Iterate Descent, and Coordinate-vs-Norm Separation Frontiers

Exact deterministic performance estimation (PEP) theorems, sharp witnesses, and pure-Python zero-float rational/interval verification certificates for **AdaGrad-Norm** (Ward, Wu, & Bottou, *ICML* 2019 / *JMLR* 2020) and **Coordinate AdaGrad** (Duchi, Hazan, & Singer, *JMLR* 2011; McMahan & Streeter, *COLT* 2010) on smooth convex ($\mathcal{F}_{0,L}$) and smooth strongly convex ($\mathcal{F}_{\mu,L}$) functions.

## Headline Results (`proof.pdf`)

1. **Theorem 1 — Exact 1-Step PEP Frontiers, Overshoot-to-Descent Phase Transition, & Blowup Separations:**
   - Proves the exact 1-step smooth-convex worst-case function-ratio ceiling and overshoot-to-descent threshold at $b_{\mathrm{crit}} = \frac{\eta L}{2}$, distinguishing 1D vs. $d \ge 2$ and post-update vs. pre-update AdaGrad-Norm conventions.
   - Establishes sharp dimensional and convention-dependent blowup ceilings in $d \ge 2$ together with explicit quadratic and $C^{1,1}$ attaining witnesses.
2. **Theorem 2 — Exact Limiting-Accumulator Sandwich & Under-Damped vs. Over-Damped Phase Diagram:**
   - Proves a universal two-sided algebraic sandwich for the limiting accumulator $b_\infty$ on $\mathcal{F}_{0,L}(\mathcal{H})$ with exact quadratic-root upper bound $b_{\mathrm{ub}}$ and convexity lower bound $b_0 + \frac{f(x_0) - f^*}{2\eta}$.
   - Characterizes the exact critical crossover $b_{\mathrm{opt}} = \frac{\eta(L+\mu)}{2}$ separating under-damped oscillatory convergence from over-damped far-initialization slowdown, with exact surviving-spectrum asymptotic contraction rates and explicit crossing radii.
3. **Theorem 3 — Explicit Last-Iterate $O(1/T)$ Rate & Simultaneous Non-Monotonicity Obstructions:**
   - Proves an explicit finite-$T$ last-iterate smooth-convex $O(1/T)$ rate (strictly improving prior deterministic last-iterate bounds across every scale $u = D_0^2/\eta^2 > 0$, and asymptotically within a factor of $2$ of the $L D_0^2/(2T)$ benchmark with exact finite-$T$ ratio $2 + 1/T$) via exact $2 \times 2$ pivoted $LDL^\top$ Gram certificates.
   - Pairs the rate with explicit exact-rational witnesses demonstrating simultaneous objective, distance, and gradient-norm non-monotonicity inside the convergent regime.
4. **Theorem 4 — Exact Axis-Aligned $\Theta(\kappa)$ Coordinate-AdaGrad Speedup Over AdaGrad-Norm:**
   - Proves that on axis-aligned ill-conditioned $\mathcal{F}_{\mu,L}$ quadratics, Coordinate AdaGrad decouples coordinate-wise accumulators and achieves an unbounded $\Theta(\kappa)$ convergence speedup over AdaGrad-Norm, certified via exact rational interval trajectories.
5. **Theorem 5 — Exact Rotated-Basis Collapse & Bidirectional Reversal Between Coordinate AdaGrad and AdaGrad-Norm:**
   - Derives the exact $2 \times 2$ rotated-basis condition number law (connecting to Forsythe & Straus, *Proc. AMS* 1955 on Property-A matrices), proves collapse of the diagonal speedup at $45^\circ$ rotation, and establishes explicit rotated-basis regimes where AdaGrad-Norm strictly outperforms Coordinate AdaGrad.

## Exact Verification

All 1,324 algebraic identities, pivoted $LDL^\top$ PSD Gram certificates, rational interval trajectory enclosures, schema checks, and fail-closed negative controls execute in pure Python 3 standard library with zero floating-point arithmetic (`float`/`complex` literals and calls, `assert`, `/`, and `**` are statically banned by the built-in AST self-audit):

```bash
./verify.sh
```

Expected output:

```text
ALL VERIFICATION CHECKS PASSED.
  0_ast_hygiene: 14 exact checks
  0_prior_art_json: 33 exact checks
  1_theorem1_1step_pep_and_blowup: 377 exact checks
  2_theorem2_limiting_accumulator_phase_diagram: 172 exact checks
  3_theorem3_last_iterate_and_nonmonotonicity: 202 exact checks
  4_theorem4_axis_aligned_coordinate_speedup: 129 exact checks
  5_theorem5_rotated_basis_collapse_and_reversal: 361 exact checks
  6_negative_controls: 36 exact checks
  TOTAL: 1324 exact checks
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–5 and explicit prior-art positioning.
- `verify.py` — Standalone zero-float `-O`-safe exact rational/interval verification suite (`1,324` checks).
- `prior-art.json` — Structured 5-angle prior-art audit metadata (`step0-prior-art-v2`).
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
