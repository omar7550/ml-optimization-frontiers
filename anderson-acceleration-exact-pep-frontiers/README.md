# Anderson Acceleration (`AA(m)`, Type-I vs. Type-II, & Step-Norm Tikhonov `SN-RNA`) Exact PEP Frontiers

Self-contained mathematical monograph (`proof.pdf`), structured prior-art dossier (`prior-art.json`), and zero-float rational verifier (`verify.py`, **1,316 exact checks**).

## Summary of Main Results

1. **Theorem 1 — Exact 1-Step & 2-Step Damped `AA(1)` PEP Frontiers & Minimax Saddle-Point Damping:**
   - Exact worst-case 1-step arbitrary-history and 2-step Picard-initialized contraction frontiers over strongly convex quadratics $\mathcal{Q}_{\mu,L}(\mathcal{H})$ with exact pivoted rational $LDL^\top$ certificates, minimax saddle-point damping $\beta^\star$, and exact over-mixing rebound thresholds.
2. **Theorem 2 — Exact Non-Monotonicity Rebound Ceilings for Arbitrary-Memory `AA(m)` & `SN-RNA` Phase Transition:**
   - Exact arbitrary-memory rebound ceiling on $\mathcal{Q}_{\mu,L}(\mathcal{H})$ and exact step-norm Tikhonov regularization ($\mathrm{SN\text{-}RNA}(m,\lambda)$) phase transition governing strict monotone suppression versus non-monotone overshoot, including exact cubic boundary characterization.
3. **Theorem 3 — Exact Type-I vs. Type-II `AA(1)` Singularity Bifurcation & Bidirectional Separation:**
   - Exact singularity boundary where Type-I `AA(1)` suffers unbounded step blow-up ($\langle \Delta x_k, \Delta r_k \rangle = 0$) while Type-II remains well-posed, paired with exact bidirectional separation witnesses where Type-I strictly beats Type-II and vice versa.
4. **Theorem 4 — Non-Quadratic $C^{1,1}$ Strongly Convex Obstructions, Uniform Trapping Contraction, & Golden-Ratio Safeguarding:**
   - Exact non-quadratic $C^{1,1}$ obstruction witnesses, uniform trapping contraction regime, and scoped golden-ratio safeguarding bifurcation separating unguarded divergence from safeguarded global contraction.
5. **Theorem 5 — Exact Finite-Step Separations Among `AA(m)`, `GD`, `HB`, `NAG`, and `GMRES`:**
   - Exact rational finite-step separation instances contrasting `AA(m)` against Gradient Descent (`GD`), Heavy Ball (`HB`), Nesterov Accelerated Gradient (`NAG`), and `GMRES` (including exact finite termination witnesses).

## Verification

Requires Python 3.10+ (standard library only, zero floating-point arithmetic):

```bash
sha256sum -c --strict CHECKSUMS.sha256
./verify.sh
```

The paper is shipped exclusively as [`proof.pdf`](./proof.pdf).
