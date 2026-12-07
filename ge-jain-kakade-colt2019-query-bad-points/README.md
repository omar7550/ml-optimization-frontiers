# Resolution of Ge–Jain–Kakade–Kidambi–Nagaraj–Netrapalli (COLT 2019): *Do Good Algorithms Necessarily Query Bad Points?*

Self-contained mathematical proofs, prior-art ledger, and zero-float exact rational verification suite addressing:

> Rong Ge, Prateek Jain, Sham M. Kakade, Rahul Kidambi, Dheeraj M. Nagaraj, and Praneeth Netrapalli, *"Open Problem: Do Good Algorithms Necessarily Query Bad Points?"*, Proceedings of the 32nd Annual Conference on Learning Theory (COLT 2019), PMLR Vol. 99, pp. 3190–3193 ([PMLR](https://proceedings.mlr.press/v99/ge19b.html)).

## Main Results (`proof.pdf`)

1. **Theorem 1 (Discrete Query-Point Failure of Schedule-Free, Primal Averaging, and Cutkosky's Algorithm 2 on Special Case 2):**
   - For constant-step Schedule-Free SGD (`beta < 1`), proves an unconditional query-point lower bound `>= (1/2)(1 - beta)^2 gamma^2 h^2 sigma^2`, exact `Theta(1)` stability on `0 < gamma h (1 - beta) < 2`, `Omega(t)` / quadratic `>= (2/9) t^2` divergence at the boundary `gamma h (1 - beta) = 2`, and exponential divergence for `gamma h (1 - beta) > 2`.
   - For `beta = 1` (Primal Averaging), proves the exact discrete limit `lim_{t -> infty} E[F_h(w_t) - F_h(w*)] = gamma h sigma^2 / 6`.
   - For Cutkosky's Algorithm 2 (unrestricted FTL), proves exact discrete Lyapunov limits `kappa^2 / (4 kappa - 3)` (unit weights, Cor. 4) and `16 kappa^2 / (48 kappa - 21)` (linear weights, Cor. 5), both `Theta(kappa)`.
2. **Theorem 2 (Unconditional Impossibility for Arbitrary Non-Adaptive Linear Algorithms):** For *every* strictly lower-triangular non-adaptive linear algorithm `w_t = w_1 + sum_{j<t} alpha_j^{(t)} g_j`, proves `limsup_{T -> infty} E[F(w_T) - F(w*)] / (sigma^2 d / T) >= Omega(log kappa / log log kappa)` on both the additive Gaussian oracle and an explicit rank-1 streaming least-squares realization (Lemma 1.2).
3. **Theorem 3 & Proposition 3b (Sharp `Omega(sqrt(kappa))` Full-Spectrum Scale-Invariant Lower Bound vs. `O((log kappa)^2)` 2-Eigenvalue Separation):** Proves `V(L) >= (9/32) (kappa/(kappa-1))^2 sqrt(kappa)` (normalized excess risk `>= (9/64) (kappa/(kappa-1))^2 sqrt(kappa)`) for every scale-invariant resolvent family in `A_SI([mu, L])` via a direct Harnack inequality on `Re(q(s)) > 0`, contrasted with an explicit finite-dimensional discrete `m`-state controllable-canonical realization achieving `O((log kappa)^2)` on the 2-eigenvalue spectrum `{mu, L}`.
4. **Theorem 4 (Constructive Two-State Non-Adaptive Algorithm Achieving `O(sqrt(kappa) sigma^2 d / T)` Under Full Multiplicative Noise):** Constructs an explicit `O(1)`-memory two-state non-adaptive algorithm with rational gains `c_0 = s^2 + s/2`, `c_1 = -s^2 + 3s/2` (`s >= max(2, sqrt(kappa))`) and proves both non-asymptotic and asymptotic (`<= (3/4) s`) bounds under arbitrary `d`-dimensional streaming least squares with fourth-moment multiplicative covariate noise `E[||a||^2 a a^T] <= R^2 H`, certified via an exact Cayley–Hamilton Lyapunov basis and symbolic integer Bernstein polynomial certificate.
5. **Theorem 5 (Stochastic Gradient-Norm Query Characterization — Special Case 3 under Assumption (2)):** Establishes an exact bias/variance isomorphism between Assumption (3) excess risk and Assumption (2) squared gradient norm on quadratics, proving unconditional `Omega(log kappa / log log kappa)` strongly convex lower bounds at fixed initial gap `Delta > 0`, fixed-objective non-strongly-convex blowup `sup_{F in F_{0,L}(Delta)} limsup_T = +infty`, scale-invariant `(9/32) (kappa/(kappa-1))^2 sqrt(kappa)` lower bound, and a matching `(3/2) s = O(sqrt(kappa))` upper bound under fixed marginal coordinate second moments.

## Prior-Art Credit

- **Special Case 1** is credited to Cutkosky (ICML 2019, noting the unconstrained base learner needed to remain inside the scalar linear-span model) and Defazio et al. (NeurIPS 2024), with Brown (2025) and Hu et al. (2026) credited for related constant-step Schedule-Free analyses.
- **Deterministic (`sigma = 0`) Special Case 3** is credited to Vernimmen & Glineur (Sept 2026, `arXiv:2609.05710v1`, under the horizon-dependent quantifier `limsup_N N sup_F`).
- Full prior-art ledger (cutoff December 2, 2026) is recorded in `prior-art.json`.

## Verification

Requires only Python 3.12+ (pure standard library, zero third-party packages, zero floating-point arithmetic):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, scope statements, and open frontier.
- `verify.py` — Pure-stdlib exact `int` / `fractions.Fraction` verification suite (Checks 0–6, AST zero-float self-audit).
- `prior-art.json` — Literature survey and attribution ledger (cutoff December 2, 2026).
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
