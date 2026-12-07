# Exact Tight Contraction Factors, Over-Relaxation Ceiling, 3-Cyclic Extragradient Trichotomy, and Strict 2-Step Submultiplicativity for Tseng's FBF Splitting

Exact closed-form performance-estimation theorems and machine-verified rational sum-of-squares ($LDL^\top$) proofs for Paul Tseng's Forward–Backward–Forward (FBF) splitting method (*SIAM J. Control Optim.* 38(2):431–446, 2000, DOI `10.1137/S0363012998338806`) on monotone inclusions $0 \in A(x) + B(x)$ with $A \in \mathcal{M}_{\mu_A}(\mathcal{H})$ and $B \in \mathcal{M}_{\mu_B}(\mathcal{H}) \cap \mathcal{L}_L(\mathcal{H})$.

## Main Results (`proof.pdf`)

1. **Theorem 1 — Universal Exact 1-Step Contraction of Tseng's FBF:**
   For all $\mu_A \ge 0$, $0 \le \mu_B \le L$, $\mu = \mu_A + \mu_B > 0$, and $\gamma \in (0, 1/L)$, the exact worst-case 1-step contraction factor is
   $$\rho_{\mathrm{FBF}}(\gamma; \mu, L) = 1 - \frac{\gamma\mu(1 - \gamma L)}{1 - \gamma L + \gamma\mu} = \frac{1 - \gamma L + \gamma^2 \mu L}{1 - \gamma L + \gamma\mu},$$
   certified by an exact 2-square $LDL^\top$ identity over $\mathbb{Q}(\gamma, \mu_A, \mu_B, L)$ and attained in $\mathbb{R}^1$ by $A(x) = \mu_A x$ and a $C^{1,1}$ gradient $B = \nabla f$ (zero interpolation gap across all four nested operator classes). It achieves its unique minimum $\rho^*_{\mathrm{FBF}} = 1 - \frac{\mu}{(\sqrt{L} + \sqrt{\mu})^2}$ at $\gamma^*_{\mathrm{FBF}} = \frac{1}{L + \sqrt{\mu L}}$, strictly beats the classical energy bound by an exact single-monomial excess, and strictly exceeds every bounded normal linear operator in the unconstrained setting $A = 0$ whenever $\mu_B < L$.

2. **Theorem 2 — Exact Regime-I Over-Relaxation Certificate & Universal Contractive Ceiling $\Lambda$:**
   For relaxed FBF with $0 < \lambda \le \lambda_{\mathrm{crit}}(\gamma; \mu, L) := \frac{2(1 - \gamma L + \gamma\mu)}{1 - \gamma^2 L^2 + 2\gamma\mu} \in (1, 2)$, the exact 1-step rate is $\rho(\gamma, \lambda; \mu, L) = 1 - \frac{\lambda\gamma\mu(1 - \gamma L)}{1 - \gamma L + \gamma\mu}$, optimized along $\lambda = \lambda_{\mathrm{crit}}(\gamma)$ at $\gamma^{**} = \frac{1}{L + \sqrt{2\mu L}}$ with $\rho^{**}_{\mathrm{RegI}} = \frac{L + \sqrt{2\mu L}}{L + \sqrt{2\mu L} + \mu} < \rho^*_{\mathrm{FBF}}$. Globally in $\dim(\mathcal{H}) \ge 2$, $\Lambda(\gamma; \mu_B, L) := \frac{2(1 - \gamma\mu_B)}{1 - 2\gamma\mu_B + \gamma^2 L^2}$ is the **exact universal contractive relaxation ceiling** (uniform strict contraction for all $\lambda < \Lambda$, sharp failure for all $\lambda \ge \Lambda$), revealing symmetry breaking between $\mu_A$ and $\mu_B$.

3. **Theorem 3 — Exact 3-Way Trichotomy Between Tseng's FBF and Korpelevich's Extragradient (EG):**
   - **(a) Convex subdifferentials ($A = \partial g$, $\mu_A = 0, \mu_B > 0$):** Exact 3-square SOS proof via 3-cyclic monotonicity showing (EG) has the identical worst-case 1-step contraction factor $\rho_{\mathrm{FBF}}(\gamma; 0, \mu_B, L)$ over $g \in \mathcal{F}_{0, \infty}(\mathcal{H})$.
   - **(b) Strongly convex subdifferentials ($A = \partial g$, $\mu_A > 0, \mu_B = 0$):** Exact 2-square SOS upper bound strictly beating $\rho_{\mathrm{FBF}}^2$ on all $(0, 1/L)$ and certifying strict contraction beyond $\gamma = 1/L$ up to $\gamma^2 L^2 < \frac{(1 + \gamma\mu_A)(2 + \gamma\mu_A)}{2}$ (unbounded step size $\gamma > 0$ whenever $\mu_A \ge \sqrt{2}\,L$).
   - **(c) General maximally monotone $A \in \mathcal{M}_0$:** All-$\gamma > 0$ analytic exponential divergence family for resolvent EG (while FBF contracts for $\gamma L < 1$), strongly monotone $\mu_B > 0$ divergence witness, and exact cubic 1-step expansion threshold $u^3 - 2u^2 + 4u - 2 = 0$ ($u_{\mathrm{exp}} \approx 0.638897$) on the $\frac{1}{L}$-cocoercive quadratic gradient $B = \operatorname{diag}(0, L)$.

4. **Theorem 4 — Strict 2-Step Submultiplicativity:**
   In every nonzero real Hilbert space $\mathcal{H}$, $\sup \frac{\|x_2 - x^*\|}{\|x_0 - x^*\|} \le \rho_{2,\mathrm{SDP}} < \rho_{\mathrm{FBF}}^2$ whenever $\mu_B < L$, with equality iff $\mu_B = L$.

## Exact Verification

`verify.py` uses pure Python 3 stdlib only (`fractions.Fraction` and exact integers; zero floating-point/complex arithmetic, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs, honest scope, open questions, and references.
- `verify.py` — Standalone exact rational verification suite (`python3 -I -O verify.py`).
- `prior-art.json` — Live citation pedigree and literature/repository prior-art audit log.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
