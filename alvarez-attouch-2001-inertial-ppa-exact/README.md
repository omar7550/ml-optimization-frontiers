# Exact Stability Frontier, Super-Over-Relaxation, Tight Contraction Factors, and Schwarz-Lemma Minimax Uniqueness for the Alvarez–Attouch Inertial Proximal Point Algorithm

Exact closed-form Lyapunov proofs, tight worst-case contraction factors, transfer-function minimax uniqueness, and pure-stdlib rational verification for the **Inertial Proximal Point Algorithm (iPPA)** of Felipe Alvarez & Hédy Attouch (*Set-Valued Analysis*, Vol. 9, Issue 1–2, pp. 3–11, 2001, DOI `10.1023/A:1011253113155`) and its relaxed inertial extensions (RIPA / iKM).

## Main Results (`proof.pdf`)

1. **Theorem 1 — Complete $(\alpha, \rho)$-Plane Weak-Convergence & Stability Classification on $\mathcal{M}_0$, plus Super-Over-Relaxation ($\rho > 2$):**
   - *Interior weak convergence & negative-inertia super-over-relaxation:* For every $\alpha \in (-1, 1)$ and $0 < \rho < \rho_{\mathrm{crit}}(\alpha) := \frac{2(1-\alpha)^2}{1-\alpha+2\alpha^2}$, an explicit positive-definite quadratic Lyapunov function $\tilde{V}_k$ with factored dissipation determinant certifies weak convergence and $O(1/N)$ residual rate across all nonlinear $A \in \mathcal{M}_0(\mathcal{H})$. Negative inertia $\alpha \in (-1, 0)$ breaks the classical $\rho < 2$ Krasnosel'skii–Mann relaxation barrier, peaking at $\rho_{\mathrm{crit}}(-1/3) = \frac{16}{7} > 2$.
   - *Exact critical-curve weak convergence:* On the entire boundary $\rho = \rho_{\mathrm{crit}}(\alpha)$ for $\alpha \in (-1, 1) \setminus \{0\}$—including Alvarez–Attouch's critical point $(\alpha, \rho) = (1/3, 1)$ and $(-1/3, 16/7)$—an exact rank-1 second-difference Lyapunov identity plus Landau–Kolmogorov telescoping and Opial's lemma proves weak convergence for every $A \in \mathcal{M}_0(\mathcal{H})$ (while $(0, 2)$ fails on $A = N_{\{0\}}$).
   - *Exact exterior sharpness:* An exact two-term Schur–Cohn polynomial plus strict root-modulus dominance proves full-sequence exponential divergence $\|x_k\| \to \infty$ even from $x_0 = x_{-1} \neq 0$ across every exterior parameter pair (including $\rho < 0$), confirming analytic sharpness of $\alpha < 1/3$ and $\rho_{\mathrm{crit}}(\alpha)$.

2. **Theorem 2 — Exact Two-Regime Contraction Factor, Optimal Inertia, and Super-Unit Inertia on $\mathcal{M}_\mu$ ($\tau = \gamma\mu > 0$):**
   - Exact stability interval $\left(-1 - \frac{\tau}{2},\; \frac{3 + 4\tau + 2\sqrt{2\tau(3+2\tau)}}{9}\right)$ (with super-unit inertia $\alpha \ge 1$ converging linearly for $\tau > 1/2$, and sustained oscillation failure at both endpoints for $\tau > 0$).
   - Exact two-regime worst-case contraction factor $r_{\mathrm{iPPA}}(\alpha, \tau)$ matching 1-step nonlinear quadratic Lyapunov contraction across $\mathcal{M}_\mu(\mathcal{H})$ (rank-2 SOS on the real branch, one-line rank-1 perfect-square identity on the skew branch) and asymptotic root-convergence in dimension $d \le 2$.
   - Unique optimal inertia $\alpha^*(\tau) = \frac{1}{3 + 4\tau}$ achieving $r_{\mathrm{iPPA}}^*(\tau) = \frac{1}{\sqrt{(1+\tau)(1+2\tau)}} < \frac{1}{1+\tau}$.

3. **Theorem 3 — Schwarz-Lemma Transfer-Function Minimax Uniqueness ("No Double Acceleration"):**
   For every causal, fixed-point-consistent, finite-memory stationary linear-feedback single-resolvent method on $\mathcal{M}_\mu(\mathbb{R}^2)$, the minimal-realization worst-case spectral radius satisfies $q_{\mathrm{min}} \ge \frac{1}{1 + 2\tau}$ (matching the disk-minimax bound of Azizian et al., AISTATS 2020, §4.3), with **equality if and only if** the transfer function equals $H^*(z) = \frac{2(1+\tau)}{(1+2\tau)z + 1}$. Within $m$-step RIPA, equality holds **uniquely** for memoryless pure over-relaxed PPA ($\alpha = 0, \rho^* = \frac{2(1+\tau)}{1+2\tau}$), which satisfies a zero-slack global nonlinear contraction identity.

4. **Theorem 4 — Exact Cyclic-Monotonicity Dichotomy ($\partial\mathcal{F}_{\mu, \infty}$ vs. $\mathcal{M}_\mu$):**
   At $\alpha_{\mathrm{NAG}}(\tau) = \frac{\sqrt{1+\tau}-\sqrt{\tau}}{\sqrt{1+\tau}+\sqrt{\tau}}$ (Güler 1992 / exact-prox Catalyst, Lin–Mairal–Harchaoui 2018), iPPA achieves the uniform $1 - \sqrt{\frac{\tau}{1+\tau}}$ Lyapunov guarantee on $\partial\mathcal{F}_{\mu,\infty}$ yet diverges exponentially on $\mathcal{M}_\mu(\mathbb{R}^2)$ for every $\tau \in (0, \tau_{\mathrm{div}})$ ($\tau_{\mathrm{div}} \approx 0.09383632$), witnessed cleanly at the exact Pythagorean point $\tau = \frac{49}{576}, \alpha_{\mathrm{NAG}} = \frac{9}{16}$.

## Exact Verification

`verify.py` uses pure Python 3 stdlib only (`fractions.Fraction` and exact integers; zero floating-point/complex arithmetic, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs, honest scope, open frontier, and references.
- `verify.py` — Standalone exact rational verification suite (`python3 -I -O verify.py`).
- `prior-art.json` — Live citation pedigree and literature/repository prior-art audit log.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
