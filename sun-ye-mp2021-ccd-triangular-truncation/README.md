# Exact Effective-Rank Triangular Truncation and Resolution of the Sun–Ye (2021) Cyclic Coordinate Descent Conjectures

Analytical proof and zero-float exact-rational verifier resolving Section 4.4 Conjecture 4.1 and the uniform conjectured cyclic coordinate descent (C-CD) operation complexity bound $B_{\mathrm{conj}}$ of:

> Ruoyu Sun and Yinyu Ye,
> *"Worst-case complexity of cyclic coordinate descent: $O(n^2)$ gap with randomized version"*,
> *Mathematical Programming*, 185:487–520, 2021 (`DOI: 10.1007/s10107-019-01437-5`, `arXiv:1604.07130v2`).

## Main Results

Let $A \in \mathbb{R}^{n \times n}$ be symmetric positive semidefinite with equal diagonal entries $d > 0$, spectral-to-average ratio $\tau(A) = \|A\| / d \in [1, n]$, effective rank $r_{\mathrm{eff}}(A) = \operatorname{tr}(A)/\|A\| = n / \tau(A)$, and lower triangular part $\Gamma = T_n(A)$.

1. **Self-Contained Dyadic Effective-Rank Upper Bound (Theorem 1):** For every nonzero symmetric PSD matrix $A \in \mathbb{R}^{n \times n}$ (not necessarily equal-diagonal),
   $$\|T_n(A)\| \le \min\!\left\{\sqrt{r_{\mathrm{eff}}(A)},\;\; 1 + \frac{2e}{\ln 3}\ln\!\big(r_{\mathrm{eff}}(A)\big)\right\} \|A\| \le \Big(1 + 5\ln\!\big(r_{\mathrm{eff}}(A)\big)\Big)\|A\|,$$
   proved without external Schatten-class machinery via elementary $p = 2^m$ Cauchy–Schwarz non-commutative Hölder and skew-symmetric Riesz inequalities (refining with an explicit constant the $O(1 + \ln r_{\mathrm{eff}})$ order implicit in Oswald & Zhou 2015, *Linear Algebra Appl.* 478:131–161, Theorem 4; cf. MathOverflow answer `181917`).
2. **Complete Refutation of Conjecture 4.1 and Sharp Minimax Transition (Theorem 2):** Conjecture 4.1 is false for every pair of constants $C_1, C_2 > 0$ (both PSD and strictly PD) and fails for every threshold $\tau_0(n) = o(n)$ via block-replicated liftings of the Oswald (1994) / Oswald–Zhou (2015) purely rational Toeplitz seed and the Zhou (2016) modulated circulant half-band seed (yielding the sharp fixed-$r$ constant $\frac{1}{2\pi}$). Across all $n \ge 2$ and $\tau \in [1, n]$,
   $$\sup_{\substack{A \succeq 0,\; A_{ii} = \text{const} > 0 \\ \tau(A) \ge \tau}} \frac{\|\Gamma(A)\|}{\|A\|} = \Theta\!\left(1 + \ln\!\left(\frac{n}{\tau}\right)\right).$$
   Uniform boundedness $\|\Gamma\| \le C_2 \|A\|$ holds if and only if $\tau = \Omega(n)$, not $\tau \ge C_1 \log^2 n$.
3. **Upgraded All-$\tau$ C-CD Upper Bound and Large-$\kappa$ Refutation of $B_{\mathrm{conj}}$ (Theorem 3):**
   - **Upper bound (Part 3A):** Tightens Proposition 3.1 to $O(\tau \kappa (1 + \ln(n/\tau))^2 (1 + \log(1/\delta)))$ cycles ($O(n^2 \tau \kappa (1 + \ln(n/\tau))^2 (1 + \log(1/\delta)))$ operations in Sun & Ye's dense-sweep model).
   - **Lower bound (Part 3B):** Using exact normality of the kernel-compressed operator $Q_0 \Gamma_0 Q_0 = \frac{1}{2} Q_0 + K$, establishes the exact $\varepsilon \to 0^+$ spectral-radius limit and single real trajectory lower bound requiring $\Omega(\tau \kappa \ln^2(n/\tau) \log(1/\gamma))$ cycles for all sufficiently large $\kappa$ and $\gamma \in (0, 1/4]$ (and $\Omega(\tau \kappa \ln^2(n/\tau)\log(\frac{1+\gamma}{2\gamma}))$ for any $\gamma \in (0, 1)$), refuting Sun & Ye's uniform bound $B_{\mathrm{conj}} = O(n^2 \kappa \max\{\tau, C \log^2 n\})$ across $1 \ll \tau \ll n$ in their dense-sweep model (by $\Theta(\tau)$ for $1 \ll \tau \ll \ln^2 n$ and $\Theta(\ln^2(n/\tau))$ for $\ln^2 n \lesssim \tau \ll n$). Explicitly notes the small-$\kappa$ boundary (at minimal feasible $\kappa = \tau(n-1)/(n-\tau)$, the trace forces a rank-1-plus-identity spectrum with $O(\tau\kappa)$ cycles) and the $O(n + m^2)$ specialized block-sum sweep.

## Verification

Requires only Python 3.10+ (standard library only; zero floating-point arithmetic, `-O` safe).

```bash
./verify.sh
```

## Files

- [`proof.pdf`](proof.pdf) — Complete self-contained proofs of Theorems 1–3, predecessor attribution, and scope notes.
- [`verify.py`](verify.py) — Zero-float exact-rational verifier checking 873 gates across Theorems 1–3 (including exact `LDL^T`, exact C-CD cycles, exact `B_6` projection & normality, concrete `(C_1, C_2)` refutation witnesses, and negative controls).
- [`prior-art.json`](prior-art.json) — Literature and prior-art sweep record.
- [`verify.sh`](verify.sh) — One-command reproduction entry point.
