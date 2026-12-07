# Strict Pointwise Dominance Over Uniform Sampling on Multi-Arm Bernoulli & Binomial Bandits, Unconditional BAE Collapse, and Open-Gate Elimination Obstruction

Self-contained large-deviation proofs and exact zero-float rational-interval verification resolving **Chao Qin (COLT 2022) Open Problem 2** (*Optimal Best Arm Identification with Fixed Budget*, PMLR Vol. 178, pp. 5650–5654, [`arXiv:2303.00950`](https://arxiv.org/abs/2303.00950)) and the open multi-arm Bernoulli question of **Wang, Ariu, and Proutiere (ICML 2024)** ([`arXiv:2308.12000`](https://arxiv.org/abs/2308.12000)) affirmatively with **strict pointwise dominance everywhere** on all $K \ge 3$ Bernoulli and $\mathrm{Binomial}(M, p)$ bandits, together with exact unconditional batched-elimination and open-gate elimination characterizations across one-parameter natural exponential families (NEFs).

## Main Results (`proof.pdf`)

1. **Theorem 1 & Corollary 1.1 — Unconditional BAE Collapse & Compact-Domain Bound:**
   - Defines $\kappa_K(\mathcal{F}) := \inf_{\mu \in \mathcal{S}_K(\mathcal{F})} \Gamma_K(\mu)/\Gamma_2(\mu) \in [1, \frac{2(K-1)}{K}]$ and proves $\kappa_K(\mathcal{F}) = 1$ for **Bernoulli, Binomial$(M, p)$, Poisson, Exponential, Gamma$(r)$, Geometric, and Negative Binomial$(r)$** bandits ($K \ge 3$). Consequently, **every** unconditional Batched Arm Elimination schedule with first-batch fraction $\beta_K < 1$ fails to perform uniformly no worse than uniform sampling on all seven families.
   - Proves the explicit compact-domain variance-ratio lower bound $\kappa_K(\mathcal{F}_{[L, U]}) \ge 1 + c r + \frac{2 c r (1 - r)}{K^2} \ge 1 + c r$ ($c = \frac{K-2}{K}$, $r = \frac{v_{\min}}{v_{\max}}$), attaining the homoscedastic Gaussian ceiling $\frac{2(K-1)}{K}$ at $r = 1$ (recovering Imbens–Qin–Wager EC'25).
   - **Corollary 1.1:** Standard Successive Rejects satisfies $\beta_K^{\mathrm{SR}} = 1/\overline{\log}(K) < \frac{K}{2(K-1)}$ for every $K \ge 4$ (strict failure even on homoscedastic Gaussians for $K \ge 4$; weak tie at $K = 3$ on Gaussian; strict failure on Bernoulli at $K = 3$).
2. **Theorem 2 & Corollary 2.1 — Strict Pointwise Dominance Everywhere on $K \ge 3$ Bernoulli & $\mathrm{Binomial}(M, p)$ Bandits:**
   - Introduces the parameter-free **Adaptive KL-Gated Elimination (`AGE`)** algorithm with closed-form top-two gate $\alpha \cdot \min(\frac{1 - x_r}{1 - x_{[2]}}, 2) \ge 1$.
   - Proves via exact method of types, an exact integral-remainder binary KL inequality (**Lemma 2.1**), a uniform strict safety gap (**Lemma 2.2**), and $4$-strong convexity of binary KL that `AGE` strictly dominates uniform sampling's large-deviation error exponent at **every single instance** $\mu \in \mathcal{S}_K^{\mathrm{Ber}}$ (including equal-gap instances $\mu_2 = \dots = \mu_K$), with an explicit closed-form margin $\Delta_*(\mu) > 0$.
   - **Corollary 2.1** extends directly to $\mathrm{Binomial}(M, p)$ and provides an enhanced $K$-arm gate down to $\alpha = 1/(K-1)$.
3. **Theorem 3 — Upper-Tail Invariant $\Lambda_+(\mathcal{F})$ & Open-Gate Elimination Obstruction:**
   - Evaluates $\Lambda_+(\mathcal{F})$ in closed form: $+\infty$ (Bernoulli/Binomial), $2$ (Gaussian), $(1 - 2^{1-p})^{-1}$ (power-law $A(\theta) \sim c\theta^p$), and $1$ (**Poisson, Exponential, Gamma$(r)$, Geometric, Negative Binomial$(r)$**).
   - Proves via exponential tilting and SLLN that whenever $\Lambda_+(\mathcal{F}) = 1$, **no** uniform-prefix open-gate arm-elimination policy (fixed-checkpoint or continuously monitored at any $\alpha < 1$, Definition 4.1) can perform uniformly no worse than uniform sampling. (Whether non-elimination adaptive policies can dominate uniform sampling on $\Lambda_+ = 1$ families remains open.)
4. **Theorem 4 — Sharpness Converses & Reflected-Poisson Non-Necessity:**
   - Establishes exact sharpness $\inf_{\mu_1 \in (b, 1)} d_{\mathrm{Ber}}(a, \mu_1)/d_{\mathrm{Ber}}(b, \mu_1) = \frac{1-a}{1-b}$ for Lemma 2.1 and the pairwise KL safety certificate, vacuity of the top-two gate at $K = 2$ (matching Wang–Ariu–Proutiere ICML 2024), and proves via **reflected Poisson** ($A(\theta) = e^{-\theta}, V(\mu) = -\mu$ on $(-\infty, 0)$, where $v_{\min}/v_{\max} = 0$ yet $\kappa_K = \frac{2(K-1)}{K}$) that a positive variance ratio is sufficient for $\kappa_K > 1$ but not necessary even for attaining the Gaussian ceiling.

## Zero-Dependency Exact Verification

All 1,582 verification checks run in pure Python 3 stdlib using exact outward-rounded rational interval arithmetic (`fractions.Fraction`, `math.isqrt`, strictly fail-closed interval sorting `cur.lo >= nxt.hi`) with **zero floating-point operations**, **zero `assert` statements**, and **zero third-party dependencies**:

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, algorithm definition, scope boundaries, and references.
- `verify.py` — Standalone zero-float exact rational-interval verification suite (1,582 checks across 8 suites).
- `prior-art.json` — Literature verification and explicit partial-overlap attribution record.
- `verify.sh` — Reproducible one-command verification runner (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
