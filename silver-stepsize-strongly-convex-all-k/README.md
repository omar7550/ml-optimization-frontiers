# Exact All-n Squared-Distance, Intermediate Objective-Gap, Envelope, and Spike Phase Transition for Strongly Convex Silver Stepsizes

Exact mathematical proofs and zero-float algebraic PEP certificates for the unmodified infinite strongly convex silver stepsize schedule $h^{(\infty)}$ of Altschuler and Parrilo (`arXiv:2309.07879`, Part I; `arXiv:2309.16530`, Part II) over $\mathcal{F}_{\mu, L}(\mathbb{R}^d)$ with $q = \mu/L = 1/\kappa \in (0, 1)$.

## Main Theorems
1. **Exact All-$n$ Squared-Distance Contraction (Theorem 1):** For every integer $n \ge 1$ and every $q \in (0, 1)$, $\delta(n; q) = \prod_{i=1}^n (1 - q h_i)^2$, strictly decreasing in $n$ and satisfying $\delta(2^k; q) < 4\tau_{2^k}^{\mathrm{AP}}$ at every power of two, establishing anytime silver acceleration in squared distance in the large-condition-number regime.
2. **Exact $\mathcal{F}_{q, 1}$ Suffix-Transfer Lemma (Theorem 2):** Exact comparison-point transfer identity for unmodified silver prefixes (both $M = 0$ and translated single-node $M > 0$ outgoing $\star$-mass with exact completed-square penalty $\mathrm{pen}_{\mathrm{exact}} = \frac{M^2 q^2}{4(1-q)^2 d_{\mathrm{in}}}$).
3. **Three Infinite Exact Intermediate Objective-Gap Families (Theorem 3):** Closed-form $\tau(n; q)$ across all $q \in (0, 1)$ for $n = 2^k$ ($k \ge 1$), $n = 2^k + 2^j - 1$ ($j \ge 1, k \ge j+2$), and $n = 2^k + 2^j$ ($j \ge 1, k \ge j+2$), with matching 1D extremizers and proof of sharpness of $k \ge j + 2$.
4. **Sharp All-Horizon Envelope & $\kappa_\star = \rho^2$ Spike Phase Transition (Theorem 4):** $\sup_{n \ge 2} \tau(n; q) = \tau(2; q)$, and the power-of-two spike ratio $\tau(2^k; q)/\tau(2^k - 1; q)$ strictly increases to $\frac{(\kappa - 1)^2}{4\kappa}$, exceeding $1$ if and only if $\kappa > \kappa_\star = \rho^2 = 3 + 2\sqrt{2}$.

## Independent Verification

Pure Python 3 standard library (`int`, `fractions.Fraction`, recursive `QuadField` tower, zero floats, including a full assembled $42\times 42$ Case 3B PEP certificate at $n = 40, q = 1/21$):

```bash
./verify.sh
```

## Files
- `proof.pdf` — Complete mathematical proofs and prior-art attribution.
- `verify.py` — Standalone zero-float verifier (131 exact checks + full $42\times 42$ Case 3B PEP).
- `prior-art.json` — Structured literature audit.
- `verify.sh` — Reproducible verification script.
- `LICENSE` — MIT License.
