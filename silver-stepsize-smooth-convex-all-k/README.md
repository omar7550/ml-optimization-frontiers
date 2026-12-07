# Exact Intermediate-Iterate PEP Certificates for the Smooth Convex Altschuler–Parrilo Silver Stepsize Schedule

Algebraic proofs, exact `Q(sqrt(2))` finite replay verifier, and prior-art ledger for the unmodified infinite smooth-convex Silver Stepsize Schedule `h_i = 1 + rho^{nu_2(i) - 1}` (`rho = 1 + sqrt(2)`, `a = 1/rho = sqrt(2) - 1`) of Altschuler and Parrilo ([arXiv:2309.16530](https://arxiv.org/abs/2309.16530)).

## Main Results (`proof.pdf`)

Let `tau(n) = sup (f(x_n) - f*) / (L ||x_0 - x*||^2)` over all `L`-smooth convex functions `F_{0, L}`:

1. **Exact All-`k` Intermediate Error Theorems (Theorem 1):**
   - `tau(2^k) = a^2 / 2` for all `k >= 1` (rank-1 PEP residual; also explicit rank-2 version for `k >= 2`),
   - `tau(2^k + 2^j) = a^4 / 2` for all `k >= 3, 1 <= j < k` (rank-1 for `k >= j + 2`, rank-2 for `k = j + 1`; with `n = 6` proved strictly larger via an explicit Huber counterexample),
   - `tau(2^k + 2^j - 1) = a^2 / (4 rho^j - 2)` for all `j >= 1, k >= j + 2` (rank-1 PEP residual).
2. **Sharp Uniform All-Horizon Envelope (§3):** `tau(n) <= a^2 / 2 = 1 / (2 rho^2)` for every `n >= 2` (the `n >= 2` cutoff is essential since `tau(1) = 1 / (4 sqrt(2) + 2) > a^2 / 2`), yielding `sup_{n >= 2} tau(n) = limsup_{n -> infty} tau(n) = 1 / (2 rho^2)` and `liminf_{n -> infty} tau(n) = 0`, both realized by the single fixed quadratic `x^2 / 2`.
3. **Sufficient Binary Criterion for Unbounded Hamming Weight (§6):** For `n = sum_{i=1}^w 2^{k_i}` (`1 <= k_1 < ... < k_w`), setting `E_0 = 0`, `E_i = 2i - k_i`, whenever `E_i <= 1 + min(E_0, ..., E_{i-1})` for every `1 <= i <= w`, `tau(n) = a^{2w} / 2`.

## Priority Scope & Prior-Art Credit

The novel contribution of this release is specifically the **matching upper PEP certificates** for all three smooth-convex Silver prefix families (yielding exact equalities on the stated ranges), the **sharp uniform upper envelope** `tau(n) <= 1 / (2 rho^2)` for `n >= 2`, and **§6's sufficient binary criterion**. Prior work already established:
- Completed-block exact rate `tau(2^k - 1) = 1 / (4 rho^k - 2)` and `s`-composable prefix potential: Wang, Ma, Yang & Zhou ([arXiv:2410.08890](https://arxiv.org/abs/2410.08890), Thm. 5.2) and Grimmer, Shu & Wang ([arXiv:2410.16249v2](https://arxiv.org/abs/2410.16249v2), Eq. (5), Prop. 1, Lemmas 6 & 15, Prop. 6).
- Matching lower bounds at `n = 2^k` and `n = 2^k + 2^j - 1` (asymmetric Huber witness): Jeong & Hong ([arXiv:2611.30100v1](https://arxiv.org/html/2611.30100v1#S1.SS4), Prop. 1.5, Eq. (1.13); see also Nov. 29 revision [v2](https://arxiv.org/abs/2611.30100v2)).
- Nonconvergence, numerical spike patterns, and related excursion bounds: Kornowski & Shamir (COLT 2024, Thm. 2 & Cor. 4), Vernimmen (Fig. 3.4), and Zhang, Lee, Du & Chen ([arXiv:2411.17668v2](https://arxiv.org/abs/2411.17668v2), Lemma 10).

Full literature record (cutoff December 3, 2026) is in `prior-art.json`.

## Verification

Runs an isolated, `-O`-safe Python 3.12 finite exact replay expanding **76** PEP certificates in `Q(sqrt(2))` (zero floats, zero `assert` statements; includes all 32 accepted and 31 rejected binary-criterion masks on positions `1..6` and an explicit rank-5 replay at `n = 170`):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Algebraic proofs, scope, and priority attribution.
- `verify.py` — Exact `Q(sqrt(2))` (`sympy`) finite replay of 76 PEP certificates, rank checks, and 1D witnesses.
- `prior-art.json` — Literature survey and attribution record (cutoff December 3, 2026).
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
