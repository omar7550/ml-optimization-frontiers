# Resolution of Azizzadenesheli–Lazaric–Anandkumar (COLT 2016): *Approximate Planning of POMDPs in the class of Memoryless Policies*

Self-contained mathematical proofs, prior-art ledger, and zero-float exact rational verification suite addressing:

> Kamyar Azizzadenesheli, Alessandro Lazaric, and Animashree Anandkumar, *"Open Problem: Approximate Planning of POMDPs in the class of Memoryless Policies"*, Proceedings of the 29th Annual Conference on Learning Theory (COLT 2016), PMLR Vol. 49, pp. 1639–1642 ([PMLR](https://proceedings.mlr.press/v49/azizzadenesheli16b.html), [arXiv:1608.04996](https://arxiv.org/abs/1608.04996)).

## Main Results (`proof.pdf`)

1. **Theorem 1 (Strong Additive & Multiplicative Inapproximability via Elementary 3-SAT — No PCP Required):** For every polynomial-time computable rational revealing parameter `sigma in (0, 1)` (and separately at deterministic observations `sigma = 0`) and rational `delta in (0, 1/2)` with `poly(X)` encoding length, both policy-output approximation (`eta(pi; M) >= eta*(M) - (1 - 3*delta/2)` or `>= delta * eta*(M)`) and promise-value decision (`eta*(M) > 1 - delta` vs. `< delta/2`, with consequences ruling out two-sided numerical error `< (1/2)(1 - 3*delta/2)` and sound lower estimation within `1 - 3*delta/2`; parameter-choice corollary `< 1/2 - eps'` for any constant `eps' in (0, 1/2)`) are **NP-hard** on **strictly ergodic**, **`sigma`-state-revealing** (`sigma_min(O) >= sigma` and `||Ov||_1 >= sigma ||v||_1`), binary-action, binary-reward average-reward POMDPs with polynomial mixing time and every positive transition probability `>= Theta((1 - sigma)^3 eps^2 / X^2)`.
2. **Theorem 2 (Uniformly Constant Mixing Time & Constant Bias Span Inapproximability):** Pairing Lemma 1's gap-preserving distinct-variable padding with Håstad's (JACM 2001, Theorem 6.5) Gap-E3SAT yields a distinct-variable gap of `1` vs. `1 - 1/64`, establishing `(1 - eps)`-additive policy-output NP-hardness and promise-value decision hardness even under uniform `X`-independent 5-step Doeblin minorization `rho_0 = (1 - sigma)^3 delta^2 / 32768`, mixing time `tau_mix(1/4) <= 5 ceil(3 / rho_0) = O_{sigma, eps}(1)`, and bias span `sp(h_pi) <= 5 / rho_0 = 163840 / ((1 - sigma)^3 delta^2) = O_{sigma, eps}(1)`.
3. **Theorem 3 (Constant-Discount Transfer & Separation from History-Dependent Planning):** Using the exact telescoping bound `|V_pi^{(lambda)}(S) - eta(pi)| <= (1 - lambda) sp(h_pi)`, transfers Theorems 1–2 to normalized infinite-horizon discounted POMDPs at the `X`-independent constant discount factor `lambda = 1 - (1 - sigma)^3 eps^3 / 5242880`, separating stochastic memoryless planning (NP-hard within `1 - eps`) from history-dependent planning (polynomial at fixed `(lambda, eps)` and quasipolynomial `(XAY)^{O(sigma^{-4} log(XH/eps))}` for super-constant horizons under `sigma`-observability via Golowich, Moitra & Rohatgi, FOCS 2022).
4. **Theorem 4 (Minimal 3-State State-Only-Reward Separation & Irrationality):** Exhibits explicit minimal 3-state, 2-action, 2-observation strictly ergodic state-only binary-reward average-reward POMDPs achieving (a) deterministic optimum `< eps` vs. stochastic optimum `> 1 - eps` and (b) unique optimal ambiguous-observation probability `p* = (11 sqrt(2) - 12)/9` with irrational value `22(37 - 10 sqrt(2))/1169`, proves 3-state minimality under state-only rewards for arbitrary finite observation alphabets and action sets, and contrasts with a 2-state state-action reward example attaining `p* = sqrt(5) - 2`.
5. **Theorem 5 & Corollary 5b (Positive Tractability Regimes):** Constructs an **Ambiguous-Observation Simplex Lattice + Reduced-MDP Dual LP** algorithm with exact grid width `N = max(1, ceil((1 - sigma_min^state)(r_max + H) A / (4 eps)))`, solving at most `binom(N + A - 1, A - 1)^k <= (N + 1)^{k(A-1)}` unichain MDP LPs — a **fully polynomial additive approximation scheme under a polynomial grid-width promise** (constant `k, A`, `bits(H) = poly(L_in)`, and `N = poly(L_in, 1/eps)`, e.g., `r_max + H = poly(L_in, 1/eps)`), explicitly noting that binary-encoded `H = 2^{b-1}` or `r_max = 2^b` (even at `H = 0`) can make `N` exponential in input bit-length; whenever `(1 - sigma_min^state)(r_max + H) <= eps`, a single MDP LP suffices for arbitrary `k` (Corollary 5b).

## Prior-Art Credit

- **Asadi, Chatterjee, Saona & Shafiee (UAI 2025, PMLR 286, §3.3, Appendix B, Figure 3)** introduced the sequential clause-testing gadget against randomized memoryless policies in reachability POMDPs; our hardness contribution is the strictly ergodic, positively `sigma`-state-revealing, uniformly `O(1)`-mixing and `O(1)`-bias-span average-reward and constant-discount construction and analysis.
- Full prior-art attribution (Lusena et al. 2001, Vlassis–Littman–Barber 2012, Burago et al. 1996, Littman 1996, Bagnell et al. 2003, Montúfar et al. 2015, Müller–Montúfar 2022, Golowich–Moitra–Rohatgi 2022, Anderson–Montúfar 2026, Eberhard–Vernade–Mühlebach 2026, ORDOS-161; cutoff December 2, 2026) is recorded in `prior-art.json`.

## Verification

Requires only Python 3.12+ (pure standard library, zero third-party packages, zero floating-point arithmetic):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, scope statements, and prior-art positioning.
- `verify.py` — Pure-stdlib exact `int` / `fractions.Fraction` finite-instance verification suite (Checks 1–6).
- `prior-art.json` — Literature survey and attribution ledger (cutoff December 2, 2026).
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
