# Exact Characterization and Full Real-Domain Optimality of Length-2 and Length-3 Straightforward Stepsize Patterns

Complete resolution of the Section 3.3 Conjecture of Benjamin Grimmer (*"Provably Faster Gradient Descent via Long Steps"*, *SIAM Journal on Optimization* **34**(3), 2588–2608, 2024, DOI [`10.1137/23M1588408`](https://epubs.siam.org/doi/10.1137/23M1588408), [`arXiv:2307.06324v5`](https://arxiv.org/abs/2307.06324)), with standalone zero-float exact rational/symbolic verification.

## Problem Statement

> *"Based on numerical exploration, we conjecture that patterns of the form $(3 - \eta, 1.5)$ are the longest straightforward patterns of length two and $(1.5, 5 - \eta, 1.5)$ are the longest of length three."* — Grimmer (SIOPT 2024, `arXiv:2307.06324v5`, Section 3.3, p. 14).

## Main Results (`proof.pdf`)

1. **Master Reduction Theorem (Theorem 2.2, arbitrary $t \ge 1$, real domain $h \in \mathbb{R}^t$ with $S(h) > 0$):** Any nonnegative flow $\lambda$ on $\{0,\dots,t\}^2$ with $\sum_{i,j}\lambda_{i,j}(e_j - e_i) = e_t - e_0$, $M_h(\lambda) \succ 0$, and $c := 2 M_h(\lambda)\mathbf{1} \ge 0$ lifts via $\gamma_{\star,0} = c_0$, $\gamma_{\star,k} = \gamma_{k,0} = c_k$ ($1 \le k \le t$) to an entrywise-nonnegative certificate $(\lambda, \gamma) \in S_{h,0,\Delta}$ with explicit positive real threshold $\Delta \in (0, 1/2]$ (rational whenever $h, \lambda$ are rational), certifying $h \in \mathcal{S}_t$.
2. **Theorem 1 ($t = 2$, Exact Positive-Orthant Characterization & Full Real-Domain Optimality):**
   - For every fixed dimension $n \ge 1$, the positive-orthant straightforward set is exactly
     $$\mathcal{S}_2^+ = \mathcal{R}_2 := \{(h_0, h_1) \in \mathbb{R}_{>0}^2 : (h_0 - 1)^2 < 2h_1 + 1,\ (h_1 - 1)^2 < 2h_0 + 1,\ |(1 - h_0)(1 - h_1)| < 1\},$$
     while $\mathcal{S}_2 \subset \mathbb{R}^2$ strictly contains $\mathcal{S}_2^+$ (e.g., $(-1/4, 1) \in \mathcal{S}_2 \setminus \mathcal{S}_2^+$).
   - Over Grimmer's full real domain $\mathcal{S}_2 \subset \mathbb{R}^2$, $\sup_{\mathcal{S}_2}(h_0 + h_1) = 9/2$, with exact unique closure maximizers $(3, 3/2)$ and its time-reversal $(3/2, 3)$ on $\overline{\mathcal{S}_2}$.
3. **Theorem 2 ($t = 3$, Exact Analytical Certificate for All $\eta \in (0, 5)$):** For every $\eta \in (0, 5)$, $h(\eta) = (3/2, 5 - \eta, 3/2) \in \mathcal{S}_3^+$ is certified by an explicit linear-in-$\eta$, entrywise-nonnegative pair $(\lambda(\eta), \gamma(\eta)) \in S_{h(\eta), 0, \eta / 2^{18}}$, proved via exact symbolic rank-3 $LDL^T$ over $\mathbb{Q}(\eta)$ and exact Möbius–Bernstein positivity of all five leading principal minors.
4. **Theorem 3 ($t = 3$, Full Real-Domain Global Upper Bound & Unique Maximizer):** Over Grimmer's full real domain $\mathcal{S}_3 \subset \mathbb{R}^3$ (for every fixed dimension $n \ge 2$ and in the dimension-free PEP formulation), every $h \in \mathcal{S}_3$ satisfies strictly $h_0 + h_1 + h_2 < 8$, and $(3/2, 5, 3/2)$ is the unique maximizer on $\overline{\mathcal{S}_3}$ (proved via Lemma 5.0 excluding signed/zero-coordinate triples, seven explicit 1D $C^1$ convex $1$-smooth witnesses $P_1$–$P_7$, and two explicit 5-point 2D witnesses $P_8, P_9$).

## Relationship to Prior Art (`prior-art.json`)

- **Grimmer (SIOPT 2024, `arXiv:2307.06324v5`):** Proved $(3-\eta, 3/2) \in \mathcal{S}_2^+$ analytically (Theorem 3.2) and gave an exact single-instance multiplier table certificate for $(1.5, 4.9, 1.5)$ at $\Delta = 10^{-4}$ (Theorem 3.3).
- **Grimmer, Shu & Wang (`arXiv:2309.09961v2`; *INFORMS J. Optim.* 2025, `10.1287/ijoo.2024.0057` / `arXiv:2403.14045v4`):** Resolved Grimmer's asymptotic Conjecture 1.1; in `2309.09961v2`, Lemma 3.1 certified the uniformly scaled family $(1-\eta)(3/2, 5, 3/2)$, Theorem 3.4 proved the sharp bound $< 8$ restricted to *symmetric* triples ($h_0 = h_2$), and Propositions 3.4 & 3.6 gave the quadratic product obstruction and antecedents of $P_4$–$P_6$.
- **New here:** Complete exact characterization of $\mathcal{S}_2^+$ plus full real-domain $t=2$ optimality and uniqueness of both $(3, 3/2)$ and $(3/2, 3)$; the exact closed-form middle-step-only analytical family $(3/2, 5-\eta, 3/2)$ for all $\eta \in (0, 5)$; and the unrestricted (asymmetric and signed) $t=3$ global upper bound $< 8$ and unique closure maximizer $(3/2, 5, 3/2)$ over $\mathcal{S}_3 \subset \mathbb{R}^3$.

## Verification

Requires only Python 3 standard library (`fractions`, `itertools`), zero external dependencies, zero floating-point arithmetic, and zero `assert` statements (`-O` safe):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proof of Theorems 2.2, 1, 2, Lemma 5.0, and Theorem 3.
- `verify.py` — Standalone zero-float, `-O`-safe exact rational/symbolic verifier (9 suites).
- `prior-art.json` — Literature audit record through December 3, 2026.
- `verify.sh` — One-command reproducible verification entrypoint (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
