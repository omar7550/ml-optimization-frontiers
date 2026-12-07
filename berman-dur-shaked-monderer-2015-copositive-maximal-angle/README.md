# Maximal Angles of Sums of Acute Cones, $\mathcal{PSD}_n + \mathcal{N}_n$, and Low-Dimensional Copositive Cones

Self-contained proofs and an exact, zero-float, pure-stdlib Python verifier resolving the $\mathcal{PSD}_n + \mathcal{N}_n$ maximal-angle attainment and reduction problem for all finite $n \ge 2$, the $4 \times 4$ copositive maximal angle $\theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$, and the non-monotonic purity dichotomy across $n = 2, 3, 4, 5$:

- **Primary anchors:**
  - A. Berman, M. Dür, & N. Shaked-Monderer, *Open problems in the theory of completely positive and copositive matrices*, *Electronic Journal of Linear Algebra* **29**:46–58, 2015 (`DOI:10.13001/1081-3810.2943`), Section 3.3, pp. 51–52.
  - J.-B. Hiriart-Urruty & A. Seeger, *A Variational Approach to Copositive Matrices*, *SIAM Review* **52**(4):593–629, 2010 (`DOI:10.1137/090750391`).
  - F. Goldberg & N. Shaked-Monderer, *On the maximal angle between copositive matrices*, *Electronic Journal of Linear Algebra* **27**:837–850, 2014 (`DOI:10.13001/1081-3810.2842`, `arXiv:1307.7519v2`), Section 6, Remark 2.

## Main Results (`proof.pdf`)

1. **Theorem 1 (Universal Maximal-Angle Reduction for Sums of Acute Cones):**
   For any two nonempty acute convex cones $K_1, K_2$ in any real inner product space with non-acute sum ($c_* > 0$), $\theta_{\max}(K_1 + K_2) = \gamma(K_1, K_2) = \arccos(-c_*)$; in finite dimension with closed $K_1, K_2$ and pointed non-acute $K_1 + K_2$, $\theta_{\max}(K_1 + K_2)$ is always attained at a pure pair $(u, v) \in K_1 \times K_2$. Proposition 1.1 proves sharpness of both hypotheses via exact rational 3D counterexamples.
2. **Theorem 2 (Exact Orthogonal-Splitting Characterization):**
   For $0 < c_* < 1$, unit vectors $X = u_1 + v_1, Y = u_2 + v_2 \in K_1 + K_2$ attain $-\langle X, Y \rangle = c_*$ if and only if all four inner products $\langle u_1, u_2 \rangle = \langle v_1, v_2 \rangle = \langle u_1, v_1 \rangle = \langle u_2, v_2 \rangle = 0$ vanish, $\|u_1\|^2 = \|v_2\|^2 = t \in [0, 1]$, $\|v_1\|^2 = \|u_2\|^2 = 1 - t$, and each active pair attains $\gamma(K_1, K_2)$.
3. **Theorem 3 (Resolution of $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$ for All Finite $n \ge 2$, $\theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$, and $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5)$):**
   - $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$ for every $n \ge 2$, always attained at a pure pair $(P, N) \in \mathcal{PSD}_n \times \mathcal{N}_n$.
   - Combining with Diananda (1962) and Goldberg–Shaked-Monderer (2014, Theorem 8) gives $\theta_{\max}(\mathcal{COP}_2) = \theta_{\max}(\mathcal{COP}_3) = \theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$.
   - Combining with Zhang (2021, *ELA* 37) gives $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5 = \arccos(-(5+\sqrt{5})/10)$, and combining with Goldberg–Shaked-Monderer (2014, §3) gives $\theta_{\max}(\mathcal{PSD}_{10} + \mathcal{N}_{10}) = \gamma_{10} \ge \arccos(-\sqrt{8/15}) > \gamma_5$.
4. **Theorem 4 (Non-Monotonic Purity Dichotomy & Classification for $n = 2, 3, 4, 5$):**
   - $n \in \{2, 3\}$: every maximizing pair is pure (recovering Hiriart-Urruty & Seeger 2010 and Gourion 2025 Theorem 3.1 as an immediate corollary of Theorem 2).
   - $n = 4$: **non-pure** maximizing pairs exist and are completely classified up to permutation as a unique one-parameter $2 \oplus 2$ block-diagonal family $X(\theta), Y(\theta)$ ($\theta \in (0, \pi/2)$).
   - $n = 5$: every maximizing pair of $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5$ is **pure again** (using only $\gamma_5 > \frac{3\pi}{4}$, independent of Zhang's upper bound).

## Prior-Art Context (`prior-art.json`)

See `prior-art.json` for full literature attribution (including Hiriart-Urruty & Seeger 2010, Goldberg & Shaked-Monderer 2014, Zhang 2021, Gourion 2025 Theorem 3.1, and Yu & Zhang 2025) and explicit scope boundaries ($\theta_{\max}(\mathcal{COP}_n)$ for $n \ge 5$ and closed-form $\gamma_n$ for $n \ge 6$ remain open).

## Verification

Run the standalone pure-stdlib exact verifier (Python 3.10+, zero third-party dependencies, zero floating-point arithmetic, zero `assert` statements):

```bash
./verify.sh
```

`verify.py` executes **1,240 exact polynomial, $LDL^\top$, $\mathbb{Q}(\sqrt{2})/\mathbb{Q}(\sqrt{5})$, strict interval, obtuse stress-fixture, negative-control, and exhaustive $n \in \{4, 5\}$ graph classification checks** under `python3 -I -O`.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and all supporting lemmas.
- `verify.py` — Standalone exact verifier (1,240 checks).
- `prior-art.json` — Literature survey and prior-art attribution record.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
