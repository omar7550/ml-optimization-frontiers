# Exact Step-Size Stability Frontiers, Shifted-Snapshot Lyapunov Theory, and Super-$\frac{1}{L}$ / Super-$\frac{1}{2L}$ Convergence for Loopless SVRG and SAGA

Self-contained Hilbert-space proofs and an exact, zero-float, pure-stdlib Python symbolic/rational verifier establishing exact step-size stability frontiers, shifted-snapshot Lyapunov theory, and variance-cancelling nonlinear convergence guarantees for **L-SVRG** and **SAGA**:

- **Primary anchors:**
  - A. Defazio, F. Bach, & S. Lacoste-Julien, *SAGA: A Fast Incremental Gradient Method With Support for Non-Strongly Convex Composite Objectives*, *NeurIPS 2014* (`arXiv:1407.0202v3`).
  - D. Kovalev, S. Horváth, & P. Richtárik, *Don't Jump Through Hoops and Remove Those Loops: SVRG and Katyusha are Better Without the Outer Loop*, *ALT 2020*, PMLR 117:451–467 (`arXiv:1901.08689v2`).
  - T. Hofmann, A. Lucchi, S. Lacoste-Julien, & B. McWilliams, *Variance Reduced Stochastic Gradient Descent with Neighbors*, *NeurIPS 2015* (`arXiv:1506.03662v4`).

## Main Results (`proof.pdf`)

1. **Theorem 1 (Exact Necessary & Sufficient Nonlinear Stability Frontier of L-SVRG across All $p \in (0, 1]$):**
   Establishes the exact step-size stability frontier (uniformly over varying finite-sum sizes $n \ge 2$)
   $$0 < \gamma L < u_{\mathrm{LSVRG}}^\star(p) := 1 - \frac{3}{2} p + \sqrt{2 p(1 + p)} \in \Bigl(1,\; \frac{3}{2}\Bigr]$$
   via a zero-slack shifted-snapshot Lyapunov potential yielding $O(1/K)$ ergodic convergence and $L^2$ iterate boundedness on any real Hilbert space ($6\times$–$9\times$ larger than Kovalev–Horváth–Richtárik's $\frac{1}{6L}$), matched with zero gap by 1D Bernoulli-quadratic finite sums proving exponential mean-square divergence from every nonzero deterministic initialization (including canonical $w_0 = x_0 \neq 0$) for $u > u_{\mathrm{LSVRG}}^\star(p)$ and exact boundary last-iterate non-convergence with $\Sigma^\star \succ 0$ whenever $x^\star(p) \in \mathbb{Q}$.
2. **Theorem 2 (Strongly Convex L-SVRG — All-$q$ Feasible Step-Size Interval Beyond $\frac{1}{L}$ & Named Rate Comparisons):**
   Under $f_i \in \mathcal{F}_{0, L}(\mathcal{H})$ and $f \in \mathcal{F}_{\mu, L}(\mathcal{H})$ ($q = \mu/L \in (0, 1]$), establishes a 4-inequality bisymmetric Schur linear-contraction criterion for the $\rho$-dependent shifted-snapshot potential $V_k(\theta; c, \beta_{\mathrm{eq}})$:
   - At $\gamma = \frac{1}{2L}, \theta = \frac{1}{2}$, certifies $\rho_\star(p, q) = \min\{\frac{p}{2}, \frac{p q}{p + q}\}$ for **every** $(p, q) \in (0, 1]^2$ (complexity $\max\{2n, n + \kappa\}\log\frac{1}{\varepsilon}$ at $p = 1/n$), strictly beating KHR (2020) for all $q < 3p$ (by up to $6\times$), Hofmann et al. (2015) everywhere, and Fareed–Lodhi (`arXiv:2611.32751v1`) by up to $8\times$;
   - Certifies global nonlinear linear convergence across the entire open frontier $0 < \gamma L < u_{\mathrm{LSVRG}}^\star(p)$ — including $\gamma = \frac{1}{L}$ and $\gamma > \frac{1}{L}$ — for **every** $q \in (0, 1]$ (extending past Morin & Giselsson 2025's curvature-dependent $\frac{2}{(4-3q)L}$ ceiling for all $q \le \frac{2}{3}$, and certified up to $10.08\times \rho_{\mathrm{KHR}}$ at $u = \frac{11}{10}$).
3. **Theorem 3 (Exact $1$-Active Quadratic Stability Trichotomy for SAGA, Golden-Ratio Conjugate Ceiling $\varphi^{-1}$, & L-SVRG vs. SAGA Separation):**
   On the $1$-active 1D quadratic finite sum ($f_1(x) = \frac{L}{2}x^2, f_2 = \dots = f_n = 0$), establishes the exact stability trichotomy ($\rho < 1$ below, $\rho = 1$ with $\Sigma^\star \succ 0$ at, $\rho > 1$ with universal canonical-initialization divergence above) at
   $$u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) = \frac{n}{2(n - 1)}\left(\sqrt{\frac{10n - 9}{2n - 1}} - 1\right) \xrightarrow{n \to \infty} \frac{\sqrt{5} - 1}{2} = \varphi^{-1} \approx 0.618034,$$
   yielding strict all-$n$ separation $u_{\mathrm{SAGA}}^{\mathrm{quad}}(n) < 1 < u_{\mathrm{LSVRG}}^\star(1/n)$ (asymptotic ratio $\varphi \approx 1.618\times$).
4. **Theorem 4 (Variance-Cancelling Nonlinear Convergence of Convex SAGA Strictly Beyond $\frac{1}{2L}$ for Every Finite $n \ge 2$):**
   Proves global Hilbert-space $O(1/K)$ ergodic convergence and $L^2$ boundedness of convex ($\mu = 0$) SAGA for every $n \ge 2$ on
   $$0 < \gamma L < u_{\mathrm{SAGA}}^{\mathrm{nl}}(n) := \frac{2n^2 - 6n + 3 + \sqrt{12n^2 - 20n + 9}}{4(n - 1)^2} > \frac{1}{2}$$
   (strictly advancing past the uniform $\frac{1}{2L}$ convex bound of Morin & Giselsson 2022, Theorem 3.8, and Defazio–Bach–Lacoste-Julien's $\frac{1}{3L}$ bound; e.g., $\frac{\sqrt{17}-1}{4} \approx 0.7808$ at $n = 2$ and exact rational $\frac{11}{18}$ at $n = 4$).

## Prior-Art Context (`prior-art.json`)

See `prior-art.json` for the complete literature audit and prior-art attributions, including Defazio–Bach–Lacoste-Julien (2014), Hofmann et al. (2015), Hu–Seiler–Rantzer (COLT 2017), Gazagnadou–Gower–Salmon (ICML 2019), Kovalev–Horváth–Richtárik (ALT 2020), Qian–Qu–Richtárik (JMLR 2021), Morin–Giselsson (*Numer. Algorithms* 2022 Thm. 3.8 & *JOTA* 2025 Thm. 4.2 / Cor. 5.2), Zhu–Heath–Mitra (`arXiv:2602.05304v2`), and Fareed–Lodhi (`arXiv:2611.32751v1`).

## Verification

Run the standalone pure-stdlib exact symbolic/rational verifier (Python 3.10+, zero third-party dependencies, zero floating-point arithmetic, zero `assert` statements):

```bash
./verify.sh
```

`verify.py` executes **892 exact symbolic polynomial, rational $LDL^\top$, quadratic-field, finite-time corroboration, and adversarial negative-control checks** under `python3 -I -O`.

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and all supporting lemmas.
- `verify.py` — Standalone exact verifier (892 checks).
- `prior-art.json` — Literature survey and prior-art attribution record.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
