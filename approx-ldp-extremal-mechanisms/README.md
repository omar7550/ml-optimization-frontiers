# Extremal Mechanisms, Exact Trade-Offs, and Phase Transitions for $(\varepsilon, \delta)$-LDP on Non-Binary Alphabets

Self-contained mathematical proof and pure-Python-3 exact-rational / outward-rounded interval verification package addressing the open problem posed by Kairouz, Oh, and Viswanath (*JMLR* **17**(17):1–51, 2016, Section 5; `arXiv:1407.1338`) on optimal $(\varepsilon, \delta)$-local differential privacy mechanisms for non-binary input alphabets ($|\mathcal{X}| = k \ge 3$).

## Main Results

1. **Theorem 1 (Hyperplane-Arrangement Blackwell Reduction, Exact Fubini-Ray Enumeration, & Finite LP Collapse):** Every $(\varepsilon, \delta)$-LDP mechanism on an arbitrary measurable output space is Blackwell-dominated—with exact preservation of all $k(k-1)$ pairwise hockey-stick divergences $E_\gamma(Q_i \| Q_j)$—by a canonical mechanism supported on a universal alphabet $\mathcal{U}_{k, \gamma} \subset \Delta_{k-1}$ of exact size $2a(k) - 2^k + k$ ($\gamma > 1$, $2^k - k$ $S_k$-orbits) and $2^k - 1$ ($\gamma = 1$, $k$ orbits). Every finite sublinear utility optimization reduces to an exact finite LP with optimal support size $\le k^2$ (attained at $k = 2$, $\varepsilon > 0$, $\delta \in (0, 1)$ by the Quaternary Mechanism), and every $S_k$-invariant sublinear utility collapses to the upper concave envelope of at most two canonical orbits.
2. **Theorem 2 (Exact $L$-List Bayes Accuracy, Majorization Envelope, & Single-Hinge / TV Linear Collapse):** Exact closed-form $\max_{Q \in \mathcal{D}_k(\varepsilon, \delta)} \mathrm{Acc}_L(Q) = \min\{1, \frac{L\gamma + (k-1)\delta}{L\gamma + k - L}\}$ with sharp zero-error threshold $\delta_*(k, L) = \frac{k-L}{k-1}$ and exact $\frac{k-1}{k-L}$-fold slope amplification; Hardy–Littlewood–Pólya majorization envelope $u \prec v(\delta)$ for $\delta_{\mathrm{cost}}(u) \le \delta$; and universal linear collapse of every single-hinge / hockey-stick $I_{E_\beta}(X; Y)$ (including Total Variation) onto $\delta I_k \oplus (1 - \delta) Q^{\mathrm{SS}}_{k, m^*, \varepsilon}$ (recovering the centered $\varepsilon = 0$ contraction bound of Asoodeh, Aliakbarpour, & Calmon, *IEEE ISIT* 2021).
3. **Theorem 3 (All-$k \ge 3$ Blackwell Non-Dominance, Extreme Leakage Gap, & Complete $k = 3$ Five-Orbit Classification):** For every $k \ge 3$, $\varepsilon \ge 0$, and $\delta \in (0, 1)$, no Blackwell-greatest $(\varepsilon, \delta)$-LDP mechanism exists; $Q^{\mathrm{erase}}_{k, k-1}$ is not Blackwell-dominated by any pure-plus-leakage mixture $\alpha I_k \oplus (1 - \alpha) Q^{\mathrm{pure}}$ ($\alpha < 1$, any finite $\varepsilon'$). At $k = 3$, all 5 canonical $S_3$-orbits are strictly irredundant in the canonical orbit LP with a golden-ratio branch split at $\gamma = \phi = \frac{1+\sqrt{5}}{2}$, whereas uniform Pearson $\chi^2$ and Shannon mutual information collapse linearly onto $\delta I_3 \oplus (1 - \delta) Q_{3\text{-RR}}$.
4. **Theorem 4 (Refutation of Pure-Plus-Leakage Sufficiency for Uniform Shannon MI for All $k \ge 10$):** For every $k \ge 10$, the single-orbit 3-level geometric staircase mechanism $Q^{(1, k-2, 1)}$ supported on $(\gamma^2, \gamma, \dots, \gamma, 1)$ strictly beats the entire pure-plus-leakage envelope $(1 - \delta_k)\max_{Q^{\mathrm{pure}} \in \mathcal{D}_k(\varepsilon_k, 0)} I(X; Q^{\mathrm{pure}}) + \delta_k \ln k$ (as well as every boosted $k$-RR mechanism), via an exact Master Identity and pure-rational interval certification.

## Verification

Requires only Python 3 standard library (zero external dependencies, zero floating-point constants or operations, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and explicit boundary attributions.
- `verify.py` — Standalone exact-rational / outward-rounded interval verifier (`6,218` exact checks across Sections 0–4).
- `prior-art.json` — Literature survey and primary-source attribution notes.
- `verify.sh` — One-command verification wrapper (`python3 -I -O -W error verify.py`).
- `LICENSE` — MIT License.
