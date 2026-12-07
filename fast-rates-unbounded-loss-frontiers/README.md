# Unbounded-Loss Fast Rates: Tail-Coupled $v$-PPC, Exact Square-Root Transfer, Minimax Compactness Dichotomy, and $L^1$/$L^2$ Uniqueness Thresholds

Self-contained mathematical proof and pure-Python-3 exact-rational / outward-rounded interval verification package addressing the open questions on unbounded losses, quantitative PPC-to-central transfers, minimax assumptions, and Proposition 5.11 in van Erven, Grünwald, Mehta, Reid, and Williamson (*JMLR* **16**(54):1793–1861, 2015; `arXiv:1507.02592v2`), with explicit attribution to overlapping results in Appendix A.1 of van Erven et al. (2015), Kneser–Fan–Sion / Syga minimax theorems, Grünwald & Mehta (*JMLR* 2020, Proposition 26), Kamalaruban–Williamson–Zhang (*COLT* 2015), and Grünwald–Pérez-Ortiz–Mhammedi (`arXiv:2304.14217`, 2023).

## Main Results

1. **Theorem 1 (Unbounded $u$-Bernstein $\implies$ Tail-Coupled $v$-PPC & Sharp Discrete Counterexamples):** Under nonnegative loss and $u$-Bernstein with vanishing uniform optimal-loss tail $T_{\mathcal{P}}(M) \to 0$, establishes the universal shifted-clamp forward transfer to $v$-PPC with $v(\varepsilon) = \min\{b, \frac{1}{M_{\mathcal{P}}(\varepsilon/2)}, \frac{\varepsilon}{2(e-2)u(\varepsilon/2)}\}$ (and $v$-stochastic mixability for singleton $\mathcal{P}$), paired with explicit discrete $(1, B)$-Bernstein counterexamples matching $1/M_{\{P\}}(\varepsilon_k/2)$ up to logarithmic factors on regular schedules, refuting every prescribed $v_0$ under finite first moment alone, and proving total collapse for signed unbounded-below losses.
2. **Theorem 2 (Exact Square-Root PPC-to-Central Transfer Law):** Affirmatively resolves the Section 8 conjecture on Theorem 3.10's "up to $\varepsilon$" form via a 2-action $\{0, 1\}$-loss witness proving $\varepsilon_{\mathrm{cent}}/\varepsilon_{\mathrm{PPC}} \to \infty$ and $\lim_{\delta\downarrow 0} \varepsilon_{\mathrm{cent}}/\sqrt{\varepsilon_{\mathrm{PPC}}} = \sqrt{2 V_0}$, matched with exact asymptotic constant $1$ under finite comparator risk and uniform $L^2$ (and $L^q$, $q \in (1, 2]$) exponential-moment bounds.
3. **Theorem 3 (Convex-Hull Equivalence, Compactness Minimax Removal, & Necessary Non-Compactness Separation):** Establishes convex-hull equivalence (with exact squared-loss threshold $\eta_{\mathrm{sq}}^* = -4\ln u^* \approx 2.4375114537\ldots$ where $u^3 + u^2 + u - 1 = 0$), drops tightness of $\mathcal{P}$ / Polish $\mathcal{Z}$ / D.1 / D.4 / D.5 under compact metrizable convex $\mathcal{F}_d$ for real-valued losses (closing the $\delta > \varepsilon$ slack to exact $\varepsilon$), and constructs a convex non-tight $\mathcal{P}$ + convex non-compact $\mathcal{F}_d$ witness where strong $\eta$-central holds for all $\eta > 0$ yet weak $\eta$-stochastic mixability fails for every $\eta > 0$ with exact gap $\frac{1}{\eta}\ln\cosh(\frac{\eta}{4})$.
4. **Theorem 4 (Unbounded $L^1$ Analogue & $L^2$-Moment Threshold for Proposition 5.11):** Proves a universal quantitative $L^1(P)$-Bernstein modulus and sequential $L^1(P)$-uniqueness from sublinear $v$-PPC for arbitrary real-valued losses, constructs a strong-$\eta$-central (all $\eta > 0$) variance-blowup witness refuting $L^2$-uniqueness, and proves a sharp $L^2$-moment threshold ($\mathbb{E}[\ell_{f^*}^2] < \infty$ vs. $\mathbb{E}[\ell_{f^*}^s] < \infty$ for $s \in (1, 2)$) among moment-class conditions under $u$-Bernstein for guaranteeing sublinear $v$-PPC.

## Verification

Requires only Python 3 standard library (zero external dependencies, zero floating-point constants or operations, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4, explicit scope boundaries, and prior-art attributions.
- `verify.py` — Standalone exact-rational / outward-rounded interval verifier (`1,982` exact checks across Sections 0–5).
- `prior-art.json` — Five-angle prior-art survey and exact bibliographic metadata.
- `verify.sh` — One-command verification wrapper (`python3 -I -O -W error verify.py`).
- `LICENSE` — MIT License.
