# Exact KL Contraction Phase Transitions, Sharpened Eq. (77) Bounds, and Additive-Noise Trichotomy Under Moment Constraints

Self-contained mathematical proof and pure-Python-3 exact-rational / outward-rounded interval verification package resolving **Remark 6(2)** and refining **Theorem 9(1)–(2)** of Polyanskiy and Wu (*IEEE Trans. Inf. Theory* **62**(1):35–55, Jan. 2016; `arXiv:1405.3629v3`), with explicit attribution to overlapping translated Gaussian/Laplace KL formulas and coupling bounds of Mironov (*IEEE CSF* 2017, Proposition 6) and Wang, Gao, and Calmon (*JMLR* **24**(26), 2023, Lemma 4 & Appendix B.3).

## Main Results

1. **Theorem 1 (Non-Triviality Loss & Sharpening of Eq. (77) / Theorem 9(1)):** Diagnoses why relaxing the small-$E_\gamma$ integral coefficient in Eq. (77) from $2\mathsf{Q}(\sqrt{a/\delta})$ to $1$ makes each fixed-$\delta$ bound in Eq. (74) strictly exceed $t$ near $t = 0$ (while the infimum collapses to $t$), and proves that retaining the exact smaller coefficient sharpens Eq. (77) to restore strict contraction $F_{\mathrm{KL}}(t) < t$ (alongside Lemma 1's sharper small-$E_\gamma$ bound $(1-\alpha)\delta^\alpha + \alpha\delta \le \delta^\alpha$).
2. **Theorem 2 (Resolution of Remark 6(2) for $p > 2$):** Establishes strict nonlinear KL contraction $F_{\mathrm{KL}}(t; a, p) < t$ for every $t > 0$ under $p$-th moment constraints ($p > 2$) on the AWGN channel, paired with explicit upper and lower bounds on the contraction gap $t - F_{\mathrm{KL}}(t; a, p)$ and linear-vs-nonlinear separation ($\eta_{\mathrm{KL}} = 1$).
3. **Theorem 3 (Exact $p = 2$ Phase Transition $t^\star = a/\sigma^2$ & Global Ceiling):** Refines Polyanskiy–Wu Theorem 9(2) ($t < a/8$) to the exact sharp critical threshold $t^\star = a/\sigma^2$ separating zero contraction ($F_{\mathrm{KL}}(t) = t$ for $t \le a/\sigma^2$) from strict contraction ($F_{\mathrm{KL}}(t) < t$ for $t > a/\sigma^2$), together with the global ceiling characterization.
4. **Theorem 4 (Universal $(p, \beta)$ Additive-Noise Trichotomy & Exact Laplace Curve):** Classifies the $(p, \beta)$ phase diagram across exponential-power additive-noise channels (contraction for $p > \beta$, sharp critical threshold at $p = \beta$, non-contraction for $p < \beta$) and gives the exact closed-form Laplace KL contraction curve and corner transition.

## Verification

Requires only Python 3 standard library (zero external dependencies, zero floating-point constants or operations, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs of Lemma 1 and Theorems 1–4.
- `verify.py` — Standalone exact-rational / outward-rounded interval verifier (`1,616` exact checks across Sections 0–4, with immutable `Interval` and exact-type validation before every fast path).
- `prior-art.json` — Five-angle prior-art survey and exact primary-source attributions.
- `verify.sh` — One-command verification wrapper (`python3 -I -O -W error verify.py`).
- `LICENSE` — MIT License.
