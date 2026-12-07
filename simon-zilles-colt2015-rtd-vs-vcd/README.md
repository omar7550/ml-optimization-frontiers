# Improved Universal Quadratic Bound Relating Recursive Teaching Dimension to VC Dimension (Simon & Zilles, COLT 2015)

Analytic proof and standalone zero-float rational verifier improving the universal quadratic upper bound on the recursive teaching dimension ($\mathrm{RTD}$) in terms of the VC dimension ($d$), posed as an open problem by Simon and Zilles (COLT 2015, PMLR Vol. 40, pp. 1770–1772).

## Main Results

Via a Downward-Shifting Fiber Projection Lemma and Multi-Step Shifting Recurrence, this work improves Hu, Wu, Li, and Wang's (COLT 2017) universal quadratic upper bound of $39.3752\,d^2$ by **34.6272%**:

- **Asymptotic universal bound ($d \ge 70$):** $\mathrm{RTD}(\mathcal{C}) \le 25.740657\dots\,d^2 + 74.6975\,d + 58.6324$.
- **All-$d$ universal bound ($d \ge 1$):** $\mathrm{RTD}(\mathcal{C}) \le \frac{323}{12} d^2 - \frac{71}{12} d \approx 26.9167\,d^2$.
- **Small-$d$ improvement at $d = 5$:** $\mathrm{RTD}(5) \le 190$, improving Chen et al. (2016)'s bound of $201$ (prior bounds $23$ for $d = 3$ and $72$ for $d = 4$ are credited in `proof.pdf`).

Whether $\mathrm{RTD}(\mathcal{C}) = O(d)$ holds linearly in $d$ remains open.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete mathematical proof and scope statement.
- `verify.py` — Standalone zero-float Python verifier (81 exact rational assertions).
- `prior-art.json` — Literature check and prior-art attribution record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
