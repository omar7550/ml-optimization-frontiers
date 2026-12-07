# Differentially Private Learning with Margin Guarantees: Faster Kernel Runtime and Width-Independent Neural Bounds (Bassily, Mohri & Suresh, COLT 2022)

Analytic proofs and standalone zero-float verifier providing a substantial partial resolution of Bassily, Mohri, and Suresh (*"Open Problem: Differentially Private Learning with Margin Guarantees"*, COLT 2022, PMLR Vol. 178, pp. 5638–5643).

## Main Results

1. **Faster Bochner Shift-Invariant Kernel DP Large-Margin Runtime (Theorem 1):** Reduces runtime from $\widetilde{O}(m^3 d)$ down to $\widetilde{O}(m d \max\{1, \min(1, \varepsilon)m\})$ (factor-$m$ speedup at $\varepsilon = \Theta(1)$ and quadratic $O(m^2)$ speedup at $\varepsilon = O(1/m)$) via block-amplified $L_2$-isometry random Fourier features.
2. **Width- and Dimension-Independent Pure $(\varepsilon, 0)$-DP Bounds for Deep ReLU Networks (Theorem 2):** Arbitrary-depth $L$ ReLU networks via Hilbert/Maurey sparsification, Gaussian Johnson–Lindenstrauss projection, and GRS mechanism.
3. **Width- and Dimension-Independent Pure $(\varepsilon, 0)$-DP Bounds for Companion Sigmoid Networks (Theorem 3):** Exact $\tanh(\eta a / 4)$ networks via layerwise cubic-Taylor expansion, $8/\eta$ nuclear-norm-conserving balanced SVD, and direct finite-cover Hoeffding union bound.

Remaining gaps relative to COLT 2022's displayed target rates (quartic margin dependence in Theorem 2; finite-cover statistical term in Theorem 3) are stated explicitly in `proof.pdf`.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete mathematical proofs and explicit scope qualifications.
- `verify.py` — Standalone AST-audited zero-float verifier (5 suites).
- `prior-art.json` — Literature check record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
