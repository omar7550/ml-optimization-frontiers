# Finite-Time Minimax Regret and Structural Bounds for Directed Feedback Graphs (Marinov, Mohri & Zimmert, COLT 2022)

Analytic proofs and standalone zero-float verifier addressing the open problems of Marinov, Mohri, and Zimmert (*"Open Problem: Finite-Time Analysis of Directed Feedback Graphs"*, COLT 2022, PMLR Vol. 178, pp. 5644–5649).

## Main Results

- **Planar Treewidth-2/3 Lower Bound:** $\Omega(K^{1/4})$ lower bound (improving the prior $K^{1/8}$ lower bound).
- **Sharp Parameter Relation:** $d^*/B \le \sqrt{8\,\alpha(G)}$.
- **Algorithmic & Structural Bounds:** Polynomial-time algorithm on subdivided stars, plus constant/degree-bounded structural theorems for cographs ($\rho \le 8$), interval graphs ($\rho \le 320$), and bounded max-degree graphs ($\rho \le 32(\Delta_{\max} + 1)$).

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete mathematical proofs.
- `verify.py` — Standalone zero-float verifier.
- `prior-art.json` — Literature check record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
