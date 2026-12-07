# Query Complexity of Learning Quantum Circuits with Value Injection Queries (Kun & Reyzin, COLT 2015)

Analytic proof and standalone zero-float rational verifier addressing both open Table 1 cells of Kun and Reyzin (*"On the Power of Value Injection Queries for Quantum Circuits"*, COLT 2015, PMLR Vol. 40, pp. 1767–1769).

## Main Results

- **Unmeasured VIQs (exact state-vector access, query-label ancilla order):** Matching-constant $n$-independent query complexity $7k + 1 \le Q \le 7k + 25\lceil \log_2(6k)\rceil + 2$ for $k$-gate $n$-qubit circuits (strictly improving Proposition 1's $O(nk + k \log k)$ FIQ bound).
- **Measured VIQs:** Adaptive $\Omega((k \log k)/\varepsilon^2)$ lower bound via telescoping $SO(2, \mathbb{Q})$ rotations.
- **Structural Barriers:** Legal 3-wire padded $m$-wire full-$\rho$ ($4m - 2$ gates, Theorem 4b) and $2m$-qubit GHZ phase-erasure (Theorem 4c) barriers.

All scope qualifications (exact complex state-vector oracle and query-label ancilla ordering) are stated explicitly in `proof.pdf`.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete proof and scope statement.
- `verify.py` — Standalone AST-audited zero-float verifier.
- `prior-art.json` — Literature check record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
