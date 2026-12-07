# Direct Elementary Equivalence Between the Valiant–Valiant and Blais–Canonne–Gur Identity Testing Functionals (Canonne, COLT 2024 Open Question 2)

Direct elementary proof and standalone zero-float rational verifier resolving Open Question 2 of Clément L. Canonne (COLT 2024, PMLR Vol. 247, pp. 5312–5316), which asked for a direct proof relating the Valiant–Valiant functional $\Phi_{\mathrm{VV}}(p, \varepsilon)$ and the Blais–Canonne–Gur functional $\Phi_{\mathrm{BCG}}(p, \varepsilon)$ without passing through hypothesis-testing minimax sample complexity.

## Main Results

- **Exact Primal–Dual Closed Form for $\Phi_{\mathrm{BCG}}$:** Explicit piecewise rational characterization of the Blais–Canonne–Gur functional.
- **Sharp Forward Inequality:** $\Phi_{\mathrm{VV}}(p, \varepsilon) \le \Phi_{\mathrm{BCG}}(p, \varepsilon / 2)$ with exact sharp constant $1$ and phase transition at $c = 1/2$.
- **Sharp Reverse Inequality:** Exact sharp constant $\frac{1}{4(2 - c)}$ with phase transition at $c = 2$, together with sharp constant-1 dominance equivalences.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

## Contents

- `proof.pdf` — Complete elementary mathematical proof.
- `verify.py` — Standalone AST-audited zero-float rational verifier.
- `prior-art.json` — Literature check record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
