# Exact Tight Linear Contraction Factors, Centered Minimax Duality, and an $S_6$ Galois Non-Solvability Obstruction for Davis–Yin Three-Operator Splitting

Exact proofs and pure-stdlib zero-float rational/algebraic verification suite for **Davis–Yin three-operator splitting (DYS)** and **relaxed forward–backward splitting (FBS)** over the strongly monotone / cocoercive two-point sector classes $\mathcal{S}_{\mu, L}$, addressing the tightness and optimal-parameter open directions in Damek Davis & Wotao Yin (*Set-Valued and Variational Analysis* **25**(4):829–858, 2017; DOI [`10.1007/s11228-017-0421-z`](https://doi.org/10.1007/s11228-017-0421-z); `arXiv:1504.01032`, Theorem D.6), J. Lee, S. Yi & E. K. Ryu (*SIAM J. Optim.* **35**(1):270–301, 2025; `arXiv:2207.04015`), and S. Yi & E. K. Ryu (*Optimization* **75**(9):2275–2291, 2025/2026; `arXiv:2211.15604`).

## Summary of Results

1. **Lemma 0 (Slater Strong Duality & Complete Two-Point Sector Realization):** Explicit rational rank-4 PD Slater primal witness and boundary-inclusive two-point realization on $\mathcal{S}_{\mu, L}$ (rank-1 symmetric convex quadratic Hessian $H = \mu I + \frac{\tilde{u}\tilde{u}^T}{\tilde{u}^T x}$, $H = \mu I$ when $u = \mu x$, and $\mu I + N_{\operatorname{span}\{x\}}$ on the vertical $L = \infty$ boundary).
2. **Theorem 1 (Relaxed FBS Exact 3-Piece Contraction Factor & Optimal Relaxation):** Complete 3-piece analytic tight contraction factor across $0 < \alpha L_C < 4, 0 < \lambda \le 2 - \frac{\alpha L_C}{2}$ (including an exact rank-1 single-square dual certificate in Piece 3), unique optimal over-relaxation $\lambda^*(\kappa) = \frac{9+8\kappa}{6+8\kappa}$ at $\alpha = 1/L_C$ achieving $\rho_*^2 = \frac{27(1+\kappa)}{(3+4\kappa)^3}$, and universal lower bound $\rho_*(\alpha, \lambda) \ge \frac{1}{1+2\mu/L_C}$ attained uniquely at the closed endpoint $(2/L_C, 1)$.
3. **Theorem 2 (DYS 1D-Exact Phase Transition Across All Six Orientations):** Exact rational critical thresholds $L_{\mathrm{crit}}(\mu, L_C, \lambda)$ for all six sector-class orientations (2A, 2A$'$, 2B, 2B$'$, 2C, 2C$'$) mirroring Davis–Yin Theorem D.6, with exact rank-3/rank-2 dual certificates for $L \le L_{\mathrm{crit}}$ and general strict necessity $\rho_* > \rho_{\mathrm{1D}}$ in $\dim \mathcal{H} \ge 2$ for $L > L_{\mathrm{crit}}$.
4. **Theorem 3 (Universal Exact Minimax Duality & Closed-Form SOS Dual Certificate for Centered DYS):** On the entire centered hyperplane $\frac{\alpha(\mu_C + L_C)}{2} = 2 - \lambda$, proves $\rho_*^2 = \inf_{r>0} M_A(r) M_B(r) = \min_{r \in \mathcal{R}_{\mathrm{cand}} \cup \{0^+, \infty\}} M_A(r) M_B(r)$ (at most 6 explicit rational candidates, plus complete tie-inclusive 3-branch specialization for $(0, L, \mu, \infty, 1)$) via a four-line Sion minimax lower bound and a universal closed-form $4 \times 4$ sum-of-squares OSPEP dual certificate with strictly positive pivot $c_e(r) = M_A(r)(1 + \frac{\lambda r}{d}) - 1 > 0$ (dual ranks $\le 3, \le 2, 1$), strictly improving Yi–Ryu Theorem 1 at generic centered corners and demonstrating off-center enclosing-disk looseness on explicit benchmarks.
5. **Theorem 4 (Exact $\mathbb{Q}(\sqrt{2})$ Non-Centered Benchmark):** At $(L_A, \mu_B, L_C, \alpha, \lambda) = (4, \frac{1}{2}, 1, 1, 1)$, certifies $\rho_* = \frac{1+\sqrt{2}}{3} > \frac{4}{5} = \rho_{\mathrm{DRS}}$ by exact rank-2 primal–dual strong duality in $\mathbb{Q}(\sqrt{2})$.
6. **Theorem 5 ($S_6$ Galois Non-Solvability Obstruction):** At $(L_A, \mu_B, L_C, \alpha, \lambda) = (3, \frac{1}{2}, 1, 1, 1)$, proves by exact primal–dual strong duality in $\mathbb{Q}[a]/(f_6(a))$ that $\rho_*^2$ is the unique root $r^* \in (\frac{5766}{10000}, \frac{5767}{10000})$ ($r^* \approx 0.5766678313 > \frac{25}{44} = \rho_{\mathrm{DRS}}^2$) of an explicit primitive irreducible sextic $f_6(a) \in \mathbb{Z}[a]$ whose Galois group over $\mathbb{Q}$ is the full non-solvable symmetric group $S_6$ (order $720$, certified by Dedekind mod-$p$ factorizations at $p \in \{11, 19, 167\}$). Consequently, no closed-form radical formula for the tight DYS contraction factor exists across the rational parameter space.

## Verification

Requires only Python 3 standard library (`fractions.Fraction` and exact integers, zero floats, zero `assert` statements, `-O`-safe).

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, sector-class conventions, prior-art boundary, and references.
- `verify.py` — Pure-stdlib zero-float `-O`-safe exact rational & number-field ($\mathbb{Q}(\sqrt{2})$, $\mathbb{Q}[a]/(f_6(a))$) verifier + Dedekind mod-$p$ Rabin checks + negative controls.
- `prior-art.json` — Structured 5-angle prior-art audit and bibliography record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
