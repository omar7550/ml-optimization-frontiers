# Affirmative Resolution of Daniely et al. (JMLR 2015) Open Question 19: Symmetric Multiclass ERM-vs-ERM Gap

Self-contained mathematical proofs and an exact pure-`Fraction` Python verifier resolving Open Question 19 of A. Daniely, S. Sabato, S. Ben-David, and S. Shalev-Shwartz (*J. Mach. Learn. Res.* **16**(72):2377–2404, 2015, §4.2, p. 2392; `arXiv:1308.2893v2` Open Question 4.14; *COLT* 2011 Open Question 16).

## Summary of Results

1. **Theorem 1 — Sharp Range-Bound Phase Transition & Small-Dimension Dichotomy:**
   - For any symmetric multiclass class $\mathcal{H} \subseteq \mathcal{Y}^{\mathcal{X}}$ with $d_N(\mathcal{H}) = d \ge 1$ and $k = |\mathcal{Y}| \ge 2d + 2$, $R(\mathcal{H}) := \sup_{h\in\mathcal{H}} |\operatorname{im}(h)| \le d$ (building on the disjoint-pair shattering argument of Daniely et al. 2015, Lemma 16, with exact tightness witnesses for every $d \ge 1$).
   - At the exact boundary $k = 2d + 1$, the symmetric group class $S_{2d+1}$ attains $R(S_{2d+1}) = 2d + 1$, $d_N(S_{2d+1}) = d$, and $d_G(S_{2d+1}) = 2d$ (recovering Li, `arXiv:2610.18154`, Ex. 3.6 / Thm. 3.3 / Prop. 6.4(b)).
   - For $d = 1, k \ge 4$, all ERM learners coincide on every realizable sample; for $R(\mathcal{H}) \le 2$ (including $d = 2, k \ge 6$), $d_N \le d_G \le d_N + 1$ with equality attained for every $d \ge 2, k \ge 3$.
2. **Theorem 2 & Corollary 2.1 — Tight $\Theta(d_N \ln d_N)$ Graph-vs-Natarajan Separation:**
   - For every integer $k \ge 2^{17}$ and $|\mathcal{Y}| \ge k$ (finite or infinite), constructs a symmetric class $\mathcal{H}_k \subseteq \mathcal{Y}^{[N]}$ ($N = k\lfloor\log_2 k\rfloor$) with $6k \le d_N(\mathcal{H}_k) \le 16k - 1$ and $d_G(\mathcal{H}_k) = N = \Theta(d_N(\mathcal{H}_k)\ln d_N(\mathcal{H}_k))$.
   - Padding via the $S_{\mathcal{Y}}$-symmetric Cartesian product $\widetilde{\mathcal{H}}_d = \mathcal{H}_k \times \mathcal{Y}^{[r]}$ attains exact Natarajan dimension $d_N(\widetilde{\mathcal{H}}_d) = d$ and $d_G(\widetilde{\mathcal{H}}_d) = \Theta(d \ln d)$ for every integer $d \ge 16 \cdot 2^{17}$.
3. **Theorem 3 — Affirmative Resolution of Open Question 19 ($\Omega(\ln d_N)$ Realizable ERM-vs-ERM Gap):**
   - Exhibits two explicit deterministic ERM learners $\mathcal{A}_{\mathrm{bad}}$ and $\mathcal{A}_{\mathrm{good}}$ for $\mathcal{H}_k$ such that for all $\varepsilon \in (0, 1/2)$ and $\delta \in (e^{-d_N(\mathcal{H}_k)}, 1/2)$,
     $$\frac{m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta)}{m^r_{\mathcal{A}_{\mathrm{good}}, \mathcal{H}_k}(\varepsilon, \delta)} > \frac{1}{1600}\log_2 d_N(\mathcal{H}_k) = \Omega(\ln d_N(\mathcal{H}_k)).$$
4. **Theorem 4 — Explicit Small-Finite Symmetric Witness ($\mathcal{H}_{4,3}$):**
   - Exhaustively audited 39-hypothesis $S_3$-symmetric class on $[4]$ ($k = 3, d_N = d_G = 3$) separating two deterministic ERM learners under uniform marginal ($1$ vs. $7/8$ at $m = 2$; $5/8$ vs. $17/32$ at $m = 3$, $\varepsilon = 1/4$).

## Verification

Requires only Python 3 (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

Expected output: `ALL CHECKS PASSED: 980 passed, 0 failed.`

## Files

- `proof.pdf` — Complete mathematical proofs, exact literature attribution, and open-scope caveats.
- `verify.py` — Standalone exact rational verifier (`980/980` passing checks).
- `prior-art.json` — Literature verification and overlap ledger.
- `verify.sh` — Reproducible verification entrypoint.
- `LICENSE` — MIT License.
