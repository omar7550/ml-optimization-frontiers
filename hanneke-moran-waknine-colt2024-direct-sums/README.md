# Direct Sums in Multiclass PAC Learning: Resolution of Hanneke–Moran–Waknine (COLT 2024) Open Questions 4 & 2 and Repair of Proposition 3(2)

Complete proofs and exact zero-float combinatorial verification addressing Open Questions 4 and 2, Proposition 3(1)–(2), and Graph/DS dimensions under direct sums from Hanneke, Moran, and Waknine (*COLT 2024*, PMLR 247:5325–5329; full paper `arXiv:2403.10889v3`).

## Main Theorems
1. **Exact List-Size Multiplicativity — Open Question 4 (Theorems 1–2):** $K(\mathcal{C}_1 \otimes \mathcal{C}_2) = K(\mathcal{C}_1) \cdot K(\mathcal{C}_2)$ for all non-empty concept classes over non-empty domains, proved via the upgraded product pseudo-cube inequality $\mathrm{DS}_{(k+1)(k'+1)-1}(\mathcal{F} \otimes \mathcal{G}) \ge \min(\mathrm{DS}_k(\mathcal{F}), \mathrm{DS}_{k'}(\mathcal{G}))$ and exact rank optimality.
2. **Refutation & Sharp Repair of Proposition 3(2) (Theorem 3):** Disproves COLT Prop. 3(2) / `arXiv:2403.10889v3` Prop. 40(2) on $\bigotimes_{j=1}^r [k_j+1]^{[d_j]}$ for all $d_j \ge 2$ (yielding exact $\max(\max_j d_j, \sum_j(d_j - 1))$ with corner defect $-r$), proves the repaired $r$-fold lower bound $\ge \max(\max_j d_j, \sum_j \max(0, d_j - 1))$, and achieves the full Natarajan spectrum $\{n+m-2, n+m-1, n+m\}$.
3. **Linear $\mathrm{DS}_k$ Direct-Sum Upper Bounds (Theorem 4 & Multiclass Corollary):** Self-contained proof of $\mathrm{DS}_k(\bigotimes_j \mathcal{C}_j) \le (1 + 1/k)\sum_j \mathrm{VC}(\mathcal{C}_j)$ for binary classes via shifting and Hall orientations, plus the unconditional total-multiclass corollary $\mathrm{DS}_k(\bigotimes_j \mathcal{C}_j) \le (1 + 1/k)\sum_j \mathrm{DS}_1(\mathcal{C}_j)$ via Pabbaraju (`arXiv:2604.24749v5`, Theorem 1 & Lemma A.1).
4. **Tight Graph-Dimension & Uniform-Convergence Scaling — Open Question 2 (Theorem 5):** Proves $d_G(\bigotimes_j \mathcal{C}_j) \le 2 D \log_2(3 r_+)$ via the All-Ones Witness Lemma, proves exact $\max_{d_G(\mathcal{F})=d_G(\mathcal{G})=1} d_G(\mathcal{F} \otimes \mathcal{G}) = 3$ (certified over all 125 maximal $\mathrm{VC} \le 1$ families / 7,875 pairs), establishes the tight $\Theta(r d \log r)$ Graph-dimension blowup (unbounded $\Theta(\log r)$ separation from $d_N$ and $\mathrm{DS}_1$), and resolves Open Question 2 with the tight $\Theta(\sqrt{r \log r})$ worst-case uniform-convergence factor and three-way rate separation $1 \ll \sqrt{r} \ll \sqrt{r \log r}$.

## Independent Verification

Requires only Python 3 (pure standard library exact integer/rational certification, 4,251 assertions across 61 sites, zero floating-point arithmetic):

```bash
./verify.sh
```

## Files
- `proof.pdf` — Complete mathematical proofs and literature attribution.
- `verify.py` — Standalone zero-float verifier.
- `prior-art.json` — Structured literature audit.
- `verify.sh` — Reproducible verification script.
- `LICENSE` — MIT License.
