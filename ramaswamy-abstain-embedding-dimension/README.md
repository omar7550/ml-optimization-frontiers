# Exact Polyhedral Embedding Dimension, Golden-Ratio Sub-$\log_2 n$ Embeddings, and Neighborly Phase Transitions for Multiclass Classification with an Abstain Option

This repository contains a self-contained mathematical proof (`proof.pdf`), a standalone zero-dependency exact verifier (`verify.py`, pure Python 3 standard library using `fractions.Fraction` and exact ordered $\mathbb{Q}(\sqrt{5})$ arithmetic, zero `assert` statements, zero floating-point operations in any mathematical certificate check), and a structured prior-art record (`prior-art.json`) studying the polyhedral embedding dimension $\operatorname{embdim}(\ell_\alpha^{(n)})$ of the $n$-class classification loss with an abstain option across $\alpha \in (0, 1 - 1/n)$, anchored to:

- **H. G. Ramaswamy, A. Tewari, and S. Agarwal (2018)**, *"Consistent Algorithms for Multiclass Classification with an Abstain Option"*, *Electron. J. Stat.* **12**(1):530–554, DOI `10.1214/17-EJS1388` (`arXiv:1505.04137`);
- **H. G. Ramaswamy and S. Agarwal (2016)**, *"Convex Calibration Dimension for Multiclass Loss Matrices"*, *JMLR* **17**(14):1–45 (`arXiv:1408.2764`);
- **J. Finocchiaro, R. Frongillo, and B. Waggoner (2020, 2024)**, *COLT 2020* (PMLR **125**:1558–1585) and *JMLR* **25**(63):1–60 (representative-set embedding convention, Definitions 9–10);
- Situated alongside **Y. Cao, H. Bao, and B. An (NeurIPS 2026)**, who proved $\operatorname{embdim}(\ell_{1/2}^{(n)}) = \lceil \log_2 n \rceil$ via antipodality of embedded class reports, established $\mathrm{CCdim}(\ell_\alpha^{(n)}) = 2$ for $\alpha \in (0, 1/2)$ and $\mathrm{CCdim}(\ell_{1/2}^{(n)}) \le 4$ via non-embedding surrogates, and refuted FFW (COLT 2020) Conjecture 23 for $n > 16$.

## Summary of Main Results

1. **Direct Facet-Normal Extraction & Parallelotope Rigidity at $\alpha = 1/2$ (Lemma 1, Theorem 1, Corollary 1.1):**
   - Gives a self-contained direct proof of the facet-normal extraction consequence of FFW (COLT 2020, Theorem 16), yielding an independent facet-normal derivation of $\operatorname{embdim}(\ell_{1/2}^{(n)}) = \lceil \log_2 n \rceil$ (crediting Cao–Bao–An, NeurIPS 2026, Theorem 23) plus **parallelotope rigidity**: at equality $n = 2^d$ ($d \ge 2$), $P = \operatorname{conv}\{v_1, \dots, v_{2^d}\}$ is necessarily a $d$-parallelotope.
2. **Complete $\alpha \in (0, 1/2]$ Polyhedral Embedding Characterization, Golden-Ratio Phase Transition, & Asymptotically Sub-$\log_2 n$ Polyhedral Embeddings (Theorem 2):**
   - **(a)** Exact equivalence between $d$-embeddability and $\alpha$-origin-separation, with an explicit **Universal Polar Polyhedral Surrogate** ($\le 2n - 1$ affine pieces/coordinate) and self-contained universal factor-$2$ excess-risk bound.
   - **(b)** Homothet lower bound $\lceil \log n / \log(1/\alpha) \rceil$ and exact Cartesian product closure.
   - **(c)** Complete $d = 2$ classification: Half-Plane Obstruction Lemma, **Hexagon Impossibility** ($\operatorname{embdim}(\ell_\alpha^{(n)}) \ge 3$ for all $n \ge 6$ and *every* $\alpha \in (0, 1/2]$), and the exact **Golden-Ratio Phase Transition** for $n = 5$: $\operatorname{embdim}(\ell_\alpha^{(5)}) = 2 \iff \alpha \le \frac{5 - \sqrt{5}}{10} = \frac{1}{2 + \phi}$, unique up to $GL_2(\mathbb{R})$ at equality (yielding strict separation $\operatorname{embdim} \ge 3 > 2 = \mathrm{CCdim}$ already at $n = 5$ on $(\frac{5-\sqrt{5}}{10}, \frac{1}{2})$ and at all $n \ge 6$ on $(0, 1/2)$ when paired with Cao–Bao–An 2026).
   - **(d)** Asymptotically sub-$\log_2 n$ **polyhedral embedding** upper bounds beating BEP with universal factor-$2$ regret transfer: $2\lceil \log_5 n \rceil \approx 0.8614\log_2 n$ for $\alpha \le \frac{5-\sqrt{5}}{10}$ (pentagon products) and $3\lceil \log_{12} n \rceil \approx 0.8368\log_2 n$ for $\alpha \le \frac{3-\sqrt{5}}{4}$ (regular icosahedron products, sharp for the regular icosahedron configuration).
3. **The $\alpha > 1/2$ Regime: Neighborly Lower Bounds, Free-Sum Simplex Embeddings, & Exact Continuous-Interval Plateaus (Theorem 3):**
   - **(a)** Every polyhedral embedding induces an antipodal, $m(\alpha)$-neighborly polytope ($m(\alpha) := \lceil \frac{1}{1-\alpha} \rceil - 1 \ge 2$), forcing $\operatorname{embdim}(\ell_\alpha^{(n)}) \ge \max(\lceil \log_2 n \rceil, \min(n - 1, 2m(\alpha)))$, alongside $\mathrm{CCdim}_{\ge 0}(\ell_\alpha^{(n)}) \ge m(\alpha)$ under Ramaswamy–Agarwal's nonnegative surrogate convention.
   - **(b)** Explicit **Free-Sum Simplex + Orthogonal-Rays** polyhedral embeddings for all $k \ge 3, n \ge k$, and $\alpha \in (0, 1 - 1/k]$, proving $\mathrm{CCdim}(\ell_\alpha^{(n)}) \le \operatorname{embdim}(\ell_\alpha^{(n)}) \le n - \lfloor n/k \rfloor$ (strictly beating $n - 1$ for $n \ge 2k$) with explicit threshold link $\psi_\alpha$ and self-contained excess-risk constant $\frac{2\alpha}{\alpha - (k-2)/(k-1)}$.
   - **(c)** Exact continuous-interval plateaus for all $k \ge 3$: $\operatorname{embdim}(\ell_\alpha^{(2k)}) = 2k - 2$ on $(1 - \frac{1}{k-1}, 1 - \frac{1}{k}]$ and $2k - 1$ on $(1 - \frac{1}{k}, 1 - \frac{1}{2k})$; sharp $+1$ step $\operatorname{embdim}(\ell_{1-1/k}^{(2k+1)}) = 2k - 1$; and complete exact classification of $\operatorname{embdim}(\ell_\alpha^{(n)})$ across $\alpha \in (0, 1 - 1/n)$ for all $n \in \{2, 3, 4, 5, 6\}$.

## Quick Verification

```bash
./verify.sh
```

Runs `python3 -I -O verify.py` (Python 3.10+ standard library only: `fractions.Fraction` and `itertools`; zero `assert` statements; zero floating-point operations in any mathematical certificate check) and executes **61,176 exact checks**.

## Files

- `proof.pdf` — Complete self-contained proofs of Lemma 1, Theorems 1–3, Corollary 1.1, and honest scope caveats.
- `verify.py` — Standalone pure-stdlib exact `Fraction` / $\mathbb{Q}(\sqrt{5})$ verifier (61,176 checks).
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `prior-art.json` — Structured five-angle prior-art and citation record.
- `LICENSE` — MIT License.
