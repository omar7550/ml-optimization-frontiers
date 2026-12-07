# Hilbertianity, Affine-Slice Classification, Wallach Thresholds, and Local Obstructions for the Matrix $S$-Divergence

## 1. Problem Statement, Primary Source, and Attribution

### 1.1 Primary Source and Pedigree
- **Primary paper:** Suvrit Sra, *"Positive definite matrices and the $S$-divergence"*, *Proceedings of the American Mathematical Society*, Vol. 144, No. 7, pp. 2787–2797, 2016 (DOI: `10.1090/proc/12953`; full open-access author version `arXiv:1110.1773v4`, 27 Dec 2013).
- **Live citation pedigree (checked 2026-12-03):** 192 citations on OpenAlex (`W2158225132`, reproduced) and 69 citations on OpenCitations (`doi:10.1090/proc/12953`, reproduced); an initial Semantic Scholar query (`e4bad5b78fd5b24a2976bcba7074d58b6dbf89ad`) reported 142 citations (19 influential), though independent re-verification hit HTTP 429 so the Semantic Scholar figure is provisional.
- **Note on verbatim section numbering:** Because the journal PDF is paywalled, all verbatim theorem, remark, section, and page citations below are cross-checked against the author's open-access final manuscript `arXiv:1110.1773v4`.

Let $\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$. Denote by $\mathbb{H}_n(\mathbb{F})$ the real vector space of $n \times n$ Hermitian (symmetric when $\mathbb{F} = \mathbb{R}$) matrices over $\mathbb{F}$, and by $\mathbb{P}_n(\mathbb{F}) \subset \mathbb{H}_n(\mathbb{F})$ the open cone of $n \times n$ strictly positive definite matrices. The **matrix $S$-divergence** (or Jensen–Bregman log-determinant divergence; Sra `arXiv:1110.1773v4`, Eq. (1.3)) on $\mathbb{P}_n(\mathbb{F})$ is
$$\delta_S^2(X, Y) := \log\det\!\left(\frac{X + Y}{2}\right) - \frac{1}{2}\log\det(XY), \qquad X, Y \in \mathbb{P}_n(\mathbb{F}).$$
Sra (`arXiv:1110.1773v4`, Theorem 3.1) proved that $\delta_S$ is a metric on $\mathbb{P}_n$, and in Theorem 3.10 (building on the Gindikin–Wallach set of symmetric cones; Faraut–Korányi 1994, Ch. VII) characterized the exponents $\beta > 0$ for which the Gaussian-like kernel $K_\beta(X, Y) := e^{-\beta \delta_S^2(X, Y)}$ is positive definite (PD) on the full real cone $\mathbb{P}_n(\mathbb{R})$ as $\{\tfrac{1}{2}, 1, \dots, \tfrac{n-1}{2}\} \cup (\tfrac{n-1}{2}, \infty)$ (with $\beta = 0$ included trivially under our PSD convention, and with the corresponding complex symmetric-cone Wallach set $\{0, 1, \dots, n-1\} \cup (n-1, \infty)$ on $\mathbb{P}_n(\mathbb{C})$ via Faraut–Korányi 1994, Ch. VII). In particular, for every $n \ge 2$, $e^{-\beta \delta_S^2}$ fails to be PD on all of $\mathbb{P}_n(\mathbb{F})$ for small $\beta > 0$ (as Sra also illustrates via a five-point numerical example in Section 3.1), whereas on commuting subsets $\mathcal{X} \subset \mathbb{P}_n(\mathbb{F})$ it is PD for all $\beta > 0$ (Remark 3.11, via the scalar/diagonal CND property established in the proof of Lemma 3.4). This motivated the following explicit open problem (`arXiv:1110.1773v4`, Section 3.1, p. 10; echoed in Section 7, bullet 3):

> **Open Problem 1 (Sra, `arXiv:1110.1773v4`, Section 3.1, p. 10).** *Determine necessary and sufficient conditions on a set $\mathcal{X} \subset \mathbb{P}_n$, so that $e^{-\beta \delta_S^2(X, Y)}$ is a kernel function on $\mathcal{X} \times \mathcal{X}$ for all $\beta > 0$.*

### 1.2 Equivalent Formulations and Terminology
By Schoenberg's theorem (Schoenberg 1938; Berg–Christensen–Ressel 1984, Theorem 3.2.2; cited in Sra as Theorem 3.3), a symmetric function $K : \mathcal{X} \times \mathcal{X} \to [0, \infty)$ with $K(X, X) = 0$ satisfies that $e^{-\beta K}$ is positive definite on $\mathcal{X}$ for all $\beta > 0$ **if and only if** $K$ is **conditionally negative definite (CND)** on $\mathcal{X}$, meaning that for every integer $m \ge 1$, every $X_1, \dots, X_m \in \mathcal{X}$, and every $c = (c_1, \dots, c_m) \in \mathbb{R}^m$ with $\sum_{i=1}^m c_i = 0$,
$$\sum_{i,j=1}^m c_i c_j K(X_i, X_j) \le 0.$$
Equivalently, $(\mathcal{X}, \sqrt{K})$ embeds isometrically into a real Hilbert space. We call a subset $\mathcal{X} \subset \mathbb{P}_n(\mathbb{F})$ **$\delta_S$-Hilbertian** when $\delta_S^2$ is CND on $\mathcal{X}$. Note that because $\sum_{i,j=1}^m c_i c_j \big(-\tfrac{1}{2}\log\det X_i - \tfrac{1}{2}\log\det X_j\big) = 0$ whenever $\sum_{i=1}^m c_i = 0$, we have the exact identity
$$\sum_{i,j=1}^m c_i c_j \delta_S^2(X_i, X_j) = \sum_{i,j=1}^m c_i c_j \log\det\!\left(\frac{X_i + X_j}{2}\right) = \log\!\left(\prod_{i,j=1}^m \det(X_i + X_j)^{c_i c_j}\right),$$
where the factor $2^{-n}$ also cancels because $\sum_{i,j} c_i c_j = (\sum_i c_i)^2 = 0$. Consequently, for rational/integer matrices $X_1, \dots, X_m$ and integer weights $c_1, \dots, c_m \in \mathbb{Z}$ with $\sum_i c_i = 0$, CND failure is certified **without any logarithms or floating-point arithmetic** by the exact rational inequality
$$\prod_{i,j=1}^m \det(X_i + X_j)^{c_i c_j} > 1.$$

### 1.3 Transparent Credit of Predecessor Results
We build directly on and transparently credit the following published results, distinguishing clearly between known theorems that we transfer/synthesize and our new contributions:
1. **Schoenberg (1938)** and **Berg–Christensen–Ressel (1984, Theorem 3.2.2)** for the equivalence between positive definiteness of $e^{-\beta K}$ ($\forall \beta > 0$), conditional negative definiteness of $K$, and isometric Hilbert embeddability, as well as the Schur product theorem and integral representations of completely monotone / Bernstein functions.
2. **Sra (2016 / `arXiv:1110.1773v4`)** and **Le–Nguyen (`arXiv:2007.14034`, Theorems 3–4):** Sra established metricity (Theorem 3.1), congruence and inversion invariance (Proposition 2.3), the scalar/diagonal CND property of $\log((x+y)/2)$ (proof of Lemma 3.4), the full real-cone Wallach set (Theorem 3.10), commuting-subset Hilbertianity (Remark 3.11), and a five-point full-cone CND failure example (§3.1). Le and Nguyen characterized simultaneous congruence diagonalization of finite Hermitian families. Our Theorem 1 assembles and applies these known properties into an intrinsic congruence-commuting criterion for arbitrary subsets of $\mathbb{P}_n(\mathbb{C})$.
3. **Carlen–Lieb–Seiringer / Virosztek (*Adv. Math.* 380, 107595, 2021; `arXiv:1910.10447`, Theorem 2)** and **Zhang (`arXiv:2602.08164v1`, Theorem 1.6 and §§8–9):** Applying Carlen–Lieb–Seiringer's qubit theorem (Virosztek, Theorem 2) to $f_\eta(x) = -\log(x + \eta)$ ($\eta > 0$) and letting $\eta \downarrow 0$ yields CND of $\delta_S^2$ on positive-definite $2 \times 2$ density matrices, and hence (via congruence and scaling) the positive-definite-normal ($W \succ 0$) case of Theorem 2(b) and the $n = 2$ part of Theorem 3(a). In the reverse direction, Zhang's Theorem 1.6 establishes a quantum Jensen–Shannon divergence (QJSD) CND violation on real trace-one $3 \times 3$ matrices; combined with Zhang's shifted-$S$ integral representation (§§8–9), this already implies that some shifted tuple $\{X_i + t I_3\}$ (preserving common trace) violates $S$-divergence CND, which by padding and rescaling implies the $n \ge 3$ failure in Theorem 3(a). Our contributions in this part are the direct elementary parallelogram-law proof for $W \succ 0$, the complete classification of all remaining affine slices in Theorem 2 (including semidefinite rank-1 normals, indefinite normals, and all 2D slices), and the explicit exact integer trace-30 witness ($\det \in \{28, 1000, 198\}$) and 12-point constant-trace/constant-determinant witness in Theorem 3.
4. **Faraut–Harzallah (*Ann. Inst. Fourier* 24(3):171–217, 1974, Theorem 7.5)**, **Faraut–Korányi (1994, Ch. VII)**, and **Sra (`arXiv:2112.00056v2`, Corollary 3.3):** Faraut–Harzallah (Theorem 7.5) proved that the invariant kernel $2\log\cosh(r/2)$ on $\mathbb{H}^2$ (under curvature $-1$) is of negative type, which is precisely $\delta_S^2$ on $\mathcal{S}_1\mathbb{P}_2(\mathbb{R}) \cong \mathbb{H}^2$, and Sra (`arXiv:2112.00056v2`, Corollary 3.3) also gives the Poincaré-disk determinant formula up to a factor of $2$. Our Theorem 3(b) presents an explicit elementary $\ell^2(\mathbb{N}, \mathbb{C})$ isometric realization $\Phi(z) = (z^k/\sqrt{k})_{k=1}^\infty$ of that kernel, paired with explicit exact integer/Gaussian-integer refutations for $\mathcal{S}_c\mathbb{P}_n(\mathbb{R})$ ($n \ge 3$) and $\mathcal{S}_c\mathbb{P}_n(\mathbb{C})$ ($n \ge 2$).
5. **Neeb–Ólafsson (*J. Funct. Anal.* 266(4):2174–2224, 2014; `arXiv:1206.2039`, §6 Propositions 6.1–6.2)** and **Frank–Lieb (*Calc. Var. PDE* 39:85–99, 2010; `arXiv:0904.4275v2`, Lemma 2.1 and Remark 2.4):** Neeb–Ólafsson (Proposition 6.1) already proved that the upper-half-space kernel $f_s(p + q^\sharp) = ((y + y')^2 + \|x - x'\|_2^2)^{-s/2}$ on $\mathbb{R}^2 \times (0, \infty)$ is positive definite if and only if $s \in \{0\} \cup [1, \infty)$ (with Proposition 6.2 giving the ball formulation), and Frank–Lieb established the sharp reflection-positivity boundary in the Riesz range. Setting $s = 2\beta$, Theorem 3(c) transfers this known exact threshold $\{0\} \cup [\tfrac{1}{2}, \infty)$ to $\mathcal{S}_c\mathbb{P}_2(\mathbb{C})$ via the explicit determinant identification $4\det((X+Y)/2) = ((y+y')^2 + \|x-x'\|_2^2)/(yy')$, accompanied by a self-contained elementary two-height proof.

---

## 2. Summary of Main Results and Honest Scope

We analyze Sra's Open Problem 1 across several fundamental geometric, affine, spectral, and local classes in $\mathbb{P}_n(\mathbb{F})$:

| Class of subsets $\mathcal{X} \subset \mathbb{P}_n(\mathbb{F})$ | Exact $\delta_S$-Hilbertianity Characterization | Proof, Witness & Prior-Art Status |
|---|---|---|
| Congruence-commuting families ($X X_0^{-1} Y = Y X_0^{-1} X$) | **Always** $\delta_S$-Hilbertian (strictly extends commuting sets) | Theorem 1 (applies Sra Prop. 2.3/Rem. 3.11 & Le–Nguyen) |
| Affine slices $(X_0 + V) \cap \mathbb{P}_2(\mathbb{F})$ of dimension $d \le 2$ | **Always** $\delta_S$-Hilbertian (both $\mathbb{F} = \mathbb{R}$ and $\mathbb{C}$) | Theorem 2(a) (**new** complete 2D classification) |
| 3D affine hyperplanes $\{X \in \mathbb{P}_2(\mathbb{C}) : \operatorname{tr}(WX) = c\}$ | $\delta_S$-Hilbertian **iff** $W$ is semidefinite ($\det W \ge 0$) | Theorem 2(b) ($W \succ 0$ via CLS/Virosztek; rank-1 & $\det W < 0$ **new**, 5-pt witness) |
| Sets with nonempty interior in $\mathbb{P}_n(\mathbb{F})$ ($n \ge 2$) | **Never** $\delta_S$-Hilbertian (fails on 5 pts in every open ball) | Theorems 2(c) & 5 (explicit integer & local witnesses **new**) |
| Constant-trace hyperplanes $\mathcal{T}_{H,c}\mathbb{P}_n(\mathbb{F}) = \{\operatorname{tr}(HX) = c\}$ | $\delta_S$-Hilbertian **iff** $n \le 2$ | Theorem 3(a) (follows from CLS/Virosztek & Zhang; explicit trace-30 witness **new**) |
| Constant-det hypersurfaces $\mathcal{S}_c\mathbb{P}_n(\mathbb{R}) = \{\det X = c\}$ | $\delta_S$-Hilbertian **iff** $n \le 2$ ($\mathcal{S}_c\mathbb{P}_2(\mathbb{R}) \cong \mathbb{H}^2$) | Theorem 3(b) ($n=2$ via Faraut–Harzallah/Sra + explicit $\ell^2$ map; $n \ge 3$ 12-pt witness **new**) |
| Constant-det hypersurfaces $\mathcal{S}_c\mathbb{P}_n(\mathbb{C}) = \{\det X = c\}$ | $\delta_S$-Hilbertian **iff** $n = 1$ ($\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$ fails on 5 pts) | Theorem 3(b), exact $4\log(\tfrac{256}{243})$ witness (**new**) |
| Wallach set of $\mathcal{S}_c\mathbb{P}_2(\mathbb{C}) \cong \mathbb{H}^3$ | **Exactly** $\{0\} \cup [\tfrac{1}{2}, \infty)$ (half of full-cone threshold $1$) | Theorem 3(c) (transfers Neeb–Ólafsson Prop. 6.1 / Frank–Lieb via matrix ID + elementary proof) |
| Rank-1 projective orbits $\mathcal{O}_{A,\alpha} = \{A^{1/2}(I_n + \alpha u u^*)A^{1/2}\}$ | **Always** $\delta_S$-Hilbertian for all $n \ge 2, \alpha > -1$; dim $2n-2$ & non-commuting iff $\alpha \ne 0$ | Theorem 4 (**new** closed-form formula & manifolds) |
| 4th-order local obstruction $Q_4(\{H_i\}, c)$ in $\mathbb{P}_n(\mathbb{C})$ | $Q_4 \le 0$ for **all** 2D affine & **all** $m=4$ stencils; $Q_4 > 0$ at $m=5$ in 3D | Theorem 5 (**new** tensor, SOS proof & 5-pt witness) |

### Honest Scope and Remaining Open Frontier
To maintain strict mathematical precision, we delineate explicitly what our results resolve (and which parts are new versus transfers/syntheses of prior work) and what remains open:
1. **Primary novel contributions:** (i) the complete dimension-by-dimension classification of all affine subspace slices of $\mathbb{P}_2(\mathbb{R})$ and $\mathbb{P}_2(\mathbb{C})$ of every dimension $0 \le d \le 4$ (Theorem 2, crediting Carlen–Lieb–Seiringer/Virosztek for the $W \succ 0$ subcase); (ii) the explicit closed-form $\delta_S$-formula and $(2n-2)$-dimensional non-commuting $\delta_S$-Hilbertian manifolds $\mathcal{O}_{A,\alpha}$ for every $n \ge 2$ and $\alpha \in (-1, \infty) \setminus \{0\}$ (Theorem 4); (iii) the exact translation-invariant 4th-order local CND obstruction $Q_4$, unconditional non-positivity on all 2D affine and all 4-point balanced stencils, and sharp 5-point integer violation inside every open ball of $\mathbb{P}_n(\mathbb{F})$ ($n \ge 2$) (Theorem 5); and (iv) six explicit exact integer/Gaussian-integer CND counterexamples (covering $\mathbb{P}_2(\mathbb{R})$, indefinite complex 3D hyperplanes, trace-30 $\mathcal{T}_{30}\mathbb{P}_3(\mathbb{R})$, the 12-point $\det=46656, \operatorname{tr}=189$ orthogonal orbit in $\mathbb{P}_3(\mathbb{R})$, the 5-point regular-tetrahedron $4\log(256/243)$ witness in $\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$, and the local $\varepsilon = 1/100$ witness).
2. **Transferred / synthesized results (credited above):** Theorem 1 assembles Sra (Prop. 2.3, Lemma 3.4, Rem. 3.11) with simultaneous congruence diagonalization (Le–Nguyen, Thms. 3–4); Theorem 3(a)'s $n \le 2$ vs. $n \ge 3$ dichotomy already follows from Carlen–Lieb–Seiringer/Virosztek (Thm. 2) and Zhang (`arXiv:2602.08164v1`, Thm. 1.6 & §§8–9); $\delta_S$-Hilbertianity of $\mathcal{S}_c\mathbb{P}_2(\mathbb{R}) \cong \mathbb{H}^2$ in Theorem 3(b) follows from Faraut–Harzallah (1974, Thm. 7.5) and Sra (`arXiv:2112.00056v2`, Cor. 3.3); and the sharp threshold $\{0\} \cup [\tfrac{1}{2}, \infty)$ in Theorem 3(c) is Neeb–Ólafsson (2014, Prop. 6.1–6.2) / Frank–Lieb (2010, Lemma 2.1 & Rem. 2.4) transferred to $\mathcal{S}_c\mathbb{P}_2(\mathbb{C})$ via the upper-half-space determinant identification.
3. **Remaining open frontier:**
   - **Global 4-point question:** Theorem 5 proves that the 4th-order local obstruction $Q_4$ is unconditionally non-positive on every 4-point balanced stencil in every $\mathbb{P}_n(\mathbb{C})$, and numerical searches found no 4-point global CND violation in $\mathbb{P}_n$, whereas 5 points suffice to break CND in $\mathbb{P}_2(\mathbb{R})$ and $\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$. Whether **every** 4-point subset $\{X_1, X_2, X_3, X_4\} \subset \mathbb{P}_n(\mathbb{F})$ ($n \ge 2$) is globally $\delta_S$-Hilbertian remains open.
   - **Arbitrary unstructured / curved subsets in $n \ge 3$:** Beyond the structural closures (Theorem 1), canonical slices and orbits (Theorems 2–4), and the local necessary condition $Q_4 \le 0$ (Theorem 5), a single finite algebraic criterion characterizing arbitrary curved or discrete subsets $\mathcal{X} \subset \mathbb{P}_n(\mathbb{F})$ for $n \ge 3$ remains open.

---

## 3. Core Foundational Lemmas

### Lemma 3.1 (Laplace–Gaussian CND Lemma)
*Let $\mathcal{X}$ be any nonempty set, let $s : \mathcal{X} \to \mathbb{R}$ be any real-valued function, and let $\phi : \mathcal{X} \to \mathcal{H}$ be a map into a real Hilbert space $\mathcal{H}$. Suppose*
$$A(x, y) := \frac{s(x) + s(y)}{2} + \|\phi(x) - \phi(y)\|_{\mathcal{H}}^2 > 0 \qquad \forall x, y \in \mathcal{X}.$$
*Then $K(x, y) := \log A(x, y)$ is conditionally negative definite on $\mathcal{X}$.*

**Proof.** Fix $m \ge 1$, $x_1, \dots, x_m \in \mathcal{X}$, and $c_1, \dots, c_m \in \mathbb{R}$ with $\sum_{i=1}^m c_i = 0$. Let $a_{\min} := \min_{i,j} A(x_i, x_j) > 0$. By Frullani's integral, for every $a > 0$,
$$\log a = \int_0^\infty \frac{e^{-t} - e^{-ta}}{t}\,dt.$$
To interchange summation and integration rigorously, observe that for every $0 < \varepsilon < R < \infty$, since $\sum_{i,j=1}^m c_i c_j = (\sum_{i=1}^m c_i)^2 = 0$, the term $e^{-t}$ cancels identically:
$$\sum_{i,j=1}^m c_i c_j \int_\varepsilon^R \frac{e^{-t} - e^{-t A(x_i, x_j)}}{t}\,dt = -\int_\varepsilon^R \frac{1}{t}\left(\sum_{i,j=1}^m c_i c_j e^{-t A(x_i, x_j)}\right) dt.$$
As $t \to 0^+$, $\sum_{i,j} c_i c_j e^{-t A(x_i, x_j)} = \sum_{i,j} c_i c_j (e^{-t A(x_i, x_j)} - 1) = O(t)$, so the integrand is bounded near $0$; as $t \to \infty$, it decays as $O(t^{-1} e^{-t a_{\min}})$. Thus the improper integral converges absolutely on $(0, \infty)$, and letting $\varepsilon \to 0^+$, $R \to \infty$ gives
$$\sum_{i,j=1}^m c_i c_j \log A(x_i, x_j) = -\int_0^\infty \frac{1}{t}\left(\sum_{i,j=1}^m c_i c_j e^{-t A(x_i, x_j)}\right) dt.$$
For each fixed $t > 0$, factor
$$e^{-t A(x_i, x_j)} = e^{-\frac{t}{2}s(x_i)} e^{-\frac{t}{2}s(x_j)} \cdot e^{-t \|\phi(x_i) - \phi(x_j)\|_{\mathcal{H}}^2}.$$
The vectors $\phi(x_1), \dots, \phi(x_m)$ lie in a finite-dimensional Euclidean subspace $\mathbb{R}^r \subset \mathcal{H}$ ($r \le m$). Using the $r$-dimensional Gaussian Fourier transform,
$$e^{-t \|\phi(x_i) - \phi(x_j)\|_2^2} = (4\pi t)^{-r/2} \int_{\mathbb{R}^r} e^{-\|\xi\|_2^2/(4t)} e^{i \xi \cdot (\phi(x_i) - \phi(x_j))}\,d\xi,$$
so for every $t > 0$,
$$\sum_{i,j=1}^m c_i c_j e^{-t A(x_i, x_j)} = (4\pi t)^{-r/2} \int_{\mathbb{R}^r} e^{-\|\xi\|_2^2/(4t)} \left|\sum_{i=1}^m c_i e^{-\frac{t}{2} s(x_i) + i \xi \cdot \phi(x_i)}\right|^2 d\xi \ge 0.$$
Therefore $\sum_{i,j=1}^m c_i c_j \log A(x_i, x_j) \le 0$. $\square$

---

## 4. Theorem 1: Structural Closure and Intrinsic Congruence-Commuting Criterion

*(Attribution: Congruence and inversion invariance of $\delta_S^2$ are proved in Sra `arXiv:1110.1773v4`, Proposition 2.3; scalar/commuting Hilbertianity is in Sra's Lemma 3.4 proof and Remark 3.11; and the simultaneous-diagonalization-via-congruence criterion for finite Hermitian families is in Le–Nguyen `arXiv:2007.14034`, Theorems 3–4. Theorem 1 assembles these facts into a unified structural closure statement for arbitrary subsets of $\mathbb{P}_n(\mathbb{C})$.)*

### Theorem 1
1. *(Closure properties)* The family of $\delta_S$-Hilbertian subsets of $\bigcup_{n \ge 1} \mathbb{P}_n(\mathbb{C})$ is closed under:
   - **Subsets:** if $\mathcal{X}$ is $\delta_S$-Hilbertian and $\mathcal{Y} \subset \mathcal{X}$, then $\mathcal{Y}$ is $\delta_S$-Hilbertian;
   - **$GL_n(\mathbb{C})$-congruence:** for any $A \in GL_n(\mathbb{C})$, $\mathcal{X} \subset \mathbb{P}_n(\mathbb{C})$ is $\delta_S$-Hilbertian iff $A^* \mathcal{X} A := \{A^* X A : X \in \mathcal{X}\}$ is $\delta_S$-Hilbertian (in particular, under *uniform* positive scaling $\lambda \mathcal{X}$, $\lambda > 0$, though **not** under independent elementwise positive rescaling: rays through the $\delta_S$-Hilbertian slice $\mathcal{S}_1\mathbb{P}_2(\mathbb{R})$ fill all of $\mathbb{P}_2(\mathbb{R})$);
   - **Inversion:** $\mathcal{X} \subset \mathbb{P}_n(\mathbb{C})$ is $\delta_S$-Hilbertian iff $\mathcal{X}^{-1} := \{X^{-1} : X \in \mathcal{X}\}$ is $\delta_S$-Hilbertian;
   - **Direct sums:** if $\mathcal{X}_r \subset \mathbb{P}_{n_r}(\mathbb{C})$ ($r = 1, \dots, k$) are $\delta_S$-Hilbertian, then $\mathcal{X}_1 \oplus \cdots \oplus \mathcal{X}_k \subset \mathbb{P}_{n_1 + \cdots + n_k}(\mathbb{C})$ is $\delta_S$-Hilbertian;
   - **Relative topological closure in $\mathbb{P}_n(\mathbb{C})$:** if $\mathcal{X}$ is $\delta_S$-Hilbertian, then $\overline{\mathcal{X}} \cap \mathbb{P}_n(\mathbb{C})$ is $\delta_S$-Hilbertian.
2. *(Intrinsic congruence-commuting criterion)* Let $\mathcal{X} \subset \mathbb{P}_n(\mathbb{C})$ be nonempty. The following are equivalent:
   - (i) There exists $A \in GL_n(\mathbb{C})$ such that $A^* X A$ is diagonal for every $X \in \mathcal{X}$.
   - (ii) There exists $X_0 \in \mathcal{X}$ such that $X X_0^{-1} Y = Y X_0^{-1} X$ for all $X, Y \in \mathcal{X}$.
   - (iii) For **every** $X_0 \in \mathcal{X}$, $X X_0^{-1} Y = Y X_0^{-1} X$ for all $X, Y \in \mathcal{X}$.

   Whenever (i)–(iii) hold, $\mathcal{X}$ is $\delta_S$-Hilbertian. Moreover, for every $n \ge 2$ there exist congruence-commuting families that do not commute in the ordinary sense, strictly extending Sra (`arXiv:1110.1773v4`, Remark 3.11) by applying Sra's Proposition 2.3 and Remark 3.11 alongside the congruence-diagonalization criterion (Le–Nguyen, Theorems 3–4).

**Proof.**
*(1)* Subset closure and pointwise-limit closure in $\mathbb{P}_n(\mathbb{C})$ are immediate from the definition of CND and continuity of $\delta_S^2$ on $\mathbb{P}_n(\mathbb{C}) \times \mathbb{P}_n(\mathbb{C})$. For congruence by $A \in GL_n(\mathbb{C})$,
$$\delta_S^2(A^* X A, A^* Y A) = \log\!\left(|\det A|^2 \det\!\frac{X+Y}{2}\right) - \frac{1}{2}\log\!\left(|\det A|^4 \det(XY)\right) = \delta_S^2(X, Y).$$
For inversion, using $\det(X^{-1} + Y^{-1}) = \det(X^{-1}(X+Y)Y^{-1}) = \det(X+Y)\det(XY)^{-1}$,
$$\delta_S^2(X^{-1}, Y^{-1}) = \log\!\left(2^{-n}\det(X+Y)\det(XY)^{-1}\right) + \frac{1}{2}\log\det(XY) = \delta_S^2(X, Y).$$
For direct sums, $\delta_S^2(\bigoplus_r X_r, \bigoplus_r Y_r) = \sum_{r=1}^k \delta_S^2(X_r, Y_r)$, and a finite sum of CND kernels is CND.

*(2)* $(i) \Rightarrow (iii)$: If $D_X := A^* X A$ is diagonal for all $X \in \mathcal{X}$, then for any $X_0, X, Y \in \mathcal{X}$, $X X_0^{-1} Y = (A^*)^{-1} D_X D_{X_0}^{-1} D_Y A^{-1} = (A^*)^{-1} D_Y D_{X_0}^{-1} D_X A^{-1} = Y X_0^{-1} X$.
$(iii) \Rightarrow (ii)$ is trivial since $\mathcal{X} \ne \emptyset$.
$(ii) \Rightarrow (i)$: Given $X_0 \in \mathcal{X}$ with $X X_0^{-1} Y = Y X_0^{-1} X$ for all $X, Y \in \mathcal{X}$, define $\widetilde{X} := X_0^{-1/2} X X_0^{-1/2} \in \mathbb{P}_n(\mathbb{C})$. Then for all $X, Y \in \mathcal{X}$,
$$\widetilde{X}\widetilde{Y} = X_0^{-1/2}(X X_0^{-1} Y) X_0^{-1/2} = X_0^{-1/2}(Y X_0^{-1} X) X_0^{-1/2} = \widetilde{Y}\widetilde{X}.$$
Thus $\{\widetilde{X} : X \in \mathcal{X}\}$ is a commuting family of Hermitian matrices, hence simultaneously unitarily diagonalizable by some unitary $U \in U(n)$. Taking $A := X_0^{-1/2} U \in GL_n(\mathbb{C})$ yields $A^* X A = U^* \widetilde{X} U$ diagonal for all $X \in \mathcal{X}$.

By congruence invariance and Sra's diagonal/scalar result (`arXiv:1110.1773v4`, Lemma 3.4: $\log((x+y)/2)$ is CND on $(0,\infty)$, which also follows directly from Lemma 3.1 with $s(x) = x$, $\phi \equiv 0$) combined with direct-sum closure over the $n$ diagonal coordinates, any simultaneously congruence-diagonalizable family is $\delta_S$-Hilbertian. Finally, for $n = 2$, taking $A = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}$ and diagonal matrices $D_1 = \operatorname{diag}(1, 2)$, $D_2 = \operatorname{diag}(2, 1)$ gives $X_1 = A^{-*} D_1 A^{-1}$ and $X_2 = A^{-*} D_2 A^{-1}$ with $X_1 X_2 \ne X_2 X_1$ yet congruence-commuting. $\square$

---

## 5. Theorem 2: Complete Dimension-by-Dimension Classification of All Affine Subspace Slices of $\mathbb{P}_2(\mathbb{R})$ and $\mathbb{P}_2(\mathbb{C})$

Let $\mathcal{A} = (X_0 + V) \cap \mathbb{P}_2(\mathbb{F})$ be any nonempty affine subspace slice of $\mathbb{P}_2(\mathbb{F})$ ($\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$), where $X_0 \in \mathcal{A}$ and $V \subset \mathbb{H}_2(\mathbb{F})$ is a real linear subspace of dimension $d = \dim_{\mathbb{R}} V \in \{0, 1, \dots, \dim_{\mathbb{R}}\mathbb{H}_2(\mathbb{F})\}$. Notice $\dim_{\mathbb{R}}\mathbb{H}_2(\mathbb{R}) = 3$ and $\dim_{\mathbb{R}}\mathbb{H}_2(\mathbb{C}) = 4$.

### Theorem 2
1. **(a) Dimensions $d \le 2$:** *Every affine subspace slice $\mathcal{A} = (X_0 + V) \cap \mathbb{P}_2(\mathbb{F})$ ($\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$) of real dimension $d \le 2$ is $\delta_S$-Hilbertian.*
2. **(b) Dimension $d = 3$ in $\mathbb{P}_2(\mathbb{C})$ (all affine hyperplanes):** *Let $W \in \mathbb{H}_2(\mathbb{C}) \setminus \{0\}$ and $c \in \mathbb{R}$ be such that the 3-dimensional affine hyperplane slice*
   $$\mathcal{H}_{W, c}(\mathbb{C}) := \{X \in \mathbb{P}_2(\mathbb{C}) : \operatorname{tr}(WX) = c\}$$
   *is nonempty. Then $\mathcal{H}_{W, c}(\mathbb{C})$ is $\delta_S$-Hilbertian **if and only if** $W$ is semidefinite ($\det W \ge 0$, i.e., $W \succeq 0$ or $W \preceq 0$).*
3. **(c) Full-dimensional / open subsets:** *For every $n \ge 2$ and $\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$, no subset $\mathcal{X} \subset \mathbb{P}_n(\mathbb{F})$ with nonempty interior (in particular, neither $\mathbb{P}_2(\mathbb{R})$ nor $\mathbb{P}_2(\mathbb{C})$) is $\delta_S$-Hilbertian. Globally, $\mathbb{P}_2(\mathbb{R})$ already fails on 5 integer matrices:*
   $$X_0 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix},\quad X_1 = \begin{pmatrix} 10 & 0 \\ 0 & 10 \end{pmatrix},\quad X_2 = \begin{pmatrix} 11 & 0 \\ 0 & 1 \end{pmatrix},\quad X_3 = \begin{pmatrix} 1 & 0 \\ 0 & 11 \end{pmatrix},\quad X_4 = \begin{pmatrix} 6 & 5 \\ 5 & 6 \end{pmatrix}$$
   *with weights $c = (3, 3, -2, -2, -2)$, which satisfy $\sum_{i,j=0}^4 c_i c_j \delta_S^2(X_i, X_j) > 0$.*

**Proof.**

#### Proof of (b) — Sufficiency ($\det W \ge 0$, valid over both $\mathbb{C}$ and $\mathbb{R}$)
Suppose $\det W \ge 0$ and $W \ne 0$. Replacing $(W, c)$ by $(-W, -c)$ if necessary, we have $W \succeq 0$ and $W \ne 0$. Since $\mathcal{H}_{W,c}(\mathbb{C}) \ne \emptyset$, picking $X_0 \in \mathcal{H}_{W,c}(\mathbb{C})$ yields $c = \operatorname{tr}(W X_0) > 0$.

- **Subcase 1 ($\det W > 0$, i.e., $W \succ 0$):** *(Note: As remarked in §1.3, this subcase also follows from Carlen–Lieb–Seiringer / Virosztek `arXiv:1910.10447`, Theorem 2, applied to $f_\eta(x) = -\log(x + \eta)$ as $\eta \downarrow 0$ on $2 \times 2$ density matrices, followed by congruence and scaling; we include the direct 3-line elementary parallelogram-law proof below.)* By congruence $X \mapsto W^{1/2} X W^{1/2}$ (Theorem 1), $\mathcal{H}_{W,c}(\mathbb{C})$ is $\delta_S$-isometric to the constant-trace hyperplane $\mathcal{T}_c \mathbb{P}_2(\mathbb{C}) = \{X \in \mathbb{P}_2(\mathbb{C}) : \operatorname{tr}(X) = c\}$. For any $X, Y \in \mathcal{T}_c \mathbb{P}_2(\mathbb{C})$, decompose $X = \frac{c}{2} I_2 + H_X$ and $Y = \frac{c}{2} I_2 + H_Y$ with $H_X, H_Y \in \mathbb{H}_2(\mathbb{C})$ traceless ($\operatorname{tr} H_X = \operatorname{tr} H_Y = 0$). For every $2 \times 2$ traceless Hermitian matrix $H = \begin{pmatrix} a & w \\ \bar{w} & -a \end{pmatrix}$, we have $\det(\frac{c}{2} I_2 + H) = \frac{c^2}{4} - a^2 - |w|^2 = \frac{c^2}{4} - \frac{1}{2}\|H\|_F^2$. Using the parallelogram law,
  $$\begin{aligned}
  \det\!\left(\frac{X + Y}{2}\right) &= \frac{c^2}{4} - \frac{1}{2}\left\|\frac{H_X + H_Y}{2}\right\|_F^2 \\
  &= \frac{\big(\frac{c^2}{4} - \frac{1}{2}\|H_X\|_F^2\big) + \big(\frac{c^2}{4} - \frac{1}{2}\|H_Y\|_F^2\big)}{2} + \frac{1}{8}\|H_X - H_Y\|_F^2 \\
  &= \frac{\det X + \det Y}{2} + \left\|\frac{H_X}{\sqrt{8}} - \frac{H_Y}{\sqrt{8}}\right\|_F^2.
  \end{aligned}$$
  Since $\det((X+Y)/2) > 0$, Lemma 3.1 applies with $s(X) = \det X$ and $\phi(X) = H_X / \sqrt{8}$ (into the 3-dimensional real Hilbert space of traceless $2 \times 2$ Hermitian matrices equipped with the Frobenius inner product), proving that $\log\det((X+Y)/2)$—and hence $\delta_S^2(X, Y)$—is CND on $\mathcal{T}_c \mathbb{P}_2(\mathbb{C})$.

- **Subcase 2 ($\det W = 0$, $W \succeq 0$, $W \ne 0$):** Then $W = v v^*$ for some $v \in \mathbb{C}^2 \setminus \{0\}$. Choose $U \in U(2)$ such that $U v = \|v\|_2 e_1$, and define the congruence $X \mapsto \widetilde{X} := \|v\|_2^2 U X U^*$. Then $\widetilde{X}_{11} = e_1^* (\|v\|_2^2 U X U^*) e_1 = v^* X v = \operatorname{tr}(WX) = c$, so $\mathcal{H}_{W,c}(\mathbb{C})$ is $\delta_S$-isometric to $\{X \in \mathbb{P}_2(\mathbb{C}) : X_{11} = c\}$. Writing $X = \begin{pmatrix} c & z_X \\ \bar{z}_X & d_X \end{pmatrix}$ and $Y = \begin{pmatrix} c & z_Y \\ \bar{z}_Y & d_Y \end{pmatrix}$, we obtain the exact identity
  $$\begin{aligned}
  \det\!\left(\frac{X + Y}{2}\right) &= c\,\frac{d_X + d_Y}{2} - \left|\frac{z_X + z_Y}{2}\right|^2 \\
  &= \frac{(c d_X - |z_X|^2) + (c d_Y - |z_Y|^2)}{2} + \frac{1}{4}|z_X - z_Y|^2 \\
  &= \frac{\det X + \det Y}{2} + \left|\frac{z_X}{2} - \frac{z_Y}{2}\right|^2.
  \end{aligned}$$
  Applying Lemma 3.1 with $s(X) = \det X$ and $\phi(X) = \frac{1}{2}(\operatorname{Re} z_X, \operatorname{Im} z_X) \in \mathbb{R}^2$ proves that $\delta_S^2$ is CND on $\mathcal{H}_{W,c}(\mathbb{C})$.

#### Proof of (a) — All Affine Slices of Dimension $d \le 2$ in $\mathbb{P}_2(\mathbb{R})$ and $\mathbb{P}_2(\mathbb{C})$
Let $\mathcal{A} = (X_0 + V) \cap \mathbb{P}_2(\mathbb{F})$ with $X_0 \in \mathcal{A}$ and $\dim_{\mathbb{R}} V \le 2$.
- If $d = 0$, $\mathcal{A} = \{X_0\}$ is trivially $\delta_S$-Hilbertian.
- If $d = 1$, congruence by $X_0^{-1/2}$ yields $(I_2 + \mathbb{R} H) \cap \mathbb{P}_2(\mathbb{F})$, which is a commuting family and hence $\delta_S$-Hilbertian by Theorem 1.
- If $d = 2$: First apply congruence by $X_0^{-1/2}$ so $\mathcal{A} = (I_2 + V) \cap \mathbb{P}_2(\mathbb{F})$. Decompose $\mathbb{H}_2(\mathbb{C}) = \mathbb{R} I_2 \oplus \operatorname{span}_{\mathbb{R}}(\sigma_x, \sigma_y, \sigma_z)$, where $\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$, $\sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}$, $\sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$. Let $\pi : \mathbb{H}_2(\mathbb{C}) \to \operatorname{span}_{\mathbb{R}}(\sigma_x, \sigma_y, \sigma_z) \cong \mathbb{R}^3$ be the traceless projection $H \mapsto H - \frac{\operatorname{tr} H}{2} I_2$. Since $\dim_{\mathbb{R}} V = 2$, we have $\dim_{\mathbb{R}} \pi(V) \le 2$, so $\pi(V)$ lies in some 2-dimensional plane in $\mathbb{R}^3$. Because conjugation $H \mapsto U H U^*$ by $U \in SU(2)$ acts on $\operatorname{span}_{\mathbb{R}}(\sigma_x, \sigma_y, \sigma_z)$ via the full rotation group $SO(3)$ (which acts transitively on 2-planes in $\mathbb{R}^3$) and fixes $I_2$, there exists $U \in SU(2)$ such that $U \pi(V) U^* \subset \operatorname{span}_{\mathbb{R}}(\sigma_z, \sigma_x)$, and hence $U V U^* \subset \operatorname{span}_{\mathbb{R}}(I_2, \sigma_z, \sigma_x) = \mathbb{H}_2(\mathbb{R})$. Thus $U \mathcal{A} U^* = (I_2 + U V U^*) \cap \mathbb{P}_2(\mathbb{R})$ is a 2-dimensional affine hyperplane slice $\mathcal{H}_{W, c}(\mathbb{R}) = \{X \in \mathbb{P}_2(\mathbb{R}) : \operatorname{tr}(WX) = c\}$ of $\mathbb{P}_2(\mathbb{R})$ for some nonzero $W \in \mathbb{H}_2(\mathbb{R})$ and $c \in \mathbb{R}$.

We classify $\mathcal{H}_{W, c}(\mathbb{R})$ by the sign of $\det W$:
1. **$\det W \ge 0$:** Already proved $\delta_S$-Hilbertian as a subset of $\mathcal{H}_{W, c}(\mathbb{C})$ in the proof of (b) above.
2. **$\det W < 0$ and $c = 0$:** Diagonalize $W = Q^T \operatorname{diag}(\lambda_1, -\lambda_2) Q$ with $Q \in O(2)$ and $\lambda_1, \lambda_2 > 0$. Setting $D = \operatorname{diag}(\lambda_1^{1/2}, \lambda_2^{1/2})$, the congruence $X \mapsto \widetilde{X} := D Q X Q^T D$ satisfies $\operatorname{tr}(WX) = \widetilde{X}_{11} - \widetilde{X}_{22} = 0$. Every real symmetric $2 \times 2$ matrix with $\widetilde{X}_{11} = \widetilde{X}_{22}$ has the form $\begin{pmatrix} a & b \\ b & a \end{pmatrix}$; all such matrices commute (simultaneously diagonalized by $\frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$), so $\mathcal{H}_{W,0}(\mathbb{R})$ is $\delta_S$-Hilbertian by Theorem 1.
3. **$\det W < 0$ and $c \ne 0$:** Replacing $(W, c)$ by $(-W, -c)$ if needed, $c > 0$. The congruence $X \mapsto \widetilde{X} := \frac{1}{c} D Q X Q^T D$ maps $\mathcal{H}_{W,c}(\mathbb{R})$ onto
   $$\mathcal{H}_{\operatorname{diag}(1,-1), 1}(\mathbb{R}) = \left\{ X(a, b) := \begin{pmatrix} a + 1 & b \\ b & a \end{pmatrix} : a > 0,\; a(a+1) - b^2 > 0 \right\}.$$
   Introduce the affine null coordinates $u := a + \frac{1}{2} + b$ and $v := a + \frac{1}{2} - b$. Observe that
   $$u v = \left(a + \frac{1}{2}\right)^2 - b^2 = a(a + 1) - b^2 + \frac{1}{4} = \det X(a, b) + \frac{1}{4} > \frac{1}{4},$$
   and $u + v = 2a + 1 > 1 > 0$; hence $u > 0$ and $v > 0$. For any $X(a, b)$ and $Y(a', b')$ with null coordinates $(u, v)$ and $(u', v')$, the midpoint $\frac{X + Y}{2}$ has null coordinates $(\frac{u+u'}{2}, \frac{v+v'}{2})$, giving
   $$\det\!\left(\frac{X + Y}{2}\right) = \left(\frac{u + u'}{2}\right)\left(\frac{v + v'}{2}\right) - \frac{1}{4} = \left(\frac{u + u'}{2}\right)\left(\frac{v + v'}{2}\right)\left(1 - \frac{1}{(u + u')(v + v')}\right).$$
   By Cauchy–Schwarz,
   $$(u + u')(v + v') \ge \big(\sqrt{uv} + \sqrt{u'v'}\big)^2 > \left(\frac{1}{2} + \frac{1}{2}\right)^2 = 1.$$
   Hence $0 < \frac{1}{(u+u')(v+v')} < 1$, and taking logarithms yields the convergent expansion
   $$\log\det\!\left(\frac{X + Y}{2}\right) = \log\!\left(\frac{u + u'}{2}\right) + \log\!\left(\frac{v + v'}{2}\right) - \sum_{k=1}^\infty \frac{1}{k\,(u + u')^k (v + v')^k}.$$
   - Both $\log((u + u')/2)$ and $\log((v + v')/2)$ are CND on $(0, \infty)$ by Lemma 3.1 (or Sra Lemma 3.4).
   - For every integer $k \ge 1$, the kernel $(u, u') \mapsto (u + u')^{-k} = \frac{1}{\Gamma(k)} \int_0^\infty t^{k-1} e^{-tu} e^{-tu'}\,dt$ is positive definite on $(0, \infty)$, and likewise $(v, v') \mapsto (v + v')^{-k}$ is positive definite on $(0, \infty)$. By the Schur product theorem, their pointwise product $(u + u')^{-k}(v + v')^{-k}$ is positive definite, so $-\frac{1}{k}(u + u')^{-k}(v + v')^{-k}$ is CND.
   - Since the cone of CND kernels is closed under positive linear combinations and pointwise limits, $\log\det((X+Y)/2)$—and therefore $\delta_S^2$—is CND on $\mathcal{H}_{W,c}(\mathbb{R})$.

This completes the proof of (a).

#### Proof of (c) and (b) — Necessity ($\det W < 0$ in $\mathbb{P}_2(\mathbb{C})$ and Open Subsets of $\mathbb{P}_n(\mathbb{F})$)
First, verify the 5-point integer witness in $\mathbb{P}_2(\mathbb{R})$ stated in (c): all five matrices $X_0, \dots, X_4$ are strictly positive definite (eigenvalues $(1,1)$, $(10,10)$, $(11,1)$, $(1,11)$, $(11,1)$), $\sum_{i=0}^4 c_i = 3 + 3 - 2 - 2 - 2 = 0$, and the symmetric matrix of integer determinants $D_{ij} = \det(X_i + X_j)$ is
$$\begin{pmatrix}
4 & 121 & 24 & 24 & 24 \\
121 & 400 & 231 & 231 & 231 \\
24 & 231 & 44 & 144 & 94 \\
24 & 231 & 144 & 44 & 94 \\
24 & 231 & 94 & 94 & 44
\end{pmatrix}.$$
Computing the exact rational product (grouping identical terms by symmetry):
$$\prod_{i,j=0}^4 \det(X_i + X_j)^{c_i c_j} = \frac{4^9 \cdot 400^9 \cdot 121^{18} \cdot 44^{12} \cdot 144^8 \cdot 94^{16}}{24^{36} \cdot 231^{36}} = \frac{2^{18} \cdot 5^{18} \cdot 11^{12} \cdot 47^{16}}{3^{56} \cdot 7^{36}} > 1$$
(numerically $\approx 1.282207 > 1$, so $\sum_{i,j} c_i c_j \delta_S^2(X_i, X_j) \approx +0.248583 > 0$). Thus $\mathbb{P}_2(\mathbb{R})$ is not $\delta_S$-Hilbertian (giving an exact integer counterpart to Sra's §3.1 numerical 5-point example). Moreover, Theorem 5 below constructs a 5-point CND violation inside every open ball around $I_2$ in $\mathbb{P}_2(\mathbb{R})$; by congruence and direct-sum embedding $X \mapsto X \oplus I_{n-2}$ (Theorem 1), no subset of $\mathbb{P}_n(\mathbb{F})$ ($n \ge 2$) with nonempty interior is $\delta_S$-Hilbertian.

Now prove necessity in (b): suppose $W \in \mathbb{H}_2(\mathbb{C})$ has $\det W < 0$. By unitary diagonalization $U W U^* = \operatorname{diag}(\lambda_1, -\lambda_2)$ ($\lambda_1, \lambda_2 > 0$) and congruence by $D = \operatorname{diag}(\lambda_1^{1/2}, \lambda_2^{1/2})$, $\mathcal{H}_{W,c}(\mathbb{C})$ is $\delta_S$-isometric to $\mathcal{H}_{\operatorname{diag}(1,-1), 0}(\mathbb{C})$ when $c = 0$, or (after rescaling by $|c|^{-1}$ and possibly negating $(W, c)$) to $\mathcal{H}_{\operatorname{diag}(1,-1), 1}(\mathbb{C})$ when $c \ne 0$.

- **Case $c = 0$:** Consider the real-linear bijection $\Phi : \mathbb{H}_2(\mathbb{R}) \to \{X \in \mathbb{H}_2(\mathbb{C}) : X_{11} = X_{22}\}$ defined by
  $$\Phi\!\begin{pmatrix} a + x & y \\ y & a - x \end{pmatrix} := \begin{pmatrix} a & x + i y \\ x - i y & a \end{pmatrix}.$$
  For every $M = \begin{pmatrix} a+x & y \\ y & a-x \end{pmatrix} \in \mathbb{H}_2(\mathbb{R})$, we have $\operatorname{tr} \Phi(M) = 2a = \operatorname{tr} M$ and $\det \Phi(M) = a^2 - x^2 - y^2 = \det M$. Hence $\Phi$ maps $\mathbb{P}_2(\mathbb{R})$ bijectively onto $\mathcal{H}_{\operatorname{diag}(1,-1), 0}(\mathbb{C})$ and preserves $\det((M+N)/2)$ and $\det(MN)$, i.e., $\Phi$ is a $\delta_S$-isometry between $\mathbb{P}_2(\mathbb{R})$ and $\mathcal{H}_{\operatorname{diag}(1,-1), 0}(\mathbb{C})$. Since $\mathbb{P}_2(\mathbb{R})$ fails CND, so does $\mathcal{H}_{\operatorname{diag}(1,-1), 0}(\mathbb{C})$.

- **Case $c \ne 0$ (reduced to $X_{11} - X_{22} = 1$):** Consider the five Gaussian-integer Hermitian matrices in $\mathcal{H}_{\operatorname{diag}(1,-1), 1}(\mathbb{C})$ (with scale $s = 5$):
  $$Y_0 = \begin{pmatrix} 11 & 0 \\ 0 & 10 \end{pmatrix},\quad Y_1 = \begin{pmatrix} 101 & 0 \\ 0 & 100 \end{pmatrix},\quad Y_2 = \begin{pmatrix} 61 & 50 \\ 50 & 60 \end{pmatrix},\quad Y_3 = \begin{pmatrix} 61 & -50 \\ -50 & 60 \end{pmatrix},\quad Y_4 = \begin{pmatrix} 61 & 50i \\ -50i & 60 \end{pmatrix}.$$
  Every $Y_k$ has $(Y_k)_{11} - (Y_k)_{22} = 1$ and strictly positive trace and determinant ($\det Y_0 = 110$, $\det Y_1 = 10100$, $\det Y_2 = \det Y_3 = \det Y_4 = 1160$), so $Y_0, \dots, Y_4 \in \mathcal{H}_{\operatorname{diag}(1,-1), 1}(\mathbb{C})$. With $c = (3, 3, -2, -2, -2)$ ($\sum c_k = 0$), the exact integer determinant matrix $E_{jk} = \det(Y_j + Y_k)$ has entries
  $$E_{00} = 440,\; E_{11} = 40400,\; E_{01} = 12320,\; E_{0,2..4} = 2540,\; E_{1,2..4} = 23420,$$
  $$E_{22} = E_{33} = E_{44} = 4640,\; E_{23} = 14640,\; E_{24} = E_{34} = 9640,$$
  and the exact rational product satisfies
  $$\prod_{j,k=0}^4 \det(Y_j + Y_k)^{c_j c_k} = \frac{440^9 \cdot 40400^9 \cdot 12320^{18} \cdot 4640^{12} \cdot 14640^8 \cdot 9640^{16}}{2540^{36} \cdot 23420^{36}} > 1$$
  (numerically $\approx 1.169861 > 1$, giving $\sum_{j,k} c_j c_k \delta_S^2(Y_j, Y_k) \approx +0.156885 > 0$, verified in exact integer arithmetic by `verify.py`). Therefore $\mathcal{H}_{\operatorname{diag}(1,-1), 1}(\mathbb{C})$ is not $\delta_S$-Hilbertian. $\square$

---

## 6. Theorem 3: Canonical Codimension-1 Slices Across All $n \ge 1$ and the Exact Wallach Set of $\mathcal{S}_c\mathbb{P}_2(\mathbb{C}) \cong \mathbb{H}^3$

### Theorem 3
1. **(a) Constant-trace hyperplanes (synthesis of prior results with explicit exact integer witness):** *Let $H \in \mathbb{P}_n(\mathbb{F})$ ($\mathbb{F} \in \{\mathbb{R}, \mathbb{C}\}$) and $c > 0$. The hyperplane*
   $$\mathcal{T}_{H, c}\mathbb{P}_n(\mathbb{F}) := \{X \in \mathbb{P}_n(\mathbb{F}) : \operatorname{tr}(HX) = c\}$$
   *is $\delta_S$-Hilbertian **if and only if** $n \le 2$.*
   *(Attribution: The $n \le 2$ sufficiency follows from Carlen–Lieb–Seiringer / Virosztek `arXiv:1910.10447`, Theorem 2, via $f_\eta(x) = -\log(x+\eta)$ as $\eta \downarrow 0$, and the $n \ge 3$ failure is implied by Zhang `arXiv:2602.08164v1`, Theorem 1.6 and §§8–9, via his shifted-$S$ integral representation of the QJSD on real trace-1 $3\times 3$ matrices. Below we give a direct 5-point exact integer trace-30 witness in $\mathcal{T}_{30}\mathbb{P}_3(\mathbb{R})$.)*
2. **(b) Constant-determinant hypersurfaces:** *Let $c > 0$ and $\mathcal{S}_c\mathbb{P}_n(\mathbb{F}) := \{X \in \mathbb{P}_n(\mathbb{F}) : \det X = c\}$.*
   - *Over $\mathbb{R}$: $\mathcal{S}_c\mathbb{P}_n(\mathbb{R})$ is $\delta_S$-Hilbertian **if and only if** $n \le 2$. For $n = 2$, $(\mathcal{S}_c\mathbb{P}_2(\mathbb{R}), \delta_S)$ is isometric to $(\mathbb{H}^2, \sqrt{2\log\cosh(r/2)})$ (whose negative-type property is Faraut–Harzallah 1974, Theorem 7.5; cf. Sra `arXiv:2112.00056v2`, Corollary 3.3), and admits the explicit isometric realization $\Phi : \mathcal{S}_c\mathbb{P}_2(\mathbb{R}) \to \ell^2(\mathbb{N}, \mathbb{C})$, $\Phi(z) = (z^k / \sqrt{k})_{k=1}^\infty$, via the Cayley–Poincaré disk map. For $n \ge 3$, failure is certified by an explicit 12-point $\pm 1$-weighted integer witness on $\mathcal{S}_{46656}\mathbb{P}_3(\mathbb{R}) \cap \mathcal{T}_{189}\mathbb{P}_3(\mathbb{R})$.*
   - *Over $\mathbb{C}$: $\mathcal{S}_c\mathbb{P}_n(\mathbb{C})$ is $\delta_S$-Hilbertian **if and only if** $n = 1$. Already for $n = 2$, $\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$ fails on 5 Gaussian-integer matrices with exact CND violation $4 \log(256/243) > 0$.*
3. **(c) Exact Wallach set of $\mathcal{S}_c\mathbb{P}_2(\mathbb{C}) \cong \mathbb{H}^3$ (transfer of Neeb–Ólafsson 2014 / Frank–Lieb 2010 via upper-half-space determinant identification):** *For every $c > 0$ and $\beta \in \mathbb{R}$, the kernel $e^{-\beta \delta_S^2(X, Y)}$ is positive definite on $\mathcal{S}_c\mathbb{P}_2(\mathbb{C})$ **if and only if** $\beta \in \{0\} \cup \left[\tfrac{1}{2}, \infty\right)$.*

(Contrast this with the full-cone complex Wallach set $\{0\} \cup [1, \infty)$ of $\mathbb{P}_2(\mathbb{C})$ from Faraut–Korányi 1994, Ch. VII — cf. Sra Theorem 3.10 for the real cone — and the real hypersurface $\mathcal{S}_c\mathbb{P}_2(\mathbb{R})$ whose Wallach set is $[0, \infty)$. Note that via the explicit matrix identification $4\det((X+Y)/2) = ((y+y')^2 + \|x-x'\|_2^2)/(yy')$ below, the sharp threshold $2\beta \in \{0\} \cup [1, \infty)$ is an exact prior theorem of Neeb–Ólafsson 2014, `arXiv:1206.2039`, Propositions 6.1–6.2, and Frank–Lieb 2010, `arXiv:0904.4275v2`, Lemma 2.1 and Remark 2.4; we include a self-contained elementary two-height proof alongside the matrix identification.)

**Proof.**

#### Proof of (a)
By congruence $X \mapsto H^{1/2} X H^{1/2}$ and positive rescaling (Theorem 1), $\mathcal{T}_{H,c}\mathbb{P}_n(\mathbb{F})$ is $\delta_S$-isometric to $\mathcal{T}_1\mathbb{P}_n(\mathbb{F})$.
- For $n = 1$, $\mathcal{T}_1\mathbb{P}_1(\mathbb{F}) = \{1\}$ is a singleton.
- For $n = 2$, $\mathcal{T}_1\mathbb{P}_2(\mathbb{F})$ is $\delta_S$-Hilbertian by Theorem 2(b) (with $W = I_2 \succ 0$).
- For $n \ge 3$, it suffices by scaling and direct-sum padding ($X \mapsto X \oplus I_{n-3}$ inside $\mathcal{T}_{30 + (n-3)}\mathbb{P}_n(\mathbb{R})$) to exhibit a 5-point CND violation in $\mathcal{T}_{30}\mathbb{P}_3(\mathbb{R})$. Using the five $2 \times 2$ integer matrices $X_0, \dots, X_4$ from Theorem 2(c), define $\widetilde{X}_i := \operatorname{diag}(X_i, 30 - \operatorname{tr} X_i) \in \mathbb{P}_3(\mathbb{R})$:
  $$\widetilde{X}_0 = \operatorname{diag}(X_0, 28),\; \widetilde{X}_1 = \operatorname{diag}(X_1, 10),\; \widetilde{X}_2 = \operatorname{diag}(X_2, 18),\; \widetilde{X}_3 = \operatorname{diag}(X_3, 18),\; \widetilde{X}_4 = \operatorname{diag}(X_4, 18).$$
  Every $\widetilde{X}_i \in \mathcal{T}_{30}\mathbb{P}_3(\mathbb{R})$ is strictly positive definite with trace $30$, and with $c = (3, 3, -2, -2, -2)$ we have $\det(\widetilde{X}_i + \widetilde{X}_j) = \det(X_i + X_j) \cdot (60 - \operatorname{tr} X_i - \operatorname{tr} X_j)$. The scalar factor contributes
  $$\frac{56^9 \cdot 20^9 \cdot 38^{18} \cdot 36^{36}}{46^{36} \cdot 28^{36}} = \frac{2^{27} \cdot 3^{72} \cdot 5^9 \cdot 19^{18}}{7^{27} \cdot 23^{36}},$$
  and multiplying by the $2 \times 2$ product from Theorem 2(c) yields the exact rational inequality
  $$\prod_{i,j=0}^4 \det(\widetilde{X}_i + \widetilde{X}_j)^{c_i c_j} > 1$$
  (numerically $\approx 1.140103 > 1$, so $\sum_{i,j} c_i c_j \delta_S^2(\widetilde{X}_i, \widetilde{X}_j) \approx +0.131119 > 0$, verified exactly in `verify.py`). Thus $\mathcal{T}_{H,c}\mathbb{P}_n(\mathbb{F})$ fails CND for all $n \ge 3$.

#### Proof of (b) — Real Constant-Determinant Hypersurfaces $\mathcal{S}_c\mathbb{P}_n(\mathbb{R})$
By rescaling $X \mapsto c^{-1/n} X$, we reduce to $c = 1$. For $n = 1$, $\mathcal{S}_1\mathbb{P}_1(\mathbb{R}) = \{1\}$ is trivial.

- **Case $n = 2$ (Explicit isometric embedding into $\ell^2(\mathbb{N}, \mathbb{C})$):**
  For any $X = \begin{pmatrix} a & b \\ b & d \end{pmatrix} \in \mathcal{S}_1\mathbb{P}_2(\mathbb{R})$ (so $a, d > 0$ and $ad - b^2 = 1$), note $a + d \ge 2\sqrt{ad} \ge 2$, hence $a + d + 2 > 0$. Define the Cayley–Poincaré coordinate
  $$z(X) := \frac{(a - d) + 2 i b}{a + d + 2} \in \mathbb{C}.$$
  Using $(a - d)^2 + 4b^2 = (a + d)^2 - 4(ad - b^2) = (a + d)^2 - 4$, we obtain
  $$1 - |z(X)|^2 = \frac{(a + d + 2)^2 - \big((a + d)^2 - 4\big)}{(a + d + 2)^2} = \frac{4(a + d + 2)}{(a + d + 2)^2} = \frac{4}{a + d + 2} > 0,$$
  so $z(X)$ lies in the open unit disk $\mathbb{D} := \{z \in \mathbb{C} : |z| < 1\}$ (indeed $X \mapsto z(X)$ is a bijection $\mathcal{S}_1\mathbb{P}_2(\mathbb{R}) \to \mathbb{D}$). For any $X = \begin{pmatrix} a & b \\ b & d \end{pmatrix}$ and $Y = \begin{pmatrix} a' & b' \\ b' & d' \end{pmatrix}$ in $\mathcal{S}_1\mathbb{P}_2(\mathbb{R})$, write $z = z(X)$, $w = z(Y)$. Compute the algebraic identity:
  $$\begin{aligned}
  |1 - z \bar{w}|^2 &= 1 - 2\operatorname{Re}(z \bar{w}) + |z|^2 |w|^2 \\
  &= \frac{(a+d+2)^2(a'+d'+2)^2 - 2\big((a-d)(a'-d') + 4bb'\big)(a+d+2)(a'+d'+2) + \big((a+d)^2-4\big)\big((a'+d')^2-4\big)}{(a+d+2)^2(a'+d'+2)^2}.
  \end{aligned}$$
  Divide numerator and denominator by $(a + d + 2)(a' + d' + 2)$, noting $(a+d)^2 - 4 = (a+d+2)(a+d-2)$:
  $$\begin{aligned}
  \frac{|1 - z \bar{w}|^2}{(1 - |z|^2)(1 - |w|^2)}
  &= \frac{(a+d+2)(a'+d'+2) - 2\big((a-d)(a'-d') + 4bb'\big) + (a+d-2)(a'+d'-2)}{16} \\
  &= \frac{2(a+d)(a'+d') + 8 - 2(aa' - ad' - da' + dd' + 4bb')}{16} \\
  &= \frac{4 + 2(ad' + da' - 2bb')}{8} = \frac{2 + ad' + da' - 2bb'}{4}.
  \end{aligned}$$
  On the other hand, since $ad - b^2 = a'd' - b'^2 = 1$,
  $$\det\!\left(\frac{X + Y}{2}\right) = \frac{(a + a')(d + d') - (b + b')^2}{4} = \frac{(ad - b^2) + (a'd' - b'^2) + ad' + da' - 2bb'}{4} = \frac{2 + ad' + da' - 2bb'}{4}.$$
  Therefore, for all $X, Y \in \mathcal{S}_1\mathbb{P}_2(\mathbb{R})$, we have the exact rational identity
  $$\det\!\left(\frac{X + Y}{2}\right) = \frac{|1 - z(X)\overline{z(Y)}|^2}{(1 - |z(X)|^2)(1 - |z(Y)|^2)}.$$
  Taking logarithms and expanding $-\log(1 - \zeta) = \sum_{k=1}^\infty \frac{\zeta^k}{k}$ (absolutely convergent since $|z(X)|, |z(Y)| < 1$) gives
  $$\begin{aligned}
  \delta_S^2(X, Y) &= -\log(1 - |z|^2) - \log(1 - |w|^2) + \log(1 - z\bar{w}) + \log(1 - \bar{z}w) \\
  &= \sum_{k=1}^\infty \frac{|z|^{2k} + |w|^{2k} - z^k \bar{w}^k - \bar{z}^k w^k}{k} = \sum_{k=1}^\infty \frac{|z^k - w^k|^2}{k} = \|\Phi(z) - \Phi(w)\|_{\ell^2(\mathbb{N}, \mathbb{C})}^2,
  \end{aligned}$$
  where $\Phi(z) := \big(z^k / \sqrt{k}\big)_{k=1}^\infty \in \ell^2(\mathbb{N}, \mathbb{C})$. (Viewed over $\mathbb{R}$, $\ell^2(\mathbb{N}, \mathbb{C}) \cong \ell^2(\mathbb{N}, \mathbb{R})$.) Thus $(\mathcal{S}_c\mathbb{P}_2(\mathbb{R}), \delta_S)$ embeds **isometrically** into a real Hilbert space, giving an explicit $\ell^2$ realization of the negative-type kernel $2\log\cosh(r/2)$ on $\mathbb{H}^2$ (Faraut–Harzallah 1974, Theorem 7.5; cf. Sra `arXiv:2112.00056v2`, Corollary 3.3). (Directly, for every $\beta > 0$, $(1 - z\bar{w})^{-\beta} = \sum_{k=0}^\infty \binom{\beta + k - 1}{k} z^k \bar{w}^k$ has strictly positive Taylor coefficients, so $e^{-\beta \delta_S^2(X, Y)} = (1 - |z|^2)^\beta (1 - |w|^2)^\beta |(1 - z\bar{w})^{-\beta}|^2$ is transparently PD.)

- **Case $n \ge 3$ (12-point $\pm 1$-weighted integer witness on $\mathcal{S}_{46656}\mathbb{P}_3(\mathbb{R})$):**
  By direct-sum padding $M_k \mapsto M_k \oplus I_{n-3}$ and positive rescaling, it suffices to refute $\mathcal{S}_{46656}\mathbb{P}_3(\mathbb{R})$. For each of the four cube body-diagonal sign vectors $v \in \{(1,1,1), (1,1,-1), (1,-1,1), (-1,1,1)\}$, the scaled Householder matrix $3 H_v := 3 I_3 - 2 v v^T \in \mathbb{Z}^{3 \times 3}$ satisfies $(3 H_v)^T (3 H_v) = 9 I_3$, so $Q_v := \frac{1}{3}(3 H_v) \in O(3)$. Let $P_{12}$ and $P_{23}$ denote the transposition permutation matrices swapping coordinates $(1,2)$ and $(2,3)$, respectively. Consider the twelve integer matrices $R_0, \dots, R_{11} \in \mathbb{Z}^{3 \times 3}$ obtained as $P \cdot (3 H_v)$ for $P \in \{I_3, P_{12}, P_{23}\}$ and $v$ in the listed order (each satisfying $R_k^T R_k = 9 I_3$), and define
  $$M_k := R_k \operatorname{diag}(16, 4, 1) R_k^T \in \mathbb{P}_3(\mathbb{R}), \qquad k = 0, \dots, 11.$$
  Every $M_k$ lies on the orthogonal orbit $\mathcal{O}_{(144, 36, 9)}$ of $\operatorname{diag}(144, 36, 9)$, so every $M_k$ has **exact constant determinant** $\det M_k = 144 \cdot 36 \cdot 9 = 46656 = 6^6$ and **exact constant trace** $\operatorname{tr} M_k = 189$. With balanced $\pm 1$ weights
  $$c = (-1, 1, -1, 1,\; 1, -1, -1, 1,\; 1, 1, -1, -1), \qquad \sum_{k=0}^{11} c_k = 0,$$
  exact rational evaluation (`verify.py`) certifies the exact closed-form 8th power
  $$\prod_{j,k=0}^{11} \det(M_j + M_k)^{c_j c_k} = \left(\frac{2 \cdot 17 \cdot 29^2 \cdot 457}{3^2 \cdot 5^2 \cdot 233^2}\right)^8 = \left(\frac{13067458}{12215025}\right)^8 > 1$$
  (numerically $\approx 1.715434 > 1$, giving $\sum_{j,k=0}^{11} c_j c_k \delta_S^2(M_j, M_k) = 8\log(13067458/12215025) \approx +0.539666 > 0$). Thus $\mathcal{S}_c\mathbb{P}_n(\mathbb{R})$ is not $\delta_S$-Hilbertian for any $n \ge 3$; moreover, the codimension-2 intersection $\mathcal{S}_c\mathbb{P}_3(\mathbb{R}) \cap \mathcal{T}_{c'}\mathbb{P}_3(\mathbb{R})$ already fails at the witnessed level $(c, c') = (46656, 189)$ and all its positive rescalings $c' / c^{1/3} = 189 / 36 = 21/4$ (whereas at the AM–GM boundary $c' = 3c^{1/3}$, the intersection $\{c^{1/3} I_3\}$ is a singleton).

#### Proof of (b) — Complex Constant-Determinant Hypersurfaces $\mathcal{S}_c\mathbb{P}_n(\mathbb{C})$
For $n = 1$, $\mathcal{S}_c\mathbb{P}_1(\mathbb{C}) = \{c\}$ is a singleton. For $n \ge 2$, by scaling and direct-sum padding ($X \mapsto X \oplus I_{n-2}$), it suffices to refute $\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$. Consider the five Gaussian-integer Hermitian matrices (the identity plus a regular tetrahedron of radius $\sqrt{3}$ in $\operatorname{span}(\sigma_x, \sigma_y, \sigma_z)$ shifted by $2 I_2$):
$$X_0 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix},\quad X_1 = \begin{pmatrix} 3 & 1 - i \\ 1 + i & 1 \end{pmatrix},\quad X_2 = \begin{pmatrix} 1 & 1 + i \\ 1 - i & 3 \end{pmatrix},\quad X_3 = \begin{pmatrix} 1 & -1 - i \\ -1 + i & 3 \end{pmatrix},\quad X_4 = \begin{pmatrix} 3 & -1 + i \\ -1 - i & 1 \end{pmatrix}.$$
Check directly:
- $X_0 = I_2 \in \mathbb{P}_2(\mathbb{C})$ has $\operatorname{tr}(X_0) = 2$ and $\det X_0 = 1$; for each $k \in \{1, 2, 3, 4\}$, $X_k \in \mathbb{P}_2(\mathbb{C})$ has $\operatorname{tr}(X_k) = 4$ and $\det X_k = 3 \cdot 1 - |1 \pm i|^2 = 3 - 2 = 1$.
- For every $k \in \{1, 2, 3, 4\}$: $\det(X_0 + X_k) = 4 \cdot 2 - |1 \pm i|^2 = 8 - 2 = 6$, so $\det\!\left(\frac{X_0 + X_k}{2}\right) = \frac{3}{2}$.
- For every $1 \le j < k \le 4$: notice $X_k = 2 I_2 + u_k \cdot \vec{\sigma}$ where $u_1 = (1, 1, 1)$, $u_2 = (1, -1, -1)$, $u_3 = (-1, 1, -1)$, $u_4 = (-1, -1, 1)$ satisfy $\|u_k\|_2^2 = 3$ and $\langle u_j, u_k \rangle = -1$ ($j \ne k$), so $\|u_j + u_k\|_2^2 = 3 + 3 - 2 = 4$, and therefore
  $$\det(X_j + X_k) = \det\!\big(4 I_2 + (u_j + u_k) \cdot \vec{\sigma}\big) = 4^2 - \|u_j + u_k\|_2^2 = 16 - 4 = 12, \qquad \det\!\left(\frac{X_j + X_k}{2}\right) = 3.$$
- With weights $c = (-4, 1, 1, 1, 1)$ ($\sum_{k=0}^4 c_k = 0$), since $\delta_S^2(X_k, X_k) = 0$:
  $$\begin{aligned}
  \sum_{j,k=0}^4 c_j c_k \delta_S^2(X_j, X_k) &= 2 \sum_{k=1}^4 (-4)(1) \log\!\left(\frac{3}{2}\right) + 2 \sum_{1 \le j < k \le 4} (1)(1) \log(3) \\
  &= -32 \log\!\left(\frac{3}{2}\right) + 12 \log(3) = 32 \log 2 - 20 \log 3 = 4 \log\!\left(\frac{2^8}{3^5}\right) = 4 \log\!\left(\frac{256}{243}\right) > 0!
  \end{aligned}$$
Thus $\mathcal{S}_c\mathbb{P}_n(\mathbb{C})$ is not $\delta_S$-Hilbertian for any $n \ge 2$.

#### Proof of (c) — Exact Wallach Set $\{0\} \cup [\frac{1}{2}, \infty)$ of $\mathcal{S}_c\mathbb{P}_2(\mathbb{C}) \cong \mathbb{H}^3$
By scaling, set $c = 1$. Parameterize $\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$ bijectively by upper half-space coordinates $(x, y) \in \mathbb{R}^2 \times (0, \infty)$ via
$$X(x, y) := \begin{pmatrix} \dfrac{1}{y} & \dfrac{x_1 + i x_2}{y} \\[8pt] \dfrac{x_1 - i x_2}{y} & \dfrac{y^2 + x_1^2 + x_2^2}{y} \end{pmatrix}.$$
(Every $X = \begin{pmatrix} a & w \\ \bar{w} & d \end{pmatrix} \in \mathcal{S}_1\mathbb{P}_2(\mathbb{C})$ has $a > 0$, uniquely determining $y = 1/a > 0$ and $x_1 + i x_2 = w/a$, with $d = (1 + |w|^2)/a = (y^2 + \|x\|_2^2)/y$.) For any $(x, y), (x', y') \in \mathbb{R}^2 \times (0, \infty)$, direct expansion gives
$$\begin{aligned}
4 \det\!\left(\frac{X(x, y) + X(x', y')}{2}\right) &= \left(\frac{1}{y} + \frac{1}{y'}\right)\left(y + y' + \frac{\|x\|_2^2}{y} + \frac{\|x'\|_2^2}{y'}\right) - \left\|\frac{x}{y} + \frac{x'}{y'}\right\|_2^2 \\
&= \frac{(y + y')^2 + \|x - x'\|_2^2}{y y'}.
\end{aligned}$$
Since $\det X(x, y) = \det X(x', y') = 1$, for every $\beta \in \mathbb{R}$,
$$e^{-\beta \delta_S^2(X(x, y), X(x', y'))} = (2y)^\beta (2y')^\beta \, K_\beta\big((x, y), (x', y')\big), \qquad K_\beta\big((x, y), (x', y')\big) := \big((y + y')^2 + \|x - x'\|_2^2\big)^{-\beta}.$$
Because $(2y)^\beta > 0$ can be absorbed into weights $c_j \mapsto (2y_j)^\beta c_j$, $e^{-\beta \delta_S^2}$ is PD on $\mathcal{S}_1\mathbb{P}_2(\mathbb{C})$ if and only if $K_\beta$ is PD on $\mathbb{R}^2 \times (0, \infty)$. Note that $K_\beta$ is precisely the upper-half-space reflection-positivity kernel $f_s(p + q^\sharp) = \|p + q^\sharp\|_2^{-s}$ ($s = 2\beta$, $(y, x)^\sharp = (y, -x)$) whose exact positive-definiteness range $s \in \{0\} \cup [1, \infty)$ was established by Neeb–Ólafsson (*J. Funct. Anal.* 266(4), 2014, `arXiv:1206.2039`, Proposition 6.1; Proposition 6.2 for the ball model) and Frank–Lieb (2010, `arXiv:0904.4275v2`, Lemma 2.1 and Remark 2.4). For completeness, we include a self-contained elementary derivation of all cases below.

1. **Case $\beta = 0$:** $e^{0} \equiv 1$ is trivially PD.
2. **Case $\beta < 0$:** For any two distinct points $X \ne Y$, $\delta_S^2(X, Y) > 0$, so the $2 \times 2$ Gram matrix $\begin{pmatrix} 1 & e^{-\beta \delta_S^2(X,Y)} \\ e^{-\beta \delta_S^2(X,Y)} & 1 \end{pmatrix}$ has determinant $1 - e^{-2\beta \delta_S^2(X,Y)} < 0$, not PD.
3. **Sufficiency at $\beta = \frac{1}{2}$:** For any $t > 0$ and $z \in \mathbb{R}^2$, combine $\frac{1}{\sqrt{a}} = \frac{1}{\sqrt{\pi}} \int_0^\infty u^{-1/2} e^{-ua}\,du$ with the 2D Gaussian Fourier identity $e^{-u\|z\|_2^2} = \frac{1}{4\pi u}\int_{\mathbb{R}^2} e^{-\|\xi\|_2^2/(4u)} e^{i \xi \cdot z}\,d\xi$:
   $$\frac{1}{\sqrt{t^2 + \|z\|_2^2}} = \frac{1}{4\pi^{3/2}} \int_{\mathbb{R}^2} e^{i \xi \cdot z} \left(\int_0^\infty u^{-3/2} e^{-u t^2 - \|\xi\|_2^2/(4u)}\,du\right) d\xi,$$
   where Fubini is justified because the absolute integrand integrates over $\xi$ to $4\pi u^{-1/2} e^{-u t^2} \in L^1(0, \infty)$. For any $\alpha, \gamma > 0$, substituting $v = \sqrt{\gamma/u}$ gives
   $$\int_0^\infty u^{-3/2} e^{-\alpha u - \gamma/u}\,du = \frac{2}{\sqrt{\gamma}} e^{-2\sqrt{\alpha\gamma}} \int_0^\infty e^{-(v - \sqrt{\alpha\gamma}/v)^2}\,dv = \sqrt{\frac{\pi}{\gamma}}\, e^{-2\sqrt{\alpha\gamma}},$$
   using the elementary substitution $v \mapsto \sqrt{\alpha\gamma}/v$ to evaluate $\int_0^\infty e^{-(v - c/v)^2}\,dv = \frac{1}{2}\int_0^\infty (1 + c/v^2) e^{-(v - c/v)^2}\,dv = \frac{1}{2}\int_{-\infty}^\infty e^{-w^2}\,dw = \frac{\sqrt{\pi}}{2}$. Setting $\alpha = t^2$ and $\gamma = \|\xi\|_2^2 / 4$ yields
   $$\frac{1}{\sqrt{t^2 + \|z\|_2^2}} = \frac{1}{2\pi} \int_{\mathbb{R}^2} \frac{e^{-t\|\xi\|_2}}{\|\xi\|_2} e^{i \xi \cdot z}\,d\xi.$$
   Substituting $t = y + y'$ and $z = x - x'$ gives, for all finite point sets and complex weights $c_j$,
   $$\sum_{j,k} c_j \bar{c}_k K_{1/2}\big((x_j, y_j), (x_k, y_k)\big) = \frac{1}{2\pi} \int_{\mathbb{R}^2} \frac{1}{\|\xi\|_2} \left|\sum_j c_j e^{-y_j \|\xi\|_2 + i \xi \cdot x_j}\right|^2 d\xi \ge 0.$$
   Hence $K_{1/2}$ is PD.

4. **Sufficiency for all $\beta > \frac{1}{2}$:** Let $\mathcal{L}_+ := \{(s, \xi) \in \mathbb{R} \times \mathbb{R}^2 : s > \|\xi\|_2\}$ be the open forward Lorentz cone and $\Omega := \mathcal{L}_+ + i \mathbb{R}^3 \subset \mathbb{C}^3$ its convex tube domain. Define
   $$F_\beta(w) := \iint_{\mathcal{L}_+} e^{-w_0 s + w_1 \xi_1 + w_2 \xi_2} \big(s^2 - \|\xi\|_2^2\big)^{\beta - 3/2}\,ds\,d\xi, \qquad w = (w_0, w_1, w_2) \in \Omega.$$
   If $w = u + i v \in \Omega$ with $\delta := u_0 - \sqrt{u_1^2 + u_2^2} > 0$, then $u_0 s - u_1 \xi_1 - u_2 \xi_2 \ge \delta s$ on $\mathcal{L}_+$. Passing to polar coordinates $\xi = s \tau (\cos\theta, \sin\theta)$ ($\tau \in (0, 1)$) shows
   $$\iint_{\mathcal{L}_+} e^{-\delta s} (s^2 - \|\xi\|_2^2)^{\beta - 3/2}\,ds\,d\xi = 2\pi \left(\int_0^\infty e^{-\delta s} s^{2\beta - 1}\,ds\right)\left(\int_0^1 \tau (1 - \tau^2)^{\beta - 3/2}\,d\tau\right) = \frac{\pi \Gamma(2\beta)}{(\beta - \frac{1}{2})\,\delta^{2\beta}} < \infty,$$
   since $\beta > \frac{1}{2}$. Thus $F_\beta$ converges absolutely and locally uniformly on $\Omega$, hence is holomorphic on $\Omega$. For real $w \in \mathcal{L}_+$, $SO^+(1, 2)$-invariance of the measure $(s^2 - \|\xi\|_2^2)^{\beta - 3/2}\,ds\,d\xi$ reduces $w$ to $(\sqrt{q(w)}, 0, 0)$, where $q(w) := w_0^2 - w_1^2 - w_2^2$, giving
   $$F_\beta(w) = \frac{\pi \Gamma(2\beta)}{\beta - \frac{1}{2}}\, q(w)^{-\beta} \qquad \forall w \in \mathcal{L}_+.$$
   Furthermore, $q(w) \ne 0$ everywhere on $\Omega$: if $q(u + i v) = 0$ with $u \in \mathcal{L}_+$ and $v \in \mathbb{R}^3$, then $q(v) = q(u) > 0$ forces $|v_0| > \sqrt{v_1^2 + v_2^2}$, which by Cauchy–Schwarz prevents $u_0 v_0 - u_1 v_1 - u_2 v_2 = 0$ (the imaginary part of $q(u + i v)$). Since $\Omega$ is convex, $q(w)^{-\beta}$ extends uniquely as a holomorphic function on $\Omega$, and along the segment $w(\lambda) = (t, i \lambda z_1, i \lambda z_2) \in \Omega$ ($\lambda \in [0, 1]$, $t > 0$, $z \in \mathbb{R}^2$), $q(w(\lambda)) = t^2 + \lambda^2 \|z\|_2^2 > 0$. By the identity theorem on $\Omega$, evaluating at $\lambda = 1$ yields
   $$\big(t^2 + \|z\|_2^2\big)^{-\beta} = \frac{\beta - \frac{1}{2}}{\pi \Gamma(2\beta)} \iint_{\mathcal{L}_+} e^{-t s + i \xi \cdot z} \big(s^2 - \|\xi\|_2^2\big)^{\beta - 3/2}\,ds\,d\xi.$$
   Setting $t = y + y'$ and $z = x - x'$ gives
   $$\sum_{j,k} c_j \bar{c}_k K_\beta\big((x_j, y_j), (x_k, y_k)\big) = \frac{\beta - \frac{1}{2}}{\pi \Gamma(2\beta)} \iint_{\mathcal{L}_+} \left|\sum_j c_j e^{-y_j s + i \xi \cdot x_j}\right|^2 \big(s^2 - \|\xi\|_2^2\big)^{\beta - 3/2}\,ds\,d\xi \ge 0.$$
   Hence $K_\beta$ is PD for every $\beta > \frac{1}{2}$.

5. **Necessity — failure for every $\beta \in (0, \frac{1}{2})$:**
   Fix $\beta \in (0, \frac{1}{2})$ and suppose for contradiction that $K_\beta$ is PD on $\mathbb{R}^2 \times (0, \infty)$. For any $\varepsilon > 0$, define the smooth radial kernel on $\mathbb{R}^2$
   $$g_\varepsilon(z) := K_\beta\big((z, \varepsilon), (0, \varepsilon)\big) - 2 K_\beta\big((z, \varepsilon), (0, 2\varepsilon)\big) + K_\beta\big((z, 2\varepsilon), (0, 2\varepsilon)\big) = (4\varepsilon^2 + \|z\|_2^2)^{-\beta} - 2(9\varepsilon^2 + \|z\|_2^2)^{-\beta} + (16\varepsilon^2 + \|z\|_2^2)^{-\beta}.$$
   As $\|z\|_2 \to \infty$, Taylor expansion in $\varepsilon^2 / \|z\|_2^2$ gives $g_\varepsilon(z) = -2\beta \varepsilon^2 \|z\|_2^{-2-2\beta} + O(\|z\|_2^{-4-2\beta})$, so $g_\varepsilon \in L^1(\mathbb{R}^2)$ (since $\beta > 0$). Choose any nonzero $\chi \in C_c(\mathbb{R}^2)$ with $\|\chi\|_{L^2(\mathbb{R}^2)} = 1$, and for $R > 0$ set $\psi_R(x) := R^{-1} e^{i e_1 \cdot x} \chi(x/R)$. Since $K_\beta$ is continuous and PD on $\mathbb{R}^2 \times (0, \infty)$, approximating the continuous compactly supported integral by finite Riemann sums on the two slices $y = \varepsilon$ (weight $+\psi_R$) and $y = 2\varepsilon$ (weight $-\psi_R$) yields
   $$0 \le \iint_{\mathbb{R}^2 \times \mathbb{R}^2} \psi_R(x)\overline{\psi_R(x')}\, g_\varepsilon(x - x')\,dx\,dx' = \int_{\mathbb{R}^2} g_\varepsilon(z) e^{i e_1 \cdot z} \left(\int_{\mathbb{R}^2} \chi(u)\overline{\chi(u - z/R)}\,du\right) dz.$$
   By Cauchy–Schwarz, the inner integral is bounded in modulus by $1$ and converges pointwise to $1$ as $R \to \infty$. By dominated convergence (since $g_\varepsilon \in L^1(\mathbb{R}^2)$),
   $$\widehat{g_\varepsilon}(e_1) := \int_{\mathbb{R}^2} g_\varepsilon(z) e^{i e_1 \cdot z}\,dz \ge 0 \qquad \forall \varepsilon > 0.$$
   Now compute $\widehat{g_\varepsilon}(e_1)$ explicitly via $A^{-\beta} = \frac{1}{\Gamma(\beta)} \int_0^\infty u^{\beta - 1} e^{-u A}\,du$:
   $$g_\varepsilon(z) = \frac{1}{\Gamma(\beta)} \int_0^\infty u^{\beta - 1} \big(e^{-4\varepsilon^2 u} - 2 e^{-9\varepsilon^2 u} + e^{-16\varepsilon^2 u}\big) e^{-u \|z\|_2^2}\,du.$$
   Because $|e^{-4\varepsilon^2 u} - 2e^{-9\varepsilon^2 u} + e^{-16\varepsilon^2 u}| = O(u)$ as $u \to 0^+$ and $O(e^{-4\varepsilon^2 u})$ as $u \to \infty$, integrating over $z \in \mathbb{R}^2$ first is justified by Fubini (since $u^{\beta - 1} \cdot O(u) \cdot \pi u^{-1} = O(u^{\beta - 1}) \in L^1(0, 1)$ for $\beta > 0$) and gives $\int_{\mathbb{R}^2} e^{-u\|z\|_2^2 + i e_1 \cdot z}\,dz = \frac{\pi}{u} e^{-1/(4u)}$:
   $$\widehat{g_\varepsilon}(e_1) = \frac{\pi}{\Gamma(\beta)} \int_0^\infty u^{\beta - 2} \big(e^{-4\varepsilon^2 u} - 2 e^{-9\varepsilon^2 u} + e^{-16\varepsilon^2 u}\big) e^{-1/(4u)}\,du.$$
   Substituting $v = \varepsilon^2 u$ gives
   $$\varepsilon^{2\beta - 2}\,\widehat{g_\varepsilon}(e_1) = \frac{\pi}{\Gamma(\beta)} \int_0^\infty v^{\beta - 2} \big(e^{-4v} - 2 e^{-9v} + e^{-16v}\big) e^{-\varepsilon^2/(4v)}\,dv.$$
   Since $v^{\beta - 2} |e^{-4v} - 2 e^{-9v} + e^{-16v}| \in L^1(0, \infty)$ for all $\beta > 0$ and $e^{-\varepsilon^2/(4v)} \uparrow 1$ as $\varepsilon \to 0^+$, dominated convergence and one integration by parts (boundary terms vanish because $v^{\beta-1}(e^{-4v} - 2e^{-9v} + e^{-16v}) = O(v^\beta) \to 0$ as $v \to 0^+$) yield
   $$\begin{aligned}
   \lim_{\varepsilon \to 0^+} \varepsilon^{2\beta - 2}\,\widehat{g_\varepsilon}(e_1)
   &= \frac{\pi}{\Gamma(\beta)} \left(-\frac{1}{\beta - 1}\right) \int_0^\infty v^{\beta - 1}\big(-4 e^{-4v} + 18 e^{-9v} - 16 e^{-16v}\big)\,dv \\
   &= \frac{\pi}{1 - \beta} \big(-4^{1-\beta} + 2 \cdot 9^{1-\beta} - 16^{1-\beta}\big) \\
   &= -\frac{\pi}{1 - \beta} \Big(2^{2 - 2\beta} - 2 \cdot 3^{2 - 2\beta} + 4^{2 - 2\beta}\Big).
   \end{aligned}$$
   For every $\beta \in (0, \frac{1}{2})$, the exponent $p := 2 - 2\beta$ satisfies $1 < p < 2$, so $t \mapsto t^p$ is **strictly convex** on $(0, \infty)$, whence $2^p + 4^p > 2 \cdot 3^p$. Since $\pi / (1 - \beta) > 0$, we conclude
   $$\lim_{\varepsilon \to 0^+} \varepsilon^{2\beta - 2}\,\widehat{g_\varepsilon}(e_1) < 0,$$
   so $\widehat{g_\varepsilon}(e_1) < 0$ for all sufficiently small $\varepsilon > 0$, contradicting $\widehat{g_\varepsilon}(e_1) \ge 0$. $\square$

---

## 7. Theorem 4: Higher-Dimensional Non-Commuting Rank-One Projective Orbits in Every $\mathbb{P}_n(\mathbb{C})$

Theorem 3 might tempt one to conjecture that non-commuting $\delta_S$-Hilbertian manifolds exist only in low matrix dimension ($n = 2$). The next theorem shows that every $\mathbb{P}_n(\mathbb{C})$ ($n \ge 2$) contains $(2n - 2)$-real-dimensional non-commuting $\delta_S$-Hilbertian submanifolds, while the 12-point $\pm 1$-weighted witness of Theorem 3(b) demonstrates that moving from two distinct eigenvalues to three distinct eigenvalues can already destroy $\delta_S$-Hilbertianity.

### Theorem 4
*For every $n \ge 2$, every $A \in \mathbb{P}_n(\mathbb{C})$, and every real scalar $\alpha > -1$, the congruence image of the rank-one projective unitary orbit*
$$\mathcal{O}_{A, \alpha} := \Big\{ A^{1/2}(I_n + \alpha u u^*) A^{1/2} : u \in \mathbb{C}^n,\; \|u\|_2 = 1 \Big\} \subset \mathbb{P}_n(\mathbb{C})$$
*is $\delta_S$-Hilbertian, and satisfies the exact closed-form identity for all unit vectors $u, v \in \mathbb{C}^n$:*
$$\delta_S^2\!\big(A^{1/2}(I_n + \alpha u u^*)A^{1/2},\; A^{1/2}(I_n + \alpha v v^*)A^{1/2}\big) = \log\!\left(1 + \frac{\alpha^2}{8(1 + \alpha)} \|u u^* - v v^*\|_F^2\right).$$
*Geometry: for $\alpha \in (-1, \infty) \setminus \{0\}$, $\mathcal{O}_{A, \alpha}$ is a $(2n - 2)$-real-dimensional non-commuting smooth submanifold (diffeomorphic to $\mathbb{CP}^{n-1}$); at $\alpha = 0$, $\mathcal{O}_{A, 0} = \{A\}$ is a $0$-dimensional singleton (trivially commuting, with constant trace $\operatorname{tr}(A)$). When $A$ is scalar, $\mathcal{O}_{A, \alpha}$ is a genuine unitary orbit of constant trace and constant determinant; for nonscalar $A$, $\mathcal{O}_{A, \alpha}$ is the congruence image $A^{1/2}\mathcal{O}_{I_n, \alpha} A^{1/2}$ with constant determinant $(1 + \alpha)\det A$, and when $\alpha \ne 0$ its trace $\operatorname{tr}(A) + \alpha u^* A u$ varies with $u$.*
*Sharpness: for $n \ge 3$, general unitary/orthogonal orbits with three distinct eigenvalues need not be $\delta_S$-Hilbertian, as witnessed by the 12-point $\pm 1$-weighted integer counterexample on $\mathcal{O}_{(144, 36, 9)} \subset \mathbb{P}_3(\mathbb{R})$ in Theorem 3(b).*

**Proof.** By congruence invariance (Theorem 1), take $A = I_n$. Write $X_u := I_n + \alpha u u^*$ ($\|u\|_2 = 1$). Since $u u^*$ has eigenvalues $1$ (multiplicity $1$) and $0$ (multiplicity $n - 1$), $X_u \in \mathbb{P}_n(\mathbb{C})$ iff $\alpha > -1$, with $\det X_u = 1 + \alpha > 0$. For any unit vectors $u, v \in \mathbb{C}^n$, set $B := [u,\; v] \in \mathbb{C}^{n \times 2}$. By Sylvester's determinant identity $\det(I_n + \frac{\alpha}{2} B B^*) = \det(I_2 + \frac{\alpha}{2} B^* B)$,
$$\begin{aligned}
\det\!\left(\frac{X_u + X_v}{2}\right) &= \det\!\left(I_n + \frac{\alpha}{2}(u u^* + v v^*)\right) = \det\!\begin{pmatrix} 1 + \frac{\alpha}{2} & \frac{\alpha}{2} u^* v \\ \frac{\alpha}{2} v^* u & 1 + \frac{\alpha}{2} \end{pmatrix} \\
&= \left(1 + \frac{\alpha}{2}\right)^2 - \frac{\alpha^2}{4} |u^* v|^2 = (1 + \alpha) + \frac{\alpha^2}{4}\big(1 - |u^* v|^2\big).
\end{aligned}$$
Since $\|u u^* - v v^*\|_F^2 = \operatorname{tr}(u u^*) + \operatorname{tr}(v v^*) - 2\operatorname{tr}(u u^* v v^*) = 2(1 - |u^* v|^2)$, this becomes
$$\det\!\left(\frac{X_u + X_v}{2}\right) = (1 + \alpha) + \frac{\alpha^2}{8}\|u u^* - v v^*\|_F^2,$$
and dividing by $\sqrt{\det X_u \det X_v} = 1 + \alpha$ yields the stated formula for $\delta_S^2$. Applying Lemma 3.1 with constant $s(u) = 1 + \alpha$ and $\phi(u) = \frac{\alpha}{2\sqrt{2}} u u^* \in \mathbb{H}_n(\mathbb{C})$ proves that $\delta_S^2$ is CND on $\mathcal{O}_{A,\alpha}$. (Note that even adding two scalar multiples of $I_2$ to the 1D real orbit $\mathcal{O}_{I_2, 10}(\mathbb{R})$ breaks CND: the witness of Theorem 2(c) consists precisely of $X_0 = I_2$, $X_1 = 10 I_2$, and three matrices $X_2, X_3, X_4 \in \mathcal{O}_{I_2, 10}(\mathbb{R})$.) $\square$

---

## 8. Theorem 5: Exact 4th-Order Local Obstruction Tensor $Q_4$ and the Sharp 2D-vs-3D Transition

### Theorem 5
*Let $H_1, \dots, H_m \in \mathbb{H}_n(\mathbb{C})$ and $c = (c_1, \dots, c_m) \in \mathbb{R}^m$ satisfy the first-order balance conditions*
$$\sum_{i=1}^m c_i = 0 \qquad \text{and} \qquad \sum_{i=1}^m c_i H_i = 0.$$
1. **(Exact 4th-order expansion)** *As $\varepsilon \to 0$,*
   $$\sum_{i,j=1}^m c_i c_j \delta_S^2(I_n + \varepsilon H_i, I_n + \varepsilon H_j) = \frac{\varepsilon^4}{64}\, Q_4(\{H_i\}, c) + O(\varepsilon^5),$$
   *where*
   $$Q_4(\{H_i\}, c) := -6\left\|\sum_{i=1}^m c_i H_i^2\right\|_F^2 + \sum_{i,j=1}^m c_i c_j \|[H_i, H_j]\|_F^2.$$
   *Moreover, $Q_4$ is invariant under uniform Hermitian translations $H_i \mapsto H_i - A$ ($A \in \mathbb{H}_n(\mathbb{C})$).*
2. **(Unconditional local non-positivity in 2D and for $m \le 4$)** *In every dimension $n \ge 1$, if either (i) $H_1, \dots, H_m$ lie in a 2-dimensional real affine subspace of $\mathbb{H}_n(\mathbb{C})$, or (ii) $m \le 4$, then $Q_4(\{H_i\}, c) \le 0$.*
3. **(Sharp 5-point integer violation in 3D and every open ball of $\mathbb{P}_n(\mathbb{F})$, $n \ge 2$)** *In the 3-dimensional subspace $\mathbb{H}_2(\mathbb{R}) = \operatorname{span}_{\mathbb{R}}(I_2, \sigma_z, \sigma_x)$, the five integer matrices*
   $$H_1 = 5 I_2,\quad H_2 = -5 I_2,\quad H_3 = 5\sigma_z,\quad H_4 = -3\sigma_z + 4\sigma_x,\quad H_5 = -3\sigma_z - 4\sigma_x$$
   *with integer weights $c = (8, 8, -6, -5, -5)$ satisfy $\|H_i\|_{\mathrm{op}} = 5$ for every $i = 1, \dots, 5$, $\sum c_i = 0$, $\sum c_i H_i = 0$, $\sum c_i H_i^2 = 0$, and*
   $$Q_4(\{H_i\}, c) = +614400 > 0.$$
   *Consequently, for every open operator-norm ball $B_{\mathrm{op}}(I_2, r)$ of radius $r > 0$, choosing any sufficiently small $\varepsilon \in (0, r/5)$ yields $\|\varepsilon H_i\|_{\mathrm{op}} = 5\varepsilon < r$, so $\{I_2 + \varepsilon H_i\}_{i=1}^5 \subset B_{\mathrm{op}}(I_2, r) \cap \mathbb{P}_2(\mathbb{R})$ violates CND. (Explicitly, at $\varepsilon = 1/100$, the five points lie at operator-norm distance $5\varepsilon = 1/20$ from $I_2$ and violate CND with exact rational product $\approx 1.0000962066 > 1$, verified in exact integer arithmetic by `verify.py`.)*

**Proof.**

*(1) Taylor expansion and translation invariance.* For $|\varepsilon| < (\max_i \|H_i\|_{\mathrm{op}})^{-1}$, we have $I_n + \varepsilon H_i \in \mathbb{P}_n(\mathbb{C})$ and $\log\det(I_n + A) = \sum_{k=1}^4 \frac{(-1)^{k-1}}{k} \operatorname{tr}(A^k) + O(\|A\|^5)$. Because $\sum_i c_i = 0$, the $-\frac{1}{2}\log\det(I_n + \varepsilon H_i) - \frac{1}{2}\log\det(I_n + \varepsilon H_j)$ terms vanish identically under $\sum_{i,j} c_i c_j$, leaving
$$\sum_{i,j=1}^m c_i c_j \delta_S^2(I_n + \varepsilon H_i, I_n + \varepsilon H_j) = \sum_{k=1}^4 \frac{(-1)^{k-1}}{k}\varepsilon^k S_k + O(\varepsilon^5), \qquad S_k := \sum_{i,j=1}^m c_i c_j \operatorname{tr}\!\left(\left(\frac{H_i + H_j}{2}\right)^k\right).$$
Using $\sum c_i = 0$ and $\sum c_i H_i = 0$:
- $S_1 = \frac{1}{2}\sum_{i,j} c_i c_j \operatorname{tr}(H_i + H_j) = 0$;
- $S_2 = \frac{1}{4}\sum_{i,j} c_i c_j \operatorname{tr}(H_i^2 + 2 H_i H_j + H_j^2) = \frac{1}{2}\operatorname{tr}\!\big((\sum c_i H_i)^2\big) = 0$;
- $S_3 = \frac{1}{8}\sum_{i,j} c_i c_j \operatorname{tr}(H_i^3 + 3 H_i^2 H_j + 3 H_i H_j^2 + H_j^3) = \frac{3}{4}\operatorname{tr}\!\big((\sum c_i H_i^2)(\sum c_j H_j)\big) = 0$.

For $k = 4$, expanding $(H_i + H_j)^4$ produces $16$ words: the $2$ words of degree $(4,0)$ or $(0,4)$ vanish by $\sum c_i = 0$; the $8$ words of degree $(3,1)$ or $(1,3)$ vanish by $\sum c_i H_i = 0$; of the $6$ words of degree $(2,2)$, four ($H_i^2 H_j^2, H_j^2 H_i^2, H_i H_j^2 H_i, H_j H_i^2 H_j$) have trace $\operatorname{tr}(H_i^2 H_j^2)$ and two ($H_i H_j H_i H_j, H_j H_i H_j H_i$) have trace $\operatorname{tr}(H_i H_j H_i H_j)$. Since $[H_i, H_j]^* = -[H_i, H_j]$, we have
$$\|[H_i, H_j]\|_F^2 = -\operatorname{tr}\!\big((H_i H_j - H_j H_i)^2\big) = 2\operatorname{tr}(H_i^2 H_j^2) - 2\operatorname{tr}(H_i H_j H_i H_j),$$
so $4\operatorname{tr}(H_i^2 H_j^2) + 2\operatorname{tr}(H_i H_j H_i H_j) = 6\operatorname{tr}(H_i^2 H_j^2) - \|[H_i, H_j]\|_F^2$. Multiplying by $\frac{(-1)^{4-1}}{4} \cdot \frac{1}{16} = -\frac{1}{64}$ yields
$$-\frac{1}{4} S_4 = \frac{1}{64}\left(-6\left\|\sum_{i=1}^m c_i H_i^2\right\|_F^2 + \sum_{i,j=1}^m c_i c_j \|[H_i, H_j]\|_F^2\right) = \frac{1}{64}\, Q_4(\{H_i\}, c).$$
For translation invariance under $H_i \mapsto H_i - A$ ($A \in \mathbb{H}_n(\mathbb{C})$): first, $\sum c_i (H_i - A)^2 = \sum c_i H_i^2 - (\sum c_i H_i) A - A(\sum c_i H_i) + (\sum c_i) A^2 = \sum c_i H_i^2$. Second, setting $C_{ij} := [H_i, H_j]$ and $B_i := [H_i, A]$, we have $[H_i - A, H_j - A] = C_{ij} - B_i + B_j$, while $\sum_i c_i B_i = [\sum c_i H_i, A] = 0$ and $\sum_j c_j C_{ij} = [H_i, \sum_j c_j H_j] = 0$. Expanding $\|C_{ij} - B_i + B_j\|_F^2$ and summing against $c_i c_j$ causes all five extra terms ($\|B_i\|_F^2$, $\|B_j\|_F^2$, $-2\operatorname{Re}\langle C_{ij}, B_i\rangle$, $+2\operatorname{Re}\langle C_{ij}, B_j\rangle$, $-2\operatorname{Re}\langle B_i, B_j\rangle$) to vanish identically, so $Q_4(\{H_i - A\}, c) = Q_4(\{H_i\}, c)$.

*(2) Unconditional non-positivity in 2D and for $m \le 4$.* First observe that if $m \le 4$ and $c \ne 0$, then after permuting indices so $c_m \ne 0$ and translating by $A = H_1$, $\widetilde{H}_1 = 0$ and $\widetilde{H}_m = -\sum_{i=2}^{m-1} (c_i / c_m) \widetilde{H}_i$ lies in $\operatorname{span}_{\mathbb{R}}(\{\widetilde{H}_i\}_{2 \le i \le m-1})$, which has dimension at most $m - 2 \le 2$. Thus case (ii) reduces to case (i).

Now suppose $H_1, \dots, H_m$ lie in a 2-dimensional real affine subspace $A + \operatorname{span}_{\mathbb{R}}(U, V)$ with $U, V \in \mathbb{H}_n(\mathbb{C})$. By translation invariance, replace $H_i$ by $\widetilde{H}_i = H_i - A = a_i U + b_i V$ ($a_i, b_i \in \mathbb{R}$), and define the real $2 \times 2$ symmetric matrix
$$S = \begin{pmatrix} \alpha & \gamma \\ \gamma & \beta \end{pmatrix} := \sum_{i=1}^m c_i \begin{pmatrix} a_i^2 & a_i b_i \\ a_i b_i & b_i^2 \end{pmatrix}.$$
Then $M := \sum_{i=1}^m c_i \widetilde{H}_i^2 = \alpha U^2 + \gamma(UV + VU) + \beta V^2$, and since $[\widetilde{H}_i, \widetilde{H}_j] = (a_i b_j - b_i a_j)[U, V]$,
$$\sum_{i,j=1}^m c_i c_j \|[\widetilde{H}_i, \widetilde{H}_j]\|_F^2 = \left(\sum_{i,j=1}^m c_i c_j (a_i b_j - b_i a_j)^2\right)\|[U, V]\|_F^2 = 2(\alpha \beta - \gamma^2)\|[U, V]\|_F^2 = 2(\det S)\|[U, V]\|_F^2.$$
- If $\det S \le 0$, then $Q_4 = -6\|M\|_F^2 + 2(\det S)\|[U, V]\|_F^2 \le 0$ immediately.
- If $\det S > 0$, then $S$ is definite. Replacing $c$ by $-c$ negates $S$ while leaving $Q_4$ unchanged, so assume $S \succ 0$ and write $S = R^T R$ with $R = \begin{pmatrix} r_{11} & r_{12} \\ r_{21} & r_{22} \end{pmatrix} \in GL_2(\mathbb{R})$. Define Hermitian matrices $\widetilde{U} := r_{11} U + r_{12} V$ and $\widetilde{V} := r_{21} U + r_{22} V$. Directly, $\widetilde{U}^2 + \widetilde{V}^2 = \alpha U^2 + \gamma(UV + VU) + \beta V^2 = M$, and $[\widetilde{U}, \widetilde{V}] = (\det R)[U, V]$, so $\|[\widetilde{U}, \widetilde{V}]\|_F^2 = (\det S)\|[U, V]\|_F^2$. Now use the exact sum-of-squares matrix identity valid for **every** pair of Hermitian matrices $A, B \in \mathbb{H}_n(\mathbb{C})$:
  $$\|A^2 + B^2\|_F^2 - \|[A, B]\|_F^2 = \operatorname{tr}(A^4) + \operatorname{tr}(B^4) + 2\operatorname{tr}(ABAB) = \|A^2 - B^2\|_F^2 + \|AB + BA\|_F^2 \ge 0.$$
  Applying this to $A = \widetilde{U}$, $B = \widetilde{V}$ gives
  $$Q_4 = -6\|\widetilde{U}^2 + \widetilde{V}^2\|_F^2 + 2\|[\widetilde{U}, \widetilde{V}]\|_F^2 = -4\|\widetilde{U}^2 + \widetilde{V}^2\|_F^2 - 2\|\widetilde{U}^2 - \widetilde{V}^2\|_F^2 - 2\|\widetilde{U}\widetilde{V} + \widetilde{V}\widetilde{U}\|_F^2 \le 0.$$

*(3) Sharp 5-point integer violation in 3D.* For $H_1 = 5I_2$, $H_2 = -5I_2$, $H_3 = 5\sigma_z$, $H_4 = -3\sigma_z + 4\sigma_x$, $H_5 = -3\sigma_z - 4\sigma_x$ and $c = (8, 8, -6, -5, -5)$:
- $\sum c_i = 8 + 8 - 6 - 5 - 5 = 0$;
- $\sum c_i H_i = (40 - 40)I_2 + (-30 + 15 + 15)\sigma_z + (-20 + 20)\sigma_x = 0$;
- $H_i^2 = 25 I_2$ for all $i = 1, \dots, 5$, so $M = \sum c_i H_i^2 = 25(\sum c_i) I_2 = 0$;
- $H_1, H_2$ commute with all $H_j$, while $[H_3, H_4] = 40 i \sigma_y$ ($\|\cdot\|_F^2 = 3200$), $[H_3, H_5] = -40 i \sigma_y$ ($\|\cdot\|_F^2 = 3200$), and $[H_4, H_5] = 48 i \sigma_y$ ($\|\cdot\|_F^2 = 4608$).

Hence
$$Q_4(\{H_i\}, c) = 2(c_3 c_4 \cdot 3200 + c_3 c_5 \cdot 3200 + c_4 c_5 \cdot 4608) = 2(96000 + 96000 + 115200) = 614400 > 0.$$
Thus $\sum_{i,j=1}^5 c_i c_j \delta_S^2(I_2 + \varepsilon H_i, I_2 + \varepsilon H_j) = 9600\,\varepsilon^4 + O(\varepsilon^5) > 0$ for all sufficiently small $\varepsilon > 0$; since $H_i^2 = 25 I_2$ implies $\|\varepsilon H_i\|_{\mathrm{op}} = 5\varepsilon$, for any radius $r > 0$ choosing sufficiently small $\varepsilon \in (0, r/5)$ places all five points inside $B_{\mathrm{op}}(I_2, r) \cap \mathbb{P}_2(\mathbb{R})$. By congruence and $X \mapsto X \oplus I_{n-2}$, every open ball in $\mathbb{P}_n(\mathbb{F})$ ($n \ge 2$) contains a 5-point CND violation. $\square$

---

## 9. Exact Machine-Checkable Verification

The standalone script `verify.py` (pure Python standard library `fractions.Fraction`, zero floating-point operations, zero `assert` statements, `-O`-safe) certifies all six explicit finite CND counterexamples (exact Sylvester / $LDL^*$ positive-definiteness and exact rational product inequalities $> 1$, including the local $\varepsilon = 1/100$ witness at operator-norm radius $1/20$), checks the algebraic identities of Theorems 1–5 on exact rational and Gaussian-rational examples, verifies the exact 4th-order Taylor polynomial identity in $\mathbb{Q}[t]/(t^5)$ for $Q_4$ on the 5-point and 4-point stencils, checks exact Gram PSD of the Cayley–Poincaré $\ell^2$ truncation on rational examples, and runs four negative controls. General analytic arguments (Frullani/Gaussian Fourier integral in Lemma 3.1, infinite-series convergences, and the Lorentz-cone/Fourier threshold in Theorem 3(c)) are established in prose above.
