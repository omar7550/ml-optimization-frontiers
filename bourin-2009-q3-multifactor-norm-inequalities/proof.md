# Complete Sharp Phase Diagram for Multi-Factor Bourin–Audenaert Norm Inequalities

## 1. Problem Provenance and Exact Statement

In his landmark paper on matrix subadditivity inequalities, Jean-Christophe Bourin (*Matrix subadditivity inequalities and block-matrices*, *International Journal of Mathematics* **20**(6) (2009), 679–691; `doi:10.1142/S0129167X09005509`; `arXiv:0805.1954`) posed **Question 3** (Section 1, p. 6 of `arXiv:0805.1954`):

> **Bourin (2009), Question 3 (editorial display correcting two preprint typos noted below).** Given positive semidefinite matrices $A, B \ge 0$ and $p, q \ge 0$, is it true that for every unitarily invariant (symmetric) norm $\|\cdot\|$,
> $$\|A^{p+q} + B^{p+q}\| \le \|(A^p + B^p)(A^q + B^q)\|\;? \tag{Q3-2}$$
> More generally, let $p = \sum_{i=1}^m p_i$ and $q = \sum_{i=1}^m q_i$ where $p_i, q_i \ge 0$, $i = 1, \dots, m$. Does
> $$\|A^p + B^q\| \le \|(A^{p_1} + B^{q_1}) \cdots (A^{p_m} + B^{q_m})\| \tag{Q3-$m$}$$
> hold? One may also ask whether stronger inequalities like
> $$\|A^{p+q} + B^{p+q}\| \le \|(A^p + B^p)^{1/2}(A^q + B^q)(A^p + B^p)^{1/2}\| \tag{Q3-sand}$$
> hold true.

*(Editorial transcription note on `arXiv:0805.1954v1`, Section 1, p. 6: the preprint literally prints $\|A^p + B^p\| \le \|(A^{p_1}+B^{q_1})\cdots(A^{p_n}+B^{q_n})\|$, where $B^p$ on the left and terminal subscript $n$ on the right are evident typographical slips for $B^q$ and $m$; indeed for $1 \times 1$ scalars $A = 0, B = 2$ with $p > q$, $2^p \le 2^q$ is trivially false. The publisher PDF for the version of record returned HTTP 403 and the HAL record `hal-00477638v1` provides metadata only. All analysis below treats the intended multi-factor inequality (Q3-$m$) as well as its equal-exponent case $p_i = q_i$.)*

For $m = 2$, Koenraad M. R. Audenaert (*A norm inequality for pairs of commuting positive semidefinite matrices*, *Electronic Journal of Linear Algebra* **30** (2015), 80–84; `doi:10.13001/1081-3810.2829`; `arXiv:1411.6234`, published **Theorem 3.1** and **Eqs. (3.1)–(3.3)**, where Eq. (3.1) includes an intermediate bound whose outer inequality corresponds to `arXiv:1411.6234` Theorem 1 and Eq. (7), and Eqs. (3.2)–(3.3) correspond to arXiv Eqs. (8)–(9)) resolved (Q3-2) affirmatively by establishing a far more general two-factor theorem without any monotonicity assumption (with the explicit sandwich inequality (Q3-sand) proved by Hayajneh, Hayajneh, and Kittaneh, *Math. Inequal. Appl.* **20**(1) (2017), 225–232, **Eq. (15) and Corollary 1**):

> **Audenaert (2015), published Theorem 3.1 & Eqs. (3.1)–(3.3) (`arXiv:1411.6234`, Theorem 1 & outer Eq. (7), Eqs. (8)–(9)).** For $k = 1, \dots, K$, let $A_k, B_k \in M_d(\mathbb{C})_+$ be positive semidefinite matrices such that $A_k B_k = B_k A_k$ for each $k$. Then for every unitarily invariant norm $\|\cdot\|$,
> $$\left\|\sum_{k=1}^K A_k B_k\right\| \le \left\|\left(\sum_{k=1}^K A_k\right)\left(\sum_{k=1}^K B_k\right)\right\|. \tag{A-2}$$
> In particular, for any $K$ positive semidefinite matrices $M_1, \dots, M_K \in M_d(\mathbb{C})_+$, any two non-negative functions $f, g : [0, \infty) \to [0, \infty)$ (not necessarily monotone), and every unitarily invariant norm,
> $$\left\|\sum_{k=1}^K f(M_k) g(M_k)\right\| \le \left\|\left(\sum_{k=1}^K f(M_k)\right)\left(\sum_{k=1}^K g(M_k)\right)\right\|. \tag{A-2f}$$

Alternative proofs and $m = 2$ refinements (sandwich, log-majorization variants, and Hilbert–Schmidt bounds) were subsequently given by Lin (2016), Hayajneh–Hayajneh–Kittaneh (2017), Zhao–Jiang (2019), and Hayajneh–Kittaneh (2025), while Bourin's companion crossed-Heinz question (Question 4 of Bourin 2009) was recently addressed by Kittaneh–Ricard (2025), T. Zhang (2026), Sababheh–Bourin (2026), and Tian–Xu (Nov 2026). However, the **multi-factor regime $m \ge 3$** of Bourin's Question 3 and Audenaert's commuting-family inequality,
$$L := \sum_{k=1}^K \prod_{i=1}^m A_{k,i} \qquad \text{vs.} \qquad R := \prod_{i=1}^m \left(\sum_{k=1}^K A_{k,i}\right) \qquad (A_{k,i} \in M_d(\mathbb{C})_+,\; A_{k,i} A_{k,j} = A_{k,j} A_{k,i}), \tag{A-$m$}$$
remained open.

---

## 2. Main Results and Phase Diagram

We establish sharp structural results for the multi-factor Bourin–Audenaert problem: (i) an affirmative resolution of multi-factor Bourin Question 3 in $d = 2$ for all $m \ge 1$ and every unitarily invariant norm (Theorem 1), (ii) a universal $(m, K) = (3, 2)$ trace-norm bound in all $d \ge 1$ (Theorem 2), (iii) explicit rational $d = 3$ witnesses for the known $m = 4$ negative-trace obstruction of Johnson and Hillar (*SIAM J. Matrix Anal. Appl.* **23**(4):916–928, 2002, Theorem 1.10) showing entrywise/term-by-term positivity cannot extend to $d \ge 3, m \ge 4$ (Theorem 3), (iv) complete sharp Schatten-$p$, norm-collapse, and non-vanishing classifications for general commuting $m$-tuples (Theorems 4–6), and (v) strict PD / positive-polynomial / all-$m \ge 3$ signed-integer-power counterexamples (Theorem 7), while leaving the non-negative-power problem (Q3-$m$) in $d \ge 3$ ($m \ge 3$ beyond $m = 3$ trace norm) open.

### Summary Phase Diagram ($d \ge 2$, commuting PSD $m$-tuples $\{A_{k,i}\}_{i=1}^m$ for $k = 1, \dots, K$)

| Regime | $(m, K)$ | Property / Norm | Status | Result |
| :--- | :---: | :--- | :--- | :--- |
| General commuting / arbitrary $f_i \ge 0$ | $m = 2$, any $K \ge 1$ | All u.i. norms | **TRUE** (all $d$) | Audenaert (2015, Thm. 3.1) |
| General commuting / arbitrary $f_i \ge 0$ | $m = 3$, $K = 2$ | Trace norm $\|\cdot\|_1$ | **TRUE** (all $d \ge 1$) | **Theorem 2** |
| General commuting / arbitrary $f_i \ge 0$ | $m = 3$, $K = 2$ | Schatten $p$-norm, **every** $p \in (1, \infty]$ | **FALSE** ($d \ge 2$) | **Theorem 4** |
| General commuting / arbitrary $f_i \ge 0$ | $m = 3$, $K \ge 3$ | **Every** u.i. norm (incl. $\|\cdot\|_1$) | **FALSE**, ratio $\to \infty$ | **Theorem 5(a)** |
| General commuting / arbitrary $f_i \ge 0$ | $m = 4$, $K = 2$ | **Every** u.i. norm (incl. $\|\cdot\|_1$) | **FALSE**, ratio $\to \infty$ | **Theorem 5(b)** |
| General commuting / arbitrary $f_i \ge 0$ | $m \le 3$ any $K$, or $(4, 2)$ | Non-vanishing ($L \neq 0 \implies R \neq 0$) | **TRUE** (all $d \ge 1$) | **Theorem 6(a)** |
| General commuting / arbitrary $f_i \ge 0$ | $m \ge 4, K \ge 3$ or $m \ge 5, K \ge 2$ | Non-vanishing ($L \neq 0 \implies R \neq 0$) | **FALSE** ($R = 0, L \neq 0$) | **Theorem 6(b)** |
| Signed powers $A^{p_i} + B^{q_i}$ ($p_i, q_i \in \mathbb{Z}$) | $m \ge 3$, $K = 2$ | Op/Frob ($m=3$); **all** u.i. norms ($m \ge 4$) | **FALSE** ($d \ge 2$) | **Theorem 7(b)** |
| **Co-monotone / Bourin Q3 ($p_i, q_i \ge 0$)** | **any $m \ge 1$, $K = 2$** | **All u.i. norms on $M_2(\mathbb{C})$** | **TRUE** ($d = 2$) | **Theorem 1** |
| **Bourin Q3 ($p_i, q_i \ge 0$)** | **$m = 3$, $K = 2$** | **Trace norm $\|\cdot\|_1$** | **TRUE** (all $d \ge 1$) | **Theorem 2** |
| **Bourin Q3 ($p_i, q_i \ge 0$)** | $m = 4$, $K = 2$, $d \ge 3$ | Term-by-term trace / entrywise positivity | **FAILS** (Johnson–Hillar 2002 Thm. 1.10; rational witnesses) | **Theorem 3** |

Throughout, $M_d(\mathbb{C})_+$ denotes the cone of $d \times d$ Hermitian positive semidefinite matrices, $M_d(\mathbb{C})_{++}$ the cone of strictly positive definite matrices, $\sigma_1(X) \ge \dots \ge \sigma_d(X) \ge 0$ the singular values of $X \in M_d(\mathbb{C})$, $\|X\|_p = \left(\sum_{j=1}^d \sigma_j(X)^p\right)^{1/p}$ the Schatten $p$-norm ($p \in [1, \infty)$), and $\|X\|_\infty = \sigma_1(X)$ the operator norm. For real matrices $U, W \in M_d(\mathbb{R})$, $U \le_{\mathrm{ew}} W$ means entrywise inequality $U_{ij} \le W_{ij}$ for all $i, j$.

---

## 3. Positive Theorems for Co-Monotone Families and Bourin Question 3

### Theorem 1 (Complete Resolution of Multi-Factor Bourin Question 3 in Dimension $d = 2$)

Let $A, B \in M_2(\mathbb{C})_+$ and let $m \ge 1$. Suppose $f_1, \dots, f_m : [0, \infty) \to [0, \infty)$ are all non-decreasing (or all non-increasing), and $g_1, \dots, g_m : [0, \infty) \to [0, \infty)$ are all non-decreasing (or all non-increasing). Then for every unitarily invariant norm $\|\cdot\|$ on $M_2(\mathbb{C})$,
$$\left\|\prod_{i=1}^m f_i(A) + \prod_{i=1}^m g_i(B)\right\| \le \left\|\prod_{i=1}^m \big(f_i(A) + g_i(B)\big)\right\|. \tag{1}$$
In particular, Bourin's multi-factor Question 3 (Q3-$m$) holds in $M_2(\mathbb{C})$ for **every** $m \ge 1$, **every** $p_1, \dots, p_m \ge 0$ and $q_1, \dots, q_m \ge 0$ (as well as when all $p_i$ share one sign and all $q_i$ share one sign for $A, B \in M_2(\mathbb{C})_{++}$), and **every** unitarily invariant norm.

#### Proof

Write the spectral decompositions $A = a_1 u_1 u_1^* + a_2 u_2 u_2^*$ and $B = b_1 v_1 v_1^* + b_2 v_2 v_2^*$ with orthonormal bases $\{u_1, u_2\}$ and $\{v_1, v_2\}$ of $\mathbb{C}^2$. Ordering the eigenvalues appropriately (namely $a_1 \ge a_2$ if every $f_i$ is non-decreasing, or $a_1 \le a_2$ if every $f_i$ is non-increasing, and likewise for $b_1, b_2$ with respect to $\{g_i\}$), we have
$$f_i(a_1) \ge f_i(a_2) \ge 0 \quad \text{and} \quad g_i(b_1) \ge g_i(b_2) \ge 0 \qquad \text{for all } i = 1, \dots, m.$$

First conjugate both $A$ and $B$ by the unitary taking $\{u_1, u_2\}$ to the standard basis $\{e_1, e_2\}$, which leaves all unitarily invariant norms unchanged; thus $A = a_1 e_1 e_1^* + a_2 e_2 e_2^*$. Express the unit vector $v_1$ in the standard basis as $v_1 = (e^{i\phi_1}\cos\theta,\, e^{i\phi_2}\sin\theta)^T$ with $\theta \in [0, \pi/2]$ and $\phi_1, \phi_2 \in \mathbb{R}$, and conjugate both $A$ and $B$ by the diagonal unitary $D = \operatorname{diag}(e^{-i\phi_1}, e^{-i\phi_2})$ (this simultaneous unitary reduction of two $2 \times 2$ positive semidefinite matrices to real entrywise non-negative form is classical; cf. Johnson and Hillar, *SIAM J. Matrix Anal. Appl.* **23**(4) (2002), Fact 1.6). Since $D$ is diagonal, $D A D^* = A$, while $w_1 := D v_1 = (\cos\theta, \sin\theta)^T \in \mathbb{R}^2_{\ge 0}$. Setting $P := e_1 e_1^T$ and $Q := w_1 w_1^T$, both $P$ and $Q$ are entrywise non-negative:
$$P = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix} \ge_{\mathrm{ew}} 0, \qquad Q = \begin{pmatrix} \cos^2\theta & \cos\theta\sin\theta \\ \cos\theta\sin\theta & \sin^2\theta \end{pmatrix} \ge_{\mathrm{ew}} 0.$$

Since $e_1 e_1^* + e_2 e_2^* = I_2$ and $w_1 w_1^* + w_2 w_2^* = I_2$ (where $w_2 = D v_2$), each factor decomposes as a non-negative linear combination of $\{I_2, P\}$ or $\{I_2, Q\}$:
$$f_i(A) = f_i(a_2) I_2 + \big(f_i(a_1) - f_i(a_2)\big) P \ge_{\mathrm{ew}} 0, \qquad g_i(B) = g_i(b_2) I_2 + \big(g_i(b_1) - g_i(b_2)\big) Q \ge_{\mathrm{ew}} 0.$$
Let $U := \prod_{i=1}^m f_i(A) + \prod_{i=1}^m g_i(B)$ and $W := \prod_{i=1}^m \big(f_i(A) + g_i(B)\big)$. Expanding $W$ into $2^m$ products of $m$ matrices from $\{f_i(A), g_i(B)\}$, the two pure terms sum to $U$ and every one of the $2^m - 2$ mixed terms is a product of entrywise non-negative matrices, hence entrywise non-negative. Consequently,
$$0 \le_{\mathrm{ew}} U \le_{\mathrm{ew}} W.$$

We now verify weak majorization $\sigma(U) \prec_w \sigma(W)$ in $\mathbb{C}^2$, which consists of exactly two inequalities:

1. **Operator norm ($\sigma_1(U) \le \sigma_1(W)$):** For any $x \in \mathbb{C}^2$ with $\|x\|_2 = 1$, let $|x| = (|x_1|, |x_2|)^T \in \mathbb{R}^2_{\ge 0}$, so $\||x|\|_2 = 1$. For each $j \in \{1, 2\}$,
   $$|(U x)_j| = \left|\sum_{k=1}^2 U_{jk} x_k\right| \le \sum_{k=1}^2 U_{jk} |x_k| \le \sum_{k=1}^2 W_{jk} |x_k| = (W |x|)_j.$$
   Squaring and summing over $j = 1, 2$ gives $\|U x\|_2 \le \|W |x|\|_2 \le \|W\|_\infty$. Taking the supremum over $\|x\|_2 = 1$ yields $\sigma_1(U) \le \sigma_1(W)$.

2. **Trace norm ($\sigma_1(U) + \sigma_2(U) \le \sigma_1(W) + \sigma_2(W)$):** Because $\{f_i(A)\}_{i=1}^m$ commute and are positive semidefinite, $\prod_{i=1}^m f_i(A) \ge 0$, and similarly $\prod_{i=1}^m g_i(B) \ge 0$; thus $U \ge 0$ and $\|U\|_1 = \operatorname{Tr}(U)$. Since $W - U \ge_{\mathrm{ew}} 0$, its diagonal entries are non-negative, so $\operatorname{Tr}(U) \le \operatorname{Tr}(W)$. By Weyl's majorant inequality (or $|\operatorname{Tr}(W)| = |\operatorname{Tr}(I_2 W)| \le \|I_2\|_\infty \|W\|_1 = \|W\|_1$),
   $$\sigma_1(U) + \sigma_2(U) = \operatorname{Tr}(U) \le \operatorname{Tr}(W) \le \|W\|_1 = \sigma_1(W) + \sigma_2(W).$$

By Ky Fan's dominance theorem, $\sigma(U) \prec_w \sigma(W)$ implies $\|U\| \le \|W\|$ for every unitarily invariant norm $\|\cdot\|$ on $M_2(\mathbb{C})$. $\square$

---

### Theorem 2 (Universal Trace-Norm Inequality at $(m, K) = (3, 2)$ in All Dimensions $d \ge 1$)

Let $d \ge 1$ be arbitrary, and let $(A_1, A_2, A_3)$ and $(B_1, B_2, B_3)$ be two commuting triples in $M_d(\mathbb{C})_+$ (i.e., $A_i A_j = A_j A_i$ and $B_i B_j = B_j B_i$ for all $i, j \in \{1, 2, 3\}$). Then
$$\|A_1 A_2 A_3 + B_1 B_2 B_3\|_1 = \operatorname{Tr}(A_1 A_2 A_3 + B_1 B_2 B_3) \le \operatorname{Tr}\!\big((A_1+B_1)(A_2+B_2)(A_3+B_3)\big) \le \|(A_1+B_1)(A_2+B_2)(A_3+B_3)\|_1. \tag{2}$$
Consequently:
1. For **all** $d \ge 1$, $A, B \in M_d(\mathbb{C})_+$, and $p_1, p_2, p_3, q_1, q_2, q_3 \ge 0$ (and all $p_i, q_i \in \mathbb{R}$ when $A, B > 0$), Bourin's 3-factor Question 3 holds in the trace norm:
   $$\|A^{p_1+p_2+p_3} + B^{q_1+q_2+q_3}\|_1 \le \|(A^{p_1}+B^{q_1})(A^{p_2}+B^{q_2})(A^{p_3}+B^{q_3})\|_1.$$
2. For **every** Schatten $p$-norm ($p \in [1, \infty]$), $\|A_1 A_2 A_3 + B_1 B_2 B_3\|_p \le d^{1 - 1/p} \|(A_1+B_1)(A_2+B_2)(A_3+B_3)\|_p$ (with $1 - 1/\infty = 1$).

#### Proof

Set $L = A_1 A_2 A_3 + B_1 B_2 B_3$ and $R = (A_1+B_1)(A_2+B_2)(A_3+B_3)$. Since $(A_1, A_2, A_3)$ commute and are positive semidefinite, $A_1 A_2 A_3 \ge 0$, and likewise $B_1 B_2 B_3 \ge 0$; hence $L \ge 0$ and $\|L\|_1 = \operatorname{Tr}(L)$. Expanding $R$ yields eight terms: $A_1 A_2 A_3$, $B_1 B_2 B_3$, and six mixed products:
$$R - L = A_1 A_2 B_3 + A_1 B_2 A_3 + B_1 A_2 A_3 + B_1 B_2 A_3 + B_1 A_2 B_3 + A_1 B_2 B_3.$$
By the pigeonhole principle, each of the six mixed products contains exactly two factors from one commuting family and one factor from the other. Using cyclicity of the trace to place the two commuting factors adjacent:
$$\operatorname{Tr}(A_1 A_2 B_3) = \operatorname{Tr}((A_1 A_2) B_3) \ge 0, \qquad \operatorname{Tr}(A_1 B_2 A_3) = \operatorname{Tr}((A_3 A_1) B_2) \ge 0, \qquad \operatorname{Tr}(B_1 A_2 A_3) = \operatorname{Tr}(B_1 (A_2 A_3)) \ge 0,$$
and symmetrically for the three terms with two $B$-factors, because the product of two commuting PSD matrices is PSD and $\operatorname{Tr}(X Y) = \operatorname{Tr}(X^{1/2} Y X^{1/2}) \ge 0$ for all $X, Y \in M_d(\mathbb{C})_+$. Hence $\operatorname{Tr}(R - L) \ge 0$, so
$$\|L\|_1 = \operatorname{Tr}(L) \le \operatorname{Tr}(R) = |\operatorname{Tr}(R)| \le \|R\|_1.$$
For item (2), Hölder's inequality on singular values gives $\|L\|_p \le \|L\|_1 \le \|R\|_1 \le d^{1 - 1/p} \|R\|_p$ for all $p \in [1, \infty]$. $\square$

---

### Theorem 3 (Explicit Rational Witnesses for the $d \ge 3$, $m = 4$ Geometric Obstruction)

By Johnson and Hillar (*SIAM J. Matrix Anal. Appl.* **23**(4) (2002), Theorem 1.10, using cyclicity of trace on words of the form $A^p B^q A^r B^s$ and spectral expansion into nested projections), qualitative term-by-term trace positivity fails in dimension $d = 3$ for four-factor alternating positive-power words such as $A^8 B^8 A B$. We record explicit small rational certificates in $M_3(\mathbb{Q})_+$ demonstrating that both proof mechanisms behind Theorems 1 and 2 fail in dimension $d \ge 3$ at $m = 4$:
1. There exist nested orthogonal projections $P_1 \le P_2$ and $Q_1 \le Q_2$ in $M_3(\mathbb{Q})_+$ such that
   $$\operatorname{Tr}(P_1 Q_1 P_2 Q_2) = -\frac{31}{1782} < 0.$$
2. There exist rational symmetric positive semidefinite matrices $A, B \in M_3(\mathbb{Q})_+$ (and, by adding $\varepsilon I_3$ with $\varepsilon = 1/1000$, strictly positive definite matrices $A_\varepsilon, B_\varepsilon \in M_3(\mathbb{Q})_{++}$) such that
   $$\operatorname{Tr}(A^8 B^8 A B) = -\frac{1706839}{2141061120} < 0 \qquad \text{and} \qquad \operatorname{Tr}(A_\varepsilon^8 B_\varepsilon^8 A_\varepsilon B_\varepsilon) < 0.$$
3. Consequently, no unitary $U \in U(3)$ can simultaneously render $\{U^* A U, U^* A^8 U, U^* B U, U^* B^8 U\}$ entrywise non-negative, and term-by-term trace positivity of the $2^4 = 16$-term expansion of $(A^{p_1}+B^{q_1})(A^{p_2}+B^{q_2})(A^{p_3}+B^{q_3})(A^{p_4}+B^{q_4})$ fails for positive integer exponents $(p_1, q_2, p_3, q_4) = (8, 8, 1, 1)$ in dimension $d \ge 3$.

#### Proof

Set $P_1 = e_1 e_1^T$, $P_2 = e_1 e_1^T + e_2 e_2^T$, and let $v_1 = (1, 7, 7)^T$, $v_2 = (7, -6, 5)^T \in \mathbb{Z}^3$. Then $v_1^T v_2 = 7 - 42 + 35 = 0$, $\|v_1\|_2^2 = 99$, and $\|v_2\|_2^2 = 110$. Define the rational orthogonal projections
$$Q_1 = \frac{1}{99} v_1 v_1^T, \qquad Q_\perp = \frac{1}{110} v_2 v_2^T, \qquad Q_2 = Q_1 + Q_\perp.$$
Clearly $P_1^2 = P_1 \le P_2 = P_2^2$ and $Q_1^2 = Q_1 \le Q_2 = Q_2^2$. Writing $\hat{v}_1 = v_1/\sqrt{99} = (a, b, c)^T$ and $\hat{v}_2 = v_2/\sqrt{110} = (x, y, z)^T$, we have $ax + by = -cz$ by orthogonality, so
$$\operatorname{Tr}(P_1 Q_1 P_2 Q_2) = e_1^T Q_1 P_2 Q_2 e_1 = a\big(a(a^2+b^2) + x(ax+by)\big) = a\big(a(a^2+b^2) - cxz\big) = \frac{1}{99}\left(\frac{50}{99} - \frac{245}{110}\right) = \frac{100 - 441}{198 \cdot 99} = -\frac{31}{1782} < 0.$$

Now define $A = P_1 + \frac{1}{2}(P_2 - P_1) = \operatorname{diag}(1, \frac{1}{2}, 0)$ and $B = Q_1 + \frac{1}{2} Q_\perp \in M_3(\mathbb{Q})_+$. Notice $A = \frac{1}{2} P_1 + \frac{1}{2} P_2$ and $B = \frac{1}{2} Q_1 + \frac{1}{2} Q_2$, while for any integer $k \ge 1$, $A^k = P_1 + 2^{-k}(P_2 - P_1) \to P_1$ and $B^k = Q_1 + 2^{-k} Q_\perp \to Q_1$ as $k \to \infty$. Therefore,
$$\lim_{k \to \infty} \operatorname{Tr}(A^k B^k A B) = \frac{1}{4}\Big(\operatorname{Tr}(P_1 Q_1 P_1 Q_1) + \operatorname{Tr}(P_1 Q_1 P_1 Q_2) + \operatorname{Tr}(P_1 Q_1 P_2 Q_1) + \operatorname{Tr}(P_1 Q_1 P_2 Q_2)\Big).$$
Here $\operatorname{Tr}(P_1 Q_1 P_1 Q_1) = a^4 = \frac{1}{9801}$, $\operatorname{Tr}(P_1 Q_1 P_1 Q_2) = a^2(a^2+x^2) = \frac{1}{99}(\frac{1}{99}+\frac{49}{110}) = \frac{451}{98010}$, $\operatorname{Tr}(P_1 Q_1 P_2 Q_1) = a^2(a^2+b^2) = \frac{50}{9801}$, and $\operatorname{Tr}(P_1 Q_1 P_2 Q_2) = -\frac{31}{1782} = -\frac{1705}{98010}$. The sum is $\frac{10 + 451 + 500 - 1705}{98010} = -\frac{744}{98010} = -\frac{124}{16335} < 0$, giving limit $-\frac{31}{16335} < 0$. Evaluating explicitly at $k = 8$ yields exact rational trace $-\frac{1706839}{2141061120} < 0$ (certified in `verify.py`, along with $A_\varepsilon = A + \frac{1}{1000} I_3, B_\varepsilon = B + \frac{1}{1000} I_3 \succ 0$). Finally, if any unitary $U$ made $U^* A^8 U, U^* B^8 U, U^* A U, U^* B U$ entrywise non-negative, their product would be entrywise non-negative and hence have non-negative trace, contradicting $\operatorname{Tr}(A^8 B^8 A B) < 0$. $\square$

---

## 4. Sharp Refutations of the Multi-Factor Audenaert Framework ($m \ge 3$)

We now prove that Audenaert's $m = 2$ theorem (A-2) and its function corollary (A-2f) fail completely for every $m \ge 3$, with an exact hierarchy of thresholds in $(m, K, p)$.

### Theorem 4 (Sharp Schatten-$p$ Threshold at $p = 1$ for $(m, K) = (3, 2)$)

While the trace norm ($p = 1$) holds universally at $(m, K) = (3, 2)$ by Theorem 2, the inequality
$$\|A_1 A_2 A_3 + B_1 B_2 B_3\|_p \le \|(A_1+B_1)(A_2+B_2)(A_3+B_3)\|_p$$
**fails for every $p \in (1, \infty]$** in every dimension $d \ge 2$. Moreover, at $d = 2$:
1. For the Hilbert–Schmidt norm ($p = 2$), $\sup \|L\|_2 / \|R\|_2 \ge \frac{2}{\sqrt{3}} \approx 1.1547$.
2. For the operator norm ($p = \infty$), $\sup \|L\|_\infty / \|R\|_\infty \ge \sqrt{2} \approx 1.4142$.

#### Proof

It suffices to construct the family in $M_2(\mathbb{Q})_+$ (embed into $M_d(\mathbb{Q})_+$ by zero-padding). Set
$$P_1 = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}, \quad P_2 = \begin{pmatrix} 0 & 0 \\ 0 & 1 \end{pmatrix}, \quad Q_1 = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad Q_2 = \frac{1}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}.$$
Note that $P_1 P_2 = 0$, $Q_1 Q_2 = 0$, and all four matrices are orthogonal projections in $M_2(\mathbb{Q})_+$. For arbitrary parameters $a > 0$ and $\tau > 0$, set $c := 1 + \frac{\tau + 2a}{a^2} > 1$, and define two commuting triples in $M_2(\mathbb{Q})_+$:
$$A_1 = a P_2,\quad A_2 = 0,\quad A_3 = a P_1; \qquad B_1 = Q_2,\quad B_2 = c Q_1 + Q_2,\quad B_3 = Q_2.$$
Because $P_1, P_2$ commute and $Q_1, Q_2$ commute, both triples commute pairwise. Clearly
$$L = A_1 A_2 A_3 + B_1 B_2 B_3 = 0 + Q_2(c Q_1 + Q_2)Q_2 = Q_2,$$
whose singular values are $(1, 0)$, so $\|L\|_p = 1$ for every $p \in [1, \infty]$.

On the right-hand side, set $X_i = A_i + B_i$. Using $Q_1 Q_2 = Q_2 Q_1 = 0$, $P_2 Q_1 P_1 = \frac{1}{2}\begin{pmatrix} 0 & 0 \\ 1 & 0 \end{pmatrix}$, and $P_2 Q_2 P_1 = \frac{1}{2}\begin{pmatrix} 0 & 0 \\ -1 & 0 \end{pmatrix}$, direct matrix multiplication yields
$$R(a, \tau) := (a P_2 + Q_2)(c Q_1 + Q_2)(a P_1 + Q_2) = \frac{1}{2}\begin{pmatrix} 1 + a & -1 \\ -1 - 2a + a^2(c - 1) & 1 + a \end{pmatrix} = \frac{1}{2}\begin{pmatrix} 1 + a & -1 \\ \tau - 1 & 1 + a \end{pmatrix}. \tag{3}$$
Its Frobenius norm squared and determinant are exact rational functions of $(a, \tau)$:
$$\|R(a, \tau)\|_2^2 = \frac{2(1+a)^2 + 1 + (\tau-1)^2}{4} = 1 - \frac{\tau(2-\tau)}{4} + a + \frac{a^2}{2}, \qquad \det R(a, \tau) = \frac{(1+a)^2 + (\tau - 1)}{4} = \frac{\tau + 2a + a^2}{4} > 0.$$
Let $a \to 0^+$ for fixed $\tau > 0$; then $R(a, \tau) \to M(\tau) := \frac{1}{2}\begin{pmatrix} 1 & -1 \\ \tau - 1 & 1 \end{pmatrix}$, whose singular values $\sigma_1(\tau) \ge \sigma_2(\tau) > 0$ satisfy
$$\sigma_1(\tau)^2 + \sigma_2(\tau)^2 = 1 - \frac{\tau(2-\tau)}{4}, \qquad \sigma_1(\tau)\sigma_2(\tau) = \frac{\tau}{4}. \tag{4}$$
(Observe that $(\sigma_1 + \sigma_2)^2 = 1 + \frac{\tau^2}{4} > 1$, consistent with Theorem 2.)

- **Hilbert–Schmidt norm ($p = 2$):** At $\tau = 1$, $\|M(1)\|_2^2 = \frac{3}{4}$, so $\lim_{a \to 0^+} \|L\|_2 / \|R(a, 1)\|_2 = \frac{2}{\sqrt{3}}$. Concrete rational witness: $a = \frac{1}{8}, \tau = 1$ ($c = 81$) gives $\|R\|_2^2 = \frac{3}{4} + \frac{1}{8} + \frac{1}{128} = \frac{113}{128} < 1 = \|L\|_2^2$.
- **Operator norm ($p = \infty$):** At $\tau = 2$, $R(a, 2) = \frac{1}{2}\begin{pmatrix} 1+a & -1 \\ 1 & 1+a \end{pmatrix}$ is a scalar multiple of an orthogonal matrix, so $\sigma_1(R(a,2)) = \sigma_2(R(a,2)) = \frac{1}{2}\sqrt{(1+a)^2 + 1} \to \frac{1}{\sqrt{2}}$ as $a \to 0^+$, giving ratio $\to \sqrt{2}$. Concrete rational witness: $a = \frac{1}{2}, \tau = 2$ ($c = 13$) gives $\|R\|_\infty^2 = \frac{13}{16} < 1 = \|L\|_\infty^2$.
- **Every $p \in (1, \infty)$:** From (4), as $\tau \to 0^+$,
  $$\sigma_1(\tau) + \sigma_2(\tau) = \sqrt{1 + \frac{\tau^2}{4}} = 1 + \frac{\tau^2}{8} + O(\tau^4), \qquad \sigma_1(\tau)\sigma_2(\tau) = \frac{\tau}{4}.$$
  Solving the quadratic $z^2 - (\sigma_1+\sigma_2)z + \sigma_1\sigma_2 = 0$ yields $\sigma_2(\tau) = \frac{\tau}{4} + O(\tau^2)$ and $\sigma_1(\tau) = 1 - \frac{\tau}{4} + O(\tau^2)$. Hence for any fixed $p > 1$,
  $$\|M(\tau)\|_p^p = \sigma_1(\tau)^p + \sigma_2(\tau)^p = 1 - \frac{p}{4}\tau + \left(\frac{\tau}{4}\right)^p + O(\tau^2).$$
  Because $p > 1$, $(\tau/4)^p = o(\tau)$ as $\tau \to 0^+$, so there exists $\tau_0(p) > 0$ with $\|M(\tau_0)\|_p < 1$. By continuity of singular values in $a$, choosing $a > 0$ sufficiently small yields $\|R(a, \tau_0)\|_p < 1 = \|L\|_p$. $\square$

---

### Theorem 5 (Simultaneous Unbounded Collapse of Every Unitarily Invariant Norm at $(m, K) = (3, 3)$ and $(m, K) = (4, 2)$)

For every dimension $d \ge 2$ and every $(m, K)$ with either ($m \ge 3$ and $K \ge 3$) or ($m \ge 4$ and $K \ge 2$), there exists **no** finite constant $C > 0$ such that $\|L\| \le C \|R\|$ holds for any unitarily invariant norm $\|\cdot\|$ (including the trace norm $\|\cdot\|_1$). In fact, explicit rational families in $M_2(\mathbb{Q})_+$ achieve $\inf \|R\|_1 / \|L\|_1 = 0$ with $L$ of rank $1$, forcing $\|L\| / \|R\| \to +\infty$ simultaneously for **every** unitarily invariant norm.

#### Proof

It suffices to prove the two minimal pairs $(m, K) = (3, 3)$ and $(m, K) = (4, 2)$ in $d = 2$:
- for $(3, 3)$ with $m > 3$, append factors $(e_1 e_1^T, 0, 0)$ (preserving $L = e_1 e_1^T$ and replacing $R(\varepsilon)$ by $R(\varepsilon) e_1 e_1^T$, whose trace norm satisfies $\|R(\varepsilon) e_1 e_1^T\|_1 \le \|R(\varepsilon)\|_1 \to 0$);
- for $(4, 2)$ with $m > 4$, append factors $(0, Q_2)$ (i.e., $0$ to family $A$ and $Q_2$ to family $B$, which preserves $L = Q_2$ and leaves $R = \gamma e_1 v_2^T$ unchanged since $R Q_2 = R$);
- larger $K$ follows by adding identically zero families, and larger $d$ by zero-padding.

**Part (a): $(m, K) = (3, 3)$.** For any rational $\varepsilon > 0$, define $v_\pm := (1, \pm\varepsilon)^T \in \mathbb{Q}^2$ and three commuting triples in $M_2(\mathbb{Q})_+$:
- Family 1 (all diagonal): $A_{1,1} = e_1 e_1^T$, $A_{1,2} = \operatorname{diag}(1, 4/\varepsilon^2)$, $A_{1,3} = e_1 e_1^T$.
- Family 2 (one nonzero factor): $A_{2,1} = v_+ v_+^T$, $A_{2,2} = 0$, $A_{2,3} = 0$.
- Family 3 (one nonzero factor): $A_{3,1} = 0$, $A_{3,2} = 0$, $A_{3,3} = v_- v_-^T$.

Each family commutes pairwise, and $L = e_1 e_1^T + 0 + 0 = e_1 e_1^T$ is a rank-1 orthogonal projection. The three sums are
$$X_1 = \begin{pmatrix} 2 & \varepsilon \\ \varepsilon & \varepsilon^2 \end{pmatrix}, \qquad X_2 = \begin{pmatrix} 1 & 0 \\ 0 & 4/\varepsilon^2 \end{pmatrix}, \qquad X_3 = \begin{pmatrix} 2 & -\varepsilon \\ -\varepsilon & \varepsilon^2 \end{pmatrix}.$$
Multiplying directly yields
$$X_1 X_2 = \begin{pmatrix} 2 & 4/\varepsilon \\ \varepsilon & 4 \end{pmatrix}, \qquad R(\varepsilon) := X_1 X_2 X_3 = \begin{pmatrix} 0 & 2\varepsilon \\ -2\varepsilon & 3\varepsilon^2 \end{pmatrix}. \tag{5}$$
Here $\|R(\varepsilon)\|_2^2 = 8\varepsilon^2 + 9\varepsilon^4$ and $\det R(\varepsilon) = 4\varepsilon^2$, so
$$\|R(\varepsilon)\|_1 = \sqrt{\|R(\varepsilon)\|_2^2 + 2|\det R(\varepsilon)|} = \varepsilon\sqrt{16 + 9\varepsilon^2} \xrightarrow{\varepsilon \to 0^+} 0.$$
Since $\|L\| = \|e_1 e_1^T\| > 0$ for every unitarily invariant norm $\|\cdot\|$ and $\|R(\varepsilon)\| \le \|R(\varepsilon)\|_1 \|e_1 e_1^T\|$ (because $\sigma(R) \prec_w (\|R\|_1, 0)$), we obtain
$$\frac{\|L\|}{\|R(\varepsilon)\|} \ge \frac{1}{\varepsilon\sqrt{16 + 9\varepsilon^2}} \xrightarrow{\varepsilon \to 0^+} +\infty$$
simultaneously for every unitarily invariant norm $\|\cdot\|$.

**Part (b): $(m, K) = (4, 2)$.** Let $t \in (0, 1) \cap \mathbb{Q}$ and set the rational Pythagorean pair
$$r = \frac{1 - t^2}{1 + t^2}, \qquad s = \frac{2t}{1 + t^2}, \qquad r^2 + s^2 = 1.$$
Define orthonormal vectors $v_1 = (r, s)^T$, $v_2 = (s, -r)^T \in \mathbb{Q}^2$ and orthogonal projections $Q_1 = v_1 v_1^T$, $Q_2 = v_2 v_2^T$, $P_1 = e_1 e_1^T$, $P_2 = e_2 e_2^T$. For any rational $a > 0$, set
$$c := \frac{(1 + a)(1 + a s^2)}{a^2 s^2} > 0,$$
and define two commuting 4-tuples in $M_2(\mathbb{Q})_+$:
$$A_1 = a P_2,\quad A_2 = 0,\quad A_3 = a P_1,\quad A_4 = 0; \qquad B_1 = Q_2,\quad B_2 = c Q_1 + Q_2,\quad B_3 = Q_2,\quad B_4 = Q_2.$$
Clearly $L = A_1 A_2 A_3 A_4 + B_1 B_2 B_3 B_4 = Q_2$ (rank-1 projection). To compute $R = X_1 X_2 X_3 Q_2$ (where $X_i = A_i + B_i$), evaluate $X_1 X_2 X_3 v_2$:
1. $X_3 v_2 = (a P_1 + Q_2) v_2 = a s e_1 + v_2$. Since $v_1^T e_1 = r$ and $v_2^T e_1 = s$, we have $Q_1(X_3 v_2) = (a r s) v_1$ and $Q_2(X_3 v_2) = (1 + a s^2) v_2$.
2. Hence $X_2 X_3 v_2 = (c a r s) v_1 + (1 + a s^2) v_2$.
3. Applying $X_1 = a P_2 + Q_2$: since $Q_2 v_1 = 0$, $Q_2 v_2 = v_2 = (s, -r)^T$, and the second coordinate of $X_2 X_3 v_2$ is $c a r s^2 - (1 + a s^2) r$, we obtain
   $$X_1 X_2 X_3 v_2 = \begin{pmatrix} (1 + a s^2) s \\ -(1 + a s^2) r + a\big(c a r s^2 - (1 + a s^2) r\big) \end{pmatrix} = \begin{pmatrix} (1 + a s^2) s \\ r\big(a^2 c s^2 - (1+a)(1+a s^2)\big) \end{pmatrix} = (1 + a s^2) s \, e_1$$
   by our choice of $c$. Therefore,
   $$R = X_1 X_2 X_3 Q_2 = (X_1 X_2 X_3 v_2) v_2^T = \gamma\, e_1 v_2^T, \qquad \gamma := (1 + a s^2) s. \tag{6}$$
Both $L = Q_2$ and $R = \gamma e_1 v_2^T$ are rank-1 matrices with sole nonzero singular values $1$ and $\gamma$, respectively. Hence for **every** unitarily invariant norm $\|\cdot\|$ on $M_2(\mathbb{C})$,
$$\frac{\|L\|}{\|R\|} = \frac{1}{\gamma} = \frac{1}{(1 + a s^2) s} \xrightarrow{t \to 0^+,\, a \to 0^+} +\infty.$$
(For example, $t = \frac{1}{5}, a = \frac{1}{4}, c = \frac{701}{5}$ gives exact ratio $\frac{8788}{3505} > 2.507$; $t = \frac{1}{10}, a = \frac{1}{10}, c = \frac{112651}{40}$ gives exact ratio $\frac{1030301}{204820} > 5.030$.) $\square$

---

### Theorem 6 (Complete $(m, K)$ Non-Vanishing Dichotomy and Zero-Product Catastrophe)

Let $d \ge 2$ and $m, K \ge 2$. Consider the qualitative non-vanishing property:
$$(\star_{m,K}) \qquad \text{For all commuting } m\text{-tuples } \{A_{k,i}\}_{i=1}^m \subset M_d(\mathbb{C})_+ \text{ ($k=1,\dots,K$)}, \quad L \neq 0 \implies R \neq 0.$$
Then $(\star_{m,K})$ holds **if and only if** either $m \le 3$ (for any $K \ge 2$) or $(m, K) = (4, 2)$. Explicitly:
- **(a) Universal non-vanishing:** $(\star_{m,K})$ holds for all $d \ge 1$ whenever $m \in \{2, 3\}$ (any $K \ge 1$) or $(m, K) = (4, 2)$.
- **(b) Exact zero-product collapse:** Whenever ($m \ge 4$ and $K \ge 3$) or ($m \ge 5$ and $K \ge 2$), there exist commuting $m$-tuples in $M_2(\mathbb{Q})_+$ (hence in $M_d(\mathbb{Q})_+$ for all $d \ge 2$) such that $L \neq 0$ (a rank-1 orthogonal projection) while $R = \mathbf{0}$ identically.

#### Proof

**Part (a).** Suppose $L = \sum_{k=1}^K \prod_{i=1}^m A_{k,i} \neq 0$. Because each $\prod_{i=1}^m A_{k,i} \ge 0$, some index $k_0$ satisfies $\prod_{i=1}^m A_{k_0, i} \neq 0$. Since $\{A_{k_0, i}\}_{i=1}^m$ commute and are Hermitian PSD, they share an orthonormal eigenbasis, so there exists a unit vector $v \in \mathbb{C}^d$ and scalars $\lambda_1, \dots, \lambda_m > 0$ such that $A_{k_0, i} v = \lambda_i v$ for all $i = 1, \dots, m$. Set $X_i = \sum_{k=1}^K A_{k,i} \ge A_{k_0, i} \ge 0$. Notice that for every $i$, $\ker(X_i) \subseteq \ker(A_{k_0, i}) \perp v$, so $v \in \ker(X_i)^\perp = \operatorname{ran}(X_i)$. In particular, there exist $u_1, u_m \in \mathbb{C}^d$ with $X_1 u_1 = v$ and $X_m u_m = v$.

- **Case $m = 2$ (any $K$):** $\langle u_1, X_1 X_2 u_2 \rangle = \langle X_1 u_1, X_2 u_2 \rangle = \langle v, v \rangle = 1 > 0$, so $R = X_1 X_2 \neq 0$.
- **Case $m = 3$ (any $K$):** $\langle u_1, X_1 X_2 X_3 u_3 \rangle = \langle v, X_2 v \rangle \ge \langle v, A_{k_0, 2} v \rangle = \lambda_2 > 0$, so $R = X_1 X_2 X_3 \neq 0$.
- **Case $(m, K) = (4, 2)$:** Without loss of generality $k_0 = 2$, so $B_i v = \lambda_i v$ ($\lambda_i > 0$) and $X_i = A_i + B_i$ with $A_1, A_2, A_3, A_4 \in M_d(\mathbb{C})_+$ pairwise commuting. Then
  $$\langle u_1, X_1 X_2 X_3 X_4 u_4 \rangle = \langle v, X_2 X_3 v \rangle = \langle (A_2 + B_2) v,\, (A_3 + B_3) v \rangle = \lambda_2 \lambda_3 + \lambda_2 \langle v, A_3 v \rangle + \lambda_3 \langle A_2 v, v \rangle + \langle v, A_2 A_3 v \rangle.$$
  Because $A_2, A_3 \ge 0$ commute, $A_2 A_3 \ge 0$, so every term on the right is non-negative and the first term is $\lambda_2 \lambda_3 > 0$. Thus $\langle u_1, R u_4 \rangle \ge \lambda_2 \lambda_3 > 0$, proving $R \neq 0$.

**Part (b).**
- **Case $(m, K) = (4, 3)$:** In $M_2(\mathbb{Z})_+$, let $E = e_1 e_1^T$, $w_+ = (1, 2)^T$, $w_- = (1, -2)^T$, and define three commuting 4-tuples:
  - Family 1: $(E, E, E, E)$ (product $= E \neq 0$).
  - Family 2: $(0, w_+ w_+^T, 0, 0)$ (product $= 0$).
  - Family 3: $(0, 0, w_- w_-^T, 0)$ (product $= 0$).
  Then $L = E = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix} \neq 0$, while
  $$X_1 = E, \qquad X_2 = \begin{pmatrix} 2 & 2 \\ 2 & 4 \end{pmatrix}, \qquad X_3 = \begin{pmatrix} 2 & -2 \\ -2 & 4 \end{pmatrix}, \qquad X_4 = E.$$
  Since $(X_2 X_3)_{1,1} = 2\cdot 2 + 2\cdot(-2) = 0$, we have $R = E X_2 X_3 E = \mathbf{0}$.
- **Case $(m, K) = (5, 2)$:** Using $P_1, P_2, Q_1, Q_2 \in M_2(\mathbb{Q})_+$ from Theorem 4, define two commuting 5-tuples:
  $$A_1 = 0,\; A_2 = P_2,\; A_3 = 0,\; A_4 = P_1,\; A_5 = 0; \qquad B_1 = Q_2,\; B_2 = Q_2,\; B_3 = 9 Q_1 + Q_2,\; B_4 = Q_2,\; B_5 = Q_2.$$
  Then $L = Q_2 \neq 0$. By (3) with $a = 1, c = 9$ (so $\tau = 6$), $X_2 X_3 X_4 = \frac{1}{2}\begin{pmatrix} 2 & -1 \\ 5 & 2 \end{pmatrix}$. For $v_2 = \frac{1}{\sqrt{2}}(1, -1)^T$, $(X_2 X_3 X_4) v_2 = \frac{1}{2\sqrt{2}}\begin{pmatrix} 3 \\ 3 \end{pmatrix} = \frac{3}{2} v_1 \perp v_2$, whence $Q_2 (X_2 X_3 X_4) Q_2 = \mathbf{0}$, i.e., $R = X_1 X_2 X_3 X_4 X_5 = \mathbf{0}$.

Appending factors $(E, 0, 0)$ for $m > 4, K \ge 3$ or $(0, Q_2)$ for $m > 5, K \ge 2$ preserves $L \neq 0$ and $R = \mathbf{0}$ for all larger $(m, K)$. $\square$

---

### Theorem 7 (Strict Positive-Definite, Identical-Positive-Function, and Signed-Integer-Power Realizations)

1. **(Refutation of $m \ge 3$ Audenaert 2015 Eq. (8) for Identical Positive Polynomials and Strictly Positive Definite Matrices):** For every $m \ge 3$, there exist strictly positive definite matrices $M_1, M_2 \in M_2(\mathbb{Q})_{++}$ (and $M_1, M_2, M_3 \in M_2(\mathbb{Q})_{++}$ for $m = 3$ trace norm) and explicit polynomials $f_1, \dots, f_m \in \mathbb{Q}[x]$ satisfying $f_i(x) > 0$ on $\bigcup_k \operatorname{spec}(M_k)$ (in fact strictly positive on all of $\mathbb{R}$, by choosing positive-valued Lagrange / sum-of-squares interpolants or strictly positive perturbations) such that
   $$\left\|\sum_{k=1}^K \prod_{i=1}^m f_i(M_k)\right\| > \left\|\prod_{i=1}^m \left(\sum_{k=1}^K f_i(M_k)\right)\right\|$$
   for the operator and Frobenius norms at $(m, K) = (3, 2)$, and simultaneously for **every** unitarily invariant norm (including the trace norm, with arbitrarily large ratio) at $(m, K) = (3, 3)$, $(4, 2)$, and $(5, 2)$.

2. **(Strict Necessity of Non-Negative Exponents in Bourin 2009 Question 3 for All $m \ge 3$):** In stark contrast to $m = 2$ — where Audenaert (2015) Theorem 1 holds for all $A, B \in M_d(\mathbb{C})_{++}$ and all **signed** real exponents $p_i, q_i \in \mathbb{R}$ — the non-negativity hypothesis $p_i, q_i \ge 0$ in Bourin (2009) Question 3 is **strictly necessary** for every $m \ge 3$. Specifically, for the single pair of strictly positive definite rational matrices
   $$A = \begin{pmatrix} 64 & 0 \\ 0 & 2 \end{pmatrix} \in M_2(\mathbb{Q})_{++}, \qquad B = \frac{1}{4}\begin{pmatrix} 65 & 63 \\ 63 & 65 \end{pmatrix} = V \operatorname{diag}\!\left(32, \frac{1}{2}\right) V^T \in M_2(\mathbb{Q})_{++}$$
   (where $V = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$), the signed integer exponents below strictly violate $\|A^{\sum p_i} + B^{\sum q_i}\| \le \|\prod_{i=1}^m (A^{p_i} + B^{q_i})\|$:
   - **Witness 1 ($m = 3$, $p = (-1, -12, 1)$, $q = (-3, 1, -8)$):** fails in **both** the operator norm ($\|L_{3,1}\|_\infty / \|R_{3,1}\|_\infty \approx 1.0441 > 1$) and the Frobenius norm ($\|L_{3,1}\|_2 / \|R_{3,1}\|_2 \approx 1.0013 > 1$), while the trace norm holds in the original direction ($\|L_{3,1}\|_1 / \|R_{3,1}\|_1 \approx 0.8060 < 1$, consistent with Theorem 2).
   - **Witness 2 ($m = 3$, $p = (-1, -12, 1)$, $q = (-2, 1, -8)$):** fails strongly in the operator norm ($\|L_{3,2}\|_\infty / \|R_{3,2}\|_\infty \approx 1.1701 > 1$), while the Frobenius norm ($\|L_{3,2}\|_2 / \|R_{3,2}\|_2 \approx 0.93706 < 1$) and trace norm ($\|L_{3,2}\|_1 / \|R_{3,2}\|_1 < 1$) hold in the original direction.
   - **Witness 3 ($m = 4$, $p = (-1, -12, 1, -12)$, $q = (-2, 1, -8, -2)$):** fails simultaneously in the operator norm ($\|L_4\|_\infty / \|R_4\|_\infty \approx 1.1749 > 1$), Frobenius norm ($\|L_4\|_2 / \|R_4\|_2 \approx 1.1749 > 1$), and **trace norm** ($\|L_4\|_1 / \|R_4\|_1 \approx 1.1747 > 1$), in fact satisfying $\|L_4\|_\infty > 2048 > 1750 > \|R_4\|_1$, hence failing for **every** unitarily invariant norm simultaneously.
   - **Witness 4 ($m = 5$, $p = (-12, -1, -12, 1, -12)$, $q = (-2, -2, 1, -7, -2)$):** fails simultaneously for **every** unitarily invariant norm by a factor exceeding $2.495$ ($\|L_5\|_\infty > 4096 > \frac{3283}{2} = 1641.5 > \|R_5\|_1$, giving ratio $> \frac{8192}{3283} > 2.4952$).
   - **All $m \ge 6$ (extending Witness 3):** for any fixed integer $m \ge 6$, appending $m - 4$ extra factor pairs $(p_i, q_i) = (-N, 0)$ ($i = 5, \dots, m$) to Witness 3 yields $L_m(N) = A^{-24 - (m-4)N} + B^{-11}$ and $R_m(N) = R_4 (A^{-N} + I_2)^{m-4}$. Since both eigenvalues of $A = \operatorname{diag}(64, 2)$ exceed $1$, $A^{-N} \to 0$ as $N \to \infty$, whence $L_m(N) \to B^{-11}$ and $R_m(N) \to R_4$; because $\|B^{-11}\|_\infty = 2048 > 1750 > \|R_4\|_1$, every sufficiently large integer $N$ gives $\|L_m(N)\|_\infty > \|R_m(N)\|_1$, violating the inequality for **every** unitarily invariant norm simultaneously (certified explicitly at $m = 6, N = 12$ in `verify.py`).
   - **Extension to all dimensions $d \ge 2$:** For $m \ge 4$ (Witnesses 3, 4, and the $m \ge 6$ extension), notice $\sum_{i=1}^m \max(p_i, q_i) \le -1 < 0$, so block-padding $A_d := A \oplus t I_{d-2}$ and $B_d := B \oplus t I_{d-2}$ with sufficiently large $t > 1$ sends the $(d-2)$-block of both $L$ and $R$ to $O(t^{-1}) \to 0$, preserving $\|L\|_\infty > \|R\|_1$ (hence violation in every unitarily invariant norm) for every $d \ge 2$. For $m = 3$ (Witnesses 1 and 2), taking $k = \lfloor d/2 \rfloor$ block copies $A^{\oplus k}, B^{\oplus k}$ (even $d = 2k$, preserving all Schatten-$p$ ratios identically) or $A^{\oplus k} \oplus [1], B^{\oplus k} \oplus [1]$ (odd $d = 2k + 1$, where the scalar block contributes $2$ to $L$ and $8$ to $R$, strictly dominated by $\|R_{3,j}\|_\infty > 1000$ for the operator norm and by the exact Frobenius-squared gap $\|L_{3,1}\|_2^2 - \|R_{3,1}\|_2^2 > 2681 > 60 = 8^2 - 2^2$ for Witness 1) extends both $m = 3$ violations to every $d \ge 2$.

#### Proof

**Part 1.** Replace every zero eigenvalue in the witnesses of Theorems 4, 5, and 6(b) by a small rational $\varepsilon > 0$ so that all $A_{k,i} \in M_2(\mathbb{Q})_{++}$ remain pairwise commuting within each family $k$; by continuity of singular values (and exact rational verification in `verify.py` for explicit $\varepsilon > 0$), all strict norm inequalities persist. To realize all $K$ families via identical positive functions $f_1, \dots, f_m$ evaluated on $K$ strictly positive definite matrices $M_1, \dots, M_K \in M_2(\mathbb{Q})_{++}$, assign pairwise distinct positive rational spectra to $M_1, \dots, M_K$ in each witness's own respective eigenbasis (for example, in the Theorem 4 / 6(b) eigenbasis $\{P_1, P_2\}$ and $\{Q_1, Q_2\}$: $M_1 = P_1 + 2 P_2 = \operatorname{diag}(1, 2)$ and $M_2 = 3 Q_1 + 4 Q_2 = V \operatorname{diag}(3, 4) V^T = \frac{1}{2}\begin{pmatrix} 7 & -1 \\ -1 & 7 \end{pmatrix}$; in Theorem 5(b), $M_2 = 3 Q_1 + 4 Q_2$ uses the witness's Pythagorean eigenbasis $\{v_1, v_2\}$; and for $K = 3$, three matrices use their own respective eigenbases with disjoint positive integer spectra $\{1,2\}, \{3,4\}, \{5,6\}$). Since the union of spectra consists of $2K$ distinct positive points $\{x_1, \dots, x_{2K}\}$ and every target value $y_{i,r} > 0$, define the explicit polynomial of degree $4K - 2$:
$$f_i(x) := \sum_{r=1}^{2K} y_{i,r} \left(\prod_{s \neq r} \frac{x - x_s}{x_r - x_s}\right)^2 \in \mathbb{Q}[x].$$
Because each squared Lagrange basis polynomial $L_r(x)^2$ satisfies $L_r(x_r)^2 = 1$, $L_r(x_s)^2 = 0$ ($s \neq r$), and $L_r(x)^2 \ge 0$ everywhere on $\mathbb{R}$ with $\sum_{r=1}^{2K} L_r(x)^2 > 0$ on all of $\mathbb{R}$ (since the $L_r$ cannot vanish simultaneously), each $f_i(x)$ is **strictly positive on all of $\mathbb{R}$** and satisfies $f_i(M_k) = A_{k,i}$ identically.

**Part 2.** Because $A = \operatorname{diag}(64, 2)$ and $B = V \operatorname{diag}(32, \frac{1}{2}) V^T$ both have rational eigenvalues that are integer powers of $2$ and $V \operatorname{diag}(x, y) V^T = \frac{1}{2}\begin{pmatrix} x+y & x-y \\ x-y & x+y \end{pmatrix} \in M_2(\mathbb{Q})$, every integer power $A^{p_i}, B^{q_i}$ is an exact rational $2 \times 2$ matrix. Direct exact rational evaluation of $L = A^{\sum p_i} + B^{\sum q_i}$ and $R = \prod_{i=1}^m (A^{p_i} + B^{q_i})$ certifies $\|L\|_2^2 > \|R\|_2^2$ (for Witness 1, while Witness 2 satisfies $\|L_{3,2}\|_2^2 < \|R_{3,2}\|_2^2$), $\|L\|_1^2 = T(L)+2D(L) > T(R)+2D(R) = \|R\|_1^2$ (for Witnesses 3 and 4), and the rational operator-norm separation $L^T L \not\preceq s^2 I_2 \succ R^T R$ with zero floating-point arithmetic (`verify.py`, Section 7). For Witness 3 ($m = 4$), Witness 4 ($m = 5$), and the $m \ge 6$ extension $L_m(N) \to B^{-11}, R_m(N) \to R_4$, we have $\sigma_1(L) > \|R\|_1 = \sigma_1(R) + \sigma_2(R)$, which immediately implies $\|L\| \ge \sigma_1(L) \|e_1 e_1^T\| > (\sigma_1(R) + \sigma_2(R)) \|e_1 e_1^T\| \ge \|R\|$ for **every** unitarily invariant norm $\|\cdot\|$ on $M_2(\mathbb{C})$ simultaneously. $\square$

---

## 5. Honest Scope and Open Frontier

To maintain complete mathematical precision, we clearly delineate what is settled unconditionally above from what remains open:

1. **Settled unconditionally here:**
   - Complete affirmative resolution of multi-factor Bourin (2009) Question 3 (and all co-monotone non-negative functions) in dimension $d = 2$ for **all** $m \ge 1$ and **all** unitarily invariant norms (**Theorem 1**, building on the simultaneous entrywise reduction of Johnson–Hillar 2002 Fact 1.6).
   - Complete affirmative resolution of Bourin (2009) Question 3 in the **trace norm** at $m = 3$ for **all** dimensions $d \ge 1$ and **all** commuting PSD triples (**Theorem 2**).
   - Complete Schatten-$p$ threshold at $p = 1$ for $(m, K) = (3, 2)$, simultaneous unbounded norm collapse at $(3, 3)$ and $(4, 2)$, complete $(m, K)$ non-vanishing dichotomy with exact zero-product witnesses at $(4, 3)$ and $(5, 2)$, and strict PD / positive-polynomial / all-$m \ge 3$ signed-integer-power counterexamples refuting the multi-factor Audenaert (2015, Thm. 3.1 & Eq. (3.2)) framework (**Theorems 4–7**).
   - Explicit small rational witnesses in $M_3(\mathbb{Q})_+$ for the Johnson–Hillar (2002, Theorem 1.10) $m = 4, d \ge 3$ negative-trace obstruction showing that neither simultaneous entrywise non-negativity nor term-by-term trace positivity extends beyond $d = 2$ at $m = 4$ (**Theorem 3**).

2. **Remaining open frontier:**
   - **Non-negative-exponent Bourin (2009) Question 3 for $m \ge 3$ in dimension $d \ge 3$** (beyond the $m = 3$ trace norm proved in Theorem 2): extensive numerical exploration across $d = 3, 4$ and $m = 3, 4, 5, 6$ found no violation when all $p_i, q_i \ge 0$ (or when all $f_i, g_i$ are non-decreasing), yet Theorem 3 (following Johnson–Hillar 2002 Theorem 1.10) shows that any proof for $m \ge 4, d \ge 3$ cannot rely on entrywise positivity or term-by-term trace positivity. Settling (Q3-$m$) for $d \ge 3$ remains genuinely open.
   - **Optimal $d$-dependent constant for $(m, K) = (3, 2)$ and $p > 1$:** Theorems 2 and 4 sandwich $\sup \|L\|_\infty / \|R\|_\infty$ in $d = 2$ between $\sqrt{2}$ and $2$ (and in general $d$ between $\sqrt{2}$ and $d$). Determining the exact supremum in $d = 2$ and whether it grows with $d$ remains open.
   - **Bourin (2009) Conjecture 4** (block-partitioned non-Hermitian normal matrices, Section 2, p. 11 of `arXiv:0805.1954`) is an independent open problem from the same paper not addressed here.

---

## 6. Exact Computational Verification

The companion zero-float script `verify.py` (pure Python 3 standard library using `fractions.Fraction` and exact integer arithmetic only; zero `float`/`complex` objects and zero `assert` statements, safe under `python3 -I -O`) checks finite exact rational instances corresponding to Theorems 1–7 (while the general universal/asymptotic arguments are proved analytically in Sections 3–4):
1. Finite exact rational matrix instances for Theorems 1–7 (including $d = 2$ Pythagorean instances for $m = 3, 4, 5$; a $3 \times 3$ mixed-monotonicity trace expansion for $(3, 2)$; the $M_3(\mathbb{Q})_+$ witnesses for Theorem 3; exact $(3, 2)$ Schatten-$p$ refutations at $p \in \{\infty, 4, 2, 3/2\}$; finite $(3, 3)$ and $(4, 2)$ norm-collapse instances; both exact zero-product witnesses at $(4, 3)$ and $(5, 2)$; the $m = 5$ squared-Lagrange positive-polynomial instance; and the signed integer-power instances at $m = 3, 4, 5, 6$), checking PSD/PD Sylvester criteria, pairwise commutativity, and exact rational norm inequalities with zero floating-point approximations.
2. Explicit negative controls confirming that $m = 2$ Audenaert holds on signed-power reversals and that the $(3, 2)$ trace norm holds on the exact witnesses that violate $p = 2$ and $p = \infty$.

---

## References

1. J.-C. Bourin, *Matrix subadditivity inequalities and block-matrices*, Internat. J. Math. **20**(6) (2009), 679–691. `doi:10.1142/S0129167X09005509` (`arXiv:0805.1954`).
2. J.-C. Bourin, *A matrix subadditivity inequality for symmetric norms*, Proc. Amer. Math. Soc. **138**(2) (2010), 495–504. `doi:10.1090/S0002-9939-09-10103-X` (`arXiv:0906.1447`).
3. C. R. Johnson and C. J. Hillar, *Eigenvalues of Words in Two Positive Definite Letters*, SIAM J. Matrix Anal. Appl. **23**(4) (2002), 916–928. `doi:10.1137/S0895479801387073`.
4. K. M. R. Audenaert, *A norm inequality for pairs of commuting positive semidefinite matrices*, Electron. J. Linear Algebra **30** (2015), 80–84. `doi:10.13001/1081-3810.2829` (`arXiv:1411.6234`).
5. M. Lin, *Remarks on two recent results of Audenaert*, Linear Algebra Appl. **489** (2016), 24–29. `doi:10.1016/j.laa.2015.10.002`.
6. M. Hayajneh, S. Hayajneh, and F. Kittaneh, *Remarks on some norm inequalities for positive semidefinite matrices and questions of Bourin*, Math. Inequal. Appl. **20**(1) (2017), 225–232. `doi:10.7153/mia-20-16`.
7. J. Zhao and Q. Jiang, *A note on "Remarks on some inequalities for positive semidefinite matrices and questions for Bourin"*, J. Math. Inequal. **13**(3) (2019), 747–752. `doi:10.7153/jmi-2019-13-51`.
8. X. Xiao, F. Zhang, Y. Cao, and C. Zhang, *Some matrix inequalities related to norm and singular values*, AIMS Mathematics **9**(2) (2024), 4205–4210. `doi:10.3934/math.2024207`.
9. F. Kittaneh and É. Ricard, *On a question of Bourin*, Linear Algebra Appl. **710** (2025), 356–362. `doi:10.1016/j.laa.2025.02.004`.
10. S. Hayajneh and F. Kittaneh, *A log-majorization version of Audenaert's inequality*, J. Math. Anal. Appl. **548**(1) (2025), 129372. `doi:10.1016/j.jmaa.2025.129372`.
11. T. Zhang, *Bourin-type inequalities for $\tau$-measurable operators in fully symmetric spaces*, `arXiv:2602.00358` (2026).
12. M. Sababheh and J.-C. Bourin, *Crossed-Heinz Inequalities*, `arXiv:2610.04567` (Oct 2026).
13. Y. Tian and J. Xu, *A proof of Bourin's crossed-Heinz conjecture*, `arXiv:2611.35532` (Nov 2026).
