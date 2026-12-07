# Complete Characterization of Log-Supermajorization, Generalized Minkowski Inequalities, and Derived Anti-Norm Inequalities for Kubo–Ando Operator Means

## Target Open Problems (Bourin & Hiai, *Linear Algebra Appl.* 456:22–53, 2014)

**Primary Source:** Jean-Christophe Bourin and Fumio Hiai, *"Jensen and Minkowski inequalities for operator means and anti-norms"*, *Linear Algebra and its Applications* **456** (2014), 22–53, DOI `10.1016/j.laa.2014.05.030`, arXiv:1106.2213v3.
*(Live citation pedigree verified 2026-12-04: Semantic Scholar 53 citations; OpenAlex 47 citations; Crossref 27 citations; OpenCitations COCI v2 25 citations. Equation numbering note: the target log-supermajorization chain appears as Eq. (1.7) in `arXiv:1106.2213v3` (p. 3) and as Eq. (1.9) in the published journal article (p. 25, written with superscript log-supermajorization notation and identical eigenvalue-product directions).)*

Let $\mathbb{M}_n^+$ (resp. $\mathbb{M}_n^{++}$) denote the cone of $n \times n$ positive semidefinite (resp. strictly positive definite) complex Hermitian matrices. For $X \in \mathbb{M}_n^+$, let $\lambda_1(X) \ge \lambda_2(X) \ge \dots \ge \lambda_n(X) \ge 0$ denote its eigenvalues in decreasing order with multiplicities, and define the diagonal matrices
$$X^\downarrow := \operatorname{diag}\!\big(\lambda_1(X), \dots, \lambda_n(X)\big), \qquad X^\uparrow := \operatorname{diag}\!\big(\lambda_n(X), \dots, \lambda_1(X)\big).$$
Recall the majorization preorders on $\mathbb{M}_n^+$:
- **Weak submajorization** $X \prec_w Y$: $\sum_{j=1}^k \lambda_j(X) \le \sum_{j=1}^k \lambda_j(Y)$ for all $k = 1, \dots, n$.
- **Majorization** $X \prec Y$: $X \prec_w Y$ and $\operatorname{tr}(X) = \operatorname{tr}(Y)$.
- **Weak log-majorization** $X \prec_{w\text{-}\log} Y$: $\prod_{j=1}^k \lambda_j(X) \le \prod_{j=1}^k \lambda_j(Y)$ for all $k = 1, \dots, n$.
- **Log-majorization** $X \prec_{(\log)} Y$: $X \prec_{w\text{-}\log} Y$ and $\det(X) = \det(Y)$.
- **Log-supermajorization** $X \prec_{w(\log)} Y$ (Bourin & Hiai, Eq. (1.6)–(1.7)):
  $$\prod_{j=1}^k \lambda_{n+1-j}(X) \;\ge\; \prod_{j=1}^k \lambda_{n+1-j}(Y) \qquad \text{for all } k = 1, \dots, n.$$
  Equivalently, for $X, Y \in \mathbb{M}_n^{++}$, $X \prec_{w(\log)} Y \iff X^{-1} \prec_{w\text{-}\log} Y^{-1}$.

A nonzero **Kubo–Ando operator connection** $\sigma$ on $\mathbb{M}_n^+$ is determined by a positive operator monotone function $h : (0, \infty) \to (0, \infty)$ (its *representing function*) via
$$A \sigma B := A^{1/2} h\!\left(A^{-1/2} B A^{-1/2}\right) A^{1/2} \quad (A, B \in \mathbb{M}_n^{++}), \qquad A \sigma B := \lim_{\varepsilon \downarrow 0} (A + \varepsilon I) \sigma (B + \varepsilon I) \quad (A, B \in \mathbb{M}_n^+).$$
(The degenerate zero connection $h \equiv 0$ sits outside this positive-$h$ formulation and has no adjoint under $h^*(t) = 1/h(1/t)$; the extreme positive connections $h(t) = c$ and $h(t) = ct$ give equality throughout.) It is a **Kubo–Ando operator mean** when $h(1) = 1$. A positive function $h : (0, \infty) \to (0, \infty)$ is **geometrically convex** (resp. **geometrically concave**) if $h(\sqrt{xy}) \le \sqrt{h(x) h(y)}$ (resp. $\ge$) for all $x, y > 0$, equivalently if $u \mapsto \log h(e^u)$ is convex (resp. concave) on $\mathbb{R}$. The **adjoint** connection $\sigma^*$ has representing function $h^*(t) := 1/h(1/t)$ ($t > 0$), which is again operator monotone on $(0, \infty)$ and satisfies $(A \sigma B)^{-1} = A^{-1} \sigma^* B^{-1}$ for $A, B \in \mathbb{M}_n^{++}$; moreover $h^*$ is geometrically concave iff $h$ is geometrically convex.

Bourin and Hiai (2014) left open three closely linked problems:

1. **Conjecture (1.7) [journal Eq. (1.9)] & Remark 3.8 (pp. 3 & 14):** Characterize all operator means $\sigma$ satisfying the log-supermajorization chain
   $$A^\downarrow \sigma B^\uparrow \;\prec_{w(\log)}\; A \sigma B \;\prec_{w(\log)}\; A^\downarrow \sigma B^\downarrow \qquad \forall A, B \in \mathbb{M}_n^+.\tag{1.7}$$
   They proved both relations only for the arithmetic mean $\nabla$ and unweighted geometric mean $\# = \#_{1/2}$ (and the right-hand relation only for $\#_\alpha$), and conjectured (Remark 3.8, p. 14) that (1.7) holds for every operator mean $\sigma$ whose representing function is geometrically convex.

2. **Remark 3.4 (p. 11):** Determine whether, for every operator mean $\sigma$ with geometrically convex representing function $h$, the $k$-tail Minkowski inequality
   $$\Delta_k(A \sigma B) := \left(\prod_{j=n+1-k}^n \lambda_j(A \sigma B)\right)^{1/k} \;\ge\; \Delta_k(A) \,\sigma\, \Delta_k(B) \qquad (k = 1, \dots, n)\tag{R3.4i}$$
   holds for all $A, B \in \mathbb{M}_n^+$, and whether, for every geometrically concave $h$, the dual $k$-head inequality
   $$\left(\prod_{j=1}^k \lambda_j(A \sigma B)\right)^{1/k} \;\le\; \left(\prod_{j=1}^k \lambda_j(A)\right)^{1/k} \,\sigma\, \left(\prod_{j=1}^k \lambda_j(B)\right)^{1/k} \qquad (k = 1, \dots, n)\tag{R3.4ii}$$
   holds for all $A, B \in \mathbb{M}_n^+$.

3. **Section 4 Open Problem (p. 23, immediately following Theorem 4.7):** Bourin & Hiai proved Theorem 4.7—that $\|f(A \sigma B)\|_! \ge \|f(A)\|_! \,\sigma\, \|f(B)\|_!$ for every doubly concave function $f$ on an interval $\Omega \subset [0, \infty)$, every derived symmetric anti-norm $\|\cdot\|_!$ (i.e. $\|X\|_! = \|X^{-r}\|^{-1/r}$ for a symmetric norm $\|\cdot\|$ and $r > 0$), and every *geodesic* mean $\sigma$ (those admitting $h(x) = \int_0^1 x^\alpha \, d\nu(\alpha)$)—and explicitly asked whether Theorem 4.7 generalizes to the full class of operator means with geometrically convex representing functions, and in particular to the operator $p$-means $\sigma_p$ ($b_p(x) = ((1 + x^p)/2)^{1/p}$, $p \in [0, 1]$), which are non-geodesic whenever $p^{-1} \notin \mathbb{N}$ (Example 3.11).

---

## Summary of Main Results and Relation to Prior Literature

We establish the complete two-sided characterization of Bourin–Hiai Conjecture (1.7)/(1.9) & Remark 3.8 for arbitrary geometrically convex Kubo–Ando connections and the complete generalization of Theorem 4.7 (Section 4, p. 23) to all geometrically convex operator means and all doubly concave functions, together with sharp necessary-and-sufficient converses and rational non-geodesic witnesses. Several auxiliary and specialized pieces already appear in or follow directly from subsequent literature and are explicitly attributed below:

- **Theorem 1 (Complete Two-Sided Characterization of Conjecture (1.7)/(1.9) & Remark 3.8 — Main New Result):** A nonzero Kubo–Ando operator connection $\sigma$ satisfies (1.7) for all $n \ge 1$ and all $A, B \in \mathbb{M}_n^+$ **if and only if** its representing function $h$ is geometrically convex on $(0, \infty)$. In fact, validity of *either* the left or right determinant inequality at $n = 2$ (even on commuting diagonal matrices) is already equivalent to geometric convexity of $h$, which in turn forces both full log-supermajorization chains for all $n \ge 1$ and all $k = 1, \dots, n$, as well as the dual weak log-majorization chain $A^\downarrow \sigma^* B^\uparrow \prec_{w\text{-}\log} A \sigma^* B \prec_{w\text{-}\log} A^\downarrow \sigma^* B^\downarrow$ for the adjoint connection $\sigma^*$.
  - *Prior-art boundary:* Tomamichel (`arXiv:2608.08850`, Aug. 2026, Eq. (8), Theorem 5.1, and Theorem 1.2) previously proved the **aligned (right-hand) half** of Theorem 1 for binary Lim–Pálfia / weighted Kubo–Ando operator power means (covering the aligned half for $\sigma_{2/3}$ and its negative-order dual). The opposite-order (left-hand) log-supermajorization via the Two-Flag Subspace Selection Lemma (Lemmas 1.1–1.2) and the complete two-sided characterization for **all** geometrically convex Kubo–Ando connections are new here.
  - **Corollary 1.1 (Two-Sided Log-Majorization for Weighted Geometric Means $\#_\alpha$ — Recovered Specialization):** For every $\alpha \in [0, 1]$, every $n \ge 1$, and all $A, B \in \mathbb{M}_n^+$,
    $$A^\downarrow \#_\alpha B^\uparrow \;\prec_{(\log)}\; A \#_\alpha B \;\prec_{(\log)}\; A^\downarrow \#_\alpha B^\downarrow.$$
    *(Attribution: this specialization already follows directly from Zhou, `arXiv:2609.05854`, Sep. 2026, Corollary 24, eq. (86), via additive Lidskii bounds on $\log(A \#_\alpha B)$ and $\varepsilon I$-regularization; here it drops out immediately from Theorem 1.)*
  - **Proposition 1.6 (Universal Weak Submajorization — Attributed Self-Contained Proof, Hiai & Lim 2019/2020):** For *every* nonzero Kubo–Ando operator connection $\sigma$ (without assuming geometric convexity), $A \sigma B \prec_w A^\downarrow \sigma B^\downarrow$ for all $A, B \in \mathbb{M}_n^+$. *(Attribution: proved for operator means on $\mathbb{M}_n^{++}$ by Hiai & Lim, Adv. Math. 365:107038, 2020, `arXiv:1901.03858v1`, Eq. (7.14) and Appendix B.1; included with a self-contained proof extended by positive scaling and $\varepsilon I$-regularization because it supplies the upper weak-submajorization half needed by Lemma 4.3 and Theorem 3.)*

- **Theorem 2 (Exact Characterization of Remark 3.4(i)–(ii)):** Inequality (R3.4i) holds for all $n \ge 1$, $k \in \{1, \dots, n\}$, and $A, B \in \mathbb{M}_n^+$ **if and only if** $h$ is geometrically convex on $(0, \infty)$. Dually, (R3.4ii) holds for all $n, k, A, B$ **if and only if** $h$ is geometrically concave on $(0, \infty)$. *(Prior-art boundary: the full-determinant Minkowski bounds $\det(A \sigma B)^{1/n} \ge (\det A)^{1/n} \sigma (\det B)^{1/n}$ and their concave dual appear in Bourin & Hiai [1], Corollary 3.2 and Hiai & Lim [11], Lemma 7.8, from which the sufficiency directions of (R3.4i)–(R3.4ii) follow directly via top-$k$ eigenspace compression, Lemma 1.4, interlacing, and adjoint inversion; Theorem 2 completes the exact characterization via the $2 \times 2$ diagonal necessity converse and unifies both directions with Theorem 1.)*

- **Theorem 3 (Complete Resolution of Section 4, p. 23 — Full Extension of Theorem 4.7 & Corollary 4.8 — Main New Result):** For **every** Kubo–Ando operator mean $\sigma$ with geometrically convex representing function $h$ (including all operator $p$-means $\sigma_p$ for $p \in [0, 1]$, all Stolarsky/power-difference means $f_\alpha$ for $\alpha \in [1/2, 2]$, and all non-geodesic convex mixtures $\sigma_\theta = \theta \nabla + (1 - \theta)!$ for $\theta \in [1/2, 1)$), **every** doubly concave function $f : \Omega \to [0, \infty)$ on **any** interval $\Omega \subset [0, \infty)$ (monotone or unimodal), **every** derived symmetric anti-norm $\|\cdot\|_!$, and all $A, B \in \mathbb{M}_n\{\Omega\}$,
  $$\|f(A \sigma B)\|_! \;\ge\; \|f(A^\downarrow \sigma B^\downarrow)\|_! \;\ge\; \|f(A)\|_! \,\sigma\, \|f(B)\|_!$$
  and consequently $\Delta_k(f(A \sigma B)) \ge \Delta_k(f(A)) \,\sigma\, \Delta_k(f(B))$ for all $k = 1, \dots, n$. Conversely, validity of $\|A \sigma B\|_! \ge \|A\|_! \,\sigma\, \|B\|_!$ for all derived symmetric anti-norms on $\mathbb{M}_2^{++}$ (specifically the normalized negative Schatten anti-norms $\|\cdot\|_{-r, 2}$ as $r \downarrow 0$, whose limit is $\det^{1/2}$) forces $h$ to be geometrically convex.

- **Theorem 4 (Sharp Phase Transition & Rational Non-Geodesic Witnesses):** For the rational family $\sigma_\theta := \theta \nabla + (1 - \theta)!$ ($\theta \in [0, 1]$), geometric convexity holds **if and only if** $\theta \in [1/2, 1]$. For $\theta \in [1/2, 1)$, $\sigma_\theta$ is non-geodesic (its representing function has a pole at $t = -1$, violating Bourin & Hiai Theorem 3.9(ii)) yet satisfies Theorems 1–3; for every $\theta \in [0, 1/2)$, explicit rational $2 \times 2$ matrices violate both sides of (1.7), (R3.4i), and (by taking sufficiently small $r > 0$ in the limiting derived anti-norms $\|\cdot\|_{-r, 2} \to \det^{1/2}$) Theorem 4.7. Using Pell-equation solutions $1 + s^2 = 2 r^2$ ($(s, r) \in \{(1, 1), (7, 5), (41, 29)\}$), we also provide exact rational non-commuting $3 \times 3$ witnesses for the non-geodesic operator $p$-mean $\sigma_{2/3}$ ($p^{-1} = 3/2 \notin \mathbb{N}$).

---

## Section 1. Self-Contained Structural Lemmas

### Lemma 1.1 (Two-Flag Adapted Basis)
Let $\mathbb{C}^n = E_1 \supset E_2 \supset \dots \supset E_n \supset E_{n+1} = \{0\}$ and $\mathbb{C}^n = F_1 \supset F_2 \supset \dots \supset F_n \supset F_{n+1} = \{0\}$ be two complete descending flags in $\mathbb{C}^n$ (so $\dim E_r = \dim F_r = n - r + 1$ for $1 \le r \le n$). Then there exist a basis $\{g_1, \dots, g_n\}$ of $\mathbb{C}^n$ and a bijection $\pi : \{1, \dots, n\} \to \{1, \dots, n\}$ such that
$$E_r = \operatorname{span}\{g_r, g_{r+1}, \dots, g_n\} \quad \text{and} \quad F_s = \operatorname{span}\{g_{\pi(s)}, g_{\pi(s+1)}, \dots, g_{\pi(n)}\}$$
for all $1 \le r, s \le n$.

**Proof.** For each $s \in \{1, \dots, n\}$, consider the nested spaces $F_s \cap E_1 \supseteq F_s \cap E_2 \supseteq \dots \supseteq F_s \cap E_{n+1} = \{0\}$. Since $F_s \cap E_1 = F_s \not\subseteq F_{s+1}$ and $F_s \cap E_{n+1} = \{0\} \subseteq F_{s+1}$, there is a unique index $\pi(s) \in \{1, \dots, n\}$ such that
$$F_s \cap E_{\pi(s)} \not\subseteq F_{s+1} \qquad \text{and} \qquad F_s \cap E_{\pi(s)+1} \subseteq F_{s+1}.$$
Choose any vector $g_{\pi(s)} \in (F_s \cap E_{\pi(s)}) \setminus F_{s+1}$. Note that $g_{\pi(s)} \notin E_{\pi(s)+1}$ (otherwise $g_{\pi(s)} \in F_s \cap E_{\pi(s)+1} \subseteq F_{s+1}$, contradiction).

We verify that $\pi$ is injective. Suppose $\pi(s_1) = \pi(s_2) = r$ with $1 \le s_1 < s_2 \le n$, yielding $v_1 \in (F_{s_1} \cap E_r) \setminus F_{s_1+1}$ and $v_2 \in (F_{s_2} \cap E_r) \setminus F_{s_2+1}$. Since $s_2 \ge s_1 + 1$, we have $v_2 \in F_{s_2} \subseteq F_{s_1+1} \subset F_{s_1}$. Because $v_1, v_2 \in E_r \setminus E_{r+1}$ and $\dim(E_r / E_{r+1}) = 1$, there exists a scalar $c \in \mathbb{C}$ such that $v_1 - c v_2 \in E_{r+1}$. Then $v_1 - c v_2 \in F_{s_1} \cap E_{r+1} \subseteq F_{s_1+1}$. Since $v_2 \in F_{s_1+1}$, it follows that $v_1 \in F_{s_1+1}$, a contradiction.

Hence $\pi$ is a bijection on $\{1, \dots, n\}$. Since $g_{\pi(s)} \in F_s \setminus F_{s+1}$ for every $s$, backward induction on $s = n, n-1, \dots, 1$ shows that $\{g_{\pi(s)}, \dots, g_{\pi(n)}\}$ is linearly independent inside $F_s$ and has cardinality $n - s + 1 = \dim F_s$, hence spans $F_s$. Likewise, since $g_r \in E_r \setminus E_{r+1}$ for every $r = 1, \dots, n$, $\{g_r, \dots, g_n\}$ spans $E_r$. $\blacksquare$

---

### Lemma 1.2 (Two-Flag Subspace Selection Lemma)
Let $E_1 \supset \dots \supset E_n$ and $F_1 \supset \dots \supset F_n$ be two complete descending flags in $\mathbb{C}^n$ with $\dim E_r = \dim F_r = n - r + 1$. For any $k \in \{1, \dots, n\}$ and any indices $1 \le i_1 < i_2 < \dots < i_k \le n$, there exists a $k$-dimensional subspace $V \subseteq \mathbb{C}^n$ such that
$$\dim(V \cap E_{i_m}) \ge k - m + 1 \qquad \text{and} \qquad \dim(V \cap F_{n + 1 - i_m}) \ge m \qquad \text{for all } m = 1, \dots, k.$$

**Proof.** Apply Lemma 1.1 to obtain a basis $\{g_1, \dots, g_n\}$ and bijection $\pi : \{1, \dots, n\} \to \{1, \dots, n\}$ with $E_r = \operatorname{span}\{g_r, \dots, g_n\}$ and $F_s = \operatorname{span}\{g_{\pi(s)}, \dots, g_{\pi(n)}\}$. Let $p(j) := \pi^{-1}(j) \in \{1, \dots, n\}$. For any $k$-element subset $J \subseteq \{1, \dots, n\}$, the subspace $V = \operatorname{span}\{g_j : j \in J\}$ has $\dim V = k$, $\dim(V \cap E_r) = |J \cap \{r, \dots, n\}|$, and $\dim(V \cap F_s) = |J \cap \{j : p(j) \ge s\}|$. Thus it suffices to produce $J \subseteq \{1, \dots, n\}$ of cardinality $|J| = k$ satisfying
$$|J \cap \{i_m, \dots, n\}| \ge k - m + 1 \quad \text{and} \quad |J \cap \{j : p(j) \ge n + 1 - i_m\}| \ge m \qquad (1 \le m \le k).$$
Equivalently, setting $i_0 := 0$ and $i_{k+1} := n + 1$, partition $\{i_1, \dots, n\} = \bigsqcup_{m=1}^k I_m$ where $I_m := \{i_m, \dots, i_{m+1}-1\}$, and partition $\{n + 1 - i_k, \dots, n\} = \bigsqcup_{r=1}^k K_r$ where $K_r := \{n + 1 - i_{k+1-r}, \dots, n - i_{k-r}\}$. The required conditions on $J$ of size $k$ are:
1. $J \subseteq \{i_1, \dots, n\}$ and $|J \cap (I_1 \cup \dots \cup I_m)| \le m$ for all $1 \le m \le k$;
2. $p(J) \subseteq \{n + 1 - i_k, \dots, n\}$ and $|J \cap p^{-1}(K_1 \cup \dots \cup K_r)| \le r$ for all $1 \le r \le k$.

Construct a directed capacitated network $\mathcal{N}$ with source $s$, sink $t$, left-chain vertices $L_1, \dots, L_k$, element vertices $v_1, \dots, v_n$, and right-chain vertices $R_1, \dots, R_k$:
- Edges $s \to L_m$ of capacity $1$ ($1 \le m \le k$), and chain edges $L_m \to L_{m+1}$ of capacity $\infty$ ($1 \le m \le k-1$);
- For each $j \in I_m$ ($1 \le m \le k$), an edge $L_m \to v_j$ of capacity $1$;
- For each $j$ with $p(j) \in K_r$ ($1 \le r \le k$), an edge $v_j \to R_r$ of capacity $1$;
- Chain edges $R_{r+1} \to R_r$ of capacity $\infty$ ($1 \le r \le k-1$), and edges $R_r \to t$ of capacity $1$ ($1 \le r \le k$).

Because the intervals $I_1, \dots, I_k$ are pairwise disjoint and $K_1, \dots, K_k$ are pairwise disjoint, every element vertex $v_j$ has in-degree at most $1$ and out-degree at most $1$ (each incident edge of capacity $1$). Therefore, in any integral $s$-$t$ flow $f$ of value $k$:
- Each $v_j$ carries flow $0$ or $1$, so $J := \{j : f(v_j) = 1\}$ has $|J| = k$, $J \subseteq \{i_1, \dots, n\}$, and $p(J) \subseteq \{n + 1 - i_k, \dots, n\}$.
- For any $1 \le m \le k$, the only edges entering $\{L_1, \dots, L_m\}$ from outside are $s \to L_1, \dots, s \to L_m$ (total capacity $m$), so flow conservation forces $|J \cap (I_1 \cup \dots \cup I_m)| \le m$.
- For any $1 \le r \le k$, the only edges leaving $\{R_1, \dots, R_r\}$ to outside are $R_1 \to t, \dots, R_r \to t$ (total capacity $r$), so flow conservation forces $|J \cap p^{-1}(K_1 \cup \dots \cup K_r)| \le r$.

By the Ford–Fulkerson Max-Flow Min-Cut Integrality Theorem, an integral $s$-$t$ flow of value $k$ exists if every $s$-$t$ cut $(X, Y)$ (with $s \in X, t \in Y$) has capacity at least $k$. Let $(X, Y)$ be any finite-capacity $s$-$t$ cut.
- Because every edge $L_m \to L_{m+1}$ has capacity $\infty$, $L_m \in X \implies L_{m+1} \in X$. Hence $X \cap \{L_1, \dots, L_k\} = \{L_m, \dots, L_k\}$ for some $m \in \{1, \dots, k+1\}$. The edges $s \to L_1, \dots, s \to L_{m-1}$ cross $(X, Y)$, contributing $m - 1$ to $\operatorname{cap}(X, Y)$, and the set of elements receiving an edge from $X \cap \{L_1, \dots, L_k\}$ is precisely $A_m := \{j : j \ge i_m\}$ (empty if $m = k + 1$).
- Because every edge $R_{r+1} \to R_r$ has capacity $\infty$, $R_{r+1} \in X \implies R_r \in X$. Hence $X \cap \{R_1, \dots, R_k\} = \{R_1, \dots, R_r\}$ for some $r \in \{0, 1, \dots, k\}$. Set $m' := k - r \in \{0, 1, \dots, k\}$. The edges $R_1 \to t, \dots, R_r \to t$ cross $(X, Y)$, contributing $r = k - m'$ to $\operatorname{cap}(X, Y)$, and the set of elements with an edge to $Y \cap \{R_1, \dots, R_k\} = \{R_{r+1}, \dots, R_k\}$ is precisely $B_{m'} := \{j : p(j) \ge n + 1 - i_{m'}\}$ (empty if $m' = 0$).
- For every $j \in A_m \cap B_{m'}$, if $v_j \in Y$ then the capacity-$1$ edge $L_{q(j)} \to v_j$ crosses $(X, Y)$, while if $v_j \in X$ then the capacity-$1$ edge $v_j \to R_{q'(j)}$ crosses $(X, Y)$. Thus every $j \in A_m \cap B_{m'}$ contributes at least $1$ to $\operatorname{cap}(X, Y)$.

Therefore,
$$\operatorname{cap}(X, Y) \;\ge\; (m - 1) + (k - m') + |A_m \cap B_{m'}|.$$
If $m' < m$, then $(m - 1) + (k - m') \ge k$, so $\operatorname{cap}(X, Y) \ge k$. If $m' \ge m$, then $1 \le m \le m' \le k$, so $i_{m'} - i_m \ge m' - m$ (as $i_1 < \dots < i_k$ are integers), and
$$|A_m \cap B_{m'}| \;\ge\; |A_m| + |B_{m'}| - n = (n - i_m + 1) + i_{m'} - n = i_{m'} - i_m + 1 \;\ge\; m' - m + 1.$$
Hence $\operatorname{cap}(X, Y) \ge (m - 1) + (k - m') + (m' - m + 1) = k$. Since every $s$-$t$ cut has capacity at least $k$ (and the trivial cut $(\{s\}, V \setminus \{s\})$ has capacity $k$), an integral flow of value $k$ exists, yielding $J$ and $V = \operatorname{span}\{g_j : j \in J\}$. $\blacksquare$

---

### Lemma 1.3 (Self-Contained Gel'fand–Naimark and Horn Log-Majorization)
For all $X, Y \in \mathbb{M}_n^{++}$,
$$\log \lambda\!\left(X^\downarrow Y^\uparrow\right) \;\prec\; \log \lambda\!\left(X^{1/2} Y X^{1/2}\right) \;\prec\; \log \lambda\!\left(X^\downarrow Y^\downarrow\right),$$
equivalently $\lambda^\downarrow(X) \odot \lambda^\uparrow(Y) \prec_{(\log)} \lambda(X^{1/2} Y X^{1/2}) \prec_{(\log)} \lambda^\downarrow(X) \odot \lambda^\downarrow(Y)$.

**Proof.** All three eigenvalue products equal $\det(X)\det(Y)$, so the sums of log-eigenvalues coincide. Let $x_1 \ge \dots \ge x_n > 0$ and $y_1 \ge \dots \ge y_n > 0$ be the eigenvalues of $X$ and $Y$.

*Right-hand inequality (Horn 1950):* Taking $k$-th exterior powers ($1 \le k \le n$),
$$\prod_{j=1}^k \lambda_j(X^{1/2} Y X^{1/2}) = \lambda_1\!\left(\wedge^k (X^{1/2} Y X^{1/2})\right) = \left\|\wedge^k (Y^{1/2} X^{1/2})\right\|_{\mathrm{op}}^2 \le \left\|\wedge^k Y^{1/2}\right\|_{\mathrm{op}}^2 \left\|\wedge^k X^{1/2}\right\|_{\mathrm{op}}^2 = \prod_{j=1}^k x_j y_j.$$

*Left-hand inequality (Gel'fand–Naimark 1950):* We must show that for every $k \in \{1, \dots, n\}$ and every index set $1 \le i_1 < \dots < i_k \le n$,
$$\prod_{j=1}^k \lambda_j(Y^{1/2} X Y^{1/2}) \;\ge\; \prod_{m=1}^k x_{i_m} y_{n+1-i_m}$$
(since $Y^{1/2} X Y^{1/2}$ is isospectral to $X^{1/2} Y X^{1/2}$). Let $\{u_1, \dots, u_n\}$ and $\{v_1, \dots, v_n\}$ be orthonormal eigenbases of $X$ and $Y$ corresponding to $x_1 \ge \dots \ge x_n$ and $y_1 \ge \dots \ge y_n$. Define the descending flags of dimensions $n - r + 1$:
$$E_r := Y^{-1/2} \operatorname{span}\{u_1, \dots, u_{n+1-r}\}, \qquad F_s := \operatorname{span}\{v_1, \dots, v_{n+1-s}\} \qquad (1 \le r, s \le n).$$
Set $j_m := n + 1 - i_{k+1-m}$ so $1 \le j_1 < \dots < j_k \le n$. By Lemma 1.2 applied to $(E_\bullet, F_\bullet)$ and $\{j_1, \dots, j_k\}$, there exists a $k$-dimensional subspace $V \subseteq \mathbb{C}^n$ such that for all $m = 1, \dots, k$,
$$\dim(V \cap E_{j_m}) \ge k - m + 1 \qquad \text{and} \qquad \dim(V \cap F_{n+1-j_m}) \ge m.$$
Relabeling $r = k + 1 - m$ (so $j_m = n + 1 - i_r$ and $n + 1 - j_m = i_r$), we have for every $r = 1, \dots, k$:
$$\dim\!\left(Y^{1/2} V \cap \operatorname{span}\{u_1, \dots, u_{i_r}\}\right) \ge r \qquad \text{and} \qquad \dim\!\left(V \cap \operatorname{span}\{v_1, \dots, v_{n+1-i_r}\}\right) \ge k - r + 1.$$
Let $U : \mathbb{C}^k \to \mathbb{C}^n$ and $Q : \mathbb{C}^k \to \mathbb{C}^n$ be isometries onto $V$ and $Y^{1/2} V$, respectively. By Courant–Fischer,
$$\lambda_r(Q^* X Q) \ge x_{i_r} \qquad \text{and} \qquad \lambda_{k+1-r}(U^* Y U) \ge y_{n+1-i_r} \qquad (1 \le r \le k).$$
Since $Y^{1/2} U = Q R$ for an invertible $R \in \mathbb{M}_k$ satisfying $R^* R = U^* Y U$, we obtain $|\det R|^2 = \det(U^* Y U)$ and
$$\prod_{j=1}^k \lambda_j(Y^{1/2} X Y^{1/2}) \;\ge\; \det\!\left(U^* Y^{1/2} X Y^{1/2} U\right) = \det(Q^* X Q) \, |\det R|^2 = \det(Q^* X Q) \det(U^* Y U) \;\ge\; \prod_{r=1}^k x_{i_r} y_{n+1-i_r}.$$
Taking the index set $I$ attaining the $k$ largest products among $\{x_i y_{n+1-i}\}_{i=1}^n$ yields $\log \lambda(X^\downarrow Y^\uparrow) \prec \log \lambda(X^{1/2} Y X^{1/2})$. $\blacksquare$

---

### Lemma 1.4 (Kubo–Ando Transformer Inequality via Schur Complements)
For every Kubo–Ando operator connection $\sigma$, all $A, B \in \mathbb{M}_n^+$, and every isometry $U : \mathbb{C}^k \to \mathbb{C}^n$ ($U^* U = I_k$),
$$U^*(A \sigma B) U \;\le\; (U^* A U) \,\sigma\, (U^* B U).$$

**Proof.** By Kubo–Ando's Loewner integral representation (Kubo & Ando 1980, Theorem 3.2), there exist $\alpha, \beta \ge 0$ and a positive Borel measure $\mu$ on $(0, \infty)$ such that for all $A, B \in \mathbb{M}_n^{++}$,
$$A \sigma B = \alpha A + \beta B + \int_{(0, \infty)} (1 + s) \big(A : (s^{-1} B)\big) \, d\mu(s),$$
where $X : Y := (X^{-1} + Y^{-1})^{-1}$ is the parallel sum. For $X, Y \in \mathbb{M}_n^{++}$, $X : Y$ is the maximum Hermitian matrix $H$ satisfying the block PSD inequality
$$\begin{pmatrix} X - H & -H \\ -H & Y - H \end{pmatrix} \;\ge\; 0,$$
since $H = X(X+Y)^{-1}Y$ gives $Y - H = Y(X+Y)^{-1}Y > 0$ and Schur complement $(X - H) - H(Y - H)^{-1}H = X(X+Y)^{-1}X - X(X+Y)^{-1}X = 0$, while any Hermitian $H'$ satisfying the block inequality has $H' < Y$ and $X - H' \ge H'(Y - H')^{-1}H'$, which rearranges to $(X^{-1} + Y^{-1})^{-1} \ge H'$. Conjugating the block inequality for $H = X : Y$ by $\operatorname{diag}(U, U)$ preserves positive semidefiniteness, so $U^*(X : Y)U \le (U^* X U) : (U^* Y U)$. Integrating against $d\mu(s) \ge 0$ yields the inequality for $A, B \in \mathbb{M}_n^{++}$, and letting $\varepsilon \downarrow 0$ in $(A + \varepsilon I) \sigma (B + \varepsilon I)$ extends it to all $A, B \in \mathbb{M}_n^+$. $\blacksquare$

---

### Lemma 1.5 (Determinant Characterization for Operator Connections)
Let $\sigma$ be a nonzero Kubo–Ando operator connection with representing function $h : (0, \infty) \to (0, \infty)$.
1. If $h$ is **geometrically convex** on $(0, \infty)$, then for all $n \ge 1$ and all $A, B \in \mathbb{M}_n^+$,
   $$\det(A^\downarrow \sigma B^\downarrow) \;\le\; \det(A \sigma B) \;\le\; \det(A^\downarrow \sigma B^\uparrow).$$
2. If $h$ is **geometrically concave** on $(0, \infty)$, then for all $n \ge 1$ and all $A, B \in \mathbb{M}_n^+$,
   $$\det(A^\downarrow \sigma B^\uparrow) \;\le\; \det(A \sigma B) \;\le\; \det(A^\downarrow \sigma B^\downarrow).$$
3. Conversely, if *either* $\det(A \sigma B) \le \det(A^\downarrow \sigma B^\uparrow)$ *or* $\det(A \sigma B) \ge \det(A^\downarrow \sigma B^\downarrow)$ holds for all $A, B \in \mathbb{M}_2^{++}$ (even restricted to commuting diagonal matrices), then $h$ is geometrically convex on $(0, \infty)$. Dually, either reversed $2 \times 2$ determinant inequality forces $h$ to be geometrically concave.

**Proof.**
*(1)–(2)* By continuity from above (3.2), it suffices to prove the inequalities for $A, B \in \mathbb{M}_n^{++}$. Set $M := A^{-1/2} B A^{-1/2} \in \mathbb{M}_n^{++}$ with eigenvalues $\mu_1 \ge \dots \ge \mu_n > 0$. Then $\det(A \sigma B) = \det(A) \det(h(M))$, so
$$\log \det(A \sigma B) = \log \det(A) + \sum_{j=1}^n g(\log \mu_j), \qquad g(u) := \log h(e^u).$$
Apply Lemma 1.3 to $X = A^{-1}$ and $Y = B$. Because $\lambda^\downarrow(A^{-1}) = (a_n^{-1}, \dots, a_1^{-1})$, we have
- $\lambda^\downarrow(A^{-1}) \odot \lambda^\uparrow(B) = (b_n/a_n, \dots, b_1/a_1)$, the eigenvalues of $(A^\downarrow)^{-1} B^\downarrow$;
- $\lambda^\downarrow(A^{-1}) \odot \lambda^\downarrow(B) = (b_1/a_n, \dots, b_n/a_1)$, the eigenvalues of $(A^\downarrow)^{-1} B^\uparrow$.

Therefore Lemma 1.3 gives the exact majorization chain
$$\log \lambda\!\left((A^\downarrow)^{-1} B^\downarrow\right) \;\prec\; \log \lambda(A^{-1/2} B A^{-1/2}) \;\prec\; \log \lambda\!\left((A^\downarrow)^{-1} B^\uparrow\right).$$
If $h$ is geometrically convex, then $g$ is convex on $\mathbb{R}$, and Karamata's (Hardy–Littlewood–Pólya) majorization inequality gives
$$\sum_{j=1}^n g\!\left(\log \frac{b_j}{a_j}\right) \;\le\; \sum_{j=1}^n g(\log \mu_j) \;\le\; \sum_{j=1}^n g\!\left(\log \frac{b_{n+1-j}}{a_j}\right).$$
Adding $\log \det(A) = \sum_{j=1}^n \log a_j$ and exponentiating yields $\det(A^\downarrow \sigma B^\downarrow) \le \det(A \sigma B) \le \det(A^\downarrow \sigma B^\uparrow)$. If $h$ is geometrically concave, $g$ is concave and both inequalities reverse.

*(3)* Let $0 < x < y$ be arbitrary, and set $c := \sqrt{xy} > 0$ and $r := \sqrt{y/x} > 1$, so $c/r = x$ and $c r = y$.
- Taking $A = \operatorname{diag}(r, 1)$ and $B = \operatorname{diag}(c r, c)$ (so $A = A^\downarrow$, $B = B^\downarrow$, $B^\uparrow = \operatorname{diag}(c, c r)$):
  $$\det(A \sigma B) = r h(c)^2, \qquad \det(A^\downarrow \sigma B^\uparrow) = r h(c/r) h(c r) = r h(x) h(y).$$
  Thus $\det(A \sigma B) \le \det(A^\downarrow \sigma B^\uparrow)$ yields $h(\sqrt{xy})^2 \le h(x) h(y)$.
- Taking $A = \operatorname{diag}(r, 1)$ and $B = \operatorname{diag}(c, c r)$ (so $A = A^\downarrow$, $B = B^\uparrow$, $B^\downarrow = \operatorname{diag}(c r, c)$):
  $$\det(A \sigma B) = r h(x) h(y), \qquad \det(A^\downarrow \sigma B^\downarrow) = r h(c)^2.$$
  Thus $\det(A \sigma B) \ge \det(A^\downarrow \sigma B^\downarrow)$ again yields $h(\sqrt{xy})^2 \le h(x) h(y)$.

The concave converse is identical with reversed inequalities. $\blacksquare$

---

### Proposition 1.6 (Universal Weak Submajorization for Every Nonzero Kubo–Ando Connection; Hiai & Lim [11])
*(Attribution: Proved for all operator means on $\mathbb{M}_n^{++}$ by Hiai & Lim [11], Eq. (7.14) and Appendix B.1; positive rescaling and common-$\varepsilon I$ regularization extend it to every nonzero Kubo–Ando connection on $\mathbb{M}_n^+$. We include a self-contained proof below as a prerequisite for Lemma 4.3 and Theorem 3.)*
For **every** nonzero Kubo–Ando operator connection $\sigma$ (with no geometric convexity assumption) and all $A, B \in \mathbb{M}_n^+$,
$$A \sigma B \;\prec_w\; A^\downarrow \sigma B^\downarrow.$$
Consequently, $\|A \sigma B\| \le \|A^\downarrow \sigma B^\downarrow\|$ for every unitarily invariant norm $\|\cdot\|$ on $\mathbb{M}_n$.

**Proof.** By continuity from above (3.2), assume $A, B \in \mathbb{M}_n^{++}$. We first show $\operatorname{tr}(X \sigma Y) \le \operatorname{tr}(X^\downarrow \sigma Y^\downarrow)$ for all $X, Y \in \mathbb{M}_k^{++}$. For the parallel sum $X : Y = (X^{-1} + Y^{-1})^{-1}$, Lidskii–Wielandt majorization gives
$$X^{-1} + Y^{-1} \;\prec\; (X^{-1})^\downarrow + (Y^{-1})^\downarrow.$$
Because $t \mapsto t^{-1}$ is convex on $(0, \infty)$, Karamata's inequality implies
$$\operatorname{tr}(X : Y) = \operatorname{tr}\!\left((X^{-1} + Y^{-1})^{-1}\right) \;\le\; \operatorname{tr}\!\left(((X^{-1})^\downarrow + (Y^{-1})^\downarrow)^{-1}\right) = \sum_{j=1}^k \left(\lambda_{k+1-j}(X)^{-1} + \lambda_{k+1-j}(Y)^{-1}\right)^{-1} = \operatorname{tr}(X^\downarrow : Y^\downarrow).$$
Integrating against the Kubo–Ando representation $X \sigma Y = \alpha X + \beta Y + \int_{(0, \infty)} (1 + s) (X : s^{-1} Y)\, d\mu(s)$ (with $\alpha, \beta \ge 0$, $\mu \ge 0$) gives $\operatorname{tr}(X \sigma Y) \le \operatorname{tr}(X^\downarrow \sigma Y^\downarrow)$.

Now let $k \in \{1, \dots, n\}$ and let $U : \mathbb{C}^k \to \mathbb{C}^n$ be any isometry ($U^* U = I_k$). Applying Lemma 1.4, the trace bound above, Cauchy interlacing ($\lambda_j(U^* A U) \le \lambda_j(A)$ and $\lambda_j(U^* B U) \le \lambda_j(B)$ for $1 \le j \le k$), and monotonicity of scalar $\sigma$ in both arguments yields
$$\operatorname{tr}\!\left(U^*(A \sigma B)U\right) \;\le\; \operatorname{tr}\!\left((U^* A U) \sigma (U^* B U)\right) \;\le\; \sum_{j=1}^k \big(\lambda_j(U^* A U) \,\sigma\, \lambda_j(U^* B U)\big) \;\le\; \sum_{j=1}^k \big(\lambda_j(A) \,\sigma\, \lambda_j(B)\big) = \sum_{j=1}^k \lambda_j(A^\downarrow \sigma B^\downarrow).$$
Maximizing over all isometries $U : \mathbb{C}^k \to \mathbb{C}^n$ gives $\sum_{j=1}^k \lambda_j(A \sigma B) \le \sum_{j=1}^k \lambda_j(A^\downarrow \sigma B^\downarrow)$. $\blacksquare$

---

## Section 2. Complete Resolution of Conjecture (1.7)/(1.9) and Remark 3.8

### Theorem 1 (Exact Characterization of Bourin–Hiai Log-Supermajorization (1.7)/(1.9))
Let $\sigma$ be a nonzero Kubo–Ando operator connection with representing function $h : (0, \infty) \to (0, \infty)$, and let $\sigma^*$ be its adjoint connection ($h^*(t) = 1/h(1/t)$). The following five conditions are **equivalent**:
1. $h$ is **geometrically convex** on $(0, \infty)$.
2. For all $n \ge 1$ and all $A, B \in \mathbb{M}_n^+$,
   $$A^\downarrow \sigma B^\uparrow \;\prec_{w(\log)}\; A \sigma B \;\prec_{w(\log)}\; A^\downarrow \sigma B^\downarrow.$$
3. $\det(A \sigma B) \le \det(A^\downarrow \sigma B^\uparrow)$ for all $A, B \in \mathbb{M}_2^{++}$.
4. $\det(A \sigma B) \ge \det(A^\downarrow \sigma B^\downarrow)$ for all $A, B \in \mathbb{M}_2^{++}$.
5. For all $n \ge 1$ and all $A, B \in \mathbb{M}_n^+$, the adjoint connection $\sigma^*$ satisfies the dual weak log-majorization chain
   $$A^\downarrow \sigma^* B^\uparrow \;\prec_{w\text{-}\log}\; A \sigma^* B \;\prec_{w\text{-}\log}\; A^\downarrow \sigma^* B^\downarrow.$$

**Proof.** The implications $(2) \implies (3)$ and $(2) \implies (4)$ are immediate from $k = n = 2$, and $(3) \implies (1)$ and $(4) \implies (1)$ are Lemma 1.5(3). Moreover, $(2) \iff (5)$ follows immediately by matrix inversion on $\mathbb{M}_n^{++}$ (and continuity from above (3.2) on $\mathbb{M}_n^+$): for $A, B \in \mathbb{M}_n^{++}$, $(A \sigma B)^{-1} = A^{-1} \sigma^* B^{-1}$, $(A^\downarrow \sigma B^\uparrow)^{-1} = (A^{-1})^\uparrow \sigma^* (B^{-1})^\downarrow$ is isospectral to $(A^{-1})^\downarrow \sigma^* (B^{-1})^\uparrow$, and $(A^\downarrow \sigma B^\downarrow)^{-1} = (A^{-1})^\uparrow \sigma^* (B^{-1})^\uparrow$ is isospectral to $(A^{-1})^\downarrow \sigma^* (B^{-1})^\downarrow$; since $\lambda_{n+1-j}(M)^{-1} = \lambda_j(M^{-1})$, log-supermajorization reverses into weak log-majorization under inversion.

It remains to prove $(1) \implies (2)$. By continuity from above (3.2) (noting that $(A + \varepsilon I)^\downarrow = A^\downarrow + \varepsilon I$ and $(B + \varepsilon I)^{\uparrow/\downarrow} = B^{\uparrow/\downarrow} + \varepsilon I$), we may assume $A, B \in \mathbb{M}_n^{++}$. Let $a_1 \ge \dots \ge a_n > 0$ and $b_1 \ge \dots \ge b_n > 0$ be the eigenvalues of $A$ and $B$, with orthonormal eigenbases $\{u_1, \dots, u_n\}$ and $\{v_1, \dots, v_n\}$. Fix any $k \in \{1, \dots, n\}$.

**Part I: Proof of the left-hand log-supermajorization $A^\downarrow \sigma B^\uparrow \prec_{w(\log)} A \sigma B$.**
We must show
$$\prod_{j=1}^k \lambda_{n+1-j}(A \sigma B) \;\le\; \prod_{j=1}^k \lambda_{n+1-j}(A^\downarrow \sigma B^\uparrow).$$
The eigenvalues of $A^\downarrow \sigma B^\uparrow$ are the multiset $\{a_i \sigma b_{n+1-i} : 1 \le i \le n\}$. Let $I = \{i_1 < i_2 < \dots < i_k\} \subseteq \{1, \dots, n\}$ be the $k$ indices attaining the $k$ smallest values of $a_i \sigma b_{n+1-i}$, so
$$\prod_{j=1}^k \lambda_{n+1-j}(A^\downarrow \sigma B^\uparrow) = \prod_{m=1}^k \left(a_{i_m} \sigma b_{n+1-i_m}\right).$$
Define the complete descending flags $E_r := \operatorname{span}\{u_r, \dots, u_n\}$ and $F_s := \operatorname{span}\{v_s, \dots, v_n\}$ ($\dim E_r = \dim F_r = n - r + 1$). By Lemma 1.2, there exists a $k$-dimensional subspace $V \subseteq \mathbb{C}^n$ such that for every $m = 1, \dots, k$,
$$\dim(V \cap E_{i_m}) \ge k - m + 1 \qquad \text{and} \qquad \dim(V \cap F_{n+1-i_m}) \ge m.$$
Let $U : \mathbb{C}^k \to \mathbb{C}^n$ be an isometry with range $V$, and set $A_U := U^* A U, B_U := U^* B U \in \mathbb{M}_k^{++}$. For every unit vector $w \in E_{i_m}$, $\langle w, A w \rangle \le a_{i_m}$; hence Courant–Fischer yields
$$\lambda_m(A_U) = \min_{\substack{W \subseteq V \\ \dim W = k - m + 1}} \max_{\substack{w \in W \\ \|w\|=1}} \langle w, A w \rangle \;\le\; a_{i_m} \qquad (1 \le m \le k).$$
Likewise, for every unit vector $w \in F_{n+1-i_m}$, $\langle w, B w \rangle \le b_{n+1-i_m}$; hence Courant–Fischer yields
$$\lambda_{k+1-m}(B_U) = \min_{\substack{W \subseteq V \\ \dim W = m}} \max_{\substack{w \in W \\ \|w\|=1}} \langle w, B w \rangle \;\le\; b_{n+1-i_m} \qquad (1 \le m \le k).$$
Now chain Poincaré's $k$-th compound inequality, Lemma 1.4 (with Loewner monotonicity of $\det$), Lemma 1.5(1) on $\mathbb{M}_k^{++}$, and monotonicity of scalar $\sigma$ in both arguments:
$$\begin{aligned}
\prod_{j=1}^k \lambda_{n+1-j}(A \sigma B) &\;\le\; \det\!\left(U^*(A \sigma B) U\right) \\
&\;\le\; \det(A_U \sigma B_U) \\
&\;\le\; \det\!\left(A_U^\downarrow \sigma B_U^\uparrow\right) = \prod_{m=1}^k \left(\lambda_m(A_U) \,\sigma\, \lambda_{k+1-m}(B_U)\right) \\
&\;\le\; \prod_{m=1}^k \left(a_{i_m} \sigma b_{n+1-i_m}\right) = \prod_{j=1}^k \lambda_{n+1-j}(A^\downarrow \sigma B^\uparrow).
\end{aligned}$$

**Part II: Proof of the right-hand log-supermajorization $A \sigma B \prec_{w(\log)} A^\downarrow \sigma B^\downarrow$.**
Set $X := A^{-1} \in \mathbb{M}_n^{++}$ and $Y := B^{-1} \in \mathbb{M}_n^{++}$. As noted above, the adjoint representing function $h^*(t) = 1/h(1/t)$ is operator monotone and geometrically **concave** on $(0, \infty)$, and $(A \sigma B)^{-1} = X \sigma^* Y$. Let $U : \mathbb{C}^k \to \mathbb{C}^n$ be any isometry ($U^* U = I_k$), and set $X_U := U^* X U, Y_U := U^* Y U \in \mathbb{M}_k^{++}$. Applying Lemma 1.4 to $\sigma^*$, Loewner monotonicity of $\det$, Lemma 1.5(2) to the geometrically concave connection $\sigma^*$ on $\mathbb{M}_k^{++}$, Cauchy interlacing ($\lambda_j(X_U) \le \lambda_j(X)$ and $\lambda_j(Y_U) \le \lambda_j(Y)$), and monotonicity of scalar $\sigma^*$ in both arguments gives
$$\begin{aligned}
\det\!\left(U^*(X \sigma^* Y) U\right) &\;\le\; \det(X_U \sigma^* Y_U) \\
&\;\le\; \det\!\left(X_U^\downarrow \sigma^* Y_U^\downarrow\right) = \prod_{j=1}^k \left(\lambda_j(X_U) \,\sigma^*\, \lambda_j(Y_U)\right) \\
&\;\le\; \prod_{j=1}^k \left(\lambda_j(X) \,\sigma^*\, \lambda_j(Y)\right).
\end{aligned}$$
Taking the maximum over all isometries $U : \mathbb{C}^k \to \mathbb{C}^n$ yields
$$\prod_{j=1}^k \lambda_j(X \sigma^* Y) \;\le\; \prod_{j=1}^k \left(\lambda_j(X) \,\sigma^*\, \lambda_j(Y)\right).$$
Since $\lambda_j(X) = a_{n+1-j}^{-1}$, $\lambda_j(Y) = b_{n+1-j}^{-1}$, and $\lambda_j(X \sigma^* Y) = \lambda_{n+1-j}(A \sigma B)^{-1}$, taking reciprocals yields
$$\prod_{j=1}^k \lambda_{n+1-j}(A \sigma B) \;\ge\; \prod_{j=1}^k \left(a_{n+1-j} \sigma b_{n+1-j}\right) = \prod_{j=1}^k \lambda_{n+1-j}(A^\downarrow \sigma B^\downarrow),$$
where the final equality holds because $j \mapsto a_j \sigma b_j$ is decreasing in $j$. This establishes $(1) \implies (2)$ and completes the proof of Theorem 1. $\blacksquare$

---

### Corollary 1.1 (Two-Sided Log-Majorization for Weighted Geometric Means)
*(Attribution: This corollary also follows directly from Zhou [13], Corollary 24, eq. (86), which writes $\log(A \#_\alpha B)$ as a sum of unitary conjugates of $(1 - \alpha)\log A$ and $\alpha \log B$, yielding both comparators via additive Lidskii bounds and $\varepsilon I$-regularization.)*
For every $\alpha \in [0, 1]$, every $n \ge 1$, and all $A, B \in \mathbb{M}_n^+$,
$$A^\downarrow \#_\alpha B^\uparrow \;\prec_{(\log)}\; A \#_\alpha B \;\prec_{(\log)}\; A^\downarrow \#_\alpha B^\downarrow.$$

**Proof.** The representing function $h(t) = t^\alpha$ is both geometrically convex and geometrically concave, with $\#_\alpha^* = \#_\alpha$. By Theorem 1(5), $A^\downarrow \#_\alpha B^\uparrow \prec_{w\text{-}\log} A \#_\alpha B \prec_{w\text{-}\log} A^\downarrow \#_\alpha B^\downarrow$, and for $A, B \in \mathbb{M}_n^{++}$ all three determinants equal $(\det A)^{1-\alpha} (\det B)^\alpha$ (extending by continuity from above to $\mathbb{M}_n^+$). $\blacksquare$

*Remark on prior partial results for Theorem 1.* For binary Lim–Pálfia / weighted Kubo–Ando operator power means (including $\sigma_{2/3}$), the **right-hand (aligned) half** of Theorem 1(2) and its negative-order dual were independently established by Tomamichel [12] (Eq. (8), Theorem 5.1, and Theorem 1.2). Neither [12] nor [13] addresses the opposite-order (left-hand) log-supermajorization for general geometrically convex connections, the full equivalence in Theorem 1, or the general doubly concave $f$ derived anti-norm extension in Theorem 3.

---

## Section 3. Complete Resolution of Remark 3.4(i)–(ii)

### Theorem 2 (Exact Characterization of Generalized $k$-Tail and $k$-Head Minkowski Inequalities)
*(Prior-art note: The sufficiency directions below also follow directly from the full-determinant Minkowski inequalities $\det(A \sigma B)^{1/n} \ge (\det A)^{1/n} \sigma (\det B)^{1/n}$ and their geometrically concave dual in Bourin & Hiai [1], Corollary 3.2 and Hiai & Lim [11], Lemma 7.8, by applying the geometrically concave determinant Minkowski bound on a top-$k$ eigenspace of $A \sigma B$ via Lemma 1.4 and Cauchy interlacing for (2), and taking adjoint inverses for (1). Below we deduce both directly from Theorem 1 and supply the sharp $2 \times 2$ necessity converse completing the characterization.)*
Let $\sigma$ be a nonzero Kubo–Ando operator connection with representing function $h : (0, \infty) \to (0, \infty)$.
1. The $k$-tail Minkowski inequality
   $$\Delta_k(A \sigma B) := \left(\prod_{j=n+1-k}^n \lambda_j(A \sigma B)\right)^{1/k} \;\ge\; \Delta_k(A) \,\sigma\, \Delta_k(B)$$
   holds for all $n \ge 1$, $k \in \{1, \dots, n\}$, and $A, B \in \mathbb{M}_n^+$ **if and only if** $h$ is **geometrically convex** on $(0, \infty)$.
2. The dual $k$-head inequality
   $$\left(\prod_{j=1}^k \lambda_j(A \sigma B)\right)^{1/k} \;\le\; \left(\prod_{j=1}^k \lambda_j(A)\right)^{1/k} \,\sigma\, \left(\prod_{j=1}^k \lambda_j(B)\right)^{1/k}$$
   holds for all $n \ge 1$, $k \in \{1, \dots, n\}$, and $A, B \in \mathbb{M}_n^+$ **if and only if** $h$ is **geometrically concave** on $(0, \infty)$.

**Proof.**
*(1, Sufficiency)* Assume $h$ is geometrically convex. By continuity from above (3.2), assume $A, B \in \mathbb{M}_n^{++}$ with eigenvalues $a_1 \ge \dots \ge a_n > 0$ and $b_1 \ge \dots \ge b_n > 0$. By Theorem 1(2),
$$\Delta_k(A \sigma B) \;\ge\; \left(\prod_{j=n+1-k}^n (a_j \sigma b_j)\right)^{1/k} = \Delta_k(A) \cdot \exp\!\left(\frac{1}{k} \sum_{j=n+1-k}^n \log h\!\left(\frac{b_j}{a_j}\right)\right).$$
Since $u \mapsto \log h(e^u)$ is convex on $\mathbb{R}$, Jensen's inequality gives
$$\frac{1}{k} \sum_{j=n+1-k}^n \log h\!\left(\frac{b_j}{a_j}\right) \;\ge\; \log h\!\left(\left(\prod_{j=n+1-k}^n \frac{b_j}{a_j}\right)^{1/k}\right) = \log h\!\left(\frac{\Delta_k(B)}{\Delta_k(A)}\right).$$
Exponentiating and multiplying by $\Delta_k(A)$ yields $\Delta_k(A \sigma B) \ge \Delta_k(A) \,\sigma\, \Delta_k(B)$.

*(1, Necessity)* Take $n = k = 2$, $A = I_2$, and $B = \operatorname{diag}(x, y)$ with $x, y > 0$. Then $\Delta_2(A \sigma B) = \sqrt{h(x) h(y)}$ while $\Delta_2(A) \,\sigma\, \Delta_2(B) = h(\sqrt{xy})$. Thus $\Delta_2(A \sigma B) \ge \Delta_2(A) \,\sigma\, \Delta_2(B)$ forces $h(\sqrt{xy}) \le \sqrt{h(x) h(y)}$.

*(2)* Replace $\sigma$ by its adjoint $\sigma^*$ (which is geometrically convex iff $\sigma$ is geometrically concave) and apply (1) to $(A^{-1}, B^{-1})$ on $\mathbb{M}_n^{++}$, taking reciprocals and extending to $\mathbb{M}_n^+$ by continuity from above. Necessity follows identically from $A = I_2, B = \operatorname{diag}(x, y)$ at $n = k = 2$. $\blacksquare$

---

## Section 4. Complete Resolution of the Section 4 Open Problem (Generalization of Theorem 4.7)

We first prove three elementary scalar and majorization lemmas.

### Lemma 4.1 (Scalar Doubly-Concave Inequality for Geometrically Convex Means)
Let $\Omega \subset [0, \infty)$ be an interval, let $f : \Omega \to [0, \infty)$ be doubly concave (continuous, concave, and geometrically concave on $\Omega$), and let $\sigma$ be a Kubo–Ando operator mean ($h(1) = 1$) with geometrically convex representing function $h$. Then for all $a, b \in \Omega$,
$$f(a \sigma b) \;\ge\; f(a) \,\sigma\, f(b).$$

**Proof.** Since $f$ is continuous on $\Omega$ and $(u, v) \mapsto u \sigma v$ is jointly continuous on $[0, \infty)^2$ (with $u \sigma 0 = u h(0^+)$ and $0 \sigma v = v h'(\infty)$), we may assume $a, b \in \Omega^\circ$ (so $a, b > 0$) and $f \not\equiv 0$ (hence $f > 0$ on $\Omega^\circ$). If $a = b$, then $a \sigma a = a$ and equality holds. Assume $a \neq b$, and set $s := b/a \neq 1$ and $r := f(b)/f(a) > 0$. Because $h$ is concave and non-decreasing with $h(1) = 1$, $h(s)$ lies strictly between $1$ and $s$ (or equals one endpoint when $h \equiv 1$ or $h(t) = t$, where equality is immediate). We partition all values of $r > 0$ into two exhaustive cases:

- **Case 1 ($r$ lies in the closed interval between $1$ and $s$):**
  Set $\theta := \frac{\log h(s)}{\log s} \in [0, 1]$, so $a \sigma b = a h(s) = a^{1-\theta} b^\theta$. By geometric concavity of $f$,
  $$f(a \sigma b) = f(a^{1-\theta} b^\theta) \;\ge\; f(a)^{1-\theta} f(b)^\theta = f(a) r^\theta.$$
  If $r = 1$, then $h(r) = h(1) = 1 = r^\theta$ immediately. Otherwise $r \neq 1$; let $\phi(u) := \log h(e^u)$. Since $\phi$ is convex on $\mathbb{R}$ with $\phi(0) = 0$, the secant slope $u \mapsto \phi(u)/u$ is non-decreasing on $\mathbb{R} \setminus \{0\}$.
  - If $1 < r \le s$: $\frac{\phi(\log r)}{\log r} \le \frac{\phi(\log s)}{\log s} = \theta$, and multiplying by $\log r > 0$ gives $\phi(\log r) \le \theta \log r$, i.e. $h(r) \le r^\theta$.
  - If $s \le r < 1$: $\frac{\phi(\log r)}{\log r} \ge \frac{\phi(\log s)}{\log s} = \theta$, and multiplying by $\log r < 0$ reverses the inequality to give $\phi(\log r) \le \theta \log r$, i.e. $h(r) \le r^\theta$.
  Hence $f(a \sigma b) \ge f(a) r^\theta \ge f(a) h(r) = f(a) \,\sigma\, f(b)$ in all subcases.

- **Case 2 ($r$ lies outside the open interval between $1$ and $s$):**
  Set $\lambda := \frac{h(s) - 1}{s - 1} \in [0, 1]$, so $a \sigma b = (1 - \lambda) a + \lambda b$. By ordinary concavity of $f$,
  $$f(a \sigma b) \;\ge\; (1 - \lambda) f(a) + \lambda f(b) = f(a)\big(1 + \lambda(r - 1)\big).$$
  Since $h$ is concave on $(0, \infty)$ with $h(1) = 1$, the secant slope $t \mapsto \frac{h(t) - 1}{t - 1}$ is non-increasing on $(0, \infty) \setminus \{1\}$.
  - If $r < 1 < s$ or $r < s < 1$: then $r < s$, so $\frac{h(r) - 1}{r - 1} \ge \frac{h(s) - 1}{s - 1} = \lambda$; multiplying by $r - 1 < 0$ gives $h(r) - 1 \le \lambda(r - 1)$.
  - If $1 < s < r$ or $s < 1 < r$: then $r > s$, so $\frac{h(r) - 1}{r - 1} \le \frac{h(s) - 1}{s - 1} = \lambda$; multiplying by $r - 1 > 0$ gives $h(r) - 1 \le \lambda(r - 1)$.
  Hence $h(r) \le 1 + \lambda(r - 1)$ in all subcases, so $f(a \sigma b) \ge f(a)(1 + \lambda(r - 1)) \ge f(a) h(r) = f(a) \,\sigma\, f(b)$. $\blacksquare$

---

### Lemma 4.2 (Derived Anti-Norm Minkowski Inequality for All $r > 0$)
Let $\sigma$ be a Kubo–Ando operator connection with geometrically convex representing function $h$, let $\Phi$ be any symmetric gauge function on $\mathbb{R}^n$, and let $r > 0$. For all $a, b \in (0, \infty)^n$,
$$\Phi\!\left((a \sigma b)^{-r}\right)^{-1/r} \;\ge\; \Phi(a^{-r})^{-1/r} \,\sigma\, \Phi(b^{-r})^{-1/r}.$$

**Proof.** Let $h^*(x) := 1/h(1/x)$ be the adjoint representing function. Because $h$ is positive, operator monotone, and geometrically convex on $(0, \infty)$, $h^*$ is positive, $C^\infty$, concave, non-decreasing, and geometrically concave on $(0, \infty)$. Define
$$\psi_r(t) := \big(h^*(t^{1/r})\big)^r, \qquad t > 0.$$
We prove that $\psi_r$ is **concave** on $(0, \infty)$ for **every** $r > 0$. Writing $x := t^{1/r} > 0$, the chain rule gives
$$\psi_r'(t) = r \big(h^*(x)\big)^{r-1} (h^*)'(x) \cdot \frac{1}{r} x^{1 - r} = \left(\frac{h^*(x)}{x}\right)^{r-1} (h^*)'(x) = \left(\frac{x (h^*)'(x)}{h^*(x)}\right)^{1-r} \big((h^*)'(x)\big)^r.$$
- If $r \ge 1$: because $h^*$ is positive and concave on $(0, \infty)$, both $x \mapsto h^*(x)/x$ and $x \mapsto (h^*)'(x)$ are non-negative and non-increasing on $(0, \infty)$. Since $r - 1 \ge 0$, their product $(h^*(x)/x)^{r-1} (h^*)'(x)$ is non-increasing.
- If $0 < r < 1$: because $h^*$ is geometrically concave, $x \mapsto x (h^*)'(x)/h^*(x) = \frac{d}{du}\log h^*(e^u)\big|_{u = \log x}$ is non-negative and non-increasing, and $(h^*)'(x)$ is non-negative and non-increasing. Since $1 - r > 0$ and $r > 0$, their product is non-increasing.

Thus $\psi_r'$ is non-increasing on $(0, \infty)$, so $\psi_r$ is concave for all $r > 0$. Its perspective
$$F(u, v) := u \, \psi_r(v/u) = \big(u^{-1/r} \,\sigma\, v^{-1/r}\big)^{-r} \qquad (u, v > 0)$$
is therefore jointly concave, positively homogeneous (hence superadditive), and non-decreasing in both $(u, v)$. Because $\psi_r$ is positive, non-decreasing, and concave on $(0, \infty)$, the limits $\psi_r(0^+) := \lim_{t \downarrow 0} \psi_r(t) \in [0, \infty)$ and $\psi_r'(\infty) := \lim_{t \to \infty} \psi_r(t)/t \in [0, \infty)$ exist and are finite; extending $F$ continuously to $[0, \infty)^2$ by setting $F(0, 0) := 0$, $F(u, 0) := u \psi_r(0^+)$, and $F(0, v) := v \psi_r'(\infty)$ preserves joint concavity, positive homogeneity (so $F(w u, w v) = w F(u, v)$ holds for all $w \ge 0$, including $w = 0$), superadditivity, and coordinatewise monotonicity on $[0, \infty)^2$.

Now set $u_i := a_i^{-r}$ and $v_i := b_i^{-r}$ ($1 \le i \le n$), so $(a_i \sigma b_i)^{-r} = F(u_i, v_i)$. Using the dual gauge representation $\Phi(z) = \sup\{\sum_{i=1}^n w_i z_i : w \in [0, \infty)^n, \, \Phi'(w) = 1\}$, for every $w \ge 0$ with $\Phi'(w) = 1$ we obtain
$$\sum_{i=1}^n w_i (a_i \sigma b_i)^{-r} = \sum_{i=1}^n F(w_i u_i, w_i v_i) \;\le\; F\!\left(\sum_{i=1}^n w_i u_i,\; \sum_{i=1}^n w_i v_i\right) \;\le\; F(\Phi(u), \Phi(v)) = \left(\Phi(u)^{-1/r} \,\sigma\, \Phi(v)^{-1/r}\right)^{-r}.$$
Taking the supremum over $w$ and raising both sides to the power $-1/r$ yields the stated inequality. $\blacksquare$

---

### Lemma 4.3 (Doubly-Concave Log-Supermajorization Preservation under Two-Sided Weak Majorization)
Let $\Omega \subset (0, \infty)$ be an interval, let $x, y \in \Omega^n$ satisfy **both** $x \prec_{w(\log)} y$ and $x \prec_w y$, and let $f : \Omega \to (0, \infty)$ be any doubly concave function (monotone or unimodal). Then
$$f(x) \;\prec_{w(\log)}\; f(y).$$

**Proof.** Let $y_1 \ge \dots \ge y_n$ be the decreasing rearrangement of $y$. Restrict $f$ to the compact spectral interval
$$I := \left[\min_{1 \le j \le n} \min(x_j, y_j),\; \max_{1 \le j \le n} \max(x_j, y_j)\right] \subseteq \Omega \subset (0, \infty).$$
Because $f$ is continuous and concave on the compact interval $I$, it attains its finite maximum $M := \max_{t \in I} f(t) \in (0, \infty)$ at some point $m \in I$, and $f$ is non-decreasing on $I \cap (-\infty, m]$ and non-increasing on $I \cap [m, \infty)$. Split $f|_I = \min(f_+, f_-)$ on $I$ via
$$f_+(t) := \begin{cases} f(t) & t \in I,\; t \le m, \\ M & t \in I,\; t > m, \end{cases} \qquad f_-(t) := \begin{cases} M & t \in I,\; t < m, \\ f(t) & t \in I,\; t \ge m. \end{cases}$$
Then $f_+, f_- : I \to (0, \infty)$ are finite everywhere on $I$, $f_+$ is non-decreasing and geometrically concave on $I$ (since $\log f_+(e^u) = \log f(e^u)$ for $u \le \log m$ and constant $\log M = \max_{v \in \log I} \log f(e^v)$ for $u > \log m$, preserving concavity and monotonicity on $\log I$), $f_-$ is non-increasing and concave (hence log-concave) on $I$, and $f(t) = \min(f_+(t), f_-(t))$ for all $t \in I$.

We must prove $-\log f(x) \prec_w -\log f(y)$, i.e., for every $k \in \{1, \dots, n\}$ and every $k$-element subset $S \subseteq \{1, \dots, n\}$,
$$\sum_{j \in S} \big(-\log f(x_j)\big) \;\le\; \sum_{r=1}^k \big(-\log f(y)\big)_r^\downarrow.$$
Partition $S = S_+ \sqcup S_-$ with $S_+ := \{j \in S : x_j \le m\}$ ($|S_+| = k_+$) and $S_- := \{j \in S : x_j > m\}$ ($|S_-| = k_-$), so $k_+ + k_- = k \le n$.
- **Lower branch ($S_+$):** The function $\phi_+(u) := -\log f_+(e^{-u})$ is **non-decreasing and convex** on $-\log I$ (which contains all $-\log x_j$ and $-\log y_j$). Because $x \prec_{w(\log)} y$ means $-\log x \prec_w -\log y$, Weyl–Hardy–Littlewood–Pólya weak submajorization for increasing convex functions yields $\phi_+(-\log x) \prec_w \phi_+(-\log y)$. Since the $k_+$ largest entries of $\phi_+(-\log y)$ occur at the $k_+$ smallest entries $y_n, \dots, y_{n-k_++1}$,
  $$\sum_{j \in S_+} \big(-\log f(x_j)\big) = \sum_{j \in S_+} \phi_+(-\log x_j) \;\le\; \sum_{r=1}^{k_+} \big(-\log f_+(y_{n+1-r})\big) \;\le\; \sum_{r=1}^{k_+} \big(-\log f(y_{n+1-r})\big).$$
- **Upper branch ($S_-$):** The function $\phi_-(t) := -\log f_-(t)$ is **non-decreasing and convex** on $I$ (which contains all $x_j$ and $y_j$). Because $x \prec_w y$, weak submajorization for increasing convex functions yields $\phi_-(x) \prec_w \phi_-(y)$. Since the $k_-$ largest entries of $\phi_-(y)$ occur at the $k_-$ largest entries $y_1, \dots, y_{k_-}$,
  $$\sum_{j \in S_-} \big(-\log f(x_j)\big) = \sum_{j \in S_-} \phi_-(x_j) \;\le\; \sum_{r=1}^{k_-} \big(-\log f_-(y_r)\big) \;\le\; \sum_{r=1}^{k_-} \big(-\log f(y_r)\big).$$

Because $k_+ + k_- = k \le n$, the index sets $\{1, \dots, k_-\}$ and $\{n - k_+ + 1, \dots, n\}$ are **disjoint** inside $\{1, \dots, n\}$. Summing the two bounds gives
$$\sum_{j \in S} \big(-\log f(x_j)\big) \;\le\; \sum_{r=1}^{k_-} \big(-\log f(y_r)\big) + \sum_{r=1}^{k_+} \big(-\log f(y_{n+1-r})\big) \;\le\; \sum_{r=1}^k \big(-\log f(y)\big)_r^\downarrow.$$
Thus $-\log f(x) \prec_w -\log f(y)$, i.e. $f(x) \prec_{w(\log)} f(y)$. $\blacksquare$

---

### Theorem 3 (Complete Generalization of Bourin–Hiai Theorem 4.7 and Corollary 4.8)
Let $\sigma$ be a Kubo–Ando operator mean ($h(1) = 1$) whose representing function $h$ is **geometrically convex** on $(0, \infty)$. Then for every doubly concave function $f : \Omega \to [0, \infty)$ on any interval $\Omega \subset [0, \infty)$, every derived symmetric anti-norm $\|\cdot\|_!$ on $\mathbb{M}_n^+$, and all $A, B \in \mathbb{M}_n\{\Omega\}$,
$$\|f(A \sigma B)\|_! \;\ge\; \|f(A^\downarrow \sigma B^\downarrow)\|_! \;\ge\; \|f(A)\|_! \,\sigma\, \|f(B)\|_!$$
and in particular, for all $k = 1, \dots, n$,
$$\Delta_k(f(A \sigma B)) \;\ge\; \Delta_k(f(A)) \,\sigma\, \Delta_k(f(B)).$$
Conversely, if $\|A \sigma B\|_! \ge \|A\|_! \,\sigma\, \|B\|_!$ holds for every derived symmetric anti-norm $\|\cdot\|_!$ on $\mathbb{M}_2^{++}$ (in particular for the normalized negative Schatten anti-norms $\|X\|_{-r, 2} := \big(\frac{1}{2}\operatorname{tr}(X^{-r})\big)^{-1/r}$ for all $r > 0$), then $h$ is geometrically convex on $(0, \infty)$.

**Proof.** If $f \equiv 0$ or $\Omega$ is a singleton, the statement is trivial. Assume $f \not\equiv 0$ and $\Omega^\circ \neq \emptyset$, so $f > 0$ on $\Omega^\circ$. First suppose the spectra of $A$ and $B$ lie in $\Omega^\circ \subset (0, \infty)$. Since $\sigma$ is monotone and $h(1) = 1$, the spectra of $A \sigma B$ and $A^\downarrow \sigma B^\downarrow$ also lie in $\Omega^\circ$.
1. By Theorem 1(2) and Proposition 1.6, $A \sigma B \prec_{w(\log)} A^\downarrow \sigma B^\downarrow$ and $A \sigma B \prec_w A^\downarrow \sigma B^\downarrow$.
2. By Lemma 4.3, $f(A \sigma B) \prec_{w(\log)} f(A^\downarrow \sigma B^\downarrow)$.
3. By Bourin & Hiai's Lemma 4.10 (for $\|X\|_! = \|X^{-r}\|^{-1/r}$, $X \prec_{w(\log)} Y \implies X^{-r} \prec_{w\text{-}\log} Y^{-r} \implies X^{-r} \prec_w Y^{-r} \implies \|X^{-r}\| \le \|Y^{-r}\| \implies \|X\|_! \ge \|Y\|_!$),
   $$\|f(A \sigma B)\|_! \;\ge\; \|f(A^\downarrow \sigma B^\downarrow)\|_!.$$
4. By Lemma 4.1 applied entrywise to the diagonal matrices $A^\downarrow, B^\downarrow$, we have $f(A^\downarrow \sigma B^\downarrow) \ge f(A^\downarrow) \,\sigma\, f(B^\downarrow)$. Since derived anti-norms are monotone and permutation-invariant, Lemma 4.2 gives
   $$\|f(A^\downarrow \sigma B^\downarrow)\|_! \;\ge\; \|f(A^\downarrow) \,\sigma\, f(B^\downarrow)\|_! \;\ge\; \|f(A^\downarrow)\|_! \,\sigma\, \|f(B^\downarrow)\|_! = \|f(A)\|_! \,\sigma\, \|f(B)\|_!.$$

For general $A, B \in \mathbb{M}_n\{\Omega\}$ (possibly with eigenvalues on $\partial \Omega$, including $0 \in \Omega$), fix an interior point $x_0 \in \Omega^\circ$ and define $A_t := (1 - t) A + t x_0 I$ and $B_t := (1 - t) B + t x_0 I$ for $t \in (0, 1)$. Then $A_t, B_t \in \mathbb{M}_n\{\Omega^\circ\}$ and by positive homogeneity of $\sigma$,
$$A_t \sigma B_t = (1 - t)\left[\left(A + \frac{t}{1-t} x_0 I\right) \sigma \left(B + \frac{t}{1-t} x_0 I\right)\right] \;\xrightarrow{t \downarrow 0}\; A \sigma B$$
by Kubo–Ando continuity from above (3.2), and likewise $A_t^\downarrow \sigma B_t^\downarrow \to A^\downarrow \sigma B^\downarrow$. Because $f$ is continuous on $\Omega$, every derived anti-norm $\|\cdot\|_!$ is continuous on $\mathbb{M}_n^+$ (Bourin & Hiai, Proposition 4.6), and scalar $(u, v) \mapsto u \sigma v$ is jointly continuous on $[0, \infty)^2$, letting $t \downarrow 0$ yields the inequality for all $A, B \in \mathbb{M}_n\{\Omega\}$.

Finally, taking the normalized derived anti-norms $\|X\|_{-r, k} := \left(\frac{1}{k} \sum_{j=1}^k \lambda_{n+1-j}(X)^{-r}\right)^{-1/r}$ ($r > 0$; Bourin & Hiai, Proposition 4.6 and eq. (4.1)) and letting $r \downarrow 0$ yields $\Delta_k(f(A \sigma B)) \ge \Delta_k(f(A)) \,\sigma\, \Delta_k(f(B))$ for every $k = 1, \dots, n$. Note that for $n > 1$, $\det^{1/n}$ is the $r \downarrow 0$ limit of the derived anti-norms $\|\cdot\|_{-r, n}$ rather than a fixed-exponent $r > 0$ derived anti-norm itself (a fixed-$r$ representation would force the underlying symmetric norm on $\mathbb{M}_n^{++}$ to agree with $\det^{1/n}$, violating subadditivity). Accordingly, for the converse: if $\|A \sigma B\|_{-r, 2} \ge \|A\|_{-r, 2} \,\sigma\, \|B\|_{-r, 2}$ holds on $\mathbb{M}_2^{++}$ for all sufficiently small $r > 0$, then letting $r \downarrow 0$ gives $\det(A \sigma B)^{1/2} \ge \det(A)^{1/2} \,\sigma\, \det(B)^{1/2}$ on $\mathbb{M}_2^{++}$, which by Theorem 2(1) forces $h$ to be geometrically convex on $(0, \infty)$. $\blacksquare$

---

## Section 5. Sharp Phase Transition, Non-Geodesic Witnesses, and Exact Rational Negative Controls

### Theorem 4 (Exact Phase Boundary for $\sigma_\theta = \theta \nabla + (1 - \theta)!$ and Non-Geodesic Realizations)
1. For $\theta \in [0, 1]$, let $\sigma_\theta := \theta \nabla + (1 - \theta)!$ with representing function $h_\theta(t) = \theta \frac{1 + t}{2} + (1 - \theta) \frac{2t}{1 + t}$. Then:
   - $h_\theta$ is **geometrically convex** on $(0, \infty)$ **if and only if** $\theta \in [1/2, 1]$.
   - For every $\theta \in [1/2, 1)$, $\sigma_\theta$ is **non-geodesic** (does not admit Bourin & Hiai's integral representation (3.13)), yet satisfies Theorems 1, 2(1), and 3.
   - For every $\theta \in [0, 1/2)$, $\sigma_\theta$ violates both sides of (1.7), (R3.4i), and Theorem 4.7 on explicit rational $2 \times 2$ matrices (both commuting and non-commuting).
2. For the non-geodesic operator $p$-mean $\sigma_{2/3}$ ($p = 2/3$, $p^{-1} = 3/2 \notin \mathbb{N}$, Bourin & Hiai Example 3.11), choosing $A = P^2$ and $B = P S^3 P$ where $S$ has eigenvalues $s_i \in \{1, 7, 41\}$ solving the Pell equation $1 + s_i^2 = 2 r_i^2$ ($(r_1, r_2, r_3) = (1, 5, 29)$) yields $A \sigma_{2/3} B = P R^3 P \in \mathbb{M}_3(\mathbb{Q})^{++}$ in exact rational arithmetic, illustrating Theorems 1–3 strictly outside the geodesic class.

**Proof.**
Write $t = e^u$ ($u \in \mathbb{R}$) and $c := \cosh(u/2) \ge 1$. Then
$$h_\theta(e^u) = e^{u/2} \left(\theta c + \frac{1 - \theta}{c}\right) = e^{u/2} \frac{\theta c^2 + (1 - \theta)}{c}.$$
Differentiating $\phi_\theta(u) := \log h_\theta(e^u) = \frac{u}{2} + \log(\theta c^2 + 1 - \theta) - \log c$ gives
$$\phi_\theta'(u) = \frac{1}{2} + \frac{\sinh(u/2)}{2 c} \cdot \frac{\theta c^2 - (1 - \theta)}{\theta c^2 + (1 - \theta)} = \frac{1}{2} + \frac{1}{2} \tanh(u/2) \cdot \frac{\theta c^2 - (1 - \theta)}{\theta c^2 + (1 - \theta)}.$$
At $u = 0$ ($c = 1$), a second differentiation gives
$$\phi_\theta''(0) = \frac{2\theta - 1}{4}.$$
- If $\theta < 1/2$, then $\phi_\theta''(0) < 0$, so $h_\theta$ is **not** geometrically convex. Explicitly, for any $r > 1$, set $w := (r - 1)^2 / r > 0$ (so $r + r^{-1} = w + 2$ and $r + 2 + r^{-1} = w + 4$). Since $h_\theta(r) = \frac{\theta(r + 1)^2 + 4(1 - \theta) r}{2(r + 1)} = \frac{\theta(r + 1) + 4(1 - \theta) r/(r + 1)}{2}$ and $h_\theta(1/r) = h_\theta(r)/r$, we obtain the exact rational identity
  $$h_\theta(r) h_\theta(1/r) = \frac{\big(\theta(r + 2 + r^{-1}) + 4(1 - \theta)\big)^2}{4(r + 2 + r^{-1})} = \frac{(\theta w + 4)^2}{4(w + 4)} = 1 + \frac{w \big(\theta^2 w + 4(2\theta - 1)\big)}{4(w + 4)}.$$
  Thus $h_\theta(r) h_\theta(1/r) < 1 = h_\theta(1)^2$ whenever $0 < w < \frac{4(1 - 2\theta)}{\theta^2}$ (or for all $w > 0$ when $\theta = 0$). For example, at $\theta = 49/100$, choosing $r = 101/100$ gives $w = 1/10100 < 800/2401$, yielding an exact rational $2 \times 2$ counterexample to both sides of (1.7) (with $A = \operatorname{diag}(r, 1)$) and to (R3.4i) (with $A = I_2, B = \operatorname{diag}(r, 1/r)$), and—since $\|X\|_{-r_{\mathrm{an}}, 2} \to \det(X)^{1/2}$ as $r_{\mathrm{an}} \downarrow 0$—also a strict counterexample to Theorem 4.7 for all sufficiently small fixed derived anti-norm exponents $r_{\mathrm{an}} > 0$ (explicitly verified in `verify.py` at $r_{\mathrm{an}} = 1/128$ for $\theta = 49/100$ and at $r_{\mathrm{an}} = 1/2$ for $\theta = 0$). For non-commuting rational counterexamples: on the two-sided (1.7) witnesses ($A = \operatorname{diag}(r, 1)$ has distinct eigenvalues), conjugating $B$ by a small Pythagorean rotation $Q$ preserves the strict determinant gaps by continuity; on the (R3.4i) and Theorem 4.7 witnesses (which start at $A = I_2$), first perturbing $A$ to $A_\varepsilon := \operatorname{diag}(1 + \varepsilon, 1)$ with sufficiently small rational $\varepsilon > 0$ (breaking scalar commutativity) and then conjugating $B = \operatorname{diag}(r, 1/r)$ by a small Pythagorean rotation $Q$ preserves the strict (R3.4i) and small-exponent fixed-$r_{\mathrm{an}}$ Theorem 4.7 violations by continuity (verified explicitly in `verify.py`).
- If $\theta \ge 1/2$, then for every $u \ge 0$ ($c \ge 1$), $\theta c^2 - (1 - \theta) \ge \theta - (1 - \theta) = 2\theta - 1 \ge 0$, and both $u \mapsto \tanh(u/2) \ge 0$ and $u \mapsto \frac{\theta c^2 - (1 - \theta)}{\theta c^2 + (1 - \theta)} = 1 - \frac{2(1-\theta)}{\theta c^2 + 1 - \theta} \ge 0$ are non-decreasing on $[0, \infty)$. Hence $\phi_\theta'$ is non-decreasing on $[0, \infty)$; since $\phi_\theta'(u) - \frac{1}{2}$ is odd in $u$, $\phi_\theta'$ is non-decreasing on all of $\mathbb{R}$, proving $\phi_\theta$ is convex on $\mathbb{R}$ and $h_\theta$ is geometrically convex.
- For $\theta \in [1/2, 1)$, $h_\theta(e^z) = \frac{\theta}{2}(1 + e^z) + (1 - \theta)\frac{2 e^z}{1 + e^z}$ has a simple pole at $z = i\pi$, so it is not entire; by Bourin & Hiai Theorem 3.9, $h_\theta$ cannot be represented as $\int_0^1 t^\alpha \, d\nu(\alpha)$, so $\sigma_\theta$ is strictly non-geodesic.
- For (2), $A^{-1/2} B A^{-1/2} = S^3$ has eigenvalues $s_i^3$, so $b_{2/3}(s_i^3) = \left(\frac{1 + s_i^2}{2}\right)^{3/2} = (r_i^2)^{3/2} = r_i^3 \in \mathbb{Z}_{>0}$, giving $A \sigma_{2/3} B = P R^3 P \in \mathbb{M}_3(\mathbb{Q})^{++}$. $\blacksquare$

---

## Scope, Caveats, and Verification

- **Scope:** All theorems hold over $\mathbb{M}_n(\mathbb{C})^+$ (and in particular over real symmetric PSD matrices $\mathbb{S}_n^+$) for every $n \ge 1$ and every nonzero Kubo–Ando operator connection/mean (the degenerate zero connection $h \equiv 0$ sits outside the positive-$h$ formulation and has no adjoint under $h^*(t) = 1/h(1/t)$). Theorem 3 requires $h(1) = 1$ (a normalized Kubo–Ando operator mean) so that $a \sigma b \in \Omega$ whenever $a, b \in \Omega$. As Bourin & Hiai (Remark 4.9, p. 21) already noted, Theorem 4.7 cannot extend to regular anti-norms (such as the trace) even for geodesic means.
- **Exact rational verification:** The companion script `verify.py` uses pure Python 3 standard-library exact arithmetic (`fractions.Fraction` and `int` only—zero floating-point operations, zero tolerance slack, and zero `assert` statements) to verify: (i) the Two-Flag Subspace Selection Lemma exhaustively over all 4,128 $(\pi, I)$ pairs for $n = 2, 3, 4, 5$ plus 378 $n = 6$ samples (4,506 exact flow proofs total) and explicit $\mathbb{Q}^4$ adapted bases; (ii) Theorems 1, 2, 3, Corollary 1.1, and Proposition 1.6 via exact characteristic polynomials and width-$10^{-30}$ rational Sturm root isolation with **zero-tolerance** interval separation ($\mathrm{lo}_{\mathrm{LHS}} \ge \mathrm{hi}_{\mathrm{RHS}}$) on every inequality and exact `Fraction` algebraic trace/determinant identities on all equality cases ($\theta = 1$ trace at $k = n$ and $\#_{p/q}$ determinant at $k = n$), across non-commuting rational $2 \times 2$, $3 \times 3$, and $4 \times 4$ matrices for $\sigma_{\theta=1/2}$, $\sigma_{\theta=3/4}$, $\nabla$, Pell-rational non-geodesic $\sigma_{2/3}$, $\#_{1/3}$, $\#_{2/3}$, and $\sigma_{-1/2}$, for monotone, decreasing, and unimodal doubly concave functions and derived anti-norms $\|\cdot\|_{-1}, \|\cdot\|_{-2}, \|\cdot\|_{-1,2}$ plus limiting $\Delta_2, \det^{1/n}$; (iii) exact rational $LDL^\top$ PSD certificates for Lemma 1.4; and (iv) explicit exact rational negative controls at $\theta = 49/100$ (including fixed $r_{\mathrm{an}} = 1/128$), $\theta = 1/4$, $\theta = 0$ (harmonic mean, including exact fixed $r_{\mathrm{an}} = 1/2$), non-commuting $\sigma_{-1/2}$, and non-doubly-concave functions $f(t) = 1 + t$ (both limiting $\det^{1/2}$ and fixed $r_{\mathrm{an}} = 1/2$) and $f(t) = t^2$.

---

## References

1. J.-C. Bourin and F. Hiai, *"Jensen and Minkowski inequalities for operator means and anti-norms"*, *Linear Algebra and its Applications* **456** (2014), 22–53. DOI: `10.1016/j.laa.2014.05.030`; arXiv:1106.2213v3.
2. J.-C. Bourin and F. Hiai, *"Norm and anti-norm inequalities for positive semi-definite matrices"*, *International Journal of Mathematics* **22**(8) (2011), 1121–1138. DOI: `10.1142/S0129167X1100715X`; arXiv:1012.5171.
3. J.-C. Bourin and F. Hiai, *"Anti-norms on finite von Neumann algebras"*, *Publ. RIMS Kyoto Univ.* **51** (2015), 207–235. arXiv:1405.2509.
4. F. Kubo and T. Ando, *"Means of positive linear operators"*, *Mathematische Annalen* **246** (1980), 205–224. DOI: `10.1007/BF01371042`.
5. I. M. Gel'fand and M. A. Naimark, *"The relation between the unitary representations of the complex unimodular group and its unitary subgroup"*, *Izv. Akad. Nauk SSSR Ser. Mat.* **14** (1950), 239–260.
6. A. Horn, *"On the singular values of a product of completely continuous operators"*, *Proc. Natl. Acad. Sci. USA* **36** (1950), 374–375.
7. R. Bhatia, *Matrix Analysis*, Graduate Texts in Mathematics **169**, Springer, New York, 1997.
8. F. Hiai, *"A generalization of Araki's log-majorization"*, *Linear Algebra and its Applications* **501** (2016), 1–16. DOI: `10.1016/j.laa.2016.03.023`; arXiv:1601.01715.
9. S. Wada, *"Geometric convexity of an operator mean"*, *Positivity* **24** (2020), 925–944. DOI: `10.1007/s11117-019-00694-0`; arXiv:1903.10785.
10. F. Hiai, Y. Seo, and S. Wada, *"Ando–Hiai-type inequalities for operator means and operator perspectives"*, *International Journal of Mathematics* **31**(1) (2020), 2050007. DOI: `10.1142/S0129167X2050007X`; arXiv:1905.01929.
11. F. Hiai and Y. Lim, *"Operator means of probability measures"*, *Advances in Mathematics* **365** (2020), 107038. DOI: `10.1016/j.aim.2020.107038`; arXiv:1901.03858v1.
12. M. Tomamichel, *"Weak Log-Majorization for Negative Lim-Pálfia Power Means"*, arXiv:2608.08850 (August 2026); Zenodo DOI `10.5281/zenodo.21823538`.
13. J. Zhou, *"From Majorization to Horn and Unitary-Orbit Inequalities"*, arXiv:2609.05854 (September 2026).
