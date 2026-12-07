# Refutation and Exact Diameter-2 Phase Transition for Aouchiche–Hansen (*LAA* 2014) Conjecture 8.13 (Preprint 8.12) / Caporossi–Chasset–Furtula (2009) Conjecture 4 on Maximal Distance Energy

## 1. Problem Statement and Provenance

For a simple connected graph $G = (V, E)$ of order $n = |V|$ and size $m = |E|$, let $D(G) = (d_G(u,v))_{u,v \in V}$ be its shortest-path distance matrix, with real symmetric eigenvalues $\partial_1(G) \ge \partial_2(G) \ge \dots \ge \partial_n(G)$ (the *distance spectrum* of $G$). Introduced by Indulal, Gutman, and Vijayakumar (2008), the **distance energy** of $G$ is the trace (nuclear) norm of $D(G)$:
$$
E_D(G) := \sum_{i=1}^n |\partial_i(G)| = \|D(G)\|_*.
$$
Because $\operatorname{tr}(D(G)) = 0$, the sums of positive and negative eigenvalues balance:
$$
E_D(G) = 2 \sum_{\partial_i(G) > 0} \partial_i(G) = 2 \sum_{\partial_i(G) < 0} |\partial_i(G)|.
$$

For $n \ge 3$ and $n - 1 \le m \le \binom{n}{2}$, the **Šoltés graph** (or **path–complete graph**) $PK_{n,m}$ (Šoltés, *Math. Slovaca* 41:11–16, 1991) is the unique graph of order $n$ and size $m$ obtained from the disjoint union of a clique $K_k$ and a path $P_\ell$ ($\ell = n - k$) by joining one endpoint $u_1$ of $P_\ell$ to $r$ vertices of $K_k$. For $n - 1 \le m < \binom{n}{2}$, requiring $1 \le r \le k - 1$ makes the triple $(k, \ell, r)$ with $2 \le k \le n - 1$, $\ell = n - k \ge 1$, and
$$
m = \binom{k}{2} + (\ell - 1) + r
$$
**unique** (since $\binom{k}{2} + (n - k - 1) + (k - 1) + 1 = \binom{k+1}{2} + (n - (k+1))$). For $m = \binom{n}{2}$, $PK_{n,\binom{n}{2}} = K_n$.

Using the AutoGraphiX heuristic system on graphs of order $12 \le n \le 30$, Caporossi, Chasset, and Furtula proposed the following conjecture (*Some Conjectures and Properties on Distance Energy*, Les Cahiers du GERAD `G-2009-64`, October 2009, Section 3, **Conjecture 4**, p. 6), highlighted prominently in the landmark survey of Mustapha Aouchiche and Pierre Hansen (*Distance spectra of graphs: A survey*, *Linear Algebra and its Applications* 458:301–386, 2014, DOI `10.1016/j.laa.2014.06.010`, Section 8, **Conjecture 8.13**, p. 377; numbered **Conjecture 8.12**, p. 52 in the official open-access preprint GERAD `G-2013-81`, November 2013):

> **Conjecture 8.13 (*LAA* 458, p. 377; Conjecture 8.12 in `G-2013-81`, p. 52; Conjecture 4 of `G-2009-64`, p. 6).** Among all graphs of order $n$ and size $m$ with
> $$
> n \le m \le \frac{(n-2)(n-3)}{2} = \binom{n-2}{2},
> $$
> the path–complete graph $PK_{n,m}$ maximizes the distance energy $E_D(G)$.

*(Provenance note: the published survey Aouchiche & Hansen, LAA 458, p. 377 prints this verbatim statement as **Conjecture 8.13** with explicit lower and upper bounds $n \le m \le (n-2)(n-3)/2$, while the GERAD preprint `G-2013-81`, p. 52 prints the same statement as **Conjecture 8.12**. In the original report `G-2009-64`, p. 6, **Conjecture 4** prints only the upper edge bound $m \le (n-2)(n-3)/2$ together with the path-plus-clique structural description, with the maximizing-$E_D$ interpretation supplied directly by the preceding sentence: "When $m$ is less than or equal to $(n-2)(n-3)/2$, the following structural conjecture describes the graphs for which $E_D$ is maximized.")*

In the same 2009 report (`G-2009-64`, Section 3, p. 6), Caporossi, Chasset, and Furtula also posed a companion upper-bound conjecture for the complementary dense interval:

> **Companion Conjecture 5 (`G-2009-64`, p. 6).** Let $G$ be a graph on $n$ vertices and $(n-2)(n-3)/2 \le m \le n(n-3)/2$ edges; then
> $$
> E_D(G) \le C_5(n, m) := \frac{4n(n^2 - 2m - n)}{n^2 - 2m},
> $$
> and the bound is tight if $G$ is a complete multipartite graph.

---

## 2. Summary of Main Results

We completely refute **Conjecture 8.13** (*LAA* 458; preprint **Conjecture 8.12**) / **Conjecture 4** (`G-2009-64`) across every order $n \ge 12$, establish the exact two-sided nuclear-norm scaling law of $E_D(PK_{n,m})$, prove that the failure ratio $\max E_D(G) / E_D(PK_{n,m})$ is **unbounded** inside the conjectured range (growing at least as $\frac{3}{14} n^{1/6} + \frac{3}{7}$ on $n = p^6$ via integer-spectrum Paley-complement graphs and $\Omega(n^{1/6})$ across **all** integers $n \ge 5^6$ via universal-vertex padding, matching the sharp $O(n^{1/6})$ diameter-2 exponent), determine the exact diameter-2 phase transition exponent $\beta^* = 1/2$ ($\bar{m} = \binom{n}{2} - m = \Theta(n^{3/2})$, rather than the conjectured $\bar{m} = 2n - 3$), and also refute **Companion Conjecture 5** (`G-2009-64`) on $12$ explicit admissible pairs across small orders $5 \le n \le 10$ (the exact set of pairs on $n \le 11$ where $PK_{n,m}$ violates the upper bound):

1. **Theorem 1 (All-$n \ge 12$ Refutation via Complete Multipartite Graphs).** For **every integer $n \ge 12$**, there exists an explicit complete multipartite graph $G_n = K_{p_1,\dots,p_{\gamma_n}}$ (with parts in $\{3,4,5,6\}$, and also $K_{5,5,2}$ at $n=12$) whose size $m_n$ satisfies $n \le m_n \le \binom{n-2}{2}$ and whose exact integer distance energy satisfies
   $$
   E_D(G_n) = 4(n - \gamma_n) > E_D(PK_{n, m_n}).
   $$
   At the smallest order $n = 12$ and $m = 45 = \binom{10}{2}$, both $K_{6,3,3}$ and $K_{5,5,2}$ have $E_D = 36 > \frac{357}{10} > E_D(PK_{12,45})$. Remarkably, it is Caporossi–Chasset–Furtula's own Conjecture 1 family (proved by Stevanović–Milošević–Hič–Pokorný 2013, Zhang 2014, and So 2017) that refutes their Conjecture 4 starting at $n = 12$, the very first order tested in their AutoGraphiX experiments.
2. **Theorem 2 (Universal Closed-Form Bounds & Exact Asymptotic Law for $E_D(PK_{n,m})$).** For every $n \ge 3$ and $n - 1 \le m < \binom{n}{2}$ with unique parameters $(k, \ell, r)$, letting $S_2(\ell) := \sum_{j=1}^\ell j^2 = \frac{\ell(\ell+1)(2\ell+1)}{6}$:
   $$
   \max\!\left(2(k-1),\; k - 1 + 2\sqrt{k\, S_2(\ell)}\right) \;\le\; E_D(PK_{n,m}) \;\le\; 2(k-1) + \ell(\ell - 1) + 2\sqrt{k\, S_2(\ell)} + 2\sqrt{(k-r)\ell}.
   $$
   In particular, setting $\bar{m} := \binom{n}{2} - m$:
   - Whenever $\bar{m} = o(n^{4/3})$, $E_D(PK_{n,m}) = (2 + o(1)) n$.
   - Whenever $n^{4/3} \ll \bar{m} \ll n^2$, $E_D(PK_{n,m}) = \bigl(\frac{2}{\sqrt{3}} + o(1)\bigr) \frac{\bar{m}^{3/2}}{n}$ (matching upper and lower constants!).
3. **Theorem 3 (Unbounded $\Omega(n^{1/6})$ Refutation Ratio & Sharp Diameter-2 Phase Transition at $\bar{m} = \Theta(n^{3/2})$).**
   - For every odd prime power $p \ge 3$ and integer $t \ge 2$, the Paley-complement graph $H_{p,t} := \overline{t \cdot P(p^2)}$ has order $n = t p^2$, size $m = \binom{n}{2} - \frac{p^2-1}{4} n \in [n, \binom{n-2}{2} - 3]$, diameter $2$, purely integer distance spectrum, and exact integer distance energy
     $$
     E_D(H_{p,t}) = \frac{t(p^2 - 1)(p + 3)}{2}.
     $$
   - Setting $t = p^4$ ($n = p^6$, $\bar{m} = \Theta(n^{4/3})$), for **every** odd prime power $p \ge 3$ (no asymptotic threshold required):
     $$
     E_D(PK_{p^6, m_p}) < \frac{7}{3}\, p^6, \qquad \frac{E_D(H_{p,p^4})}{E_D(PK_{p^6, m_p})} > \frac{3}{14}\, n^{1/6} + \frac{3}{7} > 1.
     $$
     Even at the smallest non-trivial case $H_{3,3} = \overline{3 \cdot P(9)}$ ($n = 27, m = 297 \le 300$), $E_D(H_{3,3}) = 72 > \frac{1798}{25} > E_D(PK_{27,297})$.
   - **Sharpness & Exact Diameter-2 Crossover:** Every diameter-2 graph $G$ of order $n$ and size $m = \binom{n}{2} - \bar{m}$ satisfies $E_D(G) \le 2(n-1) + E(\overline{G}) \le 2(n-1) + \sqrt{2n\bar{m}}$ (where the first inequality is Zhou & Ilić, *MATCH* 64:261–280, 2010, `arXiv:1101.4393`, Theorem 10, and the second follows by Cauchy–Schwarz; see also Díaz & Rojo, *LAA* 545:55–75, 2018 for sharp distance-energy upper bounds). Consequently:
     1. Across **all** sufficiently large integers $n$ (explicitly every $n \ge 5^6$, via universal-vertex padding $H^{(n)} = H_{p, \lfloor n/p^2\rfloor} \vee K_{n \bmod p^2}$ alongside $H_{p,p^4}$ at $n = p^6$) and $m \in [n, \binom{n-2}{2}]$, $\sup_{\operatorname{diam}(G)=2} E_D(G) / E_D(PK_{n,m}) = \Theta(n^{1/6})$, so the exponent $1/6$ is **sharp** among all diameter-2 graphs.
     2. For every $\beta \in [0, 1/2)$, explicit diameter-2 graphs ($K_{s^t}$ at $\beta = 0$, $H_{p,t}$ for $0 < \beta < 1/2$) strictly beat $PK_{n,m}$ at $\bar{m} = \Theta(n^{1+\beta})$.
     3. At the critical scale $\bar{m} = (c + o(1)) n^{3/2}$ ($\beta = 1/2$), Paley-complement graphs beat $PK_{n,m}$ for $0 < c < \frac{\sqrt{3}}{2}$, whereas **no** diameter-2 graph can beat $PK_{n,m}$ for $c > \sqrt{\frac{3}{2}}$ (or for any $\beta \in (1/2, 1]$) once $n$ is sufficiently large.
4. **Theorem 4 (Small-Order Exact Behavior & Refutation of Companion Conjecture 5).**
   - For $n \le 5$, the interval $n \le m \le \binom{n-2}{2}$ is empty. For $n = 6$ ($m = 6$), exhaustive exact rational verification over all $3{,}660$ connected labeled $(6,6)$ graphs proves that $PK_{6,6}$ is the **unique** maximizer of $E_D(G)$. Moreover, across $6 \le n \le 11$, **all $33$** admissible complete multipartite graphs ($17$ with all parts $\ge 2$ and $16$ containing singleton parts) with $n \le m \le \binom{n-2}{2}$ satisfy $E_D(G) < E_D(PK_{n,m})$, so $n = 12$ is the exact sharp onset of complete-multipartite counterexamples.
   - Companion **Conjecture 5** of Caporossi–Chasset–Furtula (`G-2009-64`, p. 6) fails on $12$ explicit admissible pairs $(n,m) \in \{(5,4), (5,5), (6,6), (6,7), (6,8), (7,10), (7,11), (7,12), (8,15), (8,16), (9,21), (10,28)\}$, refuted in each case by $PK_{n,m}$ itself (with $(5,4)$ and $(5,5)$ already refuted directly by the uniform Rayleigh quotient: $16 > 240/17$ and $68/5 > 40/3$). Moreover, the quoted tightness clause ("tight if $G$ is a complete multipartite graph") already fails for non-equitable complete multipartite graphs such as $K_{5,4,3}$ ($n=12, m=47$, where $E_D(K_{5,4,3}) = 36 < 912/25 = C_5(12, 47)$).

---

## 3. Preliminaries: Complete Multipartite Distance Energy and Equitable Reduction of $PK_{n,m}$

### Lemma 1 (Distance Energy of Complete Multipartite Graphs; Stevanović–Milošević–Hič–Pokorný 2013, Zhang 2014, So 2017)

Let $G = K_{p_1, \dots, p_\gamma}$ be a complete $\gamma$-partite graph ($\gamma \ge 2$) of order $n = \sum_{i=1}^\gamma p_i$ with every part size $p_i \ge 2$. Then
$$
E_D(G) = 4(n - \gamma).
$$

**Self-contained proof.** Ordering vertices by color classes $P_1, \dots, P_\gamma$, any two vertices in distinct parts are adjacent (distance $1$) while any two distinct vertices in the same part $P_i$ have distance $2$ (since $\gamma \ge 2$). Hence
$$
D(G) = J_n - 2 I_n + \bigoplus_{i=1}^\gamma J_{p_i},
$$
where $J_r$ is the $r \times r$ all-ones matrix. Let $V_0 := \{x \in \mathbb{R}^n : \sum_{v \in P_i} x_v = 0 \text{ for all } i = 1,\dots,\gamma\}$. Then $\dim V_0 = \sum_{i=1}^\gamma (p_i - 1) = n - \gamma$, and for every $x \in V_0$, both $J_n x = 0$ and $(\bigoplus_{i=1}^\gamma J_{p_i}) x = 0$, so $D(G) x = -2 x$. Thus $-2$ is an eigenvalue of $D(G)$ of multiplicity at least $n - \gamma$.

Its orthogonal complement $V_0^\perp$ has dimension $\gamma$ and orthonormal basis $w_i := p_i^{-1/2} \mathbf{1}_{P_i}$ ($i = 1, \dots, \gamma$). In this orthonormal basis, $D(G)|_{V_0^\perp}$ is represented by the $\gamma \times \gamma$ real symmetric matrix
$$
M = \operatorname{diag}(p_1 - 2, \dots, p_\gamma - 2) + u u^T, \qquad u = \bigl(\sqrt{p_1}, \dots, \sqrt{p_\gamma}\bigr)^T.
$$
Because $p_i \ge 2$ for every $i$, $\operatorname{diag}(p_1 - 2, \dots, p_\gamma - 2) \succeq 0$ and $u u^T \succeq 0$, so $M \succeq 0$. Hence every eigenvalue of $D(G)$ on $V_0^\perp$ is nonnegative, and the negative eigenvalues of $D(G)$ are **precisely** the $n - \gamma$ copies of $-2$. Since $\operatorname{tr}(D(G)) = 0$,
$$
E_D(G) = 2 \sum_{\partial_i(G) < 0} |\partial_i(G)| = 2 \cdot 2(n - \gamma) = 4(n - \gamma). \qquad \square
$$

### Lemma 2 (Exact Equitable Quotient Pencil of $PK_{n,m}$)

Let $n \ge 3$, $n - 1 \le m < \binom{n}{2}$, and let $(k, \ell, r)$ be the unique parameters of $PK_{n,m}$ with $2 \le k \le n - 1$, $\ell = n - k \ge 1$, $1 \le r \le k - 1$, and $b := k - r \ge 1$. Partition $V(PK_{n,m})$ into $d := \ell + 2$ cells:
$$
A \text{ (size } r\text{, clique vertices adjacent to } u_1\text{)}, \quad
B \text{ (size } b\text{, clique vertices non-adjacent to } u_1\text{)}, \quad
\{u_1\}, \{u_2\}, \dots, \{u_\ell\}.
$$
Then:
1. Every pair of distinct vertices in $A \cup B$ has distance $1$; $d(a, u_j) = j$ for $a \in A$, $d(b, u_j) = j + 1$ for $b \in B$, and $d(u_i, u_j) = |i - j|$.
2. The orthogonal complement of the partition indicator subspace $\mathcal{U} = \operatorname{span}(\mathbf{1}_A, \mathbf{1}_B, e_{u_1}, \dots, e_{u_\ell})$ has dimension $(r - 1) + (b - 1) = k - 2$, on which $D(PK_{n,m})$ acts as $-I_{k-2}$.
3. Let $S := \operatorname{diag}(r, b, 1, \dots, 1) \in \mathbb{Z}^{d \times d}$ and $P \in \{0,1\}^{n \times d}$ be the cell-indicator matrix (so $P^T P = S$), and let $S Q := P^T D(PK_{n,m}) P \in \mathbb{Z}^{d \times d}$ be the symmetric integer matrix with entries:
   $$
   (SQ)_{0,0} = r(r-1), \quad (SQ)_{0,1} = (SQ)_{1,0} = r b, \quad (SQ)_{1,1} = b(b-1),
   $$
   $$
   (SQ)_{0, 1+j} = (SQ)_{1+j, 0} = r j, \quad (SQ)_{1, 1+j} = (SQ)_{1+j, 1} = b(j+1), \quad (SQ)_{1+i, 1+j} = |i - j|
   $$
   for $1 \le i, j \le \ell$ (indexing rows/columns $0, 1, 2, \dots, \ell+1$). Then the remaining $d = \ell + 2$ eigenvalues of $D(PK_{n,m})$ (counting multiplicity) are precisely the generalized eigenvalues of the symmetric integer pencil $(SQ, S)$, i.e., the eigenvalues of $S^{-1/2} (SQ) S^{-1/2}$.
4. Consequently, for every rational $t \in \mathbb{Q}$, the number of eigenvalues of $D(PK_{n,m})$ strictly exceeding $t$ (when $t \ge 0$, where the $k - 2$ copies of $-1$ lie strictly below $t$) equals the positive inertia $n_+(SQ - t S)$ of the **rational symmetric matrix** $SQ - t S$, and the multiplicity of $t$ equals $n_0(SQ - t S)$.

**Proof.** Item (1) is immediate: $A \cup B$ induces $K_k$, $r \ge 1$ ensures every $b \in B$ reaches $u_1$ in $2$ steps via any $a \in A$, and any walk between $u_i$ and $u_j$ entering $K_k$ visits $u_1$ twice and has length at least $i + j > |i - j|$. Item (2) follows because every vector $v$ supported on $A$ with $\sum_{a \in A} v_a = 0$ (or on $B$ with $\sum_{b \in B} v_b = 0$) satisfies $(D v)_w = 0$ for $w \notin A$ (resp. $w \notin B$) and $(D v)_a = \sum_{a' \neq a} v_{a'} = -v_a$ for $a \in A$. For item (3), equitability of the partition implies $D(PK_{n,m}) P = P Q$ where $Q = S^{-1}(SQ)$; using the orthonormal basis $P S^{-1/2}$ of $\mathcal{U}$, the restriction $D(PK_{n,m})|_{\mathcal{U}}$ has matrix $(P S^{-1/2})^T D (P S^{-1/2}) = S^{-1/2} (SQ) S^{-1/2}$. Item (4) follows immediately from Sylvester's law of inertia applied to the congruence $S^{-1/2}(SQ - t S) S^{-1/2} = S^{-1/2}(SQ)S^{-1/2} - t I_d$. $\square$

---

## 4. Proof of Theorem 2 (Universal Bounds & Exact Asymptotics for $E_D(PK_{n,m})$)

We prove Theorem 2 before Theorem 1 because Theorem 2 supplies the exact analytical tail for $n \ge 57$ in Theorem 1 and the non-asymptotic $\Omega(n^{1/6})$ bound in Theorem 3.

### Lemma 3 (Self-Contained Exact Inverse and Energy Bound for the Path $P_\ell$)

For every integer $\ell \ge 2$, let $L(P_\ell)$ be the graph Laplacian of the path $P_\ell$ on vertices $\{1, \dots, \ell\}$. Then $D(P_\ell)$ is invertible with exact inverse
$$
D(P_\ell)^{-1} = -\frac{1}{2} L(P_\ell) + \frac{1}{2(\ell - 1)} (e_1 + e_\ell)(e_1 + e_\ell)^T.
$$
Consequently, $D(P_\ell)$ has exact inertia $(1, 0, \ell - 1)$, and for every $\ell \ge 1$,
$$
E_D(P_\ell) = 2 \partial_1(P_\ell) \le \ell(\ell - 1).
$$
*(This specializes the classical tree distance-inverse theorem of Graham and Lovász 1978 and tree-inertia theorem of Graham and Pollak 1971 to $P_\ell$.)*

**Proof.** For $\ell = 1$, $D(P_1) = (0)$ and $E_D(P_1) = 0 = 1 \cdot 0$. Let $\ell \ge 2$ and $D = D(P_\ell) = (|i - j|)_{1 \le i,j \le \ell}$. For any interior vertex $2 \le i \le \ell - 1$ and any $1 \le j \le \ell$,
$$
(L(P_\ell) D)_{ij} = 2|i - j| - |i - 1 - j| - |i + 1 - j| = -2\delta_{ij}.
$$
At endpoint $i = 1$, $(L(P_\ell) D)_{1,1} = 0 - 1 = -1$ and for $j \ge 2$, $(L(P_\ell) D)_{1,j} = (j - 1) - (j - 2) = 1$, so $(L(P_\ell) D)_{1,j} = 1 - 2\delta_{1j}$ for all $j$. Symmetrically, $(L(P_\ell) D)_{\ell,j} = 1 - 2\delta_{\ell j}$. Thus
$$
-\frac{1}{2} L(P_\ell) D = I_\ell - \frac{1}{2}(e_1 + e_\ell) \mathbf{1}_\ell^T.
$$
Since $(e_1 + e_\ell)^T D$ has $j$-th entry $(j - 1) + (\ell - j) = \ell - 1$ for every $j$, we obtain
$$
\left(-\frac{1}{2} L(P_\ell) + \frac{1}{2(\ell - 1)}(e_1 + e_\ell)(e_1 + e_\ell)^T\right) D = I_\ell - \frac{1}{2}(e_1 + e_\ell)\mathbf{1}_\ell^T + \frac{1}{2}(e_1 + e_\ell)\mathbf{1}_\ell^T = I_\ell.
$$
Because $L(P_\ell) \succeq 0$, the matrix $-\frac{1}{2} L(P_\ell)$ is negative semidefinite, and adding the rank-$1$ positive semidefinite matrix $\frac{1}{2(\ell-1)}(e_1 + e_\ell)(e_1 + e_\ell)^T$ creates at most one positive eigenvalue (by Weyl's inequality). Since $D$ is invertible, symmetric, nonzero, and traceless, $D^{-1}$ (and therefore $D$) has **exact** inertia $(1, 0, \ell - 1)$. Hence $E_D(P_\ell) = 2\partial_1(P_\ell)$. Finally, since $D \ge 0$ entrywise, Perron–Frobenius / maximum row sum gives
$$
\partial_1(P_\ell) \le \max_{1 \le i \le \ell} \sum_{j=1}^\ell |i - j| = \sum_{j=1}^\ell (j - 1) = \frac{\ell(\ell - 1)}{2},
$$
so $E_D(P_\ell) \le \ell(\ell - 1)$. $\square$

### Proof of Theorem 2

Write $D(PK_{n,m})$ in block form according to the partition $V(PK_{n,m}) = K_k \sqcup P_\ell$:
$$
D(PK_{n,m}) = \begin{pmatrix} J_k - I_k & C \\ C^T & D(P_\ell) \end{pmatrix}
= \begin{pmatrix} J_k - I_k & 0 \\ 0 & 0 \end{pmatrix}
+ \begin{pmatrix} 0 & 0 \\ 0 & D(P_\ell) \end{pmatrix}
+ \begin{pmatrix} 0 & C \\ C^T & 0 \end{pmatrix},
$$
where $C \in \mathbb{Z}^{k \times \ell}$ has entries $C_{a, j} = j$ for $a \in A$ ($|A| = r$) and $C_{b, j} = j + 1$ for $b \in B$ ($|B| = k - r$).

**Upper bound.** By the triangle inequality for the nuclear norm $\|\cdot\|_*$:
1. $\left\|\begin{pmatrix} J_k - I_k & 0 \\ 0 & 0 \end{pmatrix}\right\|_* = \|J_k - I_k\|_* = (k - 1) + (k - 1)\cdot 1 = 2(k - 1)$.
2. $\left\|\begin{pmatrix} 0 & 0 \\ 0 & D(P_\ell) \end{pmatrix}\right\|_* = E_D(P_\ell) \le \ell(\ell - 1)$ by Lemma 3.
3. The Hermitian dilation $\begin{pmatrix} 0 & C \\ C^T & 0 \end{pmatrix}$ has singular values equal to those of $C$ with doubled multiplicity, so $\left\|\begin{pmatrix} 0 & C \\ C^T & 0 \end{pmatrix}\right\|_* = 2\|C\|_*$. Moreover, $C$ decomposes explicitly as the sum of two rank-$1$ matrices:
   $$
   C = \mathbf{1}_k v^T + \mathbf{1}_B \mathbf{1}_\ell^T, \qquad v := (1, 2, \dots, \ell)^T \in \mathbb{R}^\ell,
   $$
   where $\mathbf{1}_B \in \{0,1\}^k$ is the indicator vector of $B \subset K_k$. Since $\|x y^T\|_* = \|x\|_2 \|y\|_2$,
   $$
   \|C\|_* \le \|\mathbf{1}_k\|_2 \|v\|_2 + \|\mathbf{1}_B\|_2 \|\mathbf{1}_\ell\|_2 = \sqrt{k\, S_2(\ell)} + \sqrt{(k - r)\ell}.
   $$

Summing the three bounds yields
$$
E_D(PK_{n,m}) \le 2(k - 1) + \ell(\ell - 1) + 2\sqrt{k\, S_2(\ell)} + 2\sqrt{(k - r)\ell}.
$$

**Lower bound.** Because $\operatorname{tr}(D(PK_{n,m})) = 0$, $E_D(PK_{n,m}) \ge 2 \partial_1(PK_{n,m})$. By Cauchy interlacing on the principal submatrix $J_k - I_k$, $\partial_1(PK_{n,m}) \ge k - 1$, giving $E_D(PK_{n,m}) \ge 2(k - 1)$. Second, test the Rayleigh quotient $x^T D(PK_{n,m}) x$ on the unit vector $x \in \mathbb{R}^n$ with
$$
x_w = \frac{1}{\sqrt{2k}} \quad (w \in K_k), \qquad x_{u_j} = \frac{j}{\sqrt{2 S_2(\ell)}} \quad (1 \le j \le \ell).
$$
Clearly $\|x\|_2^2 = k \cdot \frac{1}{2k} + \frac{S_2(\ell)}{2 S_2(\ell)} = 1$. Since $D(PK_{n,m}) \ge 0$ entrywise and $C_{w, j} \ge j$ for all $w \in K_k$ and $1 \le j \le \ell$:
$$
\partial_1(PK_{n,m}) \ge x^T D(PK_{n,m}) x \ge \frac{k(k-1)}{2k} + 2 \sum_{w \in K_k} \sum_{j=1}^\ell j \cdot \frac{1}{\sqrt{2k}} \cdot \frac{j}{\sqrt{2 S_2(\ell)}} = \frac{k - 1}{2} + \sqrt{k\, S_2(\ell)}.
$$
Multiplying by $2$ gives $E_D(PK_{n,m}) \ge k - 1 + 2\sqrt{k\, S_2(\ell)}$.

**Exact asymptotic corollaries.** Note that $\bar{m} = \binom{n}{2} - m$ satisfies
$$
(\ell - 1)\!\left(n - \frac{\ell + 2}{2}\right) = \binom{n}{2} - \binom{k+1}{2} - (\ell - 1) < \bar{m} \le \binom{n}{2} - \binom{k}{2} - \ell = \ell\!\left(n - \frac{\ell + 3}{2}\right) < \ell n.
$$
Consequently, $\ell > \bar{m}/n$ always holds, and whenever $\bar{m} = o(n^2)$ (so $\ell = o(n)$ and $k = n - \ell = (1 - o(1)) n$), rearranging the left inequality gives the uniform estimate
$$
\ell = \frac{\bar{m}}{n} + O\!\left(1 + \frac{\bar{m}^2}{n^3}\right),
$$
valid across the entire regime $1 \le \bar{m} = o(n^2)$ (including $\bar{m} = O(n)$ where $\ell = O(1)$):
- If $\bar{m} = o(n^{4/3})$, then $\ell = o(n^{1/3}) + O(1) = o(n^{1/3})$, so $\ell^2 = o(n)$, $\sqrt{k S_2(\ell)} = O(\sqrt{n \ell^3}) = o(n)$, and $\sqrt{(k-r)\ell} \le \sqrt{n\ell} = o(n)$. Hence both lower and upper bounds equal $(2 + o(1)) n$.
- If $n^{4/3} \ll \bar{m} \ll n^2$, then $\bar{m}/n \gg n^{1/3} \gg 1$ and $\bar{m}^2/n^3 = o(\bar{m}/n)$, so $\ell = (1 + o(1)) \frac{\bar{m}}{n} \to \infty$ with $n^{1/3} \ll \ell \ll n$ and $S_2(\ell) = (\frac{1}{3} + o(1)) \ell^3$. Thus $k - 1 = o(\sqrt{k S_2(\ell)})$, $\ell^2 = o(\sqrt{k S_2(\ell)})$, and $\sqrt{(k-r)\ell} \le \sqrt{n\ell} = o(\sqrt{k S_2(\ell)})$, so both lower and upper bounds have identical leading term $2\sqrt{k S_2(\ell)} = \bigl(\frac{2}{\sqrt{3}} + o(1)\bigr) \sqrt{n \ell^3} = \bigl(\frac{2}{\sqrt{3}} + o(1)\bigr) \frac{\bar{m}^{3/2}}{n}$. $\square$

---

## 5. Proof of Theorem 1 (Refutation of Conjecture 8.13 / Preprint 8.12 for Every $n \ge 12$)

### Explicit Complete Multipartite Family $\{G_n\}_{n \ge 12}$

Define $G_n = K_{p_1, \dots, p_{\gamma_n}}$ for every integer $n \ge 12$ by setting $G_{12} := K_{6,3,3}$ (alongside a second witness $G'_{12} := K_{5,5,2}$ at the exact same size $m = 45$), and for $n \ge 13$ writing $n = 5q + s$ ($q \ge 2$, $s \in \{0,1,2,3,4\}$):

| Residue class | Valid range | Partition of $G_n$ | $\gamma_n$ | $\bar{m}_n = \binom{n}{2} - m_n$ | $\delta_n := \binom{n-2}{2} - m_n$ | $E_D(G_n) = 4(n - \gamma_n)$ |
|---|---|---|---|---|---|---|
| $n = 12$ | $n = 12$ | $(6,3,3)$ or $(5,5,2)$ | $3$ | $21$ | $0$ | $36$ |
| $s = 0$ | $n = 5q \ge 15$ | $(5^q)$ | $q = n/5$ | $2n$ | $3$ | $\frac{16}{5} n$ |
| $s = 1$ | $n = 5q+1 \ge 16$ | $(6, 5^{q-1})$ | $q = (n-1)/5$ | $2n + 3$ | $6$ | $\frac{16n + 4}{5}$ |
| $s = 2$ | $n = 5q+2 \ge 17$ | $(6, 6, 5^{q-2})$ | $q = (n-2)/5$ | $2n + 6$ | $9$ | $\frac{16n + 8}{5}$ |
| $s = 3$ | $n = 5q+3 \ge 13$ | $(5^q, 3)$ | $q + 1 = (n+2)/5$ | $2n - 3$ | $0$ | $\frac{16n - 8}{5}$ |
| $s = 4$ | $n = 5q+4 \ge 14$ | $(5^q, 4)$ | $q + 1 = (n+1)/5$ | $2n - 2$ | $1$ | $\frac{16n - 4}{5}$ |

**Verification of admissibility and $PK_{n,m_n}$ parameters.** In every row:
1. All parts satisfy $p_i \ge 2$ and $\gamma_n \ge 3$, so by Lemma 1, $E_D(G_n) = 4(n - \gamma_n)$. For all $n \ge 13$, $\gamma_n \le \frac{n+2}{5}$, so $E_D(G_n) \ge \frac{16n - 8}{5}$.
2. Because $\binom{n}{2} - \binom{n-2}{2} = 2n - 3$, we have $\delta_n = \bar{m}_n - (2n - 3) \in \{0, 1, 3, 6, 9\} \ge 0$, so $m_n \le \binom{n-2}{2}$. Also $m_n \ge \binom{n-2}{2} - 9 = \frac{n^2 - 5n - 12}{2} > n$ for all $n \ge 12$ (since $n^2 - 7n - 12 \ge 48 > 0$). Thus $n \le m_n \le \binom{n-2}{2}$ for every $n \ge 12$.
3. Testing $k = n - 3$, $\ell = 3$ in $m_n = \binom{k}{2} + (\ell - 1) + r$ gives
   $$
   r = \bigl(\binom{n-2}{2} - \delta_n\bigr) - \binom{n-3}{2} - 2 = (n - 3) - \delta_n - 2 = n - 5 - \delta_n.
   $$
   Clearly $r \le n - 5 < k - 1 = n - 4$. For the lower bound $r \ge 1 \iff n \ge 6 + \delta_n$: $\delta_n = 0$ needs $n \ge 6$ ($n \ge 12$); $\delta_n = 1$ needs $n \ge 7$ ($n \ge 14$); $\delta_n = 3$ needs $n \ge 9$ ($n \ge 15$); $\delta_n = 6$ needs $n \ge 12$ ($n \ge 16$); $\delta_n = 9$ needs $n \ge 15$ ($n \ge 17$). Hence for **every** $n \ge 12$, $PK_{n, m_n}$ has exact parameters
   $$
   k = n - 3, \qquad \ell = 3, \qquad r = n - 5 - \delta_n, \qquad k - r = 2 + \delta_n \in \{2, 3, 5, 8, 11\}.
   $$

### Case 1: Analytical Proof for All $n \ge 57$

Since $k = n - 3$, $\ell = 3$, $S_2(3) = 1^2 + 2^2 + 3^2 = 14$, and $k - r \le 11$, Theorem 2 gives
$$
E_D(PK_{n, m_n}) \le 2(n - 4) + 6 + 2\sqrt{14(n - 3)} + 2\sqrt{33} = 2n - 2 + 2\sqrt{14(n - 3)} + 2\sqrt{33}.
$$
Since $4 \cdot 33 = 132 < 144 = 12^2$, we have $2\sqrt{33} < 12$, and hence
$$
E_D(PK_{n, m_n}) < 2n + 10 + 2\sqrt{14n}.
$$
Meanwhile, for every $n \ge 13$, $E_D(G_n) \ge \frac{16n - 8}{5}$. Comparing the two:
$$
\frac{16n - 8}{5} - (2n + 10) = \frac{6n - 58}{5} > 0 \quad (n \ge 10),
$$
and
$$
\frac{6n - 58}{5} \ge 2\sqrt{14n} \iff (6n - 58)^2 \ge 1400 n \iff 36n^2 - 2096n + 3364 \ge 0 \iff 9n^2 - 524n + 841 \ge 0.
$$
Let $f(n) := 9n^2 - 524n + 841$. At $n = 57$:
$$
f(57) = 9(3249) - 524(57) + 841 = 29241 - 29868 + 841 = 214 > 0,
$$
and $f'(n) = 18n - 524 \ge 18(57) - 524 = 502 > 0$ for all $n \ge 57$. Thus $f(n) > 0$ for every integer $n \ge 57$, proving $E_D(G_n) > E_D(PK_{n, m_n})$ for **all** $n \ge 57$.

### Case 2: Exact Rational Sylvester Certification for All $12 \le n \le 56$

For each of the $45$ remaining orders $12 \le n \le 56$ (and both $n = 12$ witnesses $K_{6,3,3}$ and $K_{5,5,2}$, i.e., $46$ finite cases in total), by Lemma 2 the spectrum of $D(PK_{n, m_n})$ consists of $n - 5$ copies of $-1$ together with the $5$ generalized eigenvalues of the exact integer symmetric $5 \times 5$ pencil $(SQ, S)$. Exact rational congruent pivoting (`symmetric_inertia` in `verify.py`, using `fractions.Fraction` exclusively) verifies:
- At $t = 0$, the exact positive inertia $p_+ := n_+(SQ) \in \{1, 2\}$ and $n_0(SQ) = 0$.
- Explicit rational upper bounds $U_1 \in \mathbb{Q}$ (when $p_+ = 1$) or $U_1 > U_2 > 0$ (when $p_+ = 2$) such that $n_+(SQ - U_1 S) + n_0(SQ - U_1 S) = 0$ (proving $\partial_1 < U_1$) and, when $p_+ = 2$, $n_+(SQ - U_2 S) + n_0(SQ - U_2 S) = 1$ (proving $\partial_2 < U_2 < \partial_1$), with
  $$
  E_D(PK_{n, m_n}) = 2 \sum_{i=1}^{p_+} \partial_i(PK_{n, m_n}) < 2 \sum_{i=1}^{p_+} U_i \le 4(n - \gamma_n) = E_D(G_n).
  $$
Selected small-denominator human-readable certificates (all independently checked in `verify.py`, Suite 1c):

| $n$ | Witness $G_n$ | $m_n \le \binom{n-2}{2}$ | $p_+(PK)$ | Certified rational brackets on positive eigs of $PK_{n,m_n}$ | Certified bound on $E_D(PK)$ | Exact $E_D(G_n)$ |
|---|---|---|---|---|---|---|
| $12$ | $K_{6,3,3}$, $K_{5,5,2}$ | $45 \le 45$ | $1$ | $\partial_1 < \frac{357}{20}$ | $< \frac{357}{10} = 35.7$ | $36$ |
| $13$ | $K_{5,5,3}$ | $55 \le 55$ | $2$ | $\partial_1 < 19,\;\; \partial_2 < \frac{1}{50}$ | $< \frac{951}{25} = 38.04$ | $40$ |
| $14$ | $K_{5,5,4}$ | $65 \le 66$ | $2$ | $\partial_1 < \frac{207}{10},\;\; \partial_2 < \frac{1}{5}$ | $< \frac{209}{5} = 41.8$ | $44$ |
| $15$ | $K_{5,5,5}$ | $75 \le 78$ | $2$ | $\partial_1 < \frac{227}{10},\;\; \partial_2 < \frac{1}{4}$ | $< \frac{459}{10} = 45.9$ | $48$ |

Combining Case 1 and Case 2 completes the proof of Theorem 1 for every integer $n \ge 12$. $\square$

---

## 6. Proof of Theorem 3 (Unbounded $\Omega(n^{1/6})$ Ratio & Exact Diameter-2 Phase Transition)

### Part (a): Explicit Integer-Spectrum Paley-Complement Family $H_{p,t}$

Let $p \ge 3$ be any odd prime power (in particular any odd prime $p \ge 3$), and set $q := p^2$. Since $p$ is odd, $q \equiv 1 \pmod 8$, so $-1$ is a nonzero square in the finite field $\mathbb{F}_q$. Let $P(q)$ be the **Paley graph** on vertex set $\mathbb{F}_q$, where $x \neq y$ are adjacent iff $x - y \in (\mathbb{F}_q^\times)^2$. It is standard that $P(q)$ is a strongly regular graph with parameters $\operatorname{srg}\bigl(q,\, \frac{q-1}{2},\, \frac{q-5}{4},\, \frac{q-1}{4}\bigr)$, meaning its adjacency matrix $A_q := A(P(q))$ satisfies $A_q \mathbf{1}_q = \frac{q-1}{2} \mathbf{1}_q$ and
$$
A_q^2 + A_q - \frac{q - 1}{4} I_q = \frac{q - 1}{4} J_q.
$$
Consequently, on $\mathbf{1}_q^\perp$ the eigenvalues of $A_q$ are the roots of $\lambda^2 + \lambda - \frac{q-1}{4} = 0$, namely $\frac{-1 \pm \sqrt{q}}{2} = \frac{-1 \pm p}{2} \in \mathbb{Z}$. Since $\operatorname{tr}(A_q) = 0$, each of $\frac{p-1}{2}$ and $-\frac{p+1}{2}$ has exact multiplicity $\frac{q-1}{2}$.

For any integer $t \ge 2$, define $H_{p,t} := \overline{t \cdot P(q)}$ as the complement of $t$ vertex-disjoint copies of $P(q)$. Then:
1. **Order, size, and admissibility:** $n = t q = t p^2$, $\bar{m} = t \cdot \frac{q(q-1)}{4} = \frac{p^2-1}{4} n$, and $m = \binom{n}{2} - \bar{m}$. Since $p \ge 3$,
   $$
   \bar{m} - (2n - 3) = \frac{p^2 - 9}{4} n + 3 \ge 3 > 0 \implies m \le \binom{n-2}{2} - 3 < \binom{n-2}{2},
   $$
   and $m - n = \frac{n}{4}(2n - p^2 - 5) = \frac{n}{4}\bigl((2t-1)p^2 - 5\bigr) > 0$ for all $t \ge 2, p \ge 3$. Thus $n < m < \binom{n-2}{2}$.
2. **Connectedness and exact diameter $2$:** Any two vertices in distinct copies of $P(q)$ are adjacent in $H_{p,t}$ (distance $1$). Any two distinct vertices $u, v$ in the same copy of $P(q)$ are either adjacent in $H_{p,t}$ (distance $1$) or non-adjacent in $H_{p,t}$, in which case any vertex $w$ in another copy (which exists since $t \ge 2$) is a common neighbor of $u$ and $v$ in $H_{p,t}$ (distance $2$). Since $P(q)$ has edges, $\operatorname{diam}(H_{p,t}) = 2$, and therefore
   $$
   D(H_{p,t}) = J_n - I_n + (I_t \otimes A_q).
   $$
3. **Exact integer distance spectrum and distance energy:** Decomposing $\mathbb{R}^n = \operatorname{span}(\mathbf{1}_n) \oplus \bigl(\mathbf{1}_t^\perp \otimes \operatorname{span}(\mathbf{1}_q)\bigr) \oplus \bigl(\mathbb{R}^t \otimes \mathbf{1}_q^\perp\bigr)$ directly diagonalizes $J_n - I_n + (I_t \otimes A_q)$ with exact **integer** eigenvalues:
   - $n - 1 + \frac{p^2 - 1}{2}$ (multiplicity $1$; strictly positive),
   - $\frac{p^2 - 1}{2} - 1 = \frac{p^2 - 3}{2}$ (multiplicity $t - 1$; strictly positive for $p \ge 3$),
   - $\frac{p - 1}{2} - 1 = \frac{p - 3}{2}$ (multiplicity $t \frac{p^2 - 1}{2}$; **nonnegative** for every $p \ge 3$),
   - $-\frac{p + 1}{2} - 1 = -\frac{p + 3}{2}$ (multiplicity $t \frac{p^2 - 1}{2}$; strictly negative).

   Hence the negative eigenvalues of $D(H_{p,t})$ are exclusively the $t \frac{p^2 - 1}{2}$ copies of $-\frac{p+3}{2}$. Because $\operatorname{tr}(D(H_{p,t})) = 0$,
   $$
   E_D(H_{p,t}) = 2 \cdot t \frac{p^2 - 1}{2} \cdot \frac{p + 3}{2} = \frac{t(p^2 - 1)(p + 3)}{2} = \frac{(p^2 - 1)(p + 3)}{2 p^2}\, n.
   $$
   *(Remark on prior art: the general distance spectrum and distance energy formula for the complement of a regular graph with diameter $2$ is already established in Parvathalu & Ramane, Algebraic Structures and Their Applications 13(1):49–55, 2026, Theorem 2.4; we specialize it here to $t \cdot P(p^2)$ and compare explicitly against $E_D(PK_{n,m})$.)*

### Part (b): Non-Asymptotic Unbounded Ratio $\Omega(n^{1/6})$ for Every Odd Prime Power $p \ge 3$

Set $t = p^4$, so $n = p^6$, $L := \frac{p^2 - 1}{4} \in 2\mathbb{Z}_{\ge 1}$, $\bar{m} = L p^6$, and $m_p := \binom{p^6}{2} - L p^6$.

**Exact $(k, \ell, r)$ of $PK_{p^6, m_p}$.** For any candidate $\ell' \ge 1$, letting $k' = n - \ell'$, we have $\binom{n}{2} - \binom{k'}{2} - \ell' = \ell'\bigl(n - \frac{\ell' + 3}{2}\bigr)$.
- For $\ell' = L$: $L\bigl(p^6 - \frac{L + 3}{2}\bigr) < L p^6 = \bar{m}$, so $\binom{n - L}{2} + L > m_p$.
- For $\ell' = L + 1$: $(L + 1)\bigl(p^6 - \frac{L + 4}{2}\bigr) - L p^6 = p^6 - \frac{(L+1)(L+4)}{2} > 0$, because $L = \frac{p^2-1}{4}$ implies $(L+1)(L+4) = \frac{(p^2+3)(p^2+15)}{16} < 2 p^6$ for every $p \ge 3$ (at $p=3$: $18 < 1458$; in general $p^4 + 18 p^2 + 45 < 32 p^6$). Hence $\binom{n - L - 1}{2} + (L + 1) \le m_p$.

Therefore $PK_{p^6, m_p}$ has **exact** parameters
$$
\ell = L + 1 = \frac{p^2 + 3}{4}, \qquad k = p^6 - \ell, \qquad k - r = \frac{\ell(\ell + 1)}{2} - 1.
$$
(Checking the last identity: $r = m_p - \binom{k}{2} - (\ell - 1) = p^6 - \frac{(L+1)(L+4)}{2} + 1$, so $k - r = \frac{(L+1)(L+4)}{2} - (L+1) - 1 = \frac{(L+1)(L+2)}{2} - 1 = \frac{\ell(\ell+1)}{2} - 1$.)

**Elementary upper bound on $E_D(PK_{p^6, m_p})$.** Since $p \ge 3$ ($p^2 \ge 9$), we have $\ell = \frac{p^2 + 3}{4} \le \frac{p^2}{3}$, and:
1. $S_2(\ell) = \frac{\ell(\ell+1)(2\ell+1)}{6} = \frac{(p^2+3)(p^2+7)(p^2+5)}{192}$. Using $p^2 + 3 \le \frac{4}{3} p^2$, $p^2 + 5 \le \frac{14}{9} p^2$, and $p^2 + 7 \le \frac{16}{9} p^2$,
   $$
   k\, S_2(\ell) < p^6 \cdot \frac{4 \cdot 14 \cdot 16}{3 \cdot 9 \cdot 9 \cdot 192}\, p^6 = \frac{14}{729}\, p^{12} < \frac{16}{729}\, p^{12} = \left(\frac{4}{27}\, p^6\right)^2,
   $$
   whence $2\sqrt{k\, S_2(\ell)} < \frac{8}{27}\, p^6$.
2. Because $\ell \ge 3$, $(k - r)\ell = \bigl(\frac{\ell(\ell+1)}{2} - 1\bigr)\ell < \ell^3 < \ell^4$, so $2\sqrt{(k-r)\ell} < 2\ell^2$. Hence
   $$
   \ell(\ell - 1) - 2\ell - 2 + 2\sqrt{(k-r)\ell} < 3\ell^2 \le 3\left(\frac{p^2}{3}\right)^2 = \frac{1}{3} p^4 \le \frac{1}{27} p^6.
   $$

Substituting (1) and (2) into Theorem 2 (with $2(k - 1) = 2 p^6 - 2\ell - 2$) gives, for **every** odd prime power $p \ge 3$,
$$
E_D(PK_{p^6, m_p}) < 2 p^6 + \frac{8}{27} p^6 + \frac{1}{27} p^6 = \frac{7}{3}\, p^6.
$$
Meanwhile, for every $p \ge 3$, $p^2 - p - 3 \ge 9 - 3 - 3 = 3 > 0$, so
$$
E_D(H_{p, p^4}) = \frac{p^4(p^2 - 1)(p + 3)}{2} = \frac{1}{2} p^7 + p^6 + \frac{p^4}{2}(p^2 - p - 3) > \frac{1}{2} p^7 + p^6.
$$
Dividing the two inequalities yields, for **every odd prime power $p \ge 3$** ($n = p^6$),
$$
\frac{E_D(H_{p, p^4})}{E_D(PK_{p^6, m_p})} > \frac{\frac{1}{2} p^7 + p^6}{\frac{7}{3} p^6} = \frac{3}{14}\, p + \frac{3}{7} = \frac{3}{14}\, n^{1/6} + \frac{3}{7} > 1.
$$
*(Asymptotically as $p \to \infty$, $E_D(PK_{p^6, m_p}) \le \bigl(2 + \frac{1}{4\sqrt{3}} + o(1)\bigr) n$, improving the leading coefficient from $\frac{3}{14} \approx 0.2143$ to $\frac{2\sqrt{3}}{8\sqrt{3}+1} \approx 0.2332$.)*

### Part (c): Sharp Diameter-2 Optimality & Exact Crossover Exponent $\beta^* = 1/2$

**Universal diameter-2 upper bound.** Let $G$ be **any** connected graph of order $n$, size $m = \binom{n}{2} - \bar{m}$, and diameter $2$. Then $D(G) = (J_n - I_n) + A(\overline{G})$. By the triangle inequality for the nuclear norm (Zhou & Ilić, *MATCH* 64:261–280, 2010, `arXiv:1101.4393`, Theorem 10, giving $E_D(G) \le 2(n-1) + E(\overline{G})$) and Cauchy–Schwarz on the eigenvalues $\mu_1, \dots, \mu_n$ of $A(\overline{G})$ (which satisfy $\sum_{i=1}^n \mu_i^2 = \operatorname{tr}(A(\overline{G})^2) = 2\bar{m}$):
$$
E_D(G) = \|D(G)\|_* \le \|J_n - I_n\|_* + \|A(\overline{G})\|_* \le 2(n - 1) + \sqrt{n \cdot 2\bar{m}} = 2(n - 1) + \sqrt{2 n \bar{m}}.
$$
*(See also Díaz & Rojo, Linear Algebra Appl. 545:55–75, 2018, for further sharp upper bounds on graph distance energies.)*

**Optimality of the exponent $1/6$ over all diameter-2 graphs and all orders $n$.** First, for the universal $O(n^{1/6})$ upper bound, let $G$ be any diameter-2 graph with $n \le m \le \binom{n-2}{2}$ (so $2n - 3 \le \bar{m} \le \binom{n}{2} - n$), and let $(k, \ell, r)$ be the parameters of $PK_{n,m}$. Because $\bar{m} \le \binom{n}{2} - \binom{n-\ell}{2} - \ell < \ell n$, we always have $\ell > \bar{m}/n$. Split into three exhaustive regimes:
1. If $\bar{m} \le n^{4/3}$: then $\ell = \frac{\bar{m}}{n} + O\bigl(1 + \frac{\bar{m}^2}{n^3}\bigr) \le n^{1/3} + O(1)$, so $k = n - \ell = (1 - o(1)) n$. By Theorem 2, $E_D(PK_{n,m}) \ge 2(k - 1) = (2 - o(1)) n$, while $E_D(G) \le 2n + \sqrt{2}\, n^{7/6}$, so $E_D(G) / E_D(PK_{n,m}) \le (\frac{1}{\sqrt{2}} + o(1)) n^{1/6}$.
2. If $\bar{m} > n^{4/3}$ and $\ell \le n/2$: then $k = n - \ell \ge n/2$, so Theorem 2 gives $E_D(PK_{n,m}) \ge 2\sqrt{\frac{n}{2} \cdot \frac{\ell^3}{3}} > \sqrt{\frac{2}{3}} \frac{\bar{m}^{3/2}}{n}$. Since $2(n-1) < 2 n^{1/3} \cdot n^{2/3} < 2 \sqrt{n \bar{m}}$, we have $E_D(G) \le (2 + \sqrt{2})\sqrt{n\bar{m}}$, giving
   $$
   \frac{E_D(G)}{E_D(PK_{n,m})} \le (2 + \sqrt{2})\sqrt{\frac{3}{2}}\, \frac{n^{3/2}}{\bar{m}} \le (2 + \sqrt{2})\sqrt{\frac{3}{2}}\, n^{1/6}.
   $$
3. If $\ell > n/2$: $P_\ell$ is an induced subgraph of $PK_{n,m}$ on which distances agree with $d_{P_\ell}$, so Cauchy interlacing on $D(P_\ell)$ plus the uniform Rayleigh vector $\ell^{-1/2}\mathbf{1}_\ell$ yields $\partial_1(PK_{n,m}) \ge \partial_1(P_\ell) \ge \frac{1}{\ell}\sum_{i,j=1}^\ell |i - j| = \frac{\ell^2 - 1}{3} = \Omega(n^2)$, whereas $E_D(G) \le 2n + n^{3/2} = O(n^{3/2})$, so $E_D(G)/E_D(PK_{n,m}) = O(n^{-1/2})$.

Second, to extend the matching $\Omega(n^{1/6})$ lower bound from prime sixth powers $n = p^6$ to **every** integer $n \ge 5^6 = 15{,}625$, let $p$ be the largest odd prime with $p^6 \le n$. Since $x := n^{1/6} \ge 5$, Bertrand's postulate on $\lfloor x/2 \rfloor \ge 2$ guarantees an odd prime $p$ satisfying $\frac{1}{2} n^{1/6} < p \le n^{1/6}$ (with $p \ge 5$). Set $t := \lfloor n / p^2 \rfloor \ge p^4 \ge 625$ and $s := n - t p^2 \in \{0, 1, \dots, p^2 - 1\}$, and form the join $H^{(n)} := H_{p,t} \vee K_s$ by adding $s$ universal vertices (each adjacent to all other vertices of $H^{(n)}$). Because $\operatorname{diam}(H_{p,t}) = 2$, adding universal vertices creates no edges inside $H_{p,t}$, preserves all pairwise distances $1$ and $2$ inside $H_{p,t}$, and gives distance $1$ to all new pairs; hence $\operatorname{diam}(H^{(n)}) = 2$ and $D(H_{p,t})$ is an **exact principal submatrix** of $D(H^{(n)})$. Furthermore:
- Adding universal vertices adds zero non-edges, so $\bar{m}(H^{(n)}) = \bar{m}(H_{p,t}) = \frac{p^2-1}{4}(n - s)$. Since $p \ge 5$ and $s < p^2 \le n^{1/3} < n/2$, we have $2n - 3 < 3n \le \bar{m}(H^{(n)}) < \frac{1}{4} n^{4/3} < \binom{n}{2} - n$, verifying admissibility $n < m(H^{(n)}) < \binom{n-2}{2}$.
- By nuclear-norm monotonicity under orthogonal projection ($D(H_{p,t}) = P D(H^{(n)}) P$ with $\|P\|_{\mathrm{op}} = 1 \implies \|P M P\|_* \le \|M\|_*$),
  $$
  E_D(H^{(n)}) \ge E_D(H_{p,t}) = \frac{(p^2 - 1)(p + 3)}{2 p^2}(n - s) = \Omega(p\, n) = \Omega(n^{7/6}).
  $$
- Since $\bar{m}(H^{(n)}) < \frac{1}{4} n^{4/3}$, we have $\ell = \frac{\bar{m}}{n} + O\bigl(1 + \frac{\bar{m}^2}{n^3}\bigr) \le \frac{1}{4} n^{1/3} + O(1)$, so Theorem 2 gives $E_D(PK_{n, m(H^{(n)})}) \le \bigl(2 + \frac{1}{4\sqrt{3}} + o(1)\bigr) n = O(n)$.

Dividing gives $E_D(H^{(n)}) / E_D(PK_{n, m(H^{(n)})}) = \Omega(n^{1/6})$ for every integer $n \ge 5^6$. Hence $\sup_{\operatorname{diam}(G)=2} E_D(G) / E_D(PK_{n,m}) = \Theta(n^{1/6})$ across all orders $n$.

**Exact diameter-2 crossover at $\beta^* = 1/2$.** Suppose $\bar{m} = \Theta(n^{1+\beta})$:
- For every $\beta \in (0, 1/2)$, choosing primes $p \to \infty$ (via Bertrand's postulate / prime number theorem) and $t = \lfloor p^{2(1-\beta)/\beta} \rfloor \ge 2$ yields $n = t p^2 \sim p^{2/\beta}$, $\bar{m} = \frac{p^2 - 1}{4} n = \Theta(n^{1+\beta})$, and $E_D(H_{p,t}) = (\frac{1}{2} + o(1)) n^{1+\beta/2}$, while Theorem 2 gives $E_D(PK_{n,m}) = \Theta(\max(n, n^{1/2 + 3\beta/2})) = o(n^{1+\beta/2})$, so $E_D(H_{p,t}) / E_D(PK_{n,m}) \to \infty$.
- At $\beta = 1/2$ with $\bar{m} = (c + o(1)) n^{3/2}$: Theorem 2 gives $E_D(PK_{n,m}) = \bigl(\frac{2}{\sqrt{3}} c^{3/2} + o(1)\bigr) n^{5/4}$. If $0 < c < \frac{\sqrt{3}}{2}$, choosing $p \sim 2\sqrt{c}\, n^{1/4}$ gives $E_D(H_{p,t}) = (\sqrt{c} + o(1)) n^{5/4} > E_D(PK_{n,m})$ since $\sqrt{c} > \frac{2}{\sqrt{3}} c^{3/2} \iff c < \frac{\sqrt{3}}{2}$. Conversely, if $c > \sqrt{\frac{3}{2}}$, the universal bound $E_D(G) \le 2(n-1) + \sqrt{2n\bar{m}} = (\sqrt{2c} + o(1)) n^{5/4}$ is strictly smaller than $\bigl(\frac{2}{\sqrt{3}} c^{3/2} + o(1)\bigr) n^{5/4}$ since $\frac{2}{\sqrt{3}} c^{3/2} > \sqrt{2c} \iff c > \sqrt{\frac{3}{2}}$.
- For every $\beta \in (1/2, 1]$, $E_D(G) = O(n^{1+\beta/2}) = o(E_D(PK_{n,m}))$ for every diameter-2 graph $G$. $\square$

---

## 7. Proof of Theorem 4 (Small Orders & Refutation of Companion Conjecture 5)

1. **Empty regime ($n \le 5$):** For $n \le 5$, $\binom{n-2}{2} \le 3 < 5$, so no integer $m$ satisfies $n \le m \le \binom{n-2}{2}$.
2. **Exact exhaustive verification at $n = 6, m = 6$:** The unique admissible size at $n = 6$ is $m = 6$. Directly enumerating all $\binom{15}{6} = 5{,}005$ labeled $6$-edge graphs on $6$ vertices (`verify.py`, Suite 6) yields $3{,}660$ connected graphs: exactly $360 = 6!/|\operatorname{Aut}(PK_{6,6})|$ are isomorphic to $PK_{6,6}$ (the $C_3$-with-$P_3$ lollipop) with $\partial_1(PK_{6,6}) > \frac{1066}{100}$ (hence $E_D(PK_{6,6}) > \frac{533}{25} = 21.32$), while every one of the remaining $3{,}300$ connected labeled graphs is certified via exact rational Sylvester inertia to satisfy $E_D(G) < \frac{533}{25}$. Thus Conjecture 8.13 (preprint 8.12) holds uniquely at $n = 6$.
3. **Sharp onset of complete-multipartite counterexamples at $n = 12$:** Exhaustively listing **all** complete multipartite graphs $K_{p_1,\dots,p_\gamma}$ ($\gamma \ge 2$, $p_i \ge 1$) with $6 \le n \le 11$ and $n \le m \le \binom{n-2}{2}$ produces $33$ graphs: $17$ with all parts $p_i \ge 2$ (where $E_D(G) = 4(n - \gamma)$ by Lemma 1) and $16$ containing one or more singleton parts ($p_i = 1$, where $E_D(G)$ is upper-bounded directly from $D(G)$ via exact rational Sylvester inertia). For all $33$ graphs, exact rational Sylvester inertia on $(SQ, S)$ (`verify.py`, Suite 7) certifies $2\partial_1(PK_{n,m}) > E_D(G)$. Hence no complete multipartite counterexample exists for $n \le 11$.
4. **Refutation of Companion Conjecture 5 (`G-2009-64`, p. 6):** For each of the $12$ admissible pairs $(n,m)$ in the table below (every pair satisfies $\max(n-1, \binom{n-2}{2}) \le m \le \frac{n(n-3)}{2}$), `verify.py` (Suite 5) builds $D(PK_{n,m})$ via BFS and certifies via exact rational congruent pivoting that $D(PK_{n,m}) - \frac{1}{2} C_5(n,m) I_n$ has positive inertia $\ge 1$, proving $\partial_1(PK_{n,m}) > \frac{1}{2} C_5(n,m)$ and therefore $E_D(PK_{n,m}) \ge 2 \partial_1(PK_{n,m}) > C_5(n,m)$. At $(5,4)$ ($PK_{5,4} = P_5$) and $(5,5)$ (triangle with $P_2$), the uniform Rayleigh quotient $2\mathbf{1}^T D \mathbf{1} / n$ already suffices directly ($16 > 240/17$ and $68/5 > 40/3$):

| $(n, m)$ | Conjecture 5 range $[\binom{n-2}{2}, \frac{n(n-3)}{2}]$ | Exact $C_5(n,m) = \frac{4n(n^2-2m-n)}{n^2-2m}$ | Exact rational certification |
|---|---|---|---|
| $(5, 4)$ | $[3, 5]$ | $240/17 \approx 14.1176$ | $2\partial_1(PK_{5,4}) \ge 16 > 240/17$ |
| $(5, 5)$ | $[3, 5]$ | $40/3 \approx 13.3333$ | $2\partial_1(PK_{5,5}) \ge 68/5 > 40/3$ |
| $(6, 6)$ | $[6, 9]$ | $18$ | $2\partial_1(PK_{6,6}) > 18$ |
| $(6, 7)$ | $[6, 9]$ | $192/11 \approx 17.4545$ | $2\partial_1(PK_{6,7}) > 192/11$ |
| $(6, 8)$ | $[6, 9]$ | $84/5 = 16.8$ | $2\partial_1(PK_{6,8}) > 84/5$ |
| $(7, 10)$ | $[10, 14]$ | $616/29 \approx 21.2414$ | $2\partial_1(PK_{7,10}) > 616/29$ |
| $(7, 11)$ | $[10, 14]$ | $560/27 \approx 20.7407$ | $2\partial_1(PK_{7,11}) > 560/27$ |
| $(7, 12)$ | $[10, 14]$ | $504/25 = 20.16$ | $2\partial_1(PK_{7,12}) > 504/25$ |
| $(8, 15)$ | $[15, 20]$ | $416/17 \approx 24.4706$ | $2\partial_1(PK_{8,15}) > 416/17$ |
| $(8, 16)$ | $[15, 20]$ | $24$ | $2\partial_1(PK_{8,16}) > 24$ |
| $(9, 21)$ | $[21, 27]$ | $360/13 \approx 27.6923$ | $2\partial_1(PK_{9,21}) > 360/13$ |
| $(10, 28)$ | $[28, 35]$ | $340/11 \approx 30.9091$ | $2\partial_1(PK_{10,28}) > 340/11$ |

---

## 8. Scope, Verification Alignment, and Open Frontier

- **What `verify.py` certifies in pure exact rational/integer arithmetic (`python3 -I -O verify.py`, zero floats, zero `assert`s):**
  - *Suite 1:* Direct BFS construction of $D(G_n)$ and $D(PK_{n,m_n})$, exact inertia verification of $D(G_n) + 2I$ and $D(G_n)$, and exact equitability / $-1$-eigenspace checks for $12 \le n \le 25$ (including both $K_{6,3,3}$ and $K_{5,5,2}$ at $n=12$); plus exact rational Sylvester $LDL^T$ certificates proving $E_D(PK_{n,m_n}) < E_D(G_n)$ for all $46$ finite cases across $12 \le n \le 56$, plus the $4$ small-denominator headline certificates.
  - *Suite 2:* Exact integer verification of the algebraic tail quadratic $9n^2 - 524n + 841$ at $n = 57$ ($214 > 0$, derivative $502 > 0$) and squared radical checks across $57 \le n \le 120$.
  - *Suite 3:* Exact rational matrix identity $M_\ell D(P_\ell) = I_\ell$ and inertia $(1, 0, \ell - 1)$ for $2 \le \ell \le 20$.
  - *Suite 4:* Explicit finite-field construction of $P(p^2)$ and exact SRG identity for $p \in \{3, 5, 7\}$, direct BFS diameter-$2$ verification and exact integer distance spectrum of $H_{p,t}$ for $(p,t) \in \{(3,2),(3,3),(5,2),(7,2)\}$, direct BFS verification of universal-vertex padding ($H_{3,3} \vee K_1$ has diameter $2$ and contains $D(H_{3,3})$ as an exact principal submatrix), direct rational Sylvester certification of $H_{3,3}$ ($n=27, m=297$), and exact integer verification of the universal closed-form ratio inequalities for $H_{p, p^4}$ across $p \in \{3,5,7,11,13,17,19,23,29,31,97,101\}$.
  - *Suite 5:* Exact rational Sylvester certification of all $12$ violations of Companion Conjecture 5 across $5 \le n \le 10$ (including direct uniform Rayleigh quotient verification at $(5,4)$ and $(5,5)$).
  - *Suite 6:* Exact exhaustive verification over all $3{,}660$ connected labeled $(6,6)$ graphs that $PK_{6,6}$ is the unique maximizer at $n = 6, m = 6$.
  - *Suite 7:* Five explicit negative controls (strict failure of $K_{5,3,3}$ at $n=11$, rejection of a false upper bound $35$ for $PK_{12,45}$, rejection of disconnected graphs, rejection of asymmetric matrices, and exact rational proof that all $33$ admissible complete multipartite graphs on $6 \le n \le 11$ — $17$ with parts $\ge 2$ and $16$ with singleton parts — strictly lose to $PK_{n,m}$).
- **What is proved analytically in `proof.md` beyond finite cases:**
  - The all-$n \ge 57$ tail of Theorem 1, the universal nuclear-norm and Rayleigh bounds of Theorem 2 for all $(n, m)$ (with the uniform estimate $\ell = \bar{m}/n + O(1 + \bar{m}^2/n^3)$), the all-odd-prime-power $p \ge 3$ non-asymptotic $\frac{3}{14} n^{1/6} + \frac{3}{7}$ ratio, the all-integer $n \ge 5^6$ universal-vertex-padded $\Omega(n^{1/6})$ lower bound, and the exact diameter-$2$ phase-transition analysis ($\beta^* = 1/2$, critical constants $\frac{\sqrt{3}}{2}$ and $\sqrt{\frac{3}{2}}$) of Theorem 3.
- **Honest open frontier:**
  - Whether any *non*-complete-multipartite counterexample to Conjecture 8.13 (preprint 8.12) exists for $7 \le n \le 11$ remains open (while $n = 6, m = 6$ is exhaustively certified in exact rational arithmetic and all $33$ admissible complete multipartite graphs on $6 \le n \le 11$ are proved strictly inferior to $PK_{n,m}$).
  - Determining the exact sparse-regime threshold $m_{\mathrm{sparse}}(n)$ below which $PK_{n,m}$ *does* maximize $E_D(G)$ (in particular, whether $PK_{n,m}$ is extremal for all $\bar{m} \ge C n^{3/2}$, or whether higher-diameter graphs can beat $PK_{n,m}$ in the sparser regime $\beta > 1/2$) remains an attractive open problem.
  - Whether the **upper-bound inequality** $E_D(G) \le C_5(n, m)$ of Companion Conjecture 5 holds for all $n \ge 11$ (where AutoGraphiX searched $12 \le n \le 30$) remains open; its tightness clause ("tight if $G$ is a complete multipartite graph") already fails for unbalanced complete multipartite graphs such as $K_{5,4,3}$ ($n = 12, m = 47$, where $E_D(K_{5,4,3}) = 36 < 912/25 = C_5(12, 47)$).

---

## 9. References

1. M. Aouchiche and P. Hansen, *Distance spectra of graphs: A survey*, Linear Algebra and its Applications, 458:301–386, 2014 (Section 8, Conjecture 8.13, p. 377; official preprint GERAD `G-2013-81`, Nov. 2013, Conjecture 8.12, p. 52). DOI `10.1016/j.laa.2014.06.010`.
2. G. Caporossi, E. Chasset, and B. Furtula, *Some Conjectures and Properties on Distance Energy*, Les Cahiers du GERAD `G-2009-64`, October 2009, pp. 1–7 (Section 3, Conjectures 1, 4, and 5, p. 6).
3. G. Indulal, I. Gutman, and A. Vijayakumar, *On distance energy of graphs*, MATCH Communications in Mathematical and in Computer Chemistry, 60(2):461–472, 2008.
4. B. Zhou and A. Ilić, *On Distance Spectral Radius and Distance Energy of Graphs*, MATCH Communications in Mathematical and in Computer Chemistry, 64(1):261–280, 2010 (`arXiv:1101.4393`, Theorem 10).
5. L. Šoltés, *Transmission in graphs: a bound and vertex removing*, Mathematica Slovaca, 41(1):11–16, 1991.
6. R. L. Graham and H. O. Pollak, *On the addressing problem for loop switching*, Bell System Technical Journal, 50(8):2495–2519, 1971.
7. R. L. Graham and L. Lovász, *Distance matrix polynomials of trees*, Advances in Mathematics, 29(1):60–88, 1978.
8. D. Stevanović, M. Milošević, P. Hič, and M. Pokorný, *Proof of a conjecture on distance energy of complete multipartite graphs*, MATCH Communications in Mathematical and in Computer Chemistry, 70(1):157–162, 2013.
9. X. Zhang, *On the distance energy of complete multipartite graphs*, Linear Algebra and its Applications, 450:108–120, 2014.
10. W. So, *A shorter proof of the distance energy of complete multipartite graphs*, Special Matrices, 5(1):61–63, 2017. DOI `10.1515/spma-2017-0005`.
11. R. C. Díaz and O. Rojo, *Sharp upper bounds on the distance energies of a graph*, Linear Algebra and its Applications, 545:55–75, 2018. DOI `10.1016/j.laa.2018.01.032`.
12. S. Sun, K. C. Das, and Y. Shang, *On Maximal Distance Energy*, Mathematics, 9(4):360, 2021. DOI `10.3390/math9040360`.
13. B. Parvathalu and H. S. Ramane, *On diameter and distance energy of complement of regular graphs*, Algebraic Structures and Their Applications, 13(1):49–55, 2026 (Theorem 2.4). DOI `10.22034/as.2025.22111.1740`.
