# Complete Resolution of Aouchiche–Hansen Conjecture 7.14 / 7.6 (Fajtlowicz WOW-313) on Triangle-Free Graphs and Negative Distance Eigenvalues

## 1. Primary Problem Statement and Pedigree

**Primary Sources:**
1. Mustapha Aouchiche and Pierre Hansen, *"Distance spectra of graphs: A survey"*, **Linear Algebra and its Applications**, Vol. 458 (2014), pp. 301–386 (`doi:10.1016/j.laa.2014.06.010`; GERAD Technical Report `G-2013-81`, November 2013; 257 live citations in OpenCitations including 85 in 2023–2026, and 368 Semantic Scholar citations as of December 2026), Section 7: **Conjecture 7.14**, p. 370 (citing `WOW-313` as `[58]`) in the published version of record, corresponding to **Conjecture 7.6**, p. 46 (citing `[57]`) in GERAD `G-2013-81`.
2. Siemion Fajtlowicz, *Written on the Wall* (Conjectures made by Graffiti, July 2004 compilation, **Conjecture 313**, p. 82; connected-graph convention on p. 2):
   > *"313. If $G$ is a triangle-free graph then $\mathrm{size}/\mathrm{independence} \le \text{number of negative eigenvalues of the distance matrix}$."*

In Aouchiche and Hansen's survey (published *LAA* **458**, Conjecture 7.14, p. 370, citing `[58]`; identical text in GERAD `G-2013-81`, Conjecture 7.6, p. 46, citing `[57]`), the conjecture and its accompanying AutoGraphiX extremal observation are stated verbatim as:
> *"Conjecture 7.14 (WOW-313 in [58]) For a connected triangle free graph $G$, $m/\alpha \le p_-(D)$, where $m$, $\alpha$ and $p_-(D)$ denote respectively the size, the independence number and the number of positive [sic: typographical error retained in both G-2013-81 and the published LAA article for 'negative', matching both the symbol $p_-(D)$ and WOW-313] distance eigenvalues of $G$. Experiments with AutoGraphiX confirm the above conjectures. It seems that equality holds only when $n$ is even, in which case, the extremal graphs are $K_{n/2, n/2} - M$, where $M$ is a perfect matching for $n \ge 8$."*

*(Remark on the printed typo:* Both the GERAD preprint and the published *LAA* 458 version of record print $m/\alpha \le p_-(D)$ while retaining the word "positive." Every counterexample family constructed below simultaneously refutes both the intended inequality $m/\alpha \le p_-(D)$ and the literal typographical reading $m/\alpha \le p_+(D)$, since $p_+(D(G_r)) = 2$ for all $r \ge 5$.)

### Notation and Conventions
All graphs $G = (V, E)$ in this document are finite, simple, and undirected. For a connected graph $G$ on $n = |V| \ge 1$ vertices:
- $m = m(G) = |E|$ is the size (number of edges),
- $\Delta = \Delta(G)$ is the maximum vertex degree,
- $\alpha = \alpha(G)$ is the independence number (maximum cardinality of a pairwise non-adjacent subset of $V$),
- $D(G) \in \mathbb{Z}^{n \times n}$ is the distance matrix, with entries $D(G)_{uv} = \mathrm{dist}_G(u, v)$,
- $(p_+(D(G)),\, p_0(D(G)),\, p_-(D(G)))$ is the inertia of the real symmetric matrix $D(G)$ (numbers of strictly positive, zero, and strictly negative eigenvalues, counted with multiplicity),
- $J_k \in \mathbb{Z}^{k \times k}$ is the all-ones matrix, $\mathbf{1}_k \in \mathbb{R}^k$ is the all-ones column vector, and $I_k$ is the $k \times k$ identity matrix,
- $H \square B$ denotes the Cartesian product of graphs $H$ and $B$: vertex set $V(H) \times V(B)$, where $(u_1, v_1)$ and $(u_2, v_2)$ are adjacent iff either ($u_1 = u_2$ and $v_1 v_2 \in E(B)$) or ($v_1 = v_2$ and $u_1 u_2 \in E(H)$).
- A connected graph $B$ is **transmission-regular** with transmission $\tau_B$ if $D(B)\mathbf{1}_{|V(B)|} = \tau_B \mathbf{1}_{|V(B)|}$.

---

## 2. Summary of Main Results

We give a complete structural resolution of Conjecture 7.14 (`WOW-313`; GERAD Conjecture 7.6) and its accompanying extremal-graph claim:

1. **Theorem 1 (Universal Lower Bound for Triangle-Free Graphs):** For every connected triangle-free graph $G$, $p_-(D(G)) \ge \Delta(G)$. (Elementary via the isometric star $K_{1,\Delta}$ and Cauchy interlacing.)
2. **Theorem 2 (Complete Positive Resolution for Bipartite Graphs):** For every connected **bipartite** graph $G$ on $n \ge 2$ vertices,
   $$\frac{m(G)}{\alpha(G)} \;\le\; \frac{n}{2\lceil n/2 \rceil}\,\Delta(G) \;\le\; \Delta(G) \;\le\; p_-(D(G)).$$
   In particular, Conjecture 7.14 (`WOW-313`) holds for **all** connected bipartite graphs (with trivial equality $m/\alpha = p_-(D) = 0$ at $K_1$), holds **strictly** for every odd-order connected bipartite graph on $n \ge 3$ vertices, and for $n \ge 2$ achieves equality $m(G)/\alpha(G) = p_-(D(G))$ if and only if $G$ is $\Delta$-regular and $p_-(D(G)) = \Delta(G)$ (which automatically forces $n$ even and $\alpha(G) = n/2$).
3. **Theorem 3 (Explicit Infinite Counterexample Families Refuting Conjecture 7.14 / `WOW-313`):** The conjecture is **false** for connected non-bipartite triangle-free graphs. Specifically:
   - **Family A:** $G_r = C_5 \square (K_{r,r} - M)$ ($n = 10r$, $m = 5r(r+1)$, $\alpha = 4r$, $p_-(D(G_r)) = r + 3$ for all $r \ge 4$) satisfies
     $$\frac{m(G_r)}{\alpha(G_r)} - p_-(D(G_r)) = \frac{5}{4}(r + 1) - (r + 3) = \frac{r - 7}{4} > 0 \qquad \text{for every integer } r \ge 8.$$
     The smallest member $G_8 = C_5 \square (K_{8,8} - M)$ has $n = 80$, $m = 360$, $\alpha = 32$, $\frac{m}{\alpha} = \frac{45}{4} = 11.25 > 11 = p_-(D(G_8))$, and $p_+(D(G_8)) = 2$.
   - **Alternative order-$80$ family:** $M_8 \square (K_{r,r} - M)$, where $M_8 = C_8(1,4)$ is the $8$-vertex Möbius ladder ($\alpha(M_8) = 3$, $p_-(D(M_8)) = 5$), strictly refutes the conjecture for every $r \ge 5$, starting at $n = 80$ ($m = 280$, $\alpha = 30$, $\frac{m}{\alpha} = \frac{28}{3} > 9 = p_-$).
   - **Family B (Hypercube products):** $C_5 \square Q_d$ ($n = 5 \cdot 2^d$, $\alpha = 2^{d+1}$, $p_- = d + 4$) strictly refutes the conjecture for every $d \ge 7$ ($\frac{m}{\alpha} - p_- = \frac{d - 6}{4} > 0$).
   - **Family C (Clebsch products):** $\mathrm{Cl} \square (K_{r,r} - M)$, where $\mathrm{Cl} = \mathrm{srg}(16, 5, 0, 2)$ is the Clebsch graph, strictly refutes the conjecture for every $r \ge 5$ (starting at $n = 160$, $\frac{m}{\alpha} = \frac{72}{5} = 14.4 > 14 = p_-$) with asymptotic violation ratio $\frac{8}{5} = 1.6$.
4. **Theorem 4 (Unbounded Violation Ratio):** Over all connected triangle-free graphs $G$ on $n \ge 2$ vertices (excluding the trivial $0/0$ case $K_1$), the ratio is unbounded:
   $$\sup_{\substack{G \text{ connected, triangle-free} \\ |V(G)| \ge 2}} \frac{m(G) / \alpha(G)}{p_-(D(G))} \;=\; +\infty.$$
   This combines the Cartesian-product negative-inertia bound valid for *arbitrary* connected factors $H$ (Zhang–Godsil [2013]; explicit one-transmission-regular block reduction in Lemma 1(2)) with a self-contained Erdős triangle-deletion and component-bridging construction.
5. **Theorem 5 (Refutation of the Extremal-Graph Uniqueness Claim):** Even within the bipartite class where $m/\alpha \le p_-(D)$ holds, equality is **not** restricted to crown graphs $K_{n/2,n/2} - M$:
   - Infinitely many non-crown bipartite graphs attain $m/\alpha = p_-(D)$, including every hypercube $Q_d$ ($d \ge 4$, $n = 2^d \ge 16$, following directly from Indulal's [2009] spectrum) and every product $K_2 \square (K_{r,r} - M)$ ($r \ge 4$, $n = 4r \ge 16$); more generally, the bipartite equality class $\mathcal{E}$ is closed under Cartesian products of factors from $\{K_2\} \cup \{K_{r,r} - M : r \ge 4\}$, and every product of two or more such factors of order $n \ge 16$ is strictly non-crown (whereas $Q_2 = C_4$ has $n = 4 < 8$ and $Q_3 = K_2^{\square 3} \cong K_{4,4} - M$ is itself the order-$8$ crown).
   - Exact equality also holds for connected **non-bipartite** triangle-free graphs, including the three explicit graphs $M_8 \square (K_{4,4} - M)$ ($n = 64$, $m/\alpha = p_- = 8$), $C_5 \square (K_{7,7} - M)$ ($n = 70$, $m/\alpha = p_- = 10$), and $C_5 \square Q_6$ ($n = 320$, $m/\alpha = p_- = 10$).

---

## 3. Theorem 1: Universal Lower Bound for Triangle-Free Graphs

**Theorem 1.** *For every connected triangle-free graph $G$,*
$$p_-(D(G)) \;\ge\; \Delta(G).$$

**Proof.** If $n = 1$, then $\Delta(K_1) = 0 = p_-(D(K_1))$. Assume $n \ge 2$, so $\Delta = \Delta(G) \ge 1$. Choose a vertex $v \in V(G)$ with $\deg_G(v) = \Delta$, and set $S = \{v\} \cup N_G(v)$, so $|S| = \Delta + 1$.

For every $u \in N_G(v)$, we have $\mathrm{dist}_G(v, u) = 1$. For every pair of distinct neighbors $u, w \in N_G(v)$, triangle-freeness of $G$ implies $uw \notin E(G)$, so $\mathrm{dist}_G(u, w) \ge 2$; on the other hand $u - v - w$ is a path of length $2$ in $G$, so $\mathrm{dist}_G(u, w) = 2$. Therefore the principal submatrix $D(G)[S]$ coincides identically with the distance matrix of the star $K_{1,\Delta}$:
$$D(G)[S] \;=\; D(K_{1,\Delta}) \;=\; \begin{pmatrix} 0 & \mathbf{1}_\Delta^T \\ \mathbf{1}_\Delta & 2(J_\Delta - I_\Delta) \end{pmatrix}.$$

We compute the exact spectrum of $D(K_{1,\Delta})$ directly (note that $p_-(D(K_{1,\Delta})) = \Delta$ is also a special case of the Graham–Pollak theorem for trees [Graham & Pollak, 1971]):
1. For any vector $x \in \mathbb{R}^\Delta$ satisfying $\mathbf{1}_\Delta^T x = 0$ (a subspace of dimension $\Delta - 1$),
   $$D(K_{1,\Delta}) \begin{pmatrix} 0 \\ x \end{pmatrix} = \begin{pmatrix} \mathbf{1}_\Delta^T x \\ 2(J_\Delta - I_\Delta) x \end{pmatrix} = \begin{pmatrix} 0 \\ -2x \end{pmatrix} = -2 \begin{pmatrix} 0 \\ x \end{pmatrix},$$
   yielding the eigenvalue $-2 < 0$ with multiplicity $\Delta - 1$.
2. On the orthogonal $2$-dimensional complement spanned by the orthonormal basis $e_1 = (1, \mathbf{0}_\Delta^T)^T$ and $e_2 = (0, \Delta^{-1/2} \mathbf{1}_\Delta^T)^T$, $D(K_{1,\Delta})$ acts via the symmetric $2 \times 2$ matrix
   $$\widetilde{M}_\Delta = \begin{pmatrix} 0 & \sqrt{\Delta} \\ \sqrt{\Delta} & 2(\Delta - 1) \end{pmatrix}.$$
   Since $\det(\widetilde{M}_\Delta) = -\Delta < 0$ for all $\Delta \ge 1$, the two eigenvalues of $\widetilde{M}_\Delta$, namely
   $$\mu_{\pm} = (\Delta - 1) \pm \sqrt{(\Delta - 1)^2 + \Delta},$$
   satisfy $\mu_+ > 0$ and $\mu_- < 0$.

Thus $D(K_{1,\Delta})$ has exact inertia $(1, 0, \Delta)$, and in particular $p_-(D(G)[S]) = \Delta$. By Cauchy's Interlacing Theorem for principal submatrices of real symmetric matrices, the $\Delta$ smallest eigenvalues $\lambda_{n-\Delta+1} \ge \dots \ge \lambda_n$ of $D(G)$ satisfy $\lambda_{n-\Delta+j} \le \mu_{j+1} < 0$ for $j = 1, \dots, \Delta$ (where $\mu_1 > 0 > \mu_2 \ge \dots \ge \mu_{\Delta+1}$ are the eigenvalues of $D(G)[S]$). Hence $p_-(D(G)) \ge \Delta(G)$. $\blacksquare$

*Remark (necessity of triangle-freeness):* Connecting the four leaves of $K_{1,4}$ into a $4$-cycle to form the wheel $W_4 = K_1 + C_4$ (introducing triangles while keeping $\Delta = 4$) reduces the negative distance inertia from $4$ to $3 < \Delta$ (exact inertia $(1, 1, 3)$, verified in `verify.py`).

---

## 4. Theorem 2: Complete Positive Resolution for Bipartite Graphs

**Theorem 2.** *Let $G$ be a connected bipartite graph on $n \ge 2$ vertices. Then:*
1. *Conjecture 7.14 (`WOW-313`) holds:*
   $$\frac{m(G)}{\alpha(G)} \;\le\; \frac{n}{2\lceil n/2 \rceil}\,\Delta(G) \;\le\; \Delta(G) \;\le\; p_-(D(G)).$$
2. *If $n$ is odd, the inequality is strict:*
   $$\frac{m(G)}{\alpha(G)} \;\le\; \frac{n}{n + 1}\,\Delta(G) \;<\; \Delta(G) \;\le\; p_-(D(G)).$$
3. *Equality $\frac{m(G)}{\alpha(G)} = p_-(D(G))$ holds if and only if $G$ is $\Delta$-regular and $p_-(D(G)) = \Delta(G)$ (which automatically implies $n$ is even and $\alpha(G) = n/2$).*

**Proof.** Let $V(G) = A \sqcup B$ be a bipartition of $G$. Both $A$ and $B$ are independent sets, so
$$\alpha(G) \;\ge\; \max(|A|, |B|) \;\ge\; \lceil n/2 \rceil \;\ge\; 1.$$
By the handshaking lemma, $2m(G) = \sum_{v \in V(G)} \deg_G(v) \le n \Delta(G)$, with equality if and only if $G$ is $\Delta$-regular. Since $G$ is connected and $n \ge 2$, we have $\Delta(G) \ge 1$. Combining these two bounds with Theorem 1 (as every bipartite graph is triangle-free) gives
$$\frac{m(G)}{\alpha(G)} \;\le\; \frac{n\Delta(G)/2}{\lceil n/2 \rceil} \;=\; \frac{n}{2\lceil n/2 \rceil}\,\Delta(G) \;\le\; \Delta(G) \;\le\; p_-(D(G)),$$
proving (1). If $n$ is odd, then $2\lceil n/2 \rceil = n + 1 > n$ and $\Delta(G) \ge 1$, so $\frac{n}{n+1}\Delta(G) < \Delta(G)$, proving (2).

For (3), if $\frac{m(G)}{\alpha(G)} = p_-(D(G))$, every inequality in (1) must be an equality; hence $2m(G) = n\Delta(G)$ (so $G$ is $\Delta$-regular) and $p_-(D(G)) = \Delta(G)$. Conversely, suppose $G$ is connected, bipartite, $\Delta$-regular ($n \ge 2 \implies \Delta \ge 1$), and $p_-(D(G)) = \Delta$. Counting edges between $A$ and $B$ yields $\Delta |A| = m(G) = \Delta |B|$, so $|A| = |B| = n/2$ (hence $n$ is even) and $m(G) = n\Delta/2$. Moreover, for every subset $S \subseteq A$, counting edges incident to $S$ gives $\Delta |S| = |E(S, N_G(S))| \le \Delta |N_G(S)|$, so $|N_G(S)| \ge |S|$; by Hall's Marriage Theorem, $G$ admits a perfect matching of $n/2$ edges. Because any independent set contains at most one endpoint of each matching edge, $\alpha(G) \le n/2$; since $A$ is independent of size $n/2$, we conclude $\alpha(G) = n/2$. Therefore
$$\frac{m(G)}{\alpha(G)} \;=\; \frac{n\Delta/2}{n/2} \;=\; \Delta \;=\; p_-(D(G)). \qquad \blacksquare$$

*Remark:* Theorem 2 explains why previous computational searches (AutoGraphiX experiments reported by Aouchiche–Hansen, and exhaustive/heuristic searches over small orders $n \le 17$) found no violations and observed equality only on even-order regular bipartite graphs: **any counterexample to `WOW-313` must be non-bipartite**, and any regular graph attaining $m/\alpha > p_-(D)$ must simultaneously achieve $\alpha(G) < n/2$ and a distance-matrix negative inertia close to its degree.

---

## 5. Cartesian-Product Distance Inertia Lemma

To construct explicit counterexamples and prove unbounded violation ratios, we record a self-contained inertia decomposition for Cartesian products $H \square B$ where only the second factor $B$ need be transmission-regular. *(Predecessor credit: For two transmission-regular factors, Case 3 below is Indulal's theorem [G. Indulal, "Distance spectrum of graph compositions", Ars Mathematica Contemporanea 2 (2009), 93–100, Theorem 2.1; surveyed as Theorem 4.5 in Aouchiche–Hansen, LAA 458 (2014), p. 328]. For **arbitrary** connected Cartesian factors, negative-inertia subadditivity $p_-(D(H \square B)) \le p_-(D(H)) + p_-(D(B))$ already follows from the Kronecker-sum inertia theorem of Zhang and Godsil [*Discrete Math.* 313(16) (2013), 1655–1664, DOI `10.1016/j.disc.2013.04.013`; surveyed as Theorem 2.20 in Aouchiche–Hansen (2014), p. 311; cf. Cioabă et al., §3]. Lemma 1(1)–(2) gives the explicit one-transmission-regular block reduction $p_-(D(H \square B)) = p_-(b\,D(H) + \tau_B J_h) + p_-(D(B))$ and the $h - 1 + p_-(D(B))$ bound used in Theorem 4.)*

**Lemma 1 (Cartesian-Product Distance Inertia).** *Let $H$ and $B$ be connected graphs on $h \ge 1$ and $b \ge 1$ vertices, respectively, and suppose $B$ is transmission-regular with $D(B)\mathbf{1}_b = \tau_B \mathbf{1}_b$ ($\tau_B \ge 0$). Then:*
1. *The distance matrix $D(H \square B) = D(H) \otimes J_b + J_h \otimes D(B)$ decomposes orthogonally into three $D(H \square B)$-invariant subspaces:*
   - *$U_1 = \mathbb{R}^h \otimes \mathrm{span}(\mathbf{1}_b)$ ($\dim = h$), on which $D(H \square B)$ is unitarily similar to $b\,D(H) + \tau_B J_h$;*
   - *$U_2 = \mathrm{span}(\mathbf{1}_h) \otimes \mathbf{1}_b^\perp$ ($\dim = b - 1$), on which $D(H \square B)$ is unitarily similar to $h\,D(B)|_{\mathbf{1}_b^\perp}$;*
   - *$U_3 = \mathbf{1}_h^\perp \otimes \mathbf{1}_b^\perp$ ($\dim = (h-1)(b-1)$), on which $D(H \square B)$ acts as the zero operator.*
2. *Consequently,*
   $$p_-\bigl(D(H \square B)\bigr) \;=\; p_-\bigl(b\,D(H) + \tau_B J_h\bigr) + p_-(D(B)) \;\le\; p_-(D(H)) + p_-(D(B)).$$
   *If $h \ge 2$, then also $p_-(b\,D(H) + \tau_B J_h) \le h - 1$, hence $p_-(D(H \square B)) \le h - 1 + p_-(D(B))$.*
3. *(Indulal [2009], Case 1) If $H$ is also transmission-regular with $D(H)\mathbf{1}_h = \tau_H \mathbf{1}_h$, then $U_1$ splits further into $\mathrm{span}(\mathbf{1}_h \otimes \mathbf{1}_b)$ (eigenvalue $b\tau_H + h\tau_B$) and $\mathbf{1}_h^\perp \otimes \mathrm{span}(\mathbf{1}_b)$ (unitarily similar to $b\,D(H)|_{\mathbf{1}_h^\perp}$). In particular,*
   $$\mathrm{spec}\bigl(D(H \square B)\bigr) = \{b\tau_H + h\tau_B\} \,\cup\, b \cdot \mathrm{spec}\bigl(D(H)|_{\mathbf{1}_h^\perp}\bigr) \,\cup\, h \cdot \mathrm{spec}\bigl(D(B)|_{\mathbf{1}_b^\perp}\bigr) \,\cup\, \bigl\{0^{(h-1)(b-1)}\bigr\},$$
   *and*
   $$p_-\bigl(D(H \square B)\bigr) \;=\; p_-(D(H)) + p_-(D(B)).$$

**Proof.** Shortest-path distances in Cartesian products are additive: $\mathrm{dist}_{H \square B}((u_1, v_1), (u_2, v_2)) = \mathrm{dist}_H(u_1, u_2) + \mathrm{dist}_B(v_1, v_2)$. Under the lexicographic ordering of $V(H) \times V(B)$, this reads $D(H \square B) = D(H) \otimes J_b + J_h \otimes D(B)$.

The subspaces $U_1, U_2, U_3$ are pairwise orthogonal in $\mathbb{R}^h \otimes \mathbb{R}^b$ and their dimensions sum to $h + (b - 1) + (h - 1)(b - 1) = hb$. We check the action of $D(H \square B)$ on each:
- On $U_1$: for any $x \in \mathbb{R}^h$, using $J_b \mathbf{1}_b = b\mathbf{1}_b$ and $D(B)\mathbf{1}_b = \tau_B \mathbf{1}_b$,
  $$D(H \square B)\!\left(x \otimes \tfrac{1}{\sqrt{b}}\mathbf{1}_b\right) = \bigl((b\,D(H) + \tau_B J_h)x\bigr) \otimes \tfrac{1}{\sqrt{b}}\mathbf{1}_b \in U_1.$$
  Since $x \mapsto x \otimes \frac{1}{\sqrt{b}}\mathbf{1}_b$ is an isometry $\mathbb{R}^h \to U_1$, $D(H \square B)|_{U_1}$ is unitarily similar to $b\,D(H) + \tau_B J_h$.
- On $U_2$: for any $y \in \mathbf{1}_b^\perp$, we have $J_b y = \mathbf{0}$, $J_h \mathbf{1}_h = h\mathbf{1}_h$, and $\mathbf{1}_b^T D(B) y = (D(B)\mathbf{1}_b)^T y = \tau_B (\mathbf{1}_b^T y) = 0$ (so $D(B)y \in \mathbf{1}_b^\perp$). Hence
  $$D(H \square B)\!\left(\tfrac{1}{\sqrt{h}}\mathbf{1}_h \otimes y\right) = \tfrac{1}{\sqrt{h}}\mathbf{1}_h \otimes \bigl(h\,D(B)y\bigr) \in U_2,$$
  so $D(H \square B)|_{U_2}$ is unitarily similar to $h\,D(B)|_{\mathbf{1}_b^\perp}$. Because $D(B)\mathbf{1}_b = \tau_B \mathbf{1}_b$ with $\tau_B \ge 0$, every strictly negative eigenvalue of $D(B)$ lies in $\mathbf{1}_b^\perp$, so $p_-(h\,D(B)|_{\mathbf{1}_b^\perp}) = p_-(D(B))$.
- On $U_3$: for $x \in \mathbf{1}_h^\perp$ and $y \in \mathbf{1}_b^\perp$, $J_b y = \mathbf{0}$ and $J_h x = \mathbf{0}$, so $D(H \square B)(x \otimes y) = \mathbf{0}$.

Summing negative inertias over $U_1 \oplus U_2 \oplus U_3$ yields $p_-(D(H \square B)) = p_-(b\,D(H) + \tau_B J_h) + p_-(D(B))$. Since $\tau_B J_h = \tau_B \mathbf{1}_h \mathbf{1}_h^T \succeq 0$ is positive semidefinite, Weyl's monotonicity theorem gives $\lambda_i(b\,D(H) + \tau_B J_h) \ge \lambda_i(b\,D(H))$ for all $i = 1, \dots, h$, whence $p_-(b\,D(H) + \tau_B J_h) \le p_-(b\,D(H)) = p_-(D(H))$. Moreover, when $h \ge 2$, $\mathbf{1}_h^T (b\,D(H) + \tau_B J_h)\mathbf{1}_h > 0$, so $b\,D(H) + \tau_B J_h$ has at least one strictly positive eigenvalue and therefore at most $h - 1$ negative eigenvalues.

Finally, if $D(H)\mathbf{1}_h = \tau_H \mathbf{1}_h$ ($\tau_H \ge 0$), then $(b\,D(H) + \tau_B J_h)\mathbf{1}_h = (b\tau_H + h\tau_B)\mathbf{1}_h$ (nonnegative) while on $\mathbf{1}_h^\perp$ we have $J_h x = \mathbf{0}$ and $D(H)x \in \mathbf{1}_h^\perp$, so $(b\,D(H) + \tau_B J_h)|_{\mathbf{1}_h^\perp} = b\,D(H)|_{\mathbf{1}_h^\perp}$, giving (3). $\blacksquare$

### Exact Distance Spectra of the Building-Block Factors

We record the exact distance spectra of the four transmission-regular factors used in Theorems 3 and 5:

1. **Five-cycle $C_5$:** $D(C_5)$ is the $5 \times 5$ circulant matrix with first row $(0, 1, 2, 2, 1)$, transmission $\tau_{C_5} = 6$, and eigenvalues
   $$\lambda_0 = 6, \qquad \lambda_1 = \lambda_4 = 2\cos\!\left(\tfrac{2\pi}{5}\right) + 4\cos\!\left(\tfrac{4\pi}{5}\right) = \frac{-3 - \sqrt{5}}{2} < 0, \qquad \lambda_2 = \lambda_3 = \frac{-3 + \sqrt{5}}{2} < 0$$
   (since $3^2 = 9 > 5$). Thus $D(C_5)$ has exact inertia $(1, 0, 4)$, and on $\mathbf{1}_5^\perp$ satisfies $D(C_5)^2 + 3 D(C_5) + I_5 = 0$.
2. **Crown graph $K_{r,r} - M$ ($r \ge 3$):** Vertices $L \sqcup R$ with $L = \{a_0, \dots, a_{r-1}\}$, $R = \{b_0, \dots, b_{r-1}\}$, edges $\{a_i, b_j\}$ for all $i \ne j$. Connected and $(r-1)$-regular for $r \ge 3$: any two distinct vertices in $L$ share a common neighbor $b_k$ ($k \notin \{i, j\}$, existing since $r \ge 3$) so have distance $2$, while matched vertices $a_i, b_i$ have no common neighbor (bipartiteness) and path $a_i - b_j - a_k - b_i$ of length $3$. Hence
   $$D(K_{r,r} - M) = \begin{pmatrix} 2(J_r - I_r) & J_r + 2I_r \\ J_r + 2I_r & 2(J_r - I_r) \end{pmatrix}.$$
   Its orthogonal eigenbasis is immediate:
   - $\mathbf{1}_L + \mathbf{1}_R$ (mult $1$): eigenvalue $2(r - 1) + (r + 2) = 3r = \tau_{K_{r,r}-M} > 0$,
   - $\mathbf{1}_L - \mathbf{1}_R$ (mult $1$): eigenvalue $2(r - 1) - (r + 2) = r - 4$,
   - $w \oplus w$ for $w \in \mathbf{1}_r^\perp$ (mult $r - 1$): eigenvalue $-2 + 2 = 0$,
   - $w \oplus (-w)$ for $w \in \mathbf{1}_r^\perp$ (mult $r - 1$): eigenvalue $-2 - 2 = -4 < 0$.
   Therefore $D(K_{r,r} - M)$ has exact inertia $(1, 2, 3)$ for $r = 3$, $(1, 4, 3)$ for $r = 4$, and $(2, r - 1, r - 1)$ for all $r \ge 5$; in particular,
   $$p_-(D(K_{r,r} - M)) = r - 1 \qquad \text{for every } r \ge 4.$$
3. **Hypercube $Q_d = K_2^{\square d}$ ($d \ge 1$):** By induction on $d$ using Lemma 1(3) from $D(K_2) = \begin{pmatrix}0&1\\1&0\end{pmatrix}$ ($\tau_{K_2} = 1$, $\mathrm{spec} = \{1, -1\}$), $Q_d$ is transmission-regular with $\tau_{Q_d} = d \cdot 2^{d-1}$ and exact distance spectrum
   $$\mathrm{spec}(D(Q_d)) = \bigl\{(d \cdot 2^{d-1})^{(1)},\; 0^{(2^d - d - 1)},\; (-2^{d-1})^{(d)}\bigr\},$$
   so $D(Q_d)$ has exact inertia $(1,\; 2^d - d - 1,\; d)$ for all $d \ge 1$.
4. **Triangle-freeness and independence of Cartesian products:**
   - A Cartesian product $H \square B$ is triangle-free if and only if both $H$ and $B$ are triangle-free: every edge changes exactly one coordinate, so in any $3$-cycle all three edges must change the same coordinate (otherwise a coordinate changed once could not return to its starting value), projecting to a triangle in $H$ or $B$.
   - Partitioning $V(H \square B) = \bigsqcup_{v \in V(B)} (V(H) \times \{v\})$ into $|V(B)|$ vertex-disjoint copies of $H$ gives the classical fiber upper bound (Vizing [1963]):
     $$\alpha(H \square B) \;\le\; |V(B)|\,\alpha(H).$$
   - If $B$ is bipartite with bipartition $V(B) = L \sqcup R$ and $H$ contains two disjoint independent sets $I_1, I_2 \subseteq V(H)$ of size $\alpha(H)$, then $I^* = (I_1 \times L) \cup (I_2 \times R)$ is an independent set of $H \square B$ of size $|V(B)|\,\alpha(H)$ (no internal edges within $I_1 \times L$ or $I_2 \times R$, and every pair between them differs in both coordinates). Hence $\alpha(H \square B) = |V(B)|\,\alpha(H)$ holds with exact equality (this equality criterion for bipartite $B$ and disjoint maximum independent sets of $H$ is due to Brešar and Zmazek [*Discrete Math.* 272 (2003), 263–268]).

---

## 6. Theorem 3: Explicit Infinite Counterexample Families Refuting Conjecture 7.14 (`WOW-313`)

**Theorem 3 (Refutation of Conjecture 7.14 / `WOW-313`).** *Conjecture 7.14 (`WOW-313`; GERAD Conjecture 7.6) is false. Specifically:*
1. *(Family A — smallest explicit family)* *For every integer $r \ge 3$, let $G_r = C_5 \square (K_{r,r} - M)$. Then $G_r$ is connected, triangle-free, and $(r+1)$-regular on $n = 10r$ vertices with $m = 5r(r+1)$ edges and exact independence number $\alpha(G_r) = 4r$. Its exact distance spectrum is*
   $$\mathrm{spec}(D(G_r)) = \Bigl\{ (27r)^{(1)},\;\; \bigl(5(r-4)\bigr)^{(1)},\;\; 0^{(9r - 5)},\;\; (-20)^{(r-1)},\;\; \bigl(-r(3+\sqrt{5})\bigr)^{(2)},\;\; \bigl(-r(3-\sqrt{5})\bigr)^{(2)} \Bigr\}$$
   *(combining $5(r-4) = 0$ into the zero multiplicity at $r = 4$). For every $r \ge 4$, $p_-(D(G_r)) = r + 3$, and*
   $$\frac{m(G_r)}{\alpha(G_r)} - p_-(D(G_r)) = \frac{5}{4}(r + 1) - (r + 3) = \frac{r - 7}{4}.$$
   *Consequently, $G_r$ strictly refutes Conjecture 7.14 (`WOW-313`) for every integer $r \ge 8$ (and also refutes $m/\alpha \le p_+(D)$ since $p_+(D(G_r)) = 2$ for all $r \ge 5$). At $r = 8$, $G_8$ has $n = 80$, $m = 360$, $\alpha = 32$, $\frac{m}{\alpha} = \frac{45}{4} = 11.25 > 11 = p_-(D(G_8))$.*
2. *(Family B — hypercube products)* *For every integer $d \ge 1$, $F_d = C_5 \square Q_d$ is connected, triangle-free, $(d+2)$-regular on $n = 5 \cdot 2^d$ vertices with $m = 5(d+2)2^{d-1}$, exact independence number $\alpha(F_d) = 2^{d+1}$, and exact distance inertia $(1,\; 5\cdot 2^d - d - 5,\; d + 4)$. Hence*
   $$\frac{m(F_d)}{\alpha(F_d)} - p_-(D(F_d)) = \frac{5}{4}(d + 2) - (d + 4) = \frac{d - 6}{4} > 0 \qquad \text{for every integer } d \ge 7.$$
3. *(Alternative order-$80$ and Clebsch families)*
   - *For $M_8 = C_8(1, 4)$ (the $8$-vertex, $3$-regular triangle-free Möbius ladder with $\alpha(M_8) = 3$, disjoint maximum independent sets $\{0, 2, 5\}$ and $\{1, 3, 6\}$, and $p_-(D(M_8)) = 5$), the product $M_8 \square (K_{r,r} - M)$ ($n = 16r$, $m = 8r(r+2)$, $\alpha = 6r$, $p_- = r + 4$ for $r \ge 4$) satisfies $\frac{m}{\alpha} - p_- = \frac{r - 4}{3} > 0$ for all $r \ge 5$, giving a second order-$80$ counterexample at $r = 5$ ($\frac{m}{\alpha} = \frac{28}{3} > 9 = p_-$).*
   - *For the Clebsch graph $\mathrm{Cl} = \mathrm{srg}(16, 5, 0, 2)$ ($\alpha(\mathrm{Cl}) = 5$, disjoint maximum independent sets $I_1 = \{0, 7, 9, 10, 12\}$ and $I_2 = \{1, 6, 8, 11, 13\}$ in the $\mathbb{Z}_2^4$ labeling with edges of Hamming weight $1$ or $4$, and $D(\mathrm{Cl}) = 2J_{16} - 2I_{16} - A(\mathrm{Cl})$ having spectrum $\{25^{(1)}, 1^{(5)}, (-3)^{(10)}\}$, so $p_-(D(\mathrm{Cl})) = 10$), the product $\mathrm{Cl} \square (K_{r,r} - M)$ ($n = 32r$, $m = 16r(r+4)$, $\alpha = 10r$, $p_- = r + 9$ for $r \ge 4$) satisfies $\frac{m}{\alpha} - p_- = \frac{3r - 13}{5} > 0$ for all $r \ge 5$ (smallest at $n = 160$: $\frac{m}{\alpha} = \frac{72}{5} = 14.4 > 14 = p_-$) and attains asymptotic ratio $\frac{m/\alpha}{p_-} \to \frac{8}{5} = 1.6$.*

**Proof.**
*(1)* For $r \ge 3$, both $C_5$ and $K_{r,r} - M$ are connected, triangle-free, and transmission-regular with $(h, \tau_H) = (5, 6)$ and $(b, \tau_B) = (2r, 3r)$. Hence $G_r = C_5 \square (K_{r,r} - M)$ is connected, triangle-free, and $(2 + r - 1) = (r+1)$-regular on $n = 10r$ vertices with $m = \frac{10r(r+1)}{2} = 5r(r+1)$ edges. Since $C_5$ has $\alpha(C_5) = 2$ and disjoint maximum independent sets $I_1 = \{0, 2\}$ and $I_2 = \{1, 3\}$, Section 5 yields $\alpha(G_r) = 2r \cdot 2 = 4r$ with explicit maximum independent set $(\{0, 2\} \times L) \cup (\{1, 3\} \times R)$.

Applying Lemma 1(3) to $D(C_5)$ and $D(K_{r,r}-M)$ gives the exact multiset of eigenvalues of $D(G_r)$:
- On $W_{11}$ (mult $1$): $2r \cdot 6 + 5 \cdot 3r = 27r > 0$.
- On $\mathbf{1}_5^\perp \otimes \mathrm{span}(\mathbf{1}_{2r})$ (mult $4$): $2r \cdot \left\{\frac{-3-\sqrt{5}}{2}^{(2)}, \frac{-3+\sqrt{5}}{2}^{(2)}\right\} = \{-r(3+\sqrt{5})^{(2)}, -r(3-\sqrt{5})^{(2)}\}$, all $4$ strictly negative.
- On $\mathrm{span}(\mathbf{1}_5) \otimes \mathbf{1}_{2r}^\perp$ (mult $2r - 1$): $5 \cdot \{(r-4)^{(1)}, 0^{(r-1)}, (-4)^{(r-1)}\} = \{(5(r-4))^{(1)}, 0^{(r-1)}, (-20)^{(r-1)}\}$.
- On $\mathbf{1}_5^\perp \otimes \mathbf{1}_{2r}^\perp$ (mult $4(2r-1) = 8r - 4$): $0^{(8r - 4)}$.

Summing zero multiplicities gives $(r - 1) + (8r - 4) = 9r - 5$ (or $9r - 4 = 32$ at $r = 4$). For $r \ge 4$, $5(r - 4) \ge 0$, so the strictly negative eigenvalues are precisely the $4$ irrational eigenvalues and the $r - 1$ copies of $-20$, giving $p_-(D(G_r)) = r + 3$ (and $p_+(D(G_r)) = 2$ for $r \ge 5$). Finally,
$$\frac{m(G_r)}{\alpha(G_r)} - p_-(D(G_r)) = \frac{5r(r+1)}{4r} - (r + 3) = \frac{r - 7}{4},$$
which is strictly positive for every $r \ge 8$.

*(2)* For $F_d = C_5 \square Q_d$, $Q_d$ is connected, bipartite with balanced bipartition $A \sqcup B$ ($|A| = |B| = 2^{d-1}$), $d$-regular, and transmission-regular with $\tau_{Q_d} = d \cdot 2^{d-1}$ and $p_-(D(Q_d)) = d$. Thus $F_d$ is connected, triangle-free, $(d+2)$-regular on $n = 5 \cdot 2^d$ vertices with $m = 5(d+2)2^{d-1}$, exact $\alpha(F_d) = 2^d \cdot 2 = 2^{d+1}$ (witnessed by $(\{0, 2\} \times A) \cup (\{1, 3\} \times B)$), and by Lemma 1(3), $p_-(D(F_d)) = 4 + d$ (and $p_+(D(F_d)) = 1$). Therefore $\frac{m(F_d)}{\alpha(F_d)} - p_-(D(F_d)) = \frac{5}{4}(d+2) - (d+4) = \frac{d-6}{4} > 0$ for all $d \ge 7$.

*(3)* Both $M_8 = C_8(1, 4)$ and $\mathrm{Cl} = \mathrm{srg}(16, 5, 0, 2)$ are vertex-transitive (hence transmission-regular), connected, and triangle-free, each possessing a pair of disjoint maximum independent sets as displayed.
- For $M_8 = C_8(1, 4)$: distances from vertex $0$ are $d(0,0) = 0$, $d(0,1) = d(0,4) = d(0,7) = 1$, and $d(0,2) = d(0,3) = d(0,5) = d(0,6) = 2$ (using the paths $0-1-2$, $0-4-3$, $0-4-5$, $0-7-6$). Hence $D(M_8)$ is the $8 \times 8$ circulant matrix with first row $(0, 1, 2, 2, 1, 2, 2, 1)$, transmission $\tau_{M_8} = 11$, and circulant eigenvalues
  $$\lambda_k = \sum_{j=0}^{7} d(0, j)\cos\!\left(\tfrac{2\pi j k}{8}\right) = 2\cos\!\left(\tfrac{\pi k}{4}\right) + 4\cos\!\left(\tfrac{\pi k}{2}\right) + 4\cos\!\left(\tfrac{3\pi k}{4}\right) + (-1)^k \qquad (k = 0, \dots, 7).$$
  Evaluating directly yields:
  - $k = 0$: $\lambda_0 = 11 > 0$ (mult $1$),
  - $k = 3, 5$: $\lambda_3 = \lambda_5 = \sqrt{2} - 1 > 0$ (mult $2$),
  - $k = 4$: $\lambda_4 = -1 < 0$ (mult $1$),
  - $k = 2, 6$: $\lambda_2 = \lambda_6 = -3 < 0$ (mult $2$),
  - $k = 1, 7$: $\lambda_1 = \lambda_7 = -1 - \sqrt{2} < 0$ (mult $2$).
  Thus $D(M_8)$ has exact inertia $(3, 0, 5)$ (and trace $11 + 2(\sqrt{2}-1) - 1 - 6 - 2(1+\sqrt{2}) = 0$). Applying Lemma 1(3) gives $p_-(D(M_8 \square (K_{r,r}-M))) = 5 + r - 1 = r + 4$ for every $r \ge 4$, while $m = 8r(3 + r - 1) = 8r(r + 2)$ and $\alpha = 6r$, yielding $\frac{m}{\alpha} - p_- = \frac{4}{3}(r + 2) - (r + 4) = \frac{r - 4}{3} > 0$ for all $r \ge 5$.
- For $\mathrm{Cl} = \mathrm{srg}(16, 5, 0, 2)$: its diameter is $2$ ($\mu = 2 > 0$), so $D(\mathrm{Cl}) = A + 2(J_{16} - I_{16} - A) = 2J_{16} - 2I_{16} - A$. From the standard strongly regular adjacency equation $A^2 + 2A - 3I_{16} = 2J_{16}$, the adjacency spectrum of $\mathrm{Cl}$ is $\{5^{(1)}, 1^{(10)}, (-3)^{(5)}\}$, so the distance spectrum of $\mathrm{Cl}$ is $\{25^{(1)}, (-3)^{(10)}, 1^{(5)}\}$ and $p_-(D(\mathrm{Cl})) = 10$. That $\alpha(\mathrm{Cl}) = 5$ is certified exhaustively over all $2^{16}$ subsets in `verify.py` (with disjoint witness pair $I_1, I_2$ of size $5$). By Lemma 1(3), $p_-(D(\mathrm{Cl} \square (K_{r,r}-M))) = 10 + r - 1 = r + 9$ for $r \ge 4$, while $m = 16r(5 + r - 1) = 16r(r + 4)$ and $\alpha = 10r$, giving $\frac{m}{\alpha} - p_- = \frac{8}{5}(r+4) - (r+9) = \frac{3r - 13}{5} > 0$ for all $r \ge 5$. $\blacksquare$

---

## 7. Theorem 4: Unbounded Violation Ratio

**Theorem 4 (Unbounded Violation Ratio).** *Over all connected triangle-free graphs $G$ on at least two vertices (where $p_-(D(G)) \ge \Delta(G) \ge 1$, avoiding $0/0$ at $K_1$),*
$$\sup_{\substack{G \text{ connected, triangle-free} \\ |V(G)| \ge 2}} \frac{m(G) / \alpha(G)}{p_-(D(G))} \;=\; +\infty.$$

**Proof.** We combine a general product amplification bound with a self-contained probabilistic construction of connected triangle-free graphs of arbitrarily small independence ratio $\alpha(H)/|V(H)|$.

**Step 1 (Product Amplification Bound).** Let $H$ be *any* connected triangle-free graph on $h \ge 4$ vertices (not necessarily regular or transmission-regular), and form $G = H \square (K_{r,r} - M)$ with $r = h \ge 4$. Then:
- $G$ is connected and triangle-free (Section 5).
- $m(G) = 2h\,m(H) + h \cdot h(h - 1) \ge h^2(h - 1)$.
- $\alpha(G) \le 2h\,\alpha(H)$ (partitioning $V(G)$ into $2h$ vertex-disjoint copies of $H$).
- Since $K_{h,h} - M$ is transmission-regular with $p_-(D(K_{h,h} - M)) = h - 1$, Lemma 1(2) yields
  $$p_-(D(G)) \;\le\; h - 1 + (h - 1) \;=\; 2(h - 1).$$
Therefore
$$\frac{m(G)/\alpha(G)}{p_-(D(G))} \;\ge\; \frac{h^2(h - 1) / (2h\,\alpha(H))}{2(h - 1)} \;=\; \frac{h}{4\,\alpha(H)}. \tag{$\ast$}$$

**Step 2 (Self-Contained Construction of Connected Triangle-Free $H$ with $h/\alpha(H) \to \infty$).** Let $N \ge 10^6$ be an integer, and let $G_0 \sim \mathcal{G}(N, p)$ be an Erdős–Rényi random graph with edge probability $p = \frac{1}{2} N^{-2/3} \in (0, 1)$. Set $k = \lceil 5 N^{2/3} \ln N \rceil$. (Since $e > 5/2$ implies $e^3 > 125/8 > 10$, we have $\ln 10 < 3$, so $5 \ln(10^6) = 30 \ln 10 < 90 < 100 = (10^6)^{1/3}$; because $t \mapsto \frac{\ln t}{t^{1/3}}$ is strictly decreasing for $t > e^3$, we have $40 < k < N$ for every $N \ge 10^6$.)

1. *Triangles:* Let $T$ be the number of triangles in $G_0$. Then
   $$\mathbb{E}[T] = \binom{N}{3} p^3 \le \frac{N^3}{6} \cdot \frac{1}{8} N^{-2} = \frac{N}{48}.$$
   By Markov's inequality, $\mathbb{P}(T \ge N/2) \le \frac{\mathbb{E}[T]}{N/2} \le \frac{1}{24}$.
2. *Large independent sets:* Let $X_k$ be the number of independent sets of size $k$ in $G_0$. Using $\binom{N}{k} \le N^k$ and $1 - p \le e^{-p}$,
   $$\mathbb{E}[X_k] = \binom{N}{k} (1 - p)^{\binom{k}{2}} \le \exp\!\left(k \left[\ln N - \frac{p(k - 1)}{2}\right]\right).$$
   Since $k \ge 5 N^{2/3} \ln N > 40$, we have $k - 1 \ge \frac{39}{40} k > \frac{9}{2} N^{2/3} \ln N$, so
   $$\frac{p(k - 1)}{2} = \frac{1}{4} N^{-2/3}(k - 1) > \frac{9}{8}\ln N,$$
   and hence
   $$\mathbb{E}[X_k] < \exp\!\left(-\frac{k}{8}\ln N\right) < \exp(-5 \ln(10^6)) = 10^{-30} < \frac{1}{2}.$$
   By Markov's inequality, $\mathbb{P}(X_k \ge 1) \le \mathbb{E}[X_k] < \frac{1}{2}$.

By the union bound, $\mathbb{P}(T \ge N/2 \text{ or } X_k \ge 1) < \frac{1}{24} + \frac{1}{2} < 1$, so there exists a graph $G_0$ on $N$ vertices with $T < N/2$ triangles and $\alpha(G_0) < k$. Delete one vertex from each triangle of $G_0$ (removing at most $T$ vertices in total, since two triangles may share a chosen vertex or one deletion may destroy several triangles) to obtain a triangle-free graph $H_0$ on $h \ge N - T > N/2 \ge 4$ vertices with $\alpha(H_0) \le \alpha(G_0) < k$.

Keeping this exact vertex count $h$ fixed, if $H_0$ has connected components $C_1, \dots, C_c$, pick one vertex $v_i \in C_i$ for each $i$ and add the $c - 1$ bridge edges $\{v_1 v_2, v_2 v_3, \dots, v_{c-1} v_c\}$ to form $H$. Every added edge is a cut-edge of $H$, hence lies in no cycle (and in particular no triangle) of $H$; and adding edges cannot increase the independence number. Thus $H$ is a **connected, triangle-free** graph on $h \ge N - T > N/2$ vertices with $\alpha(H) \le \alpha(H_0) < k$.

Substituting $H$ into $(\ast)$ yields a connected triangle-free graph $G = H \square (K_{h,h} - M)$ satisfying
$$\frac{m(G)/\alpha(G)}{p_-(D(G))} \;\ge\; \frac{h}{4\,\alpha(H)} \;>\; \frac{N/2}{4\lceil 5 N^{2/3}\ln N \rceil} \;\xrightarrow{\;N \to \infty\;}\; +\infty. \qquad \blacksquare$$

*(Remark on constructive ratios:* Even without probabilistic graphs, taking $H$ to be the explicit triangle-free Higman–Sims graph $\mathrm{srg}(100, 22, 0, 6)$ with $\alpha(H) = 22$ gives $\frac{h}{2\alpha(H)} = \frac{25}{11} \approx 2.273$ as $r \to \infty$ in $H \square (K_{r,r}-M)$, and taking $H = \mathrm{Cl}$ gives $\frac{8}{5} = 1.6$.)

---

## 8. Theorem 5: Refutation of the Extremal-Graph Uniqueness Claim

Aouchiche and Hansen's commentary on Conjecture 7.14 (*LAA* **458**, p. 370; GERAD `G-2013-81`, Conjecture 7.6, p. 46) states: *"It seems that equality holds only when $n$ is even, in which case, the extremal graphs are $K_{n/2, n/2} - M$, where $M$ is a perfect matching for $n \ge 8$."* Theorem 5 shows that this uniqueness conjecture fails in two independent ways: infinitely many non-crown bipartite graphs attain exact equality (with the hypercubes $Q_d$ already following directly from Indulal's [2009] spectrum and elementary $m, \alpha$), and three explicit non-bipartite triangle-free graphs also attain exact equality (refuting the implicit assumption that equality occurs only on bipartite crowns).

**Theorem 5 (Non-Uniqueness of Extremal Equality Graphs).**
1. *(Closedness under Cartesian products within the bipartite extremal class)* *Let $\mathcal{E}$ be the class of connected, bipartite, regular, transmission-regular graphs $B$ on $n \ge 2$ vertices with $p_-(D(B)) = \Delta(B)$. Then:*
   - *$K_2 \in \mathcal{E}$ ($n = 2$, $\Delta = 1$) and $K_{r,r} - M \in \mathcal{E}$ for every $r \ge 4$ ($n = 2r$, $\Delta = r - 1$);*
   - *$\mathcal{E}$ is closed under Cartesian products: if $B_1, B_2 \in \mathcal{E}$, then $B_1 \square B_2 \in \mathcal{E}$ with $\Delta(B_1 \square B_2) = \Delta(B_1) + \Delta(B_2)$;*
   - *every $B \in \mathcal{E}$ achieves exact equality $m(B)/\alpha(B) = p_-(D(B))$.*
2. *(Infinitely many non-crown bipartite extremal graphs)* *Every hypercube $Q_d$ ($d \ge 4$, $n = 2^d \ge 16$, $\Delta = d < 2^{d-1} - 1$) and every product $K_2 \square (K_{r,r} - M)$ ($r \ge 4$, $n = 4r \ge 16$, $\Delta = r < 2r - 1$) belongs to $\mathcal{E}$, attains $m/\alpha = p_-(D)$, and is strictly non-isomorphic to $K_{n/2, n/2} - M$ (having strictly smaller degree). In particular, non-crown bipartite extremal graphs exist for every order $n = 4r \ge 16$. (For $n < 8$, $K_2$ at $n = 2$ and $C_4 = Q_2 = K_{2,2}$ at $n = 4$ also attain equality, whereas $K_{3,3} - M = C_6$ at $n = 6$ has $m/\alpha = 2 < 3 = p_-(D(C_6))$.)*
3. *(Non-bipartite triangle-free graphs attaining exact equality)* *Exact equality $m(G)/\alpha(G) = p_-(D(G))$ is also attained by connected non-bipartite triangle-free graphs, including:*
   - *$M_8 \square (K_{4,4} - M)$ ($n = 64$, $m = 192$, $\alpha = 24$, $m/\alpha = 8 = p_-(D)$),*
   - *$C_5 \square (K_{7,7} - M)$ ($n = 70$, $m = 280$, $\alpha = 28$, $m/\alpha = 10 = p_-(D)$),*
   - *$C_5 \square Q_6$ ($n = 320$, $m = 1280$, $\alpha = 128$, $m/\alpha = 10 = p_-(D)$).*

**Proof.**
*(1)* For $K_2$, $p_-(D(K_2)) = 1 = \Delta(K_2)$. For $K_{r,r} - M$ ($r \ge 4$), Section 5 shows $p_-(D(K_{r,r}-M)) = r - 1 = \Delta(K_{r,r}-M)$. If $B_1, B_2 \in \mathcal{E}$, then $B_1 \square B_2$ is connected, bipartite (sum of the two $2$-colorings mod $2$), $(\Delta(B_1)+\Delta(B_2))$-regular, transmission-regular (by Lemma 1(3), $D(B_1 \square B_2)\mathbf{1} = (|V(B_2)|\tau_{B_1} + |V(B_1)|\tau_{B_2})\mathbf{1}$), and by Lemma 1(3),
$$p_-(D(B_1 \square B_2)) = p_-(D(B_1)) + p_-(D(B_2)) = \Delta(B_1) + \Delta(B_2) = \Delta(B_1 \square B_2).$$
Hence $B_1 \square B_2 \in \mathcal{E}$, and Theorem 2(3) gives $m(B)/\alpha(B) = p_-(D(B))$ for every $B \in \mathcal{E}$.

*(2)* Since $Q_d = K_2^{\square d} \in \mathcal{E}$ and $K_2 \square (K_{r,r} - M) \in \mathcal{E}$ ($r \ge 4$), both attain exact equality. A crown $K_{n/2, n/2} - M$ has degree $\frac{n}{2} - 1$; for $Q_d$ ($d \ge 4$), $d < 2^{d-1} - 1$ (since $2^{d-1} - d - 1 \ge 3 > 0$ for $d = 4$ and grows strictly with $d$), and for $K_2 \square (K_{r,r}-M)$ ($r \ge 4$), $r < 2r - 1$. More generally, any product of two or more factors from $\{K_2\} \cup \{K_{r,r}-M : r \ge 4\}$ of order $n \ge 16$ is either $Q_d$ ($d \ge 4$) or factors as $B_1 \square B_2$ with $B_1 = K_{r,r}-M$ ($n_1 = 2r \ge 8$, $\Delta_1 = \frac{n_1}{2} - 1$) and $B_2 \in \mathcal{E}$ ($n_2 \ge 2$, $\Delta_2 \le \frac{n_2}{2}$ because $B_2$ is balanced bipartite), yielding $\Delta(B_1 \square B_2) = \Delta_1 + \Delta_2 \le \frac{n_1 + n_2}{2} - 1 < \frac{n_1 n_2}{2} - 1$ since $(n_1 - 1)(n_2 - 1) \ge 7 > 1$. (By contrast, at smaller orders $Q_2 = C_4$ has $n = 4 < 8$ and $Q_3 = K_2^{\square 3} \cong K_{4,4} - M$ is itself the order-$8$ crown.) Thus none of these order-$n \ge 16$ products is isomorphic to a crown graph.

*(3)* Immediate by substituting $r = 4$ into Theorem 3(3) ($M_8 \square (K_{4,4}-M)$: $\frac{192}{24} = 8 = 4 + 4$), $r = 7$ into Theorem 3(1) ($G_7$: $\frac{280}{28} = 10 = 7 + 3$), and $d = 6$ into Theorem 3(2) ($F_6$: $\frac{1280}{128} = 10 = 6 + 4$). Each contains an odd cycle ($C_5$ is a factor of $G_7, F_6$, and $0 - 1 - 2 - 3 - 4 - 0$ is a $5$-cycle in $M_8$). $\blacksquare$

---

## 9. Exact Scope, Honest Caveats, and Remaining Open Questions

1. **Exact resolution status:** Conjecture 7.14 (`WOW-313`; GERAD Conjecture 7.6) as stated for connected triangle-free graphs is **completely refuted** (Theorem 3, with unbounded violation ratio over $|V(G)| \ge 2$ in Theorem 4), while its restriction to **connected bipartite graphs** is **completely proved** (Theorem 2), and Aouchiche–Hansen's extremal-uniqueness conjecture ($K_{n/2,n/2}-M$ only) is **completely refuted** both within and outside the bipartite class (Theorem 5).
2. **Minimum order of a counterexample (open):** Theorem 3 gives two explicit counterexamples of order $n = 80$ ($C_5 \square (K_{8,8}-M)$ and $M_8 \square (K_{5,5}-M)$), establishing $n_{\min} \le 80$. A reported public numerical census (`graffiti-verification` logs) enumerated connected triangle-free graphs of orders $4$–$11$ using floating-point `eigvalsh` with a $10^{-9}$ cutoff (plus heuristic simulated annealing through order $17$) and found no counterexample; establishing a rigorous lower bound on $n_{\min}$ would require an exact rational census or a separate proof. Determining the exact minimum order $n_{\min} \le 80$ remains open.
3. **Full characterization of bipartite extremal graphs (open):** Theorem 2(3) reduces exact bipartite equality to the structural condition "$G$ is connected, bipartite, $\Delta$-regular, and $p_-(D(G)) = \Delta(G)$." Theorem 5 shows this class contains all Cartesian products of $K_2$ and $K_{r,r}-M$ ($r \ge 4$); classifying all connected $\Delta$-regular bipartite graphs achieving the minimum possible negative distance inertia $p_-(D(G)) = \Delta(G)$ remains an interesting open problem in spectral graph theory.
4. **Version-of-record concordance:** In the published version of record (Aouchiche–Hansen, *Linear Algebra Appl.* **458**, 2014, p. 370), the conjecture is numbered **Conjecture 7.14** citing `WOW-313` as `[58]`; in the November 2013 GERAD Technical Report `G-2013-81` (p. 46), it is numbered **Conjecture 7.6** citing `[57]`. Both print $m/\alpha \le p_-(D)$ and retain the typographical word "positive." In Fajtlowicz's July 2004 *Written on the Wall* compilation, Conjecture #313 appears on p. 82 (with the connected-graph convention on p. 2).

---

## 10. Machine-Checked Exact Verification

The companion script `verify.py` (pure Python standard library, zero floating-point or complex arithmetic, zero `assert` statements, safe under `python3 -I -O`) verifies the finite exact witnesses directly on raw adjacency lists and BFS distance matrices via exact rational symmetric congruence factorizations $P D P^T = L B L^T$ over $\mathbb{Q}$ (certified entry-by-entry) and Sylvester's Law of Inertia: $K_{1,\Delta}$ ($\Delta = 1\dots 12$) and $W_4$; 22 connected bipartite graphs; $G_r = C_5 \square (K_{r,r}-M)$ ($r = 3\dots 10$); $M_8 \square (K_{r,r}-M)$ ($r = 4, 5$); $\mathrm{Cl} \square (K_{5,5}-M)$; $C_5 \square Q_4$ and $C_5 \square Q_5$; the non-crown bipartite extremal graphs $Q_4, Q_5, K_2 \square (K_{5,5}-M), K_2 \square (K_{6,6}-M), Q_2 \square (K_{5,5}-M)$; and an irregular non-transmission-regular instance of Lemma 1(2). It separately certifies the $C_5 \square Q_7$ inequality and the $N = 10^6$ Erdős-deletion bounds algebraically over $\mathbb{Q}$, together with five explicit negative controls (`NC1`–`NC5`).
