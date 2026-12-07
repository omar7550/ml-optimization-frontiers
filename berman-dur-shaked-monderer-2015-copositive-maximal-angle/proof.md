# Maximal Angles of Sums of Acute Cones, $\mathcal{PSD}_n + \mathcal{N}_n$, and Low-Dimensional Copositive Cones

**Target Open Problem:**
- **Primary survey:** A. Berman, M. Dür, and N. Shaked-Monderer, *"Open problems in the theory of completely positive and copositive matrices"*, *Electronic Journal of Linear Algebra* (ELA), Vol. 29 (2015), pp. 46–58 (`DOI: 10.13001/1081-3810.2943`; live-verified citations: Crossref 50, OpenCitations 57, Semantic Scholar 79), **Section 3.3 ("Maximal angle between matrices in $\mathcal{COP}_n$"), pp. 51–52**:
  > *"It remains an open question to compute $\theta_{\max}(\mathcal{COP}_n)$ as well as $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n)$ for finite $n > 2$, and to verify whether these angles are always attained at a pair of matrices $P \in \mathcal{PSD}_n$ and $N \in \mathcal{N}_n$."*
- **Originating papers:**
  - J.-B. Hiriart-Urruty and A. Seeger, *"A Variational Approach to Copositive Matrices"*, *SIAM Review*, Vol. 52, No. 4 (2010), pp. 593–629 (`DOI: 10.1137/090750391`; live-verified citations: Crossref 118, OpenCitations 123, Semantic Scholar 196), Section 6 (Propositions 6.13, 6.15 and Remark 6.18).
  - F. Goldberg and N. Shaked-Monderer, *"On the maximal angle between copositive matrices"*, *Electronic Journal of Linear Algebra* (ELA), Vol. 27 (2014), pp. 837–850 (`DOI: 10.13001/1081-3810.2842`; `arXiv:1307.7519v2`), Section 6, Remark 2:
    > *"Question. Is $\theta_{\max}(\mathcal{C}_n) = \gamma_n$? In other words, is the maximal angle in $\mathcal{C}_n$ always achieved by a nonnegative matrix and a positive semidefinite matrix? In fact, we do not even know the answer to the following, ostensibly simpler, question: Question. Is $\theta_{\max}(\mathcal{P}_n + \mathcal{N}_n) = \gamma_n$? This is true for $n = 2$ by the results of [12]."*

---

## Executive Summary of Results

Let $(E, \langle \cdot, \cdot \rangle)$ be a real inner product space with norm $\|x\| = \sqrt{\langle x, x \rangle}$. For a nonempty convex cone $K \subseteq E$ with $K \neq \{0\}$, its *maximal angle* is
$$\theta_{\max}(K) := \sup\left\{\arccos\frac{\langle x, y \rangle}{\|x\|\|y\|} : x, y \in K \setminus \{0\}\right\} \in [0, \pi]$$
(with $\theta_{\max}(\{0\}) := 0$ by convention), and for two nonempty cones $K_1, K_2 \subseteq E$ with $K_1 \neq \{0\}$ and $K_2 \neq \{0\}$, the maximal angle *between* $K_1$ and $K_2$ is
$$\gamma(K_1, K_2) := \sup\left\{\arccos\frac{\langle u, v \rangle}{\|u\|\|v\|} : u \in K_1 \setminus \{0\},\; v \in K_2 \setminus \{0\}\right\}$$
(note that whenever $K_1, K_2$ are acute and $K_1 + K_2$ is non-acute, both $K_1$ and $K_2$ automatically contain nonzero vectors).
For real symmetric $n \times n$ matrices $\mathcal{S}_n$ equipped with the Frobenius inner product $\langle A, B \rangle = \operatorname{tr}(AB)$ and norm $\|A\| = \sqrt{\operatorname{tr}(A^2)}$, write $\mathcal{PSD}_n$ for the positive semidefinite cone, $\mathcal{N}_n$ for the entrywise nonnegative symmetric cone, $\mathcal{DNN}_n = \mathcal{PSD}_n \cap \mathcal{N}_n$, $\mathcal{COP}_n = \{A \in \mathcal{S}_n : x^T A x \ge 0\;\forall x \in \mathbb{R}_+^n\}$, and $\gamma_n := \gamma(\mathcal{PSD}_n, \mathcal{N}_n)$.

We establish four main theorems:

1. **Theorem 1 (Universal Maximal-Angle Reduction for Sums of Acute Cones).** Let $K_1, K_2 \subseteq E$ be nonempty convex cones that are *acute* ($\langle u, u' \rangle \ge 0$ for all $u, u' \in K_1$ and $\langle v, v' \rangle \ge 0$ for all $v, v' \in K_2$). Define
   $$c_* := \sup\!\left(\{0\} \cup \left\{-\frac{\langle u, v \rangle}{\|u\|\|v\|} : u \in K_1 \setminus \{0\},\; v \in K_2 \setminus \{0\}\right\}\right) \in [0, 1].$$
   Then $-\langle X, Y \rangle \le c_* \|X\| \|Y\|$ for all $X, Y \in K_1 + K_2$. In particular, whenever $K_1 + K_2$ is non-acute ($c_* > 0$),
   $$\theta_{\max}(K_1 + K_2) = \gamma(K_1, K_2) = \arccos(-c_*).$$
   When $\dim E < \infty$, $K_1, K_2$ are closed, and $K_1 + K_2$ is pointed and non-acute, $\theta_{\max}(K_1 + K_2)$ is achieved and **always attained at a pure pair $(u, v) \in K_1 \times K_2$**. Both hypotheses (acuteness of *both* cones and non-acuteness $c_* > 0$) are sharp: we exhibit an explicit rational 3D pointed cone sum with one non-acute summand where $\cos\angle(X, Y) = -\frac{7}{9}$ strictly beats both $\max(\theta_{\max}(K_1), \theta_{\max}(K_2)) = \arccos(-\frac{3}{5})$ and $\gamma(K_1, K_2) = \arccos(-\frac{1}{\sqrt{2}})$, as well as an acute $c_* = 0$ example with $\theta_{\max}(K_1 + K_2) = \frac{\pi}{2} > \frac{\pi}{4} = \gamma(K_1, K_2)$.

2. **Theorem 2 (Exact Orthogonal-Splitting Characterization of All Maximizing Pairs in $K_1 + K_2$).** Under the hypotheses of Theorem 1 with $0 < c_* < 1$, unit vectors $X = u_1 + v_1$ and $Y = u_2 + v_2$ ($u_1, u_2 \in K_1$, $v_1, v_2 \in K_2$) attain $-\langle X, Y \rangle = c_*$ **if and only if** there exists $t \in [0, 1]$ such that:
   - $\langle u_1, u_2 \rangle = \langle v_1, v_2 \rangle = \langle u_1, v_1 \rangle = \langle u_2, v_2 \rangle = 0$;
   - $\|u_1\|^2 = \|v_2\|^2 = t$ and $\|v_1\|^2 = \|u_2\|^2 = 1 - t$;
   - whenever $t > 0$, $(u_1 / \sqrt{t}, v_2 / \sqrt{t}) \in K_1 \times K_2$ attains $\gamma(K_1, K_2)$;
   - whenever $t < 1$, $(u_2 / \sqrt{1-t}, v_1 / \sqrt{1-t}) \in K_1 \times K_2$ attains $\gamma(K_1, K_2)$.

3. **Theorem 3 (Complete Resolution of $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$ for All Finite $n \ge 2$, $\theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$, and $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5)$).**
   - **(a) All $n \ge 2$:** $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$, always attained at a pair $(P, N) \in \mathcal{PSD}_n \times \mathcal{N}_n$. This completely resolves the second open question of Goldberg and Shaked-Monderer (2014, Section 6, Remark 2) and the $\mathcal{PSD}_n + \mathcal{N}_n$ attainment problem of Berman, Dür, and Shaked-Monderer (2015, Section 3.3, p. 52) for every finite $n \ge 2$.
   - **(b) Exact copositive maximal angle for $n \in \{2, 3, 4\}$:** Combining (a) with Diananda's theorem ($\mathcal{COP}_n = \mathcal{PSD}_n + \mathcal{N}_n$ for $n \le 4$) and the self-contained spectral bound $\gamma_2 = \gamma_3 = \gamma_4 = \frac{3\pi}{4}$,
     $$\theta_{\max}(\mathcal{COP}_2) = \theta_{\max}(\mathcal{COP}_3) = \theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}.$$
     This resolves the previously open $n = 4$ case of Hiriart-Urruty and Seeger (2010) and Berman, Dür, and Shaked-Monderer (2015), and unifies $n = 2, 3, 4$ in a few lines (replacing the $3 \times 3$ case analyses of Gourion 2025 and Yu–Zhang 2025).
   - **(c) Exact value for $\mathcal{PSD}_5 + \mathcal{N}_5$ and strict separation at $n = 10$:** Combining (a) with Zhang (2021, *ELA* 37, $\gamma_5 = \arccos(-(5+\sqrt{5})/10)$),
     $$\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5 = \arccos\!\left(-\frac{5 + \sqrt{5}}{10}\right).$$
     Furthermore, combining (a) with the strongly regular Petersen-graph witness of Goldberg and Shaked-Monderer (2014, Section 3) yields $\theta_{\max}(\mathcal{PSD}_{10} + \mathcal{N}_{10}) = \gamma_{10} \ge \arccos(-\sqrt{8/15}) > \gamma_5 > \frac{3\pi}{4}$.

4. **Theorem 4 (Non-Monotonic Purity Dichotomy & Classification of Maximizing Pairs for $n = 2, 3, 4, 5$).** Although $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n)$ is always attained at a pure pair $(P, N) \in \mathcal{PSD}_n \times \mathcal{N}_n$, the question whether *every* maximizing pair is pure exhibits a non-monotonic dichotomy across dimensions:
   - **$n \in \{2, 3\}$:** Every maximizing pair $(X, Y)$ of $\theta_{\max}(\mathcal{COP}_n) = \frac{3\pi}{4}$ is **pure** ($(X, Y) \in (\mathcal{PSD}_n \times \mathcal{N}_n) \cup (\mathcal{N}_n \times \mathcal{PSD}_n)$), recovering as an immediate corollary of Theorem 2 the prior classifications of Hiriart-Urruty and Seeger (2010, $n = 2$) and Gourion (2025, Theorem 3.1, $n = 3$).
   - **$n = 4$:** **Non-pure** maximizing pairs of $\theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$ exist, and up to simultaneous row/column permutation every non-pure unit maximizing pair belongs to the unique one-parameter block-diagonal family ($\theta \in (0, \pi/2)$):
     $$X(\theta) = \frac{\cos\theta}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix} \oplus \frac{\sin\theta}{\sqrt{2}}\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad
       Y(\theta) = \frac{\cos\theta}{\sqrt{2}}\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix} \oplus \frac{\sin\theta}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}.$$
   - **$n = 5$:** Every maximizing pair $(X, Y)$ of $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5$ is **pure again** (proved using only the self-contained lower bound $\gamma_5 \ge \arccos(-(5+\sqrt{5})/10) > \frac{3\pi}{4}$ — independent of Zhang's exact upper bound for $\gamma_5$ and without invoking uniqueness of the pure maximizer — via a bipartite negative-graph lemma, a Perron–Frobenius Z-matrix lemma, a polynomial SOS proof of the rank-3 spectral exclusion, and a triple-orthogonality obstruction in $\mathbb{R}^2$).

### Honest Scope & Remaining Open Problems

To avoid any overclaim, we explicitly delineate prior attributions and what remains open in Berman, Dür, and Shaked-Monderer (2015, Section 3.3):
1. **$\theta_{\max}(\mathcal{COP}_n)$ for $n \ge 5$:** Since $\mathcal{PSD}_n + \mathcal{N}_n \subsetneq \mathcal{COP}_n$ for $n \ge 5$, Theorem 3 resolves $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$ for all $n \ge 2$ and $\theta_{\max}(\mathcal{COP}_n) = \frac{3\pi}{4}$ for $n \in \{2, 3, 4\}$, but whether $\theta_{\max}(\mathcal{COP}_n) = \gamma_n$ for $n \ge 5$ (where non-$\mathcal{PSD}+\mathcal{N}$ extremal rays such as Horn and Hildebrand matrices enter) remains **open**. (We do verify exactly over $\mathbb{Q}(\sqrt{5})$ that the KKT dual matrices $G_X, G_Y$ at the $C_5$ pair $(P_{C_5}, C_5)$ belong to $\mathcal{DNN}_5$ and have strictly positive inner product with all $12$ permuted Horn matrices.)
2. **Closed-form values of $\gamma_n$ for $n \ge 6$:** Computing $\gamma_n = \theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n)$ in closed form for $n \ge 6$ remains open (related to the Symmetric Nonnegative Inverse Eigenvalue Problem, SNIEP).
3. **Prior attributions & dependence on Zhang (2021):** The $n = 2$ and $n = 3$ purity classifications in Theorem 4(1) recover Hiriart-Urruty and Seeger (2010) and Gourion (2025, Theorem 3.1; see also Yu and Zhang 2025 for the $n = 3$ angular spectrum and projection/entrywise structure); the $C_5$ witness (up to scale) and strongly regular Petersen-graph bound in Theorem 3(3) follow Goldberg and Shaked-Monderer (2014, Example 9 and Section 3); and the matching upper bound $\gamma_5 \le \arccos(-(5+\sqrt{5})/10)$ in Theorem 3(3) is cited from Zhang (2021, *ELA* 37, pp. 698–708), whose Section 3 also treats the three-negative-eigenvalue exclusion at $n = 5$ (for which Lemma 4.3 provides a compact polynomial SOS proof). In Theorem 4(3), the conclusion that every maximizing pair of $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5$ is pure relies only on $\gamma_5 > \frac{3\pi}{4}$ and is independent of Zhang's upper bound. To the best of our knowledge across the accessible literature checked (noting that the full text of the 2021 Berman–Shaked-Monderer monograph was not accessible), the acute-cone sum reduction (Theorem 1), orthogonal-splitting characterization (Theorem 2), $\theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$ (Theorem 3(2)), full $n = 4$ non-pure classification (Theorem 4(2)), and $n = 5$ purity theorem (Theorem 4(3)) have not appeared previously.

---

## 1. Proof of Theorem 1 (Universal Acute-Cone Sum Theorem)

### Theorem 1
Let $(E, \langle \cdot, \cdot \rangle)$ be a real inner product space, and let $K_1, K_2 \subseteq E$ be nonempty acute convex cones, i.e.,
$$\langle u, u' \rangle \ge 0 \quad \forall u, u' \in K_1, \qquad \langle v, v' \rangle \ge 0 \quad \forall v, v' \in K_2.$$
Define
$$c_* := \sup\!\left(\{0\} \cup \left\{-\frac{\langle u, v \rangle}{\|u\|\|v\|} : u \in K_1 \setminus \{0\},\; v \in K_2 \setminus \{0\}\right\}\right) \in [0, 1].$$
Then:
1. For all $X, Y \in K_1 + K_2$,
   $$-\langle X, Y \rangle \le c_* \|X\| \|Y\|.$$
2. Whenever $K_1 + K_2$ is non-acute (equivalently $c_* > 0$, i.e., there exist $u \in K_1, v \in K_2$ with $\langle u, v \rangle < 0$),
   $$\theta_{\max}(K_1 + K_2) = \gamma(K_1, K_2) = \arccos(-c_*).$$
3. If $\dim E < \infty$, $K_1, K_2$ are closed, and $K_1 + K_2$ is pointed and non-acute, then $K_1 + K_2$ is closed and $\theta_{\max}(K_1 + K_2)$ is attained at a pure pair $(u_*, v_*) \in (K_1 \setminus \{0\}) \times (K_2 \setminus \{0\})$.

### Proof
First observe that $0 \le c_* \le 1$ by Cauchy–Schwarz ($-\langle u, v \rangle \le \|u\|\|v\|$). Moreover, for **every** $u \in K_1$ and **every** $v \in K_2$ (including $u = 0$ or $v = 0$), we have $-\langle u, v \rangle \le c_* \|u\|\|v\|$ and hence
$$c_*(\|u\|^2 + \|v\|^2) + 2\langle u, v \rangle = c_*(\|u\| - \|v\|)^2 + 2\big(c_*\|u\|\|v\| + \langle u, v \rangle\big) \ge 0. \tag{1.1}$$

To prove (1), write $X = u_1 + v_1$ and $Y = u_2 + v_2$ with $u_1, u_2 \in K_1$ and $v_1, v_2 \in K_2$. If $X = 0$ or $Y = 0$, the bound reduces to $0 \le 0$. Otherwise, replacing $(u_1, v_1)$ by $(u_1 / \|X\|, v_1 / \|X\|)$ and $(u_2, v_2)$ by $(u_2 / \|Y\|, v_2 / \|Y\|)$ preserves membership in the cones $K_1, K_2$ and normalizes $\|X\| = \|Y\| = 1$. Since $c_*(\|X\|^2 + \|Y\|^2) + 2\langle X, Y \rangle = 2(c_* + \langle X, Y \rangle)$, it suffices to prove
$$\Delta := c_*(\|X\|^2 + \|Y\|^2) + 2\langle X, Y \rangle \ge 0.$$
Set $p_1 := \langle u_1, v_1 \rangle$ and $p_2 := \langle u_2, v_2 \rangle$. Expanding $\|X\|^2 = \|u_1\|^2 + \|v_1\|^2 + 2p_1$, $\|Y\|^2 = \|u_2\|^2 + \|v_2\|^2 + 2p_2$, and $\langle X, Y \rangle = \langle u_1, u_2 \rangle + \langle v_1, v_2 \rangle + \langle u_1, v_2 \rangle + \langle u_2, v_1 \rangle$, we split on the sign of $p_1 + p_2$:

- **Case 1: $p_1 + p_2 \ge 0$.** We have the exact algebraic identity
  $$\Delta = \big[c_*(\|u_1\|^2 + \|v_2\|^2) + 2\langle u_1, v_2 \rangle\big] + \big[c_*(\|u_2\|^2 + \|v_1\|^2) + 2\langle u_2, v_1 \rangle\big] + 2\langle u_1, u_2 \rangle + 2\langle v_1, v_2 \rangle + 2 c_*(p_1 + p_2). \tag{1.2}$$
  The first two bracketed terms are $\ge 0$ by (1.1); $\langle u_1, u_2 \rangle \ge 0$ and $\langle v_1, v_2 \rangle \ge 0$ by acuteness of $K_1, K_2$; and $2c_*(p_1 + p_2) \ge 0$ since $c_* \ge 0$ and $p_1 + p_2 \ge 0$. Thus $\Delta \ge 0$.

- **Case 2: $p_1 + p_2 \le 0$.** Because $K_1, K_2$ are convex cones, $u := u_1 + u_2 \in K_1$ and $v := v_1 + v_2 \in K_2$. Using $\|u\|^2 + \|v\|^2 = \|u_1\|^2 + \|u_2\|^2 + \|v_1\|^2 + \|v_2\|^2 + 2\langle u_1, u_2 \rangle + 2\langle v_1, v_2 \rangle$ and $2\langle u, v \rangle = 2(p_1 + p_2) + 2\langle u_1, v_2 \rangle + 2\langle u_2, v_1 \rangle$, we have the exact algebraic identity
  $$\Delta = \big[c_*(\|u_1 + u_2\|^2 + \|v_1 + v_2\|^2) + 2\langle u_1 + u_2,\; v_1 + v_2 \rangle\big] + 2(1 - c_*)\big(\langle u_1, u_2 \rangle + \langle v_1, v_2 \rangle - (p_1 + p_2)\big). \tag{1.3}$$
  The first bracketed term is $\ge 0$ by (1.1); $1 - c_* \ge 0$ since $c_* \le 1$; $\langle u_1, u_2 \rangle \ge 0$, $\langle v_1, v_2 \rangle \ge 0$ by acuteness; and $-(p_1 + p_2) \ge 0$ by hypothesis. Thus $\Delta \ge 0$.

This proves (1). For (2), since $K_1, K_2 \subseteq K_1 + K_2$ (as $0 \in K_1 \cap K_2$), every pair $(u, v) \in (K_1 \setminus \{0\}) \times (K_2 \setminus \{0\})$ is also a pair in $(K_1 + K_2) \setminus \{0\}$, giving $\theta_{\max}(K_1 + K_2) \ge \gamma(K_1, K_2)$. When $c_* > 0$, $\gamma(K_1, K_2) = \arccos(-c_*)$, while (1) yields $\frac{\langle X, Y \rangle}{\|X\|\|Y\|} \ge -c_*$ for all nonzero $X, Y \in K_1 + K_2$, hence $\theta_{\max}(K_1 + K_2) \le \arccos(-c_*) = \gamma(K_1, K_2)$.

For (3), pointedness of $K_1 + K_2$ implies $K_1 \cap (-K_2) = \{0\}$ (if $x \in K_1 \cap (-K_2)$ then $x, -x \in K_1 + K_2$, so $x = 0$). By Rockafellar (1970, Corollary 9.1.3), the sum of two closed convex cones in finite dimension with $K_1 \cap (-K_2) = \{0\}$ is closed. Moreover, since $K_1 + K_2$ is non-acute, both $K_1$ and $K_2$ contain nonzero vectors, so $(K_1 \cap \mathbb{S}) \times (K_2 \cap \mathbb{S})$ is nonempty and compact (where $\mathbb{S}$ is the unit sphere of $E$). The continuous map $(u, v) \mapsto -\langle u, v \rangle$ therefore attains its maximum $c_* > 0$ at some pure pair $(u_*, v_*) \in (K_1 \cap \mathbb{S}) \times (K_2 \cap \mathbb{S})$, which also attains $\theta_{\max}(K_1 + K_2)$. $\blacksquare$

### Proposition 1.1 (Sharpness of Both Hypotheses in Theorem 1)
1. *(Acuteness of both cones is necessary.)* In $\mathbb{R}^3$, let $K_1 = \operatorname{cone}(u_1, u_2)$ with $u_1 = (1, 2, 0)$, $u_2 = (1, -2, 0)$ (non-acute: $\cos\angle(u_1, u_2) = -\frac{3}{5}$), and let $K_2 = \operatorname{cone}(v)$ with $v = (-1, 0, 1)$ (acute single ray). Then:
   - $K_1 + K_2$ is strictly pointed, witnessed by $w = (1, 0, 2)$ satisfying $\langle w, u_1 \rangle = \langle w, u_2 \rangle = \langle w, v \rangle = 1 > 0$;
   - $\theta_{\max}(K_1) = \arccos(-\frac{3}{5})$ and $\theta_{\max}(K_2) = 0$;
   - for any $u = a u_1 + b u_2 \in K_1 \setminus \{0\}$ ($a, b \ge 0$), $u = (a+b, 2(a-b), 0)$, so $\frac{\langle u, v \rangle}{\|u\|\|v\|} = -\frac{a+b}{\sqrt{2((a+b)^2 + 4(a-b)^2)}} \ge -\frac{1}{\sqrt{2}}$ with equality at $a = b > 0$, hence $\gamma(K_1, K_2) = \arccos(-\frac{1}{\sqrt{2}}) = \frac{3\pi}{4}$;
   - yet $X = u_1 + \frac{1}{2}v = (\frac{1}{2}, 2, \frac{1}{2}) \in K_1 + K_2$ and $Y = u_2 + \frac{1}{2}v = (\frac{1}{2}, -2, \frac{1}{2}) \in K_1 + K_2$ satisfy $\|X\|^2 = \|Y\|^2 = \frac{9}{2}$ and $\langle X, Y \rangle = -\frac{7}{2}$, giving
     $$\cos\angle(X, Y) = -\frac{7}{9} < -\frac{1}{\sqrt{2}} < -\frac{3}{5} \qquad \left(\frac{49}{81} > \frac{1}{2} > \frac{9}{25}\right),$$
     so $\theta_{\max}(K_1 + K_2) > \max\{\theta_{\max}(K_1), \theta_{\max}(K_2), \gamma(K_1, K_2)\}$.
2. *(Non-acuteness $c_* > 0$ is necessary for $\theta_{\max}(K_1 + K_2) = \gamma(K_1, K_2)$.)* In $\mathbb{R}^3$, let $K_1 = \mathbb{R}_+^2 \times \{0\}$ and $K_2 = \mathbb{R}_+(1, 1, 0)$. Both cones are acute with $c_* = 0$, $\gamma(K_1, K_2) = \frac{\pi}{4}$, and $\theta_{\max}(K_1 + K_2) = \theta_{\max}(K_1) = \frac{\pi}{2} > \gamma(K_1, K_2)$. $\blacksquare$

---

## 2. Proof of Theorem 2 (Exact Orthogonal-Splitting Characterization)

### Theorem 2
Let $K_1, K_2 \subseteq E$ be acute convex cones with $0 < c_* < 1$, and let $X = u_1 + v_1$, $Y = u_2 + v_2$ be unit vectors in $K_1 + K_2$ ($u_1, u_2 \in K_1$, $v_1, v_2 \in K_2$). Then $-\langle X, Y \rangle = c_*$ **if and only if** there exists $t \in [0, 1]$ such that:
1. $\langle u_1, u_2 \rangle = \langle v_1, v_2 \rangle = \langle u_1, v_1 \rangle = \langle u_2, v_2 \rangle = 0$;
2. $\|u_1\|^2 = \|v_2\|^2 = t$ and $\|v_1\|^2 = \|u_2\|^2 = 1 - t$;
3. if $t > 0$, then $-\langle u_1, v_2 \rangle = c_* t$ (i.e., $(u_1 / \sqrt{t}, v_2 / \sqrt{t}) \in K_1 \times K_2$ attains $\gamma(K_1, K_2)$);
4. if $t < 1$, then $-\langle u_2, v_1 \rangle = c_* (1 - t)$ (i.e., $(u_2 / \sqrt{1-t}, v_1 / \sqrt{1-t}) \in K_1 \times K_2$ attains $\gamma(K_1, K_2)$).

### Proof
$(\Leftarrow)$ Direct expansion gives $\|X\|^2 = \|u_1\|^2 + \|v_1\|^2 + 2\langle u_1, v_1 \rangle = t + (1 - t) + 0 = 1$, $\|Y\|^2 = (1 - t) + t + 0 = 1$, and
$$-\langle X, Y \rangle = -\langle u_1, u_2 \rangle - \langle v_1, v_2 \rangle - \langle u_1, v_2 \rangle - \langle u_2, v_1 \rangle = 0 + 0 + c_* t + c_* (1 - t) = c_*.$$

$(\Rightarrow)$ Suppose $\|X\| = \|Y\| = 1$ and $-\langle X, Y \rangle = c_*$, so $\Delta = c_*(\|X\|^2 + \|Y\|^2) + 2\langle X, Y \rangle = 0$. Write $p_1 = \langle u_1, v_1 \rangle$ and $p_2 = \langle u_2, v_2 \rangle$.
- If $p_1 + p_2 \le 0$, then in (1.3) every term on the right-hand side is nonnegative, and $1 - c_* > 0$ forces $-(p_1 + p_2) = 0$, i.e., $p_1 + p_2 = 0$.
- Thus in **all** cases we have $p_1 + p_2 \ge 0$, so identity (1.2) applies and vanishes. Since every term on the right-hand side of (1.2) is nonnegative and $c_* > 0$, each term must vanish separately:
  - $p_1 + p_2 = 0$;
  - $\langle u_1, u_2 \rangle = 0$ and $\langle v_1, v_2 \rangle = 0$;
  - $c_*(\|u_1\| - \|v_2\|)^2 + 2(c_*\|u_1\|\|v_2\| + \langle u_1, v_2 \rangle) = 0$, which (as $c_* > 0$) forces $\|u_1\| = \|v_2\|$ and $-\langle u_1, v_2 \rangle = c_* \|u_1\|\|v_2\|$;
  - $c_*(\|u_2\| - \|v_1\|)^2 + 2(c_*\|u_2\|\|v_1\| + \langle u_2, v_1 \rangle) = 0$, which forces $\|u_2\| = \|v_1\|$ and $-\langle u_2, v_1 \rangle = c_* \|u_2\|\|v_1\|$.
- Finally, using $\|u_1\| = \|v_2\|$ and $\|u_2\| = \|v_1\|$:
  $$1 = \|X\|^2 = \|u_1\|^2 + \|v_1\|^2 + 2p_1 = \|v_2\|^2 + \|u_2\|^2 + 2p_1 = (\|Y\|^2 - 2p_2) + 2p_1 = 1 + 2(p_1 - p_2),$$
  so $p_1 = p_2$. Together with $p_1 + p_2 = 0$, this forces $p_1 = p_2 = 0$. Setting $t := \|u_1\|^2 = \|v_2\|^2$ yields $\|v_1\|^2 = \|u_2\|^2 = 1 - t \in [0, 1]$, completing the proof. $\blacksquare$

---

## 3. Proof of Theorem 3 (Resolution of $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n)$ for All $n \ge 2$ and $\theta_{\max}(\mathcal{COP}_n)$ for $n \le 4$)

We first recall the self-contained spectral reduction for $\gamma_n = \gamma(\mathcal{PSD}_n, \mathcal{N}_n)$ due to Goldberg and Shaked-Monderer (2014, Section 2), adding streamlined polynomial identities that we will also use in Theorem 4.

### Lemma 3.1 (Spectral Rank Bounds for $\gamma_n$, Goldberg–Shaked-Monderer 2014)
Let $n \ge 2$ and let $(P, N) \in (\mathcal{PSD}_n \setminus \{0\}) \times (\mathcal{N}_n \setminus \{0\})$ attain $\angle(P, N) = \gamma_n$.
1. $\gamma_n \ge \frac{3\pi}{4}$ (attained by $P = (e_1 - e_2)(e_1 - e_2)^T$ and $N = E_{12} = e_1 e_2^T + e_2 e_1^T$, with $\cos\angle(P, N) = -\frac{1}{\sqrt{2}}$), hence $\langle P, N \rangle < 0$.
2. $N$ is a positive scalar multiple of the entrywise negative part $P_- := \max(0, -P)$ (so $\operatorname{diag}(N) = 0$ and $\operatorname{supp}(N) = \operatorname{supp}(P_-)$), and $P$ is a positive scalar multiple of the negative definite part $N_{\mathrm{neg}} := -\sum_{\lambda_i(N) < 0} \lambda_i(N) E_{\lambda_i}$ of $N$. Moreover,
   $$\cos\angle(P, N) = -\frac{\|P_-\|}{\|P\|} = -\sqrt{\frac{\sum_{\lambda_i(N) < 0} \lambda_i(N)^2}{\sum_{i=1}^n \lambda_i(N)^2}}. \tag{3.1}$$
3. *(Rank-1 bound.)* If $\operatorname{rank}(P) = 1$, then $P = uu^T$ with $u = u_+ - u_-$ ($u_+, u_- \ge 0$, $u_+ \circ u_- = 0$), $\|P\| = \|u_+\|^2 + \|u_-\|^2$, $\|P_-\| = \sqrt{2}\|u_+\|\|u_-\|$, so
   $$\frac{\|P_-\|}{\|P\|} = \frac{\sqrt{2}\|u_+\|\|u_-\|}{\|u_+\|^2 + \|u_-\|^2} \le \frac{1}{\sqrt{2}},$$
   with equality **if and only if** $\|u_+\| = \|u_-\|$.
4. *(Rank-$(n-1)$ strict exclusion.)* Since $N \in \mathcal{N}_n \setminus \{0\}$ has $\operatorname{diag}(N) = 0$, its Perron eigenvalue $\rho = \lambda_1(N) > 0$ satisfies $|\lambda_i(N)| \le \rho$ and $\sum_{i=1}^n \lambda_i(N) = \operatorname{tr}(N) = 0$. If $\operatorname{rank}(P) = n - 1$, then $\lambda_2, \dots, \lambda_n < 0$ satisfy $\sum_{i=2}^n (-\lambda_i) = \rho$, so
   $$\sum_{i=2}^n \lambda_i^2 = \left(\sum_{i=2}^n (-\lambda_i)\right)^2 - 2\sum_{2 \le i < j \le n} \lambda_i \lambda_j = \rho^2 - 2\sum_{2 \le i < j \le n} \lambda_i \lambda_j < \rho^2 \qquad (n \ge 3),$$
   yielding $\cos\angle(P, N) > -\frac{1}{\sqrt{2}}$ (strictly $< \frac{3\pi}{4}$). Thus every maximizer $(P, N)$ at $n \ge 3$ satisfies $1 \le \operatorname{rank}(P) \le n - 2$.
5. *(Exact $\gamma_2 = \gamma_3 = \gamma_4 = \frac{3\pi}{4}$ and $n=4$ rank-2 equality condition.)* For $n \in \{2, 3\}$, parts (3)–(4) immediately give $\gamma_2 = \gamma_3 = \frac{3\pi}{4}$ and force $\operatorname{rank}(P) = 1$. For $n = 4$, if $\operatorname{rank}(P) = 2$, the eigenvalues of $N$ are $\rho \ge \mu \ge 0 > \lambda_3 \ge \lambda_4 \ge -\rho$ with $\lambda_3 + \lambda_4 = -\rho - \mu$. Since $-\rho \le \lambda_4 \le \lambda_3 = -\rho - \mu - \lambda_4 \le -\mu$, we have $(\lambda_3 + \rho)(\lambda_3 + \mu) \le 0$, and the exact polynomial identity
   $$(\mu^2 + \rho^2) - (\lambda_3^2 + \lambda_4^2) = (\mu^2 + \rho^2) - \lambda_3^2 - (-\rho - \mu - \lambda_3)^2 = -2(\lambda_3 + \rho)(\lambda_3 + \mu) \ge 0 \tag{3.2}$$
   yields $\sum_{\lambda_i < 0} \lambda_i^2 \le \mu^2 + \rho^2$, hence $\cos\angle(P, N) \ge -\frac{1}{\sqrt{2}}$, proving $\gamma_4 = \frac{3\pi}{4}$. Furthermore, equality in (3.2) holds **if and only if** $\lambda_3 = -\mu$ and $\lambda_4 = -\rho$ (so $N$ has symmetric spectrum $(\rho, \mu, -\mu, -\rho)$ with $\rho \ge \mu > 0$). $\blacksquare$

### Theorem 3
1. *(All $n \ge 2$.)* For every integer $n \ge 2$,
   $$\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n,$$
   and $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n)$ is always attained at a pure pair $(P, N) \in \mathcal{PSD}_n \times \mathcal{N}_n$.
2. *(Exact copositive maximal angle for $n = 2, 3, 4$.)*
   $$\theta_{\max}(\mathcal{COP}_2) = \theta_{\max}(\mathcal{COP}_3) = \theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}.$$
3. *(Exact value for $\mathcal{PSD}_5 + \mathcal{N}_5$ and strict monotonicity to $n = 10$.)*
   $$\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5 = \arccos\!\left(-\frac{5 + \sqrt{5}}{10}\right) > \frac{3\pi}{4},$$
   and $\theta_{\max}(\mathcal{PSD}_{10} + \mathcal{N}_{10}) = \gamma_{10} \ge \arccos\!\left(-\sqrt{\frac{8}{15}}\right) > \gamma_5$.

### Proof
1. Both $K_1 = \mathcal{PSD}_n$ and $K_2 = \mathcal{N}_n$ are closed self-dual convex cones in $(\mathcal{S}_n, \langle \cdot, \cdot \rangle_F)$, hence acute ($\langle P, P' \rangle \ge 0$ on $\mathcal{PSD}_n$ and $\langle N, N' \rangle \ge 0$ on $\mathcal{N}_n$). Their sum $\mathcal{PSD}_n + \mathcal{N}_n \subseteq \mathcal{COP}_n$ is pointed: if $A, -A \in \mathcal{COP}_n$, then $x^T A x = 0$ for all $x \in \mathbb{R}_+^n$, so $A_{ii} = e_i^T A e_i = 0$ and $A_{ij} = \frac{1}{2}((e_i + e_j)^T A (e_i + e_j) - A_{ii} - A_{jj}) = 0$, giving $A = 0$. Since $\gamma_n \ge \frac{3\pi}{4} > \frac{\pi}{2}$ for all $n \ge 2$, $\mathcal{PSD}_n + \mathcal{N}_n$ is non-acute ($c_* = -\cos\gamma_n \ge \frac{1}{\sqrt{2}} > 0$). Applying Theorem 1(2)–(3) yields $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$, attained at a pure pair $(P, N) \in \mathcal{PSD}_n \times \mathcal{N}_n$.
2. By Diananda's theorem (1962), $\mathcal{COP}_n = \mathcal{PSD}_n + \mathcal{N}_n$ for $n \in \{2, 3, 4\}$. Combining part (1) with Lemma 3.1(5) gives $\theta_{\max}(\mathcal{COP}_n) = \gamma_n = \frac{3\pi}{4}$ for $n \in \{2, 3, 4\}$.
3. By part (1), $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5$. For the lower bound (following Goldberg and Shaked-Monderer 2014, Example 9), let $C_5$ be the adjacency matrix of the $5$-cycle (eigenvalues $2$, $\frac{-1+\sqrt{5}}{2}$ twice, $\frac{-1-\sqrt{5}}{2}$ twice) and let $P_{C_5} \in \mathcal{PSD}_5$ be the rank-$2$ matrix with diagonal entries $2$, $C_5$-edge entries $-\frac{1+\sqrt{5}}{2}$, and complementary $\overline{C_5}$-edge entries $\frac{-1+\sqrt{5}}{2}$. Then $P_{C_5}^2 = 5 P_{C_5}$, $C_5 P_{C_5} = -\frac{1+\sqrt{5}}{2} P_{C_5}$, $\|P_{C_5}\|^2 = 50$, $\|C_5\|^2 = 10$, and $\langle P_{C_5}, C_5 \rangle = -5(1+\sqrt{5})$, giving
   $$\cos\angle(P_{C_5}, C_5) = -\frac{5(1+\sqrt{5})}{\sqrt{500}} = -\frac{1 + \sqrt{5}}{2\sqrt{5}} = -\frac{5 + \sqrt{5}}{10}, \qquad \cos^2\angle(P_{C_5}, C_5) = \frac{3 + \sqrt{5}}{10} > \frac{1}{2}.$$
   The matching upper bound $\gamma_5 \le \arccos(-(5+\sqrt{5})/10)$ is established by Zhang (2021, *ELA* 37, pp. 698–708). For $n = 10$ (following Goldberg and Shaked-Monderer 2014, Section 3, for strongly regular graphs), let $A_{\mathrm{Pet}}$ be the adjacency matrix of the Petersen graph (eigenvalues $3$ with multiplicity $1$, $1$ with multiplicity $5$, and $-2$ with multiplicity $4$). Its scaled negative-definite spectral projector $P_{\mathrm{Pet}} = A_{\mathrm{Pet}}^2 - 4 A_{\mathrm{Pet}} + 3 I_{10} \in \mathcal{PSD}_{10}$ has rank $4$, $A_{\mathrm{Pet}} P_{\mathrm{Pet}} = -2 P_{\mathrm{Pet}}$, $\|A_{\mathrm{Pet}}\|^2 = 30$, and negative-eigenvalue sum of squares $4 \cdot (-2)^2 = 16$, yielding $\cos^2\angle(P_{\mathrm{Pet}}, A_{\mathrm{Pet}}) = \frac{16}{30} = \frac{8}{15} > \frac{3+\sqrt{5}}{10}$ (since $\frac{8}{15} - \frac{3}{10} = \frac{7}{30} > \frac{\sqrt{5}}{10} \iff 49 > 45$). $\blacksquare$

---

## 4. Proof of Theorem 4 (Non-Monotonic Purity Dichotomy & Classification for $n = 2, 3, 4, 5$)

We first prove three elementary structural lemmas needed for the self-contained $n = 5$ purity proof.

### Lemma 4.1 (Bipartite Negative-Graph Obstruction, All $n \ge 2$)
Let $P \in \mathcal{PSD}_n \setminus \{0\}$, and let $G_-(P) = ([n], \{\{i, j\} : i \neq j,\; P_{ij} < 0\})$ be its negative-entry graph. If $G_-(P)$ is bipartite, then
$$\frac{\|P_-\|}{\|P\|} \le \frac{1}{\sqrt{2}}, \qquad \text{equivalently} \qquad \angle(P, N) \le \frac{3\pi}{4} \quad \forall N \in \mathcal{N}_n \setminus \{0\}.$$

**Proof.** Let $[n] = A \sqcup B$ be a bipartition of $G_-(P)$, and let $S = \operatorname{diag}(s_1, \dots, s_n)$ with $s_i = +1$ for $i \in A$ and $s_i = -1$ for $i \in B$. Since $P \succeq 0$, also $S P S \succeq 0$, so
$$0 \le \langle P, S P S \rangle = \sum_{s_i s_j = +1} P_{ij}^2 - \sum_{s_i s_j = -1} P_{ij}^2 = \|P\|^2 - 2\sum_{s_i s_j = -1} P_{ij}^2.$$
Every negative entry of $P$ crosses the cut $(A, B)$ ($s_i s_j = -1$), so $\|P_-\|^2 \le \sum_{s_i s_j = -1} P_{ij}^2 \le \frac{1}{2}\|P\|^2$. $\blacksquare$

### Lemma 4.2 (Perron–Frobenius Z-Matrix Obstruction, All $n \ge 2$)
Let $P \in \mathcal{PSD}_n \setminus \{0\}$ be a Z-matrix (i.e., $P_{ij} \le 0$ for all $i \neq j$). Then $\frac{\|P_-\|}{\|P\|} \le \frac{1}{\sqrt{2}}$.

**Proof.** Write $P = D - B$ where $D = \operatorname{diag}(d_1, \dots, d_n) \ge 0$ and $B = P_- \in \mathcal{N}_n$ has zero diagonal. Restricting to the principal submatrix indexed by $I = \{i : d_i > 0\}$ (since $d_i = 0$ and $P \succeq 0$ force row and column $i$ of $P$ to vanish), assume without loss of generality that $D \succ 0$. Then $P \succeq 0 \iff R := D^{-1/2} B D^{-1/2} \preceq I$, so $\lambda_{\max}(R) \le 1$. Because $R$ is symmetric and entrywise nonnegative, the Perron–Frobenius theorem gives $\rho(R) = \lambda_{\max}(R) \le 1$, hence $\lambda_{\min}(R) \ge -\rho(R) \ge -1$, so $I + R \succeq 0$ and therefore $D + B = D^{1/2}(I + R)D^{1/2} \succeq 0$. Consequently,
$$0 \le \langle D - B,\; D + B \rangle = \|D\|^2 - \|B\|^2 \implies \|B\|^2 \le \|D\|^2 \implies \frac{\|B\|^2}{\|D - B\|^2} = \frac{\|B\|^2}{\|D\|^2 + \|B\|^2} \le \frac{1}{2}. \quad \blacksquare$$

### Lemma 4.3 (Rank-3 Strict Exclusion at $n = 5$; cf. Zhang 2021, Section 3)
Let $N \in \mathcal{N}_5 \setminus \{0\}$ have zero diagonal ($\operatorname{diag}(N) = 0$), and let $P \in \mathcal{PSD}_5 \setminus \{0\}$ be a positive scalar multiple of the negative-definite part $N_{\mathrm{neg}}$ of $N$. If $\operatorname{rank}(P) = 3$, then $\angle(P, N) < \frac{3\pi}{4}$.

**Proof.** The matrix $N$ has $\operatorname{diag}(N) = 0$ and eigenvalues $\rho \ge \mu \ge 0 > -a \ge -b \ge -c \ge -\rho$ (allowing $\mu = 0$) with $a, b, c > 0$ and $a + b + c = \rho + \mu \le 2\rho$. Since $P$ is a positive scalar multiple of $N_{\mathrm{neg}}$, $\cos\angle(P, N) = -\sqrt{(a^2 + b^2 + c^2)/(\rho^2 + \mu^2 + a^2 + b^2 + c^2)}$, so $\angle(P, N) < \frac{3\pi}{4}$ is equivalent to $a^2 + b^2 + c^2 < \rho^2 + \mu^2$. Substituting $\mu = a + b + c - \rho$, we have the exact polynomial identity
$$(\rho^2 + \mu^2) - (a^2 + b^2 + c^2) = 2\big((\rho - c)(\rho - a - b) + ab\big). \tag{4.1}$$
- If $a + b \le \rho$, then $(\rho - c)(\rho - a - b) \ge 0$ and $ab > 0$, so (4.1) is strictly positive.
- If $a + b > \rho$, set $x := \rho - a$ and $y := \rho - b$. Since $0 < a \le b \le c \le \rho$ and $a + b > \rho$, we have $x \ge y \ge 0$, $x + y = 2\rho - a - b < \rho$ (so $2y \le x + y < \rho$, hence $\rho - 2y > 0$ and $\rho - x > 0$), and $\rho - c \le \rho - b = y$. Since $a + b - \rho = \rho - x - y > 0$, we obtain
  $$ab - (\rho - c)(a + b - \rho) \ge (\rho - x)(\rho - y) - y(\rho - x - y) = (\rho - x)(\rho - 2y) + y^2 > 0.$$
Hence $(\rho^2 + \mu^2) - (a^2 + b^2 + c^2) > 0$ in both cases. $\blacksquare$

### Theorem 4 (Complete Purity Dichotomy & Classification for $n = 2, 3, 4, 5$)
1. **($n \in \{2, 3\}$: universal purity.)** Every unit maximizing pair $(X, Y)$ of $\theta_{\max}(\mathcal{COP}_n) = \frac{3\pi}{4}$ is pure: either $(X, Y) \in \mathcal{PSD}_n \times \mathcal{N}_n$ or $(X, Y) \in \mathcal{N}_n \times \mathcal{PSD}_n$, with the PSD member of rank $1$ ($P = uu^T$, $\|u_+\| = \|u_-\|$) and the nonnegative member equal to $\sqrt{2} P_-$.
2. **($n = 4$: exact classification of non-pure maximizers.)** Non-pure unit maximizing pairs of $\theta_{\max}(\mathcal{COP}_4) = \frac{3\pi}{4}$ exist, and up to simultaneous permutation of rows and columns every non-pure unit maximizing pair has the exact form
   $$X(\theta) = \frac{\cos\theta}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix} \oplus \frac{\sin\theta}{\sqrt{2}}\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad
     Y(\theta) = \frac{\cos\theta}{\sqrt{2}}\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix} \oplus \frac{\sin\theta}{2}\begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix} \tag{4.2}$$
   for a unique $\theta \in (0, \pi/2)$.
3. **($n = 5$: return to universal purity.)** Every unit maximizing pair $(X, Y)$ of $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5) = \gamma_5$ is pure: either $(X, Y) \in \mathcal{PSD}_5 \times \mathcal{N}_5$ or $(X, Y) \in \mathcal{N}_5 \times \mathcal{PSD}_5$.

### Proof
Let $X = P_1 + N_1$ and $Y = P_2 + N_2$ ($P_1, P_2 \in \mathcal{PSD}_n$, $N_1, N_2 \in \mathcal{N}_n$) be a **non-pure** unit maximizing pair of $\theta_{\max}(\mathcal{PSD}_n + \mathcal{N}_n) = \gamma_n$, meaning $t := \|P_1\|^2 = \|N_2\|^2 \in (0, 1)$ and $1 - t = \|P_2\|^2 = \|N_1\|^2 \in (0, 1)$ in Theorem 2. By Theorem 2 and Lemma 3.1(2):
- Both $(P_1, N_2)$ and $(P_2, N_1)$ are pure maximizers attaining $\gamma_n$, so $N_2 = \alpha_1 (P_1)_-$ and $N_1 = \alpha_2 (P_2)_-$ for positive scalars $\alpha_1, \alpha_2 > 0$;
- $\langle P_1, P_2 \rangle = 0$ (equivalently $P_1 P_2 = 0$, i.e., $\operatorname{im}(P_1) \perp \operatorname{im}(P_2)$);
- $\langle N_1, N_2 \rangle = 0$, so the negative-entry graphs $G_1 := G_-(P_1)$ and $G_2 := G_-(P_2)$ are **edge-disjoint** ($E(G_1) \cap E(G_2) = \emptyset$);
- $\langle P_1, N_1 \rangle = 0$ and $\langle P_2, N_2 \rangle = 0$. Since $P_1$ is entrywise nonnegative on $E(G_2) = \operatorname{supp}(N_1)$ (as $E(G_1) \cap E(G_2) = \emptyset$) and $N_1 > 0$ on $E(G_2)$, $\langle P_1, N_1 \rangle = 0$ forces **$(P_1)_{ij} = 0$ for every $\{i, j\} \in E(G_2)$**. Symmetrically, **$(P_2)_{ij} = 0$ for every $\{i, j\} \in E(G_1)$**.

We now analyze $n = 2, 3, 4, 5$ in turn.

**Part (1): $n \in \{2, 3\}$.** By Lemma 3.1(3)–(5), both $P_1$ and $P_2$ have rank $1$: $P_1 = u u^T$ and $P_2 = w w^T$ with $\|u_+\| = \|u_-\| > 0$, $\|w_+\| = \|w_-\| > 0$, and $u^T w = 0$. Write $S_u^+ = \operatorname{supp}(u_+)$, $S_u^- = \operatorname{supp}(u_-)$, $S_w^+ = \operatorname{supp}(w_+)$, $S_w^- = \operatorname{supp}(w_-)$, all nonempty. Since $E(G_1) = S_u^+ \times S_u^-$ and $(P_2)_{ij} = w_i w_j = 0$ for all $(i, j) \in S_u^+ \times S_u^-$, the set $\operatorname{supp}(w) = S_w^+ \cup S_w^-$ cannot intersect both $S_u^+$ and $S_u^-$. Symmetrically, $\operatorname{supp}(u)$ cannot intersect both $S_w^+$ and $S_w^-$. Therefore every index $i \in \operatorname{supp}(u) \cap \operatorname{supp}(w)$ belongs to a single sign-block of $u$ and a single sign-block of $w$, so all nonzero terms $u_i w_i$ have the **same sign**. Thus $u^T w = 0$ forces
$$\operatorname{supp}(u) \cap \operatorname{supp}(w) = \emptyset. \tag{4.3}$$
Since $|\operatorname{supp}(u)| \ge 2$ and $|\operatorname{supp}(w)| \ge 2$, this requires $n \ge |\operatorname{supp}(u)| + |\operatorname{supp}(w)| \ge 4$, impossible for $n \in \{2, 3\}$. Hence every maximizing pair is pure for $n \in \{2, 3\}$.

**Part (2): $n = 4$.** By Lemma 3.1(4), $\operatorname{rank}(P_1), \operatorname{rank}(P_2) \in \{1, 2\}$.
- *Case $(\operatorname{rank}(P_1), \operatorname{rank}(P_2)) = (1, 1)$:* By (4.3), $\operatorname{supp}(u)$ and $\operatorname{supp}(w)$ are disjoint subsets of $\{1, 2, 3, 4\}$ of size $\ge 2$, so $|\operatorname{supp}(u)| = |\operatorname{supp}(w)| = 2$. Up to simultaneous permutation of $\{1, 2, 3, 4\}$, $\operatorname{supp}(u) = \{1, 2\}$ and $\operatorname{supp}(w) = \{3, 4\}$. Since $\|u_+\| = \|u_-\|$ and $\|w_+\| = \|w_-\|$, we have $u = a(1, -1, 0, 0)^T$ and $w = b(0, 0, 1, -1)^T$ ($a, b > 0$), while $N_2 = \sqrt{2}(P_1)_-$ and $N_1 = \sqrt{2}(P_2)_-$. Imposing $\|P_1\| = \|N_2\| = \cos\theta$ and $\|P_2\| = \|N_1\| = \sin\theta$ ($\theta \in (0, \pi/2)$) yields precisely (4.2). Conversely, direct verification (and Theorem 2) shows that every pair in (4.2) is a unit maximizing pair in $\mathcal{COP}_4$ with neither $X(\theta)$ nor $Y(\theta)$ in $\mathcal{PSD}_4 \cup \mathcal{N}_4$.
- *Case $\operatorname{rank}(P_1) = 2$ (or symmetrically $\operatorname{rank}(P_2) = 2$):* We show this is impossible. By Lemma 3.1(5), $N_2$ has symmetric spectrum $(\rho, \mu, -\mu, -\rho)$ with $\rho \ge \mu > 0$. Therefore:
  1. $\det(N_2) = \rho^2 \mu^2 > 0$, so the support graph $G_1 = G(N_2)$ contains a perfect matching, say $M_1 = \{\{1, 2\}, \{3, 4\}\} \subseteq E(G_1)$;
  2. $\operatorname{tr}(N_2^3) = \rho^3 + \mu^3 + (-\mu)^3 + (-\rho)^3 = 0$; since $N_2 \ge 0$, every term $(N_2)_{ij}(N_2)_{jk}(N_2)_{ki} \ge 0$ vanishes, so $G_1$ is triangle-free on $4$ vertices and therefore **bipartite**.
  Let $S_1 = \operatorname{diag}(\pm 1)$ encode a bipartition $A_1 \sqcup B_1$ of $G_1$. Then $S_1 N_2 S_1 = -N_2$, so by uniqueness of the orthogonal spectral decomposition $N_2 = Q_1 - \tilde{P}_1$ ($\tilde{P}_1 \propto P_1$, $Q_1 \succeq 0$, $\tilde{P}_1 Q_1 = 0$), we have $Q_1 = S_1 \tilde{P}_1 S_1$, hence **$N_2 = S_1 \tilde{P}_1 S_1 - \tilde{P}_1$** and **$P_1 (S_1 P_1 S_1) = 0$**. In particular, for every cross-cut pair $(i, j) \in A_1 \times B_1$ ($s_i s_j = -1$), the identity $N_2 = S_1 \tilde{P}_1 S_1 - \tilde{P}_1$ gives $(N_2)_{ij} = -2(\tilde{P}_1)_{ij} \ge 0$, which forces **$(P_1)_{ij} \le 0$ for all $(i, j) \in A_1 \times B_1$** (no positive entries of $P_1$ can cross the cut $(A_1, B_1)$).
  - *Subcase $\operatorname{rank}(P_2) = 1$, $P_2 = w w^T$:* Since $(P_2)_{12} = w_1 w_2 = 0$ and $(P_2)_{34} = w_3 w_4 = 0$, $w$ has at most one nonzero entry in $\{1, 2\}$ and at most one in $\{3, 4\}$. Because $\|w_+\| = \|w_-\| > 0$, up to swapping $1 \leftrightarrow 2$ and $3 \leftrightarrow 4$ we have $w = c(1, 0, -1, 0)^T$ ($c > 0$). Thus $E(G_2) = \{\{1, 3\}\}$, forcing $(P_1)_{13} = 0$. On the other hand, $P_1 w = 0$ (from $P_1 P_2 = 0$) yields column $1$ of $P_1$ equal to column $3$ of $P_1$, so $(P_1)_{11} = (P_1)_{13} = 0$, forcing row $1$ of $P_1$ to vanish and contradicting $(P_1)_{12} < 0$.
  - *Subcase $\operatorname{rank}(P_2) = 2$:* By the same reasoning, $G_2$ is bipartite and contains a perfect matching $M_2$ edge-disjoint from $E(G_1) \supseteq M_1$; up to relabeling $3 \leftrightarrow 4$, $M_2 = \{\{1, 3\}, \{2, 4\}\}$. Since $1, 2$ are in opposite parts of $G_1$ and $3, 4$ are in opposite parts of $G_1$, there are two possibilities for the bipartition $A_1 \sqcup B_1$ of $G_1$:
    - *Option (i): $A_1 = \{1, 3\}$, $B_1 = \{2, 4\}$.* Since $P_1$ vanishes on $M_2 = \{\{1, 3\}, \{2, 4\}\}$ and $(P_1)_{ij} \le 0$ for all cross-cut pairs $(i, j) \in A_1 \times B_1$ (by the cross-cut identity $(N_2)_{ij} = -2(\tilde{P}_1)_{ij} \ge 0$ proved above), ordering coordinates as $(1, 3, 2, 4)$ gives $P_1 = \begin{pmatrix} D_A & -B \\ -B^T & D_B \end{pmatrix}$ with $D_A = \operatorname{diag}(a_1, a_3) \succ 0$, $D_B = \operatorname{diag}(a_2, a_4) \succ 0$, and $B = \begin{pmatrix} b_1 & c \\ d & b_2 \end{pmatrix} \ge 0$ where $b_1, b_2 > 0$ (since $M_1 \subseteq E(G_1)$) and $c, d \ge 0$. Here $S_1 P_1 S_1 = \begin{pmatrix} D_A & B \\ B^T & D_B \end{pmatrix}$, and the top-left block of $P_1 (S_1 P_1 S_1) = 0$ reads $B B^T = D_A^2$, which is diagonal. Its $(1, 2)$ entry is $b_1 d + c b_2 = 0$; since $b_1, b_2 > 0$ and $c, d \ge 0$, we obtain $c = d = 0$ and $a_1 = a_2 = b_1$, $a_3 = a_4 = b_2$.
    - *Option (ii): $A_1 = \{1, 4\}$, $B_1 = \{2, 3\}$.* Since $P_1$ vanishes on $M_2 = \{\{1, 3\}, \{2, 4\}\}$, ordering coordinates as $(1, 4, 2, 3)$ gives $P_1 = \begin{pmatrix} A & -B \\ -B^T & C \end{pmatrix}$ where $B = \operatorname{diag}(b_1, b_2)$ ($b_1, b_2 > 0$), $A = \begin{pmatrix} a_1 & c \\ c & a_4 \end{pmatrix}$, $C = \begin{pmatrix} a_2 & d \\ d & a_3 \end{pmatrix}$ with $a_i > 0$. The diagonal blocks of $P_1(S_1 P_1 S_1) = 0$ give $A^2 = B B^T = \operatorname{diag}(b_1^2, b_2^2)$ and $C^2 = B^T B = \operatorname{diag}(b_1^2, b_2^2)$. Their $(1, 2)$ entries are $(a_1 + a_4)c = 0$ and $(a_2 + a_3)d = 0$, forcing $c = d = 0$ and $a_1 = a_2 = b_1$, $a_3 = a_4 = b_2$.

    Thus in **both** options, in the original ordering $(1, 2, 3, 4)$,
    $$P_1 = b_1 (e_1 - e_2)(e_1 - e_2)^T + b_2 (e_3 - e_4)(e_3 - e_4)^T \qquad (b_1, b_2 > 0).$$
    By the identical argument applied to $P_2$ with $M_2 = \{\{1, 3\}, \{2, 4\}\}$,
    $$P_2 = q_1 (e_1 - e_3)(e_1 - e_3)^T + q_2 (e_2 - e_4)(e_2 - e_4)^T \qquad (q_1, q_2 > 0).$$
    Therefore $\langle P_1, P_2 \rangle = (b_1 + b_2)(q_1 + q_2) > 0$, contradicting $\langle P_1, P_2 \rangle = 0$.

**Part (3): $n = 5$.** Suppose for contradiction that a non-pure unit maximizing pair $(X, Y)$ exists in $\mathcal{PSD}_5 + \mathcal{N}_5$. By Theorem 3(3), $\gamma_5 \ge \arccos(-(5+\sqrt{5})/10) > \frac{3\pi}{4}$. Therefore both pure maximizers $(P_1, N_2)$ and $(P_2, N_1)$ satisfy $\angle(P_1, N_2) = \angle(P_2, N_1) = \gamma_5 > \frac{3\pi}{4}$.
1. By Lemma 3.1(3) (rank $1 \implies \le \frac{3\pi}{4}$), Lemma 3.1(4) (rank $4 \implies < \frac{3\pi}{4}$), and Lemma 4.3 (rank $3 \implies < \frac{3\pi}{4}$), we must have **$\operatorname{rank}(P_1) = \operatorname{rank}(P_2) = 2$**.
2. By Lemma 4.1, both negative-entry graphs $G_1 = G_-(P_1)$ and $G_2 = G_-(P_2)$ must be **non-bipartite** subgraphs of $K_5$, and they are edge-disjoint with $P_1 = 0$ on $E(G_2)$ and $P_2 = 0$ on $E(G_1)$.
3. Every non-bipartite graph on $5$ vertices contains either a triangle $K_3$ or is a $5$-cycle $C_5$ (confirmed exhaustively over all $2^{10} = 1024$ labeled graphs on $5$ vertices: $376$ bipartite, $636$ triangle-containing, and $12$ copies of $C_5$).
   - **Case A: $G_2$ contains a triangle $\{i, j, k\}$** (or symmetrically $G_1$ contains a triangle). Then $(P_1)_{ij} = (P_1)_{ik} = (P_1)_{jk} = 0$. Since $P_1 \in \mathcal{PSD}_5$ has rank $2$, write $P_1 = V^T V$ with $V = [v_1, \dots, v_5] \in \mathbb{R}^{2 \times 5}$. Then $v_i, v_j, v_k \in \mathbb{R}^2$ are three mutually orthogonal vectors in $\mathbb{R}^2$, so at least one of $v_i, v_j, v_k$ is $0$. Consequently $P_1$ has a zero row and column, reducing it to a $4 \times 4$ PSD matrix, whence $\angle(P_1, N_2) \le \gamma_4 = \frac{3\pi}{4} < \gamma_5$, a contradiction.
   - **Case B: Neither $G_1$ nor $G_2$ contains a triangle.** Then both $G_1$ and $G_2$ are $5$-cycles, and being edge-disjoint subgraphs of $K_5$ (which has $10$ edges) forces $E(G_1) \sqcup E(G_2) = E(K_5)$. Since $P_1$ is negative on $E(G_1)$ and vanishes on $E(G_2)$, $P_1$ has no positive off-diagonal entries—it is a PSD Z-matrix. By Lemma 4.2, $\angle(P_1, N_2) \le \frac{3\pi}{4} < \gamma_5$, a contradiction.

Thus every maximizing pair of $\theta_{\max}(\mathcal{PSD}_5 + \mathcal{N}_5)$ is pure. $\blacksquare$

---

## 5. Exact-Oracle Machine Verification (`verify.py`)

The companion script `verify.py` (pure Python 3 stdlib, zero `float`/`complex`, zero `assert`, executed under `python3 -I -O verify.py`) checks the polynomial identities, explicit witnesses, obtuse stress fixtures, negative controls, and finite graph classifications underlying Theorems 1–4:
1. Exact multivariate polynomial identities (1.2), (1.3), (3.2), (4.1), and the Case B SOS identity in Lemma 4.3 over $\mathbb{Q}$.
2. Exact rational obtuse stress fixtures ($\langle X, Y \rangle < 0$) for Theorem 1 exercising both normalized Case 1 ($p_{1,n} + p_{2,n} > 0$) and normalized Case 2 ($p_{1,n} + p_{2,n} < 0$) including mixed-sign combinations, plus exact rational verification of both sharpness counterexamples in Proposition 1.1.
3. Exact `LDL^T` PSD certifications (including integer-input coercion and ragged/dimension negative controls) and cosine checks for pure witnesses at $n = 2, 3, 4$, exact $\mathbb{Q}(\sqrt{5})$ certification of $(P_{C_5}, C_5)$ (including exact KKT dual $\mathcal{DNN}_5$ membership of $G_X, G_Y$ and strict positivity against all $12$ permuted Horn matrices), and exact rational certification of the Petersen-graph witness at $n = 10$ with strict fail-closed outward-rounded interval separation (`cur.lo > nxt.hi`) $\frac{8}{15} > \frac{3+\sqrt{5}}{10} > \frac{1}{2}$.
4. Exact $\mathbb{Q}(\sqrt{2})$ verification of the non-pure $n = 4$ family (4.2) across Pythagorean triples, plus exhaustive enumeration of all $2^6 = 64$ labeled $4$-vertex graphs and all $2^{10} = 1024$ labeled $5$-vertex graphs confirming the combinatorial claims in Theorem 4.

---

## References

- A. Berman, M. Dür, and N. Shaked-Monderer. *Open problems in the theory of completely positive and copositive matrices.* Electronic Journal of Linear Algebra, 29:46–58, 2015. `DOI: 10.13001/1081-3810.2943`.
- P. H. Diananda. *On non-negative forms in real variables some or all of which are non-negative.* Proc. Cambridge Philos. Soc., 58:17–25, 1962.
- F. Goldberg and N. Shaked-Monderer. *On the maximal angle between copositive matrices.* Electronic Journal of Linear Algebra, 27:837–850, 2014 (`arXiv:1307.7519v2`). `DOI: 10.13001/1081-3810.2842`.
- D. Gourion. *The maximal angle between $3 \times 3$ copositive matrices.* Optimization Letters, 2025/2026 (`arXiv:2501.03773v1`). `DOI: 10.1007/s11590-025-02254-w`.
- J.-B. Hiriart-Urruty and A. Seeger. *A variational approach to copositive matrices.* SIAM Review, 52(4):593–629, 2010. `DOI: 10.1137/090750391`.
- A. Iusem and A. Seeger. *On pairs of vectors achieving the maximal angle of a convex cone.* Mathematical Programming, Ser. B, 104(2–3):501–523, 2005.
- M. Orlitzky. *When a maximal angle among cones is nonobtuse.* Computational and Applied Mathematics, 39:Article 83, 2020. `DOI: 10.1007/s40314-020-1115-y`.
- R. T. Rockafellar. *Convex Analysis.* Princeton University Press, 1970.
- G. Yu and Q. Zhang. *The angular spectrum of the $3 \times 3$ copositive cone.* Electronic Journal of Linear Algebra, 41:122–141, 2025. `DOI: 10.13001/ela.2025.8551`.
- Q. Zhang. *The maximal angle between $5 \times 5$ positive semidefinite and $5 \times 5$ nonnegative matrices.* Electronic Journal of Linear Algebra, 37:698–708, 2021. `DOI: 10.13001/ela.2021.6647`.
