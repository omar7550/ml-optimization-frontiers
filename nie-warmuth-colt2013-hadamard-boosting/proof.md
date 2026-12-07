# Universal-Hadamard Impossibility, Order-16 ($t=10$) Separation, and Asymptotic $\Omega(\sqrt{\log n})$ Refutation of Nie–Warmuth–Vishwanathan–Zhang (COLT 2013) Conjecture 2

## 1. Official Problem Statement and Prior Status

**Official PMLR Citation:**
Jiazhong Nie, Manfred K. Warmuth, S.V.N. Vishwanathan, and Xinhua Zhang, *"Open Problem: Lower bounds for Boosting with Hadamard Matrices,"* Proceedings of the 26th Annual Conference on Learning Theory (COLT 2013), PMLR Vol. 30, pp. 1076–1079, 2013.
- Official PMLR landing page: `https://proceedings.mlr.press/v30/Nie13.html`
- Official PMLR PDF: `https://proceedings.mlr.press/v30/Nie13.pdf`
- Authors' COLT 2013 presentation slides (explicitly specifying the Sylvester recursion on slide 8): `https://mwarmuth.bitbucket.io/pubs/open/P10talk.pdf`

### 1.1 Exact Notation and Definitions (From Nie et al., 2013 PDF & Slides)

For an $m \times t$ real matrix $U_t$, let $S^t := \{w \in \mathbb{R}_{\ge 0}^t : \sum_{j=1}^t w_j = 1\}$ denote the $t$-dimensional probability simplex. The minimax value of $U_t$ is defined by
$$\mathrm{val}(U_t) := \min_{d \in S^m} \max_{w \in S^t} d^\top U_t w = \max_{w \in S^t} \min_{r=1,\dots,m} [U_t w]_r.$$
For any matrix $U \in \{-1, +1\}^{(n-1) \times n}$, define the symmetrized game matrix $\begin{pmatrix} U \\ -U \end{pmatrix} \in \{-1, +1\}^{2(n-1) \times n}$ and its value
$$\mathrm{val}_D(U) := \mathrm{val}\!\begin{pmatrix} U \\ -U \end{pmatrix} = -\min_{w \in S^n} \|Uw\|_\infty \le 0.$$
For any $1 \le t \le n$, the $t$-column gap of $U$ is
$$\mathrm{gap}_t(U) := \mathrm{val}_D(U) - \max_{U_t} \mathrm{val}_D(U_t),$$
where the maximum ranges over all $(n-1) \times t$ submatrices $U_t$ formed by choosing $t$ columns of $U$. In particular, whenever $\mathrm{val}_D(U) = 0$,
$$\mathrm{gap}_t(U) = -\max_{U_t} \mathrm{val}_D(U_t) = \min_{U_t} \min_{w \in S^t} \|U_t w\|_\infty.$$

Let $n = 2^k$ ($k \ge 1$) and let $H_n = H_2^{\otimes k} \in \{-1,+1\}^{n \times n}$ be the $n \times n$ Sylvester Hadamard matrix (with $H_2 = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$, whose first row is $\mathbf{1}_n^\top$). Define $\hat{H}_n \in \{-1,+1\}^{(n-1) \times n}$ to be $H_n$ with its first row removed. Since every row of $\hat{H}_n$ sums to $0$, $\mathrm{val}_D(\hat{H}_n) = 0$. Nie et al. (2013) prove the $\ell_2$/Parseval lower bound
$$\mathrm{gap}_t(\hat{H}_n) \ge \sqrt{\frac{n - t}{(n - 1) t}} \qquad (1 \le t \le n),$$
which yields $\mathrm{gap}_t(\hat{H}_n) \ge \frac{1}{\sqrt{2t}}$ for $1 \le t \le n/2$, and pose two open conjectures:

> **Conjecture 1 (Nie et al., COLT 2013, p. 3):** *There are fixed fractions $c, c' \in (0, 1)$ and $n_0$ such that the gap of $\hat{H}$ is lower bounded as follows: $\forall n \ge n_0$ and $\log n \le t \le c n$,*
> $$\mathrm{val}_D(\hat{H}) - \max_{\hat{H}_t} \mathrm{val}_D(\hat{H}_t) \ge c' \sqrt{\frac{\log n}{t}}.$$

> **Conjecture 2 (Nie et al., COLT 2013, p. 3):** *For any $(n-1) \times n$ dimensional $\pm 1$ valued matrix $U$ satisfying $\mathrm{val}_D(U) = 0$, the following inequality holds for $1 \le t \le n$:*
> $$\max_{\hat{H}_t} \mathrm{val}_D(\hat{H}_t) \le \max_{U_t} \mathrm{val}_D(U_t),$$
> *where $\hat{H}_t$ is any $t$ column sub-matrix of $\hat{H}$ and $U_t$ is any $t$ column sub-matrix of $U$.*

Nie et al. (2013) note that they verified Conjecture 2 by combinatorial arguments for $n \in \{2, 4, 8\}$ (all $t \le n$) and for $n = 2^k$ when $n - 2 \le t \le n$.

### 1.2 Relation to Prior Work, Priority Attribution, and Scope of Novel Contributions

- **Prior status of Conjecture 1:** Mathiasen, Larsen, and Grønlund (ICML 2019, PMLR Vol. 97, pp. 4392–4401; full version `arXiv:1901.10789`) introduced *SparsiBoost*, proving a universal upper bound $\mathrm{gap}_t(U) = O\big(\sqrt{\frac{\log(2 + n/t)}{t}}\big)$ for every matrix $U$. This refutes Conjecture 1 in the regime $t = n^{1 - o(1)}$ (where $\log(n/t) = o(\log n)$, including any fixed constant fraction $t = c n$). However, at $t = \Theta(\sqrt{n})$, $\log(n/t) = \Theta(\log n)$, so SparsiBoost does not refute Conjecture 1 there; meanwhile, Klein and Young (IPCO 1999, Theorem 1) prove an $\Omega\big(\sqrt{\frac{\log n}{t}}\big)$ lower bound for random game matrices for $\log n \le t \le n^\alpha$ ($\alpha \in (0, 1/2)$), and Mathiasen et al. (2019) prove a matching $\Omega\big(\sqrt{\frac{\log(n/t)}{t}}\big)$ lower bound for random $\pm 1$ matrices up to $t \le n/C$.
- **Prior finite refutation of Conjecture 2 at $n = 16, t = 6$ (Explicit Priority Credit):** On November 28, 2026—prior to this manuscript—Qianghao Wu (`zenodo.org/records/24613532`) publicly refuted Conjecture 2 at $n = 16, t = 6$ using a truncation of Hall's class `Had.16.3` (Hadamard-equivalent by column permutation and signed row permutation to our $H^{(4)}$ below), establishing the exact value $-\frac{3}{7} < -\frac{1}{3}$ with rational dual certificates for all $8008$ subsets. Wu's preprint explicitly left open whether *some* other normalized $16 \times 16$ Hadamard matrix satisfies Conjecture 2 for all $t$, did not report the complementary $t = 10$ separation, and did not address asymptotic separation as $n \to \infty$.
- **Our novel contributions (building on and explicitly crediting Wu 2026 for $n = 16, t = 6$):** In our literature sweep through late November 2026 (see [prior-art.json](prior-art.json)), no prior proof was located for the universal-Hadamard impossibility at order $16$, the complementary $n = 16, t = 10$ separation, or the unbounded asymptotic $\Omega(\sqrt{\log n})$-factor refutation of Conjecture 2 with exact $\mathrm{val}_D(U) = 0$:
  1. **Theorem 1 (Order-16 Separation at $t = 10$ and Independent Orbit/Parseval Certification of $t = 6$):** Using the explicit non-Sylvester $16 \times 16$ Hadamard matrix $H^{(4)}$ (equivalent to Wu's `Had.16.3`), $U = \hat{H}^{(4)} \in \{-1,+1\}^{15 \times 16}$ satisfies $\mathrm{val}_D(U) = 0$ and
     $$\max_{U_6} \mathrm{val}_D(U_6) = -\frac{3}{7} < -\frac{1}{3} = \max_{\hat{H}_{16,6}} \mathrm{val}_D(\hat{H}_{16,6}) \quad \text{(independently confirming Wu, 2026)},$$
     $$\max_{U_{10}} \mathrm{val}_D(U_{10}) = -\frac{1}{4} < -\frac{1}{5} = \max_{\hat{H}_{16,10}} \mathrm{val}_D(\hat{H}_{16,10}) \quad \text{(novel complementary support } t = 10\text{)}.$$
     We provide two independent proofs: (a) a short Parseval/bent-set strict separation proof, and (b) exact integer primal–dual certificates compressed via the 2688-element automorphism group of $U$ (11 orbits each at $t = 6$ and $t = 10$).
  2. **Theorem 2 (No Universal Normalized Hadamard Maximizer at Order $16$ — Resolving the Question Left Open by Wu 2026):** Even if Conjecture 2 is weakened to ask whether *some* normalized $16 \times 16$ Hadamard matrix $H$ (with its all-ones row removed) maximizes $\mathrm{gap}_t(\hat{H})$ simultaneously for all $1 \le t \le 16$, the answer is still **no**. We prove directly (without appealing to Hall's classification) that any normalized $16 \times 16$ Hadamard matrix achieving $\mathrm{gap}_4(\hat{H}) = 1$ must be Hadamard-equivalent (fixing the deleted all-ones row) to Sylvester $H_{16}$, which fails at $t \in \{6, 10\}$.
  3. **Theorem 3 (Direct $O(1/\sqrt{t})$ Upper Bound for Sylvester $\hat{H}_n$ at $t = \Theta(\sqrt{n})$):** Applying the classical cubic Gold map $x \mapsto x^3$ over $\mathbb{F}_{2^m}$ with a self-contained 10-line squaring proof (and a doubled construction for odd $k = 2m+1$), we show that for every $k \ge 2$, $n = 2^k$, and $t = 2^{\lceil k/2 \rceil} \in \{\sqrt{n}, \sqrt{2n}\}$,
     $$\mathrm{gap}_t(\hat{H}_n) \le \frac{2\sqrt{2}}{\sqrt{t}} \quad \text{(and } \le \sqrt{\frac{2}{t}} \text{ when } k = 2m \text{ with } m \text{ odd)}.$$
     Thus Sylvester $\hat{H}_n$ itself misses $\sqrt{(\log n)/t}$ by a full $\Theta(\sqrt{\log n})$ factor at $t = \Theta(\sqrt{n})$, complementing SparsiBoost (Mathiasen et al., ICML 2019).
  4. **Theorem 4 (Asymptotic $\Omega(\sqrt{\log n})$-Factor Refutation of Conjecture 2 with Exact $\mathrm{val}_D(U) = 0$):** We give a completely self-contained, explicit-constant probabilistic proof that for every $n = 2^k$ with $k \ge 45$ and $t = 2^{\lceil k/2 \rceil}$, there exists a row-balanced matrix $U \in \{-1,+1\}^{(n-1)\times n}$ with exact $\mathrm{val}_D(U) = 0$ and $\mathrm{gap}_t(U) \ge \frac{1}{80}\sqrt{\frac{\ln n}{t}}$. Combined with Theorem 3, for all $k \ge 74000$,
     $$\frac{\mathrm{gap}_t(U)}{\mathrm{gap}_t(\hat{H}_n)} \ge \frac{1}{160\sqrt{2}} \sqrt{\ln n} > 1,$$
     showing that Conjecture 2 fails asymptotically by an unbounded $\Omega(\sqrt{\log n})$ multiplicative factor as $n = 2^k \to \infty$.

---

## 2. Preliminary Lemmas: Parseval Equality and Exact Primal–Dual Certification

### Lemma 1 (Exact Parseval Lower Bound and Equality Condition for Any Hadamard Matrix)
Let $H \in \{-1, +1\}^{n \times n}$ ($n \ge 2$) be any Hadamard matrix ($H^\top H = n I_n$) whose first row is $\mathbf{1}_n^\top$, and let $U = \hat{H} \in \{-1, +1\}^{(n-1) \times n}$ be obtained by removing row $0$. Then:
1. $\mathrm{val}_D(U) = 0$.
2. For every $1 \le t \le n$, every $(n-1) \times t$ column submatrix $U_t$ of $U$, and every $w \in S^t$,
   $$\|U_t w\|_\infty \ge \sqrt{\frac{n - t}{(n - 1) t}}.$$
3. Equality $\|U_t w\|_\infty = \sqrt{\frac{n - t}{(n - 1) t}}$ holds if and only if **both**:
   - $w = \frac{1}{t}\mathbf{1}_t$ is uniform, and
   - $|(U_t \mathbf{1}_t)_r| = \sqrt{\frac{t(n - t)}{n - 1}}$ for every row $r \in \{1, \dots, n - 1\}$.

**Proof.**
1. Orthogonality of row $r \ge 1$ to row $0 = \mathbf{1}_n^\top$ gives $\sum_{j=1}^n U_{r,j} = 0$, so $U (\frac{1}{n}\mathbf{1}_n) = 0$ and $\mathrm{val}_D(U) = -\min_{w \in S^n} \|Uw\|_\infty = 0$.
2. Since $H^\top H = n I_n$ and the deleted row is $\mathbf{1}_n^\top$, we have $U^\top U = n I_n - \mathbf{1}_n \mathbf{1}_n^\top$, and hence $U_t^\top U_t = n I_t - \mathbf{1}_t \mathbf{1}_t^\top$ for any $t$-column submatrix $U_t$. For any $w \in S^t$ (so $\mathbf{1}_t^\top w = 1$),
   $$(n - 1)\|U_t w\|_\infty^2 \ge \|U_t w\|_2^2 = w^\top (n I_t - \mathbf{1}_t \mathbf{1}_t^\top) w = n \|w\|_2^2 - 1 \ge \frac{n}{t} - 1 = \frac{n - t}{t},$$
   where the last step is Cauchy–Schwarz $\|w\|_2^2 \ge (\sum_{j=1}^t w_j)^2 / t = 1/t$. Dividing by $n - 1$ and taking square roots proves (2).
3. Equality holds across both inequalities if and only if (a) Cauchy–Schwarz $\|w\|_2^2 = 1/t$ holds with equality, which holds iff $w = \frac{1}{t}\mathbf{1}_t$, and (b) $(n - 1)\|U_t w\|_\infty^2 = \|U_t w\|_2^2$, which holds iff $|(U_t w)_r|$ is constant across all $r \in \{1, \dots, n - 1\}$. Substituting $w = \frac{1}{t}\mathbf{1}_t$ gives $|(U_t \mathbf{1}_t)_r| = t \sqrt{\frac{n-t}{(n-1)t}} = \sqrt{\frac{t(n-t)}{n-1}}$ for every $r \in \{1, \dots, n - 1\}$. $\square$

### Lemma 2 (Exact Primal–Dual Certification and Symmetry Invariance)
Let $M \in \{-1, +1\}^{m \times t}$.
1. **(Primal upper bound)** If $w \in S^t$ satisfies $\|M w\|_\infty \le \gamma$, then $\min_{w' \in S^t} \|M w'\|_\infty \le \gamma$.
2. **(Dual lower bound via Hölder's inequality)** If $y \in \mathbb{R}^m \setminus \{0\}$ satisfies $\min_{j \in [t]} (y^\top M)_j \ge \gamma \|y\|_1$, then for every $w \in S^t$,
   $$\|M w\|_\infty \ge \frac{y^\top (M w)}{\|y\|_1} = \frac{(y^\top M) w}{\|y\|_1} \ge \gamma \sum_{j=1}^t w_j = \gamma,$$
   and hence $\min_{w \in S^t} \|M w\|_\infty \ge \gamma$.
3. **(Automorphism invariance)** Let $U \in \{-1, +1\}^{(n-1)\times n}$, and let $\pi \in S_n$ be a column permutation such that for every row $u_r$ of $U$, the permuted row $(u_{r, \pi(j)})_{j=1}^n$ equals $\pm u_{\sigma(r)}$ for some bijection $\sigma$ on $[n-1]$. Then for every $T \subseteq [n]$ of size $t$,
   $$\min_{w \in S^t} \|U_{\pi(T)} w\|_\infty = \min_{w \in S^t} \|U_T w\|_\infty.$$

**Proof.** Parts (1) and (2) are immediate from the definition of the minimum and Hölder's inequality $|y^\top z| \le \|y\|_1 \|z\|_\infty$. For part (3), permuting the rows of $U_T$ and flipping row signs preserves $\|\cdot\|_\infty$ identically, and permuting columns merely reindexes $w \in S^t$. $\square$

---

## 3. Theorem 1: Explicit Minimal-Order Refutation of Conjecture 2 at $n = 16$

### 3.1 Exact Values of Sylvester $\hat{H}_{16}$ at $t \in \{4, 6, 10\}$

Index the rows and columns of $H_{16} = H_2^{\otimes 4}$ by $\mathbb{F}_2^4 = \{0, 1\}^4$ (identified with $\{0, 1, \dots, 15\}$ in binary), so $(H_{16})_{r, z} = (-1)^{\langle r, z \rangle}$ and $\hat{H}_{16}$ restricts to $r \in \mathbb{F}_2^4 \setminus \{0\}$.

- **At $t = 4$:** Any $4$ columns $z_1, z_2, z_3, z_4 \in \mathbb{F}_2^4$ have differences $z_2 - z_1, z_3 - z_1, z_4 - z_1$ spanning a subspace of dimension at most $3$ in $\mathbb{F}_2^4$. Hence there exists $r \in \mathbb{F}_2^4 \setminus \{0\}$ orthogonal to all three differences, so $\langle r, z_1 \rangle = \langle r, z_2 \rangle = \langle r, z_3 \rangle = \langle r, z_4 \rangle$. Thus row $r$ of $\hat{H}_{16, \{z_1,z_2,z_3,z_4\}}$ is constant ($\pm \mathbf{1}_4^\top$), giving $\|(\hat{H}_{16})_4 w\|_\infty = 1$ for all $w \in S^4$. Therefore
  $$\mathrm{gap}_4(\hat{H}_{16}) = 1, \qquad \max_{\hat{H}_{16,4}} \mathrm{val}_D(\hat{H}_{16,4}) = -1.$$
- **At $t = 6$ and $t = 10$:** Consider the Maiorana–McFarland bent function $f : \mathbb{F}_2^4 \to \{-1, +1\}$ given by $f(x_1, x_2, y_1, y_2) = (-1)^{x_1 y_1 + x_2 y_2}$, with column subsets
  $$S_{\mathrm{bent}, 6} := \{z \in \mathbb{F}_2^4 : f(z) = -1\} = \{5, 7, 10, 11, 13, 14\} \quad (|S_{\mathrm{bent},6}| = 6),$$
  $$S_{\mathrm{bent}, 10} := \{z \in \mathbb{F}_2^4 : f(z) = +1\} = \{0, 1, 2, 3, 4, 6, 8, 9, 12, 15\} \quad (|S_{\mathrm{bent},10}| = 10).$$
  For every nonzero row $r = (a_1, a_2, b_1, b_2) \in \mathbb{F}_2^4 \setminus \{0\}$, the Walsh–Hadamard coefficient satisfies
  $$\widehat{f}(r) := \sum_{x, y \in \mathbb{F}_2^2} (-1)^{\langle a, x\rangle + \langle b, y\rangle + \langle x, y\rangle} = \sum_{x \in \mathbb{F}_2^2} (-1)^{\langle a, x\rangle} \sum_{y \in \mathbb{F}_2^2} (-1)^{\langle x + b, y\rangle} = 4 (-1)^{\langle a, b\rangle} \in \{-4, +4\}.$$
  Since $\sum_{z \in \mathbb{F}_2^4} (-1)^{\langle r, z\rangle} = 0$ for $r \ne 0$,
  $$\sum_{z \in S_{\mathrm{bent}, 6}} (-1)^{\langle r, z\rangle} = \sum_{z \in \mathbb{F}_2^4} \frac{1 - f(z)}{2}(-1)^{\langle r, z\rangle} = -\frac{\widehat{f}(r)}{2} = -2(-1)^{\langle a, b\rangle} \in \{-2, +2\},$$
  and $\sum_{z \in S_{\mathrm{bent}, 10}} (-1)^{\langle r, z\rangle} = +\frac{\widehat{f}(r)}{2} \in \{-2, +2\}$. Using uniform weights $w = \frac{1}{6}\mathbf{1}_6$ and $w = \frac{1}{10}\mathbf{1}_{10}$ achieves $\|\hat{H}_{16, S_{\mathrm{bent},6}} w\|_\infty = \frac{2}{6} = \frac{1}{3}$ and $\|\hat{H}_{16, S_{\mathrm{bent},10}} w\|_\infty = \frac{2}{10} = \frac{1}{5}$. By Lemma 1, the Parseval lower bounds at $n = 16$ are $\sqrt{\frac{16-6}{15 \cdot 6}} = \frac{1}{3}$ and $\sqrt{\frac{16-10}{15 \cdot 10}} = \frac{1}{5}$. Thus:
  $$\mathrm{gap}_6(\hat{H}_{16}) = \frac{1}{3} \ \ \left(\max_{\hat{H}_{16,6}} \mathrm{val}_D(\hat{H}_{16,6}) = -\frac{1}{3}\right), \qquad \mathrm{gap}_{10}(\hat{H}_{16}) = \frac{1}{5} \ \ \left(\max_{\hat{H}_{16,10}} \mathrm{val}_D(\hat{H}_{16,10}) = -\frac{1}{5}\right).$$

### 3.2 Explicit Counterexample Matrix $U = \hat{H}^{(4)}$

Let $H_8 = H_2^{\otimes 3} \in \{-1, +1\}^{8 \times 8}$ be the Sylvester Hadamard matrix of order $8$ (with rows and columns indexed $0, \dots, 7$ so $(H_8)_{r,c} = (-1)^{\langle r, c\rangle}$). Define the signed column-permuted $8 \times 8$ Hadamard matrix $B \in \{-1, +1\}^{8 \times 8}$ by
$$B_{i, j} := s_j (H_8)_{i, \pi(j)}, \qquad \pi = (2, 4, 1, 6, 0, 3, 5, 7), \qquad s = (+1, -1, -1, +1, -1, +1, -1, -1).$$
Define the $16 \times 16$ block matrix
$$H^{(4)} := \begin{pmatrix} H_8 & H_8 \\ B & -B \end{pmatrix} \in \{-1, +1\}^{16 \times 16},$$
and let $U := \hat{H}^{(4)} \in \{-1, +1\}^{15 \times 16}$ be obtained by removing row $0$ of $H^{(4)}$.

**Basic verification:** Because $H_8 H_8^\top = 8 I_8$ and $B B^\top = 8 I_8$ (permuting and signing columns preserves row orthogonality),
$$H^{(4)} (H^{(4)})^\top = \begin{pmatrix} 2 H_8 H_8^\top & H_8 B^\top - H_8 B^\top \\ B H_8^\top - B H_8^\top & 2 B B^\top \end{pmatrix} = 16 I_{16},$$
so $H^{(4)}$ is a $16 \times 16$ Hadamard matrix. Its row $0$ is $(\mathbf{1}_8^\top, \mathbf{1}_8^\top) = \mathbf{1}_{16}^\top$. By Lemma 1(1), $\mathrm{val}_D(U) = 0$.

### Theorem 1 (Explicit Refutation of Conjecture 2 at $n = 16$)
For the $15 \times 16$ matrix $U = \hat{H}^{(4)}$ defined above, $\mathrm{val}_D(U) = 0$ and:
$$\max_{U_6} \mathrm{val}_D(U_6) = -\frac{3}{7} < -\frac{1}{3} = \max_{\hat{H}_{16,6}} \mathrm{val}_D(\hat{H}_{16,6}),$$
$$\max_{U_{10}} \mathrm{val}_D(U_{10}) = -\frac{1}{4} < -\frac{1}{5} = \max_{\hat{H}_{16,10}} \mathrm{val}_D(\hat{H}_{16,10}).$$
Equivalently, $\mathrm{gap}_6(U) = \frac{3}{7} > \frac{1}{3} = \mathrm{gap}_6(\hat{H}_{16})$ and $\mathrm{gap}_{10}(U) = \frac{1}{4} > \frac{1}{5} = \mathrm{gap}_{10}(\hat{H}_{16})$, refuting Conjecture 2 of Nie et al. (2013) at $n = 16$ (the smallest power of $2$ beyond the cases $n \in \{2, 4, 8\}$ verified in Nie et al., 2013).

**Proof A (Strict Separation via Lemma 1 — Zero LP Required).**
For $t = 6$, Lemma 1(3) shows that a $6$-column submatrix $U_6$ of $U$ satisfies $\min_{w \in S^6} \|U_6 w\|_\infty = \frac{1}{3}$ if and only if $|(U_6 \mathbf{1}_6)_r| = 2$ for every row $r \in \{0, \dots, 14\}$ of $U$. Exhaustive exact integer evaluation over all $\binom{16}{6} = 8008$ column $6$-subsets $T \subset \{0, \dots, 15\}$ (certified in [verify.py](verify.py)) shows that **zero** subsets satisfy $\max_{0 \le r \le 14} |(U_T \mathbf{1}_6)_r| = 2$; in fact every $6$-subset has $\max_r |(U_T \mathbf{1}_6)_r| \ge 4$. Since $S^6$ is compact and there are finitely many subsets $T$, Lemma 1(2)–(3) yields the strict inequality
$$\mathrm{gap}_6(U) = \min_{|T|=6} \min_{w \in S^6} \|U_T w\|_\infty > \frac{1}{3} = \mathrm{gap}_6(\hat{H}_{16}).$$
Identically, for $t = 10$, equality $\|U_{10} w\|_\infty = \frac{1}{5}$ in Lemma 1(3) holds iff $|(U_{10}\mathbf{1}_{10})_r| = 2$ for all $15$ rows. Since every row of $U$ sums to $0$, for every $10$-subset $T$ its complement $T^c$ has size $6$ and $U_T \mathbf{1}_{10} = - U_{T^c} \mathbf{1}_6$. Hence $U$ has **zero** $10$-subsets with $\max_r |(U_T \mathbf{1}_{10})_r| = 2$, yielding $\mathrm{gap}_{10}(U) > \frac{1}{5} = \mathrm{gap}_{10}(\hat{H}_{16})$.

**Proof B (Exact Quantitative Values $\mathrm{gap}_6(U) = 3/7$ and $\mathrm{gap}_{10}(U) = 1/4$ via Automorphism Orbits).**
Let $\mathrm{Aut}(U) \le S_{16}$ be the group of column permutations preserving the set of signed rows $\{\pm u_r : 0 \le r \le 14\}$ of $U$. Direct enumeration of all affine maps $p \in \mathrm{AGL}(3,2)$ ($|\mathrm{AGL}(3,2)| = 1344$) paired with pair-swap vectors $f \in \{0,1\}^8$ (certified in [verify.py](verify.py)) exhibits exactly $|\mathrm{Aut}(U)| = 2688$ symmetries of $U$. By Lemma 2(3), $\min_{w \in S^t} \|U_T w\|_\infty$ is constant on each $\mathrm{Aut}(U)$-orbit.

Under $\mathrm{Aut}(U)$, all $\binom{16}{6} = 8008$ six-column subsets partition into **11 orbits**, whose exact representatives, orbit sizes (summing to $8008$), exact minimax values $\gamma$, integer dual certificates $y \in \mathbb{Z}^{15}$ (with $\min_{j \in T} (y^\top U)_j \ge \gamma \|y\|_1$), and integer primal witnesses $w \in \mathbb{Z}_{\ge 0}^6$ (with $\|U_T w\|_\infty = \gamma \sum_j w_j$) are:

| Orbit Rep $T$ ($t = 6$) | Size | Exact $\gamma$ | Integer Dual $y \in \mathbb{Z}^{15}$ ($\|y\|_1$) | Integer Primal $w \in \mathbb{Z}_{\ge 0}^6$ |
|---|---:|---|---|---|
| $(0,1,2,3,4,5)$ | $448$ | $1$ | $(0,0,0,0,0,0,0,0,0,-1,0,0,0,0,0)$ ($1$) | $(0,0,1,0,0,0)$ |
| $(0,1,2,3,4,7)$ | $1344$ | $1/2$ | $(0,0,0,0,0,0,0,0,0,-1,-1,0,0,-1,1)$ ($4$) | $(1,1,1,0,0,1)$ |
| $(0,1,2,3,4,8)$ | $2688$ | $1/2$ | $(0,0,1,1,0,0,0,-1,0,-1,0,0,0,0,0)$ ($4$) | $(1,1,1,1,2,2)$ |
| $(0,1,2,3,4,10)$ | $448$ | $5/9$ | $(1,0,0,2,0,-1,-1,0,0,-2,-2,0,0,0,0)$ ($9$) | $(1,1,2,1,2,2)$ |
| $(0,1,2,3,4,12)$ | $896$ | **$3/7$** | $(0,0,2,0,0,0,-1,0,0,-2,0,0,1,0,1)$ ($7$) | $(1,1,1,1,1,2)$ |
| $(0,1,2,3,7,11)$ | $448$ | **$3/7$** | $(0,-1,0,2,0,0,0,-1,0,0,-2,0,0,-1,0)$ ($7$) | $(1,1,1,1,2,1)$ |
| $(0,1,2,3,8,9)$ | $336$ | $1$ | $(0,0,0,1,0,0,0,0,0,0,0,0,0,0,0)$ ($1$) | $(0,0,0,0,1,0)$ |
| $(0,1,2,4,8,9)$ | $672$ | $1/2$ | $(1,1,0,1,0,0,-1,0,0,0,0,0,0,0,0)$ ($4$) | $(1,1,2,2,1,1)$ |
| $(0,1,2,4,8,10)$ | $336$ | $1/2$ | $(1,0,0,1,0,0,0,0,-1,-1,0,0,0,0,0)$ ($4$) | $(1,2,1,2,1,1)$ |
| $(0,1,2,7,8,9)$ | $336$ | $1/2$ | $(0,0,0,1,0,1,0,0,1,0,0,0,0,0,1)$ ($4$) | $(0,0,1,1,1,1)$ |
| $(0,1,2,8,9,10)$ | $56$ | $1$ | $(0,0,0,1,0,0,0,0,0,0,0,0,0,0,0)$ ($1$) | $(1,0,0,0,0,0)$ |

All 11 primal and dual inequalities hold by exact integer arithmetic (verified in [verify.py](verify.py)), and the minimum across all 11 orbits is $\frac{3}{7}$. Similarly, all $\binom{16}{10} = 8008$ ten-column subsets partition into **11 orbits** under $\mathrm{Aut}(U)$, whose minimum certified exact primal–dual value is $\frac{1}{4}$ (attained at orbits $(0,1,2,3,4,5,6,8,9,14)$ of size $896$ and $(0,1,2,3,4,5,7,8,9,13)$ of size $448$; all 11 exact primal–dual certificates are checked in [verify.py](verify.py)). Thus $\mathrm{gap}_6(U) = \frac{3}{7}$ and $\mathrm{gap}_{10}(U) = \frac{1}{4}$. $\square$

---

## 4. Theorem 2: No Hadamard Matrix of Order $16$ Universally Maximizes the Gap

One might ask whether Conjecture 2 can be salvaged by replacing the Sylvester Hadamard matrix $H_{16}$ with a *different* $16 \times 16$ Hadamard matrix (such as $H^{(4)}$). Theorem 2 rules out this possibility completely, without invoking Hall's (1961) computer classification of order-$16$ Hadamard matrices.

### Proposition 2.1 (Combinatorial Characterization of Sylvester $H_{16}$ via $t = 4$)
Let $H \in \{-1, +1\}^{16 \times 16}$ be any Hadamard matrix with first row $\mathbf{1}_{16}^\top$, and let $\hat{H} \in \{-1, +1\}^{15 \times 16}$ be $H$ with row $0$ removed. Then $\mathrm{gap}_4(\hat{H}) = 1$ (equivalently, $\max_{\hat{H}_4} \mathrm{val}_D(\hat{H}_4) = -1$) if and only if $H$ is Hadamard-equivalent (via column permutations and row permutations/sign flips fixing row $0$) to the Sylvester Hadamard matrix $H_{16} = H_2^{\otimes 4}$.

**Proof.**
($\Leftarrow$) Already established in Section 3.1: every $4$-column submatrix of $\hat{H}_{16}$ has a constant row, so $\mathrm{gap}_4(\hat{H}_{16}) = 1$.

($\Rightarrow$) Assume $\mathrm{gap}_4(\hat{H}) = 1$. First, observe that a $4$-column $\pm 1$ matrix $M$ satisfies $\min_{w \in S^4} \|M w\|_\infty = 1$ if and only if $M$ has a constant row ($\pm \mathbf{1}_4^\top$): indeed, if no row of $M$ is constant, then every row sum of $M$ lies in $\{-2, 0, +2\}$, so the uniform weight $w = \frac{1}{4}\mathbf{1}_4$ satisfies $\|M w\|_\infty \le \frac{2}{4} = \frac{1}{2} < 1$. Hence every $4$-subset of columns of $\hat{H}$ contains a constant row.

Fix any three distinct columns $c_1, c_2, c_3 \in \{0, \dots, 15\}$ of $H$. By negating rows $r \ge 1$ for which $H_{r, c_1} = -1$ (which preserves Hadamard orthogonality, preserves row $0 = \mathbf{1}_{16}^\top$, and leaves constancy on every $4$-subset invariant), assume without loss of generality that column $c_1$ is all $+1$. Because $c_1, c_2, c_3$ are pairwise orthogonal $\pm 1$ vectors of length $16$:
- The vector $(H_{r, c_2}, H_{r, c_3})$ takes each of the four sign pairs $(+,+), (+,-), (-,+), (-,-)$ on exactly $4$ rows of $H$ (since $\sum_r H_{r, c_2} = \sum_r H_{r, c_3} = \sum_r H_{r, c_2} H_{r, c_3} = 0$).
- Since row $0$ has $(H_{0, c_1}, H_{0, c_2}, H_{0, c_3}) = (+, +, +)$, there are **exact three** rows $r_1, r_2, r_3 \in \{1, \dots, 15\}$ on which columns $c_1, c_2, c_3$ are all equal (all $+1$).

For every fourth column $c_4 \notin \{c_1, c_2, c_3\}$ (there are $13$ such columns), some row $r \in \{1, \dots, 15\}$ is constant on $\{c_1, c_2, c_3, c_4\}$. Any such row must already be constant on $\{c_1, c_2, c_3\}$, so $r \in \{r_1, r_2, r_3\}$ and $H_{r, c_4} = +1$. For each $i \in \{1, 2, 3\}$, define
$$A_i := \{c_4 \in \{0, \dots, 15\} \setminus \{c_1, c_2, c_3\} : H_{r_i, c_4} = +1\}.$$
Because each row $r_i$ is orthogonal to row $0$, it contains exactly $8$ entries equal to $+1$, three of which lie in $\{c_1, c_2, c_3\}$; thus $|A_i| = 5$. For any distinct $i, j \in \{1, 2, 3\}$, let $x_{ij} := |A_i \cap A_j|$. Rows $r_i$ and $r_j$ agree on the $3$ columns $\{c_1, c_2, c_3\}$, on the $x_{ij}$ columns of $A_i \cap A_j$ (both $+1$), and on the $13 - |A_i \cup A_j| = 13 - (10 - x_{ij}) = 3 + x_{ij}$ columns outside $\{c_1, c_2, c_3\} \cup A_i \cup A_j$ (both $-1$). Since rows $r_i$ and $r_j$ are orthogonal, their total number of agreements is $8$:
$$3 + x_{ij} + (3 + x_{ij}) = 8 \implies x_{ij} = 1 \qquad (\forall \, i \ne j).$$
By inclusion–exclusion,
$$|A_1 \cup A_2 \cup A_3| = |A_1| + |A_2| + |A_3| - x_{12} - x_{13} - x_{23} + |A_1 \cap A_2 \cap A_3| = 15 - 3 + |A_1 \cap A_2 \cap A_3| = 12 + |A_1 \cap A_2 \cap A_3|.$$
Since $A_1 \cup A_2 \cup A_3$ must cover all $13$ columns outside $\{c_1, c_2, c_3\}$, we obtain $|A_1 \cap A_2 \cap A_3| = 1$. Let $c_4^*$ be the unique column in $A_1 \cap A_2 \cap A_3$.

Then on the $4$ rows $\{0, r_1, r_2, r_3\}$, all four entries $H_{r, c_1}, H_{r, c_2}, H_{r, c_3}, H_{r, c_4^*}$ equal $+1$, so their sum is $4$. By orthogonality of the four distinct columns $c_1, c_2, c_3, c_4^*$,
$$\sum_{r=0}^{15} \big(H_{r, c_1} + H_{r, c_2} + H_{r, c_3} + H_{r, c_4^*}\big)^2 = \sum_{k=1}^4 \|H_{:, c_k}\|_2^2 = 4 \cdot 16 = 64.$$
The four rows $\{0, r_1, r_2, r_3\}$ already contribute $4 \cdot 4^2 = 64$, forcing $H_{r, c_1} + H_{r, c_2} + H_{r, c_3} + H_{r, c_4^*} = 0$ on all remaining $12$ rows $r \notin \{0, r_1, r_2, r_3\}$. On every such row, two entries are $+1$ and two are $-1$, so their product is $+1$; on $\{0, r_1, r_2, r_3\}$, all four entries are $+1$, so their product is also $+1$. Since negating any row multiplies the product of four entries in that row by $(-1)^4 = +1$, the original matrix $H$ satisfies the entrywise identity
$$H_{:, c_1} \odot H_{:, c_2} \odot H_{:, c_3} = H_{:, c_4^*}.$$
Now normalize column $0$ of $H$ to $\mathbf{1}_{16}$ by multiplying each row $r \ge 1$ by $H_{r, 0}$. Setting $c_1 = 0$ above shows that for every pair of columns $c_2, c_3$ of the normalized matrix $\tilde{H}$, their entrywise product $\tilde{H}_{:, c_2} \odot \tilde{H}_{:, c_3}$ is again a column of $\tilde{H}$. Hence the $16$ columns of $\tilde{H}$ form a $16$-element group $G$ under $\odot$ in which every non-identity element has order $2$, so $G \cong (\mathbb{F}_2^4, +)$. Each row $r \in \{0, \dots, 15\}$ defines a group character $\chi_r : G \to \{-1, +1\}$ via $\chi_r(g) = g_r$, with $\chi_0 = \mathbf{1}$. Since the $16$ rows of $\tilde{H}$ are mutually orthogonal, $\chi_0, \dots, \chi_{15}$ are pairwise distinct and therefore exhaust the entire dual group $\widehat{G} \cong \mathbb{F}_2^4$. Ordering $G$ by any $\mathbb{F}_2$-basis and $\widehat{G}$ by its dual basis shows that $\tilde{H}$ (and thus $H$) is equivalent to $H_{16} = H_2^{\otimes 4}$ via a column permutation and a row permutation/sign-flip fixing row $0$. $\square$

### Theorem 2 (Impossibility of Any Universal Hadamard Maximizer at Order $16$)
There does **not** exist any $16 \times 16$ Hadamard matrix $H$ (regardless of equivalence class or choice of normalized row deleted to form $\hat{H}$) such that $\max_{\hat{H}_t} \mathrm{val}_D(\hat{H}_t) \le \max_{U_t} \mathrm{val}_D(U_t)$ holds simultaneously for all $1 \le t \le 16$ and all $U \in \{-1, +1\}^{15 \times 16}$ with $\mathrm{val}_D(U) = 0$.

**Proof.** Let $H$ be any normalized $16 \times 16$ Hadamard matrix.
- If $H$ is equivalent (preserving row $0$ up to sign) to Sylvester $H_{16}$, then $\max_{\hat{H}_6} \mathrm{val}_D(\hat{H}_6) = -\frac{1}{3} > -\frac{3}{7} = \max_{U_6} \mathrm{val}_D(U_6)$ for $U = \hat{H}^{(4)}$ (Theorem 1), so $H$ fails at $t = 6$ (and at $t = 10$).
- If $H$ is not equivalent to Sylvester $H_{16}$, then by Proposition 2.1, $\mathrm{gap}_4(\hat{H}) < 1$, and indeed the proof of Proposition 2.1 shows that $\hat{H}$ has a $4$-column submatrix with no constant row, giving $\max_{\hat{H}_4} \mathrm{val}_D(\hat{H}_4) \ge -\frac{1}{2} > -1 = \max_{\hat{H}_{16,4}} \mathrm{val}_D(\hat{H}_{16,4})$, so $H$ fails at $t = 4$ against $U = \hat{H}_{16}$. $\square$

---

## 5. Theorem 3: Explicit $O(1/\sqrt{t})$ Upper Bound for Sylvester $\hat{H}_n$ at $t = \Theta(\sqrt{n})$

We now turn to arbitrary powers of two $n = 2^k$ ($k \ge 2$) and prove an explicit, elementary $O(1/\sqrt{t})$ upper bound on $\mathrm{gap}_t(\hat{H}_n)$ at $t = 2^{\lceil k/2 \rceil} \in \{\sqrt{n}, \sqrt{2n}\}$.

### Theorem 3 (Gold-Map Upper Bound on Sylvester $\hat{H}_n$)
Let $k \ge 2$, $n = 2^k$, and $t = 2^{\lceil k/2 \rceil}$.
1. If $k = 2m$ is even ($m \ge 1$, $t = 2^m = \sqrt{n}$), then
   $$\mathrm{gap}_t(\hat{H}_n) \le \begin{cases} \sqrt{\dfrac{2}{t}} & \text{if } m \text{ is odd}, \\[8pt] \dfrac{2}{\sqrt{t}} & \text{if } m \text{ is even}. \end{cases}$$
2. If $k = 2m + 1$ is odd ($m \ge 1$, $t = 2^{m+1} = \sqrt{2n}$), then
   $$\mathrm{gap}_t(\hat{H}_n) \le \begin{cases} \dfrac{2}{\sqrt{t}} & \text{if } m \text{ is odd}, \\[8pt] \dfrac{2\sqrt{2}}{\sqrt{t}} & \text{if } m \text{ is even}. \end{cases}$$
In particular, for every $k \ge 2$, $\mathrm{gap}_t(\hat{H}_n) \le \frac{2\sqrt{2}}{\sqrt{t}}$.

**Proof.**
**Part 1 ($k = 2m$, $m \ge 1$).** Identify $\mathbb{F}_2^{2m}$ with $\mathbb{F}_{2^m} \times \mathbb{F}_{2^m}$ as an $\mathbb{F}_2$-vector space, equipped with the non-degenerate symmetric $\mathbb{F}_2$-bilinear form
$$\langle (a, b), (x, y) \rangle_{\mathrm{Tr}} := \mathrm{Tr}_{\mathbb{F}_{2^m}/\mathbb{F}_2}(a x + b y), \qquad \mathrm{Tr}(z) := \sum_{i=0}^{m-1} z^{2^i} \in \mathbb{F}_2.$$
Because any two non-degenerate $\mathbb{F}_2$-bilinear forms on $\mathbb{F}_2^{2m}$ differ by an invertible $\mathbb{F}_2$-linear map $L$, the $n \times n$ matrix $H$ with entries $H_{(a,b), (x,y)} = (-1)^{\mathrm{Tr}(ax + by)}$ is obtained from the Sylvester Hadamard matrix $H_{2^{2m}}$ by permuting rows (fixing row $(0,0) = \mathbf{1}_n^\top$) and permuting columns. Thus $\mathrm{gap}_t(\hat{H}_n) = \mathrm{gap}_t(\hat{H})$.

Choose the $t = 2^m$ columns indexed by the graph of the cubic Gold map $x \mapsto x^3$:
$$S := \{(x, x^3) : x \in \mathbb{F}_{2^m}\} \subset \mathbb{F}_{2^m} \times \mathbb{F}_{2^m}, \qquad |S| = 2^m = t,$$
and assign uniform weights $w_z = 2^{-m}$ for all $z \in S$. For each nonzero row $r = (a, b) \in \mathbb{F}_{2^m}^2 \setminus \{(0, 0)\}$, consider the character sum
$$W(a, b) := \sum_{x \in \mathbb{F}_{2^m}} (-1)^{\mathrm{Tr}(a x + b x^3)}.$$
- **Case $b = 0$, $a \ne 0$:** Since $\mathrm{Tr}$ is non-degenerate, $x \mapsto \mathrm{Tr}(a x)$ is a nonzero $\mathbb{F}_2$-linear functional on $\mathbb{F}_{2^m}$, hence takes the values $0$ and $1$ equally often; thus $W(a, 0) = 0$.
- **Case $b \ne 0$:** Squaring $W(a, b)$ and substituting $y = x + u$ (in characteristic $2$, $x + y = u$ and $x^3 + y^3 = x^3 + (x+u)^3 = u^3 + u^2 x + u x^2$) gives
  $$W(a, b)^2 = \sum_{u \in \mathbb{F}_{2^m}} (-1)^{\mathrm{Tr}(a u + b u^3)} \sum_{x \in \mathbb{F}_{2^m}} (-1)^{\mathrm{Tr}(b u^2 x + b u x^2)}.$$
  Using the Galois invariance $\mathrm{Tr}(z^2) = \mathrm{Tr}(z)$ on the first term $(b u^2 x)^2 = b^2 u^4 x^2$, we obtain
  $$\mathrm{Tr}(b u^2 x + b u x^2) = \mathrm{Tr}\!\big((b^2 u^4 + b u) x^2\big).$$
  Because Frobenius $x \mapsto x^2$ is a bijection on $\mathbb{F}_{2^m}$, the inner sum over $x$ equals $2^m$ if $b^2 u^4 + b u = 0$ and equals $0$ otherwise. Since $b \ne 0$, the equation $b^2 u^4 + b u = 0$ is equivalent to $u(b u^3 + 1) = 0$. Let $N(b) := |\{u \in \mathbb{F}_{2^m} : u(b u^3 + 1) = 0\}|$:
  - $u = 0$ is always one root.
  - Nonzero roots satisfy $u^3 = b^{-1}$ in the cyclic multiplicative group $\mathbb{F}_{2^m}^\times$ of order $2^m - 1$. The number of cube roots of $b^{-1}$ is at most $\gcd(3, 2^m - 1)$.
  - When $m$ is odd, $2^m \equiv 2 \pmod 3$, so $\gcd(3, 2^m - 1) = 1$ and $N(b) \le 2$.
  - When $m$ is even, $2^m \equiv 1 \pmod 3$, so $\gcd(3, 2^m - 1) = 3$ and $N(b) \le 4$.

  By the triangle inequality,
  $$W(a, b)^2 \le \sum_{\substack{u \in \mathbb{F}_{2^m} \\ u(bu^3+1)=0}} 2^m = N(b) \cdot 2^m \le \begin{cases} 2 \cdot 2^m & \text{if } m \text{ is odd}, \\ 4 \cdot 2^m & \text{if } m \text{ is even}. \end{cases}$$
  Taking square roots and dividing by $t = 2^m$ gives $\|\hat{H}_S w\|_\infty = 2^{-m} \max_{(a,b) \ne (0,0)} |W(a,b)| \le \sqrt{2/t}$ (for odd $m$) and $\le 2/\sqrt{t}$ (for even $m$).

**Part 2 ($k = 2m + 1$, $m \ge 1$).** Write $H_{2^{2m+1}} = H_2 \otimes H_{2^{2m}} = \begin{pmatrix} H_{2^{2m}} & H_{2^{2m}} \\ H_{2^{2m}} & -H_{2^{2m}} \end{pmatrix}$. Let $S_0 \subset \{0, \dots, 2^{2m}-1\}$ be the $2^m$-column Gold subset from Part 1, and form the doubled column subset $S := S_0 \cup (2^{2m} + S_0)$ of cardinality $t = 2^{m+1} = \sqrt{2n}$, with uniform weight $w_j = 2^{-(m+1)}$ on every $j \in S$. Then:
- On every row $r \in \{1, \dots, 2^{2m}-1\}$ (top block, of the form $(h_r, h_r)$), the weighted row sum equals $\frac{1}{2^{m+1}} \cdot 2 (h_r \cdot \mathbf{1}_{S_0}) = \frac{1}{2^m}(h_r \cdot \mathbf{1}_{S_0})$, which by Part 1 has magnitude at most $\sqrt{2/2^m} = 2/\sqrt{t}$ (odd $m$) or $2/\sqrt{2^m} = 2\sqrt{2}/\sqrt{t}$ (even $m$).
- On row $2^{2m}$ (which equals $(\mathbf{1}_{2^{2m}}^\top, -\mathbf{1}_{2^{2m}}^\top)$), the weighted sum is $\frac{1}{2^{m+1}}(2^m - 2^m) = 0$.
- On every row $r \in \{2^{2m}+1, \dots, 2^{2m+1}-1\}$ (bottom block, of the form $(h_{r'}, -h_{r'})$), the weighted sum is $\frac{1}{2^{m+1}}((h_{r'} \cdot \mathbf{1}_{S_0}) - (h_{r'} \cdot \mathbf{1}_{S_0})) = 0$.

Hence $\|\hat{H}_{n, S} w\|_\infty \le 2/\sqrt{t}$ (odd $m$) and $\le 2\sqrt{2}/\sqrt{t}$ (even $m$). $\square$

**Remark (Direct Refutation of Conjecture 1 at $t = \Theta(\sqrt{n})$):** Since $\ln n \le 2^{\lceil k/2 \rceil} \le c n$ for all sufficiently large $n = 2^k$ (for any fixed $c \in (0, 1)$), Theorem 3 immediately refutes Conjecture 1 of Nie et al. (2013) at $t = \Theta(\sqrt{n})$—a regime where $\log(n/t) = \Theta(\log n)$ so Mathiasen et al.'s (2019) SparsiBoost upper bound $O(\sqrt{\log(n/t)/t})$ does not refute Conjecture 1.

---

## 6. Theorem 4: Asymptotic $\Omega(\sqrt{\log n})$-Factor Refutation of Conjecture 2

To show that Conjecture 2 fails not only at $n = 16$ but by an unbounded $\Omega(\sqrt{\log n})$ factor as $n = 2^k \to \infty$, we prove an explicit, self-contained existential lower bound for balanced $(n-1) \times n$ matrices $U$ with $\mathrm{val}_D(U) = 0$.

Let $\mathcal{B}_n := \{u \in \{-1, +1\}^n : \sum_{j=1}^n u_j = 0\}$ denote the set of balanced $\pm 1$ vectors of even length $n$ ($|\mathcal{B}_n| = \binom{n}{n/2}$). Any matrix $U \in \{-1, +1\}^{(n-1)\times n}$ whose rows belong to $\mathcal{B}_n$ automatically satisfies $U(\frac{1}{n}\mathbf{1}_n) = 0$ and hence $\mathrm{val}_D(U) = 0$.

### Lemma 4.1 (Pointwise Density Dominance of Balanced Marginals over I.I.D. Rademacher)
Let $n \ge 64$ be an even integer and let $2 \le t \le \sqrt{2n}$ be an even integer. Fix any $T \subseteq [n]$ with $|T| = t$, and let $u \sim \mathrm{Unif}(\mathcal{B}_n)$ and $\xi \sim \mathrm{Unif}(\{-1, +1\}^t)$. Then for every $\sigma \in \{-1, +1\}^T$,
$$\Pr[u|_T = \sigma] \ge e^{-2} \Pr[\xi = \sigma] > \frac{1}{8} \Pr[\xi = \sigma].$$

**Proof.** Let $r := |\{j \in T : \sigma_j = +1\}| \in \{0, \dots, t\}$ and $d := |r - t/2| \le t/2$. Write $n = 2N$, $t = 2s$, and $M := (n - t)/2 = N - s$. Then
$$\frac{\Pr[u|_T = \sigma]}{\Pr[\xi = \sigma]} = \frac{2^t \binom{n-t}{n/2 - r}}{\binom{n}{n/2}} = \underbrace{\frac{2^{2s} \binom{2N - 2s}{N - s}}{\binom{2N}{N}}}_{R_0} \cdot \underbrace{\frac{\binom{2M}{M - d}}{\binom{2M}{M}}}_{R_1(d)}.$$
First, telescoping $R_0$ gives
$$R_0 = \prod_{j=0}^{s-1} \frac{4 \binom{2(N-j)-2}{N-j-1}}{\binom{2(N-j)}{N-j}} = \prod_{j=0}^{s-1} \frac{2(N-j)}{2(N-j)-1} > 1.$$
Second,
$$R_1(d) = \prod_{j=0}^{d-1} \frac{M - j}{M + j + 1} = \prod_{j=0}^{d-1} \left(1 - \frac{2j + 1}{M + j + 1}\right) \ge \prod_{j=0}^{d-1} \left(1 - \frac{2j + 1}{M}\right).$$
Since $n \ge 64$ implies $5\sqrt{2n} \le n$ (as $50n \le n^2$ for $n \ge 50$), we have $5t \le n$, hence $2t \le \frac{n-t}{2} = M$, so for every $0 \le j \le d - 1 \le t/2 - 1$:
$$x_j := \frac{2j + 1}{M} < \frac{t}{M} \le \frac{1}{2}.$$
Using the elementary inequality $-\ln(1 - x) = \sum_{m=1}^\infty \frac{x^m}{m} \le x + \frac{x^2}{2}\sum_{m=0}^\infty \left(\frac{1}{2}\right)^m = x + x^2$ valid for all $x \in [0, 1/2]$, together with $\sum_{j=0}^{d-1} (2j+1) = d^2$ and $\sum_{j=0}^{d-1} (2j+1)^2 \le (2d-1)d^2 < t d^2$:
$$-\ln R_1(d) \le \sum_{j=0}^{d-1} \left(\frac{2j+1}{M} + \frac{(2j+1)^2}{M^2}\right) \le \frac{d^2}{M} + \frac{t d^2}{M^2} \le \frac{3}{2}\frac{d^2}{M}.$$
Since $d \le t/2$ and $t^2 \le 2n$, we have $\frac{3}{2}\frac{d^2}{M} \le \frac{3}{4}\frac{t^2}{n - t} \le \frac{3}{2}\frac{n}{n - \sqrt{2n}}$. For all $n \ge 64$, $4\sqrt{2n} \le n$ (as $32n \le n^2$), so $\frac{n}{n - \sqrt{2n}} \le \frac{4}{3}$, giving $-\ln R_1(d) \le \frac{3}{2} \cdot \frac{4}{3} = 2$. Thus $R_0 R_1(d) > e^{-2} > \frac{1}{8}$ (as $e < 2.8 < \sqrt{8}$). $\square$

### Lemma 4.2 (Elementary Rademacher Lower Tail Bound)
Let $t \ge 1$, $w \in S^t$, $\xi \sim \mathrm{Unif}(\{-1, +1\}^t)$, and $Z := \sum_{j=1}^t w_j \xi_j$. For every $\varepsilon \in (0, 1/2]$, setting $L := \varepsilon^2 t$,
$$\Pr[|Z| \ge \varepsilon] \ge \frac{1}{8} \exp(-288 L).$$

**Proof.** Without loss of generality sort $w_1 \ge w_2 \ge \dots \ge w_t \ge 0$.

- **Case 1: $\|w\|_2 \ge 2\varepsilon$.** We have $\mathbb{E}[Z^2] = \|w\|_2^2$ and $\mathbb{E}[Z^4] = \sum_j w_j^4 + 6\sum_{i < j} w_i^2 w_j^2 = 3\|w\|_2^4 - 2\|w\|_4^4 \le 3\|w\|_2^4$. By the Paley–Zygmund inequality with $\theta = \varepsilon^2 / \|w\|_2^2 \le 1/4$,
  $$\Pr[|Z| \ge \varepsilon] = \Pr[Z^2 \ge \theta \mathbb{E}[Z^2]] \ge \frac{(1 - \theta)^2 \mathbb{E}[Z^2]^2}{\mathbb{E}[Z^4]} \ge \frac{(3/4)^2}{3} = \frac{3}{16} > \frac{1}{8} e^{-288 L}.$$

- **Case 2: $\|w\|_2 < 2\varepsilon$.** Let $s := \lceil 64 L \rceil \ge 1$ and $s' := \min(s, t)$.
  - **Subcase 2a: $\sum_{j=1}^{s'} w_j \ge \varepsilon$.** Define the independent events $A := \{\xi_1 = \dots = \xi_{s'} = +1\}$ and $B := \{\sum_{j=s'+1}^t w_j \xi_j \ge 0\}$ (with the empty sum equal to $0$ if $s' = t$). By symmetry, $\Pr[B] \ge 1/2$, and $\Pr[A] = 2^{-s'} \ge 2^{-s} = 2^{-\lceil 64 L \rceil} \ge \frac{1}{2} 2^{-64 L}$. On $A \cap B$, $Z \ge \varepsilon$, so
    $$\Pr[|Z| \ge \varepsilon] \ge \Pr[A]\Pr[B] \ge \frac{1}{4} e^{-(64 \ln 2) L} > \frac{1}{8} e^{-288 L},$$
    since $64 \ln 2 < 45 < 288$.
  - **Subcase 2b: $\sum_{j=1}^{s'} w_j < \varepsilon$.** Since $\varepsilon \le 1/2 < 1 = \sum_{j=1}^t w_j$, we must have $s' = s < t$. Split $Z = X + Y$ into independent head $X := \sum_{j=1}^s w_j \xi_j$ and tail $Y := \sum_{j=s+1}^t w_j \xi_j$.
    1. By monotonicity, $w_j \le w_s \le \frac{1}{s}\sum_{i=1}^s w_i < \frac{\varepsilon}{s}$ for all $j > s$.
    2. Since $\varepsilon \le 1/2$, $\sum_{j=s+1}^t w_j = 1 - \sum_{j=1}^s w_j > 1/2$, so by Cauchy–Schwarz,
       $$\sigma_{\mathrm{tail}}^2 := \sum_{j=s+1}^t w_j^2 \ge \frac{(\sum_{j=s+1}^t w_j)^2}{t - s} > \frac{1}{4t},$$
       and also $\sigma_{\mathrm{tail}} \le \|w\|_2 < 2\varepsilon$.
    3. Set $\lambda := \frac{8\varepsilon}{\sigma_{\mathrm{tail}}^2} > 0$. For every $j > s$,
       $$0 \le \lambda w_j < \frac{8\varepsilon}{\sigma_{\mathrm{tail}}^2} \cdot \frac{\varepsilon}{s} < \frac{32 \varepsilon^2 t}{s} = \frac{32 L}{\lceil 64 L \rceil} \le \frac{1}{2}.$$
    4. For all $x \in [0, 1/2]$: $\tanh''(x) = -2\tanh(x)\mathrm{sech}^2(x) \le 0$ so $\tanh$ is concave on $[0, 1/2]$, and since $e > 5/2$ implies $\tanh(1/2) = \frac{e - 1}{e + 1} > \frac{3}{7} > \frac{3}{8} = \frac{3}{4} \cdot \frac{1}{2}$, we have $\frac{3}{4} x \le \tanh(x) \le x$ (as $\tanh'(x) = \mathrm{sech}^2(x) \le 1$). Integrating $\frac{d}{dx}\ln\cosh(x) = \tanh(x) \ge \frac{3}{4} x$ from $0$ to $x$ yields $\ln\cosh(x) \ge \frac{3}{8} x^2$ on $[0, 1/2]$.
    5. Define the exponentially tilted distribution $\mathbb{Q}$ on $\{-1, +1\}^{t-s}$ by $\mathbb{Q}(\xi_{s+1:t}) := \frac{e^{\lambda Y}}{\mathbb{E}[e^{\lambda Y}]} 2^{-(t-s)}$. Under $\mathbb{Q}$, the $\xi_j$ ($j > s$) are independent with $\mathbb{E}_{\mathbb{Q}}[\xi_j] = \tanh(\lambda w_j)$ and $\mathrm{Var}_{\mathbb{Q}}(\xi_j) = \mathrm{sech}^2(\lambda w_j) \le 1$. Therefore:
       - $\mu_{\mathbb{Q}} := \mathbb{E}_{\mathbb{Q}}[Y] = \sum_{j>s} w_j \tanh(\lambda w_j) \in \big[\frac{3}{4}\lambda \sigma_{\mathrm{tail}}^2, \lambda \sigma_{\mathrm{tail}}^2\big] = [6\varepsilon, 8\varepsilon]$,
       - $\mathrm{Var}_{\mathbb{Q}}(Y) = \sum_{j>s} w_j^2 \mathrm{sech}^2(\lambda w_j) \le \sigma_{\mathrm{tail}}^2 < 4\varepsilon^2$,
       - $\mathbb{E}[e^{\lambda Y}] = \prod_{j>s} \cosh(\lambda w_j) \ge \exp\!\big(\frac{3}{8}\lambda^2 \sigma_{\mathrm{tail}}^2\big)$.
       By Chebyshev's inequality, $\mathbb{Q}(|Y - \mu_{\mathbb{Q}}| \ge 4\varepsilon) \le \frac{\mathrm{Var}_{\mathbb{Q}}(Y)}{16\varepsilon^2} < \frac{1}{4}$. On the event $E := \{|Y - \mu_{\mathbb{Q}}| < 4\varepsilon\}$ we have $\mathbb{Q}(E) \ge \frac{3}{4}$ and $Y \in (2\varepsilon, 12\varepsilon) \subset [\varepsilon, 12\varepsilon]$.
    6. Changing measure back to $\mathbb{P}$ gives
       $$\Pr[Y \ge \varepsilon] \ge \Pr[E] = \mathbb{E}_{\mathbb{Q}}\!\big[\mathbf{1}_E e^{-\lambda Y} \mathbb{E}[e^{\lambda Y}]\big] \ge \frac{3}{4} \exp\!\left(-12 \lambda \varepsilon + \frac{3}{8} \lambda^2 \sigma_{\mathrm{tail}}^2\right).$$
       Substituting $\lambda = \frac{8\varepsilon}{\sigma_{\mathrm{tail}}^2}$ yields $-12\lambda \varepsilon + \frac{3}{8}\lambda^2 \sigma_{\mathrm{tail}}^2 = (-96 + 24)\frac{\varepsilon^2}{\sigma_{\mathrm{tail}}^2} = -72\frac{\varepsilon^2}{\sigma_{\mathrm{tail}}^2} > -288\varepsilon^2 t = -288 L$. Finally, since $X$ is independent of $Y$ and symmetric ($\Pr[X \ge 0] \ge 1/2$),
       $$\Pr[|Z| \ge \varepsilon] \ge \Pr[X \ge 0]\Pr[Y \ge \varepsilon] \ge \frac{3}{8} e^{-288 L} > \frac{1}{8} e^{-288 L}. \qquad \square$$

### Lemma 4.3 (Exact $\ell_1$-Net on $S^t$)
For any integer $t \ge 1$ and integer $M \ge 1$, the discrete simplex grid
$$\mathcal{N}_{t, M} := \left\{\tilde{w} \in \left\{0, \frac{1}{M}, \frac{2}{M}, \dots, 1\right\}^t : \sum_{j=1}^t \tilde{w}_j = 1\right\}$$
satisfies $|\mathcal{N}_{t, M}| = \binom{M + t - 1}{t - 1} \le (M + t)^t$, and for every $w \in S^t$ there exists $\tilde{w} \in \mathcal{N}_{t, M}$ with $\|w - \tilde{w}\|_1 < \frac{t}{M}$.

**Proof.** Given $w \in S^t$, set $k_j := \lfloor M w_j \rfloor$ and $r := M - \sum_{j=1}^t k_j$. Since $M w_j - 1 < k_j \le M w_j$, we have $0 \le r < t$. Form $\tilde{k}_j$ by adding $1$ to $k_j$ for the $r$ indices with largest fractional parts $M w_j - k_j$; then $\sum_{j=1}^t \tilde{k}_j = M$ and $|\tilde{k}_j - M w_j| < 1$ for every $j$. Setting $\tilde{w}_j := \tilde{k}_j / M \in \mathcal{N}_{t,M}$ gives $\|w - \tilde{w}\|_1 = \frac{1}{M}\sum_{j=1}^t |M w_j - \tilde{k}_j| < \frac{t}{M}$. The cardinality $\binom{M+t-1}{t-1}$ is stars-and-bars and clearly $\le (M+t)^t$. $\square$

### Theorem 4 (Asymptotic $\Omega(\sqrt{\log n})$-Factor Refutation of Conjecture 2)
Let $n = 2^k$ and $t = 2^{\lceil k/2 \rceil} \in \{\sqrt{n}, \sqrt{2n}\}$.
1. For every integer $k \ge 45$, there exists a balanced matrix $U \in \{-1, +1\}^{(n-1)\times n}$ with $\mathrm{val}_D(U) = 0$ satisfying
   $$\mathrm{gap}_t(U) \ge \frac{1}{80} \sqrt{\frac{\ln n}{t}}.$$
2. Consequently, for every integer $k \ge 74000$, there exists $U \in \{-1, +1\}^{(n-1)\times n}$ with $\mathrm{val}_D(U) = 0$ such that
   $$\frac{\mathrm{gap}_t(U)}{\mathrm{gap}_t(\hat{H}_n)} \ge \frac{1}{160\sqrt{2}} \sqrt{\ln n} > 1,$$
   and hence $\max_{U_t} \mathrm{val}_D(U_t) < \max_{\hat{H}_{n,t}} \mathrm{val}_D(\hat{H}_{n,t})$ by an unbounded $\Omega(\sqrt{\log n})$ factor as $n = 2^k \to \infty$.

**Proof.**
Set $\varepsilon := \frac{1}{40}\sqrt{\frac{\ln n}{t}}$ and $M := \lceil 2t / \varepsilon \rceil$. Since $k \ge 45$ ($n = 2^k \ge 2^{45} > 64$), we have $\ln n \ge 45 \ln 2 > 4$ and $\frac{\ln n}{\sqrt{n}} < 1$, so $0 < \varepsilon < \frac{1}{40} < \frac{1}{2}$ and $t \le \sqrt{2n}$ is even.

Draw $U \in \{-1, +1\}^{(n-1)\times n}$ with $n - 1$ i.i.d. rows from $\mathrm{Unif}(\mathcal{B}_n)$; deterministically $\mathrm{val}_D(U) = 0$. Fix any $T \subseteq [n]$ of size $t$ and any $\tilde{w} \in \mathcal{N}_{t, M}$. Here $L := \varepsilon^2 t = \frac{1}{1600}\ln n$, so $288 L = \frac{288}{1600}\ln n = \frac{9}{50}\ln n$. By Lemmas 4.1 and 4.2, a single balanced row $u \sim \mathrm{Unif}(\mathcal{B}_n)$ satisfies
$$\Pr\big[|\langle u|_T, \tilde{w}\rangle| \ge \varepsilon\big] \ge \frac{1}{8} \cdot \frac{1}{8} \exp\!\left(-\frac{9}{50}\ln n\right) = \frac{1}{64} n^{-9/50}.$$
By independence of the $n - 1$ rows and $1 - x \le e^{-x}$,
$$\Pr\big[\|U_T \tilde{w}\|_\infty < \varepsilon\big] \le \left(1 - \frac{1}{64} n^{-9/50}\right)^{n-1} \le \exp\!\left(-\frac{n-1}{64 n} n^{41/50}\right) \le \exp\!\left(-\frac{63}{4096} n^{41/50}\right),$$
using $\frac{n-1}{n} \ge \frac{63}{64}$ for $n \ge 64$.

Next, bound the union size $\binom{n}{t}|\mathcal{N}_{t,M}|$. Since $M = \lceil 2t/\varepsilon \rceil \le \frac{2t}{\varepsilon} + 1$ and $t \le \frac{t}{\varepsilon}$ (as $\varepsilon < 1/2$), we have $M + t \le \frac{4t}{\varepsilon}$. Because $\ln n > 4$, $\varepsilon > \frac{1}{20\sqrt{t}}$, so
$$\frac{4 n t}{\varepsilon} < 80 n t^{3/2} \le 80 n (2n)^{3/4} = 80 \cdot 2^{3/4} n^{7/4} < 135 n^{7/4} < n^3,$$
where $80 \cdot 2^{3/4} < 135$ (equivalently $80^4 \cdot 8 = 327{,}680{,}000 < 332{,}150{,}625 = 135^4$) and $135 < 64^{5/4} \le n^{5/4}$ (equivalently $135^4 < 64^5 = 1{,}073{,}741{,}824$). Using $\binom{n}{t} \le n^t$ and Lemma 4.3,
$$\binom{n}{t} |\mathcal{N}_{t, M}| \le \left(\frac{4 n t}{\varepsilon}\right)^t < n^{3t} = \exp(3 t \ln n) \le \exp\!\left(3\sqrt{2}\, n^{1/2} \ln n\right) < \exp\!\left(\frac{9}{2} n^{1/2} \ln n\right),$$
since $3\sqrt{2} < \frac{9}{2}$ ($18 < \frac{81}{4}$).

By the union bound, the probability that some $T$ of size $t$ and $\tilde{w} \in \mathcal{N}_{t,M}$ satisfy $\|U_T \tilde{w}\|_\infty < \varepsilon$ is strictly less than $1$ whenever
$$\frac{9}{2} n^{1/2} \ln n < \frac{63}{4096} n^{41/50} \iff \frac{2048}{7} k \ln 2 < 2^{8k/25}.$$
Let $g(k) := 2^{8k/25} - \frac{2048}{7} k \ln 2$. At $k = 45$, $2^{8 \cdot 45 / 25} = 2^{72/5} > 2^{14} = 16384$, while $\frac{2048}{7} \cdot 45 \ln 2 < \frac{2048}{7} \cdot 45 \cdot \frac{7}{10} = 9216 < 16384$, so $g(45) > 0$. Moreover, for all $k \ge 45$,
$$g'(k) = \left(\frac{8}{25} 2^{8k/25} - \frac{2048}{7}\right) \ln 2 \ge \left(\frac{8}{25} \cdot 16384 - \frac{2048}{7}\right)\ln 2 > 0,$$
so $g(k) > 0$ for all $k \ge 45$. Thus there exists $U \in \{-1, +1\}^{(n-1)\times n}$ with $\mathrm{val}_D(U) = 0$ such that $\|U_T \tilde{w}\|_\infty \ge \varepsilon$ for all $|T| = t$ and all $\tilde{w} \in \mathcal{N}_{t, M}$.

For any $w \in S^t$, Lemma 4.3 yields $\tilde{w} \in \mathcal{N}_{t, M}$ with $\|w - \tilde{w}\|_1 < \frac{t}{M} \le \frac{\varepsilon}{2}$, whence
$$\|U_T w\|_\infty \ge \|U_T \tilde{w}\|_\infty - \|U_T(w - \tilde{w})\|_\infty \ge \|U_T \tilde{w}\|_\infty - \|w - \tilde{w}\|_1 > \varepsilon - \frac{\varepsilon}{2} = \frac{\varepsilon}{2} = \frac{1}{80}\sqrt{\frac{\ln n}{t}}.$$
This proves Part 1. Combining Part 1 with Theorem 3 ($\mathrm{gap}_t(\hat{H}_n) \le \frac{2\sqrt{2}}{\sqrt{t}}$) gives
$$\frac{\mathrm{gap}_t(U)}{\mathrm{gap}_t(\hat{H}_n)} \ge \frac{\frac{1}{80}\sqrt{(\ln n)/t}}{2\sqrt{2}/\sqrt{t}} = \frac{1}{160\sqrt{2}}\sqrt{\ln n}.$$
For $k \ge 74000$, using $\ln 2 > \frac{6931}{10000}$, we have $\ln n = k \ln 2 > 51289.4 > 51200 = (160\sqrt{2})^2$, so $\frac{1}{160\sqrt{2}}\sqrt{\ln n} > 1$, proving Part 2. $\square$

---

## 7. Scope of Verification

The accompanying strictly zero-float verifier [verify.py](verify.py) (exact `int` and `fractions.Fraction` arithmetic only, enforced by an AST self-audit) independently checks the following finite certificates, algebraic constructions, and exact rational inequalities:

| Component | Exact Check Performed in `verify.py` |
|---|---|
| **Baseline sanity ($n = 2, 4, 8$)** | Constructs Sylvester $\hat{H}_2, \hat{H}_4, \hat{H}_8$; verifies $\mathrm{val}_D(\hat{H}_n) = 0$ and exact $\mathrm{gap}_t$ values at boundary/small cases ($t = 1, 2, n-1, n$, plus $n=4, t=3$ giving $1/3$ and $n=8, t=4$ giving $1/2$). |
| **Theorem 1 (Sylvester $\hat{H}_{16}$)** | Verifies orthogonality $H_{16} H_{16}^\top = 16 I_{16}$, constant row on all $\binom{16}{4} = 1820$ four-subsets ($\mathrm{gap}_4 = 1$), exact Maiorana–McFarland bent-6 and bent-10 witnesses achieving $\mathrm{gap}_6 = 1/3$ and $\mathrm{gap}_{10} = 1/5$ matching Lemma 1's Parseval lower bounds. |
| **Theorem 1 (Counterexample $U = \hat{H}^{(4)}$)** | Constructs $H^{(4)}$ explicitly, verifies $H^{(4)}(H^{(4)})^\top = 16 I_{16}$, row $0 = \mathbf{1}_{16}^\top$, and $\mathrm{val}_D(U) = 0$. Independently checks (A) zero bent-6 and zero bent-10 subsets over all $\binom{16}{6} = \binom{16}{10} = 8008$ subsets (strict Parseval separation), and (B) verifies all $2688$ elements of $\mathrm{Aut}(U)$, verifies full orbit coverage ($1820$ for $t=4$, $8008$ for $t=6$, $8008$ for $t=10$), and verifies exact primal and dual integer certificates on every single orbit (certifying $\mathrm{gap}_4(U) = 1/2$, $\mathrm{gap}_6(U) = 3/7 > 1/3$, $\mathrm{gap}_{10}(U) = 1/4 > 1/5$). |
| **Theorem 2 (Order-16 Hadamard trade-off)** | Verifies on explicit representatives of four distinct order-16 Hadamard equivalence classes (row-quadruple invariants $140, 76, 44, 28$) that every non-Sylvester representative has a $4$-subset with no constant row ($\mathrm{gap}_4 \le 1/2 < 1$), illustrating Proposition 2.1's general algebraic proof. |
| **Theorem 3 (Gold-map construction)** | Constructs $\mathbb{F}_{2^m}$ explicitly via primitive polynomials for $m \in \{2, 3, 4, 5\}$ ($n \in \{16, 64, 256, 1024\}$) and the doubled odd-$k$ construction for $k \in \{3, 5, 7, 9\}$ ($n \in \{8, 32, 128, 512\}$); computes exact integer Walsh sums over all $n - 1$ nonzero rows and verifies exact match with Theorem 3's bounds. |
| **Theorem 4 (Exact rational inequalities & adversarial tests)** | Certifies Lemma 4.1's exact balanced-to-Rademacher ratio $> 1/8$ for $n = 64, 128$ across all $0 \le d \le t/2$; certifies exact rational Taylor brackets for $e$ and $\ln 2$ in the logically required direction for every constant inequality in Lemmas 4.1–4.3 and Theorem 4 (including $k \ge 45$ union bound and $k \ge 74000$ ratio $> 1$); tests Lemma 4.2's exact Rademacher tail bound on concrete boundary/adversarial weight vectors $w \in S^t$ across Cases 1, 2a, and 2b. |
| **Hygiene & zero-float enforcement** | AST self-audit rejecting all float literals, `float()`, and float libraries (`math`, `numpy`, `scipy`, `torch`, `mpmath`, `cmath`, `decimal`); host-path scan across `proof.md`, `verify.py`, and `prior-art.json`; JSON validity check of `prior-art.json`. |

Note that `verify.py` does *not* formally mechanize the general-order asymptotic probability argument of Theorem 4 or the general-matrix classification step of Proposition 2.1 in a proof assistant; those are proved mathematically in Sections 4 and 6 above, while `verify.py` verifies all finite certificates, concrete instances, and exact rational inequalities on which they rest.
