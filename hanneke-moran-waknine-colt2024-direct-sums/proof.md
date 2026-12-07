# Direct Sums in Learning Theory: Exact Multiplicativity of Minimal List Size, Sharp Daniely–Shwartz Bounds, and Super-Linear Graph-Dimension & Uniform-Convergence Scaling

## 1. Official Source Citation & Verbatim Problem Statements

- **Title:** *Open problem: Direct Sums in Learning Theory*
- **Authors:** Steve Hanneke, Shay Moran, and Tom Waknine *(indexed on PMLR as "Steve Hanneke, Shay Moran, Waknine Tom")*
- **Venue:** *Proceedings of Thirty Seventh Conference on Learning Theory (COLT 2024)*, Proceedings of Machine Learning Research (PMLR), Vol. 247, pp. 5325–5329, 2024 (PDF internal pages 1–5).
- **Landing URL:** `https://proceedings.mlr.press/v247/hanneke24c.html`
- **PDF URL:** `https://proceedings.mlr.press/v247/hanneke24c/hanneke24c.pdf`
- **Companion Full Paper:** S. Hanneke, S. Moran, and T. Waknine, *List Sample Compression and Uniform Convergence*, COLT 2024, PMLR Vol. 247, pp. 2308–2359 (`https://proceedings.mlr.press/v247/hanneke24a.html`; arXiv:2403.10889v3, revised 21 March 2026).

### Verbatim Target Questions (Hanneke, Moran & Waknine, COLT 2024, pp. 3–4 of PDF)

> **Open Question 2** How does $\varepsilon_{\mathrm{UC}}(n\mid \mathcal{C}^r)$ scale as a function of $\varepsilon_{\mathrm{UC}}(n\mid \mathcal{C})$ and $r$?

> **Open Question 4** Let $\mathcal{C}_1, \mathcal{C}_2$ be concept classes and assume $k_1$ and $k_2$ are the minimal integers such that $\mathcal{C}_1$ is $k_1$-list PAC learnable and $\mathcal{C}_2$ is $k_2$-list PAC learnable. What is the minimal integer $k$ such that $\mathcal{C}_1 \otimes \mathcal{C}_2$ is $k$-list PAC learnable? How does it scale as a function of $k_1$ and $k_2$.

> **Open Question 6** Let $\mathcal{F}, \mathcal{G}$ be concept classes, and let $\mathrm{dim}(\cdot)$ be either the Graph dimension, the Natarajan dimension, the Littlestone dimension, or the Daniely-Shwartz dimension. How does $\mathrm{dim}(\mathcal{F} \otimes \mathcal{G})$ scale in terms of $\mathrm{dim}(\mathcal{F})$ and $\mathrm{dim}(\mathcal{G})$?

In Section 3.2 (p. 4 of PDF), Hanneke, Moran, and Waknine state:

> **Proposition 3** Let $\mathcal{F}, \mathcal{G}$ be partial function classes, and let $k, k' \ge 1$. Denote $\mathrm{DS}_k(\mathcal{C})$ the $k$-Daniely-Shwartz (DS) dimension of a concept class $\mathcal{C}$. Then,
> 1. $\mathrm{DS}_{k \cdot k'}(\mathcal{F} \otimes \mathcal{G}) \ge \min(\mathrm{DS}_k(\mathcal{F}), \mathrm{DS}_{k'}(\mathcal{G}))$.
> 2. $\mathrm{DS}_{\min(k, k')}(\mathcal{F} \otimes \mathcal{G}) \ge \mathrm{DS}_k(\mathcal{F}) + \mathrm{DS}_{k'}(\mathcal{G}) - 1$.

From Proposition 3(1) they derive Eq. (1):
$$(K(\mathcal{F}) - 1)(K(\mathcal{G}) - 1) \le K(\mathcal{F} \otimes \mathcal{G}) \le K(\mathcal{F}) \cdot K(\mathcal{G}),$$
leaving the tight value of $K(\mathcal{C}_1 \otimes \mathcal{C}_2)$ as Open Question 4, and from Proposition 3(2) they deduce $\mathrm{DS}_1(\mathcal{C}^r) \ge r \cdot \mathrm{DS}_1(\mathcal{C})$ (and $\mathrm{DS}_1(\mathcal{C}^r) \ge r \cdot \mathrm{DS}_1(\mathcal{C}) - r$).

---

## 2. Executive Summary of Main Results

We resolve Open Question 4 completely and establish sharp, matching answers for Open Question 2 and Open Question 6 (for the Daniely–Shwartz, Natarajan, and Graph dimensions), while also identifying and repairing a concrete defect in Proposition 3(2):

1. **Complete Exact Resolution of Open Question 4 (Theorems 1–2):**
   - By counting all single-coordinate as well as simultaneous neighbors in a product pseudo-cube, we upgrade Proposition 3(1) from rank $k k'$ to the strictly optimal rank $(k+1)(k'+1) - 1 = k k' + k + k'$:
     $$\mathrm{DS}_{(k+1)(k'+1) - 1}(\mathcal{F} \otimes \mathcal{G}) \ge \min\big(\mathrm{DS}_k(\mathcal{F}),\, \mathrm{DS}_{k'}(\mathcal{G})\big),$$
     and prove this rank is unimprovable (rank $(k+1)(k'+1)$ collapses the LHS to $0$ even when both factors have infinite $\mathrm{DS}_k$ and $\mathrm{DS}_{k'}$).
   - Combining this with Charikar & Pabbaraju's (STOC 2023) characterization ($\mathcal{C}$ is $k$-list PAC learnable $\iff \mathrm{DS}_k(\mathcal{C}) < \infty$) proves **exact multiplicativity** for all non-empty concept classes over non-empty domains:
     $$K(\mathcal{C}_1 \otimes \mathcal{C}_2) = K(\mathcal{C}_1) \cdot K(\mathcal{C}_2) \in \mathbb{N} \cup \{\infty\}, \qquad K\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) = \prod_{j=1}^r K(\mathcal{C}_j).$$

2. **Refutation & Exact Repair of Proposition 3(2), plus Full Natarajan Spectrum (Theorem 3):**
   - **Proposition 3(2) is false** for every $n, m \ge 2$ and $k, k' \ge 1$. In HMW24's proof (arXiv:2403.10889v3, Proposition 40(2)), the corner point $(u_1, v_1)$ of $T = \{(u_1, v_1)\} \cup \{(u_i, v_1)\}_{i=2}^n \cup \{(u_1, v_j)\}_{j=2}^m$ has **zero** neighbors because $(u_1, v_2)$ pins $f(u_1)$ and $(u_2, v_1)$ pins $g(v_1)$.
   - For the explicit product $\bigotimes_{j=1}^r [k_j + 1]^{[d_j]}$ ($r \ge 2$, $d_j \ge 1$, $k_j \ge 1$), we compute the **exact** value of all three dimensions:
     $$d_N\left(\bigotimes_{j=1}^r [k_j+1]^{[d_j]}\right) = \mathrm{DS}_1\left(\bigotimes_{j=1}^r [k_j+1]^{[d_j]}\right) = \mathrm{DS}_{\min_j k_j}\left(\bigotimes_{j=1}^r [k_j+1]^{[d_j]}\right) = \max\left(\max_{1 \le j \le r} d_j,\; \sum_{j=1}^r (d_j - 1)\right).$$
     For $r = 2, n = m = 2, k = k' = 1$, this gives $\mathrm{DS}_1(\{0,1\}^{[2]} \otimes \{0,1\}^{[2]}) = 2 < 2 + 2 - 1 = 3$, refuting Proposition 3(2); for $r \ge 2$, $\mathrm{DS}_1((\{0,1\}^{[2]})^r) = r < 2r$, also correcting HMW24's claim $\mathrm{DS}_1(\mathcal{C}^r) \ge r\,\mathrm{DS}_1(\mathcal{C})$.
   - We prove the **repaired sharp $r$-fold lower bound**
     $$\mathrm{DS}_{\min_j k_j}\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \ge \max\left(\max_{1 \le j \le r} \mathrm{DS}_{k_j}(\mathcal{C}_j),\; \sum_{j=1}^r \max\big(0,\, \mathrm{DS}_{k_j}(\mathcal{C}_j) - 1\big)\right),$$
     which is exact on $\bigotimes_{j=1}^r [k_j+1]^{[d_j]}$ and repairs HMW24's deduction of $\mathrm{DS}_1(\mathcal{C}^r) \ge r\,\mathrm{DS}_1(\mathcal{C}) - r$.
   - For Natarajan dimension $d_N(\mathcal{F} \otimes \mathcal{G}) \in [n+m-2, n+m]$ (HMW24 Prop. 1), we prove that **all three values** $\{n+m-2, n+m-1, n+m\}$ are achieved for every $n, m \ge 2$.

3. **Linear Upper Bound on $\mathrm{DS}_k$ for Direct Sums of Binary VC Classes (Theorem 4):**
   - Via a completely self-contained proof (coordinate shifting $\implies$ edge density $|E(H)| \le \mathrm{VC}(H)|H|$ $\implies$ Hall's Marriage Theorem bounded-outdegree orientation $\implies$ pseudo-cube double-counting), we prove that for all binary concept classes $\mathcal{C}_1, \dots, \mathcal{C}_r$ and every integer $k \ge 1$:
     $$\mathrm{DS}_k\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \le \left(1 + \frac{1}{k}\right) \sum_{j=1}^r \mathrm{VC}(\mathcal{C}_j).$$
     Hence for every binary class $\mathcal{C}$ with $\mathrm{VC}(\mathcal{C}) = d \ge 2$, $\mathrm{DS}_1(\mathcal{C}^r) = \Theta(r d)$ grows **strictly linearly** in $r$.

4. **Super-Additive & $\Theta(r d \log r)$ Graph Dimension Direct Sums and Tight Resolution of Open Question 2 (Theorem 5):**
   - Via our **All-Ones Witness Lemma**, Graph-shattering of $\bigotimes_{j=1}^r \mathcal{C}_j$ reduces exactly to $r$-fold binary intersections, yielding an explicit universal upper bound for arbitrary (possibly infinite-label) concept classes with $D = \sum_{j=1}^r d_G(\mathcal{C}_j)$ and $r_+ = |\{j : d_G(\mathcal{C}_j) \ge 1\}| \ge 1$:
     $$2^N \le \prod_{j : d_G(\mathcal{C}_j) \ge 1} \Phi_{d_G(\mathcal{C}_j)}(N) \implies d_G\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \le 2 D \log_2(3 r_+).$$
   - Unlike $d_N$ and $\mathrm{DS}_1$, Graph dimension is **strictly super-additive already at $r = 2, d_G = 1$**: the 4-function binary class $\mathcal{C}_0 = \{010, 011, 101, 111\}$ on $\{1,2,3\}$ satisfies $d_G(\mathcal{C}_0) = 1$, $d_G(\mathcal{C}_0^2) = 3 > 2$, and $d_G(\mathcal{C}_0^3) \ge 4 > 3$, while $d_N(\mathcal{C}_0^2) = \mathrm{DS}_1(\mathcal{C}_0^2) = 2$. Moreover, across all concept classes (arbitrary domains and label spaces) with $d_G(\mathcal{F}) = d_G(\mathcal{G}) = 1$, the exact universal maximum is $\max d_G(\mathcal{F} \otimes \mathcal{G}) = 3$.
   - For $r$-fold powers of binary classes, diagonal embedding gives $d_G(\mathcal{C}^r) \ge \mathrm{VC}(\mathcal{C}^{\wedge r})$. Combined with Csikós, Kupavskii & Mustafa (JMLR 2019) for halfspaces $\mathcal{H}_{d_0}$ ($d_0 \ge 4$) and Eisenstat (IPL 2009) for $d = 2$, this proves $d_G(\mathcal{H}_{d_0}^r) = \Theta(r d_0 \log r)$ while $d_N(\mathcal{H}_{d_0}^r) = \Theta(r d_0)$ and $\mathrm{DS}_1(\mathcal{H}_{d_0}^r) = \Theta(r d_0)$ — an **unbounded $\Theta(\log r)$ separation** between Graph dimension and both Natarajan and DS dimensions under direct sums.
   - Combined with Daniely, Sabato, Ben-David & Shalev-Shwartz (COLT 2011 / JMLR 2015), this resolves **Open Question 2** up to universal constants: universally $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}^r) = O(\min\{1, \sqrt{r \log(r+1)}\,\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C})\})$, this $\sqrt{r \log r}$ factor is asymptotically tight (attained by $\mathcal{H}_4$), and three concrete classes all sharing $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}) = \Theta(\min\{1, n^{-1/2}\})$ separate cleanly into three distinct $r$-fold rates $\Theta(n^{-1/2}) \ll \Theta(\sqrt{r/n}) \ll \Theta(\sqrt{(r \log r)/n})$.

---

## 3. Formal Definitions

Let $\mathcal{X}$ be a domain and $\mathcal{Y}$ be a label space (finite or infinite). A concept class is a subset $\mathcal{C} \subseteq \mathcal{Y}^{\mathcal{X}}$. (Where noted, definitions extend verbatim to $m$-list concept classes $\mathcal{C} \subseteq \binom{\mathcal{Y}}{m}^{\mathcal{X}}$ and partial concept classes $\mathcal{C} \subseteq (\mathcal{Y} \cup \{\star\})^{\mathcal{X}}$.)

- **Direct sum (Cartesian product):** For $\mathcal{C}_1 \subseteq \mathcal{Y}_1^{\mathcal{X}_1}, \dots, \mathcal{C}_r \subseteq \mathcal{Y}_r^{\mathcal{X}_r}$,
  $$\bigotimes_{j=1}^r \mathcal{C}_j := \left\{ c_1 \otimes \cdots \otimes c_r : c_j \in \mathcal{C}_j \right\} \subseteq \left(\prod_{j=1}^r \mathcal{Y}_j\right)^{\prod_{j=1}^r \mathcal{X}_j},$$
  where $(c_1 \otimes \cdots \otimes c_r)(x_1, \dots, x_r) := (c_1(x_1), \dots, c_r(x_r))$. We write $\mathcal{C}^r := \bigotimes_{j=1}^r \mathcal{C}$.
- **List PAC learnability and minimal list size $K(\mathcal{C})$:** A $k$-list function is $h : \mathcal{X} \to \binom{\mathcal{Y}}{k}$ (or subsets of size $\le k$ if $|\mathcal{Y}| < k$), with population loss $L_D(h) = \mathbb{E}_{(x,y) \sim D}[\mathbf{1}_{y \notin h(x)}]$. A concept class $\mathcal{C}$ is *$k$-list PAC learnable* (in the realizable setting) if there exists a $k$-list learning rule $A : (\mathcal{X} \times \mathcal{Y})^* \to \binom{\mathcal{Y}}{k}^{\mathcal{X}}$ and a sequence $\varepsilon_n \to 0$ such that $\mathbb{E}_{S \sim D^n}[L_D(A(S))] \le \varepsilon_n$ for every $\mathcal{C}$-realizable distribution $D$ and every $n \ge 1$. Define
  $$K(\mathcal{C}) := \inf\{k \in \mathbb{N} : \mathcal{C} \text{ is } k\text{-list PAC learnable}\} \in \mathbb{N} \cup \{\infty\}, \qquad \inf \emptyset := \infty.$$
- **Pseudo-cubes and $k$-DS dimension ($\mathrm{DS}_k$)** (originally introduced for $k = 1$ by Daniely & Shalev-Shwartz, COLT 2014; characterized for multiclass PAC learnability by Brukhim et al., FOCS 2022, and extended to rank $k$ for $k$-list learnability by Charikar & Pabbaraju, STOC 2023): Two vectors $y, y' \in \mathcal{Y}^d$ are *$i$-neighbors* ($i \in [d]$) if $y_i \ne y'_i$ and $y_j = y'_j$ for all $j \in [d] \setminus \{i\}$. For an integer $k \ge 1$, a finite non-empty set $B \subseteq \mathcal{Y}^d$ is a *pseudo-cube of rank $k$* if every $y \in B$ has at least $k$ distinct $i$-neighbors in $B$, for every $i \in [d]$. A sequence $S = (x_1, \dots, x_d) \in \mathcal{X}^d$ is *$\mathrm{DS}_k$-shattered* by $\mathcal{C}$ if $\mathcal{C}|_S := \{(c(x_1), \dots, c(x_d)) : c \in \mathcal{C}\}$ (or $\{(y_1, \dots, y_d) \in \mathcal{Y}^d : \exists c \in \mathcal{C},\, \forall i,\, y_i \in c(x_i)\}$ for list classes, or total labelings in $\mathcal{Y}^d$ for partial classes) contains a rank-$k$ pseudo-cube. Then $\mathrm{DS}_k(\mathcal{C}) := \sup\{d \ge 0 : \exists S \in \mathcal{X}^d \text{ that is } \mathrm{DS}_k\text{-shattered by } \mathcal{C}\} \in \mathbb{Z}_{\ge 0} \cup \{\infty\}$ (with convention $0$ if no $d \ge 1$ is shattered).
- **Natarajan dimension ($d_N$)** (Natarajan, *Machine Learning* 4:67–97, 1989): A set $S = \{x_1, \dots, x_d\} \subseteq \mathcal{X}$ is *Natarajan-shattered* by $\mathcal{C}$ if there exist $f_0, f_1 : S \to \mathcal{Y}$ with $f_0(x_i) \ne f_1(x_i)$ for all $i \in [d]$ such that $\prod_{i=1}^d \{f_0(x_i), f_1(x_i)\} \subseteq \mathcal{C}|_S$. Then $d_N(\mathcal{C})$ is the supremum of $|S|$ over Natarajan-shattered sets $S$.
- **Graph dimension ($d_G$)** (Natarajan, 1989): A set $S = \{x_1, \dots, x_d\} \subseteq \mathcal{X}$ is *Graph-shattered* by $\mathcal{C}$ if there exists a witness function $w : S \to \mathcal{Y}$ such that for every $b \in \{0, 1\}^d$, there exists $c \in \mathcal{C}$ satisfying $\mathbf{1}[c(x_i) = w(x_i)] = b_i$ for all $i \in [d]$. Then $d_G(\mathcal{C})$ is the supremum of $|S|$ over Graph-shattered sets $S$. For binary classes ($\mathcal{Y} = \{0, 1\}$), $d_G(\mathcal{C}) = d_N(\mathcal{C}) = \mathrm{DS}_1(\mathcal{C}) = \mathrm{VC}(\mathcal{C})$.
- **Uniform convergence curve ($\varepsilon_{\mathrm{UC}}$):** For a concept class $\mathcal{C} \subseteq \mathcal{Y}^{\mathcal{X}}$,
  $$\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}) := \sup_D \mathbb{E}_{S \sim D^n}\!\left[\sup_{h \in \mathcal{C}} \big|L_D(h) - L_S(h)\big|\right],$$
  where the outer supremum ranges over all distributions $D$ on $\mathcal{X} \times \mathcal{Y}$, $L_D(h) = \mathbb{P}_{(x,y) \sim D}[h(x) \ne y]$, and $L_S(h) = \frac{1}{n} \sum_{i=1}^n \mathbf{1}[h(x_i) \ne y_i]$.

---

## 4. Exact Resolution of Open Question 4 (Theorems 1–2)

### Lemma 1 (Pseudo-Cube Slicing)
*Let $B \subseteq \mathcal{Y}^n$ be a finite non-empty pseudo-cube of rank $k \ge 1$, and let $I \subseteq [n]$ be any non-empty subset of coordinates with $|I| = d \le n$. Fix any $y^{(0)} \in B$, and define the slice*
$$B_I := \Big\{(y_i)_{i \in I} \in \mathcal{Y}^I : \exists y \in B \text{ with } y_j = y^{(0)}_j \;\forall j \in [n] \setminus I\Big\}.$$
*Then $B_I$ is a finite non-empty pseudo-cube of rank $k$ in $\mathcal{Y}^I$.*

**Proof.** The restriction $(y^{(0)}_i)_{i \in I}$ belongs to $B_I$, so $B_I \ne \emptyset$, and $|B_I| \le |B| < \infty$. Take any $u \in B_I$ and any coordinate $i \in I$. By construction, $u$ extends uniquely to a vector $\tilde{u} \in B$ agreeing with $y^{(0)}$ on $[n] \setminus I$. Since $B$ is a rank-$k$ pseudo-cube, $\tilde{u}$ has at least $k$ pairwise distinct $i$-neighbors $\tilde{u}^{(1)}, \dots, \tilde{u}^{(k)} \in B$. For each $a \in [k]$, because $\tilde{u}^{(a)}$ is an $i$-neighbor of $\tilde{u}$ and $i \in I$, we have $\tilde{u}^{(a)}_j = \tilde{u}_j = y^{(0)}_j$ for all $j \in [n] \setminus I$. Hence each restriction $u^{(a)} := (\tilde{u}^{(a)}_\ell)_{\ell \in I}$ lies in $B_I$. Since the $\tilde{u}^{(a)}$ agree with $\tilde{u}$ on all coordinates outside $\{i\}$ and are pairwise distinct and distinct from $\tilde{u}$, their $i$-th coordinates are pairwise distinct and distinct from $u_i$. Therefore $u^{(1)}, \dots, u^{(k)}$ are $k$ pairwise distinct $i$-neighbors of $u$ in $B_I$. $\square$

---

### Theorem 1 (Sharp Product Pseudo-Cube Inequality — Upgrading HMW24 Proposition 3(1))
*Let $\mathcal{F} \subseteq \mathcal{Y}_1^{\mathcal{X}_1}$ and $\mathcal{G} \subseteq \mathcal{Y}_2^{\mathcal{X}_2}$ be concept classes (or partial / list concept classes), and let $k, k' \ge 1$ be integers.*
1. *(Upgraded Diagonal Product Bound):*
   $$\mathrm{DS}_{(k+1)(k'+1) - 1}(\mathcal{F} \otimes \mathcal{G}) \ge \min\big(\mathrm{DS}_k(\mathcal{F}),\, \mathrm{DS}_{k'}(\mathcal{G})\big).$$
2. *(Single-Factor Embeddings):* If $\mathcal{G}$ contains at least one concept $g_0$ defined at some point $v_0 \in \mathcal{X}_2$ (in particular, whenever $\mathcal{G} \ne \emptyset$ and $\mathcal{X}_2 \ne \emptyset$ for total classes), then $\mathrm{DS}_k(\mathcal{F} \otimes \mathcal{G}) \ge \mathrm{DS}_k(\mathcal{F})$ for every $k \ge 1$. Symmetrically, if $\mathcal{F}$ contains a concept defined at some $u_0 \in \mathcal{X}_1$, then $\mathrm{DS}_{k'}(\mathcal{F} \otimes \mathcal{G}) \ge \mathrm{DS}_{k'}(\mathcal{G})$.
3. *(Exact Rank Optimality):* The rank $(k+1)(k'+1) - 1 = k k' + k + k'$ in Part 1 is strictly unimprovable: for $\mathcal{F} = [k+1]^{\mathbb{N}}$ and $\mathcal{G} = [k'+1]^{\mathbb{N}}$, we have $\mathrm{DS}_k(\mathcal{F}) = \mathrm{DS}_{k'}(\mathcal{G}) = \infty$, whereas $\mathrm{DS}_{(k+1)(k'+1)}(\mathcal{F} \otimes \mathcal{G}) = 0$.

**Proof.**
*(Part 1)* If $\min(\mathrm{DS}_k(\mathcal{F}), \mathrm{DS}_{k'}(\mathcal{G})) = 0$, the bound is trivial. Otherwise, let $d \ge 1$ be any finite integer satisfying $d \le \mathrm{DS}_k(\mathcal{F})$ and $d \le \mathrm{DS}_{k'}(\mathcal{G})$. By definition of $\mathrm{DS}_k$ and Lemma 1 (slicing to the first $d$ coordinates), there exist sequences $U = (u_1, \dots, u_d) \in \mathcal{X}_1^d$ and $V = (v_1, \dots, v_d) \in \mathcal{X}_2^d$, together with finite non-empty pseudo-cubes $B_1 \subseteq \mathcal{F}|_U$ of rank $k$ and $B_2 \subseteq \mathcal{G}|_V$ of rank $k'$.

Form the diagonal sequence $S := ((u_1, v_1), \dots, (u_d, v_d)) \in (\mathcal{X}_1 \times \mathcal{X}_2)^d$ and the finite non-empty set
$$B := \Big\{\big((y_1, z_1), \dots, (y_d, z_d)\big) : y \in B_1,\, z \in B_2\Big\} \subseteq (\mathcal{Y}_1 \times \mathcal{Y}_2)^d.$$
Clearly $B \subseteq (\mathcal{F} \otimes \mathcal{G})|_S$, because if $f \in \mathcal{F}$ realizes $y$ on $U$ and $g \in \mathcal{G}$ realizes $z$ on $V$, then $f \otimes g \in \mathcal{F} \otimes \mathcal{G}$ realizes $((y_1, z_1), \dots, (y_d, z_d))$ on $S$ (and analogously for list/partial classes).

Fix any $w = ((y_1, z_1), \dots, (y_d, z_d)) \in B$ (with $y \in B_1, z \in B_2$) and any direction $i \in [d]$. Define the closed $i$-neighborhoods:
$$N_i(y) := \{y\} \cup \{y' \in B_1 : y' \text{ is an } i\text{-neighbor of } y\}, \qquad N_i(z) := \{z\} \cup \{z' \in B_2 : z' \text{ is an } i\text{-neighbor of } z\}.$$
Since $B_1$ has rank $k$ and $B_2$ has rank $k'$, we have $|N_i(y)| \ge k + 1$ and $|N_i(z)| \ge k' + 1$. Consider the product set $(N_i(y) \times N_i(z)) \setminus \{(y, z)\}$:
- Every $(y', z') \in N_i(y) \times N_i(z)$ satisfies $(y'_j, z'_j) = (y_j, z_j)$ for all $j \in [d] \setminus \{i\}$.
- For every $(y', z') \ne (y, z)$ in $N_i(y) \times N_i(z)$, either $y' \ne y$ (so $y'_i \ne y_i$, because $y'$ agrees with $y$ off $i$) or $z' \ne z$ (so $z'_i \ne z_i$); hence $(y'_i, z'_i) \ne (y_i, z_i)$.
- The map $(y', z') \mapsto ((y'_1, z'_1), \dots, (y'_d, z'_d))$ is injective on $N_i(y) \times N_i(z)$.

Thus the image of $(N_i(y) \times N_i(z)) \setminus \{(y, z)\}$ provides at least
$$|N_i(y)| \cdot |N_i(z)| - 1 \ge (k + 1)(k' + 1) - 1 = k k' + k + k'$$
pairwise distinct $i$-neighbors of $w$ in $B$. Hence $B$ is a rank-$((k+1)(k'+1) - 1)$ pseudo-cube, so $\mathrm{DS}_{(k+1)(k'+1)-1}(\mathcal{F} \otimes \mathcal{G}) \ge d$. Taking the supremum over all finite $d \le \min(\mathrm{DS}_k(\mathcal{F}), \mathrm{DS}_{k'}(\mathcal{G}))$ proves Part 1.

*(Remark on HMW24 Proposition 3(1):)* In Hanneke, Moran & Waknine (arXiv:2403.10889v3, proof of Proposition 40(1)), the authors counted only pairs $(y', z')$ with *both* $y' \ne y$ and $z' \ne z$ (giving $k \cdot k'$ neighbors), overlooking the $k$ neighbors with $y' \ne y, z' = z$ and the $k'$ neighbors with $y' = y, z' \ne z$. Including them adds exactly $k + k'$ to the rank.

*(Part 2)* Fix $g_0 \in \mathcal{G}$ and $v_0 \in \mathcal{X}_2$ with $z_0 := g_0(v_0) \in \mathcal{Y}_2$. For any finite $d \le \mathrm{DS}_k(\mathcal{F})$ witnessed by $U = (u_1, \dots, u_d)$ and rank-$k$ pseudo-cube $B_1 \subseteq \mathcal{F}|_U$, define $S := ((u_1, v_0), \dots, (u_d, v_0))$ and $B := \{((y_1, z_0), \dots, (y_d, z_0)) : y \in B_1\} \subseteq (\mathcal{F} \otimes \mathcal{G})|_S$. Since $(y'_i, z_0) \ne (y_i, z_0) \iff y'_i \ne y_i$, $B$ is isomorphic to $B_1$ as a rank-$k$ pseudo-cube, so $\mathrm{DS}_k(\mathcal{F} \otimes \mathcal{G}) \ge d$. Taking the supremum over $d$ yields Part 2.

*(Part 3)* For $\mathcal{F} = [k+1]^{\mathbb{N}}$ and $\mathcal{G} = [k'+1]^{\mathbb{N}}$, any finite sequence of $d$ distinct elements of $\mathbb{N}$ yields the full cube $[k+1]^d$ (rank $k$) and $[k'+1]^d$ (rank $k'$), so $\mathrm{DS}_k(\mathcal{F}) = \mathrm{DS}_{k'}(\mathcal{G}) = \infty$. However, the product label space $[k+1] \times [k'+1]$ has cardinality $(k+1)(k'+1)$, so any vector $w \in (\mathcal{Y}_1 \times \mathcal{Y}_2)^d$ can have at most $(k+1)(k'+1) - 1$ distinct $i$-neighbors in direction $i$. Thus no non-empty pseudo-cube of rank $(k+1)(k'+1)$ can exist in any dimension $d \ge 1$, giving $\mathrm{DS}_{(k+1)(k'+1)}(\mathcal{F} \otimes \mathcal{G}) = 0$. $\square$

---

### Theorem 2 (Complete Resolution of Open Question 4: Exact Multiplicativity of $K$)
*Let $\mathcal{C}_1 \subseteq \mathcal{Y}_1^{\mathcal{X}_1}$ and $\mathcal{C}_2 \subseteq \mathcal{Y}_2^{\mathcal{X}_2}$ be non-empty concept classes over non-empty domains $\mathcal{X}_1, \mathcal{X}_2$. Then*
$$K(\mathcal{C}_1 \otimes \mathcal{C}_2) = K(\mathcal{C}_1) \cdot K(\mathcal{C}_2) \in \mathbb{N} \cup \{\infty\},$$
*with the standard extended-integer convention $\infty \cdot m = m \cdot \infty = \infty \cdot \infty = \infty$ for all $m \in \mathbb{N}$. By induction, for any $r \ge 1$ non-empty concept classes $\mathcal{C}_1, \dots, \mathcal{C}_r$ over non-empty domains,*
$$K\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) = \prod_{j=1}^r K(\mathcal{C}_j), \qquad K(\mathcal{C}^r) = K(\mathcal{C})^r.$$

**Proof.** We invoke the exact characterization of Charikar & Pabbaraju (STOC 2023; restated as Theorem 14 of Hanneke, Moran & Waknine, arXiv:2403.10889v3): for every concept class $\mathcal{C}$ and every integer $k \ge 1$, $\mathcal{C}$ is $k$-list PAC learnable if and only if $\mathrm{DS}_k(\mathcal{C}) < \infty$.

- **Case 1: $K(\mathcal{C}_1) = \infty$ (or symmetrically $K(\mathcal{C}_2) = \infty$).**
  For every integer $k \ge 1$, $\mathcal{C}_1$ is not $k$-list PAC learnable, so $\mathrm{DS}_k(\mathcal{C}_1) = \infty$. Because $\mathcal{C}_2$ and $\mathcal{X}_2$ are non-empty, Theorem 1(2) gives $\mathrm{DS}_k(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge \mathrm{DS}_k(\mathcal{C}_1) = \infty$ for all $k \ge 1$. Hence $\mathcal{C}_1 \otimes \mathcal{C}_2$ is not $k$-list PAC learnable for any finite $k$, so $K(\mathcal{C}_1 \otimes \mathcal{C}_2) = \infty = \infty \cdot K(\mathcal{C}_2)$.

- **Case 2: $k_1 := K(\mathcal{C}_1) \in \mathbb{N}$ and $k_2 := K(\mathcal{C}_2) \in \mathbb{N}$.**
  - *Upper bound $K(\mathcal{C}_1 \otimes \mathcal{C}_2) \le k_1 k_2$:* Let $A_1$ be a $k_1$-list PAC learner for $\mathcal{C}_1$ with rate $\varepsilon^{(1)}_n \to 0$ and $A_2$ be a $k_2$-list PAC learner for $\mathcal{C}_2$ with rate $\varepsilon^{(2)}_n \to 0$. Given a sample $S = \{((x_{i,1}, x_{i,2}), (y_{i,1}, y_{i,2}))\}_{i=1}^n$ drawn i.i.d. from a $(\mathcal{C}_1 \otimes \mathcal{C}_2)$-realizable distribution $D$, let $S_1 = \{(x_{i,1}, y_{i,1})\}_{i=1}^n$ and $S_2 = \{(x_{i,2}, y_{i,2})\}_{i=1}^n$ be its marginals, drawn from the marginal distributions $D_1$ and $D_2$ (which are $\mathcal{C}_1$-realizable and $\mathcal{C}_2$-realizable, respectively). Define $(A_1 \otimes A_2)(S)$ to output the $(k_1 k_2)$-list predictor $h(u, v) := A_1(S_1)(u) \times A_2(S_2)(v)$. Because $(y_1, y_2) \notin h(u, v) \iff (y_1 \notin A_1(S_1)(u)) \vee (y_2 \notin A_2(S_2)(v))$, the union bound gives
    $$\mathbb{E}_{S \sim D^n}\big[L_D((A_1 \otimes A_2)(S))\big] \le \mathbb{E}_{S_1 \sim D_1^n}\big[L_{D_1}(A_1(S_1))\big] + \mathbb{E}_{S_2 \sim D_2^n}\big[L_{D_2}(A_2(S_2))\big] \le \varepsilon^{(1)}_n + \varepsilon^{(2)}_n \xrightarrow{n \to \infty} 0.$$
    Hence $\mathcal{C}_1 \otimes \mathcal{C}_2$ is $(k_1 k_2)$-list PAC learnable, so $K(\mathcal{C}_1 \otimes \mathcal{C}_2) \le k_1 k_2$.
  - *Lower bound $K(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge k_1 k_2$:*
    - If $k_1 = k_2 = 1$, then $K(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge 1 = k_1 k_2$ by definition.
    - If $k_1 = 1$ and $k_2 \ge 2$, then by minimality of $k_2$, $\mathcal{C}_2$ is not $(k_2 - 1)$-list PAC learnable, so $\mathrm{DS}_{k_2 - 1}(\mathcal{C}_2) = \infty$. Since $\mathcal{C}_1, \mathcal{X}_1$ are non-empty, Theorem 1(2) yields $\mathrm{DS}_{k_2 - 1}(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge \mathrm{DS}_{k_2 - 1}(\mathcal{C}_2) = \infty$, so $\mathcal{C}_1 \otimes \mathcal{C}_2$ is not $(k_2 - 1)$-list PAC learnable, giving $K(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge k_2 = k_1 k_2$. The case $k_1 \ge 2, k_2 = 1$ is symmetric.
    - If $k_1 \ge 2$ and $k_2 \ge 2$, then by minimality of $k_1$ and $k_2$, $\mathrm{DS}_{k_1 - 1}(\mathcal{C}_1) = \infty$ and $\mathrm{DS}_{k_2 - 1}(\mathcal{C}_2) = \infty$. Applying Theorem 1(1) with $k = k_1 - 1 \ge 1$ and $k' = k_2 - 1 \ge 1$ gives
      $$\mathrm{DS}_{k_1 k_2 - 1}(\mathcal{C}_1 \otimes \mathcal{C}_2) = \mathrm{DS}_{(k+1)(k'+1) - 1}(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge \min\big(\mathrm{DS}_{k_1 - 1}(\mathcal{C}_1),\, \mathrm{DS}_{k_2 - 1}(\mathcal{C}_2)\big) = \infty.$$
      By Charikar & Pabbaraju (STOC 2023), $\mathcal{C}_1 \otimes \mathcal{C}_2$ is not $(k_1 k_2 - 1)$-list PAC learnable, so $K(\mathcal{C}_1 \otimes \mathcal{C}_2) \ge k_1 k_2$.

Combining the upper and lower bounds yields $K(\mathcal{C}_1 \otimes \mathcal{C}_2) = k_1 k_2$. The $r$-fold statement follows by induction. $\square$

*Remark (Empty-class boundary condition):* The non-emptiness hypothesis is necessary: if $\mathcal{C}_1 = \emptyset$, then $\mathcal{C}_1 \otimes \mathcal{C}_2 = \emptyset$ has no realizable distributions and is vacuously $1$-list learnable ($K(\emptyset) = 1$), whereas $K(\mathcal{C}_2)$ may be any integer $\ge 2$ or $\infty$.

---

## 5. Refutation & Repair of Proposition 3(2) and Exact $d_N$ / $\mathrm{DS}_k$ Bounds (Theorem 3)

### Theorem 3 (Refutation & Exact Repair of HMW24 Proposition 3(2); Full Natarajan Spectrum)
1. *(Exact Evaluation & Refutation of Proposition 3(2)):* For every $r \ge 2$ and all integers $d_1, \dots, d_r \ge 1$ and $k_1, \dots, k_r \ge 1$, let $\mathcal{C}_j := [k_j + 1]^{[d_j]}$ (so $d_N(\mathcal{C}_j) = \mathrm{DS}_1(\mathcal{C}_j) = \mathrm{DS}_{k_j}(\mathcal{C}_j) = d_j$). Then
   $$d_N\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) = \mathrm{DS}_1\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) = \mathrm{DS}_{\min_j k_j}\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) = \max\left(\max_{1 \le j \le r} d_j,\; \sum_{j=1}^r (d_j - 1)\right).$$
   In particular, for every $n, m \ge 2$ and $k, k' \ge 1$,
   $$\mathrm{DS}_{\min(k, k')}\big([k+1]^{[n]} \otimes [k'+1]^{[m]}\big) = n + m - 2 < n + m - 1 = \mathrm{DS}_k([k+1]^{[n]}) + \mathrm{DS}_{k'}([k'+1]^{[m]}) - 1,$$
   refuting Proposition 3(2) of Hanneke, Moran & Waknine (COLT 2024) (and Proposition 40(2) of arXiv:2403.10889v3). Moreover, for $\mathcal{C} = \{0,1\}^{[2]}$ ($\mathrm{DS}_1(\mathcal{C}) = 2$) and all $r \ge 2$, $\mathrm{DS}_1(\mathcal{C}^r) = r < 2r = r\,\mathrm{DS}_1(\mathcal{C})$, correcting the claim $\mathrm{DS}_1(\mathcal{C}^r) \ge r\,\mathrm{DS}_1(\mathcal{C})$ on p. 4 of HMW24.
2. *(Sharp Repaired $r$-Fold Lower Bound):* For all non-empty concept classes $\mathcal{C}_1, \dots, \mathcal{C}_r$ over non-empty domains ($r \ge 1$) and integers $k_1, \dots, k_r \ge 1$,
   $$\mathrm{DS}_{\min_j k_j}\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \ge \max\left(\max_{1 \le j \le r} \mathrm{DS}_{k_j}(\mathcal{C}_j),\; \sum_{j=1}^r \max\big(0,\, \mathrm{DS}_{k_j}(\mathcal{C}_j) - 1\big)\right),$$
   with the standard convention that $\infty - 1 = \infty$. In particular, for $r = 2$,
   $$\mathrm{DS}_{\min(k, k')}(\mathcal{F} \otimes \mathcal{G}) \ge \max\big(\mathrm{DS}_k(\mathcal{F}),\, \mathrm{DS}_{k'}(\mathcal{G}),\, \mathrm{DS}_k(\mathcal{F}) + \mathrm{DS}_{k'}(\mathcal{G}) - 2\big),$$
   and for $r$-fold powers $\mathcal{C}^r$ with $\mathrm{DS}_1(\mathcal{C}) \ge 1$, $\mathrm{DS}_1(\mathcal{C}^r) \ge \max(\mathrm{DS}_1(\mathcal{C}),\, r(\mathrm{DS}_1(\mathcal{C}) - 1))$, repairing the deduction of $\mathrm{DS}_1(\mathcal{C}^r) \ge r\,\mathrm{DS}_1(\mathcal{C}) - r$ in HMW24 Section 3.2.
3. *(Exact Full Spectrum of Natarajan Dimension):* For every $n, m \ge 2$, every integer in the HMW24 Proposition 1 interval $\{n+m-2,\, n+m-1,\, n+m\}$ is attained as $d_N(\mathcal{F} \otimes \mathcal{G})$ for binary classes with $d_N(\mathcal{F}) = n$ and $d_N(\mathcal{G}) = m$.

**Proof.**
*(Part 2 — Repaired Lower Bound)* If $\mathrm{DS}_{k_{j^*}}(\mathcal{C}_{j^*}) = \infty$ for some $j^*$, then repeated application of Theorem 1(2) (fixing one point and one concept in each factor $j \ne j^*$) yields $\mathrm{DS}_{\min_j k_j}(\bigotimes_j \mathcal{C}_j) \ge \mathrm{DS}_{k_{j^*}}(\bigotimes_j \mathcal{C}_j) \ge \mathrm{DS}_{k_{j^*}}(\mathcal{C}_{j^*}) = \infty$.

Now assume $d_j := \mathrm{DS}_{k_j}(\mathcal{C}_j) < \infty$ for all $j \in [r]$. The bound $\ge \max_j d_j$ follows immediately from Theorem 1(2) and monotonicity $\mathrm{DS}_{\min_\ell k_\ell} \ge \mathrm{DS}_{k_j}$. For the sum bound (extending the corner-deleted construction of Hanneke, Moran & Waknine, `arXiv:2403.10889v3`, Proposition 38, to arbitrary rank-$k_j$ pseudo-cubes via fixed-coordinate slices), let $J_+ := \{j \in [r] : d_j \ge 2\}$. If $J_+ = \emptyset$, the sum is $0$ and holds trivially. Otherwise:
- For each $j \in J_+$, let $U^{(j)} = (u^{(j)}_1, \dots, u^{(j)}_{d_j}) \in \mathcal{X}_j^{d_j}$ be $\mathrm{DS}_{k_j}$-shattered by $\mathcal{C}_j$ with rank-$k_j$ pseudo-cube $B_j \subseteq \mathcal{C}_j|_{U^{(j)}}$. Note that $u^{(j)}_1, \dots, u^{(j)}_{d_j}$ are pairwise distinct (two equal coordinates cannot have independent neighbors in a function class). Fix any $y^{(j,0)} \in B_j$ and form the fixed-first-coordinate slice
  $$B_j^{\mathrm{fix}} := \big\{y \in B_j : y_1 = y^{(j,0)}_1\big\}.$$
  By Lemma 1 applied to $I = \{2, \dots, d_j\}$, $B_j^{\mathrm{fix}}$ is non-empty and finite, every $y \in B_j^{\mathrm{fix}}$ has $y_1 = y^{(j,0)}_1$, and every $y \in B_j^{\mathrm{fix}}$ has at least $k_j$ distinct $i$-neighbors in $B_j^{\mathrm{fix}}$ for every $i \in \{2, \dots, d_j\}$.
- For each $j \in [r] \setminus J_+$, pick any $u^{(j)}_1 \in \mathcal{X}_j$ and $c^{(j)}_0 \in \mathcal{C}_j$, set $y^{(j,0)}_1 := c^{(j)}_0(u^{(j)}_1)$, and set $B_j^{\mathrm{fix}} := \{(y^{(j,0)}_1)\}$.

Define the sequence $S$ of length $L := \sum_{j \in J_+} (d_j - 1) = \sum_{j=1}^r \max(0, d_j - 1)$ consisting of the points
$$p^{(j, i)} := \big(u^{(1)}_1, \dots, u^{(j-1)}_1,\; u^{(j)}_i,\; u^{(j+1)}_1, \dots, u^{(r)}_1\big), \qquad j \in J_+,\; i \in \{2, \dots, d_j\}.$$
Since $u^{(j)}_i \ne u^{(j)}_1$ for all $j \in J_+$ and $i \ge 2$, the $L$ points $p^{(j, i)}$ are pairwise distinct. Restricting $\prod_{j=1}^r B_j^{\mathrm{fix}}$ to $S$ yields a finite non-empty set $B \subseteq (\bigotimes_{j=1}^r \mathcal{C}_j)|_S$ in which the label at $p^{(j, i)}$ is
$$\big(y^{(1,0)}_1, \dots, y^{(j-1,0)}_1,\; y^{(j)}_i,\; y^{(j+1,0)}_1, \dots, y^{(r,0)}_1\big).$$
Because the coordinate $y^{(\ell)}_1 = y^{(\ell,0)}_1$ is frozen across all of $B_\ell^{\mathrm{fix}}$ for every $\ell \in [r]$, replacing $y^{(j)}$ by any of its $\ge k_j$ distinct $i$-neighbors in $B_j^{\mathrm{fix}}$ (while keeping $y^{(\ell)}$ fixed for $\ell \ne j$) alters **only** the label at $p^{(j, i)}$ and leaves every other point $p^{(j', i')} \in S$ unchanged. Since $k_j \ge \min_\ell k_\ell$, $B$ is a rank-$(\min_\ell k_\ell)$ pseudo-cube of dimension $L$. This proves Part 2.

*(Part 1 — Exact Upper Bound on $\bigotimes_{j=1}^r [k_j+1]^{[d_j]}$)* Notice first that any Natarajan-shattered set is $\mathrm{DS}_1$-shattered (the product $\prod_{i=1}^N \{a_i, \tilde{a}_i\}$ is a rank-$1$ pseudo-cube), and $\mathrm{DS}_{\min_j k_j} \le \mathrm{DS}_1$. Moreover, the star-slice construction in Part 2 directly Natarajan-shatters $S$ when each $B_j$ is a full cube $[k_j+1]^{d_j}$, giving $d_N \ge \max(\max_j d_j, \sum_j (d_j - 1))$ and $\mathrm{DS}_{\min_j k_j} \ge \max(\max_j d_j, \sum_j (d_j - 1))$.

It therefore suffices to prove $\mathrm{DS}_1(\bigotimes_{j=1}^r [k_j+1]^{[d_j]}) \le \max(\max_j d_j, \sum_j (d_j - 1))$. Let $S \subseteq \prod_{j=1}^r [d_j]$ be $\mathrm{DS}_1$-shattered by $\bigotimes_{j=1}^r [k_j+1]^{[d_j]}$, witnessed by a non-empty rank-$1$ pseudo-cube $B$, and fix any element $w = (f_1 \otimes \cdots \otimes f_r)|_S \in B$. For each $x = (x_1, \dots, x_r) \in S$, since $w$ has a neighbor $w' = (f'_1 \otimes \cdots \otimes f'_r)|_S \in B$ in direction $x$, we have $w'(x) \ne w(x)$ and $w'(x') = w(x')$ for all $x' \in S \setminus \{x\}$. Hence there exists at least one coordinate $j(x) \in [r]$ with $f'_{j(x)}(x_{j(x)}) \ne f_{j(x)}(x_{j(x)})$. No other point $x' \in S \setminus \{x\}$ can share $x'_{j(x)} = x_{j(x)}$, because otherwise $w'(x')$ and $w(x')$ would differ in their $j(x)$-th label component, contradicting $w'(x') = w(x')$. Thus, for every $x \in S$, the symbol $x_{j(x)}$ occurs **uniquely** in column $j(x)$ among all points of $S$.

For each $j \in [r]$, let $u_j := |\{x \in S : x_j \text{ occurs uniquely in column } j\}|$. Since every $x \in S$ is counted in column $j(x)$, we have $|S| \le \sum_{j=1}^r u_j$. If $|S| \le \max_j d_j$, we are done. Otherwise $|S| > d_j$ for every $j \in [r]$. Because column $j$ draws from the alphabet $[d_j]$ of size $d_j$ and $|S| > d_j$, it is impossible for all $d_j$ symbols of $[d_j]$ to occur uniquely (that would force $|S| = d_j$). Hence $u_j \le d_j - 1$ for every $j \in [r]$, yielding
$$|S| \le \sum_{j=1}^r u_j \le \sum_{j=1}^r (d_j - 1).$$
This proves Part 1.

*(Part 3 — Full Natarajan Spectrum $\{n+m-2, n+m-1, n+m\}$ for all $n, m \ge 2$)*
- **Value $n+m-2$:** Achieved by $\mathcal{F} = \{0,1\}^{[n]}$, $\mathcal{G} = \{0,1\}^{[m]}$ by Part 1.
- **Value $n+m$:** Let $\mathcal{F}^+$ extend $\{0,1\}^{[n]}$ to domain $[n] \cup \{u_0\}$ with $f(u_0) \equiv 0$, and let $\mathcal{G}^+$ extend $\{0,1\}^{[m]}$ to $[m] \cup \{v_0\}$ with $g(v_0) \equiv 0$. Clearly $d_N(\mathcal{F}^+) = n$ and $d_N(\mathcal{G}^+) = m$. The set $S = \{(i, v_0)\}_{i=1}^n \cup \{(u_0, j)\}_{j=1}^m$ of size $n+m$ is Natarajan-shattered by $\mathcal{F}^+ \otimes \mathcal{G}^+$, matching HMW24 Proposition 1's upper bound $n + m$.
- **Value $n+m-1$:** Take $\mathcal{F} = \{0,1\}^{[n]}$ and $\mathcal{G}^+$ on $[m] \cup \{v_0\}$ with $g(v_0) \equiv 0$ (so $d_N(\mathcal{F}) = n, d_N(\mathcal{G}^+) = m$).
  - *Lower bound:* $S = \{(i, v_0)\}_{i=2}^n \cup \{(1, j)\}_{j=1}^m$ has size $(n-1) + m = n + m - 1$ and is Natarajan-shattered (fixing $f(1) = 0$, varying $f(2), \dots, f(n)$ and $g(1), \dots, g(m)$ independently).
  - *Upper bound:* Let $S \subseteq [n] \times ([m] \cup \{v_0\})$ be Natarajan-shattered by $\mathcal{F} \otimes \mathcal{G}^+$, with witness pairs $\{(a_x, b_x), (\tilde{a}_x, \tilde{b}_x)\}$ at each $x = (u, v) \in S$. Partition $S = S_F \cup S_G$, where $S_F := \{x \in S : a_x \ne \tilde{a}_x\}$ and $S_G := S \setminus S_F$ (so $b_x \ne \tilde{b}_x$ for all $x \in S_G$). Since $g(v_0) \equiv 0$ cannot vary, no point of $S_G$ has second coordinate $v_0$; moreover, for any $x = (u, v) \in S_F$, flipping $x$ while holding all other points of $S$ fixed forces $u$ to occur uniquely among all first coordinates of $S$ (no $x' \in S \setminus \{x\}$ can share first coordinate $u$). Similarly, the second coordinates of $S_G$ are pairwise distinct elements of $[m]$, so $|S_G| \le m$. Let $U_F = \mathrm{proj}_1(S_F)$ and $U_G = \mathrm{proj}_1(S_G)$; then $U_F \cap U_G = \emptyset$ and $|S_F| = |U_F|$. If $S_G = \emptyset$, then $|S| = |S_F| \le n \le n + m - 1$. If $S_G \ne \emptyset$, then $|U_G| \ge 1$, so $|S_F| = |U_F| \le n - 1$, giving $|S| = |S_F| + |S_G| \le n + m - 1$. $\square$

---

## 6. Linear Upper Bound on $\mathrm{DS}_k$ for Binary Direct Sums (Theorem 4)

### Theorem 4 (Linear $\mathrm{DS}_k$ Upper Bound for Binary VC Classes)
*Let $\mathcal{C}_1 \subseteq \{0, 1\}^{\mathcal{X}_1}, \dots, \mathcal{C}_r \subseteq \{0, 1\}^{\mathcal{X}_r}$ be binary concept classes with finite VC dimensions $d_j := \mathrm{VC}(\mathcal{C}_j)$. Then for every integer $k \ge 1$,*
$$\mathrm{DS}_k\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \le \left(1 + \frac{1}{k}\right) \sum_{j=1}^r \mathrm{VC}(\mathcal{C}_j).$$
*In particular, for $k = 1$, $\mathrm{DS}_1(\bigotimes_{j=1}^r \mathcal{C}_j) \le 2 \sum_{j=1}^r \mathrm{VC}(\mathcal{C}_j)$; combined with Theorem 3(2), every binary class $\mathcal{C}$ with $\mathrm{VC}(\mathcal{C}) = d \ge 2$ satisfies $\mathrm{DS}_1(\mathcal{C}^r) = \Theta(r \cdot d)$.*

**Proof.** We give a self-contained three-step proof.

**Step 1 (Edge-density bound via coordinate shifting — Haussler, Littlestone & Warmuth 1994; Haussler 1995).** Let $H \subseteq \{0, 1\}^N$ be any finite binary set with $\mathrm{VC}(H) \le d$, and let $E(H)$ be the set of unordered Hamming-distance-$1$ pairs $\{u, v\} \subseteq H$. We prove $|E(H)| \le d \cdot |H|$. For any coordinate $i \in [N]$, define the shift operator $S_i(H)$ by replacing each $h \in H$ having $h_i = 1$ and $h \oplus e_i \notin H$ with $h \oplus e_i$, leaving all other elements unchanged.
1. $|S_i(H)| = |H|$ since the map is injective.
2. $\mathrm{VC}(S_i(H)) \le \mathrm{VC}(H)$: if $I \subseteq [N]$ is shattered by $S_i(H)$ and $i \notin I$, then the preimages in $H$ agree on $I$ and shatter $I$; if $i \in I$, then for every $b \in \{0, 1\}^{I \setminus \{i\}}$ the vector $h' \in S_i(H)$ realizing $(b, 1)$ remained at $h'_i = 1$ only because *both* $h'$ and $h' \oplus e_i$ belong to $H$, so $H$ shatters $I$.
3. $|E(S_i(H))| \ge |E(H)|$: every $i$-direction edge $\{h, h \oplus e_i\}$ is untouched by $S_i$; for any $j \ne i$, partitioning $\{0, 1\}^N$ into $2^{N-2}$ coordinate squares $\{0, 1\}^{\{i, j\}} \times \{w\}$, checking all $16$ subsets of $\{0, 1\}^2$ shows that shifting along $i$ preserves the number of $j$-edges in $14$ cases and increases it from $0$ to $1$ on the two diagonal pairs $\{(1,0), (0,1)\}$ and $\{(0,0), (1,1)\}$.

Since each non-trivial shift strictly decreases $\sum_{h \in H} \sum_{i=1}^N h_i \in \mathbb{Z}_{\ge 0}$, repeated shifting terminates at a downward-closed set $H^*$ with $|H^*| = |H|$, $\mathrm{VC}(H^*) \le d$, and $|E(H^*)| \ge |E(H)|$. For every $h \in H^*$, downward closure implies that all $2^{|h|}$ sub-vectors lie in $H^*$, so the support of $h$ is shattered by $H^*$ and hence $|h| \le \mathrm{VC}(H^*) \le d$. Charging each edge $\{u, v\} \in E(H^*)$ to its endpoint of larger Hamming weight charges every $h \in H^*$ exactly $|h| \le d$ times, giving $|E(H)| \le |E(H^*)| = \sum_{h \in H^*} |h| \le d \cdot |H|$.

**Step 2 (Bounded-outdegree orientation via Hall's Marriage Theorem — Hakimi 1965).** For any finite $H \subseteq \{0, 1\}^N$ with $\mathrm{VC}(H) \le d$, form the bipartite graph $\Gamma$ with left part $L = E(H)$ and right part $R = H \times [d]$ (empty if $d = 0$, in which case $|H| \le 1$ and $E(H) = \emptyset$), connecting each edge $e = \{u, v\} \in L$ to $(u, 1), \dots, (u, d)$ and $(v, 1), \dots, (v, d)$. For any $F \subseteq E(H)$, let $V(F) \subseteq H$ be the set of endpoints of edges in $F$. Since $\mathrm{VC}(V(F)) \le \mathrm{VC}(H) \le d$, Step 1 gives $|F| \le |E(V(F))| \le d \cdot |V(F)| = |N_\Gamma(F)|$. By Hall's Marriage Theorem, $\Gamma$ has a matching saturating $L = E(H)$. Orienting each edge $e = \{u, v\}$ away from the endpoint $w \in \{u, v\}$ to which $e$ is matched in $R$ yields an orientation $\sigma$ of $G(H)$ with maximum out-degree at most $d$.

Equivalently, $\sigma$ induces a leave-one-out predictor $\hat{c}(i, y_{-i}) \in \{0, 1\}$: if $y_{-i}$ has two extensions in $H$ (forming an edge $e \in E(H)$), predict the head of $e$ under $\sigma$ (so the tail incurs $1$ error and the head $0$); if $y_{-i}$ has a unique extension in $H$, predict that extension ($0$ errors). Then for every $y \in H$,
$$\sum_{i=1}^N \mathbf{1}\big[\hat{c}(i, y_{-i}) \ne y_i\big] = \mathrm{outdeg}_\sigma(y) \le d.$$

**Step 3 (Pseudo-cube double counting).** Let $S = ((x_{1,1}, \dots, x_{1,r}), \dots, (x_{N,1}, \dots, x_{N,r}))$ be $\mathrm{DS}_k$-shattered by $\bigotimes_{j=1}^r \mathcal{C}_j$, witnessed by a finite non-empty rank-$k$ pseudo-cube $B \subseteq \prod_{j=1}^r H_j$, where $H_j := \{(c(x_{1,j}), \dots, c(x_{N,j})) : c \in \mathcal{C}_j\} \subseteq \{0, 1\}^N$. Notice that $\mathrm{VC}(H_j) \le \mathrm{VC}(\mathcal{C}_j) = d_j$ (even if coordinates $x_{i, j}$ repeat, since repeated points cannot both belong to a shattered subset).

Applying Step 2 to each $H_j$ gives predictors $\hat{c}_1, \dots, \hat{c}_r$ with $\sum_{i=1}^N \mathbf{1}[\hat{c}_j(i, y_{-i}) \ne y_i] \le d_j$ for every $y \in H_j$. Define the product predictor $\hat{c}(i, w_{-i}) := (\hat{c}_1(i, y^{(1)}_{-i}), \dots, \hat{c}_r(i, y^{(r)}_{-i}))$ for $w = (y^{(1)}, \dots, y^{(r)}) \in B$.
- *Upper bound on total errors:* For every $w \in B$, $\hat{c}(i, w_{-i}) \ne w_i$ implies $\hat{c}_j(i, y^{(j)}_{-i}) \ne y^{(j)}_i$ for at least one $j \in [r]$, so
  $$\sum_{w \in B} \sum_{i=1}^N \mathbf{1}\big[\hat{c}(i, w_{-i}) \ne w_i\big] \le \sum_{w \in B} \sum_{j=1}^r \sum_{i=1}^N \mathbf{1}\big[\hat{c}_j(i, y^{(j)}_{-i}) \ne y^{(j)}_i\big] \le |B| \sum_{j=1}^r d_j.$$
- *Lower bound on total errors:* For each fixed $i \in [N]$, partition $B$ into equivalence classes $e \subseteq B$ sharing the same $w_{-i}$. Since $B$ is a rank-$k$ pseudo-cube, every class $e$ satisfies $|e| \ge k + 1$. Because $\hat{c}(i, w_{-i})$ depends only on $w_{-i}$, it outputs a single label tuple on all of $e$, matching at most $1$ element of $e$ and thus erring on at least $|e| - 1 \ge \frac{k}{k+1}|e|$ elements of $e$. Summing over all $e$ and all $i \in [N]$,
  $$\sum_{w \in B} \sum_{i=1}^N \mathbf{1}\big[\hat{c}(i, w_{-i}) \ne w_i\big] \ge \sum_{i=1}^N \sum_e \frac{k}{k+1}|e| = \frac{k}{k+1} N |B|.$$

Dividing both sides by $\frac{k}{k+1}|B| > 0$ gives $N \le \left(1 + \frac{1}{k}\right)\sum_{j=1}^r d_j$. Taking the supremum over $N$ yields Theorem 4. $\square$

---

## 7. Graph Dimension Direct Sums & Resolution of Open Question 2 (Theorem 5)

### Theorem 5 (Graph Dimension Direct Sums & Uniform Convergence Scaling)
Let $\Phi_d(N) := \sum_{t=0}^d \binom{N}{t}$ denote the Sauer–Shelah–Perles polynomial.

1. *(All-Ones Witness Lemma & Universal Explicit Upper Bound):* Let $\mathcal{C}_1, \dots, \mathcal{C}_r$ be arbitrary concept classes (over finite or infinite label spaces) with finite Graph dimensions $d_j := d_G(\mathcal{C}_j)$, and let $D := \sum_{j=1}^r d_j$ and $r_+ := |\{j \in [r] : d_j \ge 1\}|$. If $r_+ = 0$, then $d_G(\bigotimes_{j=1}^r \mathcal{C}_j) = 0$. If $r_+ \ge 1$, then every integer $N \le d_G(\bigotimes_{j=1}^r \mathcal{C}_j)$ satisfies
   $$2^N \le \prod_{j : d_j \ge 1} \Phi_{d_j}(N),$$
   and explicitly, with no hidden constants,
   $$d_G\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \le 2 D \log_2(3 r_+).$$

2. *(Strict Super-Additivity at $r = 2, d_G = 1$ & Exact Universal Maximum):* The 4-function binary class $\mathcal{C}_0 := \{010, 011, 101, 111\}$ on $\{1, 2, 3\}$ satisfies
   $$d_G(\mathcal{C}_0) = \mathrm{VC}(\mathcal{C}_0) = d_N(\mathcal{C}_0) = \mathrm{DS}_1(\mathcal{C}_0) = 1,$$
   $$d_N(\mathcal{C}_0^2) = \mathrm{DS}_1(\mathcal{C}_0^2) = 2, \qquad d_G(\mathcal{C}_0^2) = 3 > 2 d_G(\mathcal{C}_0), \qquad d_G(\mathcal{C}_0^3) \ge 4 > 3 d_G(\mathcal{C}_0).$$
   Moreover, across *all* concept classes $\mathcal{F}, \mathcal{G}$ (over arbitrary domains and label spaces) with $d_G(\mathcal{F}) = d_G(\mathcal{G}) = 1$,
   $$\max_{d_G(\mathcal{F}) = d_G(\mathcal{G}) = 1} d_G(\mathcal{F} \otimes \mathcal{G}) = 3.$$

3. *(Tight $\Theta(r d \log r)$ Scaling & Unbounded $\Theta(\log r)$ Separation from $d_N$ and $\mathrm{DS}_1$):* For every binary concept class $\mathcal{C} \subseteq \{0, 1\}^{\mathcal{X}}$ and every $r \ge 1$,
   $$d_G(\mathcal{C}^r) \ge \mathrm{VC}(\mathcal{C}^{\wedge r}),$$
   where $\mathcal{C}^{\wedge r} := \{c_1 \wedge \cdots \wedge c_r : c_j \in \mathcal{C}\}$. Consequently:
   - Taking $\mathcal{C} = \mathcal{H}_{d_0}$ (linear halfspaces in $\mathbb{R}^{d_0}$ for any $d_0 \ge 4$, so $d_G(\mathcal{H}_{d_0}) = d_0 + 1$), Csikós, Kupavskii & Mustafa (JMLR 2019, Theorem 1) yield for every $r \ge 2$:
     $$d_G(\mathcal{H}_{d_0}^r) = \Theta\big(r \cdot d_0 \cdot \log r\big),$$
     matching Part 1 up to a universal constant, whereas Theorems 3 and 4 simultaneously give $d_N(\mathcal{H}_{d_0}^r) = \Theta(r \cdot d_0)$ and $\mathrm{DS}_1(\mathcal{H}_{d_0}^r) = \Theta(r \cdot d_0)$ — an unbounded $\Theta(\log r)$ separation.
   - Already at $d = 2$, Eisenstat (IPL 2009) yields a binary class $\mathcal{C}$ with $d_G(\mathcal{C}) \le 2$ and $d_G(\mathcal{C}^r) = \Omega(r \log r)$.

4. *(Tight Resolution of Open Question 2 — Uniform Convergence Scaling & Three-Way Rate Hierarchy):* There exists a universal constant $C > 0$ such that for every concept class $\mathcal{C}$ with $1 \le d_G(\mathcal{C}) < \infty$ and all $r, n \ge 1$,
   $$\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}^r) \le C \min\left\{1,\; \sqrt{r \log_2(3 r)} \cdot \varepsilon_{\mathrm{UC}}(n \mid \mathcal{C})\right\}.$$
   This $\sqrt{r \log r}$ factor is asymptotically tight, and the single-instance asymptotic order of $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C})$ together with $r$ do not determine the asymptotic order of $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}^r)$: the three classes $\mathcal{C}_{\mathrm{const}} = \{0,1\}^{\{1\}}$ ($d_G = 1$), $\mathcal{C}_{\mathrm{cube}} = \{0,1\}^{[5]}$ ($d_G = 5$), and $\mathcal{H}_4$ ($d_G = 5$) all share the same single-instance asymptotic order $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}) = \Theta(\min\{1, n^{-1/2}\})$, yet for $n \ge c_0 r \log r$ their $r$-fold uniform convergence rates strictly separate across three regimes:
   $$\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}_{\mathrm{const}}^r) = \Theta\!\left(\frac{1}{\sqrt{n}}\right) \;\ll\; \varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}_{\mathrm{cube}}^r) = \Theta\!\left(\sqrt{\frac{r}{n}}\right) \;\ll\; \varepsilon_{\mathrm{UC}}(n \mid \mathcal{H}_4^r) = \Theta\!\left(\sqrt{\frac{r \log r}{n}}\right).$$

**Proof.**

*(Part 1 — All-Ones Witness Lemma & Explicit Bound)* If $r_+ = 0$, every $\mathcal{C}_j$ has $d_G(\mathcal{C}_j) = 0$, meaning $|\mathcal{C}_j| \le 1$; hence $|\bigotimes_j \mathcal{C}_j| \le 1$ and $d_G(\bigotimes_j \mathcal{C}_j) = 0$.

Now assume $r_+ \ge 1$, and let $S = \{(x_{i,1}, \dots, x_{i,r})\}_{i=1}^N \subseteq \prod_{j=1}^r \mathcal{X}_j$ be Graph-shattered by $\bigotimes_{j=1}^r \mathcal{C}_j$ with witness $((y_{i,1}, \dots, y_{i,r}))_{i=1}^N$. Because the all-ones pattern $(1, \dots, 1) \in \{0, 1\}^N$ must be realized, there exists $(c^*_1, \dots, c^*_r) \in \bigotimes_{j=1}^r \mathcal{C}_j$ such that
$$c^*_j(x_{i,j}) = y_{i,j} \qquad \text{for all } i \in [N],\; j \in [r].$$
Crucially, this forces $y_{i,j} = y_{i',j}$ whenever $x_{i,j} = x_{i',j}$. Define for each $j \in [r]$ the binary indicator class on $[N]$:
$$\mathcal{A}_j := \Big\{\big(\mathbf{1}[c_j(x_{1,j}) = c^*_j(x_{1,j})], \dots, \mathbf{1}[c_j(x_{N,j}) = c^*_j(x_{N,j})]\big) : c_j \in \mathcal{C}_j\Big\} \subseteq \{0, 1\}^N.$$
For any subset $I \subseteq [N]$ shattered by $\mathcal{A}_j$, the points $\{x_{i,j} : i \in I\}$ must be pairwise distinct (if $x_{i,j} = x_{i',j}$, then $\mathbf{1}[c_j(x_{i,j}) = c^*_j(x_{i,j})] = \mathbf{1}[c_j(x_{i',j}) = c^*_j(x_{i',j})]$ for every $c_j \in \mathcal{C}_j$) and are therefore Graph-shattered by $\mathcal{C}_j$ with witness $c^*_j$. Hence $\mathrm{VC}(\mathcal{A}_j) \le d_G(\mathcal{C}_j) = d_j$. By the Sauer–Shelah–Perles Lemma, $|\mathcal{A}_j| \le \Phi_{d_j}(N)$ (which equals $1$ whenever $d_j = 0$).

Since $\mathbf{1}[(c_1 \otimes \cdots \otimes c_r)(x_{i,1}, \dots, x_{i,r}) = (y_{i,1}, \dots, y_{i,r})] = \bigwedge_{j=1}^r \mathbf{1}[c_j(x_{i,j}) = c^*_j(x_{i,j})]$, Graph-shattering of $S$ means $\bigwedge_{j=1}^r \mathcal{A}_j = \{0, 1\}^N$. Counting yields
$$2^N = \left|\bigwedge_{j=1}^r \mathcal{A}_j\right| \le \prod_{j=1}^r |\mathcal{A}_j| \le \prod_{j : d_j \ge 1} \Phi_{d_j}(N).$$

To extract the explicit closed-form bound $N \le 2 D \log_2(3 r_+)$: if $N < \max_j d_j$, then $N < D < 2 D \log_2(3 r_+)$ trivially (since $2 \log_2 3 > 3$). Otherwise $N \ge d_j \ge 1$ for every $j$ with $d_j \ge 1$. For any integers $N \ge d \ge 1$,
$$\left(\frac{d}{N}\right)^d \Phi_d(N) = \sum_{t=0}^d \binom{N}{t} \left(\frac{d}{N}\right)^d \le \sum_{t=0}^d \binom{N}{t} \left(\frac{d}{N}\right)^t \le \left(1 + \frac{d}{N}\right)^N < e^d \implies \Phi_d(N) < \left(\frac{e N}{d}\right)^d.$$
Taking the product over the $r_+$ active indices $J_1 := \{j \in [r] : d_j \ge 1\}$ gives
$$2^N \le (e N)^D \prod_{j \in J_1} d_j^{-d_j}.$$
By Jensen's inequality on the convex function $t \mapsto t \ln t$ applied to $\{d_j\}_{j \in J_1}$ (whose mean is $D / r_+$),
$$\sum_{j \in J_1} d_j \ln d_j \ge r_+ \cdot \frac{D}{r_+} \ln\!\left(\frac{D}{r_+}\right) = D \ln\!\left(\frac{D}{r_+}\right) \implies \prod_{j \in J_1} d_j^{-d_j} \le \left(\frac{r_+}{D}\right)^D.$$
Hence $2^N \le \left(\frac{e r_+ N}{D}\right)^D$. Setting $x := N / D > 0$ and taking natural logarithms,
$$x \ln 2 \le 1 + \ln r_+ + \ln x.$$
Applying the tangent inequality $\ln u \le u - 1$ at $u = \frac{\ln 2}{2} x$ gives $\ln x = \ln\!\left(\frac{2}{\ln 2}\right) + \ln u \le \ln\!\left(\frac{2}{\ln 2}\right) + \frac{\ln 2}{2} x - 1$. Substituting this into the previous inequality cancels the $+1$ and $-1$:
$$x \ln 2 \le \ln\!\left(\frac{2 r_+}{\ln 2}\right) + \frac{\ln 2}{2} x \implies x \le 2 \log_2\!\left(\frac{2 r_+}{\ln 2}\right).$$
Finally, from the Taylor tail $e = \sum_{m=0}^{\infty} \frac{1}{m!} < \sum_{m=0}^{9} \frac{1}{m!} + \frac{11}{10 \cdot 10!} < \frac{272}{100}$, we have $e^2 < \frac{73984}{10000} < 8 = 2^3$, hence $\ln 2 > \frac{2}{3}$ and $\frac{2}{\ln 2} < 3$. Therefore $x < 2 \log_2(3 r_+)$, i.e. $N \le 2 D \log_2(3 r_+)$.

*(Part 2 — Exact Super-Additivity & Universal Maximum $3$ for $d_G = 1$)*
For $\mathcal{C}_0 = \{010, 011, 101, 111\}$ on $\{1, 2, 3\}$:
- Every pair of coordinates omits at least one binary pattern (`00` on $\{1,2\}$, `10` on $\{1,3\}$, `00` on $\{2,3\}$), so $\mathrm{VC}(\mathcal{C}_0) = d_G(\mathcal{C}_0) = d_N(\mathcal{C}_0) = \mathrm{DS}_1(\mathcal{C}_0) = 1$.
- On $\mathcal{C}_0^2$ over $\{1,2,3\}^2$, consider the 3-point set $S = ((1, 1), (2, 3), (3, 2))$ with witness $((1,1), (1,1), (1,1))$. The indicator vectors on $S$ are $a \wedge \pi(b)$ where $\pi$ swaps coordinates $2$ and $3$, yielding $\mathcal{A} = \{010, 011, 101, 111\}$ and $\mathcal{B} = \{001, 011, 110, 111\}$, whose pairwise coordinatewise AND is:
  - $111 \wedge 111 = 111$, $011 \wedge 111 = 011$, $101 \wedge 111 = 101$, $111 \wedge 110 = 110$,
  - $010 \wedge 111 = 010$, $111 \wedge 001 = 001$, $101 \wedge 110 = 100$, $010 \wedge 001 = 000$.
  All $8 = 2^3$ patterns are achieved, so $d_G(\mathcal{C}_0^2) \ge 3$. Meanwhile, $d_N(\mathcal{C}_0^2) \le 2 d_N(\mathcal{C}_0) = 2$ (HMW24 Prop. 1), Theorem 4 gives $\mathrm{DS}_1(\mathcal{C}_0^2) \le (1 + 1)(1 + 1) = 4$, and exhaustive verification over all $\binom{9}{3}$ triples certifies the exact value $\mathrm{DS}_1(\mathcal{C}_0^2) = 2$. Similarly, on $\mathcal{C}_0^3$, the 4-point set $((1,1,1), (1,1,2), (1,2,3), (2,3,3))$ with all-$1$ witness realizes all $16 = 2^4$ patterns, so $d_G(\mathcal{C}_0^3) \ge 4 > 3$.
- *Proof of $\max_{d_G(\mathcal{F}) = d_G(\mathcal{G}) = 1} d_G(\mathcal{F} \otimes \mathcal{G}) = 3$:* Suppose for contradiction that some classes $\mathcal{F}, \mathcal{G}$ (over arbitrary domains and label spaces) with $d_G(\mathcal{F}) = d_G(\mathcal{G}) = 1$ Graph-shatter a set $S$ of size $4$. By Part 1 (All-Ones Witness Lemma), there exist binary sets $\mathcal{A}, \mathcal{B} \subseteq \{0, 1\}^4$ containing $(1, 1, 1, 1)$ with $\mathrm{VC}(\mathcal{A}) \le 1$, $\mathrm{VC}(\mathcal{B}) \le 1$, and $\mathcal{A} \wedge \mathcal{B} = \{0, 1\}^4$. By the Sauer–Shelah–Perles Lemma, $|\mathcal{A}| \le \Phi_1(4) = 5$ and $|\mathcal{B}| \le 5$; since $|\mathcal{A}||\mathcal{B}| \ge 16$, both $|\mathcal{A}|, |\mathcal{B}| \in \{4, 5\}$. Exhaustive zero-float verification over all $\binom{15}{3} + \binom{15}{4} = 1820$ candidate subsets of $\{0, 1\}^4$ containing `1111` (in `verify.py`) certifies that there are exactly $212$ size-$4$ and $125$ size-$5$ sets with $\mathrm{VC} \le 1$, every size-$4$ set is contained in at least one of the $125$ size-$5$ maximal sets (in bijection with the $5^3 = 125$ labeled rooted trees on $5$ vertices), and for all $\binom{125 + 1}{2} = 7875$ unordered pairs $(\mathcal{A}, \mathcal{B})$ of maximal sets, $|\mathcal{A} \wedge \mathcal{B}| \le 14 < 16$ (with exact maximum $14$). Contradiction! Hence $d_G(\mathcal{F} \otimes \mathcal{G}) \le 3$, and equality is attained by $\mathcal{C}_0 \otimes \mathcal{C}_0$.

*(Part 3 — Diagonal Embedding & Super-Linear Lower Bound)* Let $\mathcal{C} \subseteq \{0, 1\}^{\mathcal{X}}$, and suppose $X_0 = \{x_1, \dots, x_N\} \subseteq \mathcal{X}$ is shattered by $\mathcal{C}^{\wedge r}$. On the diagonal set $S := \{(x_i, x_i, \dots, x_i) : i \in [N]\} \subseteq \mathcal{X}^r$ with witness $((1, \dots, 1), \dots, (1, \dots, 1))$, for every $(c_1, \dots, c_r) \in \mathcal{C}^r$ we have
$$\mathbf{1}\big[(c_1 \otimes \cdots \otimes c_r)(x_i, \dots, x_i) = (1, \dots, 1)\big] = \bigwedge_{j=1}^r c_j(x_i).$$
Thus $\mathcal{C}^r$ Graph-shatters $S$, proving $d_G(\mathcal{C}^r) \ge \mathrm{VC}(\mathcal{C}^{\wedge r})$. Applying Csikós, Kupavskii & Mustafa (JMLR 2019, Theorem 1) to halfspaces $\mathcal{H}_{d_0}$ ($d_0 \ge 4$) yields (as a weaker closed-form consequence of their construction) $d_G(\mathcal{H}_{d_0}^r) \ge \mathrm{VC}(\mathcal{H}_{d_0}^{\wedge r}) \ge \lfloor d_0/2 \rfloor (\lfloor \log_2 r \rfloor + 3) 2^{\lfloor \log_2 r \rfloor - 2} = \Omega(r d_0 \log r)$, matching Part 1's $2 r (d_0 + 1) \log_2(3 r)$ upper bound up to a universal constant. Meanwhile, restricting $\mathcal{H}_{d_0}$ to a VC-shattered binary cube $\{0,1\}^{[d_0 + 1]}$ and applying the star-slice construction of Theorem 3(2) (together with HMW24 Prop. 1) gives $r d_0 \le d_N(\mathcal{H}_{d_0}^r) \le r(d_0 + 1)$, and Theorem 3(2) + Theorem 4 give $r d_0 \le \mathrm{DS}_1(\mathcal{H}_{d_0}^r) \le 2 r (d_0 + 1)$. For $d = 2$, Eisenstat (IPL 2009) provides a binary class $\mathcal{C}$ with $\mathrm{VC}(\mathcal{C}) \le 2$ and $\mathrm{VC}(\mathcal{C}^{\wedge r}) = \Omega(r \log r)$ (passing to complements via De Morgan's law).

*(Part 4 — Open Question 2: Uniform Convergence Scaling & Three-Way Hierarchy)* By Daniely, Sabato, Ben-David & Shalev-Shwartz (COLT 2011; JMLR 2015, cited as Theorem 12 of Hanneke, Moran & Waknine, arXiv:2403.10889v3), there exist universal constants $0 < c_1 \le c_2 < \infty$ such that for every concept class $\mathcal{H}$ with $1 \le d_G(\mathcal{H}) < \infty$ and every $n \ge 1$,
$$c_1 \min\left\{1,\, \sqrt{\frac{d_G(\mathcal{H})}{n}}\right\} \le \varepsilon_{\mathrm{UC}}(n \mid \mathcal{H}) \le c_2 \min\left\{1,\, \sqrt{\frac{d_G(\mathcal{H})}{n}}\right\}.$$
Let $d := d_G(\mathcal{C}) \ge 1$. By Part 1, $d_G(\mathcal{C}^r) \le 2 r d \log_2(3 r)$.
- If $d \le n$, then $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}) \ge c_1 \sqrt{d / n}$, so
  $$\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}^r) \le c_2 \min\left\{1,\, \sqrt{\frac{2 r d \log_2(3 r)}{n}}\right\} \le \max\!\left\{c_2,\, \frac{\sqrt{2}\, c_2}{c_1}\right\} \min\left\{1,\, \sqrt{r \log_2(3 r)} \cdot \varepsilon_{\mathrm{UC}}(n \mid \mathcal{C})\right\}.$$
- If $d > n$, then $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}) \ge c_1$, so $\sqrt{r \log_2(3 r)} \cdot \varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}) \ge c_1$, and taking $C := \max\{c_2 / c_1,\, \sqrt{2}\, c_2 / c_1\} = \sqrt{2}\, c_2 / c_1$ ensures $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}^r) \le c_2 \le C \min\{1, \sqrt{r \log_2(3r)} \cdot \varepsilon_{\mathrm{UC}}(n \mid \mathcal{C})\}$ in all regimes!

For the three-way rate separation (with the separation between the first two finite-class regimes also following from the finite-class collision dichotomy of Zenodo `10.5281/zenodo.21881508`):
1. $\mathcal{C}_{\mathrm{const}} = \{0, 1\}^{\{1\}}$ has $d_G(\mathcal{C}_{\mathrm{const}}) = 1$, and $|\mathcal{X}^r| = 1$ forces $d_G(\mathcal{C}_{\mathrm{const}}^r) = 1$, so $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}_{\mathrm{const}}^r) = \Theta(\min\{1, n^{-1/2}\})$.
2. $\mathcal{C}_{\mathrm{cube}} = \{0, 1\}^{[5]}$ has $d_G(\mathcal{C}_{\mathrm{cube}}) = 5$. Because $|\mathcal{C}_{\mathrm{cube}}^r| = 32^r = 2^{5r}$, every Graph-shattered set $S$ satisfies $2^{|S|} \le 2^{5r}$, so $d_G(\mathcal{C}_{\mathrm{cube}}^r) \le 5 r$; meanwhile $d_G(\mathcal{C}_{\mathrm{cube}}^r) \ge d_N(\mathcal{C}_{\mathrm{cube}}^r) = 4 r$ by Theorem 3(1). Thus $d_G(\mathcal{C}_{\mathrm{cube}}^r) = \Theta(r)$ and $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{C}_{\mathrm{cube}}^r) = \Theta(\min\{1, \sqrt{r/n}\})$.
3. $\mathcal{H}_4$ (halfspaces in $\mathbb{R}^4$) has $d_G(\mathcal{H}_4) = 5$ and $d_G(\mathcal{H}_4^r) = \Theta(r \log r)$ by Part 3, yielding $\varepsilon_{\mathrm{UC}}(n \mid \mathcal{H}_4^r) = \Theta(\min\{1, \sqrt{(r \log r)/n}\})$.

All three classes share the same single-instance uniform convergence asymptotic order $\Theta(\min\{1, n^{-1/2}\})$ (and $\mathcal{C}_{\mathrm{cube}}$ and $\mathcal{H}_4$ even share identical $d_G = 5$), yet their $r$-fold uniform convergence rates strictly separate across $1 \ll \sqrt{r} \ll \sqrt{r \log r}$. $\square$

---

## 8. Scope of Verification & Open Problems Remaining

| Claim / Result | Proof Status | Exact Zero-Float Verification in `verify.py` | External Theorems Used |
| --- | --- | --- | --- |
| **Lemma 1 & Theorem 1** ($\mathrm{DS}_{(k+1)(k'+1)-1}(\mathcal{F}\otimes\mathcal{G}) \ge \min(\mathrm{DS}_k, \mathrm{DS}_{k'})$, single-factor embeddings, rank sharpness) | Complete all-parameter analytic proof | Constructive verification on non-product (parity/Latin-style) and full pseudo-cubes for $(k, k') \in \{(1,1),(1,2),(2,2),(2,3)\}$, slicing check, and exact sharpness check | None (100% self-contained) |
| **Theorem 2** (Open Question 4: $K(\mathcal{C}_1 \otimes \mathcal{C}_2) = K(\mathcal{C}_1) \cdot K(\mathcal{C}_2)$) | Complete all-parameter analytic proof (all non-empty classes over non-empty domains) | Finite-case verification of list cardinalities and finite ranks ($k_1, k_2 \ge 1$) | Charikar & Pabbaraju (STOC 2023) characterization $\mathcal{C}$ is $k$-list learnable $\iff \mathrm{DS}_k(\mathcal{C}) < \infty$ |
| **Theorem 3** (Refutation of HMW24 Prop. 3(2); exact $d_N, \mathrm{DS}_1, \mathrm{DS}_{\min k_j}$ on $\bigotimes [k_j+1]^{[d_j]}$; repaired $r$-fold bound; full $d_N$ spectrum $\{n+m-2, n+m-1, n+m\}$) | Complete all-parameter analytic proof | Exhaustive exact verification on grids $2\times 2, 2\times 3, 3\times 3, 2\times 2\times 2$, repaired $r$-fold star-slice construction, and full $d_N$ spectrum for $(n,m) \in \{(2,2),(2,3)\}$ | None (100% self-contained) |
| **Theorem 4 & Multiclass Corollary** ($\mathrm{DS}_k(\bigotimes \mathcal{C}_j) \le (1 + 1/k)\sum \mathrm{VC}(\mathcal{C}_j)$ for binary classes; $\le (1+1/k)\sum \mathrm{DS}_1(\mathcal{C}_j)$ for total multiclass factors) | Complete all-parameter analytic proof | Exhaustive verification of all $16$ shift-square cases in Step 1, explicit shifting & Hall-matching orientation verification on finite binary classes, and exact $\mathrm{DS}_k$ bound checks | Binary case 100% self-contained; multiclass corollary uses Pabbaraju (`arXiv:2604.24749v5`, Thm. 1 & Lemma A.1) |
| **Theorem 5(a)** (All-Ones Witness Lemma, $2^N \le \prod \Phi_{d_j}(N)$, $d_G(\bigotimes \mathcal{C}_j) \le 2 D \log_2(3 r_+)$) | Complete all-parameter analytic proof | Exact rational Taylor certificate of $e < 272/100 \implies e^2 < 8 \implies 2/\ln 2 < 3$, plus exact integer Sauer–Shelah checks across grids of $(r, d_j)$ | None (100% self-contained) |
| **Theorem 5(b)** ($d_G(\mathcal{C}_0) = 1$, $d_G(\mathcal{C}_0^2) = 3$, $d_G(\mathcal{C}_0^3) \ge 4$; universal $\max_{d_G(\mathcal{F})=d_G(\mathcal{G})=1} d_G(\mathcal{F}\otimes\mathcal{G}) = 3$) | Analytic reduction (All-Ones Witness + Sauer–Shelah) + exhaustive finite certification over all $125$ maximal $\mathrm{VC}\le 1$ classes on $[4]$ | Exhaustive exact verification of $d_N, \mathrm{DS}_1, d_G$ of $\mathcal{C}_0, \mathcal{C}_0^2$, 4-point shattering witness for $\mathcal{C}_0^3$, and exhaustive check of all $212$ size-$4$ and $125$ size-$5$ $\mathrm{VC}\le 1$ classes ($\binom{126}{2} = 7875$ pairs) | None |
| **Theorem 5(c)–(d)** (Open Question 2: $\Theta(r d \log r)$ Graph dimension, $\Theta(\sqrt{r \log r})$ worst-case $\varepsilon_{\mathrm{UC}}$ blowup & three-way separation) | Analytic bridge ($d_G(\mathcal{C}^r) \ge \mathrm{VC}(\mathcal{C}^{\wedge r})$) + published geometric lower bounds & ERM characterization | Exact zero-float verification of the weaker closed-form consequence $\lfloor d_0/2 \rfloor (\lfloor \log_2 r \rfloor + 3) 2^{\lfloor \log_2 r \rfloor - 2}$ of CKM19 Thm. 1 across powers $r = 2^m$ ($m \in \{2, \dots, 12\}$), exceeding $r(d_0+1)$ for $m \in \{8, \dots, 12\}$ ($d_0 = 4$) and $m \in \{7, \dots, 12\}$ ($d_0 \in \{6, 8\}$), and remaining below Theorem 5(a)'s $2 r (d_0 + 1) \log_2(3r)$ | Csikós, Kupavskii & Mustafa (JMLR 2019, Thm. 1); Eisenstat (IPL 2009); Daniely et al. (COLT 2011 / JMLR 2015) |

### Scope Qualifications & Open Problems Remaining in Hanneke, Moran & Waknine (COLT 2024)
- **Open Question 1** (fixed-marginal realizable PAC curves $\varepsilon(n \mid \mathcal{D}^r, \mathcal{C}^r)$) and the unnumbered distribution-free realizable PAC learning-curve question remain open in general (partially studied for 1-D thresholds in Zenodo `10.5281/zenodo.22823904` and for finite classes in Zenodo `10.5281/zenodo.21881508`).
- **Open Question 3** (agnostic direct-sum curves) was recently separated by More, Das & Gupta (`arXiv:2608.06951`, August 2026) and analyzed for finite classes in Zenodo `10.5281/zenodo.21881508` (August 2026), which also noted that constant binary functions refute Proposition 2 (Littlestone additivity).
- **Open Question 5** (minimal list-compressibility size under direct sums) remains open.
- **Multiclass upper bound for $\mathrm{DS}_k(\bigotimes_j \mathcal{C}_j)$ (Open Question 6 — Unconditional Multiclass Corollary):** Theorem 4 proves the self-contained linear upper bound $\mathrm{DS}_k(\bigotimes_j \mathcal{C}_j) \le (1 + 1/k) \sum_j \mathrm{VC}(\mathcal{C}_j)$ for binary classes using 1-inclusion orientations of maximum out-degree $\le \mathrm{VC}$. Applying Pabbaraju (`arXiv:2604.24749v5`, Theorem 1 & Lemma A.1)—which establishes unconditional 1-inclusion orientations of maximum out-degree at most $\mathrm{DS}_1$ for every finite total multiclass concept class—to the finite coordinate projections of the product witness, the exact same fiber-counting argument in Theorem 4 immediately yields **unconditionally**
  $$\mathrm{DS}_k\!\left(\bigotimes_{j=1}^r \mathcal{C}_j\right) \le \left(1 + \frac{1}{k}\right)\sum_{j=1}^r \mathrm{DS}_1(\mathcal{C}_j)$$
  for all total multiclass factors $\mathcal{C}_1, \dots, \mathcal{C}_r$. Whether the sharper constant-$1$ bound $\mathrm{DS}_1(\mathcal{F} \otimes \mathcal{G}) \le \mathrm{DS}_1(\mathcal{F}) + \mathrm{DS}_1(\mathcal{G})$ (or an upper bound in terms of $\sum_j \mathrm{DS}_k(\mathcal{C}_j)$ for $k \ge 2$) holds remains an open question.

---

## 9. References

1. A. Blumer, A. Ehrenfeucht, D. Haussler, and M. K. Warmuth. *Learnability and the Vapnik–Chervonenkis dimension.* Journal of the ACM, 36(4):929–965, 1989.
2. N. Brukhim, D. Carmon, I. Dinur, S. Moran, and A. Yehudayoff. *A characterization of multiclass learnability.* In Proceedings of the 63rd Annual IEEE Symposium on Foundations of Computer Science (FOCS 2022), pp. 943–955, 2022.
3. M. Charikar and C. Pabbaraju. *A characterization of list learnability.* In Proceedings of the 55th Annual ACM Symposium on Theory of Computing (STOC 2023), pp. 1713–1726, 2023. (arXiv:2211.04956)
4. M. Csikós, A. Kupavskii, and N. H. Mustafa. *Optimal bounds on the VC-dimension.* Journal of Machine Learning Research, 20(81):1–8, 2019. (arXiv:1807.07924)
5. A. Daniely, S. Sabato, S. Ben-David, and S. Shalev-Shwartz. *Multiclass learnability and the ERM principle.* In Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011), PMLR Vol. 19, pp. 207–232, 2011; full version in Journal of Machine Learning Research, 16:2377–2404, 2015.
6. A. Daniely and S. Shalev-Shwartz. *Optimal learners for multiclass problems.* In Proceedings of the 27th Conference on Learning Theory (COLT 2014), PMLR Vol. 35, pp. 287–316, 2014.
7. D. Eisenstat. *$k$-fold unions of low-dimensional concept classes.* Information Processing Letters, 109(23–24):1232–1234, 2009.
8. D. Eisenstat and D. Angluin. *The VC dimension of $k$-fold union.* Information Processing Letters, 101(5):181–184, 2007.
9. S. L. Hakimi. *On the degrees of the vertices of a directed graph.* Journal of the Franklin Institute, 279(4):290–308, 1965.
10. S. Hanneke, S. Moran, and T. Waknine. *List sample compression and uniform convergence.* In Proceedings of Thirty Seventh Conference on Learning Theory (COLT 2024), PMLR Vol. 247, pp. 2308–2359, 2024. (arXiv:2403.10889v3, revised 21 March 2026)
11. S. Hanneke, S. Moran, and T. Waknine. *Open problem: Direct sums in learning theory.* In Proceedings of Thirty Seventh Conference on Learning Theory (COLT 2024), PMLR Vol. 247, pp. 5325–5329, 2024.
12. D. Haussler. *Sphere packing numbers for subsets of the Boolean $n$-cube with bounded Vapnik–Chervonenkis dimension.* Journal of Combinatorial Theory, Series A, 69(2):217–232, 1995.
13. D. Haussler, N. Littlestone, and M. K. Warmuth. *Predicting $\{0, 1\}$-functions on randomly drawn points.* Information and Computation, 115(2):248–292, 1994.
14. R. Holzman, S. Moran, and A. Shlimovich. *Uniform laws of large numbers in product spaces.* COLT 2026 / arXiv:2603.24493, 2026.
15. M. More, A. Das, and D. Gupta. *A rate separation for agnostic direct sums.* arXiv:2608.06951v1, 7 August 2026.
16. B. K. Natarajan. *On learning sets and functions.* Machine Learning, 4(1):67–97, 1989. (`10.1023/A:1022605311895`)
17. C. Pabbaraju. *The optimal sample complexity of multiclass and list learning.* arXiv:2604.24749v5, 2026.
18. Zenodo deposit `10.5281/zenodo.21881508`. *Collisions govern direct-sum learning.* 11 August 2026.
19. Zenodo deposit `10.5281/zenodo.22823904`. *The product-model 1-D threshold direct sum is exactly linear: joint = separate PAC sample complexity.* 18 September 2026.
