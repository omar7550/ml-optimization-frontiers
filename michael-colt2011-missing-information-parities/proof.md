# Improper Consistent Learnability of Parities Under Arbitrary Missing Information: Resolution of Problem 6 of Michael (COLT 2011) for Parities

## 1. Official Open Problem Statement and Citation

- **Paper:** Loizos Michael, *"Missing Information Impediments to Learnability"*, Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011), *JMLR: Workshop and Conference Proceedings* (PMLR), Volume 19, pages 825–827, 2011. Editors: Sham M. Kakade and Ulrike von Luxburg.
- **Official PMLR Landing Page:** `https://proceedings.mlr.press/v19/michael11a.html`
- **Official PMLR PDF:** `https://proceedings.mlr.press/v19/michael11a/michael11a.pdf`

### Verbatim Definitions and Open Problem Statement (Michael, COLT 2011, pp. 825–827)

Examples are boolean vectors $\mathrm{exm} \in \{0,1\}^n$ drawn from an unknown probability distribution $D$ over $\{0,1\}^n$, labeled by an unknown target function $f \in \mathcal{C}$. A *masking process* is a stochastic map $\mathrm{mask} : \{0,1\}^n \to \{0,1,*\}^n$ such that whenever $\mathrm{obs}$ is drawn from $\mathrm{mask}(\mathrm{exm})$, $\mathrm{obs}[i] \in \{\mathrm{exm}[i], *\}$ for every $i \in \{1,\dots,n\}$; such an $\mathrm{obs}$ is said to *mask* $\mathrm{exm}$. The oracle $\mathrm{sense}(D; f; \mathrm{mask})$ draws $\mathrm{exm} \sim D$, draws $\mathrm{obs} \sim \mathrm{mask}(\mathrm{exm})$, and returns $(\mathrm{obs}, f(\mathrm{exm}))$.

For any boolean hypothesis $h : \{0,1\}^n \to \{0,1\}$ and any observation $\mathrm{obs} \in \{0,1,*\}^n$, let
$$C(\mathrm{obs}) := \{x \in \{0,1\}^n : \forall i \in \{1,\dots,n\},\ \mathrm{obs}[i] \neq * \implies x[i] = \mathrm{obs}[i]\}$$
denote the subcube of examples masked by $\mathrm{obs}$. The evaluation $h(\mathrm{obs})$ is *undefined* (written $h(\mathrm{obs}) = \bot$; $h$ *abstains*) if $h$ is not constant across $C(\mathrm{obs})$, and equals that constant value otherwise. Hypothesis $h$ has a *consistency conflict* with $(\mathrm{obs}, y)$ if $h(\mathrm{obs}) \neq \bot$ and $h(\mathrm{obs}) \neq y$. Hypothesis $h$ is *$\varepsilon$-inconsistent* with respect to $\mathrm{sense}(D; f; \mathrm{mask})$ if
$$\Pr_{(\mathrm{obs}, y) \sim \mathrm{sense}(D; f; \mathrm{mask})}\!\bigl[h(\mathrm{obs}) \neq \bot \ \wedge\ h(\mathrm{obs}) \neq y\bigr] \le \varepsilon.$$

> **Definition 1 (Michael, COLT 2011, p. 826, verbatim):** *"A concept class $\mathcal{C}$ is consistently learnable by a hypothesis class $\mathcal{H}$ if there exists an algorithm $L$ such that for every natural number $n$, every probability distribution $D$ over $\{0,1\}^n$, every target function $f \in \mathcal{C}$ over $n$ attributes, every masking process $\mathrm{mask}$ over $n$ attributes, and every pair of real numbers $\delta, \varepsilon \in (0,1]$, algorithm $L$ is such that: given the parameters $n, \mathcal{C}, \mathcal{H}, \delta, \varepsilon$ as input, and given access to the oracle $\mathrm{sense}(D; f; \mathrm{mask})$, algorithm $L$ runs in time polynomial in $n, 1/\delta, 1/\varepsilon$, and the size of $f$, and returns, with probability at least $1-\delta$, a hypothesis $h \in \mathcal{H}$ that is $\varepsilon$-inconsistent w.r.t. $\mathrm{sense}(D; f; \mathrm{mask})$."*

> **Theorem 5 (Michael, COLT 2011, p. 827, verbatim):** *"The concept class $\mathcal{C}$ that comprises either parities or monotone-term 1-decision lists is not consistently learnable by the hypothesis class $\mathcal{H} = \mathcal{C}$, unless $\mathrm{RP} = \mathrm{NP}$."* (Holds even when at most three attributes are masked in each observation.)

> **Problem 6 (Michael, COLT 2011, p. 827, verbatim):** *"Is the concept class $\mathcal{C}$ that comprises either parities or monotone-term 1-decision lists consistently learnable by a hypothesis class $\mathcal{H}$ that differs from $\mathcal{C}$?"*

### Summary of Main Results and Honest Scope

In this note we **completely and affirmatively resolve Problem 6 of Michael (COLT 2011) for the concept class of parities** (both homogeneous and affine parities over $\mathbb{F}_2^n$), establishing a sharp proper-vs.-improper separation under $\mathrm{RP} \neq \mathrm{NP}$:

1. **Theorem 1 (Affirmative Resolution of Problem 6 for Parities):** The concept class $\mathcal{C}_{\mathrm{PAR}}$ of all affine parities $f(x) = a_0 \oplus \langle a, x \rangle \pmod 2$ on $\{0,1\}^n$ is consistently learnable in polynomial time by the improper hypothesis class $\mathcal{H}_{\mathrm{aff\text{-}par}}$ of *affine-subspace-guarded parities*, under **arbitrary** distributions $D$ and **arbitrary** fixed example-dependent stochastic masking processes $\mathrm{mask}$ (including deterministic masks and observations with all attributes hidden). Every $h \in \mathcal{H}_{\mathrm{aff\text{-}par}}$ has an $O(n^2)$-gate boolean circuit representation and is **exactly evaluatable on partial observations in $O(n^3)$ deterministic time** (Lemma 1). Moreover, our learner satisfies a **tight deterministic online mistake bound of at most $n + 1$ consistency conflicts** ($n$ for homogeneous parities) against any adaptive adversary consistent with a single target (Theorem 1a), yielding a consistent PAC learner with at most $(n+2)\lceil \frac{1}{\varepsilon} \ln(\frac{n+2}{\delta}) \rceil$ oracle queries and $O(\frac{n^4}{\varepsilon} \log\frac{n+2}{\delta})$ runtime (Theorem 1b).
2. **Corollary 1 (Proper vs. Improper Separation):** Combined with Theorem 5 of Michael (2010; COLT 2011), assuming $\mathrm{RP} \neq \mathrm{NP}$, parities are *not* properly consistently learnable even with $\le 3$ masked bits per observation, yet *are* improperly consistently learnable with unbounded masking by an $O(n^3)$-evaluatable hypothesis class.
3. **Theorem 2 (Exact Uniqueness of the Parity Guard and Hyperplane Characterization):** We prove that the full parity $p_{\mathrm{full}}(x) = \bigoplus_{i=1}^n x_i$ (and its complement $1 \oplus p_{\mathrm{full}}$) are the *only* boolean functions on $\{0,1\}^n$ that abstain on every 1-star observation, and that for any nonempty proper affine subspace $W \subsetneq C(\mathrm{obs})$ of a $k$-cube ($k \ge 1$), the complement $C(\mathrm{obs}) \setminus W$ is an independent set in the $k$-cube graph if and only if $\dim(W) = k - 1$ and the direction space of $W$ is the even-parity hyperplane $E_K$.
4. **Theorem 3 (Sharp Algebraic Degree Barrier at Degree 2):** We prove via an explicit minimal counterexample at $n = 2, k = 2$ ($f(x_1, x_2) = 1 \oplus x_1 \oplus x_1 x_2$) and a second counterexample at $n = 3, k = 3$ ($f(x_1, x_2, x_3) = 1 \oplus x_1 \oplus x_1 x_2 \oplus x_1 x_3$) that the sound partial-observation inference mechanism of Lemma 2 strictly fails already for degree-2 $\mathbb{F}_2$-polynomials under the defined $p_{\mathrm{full}}$-guarded hypothesis class $\mathcal{H}_{\mathrm{aff\text{-}par}}$.

**Honest Scope and Remaining Open Questions:** Problem 6 for *monotone-term 1-decision lists*, as well as Problem 3 (*2-CNFs*) and Problem 4 (*3-CNFs*) of Michael (COLT 2011), are outside the scope of this note and are not claimed to be resolved here (note that Michael's IJCAI 2007 Corollary 4.5 asserted a $k$-CNF result, and Michael's COLT 2011 paper explicitly identified an obstruction in that reduction). Related missing-bit extension problems (Boros, Ibaraki & Makino, 1999) and statistical-query parity results (Blum et al., 1994) address different learning criteria from Problem 6. Across our Step 0 literature sweep (PMLR, arXiv, Zenodo, OpenReview, OpenAlex, ECCC, rStation, Evidence Press, and major venues through late November 2026), we found no prior resolution of Problem 6 for parities (noting that Michael's full 2008 PhD thesis and 2010 *Artificial Intelligence* journal article text were not directly accessible during the sweep).

---

## 2. Preliminaries and the Hypothesis Class $\mathcal{H}_{\mathrm{aff\text{-}par}}$

Identify $\{0,1\}^n$ with the $n$-dimensional vector space $\mathbb{F}_2^n$ over $\mathbb{F}_2 = \{0,1\}$, writing $\oplus$ for bitwise addition modulo $2$, $e_i \in \mathbb{F}_2^n$ for the $i$-th standard basis vector ($i \in \{1,\dots,n\}$), and $\langle u, v \rangle = \bigoplus_{i=1}^n u_i v_i \in \mathbb{F}_2$. For $x \in \mathbb{F}_2^n$, let $|x| = \sum_{i=1}^n x_i \in \{0,\dots,n\}$ be its Hamming weight, and define the *full parity* function
$$p_{\mathrm{full}}(x) := \bigoplus_{i=1}^n x_i = |x| \bmod 2.$$

Let $\mathcal{C}_{\mathrm{PAR}}$ be the concept class of all *affine parities* on $\{0,1\}^n$:
$$\mathcal{C}_{\mathrm{PAR}} := \bigl\{ f_{a_0, a}(x) = a_0 \oplus \langle a, x \rangle : a_0 \in \mathbb{F}_2,\ a \in \mathbb{F}_2^n \bigr\}.$$
The class of *homogeneous parities* $\mathcal{C}_{\mathrm{PAR}}^0 = \{f_{0, a} : a \in \mathbb{F}_2^n\}$ is a subset of $\mathcal{C}_{\mathrm{PAR}}$.

An *affine subspace* $A \subseteq \mathbb{F}_2^n$ is either the empty set $\emptyset$ (with convention $\dim(\emptyset) = -1$), or a coset $A = u_0 \oplus D(A)$ where $u_0 \in \mathbb{F}_2^n$ and $D(A) \subseteq \mathbb{F}_2^n$ is a linear subspace of dimension $d = \dim(A) \in \{0, 1, \dots, n\}$. Note that any nonempty affine subspace $A$ is uniquely determined by $D(A) = \{x \oplus y : x, y \in A\}$ and any single element $u_0 \in A$. For any subset $S \subseteq \mathbb{F}_2^n$, its *affine hull* $\mathrm{aff}(S)$ is the smallest affine subspace containing $S$; in particular, if $A$ is a nonempty affine subspace and $x_{\mathrm{new}} \notin A$, then
$$\mathrm{aff}(A \cup \{x_{\mathrm{new}}\}) = u_0 \oplus \mathrm{span}_{\mathbb{F}_2}\bigl(D(A) \cup \{x_{\mathrm{new}} \oplus u_0\}\bigr),$$
which has dimension $\dim(A) + 1$.

### Definition of the Improper Hypothesis Class $\mathcal{H}_{\mathrm{aff\text{-}par}}$

For any affine subspace $A \subseteq \mathbb{F}_2^n$ (possibly $A = \emptyset$) and any affine-linear functional $\ell(x) = w_0 \oplus \langle w, x \rangle$ ($w_0 \in \mathbb{F}_2$, $w \in \mathbb{F}_2^n$), define the boolean function $h_{A, \ell} : \{0,1\}^n \to \{0,1\}$ by
$$h_{A, \ell}(x) := \begin{cases} \ell(x) & \text{if } x \in A, \\ p_{\mathrm{full}}(x) & \text{if } x \notin A. \end{cases}$$
Let $\mathcal{H}_{\mathrm{aff\text{-}par}}$ be the class of all such functions $h_{A,\ell}$ over $\{0,1\}^n$.

### Proposition 1 (Polynomial-Size Circuit Representation)
*Every $h_{A,\ell} \in \mathcal{H}_{\mathrm{aff\text{-}par}}$ is a boolean function $\{0,1\}^n \to \{0,1\}$ computable by a boolean circuit of size $O(n^2)$ over the standard basis $\{\land, \lor, \oplus, \neg\}$ (and depth $3$ with unbounded-fanin gates).*

**Proof.** If $A = \emptyset$, then $h_{\emptyset, \ell} = p_{\mathrm{full}}$, which has an $n$-input XOR gate (size $O(n)$, depth $1$). Otherwise, $A$ has codimension $m = n - \dim(A) \in \{0, \dots, n\}$, so there exist vectors $r^{(1)}, \dots, r^{(m)} \in \mathbb{F}_2^n$ and bits $c_1, \dots, c_m \in \mathbb{F}_2$ such that $A = \{x \in \mathbb{F}_2^n : \langle r^{(j)}, x \rangle = c_j \ \forall j \in \{1,\dots,m\}\}$. Flattening the affine membership tests and $\ell(x) \oplus p_{\mathrm{full}}(x)$ into a single $(m+1)$-input AND gate gives, for every $x \in \{0,1\}^n$,
$$h_{A,\ell}(x) = p_{\mathrm{full}}(x) \oplus \left(\Bigl(\bigwedge_{j=1}^m \bigl(1 \oplus c_j \oplus \langle r^{(j)}, x \rangle\bigr)\Bigr) \land \bigl(\ell(x) \oplus p_{\mathrm{full}}(x)\bigr)\right),$$
which equals $\ell(x)$ when $x \in A$ and $p_{\mathrm{full}}(x)$ when $x \notin A$. Layer 1 consists of $m + 2$ unbounded-fanin parity/XOR gates (total wire/gate size $O(n^2)$ over standard binary gates), Layer 2 is a single $(m+1)$-input AND gate, and Layer 3 is a single 2-input XOR gate, giving exact depth $3$ and circuit size $O(n^2)$. $\square$

---

## 3. Exact Partial-Observation Evaluation and Soundness of Conflict Updates

Fix an observation $\mathrm{obs} \in \{0,1,*\}^n$. Let
$$K := \{i \in \{1,\dots,n\} : \mathrm{obs}[i] = *\},\qquad k := |K| \in \{0, 1, \dots, n\}.$$
The subcube $C(\mathrm{obs}) \subseteq \mathbb{F}_2^n$ is an affine subspace of dimension $k$ with direction space $\mathbb{F}_2^K := \{z \in \mathbb{F}_2^n : \mathrm{supp}(z) \subseteq K\}$. Define the *even-parity hyperplane* of $\mathbb{F}_2^K$ by
$$E_K := \Bigl\{z \in \mathbb{F}_2^K : \bigoplus_{i \in K} z_i = 0\Bigr\},$$
which is a $(k-1)$-dimensional linear subspace of $\mathbb{F}_2^K$ whenever $k \ge 1$ (with $E_K = \{0\}$ when $k = 1$). Let $W := C(\mathrm{obs}) \cap A$. Because both $C(\mathrm{obs})$ and $A$ are affine subspaces of $\mathbb{F}_2^n$, $W$ is either empty or an affine subspace of $C(\mathrm{obs})$ of dimension $s = \dim(W) \in \{0, 1, \dots, k\}$ with direction space $D(W) \subseteq \mathbb{F}_2^K$.

### Lemma 1 (Exact Trichotomy and $O(n^3)$ Partial-Observation Evaluation)
*Let $h_{A,\ell} \in \mathcal{H}_{\mathrm{aff\text{-}par}}$ with $\ell(x) = w_0 \oplus \langle w, x \rangle$, and let $\mathrm{obs} \in \{0,1,*\}^n$ with masked coordinate set $K$, $k = |K|$, and $W = C(\mathrm{obs}) \cap A$. Then $h_{A,\ell}(\mathrm{obs}) \neq \bot$ if and only if exactly one of the following three mutually exclusive cases holds:*
- **(C1) Unmasked point ($k = 0$):** *$\mathrm{obs} = x \in \{0,1\}^n$, and $h_{A,\ell}(\mathrm{obs}) = h_{A,\ell}(x)$.*
- **(C2) Full containment ($k \ge 1$ and $W = C(\mathrm{obs})$, i.e., $\dim(W) = k$):** *$\ell$ is constant on $C(\mathrm{obs})$ (equivalently, $\langle w, d \rangle = 0$ for every basis vector $d$ of $D(W) = \mathbb{F}_2^K$, i.e., $w_i = 0$ for all $i \in K$), in which case $h_{A,\ell}(\mathrm{obs}) = \ell(u_W)$ for any $u_W \in W$.*
- **(C3) Even-parity hyperplane overlap ($k \ge 1$, $W \neq \emptyset$, $\dim(W) = k - 1$):** *$D(W) = E_K$, $\ell$ is constant on $W$ (equivalently, $\langle w, d \rangle = 0$ for every basis vector $d$ of $D(W)$, which is vacuous for $k=1$), and for any $u_W \in W$, $\ell(u_W) = p_{\mathrm{full}}(u_W) \oplus 1$; in which case $h_{A,\ell}(\mathrm{obs}) = \ell(u_W)$.*

*In all other cases, $h_{A,\ell}(\mathrm{obs}) = \bot$. Moreover, given a basis representation of $(A, \ell)$, computing $h_{A,\ell}(\mathrm{obs})$ (along with the active case label and a witness $u_W \in W$ in Case (C3)) takes $O(n^3)$ deterministic time.*

**Proof.**
**Case $k = 0$:** $C(\mathrm{obs}) = \{x\}$ is a singleton, so $h_{A,\ell}$ is trivially constant on $C(\mathrm{obs})$ with value $h_{A,\ell}(x)$. This is (C1).

Henceforth assume $k \ge 1$, and fix any index $i_0 \in K$.

**Subcase $W = \emptyset$:** Then $h_{A,\ell}(x) = p_{\mathrm{full}}(x)$ for all $x \in C(\mathrm{obs})$. Pick any $x \in C(\mathrm{obs})$; then $x \oplus e_{i_0} \in C(\mathrm{obs})$ satisfies $p_{\mathrm{full}}(x \oplus e_{i_0}) = p_{\mathrm{full}}(x) \oplus 1 \neq p_{\mathrm{full}}(x)$, so $h_{A,\ell}(\mathrm{obs}) = \bot$.

**Subcase $W = C(\mathrm{obs})$ ($\dim(W) = k$):** Then $h_{A,\ell}(x) = \ell(x)$ for all $x \in C(\mathrm{obs})$. Since $\ell(u_W \oplus z) = \ell(u_W) \oplus \langle w, z \rangle$ for $z \in \mathbb{F}_2^K$, $\ell$ is constant on $C(\mathrm{obs})$ iff $w_i = 0$ for all $i \in K$, giving (C2) and abstention otherwise.

**Subcase $W \neq \emptyset$ and $0 \le \dim(W) \le k - 2$ (which forces $k \ge 2$):** Partition the $2^k$ vertices of $C(\mathrm{obs})$ into $2^{k-1}$ vertex-disjoint edges of the form $\{x, x \oplus e_{i_0}\}$ (a perfect matching of the $k$-cube graph on $C(\mathrm{obs})$). Because $|W| = 2^{\dim(W)} \le 2^{k-2} < 2^{k-1}$, at most $2^{k-2}$ edges of this matching intersect $W$. By the Pigeonhole Principle, at least $2^{k-1} - 2^{k-2} = 2^{k-2} \ge 1$ matching edge $\{x, x \oplus e_{i_0}\}$ lies entirely in $C(\mathrm{obs}) \setminus W$. On this edge,
$$h_{A,\ell}(x) = p_{\mathrm{full}}(x) \neq p_{\mathrm{full}}(x) \oplus 1 = p_{\mathrm{full}}(x \oplus e_{i_0}) = h_{A,\ell}(x \oplus e_{i_0}),$$
so $h_{A,\ell}(\mathrm{obs}) = \bot$.

**Subcase $W \neq \emptyset$ and $\dim(W) = k - 1$:** Since $D(W)$ is a $(k-1)$-dimensional linear subspace of $\mathbb{F}_2^K$, there exists a unique nonzero normal vector $v \in \mathbb{F}_2^K \setminus \{0\}$ such that $D(W) = \{z \in \mathbb{F}_2^K : \langle v, z \rangle = 0\}$. Let $\mathbf{1}_K := \sum_{i \in K} e_i \in \mathbb{F}_2^K$.
- If $v \neq \mathbf{1}_K$, then there exists $j \in K$ with $v_j = 0$, so $e_j \in D(W)$. Pick any $x \in C(\mathrm{obs}) \setminus W$. Then $x \oplus e_j \in C(\mathrm{obs}) \setminus W$ as well (for if $x \oplus e_j \in W$, then since $e_j \in D(W)$ we would have $x = (x \oplus e_j) \oplus e_j \in W$, contradiction). Thus $h_{A,\ell}(x) = p_{\mathrm{full}}(x) \neq p_{\mathrm{full}}(x \oplus e_j) = h_{A,\ell}(x \oplus e_j)$, giving $h_{A,\ell}(\mathrm{obs}) = \bot$.
- If $v = \mathbf{1}_K$, then $D(W) = E_K$. Pick any $u_W \in W$. Then $W = u_W \oplus E_K$, and since $e_{i_0} \notin E_K$ and $\dim(E_K) = k - 1$, the complement is the coset $C(\mathrm{obs}) \setminus W = (u_W \oplus e_{i_0}) \oplus E_K$. For every $x = u_W \oplus e_{i_0} \oplus z \in C(\mathrm{obs}) \setminus W$ (with $z \in E_K$, so $|z|$ is even),
  $$h_{A,\ell}(x) = p_{\mathrm{full}}(u_W \oplus e_{i_0} \oplus z) = p_{\mathrm{full}}(u_W) \oplus 1 \oplus 0 = p_{\mathrm{full}}(u_W) \oplus 1,$$
  which is constant over all of $C(\mathrm{obs}) \setminus W$. Meanwhile, on $W = u_W \oplus E_K$, $h_{A,\ell}(u_W \oplus z) = \ell(u_W) \oplus \langle w, z \rangle$, which is constant on $W$ iff $\langle w, z \rangle = 0$ for all $z \in E_K$. Therefore, $h_{A,\ell}$ is constant on $C(\mathrm{obs}) = W \cup (C(\mathrm{obs}) \setminus W)$ if and only if $\ell$ is constant on $W$ and its constant value $\ell(u_W)$ equals $p_{\mathrm{full}}(u_W) \oplus 1$. This is exactly Case (C3).

**Algorithmic Complexity ($O(n^3)$):** Represent a nonempty $A$ by a base point $u_0 \in A$ and a basis $\{b_1,\dots,b_d\} \subseteq \mathbb{F}_2^n$ of $D(A)$ ($d \le n$). Finding $W = C(\mathrm{obs}) \cap A$ reduces to solving the linear system over $\mathbb{F}_2$ in variables $z \in \mathbb{F}_2^d$:
$$\bigoplus_{t=1}^d z_t (b_t)_i = \mathrm{obs}[i] \oplus (u_0)_i \qquad \forall i \notin K.$$
Gaussian elimination over $\mathbb{F}_2$ solves this $(n-k) \times d$ system in $O(n^3)$ time, certifying either $W = \emptyset$ or producing a particular solution $u_W \in W$ and a basis $\{d^{(1)}, \dots, d^{(s)}\} \subseteq \mathbb{F}_2^K$ of $D(W)$ with $s = \dim(W)$. In the case $s = k - 1$, testing whether $D(W) = E_K$ takes $O(n^2)$ time because $d^{(1)}, \dots, d^{(k-1)} \in \mathbb{F}_2^K$ are linearly independent and $\dim(E_K) = k - 1$, so $D(W) = E_K$ if and only if every $d^{(j)}$ has even Hamming weight ($p_{\mathrm{full}}(d^{(j)}) = 0$). Checking $\langle w, d^{(j)} \rangle = 0$ for all $j \le s$ and comparing $\ell(u_W)$ with $p_{\mathrm{full}}(u_W) \oplus 1$ takes $O(n^2)$ time. Total runtime is $O(n^3)$. $\square$

### Lemma 2 (Soundness and Exact Dimension-Jump Invariant)
*Let $f(x) = a_0 \oplus \langle a, x \rangle \in \mathcal{C}_{\mathrm{PAR}}$ be an unknown target affine parity. Suppose $(A, \ell)$ satisfies the soundness invariant $\ell(x) = f(x)$ for all $x \in A$. If $h_{A,\ell}$ suffers a consistency conflict on an observation $(\mathrm{obs}, y)$ where $y = f(x^*)$ for some $x^* \in C(\mathrm{obs})$, then:*
1. *Case (C2) cannot occur.*
2. *In Case (C1) ($k = 0$, $\mathrm{obs} = x^*$), we have $x^* \notin A$ and $f(x^*) = y$.*
3. *In Case (C3) ($k \ge 1$, $W = C(\mathrm{obs}) \cap A = u_W \oplus E_K$), for **every** $u_W \in W$ and **every** $i_0 \in K$, the point $x_{\mathrm{new}} := u_W \oplus e_{i_0}$ satisfies both $x_{\mathrm{new}} \notin A$ and $f(x_{\mathrm{new}}) = y$.*

*Consequently, setting $A' := \mathrm{aff}(A \cup \{x_{\mathrm{new}}\})$ and letting $\ell'$ be any affine-linear functional extending $\ell|_A$ with $\ell'(x_{\mathrm{new}}) = y$ preserves $\ell'(x) = f(x)$ for all $x \in A'$ and satisfies $\dim(A') = \dim(A) + 1$.*

**Proof.**
Since $h_{A,\ell}$ conflicts with $(\mathrm{obs}, y)$, $h_{A,\ell}(\mathrm{obs}) = 1 \oplus y$, meaning $h_{A,\ell}(x) = 1 \oplus y$ for every $x \in C(\mathrm{obs})$. By Lemma 1, one of (C1), (C2), or (C3) holds.

1. **Case (C2) is impossible:** If $C(\mathrm{obs}) \subseteq A$, then $x^* \in A$, so $h_{A,\ell}(x^*) = \ell(x^*) = f(x^*) = y$, contradicting $h_{A,\ell}(x^*) = 1 \oplus y$.
2. **Case (C1):** Here $C(\mathrm{obs}) = \{x^*\}$ and $h_{A,\ell}(x^*) = 1 \oplus y \neq f(x^*)$. Since $h_{A,\ell}(x) = \ell(x) = f(x)$ on $A$, necessarily $x^* \notin A$, and $f(x^*) = y$ holds directly.
3. **Case (C3):** Here $k \ge 1$, $W = C(\mathrm{obs}) \cap A = u_W \oplus E_K$, and $C(\mathrm{obs}) \setminus W = (u_W \oplus e_{i_0}) \oplus E_K$ for any $i_0 \in K$.
   - Since $x_{\mathrm{new}} = u_W \oplus e_{i_0} \in C(\mathrm{obs}) \setminus W = C(\mathrm{obs}) \setminus A$, we immediately have $x_{\mathrm{new}} \notin A$.
   - For every $u \in W \subseteq A$, we have $f(u) = \ell(u) = h_{A,\ell}(u) = 1 \oplus y$. Because $f(x^*) = y \neq 1 \oplus y$, necessarily $x^* \notin W$, so $x^* \in C(\mathrm{obs}) \setminus W$.
   - We now show that $a_i = a_{i_0}$ for all $i \in K$. If $k = 1$, then $K = \{i_0\}$ and this is vacuous. If $k \ge 2$, then for every $i \in K \setminus \{i_0\}$, the vector $e_i \oplus e_{i_0}$ lies in $E_K$, so $u_W \oplus e_i \oplus e_{i_0} \in W$. Hence
     $$a_i \oplus a_{i_0} = \langle a, e_i \oplus e_{i_0} \rangle = f(u_W \oplus e_i \oplus e_{i_0}) \oplus f(u_W) = (1 \oplus y) \oplus (1 \oplus y) = 0,$$
     so $a_i = a_{i_0}$ for all $i \in K$.
   - Because $x^* \in C(\mathrm{obs}) \setminus W = (u_W \oplus e_{i_0}) \oplus E_K$, the difference $x^* \oplus u_W \in \mathbb{F}_2^K \setminus E_K$ has **odd** Hamming weight $2m + 1$ ($m \ge 0$). Since all coordinates $a_i$ ($i \in K$) equal $a_{i_0}$,
     $$f(x^*) \oplus f(u_W) = \bigoplus_{i \in \mathrm{supp}(x^* \oplus u_W)} a_i = (2m + 1) \cdot a_{i_0} \bmod 2 = a_{i_0} = f(u_W \oplus e_{i_0}) \oplus f(u_W).$$
     Canceling $f(u_W)$ yields $f(x_{\mathrm{new}}) = f(u_W \oplus e_{i_0}) = f(x^*) = y$.

Finally, since $x_{\mathrm{new}} \notin A$, we have $\dim(A') = \dim(\mathrm{aff}(A \cup \{x_{\mathrm{new}}\})) = \dim(A) + 1$. If $A = \emptyset$, then $A' = \{x_{\mathrm{new}}\}$ and $\ell'(x_{\mathrm{new}}) = y = f(x_{\mathrm{new}})$. If $A \neq \emptyset$, every point of $A'$ is either $x \in A$ (where $\ell'(x) = \ell(x) = f(x)$) or $x \oplus u_0 \oplus x_{\mathrm{new}}$ for $x, u_0 \in A$; by affine linearity of both $\ell'$ and $f$ over $\mathbb{F}_2$,
$$\ell'(x \oplus u_0 \oplus x_{\mathrm{new}}) = \ell'(x) \oplus \ell'(u_0) \oplus \ell'(x_{\mathrm{new}}) = f(x) \oplus f(u_0) \oplus f(x_{\mathrm{new}}) = f(x \oplus u_0 \oplus x_{\mathrm{new}}).$$
Finding an affine-linear functional $\ell'(x) = w'_0 \oplus \langle w', x \rangle$ agreeing with $\ell$ on $A$ and taking value $y$ at $x_{\mathrm{new}}$ requires only known stored values: if $A = \emptyset$, set $u_0 \leftarrow x_{\mathrm{new}}$, $y_0 \leftarrow y$, $w' \leftarrow 0$, $w'_0 \leftarrow y$; if $A = u_0 \oplus \mathrm{span}\{b_1, \dots, b_d\}$ with stored base-point label $y_0 = \ell(u_0)$, set $b_{d+1} := x_{\mathrm{new}} \oplus u_0$ and solve the consistent linear system $\langle w', b_t \rangle = \ell(u_0 \oplus b_t) \oplus y_0$ for $t = 1, \dots, d$ and $\langle w', b_{d+1} \rangle = y \oplus y_0$ over $\mathbb{F}_2$, then set $w'_0 := y_0 \oplus \langle w', u_0 \rangle$, which takes $O(n^3)$ time. $\square$

---

## 4. Main Theorem: Online Mistake Bound and Consistent PAC Learnability

### Algorithm 1: Affine-Subspace Parity-Guarded Consistent Learner (`AffParLearn`)

- **Input:** Dimension $n \ge 1$, rational accuracy $\varepsilon \in (0,1]$, rational confidence $\delta \in (0,1]$, oracle $\mathrm{sense}(D; f; \mathrm{mask})$.
- **Initialization:** Set $A \leftarrow \emptyset$ ($\dim(A) = -1$), $\ell \leftarrow (0, 0)$ (for homogeneous parities $\mathcal{C}_{\mathrm{PAR}}^0$, initialize $A \leftarrow \{0^n\}$, $\dim(A) = 0$, $\ell(0^n) = 0$). Compute the validation block size $m$ in exact rational arithmetic as the smallest integer $m \ge 1$ satisfying $(1 - \varepsilon)^m \le \frac{\delta}{n+2}$ (note that $m \le \left\lceil \frac{1}{\varepsilon} \ln\!\left(\frac{n+2}{\delta}\right) \right\rceil$ since $1 - \varepsilon \le e^{-\varepsilon}$; for homogeneous parities, $n+2$ may be tightened to $n+1$).
- **Stage Loop (for stage $r = 0, 1, \dots, n$):**
  1. Draw $m$ fresh i.i.d. observations $(\mathrm{obs}_1, y_1), \dots, (\mathrm{obs}_m, y_m)$ from $\mathrm{sense}(D; f; \mathrm{mask})$.
  2. For each $j = 1, \dots, m$, evaluate $h_{A,\ell}(\mathrm{obs}_j)$ via Lemma 1.
  3. If no sample $(\mathrm{obs}_j, y_j)$ causes a consistency conflict, **halt and output $h_{A,\ell}$**.
  4. Otherwise, take the first conflicting sample $(\mathrm{obs}_j, y_j)$:
     - If Case (C1), set $x_{\mathrm{new}} \leftarrow \mathrm{obs}_j$.
     - If Case (C3) with witness $u_W \in W$ and masked coordinate $i_0 \in K$, set $x_{\mathrm{new}} \leftarrow u_W \oplus e_{i_0}$.
     Update $A \leftarrow \mathrm{aff}(A \cup \{x_{\mathrm{new}}\})$ and extend $\ell$ with $\ell(x_{\mathrm{new}}) = y_j$ via $\mathbb{F}_2$ Gaussian elimination (using only $\ell|_A$ and $y_j$).
  5. If $\dim(A) = n$ (so $A = \mathbb{F}_2^n$ and $h_{A,\ell} \equiv f$ identically), **immediately halt and output $h_{A,\ell}$**.

### Theorem 1 (Online Mistake Bound and Consistent PAC Learnability of Parities)
*Let $n \ge 0$ be any natural number (for $n = 0$, $\{0,1\}^0$ is a singleton and the statement holds immediately with at most $1$ mistake).*
- **(a) Tight Online Mistake Bound:** *Against any target $f \in \mathcal{C}_{\mathrm{PAR}}$ and any adaptive adversarial sequence of pairs $(\mathrm{obs}_t, f(x_t))$ with $x_t \in C(\mathrm{obs}_t)$, the online update rule of Algorithm 1 makes **at most $n + 1$ consistency conflicts** (and at most $n$ consistency conflicts for homogeneous parities $\mathcal{C}_{\mathrm{PAR}}^0$ initialized at $A = \{0^n\}, \ell(0^n) = 0$). Both bounds are information-theoretically tight even when $\mathrm{mask}$ is the identity.*
- **(b) Polynomial-Time Improper Consistent Learnability (Michael, COLT 2011, Definition 1):** *The concept class $\mathcal{C}_{\mathrm{PAR}}$ is consistently learnable by $\mathcal{H}_{\mathrm{aff\text{-}par}}$. For every distribution $D$ over $\{0,1\}^n$, every $f \in \mathcal{C}_{\mathrm{PAR}}$, every fixed example-dependent stochastic masking process $\mathrm{mask}$, and every $\varepsilon, \delta \in (0,1]$, Algorithm 1 makes at most*
  $$Q(n, \varepsilon, \delta) = (n+1) m \le (n+1)\left\lceil \frac{1}{\varepsilon} \ln\!\left(\frac{n+2}{\delta}\right) \right\rceil = O\!\left(\frac{n}{\varepsilon}\log\frac{n+2}{\delta}\right)$$
  *calls to $\mathrm{sense}(D; f; \mathrm{mask})$, runs in deterministic time $O\!\left(\frac{n^4}{\varepsilon} \log\frac{n+2}{\delta}\right)$, and returns with probability at least $1 - \delta$ a hypothesis $h_{A,\ell} \in \mathcal{H}_{\mathrm{aff\text{-}par}}$ that is $\varepsilon$-inconsistent with respect to $\mathrm{sense}(D; f; \mathrm{mask})$.*

**Proof.**
**(a) Online mistake bound and tightness:** By induction on the number of conflicts, Lemma 2 guarantees that $\ell|_A = f|_A$ holds before every observation and that each consistency conflict strictly increases $\dim(A)$ by $1$. Since $\dim(A)$ starts at $-1$ (or $0$ for $\mathcal{C}_{\mathrm{PAR}}^0$) and cannot exceed $n = \dim(\mathbb{F}_2^n)$, at most $n + 1$ conflicts (resp. $n$ conflicts for $\mathcal{C}_{\mathrm{PAR}}^0$) can occur. Once $\dim(A) = n$, $A = \mathbb{F}_2^n$ and $h_{A,\ell} \equiv f$, which can never suffer a consistency conflict on any observation $(\mathrm{obs}, f(x^*))$ with $x^* \in C(\mathrm{obs})$ (because if $f$ is constant on $C(\mathrm{obs})$, that constant equals $f(x^*)$).

For tightness, even under the identity mask ($\mathrm{obs} = x$), an adversary presenting the $n + 1$ affinely independent points $0^n, e_1, \dots, e_n$ can choose $f(x_t) = 1 \oplus h_t(x_t)$ on each step $t = 1, \dots, n+1$, forcing $n + 1$ mistakes from any deterministic online learner (and $e_1, \dots, e_n$ forces $n$ mistakes for $\mathcal{C}_{\mathrm{PAR}}^0$ since $f(0^n) = 0$ is fixed).

**(b) Consistent PAC learnability:** By part (a), Algorithm 1 runs at most $n + 1$ validation stages $r \in \{0, \dots, n\}$ (after $n + 1$ updates, $\dim(A) = n$ and step 5 immediately outputs $h_{A,\ell} \equiv f$ with conflict probability $0$). At any stage $r \in \{0, \dots, n\}$, let $\mathcal{F}_r$ denote the full sample history prior to stage $r$ (which determines whether stage $r$ is reached and determines the current hypothesis $h^{(r)}$), and let
$$\mathrm{err}(h^{(r)}) := \Pr_{(\mathrm{obs}, y) \sim \mathrm{sense}(D; f; \mathrm{mask})}\!\bigl[h^{(r)}(\mathrm{obs}) \neq \bot \ \wedge\ h^{(r)}(\mathrm{obs}) \neq y\bigr].$$
Conditioned on $\mathcal{F}_r$ on the event that stage $r$ is reached with $\mathrm{err}(h^{(r)}) > \varepsilon$, the $m$ fresh i.i.d. validation draws in stage $r$ are independent of $\mathcal{F}_r$ and hence of $h^{(r)}$, so the conditional probability that Algorithm 1 mistakenly halts and outputs $h^{(r)}$ is
$$\bigl(1 - \mathrm{err}(h^{(r)})\bigr)^m < (1 - \varepsilon)^m \le \frac{\delta}{n+2},$$
by the exact rational choice of $m$ (which is upper-bounded by $\lceil \frac{1}{\varepsilon}\ln\frac{n+2}{\delta}\rceil$ since $1 - \varepsilon \le e^{-\varepsilon}$). Taking expectation over $\mathcal{F}_r$ and applying a union bound over the at most $n+1$ validation stages, the total probability of returning a hypothesis with conflict probability exceeding $\varepsilon$ is strictly less than $(n+1)\cdot \frac{\delta}{n+2} < \delta$. (The simpler closed-form rational upper bound $m = \lceil \frac{n+2}{\varepsilon \delta} \rceil$ also satisfies $(n+2)(1-\varepsilon)^m \le \delta$ via Bernoulli's inequality $(1-\varepsilon)^m \le \frac{1}{1+m\varepsilon}$.)

By Lemma 1 and Lemma 2, each sample evaluation and each update takes $O(n^3)$ time. Since at most $(n+1)m$ samples are evaluated and at most $n+1$ updates occur, the total runtime is $O((n+1)m \cdot n^3) = O(\frac{n^4}{\varepsilon} \log\frac{n+2}{\delta})$, which is polynomial in $n$, $1/\varepsilon$, and $1/\delta$. $\square$

### Corollary 1 (Sharp Proper vs. Improper Separation Under $\mathrm{RP} \neq \mathrm{NP}$)
*Assuming $\mathrm{RP} \neq \mathrm{NP}$, the concept class $\mathcal{C}_{\mathrm{PAR}}$ of parities is **not** consistently learnable by $\mathcal{H} = \mathcal{C}_{\mathrm{PAR}}$ (even when at most three attributes are masked per observation), yet **is** consistently learnable by $\mathcal{H}_{\mathrm{aff\text{-}par}} \neq \mathcal{C}_{\mathrm{PAR}}$ under arbitrary masking processes with arbitrarily many masked attributes, with polynomial-time ($O(n^3)$) hypothesis evaluation on partial observations.*

**Proof.** Combine Theorem 5 of Michael (2010; COLT 2011, p. 827) with Theorem 1 and Lemma 1. $\square$

---

## 5. Structural Tightness: Uniqueness of the Guard and the Degree-2 Barrier

### Theorem 2 (Uniqueness of the Parity Guard and Characterization of Non-Abstaining Overlaps)
*Let $n \ge 1$.*
- **(a) Uniqueness of the guard function:** *A boolean function $g : \{0,1\}^n \to \{0,1\}$ abstains on every 1-star observation $\mathrm{obs} \in \{0,1,*\}^n$ (equivalently, on every observation with $k \ge 1$ masked attributes) if and only if $g = p_{\mathrm{full}}$ or $g = 1 \oplus p_{\mathrm{full}}$.*
- **(b) Exact characterization of independent complements in $Q_k$:** *Let $k \ge 1$, let $C(\mathrm{obs}) \subseteq \mathbb{F}_2^n$ be a $k$-dimensional subcube with masked coordinate set $K$, and let $W \subsetneq C(\mathrm{obs})$ be any nonempty proper affine subspace. Then $C(\mathrm{obs}) \setminus W$ is an independent set in the $k$-cube graph on $C(\mathrm{obs})$ (equivalently, $p_{\mathrm{full}}$ is constant on $C(\mathrm{obs}) \setminus W$) if and only if $\dim(W) = k - 1$ and $D(W) = E_K$.*

**Proof.**
**(a)** If $g \in \{p_{\mathrm{full}}, 1 \oplus p_{\mathrm{full}}\}$, then for any $\mathrm{obs}$ with $\mathrm{obs}[i] = *$ and any $x \in C(\mathrm{obs})$, $x \oplus e_i \in C(\mathrm{obs})$ satisfies $g(x \oplus e_i) = 1 \oplus g(x)$, so $g(\mathrm{obs}) = \bot$. Conversely, if $g$ abstains on every 1-star observation, then for every $x \in \{0,1\}^n$ and every $i \in \{1,\dots,n\}$, $g$ is non-constant on $\{x, x \oplus e_i\}$, so $g(x \oplus e_i) = 1 \oplus g(x)$. By induction on the Hamming weight $|x|$, $g(x) = g(0^n) \oplus (|x| \bmod 2) = g(0^n) \oplus p_{\mathrm{full}}(x)$. Since $g(0^n) \in \{0,1\}$, $g \in \{p_{\mathrm{full}}, 1 \oplus p_{\mathrm{full}}\}$.

**(b)** The "if" direction was shown in the proof of Lemma 1: if $\dim(W) = k-1$ and $D(W) = E_K$, then $C(\mathrm{obs}) \setminus W = (u_W \oplus e_{i_0}) \oplus E_K$, on which $p_{\mathrm{full}}$ is constant, so no edge $\{x, x \oplus e_j\}$ ($j \in K$) can have both endpoints in $C(\mathrm{obs}) \setminus W$. Conversely, the proof of Lemma 1 showed that if $0 \le \dim(W) \le k-2$ (via the perfect matching of $Q_k$) or if $\dim(W) = k-1$ with $D(W) \neq E_K$ (via an index $j \in K$ with $e_j \in D(W)$), then $C(\mathrm{obs}) \setminus W$ contains an edge $\{x, x \oplus e_j\}$ of $Q_k$, on which $p_{\mathrm{full}}$ takes both values $0$ and $1$. $\square$

### Theorem 3 (Sharp Degree-2 Barrier for Case (C3) Soundness)
*The Case (C3) sound label-inference property of Lemma 2—that $f$ being constant equal to $1 \oplus y$ on $W = u_W \oplus E_K$ and taking value $y$ at some $x^* \in C(\mathrm{obs}) \setminus W$ forces $f(x) = y$ for all $x \in C(\mathrm{obs}) \setminus W$—holds unconditionally for all degree-1 $\mathbb{F}_2$-polynomials ($\mathcal{C}_{\mathrm{PAR}}$), and **fails** already for degree-2 $\mathbb{F}_2$-polynomials at the minimal possible dimension $n = 2, k = 2$ (as well as at $n = 3, k = 3$).*

**Proof.**
1. **Minimal counterexample ($n = 2, k = 2$):** Let $f(x_1, x_2) = 1 \oplus x_1 \oplus x_1 x_2 = \neg(x_1 \land \neg x_2)$ (algebraic degree $2$ over $\mathbb{F}_2$). Take $\mathrm{obs} = (*, *)$, so $K = \{1, 2\}$, $C(\mathrm{obs}) = \{0,1\}^2$, and $W = E_{\{1,2\}} = \{(0,0), (1,1)\}$. On $W$, $f(0,0) = 1$ and $f(1,1) = 1 \oplus 1 \oplus 1 = 1$, so $f|_W \equiv 1 = \ell|_W$. Under the defined $p_{\mathrm{full}}$-guarded hypothesis $h_{W, 1} \in \mathcal{H}_{\mathrm{aff\text{-}par}}$, $p_{\mathrm{full}} \equiv 1$ on $C(\mathrm{obs}) \setminus W = \{(1,0), (0,1)\}$, so $h_{W, 1}$ is identically $1$ on $C(\mathrm{obs})$ and predicts $h_{W, 1}(*, *) = 1$. On the masked observation $(\mathrm{obs}, y) = ((*, *), 0)$ generated from the true example $x^* = (1, 0)$ ($f(1,0) = 0$), $h_{W, 1}$ suffers a Case (C3) conflict. Yet for $u_W = (0,0)$ and $i_0 = 2$, the candidate update point $x_{\mathrm{new}} = u_W \oplus e_2 = (0, 1) \in C(\mathrm{obs}) \setminus W$ has $f(0, 1) = 1 \neq 0 = y$.
2. **Three-variable counterexample ($n = 3, k = 3$):** Let $f(x_1, x_2, x_3) = 1 \oplus x_1 \oplus x_1 x_2 \oplus x_1 x_3$. Take $\mathrm{obs} = (*, *, *)$, $W = E_{\{1,2,3\}} = \{(0,0,0), (1,1,0), (1,0,1), (0,1,1)\}$. On $W$, $f|_W \equiv 1 = \ell|_W$, and on $C(\mathrm{obs}) \setminus W = \{(1,0,0), (0,1,0), (0,0,1), (1,1,1)\}$ we have $p_{\mathrm{full}} \equiv 1$, so the defined hypothesis $h_{W, 1} \in \mathcal{H}_{\mathrm{aff\text{-}par}}$ predicts $h_{W, 1}(*, *, *) = 1$. On $((*, *, *), 0)$ generated from $x^* = (1,0,0)$ ($f(1,0,0) = 0$), $h_{W, 1}$ suffers a Case (C3) conflict, yet $x_{\mathrm{new}} = (0,1,0)$ has $f(0,1,0) = 1 \neq 0 = y$. $\square$

---

## 6. Scope of Independent Exact-Rational Verification (`verify.py`)

All mathematical proofs above are complete and self-contained. In addition, the accompanying zero-float verification script `verify.py` (using strictly `int` and `fractions.Fraction`) independently verifies the following finite and exact-rational checks:

| Check in `verify.py` | Mathematical Statement Verified | Exact Scope Actually Exercised |
|---|---|---|
| **Check 1: Zero-Float AST Audit** | `verify.py` contains strictly zero floating-point literals, calls, or libraries | Static AST inspection of `verify.py` |
| **Check 2: JSON Schema & Host-Path Audit** | `prior-art.json` passes JSON schema/value checks (not independent literature evidence) and no forbidden host paths appear in `proof.md`, `prior-art.json`, or `verify.py` | Full-text scan of all three deliverable files |
| **Check 3: Proposition 1 & Lemma 1 Exhaustive Evaluator Check** | Circuit identity $p_{\mathrm{full}}(x) \oplus (\mathbf{1}_A(x) \land (\ell(x) \oplus p_{\mathrm{full}}(x))) = h_{A,\ell}(x)$ and exact equality of $O(n^3)$ algebraic evaluator `eval_obs_algebraic` vs. brute-force truth-table evaluation over $C(\mathrm{obs})$ | Exhaustive over all $2^n$ inputs and all $3^n$ observations for $n \in \{1, 2, 3, 4\}$ **for the selected affine subspaces and functionals** across all dimensions $d \in \{-1,\dots,n\}$; asserts every branch (`C1`, `C2`, `C3`, and all 7 abstention subcases) is hit with positive count |
| **Check 4: Lemma 2 & Theorem 1a Exhaustive Online Mistake Bound & High-$k$ C3 Updates** | Soundness $\ell|_A = f|_A$, strict dimension increment $\dim(A) \gets \dim(A) + 1$, online mistake bound $\le n+1$ (and $\le n$ for $\mathcal{C}_{\mathrm{PAR}}^0$), plus forced Case (C3) updates and tightness witness | Exhaustive over all $4 + 8 + 16 + 32 = 60$ affine parities for $n \in \{1,2,3,4\}$ under lexicographic and star-first schedules (and star-first for homogeneous targets); explicit Case (C3) soundness tests for all $k \in \{1,2,3,4,5,6\}$ (verifying every $i_0 \in K$); tightness witness for $n \in \{1,\dots,8\}$ |
| **Check 5: Theorem 1b Exact Rational PAC Bound & Concrete Masked Distribution** | Exact rational union bound $(n+2)(1-\varepsilon)^m \le \delta$ and exact distribution-level conflict probability | Exact `Fraction` evaluation over 36 $(n, \varepsilon, \delta)$ triples ($n \in \{2,4,8,16\}$, $\varepsilon \in \{1/2, 1/4, 1/10\}$, $\delta \in \{1/4, 1/10, 1/100\}$) plus exact `Fraction` conflict-rate audit of a non-uniform masked distribution $\mathrm{sense}(D; f; \mathrm{mask})$ on $n = 4$ (two updates and three error evaluations) |
| **Check 6: Theorem 2 Exhaustive Uniqueness & Independent-Complement Check** | Guard uniqueness (only $p_{\mathrm{full}}$ and $1 \oplus p_{\mathrm{full}}$ abstain on all 1-star observations) and independent-set equivalence ($C(\mathrm{obs}) \setminus W$ independent iff $\dim(W)=k-1$ and $D(W)=E_K$) | Exhaustive over all $2^{2^n}$ boolean functions for $n \in \{1,2,3\}$ ($4, 16, 256$ functions) and all nonempty proper affine subspaces $W \subsetneq \mathbb{F}_2^k$ for $k \in \{1,2,3,4\}$ |
| **Check 7: Theorem 3 Degree-2 Counterexamples** | Failure of Case (C3) soundness for degree-2 $\mathbb{F}_2$-polynomials under the defined $p_{\mathrm{full}}$-guarded class $\mathcal{H}_{\mathrm{aff\text{-}par}}$ | Exact truth-table verification of $f(x_1, x_2) = 1 \oplus x_1 \oplus x_1 x_2$ ($n=2, k=2$) and $f(x_1, x_2, x_3) = 1 \oplus x_1 \oplus x_1 x_2 \oplus x_1 x_3$ ($n=3, k=3$) with $h_{W, 1}$ |

---

## References

1. Loizos Michael. *Missing Information Impediments to Learnability*. In Proceedings of the 24th Annual Conference on Learning Theory (COLT 2011), JMLR: Workshop and Conference Proceedings, Vol. 19, pp. 825–827, 2011. `https://proceedings.mlr.press/v19/michael11a.html`
2. Loizos Michael. *Partial Observability and Learnability*. Artificial Intelligence, 174(11):639–669, July 2010.
3. Loizos Michael. *Autodidactic Learning and Reasoning*. PhD thesis, School of Engineering and Applied Sciences, Harvard University, May 2008.
4. Loizos Michael. *Learning from Partial Observations*. In Proceedings of the 20th International Joint Conference on Artificial Intelligence (IJCAI 2007), 2007.
5. Loizos Michael. *Simultaneous Learning and Prediction*. In Proceedings of the 14th International Conference on Principles of Knowledge Representation and Reasoning (KR 2014), 2014.
6. Leslie G. Valiant. *A Theory of the Learnable*. Communications of the ACM, 27(11):1134–1142, November 1984.
7. Nick Littlestone. *From On-line to Batch Learning*. In Proceedings of the Second Annual Workshop on Computational Learning Theory (COLT 1989), pp. 269–284, 1989.
8. Michael J. Kearns and Umesh V. Vazirani. *An Introduction to Computational Learning Theory*. MIT Press, Cambridge, MA, 1994.
9. Dale Schuurmans and Russell Greiner. *Learning Default Concepts*. In Proceedings of the Tenth Canadian Conference on Artificial Intelligence (AI'94), pp. 99–106, May 1994.
10. Endre Boros, Toshihide Ibaraki, and Kazuhisa Makino. *Extensions of Partially Defined Boolean Functions with Missing Data*. DIMACS Technical Report 99-30, 1999.
11. Avrim Blum, Merrick Furst, Jeffrey Jackson, Michael Kearns, Yishay Mansour, and Steven Rudich. *Weakly Learning DNF and Characterizing Statistical Query Learning Using Fourier Analysis*. In Proceedings of STOC 1994, pp. 253–262, 1994. (`10.1145/195058.195147`)
