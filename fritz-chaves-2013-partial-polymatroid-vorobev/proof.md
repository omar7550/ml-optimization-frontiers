# Complete Characterization of Polymatroid-Non-Contextual Marginal Scenarios: Resolution of Fritz & Chaves (2013) Open Problem 1 and Exact Entropic Dichotomy

## Target Problem & Executive Summary

**Primary Source.** Tobias Fritz and Rafael Chaves, *"Entropic Inequalities and Marginal Problems"*, **IEEE Transactions on Information Theory**, Vol. 59, No. 2, pp. 803–817, Feb. 2013 (DOI: `10.1109/TIT.2012.2222863`; `arXiv:1112.4788v2`; throughout, section, definition, and page references follow the publicly accessible `arXiv:1112.4788v2` PDF: Definitions 3.4 and 3.6, Proposition 5.1, Corollary 5.3, and Section 8 *"Open problems"*, p. 23).

**Open Problem 1** (`arXiv:1112.4788v2`, Section 8, p. 23, item 1):
> *"Vorob'ev [Vorob] has found a complete characterization of those marginal scenarios in which all marginal models are non-contextual. The analogous question in the polymatroid case is this: how can one characterize the class of all marginal scenarios in which all partial polymatroids are non-contextual? Is the answer the same as in [Vorob]?"*

**Open Problem 3** (`arXiv:1112.4788v2`, Section 8, p. 23, item 3):
> Asks under which conditions on $\mathcal{M}$ every non-contextual polymatroid can be realized as an entropic polymatroid, and in which scenarios all entropic inequalities are Shannon-type (as in Corollary 5.3), specifically asking in particular about complete graphs.

### Summary of Main Results

Let $V = [n] = \{1, \dots, n\}$ be a finite ground set and let $\mathcal{M} \subseteq 2^V$ be a marginal scenario (a non-empty downward-closed family of subsets of $V$) with facet set $\mathcal{F} = \max(\mathcal{M})$ (the inclusion-maximal members of $\mathcal{M}$).

1. **Theorem 1 (Complete Resolution of Open Problem 1).** Every partial polymatroid on $\mathcal{M}$ is non-contextual (extends to a global polymatroid on $2^V$) **if and only if** $\mathcal{M}$ satisfies both:
   - **(C1) Vorob'ev / $\alpha$-Acyclicity:** $\mathcal{M}$ is conformal and its 1-skeleton $G(\mathcal{M})$ is chordal (equivalently, $\mathcal{F}$ admits a join tree $T = (\mathcal{F}, E)$ satisfying the running intersection property; equivalently, Graham's reduction terminates in the empty hypergraph); and
   - **(C2) Strict Facet-Overlap Bound:** Every pair of distinct facets $F, F' \in \mathcal{F}$ satisfies $|F \cap F'| \le 2$, and whenever $|F \cap F'| = 2$, both facets are triangles ($|F| = |F'| = 3$).

   In particular, the answer to Fritz and Chaves's second question (*"Is the answer the same as in [Vorob]?"*) is **NO** (as already implied locally by the 5-element amalgamation obstructions of Csirmaz 2020): the class of polymatroid-non-contextual marginal scenarios is a **strict subset** of the Vorob'ev class for every $n \ge 5$, and Theorem 1 gives its complete global characterization.

2. **Theorem 2 (Sharp Dimension Threshold & Exhaustive Classification for $n \le 5$).** For $n \le 4$, (C1) automatically implies (C2), so polymatroid-non-contextuality coincides with Vorob'ev's characterization. For every $n \ge 5$, the inclusion is strict. Across all $208$ unlabeled full-support marginal scenarios on $n \in \{1, 2, 3, 4, 5\}$ variables (matching OEIS A006602), the exact counts `(total / Vorob'ev / polymatroid-non-contextual / almost-entropic within PolyNC)` are `1/1/1/1`, `2/2/2/2`, `5/4/4/4`, `20/10/10/9`, and `180/27/25/22`, with exactly **two** separating Vorob'ev scenarios at $n = 5$:
   $$\mathcal{M}_{2\text{-sep}} = \overline{\{\{1,2,3\}, \{1,2,4,5\}\}}^{\subseteq} \qquad \text{and} \qquad \mathcal{M}_{3\text{-sep}} = \overline{\{\{1,2,3,4\}, \{1,2,3,5\}\}}^{\subseteq}.$$

3. **Theorem 3 (Dual Entropic Realizability Dichotomy on PolyNC Scenarios — Resolution of Both Halves of Open Problem 3 Within PolyNC).** Within the class of all polymatroid-non-contextual marginal scenarios $\mathcal{M}$ (satisfying (C1) and (C2)):
   - **(a) Almost-entropic / Shannon-type threshold ($\max |F| \le 3$):** Every linear entropic inequality involving only $\{H(A_S) : S \in \mathcal{M}\}$ is Shannon-type (equivalently $\pi_{\mathcal{M}}(\Gamma_V) = \pi_{\mathcal{M}}(\overline{\Gamma}_V^*)$) **if and only if** $\max_{F \in \mathcal{F}} |F| \le 3$. Moreover, when $\max_{F \in \mathcal{F}} |F| \le 3$, every **integer-valued** partial polymatroid on $\mathcal{M}$ is realized **exactly** (without scaling) as the base-2 Shannon entropies of uniform $\mathbb{F}_2$-linear functionals $A_v = G_v^T X$, $X \sim \mathrm{Unif}(\mathbb{F}_2^D)$. Conversely, whenever some facet has $|F| \ge 4$, the Vámos-derived integer polymatroid $v_4$ yields a non-contextual partial polymatroid violating the original Zhang–Yeung (1998, Theorem 3, eq. (21)) non-Shannon inequality ($2 > 1$).
   - **(b) Literal exact real-entropic threshold ($\max |F| \le 2$):** Every **real-valued** partial polymatroid on $\mathcal{M}$ is realized **exactly** as an entropic polymatroid ($P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V^*)$) **if and only if** $\max_{F \in \mathcal{F}} |F| \le 2$ (equivalently, $\mathcal{M}$ is a forest): on any forest, a slab decomposition of the active sub-forests realizes every real partial polymatroid exactly in $\Gamma_V^*$, whereas on any facet of size $\ge 3$, pulling back $\frac{1}{2} U_{2,3}$ forces pairwise independent mutually determining variables to be uniform on $m$ symbols ($H_2 = \log_2 m \neq \frac{1}{2}$).

---

## 1. Notation, Definitions, and Preliminary Reductions

Throughout, $V = [n] = \{1, \dots, n\}$ is a finite ground set ($n \ge 1$). For brevity we often concatenate singleton labels (e.g., $ab = \{a,b\}$, $abcx = \{a,b,c,x\}$).

### 1.1 Marginal Scenarios, Polymatroids, and Partial Polymatroids

- **Marginal scenario.** A *marginal scenario* on $V$ is a non-empty collection $\mathcal{M} \subseteq 2^V$ closed under taking subsets ($S \in \mathcal{M}, T \subseteq S \implies T \in \mathcal{M}$). Its *facet set* is $\mathcal{F} = \max(\mathcal{M}) := \{F \in \mathcal{M} : \nexists F' \in \mathcal{M}\text{ with } F \subsetneq F'\}$, and we write $\mathcal{M} = \overline{\mathcal{F}}^{\subseteq}$. Its *active vertex set* (support) is $V_0 := \bigcup_{F \in \mathcal{F}} F \subseteq V$.
- **Polymatroid.** A function $f : 2^V \to \mathbb{R}$ is a *polymatroid* on $V$ (written $f \in \Gamma_V$) if:
  1. *(Normalization)* $f(\emptyset) = 0$;
  2. *(Monotonicity)* $f(S) \le f(T)$ whenever $S \subseteq T \subseteq V$;
  3. *(Submodularity)* $f(S \cap T) + f(S \cup T) \le f(S) + f(T)$ for all $S, T \subseteq V$.
  Every polymatroid satisfies $f(S) \ge 0$ for all $S \subseteq V$. For disjoint subsets $A, B, C \subseteq V$ we use the standard information-theoretic shorthand:
  $$f(A \mid C) := f(A \cup C) - f(C), \qquad f(A, B \mid C) := f(A \cup C) + f(B \cup C) - f(A \cup B \cup C) - f(C),$$
  with $f(A, B) := f(A, B \mid \emptyset)$. Notice that $f \in \Gamma_V$ iff $f(\emptyset) = 0$, $f(i \mid V \setminus \{i\}) \ge 0$ for all $i \in V$, and $f(i, j \mid K) \ge 0$ for all distinct $i, j \in V$ and $K \subseteq V \setminus \{i, j\}$ (the *elementary Shannon inequalities*). For four distinct elements $a, b, x_1, x_2 \in V$, the *Ingleton expression* is
  $$f[a, b, x_1, x_2] := f(a, b \mid x_1) + f(a, b \mid x_2) + f(x_1, x_2) - f(a, b).$$
- **Partial polymatroid and non-contextuality** (Fritz & Chaves 2013, `arXiv:1112.4788v2` Definitions 3.4 and 3.6). A *partial polymatroid* on $\mathcal{M}$ is a function $f^{\mathcal{M}} : \mathcal{M} \to \mathbb{R}$ such that $f^{\mathcal{M}}(\emptyset) = 0$, $f^{\mathcal{M}}(S) \le f^{\mathcal{M}}(T)$ whenever $S \subseteq T \in \mathcal{M}$, and $f^{\mathcal{M}}(S \cap T) + f^{\mathcal{M}}(S \cup T) \le f^{\mathcal{M}}(S) + f^{\mathcal{M}}(T)$ whenever $S, T \in \mathcal{M}$ satisfy $S \cup T \in \mathcal{M}$. We denote the cone of all partial polymatroids on $\mathcal{M}$ by $P(\mathcal{M}) \subseteq \mathbb{R}^{\mathcal{M}}$. A partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ is *non-contextual* if there exists a global polymatroid $g \in \Gamma_V$ with $g|_{\mathcal{M}} = f^{\mathcal{M}}$; otherwise it is *contextual*. Letting $\pi_{\mathcal{M}} : \mathbb{R}^{2^V} \to \mathbb{R}^{\mathcal{M}}$ be coordinate restriction, all partial polymatroids on $\mathcal{M}$ are non-contextual iff $P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V)$.
- **Entropic and almost-entropic cones.** Let $\Gamma_V^* \subseteq \Gamma_V$ denote the set of joint base-2 Shannon entropy vectors $S \mapsto H_2(A_S)$ of tuples $(A_v)_{v \in V}$ of finite-alphabet discrete random variables, and let $\overline{\Gamma}_V^*$ denote its topological closure in $\mathbb{R}^{2^V}$ (which is a closed convex cone by Zhang & Yeung 1997, Theorem 1).

### 1.2 Lemma 0 (Facet-Wise Characterization and Support Reduction)

**Lemma 0.** Let $\mathcal{M} \subseteq 2^V$ be a marginal scenario with facets $\mathcal{F} = \max(\mathcal{M})$ and support $V_0 = \bigcup \mathcal{F}$.
1. A function $f^{\mathcal{M}} : \mathcal{M} \to \mathbb{R}$ is a partial polymatroid on $\mathcal{M}$ if and only if $f^{\mathcal{M}}|_{2^F} \in \Gamma_F$ for every facet $F \in \mathcal{F}$.
2. A partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ extends to a global polymatroid on $2^V$ if and only if it extends to a global polymatroid on $2^{V_0}$.
3. For the degenerate scenario $\mathcal{M} = \{\emptyset\}$ ($\mathcal{F} = \{\emptyset\}$, $V_0 = \emptyset$), the unique partial polymatroid $f^{\mathcal{M}}(\emptyset) = 0$ extends via $g \equiv 0$, and conditions (C1) and (C2) hold vacuously.

*Proof.*
(1) If $f^{\mathcal{M}} \in P(\mathcal{M})$ and $F \in \mathcal{F}$, then $S, T \subseteq F \implies S \cup T \subseteq F \in \mathcal{M}$, so $f^{\mathcal{M}}|_{2^F}$ satisfies normalization, monotonicity, and submodularity on $2^F$. Conversely, if $f^{\mathcal{M}}|_{2^F} \in \Gamma_F$ for all $F \in \mathcal{F}$, then $\emptyset \in 2^F$ gives $f^{\mathcal{M}}(\emptyset) = 0$ (since $\mathcal{M} \neq \emptyset$ implies $\mathcal{F} \neq \emptyset$); for any $S \subseteq T \in \mathcal{M}$, there is a facet $F \supseteq T$, so $f^{\mathcal{M}}(S) \le f^{\mathcal{M}}(T)$; and for any $S, T \in \mathcal{M}$ with $S \cup T \in \mathcal{M}$, there is a facet $F \supseteq S \cup T$, so $S, T \subseteq F$ and submodularity holds in $\Gamma_F$.

(2) If $g \in \Gamma_V$ extends $f^{\mathcal{M}}$, then $g|_{2^{V_0}} \in \Gamma_{V_0}$ extends $f^{\mathcal{M}}$. Conversely, if $g_0 \in \Gamma_{V_0}$ extends $f^{\mathcal{M}}$, define $g : 2^V \to \mathbb{R}$ by $g(X) := g_0(X \cap V_0)$. Then $g(\emptyset) = g_0(\emptyset) = 0$, $X \subseteq Y \implies X \cap V_0 \subseteq Y \cap V_0 \implies g(X) \le g(Y)$, and $(X \cap Y) \cap V_0 = (X \cap V_0) \cap (Y \cap V_0)$ and $(X \cup Y) \cap V_0 = (X \cap V_0) \cup (Y \cap V_0)$ yield submodularity; since every $S \in \mathcal{M}$ satisfies $S \subseteq V_0$, $g(S) = g_0(S) = f^{\mathcal{M}}(S)$.

(3) Immediate from (1)–(2). $\square$

By Lemma 0(2)–(3), we may assume without loss of generality in the proofs below that $V = V_0 = \bigcup \mathcal{F} \neq \emptyset$ (every unused vertex is a zero-entropy dummy element).

### 1.3 Classical Vorob'ev / $\alpha$-Acyclicity Equivalence

Given a marginal scenario $\mathcal{M}$ with facets $\mathcal{F}$ and support $V_0$, its *1-skeleton* (primal graph) is $G(\mathcal{M}) = (V_0, E(\mathcal{M}))$ with $\{u, v\} \in E(\mathcal{M}) \iff \{u, v\} \in \mathcal{M}$. We say $\mathcal{M}$ is *conformal* if every clique $K \subseteq V_0$ of $G(\mathcal{M})$ belongs to $\mathcal{M}$ (equivalently, every minimal non-face of $\mathcal{M}$ has cardinality $2$), and $G(\mathcal{M})$ is *chordal* if every cycle of length $m \ge 4$ has a chord. A *join tree* for $\mathcal{F}$ is a tree $T = (\mathcal{F}, E)$ whose vertices are the facets of $\mathcal{M}$ satisfying the *running intersection property (RIP)*: for every $v \in V_0$, the induced subgraph $T_v := T[\{F \in \mathcal{F} : v \in F\}]$ is connected. (If $\mathcal{M}$ has multiple connected components, joining their component join trees with arbitrary edges of empty separator $S_e = F \cap F' = \emptyset$ yields a single join tree $T$ on $\mathcal{F}$ that still satisfies RIP.)

**Classical Theorem (Vorob'ev 1962; Beeri, Fagin, Maier, and Yannakakis 1983, Theorem 3.4).** *For any marginal scenario $\mathcal{M}$ with facets $\mathcal{F}$, the following four conditions are equivalent:*
1. *Every compatible probability marginal model on $\mathcal{M}$ is non-contextual (admits a joint probability distribution on $V$).*
2. *$\mathcal{M}$ is conformal and $G(\mathcal{M})$ is chordal.*
3. *$\mathcal{F}$ admits a join tree $T = (\mathcal{F}, E)$ with the running intersection property.*
4. *Graham's reduction (repeatedly deleting any vertex appearing in at most one remaining facet, and deleting any facet properly contained in another) reduces $\mathcal{F}$ to the empty collection.*

We refer to any marginal scenario satisfying these equivalent conditions as *Vorob'ev* (condition **(C1)**). Note that a basic consequence of RIP is the **separator property**: if deleting an edge $e = (F_1, F_2) \in E(T)$ splits $T$ into subtrees $T_1, T_2$ with ground-set unions $W_1 = \bigcup_{F \in V(T_1)} F$ and $W_2 = \bigcup_{F \in V(T_2)} F$, then
$$W_1 \cap W_2 = F_1 \cap F_2 =: S_e.$$
Indeed, $F_1 \cap F_2 \subseteq W_1 \cap W_2$ is immediate, and for any $v \in W_1 \cap W_2$, there exist $H_1 \in V(T_1)$ and $H_2 \in V(T_2)$ with $v \in H_1 \cap H_2$; the unique path in $T$ between $H_1$ and $H_2$ must traverse $e = (F_1, F_2)$, so RIP forces $v \in F_1 \cap F_2$.

---

## 2. Constructive Gluing Lemmas (Sufficiency Engine)

To prove sufficiency of (C1)+(C2) for ALL real partial polymatroids on arbitrary multi-facet scenarios, we establish two clean, self-contained gluing lemmas: Lemma A glues arbitrary real polymatroids across separators of size $\le 1$ in closed form (regardless of facet size), and Lemma B constructs exact $\mathbb{F}_2$-linear realizations and subspace pushouts across separators of size $\le 2$ on arbitrary trees of triangles, then lifts from $\mathbb{Q}$ to $\mathbb{R}$ via Minkowski–Weyl.

### 2.1 Lemma A (Exact Closed-Form Gluing Across Separators of Size $\le 1$)

**Lemma A.** *Let $W_1, W_2$ be finite sets with $|W_1 \cap W_2| \le 1$, and let $g_1 \in \Gamma_{W_1}$ and $g_2 \in \Gamma_{W_2}$ be arbitrary real polymatroids agreeing on $C := W_1 \cap W_2$. Define $h : 2^{W_1 \cup W_2} \to \mathbb{R}$ by:*
- *If $C = \emptyset$:* $h(X) := g_1(X \cap W_1) + g_2(X \cap W_2)$.
- *If $C = \{c\}$:* letting $\psi(X) := g_1(X \cap W_1) + g_2(X \cap W_2) - g_1(X \cap \{c\})$, set
  $$h(X) := \begin{cases} \psi(X) & \text{if } c \in X, \\ \min\!\big(\psi(X),\, \psi(X \cup \{c\})\big) & \text{if } c \notin X. \end{cases}$$

*Then $h \in \Gamma_{W_1 \cup W_2}$ is a global polymatroid extending both $g_1$ and $g_2$, and is modular (adhesive) across $C$: $h(W_1 \cup W_2) = g_1(W_1) + g_2(W_2) - g_1(C)$.*

*Proof.*
When $C = \emptyset$, $h$ is the direct sum of two polymatroids on disjoint ground sets, so normalization, monotonicity, submodularity, extension, and adhesivity ($h(W_1 \cup W_2) = g_1(W_1) + g_2(W_2)$) are immediate.

Now suppose $C = \{c\}$, and write $W := W_1 \cup W_2$.
1. **Submodularity of $\psi$.** The functions $X \mapsto g_1(X \cap W_1)$ and $X \mapsto g_2(X \cap W_2)$ are submodular on $2^W$. Since $|C| = 1$, the term $-g_1(X \cap \{c\}) = -g_1(\{c\}) \cdot \mathbf{1}_{c \in X}$ is **modular** on $2^W$ (its indicator satisfies $\mathbf{1}_{c \in X \cap Y} + \mathbf{1}_{c \in X \cup Y} = \mathbf{1}_{c \in X} + \mathbf{1}_{c \in Y}$). Hence $\psi$ is submodular on $2^W$.
2. **Monotonization identity.** For any $v \in W \setminus \{c\}$ and any $Y \subseteq W \setminus \{v\}$:
   - if $v \in W_1 \setminus \{c\}$, then $\psi(Y \cup \{v\}) - \psi(Y) = g_1((Y \cap W_1) \cup \{v\}) - g_1(Y \cap W_1) \ge 0$;
   - if $v \in W_2 \setminus \{c\}$, then $\psi(Y \cup \{v\}) - \psi(Y) = g_2((Y \cap W_2) \cup \{v\}) - g_2(Y \cap W_2) \ge 0$.
   Thus adding elements of $W \setminus \{c\}$ never decreases $\psi$. Consequently, for every $X \subseteq W$, every $Y \supseteq X$ satisfies $\psi(Y) \ge \psi(X)$ if $c \notin Y$, and $\psi(Y) \ge \psi(X \cup \{c\})$ if $c \in Y$. Therefore
   $$h(X) = \min_{Y \supseteq X} \psi(Y) \qquad \forall X \subseteq W.$$
3. **Monotonicity and submodularity of $h$.** If $X_1 \subseteq X_2 \subseteq W$, then $\{Y : Y \supseteq X_2\} \subseteq \{Y : Y \supseteq X_1\}$, so $h(X_1) \le h(X_2)$. For submodularity, given any $X, Y \subseteq W$, choose minimizers $A \supseteq X$ and $B \supseteq Y$ with $h(X) = \psi(A)$ and $h(Y) = \psi(B)$. Since $A \cap B \supseteq X \cap Y$ and $A \cup B \supseteq X \cup Y$, submodularity of $\psi$ gives
   $$h(X) + h(Y) = \psi(A) + \psi(B) \ge \psi(A \cap B) + \psi(A \cup B) \ge h(X \cap Y) + h(X \cup Y).$$
4. **Extension, normalization, and adhesivity.** Let $X \subseteq W_1$. Since $g_1(\{c\}) = g_2(\{c\})$ and $g_1(\emptyset) = g_2(\emptyset) = 0$:
   - if $c \in X$, then $h(X) = \psi(X) = g_1(X) + g_2(\{c\}) - g_1(\{c\}) = g_1(X)$;
   - if $c \notin X$, then $\psi(X) = g_1(X)$ and $\psi(X \cup \{c\}) = g_1(X \cup \{c\}) + g_2(\{c\}) - g_1(\{c\}) = g_1(X \cup \{c\}) \ge g_1(X)$ by monotonicity of $g_1$, so $h(X) = \min(g_1(X), g_1(X \cup \{c\})) = g_1(X)$.
   By symmetry, $h|_{2^{W_2}} = g_2$. In particular $h(\emptyset) = g_1(\emptyset) = 0$, so $h \in \Gamma_W$. Finally, since $c \in W$, $h(W) = \psi(W) = g_1(W_1) + g_2(W_2) - g_1(\{c\})$. $\square$

*(Remark: Notice why this classical matroid proper-amalgam formula does not automatically preserve submodularity for $|C| \ge 2$: the term $-g_1(X \cap C)$ is supermodular rather than modular whenever $g_1$ is non-modular on $C$, so $\psi$ can fail submodularity when active interactions cross $C$ into $W_1 \setminus C$ and $W_2 \setminus C$, unlike the trivial loop-only extension where $\psi(X) = g_1(X \cap C)$ remains submodular.)*

### 2.2 Lemma B (Exact 8-Ray $\mathbb{F}_2$-Linear Realization & Subspace Pushout on Trees of Triangles)

For any non-empty subset $A \subseteq \{a, b, c\}$, define the rank-1 matroid $r_A(S) := \mathbf{1}_{S \cap A \neq \emptyset}$, and define the uniform rank-2 matroid $u(S) := \min(|S|, 2)$ on $\{a, b, c\}$ (the matroid $U_{2,3}$).

**Lemma B.**
1. *(Exact 8-ray decomposition on a triangle.)* Let $f \in \Gamma_{\{a,b,c\}}$ be any polymatroid on three elements, and define its interaction quantity
   $$I := f(a) + f(b) + f(c) - f(ab) - f(ac) - f(bc) + f(abc).$$
   Set $w_a := f(a \mid bc)$, $w_b := f(b \mid ac)$, $w_c := f(c \mid ab)$, and:
   - if $I \ge 0$: $w_{ab} := f(a, b \mid c)$, $w_{ac} := f(a, c \mid b)$, $w_{bc} := f(b, c \mid a)$, $w_{abc} := I$, $w_u := 0$;
   - if $I < 0$: $w_{ab} := f(a, b)$, $w_{ac} := f(a, c)$, $w_{bc} := f(b, c)$, $w_{abc} := 0$, $w_u := -I$.
   Then all eight weights are nonnegative, belong to $\mathbb{Z}_{\ge 0}$ whenever $f$ is integer-valued (and to $\mathbb{Q}_{\ge 0}$ whenever $f$ is rational-valued), and satisfy the exact identity
   $$f(S) = \sum_{\emptyset \neq A \subseteq \{a,b,c\}} w_A\, r_A(S) + w_u\, u(S) \qquad \forall S \subseteq \{a, b, c\}.$$
   Consequently, if $M \in \mathbb{Z}_{>0}$ satisfies $M f \in \mathbb{Z}^{2^{\{a,b,c\}}}$ (taking $M = 1$ if $f$ is integer-valued), then $M f$ is realized as $M f(S) = \dim_{\mathbb{F}_2}\!\big(\sum_{v \in S} U_v\big)$ by subspaces $U_a, U_b, U_c$ of a finite-dimensional $\mathbb{F}_2$-vector space $W$.

2. *(Exact $\mathbb{F}_2$-subspace pushout across separators of size $\le 2$.)* Let $(W_1, \{U_v\}_{v \in V_1})$ and $(W_2, \{U'_v\}_{v \in V_2})$ be $\mathbb{F}_2$-subspace arrangements realizing integer polymatroids $G_1 \in \Gamma_{V_1}$ and $G_2 \in \Gamma_{V_2}$ that agree on $C := V_1 \cap V_2$, where $|C| \le 2$. Then there exists an explicit $\mathbb{F}_2$-subspace arrangement $(W, \{\widetilde{U}_v\}_{v \in V_1 \cup V_2})$ realizing an integer polymatroid $G \in \Gamma_{V_1 \cup V_2}$ that extends both $G_1$ and $G_2$ and is adhesive across $C$ ($G(V_1 \cup V_2) = G_1(V_1) + G_2(V_2) - G_1(C)$).

3. *(Extension on arbitrary trees of $\le 3$-element facets.)* Let $\mathcal{M}$ be any Vorob'ev marginal scenario whose facets all have size $|F| \le 3$ (so every join-tree separator has $|S_e| \le 2$). Then:
   - Every rational partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M}) \cap \mathbb{Q}^{\mathcal{M}}$ with common denominator $M \in \mathbb{Z}_{>0}$ ($M = 1$ if integer-valued) extends to a global polymatroid $g \in \Gamma_V$ such that $M g$ is $\mathbb{F}_2$-linearly representable (hence $M g \in \Gamma_V^*$ is exact base-2 entropic).
   - Every real partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ extends to a global polymatroid $g \in \Gamma_V$ (in fact, a finite nonnegative real combination of $\mathbb{F}_2$-linear polymatroids).

*Proof.*
**(1)** Nonnegativity of all eight weights is immediate from monotonicity ($f(x \mid yz) \ge 0$), submodularity ($f(x, y \mid z) \ge 0$ and $f(x, y) \ge 0$), and the case split on the sign of $I$. Integrality/rationality is immediate since every weight is an integer linear combination of values of $f$. We verify the identity on every subset $S \subseteq \{a, b, c\}$:
- For $S = \emptyset$, both sides are $0$.
- For $S = \{a, b, c\}$, $r_A(S) = 1$ for all $A \neq \emptyset$ and $u(S) = 2$:
  - If $I \ge 0$:
    $$(w_a + w_b + w_c) + (w_{ab} + w_{ac} + w_{bc}) + w_{abc} = [3f(abc) - f(ab) - f(ac) - f(bc)] + [2(f(ab)+f(ac)+f(bc)) - f(a) - f(b) - f(c) - 3f(abc)] + I = f(abc).$$
  - If $I < 0$: since $f(x, y) = f(x, y \mid z) + I$, replacing $(w_{ab}, w_{ac}, w_{bc}, w_{abc}, w_u)$ shifts the total by $3I - I + 2(-I) = 0$, so the sum is again $f(abc)$.
- For $S = \{a, b\}$ (and symmetrically $\{a,c\}, \{b,c\}$): every basis ray takes the same value on $\{a,b\}$ as on $\{a,b,c\}$ *except* $r_{\{c\}}(\{a,b\}) = 0$ (since $u(\{a,b\}) = 2 = u(\{a,b,c\})$). Hence the right-hand side equals $f(abc) - w_c = f(abc) - (f(abc) - f(ab)) = f(ab)$.
- For $S = \{a\}$ (and symmetrically $\{b\}, \{c\}$):
  - If $I \ge 0$: $w_a + w_{ab} + w_{ac} + w_{abc} = [f(abc)-f(bc)] + [f(ac)+f(bc)-f(c)-f(abc)] + [f(ab)+f(bc)-f(b)-f(abc)] + [f(a)+f(b)+f(c)-f(ab)-f(ac)-f(bc)+f(abc)] = f(a)$.
  - If $I < 0$: $w_a + w_{ab} + w_{ac} + w_u = [f(abc)-f(bc)] + [f(a)+f(b)-f(ab)] + [f(a)+f(c)-f(ac)] + [f(ab)+f(ac)+f(bc)-f(a)-f(b)-f(c)-f(abc)] = f(a)$.

For $\mathbb{F}_2$-linear representability of $M f$: each $r_A$ is realized in $\mathbb{F}_2^1$ by setting $U_v = \mathbb{F}_2^1$ for $v \in A$ and $U_v = \{0\}$ for $v \notin A$; and $U_{2,3}$ is realized in $\mathbb{F}_2^2$ by $U_a = \mathrm{span}(e_1)$, $U_b = \mathrm{span}(e_2)$, $U_c = \mathrm{span}(e_1 + e_2)$ (where every pair spans $\mathbb{F}_2^2$). Taking the direct sum of $M w_A \in \mathbb{Z}_{\ge 0}$ copies of the realization of $r_A$ and $M w_u \in \mathbb{Z}_{\ge 0}$ copies of the realization of $U_{2,3}$ yields subspaces $U_a, U_b, U_c$ in $W = \mathbb{F}_2^D$ ($D = \sum_A M w_A + 2 M w_u$) satisfying $\dim_{\mathbb{F}_2}(\sum_{v \in S} U_v) = M f(S)$ for all $S \subseteq \{a, b, c\}$. (Similarly, if a facet has size $1$ or $2$, pad with dummy zero subspaces or directly decompose into $\{r_a\}$ or $\{r_a, r_b, r_{ab}\}$.)

**(2)** Let $U_C := \sum_{v \in C} U_v \subseteq W_1$ and $U'_C := \sum_{v \in C} U'_v \subseteq W_2$. We construct an $\mathbb{F}_2$-linear isomorphism $\phi : U_C \xrightarrow{\sim} U'_C$ with $\phi(U_v) = U'_v$ for every $v \in C$:
- If $C = \emptyset$: $U_C = \{0\}$, $U'_C = \{0\}$, $\phi = 0$.
- If $C = \{a\}$: $\dim U_a = G_1(a) = G_2(a) = \dim U'_a$, so pick any $\mathbb{F}_2$-linear isomorphism $\phi : U_a \xrightarrow{\sim} U'_a$.
- If $C = \{a, b\}$: $\dim U_a = \dim U'_a$, $\dim U_b = \dim U'_b$, and $\dim(U_a + U_b) = \dim(U'_a + U'_b)$. By Grassmann's dimension formula,
  $$\dim(U_a \cap U_b) = \dim U_a + \dim U_b - \dim(U_a + U_b) = \dim(U'_a \cap U'_b).$$
  Choose a basis $\mathcal{B}_0$ of $U_a \cap U_b$, extend it to a basis $\mathcal{B}_0 \sqcup \mathcal{B}_a$ of $U_a$ and a basis $\mathcal{B}_0 \sqcup \mathcal{B}_b$ of $U_b$; then $\mathcal{B}_0 \sqcup \mathcal{B}_a \sqcup \mathcal{B}_b$ is a basis of $U_a + U_b$. Construct an analogous basis $\mathcal{B}'_0 \sqcup \mathcal{B}'_a \sqcup \mathcal{B}'_b$ of $U'_a + U'_b$ with matching block sizes $|\mathcal{B}_0| = |\mathcal{B}'_0|$, $|\mathcal{B}_a| = |\mathcal{B}'_a|$, $|\mathcal{B}_b| = |\mathcal{B}'_b|$. Define $\phi : U_a + U_b \xrightarrow{\sim} U'_a + U'_b$ as the unique linear bijection mapping $\mathcal{B}_0 \to \mathcal{B}'_0$, $\mathcal{B}_a \to \mathcal{B}'_a$, and $\mathcal{B}_b \to \mathcal{B}'_b$ bijectively. Clearly $\phi(U_a) = U'_a$ and $\phi(U_b) = U'_b$.

Now form the pushout vector space over $\mathbb{F}_2$:
$$W := (W_1 \oplus W_2) / K, \qquad K := \{(u, -\phi(u)) : u \in U_C\} \subseteq W_1 \oplus W_2,$$
with canonical maps $\iota_1(w_1) := (w_1, 0) + K$ and $\iota_2(w_2) := (0, w_2) + K$.
- *Injectivity:* If $\iota_1(w_1) = 0$, then $(w_1, 0) = (u, -\phi(u))$ for some $u \in U_C$, so $\phi(u) = 0 \implies u = 0 \implies w_1 = 0$. Symmetrically $\iota_2$ is injective.
- *Compatibility on $C$:* For every $v \in C$ and $u \in U_v$, $\iota_1(u) - \iota_2(\phi(u)) = (u, -\phi(u)) + K = 0$, so $\iota_1(U_v) = \iota_2(\phi(U_v)) = \iota_2(U'_v)$. Thus setting $\widetilde{U}_v := \iota_1(U_v)$ for $v \in V_1$ and $\widetilde{U}_v := \iota_2(U'_v)$ for $v \in V_2$ is well-defined.
- *Extension and adhesivity:* Define $G(S) := \dim_{\mathbb{F}_2}(\sum_{v \in S} \widetilde{U}_v)$ for all $S \subseteq V_1 \cup V_2$. Since subspaces of any vector space satisfy the rank polymatroid axioms (Grassmann submodularity), $G \in \Gamma_{V_1 \cup V_2}$. By injectivity of $\iota_1$, for every $S_1 \subseteq V_1$ we have $G(S_1) = \dim(\iota_1(\sum_{v \in S_1} U_v)) = \dim(\sum_{v \in S_1} U_v) = G_1(S_1)$, and symmetrically $G|_{2^{V_2}} = G_2$. Moreover, $\iota_1(W_1) \cap \iota_2(W_2) = \iota_1(U_C)$ (if $\iota_1(w_1) = \iota_2(w_2)$, then $(w_1, -w_2) \in K$, so $w_1 \in U_C$). Hence setting $X_i := \sum_{v \in V_i} \widetilde{U}_v \subseteq \iota_i(W_i)$ gives $X_1 \cap X_2 = \widetilde{U}_C$, so $G(V_1 \cup V_2) = \dim(X_1 + X_2) = \dim X_1 + \dim X_2 - \dim \widetilde{U}_C = G_1(V_1) + G_2(V_2) - G_1(C)$.

**(3)** Let $T = (\mathcal{F}, E)$ be a join tree for $\mathcal{M}$ with every facet $|F| \le 3$. For any rational $f^{\mathcal{M}} \in P(\mathcal{M}) \cap \mathbb{Q}^{\mathcal{M}}$ with common denominator $M \in \mathbb{Z}_{>0}$, every facet restriction $M f^{\mathcal{M}}|_{2^F}$ is an integer polymatroid on $|F| \le 3$ elements, hence $\mathbb{F}_2$-linearly representable by part (1). We induct on $|\mathcal{F}|$:
- Base case $|\mathcal{F}| = 1$: immediate from part (1).
- Inductive step $|\mathcal{F}| \ge 2$: choose a leaf $F_m$ of $T$ adjacent to $F' \in \mathcal{F}$, and let $T' := T \setminus \{F_m\}$ with ground set $V' := \bigcup_{F \in V(T')} F$. By RIP, $V' \cap F_m = F' \cap F_m$, which has cardinality $\le 2$ (as $F', F_m$ are distinct facets of size $\le 3$). By induction, $M f^{\mathcal{M}}|_{\overline{V(T')}^{\subseteq}}$ extends to an $\mathbb{F}_2$-subspace arrangement on $V'$, while $M f^{\mathcal{M}}|_{2^{F_m}}$ has an $\mathbb{F}_2$-subspace arrangement on $F_m$. Part (2) glues them into an $\mathbb{F}_2$-subspace arrangement on $V' \cup F_m = V$ realizing an integer polymatroid $G \in \Gamma_V$ with $G|_{\mathcal{M}} = M f^{\mathcal{M}}$. Setting $g := \frac{1}{M} G \in \Gamma_V$ extends $f^{\mathcal{M}}$.

Finally, to lift from $\mathbb{Q}$ to ALL real partial polymatroids $f^{\mathcal{M}} \in P(\mathcal{M})$: by Lemma 0(1), $P(\mathcal{M})$ is defined inside $\mathbb{R}^{\mathcal{M}}$ by finitely many homogeneous linear inequalities with integer coefficients ($x(\emptyset) = 0$, facet monotonicity, and facet submodularity) and is pointed ($P(\mathcal{M}) \subseteq \mathbb{R}_{\ge 0}^{\mathcal{M}}$, so $P(\mathcal{M}) \cap (-P(\mathcal{M})) = \{0\}$). By the Minkowski–Weyl theorem for rational pointed polyhedral cones, $P(\mathcal{M})$ is the conical hull of finitely many **rational** extreme rays $r^{(1)}, \dots, r^{(L)} \in P(\mathcal{M}) \cap \mathbb{Q}_{\ge 0}^{\mathcal{M}}$. By the rational case just proved, each $r^{(\ell)}$ extends to a global polymatroid $\hat{r}^{(\ell)} \in \Gamma_V$ (in fact a positive rational multiple of an $\mathbb{F}_2$-linear polymatroid). Writing any real $f^{\mathcal{M}} = \sum_{\ell=1}^L \lambda_\ell r^{(\ell)}$ with $\lambda_\ell \in \mathbb{R}_{\ge 0}$, the convex-cone combination $g := \sum_{\ell=1}^L \lambda_\ell \hat{r}^{(\ell)}$ belongs to $\Gamma_V$ and satisfies $g|_{\mathcal{M}} = \sum_{\ell=1}^L \lambda_\ell r^{(\ell)} = f^{\mathcal{M}}$. $\square$

---

## 3. Main Theorem 1: Complete Resolution of Fritz & Chaves (2013) Open Problem 1

**Theorem 1.** *Let $\mathcal{M} \subseteq 2^V$ be a marginal scenario with facet set $\mathcal{F} = \max(\mathcal{M})$. Every partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ is non-contextual ($P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V)$) if and only if $\mathcal{M}$ satisfies both:*
- **(C1)** *$\mathcal{M}$ is Vorob'ev (conformal with chordal 1-skeleton, equivalently $\mathcal{F}$ admits a join tree $T$ with RIP); and*
- **(C2)** *For every pair of distinct facets $F, F' \in \mathcal{F}$, $|F \cap F'| \le 2$, and whenever $|F \cap F'| = 2$, $|F| = |F'| = 3$.*

*Equivalently, $\mathcal{M}$ is obtained by gluing together single arbitrary-size cliques and $\alpha$-acyclic complexes of triangles along separators of cardinality at most $1$ in a tree structure.*

### 3.1 Proof of Sufficiency: (C1) + (C2) $\implies$ Every Partial Polymatroid is Non-Contextual

Assume $\mathcal{M}$ satisfies (C1) and (C2), and let $f^{\mathcal{M}} \in P(\mathcal{M})$ be an arbitrary real partial polymatroid. By Lemma 0(2)–(3), assume $V = \bigcup \mathcal{F} \neq \emptyset$. Let $T = (\mathcal{F}, E)$ be a join tree for $\mathcal{F}$.

Delete from $T$ every edge $e = (F, F') \in E$ whose separator $S_e = F \cap F'$ has $|S_e| \le 1$. Call the deleted edges *bridge edges* $E_{\le 1}$, and let $T_1, \dots, T_r$ be the connected components of the remaining forest $( \mathcal{F}, E \setminus E_{\le 1} )$. Contracting each subtree $T_k$ to a super-vertex yields a tree $\widetilde{T}$ on $\{T_1, \dots, T_r\}$ whose edges are precisely the bridge edges $E_{\le 1}$. For each $k \in \{1, \dots, r\}$, let $V_k := \bigcup_{F \in V(T_k)} F$ and $\mathcal{M}_k := \overline{V(T_k)}^{\subseteq}$.

**Step 1 (Extending inside each component $T_k$).** Fix $k \in \{1, \dots, r\}$.
- If $|V(T_k)| = 1$, then $T_k$ consists of a single facet $F$ (of arbitrary cardinality $|F| \ge 1$). By Lemma 0(1), $g_k := f^{\mathcal{M}}|_{2^F}$ is already a global polymatroid on $V_k = F$.
- If $|V(T_k)| \ge 2$, then every facet $F \in V(T_k)$ is incident to at least one surviving edge $e = (F, F') \in E(T_k)$ with $|F \cap F'| \ge 2$. By condition (C2), we MUST have $|F \cap F'| = 2$ and $|F| = |F'| = 3$. Hence **every** facet in $V(T_k)$ has size $3$, and $T_k$ is a join tree for $\mathcal{M}_k$! By Lemma B(3), the restricted partial polymatroid $f^{\mathcal{M}}|_{\mathcal{M}_k} \in P(\mathcal{M}_k)$ extends to a global polymatroid $g_k \in \Gamma_{V_k}$.

**Step 2 (Gluing components along the bridge tree $\widetilde{T}$).** We prove by induction on $r$ that $g_1, \dots, g_r$ glue into a global polymatroid $g \in \Gamma_V$ extending every $g_k$ (and hence $f^{\mathcal{M}}$, since $\mathcal{M} = \bigcup_{k=1}^r \mathcal{M}_k$).
- Base case $r = 1$: $g = g_1$ works immediately.
- Inductive step $r \ge 2$: pick a leaf $T_r$ of the contracted tree $\widetilde{T}$, joined to the remaining tree $\widetilde{T}' := \widetilde{T} \setminus \{T_r\}$ by a single bridge edge $e = (F_1, F_2) \in E_{\le 1}$ with $F_1 \in V(\widetilde{T}')$ and $F_2 \in V(T_r)$. Let $W_1 := \bigcup_{k=1}^{r-1} V_k$ and $W_2 := V_r$. Deleting $e$ from the original join tree $T$ splits $T$ into the two subtrees $\bigcup_{k=1}^{r-1} T_k$ and $T_r$, so by the RIP separator property,
  $$W_1 \cap W_2 = F_1 \cap F_2 = S_e, \qquad |S_e| \le 1.$$
  By induction, $g_1, \dots, g_{r-1}$ extend to a global polymatroid $\hat{g}_1 \in \Gamma_{W_1}$ agreeing with $f^{\mathcal{M}}$ on $\bigcup_{k=1}^{r-1} \mathcal{M}_k$. Since $S_e \subseteq F_1 \cap F_2 \in \mathcal{M}$, both $\hat{g}_1$ and $g_r$ agree with $f^{\mathcal{M}}$ on $2^{S_e}$. Applying **Lemma A** to $\hat{g}_1 \in \Gamma_{W_1}$ and $g_r \in \Gamma_{W_2}$ across the separator $S_e$ ($|S_e| \le 1$) produces a global polymatroid $g \in \Gamma_{W_1 \cup W_2} = \Gamma_V$ extending both $\hat{g}_1$ and $g_r$, and therefore extending $f^{\mathcal{M}}$. $\square$

### 3.2 Proof of Necessity: Failure of (C1) or (C2) $\implies$ Contextual Integer Partial Polymatroid

Suppose $\mathcal{M}$ violates either (C1) or (C2). We first show that $\mathcal{M}$ must fall into at least one of four exhaustive structural failure modes:
- **Mode 1 (Non-conformal):** $\mathcal{M}$ is not conformal.
- **Mode 2 (Conformal, non-chordal):** $\mathcal{M}$ is conformal, and its 1-skeleton $G(\mathcal{M})$ contains a chordless induced cycle $C_m$ of length $m \ge 4$.
- **Mode 3 (Vorob'ev, large join-tree separator):** $\mathcal{M}$ satisfies (C1) with join tree $T = (\mathcal{F}, E)$, and some edge $e = (H_0, H_1) \in E(T)$ has $|H_0 \cap H_1| \ge 3$.
- **Mode 4 (Vorob'ev, size-2 join-tree separator next to a $\ge 4$-facet):** $\mathcal{M}$ satisfies (C1) with join tree $T = (\mathcal{F}, E)$, every edge separator has size $\le 2$, and some edge $e = (H_0, H_1) \in E(T)$ has $|H_0 \cap H_1| = 2$ and $|H_0| \ge 4$.

**Proof of exhaustiveness.** If (C1) fails, then by the Classical Theorem either $\mathcal{M}$ is non-conformal (Mode 1) or $\mathcal{M}$ is conformal and $G(\mathcal{M})$ is non-chordal (Mode 2). Now assume (C1) holds with join tree $T = (\mathcal{F}, E)$, while (C2) fails: there exist distinct facets $F, F' \in \mathcal{F}$ with either $|F \cap F'| \ge 3$, or $|F \cap F'| = 2$ and (wlog) $|F| \ge 4$. Consider the unique path $F = H_0 - H_1 - \dots - H_p = F'$ ($p \ge 1$) in $T$. By RIP, every vertex $v \in F \cap F'$ belongs to every facet along the path, hence
$$F \cap F' \subseteq H_0 \cap H_1 =: S_e \qquad \text{for the first edge } e = (H_0, H_1) \in E(T).$$
- If $|S_e| \ge 3$ (which is forced whenever $|F \cap F'| \ge 3$), then edge $e = (H_0, H_1)$ witnesses **Mode 3**.
- Otherwise $|S_e| \le 2$; since $F \cap F' \subseteq S_e$ and $|F \cap F'| = 2$, we have $|S_e| = 2$, and since $H_0 = F$ has $|H_0| \ge 4$, edge $e = (H_0, H_1)$ witnesses **Mode 4**.

We now construct an explicit integer contextual partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ together with an exact zero-slack Shannon dual certificate of non-extendability in each of the four modes.

---

#### Failure Mode 1: Non-Conformal $\mathcal{M}$

Since $\mathcal{M}$ is non-conformal, there exists a minimal non-face $K \subseteq V_0$ of size $k := |K| \ge 3$: that is, $K \notin \mathcal{M}$, while every proper subset $S \subsetneq K$ satisfies $S \in \mathcal{M}$. Pick three distinct vertices $v_1, v_2, v_3 \in K$, and define $f_K : 2^K \setminus \{K\} \to \mathbb{Z}_{\ge 0}$ by
$$f_K(S) := \begin{cases} k - 1 & \text{if } S = K \setminus \{v_2\}, \\ \min(|S|,\, k - 2) & \text{if } S \subsetneq K,\ S \neq K \setminus \{v_2\}. \end{cases}$$
Lift $f_K$ to $f^{\mathcal{M}} : \mathcal{M} \to \mathbb{Z}_{\ge 0}$ via $f^{\mathcal{M}}(X) := f_K(X \cap K)$. Note that $X \in \mathcal{M} \implies X \cap K \neq K$ (since $K \notin \mathcal{M}$), so $f^{\mathcal{M}}$ is well-defined on $\mathcal{M}$.

- **Verification that $f^{\mathcal{M}} \in P(\mathcal{M})$:** By Lemma 0(1), take any facet $F \in \mathcal{F}$. Since $K \not\subseteq F$, there exists $w \in K \setminus F$, so $F \cap K \subseteq K \setminus \{w\}$.
  - If $w \neq v_2$, then $K \setminus \{v_2\} \not\subseteq F \cap K$, so for every $X \subseteq F$, $f^{\mathcal{M}}(X) = \min(|X \cap K|, k - 2)$, which is the pullback of the uniform matroid $U_{k-2, K}$ (a polymatroid on $F$).
  - If $w = v_2$, then $F \cap K \subseteq K \setminus \{v_2\}$, which has size $k - 1$. For $S \subseteq K \setminus \{v_2\}$: $f_K(S) = |S|$ for $|S| \le k - 2$, and $f_K(K \setminus \{v_2\}) = k - 1 = |K \setminus \{v_2\}|$! Thus $f^{\mathcal{M}}(X) = |X \cap K|$ for all $X \subseteq F$ (a modular polymatroid on $F$).
  In both cases $f^{\mathcal{M}}|_{2^F} \in \Gamma_F$, so $f^{\mathcal{M}} \in P(\mathcal{M})$.
- **Exact dual certificate of contextuality:** Suppose $g \in \Gamma_V$ extends $f^{\mathcal{M}}$. Since $K \setminus \{v_1\}, K \setminus \{v_2\}, K \setminus \{v_3\}, K \setminus \{v_1, v_3\} \subsetneq K$ all belong to $\mathcal{M}$, summing the monotonicity inequality $g(v_2 \mid K \setminus \{v_2\}) \ge 0$ and the submodularity inequality $g(v_1, v_3 \mid K \setminus \{v_1, v_3\}) \ge 0$ eliminates the single unknown $g(K)$ identically:
  $$0 \le \big[g(K) - g(K \setminus \{v_2\})\big] + \big[g(K \setminus \{v_1\}) + g(K \setminus \{v_3\}) - g(K) - g(K \setminus \{v_1, v_3\})\big]$$
  $$= -f_K(K \setminus \{v_2\}) + f_K(K \setminus \{v_1\}) + f_K(K \setminus \{v_3\}) - f_K(K \setminus \{v_1, v_3\}) = -(k-1) + (k-2) + (k-2) - (k-2) = -1,$$
  a contradiction! (For $k = 3$, this specializes to Fritz & Chaves's triangle witness $f(v_i) = 1$, $f(v_1 v_2) = f(v_2 v_3) = 1$, $f(v_1 v_3) = 2$.)

---

#### Failure Mode 2: Conformal $\mathcal{M}$ with Non-Chordal 1-Skeleton

Let $C_m = (v_1, v_2, \dots, v_m)$ ($m \ge 4$) be an induced chordless cycle in $G(\mathcal{M})$, with vertex set $U = \{v_1, \dots, v_m\}$ and cyclic edges $\{v_i, v_{i+1}\} \in \mathcal{M}$ ($i = 1, \dots, m$, indices mod $m$). Because $C_m$ has no chords, for every $X \in \mathcal{M}$ the intersection $X \cap U$ is a clique in $C_m$, hence has size $|X \cap U| \le 2$ and is either $\emptyset$, a singleton $\{v_i\}$, or a cycle edge $\{v_i, v_{i+1}\}$. Define $f_{C_m}$ on all such subsets by
$$f_{C_m}(\emptyset) := 0, \qquad f_{C_m}(\{v_i\}) := 1\ (1 \le i \le m), \qquad f_{C_m}(\{v_i, v_{i+1}\}) := 1\ (1 \le i \le m-1), \qquad f_{C_m}(\{v_m, v_1\}) := 2,$$
and lift via $f^{\mathcal{M}}(X) := f_{C_m}(X \cap U)$.

- **Verification that $f^{\mathcal{M}} \in P(\mathcal{M})$:** On any facet $F \in \mathcal{F}$, $|F \cap U| \le 2$: if $|F \cap U| \le 1$ then $f^{\mathcal{M}}(X) = |X \cap U|$ (modular); if $F \cap U = \{v_i, v_{i+1}\}$ ($1 \le i \le m-1$) then $f^{\mathcal{M}}(X) = \mathbf{1}_{X \cap \{v_i, v_{i+1}\} \neq \emptyset}$ (rank-1 matroid $r_{\{v_i, v_{i+1}\}}$); if $F \cap U = \{v_m, v_1\}$ then $f^{\mathcal{M}}(X) = |X \cap \{v_m, v_1\}|$ (modular). Thus $f^{\mathcal{M}} \in P(\mathcal{M})$.
- **Exact dual certificate (Fritz & Chaves 2013, Proposition 5.1, $m$-cycle inequality):** If $g \in \Gamma_V$ extends $f^{\mathcal{M}}$, telescope the $m - 1$ elementary Shannon inequalities (specifically, for $j = 2, \dots, m - 1$, $g(v_{j+1}, \{v_1, \dots, v_{j-1}\} \mid v_j) = \sum_{r=1}^{j-1} \dots$, or explicitly the exact $(m-1)$-term submodularity/monotonicity telescoping sum):
  $$0 \le \sum_{j=2}^{m-1} \big[g(\{v_1, \dots, v_j\}) + g(\{v_j, v_{j+1}\}) - g(\{v_1, \dots, v_{j+1}\}) - g(\{v_j\})\big] + \big[g(\{v_1, \dots, v_m\}) - g(\{v_m, v_1\})\big].$$
  Every unobserved prefix sum $g(\{v_1, \dots, v_j\})$ for $3 \le j \le m$ cancels identically, leaving
  $$0 \le \sum_{j=1}^{m-1} g(\{v_j, v_{j+1}\}) - \sum_{j=2}^{m-1} g(\{v_j\}) - g(\{v_m, v_1\}) = (m - 1) \cdot 1 - (m - 2) \cdot 1 - 2 = -1,$$
  a contradiction! (Note that each term $g(\{v_1,\dots,v_j\}) + g(\{v_j, v_{j+1}\}) - g(\{v_1,\dots,v_{j+1}\}) - g(\{v_j\}) \ge 0$ is a single submodularity inequality on $\{v_1,\dots,v_j\}$ and $\{v_j,v_{j+1}\}$, and $g(\{v_1,\dots,v_m\}) - g(\{v_m,v_1\}) \ge 0$ is a single monotonicity inequality.)

---

#### Failure Mode 3: Vorob'ev $\mathcal{M}$ with a Join-Tree Separator of Size $|S_e| \ge 3$

Let $e = (H_0, H_1) \in E(T)$ be a join-tree edge with $|S_e| = |H_0 \cap H_1| \ge 3$. Deleting $e$ splits $T$ into subtrees $T_1$ (containing $H_0$) and $T_2$ (containing $H_1$) with unions $W_1 = \bigcup_{F \in V(T_1)} F$ and $W_2 = \bigcup_{F \in V(T_2)} F$ satisfying $W_1 \cap W_2 = S_e$. Because $H_0, H_1$ are distinct maximal facets, both $H_0 \setminus S_e \subseteq W_1 \setminus W_2$ and $H_1 \setminus S_e \subseteq W_2 \setminus W_1$ are non-empty. Pick three distinct elements $a, b, c \in S_e$, an element $x \in H_0 \setminus S_e$, and an element $y \in H_1 \setminus S_e$, and set $Z := \{a, b, c, x, y\}$.

Following Csirmaz (2020, Theorem 10 and Example 14), define the base integer polymatroid $f_0$ on $\{a, b, c\}$ by
$$f_0(\emptyset) = 0, \qquad f_0(a) = f_0(b) = f_0(c) = 2, \qquad f_0(ab) = f_0(ac) = f_0(bc) = f_0(abc) = 3,$$
and extend $f_0$ to $f_x \in \Gamma_{\{a,b,c,x\}}$ and $f_y \in \Gamma_{\{a,b,c,y\}}$ via the integer excess functions $f_x(Ax) = f_0(A) + e_x(A)$ and $f_y(Ay) = f_0(A) + e_y(A)$ ($A \subseteq \{a, b, c\}$):
$$e_x(A) := \begin{cases} 1 & \text{if } A = \emptyset, \\ 0 & \text{otherwise}, \end{cases} \qquad e_y(A) := \begin{cases} 1 & \text{if } A \in \{\emptyset, \{c\}\}, \\ 0 & \text{otherwise}. \end{cases}$$
Now define $f^{\mathcal{M}} : \mathcal{M} \to \mathbb{Z}_{\ge 0}$: for every $S \in \mathcal{M}$, $S$ lies in some facet $F \in \mathcal{F} = V(T_1) \sqcup V(T_2)$, so either $S \subseteq W_1$ or $S \subseteq W_2$. Set
$$f^{\mathcal{M}}(S) := \begin{cases} f_x(S \cap Z) & \text{if } S \subseteq W_1, \\ f_y(S \cap Z) & \text{if } S \subseteq W_2. \end{cases}$$

- **Well-definedness and $f^{\mathcal{M}} \in P(\mathcal{M})$:** If $S \subseteq W_1$, then $y \notin S$ so $S \cap Z \subseteq \{a, b, c, x\}$; if $S \subseteq W_2$, then $x \notin S$ so $S \cap Z \subseteq \{a, b, c, y\}$. On the overlap $S \subseteq W_1 \cap W_2 = S_e$, we have $S \cap Z \subseteq \{a, b, c\}$ where $f_x = f_0 = f_y$, so $f^{\mathcal{M}}$ is well-defined. Moreover, $f_0$ satisfies $f_0(i, j) = 1$ and $f_0(i, j \mid k) = 1$ for all distinct $i, j, k \in \{a,b,c\}$ and $f_0(i \mid jk) = 0$; direct check (Csirmaz 2020, Examples 5–6, verified on all $2^4$ subsets in `verify.py`) confirms $f_x \in \Gamma_{\{a,b,c,x\}}$ and $f_y \in \Gamma_{\{a,b,c,y\}}$. On each facet $F \in V(T_1)$ (resp. $V(T_2)$), $f^{\mathcal{M}}|_{2^F}$ is the pullback of $f_x$ (resp. $f_y$) along $S \mapsto S \cap Z$, hence belongs to $\Gamma_F$. By Lemma 0(1), $f^{\mathcal{M}} \in P(\mathcal{M})$.
- **Exact 8-term Shannon dual certificate (adapted from Csirmaz 2020, Theorem 10, eq. (3)):** Suppose $g \in \Gamma_V$ extends $f^{\mathcal{M}}$. Since $\{a,b,c,x\} \subseteq H_0 \in \mathcal{M}$ and $\{a,b,c,y\} \subseteq H_1 \in \mathcal{M}$, the restriction $g|_{2^Z}$ is a 5-element polymatroid agreeing with $f_x$ on $2^{\{a,b,c,x\}}$ and with $f_y$ on $2^{\{a,b,c,y\}}$. Consider the nonnegative combination of 8 elementary Shannon inequalities on $Z$:
  $$\mathcal{D}_3(g) := g(a, b \mid xy) + g(x, y \mid a) + g(x, y \mid b) + g(c, y \mid x) + g(a, x \mid cy) + g(b, x \mid acy) + g(c, x \mid aby) + 2\, g(x \mid abcy) \ge 0.$$
  Expanding every term into raw subset values $g(S)$:
  - $g(a, b \mid xy) = g(axy) + g(bxy) - g(abxy) - g(xy)$,
  - $g(x, y \mid a) = g(ax) + g(ay) - g(axy) - g(a)$,
  - $g(x, y \mid b) = g(bx) + g(by) - g(bxy) - g(b)$,
  - $g(c, y \mid x) = g(cx) + g(xy) - g(cxy) - g(x)$,
  - $g(a, x \mid cy) = g(acy) + g(cxy) - g(acxy) - g(cy)$,
  - $g(b, x \mid acy) = g(abcy) + g(acxy) - g(abcxy) - g(acy)$,
  - $g(c, x \mid aby) = g(abcy) + g(abxy) - g(abcxy) - g(aby)$,
  - $2\, g(x \mid abcy) = 2\, g(abcxy) - 2\, g(abcy)$.

  Every single one of the **8 unobserved subsets** containing $\{x, y\}$ cancels with exact coefficient $0$:
  - $g(xy): -1 + 1 = 0$; $g(axy): +1 - 1 = 0$; $g(bxy): +1 - 1 = 0$; $g(cxy): -1 + 1 = 0$;
  - $g(abxy): -1 + 1 = 0$; $g(acxy): -1 + 1 = 0$; $g(bcxy): 0$; $g(abcxy): -1 - 1 + 2 = 0$.

  Collecting the remaining (all observed!) terms yields the exact algebraic identity
  $$\mathcal{D}_3(g) = \big[g(ax) + g(bx) + g(cx) - g(x)\big] + \big[g(ay) + g(by) - g(cy) - g(aby)\big] - g(a) - g(b)$$
  $$= f_x(a, x \mid c) + f_x(a, b \mid x) + f_y(a, b \mid y) + f_y(c, y) + f_x(b, x \mid ac) + f_x(c, x \mid ab) + 2 f_x(x \mid abc) - f_0(a, b).$$
  Evaluating on our integer witness $(f_x, f_y)$:
  $g(ax)=2$, $g(bx)=2$, $g(cx)=2$, $g(x)=1$; $g(ay)=2$, $g(by)=2$, $g(cy)=3$, $g(aby)=3$; $g(a)=2$, $g(b)=2$, giving
  $$0 \le \mathcal{D}_3(g) = (2 + 2 + 2 - 1) + (2 + 2 - 3 - 3) - 2 - 2 = 5 - 2 - 4 = -1,$$
  a contradiction!

---

#### Failure Mode 4: Vorob'ev $\mathcal{M}$ with a Join-Tree Separator of Size $2$ Incident to a Facet of Size $\ge 4$

Let $e = (H_0, H_1) \in E(T)$ be a join-tree edge with $S_e = H_0 \cap H_1 = \{a, b\}$ and $|H_0| \ge 4$. Deleting $e$ splits $T$ into $T_1$ ($H_0 \in V(T_1)$) and $T_2$ ($H_1 \in V(T_2)$) with unions $W_1, W_2$ satisfying $W_1 \cap W_2 = \{a, b\}$. Since $|H_0 \setminus \{a, b\}| = |H_0| - 2 \ge 2$ and $|H_1 \setminus \{a, b\}| \ge 1$ (by facet maximality), pick two distinct vertices $x_1, x_2 \in H_0 \setminus \{a, b\} \subseteq W_1 \setminus W_2$ and one vertex $y \in H_1 \setminus \{a, b\} \subseteq W_2 \setminus W_1$, and set $Z := \{a, b, x_1, x_2, y\}$.

Following Matúš (2007, Remark 6) and Csirmaz (2020, Theorems 16–17), define the integer Vámos-ray polymatroid $f_X \in \Gamma_{\{a, b, x_1, x_2\}}$ and the integer 3-element polymatroid $f_y \in \Gamma_{\{a, b, y\}}$ agreeing on $\{a, b\}$ ($f(a) = f(b) = 2$, $f(ab) = 3$) by:
- On $\{a, b, x_1, x_2\}$:
  $$f_X(\emptyset) = 0, \qquad f_X(\text{singleton}) = 2, \qquad f_X(x_1 x_2) = 4, \qquad f_X(\text{all other 5 pairs}) = 3, \qquad f_X(|S| \ge 3) = 4.$$
- On $\{a, b, y\}$:
  $$f_y(\emptyset) = 0, \qquad f_y(y) = 1, \qquad f_y(a) = f_y(b) = 2, \qquad f_y(ay) = f_y(by) = 2, \qquad f_y(ab) = f_y(aby) = 3.$$
  (Equivalently, $f_y(Ay) = f_0(A) + e_y(A)$ with $e_y(\emptyset) = 1$ and $e_y(A) = 0$ for $A \neq \emptyset$.)

Lift to $f^{\mathcal{M}} : \mathcal{M} \to \mathbb{Z}_{\ge 0}$ by setting $f^{\mathcal{M}}(S) := f_X(S \cap Z)$ if $S \subseteq W_1$, and $f^{\mathcal{M}}(S) := f_y(S \cap Z)$ if $S \subseteq W_2$.

- **Well-definedness and $f^{\mathcal{M}} \in P(\mathcal{M})$:** If $S \subseteq W_1$ then $y \notin S$ so $S \cap Z \subseteq \{a, b, x_1, x_2\}$; if $S \subseteq W_2$ then $x_1, x_2 \notin S$ so $S \cap Z \subseteq \{a, b, y\}$; on $S \subseteq W_1 \cap W_2 = \{a, b\}$, both equal $f_0$ ($f_0(\emptyset) = 0, f_0(a)=f_0(b)=2, f_0(ab)=3$). Direct verification (all elementary inequalities checked in `verify.py`) shows $f_X \in \Gamma_{\{a,b,x_1,x_2\}}$ (the celebrated Vámos extreme ray $v_4$, satisfying $f_X[a, b, x_1, x_2] = 0 + 0 + 0 - 1 = -1$) and $f_y \in \Gamma_{\{a,b,y\}}$. Pulling back to each facet gives $f^{\mathcal{M}} \in P(\mathcal{M})$ by Lemma 0(1).
- **Exact 11-term Shannon dual certificate (adapted from Csirmaz 2020, Theorem 16):** Suppose $g \in \Gamma_V$ extends $f^{\mathcal{M}}$. Since $\{a, b, x_1, x_2\} \subseteq H_0 \in \mathcal{M}$ and $\{a, b, y\} \subseteq H_1 \in \mathcal{M}$, $g|_{2^Z}$ is a 5-element polymatroid agreeing with $f_X$ on $2^{\{a,b,x_1,x_2\}}$ and with $f_y$ on $2^{\{a,b,y\}}$. Consider the sum of 11 elementary Shannon inequalities on $Z$:
  $$\begin{aligned}
  \mathcal{D}_2(g) :=\;& g(x_2, y \mid b) + g(x_1, x_2 \mid y) + g(a, b \mid x_2 y) + g(a, y \mid x_1 x_2) \\
  &+ g(x_1, y \mid a) + g(x_2, y \mid a) + g(x_1, y \mid b) + g(a, b \mid x_1 y) \\
  &+ g(y \mid a b x_1) + g(y \mid a b x_2) + g(y \mid a x_1 x_2) \ge 0.
  \end{aligned}$$
  Expanding every term into raw subset values $g(S)$:
  1. $g(x_2, y \mid b) = g(b x_2) + g(by) - g(b x_2 y) - g(b)$,
  2. $g(x_1, x_2 \mid y) = g(x_1 y) + g(x_2 y) - g(x_1 x_2 y) - g(y)$,
  3. $g(a, b \mid x_2 y) = g(a x_2 y) + g(b x_2 y) - g(a b x_2 y) - g(x_2 y)$,
  4. $g(a, y \mid x_1 x_2) = g(a x_1 x_2) + g(x_1 x_2 y) - g(a x_1 x_2 y) - g(x_1 x_2)$,
  5. $g(x_1, y \mid a) = g(a x_1) + g(ay) - g(a x_1 y) - g(a)$,
  6. $g(x_2, y \mid a) = g(a x_2) + g(ay) - g(a x_2 y) - g(a)$,
  7. $g(x_1, y \mid b) = g(b x_1) + g(by) - g(b x_1 y) - g(b)$,
  8. $g(a, b \mid x_1 y) = g(a x_1 y) + g(b x_1 y) - g(a b x_1 y) - g(x_1 y)$,
  9. $g(y \mid a b x_1) = g(a b x_1 y) - g(a b x_1)$,
  10. $g(y \mid a b x_2) = g(a b x_2 y) - g(a b x_2)$,
  11. $g(y \mid a x_1 x_2) = g(a x_1 x_2 y) - g(a x_1 x_2)$.

  Every single one of the **12 unobserved subsets** (those containing $y$ together with at least one of $x_1, x_2$) cancels with exact coefficient $0$:
  - $x_1 y$: $+1 - 1 = 0$; $x_2 y$: $+1 - 1 = 0$; $x_1 x_2 y$: $-1 + 1 = 0$;
  - $a x_1 y$: $-1 + 1 = 0$; $a x_2 y$: $+1 - 1 = 0$; $a x_1 x_2 y$: $-1 + 1 = 0$;
  - $b x_1 y$: $-1 + 1 = 0$; $b x_2 y$: $-1 + 1 = 0$; $b x_1 x_2 y$: $0$;
  - $a b x_1 y$: $-1 + 1 = 0$; $a b x_2 y$: $-1 + 1 = 0$; $a b x_1 x_2 y$: $0$.

  Collecting the remaining (all observed!) terms yields the exact identity
  $$\begin{aligned}
  \mathcal{D}_2(g) &= \big[g(a x_1) + g(b x_1) - g(a b x_1) + g(a x_2) + g(b x_2) - g(a b x_2) - g(x_1 x_2) - 2 g(a) - 2 g(b)\big] + \big[2 g(ay) + 2 g(by) - g(y)\big] \\
  &= f_X[a, b, x_1, x_2] + f_y(y, a \mid b) + f_y(y, b \mid a) + f_y(a, b \mid y) + 3\, f_y(y \mid ab).
  \end{aligned}$$
  Evaluating on $(f_X, f_y)$: $f_X[a, b, x_1, x_2] = -1$, $f_y(y, a \mid b) = 3 + 2 - 3 - 2 = 0$, $f_y(y, b \mid a) = 0$, $f_y(a, b \mid y) = 2 + 2 - 3 - 1 = 0$, and $f_y(y \mid ab) = 3 - 3 = 0$ (or directly from raw values: $[3 + 3 - 4 + 3 + 3 - 4 - 4 - 4 - 4] + [4 + 4 - 1] = -8 + 7 = -1$), yielding
  $$0 \le \mathcal{D}_2(g) = -1,$$
  a contradiction!

This completes the proof of Theorem 1. $\square$

---

## 4. Main Theorem 2: Sharp Dimension Threshold ($n \le 4$ vs. $n \ge 5$) and Exhaustive Classification

**Theorem 2.**
1. *For every $n \le 4$, a marginal scenario $\mathcal{M} \subseteq 2^{[n]}$ is polymatroid-non-contextual if and only if it is Vorob'ev.*
2. *For every $n \ge 5$, the polymatroid-non-contextual marginal scenarios form a strict subset of the Vorob'ev marginal scenarios.*
3. *Across all $208$ unlabeled full-support marginal scenarios ($\bigcup \mathcal{M} = [n]$) for $n \in \{1, 2, 3, 4, 5\}$, the exact classification counts are:*

| $n$ | Unlabeled full-support scenarios | Vorob'ev (C1) | Polymatroid-non-contextual (C1+C2) | Separating (Vorob'ev $\setminus$ PolyNC) | Almost-entropic within PolyNC ($\max|F|\le 3$) |
|---:|---:|---:|---:|---:|---:|
| $1$ | $1$ | $1$ | $1$ | $0$ | $1$ |
| $2$ | $2$ | $2$ | $2$ | $0$ | $2$ |
| $3$ | $5$ | $4$ | $4$ | $0$ | $4$ |
| $4$ | $20$ | $10$ | $10$ | $0$ | $9$ |
| $5$ | $180$ | $27$ | $25$ | **$2$** | $22$ |

*At $n = 5$, the exact two separating Vorob'ev marginal scenarios (up to vertex relabeling) are:*
$$\mathcal{M}_{2\text{-sep}} = \overline{\{\{1,2,3\}, \{1,2,4,5\}\}}^{\subseteq} \quad (\text{Failure Mode 4}) \qquad \text{and} \qquad \mathcal{M}_{3\text{-sep}} = \overline{\{\{1,2,3,4\}, \{1,2,3,5\}\}}^{\subseteq} \quad (\text{Failure Mode 3}).$$

*Proof.*
**(1)** Suppose $n \le 4$ and let $F, F' \in \mathcal{F}$ be any two distinct facets of $\mathcal{M} \subseteq 2^{[n]}$. By maximality, $|F \setminus F'| \ge 1$ and $|F' \setminus F| \ge 1$. Since $F \cap F'$, $F \setminus F'$, and $F' \setminus F$ are pairwise disjoint subsets of $[n]$,
$$|F \cap F'| + |F \setminus F'| + |F' \setminus F| = |F \cup F'| \le n \le 4.$$
Hence $|F \cap F'| \le 4 - 1 - 1 = 2$. Moreover, if $|F \cap F'| = 2$, then $|F \setminus F'| + |F' \setminus F| \le 2$ with both summands $\ge 1$, forcing $|F \setminus F'| = |F' \setminus F| = 1$, hence $|F| = |F'| = 3$. Thus condition (C2) holds automatically for all $n \le 4$, so by Theorem 1, polymatroid-non-contextuality is equivalent to (C1).

**(2)** For any $n \ge 5$, consider $\mathcal{M}^{(n)}_{3\text{-sep}} := \overline{\{\{1,2,3,4\}, \{1,2,3,5\}, \{6\}, \dots, \{n\}\}}^{\subseteq}$ (or simply $\{1,2,3,4\}, \{1,2,3,5\}$ on $[n]$ with unused vertices). It is Vorob'ev (join tree of two facets plus isolated vertices), yet violates (C2) via $|\{1,2,3,4\} \cap \{1,2,3,5\}| = 3$, hence is contextual for polymatroids by Theorem 1.

**(3)** Established by exhaustive machine-verified canonical enumeration over all antichains $\mathcal{F} \subseteq 2^{[n]}$ with $\bigcup \mathcal{F} = [n]$ up to $S_n$-symmetry in `verify.py` (which verifies agreement of Graham's reduction, conformal+chordal, and explicit join-tree construction on all $208$ unlabeled complexes, and explicitly instantiates and verifies a contextual integer witness + exact dual certificate for every single one of the $166$ non-polymatroid-non-contextual complexes across $n = 1..5$). $\square$

---

## 5. Main Theorem 3: Dual Entropic Realizability Dichotomy on PolyNC Scenarios (Open Problem 3 Within PolyNC)

**Theorem 3.** *Let $\mathcal{M} \subseteq 2^V$ be any polymatroid-non-contextual marginal scenario (satisfying (C1) and (C2)), with facet set $\mathcal{F} = \max(\mathcal{M})$.*
1. *(Almost-entropic / Shannon-type threshold $\max |F| \le 3$, and exact $\mathbb{F}_2$-realization for integer data):* Every linear entropic inequality involving only $\{H(A_S) : S \in \mathcal{M}\}$ is Shannon-type — equivalently,
   $$P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V) = \pi_{\mathcal{M}}(\overline{\Gamma}_V^*)$$
   — **if and only if** $\max_{F \in \mathcal{F}} |F| \le 3$. Moreover:
   - When $\max_{F \in \mathcal{F}} |F| \le 3$, every **integer-valued** partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M}) \cap \mathbb{Z}^{\mathcal{M}}$ extends to a global $\mathbb{F}_2$-linear entropic vector $h \in \Gamma_V^*$ realized explicitly by $A_v = G_v^T X$ ($X \sim \mathrm{Unif}(\mathbb{F}_2^D)$) with $H_2(A_S) = \dim_{\mathbb{F}_2}(\sum_{v \in S} \widetilde{U}_v)$ for all $S \subseteq V$.
   - When $\max_{F \in \mathcal{F}} |F| \ge 4$, $\pi_{\mathcal{M}}(\overline{\Gamma}_V^*) \subsetneq \pi_{\mathcal{M}}(\Gamma_V) = P(\mathcal{M})$: specifically, the Vámos-derived integer non-contextual partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ violates the original Zhang–Yeung (1998, Theorem 3, eq. (21)) non-Shannon inequality ($2 > 1$).
2. *(Literal exact real-entropic threshold $\max |F| \le 2$):* Every **real-valued** partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ is realized **exactly** as an entropic polymatroid — i.e.,
   $$P(\mathcal{M}) = \pi_{\mathcal{M}}(\Gamma_V^*)$$
   — **if and only if** $\max_{F \in \mathcal{F}} |F| \le 2$ (equivalently, $\mathcal{M}$ is a forest, i.e., a collection of isolated vertices and acyclic edges).

*Proof.*
**(1)** Suppose $\max_{F \in \mathcal{F}} |F| \le 3$. Let $f^{\mathcal{M}} \in P(\mathcal{M}) \cap \mathbb{Q}^{\mathcal{M}}$ have common denominator $M \in \mathbb{Z}_{>0}$ ($M = 1$ when $f^{\mathcal{M}}$ is integer-valued). By Lemma B(3), $M f^{\mathcal{M}}$ extends to an integer global polymatroid $G \in \Gamma_V$ realized by subspaces $\widetilde{U}_v \subseteq \mathbb{F}_2^D$ ($v \in V$) via $G(S) = \dim_{\mathbb{F}_2}(\sum_{v \in S} \widetilde{U}_v)$ (for any unused vertex $u \notin V_0$, set $\widetilde{U}_u = \{0\}$).

For each $v \in V$, let $G_v \in \mathbb{F}_2^{D \times d_v}$ be a matrix whose columns form a basis of $\widetilde{U}_v$ ($d_v = \dim_{\mathbb{F}_2} \widetilde{U}_v$). Draw $X \sim \mathrm{Unif}(\mathbb{F}_2^D)$ and define the random variables $A_v := G_v^T X \in \mathbb{F}_2^{d_v}$. For every subset $S \subseteq V$, the joint vector $A_S = G_S^T X$ is the image of $X$ under the linear map $G_S^T : \mathbb{F}_2^D \to \mathbb{F}_2^{\sum_{v \in S} d_v}$, whose rank equals the column rank $r(S) := \dim_{\mathbb{F}_2}(\sum_{v \in S} \widetilde{U}_v) = G(S)$. Because $G_S^T$ is linear over $\mathbb{F}_2$, its image has size $2^{r(S)}$ and every fiber is an affine coset of $\ker(G_S^T)$ of identical cardinality $2^{D - r(S)}$. Hence $A_S$ is uniformly distributed on a set of size $2^{r(S)}$, giving the exact base-2 Shannon entropy
$$H_2(A_S) = \log_2\!\big(2^{r(S)}\big) = r(S) = G(S) = M \cdot f^{\mathcal{M}}(S) \qquad \forall S \in \mathcal{M}.$$
When $f^{\mathcal{M}}$ is integer-valued ($M = 1$), this gives $f^{\mathcal{M}} \in \pi_{\mathcal{M}}(\Gamma_V^*)$ directly!

For any rational $f^{\mathcal{M}}$ (with $M \ge 1$) and any real scalar $\lambda > 0$, we recall the 3-line Zhang–Yeung (1997, Theorem 1) scaling argument showing $\lambda G \in \overline{\Gamma}_V^*$: for integer $k > \lambda$, let $Z_k \sim \mathrm{Bernoulli}(\lambda / k)$ be independent of $k$ i.i.d. copies $A^{(1)}, \dots, A^{(k)}$ of $A$, and set $B^{(k)}_v := (A^{(1)}_v, \dots, A^{(k)}_v)$ if $Z_k = 1$ and $B^{(k)}_v := \bot$ (a fresh deterministic symbol) if $Z_k = 0$. For every non-empty $S \subseteq V$, $Z_k$ is determined by $B^{(k)}_S$, so by the chain rule
$$H_2(B^{(k)}_S) = H_2(\lambda / k) + (\lambda / k) \cdot k H_2(A_S) = H_2(\lambda / k) + \lambda G(S) \xrightarrow[k \to \infty]{} \lambda G(S),$$
while $H_2(B^{(k)}_\emptyset) = 0$. Hence $\lambda G \in \overline{\Gamma}_V^*$. Taking $\lambda = 1/M$ gives $f^{\mathcal{M}} \in \pi_{\mathcal{M}}(\overline{\Gamma}_V^*)$ for every rational $f^{\mathcal{M}} \in P(\mathcal{M}) \cap \mathbb{Q}^{\mathcal{M}}$. Since $\overline{\Gamma}_V^*$ is a convex cone (addition via independent random variables, scaling as above) and $P(\mathcal{M})$ is generated by its finitely many rational extreme rays (Minkowski–Weyl), it follows that $P(\mathcal{M}) \subseteq \pi_{\mathcal{M}}(\overline{\Gamma}_V^*) \subseteq \pi_{\mathcal{M}}(\Gamma_V) = P(\mathcal{M})$. Because a linear inequality $\sum_{S \in \mathcal{M}} c_S H(A_S) \ge 0$ holds on $\Gamma_V^*$ iff it holds on $\overline{\Gamma}_V^*$, it holds on $\Gamma_V^*$ iff it holds on $P(\mathcal{M})$, i.e., iff it is a nonnegative linear combination of the facet-local elementary Shannon inequalities (Farkas's lemma).

Conversely, suppose $\mathcal{M}$ has a facet $F \in \mathcal{F}$ with $|F| \ge 4$. Pick four distinct elements $\{a, b, c, d\} \subseteq F$, and define the global integer polymatroid $v \in \Gamma_V$ by pulling back the 4-element Vámos polymatroid $v_4$ on $\{a, b, c, d\}$:
$$v_4(\emptyset) = 0, \qquad v_4(\text{singleton}) = 2, \qquad v_4(ab) = 4, \qquad v_4(\text{all other 5 pairs}) = 3, \qquad v_4(|S| \ge 3) = 4,$$
and setting $v(X) := v_4(X \cap \{a, b, c, d\})$ for all $X \subseteq V$. Its restriction $f^{\mathcal{M}} := v|_{\mathcal{M}}$ is manifestly non-contextual ($f^{\mathcal{M}} \in \pi_{\mathcal{M}}(\Gamma_V) = P(\mathcal{M})$), and every subset of $\{a, b, c, d\}$ belongs to $2^F \subseteq \mathcal{M}$. By Zhang & Yeung (1998, Theorem 3, eq. (21)), every entropic (and hence every almost-entropic) vector $h \in \overline{\Gamma}_V^*$ satisfies the four-variable non-Shannon inequality
$$2\, h(c, d) \le h(a, b) + h(a, cd) + 3\, h(c, d \mid a) + h(c, d \mid b).$$
Evaluating on $v_4$:
- $v_4(c, d) = 2 + 2 - 3 = 1$, so $\mathrm{LHS} = 2 \cdot 1 = 2$;
- $v_4(a, b) = 2 + 2 - 4 = 0$;
- $v_4(a, cd) = v_4(a) + v_4(cd) - v_4(acd) = 2 + 3 - 4 = 1$;
- $v_4(c, d \mid a) = v_4(ac) + v_4(ad) - v_4(acd) - v_4(a) = 3 + 3 - 4 - 2 = 0$;
- $v_4(c, d \mid b) = v_4(bc) + v_4(bd) - v_4(bcd) - v_4(b) = 3 + 3 - 4 - 2 = 0$.
Therefore $\mathrm{LHS} = 2 > 1 = \mathrm{RHS}$ (violation $+1$). Thus $f^{\mathcal{M}} \notin \pi_{\mathcal{M}}(\overline{\Gamma}_V^*)$.

**(2)** First, suppose $\mathcal{M}$ has a facet $F \in \mathcal{F}$ with $|F| \ge 3$, and pick three distinct vertices $\{a, b, c\} \subseteq F$. Pull back $\frac{1}{2} U_{2,3}$ onto $\{a, b, c\}$ by setting $h(X) := \frac{1}{2}\min(|X \cap \{a, b, c\}|, 2)$ for all $X \subseteq V$. Then $h|_{\mathcal{M}} \in P(\mathcal{M})$ is non-contextual, yet $h|_{\mathcal{M}} \notin \pi_{\mathcal{M}}(\Gamma_V^*)$: any exact entropic realization $(A_v)_{v \in V}$ must satisfy $H_2(A_a) = H_2(A_b) = H_2(A_c) = \frac{1}{2}$ and $H_2(A_{ab}) = H_2(A_{ac}) = H_2(A_{bc}) = H_2(A_{abc}) = 1$, so $A_a, A_b, A_c$ are pairwise independent and each is a deterministic function of the other two (since $H_2(A_a \mid A_b, A_c) = H_2(A_b \mid A_a, A_c) = H_2(A_c \mid A_a, A_b) = 0$). Writing $A_a = \psi(A_b, A_c)$ and $A_c = \phi(A_a, A_b)$ almost surely, pairwise independence implies every $(b_0, c_0) \in \operatorname{supp}(A_b) \times \operatorname{supp}(A_c)$ occurs with positive probability $P(A_b = b_0) P(A_c = c_0) > 0$ and uniquely determines $a_0 := \psi(b_0, c_0) \in \operatorname{supp}(A_a)$, while $(a_0, b_0)$ uniquely determines $c_0 = \phi(a_0, b_0)$. Therefore, for every $(b_0, c_0) \in \operatorname{supp}(A_b) \times \operatorname{supp}(A_c)$,
$$P(A_b = b_0)\, P(A_c = c_0) = P(A_a = a_0, A_b = b_0, A_c = c_0) = P(A_a = a_0, A_b = b_0) = P(A_a = a_0)\, P(A_b = b_0),$$
and dividing by $P(A_b = b_0) > 0$ yields $P(A_c = c_0) = P(A_a = \psi(b_0, c_0))$. By symmetry, $P(A_b = b_0) = P(A_a = \psi(b_0, c_0)) = P(A_c = c_0)$ for every pair $(b_0, c_0) \in \operatorname{supp}(A_b) \times \operatorname{supp}(A_c)$. Hence $A_a, A_b, A_c$ are all uniform on a common finite integer support size $m \ge 1$, forcing $H_2(A_a) = \log_2 m \neq \frac{1}{2}$ (as $\sqrt{2} \notin \mathbb{Z}$), contradiction. (Compare the matroidal entropy characterization in `arXiv:2306.17041`.)

Conversely, suppose $\mathcal{M}$ satisfies (C1)+(C2) and $\max_{F \in \mathcal{F}} |F| \le 2$. Because $\mathcal{M}$ is conformal and its 1-skeleton $G(\mathcal{M}) = (V, E)$ is chordal with no 3-cliques (triangles), $G(\mathcal{M})$ has no cycles of length $\ge 3$, so $G(\mathcal{M})$ is a **forest**. Let $f^{\mathcal{M}} \in P(\mathcal{M})$ be **any** real-valued partial polymatroid. For each $v \in V$, let $s_v := f(\{v\}) \ge 0$, and for each edge $e = \{u, v\} \in E$, let $m_e := f(\{u\}) + f(\{v\}) - f(\{u, v\})$; by monotonicity and submodularity on $\{u, v\} \in \mathcal{M}$, we have $0 \le m_e \le \min(s_u, s_v)$. Order the distinct positive values of $\{s_v : v \in V\} \cup \{m_e : e \in E\}$ as $0 = t_0 < t_1 < \dots < t_r$, and set $\delta_k := t_k - t_{k-1} > 0$ for $k = 1, \dots, r$. For each slab $k \in \{1, \dots, r\}$, form the active sub-forest $G_k = (V_k, E_k)$ with $V_k := \{v \in V : s_v \ge t_k\}$ and $E_k := \{e = \{u, v\} \in E : m_e \ge t_k\} \subseteq \binom{V_k}{2}$. For each connected component $C$ of $G_k$, choose an independent finite discrete random variable $Z_{k, C}$ with exact base-2 Shannon entropy $H_2(Z_{k, C}) = \delta_k$ (which exists for every real $\delta_k > 0$ by taking $d := \lfloor \delta_k \rfloor$ independent fair bits together with an independent Bernoulli$(p)$ variable with $H_2(p) = \delta_k - d \in [0, 1)$, by the intermediate value theorem). Define $A_v := (Z_{k, C(v, k)})_{k : v \in V_k}$ for each $v \in V$, where $C(v, k)$ is the connected component of $v$ in $G_k$. By independence of $\{Z_{k, C}\}$:
- For every vertex $v \in V$, $H_2(A_v) = \sum_{k : t_k \le s_v} \delta_k = s_v = f(\{v\})$.
- For every edge $e = \{u, v\} \in E$, because $G_k$ is a **forest** (acyclic), $u$ and $v$ lie in the same connected component of $G_k$ **if and only if** the direct edge $e$ belongs to $E_k$ (i.e., $t_k \le m_e$). Hence $I_2(A_u; A_v) = \sum_{k : t_k \le m_e} \delta_k = m_e$, so $H_2(A_u, A_v) = s_u + s_v - m_e = f(\{u, v\})$.
Thus $f^{\mathcal{M}} = H_2(A_\cdot)|_{\mathcal{M}} \in \pi_{\mathcal{M}}(\Gamma_V^*)$ exactly. $\square$

### Remark on Open Problem 2 (Algorithmic Complexity)

On every marginal scenario $\mathcal{M}$ satisfying (C1)+(C2), deciding whether a given partial polymatroid $f^{\mathcal{M}} \in P(\mathcal{M})$ is non-contextual is trivial (the answer is always YES once facet-wise polymatroid axioms hold). Recognizing whether $\mathcal{M}$ itself satisfies (C1)+(C2) takes polynomial time in $|\mathcal{F}| + |V|$ (via Graham's reduction / join-tree construction and pairwise facet-overlap inspection). Note regarding constructive extensions: explicitly outputting the full global polymatroid vector $h \in \mathbb{R}^{2^{|V|}}$ has exponential output size $2^{|V|}$, and the explicit $\mathbb{F}_2$-linear construction in Lemma B / `verify.py` builds a vector space whose dimension scales linearly with the cleared integer weights (pseudo-polynomial in bit-length for arbitrary rational inputs, though polynomial in the unary magnitude of the integer weights). For arbitrary marginal scenarios outside (C1)+(C2), the complexity of deciding polymatroid non-contextuality (in particular, whether it lies in $\mathsf{NP}$ when the input size is $|\mathcal{M}|$ rather than $2^{|V|}$) remains open.

---

## 6. Honest Scope Caveats & Prior-Art Attributions

### Prior-Art Attributions
- **Vorob'ev (1962)** and **Beeri, Fagin, Maier, and Yannakakis (1983)** established the classical characterization (C1) for probability marginal models (equivalence of non-contextuality, conformality + chordality, join trees with RIP, and Graham's reduction).
- **Zhang and Yeung (1997, 1998)** proved convexity/conicity of $\overline{\Gamma}_V^*$ (1997, Theorem 1) and discovered the four-variable non-Shannon inequality violated by the Vámos polymatroid $v_4$ (1998, Theorem 3, eq. (21)).
- **Matúš (2007, Discrete Math. 307:2464–2477)** proved that two 3-element polymatroids agreeing on a 2-element overlap are adhesive (Corollary 2), that restrictions of almost-entropic polymatroids are adhesive (Lemma 2), and analyzed 4-element amalgamation obstructions over a 2-element overlap (Remark 6).
- **Fritz and Chaves (2013, IEEE Trans. Inf. Theory 59(2):803–817; `arXiv:1112.4788v2`)** formulated partial polymatroids (Definitions 3.4 & 3.6), proved the $m$-cycle inequality (Proposition 5.1) and the absence of non-Shannon inequalities on $\mathcal{C}_n$ (Corollary 5.3), and posed Open Problems 1–6 in Section 8, p. 23.
- **Csirmaz (2020, *One-adhesive polymatroids*, Kybernetika 56(5):886–902; `arXiv:1904.07565`)** derived the exact two-set amalgamation facet inequalities for $\{abcx, abcy\}$ (Theorem 10, Example 14, published eq. (3)) and $\{abx_1 x_2, aby\}$ (Theorems 16–17, building on Matúš 2007 Remark 6), which already give the local Mode 3 and Mode 4 obstructions and thus already imply the negative answer to the Vorob'ev comparison at $n = 5$; Csirmaz's Theorem 9 credits Matúš (2007, Corollary 2) and uses the matched-basis gluing argument for two triangles. Furthermore, singleton amalgamation existence follows from classical modular stickiness, and Lemma A's closed-form formula is the classical proper-amalgam formula from matroid theory (see e.g. `arXiv:2411.02197`). Our contribution locates and proves the complete global (C1)+(C2) characterization across arbitrary marginal scenarios, lifts the local obstructions across arbitrary RIP join trees, establishes constructive exact $\mathbb{F}_2$-linear realization across arbitrary triangle trees, exhaustively classifies $n \le 5$, and resolves both the exact real-entropic ($\max |F| \le 2$) and almost-entropic ($\max |F| \le 3$) thresholds within PolyNC.

### Scope Boundaries (What Is NOT Claimed)
1. **Open Problem 3 outside the polymatroid-non-contextual class:** Theorem 3 resolves both the exact real-entropic ($\max |F| \le 2$) and almost-entropic / Shannon-type ($\max |F| \le 3$) halves of Open Problem 3 *within* the class of polymatroid-non-contextual scenarios (C1)+(C2). Outside $\mathrm{PolyNC}$ — where partial polymatroids can be contextual and the question asks whether $\pi_{\mathcal{M}}(\Gamma_V) = \pi_{\mathcal{M}}(\Gamma_V^*)$ or $\pi_{\mathcal{M}}(\Gamma_V) = \pi_{\mathcal{M}}(\overline{\Gamma}_V^*)$ on the strictly smaller non-contextual cone — the general classification of all marginal scenarios (including complete graphs $K_n$ and other non-acyclic complexes) is outside the scope of this work.
2. **Other Fritz–Chaves Open Problems:** Open Problem 2 (general $\mathsf{NP}$ membership for arbitrary marginal scenarios), Open Problems 4–6 (contextual marginal-model entropy images, extreme-point entropy non-contextuality, and general probability-vs.-entropy inequality correspondence), and the differential-entropy (submodular without monotonicity) variant are outside the scope of this work.

---

## 7. Machine Verification Summary (`verify.py`)

The accompanying standalone pure Python 3 stdlib verifier (`verify.py` — zero `float`/`complex`, zero `assert`, zero `/` division, executed under `python3 -I -O verify.py`) performs exact integer/rational verification of the concrete finite-instance checks, symbolic cancellation identities, exhaustive $n \le 5$ enumeration, constructive witnesses, and negative controls supporting Theorems 1–3 and Lemmas 0, A, B:
- **Exhaustive $n = 1..5$ classification:** Canonical enumeration of all $208$ unlabeled full-support marginal scenarios ($1 + 2 + 5 + 20 + 180$), verifying three-way agreement between Graham's reduction, conformal+chordal, and explicit RIP join-tree construction on every complex, confirming exact counts `(1/1/1/1, 2/2/2/2, 5/4/4/4, 20/10/10/9, 180/27/25/22)` and the exact two separating Vorob'ev complexes at $n = 5$.
- **Exhaustive universal necessity verification ($n \le 5$) + higher-dimension stress tests:** For EVERY SINGLE ONE of the $166$ non-polymatroid-non-contextual unlabeled scenarios across $n = 1..5$, constructs the exact Mode 1 / 2 / 3 / 4 integer partial polymatroid, checks all facet-wise polymatroid axioms, verifies exact algebraic cancellation of every unobserved subset in the dual certificate, and verifies the exact dual evaluation equals $-1 < 0$. Also verifies higher-dimension instances ($k \in \{3,4,5,6\}$ minimal non-faces, $m \in \{4,5,6,7\}$ cycles, and $n \in \{5,6,7\}$ lifted Mode 3 and Mode 4 scenarios).
- **Constructive sufficiency & exact $\mathbb{F}_2$-entropic verification (Lemmas A & B, Theorem 3):** Verifies Lemma A closed-form gluing across $|C| = 0$ and $|C| = 1$ (including gluing two Vámos $v_4$ polymatroids across a size-1 separator on $n = 7$, checking all $2^7 = 128$ subsets for full polymatroid axioms and adhesivity); verifies Lemma B 8-ray exact rational decomposition + exact $\mathbb{F}_2$ Gaussian-elimination rank + exact $\mathbb{F}_2$-subspace pushout and exact base-2 entropy identity $H_2(A_S) = \dim_{\mathbb{F}_2}(\sum_{v \in S} \widetilde{U}_v)$ on multi-facet scenarios (including $K_4 \setminus e$, 3-triangle book $\mathcal{B}_3$, 3-triangle path $\{123,234,345\}$, 4-triangle star $\{123,124,235,136\}$, and a mixed $n = 7$ scenario $\{1234, 456, 457\}$ combining Lemma B and Lemma A).
- **Zhang–Yeung (1998) exact violation:** Verifies all polymatroid axioms of $v_4$ and confirms the exact integer Zhang–Yeung violation $\mathrm{LHS} = 2 > 1 = \mathrm{RHS}$.
- **Strong exact negative controls:** Confirms that (i) extendable modifications of $\mathcal{M}_{3\text{-sep}}$ and $\mathcal{M}_{2\text{-sep}}$ yield dual sum $\ge 0$ AND admit verified global extensions; (ii) the polymatroid verifier strictly rejects monotonicity violations, submodularity violations, and $f(\emptyset) \neq 0$; and (iii) the dual-certificate verifier strictly rejects nonzero unknown-subset coefficients and negative dual weights.
