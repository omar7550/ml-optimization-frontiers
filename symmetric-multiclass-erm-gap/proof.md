# Affirmative Resolution of Daniely–Sabato–Ben-David–Shalev-Shwartz (*JMLR* 2015) Open Question 19: Sharp Range Transitions, Tight $\Theta(d_N \ln d_N)$ Graph–Natarajan Separation, and $\Omega(\ln d_N)$ ERM-vs-ERM Gaps for Symmetric Multiclass Classes

## 1. Problem Statement and Main Results

Let $\mathcal{X}$ be a domain, $\mathcal{Y}$ a label space of cardinality $k = |\mathcal{Y}| \in \mathbb{N} \cup \{\infty\}$, and $\mathcal{H} \subseteq \mathcal{Y}^{\mathcal{X}}$ a multiclass hypothesis class. A hypothesis class $\mathcal{H}$ is **symmetric** if it is invariant under all bijections (permutations) of the label space: for every $h \in \mathcal{H}$ and every $\phi \in S_{\mathcal{Y}}$, we have $\phi \circ h \in \mathcal{H}$.

In their foundational study of multiclass PAC learnability, Daniely, Sabato, Ben-David, and Shalev-Shwartz (*J. Mach. Learn. Res.* **16**(72):2377–2404, 2015; arXiv:1308.2893v2; preceded by *COLT* 2011, PMLR 19:207–232) showed that, unlike binary classification, different Empirical Risk Minimization (ERM) learners for the same non-symmetric multiclass hypothesis class can have arbitrarily different sample complexities—and even differ in learnability. For **symmetric** classes, however, they proved (Lemma 16, Theorems 17–18, and Footnote 3, pp. 2391–2392):
1. Every $h \in \mathcal{H}$ has range size $|\operatorname{im}(h)| \le 2 d_N(\mathcal{H}) + 1$;
2. The Graph dimension satisfies $d_G(\mathcal{H}) = O(d_N(\mathcal{H}) \ln d_N(\mathcal{H}))$; and
3. Every ERM learner for $\mathcal{H}$ has realizable sample complexity $O\!\big((d_N(\mathcal{H})(\ln(1/\varepsilon) + \ln d_N(\mathcal{H})) + \ln(1/\delta))/\varepsilon\big)$, so the ratio between the worst ERM learner and the best ERM learner is at most logarithmic in $d_N(\mathcal{H})$ (at fixed $\varepsilon, \delta$).

They then posed the following open problem (labeled **Open Question 19** in *JMLR* **16**, 2015, §4.2, p. 2392, and **Open Question 4.14** in `arXiv:1308.2893v2`; preceded by the broader **Open Question 16** in *COLT* 2011, PMLR 19:207–232, *"How large can this gap be for symmetric hypothesis classes?"*):

> **Open Question 19** (Daniely, Sabato, Ben-David, & Shalev-Shwartz, *JMLR* **16**, 2015, §4.2, p. 2392; `arXiv:1308.2893v2`, Open Question 4.14):
> *Are there symmetric classes such that there are two different ERM learners with a sample complexity ratio of $\Omega(\ln(d_N))$ between them?*

We resolve Open Question 19 in the affirmative and establish the complete quantitative structure of range bounds, Graph-vs-Natarajan separations, and ERM-vs-ERM gaps on symmetric multiclass classes:

- **Theorem 1 (Sharp Range-Bound Phase Transition and Small-Dimension Dichotomy).** For any symmetric class $\mathcal{H} \subseteq \mathcal{Y}^{\mathcal{X}}$ with $d_N(\mathcal{H}) = d \ge 1$ and $k = |\mathcal{Y}| \in \mathbb{N} \cup \{\infty\}$, let $R(\mathcal{H}) := \sup_{h \in \mathcal{H}} |\operatorname{im}(h)|$.
  - **(a)** Whenever $k \ge 2d + 2$ (including $k = \infty$), $R(\mathcal{H}) \le d$ (already implicit in the disjoint-label-pair shattering technique of Daniely et al., *JMLR* **16**, 2015, Lemma 16, whereas their stated $2d + 1$ bound covers all $k$), and this bound is tight for every $d \ge 1$ and $k \ge 2d + 2$.
  - **(b)** At the exact boundary $k = 2d + 1$, the symmetric group class $S_{2d+1}$ on $[2d+1]$ satisfies $R(S_{2d+1}) = 2d + 1$, $d_N(S_{2d+1}) = d$, and $d_G(S_{2d+1}) = 2d$ (specializing $d_N(S_n) = \lfloor n/2 \rfloor$ and $d_G(S_n) = d_{\mathrm{DS}}(S_n) = n - 1$ established by Li, `arXiv:2610.18154`, Example 3.6, Theorem 3.3, and Proposition 6.4(b), to $n = 2d + 1$). Combined with (a), this exhibits a sharp discontinuous jump in maximum range size between $k = 2d + 1$ and $k = 2d + 2$.
  - **(c)** For $d = 1$ and $k \ge 4$, $R(\mathcal{H}) \le 1$, $d_G(\mathcal{H}) = 1 = d_N(\mathcal{H})$, and all ERM learners agree on every realizable sample (zero ERM gap). For every symmetric class with $R(\mathcal{H}) \le 2$ (in particular, every symmetric class with $d_N(\mathcal{H}) = 2$ and $k \ge 6$), $d_N(\mathcal{H}) \le d_G(\mathcal{H}) \le d_N(\mathcal{H}) + 1$, with equality $d_G = d_N + 1$ attained for every $d \ge 2$ and $k \ge 3$.
- **Theorem 2 (Tight $\Theta(d_N \ln d_N)$ Graph-vs-Natarajan Separation for Symmetric Classes).** For every integer $k \ge 2^{17}$ and every label space $\mathcal{Y}$ with $|\mathcal{Y}| \ge k$ (finite or infinite), there exists a symmetric hypothesis class $\mathcal{H}_k \subseteq \mathcal{Y}^{[N]}$ on $N = k \lfloor \log_2 k \rfloor$ points with
  $$6k \le d_N(\mathcal{H}_k) \le 16k - 1 \qquad \text{and} \qquad d_G(\mathcal{H}_k) = N = k \lfloor \log_2 k \rfloor = \Theta\!\big(d_N(\mathcal{H}_k) \ln d_N(\mathcal{H}_k)\big),$$
  matching the upper bound $d_G(\mathcal{H}) = O(d_N(\mathcal{H}) \ln d_N(\mathcal{H}))$ of Daniely et al. (2015, Footnote 3) up to an absolute constant. Moreover, by disjoint-domain padding with $\mathcal{Y}^{[r]}$ (Corollary 2.1), for **every** integer $d \ge 16 \cdot 2^{17}$ and $|\mathcal{Y}| \ge \lfloor d/16 \rfloor$, there exists a symmetric class $\widetilde{\mathcal{H}}_d$ with exact Natarajan dimension $d_N(\widetilde{\mathcal{H}}_d) = d$ and $d_G(\widetilde{\mathcal{H}}_d) = \Theta(d \ln d)$.
- **Theorem 3 (Affirmative Resolution of Open Question 19).** On the exact symmetric hypothesis classes $\mathcal{H}_k \subseteq \mathcal{Y}^{[N]}$ of Theorem 2 ($k \ge 2^{17}$, $|\mathcal{Y}| \ge k$ finite or infinite), there exist two explicit deterministic ERM learners $\mathcal{A}_{\mathrm{bad}}$ and $\mathcal{A}_{\mathrm{good}}$ for $\mathcal{H}_k$ such that:
  1. For all $\varepsilon \in (0, 1/2)$ and $\delta \in (0, 1/2)$,
     $$m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta) > \frac{N - 1}{8\varepsilon} = \frac{k \lfloor \log_2 k \rfloor - 1}{8\varepsilon},$$
     and for all $\varepsilon \in (0, 1/4)$ and $\delta \in (0, 1/2)$, $m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta) \ge \max\!\big((N - 1)/(8\varepsilon),\; \ln(1/\delta)/(4\varepsilon)\big)$.
  2. For all $\varepsilon \in (0, 1)$ and $\delta \in (0, 1)$,
     $$m^r_{\mathcal{A}_{\mathrm{good}}, \mathcal{H}_k}(\varepsilon, \delta) \le \left\lceil \frac{4\big(8k \ln 2 + \ln(4/\delta)\big)}{\varepsilon} \right\rceil \le \left\lceil \frac{4\big(d_N(\mathcal{H}_k) + \ln(4/\delta)\big)}{\varepsilon} \right\rceil.$$
  3. Consequently, for all $\varepsilon \in (0, 1/2)$ and $\delta \in (e^{-d_N(\mathcal{H}_k)}, 1/2)$,
     $$\frac{m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta)}{m^r_{\mathcal{A}_{\mathrm{good}}, \mathcal{H}_k}(\varepsilon, \delta)} > \frac{1}{1600} \log_2 d_N(\mathcal{H}_k) = \Omega\!\big(\ln d_N(\mathcal{H}_k)\big).$$
- **Theorem 4 (Explicit Small-Finite Symmetric ERM Separation Witness).** On $\mathcal{X} = [4]$ and $\mathcal{Y} = \{0, 1, 2\}$, the explicit $39$-hypothesis symmetric class $\mathcal{H}_{4,3}$ generated by the constant function and the $(2,1,1)$-partitions exhibits a strict exact-rational separation between two deterministic ERM learners on the uniform marginal distribution ($\max_{h^*} \mathbb{P}(L_U(\mathcal{A}_{\mathrm{bad}}) > 1/4) = 1$ vs. $7/8$ at $m = 2$, and $5/8$ vs. $17/32$ at $m = 3$).

---

## 2. Preliminaries and Notation

For an integer $N \ge 1$, write $[N] := \{1, \dots, N\}$. For a function $h: \mathcal{X} \to \mathcal{Y}$ and a subset $C \subseteq \mathcal{X}$, let $h|_C$ denote the restriction of $h$ to $C$, $\operatorname{im}(h) := \{h(x) : x \in \mathcal{X}\}$, and $\ker(h|_C)$ the partition of $C$ into nonempty fibers $\{x \in C : h(x) = y\}$ ($y \in \operatorname{im}(h|_C)$). Let $S_{\mathcal{Y}}$ be the group of all bijections $\phi: \mathcal{Y} \to \mathcal{Y}$. For a base family $\mathcal{H}_0 \subseteq \mathcal{Y}^{\mathcal{X}}$, its **symmetric closure** is $S_{\mathcal{Y}} \circ \mathcal{H}_0 := \{\phi \circ h : h \in \mathcal{H}_0,\; \phi \in S_{\mathcal{Y}}\}$.

- **Natarajan dimension $d_N(\mathcal{H})$.** A finite subset $C \subseteq \mathcal{X}$ is **Natarajan-shattered** ($N$-shattered) by $\mathcal{H}$ if there exist $f_1, f_2: C \to \mathcal{Y}$ with $f_1(x) \neq f_2(x)$ for all $x \in C$ such that for every $B \subseteq C$ there exists $h_B \in \mathcal{H}$ satisfying $h_B|_C = g_B$, where
  $$g_B(x) := \begin{cases} f_1(x) & \text{if } x \in B, \\ f_2(x) & \text{if } x \in C \setminus B. \end{cases}$$
  Then $d_N(\mathcal{H}) := \sup\{|C| : C \subseteq \mathcal{X} \text{ is } N\text{-shattered by } \mathcal{H}\}$.
- **Graph dimension $d_G(\mathcal{H})$.** A finite subset $C \subseteq \mathcal{X}$ is **Graph-shattered** ($G$-shattered) by $\mathcal{H}$ if there exists $f: C \to \mathcal{Y}$ such that for every $T \subseteq C$ there exists $h_T \in \mathcal{H}$ satisfying
  $$\forall\, x \in C, \qquad h_T(x) = f(x) \iff x \in T.$$
  Then $d_G(\mathcal{H}) := \sup\{|C| : C \subseteq \mathcal{X} \text{ is } G\text{-shattered by } \mathcal{H}\}$.
- **Realizable PAC sample complexity and ERM learners.** Given a distribution $D$ over $\mathcal{X} \times \mathcal{Y}$, the true 0–1 error of $h: \mathcal{X} \to \mathcal{Y}$ is $L_D(h) := \mathbb{P}_{(X, Y) \sim D}[h(X) \neq Y]$, and $D$ is **realizable** by $\mathcal{H}$ if $L_D(h^*) = 0$ for some $h^* \in \mathcal{H}$. Given a sample $S = ((x_1, y_1), \dots, (x_m, y_m)) \in (\mathcal{X} \times \mathcal{Y})^m$, the empirical error is $L_S(h) := \frac{1}{m}\sum_{i=1}^m \mathbf{1}[h(x_i) \neq y_i]$. A learner $\mathcal{A}: \bigcup_{m \ge 1} (\mathcal{X} \times \mathcal{Y})^m \to \mathcal{H}$ is an **ERM learner** for $\mathcal{H}$ if $L_S(\mathcal{A}(S)) = \min_{h \in \mathcal{H}} L_S(h)$ for every sample $S$. Following Daniely et al. (*JMLR* **16**, 2015, §2), its realizable PAC sample complexity $m^r_{\mathcal{A}, \mathcal{H}}(\varepsilon, \delta)$ is the smallest integer $m_0 \ge 1$ such that for **every** integer $m \ge m_0$, every realizable distribution $D$, and $S \sim D^m$, $\mathbb{P}_S[L_D(\mathcal{A}(S)) > \varepsilon] \le \delta$.

**Key Equivalence for Symmetric Classes.** For any finite $C \subseteq \mathcal{X}$ and any two functions $h, g: C \to \mathcal{Y}$, there exists a bijection $\phi \in S_{\mathcal{Y}}$ such that $\phi \circ h = g$ if and only if $\ker(h) = \ker(g)$. Indeed, if $\ker(h) = \ker(g)$, then the induced map $\phi_0: \operatorname{im}(h) \to \operatorname{im}(g)$ given by $\phi_0(h(x)) = g(x)$ is a well-defined bijection between two finite subsets of $\mathcal{Y}$ of the same cardinality; letting $U := \operatorname{im}(h) \cup \operatorname{im}(g)$, we have $|U \setminus \operatorname{im}(h)| = |U \setminus \operatorname{im}(g)|$, so $\phi_0$ extends to a bijection on $U$ and via the identity on $\mathcal{Y} \setminus U$ to a permutation $\phi \in S_{\mathcal{Y}}$. The converse is immediate since bijections preserve equality.

---

## 3. Proof of Theorem 1 (Sharp Range Transition and Small-Dimension Dichotomy)

### Proof of Theorem 1(a)
*Attribution.* The upper bound $R(\mathcal{H}) \le d$ for $|\mathcal{Y}| \ge 2d + 2$ follows directly from the disjoint-label-pair shattering technique of Daniely et al. (*JMLR* **16**, 2015, Lemma 16), applied to any $d + 1$ distinct outputs of $h \in \mathcal{H}$ (whereas their stated bound $2d + 1$ covers all label-space sizes $k$, including $k \le 2d + 1$). Our contribution in Theorem 1 is making this sharp threshold jump explicit together with the exact tightness witness below for every $d \ge 1$ and $k \ge 2d + 2$, pairing it with the $k = 2d + 1$ boundary in Theorem 1(b), and proving the small-dimension dichotomy in Theorem 1(c).

Assume $k = |\mathcal{Y}| \ge 2d + 2$ and suppose for contradiction that some $h \in \mathcal{H}$ satisfies $|\operatorname{im}(h)| \ge d + 1$. Choose $C = \{x_1, \dots, x_{d+1}\} \subseteq \mathcal{X}$ on which $h$ takes $d + 1$ pairwise distinct values, so $\ker(h|_C)$ is the discrete partition into singletons. Since $|\mathcal{Y}| \ge 2(d + 1)$, select $2(d + 1)$ pairwise distinct labels $a_1, \dots, a_{d+1}, b_1, \dots, b_{d+1} \in \mathcal{Y}$, and set $f_1(x_i) := a_i$, $f_2(x_i) := b_i$ for $1 \le i \le d + 1$. For every $B \subseteq C$, the function $g_B: C \to \mathcal{Y}$ takes $d + 1$ pairwise distinct values, hence $\ker(g_B) = \ker(h|_C)$. By the key equivalence and symmetry of $\mathcal{H}$, there exists $\phi_B \in S_{\mathcal{Y}}$ with $\phi_B \circ h \in \mathcal{H}$ and $(\phi_B \circ h)|_C = g_B$. Thus $C$ is $N$-shattered by $\mathcal{H}$, contradicting $d_N(\mathcal{H}) = d$.

Tightness is witnessed for every $d \ge 1$ and $|\mathcal{Y}| \ge 2d + 2$ by $\mathcal{X} = [d]$ and $\mathcal{H} = S_{\mathcal{Y}} \circ \{\mathrm{id}_{[d]}\}$ (identifying $[d]$ with a $d$-element subset of $\mathcal{Y}$): every $h \in \mathcal{H}$ has $|\operatorname{im}(h)| = d$, $d_N(\mathcal{H}) \le |\mathcal{X}| = d$, and the same disjoint-pair construction $N$-shatters $[d]$, so $d_N(\mathcal{H}) = d = R(\mathcal{H})$. $\square$

### Proof of Theorem 1(b)
*Attribution.* For the symmetric group permutation class $S_n$ acting on $[n]$, Li (`arXiv:2610.18154`, Example 3.6, Theorem 3.3, and Proposition 6.4(b)) already established $d_N(S_n) = \lfloor n/2 \rfloor$ and $d_G(S_n) = d_{\mathrm{DS}}(S_n) = n - 1$. Specializing to $n = 2d + 1$ yields the boundary witness below; we include a self-contained proof for completeness.

Let $\mathcal{X} = \mathcal{Y} = [2d + 1]$ and $\mathcal{H} = S_{2d+1}$ (all bijections $[2d+1] \to [2d+1]$). Clearly $\mathcal{H}$ is symmetric and $R(S_{2d+1}) = 2d + 1$.
1. **$d_N(S_{2d+1}) = d$.** On $C = [d]$, setting $f_1(i) = i$ and $f_2(i) = d + i$ uses $2d < 2d + 1$ pairwise distinct labels; for every $B \subseteq [d]$, $g_B$ is injective on $[d]$ and extends to a bijection in $S_{2d+1}$, so $d_N(S_{2d+1}) \ge d$. Conversely, let $C \subseteq [2d+1]$ have $|C| = d + 1$ and let $f_1, f_2: C \to [2d+1]$ satisfy $f_1(x) \neq f_2(x)$ on $C$. Since $\sum_{x \in C} |\{f_1(x), f_2(x)\}| = 2(d + 1) > 2d + 1 = |\mathcal{Y}|$, by the pigeonhole principle there exist distinct $x, y \in C$ and a label $c \in \{f_1(x), f_2(x)\} \cap \{f_1(y), f_2(y)\}$. Choosing $B \subseteq C$ with $g_B(x) = g_B(y) = c$ produces a non-injective function $g_B$, which cannot be realized by any bijection in $S_{2d+1}$. Hence $d_N(S_{2d+1}) = d$.
2. **$d_G(S_{2d+1}) = 2d$.** On $C = [2d]$ with witness $f(i) = i$, for any $T \subseteq [2d]$ let $R := [2d+1] \setminus T$. Note $|R| = (2d + 1) - |T| \ge 1$. If $T = [2d]$, the identity $\pi = \mathrm{id} \in S_{2d+1}$ agrees with $f$ on $C$ (and fixes $2d+1 \notin C$). If $|T| \le 2d - 1$, then $|R| \ge 2$, so defining $\pi(x) = x$ on $T$ and a single cycle of length $|R|$ on $R$ yields $\pi \in S_{2d+1}$ with $\{x \in C : \pi(x) = f(x)\} = T$. Thus $d_G(S_{2d+1}) \ge 2d$. Conversely, if $C = [2d+1]$ were $G$-shattered with witness $f$, taking $T = C$ forces $f \in S_{2d+1}$ to be a bijection, after which $T = C \setminus \{1\}$ requires a bijection agreeing with $f$ on $2d$ points and disagreeing on the remaining point—impossible. Thus $d_G(S_{2d+1}) = 2d$. $\square$

### Proof of Theorem 1(c)
1. **Case $d = 1$, $k \ge 4$.** By Theorem 1(a), $R(\mathcal{H}) \le 1$, so every $h \in \mathcal{H}$ is constant. Since $d_N(\mathcal{H}) = 1$, $\mathcal{H}$ is nonempty; by symmetry $\mathcal{H} = \{h_c : c \in \mathcal{Y}\}$ consists of all constant functions. Clearly $d_G(\mathcal{H}) = 1 = d_N(\mathcal{H})$, and for every nonempty realizable sample $S = ((x_1, c), \dots, (x_m, c))$, $h_c$ is the unique consistent hypothesis in $\mathcal{H}$, so all ERM learners coincide on all realizable samples.
2. **Upper bound for $R(\mathcal{H}) \le 2$.** Let $\mathcal{H} \subseteq \mathcal{Y}^{\mathcal{X}}$ be any symmetric class with $R(\mathcal{H}) \le 2$, and suppose $C \subseteq \mathcal{X}$ of size $m \ge 2$ is $G$-shattered by $\mathcal{H}$ with witness $f: C \to \mathcal{Y}$. Since $h_C|_C = f$ for some $h_C \in \mathcal{H}$, $|\operatorname{im}(f)| \le 2$.
   - *Subcase 1 ($|\operatorname{im}(f)| = 1$, say $f \equiv a$ on $C$):* For every proper nonempty subset $\emptyset \subsetneq T \subsetneq C$, the realizing function $h_T \in \mathcal{H}$ satisfies $h_T(x) = a$ on $T$ and $h_T(x) \neq a$ on $C \setminus T$. Since $|\operatorname{im}(h_T)| \le 2$, $h_T$ must be constant on $C \setminus T$, say equal to $b_T \neq a$. Fix a label $b \in \mathcal{Y} \setminus \{a\}$; swapping $b_T \leftrightarrow b$ while fixing $a$ yields $h'_T \in \mathcal{H}$ with $h'_T(x) = a$ on $T$ and $b$ on $C \setminus T$. Moreover, $h_C|_C \equiv a$, and swapping $a \leftrightarrow b$ in $h_C$ yields $h'_\emptyset|_C \equiv b$. Thus $\mathcal{H}|_C$ contains all $2^m$ functions $C \to \{a, b\}$, so $d_N(\mathcal{H}) \ge m$.
   - *Subcase 2 ($|\operatorname{im}(f)| = 2$, say $\operatorname{im}(f) = \{a, b\}$ with $C = C_a \sqcup C_b$, $C_a, C_b \neq \emptyset$):* Choose $z \in C_b$ and set $C' := C \setminus \{z\}$ (of size $m - 1$). We claim $\mathcal{H}|_{C'}$ contains all $2^{m-1}$ functions $g: C' \to \{a, b\}$. Fix any $g: C' \to \{a, b\}$.
     - If $g(x) = a$ for at least one $x \in C_a$, define $T := \{x \in C_a : g(x) = a\} \cup \{x \in C_b \setminus \{z\} : g(x) = b\} \cup \{z\}$. Then $T \cap C_a \neq \emptyset$ and $z \in T \cap C_b \neq \emptyset$, so $h_T$ attains both $a$ and $b$ on $T$. Since $|\operatorname{im}(h_T)| \le 2$, we have $\operatorname{im}(h_T|_C) = \{a, b\}$, which forces $h_T(x) = b$ on $C_a \setminus T$ and $h_T(x) = a$ on $C_b \setminus T$. Hence $h_T|_{C'} = g$.
     - If $g(x) = b$ for all $x \in C_a$, define $\bar{g}: C' \to \{a, b\}$ by swapping $a \leftrightarrow b$ pointwise. Then $\bar{g}(x) = a$ on the nonempty set $C_a$, so by the preceding bullet $\bar{g} \in \mathcal{H}|_{C'}$. By symmetry of $\mathcal{H}$ (swapping $a \leftrightarrow b$), $g \in \mathcal{H}|_{C'}$.
     Therefore $C'$ is $N$-shattered by $\mathcal{H}$, so $d_N(\mathcal{H}) \ge m - 1$.

   Combining both subcases (and noting $m \le 1$ is trivial) yields $d_G(\mathcal{H}) \le d_N(\mathcal{H}) + 1$. In particular, by Theorem 1(a), every symmetric class with $d_N(\mathcal{H}) = 2$ and $|\mathcal{Y}| \ge 6$ has $R(\mathcal{H}) \le 2$ and hence $d_G(\mathcal{H}) \le 3$.
3. **Tightness for every $d \ge 2$ and $|\mathcal{Y}| \ge 3$.** Let $\mathcal{X} = [d + 1]$ and
   $$\mathcal{H}_{d+1, 2}^{\mathrm{nc}} := S_{\mathcal{Y}} \circ \big\{h: [d+1] \to \{0, 1\} \;\big|\; |\operatorname{im}(h)| = 2\big\}.$$
   Clearly $R(\mathcal{H}_{d+1, 2}^{\mathrm{nc}}) = 2$. To see $d_G \ge d + 1$, take $f = (0, \dots, 0, 1)$ with $C_0 = [d]$, $C_1 = \{d+1\}$, and pick a third label $2 \in \mathcal{Y} \setminus \{0, 1\}$. For $T = \emptyset$, take $(1, \dots, 1, 0)$; for $T = C_0$, take $(0, \dots, 0, 2)$; for $T = C_1$, take $(2, \dots, 2, 1)$; for $\emptyset \subsetneq T \subsetneq C_0$, take $0$ on $T$ and $2$ on $[d+1] \setminus T$; and for $d+1 \in T$ with $T \cap C_0 \neq \emptyset$, take $0$ on $T \cap C_0$, $1$ on $C_0 \setminus T$, and $1$ on $d+1$ (note $T = [d+1]$ gives $f$ itself, which is 2-valued). Every case is 2-valued and lies in $\mathcal{H}_{d+1, 2}^{\mathrm{nc}}$, so $d_G(\mathcal{H}_{d+1, 2}^{\mathrm{nc}}) = d + 1$.

   To prove $d_N(\mathcal{H}_{d+1, 2}^{\mathrm{nc}}) = d$: first, $[d]$ is $N$-shattered via $f_1 \equiv 0, f_2 \equiv 1$ because any $g: [d] \to \{0, 1\}$ extends to a 2-valued function on $[d+1]$ by setting $h(d+1) = 1 - g(1)$. Conversely, suppose $[d+1]$ ($d+1 \ge 3$) were $N$-shattered with witnesses $f_1, f_2$, and set $P_i := \{f_1(i), f_2(i)\}$ ($|P_i| = 2$). If $\bigcap_{i=1}^{d+1} P_i \neq \emptyset$, picking $c$ in the intersection gives a constant $g \in \prod_i P_i$ with $|\operatorname{im}(g)| = 1 \neq 2$. Otherwise $\bigcap_{i=1}^{d+1} P_i = \emptyset$, so there exist $i_1, i_2$ with $P_{i_1} \neq P_{i_2}$.
   - If $P_{i_1} \cap P_{i_2} = \emptyset$, choose any third index $i_3 \notin \{i_1, i_2\}$. If $P_{i_3} \not\subseteq P_{i_1} \cup P_{i_2}$, pick $x_3 \in P_{i_3} \setminus (P_{i_1} \cup P_{i_2})$ and arbitrary $x_1 \in P_{i_1}, x_2 \in P_{i_2}$ to get $3$ distinct values. Otherwise $P_{i_3} \subseteq P_{i_1} \cup P_{i_2}$. If $P_{i_3} = P_{i_1}$ (or $P_{i_2}$), pick $x_1 \in P_{i_1}$, $x_3 \in P_{i_1} \setminus \{x_1\}$, $x_2 \in P_{i_2}$ to get $3$ distinct values. If $P_{i_3} = \{u, v\}$ with $u \in P_{i_1}, v \in P_{i_2}$, pick $x_1 \in P_{i_1} \setminus \{u\}$, $x_2 \in P_{i_2} \setminus \{v\}$, $x_3 = u$ to get $3$ distinct values.
   - If $|P_{i_1} \cap P_{i_2}| = 1$, write $P_{i_1} = \{a, b\}$, $P_{i_2} = \{a, c\}$ with $a, b, c$ distinct. Since $\bigcap_i P_i = \emptyset$, pick $i_3$ with $a \notin P_{i_3}$. If $P_{i_3} = \{b, c\}$, take $(x_{i_1}, x_{i_2}, x_{i_3}) = (a, c, b)$; if $P_{i_3} \neq \{b, c\}$, pick $x_{i_3} \in P_{i_3} \setminus \{b, c\}$ (so $x_{i_3} \notin \{a, b, c\}$) and take $(x_{i_1}, x_{i_2}, x_{i_3}) = (b, c, x_{i_3})$.
   In every case, extending arbitrarily to the remaining coordinates yields $g \in \prod_{i=1}^{d+1} P_i$ with $|\operatorname{im}(g)| \ge 3$ (or $= 1$), impossible since every $h \in \mathcal{H}_{d+1, 2}^{\mathrm{nc}}$ has $|\operatorname{im}(h)| = 2$. Thus $d_N(\mathcal{H}_{d+1, 2}^{\mathrm{nc}}) = d$. $\square$

---

## 4. Technical Lemmas

### Lemma 1 (Elementary Rational Binomial Bound)
For every integer $m \ge 1$, $3^m m! > m^m$. Consequently, for all integers $1 \le m \le N$,
$$\binom{N}{m} \le \frac{N^m}{m!} < \left(\frac{3N}{m}\right)^m.$$

*Proof.* We induct on $m$. For $m = 1$, $3^1 \cdot 1! = 3 > 1^1$. Assume $3^m m! > m^m$. By the binomial theorem,
$$\left(1 + \frac{1}{m}\right)^m = \sum_{j=0}^m \binom{m}{j} \frac{1}{m^j} = 1 + 1 + \sum_{j=2}^m \frac{1}{j!} \prod_{r=0}^{j-1} \left(1 - \frac{r}{m}\right) \le 2 + \sum_{j=2}^m \frac{1}{2^{j-1}} = 3 - \frac{1}{2^{m-1}} < 3.$$
Therefore
$$\frac{3^{m+1}(m+1)!}{(m+1)^{m+1}} = \frac{3^m m!}{m^m} \cdot \frac{3}{(1 + 1/m)^m} > 1 \cdot 1 = 1.$$
Finally, $\binom{N}{m} = \frac{N(N-1)\cdots(N-m+1)}{m!} \le \frac{N^m}{m!} < \left(\frac{3N}{m}\right)^m$. $\square$

### Lemma 2 (Partition-Multiplicity Lemma)
Let $C$ be a finite set, let $f_1, f_2: C \to \mathcal{Y}$ satisfy $f_1(x) \neq f_2(x)$ for all $x \in C$, and for each $B \subseteq C$ let $g_B(x) = f_1(x)$ ($x \in B$) and $f_2(x)$ ($x \in C \setminus B$). For every partition $\mathcal{P}$ of $C$ into $r$ nonempty blocks,
$$\big|\{B \subseteq C : \ker(g_B) = \mathcal{P}\}\big| \le 2^r.$$

*Proof.* For each block $P \in \mathcal{P}$, fix a representative $x_P \in P$. If $\ker(g_B) = \mathcal{P}$, then $g_B$ is constant on each block $P$, taking some value $c_P \in \{f_1(x_P), f_2(x_P)\}$. Thus the tuple $(c_P)_{P \in \mathcal{P}}$ has at most $2^r$ possible values. Moreover, once $(c_P)_{P \in \mathcal{P}}$ is specified, for every $P \in \mathcal{P}$ and every $x \in P$ we must have $g_B(x) = c_P$; since $f_1(x) \neq f_2(x)$, this uniquely determines whether $x \in B$ or $x \notin B$. Hence the map $B \mapsto (c_P)_{P \in \mathcal{P}}$ is injective on $\{B \subseteq C : \ker(g_B) = \mathcal{P}\}$, yielding the bound $2^r$. $\square$

### Lemma 3 (Pure-Rational Balanced-Subset Lemma)
Let $C$ be a finite set of size $s = 8q$ ($q \in \mathbb{N}$), and let $f_1, f_2: C \to \mathcal{Y}$ satisfy $f_1(x) \neq f_2(x)$ for all $x \in C$. Draw $B \subseteq C$ uniformly at random. Call $B$ **$\frac{5}{8}$-balanced** if every block of $\ker(g_B)$ has size strictly less than $\frac{5}{8} s$. Then
$$\mathbb{P}_B\big(B \text{ is not } \tfrac{5}{8}\text{-balanced}\big) \le 2s \left(\frac{65536}{84375}\right)^q.$$
In particular, whenever $q \ge 34$ (so $s \ge 272$), at least $2^{s-1}$ subsets $B \subseteq C$ are $\frac{5}{8}$-balanced.

*Proof.* Fix any label $y \in \operatorname{im}(f_1) \cup \operatorname{im}(f_2)$, and let $N_y(B) := |\{x \in C : g_B(x) = y\}|$. Because $f_1(x) \neq f_2(x)$ for every $x \in C$, the independent indicators $\mathbf{1}[g_B(x) = y]$ satisfy $\mathbb{P}_B(g_B(x) = y) \in \{0, 1/2\}$. Letting $Z \sim \mathrm{Binomial}(s, 1/2)$, we have $N_y(B) \preceq Z$ stochastically. Applying Markov's inequality to $(5/3)^Z$,
$$\mathbb{E}\!\left[\left(\frac{5}{3}\right)^Z\right] = \left(\frac{1 + 5/3}{2}\right)^s = \left(\frac{4}{3}\right)^s,$$
so
$$\mathbb{P}_B\!\left(N_y(B) \ge \frac{5}{8} s\right) \le \mathbb{P}\!\left(\left(\frac{5}{3}\right)^Z \ge \left(\frac{5}{3}\right)^{5q}\right) \le \frac{(4/3)^{8q}}{(5/3)^{5q}} = \left(\frac{4^8}{3^3 \cdot 5^5}\right)^q = \left(\frac{65536}{84375}\right)^q.$$
Since $|\operatorname{im}(f_1) \cup \operatorname{im}(f_2)| \le 2s$, a union bound over all labels in $\operatorname{im}(f_1) \cup \operatorname{im}(f_2)$ gives the first inequality. For $q \ge 34$, let $u_q := 16q (65536/84375)^q$. Direct rational evaluation gives $u_{34} = 544 \cdot (65536/84375)^{34} < 1/2$, and for all $q \ge 34$,
$$\frac{u_{q+1}}{u_q} = \frac{q + 1}{q} \cdot \frac{65536}{84375} \le \frac{35}{34} \cdot \frac{65536}{84375} = \frac{2293760}{2868750} < 1.$$
Thus $u_q < 1/2$ for all $q \ge 34$, so at least $\frac{1}{2} \cdot 2^s = 2^{s-1}$ subsets $B \subseteq C$ are $\frac{5}{8}$-balanced. $\square$

### Lemma 4 (Sequential-Discovery Martingale Lemma)
Let $\mathcal{X}$ be a finite or countable discrete domain (equipped with the discrete $\sigma$-algebra $2^{\mathcal{X}}$; in all applications below, $\mathcal{X} = [N]$ is finite), let $A \subseteq \mathcal{X}$ be a fixed subset, let $D_X$ be any probability distribution on $\mathcal{X}$, let $x_1, \dots, x_m \stackrel{\text{i.i.d.}}{\sim} D_X$, and set $X_S := \{x_1, \dots, x_m\}$. Then for every integer $r \ge 0$ and every $\eta \in (0, 1)$,
$$\mathbb{P}\!\big(|X_S \cap A| \le r \;\text{ and }\; D_X(A \setminus X_S) > \eta\big) \le 2^r \left(1 - \frac{\eta}{2}\right)^m \le 2^r e^{-\eta m / 2}.$$

*Proof.* Because $\mathcal{X}$ is discrete, every subset $U_t := A \setminus \{x_1, \dots, x_t\}$ (with $U_0 := A$) is measurable, $D_X(U_{t-1})$ is a well-defined $\mathcal{F}_{t-1}$-measurable random variable for $\mathcal{F}_t := \sigma(x_1, \dots, x_t)$, and $I_t := \mathbf{1}[x_t \in U_{t-1}]$ is $\mathcal{F}_t$-measurable for $t = 1, \dots, m$, with $|X_S \cap A| = \sum_{t=1}^m I_t$. Define
$$J_t := \begin{cases} I_t & \text{if } D_X(U_{t-1}) > \eta, \\ 1 & \text{if } D_X(U_{t-1}) \le \eta. \end{cases}$$
On the event $\{D_X(A \setminus X_S) > \eta\}$, monotonicity $U_0 \supseteq U_1 \supseteq \dots \supseteq U_m = A \setminus X_S$ forces $D_X(U_{t-1}) > \eta$ for all $t = 1, \dots, m$, so $J_t = I_t$ for all $t$ and $\sum_{t=1}^m J_t = |X_S \cap A|$. Next, for every $t \in \{1, \dots, m\}$:
- if $D_X(U_{t-1}) > \eta$, then $\mathbb{E}[2^{-J_t} \mid \mathcal{F}_{t-1}] = 1 - \frac{1}{2} D_X(U_{t-1}) < 1 - \frac{\eta}{2}$;
- if $D_X(U_{t-1}) \le \eta$, then $J_t = 1$ and $\mathbb{E}[2^{-J_t} \mid \mathcal{F}_{t-1}] = \frac{1}{2} < 1 - \frac{\eta}{2}$ since $\eta < 1$.

Iterating the tower property of conditional expectation yields $\mathbb{E}[2^{-\sum_{t=1}^m J_t}] \le (1 - \eta/2)^m$. Applying Markov's inequality,
$$\mathbb{P}\!\big(|X_S \cap A| \le r \text{ and } D_X(A \setminus X_S) > \eta\big) \le \mathbb{P}\!\left(2^{-\sum_{t=1}^m J_t} \ge 2^{-r}\right) \le 2^r \left(1 - \frac{\eta}{2}\right)^m \le 2^r e^{-\eta m / 2},$$
using $1 - x \le e^{-x}$ for all $x \in \mathbb{R}$. $\square$

---

## 5. Construction and Proof of Theorem 2

Fix any integer $k \ge 2^{17}$ and any label space $\mathcal{Y}$ with $|\mathcal{Y}| \ge k$ (finite or infinite). Identify $\{0, 1, \dots, k - 1\}$ with a $k$-element subset of $\mathcal{Y}$. Define the integer parameters:
$$b := \lfloor \log_2 k \rfloor \ge 17, \qquad N := k b, \qquad m_1 := 2k, \qquad m_2 := 4k, \qquad \tau := 6k, \qquad s := 16k.$$
Note that $2^b \le k < 2^{b+1}$, hence $2^N = (2^b)^k \le k^k$, and $s = 16k < 17k \le kb = N$.

Set the domain $\mathcal{X} := [N]$. Define the deterministic co-sparse family
$$\mathcal{H}_{\mathrm{cs}} := \big\{h: [N] \to \{0, 1, \dots, k - 1\} \;\big|\; |\{x \in [N] : h(x) \neq 0\}| \le \tau\big\}.$$
Let $\mathcal{T}_{\mathrm{bad}} := \{T \subseteq [N] : |[N] \setminus T| > \tau\}$. Independently for each $T \in \mathcal{T}_{\mathrm{bad}}$, draw a random function $h_T: [N] \to \{0, 1, \dots, k - 1\}$ by setting:
- $h_T(x) := 0$ for all $x \in T$;
- $(h_T(x))_{x \in [N] \setminus T}$ i.i.d. uniform in $\{1, \dots, k - 1\}$.

Set $\mathcal{H}_{\mathrm{bad}} := \{h_T : T \in \mathcal{T}_{\mathrm{bad}}\}$, $\mathcal{H}_0 := \mathcal{H}_{\mathrm{cs}} \cup \mathcal{H}_{\mathrm{bad}}$, and let
$$\mathcal{H}_k := S_{\mathcal{Y}} \circ \mathcal{H}_0$$
be its symmetric closure. Clearly $\mathcal{H}_k$ is symmetric for every realization of $\mathcal{H}_{\mathrm{bad}}$.

We analyze three bad events:
- $\mathcal{E}_1$: There exist $T \in \mathcal{T}_{\mathrm{bad}}$ and $c \in \{1, \dots, k - 1\}$ such that $|\{x \in [N] \setminus T : h_T(x) = c\}| \ge m_1$.
- $\mathcal{E}_2$: There exist distinct $T, T' \in \mathcal{T}_{\mathrm{bad}}$ and a subset $W_0 \subseteq ([N] \setminus T) \cap ([N] \setminus T')$ of size $|W_0| = m_2$ such that $\ker(h_T|_{W_0}) = \ker(h_{T'}|_{W_0})$.
- $\mathcal{E}_3$: $d_N(\mathcal{H}_k) \ge s$.

### Step 1: Bound on $\mathbb{P}(\mathcal{E}_1)$
For fixed $T \in \mathcal{T}_{\mathrm{bad}}$ and $c \in \{1, \dots, k - 1\}$, the count $|\{x \in [N] \setminus T : h_T(x) = c\}|$ is $\mathrm{Binomial}(|[N] \setminus T|, 1/(k-1))$, so the probability it is at least $m_1 = 2k$ is at most $\binom{N}{2k}(k-1)^{-2k}$. Using $|\mathcal{T}_{\mathrm{bad}}| < 2^N \le k^k$ and Lemma 1 ($\binom{N}{2k} < (3N/(2k))^{2k} = (3b/2)^{2k}$),
$$\mathbb{P}(\mathcal{E}_1) \le 2^N (k - 1) \binom{N}{2k} (k - 1)^{-2k} < (k - 1) \left(\frac{9 b^2 k}{4(k - 1)^2}\right)^k.$$
For fixed $b \ge 17$, the function $k \mapsto k/(k-1)^2$ is strictly decreasing on $k \ge 2$, hence maximized at $k = 2^b$. Define $a_b := \frac{9 b^2 2^b}{4(2^b - 1)^2}$. At $b = 17$, $a_{17} = \frac{9 \cdot 289 \cdot 131072}{4 \cdot 131071^2} < \frac{1}{100}$. Moreover, for every $b \ge 17$,
$$\frac{a_{b+1}}{a_b} = \left(\frac{b + 1}{b}\right)^2 \cdot \frac{2(2^b - 1)^2}{(2^{b+1} - 1)^2} < \left(\frac{18}{17}\right)^2 \cdot \frac{1}{2} = \frac{162}{289} < 1,$$
because $2^{b+1} - 1 > 2(2^b - 1)$. Hence $a_b < \frac{1}{100}$ for all $b \ge 17$, giving
$$\mathbb{P}(\mathcal{E}_1) < (k - 1) \cdot 100^{-k} < \frac{1}{4}.$$

### Step 2: Bound on $\mathbb{P}(\mathcal{E}_2)$
Fix distinct $T, T' \in \mathcal{T}_{\mathrm{bad}}$ and $W_0 \subseteq ([N] \setminus T) \cap ([N] \setminus T')$ with $|W_0| = m_2 = 4k$. Condition on $h_T|_{W_0}$, which induces some partition $\mathcal{P} = \ker(h_T|_{W_0})$ of $W_0$ into $r \le k - 1$ nonempty blocks. Since $h_{T'}|_{W_0}$ is independent of $h_T|_{W_0}$ and uniform over $\{1, \dots, k-1\}^{W_0}$, the number of assignments in $\{1, \dots, k-1\}^{W_0}$ inducing $\mathcal{P}$ is $(k-1)(k-2)\cdots(k-r) \le (k-1)^{k-1}$. Therefore
$$\mathbb{P}\big(\ker(h_{T'}|_{W_0}) = \ker(h_T|_{W_0})\big) \le \frac{(k - 1)^{k - 1}}{(k - 1)^{4k}} = (k - 1)^{-(3k + 1)}.$$
The number of unordered pairs $\{T, T'\}$ is $\binom{|\mathcal{T}_{\mathrm{bad}}|}{2} < \frac{1}{2} 2^{2N} \le \frac{1}{2} k^{2k}$. Applying Lemma 1 ($\binom{N}{4k} < (3b/4)^{4k}$),
$$\mathbb{P}(\mathcal{E}_2) < \frac{1}{2} k^{2k} \left(\frac{3b}{4}\right)^{4k} (k - 1)^{-(3k + 1)} = \frac{1}{2(k - 1)} \left(\frac{k^2}{(k - 1)^3} \left(\frac{3b}{4}\right)^4\right)^k.$$
For fixed $b \ge 17$, the ratio $k^2/(k-1)^3$ is strictly decreasing in $k \ge 2$ since $(k+1)^2(k-1)^3 = (k^2 - 1)^2(k - 1) = k^5 - k^4 - 2k^3 + 2k^2 + k - 1 < k^5$. Thus it is maximized at $k = 2^b$. Define $c_b := \frac{2^{2b}}{(2^b - 1)^3} \left(\frac{3b}{4}\right)^4$. At $b = 17$, direct rational evaluation gives $c_{17} = \frac{2^{34} \cdot 51^4}{4^4 \cdot (2^{17} - 1)^3} < \frac{1}{4}$. For all $b \ge 17$, since $2^{b+1} - 1 > 2(2^b - 1)$,
$$\frac{c_{b+1}}{c_b} = \left(\frac{b + 1}{b}\right)^4 \cdot \frac{4(2^b - 1)^3}{(2^{b+1} - 1)^3} < \left(\frac{18}{17}\right)^4 \cdot \frac{1}{2} = \frac{104976}{167042} < 1.$$
Hence $c_b < \frac{1}{4}$ for all $b \ge 17$, giving
$$\mathbb{P}(\mathcal{E}_2) < \frac{1}{2(k - 1)} \cdot 4^{-k} < \frac{1}{4}.$$

### Step 3: Bound on $\mathbb{P}(\mathcal{E}_3)$
Suppose $C \subseteq [N]$ of size $|C| = s = 16k$ is $N$-shattered by $\mathcal{H}_k = S_{\mathcal{Y}} \circ \mathcal{H}_0$ with witnesses $f_1, f_2: C \to \mathcal{Y}$. By the key equivalence, shattering depends only on the collection of partitions $\{\ker(g_B) : B \subseteq C\}$. Since $|\operatorname{im}(f_1) \cup \operatorname{im}(f_2)| \le 2s$, relabeling $\operatorname{im}(f_1) \cup \operatorname{im}(f_2)$ into $[2s]$ shows there are at most $(2s)^{2s}$ inequivalent witness pairs $(f_1, f_2)$ on $C$ (independently of $|\mathcal{Y}|$).

Fix $C$ of size $s = 16k$ and a witness pair $(f_1, f_2)$ on $C$. Since $q = s/8 = 2k \ge 2^{18} > 34$, Lemma 3 guarantees that at least $2^{s-1} = 2^{16k - 1}$ subsets $B \subseteq C$ are $\frac{5}{8}$-balanced (every block of $\ker(g_B)$ has size strictly less than $\frac{5}{8} s = 10k$).

Now observe that every $h \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ is constant outside an exception set of size at most $\tau = 6k$, so $\ker(h|_C)$ has a block of size at least $s - \tau = 10k$. Consequently, **no** function in $S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ can match $g_B$ for any $\frac{5}{8}$-balanced $B \subseteq C$. Every $\frac{5}{8}$-balanced $B$ must therefore be realized by some $\phi \circ h_T$ with $T \in \mathcal{T}_{\mathrm{bad}}$, which in particular forces $|\ker(g_B)| \le k$. By Lemma 2, each partition of $C$ into at most $k$ blocks arises from at most $2^k$ subsets $B \subseteq C$. Hence the $\frac{5}{8}$-balanced subsets generate at least
$$L := \frac{2^{16k - 1}}{2^k} = 2^{15k - 1}$$
distinct $\frac{5}{8}$-balanced partitions $\mathcal{P}_1, \dots, \mathcal{P}_L$ of $C$ (each having at most $k$ blocks, all of size $< 10k$), all of which must appear in $\{\ker(h_T|_C) : T \in \mathcal{T}_{\mathrm{bad}}\}$.

Because each single $h_T$ induces only one partition $\ker(h_T|_C)$, realizing all $L$ distinct partitions requires $L$ pairwise distinct indices $T_1, \dots, T_L \in \mathcal{T}_{\mathrm{bad}}$ with $\ker(h_{T_i}|_C) = \mathcal{P}_i$ for all $1 \le i \le L$. By independence of $\{h_T : T \in \mathcal{T}_{\mathrm{bad}}\}$ and the union bound,
$$\mathbb{P}\!\left(\forall\, i \in [L],\; \exists\, T \in \mathcal{T}_{\mathrm{bad}} : \ker(h_T|_C) = \mathcal{P}_i\right) \le \sum_{\substack{(T_1, \dots, T_L) \\ \text{pairwise distinct}}} \prod_{i=1}^L \mathbb{P}(\ker(h_{T_i}|_C) = \mathcal{P}_i) \le \prod_{i=1}^L \left(\sum_{T \in \mathcal{T}_{\mathrm{bad}}} \mathbb{P}(\ker(h_T|_C) = \mathcal{P}_i)\right).$$
For any fixed $\frac{5}{8}$-balanced partition $\mathcal{P}_i$ and any $T \in \mathcal{T}_{\mathrm{bad}}$: since $h_T(x) = 0 \iff x \in T$, $\ker(h_T|_C) = \mathcal{P}_i$ is possible only if $C \cap T$ is empty or is a single block of $\mathcal{P}_i$. In either case $|C \cap T| < 10k$, so $|C \setminus T| \ge 6k + 1$, and conditioned on $C \cap T$ the remaining $r' \le k - 1$ blocks on $C \setminus T$ are realized with probability at most $(k - 1)^{k - 1 - (6k + 1)} = (k - 1)^{-(5k + 2)}$. Summing over all $|\mathcal{T}_{\mathrm{bad}}| < 2^N \le k^k$ sets $T$ gives
$$\sum_{T \in \mathcal{T}_{\mathrm{bad}}} \mathbb{P}(\ker(h_T|_C) = \mathcal{P}_i) < \frac{k^k}{(k - 1)^{5k + 2}} = \frac{1}{(k - 1)^2} \left(\frac{k}{(k - 1)^5}\right)^k < \frac{1}{2}$$
for all $k \ge 3$ (since $(k - 1)^2 \ge 4$ and $k / (k - 1)^5 \le 3/32 < 1$ for $k \ge 3$; in particular, this holds strictly for all $k \ge 2^{17}$ in our construction). Therefore, union-bounding over all $\binom{N}{s}$ subsets $C$ and all $(2s)^{2s}$ inequivalent witness pairs $(f_1, f_2)$ on $C$,
$$\mathbb{P}(\mathcal{E}_3) \le \binom{N}{s} (2s)^{2s} \cdot 2^{-L}.$$
Since $N = kb < k^2$, $\binom{N}{s} (2s)^{2s} \le N^{16k} (32k)^{32k} < (32 k^2)^{32k} < (2^{5 + 2(b + 1)})^{32k} = 2^{32k(2b + 7)}$. Because $b < k$, we have $32k(2b + 7) < 32k(2k + 7) \le 2^{15k - 1} - 2 = L - 2$ for all $k \ge 2$ (checked at $k = 2$: $32 \cdot 2 \cdot 11 = 704 < 2^{29} - 2$; and as $k \to k + 1$, $32k(2k + 7)$ grows by a factor $< 2$ while $2^{15k - 1}$ grows by $2^{15}$). Thus
$$\mathbb{P}(\mathcal{E}_3) < 2^{-2} = \frac{1}{4}.$$

### Step 4: Existence and Exact Dimension Bounds
Combining Steps 1–3 gives $\mathbb{P}(\mathcal{E}_1 \cup \mathcal{E}_2 \cup \mathcal{E}_3) < \frac{1}{4} + \frac{1}{4} + \frac{1}{4} = \frac{3}{4} < 1$. Hence there exists a deterministic realization of $\mathcal{H}_{\mathrm{bad}}$ for which $\neg\mathcal{E}_1 \wedge \neg\mathcal{E}_2 \wedge \neg\mathcal{E}_3$ holds simultaneously. Fix such a realization and its symmetric closure $\mathcal{H}_k = S_{\mathcal{Y}} \circ \mathcal{H}_0$.

1. **$d_N(\mathcal{H}_k) \le 16k - 1$:** immediate from $\neg\mathcal{E}_3$.
2. **$d_N(\mathcal{H}_k) \ge 6k$:** on $C = [6k] \subseteq [N]$, take $f_1 \equiv 0$, $f_2 \equiv 1$. For every $B \subseteq C$, the function $h_B$ equal to $0$ on $([N] \setminus C) \cup B$ and $1$ on $C \setminus B$ has $|\{x \in [N] : h_B(x) \neq 0\}| = |C \setminus B| \le 6k = \tau$, so $h_B \in \mathcal{H}_{\mathrm{cs}} \subseteq \mathcal{H}_k$. Thus $[6k]$ is $N$-shattered.
3. **$d_G(\mathcal{H}_k) = N$:** take witness $f \equiv 0$ on $[N]$. For every $T \subseteq [N]$:
   - if $|[N] \setminus T| \le \tau$, the function $g_T$ equal to $0$ on $T$ and $1$ on $[N] \setminus T$ lies in $\mathcal{H}_{\mathrm{cs}} \subseteq \mathcal{H}_k$ and satisfies $g_T(x) = 0 \iff x \in T$;
   - if $|[N] \setminus T| > \tau$, then $T \in \mathcal{T}_{\mathrm{bad}}$, and $h_T \in \mathcal{H}_{\mathrm{bad}} \subseteq \mathcal{H}_k$ satisfies $h_T(x) = 0 \iff x \in T$.
   Hence $[N]$ is $G$-shattered by $\mathcal{H}_k$, so $d_G(\mathcal{H}_k) = N = k \lfloor \log_2 k \rfloor = \Theta(d_N(\mathcal{H}_k) \ln d_N(\mathcal{H}_k))$. $\square$

### Corollary 2.1 (Exact-Dimension Padding for Every $d \ge 16 \cdot 2^{17}$)
For every integer $d \ge 16 \cdot 2^{17}$ and every label space $\mathcal{Y}$ with $|\mathcal{Y}| \ge \lfloor d / 16 \rfloor$ (finite or infinite), there exists an $S_{\mathcal{Y}}$-symmetric hypothesis class $\widetilde{\mathcal{H}}_d$ with exact Natarajan dimension $d_N(\widetilde{\mathcal{H}}_d) = d$ and $d_G(\widetilde{\mathcal{H}}_d) = \Theta(d \ln d)$.

*Proof.* Set $k := \lfloor d / 16 \rfloor \ge 2^{17}$ and let $\mathcal{H}_k \subseteq \mathcal{Y}^{[N]}$ ($N = k \lfloor \log_2 k \rfloor$) be the $S_{\mathcal{Y}}$-symmetric class of Theorem 2, which satisfies $6k \le d_N(\mathcal{H}_k) \le 16k - 1 < d$. Define $r := d - d_N(\mathcal{H}_k) \ge 1$ (note $r < d$) and form the disjoint-domain Cartesian product
$$\widetilde{\mathcal{H}}_d := \mathcal{H}_k \times \mathcal{Y}^{[r]} \subseteq \mathcal{Y}^{[N] \sqcup [r]},$$
where $\mathcal{Y}^{[r]}$ is the set of all functions $[r] \to \mathcal{Y}$ and each pair $(h, g)$ acts as $h$ on $[N]$ and $g$ on $[r]$.
1. **$S_{\mathcal{Y}}$-symmetry:** For every $\phi \in S_{\mathcal{Y}}$ and $(h, g) \in \mathcal{H}_k \times \mathcal{Y}^{[r]}$, $\phi \circ (h, g) = (\phi \circ h, \phi \circ g) \in \mathcal{H}_k \times \mathcal{Y}^{[r]}$, since $\mathcal{H}_k$ is $S_{\mathcal{Y}}$-symmetric and $\mathcal{Y}^{[r]}$ is closed under all post-compositions.
2. **Additivity of $d_N$ and $d_G$:** For any nonempty classes $\mathcal{H}_1 \subseteq \mathcal{Y}^{\mathcal{X}_1}$ and $\mathcal{H}_2 \subseteq \mathcal{Y}^{\mathcal{X}_2}$ on disjoint domains $\mathcal{X}_1 \cap \mathcal{X}_2 = \emptyset$, a finite subset $C_1 \sqcup C_2$ ($C_i \subseteq \mathcal{X}_i$) is $N$-shattered (respectively, $G$-shattered) by $\mathcal{H}_1 \times \mathcal{H}_2$ if and only if $C_1$ is $N$-shattered (respectively, $G$-shattered) by $\mathcal{H}_1$ and $C_2$ is $N$-shattered (respectively, $G$-shattered) by $\mathcal{H}_2$, because realizations $(h_1, h_2)$ decouple coordinatewise across $\mathcal{X}_1$ and $\mathcal{X}_2$. Hence $d_N(\mathcal{H}_1 \times \mathcal{H}_2) = d_N(\mathcal{H}_1) + d_N(\mathcal{H}_2)$ and $d_G(\mathcal{H}_1 \times \mathcal{H}_2) = d_G(\mathcal{H}_1) + d_G(\mathcal{H}_2)$.
3. **Dimensions of $\mathcal{Y}^{[r]}$:** Since $|\mathcal{Y}| \ge k \ge 2$, taking two distinct labels $0, 1 \in \mathcal{Y}$ shows $[r]$ is both $N$-shattered (via $f_1 \equiv 0$, $f_2 \equiv 1$) and $G$-shattered (via $f \equiv 0$) by $\mathcal{Y}^{[r]}$, so $d_N(\mathcal{Y}^{[r]}) = d_G(\mathcal{Y}^{[r]}) = r$.
4. **Conclusion:** Therefore $d_N(\widetilde{\mathcal{H}}_d) = d_N(\mathcal{H}_k) + r = d$ and $d_G(\widetilde{\mathcal{H}}_d) = d_G(\mathcal{H}_k) + r = k \lfloor \log_2 k \rfloor + r$. Since $k = \lfloor d / 16 \rfloor \ge d / 17$ (as $d \ge 16 \cdot 2^{17} > 272$) and $1 \le r < d$, we obtain $d_G(\widetilde{\mathcal{H}}_d) = \Theta(d \ln d)$ for every integer $d \ge 16 \cdot 2^{17}$. $\square$

---

## 6. Proof of Theorem 3 (Affirmative Resolution of Open Question 19)

Fix $k \ge 2^{17}$, any label space $\mathcal{Y}$ with $|\mathcal{Y}| \ge k$, and the deterministic symmetric class $\mathcal{H}_k = S_{\mathcal{Y}} \circ (\mathcal{H}_{\mathrm{cs}} \cup \mathcal{H}_{\mathrm{bad}})$ from Theorem 2 satisfying $\neg\mathcal{E}_1 \wedge \neg\mathcal{E}_2 \wedge \neg\mathcal{E}_3$. Fix an arbitrary well-ordering on $\mathcal{H}_k$ for deterministic tie-breaking.

### 6.1 The Bad ERM Learner $\mathcal{A}_{\mathrm{bad}}$ and Proof of Theorem 3(a)
*Attribution.* The bad-ERM construction below (outputting a hypothesis that agrees with a constant observed label on $X_S$ and disagrees on every unseen point in $[N] \setminus X_S$) and the heavy-point marginal distribution follow the mechanism of Daniely et al. (*JMLR* **16**, 2015, Theorem 9 / Example 1). Our contribution is constructing the symmetric class $\mathcal{H}_k$ with $d_G(\mathcal{H}_k) = \Theta(d_N(\mathcal{H}_k) \ln d_N(\mathcal{H}_k))$ and pairing it with the good ERM learner $\mathcal{A}_{\mathrm{good}}$ in §6.2 achieving sample complexity $O((d_N(\mathcal{H}_k) + \ln(1/\delta))/\varepsilon)$ to realize the $\Omega(\ln d_N)$ ERM-vs-ERM gap on a symmetric class.

Given any sample $S = ((x_1, y_1), \dots, (x_m, y_m)) \in ([N] \times \mathcal{Y})^m$, let $X_S := \{x_1, \dots, x_m\}$ and $e^* := \min_{h \in \mathcal{H}_k} L_S(h)$. Define $\mathcal{A}_{\mathrm{bad}}(S)$ as follows:
- If $y_1 = y_2 = \dots = y_m = c$ for a single label $c \in \mathcal{Y}$ (so $e^* = 0$, since the constant function $h_c \equiv c$ lies in $S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}} \subseteq \mathcal{H}_k$): fix a permutation $\pi_c \in S_{\mathcal{Y}}$ with $\pi_c(0) = c$.
  - If $|[N] \setminus X_S| > \tau$, output $\hat{h} := \pi_c \circ h_{X_S} \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{bad}} \subseteq \mathcal{H}_k$.
  - If $|[N] \setminus X_S| \le \tau$, let $g_{X_S} \in \mathcal{H}_{\mathrm{cs}}$ be defined by $g_{X_S}(x) = 0$ on $X_S$ and $1$ on $[N] \setminus X_S$, and output $\hat{h} := \pi_c \circ g_{X_S} \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}} \subseteq \mathcal{H}_k$.
  In both cases, $\hat{h}(x) = c \iff x \in X_S$, so $L_S(\hat{h}) = 0 = e^*$.
- Otherwise, output the least $h \in \mathcal{H}_k$ with $L_S(h) = e^*$.

Thus $\mathcal{A}_{\mathrm{bad}}$ is a deterministic ERM learner for $\mathcal{H}_k$.

**Lower bound $\Omega(N/\varepsilon)$.** Let $\varepsilon \in (0, 1/2)$ and $\delta \in (0, 1/2)$. Consider the realizable distribution $D$ labeled by the constant function $h^* \equiv 0$ with marginal $D_X(1) := 1 - 2\varepsilon$ and $D_X(j) := \frac{2\varepsilon}{N - 1}$ for $j = 2, \dots, N$. Set $m^* := \lfloor (N - 1)/(8\varepsilon) \rfloor$; since $N \ge 17 \cdot 2^{17}$ and $8\varepsilon < 4$, we have $m^* \ge 1$. For **every** integer $1 \le m \le m^*$ (and in particular at $m = m^*$), draw $S \sim D^m$ and let $K := |\{i \in [m] : x_i \neq 1\}| \sim \mathrm{Binomial}(m, 2\varepsilon)$. Since $|X_S \cap \{2, \dots, N\}| \le K$ and $\mathcal{A}_{\mathrm{bad}}(S)$ disagrees with $h^* \equiv 0$ on every point of $[N] \setminus X_S$,
$$L_D(\mathcal{A}_{\mathrm{bad}}(S)) = D_X([N] \setminus X_S) \ge \frac{2\varepsilon}{N - 1}\big((N - 1) - K\big) = 2\varepsilon\left(1 - \frac{K}{N - 1}\right).$$
Whenever $K < \frac{N - 1}{2}$, we have $L_D(\mathcal{A}_{\mathrm{bad}}(S)) > \varepsilon$. Since $\mathbb{E}[K] = 2\varepsilon m \le 2\varepsilon m^* \le \frac{N - 1}{4}$, Markov's inequality gives
$$\mathbb{P}\!\left(K \ge \frac{N - 1}{2}\right) \le \frac{\mathbb{E}[K]}{(N - 1)/2} \le \frac{1}{2},$$
hence $\mathbb{P}_{S \sim D^m}(L_D(\mathcal{A}_{\mathrm{bad}}(S)) > \varepsilon) \ge \frac{1}{2} > \delta$ for every $1 \le m \le m^*$. Because the PAC guarantee fails at $m = m^*$ (indeed at every $1 \le m \le m^*$), no integer $m_0 \le m^*$ can satisfy $\forall m \ge m_0,\; \mathbb{P}_{S \sim D^m}[L_D(\mathcal{A}_{\mathrm{bad}}(S)) > \varepsilon] \le \delta$. Therefore
$$m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta) \ge m^* + 1 = \left\lfloor \frac{N - 1}{8\varepsilon} \right\rfloor + 1 > \frac{N - 1}{8\varepsilon}.$$

**Lower bound $\Omega(\ln(1/\delta)/\varepsilon)$.** Let $\varepsilon \in (0, 1/4)$ and $\delta \in (0, 1/2)$. If $\frac{\ln(1/\delta)}{4\varepsilon} \le 1$, then $m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta) \ge 1 \ge \frac{\ln(1/\delta)}{4\varepsilon}$ holds trivially by definition ($m_0 \ge 1$). Otherwise, let $m' := \lceil \ln(1/\delta)/(4\varepsilon) \rceil - 1 \ge 1$, so $m' < \frac{\ln(1/\delta)}{4\varepsilon}$. Consider the realizable distribution $D'$ labeled by $h^* \equiv 0$ with $D'_X(1) = 1 - 2\varepsilon$ and $D'_X(2) = 2\varepsilon$. For every integer $1 \le m \le m'$ (and in particular at $m = m'$), draw $S \sim (D')^m$. Whenever $2 \notin X_S$, $\mathcal{A}_{\mathrm{bad}}(S)$ disagrees with $0$ at point $2$, incurring $L_{D'}(\mathcal{A}_{\mathrm{bad}}(S)) \ge 2\varepsilon > \varepsilon$. Since $2\varepsilon \in (0, 1/2)$ and $1 - x \ge e^{-2x}$ for all $x \in [0, 1/2]$,
$$\mathbb{P}_{S \sim (D')^m}(L_{D'}(\mathcal{A}_{\mathrm{bad}}(S)) > \varepsilon) \ge \mathbb{P}(2 \notin X_S) = (1 - 2\varepsilon)^m \ge e^{-4\varepsilon m} \ge e^{-4\varepsilon m'} > \delta.$$
Because the PAC guarantee fails at $m = m'$ (indeed for every $1 \le m \le m'$), no integer $m_0 \le m'$ can satisfy the $\forall m \ge m_0$ guarantee, yielding
$$m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta) \ge m' + 1 = \left\lceil \frac{\ln(1/\delta)}{4\varepsilon} \right\rceil \ge \frac{\ln(1/\delta)}{4\varepsilon}.$$

### 6.2 The Good ERM Learner $\mathcal{A}_{\mathrm{good}}$ and Proof of Theorem 3(b)
For any $h \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$, define its minimum exception size
$$\operatorname{exc}(h) := \min_{c \in \mathcal{Y}} \big|\{x \in [N] : h(x) \neq c\}\big| \le \tau = 6k.$$
Given any sample $S = ((x_1, y_1), \dots, (x_m, y_m)) \in ([N] \times \mathcal{Y})^m$ with $e^* := \min_{h \in \mathcal{H}_k} L_S(h)$, define $\mathcal{A}_{\mathrm{good}}(S)$ as follows:
- **Rule 1:** If there exists $h \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ with $L_S(h) = e^*$, output one that minimizes $\operatorname{exc}(h)$ (breaking ties by the fixed well-ordering).
- **Rule 2:** Otherwise, output the least $h \in \mathcal{H}_k$ with $L_S(h) = e^*$.

Clearly $\mathcal{A}_{\mathrm{good}}$ is a deterministic ERM learner for $\mathcal{H}_k$. Notice a key property of Rule 1 on any realizable sample $S$ ($e^* = 0$): if $\hat{h} = \mathcal{A}_{\mathrm{good}}(S) \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ attains $\operatorname{exc}(\hat{h})$ with background label $\hat{c}$ and exception set $\hat{E} := \{x \in [N] : \hat{h}(x) \neq \hat{c}\}$, then $\hat{E} \subseteq X_S$ (so $\hat{h}(x) = \hat{c}$ for every unseen $x \in [N] \setminus X_S$). Indeed, if some $x_0 \in \hat{E} \setminus X_S$ existed, modifying $\hat{h}(x_0)$ to $\hat{c}$ would yield a consistent hypothesis in $S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ with strictly smaller exception size (as the modified function still takes at most $k$ distinct values and lies in $S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$).

Now fix any $\varepsilon, \delta \in (0, 1)$, set
$$m_0 := \left\lceil \frac{4\big(8k \ln 2 + \ln(4/\delta)\big)}{\varepsilon} \right\rceil \ge 1,$$
and fix **any** integer $m \ge m_0$ and **any** realizable distribution $D$ with true labeling function $h^* \in \mathcal{H}_k$ and marginal $D_X$. Note that $e^{-\varepsilon m / 4} \le e^{-\varepsilon m_0 / 4} \le 2^{-8k} \cdot \frac{\delta}{4}$ uniformly for every $m \ge m_0$. We analyze both possible memberships of $h^* \in \mathcal{H}_k$:

#### Case 1: $h^* \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$
Choose a background label $c^* \in \mathcal{Y}$ with $E^* := \{x \in [N] : h^*(x) \neq c^*\}$ of size $|E^*| \le \tau = 6k$, and let $T^* := [N] \setminus E^*$. Since $h^* \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ is consistent with $S$, Rule 1 always fires and outputs $\hat{h} \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ with background label $\hat{c}$ and exception set $\hat{E} \subseteq X_S$ ($|\hat{E}| \le 6k$). Define two good events:
- $G_1$: either $|X_S \cap T^*| > 6k$ or $D_X(T^* \setminus X_S) \le \varepsilon/2$;
- $G_2$: $D_X(E^* \setminus X_S) \le \varepsilon/2$.

Since $|X_S \cap E^*| \le |E^*| \le 6k$ always holds, Lemma 4 with $r = 6k$ and $\eta = \varepsilon/2$ yields
$$\mathbb{P}(\neg G_1) \le 2^{6k} e^{-\varepsilon m / 4} \le \frac{\delta}{4}, \qquad \mathbb{P}(\neg G_2) \le 2^{6k} e^{-\varepsilon m / 4} \le \frac{\delta}{4}.$$
Assume $G_1 \cap G_2$ holds (probability $\ge 1 - \delta/2 > 1 - \delta$).
- If $\hat{c} = c^*$: since $\hat{h}(x) = \hat{c} = c^* = h^*(x)$ on $T^* \setminus X_S$ and $\hat{h} = h^*$ on $X_S$, we have $\{x : \hat{h}(x) \neq h^*(x)\} \subseteq E^* \setminus X_S$, so $L_D(\hat{h}) \le D_X(E^* \setminus X_S) \le \varepsilon/2 < \varepsilon$.
- If $\hat{c} \neq c^*$: every $x \in X_S \cap T^*$ has $\hat{h}(x) = h^*(x) = c^* \neq \hat{c}$, so $X_S \cap T^* \subseteq \hat{E}$, forcing $|X_S \cap T^*| \le |\hat{E}| \le 6k$. By $G_1$, $D_X(T^* \setminus X_S) \le \varepsilon/2$. Combined with $G_2$, $L_D(\hat{h}) \le D_X([N] \setminus X_S) = D_X(T^* \setminus X_S) + D_X(E^* \setminus X_S) \le \varepsilon$.

#### Case 2: $h^* = \pi^* \circ h_{T^*} \notin S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$
Here $T^* \in \mathcal{T}_{\mathrm{bad}}$, $U^* := [N] \setminus T^*$ has $|U^*| > 6k$, and $c^* := \pi^*(0)$ is the label on $T^*$. Let $L(S) := \{h^*(x) : x \in X_S\}$ be the observed label set. Define three good events:
- $G_1$: either $|X_S \cap T^*| > 6k$ or $D_X(T^* \setminus X_S) \le \varepsilon/2$;
- $G_2$: either $|X_S \cap U^*| > 8k$ or $D_X(U^* \setminus X_S) \le \varepsilon/2$;
- $G_3$: $D_X(\{x \in [N] : h^*(x) \notin L(S)\}) \le \varepsilon$.

By Lemma 4 (with $\eta = \varepsilon/2$, $r = 6k$ and $r = 8k$), $\mathbb{P}(\neg G_1) \le 2^{6k} e^{-\varepsilon m / 4} \le \delta/4$ and $\mathbb{P}(\neg G_2) \le 2^{8k} e^{-\varepsilon m / 4} \le \delta/4$. For $G_3$, since $|\operatorname{im}(h^*)| \le k$, there are at most $2^k$ subsets $R \subseteq \operatorname{im}(h^*)$; if $\neg G_3$ occurs, then $R = \operatorname{im}(h^*) \setminus L(S)$ satisfies $D_X((h^*)^{-1}(R)) > \varepsilon$ and is missed by all $m$ draws, so
$$\mathbb{P}(\neg G_3) \le 2^k (1 - \varepsilon)^m \le 2^k e^{-\varepsilon m} \le 2^k \cdot 2^{-32k} \left(\frac{\delta}{4}\right)^4 < \frac{\delta}{4}.$$
Assume $G_1 \cap G_2 \cap G_3$ holds (probability $\ge 1 - \frac{3\delta}{4} > 1 - \delta$).

- **Subcase 2a (Rule 1 fires):** $\mathcal{A}_{\mathrm{good}}(S)$ outputs $\hat{h} \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ with background label $\hat{c}$ and exception set $\hat{E} \subseteq X_S$ ($|\hat{E}| \le 6k$).
  - If $\hat{c} = c^*$: every $x \in X_S \cap U^*$ satisfies $h^*(x) \neq c^* = \hat{c}$, so $X_S \cap U^* \subseteq \hat{E}$, forcing $|X_S \cap U^*| \le 6k \le 8k$. By $G_2$, $D_X(U^* \setminus X_S) \le \varepsilon/2$. Since $\hat{h}(x) = c^* = h^*(x)$ on $T^* \setminus X_S$ and $\hat{h} = h^*$ on $X_S$, $L_D(\hat{h}) \le D_X(U^* \setminus X_S) \le \varepsilon/2 < \varepsilon$.
  - If $\hat{c} \neq c^*$: first, $X_S \cap T^* \subseteq \hat{E}$ gives $|X_S \cap T^*| \le 6k$, so $D_X(T^* \setminus X_S) \le \varepsilon/2$ by $G_1$. Second, every $x \in X_S \cap U^*$ either has $h^*(x) \neq \hat{c}$ (hence $x \in \hat{E}$, at most $6k$ points) or has $h^*(x) = \hat{c}$ (which by $\neg\mathcal{E}_1$ occurs on at most $m_1 - 1 = 2k - 1$ points of $U^*$). Thus $|X_S \cap U^*| \le 6k + (2k - 1) < 8k$, so $D_X(U^* \setminus X_S) \le \varepsilon/2$ by $G_2$. Hence $L_D(\hat{h}) \le D_X(T^* \setminus X_S) + D_X(U^* \setminus X_S) \le \varepsilon$.
- **Subcase 2b (Rule 2 fires):** No hypothesis in $S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ is consistent with $S$, so $\mathcal{A}_{\mathrm{good}}(S)$ outputs $\hat{h} = \hat{\pi} \circ h_{\hat{T}} \in S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{bad}}$ consistent with $S$.
  1. First, $|X_S \cap U^*| > 6k$: otherwise the function equal to $h^*(x)$ on $X_S \cap U^*$ and $c^*$ on $[N] \setminus (X_S \cap U^*)$ would be consistent with $S$ and lie in $S_{\mathcal{Y}} \circ \mathcal{H}_{\mathrm{cs}}$ (with exception set $X_S \cap U^*$ of size $\le 6k$ and range contained in $\pi^*(\{0, 1, \dots, k - 1\})$ of size $k$), contradicting that Rule 1 did not fire.
  2. Next, we prove $\hat{T} = T^*$. Suppose for contradiction that $\hat{T} \neq T^*$, and set $W := X_S \cap U^*$ ($|W| \ge 6k + 1$). On $W \cap \hat{T}$, consistency gives $h^*(x) = \hat{h}(x) = \hat{\pi}(0)$. If $\hat{\pi}(0) = c^*$, then $W \cap \hat{T} = \emptyset$ because $h^*(x) \neq c^*$ on $U^*$. If $\hat{\pi}(0) \neq c^*$, then by $\neg\mathcal{E}_1$, $|W \cap \hat{T}| \le |\{x \in U^* : h^*(x) = \hat{\pi}(0)\}| \le m_1 - 1 = 2k - 1$. In either case, $|W \setminus \hat{T}| \ge (6k + 1) - (2k - 1) = 4k + 2 > 4k = m_2$. Choosing any $m_2$-element subset $W_0 \subseteq W \setminus \hat{T} \subseteq ([N] \setminus T^*) \cap ([N] \setminus \hat{T})$, consistency $\hat{\pi} \circ h_{\hat{T}}|_{W_0} = \pi^* \circ h_{T^*}|_{W_0}$ implies $\ker(h_{\hat{T}}|_{W_0}) = \ker(h_{T^*}|_{W_0})$, contradicting $\neg\mathcal{E}_2$. Hence $\hat{T} = T^*$.
  3. Since $\hat{h} = \hat{\pi} \circ h_{T^*}$ and $h^* = \pi^* \circ h_{T^*}$ agree on $X_S$, for every observed label $y \in L(S)$ (say $y = h^*(x_i)$) we have $\hat{\pi}((\pi^*)^{-1}(y)) = \hat{\pi}(h_{T^*}(x_i)) = \hat{h}(x_i) = y$. Consequently, $\hat{h}(x) = h^*(x)$ for every $x \in [N]$ with $h^*(x) \in L(S)$. By $G_3$, $L_D(\hat{h}) \le D_X(\{x \in [N] : h^*(x) \notin L(S)\}) \le \varepsilon$.

Thus, for **every** integer $m \ge m_0$ and every realizable distribution $D$, $\mathbb{P}_{S \sim D^m}[L_D(\mathcal{A}_{\mathrm{good}}(S)) > \varepsilon] \le \frac{3\delta}{4} < \delta$. By the $\forall m \ge m_0$ PAC sample complexity definition of §2, this establishes $m^r_{\mathcal{A}_{\mathrm{good}}, \mathcal{H}_k}(\varepsilon, \delta) \le m_0 = \lceil 4(8k \ln 2 + \ln(4/\delta))/\varepsilon \rceil$. Since $e > 1 + 1 + \frac{1}{2} + \frac{1}{6} = \frac{8}{3}$ implies $e^6 > (8/3)^6 = 262144/729 > 256 = 2^8$, we have $8 \ln 2 < 6$, so $8k \ln 2 < 6k \le d_N(\mathcal{H}_k)$, yielding the second bound of Theorem 3(b).

### 6.3 Proof of Theorem 3(c) ($\Omega(\ln d_N)$ Ratio)
Let $k \ge 2^{17}$, $\varepsilon \in (0, 1/2)$, and $\delta \in (e^{-d_N(\mathcal{H}_k)}, 1/2)$. Writing $d_N := d_N(\mathcal{H}_k)$, we have $6k \le d_N < 16k < 16 \cdot 2^{b+1} = 2^{b+5}$, hence $\log_2 d_N < b + 5$. Since $b \ge 17$, $\frac{b}{b + 5} \ge \frac{17}{22}$, so $b > \frac{17}{22} \log_2 d_N$. Moreover, $\ln(4/\delta) = \ln 4 + \ln(1/\delta) < 2 + d_N$, and $d_N \ge 6 \cdot 2^{17} = 786432$, so
$$m^r_{\mathcal{A}_{\mathrm{good}}, \mathcal{H}_k}(\varepsilon, \delta) \le \frac{4(2 d_N + 2)}{\varepsilon} + 1 < \frac{9 d_N}{\varepsilon}.$$
Meanwhile, since $k > d_N / 16$ and $k b - 1 = k b(1 - 1/(kb)) \ge \frac{17 \cdot 2^{17} - 1}{17 \cdot 2^{17}} k b$,
$$\frac{m^r_{\mathcal{A}_{\mathrm{bad}}, \mathcal{H}_k}(\varepsilon, \delta)}{m^r_{\mathcal{A}_{\mathrm{good}}, \mathcal{H}_k}(\varepsilon, \delta)} > \frac{(k b - 1) / (8\varepsilon)}{9 d_N / \varepsilon} > \frac{17 \cdot 2^{17} - 1}{17 \cdot 2^{17}} \cdot \frac{17}{16 \cdot 22 \cdot 72} \log_2 d_N > \frac{1}{1600} \log_2 d_N = \Omega(\ln d_N).$$
This resolves Open Question 19 of Daniely et al. (2015) in the affirmative. $\square$

---

## 7. Explicit Small-Finite Symmetric Witness (Theorem 4)

To complement the asymptotic $\Omega(\ln d_N)$ separation with a completely explicit, exhaustively auditable finite instance, let $\mathcal{X} = [4]$, $\mathcal{Y} = \{0, 1, 2\}$, and define
$$\mathcal{H}_{4,3} := S_3 \circ \Big(\{(0, 0, 0, 0)\} \cup \big\{h_T : T \in \textstyle\binom{[4]}{2}\big\}\Big),$$
where for each 2-element subset $T = \{i_1, i_2\} \subset [4]$ with complement $[4] \setminus T = \{j_1 < j_2\}$, $h_T(i_1) = h_T(i_2) = 0$, $h_T(j_1) = 1$, and $h_T(j_2) = 2$. Then $|\mathcal{H}_{4,3}| = 3 + 6 \cdot 6 = 39$, $\mathcal{H}_{4,3}$ is symmetric under $S_3$, and $d_N(\mathcal{H}_{4,3}) = d_G(\mathcal{H}_{4,3}) = 3$.

Let $\mathcal{A}_{\mathrm{good}}$ be the ERM learner preferring constant hypotheses over non-constant ones (breaking remaining ties lexicographically), and let $\mathcal{A}_{\mathrm{bad}}$ be the ERM learner preferring non-constant hypotheses over constant ones (breaking remaining ties lexicographically). Under the uniform marginal distribution $U$ on $[4]$ with error threshold $\varepsilon = 1/4$ (so $L_U(\hat{h}) > 1/4$ iff $\hat{h}$ disagrees with $h^*$ on at least $2$ of the $4$ points), exact enumeration over all $39$ targets $h^* \in \mathcal{H}_{4,3}$ and all $4^m$ samples yields:
- At $m = 2$: $\max_{h^* \in \mathcal{H}_{4,3}} \mathbb{P}_{S \sim U^2}[L_U(\mathcal{A}_{\mathrm{bad}}(S)) > 1/4] = 1$, whereas $\max_{h^* \in \mathcal{H}_{4,3}} \mathbb{P}_{S \sim U^2}[L_U(\mathcal{A}_{\mathrm{good}}(S)) > 1/4] = 7/8$.
- At $m = 3$: $\max_{h^* \in \mathcal{H}_{4,3}} \mathbb{P}_{S \sim U^3}[L_U(\mathcal{A}_{\mathrm{bad}}(S)) > 1/4] = 5/8$, whereas $\max_{h^* \in \mathcal{H}_{4,3}} \mathbb{P}_{S \sim U^3}[L_U(\mathcal{A}_{\mathrm{good}}(S)) > 1/4] = 17/32$.

---

## 8. Scope and Remaining Open Questions

1. **Realizable vs. Agnostic ERM-vs-ERM Separation.** Theorem 3 resolves Open Question 19 in the realizable PAC setting (where Daniely et al. 2015, Theorem 5, Theorem 9, and Example 1, first established ERM-vs-ERM separations). Whether an analogous $\Omega(\ln d_N)$ ratio holds between two ERM learners in the **agnostic** PAC setting on symmetric classes—where empirical risk minimizers need not have zero empirical error—remains open to the best of our knowledge and lies outside the scope of the present realizable proof.
2. **Succinct Explicit Deterministic Construction for Large $k$.** Theorems 2 and 3 prove existence of $\mathcal{H}_k$ for all $k \ge 2^{17}$ via exact rational probabilistic union bounds (with an explicit finite witness for small $k$ in Theorem 4 and explicit witnesses for Theorem 1(b)–(c)). Because $|\mathcal{T}_{\mathrm{bad}}| = \Theta(2^N)$, explicitly enumerating $\mathcal{H}_{\mathrm{bad}}$ requires exponentially many entries; giving a **succinct** polynomial-time explicit deterministic construction (e.g., a $\mathrm{poly}(k)$-time evaluation oracle computing $h_T(x)$ given $T \in \mathcal{T}_{\mathrm{bad}}$ and $x \in [N]$, together with membership verification) achieving $\neg\mathcal{E}_1 \wedge \neg\mathcal{E}_2 \wedge \neg\mathcal{E}_3$ for all large $k$ without probabilistic existence remains open.
3. **Sharp Leading Constant.** For symmetric classes, Theorem 2 together with the exact-dimension padding of Corollary 2.1 proves that for every integer $d \ge 16 \cdot 2^{17}$ (with $|\mathcal{Y}| \ge \lfloor d/16 \rfloor$), $\sup_{\mathcal{H}\text{ sym},\, d_N(\mathcal{H}) = d} d_G(\mathcal{H}) = \Theta(d \ln d)$; determining the exact asymptotic constant $\lim_{d \to \infty} \sup_{\mathcal{H}} \frac{d_G(\mathcal{H})}{d \ln d}$ remains open.
