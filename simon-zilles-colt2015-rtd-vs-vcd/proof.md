# Multi-Step Downward Shifting for Recursive Teaching Dimension Versus VC Dimension

**Target Official COLT Open Problem:**  
Hans U. Simon and Sandra Zilles, *"Open Problem: Recursive Teaching Dimension Versus VC Dimension"*, Proceedings of the 28th Conference on Learning Theory (COLT 2015), PMLR vol. 40, pp. 1770–1772 (paper pp. 1–3), 2015.  
Official URL: `https://proceedings.mlr.press/v40/Simon15b.html`

---

## 1. Problem Statement and Summary of Results

Let $X$ be a finite instance space (without loss of generality $X = [n] := \{1, \dots, n\}$) and let $\mathcal{C} \subseteq \{0, 1\}^n$ be a finite nonempty concept class. For a concept $c \in \mathcal{C}$, a subset $A \subseteq [n]$ is a *teaching set* for $c$ with respect to $\mathcal{C}$ if $c|_A \neq c'|_A$ for all $c' \in \mathcal{C} \setminus \{c\}$. Let $\mathrm{TD}(c; \mathcal{C})$ denote the minimum cardinality of a teaching set for $c$ with respect to $\mathcal{C}$, and define the *best-case teaching dimension*
$$\mathrm{TD}_{\min}(\mathcal{C}) := \min_{c \in \mathcal{C}} \mathrm{TD}(c; \mathcal{C}).$$
Following Zilles et al. (2011) and Simon & Zilles (2015), the *teaching hierarchy* $(\mathcal{C}_1^{\min}, \dots, \mathcal{C}_z^{\min})$ is defined inductively by $\mathcal{C}_1 = \mathcal{C}$, $\mathcal{C}_t^{\min} = \{c \in \mathcal{C}_t : \mathrm{TD}(c; \mathcal{C}_t) = \mathrm{TD}_{\min}(\mathcal{C}_t)\}$, and $\mathcal{C}_{t+1} = \mathcal{C}_t \setminus \mathcal{C}_t^{\min}$, stopping at the smallest $z$ with $\mathcal{C}_{z+1} = \emptyset$. The *recursive teaching dimension* is
$$\mathrm{RTD}(\mathcal{C}) := \max_{1 \le t \le z} \mathrm{TD}_{\min}(\mathcal{C}_t).$$
Let $\mathrm{VCD}(\mathcal{C})$ denote the Vapnik–Chervonenkis dimension of $\mathcal{C}$ (the maximum size of a subset $A \subseteq [n]$ shattered by $\mathcal{C}$, i.e., $|\mathcal{C}|_A| = 2^{|A|}$). Since removing concepts cannot increase VC dimension, $\mathrm{RTD}(\mathcal{C}) \le \sup_{\emptyset \ne \mathcal{C}' \subseteq \mathcal{C}} \mathrm{TD}_{\min}(\mathcal{C}')$, and Doliwa et al. (2014) noted that bounding $\mathrm{RTD}(\mathcal{C})$ by a function of $\mathrm{VCD}(\mathcal{C})$ is equivalent to bounding $\mathrm{TD}_{\min}(\mathcal{C})$ by the same function of $\mathrm{VCD}(\mathcal{C})$.

Simon & Zilles (COLT 2015) posed the open problem of determining whether $\mathrm{RTD}(\mathcal{C}) = O(\mathrm{VCD}(\mathcal{C}))$. Following Kuhlmann (1999), Moran et al. (2015), Chen, Cheng, and Tang (NeurIPS 2016; $\mathrm{RTD} \le d \cdot 2^{d+1}$, and lower bound $\mathrm{RTD}/\mathrm{VCD} \ge 5/3$), and Hu, Wu, Li, and Wang (COLT 2017; $\mathrm{RTD}(\mathcal{C}) \le 39.3752\, d^2 - 3.6330\, d$), the problem is studied via the extremal function $f(x, y)$:

> **Definition ($(x, y)$-class and $f(x, y)$).** For positive integers $x, y$, a finite concept class $\mathcal{C} \subseteq \{0, 1\}^n$ is an *$(x, y)$-class* if $|\{c|_A : c \in \mathcal{C}\}| \le y$ for every subset $A \subseteq [n]$ with $|A| \le x$. Define
> $$f(x, y) := \sup\big\{ \mathrm{TD}_{\min}(\mathcal{C}) : \mathcal{C} \text{ is a finite nonempty } (x, y)\text{-class} \big\}.$$

Notice that $f(x, 1) = 0$ for every $x \ge 1$ (an $(x, 1)$-class has $|\mathcal{C}| = 1$), $f(x, y)$ is non-increasing in $x$ and non-decreasing in $y$, and by the Sauer–Shelah lemma any class with $\mathrm{VCD}(\mathcal{C}) \le d$ is an $(x, \Phi_d(x))$-class for every $x \ge 1$, where $\Phi_d(x) := \sum_{j=0}^{\min(x, d)} \binom{x}{j}$.

### Main Contributions

We introduce a downward-shifting fiber analysis (Lemma 1) that upgrades Hu–Wu–Li–Wang's single-coordinate recurrence ($x \mapsto x + 1$) to an arbitrary multi-step recurrence ($x \mapsto x + m$, $1 \le m \le k$, Theorem 2) and yields the following advances:

1. **Downward-Shifting Fiber Projection Lemma & Tightness (Lemma 1):** For every $N \subseteq \{0, 1\}^k$ containing $0^k$ with $\mathrm{TD}(0^k; N) \ge t$ and every $0 \le m \le k$,
   $$\frac{1}{\binom{k}{m}} \sum_{\substack{W \subseteq [k] \\ |W| = m}} |N|_W| \;\ge\; 1 + \frac{m t}{k},$$
   and equality holds simultaneously for all $m$ on $N_{k, t} = \{0^k, e_1, \dots, e_t\}$.
2. **Multi-Step Shifting Recurrence & Zero-Loss Telescoping (Theorem 2 & Corollary 2.1):** For all integers $x, y, z, m, k \ge 1$ with $1 \le m \le k$ and $k \ge x$,
   $$(y + 1)\!\left(1 + m \frac{k - x + 1}{k}\right) > z \;\implies\; f(x + m, z) \le f(x, y) + k.$$
   Hu–Wu–Li–Wang (COLT 2017, Lemma 7) is recovered as the $m = 1$ special case.
3. **Improved Universal Quadratic Bounds for All $d \ge 1$ (Theorems 3A, 3B & Proposition 3C):**
   - **Theorem 3A (Elementary 4-Zone Rational Bound):** For every finite concept class $\mathcal{C}$ with $\mathrm{VCD}(\mathcal{C}) = d \ge 1$,
     $$\mathrm{RTD}(\mathcal{C}) \;\le\; \frac{323}{12}\, d^2 - \frac{71}{12}\, d \;\approx\; 26.9167\, d^2 - 5.9167\, d.$$
     The proof uses purely rational arithmetic (zero Stirling or transcendental approximations) and strictly improves upon Hu–Wu–Li–Wang's $39.3752\, d^2 - 3.6330\, d$ for every $d \ge 1$.
   - **Theorem 3B (Refined 8-Zone Rational Bound):** For every $d \ge 1$,
     $$\mathrm{RTD}(\mathcal{C}) \;\le\; \frac{200{,}619{,}734{,}275}{7{,}793{,}885{,}424}\, d^2 + \frac{97{,}030{,}689{,}669}{1{,}298{,}980{,}904}\, d + \frac{656{,}900{,}823{,}986}{11{,}203{,}710{,}297} \;\approx\; 25.7407\, d^2 + 74.6975\, d + 58.6324,$$
     cutting the leading constant of Hu–Wu–Li–Wang (COLT 2017) by **34.6%** (`34.6272%`, beating Theorem 3A for all $d \ge 70$), within **0.64%** (`~0.635%`) of the numerical continuous variational benchmark $C^\star \approx 25.5783\, d^2$ of the multi-step shifting recurrence (Section 6).
   - **Proposition 3C (Small-$d$ Exact Certificates):** Purely from $f(1, 1) = 0$ and the $m = 1$ case of Theorem 2 (direct discrete evaluation of Hu–Wu–Li–Wang's Lemma 7 on exact Sauer–Shelah sums), we record explicit step certificates giving $\mathrm{RTD}(\mathcal{C}) \le 1, 6, 23, 72, 190$ for $d = 1, 2, 3, 4, 5$ respectively—reproducing the published small-$d$ bounds for $d = 1$ (Kuhlmann, 1999; Doliwa et al., 2014) and $d = 2, 3, 4$ ($6, 23, 72$ from Chen, Cheng, and Tang, NeurIPS 2016, Lemma 4: $2^{d+1}(d-2)+d+4$), and tightening Chen et al.'s $d = 5$ bound from $201$ to **$190$**.
4. **Explicit Finite-Constant Bounds in Sparse and Sub-Exponential $(x, y)$-Classes (Theorems 4A & 4B):**
   - **Theorem 4A (Telescoping Full-Step Explicit Bounds):** Full steps ($m_i = k_i$) telescope in total cost to $x - 1$ independently of the number of steps, yielding explicit zero-constant finite inequalities $f(x, 2x - 1) \le x - 1$ for all $x \ge 1$, $f(3^r, 2 \cdot 3^{r(r-1)/2} - 1) \le 3^r - 1$ for all $r \ge 1$, and $f(x, y) \le x - 1$ for all $y \le 2^{(\frac{1}{2} - o(1))\log_2^2 x}$. (Asymptotically, Hu et al., COLT 2017, Section 4 already implies $f(x, y) = O((\log y)^2) = O(\log^4 x) = o(x)$ at this quasipolynomial threshold.)
   - **Theorem 4B (Explicit Sub-Exponential Inequality):** For all integers $x \ge 16$ and $1 \le y \le 2^{x/16} - 1$,
     $$f(x, y) \;\le\; \frac{3\, x \log_2(y + 1)}{\log_2\!\big(x / \log_2(y + 1)\big)} + \frac{3}{2}\, x,$$
     giving an explicit small-constant upper bound directly from multi-step shifting (while Hu et al., COLT 2017, Section 4's asymptotic $O((\log y)^2)$ remains smaller whenever $\log_2 y = o(x)$).

---

## 2. The Downward-Shifting Fiber Projection Lemma

For $v \in \{0, 1\}^k$, let $\mathrm{supp}(v) := \{i \in [k] : v_i = 1\}$, and let $e_i \in \{0, 1\}^k$ denote the $i$-th standard basis vector. For a coordinate $i \in [k]$ and a subset $N \subseteq \{0, 1\}^k$, define the standard *downward shift operator* $S_i(N)$ by replacing every $v \in N$ satisfying $v_i = 1$ and $v \oplus e_i \notin N$ with $v \oplus e_i$, while leaving all other elements of $N$ unchanged:
$$S_i(N) := \{v \in N : v_i = 0 \text{ or } v \oplus e_i \in N\} \;\cup\; \{v \oplus e_i : v \in N,\; v_i = 1,\; v \oplus e_i \notin N\}.$$

### Lemma 1 (Downward-Shifting Fiber Projection Lemma)

*Let $k \ge 1$ and let $N \subseteq \{0, 1\}^k$ be a set containing $0^k$ with $\mathrm{TD}(0^k; N) \ge t$. Then for every integer $0 \le m \le k$,*
$$\frac{1}{\binom{k}{m}} \sum_{\substack{W \subseteq [k] \\ |W| = m}} |N|_W| \;\ge\; 1 + \frac{m t}{k}.$$
*Moreover, for every $1 \le k$ and $0 \le t \le k$, the set $N_{k, t} := \{0^k, e_1, \dots, e_t\}$ satisfies $\mathrm{TD}(0^k; N_{k, t}) = t$ and achieves exact equality for every $0 \le m \le k$.*

#### Proof

Fix any coordinate $i \in [k]$. We verify four elementary invariants of $S_i$ on any set $N \subseteq \{0, 1\}^k$ containing $0^k$:

1. **Preservation of $0^k$ and cardinality:** Since $0^k \in N$ has $i$-th bit equal to $0$, $0^k$ is never moved, and no element $v \in N$ with $v_i = 1$ can shift onto $0^k$ (because if $v \oplus e_i = 0^k$, then $v \oplus e_i \in N$ already). The map $v \mapsto v'$ defining $S_i$ is injective on $N$, so $|S_i(N)| = |N|$.
2. **Strict weight decrease on change:** Whenever $S_i(N) \neq N$, the total Hamming weight $\sum_{v \in N} |v|_1$ decreases strictly by at least $1$.
3. **Monotonicity of $\mathrm{TD}(0^k; \cdot)$:** A subset $U \subseteq [k]$ is a teaching set for $0^k$ in $N$ if and only if $U$ hits $\mathrm{supp}(v)$ for every $v \in N \setminus \{0^k\}$. For every $v \in N \setminus \{0^k\}$, its image $v' \in S_i(N)$ is nonzero (by Invariant 1) and satisfies $\mathrm{supp}(v') \subseteq \mathrm{supp}(v)$. Therefore every hitting set $U$ of $\{\mathrm{supp}(v') : v' \in S_i(N) \setminus \{0^k\}\}$ also hits $\{\mathrm{supp}(v) : v \in N \setminus \{0^k\}\}$. Hence
   $$\mathrm{TD}(0^k; S_i(N)) \;\ge\; \mathrm{TD}(0^k; N).$$
4. **Non-increase of every coordinate projection:** Fix any $W \subseteq [k]$.
   - If $i \notin W$, then $(v \oplus e_i)|_W = v|_W$ for every $v$, so $S_i(N)|_W = N|_W$.
   - If $i \in W$, partition $N|_W$ according to the restriction $u \in \{0, 1\}^{W \setminus \{i\}}$. For each $u$, let $(u, 0)$ and $(u, 1)$ denote the two extensions to $W$. If both $(u, 0), (u, 1) \in N|_W$, then $S_i(N)|_W$ has at most $2$ extensions of $u$. If only $(u, 0) \in N|_W$, no $v \in N$ projects to $(u, 1)$, so $S_i(N)|_W$ can only contain $(u, 0)$ (count $\le 1$). If only $(u, 1) \in N|_W$, then for every $v \in N$ with $v|_W = (u, 1)$ we must have $v \oplus e_i \notin N$ (otherwise $(v \oplus e_i)|_W = (u, 0) \in N|_W$, a contradiction); hence *every* such $v$ shifts to $v \oplus e_i$, so $S_i(N)|_W$ contains only $(u, 0)$ (count $= 1$). If neither extension lies in $N|_W$, neither lies in $S_i(N)|_W$. Summing over all $u$ yields $|S_i(N)|_W| \le |N|_W|$.

By Invariant 2, repeatedly applying $S_1, \dots, S_k$ terminates in finitely many steps at a fixed point $\widetilde{N} \subseteq \{0, 1\}^k$ that is *downward closed* ($v \in \widetilde{N}$ and $\mathrm{supp}(w) \subseteq \mathrm{supp}(v)$ imply $w \in \widetilde{N}$), contains $0^k$, and satisfies both $\mathrm{TD}(0^k; \widetilde{N}) \ge t$ and $|\widetilde{N}|_W| \le |N|_W|$ for every $W \subseteq [k]$.

Let $S := \{j \in [k] : e_j \in \widetilde{N}\}$. Since $\widetilde{N}$ is downward closed, every $v \in \widetilde{N} \setminus \{0^k\}$ satisfies $\mathrm{supp}(v) \subseteq S$, so $S$ is a teaching set for $0^k$ in $\widetilde{N}$ (and indeed the unique minimal one). Hence $|S| = \mathrm{TD}(0^k; \widetilde{N}) \ge t$.

Because $\{0^k\} \cup \{e_j : j \in S\} \subseteq \widetilde{N}$, for every $W \subseteq [k]$ the projection $\widetilde{N}|_W$ contains $0^W$ together with the $|W \cap S|$ distinct weight-$1$ vectors $e_j|_W$ ($j \in W \cap S$). Thus
$$|N|_W| \;\ge\; |\widetilde{N}|_W| \;\ge\; 1 + |W \cap S|.$$
Averaging over all $\binom{k}{m}$ subsets $W \subseteq [k]$ of size $m$ gives
$$\frac{1}{\binom{k}{m}} \sum_{\substack{W \subseteq [k] \\ |W| = m}} |N|_W| \;\ge\; 1 + \frac{1}{\binom{k}{m}} \sum_{j \in S} \binom{k - 1}{m - 1} \;=\; 1 + \frac{m |S|}{k} \;\ge\; 1 + \frac{m t}{k}.$$
(For $m = 0$, both sides equal $1$.) Finally, for $N_{k, t} = \{0^k, e_1, \dots, e_t\}$, a teaching set for $0^k$ must contain $\{1, \dots, t\}$ so $\mathrm{TD}(0^k; N_{k, t}) = t$, and $|N_{k, t}|_W| = 1 + |W \cap [t]|$ for every $W$, making every inequality above an equality. $\blacksquare$

---

## 3. The Multi-Step Shifting Recurrence

### Theorem 2 (Multi-Step Shifting Recurrence)

*Let $x, y, z, m, k$ be positive integers satisfying $1 \le m \le k$ and $k \ge x$. If*
$$(y + 1)\!\left(1 + m \frac{k - x + 1}{k}\right) \;>\; z,$$
*then*
$$f(x + m, z) \;\le\; f(x, y) + k.$$

#### Proof

Let $\mathcal{C} \subseteq \{0, 1\}^n$ be any finite nonempty $(x + m, z)$-class. We must show $\mathrm{TD}_{\min}(\mathcal{C}) \le f(x, y) + k$. If $n < k$, then trivially $\mathrm{TD}_{\min}(\mathcal{C}) \le n < k \le f(x, y) + k$, so assume $n \ge k$.

For any $Y \subseteq [n]$ and $b \in \{0, 1\}^Y$, define $\mathcal{C}^{Y, b} := \{c \in \mathcal{C} : c|_Y = b\}$. Choose $(Y^\star, b^\star)$ with $|Y^\star| = k$ such that $\mathcal{C}^{Y^\star, b^\star} \neq \emptyset$ has minimum cardinality among all nonempty slices $\mathcal{C}^{Y, b}$ with $|Y| = k$. By flipping coordinates in $Y^\star$ where $b^\star$ is $1$ (which leaves all projection sizes and teaching dimensions invariant), assume without loss of generality that $b^\star = 0^k$.

If $\mathcal{C}^{Y^\star, 0^k}$ is an $(x, y)$-class, then by definition of $f(x, y)$ there exists $c \in \mathcal{C}^{Y^\star, 0^k}$ and a teaching set $T \subseteq [n] \setminus Y^\star$ of size $|T| \le f(x, y)$ distinguishing $c$ from all other concepts in $\mathcal{C}^{Y^\star, 0^k}$. Then $T \cup Y^\star$ distinguishes $c$ from all other concepts in $\mathcal{C}$, yielding $\mathrm{TD}_{\min}(\mathcal{C}) \le |T \cup Y^\star| \le f(x, y) + k$.

Suppose for the sake of contradiction that $\mathcal{C}^{Y^\star, 0^k}$ is not an $(x, y)$-class. Then there exists $Z \subseteq [n]$ with $|Z| \le x$ such that $|\mathcal{C}^{Y^\star, 0^k}|_Z| \ge y + 1$. Replacing $Z$ with $Z \setminus Y^\star$ leaves $|\mathcal{C}^{Y^\star, 0^k}|_Z|$ unchanged (since all concepts in $\mathcal{C}^{Y^\star, 0^k}$ are identically $0$ on $Y^\star$) and does not increase $|Z|$; since $y + 1 \ge 2$, the resulting set is nonempty, so we may assume $Z \cap Y^\star = \emptyset$ and $1 \le |Z| \le x$.

Pick a subset $\mathcal{S} \subseteq \mathcal{C}^{Y^\star, 0^k}|_Z$ of cardinality $|\mathcal{S}| = y + 1$. For each $s \in \mathcal{S}$, define the fiber
$$N_s := \{c|_{Y^\star} : c \in \mathcal{C},\; c|_Z = s\} \;\subseteq\; \{0, 1\}^{Y^\star}.$$
Since $s \in \mathcal{C}^{Y^\star, 0^k}|_Z$, we have $0^k \in N_s$.

**Claim:** For every $s \in \mathcal{S}$, $\mathrm{TD}(0^k; N_s) \ge k - |Z| + 1 \ge k - x + 1$.

*Proof of Claim.* Suppose to the contrary that there exists $U \subseteq Y^\star$ with $|U| \le k - |Z|$ that distinguishes $0^k$ from every vector in $N_s \setminus \{0^k\}$. Since $|U| \le k - |Z| \le k = |Y^\star|$ (using $k \ge x \ge |Z|$), we may extend $U$ to a subset $U' \subseteq Y^\star$ with $U \subseteq U'$ and $|U'| = k - |Z|$. Set $Y' := U' \cup Z$ and $b' := 0^{U'} \circ s \in \{0, 1\}^{Y'}$. Because $Z \cap Y^\star = \emptyset$, we have $|Y'| = |U'| + |Z| = k$.
- *Nonemptiness:* Since $s \in \mathcal{C}^{Y^\star, 0^k}|_Z$, there is $c_0 \in \mathcal{C}$ with $c_0|_{Y^\star} = 0^k$ and $c_0|_Z = s$; since $U' \subseteq Y^\star$, $c_0 \in \mathcal{C}^{Y', b'}$.
- *Containment:* For any $c \in \mathcal{C}^{Y', b'}$, we have $c|_Z = s$ (so $c|_{Y^\star} \in N_s$) and $c|_U = 0^U$ (since $U \subseteq U'$). Because $U$ distinguishes $0^k$ from $N_s \setminus \{0^k\}$, this forces $c|_{Y^\star} = 0^k$, i.e., $c \in \mathcal{C}^{Y^\star, 0^k}$.
- *Strictness:* Since $|\mathcal{S}| = y + 1 \ge 2$, there exists $s' \in \mathcal{S} \setminus \{s\}$, witnessed by some $c_1 \in \mathcal{C}^{Y^\star, 0^k}$ with $c_1|_Z = s' \neq s$, so $c_1 \notin \mathcal{C}^{Y', b'}$.

Thus $0 < |\mathcal{C}^{Y', b'}| < |\mathcal{C}^{Y^\star, 0^k}|$ with $|Y'| = k$, contradicting the minimality of $(Y^\star, 0^k)$. This proves the Claim.

Now apply Lemma 1 with $t := k - x + 1 \ge 1$ to every fiber $N_s$ ($s \in \mathcal{S}$). For each $W \subseteq Y^\star$ of size $m$, since $Z \cap W = \emptyset$, the disjoint union $\{(s, u) : s \in \mathcal{S},\, u \in N_s|_W\}$ embeds injectively into $\mathcal{C}|_{Z \cup W}$, yielding $|\mathcal{C}|_{Z \cup W}| \ge \sum_{s \in \mathcal{S}} |N_s|_W|$. Averaging over all $\binom{k}{m}$ subsets $W \subseteq Y^\star$ of size $m$ gives
$$\frac{1}{\binom{k}{m}} \sum_{\substack{W \subseteq Y^\star \\ |W| = m}} |\mathcal{C}|_{Z \cup W}| \;\ge\; \sum_{s \in \mathcal{S}} \left( \frac{1}{\binom{k}{m}} \sum_{\substack{W \subseteq Y^\star \\ |W| = m}} |N_s|_W| \right) \;\ge\; (y + 1)\!\left(1 + m \frac{k - x + 1}{k}\right) \;>\; z.$$
Hence there exists a subset $W \subseteq Y^\star$ of size $m$ such that $|\mathcal{C}|_{Z \cup W}| > z$. Since $|Z \cup W| = |Z| + m \le x + m$, this contradicts the assumption that $\mathcal{C}$ is an $(x + m, z)$-class. $\blacksquare$

### Corollary 2.1 (Zero-Loss Multiplicative Schedule)

*Let $(m_t, \rho_t)_{t=0}^{T-1}$ be any finite sequence with $m_t \in \mathbb{Z}_{\ge 1}$ and $\rho_t \in (1, m_t + 1)$. Define inductively $x_0 := 1$, $R_0 := 2$, and for $t = 0, \dots, T - 1$:*
$$x_{t+1} := x_t + m_t, \qquad R_{t+1} := \rho_t R_t, \qquad k_t := \max\!\left(m_t, \; \left\lceil \frac{m_t (x_t - 1)}{m_t + 1 - \rho_t} \right\rceil\right).$$
*Then for every $t \in \{0, \dots, T\}$, setting $y_t := \lceil R_t \rceil - 1$, we have*
$$f(x_T, \lceil R_T \rceil - 1) \;\le\; \sum_{t=0}^{T-1} k_t, \qquad \text{where } R_T = 2 \prod_{t=0}^{T-1} \rho_t.$$

#### Proof

Base case $t = 0$: $x_0 = 1$, $y_0 = \lceil 2 \rceil - 1 = 1$, and $f(1, 1) = 0$. For the inductive step at $t \ge 0$, note $R_t \ge 2 \implies y_t \ge 1$, and $k_t \ge m_t$ by definition. Furthermore $k_t \ge x_t$: when $x_t = 1$ we have $k_t \ge m_t \ge 1 = x_t$; when $x_t \ge 2$, $\rho_t > 1$ implies $0 < m_t + 1 - \rho_t < m_t$, so $\frac{m_t(x_t - 1)}{m_t + 1 - \rho_t} > x_t - 1$ and its ceiling is at least $x_t$. Finally, $k_t \ge \frac{m_t(x_t - 1)}{m_t + 1 - \rho_t}$ rearranges to
$$1 + m_t \frac{k_t - x_t + 1}{k_t} \;=\; m_t + 1 - \frac{m_t(x_t - 1)}{k_t} \;\ge\; \rho_t.$$
Multiplying by $y_t + 1 = \lceil R_t \rceil \ge R_t$ gives
$$(y_t + 1)\!\left(1 + m_t \frac{k_t - x_t + 1}{k_t}\right) \;\ge\; \rho_t R_t \;=\; R_{t+1} \;>\; \lceil R_{t+1} \rceil - 1 \;=\; y_{t+1}.$$
Theorem 2 therefore yields $f(x_{t+1}, y_{t+1}) \le f(x_t, y_t) + k_t$. Summing over $t = 0, \dots, T - 1$ completes the proof. $\blacksquare$

We also record the elementary rational Sauer–Shelah bound (requiring no Stirling approximation):

### Lemma 2.2 (Exact Rational Sauer–Shelah Bound)

*For any integers $x \ge d \ge 1$ and any real $q \in (0, 1]$,*
$$\Phi_d(x) := \sum_{j=0}^{d} \binom{x}{j} \;\le\; q^{-d} (1 + q)^x.$$
*In particular, for any rational $U \ge 2$ (so $q := \frac{1}{U - 1} \in (0, 1]$) and any integer $x \ge d \ge 1$ written as $x = U d + \Delta$ ($\Delta \ge 0$),*
$$\Phi_d(x) \;\le\; \left(\frac{U}{U - 1}\right)^{\!\Delta} \left(\frac{U^U}{(U - 1)^{U - 1}}\right)^{\!d}.$$

#### Proof

Since $0 < q \le 1$, $q^{j - d} \ge 1$ for all $0 \le j \le d$, so $\sum_{j=0}^d \binom{x}{j} \le \sum_{j=0}^d \binom{x}{j} q^{j - d} \le q^{-d} \sum_{j=0}^x \binom{x}{j} q^j = q^{-d}(1 + q)^x$. Substituting $q = \frac{1}{U - 1} \in (0, 1]$ (valid since $U \ge 2$) gives $1 + q = \frac{U}{U - 1}$ and $q^{-1}(1 + q)^U = \frac{U^U}{(U - 1)^{U - 1}}$. $\blacksquare$

---

## 4. Universal Quadratic Upper Bounds on $\mathrm{RTD}(\mathcal{C})$

### Theorem 3A (Elementary 4-Zone Rational Bound for All $d \ge 1$)

*For every finite concept class $\mathcal{C} \subseteq \{0, 1\}^n$ with $\mathrm{VCD}(\mathcal{C}) = d \ge 1$,*
$$\mathrm{RTD}(\mathcal{C}) \;\le\; \frac{323}{12}\, d^2 - \frac{71}{12}\, d \;\approx\; 26.9167\, d^2 - 5.9167\, d.$$

#### Proof

Since $\mathrm{VCD}(\mathcal{C}') \le d$ for every $\mathcal{C}' \subseteq \mathcal{C}$, it suffices to prove $\mathrm{TD}_{\min}(\mathcal{C}) \le \frac{323}{12} d^2 - \frac{71}{12} d$ for every $(7d + 1, \Phi_d(7d + 1))$-class.

Apply Corollary 2.1 with $T = 4d$ steps partitioned into four zones of exactly $d$ steps each:
$$(m_1, \rho_1) = \!\left(1, \frac{9}{5}\right), \quad (m_2, \rho_2) = \!\left(1, \frac{5}{3}\right), \quad (m_3, \rho_3) = \!\left(2, \frac{9}{4}\right), \quad (m_4, \rho_4) = \!\left(3, \frac{34}{13}\right).$$
Let $u_0 = 0, u_1 = 1, u_2 = 2, u_3 = 4, u_4 = 7$, so at the $i$-th step ($0 \le i \le d - 1$) of zone $j \in \{1, 2, 3, 4\}$, we have $x_{j, i} = u_{j-1} d + 1 + i m_j$, ending at $x_{4d} = 7d + 1$.

**Step 1 (Sauer–Shelah domination):** The product of the four zone multipliers is
$$\rho_1 \rho_2 \rho_3 \rho_4 \;=\; \frac{9}{5} \cdot \frac{5}{3} \cdot \frac{9}{4} \cdot \frac{34}{13} \;=\; \frac{459}{26} \;>\; \frac{823{,}543}{46{,}656} \;=\; \frac{7^7}{6^6},$$
since $459 \times 46{,}656 = 21{,}415{,}104 > 21{,}412{,}118 = 26 \times 823{,}543$. By Lemma 2.2 with $U = 7$ and $\Delta = 1$,
$$\Phi_d(7d + 1) \;\le\; \frac{7}{6} \left(\frac{7^7}{6^6}\right)^{\!d}.$$
Meanwhile $R_{4d} = 2 (\rho_1 \rho_2 \rho_3 \rho_4)^d > 2 \left(\frac{7^7}{6^6}\right)^d$, so
$$R_{4d} - \Phi_d(7d + 1) \;>\; \left(2 - \frac{7}{6}\right)\!\left(\frac{7^7}{6^6}\right)^{\!d} \;\ge\; \frac{5}{6} \cdot \frac{823{,}543}{46{,}656} \;>\; 14 \;>\; 1.$$
Therefore $\lceil R_{4d} \rceil - 1 \ge R_{4d} - 1 > \Phi_d(7d + 1)$ for every integer $d \ge 1$.

**Step 2 (Closed-form cost summation):** Set $D_j := m_j + 1 - \rho_j$, so
$$D_1 = \frac{1}{5}, \qquad D_2 = \frac{1}{3}, \qquad D_3 = \frac{3}{4}, \qquad D_4 = \frac{18}{13}.$$
For the very first step ($j = 1, i = 0$), $x_{1,0} - 1 = 0$ and $k_{1,0} = \max(1, 0) = 1 = 0 + 1$. For every other step $(j, i) \neq (1, 0)$:
- if $j = 1, i \ge 1$: $\frac{m_1 (x_{1,i} - 1)}{D_1} = 5 i \ge 5 > 1 = m_1$;
- if $j \ge 2$: we verify $\frac{m_j (x_{j,i} - 1)}{D_j} \ge m_j$, equivalently $x_{j,i} - 1 \ge D_j$. Indeed, for $j = 2$, $x_{2,0} - 1 = d \ge 1 > \frac{1}{3} = D_2$; for $j = 3$, $x_{3,0} - 1 = 2d \ge 2 > \frac{3}{4} = D_3$; and for $j = 4$, $x_{4,0} - 1 = 4d \ge 4 > \frac{18}{13} = D_4$.

Thus for every one of the $4d$ steps, $k_{j, i} \le \frac{m_j(x_{j,i} - 1)}{D_j} + 1$. Summing over $i = 0, \dots, d - 1$ inside zone $j$,
$$\sum_{i=0}^{d-1} (x_{j,i} - 1) \;=\; u_{j-1} d^2 + m_j \frac{d(d - 1)}{2} \;=\; \frac{u_j^2 - u_{j-1}^2}{2 m_j}\, d^2 - \frac{m_j}{2}\, d.$$
Multiplying by $m_j / D_j$, adding $d$ for the $+1$ per step, and summing over $j = 1, 2, 3, 4$:
$$\sum_{j=1}^{4} \sum_{i=0}^{d-1} k_{j, i} \;\le\; \left(\sum_{j=1}^4 \frac{u_j^2 - u_{j-1}^2}{2 D_j}\right) d^2 + \left(4 - \sum_{j=1}^4 \frac{m_j^2}{2 D_j}\right) d.$$
Evaluating the exact rational sums gives
$$\sum_{j=1}^4 \frac{u_j^2 - u_{j-1}^2}{2 D_j} \;=\; \frac{1/2}{1/5} + \frac{3/2}{1/3} + \frac{6}{3/4} + \frac{33/2}{18/13} \;=\; \frac{5}{2} + \frac{9}{2} + 8 + \frac{143}{12} \;=\; \frac{323}{12},$$
$$4 - \sum_{j=1}^4 \frac{m_j^2}{2 D_j} \;=\; 4 - \left(\frac{5}{2} + \frac{3}{2} + \frac{8}{3} + \frac{13}{4}\right) \;=\; -\frac{71}{12}.$$
By Corollary 2.1, $\mathrm{TD}_{\min}(\mathcal{C}) \le f(7d + 1, \Phi_d(7d + 1)) \le \frac{323}{12} d^2 - \frac{71}{12} d$ for every $d \ge 1$. $\blacksquare$

---

### Theorem 3B (Refined 8-Zone Rational Bound Achieving $25.7407\, d^2$)

*For every finite concept class $\mathcal{C} \subseteq \{0, 1\}^n$ with $\mathrm{VCD}(\mathcal{C}) = d \ge 1$,*
$$\mathrm{RTD}(\mathcal{C}) \;\le\; C_8\, d^2 + B_8\, d + A_8,$$
*where*
$$C_8 = \frac{200{,}619{,}734{,}275}{7{,}793{,}885{,}424} \approx 25.740657, \quad B_8 = \frac{97{,}030{,}689{,}669}{1{,}298{,}980{,}904} \approx 74.697549, \quad A_8 = \frac{656{,}900{,}823{,}986}{11{,}203{,}710{,}297} \approx 58.632436.$$
*In particular, combining Theorems 3A and 3B gives $\mathrm{RTD}(\mathcal{C}) \le \min\!\big(\frac{323}{12} d^2 - \frac{71}{12} d,\; C_8 d^2 + B_8 d + A_8\big)$ for all $d \ge 1$, with the 8-zone bound strictly dominating the 4-zone bound for all $d \ge 70$.*

#### Proof

Set $U := \frac{15}{2}$ and $Q := 8$, and define 8 zones with parameters $(m_j, a_j, \rho_j)$ ($j = 1, \dots, 8$) given by:

| Zone $j$ | $m_j$ | $a_j$ | $8 a_j$ | $\rho_j$ | $D_j = m_j + 1 - \rho_j$ | $\delta_j^{\max}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | $1/4$ | 2 | $19/10$ | $1/10$ | $3/4$ |
| 2 | 1 | $1/2$ | 4 | $181/100$ | $19/100$ | $1/2$ |
| 3 | 1 | $3/4$ | 6 | $87/50$ | $13/50$ | $3/4$ |
| 4 | 2 | $1/2$ | 4 | $12/5$ | $3/5$ | $1/2$ |
| 5 | 2 | $3/8$ | 3 | $231/100$ | $69/100$ | $7/8$ |
| 6 | 3 | $1/2$ | 4 | $289/100$ | $111/100$ | $1/2$ |
| 7 | 4 | $3/8$ | 3 | $337/100$ | $163/100$ | $7/8$ |
| 8 | 5 | $1/4$ | 2 | $191/50$ | $109/50$ | $3/4$ |

Observe that $\sum_{j=1}^8 m_j a_j = \frac{15}{2} = U$. For any $d \ge 1$, execute $T_j := \lceil a_j d \rceil = a_j d + \delta_j$ steps in zone $j$, where $0 \le \delta_j \le \delta_j^{\max} := \frac{\mathrm{den}(a_j) - 1}{\mathrm{den}(a_j)} < 1$. The final coordinate count is $x_T = 1 + U d + \sum_{j=1}^8 m_j \delta_j$.

**Step 1 (Sauer–Shelah domination with ceiling robustness):** By exact integer arithmetic (verified in `verify.py`),
$$\prod_{j=1}^8 \rho_j^{8 a_j} \;>\; \frac{(15/2)^{60}}{(13/2)^{52}} \;=\; \left(\frac{U^U}{(U - 1)^{U - 1}}\right)^{\!8},$$
so $\prod_{j=1}^8 \rho_j^{a_j} > \frac{U^U}{(U - 1)^{U - 1}}$. Moreover, for every zone $j \in \{1, \dots, 8\}$, $\rho_j \ge (15/13)^{m_j} = \left(\frac{U}{U - 1}\right)^{m_j}$ (verified in `verify.py`). Thus each fractional excess $\delta_j \ge 0$ multiplies $R_T$ by $\rho_j^{\delta_j} \ge \left(\frac{U}{U - 1}\right)^{m_j \delta_j}$, matching or exceeding the corresponding factor in Lemma 2.2! Applying Lemma 2.2 with $U = 15/2$ and $\Delta = 1 + \sum_{j=1}^8 m_j \delta_j$ yields
$$\Phi_d(x_T) \;\le\; \frac{15}{13} \left(\frac{U^U}{(U - 1)^{U - 1}}\right)^{\!d} \prod_{j=1}^8 \left(\frac{15}{13}\right)^{m_j \delta_j},$$
whereas $R_T = 2 \left(\prod_{j=1}^8 \rho_j^{a_j}\right)^d \prod_{j=1}^8 \rho_j^{\delta_j}$. Since $\left(2 - \frac{15}{13}\right)^8 \frac{(15/2)^{60}}{(13/2)^{52}} > 1$ (verified in `verify.py`), we have $R_T - \Phi_d(x_T) > 1$, hence $\lceil R_T \rceil - 1 \ge \Phi_d(x_T)$ for every $d \ge 1$.

**Step 2 (Exact closed-form summation):** For Zone 1 ($m_1 = 1$, $D_1 = \frac{1}{10}$), the initial step $i = 0$ has $x_{1,0} - 1 = 0$ and $k_{1,0} = \max(1, 0) = 1 = \frac{m_1(x_{1,0} - 1)}{D_1} + 1$, while every subsequent step $i \ge 1$ in Zone 1 has $\frac{m_1(x_{1,i} - 1)}{D_1} = 10 i \ge 10 > 1 = m_1$. Moreover, even at $d = 1$, every zone executes at least $1$ step, so at the start of every zone $j \ge 2$ we have $x_{\mathrm{start}, j} - 1 \ge \sum_{r < j} m_r \ge D_j$ (verified explicitly for all $j = 2, \dots, 8$ in `verify.py`), ensuring $\frac{m_j(x - 1)}{D_j} \ge m_j$ throughout zones $2, \dots, 8$. Thus $k_{j, i} \le \frac{m_j(x_{j, i} - 1)}{D_j} + 1$ holds for every single step. Writing $u_0 = 0$, $u_j = \sum_{r=1}^j m_r a_r$, $E_{j-1} = \sum_{r=1}^{j-1} m_r \delta_r \le E_{j-1}^{\max} := \sum_{r=1}^{j-1} m_r \delta_r^{\max}$, we have in zone $j$:
$$\begin{aligned}
\sum_{i=0}^{T_j - 1} (x_{j, i} - 1)
&= T_j (u_{j-1} d + E_{j-1}) + \frac{m_j}{2} T_j (T_j - 1) \\
&= \frac{u_j^2 - u_{j-1}^2}{2 m_j}\, d^2 + \left(u_j \delta_j + a_j E_{j-1} - \frac{m_j a_j}{2}\right) d + \delta_j E_{j-1} + \frac{m_j}{2} \delta_j(\delta_j - 1) \\
&\le \frac{u_j^2 - u_{j-1}^2}{2 m_j}\, d^2 + \left(u_j \delta_j^{\max} + a_j E_{j-1}^{\max} - \frac{m_j a_j}{2}\right) d + \delta_j^{\max} E_{j-1}^{\max},
\end{aligned}$$
where we used $\delta_j(\delta_j - 1) \le 0$ for $\delta_j \in [0, 1)$. Multiplying by $m_j / D_j$, adding $T_j \le a_j d + \delta_j^{\max}$ for the $+1$ per step, and summing over $j = 1, \dots, 8$ gives the exact rational coefficients $(C_8, B_8, A_8)$ stated above (each computed and checked in `verify.py`). $\blacksquare$

---

### Proposition 3C (Explicit Small-$d$ Certificates from $f(1, 1) = 0$)

*Applying the $m = 1$ case of Theorem 2 (equivalently, direct discrete evaluation of Hu–Wu–Li–Wang's Lemma 7 on exact Sauer–Shelah sums) directly from $f(1, 1) = 0$ yields the following self-contained upper bounds for $d = 1, 2, 3, 4, 5$:*

| $d = \mathrm{VCD}(\mathcal{C})$ | Step sequence $(x, y) \xrightarrow{m, k} (x+m, z)$ | Final $\Phi_d(x)$ | Certificate Bound | Prior Known (Chen et al. 2016 Lemma 4: $2^{d+1}(d-2)+d+4$) / Hu et al. Quadratic Formula |
| :---: | :--- | :---: | :---: | :--- |
| 1 | $(1,1) \xrightarrow{1,1} (2,3)$ | 3 | **1** (exact) | $1$ (Kuhlmann, 1999; Doliwa et al., 2014) / formula: $35$ |
| 2 | $\dots \xrightarrow{1,5} (3,7)$ | 7 | **6** | $6$ (Chen, Cheng, and Tang, 2016, Lemma 4) / formula: $150$ |
| 3 | $\dots \xrightarrow{1,17} (4,15)$ | 15 | **23** | $23$ (Chen, Cheng, and Tang, 2016, Lemma 4) / formula: $343$ |
| 4 | $\dots \xrightarrow{1,49} (5,31)$ | 31 | **72** | $72$ (Chen, Cheng, and Tang, 2016, Lemma 4) / formula: $615$ |
| 5 | $\dots \xrightarrow{1,65} (6,62) \xrightarrow{1,53} (7,120)$ | 120 | **190** | $201$ (Chen, Cheng, and Tang, 2016, Lemma 4) / formula: $966$ |

Every transition satisfies $(y + 1)(1 + m(k - x + 1)/k) > z$ in exact rational arithmetic (verified in `verify.py`). Note that all steps in this small-$d$ table use $m = 1$, reproducing the published small-$d$ bounds of Kuhlmann (1999) ($d=1$) and Chen, Cheng, and Tang (NeurIPS 2016, Lemma 4: $d = 2, 3, 4 \implies 6, 23, 72$) and tightening Chen et al.'s $d = 5$ bound from $201$ to $190$ via direct discrete evaluation of Hu et al.'s Lemma 7, before multi-step ($m \ge 2$) transitions dominate at larger $d$ (Theorems 3A–3B).

---

## 5. Explicit Finite-Constant Bounds for Sparse and Sub-Exponential $(x, y)$-Classes

Hu et al. (COLT 2017, Section 4) observed that $\mathrm{RTD}(\mathcal{C}) = O(\mathrm{VCD}(\mathcal{C}))$ is equivalent to $f(x, y) = O(\log y)$ for all $y < 2^x$, and already proved the asymptotic bound $f(x, y) = O((\log y)^2)$ for all $y < 2^x$. Below we record two clean, explicit-constant finite inequalities obtained directly from our multi-step shifting recurrence (without hidden asymptotic constants; note that Hu et al.'s $O((\log y)^2)$ bound remains asymptotically smaller whenever $\log_2 y = o(x)$).

### Theorem 4A (Telescoping Full-Step Quasipolynomial Bound)

1. *For every integer sequence $1 = x_0 < x_1 < \dots < x_r = x$ satisfying $x_i \ge 2 x_{i-1}$ for all $1 \le i \le r$,*
   $$f\!\left(x, \; 2 \prod_{i=1}^{r} (x_i - 2 x_{i-1} + 2) - 1\right) \;\le\; x - 1.$$
2. *In particular:*
   - *$f(x, 2x - 1) \le x - 1$ for every $x \ge 1$;*
   - *$f\!\left(3^r, \; 2 \cdot 3^{r(r-1)/2} - 1\right) \le 3^r - 1$ for every integer $r \ge 1$;*
   - *for every integer $x \ge 2$, taking $r \ge 1$ maximal with $2 \cdot 3^{r-1} \le x$, we have $f\!\left(x, \; 4 \cdot 3^{(r-1)(r-2)/2} - 1\right) \le x - 1$;*
   - *moreover, taking $x_i = \lceil c x_{i-1} \rceil$ with $c \to 2^+$ yields $f(x, y) \le x - 1$ for all $y \le 2^{(\frac{1}{2} - o(1))\log_2^2 x}$.*

#### Proof

Set $y_0 := 1$ (so $f(x_0, y_0) = f(1, 1) = 0$) and inductively define $y_i := (y_{i-1} + 1)(x_i - 2 x_{i-1} + 2) - 1$ for $i = 1, \dots, r$. At step $i$, choose $m_i = k_i := x_i - x_{i-1}$. Since $x_i \ge 2 x_{i-1}$, we have $k_i \ge x_{i-1}$ and $1 \le m_i = k_i$. Evaluating the left-hand side of Theorem 2 gives
$$(y_{i-1} + 1)\!\left(1 + m_i \frac{k_i - x_{i-1} + 1}{k_i}\right) \;=\; (y_{i-1} + 1)(k_i - x_{i-1} + 2) \;=\; (y_{i-1} + 1)(x_i - 2 x_{i-1} + 2) \;=\; y_i + 1 \;>\; y_i.$$
Thus Theorem 2 yields $f(x_i, y_i) \le f(x_{i-1}, y_{i-1}) + (x_i - x_{i-1})$. Summing over $i = 1, \dots, r$ telescopes to
$$f(x, y_r) \;\le\; f(1, 1) + \sum_{i=1}^r (x_i - x_{i-1}) \;=\; x - 1,$$
with $y_r = 2 \prod_{i=1}^r (x_i - 2 x_{i-1} + 2) - 1$.

The specializations follow immediately:
- $r = 1$, $(x_0, x_1) = (1, x)$ (for $x \ge 2$; and $f(1, 1) = 0$ for $x = 1$) gives $y_1 = 2(x - 2 + 2) - 1 = 2x - 1$.
- $x_i = 3^i$ ($0 \le i \le r$) gives $x_i - 2 x_{i-1} + 2 = 3^{i-1} + 2 > 3^{i-1}$, so $y_r + 1 = 2 \prod_{i=1}^r (3^{i-1} + 2) > 2 \cdot 3^{r(r-1)/2}$.
- For general $x \ge 2$ with $2 \cdot 3^{r-1} \le x < 2 \cdot 3^r$, setting $x_i = 3^i$ ($0 \le i \le r - 1$) and $x_r = x$ satisfies $x_r \ge 2 x_{r-1}$ and $x_r - 2 x_{r-1} + 2 \ge 2$, yielding $y_r + 1 \ge 2 \cdot 2 \cdot \prod_{i=1}^{r-1} 3^{i-1} = 4 \cdot 3^{(r-1)(r-2)/2}$.
- Finally, for any $x \ge 2$, fixing any $\varepsilon \in (0, 1)$, define the untruncated sequence $\tilde{x}_0 = 1$, $\tilde{x}_i = \lceil (2 + \varepsilon) \tilde{x}_{i-1} \rceil$ for all $i \ge 1$, let $r \ge 1$ be maximal such that $2 \tilde{x}_{r-1} \le x$, and set $x_i := \tilde{x}_i$ for $0 \le i \le r - 1$ and $x_r := x$. Then $x_i - 2 x_{i-1} + 2 \ge \varepsilon x_{i-1} \ge \varepsilon (2 + \varepsilon)^{i-1}$ for $1 \le i \le r - 1$ and $x_r - 2 x_{r-1} + 2 \ge 2$. Moreover, $\tilde{x}_i \le (2 + \varepsilon) \tilde{x}_{i-1} + 1$ inductively implies $\tilde{x}_i \le (2 + \varepsilon)^i \big(1 + \sum_{j=1}^i (2 + \varepsilon)^{-j}\big) < 2(2 + \varepsilon)^i$, so maximality of $r$ yields $x < 2 \tilde{x}_r < 4(2 + \varepsilon)^r$, i.e., $r > \frac{\log_2(x / 4)}{\log_2(2 + \varepsilon)}$. Hence
  $$\log_2(y_r + 1) \;\ge\; \frac{(r - 1)(r - 2)}{2} \log_2(2 + \varepsilon) - O_{\varepsilon}(r) \;=\; \frac{\log_2^2 x}{2 \log_2(2 + \varepsilon)} - O_{\varepsilon}(\log x).$$
  Letting $\varepsilon \to 0^+$ establishes $f(x, y) \le x - 1$ for all $y \le 2^{(\frac{1}{2} - o(1))\log_2^2 x}$. $\blacksquare$

---

### Theorem 4B (Sub-Exponential $(x, y)$-Class Bound)

*For all integers $x \ge 16$ and $1 \le y \le 2^{x/16} - 1$, letting $L := \log_2(y + 1) \in [1, x/16]$, we have*
$$f(x, y) \;\le\; \frac{3\, x L}{\log_2(x / L)} + \frac{3}{2}\, x \;=\; \frac{3\, x \log_2(y + 1)}{\log_2\!\big(x / \log_2(y + 1)\big)} + \frac{3}{2}\, x.$$

#### Proof

Set $\alpha := x / L \ge 16$, and define
$$T := \left\lceil \frac{3 L}{\log_2 \alpha} \right\rceil \ge 1, \qquad m := \left\lfloor \frac{x}{T + 1} \right\rfloor, \qquad \rho := 2^{L / T}.$$
Since $T \ge \frac{3 L}{\log_2 \alpha}$, we have $\rho \le \alpha^{1/3}$. On the other hand, since $L \ge 1$ and $\log_2 \alpha \ge 4$,
$$T + 1 \;<\; \frac{3 L}{\log_2 \alpha} + 2 \;\le\; L \left(\frac{3}{4} + 2\right) \;=\; \frac{11}{4}\, L,$$
and therefore
$$m + 1 \;>\; \frac{x}{T + 1} \;>\; \frac{4}{11}\, \alpha.$$
Because $\alpha \ge 16$, we have $8 \alpha^2 \ge 8 \cdot 256 = 2048 > 1331 = 11^3$, so $\left(\frac{2}{11}\right)^3 \alpha^2 > 1$, i.e., $\frac{4}{11} \alpha > 2 \alpha^{1/3}$. Consequently,
$$m + 1 \;>\; 2 \alpha^{1/3} \;\ge\; 2 \rho.$$
This yields two immediate inequalities:
1. $m > 2 \cdot 16^{1/3} - 1 > 4$, hence $m \ge 5$;
2. $m + 1 - \rho > \frac{m + 1}{2} > \frac{m}{2}$.

Now construct a $(T + 1)$-step schedule using Theorem 4A followed by $T$ applications of Theorem 2 (using the exact zero-loss inductive step of Corollary 2.1 starting from $(x_0, R_0) = (m, 2m)$):
- **Step 0 (initial full step):** Apply Theorem 4A to reach $(x_0, y_0) = (m, 2m - 1)$ from $(1, 1)$ at cost $m - 1$ (so $R_0 := 2m$ and $y_0 = \lceil R_0 \rceil - 1$).
- **Steps $t = 0, \dots, T - 1$:** Apply $T$ steps of size $m$ with multiplier $\rho = 2^{L / T} \in (1, (m+1)/2)$, moving $x_t = (t + 1) m$ to $x_{t+1} = (t + 2) m$ and $R_{t+1} = \rho R_t$ with $y_t = \lceil R_t \rceil - 1$. At step $t$,
  $$\frac{m(x_t - 1)}{m + 1 - \rho} \;<\; \frac{m(x_t - 1)}{m / 2} \;=\; 2(x_t - 1),$$
  so $k_t := \max\!\left(m, \left\lceil \frac{m(x_t - 1)}{m + 1 - \rho} \right\rceil\right) \le 2 x_t - 2$ (noting $2(x_t - 1) \ge 2(m - 1) > m$ as $m \ge 5$). Since $\rho \in (1, m + 1)$, we have $k_t \ge x_t \ge m$ and $(y_t + 1)\big(1 + m \frac{k_t - x_t + 1}{k_t}\big) \ge R_t \rho = R_{t+1} > \lceil R_{t+1} \rceil - 1 = y_{t+1}$, so Theorem 2 gives $f(x_{t+1}, y_{t+1}) \le f(x_t, y_t) + k_t$ at every step.

After $T$ steps, we reach $x_T = (T + 1) m = (T + 1) \lfloor x / (T + 1) \rfloor \le x$ and $R_T = 2 m \rho^T = 2 m \cdot 2^L = 2 m (y + 1) > y + 1$, hence $\lceil R_T \rceil - 1 > y$. By monotonicity of $f(x, y)$ in $x$ and $y$,
$$f(x, y) \;\le\; f(x_T, \lceil R_T \rceil - 1) \;\le\; (m - 1) + \sum_{t=0}^{T-1} (2(t + 1) m - 2) \;=\; m T (T + 1) + m - 2T - 1.$$
Using $m(T + 1) \le x$, $m \le x / 2$ (as $T \ge 1$), and $T < \frac{3 L}{\log_2 \alpha} + 1$, we conclude
$$f(x, y) \;<\; x T + \frac{x}{2} \;<\; \frac{3\, x L}{\log_2(x / L)} + \frac{3}{2}\, x. \qquad \blacksquare$$

---

## 6. Continuous Variational Heuristic and Numerical Benchmark

To contextualize how close the exact 8-zone rational schedule (Theorem 3B) is to the best asymptotic constant obtainable from Corollary 2.1 as $d \to \infty$, consider the heuristic continuous scaling limit of Corollary 2.1.

Parameterize $x = u \cdot d$ and $\log_2 R(u d) = g(u) \cdot d$ with local log-growth rate $s(u) := g'(u) \in (0, 1)$. Over an infinitesimal interval $[u, u + du]$ using step size $m \in \mathbb{Z}_{\ge 1}$ and per-$m$-step multiplier $\rho = 2^{m s(u)}$, the cost per unit increase in $x$ is $k / m \approx \frac{x}{m + 1 - 2^{m s(u)}}$. Optimizing over $m \ge 1$ defines the gain denominator
$$F(s) \;:=\; \max_{m \in \mathbb{Z}_{\ge 1}} \big(m + 1 - 2^{m s}\big) \qquad (s \in (0, 1)).$$
For $U \ge 2$ (so that $d \le U d / 2$ lies at or below the middle layer, where $\Phi_d(U d) = 2^{(U H_2(1/U) - o(1)) d}$; for $1 < U < 2$, $\Phi_d(U d)$ includes the middle layer and has base-2 exponent $U d + o(d)$), a continuous schedule matching the Sauer–Shelah exponent at $x = U d$ has formal objective
$$C^\star \;=\; \inf_{U \ge 2} \; \inf_{\substack{s : [0, U] \to (0, 1) \\ \int_0^U s(u)\,du = U H_2(1/U)}} \; \int_0^U \frac{u}{F(s(u))}\, du.$$

1. **Numerical benchmark comparison (informative only — not relied upon by Theorems 3A–3B):**
   - Single-step ($m = 1$) with constant $s$ and crude Sauer $(e U)^d$ (Hu et al., COLT 2017): $39.3752\, d^2$.
   - Single-step ($m = 1$) with constant $s$ and exact Sauer $2^{U H_2(1/U)}$: $32.6169\, d^2$.
   - Single-step ($m = 1$) with optimal variable $s(u)$ and exact Sauer: $29.2233\, d^2$.
   - **Multi-step shifting ($m \ge 1$) with optimal variable $s(u)$ and exact Sauer:** numerically $C^\star \approx \mathbf{25.5783\, d^2}$ (attained around $U \approx 7.37$ with five active regimes $m \in \{1, 2, 3, 4, 5\}$). Our fully explicit, zero-float 8-zone rational schedule (Theorem 3B) achieves $C_8 \approx \mathbf{25.7407\, d^2}$, within **0.64%** (`~0.635%`) of this numerical benchmark.

2. **Qualitative takeaway:**
   - Structurally, Lemma 1 proves that $1 + m t / k$ is *exact* on the extremal fibers $N_{k, t} = \{0^k, e_1, \dots, e_t\}$, and the swap argument in Theorem 2 inherently requires $k \ge x$ to replace $W$ with $Z$. Breaking the $O(d^2)$ barrier for Simon & Zilles (2015) therefore appears to require exploiting global structure *across* fibers $N_s$ (or avoiding fixed-size $k$-cube minimization altogether), rather than sharper single-fiber projection bounds.

---

## 7. Scope of Verification

We distinguish explicitly between results verified deterministically by exact computation in `verify.py` (using only Python `int` and `fractions.Fraction`, with zero floating-point assertions) and results proved analytically in this manuscript:

- **Deterministically verified in `verify.py` (exact `int` / `Fraction`, exit code `0`):**
  1. **Lemma 1 (Shifting Projection Lemma & Tightness) and Theorem 2 (Direct Finite-Class Slice Check):** Exhaustive verification of Lemma 1 over all $138$ subsets $N \subseteq \{0, 1\}^k$ containing $0^k$ for $k \in \{1, 2, 3\}$; verification on $25$ structured and adversarial families for $k \in \{4, 5, 6, 7\}$ (including $K_k$, $3$-uniform cliques, disjoint pairs, and the Fano plane); exact equality verification for $N_{k, t} = \{0^k, e_1, \dots, e_t\}$ across all $1 \le k \le 7$, $0 \le t \le k$, $0 \le m \le k$; and direct finite-class verification of Theorem 2's slice-projection implication on Warmuth's class and deterministic/seeded concept classes for $n \in \{4, 5, 6\}$.
  2. **Theorem 3A (4-Zone Universal Rational Bound):** Exact rational verification of $\rho_1 \rho_2 \rho_3 \rho_4 = \frac{459}{26} > \frac{7^7}{6^6}$, the domination margin $(2 - \frac{7}{6})\frac{7^7}{6^6} > 1$, the exact rational coefficients $C_4 = \frac{323}{12}$ and $B_4 = -\frac{71}{12}$, strict domination over Hu–Wu–Li–Wang's $\frac{393752}{10000} d^2 - \frac{36330}{10000} d$, and step-by-step exact verification of every transition and Sauer–Shelah binomial sum for $d = 1, \dots, 200$.
  3. **Theorem 3B (8-Zone Refined Rational Bound):** Exact 8th-power rational product verification $\prod_{j=1}^8 \rho_j^{8 a_j} > \frac{(15/2)^{60}}{(13/2)^{52}}$, exact ceiling-step dominance $\rho_j \ge (15/13)^{m_j}$ for all $j = 1, \dots, 8$, exact margin $(11/13)^8 \frac{(15/2)^{60}}{(13/2)^{52}} > 1$, exact closed-form rational coefficients $(C_8, B_8, A_8)$, exact crossover threshold $d = 70$ against Theorem 3A (together with monotonicity for all $d \ge 70$), and step-by-step exact verification for $d = 1, \dots, 200$.
  4. **Proposition 3C (Small-$d$ Certificates):** Exact rational verification of all transition inequalities and final Sauer–Shelah sums proving $\mathrm{RTD}(\mathcal{C}) \le 1, 6, 23, 72, 190$ for $d = 1, 2, 3, 4, 5$.
  5. **Theorem 4A (Quasipolynomial Full-Step Bound):** Exact integer verification of $f(x, 2x-1) \le x - 1$ for $x = 2, \dots, 500$, powers of $3$ for $r = 1, \dots, 12$, and the general $x$ sequence for $x = 2, \dots, 500$.
  6. **Theorem 4B (Sub-Exponential Bound):** Exact verification of the core algebraic inequality $8 \cdot 16^2 = 2048 > 1331$ and $82$ exact rational surrogate schedules across $x \in [16, 1024]$, $1 \le L \le x / 16$ (the exact displayed real-valued $T$-schedule inequality is established by the analytic proof).
  7. **Baseline sanity check:** Exact verification that Warmuth's $10$-concept class on $n = 5$ has $\mathrm{VCD} = 2$ and $\mathrm{TD}_{\min} = \mathrm{RTD} = 3$.

- **Proved analytically in this manuscript (universal quantifiers over all finite $n, d, x, y$):**
  1. Universal validity of Lemma 1 for all $k \ge 1$ and all $N \subseteq \{0, 1\}^k$ containing $0^k$, and of Theorem 2 & Corollary 2.1 for all positive integers $x, y, z, m, k$ and all finite concept classes $\mathcal{C} \subseteq \{0, 1\}^n$.
  2. Universal validity of Lemma 2.2, Theorem 3A, and Theorem 3B for all integers $d \ge 1$ (using the finite exact rational inequalities verified in `verify.py` as algebraic certificates).
  3. Universal validity of Theorem 4A for all $x \ge 1$ (and the asymptotic $2^{(\frac{1}{2}-o(1))\log_2^2 x}$ regime) and Theorem 4B for all $x \ge 16$ and $1 \le y \le 2^{x/16} - 1$.
  4. The numerical variational optimum $C^\star \approx 25.5783$ in Section 6 is an informative continuous benchmark (not relied upon by any theorem above; Theorems 3A and 3B are proved unconditionally using exact rationals).

---

## References

- X. Chen, Y. Cheng, and B. Tang. *On the Recursive Teaching Dimension of VC Classes.* Advances in Neural Information Processing Systems (NeurIPS), 2016.
- S. Compton, C. Pabbaraju, and N. Zhivotovskiy. *Lower bounds on greedy teaching set constructions.* COLT 2025, arXiv:2505.03223.
- T. Doliwa, G. Fan, H. U. Simon, and S. Zilles. *Recursive teaching dimension, VC-dimension and sample compression.* JMLR 15:3107–3131, 2014.
- L. Hu, R. Wu, T. Li, and L. Wang. *Quadratic Upper Bound for Recursive Teaching Dimension of Finite VC Classes.* COLT 2017 (PMLR 65), arXiv:1702.05677.
- C. Kuhlmann. *On teaching and learning intersection-closed concept classes.* EuroCOLT 1999, pp. 168–182.
- P. Manurangsi. *A Note on Hardness of Computing Recursive Teaching Dimension.* arXiv:2307.09792, 2023.
- S. Moran, A. Shpilka, A. Wigderson, and A. Yehudayoff. *Teaching and compressing for low VC-dimension.* FOCS 2015, arXiv:1502.06187.
- H. U. Simon. *RTD-Conjecture and Concept Classes Induced by Graphs.* arXiv:2502.09453, 2025.
- H. U. Simon and S. Zilles. *Open Problem: Recursive Teaching Dimension Versus VC Dimension.* COLT 2015, PMLR 40:1770–1772 (paper pp. 1–3).
- S. Zilles, S. Lange, R. Holte, and M. Zinkevich. *Models of cooperative teaching and learning.* JMLR 12:349–384, 2011.
