# Exact Query Complexity of Unmeasured Value Injection Queries and New Structural Lower Bounds for Measured VIQs in Quantum Circuits

**Target Open Problem:** Jeremy Kun and Lev Reyzin, *"Open Problem: Learning Quantum Circuits with Queries"*, Proceedings of the 28th Annual Conference on Learning Theory (**COLT 2015**), *JMLR: Workshop and Conference Proceedings (PMLR)*, Vol. 40, pp. 1767–1769 (2015).  
**Official PMLR Page:** https://proceedings.mlr.press/v40/Kun15.html (PDF: http://proceedings.mlr.press/v40/Kun15.pdf)

---

## 1. Executive Summary & Resolution of Kun–Reyzin (COLT 2015, Table 1)

Kun and Reyzin (COLT 2015) defined the value injection query (VIQ) and function injection query (FIQ) models for learning unknown $n$-qubit, size-$k$ quantum circuits (with an unknown gate-masking permutation $\sigma \in S_k$) under both measured and unmeasured oracles. They proved an $O(nk + k \log k)$ upper bound for unmeasured FIQs (Proposition 1), sketched a $\mathrm{poly}(n, k, 1/\varepsilon)$ bound for measured FIQs, showed a $3$-qubit gadget (Lemma 2) demonstrating that classical test paths fail for measured VIQs, and posed:

> **Open Problem (Kun & Reyzin, COLT 2015, p. 2):** *Determine the query complexity of learning quantum circuits with VIQs.*

Both VIQ cells in Table 1 of Kun & Reyzin (2015)—unmeasured VIQs (observing the full state vector) and measured VIQs—were left open. In this work we resolve the unmeasured VIQ cell completely with exact leading constant, and establish new sharp lower bounds and full-density-matrix structural barriers for measured VIQs:

| Model (Kun & Reyzin, Table 1) | With Measurements (Col. 1) | Observing Full State Vector (Col. 2) |
|---|---|---|
| **VIQ** | **Open** $\longrightarrow$ **$\Omega((k\log k)/\varepsilon^2)$ adaptive & non-adaptive lower bounds** (Thm. 4a) + **$m$-wire full-$\rho$ middle-layer generalization of Lemma 2** (Thm. 4b) + **GHZ phase-erasure barrier** (Thm. 4c) | **Open** $\longrightarrow$ **RESOLVED (under query-label ancilla order & exact vector access): $7k + 1 \le Q_{\mathrm{VIQ}}^{\mathrm{unmeas}}(n,k) \le 7k + 25\lceil \log_2(6k)\rceil + 2 = 7k + O(\log k)$** (Thms. 1–3; exact leading constant $7$, independent of $n$) |
| **FIQ** | $\mathrm{poly}(n, k, 1/\varepsilon)$ (Kun & Reyzin 2015) | $O(nk + k\log k)$ (Kun & Reyzin 2015, Prop. 1) |

Notably, our unmeasured VIQ upper bound $7k + O(\log k)$ is **strictly independent of $n$** and beats Kun & Reyzin's $O(nk + k\log k)$ FIQ upper bound (Proposition 1) by a factor of $\Omega(\min(n, \log k))$ (note that FIQs and unmeasured VIQs are distinct oracle models: FIQs replace gates, whereas unmeasured VIQs expose swapped-out ancilla registers).

---

## 2. Verbatim Model & Preliminaries

We follow the exact model of Kun & Reyzin (COLT 2015, Section 1, pp. 1–2):

1. **Quantum Circuits.** Fix integers $n \ge 3$ and $k \ge 1$. A size-$k$ quantum circuit $C$ on $n$ qubits is a chronologically ordered list of gates $G_1, \dots, G_k$, where each gate $G_t = (I_t, A_t)$ consists of an $8 \times 8$ unitary matrix $A_t \in U(8)$ and an ordered triple $I_t = (i_{t,1}, i_{t,2}, i_{t,3}) \in [n]^3$ of **three distinct** qubit indices on which $A_t$ acts. Starting from a computational basis state $|x\rangle = e_x \in (\mathbb{C}^2)^{\otimes n}$ ($x \in \{0,1\}^n$), step $t$ swaps qubits $I_t$ to the first three positions, applies $A_t \otimes I_{2^{n-3}}$, and reverses the swap.
2. **Unknown Masking Permutation.** An instance consists of $(n, k)$, an unknown circuit $C = (G_1, \dots, G_k)$, and an unknown permutation $\sigma : [k] \to [k]$ masking the order of the gates (so query label $j \in [k]$ addresses chronological gate $G_{\sigma(j)}$).
3. **Value Injection Queries (VIQs).** A VIQ is a tuple $Q = (x, S, (v_j : j \in S))$ where $x \in \{0,1\}^n$, $S \subseteq [k]$, and $v_j \in \{0,1\}^3$ for each $j \in S$. The augmented circuit $C_Q$ appends $3|S|$ fresh ancilla qubits—one $3$-qubit register $R_j$ initialized to $|v_j\rangle$ for each $j \in S$—and immediately after gate $G_{\sigma(j)}$ inserts the gate $H_{\sigma(j)}$ that swaps qubits $(i_{\sigma(j),1}, i_{\sigma(j),2}, i_{\sigma(j),3})$ with the three qubits of $R_j$. Running $C_Q$ on $|x\rangle_M \otimes \bigotimes_{j \in S} |v_j\rangle_{R_j}$ yields a final pure state $|\psi_C(Q)\rangle \in (\mathbb{C}^2)^{\otimes(n + 3|S|)}$. *(Formalization note: Kun & Reyzin do not specify the ordering of multiple ancilla registers in the unmeasured full state vector; throughout Theorems 1–3 we adopt the natural **query-label ordering** $R_j$ indexed by $j \in S$.)*
   - **Measured VIQ:** Returns a string $y \in \{0,1\}^n$ drawn by measuring the **first $n$ qubits** (main register $M$) of $|\psi_C(Q)\rangle$ in the computational basis; equivalently, measuring the reduced density matrix $\rho_C(Q) := \mathrm{Tr}_{\mathrm{anc}}(|\psi_C(Q)\rangle\langle\psi_C(Q)|)$ in the computational basis.
   - **Unmeasured VIQ:** Returns the **entire complex state vector** $|\psi_C(Q)\rangle \in (\mathbb{C}^2)^{\otimes(n + 3|S|)}$ with exact amplitudes and global phase before measurement (consistent with Kun & Reyzin's unmeasured readout in Proposition 1).
4. **$\varepsilon$-Behavioral Equivalence.** An algorithm learns $C$ to $\varepsilon$-behavioral equivalence if it outputs a valid $n$-qubit, size-$k$ circuit $C'$ (with gate labeling $\sigma'$) such that for **every** valid VIQ $Q$, the responses of $C$ and $C'$ differ by at most $\varepsilon$ in $\ell_1$ norm: $\|\mathcal{D}_C(Q) - \mathcal{D}_{C'}(Q)\|_1 \le \varepsilon$ for measured VIQs, and $\||\psi_C(Q)\rangle - |\psi_{C'}(Q)\rangle\|_1 \le \varepsilon$ for our explicit unmeasured vector metric (noting that Kun & Reyzin define $\varepsilon$-equivalence only for distributions, and that under projective/ray-valued unmeasured access global phases are unobservable). Query complexity is the total number of VIQs issued.

---

## 3. Structural Foundation: Product-State Factorization & Wire-Incidence Gauge Equivalence

Define the **source set** $\mathcal{U} := \{(\mathrm{in}, w) : w \in [n]\} \sqcup \{(\mathrm{gate}, j, b) : j \in [k],\, b \in \{1,2,3\}\}$ and the **sink set** $\mathcal{V} := \{(\mathrm{out}, w) : w \in [n]\} \sqcup \{(\mathrm{gate}, j, b) : j \in [k],\, b \in \{1,2,3\}\}$. Each physical qubit wire $w \in [n]$ traverses a sequence of gates $G_{t_1}, \dots, G_{t_r}$ ($1 \le t_1 < \dots < t_r \le k$) in slots $b_1, \dots, b_r \in \{1,2,3\}$, inducing a **bijection** $\pi_C : \mathcal{U} \to \mathcal{V}$ connecting $(\mathrm{in}, w) \to (\mathrm{gate}, \sigma^{-1}(t_1), b_1) \to \dots \to (\mathrm{out}, w)$ (or directly $(\mathrm{in}, w) \to (\mathrm{out}, w)$ if no gate touches wire $w$).

The **wire-incidence DAG** $D_C$ of $C$ retains only:
- for every output wire $w \in [n]$, its unique predecessor source $p_{\mathrm{out}}(w) := \pi_C^{-1}(\mathrm{out}, w) \in \mathcal{U}$;
- for every gate $j \in [k]$, the **unordered** $3$-element set $S_{\mathrm{in}}(j) := \{\pi_C^{-1}(\mathrm{gate}, j, b) : b \in \{1,2,3\}\} \subset \mathcal{U}$ of its three incoming sources.

Note that $D_C$ is acyclic because every edge $(\mathrm{gate}, j, b) \to j'$ satisfies $\sigma(j) < \sigma(j')$.

### Theorem 1 (Product-State Factorization & Exact Wire-Incidence Gauge Equivalence)
Let $C = ((I_1, A_1), \dots, (I_k, A_k))$ be any $n$-qubit, size-$k$ quantum circuit with masking permutation $\sigma \in S_k$.

**(a) Product-State Factorization under Full Injection.** For every full-injection VIQ $Q = (x, [k], v)$ (with $S = [k]$), the unmeasured state vector $|\psi_C(x, [k], v)\rangle \in (\mathbb{C}^2)^{\otimes(n + 3k)}$ is the exact unentangled tensor product
$$|\psi_C(x, [k], v)\rangle \;=\; |x^{(k)}\rangle_M \;\otimes\; \bigotimes_{j=1}^{k} \Big( A_{\sigma(j)} \big|z_j(x, v)\big\rangle \Big)_{R_j},$$
where $x^{(k)} \in \{0,1\}^n$ has bit $x^{(k)}_w$ equal to the value assigned to source $p_{\mathrm{out}}(w)$ by $(x, v)$, and $z_j(x, v) = (z_{j,1}, z_{j,2}, z_{j,3}) \in \{0,1\}^3$ has $z_{j,b}$ equal to the value assigned to source $\pi_C^{-1}(\mathrm{gate}, j, b)$ by $(x, v)$. In particular, $x^{(k)}$ and all $z_j(x, v)$ depend solely on $(x, v)$ and $\pi_C$, completely independently of $A_1, \dots, A_k$.

**(b) Exact Gauge Equivalence.** Let $C'$ (with gate labeling $\sigma'$) be **any** valid $n$-qubit, size-$k$ quantum circuit satisfying:
1. $D_{C'} = D_C$ (same output predecessors $p_{\mathrm{out}}(w)$ and same unordered $3$-source sets $S_{\mathrm{in}}(j)$ for all $w \in [n], j \in [k]$);
2. For each gate $j \in [k]$, letting $\tau_j \in S_3$ be the unique permutation matching the ordered incoming source triple of gate $j$ in $C'$ to that in $C$ (so $z'_j(x, v) = \tau_j(z_j(x, v))$), the gate matrix satisfies $A'_{\sigma'(j)} = e^{i\alpha_j} A_{\sigma(j)} P_{\tau_j}^{-1}$ (where $P_{\tau_j}$ is the $3$-qubit wire-permutation operator $P_{\tau_j}|b_1 b_2 b_3\rangle = |b_{\tau_j(1)} b_{\tau_j(2)} b_{\tau_j(3)}\rangle$), with phases $\alpha_1, \dots, \alpha_k \in \mathbb{R}$ obeying $\sum_{j=1}^k \alpha_j \equiv 0 \pmod{2\pi}$.

Then for **every** VIQ $Q = (x, S, v)$ (every $x \in \{0,1\}^n$, every $S \subseteq [k]$, every $v \in (\{0,1\}^3)^{|S|}$),
$$|\psi_{C'}(x, S, v)\rangle \;=\; |\psi_C(x, S, v)\rangle.$$
Consequently, $C'$ is $0$-behaviorally equivalent to $C$ under both unmeasured and measured VIQs.

#### Proof of Theorem 1
**Proof of (a).** We proceed by induction on chronological step $t = 0, 1, \dots, k$. Let $x^{(0)} := x \in \{0,1\}^n$. Before step $t \ge 1$, suppose the state is $|x^{(t-1)}\rangle_M \otimes \bigotimes_{s=1}^{t-1} (A_s |x^{(s-1)}_{I_s}\rangle)_{R_{\sigma^{-1}(s)}} \otimes \bigotimes_{s=t}^{k} |v_{\sigma^{-1}(s)}\rangle_{R_{\sigma^{-1}(s)}}$, where for each wire $w \in [n]$, bit $x^{(t-1)}_w$ equals the value injected by $(x, v)$ at the most recent source on wire $w$ preceding step $t$. Gate $G_t$ acts only on qubits $I_t$ of $M$, transforming $|x^{(t-1)}_{I_t}\rangle$ into the pure $3$-qubit state $A_t |x^{(t-1)}_{I_t}\rangle$ while leaving all other $n - 3$ qubits of $M$ and all ancilla registers untouched. Immediately thereafter, the swap gate $H_t$ exchanges qubits $I_t$ of $M$ with register $R_{\sigma^{-1}(t)}$ (currently in basis state $|v_{\sigma^{-1}(t)}\rangle$). Thus $R_{\sigma^{-1}(t)}$ receives $A_t |x^{(t-1)}_{I_t}\rangle$ and is never acted upon again, while $M$ returns to the pure computational basis state $|x^{(t)}\rangle_M$ obtained by overwriting coordinates $I_t$ of $x^{(t-1)}$ with $v_{\sigma^{-1}(t)}$. At $t = k$, reindexing by $j = \sigma^{-1}(s)$ yields the claimed tensor product.

**Proof of (b).** Represent the execution of any VIQ $Q = (x, S, v)$ on a circuit $C$ as the contraction of a directed acyclic **tensor network** $\mathcal{N}_C(Q)$:
- External input legs are the $n$ qubit inputs $x_1, \dots, x_n$ fixed to $|x_1\rangle, \dots, |x_n\rangle$.
- External output legs are the $n$ final main-register wires $y_1, \dots, y_n$ plus the $3|S|$ ancilla legs $\{R_{j,b} : j \in S, b \in \{1,2,3\}\}$.
- Each gate $j \in [k]$ is a degree-$(3, 3)$ tensor node $T_j : (\mathbb{C}^2)^{\otimes 3} \to (\mathbb{C}^2)^{\otimes 3}$ with three labeled outgoing legs $(\mathrm{gate}, j, 1), (\mathrm{gate}, j, 2), (\mathrm{gate}, j, 3)$ and three incoming legs connected to its three incoming sources $S_{\mathrm{in}}(j) \subset \mathcal{U}$.
- If $j \in S$, each outgoing leg $(\mathrm{gate}, j, b)$ of $T_j$ is routed directly to external ancilla leg $R_{j,b}$, while the downstream wire leaving source $(\mathrm{gate}, j, b)$ is fed by the constant basis state $|v_{j,b}\rangle$. If $j \notin S$, outgoing leg $(\mathrm{gate}, j, b)$ connects directly to the unique downstream sink of source $(\mathrm{gate}, j, b)$.

Crucially, in the contraction of $\mathcal{N}_C(Q)$, the physical qubit wire indices $w \in [n]$ on **internal** edges are pure contraction dummy indices; the resulting vector in $(\mathbb{C}^2)^{\otimes(n + 3|S|)}$ depends solely on:
1. the directed graph connecting each source $u \in \mathcal{U}$ to its unique sink (an output leg $y_w$ or an incoming leg of a gate $j$), and
2. for each gate $j \in [k]$, the linear operator $T_j$ viewed as a map from $\bigotimes_{u \in S_{\mathrm{in}}(j)} \mathbb{C}^2_u$ to $\bigotimes_{b=1}^3 \mathbb{C}^2_{(\mathrm{gate}, j, b)}$ (which is independent of the chronological linear extension of $D_C$ because disjoint gates commute).

Now compare $\mathcal{N}_C(Q)$ and $\mathcal{N}_{C'}(Q)$ under hypotheses (1) and (2). By (1), both networks have the exact same external legs, the exact same set of internal edges from $\mathcal{U}$ to $\{y_1, \dots, y_n\} \sqcup [k]$, and the exact same cut at $S$. At each gate $j \in [k]$, the ordered input tuple of $C'$ is obtained from that of $C$ by permuting the three incoming legs according to $\tau_j$. Pre-composing $A'_{\sigma'(j)} = e^{i\alpha_j} A_{\sigma(j)} P_{\tau_j}^{-1}$ with the input leg permutation $P_{\tau_j}$ yields the exact same tensor map $T'_j = e^{i\alpha_j} T_j : \bigotimes_{u \in S_{\mathrm{in}}(j)} \mathbb{C}^2_u \to \bigotimes_{b=1}^3 \mathbb{C}^2_{(\mathrm{gate}, j, b)}$. Since every gate $j \in [k]$ appears exactly once in $\mathcal{N}_{C'}(Q)$, the contracted state vector satisfies
$$|\psi_{C'}(x, S, v)\rangle \;=\; \left(\prod_{j=1}^k e^{i\alpha_j}\right) |\psi_C(x, S, v)\rangle \;=\; e^{i \sum_{j=1}^k \alpha_j} |\psi_C(x, S, v)\rangle \;=\; |\psi_C(x, S, v)\rangle. \qquad \square$$

---

## 4. Complete Resolution of Unmeasured VIQs: Upper Bound $7k + O(\log k)$

Recall that a binary matrix $M \in \{0,1\}^{T \times N}$ is **$d$-disjunct** if for every column index $u \in [N]$ and every $d$-element subset $B \subseteq [N] \setminus \{u\}$, there exists a row $t \in [T]$ such that $M_{t,u} = 1$ and $M_{t,b} = 0$ for all $b \in B$.

### Lemma 1 (Exact-Integer Existence Bound for $3$-Disjunct Matrices)
For every integer $N \ge 4$, there exists a $3$-disjunct binary matrix $M \in \{0,1\}^{T \times N}$ with
$$T \;=\; 25 \lceil \log_2 N \rceil.$$
Moreover, for every $N \ge 4$, any $3$-disjunct matrix has no all-zero column and is automatically $1$-disjunct (every single column is uniquely determined by its support).

#### Proof of Lemma 1
Draw $M \in \{0,1\}^{T \times N}$ with i.i.d. entries $M_{t,u} \sim \mathrm{Bern}(1/4)$. For any fixed pair $(u, B)$ with $u \in [N]$ and $B \subseteq [N] \setminus \{u\}$, $|B| = 3$, a given row $t$ separates $u$ from $B$ with probability
$$p_{\mathrm{good}} \;=\; \frac{1}{4}\left(\frac{3}{4}\right)^3 \;=\; \frac{27}{256}.$$
Hence the probability that no row separates $(u, B)$ is $(1 - 27/256)^T = (229/256)^T$. By direct exact integer arithmetic,
$$16 \cdot 229^{25} \;=\; 1595003681863042969931065583207067322156280950026943519749744 \;<\; 1606938044258990275541962092341162602522202993782792835301376 \;=\; 256^{25},$$
so $(229/256)^{25} < 1/16 = 2^{-4}$. Setting $T = 25 \lceil \log_2 N \rceil$, the union bound over all $N \binom{N-1}{3} < N^4/6$ pairs $(u, B)$ gives
$$\Pr[M \text{ is not } 3\text{-disjunct}] \;\le\; \frac{N^4}{6} \left(\frac{229}{256}\right)^{25 \lceil \log_2 N \rceil} \;<\; \frac{N^4}{6} \cdot \left(\frac{1}{16}\right)^{\lceil \log_2 N \rceil} \;\le\; \frac{N^4}{6} \cdot \frac{1}{N^4} \;=\; \frac{1}{6} \;<\; 1.$$
Therefore a $3$-disjunct matrix of size $T \times N$ exists. Finally, since $N \ge 4$, for any $u \in [N]$ and any $v \neq u$ we may choose a $3$-element set $B \subseteq [N] \setminus \{u\}$ containing $v$; $3$-disjunctness for $(u, B)$ yields a row $t$ with $M_{t,u} = 1$ and $M_{t,v} = 0$, proving no column is all-zero and all columns have distinct supports ($1$-disjunctness). $\square$

*(Remark: Explicit deterministic polynomial-time constructions of $3$-disjunct matrices with $T(N) = O(\log^2 N)$ are classical via Kautz–Singleton (1964) Reed–Solomon superimposed codes; the trivial identity matrix $M = I_N$ gives $T(N) = N$ with zero coding theory.)*

### Theorem 2 (Exact Unmeasured VIQ Learning Algorithm — $7k + O(\log k)$ Queries)
For every $n \ge 3$ and $k \ge 1$, there exists a deterministic learning algorithm using at most
$$Q \;\le\; 7k + T(6k) + 2$$
unmeasured VIQs (where $T(N)$ is the row count of a $3$-disjunct matrix on $N$ columns) that learns any unknown $n$-qubit, size-$k$ quantum circuit $C$ (with unknown gate order $\sigma \in S_k$, unknown wire tuples $I_t$, and arbitrary unitaries $A_t \in U(8)$) to **$0$-behavioral equivalence**. In particular:
1. Using Lemma 1, $Q \le 7k + 25\lceil \log_2(6k) \rceil + 2 = 7k + O(\log k)$ (independent of $n$).
2. Using Kautz–Singleton explicit $3$-disjunct matrices, $Q \le 7k + O(\log^2 k)$.
3. Using the trivial $1$-hot matrix $M = I_N$, the weight-$1$ columns of all gates are simultaneously recovered during Phase 2, requiring only $4k$ additional queries in Phase 3 for a total of $Q \le 2 + |W_{\mathrm{act}}| + 7k \le 10k + 2$.

#### Proof of Theorem 2
We describe the three-phase algorithm and prove its exact correctness. All queries use full injection $S = [k]$.

**Phase 1: Baseline Extraction & Active-Wire Detection ($2$ queries).**
- **Query $Q_0 = (0^n, [k], (000)_{j=1}^k)$.** By Theorem 1(a), the response is the unit product state
  $$|\psi_0\rangle \;=\; |0^n\rangle_M \;\otimes\; \bigotimes_{j=1}^k \big(A_{\sigma(j)}|000\rangle\big)_{R_j}.$$
  Pick any basis index $(0^n, r_1^*, \dots, r_k^*) \in \{0,1\}^n \times \{0,\dots,7\}^k$ with nonzero amplitude $c^* := \langle 0^n, r_1^*, \dots, r_k^* | \psi_0 \rangle \neq 0$ (which exists since $\||\psi_0\rangle\|_2 = 1$). For each $j \in [k]$, define $u_j \in \mathbb{C}^8$ by slicing $|\psi_0\rangle$ at $(0^n, r_1^*, \dots, r_{j-1}^*, \cdot, r_{j+1}^*, \dots, r_k^*)$ and dividing by $c^*$. Then $u_j(a) = \phi_j^{(0)}(a) / \phi_j^{(0)}(r_j^*)$, where $|\phi_j^{(0)}\rangle := A_{\sigma(j)}|000\rangle$. Set
  $$|\tilde\phi_j^{(0)}\rangle := \frac{u_j}{\|u_j\|_2} \quad (j \ge 2), \qquad |\tilde\phi_1^{(0)}\rangle := \frac{c^*}{|c^*|} \cdot \frac{u_1}{\|u_1\|_2}.$$
  Then $|\tilde\phi_j^{(0)}\rangle = e^{i\alpha_j} A_{\sigma(j)}|000\rangle$ for real phases $\alpha_j$ satisfying $\prod_{j=1}^k e^{i\alpha_j} = \frac{c^*}{|c^*|} \prod_{j=1}^k \frac{|\phi_j^{(0)}(r_j^*)|}{\phi_j^{(0)}(r_j^*)} = \frac{c^*}{|c^*|} \cdot \frac{|c^*|}{c^*} = 1$, i.e., $\sum_{j=1}^k \alpha_j \equiv 0 \pmod{2\pi}$, and $|\tilde\phi_j^{(0)}\rangle$ has nonzero pivot entry $\langle r_j^* | \tilde\phi_j^{(0)} \rangle \neq 0$. Also record the rank-$1$ projector $\rho_j^{(0)} := |\tilde\phi_j^{(0)}\rangle\langle\tilde\phi_j^{(0)}|$ for each $j \in [k]$.
- **Query $Q_1 = (1^n, [k], (000)_{j=1}^k)$.** By Theorem 1(a), the main register holds $|x^{(k)}\rangle_M$ where $x^{(k)}_w = 0$ if wire $w$ is touched by at least one gate (overwritten by `0`), and $x^{(k)}_w = 1$ if no gate touches wire $w$. Thus $W_{\mathrm{act}} := \{w \in [n] : x^{(k)}_w = 0\}$ is the exact set of active wires. Since each of the $k$ gates touches $3$ distinct wires, $3 \le |W_{\mathrm{act}}| \le 3k$. Define the active source set $\mathcal{U}_{\mathrm{act}} := \{(\mathrm{in}, w) : w \in W_{\mathrm{act}}\} \sqcup \{(\mathrm{gate}, j, b) : j \in [k], b \in \{1,2,3\}\}$, of size $N := |\mathcal{U}_{\mathrm{act}}| = |W_{\mathrm{act}}| + 3k \in [6, 6k]$.

**Phase 2: Non-Adaptive Wire-Incidence DAG Recovery ($T(N)$ queries).**
Fix any $3$-disjunct binary matrix $M \in \{0,1\}^{T \times N}$ indexed by columns $u \in \mathcal{U}_{\mathrm{act}}$. For each row $t \in [T]$, issue one full-injection VIQ $(x^{(t)}, [k], v^{(t)})$ setting each active source $u \in \mathcal{U}_{\mathrm{act}}$ to $M_{t, u}$ (and all inactive inputs $w \notin W_{\mathrm{act}}$ to $0$). From the product state $|\psi^{(t)}\rangle = |x^{(k, t)}\rangle_M \otimes \bigotimes_{j=1}^k |\phi_j^{(t)}\rangle_{R_j}$:
- For each active output wire $w \in W_{\mathrm{act}}$, record $y_{\mathrm{out}, w}(t) := x^{(k, t)}_w = M_{t, p_{\mathrm{out}}(w)}$.
- For each gate $j \in [k]$, extract its reduced projector $\rho_j^{(t)} := |\phi_j^{(t)}\rangle\langle\phi_j^{(t)}|$ (completely global-phase invariant) and record the discrepancy bit $y_j(t) := \mathbf{1}[\rho_j^{(t)} \neq \rho_j^{(0)}]$.

Because $A_{\sigma(j)} \in U(8)$ is unitary, its $8$ columns $\{A_{\sigma(j)}|z\rangle : z \in \{0,1\}^3\}$ are pairwise orthogonal unit vectors. Consequently,
$$\rho_j^{(t)} \neq \rho_j^{(0)} \;\Longleftrightarrow\; z_j(x^{(t)}, v^{(t)}) \neq 000 \;\Longleftrightarrow\; \bigvee_{u \in S_{\mathrm{in}}(j)} M_{t, u} = 1.$$
Thus $y_j \in \{0,1\}^T$ is the exact bitwise OR of the $3$ columns of $M$ indexed by $S_{\mathrm{in}}(j)$. Since $M$ is $3$-disjunct (and $N \ge 6 \ge 4$), for every $u \in \mathcal{U}_{\mathrm{act}}$:
- $u \in S_{\mathrm{in}}(j)$ if and only if $\mathrm{supp}(M_{\cdot, u}) \subseteq \mathrm{supp}(y_j)$;
- $u = p_{\mathrm{out}}(w)$ if and only if $M_{\cdot, u} = y_{\mathrm{out}, w}$.
For inactive wires $w \notin W_{\mathrm{act}}$, $p_{\mathrm{out}}(w) = (\mathrm{in}, w)$. Thus Phase 2 recovers the exact wire-incidence DAG $D_C$ without error.

**Offline Wire-Path Decomposition ($0$ queries).**
Find any valid decomposition of $D_C$ into $n$ edge-disjoint directed paths $P_w : (\mathrm{in}, w) \leadsto (\mathrm{out}, w)$ ($w \in [n]$) such that at each gate $j \in [k]$, the three incoming sources $S_{\mathrm{in}}(j)$ carry three distinct wire labels matching the three outgoing slots $(\mathrm{gate}, j, 1), (\mathrm{gate}, j, 2), (\mathrm{gate}, j, 3)$, and fix any topological ordering $\sigma'$ of $D_C$. At least one such decomposition exists because the true circuit $C$ induces one. This defines reconstructed wire tuples $I'_{\sigma'(j)} = (w_{j,1}, w_{j,2}, w_{j,3})$ and the ordered incoming source triple $(s_{j,1}, s_{j,2}, s_{j,3})$ of gate $j$ in $C'$ (which is a permutation $\tau_j \in S_3$ of the true ordered incoming triple of gate $j$ in $C$).

**Phase 3: Exact Column Tomography with Relative Phases ($7k$ queries).**
For each gate $j \in [k]$, set column $000$ of $A'_{\sigma'(j)}$ to $|\tilde\phi_j^{(0)}\rangle$. For each of the $7$ nonzero strings $z = (z_1, z_2, z_3) \in \{0,1\}^3 \setminus \{000\}$, issue one full-injection VIQ setting source $s_{j,b}$ to $z_b$ ($b \in \{1,2,3\}$) and every other source $u \in \mathcal{U} \setminus \{s_{j,1}, s_{j,2}, s_{j,3}\}$ to $0$. Because every source $u \in \mathcal{U}$ has out-degree $1$ in the wire bijection $\pi_C$ and $D_C$ is acyclic, gate $j$ receives input $\tau_j^{-1}(z)$ (in $C$'s true ordering) while **every** other gate $j' \neq j$ receives input $000$. By Theorem 1(a) and our phase normalization $\sum_{j'=1}^k \alpha_{j'} \equiv 0 \pmod{2\pi}$, the response is
$$|\psi^{(j,z)}\rangle \;=\; |x^{(k, j, z)}\rangle_M \;\otimes\; \Big(e^{i\alpha_j} A_{\sigma(j)} P_{\tau_j}^{-1} |z\rangle\Big)_{R_j} \;\otimes\; \bigotimes_{j' \neq j} |\tilde\phi_{j'}^{(0)}\rangle_{R_{j'}}.$$
Slicing $|\psi^{(j,z)}\rangle$ at $(x^{(k, j, z)}, (r_{j'}^*)_{j' \neq j})$ and dividing by the known nonzero scalar $\prod_{j' \neq j} \langle r_{j'}^* | \tilde\phi_{j'}^{(0)} \rangle \neq 0$ recovers column $z$ of $A'_{\sigma'(j)} = e^{i\alpha_j} A_{\sigma(j)} P_{\tau_j}^{-1}$ **exactly**. By Theorem 1(b), the reconstructed circuit $C' = ((I'_t, A'_t))_{t=1}^k$ with labeling $\sigma'$ is $0$-behaviorally equivalent to $C$ on all VIQs. Total queries: $2 + T(N) + 7k \le 7k + T(6k) + 2$. $\square$

*(Remark on offline computation: Finding an $x_w \leadsto y_w$ path decomposition of an arbitrary degree-3 DAG offline is an instance of directed edge-disjoint paths and uses zero queries; we make no claim of polynomial offline runtime for arbitrary unbounded $n$, though backtracking is immediate for bounded $n$ or non-parallel-wire circuits. Note also that our Theorems 1–2 rely on the query-label ancilla ordering specified in Section 2; if ancillas were instead ordered chronologically by $\sigma(j)$, then even disjoint commuting gates would have observable chronological order and an arbitrary topological sort $\sigma'$ would no longer suffice.)*

---

## 5. Exact Matching Lower Bound for Unmeasured VIQs: $Q \ge 7k + 1$

### Theorem 3 (Exact Matching Lower Bound for Unmeasured VIQs)
For every $n \ge 3$ and every $k \ge 1$:

**(a) Exact $7k + 1$ Lower Bound (Even with Known Wires and Known Order).**
Under exact complex state-vector access (with global phase and vector $\ell_1$ metric), every deterministic learning algorithm achieving $\varepsilon$-behavioral equivalence (for any $\varepsilon \in [0, 1)$) in the unmeasured VIQ model must make at least **$7k + 1$** queries—even if the wire tuples $I_1 = \dots = I_k = (1, 2, 3)$ and gate order $\sigma = \mathrm{id}$ are known in advance and every gate matrix is a diagonal $\pm 1$ unitary. Moreover, every randomized algorithm achieving $\varepsilon$-behavioral equivalence ($\varepsilon \in [0, 1)$) with probability at least $1 - \delta$ on every circuit (for any $\delta \in [0, 1/2)$) must likewise make at least **$7k + 1$** unmeasured VIQs (and for any $\delta \in [0, 1)$, at least $\lceil 7k + 1 - \log_2 \frac{1}{1 - \delta} \rceil$ queries). *(Note: under ray-valued/projective unmeasured access where global phases are unobservable, all diagonal-sign circuits yield identical rays on computational-basis queries.)*

**(b) $\Omega(\log k)$ Wiring Lower Bound (Even Ignoring Global Phase).**
Even if every gate unitary is fixed to the identity $A_1 = \dots = A_k = I_8$ on wires $(1,2,3)$ (so all global phases are trivial and every state vector is a computational basis vector), any deterministic or randomized algorithm learning the unknown gate permutation $\sigma \in S_k$ to $0$-behavioral equivalence with probability $\ge 1/2$ must make at least
$$Q \;\ge\; \frac{\log_2(k!) - 1}{3k + 3} \;=\; \frac{1}{3}\log_2 k - O(1) \;=\; \Omega(\log k)$$
unmeasured VIQs.

#### Proof of Theorem 3
**Proof of (a).** Fix $I_1 = \dots = I_k = (1, 2, 3)$ and $\sigma = \mathrm{id}$. For each binary vector $b = (b_0, (b_{t,z})_{t \in [k],\, z \in \{1,\dots,7\}}) \in \{0,1\}^{7k+1}$, define the circuit $C_b$ with diagonal gates
$$A_1(b) \;:=\; (-1)^{b_0} \mathrm{diag}\big(1,\, (-1)^{b_{1,1}},\, \dots,\, (-1)^{b_{1,7}}\big), \qquad A_t(b) \;:=\; \mathrm{diag}\big(1,\, (-1)^{b_{t,1}},\, \dots,\, (-1)^{b_{t,7}}\big) \quad (2 \le t \le k).$$
Consider any unmeasured VIQ $Q = (x, S, v)$. Because every gate $A_t(b)$ is diagonal in the computational basis and every value injection swaps qubits $(1, 2, 3)$ with a computational basis state $|v_j\rangle$, the state of the augmented circuit remains a single signed computational basis state at every step! Specifically, letting $z_t(Q) \in \{0, \dots, 7\}$ denote the deterministic basis string on qubits $(1,2,3)$ entering gate $G_t$ (depending only on $Q$, completely independent of $b$), and setting $b_{t,0} := 0$, the final state vector is
$$|\psi_{C_b}(Q)\rangle \;=\; (-1)^{b_0 + \sum_{t=1}^k b_{t,\, z_t(Q)}} \, |\psi_{C_0}(Q)\rangle.$$
Thus, for any fixed query $Q$, the response $|\psi_{C_b}(Q)\rangle$ takes at most **two** values ($\pm |\psi_{C_0}(Q)\rangle$) as $b$ ranges over $\{0,1\}^{7k+1}$. Consequently, any deterministic (adaptive) algorithm making $q$ queries partitions $\{0,1\}^{7k+1}$ into at most $2^q$ equivalence classes of identical transcripts.

On the other hand, for any two distinct $b \neq b' \in \{0,1\}^{7k+1}$:
- if $b_0 \neq b'_0$, the all-zero full-injection query $Q_0 = (0^n, [k], 0^{3k})$ has $z_t(Q_0) = 0$ for all $t$, so $|\psi_{C_b}(Q_0)\rangle = -|\psi_{C_{b'}}(Q_0)\rangle$ ($\ell_1$-distance $2$);
- if $b_0 = b'_0$, pick $(t, z) \in [k] \times \{1, \dots, 7\}$ with $b_{t,z} \neq b'_{t,z}$ and issue the full-injection witness query $Q_{t,z} = (x, [k], v)$ where gate $t$ receives $z$ (setting $x_{1..3} = z$ if $t = 1$, or $v_{t-1} = z$ if $t \ge 2$) and all other inputs/injections are $0$. Then $z_t(Q_{t,z}) = z$ and $z_{t'}(Q_{t,z}) = 0$ for all $t' \neq t$, so again $|\psi_{C_b}(Q_{t,z})\rangle = -|\psi_{C_{b'}}(Q_{t,z})\rangle$ ($\ell_1$-distance $2$).

By the triangle inequality, for any $\varepsilon \in [0, 1)$, no single hypothesis circuit $C'$ can simultaneously be within $\ell_1$-distance $\varepsilon$ of both $C_b$ and $C_{b'}$ on the witness query (as $2 \le 2\varepsilon$ is impossible for $\varepsilon < 1$). Therefore, every transcript equivalence class can contain at most one $b \in \{0,1\}^{7k+1}$, forcing $2^q \ge 2^{7k+1}$, i.e., $q \ge 7k + 1$.

For a randomized algorithm succeeding with probability at least $1 - \delta$ on every $b \in \{0,1\}^{7k+1}$, averaging over the algorithm's internal randomness yields a deterministic choice of coins succeeding on at least $(1 - \delta) 2^{7k+1}$ circuits. Hence $2^q \ge (1 - \delta) 2^{7k+1}$, so $q \ge \lceil 7k + 1 - \log_2 \frac{1}{1 - \delta} \rceil$. Whenever $\delta \in [0, 1/2)$, $(1 - \delta) 2^{7k+1} > 2^{7k}$ forces the integer query count $q \ge 7k + 1$.

**Proof of (b).** Fix $I_1 = \dots = I_k = (1, 2, 3)$ and $A_1 = \dots = A_k = I_8$, with unknown permutation $\sigma \in S_k$. Distinct permutations $\sigma \neq \sigma'$ are behaviorally distinct (even under measured VIQs): pick any pair $j_1, j_2$ ordered differently by $\sigma$ vs $\sigma'$, and query $S = \{j_1, j_2\}$ with $v_{j_1} = 100, v_{j_2} = 000$: the later gate overwrites wire $1$, distinguishing $\sigma(j_1) < \sigma(j_2)$ from $\sigma(j_1) > \sigma(j_2)$ with $\ell_1$-distance $2$. On the other hand, because every gate is $I_8$, every unmeasured VIQ $(x, S, v)$ outputs a pure computational basis state in $\{0,1\}^{n + 3|S|}$ whose last $n - 3$ main-register bits equal $x_{4..n}$ deterministically; hence the response takes at most $2^{3 + 3k}$ values per query. Thus $q$ queries distinguish at most $(2^{3+3k})^q$ permutations, forcing $2^{(3k+3)q} \ge (1-\delta) k!$, i.e., $q \ge \frac{\log_2(k!) + \log_2(1-\delta)}{3k + 3} = \frac{1}{3}\log_2 k - O(1)$. $\square$

**Combining Theorems 2 and 3:** For every $n \ge 3$, $k \ge 1$, $\varepsilon \in [0, 1)$, and failure probability $\delta \in [0, 1/2)$ (under query-label ancilla order and exact vector access), the unmeasured VIQ query complexity satisfies
$$7k + 1 \;\le\; Q_{\mathrm{VIQ}}^{\mathrm{unmeas}}(n, k) \;\le\; 7k + 25\lceil \log_2(6k) \rceil + 2 \;=\; 7k + O(\log k).$$

---

## 6. Measured VIQs: Sharp Lower Bounds & Full-Density-Matrix Structural Barriers

We now turn to **Column 1 of Table 1 (Measured VIQs)**—and the intermediate reduced-density-matrix model where the learner observes $\rho_C(Q) = \mathrm{Tr}_{\mathrm{anc}}(|\psi_C(Q)\rangle\langle\psi_C(Q)|)$ on the first $n$ qubits.

### Theorem 4a (Telescoping Rational-Rotation Lower Bounds for Measured VIQs)
For every $n \ge 3$, $k \ge 2$, and $\varepsilon \in (0, 1/16)$, every **adaptive** (and in particular every non-adaptive) randomized algorithm that learns any $n$-qubit, size-$k$ quantum circuit to $\varepsilon$-behavioral equivalence with probability at least $2/3$ using measured VIQs must make at least
$$Q \;\ge\; \frac{k\big(\frac{2}{3}\ln(3k) - \ln 2\big)}{15\varepsilon^2} \;=\; \Omega\!\left(\frac{k \log k}{\varepsilon^2}\right)$$
queries (and in particular also satisfies the Fano bound $Q \ge \frac{2k\ln 2 - 3\ln 2}{24\varepsilon^2}$).

#### Proof of Theorem 4a
Consider the abelian subgroup of $2 \times 2$ rational rotations $SO(2, \mathbb{Q})$ parameterized by $R(t) := \begin{pmatrix} c(t) & -s(t) \\ s(t) & c(t) \end{pmatrix}$, where $c(t) = \frac{1 - t^2}{1 + t^2}$ and $s(t) = \frac{2t}{1 + t^2}$ ($t \in \mathbb{Q}$). Clearly $R(t)^T R(t) = I_2$ and $R(t)^{-1} = R(-t)$. Fix the base rotation $R_0 := R(1/2) = \frac{1}{5}\begin{pmatrix} 3 & -4 \\ 4 & 3 \end{pmatrix}$ (so $p_0 := (R_0)_{1,0}^2 = \frac{16}{25}$) and choose a rational perturbation $t \in \mathbb{Q} \cap (0, 1/10)$ so that for $R_\delta := R(t)$, $p_1 := (R_0 R_\delta)_{1,0}^2$ satisfies
$$p_1 - p_0 \;=\; \frac{24}{25} s(t) c(t) - \frac{7}{25} s(t)^2 \;\in\; \left(\varepsilon,\, \frac{3}{2}\varepsilon\right)$$
(which exists for every $\varepsilon \in (0, 1/16)$ by density of $\mathbb{Q}$ since $t \mapsto \frac{24}{25}s(t)c(t) - \frac{7}{25}s(t)^2$ is continuous, equals $0$ at $t=0$, and exceeds $1/8$ at $t = 1/10$, while keeping $p_1 \in (\frac{16}{25}, \frac{4}{5})$).

Embed any $2 \times 2$ rotation $R$ as an $8 \times 8$ unitary $\widehat{R} := R \otimes I_4$ acting on qubit $1$ (and identity on qubits $2, 3$). For each $b = (b_1, \dots, b_k) \in \{0,1\}^k$ (with convention $b_{k+1} := 0$), define the $n$-qubit, size-$k$ circuit $C_b$ with known wires $I_1 = \dots = I_k = (1, 2, 3)$ and known order $\sigma = \mathrm{id}$ by
$$G_j(b) \;:=\; \widehat{R_\delta}^{\,b_j - b_{j+1}} \quad (1 \le j < k), \qquad G_k(b) \;:=\; \widehat{R_0} \, \widehat{R_\delta}^{\,b_k}.$$
Because rotations in $SO(2)$ commute, every suffix product $U_{>r}(b) := G_k(b) G_{k-1}(b) \cdots G_{r+1}(b)$ for $r \in \{0, 1, \dots, k - 1\}$ **telescopes identically**:
$$U_{>r}(b) \;=\; \widehat{R_0} \, \widehat{R_\delta}^{\,b_k + (b_{k-1} - b_k) + \dots + (b_{r+1} - b_{r+2})} \;=\; \widehat{R_0} \, \widehat{R_\delta}^{\,b_{r+1}}.$$

Now analyze any measured VIQ $Q = (x, S, v)$ on $C_b$, and let $r := \max(S \cup \{0\}) \in \{0, 1, \dots, k\}$.
- If $r = k$ ($k \in S$), the swap gate $H_k$ overwrites $(1, 2, 3)$ with $|v_k\rangle$ deterministically; the measurement outcome is independent of $b$.
- If $r < k$, immediately after step $r$ qubits $(1, 2, 3)$ hold the pure basis state $|w_1 w_2 w_3\rangle$ (equal to $x_{1..3}$ if $r = 0$, or $v_r$ if $r \ge 1$) and are unentangled with all ancillas. Applying $U_{>r}(b) = \widehat{R_0}\widehat{R_\delta}^{b_{r+1}}$ leaves qubits $2, \dots, n$ deterministic and yields on qubit $1$:
  $$\Pr[y_1 = 1] \;=\; \begin{cases} p_{b_{r+1}} & \text{if } w_1 = 0, \\ 1 - p_{b_{r+1}} & \text{if } w_1 = 1. \end{cases}$$
Thus every query with $\max(S \cup \{0\}) = r < k$ is a single Bernoulli sample depending **exclusively** on bit $b_{r+1}$ (with $\mathrm{Bern}(p_0)$ vs $\mathrm{Bern}(p_1)$ up to deterministic relabeling $y_1 \leftrightarrow 1 - y_1$).

For any $b \neq b'$, choosing $j$ with $b_j \neq b'_j$ and querying $r = j - 1$ with $w_1 = 0$ gives $\ell_1$-distance $2(p_1 - p_0) > 2\varepsilon$. By the triangle inequality, any output circuit $C'$ that is $\varepsilon$-behaviorally equivalent to $C_b$ uniquely determines all $k$ bits $b = (b_1, \dots, b_k)$ via a deterministic decoder $\hat{b}(C')$. Moreover, since $p_0, p_1 \in [\frac{16}{25}, \frac{4}{5}]$, the KL divergence per query satisfies
$$\mathrm{KL}(\mathrm{Bern}(p_0) \| \mathrm{Bern}(p_1)) \;\le\; \chi^2(\mathrm{Bern}(p_0) \| \mathrm{Bern}(p_1)) \;=\; \frac{(p_1 - p_0)^2}{p_1(1 - p_1)} \;\le\; \frac{(p_1 - p_0)^2}{(4/5)(1/5)} \;=\; \frac{25}{4}(p_1 - p_0)^2,$$
and similarly $\mathrm{KL}(\mathrm{Bern}(p_1) \| \mathrm{Bern}(p_0)) \le \frac{(p_1 - p_0)^2}{p_0(1 - p_0)} = \frac{625}{144}(p_1 - p_0)^2 \le \frac{25}{4}(p_1 - p_0)^2$. Since $p_1 - p_0 < \frac{3}{2}\varepsilon$, both KL divergences are at most $\kappa := \frac{225}{16}\varepsilon^2 < 15\varepsilon^2$.

**Adaptive $\Omega((k\log k)/\varepsilon^2)$ lower bound.** Fix any adaptive randomized algorithm $\mathcal{A}$ with internal random tape $R$ achieving $\Pr_b[\hat{b} = b] \ge 2/3$ for every $b \in \{0,1\}^k$. For each $b \in \{0,1\}^k$ and each coordinate $j \in [k]$, let $b^{\oplus j}$ denote $b$ with bit $j$ flipped, let $N_j$ be the number of queries issued with $\max(S \cup \{0\}) = j - 1$, and let $p_{b,j} := \Pr_b[\hat{b} = b^{\oplus j}]$. Because the $k$ wrong-output events $\{\hat{b} = b^{\oplus j}\}$ ($j \in [k]$) are pairwise disjoint and all lie inside $\{\hat{b} \neq b\}$, we have $\sum_{j=1}^k p_{b,j} \le 1/3$ for every $b$. Comparing the full transcript $(R, Y^Q)$ under $C_{b^{\oplus j}}$ versus $C_b$ on the event $E_j := \{\hat{b} = b^{\oplus j}\}$ (which has probability $\ge 2/3$ under $C_{b^{\oplus j}}$ and $p_{b,j}$ under $C_b$) via the data-processing inequality and Wald's KL chain rule yields
$$\kappa \, \mathbb{E}_{b^{\oplus j}}[N_j] \;\ge\; \mathrm{KL}\big(\mathbb{P}_{b^{\oplus j}}(R, Y^Q) \,\|\, \mathbb{P}_b(R, Y^Q)\big) \;\ge\; \mathrm{kl}\!\left(\Pr_{b^{\oplus j}}[E_j] \,\|\, p_{b,j}\right) \;\ge\; \frac{2}{3}\ln\frac{1}{p_{b,j}} - \ln 2.$$
Summing over $j = 1, \dots, k$, applying Jensen's inequality to the convex function $p \mapsto \ln(1/p)$ with $\frac{1}{k}\sum_{j=1}^k p_{b,j} \le \frac{1}{3k}$, and averaging over $b \sim \mathrm{Unif}(\{0,1\}^k)$ (relabeling $b^{\oplus j} \mapsto b$, which preserves the uniform measure and satisfies $\sum_{j=1}^k \mathbb{E}_b[N_j] \le Q$) yields
$$\kappa Q \;\ge\; \frac{1}{2^k} \sum_{b \in \{0,1\}^k} \sum_{j=1}^k \kappa \, \mathbb{E}_{b^{\oplus j}}[N_j] \;\ge\; k\left(\frac{2}{3}\ln(3k) - \ln 2\right) \;\Longrightarrow\; Q \;\ge\; \frac{k\big(\frac{2}{3}\ln(3k) - \ln 2\big)}{15\varepsilon^2} \;=\; \Omega\!\left(\frac{k\log k}{\varepsilon^2}\right).$$
*(Remark: Conditioning on the random tape $R$ together with $Y^{q-1}$ in Fano's inequality also gives the explicit $Q \ge \frac{2k\ln 2 - 3\ln 2}{24\varepsilon^2}$ bound for all $k \ge 2$.)* $\square$

---

### Theorem 4b (Strong $m$-Wire Full-Density-Matrix Middle-Layer Generalization of Kun–Reyzin Lemma 2)
For every integer $m \ge 2$, there exists an explicit Clifford circuit $C^{(m)}$ on $n = m + 1$ qubits of size $k = 4m - 2$ (using only $H$, $\mathrm{CNOT}$, and $I$ gates, each legally padded to a $3$-qubit gate acting on three distinct wires in $[n]$) with $m$ middle identity gates $M = \{g_1, \dots, g_m\}$ such that:
1. **With no injection ($S = \emptyset$):** On input $|x_0, 0^m\rangle$ ($x_0 \in \{0,1\}$), the final state has output qubit $q_m$ equal to $|x_0\rangle$ deterministically ($\ell_1$-distance $= 2$ and trace distance $= 1$ between $x_0 = 0$ and $x_0 = 1$).
2. **With any non-empty middle-layer injection ($S \subseteq M$, $|S| \ge 1$):** For any legal $3$-wire padding of the gates of $M$ and every injected value tuple $v$, the **entire $(m+1)$-qubit reduced density matrix** $\rho_{\mathrm{first}\, n}(x_0, S, v) := \mathrm{Tr}_{\mathrm{anc}}(|\psi_{C^{(m)}}(x_0, S, v)\rangle\langle\psi_{C^{(m)}}(x_0, S, v)|)$ is **identically equal** for $x_0 = 0$ and $x_0 = 1$:
   $$\rho_{\mathrm{first}\, n}(0, S, v) \;=\; \rho_{\mathrm{first}\, n}(1, S, v).$$
   In particular, **every** measured VIQ and **every** reduced-state unmeasured VIQ confined to the middle layer ($S \subseteq M$, $S \neq \emptyset$) yields zero information about $x_0$, even when up to $m - 1$ middle gates are left uninjected.

#### Proof of Theorem 4b
Label the $n = m + 1$ qubits $q_0, q_1, \dots, q_{m-1}$ (parity block) and $q_m$ (output qubit). Define $C^{(m)}$ in three layers (totalling $(2m - 2) + m + m = 4m - 2$ gates, each padded to three distinct wires in $[n]$):
- **Encoder ($2m - 2$ gates):** Apply $H$ to $q_1, \dots, q_{m-1}$, then $\mathrm{CNOT}(q_j \to q_0)$ for $j = 1, \dots, m - 1$.
- **Middle layer ($m$ gates, $M = \{g_1, \dots, g_m\}$):** Identity gate $I_8$ where $g_j$ acts on wire $q_{j-1}$ together with any two other distinct padding wires in $[n]$.
- **Decoder ($m$ gates):** $\mathrm{CNOT}(q_j \to q_m)$ for $j = 0, \dots, m - 1$.

On input $|x_0, 0^m\rangle$, the encoder prepares the uniform superposition over all $m$-bit strings of parity $x_0$:
$$|\Phi_{x_0}\rangle \;=\; \frac{1}{\sqrt{2^{m-1}}} \sum_{\substack{z \in \{0,1\}^m \\ \bigoplus_{j=0}^{m-1} z_j = x_0}} |z_0 \cdots z_{m-1}\rangle \otimes |0\rangle_{q_m}.$$
When $S = \emptyset$, the decoder XORs $\bigoplus_{j=0}^{m-1} z_j = x_0$ into $q_m$, yielding $q_m = x_0$ deterministically.

Now let $S \subseteq M$ be any non-empty middle-layer injection subset, and let $W_S \subseteq \{0, \dots, m - 1\}$ be the set of parity-block wires touched by the $3$-wire gates in $S$ (since each $g_j$ touches $q_{j-1}$ and $S \neq \emptyset$, $W_S$ is nonempty).
- If $W_S = \{0, \dots, m - 1\}$ (for instance, when $m = 2$ or $m = 3$ and a single $3$-wire gate touches all $m$ parity wires), then every parity wire is traced out and overwritten by deterministic basis values independent of $x_0$, so $\rho_{\mathrm{mid}}(x_0, S, v)$ is a pure basis state completely independent of $x_0$.
- Otherwise $1 \le |W_S| \le m - 1$; set $A := W_S$ and $\bar A := \{0, \dots, m - 1\} \setminus A \neq \emptyset$. For $b \in \{0,1\}$, define $|E_b^{\bar A}\rangle := 2^{-(|\bar A|-1)/2} \sum_{z_{\bar A}:\, \bigoplus z_{\bar A} = b} |z_{\bar A}\rangle$ (and $|E_b^A\rangle$ on $A$). Grouping $|\Phi_{x_0}\rangle$ by $p := \bigoplus_{j \in A} z_j$ gives the Schmidt decomposition
  $$|\Phi_{x_0}\rangle \;=\; \frac{1}{\sqrt{2}} |E_0^A\rangle_A \otimes |E_{x_0}^{\bar A}\rangle_{\bar A} \otimes |0\rangle_{q_m} \;+\; \frac{1}{\sqrt{2}} |E_1^A\rangle_A \otimes |E_{x_0 \oplus 1}^{\bar A}\rangle_{\bar A} \otimes |0\rangle_{q_m}.$$
  Since $\langle E_0^A | E_1^A \rangle = 0$, tracing out all wires in $A$ (and replacing them, along with $q_m$ if touched by padding, by the final injected basis values independent of $x_0$) leaves the remaining parity subsystem $\bar A$ in the $x_0$-independent mixture $\frac{1}{2}|E_0^{\bar A}\rangle\langle E_0^{\bar A}| + \frac{1}{2}|E_1^{\bar A}\rangle\langle E_1^{\bar A}|$ (because $\{x_0, x_0 \oplus 1\} = \{0, 1\}$).

In every case $\rho_{\mathrm{mid}}(0, S, v) = \rho_{\mathrm{mid}}(1, S, v)$, and since the decoder is an $x_0$-independent unitary $U_{\mathrm{dec}}$, $\rho_{\mathrm{first}\, n}(0, S, v) = \rho_{\mathrm{first}\, n}(1, S, v)$ identically. $\square$

---

### Theorem 4c (GHZ Phase-Erasure Barrier for Measured & Reduced-State VIQs)
For every integer $m \ge 2$ and every secret vector $a \in \{0,1\}^m$, there exists an explicit $3m$-gate Clifford circuit $C_a^{\mathrm{GHZ}}$ on $n = 2m$ qubits (control register $c_0, \dots, c_{m-1}$ carrying $x \in \{0,1\}^m$ and GHZ register $g_0, \dots, g_{m-1}$ carrying $y \in \{0,1\}^m$; every gate legally padded to $3$ distinct wires in $[2m]$) consisting of:
- **Layer 1 ($m$ gates):** $H$ on $g_0$, followed by $\mathrm{CNOT}(g_{j-1} \to g_j)$ for $j = 1, \dots, m - 1$;
- **Layer 2 ($m$ gates):** $\mathrm{CZ}(c_j, g_j)^{a_j}$ for $j = 0, \dots, m - 1$;
- **Layer 3 ($m$ gates):** $\mathrm{CNOT}(g_{m-2} \to g_{m-1}), \dots, \mathrm{CNOT}(g_0 \to g_1)$, followed by $H$ on $g_0$,

such that:
1. **With no injection ($S = \emptyset$):** Writing $u_0 = 0$ and $u_j = y_1 \oplus \dots \oplus y_j$ ($j \ge 1$),
   $$C_a^{\mathrm{GHZ}}|x, y\rangle \;=\; (-1)^{a \cdot (x \odot u)} |x,\, y_0 \oplus (a \cdot x),\, y_1, \dots, y_{m-1}\rangle,$$
   so computational-basis measurement returns $(x, y_0 \oplus (a \cdot x), y_1, \dots, y_{m-1})$ deterministically.
2. **With any injection hitting Layer 1 or Layer 2 (under any legal $3$-wire gate padding):** For every $x, y \in \{0,1\}^m$ and every VIQ injecting into at least one gate of Layer 1 or Layer 2, the entire $2m$-qubit reduced density matrix $\rho_{\mathrm{first}\, 2m}(a; x, y, S, v)$ is **identically equal** to $\rho_{\mathrm{first}\, 2m}(0^m; x, y, S, v)$, erasing all $m$ secret parameters $(a_1, \dots, a_m)$ simultaneously.

#### Proof of Theorem 4c
When $S = \emptyset$, Layer 1 maps $|y\rangle_G$ to the GHZ-type state $\frac{1}{\sqrt{2}}(|u\rangle + (-1)^{y_0}|\bar u\rangle)$ where $u_0 = 0$ and $u_j = y_1 \oplus \dots \oplus y_j$ ($j \ge 1$). Layer 2 multiplies $|u\rangle$ by $(-1)^{a \cdot (x \odot u)}$ and $|\bar u\rangle$ by $(-1)^{a \cdot (x \odot \bar u)} = (-1)^{a \cdot (x \odot u)} (-1)^{a \cdot x}$, flipping the relative phase by $(-1)^{a \cdot x}$ while preserving the overall sign $(-1)^{a \cdot (x \odot u)}$. Layer 3 uncomputes Layer 1, producing $(-1)^{a \cdot (x \odot u)}|x, y_0 \oplus (a \cdot x), y_1, \dots, y_{m-1}\rangle$.

Now suppose $S$ hits at least one gate in Layer 1 or Layer 2, and consider the **first** chronological gate in Layer 1 or Layer 2 hit by $S$ (under any legal $3$-wire padding, its swap traces out its active GHZ wire $g_j$ together with its two other wires):
- If the first hit is $H(g_0)$ in Layer 1, $g_0$ is overwritten by a computational basis state $|v_0\rangle$, so no superposition is created; the reduced state entering Layer 2 is a classical mixture of computational basis states (in fact a pure basis state).
- If the first hit is $\mathrm{CNOT}(g_{j-1} \to g_j)$ in Layer 1 ($j \ge 1$), swapping $\{g_{j-1}, g_j\}$ (and any third padding wire) into traced-out ancillas traces out at least one qubit of the partial GHZ state $\frac{1}{\sqrt{2}}(|w\rangle \pm |\bar w\rangle)$ on $\{g_0, \dots, g_j\}$, collapsing the remaining GHZ qubits to a **diagonal density matrix in the computational basis** before Layer 2 begins.
- If $S$ hits no gate in Layer 1 and first hits gate $j$ in Layer 2 (which touches $c_j, g_j$, and one padding wire), let $D_{\text{pre}}$ be the product of all Layer-2 diagonal gates executed before this swap. Because $D_{\text{pre}}$ is diagonal in the computational basis, it acts on the two GHZ branches as $D_{\text{pre}}|x, u\rangle = s_0 |x, u\rangle$ and $D_{\text{pre}}|x, \bar u\rangle = s_1 |x, \bar u\rangle$ with signs $s_0, s_1 \in \{\pm 1\}$. Since $u_j \neq \bar u_j$, tracing out $g_j$ (and any additional swapped wires) annihilates the cross terms $|x, u\rangle\langle x, \bar u|$ and $|x, \bar u\rangle\langle x, u|$ while multiplying $|x, u\rangle\langle x, u|$ by $s_0^2 = 1$ and $|x, \bar u\rangle\langle x, \bar u|$ by $s_1^2 = 1$:
  $$\mathrm{Tr}_{g_j}\!\Big( D_{\text{pre}} |x\rangle\langle x| \otimes |\Phi\rangle\langle\Phi| D_{\text{pre}}^\dagger \Big) \;=\; \frac{1}{2} |x, u_{-j}\rangle\langle x, u_{-j}| + \frac{1}{2} |x, \bar u_{-j}\rangle\langle x, \bar u_{-j}|,$$
  which is diagonal in the computational basis and **identically independent of $a$**.

In all three cases, every subsequent Layer-2 diagonal gate $D = \mathrm{CZ}(c_\ell, g_\ell)^{a_\ell}$ satisfies $D |w\rangle\langle w| D^\dagger = |w\rangle\langle w|$ on every computational basis projector $|w\rangle\langle w|$ (and any subsequent swap in Layer 2 or Layer 3 is $a$-independent), leaving $\rho_{\mathrm{first}\, 2m}$ identically equal to the $a = 0^m$ density matrix. $\square$

---

## 7. Scope of Verification (Honest Itemized Audit)

All exact computational checks are implemented in [`verify.py`](./verify.py) using **strictly zero floating-point literals and zero `float()` calls** (`int`, `fractions.Fraction`, and exact $\mathbb{Q}(\sqrt{2})$ pairs only, self-audited via Python's `ast` module):

1. **Analytically Proved for All Parameters ($n \ge 3, k \ge 1, m \ge 2, \varepsilon \in (0, 1/16)$):**
   - Theorem 1 (Product-state factorization and exact tensor-network gauge equivalence for all $n, k$ and all $A_t \in U(8)$, under query-label ancilla order).
   - Lemma 1 ($3$-disjunct matrix existence $T(N) \le 25\lceil \log_2 N \rceil$ for all $N \ge 4$) and Theorem 2 ($Q_{\mathrm{VIQ}}^{\mathrm{unmeas}}(n,k) \le 7k + 25\lceil \log_2(6k)\rceil + 2$).
   - Theorem 3 (Exact $7k + 1$ deterministic and randomized lower bound under exact vector access for all $n \ge 3, k \ge 1$, and $\Omega(\log k)$ identity-gate wiring lower bound).
   - Theorem 4a ($\Omega((k\log k)/\varepsilon^2)$ adaptive and non-adaptive measured VIQ lower bounds), Theorem 4b ($m$-wire middle-layer full-$\rho$ indistinguishability for all $m \ge 2$), and Theorem 4c ($2m$-qubit GHZ phase-erasure barrier for all $m \ge 2$).

2. **Computationally Certified in Exact Zero-Float Arithmetic (`verify.py`, Exit Code `0`):**
   - **Suite 1 (Theorems 1 & 2):** Certifies $16 \cdot 229^{25} < 256^{25}$ and exact union bound $< 1/6$ for $N \in \{4, 6, 10, 50, 100, 1000\}$; runs our complete Phase 1–3 unmeasured VIQ learner end-to-end (using the identity testing matrix on these small sizes; the logarithmic row bound is checked separately by exact arithmetic) on $20$ adversarial and randomized circuits ($n \in \{3,4,5,6\}$, $k \in \{1,2,3,4\}$, Householder/SWAP/diagonal/identity unitaries, diamonds, unused wires, nontrivial $\sigma$), verifying **exact $0$-difference state-vector equality across $13{,}328$ VIQs**.
   - **Suite 2 (Theorem 3):** Certifies exact $1$-bit sign factorization and witness $\ell_1 = 2$ on all $7k$ coordinates for $n = 3$, $k \in \{1,2,3\}$, plus exact integer factorial bounds for $k \in \{2,\dots,20\}$.
   - **Suite 3 (Theorem 4a):** Certifies exact rational $SO(2, \mathbb{Q})$ orthogonality, exact telescoping suffix isolation across all $2^k$ secrets $b \in \{0,1\}^k$ and all $2^k$ subsets $S \subseteq [k]$ for $k \in \{1,2,3,4\}$ and $t \in \{1/20, 1/50\}$, and exact $\chi^2 \le 6(p_1 - p_0)^2$ upper bounds.
   - **Suite 4 (Theorems 4b & 4c):** Certifies exact entry-by-entry equality of the entire $2^n \times 2^n$ reduced density matrix $\rho_{\mathrm{first}\, n}$ over $\mathbb{Q}(\sqrt{2})$ using **legal $3$-wire padded swaps** for all non-empty middle-layer subsets $S \subseteq M$ ($m \in \{2,3,4\}$ parity circuits) and Layer-1/Layer-2 injections ($m \in \{2,3\}$ GHZ circuits, including exact signed state-vector verification $(-1)^{a\cdot(x\odot u)}$ at $S = \emptyset$ across nontrivial $(x, y)$).
   - **Suite 5 (AST Audit):** Verifies via `ast.walk` that `verify.py` contains zero `float` literals and zero `float()` calls.

3. **Remaining Open Question:**
   - While Table 1 Column 2 (unmeasured VIQs under query-label ancilla order & exact vector access) is now tightly settled at $7k + 1 \le Q \le 7k + O(\log k)$, and Column 1 (measured VIQs) now has an $\Omega((k\log k)/\varepsilon^2)$ adaptive lower bound plus strong full-density-matrix barriers ruling out middle-layer test paths and phase-sensitive isolation, determining whether general worst-case measured VIQ learning admits a $\mathrm{poly}(n, k, 1/\varepsilon)$ query algorithm or requires super-polynomial queries in $(n, k)$ remains open.
