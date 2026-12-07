# Finite-Time Instance-Dependent Optimality for Stochastic Online Learning with Feedback Graphs: Separations, Proxy Failure, and Graph Characterizations

**Author:** Omar  
**Date:** 29 November 2026  
**Target Open Problem:** Teodor V. Marinov, Mehryar Mohri, and Julian Zimmert, *Open Problem: Finite-Time Instance Dependent Optimality for Stochastic Online Learning with Feedback Graphs*, COLT 2022, PMLR 178, pp. 5644–5649 ([PMLR](https://proceedings.mlr.press/v178/open-problem-marinov22a.html), [PDF](https://proceedings.mlr.press/v178/open-problem-marinov22a/open-problem-marinov22a.pdf)); companion paper *Stochastic Online Learning with Feedback Graphs: Finite-Time and Asymptotic Optimality*, NeurIPS 2022 / arXiv:2206.10022 ([PDF](https://cs.nyu.edu/~mohri/pub/sfg.pdf)).

---

## Abstract

We investigate the two open problems posed by Marinov, Mohri, and Zimmert (COLT 2022) on finite-time instance-dependent regret for stochastic online learning with undirected feedback graphs (with self-loops) and Gaussian rewards of variance $1/\sqrt{2}$:

1. **Stronger finite-time regret lower bound on planar low-treewidth graphs (Theorem 1).** We improve the $\tilde{\Omega}(K^{1/8})$ finite-time separation of Marinov, Mohri, and Zimmert (on non-planar reinforced wheels) to $\Omega(K^{1/4})$ against $B := c^* + 1/\Delta_{\min}$ and $\Omega(K^{1/4}/\ln T)$ against $B_T := c^* \ln T + 1/\Delta_{\min}$ on explicit **planar graphs** $G_{q,b}$ with $K = 2 + (1+b)q^4$ arms ($b \in \{1,2\}$): $G_{q,1}$ ($b = 1$) is series-parallel (**treewidth $2$**, with $\Delta_{\min} = \varepsilon$ on the base instance and $\Delta_{\min} = \delta$ on the alternatives), while $G_{q,2}$ ($b = 2$) is planar with **treewidth $3$** and achieves **identical** $\Delta_{\min} = \varepsilon = \lambda/(4q^5)$ across all $q^4 + 1$ instances. For arbitrary $\lambda \in (0, 1]$ and every horizon $T \ge T_0 = \lfloor q^{10}/(16\lambda^2) \rfloor$, every policy suffers $\mathrm{Reg}(T)/B_T = \Omega(K^{1/4}/\ln T)$ on a policy-dependent witness (yielding $\tilde{\Omega}(K^{1/4})$ at polynomial horizons $T = \mathrm{poly}(K)$), matched up to constants by a restricted upper bound at $T_0$.
2. **Sharp worst-case order of the phase-LP proxy $d^*$ (Theorem 2).** We prove that the companion paper's phase-LP proxy $d^*(G,\mu)$ satisfies $d^*(G,\mu)/B \le \sqrt{8\alpha(G)}$ for every graph $G$ and unique-optimum instance $\mu$, and that this square-root order is exact on subdivided stars $S_{q^2}^{(2)}$ (diameter-4 trees with $K = 2q^2+1$ vertices and $\alpha(G) = q^2+1$), where $d^*/B = q$ identically.
3. **$\tilde{\Omega}(\sqrt{K})$ pointwise separation between $d^*$ and achievable regret on subdivided stars (Theorem 3).** On the subdivided stars $S_m^{(2)}$ where $d^*/B = \sqrt{m} = \Theta(\sqrt{K})$ matches Theorem 2's universal bound $d^*/B \le \sqrt{8\alpha(G)}$ up to a constant, we design an explicit polynomial-time elimination algorithm $\mathcal{A}_{\mathrm{sub}}$ whose expected regret on every Gaussian instance $\mu \in [0,1]^K$ and every horizon $T \ge 1$ satisfies
   $$\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(T) \le O\!\left(c^*(\Delta, S_m^{(2)}) \ln(2KT)\log_2\!\left(\frac{12}{\Delta_{\min}}\right) + \frac{\ln(2KT)}{\Delta_{\min}}\right).$$
   Consequently, on the fixed subdivided-star instance $\mu$ of Theorem 2, $d^*(S_{q^2}^{(2)}, \mu)$ overstates $\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(T)$ by $\tilde{\Omega}(\sqrt{K})$ at polynomial horizons $T = \mathrm{poly}(K)$ (and by $\Theta(K)$ asymptotically at $T = q$, where $\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(q) \le \frac{1}{2} = O(1)$ while $d^* = \Theta(K)$), while leaving Marinov et al.'s nearby-instance lower bound (NeurIPS 2022, Lemma 6.1) intact. In particular, boundedness of $\rho(G) := \sup_\mu d^*(G,\mu)/B$ is **not necessary** for a graph family to admit uniform $\tilde{O}(c^* \ln T + 1/\Delta_{\min})$ regret (while sufficiency of bounded $\rho(G)$ without the additive $\gamma(G)K\ln K$ term in Marinov et al., Theorem 5.2, remains open).
4. **Graph-theoretic structure of the buffered proxy $\rho(G) := \sup_\mu d^*(G,\mu)/B$ (Theorem 4).** Distinguishing the literal unbuffered COLT §3.1 question ($d = O(c^*)$, resolved in Theorem 5(2)) from the buffered phase-LP proxy ratio $\rho(G) = \sup_\mu d^*(G,\mu)/(c^* + 1/\Delta_{\min})$ (matching NeurIPS 2022, Lemma 7.2, which only handled disjoint unions of generalized stars), we establish:
   - *(a) Hereditarity and chordal/split obstruction:* $\rho(H) \le \rho(G)$ for every induced subgraph $H$ of $G$ (with $|V(H)| \ge 2$, and convention $\rho(H) = 0$ for $|V(H)| \le 1$), and the split/chordal corona $K_m \circ K_1$ ($P_5$-free, $2K_2$-free, $C_4$-free, diameter 3) satisfies $\rho(K_m \circ K_1) > \sqrt{m} = \sqrt{K/2}$.
   - *(b) Complete cograph theorem ($P_4$-free graphs):* Every cograph $G$ satisfies $d^*(G,\mu) \le 8 c^*(G,\mu) + 4/\Delta_{\min} \le 8 B$.
   - *(c) Complete interval graph theorem:* Every interval graph $G$ satisfies $d^*(G,\mu) \le 320 B$.
   - *(d) Sharp maximum-degree bound:* Every graph $G$ with maximum degree $\Delta_{\max}(G)$ satisfies $d^*(G,\mu) \le 32(\Delta_{\max}(G) + 1) B$, and this linear dependence on $\Delta_{\max}(G)$ is sharp: on rooted $b$-ary trees $T_{b,d}$ ($b = 2^r \ge 4$, $d = r+2$, $\Delta_{\max} = b+1$), $\rho(T_{b,d}) \ge \frac{4b}{9 - 4/b} > \frac{4}{9}(\Delta_{\max}(G) - 1)$.
5. **Exact characterizations for literal quantifier and unbuffered readings (Theorem 5).** We completely characterize the admissible functions $d$ under the literal all-horizons quantifier order printed in Section 3 of the COLT 2022 note ("for every policy $\mathcal{A}$, there exists a single instance $\mu$ working for all $T \in \mathbb{N}$": exact threshold $d \le V$, via a finite minimax LP with a closed form for unlabeled gaps, together with a $K_2$ counterexample showing $V$ does not yield a matching additive-$V$ upper bound uniform in $\varepsilon$), and prove that the unbuffered bound $\mathrm{Reg}(T) \le C c^*(1+\ln T)$ holds for a fixed graph $G$ if and only if $G$ has no edges between distinct arms.

**Verification scope.** [verify.py](verify.py) (Python standard library only, exact `fractions.Fraction` arithmetic) deterministically checks finite instances of our LP1/LP2 certificates, combinatorial treewidth/$K_4$-minor witnesses, KL/Pinsker/TV inequalities, repaired $2^{2k}$-scaled hereditarity LP embeddings, good-event schedule/charging simulations of $\mathcal{A}_{\mathrm{sub}}$, exhaustive 74-graph ($n \le 4$) LP vertex enumerations, 173 enumerated first-round game cases (139 exact rational simplex solves plus 34 empty-$S_0$ edge cases handled directly), and integer-horizon unbuffered certificates (see Section 8 for the full itemized inventory). All universal statements over arbitrary $q, m, K, T$ and continuous $\mu \in [0,1]^K$, Gaussian concentration bounds, general-size structural proofs (Theorems 3, 4(2)–(4), and 5), and asymptotic/stochastic arguments are proved analytically in this manuscript.

---

## 1. Setup and Definitions

Let $G = (V, E)$ be a known undirected feedback graph on $V = [K]$ ($K \ge 2$) with a self-loop at every vertex. Write $N[i] := \{j \in [K] : (i,j) \in E\} \cup \{i\}$ for the closed neighborhood of $i$ and $N(i) := N[i] \setminus \{i\}$ for its open neighborhood. Write $\alpha(G)$ for the independence number of $G$ (computed ignoring self-loops) and $\Delta_{\max}(G) := \max_{i \in [K]} |N(i)|$ for the maximum non-loop degree (so $D := \max_{i \in [K]} |N[i]| = \Delta_{\max}(G) + 1$).

An instance $\mu \in [0,1]^K$ assigns to each arm $i \in [K]$ an independent Gaussian reward distribution $\mathcal{N}(\mu_i, \sigma^2)$ with known variance $\sigma^2 = 1/\sqrt{2}$ (as specified in COLT 2022, Section 2), with independent draws across rounds and across arms. Assume a unique optimal arm $i^* := \arg\max_{i \in [K]} \mu_i$ with mean $\mu^* = \mu_{i^*}$. Define the suboptimality gaps $\Delta_i := \mu^* - \mu_i \in [0,1]$ and minimum positive gap $\Delta_{\min} = \varepsilon_0 := \min\{\Delta_i : i \ne i^*\} > 0$. At each round $t \in [T]$, pulling arm $i_t$ yields reward $r_{t,i_t}$ and reveals $\{r_{t,j} : j \in N[i_t]\}$. The expected cumulative pseudo-regret is
$$\mathrm{Reg}(T) := \sum_{i=1}^K \Delta_i \,\mathbb{E}[N_i(T)],$$
where $N_i(T)$ is the number of pulls of arm $i$ in the first $T$ rounds.

The asymptotic lower-bound LP of Buccapatnam et al. (2014) and Marinov et al. (2022) is
$$c^*(\Delta, G) := \min_{x \in \mathbb{R}_+^K} \sum_{j=1}^K \Delta_j x_j \quad \text{s.t.} \quad \sum_{j \in N[i]} x_j \ge \frac{1}{\Delta_i^2} \quad \forall i \in [K] \setminus \{i^*\}. \tag{LP1}$$
Define the benchmark quantities
$$B := c^*(\Delta, G) + \frac{1}{\Delta_{\min}}, \qquad B_T := c^*(\Delta, G) \ln(T) + \frac{1}{\Delta_{\min}}.$$
For any real scale $t > 0$, define the active set $\Gamma(t) := \{i \in [K] : \Delta_i \le 2t\}$ and the clipped gap vector $\Delta^{(t)}_i := \max(t, \Delta_i)$. Specializing the phase LP of Marinov, Mohri, and Zimmert (NeurIPS 2022, Section 5 / Theorem 5.2; COLT 2022, Lemma 2) to the unique-optimum setting ($|I^*| = 1$) with explicit nonnegativity constraints $x \in \mathbb{R}_+^K$ yields
$$D_{\mathrm{LP2}}(G, \Delta, t) := \min_{x \in \mathbb{R}_+^K} \sum_{j=1}^K \max(t, \Delta_j) x_j \quad \text{s.t.} \quad \sum_{j \in N[i]} x_j \ge \frac{1}{t^2} \quad \forall i \in \Gamma(t). \tag{LP2}$$
Taking the maximum over the explicit integer dyadic phase range $s \in \mathbb{Z}_{\ge 0}$ with $2^{-s} \ge \Delta_{\min}$, the companion paper's phase-LP proxy is
$$d^*(G, \mu) := \max_{\substack{s \in \mathbb{Z}_{\ge 0} \\ 2^{-s} \ge \Delta_{\min}}} D_{\mathrm{LP2}}(G, \Delta, 2^{-s}),$$
and we denote its worst-case normalized ratio against the buffered benchmark $B = c^*(\Delta, G) + 1/\Delta_{\min}$ on a graph $G$ by
$$\rho(G) := \sup_{\substack{\mu \in [0,1]^K \\ \text{unique best arm}}} \frac{d^*(G, \mu)}{c^*(\Delta, G) + 1/\Delta_{\min}}$$
(with the convention $\rho(G) := 0$ whenever $|V(G)| \le 1$, where no suboptimal arm exists).

**Problem framing and quantifier distinctions.** Two distinctions in the COLT 2022 open-problem statement are central to what follows:
- *Unbuffered COLT §3.1 question ($d = O(c^*)$) vs. buffered proxy $\rho(G)$:* Section 3.1 of Marinov et al. (COLT 2022) asks for a necessary and sufficient condition on $G$ guaranteeing $d = O(c^*)$ without an additive $1/\Delta_{\min}$ buffer. Theorem 5(2) settles the literal unbuffered regret-bound reading $\mathrm{Reg}(T) \le C c^*(1 + \ln T)$ (it holds if and only if $G$ has no edges between distinct arms). By contrast, in the buffered regime—matching Marinov et al.'s NeurIPS 2022 Lemma 7.2, which proves $d^* \le c^* + |I^*|/\Delta_{\min}$—Theorem 4 investigates the buffered phase-LP proxy ratio $\rho(G) = \sup_\mu d^*(G,\mu)/(c^* + 1/\Delta_{\min})$.
- *Quantifier order in COLT §3:* The display in Section 3 of the COLT 2022 note asks for a single instance $\mu$ witnessing $\mathrm{Reg}(T)/(c^*\ln T + 1/\Delta_{\min}) \ge d(G,\Delta) \wedge T^\alpha$ simultaneously for all $\alpha > 0$ and all $T \in \mathbb{N}$ for a given policy $\mathcal{A}$. Theorem 5(1) characterizes this literal fixed-witness all-horizons quantifier order. By contrast, Theorem 1—like Marinov et al. (COLT 2022, Theorem 1; NeurIPS 2022, Theorem 4.1)—proves a per-horizon / prefix lower bound: for any fixed horizon $T \ge T_0$ and any policy $\mathcal{A}$, there exists a policy-dependent witness $\mu \in \mathcal{F}_{q,b,\lambda}$ (selected from $\mathcal{A}$'s first $T_0$ rounds) achieving $\mathrm{Reg}_{\mathcal{A},\mu}(T)/B_T(\mu) \ge \frac{q}{768\ln T}$.

All covering LPs above have the form $\min\{\langle c, x\rangle : x \ge 0,\; \sum_{j \in N[i]} x_j \ge b_i\ \forall i \in A\}$ with dual $\max\{\sum_{i \in A} b_i y_i : y \ge 0,\; \mathrm{supp}(y) \subseteq A,\; \sum_{i \in N[j] \cap A} y_i \le c_j\ \forall j \in [K]\}$. By weak duality, any feasible primal-dual pair $(x,y)$ certifies $\sum_{i \in A} b_i y_i \le \mathrm{OPT} \le \langle c, x\rangle$, with exact optimality whenever the two values match.

---

## 2. Theorem 1: Quarter-Power Finite-Time Separation on Planar Low-Treewidth Graphs

**Theorem 1.** *Let $q = 2^k$ ($k \ge 1$), $b \in \{1, 2\}$, and $\lambda \in (0, 1]$. There exists a known planar feedback graph $G_{q,b}$ with $K = 2 + (1+b)q^4$ vertices—specifically, a series-parallel graph of **treewidth $2$** when $b = 1$, and a planar graph of **treewidth $3$** when $b = 2$—and an explicit family $\mathcal{F}_{q,b,\lambda}$ of $q^4 + 1$ Gaussian instances in $[\frac{1}{4}, \frac{3}{4}]^K$ (each with unique optimal arm; when $b = 1$, $\Delta_{\min} = \varepsilon := \frac{\lambda}{4q^5}$ on the base instance and $\Delta_{\min} = \delta := \frac{\lambda}{4q^3}$ on the alternatives; when $b = 2$, every instance in $\mathcal{F}_{q,2,\lambda}$ shares the **identical** minimum positive gap $\Delta_{\min} = \varepsilon = \frac{\lambda}{4q^5}$) such that at horizon $T_0 := \lfloor q^{10}/(16\lambda^2) \rfloor$,*
$$\frac{q}{768} \;\le\; \inf_{\mathcal{A}} \max_{\mu \in \mathcal{F}_{q,b,\lambda}} \frac{\mathrm{Reg}_{\mathcal{A},\mu}(T_0)}{B(\mu)} \;\le\; \frac{q}{64}.$$
*Consequently, for every horizon $T \ge T_0$ (and arbitrary $\Delta_{\min} \le 1/(4q^5)$ when $b = 2$),*
$$\inf_{\mathcal{A}} \max_{\mu \in \mathcal{F}_{q,b,\lambda}} \frac{\mathrm{Reg}_{\mathcal{A},\mu}(T)}{B_T(\mu)} \;\ge\; \frac{q}{768 \ln T} \;=\; \Omega\!\left(\frac{K^{1/4}}{\ln T}\right).$$

*Remark.* Marinov et al. (NeurIPS 2022, Theorem 4.1; COLT 2022, Theorem 1) proved $\tilde{\Omega}(K^{1/8})$ on non-planar reinforced wheels of unbounded degree. Theorem 1 doubles the exponent to $K^{1/4}$, restricts $G$ to planar graphs of treewidth $2$ ($b = 1$, series-parallel) or treewidth $3$ ($b = 2$, with identical $\Delta_{\min} = \varepsilon$ across all $q^4 + 1$ instances), holds for all sufficiently small $\Delta_{\min}$, and is tight up to a constant factor on $\mathcal{F}_{q,b,\lambda}$ at $T_0$. As in Marinov et al. (Theorem 1), the lower bound holds for a policy-dependent witness $\mu \in \mathcal{F}_{q,b,\lambda}$ determined by the first-$T_0$ behavior of $\mathcal{A}$ (distinct from the single all-horizons witness quantifier analyzed in Theorem 5(1)), and the $\Omega(K^{1/4}/\ln T) = \tilde{\Omega}(K^{1/4})$ rate applies at polynomial horizons $T = \mathrm{poly}(K)$ with $T \ge T_0$ (while $1/\ln T$ decays as $T$ grows).

### Proof of Theorem 1

**Construction of $G_{q,b}$ and $\mathcal{F}_{q,b,\lambda}$.** Set $m := q^4$, $\delta := \frac{\lambda}{4q^3}$, $\varepsilon := \frac{\delta}{q^2} = \frac{\lambda}{4q^5}$, $h := q^3 \delta = \frac{\lambda}{4}$, and $\nu := \frac{1}{2}$. The vertex set consists of a root $r$, an expensive hub $H$, and $m$ branches; branch $i \in [m]$ has an intermediate vertex $u_i$ and a $b$-vertex clique $V_i$ ($|V_i| = b$). Edges (beyond self-loops) are: $(r, u_i)$ for all $i \in [m]$; $(u_i, v)$ and $(H, v)$ for all $i \in [m]$ and $v \in V_i$; and the internal clique edge inside $V_i$ when $b = 2$.

*Planarity and exact treewidth.* Place $r$ and $H$ on the vertical axis and embed each branch $i$ in its own disjoint horizontal strip between $r$ and $H$; when $b = 2$, $V_i$ forms two parallel two-edge paths from $u_i$ to $H$ with one cross-edge $(v_{i,1}, v_{i,2})$ between their middle vertices, which lies inside the strip without crossings. A tree decomposition has root bag $\{r, H\}$, attached bags $\{r, H, u_i\}$, and leaf bags $\{H, u_i\} \cup V_i$ (verifying vertex coverage, edge coverage, and the running-intersection property directly).
- When $b = 1$, every bag has size at most $3$ (width $\le 2$) and $G_{q,1}$ contains the $6$-cycle $r - u_1 - v_{1,1} - H - v_{2,1} - u_2 - r$, so $\mathrm{tw}(G_{q,1}) = 2$; equivalently, $G_{q,1}$ is series-parallel (repeatedly eliminating the degree-$2$ vertices $u_i$, then $v_{i,1}$, reduces $G_{q,1}$ to a single edge $\{r, H\}$).
- When $b = 2$, every bag has size at most $4$ (width $\le 3$), so $\mathrm{tw}(G_{q,2}) \le 3$. Conversely, since $m = q^4 \ge 16 \ge 2$, fix any two distinct branches $i \ne j$ and consider the four pairwise vertex-disjoint connected branch sets $\{u_i\}$, $\{v_{i,1}\}$, $\{v_{i,2}\}$, and $\{H, r, u_j, v_{j,1}\}$ (which is connected via the path $r - u_j - v_{j,1} - H$). Because $u_i$ is adjacent to $v_{i,1}$, $v_{i,2}$, and $r$; $v_{i,1}$ and $v_{i,2}$ are adjacent to each other and to $H$; these four branch sets form an explicit $K_4$ minor of $G_{q,2}$ on $\{u_i, H, v_{i,1}, v_{i,2}\}$ via the path $u_i - r - u_j - v_{j,1} - H$. Hence $\mathrm{tw}(G_{q,2}) = 3$.

*Instances.* In the **base instance** $\mu^{(0)}$, set $\mu^{(0)}_r = \nu$, $\mu^{(0)}_{u_i} = \nu - \varepsilon$, $\mu^{(0)}_v = \nu - \delta$ for $v \in V_i$, and $\mu^{(0)}_H = \nu - h$. For each $j \in [m]$, the **alternative instance** $\mu^{(j)}$ differs from $\mu^{(0)}$ only on $V_j$: raise its first vertex $v_{j,1}$ to $\nu + \delta$, and (if $b = 2$) raise $v_{j,2}$ to $\nu + \delta - \varepsilon$. Since $\lambda \in (0,1]$ and $q \ge 2$, every mean lies in $[\frac{1}{4}, \frac{5}{8}] \subset [0,1]$, every optimum is unique, $\varepsilon_0(\mu^{(0)}) = \varepsilon$, $\varepsilon_0(\mu^{(j)}) = \delta$ if $b=1$ and $\varepsilon$ if $b=2$, and on $\mu^{(j)}$ every arm outside $V_j$ has gap at least $\delta$.

**Exact LP1 benchmark certificates.**

*Base instance $\mu^{(0)}$.* Assign primal $x_r = 1/\varepsilon^2$, $x_{u_i} = 1/\delta^2$ for $i \ge 2$, $x_{u_1} = 1/\delta^2 - 1/h^2$, $x_{v_{1,1}} = 1/h^2$, and $0$ elsewhere. Since $h = q^3 \delta > \delta$, $x \ge 0$. Coverage: $r$ covers every $u_i$; $u_i$ covers $V_i$ ($i \ge 2$); $u_1$ and $v_{1,1}$ together give $1/\delta^2$ on $V_1$; $v_{1,1}$ gives $1/h^2$ on $H$. Dual: assign $y_{v_{i,1}} = \varepsilon$ for all $i \in [m]$, $y_H = \delta - \varepsilon$, and $0$ elsewhere. Column sums: $r$ sees $0$; each $u_i$ sees $\varepsilon$; each $v \in V_i$ sees $\varepsilon + (\delta - \varepsilon) = \delta$; and $H$ sees $m\varepsilon + (\delta - \varepsilon) = (q^2 + 1 - q^{-2})\delta \le q^3 \delta = h$ for $q \ge 2$. Matching primal and dual values prove
$$c^*(\mu^{(0)}) = \frac{m\varepsilon}{\delta^2} + \frac{\delta - \varepsilon}{h^2} = \frac{q^2}{\delta} + \frac{1 - q^{-2}}{q^6 \delta}.$$
Since $1/\varepsilon = q^2/\delta$ and $1/q^6 \le 1$, we have $B(\mu^{(0)}) = c^*(\mu^{(0)}) + 1/\varepsilon \le \frac{3q^2}{\delta}$.

*Alternative instance $\mu^{(j)}$.* Primal: $x_r = 1/\delta^2$, $x_H = 1/(4\delta^2)$, $x_{v_{j,1}} = 1/\varepsilon^2$ (zero cost), $0$ elsewhere. Here $v_{j,1}$ covers $V_j$, $u_j$, and $H$; $r$ covers every $u_i$ ($i \ne j$, gap $\delta+\varepsilon > \delta$); and $H$ covers every $v \in V_i$ ($i \ne j$, gap $2\delta$). Dual: $y_{v_{i,1}} = (h+\delta)/(m-1)$ for all $i \ne j$, $0$ elsewhere. Column $H$ sums to $h+\delta$; each $u_i$ ($i \ne j$) and $v \in V_i$ ($i \ne j$) sees $(h+\delta)/(m-1) = \frac{q^3+1}{q^4-1}\delta \le \delta < \delta+\varepsilon < 2\delta$ for $q \ge 2$; $r$ and $V_j \cup \{u_j\}$ see $0$. Thus
$$\frac{h+\delta}{4\delta^2} \;\le\; c^*(\mu^{(j)}) \;\le\; \frac{1}{\delta} + \frac{h+\delta}{4\delta^2}.$$
Using $1/\varepsilon_0(\mu^{(j)}) \le q^2/\delta$ and $1 + (q^3+1)/4 + q^2 \le q^3$ for all $q \ge 2$, we obtain
$$B(\mu^{(j)}) \;\le\; \frac{q^3}{\delta}.$$
(For completeness, the exact value of $c^*(\mu^{(j)})$ is certified in Section 7.)

**Change-of-measure lower bound.** Fix any policy $\mathcal{A}$ and set $T_0 := \lfloor m/(256\delta^2) \rfloor = \lfloor q^{10}/(16\lambda^2) \rfloor$. Since $m/(256\delta^2) = q^{10}/(16\lambda^2) \ge 64$, we have $\frac{63}{64}\frac{m}{256\delta^2} \le T_0 \le \frac{m}{256\delta^2}$. Let $\mathbb{P}_0, \mathbb{E}_0$ and $\mathbb{P}_j, \mathbb{E}_j$ denote transcript laws and expectations over the first $T_0$ rounds under $\mu^{(0)}$ and $\mu^{(j)}$.

*Case 1: $\mathbb{E}_0[N_H(T_0)] \ge \frac{1}{256\delta^2}$.* Then
$$\mathrm{Reg}_{\mathcal{A},\mu^{(0)}}(T_0) \;\ge\; h\,\mathbb{E}_0[N_H(T_0)] \;\ge\; \frac{h}{256\delta^2} = \frac{q^3}{256\delta} \;\ge\; \frac{q}{768} B(\mu^{(0)}).$$

*Case 2: $\mathbb{E}_0[N_H(T_0)] < \frac{1}{256\delta^2}$.* Let $O_j$ count total observations of vertices in $V_j$ over the $T_0$ rounds (summing over both vertices in $V_j$ if $b=2$). Every pull of $H$ contributes $bm$ to $\sum_{j=1}^m O_j$; every pull of $u_i$ or $v \in V_i$ contributes $b$; every pull of $r$ contributes $0$. Therefore $\sum_{j=1}^m O_j \le b(T_0 + m N_H(T_0))$, so by averaging there exists $j \in [m]$ with
$$\mathbb{E}_0[O_j] \;\le\; b\!\left(\frac{T_0}{m} + \mathbb{E}_0[N_H(T_0)]\right) \;\le\; b\!\left(\frac{1}{256\delta^2} + \frac{1}{256\delta^2}\right) = \frac{b}{128\delta^2}.$$
Because $\mathcal{A}$ uses identical conditional action distributions under $\mathbb{P}_0$ and $\mathbb{P}_j$, chain-rule KL decomposition cancels the policy kernels. Each Gaussian coordinate has variance $\sigma^2 = 1/\sqrt{2} \ge 1/2$, and $\mu^{(j)}$ differs from $\mu^{(0)}$ only on $V_j$ with shifts $|s| \le 2\delta$, contributing at most $s^2/(2\sigma^2) \le 4\delta^2$ per observation. By independence across coordinates and rounds,
$$\mathrm{KL}(\mathbb{P}_0 \,\|\, \mathbb{P}_j) \;\le\; 4\delta^2 \,\mathbb{E}_0[O_j] \;\le\; \frac{b}{32} \;\le\; \frac{1}{16}.$$
By Pinsker's inequality, $\mathrm{TV}(\mathbb{P}_0, \mathbb{P}_j)^2 \le \mathrm{KL}(\mathbb{P}_0 \,\|\, \mathbb{P}_j)/2 \le \frac{1}{32} < \left(\frac{3}{16}\right)^2$, so $\mathrm{TV}(\mathbb{P}_0, \mathbb{P}_j) < \frac{3}{16}$. Let $N_{V_j}$ be the number of pulls inside $V_j$ in $T_0$ rounds. Pathwise $N_{V_j} \le O_j$ (by self-loops) and $N_{V_j}/T_0 \in [0,1]$, so
$$\frac{\mathbb{E}_j[N_{V_j}]}{T_0} \;\le\; \frac{\mathbb{E}_0[O_j]}{T_0} + \frac{3}{16} \;\le\; \frac{b/(128\delta^2)}{(63/64)\, m/(256\delta^2)} + \frac{3}{16} \;=\; \frac{128 b}{63 m} + \frac{3}{16} \;\le\; \frac{16}{63} + \frac{3}{16} \;=\; \frac{445}{1008} \;<\; \frac{1}{2}$$
(using $b \le 2$ and $m = q^4 \ge 16$). Hence $\mathbb{E}_j[T_0 - N_{V_j}] \ge T_0/2$. Since every arm outside $V_j$ has gap at least $\delta$ under $\mu^{(j)}$,
$$\mathrm{Reg}_{\mathcal{A},\mu^{(j)}}(T_0) \;\ge\; \frac{\delta T_0}{2} \;\ge\; \frac{63}{64} \cdot \frac{m}{512\delta} = \frac{63}{64} \cdot \frac{q^4}{512\delta} \;\ge\; \frac{q}{521} B(\mu^{(j)}) \;>\; \frac{q}{768} B(\mu^{(j)}).$$

**Matching upper bound on $\mathcal{F}_{q,b,\lambda}$ and arbitrary $T \ge T_0$.** The policy that always plays $r$ incurs regret $0$ on $\mu^{(0)}$ and $\delta T_0 \le \frac{q^4}{256\delta} = \frac{q}{64}\frac{h}{4\delta^2} \le \frac{q}{64} c^*(\mu^{(j)}) \le \frac{q}{64} B(\mu^{(j)})$ on every $\mu^{(j)}$. Finally, for any fixed horizon $T \ge T_0$ and any policy $\mathcal{A}$, applying the $T_0$-round lower bound to the $T_0$-round prefix of $\mathcal{A}$ yields a policy-dependent witness $\mu \in \mathcal{F}_{q,b,\lambda}$ satisfying $\mathrm{Reg}_{\mathcal{A},\mu}(T) \ge \mathrm{Reg}_{\mathcal{A},\mu}(T_0) \ge \frac{q}{768} B(\mu)$. Since $T \ge T_0 \ge 64 > e$ implies $\ln T \ge 1$ and $B_T(\mu) \le (\ln T) B(\mu)$, we obtain $\mathrm{Reg}_{\mathcal{A},\mu}(T)/B_T(\mu) \ge \frac{q}{768 \ln T}$, giving the $\Omega(K^{1/4}/\ln T) = \tilde{\Omega}(K^{1/4})$ rate at polynomial horizons $T = \mathrm{poly}(K)$ (with $1/\ln T$ decaying as $T$ grows). $\square$

---

## 3. Theorem 2: Sharp Worst-Case Order of the Phase-LP Proxy $d^*$

**Theorem 2.** *For every undirected feedback graph $G$ with self-loops and every unique-optimum instance $\mu \in [0,1]^K$,*
$$\frac{d^*(G, \mu)}{B} \;\le\; \sqrt{8\alpha(G)}.$$
*Conversely, for every $q = 2^k \ge 2$, the subdivided star $S_{q^2}^{(2)}$ (a tree of diameter $4$ with $K = 2q^2+1$ vertices and $\alpha(S_{q^2}^{(2)}) = q^2+1$) admits a rational instance $\mu$ with unique optimum satisfying*
$$\frac{d^*(S_{q^2}^{(2)}, \mu)}{B} \;=\; q \;=\; \sqrt{\alpha(G) - 1}.$$

### Proof of Theorem 2

**Upper bound.** Fix any real $t \ge \varepsilon_0$ and let $x^*$ be optimal for LP1.
1. Define $x'_{i^*} := 1/t^2$ and $x'_j := 4 x^*_j$ for $j \ne i^*$. Every $i \in \Gamma(t) \cap N[i^*]$ is covered by $x'_{i^*} = 1/t^2$. Every $i \in \Gamma(t) \setminus N[i^*]$ satisfies $i \ne i^*$ and $i^* \notin N[i]$, so $\sum_{j \in N[i]} x'_j = 4 \sum_{j \in N[i]} x^*_j \ge 4/\Delta_i^2 \ge 1/t^2$ (since $\Delta_i \le 2t$). Because $\max(t, \Delta_j) \le (t/\varepsilon_0) \Delta_j$ for every $j \ne i^*$ (as $t \ge \varepsilon_0$),
   $$D_{\mathrm{LP2}}(G, \Delta, t) \;\le\; \frac{1}{t} + 4 \frac{t}{\varepsilon_0} c^*.$$
2. Let $I \subseteq \Gamma(t)$ be a maximal independent set of $G[\Gamma(t)]$. Then $|I| \le \alpha(G)$ and $\bigcup_{j \in I} N[j] \supseteq \Gamma(t)$. Placing $1/t^2$ on each $j \in I$ (where $\max(t, \Delta_j) \le 2t$) yields
   $$D_{\mathrm{LP2}}(G, \Delta, t) \;\le\; \frac{2\alpha(G)}{t}.$$
Set $u := t/\varepsilon_0 \ge 1$. Dividing both bounds by $B = c^* + 1/\varepsilon_0$ gives
$$\frac{D_{\mathrm{LP2}}(G, \Delta, t)}{B} \;\le\; \min\!\left(4u,\; \frac{2\alpha(G)}{u}\right) \;\le\; \sqrt{8\alpha(G)}.$$

**Tight lower bound on $S_{q^2}^{(2)}$.** Let $m = q^2$, $t_0 = 1/4$, $\varepsilon = 2t_0/q = 1/(2q)$. The subdivided star $S_m^{(2)}$ has root $r$, intermediates $u_1, \dots, u_m$ adjacent to $r$, and leaves $v_1, \dots, v_m$ with $v_i$ adjacent only to $u_i$. Set gaps $\Delta_r = 0$, $\Delta_{u_i} = \varepsilon$, $\Delta_{v_i} = 2t_0 = 1/2$, realized by means $\mu_a = \frac{1}{2} - \Delta_a \in [0, \frac{1}{2}] \subset [0, 1]$ (giving $1/2$ headroom below $1$).
- *LP1:* Primal $x_r = 1/\varepsilon^2$, $x_{u_i} = 1/(2t_0)^2$; dual $y_{v_i} = \varepsilon$. Matching values give $c^* = m\varepsilon/(4t_0^2) = 1/\varepsilon$, so $B = 2/\varepsilon = 4q$.
- *LP2:* For $t = 2^{-s} \ge t_0$, all vertices are active; primal $x_{u_i} = 1/t^2$ and dual $y_{v_i} = t$ (whose closed neighborhoods $\{u_i, v_i\}$ are pairwise disjoint) match at $D_{\mathrm{LP2}}(t) = m/t$. For $\varepsilon \le t < t_0$, $\Gamma(t) = \{r, u_1, \dots, u_m\}$; primal $x_r = 1/t^2$ and dual $y_r = t$ match at $1/t$. Thus $d^* = m/t_0 = 4q^2$, so $d^*/B = q$. Finally, $\{r, v_1, \dots, v_m\}$ is an independent set of size $m+1$, and at most one vertex from each edge $\{u_i, v_i\}$ can lie in any independent set, so $\alpha(S_m^{(2)}) = m+1$. $\square$

---

## 4. Theorem 3: $\tilde{\Omega}(\sqrt{K})$ Pointwise Separation Between $d^*$ and Achievable Regret on Subdivided Stars

Theorem 2 shows that on subdivided stars $S_{q^2}^{(2)}$, $d^*(S_{q^2}^{(2)}, \mu)/B = q = \Theta(\sqrt{K})$, matching Theorem 2's universal upper bound $d^*/B \le \sqrt{8\alpha(G)}$ up to a constant factor. We now prove that this $\sqrt{K}$ blowup of $d^*(S_{q^2}^{(2)}, \mu)$ does not prevent uniform $\tilde{O}(B_T)$ regret on $S_m^{(2)}$ by constructing an explicit polynomial-time algorithm $\mathcal{A}_{\mathrm{sub}}$ on $S_m^{(2)}$ that achieves $\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(T) = \tilde{O}(B_T)$ uniformly for all $\mu \in [0,1]^K$ and all $T \ge 1$.

**Theorem 3.** *For every $m \ge 1$, there exists an explicit polynomial-time algorithm $\mathcal{A}_{\mathrm{sub}}$ on the subdivided star $S_m^{(2)}$ ($K = 2m+1$ arms) such that for every Gaussian instance $\mu \in [0,1]^K$ with unique optimal arm and every horizon $T \ge 1$,*
$$\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}}, \mu}(T) \;\le\; O\!\left( c^*(\Delta, S_m^{(2)}) \,\ln(2KT) \log_2\!\left(\frac{12}{\Delta_{\min}}\right) + \frac{\ln(2KT)}{\Delta_{\min}} \right).$$
*In particular, on the shifted-mean instance of Theorem 2 ($S_{q^2}^{(2)}$, $\mu_a = \frac{1}{2} - \Delta_a \in [0, \frac{1}{2}]$, $\Delta_{\min} = 1/(2q)$), where $d^*/B = q = \Theta(\sqrt{K})$ matches Theorem 2's universal bound up to a constant:*
- *at any polynomial horizon $T = \mathrm{poly}(K)$,*
  $$\frac{d^*(S_{q^2}^{(2)}, \mu)}{\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(T)} \;=\; \Omega\!\left(\frac{\sqrt{K}}{\ln^2 K}\right),$$
  *yielding an $\tilde{\Omega}(\sqrt{K})$ lower separation between $d^*(S_{q^2}^{(2)}, \mu)$ and $\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(T)$;*
- *at $T = q$, Phase 0 of $\mathcal{A}_{\mathrm{sub}}$ pulls only $r$ (gap $0$) and $u_i$ (gap $1/(2q)$) throughout all $q$ rounds (for large $q$, where $N_0 < q < (m+1)N_0$), giving $\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(q) = (q - N_0)/(2q) \to \frac{1}{2}$ while $d^* = 4q^2 = \Theta(K)$ (an asymptotic $\Theta(K)$ ratio against $\mathcal{A}_{\mathrm{sub}}$).*

*Remark (Headroom, quantifiers, and graph-class implication).* Shifting the optimal mean to $\frac{1}{2}$ (so $\mu_a \in [0, \frac{1}{2}]$) leaves all gaps, $c^*$, and $d^*$ invariant while satisfying the headroom assumption of Marinov et al. (NeurIPS 2022, Lemma 6.1). Note carefully the quantifier distinction: Marinov et al.'s Lemma 6.1 lower bound applies to a *nearby witness instance* rather than necessarily the fixed base instance $\mu$ itself. Raising one intermediate arm's mean by $\frac{1}{2}$ stays inside their neighborhood and makes that intermediate arm uniquely optimal; on that altered instance at $T = K^2$, Phase 0 of $\mathcal{A}_{\mathrm{sub}}$ alone incurs $\Theta(K \ln K)$ regret against the base proxy value $d^*(\mu) = 4q^2$. Thus Theorem 3's pointwise uniform upper bound leaves Lemma 6.1 intact while showing that on the fixed instance $\mu$, $d^*(S_{q^2}^{(2)}, \mu)$ overstates $\mathrm{Reg}_{\mathcal{A}_{\mathrm{sub}},\mu}(T)$ by $\tilde{\Omega}(\sqrt{K})$ at polynomial horizons. Finally, Theorem 3 establishes that boundedness of $\rho(G) = \sup_\mu d^*(G,\mu)/B$ is **not necessary** for a graph family to admit uniform $\tilde{O}(c^*\ln T + 1/\Delta_{\min})$ regret; conversely, because Marinov et al.'s general upper bound (NeurIPS 2022, Theorem 5.2) retains an additive $\gamma(G)K\ln K$ term, whether bounded $\rho(G)$ is *sufficient* without that additive term remains open.

### Proof of Theorem 3

**Algorithm $\mathcal{A}_{\mathrm{sub}}$ (for known horizon $T \ge 1$).** Maintain observation counts $n_a$ and empirical means $\hat{\mu}_a$ for every arm $a \in V = \{r, u_1, \dots, u_m, v_1, \dots, v_m\}$, with confidence radius $b_a := \sqrt{\frac{8\sigma^2 \ln(2KT)}{n_a}}$ ($\sigma^2 = 1/\sqrt{2}$). Whenever a pull schedule reaches round $T$, the algorithm terminates immediately.
- **Phase $0$:** Set $N_0 := \lceil 32\sigma^2 \ln(2KT) \rceil$. Pull $r$ for $N_0$ rounds, then pull each $u_i$ ($i \in [m]$) for $N_0$ rounds. Initialize $\hat{\Gamma}_0 := V$.
- **Phase $s = 1, 2, \dots$** ($\Delta_s := 2^{-s}$, $N_s := \lceil 32\sigma^2 \ln(2KT)/\Delta_s^2 \rceil$):
  1. Using current estimates $(\hat{\mu}_a, b_a)$, set $M_s := \max_{a \in V}(\hat{\mu}_a - b_a)$ and $\hat{\Delta}_a^{\mathrm{LCB}} := \max(0, M_s - (\hat{\mu}_a + b_a))$. Update
     $$\hat{\Gamma}_s := \{a \in \hat{\Gamma}_{s-1} : \hat{\Delta}_a^{\mathrm{LCB}} \le 8\Delta_s\}.$$
     (If $\hat{\Gamma}_s = \emptyset$, set $\hat{\Gamma}_s := \{\arg\max_a \hat{\mu}_a\}$.)
  2. If $|\hat{\Gamma}_s| = 1$, play the unique arm in $\hat{\Gamma}_s$ for all remaining rounds until $T$.
  3. Otherwise, define $V_s := \{i \in [m] : v_i \in \hat{\Gamma}_s\}$ and $W_s := \{i \in [m] : u_i \in \hat{\Gamma}_s \text{ and } v_i \notin \hat{\Gamma}_s\}$.
     - **Rule A (branch coverage for $V_s$):** For each $i \in V_s$, if $\hat{\mu}_{u_i} + b_{u_i} \ge \hat{\mu}_{v_i} - b_{v_i}$, pull $u_i$ for $N_s$ rounds; otherwise pull $v_i$ for $N_s$ rounds.
     - **Rule B (star coverage for $W_s$ and $r$):** If $r \in \hat{\Gamma}_s$, pull $r$ for $N_s$ rounds. Otherwise, if $W_s \ne \emptyset$: if $\hat{\Delta}_r^{\mathrm{LCB}} \le 12 |W_s| \Delta_s$, pull $r$ for $N_s$ rounds; else pull each $u_i$ ($i \in W_s$) for $N_s$ rounds.

**Step 1: Good concentration event and invariants.** Using the standard pre-sampled i.i.d. reward tape per arm, define
$$\mathcal{E} := \left\{\forall a \in V,\ \forall n \in [T] : |\hat{\mu}_{a,(n)} - \mu_a| \le \sqrt{\frac{8\sigma^2 \ln(2KT)}{n}}\right\}.$$
By the Gaussian tail bound $\mathbb{P}(|\bar{X}_n - \mu| > \eta) \le 2 e^{-n\eta^2/(2\sigma^2)}$ and a union bound over $KT$ pairs, $\mathbb{P}(\mathcal{E}^c) \le 2KT (2KT)^{-4} \le T^{-2}$, contributing at most $T \cdot T^{-2} \le 1$ to expected regret.

Assume $\mathcal{E}$ holds throughout the remainder of the proof. By Phase 0, every arm starts Phase 1 with $n_a \ge N_0$, so $b_a \le \Delta_0/2 = 1/2$. Moreover, in every completed Phase $s \ge 1$, every arm in $\hat{\Gamma}_s$ is observed at least $N_s$ times: Rule A pulls $u_i$ or $v_i$ (both observe $\{u_i, v_i\}$) for every $i \in V_s$; Rule B pulls $r$ (observing $\{r, u_1, \dots, u_m\}$) whenever $r \in \hat{\Gamma}_s$ or when $r$ is chosen for $W_s$, and pulls each $u_i$ ($i \in W_s$) otherwise. Therefore, at the start of every Phase $s \ge 1$, every $a \in \hat{\Gamma}_{s-1}$ satisfies $b_a \le \Delta_{s-1}/2 = \Delta_s$.

On $\mathcal{E}$, we have $M_s \le \mu_{i^*}$ and $\hat{\mu}_a + b_a \ge \mu_a$, so $\hat{\Delta}_a^{\mathrm{LCB}} \le \Delta_a$ for all $a \in V$. In particular $\hat{\Delta}_{i^*}^{\mathrm{LCB}} = 0$, so by induction $i^* \in \hat{\Gamma}_s$ for all $s \ge 0$, and hence $b_{i^*} \le \Delta_s$ at the start of Phase $s$. Furthermore, $M_s \ge \hat{\mu}_{i^*} - b_{i^*} \ge \mu_{i^*} - 2 b_{i^*}$ and $\hat{\mu}_a + b_a \le \mu_a + 2 b_a$, giving
$$\Delta_a - 2(b_{i^*} + b_a) \;\le\; \hat{\Delta}_a^{\mathrm{LCB}} \;\le\; \Delta_a.$$
This yields three consequences at the start of every Phase $s \ge 1$:
1. *(Active arms):* Every $a \in \hat{\Gamma}_s$ satisfies $\Delta_a \le \hat{\Delta}_a^{\mathrm{LCB}} + 2(b_{i^*} + b_a) \le 8\Delta_s + 4\Delta_s = 12\Delta_s$.
2. *(Eliminated arms):* If $a \notin \hat{\Gamma}_s$, let $s_a \le s$ be the phase in which $a$ left $\hat{\Gamma}$. Since $a \in \hat{\Gamma}_{s_a - 1}$, we had $b_a, b_{i^*} \le \Delta_{s_a}$ and $\Delta_a \ge \hat{\Delta}_a^{\mathrm{LCB}}(s_a) > 8\Delta_{s_a} \ge 8\Delta_s$. Because $b_a$ and $b_{i^*}$ are nonincreasing, at Phase $s$ we have $b_a < \Delta_a/8$ and $b_{i^*} < \Delta_a/8$, so
   $$\frac{1}{2}\Delta_a \;<\; \Delta_a - 2(b_{i^*} + b_a) \;\le\; \hat{\Delta}_a^{\mathrm{LCB}}(s) \;\le\; \Delta_a.$$
3. *(Termination of regret-incurring phases):* Whenever $\Delta_s < \Delta_{\min}/12$, every $a \ne i^*$ has $\Delta_a > 12\Delta_s$, so $\hat{\Gamma}_s = \{i^*\}$ and the algorithm plays $i^*$ thereafter with zero regret. Thus only phases $s$ with $\Delta_s \ge \Delta_{\min}/12$ (at most $S_{\max} := \lceil \log_2(12/\Delta_{\min}) \rceil$ phases) can incur positive regret.

**Step 2: Phase 0 regret.** For every branch $i \in [m]$ with $i^* \notin \{u_i, v_i\}$, the leaf $v_i$ is suboptimal with $N[v_i] = \{u_i, v_i\}$, so any feasible LP1 solution $x$ satisfies $x_{u_i} + x_{v_i} \ge 1/\Delta_{v_i}^2$. Because the pairs $\{u_i, v_i\}$ are pairwise disjoint,
$$c^*(\Delta, S_m^{(2)}) \;\ge\; \sum_{\substack{i \in [m] \\ i^* \notin \{u_i, v_i\}}} c^*_i, \qquad c^*_i := \frac{\min(\Delta_{u_i}, \Delta_{v_i})}{\Delta_{v_i}^2}.$$
For any $a, b \in (0, 1]$, we have $\min(a,b)/b^2 \ge a$: if $a \le b$ then $a/b^2 \ge a$, and if $a > b$ then $1/b \ge 1 \ge a$. Since $i^* \in \{u_i, v_i\}$ for at most one $i$ (where $\Delta_{u_i} \le 1$) and $\Delta_r \le 1$,
$$\Delta_r + \sum_{i=1}^m \Delta_{u_i} \;\le\; c^* + 2 \;\le\; c^* + \frac{2}{\Delta_{\min}}.$$
Hence Phase 0 incurs regret at most $N_0(c^* + 2/\Delta_{\min}) = O((c^* + 1/\Delta_{\min})\ln(2KT))$ (even if $T$ ends mid-Phase 0).

**Step 3: Rule A regret across all phases.** Fix a branch $i \in [m]$ and consider all phases $s \ge 1$ with $i \in V_s$ (so $\Delta_{v_i} \le 12\Delta_s$ and $b_{v_i} \le \Delta_s$).
- *If $u_i = i^*$:* On $\mathcal{E}$, $\hat{\mu}_{u_i} + b_{u_i} \ge \mu_{u_i} > \mu_{v_i} \ge \hat{\mu}_{v_i} - b_{v_i}$, so Rule A pulls $u_i = i^*$ with regret $0$.
- *If $v_i = i^*$* (at most one branch): Pulling $v_i$ costs $0$. If Rule A pulls $u_i$, then $\hat{\mu}_{u_i} + b_{u_i} \ge \hat{\mu}_{v_i} - b_{v_i}$ implies $\Delta_{u_i} \le 2(b_{u_i} + b_{v_i}) \le 2(\max(\Delta_s, \Delta_{u_i}/8) + \Delta_s)$, whence $\Delta_{u_i} \le 4\Delta_s$. Summing $4\Delta_s N_s$ over $s \le S_{\max}$ (geometric in $1/\Delta_s$) gives $O(\ln(2KT)/\Delta_{\min})$.
- *If $i^* \notin \{u_i, v_i\}$:* Let $s_{\max}(i)$ be the last phase with $i \in V_s$; then $\Delta_{s_{\max}(i)} \ge \Delta_{v_i}/12$.
  - If $\Delta_{u_i} \le \Delta_{v_i}$: on $\mathcal{E}$, $\hat{\mu}_{u_i} + b_{u_i} \ge \mu_{u_i} \ge \mu_{v_i} \ge \hat{\mu}_{v_i} - b_{v_i}$, so Rule A always pulls $u_i$. Summing geometrically over $s \le s_{\max}(i)$ yields
    $$\sum_{s=1}^{s_{\max}(i)} \Delta_{u_i} N_s \;\le\; O(\ln(2KT)) \frac{\Delta_{u_i}}{\Delta_{s_{\max}(i)}^2} \;\le\; O(\ln(2KT)) \frac{144\Delta_{u_i}}{\Delta_{v_i}^2} = O(c^*_i \ln(2KT)).$$
  - If $\Delta_{u_i} > \Delta_{v_i}$: pulling $v_i$ incurs $\Delta_{v_i} N_s \le 12\Delta_s N_s$. If Rule A pulls $u_i$, then $\Delta_{u_i} - \Delta_{v_i} \le 2(b_{u_i} + b_{v_i}) \le 2(\max(\Delta_s, \Delta_{u_i}/8) + \Delta_s)$, which gives $\frac{3}{4}\Delta_{u_i} \le \Delta_{v_i} + 4\Delta_s \le 16\Delta_s$, so $\Delta_{u_i} \le 22\Delta_s$. Summing $22\Delta_s N_s$ geometrically over $s \le s_{\max}(i)$ gives
    $$\sum_{s=1}^{s_{\max}(i)} 22\Delta_s N_s \;\le\; O(\ln(2KT)) \frac{1}{\Delta_{s_{\max}(i)}} \;\le\; O(\ln(2KT)) \frac{12}{\Delta_{v_i}} = O(c^*_i \ln(2KT)).$$
Summing over all $i \in [m]$ bounds total Rule A regret by $O(c^* \ln(2KT) + \ln(2KT)/\Delta_{\min})$.

**Step 4: Rule B regret across all phases.** Fix Phase $s \le S_{\max}$.
- *If $r \in \hat{\Gamma}_s$:* Rule B pulls $r$ for $N_s$ rounds at regret $\Delta_r N_s \le 12\Delta_s N_s$. Summing over $s \le S_{\max}$ gives $O(\ln(2KT)/\Delta_{\min})$.
- *If $r \notin \hat{\Gamma}_s$ and $W_s \ne \emptyset$:* By Invariant 2, $\frac{1}{2}\Delta_r \le \hat{\Delta}_r^{\mathrm{LCB}} \le \Delta_r$.
  - If Rule B pulls $r$: regret is $\Delta_r N_s \le 2\hat{\Delta}_r^{\mathrm{LCB}} N_s \le 24\min(\Delta_r, |W_s|\Delta_s) N_s$.
  - If Rule B pulls each $u_i$ ($i \in W_s$): since every $u_i \in \hat{\Gamma}_s$ has $\Delta_{u_i} \le 12\Delta_s$ and $12|W_s|\Delta_s < \hat{\Delta}_r^{\mathrm{LCB}} \le \Delta_r$, regret is $\sum_{i \in W_s} \Delta_{u_i} N_s \le 12 |W_s|\Delta_s N_s = 12\min(\Delta_r, |W_s|\Delta_s) N_s$.
  In both cases, Phase $s$ Rule B regret is at most $24 \min(\Delta_r/\Delta_s^2, |W_s|/\Delta_s) \cdot \Delta_s^2 N_s$.

  We bound $\min(\Delta_r/\Delta_s^2, |W_s|/\Delta_s)$ via an optimal LP1 solution $x^*$. Let $W'_s := \{i \in W_s : i^* \notin \{u_i, v_i\}\}$, so $|W'_s| \ge |W_s| - 1$. If $x^*_r \ge 1/(288\Delta_s^2)$, then $c^* \ge \Delta_r x^*_r \ge \Delta_r/(288\Delta_s^2)$. Otherwise $x^*_r < 1/(288\Delta_s^2)$; then for every $i \in W'_s$, since $0 < \Delta_{u_i} \le 12\Delta_s$ and $N[u_i] = \{r, u_i, v_i\}$, we have $x^*_{u_i} + x^*_{v_i} \ge 1/\Delta_{u_i}^2 - 1/(288\Delta_s^2) \ge 1/(2\Delta_{u_i}^2)$. Moreover $v_i \notin \hat{\Gamma}_s$ implies $\Delta_{v_i} > 8\Delta_s$. Hence:
  - if $\Delta_{u_i} \le \Delta_{v_i}$, then $\min(\Delta_{u_i}, \Delta_{v_i})/(2\Delta_{u_i}^2) = 1/(2\Delta_{u_i}) \ge 1/(24\Delta_s)$;
  - if $\Delta_{u_i} > \Delta_{v_i}$, then $\Delta_{v_i}/(2\Delta_{u_i}^2) > 8\Delta_s / (2 \cdot 144\Delta_s^2) = 1/(36\Delta_s)$.
  Summing over the pairwise disjoint pairs $\{u_i, v_i\}$ ($i \in W'_s$) gives $c^* \ge (|W_s| - 1)/(36\Delta_s)$. Therefore, in all cases,
  $$\min\!\left(\frac{\Delta_r}{\Delta_s^2},\; \frac{|W_s|}{\Delta_s}\right) \;\le\; 288 c^* + \frac{1}{\Delta_s}.$$
  Summing over $s \le S_{\max} = \lceil \log_2(12/\Delta_{\min}) \rceil$ bounds total Rule B regret by $O(c^* \ln(2KT) \log_2(12/\Delta_{\min}) + \ln(2KT)/\Delta_{\min})$.

Combining Steps 1–4 proves Theorem 3. $\square$

---

## 5. Theorem 4: Graph-Theoretic Structure of $\rho(G) = \sup_\mu d^*(G,\mu)/B$

We now investigate the buffered phase-LP proxy analogue of Open Problem 2 (COLT 2022, Section 3.1; NeurIPS 2022, Section 8): characterizing which graphs $G$ guarantee $d^*(G, \mu) = O(c^*(G,\mu) + 1/\Delta_{\min})$ with a universal constant. (As noted in Section 1, the literal *unbuffered* question $d = O(c^*)$ of COLT §3.1 is resolved separately in Theorem 5(2); Theorem 4 studies the *buffered* proxy ratio $\rho(G) = \sup_\mu d^*(G,\mu)/(c^* + 1/\Delta_{\min})$, matching Marinov et al., NeurIPS 2022, Lemma 7.2, which previously established $d^* \le c^* + |I^*|/\Delta_{\min}$ only when the twin-quotient $C(G)$ has no path of length $\ge 3$, i.e., disjoint unions of generalized stars.)

**Theorem 4.** *Let $\rho(G) := \sup_{\mu} d^*(G,\mu)/(c^*(\Delta,G) + 1/\Delta_{\min})$ over all unique-optimum instances $\mu \in [0,1]^K$ (with convention $\rho(G) := 0$ when $|V(G)| \le 1$).*
1. **(Hereditarity and split/chordal obstruction.)** *If $H$ is an induced subgraph of $G$ (with $|V(H)| \ge 2$, or trivially for $|V(H)| \le 1$ under $\rho(H) = 0$), then $\rho(H) \le \rho(G)$. For every $q \ge 2$ and $m = q^2$, the corona $K_m \circ K_1$ ($K = 2m$ vertices; a split, chordal, $P_5$-free, $2K_2$-free, $C_4$-free graph of diameter $3$) satisfies*
   $$\rho(K_m \circ K_1) \;\ge\; \frac{q}{1 - 1/(2q^2)} \;>\; \sqrt{m} \;=\; \sqrt{\frac{K}{2}}.$$
2. **(Complete cograph theorem.)** *For every $P_4$-free graph (cograph) $G$ and every unique-optimum instance $\mu$,*
   $$d^*(G, \mu) \;\le\; 8 c^*(\Delta, G) + \frac{4}{\Delta_{\min}} \;\le\; 8 B, \qquad \text{i.e., } \rho(G) \le 8.$$
3. **(Complete interval graph theorem.)** *For every interval graph $G$ and every unique-optimum instance $\mu$,*
   $$d^*(G, \mu) \;\le\; 320 B, \qquad \text{i.e., } \rho(G) \le 320.$$
4. **(Sharp maximum-degree theorem.)** *For every graph $G$ with maximum degree $\Delta_{\max}(G)$ ($D := \Delta_{\max}(G) + 1$),*
   $$\rho(G) \;\le\; 32(\Delta_{\max}(G) + 1).$$
   *Moreover, this linear dependence on $\Delta_{\max}(G)$ is sharp up to a universal constant: for every $b = 2^r \ge 4$ and $d = r + 2$, the rooted $b$-ary tree $T_{b,d}$ (which has $\Delta_{\max}(T_{b,d}) = b + 1$) satisfies*
   $$\rho(T_{b,d}) \;\ge\; \frac{4b}{9 - 4/b} \;>\; \frac{4}{9}(\Delta_{\max}(T_{b,d}) - 1).$$

### Proof of Theorem 4(1): Hereditarity and Split/Chordal Corona

*Hereditarity.* Let $H$ be an induced subgraph of $G$ ($V(H) \subseteq V(G)$). If $|V(H)| \le 1$, then $\rho(H) = 0 \le \rho(G)$ trivially; assume henceforth that $|V(H)| \ge 2$. Fix any unique-optimum gap vector $\Delta_H \in [0,1]^{V(H)}$ on $H$ with minimum positive gap $\varepsilon_H > 0$ and unique optimal arm $i^* \in V(H)$. For any integer $k \ge 1$ such that $2^k > 2|V(H)|$, define gaps on $G$ by $\Delta_v := 2^{-k}(\Delta_H)_v$ for $v \in V(H)$ and $\Delta_v := 1$ for $v \notin V(H)$ (realized by means $\mu^{(k)}_v = 1 - \Delta_v \in [0,1]$, with minimum positive gap $\Delta_{\min}(G) = 2^{-k}\varepsilon_H$).
- For any dyadic phase $t_H = 2^{-s} \ge \varepsilon_H$ of $H$ ($s \in \mathbb{Z}_{\ge 0}$), the shifted phase $t := 2^{-k} t_H = 2^{-(s+k)} \ge 2^{-k}\varepsilon_H = \Delta_{\min}(G)$ is admissible on $G$. Since $t_H \le 1$ and $2^k > 2|V(H)| \ge 4$, we have $2t = 2^{-k}(2t_H) \le 2^{-(k-1)} < 1$, so $\Gamma_G(t) = \Gamma_H(t_H) \subseteq V(H)$. In any feasible LP2 solution $x$ on $G$ at scale $t$, replacing each variable $x_v$ ($v \notin V(H)$) by $0$ and adding $x_v$ to every $u \in N_G[v] \cap \Gamma_H(t_H)$ preserves feasibility while changing the cost by at most $(|V(H)| \cdot 2t - 1)x_v \le (2|V(H)|/2^k - 1)x_v < 0$. Hence an optimal LP2 solution is supported on $V(H)$, and rescaling variables by $2^{2k}$ gives $D_{\mathrm{LP2}}(G, \Delta, t) = D_{\mathrm{LP2}}(H, 2^{-k}\Delta_H, 2^{-k}t_H) = 2^k D_{\mathrm{LP2}}(H, \Delta_H, t_H)$. Taking the maximum over admissible $t_H$ yields $d^*(G, \mu^{(k)}) \ge 2^k d^*(H, \Delta_H)$.
- In LP1 on $G$, let $x_H \in \mathbb{R}_+^{V(H)}$ be an optimal LP1 solution on $H$ for $\Delta_H$, and define $x \in \mathbb{R}_+^{V(G)}$ by multiplying every coordinate inherited from $H$ by $2^{2k}$ and placing $1$ on each outside vertex:
  $$x_u := \begin{cases} 2^{2k} (x_H)_u & \text{if } u \in V(H), \\ 1 & \text{if } u \in V(G) \setminus V(H). \end{cases}$$
  For every $i \in V(H) \setminus \{i^*\}$, inducedness gives $N_H[i] \subseteq N_G[i]$, so
  $$\sum_{j \in N_G[i]} x_j \;\ge\; 2^{2k} \sum_{j \in N_H[i]} (x_H)_j \;\ge\; 2^{2k} \cdot \frac{1}{(\Delta_H)_i^2} \;=\; \frac{1}{(2^{-k}(\Delta_H)_i)^2} \;=\; \frac{1}{\Delta_i^2};$$
  for every $i \in V(G) \setminus V(H)$, the self-loop gives $\sum_{j \in N_G[i]} x_j \ge x_i = 1 = 1/\Delta_i^2$. Thus $x$ is LP1-feasible on $G$, with objective value
  $$\sum_{j \in V(G)} \Delta_j x_j \;=\; \sum_{j \in V(H)} \bigl(2^{-k}(\Delta_H)_j\bigr)\bigl(2^{2k}(x_H)_j\bigr) + \sum_{j \in V(G) \setminus V(H)} 1 \;=\; 2^k c^*(\Delta_H, H) + |V(G) \setminus V(H)|,$$
  proving $c^*(\Delta, G) \le 2^k c^*(\Delta_H, H) + |V(G) \setminus V(H)|$.
Taking $k \to \infty$ gives
$$\rho(G) \;\ge\; \lim_{k \to \infty} \frac{2^k d^*(H, \Delta_H)}{2^k c^*(\Delta_H, H) + |V(G) \setminus V(H)| + 2^k / \varepsilon_H} \;=\; \frac{d^*(H, \Delta_H)}{c^*(\Delta_H, H) + 1/\varepsilon_H}.$$
Taking the supremum over $\Delta_H$ yields $\rho(G) \ge \rho(H)$.

*Split/chordal corona $K_m \circ K_1$.* Let $m = q^2$ ($q \ge 2$), clique vertices $u_1, \dots, u_m$, and pendant leaves $v_1, \dots, v_m$ ($v_i$ adjacent only to $u_i$). Set $t_0 := 1/4$, $\varepsilon := 2t_0/q = 1/(2q)$, and gaps $\Delta_{u_1} = 0$, $\Delta_{u_2} = \dots = \Delta_{u_m} = \varepsilon$, $\Delta_{v_1} = \dots = \Delta_{v_m} = 2t_0 = 1/2$.
- *LP1:* Primal $x_{u_1} = 1/\varepsilon^2$, $x_{u_i} = 1/(2t_0)^2$ ($i \ge 2$); dual $y_{v_i} = \varepsilon$ ($i \ge 2$). Column $u_1$ sees $0$, column $u_i$ ($i \ge 2$) sees $\varepsilon$, column $v_i$ ($i \ge 2$) sees $\varepsilon \le 2t_0$. Matching values yield $c^* = (m-1)\varepsilon/(4t_0^2) = (1 - 1/m)/\varepsilon$, so $B = (2 - 1/m)/\varepsilon = 4q(1 - 1/(2q^2))$.
- *LP2 at $t_0$:* All vertices are active. Primal $x_{u_i} = 1/t_0^2$ ($i \in [m]$) and dual $y_{v_i} = t_0$ ($i \in [m]$) match at $D_{\mathrm{LP2}}(t_0) = m/t_0 = 4q^2$.
Hence $\rho(K_m \circ K_1) \ge \frac{4q^2}{4q(1 - 1/(2q^2))} = \frac{q}{1 - 1/(2q^2)} > q$. $\square$

### Proof of Theorem 4(2): Complete Cograph Theorem ($P_4$-free Graphs)

For any graph $G$, any gap vector $\Delta \in [0,1]^V$ with at most one zero $i^*$, and any real $t > 0$, define the $\Gamma(t)$-restricted LP1 dual value
$$c^*_\Gamma(G, \Delta, t) := \max_{\substack{z \ge 0 \\ \mathrm{supp}(z) \subseteq \Gamma(t) \setminus \{i^*\}}} \sum_{i \in \Gamma(t) \setminus \{i^*\}} \frac{z_i}{\Delta_i^2} \quad \text{s.t.} \quad \sum_{i \in N_G[j]} z_i \le \Delta_j \quad \forall j \in V(G).$$
Clearly $c^*_\Gamma(G, \Delta, t) \le c^*(\Delta, G)$ whenever $G$ has a unique optimum $i^*$. We prove by structural induction on cographs (which by Seinsche's theorem are generated from $K_1$ by disjoint union $\sqcup$ and complete join $\bowtie$) that for every cograph $G$, every $\Delta \in [0,1]^V$ with at most one zero, and every $t > 0$:
$$D_{\mathrm{LP2}}(G, \Delta, t) \;\le\; \begin{cases} 8 c^*_\Gamma(G, \Delta, t) & \text{if } \Delta_v > 0\ \forall v \in V(G), \\[4pt] 8 c^*_\Gamma(G, \Delta, t) + \dfrac{4}{t} & \text{if } \Delta \text{ has a unique zero } i^* \in V(G). \end{cases}$$

- **Base case ($G = \{v\}$).** If $\Delta_v = 0$, $D_{\mathrm{LP2}} = 1/t \le 4/t$. If $\Delta_v > 2t$, $\Gamma(t) = \emptyset$ so $D_{\mathrm{LP2}} = 0$. If $0 < \Delta_v \le 2t$, $c^*_\Gamma = 1/\Delta_v$ and $D_{\mathrm{LP2}} = \max(t, \Delta_v)/t^2 \le 4/\Delta_v = 4 c^*_\Gamma \le 8 c^*_\Gamma$.
- **Disjoint union ($G = G_1 \sqcup G_2$).** Both $D_{\mathrm{LP2}}$ and $c^*_\Gamma$ are exactly additive across disjoint components, and at most one component contains $i^*$, so the bound adds directly without constant loss.
- **Join ($G = G_1 \bowtie G_2$).** Let $m_1 := \min_{v \in G_1} \Delta_v$ (attained at $v_1 \in G_1$) and $m_2 := \min_{v \in G_2} \Delta_v$ (attained at $v_2 \in G_2$).
  - *Subcase (a): Both $G_1 \cap \Gamma(t) \ne \emptyset$ and $G_2 \cap \Gamma(t) \ne \emptyset$.* Then $m_1 \le 2t$ and $m_2 \le 2t$. Placing $1/t^2$ on $v_1$ and $1/t^2$ on $v_2$ covers all of $G_1 \bowtie G_2$ at LP2 cost
    $$D_{\mathrm{LP2}}(G, \Delta, t) \;\le\; \frac{\max(t, m_1) + \max(t, m_2)}{t^2} \;\le\; \frac{4}{t}.$$
    If $G$ contains $i^*$, this is immediately $\le 8 c^*_\Gamma(G) + 4/t$. If $\Delta > 0$ everywhere on $G$, let $m := \min(m_1, m_2) \in (0, 2t]$ attained at $v^* \in \Gamma(t)$; setting $z_{v^*} = m$ (and $0$ elsewhere) is feasible for $c^*_\Gamma(G)$ with value $m/m^2 = 1/m \ge 1/(2t)$, so $4/t \le 8 c^*_\Gamma(G)$.
  - *Subcase (b): Neither meets $\Gamma(t)$.* Then $D_{\mathrm{LP2}}(G, \Delta, t) = 0$.
  - *Subcase (c): Exactly one side meets $\Gamma(t)$, say $G_1 \cap \Gamma(t) \ne \emptyset$ and $G_2 \cap \Gamma(t) = \emptyset$.* Then $m_2 > 2t$ (so $i^* \notin G_2$). Placing $1/t^2$ on $v_2$ covers all of $G_1 \supseteq \Gamma(t)$, giving $D_{\mathrm{LP2}}(G, \Delta, t) \le m_2/t^2$. Also $D_{\mathrm{LP2}}(G, \Delta, t) \le D_{\mathrm{LP2}}(G_1, \Delta, t)$. By the inductive hypothesis on $G_1$, there exists a feasible dual vector $z^{(1)}$ for $c^*_\Gamma(G_1, \Delta, t)$ (supported on $G_1 \cap \Gamma(t) \setminus \{i^*\}$) certifying the inductive bound on $G_1$. Let $Z := \sum_{i \in G_1} z^{(1)}_i$.
    - If $Z \le m_2$: extending $z^{(1)}$ by $0$ on $G_2$ satisfies $\sum_{i \in N_G[j]} z_i = Z \le m_2 \le \Delta_j$ for every $j \in G_2$ and leaves all constraints on $G_1$ unchanged. Thus $c^*_\Gamma(G) \ge \sum_i z^{(1)}_i/\Delta_i^2$, transferring the inductive bound directly to $G$.
    - If $Z > m_2$: define $z_i := (m_2/Z) z^{(1)}_i$ on $G_1$ and $0$ on $G_2$. Since $m_2/Z < 1$, $z$ is feasible for $c^*_\Gamma(G)$. Because every $i \in \mathrm{supp}(z^{(1)}) \subseteq \Gamma(t)$ satisfies $\Delta_i \le 2t$ (hence $1/\Delta_i^2 \ge 1/(4t^2)$),
      $$c^*_\Gamma(G) \;\ge\; \frac{m_2}{Z} \sum_{i \in G_1} \frac{z^{(1)}_i}{\Delta_i^2} \;\ge\; \frac{m_2}{Z} \cdot \frac{Z}{4t^2} \;=\; \frac{m_2}{4t^2} \;\ge\; \frac{1}{4} D_{\mathrm{LP2}}(G, \Delta, t).$$
      Hence $D_{\mathrm{LP2}}(G, \Delta, t) \le 4 c^*_\Gamma(G) \le 8 c^*_\Gamma(G)$.

Applying the unique-zero case to every admissible dyadic $t = 2^{-s} \ge \Delta_{\min}$ yields $d^*(G, \mu) \le 8 c^*(\Delta, G) + 4/\Delta_{\min} \le 8 B$. $\square$

### Proof of Theorem 4(3): Complete Interval Graph Theorem

Represent each vertex $v \in V$ by a closed interval $I_v = [L_v, R_v] \subset \mathbb{R}$, with $(u,v) \in E \iff I_u \cap I_v \ne \emptyset$. Fix any unique-optimum instance $\mu$ with $\varepsilon_0 = \Delta_{\min}$, and let $t^* = 2^{-s^*} \ge \varepsilon_0$ attain $d^* = D_{\mathrm{LP2}}(G, \Delta, t^*)$.

- **Case 1: $t^* < 40 \varepsilon_0$.** By the first bound in Theorem 2, $d^* \le 1/t^* + 4(t^*/\varepsilon_0) c^* \le 1/\varepsilon_0 + 160 c^* \le 160 B$.
- **Case 2: $t^* \ge 40 \varepsilon_0$.** Set $\tau := t^*/20 \ge 2\varepsilon_0$, and choose the unique integer $s'$ such that $t' := 2^{-s'} \in (\tau/2, \tau]$. Then $t' > \tau/2 \ge \varepsilon_0$ is an admissible dyadic phase in $d^*$, and $\Delta_j < \tau \implies \Delta_j < 2t' \implies j \in \Gamma(t')$. Let $x^*$ be optimal for LP1 and $\tilde{x}$ be optimal for LP2 at scale $t'$. Define $H_\tau := \{j \ne i^* : \Delta_j \ge \tau\}$, $L_\tau := \{j \ne i^* : \Delta_j < \tau\}$, and $L_{t^*} := \{j \ne i^* : \Delta_j < t^*\}$.

  Build a feasible LP2 solution $x''$ at scale $t^*$ in four parts:
  1. Set $x''_{i^*} := 1/(t^*)^2$ (covers $\Gamma(t^*) \cap N[i^*]$; cost $1/t^*$).
  2. For every $j \in H_\tau$, add $8 x^*_j$. Since $\max(t^*, \Delta_j) \le (t^*/\tau)\Delta_j = 20 \Delta_j$, this costs at most $160 c^*$.
  3. For every $w \in V$ with $\Delta_w \ge t^*$, add $2(t'/t^*)^2 \tilde{x}_w$. Since $\max(t^*, \Delta_w) = \Delta_w = \max(t', \Delta_w)$ and $t' \le \tau$, this costs at most $2(t'/t^*)^2 D_{\mathrm{LP2}}(t') \le 2(\tau/t^*)^2 d^* = \frac{1}{200} d^*$.
  4. Let $U \subseteq \Gamma(t^*) \setminus N[i^*]$ be the vertices not yet covered $\ge 1/(t^*)^2$ times by Parts 1–3. Every $i \in U$ satisfies:
     - *(i)* $\sum_{j \in N[i] \cap H_\tau} x^*_j < 1/(8(t^*)^2)$, whereas $\sum_{j \in N[i]} x^*_j \ge 1/\Delta_i^2 \ge 1/(4(t^*)^2)$, so $N[i] \cap L_\tau \ne \emptyset$;
     - *(ii)* $\sum_{w \in N[i],\, \Delta_w \ge t^*} \tilde{x}_w < 1/(2(t')^2)$.

  Split $U = U_1 \cup U_2$ where $U_1 := \{i \in U : N[i] \cap (L_{t^*} \cap N(i^*)) \ne \emptyset\}$ and $U_2 := U \setminus U_1$.
  - *Covering $U_1$:* If $U_1 = \emptyset$, skip this step (adding nothing, cost $0 \le 2/t^*$). Otherwise $L_{t^*} \cap N(i^*) \ne \emptyset$, and every $i \in U_1$ is disjoint from $I_{i^*} = [L_0, R_0]$ and intersects some $j \in L_{t^*} \cap N(i^*)$ (which also intersects $[L_0, R_0]$). Pick $j_L \in L_{t^*} \cap N(i^*)$ minimizing $L_j$ and $j_R \in L_{t^*} \cap N(i^*)$ maximizing $R_j$. Then $j_L$ covers every $i \in U_1$ with $R_i < L_0$, and $j_R$ covers every $i \in U_1$ with $L_i > R_0$. Adding $1/(t^*)^2$ on $j_L$ and $j_R$ covers all of $U_1$ at cost $\le 2/t^*$.
  - *Covering $U_2$:* Every $i \in U_2$ has $N[i] \cap (L_{t^*} \cap N[i^*]) = \emptyset$ and $N[i] \cap (L_\tau \setminus N[i^*]) \ne \emptyset$. Run the following greedy loop while $U_2$ has uncovered vertices (if $U_2 = \emptyset$, the loop performs $r = 0$ steps at cost $0$): at step $k$, pick an uncovered $i_k \in U_2$ minimizing $R_{i_k}$; pick $j_k \in N[i_k] \cap (L_{t^*} \setminus N[i^*])$ maximizing $R_{j_k}$; record any witness $\tilde{j}_k \in N[i_k] \cap (L_\tau \setminus N[i^*])$; add $1/(t^*)^2$ on $j_k$ (cost $1/t^*$) and mark all $i \in U_2 \cap N[j_k]$ covered. Let $r$ be the number of steps.

  *Separation lemma.* For any $1 \le a < b \le r$:
  - $i_b$ was uncovered after step $a$ and satisfies $R_{i_b} \ge R_{i_a} \ge L_{j_a}$, so $L_{i_b} > R_{j_a}$.
  - Since $\tilde{j}_a \in N[i_a] \cap (L_{t^*} \setminus N[i^*])$, maximality of $R_{j_a}$ yields $R_{\tilde{j}_a} \le R_{j_a} < L_{i_b}$.
  - Since $\tilde{j}_b \in N[i_b] \cap (L_{t^*} \setminus N[i^*])$, we have $R_{\tilde{j}_b} \ge L_{i_b} > R_{j_a} \ge L_{i_a}$; if $\tilde{j}_b$ intersected $i_a$ it would contradict the maximality of $R_{j_a}$, so $L_{\tilde{j}_b} > R_{i_a}$.

  Consider the odd-indexed witnesses $\tilde{j}_1, \tilde{j}_3, \dots, \tilde{j}_{2m-1}$ ($m := \lceil r/2 \rceil$, so $r \le 2m$). By the separation lemma, for every $1 \le p < m$ we have $R_{\tilde{j}_{2p-1}} < L_{i_{2p}} \le R_{i_{2p}} < L_{\tilde{j}_{2p+1}}$, so the intervals $\tilde{j}_1, \tilde{j}_3, \dots, \tilde{j}_{2m-1}$ are pairwise disjoint and ordered strictly from left to right. Moreover, for every $1 \le p < q < s \le m$:
  - $2p - 1 < 2q - 1 \implies R_{\tilde{j}_{2p-1}} \le R_{j_{2p-1}} < L_{i_{2q-1}}$;
  - greedy right-endpoint ordering gives $R_{i_{2q-1}} \le R_{i_{2q}}$;
  - $2q - 1 < 2q < 2s - 1 \implies R_{j_{2q-1}} < L_{i_{2q}} \le R_{i_{2q}} < L_{\tilde{j}_{2s-1}}$.

  Therefore, if any interval $w \in V$ intersects $\tilde{j}_{2p-1}$, $\tilde{j}_{2q-1}$, and $\tilde{j}_{2s-1}$ with $p < q < s$ (an *interior* intersection at index $q$), then
  $$L_w \le R_{\tilde{j}_{2p-1}} < L_{i_{2q-1}} \le R_{i_{2q-1}} \le R_{i_{2q}} < L_{\tilde{j}_{2s-1}} \le R_w \quad\text{and}\quad R_w \ge L_{\tilde{j}_{2s-1}} > R_{i_{2q}} > R_{j_{2q-1}}.$$
  Thus $I_{i_{2q-1}} \subset I_w$ (so $w \in N[i_{2q-1}]$) and $R_w > R_{j_{2q-1}}$. Because $i_{2q-1} \in U_2$ has no neighbor in $L_{t^*} \cap N[i^*]$ (and $i_{2q-1} \notin N[i^*]$), and by greedy maximality of $R_{j_{2q-1}}$ has no neighbor in $L_{t^*} \setminus N[i^*]$ with right endpoint $> R_{j_{2q-1}}$, we must have $w \notin L_{t^*} \cup \{i^*\}$, i.e., $\Delta_w \ge t^*$.

  By property *(ii)* of $i_{2q-1} \in U$, the total $\tilde{x}$-weight of all intervals having an interior intersection at $\tilde{j}_{2q-1}$ is strictly less than $1/(2(t')^2)$. Since $\tilde{j}_{2q-1} \in L_\tau \subseteq \Gamma(t')$ has total $\tilde{x}$-coverage at least $1/(t')^2$, its *extreme* coverage (from intervals $w$ for which $\tilde{j}_{2q-1}$ is the leftmost or rightmost member of $\{\tilde{j}_1, \tilde{j}_3, \dots, \tilde{j}_{2m-1}\}$ intersected by $w$) is at least $1/(2(t')^2)$. Every $w \in V$ has at most $2$ extreme intersections, so summing over $q = 1, \dots, m$ yields
  $$\frac{m}{2(t')^2} \;\le\; 2 \sum_{w \in V} \tilde{x}_w \;\le\; \frac{2}{t'} D_{\mathrm{LP2}}(t') \;\le\; \frac{2}{t'} d^* \;\implies\; m \;\le\; 4 t' d^* \;\le\; 4\tau d^*.$$
  Hence the greedy cover of $U_2$ costs $r/t^* \le 2m/t^* \le (8\tau/t^*) d^* = \frac{2}{5} d^*$.

  Summing Parts 1–4 gives
  $$d^* \;\le\; \frac{3}{t^*} + 160 c^* + \left(\frac{1}{200} + \frac{2}{5}\right) d^* \;=\; \frac{3}{t^*} + 160 c^* + \frac{81}{200} d^*.$$
  Since $\frac{81}{200} < \frac{1}{2}$ and $t^* \ge 40 \varepsilon_0$, we obtain $\frac{1}{2} d^* \le \frac{3}{40\varepsilon_0} + 160 c^*$, whence $d^* \le 320 c^* + \frac{3}{20\varepsilon_0} \le 320 B$. $\square$

### Proof of Theorem 4(4): Sharp Maximum-Degree Bound

**Upper bound.** Let $D := \Delta_{\max}(G) + 1 = \max_{v \in V} |N[v]|$, and let $t^* = 2^{-s^*} \ge \varepsilon_0$ attain $d^* = D_{\mathrm{LP2}}(G, \Delta, t^*)$.
- *Case 1: $t^* < 4 D \varepsilon_0$.* By Theorem 2's first bound, $d^* \le 1/t^* + 4(t^*/\varepsilon_0) c^* \le 1/\varepsilon_0 + 16 D c^* \le 16 D B$.
- *Case 2: $t^* \ge 4 D \varepsilon_0$.* Set $\tau := t^*/(2D) \ge 2\varepsilon_0$, and pick integer $s'$ with $t' := 2^{-s'} \in (\tau/2, \tau]$ (so $t' \ge \varepsilon_0$ is admissible and $L_\tau := \{j \ne i^* : \Delta_j < \tau\} \subseteq \Gamma(t')$). Let $x^*$ be optimal for LP1 and $\tilde{x}$ optimal for LP2 at scale $t'$. Construct $x''$ at scale $t^*$:
  - $x''_{i^*} := 1/(t^*)^2$ (cost $1/t^*$);
  - $x''_j := 8 x^*_j$ for $j \in H_\tau := \{j \ne i^* : \Delta_j \ge \tau\}$ (cost $\le 8(t^*/\tau) c^* = 16 D c^*$);
  - $x''_j := 1/(t^*)^2$ for every $j \in L_\tau$ (cost $|L_\tau|/t^*$).
  Every $i \in \Gamma(t^*) \cap N[i^*]$ is covered by $x''_{i^*}$. Every $i \in \Gamma(t^*) \setminus N[i^*]$ has $\sum_{j \in N[i]} x^*_j \ge 1/(4(t^*)^2)$, so either $H_\tau$ supplies $\ge 1/(8(t^*)^2)$ (covered by $8 x^*|_{H_\tau}$) or $N[i] \cap L_\tau \ne \emptyset$ (covered by $1/(t^*)^2$ on that neighbor). Thus $x''$ is feasible.

  Split $L_\tau = L_1 \cup L_2$ where $L_1 := L_\tau \cap N(i^*)$ and $L_2 := L_\tau \setminus N[i^*]$. Clearly $|L_1| \le D - 1$, so $(1 + |L_1|)/t^* \le D/t^* \le 1/(4\varepsilon_0)$. For $L_2 \subseteq \Gamma(t')$, summing $\sum_{w \in N[j]} \tilde{x}_w \ge 1/(t')^2$ over all $j \in L_2$ and noting each $w$ lies in at most $D$ closed neighborhoods yields
  $$d^* \;\ge\; D_{\mathrm{LP2}}(t') \;\ge\; t' \sum_{w \in V} \tilde{x}_w \;\ge\; \frac{t'}{D} \cdot \frac{|L_2|}{(t')^2} \;=\; \frac{|L_2|}{D t'} \;\ge\; \frac{|L_2|}{D \tau},$$
  so $|L_2|/t^* \le (D\tau/t^*) d^* = \frac{1}{2} d^*$. Therefore $d^* \le \frac{1}{4\varepsilon_0} + 16 D c^* + \frac{1}{2} d^*$, giving $d^* \le 32 D c^* + \frac{1}{2\varepsilon_0} \le 32 D B$.

**Sharp lower bound on rooted $b$-ary trees.** Let $b = 2^r \ge 4$ and $d := r + 2$. Let $T_{b,d}$ be the complete rooted $b$-ary tree of depth $d$, with $b^k$ vertices at depth $k \in \{0, 1, \dots, d\}$ and $\Delta_{\max}(T_{b,d}) = b + 1$. Set depth-$k$ gaps
$$\Delta_0 := 0, \qquad \Delta_k := \frac{1}{2}\!\left(\frac{2}{b}\right)^{d-k} \quad (1 \le k \le d),$$
with means $1 - \Delta_k \in [\frac{1}{2}, 1]$. Here $\varepsilon_0 = \Delta_1 = \frac{1}{2}(2/b)^{d-1}$, so $1/\varepsilon_0 = 2(b/2)^{d-1} = b^{d-1}/2^{d-2} = b^{d-2}$ (since $2^{d-2} = 2^r = b$).
- *LP1 upper bound:* Assign $x_u = 1/\Delta_{k+1}^2$ to every vertex $u$ at depth $k \in \{0, \dots, d-1\}$ (and $0$ to leaves). Each depth-$(k+1)$ vertex is covered by its depth-$k$ parent, giving
  $$c^* \;\le\; \sum_{k=1}^{d-1} b^k \frac{\Delta_k}{\Delta_{k+1}^2} \;=\; \sum_{k=1}^{d-1} b^k \frac{\frac{1}{2}(2/b)^{d-k}}{\frac{1}{4}(2/b)^{2(d-k-1)}} \;=\; 4 b^{d-2} \sum_{j=0}^{d-2} 2^{-j} \;=\; 4 b^{d-2}\!\left(2 - \frac{1}{b}\right).$$
  Hence $B = c^* + 1/\varepsilon_0 \le (9 - 4/b) b^{d-2}$.
- *LP2 lower bound at $t_0 = 1/4$:* Since $\Delta_d = 1/2 = 2t_0$, all vertices are active, and $\Delta_{d-1} = 1/b \le 1/4 = t_0$ (for $b \ge 4$). Assign dual weight $y_v := t_0/b = 1/(4b)$ to every leaf $v$ at depth $d$ (and $0$ elsewhere). Each leaf column sums to $t_0/b \le 2t_0 = \max(t_0, \Delta_d)$; each depth-$(d-1)$ parent column sums to $b(t_0/b) = t_0 = \max(t_0, \Delta_{d-1})$; all other columns sum to $0$. Dual feasibility yields
  $$d^* \;\ge\; D_{\mathrm{LP2}}(t_0) \;\ge\; \frac{1}{t_0^2} \cdot b^d \cdot \frac{t_0}{b} \;=\; 4 b^{d-1}.$$
Dividing gives $\rho(T_{b,d}) \ge \frac{4b}{9 - 4/b} > \frac{4}{9} b = \frac{4}{9}(\Delta_{\max}(T_{b,d}) - 1)$. $\square$

---

## 6. Theorem 5: Literal All-Horizons Quantifier Order and Unbuffered Reading

To leave no ambiguity in how the Section 3 display and final graph question of the COLT 2022 note are read, we also record exact characterizations for two literal interpretations.

**Theorem 5.**
1. *(Literal all-horizons quantifier order.)* *Fix $G$, a nonempty finite set $S$ of allowed labeled gap vectors with unique zero and common minimum positive gap $\varepsilon$, and consider anytime policies (a single sequence of decision rules evaluated at all $T \in \mathbb{N}$). Let $U := \{i \in [K] : N[i] = [K]\}$ be the universal vertices, $S_0 := \{g \in S : g^{-1}(0) \subseteq U\}$, and*
   $$V := \begin{cases} 0 & \text{if } S_0 = \emptyset, \\ \varepsilon \min_{p \in \Delta_K} \max_{g \in S_0} \sum_{i=1}^K p_i g_i & \text{if } S_0 \ne \emptyset. \end{cases}$$
   *Then **for every anytime algorithm $\mathcal{A}$, there exists an instance $\mu \in [0,1]^K$ with gaps in $S$** satisfying*
   $$\frac{\mathrm{Reg}_{\mathcal{A},\mu}(T)}{c^*(\Delta, G)\ln T + 1/\varepsilon} \;\ge\; d \wedge T^\alpha \qquad \text{for all } \alpha > 0 \text{ and all } T \in \mathbb{N}$$
   *if and only if $d \le V$. When $S$ is all permutations of a fixed gap multiset with positive-gap sum $S_{\mathrm{all}}$ and sum of $k$ largest positive gaps $S_{\mathrm{top}}(k)$,*
   $$V = \begin{cases} 0 & \text{if } |U| = 0, \\ \varepsilon \min\!\left(\dfrac{S_{\mathrm{all}}}{K},\; \dfrac{S_{\mathrm{top}}(|U|-1)}{|U|}\right) & \text{if } 1 \le |U| \le K. \end{cases}$$
   *(Under horizon-aware policies where one instance must witness all $T$, the exact answer is $d \le 0$.)*
2. *(Unbuffered upper-bound reading.)* *For a fixed graph $G$, there exists a constant $C = C(G) < \infty$ and an algorithm satisfying $\mathrm{Reg}(T) \le C\,c^*(\Delta, G)(1 + \ln T)$ for every unique-optimum instance $\mu \in [0,1]^K$ and every $T \in \mathbb{N}$ if and only if $G$ has no edges between distinct arms (the bandit graph).*

*Remark (No matching additive-$V$ upper bound uniform in $\varepsilon$).* Under the literal fixed-witness all-horizons quantifier order, $V$ is determined solely by first-round regret on universal-optimum instances $S_0$ divided by $1/\varepsilon$, and therefore does **not** yield a matching upper bound of the form $\mathrm{Reg}(T) = O(c^*\ln T + V)$ uniform in $\varepsilon$. Indeed, on the complete two-arm graph $K_2$ with gap $\varepsilon \in (0, 1]$ (where $U = \{1, 2\}$, $c^* = 0$, and $S = \{(0, \varepsilon), (\varepsilon, 0)\}$), Theorem 5(1) gives $V = \varepsilon \cdot \frac{\varepsilon}{2} = \varepsilon^2 / 2$, whereas every policy incurs first-round regret at least $\varepsilon/2$ on one of the two instances—exceeding $c^*\ln T + V = \varepsilon^2/2$ by the unbounded factor $1/\varepsilon \to \infty$ as $\varepsilon \to 0$.

### Proof Sketch of Theorem 5

1. *Part 1.* Observe $S_0 = \{g \in S : c^*(g) = 0\}$: if $i^* \in U$, $i^*$ covers all constraints at zero cost; otherwise any $i \notin N[i^*]$ requires $\ge 1/\Delta_i^2 \ge 1$ pulls from positive-gap arms costing $\ge \varepsilon$, so $c^*(g) \ge \varepsilon$. Note also that $0 \le V \le \varepsilon (K-1)/K < 1$ (evaluating at uniform $p$), so whenever $d \le V$ we have $d \wedge T^\alpha = d$ for all $T \ge 1$ and $\alpha > 0$.
   - *Sufficiency ($d \le V$):*
     - *If $S_0 = \emptyset$:* Then $V = 0$, so $d \le 0$. Because $S$ is nonempty and $\mathrm{Reg}_{\mathcal{A},\mu}(T) \ge 0$ while $c^*(g)\ln T + 1/\varepsilon > 0$, any $g \in S$ satisfies $\mathrm{Reg}(T)/(c^*(g)\ln T + 1/\varepsilon) \ge 0 \ge d \ge d \wedge T^\alpha$ for all $T \ge 1$ and $\alpha > 0$.
     - *If $S_0 \ne \emptyset$:* For any anytime policy with first-round law $p \in \Delta_K$, some $g \in S_0$ satisfies $\varepsilon \sum_i p_i g_i \ge V \ge d$. Since $c^*(g) = 0$ and $\mathrm{Reg}(T) \ge \mathrm{Reg}(1)$, $\mathrm{Reg}(T)/(1/\varepsilon) \ge d = d \wedge T^\alpha$ for all $T \ge 1$ and $\alpha > 0$.
   - *Necessity ($d > V$):* Set $\eta := \min(d, 1) > V$ (in particular $\eta > 0$ when $S_0 = \emptyset$). Let $p^* \in \Delta_K$ minimize the first-round game when $S_0 \ne \emptyset$, and choose any arbitrary first-round law $p^* \in \Delta_K$ (e.g., deterministic $i_1 = 1$) when $S_0 = \emptyset$. Define a single anytime cycling counterpolicy: draw $i_1 \sim p^*$; set $t_0 := 1$, $n_i := \lceil 4 t_{i-1}/(\varepsilon \eta) \rceil$, $t_i := 2^{n_i}$ ($i = 1, \dots, K$), and play arm $i$ during rounds $t_{i-1}+1, \dots, t_i$ (and optionally append any consistent learner after $t_K$). Every $g \in S_0$ (when $S_0 \ne \emptyset$) fails at $T = 1$ ($\mathrm{Reg}(1)/(1/\varepsilon) \le V < \eta = d \wedge 1^\alpha$). Every $g \in S \setminus S_0$ with best arm $i$ has $\mathrm{Reg}(t_i) \le t_{i-1}$ and $c^*(g) \ln t_i \ge \varepsilon n_i \ln 2 \ge \varepsilon n_i / 2 \ge 2 t_{i-1}/\eta$, so $\mathrm{Reg}(t_i)/(c^*(g)\ln t_i + 1/\varepsilon) \le \eta/2 < \eta \le d \wedge t_i^\alpha$ for every $\alpha > 0$ (since $t_i \ge 2$).
   - *Closed form:* Symmetrizing $p$ within $U$ and $V \setminus U$ reduces the minimax problem to a single weight $a = \sum_{i \in U} p_i \in [0,1]$, whose worst-case objective is piecewise affine with breakpoints at $a \in \{0, |U|/K, 1\}$; evaluating at those three points gives the stated formula. For horizon-aware policies, playing arm $1 + ((T-1) \bmod K)$ throughout achieves zero regret on some $T$ for every instance.
2. *Part 2.* If $G$ has an edge $(a,b)$ with $a \ne b$, fix any integer $n \ge 1$, set $s := \frac{1}{8n} \in (0, \frac{1}{8}]$, and let $T := n^2 = \frac{1}{64 s^2} \in \mathbb{N}$ (strictly an integer horizon). Consider $\mu^-$ and $\mu^+$ setting $\mu^{\pm}_a = \frac{1}{2}$, $\mu^{\pm}_b = \frac{1}{2} \pm s$, and $\mu^{\pm}_j = \frac{1}{4}$ for $j \notin \{a,b\}$ (all means in $[\frac{1}{4}, \frac{5}{8}] \subset [0, 1]$). On both instances the unique optimal arm $i^* \in \{a,b\}$ covers its neighbor in $\{a,b\}$ for free, while every $j \notin \{a,b\}$ has gap $\ge 1/4$, so setting $x_{i^*} = 1/s^2$, $x_j = 1/\Delta_j^2$ ($j \notin \{a,b\}$), and $0$ on the other endpoint of $(a,b)$ certifies $c^*(\mu^{\pm}) \le 4(K-2)$. Over the $T = n^2$ rounds, $\mu^-$ and $\mu^+$ differ only on arm $b$ by $2s$ (observed at most $T$ times with variance $\sigma^2 = 1/\sqrt{2} \ge 1/2$), so $\mathrm{KL}(\mathbb{P}_- \,\|\, \mathbb{P}_+) \le 4 s^2 T = 1/16$, whence by Pinsker's inequality $\mathrm{TV}(\mathbb{P}_-, \mathbb{P}_+) \le \sqrt{1/32} < 1/4$. Let $N_a = N_a(T) \in [0, T]$ be the number of pulls of arm $a$. Because every arm $j \ne a$ has gap $\ge s$ under $\mu^-$ and arm $a$ has gap $s$ under $\mu^+$, we have $\mathrm{Reg}_-(T) \ge s\,\mathbb{E}_-[T - N_a]$ and $\mathrm{Reg}_+(T) \ge s\,\mathbb{E}_+[N_a]$. Since $N_a/T \in [0, 1]$ implies $\mathbb{E}_-[N_a] - \mathbb{E}_+[N_a] \le T \cdot \mathrm{TV}(\mathbb{P}_-, \mathbb{P}_+) \le T/4$, adding the two bounds yields
   $$\mathrm{Reg}_-(T) + \mathrm{Reg}_+(T) \;\ge\; s\bigl(T - (\mathbb{E}_-[N_a] - \mathbb{E}_+[N_a])\bigr) \;\ge\; \frac{3}{4} s T \;=\; \frac{3n}{32},$$
   so $\max(\mathrm{Reg}_-(T), \mathrm{Reg}_+(T)) \ge \frac{3n}{64}$. For $K = 2$, $c^*(\mu^{\pm}) = 0$ is contradicted immediately at $n = 1$; for $K \ge 3$, $\frac{3n}{64}$ exceeds any fixed multiple $C \cdot 4(K-2)(1 + 2\ln n)$ as $n \to \infty$. Conversely, when $E$ has only self-loops, $c^* = \sum_{i \ne i^*} 1/\Delta_i$, and standard Gaussian UCB (initializing each arm once, then maximizing $\hat{\mu}_i + \sqrt{8 \ln t / n_i}$) achieves $\mathrm{Reg}(T) \le O(c^*(1 + \ln T))$. $\square$

---

## 7. Exact Alternative LP1 Certificate for Theorem 1

For Theorem 1, let $p := m - 1$, $L := 1/\delta^2$, $A := 1/(\delta+\varepsilon)^2$, $D_0 := 1/(4\delta^2)$, $s := (L - A)/(p - 1)$, and $z := [p(\delta+\varepsilon) - h - 2\delta]/(p - 1)$. Setting primal $x_r = A - s$, $x_H = D_0 - s$, $x_{u_i} = s$ ($i \ne j$), $x_{v_{j,1}} = 1/\varepsilon^2$, and dual $y_r = z$, $y_{u_i} = (\delta - z)/p$ ($i \ne j$), $y_{v_{i,1}} = (h+\delta)/p$ ($i \ne j$) satisfies complementary slackness and nonnegativity for all $q \ge 2$, certifying the exact value
$$c^*(\mu^{(j)}) \;=\; \delta(A - s) + (h + \delta)(D_0 - s) + p(\delta + \varepsilon) s.$$

---

## 8. Scope of Verification and Remaining Open Questions

**Deterministically verified in exact `fractions.Fraction` arithmetic by [verify.py](verify.py) (Python standard library only):**
- **Theorem 1:** Combinatorial treewidth and minor certificates for $q \in \{2, 4\}$ (explicit width-$2$ tree decomposition, $6$-cycle, and degree-$\le 2$ series-parallel elimination for $G_{q,1}$; explicit width-$3$ tree decomposition and $K_4$ minor on $\{u_0\}, \{v_{0,0}\}, \{v_{0,1}\}, \{H, r, u_1, v_{1,0}\}$ for $G_{q,2}$), together with exact primal-dual LP1 certificates (base and alternative), neighborhood counts, KL/Pinsker/TV bounds, and matching always-root upper bounds across $q \in \{2,4,8\}$, $b \in \{1,2\}$, and multiple scales $\lambda \in \{1, 1/2, 1/3\}$ (up to $K = 12{,}290$ arms).
- **Theorem 2:** Exact primal-dual LP1 and all-phase LP2 certificates on $S_{q^2}^{(2)}$ (with shifted means $\mu_a = \frac{1}{2} - \Delta_a \in [0, \frac{1}{2}]$) for $q \in \{2,4,8,16,32\}$ (up to $K = 2{,}049$ arms), plus exhaustive exact LP vertex enumeration over all $74$ labeled graphs on $n \in \{2,3,4\}$ ($7{,}140$ instances, $18{,}984$ phases).
- **Theorem 3:** Exact verification of the $36$ pair inequalities $\min(a,b)/b^2 \ge a$, the initialization inequality $\Delta_r + \sum \Delta_{u_i} \le c^* + 2$ and Rule B LP1 lower bound across $768$ exact LP1 instances on $S_2^{(2)}$ covering all optimal-arm positions, $30$ deterministic good-event schedule/charging simulations ($210$ phases) exercising $\mathcal{A}_{\mathrm{sub}}$ across all $3$ representative best-arm positions and all Rule A / Rule B branches, and exact small-horizon ($T = q$) Phase 0 separation checks for $q \in \{2,4,8\}$.
- **Theorem 4:** Exact verification of the repaired $2^{2k}$-scaled hereditarity LP1 extension and $2^k$-scaled LP2 identity across $5$ explicit induced-subgraph pairs ($10$ scaled LP checks, including $\overline{K_2} \subset \overline{K_3}$, $\overline{K_2} \subset K_{1,2}$, $P_3 \subset C_4$, $K_2 \sqcup K_1 \subset P_4$, and $K_3 \subset K_4 - e$), exact primal-dual certificates on split/chordal coronas $K_{q^2} \circ K_1$ ($q \in \{2,3,4,5,8\}$), full-graph and symbolic $b$-ary trees ($b \in \{4,8,16,32,64\}$), exhaustive exact LP vertex verification of the cograph theorem (both $\Delta > 0$ and unique-zero invariants across all $62$ labeled cographs on $n \le 4$, $28{,}866$ LP checks) and the maximum-degree bound across all $74$ labeled graphs, and exact rational contraction verification for the interval graph proof ($81/200 < 1/2$, constant $320$).
- **Theorem 5:** Exact rational verification of $173$ enumerated first-round game cases ($139$ exact rational simplex solves plus $34$ empty-$S_0$ edge cases handled directly), the $K_2$ non-matching additive-$V$ counterexample ($V = \varepsilon^2/2$ vs. first-round regret $\ge \varepsilon/2$, $c^* = 0$), $2{,}050$ integer-horizon ($T = n^2$, $s = 1/(8n)$) adjacent-arm unbuffered LP1/KL/regret-transfer certificates, and $72$ symbolic horizon exponent checks.

**Proved analytically in this manuscript (not exhausted computationally):** All universally quantified statements over arbitrary $q, m, K, T \in \mathbb{N}$ and continuous instances $\mu \in [0,1]^K$; Gaussian concentration ($\mathbb{P}(\mathcal{E}^c) \le T^{-2}$) and stochastic expected-regret analysis of $\mathcal{A}_{\mathrm{sub}}$ (Theorem 3); general-size hereditarity limit as $k \to \infty$, structural induction over arbitrary cographs, the greedy/extreme-intersection proof for arbitrary interval graphs, and the general maximum-degree proof (Theorem 4); and general-size anytime policy constructions and the Gaussian UCB bandit upper bound (Theorem 5).

**What remains open.** While Theorem 1 improves the worst-case finite-time regret lower bound from $K^{1/8}$ to $K^{1/4}$ (for horizons $T \ge T_0$, yielding $\tilde{\Omega}(K^{1/4})$ at polynomial horizons) and Theorem 2 proves that the phase-LP proxy itself satisfies $d^*/B \le \sqrt{8\alpha(G)} = O(K^{1/2})$ (while Marinov et al., NeurIPS 2022, Theorem 5.2's general regret bound retains an additional additive $\gamma(G)K\ln K$ term), determining the sharp worst-case finite-time regret separation exponent across all feedback graphs remains open. Likewise, Theorem 3 proves that boundedness of $\rho(G) = \sup_\mu d^*(G,\mu)/B$ is **not necessary** for a graph family to admit uniform $\tilde{O}(c^*\ln T + 1/\Delta_{\min})$ regret (and sufficiency of bounded $\rho(G)$ without the additive $\gamma(G)K\ln K$ term in Marinov et al., NeurIPS 2022, Theorem 5.2, remains open). Theorem 4 classifies cographs, interval graphs, bounded-degree graphs, and split/chordal obstructions for the buffered proxy $\rho(G)$; a single necessary-and-sufficient combinatorial characterization of $\rho(G) = O(1)$ (and of graphs admitting uniform $\tilde{O}(c^*\ln T + 1/\Delta_{\min})$ regret) remains open.
