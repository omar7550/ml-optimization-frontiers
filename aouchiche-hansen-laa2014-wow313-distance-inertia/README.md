# Complete Resolution of Aouchiche–Hansen Conjecture 7.14 / 7.6 (Fajtlowicz WOW-313) on Triangle-Free Graphs and Negative Distance Eigenvalues

Exact proofs and pure-stdlib zero-float rational verification suite completely resolving **Conjecture 7.14** (p. 370, citing `WOW-313` as `[58]`) of Mustapha Aouchiche and Pierre Hansen (*"Distance spectra of graphs: A survey"*, *Linear Algebra and its Applications* **458**, 301–386, 2014; DOI [`10.1016/j.laa.2014.06.010`](https://doi.org/10.1016/j.laa.2014.06.010); GERAD Technical Report `G-2013-81`, November 2013, **Conjecture 7.6**, p. 46, citing `[57]`), quoting Siemion Fajtlowicz's *Written on the Wall* **Conjecture 313** (July 2004 compilation, p. 82; connected-graph convention on p. 2), together with its accompanying AutoGraphiX crown-graph extremal-uniqueness conjecture.

## Summary of Results

1. **Theorem 1 — Universal Lower Bound for Triangle-Free Graphs:**
   For every connected triangle-free graph $G$, $p_-(D(G)) \ge \Delta(G)$ (via the isometric star $K_{1,\Delta}$ and Cauchy interlacing).
2. **Theorem 2 — Complete Positive Resolution for Bipartite Graphs:**
   For every connected bipartite graph $G$ on $n \ge 2$ vertices,
   $$\frac{m(G)}{\alpha(G)} \;\le\; \frac{n}{2\lceil n/2 \rceil}\,\Delta(G) \;\le\; \Delta(G) \;\le\; p_-(D(G)).$$
   Thus Conjecture 7.14 (`WOW-313`) holds for all connected bipartite graphs (with trivial equality $0 = 0$ at $K_1$), holds strictly for every odd-order connected bipartite graph on $n \ge 3$ vertices, and for $n \ge 2$ achieves equality if and only if $G$ is $\Delta$-regular with $p_-(D(G)) = \Delta(G)$ (forcing $n$ even and $\alpha(G) = n/2$).
3. **Theorem 3 — Explicit Infinite Counterexample Families Refuting Conjecture 7.14 / `WOW-313`:**
   Conjecture 7.14 / `WOW-313` is **false** for connected non-bipartite triangle-free graphs:
   - $G_r = C_5 \square (K_{r,r} - M)$ ($n = 10r$, $m = 5r(r+1)$, $\alpha = 4r$, $p_- = r + 3$) violates the conjecture for all $r \ge 8$, starting at order $n = 80$ with $m/\alpha = 45/4 = 11.25 > 11 = p_-(D(G_8))$ (and $p_+(D(G_8)) = 2$).
   - $M_8 \square (K_{r,r} - M)$ (Möbius ladder $M_8 = C_8(1,4)$) violates the conjecture for all $r \ge 5$, starting at $n = 80$ with $m/\alpha = 28/3 > 9 = p_-$.
   - $C_5 \square Q_d$ violates the conjecture for all $d \ge 7$ ($m/\alpha - p_- = (d-6)/4 > 0$).
   - $\mathrm{Cl} \square (K_{r,r} - M)$ (Clebsch graph $\mathrm{srg}(16,5,0,2)$) violates the conjecture for all $r \ge 5$ (starting at $n = 160$, $m/\alpha = 72/5 = 14.4 > 14 = p_-$; asymptotic ratio $8/5 = 1.6$).
4. **Theorem 4 — Unbounded Violation Ratio:**
   Over all connected triangle-free graphs $G$ on $|V(G)| \ge 2$ vertices,
   $$\sup_{\substack{G \text{ connected, triangle-free} \\ |V(G)| \ge 2}} \frac{m(G)/\alpha(G)}{p_-(D(G))} \;=\; +\infty,$$
   combining Cartesian-product negative-inertia subadditivity for arbitrary connected factors (Zhang–Godsil 2013, survey Thm. 2.20; one-transmission-regular block reduction in Lemma 1(2)) with a self-contained Erdős triangle-deletion and component-bridging construction.
5. **Theorem 5 — Refutation of the Crown-Graph Extremal-Uniqueness Claim:**
   Equality $m/\alpha = p_-(D)$ is **not** restricted to crown graphs $K_{n/2,n/2} - M$: infinitely many non-crown bipartite graphs attain equality (every hypercube $Q_d$ for $d \ge 4$, every $K_2 \square (K_{r,r}-M)$ for $r \ge 4$, and every product of two or more factors from $\{K_2\} \cup \{K_{r,r}-M : r \ge 4\}$ of order $n \ge 16$), and exact equality is also attained by connected non-bipartite triangle-free graphs ($M_8 \square (K_{4,4}-M)$, $C_5 \square (K_{7,7}-M)$, and $C_5 \square Q_6$).

## Verification

Requires only Python 3 standard library (`fractions.Fraction`, zero floats, zero `assert` statements, `-O`-safe).

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete mathematical proofs, version-of-record concordance, predecessor credits, and open frontier ($n_{\min} \le 80$).
- `verify.py` — Pure-stdlib zero-float `-O`-safe exact rational congruence verifier ($P D P^T = L B L^T$ over $\mathbb{Q}$) + negative controls `NC1`–`NC5`.
- `prior-art.json` — Structured 5-angle prior-art audit and bibliography record.
- `verify.sh` — Reproducible verification entry point (`python3 -I -O verify.py`).
- `LICENSE` — MIT License.
