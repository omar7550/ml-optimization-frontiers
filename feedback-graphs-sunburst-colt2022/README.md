# Sunburst Number Characterization, Burn-In-Free Phase-LP Regret, Hubbed-Sunburst Lower Bounds, and Generalized Corona Optimality (Marinov–Mohri–Zimmert, COLT 2022)

Self-contained mathematical proof and standalone zero-float exact rational verifier addressing **Open Problem 1** and **Open Problem 2** of:

> Teodor Vanislavov Marinov, Mehryar Mohri, and Julian Zimmert, *"Open Problem: Finite-Time Instance Dependent Optimality for Stochastic Online Learning with Feedback Graphs"*, Proceedings of the 35th Conference on Learning Theory (COLT 2022), PMLR 178:5644–5649 (and companion paper, NeurIPS 2022, `arXiv:2206.10022`).

## Summary of Main Results

1. **Theorem 1 (Complete Uniform Combinatorial Characterization of $\rho(G)$ via the Sunburst Number $\mathrm{sb}(G)$):** For every undirected graph $G$ ($|V(G)| \ge 2$) with self-loops,
   $$\frac{4}{5}\sqrt{\mathrm{sb}(G)} \;\le\; \rho(G) \;:=\; \sup_{\mu \in [0, 1]^K \text{ unique best arm}} \frac{d^*(G, \mu)}{c^*(\Delta, G) + 1/\Delta_{\min}} \;\le\; 540\,\mathrm{sb}(G) + 180,$$
   so $\sup_{G \in \mathcal{G}} \rho(G) < \infty \iff \sup_{G \in \mathcal{G}} \mathrm{sb}(G) < \infty$. Includes the exact empty-graph formula $\rho(\overline{K}_{p+1}) = 4p/(p+3)$, the exact zero-sunburst threshold $\sup\{\rho(G) : \mathrm{sb}(G) = 0\} = 4$, the universal independence-number upper bound $\rho(G) \le 1 + \sqrt{2\alpha(G)}$, sharp scaling exponents $1/2$ (subdivided stars $S_m^{(2)}$ and split coronas $K_m \circ K_1$) and $1$ (complete rooted $b$-ary trees $T_{b,r+2}$), and unifying $\rho(G) = O(1)$ corollaries for all AT-free, circular-arc, $P_5$-free bipartite, cograph, and bounded-degree graphs (strictly generalizing Marinov–Mohri–Zimmert, NeurIPS 2022, Lemma 7.2).
2. **Theorem 2 (Burn-In-Free Randomized Phase-LP Algorithm $\mathcal{A}_{\mathrm{rand}}$):** Eliminates the additive $\gamma(G)K\log K$ burn-in of Marinov–Mohri–Zimmert (NeurIPS 2022, Theorem 5.2), proving for every graph $G$, unique-optimum $\mu \in [0, 1]^K$, and horizon $T \ge 1$,
   $$\mathrm{Reg}_{\mathcal{A}_{\mathrm{rand}}, \mu}(T) \;\le\; 2 + 983040 \left(1 + \left\lceil \log_2\!\left(\frac{12}{\Delta_{\min}}\right) \right\rceil\right) \ln(2KT)\, d^*(G, \mu),$$
   establishing that bounded sunburst number $\mathrm{sb}(G) = O(1)$ is sufficient for uniform $\tilde{O}(c^*\ln T + 1/\Delta_{\min})$ finite-time regret.
3. **Theorem 3 (Universal Hubbed-Sunburst Lower Bound):** For every supergraph $G$ with hubbed sunburst number $\mathrm{hsb}(G) \ge 16$ ($q = \lfloor \mathrm{hsb}(G)^{1/4}\rfloor \ge 2$), constructs $q^4 + 1$ Gaussian instances achieving $\inf_{\mathcal{A}} \max_\mu \mathrm{Reg}_{\mathcal{A},\mu}(T) / B(\mu, G) \ge q/768 = \Omega(\mathrm{hsb}(G)^{1/4})$ and $\inf_{\mathcal{A}} \max_\mu \mathrm{Reg}_{\mathcal{A},\mu}(T_0) / B_{T_0}(\mu, G) = \Omega(\mathrm{hsb}(G)^{1/4}/\ln K)$, generalizing Marinov et al.'s $\tilde{\Omega}(K^{1/8})$ reinforced-wheel separation across arbitrary supergraphs and ruling out any uniform $\mathrm{polylog}(K, T, 1/\Delta_{\min}) \cdot B_T$ guarantee whenever $\mathrm{hsb}(G) = \omega(\mathrm{polylog}(K))$.
4. **Theorem 4 (Uniform $\tilde{O}(c^*\ln T + 1/\Delta_{\min})$ Regret Beyond Bounded $\mathrm{sb}(G)$):** Proves an **LP1 Core-Projection Lemma** ($c^*(\Delta|_{V(H^+)}, H^+) \le 2 c^*(\Delta, G)$, $\mathrm{sb}(H^+) \le \mathrm{sb}(H) + 1$) and an explicit hybrid polynomial-time algorithm $\mathcal{A}_{\mathrm{cor}}$ achieving $\mathrm{Reg}(T) \le O((\mathrm{sb}(H)+1)\ln(2KT)\log_2(24/\Delta_{\min})(c^* + 1/\Delta_{\min}))$ on every generalized pendant-leaf extension $G = H \circ L$, yielding uniform $\tilde{O}(c^*\ln T + 1/\Delta_{\min})$ regret whenever $\mathrm{sb}(H) = O(1)$ (including full split coronas $K_m \circ K_1$ and subdivided stars $S_m^{(2)}$ where $\mathrm{sb}(G) = \Theta(m)$ and $\rho(G) = \Theta(\sqrt{m})$ diverge while $\mathrm{hsb}(G) \le \max\{1, \mathrm{hsb}(H)\} = O(1)$).

## Files

- `proof.pdf` — Complete self-contained proofs of Theorems 1–4 and all supporting lemmas.
- `verify.py` — Standalone pure-stdlib exact rational/integer verifier (157 exact checks across 6 sections; AST-enforced exact import allowlist, zero floats/complex literals, zero `assert`, strict UTF-8 JSON validation, rational KL/Pinsker/TV bounds).
- `prior-art.json` — Structured literature survey and novelty positioning.
- `verify.sh` — Reproducible verification entrypoint.

## Verification

Requires Python 3.10+ (standard library only, no external dependencies):

```bash
./verify.sh
```
