# Refutation and Exact Diameter-2 Phase Transition for Aouchiche–Hansen (*LAA* 2014) Conjecture 8.13 (Preprint 8.12) / Caporossi–Chasset–Furtula (2009) Conjectures 4 & 5 on Maximal Distance Energy

Complete refutation, universal path–complete asymptotics, unbounded $\Theta(n^{1/6})$ Paley-complement failure ratio, sharp diameter-2 phase transition, and exact rational verification for **Conjecture 8.13** of Aouchiche & Hansen (*Linear Algebra and its Applications* 458:301–386, 2014, p. 377, DOI `10.1016/j.laa.2014.06.010`; numbered **Conjecture 8.12**, p. 52 in GERAD `G-2013-81`), quoting **Conjecture 4** of Caporossi, Chasset & Furtula (*Les Cahiers du GERAD* `G-2009-64`, 2009, p. 6), together with **Companion Conjecture 5** (`G-2009-64`, p. 6).

## Main Results (`proof.pdf`)

1. **Theorem 1 — All-$n \ge 12$ Refutation via Complete Multipartite Graphs:**
   For every integer $n \ge 12$, explicit complete multipartite graphs $G_n = K_{p_1,\dots,p_{\gamma_n}}$ (parts in $\{3,4,5,6\}$, plus $K_{5,5,2}$ alongside $K_{6,3,3}$ at $n=12, m=45$) satisfy $n \le m_n \le \binom{n-2}{2}$ and $E_D(G_n) = 4(n - \gamma_n) > E_D(PK_{n, m_n})$. Certified by exact rational Sylvester inertia on the $5 \times 5$ equitable pencil $(SQ, S)$ for all $46$ finite cases across $12 \le n \le 56$, and proved analytically for all $n \ge 57$ via $9n^2 - 524n + 841 \ge 214 > 0$.

2. **Theorem 2 — Universal Two-Sided Bounds & Exact Asymptotics for $E_D(PK_{n,m})$:**
   For all $n \ge 3$ and $n-1 \le m < \binom{n}{2}$ with unique $(k, \ell, r)$ and $S_2(\ell) = \ell(\ell+1)(2\ell+1)/6$,
   $$\max\!\left(2(k-1),\; k-1 + 2\sqrt{k S_2(\ell)}\right) \le E_D(PK_{n,m}) \le 2(k-1) + \ell(\ell-1) + 2\sqrt{k S_2(\ell)} + 2\sqrt{(k-r)\ell},$$
   yielding exact matching-constant asymptotics $(2+o(1))n$ for $\bar{m} = o(n^{4/3})$ and $(\frac{2}{\sqrt{3}} + o(1))\bar{m}^{3/2}/n$ for $n^{4/3} \ll \bar{m} \ll n^2$ (with uniform $\ell = \bar{m}/n + O(1 + \bar{m}^2/n^3)$).

3. **Theorem 3 — Unbounded $\Theta(n^{1/6})$ Refutation Ratio & Sharp Diameter-2 Phase Transition:**
   - For every odd prime power $p \ge 3$ and $t \ge 2$, the Paley-complement graph $H_{p,t} = \overline{t \cdot P(p^2)}$ has diameter $2$, admissible size $n < m \le \binom{n-2}{2} - 3$, and exact integer distance energy $E_D(H_{p,t}) = t(p^2 - 1)(p + 3)/2$ (specializing Parvathalu & Ramane, 2026, Theorem 2.4).
   - At $t = p^4$ ($n = p^6$), $E_D(H_{p,p^4}) / E_D(PK_{p^6, m_p}) > \frac{3}{14} n^{1/6} + \frac{3}{7} > 1$ for every odd prime power $p \ge 3$; universal-vertex padding $H^{(n)} = H_{p, \lfloor n/p^2\rfloor} \vee K_{n \bmod p^2}$ extends $\Omega(n^{1/6})$ to every integer $n \ge 5^6$, matching the universal $O(n^{1/6})$ diameter-2 upper bound (via Zhou & Ilić, 2010, Theorem 10 + Cauchy–Schwarz).
   - Establishes the sharp diameter-2 crossover at $\bar{m} = \Theta(n^{3/2})$ ($\beta^* = 1/2$, critical constants $\sqrt{3}/2$ vs. $\sqrt{3/2}$).

4. **Theorem 4 — Small Orders & Refutation of Companion Conjecture 5:**
   - Exhaustive exact rational certification over all $3{,}660$ connected labeled $(6,6)$ graphs proves $PK_{6,6}$ is the unique maximizer at $(6,6)$.
   - All $33$ admissible complete multipartite graphs on $6 \le n \le 11$ ($17$ with all parts $\ge 2$ and $16$ containing singleton parts) strictly lose to $PK_{n,m}$ (sharp CMG onset at $n = 12$).
   - Companion Conjecture 5 (`G-2009-64`, p. 6) is refuted by $PK_{n,m}$ on $12$ explicit admissible pairs across $5 \le n \le 10$ (including uniform Rayleigh quotient proofs at $(5,4)$ and $(5,5)$), and its tightness clause fails at $K_{5,4,3}$.

## Exact Verification

`verify.py` uses pure Python 3 stdlib only (`fractions.Fraction` and exact integers; zero floating-point/complex arithmetic, zero `assert` statements):

```bash
./verify.sh
```

## Files

- `proof.pdf` — Complete self-contained proofs, honest scope, open frontier, and references.
- `verify.py` — Standalone exact rational verification suite (`python3 -I -O verify.py`).
- `prior-art.json` — Live citation pedigree and literature/repository prior-art audit log.
- `verify.sh` — Reproducible verification entry point.
- `LICENSE` — MIT License.
