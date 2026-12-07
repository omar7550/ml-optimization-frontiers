# Disproof of Madiman–Melbourne–Xu Conjecture 3.22 on Rényi Entropy-Power Norms for $\kappa$-Concave Random Vectors

This repository contains a self-contained mathematical proof ([`proof.pdf`](proof.pdf)), a pure-stdlib exact rational machine verifier ([`verify.py`](verify.py)), and a literature record ([`prior-art.json`](prior-art.json)) disproving **Conjecture 3.22** of **Mokshay Madiman, James Melbourne, and Peng Xu** (*Convexity and Concentration*, IMA Vol. 161, Springer, 2017, pp. 427–485; `doi:10.1007/978-1-4939-7005-6_14`; `arXiv:1604.04225v2`, §3.3.3, p. 29) for **every finite Rényi order $p \in [1, \infty)$** and **every dimension $d \ge 2$**.

## Main Results

1. **Lemma 1 (Hybrid Strip–Pareto Construction & Universal Finiteness):**
   For every $d \ge 2$ and $\kappa \in [-\infty, 0)$ ($\alpha = 2 - 1/\kappa \in [2, \infty)$), the explicit full-dimensional symmetric $\kappa$-concave density
   $$\Phi_{d, \kappa}(u, v, w_3, \dots, w_d) = \frac{\prod_{k=0}^{d-2}(\alpha - 1 + k)}{2^d}\left(1 + |v| + \sum_{j=3}^d |w_j|\right)^{-(\alpha + d - 2)} \mathbf{1}_{[-1, 1]}(u)$$
   has independent planar marginal $(U, V_\alpha)$ with $U \sim \operatorname{Unif}[-1, 1]$ and $V_\alpha \sim \frac{\alpha - 1}{2}(1 + |v|)^{-\alpha}$, and satisfies $M_p^{X_\kappa^{(d)}}(a) \in (0, \infty)$ for every $a \in \mathbb{R}^d \setminus \{0\}$ and every $p \in [1, \infty]$.
2. **Theorem 1 (Simultaneous Parameter-Free Refutation at $\kappa = -\infty$ Across All $p \in [1, \infty)$ and $d \ge 2$):**
   For $X^{(d)} := X_{-\infty}^{(d)}$ ($\alpha = 2$), $M_\infty^{X^{(d)}}(e_1 + s e_2) = 2 + 2s$ attains exact equality in Busemann's theorem at $p = \infty$, while simultaneously having right derivative $+\infty$ at $s = 0^+$ for every finite $p \in [1, \infty)$ (with sharp asymptotics $\frac{p}{p-1} s \ln(1/s)$ for $p > 1$ and $\frac{1}{2} s (\ln(1/s))^2$ for $p = 1$). Exact closed forms are derived at $p = 2, 3$ (at $p = 2$, violation holds iff $s \in (0, s_0)$ with $s_0 \in (0.27637, 0.27638)$), and machine-certified finite-$s$ ratios exclude $\beta$-seminorms for $\beta \ge 0.88$ ($p = 1$), $\beta \ge 0.93$ ($p = 2$), and $\beta \ge 0.94$ ($p = 3$).
3. **Theorem 2 (Exact Finite-$\kappa$ Strip–Pareto Frontier $\kappa_*(p) \in (-\infty, 0)$ for All $p \in [1, \infty)$ and $d \ge 2$):**
   Derives the exact right derivative $\mathcal{L}(p, \alpha)$ at $s = 0^+$ (including the general atomic-valid $p = 2$ Gini formula $\mathbb{E}[|V_1 - V_2|]$ for any integrable $V$ independent of $U$), proves existence, finiteness, and uniqueness of the strip–Pareto derivative-violation threshold $\alpha_*(p) \in (2, \infty)$ via a strict logarithmic-derivative Chebyshev association inequality in $b = 1/(\alpha - 1)$, establishes the exact cubic frontier $5\alpha^3 - 22\alpha^2 + 27\alpha - 8 = 0$ at $p = 2$ ($\alpha_*(2) \in (2.488171, 2.488172)$, $\kappa_*(2) \in (-2.048463, -2.048462)$), certifies $\alpha_*(1) \in (2.70, 2.71)$, proves the universal refutation strip $\kappa \le -10$ ($p \in [1, 2]$) and $\kappa \le -20\ln p$ ($p \ge 2$) with $\alpha_*(p) - 2 = (1 + o(1))\frac{\ln\ln p}{\ln p}$, and certifies five finite-$\kappa$, finite-$s$ counterexamples.
4. **Theorem 3 (Self-Contained Proof of the Sharp 1D Comparison Constant $K(\kappa, p)$, Universal Multidimensional Quasinorm Bound, and $p = 2$ Trichotomy):**
   Crediting Fradelizi–Li–Madiman (2020, Cor. 7.1 & Rem. 7.3) for the sharp 1D constant $K(\kappa, p)$ across all $\kappa \in (-\infty, 1)$, gives a self-contained symmetric single-crossing proof with equality characterizations, deduces the universal multidimensional $K(\kappa, p)$-quasinorm bound on $\mathbb{R}^d$ for all finite $\kappa \in (-\infty, 1/d]$ and all $p \in [1, \infty]$, and synthesizes the $p = 2$ sign trichotomy across $\kappa = 0$ (crediting Jiange Li 2018, Thm. 3.3 for $\kappa \ge 0$).

## Reproducing All Checks

Requires only Python 3.10+ standard library (zero third-party packages, zero floats, zero `assert` statements):

```bash
./verify.sh
```

Expected output ends with:

```text
ALL CHECKS PASSED: 378 passed, 0 failed.
```

## License

MIT License (see [`LICENSE`](LICENSE)).
