# Refutation and Structural Frontiers for the Madiman–Melbourne–Xu Conjecture on Rényi Entropy-Power Norms of Symmetric $\kappa$-Concave Random Vectors

## 1. Problem Statement and Main Results

### 1.1. Target Conjecture and Notation

For a real-valued random variable $W$ with Lebesgue density $f_W$, the differential Rényi entropy of order $p \in [1, \infty]$ is
$$
h_p(W) :=
\begin{cases}
-\displaystyle\int_{\mathbb{R}} f_W(x) \ln f_W(x)\,dx & (p = 1), \\[10pt]
\dfrac{1}{1 - p}\ln\!\left(\displaystyle\int_{\mathbb{R}} f_W(x)^p\,dx\right) & (p \in (1, \infty)), \\[10pt]
-\ln\|f_W\|_\infty & (p = \infty),
\end{cases}
$$
and the one-dimensional $p$-Rényi entropy power is $N_p(W) := e^{2 h_p(W)}$, so that
$$
N_p^{1/2}(W) = e^{h_p(W)} =
\begin{cases}
\exp(h_1(W)) & (p = 1), \\[4pt]
\left(\displaystyle\int_{\mathbb{R}} f_W(x)^p\,dx\right)^{\frac{1}{1 - p}} & (p \in (1, \infty)), \\[8pt]
\|f_W\|_\infty^{-1} & (p = \infty).
\end{cases}
$$
Notice that $N_p^{1/2}(c W) = |c|\,N_p^{1/2}(W)$ for all $c \in \mathbb{R} \setminus \{0\}$.

Following Borell (1974, 1975) and Madiman, Melbourne, and Xu (2017, *Convexity and Concentration*, IMA Vol. 161, Springer, pp. 427–485, DOI `10.1007/978-1-4939-7005-6_14`, `arXiv:1604.04225v2`, Definition 3.1 & Theorem 3.2), a full-dimensional probability measure $\mu$ on $\mathbb{R}^d$ (i.e., whose support has nonempty interior) is **$\kappa$-concave** for $\kappa \in [-\infty, 1/d]$ if $\mu((1-t)A + tB) \ge M_\kappa^t(\mu(A), \mu(B))$ for all $t \in (0, 1)$ and all Borel sets $A, B \subseteq \mathbb{R}^d$ with $\mu(A)\mu(B) > 0$ (equivalently, for all Borel sets $A, B \subseteq \mathbb{R}^d$ under Borell's zero-product convention $M_\kappa^t(a, b) := 0$ whenever $a b = 0$; note that for $\kappa > 0$, omitting the $\mu(A)\mu(B) > 0$ condition or zero-product convention fails even for a uniform measure on a convex body paired with a distant singleton). By Borell's characterization (Madiman–Melbourne–Xu 2017, Theorem 3.2), $\mu$ is $\kappa$-concave if and only if it has a Lebesgue density $\Phi$ on a convex support $S \subseteq \mathbb{R}^d$ with nonempty interior that is $s_{\kappa, d}$-concave, where
$$
s_{\kappa, d} := \frac{\kappa}{1 - \kappa d} \in \left[-\frac{1}{d}, \infty\right].
$$
In particular, for $\kappa \in [-\infty, 0)$, writing $\alpha := 2 - 1/\kappa \in [2, \infty)$ (with $\alpha = 2$ corresponding to $\kappa = -\infty$) and $\beta_d := d - 1/\kappa = \alpha + d - 2 \ge d$, we have $s_{\kappa, d} = -1/\beta_d$, so $\mu$ is $\kappa$-concave if and only if $\operatorname{supp}(\Phi)$ is convex (with nonempty interior) and $\Phi^{-1/\beta_d}$ is convex on $\operatorname{supp}(\Phi)$. A random vector $X \in \mathbb{R}^d$ is **symmetric** if $X \stackrel{d}{=} -X$.

In Section 3.3.3 (p. 29 of `arXiv:1604.04225v2`), extending Busemann's theorem for $h_\infty$ (Theorem 3.16 / Corollary 3.17) and the Ball–Nayar–Tkocz (2016) log-concave Shannon-norm conjecture (Conjectures 3.18–3.19), Madiman, Melbourne, and Xu posed the following general conjecture:

> **Conjecture 3.22 (Madiman, Melbourne, and Xu, 2017).** *Fix $\kappa \in [-\infty, \frac{1}{d}]$. For a symmetric $\kappa$-concave random vector in $\mathbb{R}^2$, with coordinates $(U, V)$, it holds for any $p \in [1, \infty]$ that*
> $$
> N_p^{1/2}(U + V) \le N_p^{1/2}(U) + N_p^{1/2}(V),
> $$
> *whenever all these quantities are finite. Equivalently, when $X$ is a symmetric $\kappa$-concave random vector in $\mathbb{R}^d$, then for any given $p \in [1, \infty]$, the function*
> $$
> M_p^X(v) = \begin{cases} N_p^{1/2}(\langle v, X \rangle) & v \ne 0, \\ 0 & v = 0, \end{cases}
> $$
> *defines a norm on $\mathbb{R}^d$ when it is finite everywhere.*

Prior to this work, the settled cases of Conjecture 3.22 were: (i) $p = \infty$ for all $\kappa \in [-\infty, 1/d]$ (Madiman–Melbourne–Xu 2017, Theorem 3.16 & Corollary 3.17, via Bobkov 2010), (ii) $p = 0$ for all $\kappa \in [-\infty, 1/d]$ (support-function width), (iii) $p = 2$ for $\kappa \in [0, 1/d]$ (log-concave measures; noted as a personal communication of Jiange Li on p. 29 of Madiman–Melbourne–Xu 2017 and published by Li 2018, *Studia Math.* 242(3):303–319, `arXiv:1704.02634`, §3.1 and §3.2, Theorem 3.3), and (iv) the positive-$\kappa$ planar endpoint $d = 2, \kappa = 1/2$ (uniform measure on a planar convex body) for every Rényi order $p \in [1, \infty]$, where convexity for $p > 1$ already follows from the planar cross-section/radial-mean-body correspondence and Gardner–Zhang (1998) (with $p = 1$ Shannon by continuity), Haddad (2024, `arXiv:2412.01475v2`) settled the remaining range $0 < p < 1$, and Kominers (Sept. 2026, DOI `10.2139/ssrn.7552924`) gave a separate covariance-identity proof covering the planar endpoints. For $\kappa = 0, p = 1$ (Ball–Nayar–Tkocz Conjectures 3.18–3.19), the $\beta$-seminorm exponent $N_1^{\beta/2}(U+V) \le N_1^{\beta/2}(U) + N_1^{\beta/2}(V)$ was proved for $\beta = 1/5$ by Ball–Nayar–Tkocz (2016) (extended to $\alpha_p > 0$ for all $p \in [1, \infty]$ in Madiman–Melbourne–Xu 2017, Theorem 3.20) and improved to $\beta = 9/16$ in a separate paper by Kominers (Sept. 2026, DOI `10.2139/ssrn.7519179`); separately, Congyi Luo (Sept. 2026, `arXiv:2609.11418v2`) disproved Ball–Nayar–Tkocz's distinct conjecture on entropy concavity along independent i.i.d. mixtures.

### 1.2. Summary of Main Results

We **disprove Conjecture 3.22** for **every finite Rényi order $p \in [1, \infty)$** and **every dimension $d \ge 2$**, characterize both the simultaneous infinite-slope breakdown at $\kappa = -\infty$ and the exact finite-$\kappa$ derivative-violation threshold $\kappa_*(p) \in (-\infty, 0)$ for our strip–Pareto family $(U, V_\alpha)$, and combine the sharp 1D Rényi–min-entropy comparison constant $K(\kappa, p)$ of Fradelizi–Li–Madiman (2020) with Busemann's theorem to obtain a universal $K(\kappa, p)$-quasinorm bound across all finite $\kappa \in (-\infty, 1/d]$.

1. **Lemma 1 (Hybrid Strip–Pareto Construction and Universal Finiteness):** For every $d \ge 2$ and $\kappa \in [-\infty, 0)$ ($\alpha = 2 - 1/\kappa \in [2, \infty)$), the explicit symmetric density
   $$
   \Phi_{d, \kappa}(u, v, w_3, \dots, w_d) = \frac{\prod_{k=0}^{d-2}(\alpha - 1 + k)}{2^d}\left(1 + |v| + \sum_{j=3}^d |w_j|\right)^{-(\alpha + d - 2)} \mathbf{1}_{[-1, 1]}(u)
   $$
   defines a full-dimensional symmetric $\kappa$-concave random vector $X_\kappa^{(d)} \in \mathbb{R}^d$ whose $(e_1, e_2)$-marginal is $(U, V_\alpha)$ with independent $U \sim \operatorname{Unif}[-1, 1]$ and $V_\alpha \sim g_\alpha(v) = \frac{\alpha - 1}{2}(1 + |v|)^{-\alpha}$, and for which $M_p^{X_\kappa^{(d)}}(a) \in (0, \infty)$ for **every** $a \in \mathbb{R}^d \setminus \{0\}$ and **every** $p \in [1, \infty]$.
2. **Theorem 1 (Simultaneous Parameter-Free Refutation at $\kappa = -\infty$ Across All $p \in [1, \infty)$ and All $d \ge 2$):** For the **single, parameter-free** symmetric $(-\infty)$-concave vector $X^{(d)} := X_{-\infty}^{(d)}$ ($\alpha = 2$):
   - At $p = \infty$, $X^{(d)}$ attains **exact equality** in Busemann's theorem along the entire ray: $M_\infty^{X^{(d)}}(e_1 + s e_2) = 2 + 2s = M_\infty^{X^{(d)}}(e_1) + M_\infty^{X^{(d)}}(s e_2)$ for every $s \ge 0$.
   - Simultaneously, for **every finite $p \in [1, \infty)$**, the right derivative of $s \mapsto M_p^{X^{(d)}}(e_1 + s e_2)$ at $s = 0^+$ is $+\infty$, with explicit non-asymptotic bounds and sharp asymptotics
     $$
     M_p^{X^{(d)}}(e_1 + s e_2) = 2 + \begin{cases} \dfrac{p}{p - 1}\, s \ln\!\left(\dfrac{1}{s}\right) + O_p(s) & (p \in (1, \infty)), \\[8pt] \dfrac{1}{2}\, s \left(\ln\dfrac{1}{s}\right)^2 + O\!\left(s \ln\dfrac{1}{s}\right) & (p = 1), \end{cases}
     $$
     so $M_p^{X^{(d)}}$ fails the triangle inequality (and every local linear bound $M_p(e_1 + s e_2) \le M_p(e_1) + C s M_p(e_2)$) for all $p \in [1, \infty)$ simultaneously.
   - At $p = 2$ and $p = 3$, the integrals $\int_{\mathbb{R}} f_{2, s}(z)^p\,dz$ admit **exact closed forms** for every $s > 0$. In particular, at $p = 2$, $N_2^{1/2}(U + s V_2) > N_2^{1/2}(U) + s N_2^{1/2}(V_2)$ holds **if and only if** $s \in (0, s_0)$ where $s_0 \in (0.27637, 0.27638)$ is the unique positive root of $\ln(1 + 2/s) = \frac{2(s+1)(3s+7)}{(s+2)^2(3s+1)}$.
   - Concrete machine-certified violations rule out not only true norms ($\beta = 1$) but also $\beta$-seminorms $M_p(u+v)^\beta \le M_p(u)^\beta + M_p(v)^\beta$ for all $\beta \ge 0.88$ ($p = 1$, ratio $> 1.084$ at $s = 1/25$), all $\beta \ge 0.93$ ($p = 2$, ratio $> 1.0364$ at $s = 1/16$), and all $\beta \ge 0.94$ ($p = 3$, ratio $> 1.0292$ at $s = 1/12$).
3. **Theorem 2 (Exact Finite-$\kappa$ Strip–Pareto Refutation Frontier $\kappa_*(p) \in (-\infty, 0)$ for All $p \in [1, \infty)$ and All $d \ge 2$):** For every $\kappa \in (-\infty, 0)$ ($\alpha = 2 - 1/\kappa > 2$) and every $p \in [1, \infty)$, we derive the exact right derivative $\mathcal{L}(p, \alpha) := \left.\frac{d^+}{ds} N_p^{1/2}(U + s V_\alpha)\right|_{s=0^+}$ (and prove for $p = 2$ that $\left.\frac{d^+}{ds} N_2^{1/2}(U + s V)\right|_{s=0^+} = \mathbb{E}[|V_1 - V_2|]$ for **any** real random variable $V$ independent of $U$ with $\mathbb{E}[|V|] < \infty$, including atomic laws). By a strict logarithmic-derivative association inequality in $b := 1/(\alpha - 1) \in (0, 1)$, we prove **existence, finiteness, and uniqueness** of the **exact derivative-violation threshold** $\alpha_*(p) \in (2, \infty)$ (equivalently $\kappa_*(p) := -\frac{1}{\alpha_*(p) - 2} \in (-\infty, 0)$) for the strip–Pareto family $(U, V_\alpha)$ (not claimed to be the unknown global supremum of the failure range over all symmetric $\kappa$-concave laws, where Borell monotonicity makes the failure range downward closed), proving that Conjecture 3.22 fails for all $\kappa \in [-\infty, \kappa_*(p))$ and all $d \ge 2$:
   - **Exact algebraic cubic frontier at $p = 2$:** $\alpha_*(2) \in (2.488171, 2.488172)$ is the unique real root in $(2, \infty)$ of $5\alpha^3 - 22\alpha^2 + 27\alpha - 8 = 0$, equivalently $\kappa_*(2) = -u_*(2) \in (-2.048463, -2.048462)$ where $u_*(2)$ is the unique positive root of $2u^3 + u^2 - 8u - 5 = 0$.
   - **Conclusively certified Shannon frontier at $p = 1$:** By uniqueness and strict monotonicity of the strip–Pareto threshold, the certified opposite endpoint signs at $\alpha = 2.70$ and $\alpha = 2.71$ conclusively certify $\alpha_*(1) \in (2.70, 2.71)$ ($\kappa_*(1) \in (-10/7, -100/71) \approx -1.4242$).
   - **Explicit universal closed-form refutation strip:** Conjecture 3.22 fails for all $\kappa \le -10$ when $p \in [1, 2]$, and for all $\kappa \le -20\ln p$ when $p \ge 2$. Moreover, as $p \to \infty$, $\alpha_*(p) - 2 = (1 + o(1))\frac{\ln\ln p}{\ln p}$ and $\kappa_*(p) = -(1 + o(1))\frac{\ln p}{\ln\ln p}$, quantifying how the strip–Pareto refutation zone recedes to $\kappa = -\infty$ as $p \to \infty$.
   - Concrete finite-$\kappa$, finite-$s$ counterexamples are machine-certified at $(p, \kappa, s) = (1, -5, 1/20)$, $(1, -2, 1/100)$, $(2, -10, 1/20)$, $(2, -3, 1/100)$, and $(3, -10, 1/20)$.
4. **Theorem 3 (Sharp 1D $\kappa$-Concave Rényi–Min-Entropy Comparison, Universal Multidimensional Quasinorm Bound, and $p = 2$ Sign Trichotomy):** Attributing the sharp 1D comparison constant $K(\kappa, p)$ directly to Fradelizi–Li–Madiman (2020, `arXiv:1512.01490v4`, §7, Corollary 7.1 with $n = 1, q = \infty, s = \kappa/(1-\kappa)$, and Remark 7.3 for $p = 1$) across all three signs of $\kappa \in (-\infty, 1)$, we provide a self-contained symmetric single-crossing proof with explicit equality characterizations (symmetric Pareto, Laplace, and Beta-type densities for the **upper** bound $N_p^{1/2}(W) \le K(\kappa, p) N_\infty^{1/2}(W)$, and uniform densities for the **lower** bound $N_\infty^{1/2}(W) \le N_p^{1/2}(W)$), where
   $$
   K(\kappa, p) := \begin{cases} \left(p - (p - 1)\kappa\right)^{\frac{1}{p - 1}} & (p \in (1, \infty)), \\ e^{1 - \kappa} & (p = 1), \\ 1 & (p = \infty). \end{cases}
   $$
   Combining this sharp 1D inequality with Borell marginal preservation and Madiman–Melbourne–Xu (2017, Theorem 3.16 & Corollary 3.17) yields a universal multidimensional $K(\kappa, p)$-quasinorm bound $M_p^X(u+v) \le K(\kappa, p)(M_p^X(u) + M_p^X(v))$ for **every** finite $\kappa \in (-\infty, 1/d]$ ($d \ge 2$) and **every** $p \in [1, \infty]$ (note that $K(\kappa, p)$ is sharp for the 1D comparison, not in general optimal for the multidimensional quasinorm—for instance, at $p = 2$ and $\kappa \ge 0$, Part 3 gives norm constant $1 < 2 - \kappa = K(\kappa, 2)$). At $p = 2$, together with a self-contained 4-line proof for $\kappa \in [0, 1/d]$ (crediting Jiange Li 2018, §3.2, Theorem 3.3, `arXiv:1704.02634`, and MMX §3.3.3), this yields a structural split across $\kappa = 0$.

---

## 2. Hybrid Strip–Pareto Construction and Universal Finiteness (Lemma 1)

**Lemma 1.** *Fix an integer $d \ge 2$ and $\kappa \in [-\infty, 0)$. Set $\alpha := 2 - 1/\kappa \in [2, \infty)$ (with $\alpha = 2$ when $\kappa = -\infty$) and $\beta_d := \alpha + d - 2 = d - 1/\kappa \ge d$. Define $\Phi_{d, \kappa} : \mathbb{R}^d \to [0, \infty)$ by*
$$
\Phi_{d, \kappa}(u, v, w_3, \dots, w_d) := C_{d, \kappa}\left(1 + |v| + \sum_{j=3}^d |w_j|\right)^{-\beta_d} \mathbf{1}_{[-1, 1]}(u), \qquad C_{d, \kappa} := \frac{\prod_{k=0}^{d-2}(\alpha - 1 + k)}{2^d}.
$$
*Then:*
1. *$\Phi_{d, \kappa}$ is a symmetric probability density on $\mathbb{R}^d$ defining a full-dimensional $\kappa$-concave random vector $X_\kappa^{(d)} = (U, V_\alpha, W_3, \dots, W_d)$.*
2. *The $(e_1, e_2)$-marginal $(U, V_\alpha)$ has independent coordinates $U \sim \operatorname{Unif}[-1, 1]$ and $V_\alpha$ with density $g_\alpha(v) = \frac{\alpha - 1}{2}(1 + |v|)^{-\alpha}$ on $\mathbb{R}$.*
3. *For every $a \in \mathbb{R}^d \setminus \{0\}$ and every $p \in [1, \infty]$, $M_p^{X_\kappa^{(d)}}(a) = N_p^{1/2}(\langle a, X_\kappa^{(d)} \rangle) \in (0, \infty)$.*
4. *For every $s > 0$, the density $f_{\alpha, s}$ of $Z_{\alpha, s} := U + s V_\alpha$ is even, continuous, strictly positive on $\mathbb{R}$, strictly decreasing on $[0, \infty)$ with values in $(0, 1/2)$, and given for $z \ge 0$ by*
   $$
   f_{\alpha, s}(z) =
   \begin{cases}
   \dfrac{1}{2}\!\left(1 - q_\alpha\!\left(\dfrac{1 + z}{s}\right) - q_\alpha\!\left(\dfrac{1 - z}{s}\right)\right) & (0 \le z \le 1), \\[10pt]
   \dfrac{1}{2}\!\left(q_\alpha\!\left(\dfrac{z - 1}{s}\right) - q_\alpha\!\left(\dfrac{z + 1}{s}\right)\right) & (z \ge 1),
   \end{cases}
   \qquad q_\alpha(t) := \frac{1}{2}(1 + t)^{1 - \alpha}\;\;(t \ge 0).
   $$
5. *The marginal entropy powers satisfy $N_p^{1/2}(U) = 2$ for all $p \in [1, \infty]$, and*
   $$
   N_p^{1/2}(V_\alpha) =
   \begin{cases}
   \dfrac{2}{\alpha - 1} \exp\!\left(\dfrac{\alpha}{\alpha - 1}\right) & (p = 1), \\[10pt]
   \dfrac{2}{\alpha - 1}\left(\dfrac{p\alpha - 1}{\alpha - 1}\right)^{\frac{1}{p - 1}} & (p \in (1, \infty)), \\[10pt]
   \dfrac{2}{\alpha - 1} & (p = \infty).
   \end{cases}
   $$

### Proof of Lemma 1

**Parts 1 and 2.** For any $A > 0$ and $\beta > 1$, elementary integration yields
$$
\int_{-\infty}^\infty (A + |w|)^{-\beta}\,dw = 2 \int_0^\infty (A + w)^{-\beta}\,dw = \frac{2}{\beta - 1} A^{-(\beta - 1)}.
$$
Applying this identity inductively to $w_d, w_{d-1}, \dots, w_3$ (where the exponent decreases from $\beta_d = \alpha + d - 2$ down to $\alpha + 1 > 1$) gives
$$
\int_{\mathbb{R}^{d-2}} \left(1 + |v| + \sum_{j=3}^d |w_j|\right)^{-(\alpha + d - 2)} dw_3 \cdots dw_d
= \frac{2^{d-2}}{\prod_{k=1}^{d-2}(\alpha - 1 + k)} (1 + |v|)^{-\alpha}.
$$
Multiplying by $C_{d, \kappa}\mathbf{1}_{[-1,1]}(u)$ produces the $(e_1, e_2)$-marginal density
$$
\Phi_{2, \kappa}(u, v) = \frac{\alpha - 1}{4}(1 + |v|)^{-\alpha}\mathbf{1}_{[-1, 1]}(u) = \left(\frac{1}{2}\mathbf{1}_{[-1, 1]}(u)\right)\left(\frac{\alpha - 1}{2}(1 + |v|)^{-\alpha}\right),
$$
which integrates to $1$ over $\mathbb{R}^2$ and exhibits $U \sim \operatorname{Unif}[-1, 1]$ independent of $V_\alpha \sim g_\alpha$.

Clearly $\Phi_{d, \kappa}(-x) = \Phi_{d, \kappa}(x)$ for all $x \in \mathbb{R}^d$, and its support $S_d := [-1, 1] \times \mathbb{R}^{d-1}$ is convex with nonempty interior. On $S_d$, the function
$$
\Phi_{d, \kappa}(u, v, w_3, \dots, w_d)^{-1/\beta_d} = C_{d, \kappa}^{-1/\beta_d}\left(1 + |v| + \sum_{j=3}^d |w_j|\right)
$$
is convex (as a positive constant times a sum of convex functions). Thus $\Phi_{d, \kappa}$ is $(-1/\beta_d)$-concave on $\mathbb{R}^d$. Since
$$
s_{\kappa, d} = \frac{\kappa}{1 - \kappa d} = -\frac{1}{d - 1/\kappa} = -\frac{1}{\beta_d}
$$
(including the limit $\kappa = -\infty \iff \alpha = 2 \iff \beta_d = d \iff s_{-\infty, d} = -1/d$), Borell's theorem (Madiman–Melbourne–Xu 2017, Theorem 3.2) implies that $X_\kappa^{(d)}$ is a symmetric $\kappa$-concave random vector on $\mathbb{R}^d$.

**Part 3 (Finiteness everywhere).** Write $X_\kappa^{(d)} = (U, Y)$ with $U \sim \operatorname{Unif}[-1, 1]$ independent of $Y = (V_\alpha, W_3, \dots, W_d) \in \mathbb{R}^{d-1}$, where $Y$ has density
$$
f_Y(y) = 2 C_{d, \kappa} (1 + \|y\|_1)^{-\beta_d}, \qquad 2 C_{d, \kappa} = \frac{\prod_{k=0}^{d-2}(\alpha - 1 + k)}{2^{d-1}}.
$$
Fix any $a = (a_1, b) \in \mathbb{R} \times \mathbb{R}^{d-1}$ with $a \ne 0$.
- *Case $b = 0$:* Then $a_1 \ne 0$ and $\langle a, X_\kappa^{(d)} \rangle = a_1 U \sim \operatorname{Unif}[-|a_1|, |a_1|]$, so $M_p^{X_\kappa^{(d)}}(a) = 2|a_1| \in (0, \infty)$ for all $p \in [1, \infty]$.
- *Case $b \ne 0$:* Let $M := \|b\|_\infty > 0$ and pick $k \in \{1, \dots, d-1\}$ with $|b_k| = M$. Write $y = (y_{-k}, y_k)$ with $y_{-k} \in \mathbb{R}^{d-2}$. For every $z \in \mathbb{R}$, the marginal density of $\langle b, Y \rangle$ is
  $$
  f_{\langle b, Y \rangle}(z) = \frac{1}{M} \int_{\mathbb{R}^{d-2}} f_Y\!\left(y_{-k},\; \frac{z - \langle b_{-k}, y_{-k} \rangle}{b_k}\right) dy_{-k}.
  $$
  Whenever $\langle b, y \rangle = z$, the triangle inequality gives $|z| = |\langle b, y \rangle| \le M \|y\|_1$, so $\|y\|_1 \ge |z|/M$; simultaneously $\|y\|_1 \ge \|y_{-k}\|_1$. Averaging these two inequalities yields
  $$
  1 + \|y\|_1 \ge \left(1 + \frac{|z|}{2M}\right) + \frac{1}{2}\|y_{-k}\|_1.
  $$
  Substituting $u_j = y_j / 2$ ($dy_{-k} = 2^{d-2} du_{-k}$) and integrating out the $d - 2$ coordinates gives, for every $z \in \mathbb{R}$,
  $$
  f_{\langle b, Y \rangle}(z) \le \frac{2 C_{d, \kappa}}{M} \cdot 2^{d-2} \int_{\mathbb{R}^{d-2}} \left(1 + \frac{|z|}{2M} + \|u\|_1\right)^{-(\alpha + d - 2)} du
  = \frac{2^{d-3}(\alpha - 1)}{M}\left(1 + \frac{|z|}{2M}\right)^{-\alpha}.
  $$
  Now $\langle a, X_\kappa^{(d)} \rangle = a_1 U + \langle b, Y \rangle$ has density $f_a(z) = f_{\langle b, Y \rangle}(z)$ if $a_1 = 0$, and $f_a(z) = \frac{1}{2|a_1|}\int_{-|a_1|}^{|a_1|} f_{\langle b, Y \rangle}(z - t)\,dt$ if $a_1 \ne 0$. In either case:
  - $f_a$ is bounded above: $\|f_a\|_\infty \le \|f_{\langle b, Y \rangle}\|_\infty \le \frac{2^{d-3}(\alpha - 1)}{M} < \infty$. Hence $h_\infty(\langle a, X_\kappa^{(d)} \rangle) > -\infty$, and for every $p \in (1, \infty)$ we have $0 < \int_{\mathbb{R}} f_a^p \le \|f_a\|_\infty^{p-1} < \infty$, so $M_p^{X_\kappa^{(d)}}(a) \in (0, \infty)$ for all $p \in (1, \infty]$.
  - For all $|z| \ge 2|a_1|$ and $|t| \le |a_1|$, $|z - t| \ge |z|/2$, so $f_a(z) \le \frac{2^{d-3}(\alpha - 1)}{M}(1 + \frac{|z|}{4M})^{-\alpha} \le C_a (1 + |z|)^{-2}$ (since $\alpha \ge 2$). In particular, $\int_{\mathbb{R}} f_a(z)\ln(1 + |z|)\,dz < \infty$. Let $r(z) := \frac{1}{4}(1 + |z|)^{-3/2}$, which is a probability density on $\mathbb{R}$. By Gibbs' inequality ($-\int f_a \ln f_a \le -\int f_a \ln r$) and the boundedness of $f_a$,
    $$
    -\ln\|f_a\|_\infty \le h_1(\langle a, X_\kappa^{(d)} \rangle) \le \ln 4 + \frac{3}{2}\int_{\mathbb{R}} f_a(z)\ln(1 + |z|)\,dz < \infty,
    $$
    so $M_1^{X_\kappa^{(d)}}(a) \in (0, \infty)$ as well.

**Part 4.** The CDF $F_\alpha(t) = \int_{-\infty}^t g_\alpha(y)\,dy$ satisfies $F_\alpha(t) = 1 - q_\alpha(t)$ for $t \ge 0$ and $F_\alpha(t) = q_\alpha(-t)$ for $t \le 0$, where $q_\alpha(t) = \frac{1}{2}(1 + t)^{1-\alpha}$. Since $U \sim \operatorname{Unif}[-1, 1]$ is independent of $s V_\alpha$,
$$
f_{\alpha, s}(z) = \frac{1}{2}\int_{-1}^1 \frac{1}{s} g_\alpha\!\left(\frac{z - u}{s}\right) du = \frac{1}{2}\!\left(F_\alpha\!\left(\frac{z + 1}{s}\right) - F_\alpha\!\left(\frac{z - 1}{s}\right)\right),
$$
which is even, continuous, and evaluates immediately to the two displayed branches on $[0, 1]$ and $[1, \infty)$. Clearly $0 < f_{\alpha, s}(z) < 1/2$ for all $z \ge 0$. Differentiating on $(0, 1)$ gives $f_{\alpha, s}'(z) = \frac{1}{2s}\big(g_\alpha(\frac{1+z}{s}) - g_\alpha(\frac{1-z}{s})\big) < 0$ because $g_\alpha$ is strictly decreasing on $[0, \infty)$ and $1 + z > 1 - z > 0$; differentiating on $(1, \infty)$ gives $f_{\alpha, s}'(z) = \frac{1}{2s}\big(g_\alpha(\frac{z+1}{s}) - g_\alpha(\frac{z-1}{s})\big) < 0$ because $z + 1 > z - 1 > 0$. By continuity at $z = 1$, $f_{\alpha, s}$ is strictly decreasing on $[0, \infty)$.

**Part 5.** Clearly $N_p^{1/2}(U) = 2$ for all $p \in [1, \infty]$. For $V_\alpha$, $\|g_\alpha\|_\infty = g_\alpha(0) = \frac{\alpha - 1}{2}$, so $N_\infty^{1/2}(V_\alpha) = \frac{2}{\alpha - 1}$. For $p \in (1, \infty)$,
$$
\int_{\mathbb{R}} g_\alpha(v)^p\,dv = 2\left(\frac{\alpha - 1}{2}\right)^p \int_0^\infty (1 + v)^{-p\alpha}\,dv = \left(\frac{\alpha - 1}{2}\right)^{p - 1} \frac{\alpha - 1}{p\alpha - 1},
$$
raising to $\frac{1}{1 - p}$ yields $N_p^{1/2}(V_\alpha) = \frac{2}{\alpha - 1}\left(\frac{p\alpha - 1}{\alpha - 1}\right)^{\frac{1}{p - 1}}$. For $p = 1$, letting $Y = 1 + |V_\alpha|$ (density $(\alpha - 1)y^{-\alpha}$ on $[1, \infty)$) gives $\mathbb{E}[\ln Y] = \frac{1}{\alpha - 1}$, whence
$$
h_1(V_\alpha) = -\ln\!\left(\frac{\alpha - 1}{2}\right) + \alpha \mathbb{E}[\ln Y] = \ln\!\left(\frac{2}{\alpha - 1}\right) + \frac{\alpha}{\alpha - 1}, \qquad N_1^{1/2}(V_\alpha) = \frac{2}{\alpha - 1}\exp\!\left(\frac{\alpha}{\alpha - 1}\right).
$$
$\blacksquare$

---

## 3. Simultaneous Parameter-Free Refutation at $\kappa = -\infty$ (Theorem 1)

**Theorem 1.** *Fix any dimension $d \ge 2$ and let $X^{(d)} := X_{-\infty}^{(d)}$ be the single parameter-free symmetric $(-\infty)$-concave random vector from Lemma 1 ($\alpha = 2$, $\beta_d = d$). Then $M_p^{X^{(d)}}(a) \in (0, \infty)$ for all $a \in \mathbb{R}^d \setminus \{0\}$ and all $p \in [1, \infty]$, and:*

1. *(Exact $p = \infty$ equality face): For every $s \ge 0$,*
   $$
   M_\infty^{X^{(d)}}(e_1 + s e_2) = 2 + 2s = M_\infty^{X^{(d)}}(e_1) + M_\infty^{X^{(d)}}(s e_2).
   $$
2. *(Exact closed-form $p = 2$ law and necessary-and-sufficient violation interval): For every $s > 0$,*
   $$
   \int_{\mathbb{R}} f_{2, s}(z)^2\,dz = \frac{1}{2} + \frac{s}{4} - \frac{s(s + 2)^2}{8(s + 1)} \ln\!\left(1 + \frac{2}{s}\right).
   $$
   *Consequently, $M_2^{X^{(d)}}(e_1 + s e_2) > M_2^{X^{(d)}}(e_1) + M_2^{X^{(d)}}(s e_2)$ holds **if and only if***
   $$
   \psi(s) := \ln\!\left(1 + \frac{2}{s}\right) - \frac{2(s + 1)(3s + 7)}{(s + 2)^2(3s + 1)} > 0,
   $$
   *which holds if and only if $s \in (0, s_0)$, where $s_0 \in (0.27637, 0.27638)$ is the unique positive root of $\psi(s) = 0$.*
3. *(Exact closed-form $p = 3$ law): For every $s > 0$,*
   $$
   \int_{\mathbb{R}} f_{2, s}(z)^3\,dz = \frac{1}{4} + \frac{3s(2 - s^2)}{32(s + 1)} + \frac{3s(s + 2)(s^3 - 4s - 4)}{64(s + 1)^2} \ln\!\left(1 + \frac{2}{s}\right).
   $$
4. *(Universal non-asymptotic bounds and infinite-slope breakdown for ALL $p \in [1, \infty)$ simultaneously):*
   - *For every $p \in (1, \infty)$ and every $s > 0$, letting $I_p(s) := \int_{\mathbb{R}} f_{2, s}(z)^p\,dz$,*
     $$
     \frac{p}{2}\, s \ln\!\left(1 + \frac{2}{s}\right) - \left(\frac{p^2}{4} + \frac{1}{2^p(p - 1)}\right) s \;\le\; 1 - 2^{p - 1} I_p(s) \;\le\; \frac{p}{2}\, s \ln\!\left(1 + \frac{2}{s}\right),
     $$
     *and therefore*
     $$
     M_p^{X^{(d)}}(e_1 + s e_2) \ge 2 + \frac{p}{p - 1}\, s \ln\!\left(1 + \frac{2}{s}\right) - \frac{2}{p - 1}\left(\frac{p^2}{4} + \frac{1}{2^p(p - 1)}\right) s,
     $$
     *with exact asymptotic $M_p^{X^{(d)}}(e_1 + s e_2) = 2 + \frac{p}{p - 1} s \ln(1/s) + O_p(s)$ as $s \to 0^+$.*
   - *For $p = 1$ (Shannon entropy) and every $s \in (0, 1/4]$,*
     $$
     h_1(U + s V_2) - \ln 2 > \frac{s}{10}\left[\left(\ln\frac{5}{s}\right)^2 - (\ln 10)^2\right],
     $$
     *with exact asymptotic $h_1(U + s V_2) = \ln 2 + \frac{1}{4} s (\ln(1/s))^2 + O(s \ln(1/s))$ and $M_1^{X^{(d)}}(e_1 + s e_2) = 2 + \frac{1}{2} s (\ln(1/s))^2 + O(s \ln(1/s))$ as $s \to 0^+$.*
   - *Hence, for **every** $p \in [1, \infty)$ simultaneously,*
     $$
     \lim_{s \to 0^+} \frac{M_p^{X^{(d)}}(e_1 + s e_2) - M_p^{X^{(d)}}(e_1)}{s} = +\infty,
     $$
     *so $M_p^{X^{(d)}}$ fails the triangle inequality (and admits no local linear bound $M_p(e_1 + s e_2) \le M_p(e_1) + C s M_p(e_2)$ for any constant $C < \infty$) for every $p \in [1, \infty)$, refuting Conjecture 3.22 at $\kappa = -\infty$ for all $p \in [1, \infty)$ and all $d \ge 2$ simultaneously.*
5. *(Certified $\beta$-seminorm upper bounds strictly below $1$ at $\kappa = -\infty$):*
   - *At $p = 1, s = 1/25$: $N_1^{1/2}(U + \frac{1}{25} V_2) / (2 + \frac{2}{25} e^2) > 1.084$, ruling out every $\beta$-seminorm inequality $N_1^{\beta/2}(U+V) \le N_1^{\beta/2}(U) + N_1^{\beta/2}(V)$ with $\beta \ge 0.88$.*
   - *At $p = 2, s = 1/16$: $N_2^{1/2}(U + \frac{1}{16} V_2) / (19/8) > 1.0364$, ruling out every $\beta$-seminorm with $\beta \ge 0.93$.*
   - *At $p = 3, s = 1/12$: $N_3^{1/2}(U + \frac{1}{12} V_2) / (2 + \sqrt{5}/6) > 1.0292$, ruling out every $\beta$-seminorm with $\beta \ge 0.94$.*

### Proof of Theorem 1

By Lemma 1, the $(e_1, e_2)$-marginal of $X^{(d)}$ is $(U, V_2)$, so $M_p^{X^{(d)}}(e_1 + s e_2) = N_p^{1/2}(U + s V_2)$, $M_p^{X^{(d)}}(e_1) = 2$, and $M_p^{X^{(d)}}(s e_2) = s N_p^{1/2}(V_2)$. Setting $a := 1 + s$ and $L := \ln(1 + 2/s) = \ln\!\left(\frac{a+1}{a-1}\right)$, Lemma 1(4) gives at $\alpha = 2$:
$$
f_{2, s}(z) =
\begin{cases}
\dfrac{1}{2} - \dfrac{s}{4}\!\left(\dfrac{1}{a + z} + \dfrac{1}{a - z}\right) & (0 \le z \le 1), \\[10pt]
\dfrac{s}{4}\!\left(\dfrac{1}{s + w} - \dfrac{1}{s + 2 + w}\right) & (z = 1 + w,\; w \ge 0).
\end{cases}
$$

**Part 1.** For $s = 0$, $M_\infty^{X^{(d)}}(e_1) = 2$. For $s > 0$, since $f_{2, s}$ is even and decreasing on $[0, \infty)$, $\|f_{2, s}\|_\infty = f_{2, s}(0) = \frac{1}{2} - \frac{s}{2(1 + s)} = \frac{1}{2(1 + s)}$, whence $N_\infty^{1/2}(U + s V_2) = 2(1 + s) = 2 + 2s = N_\infty^{1/2}(U) + s N_\infty^{1/2}(V_2)$.

**Part 2.** Set $B(z) := \frac{1}{a + z} + \frac{1}{a - z}$ on $[0, 1]$ and $C(w) := \frac{1}{s + w} - \frac{1}{s + 2 + w}$ on $[0, \infty)$. Direct elementary integration using $\frac{2}{(a+z)(a-z)} = \frac{1}{a} B(z)$ and $\frac{2}{(s+w)(s+2+w)} = C(w)$ gives:
$$
\int_0^1 B(z)\,dz = L, \qquad
\int_0^1 B(z)^2\,dz = \frac{1}{a - 1} - \frac{1}{a + 1} + \frac{L}{a} = \frac{1}{s} - \frac{1}{s + 2} + \frac{L}{s + 1},
$$
$$
\int_0^\infty C(w)^2\,dw = \frac{1}{s} + \frac{1}{s + 2} - L.
$$
Therefore,
$$
\int_0^1 f_{2, s}(z)^2\,dz = \frac{1}{4} - \frac{s}{4} L + \frac{s^2}{16}\!\left(\frac{1}{s} - \frac{1}{s + 2} + \frac{L}{s + 1}\right), \qquad
\int_1^\infty f_{2, s}(z)^2\,dz = \frac{s^2}{16}\!\left(\frac{1}{s} + \frac{1}{s + 2} - L\right).
$$
Adding these two expressions cancels the $\frac{1}{s + 2}$ terms identically and doubling yields
$$
\int_{\mathbb{R}} f_{2, s}(z)^2\,dz = \frac{1}{2} + \frac{s}{4} - \frac{s(s + 2)^2}{8(s + 1)} L.
$$
By Lemma 1(5), $N_2^{1/2}(V_2) = 6$, so $N_2^{1/2}(U) + s N_2^{1/2}(V_2) = 2 + 6s$. Thus $N_2^{1/2}(U + s V_2) > 2 + 6s$ holds if and only if
$$
\frac{1}{2} + \frac{s}{4} - \frac{s(s + 2)^2}{8(s + 1)} L < \frac{1}{2 + 6s}
\iff \frac{s(3s + 7)}{4(3s + 1)} < \frac{s(s + 2)^2}{8(s + 1)} L
\iff \psi(s) > 0,
$$
where $\psi(s) = \ln(1 + 2/s) - \frac{2(s+1)(3s+7)}{(s+2)^2(3s+1)}$. Differentiating $\psi$ yields the exact rational identity
$$
\psi'(s) = -\frac{2}{s(s + 2)} - \frac{d}{ds}\!\left(\frac{6s^2 + 20s + 14}{3s^3 + 13s^2 + 16s + 4}\right) = \frac{8(2s - 1)}{s(s + 2)^3 (3s + 1)^2}
$$
(verified symbolically in `verify.py` Section 2). Hence $\psi$ is strictly decreasing on $(0, 1/2]$ and strictly increasing on $[1/2, \infty)$. Since $\lim_{s \to 0^+} \psi(s) = +\infty$, $\psi(1/2) = \ln 5 - \frac{204}{125} < 0$, and $\lim_{s \to \infty} \psi(s) = 0$, it follows that $\psi(s) < 0$ for all $s \ge 1/2$ and $\psi$ has a unique positive root $s_0 \in (0, 1/2)$, with $\psi(s) > 0 \iff s \in (0, s_0)$. Exact interval evaluation gives $\psi(27637/100000) > 0 > \psi(27638/100000)$, certifying $s_0 \in (0.27637, 0.27638)$.

**Part 3.** Expanding $f_{2, s}(z)^3 = (\frac{1}{2} - \frac{s}{4} B(z))^3$ on $[0, 1]$ and $f_{2, s}(1+w)^3 = (\frac{s}{4})^3 C(w)^3$ on $[0, \infty)$ requires only the cubic integrals:
- Using $\frac{3}{(a+z)^2(a-z)} + \frac{3}{(a+z)(a-z)^2} = \frac{6a}{(a^2 - z^2)^2} = \frac{3}{2a}\!\left(\frac{1}{(a+z)^2} + \frac{1}{(a-z)^2} + \frac{1}{a} B(z)\right)$,
  $$
  \int_0^1 B(z)^3\,dz = \frac{1}{2s^2} - \frac{1}{2(s + 2)^2} + \frac{3}{(s + 1)s(s + 2)} + \frac{3}{2(s + 1)^2} L.
  $$
- Using $-\frac{3}{(s+w)^2(s+2+w)} + \frac{3}{(s+w)(s+2+w)^2} = -\frac{3}{2}\!\left(\frac{1}{(s+w)^2} + \frac{1}{(s+2+w)^2}\right) + \frac{3}{2} C(w)$,
  $$
  \int_0^\infty C(w)^3\,dw = \frac{1}{2s^2} - \frac{1}{2(s + 2)^2} - \frac{3}{2}\!\left(\frac{1}{s} + \frac{1}{s + 2}\right) + \frac{3}{2} L.
  $$
Substituting into $2\left(\int_0^1 f_{2,s}^3 + \int_1^\infty f_{2,s}^3\right)$, the $\frac{1}{2s^2} - \frac{1}{2(s+2)^2}$ terms cancel identically and the rational and logarithmic coefficients simplify algebraically (verified in `verify.py` Section 2) to
$$
\int_{\mathbb{R}} f_{2, s}(z)^3\,dz = \frac{1}{4} + \frac{3s(2 - s^2)}{32(s + 1)} + \frac{3s(s + 2)(s^3 - 4s - 4)}{64(s + 1)^2} L.
$$

**Part 4.** *Case $p \in (1, \infty)$:* Write $\tilde{f}_s(z) := 2 f_{2, s}(z) \in (0, 1)$, so $2^{p - 1} I_p(s) = \int_0^\infty \tilde{f}_s(z)^p\,dz$ and
$$
1 - 2^{p - 1} I_p(s) = \int_0^1 \!\left[1 - (1 - u(z))^p\right] dz - \int_1^\infty \tilde{f}_s(z)^p\,dz, \qquad u(z) := \frac{s}{2} B(z) \in (0, 1).
$$
For every $u \in [0, 1]$ and $p > 1$, Bernoulli's inequality gives $(1 - u)^p \ge 1 - p u$, hence $1 - (1 - u)^p \le p u$. In the opposite direction, since $1 - u \le e^{-u}$ and $e^{-t} \le 1 - t + \frac{1}{2} t^2$ for all $t \ge 0$, we have $(1 - u)^p \le e^{-p u} \le 1 - p u + \frac{1}{2} p^2 u^2$, so $1 - (1 - u)^p \ge p u - \frac{1}{2} p^2 u^2$. Integrating over $[0, 1]$:
- $\int_0^1 u(z)\,dz = \frac{s}{2} L$,
- Using $(x + y)^2 \le 2(x^2 + y^2)$, $\int_0^1 u(z)^2\,dz \le \frac{s^2}{2}\int_0^1\!\left(\frac{1}{(a+z)^2} + \frac{1}{(a-z)^2}\right) dz = \frac{s^2}{2}\!\left(\frac{1}{s} - \frac{1}{s + 2}\right) \le \frac{s}{2}$.
On $[1, \infty)$, $0 < \tilde{f}_s(1 + w) = \frac{s}{2}\!\left(\frac{1}{s+w} - \frac{1}{s+2+w}\right) \le \frac{s}{2(s+w)}$, so
$$
0 < \int_1^\infty \tilde{f}_s(z)^p\,dz \le \int_0^\infty \left(\frac{s}{2(s + w)}\right)^p dw = \frac{s}{2^p (p - 1)}.
$$
Combining the two pieces yields, for every $p \in (1, \infty)$ and every $s > 0$,
$$
\frac{p}{2}\, s L - \left(\frac{p^2}{4} + \frac{1}{2^p (p - 1)}\right) s \;\le\; 1 - 2^{p - 1} I_p(s) \;\le\; \frac{p}{2}\, s L.
$$
Setting $\Delta := 1 - 2^{p - 1} I_p(s) \in (0, 1)$ (note $2^{p - 1} I_p(s) = \int_0^\infty \tilde{f}_s^p < \int_0^\infty \tilde{f}_s = 1$ since $0 < \tilde{f}_s < 1$ and $p > 1$), convexity of $t \mapsto (1 - t)^{-\frac{1}{p - 1}}$ on $[0, 1)$ yields $(1 - \Delta)^{-\frac{1}{p - 1}} \ge 1 + \frac{\Delta}{p - 1}$, whence
$$
M_p^{X^{(d)}}(e_1 + s e_2) = 2(1 - \Delta)^{-\frac{1}{p - 1}} \ge 2 + \frac{2\Delta}{p - 1} \ge 2 + \frac{p}{p - 1}\, s L - \frac{2}{p - 1}\left(\frac{p^2}{4} + \frac{1}{2^p(p - 1)}\right) s.
$$
Moreover, since $\Delta = \frac{p}{2} s \ln(1/s) + O_p(s)$ as $s \to 0^+$ and $(1 - \Delta)^{-\frac{1}{p-1}} = 1 + \frac{\Delta}{p-1} + O_p(\Delta^2)$, we obtain the sharp asymptotic $M_p^{X^{(d)}}(e_1 + s e_2) = 2 + \frac{p}{p-1} s \ln(1/s) + O_p(s)$.

*Case $p = 1$:* Setting $\phi(y) := -y \ln y > 0$ for $y \in (0, 1)$, we have
$$
h_1(U + s V_2) - \ln 2 = -2\int_0^\infty f_{2, s}(z)\ln(2 f_{2, s}(z))\,dz = \int_0^\infty \phi(\tilde{f}_s(z))\,dz.
$$
For $s \in (0, 1/4]$ and $w \in [2s, 1]$, we have $s + w \le \frac{3}{2} w$ and $s + w + 2 \le \frac{13}{4}$, so $(s+w)(s+w+2) \le \frac{39}{8} w < 5 w$, while $(s+w)(s+w+2) > 2w$. Hence $\frac{s}{5w} \le \tilde{f}_s(1 + w) = \frac{s}{(s+w)(s+w+2)} \le \frac{s}{2w} \le \frac{1}{4} < \frac{1}{e}$. Since $\phi$ is strictly positive on $(0, 1)$ and strictly increasing on $(0, 1/e]$,
$$
h_1(U + s V_2) - \ln 2 > \int_{2s}^1 \phi\!\left(\frac{s}{5w}\right) dw = \frac{s}{5} \int_{2s}^1 \frac{1}{w}\ln\!\left(\frac{5w}{s}\right) dw = \frac{s}{10}\left[\left(\ln\frac{5}{s}\right)^2 - (\ln 10)^2\right].
$$
To obtain the sharp leading constant $\frac{1}{4}$ as $s \to 0^+$, split $\int_0^\infty \phi(\tilde{f}_s(z))\,dz$ into four regions:
- On $[0, 1]$, $\phi(1 - u) \le u$ (since $\eta(u) := u + (1-u)\ln(1-u)$ has $\eta(0) = 0$ and $\eta'(u) = -\ln(1-u) \ge 0$), so $\int_0^1 \phi(1 - u(z))\,dz \le \int_0^1 u(z)\,dz = \frac{s}{2} L = O(s\ln(1/s))$.
- On $[1, 1 + 4s]$, $\phi(\tilde{f}_s) \le 1/e$, so the integral is $\le 4s/e = O(s)$.
- On $[2, \infty)$ ($w \ge 1$), $\tilde{f}_s(1 + w) \le \frac{s}{w^2} \le \frac{1}{4} < \frac{1}{e}$, so $\int_1^\infty \phi(\tilde{f}_s(1+w))\,dw \le \int_1^\infty \frac{s}{w^2}\ln\!\left(\frac{w^2}{s}\right) dw = s(\ln(1/s) + 2) = O(s\ln(1/s))$.
- On $[1 + 4s, 2]$ ($w \in [4s, 1]$), for $s \in (0, 1/4]$ we have $a := s/w \le 1/4$ and $b := (s+w)/2 \le 5/8$, so $\tilde{f}_s(1 + w) = \frac{s}{2w(1+a)(1+b)}$ satisfies $\frac{32}{65}\frac{s}{2w} \le \tilde{f}_s(1 + w) \le \frac{s}{2w} \le \frac{1}{8}$ and $0 \le \frac{s}{2w} - \tilde{f}_s(1+w) \le \frac{s}{2w}(a + b)$ (since $(1+a)^{-1}(1+b)^{-1} \ge (1-a)(1-b) \ge 1 - a - b$). On $[\frac{32}{65}\frac{s}{2w}, \frac{s}{2w}] \subseteq (0, 1/8]$, $|\phi'(y)| = |1 + \ln y| \le \ln\!\left(\frac{65 w}{16 s}\right)$, so by the Mean Value Theorem, $|\phi(\tilde{f}_s(1+w)) - \phi(\frac{s}{2w})| \le \frac{s}{2w}\left(\frac{s}{w} + \frac{s+w}{2}\right)\ln\!\left(\frac{65 w}{16 s}\right)$, whose integral over $[4s, 1]$ is $O(s\ln(1/s))$. Integrating $\phi(\frac{s}{2w}) = \frac{s}{2w}\ln(\frac{2w}{s})$ over $[4s, 1]$ yields $\frac{1}{4} s(\ln(1/s))^2 + O(s\ln(1/s))$.
Hence $h_1(U + s V_2) = \ln 2 + \frac{1}{4} s (\ln(1/s))^2 + O(s \ln(1/s))$, and exponentiating gives $M_1^{X^{(d)}}(e_1 + s e_2) = 2 + \frac{1}{2} s (\ln(1/s))^2 + O(s\ln(1/s))$. In every case $p \in [1, \infty)$, $\lim_{s \to 0^+} (M_p^{X^{(d)}}(e_1 + s e_2) - 2)/s = +\infty$.

**Part 5.** The three certified finite-$s$ ratios and $\beta$-seminorm exclusions are established by pure-`Fraction` exact interval arithmetic in `verify.py` (Sections 2 and 3): at $p = 2, s = 1/16$ and $p = 3, s = 1/12$ via the exact closed forms of Parts 2–3 (cross-checked by independent monotone-envelope Riemann upper bounds), and at $p = 1, s = 1/25$ via monotone concavity Riemann lower bounds dropping the strictly positive tail $[1000, \infty)$. $\blacksquare$

---

## 4. Exact Finite-$\kappa$ Strip–Pareto Refutation Frontier for All $p \in [1, \infty)$ (Theorem 2)

**Theorem 2.** *Fix any dimension $d \ge 2$ and $\kappa \in (-\infty, 0)$, with $\alpha = 2 - 1/\kappa \in (2, \infty)$, and let $X_\kappa^{(d)}$ be the symmetric $\kappa$-concave random vector of Lemma 1 (with $(e_1, e_2)$-marginal $(U, V_\alpha)$). Write $\mathcal{R}(p, \alpha) := N_p^{1/2}(V_\alpha)$. Then:*

1. *(Exact right derivative at $s = 0^+$ and general atomic-valid $p = 2$ Gini formula): For every $p \in [1, \infty)$ and $\alpha > 2$,*
   $$
   \left.\frac{d^+}{ds} N_p^{1/2}(U + s V_\alpha)\right|_{s = 0^+} = \mathcal{L}(p, \alpha) :=
   \begin{cases}
   2 \displaystyle\int_0^\infty h_2(q_\alpha(v))\,dv & (p = 1), \\[10pt]
   \dfrac{2}{p - 1} \displaystyle\int_0^\infty \!\left[1 - (1 - q_\alpha(v))^p - q_\alpha(v)^p\right] dv & (p \in (1, \infty)),
   \end{cases}
   $$
   *where $q_\alpha(v) = \frac{1}{2}(1 + v)^{1 - \alpha}$ and $h_2(q) = -q\ln q - (1 - q)\ln(1 - q)$. Moreover, at $p = 2$, for **any** real random variable $V$ (including atomic or singular laws) with $\mathbb{E}[|V|] < \infty$ independent of $U \sim \operatorname{Unif}[-1, 1]$,*
   $$
   \left.\frac{d^+}{ds} N_2^{1/2}(U + s V)\right|_{s = 0^+} = \mathbb{E}[|V_1 - V_2|] \qquad (V_1, V_2 \stackrel{\text{i.i.d.}}{\sim} V),
   $$
   *which for $V = V_\alpha$ evaluates in closed form to $\mathcal{L}(2, \alpha) = \dfrac{3\alpha - 4}{(\alpha - 2)(2\alpha - 3)}$.*
2. *(Existence, finiteness, and uniqueness of the strip–Pareto derivative-violation threshold $\alpha_*(p) \in (2, \infty)$): For **every** fixed finite $p \in [1, \infty)$, the ratio $\alpha \mapsto \mathcal{L}(p, \alpha)/\mathcal{R}(p, \alpha)$ is strictly decreasing on $(2, \infty)$, with $\lim_{\alpha \to \infty} \mathcal{L}(p, \alpha)/\mathcal{R}(p, \alpha) < 1$ and $\lim_{\alpha \to 2^+} \mathcal{L}(p, \alpha)/\mathcal{R}(p, \alpha) = +\infty$. Consequently, there exists a **unique** finite threshold $\alpha_*(p) \in (2, \infty)$—equivalently $\kappa_*(p) := -\frac{1}{\alpha_*(p) - 2} \in (-\infty, 0)$—such that*
   $$
   \mathcal{L}(p, \alpha) > \mathcal{R}(p, \alpha) \iff \alpha \in (2, \alpha_*(p)) \iff \kappa \in (-\infty, \kappa_*(p)),
   $$
   *with equality at $\alpha = \alpha_*(p)$ and strict reverse inequality for all $\alpha > \alpha_*(p)$. Thus $\kappa_*(p)$ (equivalently $\alpha_*(p)$) is the **exact derivative-violation threshold for the strip–Pareto family $(U, V_\alpha)$** (not claimed to be the unknown global supremum of the failure range over all symmetric $\kappa$-concave laws), and Conjecture 3.22 fails for every $\kappa \in [-\infty, \kappa_*(p))$ and every $d \ge 2$.*
3. *(Exact algebraic cubic frontier at $p = 2$):*
   $$
   \mathcal{L}(2, \alpha) > \mathcal{R}(2, \alpha) \iff 5\alpha^3 - 22\alpha^2 + 27\alpha - 8 < 0 \iff 2 < \alpha < \alpha_*(2),
   $$
   *where $\alpha_*(2) \in (2.488171, 2.488172)$ is the unique real root in $(2, \infty)$ of $5\alpha^3 - 22\alpha^2 + 27\alpha - 8 = 0$. Equivalently, in $u := -\kappa = |\kappa| > 0$, $\mathcal{L}(2, \alpha) > \mathcal{R}(2, \alpha) \iff 2u^3 + u^2 - 8u - 5 > 0 \iff \kappa < \kappa_*(2)$, where $\kappa_*(2) = -u_*(2) \in (-2.048463, -2.048462)$ is the unique negative root of $2|\kappa|^3 + |\kappa|^2 - 8|\kappa| - 5 = 0$. Consequently, Conjecture 3.22 is **false** at $p = 2$ for every $\kappa \in [-\infty, \kappa_*(2))$ and every $d \ge 2$.*
4. *(Conclusively certified Shannon frontier at $p = 1$): $\mathcal{L}(1, \alpha) > \mathcal{R}(1, \alpha)$ holds at $\alpha = 27/10$ ($\kappa = -10/7$) and fails at $\alpha = 271/100$ ($\kappa = -100/71$). Combined with the strict monotonicity and uniqueness of Part 2, these opposite endpoint signs conclusively certify that the unique strip–Pareto Shannon threshold satisfies $\alpha_*(1) \in (2.70, 2.71)$, equivalently $\kappa_*(1) \in (-10/7, -100/71) \approx -1.4242$. In particular, Conjecture 3.22 is **false** at $p = 1$ for all $\kappa \le -10/7$ and all $d \ge 2$.*
5. *(Explicit universal finite-$\kappa$ refutation strip and sharp large-$p$ asymptotic; adopting the boundary convention $\mathcal{L}(p, 2) := +\infty$ from Theorem 1 at $\kappa = -\infty$):*
   - *For every $p \in [1, 2]$ and every $\kappa \in [-\infty, -10]$ ($\alpha \in [2, 21/10]$), $\mathcal{L}(p, \alpha) > \mathcal{R}(p, \alpha)$ (so $\kappa_*(p) > -10$).*
   - *For every $p \in [2, \infty)$ and every $\kappa \in [-\infty, -20 \ln p]$ ($\alpha \in [2, 2 + \frac{1}{20\ln p}]$), $\mathcal{L}(p, \alpha) > \mathcal{R}(p, \alpha)$ (so $\kappa_*(p) > -20\ln p$).*
   - *For all $p \ge 2$ and $\delta = \alpha - 2 > 0$, we have the sharp two-sided bounds*
     $$
     \frac{p}{2(p - 1)} \cdot \frac{p^{-\frac{\delta}{1 + \delta}}}{\delta} \;\le\; \mathcal{L}(p, 2 + \delta) \;\le\; \frac{p}{p - 1} \cdot \frac{1 + \delta}{\delta} \cdot \left(\frac{p}{2}\right)^{-\frac{\delta}{1 + \delta}},
     $$
     *which imply $\alpha_*(p) - 2 = (1 + o(1))\dfrac{\ln\ln p}{\ln p}$ and $\kappa_*(p) = -(1 + o(1))\dfrac{\ln p}{\ln\ln p}$ as $p \to \infty$.*
6. *(Machine-certified finite-$\kappa$, finite-$s$ counterexamples): Strict violations $N_p^{1/2}(U + s V_\alpha) > N_p^{1/2}(U) + s N_p^{1/2}(V_\alpha)$ are certified with pure-`Fraction` interval arithmetic in `verify.py` (Section 5) at:*
   - *$p = 1, \kappa = -5$ ($\alpha = 11/5$), $s = 1/20$ (ratio $> 1.030$);*
   - *$p = 1, \kappa = -2$ ($\alpha = 5/2$), $s = 1/100$ (ratio $> 1.002$);*
   - *$p = 2, \kappa = -10$ ($\alpha = 21/10$), $s = 1/20$ (ratio $> 1.015$);*
   - *$p = 2, \kappa = -3$ ($\alpha = 7/3$), $s = 1/100$ (ratio $> 1.001$);*
   - *$p = 3, \kappa = -10$ ($\alpha = 21/10$), $s = 1/20$ (ratio $> 1.012$).*

### Proof of Theorem 2

**Part 1 (Dominated Convergence proof of exact right derivatives and general $p = 2$ Gini formula).**
*General $p = 2$ Gini formula (valid for arbitrary, including atomic, $V$):* Let $V$ be any real random variable with $\mathbb{E}[|V|] < \infty$ independent of $U \sim \operatorname{Unif}[-1, 1]$, and let $V_1, V_2 \stackrel{\text{i.i.d.}}{\sim} V$. Since $U$ has bounded density $f_U(u) = \frac{1}{2}\mathbf{1}_{[-1, 1]}(u)$, for every $s > 0$ the sum $U + s V$ has bounded density $f_{U + s V}(x) = \mathbb{E}[f_U(x - s V)] \in [0, 1/2]$. By Fubini–Tonelli (all integrands are nonnegative) and the exact triangular overlap identity $\int_{\mathbb{R}} f_U(x - a) f_U(x - b)\,dx = \frac{1}{4}(2 - |a - b|)_+ = \frac{1}{2}(1 - |a - b|/2)_+$ (the density of $U_1 - U_2$ evaluated at $a - b$),
$$
2\int_{\mathbb{R}} f_{U + s V}(x)^2\,dx
= 2\,\mathbb{E}\!\left[\int_{\mathbb{R}} f_U(x - s V_1)\, f_U(x - s V_2)\,dx\right]
= \mathbb{E}\!\left[\left(1 - \frac{s|V_1 - V_2|}{2}\right)_+\right].
$$
Since $1 - (1 - y)_+ = \min(y, 1)$ for all $y \ge 0$, dividing by $s > 0$ yields the exact identity
$$
\frac{1 - 2\int_{\mathbb{R}} f_{U + s V}(x)^2\,dx}{s} = \mathbb{E}\!\left[\min\!\left(\frac{|V_1 - V_2|}{2},\; \frac{1}{s}\right)\right].
$$
For every $s > 0$, $0 \le \min(|V_1 - V_2|/2, 1/s) \le |V_1 - V_2|/2$, where $\mathbb{E}[|V_1 - V_2|] \le 2\mathbb{E}[|V|] < \infty$, and as $s \to 0^+$ the integrand converges pointwise (monotonically upward) to $|V_1 - V_2|/2$. By the Dominated Convergence Theorem,
$$
\lim_{s \to 0^+} \frac{1 - 2\int_{\mathbb{R}} f_{U + s V}(x)^2\,dx}{s} = \frac{1}{2}\mathbb{E}[|V_1 - V_2|].
$$
Hence $N_2^{1/2}(U + s V) = \left(\int_{\mathbb{R}} f_{U + s V}^2\right)^{-1} = 2\left(1 - s\bigl(\frac{1}{2}\mathbb{E}[|V_1 - V_2|] + o(1)\bigr)\right)^{-1} = 2 + \mathbb{E}[|V_1 - V_2|]\,s + o(s)$, giving $\left.\frac{d^+}{ds} N_2^{1/2}(U + s V)\right|_{s = 0^+} = \mathbb{E}[|V_1 - V_2|]$ without any continuity or density assumption on $V$.

*General $p \in [1, \infty)$ for $V = V_\alpha$ ($\alpha > 2$):* Let $\bar{F}(v) := q_\alpha(v) = \frac{1}{2}(1 + v)^{1 - \alpha} \in (0, 1/2]$ on $[0, \infty)$ (which satisfies $\int_0^\infty q_\alpha(v)\,dv = \frac{1}{2(\alpha - 2)} < \infty$). Setting $\tilde{f}_s(z) := 2 f_{\alpha, s}(z)$ and changing variables $z = 1 - s v$ on $[0, 1]$ ($v \in [0, 1/s]$) and $z = 1 + s v$ on $[1, \infty)$ ($v \in [0, \infty)$), Lemma 1(4) gives:
$$
\tilde{f}_s(1 - s v) = 1 - u_s(v), \quad u_s(v) := \bar{F}(v) + \bar{F}\!\left(\frac{2}{s} - v\right) \in [0, 1] \qquad (v \in [0, 1/s]),
$$
$$
\tilde{f}_s(1 + s v) = w_s(v) := \bar{F}(v) - \bar{F}\!\left(\frac{2}{s} + v\right) \in [0, \bar{F}(v)] \qquad (v \in [0, \infty)).
$$
**Crucial uniform domination bound:** For every $v \in [0, 1/s]$, we have $\frac{2}{s} - v \ge \frac{1}{s} \ge v$, and since $\bar{F}$ is non-increasing on $[0, \infty)$, $\bar{F}(2/s - v) \le \bar{F}(v)$. Hence
$$
0 \le u_s(v) \le 2\bar{F}(v) \qquad \forall v \in [0, 1/s],\; \forall s > 0.
$$

- *For $p \in (1, \infty)$:* We have
  $$
  \frac{1 - 2^{p - 1} \int_{\mathbb{R}} f_{\alpha, s}(z)^p\,dz}{s} = \int_0^\infty \left[\mathbf{1}_{v \le 1/s}\!\left(1 - (1 - u_s(v))^p\right) - w_s(v)^p\right] dv.
  $$
  As $s \to 0^+$, for every fixed $v > 0$, $\bar{F}(2/s \pm v) \to 0$, so the integrand converges pointwise to $1 - (1 - q_\alpha(v))^p - q_\alpha(v)^p$. Moreover, by Bernoulli's inequality $0 \le 1 - (1 - u_s(v))^p \le p u_s(v) \le 2p q_\alpha(v)$, and $0 \le w_s(v)^p \le q_\alpha(v)^p \le q_\alpha(v)$. Thus the absolute value of the integrand is dominated for all $s > 0$ by $(2p + 1) q_\alpha(v) \in L^1([0, \infty))$. By Lebesgue's Dominated Convergence Theorem,
  $$
  \lim_{s \to 0^+} \frac{1 - 2^{p - 1} \int_{\mathbb{R}} f_{\alpha, s}^p}{s} = J_p(\alpha) := \int_0^\infty \!\left[1 - (1 - q_\alpha(v))^p - q_\alpha(v)^p\right] dv.
  $$
  Since $N_p^{1/2}(U + s V_\alpha) = 2\left(1 - s(J_p(\alpha) + o(1))\right)^{-\frac{1}{p - 1}} = 2 + \frac{2}{p - 1} J_p(\alpha) s + o(s)$, we obtain $\left.\frac{d^+}{ds} N_p^{1/2}(U + s V_\alpha)\right|_{s=0^+} = \frac{2}{p - 1} J_p(\alpha) = \mathcal{L}(p, \alpha)$.
  At $p = 2$, $1 - (1 - q_\alpha)^2 - q_\alpha^2 = 2 q_\alpha(1 - q_\alpha)$ evaluates explicitly to
  $$
  \mathcal{L}(2, \alpha) = 4\int_0^\infty \!\left[\frac{1}{2}(1 + v)^{1 - \alpha} - \frac{1}{4}(1 + v)^{2 - 2\alpha}\right] dv = \frac{2}{\alpha - 2} - \frac{1}{2\alpha - 3} = \frac{3\alpha - 4}{(\alpha - 2)(2\alpha - 3)},
  $$
  matching $\mathbb{E}[|V_1 - V_2|] = \int_{-\infty}^\infty 2 F_{V_\alpha}(v)(1 - F_{V_\alpha}(v))\,dv = 4\int_0^\infty q_\alpha(v)(1 - q_\alpha(v))\,dv$.
- *For $p = 1$:* Writing $\phi(t) := -t \ln t$ on $[0, 1]$,
  $$
  \frac{h_1(U + s V_\alpha) - \ln 2}{s} = \int_0^\infty \!\left[\mathbf{1}_{v \le 1/s}\,\phi(1 - u_s(v)) + \phi(w_s(v))\right] dv.
  $$
  As $s \to 0^+$, the integrand converges pointwise to $\phi(1 - q_\alpha(v)) + \phi(q_\alpha(v)) = h_2(q_\alpha(v))$. For domination: (i) $0 \le \phi(1 - u_s(v)) \le u_s(v) \le 2 q_\alpha(v) \in L^1([0, \infty))$, and (ii) since $0 \le w_s(v) \le q_\alpha(v) \le 1/2$ and $\phi$ is increasing on $[0, 1/e]$ with maximum $1/e$ on $[0, 1/2]$, we have $\phi(w_s(v)) \le \frac{1}{e}\mathbf{1}_{q_\alpha(v) > 1/e} + \phi(q_\alpha(v))\mathbf{1}_{q_\alpha(v) \le 1/e}$, which belongs to $L^1([0, \infty))$ because $\{v : q_\alpha(v) > 1/e\}$ is bounded and $\phi(q_\alpha(v)) = \frac{1}{2}(1+v)^{1-\alpha}(\ln 2 + (\alpha - 1)\ln(1+v))$ is integrable for every $\alpha > 2$. By Dominated Convergence, $\lim_{s \to 0^+} (h_1(U + s V_\alpha) - \ln 2)/s = \int_0^\infty h_2(q_\alpha(v))\,dv$, so $\left.\frac{d^+}{ds} N_1^{1/2}(U + s V_\alpha)\right|_{s=0^+} = 2\int_0^\infty h_2(q_\alpha(v))\,dv = \mathcal{L}(1, \alpha)$.

Notice that whenever $\mathcal{L}(p, \alpha) > \mathcal{R}(p, \alpha) = N_p^{1/2}(V_\alpha)$, there exists $s_1 > 0$ such that for all $s \in (0, s_1)$, $N_p^{1/2}(U + s V_\alpha) > 2 + s N_p^{1/2}(V_\alpha) = N_p^{1/2}(U) + N_p^{1/2}(s V_\alpha)$, refuting Conjecture 3.22 at $\kappa = -\frac{1}{\alpha - 2}$ (and hence at every $\kappa' \le \kappa$ by monotonicity of Borell's hierarchy).

**Part 2 (Existence, finiteness, and uniqueness of the strip–Pareto threshold $\alpha_*(p) \in (2, \infty)$).**
Fix any finite $p \in [1, \infty)$ and reparameterize $\alpha \in (2, \infty)$ by $b := \frac{1}{\alpha - 1} \in (0, 1)$ (so $\alpha = 1 + 1/b$ is strictly decreasing in $b$). Substituting $q = q_\alpha(v) = \frac{1}{2} e^{-t}$ ($t \in (0, \infty)$) gives $1 + v = e^{b t}$ and $dv = b e^{b t}\,dt$, so
$$
\mathcal{L}(p, \alpha) = 2 b\, S_p(b), \qquad S_p(b) := \int_0^\infty e^{b t} \psi_p(q(t))\,dt, \qquad q(t) := \frac{1}{2} e^{-t},
$$
where $\psi_1(q) := h_2(q) = -q\ln q - (1 - q)\ln(1 - q)$ and $\psi_p(q) := \frac{1 - (1 - q)^p - q^p}{p - 1}$ for $p > 1$. Meanwhile, since $\frac{2}{\alpha - 1} = 2 b$, $\frac{\alpha}{\alpha - 1} = 1 + b$, and $\frac{p\alpha - 1}{\alpha - 1} = p + (p - 1)b$, Lemma 1(5) gives
$$
\mathcal{R}(p, \alpha) = 2 b\, C_p(b), \qquad C_p(b) :=
\begin{cases}
e^{1 + b} & (p = 1), \\
\left(p + (p - 1)b\right)^{\frac{1}{p - 1}} & (p \in (1, \infty)).
\end{cases}
$$
Hence $\mathcal{L}(p, \alpha)/\mathcal{R}(p, \alpha) = S_p(b)/C_p(b)$ for every $b \in (0, 1)$.

- *Regularity and strict logarithmic-derivative inequality:* For every $q \in (0, 1/2]$, $\psi_p(q) < \frac{p}{p - 1} q = \frac{p}{2(p - 1)} e^{-t}$ when $p > 1$ (by Bernoulli's inequality $(1 - q)^p \ge 1 - p q$), and $\psi_1(q) \le q(\ln(1/q) + 1) = \frac{1}{2} e^{-t}(t + \ln 2 + 1)$ (proved via $g_2(q) := q + (1 - q)\ln(1 - q) \ge 0$ below). Thus for every $b_0 \in (0, 1)$, both $e^{b t}\psi_p(q(t))$ and $t e^{b t}\psi_p(q(t))$ are uniformly dominated on $b \in [0, b_0]$ by integrable functions on $(0, \infty)$. By Dominated Convergence, $S_p$ is continuous on $[0, 1)$ and $C^1$ on $(0, 1)$ with $S_p'(b) = \int_0^\infty t\, e^{b t}\psi_p(q(t))\,dt$.

  Now observe that $\psi_p$ is strictly concave on $[0, 1/2]$ with $\psi_p(0) = 0$: indeed, $\psi_1''(q) = -\frac{1}{q(1 - q)} < 0$ and $\psi_p''(q) = -p[(1 - q)^{p - 2} + q^{p - 2}] < 0$ for all $p > 1$ and $q \in (0, 1/2]$. Consequently, the secant slope $q \mapsto \psi_p(q)/q$ is strictly decreasing on $(0, 1/2]$, and therefore
  $$
  w_p(t) := \frac{\psi_p(q(t))}{q(t)}
  $$
  is strictly increasing on $(0, \infty)$. Writing $e^{b t}\psi_p(q(t)) = \frac{1}{2} e^{-(1 - b)t} w_p(t)$ and letting $d\nu_b(t) := (1 - b) e^{-(1 - b)t}\,dt$ denote the $\operatorname{Exp}(1 - b)$ probability measure on $(0, \infty)$, both $t \mapsto t$ and $t \mapsto w_p(t)$ are strictly increasing with $T, w_p(T), T w_p(T) \in L^1(\nu_b)$. By Chebyshev's association inequality ($\mathbb{E}_{\nu_b}[(T - T')(w_p(T) - w_p(T'))] > 0$ for i.i.d. $T, T' \sim \nu_b$),
  $$
  \frac{d}{db}\ln S_p(b) = \frac{\int_0^\infty t\, e^{b t}\psi_p(q(t))\,dt}{\int_0^\infty e^{b t}\psi_p(q(t))\,dt}
  = \frac{\mathbb{E}_{\nu_b}[T\, w_p(T)]}{\mathbb{E}_{\nu_b}[w_p(T)]}
  > \mathbb{E}_{\nu_b}[T]
  = \frac{\int_0^\infty t\, e^{-(1 - b)t}\,dt}{\int_0^\infty e^{-(1 - b)t}\,dt}
  = \frac{1}{1 - b}.
  $$
  On the other hand, for every $p \in [1, \infty)$ and every $b \in (0, 1)$,
  $$
  \frac{d}{db}\ln C_p(b) = \frac{1}{p + (p - 1)b} \le 1 < \frac{1}{1 - b}.
  $$
  Subtracting yields $\frac{d}{db}\ln\!\left(\frac{S_p(b)}{C_p(b)}\right) > \frac{1}{1 - b} - 1 = \frac{b}{1 - b} > 0$ on $(0, 1)$, so $b \mapsto S_p(b)/C_p(b)$ is **strictly increasing** on $[0, 1)$ (equivalently, $\alpha \mapsto \mathcal{L}(p, \alpha)/\mathcal{R}(p, \alpha)$ is **strictly decreasing** on $(2, \infty)$).

- *Endpoint behavior at $b = 0$ ($\alpha \to \infty$):* Substituting $q = \frac{1}{2} e^{-t}$ gives $S_p(0) = \int_0^{1/2} \frac{\psi_p(q)}{q}\,dq$, while $C_1(0) = e$ and $C_p(0) = p^{\frac{1}{p - 1}}$ for $p > 1$. Note that for every fixed $q \in (0, 1/2]$, $\phi_q(p) := 1 - (1 - q)^p - q^p$ satisfies $\phi_q(1) = 0$ and $\phi_q''(p) = -(1 - q)^p(\ln(1 - q))^2 - q^p(\ln q)^2 < 0$, so $p \mapsto \psi_p(q)$ is strictly decreasing on $[1, \infty)$ with limit $\psi_1(q) = h_2(q)$ as $p \to 1^+$; likewise $p \mapsto C_p(0) = \exp\!\left(\frac{\ln(1 + (p - 1))}{p - 1}\right)$ is strictly decreasing on $[1, \infty)$ because $x \mapsto \frac{\ln(1 + x)}{x}$ is strictly decreasing on $(0, \infty)$.
  - For $p \in [1, 2]$: using $\psi_p(q) \le \psi_1(q) = h_2(q) \le q(\ln(1/q) + 1)$ on $(0, 1/2]$,
    $$
    S_p(0) \le S_1(0) \le \int_0^{1/2} \!\left(\ln\frac{1}{q} + 1\right) dq = 1 + \frac{1}{2}\ln 2 < \frac{3}{2} < 2 = C_2(0) \le C_p(0).
    $$
  - For $p \ge 2$: using $\psi_p(q) < \frac{p}{p - 1} q$ on $(0, 1/2]$,
    $$
    S_p(0) < \int_0^{1/2} \frac{p}{p - 1}\,dq = \frac{p}{2(p - 1)} \le 1 < p^{\frac{1}{p - 1}} = C_p(0).
    $$
  Hence $S_p(0)/C_p(0) < 1$ for every $p \in [1, \infty)$.

- *Endpoint behavior as $b \uparrow 1$ ($\alpha \downarrow 2$):* Since $w_p$ is strictly increasing on $(0, \infty)$, $w_p(t) > w_p(0^+) = 2\psi_p(1/2) > 0$ for all $t > 0$ (where $\psi_1(1/2) = \ln 2 > 0$ and $\psi_p(1/2) = \frac{1 - 2^{1 - p}}{p - 1} > 0$ for $p > 1$). Therefore
  $$
  S_p(b) = \frac{1}{2}\int_0^\infty e^{-(1 - b)t} w_p(t)\,dt > \psi_p(1/2)\int_0^\infty e^{-(1 - b)t}\,dt = \frac{\psi_p(1/2)}{1 - b} \xrightarrow{b \uparrow 1} +\infty,
  $$
  while $C_p(b) \le C_p(1) \le e^2$ uniformly for $b \in [0, 1)$. Thus $\lim_{b \uparrow 1} S_p(b)/C_p(b) = +\infty$.

By continuity and strict monotonicity of $b \mapsto S_p(b)/C_p(b)$ on $[0, 1)$, there exists a **unique** $b_*(p) \in (0, 1)$ with $S_p(b_*(p)) = C_p(b_*(p))$, yielding the unique finite strip–Pareto threshold $\alpha_*(p) = 1 + 1/b_*(p) \in (2, \infty)$ and $\kappa_*(p) = -\frac{1}{\alpha_*(p) - 2} = -\frac{b_*(p)}{1 - b_*(p)} \in (-\infty, 0)$ with all stated sign properties.

**Part 3 ($p = 2$ cubic frontier).** Clearing the strictly positive denominator $(\alpha - 2)(2\alpha - 3)(\alpha - 1)^2$ for $\alpha > 2$:
$$
\mathcal{L}(2, \alpha) - \mathcal{R}(2, \alpha) = \frac{(3\alpha - 4)(\alpha - 1)^2 - 2(2\alpha - 1)(\alpha - 2)(2\alpha - 3)}{(\alpha - 2)(2\alpha - 3)(\alpha - 1)^2}
= \frac{-(5\alpha^3 - 22\alpha^2 + 27\alpha - 8)}{(\alpha - 2)(2\alpha - 3)(\alpha - 1)^2}.
$$
Setting $\alpha = 2 + 1/u$ ($u = -\kappa > 0$) and multiplying $-(5\alpha^3 - 22\alpha^2 + 27\alpha - 8)$ by $u^3$ gives $P(u) := 2u^3 + u^2 - 8u - 5$. Its derivative $P'(u) = 6u^2 + 2u - 8 = 2(u - 1)(3u + 4)$ is $\le 0$ on $[0, 1]$ and $> 0$ on $(1, \infty)$. Since $P(0) = -5 < 0$ and $P(1) = -10 < 0$, $P$ is strictly negative on $[0, 1]$ and strictly increasing from $-10$ to $+\infty$ on $[1, \infty)$, yielding a unique positive root $u_*(2) \in (1, \infty)$ (and hence a unique root $\alpha_*(2) = 2 + 1/u_*(2) \in (2, \infty)$ of $Q(\alpha) := 5\alpha^3 - 22\alpha^2 + 27\alpha - 8$, with $Q(\alpha) < 0$ on $(2, \alpha_*(2))$ and $Q(\alpha) > 0$ on $(\alpha_*(2), \infty)$). Direct exact rational evaluations of both cubics (`verify.py` Section 5) certify $P(2.048462) < 0 < P(2.048463)$ and $Q(2.488171) < 0 < Q(2.488172)$, proving $u_*(2) \in (2.048462, 2.048463)$ and $\alpha_*(2) \in (2.488171, 2.488172)$.

**Part 4 ($p = 1$ Shannon frontier).** Since $v \mapsto h_2(q_\alpha(v))$ is strictly decreasing on $[0, \infty)$ and satisfies $q(\ln(1/q) + 1 - q) \le h_2(q) \le q(\ln(1/q) + 1)$ for all $q \in (0, 1/2]$ (proof: $g_1(q) := -(1-q)\ln(1-q) - q + q^2$ has $g_1(0) = g_1'(0) = 0$ and $g_1''(q) = 2 - \frac{1}{1 - q} \ge 0$ on $[0, 1/2]$, while $g_2(q) := q + (1-q)\ln(1-q)$ has $g_2(0) = 0$ and $g_2'(q) = -\ln(1-q) \ge 0$), dyadic-octave right/left Riemann sums on $[0, 1024]$ paired with the exact closed-form integrals of $q_\alpha(\ln(1/q_\alpha) + 1 - q_\alpha)$ and $q_\alpha(\ln(1/q_\alpha) + 1)$ on $[1024, \infty)$ certify in pure `Fraction` arithmetic (`verify.py` Section 5) that $\mathcal{L}(1, 27/10) > \mathcal{R}(1, 27/10)$ and $\mathcal{L}(1, 271/100) < \mathcal{R}(1, 271/100)$. By Part 2 (strict decrease of $\alpha \mapsto \mathcal{L}(1, \alpha)/\mathcal{R}(1, \alpha)$ and uniqueness of $\alpha_*(1)$), this conclusively certifies $\alpha_*(1) \in (2.70, 2.71)$, i.e., $\kappa_*(1) \in (-10/7, -100/71)$.

**Part 5 (Explicit universal finite-$\kappa$ refutation strip and large-$p$ asymptotic).**
First observe that for fixed $\alpha > 2$, writing $x := p - 1 > 0$ and $c := \frac{\alpha}{\alpha - 1} > 1$,
$$
\mathcal{R}(p, \alpha) = \frac{2}{\alpha - 1}\exp\!\left(\frac{\ln(1 + c x)}{x}\right)
$$
is strictly decreasing in $p \in [1, \infty)$ (because $x \mapsto \frac{\ln(1 + cx)}{x}$ is strictly decreasing on $(0, \infty)$ with limit $c$ as $x \to 0^+$), and as noted in Part 2, $p \mapsto \psi_p(q)$ is strictly decreasing on $[1, \infty)$ for every $q \in (0, 1/2]$, so $p \mapsto \mathcal{L}(p, \alpha)$ is strictly decreasing on $[1, \infty)$.

- *Subcase $p \in [1, 2]$:* By monotonicity in $p$ of $\mathcal{L}(p, \alpha)$ and $\mathcal{R}(p, \alpha)$, for every $p \in [1, 2]$ and $\alpha \in (2, 21/10]$,
  $$
  \mathcal{L}(p, \alpha) \ge \mathcal{L}(2, \alpha) \ge \mathcal{L}(2, 21/10) = \frac{115}{6} > 2 e^2 > \frac{2}{\alpha - 1}\exp\!\left(\frac{\alpha}{\alpha - 1}\right) = \mathcal{R}(1, \alpha) \ge \mathcal{R}(p, \alpha)
  $$
  (using that $\alpha \mapsto \mathcal{L}(2, \alpha) = \frac{2}{\alpha-2} - \frac{1}{2\alpha - 3}$ has derivative $-\frac{2}{(\alpha-2)^2} + \frac{2}{(2\alpha-3)^2} < 0$ on $(2, \infty)$, and $\frac{2}{\alpha - 1} e^{\frac{\alpha}{\alpha - 1}} < 2 e^2$ for all $\alpha > 2$, with $115/6 > 2 e^2$ certified in `verify.py` Section 5).
- *Subcase $p \ge 2$:* Let $\delta := \alpha - 2 > 0$. Define $v_0 > 0$ by $q_\alpha(v_0) = \frac{1}{2p}$, i.e., $1 + v_0 = p^{\frac{1}{1 + \delta}}$. For every $v \ge v_0$, we have $q := q_\alpha(v) \in (0, \frac{1}{2p}]$, so $pq \le \frac{1}{2}$. Thus:
  - $(1 - q)^p \le e^{-pq} \le 1 - pq + \frac{1}{2} p^2 q^2 \le 1 - \frac{3}{4} pq$,
  - $q^p \le q^2 \le \frac{1}{2p} q \le \frac{1}{4} pq$ (since $p \ge 2 \implies p^2 \ge 4 > 2$).
  Hence $1 - (1 - q)^p - q^p \ge \frac{1}{2} p q$ for all $v \ge v_0$. Since the integrand is nonnegative on $[0, v_0]$,
  $$
  \mathcal{L}(p, 2 + \delta) \ge \frac{2}{p - 1}\int_{v_0}^\infty \frac{p}{2} q_\alpha(v)\,dv = \frac{p}{2(p - 1)} \cdot \frac{(1 + v_0)^{-\delta}}{\delta} = \frac{p}{2(p - 1)} \cdot \frac{p^{-\frac{\delta}{1 + \delta}}}{\delta}.
  $$
  On the other hand, for every $p \ge 2$ and $\delta > 0$, $\mathcal{R}(p, 2 + \delta) \le \mathcal{R}(2, 2 + \delta) = \frac{2(3 + 2\delta)}{(1 + \delta)^2} < 6$. For $\delta \in (0, \frac{1}{20\ln p}]$, monotonicity of $t \mapsto \frac{p^{-t}}{t}$ and $p^{-\frac{\delta}{1+\delta}} \ge p^{-\delta}$ give
  $$
  \mathcal{L}(p, 2 + \delta) \ge \frac{1}{2}\cdot \frac{p^{-\delta}}{\delta} \ge 10 e^{-1/20} \ln p \ge 10 e^{-1/20}\ln 2 > 6 > \mathcal{R}(p, 2 + \delta)
  $$
  (with $10 e^{-1/20} \ln 2 > 6$ certified in `verify.py` Section 5).
- *Upper bound on $\mathcal{L}(p, 2 + \delta)$ and large-$p$ asymptotic:* Define $v_1 \ge 0$ by $q_\alpha(v_1) = \frac{1}{p}$, i.e., $1 + v_1 = (p/2)^{\frac{1}{1 + \delta}}$ (valid for $p \ge 2$). Using $1 - (1-q)^p - q^p \le 1$ on $[0, v_1]$ and $1 - (1-q)^p - q^p \le p q$ on $[v_1, \infty)$:
  $$
  \mathcal{L}(p, 2 + \delta) \le \frac{2}{p - 1}\left(v_1 + \frac{p}{2}\int_{v_1}^\infty (1 + v)^{-1 - \delta}\,dv\right)
  \le \frac{2}{p - 1}\left(\frac{p}{2}\right)^{\frac{1}{1 + \delta}} + \frac{p}{(p - 1)\delta}\left(\frac{p}{2}\right)^{-\frac{\delta}{1 + \delta}}
  = \frac{p}{p - 1}\cdot\frac{1 + \delta}{\delta}\left(\frac{p}{2}\right)^{-\frac{\delta}{1 + \delta}},
  $$
  since $2(p/2)^{\frac{1}{1+\delta}} = p (p/2)^{-\frac{\delta}{1+\delta}}$. Together with $\frac{2}{1 + \delta} \le \mathcal{R}(p, 2 + \delta) \le 2(2p - 1)^{\frac{1}{p - 1}} \to 2$ as $p \to \infty$:
  - Setting $\delta_- := (1 - \varepsilon)\frac{\ln\ln p}{\ln p}$ for any fixed $\varepsilon \in (0, 1)$ gives $\frac{\delta_-}{1+\delta_-}\ln p = (1 - \varepsilon + o(1))\ln\ln p$, so $\mathcal{L}(p, 2 + \delta_-) \ge \frac{1}{2} \frac{(\ln p)^{-(1-\varepsilon+o(1))}}{(1-\varepsilon)\ln\ln p / \ln p} = \frac{(\ln p)^{\varepsilon - o(1)}}{2(1-\varepsilon)\ln\ln p} \to +\infty > 2 + o(1)$, forcing $\alpha_*(p) - 2 \ge \delta_-$ for all large $p$.
  - Setting $\delta_+ := (1 + \varepsilon)\frac{\ln\ln p}{\ln p}$ for any fixed $\varepsilon > 0$: by Part 2 it suffices to check $\mathcal{L}(p, 2 + \delta_+) < \mathcal{R}(p, 2 + \delta_+)$ for all sufficiently large $p$. Since $\mathcal{R}(p, 2 + \delta_+) > \frac{2}{1 + \delta_+} = 2 + o(1)$, while $\mathcal{L}(p, 2 + \delta_+) \le \frac{p}{p - 1}\frac{1 + \delta_+}{\delta_+}(p/2)^{-\frac{\delta_+}{1 + \delta_+}} = (1 + o(1))\frac{\ln p}{(1 + \varepsilon)\ln\ln p}(\ln p)^{-(1 + \varepsilon) + o(1)} \to 0$, we have $\mathcal{L}(p, 2 + \delta_+) < \mathcal{R}(p, 2 + \delta_+)$ for all large $p$, forcing $\alpha_*(p) - 2 \le \delta_+$.
  Hence $\alpha_*(p) - 2 = (1 + o(1))\frac{\ln\ln p}{\ln p}$ and $\kappa_*(p) = -(1 + o(1))\frac{\ln p}{\ln\ln p}$ as $p \to \infty$.

**Part 6.** Certified directly via pure-`Fraction` monotone-envelope quadrature in `verify.py` (Section 5). $\blacksquare$

---

## 5. Sharp 1D Comparison Constant, Universal Multidimensional Quasinorm Bound, and $p = 2$ Trichotomy (Theorem 3)

While Conjecture 3.22 fails with norm constant $1$ for $\kappa \in [-\infty, \kappa_*(p))$, a finite universal quasinorm constant $K(\kappa, p)$ survives for every finite $\kappa \in (-\infty, 1/d]$. The sharp 1D comparison constant $K(\kappa, p)$ in Part 1 below is due to Fradelizi, Li, and Madiman (2020, `arXiv:1512.01490v4`, §7, Corollary 7.1 with $n = 1, q = \infty, s = \kappa/(1 - \kappa)$, and Remark 7.3 for $p = 1$) across all three signs of $\kappa \in (-\infty, 1)$; we include a self-contained symmetric single-crossing proof with explicit equality characterizations for both the upper and lower 1D bounds, and combine it with Madiman–Melbourne–Xu (2017, Theorem 3.16 & Corollary 3.17) to obtain the multidimensional quasinorm bound in Part 2.

**Theorem 3.**
1. *(Sharp 1D $\kappa$-concave Rényi–min-entropy comparison for all $\kappa \in (-\infty, 1)$; Fradelizi–Li–Madiman 2020, Cor. 7.1 & Rem. 7.3): For every symmetric $\kappa$-concave real random variable $W$ with $\kappa \in (-\infty, 1)$ and every $p \in [1, \infty]$,*
   $$
   N_\infty^{1/2}(W) \le N_p^{1/2}(W) \le K(\kappa, p)\, N_\infty^{1/2}(W), \qquad
   K(\kappa, p) :=
   \begin{cases}
   e^{1 - \kappa} & (p = 1), \\
   \left(p - (p - 1)\kappa\right)^{\frac{1}{p - 1}} & (p \in (1, \infty)), \\
   1 & (p = \infty).
   \end{cases}
   $$
   *For $p \in [1, \infty)$, equality in the **upper** comparison $N_p^{1/2}(W) \le K(\kappa, p)\, N_\infty^{1/2}(W)$ holds if and only if $W$ is a scale multiple of the extremal density $g^*_\kappa$: the symmetric Pareto $g_{1 - 1/\kappa}(x) = \frac{-1/\kappa}{2}(1 + |x|)^{-(1 - 1/\kappa)}$ ($\kappa < 0$), the symmetric Laplace $\frac{1}{2} e^{-|x|}$ ($\kappa = 0$), or the symmetric Beta-type (power-triangular) density $\frac{1}{2\kappa}(1 - |x|)_+^{1/\kappa - 1}$ ($\kappa \in (0, 1)$). Equality in the **lower** comparison $N_\infty^{1/2}(W) \le N_p^{1/2}(W)$ holds if and only if $W$ is uniformly distributed on a symmetric interval $[-R, R]$.*
2. *(Universal multidimensional $K(\kappa, p)$-quasinorm bound on $\mathbb{R}^d$): For every integer $d \ge 2$, every finite $\kappa \in (-\infty, 1/d]$, every symmetric $\kappa$-concave random vector $X \in \mathbb{R}^d$, and every $p \in [1, \infty]$,*
   $$
   M_p^X(u + v) \le K(\kappa, p)\left(M_p^X(u) + M_p^X(v)\right) \qquad \forall u, v \in \mathbb{R}^d.
   $$
   *(Here sharpness applies strictly to the 1D comparison constant $K(\kappa, p)$ in Part 1, not in general to the multidimensional quasinorm inequality: e.g., at $p = 2$ and $\kappa \in [0, 1/d]$, Part 3 yields the optimal norm constant $1 < 2 - \kappa = K(\kappa, 2)$.)*
3. *(Complete $\kappa$-sign trichotomy at $p = 2$): For every dimension $d \ge 2$:*
   - *For $\kappa \in [0, 1/d]$: $M_2^X$ is a true norm on $\mathbb{R}^d$ (Jiange Li 2018, *Studia Math.* 242(3):303–319, §3.2, Theorem 3.3, `arXiv:1704.02634`; noted as a personal communication in Madiman–Melbourne–Xu 2017 §3.3.3).*
   - *For $\kappa \in [-\infty, \kappa_*(2))$ ($\kappa_*(2) \in (-2.048463, -2.048462)$): $M_2^X$ is not in general a norm on $\mathbb{R}^d$ (Theorems 1–2).*
   - *For $\kappa \in [\kappa_*(2), 0)$: $M_2^X$ is a $(2 + |\kappa|)$-quasinorm on $\mathbb{R}^d$ (Part 2), while true-norm status ($C = 1$) remains open.*

### Proof of Theorem 3

**Part 1 (Self-contained symmetric single-crossing proof).** The lower bound $N_\infty^{1/2}(W) \le N_p^{1/2}(W)$ holds for every real density $f$: for $p > 1$, $\int f^p \le \|f\|_\infty^{p - 1}\int f = \|f\|_\infty^{p - 1}$ with equality iff $f(x) \in \{0, \|f\|_\infty\}$ a.e.; for $p = 1$, $-\int f\ln f \ge -\int f\ln\|f\|_\infty = -\ln\|f\|_\infty$ again with equality iff $f(x) \in \{0, \|f\|_\infty\}$ a.e. For a symmetric $\kappa$-concave (hence even, unimodal, convex-supported) density $f$, $f \in \{0, \|f\|_\infty\}$ a.e. holds iff $W \sim \operatorname{Unif}[-R, R]$ for some $R > 0$. For the upper bound (nontrivial for $p \in [1, \infty)$), by Borell's theorem (MMX Theorem 3.2) the symmetric density $f$ of $W$ is $s$-concave on $\mathbb{R}$ with $s = \frac{\kappa}{1 - \kappa} \in (-1, \infty)$, hence even and unimodal with $\|f\|_\infty = f(0) > 0$. By scale invariance of $N_p^{1/2}/N_\infty^{1/2}$, rescale $W$ so that $f(0) = g^*_\kappa(0)$. Define the transformed profile on $[0, \infty)$:
- For $\kappa < 0$ ($\beta := 1 - 1/\kappa > 1$, $s = -1/\beta$): $H(x) := (f(x)/f(0))^{-1/\beta}$ is convex and non-decreasing on $[0, \infty)$ with $H(0) = 1$, while $H^*(x) := (g^*_\kappa(x)/g^*_\kappa(0))^{-1/\beta} = 1 + x$ is affine.
- For $\kappa = 0$ ($s = 0$): $H(x) := -\ln(f(x)/f(0))$ is convex and non-decreasing on $[0, \infty)$ with $H(0) = 0$, while $H^*(x) := x$ is linear.
- For $\kappa \in (0, 1)$ ($\gamma := 1/\kappa - 1 > 0$, $s = 1/\gamma$): $H(x) := -(f(x)/f(0))^{1/\gamma}$ is convex and non-decreasing on $\operatorname{supp}(f) \cap [0, \infty) = [0, R]$ with $H(0) = -1$ (and $f = 0$ on $(R, \infty)$), while $H^*(x) := -(1 - x)$ on $[0, 1]$ is affine (and $g^*_\kappa = 0$ on $(1, \infty)$).

Let $\operatorname{supp}(f) \cap [0, \infty) = [0, R]$ with $R \in (0, \infty]$ (since $f$ is even and unimodal on its convex support) and $\operatorname{supp}(g^*_\kappa) \cap [0, \infty) = [0, R^*]$ (where $R^* = \infty$ for $\kappa \le 0$ and $R^* = 1$ for $\kappa \in (0, 1)$). First, if $\kappa \in (0, 1)$ then necessarily $R \le 1$: indeed, if $R > 1$, then $f(1) > 0$, so $H(1) = -(f(1)/f(0))^{1/\gamma} < 0 = H^*(1)$; by convexity of $H - H^*$ on $[0, 1]$ with $(H - H^*)(0) = 0$, this forces $H(x) < H^*(x)$ (hence $f(x) > g^*_\kappa(x)$) for all $x \in (0, 1]$, while $f(x) \ge 0 = g^*_\kappa(x)$ on $(1, \infty)$, contradicting $\int_0^\infty f = \int_0^\infty g^*_\kappa = 1/2$. Thus $\operatorname{supp}(f) \subseteq \operatorname{supp}(g^*_\kappa)$ (i.e., $R \le R^*$) in all three regimes.

Assume $f \ne g^*_\kappa$ a.e. We cannot have $H(x) \ge H^*(x)$ for all $x \in (0, R)$ (otherwise $f \le g^*_\kappa$ on $[0, R]$ and $0 = f \le g^*_\kappa$ on $(R, \infty)$ with equal integral $1/2$ forces $f = g^*_\kappa$ a.e.). Hence $(H - H^*)(x_1) < 0$ for some $x_1 \in (0, R)$. Because $H - H^*$ is convex on $[0, R)$ with $(H - H^*)(0) = 0$, there are exactly two possibilities:
- Either $H(x) < H^*(x)$ on all of $(0, R)$: then necessarily $R < R^*$ (otherwise $f > g^*_\kappa$ on $(0, R^*)$ contradicts $\int_0^\infty f = \int_0^\infty g^*_\kappa$), and setting $x_0 := R \in (0, R^*)$ gives $f(x) > g^*_\kappa(x)$ on $(0, x_0)$ and $0 = f(x) < g^*_\kappa(x)$ on $(x_0, R^*)$.
- Or $H - H^*$ crosses $0$ at a unique point $x_0 \in (0, R) \subseteq (0, R^*)$: then $H(x) < H^*(x)$ on $(0, x_0)$ and $H(x) > H^*(x)$ on $(x_0, R)$, so $f(x) > g^*_\kappa(x)$ on $(0, x_0)$ and $f(x) < g^*_\kappa(x)$ on $(x_0, R^*)$ (including $(R, R^*)$ where $f = 0 < g^*_\kappa$).

In both cases, $x_0 \in (0, R^*)$ satisfies $g^*_\kappa(x_0) > 0$, $f > g^*_\kappa$ on $(0, x_0)$, and $f < g^*_\kappa$ on $(x_0, R^*)$. Now let $\Psi(t) := t^p$ ($p > 1$) or $\Psi(t) := t \ln t$ ($p = 1$, with $\Psi(0) = 0$). Since $\Psi$ is strictly convex on $[0, \infty)$ and continuously differentiable on $(0, \infty)$ with $\Psi'$ strictly increasing, every $t \ge 0$ and $s > 0$ with $t \ne s$ satisfies the strict tangent inequality $\Psi(t) - \Psi(s) > \Psi'(s)(t - s)$ (at $t = 0, s > 0$: $(p-1)s^p > 0$ for $p > 1$, and $s > 0$ for $p = 1$). Moreover, since $0 \le f(x) < g^*_\kappa(x)$ on $(x_0, R^*)$ and $g^*_\kappa |\Psi'(g^*_\kappa)| \in L^1([0, R^*))$ in all three regimes (as $\beta > 1$ for $\kappa < 0$, $e^{-x} x \in L^1$ for $\kappa = 0$, and $(1-x)^\gamma |\ln(1-x)|$ is bounded on $[0, 1)$ for $\gamma > 0$), both $\Psi(f) - \Psi(g^*_\kappa)$ and $\Psi'(g^*_\kappa)(f - g^*_\kappa)$ are integrable on $(0, R^*)$. Integrating over $(0, R^*)$ and using $\int_0^{R^*} (f - g^*_\kappa) = 0$ plus strict monotonicity of $g^*_\kappa$ on $(0, R^*)$ gives
$$
\int_0^{R^*} \!\left[\Psi(f(x)) - \Psi(g^*_\kappa(x))\right] dx
> \int_0^{R^*} \Psi'(g^*_\kappa(x))(f(x) - g^*_\kappa(x))\,dx
= \int_0^{R^*} \!\left[\Psi'(g^*_\kappa(x)) - \Psi'(g^*_\kappa(x_0))\right](f(x) - g^*_\kappa(x))\,dx > 0,
$$
where the final integrand is strictly positive everywhere on $(0, x_0) \cup (x_0, R^*)$ (both factors are $> 0$ on $(0, x_0)$ and $< 0$ on $(x_0, R^*)$). Therefore $\int_{\mathbb{R}} f^p > \int_{\mathbb{R}} (g^*_\kappa)^p$ ($p > 1$) and $\int_{\mathbb{R}} f\ln f > \int_{\mathbb{R}} g^*_\kappa \ln g^*_\kappa$ ($p = 1$), yielding $N_p^{1/2}(W) < N_p^{1/2}(g^*_\kappa)$ unless $f = g^*_\kappa$ a.e. Direct evaluation of $N_p^{1/2}(g^*_\kappa)/N_\infty^{1/2}(g^*_\kappa)$ yields $K(\kappa, p)$ in all three regimes (verified in `verify.py` Section 6):
- $\kappa < 0$: $\frac{p\beta - 1}{\beta - 1} = p - (p - 1)\kappa$ and $\frac{\beta}{\beta - 1} = 1 - \kappa$;
- $\kappa = 0$: $p$ and $1$;
- $\kappa \in (0, 1)$: $\frac{p\gamma + 1}{\gamma + 1} = p - (p - 1)\kappa$ and $\frac{\gamma}{\gamma + 1} = 1 - \kappa$.

*(Attribution note: The sharp 1D constant $K(\kappa, p)$ for all three signs of $\kappa \in (-\infty, 1)$ is due to Fradelizi, Li, and Madiman 2020, `arXiv:1512.01490v4`, §7, Corollary 7.1 with $n = 1, q = \infty, s = \kappa/(1-\kappa)$ and Remark 7.3 for $p = 1$, building on Bobkov–Madiman 2011 for $\kappa = 0$ and complemented by Li–Marsiglietti–Melbourne 2020; the single-crossing proof above is included to make the symmetric upper/lower equality characterization and the multidimensional deduction in Part 2 completely self-contained.)*

**Part 2.** Fix $u, v \in \mathbb{R}^d$. By affine pushforward invariance of $\kappa$-concavity (Borell 1975), the 2D vector $(U, V) := (\langle u, X \rangle, \langle v, X \rangle)$ and its 1D projections $U, V, U + V$ are symmetric and $\kappa$-concave (and if $u, v$ are linearly dependent, homogeneity yields $M_p^X(u + v) \le M_p^X(u) + M_p^X(v) \le K(\kappa, p)(M_p^X(u) + M_p^X(v))$ trivially). Applying Part 1 to $U + V$, Madiman–Melbourne–Xu Theorem 3.16 to $(U, V)$, and $N_\infty^{1/2} \le N_p^{1/2}$ to $U$ and $V$:
$$
M_p^X(u + v) = N_p^{1/2}(U + V) \le K(\kappa, p)\, N_\infty^{1/2}(U + V) \le K(\kappa, p)\left(N_\infty^{1/2}(U) + N_\infty^{1/2}(V)\right) \le K(\kappa, p)\left(M_p^X(u) + M_p^X(v)\right).
$$

**Part 3.** For $\kappa \in [0, 1/d]$, $X$ is $0$-concave (log-concave). Let $X'$ be an independent copy of $X$. By the Prékopa–Leindler inequality (Prékopa 1973; Leindler 1972), $X + X'$ is symmetric and log-concave on $\mathbb{R}^d$. For every $v \in \mathbb{R}^d \setminus \{0\}$, symmetry gives $-\langle v, X' \rangle \stackrel{d}{=} \langle v, X' \rangle$, so the density of $\langle v, X + X' \rangle$ at $0$ is
$$
f_{\langle v, X + X' \rangle}(0) = \int_{\mathbb{R}} f_{\langle v, X \rangle}(x) f_{\langle v, X \rangle}(-x)\,dx = \int_{\mathbb{R}} f_{\langle v, X \rangle}(x)^2\,dx = \frac{1}{N_2^{1/2}(\langle v, X \rangle)}.
$$
Since $f_{\langle v, X + X' \rangle}$ is even and log-concave, $\|f_{\langle v, X + X' \rangle}\|_\infty = f_{\langle v, X + X' \rangle}(0)$, hence $M_2^X(v) = M_\infty^{X + X'}(v)$ for all $v \in \mathbb{R}^d$. By Madiman–Melbourne–Xu Corollary 3.17 applied to $X + X'$, $M_2^X$ is a norm on $\mathbb{R}^d$ (matching Li 2018, §3.2, Theorem 3.3). Combining this with Theorems 1–2 and Part 2 yields the stated trichotomy. $\blacksquare$

---

## 6. Honest Scope and Limitations

1. **Log-concave and positive-$\kappa$ regime $\kappa \in [0, 1/d]$ ($p \ne 2, \infty$):** Our counterexample family relies critically on heavy-tailed $\kappa < 0$ measures (specifically, the failure of $\kappa$-concavity to be preserved under convolution when $\kappa < 0$ and the divergence of $\mathbb{E}[|V_\alpha|]$ as $\alpha \to 2^+$). At the positive-$\kappa$ planar endpoint $d = 2, \kappa = 1/2$ (uniform measure on a planar convex body), the norm property is already settled for all $p \in [1, \infty]$: convexity for $p > 1$ follows from the planar cross-section/radial-mean-body correspondence and Gardner–Zhang (1998) (with $p = 1$ by continuity), Haddad (2024, `arXiv:2412.01475v2`) settled the remaining range $0 < p < 1$, and Kominers (Sept. 2026, DOI `10.2139/ssrn.7552924`) gave a separate covariance-identity proof covering the planar endpoints. By contrast, **Ball–Nayar–Tkocz Conjectures 3.18–3.19** ($\kappa = 0, p = 1$) and Conjecture 3.22 restricted to $\kappa \in [0, 1/d]$ for $p \in [1, \infty) \setminus \{2\}$ outside the planar uniform case $(d, \kappa) = (2, 1/2)$ remain **open**.
2. **Intermediate negative window $\kappa \in [\kappa_*(p), 0)$:** The threshold $\kappa_*(p)$ in Theorem 2 is the **exact derivative-violation threshold for the strip–Pareto family $(U, V_\alpha)$** (with exact $\kappa_*(2) \approx -2.04846$ and $\kappa_*(1) \approx -1.4242$), not the unknown global supremum of the failure range over all symmetric $\kappa$-concave laws (where Borell monotonicity makes the failure range downward closed). Our strip–Pareto family proves that Conjecture 3.22 fails for all $\kappa \in [-\infty, \kappa_*(p))$, and Theorem 3(2) guarantees a finite $K(\kappa, p)$-quasinorm on $[\kappa_*(p), 0)$. Whether the exact norm constant $1$ holds on part of $[\kappa_*(p), 0)$ or can be violated closer to $\kappa = 0^-$ by a non-product $\kappa$-concave distribution remains **open** (global optimality of $g_\alpha$ for $\mathbb{E}[|V_1 - V_2|]\|g\|_2^2$ is not claimed as proved).
3. **Global quasinorm constant at $\kappa = -\infty$:** At $\kappa = -\infty$, Theorem 1 proves that the local right derivative of $M_p^{X^{(d)}}(e_1 + s e_2)$ is $+\infty$ for every $p \in [1, \infty)$ and certifies strict $\beta$-seminorm exclusions ($\beta < 0.88$ at $p = 1$, $\beta < 0.93$ at $p = 2$, $\beta < 0.94$ at $p = 3$). Whether $\sup \frac{N_p^{1/2}(U+V)}{N_p^{1/2}(U)+N_p^{1/2}(V)}$ over all symmetric $(-\infty)$-concave $(U, V) \in \mathbb{R}^2$ is finite or $+\infty$ for finite $p \in [1, \infty)$ remains **open**.
4. **Machine verification:** `verify.py` (378 exact checks, zero floats, zero `assert` statements, pure Python 3 stdlib, passing under `python3 -I -O verify.py`) independently certifies the polynomial identities and root brackets (including direct evaluations of both $P(u)$ and $Q(\alpha)$), evaluates the analytically derived $p = 2, 3$ closed-form integral formulas at selected rational inputs (checking the $p = 3$ coefficient simplification at four rational values of $s$ and certifying selected violations via independent monotone-envelope quadrature bounds), checks the density normalization/lifting constants in Lemma 1 (with positivity and strict decrease of $f_{\alpha, s}$ spot-checked on sample grids), verifies the non-asymptotic strip constants and separating derivative/ratio values for Theorem 2 at selected orders and parameters (while the all-real-$p$ unique-crossing theorem and integral identities are established by the analytic proofs), verifies the 1D comparison constants, runs negative controls (including the analytically derived Laplace constants $3/2 < 4$), and certifies all reported finite-$s$ counterexample ratios.

---

## 7. References

- K. Ball (1988). Logarithmically concave functions and sections of convex sets in $\mathbb{R}^n$. *Studia Mathematica*, 88(1):69–84.
- K. Ball, P. Nayar, and T. Tkocz (2016). A reverse entropy power inequality for log-concave random vectors. *Studia Mathematica*, 235(1):17–30. DOI: `10.4064/sm8418-6-2016` (`arXiv:1509.05926`).
- S. G. Bobkov (2010). Convex bodies and norms associated to convex measures. *Probability Theory and Related Fields*, 147(1–2):303–332.
- S. G. Bobkov and M. Madiman (2011). The entropy per coordinate of a random vector is highly constrained under convexity conditions. *IEEE Transactions on Information Theory*, 57(8):4940–4954.
- S. G. Bobkov and M. Madiman (2012). Reverse Brunn–Minkowski and reverse entropy power inequalities for convex measures. *Journal of Functional Analysis*, 262(7):3309–3339 (`arXiv:1109.5287`).
- C. Borell (1974). Convex measures on locally convex spaces. *Arkiv för Matematik*, 12:239–252.
- C. Borell (1975). Convex set functions in $d$-space. *Periodica Mathematica Hungarica*, 6(2):111–136.
- H. Busemann (1949). A theorem on convex bodies of the Brunn–Minkowski type. *Proceedings of the National Academy of Sciences of the USA*, 35(1):27–31.
- M. Fradelizi, J. Li, and M. Madiman (2020). Concentration of information content for convex measures. *Electronic Journal of Probability*, 25:1–22. DOI: `10.1214/20-EJP416` (`arXiv:1512.01490v4`).
- R. J. Gardner and G. Zhang (1998). Affine inequalities and radial mean bodies. *American Journal of Mathematics*, 120(3):505–528.
- J. Haddad (2024). Planar radial mean bodies are convex. Preprint (`arXiv:2412.01475v2`).
- S. D. Kominers (2026a). A 9/16 Exponent for the Ball–Nayar–Tkocz Reverse Entropy Power Inequality. SSRN Working Paper. DOI: `10.2139/ssrn.7519179`.
- S. D. Kominers (2026b). A Covariance Identity for Marginal Rényi Entropy of Planar Convex Bodies. SSRN Working Paper. DOI: `10.2139/ssrn.7552924`.
- L. Leindler (1972). On a certain converse of Hölder's inequality II. *Acta Scientiarum Mathematicarum (Szeged)*, 33:217–223.
- J. Li (2018). Rényi entropy power inequality and a reverse. *Studia Mathematica*, 242(3):303–319. DOI: `10.4064/sm170521-5-8` (`arXiv:1704.02634`).
- J. Li, A. Marsiglietti, and J. Melbourne (2020). Further investigations of Rényi entropy power inequalities and an entropic characterization of $s$-concave densities. In *Geometric Aspects of Functional Analysis*, Lecture Notes in Mathematics 2266, Springer, pp. 95–123. DOI: `10.1007/978-3-030-46762-3_4` (`arXiv:1901.10616v2`).
- C. Luo (2026). Near-Gaussian counterexamples to the Ball–Nayar–Tkocz entropy concavity conjecture. Preprint (`arXiv:2609.11418v2`).
- M. Madiman, J. Melbourne, and P. Xu (2017). Forward and Reverse Entropy Power Inequalities in Convex Geometry. In *Convexity and Concentration* (E. Carlen, M. Madiman, E. M. Werner, eds.), IMA Volumes in Mathematics and its Applications, Vol. 161, pp. 427–485, Springer, New York. DOI: `10.1007/978-1-4939-7005-6_14` (`arXiv:1604.04225v2`).
- A. Prékopa (1973). On logarithmic concave measures and functions. *Acta Scientiarum Mathematicarum (Szeged)*, 34:335–343.
