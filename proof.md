# Exact All-Iterate Distance Contraction, Intermediate Objective-Gap Constants, and Spike Phase Transition for the Strongly Convex Silver Stepsize Schedule

## Overview and Problem Setup

Let $\mathcal{F}_{\mu, L}(\mathbb{R}^d)$ ($0 < \mu < L < \infty$) be the class of differentiable $\mu$-strongly convex, $L$-smooth functions on $\mathbb{R}^d$, with curvature ratio $q := \mu / L \in (0, 1)$ and condition number $\kappa := L / \mu = 1 / q > 1$. Let $\rho := 1 + \sqrt{2}$ be the silver ratio and $a := 1/\rho = \sqrt{2} - 1$. Dividing $f$ by $L$, translating its unique minimizer $x_\star$ to $0$, and subtracting $f_\star = f(x_\star)$ reduces all statements without loss of generality to $L = 1$, $\mu = q \in (0, 1)$, $x_\star = 0$, $g_\star = \nabla f(x_\star) = 0$, and $f_\star = 0$. For a stepsize schedule $(h_i)_{i \ge 1}$, gradient descent produces $x_i = x_{i-1} - h_i g_{i-1}$ where $g_i = \nabla f(x_i)$ and $f_i = f(x_i)$.

### Primary-Source Definition (Altschuler & Parrilo, `arXiv:2309.07879`, §1.1.3 & §3)

Following Altschuler and Parrilo (Part I, §3.1–§3.4), initialize $y_1 = z_1 = 1/\kappa = q$, and define the normalized silver sequences $(y_{2^k}, z_{2^k})_{k \ge 1}$ recursively from $z_{2^{k-1}}$ by
$$
y_{2^k} z_{2^k} = z_{2^{k-1}}^2, \qquad z_{2^k} - y_{2^k} = 2\bigl(z_{2^{k-1}} - z_{2^{k-1}}^2\bigr).
$$
Writing $\xi_k := 1 - z_{2^k} \in (0, 1)$ and $w_k := \xi_k + \sqrt{1 + \xi_k^2} \in (1, \rho)$ for every $k \ge 0$, the unique positive solution is
$$
z_{2^{k+1}} = z_{2^k} w_k, \qquad y_{2^{k+1}} = \frac{z_{2^k}}{w_k} \qquad (k \ge 0).
$$
Applying the linear fractional transformation $\psi(t) := \frac{1 + \kappa t}{1 + t} = \frac{q + t}{q(1 + t)}$ yields the silver stepsizes
$$
a_{2^k} := \psi(y_{2^k}), \qquad b_{2^k} := \psi(z_{2^k}) \qquad (k \ge 1), \qquad b_1 := \psi(q) = \frac{2}{1 + q}.
$$
The finite-horizon $2^k$-step schedule is defined recursively by $h^{(1)} = [b_1]$ and $h^{(2^k)} = [\tilde{h}^{(2^{k-1}-1)}, a_{2^k}, \tilde{h}^{(2^{k-1}-1)}, b_{2^k}]$, where $\tilde{h}^{(2^k-1)}$ deletes the final entry $b_{2^k}$ of $h^{(2^k)}$. Taking $k \to \infty$ produces the **infinite strongly convex silver stepsize schedule** (Altschuler & Parrilo §1.1.3 and Remark 3.3):
$$
h^{(\infty)} = (h_i)_{i \ge 1}, \qquad h_i := a_{2^{\nu_2(i) + 1}},
$$
where $\nu_2(i)$ is the 2-adic valuation of $i$ ($\nu_2(1) = 0, \nu_2(2) = 1, \nu_2(3) = 0, \nu_2(4) = 2, \dots$). As $q \to 0^+$, $a_{2^m} \to 1 + \rho^{m-2}$, recovering the smooth-convex infinite silver schedule $h_i = 1 + \rho^{\nu_2(i)-1}$. Crucially, for every $k \ge 1$, the first $2^k - 1$ steps of Altschuler and Parrilo's finite-horizon schedule $h^{(2^k)}$ are **identical** to the prefix $h^{(\infty)}_{1:(2^k-1)} = \tilde{h}^{(2^k-1)}$.

For the infinite schedule $h^{(\infty)}$ and every horizon $n \ge 1$, define the exact worst-case squared-distance contraction and objective-gap constants over $\mathcal{F}_{q, 1}(\mathbb{R}^d)$:
$$
\delta(n; q) := \sup_{\substack{d \ge 1,\, f \in \mathcal{F}_{q, 1}(\mathbb{R}^d) \\ x_0 \ne x_\star}} \frac{\|x_n - x_\star\|^2}{\|x_0 - x_\star\|^2}, \qquad
\tau(n; q) := \sup_{\substack{d \ge 1,\, f \in \mathcal{F}_{q, 1}(\mathbb{R}^d) \\ x_0 \ne x_\star}} \frac{f(x_n) - f_\star}{\|x_0 - x_\star\|^2},
$$
with $\delta(0; q) = 1$ and $\tau(0; q) = 1/2$. Denote the curvature-dependent cumulative stepsize (Zhang & Jiang, `arXiv:2611.05242v1`, §2) by
$$
\sigma_q(h_{1:r}) := \frac{1}{q}\left(\prod_{i=1}^r (1 - q h_i)^{-1} - 1\right), \qquad s_k := \sigma_q(\tilde{h}^{(2^k-1)}) \quad (k \ge 0,\ s_0 = 0).
$$

We use the standard nonnegative $\mathcal{F}_{q, 1}$ interpolation slacks (Taylor–Hendrickx–Glineur, *Math. Prog.* 2017):
$$
Q_{ij}^{(q)} := f_i - f_j - \langle g_j, x_i - x_j \rangle - \frac{1}{2(1-q)}\|g_i - g_j\|^2 - \frac{q}{2(1-q)}\|x_i - x_j\|^2 + \frac{q}{1-q}\langle g_i - g_j, x_i - x_j \rangle \ge 0.
$$
In particular, at the minimizer datum $\star = (0, 0, 0)$, writing $p_i := x_i - g_i$:
$$
Q_{i\star}^{(q)} = f_i - \frac{1}{2}\|g_i\|^2 - \frac{q}{2(1-q)}\|p_i\|^2 \ge 0, \qquad
Q_{\star i}^{(q)} = -f_i + \langle g_i, x_i \rangle - \frac{1}{2}\|g_i\|^2 - \frac{q}{2(1-q)}\|p_i\|^2 \ge 0.
$$
*(Sign/index translation to Zhang & Jiang Lemma 2.4: $Q_{ij}^{(q)} = -Q_{j, i}^{\mathrm{ZJ}}$, so $Q_{\star i}^{(q)} = -Q_{i, \star}^{\mathrm{ZJ}}$ and $Q_{i\star}^{(q)} = -Q_{\star, i}^{\mathrm{ZJ}}$.)*

---

## Main Results

### Theorem 1 (Exact All-$n$ Squared-Distance Theorem & Strict Anytime Acceleration)

For every $q \in (0, 1)$ and every integer $n \ge 1$ with binary expansion $n = \sum_{r=1}^w 2^{k_r}$ ($k_1 > k_2 > \dots > k_w \ge 0$),
$$
\delta(n; q) = \prod_{i=1}^n (1 - q h_i)^2 = \prod_{r=1}^w \left(\frac{1 - z_{2^{k_r}}}{1 + y_{2^{k_r+1}}}\right)^2 = \prod_{r=1}^w \left(\frac{w_{k_r}(w_{k_r} - 1)}{w_{k_r} + 1}\right)^2.
$$
Equality is attained at every $n \ge 1$ by the single fixed one-dimensional quadratic $f(x) = \frac{q}{2} x^2$. The exact PEP certificate has rank $w = \mathrm{popcount}(n)$ and explicit closed-form nonnegative $\mathcal{F}_{q, 1}$ multipliers.

**Corollaries.**
1. *All intermediate iterates of finite-horizon $h^{(2^k)}$:* For every $k \ge 1$ and every $1 \le n \le 2^k - 1$, the exact worst-case squared distance at iterate $n$ of Altschuler and Parrilo's $h^{(2^k)}$ is $\delta(n; q) = \prod_{i=1}^n (1 - q h_i)^2$.
2. *Strict anytime monotonicity and universal silver acceleration in distance:* Since $0 < 1 - q h_i = \frac{1 - q}{1 + y_{2^{\nu_2(i)+1}}} < 1$ for every $i \ge 1$, the worst-case squared distance $\delta(n; q)$ is **strictly decreasing** in $n$ for all $n \ge 1$. Moreover, at every power of two, comparing with Altschuler and Parrilo's finite-horizon rate $\tau_{2^k}^{\mathrm{AP}} := \left(\frac{1 - z_{2^k}}{1 + z_{2^k}}\right)^2$ gives
$$
\tau_{2^k}^{\mathrm{AP}} < \delta(2^k; q) = \left(\frac{1 + z_{2^k}}{1 + y_{2^{k+1}}}\right)^2 \tau_{2^k}^{\mathrm{AP}} < 4 \, \tau_{2^k}^{\mathrm{AP}} \qquad (\forall k \ge 1,\ \forall q \in (0, 1)).
$$
Hence in the large-condition-number regime ($\kappa \gg 1$), the unmodified infinite schedule $h^{(\infty)}$ achieves the **silver acceleration rate** $O(\kappa^{\log_\rho 2} \log(1/\varepsilon))$ **anytime** in squared distance without knowing the horizon in advance (and $\Theta(\kappa^{\log_\rho 2}\log(1/\varepsilon))$ for bounded-away-from-1 $\kappa$, matching Altschuler and Parrilo Part I's finite-horizon complexity up to a universal factor of at most $4$; as $q \to 1^-$, $\delta(1; q) \to 0$ so one step already contracts arbitrarily strongly).

---

### Theorem 2 (Exact $\mathcal{F}_{q, 1}$ Suffix-Transfer Lemma)

Fix $q \in (0, 1)$, $k \ge 1$, $m = 2^k - 1$, $s_k = \sigma_q(\tilde{h}^{(2^k-1)})$, $\alpha = a_{2^{k+1}}$, $t_k = \alpha - 1$, and $p = x_m - g_m$. Suppose a length-$r$ suffix schedule ($0 \le r < 2^k$) admits a centered polynomial identity
$$
\tau \|z_0\|^2 - f_r = \sum_{i \ne j} \lambda_{ij} Q_{ij}^{(q)} + \sum_j \lambda_{\star j} Q_{\star j}^{(q)} + \sum_i \lambda_{i\star} Q_{i\star}^{(q)} + \sum_s d_s \|\ell_s(z_0, g_0, \dots, g_r)\|^2
$$
with nonnegative multipliers and square weights. In particular, when the suffix equals the length-$r$ silver prefix $h^{(\infty)}_{1:r}$, the prepended schedule is the unmodified silver prefix $h^{(\infty)}_{1:2^k+r}$ and the theorem bounds $\tau(2^k + r; q)$ (the same polynomial transfer applies verbatim to the concatenation of $h^{(\infty)}_{1:2^k}$ with any separately specified suffix schedule). Let $K := \gamma_k^{(1)} \tau$, where
$$
\gamma_k^{(1)} := \prod_{i=1}^{2^k} (1 - h_i)^2 = \left(\frac{\alpha - 1}{s_k + 1}\right)^2 = \left(\frac{w_k - 1}{w_k + 1}\right)^2.
$$

**(a) Zero outgoing $\star$-mass ($M := \sum_i \lambda_{i\star} = 0$).** If $b \in [0, 1]$ satisfies
$$
c_1(b) := 2 K (s_k + 1) + 2 \tau b t_k - (1 - b) \ge 0,
$$
$$
A_p(b) := (K - \tau b^2) + \frac{q}{2(1-q)}\Bigl(4 K (s_k + 1) + 4 \tau b t_k - (1 - b)^2\Bigr) \ge 0,
$$
then the concatenated schedule of length $2^k + r$ (giving $\tau(2^k + r; q) \le K$ when the suffix is $h^{(\infty)}_{1:r}$) satisfies the objective-gap bound $f_{2^k+r} \le K\|x_0\|^2$ via explicit nonnegative $\mathcal{F}_{q, 1}$ multipliers and exact residual
$$
A_p(b) \|p\|^2 + \sum_s d_s \|\ell_s(b p - t_k g_m, g_{2^k}, \dots, g_{2^k+r})\|^2.
$$

**(b) Single-node outgoing $\star$-mass ($M = \lambda_{i'\star} > 0$, $H = 1 + M$) with an explicit centered inner square $d_{\mathrm{in}} \|p_{i'} - x_{\mathrm{ref}}\|^2$ ($d_{\mathrm{in}} > 0$, $p_{i'} = x_{i'} - g_{i'}$).** Under substitution of the shifted comparison origin $v = (1 - b) p$, the translated inner vector is $u := p_{i'} - v$, and substituting $p_{i'} = u + v$ into Lemma 4(2) cancels the $-M\frac{q}{1-q}\|v\|^2$ term identically. Setting the exact completed-square penalty $\mathrm{pen}_{\mathrm{exact}} := \frac{M^2 q^2}{4(1-q)^2 d_{\mathrm{in}}}$ and $P_{\mathrm{exact}} := 2(1-q)\mathrm{pen}_{\mathrm{exact}} = \frac{(q M)^2}{2(1-q)d_{\mathrm{in}}}$ (or any conservative upper bound $\mathrm{pen} \ge \mathrm{pen}_{\mathrm{exact}}$, $P = 2(1-q)\mathrm{pen}$), if $b \in [0, 1]$ satisfies
$$
c_1(b; H) := 2 K (s_k + 1) + 2 \tau b t_k - H(1 - b) \ge 0, \qquad A_p^{\mathrm{eff}}(b) := A_p(b) - \mathrm{pen}_{\mathrm{exact}}\cdot(1 - b)^2 \ge 0,
$$
then the concatenated schedule satisfies $f_{2^k+r} \le K\|x_0\|^2$ with explicit nonnegative multipliers and exact PSD residual
$$
A_p^{\mathrm{eff}}(b)\|p\|^2 + d_{\mathrm{in}}\left\|u + \frac{M q(1 - b)}{2 d_{\mathrm{in}}(1 - q)} p\right\|^2 + \sum_{s \neq \mathrm{in}} d_s \|\ell_s(b p - t_k g_m, g_{2^k}, \dots, g_{2^k+r})\|^2.
$$

**(c) Closed-form discriminant.** In both cases (with $P = 0$ in part (a)), the concave quadratic $2(1-q) A_p^{\mathrm{eff}}(b)$ has exact discriminant
$$
\mathrm{disc}_{\mathrm{eff}}(q, w_k, \tau, P) = \frac{32 \tau w_k^2 (1 - q)}{(w_k + 1)^4}\Bigl(2(1-q)\tau - (q + P)(w_k^2 - 1)\Bigr),
$$
vertex $b_{\mathrm{vert}}(P) \in (0, 1)$, and $A_p^{\mathrm{eff}}(1) = -\frac{4 \tau w_k^2 (w_k - 1)}{(w_k + 1)^3} < 0$. Whenever $\mathrm{disc}_{\mathrm{eff}} > 0$, the larger root $b_+^{\mathrm{eff}}$ lies strictly in $(b_{\mathrm{vert}}(P), 1)$ and eliminates the $\|p\|^2$ square ($A_p^{\mathrm{eff}}(b_+^{\mathrm{eff}}) = 0$).

---

### Theorem 3 (Exact Intermediate Objective-Gap Constants Across All $q \in (0, 1)$)

For every $q = \mu/L \in (0, 1)$, the exact worst-case objective gap $\tau(n; q)$ of the infinite strongly convex silver schedule $h^{(\infty)}$ is given on three infinite families of horizons by:

| Horizon $n$ | Range | Exact $\tau(n; q)$ | Cert. Rank | 1D Extremizer in $\mathcal{F}_{q, 1}$ |
|---|---|---|---|---|
| $2^k$ | $k \ge 1$ | $\dfrac{1}{2}\left(\dfrac{w_k - 1}{w_k + 1}\right)^2$ | $1$ | $f(x) = \frac{1}{2} x^2$ |
| $2^k + 2^j - 1$ | $j \ge 1,\ k \ge j + 2$ | $\left(\dfrac{w_k - 1}{w_k + 1}\right)^2 \cdot \dfrac{1}{2(1 + 2 s_j + q s_j^2)}$ | $1$ | Asymmetric $\mathcal{F}_{q, 1}$ Huber |
| $2^k + 2^j$ | $j \ge 1,\ k \ge j + 2$ | $\dfrac{1}{2}\left(\dfrac{w_k - 1}{w_k + 1}\right)^2 \left(\dfrac{w_j - 1}{w_j + 1}\right)^2$ | $2$ | $f(x) = \frac{1}{2} x^2$ |

Here $\frac{1}{2(1 + 2 s_j + q s_j^2)} = \frac{q \xi_j^2}{2(1 - q)(1 - q - \xi_j^2)}$ is the exact primitive rate at $n = 2^j - 1$ (Zhang & Jiang, Theorem 3.2 & Prop. 3.4). In the smooth-convex limit $q \to 0^+$, $w_k \to \rho$, $\frac{w_k-1}{w_k+1} \to a$, and $1 + 2 s_j + q s_j^2 \to 2\rho^j - 1$, recovering the smooth-convex exact constants $a^2/2$, $a^2/(4\rho^j - 2)$, and $a^4/2$.

*Sharpness of the range $k \ge j + 2$ uniformly over $q \in (0, 1)$:* At $(k, j) = (2, 1)$ ($n = 6$), $f_q(x) = \frac{q}{2} x^2$ strictly exceeds $f_1(x) = \frac{1}{2} x^2$ whenever $q w_1^2 w_2^2 > 1$ (e.g., at $q = 1/10$, $q w_1^2 w_2^2 \approx 1.1743 > 1$), and the one-sided Huber witness exceeds both at small $q$. Likewise at $(k, j) = (2, 1)$ ($n = 5$) and $(3, 2)$ ($n = 11$), the one-sided Huber witness strictly exceeds $\gamma_k^{(1)} \tau_j$ for small $q$ (e.g., at $q = 1/100$, the witness lower bound gives $\tau(11; 0.01) \ge 0.007654 > \gamma_3^{(1)}\tau_2 \approx 0.006233$).

---

### Theorem 4 (Sharp All-Horizon Envelope & $\kappa_\star = \rho^2$ Spike Phase Transition)

1. **Sharp all-horizon envelope and explicit anytime objective-gap bound:** For every $q \in (0, 1)$ and every integer $n \ge 2$, write $n_{\mathrm{even}} := n$ if $n$ is even and $n_{\mathrm{even}} := n - 1$ if $n$ is odd, let $m := \nu_2(n_{\mathrm{even}}) \ge 1$, and $n_0 := n_{\mathrm{even}} - 2^m$. Then
$$
\tau(n; q) \le \delta(n_0; q) \cdot \tau(2^m; q) \le \tau(2; q) = \frac{1}{2}\left(\frac{w_1 - 1}{w_1 + 1}\right)^2 = \frac{1}{2}(1 - a_2)^2(1 - a_4)^2.
$$
Consequently,
$$
\sup_{n \ge 2} \tau(n; q) = \max_{n \ge 2} \tau(n; q) = \tau(2; q) = \frac{1}{2}\left(\frac{w_1 - 1}{w_1 + 1}\right)^2,
$$
attained at $n = 2$ by $f(x) = \frac{1}{2} x^2$, and $\lim_{q \to 0^+} \tau(2; q) = a^2/2$.

2. **Exact power-of-two spike ratio and sharp phase transition at $\kappa_\star = \rho^2 = 3 + 2\sqrt{2}$:** For every $q \in (0, 1)$ and every $k \ge 1$,
$$
\frac{\tau(2^k; q)}{\tau(2^k - 1; q)} = \frac{1 - q}{q} \cdot \frac{4 w_k^2}{(w_k + 1)^4} \cdot (1 - q - \xi_k^2).
$$
This ratio is **strictly increasing** in $k$ with exact limit
$$
\lim_{k \to \infty} \frac{\tau(2^k; q)}{\tau(2^k - 1; q)} = \frac{(1 - q)^2}{4 q} = \frac{(\kappa - 1)^2}{4 \kappa}.
$$
Hence the strongly convex silver schedule exhibits a sharp phase transition at $\kappa_\star = \rho^2 = 3 + 2\sqrt{2}$ ($q_\star = a^2 = 3 - 2\sqrt{2}$):
- For $1 < \kappa \le \rho^2$ ($q \ge 3 - 2\sqrt{2}$): $\tau(2^k; q) < \tau(2^k - 1; q)$ for **every** $k \ge 1$ (no power-of-two upward spikes).
- For $\kappa > \rho^2$ ($0 < q < 3 - 2\sqrt{2}$): $\tau(2^k; q) > \tau(2^k - 1; q)$ for **all sufficiently large $k$**, producing infinitely many upward objective-gap spikes of asymptotic factor $\frac{(\kappa - 1)^2}{4\kappa} > 1$ even deep in the exponential saturation regime—in sharp contrast with squared distance $\delta(n; q)$, which is strictly decreasing at every step $n \ge 1$ for all $\kappa > 1$.

---

## §1. Structural Identities of the Strongly Convex Silver Sequence

**Lemma 1.** For every $q \in (0, 1)$ and $k \ge 0$, with $\xi_k = 1 - z_{2^k} \in (0, 1)$ and $w_k = \xi_k + \sqrt{1 + \xi_k^2} \in (1, \rho)$:

1. *Rational parametrization in $w_k$:*
$$
\xi_k = \frac{w_k^2 - 1}{2 w_k}, \qquad z_{2^k} = \frac{1 + 2 w_k - w_k^2}{2 w_k}, \qquad y_{2^{k+1}} = \frac{1 + 2 w_k - w_k^2}{2 w_k^2}, \qquad 1 + y_{2^{k+1}} = \frac{(w_k + 1)^2}{2 w_k^2}.
$$
2. *Exact one-step contraction and silver-ratio growth of $z_{2^k}/\xi_k$:*
$$
\xi_{k+1} = \frac{(w_k - 1)^2}{2} = \frac{\xi_k^2}{D(\xi_k)}, \qquad D(\xi) := 1 - \xi + \xi^2 + (1 - \xi)\sqrt{1 + \xi^2} > 1 + (1 - \xi)^2 > 1,
$$
and therefore $\xi_{k+1} < \xi_k^2 < \xi_k$, $1 < w_{k+1} < w_k < \rho$, and
$$
\frac{z_{2^{k+1}} / \xi_{k+1}}{z_{2^k} / \xi_k} = \frac{w_k + 1}{w_k - 1} > \frac{\rho + 1}{\rho - 1} = \rho = 1 + \sqrt{2}.
$$
3. *Strict inequality $q w_k^2 < 1$ for all $k \ge 1$ and all $q \in (0, 1)$.*
4. *Exact cumulative quantity and telescoping products:* $s_k = \frac{z_{2^k} - q}{q \xi_k}$, $1 + q s_k = \frac{1 - q}{\xi_k}$, $s_k + 1 = \frac{(1 - q) z_{2^k}}{q \xi_k}$, $1 + 2 s_k + q s_k^2 = \frac{(1-q)(1 - q - \xi_k^2)}{q \xi_k^2}$,
$$
\prod_{i=1}^{2^k - 1} (1 - q h_i) = \frac{1}{1 + q s_k} = \frac{\xi_k}{1 - q}, \qquad
\prod_{i=1}^{2^k} (1 - q h_i) = \frac{1 - z_{2^k}}{1 + y_{2^{k+1}}} = \frac{w_k(w_k - 1)}{w_k + 1},
$$
$$
\prod_{i=1}^{2^k - 1} (1 - h_i) = -\frac{1}{s_k + 1} \quad (k \ge 1), \qquad
\prod_{i=1}^{2^k} (1 - h_i) = \frac{a_{2^{k+1}} - 1}{s_k + 1} = \frac{w_k - 1}{w_k + 1} \quad (k \ge 1).
$$
5. *Strict stepsize ordering:* For every $k \ge 0$, $1 < a_{2^{k+1}} < b_{2^k} = \beta(s_k) := \frac{q s_k + s_k + 2}{2 q s_k + q + 1} < \frac{1}{q}$.

**Proof.**
*(1)* From $w_k - \xi_k = \sqrt{1 + \xi_k^2}$, squaring gives $w_k^2 - 2 w_k \xi_k = 1$, so $\xi_k = \frac{w_k^2 - 1}{2 w_k}$ and $z_{2^k} = 1 - \xi_k = \frac{1 + 2 w_k - w_k^2}{2 w_k}$. Then $y_{2^{k+1}} = z_{2^k}/w_k = \frac{1 + 2 w_k - w_k^2}{2 w_k^2}$, so $1 + y_{2^{k+1}} = \frac{w_k^2 + 2 w_k + 1}{2 w_k^2} = \frac{(w_k + 1)^2}{2 w_k^2}$.

*(2)* Since $z_{2^{k+1}} = z_{2^k} w_k = \frac{1 + 2 w_k - w_k^2}{2}$, we obtain $\xi_{k+1} = 1 - z_{2^{k+1}} = \frac{w_k^2 - 2 w_k + 1}{2} = \frac{(w_k - 1)^2}{2}$. Rationalizing $1 - (1 - \xi)(\xi + \sqrt{1+\xi^2}) = (1 - \xi + \xi^2) - (1 - \xi)\sqrt{1+\xi^2}$ using $(1-\xi+\xi^2)^2 - (1-\xi)^2(1+\xi^2) = \xi^2$ yields $\xi_{k+1} = \xi_k^2 / D(\xi_k)$. Since $\sqrt{1+\xi^2} > 1$, $D(\xi) > 1 - \xi + \xi^2 + (1-\xi) = 1 + (1-\xi)^2 > 1$. Finally,
$$
\frac{z_{2^{k+1}} / \xi_{k+1}}{z_{2^k} / \xi_k} = \frac{w_k \xi_k}{\xi_{k+1}} = \frac{w_k \cdot \frac{w_k^2 - 1}{2 w_k}}{\frac{(w_k - 1)^2}{2}} = \frac{w_k + 1}{w_k - 1} = 1 + \frac{2}{w_k - 1} > 1 + \frac{2}{\rho - 1} = \rho.
$$

*(3)* Since $w_k$ is decreasing in $k$, it suffices to prove $q w_1^2 < 1$. Because $\xi \mapsto \xi + \sqrt{1+\xi^2}$ is strictly increasing and maps $\frac{1-q}{2\sqrt{q}}$ to $\frac{1}{\sqrt{q}}$, we have $q w_1^2 < 1 \iff \xi_1 < \frac{1-q}{2\sqrt{q}}$. From part (2) at $k = 0$ ($\xi_0 = 1 - q$), $D(1-q) > 1 + q^2$, so $\xi_1 < \frac{(1-q)^2}{1 + q^2}$. Writing $u = \sqrt{q} \in (0, 1)$,
$$
1 + q^2 - 2\sqrt{q}(1 - q) = u^4 + 2 u^3 - 2 u + 1 = (u^2 + u - 1)^2 + u^2 > 0,
$$
hence $\xi_1 < \frac{(1-q)^2}{1+q^2} < \frac{1-q}{2\sqrt{q}}$ and $q w_k^2 \le q w_1^2 < 1$.

*(4)* By Zhang & Jiang Theorem 5.2, $\tilde{h}^{(2^k-1)} = h_\circ^{(2^k-1)}$ with $z_{2^k} = \frac{q(s_k+1)}{q s_k + 1}$, which rearranges to $s_k = \frac{z_{2^k}-q}{q\xi_k}$, $1+qs_k = \frac{1-q}{\xi_k}$, and $s_k+1 = \frac{(1-q)z_{2^k}}{q\xi_k}$. Direct expansion gives $1 + 2 s_k + q s_k^2 = \frac{(1-q)(1-q-\xi_k^2)}{q \xi_k^2}$. For any $m \ge 1$,
$$
1 - q a_{2^m} = 1 - \frac{q + y_{2^m}}{1 + y_{2^m}} = \frac{1 - q}{1 + y_{2^m}}, \qquad
1 - a_{2^m} = -\frac{(1 - q) y_{2^m}}{q(1 + y_{2^m})} = -\frac{y_{2^m}}{q}(1 - q a_{2^m}).
$$
Hence $\prod_{i=1}^{2^k-1}(1 - q h_i) = \frac{1}{1+qs_k} = \frac{\xi_k}{1-q}$, and multiplying by $1 - q a_{2^{k+1}} = \frac{1-q}{1+y_{2^{k+1}}}$ yields $\frac{\xi_k}{1+y_{2^{k+1}}} = \frac{w_k(w_k-1)}{w_k+1}$. For the ratio $R_k := \prod_{i=1}^{2^k-1} \frac{y_{2^{\nu_2(i)+1}}}{q}$: at $k=1$, $R_1 = \frac{y_2}{q} = \frac{z_1^2 / z_2}{q} = \frac{q}{z_2}$; inductively, $R_{k+1} = R_k^2 \cdot \frac{y_{2^{k+1}}}{q} = \frac{q^2}{z_{2^k}^2} \cdot \frac{z_{2^k}^2}{q z_{2^{k+1}}} = \frac{q}{z_{2^{k+1}}}$. Since $2^k - 1$ is odd for $k \ge 1$, $\prod_{i=1}^{2^k-1}(1 - h_i) = -R_k \cdot \frac{\xi_k}{1-q} = -\frac{q \xi_k}{(1-q)z_{2^k}} = -\frac{1}{s_k+1}$. Multiplying by $1 - a_{2^{k+1}} = -(a_{2^{k+1}}-1)$ yields $\frac{a_{2^{k+1}}-1}{s_k+1} = \frac{y_{2^{k+1}}}{z_{2^k}}\cdot\frac{\xi_k}{1+y_{2^{k+1}}} = \frac{1}{w_k}\cdot\frac{w_k(w_k-1)}{w_k+1} = \frac{w_k-1}{w_k+1}$.

*(5)* Substituting $s_k = \frac{z_{2^k}-q}{q\xi_k}$ into $\beta(s_k) = \frac{qs_k + s_k + 2}{2qs_k + q + 1}$ yields $\frac{q + z_{2^k}}{q(1+z_{2^k})} = \psi(z_{2^k}) = b_{2^k}$. Because $y_{2^{k+1}} = z_{2^k}/w_k < z_{2^k} < 1$ and $\psi$ is strictly increasing on $(0, \infty)$ with $\psi(0) = 1$ and $\psi(\infty) = 1/q$, we have $1 < a_{2^{k+1}} < b_{2^k} = \beta(s_k) < 1/q$. $\square$

---

## §2. Explicit No-Remainder Primitive Block Certificate $\mathcal{C}^p_{0, 2^k-1}$

For any $k \ge 0$ and $m = 2^k - 1$, define $\omega_i^{0, m} := h_{i+1} \prod_{j=0}^i (1 - q h_{j+1})^{-1}$ ($0 \le i < m$) and the primitive certificate functional (Zhang & Jiang, Definition 2 & Eq. (3.12), converted to our nonnegative slacks $Q_{ij}^{(q)} \ge 0$):
$$
\mathcal{C}^p_{0, m} := \frac{1}{2}\|x_0\|^2 - (1-q)\sum_{i=0}^{m-1} \omega_i^{0, m} Q_{\star i}^{(q)} - \mathrm{RHS}_{\mathrm{prim}}(x_m, g_m, f_m),
$$
where
$$
\mathrm{RHS}_{\mathrm{prim}}(x_m, g_m, f_m) := q s_k Q_{\star m}^{(q)} + s_k f_m + \frac{1}{2}\|x_m\|^2 + \frac{s_k(s_k+1)}{2}\|g_m\|^2 + \frac{q s_k}{2(1-q)}\|g_m - x_m\|^2.
$$

**Lemma 2 (Simplified $\mathrm{RHS}_{\mathrm{prim}}$ and Exact Recursive Nonnegative Multipliers).**
1. Expanding $Q_{\star m}^{(q)} = -f_m + \langle g_m, x_m \rangle - \frac{1}{2}\|g_m\|^2 - \frac{q}{2(1-q)}\|x_m - g_m\|^2$, the $\langle x_m, g_m \rangle$ and $\|g_m\|^2$ cross terms cancel identically:
$$
\mathrm{RHS}_{\mathrm{prim}}(x_m, g_m, f_m) = s_k(1 - q) f_m + \frac{1 + q s_k}{2}\|x_m\|^2 + \frac{s_k(s_k + 1)}{2}\|g_m\|^2.
$$
2. For every $k \ge 0$, $\mathcal{C}^p_{0, 2^k - 1}$ equals an exact nonnegative linear combination $\sum_{0 \le i \ne j \le m} \lambda_{ij}^{\mathrm{prim}} Q_{ij}^{(q)}$ of ordinary interpolation slacks with **zero** quadratic remainder and **zero** $\star$-edges: at $k = 0$, $\mathcal{C}^p_{0, 0} \equiv 0$; recursively for $k \ge 1$ with $u = 2^{k-1} - 1$, $v = 2^k - 1$, $s = s_{k-1}$, $\alpha = a_{2^k}$, $D_\alpha := q s + s + 2 - (2 q s + q + 1)\alpha > 0$, $\gamma_{\mathrm{sd}} := \frac{(1-q)(s+\alpha)}{(1-q\alpha) D_\alpha} > 0$, and $\mu_{\mathrm{right}} := \frac{1+qs}{1-q\alpha} + \gamma_{\mathrm{sd}}(2 - q\alpha + q s) > 0$,
$$
\mathcal{C}^p_{0, v} = \mathcal{C}^p_{0, u} + \mu_{\mathrm{right}}\,\mathcal{C}^p_{u+1, v} + \gamma_{\mathrm{sd}}\!\left[(1 - q\alpha) T_u + (1 + q s) T_v + (1+qs)(\alpha-1) Q_{v, u}^{(q)} + (1+qs)(1-q\alpha) Q_{u, v}^{(q)}\right],
$$
where $T_r := (1-q)\sum_{i=u+1}^{v-1} \omega_i^{u+1, v} Q_{r, i}^{(q)}$ ($r \in \{u, v\}$).

**Proof.** Part (1) is direct expansion: $q s_k Q_{\star m}^{(q)} + \frac{q s_k}{2(1-q)}\|x_m - g_m\|^2 = -q s_k f_m + q s_k \langle g_m, x_m \rangle - \frac{q s_k}{2}\|g_m\|^2 + \frac{q s_k}{2}\|x_m - g_m\|^2 = -q s_k f_m + \frac{q s_k}{2}\|x_m\|^2$. Part (2) combines Equations (3.18) and (3.24) of Zhang & Jiang (`arXiv:2611.05242v1`) under $Q_{ij}^{(q)} = -Q_{j, i}^{\mathrm{ZJ}}$; positivity of $D_\alpha, 1-q\alpha, \alpha-1$ follows from Lemma 1(5). $\square$

---

## §3. Proof of Theorem 1 (Exact All-$n$ Squared-Distance Theorem)

**Lemma 3 (Distance Contraction Block Lemma).** Let $h$ be any primitive schedule of length $m$ with $s = \sigma_q(h) \ge 0$, and let $\alpha \in [0, \beta(s)]$ where $\beta(s) = \frac{q s + s + 2}{2 q s + q + 1} < \frac{1}{q}$. Setting $x_{m+1} = x_m - \alpha g_m$, we have the exact polynomial identity
$$
\mathrm{RHS}_{\mathrm{prim}}(x_m, g_m, f_m) = \left(\frac{1 + q s}{1 - q\alpha}\right)^2 \frac{1}{2}\|x_{m+1}\|^2 + c_1 Q_{m\star}^{(q)} + c_2 Q_{\star m}^{(q)} + d_{\mathrm{dist}} \|g_m - q x_m\|^2,
$$
where
$$
c_1 := \frac{(\alpha + s)(1 + q s)}{1 - q\alpha} \ge 0, \qquad
c_2 := \frac{\alpha + q s (2 - q)\alpha + q s (s + 1)}{1 - q\alpha} \ge 0,
$$
$$
d_{\mathrm{dist}} := \frac{(\alpha + s)\bigl((q s + s + 2) - (2 q s + q + 1)\alpha\bigr)}{2(1 - q)(1 - q\alpha)^2} \ge 0.
$$

**Proof.** Substitute Lemma 2(1) and the definitions of $Q_{m\star}^{(q)}$ and $Q_{\star m}^{(q)}$:
- Coefficient of $f_m$: $c_1 - c_2 = \frac{s(1-q)(1-q\alpha)}{1-q\alpha} = s(1-q)$, matching $\mathrm{RHS}_{\mathrm{prim}}$.
- Clearing denominators by $2(1-q)(1-q\alpha)^2$, direct expansion of the quadratic forms in $(x_m, g_m)$ matches every coefficient of $\|x_m\|^2$, $\langle x_m, g_m \rangle$, and $\|g_m\|^2$ identically (verified symbolically in $\mathbb{Q}[q, s, \alpha, x_m, g_m, f_m]$ by `verify.py` Identity B).
- Nonnegativity: $1 - q\alpha > 0$, $1 - q > 0$, $2 - q > 1 > 0$, $\alpha, s \ge 0$ give $c_1, c_2 \ge 0$ immediately, and $(qs + s + 2) - (2qs + q + 1)\alpha = (2qs + q + 1)(\beta(s) - \alpha) \ge 0$ gives $d_{\mathrm{dist}} \ge 0$. (At the boundary $\alpha = \beta(s)$, $d_{\mathrm{dist}} = 0$, recovering Zhang & Jiang Proposition 5.1(i).) $\square$

**Proof of Theorem 1.**
For each $k \ge 0$, the dyadic block $B_k := [\tilde{h}^{(2^k-1)}, a_{2^{k+1}}]$ consists of the primitive schedule $\tilde{h}^{(2^k-1)}$ followed by $\alpha = a_{2^{k+1}}$. By Lemma 1(5), $0 < a_{2^{k+1}} < \beta(s_k)$, so Lemmas 2 and 3 yield the exact rank-1 certificate
$$
\delta_k \|x_0\|^2 - \|x_{2^k}\|^2 = 2\delta_k\Bigl(\mathcal{C}^p_{0, 2^k-1} + (1-q)\sum_{i=0}^{2^k-2}\omega_i^{0, 2^k-1} Q_{\star i}^{(q)} + c_1 Q_{m\star}^{(q)} + c_2 Q_{\star m}^{(q)} + d_{\mathrm{dist}}\|g_m - q x_m\|^2\Bigr) \ge 0,
$$
where $\delta_k := \left(\frac{1 - q a_{2^{k+1}}}{1 + q s_k}\right)^2 = \left(\frac{w_k(w_k - 1)}{w_k + 1}\right)^2 = \prod_{i=1}^{2^k} (1 - q h_i)^2$ by Lemma 1(4).

Now let $n = \sum_{r=1}^w 2^{k_r}$ with $k_1 > k_2 > \dots > k_w \ge 0$. For each $1 \le r \le w$, let $n_{r-1} := \sum_{t=1}^{r-1} 2^{k_t}$ (with $n_0 = 0$). Since $k_1 > \dots > k_{r-1} > k_r$, $2^{k_r + 1}$ divides $n_{r-1}$, so $\nu_2(n_{r-1} + i) = \nu_2(i)$ for every $1 \le i \le 2^{k_r}$. Hence the $r$-th segment $h^{(\infty)}_{(n_{r-1}+1):n_r}$ is an exact copy of $B_{k_r}$. Weighting the $r$-th block identity by $\prod_{t=r+1}^w \delta_{k_t} > 0$ and summing over $r = 1, \dots, w$ telescopes $\|x_{n_1}\|^2, \dots, \|x_{n_{w-1}}\|^2$ to give an exact rank-$w$ nonnegative $\mathcal{F}_{q, 1}$ certificate for
$$
\|x_n\|^2 \le \left(\prod_{r=1}^w \delta_{k_r}\right) \|x_0\|^2 = \left(\prod_{i=1}^n (1 - q h_i)^2\right) \|x_0\|^2.
$$
Matching lower bound: on $f(x) = \frac{q}{2} x^2 \in \mathcal{F}_{q, 1}(\mathbb{R})$ with $x_0 = 1$, $x_n = \prod_{i=1}^n (1 - q h_i)$, attaining equality at every $n \ge 1$.

For the corollaries: (1) $h^{(2^k)}_{1:n} = h^{(\infty)}_{1:n}$ for all $1 \le n \le 2^k - 1$; (2) $0 < 1 - q h_i = \frac{1-q}{1+y_{2^{\nu_2(i)+1}}} < 1$ implies $\delta(n; q)$ is strictly decreasing in $n$; and since $0 < y_{2^{k+1}} < z_{2^k} < 1$, we have $1 < \frac{1 + z_{2^k}}{1 + y_{2^{k+1}}} < 2$, hence $\tau_{2^k}^{\mathrm{AP}} < \delta(2^k; q) < 4\,\tau_{2^k}^{\mathrm{AP}}$. $\square$

---

## §4. Proof of Theorem 2 ($\mathcal{F}_{q, 1}$ Suffix-Transfer Lemma)

Write $m = 2^k - 1$, $p = x_m - g_m$, $e = Q_{m\star}^{(q)}$, $y = x_{m+1} = x_m - \alpha g_m$, and shifted suffix indices $j' = 2^k + j$ ($0 \le j \le r$). For any $b \in [0, 1]$, define the formal comparison datum
$$
v := (1 - b) p, \qquad g_v := 0, \qquad f_v := (1 - b) e + \frac{q(1 - b)^2}{2(1 - q)}\|p\|^2.
$$

**Lemma 4 (Exact $\mathcal{F}_{q, 1}$ Comparison-Point Identities).** For every datum $(x_{j'}, g_{j'}, f_{j'})$ and $p_{j'} := x_{j'} - g_{j'}$:
1. $Q_{v, j'}^{(q)} \equiv (1 - b) Q_{m, j'}^{(q)} + b Q_{\star, j'}^{(q)}$ identically.
2. $Q_{j', v}^{(q)} \equiv Q_{j', \star}^{(q)} - (1 - b) e + \frac{q(1 - b)}{1 - q} \langle p, p_{j'} \rangle - \frac{q(1 - b)^2}{1 - q}\|p\|^2$ identically.

**Proof.** Direct polynomial expansion after clearing $2(1-q)$ (verified symbolically in $\mathbb{Q}[q, b, x_m, g_m, f_m, x_{j'}, g_{j'}, f_{j'}]$ by `verify.py` Identities C1 and C2). Specifically, in $(1-b)Q_{m, j'}^{(q)} + b Q_{\star, j'}^{(q)} - Q_{v, j'}^{(q)}$, all terms in $f_{j'}, \|g_{j'}\|^2, \|x_{j'}\|^2, \langle g_{j'}, x_{j'} \rangle$ cancel automatically; the linear terms in $g_{j'}$ and $x_{j'}$ have coefficients $\frac{1}{1-q}(v - (1-b)(x_m - g_m))$ and $-\frac{q}{1-q}(v - (1-b)(x_m - g_m))$, both vanishing uniquely at $v = (1-b) p$; and the remaining term vanishes identically at $f_v = (1-b)e + \frac{q(1-b)^2}{2(1-q)}\|p\|^2$. Identity (2) follows by expanding $Q_{j', v}^{(q)} - Q_{j', \star}^{(q)} + f_v = \frac{q(1-b)}{2(1-q)}(2\langle p, p_{j'} \rangle - (1-b)\|p\|^2)$ and subtracting $f_v$. $\square$

**Proof of Theorem 2.**
Since $r < 2^k$, $\nu_2(2^k + i) = \nu_2(i)$ for $1 \le i \le r$, so the suffix steps after step $2^k$ match the length-$r$ suffix schedule. Formally substitute the comparison datum $(v, 0, f_v)$ as the reference point $\star$ in the suffix polynomial identity. Because all ordinary slacks $Q_{i', j'}^{(q)}$ are translation-invariant in $(x, f)$, they copy unchanged to shifted indices. The relative initial vector is
$$
y - v = (x_m - \alpha g_m) - (1 - b)(x_m - g_m) = b p - t_k g_m \qquad (t_k = \alpha - 1).
$$

*Part (a) ($M = 0$):* Every incoming $\star$-edge $\lambda_{\star j} Q_{v, j'}^{(q)}$ splits by Lemma 4(1) into $(1-b)\lambda_{\star j} Q_{m, j'}^{(q)} + b\lambda_{\star j} Q_{\star, j'}^{(q)}$. Moving $f_v$ across gives
$$
\tau\|b p - t_k g_m\|^2 + f_v - f_{2^k+r} = (\text{nonnegative shifted \& split slacks}) + \sum_s d_s \|\ell_s(b p - t_k g_m, g_{2^k}, \dots, g_{2^k+r})\|^2.
$$
Subtract this from $2 K$ times the primitive identity of Lemma 2 ($\frac{1}{2}\|x_0\|^2 = \mathcal{C}^p_{0, m} + (1-q)\sum_{i<m}\omega_i Q_{\star i}^{(q)} + \mathrm{RHS}_{\mathrm{prim}}$). Setting $K = \left(\frac{t_k}{s_k+1}\right)^2 \tau$, $c_2(b) := 2\bigl(K(1 + q s_k) + \tau b t_k\bigr) > 0$, and $c_1(b) := 2 K(s_k + 1) + 2\tau b t_k - (1 - b)$:
- The $f_m$ coefficient vanishes since $2 K s_k(1 - q) - (1 - b) - (c_1 - c_2) = 0$.
- Writing $x_m = p + g_m$, both the $\|g_m\|^2$ and $\langle p, g_m \rangle$ coefficients vanish identically (verified symbolically by `verify.py` Identity D1), leaving
$$
2 K\,\mathrm{RHS}_{\mathrm{prim}} - \bigl(\tau\|b p - t_k g_m\|^2 + f_v\bigr) - c_1(b) Q_{m\star}^{(q)} - c_2(b) Q_{\star m}^{(q)} = A_p(b)\|p\|^2,
$$
where $A_p(b) = (K - \tau b^2) + \frac{q}{2(1-q)}(4 K(s_k+1) + 4\tau b t_k - (1-b)^2)$.

*Part (b) ($M = \lambda_{i'\star} > 0$ with translated inner square $d_{\mathrm{in}}\|u\|^2$, $u := p_{i'} - v$):* After substituting the shifted origin $v = (1 - b) p$ into the centered suffix identity, the inner square becomes $d_{\mathrm{in}}\|u\|^2$ with $u = x_{i'} - g_{i'} - v = p_{i'} - v$. By Lemma 4(2), $M Q_{i', v}^{(q)}$ contributes $-M(1-b)e$ (shifting $c_1(b)$ by $-M(1-b)$ to $c_1(b; H)$ without changing $A_p(b)$, since $e = Q_{m\star}^{(q)}$) plus
$$
M\frac{q}{1-q}\langle v, p_{i'}\rangle - M\frac{q}{1-q}\|v\|^2 = M\frac{q}{1-q}\langle v, u + v\rangle - M\frac{q}{1-q}\|v\|^2 = M\frac{q(1-b)}{1-q}\langle p, u\rangle,
$$
where the $-M\frac{q}{1-q}\|v\|^2$ term cancels identically! Combining with $d_{\mathrm{in}}\|u\|^2$ and completing the square in $u$ gives the exact identity
$$
d_{\mathrm{in}}\|u\|^2 + M\frac{q(1-b)}{1-q}\langle p, u\rangle = d_{\mathrm{in}}\left\|u + \frac{M q(1-b)}{2 d_{\mathrm{in}}(1-q)} p\right\|^2 - \mathrm{pen}_{\mathrm{exact}}\cdot(1-b)^2\|p\|^2, \qquad \mathrm{pen}_{\mathrm{exact}} = \frac{M^2 q^2}{4(1-q)^2 d_{\mathrm{in}}},
$$
leaving the exact $\|p\|^2$ coefficient $A_p^{\mathrm{eff}}(b) = A_p(b) - \mathrm{pen}_{\mathrm{exact}}\cdot(1-b)^2$. (Any larger conservative penalty $\mathrm{pen}_{\mathrm{cons}} > \mathrm{pen}_{\mathrm{exact}}$ satisfies $A_p^{\mathrm{eff}}(b) > A_p^{\mathrm{cons}}(b)$ for every $b \in [0, 1)$ while agreeing at $b = 1$.)

*Part (c):* For any penalty parameter $P = 2(1-q)\mathrm{pen} \ge 0$, expanding $2(1-q) A_p^{(P)}(b) := 2(1-q)\bigl(A_p(b) - \mathrm{pen}(1-b)^2\bigr) = A_2 b^2 + A_1 b + A_0$ with
$$
A_2 = -(2\tau(1-q) + q + P) < 0, \qquad A_1 = 2 q(1 + 2\tau t_k) + 2 P > 0, \qquad A_0 = 2 K(1 + 2 q s_k + q) - q - P,
$$
and substituting Lemma 1(1,4) yields exact polynomial factorizations (`verify.py` Identities E1 & E2):
$$
\mathrm{disc}_{\mathrm{eff}} = A_1^2 - 4 A_2 A_0 = \frac{32 \tau w_k^2 (1 - q)}{(w_k + 1)^4}\Bigl(2(1-q)\tau - (q + P)(w_k^2 - 1)\Bigr),
$$
$$
2(1-q) A_p^{\mathrm{eff}}(1) = A_2 + A_1 + A_0 = -\frac{8 \tau w_k^2 (1 - q)(w_k - 1)}{(w_k + 1)^3} < 0,
$$
$$
b_{\mathrm{vert}}(P) - 1 = -\frac{A_1}{2 A_2} - 1 = -\frac{4 \tau w_k^2 (1 - q)}{(w_k + 1)^2\bigl(2\tau(1-q) + q + P\bigr)} < 0.
$$
Because $A_2 < 0$, $b_{\mathrm{vert}}(P) \in (0, 1)$, and $A_p^{\mathrm{eff}}(1) < 0$, whenever $\mathrm{disc}_{\mathrm{eff}} > 0$ we have $A_p^{\mathrm{eff}}(b_{\mathrm{vert}}) > 0 > A_p^{\mathrm{eff}}(1)$, so the larger root $b_+^{\mathrm{eff}} = \frac{-A_1 - \sqrt{\mathrm{disc}_{\mathrm{eff}}}}{2 A_2}$ lies strictly in $(b_{\mathrm{vert}}(P), 1)$ and satisfies $A_p^{\mathrm{eff}}(b_+^{\mathrm{eff}}) = 0$. $\square$

---

## §5. Proof of Theorem 3 (Line-by-Line Positivity & Matching 1D Witnesses)

First we establish a **Master Positivity Lemma** for the $M = 0$ Rank-1 transfer ($P = 0$, $b = b_+(\tau)$).

**Lemma 5 (Universal $M = 0$ Rank-1 Positivity Criterion).** Fix $q \in (0, 1)$, $k \ge 1$, and $\tau > 0$. If
$$
2(1 - q)\tau > q(w_k^2 - 1)\cdot\frac{(w_k + 1)^2}{2 w_k z_{2^k}(w_k^2 + 1)}, \tag{$\star$}
$$
then $\mathrm{disc}(q, w_k, \tau) > 0$, $b_+(\tau) \in (0, 1)$, $c_1(b_+(\tau)) > 0$, and $c_2(b_+(\tau)) > 0$.

**Proof.** Note that $(w_k + 1)^2 - 2 w_k z_{2^k}(w_k^2 + 1) = (w_k + 1)^2 - (1 + 2w_k - w_k^2)(w_k^2 + 1) = w_k^2(w_k - 1)^2 > 0$, so the fraction in $(\star)$ exceeds $1$. Hence $(\star)$ implies $2(1-q)\tau > q(w_k^2 - 1)$, which gives $\mathrm{disc} > 0$ and $b_+(\tau) \in (0, 1)$ by Theorem 2(c). Let $R := \sqrt{2\tau(1-q)\bigl(2(1-q)\tau - q(w_k^2 - 1)\bigr)} > 0$, so $\sqrt{\mathrm{disc}} = \frac{4 w_k}{(w_k+1)^2} R$. Expanding $c_1(b_+(\tau))$ in $(q, w_k, \tau, R)$ gives $c_1(b_+(\tau)) = \frac{P_1 + Q_1 R}{\mathrm{den}_1}$ with $\mathrm{den}_1 = q(w_k-1)(w_k+1)^7(2\tau(1-q)+q) > 0$,
$$
Q_1 = 2 w_k(w_k - 1)(w_k + 1)^3\bigl(4\tau(1-q) w_k z_{2^k} + q(w_k+1)^2\bigr) > 0,
$$
and exact norm difference
$$
Q_1^2 R^2 - P_1^2 = 8 q \tau w_k^2(1-q)(w_k-1)^2(w_k+1)^8(2\tau(1-q)+q)\Bigl[2(1-q)\tau\cdot 2 w_k z_{2^k}(w_k^2+1) - q(w_k^2-1)(w_k+1)^2\Bigr].
$$
By $(\star)$, the bracket is strictly positive, so $Q_1 R > |P_1|$, giving $P_1 + Q_1 R > 0$ and hence $c_1(b_+(\tau)) > 0$. Positivity of $c_2(b_+(\tau)) = 2(K(1+qs_k) + \tau b_+ t_k)$ is immediate. $\square$

---

### Row 1: $n = 2^k$ ($k \ge 1$, all $q \in (0, 1)$)

Take the empty suffix ($r = 0$, $M = 0$, $\tau = 1/2$): in $\mathcal{F}_{q, 1}$, $\frac{1}{2}\|z_0\|^2 - f_0 = Q_{\star 0}^{(q)} + \frac{1}{2(1-q)}\|z_0 - g_0\|^2$ (rank $1$, $\lambda_{\star 0} = 1$). We verify $(\star)$ at $\tau = 1/2$: since $2 w_k z_{2^k}(w_k^2+1) + (w_k^2-1)(w_k+1)^2 = (1 + 2w_k + 2w_k^3 - w_k^4) + (w_k^4 + 2w_k^3 - 2w_k - 1) = 4 w_k^3$, the bracket in Lemma 5 becomes
$$
(1 - q)\cdot 2 w_k z_{2^k}(w_k^2 + 1) - q(w_k^2 - 1)(w_k + 1)^2 = 2 w_k\bigl(z_{2^k}(w_k^2 + 1) - 2 q w_k^2\bigr).
$$
For every $k \ge 1$, $z_{2^k} \ge z_2 = q w_0 > q w_1 \ge q w_k$, and for every $w_k > 1$, $w_k(w_k^2 + 1) - 2 w_k^2 = w_k(w_k - 1)^2 > 0$. Therefore
$$
z_{2^k}(w_k^2 + 1) - 2 q w_k^2 > q w_k(w_k - 1)^2 > 0 \qquad (\forall k \ge 1,\ \forall q \in (0, 1)).
$$
By Lemma 5 and Theorem 2(a,c), $b = b_+(1/2)$ yields a **rank-1** exact $\mathcal{F}_{q, 1}$ certificate with rate $K_k = \frac{1}{2}\left(\frac{w_k - 1}{w_k + 1}\right)^2$ and sole residual square $\frac{1}{2(1-q)}\|b_+ p - t_k g_m - g_{2^k}\|^2$.

*Matching lower bound:* On $f(x) = \frac{1}{2} x^2 \in \mathcal{F}_{q, 1}(\mathbb{R})$ with $x_0 = 1$, Lemma 1(4) gives $x_{2^k} = \prod_{i=1}^{2^k}(1 - h_i) = \frac{w_k - 1}{w_k + 1}$, so $f(x_{2^k}) = \frac{1}{2}\left(\frac{w_k - 1}{w_k + 1}\right)^2 = K_k$. $\square$

---

### Row 2: $n = 2^k + 2^j - 1$ ($j \ge 1$, $k \ge j + 2$, all $q \in (0, 1)$)

**Upper bound (Rank 1).** Take the length-$r$ ($r = 2^j - 1$) primitive suffix $\tilde{h}^{(2^j-1)}$ with $\eta_j := 1 + 2 s_j + q s_j^2$ and $\tau_j := \frac{1}{2\eta_j}$. Adding $(1 + s_j + q s_j^2)(Q_{\star r}^{(q)} + f_r) - (1 + s_j + q s_j^2) f_r$ (Zhang & Jiang Proposition 3.4, Eq. (3.11)) to Lemma 2 yields an exact **rank-1** certificate with **zero outgoing $\star$-mass** ($M = 0$):
$$
\tau_j\|z_0\|^2 - f_r = \frac{1}{\eta_j}\!\left(\mathcal{C}^p_{0, r} + (1-q)\sum_{i=0}^{r-1}\omega_i^{0, r} Q_{\star i}^{(q)} + (1+s_j)(1+q s_j) Q_{\star r}^{(q)} + \frac{1}{2(1-q)}\|(1+q s_j) z_r - (1+s_j) g_r\|^2\right).
$$
By Lemma 1(4), $2(1-q)\tau_j = \frac{q \xi_j^2}{1 - q - \xi_j^2}$. Substituting $w_k^2 - 1 = 2 w_k \xi_k$ and canceling $2 q w_k > 0$, condition $(\star)$ of Lemma 5 is equivalent to
$$
\frac{\xi_j^2}{1 - q - \xi_j^2} > \frac{\xi_k (w_k + 1)^2}{z_{2^k}(w_k^2 + 1)}.
$$
Proof for all $j \ge 1$, $k \ge j + 2$, $q \in (0, 1)$:
1. By Lemma 1(2), $\xi_{m+1} < \xi_m^2 < \xi_m$, so $\xi_k \le \xi_{j+2} < \xi_{j+1}^2$ and $\xi_{j+1} < \xi_j^2$.
2. Since $w_m = \xi_m + \sqrt{1+\xi_m^2} > 1 + \xi_m$, $z_{2^k} \ge z_{2^{j+2}} = z_{2^j} w_j w_{j+1} > z_{2^j}(1 + \xi_j) w_{j+1}$.
3. Since $w_k > 1$, $\frac{(w_k+1)^2}{w_k^2+1} = 1 + \frac{2 w_k}{w_k^2+1} < 2$.
4. Since $1 - q - \xi_j^2 < 1 - \xi_j^2 = z_{2^j}(1 + \xi_j)$ and $\frac{2\xi_{j+1}}{w_{j+1}} = \frac{2\xi_{j+1}}{\xi_{j+1} + \sqrt{1+\xi_{j+1}^2}} < 1$:
$$
\frac{\xi_k(w_k+1)^2}{z_{2^k}(w_k^2+1)} < \frac{2\xi_{j+2}}{z_{2^{j+2}}} < \frac{2\xi_{j+1}^2}{z_{2^j}(1+\xi_j)w_{j+1}} < \frac{\xi_j^2}{z_{2^j}(1+\xi_j)}\cdot\frac{2\xi_{j+1}}{w_{j+1}} < \frac{\xi_j^2}{z_{2^j}(1+\xi_j)} < \frac{\xi_j^2}{1 - q - \xi_j^2}.
$$
Thus Lemma 5 and Theorem 2(a,c) produce an exact **rank-1** $\mathcal{F}_{q, 1}$ certificate for $\tau(2^k + 2^j - 1; q) \le \gamma_k^{(1)}\tau_j$.

**Matching 1D asymmetric $\mathcal{F}_{q, 1}$ Huber witness (all $k \ge j \ge 1$, all $q \in (0, 1)$).**
Set $x_0 = 1$, $r_+ := \frac{1}{1 + s_k} > 0$, $S_j := 1 + 2 s_j + q s_j^2$, $r_- := \frac{(a_{2^{k+1}} - 1) r_+}{S_j} > 0$, and define $f \in \mathcal{F}_{q, 1}(\mathbb{R})$ with $f(0) = 0$ and continuous derivative
$$
f'(x) = \begin{cases} q x + (1-q) r_+, & x > r_+, \\ x, & -r_- \le x \le r_+, \\ q x - (1-q) r_-, & x < -r_-. \end{cases}
$$
Since $f''(x) \in \{q, 1\}$ everywhere away from $\{-r_-, r_+\}$, $f \in \mathcal{F}_{q, 1}(\mathbb{R})$ with unique minimizer $x_\star = 0, f_\star = 0$.
- *Prefix $0 \le i \le m = 2^k - 1$:* Letting $\sigma^{(i)} = \sigma_q(h_{1:i}) \le s_k$, induction on $x_{i+1} = (1 - q h_{i+1})x_i - (1-q) h_{i+1} r_+$ using $1 + q\sigma^{(i+1)} = \frac{1+q\sigma^{(i)}}{1-qh_{i+1}}$ and $\sigma^{(i+1)} = \frac{\sigma^{(i)}+h_{i+1}}{1-qh_{i+1}}$ gives
$$
x_i = \frac{1 - \frac{(1-q)\sigma^{(i)}}{1+s_k}}{1 + q\sigma^{(i)}}, \qquad x_i - r_+ = \frac{s_k - \sigma^{(i)}}{(1+s_k)(1+q\sigma^{(i)})} \ge 0,
$$
so every prefix iterate stays in $[r_+, 1]$ and $x_m = r_+$, $g_m = r_+$.
- *Large step $m \to m+1$:* $x_{m+1} = r_+ - a_{2^{k+1}} r_+ = -(a_{2^{k+1}} - 1) r_+ = -S_j r_- < -r_-$.
- *Suffix $0 \le i \le 2^j - 1$:* By the identical induction on $x \le -r_-$ (since $S_j - \sigma^{(i)} \ge S_j - s_j = 1 + s_j(1 + q s_j) > 0$), $x_{m+1+i} = -\frac{S_j - (1-q)\sigma^{(i)}}{1+q\sigma^{(i)}} r_- \le -r_-$, ending at $x_n = -\frac{S_j - (1-q)s_j}{1+qs_j} r_- = -(1 + s_j) r_-$.
- *Attainment:* Evaluating $f(x_n) = \frac{q}{2} x_n^2 - (1-q) r_- x_n - \frac{1-q}{2} r_-^2$ yields
$$
f(x_n) = \frac{r_-^2}{2}\bigl(q(1+s_j)^2 + 2(1-q)(1+s_j) - (1-q)\bigr) = \frac{r_-^2 S_j}{2} = \frac{(a_{2^{k+1}}-1)^2 r_+^2}{2 S_j} = \gamma_k^{(1)}\tau_j. \qquad \square
$$

---

### Row 3: $n = 2^k + 2^j$ ($j \ge 1$, $k \ge j + 2$, all $q \in (0, 1)$)

Consider the inner $2^j$-block certificate from Theorem 2(a) with $\tau = 1/2$, rate $K_j = \frac{1}{2}\left(\frac{w_j-1}{w_j+1}\right)^2$, and free parameter $b_{\mathrm{in}} \in [b_-, b_+]$ (where $b_- < b_+$ are the roots of $A_{p, \mathrm{in}}(b) = 0$). From Lemma 5 in Row 1, $Q_1 R > |P_1|$ implies $c_{1, \mathrm{in}}(b_-) = \frac{P_1 - Q_1 R}{\mathrm{den}_1} < 0 < \frac{P_1 + Q_1 R}{\mathrm{den}_1} = c_{1, \mathrm{in}}(b_+)$. Because $c_{1, \mathrm{in}}(b) = 2 K_j(s_j + 1) + t_j b - (1 - b)$ is strictly increasing in $b$, its unique root $b_{\mathrm{zero}} := \frac{1 - 2 K_j(s_j + 1)}{1 + t_j}$ satisfies $b_- < b_{\mathrm{zero}} < b_+$ for **every** $j \ge 1$ and $q \in (0, 1)$. Two exhaustive cases arise according to the sign of $c_{1, \mathrm{in}}(0) = 2 K_j(s_j + 1) - 1$:

**Case 3A: $c_{1, \mathrm{in}}(0) \le 0$ (equivalently $b_{\mathrm{zero}} \in [0, b_+)$, which holds in particular for all $j \in \{1, 2\}$ and all $q \in (0, 1)$).**
Choose $b_{\mathrm{in}} = b_{\mathrm{zero}} \in [0, b_+)$. Then $M = c_{1, \mathrm{in}}(b_{\mathrm{zero}}) = 0$ and $d_{\mathrm{in}} = A_{p, \mathrm{in}}(b_{\mathrm{zero}}) > 0$ (giving a rank-2 inner certificate with zero outgoing $\star$-mass). We verify $(\star)$ of Lemma 5 for the outer $2^k$-block with $\tau = K_j$: we need
$$
(1 - q)\left(\frac{w_j - 1}{w_j + 1}\right)^2 > \frac{q \xi_k(w_k + 1)^2}{z_{2^k}(w_k^2 + 1)}.
$$
By Lemma 1(2) applied repeatedly from $0 \to j \to j+1 \to j+2 \le k$ and $1 < w_{j+1} < w_j \le w_0 < \rho$,
$$
\frac{z_{2^k}}{\xi_k} \ge \frac{z_{2^{j+2}}}{\xi_{j+2}} = \frac{w_{j+1}+1}{w_{j+1}-1}\cdot\frac{w_j+1}{w_j-1}\cdot\frac{z_{2^j}}{\xi_j} \ge \left(\frac{w_j+1}{w_j-1}\right)^2 \cdot \frac{w_0+1}{w_0-1}\cdot\frac{z_1}{\xi_0} > \rho\left(\frac{w_j+1}{w_j-1}\right)^2 \frac{q}{1 - q}.
$$
Since $\rho = 1 + \sqrt{2} > 2 > \frac{(w_k+1)^2}{w_k^2+1}$, rearranging immediately yields $(1-q)\left(\frac{w_j-1}{w_j+1}\right)^2 > \frac{q\xi_k(w_k+1)^2}{z_{2^k}(w_k^2+1)}$. Choosing $b_{\mathrm{out}} = b_+(K_j)$ eliminates $\|p\|^2$ and produces an exact **rank-2** certificate for $K = \gamma_k^{(1)} K_j = \frac{1}{2}\gamma_k^{(1)}\gamma_j^{(1)}$.

**Case 3B: $c_{1, \mathrm{in}}(0) > 0$ (equivalently $b_- < b_{\mathrm{zero}} < 0$, which occurs only for $j \ge 3$ and small $q$).**
Choose $b_{\mathrm{in}} = 0 \in (b_-, b_+)$. Then $M_0 := c_{1, \mathrm{in}}(0) = 2 K_j(s_j + 1) - 1 > 0$, $H = 1 + M_0 = 2 K_j(s_j + 1)$, and $d_{\mathrm{in}} := A_{p, \mathrm{in}}(0) > 0$ satisfies $2(1-q)d_{\mathrm{in}} = 2 K_j(1 + 2 q s_j + q) - q$. Using $q s_j = \frac{z_{2^j} - q}{\xi_j}$ gives $1 + 2 q s_j + q = \frac{(1-q)(1 + z_{2^j})}{\xi_j}$, while $q M_0 = 2(1-q) K_j \frac{z_{2^j}}{\xi_j} - q > 0$. Subtracting yields
$$
2(1-q) d_{\mathrm{in}} - 2 q M_0 = 2(1-q) K_j \frac{1 - z_{2^j}}{\xi_j} + q = 2(1-q) K_j + q > 0,
$$
hence $q M_0 < \frac{1}{2}\cdot 2(1-q) d_{\mathrm{in}}$. Therefore, comparing the true penalty parameter $P_{\mathrm{exact}} := \frac{(q M_0)^2}{2(1-q)d_{\mathrm{in}}}$ with the conservative upper bound $P_0 := 2 q M_0 + P_{\mathrm{exact}} > P_{\mathrm{exact}}$, we obtain
$$
q H = q(1 + M_0) < q + 2 q M_0 < q + P_0 < q + \frac{5}{2} q M_0 < \frac{5}{2} q H = 5(1-q) K_j \frac{z_{2^j}}{\xi_j}.
$$
Now verify the two conditions of Theorem 2(b,c) at $k \ge j + 2$:
1. *Positive Schur discriminant ($\mathrm{disc}_{\mathrm{exact}} > \mathrm{disc}_{\mathrm{cons}} > 0$):* Since $w_k \xi_k \le w_{j+2} \xi_{j+2}$, Lemma 1(2) gives
$$
\frac{(q + P_{\mathrm{exact}})(w_k^2 - 1)}{2(1-q) K_j} < \frac{(q + P_0)(w_k^2 - 1)}{2(1-q) K_j} < \frac{5(1-q) K_j \frac{z_{2^j}}{\xi_j} \cdot 2 w_k \xi_k}{2(1-q) K_j} \le 5 w_{j+2}\frac{z_{2^j} \xi_{j+2}}{\xi_j} = 5 (w_{j+2} z_{2^{j+2}})\cdot\frac{w_j-1}{w_j+1}\cdot\frac{w_{j+1}-1}{w_{j+1}+1}.
$$
Because $w_{j+2} z_{2^{j+2}} = z_{2^{j+3}} < 1$ and $\frac{w_m - 1}{w_m + 1} < a = \sqrt{2} - 1$, the right-hand side is strictly less than $5 a^2 = 15 - 10\sqrt{2} < 1$ (since $14^2 = 196 < 200 = (10\sqrt{2})^2$). Hence $2(1-q) K_j > (q + P_0)(w_k^2 - 1) > (q + P_{\mathrm{exact}})(w_k^2 - 1)$, so both the conservative discriminant $\mathrm{disc}_{\mathrm{cons}}$ (with $P_0$) and the exact discriminant $\mathrm{disc}_{\mathrm{exact}}$ (with $P_{\mathrm{exact}}$) are strictly positive.
2. *Nonnegative bridge multiplier at $b_{\mathrm{vert}}(P_0)$ and at the exact Rank-2 root $b_+^{\mathrm{exact}}$:* Since $b_{\mathrm{vert}}(P) = 1 - \frac{2 K_j(1 - q a_{2^{k+1}})}{q + P + 2(1-q) K_j}$ is strictly increasing in $P$ and $q + P_0 > q H$, letting $b_{\mathrm{lb}} := \frac{q H + 2 q K_j t_k}{q H + 2(1-q) K_j}$ gives $b_{\mathrm{lb}} < b_{\mathrm{vert}}(P_0) < b_+^{\mathrm{cons}} < 1$, where $b_+^{\mathrm{cons}}$ is the larger root of the conservative quadratic $A_p^{(P_0)}(b) = 0$. Because $P_{\mathrm{exact}} < P_0$, the true quadratic satisfies $A_p^{\mathrm{eff}}(b_+^{\mathrm{cons}}) > A_p^{(P_0)}(b_+^{\mathrm{cons}}) = 0 > A_p^{\mathrm{eff}}(1)$, so its larger root $b_+^{\mathrm{exact}}$ lies strictly farther right:
$$
b_{\mathrm{lb}} < b_{\mathrm{vert}}(P_0) < b_+^{\mathrm{cons}} < b_+^{\mathrm{exact}} < 1.
$$
Because $c_{1, \mathrm{out}}(b; H)$ is strictly increasing in $b$, it suffices to show $c_{1, \mathrm{out}}(b_{\mathrm{lb}}; H) > 0$. Direct rational expansion (`verify.py` Identity G) yields
$$
q(w_k+1)^4\bigl(q H + 2(1-q) K_j\bigr)\,c_{1, \mathrm{out}}(b_{\mathrm{lb}}; H) = 4 K_j w_k(1-q)\Bigl[4 K_j w_k(1-q) z_{2^k} - q H (w_k^2 - 1)(2 w_k + 1)\Bigr].
$$
Substituting $q H = 2(1-q) K_j \frac{z_{2^j}}{\xi_j}$ and $w_k^2 - 1 = 2 w_k \xi_k$, the bracket equals $4 K_j w_k(1-q)\xi_k\bigl(\frac{z_{2^k}}{\xi_k} - (2 w_k + 1)\frac{z_{2^j}}{\xi_j}\bigr)$. By Lemma 1(2), for all $k \ge j + 2$,
$$
\frac{z_{2^k}}{\xi_k} > \rho^{k-j}\frac{z_{2^j}}{\xi_j} \ge \rho^2 \frac{z_{2^j}}{\xi_j} = (2\rho + 1)\frac{z_{2^j}}{\xi_j} > (2 w_k + 1)\frac{z_{2^j}}{\xi_j}.
$$
Hence $c_{1, \mathrm{out}}(b_+^{\mathrm{exact}}; H) > c_{1, \mathrm{out}}(b_{\mathrm{vert}}(P_0); H) > c_{1, \mathrm{out}}(b_{\mathrm{lb}}; H) > 0$. Taking $b_{\mathrm{out}} = b_+^{\mathrm{exact}}$ eliminates $\|p\|^2$ and gives an exact **rank-2** certificate (and taking $b_{\mathrm{out}} = b_{\mathrm{vert}}(P_0)$ gives an alternative pure-rational rank-3 certificate in $\mathbb{Q}(q, w_j, w_k)$, verified in full $(n+2)\times(n+2)$ assembled PEP form at $n = 40, q = 1/21$ by `verify.py`).

*Matching lower bound:* On $f(x) = \frac{1}{2} x^2 \in \mathcal{F}_{q, 1}(\mathbb{R})$ with $x_0 = 1$, $x_{2^k + 2^j} = \frac{w_k - 1}{w_k + 1}\cdot\frac{w_j - 1}{w_j + 1}$, attaining $\frac{1}{2}\gamma_k^{(1)}\gamma_j^{(1)}$. $\square$

---

## §6. Proof of Theorem 4 (Sharp All-Horizon Envelope & Spike Phase Transition)

**All-horizon envelope.** Let $n \ge 2$. If $n$ is even, write $m = \nu_2(n) \ge 1$ and $n_0 = n - 2^m$. Since $2^{m+1}$ divides $n_0$, the last $2^m$ steps of $h^{(\infty)}_{1:n}$ are an exact copy of $h^{(\infty)}_{1:2^m}$. Applying Theorem 1 on the first $n_0$ steps yields $\|x_{n_0}\|^2 \le \delta(n_0; q)\|x_0\|^2$, and applying Theorem 3 (Row 1) on the final $2^m$ steps yields
$$
f(x_n) \le \tau(2^m; q)\|x_{n_0}\|^2 \le \delta(n_0; q)\,\tau(2^m; q)\|x_0\|^2.
$$
If $n \ge 3$ is odd, the final step is $h_n = a_2 < b_1 = \frac{2}{1 + q} < 2$ by Lemma 1(5), so $1$-smooth descent $f(x_n) \le f(x_{n-1}) - h_n(1 - h_n/2)\|g_{n-1}\|^2 \le f(x_{n-1})$ gives $\tau(n; q) \le \tau(n - 1; q) \le \delta(n_0; q)\tau(2^m; q)$. Because $\delta(n_0; q) \le 1$ and $w_m \le w_1$ implies $\tau(2^m; q) = \frac{1}{2}\left(\frac{w_m - 1}{w_m + 1}\right)^2 \le \frac{1}{2}\left(\frac{w_1 - 1}{w_1 + 1}\right)^2 = \tau(2; q)$, we obtain $\tau(n; q) \le \tau(2; q)$ for every $n \ge 2$, with equality at $n = 2$ on $f(x) = \frac{1}{2} x^2$.

**Spike ratio and $\kappa_\star = \rho^2$ phase transition.** Combining Theorem 3 (Row 1) with $\tau(2^k - 1; q) = \frac{q \xi_k^2}{2(1-q)(1-q-\xi_k^2)}$ (Lemma 1(4) and Zhang & Jiang Theorem 3.2) and $\frac{(w_k-1)^2/(w_k+1)^2}{\xi_k^2} = \frac{4 w_k^2}{(w_k+1)^4}$ gives
$$
\frac{\tau(2^k; q)}{\tau(2^k - 1; q)} = \frac{1 - q}{q} \cdot \frac{4 w_k^2}{(w_k + 1)^4} \cdot (1 - q - \xi_k^2).
$$
As $k$ increases, $w_k \downarrow 1^+$ and $\xi_k \downarrow 0^+$. Since $w \mapsto \frac{4 w^2}{(w+1)^4} = \frac{4}{(w + 1/w + 2)^2}$ is strictly decreasing on $(1, \infty)$ with limit $1/4$ as $w \to 1^+$, and $(1 - q - \xi_k^2)$ is strictly increasing to $1 - q$, the product is **strictly increasing** in $k$ with exact limit $\frac{(1-q)^2}{4q} = \frac{(\kappa - 1)^2}{4\kappa}$. Finally, $\frac{(\kappa-1)^2}{4\kappa} > 1 \iff \kappa^2 - 6\kappa + 1 > 0 \iff \kappa > 3 + 2\sqrt{2} = \rho^2$ (since $\kappa > 1$). $\square$

---

## §7. Scope of Verification and Prior-Art Attribution

### Exact Zero-Float Verification Scope (`verify.py`)

`verify.py` uses **100% pure Python standard library** (`int`, `fractions.Fraction`, and an exact recursive quadratic extension tower `QuadField` with sound rational interval enclosures—zero floats, zero external packages, enforced by an AST self-audit):

| Component | Exact Scope Verified in `verify.py` | Generalization Scope in `proof.md` |
|---|---|---|
| Core algebraic identities (Lemmas 2–5, Theorem 2, Case 3B) | Exact sparse multivariate polynomial identities over $\mathbb{Q}$ (`Fraction`): 9 identities verified with zero residual | Holds identically for all real $q \in (0, 1)$, $w \in (1, \rho)$, $s, \alpha, \tau, b, P$ |
| Theorem 1 (all-$n$ squared distance) | Full $(n+2)\times(n+2)$ $\mathcal{F}_{q, 1}$ PEP Gram matrix + exact `LDL^T` PSD check for $n = 1, \dots, 12$ at $q = 1/4$ and $n = 1, \dots, 7$ at $q \in \{7/12, 7/55, 1/21\}$ (33 cases) | Analytic proof for all $n \ge 1$ and all $q \in (0, 1)$ |
| Theorem 3 Row 1 ($n = 2^k$, Rank 1) | Full $(n+2)\times(n+2)$ PEP Gram matrix + exact Rank-1 `LDL^T` PSD check for $k \in \{1, 2, 3\}$ across $q \in \{1/4, 7/12, 7/55, 1/21\}$ (9 cases) | Analytic proof for all $k \ge 1$ and all $q \in (0, 1)$ |
| Theorem 3 Row 2 ($n = 2^k + 2^j - 1$, Rank 1) | Full $(n+2)\times(n+2)$ PEP Gram matrix + exact Rank-1 `LDL^T` PSD check at $n = 9$ ($k=3, j=1$) across $q \in \{1/4, 7/12, 7/55, 1/21\}$ (4 cases) | Analytic proof for all $j \ge 1, k \ge j+2$, all $q \in (0, 1)$ |
| Theorem 3 Row 3 ($n = 2^k + 2^j$) | Case 3A: full $(n+2)\times(n+2)$ PEP Gram + Rank-2 `LDL^T` at $n = 10$ across $q \in \{1/4, 7/12, 7/55\}$ (3 cases). Case 3B: full $(n+2)\times(n+2)$ assembled PEP Gram + exact translated Rank-3 `LDL^T` at $b_{\mathrm{vert}}(P_0)$ AND exact $2\times 2$ Schur-block `LDL^T` + Rank-2 root dominance $b_+^{\mathrm{exact}} \in (b_+^{\mathrm{cons}}, 1)$ at $q = 1/21, (k, j) = (5, 3)$ [$n = 40$] | Analytic proof for all $j \ge 1, k \ge j+2$, all $q \in (0, 1)$ |
| Primal 1D witnesses & Theorem 4 spike dichotomy | Exact GD dynamics, exact attainment, and all $(n+2)(n+1)$ $\mathcal{F}_{q, 1}$ slacks (including all minimizer slacks $Q_{i\star}^{(q)}, Q_{\star i}^{(q)} \ge 0$) for $f(x) = \frac{q}{2}x^2$, $f(x) = \frac{1}{2}x^2$, asymmetric $\mathcal{F}_{q, 1}$ Huber, and spike dichotomy at $q = 7/55 < q_\star$ vs $q = 1/4 > q_\star$ (72 checks) | Analytic proof for all $n, k, j$ and all $q \in (0, 1)$ |

### Prior-Art Attribution

- **Altschuler & Parrilo (`arXiv:2309.07879`, Part I; `arXiv:2309.16530`, Part II, 2023/2025):** Introduced the strongly convex silver stepsize sequences $y_{2^k}, z_{2^k}, a_{2^k}, b_{2^k}$, the finite-horizon schedule $h^{(2^k)}$ and infinite limit $h^{(\infty)}$, proved the sharp completed-block distance bound $\|x_{2^k} - x_\star\|^2 \le \tau_{2^k}^{\mathrm{AP}}\|x_0 - x_\star\|^2$ for $h^{(2^k)}$ (Part I), and established the smooth-convex schedule limit as $q \to 0^+$ (Part II, Remark 2.2).
- **Zhang & Jiang (`arXiv:2611.05242v1`, Nov. 2026):** Introduced curvature-dependent primitive, $f$-dominant, and $g$-bounded schedules via $\sigma_q(h)$, proved the exact primitive block certificate $\mathcal{C}^p$ (Theorem 3.6 & Lemma 3.9, used in Lemma 2 above), the exact primitive function-value bound $\tau(2^k - 1; q) = \frac{1}{2(1 + 2 s_k + q s_k^2)}$ (Theorem 3.2 & Prop. 3.4), and Proposition 5.1(i) / Theorem 5.2 recovering $h^{(2^k)}$ at the boundary terminal step $\alpha = \beta(s_k) = b_{2^k}$; Lemma 3 above extends Proposition 5.1(i) from the boundary terminal step $\beta(s)$ to the entire interval $\alpha \in (0, \beta(s)]$.
- **Zhang, Lee, Du & Chen (`arXiv:2411.17668`, 2024):** Achieved anytime accelerated gradient descent via a different, specially designed schedule (distinct from the unmodified Altschuler–Parrilo strongly convex silver prefixes analyzed here).
- **Liu & Ye (`arXiv:2609.26873`, Sept. 2026):** Established near-matching minimax condition-number complexity lower bounds over all predetermined nonnegative schedules in the strongly convex setting.
- **Related composition, proximal, and smooth-convex ($\mu = 0$) precursors:** Grimmer, Shu & Wang (`arXiv:2410.16249v2`, smooth-convex composition), Kornowski & Shamir (COLT 2024), Bok & Altschuler (proximal gradient), Taylor & Drori (first-order methods with different structure), Jeong & Hong (`arXiv:2611.30100v1`), Chikhi (`arXiv:2609.13765v2`), and the smooth-convex exact intermediate-iterate analysis (`silver_all_k`). All novelty claims here are tied specifically to unmodified prefixes of the strongly convex silver schedule $h^{(\infty)}$ and the three stated objective-gap families.
