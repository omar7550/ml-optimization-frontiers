# Exact Worst-Case Complexity of the Relatively Inexact Proximal Point Algorithm and Proof of the Barré–Taylor–Bach (2023) Conjecture

## Abstract & Main Results

We completely resolve the open conjecture of Mathieu Barré, Adrien B. Taylor, and Francis Bach in Section 3.5.1 (SDP (3.11) / `\eqref{eq:sdp-ppa}` and Figure 1) of *"Principled analyses and design of first-order methods with inexact proximal operators"*, *Mathematical Programming* 201(1–2):185–230, 2023 (online December 17, 2022; `DOI: 10.1007/s10107-022-01903-7`, `arXiv:2006.06041v3`).

Let $(\mathcal{H}, \langle \cdot, \cdot \rangle)$ be a real Hilbert space with induced norm $\|\cdot\|$, let $h \in \mathcal{F}_{0, \infty}(\mathcal{H})$ be a proper, closed, convex function attaining its minimum $h_* := h(w_*)$ at some $w_* \in \arg\min_{w \in \mathcal{H}} h(w)$, and let $w_0 \in \mathcal{H}$ satisfy $\|w_0 - w_*\| \le R$ ($R \ge 0$). Fix a step size $\lambda > 0$, a relative inaccuracy parameter $\sigma \in [0, 1]$, and an integer horizon $N \ge 1$. Consider the **relatively inexact proximal point algorithm** generating iterates $w_1, \dots, w_N \in \mathcal{H}$ via
$$w_k = w_{k-1} - \lambda (v_k + e_k), \qquad v_k \in \partial h(w_k), \qquad \|e_k\|^2 \le \frac{\sigma^2}{\lambda^2} \|w_k - w_{k-1}\|^2 \qquad (k = 1, \dots, N). \tag{1}$$
*(Remark on notation: in the inline text immediately preceding `\eqref{eq:sdp-ppa}` in `arXiv:2006.06041v3`, the denominator $\lambda^2$ is printed once as $\lambda$, whereas `\eqref{eq:sdp-ppa}` itself, Theorem 5.1 / `\eqref{eq:sdp-ppa-str}`, Figure 1 for $\lambda \in \{1, 10\}$, and the authors' accompanying code `A_RelativelyInexactProximalPointAlgorithm.m` all enforce $\|e_k\|^2 \le (\sigma/\lambda)^2 \|w_k - w_{k-1}\|^2$, which is the unique scaling-invariant form (1).)*

Based on numerical SDP evaluations for $1 \le N \le 50$, Barré, Taylor, and Bach (2023, Section 3.5.1) conjectured that for all $N \ge 1$, $\sigma \in [0, 1]$, $\lambda > 0$, and $R \ge 0$,
$$h(w_N) - h(w_*) \le \frac{R^2 (1 + \sigma)}{4 \lambda N^{\sqrt{1 - \sigma^2}}}, \tag{2}$$
noting that they lacked an analytical dual proof.

We prove **four theorems** that settle not only the conjecture (2) in full generality, but also the **exact** worst-case value of the full Performance Estimation Problem (PEP) SDP `\eqref{eq:sdp-ppa}` for every $(N, \sigma)$, its **exact** matching primal witnesses, its **exact** asymptotic constant, and a **sharp dimension separation** between $\dim \mathcal{H} = 1$ and $\dim \mathcal{H} \ge 2$:

1. **Theorem 1 (Exact Closed-Form PEP Value and Matching Separable Primal Witness for All $N \ge 1$ and $\sigma \in [0, 1]$):**
   For $\sigma \in (0, 1)$, set $q := \sqrt{1 - \sigma^2} \in (0, 1)$, define the switching index
   $$k_* := \left\lceil \frac{\sigma}{1 + \sigma} N - \frac{1}{2} \right\rceil \in \left\{0, 1, \dots, \left\lfloor \frac{N}{2} \right\rfloor\right\}, \qquad m := N - k_* \ge 1,$$
   and define the closed-form product
   $$B_0 := 1, \qquad B_{k_*} := q^2 \prod_{k=2}^{k_*} \left(\frac{q + \sqrt{q^2 + 4 k(k - 1)}}{2 k}\right)^2 \quad (k_* \ge 1), \qquad R_m := \sqrt{m^2 + \frac{2 k_* m}{1 - \sigma}}.$$
   Then for every $h \in \mathcal{F}_{0,\infty}(\mathcal{H})$ and every sequence satisfying (1),
   $$h(w_N) - h(w_*) \le \tau_N^*(\sigma) \frac{R^2}{\lambda}, \qquad \tau_N^*(\sigma) := \frac{(1 + \sigma) m}{B_{k_*} (m + R_m)^2}. \tag{3}$$
   The dual proof requires **only** consecutive subgradient inequalities, optimality subgradient inequalities, and the error bounds (1), decomposing into an explicit **sum of one square** per step in Phase 1 ($1 \le k \le k_*$) and **sum of two squares** per step in Phase 2 ($k_* + 1 \le k \le N$). Moreover, on any real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge k_* + 1$ (and for every $R \ge 0, \lambda > 0$), equality in (3) is **attained** by the explicit separable convex function $h(w) = \sum_{r=0}^{k_*} c_r \max(w^{(r)}, 0)$ with strictly positive weights $c_r > 0$.
   - At the boundary $\sigma = 0$ ($q = 1, k_* = 0$), $\tau_N^*(0) = \frac{1}{4 N}$, attained in $\dim \mathcal{H} \ge 1$ (recovering Taylor–Hendrickx–Glineur, SIOPT 2017, Theorem 4.1).
   - At the critical boundary $\sigma = 1$ ($q = 0$), $h(w_N) - h(w_*) \le \frac{R^2}{2 \lambda}$ for all $N \ge 1$. For $N = 1$ this bound is attained in $\dim \mathcal{H} \ge 1$; for every $N \ge 2$ and $R > 0$, $\frac{R^2}{2\lambda}$ is the **exact supremum** on every Hilbert space with $\dim \mathcal{H} \ge 2$, is **strictly unattained** by any finite function in any Hilbert space, and is approached arbitrarily closely by an explicit 2D separable family.

2. **Theorem 2 (Complete Proof of the Barré–Taylor–Bach Conjecture):**
   For every integer $N \ge 1$, every $\sigma \in [0, 1]$, every $\lambda > 0$, and every $R \ge 0$,
   $$\tau_N^*(\sigma) \le \frac{1 + \sigma}{4 N^{\sqrt{1 - \sigma^2}}},$$
   confirming conjecture (2) universally. Equality holds if and only if $N = 1$, $\sigma = 0$, or $\sigma = 1$ (in the supremum sense for $N \ge 2, \sigma = 1$); for every $N \ge 2$ and $\sigma \in (0, 1)$, the inequality is **strict**: $\tau_N^*(\sigma) < \frac{1 + \sigma}{4 N^{\sqrt{1 - \sigma^2}}}$.

3. **Theorem 3 (Exact Asymptotic Law and Sharpness of the Exponent $\sqrt{1 - \sigma^2}$):**
   For every $\sigma \in (0, 1)$ with $q = \sqrt{1 - \sigma^2}$, the infinite product
   $$c_0(\sigma) := \prod_{j=2}^{\infty} \frac{\left(\dfrac{q + \sqrt{q^2 + 4 j(j - 1)}}{2 j}\right)^2}{\left(1 - \dfrac{1}{j}\right)^{1 - q}} \in \left(1, \, e^{q/4}\right]$$
   converges absolutely (its factors satisfy $1 < \text{factor}_j \le \exp(q / j^3)$), and
   $$\lim_{N \to \infty} N^{\sqrt{1 - \sigma^2}} \, \tau_N^*(\sigma) = C_*(\sigma) := \frac{\sigma^{1 - q}(1 + \sigma)^q}{2 \, c_0(\sigma)(1 + q)} < \frac{1 + \sigma}{4}.$$
   In particular, the sharp exponent $\sqrt{1 - \sigma^2}$ conjectured by Barré, Taylor, and Bach is **exact and unimprovable**, while the conjectured prefactor $(1 + \sigma)/4$ is strictly conservative for every $\sigma \in (0, 1)$ by the exact asymptotic ratio $C_*(\sigma) / \frac{1+\sigma}{4} = \frac{2}{c_0(\sigma)(1+q)} \left(\frac{\sigma}{1+\sigma}\right)^{1 - q} < 1$ (numerically $\in (0.896, 1)$ across $\sigma \in (0, 1)$, as checked to 40-digit interval precision).

4. **Theorem 4 (Sharp Dimension Separation and Phase Transition at $\sigma = \frac{1}{2N - 1}$):**
   - When $\dim \mathcal{H} = 1$, for **every** $N \ge 1$ and **every** $\sigma \in [0, 1]$ (including $\sigma = 1$), the exact worst-case performance is strictly $O(1/N)$:
     $$\sup_{\substack{h \in \mathcal{F}_{0,\infty}(\mathbb{R}), \\ |w_0 - w_*| \le R}} \big(h(w_N) - h(w_*)\big) = \frac{R^2 (1 + \sigma)}{4 \lambda N},$$
     attained on $h(w) = \frac{R(1+\sigma)}{2\lambda N}|w|$.
   - In higher dimensions ($\dim \mathcal{H} \ge k_* + 1$), there is a **sharp phase transition** at $\sigma = \frac{1}{2 N - 1}$:
     - For $0 \le \sigma \le \frac{1}{2N - 1}$, $k_* = 0$ and the exact worst-case value equals the 1D rate $\frac{R^2(1+\sigma)}{4\lambda N}$, attained in $\mathbb{R}^1$.
     - For $\frac{1}{2N - 1} < \sigma < 1$, $k_* \ge 1$ and $\tau_N^*(\sigma) > \frac{1+\sigma}{4 N}$ strictly, so multi-dimensional geometry is strictly necessary for worst-case performance (with exact attainment in $\mathbb{R}^2$ whenever $k_* = 1$, i.e., $\frac{1}{2N - 1} < \sigma \le \frac{3}{2N - 3}$, and in $\mathbb{R}^{k_* + 1}$ in general).

All symbolic algebraic identities, exact rational dual/primal finite-$N$ certificates, outward-rounded 50-digit interval finite-precision consistency checks against all 56 interior (84 total) entries of the $\lambda = 1$ panel of Figure 1 of Barré–Taylor–Bach (2023), and boundary verifications are checked without floating-point arithmetic in [`verify.py`](verify.py).

---

## 1. Normalization and Exact One-Step Sum-of-Squares Reduction

By translating $w \mapsto w - w_*$ and rescaling $h(w) \mapsto \lambda (h(w + w_*) - h(w_*))$ (which sends $v_k \mapsto \lambda v_k$, $e_k \mapsto \lambda e_k$, leaves $w_k - w_{k-1} = -\lambda(v_k + e_k)$ invariant, and replaces the relative error condition by $\|e_k\|^2 \le \sigma^2 \|w_k - w_{k-1}\|^2$), we assume without loss of generality throughout Sections 1–4 that
$$\lambda = 1, \qquad w_* = 0, \qquad h_* = h(0) = 0, \qquad \|w_0\| \le R.$$
Restoring $\lambda > 0$ divides every objective bound by $\lambda$. When $R = 0$, $w_0 = 0$; at $k = 1$, $0 \le h(w_1) \le \langle v_1, w_1 \rangle = -\langle v_1, d_1 \rangle$ while $\|d_1 - v_1\|^2 \le \sigma^2 \|d_1\|^2$ implies $2\langle v_1, d_1 \rangle \ge (1 - \sigma^2)\|d_1\|^2 + \|v_1\|^2 \ge 0$, forcing $h(w_1) = 0$; inductively $h(w_k) \le h(w_{k-1}) - \langle v_k, d_k \rangle \le h(w_{k-1})$, so $h(w_N) = 0$ for all $N \ge 1$ and $\sigma \in [0, 1]$, matching every bound trivially. If $\mathcal{H} = \{0\}$, then $w_0 = w_* = 0$ and $h(w_N) - h(w_*) = 0$ identically. Henceforth assume $R > 0$.

For each step $k = 1, \dots, N$, write
$$d_k := w_{k-1} - w_k = v_k + e_k, \qquad h_k := h(w_k) \ge 0,$$
so that $w_{k-1} = w_k + d_k$, $v_k = d_k - e_k$, and $\|e_k\|^2 \le \sigma^2 \|d_k\|^2$.

**Lemma 1.1 (Exact One-Step Lyapunov Identity).** *Let $k \in \{1, \dots, N\}$, and let scalars $A_{k-1} \ge 0$, $A_k \ge A_{k-1}$, $B_{k-1} > 0$, $B_k \in [0, B_{k-1}]$, and $t_k > 0$ be given. Define*
$$a := \frac{A_{k-1}}{B_{k-1}} \ge 0, \qquad b := \frac{A_k - A_{k-1}}{B_{k-1}} \ge 0, \qquad \rho := \frac{B_k}{B_{k-1}} \in [0, 1].$$
*Then for every $w_k, d_k, e_k \in \mathcal{H}$ with $w_{k-1} = w_k + d_k$ and $v_k = d_k - e_k$, the exact identity*
$$\begin{aligned}
&\left(A_{k-1} h_{k-1} + \frac{B_{k-1}}{2}\|w_{k-1}\|^2\right) - \left(A_k h_k + \frac{B_k}{2}\|w_k\|^2\right) \\
&= A_{k-1}\big(h_{k-1} - h_k - \langle v_k, d_k\rangle\big) + (A_k - A_{k-1})\big(\langle v_k, w_k\rangle - h_k\big) + \frac{B_{k-1}}{2 t_k}\big(\sigma^2 \|d_k\|^2 - \|e_k\|^2\big) + \frac{B_{k-1}}{2} \mathcal{Q}_k(w_k, d_k, e_k)
\end{aligned} \tag{4}$$
*holds identically, where the quadratic form $\mathcal{Q}_k$ has $3 \times 3$ Gram matrix*
$$Q_k := \begin{pmatrix} 1 - \rho & 1 - b & b \\ 1 - b & 1 + 2a - \sigma^2 / t_k & -a \\ b & -a & 1 / t_k \end{pmatrix}, \qquad \mathcal{Q}_k(w, d, e) := \begin{bmatrix} w \\ d \\ e \end{bmatrix}^\top (Q_k \otimes I_{\mathcal{H}}) \begin{bmatrix} w \\ d \\ e \end{bmatrix}.$$
*In particular, whenever $Q_k \succeq 0$ (and $A_{k-1} = 0$ at $k = 1$ so $h_0$ does not appear), convexity of $h$ ($h_{k-1} - h_k \ge \langle v_k, d_k\rangle$ and $h_k \le \langle v_k, w_k\rangle$) and the error condition ($\|e_k\|^2 \le \sigma^2 \|d_k\|^2$) yield the Lyapunov descent*
$$A_k h_k + \frac{B_k}{2} \|w_k\|^2 \le A_{k-1} h_{k-1} + \frac{B_{k-1}}{2} \|w_{k-1}\|^2. \tag{5}$$

*Proof.* Substituting $w_{k-1} = w_k + d_k$ and $v_k = d_k - e_k$ into the right-hand side of (4) cancels $h_{k-1}$ and $h_k$ identically ($A_{k-1} h_{k-1} - (A_{k-1} + (A_k - A_{k-1})) h_k = A_{k-1} h_{k-1} - A_k h_k$). Dividing the remaining quadratic terms by $B_{k-1}/2$ leaves:
$$-2 a \langle d_k - e_k, d_k \rangle + 2 b \langle d_k - e_k, w_k \rangle + \frac{\sigma^2}{t_k}\|d_k\|^2 - \frac{1}{t_k}\|e_k\|^2 + \mathcal{Q}_k(w_k, d_k, e_k)$$
$$= (1 - \rho)\|w_k\|^2 + 2\langle w_k, d_k \rangle + \|d_k\|^2 = \|w_k + d_k\|^2 - \rho\|w_k\|^2 = \|w_{k-1}\|^2 - \frac{B_k}{B_{k-1}}\|w_k\|^2.$$
Multiplying by $B_{k-1}/2$ establishes (4). Since $A_{k-1} \ge 0$, $A_k - A_{k-1} \ge 0$, $B_{k-1}/(2 t_k) > 0$, each of the first three terms on the right-hand side of (4) is nonnegative, so $Q_k \succeq 0$ implies (5). $\square$

For any $t_k > 0$, completing the square in $e_k$ yields the exact Schur-complement factorization
$$\mathcal{Q}_k(w, d, e) = \frac{1}{t_k}\big\|e + t_k(b w - a d)\big\|^2 + \begin{bmatrix} w \\ d \end{bmatrix}^\top (M_k \otimes I_{\mathcal{H}}) \begin{bmatrix} w \\ d \end{bmatrix}, \tag{6}$$
where the $2 \times 2$ Schur complement is
$$M_k := \begin{pmatrix} 1 - \rho - t_k b^2 & 1 - b + t_k a b \\ 1 - b + t_k a b & 1 + 2a - \sigma^2 / t_k - t_k a^2 \end{pmatrix}. \tag{7}$$

---

## 2. Theorem 1: Exact Closed-Form Worst-Case Value and Matching Primal Witness

### 2.1 Phase 1: Rank-1 Single-Square Certificates ($1 \le k \le k_*$)

Fix $\sigma \in (0, 1)$ and set $q := \sqrt{1 - \sigma^2} \in (0, 1)$ (so $q^2 = 1 - \sigma^2$). For every integer $k \ge 1$, define
$$\Delta_k := \sqrt{1 + \frac{4 k(k - 1)}{q^2}}, \qquad b_k := \frac{1 + \Delta_k}{2 k}, \qquad \rho_k := q^2 b_k^2, \qquad a_{k-1} := \frac{k - 1}{q^2}. \tag{8}$$

**Lemma 2.1 (Exact Phase-1 Identities and Single-Square Certificate).** *For every integer $k \ge 1$ and $\sigma \in (0, 1)$:*
1. *$b_k$ is the unique positive root of $k b_k^2 - b_k - a_{k-1} = 0$, and satisfies $1 \le b_k < \frac{1}{q}$ (with $b_1 = 1$, $\Delta_1 = 1$, $\rho_1 = q^2$).*
2. *$\rho_k = \left(\dfrac{q + \sqrt{q^2 + 4 k(k - 1)}}{2 k}\right)^2 \in (0, 1)$, and the identities*
   $$a_{k-1} + b_k = k b_k^2, \qquad \frac{a_{k-1} + b_k}{\rho_k} = \frac{k}{q^2} = a_k, \qquad 1 - \rho_k = \frac{1 - q^2 b_k}{k} = \frac{2 \sigma^2}{2 k - q^2 + q^2 \Delta_k}, \qquad q^2 b_k (b_k - 1) = (k - 1)(1 - \rho_k) \tag{9}$$
   *hold identically.*
3. *Setting $t_k := \dfrac{1 - \rho_k}{b_k^2} = \dfrac{1}{b_k^2} - q^2 > 0$, the $2 \times 2$ Schur complement $M_k$ in (7) vanishes **identically**: $M_k \equiv \begin{pmatrix} 0 & 0 \\ 0 & 0 \end{pmatrix}$. Hence*
   $$\mathcal{Q}_k(w, d, e) = \frac{1}{t_k}\big\|e + t_k(b_k w - a_{k-1} d)\big\|^2 \ge 0. \tag{10}$$

*Proof.*
(1) The quadratic $P(x) = k x^2 - x - (k-1)/q^2$ has discriminant $\Delta_k^2 = 1 + 4 k(k-1)/q^2 \ge 1$ and unique positive root $b_k = (1 + \Delta_k)/(2 k)$. At $x = 1$, $P(1) = (k-1)(1 - 1/q^2) \le 0$ (zero at $k = 1$), so $b_k \ge 1$; at $x = 1/q$, $P(1/q) = \frac{k}{q^2} - \frac{1}{q} - \frac{k-1}{q^2} = \frac{1 - q}{q^2} > 0$, so $b_k < 1/q$ strictly.

(2) Since $b_k \in [1, 1/q)$, $\rho_k = q^2 b_k^2 \in [q^2, 1) \subset (0, 1)$, and $q b_k = \frac{q + \sqrt{q^2 + 4 k(k-1)}}{2k}$. From $k b_k^2 = b_k + a_{k-1}$, we get $(a_{k-1} + b_k)/\rho_k = (k b_k^2)/(q^2 b_k^2) = k/q^2 = a_k$. Multiplying $k b_k^2 - b_k = (k-1)/q^2$ by $q^2$ yields $k \rho_k - q^2 b_k = k - 1$, whence $k(1 - \rho_k) = 1 - q^2 b_k$ and $q^2 b_k(b_k - 1) = \rho_k - q^2 b_k = (k - 1) - (k - 1)\rho_k = (k - 1)(1 - \rho_k)$. For the rationalized form of $1 - \rho_k$:
$$1 - \rho_k = \frac{2k - q^2(1 + \Delta_k)}{2 k^2} = \frac{(2k - q^2)^2 - q^4 \Delta_k^2}{2 k^2 (2k - q^2 + q^2 \Delta_k)} = \frac{4 k^2 - 4 k q^2 + q^4 - q^4 - 4 k(k-1) q^2}{2 k^2 (2k - q^2 + q^2 \Delta_k)} = \frac{2 \sigma^2}{2 k - q^2 + q^2 \Delta_k}.$$

(3) With $t_k = (1 - \rho_k)/b_k^2 > 0$:
- $(M_k)_{11} = 1 - \rho_k - t_k b_k^2 = 0$.
- $(M_k)_{12} = 1 - b_k + t_k a_{k-1} b_k = 1 - b_k + \frac{(1 - \rho_k)(k - 1)}{q^2 b_k} = 1 - b_k + (b_k - 1) = 0$ by the last identity in (9).
- $(M_k)_{22} = 1 + 2 a_{k-1} - \frac{\sigma^2}{t_k} - t_k a_{k-1}^2$. Note that $t_k a_{k-1} = 1 - 1/b_k$ (from $(M_k)_{12} = 0$), so $t_k a_{k-1}^2 = (1 - 1/b_k) a_{k-1} = \frac{(b_k - 1)(k-1)}{q^2 b_k}$. Also $\frac{\sigma^2}{t_k} = \frac{(1 - q^2) b_k^2}{1 - \rho_k}$. Using $k b_k^2 - b_k = a_{k-1}$ and $1 - \rho_k = 1 - q^2 b_k^2$:
  $$(1 - \rho_k)(M_k)_{22} = (1 - q^2 b_k^2)\left(1 + \frac{2(k-1)}{q^2} - \frac{(b_k - 1)(k - 1)}{q^2 b_k}\right) - (1 - q^2) b_k^2.$$
  Substitute $(k - 1)(1 - q^2 b_k^2) = q^2 b_k (b_k - 1)$:
  $$(1 - \rho_k)(M_k)_{22} = (1 - q^2 b_k^2) + 2 b_k(b_k - 1) - (b_k - 1)^2 - (1 - q^2) b_k^2 = 1 - q^2 b_k^2 + 2 b_k^2 - 2 b_k - b_k^2 + 2 b_k - 1 - b_k^2 + q^2 b_k^2 = 0.$$
Thus $M_k \equiv 0$, and (6) reduces to (10). $\square$

Defining $B_0 := 1$, $B_k := \prod_{j=1}^k \rho_j$, and $A_k := B_k a_k = B_k \frac{k}{q^2}$ for $k = 0, 1, \dots, k_*$, Lemma 2.1(2) ensures $A_k = B_{k-1}(a_{k-1} + b_k)$, so chaining Lemma 1.1 across $k = 1, \dots, k_*$ gives
$$A_{k_*} h_{k_*} + \frac{B_{k_*}}{2}\|w_{k_*}\|^2 \le \frac{1}{2}\|w_0\|^2 \le \frac{R^2}{2}, \qquad \frac{A_{k_*}}{B_{k_*}} = \frac{k_*}{q^2}. \tag{11}$$
(When $k_* = 0$, (11) holds trivially with $A_0 = 0, B_0 = 1$.)

---

### 2.2 Phase 2: Closed-Form Two-Square Certificates ($k_* + 1 \le k \le N$)

Let $\sigma \in [0, 1)$, $k_* \in \{0, 1, \dots, N - 1\}$, $m := N - k_* \ge 1$, and $u_0 := k_* / (1 - \sigma^2)$ (with $k_* = 0, u_0 = 0$ when $\sigma = 0$). Define
$$R_m := \sqrt{m^2 + \frac{2 k_* m}{1 - \sigma}}, \qquad R_0 := m + R_m, \qquad R_j := R_0 - j = R_m + (m - j) \quad (j = 0, 1, \dots, m). \tag{12}$$
Note $R_m \ge m \ge 1$ and $R_0(R_0 - 2m) = R_m^2 - m^2 = \frac{2 k_* m}{1 - \sigma} = 2(1 + \sigma) m u_0$. For $j = 0, 1, \dots, m$, set $p := m - j \in \{0, 1, \dots, m\}$ and define
$$B_{k_* + j} := B_{k_*} \frac{R_0^2 \, p}{m \, R_j^2}, \qquad A_{k_* + j} := B_{k_*} \frac{R_0^2 (R_j - 2 p)}{2(1 + \sigma) m \, R_j}. \tag{13}$$
At $j = 0$ ($p = m$), (13) matches the Phase-1 terminal state identically: $B_{k_* + 0} = B_{k_*}$ and $A_{k_* + 0} = B_{k_*} \frac{R_0(R_0 - 2 m)}{2(1+\sigma) m} = B_{k_*} u_0 = A_{k_*}$. At $j = m$ ($p = 0$),
$$B_N = 0, \qquad A_N^* := A_{k_* + m} = B_{k_*} \frac{R_0^2}{2(1 + \sigma) m} = B_{k_*} \frac{(m + R_m)^2}{2(1 + \sigma) m}. \tag{14}$$

**Lemma 2.2 (Exact Phase-2 Two-Square Certificate and Switching Threshold).** *For every $j \in \{1, \dots, m\}$, let $p := m - j \in \{0, \dots, m - 1\}$, and denote the step ratios of (13) by $\tilde{a}_{j-1} := A_{k_*+j-1}/B_{k_*+j-1}$, $\tilde{b}_j := (A_{k_*+j} - A_{k_*+j-1})/B_{k_*+j-1}$, and $\tilde{\rho}_j := B_{k_*+j}/B_{k_*+j-1}$. Then:*
1. *Exact closed-form ratios:*
   $$\tilde{a}_{j-1} = \frac{R_{j-1}(R_m - p - 1)}{2(1 + \sigma)(p + 1)} \ge 0, \qquad \tilde{b}_j = \frac{R_m R_{j-1}}{(1 + \sigma)(p + 1) R_j} > 0, \qquad 1 - \tilde{\rho}_j = \frac{R_m^2 - p(p + 1)}{(p + 1) R_j^2} > 0. \tag{15}$$
2. *When $\sigma \in (0, 1)$, setting $\tilde{t}_j := \dfrac{2 \sigma (1 + \sigma)(p + 1)}{R_{j-1}^2} > 0$, the quadratic form $\mathcal{Q}_{k_* + j}$ of Lemma 1.1 admits the exact two-square decomposition*
   $$\mathcal{Q}_{k_* + j}(w, d, e) = \frac{1}{\tilde{t}_j}\big\|e + \tilde{t}_j(\tilde{b}_j w - \tilde{a}_{j-1} d)\big\|^2 + M_{11}^{(j)}\big\|w - R_j d\big\|^2, \qquad M_{11}^{(j)} := \frac{\dfrac{1 - \sigma}{1 + \sigma} R_m^2 - p(p + 1)}{(p + 1) R_j^2}. \tag{16}$$
   *(When $\sigma = 0, k_* = 0, e = 0$, the same formula holds with the first square omitted and $M_{11}^{(j)} = \frac{N^2 - p(p+1)}{(p+1)(N+p)^2} > 0$.)*
3. *$M_{11}^{(j)} \ge 0$ holds for all $j = 1, \dots, m$ if and only if $M_{11}^{(1)} \ge 0$, which is algebraically equivalent to*
   $$k_* \ge \frac{\sigma}{1 + \sigma} N - \frac{1}{2}. \tag{17}$$

*Proof.*
(1) Note $R_{j-1} = R_j + 1 = R_m + p + 1$, so $R_{j-1} - 2(p + 1) = R_m - p - 1 \ge R_m - m \ge 0$ (since $p \le m - 1$), immediately giving $\tilde{a}_{j-1} \ge 0$. For $\tilde{b}_j$:
$$\tilde{b}_j = \frac{R_j - 2 p}{2(1 + \sigma)(p + 1) R_j} R_{j-1}^2 - \frac{R_{j-1}(R_{j-1} - 2(p + 1))}{2(1 + \sigma)(p + 1)} = \frac{R_{j-1}\big[(R_j - 2 p)(R_j + 1) - R_j(R_j - 2 p - 1)\big]}{2(1 + \sigma)(p + 1) R_j}.$$
The bracket simplifies to $(R_j^2 + (1 - 2p)R_j - 2p) - (R_j^2 - (2p + 1)R_j) = 2(R_j - p) = 2 R_m$, proving $\tilde{b}_j = \frac{R_m R_{j-1}}{(1+\sigma)(p+1) R_j} > 0$. For $1 - \tilde{\rho}_j$:
$$1 - \tilde{\rho}_j = 1 - \frac{p (R_j + 1)^2}{(p + 1) R_j^2} = \frac{R_j^2 - p(2 R_j + 1)}{(p + 1) R_j^2} = \frac{(R_m + p)^2 - 2 p(R_m + p) - p}{(p + 1) R_j^2} = \frac{R_m^2 - p(p + 1)}{(p + 1) R_j^2} > 0,$$
since $R_m^2 \ge m^2 > m(m - 1) \ge p(p + 1)$.

(2) First verify that $v := [R_j, 1, -\sigma]^\top$ lies in the nullspace of $Q_{k_* + j}$:
- Row 3: $\tilde{b}_j R_j - \tilde{a}_{j-1} - \frac{\sigma}{\tilde{t}_j} = \frac{R_{j-1}\big(2 R_m - (R_m - p - 1)\big)}{2(1+\sigma)(p+1)} - \frac{R_{j-1}^2}{2(1+\sigma)(p+1)} = \frac{R_{j-1}(R_m + p + 1) - R_{j-1}^2}{2(1+\sigma)(p+1)} = 0$.
- Row 1: $(1 - \tilde{\rho}_j) R_j + (1 - \tilde{b}_j) - \sigma \tilde{b}_j = \frac{R_m^2 - p(p+1)}{(p+1) R_j} + 1 - \frac{R_m(R_m + p + 1)}{(p+1) R_j} = \frac{R_m^2 - p^2 - p + (p+1)(R_m + p) - R_m^2 - (p+1)R_m}{(p+1)R_j} = 0$.
- Row 2: $(1 - \tilde{b}_j) R_j + (1 + 2\tilde{a}_{j-1} - \sigma^2/\tilde{t}_j) + \sigma \tilde{a}_{j-1}$. Using Row 3 ($\sigma/\tilde{t}_j = \tilde{b}_j R_j - \tilde{a}_{j-1}$), this equals
  $$\big(1 - (1+\sigma)\tilde{b}_j\big) R_j + 1 + 2(1+\sigma)\tilde{a}_{j-1} = R_j - \frac{R_m R_{j-1}}{p + 1} + 1 + \frac{R_{j-1}(R_m - p - 1)}{p + 1} = R_{j-1} - R_{j-1} = 0.$$
Since $Q_{k_* + j} [R_j, 1, -\sigma]^\top = 0$ and the Schur complement $M^{(j)}$ eliminates the third coordinate, $M^{(j)} [R_j, 1]^\top = 0$. Any symmetric $2 \times 2$ matrix with nullvector $[R_j, 1]^\top$ equals $M_{11}^{(j)} [1, -R_j]^\top [1, -R_j]$, giving (16) directly from (6), with
$$M_{11}^{(j)} = 1 - \tilde{\rho}_j - \tilde{t}_j \tilde{b}_j^2 = \frac{R_m^2 - p(p + 1)}{(p + 1) R_j^2} - \frac{2 \sigma (1 + \sigma)(p + 1)}{R_{j-1}^2} \cdot \frac{R_m^2 R_{j-1}^2}{(1 + \sigma)^2 (p + 1)^2 R_j^2} = \frac{\left(1 - \frac{2\sigma}{1+\sigma}\right) R_m^2 - p(p + 1)}{(p + 1) R_j^2} = \frac{\frac{1-\sigma}{1+\sigma} R_m^2 - p(p + 1)}{(p + 1) R_j^2}.$$
At $\sigma = 0$, $e_k = 0$ directly eliminates the third row and column, leaving the exact single square $M_{11}^{(j)}\|w - R_j d\|^2$.

(3) Since $p = m - j \in \{0, \dots, m - 1\}$, $p(p + 1)$ is maximized at $j = 1$ ($p = m - 1$), where $p(p + 1) = m(m - 1)$. Substituting $R_m^2 = m^2 + \frac{2 k_* m}{1 - \sigma}$ yields
$$\frac{1 - \sigma}{1 + \sigma} R_m^2 - m(m - 1) = \frac{m}{1 + \sigma}\Big((1 - \sigma) m + 2 k_* - (1 + \sigma)(m - 1)\Big) = \frac{m}{1 + \sigma}\Big(2 k_* - 2\sigma(N - k_*) + 1 + \sigma\Big) = \frac{m}{1 + \sigma}\Big(2(1 + \sigma) k_* - 2\sigma N + 1 + \sigma\Big),$$
which is nonnegative if and only if $k_* \ge \frac{\sigma}{1+\sigma} N - \frac{1}{2}$. $\square$

Choosing $k_* := \left\lceil \frac{\sigma}{1+\sigma} N - \frac{1}{2} \right\rceil$ guarantees (17). Also, since $\frac{\sigma}{1+\sigma} < \frac{1}{2}$ for $\sigma \in [0, 1)$, we have $\frac{\sigma}{1+\sigma} N - \frac{1}{2} < \frac{N - 1}{2}$, so $k_* \le \lfloor N/2 \rfloor \le N - 1$ and $m = N - k_* \ge 1$. Chaining (11) with Lemma 2.2 over $j = 1, \dots, m$ yields $A_N^* h_N \le R^2/2$, proving the upper bound (3):
$$h(w_N) - h(w_*) \le \frac{R^2}{2 A_N^*} = \tau_N^*(\sigma) R^2.$$

---

### 2.3 Exact Primal Attainment on $\mathbb{R}^{k_* + 1}$ for All $N \ge 1$ and $\sigma \in [0, 1)$

We now prove that (3) is **exact** on any real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge k_* + 1$ by exhibiting an explicit separable convex function $h(w) = \sum_{r=0}^{k_*} c_r \max(w^{(r)}, 0)$ ($c_r > 0$) and error sequence $\{e_k\}_{k=1}^N$ achieving equality in every step of the dual proof.

Let $\{\hat{e}_0, \hat{e}_1, \dots, \hat{e}_{k_*}\}$ be an orthonormal system in $\mathcal{H}$. Define the Phase-2 slope
$$c_0 := \frac{1 + \sigma}{R_0} = \frac{1 + \sigma}{m + R_m} > 0, \qquad d_{\mathrm{II}} := \frac{c_0}{1 + \sigma} = \frac{1}{R_0} > 0.$$
We construct unscaled iterates $\{\tilde{w}_k\}_{k=0}^N$, subgradients $\{\tilde{v}_k\}_{k=1}^N$, and errors $\{\tilde{e}_k\}_{k=1}^N$ starting from $\tilde{w}_{k_*} := \hat{e}_0$ (which we rescale by $R / \|\tilde{w}_0\|$ at the end):

- **Phase 2 ($k = k_* + 1, \dots, N$):** Set
  $$\tilde{v}_k := c_0 \hat{e}_0, \qquad \tilde{d}_k := d_{\mathrm{II}} \hat{e}_0, \qquad \tilde{e}_k := -\sigma d_{\mathrm{II}} \hat{e}_0, \qquad \tilde{w}_k := \big(1 - (k - k_*) d_{\mathrm{II}}\big)\hat{e}_0 = \frac{R_{k - k_*}}{R_0} \hat{e}_0.$$
  Clearly $\tilde{w}_{k-1} - \tilde{w}_k = \tilde{d}_k = \tilde{v}_k + \tilde{e}_k$, $\|\tilde{e}_k\| = \sigma \|\tilde{d}_k\|$, and $\tilde{w}_k^{(0)} = R_{k - k_*} / R_0 \ge R_m / R_0 > 0$. At every Phase-2 step $j = k - k_*$, $\tilde{w}_k = R_j \tilde{d}_k$ and $\tilde{e}_k = -\sigma \tilde{d}_k$, which is the exact nullvector $[R_j, 1, -\sigma]^\top$ of $Q_{k_* + j}$ from Lemma 2.2(2).

- **Phase 1 ($k = k_*, k_* - 1, \dots, 1$, when $k_* \ge 1$):** For $k = k_*$ down to $1$, let $r := k_* + 1 - k \in \{1, \dots, k_*\}$ and define recursively:
  $$D_k := 2 b_k - 1 - \rho_k = \sigma^2 b_k^2 - (b_k - 1)^2, \qquad \tilde{h}_k := \langle \tilde{v}_{k+1}, \tilde{w}_k \rangle \quad (\text{where } \tilde{v}_{k_* + 1} = c_0 \hat{e}_0),$$
  $$V_k := \frac{q^2 (1 - \rho_k)^2 \|\tilde{w}_k\|^2 + 2(1 - \rho_k)(1 - q^2 b_k) \tilde{h}_k}{D_k}, \qquad c_r := \sqrt{V_k - \|\tilde{v}_{k+1}\|^2}, \tag{18}$$
  $$\tilde{v}_k := \tilde{v}_{k+1} + c_r \hat{e}_r = c_0 \hat{e}_0 + \sum_{s=1}^r c_s \hat{e}_s, \qquad \tilde{w}_{k-1} := \rho_k \tilde{w}_k + b_k \tilde{v}_k, \qquad \tilde{d}_k := \tilde{w}_{k-1} - \tilde{w}_k, \qquad \tilde{e}_k := \tilde{d}_k - \tilde{v}_k. \tag{19}$$

**Lemma 2.3 (Well-Posedness, Exact Error Saturation, and Zero Duality Gap of the Separable Witness).** *Let $\sigma \in (0, 1)$, $N \ge 1$, and $k_* = \left\lceil \frac{\sigma}{1+\sigma} N - \frac{1}{2} \right\rceil \ge 1$. Then:*
1. *$D_k > 0$ for all $k \ge 1$, and $V_k > \|\tilde{v}_{k+1}\|^2$ strictly for every $k = k_*, k_* - 1, \dots, 1$. Consequently, every weight $c_r > 0$ ($r = 0, 1, \dots, k_*$) is real and strictly positive.*
2. *Every Phase-1 step satisfies $\|\tilde{e}_k\|^2 = \sigma^2 \|\tilde{d}_k\|^2$ and $\mathcal{Q}_k(\tilde{w}_k, \tilde{d}_k, \tilde{e}_k) = 0$ identically.*
3. *For every $k = 0, 1, \dots, N$, the coordinates of $\tilde{w}_k$ satisfy $\tilde{w}_k^{(s)} > 0$ for $0 \le s \le \max(0, k_* - k)$ and $\tilde{w}_k^{(s)} = 0$ for $s > \max(0, k_* - k)$. Hence, defining the proper closed convex function*
   $$\tilde{h}(w) := \sum_{s=0}^{k_*} c_s \max\!\big(w^{(s)}, \, 0\big), \qquad \tilde{h}(0) = 0 = \min_{w \in \mathcal{H}} \tilde{h}(w),$$
   *we have $\tilde{v}_k \in \partial \tilde{h}(\tilde{w}_k)$ and $\tilde{h}(\tilde{w}_k) = \langle \tilde{v}_k, \tilde{w}_k \rangle$ for every $k = 1, \dots, N$ (as well as $\tilde{h}(\tilde{w}_k) = \langle \tilde{v}_{k+1}, \tilde{w}_k \rangle$ for every $k = 1, \dots, N - 1$), with $\tilde{h}(\tilde{w}_N) / \|\tilde{w}_0\|^2 = \tau_N^*(\sigma)$.*

*Proof.*
(1) Since $b_k \in [1, 1/q)$, we have $0 \le (b_k - 1)/b_k = 1 - 1/b_k < 1 - q < \sigma$ (as $q^2 + \sigma^2 = 1 \implies 1 - q = \sigma^2/(1+q) < \sigma$), so $D_k = \sigma^2 b_k^2 - (b_k - 1)^2 > 0$.

*Base case $k = k_*$:* Here $\|\tilde{w}_{k_*}\|^2 = 1$, $\tilde{h}_{k_*} = c_0$, and $\|\tilde{v}_{k_*+1}\|^2 = c_0^2$, so
$$D_{k_*}\big(V_{k_*} - c_0^2\big) = q^2 (1 - \rho_{k_*})^2 + 2(1 - \rho_{k_*})(1 - q^2 b_{k_*}) c_0 - D_{k_*} c_0^2.$$
This concave quadratic in $c_0$ has quarter-discriminant
$$(1 - \rho_{k_*})^2\Big[(1 - q^2 b_{k_*})^2 + q^2(2 b_{k_*} - 1 - q^2 b_{k_*}^2)\Big] = (1 - \rho_{k_*})^2 (1 - q^2) = \sigma^2 (1 - \rho_{k_*})^2.$$
Since $D_{k_*} = \sigma^2 b_{k_*}^2 - (b_{k_*} - 1)^2 = \big((1+\sigma)b_{k_*} - 1\big)\big(1 - (1-\sigma)b_{k_*}\big)$ and $1 - q^2 b_{k_*} + \sigma = (1+\sigma)\big(1 - (1-\sigma)b_{k_*}\big)$, its unique positive root is
$$c_{0,\max}(k_*) = \frac{(1 - \rho_{k_*})(1 - q^2 b_{k_*} + \sigma)}{D_{k_*}} = \frac{(1 + \sigma)(1 - \rho_{k_*})}{(1 + \sigma) b_{k_*} - 1}.$$
Because $c_0 = (1+\sigma)/R_0 > 0$, we have $V_{k_*} > c_0^2$ if and only if $c_0 < c_{0,\max}(k_*)$, i.e.,
$$R_0 > \frac{(1 + \sigma) b_{k_*} - 1}{1 - \rho_{k_*}} =: \mathrm{rhs}(k_*). \tag{20}$$
We evaluate $\mathrm{rhs}(k)$ explicitly for any $k \ge 1$. Using $1 - \rho_k = (1 - q^2 b_k)/k$ and $2 k b_k = 1 + \Delta_k$ from (8)–(9),
$$\mathrm{rhs}(k) = \frac{k\big((1+\sigma)(1+\Delta_k) - 2k\big)}{2k - q^2(1+\Delta_k)} = \frac{k\big((1+\sigma) - 2k + (1+\sigma)\Delta_k\big)\big(2k - q^2 + q^2\Delta_k\big)}{(2k - q^2)^2 - q^4 \Delta_k^2}.$$
Using $(2k - q^2)^2 - q^4 \Delta_k^2 = 4 k^2 \sigma^2$ and $q^2 \Delta_k^2 = 4k^2 - 4k + q^2$, direct expansion gives
$$\mathrm{rhs}(k) = \frac{2 k - 1 - \sigma}{2 \sigma} + \frac{1 + \sigma}{2 \sigma}\Delta_k = m_0 + \sqrt{m_0^2 + \frac{2 k m_0}{1 - \sigma}}, \qquad m_0 := \frac{2 k - 1 - \sigma}{2 \sigma}, \tag{21}$$
since $(1-\sigma)(m_0^2 + \frac{2 k m_0}{1-\sigma}) = \frac{2k - 1 - \sigma}{4\sigma^2}\big((1-\sigma)(2k - 1 - \sigma) + 4 k \sigma\big) = \frac{(1+\sigma)((2k-1)^2 - \sigma^2)}{4\sigma^2} = \frac{1-\sigma}{4\sigma^2}(1+\sigma)^2 \Delta_k^2$. As $m \mapsto m + \sqrt{m^2 + \frac{2 k_* m}{1 - \sigma}}$ is strictly increasing on $(0, \infty)$, (20) holds if and only if
$$m = N - k_* > m_0 = \frac{2 k_* - 1 - \sigma}{2 \sigma} \iff k_* < \frac{\sigma}{1 + \sigma} N + \frac{1}{2}.$$
Because $k_* = \left\lceil \frac{\sigma}{1+\sigma} N - \frac{1}{2} \right\rceil < \frac{\sigma}{1+\sigma} N + \frac{1}{2}$ strictly, we conclude $V_{k_*} > c_0^2$ strictly.

*Inductive step ($k + 1 \to k$, for $1 \le k \le k_* - 1$):* By construction, $\tilde{v}_{k+1} = \tilde{v}_{k+2} + c_{r-1}\hat{e}_{r-1}$ with $\hat{e}_{r-1} \perp \tilde{w}_{k+1}$, so $\|\tilde{v}_{k+1}\|^2 = V_{k+1}$ and $\langle \tilde{v}_{k+1}, \tilde{w}_{k+1}\rangle = \tilde{h}_{k+1}$. From $\tilde{w}_k = \rho_{k+1}\tilde{w}_{k+1} + b_{k+1}\tilde{v}_{k+1}$ we obtain
$$\tilde{h}_k = \langle \tilde{v}_{k+1}, \tilde{w}_k \rangle = \rho_{k+1}\tilde{h}_{k+1} + b_{k+1} V_{k+1}, \qquad \|\tilde{w}_k\|^2 = \rho_{k+1}^2 \|\tilde{w}_{k+1}\|^2 + 2\rho_{k+1} b_{k+1}\tilde{h}_{k+1} + b_{k+1}^2 V_{k+1}.$$
Eliminating $\|\tilde{w}_{k+1}\|^2$ via (18) at index $k+1$ gives
$$q^2 \|\tilde{w}_{k+1}\|^2 = \frac{D_{k+1}}{(1 - \rho_{k+1})^2} V_{k+1} - \frac{2(1 - q^2 b_{k+1})}{1 - \rho_{k+1}}\tilde{h}_{k+1}.$$
Substituting $\|\tilde{w}_k\|^2$ and $\tilde{h}_k$ into (18) at index $k$, and letting $F_j := D_j / (1 - \rho_j)^2$, yields
$$F_k V_k = \left(\rho_{k+1}^2 F_{k+1} + \rho_{k+1} + 2 \frac{1 - q^2 b_k}{1 - \rho_k} b_{k+1}\right) V_{k+1} + 2\rho_{k+1}\left(\frac{1 - q^2 b_k}{1 - \rho_k} + \frac{q^2 b_{k+1}(1 - b_{k+1})}{1 - \rho_{k+1}}\right)\tilde{h}_{k+1},$$
where we used $q^2 b_{k+1}^2 = \rho_{k+1}$. By (9), $\frac{1 - q^2 b_k}{1 - \rho_k} = k$ and $\frac{q^2 b_{k+1}(1 - b_{k+1})}{1 - \rho_{k+1}} = -k$, so the coefficient of $\tilde{h}_{k+1}$ **vanishes identically**! Moreover, for every $j \ge 1$, using $D_j = (1 - \rho_j) + 2(b_j - 1)$, $(b_j - 1)/(1 - \rho_j) = (j - 1)/(q^2 b_j)$, and $q^2 b_j + 2(j - 1) = q^2 b_j(2 j b_j - 1) = q^2 b_j \Delta_j$ (from $j b_j^2 - b_j = (j-1)/q^2$), we obtain
$$F_j = \frac{1}{1 - \rho_j} + \frac{2(j - 1)}{q^2 b_j(1 - \rho_j)} = \frac{q^2 b_j + 2(j - 1)}{q^2 b_j(1 - \rho_j)} = \frac{\Delta_j}{1 - \rho_j} = \frac{\Delta_j(2 j - q^2 + q^2 \Delta_j)}{2 \sigma^2}. \tag{22}$$
Similarly, the coefficient of $V_{k+1}$ simplifies via $\rho_{k+1} + 2 k b_{k+1} = b_{k+1}(q^2 b_{k+1} + 2 k) = \rho_{k+1}\Delta_{k+1}$ to
$$\rho_{k+1}^2 F_{k+1} + \rho_{k+1}\Delta_{k+1} = \rho_{k+1}\Delta_{k+1}\left(\frac{\rho_{k+1}}{1 - \rho_{k+1}} + 1\right) = \frac{\rho_{k+1}\Delta_{k+1}}{1 - \rho_{k+1}} = \rho_{k+1} F_{k+1} = F_{k+1} - \Delta_{k+1}.$$
Using (22) and $2(k+1) - q^2 - 2\sigma^2 = 2 k + q^2$, we arrive at the exact ratio identity
$$\frac{V_k}{V_{k+1}} = \frac{\rho_{k+1} F_{k+1}}{F_k} = \frac{\Delta_{k+1}(2 k + q^2 + q^2 \Delta_{k+1})}{\Delta_k(2 k - q^2 + q^2 \Delta_k)} > 1, \tag{23}$$
since $\Delta_{k+1} > \Delta_k > 0$ and $2 k + q^2 > 2 k - q^2 > 0$. Thus $V_k > V_{k+1} = \|\tilde{v}_{k+1}\|^2$ strictly for every $k = k_* - 1, \dots, 1$, completing (1).

(2) Since $\tilde{v}_k = \tilde{v}_{k+1} + c_r \hat{e}_r$ with $\hat{e}_r \perp \tilde{w}_k, \tilde{v}_{k+1}$, we have $\|\tilde{v}_k\|^2 = V_k$ and $\langle \tilde{w}_k, \tilde{v}_k \rangle = \tilde{h}_k$. Because $\tilde{d}_k = (\rho_k - 1)\tilde{w}_k + b_k \tilde{v}_k$ and $\tilde{e}_k = (\rho_k - 1)\tilde{w}_k + (b_k - 1)\tilde{v}_k$, expanding $\sigma^2\|\tilde{d}_k\|^2 - \|\tilde{e}_k\|^2$ gives
$$\sigma^2\|\tilde{d}_k\|^2 - \|\tilde{e}_k\|^2 = D_k \|\tilde{v}_k\|^2 - q^2(1 - \rho_k)^2\|\tilde{w}_k\|^2 - 2(1 - \rho_k)(1 - q^2 b_k)\langle \tilde{w}_k, \tilde{v}_k \rangle = 0$$
by (18). Furthermore, using $t_k b_k = (1 - \rho_k)/b_k$ and $t_k a_{k-1} = 1 - 1/b_k$:
$$\tilde{e}_k + t_k(b_k \tilde{w}_k - a_{k-1}\tilde{d}_k) = (\rho_k - 1)\tilde{w}_k + (b_k - 1)\tilde{v}_k + \frac{1 - \rho_k}{b_k}\tilde{w}_k - \left(1 - \frac{1}{b_k}\right)\big((\rho_k - 1)\tilde{w}_k + b_k\tilde{v}_k\big) = 0,$$
so $\mathcal{Q}_k(\tilde{w}_k, \tilde{d}_k, \tilde{e}_k) = 0$ by (10).

(3) By backward induction from $\tilde{w}_{k_*} = \hat{e}_0$ using $\tilde{w}_{k-1} = \rho_k \tilde{w}_k + b_k \tilde{v}_k$ with $\rho_k > 0$, $b_k > 0$, and $\tilde{v}_k = \sum_{s=0}^{k_* + 1 - k} c_s \hat{e}_s$ ($c_s > 0$), we immediately see that $\tilde{w}_k^{(s)} > 0$ for $0 \le s \le k_* - k$ and $\tilde{w}_k^{(s)} = 0$ for $s \ge k_* + 1 - k$ (for Phase 1, $k = 0, \dots, k_*$), while in Phase 2 ($k = k_* + 1, \dots, N$) we have $\tilde{w}_k^{(0)} > 0$, $\tilde{w}_k^{(s)} = 0$ for $s \ge 1$, and $\tilde{v}_k = c_0 \hat{e}_0$. Since $\partial(c_s \max(\cdot, 0))(x)$ equals $\{c_s\}$ for $x > 0$ and $[0, c_s]$ for $x = 0$, every $\tilde{v}_k$ satisfies $\tilde{v}_k \in \partial \tilde{h}(\tilde{w}_k)$. Moreover:
- In Phase 1 ($1 \le k \le k_*$), $\tilde{h}(\tilde{w}_k) = \sum_{s=0}^{k_* - k} c_s \tilde{w}_k^{(s)} = \langle \tilde{v}_k, \tilde{w}_k \rangle = \langle \tilde{v}_{k+1}, \tilde{w}_k \rangle$ (since the extra coordinate $s = k_* + 1 - k$ in $\tilde{v}_k$ multiplies $\tilde{w}_k^{(s)} = 0$).
- In Phase 2 ($k_* + 1 \le k \le N$), $\tilde{h}(\tilde{w}_k) = c_0 \tilde{w}_k^{(0)} = \langle \tilde{v}_k, \tilde{w}_k \rangle$ (and equals $\langle \tilde{v}_{k+1}, \tilde{w}_k \rangle$ for $k \le N - 1$ since $\tilde{v}_{k+1} = c_0 \hat{e}_0$).
Hence $\tilde{h}(\tilde{w}_{k-1}) - \tilde{h}(\tilde{w}_k) = \langle \tilde{v}_k, \tilde{w}_{k-1} - \tilde{w}_k \rangle$ and $\tilde{h}(\tilde{w}_k) = \langle \tilde{v}_k, \tilde{w}_k \rangle$ hold at every step $k = 1, \dots, N$. Thus all four nonnegative terms on the right-hand side of (4) vanish identically at every step $k = 1, \dots, N$, so chaining (4) gives $A_N^* \tilde{h}(\tilde{w}_N) = \frac{1}{2}\|\tilde{w}_0\|^2$, i.e., $\tilde{h}(\tilde{w}_N)/\|\tilde{w}_0\|^2 = \frac{1}{2 A_N^*} = \tau_N^*(\sigma)$. Rescaling $w_k := (R/\|\tilde{w}_0\|)\tilde{w}_k$, $v_k := (R/\|\tilde{w}_0\|)\tilde{v}_k$, $e_k := (R/\|\tilde{w}_0\|)\tilde{e}_k$, and $h(w) := (R/\|\tilde{w}_0\|)\tilde{h}(w)$ gives $\|w_0\| = R$ and $h(w_N) - h(0) = \tau_N^*(\sigma) R^2$. $\square$

*(Remark on $k_* = 0$: when $k_* = 0$, Phase 1 is empty, $\tilde{w}_0 = \hat{e}_0$, $\tilde{h}(w) = \frac{1+\sigma}{2 N}\max(w^{(0)}, 0)$ on $\mathbb{R}^1$ attains $\tau_N^*(\sigma) = \frac{1+\sigma}{4 N}$ directly.)*

---

### 2.4 Critical Boundary $\sigma = 1$

**Proposition 2.4 (Exact Behavior at $\sigma = 1$).** *Let $\sigma = 1$, $N \ge 1$, $\lambda = 1$, and $R > 0$.*
1. *For every $h \in \mathcal{F}_{0,\infty}(\mathcal{H})$ and every sequence satisfying (1),*
   $$h(w_N) - h(w_*) \le \frac{R^2}{2}.$$
2. *For $N = 1$, equality is attained on $\mathbb{R}^1$ by $h(w) = R|w|$, $w_0 = R$, $w_1 = R/2$, $v_1 = R$, $e_1 = -R/2$.*
3. *For every $N \ge 2$, equality is **strictly unattained** by any $h \in \mathcal{F}_{0,\infty}(\mathcal{H})$ on any real Hilbert space $\mathcal{H}$: $h(w_N) - h(w_*) < \frac{R^2}{2}$. However, on any Hilbert space with $\dim \mathcal{H} \ge 2$, the supremum equals $\frac{R^2}{2}$ exactly.*

*Proof.*
(1) At $\sigma = 1$, $\|d_k - v_k\|^2 \le \|d_k\|^2 \iff \langle v_k, d_k \rangle \ge \frac{1}{2}\|v_k\|^2$ for every $k \ge 1$. Hence $h_k - h_{k-1} \le -\langle v_k, d_k \rangle \le -\frac{1}{2}\|v_k\|^2 \le 0$ for all $k \ge 2$, and at $k = 1$:
$$h_1 - h_* \le \langle v_1, w_1 \rangle = \langle v_1, w_0 - d_1 \rangle \le \langle v_1, w_0 \rangle - \frac{1}{2}\|v_1\|^2 = \frac{1}{2}\|w_0\|^2 - \frac{1}{2}\|w_0 - v_1\|^2 \le \frac{R^2}{2}.$$
Summing gives $h_N - h_* \le \frac{R^2}{2} - \frac{1}{2}\|w_0 - v_1\|^2 - \frac{1}{2}\sum_{k=2}^N \|v_k\|^2 \le \frac{R^2}{2}$.

(2) Immediate by direct check: $d_1 = R/2 = v_1 + e_1$, $|e_1| = R/2 = |d_1|$, $h(w_1) = R^2/2$.

(3) If $h_N - h_* = R^2/2$ for some $N \ge 2$, the telescoping identity in (1) forces $v_N = 0$, which implies $0 \in \partial h(w_N)$, hence $h_N = h_*$, contradicting $R^2/2 > 0$. Conversely, let $\{\hat{e}_0, \hat{e}_1\}$ be orthonormal in $\mathcal{H}$. For any $M > \sqrt{N}$, set $\beta_M := (M + \sqrt{M^2 + 1})^{-1} > 0$ (so $\beta_M^2 + 2 M \beta_M = 1$) and define $h_M(w) := R \max(w^{(0)}, 0) + R \beta_M \max(w^{(1)}, 0)$ with $w_0 = R\hat{e}_0$.
- Step 1: set $w_1 = R M \hat{e}_1$, $v_1 = R(\hat{e}_0 + \beta_M \hat{e}_1) \in \partial h_M(w_1)$ (since $w_1^{(0)} = 0, w_1^{(1)} = R M > 0$), $d_1 = w_0 - w_1 = R(\hat{e}_0 - M \hat{e}_1)$, $e_1 = d_1 - v_1 = -R(M + \beta_M)\hat{e}_1$. Then $\|e_1\|^2 = R^2(M^2 + 2M\beta_M + \beta_M^2) = R^2(M^2 + 1) = \|d_1\|^2$.
- Steps $k = 2, \dots, N$: set $v_k = R\beta_M \hat{e}_1 \in \partial h_M(w_k)$, $e_k = -\frac{1}{2}R\beta_M\hat{e}_1$, $d_k = \frac{1}{2}R\beta_M\hat{e}_1$ (so $\|e_k\| = \|d_k\|$), and $w_k = R\big(M - \frac{k-1}{2}\beta_M\big)\hat{e}_1$. Since $M > \sqrt{N}$ and $\beta_M < 1/(2M)$, $w_k^{(1)} > 0$ for all $k \le N$.
Finally,
$$h_M(w_N) - h_M(0) = R^2 \beta_M\left(M - \frac{N - 1}{2}\beta_M\right) = R^2\left(\frac{M}{M + \sqrt{M^2 + 1}} - \frac{N - 1}{2(M + \sqrt{M^2 + 1})^2}\right) \xrightarrow{M \to \infty} \frac{R^2}{2}. \quad \square$$

---

## 3. Theorem 2: Complete Proof of the Barré–Taylor–Bach Conjecture

The proof of Theorem 2 rests on two completely elementary lemmas.

**Lemma 3.1 (Sharp Factor Bound for $B_k$).** *For every integer $j \ge 2$ and every $q \in (0, 1)$,*
$$\left(1 - \frac{1}{j}\right)^{1 - q} < \rho_j = \left(\frac{q + \sqrt{q^2 + 4 j(j - 1)}}{2 j}\right)^2 \le \left(1 - \frac{1}{j}\right)^{1 - q} \exp\!\left(\frac{q}{j^3}\right). \tag{24}$$
*Consequently, for every integer $k \ge 1$ and $q \in (0, 1)$,*
$$B_k \ge q^2 k^{-(1 - q)}, \tag{25}$$
*with equality if and only if $k = 1$.*

*Proof.* Set $x := 1/j \in (0, 1/2]$ and define $f(q) := \frac{1}{2}\big(q x + \sqrt{q^2 x^2 + 4(1 - x)}\big)$ on $[0, 1]$, so $\rho_j = f(q)^2$, $f(0) = \sqrt{1 - x}$, and $f(1) = \frac{1}{2}(x + (2 - x)) = 1$. Differentiating $\ln f(q)$ gives
$$\frac{d}{dq} \ln f(q) = \frac{f'(q)}{f(q)} = \frac{\frac{x}{2}\left(1 + \frac{q x}{\sqrt{q^2 x^2 + 4(1-x)}}\right)}{f(q)} = \frac{x}{\sqrt{q^2 x^2 + 4(1 - x)}}. \tag{26}$$
Because $q \mapsto x / \sqrt{q^2 x^2 + 4(1 - x)}$ is strictly decreasing on $[0, 1]$, $\ln f$ is **strictly concave** on $[0, 1]$. Hence for every $q \in (0, 1)$,
$$\ln f(q) > (1 - q)\ln f(0) + q \ln f(1) = \frac{1 - q}{2}\ln(1 - x),$$
and multiplying by $2$ yields the strict lower bound in (24). Multiplying (24) over $j = 2, \dots, k$ with $B_1 = q^2$ telescopes to $B_k \ge q^2 \prod_{j=2}^k \left(\frac{j-1}{j}\right)^{1-q} = q^2 k^{-(1-q)}$, strict for $k \ge 2$.

For the upper bound in (24), integrating (26) from $0$ to $q$ gives
$$\ln f(q) - \frac{1 - q}{2}\ln(1 - x) = \int_0^q \left(\frac{x}{\sqrt{4(1 - x) + t^2 x^2}} + \frac{1}{2}\ln(1 - x)\right) dt \le q\left(\frac{x}{2\sqrt{1 - x}} + \frac{1}{2}\ln(1 - x)\right).$$
For $x \in (0, 1/2]$, we have $\ln(1 - x) \le -x - \frac{x^2}{2}$ and $(1 - x)\big(1 + \frac{x}{2} + x^2\big)^2 = 1 + \frac{5}{4}x^2 - \frac{5}{4}x^3 - x^5 = 1 + x^2\big(\frac{5}{4}(1 - x) - x^3\big) > 1$ (since $\frac{5}{4}\cdot\frac{1}{2} - \frac{1}{8} = \frac{1}{2} > 0$), whence $\frac{1}{\sqrt{1 - x}} < 1 + \frac{x}{2} + x^2$. Therefore
$$\frac{x}{2\sqrt{1 - x}} + \frac{1}{2}\ln(1 - x) < \frac{x}{2}\left(1 + \frac{x}{2} + x^2\right) - \frac{x}{2}\left(1 + \frac{x}{2}\right) = \frac{x^3}{2},$$
and multiplying by $2$ yields $\ln \rho_j - (1 - q)\ln(1 - 1/j) < q / j^3$. $\square$

**Lemma 3.2 (Strict Monotonicity and Exact Boundary Evaluation of $\Phi_\sigma$).** *For $\sigma \in (0, 1)$ with $q = \sqrt{1 - \sigma^2}$, define on $(0, 1)$:*
$$\Phi_\sigma(x) := \frac{1 - \sigma^2}{4} \cdot \frac{1 - x}{x^{1 - q}}\left(1 + \sqrt{1 + \frac{2 x}{(1 - \sigma)(1 - x)}}\right)^2.$$
1. *$\Phi_\sigma$ is strictly decreasing on $(0, 1)$, with exact logarithmic derivative*
   $$\frac{d}{dx} \ln \Phi_\sigma(x) = \frac{-\big((1 + \sigma) x - \sigma\big)^2}{x(1 - x) u(x)\big(q(1 - x) u(x) + 1\big)} \le 0, \qquad u(x) := \sqrt{1 + \frac{2 x}{(1 - \sigma)(1 - x)}}. \tag{27}$$
2. *At $x = \dfrac{2\sigma}{1 + \sigma} \in (0, 1)$,*
   $$\Phi_\sigma\!\left(\frac{2 \sigma}{1 + \sigma}\right) = \left(\frac{1 + \sigma}{2 \sigma}\right)^{1 - q} > 1. \tag{28}$$

*Proof.*
(1) Set $y(x) := \frac{2 x}{(1-\sigma)(1-x)} = u(x)^2 - 1$, so $y'(x) = \frac{2}{(1-\sigma)(1-x)^2} = \frac{u(x)^2 - 1}{x(1-x)}$. Hence
$$\frac{d}{dx}\Big[2 \ln\big(1 + u(x)\big)\Big] = \frac{2}{1 + u} \cdot \frac{y'}{2 u} = \frac{u^2 - 1}{u(1 + u) x(1 - x)} = \frac{u - 1}{u \, x(1 - x)}.$$
Adding $\frac{d}{dx}\big[\ln(1 - x) - (1 - q)\ln x\big] = -\frac{1}{1-x} - \frac{1-q}{x} = \frac{-1 + q(1 - x)}{x(1 - x)}$ yields
$$\frac{d}{dx}\ln \Phi_\sigma(x) = \frac{q(1 - x) - 1/u}{x(1 - x)} = \frac{q^2(1 - x)^2 u^2 - 1}{x(1 - x) u(q(1 - x)u + 1)}.$$
Expanding the numerator with $q^2 = (1 - \sigma)(1 + \sigma)$ and $u^2 = 1 + \frac{2x}{(1-\sigma)(1-x)}$:
$$q^2(1 - x)^2 u^2 - 1 = (1 + \sigma)(1 - x)\big((1 - \sigma)(1 - x) + 2 x\big) - 1 = (1 + \sigma)(1 - x)\big(1 - \sigma + (1 + \sigma)x\big) - 1$$
$$= (1 - \sigma^2) + 2\sigma(1 + \sigma)x - (1 + \sigma)^2 x^2 - 1 = -\big((1 + \sigma) x - \sigma\big)^2 \le 0.$$
Since the derivative is strictly negative on $(0, 1) \setminus \{\frac{\sigma}{1+\sigma}\}$, $\Phi_\sigma$ is strictly decreasing on $(0, 1)$.

(2) At $x = \frac{2\sigma}{1+\sigma} \in (0, 1)$, we have $1 - x = \frac{1 - \sigma}{1 + \sigma}$, so
$$1 + \frac{2 x}{(1 - \sigma)(1 - x)} = 1 + \frac{4\sigma}{(1 - \sigma)^2} = \left(\frac{1 + \sigma}{1 - \sigma}\right)^2, \qquad 1 + u(x) = 1 + \frac{1 + \sigma}{1 - \sigma} = \frac{2}{1 - \sigma}.$$
Substituting into $\Phi_\sigma(x)$ cancels all algebraic factors:
$$\Phi_\sigma\!\left(\frac{2\sigma}{1 + \sigma}\right) = \frac{(1 - \sigma)(1 + \sigma)}{4} \cdot \frac{\frac{1-\sigma}{1+\sigma}}{\left(\frac{2\sigma}{1+\sigma}\right)^{1-q}} \cdot \frac{4}{(1 - \sigma)^2} = \left(\frac{1 + \sigma}{2\sigma}\right)^{1 - q} > 1,$$
since $\sigma \in (0, 1)$ implies $\frac{1+\sigma}{2\sigma} > 1$ and $1 - q > 0$. $\square$

*Proof of Theorem 2.* The boundary cases $\sigma = 0$ ($\tau_N^*(0) = \frac{1}{4N}$) and $\sigma = 1$ ($\sup = \frac{1}{2}$ by Proposition 2.4) hold with equality. Now let $\sigma \in (0, 1)$ and $N \ge 1$.
- If $k_* = 0$, then $A_N^* = \frac{2 N}{1 + \sigma} \ge \frac{2 N^q}{1 + \sigma}$ (strict for $N \ge 2$ since $q \in (0, 1)$, equality at $N = 1$), so $\tau_N^*(\sigma) = \frac{1}{2 A_N^*} \le \frac{1 + \sigma}{4 N^q}$ (strict for $N \ge 2$).
- If $k_* \ge 1$ (which requires $N \ge 2$), the definition $k_* = \left\lceil \frac{\sigma}{1+\sigma} N - \frac{1}{2} \right\rceil \ge 1$ implies $\frac{\sigma}{1+\sigma} N > \frac{1}{2}$ and $k_* < \frac{\sigma}{1+\sigma} N + \frac{1}{2} < \frac{2\sigma}{1+\sigma} N$. Thus $x := k_* / N$ satisfies $0 < x < \frac{2\sigma}{1+\sigma} < 1$. By Theorem 1, (14), and Lemma 3.1 (25),
  $$\frac{1 + \sigma}{2 N^q} A_N^* = \frac{B_{k_*}}{4 N^q} \cdot \frac{(m + R_m)^2}{m} \ge \frac{q^2}{4 k_*^{1-q} N^q} \cdot m\left(1 + \sqrt{1 + \frac{2 k_*}{(1 - \sigma) m}}\right)^2 = \Phi_\sigma(x).$$
  By Lemma 3.2, $\Phi_\sigma(x) > \Phi_\sigma\!\left(\frac{2\sigma}{1+\sigma}\right) = \left(\frac{1+\sigma}{2\sigma}\right)^{1-q} > 1$. Hence $A_N^* > \frac{2}{1+\sigma} N^q$, and therefore $\tau_N^*(\sigma) = \frac{1}{2 A_N^*} < \frac{1 + \sigma}{4 N^q}$ strictly. $\square$

---

## 4. Theorem 3: Exact Asymptotic Law

*Proof of Theorem 3.* Fix $\sigma \in (0, 1)$ and $q = \sqrt{1 - \sigma^2} \in (0, 1)$. By Lemma 3.1 (24), the partial products $c_0^{(k)}(\sigma) := \frac{B_k k^{1 - q}}{q^2} = \prod_{j=2}^k \frac{\rho_j}{(1 - 1/j)^{1 - q}}$ are strictly increasing in $k \ge 1$ with $c_0^{(1)}(\sigma) = 1$, and satisfy
$$0 < \ln c_0^{(k)}(\sigma) < q \sum_{j=2}^k \frac{1}{j^3} < q \sum_{j=2}^{\infty} \frac{1}{(j - 1) j (j + 1)} = \frac{q}{2} \sum_{j=2}^{\infty} \left(\frac{1}{(j - 1) j} - \frac{1}{j(j + 1)}\right) = \frac{q}{4}.$$
Hence $c_0(\sigma) := \lim_{k \to \infty} c_0^{(k)}(\sigma)$ exists and satisfies $1 < c_0(\sigma) \le e^{q/4}$, with $B_k = c_0(\sigma) q^2 k^{-(1-q)} (1 + o(1))$ as $k \to \infty$.

As $N \to \infty$, $x_N := k_* / N = \frac{\sigma}{1+\sigma} + O(1/N) \to x_* := \frac{\sigma}{1+\sigma}$, so $1 - x_* = \frac{1}{1+\sigma}$. Evaluating $\Phi_\sigma(x_*)$ explicitly:
$$1 + \frac{2 x_*}{(1 - \sigma)(1 - x_*)} = 1 + \frac{2\sigma}{1 - \sigma} = \frac{1 + \sigma}{1 - \sigma}, \qquad \left(1 + \sqrt{\frac{1+\sigma}{1-\sigma}}\right)^2 = \frac{(\sqrt{1-\sigma} + \sqrt{1+\sigma})^2}{1 - \sigma} = \frac{2(1 + q)}{1 - \sigma},$$
whence
$$\Phi_\sigma(x_*) = \frac{1 - \sigma^2}{4} \cdot \frac{\frac{1}{1+\sigma}}{\left(\frac{\sigma}{1+\sigma}\right)^{1-q}} \cdot \frac{2(1 + q)}{1 - \sigma} = \frac{1 + q}{2}\left(\frac{1 + \sigma}{\sigma}\right)^{1 - q}.$$
Since $\frac{1+\sigma}{2 N^q} A_N^* = c_0^{(k_*)}(\sigma) \, \Phi_\sigma(x_N) \to c_0(\sigma) \, \Phi_\sigma(x_*)$, taking reciprocals gives
$$\lim_{N \to \infty} N^q \, \tau_N^*(\sigma) = \frac{1 + \sigma}{4 \, c_0(\sigma) \, \Phi_\sigma(x_*)} = \frac{\sigma^{1 - q}(1 + \sigma)^q}{2 \, c_0(\sigma)(1 + q)} = C_*(\sigma).$$
Finally, by Lemma 3.2, $\Phi_\sigma(x_*) > \Phi_\sigma\!\left(\frac{2\sigma}{1+\sigma}\right) > 1$ (since $x_* = \frac{\sigma}{1+\sigma} < \frac{2\sigma}{1+\sigma}$), and $c_0(\sigma) > 1$, so $C_*(\sigma) < \frac{1 + \sigma}{4}$ strictly for every $\sigma \in (0, 1)$. $\square$

---

## 5. Theorem 4: Sharp Dimension Separation ($\dim \mathcal{H} = 1$ vs $\dim \mathcal{H} \ge 2$)

*Proof of Theorem 4.* Normalize $\lambda = 1, w_* = 0, h(0) = 0$.

**Part 1 ($\dim \mathcal{H} = 1$):** For any $h \in \mathcal{F}_{0,\infty}(\mathbb{R})$ and any iterates satisfying (1) with $|w_0| \le R$:
- At every step $k \in \{1, \dots, N\}$, $|d_k - v_k| \le \sigma |d_k|$ gives $v_k d_k = \frac{1}{2}(d_k^2 + v_k^2 - (d_k - v_k)^2) \ge \frac{1-\sigma^2}{2} d_k^2 + \frac{1}{2} v_k^2 \ge 0$, so $h_k - h_{k-1} \le -v_k d_k \le 0$. Moreover, $|v_k| \le |d_k| + |d_k - v_k| \le (1 + \sigma)|d_k|$, so whenever $v_k \ne 0$, $d_k$ has the same sign as $v_k$ and $|d_k| \ge |v_k| / (1 + \sigma) > 0$.
- If $h(w_N) = 0$, the bound $\frac{R^2(1+\sigma)}{4 N}$ holds trivially. Assume $h(w_N) > 0$. Then $h(w_k) \ge h(w_N) > 0$ for all $k = 1, \dots, N$, so $0 \notin \partial h(w_k)$, hence $v_k \ne 0$ and $w_k \ne 0$ for every $k = 1, \dots, N$. Since $0 \in \partial h(0)$ and $v_k \in \partial h(w_k)$, monotonicity gives $v_k w_k \ge 0$, so $w_k$, $v_k$, and $d_k$ all share the same strict sign at each step $k$.
- By symmetry $w \mapsto -w$, assume $w_N > 0$. Then $d_N > 0 \implies w_{N-1} = w_N + d_N > w_N > 0$, and by backward induction $0 < w_N < w_{N-1} < \dots < w_1 < w_0 \le R$.
- By monotonicity of $\partial h$ on $\mathbb{R}$, $v_1 \ge v_2 \ge \dots \ge v_N > 0$, whence $d_k \ge \frac{v_k}{1 + \sigma} \ge \frac{v_N}{1 + \sigma}$ for all $k = 1, \dots, N$. Summing yields $w_N = w_0 - \sum_{k=1}^N d_k \le R - \frac{N}{1+\sigma} v_N$, so
  $$h(w_N) - h(0) \le v_N w_N \le v_N\left(R - \frac{N}{1 + \sigma} v_N\right) \le \frac{R^2(1 + \sigma)}{4 N}.$$
- Equality is attained for every $N \ge 1$ and $\sigma \in [0, 1]$ on $h(w) = \frac{R(1+\sigma)}{2 N}|w|$ with $w_0 = R$, $v_k = \frac{R(1+\sigma)}{2 N}$, $e_k = -\frac{\sigma R}{2 N}$, $d_k = \frac{R}{2 N}$, and $w_N = \frac{R}{2}$.

**Part 2 (Phase transition at $\sigma = \frac{1}{2 N - 1}$):** Notice $k_* = \left\lceil \frac{\sigma}{1+\sigma} N - \frac{1}{2} \right\rceil = 0$ if and only if $\frac{\sigma}{1+\sigma} N \le \frac{1}{2} \iff \sigma \le \frac{1}{2 N - 1}$, in which case Theorem 1 gives $\tau_N^*(\sigma) = \frac{1+\sigma}{4 N}$, attained in $\mathbb{R}^1$. Conversely, suppose $\frac{1}{2N - 1} < \sigma < 1$ (so $N \ge 2$ and $k_* \ge 1$). We construct a self-contained **2-dimensional** witness directly on $\mathbb{R}^2$ (with orthonormal basis $\{\hat{e}_0, \hat{e}_1\}$), without invoking Lemma 2.3 outside its optimal-$k_*$ regime:
- Let $m := N - 1 \ge 1$, $q^2 := 1 - \sigma^2$, $R_m := \sqrt{m^2 + \frac{2m}{1-\sigma}}$, $R_0 := m + R_m$, $c_0 := \frac{1+\sigma}{R_0}$, $d_{\mathrm{II}} := \frac{1}{R_0}$, and define
  $$c_1^2 := q^2 \sigma^2 + 2 \sigma^2 c_0 - c_0^2 = \big(\sigma(1 + \sigma) - c_0\big)\big(c_0 + \sigma(1 - \sigma)\big).$$
  Since $c_0 + \sigma(1 - \sigma) > 0$, we have $c_1^2 > 0 \iff c_0 < \sigma(1 + \sigma) \iff R_0 > \frac{1}{\sigma}$. If $m \ge \frac{1}{\sigma}$ this holds immediately; if $m < \frac{1}{\sigma}$, squaring $\sqrt{m^2 + \frac{2m}{1-\sigma}} > \frac{1}{\sigma} - m$ gives $\frac{2m}{\sigma(1-\sigma)} > \frac{1}{\sigma^2} \iff (2m + 1)\sigma > 1 \iff \sigma > \frac{1}{2N - 1}$. Thus $c_1 := \sqrt{c_1^2} > 0$ is real and strictly positive.
- Define $\tilde{h}(w) := c_0 \max(w^{(0)}, 0) + c_1 \max(w^{(1)}, 0)$ on $\mathbb{R}^2$ ($\tilde{h}(0) = 0 = \min \tilde{h}$). For step $k = 1$, set $\tilde{w}_1 := \hat{e}_0$, $\tilde{v}_1 := c_0 \hat{e}_0 + c_1 \hat{e}_1$, $\tilde{w}_0 := (q^2 + c_0)\hat{e}_0 + c_1 \hat{e}_1$, $\tilde{d}_1 := \tilde{w}_0 - \tilde{w}_1 = (c_0 - \sigma^2)\hat{e}_0 + c_1 \hat{e}_1$, and $\tilde{e}_1 := \tilde{d}_1 - \tilde{v}_1 = -\sigma^2 \hat{e}_0$. Then $\tilde{v}_1 \in \partial \tilde{h}(\tilde{w}_1)$, $\|\tilde{d}_1\|^2 = (c_0 - \sigma^2)^2 + c_1^2 = \sigma^2$, and $\|\tilde{e}_1\|^2 = \sigma^4 = \sigma^2 \|\tilde{d}_1\|^2$. For steps $k = 2, \dots, N$, set $\tilde{w}_k := \frac{R_0 - (k - 1)}{R_0}\hat{e}_0$, $\tilde{v}_k := c_0 \hat{e}_0$, $\tilde{d}_k := d_{\mathrm{II}}\hat{e}_0$, and $\tilde{e}_k := -\sigma d_{\mathrm{II}}\hat{e}_0$; since $R_0 - (k - 1) \ge R_m > 0$, we have $\tilde{v}_k \in \partial \tilde{h}(\tilde{w}_k)$, $\tilde{w}_{k-1} - \tilde{w}_k = \tilde{d}_k = \tilde{v}_k + \tilde{e}_k$, and $\|\tilde{e}_k\| = \sigma \|\tilde{d}_k\|$.
- Using $q^2 + \sigma^2 = 1$ and $R_m^2 - m^2 = \frac{2m}{1-\sigma} \implies \frac{2(1+\sigma)}{R_0} = \frac{q^2(R_m - m)}{m}$, we compute directly
  $$\|\tilde{w}_0\|^2 = (q^2 + c_0)^2 + c_1^2 = q^2 + 2 c_0 = q^2\left(1 + \frac{R_m - m}{m}\right) = \frac{q^2 R_m}{m}, \qquad \tilde{h}(\tilde{w}_N) = c_0 \frac{R_m}{R_0} = \frac{(1+\sigma)R_m}{R_0^2}.$$
  Rescaling by $R / \|\tilde{w}_0\|$ produces a valid 2-dimensional trajectory with $\|w_0\| = R$ attaining
  $$\tau_N^*(\sigma) \ge \tau_N^{(1)}(\sigma) := \frac{\tilde{h}(\tilde{w}_N)}{\|\tilde{w}_0\|^2} = \frac{(1 + \sigma)(N - 1)}{(1 - \sigma^2)\left(N - 1 + \sqrt{(N - 1)^2 + \frac{2(N - 1)}{1 - \sigma}}\right)^2}.$$
- Comparing $\tau_N^{(1)}(\sigma) > \frac{1+\sigma}{4 N}$ is equivalent to
  $$(1 - \sigma^2)\left(N - 1 + \sqrt{(N - 1)^2 + \frac{2(N - 1)}{1 - \sigma}}\right)^2 < 4 N(N - 1).$$
  Dividing by $N - 1 > 0$, expanding the square, and rearranging:
  $$2(1 - \sigma^2)\left(N - 1 + \frac{1}{1 - \sigma} + \sqrt{(N - 1)^2 + \frac{2(N - 1)}{1 - \sigma}}\right) < 4 N$$
  $$\iff (1 - \sigma^2)\sqrt{(N - 1)^2 + \frac{2(N - 1)}{1 - \sigma}} < 2 N - (1 - \sigma^2)(N - 1) - (1 + \sigma) = (1 + \sigma^2) N - \sigma(1 + \sigma).$$
  Both sides are strictly positive (since $N \ge 2$ and $\sigma < 1$ give $(1 + \sigma^2) N - \sigma(1 + \sigma) = (N - \sigma) + \sigma^2(N - 1) > 0$). Squaring both sides and subtracting yields the exact perfect-square identity
  $$\Big((1 + \sigma^2) N - \sigma(1 + \sigma)\Big)^2 - (1 - \sigma^2)^2\left((N - 1)^2 + \frac{2(N - 1)}{1 - \sigma}\right) = \big((2 N - 1)\sigma - 1\big)^2 > 0,$$
  which is strictly positive precisely because $\sigma > \frac{1}{2N - 1}$. Finally, at the boundary $\sigma = 1$ ($N \ge 2$), the same 2D template with $c_0 \in (0, \frac{2}{N-1})$, $c_1 = \sqrt{2 c_0 - c_0^2}$, $\tilde{w}_0 = c_0 \hat{e}_0 + c_1 \hat{e}_1$, $\tilde{w}_1 = \hat{e}_0$, $\tilde{e}_1 = -\hat{e}_0$, and $\tilde{d}_k = -\tilde{e}_k = \frac{c_0}{2}\hat{e}_0$ ($k \ge 2$) satisfies $\|\tilde{e}_k\| = \|\tilde{d}_k\|$ and yields $\frac{\tilde{h}(\tilde{w}_N)}{\|\tilde{w}_0\|^2} = \frac{1}{2} - \frac{N-1}{4} c_0 \to \frac{1}{2} > \frac{1}{2N}$ as $c_0 \to 0^+$. Thus $\dim \mathcal{H} = 2$ strictly beats the exact 1D worst-case rate for every $\sigma \in \left(\frac{1}{2N - 1}, 1\right]$. $\square$

---

## 6. Verification Against Barré–Taylor–Bach (2023) Figure 1 Tables

The exact closed-form formula (3) matches all 56 interior (84 total) numerical SDP entries in the $\lambda = 1$ panel of Figure 1 (`figMB/PPA_crit_grad_relat_dist_gamma_1.txt` of `arXiv:2006.06041v3`, across $1 \le N \le 50$ and $\sigma^2 \in \{0, 0.2, 0.4, 0.6, 0.8, 1\}$) to $\le 7.37 \times 10^{-7}$, as confirmed without floating-point arithmetic via 50-digit outward-rounded integer-`isqrt` intervals in [`verify.py`](verify.py). On the $\lambda = 10$ panel (`figMB/PPA_crit_grad_relat_dist_gamma_10.txt`, which scales theoretically as $\tau_N^*(\sigma)/10$), the printed SDP values agree with $\tau_N^*(\sigma)/10$ up to a maximum absolute discrepancy of $3.902 \times 10^{-6}$ (at $N = 50, \sigma^2 = 0.2$, where the source table prints `0.00102051` versus $\tau_{50}^*(\sqrt{0.2})/10 \approx 0.0010166083$, reflecting numerical SDP solver tolerance at larger $N$ and $\lambda$). Representative values for $\lambda = 1, R = 1$:

| $N$ | $\sigma^2 = 0.2$ (Thm. 1 / BTB SDP / Conj.) | $\sigma^2 = 0.4$ (Thm. 1 / BTB SDP / Conj.) | $\sigma^2 = 0.6$ (Thm. 1 / BTB SDP / Conj.) | $\sigma^2 = 0.8$ (Thm. 1 / BTB SDP / Conj.) |
| ---: | :---: | :---: | :---: | :---: |
| $1$ | $0.3618034$ / $0.361803$ / $0.3618034$ | $0.4081139$ / $0.408114$ / $0.4081139$ | $0.4436492$ / $0.443649$ / $0.4436492$ | $0.4736068$ / $0.473607$ / $0.4736068$ |
| $2$ | $0.1824350$ / $0.182435$ / $0.1946360$ | $0.2173556$ / $0.217356$ / $0.2385638$ | $0.2585783$ / $0.258578$ / $0.2861881$ | $0.3170475$ / $0.317048$ / $0.3473707$ |
| $5$ | $0.0798431$ / $0.0798431$ / $0.0857620$ | $0.1063286$ / $0.106329$ / $0.1173172$ | $0.1440681$ / $0.144068$ / $0.1603143$ | $0.2093652$ / $0.209365$ / $0.2305839$ |
| $10$ | $0.0429043$ / $0.0429044$ / $0.0461366$ | $0.0620826$ / $0.0620827$ / $0.0685780$ | $0.0928028$ / $0.0928029$ / $0.1034151$ | $0.1533675$ / $0.153368$ / $0.1691236$ |
| $50$ | $0.0101661$ / $0.0101662$ / $0.0109362$ | $0.0178395$ / $0.0178401$ / $0.0197136$ | $0.0335201$ / $0.0335204$ / $0.0373694$ | $0.0746477$ / $0.0746478$ / $0.0823409$ |
| $N \to \infty$ ratio $\frac{C_*(\sigma)}{(1+\sigma)/4}$ | $0.929564$ | $0.904922$ | $0.896977$ | $0.906557$ |

Exact rational spot-checks (zero radicals in $\tau_N^*(\sigma)$): e.g. at $\sigma = \frac{3}{4}, N = 2$ ($k_* = 1, m = 1, R_1 = 3, B_1 = \frac{7}{16}$), Theorem 1 gives $\tau_2^*(3/4) = \frac{1}{4}$ identically, strictly between the 1D rate $\frac{7}{32}$ and the conjectured bound $\frac{7}{16 \cdot 2^{\sqrt{7}/4}}$.
