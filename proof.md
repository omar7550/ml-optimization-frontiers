# Exact Effective-Rank Characterization of Triangular Truncation for Positive Semidefinite Matrices and Resolution of the Sun–Ye (2021) Cyclic Coordinate Descent Conjectures

## 1. Primary Source and Problem Statement

**Primary source.** Ruoyu Sun and Yinyu Ye, *"Worst-case complexity of cyclic coordinate descent: $O(n^2)$ gap with randomized version"*, *Mathematical Programming*, Vol. 185, pp. 487–520, 2021 (published online October 11, 2019; DOI `10.1007/s10107-019-01437-5`; `arXiv:1604.07130v2`).

Consider minimizing a convex quadratic objective $f(x) = x^\top A x - 2 b^\top x$ over $x \in \mathbb{R}^n$, where $A \in \mathbb{R}^{n \times n}$ is symmetric positive semidefinite ($A \succeq 0$) with equal positive diagonal entries $A_{11} = \dots = A_{nn} = d > 0$, $b \in \mathcal{R}(A)$, and let:
- $\|X\| := \sigma_{\max}(X)$ denote the Euclidean ($\ell_2 \to \ell_2$) operator norm of a matrix $X \in \mathbb{R}^{n \times n}$,
- $\lambda_{\max}(A) = \|A\|$, $\lambda_{\min}(A)$ (for $A \succ 0$), $\lambda_{\mathrm{avg}}(A) := \frac{1}{n}\operatorname{tr}(A) = d$,
- $\tau(A) := \frac{\lambda_{\max}(A)}{\lambda_{\mathrm{avg}}(A)} = \frac{\|A\|}{d} \in [1, n]$ be the spectral-to-average ratio,
- $r_{\mathrm{eff}}(A) := \frac{\operatorname{tr}(A)}{\|A\|} \in [1, n]$ be the effective rank of $A$ (for equal-diagonal $A$, $r_{\mathrm{eff}}(A) = n / \tau(A)$),
- $\kappa(A) := \frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}$ (for $A \succ 0$) be the condition number,
- $\Gamma = T_n(A)$ be the lower triangular part of $A$ including the diagonal: $\Gamma_{ij} = A_{ij}$ for $i \ge j$ and $\Gamma_{ij} = 0$ for $i < j$. (In Sun & Ye's Conjecture display, the index inequality is printed as $i \le j$, which defines $\Gamma^\top$; because $A = A^\top$, $\Gamma^\top$ and $\Gamma$ have identical operator norm $\|\Gamma\| = \|\Gamma^\top\|$.)

In Section 3.2 and Section 4.4 of Sun & Ye (`arXiv:1604.07130v2`; numbering throughout follows `arXiv:1604.07130v2`, as the paywalled Springer print layout was not inspected directly), cyclic coordinate descent (C-CD) has the single-cycle update $x^{k+1} = (I_n - \Gamma^{-1} A) x^k$ (after translating $x^* = 0$) and satisfies Claim B.1 (eq. (59)):
$$f(x^{k+1}) - f^* \le \left(1 - \frac{d}{\|\Gamma^\top A^{-1} \Gamma\|}\right)(f(x^k) - f^*).$$
Using the classical bound $\|\Gamma\| \le (2 + \frac{1}{\pi} \ln n) \|A\|$ of Angelos, Cowen, and Narayan (1992), Sun & Ye obtained Proposition 3.1 (eqs. (9a)–(9b)) with per-cycle contraction factor $1 - \frac{1}{\tau \kappa (2 + \frac{1}{\pi}\ln n)^2}$, i.e., $O(n^2 \tau \kappa \log^2 n \log(1/\delta))$ arithmetic operations in their conventional dense-sweep cost model ($O(n^2)$ operations per cycle). Observing that the $\log^2 n$ factor appears at $\tau = O(1)$ yet disappears at the extreme $\tau = n$ (where Proposition 3.1 also gives $1 - \frac{1}{n \kappa}$), Sun & Ye formulated two linked conjectures in Section 4.4 (`arXiv:1604.07130v2`, Conjecture 4.1; Conjecture 3.1 in `v1`):

1. **Conjecture 4.1 (Triangular Truncation of Large-$\tau$ Equal-Diagonal PSD Matrices).** *There exist universal constants $C_1, C_2 > 0$ such that for every $n \ge 2$ and every symmetric PSD matrix $A \in \mathbb{R}^{n \times n}$ with equal diagonal entries and $\tau(A) \ge C_1 \log^2 n$, one has $\|\Gamma\| \le C_2 \|A\|$.*
2. **Conjectured C-CD Operation Complexity ($B_{\mathrm{conj}}$).** *The transition from $\log^2 n$ to $O(1)$ occurs near $\tau \approx O(\log^2 n)$, so the tight worst-case operation complexity of C-CD on equal-diagonal positive definite quadratics is $B_{\mathrm{conj}} = O\big(n^2 \kappa \max\{\tau, C \log^2 n\}\big)$ (ignoring $\log(1/\delta)$).*

### Relationship to Prior Matrix-Analysis Literature

Three matrix-analysis predecessors are directly relevant to the tools used below and are credited explicitly upfront:
- **Effective-rank Schatten-$p$ argument:** An earlier 2014 MathOverflow answer (`https://mathoverflow.net/a/181917`, question `177198`) gives the algebraic-rank Schatten-$p$ argument, and Oswald & Zhou (2015, *Linear Algebra Appl.* 478:131–161, Theorem 4) explicitly write the trace-sum bound $(\sum_j \lambda_j)^{1/p}$ on the normalized Schatten-$p$ norms of $A$ and its diagonal before relaxing to algebraic rank; retaining that trace sum and optimizing $p$ via Macaev's inequality already yields the $O(1 + \ln r_{\mathrm{eff}}(A))$ order bound. Theorem 1 below gives a fully self-contained dyadic ($p = 2^m$) proof with an explicit universal constant $1 + \frac{2e}{\ln 3}\ln r_{\mathrm{eff}}(A) < 1 + 5\ln r_{\mathrm{eff}}(A)$ without invoking Macaev's theorem.
- **Seed matrices for Families A and B:** The alternating odd-reciprocal Toeplitz seed $M_m$ of Family A appears in Oswald & Zhou (2015, §4), attributed to Oswald (1994, *Computing* 52(3):245–255). For Family B, Zhou (2016, *Numer. Linear Algebra Appl.* 23(4):642–655, Lemma 4 and Example 1) constructs a sign matrix $S$ such that our circulant half-band projection satisfies $B_m = D(I_m + S)D^*$ with diagonal unitary modulation $D_{jj} = i^j$ (0-based indexing), which commutes with triangular truncation.

Our novel contributions are: (i) the explicit self-contained dyadic constant in Theorem 1; (ii) the block-replication lifting targeting Sun & Ye's equal-diagonal $\tau$-parameterized Conjecture 4.1, refuting it for every $C_1, C_2 > 0$ and every $\tau_0(n) = o(n)$ and completing the sharp minimax phase transition $\Theta(1 + \ln(n/\tau))$; and (iii) the kernel-compressed normal operator spectral calculation and single-trajectory all-cycle lower bound refuting $B_{\mathrm{conj}}$ across the entire intermediate regime $1 \ll \tau \ll n$ in Sun & Ye's dense-sweep model.

---

## 2. Main Results

We resolve **both** Sun & Ye's Conjecture 4.1 and their uniform conjectured C-CD complexity bound $B_{\mathrm{conj}}$ (with explicit quantifiers on $\kappa$ and the dense-sweep cost model):

- **Theorem 1 (Self-Contained Dyadic Effective-Rank Upper Bound for Triangular Truncation of PSD Matrices).** For every integer $n \ge 1$ and every nonzero symmetric PSD matrix $A \in \mathbb{R}^{n \times n}$ (not necessarily equal-diagonal) with effective rank $r_{\mathrm{eff}}(A) = \operatorname{tr}(A)/\|A\| \in [1, n]$,
  $$\|T_n(A)\| \le \min\!\left\{\sqrt{r_{\mathrm{eff}}(A)}, \;\; 1 + \frac{2e}{\ln 3}\ln\!\big(r_{\mathrm{eff}}(A)\big)\right\} \|A\| \le \Big(1 + 5\ln\!\big(r_{\mathrm{eff}}(A)\big)\Big)\|A\|.$$
  In particular, when $A$ has equal positive diagonal entries ($r_{\mathrm{eff}}(A) = n/\tau(A)$),
  $$\|\Gamma(A)\| \le \min\!\left\{\sqrt{\frac{n}{\tau(A)}}, \;\; 1 + \frac{2e}{\ln 3}\ln\!\left(\frac{n}{\tau(A)}\right)\right\} \|A\|,$$
  yielding the valid factor-$1$ upper bound $\|\Gamma(A)\| \le \|A\|$ at $\tau(A) = n$ ($r_{\mathrm{eff}}(A) = 1$; equality holds at $n = 1$, while for equal-diagonal $n > 1$, $A$ is a positive scalar multiple of $J_n$ and the bound is strict because $\|T_n(J_n)\| \le \|T_n(J_n)\|_F = \sqrt{n(n+1)/2} < n = \|J_n\|$). Our proof is completely self-contained, deriving both the $p = 2^m$ non-commutative Hölder inequality and the $S_{2^m}$ matrix Riesz inequality from elementary Cauchy–Schwarz (giving an explicit constant refining the $O(1 + \ln r_{\mathrm{eff}})$ order implicit in Oswald & Zhou 2015, Theorem 4).

- **Theorem 2 (Complete Refutation of Conjecture 4.1 and Sharp Minimax Transition).** Conjecture 4.1 is **false** for every pair of constants $C_1, C_2 > 0$, for both symmetric PSD and strictly positive definite ($A \succ 0$) equal-diagonal matrices, and in fact fails for every threshold $\tau_0(n) = o(n)$ (including $\tau_0(n) = C_1 \log^2 n$, $\tau_0(n) = \sqrt{n}$, and $\tau_0(n) = n^{1-\alpha}$ for any $\alpha \in (0, 1)$). Specifically:
  - *(Purely rational family, lifting the Oswald 1994 / Oswald–Zhou 2015 seed)* For every $n \ge 2$, every integer $1 \le r \le n/2$ (with $m = \lfloor n/r \rfloor \ge 2$, $h = \lfloor m/2 \rfloor \ge 1$, $s = n - mr$), and every $\varepsilon \in [0, 1)$ (with $A^{(\mathrm{rat})}_{m,r,s,\varepsilon} \in \mathbb{Q}^{n \times n}$ whenever $\varepsilon \in [0, 1) \cap \mathbb{Q}$), the explicit matrix $A^{(\mathrm{rat})}_{m,r,s,\varepsilon}$ is symmetric PSD (strictly PD when $\varepsilon > 0$ or $r = 1$), has all diagonal entries equal to $1$, satisfies $\tau(A) = (1-\varepsilon)r\|M_m\| + \varepsilon \in [(1-\varepsilon)r + \varepsilon,\; (1-\varepsilon)r(1 + \frac{\pi}{4}) + \varepsilon]$, and obeys
    $$\frac{\|\Gamma(A^{(\mathrm{rat})}_{m,r,s,0})\|}{\|A^{(\mathrm{rat})}_{m,r,s,0}\|} \ge \frac{1}{4 + \pi}\big(\ln(2h + 1) - 1\big).$$
  - *(Exact circulant projection family, lifting the Zhou 2016 modulated half-band seed — sharp fixed-$r$ PSD constant $\frac{1}{2\pi}$)* For every $n \ge 6$ and $1 \le r \le n/6$ (with $\ell = \lfloor(\lfloor n/r \rfloor - 2)/4\rfloor \ge 1$, $m = 4\ell + 2$, $s = n - mr$), the exact half-band projection family $A^{(\mathrm{circ})}_{m,r,s,0}$ has all diagonal entries equal to $1$, exact $\tau = 2r$, and satisfies (on the **normalized triangular truncation**)
    $$\frac{\|\Gamma(A^{(\mathrm{circ})}_{m,r,s,0})\|}{\|A^{(\mathrm{circ})}_{m,r,s,0}\|} \ge \frac{1}{2\pi}\ln\!\left(\frac{m}{2}\right) - \frac{1}{\pi}$$
    (while the compressed Hilbert transform $\|Q_m H(B_m) Q_m\|$ has four times that coefficient, $\ge \frac{2}{\pi}\ln(m/2) - \frac{4}{\pi}$).
  Combined with Theorem 1 (using Family A with $r = \lceil \tau \rceil$ for large $n/\tau$, and $J_n$ for the constant lower bound on the remainder of $[1, n]$), across all $n \ge 2$ and $\tau \in [1, n]$:
  $$\sup_{\substack{A \succeq 0,\; A_{ii} = \text{const} > 0 \\ \tau(A) \ge \tau}} \frac{\|\Gamma(A)\|}{\|A\|} = \Theta\!\left(1 + \ln\!\left(\frac{n}{\tau}\right)\right).$$
  Uniform boundedness $\|\Gamma\| \le C_2 \|A\|$ therefore holds **if and only if** $\tau = \Omega(n)$ (bounded effective rank $r_{\mathrm{eff}}(A) = O(1)$), not $\tau \ge C_1 \log^2 n$.

- **Theorem 3 (Upgraded All-$\tau$ C-CD Upper Bound and Large-$\kappa$ Counterexamples Refuting $B_{\mathrm{conj}}$).**
  - *(Part 3A — Upgraded Proposition 3.1 Upper Bound)* For every $n \ge 1$, every $A \succ 0$ with equal diagonal entries (and for $A \succeq 0$, $b \in \mathcal{R}(A)$ with $\kappa$ replaced by $\lambda_{\max}(A)/\lambda_{\min}^+(A)$), and every target relative accuracy $\delta \in (0, 1)$, one cycle of C-CD satisfies
    $$f(x^{k+1}) - f^* \le \left(1 - \frac{1}{\tau \kappa \cdot \min\!\Big\{\frac{n}{\tau},\; \big(1 + \frac{2e}{\ln 3}\ln\frac{n}{\tau}\big)^2,\; \big(2 + \frac{1}{\pi}\ln n\big)^2\Big\}}\right)(f(x^k) - f^*),$$
    yielding cycle count $O\!\left(\tau \kappa \big(1 + \ln(n/\tau)\big)^2 (1 + \log(1/\delta))\right)$ — and hence $O\!\left(n^2 \tau \kappa \big(1 + \ln(n/\tau)\big)^2 (1 + \log(1/\delta))\right)$ operations in Sun & Ye's dense-sweep model — smoothly eliminating the $\log^2 n$ factor as $\tau \to \Theta(n)$.
  - *(Part 3B — Large-$\kappa$ Cycle-Count Lower Bounds Refuting Uniform $B_{\mathrm{conj}}$)* On the strictly positive definite equal-diagonal family $A_\varepsilon = (1-\varepsilon)\operatorname{diag}(B_m \otimes J_r, I_s) + \varepsilon I_n \succ 0$ ($n \ge 6$, $1 \le r \le n/6$, $m = 4\ell + 2$, $\varepsilon \in (0, 1)$, exact $\tau = (1-\varepsilon)2r + \varepsilon$, exact $\kappa = \tau/\varepsilon$):
    1. *(All-$\kappa$ exact 1-cycle and Claim B.1 bound)* For every $\kappa > 1$,
       $$\|\Gamma_\varepsilon^\top A_\varepsilon^{-1} \Gamma_\varepsilon\| \ge \frac{1}{16}\left(1 - \frac{1}{\kappa}\right)^2 \tau \kappa \left(\frac{2}{\pi}\ln\frac{m}{2} - \frac{4}{\pi}\right)_+^2,$$
       and an explicit initial iterate $x^0 \in \mathbb{R}^n$ attains $f(x^1) - f^* = \big(1 - \frac{\|d^0\|_2^2}{(d^0)^\top \Gamma_\varepsilon^\top A_\varepsilon^{-1} \Gamma_\varepsilon d^0}\big)(f(x^0) - f^*)$ matching this bound.
    2. *(Large-$\kappa$ all-$k$-cycles spectral radius and single-trajectory lower bound)* Let $T_\varepsilon = I_n - \Gamma_\varepsilon^{-1} A_\varepsilon$ and $Q_0 = \operatorname{diag}(I_{mr} - P_m \otimes \frac{J_r}{r}, 0_s)$. The matrix $Q_0 \Gamma_0 Q_0 = \frac{1}{2} Q_0 + K$ with $K = \frac{1}{2} Q_0(\Gamma_0 - \Gamma_0^\top)Q_0$ is normal on $\operatorname{im}(Q_0)$, giving the exact fixed-$(m, r, s)$ limit
       $$\lim_{\varepsilon \to 0^+} \tau(A_\varepsilon)\kappa(A_\varepsilon)\big(1 - \rho(T_\varepsilon)^2\big) = \frac{4r^2}{\frac{1}{4} + \|K\|^2} \le \frac{16}{\|Q_m H(B_m) Q_m\|^2} \le \frac{16}{\left(\frac{2}{\pi}\ln\frac{m}{2} - \frac{4}{\pi}\right)^2} \quad (m \ge 18).$$
       Consequently, for every fixed $(m, r, s)$ with $m \ge 18$, every $\delta \in (0, 1]$, and all sufficiently large $\kappa \ge \kappa_0(m, r, s, \delta)$, there exists a single real starting point $x^0 \in \mathbb{R}^n$ such that for **every** cycle count $k \ge 0$,
       $$f(x^k) - f^* \ge (1 - \delta)\left(1 - \frac{16(1 + \delta)}{\tau \kappa \|Q_m H(B_m) Q_m\|^2}\right)^k (f(x^0) - f^*).$$
    Thus, in the large-$\kappa$ regime, taking $\delta = \frac{1}{2}$ (so $\kappa \ge \kappa_0(m, r, s)$ independent of $\gamma$) forces C-CD to require $\Omega\!\left(\tau \kappa \ln^2(n/\tau) \log(1/\gamma)\right)$ cycles for every target relative accuracy $\gamma \in (0, 1/4]$ (and for any $\gamma \in (0, 1)$, choosing $\delta = (1 - \gamma)/2$ yields $\kappa \ge \kappa_0(m, r, s, \gamma)$ and $\Omega(\tau \kappa \ln^2(n/\tau) \log(\frac{1+\gamma}{2\gamma}))$ cycles) — and hence $\Omega\!\left(n^2 \tau \kappa \ln^2(n/\tau) \log(1/\gamma)\right)$ operations for $\gamma \in (0, 1/4]$ under Sun & Ye's conventional dense-sweep cost model (note that a specialized implementation exploiting the block structure of $A_\varepsilon$ could maintain block sums in $O(n + m^2)$ work per sweep). This matches Part 3A up to universal constants in the large-$\kappa$ regime and refutes Sun & Ye's uniform bound $B_{\mathrm{conj}} = O(n^2 \kappa \max\{\tau, C\log^2 n\})$ across the entire intermediate regime $1 \ll \tau \ll n$ (the ratio $\frac{\tau \ln^2(n/\tau)}{\max\{\tau, C\ln^2 n\}}$ diverges as $\Theta(\tau)$ for $1 \ll \tau \ll \ln^2 n$ and as $\Theta(\ln^2(n/\tau))$ for $\ln^2 n \lesssim \tau \ll n$; e.g., at $\tau = \Theta(\log^2 n)$ the dense-sweep complexity reaches $\Theta(n^2 \kappa \log^4 n)$ rather than $O(n^2 \kappa \log^2 n)$, and at $\tau = \Theta(\sqrt{n})$ it reaches $\Theta(n^{2.5} \kappa \log^2 n)$ rather than $O(n^{2.5} \kappa)$).
  - *(Scope remark on small feasible $\kappa$)* The $\ln^2(n/\tau)$ lower bound does **not** hold uniformly over every feasible triple $(n, \tau, \kappa)$: at the minimal feasible condition number $\kappa = \tau / a$ with $a = \frac{n-\tau}{n-1}$ (for $1 < \tau < n$, diagonal normalized to $1$), the trace constraint forces the spectrum $(\tau, a, \dots, a)$, so every such matrix has rank-1 form $A = aI_n + (\tau - a) u u^\top$, satisfying $\|\Gamma\| \le a + (\tau - a) = \tau$ and hence $O(\tau \kappa)$ cycles by Claim B.1 with no $\log^2 n$ factor. Part 3B's large-$\kappa$ quantifier is therefore essential.

---

## 3. Proof of Theorem 1 (Self-Contained Effective-Rank Upper Bound)

For any $X \in \mathbb{R}^{n \times n}$ and integer $p \ge 1$, the Schatten-$p$ norm is $\|X\|_{S_p} := \big(\sum_{i=1}^n \sigma_i(X)^p\big)^{1/p}$, where $\sigma_1(X) \ge \dots \ge \sigma_n(X) \ge 0$ are the singular values of $X$. When $p = 2k$ is even, $\|X\|_{S_{2k}}^{2k} = \operatorname{tr}\big((X^\top X)^k\big)$. Recall that $\|\cdot\|_{S_p}$ is a norm on $\mathbb{R}^{n \times n}$ (in particular satisfying the triangle inequality; see Bhatia, *Matrix Analysis*, Ch. IV), and $\|X\| = \sigma_1(X) \le \|X\|_{S_p}$ for every $p \ge 1$.

### Lemma 1 (Self-Contained Non-Commutative Hölder Inequality for $p = 2^m$)

*For every integer $m \ge 1$ and all matrices $B_1, \dots, B_{2^m} \in \mathbb{R}^{n \times n}$,*
$$\big|\operatorname{tr}(B_1 B_2 \cdots B_{2^m})\big| \le \prod_{r=1}^{2^m} \|B_r\|_{S_{2^m}}.$$

**Proof.** We proceed by induction on $m \ge 1$.

*Base case ($m = 1$, $2^1 = 2$).* By the Cauchy–Schwarz inequality for the Frobenius inner product $\langle U, V \rangle_F = \operatorname{tr}(U^\top V)$,
$$|\operatorname{tr}(B_1 B_2)| = |\langle B_1^\top, B_2 \rangle_F| \le \|B_1^\top\|_F \|B_2\|_F = \|B_1\|_{S_2} \|B_2\|_{S_2}.$$

*Inductive step ($m \to m + 1$).* Assume the inequality holds for all $2^m$-tuples of $n \times n$ matrices. First, for any two matrices $X, Y \in \mathbb{R}^{n \times n}$, by cyclic invariance of trace,
$$\|X Y\|_{S_{2^m}}^{2^m} = \operatorname{tr}\!\big((Y^\top X^\top X Y)^{2^{m-1}}\big) = \operatorname{tr}\!\big(\underbrace{(X^\top X)(Y Y^\top) \cdots (X^\top X)(Y Y^\top)}_{2^m\text{ factors}}\big).$$
Applying the induction hypothesis to these $2^m$ factors ($2^{m-1}$ copies of $X^\top X$ and $2^{m-1}$ copies of $Y Y^\top$) yields
$$\|X Y\|_{S_{2^m}}^{2^m} \le \|X^\top X\|_{S_{2^m}}^{2^{m-1}} \|Y Y^\top\|_{S_{2^m}}^{2^{m-1}} = \|X\|_{S_{2^{m+1}}}^{2^m} \|Y\|_{S_{2^{m+1}}}^{2^m},$$
where we used $\|X^\top X\|_{S_{2^m}}^{2^m} = \operatorname{tr}((X^\top X)^{2^m}) = \|X\|_{S_{2^{m+1}}}^{2^{m+1}}$ and similarly $\|Y Y^\top\|_{S_{2^m}} = \|Y\|_{S_{2^{m+1}}}^2$. Taking $2^m$-th roots gives $\|X Y\|_{S_{2^m}} \le \|X\|_{S_{2^{m+1}}} \|Y\|_{S_{2^{m+1}}}$.

Now let $B_1, \dots, B_{2^{m+1}} \in \mathbb{R}^{n \times n}$ and pair adjacent matrices as $C_j := B_{2j-1} B_{2j}$ for $j = 1, \dots, 2^m$. Applying the induction hypothesis to $C_1, \dots, C_{2^m}$ and then the two-factor bound to each $C_j$,
$$|\operatorname{tr}(B_1 \cdots B_{2^{m+1}})| = |\operatorname{tr}(C_1 \cdots C_{2^m})| \le \prod_{j=1}^{2^m} \|B_{2j-1} B_{2j}\|_{S_{2^m}} \le \prod_{r=1}^{2^{m+1}} \|B_r\|_{S_{2^{m+1}}}. \quad \square$$

### Lemma 2 (Matrix Riesz Inequality for Skew-Symmetric Triangular Hilbert Transform on $S_{2^m}$)

*Let $Y \in \mathbb{R}^{n \times n}$ be any real symmetric matrix with zero diagonal ($Y = L + L^\top$, where $L$ is strictly lower triangular), and let $H := L - L^\top$ be its skew-symmetric triangular Hilbert transform. Then for every integer $m \ge 1$ and $p = 2^m$,*
$$\|H\|_{S_p} \le \frac{p}{\ln 3} \|Y\|_{S_p}.$$

**Proof.** If $Y = 0$, then $L = 0$ and $H = 0$, so the bound holds trivially. Assume $Y \neq 0$. Since $Y + H = 2L$ is strictly lower triangular, $(Y + H)^p$ is strictly lower triangular and therefore has zero trace:
$$0 = \operatorname{tr}\!\big((Y + H)^p\big) = \sum_{j=0}^p \sum_{\substack{w \in \{Y, H\}^p \\ \#_Y(w) = j}} \operatorname{tr}(w),$$
where $\#_Y(w)$ is the number of occurrences of $Y$ in the length-$p$ matrix product $w = B_1 \cdots B_p$.

1. *The $j = 0$ term.* Since $H^\top = -H$, the matrix $i H$ is Hermitian, so its eigenvalues are real and occur in $\pm \sigma$ pairs (plus zeros), while the eigenvalues of $H$ are $\pm i \sigma$ with $|\sigma|$ running over the singular values $\sigma_1(H), \dots, \sigma_n(H)$. Since $p = 2k$ ($k = 2^{m-1}$), each eigenvalue satisfies $(\pm i \sigma)^p = (-1)^k \sigma^p$, and hence
   $$\operatorname{tr}(H^p) = (-1)^k \sum_{r=1}^n \sigma_r(H)^p = (-1)^k \|H\|_{S_p}^p, \qquad |\operatorname{tr}(H^p)| = \|H\|_{S_p}^p.$$

2. *Cancellation of all odd-$j$ terms.* For any word $w = B_1 \cdots B_p$ with $\#_Y(w) = j$, let $w^{\mathrm{rev}} := B_p \cdots B_1$ (which also has $\#_Y(w^{\mathrm{rev}}) = j$). Since $Y^\top = Y$ and $H^\top = -H$, we have $w^\top = (-1)^{p - j} w^{\mathrm{rev}} = (-1)^j w^{\mathrm{rev}}$ (as $p$ is even). Thus $\operatorname{tr}(w) = \operatorname{tr}(w^\top) = (-1)^j \operatorname{tr}(w^{\mathrm{rev}})$. Whenever $j$ is odd, $\operatorname{tr}(w) + \operatorname{tr}(w^{\mathrm{rev}}) = 0$ (and $\operatorname{tr}(w) = 0$ if $w = w^{\mathrm{rev}}$), so the sum of traces over all words with odd $j$ vanishes identically.

3. *Bounding even $j \ge 2$ via Lemma 1.* Moving $\operatorname{tr}(H^p)$ to one side and applying Lemma 1 to each of the $\binom{p}{j}$ words with even $j \in \{2, 4, \dots, p\}$ gives
   $$\|H\|_{S_p}^p = |\operatorname{tr}(H^p)| \le \sum_{\substack{j = 2 \\ j \text{ even}}}^p \binom{p}{j} \|Y\|_{S_p}^j \|H\|_{S_p}^{p - j}.$$
   Let $t := \|H\|_{S_p} / \|Y\|_{S_p} \ge 0$. Dividing both sides by $\|Y\|_{S_p}^p$ yields
   $$t^p \le \sum_{\substack{j = 2 \\ j \text{ even}}}^p \binom{p}{j} t^{p - j} = \frac{(t + 1)^p + (t - 1)^p}{2} - t^p \iff 4 t^p \le (t + 1)^p + (t - 1)^p.$$
   If $t \le 1$, then $t \le 1 < \frac{2}{\ln 3} \le \frac{p}{\ln 3}$ (since $\ln 3 < 2$). If $t > 1$, then $0 < t - 1 < t$, so $(t - 1)^p < t^p$, giving $3 t^p < (t + 1)^p$, i.e., $(1 + 1/t)^p > 3$. Using $\ln(1 + x) \le x$ for $x > 0$,
   $$\frac{p}{t} \ge p \ln\!\left(1 + \frac{1}{t}\right) > \ln 3 \implies t < \frac{p}{\ln 3}. \qquad \square$$

### Proof of Theorem 1

Let $A \in \mathbb{R}^{n \times n}$ be nonzero symmetric PSD with eigenvalues $\lambda_1 \ge \dots \ge \lambda_n \ge 0$, diagonal $D = \operatorname{diag}(A_{11}, \dots, A_{nn})$, strictly lower triangular part $L$, $Y = A - D = L + L^\top$, $H = L - L^\top$, and $R := r_{\mathrm{eff}}(A) = \operatorname{tr}(A) / \|A\| \in [1, n]$.

**Step 1 (Frobenius bound, exact at $R = 1$).** Since $\Gamma = T_n(A)$ retains a subset of the entries of $A$,
$$\|\Gamma\|^2 \le \|\Gamma\|_F^2 \le \|A\|_F^2 = \sum_{i=1}^n \lambda_i^2 \le \lambda_1 \sum_{i=1}^n \lambda_i = \|A\|^2 R,$$
so $\|\Gamma\| \le \sqrt{R}\,\|A\|$.

**Step 2 (Effective-rank Schatten-$2^m$ bound).** Decompose $\Gamma = L + D = \frac{1}{2}(A + D) + \frac{1}{2} H$. Since $A \succeq 0$, every diagonal entry satisfies $0 \le A_{ii} = e_i^\top A e_i \le \|A\|$, so $0 \preceq D \preceq \|A\| I_n$ and hence $0 \preceq \frac{1}{2}(A + D) \preceq \|A\| I_n$, giving $\|\frac{1}{2}(A + D)\| \le \|A\|$.

For every integer $m \ge 1$ and $p = 2^m$, we bound $\|A\|_{S_p}$ and $\|D\|_{S_p}$ by
$$\|A\|_{S_p}^p = \sum_{i=1}^n \lambda_i^p \le \|A\|^{p-1} \sum_{i=1}^n \lambda_i = \|A\|^p R, \qquad \|D\|_{S_p}^p = \sum_{i=1}^n A_{ii}^p \le \|A\|^{p-1} \sum_{i=1}^n A_{ii} = \|A\|^p R.$$
By the triangle inequality for $\|\cdot\|_{S_p}$, $\|Y\|_{S_p} = \|A - D\|_{S_p} \le \|A\|_{S_p} + \|D\|_{S_p} \le 2 \|A\| R^{1/p}$. Combining with Lemma 2,
$$\|\Gamma\| \le \left\|\frac{A + D}{2}\right\| + \frac{1}{2}\|H\| \le \|A\| + \frac{1}{2}\|H\|_{S_p} \le \|A\| + \frac{p}{2\ln 3}\|Y\|_{S_p} \le \left(1 + \frac{p}{\ln 3} R^{1/p}\right)\|A\|.$$

**Step 3 (Optimal choice of $p = 2^m$ and unified bound).** Let $c := \frac{2e}{\ln 3}$.
- *Case $1 \le R \le e^2$:* Define $\phi(R) := 1 + c \ln R - \sqrt{R}$. We have $\phi(1) = 0$ and $\phi'(R) = \frac{c}{R} - \frac{1}{2\sqrt{R}} = \frac{2c - \sqrt{R}}{2R}$. Since $e > 2$ and $\ln 3 < 2$, $2c = \frac{4e}{\ln 3} > 4 > e \ge \sqrt{R}$ for all $R \in [1, e^2]$, so $\phi'(R) > 0$ on $[1, e^2]$ and $\sqrt{R} \le 1 + c \ln R$. By Step 1, $\|\Gamma\| \le \sqrt{R}\,\|A\| \le (1 + c \ln R)\|A\|$.
- *Case $R > e^2$:* Here $\ln R > 2$, so there is a unique integer $m \ge 2$ such that $2^{m-1} < \ln R \le 2^m$. Setting $p = 2^m$ gives $p < 2 \ln R$ and $R^{1/p} = \exp((\ln R)/p) \le e$. By Step 2,
  $$\|\Gamma\| \le \left(1 + \frac{p}{\ln 3} R^{1/p}\right)\|A\| \le \left(1 + \frac{2e}{\ln 3} \ln R\right)\|A\|.$$

Finally, using the elementary rational bounds $e < \sum_{j=0}^7 \frac{1}{j!} + \frac{1}{8!} \cdot \frac{9}{8} < \frac{68}{25}$ and $\ln 3 = 2\sum_{j=0}^\infty \frac{2^{-(2j+1)}}{2j+1} > 2\big(\frac{1}{2} + \frac{1}{24} + \frac{1}{160}\big) = \frac{263}{240}$, we have $c = \frac{2e}{\ln 3} < \frac{2 \cdot 68/25}{263/240} = \frac{6528}{1315} < 5$. Thus $\|\Gamma\| \le \min\{\sqrt{R},\; 1 + \frac{2e}{\ln 3}\ln R\}\|A\| \le (1 + 5\ln R)\|A\|$ for every nonzero $A \succeq 0$. $\square$

---

## 4. Proof of Theorem 2 (Complete Refutation of Conjecture 4.1)

### 4.1 Family A: Purely Rational Counterexample $A^{(\mathrm{rat})}_{m,r,s,\varepsilon}$

For every integer $m \ge 2$, define the symmetric matrix $S_m \in \mathbb{Q}^{m \times m}$ and $M_m \in \mathbb{Q}^{m \times m}$ by
$$(S_m)_{ij} := \begin{cases} \dfrac{(-1)^{(i-j-1)/2}}{i - j} & \text{if } i - j \text{ is odd}, \\ 0 & \text{if } i - j \text{ is even}, \end{cases} \qquad M_m := I_m + \frac{1}{2} S_m.$$
Note that $S_m$ is symmetric: if $i - j = 2k + 1$, then $j - i = -(2k + 1) = 2(-k - 1) + 1$, and $\frac{(-1)^{-k-1}}{-(2k+1)} = \frac{(-1)^k}{2k+1}$. Every diagonal entry of $M_m$ is $1$.

**Lemma 3 (Spectrum and Triangular Truncation of $M_m$).** *For every integer $m \ge 2$:*
1. *$\left(1 - \frac{\pi}{4}\right) I_m \preceq M_m \preceq \left(1 + \frac{\pi}{4}\right) I_m$. In particular, $\frac{1}{5} I_m \prec M_m \prec \frac{9}{5} I_m$, so $M_m \succ 0$ and $1 \le \|M_m\| \le 1 + \frac{\pi}{4} < \frac{9}{5}$.*
2. *Let $h := \lfloor m/2 \rfloor \ge 1$ and define the disjoint-support vectors $u, v \in \{0, +1, -1\}^m$ (using 1-based indices) by*
   $$u_i := \begin{cases} (-1)^{i/2} & \text{if } i = 2p,\; 1 \le p \le h, \\ 0 & \text{otherwise}, \end{cases} \qquad v_j := \begin{cases} (-1)^{(j-1)/2} & \text{if } j = 2q - 1,\; 1 \le q \le h, \\ 0 & \text{otherwise}. \end{cases}$$
   *Then $\|u\|_2^2 = \|v\|_2^2 = h$, $\operatorname{supp}(u) \cap \operatorname{supp}(v) = \emptyset$, and*
   $$u^\top T_m(M_m) v = -\frac{1}{2} \sum_{d=0}^{h-1} \frac{h - d}{2d + 1}.$$
   *Consequently, $|u^\top T_m(M_m) v| / (\|u\|_2 \|v\|_2) = \frac{1}{2} \sum_{d=0}^{h-1} \frac{1 - d/h}{2d + 1} > \frac{1}{4}\big(\ln(2h + 1) - 1\big)$.*

**Proof.**
1. Consider the continuous-symbol Toeplitz matrix $B_m^{\mathrm{cont}} := I_m + \frac{2}{\pi} S_m$. For $i, j \in \{1, \dots, m\}$, direct integration gives
   $$\frac{1}{\pi} \int_{-\pi/2}^{\pi/2} e^{\sqrt{-1}(i - j)\theta}\, d\theta = \begin{cases} 1 & i = j, \\ \dfrac{2 \sin(\frac{\pi}{2}(i - j))}{\pi(i - j)} = \dfrac{2}{\pi}(S_m)_{ij} & i \neq j. \end{cases}$$
   Hence for every $z \in \mathbb{R}^m$,
   $$z^\top B_m^{\mathrm{cont}} z = \frac{1}{\pi} \int_{-\pi/2}^{\pi/2} \left|\sum_{j=1}^m z_j e^{\sqrt{-1} j \theta}\right|^2 d\theta \in \left[0,\; \frac{1}{\pi}\int_{-\pi}^{\pi} \left|\sum_{j=1}^m z_j e^{\sqrt{-1} j \theta}\right|^2 d\theta\right] = \big[0,\; 2\|z\|_2^2\big],$$
   by Parseval's identity. Therefore $0 \preceq I_m + \frac{2}{\pi} S_m \preceq 2 I_m$, i.e., $-\frac{\pi}{2} I_m \preceq S_m \preceq \frac{\pi}{2} I_m$. Scaling by $\frac{1}{2}$ and adding $I_m$ yields $(1 - \frac{\pi}{4}) I_m \preceq M_m \preceq (1 + \frac{\pi}{4}) I_m$. Since $\pi < \frac{16}{5}$, $\frac{\pi}{4} < \frac{4}{5}$, giving $\frac{1}{5} I_m \prec M_m \prec \frac{9}{5} I_m$. Also $\|M_m\| \ge e_1^\top M_m e_1 = 1$.

2. Because $u$ is supported on even indices $i = 2p$ ($1 \le p \le h$) and $v$ on odd indices $j = 2q - 1$ ($1 \le q \le h$), every pair $(i, j)$ with $u_i v_j \neq 0$ has $i \neq j$ and satisfies $i > j \iff 2p > 2q - 1 \iff p \ge q$. For $p \ge q$, $i - j = 2(p - q) + 1$ is odd, so $(M_m)_{2p, 2q-1} = \frac{(-1)^{p - q}}{2(2(p - q) + 1)}$, while $u_{2p} v_{2q-1} = (-1)^p (-1)^{q - 1} = -(-1)^{p - q}$. Every term has the identical sign:
   $$u^\top T_m(M_m) v = \sum_{p=1}^h \sum_{q=1}^p \frac{-1}{2(2(p - q) + 1)} = -\frac{1}{2} \sum_{d=0}^{h-1} \frac{h - d}{2d + 1},$$
   setting $d = p - q$. Dividing by $\|u\|_2 \|v\|_2 = h$ gives $\frac{1}{2}\sum_{d=0}^{h-1} \frac{1 - d/h}{2d + 1}$. Since $t \mapsto (2t + 1)^{-1}$ is strictly decreasing on $[0, \infty)$,
   $$\sum_{d=0}^{h-1} \frac{1}{2d + 1} > \int_0^h \frac{dt}{2t + 1} = \frac{1}{2}\ln(2h + 1), \qquad \frac{1}{h}\sum_{d=0}^{h-1}\frac{d}{2d + 1} < \frac{1}{h}\sum_{d=0}^{h-1}\frac{1}{2} = \frac{1}{2},$$
   yielding $\frac{1}{2}\sum_{d=0}^{h-1}\frac{1 - d/h}{2d + 1} > \frac{1}{4}(\ln(2h + 1) - 1)$. $\square$

Now let $n \ge 2$ and let $1 \le r \le n/2$ be any integer. Set $m := \lfloor n/r \rfloor \ge 2$, $h := \lfloor m/2 \rfloor \ge 1$, $s := n - mr \ge 0$, and $J_r := \mathbf{1}_r \mathbf{1}_r^\top \in \mathbb{Q}^{r \times r}$. For any $\varepsilon \in [0, 1)$, define
$$A^{(\mathrm{rat})}_{m,r,s,\varepsilon} := (1 - \varepsilon)\operatorname{diag}(M_m \otimes J_r,\; I_s) + \varepsilon I_n,$$
which belongs to $\mathbb{Q}^{n \times n}$ whenever $\varepsilon \in [0, 1) \cap \mathbb{Q}$.

**Proof of Theorem 2 (Family A).**
- *PSD / PD and equal diagonals:* Since $M_m \succ 0$ and $J_r \succeq 0$, $M_m \otimes J_r \succeq 0$, so $A := A^{(\mathrm{rat})}_{m,r,s,\varepsilon} \succeq 0$, and $A \succ 0$ whenever $\varepsilon > 0$ (with $\lambda_{\min}(A) = \varepsilon$ for $r \ge 2$) or $r = 1$ (with $\lambda_{\min}(A) > \frac{1}{5}$). Every diagonal entry of $M_m \otimes J_r$ is $1 \cdot 1 = 1$ and every diagonal entry of $I_s$ is $1$, so $A_{ii} = (1 - \varepsilon) + \varepsilon = 1$ for all $i = 1, \dots, n$, and $\lambda_{\mathrm{avg}}(A) = 1$.
- *Exact norm and $\tau(A)$:* The eigenvalues of $M_m \otimes J_r$ are $0$ (multiplicity $m(r - 1)$) and $r \lambda_j(M_m)$ ($j = 1, \dots, m$). Since $r \|M_m\| \ge r \ge 1$, the top eigenvalue of $\operatorname{diag}(M_m \otimes J_r, I_s)$ is $r \|M_m\|$, so
  $$\tau(A) = \|A\| = (1 - \varepsilon) r \|M_m\| + \varepsilon \in \Big[(1 - \varepsilon)r + \varepsilon,\;\; (1 - \varepsilon)r\big(1 + \tfrac{\pi}{4}\big) + \varepsilon\Big].$$
- *Lower bound on $\|\Gamma(A)\| / \|A\|$:* Define $\tilde u := (u \otimes \mathbf{1}_r, 0_s)^\top \in \mathbb{Q}^n$ and $\tilde v := (v \otimes \mathbf{1}_r, 0_s)^\top \in \mathbb{Q}^n$, with $\|\tilde u\|_2 = \|\tilde v\|_2 = \sqrt{h r}$. Write the block structure of $\Gamma(A) = T_n(A)$:
  $$\Gamma(A) = (1 - \varepsilon)\operatorname{diag}\!\Big(T_{\mathrm{strict}}(M_m) \otimes J_r + I_m \otimes T_r(J_r),\;\; I_s\Big) + \varepsilon I_n,$$
  where $T_{\mathrm{strict}}(M_m) := T_m(M_m) - I_m$ is the strictly lower triangular part of $M_m$. Because $\operatorname{supp}(u) \cap \operatorname{supp}(v) = \emptyset$, the diagonal-block term $I_m \otimes T_r(J_r)$ and the $\varepsilon I_n$ perturbation contribute **identically zero** to $\tilde u^\top \Gamma(A) \tilde v$:
  $$\tilde u^\top \Gamma(A) \tilde v = (1 - \varepsilon) \big(u^\top T_{\mathrm{strict}}(M_m) v\big) (\mathbf{1}_r^\top J_r \mathbf{1}_r) = (1 - \varepsilon) r^2 \, \big(u^\top T_m(M_m) v\big).$$
  Dividing by $\|\tilde u\|_2 \|\tilde v\|_2 = h r$ and applying Lemma 3(2),
  $$\|\Gamma(A)\| \ge \frac{|\tilde u^\top \Gamma(A) \tilde v|}{h r} = (1 - \varepsilon) \frac{r}{2} \sum_{d=0}^{h-1} \frac{1 - d/h}{2d + 1} > (1 - \varepsilon) \frac{r}{4}\big(\ln(2h + 1) - 1\big).$$
  At $\varepsilon = 0$, $\|A\| = r \|M_m\| \le r(1 + \frac{\pi}{4})$, so $r$ cancels identically:
  $$\frac{\|\Gamma(A^{(\mathrm{rat})}_{m,r,s,0})\|}{\|A^{(\mathrm{rat})}_{m,r,s,0}\|} > \frac{1}{4 + \pi}\big(\ln(2h + 1) - 1\big).$$
  For any strictly PD choice $\varepsilon \in (0, \frac{1}{2})$, $\|A\| \le (1-\varepsilon) r(1 + \frac{\pi}{4}) + \varepsilon \le (1 - \varepsilon) r \cdot \frac{14}{5}$ (or for $\varepsilon \le \frac{1}{10}$, $\frac{(1-\varepsilon)r}{\|A\|} \ge \frac{9}{20}$), yielding the identical $\Omega(\ln(2h + 1))$ divergence.

- *Refutation of Sun & Ye Conjecture 4.1 and full minimax lower bound:* Fix any constants $C_1, C_2 > 0$ and any prescribed threshold function $\tau_0(n)$ with $1 \le \tau_0(n) = o(n)$ (in particular, $\tau_0(n) = C_1 \ln^2 n$, or $\tau_0(n) = n^{1-\alpha}$ for any $\alpha \in (0, 1)$). For all sufficiently large $n$ (so that $\tau_0(n) \le n/2$), take $r(n) := \lceil \tau_0(n) \rceil$ (at $\varepsilon = 0$; or $r(n) := \lceil \frac{\tau_0(n) - \varepsilon}{1 - \varepsilon} \rceil$ for any fixed $\varepsilon \in (0, \frac{1}{2})$). Then $\tau(A) \ge \tau_0(n)$ while $h(n) = \lfloor \lfloor n/r(n) \rfloor / 2 \rfloor \to \infty$, whence $\|\Gamma(A)\| / \|A\| \to \infty$ and exceeds $C_2$ for all sufficiently large $n$. To complete the minimax bound $\sup_{\tau(A) \ge \tau} \|\Gamma(A)\|/\|A\| = \Theta(1 + \ln(n/\tau))$ across **all** $n \ge 2$ and $\tau \in [1, n]$:
  - if $n/\tau \ge 16$, then $r := \lceil \tau \rceil \le 2\tau$ satisfies $m = \lfloor n/r \rfloor \ge \lfloor n/(2\tau) \rfloor \ge 8$ and $h = \lfloor m/2 \rfloor \ge 4$, so $2h + 1 \ge m \ge \frac{n}{3\tau}$ and Family A ($\varepsilon = 0$) gives $\tau(A) \ge r \ge \tau$ with $\|\Gamma(A)\|/\|A\| > \frac{1}{4+\pi}(\ln(2h+1) - 1) = \Omega(1 + \ln(n/\tau))$;
  - if $1 \le n/\tau < 16$, the rank-$1$ equal-diagonal matrix $A = J_n$ satisfies $\tau(J_n) = n \ge \tau$ and $\|\Gamma(J_n)\|/\|J_n\| \ge \frac{\mathbf{1}_n^\top \Gamma(J_n) \mathbf{1}_n}{n^2} = \frac{n+1}{2n} > \frac{1}{2} = \Omega(1 + \ln(n/\tau))$.
  Combined with Theorem 1, this completes the uniform minimax characterization on $[1, n]$. $\square$

### 4.2 Family B: Exact Circulant Half-Band Projection $A^{(\mathrm{circ})}_{m,r,s,\varepsilon}$ (Sharp Constant $\frac{1}{2\pi}$)

For any integer $\ell \ge 1$, set $q := 2\ell + 1$ (odd) and $m := 2q = 4\ell + 2$. Let $\Omega := \{-\ell, \dots, 0, \dots, \ell\} \subset \mathbb{Z}/m\mathbb{Z}$ ($|\Omega| = q$) and define the real orthogonal projection $P_m \in \mathbb{R}^{m \times m}$ onto the Fourier modes in $\Omega$, and $B_m := 2 P_m$, $Q_m := I_m - P_m$:
$$(B_m)_{jk} := \frac{2}{m} \sum_{\omega = -\ell}^{\ell} e^{\frac{2\pi \sqrt{-1}}{m} \omega (j - k)} = \begin{cases} 1 & j = k, \\ 0 & j \neq k,\; j - k \text{ even}, \\ \dfrac{2(-1)^{(j - k - 1)/2}}{m \sin\!\left(\frac{\pi(j - k)}{m}\right)} & j - k \text{ odd}, \end{cases}$$
for $j, k \in \{0, 1, \dots, m - 1\}$.

**Lemma 4 (Exact Spectral Projection and Optimal Rayleigh Quotient on $\ker(B_m)$).** *For every integer $\ell \ge 1$ and $m = 4\ell + 2$:*
1. *$B_m$ is real symmetric with all diagonal entries equal to $1$, satisfies $B_m^2 = 2 B_m$, and has eigenvalues $2$ (multiplicity $q = m/2$, eigenspace $\operatorname{im}(P_m)$) and $0$ (multiplicity $q = m/2$, eigenspace $\operatorname{im}(Q_m)$).*
2. *Define $\theta := \frac{2\pi(\ell + 1)}{m} = \frac{\pi}{2} + \frac{\pi}{m}$ and the vectors $w_c, w_s \in \mathbb{R}^m$ by*
   $$(w_c)_j := \sqrt{\frac{2}{m}} \cos(j \theta), \qquad (w_s)_j := \sqrt{\frac{2}{m}} \sin(j \theta) \qquad (j = 0, \dots, m - 1).$$
   *Then $w_c, w_s \in \operatorname{im}(Q_m) = \ker(B_m)$ are orthonormal ($\|w_c\|_2 = \|w_s\|_2 = 1$, $w_c^\top w_s = 0$), and for $H(B_m) := T_{\mathrm{strict}}(B_m) - T_{\mathrm{strict}}(B_m)^\top$,*
   $$\|Q_m H(B_m) Q_m\| \ge w_s^\top H(B_m) w_c = \frac{4}{m^2} \sum_{\substack{1 \le d < m/2 \\ d \text{ odd}}} (m - 2d) \cot\!\left(\frac{\pi d}{m}\right) \ge \frac{2}{\pi} \ln\!\left(\frac{m}{2}\right) - \frac{4}{\pi}.$$
   *Moreover, for every $\ell \ge 1$, $w_s^\top H(B_m) w_c > 0$ (at $\ell = 1$, $m = 6$, $w_s^\top H(B_6) w_c = \frac{4\sqrt{3}}{9}$).*

**Proof.**
1. The Dirichlet kernel identity $\sum_{\omega = -\ell}^{\ell} e^{\sqrt{-1} \omega \varphi} = \frac{\sin((2\ell + 1)\varphi/2)}{\sin(\varphi/2)}$ at $\varphi = \frac{2\pi(j - k)}{m}$ gives $\frac{2\ell + 1}{2}\varphi = \frac{\pi}{2}(j - k)$ since $m = 2(2\ell + 1)$, yielding the closed form above. Because the discrete Fourier vectors $e_\omega(j) = m^{-1/2} e^{\frac{2\pi\sqrt{-1}}{m}\omega j}$ ($\omega \in \mathbb{Z}/m\mathbb{Z}$) form an orthonormal basis of $\mathbb{C}^m$ and $\Omega = -\Omega \pmod m$, $P_m = \sum_{\omega \in \Omega} e_\omega e_\omega^*$ is a real symmetric orthogonal projection of rank $q = m/2$, so $B_m = 2 P_m$ satisfies $B_m^2 = 2 B_m$ with $(B_m)_{jj} = \frac{2q}{m} = 1$.

2. Since $\ell + 1 \notin \Omega$ and $-(\ell + 1) \equiv 3\ell + 1 \notin \Omega$ (as $0 < \ell + 1 < m/2$), we have $w_c, w_s \in \operatorname{span}_{\mathbb{C}}\{e_{\ell+1}, e_{-(\ell+1)}\} \cap \mathbb{R}^m \subseteq \operatorname{im}(Q_m)$. Furthermore, $2(\ell + 1) = 2\ell + 2 \in (0, 4\ell + 2)$ is not a multiple of $m$ for any $\ell \ge 1$, so $\sum_{j=0}^{m-1} e^{\sqrt{-1}\cdot 2 j \theta} = 0$, which immediately implies $\|w_c\|_2^2 = \|w_s\|_2^2 = 1$ and $w_c^\top w_s = 0$.

   Using skew-symmetry of $H(B_m)$ and the sine subtraction identity $\sin(j\theta)\cos(k\theta) - \cos(j\theta)\sin(k\theta) = \sin((j - k)\theta)$,
   $$w_s^\top H(B_m) w_c = \frac{2}{m} \sum_{0 \le k < j \le m - 1} (B_m)_{jk} \sin\!\big((j - k)\theta\big) = \frac{2}{m} \sum_{\substack{1 \le d \le m - 1 \\ d \text{ odd}}} (m - d) (B_m)_{d, 0} \sin(d\theta).$$
   For odd $d = 2s + 1$, $\sin(d\theta) = \sin\!\big((2s + 1)\frac{\pi}{2} + \frac{\pi d}{m}\big) = (-1)^s \cos\!\left(\frac{\pi d}{m}\right)$, so the $(-1)^s$ factors cancel:
   $$(B_m)_{d, 0} \sin(d\theta) = \frac{2(-1)^s}{m \sin(\pi d / m)} \cdot (-1)^s \cos\!\left(\frac{\pi d}{m}\right) = \frac{2}{m} \cot\!\left(\frac{\pi d}{m}\right).$$
   Since $m = 4\ell + 2$ is even, $d \mapsto m - d$ pairs odd $d \in \{1, 3, \dots, 2\ell - 1\}$ with odd $m - d \in \{2\ell + 3, \dots, m - 1\}$ (while at $d = m/2 = 2\ell + 1$, $\cot(\pi/2) = 0$). Using $\cot(\pi - x) = -\cot x$,
   $$w_s^\top H(B_m) w_c = \frac{4}{m^2} \sum_{\substack{1 \le d < m/2 \\ d \text{ odd}}} (m - 2d) \cot\!\left(\frac{\pi d}{m}\right).$$
   Every term is strictly positive since $m - 2d > 0$ and $\pi d / m \in (0, \pi/2)$. For all $x \in (0, \pi/2]$, $\sin x \le x$ and concavity of $\cos$ on $[0, \pi/2]$ gives $\cos x \ge 1 - \frac{2x}{\pi}$, whence $\cot x \ge \frac{1}{x} - \frac{2}{\pi}$. Applying this at $x = \frac{\pi d}{m}$:
   $$(m - 2d) \cot\!\left(\frac{\pi d}{m}\right) \ge (m - 2d)\left(\frac{m}{\pi d} - \frac{2}{\pi}\right) = \frac{m^2}{\pi d}\left(1 - \frac{2d}{m}\right)^2.$$
   Summing over $d = 2s + 1$ ($s = 0, \dots, \ell - 1$) and noting $\sum_{s=0}^{\ell-1} (2s + 1) = \ell^2$ and $m = 4\ell + 2 > 4\ell$:
   $$w_s^\top H(B_m) w_c \ge \frac{4}{\pi}\left(\sum_{s=0}^{\ell-1} \frac{1}{2s + 1} - \frac{4\ell}{m} + \frac{4\ell^2}{m^2}\right) > \frac{4}{\pi}\left(\frac{1}{2}\ln(2\ell + 1) - 1\right) = \frac{2}{\pi}\ln\!\left(\frac{m}{2}\right) - \frac{4}{\pi},$$
   because $\sum_{s=0}^{\ell-1} \frac{1}{2s+1} > \int_0^\ell \frac{dt}{2t+1} = \frac{1}{2}\ln(2\ell+1) = \frac{1}{2}\ln(m/2)$ and $\frac{4\ell}{m} - \frac{4\ell^2}{m^2} = \frac{4\ell(m - \ell)}{m^2} < \frac{4\ell}{m} < 1$. $\square$

**Proof of Theorem 2 (Family B — Sharp Constant $\frac{1}{2\pi}$).** For $n \ge 6$ and $1 \le r \le n/6$, let $\ell = \lfloor(\lfloor n/r \rfloor - 2)/4\rfloor \ge 1$, $m = 4\ell + 2$, $s = n - mr \ge 0$, and $A^{(\mathrm{circ})}_{m,r,s,0} := \operatorname{diag}(B_m \otimes J_r, I_s)$. Its diagonals are all $1$, its norm is $\|A^{(\mathrm{circ})}_{m,r,s,0}\| = 2r = \tau$, and on the unit vectors $\tilde w_s = (w_s \otimes \mathbf{1}_r/\sqrt{r}, 0_s)^\top$ and $\tilde w_c = (w_c \otimes \mathbf{1}_r/\sqrt{r}, 0_s)^\top$:
Since $w_s \perp w_c$ and $B_m w_c = 0$, we have $\tilde w_s^\top \operatorname{diag}(I_m \otimes T_r(J_r), I_s) \tilde w_c = (w_s^\top w_c)(\mathbf{1}_r^\top T_r(J_r) \mathbf{1}_r / r) = 0$ and $w_s^\top T_{\mathrm{strict}}(B_m) w_c = \frac{1}{2} w_s^\top (B_m - I_m + H(B_m)) w_c = \frac{1}{2} w_s^\top H(B_m) w_c$, so
$$\frac{\|\Gamma(A^{(\mathrm{circ})}_{m,r,s,0})\|}{\|A^{(\mathrm{circ})}_{m,r,s,0}\|} \ge \frac{\tilde w_s^\top \Gamma(A^{(\mathrm{circ})}_{m,r,s,0}) \tilde w_c}{2r} = \frac{r \cdot \frac{1}{2} w_s^\top H(B_m) w_c}{2r} = \frac{1}{4} w_s^\top H(B_m) w_c \ge \frac{1}{2\pi}\ln\!\left(\frac{m}{2}\right) - \frac{1}{\pi}. \qquad \square$$

*(Remark on sharpness of $\frac{1}{2\pi}$: for any $A \succeq 0$, shifting to $A_0 = A - \frac{\|A\|}{2} I_n$ gives $\|A_0\| \le \frac{1}{2}\|A\|$ and $H(A) = H(A_0)$, so Angelos–Cowen–Narayan (1992) / Mathias (1993) give $\|T_n(A)\| = \|\frac{1}{2}(A+D) + \frac{1}{2} H(A_0)\| \le \frac{1}{2\pi}\ln n + O(1)$ relative to $\|A\|$. Thus Family B matches the exact asymptotic leading constant $\frac{1}{2\pi}$ for dimension growth $n \to \infty$ at fixed $r$ on the normalized triangular truncation $\|\Gamma(A)\|/\|A\|$, while Theorem 1 and Theorem 2 together give order-sharp bounds uniformly in the effective rank $n/\tau$. As noted in Section 1, the seed $B_m$ is unitarily diagonally conjugate to $I_m + S$ for the sign matrix $S$ of Zhou (2016, Lemma 4 and Example 1) via $D_{jj} = i^j$.)*

---

## 5. Proof of Theorem 3 (Tight C-CD Complexity and Refutation of $B_{\mathrm{conj}}$)

### 5.1 Proof of Part 3A (Upgraded Proposition 3.1 Upper Bound)

Assume without loss of generality $b = 0$ (so $x^* = 0$, $f^* = 0$, and $f(x) = x^\top A x$). Suppose first $A \succ 0$ with equal diagonal entries $A_{11} = \dots = A_{nn} = d > 0$, so $D_A = d I_n$. In one cycle $w^0 = x^k \to w^1 \to \dots \to w^n = x^{k+1}$ of exact cyclic coordinate minimization along $e_1, \dots, e_n$, letting $d^k := x^k - x^{k+1}$, exact line minimization along coordinate $i$ gives $e_i^\top A w^i = 0$ and $d^k_i = \frac{1}{A_{ii}} e_i^\top A w^{i-1}$, hence:
- *Exact recursion:* $\Gamma d^k = A x^k$, i.e., $x^{k+1} = (I_n - \Gamma^{-1} A) x^k$.
- *Exact one-cycle decrease:* $f(w^{i-1}) - f(w^i) = A_{ii}(d^k_i)^2$, so summing over $i = 1, \dots, n$ yields $f(x^k) - f(x^{k+1}) = (d^k)^\top D_A d^k = d \|d^k\|_2^2$.
- *Exact cost-to-go:* $f(x^k) = (x^k)^\top A x^k = (d^k)^\top \Gamma^\top A^{-1} \Gamma d^k$.

Dividing gives the **exact** single-cycle identity (valid for every $x^k \neq 0$):
$$\frac{f(x^{k+1}) - f^*}{f(x^k) - f^*} = 1 - \frac{d \|d^k\|_2^2}{(d^k)^\top \Gamma^\top A^{-1} \Gamma d^k} \le 1 - \frac{d}{\|\Gamma^\top A^{-1} \Gamma\|}, \tag{$\star$}$$
with equality attained at any top eigenvector $d^k$ of $\Gamma^\top A^{-1} \Gamma$ (taking $x^k = A^{-1} \Gamma d^k$).

Now $\|\Gamma^\top A^{-1} \Gamma\| \le \|\Gamma\|^2 \|A^{-1}\| = \frac{\|\Gamma\|^2}{\lambda_{\min}(A)}$, and $d = \|A\|/\tau$, $\kappa = \|A\|/\lambda_{\min}(A)$, so
$$\frac{\|\Gamma^\top A^{-1} \Gamma\|}{d} \le \frac{\|\Gamma\|^2}{d \lambda_{\min}(A)} = \tau \kappa \left(\frac{\|\Gamma\|}{\|A\|}\right)^2.$$
Substituting Theorem 1 ($\|\Gamma\|/\|A\| \le \min\{\sqrt{n/\tau},\; 1 + \frac{2e}{\ln 3}\ln(n/\tau)\}$) together with the Angelos–Cowen–Narayan (1992) bound $2 + \frac{1}{\pi}\ln n$ immediately yields Part 3A. (When $A \succeq 0$ is singular with $b \in \mathcal{R}(A)$, replacing $A^{-1}$ by the Moore–Penrose pseudoinverse $A^\dagger$ and $\lambda_{\min}(A)$ by the smallest positive eigenvalue $\lambda_{\min}^+(A)$ gives the exact same contraction factor, exactly as in Sun & Ye `arXiv:1604.07130v2` Appendix A.) Since each cycle costs $O(n^2)$ arithmetic operations in Sun & Ye's conventional dense-sweep cost model, reaching relative accuracy $\delta \in (0, 1)$ requires $\lceil \tau \kappa \min\{\dots\} \ln(1/\delta) \rceil = O\big(\tau \kappa (1 + \ln(n/\tau))^2 (1 + \log(1/\delta))\big)$ cycles and $O\big(n^2 \tau \kappa (1 + \ln(n/\tau))^2 (1 + \log(1/\delta))\big)$ operations. $\square$

### 5.2 Proof of Part 3B (Matching Lower Bounds Refuting $B_{\mathrm{conj}}$)

Fix integers $n \ge 6$ and $1 \le r \le n/6$, set $\ell := \lfloor(\lfloor n/r \rfloor - 2)/4\rfloor \ge 1$, $m := 4\ell + 2 \ge 6$, $s := n - mr \ge 0$, and let $B_m = 2 P_m$ and $Q_m = I_m - P_m$ be as in Lemma 4. Define the PSD base matrix and orthogonal projections on $\mathbb{R}^n$:
$$A_0 := \operatorname{diag}(B_m \otimes J_r,\; I_s), \qquad P_0 := \operatorname{diag}\!\left(P_m \otimes \frac{J_r}{r},\; I_s\right), \qquad Q_0 := I_n - P_0 = \operatorname{diag}\!\left(I_{mr} - P_m \otimes \frac{J_r}{r},\; 0_s\right).$$
For every $\varepsilon \in (0, 1)$, define
$$A_\varepsilon := (1 - \varepsilon) A_0 + \varepsilon I_n \succ 0, \qquad \Gamma_\varepsilon := T_n(A_\varepsilon) = (1 - \varepsilon)\Gamma_0 + \varepsilon I_n,$$
where $\Gamma_0 := T_n(A_0)$.

**Exact spectral data of $A_\varepsilon$.** Every diagonal entry of $A_\varepsilon$ is $1$, so $\lambda_{\mathrm{avg}}(A_\varepsilon) = 1$. The eigenvalues of $A_0$ are $2r$ (on $\operatorname{im}(P_m) \otimes \mathbb{R}\mathbf{1}_r$), $1$ (on $\{0_{mr}\} \oplus \mathbb{R}^s$ when $s > 0$), and $0$ (on $\operatorname{im}(Q_0) = \ker(A_0)$). Since $2r \ge 2 > 1$, the extreme eigenvalues of $A_\varepsilon$ are **exact**:
$$\tau := \tau(A_\varepsilon) = \lambda_{\max}(A_\varepsilon) = (1 - \varepsilon) 2r + \varepsilon, \qquad \lambda_{\min}(A_\varepsilon) = \varepsilon, \qquad \kappa := \kappa(A_\varepsilon) = \frac{\tau}{\varepsilon} > 1.$$
Note the exact algebraic identities:
$$(1 - \varepsilon) 2r = \tau - \varepsilon = \tau\!\left(1 - \frac{1}{\kappa}\right), \qquad \frac{(1 - \varepsilon)^2 r^2}{4 \varepsilon} = \frac{1}{16}\left(1 - \frac{1}{\kappa}\right)^2 \tau \kappa, \qquad A_\varepsilon^{-1} \succeq \frac{1}{\varepsilon} Q_0. \tag{1}$$

#### Proof of Part 3B(1): Exact All-$\kappa$ Claim B.1 and Single-Cycle Lower Bound

Let $w_c, w_s \in \operatorname{im}(Q_m)$ be the orthonormal vectors of Lemma 4, and set
$$d^0 := \big(w_c \otimes \mathbf{1}_r,\; 0_s\big)^\top \in \operatorname{im}(Q_0), \qquad \tilde w_s := \left(w_s \otimes \frac{\mathbf{1}_r}{\sqrt{r}},\; 0_s\right)^\top \in \operatorname{im}(Q_0).$$
Then $\|d^0\|_2^2 = r$ and $\|\tilde w_s\|_2 = 1$. Since $Q_0 \tilde w_s = \tilde w_s$ and $A_\varepsilon^{-1} \succeq \frac{1}{\varepsilon} Q_0 \succeq \frac{1}{\varepsilon} \tilde w_s \tilde w_s^\top$,
$$(d^0)^\top \Gamma_\varepsilon^\top A_\varepsilon^{-1} \Gamma_\varepsilon d^0 \ge \frac{1}{\varepsilon} (\tilde w_s^\top \Gamma_\varepsilon d^0)^2.$$
Because $w_s \perp w_c$ and $B_m w_c = 0$, the diagonal-block terms $I_m \otimes T_r(J_r)$ and $\varepsilon I_n$ vanish in $\tilde w_s^\top \Gamma_\varepsilon d^0$, leaving
$$\tilde w_s^\top \Gamma_\varepsilon d^0 = (1 - \varepsilon) \big(w_s^\top T_{\mathrm{strict}}(B_m) w_c\big) \left(\frac{\mathbf{1}_r^\top J_r \mathbf{1}_r}{\sqrt{r}}\right) = (1 - \varepsilon) r^{3/2} \cdot \frac{1}{2} w_s^\top H(B_m) w_c.$$
Squaring and dividing by $\varepsilon \|d^0\|_2^2 = \varepsilon r$, and using (1) and Lemma 4:
$$\|\Gamma_\varepsilon^\top A_\varepsilon^{-1} \Gamma_\varepsilon\| \ge \frac{(d^0)^\top \Gamma_\varepsilon^\top A_\varepsilon^{-1} \Gamma_\varepsilon d^0}{\|d^0\|_2^2} \ge \frac{(1 - \varepsilon)^2 r^2}{4 \varepsilon} (w_s^\top H(B_m) w_c)^2 = \frac{1}{16}\left(1 - \frac{1}{\kappa}\right)^2 \tau \kappa \, (w_s^\top H(B_m) w_c)^2.$$
By Lemma 4, $w_s^\top H(B_m) w_c \ge \big(\frac{2}{\pi}\ln\frac{m}{2} - \frac{4}{\pi}\big)_+$. Setting $x^0 := A_\varepsilon^{-1} \Gamma_\varepsilon d^0$ in the exact identity ($\star$) yields the matching non-asymptotic single-cycle lower bound for every $\kappa > 1$.

#### Proof of Part 3B(2): Exact Normality of $Q_0 \Gamma_0 Q_0$, Spectral Radius, and All-$k$-Cycles Lower Bound

Let $T_\varepsilon := I_n - \Gamma_\varepsilon^{-1} A_\varepsilon$ and define the scaled inverse-difference matrix
$$W(\varepsilon) := \varepsilon A_\varepsilon^{-1} \Gamma_\varepsilon.$$
Notice that $T_\varepsilon$ is non-normal for $0 < \varepsilon < 1$ (its first column vanishes while its first row is nonzero, so $0 \in \operatorname{spec}(T_\varepsilon)$), whereas $1 \notin \operatorname{spec}(T_\varepsilon)$ because $A_\varepsilon$ and $\Gamma_\varepsilon$ are invertible; hence $1 - \lambda \in \operatorname{spec}(\Gamma_\varepsilon^{-1} A_\varepsilon)$ is nonzero for every $\lambda \in \operatorname{spec}(T_\varepsilon)$, giving the exact spectral bijection $\lambda \in \operatorname{spec}(T_\varepsilon) \iff 1 - \lambda \in \operatorname{spec}(\Gamma_\varepsilon^{-1} A_\varepsilon) \iff \sigma = \frac{\varepsilon}{1 - \lambda} \in \operatorname{spec}(W(\varepsilon))$ (with every $\sigma \in \operatorname{spec}(W(\varepsilon))$ nonzero for $\varepsilon > 0$).

**Step 1 (Exact rational formula and $\varepsilon \to 0^+$ limit of $W(\varepsilon)$).** Decomposing $A_\varepsilon^{-1}$ across its three eigenspaces (noting $P_1 := \operatorname{diag}(P_m \otimes \frac{J_r}{r}, 0_s)$ has eigenvalue $(1-\varepsilon)2r + \varepsilon$, $P_s := \operatorname{diag}(0_{mr}, I_s)$ has eigenvalue $1$, and $Q_0$ has eigenvalue $\varepsilon$),
$$W(\varepsilon) = \left(Q_0 + \frac{\varepsilon}{(1-\varepsilon)2r + \varepsilon} P_1 + \varepsilon P_s\right)\big((1-\varepsilon)\Gamma_0 + \varepsilon I_n\big). \tag{2}$$
Thus $W(\varepsilon)$ extends analytically to $\varepsilon = 0$ with limit $W(0) = Q_0 \Gamma_0$. Because $Q_0^2 = Q_0$, the nonzero eigenvalues of $W(0) = Q_0 \Gamma_0$ coincide identically with the nonzero eigenvalues of the compression $Q_0 \Gamma_0 Q_0$ restricted to $\operatorname{im}(Q_0)$.

**Step 2 (Exact normality of $Q_0 \Gamma_0 Q_0$).** Since $\Gamma_0 + \Gamma_0^\top = A_0 + I_n$ and $Q_0 A_0 Q_0 = 0$ (as $\operatorname{im}(Q_0) = \ker(A_0)$), the symmetric part of $Q_0 \Gamma_0 Q_0$ is **exact**:
$$\frac{1}{2}\Big(Q_0 \Gamma_0 Q_0 + (Q_0 \Gamma_0 Q_0)^\top\Big) = \frac{1}{2} Q_0 (A_0 + I_n) Q_0 = \frac{1}{2} Q_0.$$
Hence $Q_0 \Gamma_0 Q_0 = \frac{1}{2} Q_0 + K$, where $K := \frac{1}{2} Q_0(\Gamma_0 - \Gamma_0^\top) Q_0$ is real skew-symmetric ($K^\top = -K$) and maps $\operatorname{im}(Q_0)$ into $\operatorname{im}(Q_0)$. Therefore $Q_0 \Gamma_0 Q_0$ is **normal** on $\operatorname{im}(Q_0)$: its eigenvalues are $\frac{1}{2} + \sqrt{-1}\,\omega_j$, where $\sqrt{-1}\,\omega_j$ ($\omega_j \in \mathbb{R}$) are the eigenvalues of $K|_{\operatorname{im}(Q_0)}$. In particular, $W(0)$ has a conjugate pair of eigenvalues
$$\sigma_* := \frac{1}{2} + \sqrt{-1}\,\|K\|, \qquad \overline{\sigma_*} = \frac{1}{2} - \sqrt{-1}\,\|K\|.$$

**Step 3 (Lower bound on $\|K\|$).** For any unit vectors $u, v \in \operatorname{im}(Q_m)$, set $\tilde u := (u \otimes \frac{\mathbf{1}_r}{\sqrt{r}}, 0_s)^\top$ and $\tilde v := (v \otimes \frac{\mathbf{1}_r}{\sqrt{r}}, 0_s)^\top$ in $\operatorname{im}(Q_0)$. Because the skew-symmetric part of $I_m \otimes T_r(J_r)$ vanishes on $\mathbf{1}_r$ (as $\mathbf{1}_r^\top S \mathbf{1}_r = 0$ for every real skew-symmetric $S$),
$$\tilde u^\top K \tilde v = \frac{1}{2}\tilde u^\top (\Gamma_0 - \Gamma_0^\top) \tilde v = \frac{1}{2}\big(u^\top H(B_m) v\big)\left(\frac{\mathbf{1}_r^\top J_r \mathbf{1}_r}{r}\right) = \frac{r}{2} u^\top H(B_m) v.$$
Taking the supremum over unit $u, v \in \operatorname{im}(Q_m)$ and applying Lemma 4 gives $\|K\| \ge \frac{r}{2}\|Q_m H(B_m) Q_m\| \ge \frac{r}{2} w_s^\top H(B_m) w_c > 0$ for every $\ell \ge 1$.

**Step 4 (Spectral radius limit as $\varepsilon \to 0^+$).** Let $q := \operatorname{rank}(Q_0)$ and $T_0 := \lim_{\varepsilon \to 0^+} T_\varepsilon = I_n - \Gamma_0^{-1} A_0$. First, the eigenvalue $\lambda = 1$ of $T_0$ has algebraic multiplicity **exactly** $q$: indeed, if $(T_0 - I_n)^2 x = (\Gamma_0^{-1} A_0)^2 x = 0$, let $y := \Gamma_0^{-1} A_0 x \in \ker(A_0) = \operatorname{im}(Q_0)$; then $Q_0 \Gamma_0 Q_0 y = Q_0 \Gamma_0 y = Q_0 A_0 x = 0$, which forces $y = 0$ (hence $x \in \ker(A_0)$) because $Q_0 \Gamma_0 Q_0 = \frac{1}{2} Q_0 + K$ has all eigenvalues with real part $\frac{1}{2} > 0$ and is therefore invertible on $\operatorname{im}(Q_0)$. Second, every remaining eigenvalue $\lambda_0 \neq 1$ of $T_0$ satisfies $|\lambda_0| < 1$ strictly: if $T_0 x = \lambda_0 x$ with $x \neq 0$ and $\lambda_0 \neq 1$, then $d := (1 - \lambda_0) x = \Gamma_0^{-1} A_0 x \neq 0$ satisfies $A_0 x = \Gamma_0 d$, and since $\Gamma_0 + \Gamma_0^\top - A_0 = I_n$,
$$(1 - |\lambda_0|^2)(x^* A_0 x) = x^* A_0 x - (x - d)^* A_0 (x - d) = d^* \Gamma_0^\top d + d^* \Gamma_0 d - d^* A_0 d = d^*(\Gamma_0 + \Gamma_0^\top - A_0)d = \|d\|_2^2 > 0,$$
forcing $x^* A_0 x > 0$ and $|\lambda_0|^2 = 1 - \frac{\|d\|_2^2}{x^* A_0 x} < 1$.

Now compare the $n$ eigenvalues of $W(\varepsilon)$ as $\varepsilon \to 0^+$: since $W(0) = Q_0 \Gamma_0$ has $q$ nonzero eigenvalues $\sigma_j = \frac{1}{2} + \sqrt{-1}\,\omega_j$ ($\omega_j \in \mathbb{R}$) and $n - q$ zero eigenvalues, continuity of the roots of $\det(\sigma I_n - W(\varepsilon))$ and $\det(\lambda I_n - T_\varepsilon)$ splits the spectrum of $T_\varepsilon$ as $\varepsilon \to 0^+$ into:
- $q$ eigenvalues $\lambda_j(\varepsilon) = 1 - \frac{\varepsilon}{\sigma_j(\varepsilon)} \to 1$ with $\sigma_j(\varepsilon) \to \frac{1}{2} + \sqrt{-1}\,\omega_j$, each satisfying
  $$|\lambda_j(\varepsilon)|^2 = 1 - 2\varepsilon \operatorname{Re}\!\left(\frac{1}{\sigma_j(\varepsilon)}\right) + \frac{\varepsilon^2}{|\sigma_j(\varepsilon)|^2} = 1 - \frac{\varepsilon}{\frac{1}{4} + \omega_j^2} + o(\varepsilon);$$
- $n - q$ eigenvalues converging to the $n - q$ eigenvalues $\lambda_0 \neq 1$ of $T_0$, hence strictly bounded away from $1$ in modulus independently of $\varepsilon$ as $\varepsilon \to 0^+$.

Therefore $\rho(T_\varepsilon) = \max_j |\lambda_j(\varepsilon)|$ is governed for all sufficiently small $\varepsilon > 0$ by the conjugate pair $\sigma_* = \frac{1}{2} \pm \sqrt{-1}\,\|K\|$, giving
$$\lim_{\varepsilon \to 0^+} \frac{1 - \rho(T_\varepsilon)^2}{\varepsilon} = \frac{1}{\frac{1}{4} + \|K\|^2}.$$
Since $\tau(A_\varepsilon) \kappa(A_\varepsilon) = \frac{\tau(A_\varepsilon)^2}{\varepsilon} = \frac{4r^2}{\varepsilon} + O(1)$, multiplying gives the exact limit
$$\lim_{\varepsilon \to 0^+} \tau(A_\varepsilon)\kappa(A_\varepsilon)\big(1 - \rho(T_\varepsilon)^2\big) = \frac{4r^2}{\frac{1}{4} + \|K\|^2} \le \frac{16}{\|Q_m H(B_m) Q_m\|^2} \le \frac{16}{\left(\frac{2}{\pi}\ln\frac{m}{2} - \frac{4}{\pi}\right)^2} \quad (m \ge 18).$$

**Step 5 (Single fixed real starting point for all $k \ge 0$).** Let $z(\varepsilon) \in \mathbb{C}^n$ ($\|z(\varepsilon)\|_2 = 1$) be an eigenvector of $W(\varepsilon)$ for $\sigma(\varepsilon) \to \sigma_* = \frac{1}{2} + \sqrt{-1}\|K\|$ (so $T_\varepsilon z(\varepsilon) = \lambda(\varepsilon) z(\varepsilon)$ with $\lambda(\varepsilon) = |\lambda(\varepsilon)| e^{\sqrt{-1}\phi(\varepsilon)}$). Multiplying $W(\varepsilon) z(\varepsilon) = \sigma(\varepsilon) z(\varepsilon)$ on the left by $P_0 = P_1 + P_s$ in (2) gives $\|P_0 z(\varepsilon)\|_2 = O(\varepsilon)$ (since $\sigma(\varepsilon) \to \sigma_* \neq 0$). Writing $y_\varepsilon := Q_0 z(\varepsilon)$ (so $\|y_\varepsilon\|_2 = 1 - O(\varepsilon^2)$) and multiplying $W(\varepsilon) z(\varepsilon) = \sigma(\varepsilon) z(\varepsilon)$ on the left by $Q_0$ yields
$$Q_0 \Gamma_0 Q_0 y_\varepsilon = \sigma(\varepsilon) y_\varepsilon + O(\varepsilon) \implies K y_\varepsilon = \big(\sigma(\varepsilon) - \tfrac{1}{2}\big) y_\varepsilon + O(\varepsilon).$$
Taking the non-conjugate bilinear product $y_\varepsilon^\top (\cdot)$ and using $y_\varepsilon^\top K y_\varepsilon = 0$ (since $K^\top = -K$) yields
$$\big(\sigma(\varepsilon) - \tfrac{1}{2}\big)(y_\varepsilon^\top y_\varepsilon) = O(\varepsilon) \implies y_\varepsilon^\top y_\varepsilon = O(\varepsilon),$$
because $\sigma(\varepsilon) - \frac{1}{2} \to \sqrt{-1}\|K\| \neq 0$. Expanding $A_\varepsilon = \tau P_1 + P_s + \varepsilon Q_0$, we obtain
$$z(\varepsilon)^* A_\varepsilon z(\varepsilon) = \varepsilon \|y_\varepsilon\|_2^2 + O(\varepsilon^2) = \varepsilon + O(\varepsilon^2), \qquad |z(\varepsilon)^\top A_\varepsilon z(\varepsilon)| = \big|\varepsilon (y_\varepsilon^\top y_\varepsilon) + O(\varepsilon^2)\big| = O(\varepsilon^2),$$
whence the eccentricity $\eta(\varepsilon) := \frac{|z(\varepsilon)^\top A_\varepsilon z(\varepsilon)|}{z(\varepsilon)^* A_\varepsilon z(\varepsilon)} = O(\varepsilon) \to 0$ as $\varepsilon \to 0^+$.

Now rotate $z(\varepsilon) \mapsto \tilde z := e^{\sqrt{-1}\beta} z(\varepsilon)$ with $\beta \in \mathbb{R}$ chosen so that $\operatorname{Re}(\tilde z^\top A_\varepsilon \tilde z) = 0$, and set the **single real initial point** $x^0 := \operatorname{Re}(\tilde z) \in \mathbb{R}^n$. After $k$ cycles of C-CD, $x^k = T_\varepsilon^k x^0 = \operatorname{Re}(\lambda(\varepsilon)^k \tilde z)$. Letting $v_0 := A_\varepsilon^{1/2} \tilde z \in \mathbb{C}^n$, the elementary identity $2\|\operatorname{Re}(e^{\sqrt{-1}\alpha} v_0)\|_2^2 = \|v_0\|_2^2 + \operatorname{Re}(e^{2\sqrt{-1}\alpha} v_0^\top v_0)$ gives, for **every** $k \ge 0$,
$$f(x^k) = |\lambda(\varepsilon)|^{2k} \cdot \frac{\|v_0\|_2^2 + \operatorname{Re}(e^{2\sqrt{-1}k\phi(\varepsilon)} v_0^\top v_0)}{2} \ge |\lambda(\varepsilon)|^{2k} \cdot \frac{1 - \eta(\varepsilon)}{2}\|v_0\|_2^2 = \big(1 - \eta(\varepsilon)\big) |\lambda(\varepsilon)|^{2k} f(x^0).$$
Given any $\delta \in (0, 1]$, choosing $\varepsilon > 0$ sufficiently small (i.e., $\kappa = \tau/\varepsilon$ sufficiently large) ensures both $\eta(\varepsilon) \le \delta$ and $\tau\kappa(1 - |\lambda(\varepsilon)|^2) \le \frac{16(1 + \delta)}{\|Q_m H(B_m) Q_m\|^2}$, yielding
$$f(x^k) - f^* \ge (1 - \delta)\left(1 - \frac{16(1 + \delta)}{\tau \kappa \|Q_m H(B_m) Q_m\|^2}\right)^k (f(x^0) - f^*) \qquad \forall k \ge 0.$$

**Refutation of uniform $B_{\mathrm{conj}}$ (large-$\kappa$, dense-sweep model).** For any scaling $1 \ll \tau(n) \ll n$ (e.g., $\tau(n) = \Theta(\log^2 n)$ or $\tau(n) = \Theta(n^{1-\alpha})$ with $\alpha \in (0, 1)$), $m = \Theta(n/\tau(n)) \to \infty$, so $\|Q_m H(B_m) Q_m\|^2 = \Theta(\ln^2(n/\tau(n)))$ diverges. For each fixed $(m, r, s)$, setting $\delta = \frac{1}{2}$ yields a threshold $\kappa_0(m, r, s)$ (independent of $\gamma$) such that for every $\kappa \ge \kappa_0(m, r, s)$ and every $\gamma \in (0, 1/4]$, reaching $f(x^k) - f^* \le \gamma (f(x^0) - f^*)$ requires $\Omega(\tau \kappa \ln^2(n/\tau) \log(1/\gamma))$ cycles (and for any $\gamma \in (0, 1)$, choosing $\delta = (1-\gamma)/2$ gives $\Omega(\tau \kappa \ln^2(n/\tau)\log(\frac{1+\gamma}{2\gamma}))$ cycles for $\kappa \ge \kappa_0(m, r, s, \gamma)$) — and hence $\Omega(n^2 \tau \kappa \ln^2(n/\tau) \log(1/\gamma))$ arithmetic operations for $\gamma \in (0, 1/4]$ under Sun & Ye's conventional dense-sweep cost model (`arXiv:1604.07130v2`, Section 3.2; note that a specialized solver exploiting the block structure of $A_\varepsilon$ can perform a sweep in $O(n + m^2)$ work by maintaining block sums). This refutes Sun & Ye's uniform bound $B_{\mathrm{conj}} = O(n^2 \kappa \max\{\tau, C\log^2 n\})$ across the entire intermediate regime $1 \ll \tau \ll n$: the separation ratio $\frac{\tau \ln^2(n/\tau)}{\max\{\tau, C \ln^2 n\}}$ diverges as $\Theta(\tau)$ when $1 \ll \tau \ll \ln^2 n$ and as $\Theta(\ln^2(n/\tau))$ when $\ln^2 n \lesssim \tau \ll n$. (As noted in Section 2, the large-$\kappa$ quantifier is essential because at the minimal feasible $\kappa = \tau(n-1)/(n-\tau)$ the trace constraint forces a rank-$1$-plus-identity spectrum with $O(\tau \kappa)$ cycles.) $\square$

---

## 6. Exact-Arithmetic Verification Summary

The standalone stdlib-only exact-rational verifier `verify.py` (containing zero floating-point literals or calls and zero `assert` statements; verified under `python3 -I -O verify.py`) checks the finite algebraic identities, rational constants, and exact matrix witnesses of Theorems 1–3 (note that the Lemma 2 and Theorem 1 logarithmic gates use the certified rational lower bound $\ln 3 > \frac{263}{240}$ — checking an exact rational relaxation — and that the $\varepsilon \to 0^+$ spectral-radius limit and all-cycle trajectory bound of Theorem 3 Part 3B(2) are proved analytically in Section 5.2 rather than simulated in `verify.py`):
1. **Theorem 1 algebra and constants:** exact $\operatorname{tr}((Y+H)^{2^m}) = 0$, exact $\operatorname{tr}(H^{2k}) = (-1)^k \operatorname{tr}((H^\top H)^k)$, exact odd-$j$ binomial slice cancellation, exact non-commutative Hölder inequality for $p \in \{2, 4\}$, exact rational certification of $e < \frac{68}{25}$, $\ln 3 > \frac{263}{240}$, and $\frac{2e}{\ln 3} < 5$, exact $LDL^\top$ verification of Theorem 1 on diverse PSD matrices (equal-diagonal and unequal-diagonal), and a negative control showing failure on a trace-zero indefinite matrix.
2. **Theorem 2 rational counterexamples:** exact rational $LDL^\top$ certification of $\frac{1}{5} I_m \prec M_m \prec \frac{9}{5} I_m$ for $m \in \{4, 6, 8, 12, 16\}$, exact full-matrix verification of $\tilde u^\top \Gamma(A^{(\mathrm{rat})}_{m,r,s,\varepsilon}) \tilde v = -(1-\varepsilon)\frac{r}{2}\sum_{d=0}^{h-1} \frac{h-d}{2d+1}$ across $r \in \{1, 2, 3, 4\}$, $s \in \{0, 1, 2\}$, and $\varepsilon \in \{0, \frac{1}{10}, \frac{1}{100}\}$, plus exact rational dyadic harmonic certification of arbitrary violations $\|\Gamma\|/\|A\| > C_2$ with $\tau \ge C_1 \ln^2 n$ (including explicit concrete rational witness parameters violating $C_2 \in \{1, 2, 5, 10\}$).
3. **Theorem 3 C-CD identities and exact rational circulant projection ($m = 6$):** exact coordinate-by-coordinate C-CD cycle simulation matching $x^1 = (I_n - \Gamma^{-1} A) x^0$ and the exact single-cycle identity ($\star$); exact rational verification of $B_6^2 = 2 B_6$, $P_0^2 = P_0$, $Q_0^2 = Q_0$, $A_0 Q_0 = 0$, exact normality $\frac{1}{2}(Q_0 \Gamma_0 Q_0 + (Q_0 \Gamma_0 Q_0)^\top) = \frac{1}{2} Q_0$, exact rational Rayleigh quotient $(w_s^\top H(B_6) w_c)^2 = \frac{16}{27}$, exact rational Claim B.1 lower bound across $\varepsilon \in \{\frac{1}{10}, \frac{1}{100}, \frac{1}{1000}\}$ and $r \in \{1, 2, 3\}$, and exact rational verification of the post-cotangent algebraic identity for $m = 4\ell + 2$ at the eight sampled values $\ell \in \{1, 2, 4, 8, 16, 32, 64, 128\}$.

---

## 7. References

1. R. Sun and Y. Ye, *Worst-case complexity of cyclic coordinate descent: $O(n^2)$ gap with randomized version*, Mathematical Programming, 185:487–520, 2021 (online 2019; DOI `10.1007/s10107-019-01437-5`, `arXiv:1604.07130v2`).
2. P. Oswald, *On the convergence rate of SOR: a worst case estimate*, Computing, 52(3):245–255, 1994.
3. P. Oswald and W. Zhou, *Convergence analysis for Kaczmarz-type methods in a Hilbert space framework*, Linear Algebra and its Applications, 478:131–161, 2015 (`https://zhou.ac.cn/articles/kaczmarz.pdf`).
4. W. Zhou, *Triangular truncation and its extremal matrices*, Numerical Linear Algebra with Applications, 23(4):642–655, 2016 (`https://zhou.ac.cn/articles/truncation.pdf`).
5. MathOverflow answer (`https://mathoverflow.net/a/181917`, question `177198`, 2014): algebraic-rank Schatten-$p$ upper bound for triangular truncation of positive semidefinite matrices.
6. J. R. Angelos, C. C. Cowen, and S. K. Narayan, *Triangular truncation and finding the norm of a Hadamard multiplier*, Linear Algebra and its Applications, 170:117–135, 1992 (DOI `10.1016/0024-3795(92)90414-6`).
7. R. Mathias, *The Hadamard operator norm of a circulant and applications*, SIAM Journal on Matrix Analysis and Applications, 14(4):1152–1167, 1993 (DOI `10.1137/0614080`).
8. S. Kwapień and A. Pełczyński, *The main triangle projection in matrix spaces and its applications*, Studia Mathematica, 34(1):43–67, 1970 (DOI `10.4064/sm-34-1-43-67`).
9. E. B. Davies, *Lipschitz continuity of functions of operators in the Schatten classes*, Journal of the London Mathematical Society, s2-37(1):148–157, 1988 (DOI `10.1112/jlms/s2-37.121.148`).
10. A. Beck and L. Tetruashvili, *On the convergence of block coordinate descent type methods*, SIAM Journal on Optimization, 23(4):2037–2060, 2013 (DOI `10.1137/120887679`).
11. C.-p. Lee and S. J. Wright, *Random permutations fix a worst case for cyclic coordinate descent*, IMA Journal of Numerical Analysis, 39(3):1246–1275, 2019 (DOI `10.1093/imanum/dry040`).
12. S. J. Wright and C.-p. Lee, *Analyzing random permutations for cyclic coordinate descent*, Mathematics of Computation, 89(325):2217–2248, 2020 (DOI `10.1090/MCOM/3530`).
13. P. Xiao, Z. Xiao, and R. Sun, *Two symmetrized coordinate descent methods can be $O(n^2)$ times slower than the randomized version*, SIAM Journal on Optimization, 31(4):2726–2752, 2021 (DOI `10.1137/19M1292473`).
14. R. Bhatia, *Matrix Analysis*, Graduate Texts in Mathematics, Vol. 169, Springer, 1997.
