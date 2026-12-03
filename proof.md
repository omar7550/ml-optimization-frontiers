# Resolution of Kim's (2021) Accelerated Proximal Point Saddle-Point Gap Conjecture and Fixed-Step Resolvent Minimax Bounds

## 1. Primary Source and Problem Statement

In *Mathematical Programming* 190(1–2), 57–87 (2021; online March 23, 2021; DOI `10.1007/s10107-021-01643-0`; post-acceptance preprint `arXiv:1905.05149v4`, March 24, 2021), Donghwan Kim introduced the **Accelerated Proximal Point Method (APPM)** for maximally monotone operators $M \in \mathcal{M}(\mathcal{H})$ on a real Hilbert space $\mathcal{H}$ with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$.

Given step parameter $\lambda > 0$ and initial point $x_0 = y_0 = y_{-1} \in \mathcal{H}$, Kim's APPM (Section 4, Proposition 4.1) iterates for $i = 0, 1, \ldots$:
$$
\begin{aligned}
x_{i+1} &= J_{\lambda M}(y_i) := (I + \lambda M)^{-1}(y_i), \\
y_{i+1} &= x_{i+1} + \frac{i}{i+2}(x_{i+1} - x_i) - \frac{i}{i+2}(x_i - y_{i-1}),
\end{aligned}
\tag{APPM}
$$
with associated subgradient / operator selection $q_{i+1} := \frac{1}{\lambda}(y_i - x_{i+1}) \in M(x_{i+1})$. Equivalently (Kim, Lemma 4.1 and Proposition 4.1), APPM is the general fixed-step proximal point method (GPPM)
$$
x_{i+1} = J_{\lambda M}(y_i) \quad (0 \le i \le N-1), \qquad
y_{i+1} = y_i + \sum_{k=0}^{i} h_{i+1,k+1}(x_{k+1} - y_k) \quad (0 \le i \le N-2),
\tag{GPPM}
$$
with lower-triangular step-size matrix $h^{\mathrm{APPM}}$ given by Kim's Eq. (25):
$$
h_{i,k}^{\mathrm{APPM}} =
\begin{cases}
-\dfrac{2k}{i(i+1)}, & i = 1,\ldots,N-1,\; k = 1,\ldots,i-1, \\[8pt]
\dfrac{2i}{i+1}, & i = 1,\ldots,N-1,\; k = i.
\end{cases}
$$

While Kim's Theorem 4.1 established the accelerated fixed-point residual upper bound $\|x_N - y_{N-1}\|^2 \le R^2 / N^2$ whenever $\|x_0 - x_*\| \le R$ for some $x_* \in X_*(M) := M^{-1}(0)$ (explicitly leaving tightness of that residual bound open, later settled by Lieder, *Optim. Lett.* 2021, and Park & Ryu, *ICML* 2022), Kim left the **last-iterate primal-dual gap** for convex-concave saddle-point problems
$$
\min_{u \in \mathcal{H}_1} \max_{v \in \mathcal{H}_2} \phi(u, v)
\tag{30}
$$
with monotone saddle subdifferential $M_\phi(u,v) = (\partial_u \phi(u,v),\; \partial_v(-\phi(u,v)))$ (Kim, Eq. (31)) as an **unproved numerical PEP conjecture** at the end of Section 4 (Kim, Eq. (32)):

> **Kim's Saddle-Point Gap Conjecture (Kim, *Math. Program.* 2021, Section 4, Eq. (32)).**
> Let $\phi(\cdot, v)$ and $-\phi(u, \cdot)$ be proper closed convex functions on real Hilbert spaces $\mathcal{H}_1, \mathcal{H}_2$ with a saddle point $x_* = (u_*, v_*)$. Then APPM applied to $M_\phi$ with $x_i = (u_i, v_i)$ and $x_0 = y_0 = y_{-1} = (u_0, v_0)$ satisfies
> $$
> \phi(u_i, v_*) - \phi(u_*, v_i) \le \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda i}
> \qquad \text{for every } i \ge 1.
> \tag{32}
> $$

---

## 2. Summary of Main Results

We resolve Kim's Conjecture (32) as a direct application of Lieder's (2021) weighted Halpern identity (credited explicitly below) and establish the surrounding novel exact minimax lower-bound, $N=2$ phase-diagram, and Standard PPM separation theory:

1. **Theorem 1 (Resolution of Kim's Conjecture (32) and Exact 1D Tightness — Direct Corollary of Lieder's Weighted Halpern Identity).** Under the reflected-resolvent identification $S = 2 J_{\lambda M} - I$, $z = y_{N-1}$, $F = I - S = 2\lambda q_N$, Kim's APPM query sequence is the Halpern iteration for $S$, and Lieder (*Optim. Lett.* 15:405–418, 2021, Eqs. (6)–(12) at $k = N-1$) already identifies the weighted nonexpansiveness sum with $N(N-1)\|F(z)\|^2 + 2N\langle F(z), z - y_0\rangle$ (likewise Diakonikolas, `arXiv:2002.08872`, Eq. (2.1) & Lemma 2.2, and Park & Ryu, *ICML* 2022, Lemmas B.2–B.3). Re-deriving this identity self-containedly in APPM coordinates and completing the square yields, for every $N \ge 1$, $\lambda > 0$, real Hilbert space $\mathcal{H}$, $M \in \mathcal{M}(\mathcal{H})$ with $x_* \in X_*(M)$, and $x_0 = y_0 = y_{-1} \in \mathcal{H}$ with $\|x_0 - x_*\| \le R$:
   $$
   \frac{\|x_0 - x_*\|^2}{4\lambda N} - \langle x_N - x_*, q_N \rangle
   = \frac{1}{N} \sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
     + \lambda N \left\| q_N - \frac{x_0 - x_*}{2\lambda N} \right\|^2 \ge 0.
   $$
   In Kim's normalized Gram-matrix PEP formulation (Eqs. (22)–(24)), this is a rank-1 rational $LDL^\top$ dual certificate over $\mathbb{Q}$. Together with Kim's footnote 2 subgradient inequality (for extended-valued proper closed convex-concave $\phi$ with finite saddle value $\phi(u_*, v_*) \in \mathbb{R}$ and maximally monotone $M_\phi$), it resolves Kim's Conjecture (32) for every $N \ge 1$ (including $N=1$ and $R=0$). Moreover, the constant $\frac{1}{4\lambda N}$ is **exact for every $N \ge 1$ already in dimension $d=1$**, attained with equality by $\phi(u,v) = \frac{R}{2\lambda N}|u|$ on $\mathbb{R} \times \{0\}$ (the same 1D reflected soft-thresholding family used in Lieder, Example 3.1, with threshold tuned to the duality gap).

2. **Theorem 2 (Exact Minimax Lower Bounds for Fixed-Step $J_{\lambda M}$ Oracles — Two Distinct Oracle Models).** All lower bounds in Theorem 2 apply to algorithms making $N$ sequential calls $x_k = J_{\lambda M}(y_{k-1})$ ($1 \le k \le N$) to a **fixed-step resolvent oracle $J_{\lambda M}$** and evaluated at the **designated last oracle reply $(x_N, q_N)$** (if larger resolvent step sizes such as $2\lambda$ are permitted, APPM with step $2\lambda$ achieves $\frac{R^2}{8\lambda N}$, halving the fixed-$\lambda$ bound). Adapting the span-respecting and resisting-oracle framework of Park & Ryu (*ICML* 2022, §4) from the fixed-point residual to the monotone pairing via a nilpotent sub-orthogonal shift contraction $U_N = \sum_{j=1}^{N-1} e_{j+1} e_j^\top$ (whose Cayley transform $A_N = (I - U_N)(I + U_N)^{-1}$ has rank-1 PSD symmetric part $w w^\top$):
   - *(a) Span-respecting monotone pairing lower bound ($d \ge N$):* For every $N \ge 1$, $R \ge 0$, $\lambda > 0$, the explicit single-valued affine maximally monotone operator $M_N(x) = \frac{1}{\lambda} A_N(x - x_*)$ on $\mathbb{R}^N$ forces $\langle x_N - x_*, q_N \rangle = \frac{R^2}{4\lambda N}$ for **every** span-respecting fixed-$\lambda$ resolvent algorithm (including every GPPM of the form (GPPM), Halpern, Krasnosel'skii–Mann, and adaptive nonlinear span methods).
   - *(b) Joint-span convex-concave saddle-point gap lower bound ($d = 2N$):* Embedding $M_N$ via the explicit convex-concave function
     $$
     \phi_N(u, v) = \frac{R}{2\sqrt{2}\lambda\sqrt{N}}\big(|w^\top(u - u_*)| - |w^\top(v - v_*)|\big)
       + \frac{1}{\lambda}(u - u_*)^\top A_{N,\mathrm{skew}}(v - v_*)
     $$
     on $\mathbb{R}^N \times \mathbb{R}^N$ forces $\phi_N(u_N, v_*) - \phi_N(u_*, v_N) = \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda N}$ for **every joint span-respecting** fixed-$\lambda$ resolvent algorithm (including every GPPM) evaluated at its last oracle reply $(u_N, v_N)$.
   - *(c) General deterministic monotone pairing lower bound without span assumption ($d \ge 2N - 1$):* Via an adaptive zero-chain resisting oracle choosing $e_{k+1} \perp \operatorname{span}\{e_1,\ldots,e_k, y_1,\ldots,y_k\}$, **every** deterministic algorithm making $N$ sequential calls $x_k = J_{\lambda M}(y_{k-1})$ ($1 \le k \le N$) suffers $\langle x_N - x_*, q_N \rangle \ge \frac{R^2}{4\lambda N}$ on an affine maximally monotone operator $M$ in $\mathbb{R}^{2N-1}$. *(Scope note: Part (c) establishes this non-span lower bound for the monotone pairing of an affine operator; it does **not** supply a convex-concave saddle function for arbitrary non-span deterministic query transcripts.)*
   - Hence, within the fixed-$\lambda$ resolvent-oracle model evaluated at the last reply, Kim's APPM is **anytime exact minimax optimal** across all $N \ge 1$ for the monotone pairing over **all deterministic** algorithms (Parts (a) and (c)), and for the convex-concave saddle-point gap over **all joint span-respecting** algorithms (Part (b)).

3. **Theorem 3 (Complete $N = 2$ GPPM Phase Diagram and Sharp Separation from Standard PPM for All $N \ge 3$).**
   - *(a) Exact $N = 2$ GPPM phase diagram:* For every $h = h_{1,1} \in \mathbb{R}$, the exact PEP value $c_2^*(h) := \sup_{M \in \mathcal{M},\, \|y_0 - x_*\| \le R} \frac{\lambda}{R^2}\langle x_2 - x_*, q_2 \rangle$ is completely characterized across five exact rational regimes, attaining its unique global minimum $c_2^*(1) = \frac{1}{8}$ at $h = 1$, with strict minimal dimension $d_{\min} = 2$ on the open interval $h \in (1, 2)$ and $d_{\min} = 1$ on $(-\infty, 1] \cup [2, \infty)$.
   - *(b) Exact $N = 3$ Standard PPM monotone operator pairing value:* For standard PPM ($h_{i,i} = 1$, $h_{i,k} = 0$ for $k < i$) at $N = 3$, the exact worst-case last-iterate monotone operator pairing $\sup_{M \in \mathcal{M},\, \|y_0 - x_*\| \le R} \langle x_3 - x_*, q_3 \rangle$ is $\frac{27}{256}\frac{R^2}{\lambda}$ (strictly exceeding $\frac{1}{12}\frac{R^2}{\lambda}$ for every $R > 0$), certified by a rank-2 rational $LDL^\top$ dual matrix over $\mathbb{Q}$ and matched by an explicit 2D witness in $\mathbb{Q}(\sqrt{7})$.
   - *(c) Strict all-$N \ge 3$ separation and universal Standard PPM upper bound:* Standard PPM satisfies $\langle x_N - x_*, q_N \rangle \le \frac{R^2}{2\lambda(\sqrt{N} + 1)}$ for all $N \ge 1$, yet strictly violates Kim's $\frac{R^2}{4\lambda N}$ rate for **every** $N \ge 3$ in the **monotone operator pairing** (for $R > 0$) via an explicit rational 2D witness in $\mathbb{Q}^2$ achieving
     $$
     \langle x_N - x_*, q_N \rangle = \frac{R^2}{2\lambda N}\left(1 - \frac{1}{N}\right)\left(1 + \frac{1}{N^2}\right)^{-(N-1)} > \frac{28}{27}\cdot\frac{R^2}{4\lambda N}
     \qquad (\forall N \ge 3),
     $$
     whose ratio to APPM approaches $2$ as $N \to \infty$ (with exact rational proof using zero trigonometry).

4. **Theorem 4 (Preconditioned Operator-Splitting Transfers and Exact Tight Bound for the Accelerated Forward Method on $\beta$-Cocoercive Operators).**
   - *(a) Preconditioned splitting transfers:* Theorem 1 transfers verbatim in the $P$-norm to preconditioned APPM (Kim Remark 2.1, Section 6), yielding the ordinary **saddle-point gap** bound $\phi(u_N, v_*) - \phi(u_*, v_N) \le \frac{\|x_0 - x_*\|_P^2}{4\lambda N}$ for Accelerated PMM and Accelerated PDHG / Chambolle–Pock ($\tau\sigma\|K\|^2 < 1$), and the **lifted-variable pairing** bound $\langle \nu_N - \nu_*, q_N \rangle \le \frac{\|\nu_0 - \nu_*\|^2}{4 N}$ for Accelerated DRS and Accelerated ADMM — with an explicit correction to Kim's Corollary 6.3 initialization (requiring the actual lifted initial iterate $\nu_0 = \hat{\nu}_0 + \rho(A x_1 - c)$ using the first computed $x_1$, rather than $x_0$, illustrated by a concrete 1D counterexample where the $x_0$-radius vanishes while the lifted pairing equals $\frac{1}{16}$).
   - *(b) $\beta$-cocoercive Accelerated Forward Method:* Completing the square in Lieder's weighted identity at $z = y_{N-1}$ (with $N - 1$ in the denominator) yields the exact worst-case last-iterate operator pairing $\langle y_{N-1} - x_*, T(y_{N-1}) \rangle$: **exactly** $\frac{R^2}{\beta}$ for $N = 1$ and **exactly** $\frac{R^2}{4\beta(N-1)}$ for every $N \ge 2$, certified by a rank-1 rational dual identity and attained in $d = 1$ by the Huber gradient $T(y) = \operatorname{clip}_{[-c, c]}(y/\beta)$ with $c = \frac{R}{2\beta(N-1)}$.

---

## 3. Proof of Theorem 1 (Resolution and Exact Tightness of Kim's Conjecture (32))

### Lemma 1 (Closed-Form Representation of APPM Iterates)
Let $\{x_i\}_{i \ge 1}$, $\{y_i\}_{i \ge 0}$, and $q_i := \frac{1}{\lambda}(y_{i-1} - x_i) \in M(x_i)$ be generated by (APPM) with $x_0 = y_0 = y_{-1}$ and $\lambda > 0$. Define the weighted partial sums $S_m := \sum_{k=1}^{m} k q_k$ for $m \ge 1$ and $S_0 := 0$. Then for every $i \ge 1$:
$$
y_{i-1} = x_0 - \frac{2\lambda}{i} S_{i-1}, \qquad
x_i = x_0 - \frac{2\lambda}{i} S_{i-1} - \lambda q_i,
\tag{L1}
$$
and for every $i \ge 2$:
$$
\frac{(i-1)i}{\lambda}(x_{i-1} - x_i) = (i-1)i(q_i + q_{i-1}) - 2 S_{i-1}.
\tag{L2}
$$

*Proof.* We prove the first identity in (L1) by induction on $i \ge 1$. For $i = 1$, $S_0 = 0$ so $y_0 = x_0$. For $i = 2$, (APPM) at $i = 0$ gives $y_1 = x_1 + 0 - 0 = x_1 = y_0 - \lambda q_1 = x_0 - \frac{2\lambda}{2} S_1$. Now assume $y_{m-1} = x_0 - \frac{2\lambda}{m} S_{m-1}$ holds for $m = i-1$ and $m = i$ (with $i \ge 2$). By (APPM) at index $i - 1$:
$$
y_i = x_i + \frac{i-1}{i+1}(x_i - x_{i-1}) - \frac{i-1}{i+1}(x_{i-1} - y_{i-2}).
$$
Substitute $x_i = y_{i-1} - \lambda q_i$, $x_{i-1} = y_{i-2} - \lambda q_{i-1}$, and $x_{i-1} - y_{i-2} = -\lambda q_{i-1}$:
$$
\begin{aligned}
y_i &= \frac{2i}{i+1}(y_{i-1} - \lambda q_i) - \frac{i-1}{i+1}(y_{i-2} - \lambda q_{i-1}) + \frac{i-1}{i+1}\lambda q_{i-1} \\
    &= \frac{2i}{i+1}\left(x_0 - \frac{2\lambda}{i} S_{i-1}\right) - \frac{i-1}{i+1}\left(x_0 - \frac{2\lambda}{i-1} S_{i-2}\right) - \frac{2i}{i+1}\lambda q_i + \frac{2(i-1)}{i+1}\lambda q_{i-1} \\
    &= x_0 - \frac{2\lambda}{i+1}\Big(2 S_{i-1} - S_{i-2} - (i-1) q_{i-1} + i q_i\Big).
\end{aligned}
$$
Since $S_{i-1} - S_{i-2} = (i-1) q_{i-1}$, we have $2 S_{i-1} - S_{i-2} - (i-1) q_{i-1} + i q_i = S_{i-1} + i q_i = S_i$, giving $y_i = x_0 - \frac{2\lambda}{i+1} S_i$. This completes the induction for $y_{i-1}$, and $x_i = y_{i-1} - \lambda q_i$ gives the second identity in (L1).

For (L2), let $i \ge 2$. Using (L1) for $x_{i-1}$ and $x_i$:
$$
\begin{aligned}
\frac{(i-1)i}{\lambda}(x_{i-1} - x_i)
&= (i-1)i\left(\frac{2}{i} S_{i-1} + q_i - \frac{2}{i-1} S_{i-2} - q_{i-1}\right) \\
&= 2(i-1) S_{i-1} - 2i S_{i-2} + (i-1)i(q_i - q_{i-1}).
\end{aligned}
$$
Substitute $S_{i-2} = S_{i-1} - (i-1) q_{i-1}$:
$$
\begin{aligned}
2(i-1) S_{i-1} - 2i(S_{i-1} - (i-1)q_{i-1}) + (i-1)i(q_i - q_{i-1})
&= -2 S_{i-1} + 2i(i-1) q_{i-1} + (i-1)i(q_i - q_{i-1}) \\
&= (i-1)i(q_i + q_{i-1}) - 2 S_{i-1}. \qquad \square
\end{aligned}
$$

### Proof of Theorem 1 (Upper Bound, Rank-1 PEP Dual Certificate, and Tightness)
**Step 1 (Telescoping Hilbert-space identity).** Fix $N \ge 1$ and $x_* \in X_*(M)$. We claim that
$$
\frac{1}{\lambda}\sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
= 2 \langle S_{N-1}, q_N \rangle - N(N-1)\|q_N\|^2.
\tag{T1}
$$
For $N = 1$, both sides of (T1) vanish ($S_0 = 0$, empty sum $= 0$). For $N \ge 2$, apply (L2) to each summand:
$$
\frac{1}{\lambda}\sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
= \sum_{i=2}^{N} (i-1)i\big(\|q_{i-1}\|^2 - \|q_i\|^2\big) - 2 \sum_{i=2}^{N} \langle S_{i-1}, q_{i-1} - q_i \rangle.
$$
Evaluate the two sums separately. First, re-indexing the first sum gives
$$
\begin{aligned}
\sum_{i=2}^{N} (i-1)i \|q_{i-1}\|^2 - \sum_{i=2}^{N} (i-1)i \|q_i\|^2
&= \sum_{k=1}^{N-1} k(k+1)\|q_k\|^2 - \sum_{k=2}^{N} (k-1)k \|q_k\|^2 \\
&= 2\|q_1\|^2 + \sum_{k=2}^{N-1} \big(k(k+1) - (k-1)k\big)\|q_k\|^2 - (N-1)N \|q_N\|^2 \\
&= \sum_{k=1}^{N-1} 2k \|q_k\|^2 - N(N-1)\|q_N\|^2.
\end{aligned}
$$
Second, summing the second term by parts using $S_k - S_{k-1} = k q_k$ (and $S_1 = q_1$) gives
$$
\begin{aligned}
-2\sum_{i=2}^{N} \langle S_{i-1}, q_{i-1} - q_i \rangle
&= -2\langle S_1, q_1 \rangle + 2\langle S_{N-1}, q_N \rangle + 2\sum_{k=2}^{N-1} \langle S_{k-1} - S_k, q_k \rangle \\
&= -2\|q_1\|^2 + 2\langle S_{N-1}, q_N \rangle - \sum_{k=2}^{N-1} 2k \|q_k\|^2 \\
&= 2\langle S_{N-1}, q_N \rangle - \sum_{k=1}^{N-1} 2k \|q_k\|^2.
\end{aligned}
$$
Adding the two expressions cancels $\sum_{k=1}^{N-1} 2k\|q_k\|^2$ identically and proves (T1).

Now multiply (T1) by $\frac{\lambda}{N}$ and substitute $\frac{2\lambda}{N} S_{N-1} = (x_0 - x_*) - \lambda q_N - (x_N - x_*)$ from (L1):
$$
\begin{aligned}
\frac{1}{N}\sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
&= \left\langle \frac{2\lambda}{N} S_{N-1}, q_N \right\rangle - \lambda(N - 1)\|q_N\|^2 \\
&= \langle x_0 - x_*, q_N \rangle - \lambda\|q_N\|^2 - \langle x_N - x_*, q_N \rangle - \lambda(N - 1)\|q_N\|^2 \\
&= \langle x_0 - x_*, q_N \rangle - \lambda N \|q_N\|^2 - \langle x_N - x_*, q_N \rangle.
\end{aligned}
$$
Adding $\lambda N \left\|q_N - \frac{x_0 - x_*}{2\lambda N}\right\|^2 = \lambda N \|q_N\|^2 - \langle x_0 - x_*, q_N \rangle + \frac{\|x_0 - x_*\|^2}{4\lambda N}$ to both sides yields the exact sum-of-squares identity
$$
\frac{\|x_0 - x_*\|^2}{4\lambda N} - \langle x_N - x_*, q_N \rangle
= \frac{1}{N} \sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
  + \lambda N \left\| q_N - \frac{x_0 - x_*}{2\lambda N} \right\|^2.
\tag{SOS}
$$
Because $M$ is monotone and $q_i \in M(x_i)$, every term $\langle x_{i-1} - x_i, q_{i-1} - q_i \rangle \ge 0$, and the squared norm is nonnegative. Therefore, for every $N \ge 1$ and every $x_* \in X_*(M)$ with $\|x_0 - x_*\| \le R$,
$$
\langle x_N - x_*, q_N \rangle \le \frac{\|x_0 - x_*\|^2}{4\lambda N} \le \frac{R^2}{4\lambda N}.
$$

**Step 2 (Equivalent rank-1 rational PEP dual certificate).** For $R > 0$, in Kim's normalized Gram-matrix variables $g_i = \frac{\lambda}{R} q_i$ ($1 \le i \le N$) and $Z \in \mathbb{S}_+^{N+1}$ (Kim, Eqs. (22)–(24)), we have $-\operatorname{tr}(B_N(h^{\mathrm{APPM}}) Z) = \frac{\lambda}{R^2}\langle x_N - x_*, q_N \rangle$, $-\operatorname{tr}(A_{i-1,i}(h^{\mathrm{APPM}}) Z) = \frac{\lambda}{R^2}\langle x_{i-1} - x_i, q_{i-1} - q_i \rangle$, and $\operatorname{tr}(C Z) = \frac{\|x_0 - x_*\|^2}{R^2}$. Thus (SOS) is identically the rank-1 rational $LDL^\top$ matrix identity over $\mathbb{Q}$:
$$
\sum_{i=2}^{N} \frac{(i-1)i}{N} A_{i-1,i}(h^{\mathrm{APPM}}) + B_N(h^{\mathrm{APPM}}) + \frac{1}{4N} C
= N \left(u_N - \frac{1}{2N} u_{N+1}\right)\left(u_N - \frac{1}{2N} u_{N+1}\right)^\top \succeq 0.
\tag{Dual-APPM}
$$
*(Attribution to prior Halpern identities: under the reflected-resolvent map $S = 2 J_{\lambda M} - I$, $z = y_{N-1}$, $F = I - S = 2\lambda q_N$, the APPM queries follow Lieder's Halpern iteration for $S$. Lieder, *Optim. Lett.* 15:405–418, 2021, Eqs. (6)–(12) at $k = N-1$, already equates the weighted nonexpansiveness sum to $N(N-1)\|F(z)\|^2 + 2N\langle F(z), z - y_0\rangle$, where each summand equals $-4\lambda\langle x_i - x_{i-1}, q_i - q_{i-1}\rangle$, yielding line (170) directly; Diakonikolas, `arXiv:2002.08872`, Eq. (2.1) & Lemma 2.2, and Park & Ryu, *ICML* 2022, Lemmas B.2–B.3 at $\mu = 0$, recover the same weighted potential/dissipation structure. Similarly, multiplying Kim's Lemma 4.1 identity by $\frac{N}{2}$, removing $-\frac{N}{2} u_N u_N^\top$, and completing the square on $N u_N u_N^\top - u_N \odot u_{N+1}$ yields (Dual-APPM) directly. Theorem 1 is therefore a direct corollary of Lieder's weighted identity combined with completing the square and Kim's footnote 2.)*

**Step 3 (Resolution of Kim's Conjecture (32) and boundary case $R = 0$).** Let $\phi : \mathcal{H}_1 \times \mathcal{H}_2 \to [-\infty, +\infty]$ be proper closed convex-concave with a saddle point $x_* = (u_*, v_*)$ having finite saddle value $\phi(u_*, v_*) \in \mathbb{R}$ and maximally monotone saddle subdifferential $M_\phi$. For any graph point $(x_N, q_N) \in \operatorname{gra}(M_\phi)$ with $x_N = (u_N, v_N)$ and $q_N = (q_{u,N}, -q_{v,N}) \in M_\phi(x_N)$ (so $q_{u,N} \in \partial_u \phi(u_N, v_N)$ and $-q_{v,N} \in \partial_v(-\phi(u_N, v_N))$), saddle order and convexity of $\phi(\cdot, v_N)$ and $-\phi(u_N, \cdot)$ ensure $\phi(u_N, v_*), \phi(u_*, v_N) \in \mathbb{R}$ and give (as in Kim's footnote 2)
$$
\phi(u_*, v_N) \ge \phi(u_N, v_N) + \langle u_* - u_N, q_{u,N} \rangle, \qquad
-\phi(u_N, v_*) \ge -\phi(u_N, v_N) + \langle v_* - v_N, -q_{v,N} \rangle.
$$
Adding these two inequalities yields $\phi(u_N, v_*) - \phi(u_*, v_N) \le \langle x_N - x_*, q_N \rangle$. Combining with Step 1 proves Kim's Conjecture (32) for every $N \ge 1$:
$$
\phi(u_N, v_*) - \phi(u_*, v_N) \le \langle x_N - x_*, q_N \rangle \le \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda N}.
$$
When $R = 0$, $x_0 = x_* \in X_*(M)$ implies $J_{\lambda M}(x_*) = x_*$, so by induction $x_i = y_i = x_*$ and $q_i = 0$ for all $i \ge 1$, giving $0 = \phi(u_N, v_*) - \phi(u_*, v_N) = \langle x_N - x_*, q_N \rangle = \frac{0}{4\lambda N}$.

**Step 4 (Exact tightness for all $N \ge 1$ in dimension $d = 1$).** Fix $N \ge 1$, $\lambda > 0$, $R \ge 0$. Set $\mathcal{H}_1 = \mathbb{R}$, $\mathcal{H}_2 = \{0\}$, $u_0 = R$, $u_* = 0$, and define the convex-concave function $\phi(u, 0) := f(u) := c|u|$ with $c := \frac{R}{2\lambda N} \ge 0$. (For $R = 0$, $\phi \equiv 0$ trivially attains equality $0 = 0$.) Assume $R > 0$. We verify by induction that for every $0 \le i \le N$:
$$
y_i = x_i = R\left(1 - \frac{i}{2N}\right) > 0, \qquad q_i = c = \frac{R}{2\lambda N} \quad (1 \le i \le N).
$$
For $i = 0$, $x_0 = y_0 = R > 0$. Given $y_k = x_k = R(1 - \frac{k}{2N})$ for $0 \le k \le i$ (with $i \le N-1$), we have $y_i - \lambda c = R(1 - \frac{i+1}{2N}) \ge \frac{R}{2} > 0$. Because $f'(u) = c$ for all $u > 0$, the unique proximal point is $x_{i+1} = \operatorname{prox}_{\lambda f}(y_i) = y_i - \lambda c = R(1 - \frac{i+1}{2N}) > 0$ with $q_{i+1} = c$. If $i \le N - 2$, then $x_{i+1} - x_i = -\lambda c$ and $x_i - y_{i-1} = -\lambda c$ (for $i = 0$, the coefficient $\frac{i}{i+2} = 0$), so the momentum and correction terms in (APPM) cancel identically:
$$
y_{i+1} = x_{i+1} + \frac{i}{i+2}(-\lambda c) - \frac{i}{i+2}(-\lambda c) = x_{i+1}.
$$
At $i = N$, $x_N = \frac{R}{2}$ and $q_N = \frac{R}{2\lambda N}$, hence
$$
\phi(u_N, 0) - \phi(0, 0) = \langle x_N - x_*, q_N \rangle = \frac{R}{2} \cdot \frac{R}{2\lambda N} = \frac{R^2}{4\lambda N}.
$$
*(Equivalently, both nonnegative terms on the right-hand side of (SOS) vanish identically.)* $\square$

---

## 4. Proof of Theorem 2 (Exact Minimax Lower Bounds for Fixed-Step $J_{\lambda M}$ Oracles)

Fix $N \ge 1$, $\lambda > 0$, and $R \ge 0$. (The case $R = 0$ is trivial with all bounds equal to $0$; assume $R > 0$ below, noting all formulas remain valid at $R = 0$.) All three parts below operate within the fixed-step resolvent oracle model ($N$ sequential calls to $J_{\lambda M}$ at the fixed parameter $\lambda > 0$, evaluated at the designated last oracle reply $(x_N, q_N)$), adapting the span and resisting-oracle framework of Park & Ryu (*ICML* 2022, §4) to the monotone pairing and saddle-point gap.

### Lemma 2 (Nilpotent-Shift Affine Monotone Operator)
Let $U_N \in \mathbb{R}^{N \times N}$ be the strictly lower-triangular right shift defined by $U_N e_j = e_{j+1}$ ($1 \le j \le N-1$) and $U_N e_N = 0$, where $\{e_1, \ldots, e_N\}$ is the canonical orthonormal basis of $\mathbb{R}^N$. Define
$$
A_N := (I - U_N)(I + U_N)^{-1} = I + 2\sum_{m=1}^{N-1} (-1)^m U_N^m,
\qquad w := \big(1, -1, 1, -1, \ldots, (-1)^{N-1}\big)^\top \in \mathbb{R}^N.
$$
Then:
1. *(Rank-1 PSD symmetric part and maximal monotonicity)* The symmetric part of $A_N$ is
   $$
   A_{N,\mathrm{sym}} := \frac{1}{2}(A_N + A_N^\top) = w w^\top \succeq 0.
   $$
   Consequently, for any $x_* \in \mathbb{R}^N$, the affine operator $M_N(x) := \frac{1}{\lambda} A_N (x - x_*)$ is single-valued, continuous, and maximally monotone on $\mathbb{R}^N$, with unique zero $x_*$ (since $\det(A_N) = 1$).
2. *(Exact resolvent and Yosida identity)* For every $y \in \mathbb{R}^N$, setting $x := J_{\lambda M_N}(y)$ and $q := \frac{1}{\lambda}(y - x) = M_N(x)$,
   $$
   x - x_* = \frac{1}{2}(I + U_N)(y - x_*), \qquad
   \lambda q = \frac{1}{2}(I - U_N)(y - x_*),
   \tag{L2-Res}
   $$
   $$
   w^\top(x - x_*) = \frac{1}{2}(-1)^{N-1}(y - x_*)_N,
   \tag{L2-w}
   $$
   $$
   \langle x - x_*, q \rangle
   = \frac{1}{4\lambda}\big(\|y - x_*\|^2 - \|U_N(y - x_*)\|^2\big)
   = \frac{1}{4\lambda}\big((y - x_*)_N\big)^2.
   \tag{L2-Gap}
   $$

*Proof.* Since $U_N^N = 0$, $(I + U_N)^{-1} = \sum_{m=0}^{N-1} (-1)^m U_N^m$, so
$$
A_N = (I - U_N)\sum_{m=0}^{N-1} (-1)^m U_N^m = I + 2\sum_{m=1}^{N-1} (-1)^m U_N^m.
$$
Entrywise, $(A_N)_{i,i} = 1$, $(A_N)_{i,j} = 2(-1)^{i-j}$ for $i > j$, and $(A_N)_{i,j} = 0$ for $i < j$. Hence for all $1 \le i, j \le N$:
$$
(A_{N,\mathrm{sym}})_{i,j} = \frac{1}{2}\big((A_N)_{i,j} + (A_N)_{j,i}\big) = (-1)^{|i-j|} = (-1)^{i-1}(-1)^{j-1} = w_i w_j,
$$
proving $A_{N,\mathrm{sym}} = w w^\top \succeq 0$. A continuous affine operator on $\mathbb{R}^N$ with PSD symmetric part is maximally monotone (Minty's theorem / hemicontinuity + monotonicity), and since $A_N$ is unit lower-triangular ($\det A_N = 1$), $x_*$ is its unique zero.

For (L2-Res), note that $I + A_N = (I + U_N + I - U_N)(I + U_N)^{-1} = 2(I + U_N)^{-1}$, so
$$
(I + \lambda M_N)^{-1}(y) - x_* = (I + A_N)^{-1}(y - x_*) = \frac{1}{2}(I + U_N)(y - x_*),
$$
and $\lambda q = (y - x_*) - (x - x_*) = \frac{1}{2}(I - U_N)(y - x_*)$.

For (L2-w), compute $w^\top(I + U_N)$ coordinatewise: for $1 \le j \le N-1$, $(w^\top(I + U_N))_j = w_j + w_{j+1} = (-1)^{j-1} + (-1)^j = 0$, while for $j = N$, $(w^\top(I + U_N))_N = w_N = (-1)^{N-1}$. Thus $w^\top(x - x_*) = \frac{1}{2} w^\top(I + U_N)(y - x_*) = \frac{1}{2}(-1)^{N-1}(y - x_*)_N$.

For (L2-Gap), let $v := y - x_*$. By (L2-Res),
$$
\lambda \langle x - x_*, q \rangle
= \frac{1}{4}\langle (I + U_N)v, (I - U_N)v \rangle
= \frac{1}{4}\big(\|v\|^2 - \|U_N v\|^2\big)
= \frac{1}{4}\left(\sum_{j=1}^{N} v_j^2 - \sum_{j=1}^{N-1} v_j^2\right)
= \frac{1}{4} v_N^2. \qquad \square
$$

### Proof of Theorem 2(a) (Span-Respecting Monotone Lower Bound in $\mathbb{R}^N$)
Choose $x_* := \frac{R}{\sqrt{N}} \mathbf{1}_N \in \mathbb{R}^N$ (where $\mathbf{1}_N = \sum_{j=1}^{N} e_j$) and initial point $y_0 = 0 \in \mathbb{R}^N$ (for arbitrary $y_0$, translate $x_*$ to $y_0 + \frac{R}{\sqrt{N}}\mathbf{1}_N$). Then $\|y_0 - x_*\|^2 = N \cdot \frac{R^2}{N} = R^2$. Moreover,
$$
(I - U_N) x_* = \frac{R}{\sqrt{N}}(I - U_N)\mathbf{1}_N = \frac{R}{\sqrt{N}} e_1.
$$
Hence the Yosida step $G_N(y) := y - J_{\lambda M_N}(y) = \lambda M_N(J_{\lambda M_N}(y))$ satisfies
$$
G_N(y) = \frac{1}{2}(I - U_N)(y - x_*) = \frac{1}{2}(I - U_N)y - \frac{R}{2\sqrt{N}} e_1.
$$
Let $\{y_k\}_{k=0}^{N-1}$ be generated by **any** span-respecting resolvent algorithm:
$$
y_k \in y_0 + \operatorname{span}\{G_N(y_0), \ldots, G_N(y_{k-1})\} \qquad (1 \le k \le N-1).
$$
We prove by induction on $k \in \{0, 1, \ldots, N-1\}$ that $y_k \in \mathcal{S}_k := \operatorname{span}\{e_1, \ldots, e_k\}$ (with $\mathcal{S}_0 := \{0\}$):
- For $k = 0$: $y_0 = 0 \in \mathcal{S}_0$.
- If $y_j \in \mathcal{S}_j \subseteq \mathcal{S}_{k-1}$ for all $0 \le j \le k-1$ (with $1 \le k \le N-1$), then since $U_N(\mathcal{S}_{k-1}) \subseteq \mathcal{S}_k$ and $e_1 \in \mathcal{S}_k$, we have $G_N(y_j) = \frac{1}{2}(I - U_N) y_j - \frac{R}{2\sqrt{N}} e_1 \in \mathcal{S}_k$ for all $0 \le j \le k-1$. Therefore $y_k \in \operatorname{span}\{G_N(y_0), \ldots, G_N(y_{k-1})\} \subseteq \mathcal{S}_k$.

In particular, $y_{N-1} \in \mathcal{S}_{N-1} = \operatorname{span}\{e_1, \ldots, e_{N-1}\}$, so $(y_{N-1})_N = 0$. Applying (L2-Gap) at $y = y_{N-1}$ gives
$$
\langle x_N - x_*, q_N \rangle
= \frac{1}{4\lambda}\big((y_{N-1} - x_*)_N\big)^2
= \frac{1}{4\lambda}\left(0 - \frac{R}{\sqrt{N}}\right)^2
= \frac{R^2}{4\lambda N}. \qquad \square
$$

### Proof of Theorem 2(b) (Exact Convex-Concave Saddle-Point Lower Bound in $\mathbb{R}^N \times \mathbb{R}^N$)
Let $\mathcal{H}_1 = \mathcal{H}_2 = \mathbb{R}^N$, $r := \frac{R}{\sqrt{2}}$, $u_* = v_* := \frac{r}{\sqrt{N}}\mathbf{1}_N$, and $(u_0, v_0) = (0, 0)$ (so $\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2 = r^2 + r^2 = R^2$). With $A_{N,\mathrm{skew}} := \frac{1}{2}(A_N - A_N^\top)$, define $\phi_N : \mathbb{R}^N \times \mathbb{R}^N \to \mathbb{R}$ by
$$
\phi_N(u, v) := \frac{r}{2\lambda\sqrt{N}}\big|w^\top(u - u_*)\big|
              - \frac{r}{2\lambda\sqrt{N}}\big|w^\top(v - v_*)\big|
              + \frac{1}{\lambda}(u - u_*)^\top A_{N,\mathrm{skew}}(v - v_*).
$$
1. *Convex-concavity, saddle point, and maximal monotonicity:* For every fixed $v$, $\phi_N(\cdot, v)$ is a finite-valued continuous convex function (absolute value of an affine functional plus a linear term); for every fixed $u$, $-\phi_N(u, \cdot)$ is finite-valued continuous convex. At $(u_*, v_*)$, $\phi_N(u, v_*) = \frac{r}{2\lambda\sqrt{N}}|w^\top(u - u_*)| \ge 0 = \phi_N(u_*, v_*) \ge -\frac{r}{2\lambda\sqrt{N}}|w^\top(v - v_*)| = \phi_N(u_*, v)$, so $(u_*, v_*)$ is a saddle point. Because $\phi_N$ is finite-valued convex-concave on $\mathbb{R}^N \times \mathbb{R}^N$, its saddle subdifferential $M_{\phi_N}$ is maximally monotone (Rockafellar, *Monotone operators associated with saddle-functions and minimax problems*, *Proc. Sympos. Pure Math.* 18, Part 1, 241–250, 1970, Theorem 2), so $J_{\lambda M_{\phi_N}}$ is single-valued everywhere.
2. *Diagonal resolvent coincidence:* Let $M_N^{(r)}(x) := \frac{1}{\lambda} A_N(x - u_*)$. Take any $y \in \mathbb{R}^N$ with $y_N = 0$, and let $x := J_{\lambda M_N^{(r)}}(y) = u_* + \frac{1}{2}(I + U_N)(y - u_*)$. By (L2-w),
   $$
   w^\top(x - u_*) = \frac{1}{2}(-1)^{N-1}(0 - (u_*)_N) = (-1)^N \frac{r}{2\sqrt{N}}.
   $$
   Assuming $R > 0$, $w^\top(x - u_*) \ne 0$, so $u \mapsto |w^\top(u - u_*)|$ is differentiable at $u = x$ with gradient $(-1)^N w$. Therefore,
   $$
   \frac{r}{2\lambda\sqrt{N}} \cdot (-1)^N w
   = \frac{1}{\lambda} w \big(w^\top(x - u_*)\big)
   = \frac{1}{\lambda} A_{N,\mathrm{sym}}(x - u_*).
   $$
   Using $A_{N,\mathrm{skew}}^\top = -A_{N,\mathrm{skew}}$, the saddle subdifferential at $(x, x)$ is single-valued and equals
   $$
   \begin{pmatrix}
   \nabla_u \phi_N(x, x) \\
   -\nabla_v \phi_N(x, x)
   \end{pmatrix}
   = \frac{1}{\lambda}
   \begin{pmatrix}
   A_{N,\mathrm{sym}}(x - u_*) + A_{N,\mathrm{skew}}(x - u_*) \\
   A_{N,\mathrm{sym}}(x - u_*) - A_{N,\mathrm{skew}}^\top(x - u_*)
   \end{pmatrix}
   = \begin{pmatrix}
   M_N^{(r)}(x) \\
   M_N^{(r)}(x)
   \end{pmatrix}
   = \frac{1}{\lambda}\begin{pmatrix} y - x \\ y - x \end{pmatrix}.
   $$
   By uniqueness of the resolvent of a maximally monotone operator, $J_{\lambda M_{\phi_N}}(y, y) = (x, x) = (J_{\lambda M_N^{(r)}}(y), J_{\lambda M_N^{(r)}}(y))$. (For $R = 0$, $r = 0$ and the same identity holds trivially with $x = y = 0$.)
3. *Exact gap evaluation:* Let any joint span-respecting resolvent algorithm on $\mathbb{R}^N \times \mathbb{R}^N$ start at $\tilde{y}_0 = (0, 0)$ and form $\tilde{y}_k \in \operatorname{span}\{G_{\phi_N}(\tilde{y}_0), \ldots, G_{\phi_N}(\tilde{y}_{k-1})\}$ ($1 \le k \le N-1$), where $G_{\phi_N}(\tilde{y}) = \tilde{y} - J_{\lambda M_{\phi_N}}(\tilde{y})$. By induction using step 2 and Theorem 2(a), every query stays on the diagonal subspace $\tilde{y}_k = (y_k, y_k)$ with $y_k \in \operatorname{span}\{e_1, \ldots, e_k\}$, so $(y_{N-1})_N = 0$ and $(u_N, v_N) = (x_N, x_N)$ with $|w^\top(x_N - u_*)| = \frac{r}{2\sqrt{N}}$. Hence
   $$
   \phi_N(u_N, v_*) - \phi_N(u_*, v_N)
   = \frac{r}{2\lambda\sqrt{N}}|w^\top(x_N - u_*)| + \frac{r}{2\lambda\sqrt{N}}|w^\top(x_N - u_*)|
   = \frac{r^2}{2\lambda N}
   = \frac{R^2}{4\lambda N}
   = \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda N}. \qquad \square
   $$

### Proof of Theorem 2(c) (General Deterministic Resolvent Algorithms Without Span Assumption, $d \ge 2N - 1$)
Let $d \ge 2N - 1$, and let $\mathcal{A}$ be **any** deterministic algorithm making $N$ sequential calls $x_k = J_{\lambda M}(y_{k-1})$ ($k = 1, \ldots, N$) to a maximally monotone resolvent oracle in $\mathbb{R}^d$, where $y_k = \mathcal{A}_k(y_0, x_1, \ldots, x_k)$ is an arbitrary deterministic function of the query history and without loss of generality $y_0 = 0$ (by translation invariance).

We construct an orthonormal family $e_1, \ldots, e_N \in \mathbb{R}^d$ adaptively:
- Choose any unit vector $e_1 \in \mathbb{R}^d$ and return $x_1 := \frac{R}{2\sqrt{N}} e_1$ (corresponding to $G(y_0) = -\frac{R}{2\sqrt{N}} e_1$).
- For $k = 1, \ldots, N - 1$: given the algorithm's query $y_k \in \mathbb{R}^d$, the subspace $\mathcal{W}_k := \operatorname{span}\{e_1, \ldots, e_k, y_1, \ldots, y_k\}$ has dimension at most $2k \le 2N - 2 < d$. Choose a unit vector $e_{k+1} \in \mathcal{W}_k^\perp$, and return
  $$
  x_{k+1} := \frac{1}{2} y_k + \frac{1}{2}\sum_{j=1}^{k} \langle e_j, y_k \rangle e_{j+1} + \frac{R}{2\sqrt{N}} e_1.
  \tag{Adv}
  $$
Now define the fixed linear operator $U := \sum_{j=1}^{N-1} e_{j+1} e_j^\top$ on $\mathbb{R}^d$, the target zero $x_* := \frac{R}{\sqrt{N}}\sum_{j=1}^{N} e_j$, and the fixed affine operator
$$
M(x) := \frac{1}{\lambda}(I - U)(I + U)^{-1}(x - x_*) \qquad (x \in \mathbb{R}^d).
$$
Let $V_N := \operatorname{span}\{e_1, \ldots, e_N\}$ and let $P_\perp$ be the orthogonal projection onto $V_N^\perp$.
1. *Maximal monotonicity and distance:* $V_N$ and $V_N^\perp$ are invariant orthogonal subspaces of $U$: on $V_N$, $(I - U)(I + U)^{-1}$ equals $A_N$ in the basis $\{e_1, \ldots, e_N\}$ (with symmetric part $w w^\top \succeq 0$); on $V_N^\perp$, $U = 0$ so $(I - U)(I + U)^{-1} = I_{V_N^\perp} \succ 0$. Hence $M$ is a single-valued affine maximally monotone operator on $\mathbb{R}^d$ with unique zero $x_*$ and $\|y_0 - x_*\| = R$.
2. *Exact oracle consistency:* For every $y \in \mathbb{R}^d$, $J_{\lambda M}(y) = x_* + \frac{1}{2}(I + U)(y - x_*) = \frac{1}{2}(I + U)y + \frac{1}{2}(I - U)x_* = \frac{1}{2}(I + U)y + \frac{R}{2\sqrt{N}} e_1$. For $k = 0$, $J_{\lambda M}(0) = \frac{R}{2\sqrt{N}} e_1 = x_1$. For $1 \le k \le N-1$, by construction $y_k \in \mathcal{W}_k \perp e_m$ for all $m \in \{k+1, \ldots, N\}$, so $\langle e_j, y_k \rangle = 0$ for all $j \ge k+1$. Therefore $U y_k = \sum_{j=1}^{k} \langle e_j, y_k \rangle e_{j+1}$, and $J_{\lambda M}(y_k)$ equals (Adv) identically! Because $\mathcal{A}$ is deterministic, $\mathcal{A}$ produces the exact same transcript $(y_0, x_1, \ldots, y_{N-1}, x_N)$ when run on the fixed operator $M$.
3. *Lower bound at step $N$:* For any $v \in \mathbb{R}^d$,
   $$
   \|v\|^2 - \|U v\|^2
   = \sum_{j=1}^{N} \langle e_j, v \rangle^2 + \|P_\perp v\|^2 - \sum_{j=1}^{N-1} \langle e_j, v \rangle^2
   = \langle e_N, v \rangle^2 + \|P_\perp v\|^2 \ge \langle e_N, v \rangle^2.
   $$
   Applying this to $v = y_{N-1} - x_*$ and noting $\langle e_N, y_{N-1} \rangle = 0$ (since $e_N \perp \mathcal{W}_{N-1} \ni y_{N-1}$ for $N \ge 2$, and $y_0 = 0$ for $N = 1$):
   $$
   \langle x_N - x_*, q_N \rangle
   = \frac{1}{4\lambda}\big(\|y_{N-1} - x_*\|^2 - \|U(y_{N-1} - x_*)\|^2\big)
   = \frac{1}{4\lambda}\left(\frac{R^2}{N} + \|P_\perp y_{N-1}\|^2\right)
   \ge \frac{R^2}{4\lambda N}. \qquad \square
   $$

---

## 5. Proof of Theorem 3 ($N = 2$ GPPM Phase Diagram and Sharp Separation from Standard PPM)

### Part (a): Complete Exact $N = 2$ GPPM Phase Diagram for All $h \in \mathbb{R}$
For $N = 2$, a GPPM (GPPM) is parameterized by a single scalar $h := h_{1,1} \in \mathbb{R}$:
$$
x_1 = J_{\lambda M}(y_0), \qquad y_1 = y_0 - \lambda h q_1, \qquad x_2 = J_{\lambda M}(y_1).
$$
Let $c_2^*(h) := \sup_{M \in \mathcal{M}(\mathcal{H}),\, \|y_0 - x_*\| \le R} \frac{\lambda}{R^2}\langle x_2 - x_*, q_2 \rangle$ (for $R > 0$, $\dim\mathcal{H} \ge 2$). In Kim's Gram matrix $Z \in \mathbb{S}_+^3$ with basis $(g_1, g_2, \frac{y_0 - x_*}{R})$, any dual multipliers $a \ge 0$ (for $A_{1,2}(h)$) and $b_1 \ge 0$ (for $B_1$) such that
$$
S_2(h; a, b_1, c) := a A_{1,2}(h) + b_1 B_1 + B_2(h) + c C
= \begin{pmatrix}
a(1 - h) + b_1 & a(\frac{h}{2} - 1) + \frac{h}{2} & -\frac{b_1}{2} \\
a(\frac{h}{2} - 1) + \frac{h}{2} & a + 1 & -\frac{1}{2} \\
-\frac{b_1}{2} & -\frac{1}{2} & c
\end{pmatrix} \succeq 0
$$
certify $c_2^*(h) \le c$. Throughout this section, for a column vector $v$, we abbreviate the rank-1 symmetric outer product $v v^\top$ as $v^{\otimes 2}$. We exhibit exact rational $LDL^\top$ dual certificates and matching primal witnesses across all five regimes covering $\mathbb{R}$:

| Regime | Exact $c_2^*(h)$ | Dual $(a, b_1)$ | Exact Factorization of $S_2(h; a, b_1, c)$ | Tight Witness (Normalized $R = \lambda = 1$) | $d_{\min}$ |
| :--- | :--- | :--- | :--- | :--- | :---: |
| $h \le -1$ | $\dfrac{(h-1)^2}{4}$ | $\left(0,\, \dfrac{h(h-1)}{2}\right)$ | $\left(\frac{h}{2} u_1 + u_2 - \frac{1}{2} u_3\right)^{\otimes 2} + \frac{h(h-2)}{4}(u_1 - u_3)^{\otimes 2}$ | 1D: $g_1 = 1,\; g_2 = \frac{1-h}{2}$ ($f(u) = \iota_{[0,\infty)}(u) + \frac{1-h}{2} u$) | $1$ |
| $-1 \le h \le -\frac{1}{2}$ | $-h$ | $\left(-\dfrac{1+h}{h},\, -2h - 1\right)$ | $\left(-\frac{1}{h}\right)\left(\left(-1 - \frac{h}{2}\right) u_1 + u_2 + \frac{h}{2} u_3\right)^{\otimes 2} + \left(-\frac{3h}{4}\right)(u_1 - u_3)^{\otimes 2}$ | 1D: $g_1 = 1,\; g_2 = 1$ ($f(u) = \iota_{[0,\infty)}(u) + u$) | $1$ |
| $-\frac{1}{2} \le h \le 1$ | $\dfrac{1}{4(h+1)}$ | $(1, 0)$ | $2\left(\frac{h-1}{2} u_1 + u_2 - \frac{1}{4} u_3\right)^{\otimes 2} + \frac{(1-h)(h+1)}{2}\left(u_1 - \frac{1}{2(h+1)} u_3\right)^{\otimes 2}$ | 1D: $g_1 = g_2 = \frac{1}{2(h+1)}$ ($f(u) = \frac{1}{2(h+1)}|u|$) | $1$ |
| $1 \le h \le 2$ | $\dfrac{h}{8}$ | $\left(\dfrac{2-h}{h},\, h - 1\right)$ | $\dfrac{2}{h}\left((h-1) u_1 + u_2 - \dfrac{h}{4} u_3\right)^{\otimes 2}$ (rank-1) | 2D: $e_0 = (1,0),\; g_1 = \left(\frac{1}{4}, \frac{\sqrt{3}}{4}\right),\; g_2 = \left(\frac{1}{4}, -\frac{(h-1)\sqrt{3}}{4}\right)$ | $2$ on $(1,2)$ |
| $h \ge 2$ | $\dfrac{(h-1)^2}{4}$ | $\left(0,\, \dfrac{h(h-1)}{2}\right)$ | $\left(\frac{h}{2} u_1 + u_2 - \frac{1}{2} u_3\right)^{\otimes 2} + \frac{h(h-2)}{4}(u_1 - u_3)^{\otimes 2}$ | 1D: $g_1 = 1,\; g_2 = -\frac{h-1}{2}$ ($f(u) = \iota_{(-\infty,0]}(u) - \frac{h-1}{2} u$) | $1$ |

*Explicit verification of every regime:*
1. **$h \le -1$ and $h \ge 2$:** Here $a = 0$, $b_1 = \frac{h(h-1)}{2} \ge 0$, and $h(h-2) \ge 0$ (with equality only at $h = 2$, where $b_1 = 1$, $c = \frac{1}{4}$, and $S_2 = (u_1 + u_2 - \frac{1}{2} u_3)^{\otimes 2}$). Expanding the two rank-1 outer products gives entrywise: $(1,1) = \frac{h^2}{4} + \frac{h(h-2)}{4} = \frac{h(h-1)}{2} = b_1$, $(1,2) = \frac{h}{2}$, $(2,2) = 1$, $(2,3) = -\frac{1}{2}$, $(1,3) = -\frac{h}{4} - \frac{h(h-2)}{4} = -\frac{h(h-1)}{4} = -\frac{b_1}{2}$, and $(3,3) = \frac{1}{4} + \frac{h(h-2)}{4} = \frac{(h-1)^2}{4} = c$, verifying the exact identity
   $$
   S_2\left(h; 0, \frac{h(h-1)}{2}, \frac{(h-1)^2}{4}\right)
   = \left(\frac{h}{2} u_1 + u_2 - \frac{1}{2} u_3\right)^{\otimes 2} + \frac{h(h-2)}{4}(u_1 - u_3)^{\otimes 2} \succeq 0.
   $$
   Primal 1D convex witness: $x_0 = 1, x_* = 0$.
   - For $h \le -1$: $f(u) = \iota_{[0,\infty)}(u) + \frac{1-h}{2} u$ has $\partial f(0) = (-\infty, \frac{1-h}{2}] \ni 1$ (since $\frac{1-h}{2} \ge 1$), giving $x_1 = 0, g_1 = 1$, $y_1 = 1 - h \ge 2$, $x_2 = 1 - h - \frac{1-h}{2} = \frac{1-h}{2} > 0$, $g_2 = \frac{1-h}{2}$, and $x_2 g_2 = \frac{(h-1)^2}{4}$.
   - For $h \ge 2$: $f(u) = \iota_{(-\infty,0]}(u) - \frac{h-1}{2} u$ has $\partial f(0) = [-\frac{h-1}{2}, +\infty) \ni 1$, giving $x_1 = 0, g_1 = 1$, $y_1 = 1 - h \le -1$, $x_2 = -\frac{h-1}{2} < 0$, $g_2 = -\frac{h-1}{2}$, and $x_2 g_2 = \frac{(h-1)^2}{4}$.

2. **$-1 \le h \le -\frac{1}{2}$:** Here $a = -\frac{1+h}{h} \ge 0$, $b_1 = -2h - 1 \ge 0$, $c = -h > 0$, and $m_{11} = a + 1 = -\frac{1}{h} > 0$. Compute the exact pivots:
   - $m_{01} = -\frac{1+h}{h}\left(\frac{h}{2}-1\right) + \frac{h}{2} = \frac{1}{h} + \frac{1}{2}$,
   - $m_{00} = -\frac{1+h}{h}(1-h) - 2h - 1 = -\frac{1}{h} - 1 - h$,
   - Schur complement of $m_{11} = -\frac{1}{h}$:
     $$
     s_{00} = m_{00} - \frac{m_{01}^2}{m_{11}} = -\frac{1}{h} - 1 - h + h\left(\frac{1}{h} + \frac{1}{2}\right)^2 = -\frac{3}{4} h,
     $$
     $$
     s_{02} = -\frac{b_1}{2} - \frac{m_{01}(-1/2)}{m_{11}} = \frac{2h + 1}{2} - \frac{h}{2}\left(\frac{1}{h} + \frac{1}{2}\right) = \frac{3}{4} h,
     $$
     $$
     s_{22} = c - \frac{1/4}{m_{11}} = -h + \frac{h}{4} = -\frac{3}{4} h.
     $$
   Since $-h > 0$, this yields the exact rank-2 sum-of-squares factorization
   $$
   S_2\left(h; -\frac{1+h}{h}, -2h - 1, -h\right)
   = \left(-\frac{1}{h}\right)\left(\left(-1 - \frac{h}{2}\right) u_1 + u_2 + \frac{h}{2} u_3\right)^{\otimes 2}
     + \left(-\frac{3h}{4}\right)(u_1 - u_3)^{\otimes 2} \succeq 0.
   $$
   Primal 1D convex witness: $f(u) = \iota_{[0,\infty)}(u) + u$ with $x_0 = 1, x_* = 0$: $x_1 = 0, g_1 = 1 \in \partial f(0) = (-\infty, 1]$, $y_1 = 1 - h \ge \frac{3}{2}$, $x_2 = -h > 0$, $g_2 = 1$, achieving $x_2 g_2 = -h$.

3. **$-\frac{1}{2} \le h \le 1$:** Here $a = 1, b_1 = 0, c = \frac{1}{4(h+1)}$, $m_{11} = 2$, $m_{01} = h - 1$, $m_{00} = 1 - h$. Check the Schur complement of $m_{11} = 2$:
   - $s_{00} = (1 - h) - \frac{(h-1)^2}{2} = \frac{(1-h)(h+1)}{2} \ge 0$,
   - $s_{02} = 0 - \frac{(h-1)(-1/2)}{2} = -\frac{1-h}{4}$,
   - $s_{22} = \frac{1}{4(h+1)} - \frac{1}{8} = \frac{1-h}{8(h+1)} \ge 0$, and $s_{00} s_{22} = \frac{(1-h)^2}{16} = s_{02}^2$.
   Hence for $-\frac{1}{2} \le h < 1$,
   $$
   S_2\left(h; 1, 0, \frac{1}{4(h+1)}\right)
   = 2\left(\frac{h-1}{2} u_1 + u_2 - \frac{1}{4} u_3\right)^{\otimes 2}
     + \frac{(1-h)(h+1)}{2}\left(u_1 - \frac{1}{2(h+1)} u_3\right)^{\otimes 2} \succeq 0,
   $$
   and at $h = 1$ the second term vanishes identically (rank-1). Primal 1D convex witness: $f(u) = \frac{1}{2(h+1)}|u|$, giving $x_1 = 1 - \frac{1}{2(h+1)} = \frac{2h+1}{2(h+1)} \ge 0$, $g_1 = \frac{1}{2(h+1)}$, $y_1 = 1 - \frac{h}{2(h+1)}$, $x_2 = \frac{1}{2} > 0$, $g_2 = \frac{1}{2(h+1)}$, and $x_2 g_2 = \frac{1}{4(h+1)}$.

4. **$1 \le h \le 2$:** Here $a = \frac{2-h}{h} \ge 0$, $b_1 = h - 1 \ge 0$, $c = \frac{h}{8}$. Direct expansion verifies the exact rank-1 identity
   $$
   S_2\left(h; \frac{2-h}{h}, h - 1, \frac{h}{8}\right)
   = \frac{2}{h}\left((h-1) u_1 + u_2 - \frac{h}{4} u_3\right)^{\otimes 2} \succeq 0.
   $$
   Primal 2D monotone witness: $e_0 = (1, 0)$, $g_1 = \left(\frac{1}{4}, \frac{\sqrt{3}}{4}\right)$, $g_2 = \left(\frac{1}{4}, -\frac{(h-1)\sqrt{3}}{4}\right)$, $x_1 = e_0 - g_1 = \left(\frac{3}{4}, -\frac{\sqrt{3}}{4}\right)$, $x_2 = e_0 - h g_1 - g_2 = \left(\frac{3-h}{4}, -\frac{\sqrt{3}}{4}\right)$. Verify all monotonicity conditions:
   - $\langle x_1, g_1 \rangle = \frac{3}{16} - \frac{3}{16} = 0$,
   - $\langle x_1 - x_2, g_1 - g_2 \rangle = \left\langle \left(\frac{h}{4}, 0\right), \left(0, \frac{h\sqrt{3}}{4}\right) \right\rangle = 0$,
   - $\langle x_2, g_2 \rangle = \frac{3-h}{16} + \frac{3(h-1)}{16} = \frac{2h}{16} = \frac{h}{8} > 0$.
   By Ryu–Taylor–Bergeling–Giselsson (2020, Fact 1 / Zorn's lemma extension), the finite monotone set $\{(0,0), (x_1, g_1), (x_2, g_2)\}$ extends to a maximally monotone operator on $\mathbb{R}^2$.

   *Proof that $d_{\min} = 2$ for every $h \in (1, 2)$:* Suppose a 1D monotone witness $(g_1, g_2) \in \mathbb{R}^2$ (with $e_0 = 1$) attained $\langle x_2, g_2 \rangle = \frac{h}{8}$. Since $b_1 = h - 1 > 0$ and $a = \frac{2-h}{h} > 0$, complementary slackness against $S_2 \succeq 0$ requires $x_1 g_1 = (1 - g_1) g_1 = 0$ and $(h-1)g_1 + g_2 = \frac{h}{4}$.
   - If $g_1 = 0$, then $g_2 = \frac{h}{4}$, $x_1 = 1$, $x_2 = 1 - \frac{h}{4}$, and $(x_1 - x_2)(g_1 - g_2) = -\frac{h^2}{16} < 0$, contradicting monotonicity.
   - If $g_1 = 1$, then $g_2 = \frac{h}{4} - (h - 1) = 1 - \frac{3h}{4}$ and $x_2 = 1 - h - g_2 = -\frac{h}{4} < 0$, so $x_2 g_2 = -\frac{h}{4}(1 - \frac{3h}{4}) = \frac{h(3h - 4)}{16} < \frac{h}{8}$ for all $h < 2$ (indeed $\frac{3h-4}{16} - \frac{1}{8} = \frac{3(h-2)}{16} < 0$), contradiction!
   Hence no 1D monotone operator attains $\frac{h}{8}$ for $h \in (1, 2)$.

5. *Unique global minimizer:* Comparing the five continuous branches, $c_2^*(h)$ is strictly decreasing on $(-\infty, 1]$ and strictly increasing on $[1, \infty)$, so $h^* = 1$ is the unique global minimizer with $c_2^*(1) = \frac{1}{8} = \frac{1}{4 \cdot 2}$. $\square$

### Part (b): Exact $N = 3$ Standard PPM Value $\frac{27}{256}\frac{R^2}{\lambda}$
For standard PPM ($h_{i,i} = 1$, $h_{i,k} = 0$ for $k < i$) at $N = 3$, set $a_{1,2} = \frac{3}{8}$, $a_{2,3} = \frac{5}{3}$, $b_1 = \frac{9}{64}$, $c = \frac{27}{256}$ (and all other multipliers $0$). Direct rational computation yields
$$
S_{\mathrm{PPM},3}
:= \frac{3}{8} A_{1,2} + \frac{5}{3} A_{2,3} + \frac{9}{64} B_1 + B_3 + \frac{27}{256} C
= \begin{pmatrix}
\frac{9}{64} & -\frac{3}{16} & \frac{1}{2} & -\frac{9}{128} \\[4pt]
-\frac{3}{16} & \frac{3}{8} & -\frac{1}{3} & 0 \\[4pt]
\frac{1}{2} & -\frac{1}{3} & \frac{8}{3} & -\frac{1}{2} \\[4pt]
-\frac{9}{128} & 0 & -\frac{1}{2} & \frac{27}{256}
\end{pmatrix}.
$$
This matrix admits the exact rank-2 rational $LDL^\top$ factorization
$$
S_{\mathrm{PPM},3}
= \frac{9}{64}\left(u_1 - \frac{4}{3} u_2 + \frac{32}{9} u_3 - \frac{1}{2} u_4\right)^{\otimes 2}
+ \frac{1}{8}\left(u_2 + \frac{8}{3} u_3 - \frac{3}{4} u_4\right)^{\otimes 2} \succeq 0,
$$
proving $\langle x_3 - x_*, q_3 \rangle \le \frac{27}{256}\frac{R^2}{\lambda}$.

For matching tightness in $\mathbb{R}^2$ (normalized $R = \lambda = 1$, $x_0 = (1, 0)$, $x_* = (0, 0)$), define in $\mathbb{Q}(\sqrt{7})^2$:
$$
g_1 = \left(\frac{1}{8},\, \frac{\sqrt{7}}{8}\right), \qquad
g_2 = \left(\frac{15}{64},\, \frac{3\sqrt{7}}{64}\right), \qquad
g_3 = \left(\frac{99}{512},\, -\frac{9\sqrt{7}}{512}\right),
$$
with $x_k = x_0 - \sum_{j=1}^{k} g_j$. Direct arithmetic in $\mathbb{Q}(\sqrt{7})$ gives:
- $\langle x_1, g_1 \rangle = \frac{7}{8}\cdot\frac{1}{8} - \frac{7}{64} = 0$,
- $\langle x_2, g_2 \rangle = \frac{41}{64}\cdot\frac{15}{64} - \frac{11\cdot 3 \cdot 7}{64^2} = \frac{615 - 231}{4096} = \frac{384}{4096} = \frac{3}{32} > 0$,
- $\langle x_3, g_3 \rangle = \frac{229}{512}\cdot\frac{99}{512} + \frac{79\cdot 9 \cdot 7}{512^2} = \frac{22671 + 4977}{262144} = \frac{27648}{262144} = \frac{27}{256}$,
- $\langle x_1 - x_2, g_1 - g_2 \rangle = \langle g_2, g_1 - g_2 \rangle = \frac{15(-7) + 7\cdot 3\cdot 5}{64^2} = 0$,
- $\langle x_2 - x_3, g_2 - g_3 \rangle = \langle g_3, g_2 - g_3 \rangle = \frac{99\cdot 21 + 7(-9)(33)}{512^2} = 0$,
- $\langle x_1 - x_3, g_1 - g_3 \rangle = \langle g_2 + g_3, g_1 - g_3 \rangle = \frac{219(-35) + 7\cdot 15\cdot 73}{512^2} = \frac{-7665 + 7665}{512^2} = 0$.
Thus the exact $N = 3$ worst-case monotone operator pairing for Standard PPM is $\sup_{M \in \mathcal{M},\, \|y_0 - x_*\| \le R} \langle x_3 - x_*, q_3 \rangle = \frac{27}{256}\frac{R^2}{\lambda} = \frac{81}{64}\cdot\frac{R^2}{4\lambda\cdot 3}$, which strictly exceeds $\frac{R^2}{4\lambda \cdot 3}$ for every $R > 0$. $\square$

### Part (c): Universal Standard PPM Upper Bound and Strict All-$N \ge 3$ Separation
**Upper bound for Standard PPM (all $N \ge 1$).** For standard PPM, $x_{k-1} - x_k = \lambda q_k$ ($1 \le k \le N$), so monotonicity gives $\lambda \langle q_k, q_{k-1} - q_k \rangle = \langle x_{k-1} - x_k, q_{k-1} - q_k \rangle \ge 0$, whence $\|q_k\| \le \|q_{k-1}\|$ by Cauchy–Schwarz and therefore $\|q_k\| \ge \|q_N\|$ for all $1 \le k \le N$. Expanding $\|x_{k-1} - x_*\|^2 = \|x_k - x_* + \lambda q_k\|^2$ and summing over $k = 1, \ldots, N$ yields
$$
\|x_N - x_*\|^2 + 2\lambda \sum_{k=1}^{N} \langle x_k - x_*, q_k \rangle + \lambda^2 \sum_{k=1}^{N} \|q_k\|^2 = \|x_0 - x_*\|^2 \le R^2.
$$
Dropping $\langle x_k - x_*, q_k \rangle \ge 0$ for $1 \le k \le N-1$ and bounding $\sum_{k=1}^{N} \|q_k\|^2 \ge N\|q_N\|^2$ gives
$$
\|x_N - x_*\|^2 + N \lambda^2 \|q_N\|^2 + 2\lambda \langle x_N - x_*, q_N \rangle \le R^2.
$$
By AM–GM and Cauchy–Schwarz, $\|x_N - x_*\|^2 + N \lambda^2 \|q_N\|^2 \ge 2\sqrt{N}\lambda \|x_N - x_*\|\|q_N\| \ge 2\sqrt{N}\lambda \langle x_N - x_*, q_N \rangle$, so
$$
2(\sqrt{N} + 1)\lambda \langle x_N - x_*, q_N \rangle \le R^2
\quad\Longrightarrow\quad
\langle x_N - x_*, q_N \rangle \le \frac{R^2}{2\lambda(\sqrt{N} + 1)} \qquad (\forall N \ge 1).
$$

**Strict violation of Kim's $\frac{R^2}{4\lambda N}$ rate by Standard PPM for every $N \ge 3$ (rational 2D witness).** Fix any $N \ge 3$ and identify $\mathbb{R}^2 \cong \mathbb{C}$ with $x_0 = 1$, $x_* = 0$, $R = \lambda = 1$ (scaling by $R$ and $\lambda$ recovers the general case). Set $\omega := \frac{1}{N} \in \mathbb{Q}$ and define:
$$
x_k := (1 + i\omega)^{-k}, \quad q_k := i\omega x_k \quad (1 \le k \le N-1),
\qquad
q_N := \frac{1 + i}{2}\omega x_{N-1}, \quad x_N := x_{N-1} - q_N.
$$
Every $x_k, q_k \in \mathbb{Q}(i) = \mathbb{Q}^2$, and $x_{k-1} - x_k = q_k$ for all $1 \le k \le N$ (since $(1 + i\omega)^{-(k-1)} - (1 + i\omega)^{-k} = i\omega (1 + i\omega)^{-k} = q_k$). We verify all monotonicity constraints:
1. For $1 \le k \le N-1$: $\langle x_k, q_k \rangle = \operatorname{Re}(\overline{x_k} \cdot i\omega x_k) = 0$.
2. For $1 \le j < k \le N-1$: $\langle x_j - x_k, q_j - q_k \rangle = \operatorname{Re}\big(\overline{(x_j - x_k)} \cdot i\omega(x_j - x_k)\big) = 0$.
3. For $1 \le k \le N-1$ and $j = N$: write $m := N - 1 - k \in \{0, 1, \ldots, N - 2\}$ and $u_m := (1 + i\omega)^m = a_m + i b_m \in \mathbb{Q}(i)$, so $x_k = u_m x_{N-1}$ and $q_k = i\omega u_m x_{N-1}$. Dividing by $\omega |x_{N-1}|^2 > 0$:
   $$
   \begin{aligned}
   P_m &:= \frac{\langle x_k - x_N, q_k - q_N \rangle}{\omega |x_{N-1}|^2}
   = \operatorname{Re}\!\left[\left(\overline{u_m} - 1 + \frac{1 - i}{2}\omega\right)\left(i u_m - \frac{1 + i}{2}\right)\right] \\
   &= -\frac{a_m + b_m}{2} + b_m + \frac{1}{2} + \frac{\omega}{2}(a_m - b_m) - \frac{\omega}{2}
   = \frac{1 - \omega}{2}(1 - a_m + b_m)
   = \frac{N - 1}{2N}(1 - a_m + b_m).
   \end{aligned}
   $$
   We prove $a_m > 0$ and $b_m \ge 0$ for every $0 \le m \le N-2$ purely algebraically from the binomial expansion:
   $$
   a_m = \sum_{j=0}^{\lfloor m/2 \rfloor} (-1)^j \binom{m}{2j} N^{-2j}, \qquad
   b_m = \sum_{j=0}^{\lfloor (m-1)/2 \rfloor} (-1)^j \binom{m}{2j+1} N^{-(2j+1)}.
   $$
   The magnitudes of consecutive terms strictly decrease because for $m \le N-2$:
   $$
   \frac{\binom{m}{2j+2} N^{-(2j+2)}}{\binom{m}{2j} N^{-2j}} = \frac{(m-2j)(m-2j-1)}{(2j+1)(2j+2) N^2} < \frac{1}{2} < 1, \qquad
   \frac{\binom{m}{2j+3} N^{-(2j+3)}}{\binom{m}{2j+1} N^{-(2j+1)}} = \frac{(m-2j-1)(m-2j-2)}{(2j+2)(2j+3) N^2} < \frac{1}{6} < 1.
   $$
   Hence $a_m \ge 1 - \binom{m}{2} N^{-2} > \frac{1}{2} > 0$ and $b_m \ge \frac{m}{N} - \binom{m}{3} N^{-3} \ge 0$ for all $0 \le m \le N-2$. Since $u_{m+1} = (1 + i/N) u_m$, we have $a_{m+1} = a_m - \frac{1}{N} b_m$ and $b_{m+1} = b_m + \frac{1}{N} a_m$, so
   $$
   (1 - a_{m+1} + b_{m+1}) - (1 - a_m + b_m) = \frac{a_m + b_m}{N} > 0 \qquad (0 \le m \le N-3).
   $$
   Starting from $1 - a_0 + b_0 = 0$, induction gives $1 - a_m + b_m \ge 0$ and hence $P_m \ge 0$ for all $0 \le m \le N-2$.
4. At step $N$, compute $\langle x_N, q_N \rangle$:
   $$
   \langle x_N, q_N \rangle
   = \operatorname{Re}\!\left[\left(1 - \frac{1-i}{2}\omega\right)\frac{1+i}{2}\omega\right]|x_{N-1}|^2
   = \frac{\omega(1 - \omega)}{2}(1 + \omega^2)^{-(N-1)}
   = \frac{1}{2N}\left(1 - \frac{1}{N}\right)\left(1 + \frac{1}{N^2}\right)^{-(N-1)}.
   $$
   By the binomial/geometric bound, for every $N \ge 3$,
   $$
   \left(1 + \frac{1}{N^2}\right)^{N-1}
   = \sum_{k=0}^{N-1} \binom{N-1}{k} N^{-2k}
   \le 1 + \sum_{k=1}^{N-1} \left(\frac{N-1}{N^2}\right)^k
   < \frac{1}{1 - \frac{N-1}{N^2}} = \frac{N^2}{N^2 - N + 1},
   $$
   so
   $$
   \frac{\langle x_N, q_N \rangle}{1 / (4N)}
   = 2\left(1 - \frac{1}{N}\right)\left(1 + \frac{1}{N^2}\right)^{-(N-1)}
   > 2\left(1 - \frac{1}{N}\right)\left(1 - \frac{1}{N} + \frac{1}{N^2}\right)
   \ge 2 \cdot \frac{2}{3} \cdot \frac{7}{9} = \frac{28}{27} > 1
   $$
   (since both factors $1 - \frac{1}{N}$ and $1 - \frac{1}{N} + \frac{1}{N^2}$ are positive and strictly increasing for $N \ge 3$), and the ratio converges to $2$ as $N \to \infty$. Thus Standard PPM strictly violates Kim's $\frac{R^2}{4\lambda N}$ rate for every $N \ge 3$. $\square$

---

## 6. Proof of Theorem 4 (Preconditioned Operator-Splitting Transfers and Exact Accelerated Forward Bound for $\beta$-Cocoercive Operators)

### Part (a): Preconditioned APPM (Kim Remark 2.1 and Section 6)
Let $L \in \mathcal{B}(\mathcal{H}, \mathcal{H})$ be bounded and invertible, $P := (L L^*)^{-1} \succ 0$ with $\|z\|_P^2 := \langle P z, z \rangle$, and $M \in \mathcal{M}(\mathcal{H})$. Then $\tilde{M} := L^* M L \in \mathcal{M}(\mathcal{H})$ (Kim, Remark 2.1). Applying APPM to $\tilde{M}$ from $\tilde{x}_0 = L^{-1} x_0$ with $\tilde{x}_* = L^{-1} x_* \in X_*(\tilde{M})$ generates $\tilde{x}_i = L^{-1} x_i$, $\tilde{y}_i = L^{-1} y_i$, and $\tilde{q}_i = \frac{1}{\lambda}(\tilde{y}_{i-1} - \tilde{x}_i) = L^* q_i \in \tilde{M}(\tilde{x}_i)$ where $q_i := \frac{1}{\lambda} P(y_{i-1} - x_i) \in M(x_i)$. Because $\|\tilde{x}_0 - \tilde{x}_*\|^2 = \|x_0 - x_*\|_P^2$ and $\langle \tilde{x}_N - \tilde{x}_*, \tilde{q}_N \rangle = \langle x_N - x_*, q_N \rangle$, Theorem 1 immediately yields:
$$
\langle x_N - x_*, q_N \rangle \le \frac{\|x_0 - x_*\|_P^2}{4\lambda N} \qquad (\forall N \ge 1).
$$
In particular:
- **Accelerated Proximal Method of Multipliers (Kim Section 6.1):** For $L(u, v) = f(u) + \langle v, Au - b \rangle$ ($P = I$), $L(u_N, v_*) - L(u_*, v_N) \le \frac{\|u_0 - u_*\|^2 + \|v_0 - v_*\|^2}{4\lambda N}$ for all $N \ge 1$.
- **Accelerated PDHG / Chambolle–Pock (Kim Section 6.2, Corollary 6.1):** For $\phi(u, v) = f(u) + \langle K u, v \rangle - g^*(v)$ with $\lambda = 1$ and $P = \begin{pmatrix} \frac{1}{\tau} I & -K^* \\ -K & \frac{1}{\sigma} I \end{pmatrix} \succ 0$ ($\tau \sigma \|K\|^2 < 1$),
  $$
  \phi(u_N, v_*) - \phi(u_*, v_N) \le \frac{\|(u_0 - u_*, v_0 - v_*)\|_P^2}{4 N} \qquad (\forall N \ge 1).
  $$
- **Accelerated DRS (Kim Section 6.3, Corollary 6.2):** For the lifted maximally monotone operator $M_{\rho, M_1, M_2}$, Theorem 1 bounds the lifted-variable pairing $\langle \nu_N - \nu_*, q_N \rangle \le \frac{\|\nu_0 - \nu_*\|^2}{4 N}$ for all $N \ge 1$ (with $\lambda = 1$).
- **Accelerated ADMM (Kim Section 6.4, Eq. (56) and Corollary 6.3 — Explicit Lifted Initialization Correction):** Under Kim's displayed ADMM update order (where $x_1$ is computed first), Kim's Eq. (56) defines the lifted DRS iterate by $\nu_i := \hat{\nu}_i + \rho(A x_{i+1} - c)$ ($i \ge 0$), with lifted operator selection $q_N = \eta_{N-1} - \nu_N = -\rho(A x_{N+1} + B z_N - c)$ (for $\lambda = 1$). Theorem 1 therefore yields the exact lifted pairing bound
  $$
  \langle \nu_N - \nu_*, q_N \rangle = \langle \nu_N - \nu_*, -\rho(A x_{N+1} + B z_N - c) \rangle \le \frac{\|\nu_0 - \nu_*\|^2}{4 N} \qquad (\forall N \ge 1),
  $$
  where the initial radius uses the **actual lifted iterate $\nu_0 = \hat{\nu}_0 + \rho(A x_1 - c)$** (involving the first computed $x_1$, rather than $x_0$ as printed in Kim's Corollary 6.3). Indeed, using $x_0$ instead of $x_1$ can produce a false radius: for the 1D problem $f(x) = \frac{1}{2} x^2$, $g = \iota_{\{0\}}$, $A = 1$, $B = c = 0$, $\rho = 1$ (unique lifted zero $\nu_* = 0$) initialized at $\hat{\nu}_0 = 1$ and $x_0 = -1$, the printed $x_0$-expression gives $\hat{\nu}_0 + \rho(A x_0 - c) = 0$ (zero radius), whereas Kim's displayed updates give $x_1 = -\frac{1}{2}$, actual lifted initialization $\nu_0 = 1 - \frac{1}{2} = \frac{1}{2}$, $\nu_1 = \frac{1}{4}$, $q_1 = \frac{1}{4}$, and lifted pairing $\langle \nu_1 - \nu_*, q_1 \rangle = \frac{1}{16} = \frac{\|\nu_0 - \nu_*\|^2}{4}$ at $N = 1$ (exact tightness with $\nu_0 = \frac{1}{2}$, violating the false $0$ radius).

### Part (b): Exact Bound for the Accelerated Forward Method on $\beta$-Cocoercive Operators (Kim Section 7 — Direct Corollary of Lieder's Identity)
Let $T \in \mathcal{C}_\beta(\mathcal{H})$ be $\beta$-cocoercive ($\beta > 0$), i.e., $\langle y - y', T(y) - T(y') \rangle \ge \beta \|T(y) - T(y')\|^2$ for all $y, y' \in \mathcal{H}$, with zero $x_* \in T^{-1}(0)$ satisfying $\|y_0 - x_*\| \le R$. By Kim Section 7 (Eq. (67)), $T = M_\beta := \frac{1}{\beta}(I - J_{\beta M})$ is the Yosida approximation of a maximally monotone operator $M \in \mathcal{M}(\mathcal{H})$ with $X_*(M) = T^{-1}(0)$. Running Kim's Accelerated Forward Method (APPM on $M$ with $\lambda = \beta$) satisfies $x_i = J_{\beta M}(y_{i-1}) = y_{i-1} - \beta T(y_{i-1})$ and $q_i = T(y_{i-1}) \in M(x_i)$ for every $i \ge 1$, so
$$
\langle y_{N-1} - x_*, T(y_{N-1}) \rangle = \langle x_N - x_*, q_N \rangle + \beta \|q_N\|^2.
$$
- **Case $N = 1$:** By $\beta$-cocoercivity at $(y_0, x_*)$, $\beta \|T(y_0)\|^2 \le \langle y_0 - x_*, T(y_0) \rangle \le \|y_0 - x_*\|\|T(y_0)\|$, hence $\|T(y_0)\| \le \frac{R}{\beta}$ and $\langle y_0 - x_*, T(y_0) \rangle \le \frac{R^2}{\beta}$. Tightness is attained in $d = 1$ by $T(y) = \frac{1}{\beta}(y - x_*)$ ($y_0 = R, x_* = 0$).
- **Case $N \ge 2$:** Directly from Lieder's weighted identity (Step 1 of Theorem 1 with $\lambda = \beta$, completing the square at $z = y_{N-1}$ with $N - 1$ in the denominator),
  $$
  \frac{1}{N}\sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
  = \langle y_0 - x_*, q_N \rangle - \beta N \|q_N\|^2 - \langle x_N - x_*, q_N \rangle.
  $$
  Adding $\beta(N - 1)\left\|q_N - \frac{y_0 - x_*}{2\beta(N-1)}\right\|^2 = \beta(N-1)\|q_N\|^2 - \langle y_0 - x_*, q_N \rangle + \frac{\|y_0 - x_*\|^2}{4\beta(N-1)}$ to both sides gives the exact rank-1 sum-of-squares identity
  $$
  \frac{\|y_0 - x_*\|^2}{4\beta(N - 1)} - \langle y_{N-1} - x_*, T(y_{N-1}) \rangle
  = \frac{1}{N}\sum_{i=2}^{N} (i-1)i \langle x_{i-1} - x_i, q_{i-1} - q_i \rangle
    + \beta(N - 1)\left\|q_N - \frac{y_0 - x_*}{2\beta(N - 1)}\right\|^2 \ge 0.
  $$
  *(Equivalently, in Kim's Gram matrix $Z$, $\sum_{i=2}^{N} \frac{(i-1)i}{N} A_{i-1,i}(h^{\mathrm{APPM}}) + B_N(h^{\mathrm{APPM}}) - u_N u_N^\top + \frac{1}{4(N-1)} C = (N-1)\big(u_N - \frac{1}{2(N-1)} u_{N+1}\big)^{\otimes 2} \succeq 0$.)*
  Hence for every $N \ge 2$:
  $$
  \langle y_{N-1} - x_*, T(y_{N-1}) \rangle \le \frac{\|y_0 - x_*\|^2}{4\beta(N - 1)} \le \frac{R^2}{4\beta(N - 1)}.
  $$
  **Exact tightness for every $N \ge 2$ in $d = 1$:** Let $c := \frac{R}{2\beta(N-1)}$ and define the Huber gradient $T(y) := \operatorname{clip}_{[-c, c]}(y/\beta)$ (the exact Yosida approximation of $\partial(c|x|)$, hence $\beta$-cocoercive with $T(0) = 0$). Starting from $y_0 = R$, we have $y_k = R\big(1 - \frac{k}{2(N-1)}\big) \ge \frac{R}{2} \ge \beta c = \frac{R}{2(N-1)}$ for every $0 \le k \le N - 1$ (since $N \ge 2$). Hence $T(y_k) = c$ is constant across all $k = 0, \ldots, N - 1$, the momentum and correction terms cancel identically, $y_{N-1} = \frac{R}{2}$, and
  $$
  \langle y_{N-1} - 0, T(y_{N-1}) \rangle = \frac{R}{2} \cdot \frac{R}{2\beta(N-1)} = \frac{R^2}{4\beta(N-1)}. \qquad \square
  $$

---

## 7. Verification Summary

All symbolic identities, exact rational $LDL^\top$ dual certificates, matching primal witnesses (over $\mathbb{Q}$, $\mathbb{Q}(\sqrt{3})$, and $\mathbb{Q}(\sqrt{7})$), fixed-step resolvent lower-bound oracles (span-respecting monotone pairing, joint-span convex-concave saddle-point gap, and general deterministic adaptive zero-chain monotone pairing in $\mathbb{R}^{2N-1}$ without span assumption), boundary cases ($N = 1, 2$, $R = 0$, arbitrary $\lambda > 0$), and preconditioned/cocoercive transfers (including the lifted ADMM initialization check) are independently verified in exact rational arithmetic (zero floating-point literals or calls, `-O`-safe) by [`verify.py`](verify.py).
