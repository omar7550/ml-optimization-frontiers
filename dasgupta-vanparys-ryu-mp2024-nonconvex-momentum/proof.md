# Exact All-$N$ Closed-Form Rate of Anytime Stationary Momentum and Refutation of the Das Gupta–Van Parys–Ryu Nonconvex Leading-Constant Assertion

## 1. Primary Source and Problem Statement

In *Mathematical Programming* **204**, 567–639 (2024; online June 7, 2023; DOI `10.1007/s10107-023-01973-1`; preprint `arXiv:2203.07305v5`), Shuvomoy Das Gupta, Bart P. G. Van Parys, and Ernest K. Ryu introduced Branch-and-Bound Performance Estimation Programming (BnB-PEP) and applied it in Section 6.2 of the published paper (Section 4.3 in `arXiv:2203.07305v5`, *Optimal method for reducing gradient of smooth nonconvex functions*) to minimize the worst-case squared gradient norm over fixed-step first-order methods (FSFOMs) on $L$-smooth nonconvex functions.

Let $\mathcal{H}$ be a real Hilbert space with inner product $\langle \cdot, \cdot \rangle$ and norm $\|\cdot\|$, and let $L > 0$. Recall that a differentiable function $f : \mathcal{H} \to \mathbb{R}$ belongs to the $L$-smooth (possibly nonconvex) class $\mathcal{F}_{-L, L}(\mathcal{H})$ if
$$
\|\nabla f(x) - \nabla f(y)\| \le L \|x - y\|
\qquad \forall\, x, y \in \mathcal{H}.
$$
In Das Gupta, Van Parys, and Ryu (2024, published Section 6.2 / arXiv Section 4.3), the target function class is
$$
\mathcal{F} := \big\{ f \in \mathcal{F}_{-L, L}(\mathcal{H}) : f \text{ has a global minimizer } x_\star \in \mathcal{H} \big\},
$$
with $f_\star := f(x_\star) = \inf_{x \in \mathcal{H}} f(x)$, performance measure $\mathcal{E} := \min_{i \in [0:N]} \|\nabla f(x_i)\|^2$, and initial suboptimality budget $f(x_0) - f_\star \le \Delta$ (written $R^2$ in their inner SDP normalization and $\frac{1}{2} R^2$ in the opening sentence; by homogeneity of $\|\nabla f(x_i)\|^2$ with respect to $L(f(x_0) - f_\star)$, we state all bounds explicitly in terms of $L(f(x_0) - f_\star)$).

An $N$-step fixed-step first-order method (FSFOM) $M \in \mathcal{M}_N$ is parameterized by lower-triangular step coefficients $h = \{h_{i,j}\}_{0 \le j < i \le N}$ via
$$
x_i = x_{i-1} - \frac{1}{L}\sum_{j=0}^{i-1} h_{i,j} \nabla f(x_j)
= x_0 - \frac{1}{L}\sum_{j=0}^{i-1} \bar{h}_{i,j} \nabla f(x_j)
\qquad (i = 1, \dots, N),
\tag{FSFOM}
$$
where $\bar{h}_{i,j} := \sum_{m=j+1}^{i} h_{m,j}$. Denote its worst-case rate normalized by $L \Delta$ by
$$
\mathcal{R}(M, N; \mathcal{F}) := \sup_{\substack{f \in \mathcal{F},\; x_0 \in \mathcal{H} \\ 0 < f(x_0) - f_\star \le \Delta}}
\frac{\min_{i \in [0:N]} \|\nabla f(x_i)\|^2}{L(f(x_0) - f_\star)},
\qquad
\mathcal{R}^\star(\mathcal{M}_N; \mathcal{F}) := \inf_{M \in \mathcal{M}_N} \mathcal{R}(M, N; \mathcal{F}).
$$

Prior to Das Gupta, Van Parys, and Ryu (2024), the best known FSFOM guarantee on $\mathcal{F}_{-L,L}$ was the constant-stepsize gradient method of Abbaszadehpeivasti, de Klerk, and Zamani (*Optim. Lett.* **16**(6), 1649–1661, 2022; `arXiv:2104.05468v3`, Section 3, Theorem 2), denoted **(AKZ)**:
$$
x_{i+1} = x_i - \frac{2}{\sqrt{3}\,L} \nabla f(x_i),
\qquad
\min_{i \in [0:N]} \|\nabla f(x_i)\|^2
\le \frac{6\sqrt{3}\,L(f(x_0) - f_\star)}{8N + 3\sqrt{3}}
= \frac{L(f(x_0) - f_\star)}{\frac{4}{3\sqrt{3}}\, N + \frac{1}{2}}.
\tag{AKZ}
$$
Its leading constant is $C_{\mathrm{AKZ}} := \frac{3\sqrt{3}}{4} = \frac{6\sqrt{3}}{8} \approx 1.2990381057$, corresponding to per-iteration normalized descent $\rho_{\mathrm{AKZ}} := \frac{4}{3\sqrt{3}} \approx 0.7698003589$.

Solving the nonconvex BnB-PEP QCQP numerically for $N = 1, \dots, 5, 10, 25$ (requiring 4 days 18 hours on MIT Supercloud at $N = 25$), Das Gupta, Van Parys, and Ryu discovered that optimal FSFOMs strictly outperform (AKZ) for every $N \ge 2$ (published Table 13; Table 1 in `arXiv:2203.07305v5`) and can be written in the momentum form
$$
y_{i+1} = x_i - \frac{1}{L}\nabla f(x_i),
\qquad
x_{i+1} = y_{i+1} + \zeta_{i+1}(y_{i+1} - y_i) + \eta_{i+1}(y_{i+1} - x_i)
\qquad (y_0 = x_0).
\tag{MOM}
$$
Plotting the *absolute* difference $\mathcal{R}(\mathrm{AKZ}, N) - \mathcal{R}^\star(\mathcal{M}_N)$ against $N$ in Figure 4(a) of the published paper (Figure 5(a) in `arXiv:2203.07305v5`), they asserted that (AKZ) has the exact optimal leading-order constant and stated Conjecture 1 (published Section 6.2, p. 611; `arXiv:2203.07305v5` Section 4.3, `smooth_nonconvex_gradient_reduction.tex`, lines 200–209):

> **Leading-Constant Assertion and Conjecture 1 (Das Gupta, Van Parys, and Ryu, *Math. Program.* 204, 2024, §6.2, p. 611).**
> *"We observe in Figure 4(a) [Figure 5(a) in arXiv v5] that the performance improvement diminishes as $N$ increases, which suggests that it will go to zero as $N \to \infty$. This observation leads conjecture that (AKZ) has the exact optimal constant for the leading order term.*
> *Conjecture: The optimal FSFOM for reducing gradient of smooth nonconvex functions satisfies*
> $$
> \min_{i \in [0:N]} \|\nabla f(x_i)\|^2
> \le \frac{6\sqrt{3}\, L(f(x_0) - f_\star)}{8N + 3\sqrt{3}} + o(1/N)
> $$
> *where the leading term corresponds to the rate for (AKZ) [Abbaszadehpeivasti, de Klerk, and Zamani, 2022, Theorem 2]."*

*(Scope note on the refuted claim: Because (AKZ) itself already satisfies the displayed upper inequality $\le \frac{6\sqrt{3} L(f(x_0)-f_\star)}{8N+3\sqrt{3}}$ with zero remainder, our Theorems 1 and 3 specifically disprove the preceding assertion that "(AKZ) has the exact optimal constant for the leading order term", i.e., they disprove $\lim_{N \to \infty} N \cdot \mathcal{R}^\star(\mathcal{M}_N; \mathcal{F}) = \frac{3\sqrt{3}}{4}$ by establishing $\limsup_{N\to\infty} N\cdot \mathcal{R}^\star(\mathcal{M}_N; \mathcal{F}) \le C_\infty(r^*) \approx 1.2984062 < \frac{3\sqrt{3}}{4} \approx 1.2990381$.)*

We also address a companion open conjecture from the same lineage: in Abbaszadehpeivasti, de Klerk, and Zamani (*Optim. Lett.* **16**(6), 1649–1661, 2022, Section 3, Theorem 2, equation (14) / `arXiv:2104.05468v3`), after proving that varying-stepsize gradient descent $x_{k+1} = x_k - \frac{h_k}{L}\nabla f(x_k)$ with $h_k \in (0, \sqrt{3})$ satisfies
$$
\min_{i \in [0:N]} \|\nabla f(x_i)\|^2
\le \frac{4\,L(f(x_0) - f_\star)}{\sum_{k=0}^{N-1} \min(4 h_k - h_k^3,\; 4 h_k - h_k^2) + 2},
\tag{AKZ-B1}
$$
and proving tightness for $h_k \in (0, 1]$, the authors conjectured that `(AKZ-B1)` is exact for *all* varying step-length sequences in $(0, \sqrt{3})^N$. (For *constant* step lengths $h_k \equiv h \in (0, 2)$, tightness was subsequently resolved by Rotaru, Glineur, and Patrinos, *Math. Program.* 2026, DOI `10.1007/s10107-025-02313-1`; the varying-stepsize case remained open.)

---

## 2. Summary of Main Results

We **unconditionally refute** the leading-constant optimality assertion of Das Gupta, Van Parys, and Ryu (2024, §6.2, p. 611) — that (AKZ) has the exact optimal leading-order constant — by deriving a **complete, exact, closed-form primal–dual theory** for an anytime ($N$-independent) one-parameter constant-momentum family $\mathrm{SM}(r)$, together with an elementary 3×3 block refutation and two companion structural results:

1. **Theorem 1 (Exact All-$N$ Zero-Residual Closed-Form Rate of Anytime Stationary Momentum $\mathrm{SM}(r)$ and Unconditional Refutation of the Leading-Constant Assertion).**
   For any $r \in (0, \frac{1}{4}]$, set
   $$
   \eta_1 := \frac{r}{1 - r},
   \qquad
   \zeta := \frac{r(2 - r)}{2(1 - r)},
   \qquad
   q := -\frac{\zeta^2}{1 - r} = -\frac{r^2(2 - r)^2}{4(1 - r)^3},
   \qquad
   \rho_\infty(r) := \frac{(3 - 2r)(1 - r)^2}{4(1 - r)^3 + r^2(2 - r)^2}.
   $$
   Define the **anytime** ($N$-independent) constant-momentum FSFOM $\mathrm{SM}(r)$ by
   $$
   y_1 = x_0 - \frac{1}{L}\nabla f(x_0), \quad x_1 = x_0 - \frac{1}{L(1-r)}\nabla f(x_0), \qquad
   y_{i+1} = x_i - \frac{1}{L}\nabla f(x_i), \quad x_{i+1} = y_{i+1} + \zeta(y_{i+1} - y_i) \;\; (i \ge 1).
   \tag{SM($r$)}
   $$
   Then for **every** real Hilbert space $\mathcal{H}$, **every** $L > 0$, **every** lower-bounded $f \in \mathcal{F}_{-L,L}(\mathcal{H})$ with $f_\star := \inf_{x \in \mathcal{H}} f(x) > -\infty$ (even without requiring attainment of $f_\star$), **every** $x_0 \in \mathcal{H}$, and **every** $N \ge 1$, the dual PEP Gram residual matrix vanishes **identically** ($M \equiv 0$) under an explicit rank-1-row geometric multiplier family, yielding the exact closed-form bound
   $$
   \min_{i \in [0:N]} \|\nabla f(x_i)\|^2 \le \frac{L(f(x_0) - f_\star)}{\Sigma_N(r)},
   $$
   where $\Sigma_1(r) = \frac{1}{2} + \frac{1}{1-r} - \frac{1}{4(1-r)^3}$ and, for **every** $N \ge 2$,
   $$
   \Sigma_N(r) = N\,\rho_\infty(r) + \frac{1}{2} - \rho_\infty(r)\left(\eta_1^2 + \frac{q}{1 - q}\right)(1 - q^N).
   $$
   **Refutation of the leading-constant optimality assertion:** The rational function $\rho_\infty(r)$ strictly exceeds $\rho_{\mathrm{AKZ}} = \frac{4}{3\sqrt{3}}$ on the entire open interval $r \in (r_{\mathrm{lo}}, r_{\mathrm{hi}}) \approx (0.12174098,\, 0.15443527)$ (corresponding to $\zeta \in (0.13017861,\, 0.16853842)$). In particular:
   - At the single-digit rational $r = \frac{1}{7}$ ($\zeta = \frac{13}{84}$, $\eta_1 = \frac{1}{6}$), $\rho_\infty(\frac{1}{7}) = \frac{4788}{6217} \approx 0.77014637$, certified strictly above $\frac{4}{3\sqrt{3}}$ by the exact integer inequality
     $$
     27 \cdot 4788^2 - 16 \cdot 6217^2 = 618{,}973{,}488 - 618{,}417{,}424 = 556{,}064 > 0,
     $$
     strictly beating (AKZ) for **every** $N \ge 2$ and proving $\limsup_{N \to \infty} N \cdot \mathcal{R}^\star(\mathcal{M}_N; \mathcal{F}) \le \frac{6217}{4788} \approx 1.29845447 < \frac{3\sqrt{3}}{4} \approx 1.29903811$.
   - At $r = \frac{11}{80}$ ($\zeta = \frac{1639}{11040}$, $\eta_1 = \frac{11}{69}$), $\rho_\infty(\frac{11}{80}) = \frac{83031840}{107809201} \approx 0.77017397$, giving leading constant $\frac{107809201}{83031840} \approx 1.29840795$ and capturing **98.45%–99.50%** of the globally optimal $N$-dependent BnB-PEP improvement over (AKZ) across $N \in \{2, 3, 4, 5, 10\}$ (published Table 13; and 97.26% at $N = 25$).
   - Over $r \in (0, \frac{1}{4}]$, $\rho_\infty(r)$ attains its unique global maximum at $r^* \approx 0.138360831177$ ($\zeta^* \approx 0.149469727045$), the unique root in $(0, 1)$ of the quintic $p(r) = r^5 - 6r^4 + 18r^3 - 28r^2 + 18r - 2 = 0$, achieving $\rho_\infty(r^*) \approx 0.770175004966$ and leading constant $C_\infty(r^*) \approx 1.298406198009$ (a $0.04864\%$ strict improvement over $C_{\mathrm{AKZ}} = \frac{3\sqrt{3}}{4}$).
   - **Why Figure 4(a) of Das Gupta–Van Parys–Ryu was misleading:** Since both rates decay as $\Theta(1/N)$, the *absolute* gap $\mathcal{R}(\mathrm{AKZ}, N) - \mathcal{R}^\star(\mathcal{M}_N)$ tends to $0$ as $N \to \infty$ even when $\limsup_{N\to\infty} N\cdot \mathcal{R}^\star(\mathcal{M}_N) < C_{\mathrm{AKZ}}$ strictly; Theorem 1 proves that both the *relative* gap $\liminf_{N\to\infty}\big(1 - \mathcal{R}^\star(\mathcal{M}_N)/\mathcal{R}(\mathrm{AKZ}, N)\big) \ge 1 - C_\infty(r^*)/C_{\mathrm{AKZ}} > 0$ and the *scaled* gap $\liminf_{N\to\infty} N(\mathcal{R}(\mathrm{AKZ}, N) - \mathcal{R}^\star(\mathcal{M}_N)) \ge C_{\mathrm{AKZ}} - C_\infty(r^*) > 0$ remain strictly bounded away from zero.

2. **Theorem 2 (Exact All-$N$ Primal Attainment of $\mathrm{SM}(r)$ and Sharp Minimal Dimension $d_{\min} = N + 1$).**
   For **every** $r \in (0, \frac{1}{4}]$, **every** $N \ge 1$, **every** $L > 0$, **every** $\Delta > 0$, and every real Hilbert space $\mathcal{H}$ with $\dim \mathcal{H} \ge N + 1$ (as well as the dimension-unrestricted worst case), the closed-form bound of Theorem 1 is **exact** on Das Gupta, Van Parys, and Ryu's class $\mathcal{F}(\mathcal{H})$ (with a finite global minimizer $x_\star$):
   $$
   \mathcal{R}(\mathrm{SM}(r), N; \mathcal{F}(\mathcal{H})) = \frac{1}{\Sigma_N(r)}.
   $$
   Explicitly, with $\alpha := \frac{1-r}{2-r}$ and the scalar recurrence $\gamma_1 := 1 - \frac{1}{2(1-r)^2}$, $\gamma_j := q \gamma_{j-1} + \frac{2(1-3r)(1-r) - r^3}{4(1-r)^2}$ ($j \ge 2$), the $(N+1) \times (N+1)$ Gram matrix $G_{i,i} = 1$, $G_{i,j} = G_{j,i} = \gamma_j \alpha^{j-1-i}$ ($0 \le i < j \le N$), paired with $f_N = \frac{1}{2}$, $f_k - f_{k+1} = \rho_\infty(r) + (\delta_0 - \rho_\infty(r)) q^k$ and global minimizer $x_\star = x_N - \frac{1}{L} g_N \in \mathbb{R}^{N+1}$, satisfies **all** $\mathcal{F}_{-L,L}$ interpolation inequalities on $\{0, \dots, N, \star\}$ and is **strictly positive definite** ($G \succ 0$) for every $N \ge 1$ (proved via exact tridiagonalization $U_\alpha G U_\alpha^\top$ and Gershgorin's circle theorem with explicit margin $> \frac{41}{140}$). By strict complementary slackness and uniqueness of the active-equality solution, **no** function in $\mathcal{F}_{-L,L}(\mathbb{R}^d)$ with $d \le N$ can attain $\frac{L\Delta}{\Sigma_N(r)}$; hence the minimal worst-case dimension of $\mathrm{SM}(r)$ is exactly $d_{\min} = N + 1$ (in sharp contrast with $d_{\min} = 2$ for (AKZ)).

3. **Theorem 3 (Elementary 3×3 Hand-Checkable 2-Step Block Refutation and Fekete Block Superadditivity).**
   Even without infinite-horizon momentum, the pure 2-step block FSFOM with rational steps $(h_{1,0}, h_{2,0}, h_{2,1}) = (\frac{23}{20}, \frac{1}{50}, \frac{23}{20})$ satisfies a **5-inequality, zero-residual ($3\times 3$ matrix $M \equiv 0$)** unconditional descent identity
   $$
   f(x_0) - f(x_2) \ge \frac{1}{L}\left(\frac{664235759}{1376000000}\|g_0\|^2 + \frac{5279433}{6880000}\|g_1\|^2 + \frac{997}{3440}\|g_2\|^2\right)
   $$
   with per-step descent $\rho_2 = \frac{2118922359}{2752000000} \approx 0.76995725 > \frac{4}{3\sqrt{3}}$ ($27\rho_2^2 - 16 = \frac{49399013693371787}{7573504000000000000} > 0$). Concatenating $\lfloor N/2 \rfloor$ identical blocks (plus one trailing step $h = \frac{23}{20}$ when $N$ is odd) strictly beats (AKZ) for **every** $N \ge 2$. More generally, optimal pure $B$-step block descent $S^\star(B)$ is superadditive ($S^\star(B_1 + B_2) \ge S^\star(B_1) + S^\star(B_2)$), so by Fekete's lemma $\rho^\star := \lim_{B \to \infty} S^\star(B)/B = \sup_{B \ge 1} S^\star(B)/B \ge \rho_\infty(r^*) > \rho_2 > \rho_{\mathrm{AKZ}}$.

4. **Theorem 4 (1D-vs-2D Dimension Separation for Constant-Stepsize GD and Exact $N = 2$ Refutation of AKZ's Varying-Stepsize Tightness Conjecture).**
   - *(a) Strict 1D-vs-2D separation:* In dimension $d = 1$, for every constant stepsize $h \in (1, \sqrt{3})$, every lower-bounded $f \in \mathcal{F}_{-L,L}(\mathbb{R})$, and every $N \ge 1$, gradient descent $x_{k+1} = x_k - \frac{h}{L} f'(x_k)$ satisfies the strictly tighter bound
     $$
     \min_{i \in [0:N]} |f'(x_i)|^2 \le \frac{L(f(x_0) - f_\star)}{\rho_{1\mathrm{D}}(h)\, N + \frac{1}{2}},
     \qquad
     \rho_{1\mathrm{D}}(h) := \min\!\left(h - \frac{h^2}{4},\; \frac{h - h^2/2}{(h-1)^2}\right) > h - \frac{h^3}{4}.
     $$
     At $h = \frac{2}{\sqrt{3}}$, $\rho_{1\mathrm{D}}(\frac{2}{\sqrt{3}}) = \frac{2}{\sqrt{3}} - \frac{1}{3} \approx 0.821367 > \frac{4}{3\sqrt{3}} \approx 0.769800$, giving an explicit quantitative 1D bound complementing Rotaru, Glineur, and Patrinos (*Math. Program.* 2026, `arXiv:2406.17506v2`, §5.3: Proposition 5.9's equality conditions already imply that the constant-step extremizer cannot be 1D in the open interval $(1, \sqrt{3})$, and Proposition 5.10 supplies the 2D alternating construction).
   - *(b) Exact $N = 2$ refutation of AKZ's varying-stepsize tightness conjecture:* For varying-stepsize gradient descent (zero momentum) with $(h_0, h_1) = (\frac{3}{2}, \frac{4}{5}) \in (0, \sqrt{3})^2$, an explicit $3\times 3$ strictly positive definite rational $LDL^\top$ certificate over $\mathbb{Q}$ proves
     $$
     \min_{i \in [0:2]} \|\nabla f(x_i)\|^2 \le \frac{10000}{17973}\, L(f(x_0) - f_\star),
     \qquad
     \frac{10000}{17973} < \frac{800}{1437},
     $$
     strictly improving upon the normalized constant of `(AKZ-B1)` ($\frac{800}{1437}$, yielding a strict pointwise inequality whenever $f(x_0) > f_\star$) and refuting the varying-stepsize exactness conjecture of Abbaszadehpeivasti, de Klerk, and Zamani (*Optim. Lett.* **16**(6), 2022, §3, Theorem 2, eq. (14), p. 1657). (Note that Rotaru, Glineur, and Patrinos's own variable-step conjecture requires every normalized step to exceed $1$, placing $h_1 = \frac{4}{5}$ outside their conjecture.)

---

## 3. Preliminaries: $\mathcal{F}_{-L,L}$ Interpolation and Rank-1 Quadratic Form Representation

Throughout Sections 3–5 we normalize $L = 1$ without loss of generality (rescaling $f(x) \mapsto \frac{1}{L} f(x)$ scales $\nabla f(x) \mapsto \frac{1}{L} \nabla f(x)$ and leaves all step coefficients $h_{i,j}$ invariant, multiplying both sides of every gradient-norm bound by $L^{-2}$).

We recall the exact interpolation characterization for $\mathcal{F}_{-1, 1}(\mathcal{H})$ (Taylor, Hendrickx, and Glineur, *SIAM J. Optim.* **27**(3), 1283–1313, 2017, Theorem 3.10 in `arXiv:1512.07516`; Drori and Shamir, *ICML* 2020, Theorem 7; Das Gupta, Van Parys, and Ryu, *Math. Program.* **204**, 2024, Lemma 1).

**Lemma 0 ($\mathcal{F}_{-1,1}$ Interpolation).** Let $I$ be a finite index set and $\{(x_i, g_i, f_i)\}_{i \in I \cup \{\star\}} \subseteq \mathcal{H} \times \mathcal{H} \times \mathbb{R}$ with $g_\star = 0$. There exists $f \in \mathcal{F}_{-1,1}(\mathcal{H})$ such that $f(x) \ge f_\star = f(x_\star)$ for all $x \in \mathcal{H}$ and $(f(x_i), \nabla f(x_i)) = (f_i, g_i)$ for all $i \in I$ if and only if:
1. For all $i, j \in I \cup \{\star\}$ with $i \neq j$,
   $$
   \Phi_{i, j} := f_i - f_j + \frac{1}{4}\|x_i - x_j\|^2 - \frac{1}{2}\langle g_i + g_j, x_i - x_j \rangle - \frac{1}{4}\|g_i - g_j\|^2 \ge 0.
   \tag{INT}
   $$
2. For all $i \in I$,
   $$
   f_i - f_\star - \frac{1}{2}\|g_i\|^2 \ge 0.
   \tag{LB}
   $$
Moreover, necessity of `(INT)` for all $i, j \in I$ and of `(LB)` for $f_\star := \inf_{x \in \mathcal{H}} f(x) > -\infty$ holds for *every* lower-bounded $f \in \mathcal{F}_{-1,1}(\mathcal{H})$ (even if the infimum is not attained, since $f_\star \le f(x_i - g_i) \le f(x_i) - \frac{1}{2}\|g_i\|^2$ by the $1$-smooth descent lemma).

For any FSFOM `(FSFOM)` with $x_i - x_0 = -\sum_{k=0}^{i-1} \bar{h}_{i,k} g_k$, let $u_{i,j} \in \mathbb{R}^{N+1}$ be the coefficient vector of $x_i - x_j = \sum_{k=0}^{N} (u_{i,j})_k g_k$, i.e., $(u_{i,j})_k := \bar{h}_{j,k} - \bar{h}_{i,k}$ (with $\bar{h}_{m,k} := 0$ for $k \ge m$). Let $g := [g_0, \dots, g_N]$ and $G \in \mathbb{S}_+^{N+1}$ be the Gram matrix $G_{a,b} = \langle g_a, g_b \rangle$. Then
$$
\Phi_{i,j} = f_i - f_j - \operatorname{tr}(G P_{i,j}),
$$
where the symmetric $(N+1) \times (N+1)$ matrix $P_{i,j}$ admits the **rank-1 decomposition**
$$
4 P_{i,j} = 2(e_i e_i^\top + e_j e_j^\top) - w_{i,j} w_{i,j}^\top,
\qquad
w_{i,j} := u_{i,j} - e_i - e_j \in \mathbb{R}^{N+1}.
\tag{R1}
$$
*Verification of `(R1)`:* Expanding the right-hand side directly yields
$$
\begin{aligned}
2(e_i e_i^\top + e_j e_j^\top) - (u_{i,j} - e_i - e_j)(u_{i,j} - e_i - e_j)^\top
&= -u_{i,j} u_{i,j}^\top + (e_i + e_j) u_{i,j}^\top + u_{i,j}(e_i + e_j)^\top + (e_i - e_j)(e_i - e_j)^\top,
\end{aligned}
$$
so $\operatorname{tr}(G P_{i,j}) = -\frac{1}{4}\|x_i - x_j\|^2 + \frac{1}{2}\langle g_i + g_j, x_i - x_j \rangle + \frac{1}{4}\|g_i - g_j\|^2$, matching `(INT)`.

---

## 4. Proof of Theorem 1 (Exact All-$N$ Zero-Residual Dual Identity and Refutation of Conjecture 1)

### Step 4.1: Explicit Step-Size Matrix and Bidiagonal Sparsification

Fix $r \in (0, \frac{1}{4}]$, and define $\eta_1 := \frac{r}{1-r}$ and $\zeta := \frac{r(2-r)}{2(1-r)}$. Note the elementary identity
$$
\frac{2\zeta}{r} = \frac{2 - r}{1 - r} = 2 + \eta_1,
\qquad
r^2 + 2r(1-r) = r(2-r) = 2\zeta(1-r).
\tag{ID-$\zeta$}
$$

**Lemma 1 (Step-Size Coefficients and Bidiagonal Sparsification of `SM(r)`).**
For the iterates of `(SM(r))` with $L = 1$, let $d_k := x_k - x_{k+1} = \sum_{m=0}^k h_{k+1,m} g_m$. Then:
1. $d_0 = (1 + \eta_1) g_0 = \frac{1}{1-r} g_0$, and for every $k \ge 1$,
   $$
   d_k = (1 + \zeta) g_k + \zeta (d_{k-1} - g_{k-1})
   = (1 + \zeta) g_k + \sum_{m=1}^{k-1} \zeta^{k+1-m} g_m + \eta_1 \zeta^k g_0.
   \tag{H1}
   $$
2. Define the invertible upper-bidiagonal matrix $E \in \mathbb{R}^{(N+1)\times(N+1)}$ by
   $$
   (E v)_0 := v_0 - \eta_1 v_1,
   \qquad
   (E v)_m := v_m - \zeta v_{m+1} \;\; (1 \le m \le N-1),
   \qquad
   (E v)_N := v_N.
   \tag{E}
   $$
   Then for every $0 \le k \le N - 1$, the forward-adjacent vectors $w_{k, k+1} = u_{k,k+1} - e_k - e_{k+1}$ transform to **2-sparse** vectors:
   $$
   E w_{0, 1} = 2\eta_1 e_0 - e_1,
   \qquad
   E w_{k, k+1} = 2\zeta e_k - e_{k+1} \quad (1 \le k \le N-1),
   \tag{EW-fwd}
   $$
   and for every $0 \le j < i \le N$, the backward vectors $w_{i, j} = u_{i,j} - e_i - e_j$ transform to **indicator-strip** vectors:
   $$
   E w_{i, j} = \begin{cases}
   -2 e_0 - \sum_{m=1}^{i} e_m, & j = 0, \\[4pt]
   2\eta_1 e_0 - 2 e_1 - \sum_{m=2}^{i} e_m, & j = 1, \\[4pt]
   2\zeta e_{j-1} - 2 e_j - \sum_{m=j+1}^{i} e_m, & 2 \le j < i.
   \end{cases}
   \tag{EW-back}
   $$

*Proof of Lemma 1.*
For part (1), $x_1 - x_0 = -\frac{1}{1-r} g_0$ gives $d_0 = (1+\eta_1)g_0$. For $k \ge 1$, $y_{k+1} - y_k = (x_k - g_k) - (x_{k-1} - g_{k-1}) = -d_{k-1} + g_{k-1} - g_k$, so $d_k = x_k - x_{k+1} = g_k - \zeta(y_{k+1} - y_k) = (1+\zeta) g_k + \zeta(d_{k-1} - g_{k-1})$. Unrolling this recurrence immediately yields `(H1)` because $d_0 - g_0 = \eta_1 g_0$.

For part (2), since $u_{k, k+1}$ is the coefficient vector of $x_k - x_{k+1} = d_k$, we have $w_{0,1} = \eta_1 e_0 - e_1$, giving $(E w_{0,1})_0 = \eta_1 - \eta_1(-1) = 2\eta_1$, $(E w_{0,1})_1 = -1$, and zeros elsewhere. For $k \ge 1$,
$$
w_{k, k+1} = \eta_1 \zeta^k e_0 + \sum_{m=1}^{k-1} \zeta^{k+1-m} e_m + \zeta e_k - e_{k+1}.
$$
Applying $E$: $(E w_{k,k+1})_0 = \eta_1 \zeta^k - \eta_1 \zeta^k = 0$ (since the $m=1$ entry is $\zeta^k$ for $k \ge 2$ and $\zeta$ for $k = 1$), $(E w_{k,k+1})_m = \zeta^{k+1-m} - \zeta \cdot \zeta^{k-m} = 0$ for $1 \le m \le k-1$, $(E w_{k,k+1})_k = \zeta - \zeta(-1) = 2\zeta$, $(E w_{k,k+1})_{k+1} = -1$, and all entries beyond $k+1$ vanish. This proves `(EW-fwd)`.

For backward pairs $0 \le j < i \le N$, note that $u_{i,j} = -\sum_{k=j}^{i-1} u_{k,k+1}$. Using $u_{k,k+1} = w_{k,k+1} + e_k + e_{k+1}$, we obtain
$$
w_{i,j} = u_{i,j} - e_i - e_j
= -\sum_{k=j}^{i-1} w_{k,k+1} - \sum_{k=j}^{i-1}(e_k + e_{k+1}) - e_i - e_j
= -\sum_{k=j}^{i-1} w_{k,k+1} - 2 e_j - 2\sum_{m=j+1}^{i-1} e_m - 2 e_i.
$$
Now apply $E$ linearly! Using $E e_0 = e_0$, $E e_1 = -\eta_1 e_0 + e_1$, $E e_m = -\zeta e_{m-1} + e_m$ ($m \ge 2$), and `(EW-fwd)`:
- Every interior term $k \in \{j, \dots, i-1\}$ contributes $-E w_{k,k+1} = -2\zeta e_k + e_{k+1}$ (or $-2\eta_1 e_0 + e_1$ if $k=0$).
- Meanwhile $-2 E(e_j + \dots + e_i)$ contributes $+2\zeta e_{m-1} - 2 e_m$ for each $m \in \{j, \dots, i\}$ (with $2\eta_1 e_0$ when $m=1$ and no shift term when $m=0$).
- Summing both, the $-2\zeta e_k$ from $-E w_{k,k+1}$ cancels the $+2\zeta e_k$ from $-2 E e_{k+1}$ for every $k \in \{j, \dots, i-1\}$! What survives is solely:
  - at $m = j - 1$ (if $j \ge 1$): $+2\eta_1 e_0$ (if $j=1$) or $+2\zeta e_{j-1}$ (if $j \ge 2$);
  - at $m = j$: $-2 e_j$;
  - at $m \in \{j+1, \dots, i\}$: $+e_m - 2 e_m = -e_m$.
This proves `(EW-back)`. $\square$

---

### Step 4.2: Explicit Dual Multipliers, Positivity, and Tridiagonal Collapse

Fix $N \ge 1$ and $r \in (0, \frac{1}{4}]$. Define the backward scalar sequence $\{A_k\}_{k=0}^N$ by
$$
A_N := 0,
\qquad
A_{N-1} := \frac{r}{2},
\qquad
A_{k-1} := q A_k + r\left(\frac{1}{2} - \zeta^2\right) \qquad (k = N-1, N-2, \dots, 1),
\tag{REC-A}
$$
and set
$$
\tilde{a}_k := A_{k-1} - r A_k \qquad (k = 1, \dots, N).
\tag{DEF-$\tilde{a}$}
$$
Observe immediately that $\tilde{a}_N = A_{N-1} = \frac{r}{2}$, and by summing `(DEF-a)` with powers of $r$,
$$
A_k = \sum_{i=k+1}^{N} \tilde{a}_i\, r^{i - 1 - k} \qquad (0 \le k \le N - 1).
\tag{SUM-A}
$$
Now define the dual multipliers $\lambda_{i,j}$ for all $i \neq j \in \{0, \dots, N\}$ by:
- **Backward pairs** ($0 \le j < i \le N$):
  $$
  \lambda_{i, j} := \frac{\tilde{a}_i\, r^{i - 1 - j}}{(1 - r)^{\mathbf{1}_{j=0}}}.
  \tag{LAM-back}
  $$
- **Adjacent forward pairs** ($0 \le k \le N - 1$):
  $$
  \lambda_{k, k+1} := 1 + \frac{A_k}{1 - r}.
  \tag{LAM-fwd}
  $$
- **Non-adjacent forward pairs** ($j \ge i + 2$): $\lambda_{i, j} := 0$.

**Lemma 2 (Function-Value Telescoping and Strict Positivity on $r \in (0, \frac{1}{4}]$).**
For every $r \in (0, \frac{1}{4}]$ and every $N \ge 1$:
1. *(Flow conservation)* For every $k \in \{0, \dots, N-1\}$, $\lambda_{k, k+1} = 1 + \sum_{i=k+1}^{N} \sum_{j=0}^{k} \lambda_{i,j}$; consequently,
   $$
   \sum_{k=0}^{N-1} \lambda_{k, k+1}(f_k - f_{k+1}) + \sum_{0 \le j < i \le N} \lambda_{i,j}(f_i - f_j) = f_0 - f_N.
   \tag{TEL}
   $$
2. *(Strict positivity)* Every $\tilde{a}_k > 0$ ($1 \le k \le N$), hence every $\lambda_{i,j} > 0$ ($j < i$) and $\lambda_{k,k+1} > 1$. Moreover, defining $c_N := \frac{1}{4(1-r)}$, $c_k := \frac{1}{2} + \frac{A_{k-1}}{2 r(1-r)}$ for $1 \le k \le N-1$, and $c_0 := \frac{1}{2} - \eta_1^2 c_1$ (for $N \ge 2$) or $c_0 := \frac{1}{4(1-r)}(3 - \frac{1}{(1-r)^2})$ (for $N = 1$), we have $c_k > 0$ for every $0 \le k \le N$.

*Proof of Lemma 2.*
For (1), fix $k \in \{0, \dots, N-1\}$ and $i \ge k + 1$. Summing the geometric series in `(LAM-back)`:
$$
\sum_{j=0}^{k} \lambda_{i,j}
= \tilde{a}_i r^{i-1-k}\left(1 + r + \dots + r^{k-1} + \frac{r^k}{1-r}\right)
= \frac{\tilde{a}_i r^{i-1-k}}{1 - r}.
$$
Summing over $i = k + 1, \dots, N$ and applying `(SUM-A)` yields $\sum_{i=k+1}^N \sum_{j=0}^k \lambda_{i,j} = \frac{A_k}{1-r} = \lambda_{k,k+1} - 1$. Writing $f_i - f_j = -\sum_{k=j}^{i-1}(f_k - f_{k+1})$, the coefficient of $f_k - f_{k+1}$ in the left-hand side of `(TEL)` is $\lambda_{k,k+1} - \sum_{i=k+1}^N \sum_{j=0}^k \lambda_{i,j} = 1$, proving `(TEL)`.

For (2), on $r \in (0, \frac{1}{4}]$ we have $\zeta'(r) = \frac{2-2r+r^2}{2(1-r)^2} > 0$, so $0 < \zeta \le \zeta(\frac{1}{4}) = \frac{7}{24} < \frac{1}{3}$, $0 < \eta_1 = \frac{r}{1-r} \le \frac{1}{3}$, and $0 < |q| = \frac{\zeta^2}{1-r} \le \frac{49}{432} < \frac{1}{8}$. Setting $K_a := r(1-r)(\frac{1}{2} - \zeta^2) > 0$, `(REC-A)` and `(DEF-a)` imply:
- $\tilde{a}_N = \frac{r}{2} > 0$;
- for $N \ge 2$: $\tilde{a}_{N-1} = A_{N-2} - r A_{N-1} = q \frac{r}{2} + r(\frac{1}{2} - \zeta^2) - \frac{r^2}{2} = K_a + q\frac{r}{2} - r^2 \zeta^2$. Using $1-r \ge \frac{3}{4}$ and $\zeta^2 \le \frac{49}{576}$,
  $$
  \frac{\tilde{a}_{N-1}}{r} = (1-r)\left(\frac{1}{2} - \zeta^2\right) - \frac{\zeta^2}{2(1-r)} - r\zeta^2
  \ge \frac{3}{4}\cdot\frac{239}{576} - \frac{49}{864} - \frac{49}{2304}
  = \frac{403}{1728} > 0,
  $$
  and since $q < 0$, $\tilde{a}_{N-1} < K_a$;
- for $1 \le k \le N - 2$: subtracting $r$ times `(REC-A)` at $k+1$ from `(REC-A)` at $k$ gives $\tilde{a}_k = q \tilde{a}_{k+1} + K_a$. Since $q \in (-\frac{1}{8}, 0)$ and $\tilde{a}_{N-1} \in (0, K_a)$, downward induction gives $\tilde{a}_k \in ((1+q)K_a,\, K_a) \subset (0, \infty)$ for all $1 \le k \le N - 2$.

Finally, for the positivity of $c_k$: clearly $c_N = \frac{1}{4(1-r)} > 0$. For $N = 1$, $c_0 = \frac{1}{4(1-r)}(3 - \frac{1}{(1-r)^2}) \ge \frac{1}{4}(3 - \frac{16}{9}) = \frac{11}{36} > 0$. For $N \ge 2$, note that $\tilde{c}_N := c_N + \frac{1}{2} = \frac{3-2r}{4(1-r)} =: K_c$ satisfies $2\tilde{c}_N = 1 + \frac{A_{N-1}}{r(1-r)}$, and `(REC-A)` translates via $2 c_k = 1 + \frac{A_{k-1}}{r(1-r)}$ into the single recurrence
$$
c_k = K_c + q\,\tilde{c}_{k+1} \qquad (1 \le k \le N - 1, \quad \tilde{c}_m := c_m + \tfrac{1}{2}\mathbf{1}_{m=N}),
\tag{REC-c}
$$
because $1 - q + \frac{A_{k-1} - q A_k}{r(1-r)} = 1 + \frac{\zeta^2}{1-r} + \frac{1/2 - \zeta^2}{1-r} = \frac{3-2r}{2(1-r)} = 2 K_c$. Unrolling `(REC-c)` from $\tilde{c}_N = K_c$ yields, for every $1 \le k \le N-1$,
$$
c_k = K_c \sum_{m=0}^{N-k} q^m = K_c\,\frac{1 - q^{N-k+1}}{1 - q} = \rho_\infty(r)\big(1 - q^{N-k+1}\big) > 0,
\tag{CLOSED-c}
$$
since $\rho_\infty(r) = \frac{K_c}{1-q} > 0$ and $|q| < \frac{1}{8}$. Since $q \in (-1, 0)$, $1 - q^N \le 1 - q$, so $c_1 \le \rho_\infty(r)(1 - q) = K_c = \frac{1}{2} + \frac{1}{4(1-r)} \le \frac{5}{6}$, giving $c_0 = \frac{1}{2} - \eta_1^2 c_1 \ge \frac{1}{2} - \frac{1}{9}\cdot\frac{5}{6} = \frac{11}{27} > 0$. $\square$

---

### Step 4.3: Proof That $M = \operatorname{diag}(c_0, c_1, \dots, c_N)$ Identically

Let $M := \sum_{k=0}^{N-1} \lambda_{k,k+1} P_{k,k+1} + \sum_{0 \le j < i \le N} \lambda_{i,j} P_{i,j}$. By `(R1)`,
$$
4 M = D_{\mathrm{wt}} - W,
$$
where $D_{\mathrm{wt}} = \operatorname{diag}(d_0, d_1, \dots, d_N)$ has $d_m$ equal to twice the sum of all multipliers touching vertex $m$, and
$$
W := \sum_{k=0}^{N-1} \lambda_{k,k+1} w_{k,k+1} w_{k,k+1}^\top + \sum_{i=1}^{N} \tilde{a}_i \sum_{j=0}^{i-1} \frac{r^{i-1-j}}{(1-r)^{\mathbf{1}_{j=0}}}\, w_{i,j} w_{i,j}^\top.
$$
By `(SUM-A)` and `(LAM-back)`–`(LAM-fwd)`, the total multiplier weights touching each vertex simplify immediately:
- $m = 0$: $\lambda_{0,1} + \sum_{i=1}^N \lambda_{i,0} = (1 + \frac{A_0}{1-r}) + \frac{A_0}{1-r}$, so $d_0 = 2 + \frac{4 A_0}{1-r}$.
- $1 \le m \le N-1$: $\lambda_{m-1,m} + \lambda_{m,m+1} + \sum_{j=0}^{m-1}\lambda_{m,j} + \sum_{i=m+1}^N \lambda_{i,m} = (1 + \frac{A_{m-1}}{1-r}) + (1 + \frac{A_m}{1-r}) + \frac{\tilde{a}_m}{1-r} + A_m = 2 + \frac{2(\tilde{a}_m + A_m)}{1-r}$ (using $A_{m-1} = \tilde{a}_m + r A_m$), so $d_m = 4 + \frac{4(\tilde{a}_m + A_m)}{1-r}$.
- $m = N$: $\lambda_{N-1,N} + \sum_{j=0}^{N-1}\lambda_{N,j} = (1 + \frac{A_{N-1}}{1-r}) + \frac{\tilde{a}_N}{1-r} = 1 + \frac{2 A_{N-1}}{1-r} = \frac{1}{1-r}$, so $d_N = 2 + \frac{4 A_{N-1}}{1-r} = \frac{2}{1-r}$.

Now conjugate by the invertible matrix $E$ from `(E)`: we must prove
$$
E D_{\mathrm{wt}} E^\top - E W E^\top = 4 E \operatorname{diag}(c_0, \dots, c_N) E^\top.
\tag{TARGET}
$$
For each $i \in \{1, \dots, N\}$, define the symmetric matrix
$$
S^{(i)} := \sum_{j=0}^{i-1} \frac{r^{i-1-j}}{(1-r)^{\mathbf{1}_{j=0}}}\, (E w_{i,j})(E w_{i,j})^\top,
$$
so that $E W E^\top = \sum_{k=0}^{N-1} \lambda_{k,k+1} (E w_{k,k+1})(E w_{k,k+1})^\top + \sum_{i=1}^N \tilde{a}_i S^{(i)}$.

**Claim A (Exact Tridiagonality of Every $S^{(i)}$).** For every $i \in \{1, \dots, N\}$ and every pair $(p, q)$ with $0 \le p \le q - 2 \le i - 2$, we have $S^{(i)}_{p, q} = 0$.

*Proof of Claim A.* By `(EW-back)`, $(E w_{i,j})_p = 0$ for all $j \ge p + 2$, while $(E w_{i,j})_q = -1$ for all $j \le p + 1 < q$. Thus:
- If $p = 0$ ($q \ge 2$): only $j = 0$ (weight $\frac{r^{i-1}}{1-r}$, entries $(-2)(-1) = 2$) and $j = 1$ (weight $r^{i-2}$, entries $(2\eta_1)(-1) = -\frac{2r}{1-r}$) contribute, giving
  $$
  S^{(i)}_{0, q} = \frac{2 r^{i-1}}{1-r} - \frac{2 r^{i-1}}{1-r} = 0.
  $$
- If $1 \le p \le q - 2$: indices $j \in \{0, \dots, p-1\}$ have total weight $\frac{r^{i-p}}{1-r}$ and entries $(-1)(-1) = 1$; index $j = p$ has weight $r^{i-1-p}$ and entries $(-2)(-1) = 2$; index $j = p+1$ has weight $r^{i-2-p}$ and entries $(2\zeta)(-1) = -2\zeta$. Summing and using `(ID-zeta)`:
  $$
  S^{(i)}_{p, q} = r^{i-2-p}\left(\frac{r^2}{1-r} + 2r - 2\zeta\right) = 0.
  $$
Since $E D_{\mathrm{wt}} E^\top$, $4 E \operatorname{diag}(c) E^\top$, and every $(E w_{k,k+1})(E w_{k,k+1})^\top$ are tridiagonal, both sides of `(TARGET)` vanish identically for all $|p - q| \ge 2$. $\square$

**Claim B (Exact Entrywise Entries of $S^{(i)}$ on the Superdiagonal and Diagonal).** Direct summation from `(EW-back)` yields:
1. *Superdiagonal $(p, p+1)$ ($0 \le p \le i - 1$):*
   - If $p = 0$: $S^{(1)}_{0,1} = \frac{2}{1-r}$, while for $i \ge 2$ the $j=1$ entry at $p+1=1$ is $-2$ (product $-4\eta_1$), giving $S^{(i)}_{0,1} = \frac{2 r^{i-1}}{1-r} - \frac{4 r^{i-1}}{1-r} = -\frac{2 r^{i-1}}{1-r}$.
   - If $1 \le p \le i - 1$: for $i = p + 1$ ($j \le p$ only), $S^{(p+1)}_{p,p+1} = \frac{r}{1-r} + 2 = \frac{2-r}{1-r}$; for $i \ge p + 2$ ($j = p+1$ has product $-4\zeta$), $S^{(i)}_{p,p+1} = r^{i-2-p}(\frac{r^2}{1-r} + 2r - 4\zeta) = -2\zeta r^{i-2-p} = -\frac{2-r}{1-r} r^{i-1-p}$.
2. *Diagonal $(p, p)$ ($0 \le p \le i$):*
   - $p = i$: every $j < i$ has $(E w_{i,j})_i^2 = 1$, so $S^{(i)}_{i,i} = \frac{1}{1-r}$.
   - $p = 0$: $S^{(1)}_{0,0} = \frac{4}{1-r}$; for $i \ge 2$, $S^{(i)}_{0,0} = \frac{4 r^{i-1}}{1-r} + 4\eta_1^2 r^{i-2} = \frac{4 r^{i-1}}{(1-r)^2}$.
   - $1 \le p \le i - 1$: for $i = p + 1$, $S^{(p+1)}_{p,p} = \frac{r}{1-r} + 4 = \frac{4-3r}{1-r}$; for $i \ge p + 2$,
     $$
     S^{(i)}_{p,p} = r^{i-2-p}\left(\frac{r^2}{1-r} + 4r + 4\zeta^2\right)
     = r^{i-1-p}\,\frac{4 - 3r - r^2 + r^3}{(1-r)^2},
     $$
     since $r(1-r) + 4(1-r)^2 + r(2-r)^2 = 4 - 3r - r^2 + r^3$.

**Claim C (Verification of Superdiagonal and Diagonal Entries of `(TARGET)`).**
For $N = 1$, the single step $h_{1,0} = \frac{1}{1-r}$ with $\lambda_{1,0} = \frac{r}{2(1-r)}$, $\lambda_{0,1} = \frac{2-r}{2(1-r)}$ is the classical 1-step (AKZ) identity: $M_{0,1} = 0$, $c_0 = \frac{h_1(3-h_1^2)}{4}$, $c_1 = \frac{h_1}{4}$. Now let $N \ge 2$ and let $e_p^\star := \eta_1$ if $p = 0$ and $e_p^\star := \zeta$ if $1 \le p \le N - 1$.

1. *Superdiagonal $(p, p+1)$ ($0 \le p \le N - 1$):* By Claim B(1) and `(SUM-A)`, $\sum_{i=p+1}^N \tilde{a}_i S^{(i)}_{p,p+1} = \frac{2 e_p^\star}{r}(\tilde{a}_{p+1} - r A_{p+1})$ (using $\frac{2}{1-r} = \frac{2\eta_1}{r}$ for $p=0$ and $\frac{2-r}{1-r} = \frac{2\zeta}{r}$ for $p \ge 1$). Dividing the $(p, p+1)$ entry of `(TARGET)` by $-e_p^\star$:
   $$
   d_{p+1} - 2\left(1 + \frac{A_p}{1-r}\right) + \frac{2}{r}(\tilde{a}_{p+1} - r A_{p+1})
   \stackrel{?}{=} 4 c_{p+1}.
   $$
   - For $p = N - 1$ ($A_{N-1} = \tilde{a}_N = \frac{r}{2}$, $A_N = 0$, $d_N = \frac{2}{1-r}$): the LHS equals $\frac{2}{1-r} - \frac{2-r}{1-r} + 1 = \frac{1}{1-r} = 4 c_N$.
   - For $0 \le p \le N - 2$: substituting $d_{p+1} = 4 + \frac{4(\tilde{a}_{p+1} + A_{p+1})}{1-r}$ and $A_p = \tilde{a}_{p+1} + r A_{p+1}$, the LHS equals
     $$
     4 - 2 + \tilde{a}_{p+1}\left(\frac{4-2}{1-r} + \frac{2}{r}\right) + A_{p+1}\left(\frac{4-2r}{1-r} - 2\right)
     = 2 + \frac{2\tilde{a}_{p+1}}{r(1-r)} + \frac{2 A_{p+1}}{1-r}
     = 2 + \frac{2 A_p}{r(1-r)}
     = 4 c_{p+1}.
     $$

2. *Diagonal $(N, N)$:* $d_N - (1 + \frac{A_{N-1}}{1-r}) - \frac{\tilde{a}_N}{1-r} = \frac{2}{1-r} - (1 + \frac{r}{2(1-r)}) - \frac{r}{2(1-r)} = \frac{1}{1-r} = 4 c_N$.

3. *Diagonal $(0, 0)$:* Using $d_0 = 2 + \frac{4 A_0}{1-r}$, $d_1 = 4 + \frac{4(\tilde{a}_1 + A_1)}{1-r}$, Claim B(2), and $A_0 = \tilde{a}_1 + r A_1$,
   $$
   \begin{aligned}
   (E D_{\mathrm{wt}} E^\top - E W E^\top)_{0,0}
   &= \left(2 + \frac{4 A_0}{1-r}\right) + \eta_1^2\left(4 + \frac{4(\tilde{a}_1 + A_1)}{1-r}\right)
      - 4\eta_1^2\left(1 + \frac{A_0}{1-r}\right) - \frac{4\tilde{a}_1}{1-r} - \frac{4 r A_1}{(1-r)^2} \\
   &= 2 + \frac{4(A_0 - \tilde{a}_1 - r A_1)}{1-r}
      + \frac{4 r^2}{(1-r)^3}\big(\tilde{a}_1 + A_1 - A_0 - (1-r) A_1\big)
   = 2 = 4(c_0 + \eta_1^2 c_1).
   \end{aligned}
   $$

4. *Diagonal $(p, p)$ ($1 \le p \le N - 1$):* Write $d_{p+1} = 4 - 2\mathbf{1}_{p=N-1} + \frac{4(\tilde{a}_{p+1} + A_{p+1})}{1-r}$ (note $A_N = 0$, $\tilde{a}_N = A_{N-1}$ so this holds uniformly including $p = N-1$) and $c_{p+1} = \frac{1}{2} - \frac{1}{2}\mathbf{1}_{p=N-1} + \frac{A_p}{2 r(1-r)}$. Substituting $\tilde{a}_p = A_{p-1} - r A_p$ and $\tilde{a}_{p+1} = A_p - r A_{p+1}$ into $(E D_{\mathrm{wt}} E^\top - E W E^\top)_{p,p} - 4(c_p + \zeta^2 c_{p+1})$, the indicator terms $-2\zeta^2\mathbf{1}_{p=N-1}$ and $-4\zeta^2(-\frac{1}{2}\mathbf{1}_{p=N-1})$ cancel identically! Collecting coefficients of $1$, $A_{p-1}$, $A_p$, and $A_{p+1}$:
   - Constant term: $4 + 4\zeta^2 - 1 - 4\zeta^2 - 2 - 2\zeta^2 = 1 - 2\zeta^2$.
   - Coefficient of $A_{p-1}$: $\frac{4 - 1 - 1}{1-r} - \frac{2}{r(1-r)} = -\frac{2}{r}$.
   - Coefficient of $A_p$:
     $$
     \frac{4(1-r)}{1-r} + \frac{4\zeta^2}{1-r} - \frac{4\zeta^2}{1-r} + \frac{r}{1-r} - \frac{4-3r}{1-r} - \frac{2\zeta^2}{r(1-r)}
     = 4 - \frac{4-4r}{1-r} - \frac{2\zeta^2}{r(1-r)}
     = -\frac{2\zeta^2}{r(1-r)} = \frac{2 q}{r}.
     $$
   - Coefficient of $A_{p+1}$ (for $p \le N-2$):
     $$
     \frac{4\zeta^2(1-r)}{1-r} + \frac{r(4-3r)}{1-r} - \frac{r(4 - 3r - r^2 + r^3)}{(1-r)^2}
     = 4\zeta^2 - \frac{r^2(2-r)^2}{(1-r)^2} = 0,
     $$
     because $4\zeta^2 = \frac{r^2(2-r)^2}{(1-r)^2}$!

   Hence, **identically** for every $1 \le p \le N - 1$,
   $$
   (E D_{\mathrm{wt}} E^\top - E W E^\top)_{p,p} - 4(c_p + \zeta^2 c_{p+1})
   = -\frac{2}{r}\left(A_{p-1} - q A_p - r\left(\frac{1}{2} - \zeta^2\right)\right)
   = 0
   $$
   by `(REC-A)`. This establishes `(TARGET)`, hence $M = \operatorname{diag}(c_0, \dots, c_N)$ identically! $\square$

---

### Step 4.4: Completion of Theorem 1 and Proof of the Refutation of Conjecture 1

By Lemma 0 (`(INT)` and `(LB)`), Lemma 2 (`(TEL)` and strict positivity), and Step 4.3 ($M = \operatorname{diag}(c_0, \dots, c_N)$), summing the non-negative interpolation inequalities with multipliers $\lambda_{i,j}$ and adding $f_N - f_\star - \frac{1}{2}\|g_N\|^2 \ge 0$ gives
$$
0 \le \sum_{k=0}^{N-1} \lambda_{k,k+1} \Phi_{k,k+1} + \sum_{0 \le j < i \le N} \lambda_{i,j} \Phi_{i,j} + \left(f_N - f_\star - \frac{1}{2}\|g_N\|^2\right)
= (f_0 - f_\star) - \sum_{i=0}^{N} \tilde{c}_i \|g_i\|^2,
$$
where $\tilde{c}_i = c_i > 0$ for $0 \le i \le N-1$ and $\tilde{c}_N = c_N + \frac{1}{2} > 0$. Therefore,
$$
\left(\sum_{i=0}^{N} \tilde{c}_i\right) \min_{i \in [0:N]} \|g_i\|^2 \le \sum_{i=0}^{N} \tilde{c}_i \|g_i\|^2 \le f_0 - f_\star.
$$
For $N = 1$, $\Sigma_1(r) = c_0 + c_1 + \frac{1}{2} = \frac{1}{2} + \frac{1}{1-r} - \frac{1}{4(1-r)^3}$. For $N \ge 2$, summing `(CLOSED-c)` together with $\tilde{c}_N = K_c = \rho_\infty(r)(1 - q)$ and $c_0 = \frac{1}{2} - \eta_1^2 \rho_\infty(r)(1 - q^N)$ yields
$$
\begin{aligned}
\Sigma_N(r) := \sum_{i=0}^{N} \tilde{c}_i
&= \frac{1}{2} - \eta_1^2 \rho_\infty(r)(1 - q^N) + \rho_\infty(r)\sum_{m=1}^{N} (1 - q^m) \\
&= N\,\rho_\infty(r) + \frac{1}{2} - \rho_\infty(r)\left(\eta_1^2 + \frac{q}{1 - q}\right)(1 - q^N).
\end{aligned}
$$
Restoring $L > 0$ proves the closed-form bound of Theorem 1.

**Refutation of Conjecture 1:**
1. At $r = \frac{1}{7} \in (0, \frac{1}{4}]$, $\rho_\infty(\frac{1}{7}) = \frac{4788}{6217}$, $\eta_1 = \frac{1}{6}$, $\zeta = \frac{13}{84}$, $q = -\frac{169}{6048}$, and $\eta_1^2 + \frac{q}{1-q} = \frac{1}{36} - \frac{169}{6217} = \frac{133}{223812} > 0$. Since $27 \cdot 4788^2 - 16 \cdot 6217^2 = 556{,}064 > 0$, we have $\rho_\infty(\frac{1}{7}) > \frac{4}{3\sqrt{3}}$. Moreover, for every $N \ge 2$,
   $$
   \Sigma_N\!\left(\tfrac{1}{7}\right) - \left(N\,\frac{4}{3\sqrt{3}} + \frac{1}{2}\right)
   = N\left(\frac{4788}{6217} - \frac{4}{3\sqrt{3}}\right) - \frac{4788}{6217}\cdot\frac{133}{223812}\big(1 - q^N\big).
   $$
   At $N = 2$, $\Sigma_2(\frac{1}{7}) - \frac{1}{2} = \frac{1149481}{746496} \approx 1.539835 > 1.539601 \approx 2\cdot\frac{4}{3\sqrt{3}}$ (verified by the exact integer check $27(\Sigma_2(\frac{1}{7}) - \frac{1}{2})^2 > 64$); for every $N \ge 3$, since $|q| < \frac{1}{35}$ we have $1 - q^N \le 1 - q^3 < 1 + \frac{1}{40000}$ and $N(\frac{4788}{6217} - \frac{4}{3\sqrt{3}}) \ge 3 \cdot 0.000346 > 0.001038 > 0.000458 > \frac{4788}{6217}\cdot\frac{133}{223812}(1 - q^3)$. Thus $\mathrm{SM}(\frac{1}{7})$ strictly beats (AKZ) for **every** $N \ge 2$ and satisfies
   $$
   \limsup_{N \to \infty} N \cdot \mathcal{R}^\star(\mathcal{M}_N; \mathcal{F})
   \le \lim_{N \to \infty} \frac{N}{\Sigma_N(\frac{1}{7})}
   = \frac{6217}{4788} < \frac{3\sqrt{3}}{4},
   $$
   unconditionally refuting Conjecture 1.
2. Differentiating $\rho_\infty(r) = \frac{P(r)}{Q(r)}$ with $P(r) = (3-2r)(1-r)^2$ and $Q(r) = 4(1-r)^3 + r^2(2-r)^2$:
   $$
   P'(r) Q(r) - P(r) Q'(r) = -2(1 - r)\big(r^5 - 6r^4 + 18r^3 - 28r^2 + 18r - 2\big) =: -2(1-r)\,p(r).
   $$
   On $(0, 1)$, $p'(r) = 5r^4 - 24r^3 + 54r^2 - 56r + 18$. Check $p''(r) = 20r^3 - 72r^2 + 108r - 56 = 4(5r^3 - 18r^2 + 27r - 14) = 4\big((r-1)(5r^2 - 13r + 14)\big) < 0$ for all $r \in (0, 1)$ (since $5r^2 - 13r + 14$ has discriminant $169 - 280 < 0$). Hence $p'(r)$ is strictly decreasing on $(0, 1)$ with $p'(0) = 18 > 0$ and $p'(1) = -3 < 0$, so $p$ is strictly unimodal on $(0, 1)$ with $p(0) = -2 < 0$ and $p(1) = 1 > 0$. Therefore $p$ has a **unique root** $r^* \in (0, 1)$, where $p$ changes sign from $-$ to $+$, so $\rho_\infty'(r) > 0$ on $(0, r^*)$ and $\rho_\infty'(r) < 0$ on $(r^*, 1)$. Evaluating $p$ at rational endpoints $\frac{1383608}{10^7}$ and $\frac{1383609}{10^7}$ certifies $r^* \in (0.1383608,\, 0.1383609)$, $\zeta^* \in (0.1494696,\, 0.1494698)$, and $C_\infty(r^*) = \frac{1}{\rho_\infty(r^*)} \in (1.2984061,\, 1.2984063) < \frac{3\sqrt{3}}{4}$. $\square$

| $N$ | BnB-PEP Optimal (Published Table 13) | Anytime $\mathrm{SM}(\frac{11}{80})$ | Anytime $\mathrm{SM}(\frac{1}{7})$ | (AKZ) | Share of BnB-PEP Gain ($\mathrm{SM}(\frac{11}{80})$) |
|---:|---:|---:|---:|---:|---:|
| $1$ | $0.7875254$ | $0.7875374$ | $0.7876026$ | $0.7875254$ | — |
| $2$ | $0.4902031$ | $0.4902045$ | $0.4902356$ | $0.4902920$ | $98.45\%$ |
| $3$ | $0.3558535$ | $0.3558543$ | $0.3558742$ | $0.3559478$ | $99.14\%$ |
| $4$ | $0.2793046$ | $0.2793052$ | $0.2793196$ | $0.2793919$ | $99.30\%$ |
| $5$ | $0.2298589$ | $0.2298593$ | $0.2298706$ | $0.2299378$ | $99.44\%$ |
| $10$ | $0.1219308$ | $0.1219310$ | $0.1219363$ | $0.1219809$ | $99.50\%$ |
| $25$ | $0.0506221$ | $0.0506227$ | $0.0506247$ | $0.0506457$ | $97.26\%$ |
| $\infty$ ($N\cdot \mathcal{R}$) | $\le 1.2984062$ | $1.2984079$ | $1.2984545$ | $1.2990381$ | — |

---

## 5. Proof of Theorem 2 (Exact All-$N$ Primal Attainment and Minimal Dimension $d_{\min} = N + 1$)

Fix $r \in (0, \frac{1}{4}]$ and $N \ge 1$ (with $L = 1$; scale gradients by $\sqrt{\Delta / \Sigma_N(r)}$ and function values by $\Delta / \Sigma_N(r)$ for general $L, \Delta > 0$). Define
$$
\alpha := \frac{1 - r}{2 - r},
\qquad
K_\gamma := \frac{1 - 3r}{2(1 - r)} - \frac{r^3}{4(1 - r)^2},
\qquad
\delta_0 := \frac{1}{1 - r} - \frac{1}{4(1 - r)^3}.
$$
Observe two key identities linking $\alpha$ to $r$ and $\zeta = \frac{r(2-r)}{2(1-r)}$:
$$
\alpha \zeta = \frac{r}{2},
\qquad
\frac{\alpha}{1 - r} + \alpha = \frac{1}{2 - r} + \frac{1 - r}{2 - r} = 1.
\tag{ID-$\alpha$}
$$
Define $\{\gamma_j\}_{j=1}^N$ and $\{\delta_k\}_{k=0}^{N-1}$ by
$$
\gamma_1 := 1 - \frac{1}{2(1 - r)^2},
\qquad
\gamma_j := q\,\gamma_{j-1} + K_\gamma \quad (j \ge 2),
\qquad
\delta_k := \rho_\infty(r) + \big(\delta_0 - \rho_\infty(r)\big)\, q^k \quad (k \ge 0).
$$
Define the symmetric $(N+1) \times (N+1)$ matrix $G$ and function values $\{f_k\}_{k=0}^N$ by
$$
G_{i, i} := 1, \qquad G_{i, j} = G_{j, i} := \gamma_j\,\alpha^{j - 1 - i} \quad (0 \le i < j \le N),
\qquad
f_N := \frac{1}{2}, \qquad f_k := f_{k+1} + \delta_k \quad (0 \le k \le N - 1).
\tag{PRIMAL}
$$

### Step 5.1: Strict Positive Definiteness $G \succ 0$ for Every $N \ge 1$

**Lemma 3.** For every $r \in (0, \frac{1}{4}]$ and every $N \ge 1$:
1. $\gamma_j \in (\frac{1}{10}, \alpha)$ for all $1 \le j \le N$, and $\delta_k > 0$ for all $0 \le k \le N - 1$.
2. With the invertible upper-bidiagonal matrix $U_\alpha \in \mathbb{R}^{(N+1)\times(N+1)}$ given by $(U_\alpha v)_i := v_i - \alpha v_{i+1}$ ($0 \le i \le N-1$) and $(U_\alpha v)_N := v_N$, the matrix $T := U_\alpha G U_\alpha^\top$ is **exact tridiagonal** with entries
   $$
   T_{p, p} = 1 + \alpha^2 - 2\alpha\gamma_{p+1} \;\; (0 \le p \le N-1),
   \qquad
   T_{N, N} = 1,
   \qquad
   T_{p, p+1} = T_{p+1, p} = \gamma_{p+1} - \alpha \;\; (0 \le p \le N-1),
   $$
   and strictly diagonally dominant with Gershgorin lower bound $\lambda_{\min}(T) > \frac{41}{140} > 0$. Consequently, $G = U_\alpha^{-1} T U_\alpha^{-\top} \succ 0$.

*Proof of Lemma 3.*
On $r \in (0, \frac{1}{4}]$: $\alpha = \frac{1-r}{2-r} \in [\frac{3}{7}, \frac{1}{2})$, $\gamma_1 \in [\frac{1}{9}, \frac{1}{2})$, and $K_\gamma = \frac{1}{2} - \frac{r}{1-r} - \frac{r^3}{4(1-r)^2} \in [\frac{23}{144}, \frac{1}{2})$ is strictly decreasing. Directly:
$$
\alpha - \gamma_1 = \frac{r(3 - 2r)}{2(1-r)^2(2-r)} > 0,
\qquad
\alpha - K_\gamma = \frac{r(3 - r)}{2(1-r)(2-r)} + \frac{r^3}{4(1-r)^2} > 0.
$$
By induction on $j \ge 1$, assuming $\gamma_{j-1} \in (\frac{1}{10}, \alpha) \subset (0, \frac{1}{2})$ and using $q \in [-\frac{49}{432}, 0)$:
$$
\gamma_j = K_\gamma + q \gamma_{j-1} > \frac{23}{144} - \frac{49}{432}\cdot\frac{1}{2} = \frac{89}{864} > \frac{1}{10},
\qquad
\gamma_j < K_\gamma < \alpha.
$$
For $\delta_k$: $\delta_0 \in [\frac{20}{27}, \frac{4}{3\sqrt{3}}] \subset (\frac{7}{10}, \frac{4}{5})$ and $\rho_\infty(r) = \frac{K_c}{1-q} \ge \frac{3/4}{1 + 49/432} > \frac{2}{3}$, while $\rho_\infty(r) < \frac{4}{5}$; thus $|\delta_0 - \rho_\infty(r)| < \frac{1}{4}$ and $\delta_k > \frac{2}{3} - \frac{1}{8}\cdot\frac{1}{4} = \frac{61}{96} > 0$.

For part (2), let $H := U_\alpha G$. For $0 \le i \le j - 2$, $H_{i,j} = G_{i,j} - \alpha G_{i+1,j} = \gamma_j \alpha^{j-1-i} - \alpha \gamma_j \alpha^{j-2-i} = 0$. Therefore, for $0 \le p \le q - 2$, $T_{p,q} = H_{p,q} - \alpha H_{p,q+1} = 0$ (and $T_{p,N} = H_{p,N} = 0$ when $p \le N-2$). Thus $T$ is tridiagonal. Its superdiagonal is $T_{p,p+1} = H_{p,p+1} - \alpha H_{p,p+2} = H_{p,p+1} = G_{p,p+1} - \alpha G_{p+1,p+1} = \gamma_{p+1} - \alpha$, and its diagonal is $T_{p,p} = H_{p,p} - \alpha H_{p,p+1} = (1 - \alpha \gamma_{p+1}) - \alpha(\gamma_{p+1} - \alpha) = 1 + \alpha^2 - 2\alpha\gamma_{p+1}$ (and $T_{N,N} = G_{N,N} = 1$). Since $\gamma_k \in (\frac{1}{10}, \alpha)$ and $\alpha \in [\frac{3}{7}, \frac{1}{2})$, we have $0 < \alpha - \gamma_k < \frac{2}{5}$, $1 - \alpha^2 > \frac{3}{4}$, and $0 < 1 - 2\alpha \le \frac{1}{7}$. Hence for every $0 \le p \le N-1$,
$$
T_{p,p} - |T_{p,p-1}| - |T_{p,p+1}|
\ge \big(1 - \alpha^2 + 2\alpha(\alpha - \gamma_{p+1})\big) - (\alpha - \gamma_p) - (\alpha - \gamma_{p+1})
= (1 - \alpha^2) - (1 - 2\alpha)(\alpha - \gamma_{p+1}) - (\alpha - \gamma_p)
> \frac{3}{4} - \frac{1}{7}\cdot\frac{2}{5} - \frac{2}{5} = \frac{41}{140},
$$
(omitting the $\alpha - \gamma_p$ term when $p = 0$), while at $p = N$, $T_{N,N} - |T_{N,N-1}| = 1 - (\alpha - \gamma_N) > \frac{3}{5} > \frac{41}{140}$. By Gershgorin's circle theorem, $T \succ \frac{41}{140} I \succ 0$, so $G \succ 0$. $\square$

---

### Step 5.2: Exact Realization, All Interpolation Equalities and Slacks, and $d_{\min} = N + 1$

Since $G \succ 0$, let $g_0, \dots, g_N \in \mathbb{R}^{N+1}$ be linearly independent unit vectors with Gram matrix $G$ (e.g., via exact Cholesky $G = R^\top R$), set $x_0 := 0$, generate $x_1, \dots, x_N \in \mathbb{R}^{N+1}$ by `(SM(r))`, and set $x_\star := x_N - g_N \in \mathbb{R}^{N+1}$, $g_\star := 0$, $f_\star := 0$. Let $d_k := x_k - x_{k+1}$.

**Lemma 4 (Exact Primal Inner-Product Identities).**
1. For all $0 \le k < m \le N$: $\langle g_m, d_k \rangle = \frac{1}{1-r} G_{k, m}$.
2. For all $0 \le p < m \le N - 1$: $\langle g_p, d_m \rangle = \beta_m \alpha^{m - 1 - p}$ where $\beta_m := \langle g_{m-1}, d_m \rangle$.
3. For all $0 \le k < m \le N - 1$: $\langle d_k, d_m \rangle = \frac{1}{1-r}\langle g_k, d_m \rangle = \frac{1}{1-r}\beta_m \alpha^{m - 1 - k}$.
4. Let $\sigma_k := \langle g_k, d_k \rangle$. Then $\sigma_0 = \frac{1}{1-r}$, and for every $1 \le k \le N - 1$,
   $$
   \sigma_k = 1 + \zeta + \frac{r\zeta}{1 - r}\gamma_k,
   \qquad
   \beta_k = \alpha(\sigma_k - 1) + \gamma_k,
   $$
   and for every $0 \le k \le N - 1$,
   $$
   \|d_k\|^2 = 2(1 - \gamma_{k+1}) = \|g_k - g_{k+1}\|^2,
   \qquad
   \langle g_k + g_{k+1}, d_k \rangle = \sigma_k + \frac{1}{1-r}\gamma_{k+1} = 2\delta_k = 2(f_k - f_{k+1}).
   $$

*Proof of Lemma 4.*
For (1), if $k = 0$ then $d_0 = \frac{1}{1-r} g_0$ so $\langle g_m, d_0 \rangle = \frac{1}{1-r} G_{0, m}$. For $k \ge 1$, using `(H1)`, $G_{j,m} = \gamma_m \alpha^{m-1-j}$, and $\alpha\zeta = \frac{r}{2}$ from `(ID-alpha)`:
$$
\langle g_m, d_k \rangle
= \gamma_m \alpha^{m-1-k}\left[1 + \zeta + \zeta\sum_{s=1}^{k-1}\left(\frac{r}{2}\right)^s + \frac{r}{1-r}\left(\frac{r}{2}\right)^k\right]
= G_{k,m}\left[1 + \frac{\zeta}{1 - r/2}\right] = \frac{1}{1-r} G_{k,m},
$$
because $\frac{\zeta}{1 - r/2} = \frac{r}{1-r}$ cancels the $(r/2)^k$ boundary term identically!

For (2), we induct on $m \ge 1$: for $m = 1$, $p = 0$ holds tautologically. Assuming (2) for $m - 1$, take $\langle g_p, \cdot \rangle$ with $d_m = (1+\zeta) g_m + \zeta(d_{m-1} - g_{m-1})$ for any $0 \le p < m$:
- if $p = m - 1$, $\langle g_{m-1}, d_m \rangle = \beta_m = (1+\zeta)\gamma_m + \zeta(\sigma_{m-1} - 1)$;
- if $p \le m - 2$, every term on the right scales by $\alpha^{m-1-p}$: $G_{p,m} = \gamma_m \alpha^{m-1-p}$, $\langle g_p, d_{m-1} \rangle = \beta_{m-1}\alpha^{m-2-p}$, and $G_{p,m-1} = \gamma_{m-1}\alpha^{m-2-p}$, so $\langle g_p, d_m \rangle = \big[(1+\zeta)\gamma_m + \frac{\zeta}{\alpha}(\beta_{m-1} - \gamma_{m-1})\big]\alpha^{m-1-p}$.
Now verify that $(1+\zeta)\gamma_m + \frac{\zeta}{\alpha}(\beta_{m-1} - \gamma_{m-1}) = \beta_m$: by part (4) below (proved jointly by induction on $m$), $\beta_{m-1} - \gamma_{m-1} = \alpha(\sigma_{m-1} - 1)$, so $\frac{\zeta}{\alpha}(\beta_{m-1} - \gamma_{m-1}) = \zeta(\sigma_{m-1} - 1)$, matching $\beta_m$!

Part (3) follows from part (2) by the exact same geometric sum as part (1), since $\langle g_j, d_m \rangle = \beta_m \alpha^{m-1-j}$ for all $j \le k < m$.

For (4), at $k = 0$: $\sigma_0 = \frac{1}{1-r}$, $\|d_0\|^2 = \frac{1}{(1-r)^2} = 2(1 - \gamma_1)$, and $\sigma_0 + \frac{1}{1-r}\gamma_1 = \frac{1}{1-r}(2 - \frac{1}{2(1-r)^2}) = 2\delta_0$. Now let $k \ge 1$ and assume $\beta_k = \alpha(\sigma_k - 1) + \gamma_k$ holds for indices $< k$. Taking $\langle g_k, \cdot \rangle$ with $d_k = (1+\zeta) g_k + \zeta(d_{k-1} - g_{k-1})$ and using part (1) gives
$$
\sigma_k = 1 + \zeta + \zeta\left(\frac{1}{1-r} - 1\right)\gamma_k = 1 + \zeta + \frac{r\zeta}{1-r}\gamma_k.
$$
Check $\beta_k = (1+\zeta)\gamma_k + \zeta(\sigma_{k-1} - 1)$ versus $\alpha(\sigma_k - 1) + \gamma_k$:
- At $k = 1$: $\beta_1 = (1+\zeta)\gamma_1 + \zeta(\frac{1}{1-r} - 1) = (1+\zeta)\gamma_1 + \frac{r\zeta}{1-r}$, while $\alpha(\sigma_1 - 1) + \gamma_1 = \alpha(\zeta + \frac{r\zeta}{1-r}\gamma_1) + \gamma_1 = \frac{r}{2} + \left(1 + \frac{r^2}{2(1-r)}\right)\gamma_1$. Using $\zeta - \frac{r^2}{2(1-r)} = \frac{r(2-r) - r^2}{2(1-r)} = r$ and $\gamma_1 = 1 - \frac{1}{2(1-r)^2}$, their difference is
  $$
  r\gamma_1 + \frac{r\zeta}{1-r} - \frac{r}{2}
  = r\left(1 - \frac{1}{2(1-r)^2} + \frac{r(2-r)}{2(1-r)^2} - \frac{1}{2}\right)
  = r\left(\frac{1}{2} - \frac{(1-r)^2}{2(1-r)^2}\right) = 0.
  $$
- At $k \ge 2$: $\sigma_{k-1} - 1 = \zeta + \frac{r\zeta}{1-r}\gamma_{k-1}$, so
  $$
  \begin{aligned}
  \beta_k - \big(\alpha(\sigma_k - 1) + \gamma_k\big)
  &= \left(\zeta - \frac{r\alpha\zeta}{1-r}\right)\gamma_k + \zeta^2 + \frac{r\zeta^2}{1-r}\gamma_{k-1} - \alpha\zeta \\
  &= r\,\gamma_k + \zeta^2 - r q\,\gamma_{k-1} - \frac{r}{2}
  = r\big(\gamma_k - q\gamma_{k-1}\big) + \zeta^2 - \frac{r}{2}.
  \end{aligned}
  $$
  Substituting $\gamma_k - q\gamma_{k-1} = K_\gamma = \frac{1-3r}{2(1-r)} - \frac{r^3}{4(1-r)^2}$ and $\zeta^2 = \frac{r^2(2-r)^2}{4(1-r)^2}$ yields
  $$
  r K_\gamma + \zeta^2 - \frac{r}{2}
  = \frac{2r(1-3r)(1-r) - r^4 + r^2(2-r)^2 - 2r(1-r)^2}{4(1-r)^2}
  = \frac{r(-4r(1-r) - r^3 + r(4-4r+r^2))}{4(1-r)^2} = 0!
  $$
Now compute $\|d_k\|^2$ using $d_k = (1+\zeta) g_k + \zeta(d_{k-1} - g_{k-1})$ and part (3):
$$
\begin{aligned}
\|d_k\|^2 &= (1+\zeta)\sigma_k + \zeta\left(\frac{1}{1-r} - 1\right)\beta_k
= (1+\zeta)\sigma_k + \frac{r\zeta}{1-r}\big(\alpha(\sigma_k - 1) + \gamma_k\big) \\
&= \left(1 + \zeta + \frac{r^2}{2(1-r)}\right)\sigma_k - \frac{r^2}{2(1-r)} + \frac{r\zeta}{1-r}\gamma_k.
\end{aligned}
$$
Since $1 + \zeta + \frac{r^2}{2(1-r)} = \frac{1}{1-r}$ (check: $1 + \frac{r(2-r)+r^2}{2(1-r)} = 1 + \frac{r}{1-r} = \frac{1}{1-r}$!) and $\sigma_k = 1 + \zeta + \frac{r\zeta}{1-r}\gamma_k$,
$$
\|d_k\|^2
= \frac{1+\zeta}{1-r} - \frac{r^2}{2(1-r)} + \frac{r\zeta(2-r)}{(1-r)^2}\gamma_k
= 2 - 2 K_\gamma - 2 q \gamma_k
= 2(1 - \gamma_{k+1}),
$$
where $(1-r)(2 - 2K_\gamma) = (1+r) + \frac{r^3}{2(1-r)} = 1 + \frac{r(2-r)}{2(1-r)} - \frac{r^2}{2} = 1 + \zeta - \frac{r^2}{2}$, and $\frac{r\zeta(2-r)}{(1-r)^2} = \frac{2\zeta^2}{1-r} = -2q$.

Finally, to prove $\sigma_k + \frac{1}{1-r}\gamma_{k+1} = 2\delta_k$ for all $k \ge 0$, we already verified $k = 0$ ($\sigma_0 + \frac{\gamma_1}{1-r} = 2\delta_0$), and for $k \ge 1$ we compute the linear combination $\big(\sigma_k + \frac{\gamma_{k+1}}{1-r}\big) - q\big(\sigma_{k-1} + \frac{\gamma_k}{1-r}\big)$ directly:
- For $k \ge 2$: $\sigma_k - q\sigma_{k-1} = (1+\zeta)(1-q) + \frac{r\zeta}{1-r}(\gamma_k - q\gamma_{k-1}) = (1+\zeta)(1-q) + \frac{r\zeta}{1-r} K_\gamma$ and $\frac{\gamma_{k+1} - q\gamma_k}{1-r} = \frac{K_\gamma}{1-r}$, so
  $$
  \left(\sigma_k + \frac{\gamma_{k+1}}{1-r}\right) - q\left(\sigma_{k-1} + \frac{\gamma_k}{1-r}\right)
  = (1+\zeta)(1-q) + \frac{1 + r\zeta}{1-r} K_\gamma.
  $$
  Substituting $1 + \zeta = \frac{2-r^2}{2(1-r)}$, $1 - q = \frac{4(1-r)^3 + r^2(2-r)^2}{4(1-r)^3}$, $1 + r\zeta = \frac{2 - 2r + 2r^2 - r^3}{2(1-r)}$, and $K_\gamma = \frac{2 - 8r + 6r^2 - r^3}{4(1-r)^2}$, the numerator over $8(1-r)^4$ simplifies identically to
  $$
  (2-r^2)(4-12r+16r^2-8r^3+r^4) + (2-2r+2r^2-r^3)(2-8r+6r^2-r^3)
  = 12(1-r)^3 - 8r(1-r)^3
  = 4(3-2r)(1-r)^3,
  $$
  yielding $\frac{3-2r}{2(1-r)} = 2 K_c = 2\rho_\infty(r)(1-q)$ identically.
- For $k = 1$: since $\sigma_0 = \frac{1}{1-r}$, $\sigma_1 = 1 + \zeta + \frac{r\zeta}{1-r}\gamma_1$, and $\gamma_2 - q\gamma_1 = K_\gamma$,
  $$
  \left(\sigma_1 + \frac{\gamma_2}{1-r}\right) - q\left(\sigma_0 + \frac{\gamma_1}{1-r}\right)
  = 1 + \zeta + \frac{K_\gamma - q}{1-r} + \frac{r\zeta}{1-r}\gamma_1
  = \frac{3 - 2r}{2(1-r)} = 2 K_c,
  $$
  which reduces over $4(1-r)^4$ to $2(2-r^2)(1-r)^3 + (2-8r+6r^2-r^3)(1-r) + r^2(2-r)^2 + r^2(2-r)(2(1-r)^2 - 1) = 2(3-2r)(1-r)^3$ (both polynomial identities are checked identically in `verify.py`).
Since $2\delta_k = 2 K_c + q(2\delta_{k-1})$ for every $k \ge 1$ with initial value $2\delta_0 = \sigma_0 + \frac{\gamma_1}{1-r}$, induction yields $\sigma_k + \frac{1}{1-r}\gamma_{k+1} = 2\delta_k$ for all $k \ge 0$. $\square$

**Lemma 5 (All Interpolation Inequalities on $\{0, \dots, N, \star\}$ Hold).**
With $f_\star = 0, g_\star = 0, x_\star = x_N - g_N$:
1. $\Phi_{k, k+1} = \Phi_{k+1, k} = 0$ for every $0 \le k \le N - 1$.
2. $\Phi_{j, i} = 0$ for every $0 \le i < j \le N$.
3. $\Phi_{i, j} > 0$ for every $0 \le i \le j - 2 \le N - 2$.
4. $\Phi_{\star, i} = 0$ for every $0 \le i \le N$, $\Phi_{N, \star} = 0$, $\Phi_{i, \star} > 0$ for every $0 \le i \le N - 1$, and $f_i - f_\star - \frac{1}{2}\|g_i\|^2 \ge 0$ for every $0 \le i \le N$.

*Proof of Lemma 5.*
1. By Lemma 4(4), for every $0 \le k \le N-1$, $\|d_k\|^2 = \|g_k - g_{k+1}\|^2$ and $\langle g_k + g_{k+1}, d_k \rangle = 2(f_k - f_{k+1})$, so both $\Phi_{k, k+1} = (f_k - f_{k+1}) + \frac{1}{4}\|d_k\|^2 - \frac{1}{2}\langle g_k + g_{k+1}, d_k \rangle - \frac{1}{4}\|g_k - g_{k+1}\|^2 = 0$ and $\Phi_{k+1, k} = 0$.
2. Set $Q(i, j) := 4\Phi_{j, i} = 4(f_j - f_i) + \|x_i - x_j\|^2 + 2\langle g_i + g_j, x_i - x_j \rangle - \|g_i - g_j\|^2$ for $0 \le i < j \le N$. We already have $Q(i, i+1) = 0$. For $j = i + 2$, subtracting $Q(i, i+1) = Q(i+1, i+2) = 0$ and substituting Lemma 4(1)–(4):
   $$
   \begin{aligned}
   Q(i, i+2)
   &= 2\langle d_i, d_{i+1} \rangle + 2\langle g_i, d_{i+1} \rangle + 2\langle g_{i+2}, d_i \rangle - 2\langle g_{i+1}, d_i + d_{i+1} \rangle + 2(1 + G_{i,i+2} - G_{i,i+1} - G_{i+1,i+2}) \\
   &= 2\left(\frac{1}{1-r} + 1\right)\beta_{i+1} + 2\left(\frac{1}{1-r} + 1\right)\alpha\gamma_{i+2} - 2\left(\frac{1}{1-r} + 1\right)\gamma_{i+1} - 2(\sigma_{i+1} - 1) - 2\gamma_{i+2} \\
   &= \frac{2}{\alpha}\Big(\beta_{i+1} - \gamma_{i+1} - \alpha(\sigma_{i+1} - 1)\Big) + 2\left(\frac{\alpha}{1-r} + \alpha - 1\right)\gamma_{i+2} = 0,
   \end{aligned}
   $$
   by Lemma 4(4) and `(ID-alpha)`. For $j \ge i + 3$, compute the discrete mixed second difference $\Delta_{i,j} := Q(i,j) - Q(i,j-1) - Q(i+1,j) + Q(i+1,j-1)$:
   $$
   \begin{aligned}
   \Delta_{i, j}
   &= 2\langle d_i, d_{j-1} \rangle + 2\langle g_i - g_{i+1}, d_{j-1} \rangle + 2\langle g_j - g_{j-1}, d_i \rangle + 2(G_{i,j} - G_{i,j-1} - G_{i+1,j} + G_{i+1,j-1}) \\
   &= 2\beta_{j-1}\alpha^{j-3-i}\!\left(\frac{\alpha}{1-r} + \alpha - 1\right)
      + 2\big(\gamma_j \alpha^{j-2-i} - \gamma_{j-1}\alpha^{j-3-i}\big)\!\left(\frac{\alpha}{1-r} + \alpha - 1\right)
   = 0
   \end{aligned}
   $$
   by `(ID-alpha)`! Inducting on $j - i \ge 3$ immediately gives $Q(i, j) = 0$ for all $0 \le i < j \le N$.
3. For every $0 \le i \le j - 2$, adding $\Phi_{i, j} + \Phi_{j, i} = \frac{1}{2}(\|x_i - x_j\|^2 - \|g_i - g_j\|^2)$ and using $\Phi_{j, i} = 0$ gives $\Phi_{i, j} = \frac{1}{2}(\|x_i - x_j\|^2 - \|g_i - g_j\|^2)$. Because all step coefficients $h_{m, k} \ge 0$ (with $h_{m, m-1} > 1$) and all Gram entries $G_{a, b} > 0$ (by Lemma 3(1)),
   $$
   \|x_i - x_j\|^2 = \left\|\sum_{k=i}^{j-1} d_k\right\|^2 \ge \sum_{k=i}^{j-1} \|g_k\|^2 = j - i \ge 2 > 2(1 - G_{i, j}) = \|g_i - g_j\|^2,
   $$
   so $\Phi_{i, j} > 0$.
4. With $x_\star = x_N - g_N$, $g_\star = 0$, $f_\star = 0$, and $f_N = \frac{1}{2}$, $\|g_N\| = 1$: for $i = N$, $\Phi_{\star, N} = \Phi_{N, \star} = 0$ directly. For any $0 \le i \le N - 1$, expanding $4\Phi_{\star, i} = -4 f_i + \|(x_i - x_N) + g_N\|^2 + 2\langle g_i, (x_i - x_N) + g_N \rangle - 1$ and subtracting $Q(i, N) = 4(\frac{1}{2} - f_i) + \|x_i - x_N\|^2 + 2\langle g_i + g_N, x_i - x_N \rangle - (2 - 2 G_{i, N}) = 0$ yields
   $$
   4\Phi_{\star, i} - Q(i, N)
   = -2 + (2\langle x_i - x_N, g_N \rangle + 1) + (2 G_{i, N} - 2\langle g_N, x_i - x_N \rangle) + (1 - 2 G_{i, N}) = 0!
   $$
   Hence $\Phi_{\star, i} = 0$ for all $i$. Adding $\Phi_{i, \star} + \Phi_{\star, i} = \frac{1}{2}(\|x_i - x_\star\|^2 - \|g_i\|^2)$ gives $\Phi_{i, \star} = \frac{1}{2}(\|(x_i - x_N) + g_N\|^2 - 1) \ge \frac{1}{2}(\|g_i\|^2 + \|g_N\|^2 - 1) = \frac{1}{2} > 0$ for every $0 \le i \le N-1$. Finally, $f_i - f_\star - \frac{1}{2}\|g_i\|^2 = \sum_{k=i}^{N-1} \delta_k \ge 0$ by Lemma 3(1). $\square$

### Step 5.3: Proof of Exact Attainment and Sharp Minimal Dimension $d_{\min} = N + 1$

By Lemma 0 and Lemma 5, there exists $f \in \mathcal{F}_{-1,1}(\mathbb{R}^{N+1})$ with global minimizer $x_\star \in \mathbb{R}^{N+1}$ and $f_\star = 0$ whose iterates under `(SM(r))` satisfy $f(x_0) - f_\star = f_0$ and $\|\nabla f(x_i)\|^2 = 1$ for all $0 \le i \le N$. By Theorem 1, $f_0 \ge \Sigma_N(r)$, while by Lemma 5 every inequality weighted in the dual proof of Theorem 1 is an **exact equality** ($\Phi_{k,k+1} = 0$, $\Phi_{i,j} = 0$ for $j < i$, $f_N - f_\star - \frac{1}{2}\|g_N\|^2 = 0$, $\|g_i\|^2 = 1$); hence $f_0 = \Sigma_N(r)$ identically, proving $\mathcal{R}(\mathrm{SM}(r), N; \mathcal{F}) = \frac{1}{\Sigma_N(r)}$.

**Proof that $d_{\min} = N + 1$:** Suppose any $f \in \mathcal{F}_{-1,1}(\mathbb{R}^d)$ with $f(x_0) - f_\star = \Sigma_N(r)$ attains $\min_{0 \le i \le N} \|\nabla f(x_i)\|^2 = 1$ under `(SM(r))`. Since every dual weight in Theorem 1 is strictly positive ($\lambda_{k,k+1} > 1$, $\lambda_{i,j} > 0$ for $j < i$, $\tau_N = 1$, and $\tilde{c}_i > 0$ for all $0 \le i \le N$ by Lemma 2(2)), complementary slackness forces:
1. $\|g_i\|^2 = 1$ for all $0 \le i \le N$,
2. $f_N - f_\star = \frac{1}{2}$,
3. $\Phi_{k,k+1} = 0$ for all $0 \le k \le N-1$, and $\Phi_{j, i} = 0$ for all $0 \le i < j \le N$.

Let $\tilde{G}_{a,b} = \langle g_a, g_b \rangle$ and $\tilde{f}_k = f(x_k) - f_\star$. We prove by induction on $m = 1, \dots, N$ that $\tilde{G}_{i, m} = G_{i, m}$ for all $0 \le i < m$ and $\tilde{f}_{m-1} - \tilde{f}_m = \delta_{m-1}$ are **uniquely determined**:
- For $m = 1$: adding $\Phi_{0,1} = 0$ and $\Phi_{1,0} = 0$ gives $\|d_0\|^2 = \|g_0 - g_1\|^2$, i.e., $\frac{1}{(1-r)^2} = 2(1 - \tilde{G}_{0,1})$, uniquely fixing $\tilde{G}_{0,1} = \gamma_1$. Subtracting them uniquely fixes $\tilde{f}_0 - \tilde{f}_1 = \frac{1}{2}\langle g_0 + g_1, d_0 \rangle = \delta_0$.
- For $m \ge 2$, assume $\tilde{G}_{a, b} = G_{a, b}$ for all $a, b \le m - 1$ and $\tilde{f}_k - \tilde{f}_{k+1} = \delta_k$ for all $k \le m - 2$. Then $\|d_{m-1}\|^2$ depends solely on $\{\tilde{G}_{a,b}\}_{a,b \le m-1}$, so adding $\Phi_{m-1,m} = \Phi_{m,m-1} = 0$ gives $2(1 - \tilde{G}_{m-1,m}) = \|d_{m-1}\|^2$, uniquely fixing $\tilde{G}_{m-1,m} = \gamma_m$; subtracting them then uniquely fixes $\tilde{f}_{m-1} - \tilde{f}_m = \frac{1}{2}\langle g_{m-1} + g_m, d_{m-1}\rangle$ once $\{\tilde{G}_{s,m}\}_{s \le m-2}$ are fixed. Now for each $0 \le i \le m - 2$, subtracting $4\Phi_{m-1, i} = 0$ and $4\Phi_{m, m-1} = 0$ from $4\Phi_{m, i} = 0$ eliminates all function values completely and yields a linear equation in the $m - 1$ unknowns $v_s := \tilde{G}_{s, m}$ ($0 \le s \le m - 2$):
  $$
  2 v_i + 2 \sum_{s=0}^{m-2} (\bar{h}_{m-1, s} - \bar{h}_{i, s})\, v_s = \text{known}(i)
  \qquad (0 \le i \le m - 2),
  $$
  whose $(m-1) \times (m-1)$ coefficient matrix is $2(I + C)$ with $C_{i, s} := \bar{h}_{m-1, s} - \bar{h}_{i, s}$. To prove $I + C$ is invertible for every $m \ge 2$ and every $r \in (0, \frac{1}{4}]$, suppose $(I + C) z = 0$ for some $z \in \mathbb{R}^{m-1}$, and define $Z_k := \sum_{s=0}^{k} h_{k+1, s} z_s$ ($0 \le k \le m - 2$). By `(H1)`, $Z_0 = (1 + \eta_1) z_0$ and $Z_k = (1 + \zeta) z_k + \zeta(Z_{k-1} - z_{k-1})$ for $1 \le k \le m - 2$. Since $\bar{h}_{m-1, s} - \bar{h}_{i, s} = \sum_{k=i}^{m-2} h_{k+1, s}$, the system $(I + C)z = 0$ reads $z_i + \sum_{k=i}^{m-2} Z_k = 0$ for all $0 \le i \le m - 2$.
  - Subtracting equation $i + 1$ from equation $i$ gives $z_{i+1} = z_i + Z_i$ ($0 \le i \le m - 3$), while equation $m - 2$ gives $z_{m-2} + Z_{m-2} = 0$.
  - If $z_0 > 0$, then $Z_0 = \frac{1}{1-r} z_0 > z_0 > 0$, so $Z_0 - z_0 = \eta_1 z_0 > 0$ and $z_1 = z_0 + Z_0 > 0$. By induction on $k$, $z_k > 0$ and $Z_{k-1} - z_{k-1} > 0$ imply $Z_k = (1+\zeta)z_k + \zeta(Z_{k-1} - z_{k-1}) > z_k > 0$, hence $Z_k - z_k > 0$ and $z_{k+1} = z_k + Z_k > 0$. At $k = m - 2$, this forces $z_{m-2} + Z_{m-2} > 0$, contradicting $z_{m-2} + Z_{m-2} = 0$.
  - By linearity, $z_0 < 0$ gives $z_{m-2} + Z_{m-2} < 0$, also impossible. Hence $z_0 = 0$, which forces $Z_0 = 0, z_1 = 0, \dots, z_{m-2} = 0$.

Therefore $I + C$ is invertible for every $m \ge 2$ and every $r \in (0, \frac{1}{4}]$, so $\tilde{G} = G$ is **unique**. Since $G \succ 0$ has rank $N + 1$ by Lemma 3(2), the gradients $g_0, \dots, g_N \in \mathbb{R}^d$ are linearly independent, forcing $d \ge N + 1$. This completes the proof of Theorem 2. $\square$

---

## 6. Proof of Theorem 3 (Elementary 3×3 2-Step Block Refutation and Fekete Superadditivity)

### Step 6.1: Standalone 5-Inequality Zero-Residual 2-Step Block Proof

Consider the 2-step FSFOM block with simple rational step coefficients
$$
h_{1, 0} = \frac{23}{20}, \qquad h_{2, 0} = \frac{1}{50}, \qquad h_{2, 1} = \frac{23}{20},
\tag{BLK2}
$$
so that $x_1 = x_0 - \frac{23}{20 L} g_0$ and $x_2 = x_1 - \frac{1}{50 L} g_0 - \frac{23}{20 L} g_1$ (hence $\bar{h}_{1,0} = \frac{23}{20}$, $\bar{h}_{2,0} = \frac{117}{100}$, $\bar{h}_{2,1} = \frac{23}{20}$). Take the five explicit positive rational multipliers
$$
\lambda_{0,1} = \frac{1840849}{1720000}, \quad
\lambda_{1,0} = \frac{104849}{1720000}, \quad
\lambda_{1,2} = \frac{1857}{1720}, \quad
\lambda_{2,1} = \frac{121}{1720}, \quad
\lambda_{2,0} = \frac{2}{215},
$$
with $\lambda_{0,2} = 0$. Observe immediately that $\lambda_{0,1} - \lambda_{1,0} - \lambda_{2,0} = \frac{1840849 - 104849 - 16000}{1720000} = 1$ and $\lambda_{1,2} - \lambda_{2,1} - \lambda_{2,0} = \frac{1857 - 121 - 16}{1720} = 1$, so the function-value combination telescopes identically to $f(x_0) - f(x_2)$. Computing the $3 \times 3$ symmetric weighted-interpolation matrix $W := \sum_{(i,j)} \lambda_{i,j} P_{i,j}$ entry by entry in exact rational arithmetic (verified in `verify.py`) yields
$$
W_{0,1} = W_{0,2} = W_{1,2} = 0,
\qquad
c_0 = W_{0,0} = \frac{664235759}{1376000000},
\quad
c_1 = W_{1,1} = \frac{5279433}{6880000},
\quad
c_2 = W_{2,2} = \frac{997}{3440},
$$
so the residual matrix $M_{\mathrm{res}} := W - \operatorname{diag}(c_0, c_1, c_2)$ vanishes identically ($M_{\mathrm{res}} \equiv 0$). Hence for **every** $f \in \mathcal{F}_{-L,L}(\mathcal{H})$ (without even assuming boundedness below),
$$
f(x_0) - f(x_2) \ge \frac{1}{L}\left(\frac{664235759}{1376000000}\|g_0\|^2 + \frac{5279433}{6880000}\|g_1\|^2 + \frac{997}{3440}\|g_2\|^2\right).
\tag{DESC2}
$$
Its per-step weight average is
$$
\rho_2 := \frac{c_0 + c_1 + c_2}{2} = \frac{2118922359}{2752000000} \approx 0.7699572525,
$$
which satisfies the exact integer inequality
$$
27 \rho_2^2 - 16 = \frac{49399013693371787}{7573504000000000000} > 0
\quad \Longleftrightarrow \quad
\rho_2 > \frac{4}{3\sqrt{3}}.
$$
For any even $N = 2m$ ($m \ge 1$), concatenating $m$ independent copies of `(BLK2)` (resetting momentum at every even index $2k$) and adding $f(x_N) - f_\star \ge \frac{1}{2L}\|g_N\|^2$ yields
$$
f(x_0) - f_\star
\ge \frac{1}{L}\left(c_0 \|g_0\|^2 + \sum_{k=0}^{m-1} c_1 \|g_{2k+1}\|^2 + \sum_{k=1}^{m-1}(c_0 + c_2)\|g_{2k}\|^2 + \left(c_2 + \frac{1}{2}\right)\|g_{2m}\|^2\right)
\ge \frac{\rho_2 N + \frac{1}{2}}{L} \min_{i \in [0:N]} \|g_i\|^2,
$$
strictly beating (AKZ) for every even $N \ge 2$. For any odd $N = 2m + 1$ ($m \ge 1$), append one trailing rational gradient step $x_N = x_{N-1} - \frac{23}{20 L} g_{N-1}$ (which satisfies the 1-step descent $f(x_{N-1}) - f(x_N) \ge \frac{1}{L}(\frac{15433}{32000}\|g_{N-1}\|^2 + \frac{23}{80}\|g_N\|^2)$, weight sum $\rho_{\mathrm{tail}} = \frac{24633}{32000} = 0.76978125$). Then the total weight sum is
$$
2m\,\rho_2 + \rho_{\mathrm{tail}} + \frac{1}{2}
= \rho_2 N + \frac{1}{2} - (\rho_2 - \rho_{\mathrm{tail}}).
$$
Check $N = 3$ ($m = 1$): $2\rho_2 + \rho_{\mathrm{tail}} = \frac{3178141359}{1376000000} \approx 2.30969576 > 2.30940108 \approx 3\cdot\frac{4}{3\sqrt{3}}$, verified by the exact integer check $27(2\rho_2 + \rho_{\mathrm{tail}})^2 > 144$. Since $\rho_2 > \frac{4}{3\sqrt{3}}$, induction on $m \ge 1$ proves $2m\rho_2 + \rho_{\mathrm{tail}} > (2m+1)\frac{4}{3\sqrt{3}}$ for every odd $N \ge 3$ as well.

### Step 6.2: Fekete Superadditivity of Pure $B$-Step Block Descent

For any $B \ge 1$, define the pure $B$-step block descent supremum
$$
S^\star(B) := \sup_{M \in \mathcal{M}_B}\;\sup\left\{\sum_{i=0}^{B} c_i : c_i \ge 0,\; f(x_0) - f(x_B) \ge \frac{1}{L}\sum_{i=0}^{B} c_i \|\nabla f(x_i)\|^2 \;\; \forall\, f \in \mathcal{F}_{-L,L}(\mathcal{H})\right\}.
$$
If $M_1 \in \mathcal{M}_{B_1}$ certifies weights $(c_0, \dots, c_{B_1})$ and $M_2 \in \mathcal{M}_{B_2}$ certifies weights $(c'_0, \dots, c'_{B_2})$, running $M_1$ from $x_0$ to $x_{B_1}$ followed by $M_2$ (restarted from $x_{B_1}$) to $x_{B_1 + B_2}$ is an FSFOM in $\mathcal{M}_{B_1 + B_2}$ satisfying
$$
f(x_0) - f(x_{B_1 + B_2})
= \big(f(x_0) - f(x_{B_1})\big) + \big(f(x_{B_1}) - f(x_{B_1 + B_2})\big)
\ge \frac{1}{L}\left(\sum_{i=0}^{B_1 - 1} c_i \|g_i\|^2 + (c_{B_1} + c'_0)\|g_{B_1}\|^2 + \sum_{j=1}^{B_2} c'_j \|g_{B_1 + j}\|^2\right),
$$
whose nonnegative weights sum to $\sum c_i + \sum c'_j$. Taking suprema yields $S^\star(B_1 + B_2) \ge S^\star(B_1) + S^\star(B_2)$ for all $B_1, B_2 \ge 1$. Moreover, when the guarantee is uniform over dimensions, $\sup_{B \ge 1} S^\star(B)/B < \infty$ by the smooth nonconvex lower bound of Carmon, Duchi, Hinder, and Sidford (*Math. Program.* **184**, 2020, Theorem 1). By Fekete's superadditive lemma, $\rho^\star := \lim_{B \to \infty} S^\star(B)/B = \sup_{B \ge 1} S^\star(B)/B$ exists and satisfies
$$
\rho_{\mathrm{AKZ}} = \frac{4}{3\sqrt{3}} < \rho_2 \le \frac{S^\star(2)}{2} \le \rho^\star,
\qquad
\rho_{\mathrm{AKZ}} < \rho_2 < \rho_\infty\!\left(\tfrac{1}{7}\right) < \rho_\infty(r^*) \le \rho^\star,
$$
where $\rho_\infty(r^*) \le \rho^\star$ follows from Theorem 1 because $S^\star(B) \ge \Sigma_B(r^*) - \frac{1}{2} = B \rho_\infty(r^*) - O(1)$ for every $B \ge 2$. $\square$

---

## 7. Proof of Theorem 4 (1D-vs-2D Separation for Constant-Stepsize GD and Exact $N = 2$ Refutation of AKZ's Varying-Stepsize Tightness Conjecture)

### Part (a): Strict 1D-vs-2D Separation for Constant-Stepsize GD on $\mathcal{F}_{-L,L}(\mathbb{R})$

Let $d = 1$, $L = 1$, $h \in (1, \sqrt{3})$, and $f \in \mathcal{F}_{-1, 1}(\mathbb{R})$ with $f_\star := \inf_{x \in \mathbb{R}} f(x) > -\infty$. Let $x_{k+1} = x_k - h g_k$ ($g_k := f'(x_k)$) and let $\gamma := \min_{0 \le i \le N} |g_i|$. If $\gamma = 0$, the claimed bound holds trivially. Otherwise, normalize via $F(t) := f(\gamma t)/\gamma^2$ with rescaled iterates $t_k := x_k/\gamma$ (preserving $F \in \mathcal{F}_{-1,1}(\mathbb{R})$, $t_{k+1} = t_k - h F'(t_k)$, and $F'(t_k) = g_k/\gamma$), so we may assume without loss of generality that $|g_k| \ge 1$ for all $0 \le k \le N$.

Fix any step $k \in \{0, \dots, N-1\}$. By sign symmetry $x \mapsto -x$, assume without loss of generality that $u := g_k \ge 1$, and write $v := g_{k+1} \in (-\infty, -1] \cup [1, \infty)$. By $1$-smoothness, $|u - v| \le |x_k - x_{k+1}| = h u$, and by `(INT)` at $(k, k+1)$,
$$
f(x_k) - f(x_{k+1}) \ge \phi_h(u, v) := -\frac{h^2}{4} u^2 + \frac{h}{2}(u + v) u + \frac{1}{4}(u - v)^2.
$$
As a function of $v$, $\phi_h(u, v)$ is a strictly convex quadratic with $\frac{\partial \phi_h}{\partial v} = \frac{1}{2}(v - (1-h)u)$, minimized unconstrained at $v^* = (1-h)u < 0$ (since $h > 1$ and $u \ge 1$). We check both sign regimes of $v$:
- **Case 1 ($v \ge 1$, same sign):** Since $v^* < 0 < 1$, $\phi_h(u, v)$ is strictly increasing on $v \ge 1$, so $\phi_h(u, v) \ge \phi_h(u, 1) = \frac{1}{4}\big[(2 - (h-1)^2) u^2 + 2(h-1) u + 1\big]$. For $h \in (1, \sqrt{3})$, both $2 - (h-1)^2 > 0$ and $2(h-1) > 0$, so $\phi_h(u, 1)$ is strictly increasing on $u \ge 1$, giving
  $$
  \phi_h(u, v) \ge \phi_h(1, 1) = h - \frac{h^2}{4}.
  $$
- **Case 2 ($v \le -1$, opposite sign):** Smoothness $u - v \le h u$ requires $v \ge (1-h)u$. Together with $v \le -1$, this is feasible only if $(1-h)u \le -1$, i.e., $u \ge \frac{1}{h-1}$. Since the unconstrained minimizer $v^* = (1-h)u$ satisfies both constraints,
  $$
  \phi_h(u, v) \ge \phi_h(u, (1-h)u) = \left(h - \frac{h^2}{2}\right) u^2 \ge \frac{h - h^2/2}{(h - 1)^2},
  $$
  using $h - \frac{h^2}{2} > 0$ on $h \in (1, \sqrt{3}) \subset (1, 2)$.

Combining both cases, every step satisfies $f(x_k) - f(x_{k+1}) \ge \rho_{1\mathrm{D}}(h) := \min\!\left(h - \frac{h^2}{4},\; \frac{h - h^2/2}{(h-1)^2}\right)$. Summing over $k = 0, \dots, N-1$ and adding $f(x_N) - f_\star \ge \frac{1}{2} g_N^2 \ge \frac{1}{2}$ yields $f(x_0) - f_\star \ge \rho_{1\mathrm{D}}(h) N + \frac{1}{2}$, proving the claimed 1D bound.

Finally, verify strict separation $\rho_{1\mathrm{D}}(h) > h - \frac{h^3}{4}$ on $(1, \sqrt{3})$:
1. $(h - \frac{h^2}{4}) - (h - \frac{h^3}{4}) = \frac{h^2(h - 1)}{4} > 0$ for all $h > 1$.
2. Expanding and factoring the numerator directly:
   $$
   \begin{aligned}
   \frac{h - h^2/2}{(h-1)^2} - \left(h - \frac{h^3}{4}\right)
   &= \frac{h\big(4 - 2h - (4 - h^2)(h^2 - 2h + 1)\big)}{4(h-1)^2} \\
   &= \frac{h(h^4 - 2h^3 - 3h^2 + 6h)}{4(h-1)^2}
   = \frac{h^2(2 - h)(3 - h^2)}{4(h-1)^2} > 0
   \qquad \forall\, h \in (1, \sqrt{3}),
   \end{aligned}
   $$
   with exact equality at $h = \sqrt{3}$. At $h = \frac{2}{\sqrt{3}}$, $\frac{h - h^2/2}{(h-1)^2} = \frac{2(\sqrt{3}-1)}{7 - 4\sqrt{3}} = 2(\sqrt{3}-1)(7+4\sqrt{3}) = 2(5 + 3\sqrt{3}) \approx 20.392 > \frac{2}{\sqrt{3}} - \frac{1}{3} \approx 0.82137$, so $\rho_{1\mathrm{D}}(\frac{2}{\sqrt{3}}) = \frac{2}{\sqrt{3}} - \frac{1}{3} > \frac{4}{3\sqrt{3}}$. In contrast, in dimension $d = 2$, alternating $g_{2k} = (\sqrt{1-h^2/4}, \frac{h}{2})$ and $g_{2k+1} = (\sqrt{1-h^2/4}, -\frac{h}{2})$ attains $f(x_0) - f_\star = N(h - \frac{h^3}{4}) + \frac{1}{2}$ for all $N \ge 1$ and $h \in [1, \sqrt{3}]$ (cf. Rotaru, Glineur, and Patrinos 2026). $\square$

### Part (b): Exact $N = 2$ Refutation of AKZ's Varying-Stepsize Tightness Conjecture

Consider $N = 2$ steps of varying-stepsize gradient descent (zero momentum) with $(h_0, h_1) = (\frac{3}{2}, \frac{4}{5}) \in (0, \sqrt{3})^2$, i.e., $x_1 = x_0 - \frac{3}{2L} g_0$ and $x_2 = x_1 - \frac{4}{5L} g_1$. The bound `(AKZ-B1)` of Abbaszadehpeivasti, de Klerk, and Zamani (2022, Section 3, Theorem 2, eq. (14)) evaluates to
$$
\frac{4 L(f(x_0) - f_\star)}{(4\cdot\frac{3}{2} - \frac{27}{8}) + (4\cdot\frac{4}{5} - \frac{16}{25}) + 2}
= \frac{L(f(x_0) - f_\star)}{\frac{21}{32} + \frac{16}{25} + \frac{1}{2}}
= \frac{L(f(x_0) - f_\star)}{\frac{1037}{800} + \frac{1}{2}}
= \frac{800}{1437}\, L(f(x_0) - f_\star).
$$
Now choose the explicit positive rational multipliers
$$
\lambda_{0,1} = \frac{247}{200}, \qquad
\lambda_{1,0} = \frac{11}{50}, \qquad
\lambda_{1,2} = \frac{203}{200}, \qquad
\lambda_{2,1} = 0, \qquad
\lambda_{2,0} = \frac{3}{200}, \qquad
\lambda_{0,2} = 0,
$$
and positive rational weights
$$
c_0 = \frac{361}{1250}, \qquad
c_1 = \frac{8047}{10000}, \qquad
c_2 = \frac{1019}{5000},
$$
whose sum is $c_0 + c_1 + c_2 = \frac{12973}{10000} = \frac{1037}{800} + \frac{21}{20000} > \frac{1037}{800}$. Since $\lambda_{0,1} - \lambda_{1,0} - \lambda_{2,0} = 1$ and $\lambda_{1,2} - \lambda_{2,1} - \lambda_{2,0} = 1$, the function-value combination telescopes identically to $f(x_0) - f(x_2)$. The $3 \times 3$ residual matrix $M_{\mathrm{res}} := \sum_{(i,j)} \lambda_{i,j} P_{i,j} - \operatorname{diag}(c_0, c_1, c_2)$ admits the exact rational $LDL^\top$ factorization $M_{\mathrm{res}} = L_{\mathrm{fac}} D L_{\mathrm{fac}}^\top$ with strictly positive diagonal pivots
$$
D = \left(\frac{73}{40000},\; \frac{3411}{584000},\; \frac{6457}{34110000}\right) > 0
$$
(verified identically over $\mathbb{Q}$ in `verify.py`). Adding $f(x_2) - f_\star - \frac{1}{2L}\|g_2\|^2 \ge 0$ proves, for every lower-bounded $f \in \mathcal{F}_{-L,L}(\mathcal{H})$ and every $x_0 \in \mathcal{H}$,
$$
\min_{i \in [0:2]} \|\nabla f(x_i)\|^2
\le \frac{L(f(x_0) - f_\star)}{\frac{12973}{10000} + \frac{1}{2}}
= \frac{10000}{17973}\, L(f(x_0) - f_\star),
\qquad
\frac{10000}{17973} < \frac{800}{1437}
$$
(yielding a strict pointwise inequality $\min_{i \in [0:2]} \|\nabla f(x_i)\|^2 < \frac{800}{1437} L(f(x_0) - f_\star)$ whenever $f(x_0) > f_\star$), strictly refuting the conjecture in Abbaszadehpeivasti, de Klerk, and Zamani (2022, Section 3, Theorem 2, eq. (14), p. 1657 / `arXiv:2104.05468v3`) that `(AKZ-B1)` is exact for all varying step lengths in $(0, \sqrt{3}/L)^N$. $\square$

---

## 8. Scope Notes and Exact Verification Summary

- **Quantifiers and oracle class:** Theorems 1, 3, and 4(b) hold for **every** real Hilbert space $\mathcal{H}$, **every** $L > 0$, and **every** lower-bounded $f \in \mathcal{F}_{-L,L}(\mathcal{H})$ with $f_\star := \inf_{x \in \mathcal{H}} f(x) > -\infty$ (they do not even require attainment of a finite minimizer $x_\star$); Theorem 4(a) holds in one dimension ($\mathcal{H} = \mathbb{R}$). Theorem 2 establishes exactness $\mathcal{R}(\mathrm{SM}(r), N; \mathcal{F}(\mathcal{H})) = \frac{1}{\Sigma_N(r)}$ for the dimension-unrestricted worst case and for every fixed $\dim\mathcal{H} \ge N + 1$ inside Das Gupta, Van Parys, and Ryu's strict class $\mathcal{F}$ (with a finite global minimizer $x_\star = x_N - \frac{1}{L}\nabla f(x_N) \in \mathbb{R}^{N+1}$).
- **Optimality over all FSFOMs:** Theorem 1 proves $\limsup_{N\to\infty} N\cdot \mathcal{R}^\star(\mathcal{M}_N; \mathcal{F}) \le C_\infty(r^*) \approx 1.2984062 < \frac{3\sqrt{3}}{4} \approx 1.2990381$, unconditionally disproving the assertion in Das Gupta, Van Parys, and Ryu (§6.2, p. 611) that (AKZ) achieves the exact optimal leading-order constant. Determining the exact infimum $\lim_{N\to\infty} N\cdot \mathcal{R}^\star(\mathcal{M}_N; \mathcal{F})$ over *all* non-stationary FSFOMs remains open (published Table 13 at $N = 25$ shows a tiny additional gain of $\sim 6\times 10^{-7}$ over anytime $\mathrm{SM}(r^*)$, consistent with non-zero interior $\eta_i$ corrections).
- **Exact rational verification:** The standalone zero-float, `-O`-safe verifier `verify.py` (pure Python standard library over `fractions.Fraction`, zero `float`/`complex` literals or calls, zero `assert` statements) independently checks every algebraic identity, zero-residual dual matrix, exact primal Gram matrix and $LDL^\top$ factorization, integer inequalities, 1D/2D separation identities, AKZ varying-stepsize $3\times 3$ $LDL^\top$ certificate, and adversarial negative controls.
