# Optimal Complexity, Impossibility of Acceleration, and Exact Performance Estimation for Relatively Smooth and Relatively Strongly Convex Optimization

**Primary Source:** Haihao Lu, Robert M. Freund, and Yurii Nesterov, *"Relatively-Smooth Convex Optimization by First-Order Methods, and Applications,"* **SIAM Journal on Optimization (SIOPT)**, Vol. 28, No. 1, pp. 333–354 (2018), DOI `10.1137/16M1099546`, `arXiv:1610.05708v3` (Section 1.2; Section 3.1, Algorithm 1, Theorem 3.1, eq. (26); Section 3.2, Algorithm 2, Theorem 3.2, eq. (32); Section 3.4).

**Predecessor Credits:**
- Relative smoothness and relative strong convexity, along with the Primal Gradient Scheme (Algorithm 1, Theorem 3.1, eq. (26)) and Dual Averaging Scheme (Algorithm 2, Theorem 3.2, eq. (32)), were introduced by Lu, Freund, and Nesterov (2018). Relative smoothness for $\mu = 0$ (NoLips) and a geometry-dependent sufficient stepsize range below $(1 + \alpha(h))/L$ were co-introduced by Bauschke, Bolte, and Teboulle (*Math. Oper. Res.* 42(2):330–348, 2017).
- The Bregman First-Order Method (BFOM) linear-span oracle model (Definition 4), the $\mu = 0$ finite-point interpolation characterization (Corollary 1, eq. (21), §4.2), the $\mu = 0$ 1D coalescing-iterate limiting witness and numerical observation of unbounded PEP above $1/L$ (§4.5.1), and the $\mu = 0$ lower complexity bound $(1-\eta)\frac{L D_h(x_\star, x_0)}{2N+1}$ (Theorem 2) are due to Dragomir, Taylor, d'Aspremont, and Bolte (*Math. Program.* 194:41–83, 2022, `arXiv:1911.08510v3`; see also Dragomir's 2021 Ph.D. thesis, Theorem 3.12 and the convex oversized-step analysis).
- **Clear separation of novelty vs. prior consequences:** A *qualitative* positive-$\mu$ obstruction at $N = c\kappa$ (ruling out uniform $\sqrt{\kappa}$ dependence) already follows by taking Dragomir et al.'s $\mu = 0$ hard instance at relative smoothness $L - \mu$, centering its kernel, and adding $\mu D_h(\cdot, x_0)$ to the objective (giving gap $\ge [(1-\eta)(L-\mu)/(2N+1) - \mu] D$). Likewise, the finite-point $\mathcal{B}_{\mu, L}$-interpolation characterization (Theorem 4 below) is an **exact corollary** of Dragomir et al.'s Corollary 1, eq. (21) applied to $F := f - \mu h$ with parameter $L - \mu$. Our primary new contributions for the relatively strongly convex regime $0 < \mu < L$ ($\underline{\mathcal{B}}_{\mu, L}$) are: (i) the **explicit all-budget geometric BFOM lower bound** matching Lu–Freund–Nesterov Theorems 3.1–3.2 in exact functional form for every budget $(N_p, N_m)$ and arbitrary accuracy $\varepsilon \to 0^+$ (Theorem 1); (ii) the **positive-$\mu$ regular-class geometric sharpness** of Lu–Freund–Nesterov eqs. (26) and (32) (Theorems 2(a) & 3); and (iii) the **all-horizon positive-$\mu$ fixed-horizon unboundedness for $\gamma > 1/L$ in $d \ge 2$ together with the genuine $d = 1$ vs. $d = 2$ dimensional transition** (Theorem 2(b) & Remark 4.1).

---

## 1. Setup, Function Classes, and Oracle Model

Throughout, fix real parameters $0 < \mu < L < \infty$ and define the relative contraction ratio
$$\rho := 1 - \frac{\mu}{L} \in (0, 1), \qquad \text{so that } \frac{1}{\rho} = \frac{L}{L - \mu} = 1 + \frac{\mu}{L - \mu}.$$

### Definition 1.1 (Relatively Smooth and Relatively Strongly Convex Classes)
Let $d \ge 1$.
1. The **regular class** $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ consists of all pairs $(f, h)$ of functions $f, h : \mathbb{R}^d \to \mathbb{R}$ such that:
   - $f, h \in C^1(\mathbb{R}^d)$ are both globally Euclidean Lipschitz-gradient smooth and globally Euclidean strongly convex on $\mathbb{R}^d$ (in particular, $\mathrm{dom}\, h = \mathrm{dom}\, f = \mathbb{R}^d$, $\nabla h : \mathbb{R}^d \to \mathbb{R}^d$ is a global homeomorphism, $\nabla h^* = (\nabla h)^{-1}$ is single-valued on all of $\mathbb{R}^d$, and $f$ admits a unique global minimizer $x_\star \in \mathbb{R}^d$ with $\nabla f(x_\star) = 0$);
   - $f$ is **$L$-smooth relative to $h$**: $Lh - f$ is convex on $\mathbb{R}^d$, equivalently $D_f(y, x) \le L D_h(y, x)$ for all $x, y \in \mathbb{R}^d$;
   - $f$ is **$\mu$-strongly convex relative to $h$**: $f - \mu h$ is convex on $\mathbb{R}^d$, equivalently $D_f(y, x) \ge \mu D_h(y, x)$ for all $x, y \in \mathbb{R}^d$,

   where $D_h(y, x) := h(y) - h(x) - \langle \nabla h(x), y - x \rangle$ denotes the Bregman divergence of $h$.
2. The **differentiable class** $\mathcal{B}_{\mu, L}^{\mathrm{diff}}(\mathbb{R}^d)$ consists of all pairs $(f, h)$ of finite differentiable convex functions on $\mathbb{R}^d$ such that $h$ is strictly convex, $Lh - f$ is convex, and $f - \mu h$ is convex on $\mathbb{R}^d$. Clearly $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d) \subset \mathcal{B}_{\mu, L}^{\mathrm{diff}}(\mathbb{R}^d)$.
3. The **subdifferential closure** $\overline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ consists of all pairs $(f, h)$ of finite convex functions on $\mathbb{R}^d$ for which $g_1 := f - \mu h$ and $g_2 := Lh - f$ are convex on $\mathbb{R}^d$.

### Lemma 1.2 (Exact Affine Decomposition and Affine-Shift Invariance)
1. *(Convex Bijection)* For any finite functions $f, h : \mathbb{R}^d \to \mathbb{R}$ and $0 \le \mu < L$, setting $g_1 := f - \mu h$ and $g_2 := Lh - f$ gives a bijection with finite convex pairs $(g_1, g_2)$ via
   $$h = \frac{g_1 + g_2}{L - \mu}, \qquad f = \frac{L g_1 + \mu g_2}{L - \mu}.$$
   In particular, when $\mu > 0$, if $g_1, g_2 \in C^1(\mathbb{R}^d)$ are convex, $g_1$ has Lipschitz gradient, and $g_2$ is globally Euclidean strongly convex with Lipschitz gradient, then $(f, h) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ (for $\mu = 0$, $f = g_1$ need not be Euclidean strongly convex unless $g_1$ itself is).
2. *(Affine-Shift Invariance of the Kernel)* If $(f, h) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ and $\tilde{h}(x) := D_h(x, x_0) = h(x) - h(x_0) - \langle \nabla h(x_0), x - x_0 \rangle$, then $D_{\tilde{h}} \equiv D_h$, $\tilde{h}(x_0) = 0$, $\nabla \tilde{h}(x_0) = 0$ (so $x_0 = \arg\min_{\mathbb{R}^d} \tilde{h}$ is the exact $\tilde{h}$-center), and $(f, \tilde{h}) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ with the **same objective $f$**.

*Proof.* (1) $f - \mu h = g_1$ and $Lh - f = g_2$ follow identically by linear algebra; since $L, \mu, L - \mu > 0$, global Euclidean strong convexity and gradient Lipschitzness of $g_2$ (plus gradient Lipschitzness of $g_1$) transfer directly to both $h$ and $f$.
(2) Adding an affine function $\ell(x) = -h(x_0) - \langle \nabla h(x_0), x - x_0 \rangle$ to $h$ adds $-\mu \ell$ to $f - \mu h$ and $L \ell$ to $Lh - f$, preserving convexity, smoothness, strong convexity, and $D_{\tilde{h}} = D_h$. $\square$

### Definition 1.3 (Affine-Span BFOM Model — Reducing to Dragomir et al. 2022, Definition 4 at $x_0 = 0$)
Given $(f, h) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$, an initialization $x_0 \in \mathbb{R}^d$, and budgets $N_p, N_m \ge 0$, an **affine-span Bregman First-Order Method (BFOM)** $\mathcal{A}$ maintains primal and dual iterate sets $\mathcal{X}_t, \mathcal{Y}_t \subset \mathbb{R}^d$ initialized by
$$\mathcal{X}_0 = \{x_0\}, \qquad \mathcal{Y}_0 = \{\nabla f(x_0),\, \nabla h(x_0)\},$$
and at each step $t = 1, \dots, T = N_p + N_m$ performs one of two operations (making at most $N_p$ primal calls and at most $N_m$ mirror calls in total):
- **Primal oracle call:** choose $x_t \in x_0 + \mathrm{Span}\{x - x_0 : x \in \mathcal{X}_{t-1}\}$ and set $\mathcal{X}_t = \mathcal{X}_{t-1}$, $\mathcal{Y}_t = \mathcal{Y}_{t-1} \cup \{\nabla f(x_t), \nabla h(x_t)\}$;
- **Mirror oracle call:** choose $y_t \in \mathrm{Span}(\mathcal{Y}_{t-1})$ and set $\mathcal{Y}_t = \mathcal{Y}_{t-1}$, $\mathcal{X}_t = \mathcal{X}_{t-1} \cup \{\nabla h^*(y_t)\}$, where $\nabla h^*(y_t) = \arg\min_{u \in \mathbb{R}^d} \{h(u) - \langle y_t, u \rangle\}$.

Finally, $\mathcal{A}$ outputs $\bar{x} \in x_0 + \mathrm{Span}\{x - x_0 : x \in \mathcal{X}_T\}$. *(Scope note: At $x_0 = 0$, $x_0 + \mathrm{Span}\{x - x_0 : x \in \mathcal{X}_t\} = \mathrm{Span}(\mathcal{X}_t)$, coinciding verbatim with literal Definition 4 of Dragomir et al. 2022. At nonzero $x_0$, literal linear-span Definition 4 already spans $\mathbb{R}$ in dimension $1$ with zero calls, so the affine-span formulation is required for translation invariance at arbitrary $x_0 \ne 0$. Note also that scalar side information, such as function-value evaluations, does not affect the support bound as long as query and output iterates obey the span rules above.)*

---

## 2. Main Results Summary

1. **Theorem 1 (Explicit All-Budget Geometric BFOM Lower Bound on $\underline{\mathcal{B}}_{\mu, L}$):** For all $0 < \mu < L$, all integers $N_p, N_m \ge 0$ with $m := 2\min(N_m, N_p + 1)$ (in particular, $m = 2N$ when $N_p = N_m = N \ge 1$), every $x_0 \in \mathbb{R}^{m+1}$, and every $\eta \in (0, 1)$, there exists an explicit pair $(f, \tilde{h}) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^{m+1})$ with exact $\tilde{h}$-center $x_0 = \arg\min \tilde{h}$, $\tilde{h}(x_0) = 0$, such that **every** affine-span BFOM (Definition 1.3; literal Dragomir et al. Definition 4 when $x_0 = 0$) making at most $N_p$ primal and $N_m$ mirror oracle calls outputs $\bar{x}$ satisfying
   $$f(\bar{x}) - f(x_\star) \;\ge\; (1 - \eta)\,\frac{\mu \left(1 - \frac{\mu}{L}\right)^{m+1}}{1 - \left(1 - \frac{\mu}{L}\right)^{m+1}}\, D_{\tilde{h}}(x_\star, x_0) \;=\; (1 - \eta)\,\frac{\mu\, D_{\tilde{h}}(x_\star, x_0)}{\left(1 + \frac{\mu}{L - \mu}\right)^{m+1} - 1},$$
   and hence $D_{\tilde{h}}(\bar{x}, x_\star) \ge (1 - \eta)\frac{\mu}{L}\frac{\rho^{m+1}}{1 - \rho^{m+1}} D_{\tilde{h}}(x_\star, x_0)$.
   - **Complexity normalization ($\kappa := L/\mu > 1$):** For $N_p = N_m = N$ ($m + 1 = 2N + 1$), reaching $f(\bar{x}) - f(x_\star) \le \varepsilon\,\mu D_{\tilde{h}}(x_\star, x_0)$ requires $2N + 1 \ge \frac{\log(1 + (1-\eta)/\varepsilon)}{-\log(1 - 1/\kappa)}$, giving $\Omega\big(\kappa\log\frac{1}{\varepsilon}\big)$ oracle complexity in the ill-conditioned regime (and under the alternative normalization $f(\bar{x}) - f(x_\star) \le \varepsilon\, L D_{\tilde{h}}(x_\star, x_0)$, $2N + 1 \ge \frac{\log(1 + (1-\eta)/(\kappa\varepsilon))}{-\log(1 - 1/\kappa)}$). Thus **no BFOM in Definition 1.3 can achieve $\sqrt{L/\mu}$ acceleration** on $\underline{\mathcal{B}}_{\mu, L}$ without additional structural restrictions on $h$ (such as Triangle Scaling or bounded dual BLDF).
   - As $\mu \to 0^+$, $\frac{\mu}{(1 + \mu/(L-\mu))^{2N+1} - 1} \to \frac{L}{2N+1}$, recovering Dragomir et al. (2022) Theorem 2 with the exact constant.
2. **Theorem 2 (Exact Fixed-Horizon PEP Bounds, Oversized-Step Blowup, and 1D-vs-2D Transition of Primal Bregman Gradient — Lu–Freund–Nesterov Theorem 3.1, eq. (26)):** For Algorithm 1 with constant stepsize $\gamma > 0$, $0 < \mu < L$, and $N \ge 1$:
   - **(a) Exact Rates for $\gamma \in (0, 1/L]$:** Setting $q := 1 - \gamma\mu \in (0, 1)$, exact rational dual PEP identities over $\mathbb{Q}(\mu, L, \gamma)$ and matching 1D $C^1$ witnesses in $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ establish:
     $$\sup_{(f,h)\in\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)} \frac{f(x^N) - f(x_\star)}{D_h(x_\star, x^0)} = \frac{\mu q^N}{1 - q^N}, \qquad \sup_{(f,h)\in\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)} \frac{D_h(x_\star, x^N)}{D_h(x_\star, x^0)} = q^N, \qquad \sup_{(f,h)\in\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)} \frac{D_h(x^N, x_\star)}{D_h(x_\star, x^0)} = \frac{q^N}{1 - q^N}$$
     for every $d \ge 1$ (taking the supremum over pairs with $x^0 \neq x_\star$). At $\gamma = 1/L$, this proves the geometric middle term of Lu–Freund–Nesterov Theorem 3.1, eq. (26) is **exact with zero constant slack** for every $N \ge 1$ and $0 < \mu < L$.
   - **(b) Sharp Fixed-Horizon Boundedness Threshold at $\gamma = 1/L$:** For every $\gamma > 1/L$, every $0 < \mu < L$, and every $N \ge 1$, the fixed-horizon worst-case suboptimality over $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ is unbounded across problem instances:
     $$\sup_{(f,h)\in\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)} \frac{f(x^N) - f(x_\star)}{D_h(x_\star, x^0)} = +\infty \qquad \forall\, d \ge 2$$
     (and already for $d = 1$ whenever $\gamma \in (1/L, 1/\mu)$, or $N$ is odd, or $\gamma > 2/L$). Moreover, we exhibit a **genuine dimensional transition**: when $1 \le \gamma\mu < \gamma L < 2$ and $N \ge 2$ is even, the 1D supremum is strictly finite (specifically $\frac{L(\gamma L - 1)^N}{1 - (\gamma L - 1)^N}$, proved for $N = 2$ and noted for general even $N$ in Remark 4.1), whereas the 2D supremum is $+\infty$.
3. **Theorem 3 (Exact All-$N$ Tightness of Dual Averaging — Lu–Freund–Nesterov Theorem 3.2, eq. (32)):** For Algorithm 2 with $0 < \mu < L$, $N \ge 1$, and $x^0 = \arg\min h$ with $h(x^0) = 0$, an exact rational dual PEP identity and the **same** 1D $C^1$ witness in $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ as Theorem 2(a) establish (taking the supremum over pairs with $x_\star \ne x^0$, so $h(x_\star) > 0$)
   $$\sup_{\substack{(f,h)\in\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d) \\ x_\star \ne x^0}} \frac{\min_{1 \le i \le N} f(x^i) - f(x_\star)}{h(x_\star)} \;=\; \frac{\mu \left(1 - \frac{\mu}{L}\right)^N}{1 - \left(1 - \frac{\mu}{L}\right)^N} \;=\; \frac{\mu}{\left(1 + \frac{\mu}{L - \mu}\right)^N - 1} \qquad \forall\, d \ge 1,$$
   proving exactness of the geometric middle term of Lu–Freund–Nesterov Theorem 3.2, eq. (32).
4. **Theorem 4 (Finite-Point $\mathcal{B}_{\mu, L}$-Interpolation — Exact Corollary of Dragomir et al. 2022, Corollary 1, eq. (21)):** Applying Dragomir et al. (2022) Corollary 1, eq. (21) to $F := f - \mu h$ with relative smoothness $L - \mu$ characterizes nonempty finite-point interpolability in $\overline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ via $2|I|(|I|-1)$ linear inequalities (included in Section 6 for self-containedness; not claimed as an independent new theorem).

---

## 3. Proof of Theorem 1 (BFOM Lower Bound on $\underline{\mathcal{B}}_{\mu, L}$)

By translation $x \mapsto x - x_0$, assume without loss of generality that $x_0 = 0 \in \mathbb{R}^d$, where $d := m + 1 \ge 1$. Let $E_0 := \{0\}$ and for $1 \le p \le d$ let $E_p := \{x \in \mathbb{R}^d : x_i = 0 \text{ for all } i > p\}$. (When $m = 0$, i.e., $N_m = 0$ and $d = 1$, every BFOM makes zero mirror calls so $\bar{x} = 0 \in E_0$ is forced directly; the scalar construction $g_1(x) = \psi_\epsilon(1 + 2\epsilon - x_1)$, $g_2(x) = \phi_{\epsilon,\alpha}(x_1)$ below applies verbatim with $d = 1$ and $E_0 = \{0\}$ in Steps 1–4.)

### 3.1 Construction of the Hard Instance $(f_{\epsilon,\alpha}, \tilde{h}_{\epsilon,\alpha}) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$
Fix parameters $\epsilon > 0$, $\alpha > 0$, and set $\delta := 2\epsilon$. Define two scalar $C^1(\mathbb{R})$ convex functions:
$$\psi_\epsilon(t) := \begin{cases} 0, & t \le \delta, \\ \dfrac{(t - \delta)^2}{2\epsilon}, & \delta < t < \delta + \epsilon, \\ t - \delta - \dfrac{\epsilon}{2}, & t \ge \delta + \epsilon, \end{cases}
\qquad
\phi_{\epsilon,\alpha}(t) := \frac{\alpha}{2} t^2 + \begin{cases} \dfrac{t^2}{2\epsilon}, & |t| \le \epsilon, \\ |t| - \dfrac{\epsilon}{2}, & |t| > \epsilon. \end{cases}$$
Observe the immediate global properties of $\psi_\epsilon$ and $\phi_{\epsilon,\alpha}$:
1. $\psi_\epsilon \in C^1(\mathbb{R})$ is convex, $\frac{1}{\epsilon}$-smooth, with $\psi_\epsilon'(t) \in [0, 1]$ for all $t \in \mathbb{R}$, $\psi_\epsilon'(t) = 0$ iff $t \le \delta$, and
   $$\psi_\epsilon(t) \;\ge\; t - \delta - \frac{\epsilon}{2} = t - \frac{5}{2}\epsilon \qquad \forall\, t \in \mathbb{R}.$$
2. $\phi_{\epsilon,\alpha} \in C^1(\mathbb{R})$ is $\alpha$-strongly convex and $(\alpha + \frac{1}{\epsilon})$-smooth, with $\phi_{\epsilon,\alpha}(0) = \phi_{\epsilon,\alpha}'(0) = 0$,
   $$\phi_{\epsilon,\alpha}(t) \;\ge\; |t| - \frac{\epsilon}{2} \;\ge\; t - \frac{\epsilon}{2} \qquad \forall\, t \in \mathbb{R},$$
   and $|\phi_{\epsilon,\alpha}'(\pm \epsilon)| = 1 + \alpha\epsilon > 1$, so by strict monotonicity of $\phi_{\epsilon,\alpha}'$,
   $$|\phi_{\epsilon,\alpha}'(t)| \le 1 \;\Longrightarrow\; |t| < \epsilon.$$

Now define the chain coordinates $s_1(x) := 1 + \delta - x_1$ and $s_i(x) := \rho x_{i-1} - x_i$ for $i = 2, \dots, d$, and set
$$g_1(x) := \sum_{i=1}^d \psi_\epsilon(s_i(x)), \qquad g_2(x) := \sum_{i=1}^d \phi_{\epsilon,\alpha}(x_i),$$
$$h(x) := \frac{g_1(x) + g_2(x)}{L - \mu}, \qquad \tilde{h}(x) := D_h(x, 0) = h(x) - h(0) - \langle \nabla h(0), x \rangle, \qquad f(x) := \frac{L g_1(x) + \mu g_2(x)}{L - \mu}.$$
By Lemma 1.2, $(f, \tilde{h}) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$, with $\tilde{h}(0) = 0$, $\nabla \tilde{h}(0) = 0$, and $D_{\tilde{h}} = D_h$.

### 3.2 Exact Primal and Mirror Zero-Preserving Properties
Assume $\epsilon \le 1$, so $1 + \delta = 1 + 2\epsilon \ge 3\epsilon = \delta + \epsilon$ and thus $\psi_\epsilon'(1 + \delta) = 1$, $\psi_\epsilon(1 + \delta) = 1 - \frac{\epsilon}{2}$.
Evaluating at $x = 0$: $s_1(0) = 1 + \delta$, $s_i(0) = 0 < \delta$ for $i \ge 2$, and $\phi_{\epsilon,\alpha}'(0) = 0$. Therefore:
$$\nabla g_1(0) = -e_1, \qquad \nabla g_2(0) = 0, \qquad \nabla h(0) = -\frac{1}{L - \mu} e_1, \qquad \nabla f(0) = -\frac{L}{L - \mu} e_1 \in E_1, \qquad \nabla \tilde{h}(0) = 0.$$

**Lemma 3.1 (Primal Zero-Preserving).** *For every $p \in \{0, \dots, d-1\}$ and every $x \in E_p$, both $\nabla f(x)$ and $\nabla \tilde{h}(x)$ lie in $E_{p+1}$.*

*Proof.* For $x \in E_p$, $x_j = 0$ for all $j \ge p + 1$. Hence for every $i \ge p + 2$, $s_i(x) = \rho x_{i-1} - x_i = 0 < \delta$, so $\psi_\epsilon'(s_i(x)) = 0$. Also $\phi_{\epsilon,\alpha}'(x_i) = \phi_{\epsilon,\alpha}'(0) = 0$ for all $i \ge p + 1$. For any $i \ge p + 2$:
$$(\nabla g_1(x))_i = -\psi_\epsilon'(s_i(x)) + \mathbf{1}_{i < d}\, \rho\, \psi_\epsilon'(s_{i+1}(x)) = 0, \qquad (\nabla g_2(x))_i = \phi_{\epsilon,\alpha}'(x_i) = 0.$$
Since $\nabla h(0) \in E_1 \subseteq E_{p+1}$, both $\nabla f(x)$ and $\nabla \tilde{h}(x) = \nabla h(x) - \nabla h(0)$ have zero $i$-th coordinate for all $i \ge p + 2$, i.e., lie in $E_{p+1}$. $\square$

**Lemma 3.2 (Mirror Zero-Preserving).** *$\nabla \tilde{h}^*(0) = 0 \in E_0$, and for every $p \in \{1, \dots, d-1\}$ and every $y \in E_p$, $\nabla \tilde{h}^*(y) \in E_{p+1}$.*

*Proof.* If $y = 0$, strict convexity of $\tilde{h}$ and $\nabla \tilde{h}(0) = 0$ give $\nabla \tilde{h}^*(0) = 0$. Now suppose $p \ge 1$ and $y \in E_p$, and let $u := \nabla \tilde{h}^*(y)$. Then $\nabla h(u) = \nabla \tilde{h}(u) + \nabla h(0) = y - \frac{1}{L-\mu} e_1 \in E_p$, so for every $i \in \{p+1, \dots, d\}$ (note $i \ge 2$ since $p \ge 1$):
$$0 = (L - \mu)(\nabla h(u))_i = -\psi_\epsilon'(s_i(u)) + \mathbf{1}_{i < d}\,\rho\,\psi_\epsilon'(s_{i+1}(u)) + \phi_{\epsilon,\alpha}'(u_i).$$
Because $\psi_\epsilon' \in [0, 1]$ and $\rho \in (0, 1)$, rearranging gives
$$\phi_{\epsilon,\alpha}'(u_i) = \psi_\epsilon'(s_i(u)) - \mathbf{1}_{i < d}\,\rho\,\psi_\epsilon'(s_{i+1}(u)) \in [-\rho, 1] \subset [-1, 1] \qquad \forall\, i \in \{p+1, \dots, d\}.$$
Hence $|u_i| < \epsilon$ for every $i \in \{p+1, \dots, d\}$. Consequently, for every $i \in \{p+2, \dots, d\}$ (where both $i - 1 \ge p + 1$ and $i \ge p + 1$),
$$s_i(u) = \rho u_{i-1} - u_i < \rho\epsilon + \epsilon = (1 + \rho)\epsilon < 2\epsilon = \delta,$$
so $\psi_\epsilon'(s_i(u)) = 0$ for all $i \in \{p+2, \dots, d\}$. Substituting back into the optimality equation for each $i \in \{p+2, \dots, d\}$ yields $\phi_{\epsilon,\alpha}'(u_i) = 0$, hence $u_i = 0$ for all $i \ge p + 2$. Thus $u = \nabla \tilde{h}^*(y) \in E_{p+1}$. $\square$

**Lemma 3.3 (Exact Oracle Support Bound).** *For any BFOM $\mathcal{A}$ initialized at $x_0 = 0$ making $r_t$ primal oracle calls and $m_t$ mirror oracle calls in its first $t$ steps,*
$$\mathcal{X}_t \subseteq E_{\min(d,\; 2\min(m_t,\, r_t + 1))}, \qquad \mathcal{Y}_t \subseteq E_{\min(d,\; 2\min(r_t,\, m_t) + 1)}.$$
*In particular, after at most $N_p$ primal and $N_m$ mirror calls on $\mathbb{R}^{m+1}$ with $m = 2\min(N_m, N_p + 1)$, the output satisfies $\bar{x} \in E_m = \{x \in \mathbb{R}^{m+1} : x_{m+1} = 0\}$.*

*Proof.* Induction on $t \ge 0$. Base $t = 0$: $r_0 = m_0 = 0$, $\mathcal{X}_0 = \{0\} = E_0$, $\mathcal{Y}_0 = \{\nabla f(0), 0\} \subseteq E_1$.
Assume the claim holds at $t - 1$ with $(r, m) = (r_{t-1}, m_{t-1})$, $p := 2\min(m, r+1)$, $q := 2\min(r, m)+1$.
- If step $t$ is a **primal call** ($r_t = r + 1, m_t = m$): $\mathcal{X}_t = \mathcal{X}_{t-1} \subseteq E_p \subseteq E_{2\min(m_t, r_t+1)}$. By Lemma 3.1, $\nabla f(x_t), \nabla \tilde{h}(x_t) \in E_{p+1}$, and $\max(q, p+1) = \max(2\min(r, m)+1,\; 2\min(m, r+1)+1) = 2\min(r+1, m)+1 = 2\min(r_t, m_t)+1$.
- If step $t$ is a **mirror call** ($r_t = r, m_t = m + 1$): $\mathcal{Y}_t = \mathcal{Y}_{t-1} \subseteq E_q \subseteq E_{2\min(r_t, m_t)+1}$. Since $q \ge 1$, Lemma 3.2 gives $\nabla \tilde{h}^*(y_t) \in E_{q+1}$, and $\max(p, q+1) = \max(2\min(m, r+1),\; 2\min(r, m)+2) = 2\min(m+1, r+1) = 2\min(m_t, r_t+1)$. $\square$

### 3.3 Exact Non-Asymptotic Suboptimality Lower Bound and Interior Minimizer Analysis

**Step 1: Lower bound on $\inf_{x \in E_{d-1}} f(x)$.**
Let $x \in E_{d-1}$ be arbitrary (so $x_d = 0$ and $\phi_{\epsilon,\alpha}(x_d) = 0$). Using $\psi_\epsilon(s_i) \ge s_i - \frac{5}{2}\epsilon$ for $i = 1, \dots, d$ and $\phi_{\epsilon,\alpha}(x_i) \ge x_i - \frac{\epsilon}{2}$ for $i = 1, \dots, d-1$:
$$(L - \mu) f(x) = L \sum_{i=1}^d \psi_\epsilon(s_i(x)) + \mu \sum_{i=1}^{d-1} \phi_{\epsilon,\alpha}(x_i) \;\ge\; L \sum_{i=1}^d s_i(x) + \mu \sum_{i=1}^{d-1} x_i - \frac{5}{2} L d \epsilon - \frac{\mu(d-1)}{2}\epsilon.$$
Expand the linear combination using $x_d = 0$ and the **exact telescoping identity** $-L + L\rho + \mu = 0$:
$$L \sum_{i=1}^d s_i(x) + \mu \sum_{i=1}^{d-1} x_i = L(1 + 2\epsilon - x_1) + L\sum_{i=2}^{d-1}(\rho x_{i-1} - x_i) + L\rho x_{d-1} + \mu \sum_{i=1}^{d-1} x_i = L(1 + 2\epsilon) + \sum_{i=1}^{d-1}(-L + L\rho + \mu) x_i = L + 2L\epsilon.$$
Hence, for **every** $x \in E_{d-1}$:
$$(L - \mu) f(x) \;\ge\; L - \epsilon\left(\frac{5}{2} L d - 2L + \frac{\mu(d-1)}{2}\right). \tag{1}$$

**Step 2: Exact interior global minimizer $x_\star$ via $\ell_\infty$-contraction.**
Impose the explicit parameter thresholds
$$0 < \epsilon \le \frac{(1 - \rho)\rho^{d-1}}{4}, \qquad 0 < \alpha \le \min\!\left(\frac{\rho^d}{2(1 - \rho^d)},\; 1\right). \tag{2}$$
(Note $\epsilon < \frac{1}{4} < 1$.) Look for a stationary point $\nabla f(x_\star) = 0$ with $x_{\star, i} > \epsilon$ and $s_i(x_\star) = \delta + \epsilon p_i \in (\delta, \delta + \epsilon)$, i.e., $p_i = \psi_\epsilon'(s_i(x_\star)) \in (0, 1)$, for all $i = 1, \dots, d$. In that region $\phi_{\epsilon,\alpha}'(x_i) = 1 + \alpha x_i$, so the system $s_i(x) = \delta + \epsilon p_i$ and $\nabla f(x) = 0$ is the $2d \times 2d$ affine system:
$$x_1 = 1 - \epsilon p_1, \quad x_i = \rho x_{i-1} - 2\epsilon - \epsilon p_i \;\;(2 \le i \le d), \qquad p_i - \rho p_{i+1} = (1 - \rho)(1 + \alpha x_i) \;\;(1 \le i \le d,\; p_{d+1} := 0). \tag{3}$$
Solving the first recurrence explicitly in terms of $p \in [0, 1]^d$ gives
$$x_i(p) = \rho^{i-1} - 2\epsilon \sum_{j=2}^i \rho^{i-j} - \epsilon \sum_{j=1}^i \rho^{i-j} p_j.$$
For every $p \in [0, 1]^d$ and every $i \in \{1, \dots, d\}$:
$$x_i(p) \le \rho^{i-1} \le 1, \qquad x_i(p) \ge \rho^{i-1} - 3\epsilon \frac{1 - \rho^i}{1 - \rho} > \rho^{d-1} - \frac{3\epsilon}{1 - \rho} \ge \rho^{d-1} - \frac{3}{4}\rho^{d-1} = \frac{\rho^{d-1}}{4} > \epsilon$$
(using $(1-\rho)\rho^{d-1}/4 < \rho^{d-1}/4$). Substituting $x(p)$ into the backward recurrence for $p$ defines the affine map $\Phi : [0, 1]^d \to \mathbb{R}^d$:
$$\Phi(p)_i := (1 - \rho^{d-i+1}) + \alpha(1 - \rho)\sum_{j=i}^d \rho^{j-i} x_j(p).$$
For every $p \in [0, 1]^d$ and every $i \in \{1, \dots, d\}$, since $0 < x_j(p) \le 1$ and $\alpha \le \frac{\rho^d}{2(1-\rho^d)}$:
$$0 < 1 - \rho \le 1 - \rho^{d-i+1} < \Phi(p)_i \le (1 + \alpha)(1 - \rho^{d-i+1}) \le (1 + \alpha)(1 - \rho^d) \le 1 - \frac{\rho^d}{2} < 1.$$
Moreover, for any $p, p' \in [0, 1]^d$, $|x_j(p) - x_j(p')| \le \frac{\epsilon}{1 - \rho}\|p - p'\|_\infty$, so
$$\|\Phi(p) - \Phi(p')\|_\infty \le \frac{\alpha\epsilon}{1 - \rho}\|p - p'\|_\infty \le \frac{\rho^{d-1}}{4}\|p - p'\|_\infty \le \frac{1}{4}\|p - p'\|_\infty.$$
By the Banach contraction principle, $\Phi$ has a unique fixed point $p^\star \in (0, 1)^d$. Setting $x_\star := x(p^\star)$ gives $\epsilon < x_{\star, i} < \rho^{i-1}$ and $s_i(x_\star) \in (\delta, \delta + \epsilon)$ for all $i = 1, \dots, d$, hence $\nabla f(x_\star) = 0$. By strict convexity of $f$, $x_\star$ is the unique global minimizer of $f$ on $\mathbb{R}^d$.

**Step 3: Upper bounds on $f(x_\star)$ and $D_{\tilde{h}}(x_\star, 0)$.**
Evaluating $f$ at the comparison point $\hat{x}_\star := (1, \rho, \dots, \rho^{d-1})$ (where $s_1(\hat{x}_\star) = \delta$, $s_i(\hat{x}_\star) = 0$ for $i \ge 2$, so $g_1(\hat{x}_\star) = 0$, and $\hat{x}_{\star, i} \ge \rho^{d-1} > \epsilon$):
$$(L - \mu) f(x_\star) \;\le\; (L - \mu) f(\hat{x}_\star) = \mu \sum_{i=1}^d \left(\rho^{i-1} - \frac{\epsilon}{2} + \frac{\alpha}{2}\rho^{2(i-1)}\right) = L(1 - \rho^d) - \frac{\mu d \epsilon}{2} + \frac{\mu\alpha}{2}\,\frac{1 - \rho^{2d}}{1 - \rho^2}. \tag{4}$$
For $D_{\tilde{h}}(x_\star, 0) = D_h(x_\star, 0) = h(x_\star) - h(0) - \langle \nabla h(0), x_\star \rangle$, note that $s_i(x_\star) \in (\delta, \delta + \epsilon) \implies \psi_\epsilon(s_i(x_\star)) < \frac{\epsilon}{2}$, $x_{\star, i} \in (\epsilon, \rho^{i-1}) \implies \phi_{\epsilon,\alpha}(x_{\star, i}) < \rho^{i-1} - \frac{\epsilon}{2} + \frac{\alpha}{2}\rho^{2(i-1)}$, $g_1(0) = 1 - \frac{\epsilon}{2}$, $g_2(0) = 0$, and $-(L-\mu)\langle \nabla h(0), x_\star \rangle = x_{\star, 1} < 1$. Summing (the $+d\epsilon/2$ and $-d\epsilon/2$ terms cancel identically!):
$$(L - \mu) D_{\tilde{h}}(x_\star, 0) \;<\; \frac{d\epsilon}{2} + \left(\frac{L}{\mu}(1 - \rho^d) - \frac{d\epsilon}{2} + \frac{\alpha}{2}\,\frac{1 - \rho^{2d}}{1 - \rho^2}\right) - \left(1 - \frac{\epsilon}{2}\right) + 1 = \frac{L}{\mu}(1 - \rho^d) + \frac{\epsilon}{2} + \frac{\alpha}{2}\,\frac{1 - \rho^{2d}}{1 - \rho^2}. \tag{5}$$

**Step 4: Combining (1), (4), and (5).**
Subtracting (4) from (1) gives, for every $\bar{x} \in E_{d-1}$:
$$(L - \mu)\big(f(\bar{x}) - f(x_\star)\big) \;\ge\; L\rho^d - \epsilon\left(\frac{5}{2} L d - 2L - \frac{\mu}{2}\right) - \frac{\mu\alpha}{2}\,\frac{1 - \rho^{2d}}{1 - \rho^2}. \tag{6}$$
Dividing (6) by (5) yields the exact non-asymptotic bound
$$\frac{f(\bar{x}) - f(x_\star)}{D_{\tilde{h}}(x_\star, 0)} \;\ge\; \frac{L\rho^d - \epsilon\left(\frac{5}{2} L d - 2L - \frac{\mu}{2}\right) - \frac{\mu\alpha}{2}\,\frac{1 - \rho^{2d}}{1 - \rho^2}}{\frac{L}{\mu}(1 - \rho^d) + \frac{\epsilon}{2} + \frac{\alpha}{2}\,\frac{1 - \rho^{2d}}{1 - \rho^2}} \;\xrightarrow{\epsilon,\alpha \to 0^+}\; \frac{\mu \rho^d}{1 - \rho^d} = \frac{\mu}{\left(1 + \frac{\mu}{L - \mu}\right)^d - 1}.$$
For any given $\eta \in (0, 1)$, choosing $(\epsilon, \alpha)$ satisfying (2) and sufficiently small makes the right-hand side at least $(1 - \eta)\frac{\mu \rho^d}{1 - \rho^d}$. Finally, since $\nabla f(x_\star) = 0$ and $f$ is $L$-smooth relative to $\tilde{h}$, $D_{\tilde{h}}(\bar{x}, x_\star) \ge \frac{1}{L} D_f(\bar{x}, x_\star) = \frac{1}{L}(f(\bar{x}) - f(x_\star))$. $\square$

---

## 4. Proof of Theorem 2 (Exact Fixed-Horizon PEP Bounds, Oversized-Step Blowup, and 1D-vs-2D Transition of Primal Bregman Gradient)

Consider the Primal Bregman Gradient Scheme (Algorithm 1 of Lu–Freund–Nesterov 2018) with constant stepsize $\gamma > 0$:
$$x^{k+1} = \arg\min_{x \in \mathbb{R}^d} \left\{f(x^k) + \langle \nabla f(x^k), x - x^k \rangle + \frac{1}{\gamma} D_h(x, x^k)\right\} \iff \nabla f(x^k) = \frac{1}{\gamma}\big(\nabla h(x^k) - \nabla h(x^{k+1})\big). \tag{7}$$

### 4.1 Exact Rational Dual PEP Certificates for $\gamma \in (0, 1/L]$
Fix $0 < \mu < L$, $\gamma \in (0, 1/L]$, $N \ge 1$, and set $q := 1 - \gamma\mu \in (0, 1)$ and $W_k := \gamma\sum_{m=0}^{k-1} q^{-m-1} = \frac{q^{-k} - 1}{\mu}$ ($W_0 := 0$, $W_N = \frac{1 - q^N}{\mu q^N}$). For $k = 0, \dots, N-1$, define the nonnegative interpolation residuals
$$R_k^{\mathrm{sm}} := L D_h(x^{k+1}, x^k) - D_f(x^{k+1}, x^k) \ge 0, \qquad R_k^{\mathrm{sc}} := D_f(x_\star, x^k) - \mu D_h(x_\star, x^k) \ge 0.$$
By the three-point Bregman identity $\langle \nabla h(x^k) - \nabla h(x^{k+1}), x^{k+1} - x_\star \rangle = D_h(x_\star, x^k) - D_h(x_\star, x^{k+1}) - D_h(x^{k+1}, x^k)$ and (7), every step $k \in \{0, \dots, N-1\}$ satisfies the two **exact algebraic identities**:
$$\gamma\big(f(x^{k+1}) - f(x_\star)\big) + D_h(x_\star, x^{k+1}) - q D_h(x_\star, x^k) = -\gamma\left[R_k^{\mathrm{sm}} + R_k^{\mathrm{sc}} + \left(\frac{1}{\gamma} - L\right) D_h(x^{k+1}, x^k)\right], \tag{8}$$
$$f(x^k) - f(x^{k+1}) = R_k^{\mathrm{sm}} + \left(\frac{1}{\gamma} - L\right) D_h(x^{k+1}, x^k) + \frac{1}{\gamma} D_h(x^k, x^{k+1}). \tag{9}$$
- **Objective Gap Identity:** Multiply (8) by $q^{-k-1}$, sum over $k = 0, \dots, N-1$, and eliminate $\sum_{k=0}^{N-1} \gamma q^{-k-1} f(x^{k+1}) = W_N f(x^N) + \sum_{k=1}^{N-1} W_k (f(x^k) - f(x^{k+1}))$ via (9). Using $W_k + \gamma q^{-k-1} = W_{k+1}$ gives the exact polynomial identity
  $$D_h(x_\star, x^0) - W_N\big(f(x^N) - f(x_\star)\big) = q^{-N} D_h(x_\star, x^N) + \sum_{k=0}^{N-1} \gamma q^{-k-1} R_k^{\mathrm{sc}} + \sum_{k=0}^{N-1} W_{k+1}\!\left[R_k^{\mathrm{sm}} + \left(\frac{1}{\gamma} - L\right) D_h(x^{k+1}, x^k)\right] + \sum_{k=1}^{N-1} \frac{W_k}{\gamma} D_h(x^k, x^{k+1}) \ge 0.$$
  Dividing by $W_N = \frac{1 - q^N}{\mu q^N}$ yields $f(x^N) - f(x_\star) \le \frac{\mu q^N}{1 - q^N} D_h(x_\star, x^0)$, and combining with $f(x^N) - f(x_\star) = D_f(x^N, x_\star) \ge \mu D_h(x^N, x_\star)$ yields $D_h(x^N, x_\star) \le \frac{q^N}{1 - q^N} D_h(x_\star, x^0)$.
- **Backward Bregman Distance Contraction Identity:** Multiply (8) by $q^{N-1-k}$ and sum over $k = 0, \dots, N-1$:
  $$q^N D_h(x_\star, x^0) - D_h(x_\star, x^N) = \sum_{k=0}^{N-1} \gamma q^{N-1-k}\!\left[\big(f(x^{k+1}) - f(x_\star)\big) + R_k^{\mathrm{sm}} + R_k^{\mathrm{sc}} + \left(\frac{1}{\gamma} - L\right) D_h(x^{k+1}, x^k)\right] \ge 0,$$
  proving $D_h(x_\star, x^N) \le q^N D_h(x_\star, x^0)$.

### 4.2 Exact 1D $C^1$ Lower-Bound Witnesses in $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ for $\gamma \in (0, 1/L]$

**Witness 1 (Simultaneous Primal Gradient & Dual Averaging Objective-Gap Witness).**
Fix $0 < \mu < L$, $\gamma \in (0, 1/L]$, $N \ge 1$, $q := 1 - \gamma\mu$, and $S_N := \frac{1 - q^N}{\mu} > 0$. For small parameters $\epsilon_1, \epsilon_2 \in (0, \frac{1}{4})$ and $\alpha \in (0, \frac{(L-\mu) q^N}{2\mu})$, define two $C^1(\mathbb{R})$ convex functions $g_1, g_2$ with $g_1(0) = g_2(0) = 0$ via their continuous piecewise-linear derivatives:
$$g_1'(x) := \begin{cases} -1, & x \le 1 - \epsilon_2, \\ -1 + \dfrac{x - (1 - \epsilon_2)}{\epsilon_2}, & 1 - \epsilon_2 < x < 1, \\ 0, & x \ge 1, \end{cases}
\qquad
g_2'(x) := \begin{cases} 1 + \alpha x, & x \le 0, \\ 1 + \dfrac{(L - \mu) S_N}{\epsilon_1} x, & 0 < x < \epsilon_1, \\ 1 + (L - \mu) S_N + \alpha(x - \epsilon_1), & x \ge \epsilon_1. \end{cases}$$
Clearly $g_1'$ is nondecreasing and $\frac{1}{\epsilon_2}$-Lipschitz, while $g_2'$ is strictly increasing with slope in $[\min(\alpha, \frac{(L-\mu)S_N}{\epsilon_1}), \max(\alpha, \frac{(L-\mu)S_N}{\epsilon_1})]$, so by Lemma 1.2 the pair $h := \frac{g_1 + g_2}{L - \mu}$ and $f := \frac{L g_1 + \mu g_2}{L - \mu}$ belongs to $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$. Moreover:
- **Exact $h$-center at $x^0 = 0$:** $h(0) = 0$ and $h'(0) = \frac{-1 + 1}{L - \mu} = 0$, so $D_h(x_\star, x^0) = h(x_\star)$.
- **Exact Primal Gradient Trajectory on $[0, \epsilon_1]$:** On $[0, \epsilon_1]$ we have $g_1'(x) = -1$, $h'(x) = \frac{S_N}{\epsilon_1} x$, and $f'(x) = \mu h'(x) - 1$. Hence the Primal Gradient update (7) reads $h'(x^{k+1}) = (1 - \gamma\mu) h'(x^k) + \gamma = q h'(x^k) + \gamma$. By induction from $h'(x^0) = 0$,
  $$h'(x^k) = \frac{1 - q^k}{\mu} \in [0, S_N], \qquad x^k = \frac{1 - q^k}{1 - q^N} \epsilon_1 \in [0, \epsilon_1] \qquad (k = 0, 1, \dots, N),$$
  with $x^N = \epsilon_1$.
- **Exact Unique Minimizer $x_\star \in (1 - \epsilon_2, 1)$:** Since $f'(1 - \epsilon_2) = -q^N + \frac{\mu\alpha}{L-\mu}(1 - \epsilon_2 - \epsilon_1) < 0$ and $f'(1) = \frac{\mu}{L-\mu}(1 + (L-\mu)S_N + \alpha(1-\epsilon_1)) > 0$, $f'(x_\star) = 0$ has its unique root strictly in $(1 - \epsilon_2, 1)$.
- **Exact Limit Ratio:** As $\epsilon_1, \epsilon_2, \alpha \to 0^+$, $x^N = \epsilon_1 \to 0$, $x_\star \to 1$, $f(x^N) - f(x_\star) = -\int_{\epsilon_1}^{x_\star} f'(t)\,dt \to q^N$, and $h(x_\star) = \int_0^{x_\star} h'(t)\,dt \to S_N = \frac{1 - q^N}{\mu}$. Thus
  $$\frac{f(x^N) - f(x_\star)}{D_h(x_\star, x^0)} \;\xrightarrow{\epsilon_1,\epsilon_2,\alpha \to 0^+}\; \frac{q^N}{(1 - q^N)/\mu} = \frac{\mu q^N}{1 - q^N}.$$

**Witness 2 (Backward Bregman Distance Contraction $q^N$) and Witness 3 (Forward Bregman Divergence $\frac{q^N}{1 - q^N}$).**
Set $f = \mu h$ (so $g_1 = 0$, $g_2 = (L-\mu)h$, hence $(f, h) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ for any globally Euclidean smooth and $\alpha$-strongly convex $h \in C^1(\mathbb{R})$ with $h(0) = h'(0) = 0$, giving $x_\star = 0$). Starting at $x^0 = 1$ with $h'(1) = 1$, Primal Gradient obeys $h'(x^k) = q^k$ for all $k = 0, \dots, N$:
- **For $D_h(x_\star, x^N)/D_h(x_\star, x^0) \to q^N$:** Fix $\epsilon \in (0, \frac{1}{2})$ and $\alpha \in (0, q^N)$ and define $h'(x) = \alpha x$ for $x \le 1 - \epsilon$, linear from $\alpha(1-\epsilon)$ to $1$ on $[1 - \epsilon, 1]$, and $1 + \alpha(x-1)$ for $x \ge 1$. Then $x^0, \dots, x^N \in [1-\epsilon, 1]$, $h(x^k) = O(\alpha + \epsilon)$, and $D_h(0, x^k) = x^k h'(x^k) - h(x^k) \to q^k$, whence $D_h(0, x^N)/D_h(0, x^0) \to q^N$.
- **For $D_h(x^N, x_\star)/D_h(x_\star, x^0) \to \frac{q^N}{1 - q^N}$:** Fix $\epsilon \in (0, \frac{1}{4})$ and $\alpha \in (0, q^N)$, set $y_{\mathrm{mid}} := q^N - \alpha(1 - 2\epsilon) > 0$, and define $h'(x)$ continuously piecewise-linear with $h'(x) = \alpha x$ ($x \le 0$), $\frac{y_{\mathrm{mid}}}{\epsilon} x$ ($0 \le x \le \epsilon$), $y_{\mathrm{mid}} + \alpha(x - \epsilon)$ ($\epsilon \le x \le 1 - \epsilon$, so $h'(1-\epsilon) = q^N$), $q^N + \frac{1 - q^N}{\epsilon}(x - (1-\epsilon))$ ($1-\epsilon \le x \le 1$, so $h'(1) = 1$), and $1 + \alpha(x-1)$ ($x \ge 1$). Then $x^N = 1 - \epsilon$ identically, $D_h(x^N, 0) = h(1-\epsilon) \to q^N$, and $D_h(0, x^0) = 1 - h(1) \to 1 - q^N$, whence $D_h(x^N, 0)/D_h(0, x^0) \to \frac{q^N}{1 - q^N}$.

### 4.3 Proof of the Sharp Fixed-Horizon Boundedness Threshold at $\gamma = 1/L$ (Unbounded Supremum for $\gamma > 1/L$)
*(Predecessor context & terminology: Dragomir et al. 2022, §4.5.1 and Dragomir's 2021 Ph.D. thesis observed numerically for $\mu = 0$ that the worst-case PEP becomes unbounded above $\gamma = 1/L$, while Bauschke–Bolte–Teboulle 2017 gave geometry-dependent sufficient stepsize ranges below $(1+\alpha(h))/L$. Throughout this subsection, "blowup" means an **unbounded worst-case ratio across problem instances in $\underline{\mathcal{B}}_{\mu, L}$ at a fixed horizon $N$**; for each fixed $M$ in Case 1 below, the trajectory itself converges geometrically to $0$.)*

Fix $0 < \mu < L$, $\gamma > 1/L$, $N \ge 1$, and set $r := \gamma L - 1 > 0$. Let $M > 1$ be a scaling parameter.

**Case 1: $1/L < \gamma < 1/\mu$ (all $N \ge 1$, 1D witness).**
Define $h_M, f_M \in C^1(\mathbb{R})$ by $h_M(x) = \frac{1}{2} x^2$ and $f_M(x) = \frac{L}{2} x^2$ for $x \ge 0$, and $h_M(x) = \frac{1}{2M} x^2$ and $f_M(x) = \frac{\mu}{2M} x^2$ for $x < 0$. Then $f_M - \mu h_M = \frac{L-\mu}{2} x_+^2$ and $Lh_M - f_M = \frac{L-\mu}{2M} x_-^2$ are both $C^1$ convex, and $h_M$ is $\frac{1}{M}$-strongly convex and $1$-smooth, so $(f_M, h_M) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ with $x_\star = 0$. Starting from $x^0 = 1$, $D_{h_M}(0, x^0) = \frac{1}{2}$, $h_M'(x^1) = -r < 0 \implies x^1 = -Mr < 0$, and for every $k = 1, \dots, N-1$ we have $x^k < 0$ so $h_M'(x^{k+1}) = (1 - \gamma\mu) h_M'(x^k) < 0$. Hence $x^N = -M r (1 - \gamma\mu)^{N-1}$, yielding
$$\frac{f_M(x^N) - f_M(0)}{D_{h_M}(0, x^0)} = \mu\, r^2 (1 - \gamma\mu)^{2(N-1)}\, M \;\xrightarrow{M \to \infty}\; +\infty.$$

**Case 2: $\gamma \ge 1/\mu$ and $N$ odd (1D witness) or $\gamma > 2/L$ (all $N \ge 1$, 1D witness).**
For odd $N$, taking $f_M = L h_M$ with the same $h_M$ as Case 1 gives $h_M'(x^k) = (-r)^k$, so $h_M'(x^N) = -r^N < 0 \implies x^N = -Mr^N$ and $\frac{f_M(x^N)}{D_{h_M}(0, x^0)} = L r^{2N} M \to +\infty$. For $\gamma > 2/L$ ($r > 1$) and even $N$, taking $f_M = L h_M$ with $h_M'(x) = x$ on $(-\infty, 1]$ and $h_M'(x) = 1 + \frac{x-1}{M}$ on $[1, \infty)$ gives $h_M'(x^N) = r^N > 1 \implies x^N = 1 + M(r^N - 1)$ and $\frac{f_M(x^N)}{D_{h_M}(0, x^0)} \ge L(r^N - 1)^2 M \to +\infty$.

**Case 3: $\gamma \ge 1/\mu$ and all $N \ge 1$ (2D witness via two-cone invariance).**
Set $s := \gamma\mu - 1 \ge 0$ (so $r > s \ge 0$). On $\mathbb{R}^2$, define
$$g_1(u, v) := \frac{L - \mu}{2}\!\left(u_+^2 + \frac{1}{M} u_-^2 + \frac{1}{M} v^2\right), \qquad g_2(u, v) := \frac{L - \mu}{2M}\big(\max(0,\, -u - v)\big)^2,$$
$$h_M := \frac{g_1 + g_2}{L - \mu}, \qquad f_M := \frac{L g_1 + \mu g_2}{L - \mu}.$$
By Lemma 1.2, $(f_M, h_M) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^2)$ ($h_M$ is $\frac{1}{M}$-strongly convex and $(1 + \frac{2}{M})$-smooth) with unique minimizer $x_\star = (0, 0)$ and $h_M(0,0) = f_M(0,0) = 0$. Starting at $x^0 = (1, 0)$, we have $D_{h_M}(0, x^0) = \frac{1}{2}$ (independent of $M$), $\nabla h_M(x^0) = (1, 0)$, $\nabla f_M(x^0) = (L, 0)$, and hence $y^1 := \nabla h_M(x^1) = (-r, 0)$.

Define the two cones ($\mathcal{C}_3$ open; $\mathcal{C}_4$ including its $y_2 = 0$ boundary ray)
$$\mathcal{C}_4 := \{(y_1, y_2) \in \mathbb{R}^2 : y_1 < 0,\; y_2 \ge 0,\; y_1 + y_2 < 0\}, \qquad \mathcal{C}_3 := \{(y_1, y_2) \in \mathbb{R}^2 : y_1 > 0,\; y_2 < 0,\; y_1 + y_2 > 0\}.$$
- On Region 4 ($u \le 0,\, u + v \le 0$), $\nabla h_M(u, v) = \frac{1}{M}(2u+v,\, u+2v)$, which inverts to $(u, v) = \frac{M}{3}(2y_1 - y_2,\, -y_1 + 2y_2)$ with $u + v = \frac{M}{3}(y_1 + y_2)$. Every $y \in \mathcal{C}_4$ lies strictly in Region 4 (for **every** $M > 0$), and one Primal Gradient step maps $y \mapsto T_4(y)$ **independently of $M$**:
  $$T_4(y_1, y_2) = \frac{1}{3}\Big(-(2r+s)y_1 + (r-s)y_2,\;\; (r-s)y_1 - (2r+s)y_2\Big).$$
  Because $y_1 < 0$, $y_2 \ge 0$, $y_1 + y_2 < 0$, and $r > s \ge 0$, we have $T_4(y)_1 > 0$, $T_4(y)_2 < 0$, and $T_4(y)_1 + T_4(y)_2 = -\frac{r+2s}{3}(y_1 + y_2) > 0$, i.e., $T_4(\mathcal{C}_4) \subset \mathcal{C}_3$.
- On Region 3 ($u \ge 0,\, u + v \le 0$), $\nabla h_M(u, v) = ((1 + \frac{1}{M})u + \frac{1}{M}v,\, \frac{1}{M}u + \frac{2}{M}v)$, which inverts to $u = \frac{2y_1 - y_2}{2 + 1/M}$ and $v = M\,\frac{(1 + 1/M)y_2 - y_1/M}{2 + 1/M}$. For any fixed $y' \in \mathcal{C}_3$, $u > 0$ and $u + v = \frac{M}{2} y'_2 + O(1) < 0$ for all sufficiently large $M$, and the exact step map $T_3^{(M)}(y')$ converges as $M \to \infty$ to
  $$T_3^\infty(y'_1, y'_2) = \left(-r y'_1 + \frac{r - s}{2} y'_2,\;\; -\frac{r + s}{2} y'_2\right).$$
  Because $y'_1 > 0$, $y'_2 < 0$, $y'_1 + y'_2 > 0$, and $r > s \ge 0$, we have $T_3^\infty(y')_1 < 0$, $T_3^\infty(y')_2 > 0$, and $T_3^\infty(y')_1 + T_3^\infty(y')_2 = -r y'_1 - s y'_2 = -(r-s) y'_1 - s(y'_1 + y'_2) < 0$, i.e., $T_3^\infty(\mathcal{C}_3) \subset \mathcal{C}_4$.

Since $y^1 = (-r, 0) \in \mathcal{C}_4$, by induction the limit orbit $\{y_\infty^k\}_{k=1}^N$ alternates strictly between $\mathcal{C}_4$ (odd $k$) and $\mathcal{C}_3$ (even $k$). By continuity of finite compositions of $T_4$ and $T_3^{(M)}$, for all sufficiently large $M$, the exact iterates satisfy $y^k \to y_\infty^k$ and stay in Region 4 (odd $k$) and Region 3 (even $k$) for all $k = 1, \dots, N$. Hence at step $N$:
- if $N$ is odd, $u_N / M \to \frac{1}{3}(2 y_{\infty,1}^N - y_{\infty,2}^N) < 0$, so $h_M(x^N) \ge \frac{u_N^2}{2M} = \Omega(M)$;
- if $N$ is even, $v_N / M \to \frac{1}{2} y_{\infty,2}^N < 0$, so $h_M(x^N) \ge \frac{v_N^2}{2M} = \Omega(M)$.

In both parities, $\frac{f_M(x^N) - f_M(0)}{D_{h_M}(0, x^0)} \ge 2\mu h_M(x^N) = \Omega(M) \to +\infty$ as $M \to \infty$.

**Remark 4.1 (Dimensional Transition $d = 1$ vs. $d = 2$).** When $1 \le \gamma\mu < \gamma L < 2$ and $N = 2$, the 1D worst-case suboptimality is **strictly finite**: for any $(f, h) \in \underline{\mathcal{B}}_{\mu, L}(\mathbb{R})$ with $x_\star = 0$ ($h(0) = h'(0) = f(0) = f'(0) = 0$) and $x^0 > 0$ (wlog $h'(x^0) = 1$), monotonicity of $f' - \mu h'$ and $Lh' - f'$ implies $h'(x^1) \in [1 - \gamma L, 1 - \gamma\mu] \subseteq (-1, 0]$ ($x^1 \le 0$) and hence $h'(x^2) \in [0, (\gamma L - 1)^2]$. Setting $\theta := (\gamma L - 1)^2 \in (0, 1)$, we have $0 \le x^2 < x^0$ and $1 - h'(t) \ge \frac{1-\theta}{\theta} h'(t)$ for all $t \in [0, x^2]$, so integrating over $[0, x^2] \subseteq [0, x^0]$ gives
$$D_h(0, x^0) = \int_0^{x^0} (1 - h'(t))\,dt \;\ge\; \frac{1 - \theta}{\theta}\int_0^{x^2} h'(t)\,dt = \frac{1 - \theta}{\theta} h(x^2) \;\ge\; \frac{1 - \theta}{\theta L}\big(f(x^2) - f(0)\big),$$
proving $\sup_{(f,h)\in\underline{\mathcal{B}}_{\mu, L}(\mathbb{R})} \frac{f(x^2) - f(x_\star)}{D_h(x_\star, x^0)} \le \frac{L(\gamma L - 1)^2}{1 - (\gamma L - 1)^2} < \infty$, in sharp contrast to $+\infty$ in $\mathbb{R}^2$. *(In fact, for every even $N \ge 2$ with $1 \le \gamma\mu < \gamma L < 2$ and $r := \gamma L - 1 \in (0, 1)$, iterating the same sign-alternation bound gives $h'(x^N) \in [0, r^N]$ and exact 1D supremum $\frac{L r^N}{1 - r^N}$, approached by Witness 3's forward-distance construction with $f = Lh$; at the boundary $r = 1$, $f = Lh$ returns to $x^0$ after any even $N$ and the forward-to-backward Bregman ratio can be made arbitrarily large.)* $\square$

---

## 5. Proof of Theorem 3 (Exact All-$N$ Tightness of Dual Averaging — Lu–Freund–Nesterov Theorem 3.2, eq. (32))

Recall the Dual Averaging Scheme (Algorithm 2 of Lu–Freund–Nesterov 2018) initialized at the $h$-center $x^0 = \arg\min h$ with $h(x^0) = 0, \nabla h(x^0) = 0$: with $a_{k+1} := \frac{1}{L-\mu}\left(\frac{L}{L-\mu}\right)^k = \frac{1}{L-\mu} q^{-k}$ and $A_k := \sum_{i=0}^{k-1} a_{i+1} = \frac{q^{-k} - 1}{\mu} = \frac{1 - q^k}{\mu q^k}$,
$$x^{k+1} = \arg\min_{x \in \mathbb{R}^d}\left\{h(x) + \sum_{i=0}^k a_{i+1}\Big(f(x^i) + \langle \nabla f(x^i), x - x^i \rangle + \mu D_h(x, x^i)\Big)\right\}. \tag{10}$$
Since $1 + \mu A_{k+1} = q^{-(k+1)}$, the first-order optimality condition of (10) is
$$q^{-(k+1)} \nabla h(x^{k+1}) + \sum_{i=0}^k a_{i+1}\big(\nabla f(x^i) - \mu \nabla h(x^i)\big) = 0. \tag{11}$$
*(Note: On the centered full-space regular class $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$, subtracting (11) at step $k-1$ from (11) at step $k$ and using $q^{-(k+1)} = L a_{k+1}$ immediately yields $\nabla h(x^{k+1}) - \nabla h(x^k) = -\frac{1}{L}\nabla f(x^k)$, so unconstrained Dual Averaging (10) produces the exact same iterates as Primal Bregman Gradient (7) at $\gamma = 1/L$ on every instance.)*

### 5.1 Exact Rational Dual PEP Identity
Define $\psi_k(x) := h(x) + \sum_{i=0}^{k-1} a_{i+1}(f(x^i) + \langle \nabla f(x^i), x - x^i \rangle + \mu D_h(x, x^i))$. Because $\psi_k - q^{-k} h$ is affine and $\nabla \psi_k(x^k) = 0$, we have $\psi_k(x) - \psi_k(x^k) = q^{-k} D_h(x, x^k)$ for all $x \in \mathbb{R}^d$. Using $q^{-k} + \mu a_{k+1} = L a_{k+1}$,
$$\psi_{k+1}(x^{k+1}) - \psi_k(x^k) = a_{k+1}\big(f(x^k) + \langle \nabla f(x^k), x^{k+1} - x^k \rangle + L D_h(x^{k+1}, x^k)\big) = a_{k+1} f(x^{k+1}) + a_{k+1} R_k^{\mathrm{sm}}.$$
Summing over $k = 0, \dots, N-1$ (with $\psi_0(x^0) = h(x^0) = 0$) and substituting $\psi_N(x^N) = \psi_N(x_\star) - q^{-N} D_h(x_\star, x^N)$ together with $h(x_\star) + A_N f(x_\star) - \psi_N(x_\star) = \sum_{k=0}^{N-1} a_{k+1} R_k^{\mathrm{sc}}$ produces the **exact rational dual PEP identity**:
$$h(x_\star) - \sum_{k=0}^{N-1} a_{k+1}\big(f(x^{k+1}) - f(x_\star)\big) = q^{-N} D_h(x_\star, x^N) + \sum_{k=0}^{N-1} a_{k+1}\big(R_k^{\mathrm{sm}} + R_k^{\mathrm{sc}}\big) \ge 0,$$
yielding $\min_{1 \le i \le N} f(x^i) - f(x_\star) \le \frac{1}{A_N} h(x_\star) = \frac{\mu q^N}{1 - q^N} h(x_\star)$.

### 5.2 Exact Attainment on Witness 1 from Section 4.2
Apply Dual Averaging (10) to **Witness 1** of Section 4.2 with $\gamma = 1/L$ ($q = 1 - \mu/L$, $S_N = \frac{1 - q^N}{\mu}$). At $x^0 = 0$, $h(0) = h'(0) = 0$ (exact $h$-center). On $[0, \epsilon_1]$, $\nabla f(x) - \mu \nabla h(x) = g_1'(x) = -1$ identically, so (11) gives by induction
$$h'(x^{k+1}) = -q^{k+1}\sum_{i=0}^k a_{i+1}(-1) = q^{k+1} A_{k+1} = \frac{1 - q^{k+1}}{\mu} \in [0, S_N], \qquad x^{k+1} = \frac{1 - q^{k+1}}{1 - q^N} \epsilon_1 \in [0, \epsilon_1]$$
for all $k = 0, \dots, N-1$ — **identical** to the Primal Gradient iterates! Because $f'(x) < 0$ on $[0, \epsilon_1]$, $\min_{1 \le i \le N} f(x^i) = f(x^N) = f(\epsilon_1)$, so as $\epsilon_1, \epsilon_2, \alpha \to 0^+$,
$$\frac{\min_{1 \le i \le N} f(x^i) - f(x_\star)}{h(x_\star)} = \frac{f(\epsilon_1) - f(x_\star)}{h(x_\star)} \;\longrightarrow\; \frac{\mu q^N}{1 - q^N} = \frac{\mu}{\left(1 + \frac{\mu}{L - \mu}\right)^N - 1}. \qquad \square$$

---

## 6. Theorem 4 (Finite-Point $\mathcal{B}_{\mu, L}$-Interpolation — Corollary of Dragomir et al. 2022, Corollary 1, eq. (21))

**Theorem 4 (Finite-Point $\mathcal{B}_{\mu, L}$-Interpolation; Corollary of Dragomir et al. 2022, Corollary 1, eq. (21)).** *Let $0 \le \mu < L < \infty$, $d \ge 1$, and let $I$ be a **nonempty** finite index set (for $I = \varnothing$, interpolability holds vacuously via $(f, h) = (\frac{\mu}{2}\|x\|^2, \frac{1}{2}\|x\|^2)$). Given tuples $\{(x_i, f_i, g_i, h_i, s_i)\}_{i \in I}$ in $\mathbb{R}^d \times \mathbb{R} \times \mathbb{R}^d \times \mathbb{R} \times \mathbb{R}^d$, consider the $2|I|(|I|-1)$ linear inequalities*
$$\mu\big(h_j - h_i - \langle s_i, x_j - x_i \rangle\big) \;\le\; f_j - f_i - \langle g_i, x_j - x_i \rangle \;\le\; L\big(h_j - h_i - \langle s_i, x_j - x_i \rangle\big) \qquad \forall\, i, j \in I. \tag{12}$$
1. *(Necessity on $\mathcal{B}_{\mu, L}^{\mathrm{diff}}(\mathbb{R}^d)$)* If there exists $(f, h) \in \mathcal{B}_{\mu, L}^{\mathrm{diff}}(\mathbb{R}^d)$ with $f(x_i) = f_i$, $\nabla f(x_i) = g_i$, $h(x_i) = h_i$, $\nabla h(x_i) = s_i$ for all $i \in I$, then (12) holds.
2. *(Exact Characterization on $\overline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$)* Condition (12) holds **if and only if** there exist finite convex functions $g_1, g_2 : \mathbb{R}^d \to \mathbb{R}$ such that the pair $(f, h) := \big(\frac{L g_1 + \mu g_2}{L - \mu},\; \frac{g_1 + g_2}{L - \mu}\big) \in \overline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ satisfies $f(x_i) = f_i$, $h(x_i) = h_i$, $g_i - \mu s_i \in \partial g_1(x_i)$, and $L s_i - g_i \in \partial g_2(x_i)$ (hence $g_i \in \partial f(x_i)$ and $s_i \in \partial h(x_i)$ by the Moreau–Rockafellar sum rule on $\mathbb{R}^d$) for all $i \in I$.

*Proof (direct corollary of Dragomir et al. 2022, Corollary 1, eq. (21) applied to $F := f - \mu h$ with relative smoothness $L - \mu$; explicit self-contained verification below).* Define $a_i := f_i - \mu h_i$, $u_i := g_i - \mu s_i$, $b_i := L h_i - f_i$, $v_i := L s_i - g_i$. Condition (12) is algebraically identical to the two decoupled convex-interpolation systems
$$a_j \ge a_i + \langle u_i, x_j - x_i \rangle \quad\text{and}\quad b_j \ge b_i + \langle v_i, x_j - x_i \rangle \qquad \forall\, i, j \in I.$$
For (1), differentiability of $f$ and $h$ yields $\nabla(f - \mu h)(x_i) = u_i$ and $\nabla(Lh - f)(x_i) = v_i$, so convexity of $f - \mu h$ and $Lh - f$ implies both inequalities. For (2), necessity follows immediately from the subgradient inequalities for $g_1$ and $g_2$; for sufficiency, since $I \ne \varnothing$, define the finite piecewise-affine convex functions
$$g_1(x) := \max_{i \in I}\big(a_i + \langle u_i, x - x_i \rangle\big), \qquad g_2(x) := \max_{i \in I}\big(b_i + \langle v_i, x - x_i \rangle\big).$$
At every $x_j$ ($j \in I$), the inequalities give $g_1(x_j) = a_j$, $u_j \in \partial g_1(x_j)$ and $g_2(x_j) = b_j$, $v_j \in \partial g_2(x_j)$. Setting $h := \frac{g_1 + g_2}{L - \mu}$ and $f := \frac{L g_1 + \mu g_2}{L - \mu}$ gives $(f, h) \in \overline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ with $h(x_j) = h_j$, $f(x_j) = f_j$, $s_j = \frac{u_j + v_j}{L - \mu} \in \partial h(x_j)$, and $g_j = \frac{L u_j + \mu v_j}{L - \mu} \in \partial f(x_j)$. $\square$

---

## 7. Scope and Honest Caveats

- **Oracle Model & Covered Algorithms (Theorem 1):** Theorem 1 holds for all deterministic unconstrained BFOMs obeying the affine-span oracle model of Definition 1.3 (which coincides verbatim with literal Definition 4 of Dragomir et al. 2022 when $x_0 = 0$). This covers Primal Bregman Gradient / NoLips, Dual Averaging, Mirror Descent, and fixed-step linear-combination inertial schemes (scalar side information such as function values or line-search tests preserves the support bound so long as queries and outputs obey the span restriction). General composite proximal updates requiring an additional nonsmooth proximal oracle, adaptive schemes that step outside the span rule, and arbitrary randomized black-box algorithms without a span assumption are outside Definition 1.3 and are not claimed here.
- **Regularity:** All lower-bound witnesses in Theorems 1–3 lie in $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$ ($C^1$, globally Euclidean smooth and globally Euclidean strongly convex, full domain $\mathbb{R}^d$). They are explicitly piecewise-quadratic ($C^{1,1}$), not $C^2$ or $C^\infty$; extending Theorem 1 to $C^\infty$ would require a support-preserving smoothing construction that is not claimed here. Exact rational verification in `verify.py` operates directly on the exact $C^{1,1}$ witnesses with zero floating-point arithmetic.
- **Suprema on the Regular Class (Theorems 2–3):** On the regular class $\underline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$, the exact worst-case ratios in Theorems 2(a) and 3 are suprema approached to arbitrary precision as $\epsilon, \alpha \to 0^+$ (attainment on the nonsmooth closure $\overline{\mathcal{B}}_{\mu, L}(\mathbb{R}^d)$, where subgradients and proximal minimizers can be multivalued, is not claimed without fixing an explicit subdifferential oracle selection).
