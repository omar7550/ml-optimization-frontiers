# Analytic Proof of Tian's Two-ReLU Cone Conjecture, Unconditional Critical-Point Exclusion, and Interlacing Saddle Structure

## Executive Summary & Literature Anchor

- **Primary Anchor:** Yuandong Tian, *"An Analytical Formula of Population Gradient for two-layered ReLU network and its Applications in Convergence and Critical Point Analysis"*, Proceedings of the 34th International Conference on Machine Learning (**ICML 2017**), PMLR Vol. 70, pp. 3404–3413; arXiv:1703.00560v2 (live-verified **184** OpenAlex citations on `W2593709294` on 2026-12-04; Semantic Scholar Corpus ID `14147309` shows `>220` via web index, unverified via direct Graph API due to HTTP 429).
- **Targets Resolved:**
  1. **Conjecture 1** (ICML 2017, §5.3, p. 3409 for the interior/exterior sign of $L_{12}$; arXiv:1703.00560v2, `conj:2d` & Supplementary Material `tian17a-supp.pdf` for the full boundary and $L_{21}$ statement): the sign characterization of the separable cross-coupling discriminants $L_{12}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\})$ and $L_{21}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\})$ with respect to $\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2)$ — previously supported only by 2D grid numerics.
  2. **Conditional Theorem 4** (ICML 2017, §5.3, p. 3409): critical-point exclusion for in-plane two-ReLU student weights $(\mathbf{w}_1, \mathbf{w}_2)$, upgraded from conditional to **unconditional** for arbitrary nonzero teacher weights (unequal norms and arbitrary angles), sharpened at the collinear/antiparallel boundaries $\theta \in \{0, \pi\}$, and expanded to exclude boundary-mixed teacher placements.
  3. **Open Interlacing Question** (ICML 2017, §5.3, p. 3409: *"When exact one $\mathbf{w}^*$ is inside $\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$, whether $(\mathbf{w}_1, \mathbf{w}_2)$ is a critical point remains open"*): settled affirmatively with an exact necessary-and-sufficient algebraic criterion, an explicit closed-form opposite-bisector family for all $\theta \in (0, \pi)$, certified orthogonal-teacher and acute-teacher unequal-norm critical points, a Poincaré–Miranda certified equal-norm obtuse critical-point witness beyond the threshold $\alpha_\star \approx 127.521^\circ$, and exact $2d \times 2d$ Hessian strict-saddle certification in every dimension $d \ge 2$.
- **Relationship to Partial Overlaps:**
  - *Binghua Li, Mengzhe Li, Denny Wu, and Tianhao Wang* (arXiv:2610.42118, Oct 2026) unconditionally classified nonzero critical points for $k=2$ **equal-norm** teachers ($\|\mathbf{v}_1\| = \|\mathbf{v}_2\| = 1$) with teacher angle $0 < \alpha \le \alpha_\star \approx 127.521^\circ$ (where $\tan(\alpha_\star/2) = \pi - \alpha_\star/2$), and in Appendix C (*Additional stationary families above the threshold*) also proved the equal-norm above-threshold ($\alpha > \alpha_\star$) **collinear** stationary families (including uniqueness of the positive off-bisector offset) as well as out-of-plane saddles for independent teachers. As they explicitly note in Section 3, they did **not** prove Tian's Conjecture 1, and they do not cover unequal teacher norms or non-collinear interlacing critical points. Our Theorem 1 proves Conjecture 1 analytically for all angles, Theorem 2 holds in-plane for arbitrary unequal teacher norms and all angles $\alpha \in [0, \pi]$, and Theorems 3–4 exhibit the exact non-collinear interlacing critical points arising both for unequal-norm acute/orthogonal teachers and for equal-norm obtuse teachers at $\alpha > \alpha_\star$.
  - *Chenwei Wu, Jiajun Luo, and Jason D. Lee* (ICLR 2018 Workshop, OpenReview `B14uJzW0b`) proved no spurious local minima for $k=2$ orthogonal equal-norm teachers on the unit-norm manifold. *Itay Safran and Ohad Shamir* (ICML 2018, PMLR 80:4433–4441; arXiv:1712.08968) proved spurious local minima for equal-norm orthogonal teachers of widths $6 \le k \le 20$. *Yossi Arjevani and Michael Field* (2020, arXiv:2008.01805) established the pairwise ReLU Hessian formulas and repeated transverse block structure in their symmetry setting. *Youngmin Cho and Lawrence K. Saul* (NeurIPS 2009) introduced the degree-1 arc-cosine kernel $h(\theta) = (\pi - \theta)\cos\theta + \sin\theta$.

---

## 1. Mathematical Setup and Population Normal Equations

Consider the two-layer width-$K$ ReLU student-teacher population squared loss under standard spherical Gaussian inputs $\mathbf{x} \sim \mathcal{N}(0, I_d)$ ($d \ge 2$), with fixed unit top-layer weights:
$$J(\mathbf{w}_1, \dots, \mathbf{w}_K) := \frac{1}{2}\,\mathbb{E}_{\mathbf{x} \sim \mathcal{N}(0, I_d)}\!\left[\left(\sum_{j=1}^K \sigma(\mathbf{w}_j^\top \mathbf{x}) - \sum_{k=1}^K \sigma((\mathbf{w}_k^*)^\top \mathbf{x})\right)^2\right], \qquad \sigma(z) := \max(0, z),$$
where $\mathbf{w}_1^*, \dots, \mathbf{w}_K^* \in \mathbb{R}^d \setminus \{0\}$ are nonzero teacher weights and $\mathbf{w}_1, \dots, \mathbf{w}_K \in \mathbb{R}^d \setminus \{0\}$ are nonzero student weights. Write $\mathbf{e}_j := \mathbf{w}_j / \|\mathbf{w}_j\|$ and $\mathbf{e}_k^* := \mathbf{w}_k^* / \|\mathbf{w}_k^*\|$ for the unit directions, and $\bar{\mathbf{w}} := (\|\mathbf{w}_1\|, \dots, \|\mathbf{w}_K\|)^\top \in \mathbb{R}_{>0}^K$, $\bar{\mathbf{w}}^* := (\|\mathbf{w}_1^*\|, \dots, \|\mathbf{w}_K^*\|)^\top \in \mathbb{R}_{>0}^K$.

Define the ReLU dual-activation kernel (Cho & Saul 2009; Tian 2017) on $[0, \pi]$:
$$h(\theta) := (\pi - \theta)\cos\theta + \sin\theta, \qquad \theta \in [0, \pi],$$
and extend $h$ to $\mathbb{R}$ as a $2\pi$-periodic even function: for $\psi \in [-\pi, \pi]$, $h(\psi) = (\pi - |\psi|)\cos\psi + \sin|\psi|$. By elementary differentiation on $(0, \pi)$,
$$h'(\theta) = -(\pi - \theta)\sin\theta < 0, \qquad h''(\theta) = \sin\theta - (\pi - \theta)\cos\theta,$$
with $h(0) = \pi$, $h(\pi) = 0$, $h'(0) = h'(\pi) = 0$, $h''(0) = -\pi$, and $h''(\pi) = 0$. Hence $h \in C^2(\mathbb{R})$ is strictly decreasing on $[0, \pi]$ from $\pi$ to $0$.

For any nonzero $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ with unsigned angle $\theta_{\mathbf{u},\mathbf{v}} := \arccos\big(\frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}\big) \in [0, \pi]$, Gaussian rotational invariance gives
$$\Phi(\mathbf{u}, \mathbf{v}) := \mathbb{E}_{\mathbf{x} \sim \mathcal{N}(0, I_d)}\!\big[\sigma(\mathbf{u}^\top \mathbf{x})\,\sigma(\mathbf{v}^\top \mathbf{x})\big] = \frac{\|\mathbf{u}\|\,\|\mathbf{v}\|}{2\pi}\,h(\theta_{\mathbf{u},\mathbf{v}}),$$
with self-term $\Phi(\mathbf{u}, \mathbf{u}) = \frac{1}{2}\|\mathbf{u}\|^2$ and gradient (for $\mathbf{u} \ne 0$, valid for all $\theta_{\mathbf{u},\mathbf{v}} \in [0, \pi]$ including collinear/antiparallel limits since $\sin\theta = 0$ at $\theta \in \{0, \pi\}$):
$$\nabla_{\mathbf{u}}\Phi(\mathbf{u}, \mathbf{v}) = \frac{1}{2\pi}\left((\pi - \theta_{\mathbf{u},\mathbf{v}})\,\mathbf{v} + \frac{\|\mathbf{v}\|}{\|\mathbf{u}\|}\sin\theta_{\mathbf{u},\mathbf{v}}\,\mathbf{u}\right) = \frac{\|\mathbf{v}\|}{2\pi}\Big((\pi - \theta_{\mathbf{u},\mathbf{v}})\,\mathbf{e}_{\mathbf{v}} + \sin\theta_{\mathbf{u},\mathbf{v}}\,\mathbf{e}_{\mathbf{u}}\Big).$$
Setting $\nabla_{\mathbf{w}_j} J = 0$ ($j = 1, \dots, K$) yields Tian's normal equations (ICML 2017, Eq. (5) & (7)):
$$\sum_{j'=1}^K \|\mathbf{w}_{j'}\|\Big((\pi - \theta_j^{j'})\mathbf{e}_{j'} + \sin\theta_j^{j'}\mathbf{e}_j\Big) = \sum_{k=1}^K \|\mathbf{w}_k^*\|\Big((\pi - \theta_j^{*k})\mathbf{e}_k^* + \sin\theta_j^{*k}\mathbf{e}_j\Big), \qquad j = 1, \dots, K, \tag{1.1}$$
where $\theta_j^{j'} := \angle(\mathbf{e}_j, \mathbf{e}_{j'}) \in [0, \pi]$ and $\theta_j^{*k} := \angle(\mathbf{e}_j, \mathbf{e}_k^*) \in [0, \pi]$.

Now specialize to $K = 2$ and the in-plane setting $\mathbf{w}_1, \mathbf{w}_2 \in \Pi_* := \mathrm{span}\{\mathbf{w}_1^*, \mathbf{w}_2^*\}$ (or any 2D plane containing $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_1^*, \mathbf{w}_2^*$). Let $\theta := \theta_1^2 = \angle(\mathbf{e}_1, \mathbf{e}_2) \in (0, \pi)$ (so $\mathbf{e}_1, \mathbf{e}_2$ are linearly independent and span a proper pointed convex cone $\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2) := \{c_1 \mathbf{e}_1 + c_2 \mathbf{e}_2 : c_1, c_2 \ge 0\}$). Fix an orthonormal basis $(\mathbf{e}_1, \mathbf{e}_1^\perp)$ of this 2D plane such that
$$\mathbf{e}_1 = (1, 0), \qquad \mathbf{e}_2 = (\cos\theta, \sin\theta) \quad (\sin\theta > 0), \qquad \mathbf{e}^* = (\cos\phi, \sin\phi), \quad \phi \in (-\pi, \pi]. \tag{1.2}$$
In this coordinate system:
- $\mathbf{e}^* \in \operatorname{int}\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2) \iff \phi \in (0, \theta)$;
- $\mathbf{e}^* \in \partial\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2) \cap S^1 = \{\mathbf{e}_1, \mathbf{e}_2\} \iff \phi \in \{0, \theta\}$;
- $\mathbf{e}^* \in S^1 \setminus \mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2) \iff \phi \in (-\pi, 0) \cup (\theta, \pi]$.

Projecting Eq. (1.1) onto $\mathbf{e}_1$ and $\mathbf{e}_2$ yields the four scalar equations $M(\theta)\bar{\mathbf{w}} = M^*(\theta, \Theta^*)\bar{\mathbf{w}}^*$. The two diagonal projections ($j = j'$) form the reduced $2 \times 2$ magnitude system (Tian 2017, Eq. (13)):
$$M_r \bar{\mathbf{w}} = M_r^* \bar{\mathbf{w}}^*, \qquad M_r := \begin{pmatrix} \pi & h(\theta) \\ h(\theta) & \pi \end{pmatrix}, \qquad M_r^* := \begin{pmatrix} h(\theta_1^{*1}) & h(\theta_1^{*2}) \\ h(\theta_2^{*1}) & h(\theta_2^{*2}) \end{pmatrix}. \tag{1.3}$$
Since $0 < h(\theta) < \pi$ for all $\theta \in (0, \pi)$, $\det M_r = \pi^2 - h(\theta)^2 > 0$ and $M_r$ is always invertible. Solving $\bar{\mathbf{w}} = M_r^{-1} M_r^* \bar{\mathbf{w}}^*$ and substituting into the off-diagonal projections $(j, j') \in \{(1, 2), (2, 1)\}$ yields Tian's separable equations (Eq. (14)):
$$\sum_{k=1}^2 \|\mathbf{w}_k^*\|\,L_{12}(\mathbf{e}_k^*, \{\mathbf{e}_1, \mathbf{e}_2\}) = 0, \qquad \sum_{k=1}^2 \|\mathbf{w}_k^*\|\,L_{21}(\mathbf{e}_k^*, \{\mathbf{e}_1, \mathbf{e}_2\}) = 0, \tag{1.4}$$
where, for a single unit vector $\mathbf{e}^* \in S^1$ with unsigned angles $\theta_1^* = \angle(\mathbf{e}^*, \mathbf{e}_1) = |\phi| \in [0, \pi]$ and $\theta_2^* = \angle(\mathbf{e}^*, \mathbf{e}_2) = \min(|\phi - \theta|, 2\pi - |\phi - \theta|) \in [0, \pi]$,
$$L_{12}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\}) := m_{12}^* - \mathbf{v}^\top M_r^{-1} \mathbf{m}_{12}, \qquad L_{21}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\}) := m_{21}^* - \mathbf{v}^\top M_r^{-1} \mathbf{m}_{21}, \tag{1.5}$$
with $\mathbf{v} = (h(\theta_1^*), h(\theta_2^*))^\top$, $[\alpha, \beta] := \mathbf{v}^\top M_r^{-1}$, and
$$m_{12}^* = (\pi - \theta_1^*)\cos\theta_2^* + \sin\theta_1^*\cos\theta, \qquad \mathbf{m}_{12} = \begin{pmatrix} \pi\cos\theta \\ (\pi - \theta) + \sin\theta\cos\theta \end{pmatrix},$$
$$m_{21}^* = (\pi - \theta_2^*)\cos\theta_1^* + \sin\theta_2^*\cos\theta, \qquad \mathbf{m}_{21} = \begin{pmatrix} (\pi - \theta) + \sin\theta\cos\theta \\ \pi\cos\theta \end{pmatrix}.$$

---

## 2. Theorem 1: Complete Analytic Proof of Conjecture 1 of Tian (2017)

We first establish the elementary $S^1$ integral representation of $h$ and $-h'$, relate $L_{12}$ exactly to a $3 \times 3$ confluent kernel determinant $F_\theta(\phi)$ (identifying and correcting a sign typo in Tian's Supplementary Material Eq. (45)), prove the single-positive-block structure of the dual kernel $\Psi_\theta$, and then execute the two-parameter sign-matching proof.

### Lemma 2.1 ($S^1$ Integral Representations of $h$ and $-h'$)
For every $\phi \in (-\pi, \pi]$, define $f_\phi(x) := \max(0, \cos(x - \phi))$ for $x \in \mathbb{R}$. Then:
$$2\int_{-\pi}^{\pi} f_0(x)\,f_\phi(x)\,\mathrm{d}x = h(\phi) = (\pi - |\phi|)\cos\phi + \sin|\phi|, \tag{2.1}$$
$$2\int_{-\pi}^{\pi} \mathbf{1}_{\cos x > 0}\,\sin x\,f_\phi(x)\,\mathrm{d}x = -h'(\phi) = (\pi - |\phi|)\sin\phi. \tag{2.2}$$

*Proof.* First suppose $\phi \in [0, \pi]$. On $[-\pi, \pi]$, we have $\cos x > 0$ iff $x \in (-\pi/2, \pi/2)$ and $\cos(x - \phi) > 0$ iff $x \in (\phi - \pi/2, \phi + \pi/2)$ (modulo $2\pi$). Their intersection is the open interval $(\phi - \pi/2, \pi/2)$ (empty when $\phi = \pi$). Therefore:
$$2\int_{-\pi}^{\pi} f_0(x) f_\phi(x)\,\mathrm{d}x = 2\int_{\phi - \pi/2}^{\pi/2} \cos x \cos(x - \phi)\,\mathrm{d}x = \int_{\phi - \pi/2}^{\pi/2} \big(\cos\phi + \cos(2x - \phi)\big)\,\mathrm{d}x$$
$$= (\pi - \phi)\cos\phi + \left[\frac{\sin(2x - \phi)}{2}\right]_{\phi - \pi/2}^{\pi/2} = (\pi - \phi)\cos\phi + \frac{\sin(\pi - \phi) - \sin(\phi - \pi)}{2} = (\pi - \phi)\cos\phi + \sin\phi = h(\phi).$$
Similarly,
$$2\int_{-\pi}^{\pi} \mathbf{1}_{\cos x > 0}\sin x\,f_\phi(x)\,\mathrm{d}x = 2\int_{\phi - \pi/2}^{\pi/2} \sin x \cos(x - \phi)\,\mathrm{d}x = \int_{\phi - \pi/2}^{\pi/2} \big(\sin\phi + \sin(2x - \phi)\big)\,\mathrm{d}x$$
$$= (\pi - \phi)\sin\phi + \left[-\frac{\cos(2x - \phi)}{2}\right]_{\phi - \pi/2}^{\pi/2} = (\pi - \phi)\sin\phi - \frac{\cos(\pi - \phi) - \cos(\phi - \pi)}{2} = (\pi - \phi)\sin\phi,$$
since $\cos(\pi - \phi) = \cos(\phi - \pi) = -\cos\phi$. When $\phi = \pi$, both integrals vanish, matching $h(\pi) = 0$ and $-h'(\pi) = 0$. Finally, for $\phi \in (-\pi, 0)$, substituting $x \mapsto -x$ preserves $f_0$ and maps $f_\phi(-x) = f_{-\phi}(x)$ while negating $\sin(-x) = -\sin x$, so (2.1) is even in $\phi$ and (2.2) is odd in $\phi$, giving $h(|\phi|)$ and $-(\pi - |\phi|)\sin|\phi| = (\pi - |\phi|)\sin\phi = -h'(\phi)$. $\square$

### Lemma 2.2 (Exact Signed Factorization of $L_{12}$, Symmetry of $L_{21}$, and Correction of Tian's Supplementary Eq. (45))
For every $\theta \in (0, \pi)$ and $\phi \in (-\pi, \pi]$ in coordinates (1.2), let
$$C_0(\theta) := \pi^2 - h(\theta)^2 > 0, \qquad C_1(\theta) := (\pi - \theta)\sin\theta\,h(\theta) > 0, \qquad C_2(\theta) := -\pi(\pi - \theta)\sin\theta < 0, \tag{2.3}$$
and define the confluent kernel determinant
$$F_\theta(\phi) := \det\begin{pmatrix} \pi & h(\theta) & h(\phi) \\ h(\theta) & \pi & h(\phi - \theta) \\ 0 & -h'(\theta) & -h'(\phi) \end{pmatrix} = C_0(\theta)\big(-h'(\phi)\big) + C_1(\theta)\,h(\phi) + C_2(\theta)\,h(\phi - \theta). \tag{2.4}$$
Then:
1. **Exact Formula:**
   $$L_{12}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\}) = \frac{\sin\theta}{\pi^2 - h(\theta)^2}\,F_\theta(\phi), \qquad L_{21}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\}) = L_{12}(\theta, \theta - \phi) = \frac{\sin\theta}{\pi^2 - h(\theta)^2}\,F_\theta(\theta - \phi). \tag{2.5}$$
2. **Dual Integral Representation:** Setting $\Psi_\theta(x) := C_0(\theta)\,\mathbf{1}_{\cos x > 0}\sin x + C_1(\theta)\,f_0(x) + C_2(\theta)\,f_\theta(x)$ on $S^1 = \mathbb{R}/2\pi\mathbb{Z}$, we have
   $$F_\theta(\phi) = 2\int_{-\pi}^{\pi} \Psi_\theta(x)\,f_\phi(x)\,\mathrm{d}x, \qquad \int_{-\pi}^{\pi} \Psi_\theta(x)\,f_0(x)\,\mathrm{d}x = \int_{-\pi}^{\pi} \Psi_\theta(x)\,f_\theta(x)\,\mathrm{d}x = 0. \tag{2.6}$$
3. **Correction of Tian's Supplementary Material Eq. (45):** In Tian (2017, Supplementary Material, Eq. (45)), the inner product $\mathbf{u}_{12}^\top \mathbf{e}_1^\perp$ was written as $(\pi - \theta_1^*)\sin\theta_1^* - [(\pi - \theta)\sin\theta]\beta$ using the unsigned angle $\theta_1^* = |\phi| \in [0, \pi]$. Because $\mathbf{e}^* \cdot \mathbf{e}_1^\perp = \sin\phi$ (which is negative for $\phi \in (-\pi, 0)$), the true identity is
   $$\mathbf{u}_{12}^\top \mathbf{e}_1^\perp = (\pi - \theta_1^*)\sin\phi - \big[(\pi - \theta)\sin\theta\big]\beta = \frac{F_\theta(\phi)}{\pi^2 - h(\theta)^2}. \tag{2.7}$$
   On the lower exterior semicircle $\phi \in (-\pi, 0)$, the unsigned formula Eq. (45) reverses the sign of the first term and yields false positive values (e.g., at $(\theta, \phi) = (\pi/2, -\pi/3)$, Eq. (45) evaluates strictly positive whereas the true $L_{12}$ from Eq. (14)/(40) is strictly negative, certified in `verify.py`).

*Proof.* Define the residual vector in $\mathbb{R}^2$:
$$\mathbf{u}_{12} := (\pi - \theta_1^*)\mathbf{e}^* + \sin\theta_1^*\,\mathbf{e}_1 - \alpha\pi\mathbf{e}_1 - \beta\big((\pi - \theta)\mathbf{e}_2 + \sin\theta\,\mathbf{e}_1\big),$$
where $[\alpha, \beta] = [h(\theta_1^*), h(\theta_2^*)] M_r^{-1} = \frac{1}{C_0(\theta)}\big[\pi h(\theta_1^*) - h(\theta)h(\theta_2^*),\; \pi h(\theta_2^*) - h(\theta)h(\theta_1^*)\big]$. Taking inner products with $\mathbf{e}_1$ and $\mathbf{e}_2$ gives:
$$\mathbf{u}_{12}^\top \mathbf{e}_1 = h(\theta_1^*) - \alpha\pi - \beta h(\theta) = 0, \qquad \mathbf{u}_{12}^\top \mathbf{e}_2 = m_{12}^* - \alpha\pi\cos\theta - \beta\big((\pi - \theta) + \sin\theta\cos\theta\big) = L_{12}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\}).$$
Since $\mathbf{u}_{12} \perp \mathbf{e}_1$ and $\mathbf{e}_2 = \cos\theta\,\mathbf{e}_1 + \sin\theta\,\mathbf{e}_1^\perp$, we have $L_{12} = \mathbf{u}_{12}^\top \mathbf{e}_2 = \sin\theta\,(\mathbf{u}_{12}^\top \mathbf{e}_1^\perp)$. Now $\mathbf{e}_1^\top \mathbf{e}_1^\perp = 0$, $\mathbf{e}_2^\top \mathbf{e}_1^\perp = \sin\theta$, and $(\mathbf{e}^*)^\top \mathbf{e}_1^\perp = \sin\phi$, so
$$\mathbf{u}_{12}^\top \mathbf{e}_1^\perp = (\pi - |\phi|)\sin\phi - (\pi - \theta)\sin\theta\,\beta = -h'(\phi) - \frac{(\pi - \theta)\sin\theta}{C_0(\theta)}\big(\pi h(\phi - \theta) - h(\theta)h(\phi)\big) = \frac{F_\theta(\phi)}{C_0(\theta)},$$
proving (2.5) for $L_{12}$ and (2.7). Swapping $\mathbf{e}_1 \leftrightarrow \mathbf{e}_2$ corresponds to reflecting the plane across the bisector $\phi \mapsto \theta - \phi$, which leaves $\theta$ invariant, swaps $\theta_1^* \leftrightarrow \theta_2^*$, and maps $L_{12}$ to $L_{21}$, giving $L_{21}(\theta, \phi) = L_{12}(\theta, \theta - \phi)$. Finally, substituting (2.1)–(2.2) (with translation invariance $2\int_{-\pi}^\pi f_\theta(x) f_\phi(x)\,\mathrm{d}x = h(\phi - \theta)$) into (2.4) yields $F_\theta(\phi) = 2\int_{-\pi}^\pi \Psi_\theta(x) f_\phi(x)\,\mathrm{d}x$; since the determinant (2.4) has two identical columns at $\phi = 0$ and $\phi = \theta$, $F_\theta(0) = F_\theta(\theta) = 0$, giving the orthogonality in (2.6). $\square$

### Lemma 2.3 (Exact Positivity of $\Delta_0(\theta)$ and Single-Positive-Block Structure of $\Psi_\theta$)
For every $\theta \in (0, \pi)$:
1. The boundary value $\Delta_0(\theta) := \Psi_\theta(\pi/2^-) = C_0(\theta) + C_2(\theta)\sin\theta = \pi^2 - h(\theta)^2 - \pi(\pi - \theta)\sin^2\theta$ satisfies $\Delta_0(\theta) > 0$.
2. On $[-\pi/2, 3\pi/2]$, there exists a **unique** point $x_* = x_*(\theta) \in (-\pi/2, \pi/2)$ such that:
   - $\Psi_\theta(x) < 0$ for all $x \in (-\pi/2, x_*)$ (**Block A**),
   - $\Psi_\theta(x_*) = 0$,
   - $\Psi_\theta(x) > 0$ for all $x \in (x_*, \pi/2)$ (**Block B**),
   - $\Psi_\theta(x) < 0$ for all $x \in (\pi/2, \theta + \pi/2)$ (**Block C**),
   - $\Psi_\theta(x) \equiv 0$ for all $x \in (\theta + \pi/2, 3\pi/2)$.

*Proof.*
**Part 1.** Set $u := \pi - \theta \in (0, \pi)$, so $\sin\theta = \sin u$, $\cos\theta = -\cos u$, and $h(\theta) = \sin u - u\cos u$. Define
$$\eta(u) := (\sin u - u\cos u)^2 + \pi u\sin^2 u, \qquad u \in [0, \pi].$$
Then $\eta(\pi) = (0 - \pi(-1))^2 + 0 = \pi^2$ and $\Delta_0(\pi - u) = \pi^2 - \eta(u)$. Differentiating with respect to $u$ (using $(\sin u - u\cos u)' = u\sin u$) gives
$$\eta'(u) = 2(\sin u - u\cos u)(u\sin u) + \pi\sin^2 u + 2\pi u\sin u\cos u = \sin u\,\Big[(\pi + 2u)\sin u + 2u(\pi - u)\cos u\Big].$$
We show that $q(u) := (\pi + 2u)\sin u + 2u(\pi - u)\cos u > 0$ for every $u \in (0, \pi)$:
- For $u \in (0, \pi/2]$, we have $\sin u > 0$, $\cos u \ge 0$, $\pi + 2u > 0$, and $2u(\pi - u) > 0$, so $q(u) > 0$ immediately.
- For $u \in (\pi/2, \pi)$, write $\theta = \pi - u \in (0, \pi/2)$, so $\sin u = \sin\theta > 0$ and $\cos u = -\cos\theta < 0$. Using the elementary inequality $\sin\theta > \theta\cos\theta$ on $(0, \pi/2)$ (since $(\sin\theta - \theta\cos\theta)' = \theta\sin\theta > 0$ and it vanishes at $0$), the quadratic terms cancel identically:
  $$q(\pi - \theta) = (3\pi - 2\theta)\sin\theta - 2\theta(\pi - \theta)\cos\theta > \Big[(3\pi - 2\theta)\theta - 2\theta(\pi - \theta)\Big]\cos\theta = \pi\theta\cos\theta > 0.$$
Since $\sin u > 0$ on $(0, \pi)$, we conclude $\eta'(u) > 0$ for all $u \in (0, \pi)$. Hence $\eta(u) < \eta(\pi) = \pi^2$ and $\Delta_0(\theta) = \pi^2 - \eta(\pi - \theta) > 0$ for all $\theta \in (0, \pi)$.

**Part 2.** Evaluate $\Psi_\theta(x) = C_0(\theta)\mathbf{1}_{\cos x > 0}\sin x + C_1(\theta)f_0(x) + C_2(\theta)f_\theta(x)$ on the four arcs partitioning $[-\pi/2, 3\pi/2]$:
- On $(\theta + \pi/2, 3\pi/2)$: both $\cos x < 0$ and $\cos(x - \theta) < 0$, so $\Psi_\theta(x) \equiv 0$.
- On $(\pi/2, \theta + \pi/2)$: $\cos x < 0$ and $\cos(x - \theta) > 0$, so $\Psi_\theta(x) = C_2(\theta)\cos(x - \theta) < 0$ strictly (as $C_2(\theta) < 0$).
- On $(-\pi/2, \pi/2)$: $\cos x > 0$, and $\cos(x - \theta)$ vanishes at the interior seam $x = \theta - \pi/2 \in (-\pi/2, \pi/2)$ (negative to the left, positive to the right), so $\Psi_\theta$ is continuous on $[-\pi/2, \pi/2]$ (taking one-sided limits at the endpoints) with
  $$\Psi_\theta(-\pi/2^+) = -C_0(\theta) < 0, \qquad \Psi_\theta(\pi/2^-) = C_0(\theta) + C_2(\theta)\sin\theta = \Delta_0(\theta) > 0.$$
  Moreover, on $I_1 := [-\pi/2, \theta - \pi/2]$ (length $\theta < \pi$), $\Psi_\theta(x) = C_0\sin x + C_1\cos x$ is a nonzero first harmonic, and on $I_2 := [\theta - \pi/2, \pi/2]$ (length $\pi - \theta < \pi$), $\Psi_\theta(x) = C_0\sin x + C_1\cos x + C_2\cos(x - \theta)$ is also a nonzero first harmonic (since $\Psi_\theta(\pi/2^-) = \Delta_0(\theta) > 0$). Any nonzero first harmonic $R\cos(x - x_0)$ has at most one zero on a closed interval of length $< \pi$, and is strictly positive (resp. strictly negative) on the entire open interval if both endpoints are $\ge 0$ (resp. $\le 0$) with at least one strict. Examining the sign of $\Psi_\theta(\theta - \pi/2)$:
  - If $\Psi_\theta(\theta - \pi/2) < 0$: $\Psi_\theta < 0$ on $[-\pi/2, \theta - \pi/2]$, and $\Psi_\theta$ changes sign at a unique $x_* \in (\theta - \pi/2, \pi/2)$, remaining $> 0$ on $(x_*, \pi/2]$.
  - If $\Psi_\theta(\theta - \pi/2) = 0$: $x_* = \theta - \pi/2$, with $\Psi_\theta < 0$ on $[-\pi/2, x_*)$ and $\Psi_\theta > 0$ on $(x_*, \pi/2]$.
  - If $\Psi_\theta(\theta - \pi/2) > 0$: $\Psi_\theta$ changes sign at a unique $x_* \in (-\pi/2, \theta - \pi/2)$, and remains $> 0$ on $(x_*, \theta - \pi/2]$ as well as on all of $[\theta - \pi/2, \pi/2]$.
In all three subcases, there is a unique $x_* \in (-\pi/2, \pi/2)$ yielding Blocks A, B, and C. $\square$

### Theorem 1 (Complete Analytic Proof of Conjecture 1 of Tian 2017)
Let $\mathbf{e}_1, \mathbf{e}_2 \in S^1 \subset \mathbb{R}^2$ have angle $\theta = \angle(\mathbf{e}_1, \mathbf{e}_2) \in (0, \pi)$, and let $\mathbf{e}^* \in S^1$. Then both $L_{12}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\})$ and $L_{21}(\mathbf{e}^*, \{\mathbf{e}_1, \mathbf{e}_2\})$ satisfy the exact strict sign trichotomy:
1. $L_{12} > 0$ and $L_{21} > 0$ if and only if $\mathbf{e}^* \in \operatorname{int}\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2)$;
2. $L_{12} = 0$ and $L_{21} = 0$ if and only if $\mathbf{e}^* \in \partial\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2) \cap S^1 = \{\mathbf{e}_1, \mathbf{e}_2\}$;
3. $L_{12} < 0$ and $L_{21} < 0$ if and only if $\mathbf{e}^* \in S^1 \setminus \mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2)$.

*Proof.* By Lemma 2.2, since $\frac{\sin\theta}{\pi^2 - h(\theta)^2} > 0$ and $L_{21}(\theta, \phi) = L_{12}(\theta, \theta - \phi)$ (with $\phi \mapsto \theta - \phi$ preserving the interior, boundary, and exterior of $\mathrm{Cone}(\mathbf{e}_1, \mathbf{e}_2)$), it suffices to prove the exact sign trichotomy for $F_\theta(\phi)$ across $\phi \in (-\pi, \pi]$.

By Lemma 2.2(2) and Lemma 2.3(2), for ANY real constants $\lambda_1, \lambda_2 \in \mathbb{R}$, subtracting $\lambda_1 f_0 + \lambda_2 f_\theta$ from $f_\phi$ leaves the integral unchanged:
$$F_\theta(\phi) = 2\int_{-\pi/2}^{\theta + \pi/2} \Psi_\theta(x)\,D_\phi(x)\,\mathrm{d}x, \qquad D_\phi(x) := f_\phi(x) - \lambda_1 f_0(x) - \lambda_2 f_\theta(x). \tag{2.8}$$
Fix the unique sign-change point $x_* \in (-\pi/2, \pi/2)$ of $\Psi_\theta$ from Lemma 2.3 (so $\cos x_* > 0$). Choose $(\lambda_1, \lambda_2)$ to annihilate $D_\phi$ at both sign-change points $x = \pi/2$ and $x = x_*$:
$$\lambda_2 := \frac{f_\phi(\pi/2)}{f_\theta(\pi/2)} = \frac{\max(0, \sin\phi)}{\sin\theta} \ge 0, \qquad \lambda_1 := \frac{f_\phi(x_*) - \lambda_2 f_\theta(x_*)}{\cos x_*}. \tag{2.9}$$
We verify the exact sign of $\Psi_\theta(x) D_\phi(x)$ on Blocks A, B, and C in all five regimes of $\phi \in (-\pi, \pi]$:

- **Case 1: Boundary ($\phi \in \{0, \theta\}$).** Directly $F_\theta(0) = F_\theta(\theta) = 0$ by Lemma 2.2(2).

- **Case 2: Interior ($\phi \in (0, \theta)$).** Here $\sin\phi > 0$, so $\lambda_2 = \frac{\sin\phi}{\sin\theta} > 0$.
  - *Block C: $x \in (\pi/2, \theta + \pi/2)$.* Here $\cos x < 0$ (so $f_0(x) = 0$), $\cos(x - \theta) > 0$, and $\Psi_\theta(x) < 0$. By the exact trigonometric identity
    $$\cos(x - \phi) - \frac{\sin\phi}{\sin\theta}\cos(x - \theta) = \frac{\sin(\theta - \phi)}{\sin\theta}\cos x, \tag{2.10}$$
    (verified directly: $\cos((x-\theta)+(\theta-\phi))\sin\theta - \sin(\theta-(\theta-\phi))\cos(x-\theta) = \sin(\theta-\phi)[\cos(x-\theta)\cos\theta - \sin(x-\theta)\sin\theta] = \sin(\theta-\phi)\cos x$), since $\theta - \phi \in (0, \theta) \subset (0, \pi)$ gives $\sin(\theta - \phi) > 0$ and $\cos x < 0$, we have $\cos(x - \phi) < \lambda_2\cos(x - \theta)$. As $\lambda_2\cos(x - \theta) > 0$ as well, we obtain $D_\phi(x) = \max(0, \cos(x - \phi)) - \lambda_2\cos(x - \theta) < 0$ strictly everywhere on Block C. Hence **$\Psi_\theta(x) D_\phi(x) > 0$ strictly on all of Block C**.
  - *Blocks A and B: $x \in (-\pi/2, \pi/2)$.* Here $\cos x > 0$; put $t := \tan x \in \mathbb{R}$ and $t_* := \tan x_*$. Since $\sin\phi > 0$ and $\sin\theta > 0$, dividing by $\cos x$ gives
    $$\frac{f_\phi(x)}{\cos x} = \max(0, \cos\phi + \sin\phi\cdot t) = \sin\phi\,(t + \cot\phi)_+, \qquad \lambda_2\frac{f_\theta(x)}{\cos x} = \frac{\sin\phi}{\sin\theta}\cdot\sin\theta\,(t + \cot\theta)_+ = \sin\phi\,(t + \cot\theta)_+.$$
    The slopes cancel identically:
    $$\frac{D_\phi(x)}{\cos x} = \sin\phi\,\Big[(t + \cot\phi)_+ - (t + \cot\theta)_+\Big] - \lambda_1. \tag{2.11}$$
    Because $\cot$ is strictly decreasing on $(0, \pi)$ and $0 < \phi < \theta < \pi$, we have $\cot\phi > \cot\theta$, so $t \mapsto (t + \cot\phi)_+ - (t + \cot\theta)_+$ is **nondecreasing** on $\mathbb{R}$. Since $D_\phi(x_*) = 0$:
    - on Block A ($x < x_*$, i.e. $t < t_*$): $D_\phi(x) \le 0$ and $\Psi_\theta(x) < 0 \implies \Psi_\theta(x) D_\phi(x) \ge 0$;
    - on Block B ($x > x_*$, i.e. $t > t_*$): $D_\phi(x) \ge 0$ and $\Psi_\theta(x) > 0 \implies \Psi_\theta(x) D_\phi(x) \ge 0$.
  Integrating (2.8) over $[-\pi/2, \theta + \pi/2]$ (with strict positivity on Block C of length $\theta > 0$) yields **$F_\theta(\phi) > 0$**.

- **Case 3: Upper Exterior ($\phi \in (\theta, \pi)$).** Again $\sin\phi > 0$ and $\lambda_2 = \frac{\sin\phi}{\sin\theta} > 0$.
  - *Block C: $x \in (\pi/2, \theta + \pi/2)$.* Now $\theta - \phi \in (-\pi, 0)$ gives $\sin(\theta - \phi) < 0$ while $\cos x < 0$, so by (2.10), $\cos(x - \phi) - \lambda_2\cos(x - \theta) = \frac{\sin(\theta - \phi)}{\sin\theta}\cos x > 0$ strictly. In particular $\cos(x - \phi) > \lambda_2\cos(x - \theta) > 0$, so $D_\phi(x) = \cos(x - \phi) - \lambda_2\cos(x - \theta) > 0$ strictly everywhere on Block C. Since $\Psi_\theta(x) < 0$ on Block C, **$\Psi_\theta(x) D_\phi(x) < 0$ strictly on all of Block C**.
  - *Blocks A and B: $x \in (-\pi/2, \pi/2)$.* Identity (2.11) still holds, but now $\theta < \phi < \pi \implies \cot\phi < \cot\theta$, so $t \mapsto (t + \cot\phi)_+ - (t + \cot\theta)_+$ is **nonincreasing** on $\mathbb{R}$. Since $D_\phi(x_*) = 0$:
    - on Block A ($t < t_*$): $D_\phi(x) \ge 0$ and $\Psi_\theta(x) < 0 \implies \Psi_\theta(x) D_\phi(x) \le 0$;
    - on Block B ($t > t_*$): $D_\phi(x) \le 0$ and $\Psi_\theta(x) > 0 \implies \Psi_\theta(x) D_\phi(x) \le 0$.
  Integrating (2.8) yields **$F_\theta(\phi) < 0$**.

- **Case 4: Lower Exterior ($\phi \in (-\pi, 0)$).** Here $\sin\phi < 0$, so (2.9) gives $\lambda_2 = 0$ and $\lambda_1 = f_\phi(x_*)/\cos x_* \ge 0$.
  - *Block C: $x \in (\pi/2, \theta + \pi/2)$.* Since $f_0(x) = 0$ and $\lambda_2 = 0$, $D_\phi(x) = f_\phi(x) \ge 0$, while $\Psi_\theta(x) < 0 \implies \Psi_\theta(x) D_\phi(x) \le 0$.
  - *Blocks A and B: $x \in (-\pi/2, \pi/2)$.* Dividing by $\cos x > 0$ with $t = \tan x$ yields
    $$\frac{D_\phi(x)}{\cos x} = \max\big(0,\, \cos\phi + \sin\phi\cdot t\big) - \lambda_1.$$
    Because $\sin\phi < 0$, $t \mapsto \cos\phi + \sin\phi\cdot t$ is strictly decreasing on $\mathbb{R}$, so $t \mapsto \max(0, \cos\phi + \sin\phi\cdot t)$ is **nonincreasing** on $\mathbb{R}$. Since $D_\phi(x_*) = 0$, we obtain $D_\phi(x) \ge 0$ on Block A (where $\Psi_\theta < 0$) and $D_\phi(x) \le 0$ on Block B (where $\Psi_\theta > 0$), so $\Psi_\theta(x) D_\phi(x) \le 0$ everywhere on $(-\pi/2, \pi/2)$.
  - *Strictness on a nonempty open subinterval of Block A:* Since $\phi \in (-\pi, 0)$, we have $\phi + \pi/2 \in (-\pi/2, \pi/2)$. Set $x_0 := \min(x_*, \phi + \pi/2) > -\pi/2$. For every $x \in (-\pi/2, x_0) \subset (-\pi/2, x_*)$, we have $\phi - \pi/2 < -\pi/2 < x < \phi + \pi/2$, so $x - \phi \in (-\pi/2, \pi/2)$ and $\cos(x - \phi) > 0$ strictly. Hence $\cos\phi + \sin\phi\tan x > 0$ is strictly decreasing on $(-\pi/2, x_0)$, and since $x < x_0 \le x_*$,
    $$\frac{D_\phi(x)}{\cos x} = (\cos\phi + \sin\phi\tan x) - \max(0, \cos\phi + \sin\phi\tan x_*) > 0$$
    strictly on $(-\pi/2, x_0)$. Therefore $\Psi_\theta(x) D_\phi(x) < 0$ strictly on $(-\pi/2, x_0)$, and integrating (2.8) yields **$F_\theta(\phi) < 0$**.

- **Case 5: Antipode ($\phi = \pi$).** Direct evaluation of (2.4) uses $h(\pi) = 0$, $-h'(\pi) = 0$, and $h(\pi - \theta) = \sin\theta - \theta\cos\theta > 0$:
  $$F_\theta(\pi) = C_2(\theta)\,h(\pi - \theta) = -\pi(\pi - \theta)\sin\theta\,(\sin\theta - \theta\cos\theta) < 0.$$
  (Equivalently, $\lambda_1 = \lambda_2 = 0$ and $D_\pi(x) = -\cos x > 0$ strictly on Block C.)

This exhausts $(-\pi, \pi]$ and completes the proof of Conjecture 1. $\square$

### Proposition 2.4 (Exact Boundary Slopes $F_\theta'(0) > 0$ and $F_\theta'(\theta) < 0$)
For every $\theta \in (0, \pi)$, $F_\theta \in C^1(S^1)$ satisfies:
$$F_\theta'(0) = \pi\Big(\pi^2 - h(\theta)^2 - (\pi - \theta)^2\sin^2\theta\Big) = 4\pi \int_{\pi - \theta}^{\pi} t\sin^2 t\,\mathrm{d}t > 0, \tag{2.12}$$
$$F_\theta'(\theta) = (\pi^2 - h(\theta)^2)\big((\pi - \theta)\cos\theta - \sin\theta\big) - (\pi - \theta)^2\sin^2\theta\,h(\theta) \le -\pi(\pi - \theta)(\sin\theta - \theta\cos\theta) < 0. \tag{2.13}$$

*Proof.* Differentiating (2.4) uses $(-h')'(\phi) = (\pi - |\phi|)\cos\phi - \sin|\phi|$ (continuous on $S^1$), $h'(0) = 0$, and $h'(-\theta) = -h'(\theta) = (\pi - \theta)\sin\theta$:
$$F_\theta'(0) = C_0(\theta)\cdot\pi + 0 + C_2(\theta)\cdot(\pi - \theta)\sin\theta = \pi\Big(\pi^2 - h(\theta)^2 - (\pi - \theta)^2\sin^2\theta\Big).$$
With $u = \pi - \theta \in (0, \pi)$, let $\gamma(u) := (\sin u - u\cos u)^2 + u^2\sin^2 u$. Then $\gamma(\pi) = \pi^2$ and
$$\gamma'(u) = 2(\sin u - u\cos u)(u\sin u) + 2u\sin^2 u + 2u^2\sin u\cos u = 4u\sin^2 u > 0 \quad (u \in (0, \pi)),$$
whence $\pi^2 - \gamma(\pi - \theta) = 4\int_{\pi-\theta}^\pi t\sin^2 t\,\mathrm{d}t > 0$, proving (2.12).

For (2.13), differentiating (2.4) at $\phi = \theta$ gives the explicit formula directly. To prove the strict negative upper bound in three lines, restrict the integral (2.8) for $\phi \in (0, \theta)$ to Block C $(\pi/2, \theta + \pi/2)$ (since $\Psi_\theta(x) D_\phi(x) \ge 0$ on $(-\pi/2, \pi/2)$ by Case 2 of Theorem 1):
$$F_\theta(\phi) \ge 2\int_{\pi/2}^{\theta + \pi/2} \Psi_\theta(x)\,D_\phi(x)\,\mathrm{d}x \ge 2\int_{\pi/2}^{\phi + \pi/2} C_2(\theta)\cos(x - \theta)\,\frac{\sin(\theta - \phi)}{\sin\theta}\cos x\,\mathrm{d}x,$$
where we dropped the nonnegative contribution on $(\phi + \pi/2, \theta + \pi/2)$ (where $\Psi_\theta < 0$ and $D_\phi < 0$) and used (2.10) on $(\pi/2, \phi + \pi/2)$ (where $\cos(x - \phi) > 0$). Dividing by $\theta - \phi > 0$ and letting $\phi \uparrow \theta$ gives
$$-F_\theta'(\theta) = \lim_{\phi \uparrow \theta} \frac{F_\theta(\phi)}{\theta - \phi} \ge \frac{2 C_2(\theta)}{\sin\theta}\int_{\pi/2}^{\theta + \pi/2} \cos(x - \theta)\cos x\,\mathrm{d}x = 2\pi(\pi - \theta)\int_{\pi/2}^{\theta + \pi/2} \cos(x - \theta)(-\cos x)\,\mathrm{d}x.$$
Evaluating the elementary integral:
$$\int_{\pi/2}^{\theta + \pi/2} \cos(x - \theta)(-\cos x)\,\mathrm{d}x = -\frac{1}{2}\int_{\pi/2}^{\theta + \pi/2} \big(\cos\theta + \cos(2x - \theta)\big)\,\mathrm{d}x = \frac{-\theta\cos\theta - \frac{1}{2}[\sin(\pi + \theta) - \sin(\pi - \theta)]}{2} = \frac{\sin\theta - \theta\cos\theta}{2} > 0,$$
yielding $-F_\theta'(\theta) \ge \pi(\pi - \theta)(\sin\theta - \theta\cos\theta) > 0$, i.e. (2.13). $\square$

---

## 3. Theorem 2: Unconditional Proof of Theorem 4 and Complete Degenerate-Boundary Classification

### Theorem 2 (Unconditional Critical-Point Exclusion & Degenerate Boundaries $\theta \in \{0, \pi\}$)
Let $\mathbf{w}_1^*, \mathbf{w}_2^* \in \mathbb{R}^d \setminus \{0\}$ be arbitrary nonzero teacher weights with angle $\alpha := \angle(\mathbf{w}_1^*, \mathbf{w}_2^*) \in [0, \pi]$ and arbitrary positive norms $\|\mathbf{w}_1^*\|, \|\mathbf{w}_2^*\| > 0$ (norm ratio $\lambda := \|\mathbf{w}_2^*\|/\|\mathbf{w}_1^*\| > 0$). Let $(\mathbf{w}_1, \mathbf{w}_2)$ be nonzero in-plane student weights lying in a 2D plane containing $\mathbf{w}_1^*, \mathbf{w}_2^*$, with $\theta := \angle(\mathbf{w}_1, \mathbf{w}_2) \in [0, \pi]$.

1. **(Unconditional Theorem 4 + Boundary-Mixed Exclusion, $\theta \in (0, \pi)$):** If $\theta \in (0, \pi)$, then $(\mathbf{w}_1, \mathbf{w}_2)$ **cannot** be a critical point of $J$ whenever any of the following holds:
   - (i) both $\mathbf{w}_1^*, \mathbf{w}_2^* \in \operatorname{int}\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$;
   - (ii) both $\mathbf{w}_1^*, \mathbf{w}_2^* \notin \mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$;
   - (iii) one teacher weight lies on $\partial\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$ and the other does not.

   In particular, in the teacher plane $\Pi_*$ when $\alpha \in (0, \pi)$ and $\theta \in (0, \pi)$, $(\mathbf{w}_1, \mathbf{w}_2)$ is **not** a critical point whenever both $\mathbf{w}_1, \mathbf{w}_2 \in \operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ or both $\mathbf{w}_1, \mathbf{w}_2 \notin \mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$. *(As noted in Li et al. 2026, Appendix C, the both-outside exclusion is strictly in-plane: independent teachers admit out-of-plane saddles in $\mathbb{R}^d$ for $d \ge 3$.)*

2. **(Sharpness & Complete Classification of the Collinear Boundary $\theta = 0$):** Suppose $\alpha \in (0, \pi)$ and $\theta = 0$ ($\mathbf{e}_1 = \mathbf{e}_2 = \mathbf{e}$). Then $(\mathbf{w}_1, \mathbf{w}_2)$ is a critical point if and only if
   $$\mathbf{e} \in \operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*) \cup \operatorname{int}\mathrm{Cone}(-\mathbf{w}_1^*, -\mathbf{w}_2^*), \qquad (\pi - \theta_1^*)\sin\theta_1^* = \lambda\,(\pi - \theta_2^*)\sin\theta_2^*, \tag{3.1}$$
   and the student magnitudes satisfy the single linear constraint
   $$\|\mathbf{w}_1\| + \|\mathbf{w}_2\| = \frac{1}{\pi}\Big(h(\theta_1^*)\|\mathbf{w}_1^*\| + h(\theta_2^*)\|\mathbf{w}_2^*\|\Big) > 0. \tag{3.2}$$
   In particular:
   - For every $\alpha \in (0, \pi)$ and every $\lambda > 0$, at least one collinear critical direction exists in $\operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ AND a **strictly unique** collinear critical direction exists in $\operatorname{int}\mathrm{Cone}(-\mathbf{w}_1^*, -\mathbf{w}_2^*)$.
   - Because (3.2) permits $\|\mathbf{w}_1\| \ne \|\mathbf{w}_2\|$ (hence $\mathbf{w}_1 \ne \mathbf{w}_2$), Tian's literal wording "$\mathbf{w}_1 \ne \mathbf{w}_2$" in Theorem 4 is insufficient without excluding $\theta = 0$: collinear pairs with $\mathbf{w}_1 \ne \mathbf{w}_2$ furnish critical points both strictly inside $\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ and strictly outside $\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ (along the negative cone).
   - Let $\alpha_\star \in (\pi/2, \pi)$ ($\alpha_\star \approx 127.5215^\circ$) be the unique root of $\tan(\alpha_\star/2) = \pi - \alpha_\star/2$. In $\operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$, the collinear critical direction is strictly unique whenever $\alpha \in (0, \alpha_\star/2]$ (for all $\lambda > 0$), whereas for $\lambda = 1$ and $\alpha \in (\alpha_\star, \pi)$ there are at least **three** distinct positive-cone collinear critical directions (the bisector plus two symmetric off-bisector directions — matching the equal-norm above-threshold collinear stationary family previously established with exact offset uniqueness in Li, Li, Wu, & Wang, arXiv:2610.42118, Appendix C).

3. **(Complete Classification of the Antiparallel Boundary $\theta = \pi$):** Suppose $\alpha \in (0, \pi)$ and $\theta = \pi$ ($\mathbf{e}_2 = -\mathbf{e}_1$). Then nonzero in-plane antiparallel critical points exist **if and only if $\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\|$**. When $\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\| = r^*$, there is a unique antiparallel critical point up to swapping $\mathbf{w}_1 \leftrightarrow \mathbf{w}_2$: $\mathbf{e}_1$ is the internal unit angle bisector of $(\mathbf{w}_1^*, \mathbf{w}_2^*)$, $\mathbf{e}_2 = -\mathbf{e}_1$, and
   $$\|\mathbf{w}_1\| = \frac{2}{\pi}h\!\left(\frac{\alpha}{2}\right) r^* > 0, \qquad \|\mathbf{w}_2\| = \frac{2}{\pi}h\!\left(\pi - \frac{\alpha}{2}\right) r^* > 0. \tag{3.3}$$

*Proof.*
**Part 1.** For $\theta \in (0, \pi)$, $M_r$ is invertible and any critical point must satisfy Eq. (1.4): $\|\mathbf{w}_1^*\| L_{12}(\mathbf{e}_1^*) + \|\mathbf{w}_2^*\| L_{12}(\mathbf{e}_2^*) = 0$. Since $\|\mathbf{w}_1^*\|, \|\mathbf{w}_2^*\| > 0$, Theorem 1 immediately forces this sum to be strictly positive in case (i), strictly negative in case (ii), and nonzero in case (iii) (one zero term plus one nonzero term). For the geometric corollary: if $\mathbf{w}_1, \mathbf{w}_2 \in \operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ (with $\alpha \in (0, \pi)$ and $\theta \in (0, \pi)$), then $\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2) \subset \operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*) \cup \{0\}$, so both $\mathbf{w}_1^*, \mathbf{w}_2^* \notin \mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$, falling into (ii). If both $\mathbf{w}_1, \mathbf{w}_2 \notin \mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$, then neither ray $\mathbb{R}_+\mathbf{w}_1, \mathbb{R}_+\mathbf{w}_2$ intersects the open sector $\operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ or its boundary, so the connected open arc of $\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*) \cap S^1$ lies either entirely inside $\operatorname{int}\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$ (case (i)) or entirely outside $\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$ (case (ii)).

**Part 2.** When $\mathbf{e}_1 = \mathbf{e}_2 = \mathbf{e}$, both equations in (1.1) collapse to the single vector equation
$$\pi(\|\mathbf{w}_1\| + \|\mathbf{w}_2\|)\mathbf{e} = \sum_{k=1}^2 \|\mathbf{w}_k^*\|\Big((\pi - \theta_k^*)\mathbf{e}_k^* + \sin\theta_k^*\,\mathbf{e}\Big). \tag{3.4}$$
Projecting (3.4) onto $\mathbf{e}$ yields (3.2) (strictly positive since $\alpha \in (0, \pi)$ implies at least one $\theta_k^* < \pi$, hence $h(\theta_k^*) > 0$). Projecting (3.4) onto $\mathbf{e}^\perp$ yields
$$(\pi - \theta_1^*)\|\mathbf{w}_1^*\|\sin\phi_1^* + (\pi - \theta_2^*)\|\mathbf{w}_2^*\|\sin\phi_2^* = 0,$$
where $\phi_k^* \in (-\pi, \pi]$ are the signed angles from $\mathbf{e}$ to $\mathbf{e}_k^*$. Since $\alpha \in (0, \pi)$, $\sin\phi_1^*$ and $\sin\phi_2^*$ cannot both vanish, and $(\pi - \theta_k^*) > 0$ whenever $\sin\phi_k^* \ne 0$; thus $\sin\phi_1^*$ and $\sin\phi_2^*$ must have opposite signs, which holds iff $\mathbf{e} \in \operatorname{int}\mathrm{Cone}(\mathbf{w}_1^*, \mathbf{w}_2^*)$ (with $\theta_1^* = t \in (0, \alpha)$, $\theta_2^* = \alpha - t$) or $\mathbf{e} \in \operatorname{int}\mathrm{Cone}(-\mathbf{w}_1^*, -\mathbf{w}_2^*)$ (with $\theta_1^* = \pi - t$, $\theta_2^* = \pi - (\alpha - t)$, $t \in (0, \alpha)$). This yields (3.1).

Let $p(t) := (\pi - t)\sin t$ on $[0, \pi]$. Then $p'(t) = (\pi - t)\cos t - \sin t$ vanishes uniquely at $t_0 = \alpha_\star/2 \in (\pi/4, \pi/2)$ (where $\tan t_0 = \pi - t_0$), with $p' > 0$ on $(0, \alpha_\star/2)$ and $p' < 0$ on $(\alpha_\star/2, \pi)$.
- On the **positive cone** $t \in (0, \alpha)$, $t \mapsto p(t)/p(\alpha - t)$ is continuous and ranges from $0$ (as $t \downarrow 0$) to $+\infty$ (as $t \uparrow \alpha$), so by IVT a solution to $p(t)/p(\alpha - t) = \lambda$ always exists. When $\alpha \le \alpha_\star/2$, $p(t)$ is strictly increasing and $p(\alpha - t)$ is strictly decreasing on $(0, \alpha)$, so $p(t)/p(\alpha - t)$ is strictly increasing and the root is unique. When $\lambda = 1$ and $\alpha \in (\alpha_\star, \pi)$, $\alpha/2 > \alpha_\star/2$ implies $p'(\alpha/2) < 0$, so $\frac{\mathrm{d}}{\mathrm{d}t}[p(t)/p(\alpha - t)]\big|_{t = \alpha/2} = 2 p'(\alpha/2)/p(\alpha/2) < 0$. Hence $p(t)/p(\alpha - t) - 1$ is strictly positive just left of $\alpha/2$ and approaches $-1 < 0$ as $t \downarrow 0$, forcing an off-bisector root $t_1 \in (0, \alpha/2)$ and (by symmetry) $\alpha - t_1 \in (\alpha/2, \alpha)$ in addition to $t = \alpha/2$.
- On the **negative cone** $t \in (0, \alpha)$, $\theta_1^* = \pi - t$ and $\theta_2^* = \pi - (\alpha - t)$, so $p(\pi - t) = t\sin t$ and (3.1) reads $g_{\mathrm{neg}}(t) := \frac{t\sin t}{(\alpha - t)\sin(\alpha - t)} = \lambda$. Clearly $g_{\mathrm{neg}}(0^+) = 0$ and $g_{\mathrm{neg}}(\alpha^-) = +\infty$. Moreover, its logarithmic derivative is
  $$\frac{\mathrm{d}}{\mathrm{d}t}\ln g_{\mathrm{neg}}(t) = \frac{1}{t} + \frac{1}{\alpha - t} + \cot t + \cot(\alpha - t) = \frac{1}{t} + \frac{1}{\alpha - t} + \frac{\sin\alpha}{\sin t\,\sin(\alpha - t)} > 0$$
  for ALL $t \in (0, \alpha)$ and ALL $\alpha \in (0, \pi)$! Hence $g_{\mathrm{neg}}$ is strictly increasing on $(0, \alpha)$ and the negative-cone collinear critical direction is **strictly unique** for every $\alpha \in (0, \pi)$ and $\lambda > 0$.

**Part 3.** When $\theta = \pi$ ($\mathbf{e}_2 = -\mathbf{e}_1$), we have $\theta_1^2 = \pi$ (so $(\pi - \theta_1^2) = 0$ and $\sin\theta_1^2 = 0$), and for each $k \in \{1, 2\}$, $\theta_2^{*k} = \pi - \theta_1^{*k}$. Thus (1.1) decouples into
$$\pi\|\mathbf{w}_1\|\mathbf{e}_1 = \sum_{k=1}^2 \|\mathbf{w}_k^*\|\Big((\pi - \theta_1^{*k})\mathbf{e}_k^* + \sin\theta_1^{*k}\,\mathbf{e}_1\Big), \qquad -\pi\|\mathbf{w}_2\|\mathbf{e}_1 = \sum_{k=1}^2 \|\mathbf{w}_k^*\|\Big(\theta_1^{*k}\mathbf{e}_k^* - \sin\theta_1^{*k}\,\mathbf{e}_1\Big).$$
Projecting both equations onto $\mathbf{e}_1^\perp$ gives
$$\sum_{k=1}^2 (\pi - \theta_1^{*k})\|\mathbf{w}_k^*\|\sin\phi_k^* = 0, \qquad \sum_{k=1}^2 \theta_1^{*k}\|\mathbf{w}_k^*\|\sin\phi_k^* = 0.$$
Adding the two equations yields $\pi\big(\|\mathbf{w}_1^*\|\sin\phi_1^* + \|\mathbf{w}_2^*\|\sin\phi_2^*\big) = 0$, so $\|\mathbf{w}_2^*\|\sin\phi_2^* = -\|\mathbf{w}_1^*\|\sin\phi_1^*$. Substituting back into the second equation gives
$$(\theta_1^{*1} - \theta_1^{*2})\,\|\mathbf{w}_1^*\|\sin\phi_1^* = 0.$$
Because $\alpha \in (0, \pi)$, $\mathbf{e}_1^*$ and $\mathbf{e}_2^*$ are not collinear, so $\sin\phi_1^*$ and $\sin\phi_2^*$ cannot both vanish; hence $\sin\phi_1^* \ne 0$ and $\sin\phi_2^* \ne 0$ with opposite signs, forcing $\theta_1^{*1} = \theta_1^{*2}$ (so $|\sin\phi_1^*| = |\sin\phi_2^*|$) and therefore $\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\| =: r^*$. Thus $\mathbf{e}_1$ must bisect $(\mathbf{e}_1^*, \mathbf{e}_2^*)$ (either internally with $\theta_1^{*1} = \theta_1^{*2} = \alpha/2$, or externally with $\pi - \alpha/2$, which swaps $\mathbf{w}_1 \leftrightarrow \mathbf{w}_2$). Projecting onto $\mathbf{e}_1$ then gives the exact positive magnitudes (3.3). Conversely, reversing these steps shows (3.3) satisfies both normal equations identically. $\square$

---

## 4. Theorem 3: Exact Resolution of Tian's Open Interlacing Critical-Point Problem

Theorem 2 leaves only one non-degenerate ($\theta \in (0, \pi)$) non-global geometric regime: the **interlacing configuration**, in which one teacher weight lies strictly inside $\mathrm{Cone}(\mathbf{w}_1, \mathbf{w}_2)$ and the other lies strictly outside (up to relabeling, $\phi_1 \in (0, \theta)$ and $\phi_2 \in (-\pi, 0) \cup (\theta, \pi]$). By Theorem 1, $L_{12}(\theta, \phi)$ and $L_{21}(\theta, \phi)$ are simultaneously strictly positive on $(0, \theta)$ and simultaneously strictly negative on $(-\pi, 0) \cup (\theta, \pi]$, so their ratio
$$R(\theta, \phi) := \frac{L_{12}(\theta, \phi)}{L_{21}(\theta, \phi)} = \frac{F_\theta(\phi)}{F_\theta(\theta - \phi)} > 0 \tag{4.1}$$
is well-defined and strictly positive everywhere on $S^1 \setminus \{0, \theta\}$, and satisfies the reflection inversion law $R(\theta, \theta - \phi) = R(\theta, \phi)^{-1}$ (in particular $R(\theta, \theta/2) = R(\theta, \theta/2 - \pi) = 1$).

### Theorem 3 (Exact Algebraic Criterion and Constructive Interlacing Critical-Point Families)
Let $\theta \in (0, \pi)$, $\phi_1 \in (0, \theta)$, and $\phi_2 \in (-\pi, 0) \cup (\theta, \pi]$.

1. **(Exact Necessary and Sufficient Criterion):** The non-collinear, non-antiparallel in-plane configuration $(\mathbf{w}_1, \mathbf{w}_2)$ is a critical point of $J$ for teachers $\mathbf{w}_1^* = r_1^*(\cos\phi_1, \sin\phi_1)$, $\mathbf{w}_2^* = \lambda r_1^*(\cos\phi_2, \sin\phi_2)$ ($r_1^*, \lambda > 0$) **if and only if**:
   $$R(\theta, \phi_1) = R(\theta, \phi_2), \qquad \lambda = -\frac{L_{12}(\theta, \phi_1)}{L_{12}(\theta, \phi_2)} > 0, \qquad \text{and} \qquad \bar{\mathbf{w}} = M_r^{-1} M_r^* \bar{\mathbf{w}}^* \in \mathbb{R}_{>0}^2. \tag{4.2}$$

2. **(Closed-Form Opposite-Bisector Interlacing Family, $\forall \theta \in (0, \pi)$):** For every $\theta \in (0, \pi)$, setting $\phi_1 = \theta/2$ and $\phi_2 = \theta/2 - \pi$ (antiparallel teachers $\mathbf{e}_2^* = -\mathbf{e}_1^*$) satisfies $R(\theta, \theta/2) = R(\theta, \theta/2 - \pi) = 1$ identically and yields an exact non-global interlacing critical point with equal positive student magnitudes
   $$\|\mathbf{w}_1\| = \|\mathbf{w}_2\| = \frac{h(\theta/2) + \lambda(\theta)\,h(\pi - \theta/2)}{\pi + h(\theta)}\|\mathbf{w}_1^*\| > 0$$
   and strictly asymmetric teacher norm ratio $\lambda(\theta) := -F_\theta(\theta/2)/F_\theta(\theta/2 - \pi) > 1$, certified by the exact closed-form identity
   $$F_\theta\!\left(\frac{\theta}{2}\right) + F_\theta\!\left(\frac{\theta}{2} - \pi\right) = \big(\pi - h(\theta)\big)(\pi - \theta)\sin\!\left(\frac{\theta}{2}\right)(\theta - \sin\theta) > 0 \qquad \forall \theta \in (0, \pi). \tag{4.3}$$

3. **(Certified Existence of Linearly-Independent Orthogonal and Acute Interlacing Critical Points):** Genuine non-global, non-collinear, non-antiparallel interlacing in-plane critical points exist even for **orthogonal** teachers ($\angle(\mathbf{w}_1^*, \mathbf{w}_2^*) = \pi/2$) and **acute** teachers ($\angle(\mathbf{w}_1^*, \mathbf{w}_2^*) = \pi/3$) with unequal norms:
   - *Orthogonal teacher witness ($\angle(\mathbf{w}_1^*, \mathbf{w}_2^*) = \pi/2$):* At $\theta = \pi/18$, there exists an exact critical point with $\phi_1 \in [0.1336673414, 0.1336673415] \subset (0, \pi/18)$, $\phi_2 = \phi_1 + \pi/2 \in (\pi/18, \pi)$, $\lambda \in (0.032, 0.033)$, $\|\mathbf{w}_1\|/\|\mathbf{w}_1^*\| > 0.14$, $\|\mathbf{w}_2\|/\|\mathbf{w}_1^*\| > 0.86$, and strictly positive loss $J > 0$.
   - *Acute teacher witness ($\angle(\mathbf{w}_1^*, \mathbf{w}_2^*) = \pi/3$):* At $\theta = \pi/36$, there exists an exact critical point with $\phi_1 \in [0.0729546816, 0.0729546817] \subset (0, \pi/36)$, $\phi_2 = \phi_1 + \pi/3 \in (\pi/36, \pi)$, $\lambda \in (0.014, 0.015)$, $\|\mathbf{w}_1\|/\|\mathbf{w}_1^*\| > 0.07$, $\|\mathbf{w}_2\|/\|\mathbf{w}_1^*\| > 0.93$, and strictly positive loss $J > 0$.

*Proof.*
**Part 1.** Since $\mathbf{e}_1, \mathbf{e}_2$ span $\mathbb{R}^2$ (as $\theta \in (0, \pi)$), the normal equations (1.1) hold iff their projections onto $\{\mathbf{e}_1, \mathbf{e}_2\}$ hold, i.e. iff both (1.3) and (1.4) hold with $\bar{\mathbf{w}} \in \mathbb{R}_{>0}^2$. Dividing (1.4) by $\|\mathbf{w}_1^*\| > 0$ gives $L_{12}(\theta, \phi_1) + \lambda L_{12}(\theta, \phi_2) = 0$ and $L_{21}(\theta, \phi_1) + \lambda L_{21}(\theta, \phi_2) = 0$. Since $L_{12}(\theta, \phi_1), L_{21}(\theta, \phi_1) > 0$ and $L_{12}(\theta, \phi_2), L_{21}(\theta, \phi_2) < 0$ by Theorem 1, these two equations hold simultaneously for $\lambda > 0$ iff $\lambda = -L_{12}(\theta, \phi_1)/L_{12}(\theta, \phi_2) = -L_{21}(\theta, \phi_1)/L_{21}(\theta, \phi_2)$, which is equivalent to $R(\theta, \phi_1) = R(\theta, \phi_2)$ and $\lambda = -L_{12}(\theta, \phi_1)/L_{12}(\theta, \phi_2)$.

**Part 2.** At $\phi_1 = \theta/2$ and $\phi_2 = \theta/2 - \pi$, we have $\theta - \phi_1 = \phi_1$ and $\theta - \phi_2 \equiv \phi_2 \pmod{2\pi}$, so $R(\theta, \phi_1) = R(\theta, \phi_2) = 1$. Since $M_r^{-1} \mathbf{1} = (\pi + h(\theta))^{-1} \mathbf{1}$ and the two columns of $M_r^*$ are $h(\theta/2)\mathbf{1}$ and $h(\pi - \theta/2)\mathbf{1}$, we get $\bar{\mathbf{w}} = \frac{h(\theta/2) + \lambda(\theta)h(\pi - \theta/2)}{\pi + h(\theta)}\|\mathbf{w}_1^*\|\mathbf{1} \in \mathbb{R}_{>0}^2$. To prove (4.3), note that $C_1(\theta) + C_2(\theta) = -(\pi - h(\theta))(\pi - \theta)\sin\theta$ and $C_0(\theta) = (\pi - h(\theta))(\pi + h(\theta))$. Substituting $\phi = \theta/2$ and $\phi = \theta/2 - \pi$ into (2.4) and factoring out $(\pi - h(\theta)) > 0$:
$$\frac{F_\theta(\theta/2)}{\pi - h(\theta)} = (\pi + h(\theta))\!\left(\pi - \frac{\theta}{2}\right)\sin\!\frac{\theta}{2} - (\pi - \theta)\sin\theta\,h\!\left(\frac{\theta}{2}\right),$$
$$\frac{F_\theta(\theta/2 - \pi)}{\pi - h(\theta)} = -(\pi + h(\theta))\frac{\theta}{2}\sin\!\frac{\theta}{2} - (\pi - \theta)\sin\theta\,h\!\left(\pi - \frac{\theta}{2}\right).$$
Adding these two equations and using $\sin\theta = 2\sin(\theta/2)\cos(\theta/2)$ yields
$$\frac{F_\theta(\theta/2) + F_\theta(\theta/2 - \pi)}{\pi - h(\theta)} = (\pi - \theta)\sin\!\frac{\theta}{2}\,\left[\pi + h(\theta) - 2\cos\!\frac{\theta}{2}\left(h\!\left(\frac{\theta}{2}\right) + h\!\left(\pi - \frac{\theta}{2}\right)\right)\right].$$
Now $h(t) + h(\pi - t) = (\pi - 2t)\cos t + 2\sin t$; with $t = \theta/2$, multiplying by $2\cos(\theta/2)$ gives
$$2\cos\!\frac{\theta}{2}\Big((\pi - \theta)\cos\!\frac{\theta}{2} + 2\sin\!\frac{\theta}{2}\Big) = (\pi - \theta)(1 + \cos\theta) + 2\sin\theta.$$
Subtracting from $\pi + h(\theta) = \pi + (\pi - \theta)\cos\theta + \sin\theta$ collapses identically to
$$\pi + (\pi - \theta)\cos\theta + \sin\theta - (\pi - \theta) - (\pi - \theta)\cos\theta - 2\sin\theta = \theta - \sin\theta > 0,$$
proving (4.3). Since $F_\theta(\theta/2 - \pi) < 0$ by Theorem 1, (4.3) immediately yields $\lambda(\theta) = -F_\theta(\theta/2)/F_\theta(\theta/2 - \pi) > 1$.

**Part 3.** For fixed $\theta \in (0, \pi)$ and fixed teacher angle $\Delta \in \{\pi/2, \pi/3\}$, the function $g_{\theta,\Delta}(\phi_1) := R(\theta, \phi_1) - R(\theta, \phi_1 + \Delta)$ is continuous on $(0, \theta)$ (as $\phi_1 + \Delta \in (\theta, \pi)$ avoids $\{0, \theta\}$ whenever $\theta < \Delta$ and $\theta + \Delta < \pi$). Pure-`Fraction` interval evaluation in `verify.py` certifies:
- at $\theta = \pi/18, \Delta = \pi/2$: $g_{\pi/18,\pi/2}(0.1336673414) > 0$ and $g_{\pi/18,\pi/2}(0.1336673415) < 0$;
- at $\theta = \pi/36, \Delta = \pi/3$: $g_{\pi/36,\pi/3}(0.0729546816) > 0$ and $g_{\pi/36,\pi/3}(0.0729546817) < 0$.

By the Intermediate Value Theorem, each bracket contains an exact root $\phi_1^*$ satisfying $R(\theta, \phi_1^*) = R(\theta, \phi_1^* + \Delta)$. Interval enclosure over the entire bracket certifies $\lambda > 0$, $\bar{\mathbf{w}} \in \mathbb{R}_{>0}^2$, and $J > 0$ everywhere on the bracket (hence at the exact root $\phi_1^*$). $\square$

---

## 5. Theorem 4: Certified Equal-Norm Obtuse Interlacing Witness Beyond $\alpha_\star$ and Exact $2d \times 2d$ Hessian Strict-Saddle Certification

Li, Li, Wu, and Wang (2026) proved that for equal-norm teachers ($\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\| = 1$) with teacher angle $0 < \alpha \le \alpha_\star \approx 127.521^\circ$, the only nonzero in-plane critical points are global minima, the collinear bisector saddle, and the antiparallel bisector saddle. We now certify that **beyond $\alpha_\star$**, a genuine equal-norm non-collinear, non-antiparallel interlacing critical-point witness exists, and we use the exact $2d \times 2d$ population Hessian (compare the pairwise Hessian and repeated transverse-block formulas in Arjevani & Field 2020, arXiv:2008.01805) to certify that all four constructed interlacing critical points are **strict saddle points** in every dimension $d \ge 2$.

### Lemma 5.1 (Exact $O(d-2)$-Block-Diagonal $2d \times 2d$ Population Hessian)
Let $d \ge 2$, and let $(\mathbf{w}_1, \mathbf{w}_2)$ be an in-plane configuration with $\theta = \angle(\mathbf{w}_1, \mathbf{w}_2) \in (0, \pi)$ and nonparallel student-teacher directions $\mathbf{e}_i \ne \pm\mathbf{e}_k^*$ (i.e., $\theta_i^{*k} \in (0, \pi)$ for all $i, k \in \{1, 2\}$). Choose an orthonormal basis of $\mathbb{R}^d$ whose first two vectors span the plane $\Pi$ containing $\{\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_1^*, \mathbf{w}_2^*\}$. Then the full $2d \times 2d$ population Hessian $\nabla^2 J(\mathbf{w}_1, \mathbf{w}_2)$ is unitarily block-diagonal:
$$\nabla^2 J(\mathbf{w}_1, \mathbf{w}_2) \cong H_{\mathrm{in}} \oplus \underbrace{H_{\mathrm{out}} \oplus \cdots \oplus H_{\mathrm{out}}}_{d - 2 \text{ copies}}, \tag{5.1}$$
where:
1. $H_{\mathrm{in}} = \begin{pmatrix} H_{11}^{\mathrm{in}} & H_{12}^{\mathrm{in}} \\ (H_{12}^{\mathrm{in}})^\top & H_{22}^{\mathrm{in}} \end{pmatrix} \in \mathbb{R}^{4 \times 4}$ is the in-plane Hessian with $2 \times 2$ blocks:
   $$H_{11}^{\mathrm{in}} = \frac{1}{2}I_2 + \frac{1}{\pi\|\mathbf{w}_1\|}\Big(\|\mathbf{w}_2\|\sin\theta - \|\mathbf{w}_1^*\|\sin\theta_1^{*1} - \|\mathbf{w}_2^*\|\sin\theta_1^{*2}\Big)\mathbf{e}_1^\perp (\mathbf{e}_1^\perp)^\top,$$
   $$H_{22}^{\mathrm{in}} = \frac{1}{2}I_2 + \frac{1}{\pi\|\mathbf{w}_2\|}\Big(\|\mathbf{w}_1\|\sin\theta - \|\mathbf{w}_1^*\|\sin\theta_2^{*1} - \|\mathbf{w}_2^*\|\sin\theta_2^{*2}\Big)\mathbf{e}_2^\perp (\mathbf{e}_2^\perp)^\top,$$
   $$H_{12}^{\mathrm{in}} = \frac{1}{2\pi}\left((\pi - \theta)I_2 + \frac{\mathbf{e}_2\mathbf{e}_1^\top + \mathbf{e}_1\mathbf{e}_2^\top - \cos\theta\,(\mathbf{e}_2\mathbf{e}_2^\top + \mathbf{e}_1\mathbf{e}_1^\top)}{\sin\theta}\right),$$
   with $\mathbf{e}_i^\perp$ a unit vector in $\Pi$ orthogonal to $\mathbf{e}_i$.
2. $H_{\mathrm{out}} \in \mathbb{R}^{2 \times 2}$ is the identical out-of-plane Hessian block along each orthogonal coordinate $z \in \Pi^\perp$:
   $$H_{\mathrm{out}} = \begin{pmatrix} \frac{1}{2} + \frac{\|\mathbf{w}_2\|\sin\theta - \|\mathbf{w}_1^*\|\sin\theta_1^{*1} - \|\mathbf{w}_2^*\|\sin\theta_1^{*2}}{2\pi\|\mathbf{w}_1\|} & \frac{\pi - \theta}{2\pi} \\[6pt] \frac{\pi - \theta}{2\pi} & \frac{1}{2} + \frac{\|\mathbf{w}_1\|\sin\theta - \|\mathbf{w}_1^*\|\sin\theta_2^{*1} - \|\mathbf{w}_2^*\|\sin\theta_2^{*2}}{2\pi\|\mathbf{w}_2\|} \end{pmatrix}. \tag{5.2}$$

*Proof.* Recall $J(\mathbf{w}_1, \mathbf{w}_2) = \frac{1}{4}\|\mathbf{w}_1\|^2 + \frac{1}{4}\|\mathbf{w}_2\|^2 + \Phi(\mathbf{w}_1, \mathbf{w}_2) - \sum_{i,k=1}^2 \Phi(\mathbf{w}_i, \mathbf{w}_k^*) + \mathrm{const}$. For any non-collinear pair $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ with unit vectors $\mathbf{e}_u, \mathbf{e}_v$, $c = \mathbf{e}_u^\top \mathbf{e}_v = \cos\vartheta$, $s = \sin\vartheta > 0$, and unit in-plane normal $\mathbf{n}_u := (\mathbf{e}_v - c\mathbf{e}_u)/s$, we have $\nabla_{\mathbf{u}} \vartheta = -\frac{1}{\|\mathbf{u}\|}\mathbf{n}_u$ and $\nabla_{\mathbf{u}} \mathbf{e}_u = \frac{1}{\|\mathbf{u}\|}(I_d - \mathbf{e}_u\mathbf{e}_u^\top)$. Differentiating $\nabla_{\mathbf{u}}\Phi(\mathbf{u}, \mathbf{v}) = \frac{\|\mathbf{v}\|}{2\pi}\big((\pi - \vartheta)\mathbf{e}_v + s\,\mathbf{e}_u\big)$ with respect to $\mathbf{u}$ gives:
$$\nabla_{\mathbf{u}\mathbf{u}}^2 \Phi(\mathbf{u}, \mathbf{v}) = \frac{\|\mathbf{v}\|}{2\pi\|\mathbf{u}\|}\Big(\mathbf{e}_v\mathbf{n}_u^\top - c\,\mathbf{e}_u\mathbf{n}_u^\top + s(I_d - \mathbf{e}_u\mathbf{e}_u^\top)\Big) = \frac{\|\mathbf{v}\|\,s}{2\pi\|\mathbf{u}\|}\Big(\mathbf{n}_u\mathbf{n}_u^\top + (I_d - \mathbf{e}_u\mathbf{e}_u^\top)\Big),$$
since $\mathbf{e}_v - c\mathbf{e}_u = s\,\mathbf{n}_u$. Notice that on the 2D plane $\Pi$, $I_\Pi - \mathbf{e}_u\mathbf{e}_u^\top = \mathbf{n}_u\mathbf{n}_u^\top = \mathbf{e}_u^\perp(\mathbf{e}_u^\perp)^\top$, contributing factor $2s/(2\pi) = s/\pi$, while on $\Pi^\perp$, $\mathbf{n}_u^\top z = \mathbf{e}_u^\top z = 0$, contributing factor $s/(2\pi)\,I_{\Pi^\perp}$ with zero cross-coupling between $\Pi$ and $\Pi^\perp$! Similarly, differentiating with respect to $\mathbf{v}$ (using $\nabla_{\mathbf{v}} \vartheta = -\frac{1}{\|\mathbf{v}\| s}(\mathbf{e}_u - c\mathbf{e}_v)$ and $\nabla_{\mathbf{v}}(\|\mathbf{v}\| s) = s\mathbf{e}_v - \frac{c}{s}(\mathbf{e}_u - c\mathbf{e}_v) = \frac{1}{s}(\mathbf{e}_v - c\mathbf{e}_u)$) gives:
$$\nabla_{\mathbf{u}\mathbf{v}}^2 \Phi(\mathbf{u}, \mathbf{v}) = \frac{1}{2\pi}\left((\pi - \vartheta)I_d + \frac{\mathbf{e}_v\mathbf{e}_u^\top + \mathbf{e}_u\mathbf{e}_v^\top - c(\mathbf{e}_v\mathbf{e}_v^\top + \mathbf{e}_u\mathbf{e}_u^\top)}{s}\right),$$
which acts as $H_{12}^{\mathrm{in}}$ on $\Pi$, as $\frac{\pi - \vartheta}{2\pi}I_{\Pi^\perp}$ on $\Pi^\perp$, and has zero cross-terms between $\Pi$ and $\Pi^\perp$. Summing over the terms of $J$ yields (5.1)–(5.2). $\square$

### Theorem 4 (Certified Equal-Norm Obtuse Interlacing Witness Beyond $\alpha_\star$ & Strict-Saddle Certification)
1. **(Certified Equal-Norm Obtuse Interlacing Critical Point Beyond $\alpha_\star$):** For equal-norm teachers $\|\mathbf{w}_1^*\| = \|\mathbf{w}_2^*\| = 1$ and student cone angle $\theta = \pi/2$, there exists an exact non-global, non-collinear, non-antiparallel interlacing in-plane critical point $(\mathbf{w}_1, \mathbf{w}_2)$ with
   $$\phi_1^\dagger \in (0.45219059, 0.45219062) \subset (0, \pi/2), \qquad \phi_2^\dagger \in (-2.27268760, -2.27268756) \subset (-\pi, 0),$$
   teacher angle $\alpha^\dagger = \phi_1^\dagger - \phi_2^\dagger \in (2.724878, 2.724879)\,\mathrm{rad} \approx 156.124^\circ \in (\alpha_\star, \pi)$ (where $\alpha_\star \in (2.2256696, 2.2256698)\,\mathrm{rad} \approx 127.521^\circ$), positive student magnitudes $\|\mathbf{w}_1\| > 0.86$, $\|\mathbf{w}_2\| > 0.32$, and strictly positive loss $J > 0.20$.
2. **(Strict-Saddle Certification Across All Dimensions $d \ge 2$):** Every one of the four interlacing critical points constructed in Theorems 3 and 4 is a **strict saddle point** of $J$ in every dimension $d \ge 2$ (never a spurious local minimum), certified by exact rational test vectors $\mathbf{v}_{\mathrm{in}} \in \mathbb{Q}^4$ (and $\mathbf{v}_{\mathrm{out}} \in \mathbb{Q}^2$) yielding strictly negative Rayleigh quotients across the entire certified enclosures:
   - Equal-norm obtuse witness ($\theta = \pi/2$, $\alpha^\dagger \approx 156.124^\circ$): $\mathbf{v}_{\mathrm{in}}^\top H_{\mathrm{in}} \mathbf{v}_{\mathrm{in}} < -0.3$ (for $d \ge 2$) AND $\mathbf{v}_{\mathrm{out}}^\top H_{\mathrm{out}} \mathbf{v}_{\mathrm{out}} < -0.009$ (for $d \ge 3$).
   - Orthogonal unequal-norm witness ($\theta = \pi/18$, $\alpha = \pi/2$): $\mathbf{v}_{\mathrm{in}}^\top H_{\mathrm{in}} \mathbf{v}_{\mathrm{in}} < -6 \times 10^{-5}$.
   - Acute unequal-norm witness ($\theta = \pi/36$, $\alpha = \pi/3$): $\mathbf{v}_{\mathrm{in}}^\top H_{\mathrm{in}} \mathbf{v}_{\mathrm{in}} < -8 \times 10^{-6}$.
   - Opposite-bisector witness ($\theta = \pi/2$, $\alpha = \pi$): $\mathbf{v}_{\mathrm{in}}^\top H_{\mathrm{in}} \mathbf{v}_{\mathrm{in}} < -1/4$.

*Proof.*
**Part 1 (Preconditioned Poincaré–Miranda Proof).** Fix $\theta = \pi/2$ and define the $C^1$ map $\Phi: (0, \pi/2) \times (-\pi, 0) \to \mathbb{R}^2$ by
$$\Phi(\phi_1, \phi_2) := \Big(L_{12}(\pi/2, \phi_1) + L_{12}(\pi/2, \phi_2),\;\; L_{21}(\pi/2, \phi_1) + L_{21}(\pi/2, \phi_2)\Big).$$
By Theorem 3(1), a zero $(\phi_1^\dagger, \phi_2^\dagger)$ of $\Phi$ with $M_r^{-1} M_r^* \mathbf{1} \in \mathbb{R}_{>0}^2$ is an exact equal-norm ($\lambda = 1$) interlacing critical point. Let $\mathbf{p}_0 = (452190602416/10^{12},\, -2272687580815/10^{12})^\top$, radius $r = 10^{-8}$, and exact nonsingular rational preconditioning matrix
$$A := \begin{pmatrix} 486627/10^6 & 634679/10^6 \\ -659024/10^6 & 506178/10^6 \end{pmatrix}, \qquad \det A > 0.$$
Define $\widetilde{\Phi}: [-1, 1]^2 \to \mathbb{R}^2$ by $\widetilde{\Phi}(u_1, u_2) := \Phi(\mathbf{p}_0 + r A (u_1, u_2)^\top)$. Pure-`Fraction` interval evaluation across 8 uniform subintervals per edge of $[-1, 1]^2$ in `verify.py` rigorously certifies:
$$\widetilde{\Phi}_1(-1, u_2) < 0 < \widetilde{\Phi}_1(+1, u_2) \quad \forall u_2 \in [-1, 1], \qquad \widetilde{\Phi}_2(u_1, -1) < 0 < \widetilde{\Phi}_2(u_1, +1) \quad \forall u_1 \in [-1, 1].$$
By the **Poincaré–Miranda Theorem**, there exists $(\bar{u}_1, \bar{u}_2) \in (-1, 1)^2$ with $\widetilde{\Phi}(\bar{u}_1, \bar{u}_2) = (0, 0)$, giving an exact root $(\phi_1^\dagger, \phi_2^\dagger) = \mathbf{p}_0 + r A(\bar{u}_1, \bar{u}_2)^\top$ inside the certified box $\mathbf{p}_0 + r A([-1, 1]^2)$. Pure-`Fraction` interval evaluation over the entire box certifies $\phi_1^\dagger \in (0, \pi/2)$, $\phi_2^\dagger \in (-\pi, 0)$, $\alpha^\dagger = \phi_1^\dagger - \phi_2^\dagger > \alpha_\star$ (with $\alpha_\star/2$ bracketed in $(1.1128348, 1.1128349)$ via IVT on $\sin t - (\pi - t)\cos t$), $\|\mathbf{w}_1\| > 0.86$, $\|\mathbf{w}_2\| > 0.32$, $\nabla J \ni 0$, and $J > 0.20$.

**Part 2.** By Lemma 5.1, since the full $2d \times 2d$ Hessian splits orthogonally as $H_{\mathrm{in}} \oplus H_{\mathrm{out}}^{\oplus(d-2)}$, exhibiting a single vector $\mathbf{v}_{\mathrm{in}} \in \mathbb{Q}^4$ with $\mathbf{v}_{\mathrm{in}}^\top H_{\mathrm{in}} \mathbf{v}_{\mathrm{in}} < 0$ guarantees $\lambda_{\min}(\nabla^2 J) < 0$ in every dimension $d \ge 2$ (and $\mathbf{v}_{\mathrm{out}}^\top H_{\mathrm{out}} \mathbf{v}_{\mathrm{out}} < 0$ additionally guarantees negative out-of-plane curvature for $d \ge 3$). `verify.py` evaluates $\mathbf{v}_{\mathrm{in}}^\top H_{\mathrm{in}} \mathbf{v}_{\mathrm{in}}$ (and $\mathbf{v}_{\mathrm{out}}^\top H_{\mathrm{out}} \mathbf{v}_{\mathrm{out}}$) via pure-`Fraction` interval arithmetic across the entire certified enclosure of each of the four witnesses, proving every listed strict upper bound. $\square$

---

## 6. Honest Scope Caveats and Open Directions

1. **Global Absence of Spurious Local Minima for Arbitrary Unequal Teacher Norms ($K = 2$):** Theorem 4 certifies that all four representative interlacing critical points (opposite-bisector, orthogonal unequal-norm, acute unequal-norm, and equal-norm obtuse) are strict saddles with $\lambda_{\min}(H_{\mathrm{in}}) < 0$, and numerical scans across the interlacing locus similarly found negative in-plane curvature everywhere tested. However, a global analytic proof that **every** interlacing critical point for arbitrary unequal teacher norms $(\lambda \ne 1)$ and arbitrary $\alpha \in (0, \pi)$ has a negative Hessian eigenvalue (ruling out any spurious local minimum anywhere in the $K=2$ unequal-norm landscape) remains open.
2. **Global Continuation / Uniqueness of the Equal-Norm Obtuse Interlacing Locus ($\alpha \in (\alpha_\star, \pi)$):** Theorem 4 rigorously certifies an isolated equal-norm interlacing critical-point witness at $\theta = \pi/2$ ($\alpha^\dagger \approx 156.124^\circ$), and numerical continuation suggests a smooth branch bifurcating from the antiparallel bisector saddle at $\alpha = \alpha_\star$ and extending across $\alpha \in (\alpha_\star, \pi)$. Proving global continuation and uniqueness of this locus for every $\alpha \in (\alpha_\star, \pi)$ is left for future work.
3. **Higher Widths ($K \ge 3$):** Conjecture 1 of Tian (2017) and our dual sign-matching proof are specific to $K = 2$ (two neurons spanning a 2D cone in $\Pi_*$). Extending exact sign characterizations of $L_{jj'}$ to $K \ge 3$ simplicial cones is an interesting open direction.
4. **Input Distribution:** Following Tian (2017), all results hold for centered spherical Gaussian inputs $\mathbf{x} \sim \mathcal{N}(0, I_d)$ — and by spherical symmetry, up to a positive scale factor, for any **rotationally invariant** distribution on $\mathbb{R}^d$ with positive finite radial second moment. Merely assuming a centered isotropic distribution is insufficient: for example, uniform mass on $\{\pm\sqrt{2}\mathbf{e}_1, \pm\sqrt{2}\mathbf{e}_2\}$ is centered and isotropic ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = I_2$), yet gives $\Phi(\mathbf{e}_1, \mathbf{e}_2) = 0 \ne \frac{1}{2\pi}$.

---

## 7. Reproducibility and Exact Machine Verification

The companion verifier `verify.py` is a standalone, zero-dependency Python 3 standard-library script (`fractions.Fraction`, `sys` only; zero `float`/`complex` literals or calls; zero `assert` statements; runs identically under `python3 -I -O verify.py`). It executes **707 exact rational interval checks** covering:
- Machin's $\pi$ enclosure (23+ digits), exact alternating-series `sin`/`cos` enclosures, strict monotonicity of $h$, and 8 negative/seam-crossing controls (including `psi_th` seam-splitting at $0$ and jump-seam rejection at $\pi/2$);
- Theorem 1: $\Delta_0(\theta) > 0$, $F_\theta'(0) > 0$, $F_\theta'(\theta) < -\pi(\pi - \theta)(\sin\theta - \theta\cos\theta) < 0$ across 15 angles including $\pi/100$ and $99\pi/100$; complete $11 \times 24$ grid certification of Conjecture 1 for both $L_{12}$ and $L_{21}$ and consistency with Eq. (14); certified sign-matching witness $\Psi_{\pi/2}(x) D_\phi(x)$ across Blocks A, B, C; and certified counterexample to Tian's Supplementary Eq. (45) at $(\pi/2, -\pi/3)$;
- Theorem 2: non-criticality across all 3 forbidden unequal-norm regimes; full 2D normal-equation consistency checks of both positive-cone and negative-cone collinear counterexamples to literal "$\mathbf{w}_1 \ne \mathbf{w}_2$"; unequal-norm collinear IVT witness and obtuse multi-root witness; and exact antiparallel bisector witnesses at $\alpha \in \{\pi/3, \pi/2, 2\pi/3\}$;
- Theorem 3: exact opposite-bisector identity (4.3) and $\lambda(\theta) > 1$ across 8 angles plus $\nabla J \ni 0$ consistency, $J > 0$, and strict saddle at $\theta = \pi/2$; certified IVT existence, positive student norms, $J > 0$, and strict saddle curvature for orthogonal ($\theta = \pi/18$) and acute ($\theta = \pi/36$) unequal-norm interlacing witnesses;
- Theorem 4: certified $\alpha_\star$ bracket; preconditioned 2D Poincaré–Miranda proof using 8 subdivisions per face (16 paired face-sign checks across the 4 edges of $[-1, 1]^2$) certifying the equal-norm obtuse interlacing witness at $\theta = \pi/2$ ($\alpha^\dagger \approx 156.124^\circ > \alpha_\star$); full 4D gradient enclosure consistency containing $0$; $J > 0.2$; and strict negative curvature for both $H_{\mathrm{in}}$ and $H_{\mathrm{out}}$.
