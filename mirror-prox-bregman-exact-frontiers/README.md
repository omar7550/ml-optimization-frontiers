# Exact Bregman-vs-Euclidean Frontiers, Curvature Obstructions, Contraction Laws, and Entropic Matrix-Game Phase Diagrams for Mirror-Prox and Optimistic Mirror Descent

Self-contained mathematical proofs and a zero-float exact rational / $\mathbb{Q}(\sqrt{3}, i)$ verification suite for Mirror-Prox (Nemirovski, *SIOPT* 2004) and Optimistic Mirror Descent / Popov Mirror-Prox (Popov 1980; Rakhlin & Sridharan, *NeurIPS* 2013).

## Main Results (see [proof.pdf](proof.pdf))

1. **Theorem 1 (Asymmetric Bregman-vs-Euclidean Step-Size Frontiers):**
   - Exact asymmetric constrained Bregman OMD lifted Lyapunov with optimal dual multiplier $\alpha^* = \lambda^* = \frac{\tau}{2 - \tau}$ ($\tau = \gamma_2 / \gamma_1 \in (0, 1]$), establishing the uniform ergodic $O(1/N)$ certificate across $0 < \gamma_2 \le \gamma_1 \le \frac{1}{2L}$ (sharp for the lifted SOS relaxation).
   - Separation of the closed Euclidean 1-step Fejér overshooting lens $\mathcal{R}_{\mathrm{EG}}^{\mathrm{Eucl}} = \{0 < \gamma_1 L \le 1,\; 0 < \gamma_2 \le \frac{2\gamma_1}{1 + \gamma_1^2 L^2}\}$ ($d \ge 2$) from its open last-iterate interior (with explicit boundary non-convergence witnesses).
   - Universal non-Euclidean Bregman shrinkage obstruction: for *every* overshooting pair $\gamma_2 > \gamma_1 > 0$ (even arbitrarily deep inside $\mathrm{int}(\mathcal{R}_{\mathrm{EG}}^{\mathrm{Eucl}})$), a $1$-strongly convex $C^1$ potential with $M > \max\{1, \gamma_1^2 / (\gamma_2 - \gamma_1)^2\}$ strictly expands $D_h(z^*, z_1) > D_h(z^*, z_0)$ in one step.
2. **Theorem 2 (Third-Order Curvature Drift Law, Residual Non-Monotonicity, and Restoration):**
   - Exact mirror-flow tensor drift law $\frac{d}{dt} R_{\mathrm{loc}}(z) = -2\langle \nabla F(z) v, v \rangle + D^3 h(z)[v, v, v]$ and $C^4$/locally-$C^{1,1}$ Bregman step-length expansion $D_h(\tilde{z}_1, z_1) - D_h(\tilde{z}_0, z_0) = \frac{\gamma^3}{2}\frac{d}{dt} R_{\mathrm{loc}}(z_0) + O(\gamma^4)$ ($o(\gamma^3)$ under mere differentiability).
   - Fixed $C^\infty$ $1$-strongly convex polynomial witness $h(x, y) = \frac{1}{2}(x^2 + y^2) + \frac{1}{4} x^4$ at $z_0 = (1, 2)$ simultaneously strictly increasing $\|F(z_1)\|_2^2$, $R_{\mathrm{loc}}(z_1)$, and $D_h(\tilde{z}_1, z_1)$ for all sufficiently small $\gamma > 0$ (exact derivatives $3, \frac{3}{4}, \frac{3}{8}$ and exact rational brackets), concrete rational-iterate witnesses, and exact entropic Matching Pennies drift $\frac{48}{625} > 0$ at $(\frac{3}{5}, \frac{4}{5})$.
   - Exact restoration under vanishing third-order curvature ($D^3 h \equiv 0$, unconstrained weighted quadratic $h$ via rank-1 $3\times 3$ `LDL^T`) and along continuous interior mirror flow inside the $M$-self-concordant Dikin-residual ball $0 < R_{\mathrm{loc}}(z) < \mu^2 / M^2$.
3. **Theorem 3 (Relative-Strong-Monotonicity Contraction Bounds & Zero-Gap Mahalanobis Baseline):**
   - Closed-form interior-prox Legendre Bregman 1-step Mirror-Prox contraction upper bound $\rho_{\mathrm{MP}}^{\mathrm{Breg}}(\gamma; \mu, L) = \frac{1 - \gamma^2 L^2 + \gamma^3 L^2 \mu}{1 + \gamma \mu - \gamma^2 L^2}$ for $0 < \gamma L < 1$ (quartic optimal step equation $2x^3 = \kappa(1 - x^2)^2$) and lifted 2-step Bregman OMD contraction bound for $0 < \gamma L < \frac{1}{2}$.
   - Self-contained exact 2-multiplier rank-2 `LDL^T` Mahalanobis-EG contraction baseline matched with zero gap by a 1D piecewise-linear gradient operator ($\gamma_{\mathrm{EG}}^* = \frac{1}{L + \sqrt{\mu L}}$), plus exact divergence transition past $\gamma L = 1$.
4. **Theorem 4 (Exact Entropic Mirror-Prox & OMWU Matrix-Game Phase Diagram):**
   - For Matching Pennies EMP: global full-support interior convergence for all $0 < \gamma \le 1$, exact 1:4 resonance at $\gamma = 1$, and an explicit analytic period-4 limit cycle $(R, 0) \to (0, R) \to (-R, 0) \to (0, -R)$ ($R = \gamma\tanh(R)$) proved strictly locally asymptotically stable for **every** $\gamma > 1$.
   - For Matching Pennies OMWU: exact degree-4 Jury factorization $c_0 - c_2 = u(1 - 3u)(1 + u)^2$, exact 1:6 resonance factorization at $\gamma = \frac{1}{\sqrt{3}}$, and exact $\mathbb{Q}(\sqrt{3}, i)$ center-manifold normal form proving nonlinear local asymptotic stability at $\gamma = \frac{1}{\sqrt{3}}$ with radial cubic Lyapunov coefficient $-\frac{3}{8} < 0$.
   - Exact critical Schur thresholds $\gamma_{\mathrm{crit}}^{\mathrm{EMP}}(A) = \frac{1}{\omega_A}$ and $\gamma_{\mathrm{crit}}^{\mathrm{OMWU}}(A) = \frac{1}{\sqrt{3}\omega_A}$ for completely mixed $2\times 2$ games and $3\times 3$ Rock-Paper-Scissors (where $\gamma_{\mathrm{crit}}^{\mathrm{OMWU}}(\mathrm{RPS}) = 1 \in \mathbb{Z}$).

## Reproducing Verification

Requires Python 3 (standard library only; zero external dependencies, zero floats, `-O`-safe):

```bash
./verify.sh
```

Expected result: `998` exact zero-float checks passing across all 5 sections (`171, 118, 517, 93, 99`) with exit code `0`.

## Files

- [proof.pdf](proof.pdf) — Complete definitions, theorem statements, and proofs.
- [verify.py](verify.py) — Zero-float exact rational and $\mathbb{Q}(\sqrt{3}, i)$ verification suite.
- [prior-art.json](prior-art.json) — Structured literature positioning and primary citations.
- [verify.sh](verify.sh) — Reproducible verification entry point.
- [LICENSE](LICENSE) — MIT License.
