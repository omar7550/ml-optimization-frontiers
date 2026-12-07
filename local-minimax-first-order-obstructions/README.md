# Spectral Obstructions, Exact Degenerate Barriers, and Local Optimality Taxonomy for First-Order Minimax Optimization

Complete self-contained mathematical proofs (`proof.pdf`), prior-art attribution (`prior-art.json`), and a standalone zero-float pure-rational Python verification suite (`verify.py`) addressing the open problem of Jiseok Chae, Kyuwon Kim, and Donghwan Kim:

> *"Open Problem: Is There a First-Order Method that Only Converges to Local Minimax Optima?"*
> Proceedings of Thirty Sixth Conference on Learning Theory (COLT 2023), PMLR 195:5957–5964.

## Main Results

1. **Theorem 1A & Corollary 1A.1 (Universal Rational $\tau$-Isospectral Indistinguishability over $\mathbb{Q}(\tau)$):** For every fixed timescale ratio $\tau \in (0, \infty)$ and smoothness budget $L > 0$, explicit $L$-smooth $2 \times 2$ quadratic games $f_1$ (strict global Nash and minimax) and $f_2$ (strict global maximin with $\nabla_{yy}^2 f_2 > 0$) have similar scaled saddle Jacobians $H_\tau(f_2) = P(\tau) H_\tau(f_1) P(\tau)^{-1}$ over $\mathbb{Q}(\tau)$ with $\det P(\tau) = \tau^2 + \tau + 1 > 0$. Thus no autonomous fixed-timescale operator-function method $\mathcal{T}(H_\tau)$ (simultaneous $\tau$-GDA, $\tau$-EG, $\beta$-EG, $\tau$-OGDA, momentum, proximal point, fixed-coefficient Runge–Kutta / linear multi-step) can converge to $f_1$ without converging on full quadratic trajectories at the exact same exponential rate to the strict maximin point of $f_2$. Corollary 1A.1 proves the matching trace-invariance lower bound $\|M_2\|_2 / \nabla_{yy}^2 f_2 > \tau$ and constructs an optimal $\Theta(\tau)$-conditioned companion pair.
2. **Theorem 1B (Universal Continuity / Boundary Obstruction):** For any autonomous fixed-parameter method with continuous linearization $T(M)$ on $\mathcal{Q}_L$: (i) strict linear stability (exponential attraction) on any bilinear game $f_0(x, y) = cxy$ ($0 < c < L$) forces an open ball of $L$-smooth strict global maximin attractors; (ii) along $\operatorname{diag}(a, t)$, no method achieves both strict boundary stability (or uniform contraction across $\mathrm{SLM}_L$) and avoidance of strict non-minimax points $t > 0$.
3. **Theorem 1C (Explicit Closed-Form Spurious Maximin Attractors):** Exact Schur–Cohn proofs of $L$-smooth strict global maximin attractors across Alternating $\tau$-GDA (both update orders, $O(L/\tau)$), Kim–Kim `Alt2-EG-FTS` (witness $b = \frac{\eta L^2}{16\sqrt{\tau}}$, expanding by $\Theta(\sqrt{\tau})$ at fixed normalized step size $\eta L = \Theta(1)$ relative to $\tau$-GDA's $O(L/\tau)$ ceiling), Consensus Optimization, fixed-weight Symplectic Gradient Adjustment, and simultaneous $\tau$-EG / $\tau$-OGDA.
4. **Theorems 2A & 2B (Exact All-$(\eta, \tau)$ Degenerate Barriers & Critical Thresholds):** On the canonical $L$-smooth degenerate calm local minimax family $f_{a,c,L}(x, y_1, y_2) = -\frac{a}{2} x^2 + c x y_1 - \frac{L}{2} y_2^2$ ($s_0 = a/(2c^2)$):
   - Unequal-stepsize simultaneous $\beta$-EG satisfies an exact $\epsilon$-quadratic determinant identity (with $\epsilon^3$-cancellation), yielding the exact all-$(\eta, \tau)$ barrier $s_0 < \frac{2\beta - 1}{2\beta L} \uparrow \frac{1}{L}$, exact closed-form critical threshold $\tau_\beta^\star(\eta)$, strict separation of $\beta = 4$ over $\beta = 1$, and a strict beyond-$1/L$ separation witness ($L = \frac{5}{2}, s_0 = \frac{1}{2} > \frac{2}{5}$) stabilized by `Alt2-EG-FTS`.
   - Two-timescale Optimistic GDA ($\tau$-OGDA) has exact necessary-and-sufficient barrier $s_0 < \frac{1}{3L}$ (certified via the exact Cohn–Jury factorization $-(r - 2)^2(r + 3)/r^2 \le 0$) and exact critical threshold $\tau_{\mathrm{OGDA}}^\star(\eta) = \frac{\eta^2 c^2(3\eta c^2 - 2a)}{\eta c^2 - a}$, explicitly separating $\tau$-EG from $\tau$-OGDA on the integer game $a = 1, c = 2, L = 3$.
5. **Theorems 3A–3C (Resolution of COLT 2023 §2.2.2 Local Optimality Taxonomy):** Establishes exact quadratic characterizations, the strict $C^\infty$ hierarchy $\mathrm{SLM} \subsetneq \mathrm{LRM} \subsetneq \mathrm{CLM} \subsetneq \mathrm{LM}$ (including automatic calmness $\mathrm{LRM} \subseteq \mathrm{CLM}$, the globally-concave-in-$y$, separately coercive, unique strict global minimax refutation $f_{\mathrm{glob}}(x, y) = -\frac{1}{2}x^2 + x^4 + xy - \frac{1}{4}y^4$ of LRM, and the globally minimax separation $f_{\mathrm{nc}}(x, y) = -x^2 + x^4 + 2xy^3 - y^8$), and the player-separated coordinate-invariance dichotomy: LRM fails under the unimodular shear $Q = \left(\begin{smallmatrix} 1 & 0 \\ 1 & 1 \end{smallmatrix}\right) \in \mathrm{SL}_2(\mathbb{Z})$ with exact linear invariance group $\mathbb{R}_{>0} \cdot O(d_y)$, whereas LM, CLM, and $S_{\mathrm{res}} \succeq 0$ are invariant under all player-separated local $C^1$-diffeomorphisms / $\mathrm{GL}_{d_x} \times \mathrm{GL}_{d_y}$.

## Verification

Requires only Python 3 standard library (zero third-party dependencies, zero floating-point arithmetic):

```bash
./verify.sh
```

This runs `python3 -B -I -O -W error verify.py`, certifying **594 / 594** exact checks across 7 registered sections (symbolic multivariate polynomial identities over $\mathbb{Q}[\cdot]$, rational witnesses, AST hygiene self-audit, strict JSON parsing, and fail-closed negative controls).

## License

MIT — see [LICENSE](LICENSE).
