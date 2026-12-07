# Exact Rényi–Pinsker Phase Transitions and Sixth-Order Rational Lower Bounds: Complete Resolution of Gilardoni's Open Questions

This repository contains a self-contained mathematical proof ([`proof.pdf`](proof.pdf)), a pure-stdlib exact rational machine verifier ([`verify.py`](verify.py)), and a literature record ([`prior-art.json`](prior-art.json)) resolving all three open problems of **Gustavo L. Gilardoni** (*IEEE Trans. Inf. Theory* **56**(11):5377–5386, 2010, `doi:10.1109/TIT.2010.2068710`; preprint `arXiv:cs/0603097v2`, 2006) — Remark 2 and Section 5 Conjectures (`ineq.log.6` and `eqn.surplus`) — and determining the complete three-phase classification of the optimal Rényi–Pinsker constant $c(\alpha) := \inf_{P \neq Q} D_\alpha(P \| Q) / V(P, Q)^2$ across all orders $\alpha \in (0, \infty]$.

## Main Results

1. **Theorem 1 (Exact Critical Rényi–Pinsker Threshold $\alpha_1^\star = \frac{5 + 3\sqrt{5}}{10}$):**
   For positive finite orders $\alpha \in (0, \infty)$, the generalized Rényi–Pinsker inequality $D_\alpha(P \| Q) \ge \frac{\alpha}{2} V(P, Q)^2$ holds for all probability measures $P, Q$ **if and only if** $0 < \alpha \le \alpha_1^\star = \frac{5 + 3\sqrt{5}}{10} \approx 1.17082039$. Proved via a pure-rational log-derivative reduction and an exact bivariate rational Bernstein positivity certificate on $\alpha \in [1, \frac{6}{5}]$, yielding the uniform sixth-order power-divergence bound $D_{(1-\alpha)}(P, Q) \ge \frac{1}{2} V^2 + \frac{2 - \alpha(\alpha-1)}{72} V^4 + \frac{1}{600} V^6$ and the exact critical expansion $L_{\alpha_1^\star}(v) = \frac{\alpha_1^\star}{2} v^2 + \frac{\alpha_1^\star}{375} v^6 + O(v^8)$.
2. **Theorem 2 (Exact Parametric Rényi–TV Curve & Complete Three-Phase Classification of $c(\alpha)$):**
   Establishes an exact elementary closed-form parametrization of the interior optimal Rényi–TV curve for $\alpha \in (1, \infty)$ in terms of $s = r_2 / r_1 \in (1, \infty)$ (inverting $s = s(t)$ remaining implicit), and classifies $c(\alpha)$ across $(0, \infty]$ via $\alpha_1^\star$ and $\alpha_2^\star := 1/t_\star \approx 1.39795255$ (where $2\log(1 - t_\star) + \frac{t_\star}{1 - t_\star} = 0$):
   - **Phase I ($0 < \alpha \le \alpha_1^\star$):** $c(\alpha) = \frac{\alpha}{2}$ (unattained as $V \to 0$).
   - **Phase II ($\alpha_1^\star < \alpha < \alpha_2^\star$):** $c(\alpha) < \min(\frac{\alpha}{2}, c_\infty)$ strictly, attained at an interior binary pair.
   - **Phase III ($\alpha_2^\star \le \alpha \le \infty$):** universal saturation $c(\alpha) \equiv c_\infty = \frac{1}{8 t_\star(1 - t_\star)} \approx 0.61385187$ ($+22.77\%$ over $\frac{1}{2}$, extending the $\alpha \ge 2$ saturation implied by Sason 2015 all the way down to the sharp onset $\alpha_2^\star$). For $P \neq Q$, equality holds on general probability spaces iff $P = Q(\cdot \mid A)$ with $Q(A) = 1 - t_\star$ (unique up to relabeling on a 2-point space).
3. **Theorem 3 (Resolution of Conjecture `ineq.log.6`):**
   Proves Gilardoni's sixth-order rational bound for $u - 1 - \log u$ on all $u > 0$ via the exact derivative factorization $h'(u) = \frac{(u-1)^7 Q_6(u)}{u A(u)^2 B(u)^4 C(u)^6}$ with all seven rational coefficients of $Q_6(u)$ strictly positive.
4. **Theorem 4 (Resolution of Conjecture `eqn.surplus` & General Weight-Mismatch Bound):**
   Proves the global non-asymptotic bound $J_{c_2, a_2; c_4, a_4}(P, Q) \ge c_2 V^2 + c_4 V^4 + \frac{6 c_2 c_4 (a_2 - a_4)^2}{c_2 + 6 c_4 V^2} V^6$ and exact eighth-order asymptotics, giving $c_6 = \frac{2}{6075} = \frac{1}{270} - \frac{41}{12150}$ and $c_8 = -\frac{266}{2460375} < 0$ (disproving the uncorrected sixth-order polynomial bound while yielding the denominator-free global eighth-order bound $J \ge \frac{1}{2} V^2 + \frac{1}{36} V^4 + \frac{2}{6075} V^6 - \frac{2}{18225} V^8$), and combining with Theorem 3 to recover the sixth-order KL constant $\frac{1}{270}$ via Gilardoni's decomposition.

## Reproducing All Checks

Requires only Python 3.10+ standard library (zero third-party packages, zero floats, zero `assert` statements):

```bash
./verify.sh
```

Expected output ends with:

```text
ALL CHECKS PASSED: 621 passed, 0 failed.
```

## License

MIT License (see [`LICENSE`](LICENSE)).
