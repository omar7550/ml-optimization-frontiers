#!/usr/bin/env python3
"""
Exact rational, zero-float, -O-safe verification suite for the complete
resolution of the IGA Failure of Inertia Conjecture of Dragomir, Taylor,
d'Aspremont, and Bolte (Mathematical Programming, 194(1-2):41-83, 2022;
arXiv:1911.08510v3).

Verifies:
  1. Theorem 1 (Complete Dichotomy & Exact Worst-Case Rates in Finite Regimes):
     - Exact nonnegative algebraic upper-bound identities (Case I and Case II)
       for general normalization alpha * D_h(x_*, x_0) + beta * (f(x_0) - f_*).
     - Exact 1D C^1 piecewise-quadratic strictly convex supercoercive lower-bound
       witnesses (Witness 1 and Witness 2) attaining both branches of the exact
       maximum formula over B_L(R).
  2. Theorem 2 (Unboundedness in All Violating Regimes):
     - Part (a): Failure of (F1) (exists k_0 with lambda * t_{k_0} > 1/L),
       including canonical lambda = 1/L with any t_{k_0} > 1: explicit 1D C^1
       piecewise-quadratic family (f_eps, h_eps) in B_L(R) with O(1/eps) blowup.
     - Part (b): Failure of (F2) (exists k_0 <= N-2 with t_{k_0} > 1 and
       t_{k_0+1} > 1, for ANY lambda > 0): explicit 2D strict smooth-interpolable
       datasets verified across all O(|I|^2) pairs against both Corollary 2 of
       Dragomir et al. (2022) and the exact (mu, L_Euc) smooth strongly-convex
       interpolation inequalities of Taylor-Hendrickx-Glineur (2017) for f and
       d = L*h - f, achieving linear blowup in M -> +infinity with constant
       initial denominator.
     - Part (c): Failure of (F4) (beta = 0, N = 1, t_0 > 1): explicit 1D C^1
       piecewise-quadratic blowup via Witness 2.
  3. Theorem 3 (Sharp 1D vs. 2D Dimension Phase Transition):
     - 1D Trapping Theorem when sum_{k=0}^{N-1} lambda * t_k <= 1/L across
       diverse non-quadratic 1D instances in B_L(R).
     - 1D Contiguous-Block Blowup Theorem when max_k lambda * t_k <= 1/L yet a
       contiguous block with t_k > 1 has sum_{k=k_0}^{k_1} lambda * t_k > 1/L.
  4. Proposition 4 (Sub-Unit Weights t_k in (0, 1)):
     - Explicit 1D C^1 piecewise-quadratic blowup whenever t_{N-1} in (0, 1).
     - Exact verification of the algebraic collapse t_k + t_{k+1} = 1 followed
       by t_{k+2} = 1 yielding a finite exact convergence rate.
"""

from fractions import Fraction
import sys


def require(cond, msg):
    """Fail-fast check that remains active under `python3 -I -O`."""
    if not cond:
        raise RuntimeError(msg)


def frac(n, d=1):
    """Construct an exact Fraction from integers or Fractions."""
    return Fraction(n, d)


# ---------------------------------------------------------------------------
# Exact 1D C^1 piecewise-quadratic convex function engine
# ---------------------------------------------------------------------------


class PiecewiseQuadratic1D:
    """
    Exact C^1 piecewise-quadratic function on R specified by:
      - sorted knots: k_0 < k_1 < ... < k_{m-1}
      - constant second derivatives (slopes of f'): s_0, s_1, ..., s_m
        on (-inf, k_0], [k_0, k_1], ..., [k_{m-1}, +inf)
      - anchor point x_ref with prescribed value v_ref and derivative g_ref.

    By construction, f is globally C^1 on R, with exact Fraction evaluation of
    f(x), f'(x), and (when all s_j > 0) exact inversion of f'(x) = y.
    """

    def __init__(self, knots, curvatures, x_ref, v_ref, g_ref):
        knots = [Fraction(x) for x in knots]
        curvatures = [Fraction(c) for c in curvatures]
        require(
            len(curvatures) == len(knots) + 1,
            "curvatures length must equal len(knots) + 1",
        )
        for i in range(len(knots) - 1):
            require(knots[i] < knots[i + 1], "knots must be strictly increasing")
        for c in curvatures:
            require(c >= 0, "curvatures must be nonnegative for convexity")

        self.knots = knots
        self.curvatures = curvatures

        # Build piece equations relative to knot 0 (or 0 if no knots)
        # First compute derivative and value with dummy offset 0 at knots[0]
        # then shift by exact constants to match (x_ref, v_ref, g_ref).
        m = len(knots)
        if m == 0:
            self.knot_g = []
            self.knot_v = []
            self.x0 = Fraction(x_ref)
            self.g0 = Fraction(g_ref)
            self.v0 = Fraction(v_ref)
            return

        # Compute g_rel(k_i) with g_rel(k_0) = 0
        g_rel = [Fraction(0)]
        for i in range(m - 1):
            dx = knots[i + 1] - knots[i]
            g_rel.append(g_rel[-1] + curvatures[i + 1] * dx)

        # Find g_rel(x_ref)
        idx_ref = self._piece_index(Fraction(x_ref))
        if idx_ref == 0:
            g_ref_rel = g_rel[0] + curvatures[0] * (Fraction(x_ref) - knots[0])
        else:
            g_ref_rel = g_rel[idx_ref - 1] + curvatures[idx_ref] * (
                Fraction(x_ref) - knots[idx_ref - 1]
            )
        g_shift = Fraction(g_ref) - g_ref_rel
        self.knot_g = [g + g_shift for g in g_rel]

        # Compute v_rel(k_i) with v_rel(k_0) = 0
        v_rel = [Fraction(0)]
        for i in range(m - 1):
            dx = knots[i + 1] - knots[i]
            v_rel.append(
                v_rel[-1]
                + self.knot_g[i] * dx
                + curvatures[i + 1] * dx * dx / Fraction(2)
            )

        if idx_ref == 0:
            dx = Fraction(x_ref) - knots[0]
            v_ref_rel = (
                v_rel[0]
                + self.knot_g[0] * dx
                + curvatures[0] * dx * dx / Fraction(2)
            )
        else:
            dx = Fraction(x_ref) - knots[idx_ref - 1]
            v_ref_rel = (
                v_rel[idx_ref - 1]
                + self.knot_g[idx_ref - 1] * dx
                + curvatures[idx_ref] * dx * dx / Fraction(2)
            )
        v_shift = Fraction(v_ref) - v_ref_rel
        self.knot_v = [v + v_shift for v in v_rel]

        # Self-verify C^0 and C^1 continuity at every knot
        for i in range(m):
            xl = knots[i]
            if i == 0:
                gl = self.knot_g[0]
                vl = self.knot_v[0]
            else:
                dx = knots[i] - knots[i - 1]
                gl = self.knot_g[i - 1] + curvatures[i] * dx
                vl = (
                    self.knot_v[i - 1]
                    + self.knot_g[i - 1] * dx
                    + curvatures[i] * dx * dx / Fraction(2)
                )
            require(gl == self.knot_g[i], f"C^1 mismatch at knot {i}")
            require(vl == self.knot_v[i], f"C^0 mismatch at knot {i}")

    def _piece_index(self, x):
        x = Fraction(x)
        for i, k in enumerate(self.knots):
            if x <= k:
                return i
        return len(self.knots)

    def val(self, x):
        x = Fraction(x)
        if not self.knots:
            dx = x - self.x0
            return self.v0 + self.g0 * dx + self.curvatures[0] * dx * dx / Fraction(2)
        idx = self._piece_index(x)
        if idx == 0:
            dx = x - self.knots[0]
            return (
                self.knot_v[0]
                + self.knot_g[0] * dx
                + self.curvatures[0] * dx * dx / Fraction(2)
            )
        dx = x - self.knots[idx - 1]
        return (
            self.knot_v[idx - 1]
            + self.knot_g[idx - 1] * dx
            + self.curvatures[idx] * dx * dx / Fraction(2)
        )

    def grad(self, x):
        x = Fraction(x)
        if not self.knots:
            return self.g0 + self.curvatures[0] * (x - self.x0)
        idx = self._piece_index(x)
        if idx == 0:
            return self.knot_g[0] + self.curvatures[0] * (x - self.knots[0])
        return self.knot_g[idx - 1] + self.curvatures[idx] * (x - self.knots[idx - 1])

    def inv_grad(self, target_g):
        target_g = Fraction(target_g)
        for c in self.curvatures:
            require(c > 0, "inv_grad requires strictly positive curvatures")
        if not self.knots:
            return self.x0 + (target_g - self.g0) / self.curvatures[0]
        if target_g <= self.knot_g[0]:
            x = self.knots[0] + (target_g - self.knot_g[0]) / self.curvatures[0]
        else:
            x = None
            for i in range(len(self.knots) - 1):
                if target_g <= self.knot_g[i + 1]:
                    x = (
                        self.knots[i]
                        + (target_g - self.knot_g[i]) / self.curvatures[i + 1]
                    )
                    break
            if x is None:
                x = (
                    self.knots[-1]
                    + (target_g - self.knot_g[-1]) / self.curvatures[-1]
                )
        require(self.grad(x) == target_g, "exact inv_grad check failed")
        return x

    def bregman(self, x, y):
        x = Fraction(x)
        y = Fraction(y)
        return self.val(x) - self.val(y) - self.grad(y) * (x - y)


def verify_BL_1d(f, h, L, x_star):
    """
    Certify rigorously that (f, h) belongs to B_L(R):
      - Same knot grid (or common refinement) with h'' > 0 everywhere (hence
        strongly convex on R, strictly convex, C^1, and supercoercive, so
        Assumption 1(i)-(iii) hold unconditionally).
      - 0 <= f'' <= L * h'' on every interval (hence f and L*h - f are convex).
      - f'(x_star) == 0 (hence x_star is a global minimizer of f).
    """
    L = Fraction(L)
    require(L > 0, "L must be positive")
    require(f.knots == h.knots, "f and h must share the same knot grid")
    for idx, (cf, ch) in enumerate(zip(f.curvatures, h.curvatures)):
        require(ch > 0, f"h'' must be strictly positive on piece {idx}")
        require(cf >= 0, f"f'' must be nonnegative on piece {idx}")
        require(
            cf <= L * ch,
            f"relative smoothness violated on piece {idx}: {cf} > {L * ch}",
        )
    require(f.grad(x_star) == 0, "x_star must satisfy f'(x_star) == 0")


def run_iga_1d(f, h, x0, lam, t_seq):
    """Run Algorithm 2 (IGA) exactly in 1D Fraction arithmetic."""
    x = Fraction(x0)
    z = Fraction(x0)
    lam = Fraction(lam)
    traj = {"x": [x], "z": [z], "y": []}
    for tk in t_seq:
        tk = Fraction(tk)
        y = (Fraction(1) - Fraction(1, 1) / tk) * x + (Fraction(1, 1) / tk) * z
        traj["y"].append(y)
        target_s = h.grad(z) - tk * lam * f.grad(y)
        z_next = h.inv_grad(target_s)
        x_next = (Fraction(1) - Fraction(1, 1) / tk) * x + (Fraction(1, 1) / tk) * z_next
        x, z = x_next, z_next
        traj["x"].append(x)
        traj["z"].append(z)
    return traj


# ---------------------------------------------------------------------------
# Theorem 1: Finite Regime Exact Rate Formula + Witnesses 1 & 2
# ---------------------------------------------------------------------------


def build_witness_1_or_2(L, lam, t_seq, delta, eta, eps, use_S_Nm1):
    """
    Construct exact 1D C^1 piecewise-quadratic pair (f, h) in B_L(R):
      - use_S_Nm1=False -> Witness 1 (attains 1 / (alpha * S_N + beta))
      - use_S_Nm1=True  -> Witness 2 (attains (1 - 1/t_{N-1}) / (alpha * S_{N-1} + beta))
    Knots: 0 < delta < 1 - delta < 1.
    """
    L = Fraction(L)
    lam = Fraction(lam)
    delta = Fraction(delta)
    eta = Fraction(eta)
    eps = Fraction(eps)
    require(Fraction(0) < delta < Fraction(1, 3), "need 0 < delta < 1/3")
    require(eta > 0 and eps > 0, "need eta > 0, eps > 0")

    S_target = sum(lam * Fraction(tk) for tk in (t_seq[:-1] if use_S_Nm1 else t_seq))
    knots = [Fraction(0), delta, Fraction(1) - delta, Fraction(1)]

    # f'(x): eps*x on (-inf, 0]; x/delta on [0, delta]; 1 on [delta, +inf)
    f_curv = [eps, Fraction(1) / delta, Fraction(0), Fraction(0), Fraction(0)]
    f = PiecewiseQuadratic1D(knots, f_curv, Fraction(0), Fraction(0), Fraction(0))

    # h'(x):
    #   (-inf, 0]:       (eps/L)*x
    #   [0, delta]:      x / (L*delta)  -> reaches 1/L at x = delta
    #   [delta, 1-delta]: slope eta     -> reaches 1/L + eta*(1 - 2*delta) at 1-delta
    #   [1-delta, 1]:    slope (S_target + eta*delta) / delta if S_target > 0 else eta
    #   [1, +inf):       slope 1
    # Note: adding S_target / delta on [1-delta, 1] makes h'(1) - h'(1-delta) = S_target
    # (when S_target == 0, we keep slope eta > 0 so h'' > 0 strictly).
    steep_slope = S_target / delta if S_target > 0 else eta
    h_curv = [eps / L, Fraction(1) / (L * delta), eta, steep_slope, Fraction(1)]
    h = PiecewiseQuadratic1D(knots, h_curv, Fraction(0), Fraction(0), Fraction(0))

    verify_BL_1d(f, h, L, Fraction(0))
    return f, h


def verify_theorem_1():
    """Verify exact upper-bound identities and matching 1D C^1 witnesses."""
    print("[1/4] Verifying Theorem 1 (Finite-regime exact rates & 1D C^1 witnesses)...")

    # Test cases satisfying (F1) lambda*t_k <= 1/L and (F2) no consecutive t_k > 1
    finite_cases = [
        (Fraction(1), Fraction(1, 2), [Fraction(3, 2)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 5), [Fraction(3, 2)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 10), [Fraction(5)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 5), [Fraction(5)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 2), [Fraction(1), Fraction(3, 2)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 2), [Fraction(1), Fraction(3, 2)], Fraction(1), Fraction(0)),
        (Fraction(1), Fraction(1, 5), [Fraction(1), Fraction(3)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 5), [Fraction(1), Fraction(3)], Fraction(1), Fraction(0)),
        (Fraction(1), Fraction(1, 10), [Fraction(1), Fraction(3)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 10), [Fraction(1), Fraction(3)], Fraction(1), Fraction(0)),
        (Fraction(2), Fraction(1, 10), [Fraction(1), Fraction(3), Fraction(1), Fraction(4)], Fraction(2), Fraction(1)),
        (Fraction(2), Fraction(1, 10), [Fraction(1), Fraction(3), Fraction(1), Fraction(4)], Fraction(1), Fraction(0)),
        (Fraction(3), Fraction(1, 12), [Fraction(2), Fraction(1), Fraction(3), Fraction(1)], Fraction(3), Fraction(2)),
        (Fraction(3), Fraction(1, 12), [Fraction(2), Fraction(1), Fraction(3), Fraction(1)], Fraction(1), Fraction(0)),
        (Fraction(1), Fraction(1, 5), [Fraction(1), Fraction(1), Fraction(5)], Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(1, 5), [Fraction(1), Fraction(1), Fraction(5)], Fraction(1), Fraction(0)),
        (Fraction(5, 2), Fraction(1, 10), [Fraction(1), Fraction(4), Fraction(1), Fraction(4), Fraction(1), Fraction(4)], Fraction(5, 2), Fraction(1)),
    ]

    for L, lam, t_seq, alpha, beta in finite_cases:
        N = len(t_seq)
        for tk in t_seq:
            require(tk >= 1 and lam * tk <= Fraction(1) / L, "invalid finite test case")
        for k in range(N - 1):
            require(t_seq[k] == 1 or t_seq[k + 1] == 1, "consecutive >1 in finite case")

        S_N = sum(lam * tk for tk in t_seq)
        S_Nm1 = sum(lam * tk for tk in t_seq[:-1])
        t_last = t_seq[-1]
        a_last = lam * t_last

        branch1 = Fraction(1) / (alpha * S_N + beta)
        if t_last > 1:
            require(alpha * S_Nm1 + beta > 0, "F4 violated in finite test case")
            branch2 = (Fraction(1) - Fraction(1) / t_last) / (alpha * S_Nm1 + beta)
            theta = max(branch1, branch2)
        else:
            branch2 = Fraction(0)
            theta = branch1

        # Exact algebraic verification of the upper-bound nonnegative decomposition
        # Check that theta * ((alpha*S_{N-1} + beta)*D_{N-1} + alpha*a_last*D_N)
        #            - ((1 - 1/t_last)*D_{N-1} + (1/t_last)*D_N)
        # is a nonnegative linear combination of (D_{N-1} - D_N) >= 0 and D_N >= 0.
        c_nm1 = theta * (alpha * S_Nm1 + beta) - (Fraction(1) - Fraction(1) / t_last)
        c_n = theta * (alpha * a_last) - Fraction(1) / t_last
        # Rewrite c_nm1 * D_{N-1} + c_n * D_N = c_nm1 * (D_{N-1} - D_N) + (c_nm1 + c_n) * D_N
        require(c_nm1 >= 0, f"Case decomposition coeff c_nm1 < 0: {c_nm1}")
        require(c_nm1 + c_n >= 0, f"Case decomposition coeff c_nm1 + c_n < 0: {c_nm1 + c_n}")
        # At least one of the two nonnegative coefficients must vanish (tight vertex)
        require(
            c_nm1 == 0 or (c_nm1 + c_n) == 0,
            "upper-bound decomposition must be tight at an extreme ray",
        )

        # Verify Witness 1 attains branch1 (and never exceeds theta)
        delta = Fraction(1, 100000)
        eta = Fraction(1, 100000)
        eps = Fraction(1, 100)
        f1, h1 = build_witness_1_or_2(L, lam, t_seq, delta, eta, eps, use_S_Nm1=False)
        tr1 = run_iga_1d(f1, h1, Fraction(1), lam, t_seq)
        # Verify y_k == z_k at every step
        for k in range(N):
            require(tr1["y"][k] == tr1["z"][k], "F2 must enforce y_k == z_k")
        num1 = f1.val(tr1["x"][N]) - f1.val(Fraction(0))
        den1 = alpha * h1.bregman(Fraction(0), Fraction(1)) + beta * (
            f1.val(Fraction(1)) - f1.val(Fraction(0))
        )
        ratio1 = num1 / den1
        require(ratio1 <= theta, f"Witness 1 exceeded upper bound: {ratio1} > {theta}")
        require(
            branch1 - ratio1 < Fraction(1, 1000) * branch1,
            f"Witness 1 failed to approach branch1: {ratio1} vs {branch1}",
        )

        # Verify Witness 2 attains branch2 whenever t_last > 1
        if t_last > 1:
            # Choose 0 < eta2 < lam * t_last (and small) so 0 < h'(z_N) < 1/L
            # and z_N lands strictly inside (0, delta) even if lam * t_last == 1/L
            # or lam is arbitrarily small.
            eta2 = min(Fraction(1, 100000), lam * t_last / Fraction(2), Fraction(1, 10) / L)
            f2, h2 = build_witness_1_or_2(L, lam, t_seq, delta, eta2, eps, use_S_Nm1=True)
            tr2 = run_iga_1d(f2, h2, Fraction(1), lam, t_seq)
            for k in range(N):
                require(tr2["y"][k] == tr2["z"][k], "F2 must enforce y_k == z_k")
            require(
                Fraction(0) <= tr2["z"][N] <= delta,
                f"Witness 2 expected z_N in [0, delta], got {tr2['z'][N]}",
            )
            num2 = f2.val(tr2["x"][N]) - f2.val(Fraction(0))
            den2 = alpha * h2.bregman(Fraction(0), Fraction(1)) + beta * (
                f2.val(Fraction(1)) - f2.val(Fraction(0))
            )
            ratio2 = num2 / den2
            require(ratio2 <= theta, f"Witness 2 exceeded upper bound: {ratio2} > {theta}")
            require(
                branch2 - ratio2 < Fraction(1, 1000) * branch2,
                f"Witness 2 failed to approach branch2: {ratio2} vs {branch2}",
            )

    print(f"      PASS: {len(finite_cases)} finite-regime configurations verified exactly.")


# ---------------------------------------------------------------------------
# Theorem 2(a): Failure of (F1) (lambda * t_{k_0} > 1/L) via 1D C^1 family
# ---------------------------------------------------------------------------


def build_f1_blowup_1d(L, lam, t_seq, k0, eps):
    """
    Explicit 1D C^1 piecewise-quadratic (f_eps, h_eps) in B_L(R) proving
    Theta^{(n=1)}_{alpha, beta} = +infinity whenever lam * t_{k0} > 1/L
    (under (F2) and t_seq in [1, inf)^N).

    Knots: -tau < 0, with x_* = -tau.
    """
    L = Fraction(L)
    lam = Fraction(lam)
    eps = Fraction(eps)
    excess = lam * t_seq[k0] - Fraction(1) / L
    require(excess > 0, "need lam * t_{k0} > 1/L")

    delta = excess / Fraction(2)
    tau = Fraction(1, 10000)
    # Choose c in (0, 1/2] unconditionally small enough that
    # c * L * sum_{j=k0+1}^{N-1} lam * t_j <= 1/2 (works for ALL t in [1, inf)^N,
    # even without (F2)).
    tail_L_sum = L * sum(lam * tk for tk in t_seq[k0 + 1 :])
    c = Fraction(1) / (Fraction(2) * max(Fraction(1), tail_L_sum))
    require(Fraction(0) < c <= Fraction(1, 2), "invalid c")

    # Knots: [-tau, 0]
    # f'(x):
    #   (-inf, -tau]: c*L*eps*(x + tau)  (so f'(-tau) = 0)
    #   [-tau, 0]:    (x + tau)/tau      (rises from 0 to 1)
    #   [0, +inf):    1                  (constant 1)
    # h'(x):
    #   (-inf, -tau]: -1/L + eps*(x + tau)
    #   [-tau, 0]:    -1/L + (x + tau)/(L*tau)  (rises from -1/L to 0)
    #   [0, +inf):    x                         (rises from 0 with slope 1)
    knots = [-tau, Fraction(0)]
    f_curv = [c * L * eps, Fraction(1) / tau, Fraction(0)]
    h_curv = [eps, Fraction(1) / (L * tau), Fraction(1)]

    f = PiecewiseQuadratic1D(knots, f_curv, -tau, Fraction(0), Fraction(0))
    h = PiecewiseQuadratic1D(knots, h_curv, -tau, Fraction(0), -Fraction(1) / L)
    verify_BL_1d(f, h, L, -tau)

    P = sum(lam * tk for tk in t_seq[:k0])
    x0 = P + delta
    return f, h, x0, -tau, delta, c


def verify_theorem_2a():
    """Verify 1D C^1 blowup whenever max_k lambda * t_k > 1/L."""
    print("[2a/4] Verifying Theorem 2(a) (1D C^1 blowup when lambda * t_{k_0} > 1/L)...")

    cases = [
        # Canonical lambda = 1/L with tiny inertia t_{k_0} = 1 + 1/100
        (Fraction(1), Fraction(1), [Fraction(101, 100)], 0),
        (Fraction(1), Fraction(1), [Fraction(1), Fraction(101, 100)], 1),
        (Fraction(1), Fraction(1), [Fraction(1), Fraction(3, 2), Fraction(1)], 1),
        (Fraction(2), Fraction(1, 2), [Fraction(1), Fraction(1), Fraction(11, 10), Fraction(1)], 2),
        # Non-canonical lambda < 1/L with large isolated t_{k_0} exceeding 1/(L*lambda)
        (Fraction(1), Fraction(1, 4), [Fraction(1), Fraction(5), Fraction(1), Fraction(4)], 1),
        (Fraction(3), Fraction(1, 6), [Fraction(3), Fraction(1), Fraction(2), Fraction(1)], 0),
        # Canonical Auslender-Teboulle at lambda = 1/L (no (F2) assumption needed!)
        (Fraction(1), Fraction(1), [Fraction(1), Fraction(1618, 1000), Fraction(2194, 1000), Fraction(2750, 1000)], 1),
    ]

    for L, lam, t_seq, k0 in cases:
        N = len(t_seq)
        ratios = []
        denoms = []
        for eps in [Fraction(1, 1000), Fraction(1, 1000000), Fraction(1, 1000000000)]:
            f, h, x0, x_star, delta, c = build_f1_blowup_1d(L, lam, t_seq, k0, eps)
            tr = run_iga_1d(f, h, x0, lam, t_seq)
            num = f.val(tr["x"][N]) - f.val(x_star)
            dh = h.bregman(x_star, x0)
            df0 = f.val(x0) - f.val(x_star)
            den = dh + df0
            require(dh > 0 and df0 > 0, "initial quantities must be positive")
            denoms.append(den)
            ratios.append(num / den)
        # Denominator is strictly constant (independent of eps!)
        require(denoms[0] == denoms[1] == denoms[2], "denominator must be independent of eps")
        # Ratio scales strictly as Theta(1/eps) (1000x per 1000x drop) and exceeds 10^3
        require(ratios[1] > Fraction(500) * ratios[0], "expected ~1000x growth per 1000x eps drop")
        require(ratios[2] > Fraction(500) * ratios[1], "expected ~1000x growth per 1000x eps drop")
        require(ratios[2] > Fraction(1000), f"expected large blowup, got {ratios[2]}")

    print(f"       PASS: {len(cases)} (F1)-violating cases verified with exact O(1/eps) 1D blowup.")


# ---------------------------------------------------------------------------
# Theorem 2(b): Failure of (F2) (consecutive t_{k_0} > 1, t_{k_0+1} > 1)
# via exact 2D strict smooth-interpolable datasets
# ---------------------------------------------------------------------------


def build_symbolic_iga_points(t_seq):
    """
    Build exact symbolic barycentric coordinates of all IGA points
    x_*, x_0..x_N, z_0..z_N, y_0..y_{N-1} in the free basis (x_0, z_1, ..., z_N),
    deduplicating only identically equal symbolic points.
    """
    N = len(t_seq)
    zero_vec = tuple(Fraction(0) for _ in range(N + 1))

    def basis(idx):
        return tuple(Fraction(1) if i == idx else Fraction(0) for i in range(N + 1))

    def comb(w1, v1, w2, v2):
        return tuple(w1 * a + w2 * b for a, b in zip(v1, v2))

    x_pos = {0: basis(0)}
    z_pos = {0: basis(0)}
    y_pos = {}
    for k in range(N):
        tk = Fraction(t_seq[k])
        w_x = Fraction(1) - Fraction(1) / tk
        w_z = Fraction(1) / tk
        y_pos[k] = comb(w_x, x_pos[k], w_z, z_pos[k])
        z_pos[k + 1] = basis(k + 1)
        x_pos[k + 1] = comb(w_x, x_pos[k], w_z, z_pos[k + 1])

    canonical = []
    pos_of = {}
    alias = {}

    def register(label, vec):
        for name in canonical:
            if pos_of[name] == vec:
                alias[label] = name
                return
        canonical.append(label)
        pos_of[label] = vec
        alias[label] = label

    register("*", zero_vec)
    register("x0", x_pos[0])
    register("z0", z_pos[0])
    for k in range(N):
        register(f"y{k}", y_pos[k])
        register(f"z{k + 1}", z_pos[k + 1])
        register(f"x{k + 1}", x_pos[k + 1])

    return canonical, pos_of, alias


def eval_1d_quadratic_iga(L, lam, t_seq, a):
    """
    Run IGA on f_1(u) = (a/2) u^2, h_1(u) = (1/2) u^2 starting from u_0 = 1.
    Returns exact dicts (u, f1, g1, h1, s1) indexed by canonical point names.
    """
    canonical, _, alias = build_symbolic_iga_points(t_seq)
    N = len(t_seq)
    lam = Fraction(lam)
    a = Fraction(a)
    require(Fraction(0) < a < Fraction(L), "need 0 < a < L")

    u_raw = {"*": Fraction(0), "x0": Fraction(1), "z0": Fraction(1)}
    for k in range(N):
        tk = Fraction(t_seq[k])
        w_x = Fraction(1) - Fraction(1) / tk
        w_z = Fraction(1) / tk
        uk_y = w_x * u_raw[f"x{k}"] + w_z * u_raw[f"z{k}"]
        u_raw[f"y{k}"] = uk_y
        uk_z1 = u_raw[f"z{k}"] - tk * lam * a * uk_y
        u_raw[f"z{k + 1}"] = uk_z1
        u_raw[f"x{k + 1}"] = w_x * u_raw[f"x{k}"] + w_z * uk_z1

    u_map = {}
    for lbl, val in u_raw.items():
        cn = alias[lbl]
        if cn in u_map:
            require(u_map[cn] == val, f"consistency error on {lbl} -> {cn}")
        else:
            u_map[cn] = val

    f1 = {p: a * u * u / Fraction(2) for p, u in u_map.items()}
    g1 = {p: a * u for p, u in u_map.items()}
    h1 = {p: u * u / Fraction(2) for p, u in u_map.items()}
    s1 = {p: u for p, u in u_map.items()}
    return u_map, f1, g1, h1, s1


def find_separating_quadratic_a(L, lam, t_seq):
    """
    Constructively find a rational a in (0, L) for which all canonical
    symbolic IGA points have pairwise distinct 1D quadratic coordinates.
    Guaranteed to exist in at most C(|I|, 2)*N + 1 trials by the Distinctness Lemma.
    """
    canonical, _, _ = build_symbolic_iga_points(t_seq)
    m = len(canonical)
    max_trials = m * (m - 1) // 2 * len(t_seq) + 2
    for denom in range(2, max_trials + 3):
        a = Fraction(L) / Fraction(denom)
        u_map, _, _, _, _ = eval_1d_quadratic_iga(L, lam, t_seq, a)
        if len(set(u_map.values())) == m:
            return a
    raise RuntimeError("failed to find separating rational a (impossible by Distinctness Lemma)")


def build_f2_ray_data(L, lam, t_seq, k0, M):
    """
    Exact closed-form 1D nonsmooth recession ray (v, f2, g2, h2, s2) for
    Failure Mode 2, where k0 in {0, ..., N-2} is the LAST index with
    t_{k0} > 1 and t_{k0+1} > 1 (and t_seq in [1, inf)^N).
    """
    L = Fraction(L)
    lam = Fraction(lam)
    M = Fraction(M)
    N = len(t_seq)
    require(0 <= k0 <= N - 2, "invalid k0")
    require(t_seq[k0] > 1 and t_seq[k0 + 1] > 1, "need t_{k0} > 1 and t_{k0+1} > 1")
    for k in range(k0 + 1, N - 1):
        require(t_seq[k] == 1 or t_seq[k + 1] == 1, "k0 must be the LAST consecutive >1 pair")

    canonical, _, alias = build_symbolic_iga_points(t_seq)
    B = Fraction(1)
    tail_sum = sum(lam * Fraction(tk) for tk in t_seq[k0 + 2 :])
    D = Fraction(2) * B * tail_sum + B
    C = max(B, L * lam * Fraction(t_seq[k0]) * B)
    A = (lam * Fraction(t_seq[k0]) * B + B / L + D) / (lam * Fraction(t_seq[k0 + 1]))

    def f2_val(v):
        return A * v if v >= 0 else -B * v

    def d2_val(v):
        return C * v if v >= 0 else L * D * v * v / (Fraction(2) * M)

    def h2_val(v):
        return (f2_val(v) + d2_val(v)) / L

    # Assign exact coordinates, subgradients g2, s2
    v_map = {p: Fraction(0) for p in canonical}
    g_map = {p: Fraction(0) for p in canonical}
    s_map = {p: Fraction(0) for p in canonical}

    # Verify y_{k0+1} is canonically distinct from all z_k, x_k, and earlier points
    yk0_name = alias[f"y{k0}"]
    zk0_name = alias[f"z{k0}"]
    zk01_name = alias[f"z{k0 + 1}"]
    yk01_name = alias[f"y{k0 + 1}"]
    require(yk01_name != zk01_name, "y_{k0+1} must be distinct from z_{k0+1}")
    require(yk01_name != yk0_name, "y_{k0+1} must be distinct from y_{k0}")
    require(yk01_name != "*", "y_{k0+1} must be distinct from *")

    # Step k0: g(y_{k0}) = -B, s(z_{k0}) = 0 -> s(z_{k0+1}) = lam * t_{k0} * B
    g_map[yk0_name] = -B
    # Note: if yk0_name == zk0_name, s_map[zk0_name] is 0 so L*s - g = B in [0, C].
    s_map[zk01_name] = lam * Fraction(t_seq[k0]) * B
    g_map[zk01_name] = Fraction(0)

    # Step k0 + 1: g(y_{k0+1}) = A, s(y_{k0+1}) = A/L -> s(z_{k0+2}) = -B/L - D
    g_map[yk01_name] = A
    s_map[yk01_name] = A / L

    # Step k0 + 2 onward: on v < 0, f2'(v) = -B and h2'(v) = -B/L + (D/M)*v
    zk02_name = alias[f"z{k0 + 2}"]
    xk02_name = alias[f"x{k0 + 2}"]
    v_map[zk02_name] = -M
    g_map[zk02_name] = -B
    s_map[zk02_name] = -B / L - D

    v_x_k02 = -M / Fraction(t_seq[k0 + 1])
    v_map[xk02_name] = v_x_k02
    g_map[xk02_name] = -B
    s_map[xk02_name] = -B / L + (D / M) * v_x_k02

    cum = Fraction(0)
    for k in range(k0 + 2, N):
        # Because k0 is the last consecutive >1 pair, y_k == z_k for all k >= k0 + 2
        require(alias[f"y{k}"] == alias[f"z{k}"], f"expected y{k} == z{k}")
        cum += lam * Fraction(t_seq[k])
        vk_next = -M * (Fraction(1) - (B / D) * cum)
        require(vk_next <= -M / Fraction(2), "z_{k+1} must stay in [-M, -M/2]")
        zk1 = alias[f"z{k + 1}"]
        xk1 = alias[f"x{k + 1}"]
        v_map[zk1] = vk_next
        g_map[zk1] = -B
        s_map[zk1] = -B / L + (D / M) * vk_next

        tk = Fraction(t_seq[k])
        vx_next = (Fraction(1) - Fraction(1) / tk) * v_map[alias[f"x{k}"]] + (
            Fraction(1) / tk
        ) * vk_next
        require(vx_next <= -M / Fraction(2), "x_{k+1} must stay in [-M, -M/2]")
        v_map[xk1] = vx_next
        g_map[xk1] = -B
        s_map[xk1] = -B / L + (D / M) * vx_next

    f2_map = {p: f2_val(v_map[p]) for p in canonical}
    h2_map = {p: h2_val(v_map[p]) for p in canonical}
    return v_map, f2_map, g_map, h2_map, s_map


def check_smooth_strongly_convex_interpolation_2d(pts, vals, grads, label):
    """
    Certify all O(|I|^2) strict convex interpolation inequalities AND compute
    explicit exact rational (mu, L_euc) satisfying the Taylor-Hendrickx-Glineur
    (2017) smooth strongly-convex interpolation inequalities for every pair i != j:
      f_i - f_j - <g_j, x_i - x_j>
        >= (1/(2*L_euc)) * ||g_i - g_j||^2
           + (mu / (2*(1 - mu/L_euc))) * ||(x_i - x_j) - (1/L_euc)*(g_i - g_j)||^2.
    """
    names = list(pts.keys())
    nu = None
    r = Fraction(0)
    for i in names:
        xi0, xi1 = pts[i]
        gi0, gi1 = grads[i]
        for j in names:
            if i == j:
                continue
            xj0, xj1 = pts[j]
            gj0, gj1 = grads[j]
            dx0, dx1 = xi0 - xj0, xi1 - xj1
            dg0, dg1 = gi0 - gj0, gi1 - gj1
            dist2 = dx0 * dx0 + dx1 * dx1
            require(dist2 > 0, f"{label}: duplicate points {i} and {j}")
            slack = vals[i] - vals[j] - (gj0 * dx0 + gj1 * dx1)
            require(slack > 0, f"{label}: strict interpolation failed for ({i},{j}): {slack}")
            if nu is None or slack < nu:
                nu = slack
            dg2 = dg0 * dg0 + dg1 * dg1
            if dg2 + dist2 > r:
                r = dg2 + dist2

    require(nu is not None and nu > 0 and r > 0, f"{label}: invalid nu/r")
    # Choose explicit exact rational mu, L_euc following Dragomir et al. Prop. 1:
    # need 1 / (L_euc - mu) <= nu / r and mu / (1 - mu / L_euc) <= nu / r.
    # Taking mu = min(nu / (2*r), 1/2) and L_euc = mu + 2*r/nu guarantees both!
    mu = min(nu / (Fraction(2) * r), Fraction(1, 2))
    L_euc = mu + Fraction(2) * r / nu
    require(Fraction(0) < mu < L_euc, f"{label}: invalid (mu, L_euc)")

    c1 = Fraction(1) / (Fraction(2) * L_euc)
    c2 = mu / (Fraction(2) * (Fraction(1) - mu / L_euc))
    for i in names:
        xi0, xi1 = pts[i]
        gi0, gi1 = grads[i]
        for j in names:
            if i == j:
                continue
            xj0, xj1 = pts[j]
            gj0, gj1 = grads[j]
            dx0, dx1 = xi0 - xj0, xi1 - xj1
            dg0, dg1 = gi0 - gj0, gi1 - gj1
            lhs = vals[i] - vals[j] - (gj0 * dx0 + gj1 * dx1)
            rx0 = dx0 - dg0 / L_euc
            rx1 = dx1 - dg1 / L_euc
            rhs = c1 * (dg0 * dg0 + dg1 * dg1) + c2 * (rx0 * rx0 + rx1 * rx1)
            require(lhs >= rhs, f"{label}: THG (mu, L_euc) interpolation failed for ({i},{j})")
    return mu, L_euc


def verify_theorem_2b():
    """Verify exact 2D smooth strongly-convex blowup whenever t_{k0} > 1, t_{k0+1} > 1."""
    print("[2b/4] Verifying Theorem 2(b) (2D smooth strongly-convex blowup for consecutive t_k > 1)...")

    # Includes tiny lambda << 1/L, Auslender-Teboulle rational approximation,
    # constant t_k = 101/100, late consecutive pair k0 > 0, and trailing steps k0 + 2 < N.
    cases = [
        (Fraction(1), Fraction(1, 100), [Fraction(3, 2), Fraction(3, 2)], 0),
        (Fraction(1), Fraction(1, 100), [Fraction(1), Fraction(101, 100), Fraction(101, 100)], 1),
        # Auslender-Teboulle rational steps (t_0=1, t_1=1618/1000, t_2=2194/1000, t_3=2750/1000)
        (Fraction(1), Fraction(1, 100), [Fraction(1), Fraction(1618, 1000), Fraction(2194, 1000)], 1),
        (Fraction(2), Fraction(1, 50), [Fraction(1), Fraction(1618, 1000), Fraction(2194, 1000), Fraction(1), Fraction(3, 2)], 1),
        # Late consecutive pair with preceding non-unit step and trailing alternating steps
        (Fraction(3), Fraction(1, 30), [Fraction(2), Fraction(1), Fraction(3, 2), Fraction(5, 4), Fraction(1), Fraction(2)], 2),
        # Mixed case where some t_k * lam > 1/L as well
        (Fraction(1), Fraction(1), [Fraction(1), Fraction(2), Fraction(2), Fraction(1)], 1),
    ]

    for L, lam, t_seq, k0 in cases:
        N = len(t_seq)
        canonical, _, alias = build_symbolic_iga_points(t_seq)
        a = find_separating_quadratic_a(L, lam, t_seq)
        u_map, f1, g1, h1, s1 = eval_1d_quadratic_iga(L, lam, t_seq, a)

        ratios = []
        denoms = []
        for M in [Fraction(100), Fraction(10000), Fraction(1000000)]:
            v_map, f2, g2, h2, s2 = build_f2_ray_data(L, lam, t_seq, k0, M)

            X = {p: (u_map[p], v_map[p]) for p in canonical}
            F = {p: f1[p] + f2[p] for p in canonical}
            G = {p: (g1[p], g2[p]) for p in canonical}
            H = {p: h1[p] + h2[p] for p in canonical}
            S = {p: (s1[p], s2[p]) for p in canonical}
            D_val = {p: L * H[p] - F[p] for p in canonical}
            D_grad = {
                p: (L * S[p][0] - G[p][0], L * S[p][1] - G[p][1]) for p in canonical
            }

            # Verify exact optimality at *
            require(G["*"] == (Fraction(0), Fraction(0)), "G[*] must be (0, 0)")

            # Verify EVERY exact IGA equation in R^2
            require(X[alias["z0"]] == X[alias["x0"]], "z0 must equal x0")
            for k in range(N):
                tk = Fraction(t_seq[k])
                wx = Fraction(1) - Fraction(1) / tk
                wz = Fraction(1) / tk
                xk = X[alias[f"x{k}"]]
                zk = X[alias[f"z{k}"]]
                yk = X[alias[f"y{k}"]]
                zk1 = X[alias[f"z{k + 1}"]]
                xk1 = X[alias[f"x{k + 1}"]]
                require(
                    yk == (wx * xk[0] + wz * zk[0], wx * xk[1] + wz * zk[1]),
                    f"y{k} convex combination failed",
                )
                require(
                    xk1 == (wx * xk[0] + wz * zk1[0], wx * xk[1] + wz * zk1[1]),
                    f"x{k+1} convex combination failed",
                )
                szk = S[alias[f"z{k}"]]
                gyk = G[alias[f"y{k}"]]
                szk1 = S[alias[f"z{k + 1}"]]
                require(
                    szk1 == (szk[0] - tk * lam * gyk[0], szk[1] - tk * lam * gyk[1]),
                    f"mirror update S[z{k+1}] failed",
                )

            # Verify full O(|I|^2) smooth strongly-convex interpolation for f and d = Lh - f
            check_smooth_strongly_convex_interpolation_2d(X, F, G, "f")
            check_smooth_strongly_convex_interpolation_2d(X, D_val, D_grad, "Lh-f")

            # Verify initial denominator is exact constant (1 + a)/2 independent of M
            x0_nm = alias["x0"]
            dx0 = X["*"][0] - X[x0_nm][0]
            dx1 = X["*"][1] - X[x0_nm][1]
            dh = H["*"] - H[x0_nm] - (S[x0_nm][0] * dx0 + S[x0_nm][1] * dx1)
            df0 = F[x0_nm] - F["*"]
            require(dh == Fraction(1, 2), f"expected exact D_h = 1/2, got {dh}")
            require(df0 == a / Fraction(2), f"expected exact df0 = a/2, got {df0}")
            den = dh + df0
            denoms.append(den)

            num = F[alias[f"x{N}"]] - F["*"]
            ratios.append(num / den)

        require(denoms[0] == denoms[1] == denoms[2], "denominator must be independent of M")
        require(ratios[1] > Fraction(50) * ratios[0], "expected linear blowup in M")
        require(ratios[2] > Fraction(50) * ratios[1], "expected linear blowup in M")
        require(ratios[2] > Fraction(100000), f"expected >10^5 ratio at M=10^6, got {ratios[2]}")

    print(f"       PASS: {len(cases)} (F2)-violating cases verified with exact 2D THG interpolation.")


# ---------------------------------------------------------------------------
# Theorem 2(c): Failure of (F4) (beta = 0, N = 1, t_0 > 1)
# ---------------------------------------------------------------------------


def verify_theorem_2c():
    """Verify 1D C^1 blowup when beta = 0, N = 1, t_0 > 1 (with lam*t_0 <= 1/L)."""
    print("[2c/4] Verifying Theorem 2(c) (1D C^1 blowup for beta = 0, N = 1, t_0 > 1)...")

    cases = [
        (Fraction(1), Fraction(1, 2), [Fraction(3, 2)]),
        (Fraction(1), Fraction(1, 10), [Fraction(5)]),
        (Fraction(3), Fraction(1, 12), [Fraction(101, 100)]),
    ]
    for L, lam, t_seq in cases:
        ratios = []
        for delta in [Fraction(1, 1000), Fraction(1, 100000), Fraction(1, 10000000)]:
            eta = delta
            eps = Fraction(1, 100)
            f, h = build_witness_1_or_2(L, lam, t_seq, delta, eta, eps, use_S_Nm1=True)
            tr = run_iga_1d(f, h, Fraction(1), lam, t_seq)
            num = f.val(tr["x"][1]) - f.val(Fraction(0))
            dh = h.bregman(Fraction(0), Fraction(1))
            require(dh > 0 and num > 0, "expected positive gap and Bregman distance")
            ratios.append(num / dh)
        require(ratios[1] > Fraction(50) * ratios[0], "expected ~100x blowup per 100x delta drop")
        require(ratios[2] > Fraction(50) * ratios[1], "expected ~100x blowup per 100x delta drop")
        require(ratios[2] > Fraction(10000), f"expected large blowup, got {ratios[2]}")

    print(f"       PASS: {len(cases)} (F4)-violating cases verified with exact 1D blowup.")


# ---------------------------------------------------------------------------
# Theorem 3: Sharp 1D vs. 2D Dimension Phase Transition
# ---------------------------------------------------------------------------


def verify_theorem_3():
    """
    Verify:
      (a) 1D Trapping Theorem: when sum_{k=0}^{N-1} lambda*t_k <= 1/L and t_k >= 1,
          every 1D iterate stays in [x_*, x_0] and f(x_N) - f_* <= f(x_0) - f_*.
      (b) 1D Contiguous-Block Blowup: when max_k lambda*t_k <= 1/L yet a contiguous
          block [k0, k1] with t_k > 1 has sum_{k=k0}^{k1} lambda*t_k > 1/L,
          an explicit 1D C^1 piecewise-quadratic family blows up as O(1/eps).
    """
    print("[3/4] Verifying Theorem 3 (Sharp 1D vs. 2D dimension phase transition)...")

    # Part (a): Diverse non-quadratic 1D (f, h) in B_L(R) with consecutive t_k > 1
    # and sum_{k=0}^{N-1} lam * t_k <= 1/L.
    L = Fraction(2)
    knots_a = [Fraction(-2), Fraction(0), Fraction(1, 2), Fraction(2)]
    f_a = PiecewiseQuadratic1D(
        knots_a,
        [Fraction(3, 2), Fraction(1, 4), Fraction(2), Fraction(1, 2), Fraction(4)],
        Fraction(0),
        Fraction(0),
        Fraction(0),
    )
    h_a = PiecewiseQuadratic1D(
        knots_a,
        [Fraction(1), Fraction(1, 2), Fraction(3, 2), Fraction(1), Fraction(3)],
        Fraction(0),
        Fraction(0),
        Fraction(0),
    )
    verify_BL_1d(f_a, h_a, L, Fraction(0))

    trapping_tests = [
        (Fraction(1, 10), [Fraction(3, 2), Fraction(3, 2)], Fraction(3)),
        (Fraction(1, 10), [Fraction(1), Fraction(2), Fraction(2)], Fraction(3)),
        (Fraction(1, 20), [Fraction(1), Fraction(1618, 1000), Fraction(2194, 1000), Fraction(2750, 1000)], Fraction(3)),
        (Fraction(1, 10), [Fraction(3, 2), Fraction(3, 2)], Fraction(-3)),
    ]
    for lam, t_seq, x0 in trapping_tests:
        require(sum(lam * tk for tk in t_seq) <= Fraction(1) / L, "need cumulative step <= 1/L")
        tr = run_iga_1d(f_a, h_a, x0, lam, t_seq)
        lo, hi = min(Fraction(0), x0), max(Fraction(0), x0)
        for pt in tr["x"] + tr["z"] + tr["y"]:
            require(lo <= pt <= hi, f"1D iterate {pt} escaped [{lo}, {hi}]")
        require(
            f_a.val(tr["x"][-1]) - f_a.val(Fraction(0))
            <= f_a.val(x0) - f_a.val(Fraction(0)),
            "1D trapping bound f(x_N) <= f(x_0) violated",
        )

    # Part (b): 1D Contiguous-Block Blowup with max_k lam * t_k << 1/L
    block_cases = [
        # Each individual step is lam*t_k = 1/5 << 1/L = 1, yet sum_{k=1}^6 = 6/5 > 1
        (Fraction(1), Fraction(1, 10), [Fraction(1), Fraction(2), Fraction(2), Fraction(2), Fraction(2), Fraction(2), Fraction(2)], 1, 6),
        # Auslender-Teboulle with lam = 1/5 (each lam*t_k <= 0.66 < 1, sum_{k=1}^3 = 1.31 > 1)
        (Fraction(1), Fraction(1, 5), [Fraction(1), Fraction(1618, 1000), Fraction(2194, 1000), Fraction(2750, 1000), Fraction(3290, 1000)], 1, 3),
        # Block with trailing steps after k1
        (Fraction(2), Fraction(1, 8), [Fraction(1), Fraction(3, 2), Fraction(3, 2), Fraction(3, 2), Fraction(1), Fraction(3, 2)], 1, 3),
    ]
    for L_b, lam_b, t_seq, k0, k1 in block_cases:
        N = len(t_seq)
        for tk in t_seq:
            require(lam_b * tk <= Fraction(1) / L_b, "want strictly sub-critical individual steps")
        block_sum = sum(lam_b * tk for tk in t_seq[k0 : k1 + 1])
        sigma = block_sum - Fraction(1) / L_b
        require(sigma > 0, "block sum must exceed 1/L")
        prev_block_sum = sum(lam_b * tk for tk in t_seq[k0:k1])
        require(prev_block_sum <= Fraction(1) / L_b, "k1 must be first overshoot index")

        # Choose delta in (0, min(sigma/2, lam_b * t_{k0}/2))
        delta = min(sigma / Fraction(2), lam_b * t_seq[k0] / Fraction(2))
        prod_factor = Fraction(1)
        for k in range(k0, k1 + 1):
            require(t_seq[k] > 1, "block weights must exceed 1")
            prod_factor *= Fraction(1) - Fraction(1) / t_seq[k]
        tau = delta * prod_factor / Fraction(4)
        require(tau > 0, "tau must be positive")

        tail_L_sum = L_b * sum(lam_b * tk for tk in t_seq[k1 + 1 :])
        c = Fraction(1) / (Fraction(2) * max(Fraction(1), tail_L_sum))
        P = sum(lam_b * tk for tk in t_seq[:k0])
        x0 = P + delta

        ratios = []
        denoms = []
        for eps in [Fraction(1, 100), Fraction(1, 10000), Fraction(1, 1000000)]:
            knots = [-tau, Fraction(0)]
            f_b = PiecewiseQuadratic1D(
                knots,
                [c * L_b * eps, Fraction(1) / tau, Fraction(0)],
                -tau,
                Fraction(0),
                Fraction(0),
            )
            h_b = PiecewiseQuadratic1D(
                knots,
                [eps, Fraction(1) / (L_b * tau), Fraction(1)],
                -tau,
                Fraction(0),
                -Fraction(1) / L_b,
            )
            verify_BL_1d(f_b, h_b, L_b, -tau)
            tr = run_iga_1d(f_b, h_b, x0, lam_b, t_seq)
            # Confirm every y_k in the block stayed strictly > 0
            for k in range(k0, k1 + 1):
                require(tr["y"][k] > 0, f"expected y_{k} > 0, got {tr['y'][k]}")
            # Confirm z_{k1+1} overshot past -tau
            require(tr["z"][k1 + 1] < -tau, "z_{k1+1} must overshoot past -tau")

            num = f_b.val(tr["x"][N]) - f_b.val(-tau)
            den = h_b.bregman(-tau, x0) + (f_b.val(x0) - f_b.val(-tau))
            denoms.append(den)
            ratios.append(num / den)

        require(denoms[0] == denoms[1] == denoms[2], "denominator must be independent of eps")
        require(ratios[1] > Fraction(50) * ratios[0], "expected ~100x growth")
        require(ratios[2] > Fraction(50) * ratios[1], "expected ~100x growth")
        require(ratios[2] > Fraction(1000), f"expected large 1D block blowup, got {ratios[2]}")

    print(
        f"      PASS: {len(trapping_tests)} 1D trapping tests and "
        f"{len(block_cases)} 1D contiguous-block blowup cases verified."
    )


# ---------------------------------------------------------------------------
# Proposition 4: Sub-Unit Weights t_k in (0, 1)
# ---------------------------------------------------------------------------


def verify_proposition_4():
    """
    Verify:
      (a) Whenever t_{N-1} in (0, 1) (even with (F1) and (F2) holding),
          an explicit 1D C^1 piecewise-quadratic family blows up as O(M) -> +inf.
      (b) Algebraic collapse: when t_k + t_{k+1} = 1 followed by t_{k+2} = 1
          (with (t_k + t_{k+1})*lam <= 1/L), y_{k+1} == z_k identically and IGA
          collapses to variable-stepsize NoLips with finite exact rate 1/(alpha*S_N + beta).
    """
    print("[4/4] Verifying Proposition 4 (Sub-unit weights t_k in (0, 1))...")

    # Part (a): t_{N-1} in (0, 1) -> 1D blowup (including ultra-small stepsizes)
    subunit_cases = [
        (Fraction(1), Fraction(1, 2), [Fraction(1, 2)]),
        (Fraction(1), Fraction(1, 100000), [Fraction(1, 2)]),
        (Fraction(1), Fraction(1, 5), [Fraction(1), Fraction(1, 2)]),
        (Fraction(1), Fraction(1, 100000), [Fraction(1), Fraction(1, 2)]),
        (Fraction(2), Fraction(1, 10), [Fraction(1), Fraction(3, 2), Fraction(1), Fraction(2, 3)]),
    ]
    for L, lam, t_seq in subunit_cases:
        N = len(t_seq)
        t_last = t_seq[-1]
        require(Fraction(0) < t_last < Fraction(1), "need t_{N-1} in (0, 1)")
        require(lam * t_last <= Fraction(1) / L, "test strictly inside (F1)")

        # Construct 1D C^1 piecewise-quadratic with knots [0, delta, 1-delta, 1]:
        # Choose eta = (1/2) * lam * t_last < lam * t_last so that in both
        # N = 1 and N > 1 cases, 0 < h'(z_N) = 1/L + eta*(1 - c*delta) - lam*t_last < 1/L,
        # forcing z_N in (0, delta) and x_N = (1 - 1/t_last)*z_{N-1} + (1/t_last)*z_N < 0.
        # On x < 0: f''(x) = M, h''(x) = M/L -> f(x_N) = (M/2) * x_N^2 -> +infinity,
        # while D_h(0, 1) and f(1) - f(0) depend ONLY on x >= 0 (independent of M!).
        delta = (Fraction(1) - t_last) / Fraction(8)
        eta = lam * t_last / Fraction(2)
        S_Nm1 = sum(lam * tk for tk in t_seq[:-1])
        knots = [Fraction(0), delta, Fraction(1) - delta, Fraction(1)]
        steep = S_Nm1 / delta if S_Nm1 > 0 else eta

        ratios = []
        denoms = []
        for M in [Fraction(100), Fraction(10000), Fraction(1000000)]:
            f = PiecewiseQuadratic1D(
                knots,
                [M, Fraction(1) / delta, Fraction(0), Fraction(0), Fraction(0)],
                Fraction(0),
                Fraction(0),
                Fraction(0),
            )
            h = PiecewiseQuadratic1D(
                knots,
                [M / L, Fraction(1) / (L * delta), eta, steep, Fraction(1)],
                Fraction(0),
                Fraction(0),
                Fraction(0),
            )
            verify_BL_1d(f, h, L, Fraction(0))
            tr = run_iga_1d(f, h, Fraction(1), lam, t_seq)
            for k in range(N + 1):
                require(tr["z"][k] >= 0, "all z_k must stay >= 0")
            require(
                Fraction(0) < h.grad(tr["z"][N]) < Fraction(1) / L,
                f"expected h'(z_N) in (0, 1/L), got {h.grad(tr['z'][N])}",
            )
            require(
                Fraction(0) < tr["z"][N] < delta,
                f"expected z_N in (0, delta), got {tr['z'][N]}",
            )
            require(
                tr["x"][N] < -(Fraction(1) - t_last) / (Fraction(2) * t_last),
                f"expected strictly negative x_N, got {tr['x'][N]}",
            )
            num = f.val(tr["x"][N]) - f.val(Fraction(0))
            den = h.bregman(Fraction(0), Fraction(1)) + (f.val(Fraction(1)) - f.val(Fraction(0)))
            denoms.append(den)
            ratios.append(num / den)

        require(denoms[0] == denoms[1] == denoms[2], "denominator must be independent of M")
        require(ratios[1] == Fraction(100) * ratios[0], "exact 100x linear scaling in M")
        require(ratios[2] == Fraction(100) * ratios[1], "exact 100x linear scaling in M")
        require(ratios[2] > Fraction(10000), f"expected large blowup, got {ratios[2]}")

    # Part (b): Algebraic collapse t_k + t_{k+1} = 1 followed by t_{k+2} = 1
    collapse_cases = [
        (Fraction(1), Fraction(1, 2), [Fraction(1, 2), Fraction(1, 2), Fraction(1)]),
        (Fraction(1), Fraction(1), [Fraction(1, 4), Fraction(3, 4), Fraction(1)]),
        (Fraction(2), Fraction(1, 2), [Fraction(1), Fraction(1, 3), Fraction(2, 3), Fraction(1)]),
    ]
    for L, lam, t_seq in collapse_cases:
        _, _, alias = build_symbolic_iga_points(t_seq)
        # Verify the symbolic collapse y_{k+1} == z_k
        if t_seq[0] < 1:
            require(alias["y1"] == alias["x0"] and alias["y2"] == alias["z2"], "collapse check failed")
        else:
            require(alias["y2"] == alias["z1"] and alias["y3"] == alias["z3"], "collapse check failed")

        # Verify Witness 1 attains 1 / (S_N + 1) and 1 / S_N
        S_N = sum(lam * tk for tk in t_seq)
        delta = Fraction(1, 100000)
        eta = Fraction(1, 100000)
        f, h = build_witness_1_or_2(L, lam, t_seq, delta, eta, Fraction(1, 100), use_S_Nm1=False)
        tr = run_iga_1d(f, h, Fraction(1), lam, t_seq)
        num = f.val(tr["x"][-1]) - f.val(Fraction(0))
        dh = h.bregman(Fraction(0), Fraction(1))
        df0 = f.val(Fraction(1)) - f.val(Fraction(0))
        target_dh = Fraction(1) / S_N
        target_both = Fraction(1) / (S_N + Fraction(1))
        require(num / dh <= target_dh, "collapsed Dh rate exceeded")
        require(num / (dh + df0) <= target_both, "collapsed both rate exceeded")
        require(target_dh - num / dh < Fraction(1, 1000) * target_dh, "collapsed Dh not tight")
        require(
            target_both - num / (dh + df0) < Fraction(1, 1000) * target_both,
            "collapsed both not tight",
        )

    print(
        f"      PASS: {len(subunit_cases)} sub-unit blowup cases and "
        f"{len(collapse_cases)} algebraic collapse cases verified."
    )


def verify_strict_regularization_transfer():
    """
    Verify the rho -> 0+ strict-regularization transfer (Remark 1 in proof.md):
    replacing (f, h) in B_L(R) by f_rho(x) = f(x) + (rho/2)(x - x_*)^2 and
    h_rho(x) = h(x) + (rho/L)(x - x_*)^2 yields (f_rho, h_rho) in underline{B}_L(R)
    with f_rho'' >= rho > 0 and (L*h_rho - f_rho)'' >= rho > 0 on every interval,
    while preserving exact finite-regime tightness and 1D blowup as rho -> 0+.
    """
    print("[5/5] Verifying Remark 1 (rho -> 0+ transfer into strict subclass underline{B}_L(R))...")

    def regularize_1d(f, h, L, x_star, rho):
        f_r = PiecewiseQuadratic1D(
            f.knots,
            [c + rho for c in f.curvatures],
            x_star,
            f.val(x_star),
            Fraction(0),
        )
        h_r = PiecewiseQuadratic1D(
            h.knots,
            [c + Fraction(2) * rho / L for c in h.curvatures],
            x_star,
            h.val(x_star),
            h.grad(x_star),
        )
        verify_BL_1d(f_r, h_r, L, x_star)
        for cf, ch in zip(f_r.curvatures, h_r.curvatures):
            require(cf >= rho and cf > 0, "f_rho must be strictly rho-strongly convex")
            require(L * ch - cf >= rho and L * ch - cf > 0, "L*h_rho - f_rho must be rho-strongly convex")
        return f_r, h_r

    # 1. Finite-regime tightness transfer (Witness 1 & Witness 2 on t = [1, 3], lam = 1/5)
    L = Fraction(1)
    lam = Fraction(1, 5)
    t_seq = [Fraction(1), Fraction(3)]
    delta = Fraction(1, 100000)
    eta = Fraction(1, 100000)
    rho = Fraction(1, 10000000000)
    for use_sm1, target in [(False, Fraction(5, 4)), (True, Fraction(10, 3))]:
        f0, h0 = build_witness_1_or_2(L, lam, t_seq, delta, eta, Fraction(1, 100), use_S_Nm1=use_sm1)
        fr, hr = regularize_1d(f0, h0, L, Fraction(0), rho)
        tr = run_iga_1d(fr, hr, Fraction(1), lam, t_seq)
        ratio = (fr.val(tr["x"][2]) - fr.val(Fraction(0))) / hr.bregman(Fraction(0), Fraction(1))
        require(ratio <= Fraction(10, 3), "strict regularized witness exceeded upper bound")
        require(target - ratio < Fraction(1, 500) * target, "strict regularized witness failed to approach target")

    # 2. 1D blowup transfer (Theorem 2(a) canonical lam = 1/L, t = [1, 3/2])
    f1, h1, x0, x_star, _, _ = build_f1_blowup_1d(
        Fraction(1), Fraction(1), [Fraction(1), Fraction(3, 2)], 1, Fraction(1, 10000000)
    )
    tr0 = run_iga_1d(f1, h1, x0, Fraction(1), [Fraction(1), Fraction(3, 2)])
    ratio0 = (f1.val(tr0["x"][2]) - f1.val(x_star)) / (
        h1.bregman(x_star, x0) + f1.val(x0) - f1.val(x_star)
    )
    fr1, hr1 = regularize_1d(f1, h1, Fraction(1), x_star, Fraction(1, 10000000000000))
    tr1 = run_iga_1d(fr1, hr1, x0, Fraction(1), [Fraction(1), Fraction(3, 2)])
    ratio1 = (fr1.val(tr1["x"][2]) - fr1.val(x_star)) / (
        hr1.bregman(x_star, x0) + fr1.val(x0) - fr1.val(x_star)
    )
    require(ratio1 > Fraction(10000), f"strict regularized 1D blowup too small: {ratio1}")
    require(
        abs(ratio1 - ratio0) < Fraction(1, 10000) * ratio0,
        f"strict regularized ratio drifted from base: {ratio1} vs {ratio0}",
    )

    print("      PASS: Strict subclass underline{B}_L(R) transfer verified in exact rationals.")


def main():
    verify_theorem_1()
    verify_theorem_2a()
    verify_theorem_2b()
    verify_theorem_2c()
    verify_theorem_3()
    verify_proposition_4()
    verify_strict_regularization_transfer()
    print("\nALL EXACT RATIONAL VERIFICATION CHECKS PASSED (0 floats, 0 asserts, -O safe).")


if __name__ == "__main__":
    main()
