#!/usr/bin/env python3
"""Zero-float, zero-tolerance exact rational verifier for the Malitsky-Tam (2020)
Forward-Reflected-Backward (FRB) exact stability frontier, relaxation-reflection
coupling law, three-operator sharpness, generalized-OGDA dichotomy, and
weighted-cross-term super-1/(2L) R-linear convergence theorems.

Uses ONLY Python 3 standard library exact arithmetic (fractions.Fraction,
exact multivariate polynomials over Q, and exact Q[sqrt(5)] arithmetic).
Zero float literals, zero float/complex/round calls, zero assert statements.
"""

from collections import defaultdict
from fractions import Fraction
import math
import sys


def require(condition, message):
    if not condition:
        raise RuntimeError("VERIFICATION FAILED: " + str(message))


class Poly:
    """Exact multivariate polynomial over Q."""

    def __init__(self, terms=None):
        self.t = {}
        if terms:
            for k, v in terms.items():
                fv = Fraction(v)
                if fv != 0:
                    nv = self.t.get(k, Fraction(0)) + fv
                    if nv == 0:
                        if k in self.t:
                            del self.t[k]
                    else:
                        self.t[k] = nv

    @staticmethod
    def const(v):
        return Poly({(): Fraction(v)})

    @staticmethod
    def var(name):
        return Poly({((name, 1),): Fraction(1)})

    def __add__(self, other):
        if not isinstance(other, Poly):
            other = Poly.const(other)
        r = dict(self.t)
        for k, v in other.t.items():
            nv = r.get(k, Fraction(0)) + v
            if nv == 0:
                if k in r:
                    del r[k]
            else:
                r[k] = nv
        return Poly(r)

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return Poly({k: -v for k, v in self.t.items()})

    def __sub__(self, other):
        if not isinstance(other, Poly):
            other = Poly.const(other)
        return self + (-other)

    def __rsub__(self, other):
        return Poly.const(other) - self

    def __mul__(self, other):
        if not isinstance(other, Poly):
            other = Poly.const(other)
        r = defaultdict(Fraction)
        for k1, v1 in self.t.items():
            for k2, v2 in other.t.items():
                d = dict(k1)
                for vn, e in k2:
                    d[vn] = d.get(vn, 0) + e
                key = tuple(sorted((vn, e) for vn, e in d.items() if e != 0))
                r[key] += v1 * v2
        return Poly(r)

    def __rmul__(self, other):
        return self * other

    def __pow__(self, n):
        require(isinstance(n, int) and n >= 0, "Exponent must be nonnegative int")
        res = Poly.const(1)
        base = self
        e = n
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def __eq__(self, other):
        if not isinstance(other, Poly):
            other = Poly.const(other)
        return self.t == other.t

    def subs(self, mapping):
        res = Poly()
        for k, v in self.t.items():
            term = Poly.const(v)
            for vn, e in k:
                if vn in mapping:
                    val = mapping[vn]
                    if not isinstance(val, Poly):
                        val = Poly.const(val)
                    term = term * (val ** e)
                else:
                    term = term * Poly({((vn, e),): Fraction(1)})
            res = res + term
        return res

    def coeffs_in(self, var):
        out = defaultdict(Poly)
        for k, v in self.t.items():
            deg = 0
            rest = []
            for vn, e in k:
                if vn == var:
                    deg = e
                else:
                    rest.append((vn, e))
            out[deg] = out[deg] + Poly({tuple(rest): v})
        return dict(sorted(out.items()))


class QSqrt5:
    """Exact element a + b*sqrt(5) in Q[sqrt(5)]."""

    def __init__(self, a, b=0):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o):
        if not isinstance(o, QSqrt5):
            o = QSqrt5(o)
        return QSqrt5(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        if not isinstance(o, QSqrt5):
            o = QSqrt5(o)
        return QSqrt5(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        if not isinstance(o, QSqrt5):
            o = QSqrt5(o)
        return QSqrt5(self.a * o.a + 5 * self.b * o.b, self.a * o.b + self.b * o.a)

    def __truediv__(self, o):
        if not isinstance(o, QSqrt5):
            o = QSqrt5(o)
        norm = o.a * o.a - 5 * o.b * o.b
        require(norm != 0, "Division by zero in Q[sqrt(5)]")
        return self * QSqrt5(o.a / norm, -o.b / norm)

    def __pow__(self, n):
        require(isinstance(n, int) and n >= 0, "Nonnegative exponent required")
        res = QSqrt5(1, 0)
        for _ in range(n):
            res = res * self
        return res

    def __eq__(self, o):
        if not isinstance(o, QSqrt5):
            o = QSqrt5(o)
        return self.a == o.a and self.b == o.b

    def is_positive(self):
        # Exact sign of a + b*sqrt(5) > 0
        if self.a >= 0 and self.b >= 0:
            return self.a > 0 or self.b > 0
        if self.a <= 0 and self.b <= 0:
            return False
        if self.a > 0 and self.b < 0:
            return self.a * self.a > 5 * self.b * self.b
        # self.a < 0 and self.b > 0
        return 5 * self.b * self.b > self.a * self.a


def c_add(z1, z2):
    return (z1[0] + z2[0], z1[1] + z2[1])


def c_sub(z1, z2):
    return (z1[0] - z2[0], z1[1] - z2[1])


def c_mul(z1, z2):
    return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])


def c_conj(z):
    return (z[0], -z[1])


def c_abs2(z):
    return z[0] * z[0] + z[1] * z[1]


def c_div(z1, z2):
    d = c_abs2(z2)
    require(d != 0, "Complex rational division by zero")
    num = c_mul(z1, c_conj(z2))
    return (num[0] / d, num[1] / d)


def cleared_jury(D, P, Q):
    """Exact cleared-denominator Schur-Cohn polynomial J(D, P, Q) for D*z^2 + P*z + Q = 0."""
    d2_minus_q2 = c_abs2(D) - c_abs2(Q)
    p_dbar_minus_pbar_q = c_sub(c_mul(P, c_conj(D)), c_mul(c_conj(P), Q))
    return d2_minus_q2 * d2_minus_q2 - c_abs2(p_dbar_minus_pbar_q)


def run_rgfrb_skew_2d(rho, theta, u, g, steps, x_prev, x_cur):
    """Exact rational 2D R-GFRB iteration on A = g*L*J, B = L*J (u = lambda*L)."""
    D = (Fraction(1), u * g)
    for _ in range(steps):
        # arg = x_cur - (1 + theta)*u*J*x_cur + theta*u*J*x_prev
        # J*(a, b) = (-b, a) = i * (a + i*b)
        b_cur = (-x_cur[1], x_cur[0])
        b_prev = (-x_prev[1], x_prev[0])
        arg = (
            x_cur[0] - (1 + theta) * u * b_cur[0] + theta * u * b_prev[0],
            x_cur[1] - (1 + theta) * u * b_cur[1] + theta * u * b_prev[1],
        )
        z_next = c_div(arg, D)
        x_next = (
            (1 - rho) * x_cur[0] + rho * z_next[0],
            (1 - rho) * x_cur[1] + rho * z_next[1],
        )
        x_prev, x_cur = x_cur, x_next
    return x_prev, x_cur


def run_3op_frb_2d(rho, b, c, g, B_sign, C_sign, steps, x_prev, x_cur):
    """Exact rational 2D R-3FRB iteration on A = (g/lam)*J, B = B_sign*L1*J,
    C = (L2/2)*(I + C_sign*J), with b = lam*L1, c = lam*L2, theta = 1/rho.
    """
    th = Fraction(1) / rho
    D = (Fraction(1), g)
    for _ in range(steps):
        # lam*B(x) = B_sign * b * (-x1, x0)
        lb_cur = (-B_sign * b * x_cur[1], B_sign * b * x_cur[0])
        lb_prev = (-B_sign * b * x_prev[1], B_sign * b * x_prev[0])
        # lam*C(x) = (c/2) * (x0 - C_sign*x1, x1 + C_sign*x0)
        lc_cur = (
            Fraction(1, 2) * c * (x_cur[0] - C_sign * x_cur[1]),
            Fraction(1, 2) * c * (x_cur[1] + C_sign * x_cur[0]),
        )
        arg = (
            x_cur[0] - (1 + th) * lb_cur[0] + th * lb_prev[0] - lc_cur[0],
            x_cur[1] - (1 + th) * lb_cur[1] + th * lb_prev[1] - lc_cur[1],
        )
        z_next = c_div(arg, D)
        x_next = (
            (1 - rho) * x_cur[0] + rho * z_next[0],
            (1 - rho) * x_cur[1] + rho * z_next[1],
        )
        x_prev, x_cur = x_cur, x_next
    return x_prev, x_cur


def verify_lemma_2_1():
    """Verify exact quadratic Schur-Cohn factorization (SC) symbolically."""
    a1, b1, a2, b2 = [Poly.var(v) for v in ["a1", "b1", "a2", "b2"]]
    pr, pi = -(a1 + a2), -(b1 + b2)
    qr, qi = a1 * a2 - b1 * b2, a1 * b2 + b1 * a2
    q2 = qr ** 2 + qi ** 2
    dr = pr - (pr * qr + pi * qi)
    di = pi - (pr * qi - pi * qr)
    lhs = (1 - q2) ** 2 - (dr ** 2 + di ** 2)

    r1 = a1 ** 2 + b1 ** 2
    r2 = a2 ** 2 + b2 ** 2
    m_re = 1 - (a1 * a2 + b1 * b2)
    m_im = a1 * b2 - b1 * a2
    rhs = (1 - r1) * (1 - r2) * (m_re ** 2 + m_im ** 2)
    require(lhs == rhs, "Lemma 2.1 Schur-Cohn identity (SC) failed")

    # Auxiliary identity in proof of Lemma 2.1
    rv1, rv2 = Poly.var("r1"), Poly.var("r2")
    aux_l = (1 - rv1 * rv2) ** 2 - rv1 * (1 - rv2) ** 2 - rv2 * (1 - rv1) ** 2
    aux_r = (1 - rv1) * (1 - rv2) * (1 + rv1 * rv2)
    require(aux_l == aux_r, "Lemma 2.1 auxiliary identity failed")
    return 2


def verify_theorem_1():
    """Verify Theorem 1(a), 1(b), and 1(c) symbolically and on exact rational trajectories."""
    checks = 0
    rho, th, u, g = [Poly.var(v) for v in ["rho", "th", "u", "g"]]

    # --- Theorem 1(a): General cleared Jury polynomial and c2 factorization ---
    K = (1 - rho) * g - rho * (1 + th)
    P_re = Poly.const(-1)
    P_im = -u * K
    D_re, D_im = Poly.const(1), u * g
    Q_re, Q_im = Poly.const(0), -rho * th * u
    # P*D_bar - P_bar*Q
    diff_re = (P_re * D_re + P_im * D_im) - (P_re * Q_re + P_im * Q_im)
    diff_im = (P_im * D_re - P_re * D_im) - (P_re * Q_im - P_im * Q_re)
    d2_m_q2 = (D_re ** 2 + D_im ** 2) - (Q_re ** 2 + Q_im ** 2)
    J_gen = d2_m_q2 ** 2 - (diff_re ** 2 + diff_im ** 2)

    u_coeffs = J_gen.coeffs_in("u")
    require(set(u_coeffs.keys()) == {2, 4}, "J_gen must have only u^2 and u^4 terms")
    c2_expected = rho * (g + 1) * ((2 - rho) * g + rho * (2 * th - 1))
    require(u_coeffs[2] == c2_expected, "Theorem 1(a) c2 factorization mismatch")
    checks += 2

    # Check c2 at g_mid = -1 + (1 - rho*th)/(2 - rho) with cleared denominator (2 - rho):
    # Multiply c2 by (2 - rho) and substitute (2 - rho)*g = -(2 - rho) + (1 - rho*th) = rho - 1 - rho*th
    G_mid_num = rho - 1 - rho * th
    c2_cleared = rho * (G_mid_num + (2 - rho)) * (G_mid_num + rho * (2 * th - 1))
    c2_mid_expected = -rho * ((1 - rho * th) ** 2)
    require(c2_cleared == c2_mid_expected, "Theorem 1(a) c2(g_mid) mismatch")
    checks += 1

    # Concrete off-hyperbola witnesses (naive relaxation theta=1, unrelaxed theta!=1, general)
    off_curve_cases = [
        (Fraction(1, 2), Fraction(1)),
        (Fraction(3, 4), Fraction(1)),
        (Fraction(5, 4), Fraction(1)),
        (Fraction(3, 2), Fraction(1)),
        (Fraction(1), Fraction(1, 2)),
        (Fraction(1), Fraction(3, 4)),
        (Fraction(1), Fraction(5, 4)),
        (Fraction(1), Fraction(3, 2)),
        (Fraction(1, 2), Fraction(3, 2)),
        (Fraction(3, 2), Fraction(1, 2)),
    ]
    for rv, tv in off_curve_cases:
        g_mid = Fraction(-1) + (1 - rv * tv) / (2 - rv)
        require(g_mid + 1 != 0, "g_mid must give unique zero")
        # Evaluate c2 and c4 exactly at (rv, tv, g_mid)
        c2_val = -rv * ((1 - rv * tv) ** 2) / (2 - rv)
        require(c2_val < 0, "c2(g_mid) must be strictly negative")
        # Choose a small rational step u_test where J(u_test) < 0
        # Compute c4 numerically (exact Fraction) by evaluating J at u = 1 minus c2
        Kv = (1 - rv) * g_mid - rv * (1 + tv)
        J_at_1 = cleared_jury((Fraction(1), g_mid), (Fraction(-1), -Kv), (Fraction(0), -rv * tv))
        c4_val = J_at_1 - c2_val
        if c4_val <= 0:
            u_test = Fraction(1, 5)
        else:
            # Need u^2 < -c2 / c4; pick exact rational u_test cleanly below bound
            ratio = (-c2_val) / c4_val
            # Find power of 2 denominator so u_test^2 < ratio / 2
            den = 2
            while Fraction(1, den * den) >= ratio / 2:
                den *= 2
            u_test = Fraction(1, den)
        Jv = cleared_jury(
            (Fraction(1), u_test * g_mid),
            (Fraction(-1), -u_test * Kv),
            (Fraction(0), -rv * tv * u_test),
        )
        require(Jv < 0, f"Theorem 1(a) Jury not negative for rho={rv}, th={tv}")
        # Verify exact rational trajectory norm growth!
        # Start with (x_{-1}, x_0) = ((1, 0), (1, 0)); iterate enough steps to confirm > 4x initial norm^2
        # Since c2 ~ O(1), u_test may be small; pick a larger u_sim still strictly inside J < 0 for fast blow-up
        u_sim = u_test
        if c4_val > 0:
            # Grow u_sim while staying <= sqrt(-c2 / (2*c4))
            while (u_sim * 2) ** 2 < (-c2_val) / (2 * c4_val) and u_sim < Fraction(1, 2):
                u_sim *= 2
        else:
            u_sim = Fraction(1, 2)
        Jv_sim = cleared_jury(
            (Fraction(1), u_sim * g_mid),
            (Fraction(-1), -u_sim * Kv),
            (Fraction(0), -rv * tv * u_sim),
        )
        require(Jv_sim < 0, "Simulated step must satisfy J < 0")
        # Iterate exact 2D recurrence until ||x_k||^2 > 16 (initial ||x_0||^2 = 1)
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        blew_up = False
        for _ in range(1200):
            xp, xc = run_rgfrb_skew_2d(rv, tv, u_sim, g_mid, 1, xp, xc)
            if c_abs2(xc) > 16:
                blew_up = True
                break
        require(blew_up, f"Expected blow-up for off-hyperbola rho={rv}, th={tv}, u={u_sim}")
        checks += 1

    # Out-of-range relaxation rho not in (0, 2) on A = N_{0}, B = 0: x_k = (1 - rho)^k x_0
    for rv in [Fraction(-1, 2), Fraction(0), Fraction(2), Fraction(5, 2)]:
        x = Fraction(1)
        for _ in range(20):
            x = (1 - rv) * x
        if rv == 0:
            require(x == 1, "rho=0 must stall")
        elif rv == 2:
            require(x == 1 and (1 - rv) == -1, "rho=2 must period-2 oscillate")
        else:
            require(x * x > 1000, f"rho={rv} must diverge exponentially")
        checks += 1

    # --- Theorem 1(b): Exact master Lyapunov identity (1.5) & coercivity (1.7) ---
    # Check Hilbert-space algebraic identity (1.5) symbolically via 1D real coordinates
    # (every 2-inner-product identity in a real Hilbert space is verified on R^4 independent coordinates!)
    # Even better: verify the exact scalar-product coefficient table for (1.4)-(1.5) in Q[rho, lam, L, ...]
    # Let vectors be: xk, x1 (=x_{k+1}), x0 (=x_{k-1}), bk (=B x_k), b1 (=B x_{k+1}), b0 (=B x_{k-1}), with x* = 0, B x* = 0.
    # On each coordinate j, inner product is sum of products; verifying 1 coordinate symbolically verifies all of H!
    xk, x1, x0, bk, b1, b0, lam, L_s = [Poly.var(v) for v in ["xk", "x1", "x0", "bk", "b1", "b0", "lam", "L"]]
    # Clear rho: multiply (1.4) by rho!
    # z1 = (1/rho)*x1 - ((1-rho)/rho)*xk => rho*z1 = x1 - (1-rho)*xk, rho*(xk - z1) = xk - x1.
    # Term1 * rho = 2*(xk - x1)*(x1 - (1-rho)*xk)
    t1_c = 2 * (xk - x1) * (x1 - (1 - rho) * xk)
    t1_exp = rho * (xk ** 2 - x1 ** 2) - (2 - rho) * ((x1 - xk) ** 2)
    require(t1_c == t1_exp, "Theorem 1(b) first inner-product identity failed")
    # Term2 * rho = -2*lam*rho*bk*(x1 - (1-rho)*xk)
    t2_c = -2 * lam * rho * bk * (x1 - (1 - rho) * xk)
    t2_exp = rho * (-2 * lam * b1 * x1 + 2 * lam * (b1 - bk) * x1 + 2 * lam * (1 - rho) * bk * xk)
    require(t2_c == t2_exp, "Theorem 1(b) second inner-product identity failed")
    # Term3 * rho = -2*lam*(bk - b0)*(x1 - (1-rho)*xk) = -2*lam*(bk - b0)*(rho*xk + (x1 - xk))
    t3_c = -2 * lam * (bk - b0) * (x1 - (1 - rho) * xk)
    t3_exp = -2 * lam * rho * (bk - b0) * xk - 2 * lam * (bk - b0) * (x1 - xk)
    require(t3_c == t3_exp, "Theorem 1(b) third inner-product identity failed")
    # Coercivity redundancy identity: 1 - rho*(2 - rho)/2 == (1 + (rho - 1)^2)/2
    coerc_l = 1 - Fraction(1, 2) * rho * (2 - rho)
    coerc_r = Fraction(1, 2) * (1 + (rho - 1) ** 2)
    require(coerc_l == coerc_r, "Theorem 1(b) coercivity redundancy identity failed")
    # Coercivity square completion (cleared by rho):
    # rho*n1^2 - 2*rho*u*n0*n1 + u*n0^2 == rho*(1 - rho*u)*n1^2 + u*(n0 - rho*n1)^2
    n0, n1 = Poly.var("n0"), Poly.var("n1")
    sq_l = rho * (n1 ** 2) - 2 * rho * u * n0 * n1 + u * (n0 ** 2)
    sq_r = rho * (1 - rho * u) * (n1 ** 2) + u * ((n0 - rho * n1) ** 2)
    require(sq_l == sq_r, "Theorem 1(b) coercivity square completion failed")
    checks += 5

    # Verify exact Lyapunov monotonicity (1.6a) and (1.6b) on a 2D nonlinear piecewise-monotone operator!
    # B(x1, x2) = (max(0, x1) - x2, x1 + max(0, x2)) * (1/2) -> check Lipschitz <= 1 and monotone!
    # Wait: exact Lipschitz constant of (1/2)*(max(0, x1) - x2, x1 + max(0, x2)) is <= sqrt(3)/2 < 1 (since
    # (d1 - dy)^2 + (dx + d2)^2 <= 2(dx^2 + dy^2) + 2|dx||dy| <= 3(dx^2 + dy^2), times 1/4 gives 3/4 < 1!).
    # So L = 1 is a valid exact rational Lipschitz constant! And <B(x)-B(y), x-y> = (1/2)*(d1*dx + d2*dy) >= 0!
    def B_nl(x):
        return (
            Fraction(1, 2) * ((x[0] if x[0] > 0 else Fraction(0)) - x[1]),
            Fraction(1, 2) * (x[0] + (x[1] if x[1] > 0 else Fraction(0))),
        )

    for rv in [Fraction(1, 2), Fraction(1), Fraction(3, 2)]:
        u_in = (2 - rv) / 2 - Fraction(1, 10)
        th_c = Fraction(1) / rv
        # A = (1/2) J (skew, maximally monotone), resolvent (1 + i*(u_in/2))^{-1}
        D_nl = (Fraction(1), u_in * Fraction(1, 2))
        xp = (Fraction(3, 2), Fraction(-1, 2))
        xc = (Fraction(-1, 3), Fraction(5, 4))
        for _ in range(25):
            bp = B_nl(xp)
            bc = B_nl(xc)
            arg = (
                xc[0] - (1 + th_c) * u_in * bc[0] + th_c * u_in * bp[0],
                xc[1] - (1 + th_c) * u_in * bc[1] + th_c * u_in * bp[1],
            )
            zn = c_div(arg, D_nl)
            xn = ((1 - rv) * xc[0] + rv * zn[0], (1 - rv) * xc[1] + rv * zn[1])
            bn = B_nl(xn)
            # Compute V_k and V_{k+1} (with x* = 0, B(0) = 0, L = 1)
            dot_c = (bc[0] - bp[0]) * xc[0] + (bc[1] - bp[1]) * xc[1]
            dot_n = (bn[0] - bc[0]) * xn[0] + (bn[1] - bc[1]) * xn[1]
            dx_c = c_abs2(c_sub(xc, xp))
            dx_n = c_abs2(c_sub(xn, xc))
            bk_c = 2 * u_in * (bc[0] * xc[0] + bc[1] * xc[1])
            bk_n = 2 * u_in * (bn[0] * xn[0] + bn[1] * xn[1])
            Vk = c_abs2(xc) - 2 * u_in * dot_c + (u_in / rv) * dx_c
            Vn = c_abs2(xn) - 2 * u_in * dot_n + (u_in / rv) * dx_n
            if rv < 1:
                Vk += (1 - rv) * bk_c
                Vn += (1 - rv) * bk_n
            require(Vk >= Fraction(1, 2) * c_abs2(xc), "Coercivity lower bound failed")
            require(
                Vn <= Vk - ((2 - rv - 2 * u_in) / rv) * dx_n,
                f"Nonlinear Lyapunov descent failed for rho={rv}",
            )
            xp, xc = xc, xn
        checks += 1

    # --- Theorem 1(c): Exact factorization (1.1), (1.2), and period-4 / blow-up witnesses ---
    # Substitute rho*th = 1 directly into J_gen via Poly
    K_c = (1 - rho) * g - rho - 1
    P_im_c = -u * K_c
    dr_c = (-1 + P_im_c * u * g) - (-P_im_c * u)
    di_c = (P_im_c + u * g) - u
    J_curve = (1 + (u ** 2) * (g ** 2 - 1)) ** 2 - (dr_c ** 2 + di_c ** 2)
    J_curve_exp = rho * ((g + 1) ** 2) * (u ** 2) * (
        (2 - rho) + (u ** 2) * ((2 - rho) * (g ** 2) - 2 * rho * g - (2 + rho))
    )
    require(J_curve == J_curve_exp, "Theorem 1(c) factorization (1.1) failed")

    # Square completion in g (cleared by (2 - rho))
    sq_g_l = (2 - rho) * ((2 - rho) * (g ** 2) - 2 * rho * g - (2 + rho))
    sq_g_r = ((2 - rho) * g - rho) ** 2 - 4
    require(sq_g_l == sq_g_r, "Theorem 1(c) g-minimization square completion failed")

    # Direct substitution of g* = rho/(2 - rho) into computed J_curve (cleared by (2 - rho)^4)!
    # Substitute g -> rho/(2 - rho) homogenizing degree 4 in (2 - rho) via J_curve.coeffs_in("g"):
    J_curve_hom = Poly.const(0)
    for d_g, coeff_poly in J_curve.coeffs_in("g").items():
        require(d_g <= 4, f"Unexpected degree in g: {d_g}")
        J_curve_hom = J_curve_hom + coeff_poly * (rho ** d_g) * ((2 - rho) ** (4 - d_g))
    J_12_r = 4 * rho * (u ** 2) * (2 - rho) * ((2 - rho) - 2 * u) * ((2 - rho) + 2 * u)
    require(J_curve_hom == J_12_r, "Theorem 1(c) direct substitution g* = rho/(2 - rho) into J_curve failed")
    checks += 3

    # Exact rational trajectory checks across 7 values of rho in (0, 2)
    for rv in [
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(1),
        Fraction(5, 4),
        Fraction(3, 2),
        Fraction(7, 4),
    ]:
        g_star = rv / (2 - rv)
        u_crit = (2 - rv) / 2
        th_c = Fraction(1) / rv

        # 1) Exact boundary u = (2 - rho)/2: period-4 rotation x_k = (-J)^k x_0
        # Initialize x_{-1} = (0, 1) = i, x_0 = (1, 0) = 1 so x_k = (-i)^k!
        xp, xc = (Fraction(0), Fraction(1)), (Fraction(1), Fraction(0))
        expected_cycle = [
            (Fraction(0), Fraction(-1)),
            (Fraction(-1), Fraction(0)),
            (Fraction(0), Fraction(1)),
            (Fraction(1), Fraction(0)),
        ]
        for step in range(40):
            xp, xc = run_rgfrb_skew_2d(rv, th_c, u_crit, g_star, 1, xp, xc)
            require(
                xc == expected_cycle[step % 4],
                f"Period-4 mismatch at rho={rv}, step={step}: got {xc}",
            )
            require(c_abs2(xc) == 1, "Period-4 norm must remain identically 1")

        # 2) Strictly outside frontier u = u_crit + 1/10: J < 0 AND exact rational blow-up
        u_out = u_crit + Fraction(1, 10)
        K_out = (1 - rv) * g_star - rv - 1
        J_out = cleared_jury(
            (Fraction(1), u_out * g_star),
            (Fraction(-1), -u_out * K_out),
            (Fraction(0), -u_out),
        )
        require(J_out < 0, f"Expected J < 0 outside frontier for rho={rv}")
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_rgfrb_skew_2d(rv, th_c, u_out, g_star, 80, xp, xc)
        require(c_abs2(xc) > 1000, f"Expected exponential blow-up for rho={rv}, u={u_out}")

        # 3) Negative control strictly inside frontier u = u_crit - 1/20: J > 0, |Q| < |D|, and decay
        u_in = u_crit - Fraction(1, 20)
        D_in = (Fraction(1), u_in * g_star)
        Q_in = (Fraction(0), -u_in)
        J_in = cleared_jury(D_in, (Fraction(-1), -u_in * K_out), Q_in)
        require(J_in > 0 and c_abs2(Q_in) < c_abs2(D_in), f"Expected stability inside for rho={rv}")
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_rgfrb_skew_2d(rv, th_c, u_in, g_star, 160, xp, xc)
        require(c_abs2(xc) < Fraction(1, 100), f"Expected strict decay inside frontier for rho={rv}")
        checks += 3

    return checks


def verify_theorem_2():
    """Verify Theorem 2(a), 2(b), and 2(c) symbolically and on exact rational trajectories."""
    checks = 0
    rho, b, c, eps, lam, L2 = [Poly.var(v) for v in ["rho", "b", "c", "eps", "lam", "L2"]]

    # --- Theorem 2(a): Cocoercive square completion identity ---
    # Multiply by 2*rho*L2 to stay polynomial:
    # -4*lam*rho^2*C^2 - 4*lam*rho*L2*C*dx == -lam*(2*rho*C + L2*dx)^2 + lam*L2^2*dx^2
    Cv, dx = Poly.var("Cv"), Poly.var("dx")
    co_l = -4 * lam * (rho ** 2) * (Cv ** 2) - 4 * lam * rho * L2 * Cv * dx
    co_r = -lam * ((2 * rho * Cv + L2 * dx) ** 2) + lam * (L2 ** 2) * (dx ** 2)
    require(co_l == co_r, "Theorem 2(a) cocoercive square completion failed")
    checks += 1

    # --- Theorem 2(b): Exact cleared Jury polynomial (2.3) ---
    # D = 1 - i*b, P = -(1 - c/2) - i*(2*b + c/2), Q = i*b
    D_re, D_im = Poly.const(1), -b
    P_re, P_im = -(1 - Fraction(1, 2) * c), -(2 * b + Fraction(1, 2) * c)
    Q_re, Q_im = Poly.const(0), b
    d2_m_q2 = (D_re ** 2 + D_im ** 2) - (Q_re ** 2 + Q_im ** 2)
    require(d2_m_q2 == Poly.const(1), "Theorem 2(b) |D|^2 - |Q|^2 must be identically 1")
    dr = (P_re * D_re + P_im * D_im) - (P_re * Q_re + P_im * Q_im)
    di = (P_im * D_re - P_re * D_im) - (P_re * Q_im - P_im * Q_re)
    s_poly = 2 * b + Fraction(1, 2) * c
    require(dr == (s_poly - 1) * (2 * b + 1), "Theorem 2(b) real part mismatch")
    require(di == -s_poly, "Theorem 2(b) imag part mismatch")
    J3 = d2_m_q2 ** 2 - (dr ** 2 + di ** 2)
    J3_exp = 1 - s_poly ** 2 - ((s_poly - 1) ** 2) * ((2 * b + 1) ** 2)
    require(J3 == J3_exp, "Theorem 2(b) Jury identity (2.3) failed")
    checks += 4

    # Exact cocoercivity equality of C = (L2/2)*(I - J) on arbitrary (x1, x2)
    x1, x2 = Poly.var("x1"), Poly.var("x2")
    # C(x1, x2) = (L2/2)*(x1 + x2, x2 - x1)
    cx1 = Fraction(1, 2) * L2 * (x1 + x2)
    cx2 = Fraction(1, 2) * L2 * (x2 - x1)
    require(cx1 ** 2 + cx2 ** 2 == L2 * (cx1 * x1 + cx2 * x2), "C cocoercivity equality failed")
    checks += 1

    # Exact rational 2D trajectory tests across boundary, outside, and inside (b, c) pairs at rho = 1
    boundary_pairs = [
        (Fraction(0), Fraction(2)),
        (Fraction(1, 8), Fraction(3, 2)),
        (Fraction(1, 4), Fraction(1)),
        (Fraction(3, 8), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(0)),
    ]
    for bv, cv in boundary_pairs:
        require(2 * bv + Fraction(1, 2) * cv == 1, "Boundary pair must satisfy s = 1")
        # 1) Boundary s = 1: exact period-4 orbit z_1 = +i -> x_k = J^k x_0
        # Init x_{-1} = (0, -1) = -i, x_0 = (1, 0) = 1 so x_k = i^k!
        xp, xc = (Fraction(0), Fraction(-1)), (Fraction(1), Fraction(0))
        cycle_pos = [
            (Fraction(0), Fraction(1)),
            (Fraction(-1), Fraction(0)),
            (Fraction(0), Fraction(-1)),
            (Fraction(1), Fraction(0)),
        ]
        for step in range(40):
            xp, xc = run_3op_frb_2d(Fraction(1), bv, cv, -bv, -1, -1, 1, xp, xc)
            require(
                xc == cycle_pos[step % 4],
                f"3-op period-4 mismatch at (b,c)=({bv},{cv}), step={step}",
            )
            require(c_abs2(xc) == 1, "3-op period-4 norm must remain 1")

        # 2) Outside s > 1: scale (bv, cv) by 11/10 -> s = 11/10 > 1 -> J3 < 0 & blow-up
        bo, co = bv * Fraction(11, 10), cv * Fraction(11, 10)
        so = 2 * bo + Fraction(1, 2) * co
        J3_o = 1 - so * so - (so - 1) ** 2 * (2 * bo + 1) ** 2
        require(J3_o < 0, "Expected J3 < 0 for s > 1")
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_3op_frb_2d(Fraction(1), bo, co, -bo, -1, -1, 80, xp, xc)
        require(c_abs2(xc) > 1000, f"Expected 3-op blow-up at (b,c)=({bo},{co})")

        # 3) Negative control inside s < 1: scale (bv, cv) by 9/10 -> decay
        bi, ci = bv * Fraction(9, 10), cv * Fraction(9, 10)
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_3op_frb_2d(Fraction(1), bi, ci, -bi, -1, -1, 120, xp, xc)
        require(c_abs2(xc) < Fraction(1, 100), f"Expected 3-op decay at (b,c)=({bi},{ci})")
        checks += 3

    # --- Theorem 2(c): Exact L1 = 0 rational cocoercive sharpness identity (2.4) ---
    D2 = 1 + eps ** 2
    G = c * (rho - 1) * eps
    num_re = (1 - rho) * D2 * (2 - rho) + rho * (2 - rho) * (D2 - c * (eps ** 2))
    num_im = (1 - rho) * D2 * G - rho * (2 - rho) * c * eps
    den_re = D2 * (2 - rho)
    den_im = D2 * G
    lhs_24 = (num_re ** 2 + num_im ** 2) - (den_re ** 2 + den_im ** 2)
    rhs_24 = (
        rho
        * c
        * (2 - rho)
        * (eps ** 2)
        * (
            (c - 2 * (2 - rho))
            + (2 - rho) * (rho * c - 2) * (eps ** 2)
            - c * ((1 - rho) ** 2) * (eps ** 4)
        )
    )
    require(lhs_24 == rhs_24, "Theorem 2(c) identity (2.4) failed")
    checks += 1

    # Verify exact cocoercivity equality of C_eps = L2*eps*(eps*I + J)/(1 + eps^2)
    # Clear (1 + eps^2)^2: ||eps*(eps*I + J) x||^2 == (1 + eps^2) * <eps*(eps*I + J) x, x>
    cx1_e = eps * (eps * x1 - x2)
    cx2_e = eps * (eps * x2 + x1)
    require(
        cx1_e ** 2 + cx2_e ** 2 == (1 + eps ** 2) * (cx1_e * x1 + cx2_e * x2),
        "C_eps cocoercivity equality failed",
    )
    checks += 1

    # Concrete rational witnesses across all rho in (0, 2) for c = 2*(2 - rho) + 1/10
    for rv in [
        Fraction(1, 4),
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(1),
        Fraction(5, 4),
        Fraction(3, 2),
        Fraction(7, 4),
    ]:
        cv = 2 * (2 - rv) + Fraction(1, 10)
        ev = Fraction(1, 50)
        gv = cv * (rv - 1) * ev / (2 - rv)
        # M = (1 - rv) + rv * (1 - lc) / (1 + i*gv)
        lc = (cv * ev * ev / (1 + ev * ev), cv * ev / (1 + ev * ev))
        M_val = c_add(
            (1 - rv, Fraction(0)),
            c_mul((rv, Fraction(0)), c_div(c_sub((Fraction(1), Fraction(0)), lc), (Fraction(1), gv))),
        )
        require(c_abs2(M_val) > 1, f"Theorem 2(c) |M|^2 > 1 failed at rho={rv}")
        # Negative control: at c_in = 2*(2 - rv) - 1/10, check |M|^2 < 1
        cv_in = 2 * (2 - rv) - Fraction(1, 10)
        gv_in = cv_in * (rv - 1) * ev / (2 - rv)
        lc_in = (cv_in * ev * ev / (1 + ev * ev), cv_in * ev / (1 + ev * ev))
        M_in = c_add(
            (1 - rv, Fraction(0)),
            c_mul((rv, Fraction(0)), c_div(c_sub((Fraction(1), Fraction(0)), lc_in), (Fraction(1), gv_in))),
        )
        require(c_abs2(M_in) < 1, f"Theorem 2(c) negative control |M|^2 < 1 failed at rho={rv}")
        checks += 2

    # Symmetric-gradient gap identity: 2/rho - 2*(2 - rho) == 2*(rho - 1)^2 / rho
    require(2 - 2 * rho * (2 - rho) == 2 * ((rho - 1) ** 2), "Symmetric gap identity failed")

    # Generalized period-4 line for rho != 1: A = (gamma/lam)*J, B = L1*J, C = (L2/2)*(I + J), z = -i
    gam = 1 - b - Fraction(1, 2) * rho * c
    # Char poly at z = -i: -(1 + i*gam) + i*(1 - rho*c/2 + i*((1-rho)*gam - (rho+1)*b - rho*c/2)) - i*b
    re_at_mi = -1 - ((1 - rho) * gam - (rho + 1) * b - Fraction(1, 2) * rho * c)
    im_at_mi = -gam + (1 - Fraction(1, 2) * rho * c) - b
    require(im_at_mi == Poly.const(0), "Generalized period-4 imag part must vanish")
    require(
        re_at_mi == -(2 - rho) + 2 * b + Fraction(1, 2) * rho * (2 - rho) * c,
        "Generalized period-4 real part mismatch",
    )
    # Concrete period-4 trajectory check at rho = 1/2, b = 1/5, c = 44/15 (> 11/5 = 2*(2 - 1/2 - 2/5)!)
    rv_b, bv_b = Fraction(1, 2), Fraction(1, 5)
    cv_b = Fraction(2) * (2 - rv_b - 2 * bv_b) / (rv_b * (2 - rv_b))
    require(cv_b == Fraction(44, 15) and cv_b > 2 * (2 - rv_b - 2 * bv_b), "Bulge value check failed")
    gv_b = 1 - bv_b - Fraction(1, 2) * rv_b * cv_b
    xp, xc = (Fraction(0), Fraction(1)), (Fraction(1), Fraction(0))
    cycle_neg = [
        (Fraction(0), Fraction(-1)),
        (Fraction(-1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(1), Fraction(0)),
    ]
    for step in range(20):
        xp, xc = run_3op_frb_2d(rv_b, bv_b, cv_b, gv_b, 1, 1, 1, xp, xc)
        require(xc == cycle_neg[step % 4], "Generalized period-4 orbit mismatch")
    checks += 3

    return checks


def verify_theorem_3():
    """Verify Theorem 3 (A = a*I >= 0 / Generalized OGDA dichotomy & half-golden-ratio maximizer)."""
    checks = 0
    A, X, Y, th, R2, u = [Poly.var(v) for v in ["A", "X", "Y", "th", "R2", "u"]]

    # 1) Exact formula (3.3) at A = 0, B = L*J
    J_33_l = (1 - (th ** 2) * (u ** 2)) ** 2 - (1 - th * (1 + th) * (u ** 2)) ** 2 - u ** 2
    J_33_r = (u ** 2) * ((2 * th - 1) - (th ** 2) * (2 * th + 1) * (u ** 2))
    require(J_33_l == J_33_r, "Theorem 3 identity (3.3) failed")

    # 2) Exact decomposition (3.4) in Q[A, X, R2, th]
    D = 1 + A
    P_re = -1 + (1 + th) * X
    P_im = (1 + th) * Y
    Q_re = -th * X
    Q_im = -th * Y
    pq_re = P_re * Q_re + P_im * Q_im
    pq_im = P_re * Q_im - P_im * Q_re
    dr = D * P_re - pq_re
    di = D * P_im - pq_im
    J_raw = (D ** 2 - (th ** 2) * (X ** 2 + Y ** 2)) ** 2 - (dr ** 2 + di ** 2)
    # Substitute Y^(2k) -> (R2 - X^2)^k
    J_sub = Poly()
    for k, v in J_raw.t.items():
        yd = 0
        rest = []
        for vn, e in k:
            if vn == "Y":
                yd = e
            else:
                rest.append((vn, e))
        require(yd % 2 == 0, "J_raw must be even in Y")
        J_sub = J_sub + Poly({tuple(rest): v}) * ((R2 - X ** 2) ** (yd // 2))

    J0 = (
        A * ((A + 1) ** 2) * (A + 2)
        + R2 * ((2 * th - 1) - 2 * A * (1 + th ** 2) - (A ** 2) * (1 + 2 * th + 3 * (th ** 2)))
        - (th ** 2) * (2 * th + 1) * (R2 ** 2)
    )
    J_34_exp = J0 + 2 * X * (1 + A * (1 + th)) * ((1 + A) - th * (1 + th) * R2)
    require(J_sub == J_34_exp, "Theorem 3 identity (3.4) failed")

    # 3) Key positivity identities in Theorem 3 proof
    require(th * (2 * th + 1) - (1 + th) * (2 * th - 1) == Poly.const(1), "X-coeff positivity identity failed")
    # Endpoint R2 = u_OG^2 = (2*th - 1)/(th^2*(2*th + 1)): clear denominator th^2*(2*th + 1)
    den_og = (th ** 2) * (2 * th + 1)
    num_og = 2 * th - 1
    J0_end_cleared = (
        den_og * A * ((A + 1) ** 2) * (A + 2)
        + num_og * (-2 * A * (1 + th ** 2) - (A ** 2) * (1 + 2 * th + 3 * (th ** 2)))
    )
    J0_end_exp = A * (
        2 * (2 * (th ** 2) - 2 * th + 1)
        + (4 * (th ** 3) + 4 * (th ** 2) + 1) * A
        + 4 * den_og * (A ** 2)
        + den_og * (A ** 3)
    )
    require(J0_end_cleared == J0_end_exp, "Theorem 3 endpoint positivity decomposition failed")
    require(2 * (th ** 2) - 2 * th + 1 == (th - 1) ** 2 + th ** 2, "SOS identity for 2*th^2 - 2*th + 1 failed")
    checks += 5

    # 4) Exact derivative numerator and Q[sqrt(5)] verification of half-golden-ratio maximizer!
    # Derivative numerator of f(th) = (2*th - 1)/(th^2*(2*th + 1)):
    # 2*th^2*(2*th + 1) - (2*th - 1)*(6*th^2 + 2*th) == -2*th*(4*th^2 - 2*th - 1)
    df_num = 2 * (th ** 2) * (2 * th + 1) - (2 * th - 1) * (6 * (th ** 2) + 2 * th)
    require(df_num == -2 * th * (4 * (th ** 2) - 2 * th - 1), "Derivative numerator mismatch")

    phi = QSqrt5(Fraction(1, 2), Fraction(1, 2))  # (1 + sqrt(5))/2
    require(phi * phi == phi + QSqrt5(1), "Golden ratio identity phi^2 = phi + 1 failed")
    th_star = phi / QSqrt5(2)  # (1 + sqrt(5))/4
    require(
        QSqrt5(4) * (th_star ** 2) - QSqrt5(2) * th_star - QSqrt5(1) == QSqrt5(0),
        "theta* must solve 4*th^2 - 2*th - 1 = 0",
    )
    f_star = (QSqrt5(2) * th_star - QSqrt5(1)) / ((th_star ** 2) * (QSqrt5(2) * th_star + QSqrt5(1)))
    require(f_star == QSqrt5(-22, 10), "f(theta*) must equal 10*sqrt(5) - 22")
    require(f_star == QSqrt5(4) / (phi ** 5), "f(theta*) must equal 4 / phi^5")
    # Strict dominance over theta = 1 (f(1) = 1/3):
    diff_popov = QSqrt5(3) * f_star - QSqrt5(1)
    require(diff_popov == QSqrt5(-67, 30) and diff_popov.is_positive(), "f(theta*) > 1/3 failed")
    require(30 * 30 * 5 == 4500 and 67 * 67 == 4489 and 4500 > 4489, "4500 > 4489 check")
    checks += 6

    # 5) Negative controls for Theorem 3:
    # (i) theta <= 1/2 diverges for ALL u > 0 on A = 0, B = L*J
    for tv in [Fraction(0), Fraction(1, 4), Fraction(1, 2)]:
        for uv in [Fraction(1, 10), Fraction(1, 2)]:
            Jv = cleared_jury((Fraction(1), Fraction(0)), (Fraction(-1), (1 + tv) * uv), (Fraction(0), -tv * uv))
            require(Jv < 0, f"Theorem 3 negative control theta={tv}, u={uv} must have J < 0")
        # Exact rational trajectory blow-up at u = 1 (and u = 1/2 over 200 steps)
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_rgfrb_skew_2d(Fraction(1), tv, Fraction(1), Fraction(0), 60, xp, xc)
        require(c_abs2(xc) > 100, f"Expected divergence for A=0, theta={tv} at u=1")
        xp2, xc2 = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp2, xc2 = run_rgfrb_skew_2d(Fraction(1), tv, Fraction(1, 2), Fraction(0), 200, xp2, xc2)
        require(c_abs2(xc2) > 16, f"Expected divergence for A=0, theta={tv} at u=1/2")
        checks += 1

    # (ii) theta > 1/2: stability below u_OG(theta) vs blow-up above u_OG(theta)
    # Test rational pairs (th, u_in, u_out) with u_in^2 < f(th) < u_out^2!
    og_cases = [
        (Fraction(3, 4), Fraction(1, 2), Fraction(7, 10)),       # f(3/4) = 16/45 ~ 0.3555
        (Fraction(4, 5), Fraction(1, 2), Fraction(7, 10)),       # f(4/5) = 75/208 ~ 0.36057 (> 1/3!)
        (Fraction(1), Fraction(1, 2), Fraction(7, 10)),          # f(1) = 1/3
        (Fraction(3, 2), Fraction(2, 5), Fraction(3, 5)),        # f(3/2) = 2/9
    ]
    for tv, u_in, u_out in og_cases:
        f_val = (2 * tv - 1) / (tv * tv * (2 * tv + 1))
        require(u_in * u_in < f_val < u_out * u_out, "Bracket check failed")
        # Note at tv = 4/5: f(4/5) = 75/208 > 1/3 = 208/624 (225 > 208)!
        if tv == Fraction(4, 5):
            require(f_val > Fraction(1, 3), "f(4/5) must strictly beat Popov's 1/3")
        # Stable below u_OG on A = 0, B = L*J
        J_in = cleared_jury((Fraction(1), Fraction(0)), (Fraction(-1), (1 + tv) * u_in), (Fraction(0), -tv * u_in))
        require(J_in > 0 and (tv * u_in) ** 2 < 1, "Expected stability below u_OG")
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_rgfrb_skew_2d(Fraction(1), tv, u_in, Fraction(0), 140, xp, xc)
        require(c_abs2(xc) < Fraction(1, 100), f"Expected decay below u_OG at th={tv}")
        # Blow-up above u_OG on A = 0, B = L*J
        J_out = cleared_jury((Fraction(1), Fraction(0)), (Fraction(-1), (1 + tv) * u_out), (Fraction(0), -tv * u_out))
        require(J_out < 0, "Expected instability above u_OG")
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_rgfrb_skew_2d(Fraction(1), tv, u_out, Fraction(0), 80, xp, xc)
        require(c_abs2(xc) > 100, f"Expected blow-up above u_OG at th={tv}")
        checks += 2

    # --- 5) Negative-theta and theta <= 1/2 necessity controls (covering both |theta|*u > 1 and |theta|*u <= 1!) ---
    neg_th_cases = [
        (Fraction(-2), Fraction(1, 4)),     # theta < -1/2, |theta|*u = 1/2 <= 1 => J < 0
        (Fraction(-1), Fraction(1, 2)),     # theta < -1/2, |theta|*u = 1/2 <= 1 => J < 0
        (Fraction(-1), Fraction(2)),        # theta < -1/2, |theta|*u = 2 > 1 => |Q/D| = 2 > 1 (J = 4 > 0!)
        (Fraction(-1, 2), Fraction(3, 2)),  # theta = -1/2 => J = -2*u^2 < 0
        (Fraction(-1, 4), Fraction(1)),     # -1/2 < theta < 1/2 => J < 0
        (Fraction(1, 2), Fraction(1, 2)),   # theta = 1/2 => J = -(1/2)*u^4 < 0
    ]
    for tv, uv in neg_th_cases:
        D_n = (Fraction(1), Fraction(0))
        P_n = (Fraction(-1), (1 + tv) * uv)
        Q_n = (Fraction(0), -tv * uv)
        J_neg = cleared_jury(D_n, P_n, Q_n)
        # Every negative-theta / theta <= 1/2 witness violates strict Schur stability via either |Q| > |D| or J < 0!
        require(c_abs2(Q_n) > c_abs2(D_n) or J_neg < 0, f"Expected |Q|>|D| or J<0 for th={tv}, u={uv}")
        if tv == Fraction(-1) and uv == Fraction(2):
            # Explicitly confirm the |Q| > |D| regime where J = 4 > 0 yet |Q/D| = 2 > 1 forces blow-up!
            require(J_neg == 4 and c_abs2(Q_n) == 4 * c_abs2(D_n), "Expected J=4 and |Q/D|^2=4 at (-1, 2)")
        xp, xc = (Fraction(1), Fraction(0)), (Fraction(1), Fraction(0))
        xp, xc = run_rgfrb_skew_2d(Fraction(1), tv, uv, Fraction(0), 60, xp, xc)
        require(c_abs2(xc) > 10, f"Expected exponential blow-up for th={tv}, u={uv}")
        checks += 1

    return checks


def verify_theorem_4():
    """Verify Theorem 4 exact SOS identities, super-1/(2L) polynomials, domination over
    Malitsky-Tam (arXiv:1808.04162v4, Theorem 2.9), exact nonlinear/linear trajectories, and negative controls.
    """
    checks = 0
    s, u, q, tau = [Poly.var(v) for v in ["s", "u", "q", "tau"]]

    # --- 1) Exact coercivity SOS identity (4.3) ---
    # Clear u^2 * s^3 * (s - u) on both sides!
    # V_k = xk^2 - (2/s^2)*w*xk + ((s - u)/s^3)*d^2
    # RHS = ((s^2 - s*u - u^2)/(s*(s - u)))*xk^2 + ((s - u)/(u^2*s^3))*(u^2*d^2 - w^2)
    #       + ((s - u)/(u^2*s^3))*(w - (u^2*s/(s - u))*xk)^2
    xk, d, w = Poly.var("xk"), Poly.var("d"), Poly.var("w")
    den_c = (u ** 2) * (s ** 3) * (s - u)
    V_cleared = den_c * (xk ** 2) - 2 * (u ** 2) * s * (s - u) * w * xk + (u ** 2) * ((s - u) ** 2) * (d ** 2)
    R_cleared = (
        (u ** 2) * (s ** 2) * (s ** 2 - s * u - u ** 2) * (xk ** 2)
        + ((s - u) ** 2) * ((u ** 2) * (d ** 2) - w ** 2)
        + (((s - u) * w - (u ** 2) * s * xk) ** 2)
    )
    require(V_cleared == R_cleared, "Theorem 4 coercivity SOS identity (4.3) failed")
    # Margin above 1/2: 2*(s^2 - s*u - u^2) - s*(s - u) == (s - 2*u)*(s + u)
    require(2 * (s ** 2 - s * u - u ** 2) - s * (s - u) == (s - 2 * u) * (s + u), "Coercivity margin identity failed")
    checks += 2

    # --- 2) Exact 1-step SOS contraction identity (4.7)-(4.8) with ZERO slack ---
    # Verify on symbolic 1-coordinate vectors a, b, d, w, y (where y = lam*(B x_{k+1} - B x_k), xk = a - b)!
    # Direct algebraic check of (4.6)+(4.7):
    # Let sig = ||a - b||^2 - (1 + 2*tau)*a^2 - b^2 + 2*y*a - 2*w*a
    # Let Vk = (a - b)^2 - (2/s^2)*w*(a - b) + ((s - u)/s^3)*d^2
    # Let s^2*V_{k+1} = s^2*a^2 - 2*y*a + ((s - u)/s)*b^2
    # Check: (Vk - s^2*V_{k+1}) - sig == (1 + 2*tau - s^2)*a^2 + (u/s)*b^2 + ((s - u)/s^3)*d^2 + 2*w*((1 - 1/s^2)*a + (1/s^2)*b)
    a, b_v, y = Poly.var("a"), Poly.var("b"), Poly.var("y")
    # Clear s^3:
    sig_c = (s ** 3) * ((a - b_v) ** 2 - (1 + 2 * tau) * (a ** 2) - b_v ** 2 + 2 * y * a - 2 * w * a)
    Vk_c = (s ** 3) * ((a - b_v) ** 2) - 2 * s * w * (a - b_v) + (s - u) * (d ** 2)
    s2Vn_c = (s ** 5) * (a ** 2) - 2 * (s ** 3) * y * a + (s ** 2) * (s - u) * (b_v ** 2)
    lhs_47 = (Vk_c - s2Vn_c) - sig_c
    rhs_47 = (
        (s ** 3) * (1 + 2 * tau - s ** 2) * (a ** 2)
        + (s ** 2) * u * (b_v ** 2)
        + (s - u) * (d ** 2)
        + 2 * s * w * ((s ** 2 - 1) * a + b_v)
    )
    require(lhs_47 == rhs_47, "Theorem 4 identity (4.7) failed")

    # Now check full SOS decomposition of rhs_47 (combining w-square and (4.8))!
    # Clear denominator u^2 * s^3 * (s - u) * (s - 2*u):
    # Actually multiply rhs_47 by u^2 * (s - u) * (s - 2*u) (since rhs_47 is already multiplied by s^3!):
    # Wait:
    #   rhs_47 / s^3 = (s - u)/(u^2*s^3)*(u^2*d^2 - w^2)
    #                  + (s - u)/(u^2*s^3)*(w + (u^2*s/(s - u))*((s^2 - 1)*a + b))^2
    #                  + u*(s - 2*u)/(s*(s - u))*(b - u*(s^2 - 1)/(s - 2*u)*a)^2
    #                  + Phi(s; u, tau)/(s*(s - 2*u)) * a^2
    Phi_tau = (1 + 2 * tau - s ** 2) * s * (s - 2 * u) - ((s ** 2 - 1) ** 2) * (u ** 2)
    lhs_sos = (u ** 2) * (s - u) * (s - 2 * u) * rhs_47
    rhs_sos = (
        ((s - u) ** 2) * (s - 2 * u) * ((u ** 2) * (d ** 2) - w ** 2)
        + (s - 2 * u) * (((s - u) * w + (u ** 2) * s * ((s ** 2 - 1) * a + b_v)) ** 2)
        + (u ** 3) * (s ** 2) * (((s - 2 * u) * b_v - u * (s ** 2 - 1) * a) ** 2)
        + (u ** 2) * (s ** 2) * (s - u) * Phi_tau * (a ** 2)
    )
    require(lhs_sos == rhs_sos, "Theorem 4 complete 3-square SOS identity (4.7)-(4.8) failed")
    checks += 2

    # --- 3) Theorem 4(b): Concavity in u and exact positive-coefficient polynomials ---
    Phi_q = (1 + 2 * q * u - s ** 2) * s * (s - 2 * u) - ((s ** 2 - 1) ** 2) * (u ** 2)
    u_poly = Phi_q.coeffs_in("u")
    require(set(u_poly.keys()) == {0, 1, 2}, "Phi must be quadratic in u")
    require(u_poly[2] == -(4 * q * s + (s ** 2 - 1) ** 2), "Phi u^2 concavity coeff mismatch")

    # Substitute s = (8 + 3q)/(8 + q), u = (4 + q)/(8 + q) with cleared (8 + q)^6
    D8 = 8 + q
    S8 = 8 + 3 * q
    U8_hi = 4 + q
    U8_lo = 4 + Fraction(1, 2) * q  # (8 + q)/2 = 1/2 * D8
    for label, U_num, expected_coeffs in [
        (
            "u = 1/2 endpoint",
            U8_lo,
            {2: 16384, 3: 16384, 4: 6400, 5: 1344, 6: 144, 7: 6},
        ),
        (
            "u = (4+q)/(8+q) endpoint",
            U8_hi,
            {3: 2048, 4: 1792, 5: 608, 6: 96, 7: 6},
        ),
    ]:
        t1 = (D8 ** 2) + 2 * q * U_num * D8 - (S8 ** 2)
        sm2u = S8 - 2 * U_num
        cleared = t1 * S8 * sm2u * (D8 ** 2) - (((S8 ** 2) - (D8 ** 2)) ** 2) * (U_num ** 2)
        got = cleared.coeffs_in("q")
        exp_poly = {deg: Poly.const(val) for deg, val in expected_coeffs.items()}
        require(got == exp_poly, f"Theorem 4(b) polynomial mismatch at {label}")
        for deg, c_poly in got.items():
            require(c_poly.t[()] > 0, f"Expected strictly positive q^{deg} coeff at {label}")
        checks += 1

    # Check u = 1/2 factorization and s_{1/2}(q) = (4 + 3q)/(4 + 2q) polynomial
    Phi_half = Phi_q.subs({"u": Fraction(1, 2)})
    P_half = -5 * (s ** 3) - (s ** 2) + (5 + 4 * q) * s + 1
    require(Phi_half == Fraction(1, 4) * (s - 1) * P_half, "Phi(s; 1/2, q) factorization failed")
    D4 = 4 + 2 * q
    S4 = 4 + 3 * q
    P_half_cleared = -5 * (S4 ** 3) - (S4 ** 2) * D4 + (5 + 4 * q) * S4 * (D4 ** 2) + (D4 ** 3)
    got_half = P_half_cleared.coeffs_in("q")
    exp_half = {1: Poly.const(64), 2: Poly.const(192), 3: Poly.const(171), 4: Poly.const(48)}
    require(got_half == exp_half, "s_{1/2}(q) polynomial mismatch")
    # Also verify s_*(q) - s_{1/2}(q) == 3*q^2 / ((8 + q)*(4 + 2*q)) > 0 identically:
    require((8 + 3 * q) * (4 + 2 * q) - (4 + 3 * q) * (8 + q) == 3 * (q ** 2), "s_* - s_{1/2} identity failed")
    # Also verify Theorem 4(d) exact asymptotic bracketing expansion:
    # Phi(1 + t^2/2 - h*t^3; 1/2 - t/4, t^2) = (h - 1/2)*t^4 + O(t^5)
    t_var, h_var = Poly.var("t"), Poly.var("h")
    s_as = Poly.const(1) + Poly.const(Fraction(1, 2)) * (t_var ** 2) - h_var * (t_var ** 3)
    u_as = Poly.const(Fraction(1, 2)) - Poly.const(Fraction(1, 4)) * t_var
    q_as = t_var ** 2
    phi_as = (1 + 2 * q_as * u_as - s_as * s_as) * s_as * (s_as - 2 * u_as) - ((s_as * s_as - 1) ** 2) * (u_as * u_as)
    as_by_t = phi_as.coeffs_in("t")
    for deg_low in (0, 1, 2, 3):
        require(deg_low not in as_by_t, f"Expected zero t^{deg_low} term in Theorem 4(d) expansion")
    require(as_by_t[4] == h_var - Poly.const(Fraction(1, 2)), "Theorem 4(d) t^4 coefficient must equal h - 1/2")
    # Verify exact s(s - 2u) expansion displayed in Theorem 4(d) proof (including -h*t^5!):
    s_fac = s_as * (s_as - 2 * u_as)
    s_fac_exp = (
        Poly.const(Fraction(1, 2)) * t_var
        + Poly.const(Fraction(1, 2)) * (t_var ** 2)
        + (Poly.const(Fraction(1, 4)) - h_var) * (t_var ** 3)
        + (Poly.const(Fraction(1, 4)) - Poly.const(Fraction(1, 2)) * h_var) * (t_var ** 4)
        - h_var * (t_var ** 5)
        + (h_var ** 2) * (t_var ** 6)
    )
    require(s_fac == s_fac_exp, "Theorem 4(d) s(s - 2u) expansion mismatch")
    # Verify upper bracket (1 + t^2/2 - t^3/4)^2 - (1 + t^2 - t^3/2) == (t^4/4)*(1 - t + t^2/4) > 0:
    s_ub = Poly.const(1) + Poly.const(Fraction(1, 2)) * (t_var ** 2) - Poly.const(Fraction(1, 4)) * (t_var ** 3)
    require(s_ub * s_ub - (1 + t_var ** 2 - Poly.const(Fraction(1, 2)) * (t_var ** 3)) == Poly.const(Fraction(1, 4)) * (t_var ** 4) * (1 - t_var + Poly.const(Fraction(1, 4)) * (t_var ** 2)), "Theorem 4(d) upper bracket identity failed")
    checks += 6

    # --- 4) Theorem 4(c): Strict global domination over Malitsky-Tam (arXiv:1808.04162v4, Theorem 2.9) ---
    # Exact algebraic check on a grid of rational (u, q) in (0, 1/2) x (0, inf)
    # Using exact rational lower/upper bounds on s_MT = sqrt(1 + delta) via math.isqrt!
    def exact_sqrt_bounds(frac_val, prec_den=1000000):
        # Return exact rationals lo <= sqrt(frac_val) <= hi with hi - lo <= 1/prec_den
        num = frac_val.numerator * prec_den * prec_den
        den = frac_val.denominator
        # floor(sqrt(num / den)) = isqrt(num // den)
        k = math.isqrt(num // den)
        lo = Fraction(k, prec_den)
        hi = Fraction(k + 1, prec_den)
        require(lo * lo <= frac_val <= hi * hi, "Exact sqrt bracket failed")
        return lo, hi

    for uv in [Fraction(1, 20), Fraction(1, 5), Fraction(1, 3), Fraction(2, 5), Fraction(9, 20), Fraction(49, 100)]:
        for qv in [Fraction(1, 100), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(5), Fraction(20)]:
            eps_mt = min(Fraction(1, 2) - uv, 5 * qv * uv)
            delta = min(4 * qv * uv - Fraction(3, 4) * eps_mt, Fraction(1, 2) * eps_mt)
            require(delta > 0, "MT delta must be positive")
            require(delta <= Fraction(8, 5) * qv * uv, "Convex-combination bound delta <= (8/5)qu failed")
            require(2 * qv * uv - delta >= Fraction(1, 4) * delta, "2qu - delta >= delta/4 failed")
            require(1 - 2 * uv >= 4 * delta, "1 - 2u >= 4*delta failed")
            s_lo, _s_hi = exact_sqrt_bounds(1 + delta)
            require(s_lo >= 1 and s_lo > 2 * uv, "s_MT lower bound must exceed max(1, 2u)")
            # Since s -> s*(s - 2u) is strictly increasing for s > u, evaluating at s_lo gives exact lower bound!
            phi_lo = (2 * qv * uv - delta) * s_lo * (s_lo - 2 * uv) - (delta * delta) * (uv * uv)
            require(phi_lo > Fraction(3, 4) * delta * delta, f"Domination check failed at u={uv}, q={qv}")
            checks += 1

    # --- 5) Exact rational trajectory verification of V_{k+1}(s) <= s^{-2} V_k(s) BEYOND u = 1/2! ---
    # Test on BOTH:
    # (i) Linear strongly monotone + skew: A = mu_A*I + g*J, B = mu_B*I + s_B*J (with mu_B^2 + s_B^2 <= 1)
    # (ii) Nonlinear strongly monotone 2D operator: A = mu_A*I + J, B(x) = (mu_B*x0 + (1/2)*max(0, x0) - (1/2)*x1, mu_B*x1 + (1/2)*x0 + (1/2)*max(0, x1))
    #      Wait: for (ii), compute exact Lipschitz bound of B_0(x) = (1/2)*(max(0,x0) - x1, x0 + max(0,x1)) -> L <= 1;
    #      take B = (1/2)*I + (1/2)*J? No, take nonlinear B(x) = (1/4)*x + (1/4)*(max(0, x0) - x1, x0 + max(0, x1)):
    #      Wait: ||B(x)-B(y)|| <= (1/4 + 1/2)*||x-y|| = (3/4)*||x-y|| <= 1*||x-y|| and mu_B = 1/4!
    def test_super_half_trajectory(mu_A, mu_B, u_val, s_val, nonlinear=False):
        q_val = mu_A + mu_B
        phi_v = (1 + 2 * q_val * u_val - s_val * s_val) * s_val * (s_val - 2 * u_val) - ((s_val * s_val - 1) ** 2) * (u_val * u_val)
        require(s_val > 1 and s_val > 2 * u_val and phi_v >= 0, "Certificate hypothesis check failed")
        c_val = (s_val - u_val) / (s_val ** 3)
        # Resolvent of A = mu_A*I + (1)*J: (1 + u*mu_A) + i*u
        D_A = (1 + u_val * mu_A, u_val)

        def eval_B(x):
            if nonlinear:
                # mu_B = 1/4, B_nl_part has Lipschitz <= 1/2, so total Lipschitz <= 3/4 <= 1!
                r0 = x[0] if x[0] > 0 else Fraction(0)
                r1 = x[1] if x[1] > 0 else Fraction(0)
                return (
                    mu_B * x[0] + Fraction(1, 4) * (r0 - x[1]),
                    mu_B * x[1] + Fraction(1, 4) * (x[0] + r1),
                )
            else:
                # Linear B = mu_B*I + s_B*J with mu_B^2 + s_B^2 <= 1 (exact Pythagorean triple!)
                # Pick s_B = 3/5 if mu_B <= 4/5 else 0
                s_B = Fraction(3, 5) if mu_B <= Fraction(4, 5) else Fraction(0)
                require(mu_B * mu_B + s_B * s_B <= 1, "Linear B must be 1-Lipschitz")
                return (mu_B * x[0] - s_B * x[1], mu_B * x[1] + s_B * x[0])

        xp = (Fraction(2), Fraction(-1))
        xc = (Fraction(-1), Fraction(3, 2))
        for _ in range(25):
            bp = eval_B(xp)
            bc = eval_B(xc)
            arg = (xc[0] - 2 * u_val * bc[0] + u_val * bp[0], xc[1] - 2 * u_val * bc[1] + u_val * bp[1])
            xn = c_div(arg, D_A)
            bn = eval_B(xn)
            dot_c = (bc[0] - bp[0]) * xc[0] + (bc[1] - bp[1]) * xc[1]
            dot_n = (bn[0] - bc[0]) * xn[0] + (bn[1] - bc[1]) * xn[1]
            Vk = c_abs2(xc) - (2 * u_val / (s_val * s_val)) * dot_c + c_val * c_abs2(c_sub(xc, xp))
            Vn = c_abs2(xn) - (2 * u_val / (s_val * s_val)) * dot_n + c_val * c_abs2(c_sub(xn, xc))
            require(Vk >= Fraction(1, 2) * c_abs2(xc), "Weighted Lyapunov coercivity failed")
            require(s_val * s_val * Vn <= Vk, "Weighted Lyapunov R-linear contraction failed")
            xp, xc = xc, xn

    # Super-1/(2L) tests!
    # 1) q = 2 (mu_A = 2, mu_B = 0), u = 3/5 > 1/2, s = 7/5 = (8+6)/(8+2)
    test_super_half_trajectory(Fraction(2), Fraction(0), Fraction(3, 5), Fraction(7, 5), nonlinear=False)
    # 2) q = 1 (mu_A = 1/5, mu_B = 4/5), u = 5/9 > 1/2, s = 11/9 = (8+3)/(8+1)
    test_super_half_trajectory(Fraction(1, 5), Fraction(4, 5), Fraction(5, 9), Fraction(11, 9), nonlinear=False)
    # 3) q = 1 (mu_A = 3/4, mu_B = 1/4, nonlinear B!), u = 5/9 > 1/2, s = 11/9
    test_super_half_trajectory(Fraction(3, 4), Fraction(1, 4), Fraction(5, 9), Fraction(11, 9), nonlinear=True)
    # 4) Exact boundary u = 1/2, q = 1/4 (mu_A = 0, mu_B = 1/4, nonlinear B!), s_{1/2} = (4 + 3/4)/(4 + 1/2) = 19/18
    test_super_half_trajectory(Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(19, 18), nonlinear=True)
    checks += 4

    # --- 6) Negative controls for Theorem 4 hypotheses ---
    # (a) Violating s > 2*u: at u = 3/5, q = 2, s = 6/5 (= 2*u), coercivity margin vanishes and Phi < 0
    u_nc, q_nc, s_nc = Fraction(3, 5), Fraction(2), Fraction(6, 5)
    margin_nc = (s_nc - 2 * u_nc) * (s_nc + u_nc) / (2 * s_nc * (s_nc - u_nc))
    phi_nc = (1 + 2 * q_nc * u_nc - s_nc * s_nc) * s_nc * (s_nc - 2 * u_nc) - ((s_nc * s_nc - 1) ** 2) * (u_nc * u_nc)
    require(margin_nc == 0 and phi_nc < 0, "Negative control s = 2*u check failed")
    # (b) Violating mu > 0 (setting q = 0): for any s > max(1, 2*u), Phi(s; u, 0) < 0 strictly!
    for u_z, s_z in [(Fraction(1, 4), Fraction(11, 10)), (Fraction(1, 2), Fraction(6, 5))]:
        phi_z = (1 - s_z * s_z) * s_z * (s_z - 2 * u_z) - ((s_z * s_z - 1) ** 2) * (u_z * u_z)
        require(phi_z < 0, "Negative control q = 0 must give Phi < 0")
    # (c) Violating s^2 < 1 + 2*q*u: at u = 1/2, q = 1, s = 2 (s^2 = 4 > 2 = 1 + 2*q*u), Phi < 0
    phi_hi = (1 + 2 * Fraction(1) * Fraction(1, 2) - 4) * 2 * (2 - 1) - 9 * Fraction(1, 4)
    require(phi_hi < 0, "Negative control s^2 > 1 + 2*q*u must give Phi < 0")
    checks += 3

    return checks


def main():
    c_l21 = verify_lemma_2_1()
    c_t1 = verify_theorem_1()
    c_t2 = verify_theorem_2()
    c_t3 = verify_theorem_3()
    c_t4 = verify_theorem_4()
    total = c_l21 + c_t1 + c_t2 + c_t3 + c_t4
    print(f"Lemma 2.1 exact checks passed: {c_l21}")
    print(f"Theorem 1 exact checks passed: {c_t1}")
    print(f"Theorem 2 exact checks passed: {c_t2}")
    print(f"Theorem 3 exact checks passed: {c_t3}")
    print(f"Theorem 4 exact checks passed: {c_t4}")
    print(f"ALL {total} ZERO-FLOAT ZERO-TOLERANCE EXACT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
