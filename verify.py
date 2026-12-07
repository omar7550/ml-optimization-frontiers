#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Bregman Mirror-Prox and
Optimistic Mirror Descent step-size frontiers, last-iterate non-monotonicity,
relative-strong-monotonicity contraction laws, and entropic matrix-game phase
diagrams.

Pure Python 3 standard library only (`ast`, `json`, `os`, `sys`, `fractions.Fraction`).
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, `-O`-safe, and fail-closed.
"""

import ast
import json
import os
import sys
from fractions import Fraction


class VerificationError(RuntimeError):
    """Raised when an exact-oracle check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)


def q(num, den=1):
    """Construct an exact Fraction from integers (reject bool/float)."""
    if isinstance(num, bool) or isinstance(den, bool):
        raise TypeError("Boolean is not a valid rational component")
    if not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("q() requires integer numerator and denominator")
    if den == 0:
        raise ZeroDivisionError("Zero denominator in q()")
    return Fraction(num, den)


def to_q(val):
    """Coerce int or Fraction to Fraction strictly."""
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    raise TypeError("Expected int or Fraction, got " + type(val).__name__)


def qdiv(a, b):
    """Exact rational division without using the `/` operator."""
    fa = to_q(a)
    fb = to_q(b)
    if fb == ZERO:
        raise ZeroDivisionError("Exact rational division by zero")
    return Fraction(fa.numerator * fb.denominator, fa.denominator * fb.numerator)


def qpow(base, exp):
    """Exact non-negative integer power without using the `**` operator."""
    if isinstance(exp, bool) or not isinstance(exp, int) or exp < 0:
        raise ValueError("qpow requires a non-negative integer exponent")
    b = to_q(base)
    res = ONE
    acc = b
    n = exp
    while n > 0:
        if (n & 1) == 1:
            res = res * acc
        n >>= 1
        if n > 0:
            acc = acc * acc
    return res


def qabs(x):
    """Exact rational absolute value."""
    fx = to_q(x)
    return -fx if fx < ZERO else fx


def is_exact_square_q(val):
    """Return True iff val >= 0 is the exact square of a rational number."""
    fv = to_q(val)
    if fv < ZERO:
        return False
    rn = int_isqrt(fv.numerator)
    rd = int_isqrt(fv.denominator)
    return rn * rn == fv.numerator and rd * rd == fv.denominator


def int_isqrt(n):
    """Exact integer floor square root via Newton iteration (pure integer)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("int_isqrt requires non-negative integer")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def ldlt_certificate(mat, strict=False):
    """Exact rational LDL^T factorization over Q for a symmetric matrix.

    Returns (ok, L, D, residual_zero) where:
      - ok is True iff mat is symmetric PSD (and strictly PD if strict=True),
      - L is unit lower triangular, D is the diagonal pivot list,
      - residual_zero verifies L * diag(D) * L^T == mat identically over Q.
    """
    n = len(mat)
    if n == 0:
        return False, [], [], False
    A = [[to_q(mat[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        if len(mat[i]) != n:
            return False, [], [], False
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, [], [], False

    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    D = [ZERO for _ in range(n)]

    for j in range(n):
        acc = ZERO
        for k in range(j):
            acc = acc + L[j][k] * L[j][k] * D[k]
        piv = A[j][j] - acc
        if strict:
            if piv <= ZERO:
                return False, L, D, False
        else:
            if piv < ZERO:
                return False, L, D, False
        D[j] = piv
        if piv == ZERO:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                if A[i][j] - off != ZERO:
                    return False, L, D, False
                L[i][j] = ZERO
        else:
            for i in range(j + 1, n):
                off = ZERO
                for k in range(j):
                    off = off + L[i][k] * L[j][k] * D[k]
                L[i][j] = qdiv(A[i][j] - off, piv)

    # Reconstruct L * diag(D) * L^T and verify exact equality with A
    res_ok = True
    for i in range(n):
        for j in range(n):
            s = ZERO
            for k in range(n):
                s = s + L[i][k] * D[k] * L[j][k]
            if s != A[i][j]:
                res_ok = False
    return res_ok, L, D, res_ok


def poly_eval(coeffs, x):
    """Evaluate sum_{k=0}^d coeffs[k] * x^k via Horner's method."""
    xv = to_q(x)
    acc = ZERO
    for c in reversed(coeffs):
        acc = acc * xv + to_q(c)
    return acc


def jury_deg2(a2, a1, a0):
    """Exact Jury stability test for a2*z^2 + a1*z + a0 (a2 > 0).

    All roots satisfy |z| < 1 iff P(1) > 0, P(-1) > 0, and |a0| < a2.
    """
    c2, c1, c0 = to_q(a2), to_q(a1), to_q(a0)
    if c2 <= ZERO:
        return False, {"P1": ZERO, "Pm1": ZERO, "gap0": ZERO}
    p1 = c2 + c1 + c0
    pm1 = c2 - c1 + c0
    gap0 = c2 - qabs(c0)
    ok = (p1 > ZERO) and (pm1 > ZERO) and (gap0 > ZERO)
    return ok, {"P1": p1, "Pm1": pm1, "gap0": gap0}


def jury_deg4(a4, a3, a2, a1, a0):
    """Exact Jury stability test for a4*z^4 + a3*z^3 + a2*z^2 + a1*z + a0 (a4 > 0).

    All roots satisfy |z| < 1 iff:
      P(1) > 0, P(-1) > 0, |a0| < a4, |b0| > |b3|, |c0| > |c2|,
    where b_k = a0*a_k - a4*a_{4-k} (k=0..3) and c_k = b0*b_k - b3*b_{3-k} (k=0..2).
    """
    c4, c3, c2, c1, c0 = to_q(a4), to_q(a3), to_q(a2), to_q(a1), to_q(a0)
    if c4 <= ZERO:
        return False, {}
    p1 = c4 + c3 + c2 + c1 + c0
    pm1 = c4 - c3 + c2 - c1 + c0
    b0 = c0 * c0 - c4 * c4
    b1 = c0 * c1 - c4 * c3
    b2 = c0 * c2 - c4 * c2
    b3 = c0 * c3 - c4 * c1
    d0 = b0 * b0 - b3 * b3
    d1 = b0 * b1 - b3 * b2
    d2 = b0 * b2 - b3 * b1
    ok = (
        (p1 > ZERO)
        and (pm1 > ZERO)
        and (qabs(c0) < c4)
        and (qabs(b0) > qabs(b3))
        and (qabs(d0) > qabs(d2))
    )
    return ok, {
        "P1": p1,
        "Pm1": pm1,
        "a4_minus_abs_a0": c4 - qabs(c0),
        "b0": b0,
        "b3": b3,
        "c0": d0,
        "c1": d1,
        "c2": d2,
    }


def sinh_cosh_bounds(r, terms=12):
    """Exact rational lower and upper bounds on sinh(r) and cosh(r) for r > 0.

    Uses exact Taylor partial sums with Lagrange remainder bound for 0 < r <= 4:
      exp(r) < 1 / (1 - r / N) ... specifically for even/odd terms:
      sinh(r) = sum_{k=0}^{m-1} r^{2k+1}/(2k+1)! + R_s,
      cosh(r) = sum_{k=0}^{m-1} r^{2k}/(2k)! + R_c,
    with geometric tail upper bound when r^2 < (2m)(2m+1):
      R_s < term_m / (1 - r^2 / ((2m+2)(2m+3))),
      R_c < term_m / (1 - r^2 / ((2m+1)(2m+2))).
    """
    rv = to_q(r)
    if rv <= ZERO:
        raise ValueError("sinh_cosh_bounds requires r > 0")
    r2 = rv * rv

    # cosh(r): terms k = 0..terms-1
    c_lo = ZERO
    term = ONE
    for k in range(terms):
        c_lo = c_lo + term
        denom_step = (2 * k + 1) * (2 * k + 2)
        term = qdiv(term * r2, denom_step)
    # Next term is r^{2*terms} / (2*terms)!
    ratio_c = qdiv(r2, (2 * terms + 1) * (2 * terms + 2))
    if ratio_c >= ONE:
        raise ValueError("Increase terms for cosh bound")
    c_hi = c_lo + qdiv(term, ONE - ratio_c)

    # sinh(r): terms k = 0..terms-1
    s_lo = ZERO
    term_s = rv
    for k in range(terms):
        s_lo = s_lo + term_s
        denom_step = (2 * k + 2) * (2 * k + 3)
        term_s = qdiv(term_s * r2, denom_step)
    ratio_s = qdiv(r2, (2 * terms + 2) * (2 * terms + 3))
    if ratio_s >= ONE:
        raise ValueError("Increase terms for sinh bound")
    s_hi = s_lo + qdiv(term_s, ONE - ratio_s)

    return s_lo, s_hi, c_lo, c_hi


def tanh_bounds(r, terms=12):
    """Exact rational bracket (lo, hi) with 0 < lo < tanh(r) < hi < 1 for r > 0."""
    s_lo, s_hi, c_lo, c_hi = sinh_cosh_bounds(r, terms=terms)
    return qdiv(s_lo, c_hi), qdiv(s_hi, c_lo)


class Verifier:
    """Tracks per-section exact-oracle check counts and fails closed on errors."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, name):
        self.current = name
        if name not in self.counts:
            self.counts[name] = 0

    def check(self, cond, label):
        if not isinstance(cond, bool):
            raise TypeError("check() requires bool, got " + type(cond).__name__ + " (" + label + ")")
        if not cond:
            raise VerificationError("FAILED [" + str(self.current) + "]: " + label)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, lhs, rhs, label):
        self.check(lhs == rhs, label + " (got " + str(lhs) + " vs " + str(rhs) + ")")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact Step-Size Frontiers & Bregman-vs-Euclidean Separation
# ---------------------------------------------------------------------------

def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_step_size_frontiers")

    # 1A-i: Asymmetric Constrained Bregman Mirror-Prox MP(g1, g2) for 0 < g2 <= g1 <= 1/L.
    # Exact 3-point Lyapunov identity (tau = g2/g1 <= 1):
    #   g2 <F(zt_k), zt_k - u> <= D(u, z_k) - D(u, z_{k+1})
    #       - (1 - tau) D(z_{k+1}, z_k)
    #       - tau (1 - g1 L) (D(z_{k+1}, zt_k) + D(zt_k, z_k))
    # Verify exact algebraic cancellation and PSD Gram certificate for Young's inequality
    #   tau*(D(zt,z) + D(z+,zt)) - g2*L*a*d >= tau*(1 - g1*L)*(D(zt,z) + D(z+,zt))
    # using 1-strong convexity D >= (1/2) norm^2.
    mp_grid = [
        (q(1, 2), q(1, 2), ONE),
        (q(1, 1), q(1, 1), ONE),
        (q(3, 4), q(1, 2), ONE),
        (q(4, 5), q(2, 5), ONE),
        (q(1, 3), q(1, 6), q(3, 1)),
        (q(2, 5), q(1, 5), q(5, 2)),
    ]
    for g1, g2, L in mp_grid:
        tau = qdiv(g2, g1)
        r = g1 * L
        v.check(ZERO < tau and tau <= ONE, "MP tau in (0, 1]")
        v.check(r <= ONE, "MP g1*L <= 1")
        # 2x2 quadratic form in (||zt - z||, ||z+ - zt||):
        #   (tau/2)*a^2 + (tau/2)*d^2 - g2*L*a*d - (tau*(1-r)/2)*(a^2 + d^2)
        #   = (tau*r/2)*(a - d)^2 >= 0!
        M_mp = [
            [qdiv(tau * r, TWO), -qdiv(g2 * L, TWO)],
            [-qdiv(g2 * L, TWO), qdiv(tau * r, TWO)],
        ]
        ok_psd, _, D_mp, res_ok = ldlt_certificate(M_mp, strict=False)
        v.check(ok_psd and res_ok, "MP exact PSD Gram certificate")
        v.check_eq(D_mp[1], ZERO, "MP Gram matrix exact rank-1 tightness")
        v.check(ONE - tau >= ZERO, "MP non-negative -(1-tau) D(z+, z) dissipation")

    # 1A-ii: Asymmetric Constrained Bregman OMD(g1, g2) for 0 < g2 <= g1 <= 1/(2L).
    # Exact lifted Lyapunov V_k(u) = D(u, z_k) + alpha * D(z_k, zt_{k-1})
    # with exact optimal alpha = lam = tau / (2 - tau) (tau = g2 / g1 in (0, 1]).
    # Verify exact algebraic identities:
    #   A := tau - lam*(1 - tau) == alpha
    #   Cd := (1 + lam)*tau - alpha + lam == 2*alpha
    #   Coeff on D(z+, z) is -(1 + lam)*(1 - tau) == -2*(1 - tau)/(2 - tau) <= 0
    #   Completing square on (1 + lam)*g2*||dF||_* ||z+ - zt|| - (Cd/2)*||z+ - zt||^2
    #   yields exactly 4*alpha*(g1*L)^2*(D(zt, z) + D(z, zt_prev)), leaving exact residual
    #   -alpha*(1 - 4*g1^2*L^2)*(D(zt, z) + D(z, zt_prev)) <= 0 for all g1*L <= 1/2!
    omd_grid = [
        (q(1, 2), q(1, 2), ONE),
        (q(1, 2), q(3, 8), ONE),
        (q(1, 2), q(1, 4), ONE),
        (q(1, 2), q(1, 8), ONE),
        (q(1, 3), q(1, 6), ONE),
        (q(1, 6), q(1, 12), q(3, 1)),
    ]
    for g1, g2, L in omd_grid:
        tau = qdiv(g2, g1)
        alpha = qdiv(tau, TWO - tau)
        lam = alpha
        A_coeff = tau - lam * (ONE - tau)
        Cd = (ONE + lam) * tau - alpha + lam
        c_dz = (ONE + lam) * (ONE - tau)
        v.check_eq(A_coeff, alpha, "OMD exact A == alpha == tau/(2-tau)")
        v.check_eq(Cd, TWO * alpha, "OMD exact Cd == 2*alpha")
        v.check_eq(c_dz, qdiv(TWO * (ONE - tau), TWO - tau), "OMD exact D(z+, z) coeff")
        v.check(c_dz >= ZERO, "OMD non-negative D(z+, z) dissipation")
        # 3x3 exact PSD Gram matrix in (||zt_k - z_k||, ||z_k - zt_{k-1}||, ||z_{k+1} - zt_k||):
        # We verify:
        #   (alpha/2)*(a^2 + b^2) + (Cd/2)*d^2 - (1 + lam)*g2*L*(a + b)*d
        #   - (alpha*(1 - 4*g1^2*L^2)/2)*(a^2 + b^2) >= 0!
        # Let p := 2*alpha*g1^2*L^2, q_off := -(1 + lam)*g2*L/2 = -alpha*g1*L.
        # Notice Cd/2 = alpha, so M_omd = alpha * [[2*r^2, 0, -r], [0, 2*r^2, -r], [-r, -r, 1]]
        # where r = g1*L! Check exact LDL^T!
        r = g1 * L
        # Check (1 + lam)*g2*L == 2*alpha*r identically!
        v.check_eq((ONE + lam) * g2 * L, TWO * alpha * r, "OMD cross-term identity (1+lam)*g2*L == 2*alpha*g1*L")
        M_omd = [
            [TWO * alpha * r * r, ZERO, -alpha * r],
            [ZERO, TWO * alpha * r * r, -alpha * r],
            [-alpha * r, -alpha * r, alpha],
        ]
        ok_omd, _, D_omd, res_omd = ldlt_certificate(M_omd, strict=False)
        v.check(ok_omd and res_omd, "OMD 3x3 exact PSD Gram certificate")
        v.check_eq(D_omd[2], ZERO, "OMD 3x3 exact rank-2 tightness (det == 0)")
        v.check(ONE - FOUR * r * r >= ZERO, "OMD exact dissipation 1 - 4*g1^2*L^2 >= 0")

    # 1B-i: Exact Euclidean Asymmetric EG(g1, g2) Overshooting Lens:
    #   R_EG^Eucl = { 0 < g1*L <= 1,  0 < g2 <= 2*g1 / (1 + g1^2*L^2) }.
    # Verify exact 2x2 SOS certificate in (a = F(z_k), b = F(zt_k)) for overshooting g2 > g1:
    #   -(g2^2 ||b||^2 - 2*g1*g2 <a, b>)
    #   - g2^2 (r^2 ||a||^2 - ||b - a||^2)          [Lipschitz multiplier lam_L = g2^2 >= 0]
    #   - 2*g2*(g2 - g1) (<a - b, a>)               [Monotonicity multiplier lam_M = 2*g2*(g2-g1) >= 0]
    #   == g2 * (2*g1 - g2*(1 + r^2)) * ||a||^2 >= 0!
    eucl_overshoot_pts = [
        (q(1, 5), q(1, 3), ONE),    # g2/g1 = 5/3 < 2/(1 + 1/25) = 50/26
        (q(1, 2), q(3, 4), ONE),    # g2/g1 = 3/2 < 2/(1 + 1/4) = 8/5
        (q(1, 2), q(4, 5), ONE),    # exact boundary g2 = 2*g1/(1 + g1^2*L^2)
        (q(4, 5), q(40, 41), ONE),  # exact boundary at g1*L = 4/5
    ]
    for g1, g2, L in eucl_overshoot_pts:
        r = g1 * L
        v.check(g2 > g1, "Point lies strictly in Euclidean overshooting zone g2 > g1")
        v.check(g2 * (ONE + r * r) <= TWO * g1, "Point satisfies Euclidean EG boundary g2 <= 2*g1/(1+g1^2*L^2)")
        # Build exact 2x2 Gram matrix of the SOS residual in (a, b):
        # Target: -g2^2 ||b||^2 + 2*g1*g2 <a, b>
        #         - g2^2 * (r^2 ||a||^2 - ||a||^2 + 2<a, b> - ||b||^2)
        #         - 2*g2*(g2 - g1) * (||a||^2 - <a, b>)
        m00 = -g2 * g2 * (r * r - ONE) - TWO * g2 * (g2 - g1)
        m01 = g1 * g2 - g2 * g2 + g2 * (g2 - g1)
        m11 = -g2 * g2 + g2 * g2
        v.check_eq(m01, ZERO, "Euclidean EG SOS cross-term vanishes identically")
        v.check_eq(m11, ZERO, "Euclidean EG SOS ||b||^2 term vanishes identically")
        v.check_eq(m00, g2 * (TWO * g1 - g2 * (ONE + r * r)), "Euclidean EG exact boundary slack")
        v.check(m00 >= ZERO, "Euclidean EG SOS matrix PSD")

        # Also verify exact 2D skew-symmetric eigenvalue modulus squared |lam|^2 = (1 - g1*g2*L^2)^2 + (g2*L)^2:
        mod_sq = (ONE - g1 * g2 * L * L) * (ONE - g1 * g2 * L * L) + (g2 * L) * (g2 * L)
        v.check_eq(
            ONE - mod_sq,
            g2 * L * L * (TWO * g1 - g2 * (ONE + r * r)),
            "2D skew EG exact 1 - |lam|^2 matches boundary polynomial",
        )
        v.check(mod_sq <= ONE, "2D skew EG contracts inside R_EG^Eucl")

    # Verify exact boundary non-convergence witnesses on the closure of R_EG^Eucl:
    # (a) Upper skew boundary g2 = 2*g1/(1 + g1^2*L^2): |lam|^2 == 1 identically (perpetual cycling)
    for g1_bd, g2_bd in [(q(1, 2), q(4, 5)), (q(4, 5), q(40, 41))]:
        mod_sq_bd = (ONE - g1_bd * g2_bd) * (ONE - g1_bd * g2_bd) + g2_bd * g2_bd
        v.check_eq(mod_sq_bd, ONE, "2D skew EG upper boundary has exact |lam|^2 == 1 (non-convergent cycle)")
    # (b) Vertical boundary g1*L = 1 on 1D F(z) = L*z: zt_k = 0 and z_{k+1} = z_k (frozen nonzero iterate)
    for g2_bd in [q(1, 2), ONE]:
        zt_bd = ONE - ONE * ONE
        z1_bd = ONE - g2_bd * zt_bd
        v.check_eq(zt_bd, ZERO, "1D F(z)=L*z at g1*L=1 gives zt_0 == 0")
        v.check_eq(z1_bd, ONE, "1D F(z)=L*z at g1*L=1 freezes z_1 == z_0 (no last-iterate convergence)")

    # Verify exact failure right OUTSIDE R_EG^Eucl:
    # (a) Beyond 2D skew boundary g2 > 2*g1/(1+g1^2*L^2):
    g1_out, g2_out, L_out = q(1, 2), q(81, 100), ONE
    mod_sq_out = (ONE - g1_out * g2_out) * (ONE - g1_out * g2_out) + g2_out * g2_out
    v.check(mod_sq_out > ONE, "2D skew EG strictly diverges past g2 = 2*g1/(1+g1^2*L^2)")
    # (b) Beyond 1D boundary g1*L > 1 (F(z) = L*z => z_{k+1} = (1 - g2*L*(1 - g1*L)) z_k):
    for g1_b, g2_b in [(q(101, 100), q(1, 10)), (q(11, 10), q(1, 2)), (q(2, 1), q(1, 100))]:
        mult_1d = ONE - g2_b * (ONE - g1_b)
        v.check(mult_1d > ONE, "1D F(z)=L*z strictly diverges for every g1*L > 1, g2 > 0")

    # 1B-ii: Exact Non-Euclidean Bregman Shrinkage Obstruction for EVERY g2 > g1!
    # Potential h(x, y) = h_1(x) + (1/2) y^2, where h_1'(x) = M*x (x >= 0), x (x < 0),
    # with M > max(1, g1^2 / (g2 - g1)^2) so h is strictly 1-strongly convex everywhere!
    # Operator F(x, y) = (L*y, -L*x) (L-Lipschitz skew-symmetric monotone, unique z* = (0, 0)).
    # Starting at z_0 = (g1*L / M, 1):
    #   D_h(0, z_1) - D_h(0, z_0) = (1/2)*(g2*L - g1*L + g1^2*g2*L^3/M)^2 - (g1^2*L^2)/(2*M) > 0!
    obstruction_cases = [
        (q(1, 2), q(3, 5), ONE, q(100, 1), True),           # inside Euclidean lens!
        (q(1, 10), q(11, 100), ONE, q(200, 1), True),       # small step size, 10% overshoot!
        (q(1, 100), q(101, 10000), ONE, q(20000, 1), True), # tiny step size, 1% overshoot!
        (q(1, 1000), q(1001, 1000000), ONE, q(2000000, 1), True),  # ultra-small g1*L = 1e-3, 0.1% overshoot!
        (q(1, 10), q(3, 10), ONE, q(2, 1), False),          # g2 > 2*g1 where M > 1 is the binding 1-SC bound!
    ]
    for g1, g2, L, M, expect_in_lens in obstruction_cases:
        v.check(g2 > g1, "Overshooting step sizes g2 > g1")
        v.check(M > ONE and M * (g2 - g1) * (g2 - g1) > g1 * g1, "M > max(1, g1^2 / (g2 - g1)^2) ensures 1-SC")
        if expect_in_lens:
            v.check(g2 * (ONE + g1 * g1 * L * L) < TWO * g1, "Case strictly inside Euclidean EG lens")
        x0 = qdiv(g1 * L, M)
        y0 = ONE
        # Verify grad h(z0) and zt0:
        gh_x0, gh_y0 = M * x0, y0
        f0_x, f0_y = L * y0, -L * x0
        gh_xt = gh_x0 - g1 * f0_x
        gh_yt = gh_y0 - g1 * f0_y
        v.check_eq(gh_xt, ZERO, "Extrapolated x-gradient lands identically at 0")
        xt, yt = ZERO, gh_yt
        # Verify z1:
        ft_x, ft_y = L * yt, -L * xt
        gh_x1 = gh_x0 - g2 * ft_x
        gh_y1 = gh_y0 - g2 * ft_y
        v.check(gh_x1 < ZERO, "Update lands strictly in x < 0 curvature-1 region")
        x1, y1 = gh_x1, gh_y1
        # Compute exact Bregman distances D_h(0, z0) and D_h(0, z1):
        # For x >= 0: D_{h1}(0, x) = (1/2) M x^2; for x < 0: D_{h1}(0, x) = (1/2) x^2.
        D0 = qdiv(M * x0 * x0, TWO) + qdiv(y0 * y0, TWO)
        D1 = qdiv(x1 * x1, TWO) + qdiv(y1 * y1, TWO)
        diff_closed = qdiv(qpow(g2 * L - g1 * L + qdiv(g1 * g1 * g2 * L * L * L, M), 2), TWO) - qdiv(g1 * g1 * L * L, TWO * M)
        v.check_eq(D1 - D0, diff_closed, "Exact closed-form Bregman expansion identity")
        v.check(D1 > D0, "Strict Bregman Fejer expansion D_h(0, z1) > D_h(0, z0)")

    # 1B-iii: Exact Asymmetric Euclidean OGDA(g1, g2) 2D Skew-Symmetric Stability Curve:
    #   b = g2*L < 2*a*(1 - a^2)/(1 + a^2) where a = g1*L in (0, 1).
    # Real degree-4 char poly of OGDA(a, b) on F = L*J:
    #   P(mu) = (mu^2 - (1 - i(a+b)) mu - i a) * (mu^2 - (1 + i(a+b)) mu + i a)
    #         = mu^4 - 2*mu^3 + (1 + (a+b)^2)*mu^2 - 2*a*(a+b)*mu + a^2.
    # Verify Jury stability strictly inside and strict instability strictly outside!
    ogda_stab_cases = [
        (q(1, 2), q(1, 2), True),     # symmetric g*L = 1/2 < 1/sqrt(3)
        (q(57, 100), q(57, 100), True),  # symmetric 0.57 < 1/sqrt(3) = 0.57735...
        (q(58, 100), q(58, 100), False),  # symmetric 0.58 > 1/sqrt(3)
        (q(1, 2), q(59, 100), True),   # asymmetric overshooting g2 > g1, below 2*(1/2)*(3/4)/(5/4) = 3/5 = 0.60!
        (q(1, 2), q(61, 100), False),  # just above exact boundary 3/5!
        (q(7, 10), q(47, 100), True),  # a > 1/sqrt(3) stabilized by smaller b < 2*(7/10)*(51/100)/(149/100) = 714/1490!
        (q(7, 10), q(49, 100), False),
    ]
    for a, b, expected_stable in ogda_stab_cases:
        s = a + b
        ok_j, _ = jury_deg4(ONE, -TWO, ONE + s * s, -TWO * a * s, a * a)
        v.check_eq(ok_j, expected_stable, "Euclidean OGDA(a, b) exact Jury stability")
    # Also check algebraic dominance of 2D skew curve over 1D curve b < 2*(1 - a):
    for a in [q(1, 10), q(1, 3), q(1, 2), q(3, 4), q(9, 10)]:
        b_skew = qdiv(TWO * a * (ONE - a * a), ONE + a * a)
        b_1d = TWO * (ONE - a)
        v.check_eq(b_1d - b_skew, qdiv(TWO * (ONE - a) * (ONE - a), ONE + a * a), "Exact 1D - 2D OGDA boundary gap")
        v.check(b_skew < b_1d, "2D skew OGDA curve strictly dominates 1D curve on (0, 1)")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Bregman Non-Monotonicity Obstruction & Restoration
# ---------------------------------------------------------------------------

def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_nonmonotonicity_dichotomy")

    # 2A-0: Fixed C^inf 1-Strongly Convex Mirror h(x, y) = (1/2)(x^2 + y^2) + (1/4) x^4 at z_0 = (1, 2)
    # on F(x, y) = (y, -x) (L = 1):
    # Exact derivatives at g = 0:
    #   d/dg ||F(z1)||_2^2 |_{g=0} = 2*x0*y0*(1 - 1/h1''(x0)) = 3 > 0,
    #   d/dg R_loc(z1)     |_{g=0} = y0^3 * h1'''(x0) / (h1''(x0))^3 = 3/4 > 0,
    #   Leading O(g^3) coeff of D_h(zt1, z1) - D_h(zt0, z0) is (1/2)*(3/4) = 3/8 > 0!
    x0_f, y0_f = ONE, TWO
    h1pp_f = ONE + THREE * x0_f * x0_f  # 4
    h1ppp_f = q(6, 1) * x0_f            # 6
    d_norm_f = TWO * x0_f * y0_f * (ONE - qdiv(ONE, h1pp_f))
    d_rloc_f = qdiv(qpow(y0_f, 3) * h1ppp_f, qpow(h1pp_f, 3))
    c3_dh_f = qdiv(d_rloc_f, TWO)
    v.check_eq(d_norm_f, THREE, "Fixed-mirror exact d/dg ||F(z1)||_2^2|_{g=0} == 3")
    v.check_eq(d_rloc_f, q(3, 4), "Fixed-mirror exact d/dg R_loc(z1)|_{g=0} == 3/4")
    v.check_eq(c3_dh_f, q(3, 8), "Fixed-mirror exact O(g^3) D_h(zt1,z1)-D_h(zt0,z0) coeff == 3/8")

    def h1_fix(x):
        return qdiv(x * x, TWO) + qdiv(qpow(x, 4), FOUR)

    def h1p_fix(x):
        return x + qpow(x, 3)

    def Dh1_fix(u, w):
        return h1_fix(u) - h1_fix(w) - h1p_fix(w) * (u - w)

    # Rigorous exact rational brackets on fixed mirror h(x,y) = (1/2)(x^2+y^2) + (1/4)x^4 at z0=(1,2)
    # for concrete rational step sizes g in {1/1000, 1/100, 1/20, 1/10, 1/4}:
    for g_f in [q(1, 1000), q(1, 100), q(1, 20), q(1, 10), q(1, 4)]:
        # Bracket xt0 solving h1'(xt0) = 2 - 2*g_f:
        rhs_t0 = TWO - TWO * g_f
        a0, b0 = ZERO, ONE
        for _ in range(55):
            mid = qdiv(a0 + b0, TWO)
            if h1p_fix(mid) < rhs_t0:
                a0 = mid
            else:
                b0 = mid
        v.check(h1p_fix(a0) < rhs_t0 and h1p_fix(b0) > rhs_t0 and a0 > ZERO, "Fixed-mirror xt0 bracket")
        # Bracket x1 solving h1'(x1) = 2 - 2*g_f - g_f^2:
        rhs_1 = TWO - TWO * g_f - g_f * g_f
        a1, b1 = ZERO, ONE
        for _ in range(55):
            mid = qdiv(a1 + b1, TWO)
            if h1p_fix(mid) < rhs_1:
                a1 = mid
            else:
                b1 = mid
        v.check(h1p_fix(a1) < rhs_1 and h1p_fix(b1) > rhs_1 and a1 > ZERO, "Fixed-mirror x1 bracket")
        # y1 = 2 + g_f * xt0 in (y1_lo, y1_hi):
        y1_lo = TWO + g_f * a0
        # (1) ||F(z1)||_2^2 > a1^2 + y1_lo^2 > 5 = ||F(z0)||_2^2:
        v.check(a1 * a1 + y1_lo * y1_lo > q(5, 1), "Fixed-mirror ||F(z1)||_2^2 > ||F(z0)||_2^2")
        # (2) R_loc(z1) > y1_lo^2 / (1 + 3*b1^2) + a1^2 > 2 = R_loc(z0):
        v.check(qdiv(y1_lo * y1_lo, ONE + THREE * b1 * b1) + a1 * a1 > TWO, "Fixed-mirror R_loc(z1) > R_loc(z0)")
        # (3) D_h(zt1, z1) > D_h(zt0, z0):
        # Upper bound on D_h(zt0, z0): since a0 < xt0 < 1, Dh1(xt0, 1) < Dh1(a0, 1)
        D0_ub = Dh1_fix(a0, ONE) + qdiv(g_f * g_f, TWO)
        # Upper bound on h1'(xt1) = rhs_1 - g_f * y1 < rhs_1 - g_f * y1_lo =: g_t1_hi:
        g_t1_hi = rhs_1 - g_f * y1_lo
        lo_t1, hi_t1 = a1 - TWO * g_f * (TWO + g_f), a1
        for _ in range(55):
            mid = qdiv(lo_t1 + hi_t1, TWO)
            if h1p_fix(mid) > g_t1_hi:
                hi_t1 = mid
            else:
                lo_t1 = mid
        b_t1 = hi_t1
        # Now xt1 < b_t1 < a1 < x1, so by 2-variable monotonicity Dh1(xt1, x1) > Dh1(b_t1, x1) > Dh1(b_t1, a1)!
        v.check(b_t1 < a1 and h1p_fix(b_t1) > g_t1_hi, "Fixed-mirror xt1 < b_t1 < a1 < x1 bracket")
        D1_lb = Dh1_fix(b_t1, a1) + qdiv(g_f * g_f * a1 * a1, TWO)
        v.check(D1_lb > D0_ub, "Fixed-mirror D_h(zt1, z1) > D_h(zt0, z0)")

    # 2A-i: Concrete Exact-Rational-Iterate Witness Family for C^inf 1-Strongly Convex Polynomial Potential
    #   h(x, y) = (1/2)(x^2 + y^2) + (c/4) x^4   (c(g) > 0 rational)
    # on canonical 1-Lipschitz skew-symmetric monotone operator F(x, y) = (y, -x).
    # For concrete rational step sizes g in {1/2, 1/5, 1/10, 1/100, 1/1000}, setting x0 = 1, xt0 = 1 - g/2,
    # x1 = xt0 - g^2/4, and c = (g^2*x0 - (xt0 - x1)) / (xt0^3 - x1^3) > 0 produces EXACT RATIONAL iterates
    # z0, zt0, z1 in Q^2 satisfying Mirror-Prox equations identically, AND simultaneous strict
    # increase of:
    #   (1) ||F(z1)||_2^2 > ||F(z0)||_2^2,
    #   (2) R_loc(z1) > R_loc(z0), where R_loc(x, y) = y^2 / (1 + 3*c*x^2) + x^2,
    #   (3) D_h(zt1, z1) > D_h(zt0, z0) (certified via exact rational monotonicity bracket on xt1!).
    for g in [q(1, 2), q(1, 5), q(1, 10), q(1, 100), q(1, 1000)]:
        x0 = ONE
        xt0 = x0 - qdiv(g, TWO)
        x1 = xt0 - qdiv(g * g, FOUR)
        c = qdiv(g * g * x0 - (xt0 - x1), qpow(xt0, 3) - qpow(x1, 3))
        v.check(c > ZERO, "Polynomial Bregman coefficient c > 0")

        def h1(x, cv=c):
            return qdiv(x * x, TWO) + qdiv(cv * qpow(x, 4), FOUR)

        def h1p(x, cv=c):
            return x + cv * qpow(x, 3)

        def h1pp(x, cv=c):
            return ONE + THREE * cv * x * x

        def Dh(u, w, cv=c):
            return (h1(u[0], cv) - h1(w[0], cv) - h1p(w[0], cv) * (u[0] - w[0])) + qdiv(qpow(u[1] - w[1], 2), TWO)

        y0 = qdiv(h1p(x0) - h1p(xt0), g)
        yt0 = y0 + g * x0
        y1 = y0 + g * xt0

        # Verify exact Mirror-Prox optimality equations over Q:
        v.check_eq(h1p(xt0), h1p(x0) - g * y0, "MP exact grad h_1(xt0) = grad h_1(x0) - g*F_x(z0)")
        v.check_eq(yt0, y0 + g * x0, "MP exact grad h_2(yt0) = grad h_2(y0) - g*F_y(z0)")
        v.check_eq(h1p(x1), h1p(x0) - g * yt0, "MP exact grad h_1(x1) = grad h_1(x0) - g*F_x(zt0)")
        v.check_eq(y1, y0 + g * xt0, "MP exact grad h_2(y1) = grad h_2(y0) - g*F_y(zt0)")

        # (1) Global dual norm residual strictly increases:
        norm0 = x0 * x0 + y0 * y0
        norm1 = x1 * x1 + y1 * y1
        v.check(norm1 > norm0, "Global residual ||F(z1)||_2^2 > ||F(z0)||_2^2")

        # (2) Intrinsic local Hessian-dual residual R_loc strictly increases:
        rloc0 = qdiv(y0 * y0, h1pp(x0)) + x0 * x0
        rloc1 = qdiv(y1 * y1, h1pp(x1)) + x1 * x1
        v.check(rloc1 > rloc0, "Local Hessian-dual residual R_loc(z1) > R_loc(z0)")

        # (3) Bregman step-length D_h(zt1, z1) > D_h(zt0, z0):
        # Target gradient for xt1 is g_xt1 = h1p(x1) - g * y1 < h1p(x1).
        # Find rational upper bracket b < x1 with h1p(b) > g_xt1, so xt1 < b < x1.
        # Since d/dx D_{h1}(x, x1) = h1p(x) - h1p(x1) < 0 for x < x1,
        # D_{h1}(xt1, x1) > D_{h1}(b, x1) rigorously!
        g_xt1 = h1p(x1) - g * y1
        lo = x1 - TWO * g * y1
        hi = x1
        for _ in range(45):
            mid = qdiv(lo + hi, TWO)
            if h1p(mid) > g_xt1:
                hi = mid
            else:
                lo = mid
        b_ub = hi
        v.check(b_ub < x1 and h1p(b_ub) > g_xt1, "Exact rational bracket xt1 < b_ub < x1")
        Dzt0 = Dh((xt0, yt0), (x0, y0))
        Dzt1_lb = Dh((b_ub, y1 + g * x1), (x1, y1))
        v.check(Dzt1_lb > Dzt0, "Bregman step-length D_h(zt1, z1) > D_h(zt0, z0)")

    # 2A-ii: Exact Rational OMD Witness on the same C^inf polynomial h(x, y) = (1/2)(x^2+y^2) + (1/4) x^4
    # Initialize z0 = zt_0 = (1, 1), F(x, y) = (y, -x). Exact derivatives at g = 0:
    #   d/dg ||F(z1)||_2^2|_{g=0} = 2*1*1*(1 - 1/4) = 3/2 > 0,
    #   d/dg R_loc(z1)|_{g=0} = 1^3 * 6 / 4^3 = 3/32 > 0.
    v.check_eq(TWO * (ONE - q(1, 4)), q(3, 2), "OMD witness exact d/dg ||F(z1)||_2^2|_{g=0} == 3/2")
    v.check_eq(qdiv(q(6, 1), qpow(FOUR, 3)), q(3, 32), "OMD witness exact d/dg R_loc(z1)|_{g=0} == 3/32")
    for g_omd in [q(1, 5), q(1, 10), q(1, 100)]:
        # h1'(x) = x + x^3; z0 = (1, 1) => h1'(1) = 2, h1''(1) = 4, R_loc(z0) = 1/4 + 1 = 5/4, ||F(z0)||^2 = 2.
        # One step of OMD from zt0 = z0 = (1, 1): h1'(x1) = 2 - g_omd, y1 = 1 + g_omd.
        target_g = TWO - g_omd
        y1_o = ONE + g_omd
        lo_o, hi_o = ZERO, ONE
        for _ in range(45):
            mid = qdiv(lo_o + hi_o, TWO)
            if mid + qpow(mid, 3) < target_g:
                lo_o = mid
            else:
                hi_o = mid
        # Now lo_o < x1 < hi_o < 1, so:
        #   ||F(z1)||^2 = x1^2 + y1^2 > lo_o^2 + y1_o^2
        #   R_loc(z1) = y1^2 / (1 + 3*x1^2) + x1^2 > y1_o^2 / (1 + 3*hi_o^2) + lo_o^2!
        v.check(lo_o + qpow(lo_o, 3) < target_g and hi_o + qpow(hi_o, 3) > target_g, "OMD exact x1 bracket")
        norm1_lb = lo_o * lo_o + y1_o * y1_o
        rloc1_lb = qdiv(y1_o * y1_o, ONE + THREE * hi_o * hi_o) + lo_o * lo_o
        v.check(norm1_lb > TWO, "OMD global residual ||F(z1)||_2^2 > ||F(z0)||_2^2")
        v.check(rloc1_lb > q(5, 4), "OMD local Hessian-dual residual R_loc(z1) > R_loc(z0)")

    # 2A-iii: Exact Entropic Simplex Curvature Drift on Matching Pennies Delta_2 x Delta_2!
    # On Delta_2 x Delta_2 with h(x) = sum x_i ln x_i:
    #   Reduced 1D coords (p, q) in (0, 1)^2, h_red(p) = p ln p + (1-p) ln(1-p),
    #   h_red''(p) = 1 / (p(1-p)),  h_red'''(p) = (2p - 1) / (p^2 (1-p)^2).
    #   F_red(p, q) = (2*(2q - 1), -2*(2p - 1)).
    #   Local Hessian-dual residual: R_loc(p, q) = 4*(2q - 1)^2 * p*(1-p) + 4*(2p - 1)^2 * q*(1-q).
    #   Exact mirror-flow time derivative d/dt R_loc(p, q):
    #     dp/dt = -2*(2q - 1)*p*(1-p),  dq/dt = 2*(2p - 1)*q*(1-q).
    #     d/dt R_loc = 8*(2q - 1)^3 * p*(1-p)*(2p - 1) - 8*(2p - 1)^3 * q*(1-q)*(2q - 1)
    #                = 8*(2p - 1)*(2q - 1) * [ (2q - 1)^2 * p*(1-p) - (2p - 1)^2 * q*(1-q) ]!
    # Check exact algebraic identity and strictly positive drift at rational interior strategy (p, q) = (3/5, 4/5)!
    p_e, q_e = q(3, 5), q(4, 5)
    fx_e = TWO * (TWO * q_e - ONE)
    fy_e = -TWO * (TWO * p_e - ONE)
    h2p = qdiv(ONE, p_e * (ONE - p_e))
    h2q = qdiv(ONE, q_e * (ONE - q_e))
    h3p = qdiv(TWO * p_e - ONE, qpow(p_e * (ONE - p_e), 2))
    h3q = qdiv(TWO * q_e - ONE, qpow(q_e * (ONE - q_e), 2))
    # Universal tensor formula: D^3 h[v, v, v] = h3p * (fx/h2p)^3 + h3q * (fy/h2q)^3
    vp = qdiv(fx_e, h2p)
    vq = qdiv(fy_e, h2q)
    drift_tensor = h3p * qpow(vp, 3) + h3q * qpow(vq, 3)
    drift_factored = q(8, 1) * (TWO * p_e - ONE) * (TWO * q_e - ONE) * (
        qpow(TWO * q_e - ONE, 2) * p_e * (ONE - p_e) - qpow(TWO * p_e - ONE, 2) * q_e * (ONE - q_e)
    )
    v.check_eq(drift_tensor, drift_factored, "Entropic Matching Pennies exact tensor curvature identity")
    v.check_eq(drift_tensor, q(48, 625), "Entropic Matching Pennies exact drift 48/625 at (3/5, 4/5)")
    v.check(drift_tensor > ZERO, "Entropic Matching Pennies strictly positive curvature drift at (3/5, 4/5)")

    # 2B-i: Exact Restoration for Vanishing Third-Order Curvature (D^3 h == 0, quadratic Q >= I):
    # Exact 3x3 Gram matrix identity in (f0, ft0, f1) for:
    #   ||f0||^2 - ||f1||^2 - 2*<f0 - f1, ft0> - (g^2*L^2*||f0 - ft0||^2 - ||f1 - ft0||^2)
    #   == (1 - g^2*L^2) * ||f0 - ft0||^2 >= 0  for all 0 < g*L <= 1!
    for r in [q(1, 4), q(1, 2), q(3, 4), q(99, 100), ONE]:
        r2 = r * r
        # Compute exact 3x3 matrix of LHS in basis (f0, ft0, f1):
        #   ||f0||^2 - ||f1||^2: diag(1, 0, -1)
        #   -2 <f0 - f1, ft0>: (0,1)=-1, (1,0)=-1, (1,2)=+1, (2,1)=+1
        #   -r^2 ||f0 - ft0||^2: (0,0)=-r^2, (0,1)=+r^2, (1,0)=+r^2, (1,1)=-r^2
        #   +||f1 - ft0||^2: (1,1)=+1, (1,2)=-1, (2,1)=-1, (2,2)=+1
        M_mono = [
            [ONE - r2, -(ONE - r2), ZERO],
            [-(ONE - r2), ONE - r2, ZERO],
            [ZERO, ZERO, ZERO],
        ]
        # Verify entry-by-entry reconstruction from the 4 terms:
        M_re = [
            [ONE - r2, -ONE + r2, ZERO],
            [-ONE + r2, -r2 + ONE, ONE - ONE],
            [ZERO, ONE - ONE, -ONE + ONE],
        ]
        v.check_eq(M_mono, M_re, "Quadratic-h monotonicity Gram matrix exact identity")
        ok_m, _, D_m, res_m = ldlt_certificate(M_mono, strict=False)
        v.check(ok_m and res_m, "Quadratic-h exact PSD monotonicity certificate")
        v.check_eq(D_m[0], ONE - r2, "Quadratic-h exact dissipation factor (1 - g^2*L^2)")
        v.check_eq(D_m[1], ZERO, "Quadratic-h exact rank-1 factorization")

    # 2B-ii: Exact Self-Concordant + Relative-Strong-Monotonicity Restoration Ball:
    # From d/dt R_loc(z) = -2 <nabla F(z) v, v> + D^3 h(z)[v, v, v] <= -2 ||v||_H^2 (mu - M ||v||_H):
    # Verify exact sign change at the Dikin-residual threshold ||v||_H = mu / M!
    for mu_sc, M_sc in [(q(1, 2), ONE), (ONE, q(2, 1)), (q(3, 4), q(3, 2))]:
        thresh = qdiv(mu_sc, M_sc)
        v_in = qdiv(thresh * q(9, 10), ONE)
        v_out = qdiv(thresh * q(11, 10), ONE)
        rate_in = -TWO * v_in * v_in * (mu_sc - M_sc * v_in)
        rate_out_worst = -TWO * v_out * v_out * (mu_sc - M_sc * v_out)
        v.check(rate_in < ZERO, "Self-concordant Dikin ball strictly decreases R_loc for ||v||_H < mu/M")
        v.check(rate_out_worst > ZERO, "Self-concordant cubic term overcomes mu outside ||v||_H > mu/M")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Exact Relative-Strong-Monotonicity Contraction Laws
# ---------------------------------------------------------------------------

def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_contraction_frontiers")

    # 3A: Exact General Legendre Bregman Mirror-Prox Contraction Law:
    #   rho_MP^Breg(g; mu, L) = (1 - g^2*L^2 + g^3*L^2*mu) / (1 + g*mu - g^2*L^2)
    #                         = 1 - g*mu*(1 - g^2*L^2) / (1 + g*mu - g^2*L^2).
    # Verify exact cancellation of the D_h(zt_k, z_k) coefficient, strict contraction in (0, 1),
    # and exact optimality equation 2*x^3 = kappa*(1 - x^2)^2 (x = g*L, kappa = L/mu)!
    for mu_v, L_v in [(1, 1), (1, 2), (1, 5), (2, 7), (1, 10)]:
        mu, L = q(mu_v), q(L_v)
        for num, den in [(1, 10), (1, 3), (1, 2), (3, 4), (9, 10)]:
            g = qdiv(q(num, den), L)
            x2 = g * g * L * L
            gm = g * mu
            theta = qdiv(gm * (ONE - x2), ONE - x2 + x2 * gm)
            v.check(ZERO < theta and theta < gm, "Bregman MP theta in (0, g*mu)")
            # Exact coefficient on D_h(zt_k, z_k): -1 + (1 + theta)*x2 + theta^2*x2/(gm - theta) == 0!
            coeff_zt_z0 = -ONE + (ONE + theta) * x2 + qdiv(theta * theta * x2, gm - theta)
            v.check_eq(coeff_zt_z0, ZERO, "Bregman MP exact D_h(zt, z0) cancellation")
            rho = qdiv(ONE, ONE + theta)
            rho_closed = qdiv(ONE - x2 + x2 * gm, ONE + gm - x2)
            v.check_eq(rho, rho_closed, "Bregman MP exact closed-form contraction factor")
            v.check(ZERO < rho and rho < ONE, "Bregman MP strict contraction rho in (0, 1)")

    # Verify exact optimality equation 2*x^3 - kappa*(1 - x^2)^2 = 0 at exact rational brackets
    # for kappa = 1 (x* in (593/1000, 595/1000)) and kappa = 2 (x* in (670/1000, 672/1000)):
    def mp_opt_poly(x, kap):
        return TWO * qpow(x, 3) - kap * qpow(ONE - x * x, 2)

    v.check(mp_opt_poly(q(593, 1000), ONE) < ZERO and mp_opt_poly(q(595, 1000), ONE) > ZERO, "Bregman MP optimal x*(kappa=1) bracket")
    v.check(mp_opt_poly(q(670, 1000), TWO) < ZERO and mp_opt_poly(q(672, 1000), TWO) > ZERO, "Bregman MP optimal x*(kappa=2) bracket")

    # 3B: Exact General Legendre Bregman OMD Lifted 2-Step Contraction Law:
    #   V_k = D_h(z*, z_k) + D_h(z_k, zt_{k-1}),  V_{k+1} <= rho_OMD * V_k  for all 0 < g*L < 1/2.
    # Exact quadratic for optimal theta_OMD in (0, g*mu):
    #   Q(theta) = 2*x^2*theta^2 - (1 - 4*x^2*(1 - g*mu))*theta + g*mu*(1 - 4*x^2) >= 0.
    # Closed-form rational lower bound theta_rat = g*mu*(1 - 4*x^2) / (1 - 4*x^2 + 4*x^2*g*mu)
    # yields strictly valid exact rational contraction factor:
    #   rho_OMD_rat = (1 - 4*x^2 + 4*x^2*g*mu) / (1 + g*mu - 4*x^2) < 1!
    for mu_v, L_v in [(1, 1), (1, 2), (1, 5), (1, 10)]:
        mu, L = q(mu_v), q(L_v)
        for num, den in [(1, 10), (1, 4), (2, 5), (9, 20)]:
            g = qdiv(q(num, den), L)
            x2 = g * g * L * L
            gm = g * mu
            t_rat = qdiv(gm * (ONE - FOUR * x2), ONE - FOUR * x2 + FOUR * x2 * gm)
            v.check(ZERO < t_rat and t_rat < gm, "Bregman OMD rational theta in (0, g*mu)")
            # Check exact Lyapunov coefficient <= 1:
            #   4*x^2*(1 + t) + 2*x^2*t^2/(gm - t) <= 1!
            lhs_omd = FOUR * x2 * (ONE + t_rat) + qdiv(TWO * x2 * t_rat * t_rat, gm - t_rat)
            v.check(lhs_omd < ONE, "Bregman OMD exact lifted Lyapunov contraction inequality")
            # Check exact quadratic Q(t_rat) == 2*x^2*t_rat^2 > 0:
            q_val = TWO * x2 * t_rat * t_rat - (ONE - FOUR * x2 * (ONE - gm)) * t_rat + gm * (ONE - FOUR * x2)
            v.check_eq(q_val, TWO * x2 * t_rat * t_rat, "Bregman OMD exact quadratic slack == 2*x^2*t_rat^2")
            rho_omd_rat = qdiv(ONE, ONE + t_rat)
            v.check_eq(rho_omd_rat, qdiv(ONE - FOUR * x2 + FOUR * x2 * gm, ONE + gm - FOUR * x2), "Bregman OMD rational rho formula")
            v.check(ZERO < rho_omd_rat and rho_omd_rat < ONE, "Bregman OMD strict contraction")

    # 3C: Exact Zero-Gap Tight Euclidean/Mahalanobis EG Contraction Theorem!
    # For ALL 0 < mu <= L and ALL 0 < g*L < 1:
    #   r(g; mu, L) = (1 - g*L + g^2*L*mu) / (1 - g*L + g*mu),
    #   M_PEP = r^2 M_{z0} - M_{z1} - (2*g*r) C_{SM}(zt0, z*) - (g*r/L) C_{Lip}(zt0, z0) >= 0,
    # matched with EXACT EQUALITY by the 1D piecewise-linear (mu, L)-strongly monotone Lipschitz operator
    #   F(x) = mu*x (x <= zt0), mu*zt0 + L*(x - zt0) (x > zt0)!
    for mu_v, L_v in [(1, 1), (1, 2), (1, 4), (1, 5), (1, 9), (2, 7)]:
        mu, L = q(mu_v), q(L_v)
        for num, den in [(1, 10), (1, 2), (2, 3), (3, 4), (9, 10)]:
            g = qdiv(q(num, den), L)
            denom = ONE - g * (L - mu)
            r = qdiv(ONE - g * L + g * g * L * mu, denom)
            l1 = TWO * g * r
            l5 = qdiv(g * r, L)
            M_pep = [
                [r * r - ONE + l1 * mu, -l1 * g * mu, g - qdiv(l1, TWO)],
                [-l1 * g * mu, l1 * g * g * mu - l5 * (g * g * L * L - ONE), qdiv(l1 * g, TWO) - l5],
                [g - qdiv(l1, TWO), qdiv(l1 * g, TWO) - l5, -g * g + l5],
            ]
            ok_p, _, D_p, res_p = ldlt_certificate(M_pep, strict=False)
            v.check(ok_p and res_p, "Exact 3x3 Euclidean EG LDL^T PEP certificate")
            v.check_eq(D_p[2], ZERO, "Exact rank-2 degeneracy det(M_PEP) == 0")

            # Verify exact closed-form principal minors:
            x = g * L
            y = g * mu
            m22_closed = qdiv(g * qpow(ONE - x, 2), L * denom)
            m00_closed = qdiv(y * y * (ONE - x * x + TWO * x * y), denom * denom)
            det02_closed = qdiv(g * y * y * qpow(ONE - x, 2) * (ONE - x + x * y), L * qpow(denom, 3))
            v.check_eq(M_pep[2][2], m22_closed, "M_PEP[2][2] exact closed form")
            v.check_eq(M_pep[0][0], m00_closed, "M_PEP[0][0] exact closed form")
            v.check_eq(M_pep[0][0] * M_pep[2][2] - M_pep[0][2] * M_pep[0][2], det02_closed, "M_PEP 2x2 minor exact closed form")

            # Verify EXACT primal attainment by 1D piecewise-linear (mu, L) operator F:
            z0 = ONE
            f0 = qdiv(mu, denom)
            zt0 = z0 - g * f0
            ft0 = mu * zt0
            z1 = z0 - g * ft0
            v.check_eq(zt0, qdiv(ONE - x, denom), "1D witness exact zt0")
            v.check(zt0 > ZERO and zt0 < z0, "1D witness kink lies strictly in (0, z0)")
            # Check F(z0) = mu*zt0 + L*(z0 - zt0) == f0 identically!
            v.check_eq(mu * zt0 + L * (z0 - zt0), f0, "1D witness F(z0) == f0 identically")
            v.check_eq(z1, r * z0, "1D witness attains z1 == r * z0 identically")
            v.check_eq(z1 * z1, r * r * z0 * z0, "1D witness attains ||z1||^2 == r^2 ||z0||^2 ZERO GAP")
            # Check that nonlinear witness strictly beats 1D linear witness when L > mu and g*L <= 1/(1+1/kappa):
            if L > mu and g <= qdiv(ONE, L + mu):
                lin_r = ONE - g * mu + g * g * mu * mu
                v.check(r > lin_r, "Nonlinear 1D piecewise-linear witness strictly beats linear rate")

    # Verify exact rational optimal step size g* = 1/(L + sqrt(mu*L)) for square condition numbers kappa = k^2:
    for k_int in [1, 2, 3, 4]:
        mu = ONE
        L = q(k_int * k_int)
        g_star = qdiv(ONE, L + q(k_int))
        denom_s = ONE - g_star * (L - mu)
        r_star = qdiv(ONE - g_star * L + g_star * g_star * L * mu, denom_s)
        r_closed = ONE - qdiv(ONE, qpow(q(k_int) + ONE, 2))
        v.check_eq(r_star, r_closed, "Optimal EG rate at kappa = k^2 matches 1 - 1/(k+1)^2")
        # Check g_star beats perturbed g_star * (1 +- 1/100):
        for mult in [q(99, 100), q(101, 100)]:
            g_p = g_star * mult
            r_p = qdiv(ONE - g_p * L + g_p * g_p * L * mu, ONE - g_p * (L - mu))
            v.check(r_p > r_star, "Optimal g* strictly beats perturbed step sizes")

    # 3C-ii: Exact divergence transition past g*L = 1 on strongly monotone linear F(x) = L*x:
    for g_div in [q(101, 100), q(6, 5), q(2, 1)]:
        # At L = 1, z1 = (1 - g + g^2) z0 > z0 for ALL g > 1!
        v.check(ONE - g_div + g_div * g_div > ONE, "Strongly monotone MP strictly diverges past g*L = 1")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Exact EMP & OMWU Phase Diagram for Matrix Games
# ---------------------------------------------------------------------------

def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_emp_omwu_phase_diagram")

    # 4A-i: Matching Pennies A_MP = [[1, -1], [-1, 1]] on Delta_2 x Delta_2.
    # Exact EMP Jacobian at Nash (0, 0): J_EMP(g) = [[1 - g^2, -g], [g, 1 - g^2]].
    # Char poly: mu^2 - 2*(1 - g^2)*mu + (1 - g^2 + g^4) = 0.
    # Exact Jury test: stable iff 0 < g < 1; at g = 1, eigenvalues +-i (exact 1:4 resonance);
    # for g > 1, det = 1 - g^2 + g^4 > 1 (strictly unstable!).
    for g_emp, exp_ok in [(q(1, 2), True), (q(99, 100), True), (ONE, False), (q(101, 100), False), (q(3, 2), False)]:
        g2 = g_emp * g_emp
        det_emp = ONE - g2 + g2 * g2
        tr_emp = TWO * (ONE - g2)
        ok_e, info_e = jury_deg2(ONE, -tr_emp, det_emp)
        v.check_eq(ok_e, exp_ok, "EMP Matching Pennies exact Jury stability at g=" + str(g_emp))
        if g_emp == ONE:
            v.check_eq(tr_emp, ZERO, "EMP at g=1 exact trace 0 (eigenvalues +-i)")
            v.check_eq(det_emp, ONE, "EMP at g=1 exact det 1 (unit circle)")

    # 4A-ii: Exact Analytic Period-4 Limit Cycle of EMP for EVERY g > 1!
    # Orbit: (R, 0) -> (0, R) -> (-R, 0) -> (0, -R) -> (R, 0), where R > 0 solves g * tanh(R) = R!
    # Quarter-turn return Jacobian M_1 has:
    #   tr(M_1)  = 2 * alpha,   where alpha = g * sech^2(R) = 2*R / sinh(2*R) in (0, 1),
    #   det(M_1) = 1 - g^2 * s * (1 - alpha^2),  where g^2 * s = R^2 / sinh^2(R) in (0, 1).
    # Jury stability conditions:
    #   (J1) det(M_1) < 1         <=> g^2*s*(1 - alpha^2) > 0,
    #   (J2) 1 - tr + det > 0     <=> (1 - alpha)*(2 - g^2*s*(1 + alpha)) > 0,
    #   (J3) 1 + tr + det > 0     <=> (1 + alpha)*(2 - g^2*s*(1 - alpha)) > 0!
    # Certify via EXACT RATIONAL Taylor brackets for R in {1/10, 1/2, 1, 3/2, 2}:
    for R_val in [q(1, 10), q(1, 2), ONE, q(3, 2), TWO]:
        s_lo, s_hi, c_lo, c_hi = sinh_cosh_bounds(R_val, terms=14)
        s2_lo, s2_hi, _, _ = sinh_cosh_bounds(TWO * R_val, terms=16)
        # Bracket g = R / tanh(R) = R * cosh(R) / sinh(R) > 1:
        g_lo = qdiv(R_val * c_lo, s_hi)
        g_hi = qdiv(R_val * c_hi, s_lo)
        v.check(g_lo > ONE, "Period-4 orbit step size g(R) > 1 strictly")
        # Bracket g^2 * s = R^2 / sinh^2(R) in (0, 1):
        g2s_lo = qdiv(R_val * R_val, s_hi * s_hi)
        g2s_hi = qdiv(R_val * R_val, s_lo * s_lo)
        v.check(ZERO < g2s_lo and g2s_hi < ONE, "Exact bracket 0 < g^2*s = (R/sinh(R))^2 < 1")
        # Bracket alpha = 2*R / sinh(2*R) in (0, 1):
        al_lo = qdiv(TWO * R_val, s2_hi)
        al_hi = qdiv(TWO * R_val, s2_lo)
        v.check(ZERO < al_lo and al_hi < ONE, "Exact bracket 0 < alpha = 2R/sinh(2R) < 1")
        # Certify all three Jury inequalities strictly across the entire interval box!
        det_lo = ONE - g2s_hi * (ONE - al_lo * al_lo)
        det_hi = ONE - g2s_lo * (ONE - al_hi * al_hi)
        j2_lo = (ONE - al_hi) * (TWO - g2s_hi * (ONE + al_hi))
        j3_lo = (ONE + al_lo) * (TWO - g2s_hi * (ONE - al_lo))
        v.check(det_lo > ZERO and det_hi < ONE, "Period-4 orbit exact Jury 0 < det(M_1) < 1")
        v.check(j2_lo > ZERO, "Period-4 orbit exact Jury 1 - tr(M_1) + det(M_1) > 0")
        v.check(j3_lo > ZERO, "Period-4 orbit exact Jury 1 + tr(M_1) + det(M_1) > 0")

    # Also certify exact period-4 existence bracket for concrete rational step sizes g in {11/10, 6/5, 3/2, 2}:
    # Check f(R) = g * tanh(R) - R changes sign from + to - on exact rational intervals [R_a, R_b]!
    p4_brackets = [
        (q(11, 10), q(54, 100), q(56, 100)),
        (q(6, 5), q(78, 100), q(80, 100)),
        (q(3, 2), q(128, 100), q(130, 100)),
        (TWO, q(191, 100), q(192, 100)),
    ]
    for g_r, r_a, r_b in p4_brackets:
        ta_lo, _ = tanh_bounds(r_a, terms=14)
        _, tb_hi = tanh_bounds(r_b, terms=14)
        v.check(g_r * ta_lo - r_a > ZERO, "f(R_a) = g*tanh(R_a) - R_a > 0")
        v.check(g_r * tb_hi - r_b < ZERO, "f(R_b) = g*tanh(R_b) - R_b < 0")

    # 4A-iii: Exact OMWU Phase Transition at g_crit^{OMWU} = 1 / sqrt(3)!
    # Real degree-4 char poly: P_OMWU(mu; u) = mu^4 - 2*mu^3 + (1 + 4u)*mu^2 - 4u*mu + u, where u = g^2 * omega^2.
    # Exact algebraic factorization of Jury determinant: c0 - c2 == u * (1 - 3*u) * (1 + u)^2!
    for u_val, exp_stable in [
        (q(1, 10), True),
        (q(1, 4), True),
        (q(33, 100), True),
        (q(1, 3), False),
        (q(34, 100), False),
        (q(1, 2), False),
    ]:
        ok_o, info_o = jury_deg4(ONE, -TWO, ONE + FOUR * u_val, -FOUR * u_val, u_val)
        v.check_eq(ok_o, exp_stable, "OMWU exact Jury stability at u = g^2*omega^2 = " + str(u_val))
        v.check_eq(
            info_o["c0"] - info_o["c2"],
            u_val * (ONE - THREE * u_val) * qpow(ONE + u_val, 2),
            "Exact Jury factorization c0 - c2 == u*(1 - 3u)*(1 + u)^2",
        )

    # Verify exact 1:6 resonance factorization of P_OMWU(mu; u = 1/3):
    #   mu^4 - 2*mu^3 + (7/3)*mu^2 - (4/3)*mu + 1/3 == (mu^2 - mu + 1) * (mu^2 - mu + 1/3)!
    # Note: roots of mu^2 - mu + 1 = 0 are e^{+- i pi/3} (unit circle, 60-degree resonance!);
    #       roots of mu^2 - mu + 1/3 = 0 have |mu|^2 = 1/3 < 1!
    for mu_test in [ZERO, ONE, -ONE, TWO, q(1, 2), q(3, 5)]:
        lhs_p = poly_eval([q(1, 3), q(-4, 3), q(7, 3), -TWO, ONE], mu_test)
        rhs_p = (mu_test * mu_test - mu_test + ONE) * (mu_test * mu_test - mu_test + q(1, 3))
        v.check_eq(lhs_p, rhs_p, "Exact 1:6 resonance factorization of P_OMWU at u=1/3")

    # 4A-iv: Exact Q(sqrt(3), i) Center-Manifold Normal Form of Matching Pennies OMWU at g = 1/sqrt(3)!
    # Represent (a + b*sqrt(3)) + i*(c + d*sqrt(3)) as exact 4-tuple (a, b, c, d) of Fractions (zero floats, zero complex!).
    def qs3_mul(x, y):
        # Multiply (x0 + x1*sqrt(3)) * (y0 + y1*sqrt(3))
        return (x[0] * y[0] + THREE * x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def qs3i_add(u, w):
        return (u[0] + w[0], u[1] + w[1], u[2] + w[2], u[3] + w[3])

    def qs3i_sub(u, w):
        return (u[0] - w[0], u[1] - w[1], u[2] - w[2], u[3] - w[3])

    def qs3i_mul(u, w):
        re_u, im_u = (u[0], u[1]), (u[2], u[3])
        re_w, im_w = (w[0], w[1]), (w[2], w[3])
        rr = qs3_mul(re_u, re_w)
        ii = qs3_mul(im_u, im_w)
        ri = qs3_mul(re_u, im_w)
        ir = qs3_mul(im_u, re_w)
        return (rr[0] - ii[0], rr[1] - ii[1], ri[0] + ir[0], ri[1] + ir[1])

    def qs3i_conj(u):
        return (u[0], u[1], -u[2], -u[3])

    def qs3i_scale(s, u):
        return (s * u[0], s * u[1], s * u[2], s * u[3])

    q_one = (ONE, ZERO, ZERO, ZERO)
    q_ig = (ZERO, ZERO, ZERO, q(1, 3))                  # i * gamma = i * sqrt(3) / 3
    mu1 = (q(1, 2), ZERO, ZERO, q(1, 2))                # e^{i*pi/3} = 1/2 + i*sqrt(3)/2
    mu2 = (q(1, 2), ZERO, ZERO, q(1, 6))                # (1/sqrt(3)) * e^{i*pi/6} = 1/2 + i*sqrt(3)/6
    mu1_bar = qs3i_conj(mu1)
    # 1. Exact modulus squared: |mu1|^2 == 1, |mu2|^2 == 1/3
    v.check_eq(qs3i_mul(mu1, mu1_bar), q_one, "OMWU critical |mu1|^2 == 1 over Q(sqrt(3), i)")
    v.check_eq(qs3i_mul(mu2, qs3i_conj(mu2)), (q(1, 3), ZERO, ZERO, ZERO), "OMWU critical |mu2|^2 == 1/3")
    # 2. Exact Vieta roots of mu^2 - (1 + 2*i*gamma)*mu + i*gamma = 0:
    v.check_eq(qs3i_add(mu1, mu2), qs3i_add(q_one, qs3i_scale(TWO, q_ig)), "OMWU critical mu1 + mu2 == 1 + 2*i*gamma")
    v.check_eq(qs3i_mul(mu1, mu2), q_ig, "OMWU critical mu1 * mu2 == i*gamma")
    # 3. Exact cancellation of i*gamma in dual projection: mu1 - mu2 == i*gamma
    v.check_eq(qs3i_sub(mu1, mu2), q_ig, "OMWU critical mu1 - mu2 == i*gamma")
    # 4. Exact non-resonance of bar(w)^3: bar(mu1)^3 == -1 != mu1
    mu1_bar_cubed = qs3i_mul(qs3i_mul(mu1_bar, mu1_bar), mu1_bar)
    v.check_eq(mu1_bar_cubed, (-ONE, ZERO, ZERO, ZERO), "OMWU critical bar(mu1)^3 == -1")
    v.check(mu1_bar_cubed != mu1, "OMWU critical bar(w)^3 monomial is non-resonant")
    # 5. Exact resonant cubic coefficient c_res = -(2*mu1 - 1)/4 == -i*sqrt(3)/4
    c_res = qs3i_scale(q(-1, 4), qs3i_sub(qs3i_scale(TWO, mu1), q_one))
    v.check_eq(c_res, (ZERO, ZERO, ZERO, q(-1, 4)), "OMWU critical resonant cubic c_res == -i*sqrt(3)/4")
    # 6. Exact radial Lyapunov coefficient Re(bar(mu1) * c_res) == -3/8 < 0 (strict nonlinear LAS!)
    rad_prod = qs3i_mul(mu1_bar, c_res)
    v.check_eq(rad_prod, (q(-3, 8), ZERO, ZERO, q(-1, 8)), "OMWU critical bar(mu1)*c_res == -3/8 - i*sqrt(3)/8")
    v.check(rad_prod[0] < ZERO and rad_prod[1] == ZERO, "OMWU critical radial cubic coeff -3/8 < 0 certifies LAS")

    # 4B-i: Asymmetric 2x2 Matrix Game A_asym = [[4, 0], [0, 1]]:
    #   Delta = 4 - 0 - 0 + 1 = 5,  p* = (1 - 0)/5 = 1/5,  q* = (1 - 0)/5 = 1/5.
    #   omega_A^2 = Delta^2 * p*(1-p*) * q*(1-q*) = 25 * (4/25) * (4/25) = 16/25 => omega_A = 4/5 in Q!
    #   Exact g_crit^{EMP}(A_asym) = 5/4 (exceeds global tangent Pinsker bound 1/L_tan = 4/5 by factor 25/16!).
    #   Exact g_crit^{OMWU}(A_asym) = 5 / (4 sqrt(3)), i.e. g_crit^2 = 25/48!
    a11, a12, a21, a22 = FOUR, ZERO, ZERO, ONE
    Delta = a11 - a12 - a21 + a22
    ps = qdiv(a22 - a21, Delta)
    qs = qdiv(a22 - a12, Delta)
    omega_sq = Delta * Delta * ps * (ONE - ps) * qs * (ONE - qs)
    v.check_eq(Delta, q(5), "A_asym Delta == 5")
    v.check_eq(ps, q(1, 5), "A_asym unique Nash p* == 1/5")
    v.check_eq(qs, q(1, 5), "A_asym unique Nash q* == 1/5")
    v.check_eq(omega_sq, q(16, 25), "A_asym exact omega_A^2 == 16/25")
    v.check(is_exact_square_q(omega_sq), "A_asym omega_A is rational (4/5)")
    # Verify intrinsic simplex-tangent Lipschitz constant L_tan = |Delta|/4 = 5/4 vs ambient L_amb = 2:
    L_tan_asym = qdiv(Delta, FOUR)
    L_amb_asym = qdiv(FOUR, TWO)
    v.check_eq(qdiv(ONE, L_tan_asym), q(4, 5), "A_asym intrinsic tangent Pinsker bound 1/L_tan == 4/5")
    v.check(L_tan_asym < L_amb_asym, "A_asym intrinsic tangent L_tan = 5/4 strictly tighter than ambient L_amb = 2")
    v.check_eq(qdiv(q(5, 4), q(4, 5)), q(25, 16), "A_asym local/global frontier ratio == 25/16")
    # Verify EMP and OMWU Jury stability straddling exact thresholds on A_asym:
    for g_a, exp_emp in [(q(124, 100), True), (q(5, 4), False), (q(126, 100), False)]:
        u_a = g_a * g_a * omega_sq
        ok_ea, _ = jury_deg2(ONE, -TWO * (ONE - u_a), ONE - u_a + u_a * u_a)
        v.check_eq(ok_ea, exp_emp, "A_asym EMP Jury stability at g=" + str(g_a))
    for g_a, exp_omwu in [(q(72, 100), True), (q(73, 100), False)]:
        u_a = g_a * g_a * omega_sq
        ok_oa, _ = jury_deg4(ONE, -TWO, ONE + FOUR * u_a, -FOUR * u_a, u_a)
        v.check_eq(ok_oa, exp_omwu, "A_asym OMWU Jury stability at g=" + str(g_a))

    # 4B-ii: 3x3 Rock-Paper-Scissors A_RPS = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]:
    #   Unique Nash x* = y* = (1/3, 1/3, 1/3).
    #   On tangent space T = {sum v_i = 0}, A_RPS^2 = -3 I_T, and dx = (1/3) du,
    #   so linearized skew operator (1/3)*A_RPS satisfies ((1/3)*A_RPS)^2 = -(1/3) I_T => omega_RPS^2 = 1/3!
    #   Exact thresholds: g_crit^{OMWU}(RPS) = 1 (EXACT INTEGER!), g_crit^{EMP}(RPS) = sqrt(3)!
    A_rps = [[ZERO, -ONE, ONE], [ONE, ZERO, -ONE], [-ONE, ONE, ZERO]]
    # Verify A_rps^2 * v == -3 * v on basis {(1, -1, 0), (1, 0, -1)} of T:
    for vec in ([ONE, -ONE, ZERO], [ONE, ZERO, -ONE]):
        av = [sum(A_rps[i][j] * vec[j] for j in range(3)) for i in range(3)]
        a2v = [sum(A_rps[i][j] * av[j] for j in range(3)) for i in range(3)]
        v.check_eq(a2v, [-THREE * c for c in vec], "A_RPS^2 == -3 * I_T on tangent basis")
    omega_rps_sq = q(1, 3)
    for g_r, exp_omwu in [(q(99, 100), True), (ONE, False), (q(101, 100), False)]:
        u_r = g_r * g_r * omega_rps_sq
        ok_or, _ = jury_deg4(ONE, -TWO, ONE + FOUR * u_r, -FOUR * u_r, u_r)
        v.check_eq(ok_or, exp_omwu, "RPS OMWU exact integer threshold g_crit = 1 check at g=" + str(g_r))
    for g_r, exp_emp in [(q(173, 100), True), (q(174, 100), False)]:
        u_r = g_r * g_r * omega_rps_sq
        ok_er, _ = jury_deg2(ONE, -TWO * (ONE - u_r), ONE - u_r + u_r * u_r)
        v.check_eq(ok_er, exp_emp, "RPS EMP exact threshold g_crit = sqrt(3) check at g=" + str(g_r))


# ---------------------------------------------------------------------------
# Section 5: AST Zero-Float Audit, Strict JSON Validation, and Negative Controls
# ---------------------------------------------------------------------------

def verify_section_5_hygiene_and_negatives(v):
    v.begin("sec5_ast_json_and_negative_controls")
    here = os.path.dirname(os.path.abspath(__file__))

    # 1. AST self-audit of verify.py
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=self_path)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction")}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                v.check(alias.name in allowed_imports, "Allowlisted import: " + alias.name)
        elif isinstance(node, ast.ImportFrom):
            v.check(node.level == 0, "Absolute import only")
            for alias in node.names:
                v.check((node.module, alias.name) in allowed_from, "Allowlisted from-import")
        elif isinstance(node, ast.Assert):
            v.check(False, "Assert statements are forbidden")
        elif isinstance(node, ast.Div):
            v.check(False, "True division `/` is forbidden")
        elif isinstance(node, ast.Pow):
            v.check(False, "Power operator `**` is forbidden")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (float, complex)):
                v.check(False, "Float/complex literal is forbidden")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                v.check(False, "float()/complex() calls are forbidden")
    v.check(True, "AST zero-float / allowlist / -O-safe audit passed")

    # 2. Strict UTF-8 prior-art.json validation (no duplicate keys, no floats, no nonfinite constants)
    pa_path = os.path.join(here, "prior-art.json")
    with open(pa_path, "r", encoding="utf-8") as fh:
        pa_raw = fh.read()

    def reject_dups(pairs):
        obj = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON key: " + key)
            obj[key] = val
        return obj

    def reject_float(tok):
        raise ValueError("Float token forbidden in JSON: " + tok)

    def reject_const(tok):
        raise ValueError("Nonfinite JSON constant forbidden: " + tok)

    pa = json.loads(
        pa_raw,
        object_pairs_hook=reject_dups,
        parse_float=reject_float,
        parse_constant=reject_const,
    )
    v.check(isinstance(pa, dict), "prior-art.json parses as strict dict")
    v.check_eq(pa.get("angles_completed"), ["A", "B", "C", "D", "E"], "All 5 prior-art venues completed")
    v.check("per_theorem_novelty" in pa and len(pa["per_theorem_novelty"]) >= 4, "Per-theorem novelty present")
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    for key, entry in pa["per_theorem_novelty"].items():
        v.check(entry.get("classification") in valid_cls, "Valid novelty classification for " + key)
    v.check("evidence" in pa and len(pa["evidence"]) >= 20, "Primary evidence records present")
    valid_venues = {"A", "B", "C", "D", "E"}
    for rec in pa["evidence"]:
        v.check(rec.get("venue") in valid_venues, "Evidence venue valid: " + str(rec.get("id")))
        v.check(isinstance(rec.get("summary"), str) and len(rec["summary"]) > 10, "Evidence summary present: " + str(rec.get("id")))
        v.check(isinstance(rec.get("url"), str) and rec["url"].startswith("https://"), "Evidence HTTPS URL present: " + str(rec.get("id")))

    # 3. Fail-closed negative controls (verifiers MUST reject corrupted witnesses!)
    # (a) LDL^T rejects indefinite and asymmetric matrices
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    ok_asym, _, _, _ = ldlt_certificate([[ONE, ONE], [ZERO, ONE]], strict=False)
    ok_sing_pd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sing_psd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=False)
    v.check(not ok_indef, "Negative control: LDL^T rejects indefinite matrix")
    v.check(not ok_asym, "Negative control: LDL^T rejects asymmetric matrix")
    v.check((not ok_sing_pd) and ok_sing_psd, "Negative control: strict LDL^T rejects singular PSD")

    # (b) Theorem 1: OMD Gram certificate MUST fail past g1*L = 1/2 (e.g., g1*L = 51/100)!
    r_bad = q(51, 100)
    v.check(ONE - FOUR * r_bad * r_bad < ZERO, "Negative control: OMD Lyapunov dissipation turns negative past g1*L=1/2")

    # (c) Theorem 2: Quadratic-h monotonicity Gram matrix MUST fail past g*L = 1 (e.g., g*L = 11/10)!
    r2_bad = q(121, 100)
    M_mono_bad = [[ONE - r2_bad, -(ONE - r2_bad), ZERO], [-(ONE - r2_bad), ONE - r2_bad, ZERO], [ZERO, ZERO, ZERO]]
    ok_mb, _, _, _ = ldlt_certificate(M_mono_bad, strict=False)
    v.check(not ok_mb, "Negative control: Quadratic-h monotonicity LDL^T rejects g*L = 11/10")

    # (d) Theorem 3: Exact Euclidean EG PEP matrix MUST fail if we claim a rate tighter than r^2 (e.g. linear rate)!
    mu_n, L_n, g_n = ONE, TWO, q(1, 3)
    denom_n = ONE - g_n * (L_n - mu_n)
    r_true = qdiv(ONE - g_n * L_n + g_n * g_n * L_n * mu_n, denom_n)  # 5/6
    r_fake = r_true - q(1, 100)  # strictly below true worst case
    l1_n = TWO * g_n * r_true
    l5_n = qdiv(g_n * r_true, L_n)
    M_pep_bad = [
        [r_fake * r_fake - ONE + l1_n * mu_n, -l1_n * g_n * mu_n, g_n - qdiv(l1_n, TWO)],
        [-l1_n * g_n * mu_n, l1_n * g_n * g_n * mu_n - l5_n * (g_n * g_n * L_n * L_n - ONE), qdiv(l1_n * g_n, TWO) - l5_n],
        [g_n - qdiv(l1_n, TWO), qdiv(l1_n * g_n, TWO) - l5_n, -g_n * g_n + l5_n],
    ]
    ok_pb, _, _, _ = ldlt_certificate(M_pep_bad, strict=False)
    v.check(not ok_pb, "Negative control: Euclidean EG PEP LDL^T rejects claimed rate below r^2")

    # (e) Theorem 4: Jury deg-4 MUST reject unstable OMWU step size u = 1/3 and u = 2/5,
    #     and sign-flipped center-manifold cubic +i*sqrt(3)/4 yields positive (unstable) radial coeff +3/8!
    ok_j_bad1, _ = jury_deg4(ONE, -TWO, ONE + q(4, 3), -q(4, 3), q(1, 3))
    ok_j_bad2, _ = jury_deg4(ONE, -TWO, ONE + q(8, 5), -q(8, 5), q(2, 5))
    v.check((not ok_j_bad1) and (not ok_j_bad2), "Negative control: Jury deg-4 rejects critical and unstable OMWU")
    # Re( (1/2 - i*sqrt(3)/2) * (+i*sqrt(3)/4) ) = +3/8 > 0 (unstable):
    flipped_rad_re = q(1, 2) * ZERO - q(-1, 2) * q(1, 4) * THREE
    v.check(flipped_rad_re == q(3, 8) and flipped_rad_re > ZERO, "Negative control: flipped cubic sign yields unstable +3/8 > 0")

    # (f) Strict JSON parser MUST reject duplicate keys, float tokens, and NaN/Infinity!
    for bad_json in ('{"a": 1, "a": 2}', '{"a": 1.5}', '{"a": NaN}', '{"a": Infinity}'):
        rejected = False
        try:
            json.loads(
                bad_json,
                object_pairs_hook=reject_dups,
                parse_float=reject_float,
                parse_constant=reject_const,
            )
        except ValueError:
            rejected = True
        v.check(rejected, "Negative control: strict JSON rejects " + bad_json)


EXPECTED_COUNTS = {
    "sec1_theorem1_step_size_frontiers": 171,
    "sec2_theorem2_nonmonotonicity_dichotomy": 118,
    "sec3_theorem3_contraction_frontiers": 517,
    "sec4_theorem4_emp_omwu_phase_diagram": 93,
    "sec5_ast_json_and_negative_controls": 99,
}


def main():
    v = Verifier()
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_hygiene_and_negatives(v)

    if v.counts != EXPECTED_COUNTS:
        raise VerificationError(
            "Section count mismatch: got " + str(v.counts) + " vs expected " + str(EXPECTED_COUNTS)
        )

    total = sum(v.counts.values())
    print("ALL EXACT ZERO-FLOAT VERIFICATION CHECKS PASSED")
    for sec, cnt in v.counts.items():
        print("  " + sec + ": " + str(cnt))
    print("  TOTAL: " + str(total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
