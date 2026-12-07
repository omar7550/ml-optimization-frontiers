#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Exact Performance Estimation,
Over-Relaxation Phase Transitions, Inexact-f* Bifurcations, Non-Monotonicity
Ceilings, Two-Sided Separations, and Finite-Sum Curvature-Bias Laws for the
Polyak Stepsize Method.

Pure Python 3 standard library only (`ast`, `json`, `os`, `sys`,
`fractions.Fraction`, `urllib.parse.urlsplit`).
Strictly zero floats, zero complex numbers, zero `assert` statements, zero true
division `/` operators, zero power `**` operators, `-O`-safe, and fail-closed.
"""

import ast
import json
import os
import sys
from fractions import Fraction
from urllib.parse import urlsplit


class VerificationError(RuntimeError):
    """Raised when an exact-oracle verification check fails."""


ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
TWO = Fraction(2, 1)
THREE = Fraction(3, 1)
FOUR = Fraction(4, 1)
FIVE = Fraction(5, 1)
SIX = Fraction(6, 1)
EIGHT = Fraction(8, 1)
SIXTEEN = Fraction(16, 1)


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


def qmax(a, b):
    fa = to_q(a)
    fb = to_q(b)
    return fa if fa >= fb else fb


def qmin(a, b):
    fa = to_q(a)
    fb = to_q(b)
    return fa if fa <= fb else fb


def dot2(u, v):
    """Exact 2D inner product."""
    return u[0] * v[0] + u[1] * v[1]


def norm2_sq(u):
    """Exact 2D squared Euclidean norm."""
    return u[0] * u[0] + u[1] * u[1]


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

    res_ok = True
    for i in range(n):
        for j in range(n):
            s = ZERO
            for k in range(n):
                s = s + L[i][k] * D[k] * L[j][k]
            if s != A[i][j]:
                res_ok = False
    return res_ok, L, D, res_ok


def thg_all_pairs_1d(pts, mu, L):
    """Cleared-denominator THG interpolation slacks T_{i,j} for 1D points (x, g, f)."""
    m = to_q(mu)
    ll = to_q(L)
    slacks = {}
    n = len(pts)
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = xi - xj
            dg = gi - gj
            lhs = TWO * (ll - m) * (fi - fj - gj * dx)
            rhs = dg * dg + m * ll * dx * dx - TWO * m * dg * dx
            slacks[(i, j)] = lhs - rhs
    return slacks


def thg_all_pairs_2d(pts, mu, L):
    """Cleared-denominator THG interpolation slacks T_{i,j} for 2D points ((x,y),(gx,gy),f)."""
    m = to_q(mu)
    ll = to_q(L)
    slacks = {}
    n = len(pts)
    for i in range(n):
        xi, gi, fi = pts[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj, fj = pts[j]
            dx = (xi[0] - xj[0], xi[1] - xj[1])
            dg = (gi[0] - gj[0], gi[1] - gj[1])
            lhs = TWO * (ll - m) * (fi - fj - dot2(gj, dx))
            rhs = norm2_sq(dg) + m * ll * norm2_sq(dx) - TWO * m * dot2(dg, dx)
            slacks[(i, j)] = lhs - rhs
    return slacks


class Verifier:
    """Fail-closed exact check counter."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, section):
        if section in self.counts:
            raise VerificationError("Duplicate section: " + section)
        self.current = section
        self.counts[section] = 0

    def check(self, cond, msg):
        if self.current is None:
            raise VerificationError("Check outside section: " + msg)
        if not isinstance(cond, bool) or not cond:
            raise VerificationError("FAILED [" + self.current + "]: " + msg)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, a, b, msg):
        if a != b:
            raise VerificationError(
                "FAILED [" + self.current + "]: " + msg + " (" + str(a) + " != " + str(b) + ")"
            )
        self.counts[self.current] = self.counts[self.current] + 1


# ---------------------------------------------------------------------------
# Gram matrix builders for Theorem 1 (1A distance & 1B function value)
# ---------------------------------------------------------------------------

def build_dist_gram_2x2(mu, L, gam, alp, rho, l1, l2):
    """Exact 2x2 Gram matrix M on [x0, g0] for Theorem 1A identity (4)."""
    m = to_q(mu)
    ll = to_q(L)
    g = to_q(gam)
    a = to_q(alp)
    r = to_q(rho)
    lam1 = to_q(l1)
    lam2 = to_q(l2)
    m11 = (r - ONE) + m * ll * (lam1 + lam2)
    m12 = a - m * lam1 - ll * lam2
    m22 = -(a * a) + (lam1 + lam2) + qdiv(TWO * a * (ll - m), g) * (lam2 - lam1)
    return [[m11, m12], [m12, m22]]


def build_func_gram_3x3(mu, L, gam, alp):
    """Exact 3x3 Gram matrix M on [x0, g0, g1] for Theorem 1B rank-1 identity (7)."""
    m = to_q(mu)
    ll = to_q(L)
    g = to_q(gam)
    a = to_q(alp)
    t = m * a
    l01 = m * a * (a * ll - ONE)
    nu = qdiv(a * (ll + m) - TWO, TWO)
    denom = TWO * (ll - m)
    e0 = [ZERO, ZERO, ZERO]
    x0 = [ONE, ZERO, ZERO]
    g0 = [ZERO, ONE, ZERO]
    x1 = [ONE, -a, ZERO]
    g1 = [ZERO, ZERO, ONE]
    px = [e0, x0, x1]
    pg = [e0, g0, g1]

    M = [[ZERO, ZERO, ZERO] for _ in range(3)]
    M[1][1] = nu * a
    for (i, j, w) in ((0, 1, l01), (0, 2, t), (1, 2, ONE - t)):
        dx = [px[i][k] - px[j][k] for k in range(3)]
        dg = [pg[i][k] - pg[j][k] for k in range(3)]
        gj = pg[j]
        for r in range(3):
            for c in range(3):
                s_gj_dx = qdiv(gj[r] * dx[c] + gj[c] * dx[r], TWO)
                q_term = dg[r] * dg[c] + m * ll * dx[r] * dx[c] - m * (dg[r] * dx[c] + dg[c] * dx[r])
                M[r][c] = M[r][c] + w * s_gj_dx + qdiv(w * q_term, denom)
    return M


def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_multimetric_pep")

    # (1A) Exact 3-regime distance frontier over rational s = sqrt(kappa) > 1 (mu=1, L=s^2)
    s_grid = [q(6, 5), q(5, 4), q(4, 3), q(3, 2), q(7, 4), q(2, 1), q(3, 1), q(5, 1)]
    gam_grid = [q(1, 2), ONE, q(3, 2), TWO, q(9, 4), q(5, 2), THREE, q(7, 2), FOUR, q(9, 2)]

    for s in s_grid:
        mu = ONE
        L = s * s
        kap = L
        gam_minus = qdiv(TWO * (s + ONE) * (ONE + s + s * s - qpow(s, 3)), TWO * s * s + s + ONE)
        gam_plus = qdiv(TWO * (s + ONE) * (qpow(s, 3) + s * s + s - ONE), s * s * (s * s + s + TWO))
        gam_stab = TWO + qdiv(TWO, s)

        # Verify exact algebraic boundary identities B1 - B2 and B3 - B2
        for gam in gam_grid:
            b1 = qpow(ONE - qdiv(gam, s + ONE), 2)
            b2 = ONE - qdiv(gam * (FOUR - gam) * kap, qpow(kap + ONE, 2))
            b3 = qpow(qdiv(gam * s, s + ONE) - ONE, 2)

            b1_minus_b2_exact = qdiv(
                gam * (s - ONE) * (TWO * (s + ONE) * (ONE + s + s * s - qpow(s, 3)) - gam * (TWO * s * s + s + ONE)),
                qpow(s + ONE, 2) * qpow(s * s + ONE, 2),
            )
            b3_minus_b2_exact = qdiv(
                gam * s * (s - ONE) * (gam * s * s * (s * s + s + TWO) - TWO * (s + ONE) * (qpow(s, 3) + s * s + s - ONE)),
                qpow(s + ONE, 2) * qpow(s * s + ONE, 2),
            )
            v.check_eq(b1 - b2, b1_minus_b2_exact, "Exact B1 - B2 factorization")
            v.check_eq(b3 - b2, b3_minus_b2_exact, "Exact B3 - B2 factorization")

            rho = qmax(b1, qmax(b2, b3))
            # Check stability phase transition rho < 1 <=> gam < gam_stab
            v.check_eq(rho < ONE, gam < gam_stab, "Exact stability transition gam < 2 + 2/sqrt(kappa)")

            # Check LDL^T certificates across alpha in (gam/(2L), gam/(2mu))
            a_min = qdiv(gam, TWO * L)
            a_max = qdiv(gam, TWO * mu)
            S_val = qdiv(gam * (FOUR - gam), qpow(L + mu, 2)) if gam < FOUR else ZERO
            a_b2_lo = mu * S_val
            a_b2_hi = L * S_val

            for frac in (q(1, 5), q(2, 5), q(3, 5), q(4, 5)):
                alp = a_min + frac * (a_max - a_min)
                if gam < FOUR and a_b2_lo <= alp and alp <= a_b2_hi:
                    l1 = qdiv(L * S_val - alp, L - mu)
                    l2 = qdiv(alp - mu * S_val, L - mu)
                    v.check(l1 >= ZERO and l2 >= ZERO, "Middle band multipliers nonnegative")
                    M = build_dist_gram_2x2(mu, L, gam, alp, rho, l1, l2)
                    ok, _, _, res_ok = ldlt_certificate(M, strict=False)
                    v.check(ok and res_ok, "Middle band 2x2 LDL^T PSD")
                elif gam < FOUR and alp < a_b2_lo:
                    c1 = ONE - qdiv(TWO * alp * (L - mu), gam)
                    v.check(c1 > ZERO, "Lower tail c1 > 0")
                    A_lo = mu * L * c1 - mu * mu
                    B_lo = (rho - ONE) * c1 - mu * L * alp * alp + TWO * mu * alp
                    l1 = qdiv(-B_lo, TWO * A_lo)
                    v.check(l1 >= ZERO, "Lower tail vertex multiplier l1 >= 0")
                    M = build_dist_gram_2x2(mu, L, gam, alp, rho, l1, ZERO)
                    ok, _, _, res_ok = ldlt_certificate(M, strict=False)
                    v.check(ok and res_ok, "Lower tail 2x2 LDL^T PSD")
                else:
                    c2 = ONE + qdiv(TWO * alp * (L - mu), gam)
                    A_hi = mu * L * c2 - L * L
                    B_hi = (rho - ONE) * c2 - mu * L * alp * alp + TWO * L * alp
                    l2 = qdiv(-B_hi, TWO * A_hi)
                    v.check(l2 >= ZERO, "Upper tail vertex multiplier l2 >= 0")
                    M = build_dist_gram_2x2(mu, L, gam, alp, rho, ZERO, l2)
                    ok, _, _, res_ok = ldlt_certificate(M, strict=False)
                    v.check(ok and res_ok, "Upper tail 2x2 LDL^T PSD")

        # Verify exact matching witnesses for B1, B2, B3 at rational s = sqrt(kappa)
        # Witness B1: 1D C^{1,1} two-piece quadratic with kink t1 = s/(s+1), x0 = 1
        t1 = qdiv(s, s + ONE)
        g0_1 = mu * t1 + L * (ONE - t1)
        f0_1 = qdiv(mu * t1 * t1, TWO) + mu * t1 * (ONE - t1) + qdiv(L * qpow(ONE - t1, 2), TWO)
        sl1 = thg_all_pairs_1d([(ZERO, ZERO, ZERO), (ONE, g0_1, f0_1)], mu, L)
        v.check(min(sl1.values()) >= ZERO, "B1 witness THG valid")
        v.check_eq(sl1[(1, 0)], ZERO, "B1 witness T_{0,*} = 0 exact")
        for gam in (ONE, q(3, 2), TWO, THREE):
            x1_1 = ONE - qdiv(gam * f0_1, g0_1)
            v.check_eq(x1_1 * x1_1, qpow(ONE - qdiv(gam, s + ONE), 2), "B1 witness matches exact formula")

        # Witness B2: 2D quadratic f(x,y) = 1/2(mu x^2 + L y^2) at x0 = (s, 1)
        x0_2 = (s, ONE)
        g0_2 = (mu * s, L * ONE)
        f0_2 = qdiv(mu * s * s + L * ONE, TWO)
        for gam in (ONE, TWO, THREE):
            alp_2 = qdiv(gam * f0_2, norm2_sq(g0_2))
            v.check_eq(alp_2, qdiv(gam, L + mu), "B2 witness alpha = gamma/(L+mu)")
            x1_2 = (x0_2[0] - alp_2 * g0_2[0], x0_2[1] - alp_2 * g0_2[1])
            ratio_2 = qdiv(norm2_sq(x1_2), norm2_sq(x0_2))
            v.check_eq(ratio_2, ONE - qdiv(gam * (FOUR - gam) * kap, qpow(kap + ONE, 2)), "B2 witness matches exact formula")

        # Witness B3: 1D C^{1,1} two-piece quadratic with kink t3 = 1/(s+1), x0 = 1
        t3 = qdiv(ONE, s + ONE)
        g0_3 = L * t3 + mu * (ONE - t3)
        f0_3 = qdiv(L * t3 * t3, TWO) + L * t3 * (ONE - t3) + qdiv(mu * qpow(ONE - t3, 2), TWO)
        sl3 = thg_all_pairs_1d([(ZERO, ZERO, ZERO), (ONE, g0_3, f0_3)], mu, L)
        v.check(min(sl3.values()) >= ZERO, "B3 witness THG valid")
        v.check_eq(sl3[(0, 1)], ZERO, "B3 witness T_{*,0} = 0 exact")
        for gam in (TWO, q(5, 2), THREE, FOUR):
            x1_3 = ONE - qdiv(gam * f0_3, g0_3)
            v.check_eq(x1_3 * x1_3, qpow(qdiv(gam * s, s + ONE) - ONE, 2), "B3 witness matches exact formula")

        # Check gam_- < 2 < gam_+ < gam_stab
        v.check(gam_minus < TWO and TWO < gam_plus and gam_plus < gam_stab, "Strict ordering gam_- < 2 < gam_+ < gam_stab")

    # Explicit refutation of Huang & Qi (2024, Theorem 3.2) at kappa = 2, gamma = 1
    # Rational 1D two-piece quadratic with mu=1, L=2, kink t1=3/5, x0=1
    mu_hq, L_hq = ONE, TWO
    t_hq = q(3, 5)
    g_hq = mu_hq * t_hq + L_hq * (ONE - t_hq)
    f_hq = qdiv(mu_hq * t_hq * t_hq, TWO) + mu_hq * t_hq * (ONE - t_hq) + qdiv(L_hq * qpow(ONE - t_hq, 2), TWO)
    sl_hq = thg_all_pairs_1d([(ZERO, ZERO, ZERO), (ONE, g_hq, f_hq)], mu_hq, L_hq)
    v.check(min(sl_hq.values()) >= ZERO, "Huang-Qi refutation witness THG feasible")
    v.check_eq(g_hq, q(7, 5), "Huang-Qi witness g0 = 7/5")
    v.check_eq(f_hq, q(29, 50), "Huang-Qi witness f0 = 29/50")
    x1_hq = ONE - qdiv(f_hq, g_hq)
    v.check_eq(x1_hq, q(41, 70), "Huang-Qi witness x1 = 41/70")
    v.check_eq(x1_hq * x1_hq, q(1681, 4900), "Huang-Qi witness ||x1||^2/||x0||^2 = 1681/4900")
    v.check(x1_hq * x1_hq > q(1, 3), "Huang-Qi Theorem 3.2 refuted: 1681/4900 > 1/3 at kappa=2, gamma=1")

    # Verify Tribonacci constant bracket: s_T in (919/500, 920/500)
    def trib_poly(x):
        return qpow(x, 3) - x * x - x - ONE

    v.check(trib_poly(q(919, 500)) < ZERO and trib_poly(q(920, 500)) > ZERO, "Tribonacci constant bracket")
    # Verify gamma = 1 threshold s_1* in (149/100, 150/100)
    def s1_poly(x):
        return TWO * qpow(x, 4) - TWO * x * x - THREE * x - ONE

    v.check(s1_poly(q(149, 100)) < ZERO and s1_poly(q(150, 100)) > ZERO, "gamma=1 non-quadratic threshold s1* bracket")

    # (1B) Exact rank-1 3x3 LDL^T function-value certificate for alpha in [1/L, 1/mu]
    for kap in (TWO, THREE, FIVE, q(10, 1), q(14, 1)):
        mu = ONE
        L = kap
        eps2 = qpow(qdiv(kap - ONE, kap + ONE), 2)
        gam_f_star = qdiv(EIGHT * kap, qpow(kap + ONE, 2))
        for gam in (gam_f_star, ONE, q(3, 2), TWO):
            rho_quad = ONE - gam + qdiv(qpow(kap + ONE, 2) * gam * gam, SIXTEEN * kap)
            for frac in (ZERO, q(1, 4), q(1, 2), q(3, 4), ONE):
                alp = qdiv(ONE, L) + frac * (qdiv(ONE, mu) - qdiv(ONE, L))
                M3 = build_func_gram_3x3(mu, L, gam, alp)
                ok, _, D3, res_ok = ldlt_certificate(M3, strict=False)
                v.check(ok and res_ok, "Theorem 1B 3x3 rank-1 LDL^T PSD")
                # Verify exact closed-form rank-1 factorization M3 == (1/(2*(L-mu))) * w * w^T
                w = [-mu * L * alp, alp * (L + mu) - ONE, ONE]
                denom = TWO * (L - mu)
                for r in range(3):
                    for c in range(3):
                        v.check_eq(M3[r][c], qdiv(w[r] * w[c], denom), "Exact rank-1 entry match for M3")
                # Check tau_f^R1 <= rho_quad identically via exact square
                tau_r1 = ONE - gam + qdiv(gam * (L + mu) * alp, TWO) - mu * L * alp * alp
                sq_gap = mu * L * qpow(alp - qdiv(gam * (L + mu), FOUR * mu * L), 2)
                v.check_eq(rho_quad - tau_r1, sq_gap, "Exact square completion rho_quad - tau_r1 >= 0")

        # Verify exact 2D quadratic attainment at x0 = (1/mu, 1/L)
        x0_q = (qdiv(ONE, mu), qdiv(ONE, L))
        g0_q = (ONE, ONE)
        f0_q = qdiv(qdiv(ONE, mu) + qdiv(ONE, L), TWO)
        for gam in (gam_f_star, ONE, TWO, THREE):
            alp_q = qdiv(gam * f0_q, norm2_sq(g0_q))
            x1_q = (x0_q[0] - alp_q * g0_q[0], x0_q[1] - alp_q * g0_q[1])
            f1_q = qdiv(mu * x1_q[0] * x1_q[0] + L * x1_q[1] * x1_q[1], TWO)
            rho_quad = ONE - gam + qdiv(qpow(kap + ONE, 2) * gam * gam, SIXTEEN * kap)
            v.check_eq(qdiv(f1_q, f0_q), rho_quad, "2D quadratic attains rho_quad exactly")

        # Verify unique global optimum at gam_f_star = 8*kap/(kap+1)^2 achieving eps^2
        rho_at_star = ONE - gam_f_star + qdiv(qpow(kap + ONE, 2) * gam_f_star * gam_f_star, SIXTEEN * kap)
        v.check_eq(rho_at_star, eps2, "rho_f(kappa, gamma_f*) == eps^2")
        v.check_eq(ONE - qdiv(gam_f_star, TWO), eps2, "Smoothness branch 1 - gamma_f*/2 == eps^2")

    # Verify non-quadratic excess outside [gamma_f*, 2] via exact-rational 1D THG witnesses
    # (a) kappa = 2, gamma = 1: 31/100 > 9/32
    pts_nq1 = [(ZERO, ZERO, ZERO), (q(39, 50), ONE, q(17, 50)), (q(11, 25), q(23, 50), q(527, 5000))]
    sl_nq1 = thg_all_pairs_1d(pts_nq1, ONE, TWO)
    v.check(min(sl_nq1.values()) >= ZERO, "Non-quadratic kappa=2, gamma=1 THG feasible")
    v.check_eq(pts_nq1[1][0] - qdiv(pts_nq1[1][2], ONE), pts_nq1[2][0], "Polyak update exact for nq1")
    v.check_eq(qdiv(pts_nq1[2][2], pts_nq1[1][2]), q(31, 100), "f1/f0 = 31/100")
    v.check(q(31, 100) > q(9, 32), "31/100 > 9/32 proves non-quadratic excess below gamma_f*")

    # (b) kappa = 2, gamma = 3: 841/1150 > 17/32
    pts_nq3 = [(ZERO, ZERO, ZERO), (q(4, 5), ONE, q(23, 50)), (q(-29, 50), q(-29, 25), q(841, 2500))]
    sl_nq3 = thg_all_pairs_1d(pts_nq3, ONE, TWO)
    v.check(min(sl_nq3.values()) >= ZERO, "Non-quadratic kappa=2, gamma=3 THG feasible")
    v.check_eq(pts_nq3[1][0] - THREE * qdiv(pts_nq3[1][2], ONE), pts_nq3[2][0], "Polyak update exact for nq3")
    v.check_eq(qdiv(pts_nq3[2][2], pts_nq3[1][2]), q(841, 1150), "f1/f0 = 841/1150")
    v.check(q(841, 1150) > q(17, 32), "841/1150 > 17/32 proves non-quadratic excess above gamma=2")


def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_inexact_fstar_and_clipped")

    # (2A) Under-estimation 4-regime bifurcation on f(x) = (a/2) x^2, f_hat = -Delta
    def T_under(x, a, gam, delta):
        return (ONE - qdiv(gam, TWO)) * x - qdiv(gam * delta, a * x)

    def T_under_deriv(x, a, gam, delta):
        return (ONE - qdiv(gam, TWO)) + qdiv(gam * delta, a * x * x)

    # Exact rational symmetric period-2 cycles {+x_g, -x_g} where 2*gam*Delta/(a*(4-gam)) is a square
    cases_2a = [
        (ONE, ONE, q(3, 2), ONE),         # x^2 = 2*1*(3/2)/(1*3) = 1 -> x_g = 1
        (ONE, TWO, TWO, q(2, 1)),         # x^2 = 4*2/(1*2) = 4 -> x_g = 2
        (ONE, THREE, q(3, 2), THREE),     # x^2 = 6*(3/2)/(1*1) = 9 -> x_g = 3
        (TWO, q(7, 2), q(1, 7), ONE),     # x^2 = 2*(7/2)*(1/7)/(2*(1/2)) = 1 -> x_g = 1
    ]
    for a, gam, delta, xg in cases_2a:
        v.check_eq(xg * xg, qdiv(TWO * gam * delta, a * (FOUR - gam)), "Exact x_gamma^2 formula")
        v.check_eq(T_under(xg, a, gam, delta), -xg, "T_under(x_g) = -x_g exact")
        v.check_eq(T_under(-xg, a, gam, delta), xg, "T_under(-x_g) = +x_g exact")
        alp_xg = qdiv(gam * (qdiv(a * xg * xg, TWO) + delta), a * a * xg * xg)
        v.check_eq(alp_xg, qdiv(TWO, a), "Effective stepsize at 2-cycle is 2/a independent of gamma, Delta")
        deriv = T_under_deriv(xg, a, gam, delta)
        v.check_eq(deriv, THREE - gam, "Exact derivative T'(x_g) = 3 - gamma")
        v.check_eq(deriv * deriv, qpow(THREE - gam, 2), "Exact Floquet multiplier (3 - gamma)^2")

    # Involution at gamma = 2 for arbitrary rational x0 != 0
    for x0 in (q(1, 5), q(3, 7), FIVE, q(-11, 3)):
        x1 = T_under(x0, THREE, TWO, FIVE)
        x2 = T_under(x1, THREE, TWO, FIVE)
        v.check_eq(x2, x0, "gamma=2 exact involution T(T(x0)) = x0")
        f0 = qdiv(THREE * x0 * x0, TWO)
        f1 = qdiv(THREE * x1 * x1, TWO)
        v.check_eq(f0 * f1, FIVE * FIVE, "gamma=2 involution geometric mean f(x0)*f(x1) = Delta^2")

    # Global divergence for gamma = 4 (sublinear x_{k+1}^2 > x_k^2 + 8*Delta/a) and gamma = 5 (geometric)
    x_cur = q(1, 2)
    for _ in range(6):
        x_nxt = T_under(x_cur, TWO, FOUR, THREE)
        v.check(x_nxt * x_nxt > x_cur * x_cur + qdiv(EIGHT * THREE, TWO), "gamma=4 strict quadratic step growth")
        x_cur = x_nxt
    x_cur = q(1, 3)
    for _ in range(6):
        x_nxt = T_under(x_cur, TWO, FIVE, THREE)
        v.check(qabs(x_nxt) > qdiv(THREE, TWO) * qabs(x_cur), "gamma=5 strict geometric blowup")
        x_cur = x_nxt

    # (2B) Over-estimation f_hat = f* + Delta (Delta > 0)
    def T_over(x, a, gam, delta):
        return (ONE - qdiv(gam, TWO)) * x + qdiv(gam * delta, a * x)

    # Safeguarded: gamma in (0, 1] approaches boundary x_b monotonically without penetrating
    a_ob, d_ob = TWO, ONE  # x_b = sqrt(2*1/2) = 1
    xb = ONE
    for gam in (q(1, 2), ONE):
        x = FIVE
        for _ in range(6):
            xn = T_over(x, a_ob, gam, d_ob)
            v.check(xb < xn and xn < x, "gamma <= 1 strict monotone approach without interior penetration")
            x = xn
    # Safeguarded gamma = 2: 1-step jump from f(x0) = M*Delta lands at Delta/M < Delta
    for M_int in (2, 4, 9, 25):
        x0 = q(M_int, 1)  # f(x0) = M_int^2 * 1 (M = M_int^2)
        M_val = x0 * x0
        x1 = T_over(x0, a_ob, TWO, d_ob)
        f1 = qdiv(a_ob * x1 * x1, TWO)
        v.check_eq(f1, qdiv(d_ob, M_val), "gamma=2 over-estimation 1-step interior penetration f(x1) = Delta/M")
        v.check(f1 < d_ob, "Strictly inside stall interior f(x1) < Delta")
    # Safeguarded gamma = 3/2 exact boundary-preimage stall: a=2, Delta=1, x_b=1, x_0 = (gam/(2-gam))*x_b = 3 -> x_1 = 1 = x_b
    x1_stall = T_over(THREE, a_ob, q(3, 2), d_ob)
    v.check_eq(x1_stall, xb, "Safeguarded gamma=3/2 hits exact boundary x_b=1 from x_0=3 and stalls")
    # Clipped Polyak alpha_max > 2/L isolated preimage of 0: L=2, Delta=1, gam=1, alpha_max=3/2, x_0=1 -> alpha_0=1/2, x_1=0
    f0_clip = qdiv(TWO * ONE * ONE, TWO)
    g0_clip = TWO * ONE
    alp_clip = min(q(3, 2), qdiv(f0_clip + ONE, g0_clip * g0_clip))
    v.check_eq(alp_clip, q(1, 2), "Clipped Polyak isolated preimage takes unclipped step alpha_0=1/2")
    v.check_eq(ONE - alp_clip * g0_clip, ZERO, "Clipped Polyak isolated preimage hits x_1=0 in 1 step")
    # Unsafeguarded positive involution at gamma = 2
    for x0 in (q(1, 3), TWO, q(7, 2)):
        v.check_eq(T_over(T_over(x0, a_ob, TWO, d_ob), a_ob, TWO, d_ob), x0, "Over-estimation gamma=2 positive involution")

    # (2C) Exact Clipped-Polyak rank-1 LDL^T cocoercivity identities (9a) & (9b)
    for mu, L in ((ONE, TWO), (ONE, FIVE), (TWO, q(11, 1))):
        mid_a = qdiv(TWO, L + mu)
        for alp in (qdiv(ONE, TWO * L), qdiv(ONE, L), mid_a, qdiv(THREE, TWO * L), qdiv(19, 10) * qdiv(ONE, L)):
            if alp <= mid_a:
                rho_c = qpow(ONE - alp * mu, 2)
                lam_c = qdiv(TWO * alp * (ONE - alp * mu), L - mu)
                w_coef = qdiv(alp * (TWO - alp * (L + mu)), L - mu)
                # Verify (rho_c*||u||^2 - ||u - alp*g||^2) - lam_c*C == w_coef * ||g - mu*u||^2
                m11 = (rho_c - ONE) + lam_c * mu * L
                m12 = alp - qdiv(lam_c * (L + mu), TWO)
                m22 = -(alp * alp) + lam_c
                v.check_eq(m11, w_coef * mu * mu, "Identity (9a) M11 exact")
                v.check_eq(m12, -w_coef * mu, "Identity (9a) M12 exact")
                v.check_eq(m22, w_coef, "Identity (9a) M22 exact")
                ok, _, _, res_ok = ldlt_certificate([[m11, m12], [m12, m22]], strict=False)
                v.check(ok and res_ok, "Identity (9a) rank-1 LDL^T PSD")
            else:
                rho_c = qpow(alp * L - ONE, 2)
                lam_c = qdiv(TWO * alp * (alp * L - ONE), L - mu)
                w_coef = qdiv(alp * (alp * (L + mu) - TWO), L - mu)
                m11 = (rho_c - ONE) + lam_c * mu * L
                m12 = alp - qdiv(lam_c * (L + mu), TWO)
                m22 = -(alp * alp) + lam_c
                v.check_eq(m11, w_coef * L * L, "Identity (9b) M11 exact")
                v.check_eq(m12, -w_coef * L, "Identity (9b) M12 exact")
                v.check_eq(m22, w_coef, "Identity (9b) M22 exact")
                ok, _, _, res_ok = ldlt_certificate([[m11, m12], [m12, m22]], strict=False)
                v.check(ok and res_ok, "Identity (9b) rank-1 LDL^T PSD")

    # Clipped-Polyak sharp breakdown at alpha_max = 2/L (exact period-2) and repulsion at alpha_max > 2/L
    L_cl, gam_cl, del_cl = FIVE, ONE, THREE
    amax_crit = qdiv(TWO, L_cl)
    x0_cl = q(1, 2)  # Check (4-1)*5*(1/4) = 15/4 <= 2*1*3 = 6 -> clip active!
    alp_uncl = qdiv(gam_cl * (qdiv(L_cl * x0_cl * x0_cl, TWO) + del_cl), L_cl * L_cl * x0_cl * x0_cl)
    v.check(alp_uncl > amax_crit, "Unclipped step exceeds 2/L inside trap ball")
    x1_cl = x0_cl - amax_crit * (L_cl * x0_cl)
    v.check_eq(x1_cl, -x0_cl, "alpha_max = 2/L traps x0 in exact period-2 orbit {+x0, -x0}")
    amax_bad = qdiv(21, 10 * L_cl)
    x1_bad = x0_cl - amax_bad * (L_cl * x0_cl)
    v.check(qabs(x1_bad) > qabs(x0_cl), "alpha_max > 2/L strictly repels origin")


def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_nonmonotonicity_and_lyapunov")

    # (3A) Exact objective monotonicity thresholds gamma_mono(kappa) = min(2, 16*kap/(kap+1)^2)
    # Classical Polyak (gamma = 1): monotone at kappa = 13, spikes at kappa = 14 (225/224 > 1)
    v.check(qdiv(SIXTEEN * q(13, 1), qpow(q(14, 1), 2)) > ONE, "gamma_mono(13) > 1")
    v.check(qdiv(SIXTEEN * q(14, 1), qpow(q(15, 1), 2)) < ONE, "gamma_mono(14) < 1")
    rho_1_14 = qdiv(qpow(q(15, 1), 2), SIXTEEN * q(14, 1))
    v.check_eq(rho_1_14, q(225, 224), "Exact classical Polyak spike at kappa=14 is 225/224")
    v.check(rho_1_14 > ONE, "Classical Polyak strictly non-monotone at kappa=14")

    # Distance-optimal Polyak (gamma = 2): monotone at kappa = 5 (4/5), spikes at kappa = 6 (25/24 > 1)
    v.check_eq(qdiv(qpow(FIVE - ONE, 2), FOUR * FIVE), q(4, 5), "gamma=2 objective ratio at kappa=5 is 4/5 < 1")
    v.check_eq(qdiv(qpow(SIX - ONE, 2), FOUR * SIX), q(25, 24), "gamma=2 objective spike at kappa=6 is 25/24 > 1")
    v.check(q(25, 24) > ONE, "gamma=2 strictly non-monotone at kappa=6")

    # (3B) Exact quadratic gradient-norm monotonicity threshold gamma_g^{quad}(kappa) = 4*kap/(kap - sqrt(kap) + 1)^2
    for s in (q(3, 2), TWO, q(5, 2), THREE, FOUR):
        kap = s * s
        gam_g = qdiv(FOUR * kap, qpow(kap - s + ONE, 2))
        # Exact tangent point q* = 1/(s+1), p* = s/(s+1) gives ||g1||^2 == 1 identically!
        q_star = qdiv(ONE, s + ONE)
        p_star = qdiv(s, s + ONE)
        alp_star = qdiv(gam_g, TWO) * (p_star + qdiv(q_star, kap))
        g1_sq = p_star * qpow(ONE - alp_star, 2) + q_star * qpow(ONE - alp_star * kap, 2)
        v.check_eq(g1_sq, ONE, "Exact gradient-norm tangent ||g1||^2 == 1 at q* = 1/(sqrt(kap)+1)")
        # Slightly below gam_g -> ||g1||^2 < 1 at q*; slightly above -> ||g1||^2 > 1 at q*
        for sign, gam_pert in ((-1, gam_g * q(99, 100)), (1, gam_g * q(101, 100))):
            alp_p = qdiv(gam_pert, TWO) * (p_star + qdiv(q_star, kap))
            g1_p = p_star * qpow(ONE - alp_p, 2) + q_star * qpow(ONE - alp_p * kap, 2)
            v.check(g1_p < ONE if sign < 0 else g1_p > ONE, "Sharp gradient-norm monotonicity crossing")

    # Golden-ratio fourth-power cutoff at gamma = 1: phi^4 = (7 + 3*sqrt(5))/2 in (685/100, 686/100)
    def phi4_poly(x):
        return x * x - q(7, 1) * x + ONE

    v.check(phi4_poly(q(685, 100)) < ZERO and phi4_poly(q(686, 100)) > ZERO, "phi^4 bracket (6.85, 6.86)")
    # Intermediate regime kappa = 7, gamma = 1: gradient norm spikes (817/784 > 1) while objective contracts (4/7 < 1)
    p7 = q(3, 4)
    alp7 = qdiv(p7 + qdiv(ONE - p7, q(7, 1)), TWO)
    g1_7 = p7 * qpow(ONE - alp7, 2) + (ONE - p7) * qpow(ONE - alp7 * q(7, 1), 2)
    v.check_eq(g1_7, q(817, 784), "kappa=7, gamma=1 exact gradient-norm spike 817/784")
    v.check(g1_7 > ONE, "Gradient norm spikes strictly at kappa=7")
    v.check_eq(qdiv(qpow(q(7, 1) + ONE, 2), SIXTEEN * q(7, 1)), q(4, 7), "Objective strictly monotone (<= 4/7) at kappa=7")

    # Theta(gamma^2 * kappa^2) lower bound at p = 2/3 & exact cocoercivity C_{0,1} upper bound
    for kap in (q(10, 1), q(50, 1), q(100, 1)):
        for gam in (ONE, TWO):
            alp_23 = qdiv(gam * (TWO * kap + ONE), SIX * kap)
            g1_23 = qdiv(TWO, THREE) * qpow(ONE - alp_23, 2) + qdiv(ONE, THREE) * qpow(ONE - alp_23 * kap, 2)
            upper_cc = qmax(qpow(ONE - qdiv(gam, TWO * kap), 2), qpow(qdiv(gam * kap, TWO) - ONE, 2))
            v.check(g1_23 <= upper_cc, "p=2/3 lower bound <= C_{0,1} upper bound")
            if kap >= q(50, 1):
                v.check(g1_23 > qdiv(gam * gam * kap * kap, q(30, 1)), "Quadratic-in-kappa spike exceeds (gam^2/30)*kap^2")

    # Verify C_{0,1} cocoercivity circle identity as 2x2 LDL^T Gram matrix on [g0, g1]
    for mu, L, alp in ((ONE, FIVE, q(1, 3)), (ONE, TEN := q(10, 1), q(3, 10)), (TWO, q(9, 1), q(1, 5))):
        r_circ = qdiv((L - mu) * alp, TWO)
        c_circ = ONE - qdiv((L + mu) * alp, TWO)
        # C_{0,1} == r_circ^2 ||g0||^2 - ||g1 - c_circ g0||^2
        # Check entry-by-entry on [g0, g1]:
        # C_{0,1} = (L+mu)*alp*(||g0||^2 - <g1, g0>) - (||g0||^2 - 2<g1,g0> + ||g1||^2) - mu*L*alp^2*||g0||^2
        c00_lhs = (L + mu) * alp - ONE - mu * L * alp * alp
        c01_lhs = ONE - qdiv((L + mu) * alp, TWO)
        c11_lhs = -ONE
        c00_rhs = r_circ * r_circ - c_circ * c_circ
        c01_rhs = c_circ
        c11_rhs = -ONE
        v.check_eq(c00_lhs, c00_rhs, "Cocoercivity circle M00 exact")
        v.check_eq(c01_lhs, c01_rhs, "Cocoercivity circle M01 exact")
        v.check_eq(c11_lhs, c11_rhs, "Cocoercivity circle M11 exact")

    # (3C) Exact composite monotone Lyapunov energy E_lam(x) on F_{0,L} vs impossibility at gamma = 2
    # Verify exact cancellation of f0^2/||g0||^2 for gamma in (0, 2) at lam = L*gam/(2*(2-gam))
    for L in (ONE, THREE, q(7, 1)):
        for gam in (q(1, 2), ONE, q(3, 2), q(19, 10)):
            lam_suff = qdiv(L * gam, TWO * (TWO - gam))
            coeff_quad = qdiv(L * gam * gam, TWO) - lam_suff * gam * (TWO - gam)
            v.check_eq(coeff_quad, ZERO, "Exact f0^2/||g0||^2 cancellation in E_lam")
            coeff_f0 = -(gam + qdiv(lam_suff * gam, L))
            expected_f0 = -qdiv(gam * (FOUR - gam), TWO * (TWO - gam))
            v.check_eq(coeff_f0, expected_f0, "Exact strict descent rate of E_lam on F_{0,L}")
            v.check(coeff_f0 < ZERO, "Composite energy strictly decreases on F_{0,L}")

    # Verify impossibility at gamma = 2 on 1D C^{1,1} asymmetric Huber-quadratic in F_{0, L}(R)
    L_h = TWO
    for lam_test in (TEN, q(100, 1), q(1000, 1)):
        # Pick x0 large enough that E_lam(x1) - E_lam(x0) > 0: x0 = 2*lam_test + 5
        x0 = TWO * lam_test + FIVE
        f0 = x0 - qdiv(ONE, TWO * L_h)
        g0 = ONE
        x1 = x0 - TWO * f0  # = -x0 + 1/L_h < 0
        v.check(x1 < ZERO, "Huber-asymmetric x1 < 0 at gamma = 2")
        f1 = qdiv(L_h * x1 * x1, TWO)
        g1 = L_h * x1
        # Verify 3-point F_{0, L} THG slacks (mu = 0)
        sl_h = thg_all_pairs_1d([(ZERO, ZERO, ZERO), (x0, g0, f0), (x1, g1, f1)], ZERO, L_h)
        v.check(min(sl_h.values()) >= ZERO, "Asymmetric Huber-quadratic in F_{0,L} THG valid")
        dE = (f1 - f0) + lam_test * (x1 * x1 - x0 * x0)
        dE_closed = qdiv(L_h * x0 * x0, TWO) - (TWO + qdiv(TWO * lam_test, L_h)) * x0 + qdiv(ONE, L_h) + qdiv(lam_test, L_h * L_h)
        v.check_eq(dE, dE_closed, "Exact closed-form E_lam(x1) - E_lam(x0) at gamma=2")
        v.check(dE > ZERO, "No finite lambda makes E_lam monotone at gamma = 2 on F_{0,L}")


def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_two_sided_separations")

    # (4A) Exact polynomial positivity proving 1 - d_ELS(r) > 2/(kap + 1) for all kap > 1, r >= 0
    for kap in (q(6, 5), TWO, THREE, FIVE, q(10, 1), q(50, 1)):
        for r in (ZERO, q(1, 100), q(1, 10), ONE, FIVE):
            lhs = (kap + ONE) * (ONE + kap * kap * r) * (
                TWO * (ONE + kap * r) * (ONE + qpow(kap, 3) * r) - qpow(ONE + kap * kap * r, 2)
            ) - TWO * (ONE + r) * qpow(ONE + qpow(kap, 3) * r, 2)
            rhs = (kap - ONE) * (
                ONE + (TWO * qpow(kap, 3) - kap * kap + TWO) * r
                + qpow(kap, 3) * (kap + TWO) * r * r
                + qpow(kap, 6) * qpow(r, 3)
            )
            v.check_eq(lhs, rhs, "Exact polynomial identity for 1 - d_ELS > 2/(kap+1)")
            v.check(rhs > ZERO, "Strict positivity 1 - d_ELS > 2/(kap+1)")

        # Exact closed-form strict ELS inferiority in distance at r = 1/kap
        alp_e = qdiv(ONE + kap, ONE + kap * kap)
        d_e = qdiv(qpow(ONE - alp_e, 2) + qdiv(ONE, kap) * qpow(ONE - kap * alp_e, 2), ONE + qdiv(ONE, kap))
        eps2 = qpow(qdiv(kap - ONE, kap + ONE), 2)
        diff_expected = qdiv(kap * qpow(kap - ONE, 4), qpow(kap + ONE, 2) * qpow(kap * kap + ONE, 2))
        v.check_eq(d_e - eps2, diff_expected, "Exact d_ELS(1/kap) - eps^2 identity")
        v.check(d_e > eps2, "ELS strictly worse than gamma=2 Polyak in distance for every kap > 1")

    # Asymptotic factor-2 distance speedup family x0 = (n^3, 1) at kap = n^4
    prev_ratio = ZERO
    for n in (2, 3, 4, 5, 10, 20):
        qn = q(n, 1)
        kap = qpow(qn, 4)
        x0 = (qpow(qn, 3), ONE)
        g0 = (x0[0], kap * x0[1])
        alp_els = qdiv(norm2_sq(g0), g0[0] * g0[0] + kap * g0[1] * g0[1])
        x1_els = (x0[0] - alp_els * g0[0], x0[1] - alp_els * g0[1])
        gap_els = ONE - qdiv(norm2_sq(x1_els), norm2_sq(x0))
        gap_p2 = ONE - qpow(qdiv(kap - ONE, kap + ONE), 2)
        speedup = qdiv(gap_p2, gap_els)
        v.check(speedup > ONE and speedup < TWO, "Speedup ratio in (1, 2)")
        v.check(speedup > prev_ratio, "Speedup ratio strictly increases toward 2")
        prev_ratio = speedup
    v.check(prev_ratio > q(199, 100), "At n=20 (kap=160000), distance speedup exceeds 1.99 toward 2")

    # (4B) & (4C) Exact-rational single-instance 2D quadratic separation & reversal witnesses
    def eval_methods_2d(mu, L, x0):
        f0 = qdiv(mu * x0[0] * x0[0] + L * x0[1] * x0[1], TWO)
        g0 = (mu * x0[0], L * x0[1])
        g2 = norm2_sq(g0)
        d0 = norm2_sq(x0)
        alps = {
            "ELS": qdiv(g2, mu * g0[0] * g0[0] + L * g0[1] * g0[1]),
            "GD": qdiv(TWO, L + mu),
            "P1": qdiv(f0, g2),
            "P2": qdiv(TWO * f0, g2),
        }
        out = {}
        for k, a in alps.items():
            x1 = (x0[0] - a * g0[0], x0[1] - a * g0[1])
            f1 = qdiv(mu * x1[0] * x1[0] + L * x1[1] * x1[1], TWO)
            out[k] = (qdiv(norm2_sq(x1), d0), qdiv(f1, f0))
        return out

    # Witness 1: Q(1, 5), x0 = (3, 1)
    r5 = eval_methods_2d(ONE, FIVE, (THREE, ONE))
    v.check_eq(r5["ELS"][0], q(11412, 22445), "Q(1,5) x0=(3,1) ELS dist")
    v.check_eq(r5["P2"][0], q(36, 85), "Q(1,5) x0=(3,1) P2 dist")
    v.check(r5["P2"][0] < q(4, 9) and q(4, 9) < r5["ELS"][0], "P2 < GD* = eps^2 < ELS in distance")
    v.check(r5["ELS"][1] < r5["GD"][1] and r5["GD"][1] < r5["P2"][1], "ELS < GD* < P2 in objective")

    # Witness 2: Q(1, 10), x0 = (10, 1)
    r10a = eval_methods_2d(ONE, q(10, 1), (q(10, 1), ONE))
    v.check_eq(r10a["P2"][0], q(81, 202), "Q(1,10) x0=(10,1) P2 dist")
    v.check_eq(r10a["P1"][0], q(445, 808), "Q(1,10) x0=(10,1) P1 dist")
    v.check_eq(r10a["ELS"][0], q(81, 121), "Q(1,10) x0=(10,1) ELS dist")
    v.check_eq(r10a["P1"][1], q(121, 160), "Q(1,10) x0=(10,1) P1 f")
    v.check_eq(r10a["P2"][1], q(81, 40), "Q(1,10) x0=(10,1) P2 f spike")
    v.check(r10a["P2"][0] < r10a["P1"][0] and r10a["P1"][0] < r10a["ELS"][0], "Distance order P2 < P1 < ELS=GD*")
    v.check(r10a["ELS"][1] < r10a["P1"][1] and r10a["P1"][1] < ONE and ONE < r10a["P2"][1], "Objective order ELS=GD* < P1 < 1 < P2")

    # Witness 3: Q(1, 10), x0 = (5, 1) — complete 4-way reversal!
    r10b = eval_methods_2d(ONE, q(10, 1), (FIVE, ONE))
    v.check_eq(r10b["P2"][0], q(81, 130), "Q(1,10) x0=(5,1) P2 dist")
    v.check_eq(r10b["GD"][0], q(81, 121), "Q(1,10) x0=(5,1) GD* dist")
    v.check_eq(r10b["P1"][0], q(373, 520), "Q(1,10) x0=(5,1) P1 dist")
    v.check_eq(r10b["ELS"][0], q(32481, 43706), "Q(1,10) x0=(5,1) ELS dist")
    v.check_eq(r10b["ELS"][1], q(162, 287), "Q(1,10) x0=(5,1) ELS f")
    v.check_eq(r10b["P1"][1], q(287, 500), "Q(1,10) x0=(5,1) P1 f")
    v.check_eq(r10b["GD"][1], q(81, 121), "Q(1,10) x0=(5,1) GD* f")
    v.check_eq(r10b["P2"][1], q(162, 125), "Q(1,10) x0=(5,1) P2 f")
    v.check(
        r10b["P2"][0] < r10b["GD"][0] and r10b["GD"][0] < r10b["P1"][0] and r10b["P1"][0] < r10b["ELS"][0],
        "4-way distance ordering: P2 < GD* < P1 < ELS",
    )
    v.check(
        r10b["ELS"][1] < r10b["P1"][1] and r10b["P1"][1] < r10b["GD"][1] and r10b["GD"][1] < r10b["P2"][1],
        "4-way reversed objective ordering: ELS < P1 < GD* < P2",
    )

    # 1D quadratic exact 1-step termination of P2 & ELS vs GD* = eps^2 and P1 = 1/4
    for kap in (TWO, FIVE, q(10, 1)):
        mu, L = ONE, kap
        a_gd = qdiv(TWO, L + mu)
        x1_gd = ONE - a_gd * L
        v.check_eq(x1_gd * x1_gd, qpow(qdiv(kap - ONE, kap + ONE), 2), "GD* 1D quadratic ratio = eps^2 > 0")
        x1_p2 = ONE - TWO * qdiv(qdiv(L, TWO), L * L) * L
        v.check_eq(x1_p2, ZERO, "P2 1-step exact termination on 1D quadratic")


def verify_section_5_theorem5(v):
    v.begin("sec5_theorem5_finitesum_sps")

    # (5B) Verify unclipped non-interpolating 1-step contraction + neighborhood bound on heterogeneous 2-component quadratics
    for mu, L in ((ONE, TWO), (ONE, FIVE), (TWO, q(10, 1))):
        kap = qdiv(L, mu)
        c1, c2 = L, -mu
        sig2 = qdiv(mu * L * (L + mu), FOUR)
        for gam in (q(1, 2), ONE, q(3, 2), TWO):
            for xk in (ZERO, ONE, q(-3, 2), q(7, 1)):
                x1 = (ONE - qdiv(gam, TWO)) * xk + qdiv(gam, TWO) * c1
                x2 = (ONE - qdiv(gam, TWO)) * xk + qdiv(gam, TWO) * c2
                exp_d = qdiv(x1 * x1 + x2 * x2, TWO)
                rhs_5b = (ONE - qdiv(gam, TWO * kap)) * xk * xk + qdiv(gam, mu) * sig2
                v.check(exp_d <= rhs_5b, "Theorem 5B unclipped non-interpolating bound holds")

    # (5C) Exact uniform random stationary law & cyclic period-2 limit cycle on F = 1/2(f1 + f2)
    for mu, L in ((ONE, TWO), (ONE, FIVE), (ONE, q(10, 1)), (TWO, q(9, 1))):
        kap = qdiv(L, mu)
        c1, c2 = L, -mu
        sig2 = qdiv(mu * L * (L + mu), FOUR)
        bias_floor = qdiv(qpow(kap - ONE, 2), FOUR * kap)

        for gam in (q(1, 10), q(1, 2), ONE, TWO, THREE, q(7, 2)):
            # Uniform random stationary mean & second moment fixed-point equations
            m_inf = qdiv(L - mu, TWO)
            v_inf = qdiv(qpow(L - mu, 2) + gam * mu * L, FOUR - gam)
            m_next = (ONE - qdiv(gam, TWO)) * m_inf + qdiv(gam * (L - mu), FOUR)
            v_next = (
                qpow(ONE - qdiv(gam, TWO), 2) * v_inf
                + qdiv(gam * (TWO - gam) * (L - mu), FOUR) * m_inf
                + qdiv(gam * gam * (L * L + mu * mu), EIGHT)
            )
            v.check_eq(m_next, m_inf, "Stationary mean fixed-point exact")
            v.check_eq(v_next, v_inf, "Stationary second moment fixed-point exact")

            f_err_ratio = qdiv(qdiv(L + mu, FOUR) * v_inf, sig2)
            expected_rand = qdiv(qdiv(qpow(kap - ONE, 2), kap) + gam, FOUR - gam)
            v.check_eq(f_err_ratio, expected_rand, "Exact uniform random SPS suboptimality ratio")
            v.check(f_err_ratio > bias_floor, "Strictly exceeds irreducible curvature-bias floor for all gam > 0")

            # Cyclic period-2 limit cycle {xA, xB}
            xA = qdiv((TWO - gam) * L - TWO * mu, FOUR - gam)
            xB = qdiv(TWO * L - (TWO - gam) * mu, FOUR - gam)
            v.check_eq((ONE - qdiv(gam, TWO)) * xA + qdiv(gam, TWO) * c1, xB, "Cyclic T1(xA) = xB exact")
            v.check_eq((ONE - qdiv(gam, TWO)) * xB + qdiv(gam, TWO) * c2, xA, "Cyclic T2(xB) = xA exact")
            cyc_ratio = qdiv(qdiv(L + mu, FOUR) * qdiv(xA * xA + xB * xB, TWO), sig2)
            expected_cyc = qdiv(
                qdiv((gam * gam - FOUR * gam + EIGHT) * qpow(kap - ONE, 2), TWO * kap) + gam * gam,
                qpow(FOUR - gam, 2),
            )
            v.check_eq(cyc_ratio, expected_cyc, "Exact cyclic period-2 average suboptimality ratio")

        # Verify diminishing-step SGD exact stationary variance v_sgd = eta*mu^2*L^2 / (L + mu - (eta/2)*(L^2 + mu^2))
        # Also verify exact fixed point of affine second-moment recurrence!
        eta_small = qdiv(ONE, q(1000, 1) * L)
        v_sgd = qdiv(eta_small * mu * mu * L * L, L + mu - qdiv(eta_small * (L * L + mu * mu), TWO))
        v_sgd_next = qdiv(qpow(ONE - eta_small * mu, 2) + qpow(ONE - eta_small * L, 2), TWO) * v_sgd + eta_small * eta_small * mu * mu * L * L
        v.check_eq(v_sgd_next, v_sgd, "Exact SGD stationary second-moment recurrence fixed point")
        sgd_ratio = qdiv(qdiv(L + mu, FOUR) * v_sgd, sig2)
        v.check(sgd_ratio < qdiv(bias_floor, q(10, 1)), "Diminishing-step SGD beats SPS bias floor by > 10x")

    # Explicit non-tiny step regression for Theorem 5C SGD variance: mu=1, L=2, eta=3/4 -> v_sgd = 8/3
    eta_reg = q(3, 4)
    v_sgd_reg = qdiv(eta_reg * ONE * ONE * TWO * TWO, TWO + ONE - qdiv(eta_reg * (FOUR + ONE), TWO))
    v.check_eq(v_sgd_reg, q(8, 3), "Thm5C SGD exact variance at (mu=1, L=2, eta=3/4) equals 8/3")
    v_sgd_reg_next = qdiv(qpow(ONE - eta_reg * ONE, 2) + qpow(ONE - eta_reg * TWO, 2), TWO) * v_sgd_reg + eta_reg * eta_reg * FOUR
    v.check_eq(v_sgd_reg_next, v_sgd_reg, "Thm5C SGD affine recurrence matches 8/3 identically")

    # Regression for Theorem 1A classical root s_1* in (1.4929, 1.4930) of 2*s^4 - 2*s^2 - 3*s - 1 = 0
    s_lo = q(14929, 10000)
    s_hi = q(14930, 10000)
    p_lo = TWO * qpow(s_lo, 4) - TWO * qpow(s_lo, 2) - THREE * s_lo - ONE
    p_hi = TWO * qpow(s_hi, 4) - TWO * qpow(s_hi, 2) - THREE * s_hi - ONE
    v.check(p_lo < ZERO and p_hi > ZERO, "Classical gamma=1 Tribonacci-pocket cutoff s_1* bracketed in (1.4929, 1.4930)")


def is_valid_https_url(url_val):
    if type(url_val) is not str or len(url_val) == 0 or not url_val.isascii():
        return False
    hex_chars = "0123456789abcdefABCDEF"
    forbidden_chars = set('<>"{}|\\^`')
    n_u = len(url_val)
    for idx, ch in enumerate(url_val):
        code = ord(ch)
        if code < 32 or code == 127 or ch.isspace() or ch in forbidden_chars:
            return False
        if ch == "%":
            if idx + 2 >= n_u or url_val[idx + 1] not in hex_chars or url_val[idx + 2] not in hex_chars:
                return False
    try:
        parsed = urlsplit(url_val)
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    netloc = parsed.netloc
    if not netloc.isascii() or "@" in netloc or "[" in netloc or "]" in netloc:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if ":" in netloc and port is None:
        return False
    raw_host = netloc.split(":", 1)[0]
    if len(raw_host) < 3 or len(raw_host) > 253 or "." not in raw_host:
        return False
    if parsed.hostname != raw_host.lower():
        return False
    labels = raw_host.split(".")
    if len(labels) < 2:
        return False
    for lbl in labels:
        if len(lbl) == 0 or len(lbl) > 63:
            return False
        if lbl[0] == "-" or lbl[-1] == "-":
            return False
        for ch in lbl:
            if not (("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "-"):
                return False
    return True


def is_valid_iso_date(date_val):
    if type(date_val) is not str or len(date_val) != 10:
        return False
    if date_val[4] != "-" or date_val[7] != "-":
        return False
    y_s, m_s, d_s = date_val[0:4], date_val[5:7], date_val[8:10]
    for part in (y_s, m_s, d_s):
        for ch in part:
            if not ("0" <= ch <= "9"):
                return False
    y, m, d = int(y_s), int(m_s), int(d_s)
    if not (1900 <= y <= 2100 and 1 <= m <= 12):
        return False
    is_leap = (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    max_days = (0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m]
    return 1 <= d <= max_days


def contains_forbidden_key(obj, target_key):
    if isinstance(obj, dict):
        if target_key in obj:
            return True
        for val in obj.values():
            if contains_forbidden_key(val, target_key):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if contains_forbidden_key(item, target_key):
                return True
    return False


def validate_prior_art_schema(pa):
    """Strict schema validation for step0-prior-art-v2 prior-art.json."""
    if not isinstance(pa, dict):
        return False, "Root must be a JSON object"
    if contains_forbidden_key(pa, "quote"):
        return False, "Forbidden quote key found in prior-art.json"
    if pa.get("schema_version") != "step0-prior-art-v2":
        return False, "schema_version must be step0-prior-art-v2"
    if not is_valid_iso_date(pa.get("sweep_date")):
        return False, "sweep_date must be a valid ASCII Gregorian ISO date"
    if type(pa.get("problem_slug")) is not str or len(pa["problem_slug"].strip()) == 0:
        return False, "problem_slug must be non-empty string"
    if type(pa.get("problem_title")) is not str or len(pa["problem_title"].strip()) == 0:
        return False, "problem_title must be non-empty string"
    if type(pa.get("exact_match")) is not bool:
        return False, "exact_match must be strict bool"
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    if pa.get("verdict") not in valid_cls:
        return False, "verdict must be NOVEL/PARTIAL_OVERLAP/OVERLAPPED"
    if pa.get("angles_completed") != ["A", "B", "C", "D", "E"]:
        return False, "angles_completed must be exact list ['A','B','C','D','E']"

    anchors = pa.get("primary_anchors")
    if not isinstance(anchors, list) or len(anchors) < 10:
        return False, "primary_anchors must be a list of at least 10 records"
    seen_anc_ids = set()
    for anc in anchors:
        if not isinstance(anc, dict):
            return False, "primary_anchors entry must be dict"
        if any(val is None for val in anc.values()):
            return False, "primary_anchors entry contains null"
        aid = anc.get("id")
        if type(aid) is not str or len(aid.strip()) == 0 or aid in seen_anc_ids:
            return False, "primary_anchors entry missing or duplicate id"
        seen_anc_ids.add(aid)
        for req_s in ("authors", "title", "venue"):
            if type(anc.get(req_s)) is not str or len(anc[req_s].strip()) == 0:
                return False, "primary_anchors entry missing " + req_s
        yr = anc.get("year")
        if type(yr) is not int or not (1900 <= yr <= 2100):
            return False, "primary_anchors entry invalid int year"
        if "url" in anc and not is_valid_https_url(anc["url"]):
            return False, "primary_anchors entry invalid HTTPS url for " + aid

    expected_theorems = {
        "theorem_1_exact_overrelaxed_polyak_multimetric_pep_frontiers",
        "theorem_2_inexact_fstar_bifurcation_and_clipped_polyak_transition",
        "theorem_3_nonmonotonicity_ceilings_and_composite_lyapunov_restoration",
        "theorem_4_exact_two_sided_separations_polyak_els_gd",
        "theorem_5_exact_finitesum_sps_frontier_and_curvature_bias_floor",
    }
    ptn = pa.get("per_theorem_novelty")
    if not isinstance(ptn, dict) or set(ptn.keys()) != expected_theorems:
        return False, "per_theorem_novelty must match exact 5 theorem keys"
    for tkey, entry in ptn.items():
        if not isinstance(entry, dict):
            return False, "per_theorem_novelty entry must be dict: " + tkey
        if entry.get("classification") not in valid_cls:
            return False, "Invalid classification for " + tkey
        ov = entry.get("overlap_summary")
        nc = entry.get("novel_contribution")
        if type(ov) is not str or len(ov.strip()) <= 20:
            return False, "Missing/short overlap_summary for " + tkey
        if type(nc) is not str or len(nc.strip()) <= 20:
            return False, "Missing/short novel_contribution for " + tkey

    ev = pa.get("evidence")
    if not isinstance(ev, list) or len(ev) < 25:
        return False, "evidence must be a list of at least 25 records"
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids = set()
    seen_venues = set()
    for rec in ev:
        if not isinstance(rec, dict):
            return False, "evidence entry must be dict"
        eid = rec.get("id")
        if type(eid) is not str or len(eid.strip()) == 0:
            return False, "evidence entry missing id"
        if eid in seen_ids:
            return False, "Duplicate evidence id: " + eid
        seen_ids.add(eid)
        ven = rec.get("venue")
        if type(ven) is not str or ven not in valid_venues:
            return False, "Invalid evidence venue for " + eid
        seen_venues.add(ven)
        summ = rec.get("summary")
        if type(summ) is not str or len(summ.strip()) <= 10:
            return False, "Missing/short summary for " + eid
        notes = rec.get("notes")
        if type(notes) is not str or len(notes.strip()) <= 10:
            return False, "Missing/short notes for " + eid
        if not is_valid_https_url(rec.get("url")):
            return False, "Invalid ASCII RFC-1123 HTTPS URL for " + eid
    if seen_venues != valid_venues:
        return False, "evidence must cover all 5 venues A-E"

    gaps = pa.get("unresolved_gaps")
    if not isinstance(gaps, list) or len(gaps) == 0:
        return False, "unresolved_gaps must be a non-empty list"
    for g_item in gaps:
        if type(g_item) is not str or len(g_item.strip()) <= 10:
            return False, "unresolved_gaps entries must be non-empty strings"

    caveat = pa.get("recall_caveat")
    if type(caveat) is not str or len(caveat.strip()) <= 20:
        return False, "recall_caveat must be a non-empty string"

    return True, "ok"


def verify_section_6_hygiene_and_negatives(v):
    v.begin("sec6_ast_json_and_negative_controls")
    here = os.path.dirname(os.path.abspath(__file__))

    # 1. AST self-audit of verify.py
    self_path = os.path.abspath(__file__)
    with open(self_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=self_path)
    allowed_imports = {"ast", "json", "os", "sys"}
    allowed_from = {("fractions", "Fraction"), ("urllib.parse", "urlsplit")}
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

    # 2. Strict UTF-8 prior-art.json validation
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
    ok_schema, schema_reason = validate_prior_art_schema(pa)
    v.check(ok_schema, "prior-art.json passes full strict schema validation: " + schema_reason)
    v.check_eq(len(pa["per_theorem_novelty"]), 5, "5 per-theorem novelty entries present")
    v.check(len(pa["evidence"]) >= 25, "At least 25 primary evidence records present")
    for rec in pa["evidence"]:
        v.check(rec["venue"] in {"A", "B", "C", "D", "E"}, "Evidence venue valid: " + rec["id"])
        v.check("quote" not in rec, "No unverified quote fields in prior-art.json: " + rec["id"])

    # 3. Fail-closed negative controls
    # (a) LDL^T rejects indefinite, asymmetric, and singular-under-strict matrices
    ok_indef, _, _, _ = ldlt_certificate([[ONE, TWO], [TWO, ONE]], strict=False)
    ok_asym, _, _, _ = ldlt_certificate([[ONE, ONE], [ZERO, ONE]], strict=False)
    ok_sing_pd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=True)
    ok_sing_psd, _, _, _ = ldlt_certificate([[ONE, ONE], [ONE, ONE]], strict=False)
    v.check(not ok_indef, "Negative control: LDL^T rejects indefinite matrix")
    v.check(not ok_asym, "Negative control: LDL^T rejects asymmetric matrix")
    v.check((not ok_sing_pd) and ok_sing_psd, "Negative control: strict LDL^T rejects singular PSD")

    # (b) Perturbed Theorem 1A distance Gram matrix fails LDL^T when rho is tightened below B2
    M_dist_bad = build_dist_gram_2x2(ONE, FIVE, TWO, q(1, 3), q(4, 9) - q(1, 100), q(1, 18), q(1, 18))
    ok_db, _, _, _ = ldlt_certificate(M_dist_bad, strict=False)
    v.check(not ok_db, "Negative control: tightened Theorem 1A Gram matrix fails LDL^T")

    # (c) Perturbed Theorem 1B 3x3 Gram matrix fails LDL^T
    M3_bad = build_func_gram_3x3(ONE, FIVE, TWO, q(3, 5))
    M3_bad[2][2] = M3_bad[2][2] - q(1, 10)
    ok_m3b, _, _, _ = ldlt_certificate(M3_bad, strict=False)
    v.check(not ok_m3b, "Negative control: perturbed Theorem 1B 3x3 Gram matrix fails LDL^T")

    # (d) THG verifier rejects gradient violating L-smoothness
    bad_sl = thg_all_pairs_1d([(ZERO, ZERO, ZERO), (ONE, FIVE, ONE)], ONE, TWO)
    v.check(min(bad_sl.values()) < ZERO, "Negative control: THG rejects gradient exceeding L*|x|")

    # (e) Strict JSON parser rejects duplicate keys, floats, NaN, Infinity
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

    # (f) Schema validator negative controls
    pa_no_gaps = dict(pa)
    del pa_no_gaps["unresolved_gaps"]
    ok_ng, _ = validate_prior_art_schema(pa_no_gaps)
    v.check(not ok_ng, "Negative control: schema rejects missing unresolved_gaps")

    pa_bad_thm = dict(pa)
    bad_ptn = dict(pa["per_theorem_novelty"])
    bad_ptn["theorem_6_invented"] = {
        "classification": "NOVEL",
        "overlap_summary": "invented overlap summary text long enough",
        "novel_contribution": "invented novel contribution text long enough",
    }
    pa_bad_thm["per_theorem_novelty"] = bad_ptn
    ok_bt, _ = validate_prior_art_schema(pa_bad_thm)
    v.check(not ok_bt, "Negative control: schema rejects invented theorem key")

    pa_dup_ev = dict(pa)
    pa_dup_ev["evidence"] = list(pa["evidence"]) + [dict(pa["evidence"][0])]
    ok_de, _ = validate_prior_art_schema(pa_dup_ev)
    v.check(not ok_de, "Negative control: schema rejects duplicate evidence id")

    pa_bare_url = dict(pa)
    bad_rec = dict(pa["evidence"][0])
    bad_rec["url"] = "https://"
    pa_bare_url["evidence"] = [bad_rec] + list(pa["evidence"][1:])
    ok_bu, _ = validate_prior_art_schema(pa_bare_url)
    v.check(not ok_bu, "Negative control: schema rejects bare https:// URL")

    pa_userinfo_url = dict(pa)
    bad_rec2 = dict(pa["evidence"][0])
    bad_rec2["url"] = "https://a.b@/paper"
    pa_userinfo_url["evidence"] = [bad_rec2] + list(pa["evidence"][1:])
    ok_ui, _ = validate_prior_art_schema(pa_userinfo_url)
    v.check(not ok_ui, "Negative control: schema rejects userinfo empty-host URL https://a.b@/paper")

    pa_miss_ven = dict(pa)
    pa_miss_ven["evidence"] = [r for r in pa["evidence"] if r["venue"] != "D"]
    ok_mv, _ = validate_prior_art_schema(pa_miss_ven)
    v.check(not ok_mv, "Negative control: schema rejects missing venue D")

    def clone_pa():
        return json.loads(json.dumps(pa))

    for bad_date, dlbl in (
        ("2026-99-99", "out-of-range date 2026-99-99"),
        ("2026-02-31", "nonexistent calendar date 2026-02-31"),
        ("2026-\u00b91-01", "non-ASCII superscript digit in date"),
    ):
        m = clone_pa()
        m["sweep_date"] = bad_date
        ok_d, _ = validate_prior_art_schema(m)
        v.check(not ok_d, "Negative control: schema rejects " + dlbl)

    for bad_url, ulbl in (
        ("https://arxiv..org:bad/paper", "malformed host and port URL"),
        ("https://-bad.example/paper", "leading hyphen DNS label"),
        ("https://[v1.foo]/paper", "IPvFuture bracketed host"),
        ("https://\u212a.example/paper", "non-ASCII Kelvin-sign host"),
        ("https://example.com\\paper", "backslash in URL"),
        ("https://example.com\x00/paper", "embedded NUL in URL"),
        ("https://example.com/\u00e9", "non-ASCII path in URL"),
        ("https://example.com/%ZZ", "malformed percent-escape in URL"),
        ("https://[example.com]/", "bracketed domain ValueError guard"),
        ("https://[::1", "unclosed bracket ValueError guard"),
        ("https://example.com/<x>", "unescaped angle brackets in URL"),
    ):
        m = clone_pa()
        m["evidence"][0]["url"] = bad_url
        ok_u, _ = validate_prior_art_schema(m)
        v.check(not ok_u, "Negative control: schema rejects " + ulbl)

    m_ea = clone_pa()
    m_ea["primary_anchors"] = []
    ok_ea, _ = validate_prior_art_schema(m_ea)
    v.check(not ok_ea, "Negative control: schema rejects empty primary_anchors")

    m_bv = clone_pa()
    m_bv["verdict"] = "KNOWN"
    ok_bv, _ = validate_prior_art_schema(m_bv)
    v.check(not ok_bv, "Negative control: schema rejects bogus verdict KNOWN")

    m_em = clone_pa()
    m_em["exact_match"] = "no"
    ok_em, _ = validate_prior_art_schema(m_em)
    v.check(not ok_em, "Negative control: schema rejects non-bool exact_match")

    m_aq = clone_pa()
    m_aq["primary_anchors"][0]["quote"] = "verbatim"
    ok_aq, _ = validate_prior_art_schema(m_aq)
    v.check(not ok_aq, "Negative control: schema rejects quote inside primary_anchor")

    m_tq = clone_pa()
    m_tq["quote"] = "verbatim"
    ok_tq, _ = validate_prior_art_schema(m_tq)
    v.check(not ok_tq, "Negative control: schema rejects top-level quote")


EXPECTED_COUNTS = {
    "sec1_theorem1_multimetric_pep": 2203,
    "sec2_theorem2_inexact_fstar_and_clipped": 133,
    "sec3_theorem3_nonmonotonicity_and_lyapunov": 93,
    "sec4_theorem4_two_sided_separations": 112,
    "sec5_theorem5_finitesum_sps": 227,
    "sec6_ast_json_and_negative_controls": 105,
}


def main():
    v = Verifier()
    verify_section_1_theorem1(v)
    verify_section_2_theorem2(v)
    verify_section_3_theorem3(v)
    verify_section_4_theorem4(v)
    verify_section_5_theorem5(v)
    verify_section_6_hygiene_and_negatives(v)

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
