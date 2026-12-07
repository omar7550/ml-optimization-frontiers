#!/usr/bin/env python3
"""Zero-float exact rational verification suite for Exact Performance Estimation,
Strong-Wolfe and Fixed-Step Descent Phase Transitions, Lifted-Lyapunov
Contraction Laws, and Two-Sided Separations for Nonlinear Conjugate Gradient
Methods (FR, DY, PRP, PRP+, HS, HS+) on Smooth Strongly Convex Functions.

Pure Python 3 standard library only (`ast`, `json`, `os`, `sys`, `fractions.Fraction`, `urllib.parse.urlsplit`).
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


# Exact univariate polynomial helpers over Q (lists [c0, c1, ..., cd])
def poly_trim(p):
    res = [to_q(c) for c in p]
    while len(res) > 1 and res[-1] == ZERO:
        res.pop()
    return res


def poly_add(a, b):
    n = len(a) if len(a) >= len(b) else len(b)
    out = []
    for i in range(n):
        ai = a[i] if i < len(a) else ZERO
        bi = b[i] if i < len(b) else ZERO
        out.append(ai + bi)
    return poly_trim(out)


def poly_sub(a, b):
    return poly_add(a, [-c for c in b])


def poly_scale(a, k):
    fk = to_q(k)
    return poly_trim([c * fk for c in a])


def poly_mul(a, b):
    out = [ZERO for _ in range(len(a) + len(b) - 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return poly_trim(out)


def poly_eval(coeffs, x):
    xv = to_q(x)
    acc = ZERO
    for c in reversed(coeffs):
        acc = acc * xv + to_q(c)
    return acc


def thg_all_pairs(pts, mu, L):
    """Evaluate cleared-denominator THG interpolation slack T_{i,j} for all i != j.

    T_{i,j} = 2*(L - mu)*(f_i - f_j - <g_j, x_i - x_j>)
              - (||g_i - g_j||^2 + mu*L*||x_i - x_j||^2 - 2*mu*<g_i - g_j, x_i - x_j>) >= 0.
    """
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


def floyd_exact_f(pts_xg, mu, L):
    """Exact rational Floyd-Warshall shortest-path feasible function values."""
    m = to_q(mu)
    ll = to_q(L)
    n = len(pts_xg)
    denom = TWO * (ll - m)
    D = [[ZERO for _ in range(n)] for _ in range(n)]
    for i in range(n):
        xi, gi = pts_xg[i]
        for j in range(n):
            if i == j:
                continue
            xj, gj = pts_xg[j]
            dx = (xj[0] - xi[0], xj[1] - xi[1])
            dg = (gj[0] - gi[0], gj[1] - gi[1])
            qij = qdiv(norm2_sq(dg) + m * ll * norm2_sq(dx) - TWO * m * dot2(dg, dx), denom)
            D[i][j] = dot2(gj, dx) - qij
    for k in range(n):
        for i in range(n):
            for j in range(n):
                cand = D[i][k] + D[k][j]
                if cand < D[i][j]:
                    D[i][j] = cand
    for i in range(n):
        if D[i][i] < ZERO:
            return None
    if n == 4:
        f0 = D[0][3] - D[1][3]
        if f0 < -D[1][0]:
            f0 = -D[1][0]
        if f0 > D[0][1]:
            f0 = D[0][1]
        f2 = D[0][3] if D[0][3] <= f0 + D[1][3] else f0 + D[1][3]
        f1_lo = -D[2][0]
        if f0 - D[2][1] > f1_lo:
            f1_lo = f0 - D[2][1]
        if f2 - D[2][3] > f1_lo:
            f1_lo = f2 - D[2][3]
        f1_hi = D[0][2]
        if f0 + D[1][2] < f1_hi:
            f1_hi = f0 + D[1][2]
        if f2 + D[3][2] < f1_hi:
            f1_hi = f2 + D[3][2]
        if f1_lo > f1_hi:
            return None
        f1 = qdiv(f1_lo + f1_hi, TWO)
        return [ZERO, f0, f1, f2]
    return [D[0][i] for i in range(n)]


class Verifier:
    """Fail-closed exact rational check accumulator."""

    def __init__(self):
        self.counts = {}
        self.current = None

    def begin(self, name):
        if name in self.counts:
            raise VerificationError("Duplicate section: " + name)
        self.current = name
        self.counts[name] = 0

    def check(self, cond, msg):
        if not isinstance(cond, bool):
            raise VerificationError("Non-boolean check condition in " + str(self.current) + ": " + msg)
        if not cond:
            raise VerificationError("FAILED [" + str(self.current) + "]: " + msg)
        self.counts[self.current] = self.counts[self.current] + 1

    def check_eq(self, a, b, msg):
        if a != b:
            raise VerificationError(
                "FAILED [" + str(self.current) + "]: " + msg + " (got " + str(a) + " vs " + str(b) + ")"
            )
        self.counts[self.current] = self.counts[self.current] + 1


def add_sym_ip(M, w1, w2, coef):
    """Accumulate coef * (w1 w2^T + w2 w1^T) / 2 into symmetric matrix M."""
    n = len(M)
    half = q(1, 2)
    for a in range(n):
        for b in range(n):
            M[a][b] = M[a][b] + coef * half * (w1[a] * w2[b] + w1[b] * w2[a])


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Exact 2-Step Non-Quadratic Anti-Acceleration Frontier
# ---------------------------------------------------------------------------

def build_step0_sd_gram(mu, L):
    """Rank-1 3x3 LDL^T Gram matrix on [x0 - x*, g0, g+] for Theorem 1B Step 0."""
    m = to_q(mu)
    ll = to_q(L)
    t = qdiv(TWO, ll + m)
    eps = qdiv(ll - m, ll + m)
    l1 = eps
    l2 = ONE - eps
    l4 = eps - eps * eps
    c = qdiv(ONE, TWO * (ll - m))
    M = [[ZERO, ZERO, ZERO], [ZERO, ZERO, ZERO], [ZERO, ZERO, ZERO]]
    # l1 * THG(0, +): dx = [0, t, 0], dg = [0, 1, -1], gj = [0, 0, 1]
    add_sym_ip(M, [ZERO, ZERO, ONE], [ZERO, t, ZERO], l1)
    add_sym_ip(M, [ZERO, ONE, -ONE], [ZERO, ONE, -ONE], l1 * c)
    add_sym_ip(M, [ZERO, t, ZERO], [ZERO, t, ZERO], l1 * c * m * ll)
    add_sym_ip(M, [ZERO, ONE, -ONE], [ZERO, t, ZERO], -TWO * l1 * c * m)
    # l2 * THG(*, +): dx = [-1, t, 0], dg = [0, 0, -1], gj = [0, 0, 1]
    add_sym_ip(M, [ZERO, ZERO, ONE], [-ONE, t, ZERO], l2)
    add_sym_ip(M, [ZERO, ZERO, -ONE], [ZERO, ZERO, -ONE], l2 * c)
    add_sym_ip(M, [-ONE, t, ZERO], [-ONE, t, ZERO], l2 * c * m * ll)
    add_sym_ip(M, [ZERO, ZERO, -ONE], [-ONE, t, ZERO], -TWO * l2 * c * m)
    # l4 * THG(*, 0): dx = [-1, 0, 0], dg = [0, -1, 0], gj = [0, 1, 0]
    add_sym_ip(M, [ZERO, ONE, ZERO], [-ONE, ZERO, ZERO], l4)
    add_sym_ip(M, [ZERO, -ONE, ZERO], [ZERO, -ONE, ZERO], l4 * c)
    add_sym_ip(M, [-ONE, ZERO, ZERO], [-ONE, ZERO, ZERO], l4 * c * m * ll)
    add_sym_ip(M, [ZERO, -ONE, ZERO], [-ONE, ZERO, ZERO], -TWO * l4 * c * m)
    return M


def build_step1_oblique_gram(mu, L):
    """Rank-2 4x4 LDL^T Gram matrix on [x1 - x*, g1, p, g+] for Theorem 1B Step 1."""
    m = to_q(mu)
    ll = to_q(L)
    t = qdiv(ll + m, ll * ll + m * m)
    r2 = qdiv(ll * ll - m * m, ll * ll + m * m)
    l1 = r2
    l2 = ONE - r2
    l4 = r2 - r2 * r2
    le = qdiv(qpow(ll + m, 3), TWO * qpow(ll * ll + m * m, 2))
    eps = qdiv(ll - m, ll + m)
    c = qdiv(ONE, TWO * (ll - m))
    M = [[ZERO for _ in range(4)] for _ in range(4)]
    # l1 * THG(1, +): dx = [0, 0, t, 0], dg = [0, 1, 0, -1], gj = [0, 0, 0, 1]
    add_sym_ip(M, [ZERO, ZERO, ZERO, ONE], [ZERO, ZERO, t, ZERO], l1)
    add_sym_ip(M, [ZERO, ONE, ZERO, -ONE], [ZERO, ONE, ZERO, -ONE], l1 * c)
    add_sym_ip(M, [ZERO, ZERO, t, ZERO], [ZERO, ZERO, t, ZERO], l1 * c * m * ll)
    add_sym_ip(M, [ZERO, ONE, ZERO, -ONE], [ZERO, ZERO, t, ZERO], -TWO * l1 * c * m)
    # l2 * THG(*, +): dx = [-1, 0, t, 0], dg = [0, 0, 0, -1], gj = [0, 0, 0, 1]
    add_sym_ip(M, [ZERO, ZERO, ZERO, ONE], [-ONE, ZERO, t, ZERO], l2)
    add_sym_ip(M, [ZERO, ZERO, ZERO, -ONE], [ZERO, ZERO, ZERO, -ONE], l2 * c)
    add_sym_ip(M, [-ONE, ZERO, t, ZERO], [-ONE, ZERO, t, ZERO], l2 * c * m * ll)
    add_sym_ip(M, [ZERO, ZERO, ZERO, -ONE], [-ONE, ZERO, t, ZERO], -TWO * l2 * c * m)
    # l4 * THG(*, 1): dx = [-1, 0, 0, 0], dg = [0, -1, 0, 0], gj = [0, 1, 0, 0]
    add_sym_ip(M, [ZERO, ONE, ZERO, ZERO], [-ONE, ZERO, ZERO, ZERO], l4)
    add_sym_ip(M, [ZERO, -ONE, ZERO, ZERO], [ZERO, -ONE, ZERO, ZERO], l4 * c)
    add_sym_ip(M, [-ONE, ZERO, ZERO, ZERO], [-ONE, ZERO, ZERO, ZERO], l4 * c * m * ll)
    add_sym_ip(M, [ZERO, -ONE, ZERO, ZERO], [-ONE, ZERO, ZERO, ZERO], -TWO * l4 * c * m)
    # le * (||p - g1||^2 - eps^2 ||g1||^2)
    add_sym_ip(M, [ZERO, -ONE, ONE, ZERO], [ZERO, -ONE, ONE, ZERO], le)
    add_sym_ip(M, [ZERO, ONE, ZERO, ZERO], [ZERO, ONE, ZERO, ZERO], -le * eps * eps)
    return M


def verify_section_1_theorem1(v):
    v.begin("sec1_theorem1_2step_anti_acceleration")

    # 1A: Exact 1-step beta_0 & obliqueness Gram identity over kappa grid
    kap_grid = [q(11, 10), q(3, 2), TWO, THREE, FIVE, q(10, 1), q(50, 1)]
    for kap in kap_grid:
        mu, L = ONE, kap
        for a0 in [qdiv(ONE, L), qdiv(L + mu, TWO * mu * L), qdiv(ONE, mu)]:
            # Residual of ((kap-1)^2/(4*kap))*||g0||^2 - ||g1||^2 - C_{0,1} = mu*L*(a0 - (L+mu)/(2*mu*L))^2 * ||g0||^2 >= 0
            # On basis [g0, g1] with <g1, g0> = 0:
            rem_coef = qdiv(qpow(kap - ONE, 2), FOUR * kap) - ((L + mu) * a0 - ONE - mu * L * a0 * a0)
            sq_term = mu * L * qpow(a0 - qdiv(L + mu, TWO * mu * L), 2)
            v.check_eq(rem_coef, sq_term, "1A exact square-completion residual at kap=" + str(kap))
            M_1a = [[rem_coef, ZERO], [ZERO, ZERO]]
            ok_1a, _, D_1a, res_1a = ldlt_certificate(M_1a, strict=False)
            v.check(ok_1a and res_1a and D_1a[0] >= ZERO, "1A rank-1 LDL^T PSD at kap=" + str(kap))

    # 1B: Exact rank-1 3x3 (Step 0) and rank-2 4x4 (Step 1) LDL^T certificates
    for kap in kap_grid:
        mu, L = ONE, kap
        M0 = build_step0_sd_gram(mu, L)
        ok0, _, D0, res0 = ldlt_certificate(M0, strict=False)
        v.check(ok0 and res0, "1B Step-0 3x3 LDL^T PSD at kap=" + str(kap))
        v.check(D0[0] > ZERO and D0[1] == ZERO and D0[2] == ZERO, "1B Step-0 exact rank-1 at kap=" + str(kap))

        M1 = build_step1_oblique_gram(mu, L)
        ok1, _, D1, res1 = ldlt_certificate(M1, strict=False)
        v.check(ok1 and res1, "1B Step-1 4x4 LDL^T PSD at kap=" + str(kap))
        v.check(
            D1[0] > ZERO and D1[1] > ZERO and D1[2] == ZERO and D1[3] == ZERO,
            "1B Step-1 exact rank-2 at kap=" + str(kap),
        )

    # 1B-sym: Verify closed-form symbolic rank-1 (M0) and rank-2 (M1) factorizations across general (mu, L) pairs
    for mu, L in [(ONE, TWO), (TWO, FIVE), (THREE, q(7, 1)), (q(5, 3), q(11, 2))]:
        M0 = build_step0_sd_gram(mu, L)
        c0 = qdiv(ONE, TWO * (L - mu) * qpow(L + mu, 2))
        w0 = [TWO * mu * L, -(L + mu), -(L + mu)]
        M0_sym = [[c0 * w0[i] * w0[j] for j in range(3)] for i in range(3)]
        v.check_eq(M0, M0_sym, "1B-sym closed-form rank-1 M0 exact at (mu,L)=" + str((mu, L)))
        ok0_s, _, D0_s, res0_s = ldlt_certificate(M0, strict=False)
        v.check(ok0_s and res0_s and D0_s[0] > ZERO and D0_s[1] == ZERO and D0_s[2] == ZERO, "1B-sym M0 LDL^T rank-1")

        M1 = build_step1_oblique_gram(mu, L)
        lsq_msq = L * L + mu * mu
        c10 = qdiv(mu, TWO * L * (L - mu) * qpow(lsq_msq, 2))
        w10 = [TWO * mu * L * L, -(L * L - mu * mu), -mu * (L + mu), -lsq_msq]
        c11 = qdiv(ONE, TWO * L * qpow(lsq_msq, 2))
        w11 = [ZERO, qpow(L + mu, 2), -qpow(L + mu, 2), -lsq_msq]
        M1_sym = [[c10 * w10[i] * w10[j] + c11 * w11[i] * w11[j] for j in range(4)] for i in range(4)]
        v.check_eq(M1, M1_sym, "1B-sym closed-form rank-2 M1 exact at (mu,L)=" + str((mu, L)))
        ok1_s, _, D1_s, res1_s = ldlt_certificate(M1, strict=False)
        v.check(
            ok1_s and res1_s and D1_s[0] > ZERO and D1_s[1] > ZERO and D1_s[2] == ZERO and D1_s[3] == ZERO,
            "1B-sym M1 LDL^T rank-2",
        )

    # 1C: Exact integer-polynomial certification of all 12 THG inequalities on (0, 1/10]
    P0 = [ZERO]
    P1 = [ONE]
    Pe = [ZERO, ONE]
    Pe2 = [ZERO, ZERO, ONE]
    Pe3 = [ZERO, ZERO, ZERO, ONE]
    Pe4 = [ZERO, ZERO, ZERO, ZERO, ONE]

    L_p = [ONE, ONE]
    mu_p = [ONE, -ONE]
    s_p = [ONE, -TWO]
    u_p = [ONE, -SIX]
    s2_p = poly_mul(s_p, s_p)
    u2_p = poly_mul(u_p, u_p)
    w_p = poly_add(u_p, s2_p)
    w2_p = poly_mul(w_p, w_p)

    # Verify exact algorithmic polynomial identities for all 5 methods:
    # <g1, d0> = 0, x2 = x1 + d1, <g2, d1> = 0
    g1_y = poly_mul(s_p, Pe)
    beta0_p = poly_mul(g1_y, g1_y)
    d1_x = poly_scale(beta0_p, -ONE)
    d1_y = poly_scale(g1_y, -ONE)
    x1_x = poly_scale(poly_mul(u_p, Pe2), -ONE)
    x2_x = poly_add(x1_x, d1_x)
    v.check_eq(x2_x, poly_scale(poly_mul(w_p, Pe2), -ONE), "1C exact x2_x = -w*e^2 polynomial")
    g2_x = x2_x
    g2_y = poly_mul(poly_mul(w_p, s_p), Pe3)
    ip_g2_d1 = poly_add(poly_mul(g2_x, d1_x), poly_mul(g2_y, d1_y))
    v.check_eq(ip_g2_d1, P0, "1C exact orthogonality <g2, d1> == 0 identically")

    pts_p = [
        ((P0, P0), (P0, P0), P0),
        ((poly_sub(P1, poly_mul(u_p, Pe2)), g1_y), (P1, P0), poly_scale(poly_sub(P1, poly_mul(u_p, Pe2)), q(1, 2))),
        (
            (x1_x, g1_y),
            (P0, g1_y),
            poly_add(
                poly_scale(poly_mul(s2_p, Pe2), q(1, 2)),
                poly_scale(poly_mul(poly_sub(s2_p, u2_p), Pe3), q(1, 8)),
            ),
        ),
        ((x2_x, P0), (g2_x, g2_y), poly_scale(poly_mul(w2_p, Pe4), q(1, 2))),
    ]

    two_Lm = poly_scale(poly_sub(L_p, mu_p), TWO)
    muL_p = poly_mul(mu_p, L_p)
    two_mu = poly_scale(mu_p, TWO)
    eps_cap = q(1, 10)

    # Exact factored target for (0, 3) and (3, 0): 4 * w(e)^2 * (1 - e) * e^7
    factored_03 = poly_scale(poly_mul(poly_mul(w2_p, [ONE, -ONE]), [ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ONE]), FOUR)

    for i in range(4):
        xi, gi, fi = pts_p[i]
        for j in range(4):
            if i == j:
                continue
            xj, gj, fj = pts_p[j]
            dx0 = poly_sub(xi[0], xj[0])
            dx1 = poly_sub(xi[1], xj[1])
            dg0 = poly_sub(gi[0], gj[0])
            dg1 = poly_sub(gi[1], gj[1])
            ip_gx = poly_add(poly_mul(gj[0], dx0), poly_mul(gj[1], dx1))
            lhs = poly_mul(two_Lm, poly_sub(poly_sub(fi, fj), ip_gx))
            dg2 = poly_add(poly_mul(dg0, dg0), poly_mul(dg1, dg1))
            dx2 = poly_add(poly_mul(dx0, dx0), poly_mul(dx1, dx1))
            ip_dgdx = poly_add(poly_mul(dg0, dx0), poly_mul(dg1, dx1))
            rhs = poly_sub(poly_add(dg2, poly_mul(muL_p, dx2)), poly_mul(two_mu, ip_dgdx))
            diff = poly_sub(lhs, rhs)
            if (i, j) in ((0, 3), (3, 0)):
                v.check_eq(diff, factored_03, "1C exact perfect-square factorization for T_" + str((i, j)))
                # Check 1 - 5e + 2e^2 > 0 on [0, 1/10] via dominant term 1 - 5*(1/10) = 1/2 > 0
                v.check(ONE - FIVE * eps_cap > ZERO, "1C factor (1 - 5e + 2e^2) > 0 on (0, 1/10]")
            else:
                k = 0
                while k < len(diff) and diff[k] == ZERO:
                    k = k + 1
                red = diff[k:]
                v.check(red[0] > ZERO, "1C positive leading coeff for T_" + str((i, j)))
                neg_bound = ZERO
                for deg_m in range(1, len(red)):
                    if red[deg_m] < ZERO:
                        neg_bound = neg_bound + (-red[deg_m]) * qpow(eps_cap, deg_m)
                v.check(red[0] - neg_bound > ZERO, "1C dominant-term positivity on (0, 1/10] for T_" + str((i, j)))

    # Verify exact ratio > 1 on (0, 1/10] and approaches 4 as e -> 0+
    for e_val, min_ratio in [
        (q(1, 1000), q(396, 100)),
        (q(1, 100), q(361, 100)),
        (q(1, 20), q(228, 100)),
        (q(1, 10), q(108, 100)),
    ]:
        num_r = qpow(poly_eval(w_p, e_val), 2)
        den_r = ONE - poly_eval(u_p, e_val) * e_val * e_val
        rat = qdiv(num_r, den_r)
        v.check(rat > min_ratio, "1C ratio f2/(f0*e^4) > " + str(min_ratio) + " at e=" + str(e_val))
        upper_r = qdiv(FOUR, qpow(ONE + e_val * e_val, 2))
        v.check(rat <= upper_r, "1C ratio <= 4/(1+e^2)^2 upper bound at e=" + str(e_val))

    # 1D: Four explicit moderate-conditioning exact-rational THG witnesses in R^2 (kap = 3/2, 2, 3, 4)
    mod_witnesses = [
        (q(1, 5), q(1, 2), q(17, 20), q(17, 20), q(1, 4), q(9, 10), q(-7, 5), q(208, 100)),
        (q(1, 3), q(1, 4), q(21, 25), q(79, 100), q(3, 10), q(17, 20), q(-29, 25), q(158, 100)),
        (q(1, 2), q(2, 5), q(9, 10), q(3, 4), q(9, 20), q(4, 5), -ONE, q(116, 100)),
        (q(3, 5), q(31, 50), q(26, 25), q(7, 10), q(16, 25), q(41, 50), q(-49, 50), q(101, 100)),
    ]
    for e_val, u_v, v_v, s_v, da_v, a1_v, r_v, min_rat in mod_witnesses:
        L_v = ONE + e_val
        mu_v = ONE - e_val
        a0_v = ONE + da_v * e_val
        x0 = (ONE + u_v * e_val * e_val, v_v * e_val)
        g0 = (ONE, ZERO)
        x1 = (x0[0] - a0_v, x0[1])
        g1 = (ZERO, s_v * e_val)
        b0 = norm2_sq(g1)
        d1 = (-b0, -g1[1])
        x2 = (x1[0] + a1_v * d1[0], x1[1] + a1_v * d1[1])
        g2 = (r_v * e_val * e_val, -r_v * s_v * qpow(e_val, 3))
        v.check_eq(dot2(g1, (-g0[0], -g0[1])), ZERO, "1D exact line search step 0 at e=" + str(e_val))
        v.check_eq(dot2(g2, d1), ZERO, "1D exact line search step 1 at e=" + str(e_val))
        pts_xg = [((ZERO, ZERO), (ZERO, ZERO)), (x0, g0), (x1, g1), (x2, g2)]
        fs = floyd_exact_f(pts_xg, mu_v, L_v)
        v.check(fs is not None, "1D Floyd-Warshall exact feasible f exists at e=" + str(e_val))
        pts = [(pts_xg[idx][0], pts_xg[idx][1], fs[idx]) for idx in range(4)]
        slacks = thg_all_pairs(pts, mu_v, L_v)
        v.check_eq(len(slacks), 12, "1D all 12 ordered THG pairs checked")
        for pair_key, slk in slacks.items():
            v.check(slk >= ZERO, "1D THG " + str(pair_key) + " >= 0 at e=" + str(e_val))
        sd2 = qpow(e_val, 4)
        ncg2 = qdiv(fs[3], fs[1])
        v.check(qdiv(ncg2, sd2) > min_rat, "1D NCG2/SD^2 > " + str(min_rat) + " at e=" + str(e_val))


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 — Strong-Wolfe & Fixed-Step Descent Phase Transitions
# ---------------------------------------------------------------------------

def verify_section_2_theorem2(v):
    v.begin("sec2_theorem2_descent_phase_transitions")

    # 2A.1: DY uniform sufficient descent under strong Wolfe (exact algebraic check)
    for sig in [q(1, 10), q(1, 2), q(9, 10)]:
        for tau in [-sig, ZERO, sig]:
            # <g_{k+1}, d_{k+1}^DY> / ||g_{k+1}||^2 = -1/(1 - tau) in [-1/(1-sig), -1/(1+sig)]
            val = qdiv(-ONE, ONE - tau)
            v.check(val >= qdiv(-ONE, ONE - sig) and val <= qdiv(-ONE, ONE + sig), "2A.1 DY uniform descent bounds")

    # 2A.2: FR exact k-step strong-Wolfe frontier P_k(sig) = 1 - 2*sig + sig^{k+1} on 1D quadratic f(x) = (L/2) x^2
    # Test k = 2 (sigma_2* = (sqrt(5)-1)/2 in (618/1000, 619/1000)), k = 3 (543/1000 < sigma_3* < 544/1000), k = 4 (518/1000 < sigma_4* < 519/1000)
    fr_k_cases = [
        (2, q(618, 1000), q(619, 1000)),
        (3, q(543, 1000), q(544, 1000)),
        (4, q(518, 1000), q(519, 1000)),
    ]
    for k_step, sig_lo, sig_hi in fr_k_cases:
        for sig, expect_descent in [(sig_lo, True), (sig_hi, False)]:
            # Simulate exact 1D f(x) = 1/2 x^2 (L = mu = 1, kap = 1):
            # k-1 undershooting steps g_{j+1} = +sig * g_j, then 1 overshooting step g_k = -sig * g_{k-1}
            g = ONE
            d = -ONE
            c1_armijo = qdiv(ONE - sig, TWO)
            for j in range(k_step):
                tau = sig if j < k_step - 1 else -sig
                # g_next = g + alpha * d = tau * g  => alpha = (tau - 1) * g / d
                alpha = qdiv((tau - ONE) * g, d)
                v.check(alpha > ZERO, "2A.2 FR 1D step alpha > 0")
                gn = g + alpha * d
                v.check_eq(gn, tau * g, "2A.2 FR 1D gradient ratio exact")
                # Check Armijo: f(x) - f(xn) = 1/2*(g^2 - gn^2) >= c1 * alpha * (-g*d)
                f_drop = qdiv(g * g - gn * gn, TWO)
                arm_rhs = c1_armijo * alpha * (-g * d)
                v.check(f_drop >= arm_rhs, "2A.2 FR 1D Armijo satisfied")
                # Check strong Wolfe curvature: |gn * d| == sig * |g * d|
                v.check_eq(qabs(gn * d), sig * qabs(g * d), "2A.2 FR 1D strong Wolfe curvature exact")
                beta = qdiv(gn * gn, g * g)
                d = -gn + beta * d
                g = gn
            gd_ratio = qdiv(g * d, g * g)
            expected_neg_ck = -qdiv(ONE - TWO * sig + qpow(sig, k_step + 1), ONE - sig)
            v.check_eq(gd_ratio, expected_neg_ck, "2A.2 FR exact k-step descent formula k=" + str(k_step))
            v.check((gd_ratio < ZERO) == expect_descent, "2A.2 FR phase transition sign at k=" + str(k_step))

    # 2A.3: PRP and PRP+ step-1 strict ascent +sigma^3*||g0||^2 on 1D quadratic for every sigma in (0, 1)
    for sig in [q(1, 100), q(1, 10), q(1, 3), q(49, 100), q(9, 10)]:
        # f(x) = 1/2 x^2, x0 = 1, g0 = 1, d0 = -1, alpha0 = 1 + sig
        a0 = ONE + sig
        g0 = ONE
        g1 = ONE - a0
        y0 = g1 - g0
        b0_prp = g1 * y0
        v.check(b0_prp > ZERO, "2A.3 beta0^PRP > 0 so PRP+ == PRP at sig=" + str(sig))
        d1_prp = -g1 - b0_prp * g0
        v.check_eq(g1 * d1_prp, qpow(sig, 3), "2A.3 PRP/PRP+ exact strict ascent +sig^3")
        # HS and HS+ exact stall d1 = 0
        b0_hs = qdiv(g1 * y0, -g0 * y0)
        v.check(b0_hs == sig and b0_hs > ZERO, "2A.4 beta0^HS == sig > 0 so HS+ == HS")
        d1_hs = -g1 - b0_hs * g0
        v.check_eq(d1_hs, ZERO, "2A.4 HS/HS+ exact step-1 stall d1 == 0")

    # 2A.4: Exact 2D quadratic HS and HS+ step-2 strict ascent identity <g2, d2^HS> = 2*s0*(e^2*s1 - (1+e^2)*s0)
    for eps in [q(1, 10), q(1, 5), q(1, 3), q(1, 2), q(2, 3)]:
        L_q = ONE + eps
        mu_q = ONE - eps
        for sig in [q(1, 100), q(1, 10), q(1, 3), q(49, 100)]:
            # Overshooting (works for BOTH HS and HS+!) and undershooting (works for HS!)
            for sign_mode in (-ONE, ONE):
                s1 = sign_mode * sig
                s0 = qdiv(sign_mode * eps * eps * sig, TWO * (ONE + eps * eps))
                v.check(qabs(s0) < sig and qabs(s1) == sig, "2A.4 strong Wolfe curvature bounds")
                x0 = (qdiv(ONE, L_q), qdiv(ONE, mu_q))
                g0 = (ONE, ONE)
                a0 = ONE - s0
                x1 = (x0[0] - a0 * g0[0], x0[1] - a0 * g0[1])
                g1 = (L_q * x1[0], mu_q * x1[1])
                # Check Armijo on quadratic: f0 - f1 = 1/2*(1 + s0)*a0*||g0||^2
                f0 = qdiv(L_q * x0[0] * x0[0] + mu_q * x0[1] * x0[1], TWO)
                f1 = qdiv(L_q * x1[0] * x1[0] + mu_q * x1[1] * x1[1], TWO)
                c1_q = qdiv(ONE - sig, TWO)
                v.check(f0 - f1 >= c1_q * a0 * norm2_sq(g0), "2A.4 step-0 Armijo holds")
                y0 = (g1[0] - g0[0], g1[1] - g0[1])
                b0 = qdiv(dot2(g1, y0), dot2((-g0[0], -g0[1]), y0))
                d1 = (-g1[0] - b0 * g0[0], -g1[1] - b0 * g0[1])
                gd1 = dot2(g1, d1)
                v.check(gd1 < ZERO, "2A.4 step-1 HS is strict descent")
                dQd = L_q * d1[0] * d1[0] + mu_q * d1[1] * d1[1]
                a1 = qdiv((ONE - s1) * (-gd1), dQd)
                x2 = (x1[0] + a1 * d1[0], x1[1] + a1 * d1[1])
                g2 = (L_q * x2[0], mu_q * x2[1])
                f2 = qdiv(L_q * x2[0] * x2[0] + mu_q * x2[1] * x2[1], TWO)
                v.check(f1 - f2 >= c1_q * a1 * (-gd1), "2A.4 step-1 Armijo holds")
                y1 = (g2[0] - g1[0], g2[1] - g1[1])
                b1 = qdiv(dot2(g2, y1), dot2(d1, y1))
                d2 = (-g2[0] + b1 * d1[0], -g2[1] + b1 * d1[1])
                gd2 = dot2(g2, d2)
                closed_gd2 = TWO * s0 * (eps * eps * s1 - (ONE + eps * eps) * s0)
                v.check_eq(gd2, closed_gd2, "2A.4 exact identity <g2,d2^HS> == 2*s0*(e^2*s1-(1+e^2)*s0)")
                rel_ascent = qdiv(gd2, norm2_sq(g2))
                v.check_eq(rel_ascent, qdiv(eps * eps, FOUR + eps * eps), "2A.4 exact sigma-independent ratio e^2/(4+e^2)")
                if sign_mode == -ONE:
                    v.check(b0 > ZERO and b1 > ZERO, "2A.4 overshooting has beta0, beta1 > 0 so HS+ == HS")

    # 2B.1: Exact rank-1 LDL^T cocoercivity collapse of PRP+ and HS+ for h in (0, 1]
    for h_val in [q(1, 10), q(1, 2), q(3, 4), ONE]:
        # Residual: -<g1, g1 - g0> - (1/h)*(h*<g0 - g1, g0> - ||g0 - g1||^2) = ((1-h)/h) * ||g0 - g1||^2
        # Gram matrix on [g0, g1] of ((1-h)/h)*||g0 - g1||^2:
        coef = qdiv(ONE - h_val, h_val)
        M_col = [[coef, -coef], [-coef, coef]]
        ok_c, _, D_c, res_c = ldlt_certificate(M_col, strict=False)
        v.check(ok_c and res_c and D_c[0] == coef and D_c[1] == ZERO, "2B.1 rank-1 LDL^T collapse at h=" + str(h_val))

    # 2B.2: Exact 2-step fixed-step FR phase transition B_FR(kap, h) = h*(2 - h/kap)^2 - (3 - h/kap)
    # Check exact zero-residual two-multiplier polynomial identity on basis [g0, g1] across BOTH gamma1 >= 0 and gamma1 < 0!
    for kap in [q(3, 2), TWO, q(5, 2), q(8, 3), THREE, FIVE, q(10, 1)]:
        q_val = qdiv(ONE, kap)
        for h_val in [q(1, 10), q(1, 4), q(1, 2), q(3, 4), ONE, q(3, 2), q(19, 10)]:
            gamma1 = h_val * (FOUR - h_val - h_val * q_val) - ONE
            # Target linear+quadratic form in (1, a, ||g1||^2): (-2 + h) + (2h - 1)*a + h*||g1||^2
            # C01 = (h*(1+q) - 1 - h^2*q) + (2 - h*(1+q))*a - ||g1||^2
            # M01 = (1 - h*q) - a
            # L01 = a - (1 - h)
            c01_0 = h_val * (ONE + q_val) - ONE - h_val * h_val * q_val
            c01_a = TWO - h_val * (ONE + q_val)
            c01_g = -ONE
            if gamma1 >= ZERO:
                B_fr = h_val * qpow(TWO - h_val * q_val, 2) - (THREE - h_val * q_val)
                # Verify B_fr - ((-2+h) + (2h-1)*a + h*||g1||^2) == h*C01 + gamma1*M01 identically!
                rhs_0 = h_val * c01_0 + gamma1 * (ONE - h_val * q_val)
                rhs_a = h_val * c01_a + gamma1 * (-ONE)
                rhs_g = h_val * c01_g
                v.check_eq(B_fr - (-TWO + h_val), rhs_0, "2B.2 exact const coeff (gamma1>=0)")
                v.check_eq(-(TWO * h_val - ONE), rhs_a, "2B.2 exact a coeff (gamma1>=0)")
                v.check_eq(-h_val, rhs_g, "2B.2 exact ||g1||^2 coeff (gamma1>=0)")
            else:
                B_neg = qpow(h_val, 3) - FOUR * h_val * h_val + FIVE * h_val - THREE
                v.check_eq(B_neg, -(TWO - h_val) * qpow(h_val - ONE, 2) - ONE, "2B.2 exact negative factorization")
                v.check(B_neg < ZERO, "2B.2 strict negativity when gamma1 < 0")
                rhs_0 = h_val * c01_0 + (-gamma1) * (-(ONE - h_val))
                rhs_a = h_val * c01_a + (-gamma1) * ONE
                rhs_g = h_val * c01_g
                v.check_eq(B_neg - (-TWO + h_val), rhs_0, "2B.2 exact const coeff (gamma1<0)")
                v.check_eq(-(TWO * h_val - ONE), rhs_a, "2B.2 exact a coeff (gamma1<0)")
                v.check_eq(-h_val, rhs_g, "2B.2 exact ||g1||^2 coeff (gamma1<0)")

    # Verify exact 1D C^{1,1} two-piece quadratic attainment at h = 1 around golden-ratio squared phi^2 = (3+sqrt(5))/2 ~ 2.618034
    # Bracket phi^2 strictly over Q: (5/2)^2 - 3*(5/2) + 1 = -1/4 < 0; (8/3)^2 - 3*(8/3) + 1 = 1/9 > 0!
    for kap, expect_ascent in [(TWO, False), (q(5, 2), False), (q(8, 3), True), (THREE, True), (FIVE, True)]:
        mu_f, L_f = ONE, kap
        a_f = qdiv(ONE, L_f)
        # x0 = 0, g0 = 1, d0 = -1, x1 = -a_f, g1 = 1 - a_f*mu_f
        g1 = ONE - a_f * mu_f
        d1 = -g1 - g1 * g1
        v.check(d1 < ZERO, "2B.2 1D two-piece quadratic has x2 < x1")
        g2 = g1 + a_f * L_f * d1
        v.check(g2 != ZERO, "2B.2 g2 != 0")
        b1 = qdiv(g2 * g2, g1 * g1)
        d2 = -g2 + b1 * d1
        gd2_rat = qdiv(g2 * d2, g2 * g2)
        expected_b = qdiv(kap * kap - THREE * kap + ONE, kap * kap)
        v.check_eq(gd2_rat, expected_b, "2B.2 1D two-piece quadratic exact attainment at h=1, kap=" + str(kap))
        v.check((gd2_rat > ZERO) == expect_ascent, "2B.2 phi^2 threshold sign at kap=" + str(kap))

    # Verify exact 1D C^{1,1} two-piece quadratic attainment at non-unit h across gamma_1 >= 0, h/kap < 1
    for kap, h_val in [(TWO, q(3, 4)), (THREE, q(4, 5)), (FIVE, q(5, 4)), (THREE, q(3, 2))]:
        mu_f, L_f = ONE, kap
        a_f = qdiv(h_val, L_f)
        q_f = qdiv(mu_f, L_f)
        gamma1_f = h_val * (FOUR - h_val - h_val * q_f) - ONE
        v.check(gamma1_f >= ZERO and h_val * q_f < ONE, "2B.2 non-unit h in exact attainment domain")
        g1 = ONE - a_f * mu_f
        v.check(g1 > ZERO, "2B.2 non-unit h has g1 > 0")
        d1 = -g1 - g1 * g1
        v.check(d1 < ZERO, "2B.2 non-unit h has x2 < x1")
        g2 = g1 + a_f * L_f * d1
        v.check(g2 != ZERO, "2B.2 non-unit h has g2 != 0")
        b1 = qdiv(g2 * g2, g1 * g1)
        d2 = -g2 + b1 * d1
        gd2_rat = qdiv(g2 * d2, g2 * g2)
        expected_b = h_val * qpow(TWO - h_val * q_f, 2) - (THREE - h_val * q_f)
        v.check_eq(gd2_rat, expected_b, "2B.2 non-unit h exact attainment at (kap,h)=" + str((kap, h_val)))

    # Verify h/kap >= 1 non-attainment regime at (mu, L, h) = (3, 4, 3/2) where gamma_1 = 17/16 > 0, B_FR = -93/128 < 0
    mu_na, L_na, h_na = THREE, FOUR, q(3, 2)
    q_na = qdiv(mu_na, L_na)
    gamma1_na = h_na * (FOUR - h_na - h_na * q_na) - ONE
    B_fr_na = h_na * qpow(TWO - h_na * q_na, 2) - (THREE - h_na * q_na)
    v.check_eq(gamma1_na, q(17, 16), "2B.2 (mu,L,h)=(3,4,3/2) has gamma_1 == 17/16 > 0")
    v.check_eq(B_fr_na, q(-93, 128), "2B.2 (mu,L,h)=(3,4,3/2) has B_FR == -93/128 < 0")
    # Two-piece quadratic formula evaluated at (3, 4, 3/2) gives g1 = -1/8 < 0, d1 = 7/64 > 0 (moves into mu-branch!)
    g1_na = ONE - h_na * q_na
    d1_na = -g1_na - g1_na * g1_na
    v.check_eq(g1_na, q(-1, 8), "2B.2 (3,4,3/2) witness g1 == -1/8 < 0")
    v.check_eq(d1_na, q(7, 64), "2B.2 (3,4,3/2) witness d1 == 7/64 > 0")
    g2_na = g1_na + h_na * q_na * d1_na
    b1_na = qdiv(g2_na * g2_na, g1_na * g1_na)
    d2_na = -g2_na + b1_na * d1_na
    gd2_na = qdiv(g2_na * d2_na, g2_na * g2_na)
    v.check(gd2_na < B_fr_na, "2B.2 (3,4,3/2) witness strictly below B_FR (valid upper bound, non-tight)")

    # Verify gamma_1 < 0 regime at (q, h) = (99/100, 19/10) -> gamma_1 = -5839/10000 < 0 and B_neg < 0
    q_hi, h_hi = q(99, 100), q(19, 10)
    gamma1_hi = h_hi * (FOUR - h_hi - h_hi * q_hi) - ONE
    B_neg_hi = qpow(h_hi, 3) - FOUR * h_hi * h_hi + FIVE * h_hi - THREE
    v.check_eq(gamma1_hi, q(-5839, 10000), "2B.2 (q,h)=(99/100,19/10) has gamma_1 == -5839/10000 < 0")
    v.check(B_neg_hi < ZERO, "2B.2 (q,h)=(99/100,19/10) has B_neg < 0")

    # Verify universal 2-step cutoff h_2* = 3/4: at h=3/4 B_FR < 0 for all kap > 1, at h=76/100 B_FR > 0 for large kap
    for kap in [q(11, 10), TWO, FIVE, q(100, 1), q(10000, 1)]:
        h34 = q(3, 4)
        b34 = h34 * qpow(TWO - qdiv(h34, kap), 2) - (THREE - qdiv(h34, kap))
        v.check(b34 < ZERO, "2B.2 universal cutoff h=3/4 strictly descending at kap=" + str(kap))
    h_over = q(76, 100)
    kap_big = q(100, 1)
    v.check(h_over * qpow(TWO - qdiv(h_over, kap_big), 2) - (THREE - qdiv(h_over, kap_big)) > ZERO, "2B.2 h=76/100 ascends at kap=100")

    # 2B.3: Exact-rational 3-point THG witness in F_{1, 2}(R^2) for fixed-step (a=1/2) untruncated HS step-2 strict ascent
    mu_h, L_h, a_h = ONE, TWO, q(1, 2)
    x0_h = (ZERO, ZERO)
    g0_h = (ONE, ZERO)
    x1_h = (-a_h, ZERO)
    g1_h = (q(1, 60), q(1, 20))
    y0_h = (g1_h[0] - g0_h[0], g1_h[1] - g0_h[1])
    b0_h = qdiv(dot2(g1_h, y0_h), dot2((-g0_h[0], -g0_h[1]), y0_h))
    d1_h = (-g1_h[0] - b0_h, -g1_h[1])
    x2_h = (x1_h[0] + a_h * d1_h[0], x1_h[1] + a_h * d1_h[1])
    g2_h = (q(1, 200), q(19, 1000))
    fs_h = floyd_exact_f([(x0_h, g0_h), (x1_h, g1_h), (x2_h, g2_h)], mu_h, L_h)
    v.check(fs_h is not None, "2B.3 HS kap=2 fixed-step witness feasible")
    slacks_h = thg_all_pairs([(x0_h, g0_h, fs_h[0]), (x1_h, g1_h, fs_h[1]), (x2_h, g2_h, fs_h[2])], mu_h, L_h)
    v.check_eq(len(slacks_h), 6, "2B.3 all 6 ordered THG pairs checked")
    for pk, sv in slacks_h.items():
        v.check(sv >= ZERO, "2B.3 THG " + str(pk) + " >= 0")
    y1_h = (g2_h[0] - g1_h[0], g2_h[1] - g1_h[1])
    b1_h = qdiv(dot2(g2_h, y1_h), dot2(d1_h, y1_h))
    d2_h = (-g2_h[0] + b1_h * d1_h[0], -g2_h[1] + b1_h * d1_h[1])
    gd2_h = dot2(g2_h, d2_h)
    v.check(gd2_h > ZERO and qdiv(gd2_h, norm2_sq(g2_h)) > q(22, 1000), "2B.3 HS fixed-step a=1/L strict ascent at kap=2")


# ---------------------------------------------------------------------------
# Section 3: Theorem 3 — Lifted-Lyapunov Contraction vs. Fixed-Step DY Blowup
# ---------------------------------------------------------------------------

def verify_section_3_theorem3(v):
    v.begin("sec3_theorem3_lifted_lyapunov_and_dy_blowup")

    # 3.0: Exact rank-1 LDL^T certificate for mu-PL inequality: ||g||^2 - 2*mu*(f - f*) >= 0
    # Residual on [x - x*, g]: ||g - mu*(x - x*)||^2 = mu^2 ||x - x*||^2 - 2*mu*<g, x - x*> + ||g||^2 >= 0
    for mu in [q(1, 2), ONE, THREE]:
        M_pl = [[mu * mu, -mu], [-mu, ONE]]
        ok_pl, _, D_pl, res_pl = ldlt_certificate(M_pl, strict=False)
        v.check(ok_pl and res_pl and D_pl[0] == mu * mu and D_pl[1] == ZERO, "3.0 rank-1 LDL^T mu-PL at mu=" + str(mu))

    # 3A: Unified lambda-damped Standard-Wolfe DY contraction law
    for kap in [TWO, FIVE, q(10, 1)]:
        mu, L = ONE, kap
        for c1, sig in [(q(1, 10), q(1, 2)), (q(1, 10), q(9, 10)), (q(1, 4), q(3, 4))]:
            eta_dy = qdiv(TWO * c1 * (ONE - sig), kap)
            v.check(eta_dy > ZERO and eta_dy < ONE, "3A eta_DY in (0, 1)")
            for lam in [ZERO, q(1, 2), q(9, 10)]:
                theta = qdiv(lam, ONE - (ONE - lam) * sig)
                v.check(theta >= ZERO and theta < ONE, "3A theta(lam, sig) < 1 for lam < 1")
                phi_max = qdiv(ONE - theta * theta * eta_dy, TWO * mu * (ONE - theta * theta))
                v.check(phi_max >= qdiv(ONE, TWO * mu), "3A Phi_0 <= 1/(2*mu) <= Phi_max")
                # Check exact invariance of Phi_max under (3.9):
                rhs_inv = theta * theta * phi_max + qdiv(ONE - theta * theta * eta_dy, TWO * mu)
                v.check_eq(rhs_inv, phi_max, "3A exact Phi_max invariance")
                # Check exact Q-linear contraction factor (3.1):
                rho_1 = ONE - qdiv(qdiv(c1 * (ONE - sig), L), phi_max)
                rho_closed = qdiv(ONE - eta_dy, ONE - theta * theta * eta_dy)
                v.check_eq(rho_1, rho_closed, "3A exact closed-form Q-linear factor")
                v.check(rho_closed > ZERO and rho_closed < ONE, "3A strict Q-linear contraction < 1")

            # Check lambda = 1 exact product identity & strict decay
            prod_val = ONE
            for k in range(25):
                step_fac = ONE - qdiv(eta_dy, ONE + k * (ONE - eta_dy))
                closed_fac = qdiv((k + 1) * (ONE - eta_dy), ONE + k * (ONE - eta_dy))
                v.check_eq(step_fac, closed_fac, "3A lambda=1 exact step factor k=" + str(k))
                prod_val = prod_val * step_fac
            v.check(prod_val < ONE and prod_val > ZERO, "3A lambda=1 positive strict decrease")

    # 3A.3: Exact-line-search undamped FR = DY (eta = q = 1/kap) resolves DGFST 2025 Thm 2.2 positive floor!
    # At q = 1/2 (kap = 2): prod_{k=0}^{N-1} ((k+1)/2)/(1 + k/2) = prod_{k=0}^{N-1} (k+1)/(k+2) = 1/(N+1) EXACTLY!!
    # Check that exact telescoping identity at q = 1/2!
    q_half = q(1, 2)
    prod_half = ONE
    for k in range(50):
        prod_half = prod_half * qdiv((k + 1) * (ONE - q_half), ONE + k * (ONE - q_half))
    v.check_eq(prod_half, q(1, 51), "3A.3 exact telescoping 1/(N+1) at q=1/2 (N=50)")

    # 3B: Unified lambda-damped Strong-Wolfe FR contraction law & relaxed Al-Baali threshold sigma < 1/(2*lam)
    for kap in [TWO, FIVE]:
        mu, L = ONE, kap
        for lam, sig in [(q(1, 2), q(3, 4)), (q(3, 4), q(3, 5)), (q(9, 10), q(1, 2)), (ONE, q(1, 3))]:
            c1 = q(1, 10)
            v.check(TWO * lam * sig < ONE, "3B relaxed Al-Baali condition 2*lam*sig < 1")
            c_min = qdiv(ONE - TWO * lam * sig, ONE - lam * sig)
            v.check(c_min > ZERO, "3B uniform sufficient descent c_min > 0")
            eta_fr = qdiv(TWO * c1 * (ONE - sig) * qpow(ONE - TWO * lam * sig, 2), kap * (ONE - lam * lam * sig * sig))
            v.check(eta_fr > ZERO and eta_fr < ONE, "3B eta_FR in (0, 1)")
            if lam < ONE:
                psi_max = qdiv(ONE - lam * lam * eta_fr, TWO * mu * (ONE - lam * lam))
                v.check(psi_max >= qdiv(ONE, TWO * mu), "3B Psi_0 <= Psi_max")
                rho_fr = ONE - qdiv(eta_fr, TWO * mu * psi_max)
                rho_fr_closed = qdiv(ONE - eta_fr, ONE - lam * lam * eta_fr)
                v.check_eq(rho_fr, rho_fr_closed, "3B exact closed-form FR Q-linear factor")
                v.check(rho_fr_closed < ONE, "3B strict FR Q-linear contraction")

    # 3C: Fixed-Step DY Geometric Blowup Theorem on 1D C^{1,1} symmetric two-kink Huber-quadratic f_{mu,L}
    def g_huber(x, mu, L):
        if -ONE <= x <= ONE:
            return L * x
        if x > ONE:
            return L + mu * (x - ONE)
        return -L + mu * (x + ONE)

    def f_huber(x, mu, L):
        ax = qabs(x)
        if ax <= ONE:
            return qdiv(L * ax * ax, TWO)
        d = ax - ONE
        return qdiv(L, TWO) + L * d + qdiv(mu * d * d, TWO)

    # Test kap >= 3 across tiny and canonical fixed steps a in {1/(100L), 1/(2L), 1/L}, PLUS kap = 5/2 with exact small-step bound!
    blowup_cases = [
        (THREE, q(1, 100)),
        (THREE, q(1, 2)),
        (THREE, ONE),
        (FIVE, q(1, 100)),
        (FIVE, ONE),
        (q(5, 2), q(1, 10)),
    ]
    for kap, h_val in blowup_cases:
        mu, L = ONE, kap
        a = qdiv(h_val, L)
        Delta = L - mu
        # Check exact condition a*mu < (kap-2)*(3*kap-2)/(2*kap*(kap-1))
        a_thresh = qdiv((kap - TWO) * (THREE * kap - TWO), TWO * kap * (kap - ONE))
        v.check(a * mu < a_thresh, "3C fixed step satisfies exact divergence threshold")
        # Initial point x0 = 1 + a*L/(1 - a*mu)
        x = ONE + qdiv(a * L, ONE - a * mu)
        g = g_huber(x, mu, L)
        d = -g
        xs = [x]
        gs = [g]
        fs_val = [f_huber(x, mu, L)]
        for k in range(10):
            v.check(g * d < ZERO, "3C DY maintains strict descent at step k=" + str(k))
            xn = x + a * d
            gn = g_huber(xn, mu, L)
            beta = qdiv(gn * gn, d * (gn - g))
            dn = -gn + beta * d
            x, g, d = xn, gn, dn
            xs.append(x)
            gs.append(g)
            fs_val.append(f_huber(x, mu, L))
        # Verify base step x1 = 1, x2 = 1 - kap, R1 = 2*(kap - 1)/kap
        v.check_eq(xs[1], ONE, "3C exact x1 == 1")
        v.check_eq(xs[2], ONE - kap, "3C exact x2 == 1 - kap")
        R1 = qdiv(TWO * (kap - ONE), kap)
        v.check_eq(qdiv(qabs(gs[2]), qabs(gs[1])), R1, "3C exact R1 == 2*(kap-1)/kap")
        # Verify exact 2-step induction identity |g_{2m+2}| == R_m * |g_{2m+1}| + 2*Delta for m = 1, 2, 3, 4
        for m_idx in range(1, 5):
            Rm = qdiv(qabs(gs[2 * m_idx]), qabs(gs[2 * m_idx - 1]))
            v.check(Rm >= R1, "3C R_m >= R_1 monotone")
            v.check(qabs(xs[2 * m_idx + 1]) > ONE, "3C |x_{2m+1}| > 1 stays in mu-region")
            v.check(xs[2 * m_idx] * xs[2 * m_idx + 2] < ZERO, "3C alternating signs")
            v.check_eq(qabs(gs[2 * m_idx + 2]), Rm * qabs(gs[2 * m_idx + 1]) + TWO * Delta, "3C exact identity |g_{2m+2}| == R_m*|g_{2m+1}| + 2*Delta")
        # Verify geometric lower bound at m = 5 (step k = 10)
        rate_lb = R1 * (ONE - qdiv(a * mu, R1 + ONE))
        v.check(rate_lb > ONE, "3C geometric expansion rate > 1")
        v.check(qabs(gs[10]) >= qpow(rate_lb, 4) * qabs(gs[2]), "3C |g_10| >= rate_lb^4 * |g_2|")
        v.check(fs_val[10] > fs_val[0], "3C objective diverges f(x_10) > f(x_0)")


# ---------------------------------------------------------------------------
# Section 4: Theorem 4 — Exact Two-Sided Separations
# ---------------------------------------------------------------------------

def verify_section_4_theorem4(v):
    v.begin("sec4_theorem4_two_sided_separations")

    # 4A: Exact-line-search witnesses in F_{1, 5}(R^2) (universal PRP/HS ceiling = 9/5)
    mu, L = ONE, FIVE
    prp_ceil = qdiv(qpow(L + mu, 2), FOUR * L * mu)
    v.check_eq(prp_ceil, q(9, 5), "4A universal PRP/HS ceiling at kap=5 is 9/5")

    # 4A.1: Ceiling-breaking FR/DY jamming witness (c2_FR = 41/16 > 9/5, c2_PRP = 25/16 < 9/5)
    a0 = q(3, 5)
    g12 = q(1, 2)
    a1 = q(1, 2)
    t_val = -ONE
    x0 = (ZERO, ZERO)
    g0 = (ONE, ZERO)
    d0 = (-ONE, ZERO)
    x1 = (-a0, ZERO)
    g1 = (ZERO, g12)
    b0 = norm2_sq(g1)
    d1 = (-b0, -g12)
    x2 = (x1[0] + a1 * d1[0], x1[1] + a1 * d1[1])
    g2 = (t_val * g12, -t_val * b0)
    v.check_eq(dot2(g1, d0), ZERO, "4A.1 exact line search step 0")
    v.check_eq(dot2(g2, d1), ZERO, "4A.1 exact line search step 1")
    fs1 = floyd_exact_f([(x0, g0), (x1, g1), (x2, g2)], mu, L)
    v.check(fs1 is not None, "4A.1 THG feasible f exists")
    slacks1 = thg_all_pairs([(x0, g0, fs1[0]), (x1, g1, fs1[1]), (x2, g2, fs1[2])], mu, L)
    v.check_eq(len(slacks1), 6, "4A.1 all 6 ordered THG pairs checked")
    for pk, sv in slacks1.items():
        v.check(sv >= ZERO, "4A.1 THG " + str(pk) + " >= 0")
    # Compute FR = DY vs PRP = HS at step k = 2
    y1 = (g2[0] - g1[0], g2[1] - g1[1])
    b1_fr = qdiv(norm2_sq(g2), norm2_sq(g1))
    b1_dy = qdiv(norm2_sq(g2), dot2(d1, y1))
    v.check_eq(b1_fr, b1_dy, "4A.1 beta1^FR == beta1^DY under exact line search")
    b1_prp = qdiv(dot2(g2, y1), norm2_sq(g1))
    b1_hs = qdiv(dot2(g2, y1), dot2(d1, y1))
    v.check_eq(b1_prp, b1_hs, "4A.1 beta1^PRP == beta1^HS under exact line search")
    d2_fr = (-g2[0] + b1_fr * d1[0], -g2[1] + b1_fr * d1[1])
    d2_prp = (-g2[0] + b1_prp * d1[0], -g2[1] + b1_prp * d1[1])
    c2_fr = qdiv(norm2_sq(d2_fr), norm2_sq(g2))
    c2_prp = qdiv(norm2_sq(d2_prp), norm2_sq(g2))
    v.check_eq(c2_fr, q(41, 16), "4A.1 exact c2_FR == 41/16")
    v.check_eq(c2_prp, q(25, 16), "4A.1 exact c2_PRP == 25/16")
    v.check(c2_fr > prp_ceil and c2_prp < prp_ceil, "4A.1 FR/DY strictly breaks universal PRP/HS ceiling 9/5")

    # 4A.2: Exact PRP/HS auto-restart (beta1 = 0, cos(theta2) = 1) vs FR/DY jamming (c2_FR = 41/25)
    a0_b = q(3, 5)
    g12_b = q(4, 5)
    a1_b = q(1, 7)
    b0_b = g12_b * g12_b
    t_b = qdiv(-g12_b, ONE + b0_b)
    x1_b = (-a0_b, ZERO)
    g1_b = (ZERO, g12_b)
    d1_b = (-b0_b, -g12_b)
    x2_b = (x1_b[0] + a1_b * d1_b[0], x1_b[1] + a1_b * d1_b[1])
    g2_b = (t_b * g12_b, -t_b * b0_b)
    v.check_eq(g2_b, (q(-16, 41), q(64, 205)), "4A.2 exact rational g2 coordinates")
    v.check_eq(dot2(g1_b, d0), ZERO, "4A.2 exact line search step 0")
    v.check_eq(dot2(g2_b, d1_b), ZERO, "4A.2 exact line search step 1")
    fs2 = floyd_exact_f([(x0, g0), (x1_b, g1_b), (x2_b, g2_b)], mu, L)
    v.check(fs2 is not None, "4A.2 THG feasible f exists")
    slacks2 = thg_all_pairs([(x0, g0, fs2[0]), (x1_b, g1_b, fs2[1]), (x2_b, g2_b, fs2[2])], mu, L)
    v.check_eq(len(slacks2), 6, "4A.2 all 6 ordered THG pairs checked")
    for pk, sv in slacks2.items():
        v.check(sv >= ZERO, "4A.2 THG " + str(pk) + " >= 0")
    y1_b = (g2_b[0] - g1_b[0], g2_b[1] - g1_b[1])
    b1_prp_b = qdiv(dot2(g2_b, y1_b), norm2_sq(g1_b))
    b1_hs_b = qdiv(dot2(g2_b, y1_b), dot2(d1_b, y1_b))
    b1_fr_b = qdiv(norm2_sq(g2_b), norm2_sq(g1_b))
    v.check_eq(b1_prp_b, ZERO, "4A.2 exact PRP auto-restart beta1 == 0")
    v.check_eq(b1_hs_b, ZERO, "4A.2 exact HS auto-restart beta1 == 0")
    v.check_eq(b1_fr_b, q(16, 41), "4A.2 exact FR beta1 == 16/41")
    d2_fr_b = (-g2_b[0] + b1_fr_b * d1_b[0], -g2_b[1] + b1_fr_b * d1_b[1])
    v.check_eq(qdiv(norm2_sq(d2_fr_b), norm2_sq(g2_b)), q(41, 25), "4A.2 exact c2_FR == 41/25 vs c2_PRP == 1")

    # 4C: Direct 4-way comparison on the SAME 1D Huber-quadratic f_{1, 3} at fixed steps a = 1/L = 1/3 and a = 1/(2L) = 1/6:
    # PRP+ and HS+ collapse identically to GD (hitting exact x* = 0 in 2 steps at a = 1/3 and contracting Q-linearly at a = 1/6),
    # whereas DY diverges geometrically on the EXACT SAME function and starting point!
    mu_c, L_c = ONE, THREE

    def g_h3(x):
        if -ONE <= x <= ONE:
            return L_c * x
        return (L_c + mu_c * (x - ONE)) if x > ONE else (-L_c + mu_c * (x + ONE))

    def f_h3(x):
        ax = qabs(x)
        if ax <= ONE:
            return qdiv(L_c * ax * ax, TWO)
        d = ax - ONE
        return qdiv(L_c, TWO) + L_c * d + qdiv(mu_c * d * d, TWO)

    # Case (i): canonical a = 1/L = 1/3 from x_init = 5/2 (PRP+ and HS+ reach exact x* = 0 in 2 steps!)
    a_c1 = q(1, 3)
    x_init1 = ONE + qdiv(a_c1 * L_c, ONE - a_c1 * mu_c)
    x_p1 = x_init1
    g_p1 = g_h3(x_p1)
    d_p1 = -g_p1
    x_h1 = x_init1
    g_h1 = g_h3(x_h1)
    d_h1 = -g_h1
    for step_i in range(2):
        xn = x_p1 + a_c1 * d_p1
        gn = g_h3(xn)
        b_p = qdiv(gn * (gn - g_p1), g_p1 * g_p1)
        v.check(b_p <= ZERO, "4C(i) PRP+ beta <= 0 at a=1/3, step " + str(step_i))
        d_p1 = -gn
        x_p1, g_p1 = xn, gn
        xn2 = x_h1 + a_c1 * d_h1
        gn2 = g_h3(xn2)
        b_h = qdiv(gn2 * (gn2 - g_h1), d_h1 * (gn2 - g_h1))
        v.check(b_h <= ZERO, "4C(i) HS+ beta <= 0 at a=1/3, step " + str(step_i))
        d_h1 = -gn2
        x_h1, g_h1 = xn2, gn2
    v.check_eq(x_p1, ZERO, "4C(i) PRP+ reaches exact x*=0 in 2 steps at a=1/3")
    v.check_eq(x_h1, ZERO, "4C(i) HS+ reaches exact x*=0 in 2 steps at a=1/3")

    # Case (ii): a = 1/(2L) = 1/6 from x_init = 1 + a*L/(1 - a*mu) = 8/5 (6 full non-degenerate steps!)
    a_c = q(1, 6)
    x_init = ONE + qdiv(a_c * L_c, ONE - a_c * mu_c)
    x_prpp = x_init
    g_prpp = g_h3(x_prpp)
    d_prpp = -g_prpp
    x_hsp = x_init
    g_hsp = g_h3(x_hsp)
    d_hsp = -g_hsp
    x_dy = x_init
    g_dy = g_h3(x_dy)
    d_dy = -g_dy
    for k in range(6):
        xn = x_prpp + a_c * d_prpp
        gn = g_h3(xn)
        b_prpp = qdiv(gn * (gn - g_prpp), g_prpp * g_prpp)
        v.check(b_prpp <= ZERO, "4C(ii) PRP+ beta <= 0 so collapses to GD at step " + str(k))
        d_prpp = -gn
        x_prpp, g_prpp = xn, gn
        xn2 = x_hsp + a_c * d_hsp
        gn2 = g_h3(xn2)
        b_hsp = qdiv(gn2 * (gn2 - g_hsp), d_hsp * (gn2 - g_hsp))
        v.check(b_hsp <= ZERO, "4C(ii) HS+ beta <= 0 so collapses to GD at step " + str(k))
        d_hsp = -gn2
        x_hsp, g_hsp = xn2, gn2
        xn3 = x_dy + a_c * d_dy
        gn3 = g_h3(xn3)
        b_dy = qdiv(gn3 * gn3, d_dy * (gn3 - g_dy))
        d_dy = -gn3 + b_dy * d_dy
        x_dy, g_dy = xn3, gn3
    v.check_eq(x_prpp, x_hsp, "4C(ii) PRP+ and HS+ trajectories identical on f_{1,3}")
    v.check(f_h3(x_prpp) < q(1, 200) * f_h3(x_init), "4C(ii) PRP+/HS+ contract below 1/200 of f0 in 6 steps")
    v.check(f_h3(x_dy) > q(80, 1) * f_h3(x_init), "4C(ii) DY blows up past 80x of f0 in 6 steps on identical function")


# ---------------------------------------------------------------------------
# Section 5: AST Zero-Float Audit, Strict JSON Validation, and Negative Controls
# ---------------------------------------------------------------------------

EXPECTED_THEOREM_KEYS = {
    "theorem_1_exact_2step_nonquadratic_anti_acceleration_frontier",
    "theorem_2_strong_wolfe_and_fixed_step_descent_phase_transitions",
    "theorem_3_lifted_lyapunov_contraction_and_fixed_step_dy_blowup",
    "theorem_4_exact_two_sided_separations",
}


def validate_prior_art_schema(pa):
    """Fail-closed schema validator for prior-art.json. Returns (ok, reason)."""
    if not isinstance(pa, dict):
        return False, "Root must be a dict"
    if pa.get("schema_version") != "step0-prior-art-v2":
        return False, "schema_version must be step0-prior-art-v2"
    if pa.get("angles_completed") != ["A", "B", "C", "D", "E"]:
        return False, "angles_completed must be ['A','B','C','D','E']"
    if not isinstance(pa.get("exact_match"), bool):
        return False, "exact_match must be bool"
    valid_cls = {"NOVEL", "PARTIAL_OVERLAP", "OVERLAPPED"}
    if pa.get("verdict") not in valid_cls:
        return False, "Invalid top-level verdict"

    anchors = pa.get("primary_anchors")
    if not isinstance(anchors, list) or len(anchors) == 0:
        return False, "primary_anchors must be a non-empty list"
    for anc in anchors:
        if not isinstance(anc, dict):
            return False, "primary_anchors entries must be dicts"
        for field in ("id", "authors", "title", "venue"):
            val = anc.get(field)
            if not isinstance(val, str) or len(val.strip()) == 0:
                return False, "primary_anchors missing string field: " + field
        yr = anc.get("year")
        if isinstance(yr, bool) or not isinstance(yr, int):
            return False, "primary_anchors year must be int"

    ptn = pa.get("per_theorem_novelty")
    if not isinstance(ptn, dict) or set(ptn.keys()) != EXPECTED_THEOREM_KEYS:
        return False, "per_theorem_novelty must match exact 4 theorem keys"
    for tkey, entry in ptn.items():
        if not isinstance(entry, dict):
            return False, "per_theorem_novelty entry must be dict: " + tkey
        if entry.get("classification") not in valid_cls:
            return False, "Invalid classification for " + tkey
        ov = entry.get("overlap_summary")
        nc = entry.get("novel_contribution")
        if not isinstance(ov, str) or len(ov.strip()) <= 20:
            return False, "Missing/short overlap_summary for " + tkey
        if not isinstance(nc, str) or len(nc.strip()) <= 20:
            return False, "Missing/short novel_contribution for " + tkey

    ev = pa.get("evidence")
    if not isinstance(ev, list) or len(ev) < 20:
        return False, "evidence must be a list of at least 20 records"
    valid_venues = {"A", "B", "C", "D", "E"}
    seen_ids = set()
    seen_venues = set()
    for rec in ev:
        if not isinstance(rec, dict):
            return False, "evidence entry must be dict"
        eid = rec.get("id")
        if not isinstance(eid, str) or len(eid.strip()) == 0:
            return False, "evidence entry missing id"
        if eid in seen_ids:
            return False, "Duplicate evidence id: " + eid
        seen_ids.add(eid)
        ven = rec.get("venue")
        if ven not in valid_venues:
            return False, "Invalid evidence venue for " + eid
        seen_venues.add(ven)
        summ = rec.get("summary")
        if not isinstance(summ, str) or len(summ.strip()) <= 10:
            return False, "Missing/short summary for " + eid
        notes = rec.get("notes")
        if not isinstance(notes, str) or len(notes.strip()) <= 10:
            return False, "Missing/short notes for " + eid
        url_val = rec.get("url")
        if not isinstance(url_val, str) or " " in url_val:
            return False, "Invalid URL string for " + eid
        parsed = urlsplit(url_val)
        host = parsed.hostname
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or not isinstance(host, str)
            or len(host) < 3
            or "." not in host
        ):
            return False, "Empty/invalid HTTPS URL host for " + eid
        if "quote" in rec:
            return False, "Forbidden quote field in " + eid
    if seen_venues != valid_venues:
        return False, "evidence must cover all 5 venues A-E"

    gaps = pa.get("unresolved_gaps")
    if not isinstance(gaps, list) or len(gaps) == 0:
        return False, "unresolved_gaps must be a non-empty list"
    for g_item in gaps:
        if not isinstance(g_item, str) or len(g_item.strip()) <= 10:
            return False, "unresolved_gaps entries must be non-empty strings"

    caveat = pa.get("recall_caveat")
    if not isinstance(caveat, str) or len(caveat.strip()) <= 20:
        return False, "recall_caveat must be a non-empty string"

    return True, "ok"


def verify_section_5_hygiene_and_negatives(v):
    v.begin("sec5_ast_json_and_negative_controls")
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
    v.check_eq(len(pa["per_theorem_novelty"]), 4, "4 per-theorem novelty entries present")
    v.check(len(pa["evidence"]) >= 23, "At least 23 primary evidence records present")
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

    # (b) Theorem 1B Step-0 Gram matrix MUST fail if we claim a rate tighter than eps^2 (e.g. eps^2 - 1/100)
    mu_n, L_n = ONE, THREE
    M0_bad = build_step0_sd_gram(mu_n, L_n)
    M0_bad[0][0] = M0_bad[0][0] - q(1, 100)
    ok_m0b, _, _, _ = ldlt_certificate(M0_bad, strict=False)
    v.check(not ok_m0b, "Negative control: perturbed Step-0 Gram matrix fails LDL^T")

    # (c) THG verifier MUST reject a corrupted witness (violating L-smoothness / strong convexity)
    bad_pts = [((ZERO, ZERO), (ZERO, ZERO), ZERO), ((ONE, ZERO), (FIVE, ZERO), ONE)]
    bad_slacks = thg_all_pairs(bad_pts, ONE, TWO)
    v.check(min(bad_slacks.values()) < ZERO, "Negative control: THG rejects gradient norm exceeding L*||x||")

    # (d) Theorem 2B.1 cocoercivity collapse Gram matrix MUST fail past h = 1 (e.g. h = 11/10)
    h_bad = q(11, 10)
    coef_bad = qdiv(ONE - h_bad, h_bad)
    ok_col_bad, _, _, _ = ldlt_certificate([[coef_bad, -coef_bad], [-coef_bad, coef_bad]], strict=False)
    v.check(not ok_col_bad, "Negative control: PRP+/HS+ collapse Gram matrix fails at h = 11/10")

    # (e) Theorem 2B.2 FR 2-step bound MUST fail descent past kap_2* = phi^2 (at kap = 3, h = 1)
    v.check(ONE * qpow(TWO - q(1, 3), 2) - (THREE - q(1, 3)) > ZERO, "Negative control: FR 2-step fixed-step bound positive at kap=3, h=1")

    # (f) Strict JSON parser MUST reject duplicate keys, float tokens, and NaN/Infinity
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

    # (g) Schema validator negative controls: missing unresolved_gaps, invented theorem key, duplicate evidence id, bare https:// URL, missing venue
    pa_no_gaps = dict(pa)
    del pa_no_gaps["unresolved_gaps"]
    ok_ng, _ = validate_prior_art_schema(pa_no_gaps)
    v.check(not ok_ng, "Negative control: schema validator rejects missing unresolved_gaps")

    pa_bad_thm = dict(pa)
    bad_ptn = dict(pa["per_theorem_novelty"])
    bad_ptn["theorem_5_invented"] = {
        "classification": "NOVEL",
        "overlap_summary": "invented overlap summary text long enough",
        "novel_contribution": "invented novel contribution text long enough",
    }
    pa_bad_thm["per_theorem_novelty"] = bad_ptn
    ok_bt, _ = validate_prior_art_schema(pa_bad_thm)
    v.check(not ok_bt, "Negative control: schema validator rejects invented theorem key")

    pa_dup_ev = dict(pa)
    pa_dup_ev["evidence"] = list(pa["evidence"]) + [dict(pa["evidence"][0])]
    ok_de, _ = validate_prior_art_schema(pa_dup_ev)
    v.check(not ok_de, "Negative control: schema validator rejects duplicate evidence id")

    pa_bare_url = dict(pa)
    bad_rec = dict(pa["evidence"][0])
    bad_rec["url"] = "https://"
    pa_bare_url["evidence"] = [bad_rec] + list(pa["evidence"][1:])
    ok_bu, _ = validate_prior_art_schema(pa_bare_url)
    v.check(not ok_bu, "Negative control: schema validator rejects bare https:// URL")

    pa_userinfo_url = dict(pa)
    bad_rec2 = dict(pa["evidence"][0])
    bad_rec2["url"] = "https://a.b@/paper"
    pa_userinfo_url["evidence"] = [bad_rec2] + list(pa["evidence"][1:])
    ok_ui, _ = validate_prior_art_schema(pa_userinfo_url)
    v.check(not ok_ui, "Negative control: schema validator rejects userinfo empty-host URL https://a.b@/paper")

    pa_miss_ven = dict(pa)
    pa_miss_ven["evidence"] = [r for r in pa["evidence"] if r["venue"] != "D"]
    ok_mv, _ = validate_prior_art_schema(pa_miss_ven)
    v.check(not ok_mv, "Negative control: schema validator rejects missing venue D")


EXPECTED_COUNTS = {
    "sec1_theorem1_2step_anti_acceleration": 188,
    "sec2_theorem2_descent_phase_transitions": 614,
    "sec3_theorem3_lifted_lyapunov_and_dy_blowup": 622,
    "sec4_theorem4_two_sided_separations": 52,
    "sec5_ast_json_and_negative_controls": 83,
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
