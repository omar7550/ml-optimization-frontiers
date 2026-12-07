#!/usr/bin/env python3
"""Exact pure-stdlib machine verifier for:
Ochs-Chen-Brox-Pock (2014) iPiano, Pock-Sabach (2016) iPALM, and
Wen-Chen-Pong (2017) PGE exact nonconvex step-size frontiers,
super-2/L lifted Lyapunov certificates, multi-block optimal gradient inertia,
and universal saw-tooth / coercive P-gon converses.

Zero floats, zero complex literals, zero assert statements, zero int/int
true divisions, pure Python 3 standard library only (fractions, math.isqrt,
math.comb, sys). Safe under `python3 -I -O verify.py`.
"""

from fractions import Fraction
import math
import sys

PASS_COUNT = 0
FAIL_COUNT = 0


def check(cond, msg):
    global PASS_COUNT, FAIL_COUNT
    if not isinstance(cond, bool):
        FAIL_COUNT += 1
        print(f"FAIL [non-bool cond]: {msg}")
        return
    if not isinstance(msg, str) or not msg:
        FAIL_COUNT += 1
        print("FAIL [invalid check message]")
        return
    if cond:
        PASS_COUNT += 1
    else:
        FAIL_COUNT += 1
        print(f"FAIL: {msg}")


def expect_error(fn, exc_type, msg):
    try:
        fn()
    except exc_type as exc:
        check(isinstance(exc, exc_type), msg)
        return
    except Exception as exc:
        check(False, f"{msg} (wrong exception {type(exc).__name__})")
        return
    check(False, f"{msg} (no exception raised)")


# ---------------------------------------------------------------------------
# Fail-closed exact arithmetic, interval arithmetic, Q(sqrt(d)), & LDL^T
# ---------------------------------------------------------------------------

def as_frac(x):
    if isinstance(x, bool):
        raise TypeError("bool is not a valid rational number")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"expected int or Fraction, got {type(x).__name__}")


def fdiv(a, b):
    fa = as_frac(a)
    fb = as_frac(b)
    if fb == 0:
        raise ZeroDivisionError("division by zero")
    return fa / fb


def check_interval(iv):
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise TypeError("interval must be a 2-tuple of exact rationals")
    lo = as_frac(iv[0])
    hi = as_frac(iv[1])
    if lo > hi:
        raise ValueError("reversed interval: lo > hi")
    return (lo, hi)


def iv_const(x):
    fx = as_frac(x)
    return (fx, fx)


def iv_add(a, b):
    alo, ahi = check_interval(a)
    blo, bhi = check_interval(b)
    return (alo + blo, ahi + bhi)


def iv_sub(a, b):
    alo, ahi = check_interval(a)
    blo, bhi = check_interval(b)
    return (alo - bhi, ahi - blo)


def iv_neg(a):
    alo, ahi = check_interval(a)
    return (-ahi, -alo)


def iv_mul(a, b):
    alo, ahi = check_interval(a)
    blo, bhi = check_interval(b)
    prods = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
    return (min(prods), max(prods))


def iv_scale(a, s):
    return iv_mul(a, iv_const(s))


def iv_sqrt_frac(x, prec_bits=80):
    """Exact certified rational interval [lo, hi] containing sqrt(x) for x >= 0."""
    fx = as_frac(x)
    if isinstance(prec_bits, bool) or not isinstance(prec_bits, int) or prec_bits < 1:
        raise ValueError("prec_bits must be a positive int")
    if fx < 0:
        raise ValueError("negative radicand in iv_sqrt_frac")
    if fx == 0:
        return (Fraction(0, 1), Fraction(0, 1))
    num = fx.numerator
    den = fx.denominator
    scale = 1 << prec_bits
    scaled_num = num * den * scale * scale
    root = math.isqrt(scaled_num)
    denom = den * scale
    lo = Fraction(root, denom)
    if root * root == scaled_num:
        return (lo, lo)
    hi = Fraction(root + 1, denom)
    return (lo, hi)


def iv_sqrt(iv, prec_bits=80):
    if isinstance(prec_bits, bool) or not isinstance(prec_bits, int) or prec_bits < 1:
        raise ValueError("prec_bits must be a positive int")
    alo, ahi = check_interval(iv)
    if alo < 0:
        raise ValueError("interval has negative lower bound in iv_sqrt")
    l_iv = iv_sqrt_frac(alo, prec_bits)
    h_iv = iv_sqrt_frac(ahi, prec_bits)
    return (l_iv[0], h_iv[1])


def check_sym_matrix(M, n=None):
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise TypeError("matrix must be a non-empty list/tuple of rows")
    rows = len(M)
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("expected matrix dimension must be a positive int")
        if rows != n:
            raise ValueError(f"expected {n}x{n} matrix, got {rows} rows")
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != rows:
            raise ValueError("matrix must be square and non-ragged")
        out.append([as_frac(v) for v in row])
    for i in range(rows):
        for j in range(i + 1, rows):
            if out[i][j] != out[j][i]:
                raise ValueError("matrix is not symmetric")
    return out


def ldlt_exact(M, strict_pd=False):
    """Exact rational LDL^T check for symmetric matrix M.
    Returns (is_valid, diag_list). Fails closed on invalid inputs.
    """
    if not isinstance(strict_pd, bool):
        raise TypeError("strict_pd must be a bool")
    A = check_sym_matrix(M)
    n = len(A)
    L = [[Fraction(0, 1)] * n for _ in range(n)]
    D = [Fraction(0, 1)] * n
    for j in range(n):
        s = A[j][j]
        for k in range(j):
            s -= L[j][k] * L[j][k] * D[k]
        D[j] = s
        if strict_pd:
            if s <= 0:
                return (False, D)
        else:
            if s < 0:
                return (False, D)
        L[j][j] = Fraction(1, 1)
        if s == 0:
            for i in range(j + 1, n):
                off = A[i][j]
                for k in range(j):
                    off -= L[i][k] * L[j][k] * D[k]
                if off != 0:
                    return (False, D)
                L[i][j] = Fraction(0, 1)
        else:
            for i in range(j + 1, n):
                off = A[i][j]
                for k in range(j):
                    off -= L[i][k] * L[j][k] * D[k]
                L[i][j] = off / s
    # Reconstruct L D L^T and confirm exact equality with A
    for i in range(n):
        for j in range(n):
            acc = Fraction(0, 1)
            for k in range(n):
                acc += L[i][k] * D[k] * L[j][k]
            if acc != A[i][j]:
                return (False, D)
    return (True, D)


def check_iv_sym_matrix(M, n=None):
    if not isinstance(M, (list, tuple)) or len(M) == 0:
        raise TypeError("interval matrix must be a non-empty list/tuple")
    rows = len(M)
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive int")
        if rows != n:
            raise ValueError(f"expected {n}x{n} interval matrix")
    out = []
    for row in M:
        if not isinstance(row, (list, tuple)) or len(row) != rows:
            raise ValueError("interval matrix must be square and non-ragged")
        out.append([check_interval(v) for v in row])
    for i in range(rows):
        for j in range(i + 1, rows):
            if out[i][j] != out[j][i]:
                raise ValueError("interval matrix must be symmetric")
    return out


def iv_sym_2x2_pd(M):
    """Certified strict PD check for a 2x2 symmetric interval matrix."""
    A = check_iv_sym_matrix(M, 2)
    a00 = A[0][0]
    a01 = A[0][1]
    a11 = A[1][1]
    det = iv_sub(iv_mul(a00, a11), iv_mul(a01, a01))
    return (a00[0] > 0) and (det[0] > 0)


def iv_sym_3x3_pd(M):
    """Certified strict PD check for a 3x3 symmetric interval matrix via Sylvester minors."""
    A = check_iv_sym_matrix(M, 3)
    m1 = A[0][0]
    m2 = iv_sub(iv_mul(A[0][0], A[1][1]), iv_mul(A[0][1], A[0][1]))
    c00 = iv_sub(iv_mul(A[1][1], A[2][2]), iv_mul(A[1][2], A[1][2]))
    c01 = iv_sub(iv_mul(A[0][1], A[2][2]), iv_mul(A[0][2], A[1][2]))
    c02 = iv_sub(iv_mul(A[0][1], A[1][2]), iv_mul(A[0][2], A[1][1]))
    m3 = iv_add(
        iv_sub(iv_mul(A[0][0], c00), iv_mul(A[0][1], c01)),
        iv_mul(A[0][2], c02),
    )
    return (m1[0] > 0) and (m2[0] > 0) and (m3[0] > 0)


# Exact quadratic field Q(sqrt(d)) arithmetic: elements are 3-tuples (a, b, d) representing a + b*sqrt(d)
def qext_make(a, b, d):
    fa = as_frac(a)
    fb = as_frac(b)
    if isinstance(d, bool) or not isinstance(d, int) or d < 2:
        raise ValueError("quadratic field radicand d must be an int >= 2")
    s = math.isqrt(d)
    if s * s == d:
        raise ValueError("quadratic field radicand d must be non-square")
    return (fa, fb, d)


def qext_check(x):
    if not isinstance(x, tuple) or len(x) != 3:
        raise TypeError("quadratic field element must be a 3-tuple (a, b, d)")
    return qext_make(x[0], x[1], x[2])


def qext_add(x, y):
    ax, bx, dx = qext_check(x)
    ay, by, dy = qext_check(y)
    if dx != dy:
        raise ValueError("mismatched quadratic field radicands")
    return (ax + ay, bx + by, dx)


def qext_sub(x, y):
    ax, bx, dx = qext_check(x)
    ay, by, dy = qext_check(y)
    if dx != dy:
        raise ValueError("mismatched quadratic field radicands")
    return (ax - ay, bx - by, dx)


def qext_mul(x, y):
    ax, bx, dx = qext_check(x)
    ay, by, dy = qext_check(y)
    if dx != dy:
        raise ValueError("mismatched quadratic field radicands")
    return (ax * ay + dx * bx * by, ax * by + bx * ay, dx)


def qext_scale(x, s):
    ax, bx, dx = qext_check(x)
    fs = as_frac(s)
    return (ax * fs, bx * fs, dx)


def qext_sign(x):
    """Exact sign (-1, 0, +1) of a + b*sqrt(d) with d > 1 non-square."""
    a, b, d = qext_check(x)
    if a == 0 and b == 0:
        return 0
    if a >= 0 and b >= 0:
        return 1
    if a <= 0 and b <= 0:
        return -1
    lhs = a * a
    rhs = d * b * b
    if a > 0:
        return 1 if lhs > rhs else -1
    return 1 if rhs > lhs else -1


# Exact polynomial helpers (coefficients [c0, c1, ..., cd])
def poly_check(p):
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise TypeError("polynomial must be a non-empty list/tuple")
    return [as_frac(c) for c in p]


def poly_eval(p, x):
    coeffs = poly_check(p)
    fx = as_frac(x)
    acc = Fraction(0, 1)
    for c in reversed(coeffs):
        acc = acc * fx + c
    return acc


def poly_from_newton(vals):
    """Exact polynomial interpolation from values at x = 0, 1, ..., n-1."""
    vs = poly_check(vals)
    n = len(vs)
    dd = list(vs)
    cn = [dd[0]]
    for j in range(1, n):
        dd = [fdiv(dd[i + 1] - dd[i], j) for i in range(len(dd) - 1)]
        cn.append(dd[0])
    poly = [Fraction(0, 1)] * n
    basis = [Fraction(1, 1)]
    for j in range(n):
        for i, b in enumerate(basis):
            poly[i] += cn[j] * b
        nb = [Fraction(0, 1)] * (len(basis) + 1)
        for i, b in enumerate(basis):
            nb[i] -= Fraction(j, 1) * b
            nb[i + 1] += b
        basis = nb
    while len(poly) > 1 and poly[-1] == 0:
        poly.pop()
    return poly


def poly_shift(p, c):
    coeffs = poly_check(p)
    fc = as_frac(c)
    res = [Fraction(0, 1)] * len(coeffs)
    for i, coeff in enumerate(coeffs):
        for j in range(i + 1):
            res[j] += coeff * Fraction(math.comb(i, j), 1) * (fc ** (i - j))
    return res


def poly_mobius_01(p):
    """Computes (1 + w)^d * p(w / (1 + w)), mapping u in (0, 1] to w in (0, +inf)."""
    coeffs = poly_check(p)
    d = len(coeffs) - 1
    res = [Fraction(0, 1)] * (d + 1)
    for i, coeff in enumerate(coeffs):
        for j in range(d - i + 1):
            res[i + j] += coeff * Fraction(math.comb(d - i, j), 1)
    return res


# ---------------------------------------------------------------------------
# Problem-specific exact matrix & certificate builders (all fail-closed)
# ---------------------------------------------------------------------------

def outer_sym(u, v):
    if not isinstance(u, (list, tuple)) or not isinstance(v, (list, tuple)) or len(u) == 0 or len(u) != len(v):
        raise ValueError("outer_sym requires non-empty equal-length vectors")
    fu = [as_frac(x) for x in u]
    fv = [as_frac(x) for x in v]
    n = len(fu)
    half = Fraction(1, 2)
    return [[half * (fu[i] * fv[j] + fv[i] * fu[j]) for j in range(n)] for i in range(n)]


def mat_add(A, B, scale_b=Fraction(1, 1)):
    ma = check_sym_matrix(A)
    mb = check_sym_matrix(B, len(ma))
    sb = as_frac(scale_b)
    n = len(ma)
    return [[ma[i][j] + sb * mb[i][j] for j in range(n)] for i in range(n)]


def build_unconstrained_U(alpha, beta, eta, l_val, L_val):
    a = as_frac(alpha)
    b = as_frac(beta)
    e = as_frac(eta)
    lv = as_frac(l_val)
    Lv = as_frac(L_val)
    if Lv <= 0 or lv < 0 or lv > Lv:
        raise ValueError("require L > 0 and 0 <= l <= L")
    if e <= 0:
        raise ValueError("require eta > 0")
    if a < 0 or a >= 1:
        raise ValueError("require 0 <= alpha < 1")
    # Basis: [Delta_k, Delta_{k+1}, Delta_{k+2}]
    g0 = [a / e, -Fraction(1, 1) / e, Fraction(0, 1)]
    g1 = [Fraction(0, 1), a / e, -Fraction(1, 1) / e]
    dz = [-b, Fraction(1, 1) + b, Fraction(0, 1)]
    w = [x1 - x0 - Lv * zd for x1, x0, zd in zip(g1, g0, dz, strict=True)]
    M1 = outer_sym(g0, dz)
    M2 = outer_sym(dz, dz)
    M3 = outer_sym(w, w)
    U = mat_add(M1, M2, Lv * Fraction(1, 2))
    U = mat_add(U, M3, -Fraction(1, 2) / (Lv + lv))
    return U


def build_scaled_Q_coeffs(alpha, beta, eta, l_val, L_val):
    """Returns (q0, q1, q2) of Q_tilde(c) = 2*eta^2*(L+l)*(-U(c)) directly from the 3x3 Gram matrix."""
    a = as_frac(alpha)
    b = as_frac(beta)
    e = as_frac(eta)
    lv = as_frac(l_val)
    Lv = as_frac(L_val)
    U = build_unconstrained_U(a, b, e, lv, Lv)
    Qm = [[-v for v in row] for row in U]
    sc = Fraction(2, 1) * e * e * (Lv + lv)
    c0 = (Qm[0][0] + Qm[1][1] + Qm[2][2]) * sc
    c1 = (Qm[0][1] + Qm[1][2]) * sc
    c2 = Qm[0][2] * sc
    q2 = Fraction(4, 1) * c2
    q1 = Fraction(2, 1) * c1
    q0 = c0 - Fraction(2, 1) * c2
    return (q0, q1, q2)


def fejer_riesz_interval_verify(alpha, beta, eta, l_val, L_val, rho_frac, prec_bits=80):
    """Applies Lemma 3 in certified exact rational interval arithmetic to Qm - rho*e2*e2^T,
    verifying:
      (1) exact rational strict positivity min_{c in [-1, 1]} (Q(c) - rho) > 0,
      (2) interval-arithmetic residual enclosure confirming (Qm - rho*e2*e2^T) - Pn + Pc - r*r^T
          contains 0 in every entry (while the symbolic proof of Lemma 3 supplies exact equality),
      (3) certified PSD verification of P + (1/(2L)) g0 g0^T >= 0 (Lemma 2 available storage:
          strictly PD via Sylvester minors, or exact rank-1 PSD when q2 == 0 and alpha == 0).
    """
    a = as_frac(alpha)
    b = as_frac(beta)
    e = as_frac(eta)
    lv = as_frac(l_val)
    Lv = as_frac(L_val)
    rho = as_frac(rho_frac)
    if isinstance(prec_bits, bool) or not isinstance(prec_bits, int) or prec_bits < 1:
        raise ValueError("prec_bits must be a positive int")
    if rho <= 0:
        raise ValueError("rho_frac must be positive")
    U = build_unconstrained_U(a, b, e, lv, Lv)
    Qm = [[-v for v in row] for row in U]
    Qm_s = [list(row) for row in Qm]
    Qm_s[1][1] -= rho
    c0 = Qm_s[0][0] + Qm_s[1][1] + Qm_s[2][2]
    c1 = Qm_s[0][1] + Qm_s[1][2]
    c2 = Qm_s[0][2]
    q2 = Fraction(4, 1) * c2
    q1 = Fraction(2, 1) * c1
    q0 = c0 - Fraction(2, 1) * c2
    Qp1 = q0 + q1 + q2
    Qm1 = q0 - q1 + q2
    # Exact rational strict positivity check: min_{c in [-1, 1]} (q2*c^2 + q1*c + q0) > 0
    if Qp1 <= 0 or Qm1 <= 0:
        return (False, False, False)
    if q2 > 0 and abs(q1) < Fraction(2, 1) * q2:
        if Fraction(4, 1) * q2 * q0 - q1 * q1 <= 0:
            return (False, False, False)
    sp = iv_sqrt_frac(Qp1, prec_bits)
    sm = iv_sqrt_frac(Qm1, prec_bits)
    S = iv_scale(iv_add(sp, sm), Fraction(1, 2))
    r1 = iv_scale(iv_sub(sp, sm), Fraction(1, 2))
    if q2 == 0:
        r0 = iv_const(0)
        r2 = S
    else:
        disc = iv_sub(iv_mul(S, S), iv_const(q2))
        if disc[0] < 0:
            return (False, False, False)
        D = iv_sqrt(disc, prec_bits)
        r0 = iv_scale(iv_sub(S, D), Fraction(1, 2))
        r2 = iv_scale(iv_add(S, D), Fraction(1, 2))
    r_vec = (r0, r1, r2)

    P00 = iv_sub(iv_mul(r0, r0), iv_const(Qm_s[0][0]))
    P01 = iv_sub(iv_mul(r0, r1), iv_const(Qm_s[0][1]))
    P11 = iv_sub(iv_const(Qm_s[2][2]), iv_mul(r2, r2))

    # Build interval matrices Pc, Pn and verify residual (Qm_s - Pn + Pc) - r*r^T encloses 0
    # in every entry (exact algebraic equality is supplied by the symbolic proof of Lemma 3).
    zero = iv_const(0)
    Pc = [[P00, P01, zero], [P01, P11, zero], [zero, zero, zero]]
    Pn = [[zero, zero, zero], [zero, P00, P01], [zero, P01, P11]]
    id_ok = True
    for i in range(3):
        for j in range(3):
            lhs = iv_add(iv_sub(iv_const(Qm_s[i][j]), Pn[i][j]), Pc[i][j])
            rhs = iv_mul(r_vec[i], r_vec[j])
            diff = iv_sub(lhs, rhs)
            if not (diff[0] <= 0 <= diff[1]):
                id_ok = False

    # Check P + (1/(2L)) g0 g0^T is PSD (Lemma 2 available storage):
    # either strictly PD via Sylvester minors, or exact rank-1 PSD [[0, 0], [0, >0]] when q2 == 0
    g0_0 = a / e
    g0_1 = -Fraction(1, 1) / e
    inv2L = Fraction(1, 2) / Lv
    Paug = [
        [iv_add(P00, iv_const(inv2L * g0_0 * g0_0)), iv_add(P01, iv_const(inv2L * g0_0 * g0_1))],
        [iv_add(P01, iv_const(inv2L * g0_0 * g0_1)), iv_add(P11, iv_const(inv2L * g0_1 * g0_1))],
    ]
    z_iv = (Fraction(0, 1), Fraction(0, 1))
    paug_psd = iv_sym_2x2_pd(Paug) or (
        Paug[0][0] == z_iv and Paug[0][1] == z_iv and Paug[1][1][0] > 0
    )
    return (True, id_ok, paug_psd)


def build_composite_M(alpha, eta, p11, p12, p22, lh, lf, l_val=Fraction(1, 1), L_val=Fraction(1, 1)):
    """Builds exact 4x4 symmetric matrix M = -(U_comp + B1^T P B1 - B0^T P B0 + lh*Ch + lf*Cf)
    for composite convex-prox iPiano (beta = 0) in basis [D0, D1, v0, wh].
    """
    a = as_frac(alpha)
    e = as_frac(eta)
    fp11 = as_frac(p11)
    fp12 = as_frac(p12)
    fp22 = as_frac(p22)
    flh = as_frac(lh)
    flf = as_frac(lf)
    lv = as_frac(l_val)
    Lv = as_frac(L_val)
    if Lv <= 0 or lv < 0 or lv > Lv:
        raise ValueError("require L > 0 and 0 <= l <= L")
    if e <= 0 or a < 0 or a >= 1:
        raise ValueError("require eta > 0 and 0 <= alpha < 1")
    if flh < 0 or flf < 0:
        raise ValueError("multipliers lh, lf must be nonnegative")

    D0 = [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]
    D1 = [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)]
    v0 = [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)]
    wh = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)]

    gs1 = [a / e, -Fraction(1, 1) / e, Fraction(0, 1), Fraction(0, 1)]
    v1 = [x + y for x, y in zip(wh, gs1, strict=True)]
    w = [x - Lv * y for x, y in zip(wh, D1, strict=True)]
    w2 = [x + lv * y for x, y in zip(wh, D1, strict=True)]
    sf = [x - y for x, y in zip(gs1, v0, strict=True)]

    U = outer_sym(gs1, D1)
    U = mat_add(U, outer_sym(D1, D1), Lv * Fraction(1, 2))
    U = mat_add(U, outer_sym(w, w), -Fraction(1, 2) / (Lv + lv))

    Ch = outer_sym(w2, D1)
    Ch = mat_add(Ch, outer_sym(w2, w2), -Fraction(1, 1) / (Lv + lv))

    Cf = outer_sym(sf, D1)

    B0P = mat_add(outer_sym(D0, D0), outer_sym(D0, v0), Fraction(0, 1))
    B0P = [[fp11 * B0P[i][j] for j in range(4)] for i in range(4)]
    B0P = mat_add(B0P, outer_sym(D0, v0), Fraction(2, 1) * fp12)
    B0P = mat_add(B0P, outer_sym(v0, v0), fp22)

    B1P = [[fp11 * outer_sym(D1, D1)[i][j] for j in range(4)] for i in range(4)]
    B1P = mat_add(B1P, outer_sym(D1, v1), Fraction(2, 1) * fp12)
    B1P = mat_add(B1P, outer_sym(v1, v1), fp22)

    tot = mat_add(U, B1P, Fraction(1, 1))
    tot = mat_add(tot, B0P, -Fraction(1, 1))
    tot = mat_add(tot, Ch, flh)
    tot = mat_add(tot, Cf, flf)
    M = [[-val for val in row] for row in tot]
    P = [[fp11, fp12], [fp12, fp22]]
    return (P, M)


def eval_N5_params(alpha, eta):
    """Explicit Theorem 3 N5 rational parameters for L = l = 1."""
    a = as_frac(alpha)
    e = as_frac(eta)
    if a <= 0 or a >= 1 or e <= 0:
        raise ValueError("require 0 < alpha < 1 and eta > 0")
    lh = ((Fraction(1, 1) - a) ** 4) * Fraction(1, 4)
    ch = (Fraction(1, 1) + Fraction(2, 1) * lh) * Fraction(1, 4)
    p22 = (Fraction(1, 1) - a * a) * Fraction(1, 4)
    p12 = -a * (Fraction(3, 1) - a) / (Fraction(4, 1) * (Fraction(1, 1) + Fraction(3, 1) * a))
    lf = Fraction(2, 1) * (Fraction(1, 1) - a) * p22 / e - Fraction(2, 1) * p12
    A00 = -p22 * (a / e) * (a / e) - p12 * p12 / p22
    A01 = (
        -Fraction(1, 2) * (Fraction(1, 1) + lf) * (a / e)
        - p12 * (a / e)
        + p22 * (a / (e * e))
        - p12 * lf / (Fraction(2, 1) * p22)
    )
    A11 = (
        (Fraction(1, 1) + lf) / e
        - Fraction(1, 4)
        - lh * Fraction(1, 2)
        + Fraction(2, 1) * p12 / e
        - p22 / (e * e)
        - lf * lf / (Fraction(4, 1) * p22)
    )
    w0 = -p22 * (a / e)
    w1 = -Fraction(1, 4) - p12 + p22 / e
    dw = ch - p22
    A00 -= w0 * w0 / dw
    A01 -= w0 * w1 / dw
    A11 -= w1 * w1 / dw
    p11 = (A11 - A00) * Fraction(1, 2)
    c1 = p11 * p22 - p12 * p12
    c2 = (A00 + A11) * Fraction(1, 2) - A01
    c3 = (A00 + A11) * Fraction(1, 2) + A01
    return (p11, p12, p22, lh, lf, c1, c2, c3)


def ipalm_block_matrix(alpha, beta, eta, l_val, L_val, c_val, theta=Fraction(1, 1)):
    """Exact 2x2 theta-interpolated block-separable energy decrease matrix in (||Delta_+||, ||Delta||)."""
    a = as_frac(alpha)
    b = as_frac(beta)
    e = as_frac(eta)
    lv = as_frac(l_val)
    Lv = as_frac(L_val)
    cv = as_frac(c_val)
    th = as_frac(theta)
    if Lv <= 0 or lv < 0 or lv > Lv:
        raise ValueError("require L > 0 and 0 <= l <= L")
    if e <= 0:
        raise ValueError("require eta > 0")
    if cv not in (Fraction(1, 1), Fraction(1, 2)):
        raise ValueError("c_val must be 1 (convex f) or 1/2 (nonconvex f)")
    if th < 0 or th > 1:
        raise ValueError("theta must lie in [0, 1]")
    delta_star = cv / e - Lv * Fraction(1, 2) + th * (Lv + lv) * Fraction(1, 2) * b * b
    m00 = cv / e - Lv * Fraction(1, 2) - delta_star * Fraction(1, 2)
    m11 = delta_star * Fraction(1, 2) - th * (Lv + lv) * Fraction(1, 2) * b * b
    cross = abs(a / e - th * Lv * b) + (Fraction(1, 1) - th) * Lv * abs(b)
    m01 = -Fraction(1, 2) * cross
    return (delta_star, [[m00, m01], [m01, m11]])


def ipalm_t_block(alpha, beta, c_val, r_val):
    """Exact three-branch non-overlapping formula (18b) for Theorem 4 (division-by-zero-free)."""
    a = as_frac(alpha)
    b = as_frac(beta)
    cv = as_frac(c_val)
    rv = as_frac(r_val)
    if cv not in (Fraction(1, 1), Fraction(1, 2)):
        raise ValueError("c_val must be 1 or 1/2")
    if rv < 0 or rv > 1:
        raise ValueError("require 0 <= r <= 1")
    if a < 0 or a >= cv:
        raise ValueError("require 0 <= alpha < c")
    if b < 0:
        raise ValueError("require beta >= 0")
    b_cut = Fraction(4, 1) / (Fraction(1, 1) + rv)
    if b >= b_cut:
        return Fraction(2, 1) * (cv - a) / (Fraction(1, 1) + Fraction(2, 1) * b)
    if Fraction(2, 1) * cv * b <= a * (Fraction(1, 1) + (Fraction(1, 1) + rv) * b * b):
        denom = Fraction(1, 1) - Fraction(2, 1) * b + (Fraction(1, 1) + rv) * b * b
        if denom <= 0:
            raise ZeroDivisionError("unexpected non-positive denominator in Branch 1")
        return Fraction(2, 1) * (cv - a) / denom
    return (Fraction(2, 1) * cv + a * (Fraction(2, 1) - (Fraction(1, 1) + rv) * b)) / (
        Fraction(1, 1) + Fraction(2, 1) * b
    )


def verify_pgon_12_qsqrt3(alpha, beta, eta, l_val, L_val):
    """Verifies ALL 12*12 = 144 pairwise F_{-l, L} interpolation inequalities on the
    regular 12-gon in R^2 using EXACT Q(sqrt(3)) arithmetic (zero floats!).
    """
    a = as_frac(alpha)
    b = as_frac(beta)
    e = as_frac(eta)
    lv = as_frac(l_val)
    Lv = as_frac(L_val)
    if Lv <= 0 or lv < 0 or lv > Lv or e <= 0 or a < 0 or a >= 1:
        raise ValueError("invalid parameters for 12-gon check")
    # Exact (cos(k*pi/6), sin(k*pi/6)) in Q(sqrt(3)) for k = 0..11
    z0 = qext_make(0, 0, 3)
    one = qext_make(1, 0, 3)
    half = qext_make(Fraction(1, 2), 0, 3)
    s3_2 = qext_make(0, Fraction(1, 2), 3)
    neg = lambda q: qext_scale(q, -1)
    pts = [
        (one, z0),
        (s3_2, half),
        (half, s3_2),
        (z0, one),
        (neg(half), s3_2),
        (neg(s3_2), half),
        (neg(one), z0),
        (neg(s3_2), neg(half)),
        (neg(half), neg(s3_2)),
        (z0, neg(one)),
        (half, neg(s3_2)),
        (s3_2, neg(half)),
    ]
    def vadd(u, v): return (qext_add(u[0], v[0]), qext_add(u[1], v[1]))
    def vsub(u, v): return (qext_sub(u[0], v[0]), qext_sub(u[1], v[1]))
    def vscl(u, s): return (qext_scale(u[0], s), qext_scale(u[1], s))
    def vdot(u, v): return qext_add(qext_mul(u[0], v[0]), qext_mul(u[1], v[1]))

    zs = []
    gs = []
    for k in range(12):
        xk = pts[k]
        xkm1 = pts[(k - 1) % 12]
        xkp1 = pts[(k + 1) % 12]
        zk = vsub(vscl(xk, Fraction(1, 1) + b), vscl(xkm1, b))
        gk = vscl(vsub(vsub(vscl(xk, Fraction(1, 1) + a), vscl(xkm1, a)), xkp1), Fraction(1, 1) / e)
        zs.append(zk)
        gs.append(gk)

    inv2M = Fraction(1, 2) / (Lv + lv)
    all_ok = True
    nonzero_grad = qext_sign(vdot(gs[0], gs[0])) > 0
    for k in range(12):
        for j in range(12):
            dz = vsub(zs[j], zs[k])
            dg = vsub(gs[j], gs[k])
            w = vadd(dg, vscl(dz, lv))
            # LHS - RHS = -<g_k, dz> + (l/2)||dz||^2 - 1/(2(L+l))||w||^2 >= 0
            t1 = qext_scale(vdot(gs[k], dz), -1)
            t2 = qext_scale(vdot(dz, dz), lv * Fraction(1, 2))
            t3 = qext_scale(vdot(w, w), -inv2M)
            val = qext_add(qext_add(t1, t2), t3)
            if qext_sign(val) < 0:
                all_ok = False
    return (all_ok, nonzero_grad)


# ===========================================================================
# SECTION 0: FAIL-CLOSED HELPER NEGATIVE CONTROLS
# ===========================================================================

def run_section_0():
    print("Section 0: Fail-closed helper negative controls...")
    # as_frac rejects bool, str, None, object
    expect_error(lambda: as_frac(True), TypeError, "as_frac rejects True")
    expect_error(lambda: as_frac(False), TypeError, "as_frac rejects False")
    expect_error(lambda: as_frac(object()), TypeError, "as_frac rejects arbitrary object")
    expect_error(lambda: as_frac("1/2"), TypeError, "as_frac rejects str")
    expect_error(lambda: as_frac(None), TypeError, "as_frac rejects None")

    # fdiv rejects zero denominator and bad types
    expect_error(lambda: fdiv(1, 0), ZeroDivisionError, "fdiv rejects zero denominator")
    expect_error(lambda: fdiv(True, 2), TypeError, "fdiv rejects bool numerator")
    expect_error(lambda: fdiv(1, "2"), TypeError, "fdiv rejects str denominator")

    # check_interval rejects wrong tuple lengths, non-tuples, reversed intervals, bad elements
    expect_error(lambda: check_interval((Fraction(0, 1),)), TypeError, "check_interval rejects 1-tuple")
    expect_error(lambda: check_interval((Fraction(0, 1), Fraction(1, 1), Fraction(2, 1))), TypeError, "check_interval rejects 3-tuple")
    expect_error(lambda: check_interval([Fraction(0, 1), Fraction(1, 1)]), TypeError, "check_interval rejects list")
    expect_error(lambda: check_interval((Fraction(2, 1), Fraction(1, 1))), ValueError, "check_interval rejects reversed interval")
    expect_error(lambda: check_interval((False, Fraction(1, 1))), TypeError, "check_interval rejects bool endpoint")

    # iv_sqrt_frac & iv_sqrt reject negative radicands, bad prec_bits
    expect_error(lambda: iv_sqrt_frac(-1), ValueError, "iv_sqrt_frac rejects negative radicand")
    expect_error(lambda: iv_sqrt_frac(2, prec_bits=0), ValueError, "iv_sqrt_frac rejects prec_bits=0")
    expect_error(lambda: iv_sqrt_frac(2, prec_bits=True), ValueError, "iv_sqrt_frac rejects bool prec_bits")
    expect_error(lambda: iv_sqrt((Fraction(-1, 2), Fraction(1, 2))), ValueError, "iv_sqrt rejects negative lower bound")

    # ldlt_exact rejects ragged, non-symmetric, non-bool strict_pd, empty, bad entries
    expect_error(lambda: ldlt_exact([]), TypeError, "ldlt_exact rejects empty matrix")
    expect_error(lambda: ldlt_exact([[1, 2], [1]]), ValueError, "ldlt_exact rejects ragged matrix")
    expect_error(lambda: ldlt_exact([[1, 2], [3, 4]]), ValueError, "ldlt_exact rejects non-symmetric matrix")
    expect_error(lambda: ldlt_exact([[1]], strict_pd=1), TypeError, "ldlt_exact rejects int strict_pd")
    expect_error(lambda: ldlt_exact([["1"]]), TypeError, "ldlt_exact rejects str entry")
    # Negative control: indefinite symmetric matrix must return False
    ok_indef, _ = ldlt_exact([[1, 2], [2, 1]], strict_pd=False)
    check(not ok_indef, "ldlt_exact rejects indefinite matrix")
    ok_zero_pd, _ = ldlt_exact([[1, 1], [1, 1]], strict_pd=True)
    check(not ok_zero_pd, "ldlt_exact(strict_pd=True) rejects rank-1 singular PSD matrix")

    # qext rejects square radicand, d < 2, mismatched radicands, bool
    expect_error(lambda: qext_make(1, 1, 4), ValueError, "qext_make rejects square d=4")
    expect_error(lambda: qext_make(1, 1, 1), ValueError, "qext_make rejects d=1")
    expect_error(lambda: qext_make(1, 1, True), ValueError, "qext_make rejects bool d")
    expect_error(lambda: qext_add(qext_make(1, 1, 2), qext_make(1, 1, 3)), ValueError, "qext_add rejects mismatched d")
    expect_error(lambda: qext_check((1, 2)), TypeError, "qext_check rejects 2-tuple")

    # Problem builders reject invalid parameter domains
    expect_error(lambda: build_unconstrained_U(1, 0, 1, 1, 1), ValueError, "build_unconstrained_U rejects alpha=1")
    expect_error(lambda: build_unconstrained_U(0, 0, 0, 1, 1), ValueError, "build_unconstrained_U rejects eta=0")
    expect_error(lambda: build_unconstrained_U(0, 0, 1, 2, 1), ValueError, "build_unconstrained_U rejects l > L")
    expect_error(lambda: build_composite_M(Fraction(1, 2), 1, 1, 0, 1, -1, 0), ValueError, "build_composite_M rejects lh < 0")
    expect_error(lambda: ipalm_block_matrix(0, 0, 1, 1, 1, Fraction(1, 3)), ValueError, "ipalm_block_matrix rejects c != 1, 1/2")
    expect_error(lambda: ipalm_block_matrix(0, 0, 1, 1, 1, Fraction(1, 1), theta=Fraction(3, 2)), ValueError, "ipalm_block_matrix rejects theta > 1")
    expect_error(lambda: fejer_riesz_interval_verify(0, 0, 1, 1, 1, Fraction(1, 100), prec_bits=0), ValueError, "fejer_riesz_interval_verify rejects prec_bits=0")
    # Negative controls for strict positivity in fejer_riesz_interval_verify:
    # (1) Q - rho == 0 identically at (0, 0, 1, 1, 1, 3/4) must be rejected
    check(
        fejer_riesz_interval_verify(0, 0, 1, 1, 1, Fraction(3, 4)) == (False, False, False),
        "fejer_riesz_interval_verify rejects identically zero Q - rho at (0,0,1,1,1,3/4)",
    )
    # (2) Exact interior-vertex zero minimum Q(c*) - rho == 0 must be rejected
    q0_t, q1_t, q2_t = build_scaled_Q_coeffs(Fraction(1, 4), Fraction(0, 1), Fraction(2, 1), Fraction(1, 1), Fraction(1, 1))
    sc_t = Fraction(2, 1) * Fraction(2, 1) * Fraction(2, 1) * Fraction(2, 1)
    rho_tan = (q0_t - (q1_t * q1_t) / (Fraction(4, 1) * q2_t)) / sc_t
    check(
        fejer_riesz_interval_verify(Fraction(1, 4), 0, Fraction(2, 1), 1, 1, rho_tan) == (False, False, False),
        "fejer_riesz_interval_verify rejects interior-vertex zero minimum Q(c*) - rho == 0",
    )
    expect_error(lambda: ipalm_t_block(Fraction(1, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1)), ValueError, "ipalm_t_block rejects alpha >= c")
    expect_error(lambda: ipalm_t_block(Fraction(0, 1), Fraction(-1, 2), Fraction(1, 1), Fraction(1, 1)), ValueError, "ipalm_t_block rejects beta < 0")
    expect_error(lambda: ipalm_t_block(Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(2, 1)), ValueError, "ipalm_t_block rejects r > 1")
    expect_error(lambda: eval_N5_params(0, 1), ValueError, "eval_N5_params rejects alpha=0")
    expect_error(lambda: eval_N5_params(1, 1), ValueError, "eval_N5_params rejects alpha=1")
    expect_error(lambda: poly_check([]), TypeError, "poly_check rejects empty poly")


# ===========================================================================
# SECTION 1: LEMMAS 1, 2, AND 3 VERIFICATION
# ===========================================================================

def run_section_1():
    print("Section 1: Lemmas 1, 2, and 3 (interpolation, available storage, Fejer-Riesz)...")
    # Lemma 1 algebraic equivalence of both forms of eq. (4)
    for Lv, lv, gu, gv, d in [
        (Fraction(1, 1), Fraction(1, 1), Fraction(3, 5), Fraction(-2, 7), Fraction(4, 3)),
        (Fraction(3, 1), Fraction(1, 2), Fraction(-7, 4), Fraction(5, 6), Fraction(-9, 5)),
        (Fraction(2, 1), Fraction(0, 1), Fraction(1, 3), Fraction(4, 9), Fraction(7, 2)),
    ]:
        rhs1 = gu * d + Lv * Fraction(1, 2) * d * d - Fraction(1, 2) / (Lv + lv) * ((gv - gu - Lv * d) ** 2)
        rhs2 = gv * d + lv * Fraction(1, 2) * d * d - Fraction(1, 2) / (Lv + lv) * ((gv - gu + lv * d) ** 2)
        check(rhs1 == rhs2, f"Lemma 1 eq.(4) equivalence at L={Lv}, l={lv}")

    # Lemma 2 Jury stability checks across (alpha, beta >= 0, 0 < t < 2(1+alpha)/(1+2*beta))
    for a_num in (0, 1, 3, 5, 8, 9):
        a = Fraction(a_num, 10)
        for b_num in (0, 2, 5, 10):
            b = Fraction(b_num, 10)
            t_lim = Fraction(2, 1) * (Fraction(1, 1) + a) / (Fraction(1, 1) + Fraction(2, 1) * b)
            for frac in (Fraction(1, 4), Fraction(3, 4), Fraction(99, 100)):
                t = frac * t_lim
                T = Fraction(1, 1) + a - t * (Fraction(1, 1) + b)
                D = a - t * b
                check(Fraction(1, 1) - T + D > 0, f"Lemma 2 Jury 1-T+D>0 at a={a},b={b},t={t}")
                check(Fraction(1, 1) + T + D > 0, f"Lemma 2 Jury 1+T+D>0 at a={a},b={b},t={t}")
                check(Fraction(1, 1) - D > 0, f"Lemma 2 Jury 1-D>0 at a={a},b={b},t={t}")
                check(Fraction(1, 1) + D > 0, f"Lemma 2 Jury 1+D>0 at a={a},b={b},t={t}")

    # Verify exact closed-form formulas (8)-(10) match direct 3x3 Gram matrix extraction!
    for a, b, t, r in [
        (Fraction(1, 3), Fraction(1, 3), Fraction(3, 2), Fraction(1, 1)),
        (Fraction(2, 5), Fraction(4, 5), Fraction(6, 5), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(0, 1), Fraction(7, 4), Fraction(1, 1)),
        (Fraction(4, 5), Fraction(0, 1), Fraction(3, 4), Fraction(1, 3)),
        (Fraction(3, 4), Fraction(3, 4), Fraction(9, 10), Fraction(0, 1)),
    ]:
        q0, q1, q2 = build_scaled_Q_coeffs(a, b, t, r, Fraction(1, 1))
        q2_exp = Fraction(4, 1) * (a - b * t)
        Qp1_exp = t * (Fraction(2, 1) * (Fraction(1, 1) + r) * (Fraction(1, 1) - a) - r * t)
        Qm1_exp = (Fraction(2, 1) * (Fraction(1, 1) + a) - t * (Fraction(1, 1) + Fraction(2, 1) * b)) * (
            Fraction(2, 1) * (Fraction(1, 1) + a) + r * t * (Fraction(1, 1) + Fraction(2, 1) * b)
        )
        check(q2 == q2_exp, f"eq.(8) q2 exact at a={a},b={b},t={t},r={r}")
        check(q0 + q1 + q2 == Qp1_exp, f"eq.(9) Q(+1) exact at a={a},b={b},t={t},r={r}")
        check(q0 - q1 + q2 == Qm1_exp, f"eq.(9) Q(-1) exact at a={a},b={b},t={t},r={r}")

    # Lemma 3 boundary case q2 > q0 == 0 (e.g. Q(c) = c^2): 4*q0*q2 >= q1^2 and S^2 >= q2 hold with equality
    q0_b, q1_b, q2_b = Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)
    Qp1_b = q0_b + q1_b + q2_b
    Qm1_b = q0_b - q1_b + q2_b
    check(q2_b > q0_b and q0_b == 0 and Qp1_b == 1 and Qm1_b == 1, "Lemma 3 admissible Q(c)=c^2 has q2 > q0 == 0")
    check(Fraction(4, 1) * q0_b * q2_b >= q1_b * q1_b, "Lemma 3 Q(c)=c^2 satisfies 4*q0*q2 >= q1^2")
    S_b = (Fraction(1, 1) + Fraction(1, 1)) * Fraction(1, 2)
    check(S_b * S_b >= q2_b, "Lemma 3 Q(c)=c^2 satisfies S^2 >= q2 with r0=r2=1/2, r1=0")


# ===========================================================================
# SECTION 2: THEOREMS 1 AND 2 (UNCONSTRAINED PGE, OVER-EXTRAP, HEAVY BALL)
# ===========================================================================

def run_section_2():
    print("Section 2: Theorems 1 and 2 (exact unconstrained PGE & Heavy Ball frontiers)...")
    # Theorem 1 Case 2 derivative identity Q'(+1) < 0 across beta >= alpha > 0, 0 < t < alpha/beta
    for a in (Fraction(1, 10), Fraction(1, 3), Fraction(1, 2), Fraction(4, 5), Fraction(9, 10)):
        for b in (a, a + Fraction(1, 4), a + Fraction(1, 1)):
            for r in (Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)):
                for frac in (Fraction(1, 5), Fraction(1, 2), Fraction(9, 10)):
                    t = frac * (a / b)
                    q0, q1, q2 = build_scaled_Q_coeffs(a, b, t, r, Fraction(1, 1))
                    qp1 = Fraction(2, 1) * q2 + q1
                    qp1_formula = (
                        -Fraction(2, 1) * ((Fraction(1, 1) - a) ** 2)
                        + Fraction(2, 1) * (Fraction(1, 1) - Fraction(3, 1) * b + a * b - r * (a + b + a * b)) * t
                        + Fraction(2, 1) * r * b * (Fraction(1, 1) + b) * t * t
                    )
                    check(qp1 == qp1_formula, f"Thm 1 Q'(+1) identity at a={a},b={b},r={r},t={t}")
                    check(qp1 < 0, f"Thm 1 Case 2 Q'(+1) < 0 at a={a},b={b},r={r},t={t}")

    # Theorem 1 certified Fejer-Riesz + Available-Storage verification for PGE (beta=alpha) and beta > alpha
    thm1_cases = [
        # (alpha, beta, eta, l, L, rho)
        # PGE r=1: breaking Wen-Chen-Pong 1/sqrt(2) ~ 0.7071 at eta = 1/L all the way to 3/4 = 0.75!
        (Fraction(11, 15), Fraction(11, 15), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 100)),
        (Fraction(37, 50), Fraction(37, 50), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 200)),
        # PGE r=1 near 2-cycle branch and saw-tooth branch
        (Fraction(1, 5), Fraction(1, 5), Fraction(17, 10), Fraction(1, 1), Fraction(1, 1), Fraction(1, 200)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(149, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 200)),
        (Fraction(3, 5), Fraction(3, 5), Fraction(29, 20), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
        (Fraction(7, 10), Fraction(7, 10), Fraction(119, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
        (Fraction(4, 5), Fraction(4, 5), Fraction(79, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
        (Fraction(9, 10), Fraction(9, 10), Fraction(39, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
        # PGE r=1/2 and r=0 (convex)
        (Fraction(4, 5), Fraction(4, 5), Fraction(119, 100), Fraction(1, 2), Fraction(1, 1), Fraction(1, 5000)),
        (Fraction(9, 10), Fraction(9, 10), Fraction(59, 100), Fraction(1, 2), Fraction(1, 1), Fraction(1, 500)),
        (Fraction(4, 5), Fraction(4, 5), Fraction(137, 100), Fraction(0, 1), Fraction(1, 1), Fraction(1, 500)),
        # Over-extrapolated beta > alpha
        (Fraction(1, 5), Fraction(1, 2), Fraction(119, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
        (Fraction(1, 2), Fraction(4, 5), Fraction(115, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
        (Fraction(7, 10), Fraction(9, 10), Fraction(119, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),
    ]
    for a, b, e, lv, Lv, rho in thm1_cases:
        ok_q, ok_id, ok_paug = fejer_riesz_interval_verify(a, b, e, lv, Lv, rho)
        check(ok_q and ok_id and ok_paug, f"Thm 1 Fejer-Riesz + Paug>0 at a={a},b={b},e={e},l={lv}")

    # Verify alpha = 11/15 > 1/sqrt(2) strictly by exact squaring: 2 * 11^2 = 242 > 225 = 15^2!
    check(2 * 11 * 11 > 15 * 15, "Thm 1 breaks WCP: (11/15)^2 = 121/225 > 1/2")
    check(2 * 37 * 37 > 50 * 50, "Thm 1 breaks WCP: (37/50)^2 = 1369/2500 > 1/2")

    # Theorem 1 quadratic branch vs polygon converse witness at (alpha, beta, r, t) = (0, 0, 1, 21/10):
    # Q_tilde(c) = 179/100 + (11/5)*c >= 69/100 > 0 on [-1/2, 1] (all P>=3 regular polygons),
    # while 1D quadratic with L' = 20/21 in (0, 1) executes an exact bounded 2-cycle!
    q0_qp, q1_qp, q2_qp = build_scaled_Q_coeffs(Fraction(0, 1), Fraction(0, 1), Fraction(21, 10), Fraction(1, 1), Fraction(1, 1))
    check(q0_qp == Fraction(179, 100) and q1_qp == Fraction(11, 5) and q2_qp == 0, "Thm 1 (0,0,1,21/10): Q_tilde(c) == 179/100 + (11/5)c")
    check(q0_qp - q1_qp * Fraction(1, 2) == Fraction(69, 100) and q0_qp - q1_qp * Fraction(1, 2) > 0, "Thm 1 (0,0,1,21/10): Q_tilde(c) >= 69/100 > 0 for all P>=3 polygon cosines")
    L_prime = Fraction(2, 1) / Fraction(21, 10)
    check(0 < L_prime < 1 and Fraction(1, 1) - Fraction(21, 10) * L_prime == Fraction(-1, 1), "Thm 1 (0,0,1,21/10): L'=20/21 in (0,1) gives exact bounded 2-cycle")

    # Theorem 5(c) exact polygon identity: 2*eta^2*(L+l)*sin(th/2)*(A*sin(th/2) - |v|*cos(th/2)) == -(1-c)*Q_tilde(c)
    for a_p, r_p, t_p, c_p in (
        (Fraction(0, 1), Fraction(1, 1), Fraction(21, 10), Fraction(-1, 2)),
        (Fraction(1, 5), Fraction(1, 1), Fraction(59, 25), Fraction(0, 1)),
        (Fraction(3, 10), Fraction(1, 2), Fraction(7, 4), Fraction(1, 2)),
        (Fraction(4, 5), Fraction(0, 1), Fraction(11, 10), Fraction(-1, 3)),
    ):
        u_p = (Fraction(1, 1) + a_p) * (Fraction(1, 1) - c_p) / t_p
        v_sq_p = ((Fraction(1, 1) - a_p) ** 2) * (Fraction(1, 1) - c_p * c_p) / (t_p * t_p)
        A_p = u_p + r_p - ((u_p + r_p) ** 2 + v_sq_p) / (Fraction(1, 1) + r_p)
        lhs_poly = t_p * t_p * (Fraction(1, 1) + r_p) * (
            (Fraction(1, 1) - c_p) * A_p - (Fraction(1, 1) - a_p) * (Fraction(1, 1) - c_p * c_p) / t_p
        )
        q0_p, q1_p, q2_p = build_scaled_Q_coeffs(a_p, Fraction(0, 1), t_p, r_p, Fraction(1, 1))
        rhs_poly = -(Fraction(1, 1) - c_p) * (q0_p + q1_p * c_p + q2_p * c_p * c_p)
        check(lhs_poly == rhs_poly, f"Thm 5(c) polygon identity -(1-c)*Q_tilde(c) exact at a={a_p},r={r_p},t={t_p},c={c_p}")
    check(
        -(Fraction(1, 1) - Fraction(-1, 2)) * Fraction(69, 100) == Fraction(-207, 200),
        "Thm 5(c) P=3 example at (0,0,1,21/10): -(1-(-1/2))*Q_tilde(-1/2) == -207/200",
    )

    # Theorem 1 exact phase-transition check: alpha_crit(r) = (1 + sqrt(9 + 8*r)) / (4*(1+r))
    # satisfies 2*(1+r)*a^2 - a - 1 == 0 and r*(1+a) == (1+r)*(1-a)*(1+2*a) in Q(sqrt(d))
    for r_val, a_qext, label in (
        (Fraction(1, 1), qext_make(Fraction(1, 8), Fraction(1, 8), 17), "r=1 (1+sqrt(17))/8"),
        (Fraction(1, 2), qext_make(Fraction(1, 6), Fraction(1, 6), 13), "r=1/2 (1+sqrt(13))/6"),
        (Fraction(1, 3), qext_make(Fraction(3, 16), Fraction(1, 16), 105), "r=1/3 (3+sqrt(105))/16"),
    ):
        one_q = qext_make(Fraction(1, 1), Fraction(0, 1), a_qext[2])
        a2 = qext_mul(a_qext, a_qext)
        poly_val = qext_sub(qext_sub(qext_scale(a2, Fraction(2, 1) * (Fraction(1, 1) + r_val)), a_qext), one_q)
        check(qext_sign(poly_val) == 0, f"Thm 1 alpha_crit quadratic 2(1+r)a^2 - a - 1 == 0 at {label}")
        lhs_br = qext_scale(qext_add(one_q, a_qext), r_val)
        rhs_br = qext_scale(
            qext_mul(qext_sub(one_q, a_qext), qext_add(one_q, qext_scale(a_qext, Fraction(2, 1)))),
            Fraction(1, 1) + r_val,
        )
        check(qext_sign(qext_sub(lhs_br, rhs_br)) == 0, f"Thm 1 branch equality at alpha_crit {label}")

    # Theorem 2: Exact discriminant identity (12) and algebraic values of t_HB*(alpha; r)
    for a, t, r in [
        (Fraction(1, 5), Fraction(11, 5), Fraction(1, 1)),
        (Fraction(1, 2), Fraction(7, 4), Fraction(1, 1)),
        (Fraction(3, 5), Fraction(3, 2), Fraction(1, 2)),
        (Fraction(4, 5), Fraction(4, 5), Fraction(0, 1)),
    ]:
        q0, q1, q2 = build_scaled_Q_coeffs(a, Fraction(0, 1), t, r, Fraction(1, 1))
        disc_actual = (Fraction(4, 1) * q2 * q0 - q1 * q1) * Fraction(1, 4)
        B = (Fraction(1, 1) - a) * (Fraction(1, 1) + Fraction(3, 1) * (Fraction(1, 1) + r) * a + r * a * a)
        disc_formula = -((Fraction(1, 1) + r * a) ** 2) * t * t + Fraction(2, 1) * B * t - ((Fraction(1, 1) - a) ** 4)
        check(disc_actual == disc_formula, f"Thm 2 eq.(12) discriminant exact at a={a},t={t},r={r}")

    # Exact verification of t_HB*(1/5; 1) = (56 + 16*sqrt(10))/45 > 236/100 and t_HB*(9/40; 1) > 237/100!
    # At a=1/5, r=1: (56 + 16*sqrt(10))/45 > 59/25 <==> 16*sqrt(10) > 45*59/25 - 56 = 531/5 - 56 = 251/5
    # <==> (80)^2 * 10 = 64000 > 251^2 = 63001!
    check(80 * 80 * 10 > 251 * 251, "Thm 2 exact algebraic check: t_HB*(1/5; 1) > 59/25 = 2.36")
    # At a=9/40, r=1: check discriminant D(237/100) > 0 strictly!
    q0_pk, q1_pk, q2_pk = build_scaled_Q_coeffs(Fraction(9, 40), Fraction(0, 1), Fraction(237, 100), Fraction(1, 1), Fraction(1, 1))
    check(Fraction(4, 1) * q2_pk * q0_pk - q1_pk * q1_pk > 0, "Thm 2 super-2/L peak: D(237/100) > 0 at a=9/40, r=1")

    # Heavy Ball inter-polygon gap witness at (alpha, r) = (1/4, 1):
    # Q_tilde(-1/4) == 0 at t = 19/8 = 2.375, while at t = 119/50 = 2.38 both Q_tilde(-1/2) > 0
    # and Q_tilde(c) > 0 for all c >= 0 (since Q_tilde(0) > 0, q1 > 0, q2 > 0), proving gap > 0.005!
    q0_g1, q1_g1, q2_g1 = build_scaled_Q_coeffs(Fraction(1, 4), Fraction(0, 1), Fraction(19, 8), Fraction(1, 1), Fraction(1, 1))
    val_m14 = q2_g1 * Fraction(1, 16) - q1_g1 * Fraction(1, 4) + q0_g1
    check(val_m14 == 0, "Thm 2 gap witness: Q_tilde(-1/4) == 0 at a=1/4, r=1, t=19/8")
    q0_g2, q1_g2, q2_g2 = build_scaled_Q_coeffs(Fraction(1, 4), Fraction(0, 1), Fraction(119, 50), Fraction(1, 1), Fraction(1, 1))
    val_m12 = q2_g2 * Fraction(1, 4) - q1_g2 * Fraction(1, 2) + q0_g2
    check(val_m12 > 0 and q0_g2 > 0 and q1_g2 > 0 and q2_g2 > 0, "Thm 2 gap witness: all P>=3 polygons > 119/50 at a=1/4, r=1 (gap > 1/200)")

    # Theorem 2 certified Fejer-Riesz + Available-Storage verification for Heavy Ball (beta=0)
    thm2_cases = [
        # (alpha, eta, l, L, rho)
        (Fraction(1, 10), Fraction(109, 50), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),    # 2.18 > 2 (2-cycle regime!)
        (Fraction(3, 20), Fraction(229, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 500)),   # 2.29 > 2 (near alpha_0(1)=0.1547!)
        (Fraction(1, 5), Fraction(59, 25), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)),    # 2.36 > 2!
        (Fraction(9, 40), Fraction(237, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)), # 2.37 > 2!
        (Fraction(3, 10), Fraction(233, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)), # 2.33 > 2!
        (Fraction(2, 5), Fraction(214, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)),  # 2.14 > 2!
        (Fraction(1, 2), Fraction(187, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)),  # 1.87 vs Ochs 1.00!
        (Fraction(4, 5), Fraction(79, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)),   # 0.79 vs Ochs 0.40!
        (Fraction(9, 10), Fraction(398, 1000), Fraction(1, 1), Fraction(1, 1), Fraction(1, 10000)),
        # r = 0 (convex) super-2/L check
        (Fraction(1, 2), Fraction(247, 100), Fraction(0, 1), Fraction(1, 1), Fraction(1, 10000)),
    ]
    for a, e, lv, Lv, rho in thm2_cases:
        ok_q, ok_id, ok_paug = fejer_riesz_interval_verify(a, Fraction(0, 1), e, lv, Lv, rho)
        check(ok_q and ok_id and ok_paug, f"Thm 2 HB Fejer-Riesz + Paug>0 at a={a},e={e},l={lv}")


# ===========================================================================
# SECTION 3: THEOREM 3 (FULL COMPOSITE CONVEX-PROX iPiano)
# ===========================================================================

def run_section_3():
    print("Section 3: Theorem 3 (composite convex-prox iPiano direct symbolic Bernstein + LDL^T)...")
    # Part 1: Direct exact symbolic bivariate polynomial construction of N_1, N_2, N_3 over Q[u, s_step]
    # (zero interpolation assumptions!), verifying exact degrees and Bernstein positivity on (0, +inf) x [0, 1].
    def bp_const(c):
        fc = as_frac(c)
        return {} if fc == 0 else {(0, 0): fc}

    def bp_add(p, q):
        res = dict(p)
        for k, v in q.items():
            nv = res.get(k, Fraction(0, 1)) + v
            if nv == 0:
                res.pop(k, None)
            else:
                res[k] = nv
        return res

    def bp_mul(p, q):
        res = {}
        for (du1, ds1), v1 in p.items():
            for (du2, ds2), v2 in q.items():
                k = (du1 + du2, ds1 + ds2)
                nv = res.get(k, Fraction(0, 1)) + v1 * v2
                if nv == 0:
                    res.pop(k, None)
                else:
                    res[k] = nv
        return res

    def bp_pow(p, e_int):
        res = bp_const(1)
        for _ in range(e_int):
            res = bp_mul(res, p)
        return res

    # Exact denominator basis factors: F0=2, F1=1+u, F2=1+2u, F3=1+4u, F4=2+(6+3s)u, F5=2u^2(1+u)^2+1
    F_fac = [
        {(0, 0): Fraction(2, 1)},
        {(0, 0): Fraction(1, 1), (1, 0): Fraction(1, 1)},
        {(0, 0): Fraction(1, 1), (1, 0): Fraction(2, 1)},
        {(0, 0): Fraction(1, 1), (1, 0): Fraction(4, 1)},
        {(0, 0): Fraction(2, 1), (1, 0): Fraction(6, 1), (1, 1): Fraction(3, 1)},
        {(0, 0): Fraction(1, 1), (2, 0): Fraction(2, 1), (3, 0): Fraction(4, 1), (4, 0): Fraction(2, 1)},
    ]

    def fr_add(x, y):
        nx, ex = x
        ny, ey = y
        em = tuple(max(a_e, b_e) for a_e, b_e in zip(ex, ey, strict=True))
        for i_f in range(6):
            if em[i_f] > ex[i_f]:
                nx = bp_mul(nx, bp_pow(F_fac[i_f], em[i_f] - ex[i_f]))
            if em[i_f] > ey[i_f]:
                ny = bp_mul(ny, bp_pow(F_fac[i_f], em[i_f] - ey[i_f]))
        return (bp_add(nx, ny), em)

    def fr_sub(x, y):
        return fr_add(x, ({k: -v for k, v in y[0].items()}, y[1]))

    def fr_mul(x, y):
        return (bp_mul(x[0], y[0]), tuple(a_e + b_e for a_e, b_e in zip(x[1], y[1], strict=True)))

    u_sym = {(1, 0): Fraction(1, 1)}
    U1 = F_fac[1]
    U2 = F_fac[2]
    U3 = {(0, 0): Fraction(1, 1), (1, 0): Fraction(3, 1)}
    one_r = (bp_const(1), (0, 0, 0, 0, 0, 0))
    two_r = (bp_const(2), (0, 0, 0, 0, 0, 0))
    half_r = (bp_const(1), (1, 0, 0, 0, 0, 0))
    neg_half_r = (bp_const(-1), (1, 0, 0, 0, 0, 0))
    quarter_r = (bp_const(1), (2, 0, 0, 0, 0, 0))
    neg_quarter_r = (bp_const(-1), (2, 0, 0, 0, 0, 0))
    zero_r = ({}, (0, 0, 0, 0, 0, 0))

    one_m_a_r = (bp_const(1), (0, 1, 0, 0, 0, 0))
    inv_e_r = (bp_mul(U1, U3), (0, 0, 0, 0, 1, 0))
    a_over_e_r = (bp_mul(u_sym, U3), (0, 0, 0, 0, 1, 0))
    lh_r = (bp_const(1), (2, 4, 0, 0, 0, 0))
    p22_r = (U2, (2, 2, 0, 0, 0, 0))
    inv_p22_r = (bp_mul(bp_const(4), bp_pow(U1, 2)), (0, 0, 1, 0, 0, 0))
    p12_r = (bp_mul({(1, 0): Fraction(-1, 1)}, {(0, 0): Fraction(3, 1), (1, 0): Fraction(2, 1)}), (2, 1, 0, 1, 0, 0))
    # Verify symbolically that ch - p22 == F5 / (8 * (1+u)^4)
    ch_r = fr_mul(fr_add(one_r, fr_mul(two_r, lh_r)), quarter_r)
    dw_actual = fr_sub(ch_r, p22_r)
    dw_expected = (F_fac[5], (3, 4, 0, 0, 0, 0))
    check(fr_sub(dw_actual, dw_expected)[0] == {}, "Thm 3 symbolic identity: ch - p22 == (2u^2(1+u)^2 + 1)/(8(1+u)^4)")
    inv_dw_r = (bp_mul(bp_const(8), bp_pow(U1, 4)), (0, 0, 0, 0, 0, 1))

    lf_r = fr_sub(fr_mul(fr_mul(fr_mul(two_r, one_m_a_r), p22_r), inv_e_r), fr_mul(two_r, p12_r))
    A00_r = fr_sub(fr_sub(zero_r, fr_mul(p22_r, fr_mul(a_over_e_r, a_over_e_r))), fr_mul(fr_mul(p12_r, p12_r), inv_p22_r))
    A01_r = fr_sub(
        fr_add(
            fr_sub(fr_mul(fr_mul(neg_half_r, fr_add(one_r, lf_r)), a_over_e_r), fr_mul(p12_r, a_over_e_r)),
            fr_mul(p22_r, fr_mul(a_over_e_r, inv_e_r)),
        ),
        fr_mul(fr_mul(fr_mul(p12_r, lf_r), half_r), inv_p22_r),
    )
    A11_r = fr_sub(
        fr_sub(
            fr_add(
                fr_sub(fr_sub(fr_mul(fr_add(one_r, lf_r), inv_e_r), quarter_r), fr_mul(lh_r, half_r)),
                fr_mul(fr_mul(two_r, p12_r), inv_e_r),
            ),
            fr_mul(p22_r, fr_mul(inv_e_r, inv_e_r)),
        ),
        fr_mul(fr_mul(fr_mul(lf_r, lf_r), quarter_r), inv_p22_r),
    )
    w0_r = fr_sub(zero_r, fr_mul(p22_r, a_over_e_r))
    w1_r = fr_add(fr_sub(neg_quarter_r, p12_r), fr_mul(p22_r, inv_e_r))
    A00_r = fr_sub(A00_r, fr_mul(fr_mul(w0_r, w0_r), inv_dw_r))
    A01_r = fr_sub(A01_r, fr_mul(fr_mul(w0_r, w1_r), inv_dw_r))
    A11_r = fr_sub(A11_r, fr_mul(fr_mul(w1_r, w1_r), inv_dw_r))
    p11_r = fr_mul(fr_sub(A11_r, A00_r), half_r)
    c_syms = (
        (0, "c1 (det P > 0)", fr_sub(fr_mul(p11_r, p22_r), fr_mul(p12_r, p12_r)), (8, 10, 1, 2, 2, 1), 19),
        (1, "c2 (S00 - A01 > 0)", fr_sub(fr_mul(fr_add(A00_r, A11_r), half_r), A01_r), (8, 8, 1, 2, 2, 1), 18),
        (2, "c3 (S00 + A01 > 0)", fr_add(fr_mul(fr_add(A00_r, A11_r), half_r), A01_r), (8, 8, 1, 2, 2, 1), 17),
    )

    def eval_N_us(u, s_val, idx):
        a = u / (Fraction(1, 1) + u)
        e = (Fraction(2, 1) + (Fraction(6, 1) + Fraction(3, 1) * s_val) * u) / (
            (Fraction(1, 1) + u) * (Fraction(1, 1) + Fraction(3, 1) * u)
        )
        res = eval_N5_params(a, e)
        c_val = res[5 + idx]  # c1, c2, c3
        D = (
            Fraction(256, 1)
            * ((Fraction(1, 1) + u) ** 8)
            * (Fraction(1, 1) + Fraction(2, 1) * u)
            * ((Fraction(1, 1) + Fraction(4, 1) * u) ** 2)
            * ((Fraction(2, 1) + (Fraction(6, 1) + Fraction(3, 1) * s_val) * u) ** 2)
            * (Fraction(2, 1) * u * u * ((Fraction(1, 1) + u) ** 2) + Fraction(1, 1))
        )
        if idx == 0:
            D *= (Fraction(1, 1) + u) ** 2
        return c_val * D

    for idx, label, (num_sym, ex_sym), d_exps, exp_deg_u in c_syms:
        # Multiply symbolically by D / (prod F_i^ex_i): only constant power of 2 can exceed target,
        # which is an exact scalar division by 2^(ex_sym[0] - d_exps[0]) checked for integrality.
        poly_N = dict(num_sym)
        for i_f in range(1, 6):
            check(ex_sym[i_f] <= d_exps[i_f], f"Thm 3 {label}: symbolic denominator factor F{i_f} divides D")
            if d_exps[i_f] > ex_sym[i_f]:
                poly_N = bp_mul(poly_N, bp_pow(F_fac[i_f], d_exps[i_f] - ex_sym[i_f]))
        if d_exps[0] >= ex_sym[0]:
            scale_2 = Fraction(2 ** (d_exps[0] - ex_sym[0]), 1)
        else:
            scale_2 = Fraction(1, 2 ** (ex_sym[0] - d_exps[0]))
        poly_N = {k: v * scale_2 for k, v in poly_N.items()}

        max_u = max(du for du, _ in poly_N)
        max_s = max(ds for _, ds in poly_N)
        check(max_s == 2 and max_u == exp_deg_u, f"Thm 3 {label}: exact symbolic degrees deg_u={exp_deg_u}, deg_s=2")
        check(all(v.denominator == 1 for v in poly_N.values()), f"Thm 3 {label}: symbolic numerator N_{idx+1} has integer coeffs")

        # Extract univariate coefficient polynomials a0(u) + a1(u)*s + a2(u)*s^2 and exact degree-2 Bernstein basis:
        # B0 = a0, B1 = a0 + a1/2, B2 = a0 + a1 + a2
        def extract_s_coeff(ds_val):
            return [poly_N.get((du, ds_val), Fraction(0, 1)) for du in range(max_u + 1)]

        a0 = extract_s_coeff(0)
        a1 = extract_s_coeff(1)
        a2 = extract_s_coeff(2)
        P0 = a0
        P1 = [a0[i] + a1[i] * Fraction(1, 2) for i in range(max_u + 1)]
        P2 = [a0[i] + a1[i] + a2[i] for i in range(max_u + 1)]

        # Cross-check exact symbolic Bernstein form against direct eval_N_us at multiple rational points
        for u_chk, s_chk in ((Fraction(1, 3), Fraction(0, 1)), (Fraction(7, 5), Fraction(1, 2)), (Fraction(25, 1), Fraction(1, 3))):
            om = Fraction(1, 1) - s_chk
            recon = (
                poly_eval(P0, u_chk) * om * om
                + Fraction(2, 1) * poly_eval(P1, u_chk) * s_chk * om
                + poly_eval(P2, u_chk) * s_chk * s_chk
            )
            direct = eval_N_us(u_chk, s_chk, idx)
            check(recon == direct, f"Thm 3 {label}: symbolic Bernstein matches eval_N5_params at u={u_chk}, s={s_chk}")

        if idx != 1:
            for b_lbl, poly in (("B0", P0), ("B1", P1), ("B2", P2)):
                all_int = all(c.denominator == 1 for c in poly)
                all_nonneg = all(c >= 0 for c in poly)
                has_pos = any(c > 0 for c in poly)
                check(all_int and all_nonneg and has_pos, f"Thm 3 {label} {b_lbl}: all-nonnegative integer coeffs")
        else:
            # B1, B2 have all-nonnegative integer coeffs; B0 splits cleanly at u = 1
            for b_lbl, poly in (("B1", P1), ("B2", P2)):
                check(
                    all(c.denominator == 1 and c >= 0 for c in poly) and any(c > 0 for c in poly),
                    f"Thm 3 {label} {b_lbl}: all-nonnegative integer coeffs",
                )
            P0_left = poly_mobius_01(P0)
            P0_right = poly_shift(P0, Fraction(1, 1))
            check(
                all(c.denominator == 1 and c >= 0 for c in P0_left) and any(c > 0 for c in P0_left),
                f"Thm 3 {label} B0 on u in (0, 1]: all-nonnegative integer coeffs",
            )
            check(
                all(c.denominator == 1 and c >= 0 for c in P0_right) and P0_right[0] == Fraction(175718400, 1),
                f"Thm 3 {label} B0 on u in [1, inf): all-nonnegative integer coeffs and B0(1)=175718400",
            )

    # Direct 4x4 LDL^T spot-checks of the closed-form N5 certificate across (0, 1)
    for a in (Fraction(1, 20), Fraction(1, 10), Fraction(1, 8), Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(9, 10)):
        t_top = (Fraction(1, 1) - a) * (Fraction(2, 1) + Fraction(7, 1) * a) / (Fraction(1, 1) + Fraction(2, 1) * a)
        p11, p12, p22, lh, lf, _, _, _ = eval_N5_params(a, t_top)
        P, M = build_composite_M(a, t_top, p11, p12, p22, lh, lf)
        okP, _ = ldlt_exact(P, strict_pd=True)
        okM, _ = ldlt_exact(M, strict_pd=True)
        check(okP and okM, f"Thm 3 N5 exact 4x4 LDL^T PD at a={a}, t=t_N5(a)={t_top}")
        if a < Fraction(1, 7):
            check(t_top > Fraction(2, 1), f"Thm 3 N5 super-2/L confirmed at a={a}: t_N5={t_top} > 2")

    # Part 2: Seven headline strictly-PD rational 4x4 LDL^T certificates
    headline_certs = [
        # (alpha, eta, p11, p12, p22, lh, lf)
        (Fraction(1, 10), Fraction(43, 20), Fraction(3, 92), Fraction(-4, 47), Fraction(25, 96), Fraction(1, 9), Fraction(17, 93)),
        (Fraction(3, 20), Fraction(54, 25), Fraction(10, 189), Fraction(-19, 189), Fraction(13, 61), Fraction(6, 149), Fraction(29, 171)),
        (Fraction(1, 5), Fraction(107, 50), Fraction(5, 78), Fraction(-2, 19), Fraction(17, 83), Fraction(1, 68), Fraction(18, 83)),
        (Fraction(3, 10), Fraction(201, 100), Fraction(1, 11), Fraction(-11, 95), Fraction(6, 31), Fraction(1, 63), Fraction(13, 49)),
        (Fraction(1, 2), Fraction(33, 20), Fraction(31, 194), Fraction(-4, 29), Fraction(1, 6), Fraction(1, 123), Fraction(25, 77)),
        (Fraction(4, 5), Fraction(19, 25), Fraction(18, 35), Fraction(-13, 72), Fraction(3, 28), Fraction(0, 1), Fraction(34, 83)),
        (Fraction(9, 10), Fraction(39, 100), Fraction(35, 31), Fraction(-10, 49), Fraction(7, 96), Fraction(0, 1), Fraction(19, 43)),
    ]
    for a, e, p11, p12, p22, lh, lf in headline_certs:
        P, M = build_composite_M(a, e, p11, p12, p22, lh, lf)
        okP, _ = ldlt_exact(P, strict_pd=True)
        okM, _ = ldlt_exact(M, strict_pd=True)
        check(okP and okM, f"Thm 3 headline 4x4 LDL^T PD at a={a}, eta*L={e}")
        check(e > Fraction(2, 1) * (Fraction(1, 1) - a), f"Thm 3 strictly exceeds Ochs 2(1-a) at a={a}")
    check(Fraction(54, 25) > Fraction(2, 1), "Thm 3 headline super-2/L: 54/25 = 2.16 > 2 at a=3/20")
    check(Fraction(39, 100) == Fraction(39, 20) * (Fraction(2, 1) * Fraction(1, 10)), "Thm 3 headline 1.95x Ochs at a=9/10")

    # Verify N5 family exact value 4161/2000 = 2.0805 at alpha = 1/10 (and negative control at 2081/1000)
    p11_n, p12_n, p22_n, lh_n, lf_n, c1_n, c2_n, c3_n = eval_N5_params(Fraction(1, 10), Fraction(4161, 2000))
    Pn, Mn = build_composite_M(Fraction(1, 10), Fraction(4161, 2000), p11_n, p12_n, p22_n, lh_n, lf_n)
    okPn, _ = ldlt_exact(Pn, strict_pd=True)
    okMn, _ = ldlt_exact(Mn, strict_pd=True)
    check(c1_n > 0 and c2_n > 0 and c3_n > 0 and okPn and okMn, "Thm 3 N5 exact PD at a=1/10, t=4161/2000=2.0805")
    _, _, _, _, _, _, c2_over, _ = eval_N5_params(Fraction(1, 10), Fraction(2081, 1000))
    check(c2_over < 0, "Thm 3 N5 negative control: c2 < 0 at a=1/10, t=2081/1000=2.081")

    # Verify sub-classical branch 0 < eta*L < 2*(1-alpha) four-term lifted decrease with diagonal P = diag(delta/2, eps)
    for a_sc, e_sc in ((Fraction(1, 5), Fraction(1, 1)), (Fraction(1, 2), Fraction(3, 4)), (Fraction(4, 5), Fraction(3, 10))):
        delta_sc = Fraction(1, 1) / e_sc - Fraction(1, 2)
        gamma_sc = Fraction(1, 2) * ((Fraction(1, 1) - a_sc) / e_sc - Fraction(1, 2))
        C0_sc = Fraction(3, 1) * (Fraction(1, 1) + (Fraction(1, 1) + a_sc * a_sc) / (e_sc * e_sc))
        eps_sc = gamma_sc / (Fraction(2, 1) * C0_sc)
        check(delta_sc > 0 and gamma_sc > 0 and eps_sc > 0 and gamma_sc - eps_sc * C0_sc > 0, f"Thm 3 sub-classical lifted decrease valid at a={a_sc}, t={e_sc}")
        # Also confirm strict PD of M via build_composite_M with lh=0, lf=0 for small eps
        P_sc, M_sc = build_composite_M(a_sc, e_sc, delta_sc * Fraction(1, 2), Fraction(0, 1), eps_sc * Fraction(1, 10), Fraction(0, 1), Fraction(0, 1))
        okP_sc, _ = ldlt_exact(P_sc, strict_pd=True)
        okM_sc, _ = ldlt_exact(M_sc, strict_pd=True)
        check(okP_sc and okM_sc, f"Thm 3 sub-classical 4x4 LDL^T strict PD at a={a_sc}, t={e_sc}")


# ===========================================================================
# SECTION 4: THEOREM 4 (MULTI-BLOCK ALTERNATING iPALM & OPTIMAL beta*)
# ===========================================================================

def run_section_4():
    print("Section 4: Theorem 4 (multi-block iPALM & optimal gradient inertia beta*=L/(L+l))...")
    # Verify exact 2x2 block-separable PD across convex (c=1) and nonconvex (c=1/2) blocks
    # Including multi-block composite shattering Wen-Chen-Pong 1/sqrt(2) at eta=1/L with beta*=1/2!
    ipalm_cases = [
        # (alpha, beta, eta, l, L, c)
        # Convex-prox (c=1) at beta*=1/2, eta=1/L, alpha = 37/50 > 1/sqrt(2)!
        (Fraction(37, 50), Fraction(1, 2), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(74, 100), Fraction(1, 2), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
        # Convex-prox (c=1) at beta*=2/3 (r=1/2), eta=1/L, alpha = 4/5 < 5/6!
        (Fraction(4, 5), Fraction(2, 3), Fraction(1, 1), Fraction(1, 2), Fraction(1, 1), Fraction(1, 1)),
        # Convex-prox (c=1) at alpha=1/2, beta=alpha/t (t = 17/10 < 1 + 1/sqrt(2))
        (Fraction(1, 2), Fraction(5, 17), Fraction(17, 10), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
        # Nonconvex-prox (c=1/2) at beta*=1/2, alpha=2/5, eta=39/100 < 2(1-4/5)=2/5 (2.27x Pock-Sabach!)
        (Fraction(2, 5), Fraction(1, 2), Fraction(39, 100), Fraction(1, 1), Fraction(1, 1), Fraction(1, 2)),
        # Nonconvex-prox (c=1/2) at alpha=3/10, beta=alpha/t, eta=3/4 < (1+sqrt(1-18/25))/2 ~ 0.7646
        (Fraction(3, 10), Fraction(2, 5), Fraction(3, 4), Fraction(1, 1), Fraction(1, 1), Fraction(1, 2)),
        # Nonconvex-prox (c=1/2) at alpha=beta=2/5, eta=38/100 < 5/13
        (Fraction(2, 5), Fraction(2, 5), Fraction(19, 50), Fraction(1, 1), Fraction(1, 1), Fraction(1, 2)),
    ]
    for a, b, e, lv, Lv, cv in ipalm_cases:
        d_star, Bmat = ipalm_block_matrix(a, b, e, lv, Lv, cv)
        okB, _ = ldlt_exact(Bmat, strict_pd=True)
        check(d_star > 0 and okB, f"Thm 4 exact 2x2 block-separable PD at a={a},b={b},e={e},c={cv}")

    # Verify strict dominance over Pock & Sabach (2016) Lemma 4.1 (4.7)-(4.8) (nonconvex f) and Remark 4.1 (4.10)-(4.11) (convex f) at r=1
    # First confirm exact algebraic reduction of Pock-Sabach ipalm.tex Lemma 4.1 / Remark 4.1 as eps -> 0+:
    for a_num in range(1, 5):
        a = Fraction(a_num, 10)  # in (0, 1/2)
        for b_num in range(1, 10):
            b = Fraction(b_num, 5)  # in (0, 2)
            delta_ps = (a + b) / (Fraction(1, 1) - Fraction(2, 1) * a)
            tau_ps = (delta_ps + Fraction(1, 1) + b) / (Fraction(1, 1) - a)
            t_ps_nc = (Fraction(1, 1) - Fraction(2, 1) * a) / (Fraction(1, 1) + Fraction(2, 1) * b)
            check(tau_ps * t_ps_nc == Fraction(1, 1), f"Pock-Sabach Lemma 4.1 exact simplification at a={a},b={b}")
            th_star = min(Fraction(1, 1), a / (b * t_ps_nc))
            d_s, Bmat = ipalm_block_matrix(a, b, t_ps_nc, Fraction(1, 1), Fraction(1, 1), Fraction(1, 2), theta=th_star)
            okB, _ = ldlt_exact(Bmat, strict_pd=True)
            check(d_s > 0 and okB, f"Thm 4 strictly beats Pock-Sabach Lemma 4.1 at a={a},b={b}")

    for a_num in range(1, 10):
        a = Fraction(a_num, 10)  # in (0, 1)
        for b_num in range(1, 10):
            b = Fraction(b_num, 5)  # in (0, 2)
            delta_ps = (a + Fraction(2, 1) * b) / (Fraction(2, 1) * (Fraction(1, 1) - a))
            tau_ps = (delta_ps + Fraction(1, 1) + b) / (Fraction(2, 1) - a)
            t_ps_cvx = Fraction(2, 1) * (Fraction(1, 1) - a) / (Fraction(1, 1) + Fraction(2, 1) * b)
            check(tau_ps * t_ps_cvx == Fraction(1, 1), f"Pock-Sabach Remark 4.1 exact simplification at a={a},b={b}")
            th_star = min(Fraction(1, 1), a / (b * t_ps_cvx))
            d_s, Bmat = ipalm_block_matrix(a, b, t_ps_cvx, Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), theta=th_star)
            okB, _ = ldlt_exact(Bmat, strict_pd=True)
            check(d_s > 0 and okB, f"Thm 4 strictly beats Pock-Sabach Remark 4.1 at a={a},b={b}")

    # Verify exact gain ratios quoted in Theorem 4
    # Nonconvex a=b=2/5: our max t = 5/13, Pock-Sabach t = 1/9 -> ratio = 45/13 ~ 3.4615x
    t_ps_04 = (Fraction(1, 1) - Fraction(4, 5)) / (Fraction(1, 1) + Fraction(4, 5))
    check(t_ps_04 == Fraction(1, 9), "Pock-Sabach Lemma 4.1 at a=b=2/5 equals 1/9")
    check(fdiv(Fraction(5, 13), t_ps_04) == Fraction(45, 13), "Thm 4 gain at a=b=2/5 equals 45/13 ~ 3.46x")
    # Nonconvex a=2/5, b=1/2: our max t = 2/5, Pock-Sabach t = 1/10 -> ratio = 4x
    t_ps_04_half = (Fraction(1, 1) - Fraction(4, 5)) / (Fraction(1, 1) + Fraction(1, 1))
    check(t_ps_04_half == Fraction(1, 10), "Pock-Sabach Lemma 4.1 at a=2/5, b=1/2 equals 1/10 (4x gain)")
    # Nonconvex a=7/20, b=3/5: our max t = 15/26, Pock-Sabach t = 3/22 -> ratio = 55/13 ~ 4.23x
    t_ps_35_60 = (Fraction(1, 1) - Fraction(7, 10)) / (Fraction(1, 1) + Fraction(6, 5))
    check(t_ps_35_60 == Fraction(3, 22), "Pock-Sabach Lemma 4.1 at a=7/20, b=3/5 equals 3/22")
    check(fdiv(Fraction(15, 26), t_ps_35_60) == Fraction(55, 13), "Thm 4 gain at a=7/20, b=3/5 equals 55/13 ~ 4.23x")
    # Convex a=3/4, b=1/2: our max t = 1, Pock-Sabach t = 1/4 -> ratio = 4x
    t_ps_cvx_34 = Fraction(2, 1) * Fraction(1, 4) / (Fraction(1, 1) + Fraction(1, 1))
    check(t_ps_cvx_34 == Fraction(1, 4), "Pock-Sabach Remark 4.1 at a=3/4, b=1/2 equals 1/4 (4x gain)")

    # Theorem 4 (18b) three-branch non-overlapping & r=0, beta=1 division-by-zero-free checks
    for a, b, cv, rv in (
        (Fraction(0, 1), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)),    # r=0, beta=1, alpha=0 -> Branch 2 = 2/3
        (Fraction(1, 2), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)),    # r=0, beta=1, alpha=1/2 -> Branch 2 = 5/6
        (Fraction(1, 4), Fraction(1, 1), Fraction(1, 2), Fraction(0, 1)),    # r=0, beta=1, c=1/2 -> Branch 2 = 5/12
        (Fraction(3, 5), Fraction(1, 2), Fraction(1, 1), Fraction(1, 1)),    # Branch 1
        (Fraction(1, 5), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),    # Branch 2
        (Fraction(1, 2), Fraction(5, 2), Fraction(1, 1), Fraction(1, 1)),    # Branch 3 (beta >= 4/(1+r))
        (Fraction(1, 4), Fraction(0, 1), Fraction(1, 2), Fraction(1, 2)),    # beta = 0
    ):
        tb = ipalm_t_block(a, b, cv, rv)
        check(tb > 0, f"Thm 4 (18b) t_block > 0 at a={a},b={b},c={cv},r={rv}")
        # Check strict PD at t = tb * 99/100 using optimal theta*(t)
        t_in = tb * Fraction(99, 100)
        b_cut = Fraction(4, 1) / (Fraction(1, 1) + rv)
        if b == 0 or b >= b_cut:
            th_opt = Fraction(0, 1)
        else:
            th_opt = min(Fraction(1, 1), a / (b * t_in))
        d_s, Bmat = ipalm_block_matrix(a, b, t_in, rv, Fraction(1, 1), cv, theta=th_opt)
        okB, _ = ldlt_exact(Bmat, strict_pd=True)
        check(d_s > 0 and okB, f"Thm 4 (18b) strict PD at 99/100*t_block for a={a},b={b},c={cv},r={rv}")
        # Check exact boundary t = tb has zero determinant (fails strict PD)
        th_bd = Fraction(0, 1) if (b == 0 or b >= b_cut) else min(Fraction(1, 1), a / (b * tb))
        _, Bmat_bd = ipalm_block_matrix(a, b, tb, rv, Fraction(1, 1), cv, theta=th_bd)
        okB_bd, _ = ldlt_exact(Bmat_bd, strict_pd=True)
        check(not okB_bd, f"Thm 4 (18b) exact boundary t_block fails strict PD at a={a},b={b},c={cv},r={rv}")
    check(ipalm_t_block(Fraction(1, 2), Fraction(1, 1), Fraction(1, 1), Fraction(0, 1)) == Fraction(5, 6), "Thm 4 (18b) at r=0, beta=1, c=1, alpha=1/2 equals (2c+a)/3 = 5/6")

    # Theorem 4 midpoint-cocoercivity remark at (r, c, t, alpha, beta) = (0, 1, 1, 1/4, 7/10):
    # Retained midpoint cross-coefficient |a/t - b/2| + b/2 = 9/20 < 1/2, while (18)'s min cost is 43/80 > 1/2
    a_mc, b_mc = Fraction(1, 4), Fraction(7, 10)
    mid_cross = abs(a_mc - b_mc * Fraction(1, 2)) + b_mc * Fraction(1, 2)
    th_mc = a_mc / b_mc
    cost_18 = th_mc * Fraction(1, 2) * b_mc * b_mc + (Fraction(1, 1) - th_mc) * b_mc
    check(mid_cross == Fraction(9, 20) and mid_cross < Fraction(1, 2), "Thm 4 midpoint remark: 9/20 < 1/2 at r=0,a=1/4,b=7/10")
    check(cost_18 == Fraction(43, 80) and cost_18 > Fraction(1, 2), "Thm 4 midpoint remark: (18) cost 43/80 > 1/2 at r=0,a=1/4,b=7/10")

    # Theorem 4 unit-step counterexample at r=1, alpha=0, beta*=1/2, eta=1, h(x)=x^2/2, x^{-1}=x^0=1:
    # x^{k+1} = (x^{k-1} - x^k)/2 => x^k = (2/3)*(1/2)^k + (1/3)*(-1)^k (non-convergent!)
    xp_ce, xc_ce = Fraction(1, 1), Fraction(1, 1)
    for k in range(1, 11):
        z_ce = xc_ce + Fraction(1, 2) * (xc_ce - xp_ce)
        xn_ce = xc_ce - z_ce  # alpha=0, eta=1, h'(z)=z
        expected_ce = Fraction(2, 3) * (Fraction(1, 2) ** k) + Fraction(1, 3) * (Fraction(-1, 1) ** k)
        check(xn_ce == expected_ce, f"Thm 4 unit-step alpha=0 counterexample step {k} matches (2/3)(1/2)^k+(1/3)(-1)^k")
        xp_ce, xc_ce = xc_ce, xn_ce

    # Theorem 4 unit-step fixed beta*=1/(1+r) (valid strictly on ((1-r)/(1+r), (2+r)/(2(1+r))))
    # vs adaptive unit-step rule beta = min(alpha, 1/(1+r)) (valid across ALL 0 <= alpha < (2+r)/(2(1+r)), incl. alpha=0!)
    for rv in (Fraction(1, 1), Fraction(1, 2), Fraction(0, 1)):
        b_star = Fraction(1, 1) / (Fraction(1, 1) + rv)
        a_hi = (Fraction(2, 1) + rv) / (Fraction(2, 1) * (Fraction(1, 1) + rv))
        # Adaptive rule beta = min(alpha, 1/(1+r)) at t=1, theta=1 across alpha=0 and the full range [0, a_hi)
        for frac in (Fraction(0, 1), Fraction(1, 10), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(99, 100)):
            a_u = frac * a_hi
            b_u = min(a_u, b_star)
            d_u, B_u = ipalm_block_matrix(a_u, b_u, Fraction(1, 1), rv, Fraction(1, 1), Fraction(1, 1), theta=Fraction(1, 1))
            ok_u, _ = ldlt_exact(B_u, strict_pd=True)
            check(d_u > 0 and ok_u, f"Thm 4 unit-step beta=min(a,1/(1+r)) strict PD at r={rv}, a={a_u}")
        # Fixed beta* = 1/(1+r) at t=1: strict PD on ((1-r)/(1+r), a_hi) for r > 0, fails at lower endpoint (1-r)/(1+r)
        if rv > 0:
            a_lo = (Fraction(1, 1) - rv) / (Fraction(1, 1) + rv)
            check(ipalm_t_block(a_lo, b_star, Fraction(1, 1), rv) == Fraction(1, 1), f"Thm 4 fixed beta*=1/(1+r) hits t_block==1 at a_lo={a_lo}, r={rv}")
            for frac in (Fraction(1, 10), Fraction(1, 2), Fraction(99, 100)):
                a_mid = a_lo + frac * (a_hi - a_lo)
                th_m = min(Fraction(1, 1), a_mid / b_star)
                d_m, B_m = ipalm_block_matrix(a_mid, b_star, Fraction(1, 1), rv, Fraction(1, 1), Fraction(1, 1), theta=th_m)
                ok_m, _ = ldlt_exact(B_m, strict_pd=True)
                check(d_m > 0 and ok_m, f"Thm 4 fixed beta*=1/(1+r) strict PD on (a_lo, a_hi) at r={rv}, a={a_mid}")

    # Theorem 4 cutoff distinction: at r=1, beta*=1/2, c=1, alpha=3/5 lies strictly between
    # the t=1 minimizer cutoff 1/(1+r)=1/2 and the (18b) Branch 1 cutoff 2/(2+r)=2/3:
    a_cut, b_cut_s, r_cut = Fraction(3, 5), Fraction(1, 2), Fraction(1, 1)
    check(Fraction(1, 2) < a_cut < Fraction(2, 3), "Thm 4 cutoff check: 1/2 < 3/5 < 2/3 at r=1")
    check(Fraction(2, 1) * b_cut_s > a_cut * (Fraction(1, 1) + (Fraction(1, 1) + r_cut) * b_cut_s * b_cut_s), "Thm 4 cutoff check: alpha=3/5 lies in Branch 2 of (18b)")
    check(ipalm_t_block(a_cut, b_cut_s, Fraction(1, 1), r_cut) == Fraction(13, 10), "Thm 4 cutoff check: Branch 2 gives t_block = 13/10 > 1 at alpha=3/5")
    d_cut, B_cut = ipalm_block_matrix(a_cut, b_cut_s, Fraction(1, 1), r_cut, Fraction(1, 1), Fraction(1, 1), theta=Fraction(1, 1))
    ok_cut, _ = ldlt_exact(B_cut, strict_pd=True)
    check(d_cut > 0 and ok_cut, "Thm 4 cutoff check: at t=1, theta*(1)=1 certifies strict PD at alpha=3/5")
    # Theorem 4 alpha=0 clean handling for 0 < beta < 4/(1+r) across r and c
    for rv in (Fraction(0, 1), Fraction(1, 2), Fraction(1, 1)):
        for cv in (Fraction(1, 1), Fraction(1, 2)):
            b_z = Fraction(1, 2)
            tb_z = ipalm_t_block(Fraction(0, 1), b_z, cv, rv)
            check(tb_z == Fraction(2, 1) * cv / (Fraction(1, 1) + Fraction(2, 1) * b_z), f"Thm 4 alpha=0 Branch 2 exact at r={rv}, c={cv}")


# ===========================================================================
# SECTION 5: THEOREM 5 (EXACT CONVERSES & UNIVERSAL OBSTRUCTIONS)
# ===========================================================================

def run_section_5():
    print("Section 5: Theorem 5 (2-cycle, 1D saw-tooth, coercive 2D P-gons, 1D 3-cycle, nonconvex prox)...")
    # Part (a): Exact 1D quadratic 2-cycle at eta*L = 2(1+alpha)/(1+2*beta)
    for a, b in (
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(1, 5), Fraction(0, 1)),
        (Fraction(1, 2), Fraction(1, 2)),
        (Fraction(3, 4), Fraction(3, 4)),
        (Fraction(2, 5), Fraction(4, 5)),
    ):
        t = Fraction(2, 1) * (Fraction(1, 1) + a) / (Fraction(1, 1) + Fraction(2, 1) * b)
        x_prev, x_cur = Fraction(-1, 1), Fraction(1, 1)
        for step in range(6):
            y = x_cur + a * (x_cur - x_prev)
            z = x_cur + b * (x_cur - x_prev)
            x_next = y - t * z
            expected = Fraction(-1, 1) if step % 2 == 0 else Fraction(1, 1)
            check(x_next == expected, f"Thm 5(a) exact 2-cycle step {step} at a={a},b={b}")
            x_prev, x_cur = x_cur, x_next
        # Strict divergence check for t_over = t + 1/100: p(-1) < 0 and zero-velocity mode excitation
        t_ov = t + Fraction(1, 100)
        p_m1 = Fraction(2, 1) * (Fraction(1, 1) + a) - t_ov * (Fraction(1, 1) + Fraction(2, 1) * b)
        check(p_m1 < 0, f"Thm 5(a) p(-1) < 0 exponential divergence at a={a},b={b}")
        # Zero-velocity start x^{-1} = x^0 = 1 at exact boundary t: x^k = A*(-1)^k + (1-A)*lam2^k with A > 0
        A_zv = (Fraction(1, 1) + a) / (Fraction(1, 1) + Fraction(4, 1) * b - a)
        lam2_zv = (Fraction(2, 1) * b - a) / (Fraction(1, 1) + Fraction(2, 1) * b)
        check(A_zv > 0, f"Thm 5(a) zero-velocity start (-1)-mode amplitude A > 0 at a={a},b={b}")
        xp_zv, xc_zv = Fraction(1, 1), Fraction(1, 1)
        for k in range(1, 7):
            xn_zv = xc_zv + a * (xc_zv - xp_zv) - t * (xc_zv + b * (xc_zv - xp_zv))
            exp_zv = A_zv * (Fraction(-1, 1) ** k) + (Fraction(1, 1) - A_zv) * (lam2_zv ** k)
            check(xn_zv == exp_zv, f"Thm 5(a) zero-velocity orbit step {k} at a={a},b={b}")
            xp_zv, xc_zv = xc_zv, xn_zv
        # Check algebraic identity p(1 - t_ov) == t_ov * (a - t_ov * b) and p(1) == t_ov > 0 (so lambda_+ in (-1, 1))
        T_ov = Fraction(1, 1) + a - t_ov * (Fraction(1, 1) + b)
        D_ov = a - t_ov * b
        p_1 = Fraction(1, 1) - T_ov + D_ov
        check(p_1 == t_ov and p_1 > 0, f"Thm 5(a) p(1) == t_ov > 0 places lambda_+ in (-1, 1) at a={a},b={b}")
        z1 = Fraction(1, 1) - t_ov
        check(z1 * z1 - T_ov * z1 + D_ov == t_ov * D_ov, f"Thm 5(a) p(1-t) == t*D identity at a={a},b={b}")
        # Check scaled curvature L' = 2*(1+a)/(t_ov*(1+2*b)) in (0, 1) yields exact bounded 2-cycle at t_ov
        L_pr = Fraction(2, 1) * (Fraction(1, 1) + a) / (t_ov * (Fraction(1, 1) + Fraction(2, 1) * b))
        check(0 < L_pr < 1 and (Fraction(1, 1) + Fraction(2, 1) * a) - t_ov * L_pr * (Fraction(1, 1) + Fraction(2, 1) * b) == Fraction(-1, 1), f"Thm 5(a) scaled L' in (0,1) gives bounded 2-cycle at a={a},b={b}")

    # Part (b1): Exact 1D bounded-below saw-tooth ratchet at exact equality eta = 2(L+l)/(L*l)*(1-alpha)
    for a, b, lv, Lv in (
        (Fraction(1, 2), Fraction(0, 1), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(3, 4), Fraction(3, 4), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(4, 5), Fraction(1, 2), Fraction(1, 2), Fraction(1, 1)),
        (Fraction(2, 3), Fraction(-1, 3), Fraction(1, 3), Fraction(2, 1)),
    ):
        eta_saw = Fraction(2, 1) * (Lv + lv) * (Fraction(1, 1) - a) / (Lv * lv)
        w1 = lv / (Lv + lv)
        w2 = Lv / (Lv + lv)
        g0 = -Lv * lv / (Fraction(2, 1) * (Lv + lv))
        g_peak = -g0
        # Check piecewise linear continuity, slopes +L and -l, and zero period integral
        check(g0 + Lv * w1 == g_peak, f"Thm 5(b1) saw-tooth peak continuity at l={lv},L={Lv}")
        check(g_peak - lv * w2 == g0, f"Thm 5(b1) saw-tooth period continuity at l={lv},L={Lv}")
        # Integral over [0, 1] = avg(g0, g_peak)*w1 + avg(g_peak, g0)*w2 = 0!
        period_int = (g0 + g_peak) * Fraction(1, 2) * w1 + (g_peak + g0) * Fraction(1, 2) * w2
        check(period_int == 0, f"Thm 5(b1) saw-tooth exact zero period integral at l={lv},L={Lv}")
        # Check exact minimum, maximum, and total oscillation of h(x) over [0, 1]
        h_min = g0 * (w1 * Fraction(1, 2)) * Fraction(1, 2)
        h_max = g_peak * (w2 * Fraction(1, 2)) * Fraction(1, 2)
        check(h_min == -Lv * lv * lv / (Fraction(8, 1) * ((Lv + lv) ** 2)), f"Thm 5(b1) exact h_min at l={lv},L={Lv}")
        check(h_max == Lv * Lv * lv / (Fraction(8, 1) * ((Lv + lv) ** 2)), f"Thm 5(b1) exact h_max at l={lv},L={Lv}")
        check(h_max - h_min == Lv * lv / (Fraction(8, 1) * (Lv + lv)), f"Thm 5(b1) exact oscillation h_max - h_min at l={lv},L={Lv}")
        # Simulate 5 exact steps: x^{-1} = -1, x^0 = 0 => x^k = k forever with h'(z^k) = g(k) = g0 != 0
        x_prev, x_cur = Fraction(-1, 1), Fraction(0, 1)
        for k in range(5):
            # z^k = k + b, so z^k - b = k (integer), hence g(z^k - b) = g(0) = g0!
            z_shift = (x_cur + b * (x_cur - x_prev)) - b
            check(z_shift == Fraction(k, 1), f"Thm 5(b1) integer evaluation point z^k - b = {k}")
            x_next = x_cur + a * (x_cur - x_prev) - eta_saw * g0
            check(x_next == Fraction(k + 1, 1), f"Thm 5(b1) constant-speed ratchet x^{k+1} = {k+1}")
            x_prev, x_cur = x_cur, x_next
        # Supercritical scaling kappa = eta_saw / eta in (0, 1) at eta = (5/4)*eta_saw
        eta_sup = Fraction(5, 4) * eta_saw
        kappa = eta_saw / eta_sup
        check(kappa == Fraction(4, 5) and 0 < kappa < 1, f"Thm 5(b1) supercritical scaling kappa in (0,1) at l={lv},L={Lv}")
        check(Fraction(0, 1) + a * Fraction(1, 1) - eta_sup * (kappa * g0) == Fraction(1, 1), f"Thm 5(b1) scaled saw-tooth step advances x^k=k at eta={eta_sup}")

    # Part (b2): Exact Q(sqrt(3)) verification of ALL 144 pairwise F_{-l, L} inequalities on coercive 2D 12-gon!
    for a, b, e, lv, Lv in (
        (Fraction(1, 2), Fraction(1, 2), Fraction(101, 50), Fraction(1, 1), Fraction(1, 1)),  # 2.02 > saw=2.00
        (Fraction(1, 2), Fraction(0, 1), Fraction(201, 100), Fraction(1, 1), Fraction(1, 1)), # 2.01 > saw=2.00
        (Fraction(4, 5), Fraction(0, 1), Fraction(21, 25), Fraction(1, 1), Fraction(1, 1)),   # 0.84 > saw=0.80
    ):
        ok_144, nz_g = verify_pgon_12_qsqrt3(a, b, e, lv, Lv)
        check(ok_144 and nz_g, f"Thm 5(b2) exact Q(sqrt(3)) 144/144 pairwise F_{{-l,L}} on 2D 12-gon at a={a},b={b},e={e}")

    # Part (c1): Exact pure-rational verification of ALL 16 pairwise F_{-L, L} inequalities on 2D integer square (P=4)
    # Heavy Ball beta=0, alpha=3/10, eta*L = 117/50 = 2.34 < 2.60 = 2(1+alpha)
    a_sq = Fraction(3, 10)
    e_sq = Fraction(117, 50)
    sq_pts = [(Fraction(1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)),
              (Fraction(-1, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(-1, 1))]
    sq_gs = []
    for k in range(4):
        xk, xkm1, xkp1 = sq_pts[k], sq_pts[(k - 1) % 4], sq_pts[(k + 1) % 4]
        gx = ((Fraction(1, 1) + a_sq) * xk[0] - a_sq * xkm1[0] - xkp1[0]) / e_sq
        gy = ((Fraction(1, 1) + a_sq) * xk[1] - a_sq * xkm1[1] - xkp1[1]) / e_sq
        sq_gs.append((gx, gy))
    sq_ok = True
    for k in range(4):
        for j in range(4):
            dz = (sq_pts[j][0] - sq_pts[k][0], sq_pts[j][1] - sq_pts[k][1])
            dg = (sq_gs[j][0] - sq_gs[k][0], sq_gs[j][1] - sq_gs[k][1])
            w = (dg[0] + dz[0], dg[1] + dz[1])
            lhs = -(sq_gs[k][0] * dz[0] + sq_gs[k][1] * dz[1]) + Fraction(1, 2) * (dz[0] * dz[0] + dz[1] * dz[1])
            rhs = Fraction(1, 4) * (w[0] * w[0] + w[1] * w[1])
            if lhs < rhs:
                sq_ok = False
    check(sq_ok, "Thm 5(c) exact 16/16 pairwise F_{-L,L} on 2D integer square at a=3/10, eta*L=117/50 < 2.60")
    check(sq_gs[0][0] * sq_gs[0][0] + sq_gs[0][1] * sq_gs[0][1] > 0, "Thm 5(c) 2D integer square nonzero gradient")
    # Also verify exact algebraic equivalence of (22) with -Q_tilde(cos(theta)) >= 0 at cos(theta)=0 (P=4)!
    q0_sq, _, _ = build_scaled_Q_coeffs(a_sq, Fraction(0, 1), e_sq, Fraction(1, 1), Fraction(1, 1))
    check(q0_sq < 0, "Thm 5(c) Q_tilde(cos(pi/2)) = q0 < 0 at a=3/10, eta*L=117/50")
    # Also verify r = 0 square (P = 4) threshold t = (1 + alpha^2)/alpha for alpha > 0 (and q0 > 0 at alpha = 0)
    for a_r0 in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
        t_r0 = (Fraction(1, 1) + a_r0 * a_r0) / a_r0
        q0_r0, _, _ = build_scaled_Q_coeffs(a_r0, Fraction(0, 1), t_r0, Fraction(0, 1), Fraction(1, 1))
        check(q0_r0 == 0, f"Thm 5(c) r=0 square threshold Q_tilde(0)==0 at a={a_r0}, t=(1+a^2)/a={t_r0}")
    q0_r0_a0, _, _ = build_scaled_Q_coeffs(Fraction(0, 1), Fraction(0, 1), Fraction(10, 1), Fraction(0, 1), Fraction(1, 1))
    check(q0_r0_a0 == Fraction(2, 1), "Thm 5(c) r=0, alpha=0 square has Q_tilde(0)=2 > 0 (threshold +inf)")

    # Part (c2): Exact rational 1D 3-cycle for Heavy Ball at alpha=1/5, r=1: x = (45, -29, -16), eta*L = 723/305 < 12/5!
    a3 = Fraction(1, 5)
    e3 = Fraction(723, 305)
    xs3 = [Fraction(45, 1), Fraction(-29, 1), Fraction(-16, 1)]
    gs3 = [((Fraction(1, 1) + a3) * xs3[k] - a3 * xs3[(k - 1) % 3] - xs3[(k + 1) % 3]) / e3 for k in range(3)]
    # Sort by x: -29 < -16 < 45 (indices 1, 2, 0)
    s_left = (gs3[2] - gs3[1]) / (xs3[2] - xs3[1])
    s_right = (gs3[0] - gs3[2]) / (xs3[0] - xs3[2])
    check(s_left == -Fraction(153, 65) / e3, "Thm 5(c) 1D 3-cycle exact left slope")
    check(s_right == Fraction(1, 1), "Thm 5(c) 1D 3-cycle exact right slope == +1")
    check(Fraction(-1, 1) <= s_left <= Fraction(1, 1), "Thm 5(c) 1D 3-cycle left slope in [-1, 1]")
    check(e3 < Fraction(2, 1) * (Fraction(1, 1) + a3), "Thm 5(c) 1D 3-cycle 723/305 < 12/5 = 2(1+1/5)")
    # Simulate 6 steps of 1D 3-cycle
    xp, xc = xs3[2], xs3[0]
    for step in range(6):
        idx = step % 3
        xn = xc + a3 * (xc - xp) - e3 * gs3[idx]
        check(xn == xs3[(idx + 1) % 3], f"Thm 5(c) 1D 3-cycle simulation step {step}")
        xp, xc = xc, xn

    # Part (d): Exact nonconvex-prox 2-cycle on Phi(x) = (L/2)x^2 + iota_{-1, 1}(x)
    for a, b in (
        (Fraction(0, 1), Fraction(0, 1)),
        (Fraction(1, 4), Fraction(0, 1)),
        (Fraction(2, 5), Fraction(2, 5)),
        (Fraction(1, 2), Fraction(1, 2)),
    ):
        t_nc = (Fraction(1, 1) + Fraction(2, 1) * a) / (Fraction(1, 1) + Fraction(2, 1) * b)
        for delta_t in (Fraction(0, 1), Fraction(1, 10)):
            t = t_nc + delta_t
            # At x^0 = 1, x^{-1} = -1: y = 1 + 2a, z = 1 + 2b, g = z (L=1)
            y = Fraction(1, 1) + Fraction(2, 1) * a
            z = Fraction(1, 1) + Fraction(2, 1) * b
            obj_m1 = z * (Fraction(-1, 1) - y) + ((Fraction(-1, 1) - y) ** 2) / (Fraction(2, 1) * t)
            obj_p1 = z * (Fraction(1, 1) - y) + ((Fraction(1, 1) - y) ** 2) / (Fraction(2, 1) * t)
            if delta_t == 0:
                check(obj_m1 == obj_p1, f"Thm 5(d) nonconvex-prox exact tie at equality (tie-break chooses -x^k) at a={a},b={b},t={t}")
            else:
                check(obj_m1 < obj_p1, f"Thm 5(d) nonconvex-prox unique minimizer xi=-1 for strict inequality at a={a},b={b},t={t}")


def main():
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    run_section_5()
    print(f"\nSUMMARY: {PASS_COUNT} passed, {FAIL_COUNT} failed.")
    if FAIL_COUNT != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
