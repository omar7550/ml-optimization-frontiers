#!/usr/bin/env python3
"""
Exact pure-stdlib verification for:
  V. Nikiforov (Linear Algebra Appl. 506, 2016, pp. 82-138; arXiv:1510.02850v2),
  Conjectures 4.42 and 4.48 on Schatten p-norms of r-partite matrices and graphs.

Strictly pure Python 3 standard library:
  - Uses ONLY sys, fractions.Fraction, itertools, and math.isqrt.
  - ZERO float literals, ZERO complex literals, ZERO float()/complex() calls
    (three runtime float values are constructed solely via Fraction.__float__()
    inside Section 0 expect_raises negative controls to verify fail-closed rejection).
  - ZERO assert statements (passes cleanly under `python3 -I -O -W error verify.py`).
  - ZERO int / int true divisions.
  - Fail-closed type, shape, and domain validation in every helper.
"""

from fractions import Fraction
import itertools
from math import isqrt
import sys


# =============================================================================
# Test Harness (zero assert, never calls check(True, ...))
# =============================================================================

_PASS_COUNT = 0
_FAIL_COUNT = 0


def check(condition, message):
    global _PASS_COUNT, _FAIL_COUNT
    if not isinstance(condition, bool):
        _FAIL_COUNT += 1
        print(f"FAIL [non-bool condition]: {message}")
        return
    if condition:
        _PASS_COUNT += 1
    else:
        _FAIL_COUNT += 1
        print(f"FAIL: {message}")


def _record_pass():
    global _PASS_COUNT
    _PASS_COUNT += 1


def _record_fail(msg):
    global _FAIL_COUNT
    _FAIL_COUNT += 1
    print(f"FAIL: {msg}")


def expect_raises(fn, args, kwargs=None, exc_types=(TypeError, ValueError, ZeroDivisionError), label=""):
    if kwargs is None:
        kwargs = {}
    try:
        fn(*args, **kwargs)
    except exc_types:
        _record_pass()
        return
    except Exception as exc:
        _record_fail(f"{label} (unexpected {type(exc).__name__}: {exc})")
        return
    _record_fail(f"{label} (expected exception but call succeeded)")


# =============================================================================
# Strict Validators (Fail-Closed)
# =============================================================================

def _require_int(x, name="x", min_val=None, max_val=None):
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(x).__name__}")
    if min_val is not None and x < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {x}")
    if max_val is not None and x > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {x}")
    return x


def _require_frac(x, name="x"):
    if isinstance(x, bool):
        raise TypeError(f"{name} must be int or Fraction (not bool)")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"{name} must be int or Fraction, got {type(x).__name__}")


def _require_interval(iv, name="iv"):
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise TypeError(f"{name} must be a 2-tuple (lo, hi)")
    lo = _require_frac(iv[0], f"{name}[0]")
    hi = _require_frac(iv[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} has reversed endpoints: {lo} > {hi}")
    return (lo, hi)


def _require_pos_interval(iv, name="iv"):
    lo, hi = _require_interval(iv, name)
    if lo <= 0:
        raise ValueError(f"{name} must be strictly positive, got lo={lo}")
    return (lo, hi)


def _require_nonneg_interval(iv, name="iv"):
    lo, hi = _require_interval(iv, name)
    if lo < 0:
        raise ValueError(f"{name} must be nonnegative, got lo={lo}")
    return (lo, hi)


# =============================================================================
# Outward-Rounded Pure-Fraction Interval Arithmetic
# =============================================================================

def iv_const(x):
    fx = _require_frac(x, "x")
    return (fx, fx)


def iv_round_out(iv, digits=30):
    """Sound outward rounding of an interval to denominator 10**digits."""
    lo, hi = _require_interval(iv, "iv")
    digits = _require_int(digits, "digits", min_val=1, max_val=200)
    S = 10 ** digits
    lo_num = (lo.numerator * S) // lo.denominator
    hi_num = -((-hi.numerator * S) // hi.denominator)
    return (Fraction(lo_num, S), Fraction(hi_num, S))


def iv_add(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    return (al + bl, ah + bh)


def iv_sub(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    return (al - bh, ah - bl)


def iv_neg(a):
    al, ah = _require_interval(a, "a")
    return (-ah, -al)


def iv_mul(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    prods = (al * bl, al * bh, ah * bl, ah * bh)
    return (min(prods), max(prods))


def iv_div(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    if bl <= 0 <= bh:
        raise ZeroDivisionError("Interval division by interval containing zero")
    inv_b = (Fraction(1, 1) / bh, Fraction(1, 1) / bl)
    return iv_mul((al, ah), inv_b)


def iv_pow_int(a, k):
    al, ah = _require_interval(a, "a")
    k = _require_int(k, "k")
    if k == 0:
        return (Fraction(1, 1), Fraction(1, 1))
    if k < 0:
        return iv_pow_int(iv_div((Fraction(1, 1), Fraction(1, 1)), (al, ah)), -k)
    if k % 2 == 1:
        return (al ** k, ah ** k)
    if al >= 0:
        return (al ** k, ah ** k)
    if ah <= 0:
        return (ah ** k, al ** k)
    return (Fraction(0, 1), max((-al) ** k, ah ** k))


def _sqrt_point_iv(x, digits=30):
    fx = _require_frac(x, "x")
    digits = _require_int(digits, "digits", min_val=1, max_val=200)
    if fx < 0:
        raise ValueError(f"Cannot take square root of negative number {fx}")
    if fx == 0:
        return (Fraction(0, 1), Fraction(0, 1))
    scale = 10 ** digits
    p = fx.numerator
    q = fx.denominator
    scaled_floor = (p * scale * scale) // q
    m = isqrt(scaled_floor)
    lo = Fraction(m, scale)
    if m * m * q == p * scale * scale:
        return (lo, lo)
    hi = Fraction(m + 1, scale)
    return (lo, hi)


def iv_sqrt(iv, digits=30):
    lo, hi = _require_nonneg_interval(iv, "iv")
    digits = _require_int(digits, "digits", min_val=1, max_val=200)
    sl, _ = _sqrt_point_iv(lo, digits)
    _, sh = _sqrt_point_iv(hi, digits)
    return (sl, sh)


def _ln_near_one_iv(y, terms=20, digits=30):
    """Rigorous interval for ln(y) using atanh series: y must be in [1/2, 2]."""
    fy = _require_frac(y, "y")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    if fy <= 0:
        raise ValueError("y must be strictly positive")
    if fy < Fraction(1, 2) or fy > Fraction(2, 1):
        raise ValueError("y must lie in [1/2, 2]")
    if fy == 1:
        return (Fraction(0, 1), Fraction(0, 1))
    t = (fy - 1) / (fy + 1)
    t_iv = iv_round_out((t, t), digits)
    t2_iv = iv_round_out(iv_mul(t_iv, t_iv), digits)
    total_iv = (Fraction(0, 1), Fraction(0, 1))
    tp_iv = t_iv
    for j in range(terms):
        term_iv = iv_div(tp_iv, iv_const(2 * j + 1))
        total_iv = iv_round_out(iv_add(total_iv, term_iv), digits)
        tp_iv = iv_round_out(iv_mul(tp_iv, t2_iv), digits)
    # Remainder bound: 2 * |t|^{2*terms+1} / ((2*terms+1) * (1 - t^2))
    abs_tp_hi = max(-tp_iv[0], tp_iv[1])
    one_minus_t2_lo = Fraction(1, 1) - t2_iv[1]
    if one_minus_t2_lo <= 0:
        raise ValueError("t^2 upper bound reached 1")
    err = Fraction(2, 1) * abs_tp_hi / (Fraction(2 * terms + 1, 1) * one_minus_t2_lo)
    base_iv = iv_mul(iv_const(2), total_iv)
    return iv_round_out((base_iv[0] - err, base_iv[1] + err), digits)


def _ln2_iv(terms=20, digits=30):
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    # ln(2) = ln(4/3) + ln(3/2), where t = 1/7 and t = 1/5
    return iv_round_out(
        iv_add(_ln_near_one_iv(Fraction(4, 3), terms, digits), _ln_near_one_iv(Fraction(3, 2), terms, digits)),
        digits,
    )


def _ln_point_iv(x, terms=20, digits=30):
    fx = _require_frac(x, "x")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    if fx <= 0:
        raise ValueError("ln requires strictly positive argument")
    k = 0
    y = fx
    while y > Fraction(3, 2):
        y = y / Fraction(2, 1)
        k += 1
    while y < Fraction(3, 4):
        y = y * Fraction(2, 1)
        k -= 1
    ln_y = _ln_near_one_iv(y, terms, digits)
    if k == 0:
        return ln_y
    return iv_round_out(iv_add(iv_mul(iv_const(k), _ln2_iv(terms, digits)), ln_y), digits)


def iv_ln(iv, terms=20, digits=30):
    lo, hi = _require_pos_interval(iv, "iv")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    l_lo, _ = _ln_point_iv(lo, terms, digits)
    _, l_hi = _ln_point_iv(hi, terms, digits)
    return (l_lo, l_hi)


def _exp_small_iv(u, terms=20, digits=30):
    """Rigorous interval for exp(u) when |u| <= 1/4."""
    fu = _require_frac(u, "u")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    abs_u = fu if fu >= 0 else -fu
    if abs_u > Fraction(1, 4):
        raise ValueError("|u| must be <= 1/4")
    u_iv = iv_round_out((fu, fu), digits)
    total_iv = iv_const(1)
    term_iv = iv_const(1)
    for k in range(1, terms):
        term_iv = iv_round_out(iv_div(iv_mul(term_iv, u_iv), iv_const(k)), digits)
        total_iv = iv_round_out(iv_add(total_iv, term_iv), digits)
    next_iv = iv_round_out(iv_div(iv_mul(term_iv, u_iv), iv_const(terms)), digits)
    abs_next_hi = max(-next_iv[0], next_iv[1])
    # |R_N| <= |u|^N / N! * (N + 1) / (N + 1 - |u|) <= abs_next_hi * 4/3
    rem_hi = abs_next_hi * Fraction(4, 3)
    return iv_round_out((total_iv[0] - rem_hi, total_iv[1] + rem_hi), digits)


def _exp_point_iv(x, terms=20, digits=30):
    fx = _require_frac(x, "x")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    if fx == 0:
        return (Fraction(1, 1), Fraction(1, 1))
    m = 0
    u = fx
    while (u if u >= 0 else -u) > Fraction(1, 4):
        u = u / Fraction(2, 1)
        m += 1
    res = _exp_small_iv(u, terms, digits)
    for _ in range(m):
        res = iv_round_out(iv_pow_int(res, 2), digits)
    return res


def iv_exp(iv, terms=20, digits=30):
    lo, hi = _require_interval(iv, "iv")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    el, _ = _exp_point_iv(lo, terms, digits)
    _, eh = _exp_point_iv(hi, terms, digits)
    return (el, eh)


def iv_pow(base_iv, exp_iv, terms=20, digits=30):
    b = _require_pos_interval(base_iv, "base_iv")
    e = _require_interval(exp_iv, "exp_iv")
    terms = _require_int(terms, "terms", min_val=2, max_val=200)
    digits = _require_int(digits, "digits", min_val=4, max_val=200)
    return iv_exp(iv_round_out(iv_mul(e, iv_ln(b, terms, digits)), digits), terms, digits)


# =============================================================================
# Exact Algebraic Field Q(i, sqrt(3)): (c0, c1, c2, c3) = c0 + c1*sqrt(3) + c2*i + c3*i*sqrt(3)
# =============================================================================

def qis3(c0=0, c1=0, c2=0, c3=0):
    return (
        _require_frac(c0, "c0"),
        _require_frac(c1, "c1"),
        _require_frac(c2, "c2"),
        _require_frac(c3, "c3"),
    )


def _require_qis3(z, name="z"):
    if not isinstance(z, tuple) or len(z) != 4:
        raise TypeError(f"{name} must be a 4-tuple in Q(i, sqrt(3))")
    return tuple(_require_frac(v, f"{name}[{idx}]") for idx, v in enumerate(z))


Q_ZERO = qis3(0, 0, 0, 0)
Q_ONE = qis3(1, 0, 0, 0)
Q_NEG_ONE = qis3(-1, 0, 0, 0)
Q_I = qis3(0, 0, 1, 0)
Q_ZETA = qis3(Fraction(1, 2), 0, 0, Fraction(1, 2))          # exp(i*pi/3) = (1 + i*sqrt(3))/2
Q_ZETA_BAR = qis3(Fraction(1, 2), 0, 0, Fraction(-1, 2))     # exp(-i*pi/3)
Q_Z12 = qis3(0, Fraction(1, 2), Fraction(1, 2), 0)           # exp(i*pi/6) = (sqrt(3) + i)/2


def qis3_add(a, b):
    a0, a1, a2, a3 = _require_qis3(a, "a")
    b0, b1, b2, b3 = _require_qis3(b, "b")
    return (a0 + b0, a1 + b1, a2 + b2, a3 + b3)


def qis3_sub(a, b):
    a0, a1, a2, a3 = _require_qis3(a, "a")
    b0, b1, b2, b3 = _require_qis3(b, "b")
    return (a0 - b0, a1 - b1, a2 - b2, a3 - b3)


def qis3_neg(a):
    a0, a1, a2, a3 = _require_qis3(a, "a")
    return (-a0, -a1, -a2, -a3)


def qis3_mul(a, b):
    a0, a1, a2, a3 = _require_qis3(a, "a")
    b0, b1, b2, b3 = _require_qis3(b, "b")
    # (a0 + a1 s3 + a2 i + a3 i s3)(b0 + b1 s3 + b2 i + b3 i s3), s3^2 = 3, i^2 = -1
    c0 = a0 * b0 + Fraction(3, 1) * a1 * b1 - a2 * b2 - Fraction(3, 1) * a3 * b3
    c1 = a0 * b1 + a1 * b0 - a2 * b3 - a3 * b2
    c2 = a0 * b2 + Fraction(3, 1) * a1 * b3 + a2 * b0 + Fraction(3, 1) * a3 * b1
    c3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0
    return (c0, c1, c2, c3)


def qis3_scale(a, s):
    a0, a1, a2, a3 = _require_qis3(a, "a")
    fs = _require_frac(s, "s")
    return (a0 * fs, a1 * fs, a2 * fs, a3 * fs)


def qis3_conj(a):
    a0, a1, a2, a3 = _require_qis3(a, "a")
    return (a0, a1, -a2, -a3)


def qis3_abs_sq(a):
    # Returns a * conj(a), which has c2 = c3 = 0
    return qis3_mul(a, qis3_conj(a))


def qis3_pow(a, k):
    za = _require_qis3(a, "a")
    k = _require_int(k, "k")
    if k == 0:
        return Q_ONE
    if k < 0:
        # Only invert unimodular elements or general? Implement exact field inverse!
        return qis3_pow(qis3_inv(za), -k)
    res = Q_ONE
    base = za
    exp = k
    while exp > 0:
        if exp & 1:
            res = qis3_mul(res, base)
        base = qis3_mul(base, base)
        exp >>= 1
    return res


def qis3_inv(a):
    za = _require_qis3(a, "a")
    if za == Q_ZERO:
        raise ZeroDivisionError("Cannot invert zero in Q(i, sqrt(3))")
    zc = qis3_conj(za)
    # za * zc = r0 + r1*sqrt(3)
    r0, r1, r2, r3 = qis3_mul(za, zc)
    if r2 != 0 or r3 != 0:
        raise ValueError("Internal conjugation norm error")
    # (r0 + r1*s3)(r0 - r1*s3) = r0^2 - 3*r1^2 != 0
    denom = r0 * r0 - Fraction(3, 1) * r1 * r1
    if denom == 0:
        raise ZeroDivisionError("Zero norm in Q(sqrt(3))")
    inv_r = qis3(r0 / denom, -r1 / denom, 0, 0)
    return qis3_mul(zc, inv_r)


def qis3_mat_validate(M, name="M", square=False):
    if not isinstance(M, list) or len(M) == 0:
        raise TypeError(f"{name} must be a non-empty list of rows")
    ncols = None
    out = []
    for r_idx, row in enumerate(M):
        if not isinstance(row, list) or len(row) == 0:
            raise TypeError(f"{name}[{r_idx}] must be a non-empty list")
        if ncols is None:
            ncols = len(row)
        elif len(row) != ncols:
            raise ValueError(f"{name} is ragged at row {r_idx}")
        out.append([_require_qis3(v, f"{name}[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    if square and len(out) != ncols:
        raise ValueError(f"{name} must be square, got {len(out)}x{ncols}")
    return out


def qis3_mat_mul(A, B):
    A = qis3_mat_validate(A, "A")
    B = qis3_mat_validate(B, "B")
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    if k != k2:
        raise ValueError(f"Incompatible matrix shapes {m}x{k} and {k2}x{n}")
    out = [[Q_ZERO for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = Q_ZERO
            for t in range(k):
                acc = qis3_add(acc, qis3_mul(A[i][t], B[t][j]))
            out[i][j] = acc
    return out


def qis3_mat_transpose(A):
    A = qis3_mat_validate(A, "A")
    m, n = len(A), len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def qis3_mat_adjoint(A):
    A = qis3_mat_validate(A, "A")
    m, n = len(A), len(A[0])
    return [[qis3_conj(A[i][j]) for i in range(m)] for j in range(n)]


def qis3_mat_trace(A):
    A = qis3_mat_validate(A, "A", square=True)
    acc = Q_ZERO
    for i in range(len(A)):
        acc = qis3_add(acc, A[i][i])
    return acc


def qis3_mat_add(A, B):
    A = qis3_mat_validate(A, "A")
    B = qis3_mat_validate(B, "B")
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError("Matrix shape mismatch in qis3_mat_add")
    return [
        [qis3_add(a, b) for a, b in zip(row_a, row_b, strict=True)]
        for row_a, row_b in zip(A, B, strict=True)
    ]


def qis3_mat_eye(n):
    n = _require_int(n, "n", min_val=1)
    return [[Q_ONE if i == j else Q_ZERO for j in range(n)] for i in range(n)]


def qis3_charpoly(A):
    """
    Exact characteristic polynomial det(lambda*I - A) = sum_{k=0}^n c[k] * lambda^{n-k}
    returned as list [c_0, c_1, ..., c_n] with c_0 = 1, using Faddeev-LeVerrier.
    """
    A = qis3_mat_validate(A, "A", square=True)
    n = len(A)
    coeffs = [Q_ONE]
    B = [[Q_ZERO for _ in range(n)] for _ in range(n)]
    I = qis3_mat_eye(n)
    for k in range(1, n + 1):
        if k == 1:
            M = A
        else:
            M = qis3_mat_mul(A, B)
        tr = qis3_mat_trace(M)
        ck = qis3_scale(tr, Fraction(-1, k))
        coeffs.append(ck)
        # B_k = M + ck * I
        B = [
            [qis3_add(M[i][j], ck if i == j else Q_ZERO) for j in range(n)]
            for i in range(n)
        ]
    return coeffs


def qis3_poly_mul(p1, p2):
    if not isinstance(p1, list) or len(p1) == 0:
        raise TypeError("p1 must be non-empty list of Q(i,sqrt(3)) coefficients")
    if not isinstance(p2, list) or len(p2) == 0:
        raise TypeError("p2 must be non-empty list of Q(i,sqrt(3)) coefficients")
    a = [_require_qis3(v, "p1") for v in p1]
    b = [_require_qis3(v, "p2") for v in p2]
    out = [Q_ZERO for _ in range(len(a) + len(b) - 1)]
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] = qis3_add(out[i + j], qis3_mul(ai, bj))
    return out


def qis3_blowup(M, sizes):
    M = qis3_mat_validate(M, "M", square=True)
    r = len(M)
    if not isinstance(sizes, (list, tuple)) or len(sizes) != r:
        raise ValueError(f"sizes must have length {r}")
    validated = [_require_int(sz, "size", min_val=0) for sz in sizes]
    if sum(validated) == 0:
        raise ValueError("Total blow-up order must be >= 1")
    parts = []
    for idx, sz in enumerate(validated):
        parts.extend([idx] * sz)
    n = len(parts)
    return [[M[parts[i]][parts[j]] for j in range(n)] for i in range(n)]


# =============================================================================
# Exact Multivariate Polynomial Ring Z[a, b, x, s]
# =============================================================================

def _require_mpoly(p, name="p"):
    if not isinstance(p, dict):
        raise TypeError(f"{name} must be a dict mapping 4-tuple of nonneg ints to int")
    out = {}
    for k, v in p.items():
        if not isinstance(k, tuple) or len(k) != 4:
            raise TypeError(f"{name} monomial key must be a 4-tuple")
        ek = tuple(_require_int(e, "exponent", min_val=0) for e in k)
        iv = _require_int(v, "coeff")
        if iv != 0:
            out[ek] = out.get(ek, 0) + iv
    return {k: v for k, v in out.items() if v != 0}


def mpoly_add(p1, p2, sign=1):
    a = _require_mpoly(p1, "p1")
    b = _require_mpoly(p2, "p2")
    s = _require_int(sign, "sign")
    if s not in (-1, 1):
        raise ValueError("sign must be +1 or -1")
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0) + s * v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def mpoly_mul(p1, p2):
    a = _require_mpoly(p1, "p1")
    b = _require_mpoly(p2, "p2")
    out = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k = tuple(e1 + e2 for e1, e2 in zip(k1, k2, strict=True))
            nv = out.get(k, 0) + v1 * v2
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
    return out


# =============================================================================
# Exact Walk-Counting & Turan Graph Helpers
# =============================================================================

def turan_parts(n, r):
    n = _require_int(n, "n", min_val=1)
    r = _require_int(r, "r", min_val=2)
    if n < r:
        raise ValueError(f"Requires n >= r, got n={n}, r={r}")
    q, rem = divmod(n, r)
    return tuple(q + (1 if i < rem else 0) for i in range(r))


def complete_multipartite_edges(sizes):
    if not isinstance(sizes, (list, tuple)) or len(sizes) < 2:
        raise TypeError("sizes must be a sequence of length >= 2")
    vals = [_require_int(v, "part_size", min_val=0) for v in sizes]
    total = sum(vals)
    sum_sq = sum(v * v for v in vals)
    return (total * total - sum_sq) // 2


def walk_count_matrix_trace(sizes, length):
    """Exact tr(A(K_{n_1,...,n_r})^length) via exact integer quotient matrix powers."""
    if not isinstance(sizes, (list, tuple)) or len(sizes) < 2:
        raise TypeError("sizes must be a sequence of length >= 2")
    vals = [_require_int(v, "part_size", min_val=0) for v in sizes]
    length = _require_int(length, "length", min_val=1)
    r = len(vals)
    # Non-symmetric integer quotient matrix M_ij = vals[j] if i != j else 0 has same nonzero spectrum as A!
    M = [[vals[j] if i != j else 0 for j in range(r)] for i in range(r)]
    P = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    for _ in range(length):
        P = [
            [sum(P[i][k] * M[k][j] for k in range(r)) for j in range(r)]
            for i in range(r)
        ]
    return sum(P[i][i] for i in range(r))


def c2m_path_decomp_poly_in_u(m, x_double, rest_sizes):
    """
    Exact polynomial in u = x^2 - t^2 = n_1 * n_2 for w_{2m}(x+t, x-t, rest_sizes)
    via the C_{2m}-path decomposition in Theorem 4(1).
    Here x_double = n_1 + n_2 = 2*x (an exact integer >= 0).
    Returns dict {degree_in_u: Fraction_coeff}.
    """
    m = _require_int(m, "m", min_val=1, max_val=6)
    x_double = _require_int(x_double, "x_double", min_val=0)
    if not isinstance(rest_sizes, (list, tuple)):
        raise TypeError("rest_sizes must be a list or tuple")
    rest = [_require_int(v, "rest_size", min_val=0) for v in rest_sizes]
    L = 2 * m
    coeffs = {}
    # Case S = empty: 2 * u^m
    coeffs[m] = coeffs.get(m, Fraction(0, 1)) + Fraction(2, 1)
    # Case S != empty: iterate over all non-empty proper colorings of subsets S of V(C_{2m}) using colors 0..len(rest)-1
    if len(rest) == 0:
        return coeffs
    # Represent each vertex of C_{2m} as None (in {1,2}) or c in 0..len(rest)-1
    choices = [None] + list(range(len(rest)))
    for assignment in itertools.product(choices, repeat=L):
        if all(a is None for a in assignment):
            continue
        # Check adjacent vertices in S have distinct colors
        valid = True
        for i in range(L):
            a, b = assignment[i], assignment[(i + 1) % L]
            if a is not None and b is not None and a == b:
                valid = False
                break
        if not valid:
            continue
        # Product of n_{gamma(v)} for v in S
        weight = Fraction(1, 1)
        for a in assignment:
            if a is not None:
                weight *= Fraction(rest[a], 1)
        if weight == 0:
            continue
        # Find maximal contiguous runs of None (paths in C_{2m} \ S)
        # Rotate so index 0 is in S (not None)
        start = next(i for i, a in enumerate(assignment) if a is not None)
        deg_u = 0
        run_len = 0
        for offset in range(1, L + 1):
            a = assignment[(start + offset) % L]
            if a is None:
                run_len += 1
            else:
                if run_len > 0:
                    if run_len % 2 == 0:
                        deg_u += run_len // 2
                        weight *= Fraction(2, 1)
                    else:
                        deg_u += run_len // 2
                        weight *= Fraction(x_double, 1)
                    run_len = 0
        coeffs[deg_u] = coeffs.get(deg_u, Fraction(0, 1)) + weight
    return coeffs


def eval_u_poly(coeffs, u_val):
    if not isinstance(coeffs, dict):
        raise TypeError("coeffs must be a dict")
    fu = _require_frac(u_val, "u_val")
    total = Fraction(0, 1)
    for deg, c in coeffs.items():
        d = _require_int(deg, "deg", min_val=0)
        fc = _require_frac(c, "coeff")
        total += fc * (fu ** d)
    return total


# =============================================================================
# Section 0: Fail-Closed Negative Controls
# =============================================================================

def run_section_0():
    print("--- Section 0: Fail-Closed Helper Negative Controls ---")
    bad_f1 = Fraction(3, 2).__float__()
    bad_f2 = Fraction(5, 2).__float__()
    bad_f3 = Fraction(1, 1).__float__()
    # Reject bool, float, str, None in _require_int and _require_frac
    for bad in (True, False, bad_f1, "3", None, (1,)):
        expect_raises(_require_int, (bad,), label=f"_require_int rejects {bad!r}")
        expect_raises(_require_frac, (bad,), label=f"_require_frac rejects {bad!r}")
    expect_raises(_require_int, (0,), {"min_val": 1}, label="_require_int min_val")
    expect_raises(_require_int, (5,), {"max_val": 3}, label="_require_int max_val")

    # Interval validation: wrong length, wrong container, reversed, bool/float endpoints
    for bad_iv in (
        (Fraction(1),),
        (Fraction(1), Fraction(2), Fraction(3)),
        [Fraction(1), Fraction(2)],
        (Fraction(3), Fraction(2)),
        (True, Fraction(2)),
        (Fraction(1), bad_f2),
        "1,2",
        None,
    ):
        expect_raises(iv_add, (bad_iv, iv_const(1)), label=f"iv_add rejects {bad_iv!r}")
        expect_raises(iv_mul, (iv_const(1), bad_iv), label=f"iv_mul rejects {bad_iv!r}")
    expect_raises(iv_div, (iv_const(1), (Fraction(-1), Fraction(1))), label="iv_div rejects zero-straddling interval")
    expect_raises(iv_div, (iv_const(1), (Fraction(0), Fraction(1))), label="iv_div rejects zero endpoint")
    expect_raises(iv_round_out, ((Fraction(2), Fraction(1)), 10), label="iv_round_out rejects reversed interval")
    expect_raises(iv_round_out, (iv_const(1), 0), label="iv_round_out rejects digits=0")
    expect_raises(iv_round_out, (iv_const(1), True), label="iv_round_out rejects digits=bool")
    expect_raises(iv_sqrt, ((Fraction(-1), Fraction(2)),), label="iv_sqrt rejects negative lo")
    expect_raises(iv_sqrt, (iv_const(2), 0), label="iv_sqrt rejects digits=0")
    expect_raises(iv_sqrt, (iv_const(2), True), label="iv_sqrt rejects digits=bool")
    expect_raises(iv_ln, ((Fraction(0), Fraction(1)),), label="iv_ln rejects lo=0")
    expect_raises(iv_ln, ((Fraction(-1), Fraction(1)),), label="iv_ln rejects negative lo")
    expect_raises(iv_ln, (iv_const(2), 1), label="iv_ln rejects terms=1")
    expect_raises(iv_exp, (iv_const(1), 1), label="iv_exp rejects terms=1")
    expect_raises(iv_pow, ((Fraction(0), Fraction(2)), iv_const(2)), label="iv_pow rejects non-pos base")
    expect_raises(iv_pow_int, (iv_const(2), True), label="iv_pow_int rejects bool exponent")
    expect_raises(iv_pow_int, ((Fraction(-1), Fraction(1)), -1), label="iv_pow_int rejects neg exp on zero-straddling")

    # Q(i, sqrt(3)) validation
    for bad_z in ((Fraction(1),), (Fraction(1), Fraction(2), Fraction(3)), [0, 0, 0, 0], (True, 0, 0, 0), (bad_f3, 0, 0, 0)):
        expect_raises(qis3_add, (bad_z, Q_ONE), label=f"qis3_add rejects {bad_z!r}")
    expect_raises(qis3_inv, (Q_ZERO,), label="qis3_inv rejects zero")
    expect_raises(qis3_mat_mul, ([], [[Q_ONE]]), label="qis3_mat_mul rejects empty matrix")
    expect_raises(qis3_mat_mul, ([[Q_ONE], [Q_ONE, Q_ONE]], [[Q_ONE]]), label="qis3_mat_mul rejects ragged matrix")
    expect_raises(qis3_mat_mul, ([[Q_ONE, Q_ONE]], [[Q_ONE]]), label="qis3_mat_mul rejects shape mismatch")
    expect_raises(qis3_charpoly, ([[Q_ONE, Q_ONE]],), label="qis3_charpoly rejects non-square")
    expect_raises(qis3_blowup, ([[Q_ONE, Q_ZERO], [Q_ZERO, Q_ONE]], (0, 0)), label="qis3_blowup rejects all-zero sizes")
    expect_raises(qis3_blowup, ([[Q_ONE, Q_ZERO], [Q_ZERO, Q_ONE]], (1, -1)), label="qis3_blowup rejects negative size")
    expect_raises(qis3_blowup, ([[Q_ONE, Q_ZERO], [Q_ZERO, Q_ONE]], (1,)), label="qis3_blowup rejects wrong length")

    # Multivariate polynomial & Turan helpers
    expect_raises(mpoly_add, ({(1, 2, 3): 1}, {}), label="mpoly_add rejects 3-tuple key")
    expect_raises(mpoly_add, ({(1, -1, 0, 0): 1}, {}), label="mpoly_add rejects negative exponent")
    expect_raises(mpoly_add, ({}, {}, 2), label="mpoly_add rejects sign=2")
    expect_raises(turan_parts, (2, 3), label="turan_parts rejects n < r")
    expect_raises(turan_parts, (4, 1), label="turan_parts rejects r < 2")
    expect_raises(walk_count_matrix_trace, ([2], 4), label="walk_count rejects r < 2")
    expect_raises(c2m_path_decomp_poly_in_u, (0, 2, ()), label="c2m_path_decomp rejects m=0")


# =============================================================================
# Section 1: Theorem 1 — r=2 Resolution, Hadamard Equality Refutation, Rank-2 Obstruction
# =============================================================================

def run_section_1():
    print("--- Section 1: Theorem 1 (r=2 Resolution & Rank-2 Geometric Obstruction) ---")
    # 1a. Hadamard-block equality refutation for n = 4 (multiple rational p > 2) and n = 6 (p = 4)
    # At n = 4: B = C = H_2 = [[1, 1], [1, -1]] has singular values (sqrt(2), sqrt(2))
    # ||A||_p^p = 4 * 2^{p/2} vs ||T_2(4)||_p^p = 2 * 2^p = 2^{p+1}
    H2 = [[Q_ONE, Q_ONE], [Q_ONE, Q_NEG_ONE]]
    Z2 = [[Q_ZERO, Q_ZERO], [Q_ZERO, Q_ZERO]]
    A_had4 = [Z2[0] + H2[0], Z2[1] + H2[1], H2[0] + Z2[0], H2[1] + Z2[1]]
    G_had4 = qis3_mat_mul(qis3_mat_adjoint(A_had4), A_had4)
    cp_had4 = qis3_charpoly(G_had4)
    # Exact charpoly of G_had4 must be (lambda - 2)^4
    lin_m2 = [Q_ONE, qis3(-2, 0, 0, 0)]
    expected_had4 = qis3_poly_mul(qis3_poly_mul(lin_m2, lin_m2), qis3_poly_mul(lin_m2, lin_m2))
    check(cp_had4 == expected_had4, "Hadamard n=4 witness has exact Gram charpoly (lambda - 2)^4")
    # Verify |A_had4| == A(T_2(4))
    for i in range(4):
        for j in range(4):
            same_part = (i < 2 and j < 2) or (i >= 2 and j >= 2)
            expected_norm = Q_ZERO if same_part else Q_ONE
            check(qis3_abs_sq(A_had4[i][j]) == expected_norm, f"|A_had4[{i},{j}]|^2 matches T_2(4)")

    # Certify 4 * 2^{p/2} < 2^{p+1} strictly for rational p in {21/10, 5/2, 3, 7/2, 4, 5}
    for p_frac in (Fraction(21, 10), Fraction(5, 2), Fraction(3, 1), Fraction(7, 2), Fraction(4, 1), Fraction(5, 1)):
        lhs = iv_mul(iv_const(4), iv_pow(iv_const(2), iv_const(p_frac / Fraction(2, 1)), 25))
        rhs = iv_pow(iv_const(2), iv_const(p_frac + Fraction(1, 1)), 25)
        check(lhs[1] < rhs[0], f"n=4 Hadamard strictly < T_2(4) at p={p_frac}")

    # Also n = 6 (3x3 block B with H_2 in top-left and 1s elsewhere):
    # B3 = [[1, 1, 1], [1, -1, 1], [1, 1, 1]] has rank 2 (Row 0 == Row 2), trace 9,
    # and Gram matrix B3^T B3 = [[3,1,3],[1,3,1],[3,1,3]] with exact charpoly
    # lambda*(lambda^2 - 9*lambda + 16) and eigenvalues 0, (9 +- sqrt(17))/2.
    B3 = [
        [Q_ONE, Q_ONE, Q_ONE],
        [Q_ONE, Q_NEG_ONE, Q_ONE],
        [Q_ONE, Q_ONE, Q_ONE],
    ]
    G_B3 = qis3_mat_mul(qis3_mat_adjoint(B3), B3)
    cp_B3 = qis3_charpoly(G_B3)
    # tr = 9, sum of 2x2 principal minors = (9-1) + (9-9) + (9-1) = 16 -> lambda*(lambda^2 - 9*lambda + 16)
    expected_B3 = [Q_ONE, qis3(-9), qis3(16), Q_ZERO]
    check(cp_B3 == expected_B3, "n=6 Hadamard-bordered block B3 has exact Gram charpoly lambda*(lambda^2 - 9*lambda + 16)")
    # Since rank(B3) = 2 (two positive eigenvalues summing to 9), sum sigma^p < 9^{p/2} = ||J_3||_p^p for every p > 2
    # Verify explicitly at p = 4: tr((B3^* B3)^2) = 9^2 - 2*16 = 49 < 81 = 9^2
    tr_B3_sq = qis3_mat_trace(qis3_mat_mul(G_B3, G_B3))
    check(tr_B3_sq == qis3(49) and 49 < 81, "n=6 Hadamard-bordered block has ||B3||_4^4 = 49 < 81 = ||J_3||_4^4")

    # 1b. Exact Eisenstein rank-2 skew-symmetric matrix M_4 over Q(i, sqrt(3))
    M4 = [
        [Q_ZERO, Q_NEG_ONE, Q_ZETA_BAR, Q_ZETA],
        [Q_ONE, Q_ZERO, qis3_neg(Q_ZETA), Q_ZETA_BAR],
        [qis3_neg(Q_ZETA_BAR), Q_ZETA, Q_ZERO, Q_ONE],
        [qis3_neg(Q_ZETA), qis3_neg(Q_ZETA_BAR), Q_NEG_ONE, Q_ZERO],
    ]
    # Check skew-symmetry M4^T == -M4 and unimodularity off-diagonal
    for i in range(4):
        for j in range(4):
            check(M4[j][i] == qis3_neg(M4[i][j]), f"M4 skew-symmetric at ({i},{j})")
            expected_abs2 = Q_ZERO if i == j else Q_ONE
            check(qis3_abs_sq(M4[i][j]) == expected_abs2, f"|M4[{i},{j}]|^2 exact")

    # Check exact rank-2 linear dependencies:
    # row2 = -zeta * row0 - bar(zeta) * row1
    # row3 = +bar(zeta) * row0 - zeta * row1
    for j in range(4):
        lhs2 = qis3_add(qis3_mul(qis3_neg(Q_ZETA), M4[0][j]), qis3_mul(qis3_neg(Q_ZETA_BAR), M4[1][j]))
        lhs3 = qis3_add(qis3_mul(Q_ZETA_BAR, M4[0][j]), qis3_mul(qis3_neg(Q_ZETA), M4[1][j]))
        check(lhs2 == M4[2][j], f"M4 rank-2 row2 identity col {j}")
        check(lhs3 == M4[3][j], f"M4 rank-2 row3 identity col {j}")

    # Check exact Gram charpoly det(lambda*I - M4^* M4) = lambda^2 * (lambda - 6)^2
    G4 = qis3_mat_mul(qis3_mat_adjoint(M4), M4)
    cp_G4 = qis3_charpoly(G4)
    # lambda^4 - 12*lambda^3 + 36*lambda^2
    expected_G4 = [Q_ONE, qis3(-12), qis3(36), Q_ZERO, Q_ZERO]
    check(cp_G4 == expected_G4, "M4 exact Gram charpoly is lambda^2 * (lambda - 6)^2")

    # 1c. Exact r >= 5 rank-2 obstruction on S^1:
    # If |z - 1|^2 = 1 and |z|^2 = 1, then Re(z) = 1/2, so z in {zeta, bar(zeta)}.
    # Verify |zeta - 1|^2 = 1, |bar(zeta) - 1|^2 = 1, and |zeta - bar(zeta)|^2 = 3 != 1.
    check(qis3_abs_sq(Q_ZETA) == Q_ONE, "|zeta|^2 == 1")
    check(qis3_abs_sq(Q_ZETA_BAR) == Q_ONE, "|bar(zeta)|^2 == 1")
    check(qis3_abs_sq(qis3_sub(Q_ZETA, Q_ONE)) == Q_ONE, "|zeta - 1|^2 == 1")
    check(qis3_abs_sq(qis3_sub(Q_ZETA_BAR, Q_ONE)) == Q_ONE, "|bar(zeta) - 1|^2 == 1")
    check(qis3_abs_sq(qis3_sub(Q_ZETA, Q_ZETA_BAR)) == qis3(3), "|zeta - bar(zeta)|^2 == 3 != 1 (r>=5 obstruction)")


# =============================================================================
# Section 2: Theorem 2 — r=3 Refutation, Global Max on (2,4], & n=3 Phase Diagram
# =============================================================================

def _cubic_roots_t3(a, b, c, digits=30):
    """
    Rigorous outward-rounded intervals for the 3 squared eigenvalues v_1 > v_2 >= v_3 > 0
    of K_{a,b,c}, whose eigenvalues satisfy P(lambda) = lambda^3 - E*lambda - 2*a*b*c = 0.
    Uses exact rational bisection on P(lambda) (monotone on each separated bracket).
    """
    a = _require_int(a, "a", min_val=1)
    b = _require_int(b, "b", min_val=1)
    c = _require_int(c, "c", min_val=1)
    digits = _require_int(digits, "digits", min_val=4, max_val=60)
    parts = sorted([a, b, c], reverse=True)  # a >= b >= c
    E = a * b + b * c + c * a
    P_val = lambda lam: lam * lam * lam - Fraction(E, 1) * lam - Fraction(2 * a * b * c, 1)

    def bisect_root(lo, hi):
        flo = P_val(lo)
        fhi = P_val(hi)
        if flo == 0:
            return (lo, lo)
        if fhi == 0:
            return (hi, hi)
        if (flo < 0 and fhi < 0) or (flo > 0 and fhi > 0):
            raise ValueError("Bracket does not change sign")
        tol = Fraction(1, 10 ** digits)
        while hi - lo > tol:
            mid = (lo + hi) / Fraction(2, 1)
            fm = P_val(mid)
            if fm == 0:
                return (mid, mid)
            if (flo < 0 and fm < 0) or (flo > 0 and fm > 0):
                lo, flo = mid, fm
            else:
                hi, fhi = mid, fm
        return (lo, hi)

    # Positive root lambda_1 > sqrt(E) and <= a + b + c
    r1 = bisect_root(Fraction(0, 1), Fraction(a + b + c, 1))
    # Negative roots:
    # By interlacing with -diag(parts[0], parts[1], parts[2]):
    # -parts[0] <= lam_3 <= -parts[1] <= lam_2 <= -parts[2]
    # Handle equal parts directly!
    if parts[0] == parts[1] == parts[2]:
        k = Fraction(parts[0], 1)
        return (iv_const(4 * k * k), iv_const(k * k), iv_const(k * k))
    if parts[1] == parts[2]:
        # -parts[1] is an exact root! Remaining quadratic: lam^2 - parts[1]*lam - (E - parts[1]^2) = 0
        k = Fraction(parts[1], 1)
        # P(-k) = -k^3 + E*k - 2*parts[0]*k^2 = k*(2*parts[0]*k + k^2 - k^2 - 2*parts[0]*k) = 0!
        # Quotient: (lam^3 - E*lam - 2*a*b*c)/(lam + k) = lam^2 - k*lam - 2*parts[0]*k
        # Roots: (k +- sqrt(k^2 + 8*parts[0]*k)) / 2
        disc = k * k + Fraction(8 * parts[0], 1) * k
        sq = iv_sqrt(iv_const(disc), digits)
        lam1 = iv_div(iv_add(iv_const(k), sq), iv_const(2))
        lam3 = iv_div(iv_sub(iv_const(k), sq), iv_const(2))
        return (iv_pow_int(lam1, 2), iv_pow_int(lam3, 2), iv_const(k * k))
    if parts[0] == parts[1]:
        # -parts[0] is an exact root! Quotient: lam^2 - parts[0]*lam - 2*parts[0]*parts[2]
        k = Fraction(parts[0], 1)
        disc = k * k + Fraction(8 * parts[2], 1) * k
        sq = iv_sqrt(iv_const(disc), digits)
        lam1 = iv_div(iv_add(iv_const(k), sq), iv_const(2))
        lam2 = iv_div(iv_sub(iv_const(k), sq), iv_const(2))
        return (iv_pow_int(lam1, 2), iv_const(k * k), iv_pow_int(lam2, 2))
    # Distinct parts: strictly separated brackets
    r3 = bisect_root(Fraction(-parts[0], 1), Fraction(-parts[1], 1))
    r2 = bisect_root(Fraction(-parts[1], 1), Fraction(-parts[2], 1))
    return (iv_pow_int(r1, 2), iv_pow_int(r3, 2), iv_pow_int(r2, 2))


def run_section_2():
    print("--- Section 2: Theorem 2 (r=3 Refutation, Global Max on (2,4], n=3 Phase Diagram) ---")
    S3 = [
        [Q_ZERO, Q_ONE, Q_ONE],
        [Q_NEG_ONE, Q_ZERO, Q_ONE],
        [Q_NEG_ONE, Q_NEG_ONE, Q_ZERO],
    ]
    H3 = [[qis3_mul(Q_I, v) for v in row] for row in S3]

    # 2a. Exact blow-up spectrum of S3(a,b,c) and H3(a,b,c) for n = 3..10
    for n in range(3, 11):
        parts = turan_parts(n, 3)
        E = complete_multipartite_edges(parts)
        check(E == (n * n) // 3, f"t_3({n}) == floor({n}^2/3)")
        S_n = qis3_blowup(S3, parts)
        H_n = qis3_blowup(H3, parts)
        # Verify skew-symmetry of S_n and Hermiticity of H_n
        check(qis3_mat_transpose(S_n) == [[qis3_neg(v) for v in row] for row in S_n], f"S3 blowup n={n} skew-symmetric")
        check(qis3_mat_adjoint(H_n) == H_n, f"H3 blowup n={n} Hermitian")
        # Exact Gram charpoly = lambda^{n-2} * (lambda - E)^2
        G_S = qis3_mat_mul(qis3_mat_adjoint(S_n), S_n)
        G_H = qis3_mat_mul(qis3_mat_adjoint(H_n), H_n)
        check(G_S == G_H, f"n={n}: S3^* S3 == H3^* H3 identically")
        cp = qis3_charpoly(G_S)
        expected = [Q_ONE, qis3(-2 * E), qis3(E * E)] + [Q_ZERO for _ in range(n - 2)]
        check(cp == expected, f"S3 blowup n={n} exact Gram charpoly lambda^{n-2}*(lambda-{E})^2")

    # 2b. Exact Newton identities for K_{a,b,c}: w_2 = 2*E and w_4 = 2*E^2 (all balanced & unbalanced)
    test_triples = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 2, 1), (4, 2, 1), (5, 3, 2), (4, 4, 3)]
    for a, b, c in test_triples:
        E = a * b + b * c + c * a
        w2 = walk_count_matrix_trace((a, b, c), 2)
        w4 = walk_count_matrix_trace((a, b, c), 4)
        check(w2 == 2 * E, f"K_{a},{b},{c} exact w_2 = 2E")
        check(w4 == 2 * E * E, f"K_{a},{b},{c} exact w_4 = 2E^2")

    # 2c. Strict interval checks at sampled exponents p in {11/5, 5/2, 3, 7/2} (< 4),
    #     exact tie at p=4, and sampled p in {9/2, 5, 6} (> 4), across n = 3..12
    for n in range(3, 13):
        a, b, c = turan_parts(n, 3)
        E = a * b + b * c + c * a
        v1, v2, v3 = _cubic_roots_t3(a, b, c, digits=25)
        # Sanity check sum v_i contains 2E and sum v_i^2 contains 2E^2
        s1 = iv_add(iv_add(v1, v2), v3)
        s2 = iv_add(iv_add(iv_pow_int(v1, 2), iv_pow_int(v2, 2)), iv_pow_int(v3, 2))
        check(s1[0] <= 2 * E <= s1[1], f"T_3({n}) squared eig sum encloses 2E")
        check(s2[0] <= 2 * E * E <= s2[1], f"T_3({n}) 4th eig sum encloses 2E^2")
        for p_frac in (Fraction(11, 5), Fraction(5, 2), Fraction(3, 1), Fraction(7, 2)):
            q_iv = iv_const(p_frac / Fraction(2, 1))
            t3_pow = iv_add(iv_add(iv_pow(v1, q_iv, 22), iv_pow(v2, q_iv, 22)), iv_pow(v3, q_iv, 22))
            s3_pow = iv_mul(iv_const(2), iv_pow(iv_const(E), q_iv, 22))
            check(s3_pow[0] > t3_pow[1], f"n={n}, p={p_frac}: ||S3||_p^p > ||T3||_p^p strictly")
        for p_frac in (Fraction(9, 2), Fraction(5, 1), Fraction(6, 1)):
            q_iv = iv_const(p_frac / Fraction(2, 1))
            t3_pow = iv_add(iv_add(iv_pow(v1, q_iv, 22), iv_pow(v2, q_iv, 22)), iv_pow(v3, q_iv, 22))
            s3_pow = iv_mul(iv_const(2), iv_pow(iv_const(E), q_iv, 22))
            check(s3_pow[1] < t3_pow[0], f"n={n}, p={p_frac}: ||S3||_p^p < ||T3||_p^p strictly")

    # 2d. Complete n = 3 gauge-orbit A(phi) check across 5 exact angles in Q(i, sqrt(3)):
    # phi = 0 (c=1, K3), pi/3 (c=1/2), pi/2 (c=0), 2pi/3 (c=-1/2), pi (c=-1, S3)
    orbit_cases = [
        ("phi=0 (c=1)", Q_ONE, Fraction(1, 1)),
        ("phi=pi/3 (c=1/2)", Q_ZETA, Fraction(1, 2)),
        ("phi=pi/2 (c=0)", Q_I, Fraction(0, 1)),
        ("phi=2pi/3 (c=-1/2)", qis3(Fraction(-1, 2), 0, 0, Fraction(1, 2)), Fraction(-1, 2)),
        ("phi=pi (c=-1)", Q_NEG_ONE, Fraction(-1, 1)),
    ]
    p3_vals = []
    p5_vals = []
    p6_vals = []
    for label, e_iphi, cos_val in orbit_cases:
        A_phi = [
            [Q_ZERO, Q_ONE, Q_ONE],
            [Q_ONE, Q_ZERO, Q_ONE],
            [Q_ONE, e_iphi, Q_ZERO],
        ]
        G_phi = qis3_mat_mul(qis3_mat_adjoint(A_phi), A_phi)
        cp = qis3_charpoly(G_phi)
        # (t - 2)^3 - 3(t - 2) - 2c = t^3 - 6t^2 + 9t - (2 + 2c)
        expected = [Q_ONE, qis3(-6), qis3(9), qis3(-2 - 2 * cos_val)]
        check(cp == expected, f"A({label}) exact Gram charpoly t^3 - 6t^2 + 9t - (2+2c)")
        # Exact p = 4 invariance: tr(G^2) = 18
        tr2 = qis3_mat_trace(qis3_mat_mul(G_phi, G_phi))
        check(tr2 == qis3(18), f"A({label}) exact ||A||_4^4 == 18")
        # Exact p = 6 trace: tr(G^3) = 60 + 6*c (Newton: p1=6, p2=18, p3 = 6*18 - 9*6 + 3*(2+2c) = 108 - 54 + 6 + 6c = 60 + 6c!)
        tr3 = qis3_mat_trace(qis3_mat_mul(qis3_mat_mul(G_phi, G_phi), G_phi))
        check(tr3 == qis3(60 + 6 * cos_val), f"A({label}) exact ||A||_6^6 == 60 + 6c")
        p6_vals.append(Fraction(60, 1) + Fraction(6, 1) * cos_val)

        # Compute exact interval roots of t^3 - 6t^2 + 9t - (2 + 2c) = 0 for p=3 and p=5 monotonicity
        def poly_t(t):
            return t * t * t - Fraction(6, 1) * t * t + Fraction(9, 1) * t - (Fraction(2, 1) + Fraction(2, 1) * cos_val)
        if cos_val == 1:
            roots = (iv_const(4), iv_const(1), iv_const(1))
        elif cos_val == -1:
            roots = (iv_const(3), iv_const(3), iv_const(0))
        else:
            # 3 strictly separated roots in (0, 1), (1, 3), (3, 4)
            def bis(lo, hi):
                flo = poly_t(lo)
                tol = Fraction(1, 10 ** 22)
                while hi - lo > tol:
                    mid = (lo + hi) / Fraction(2, 1)
                    fm = poly_t(mid)
                    if fm == 0:
                        return (mid, mid)
                    if (flo < 0 and fm < 0) or (flo > 0 and fm > 0):
                        lo, flo = mid, fm
                    else:
                        hi = mid
                return (lo, hi)
            roots = (bis(Fraction(3, 1), Fraction(4, 1)), bis(Fraction(1, 1), Fraction(3, 1)), bis(Fraction(0, 1), Fraction(1, 1)))
        # p=3 (q=3/2) and p=5 (q=5/2)
        s_p3 = iv_const(0)
        s_p5 = iv_const(0)
        for rv in roots:
            if rv[1] > 0:
                sr = iv_sqrt(rv, 25)
                s_p3 = iv_add(s_p3, iv_mul(rv, sr))
                s_p5 = iv_add(s_p5, iv_mul(iv_pow_int(rv, 2), sr))
        p3_vals.append(s_p3)
        p5_vals.append(s_p5)

    # Verify strict monotonic increase of ||A||_3^3 as c decreases from 1 to -1,
    # and strict monotonic decrease of ||A||_5^5 and ||A||_6^6 as c decreases from 1 to -1
    for idx in range(len(orbit_cases) - 1):
        check(p3_vals[idx][1] < p3_vals[idx + 1][0], f"n=3 orbit p=3 strictly increases as c decreases (step {idx})")
        check(p5_vals[idx][0] > p5_vals[idx + 1][1], f"n=3 orbit p=5 strictly decreases as c decreases (step {idx})")
        check(p6_vals[idx] > p6_vals[idx + 1], f"n=3 orbit p=6 strictly decreases as c decreases (step {idx})")

    # 2e. Verify McCarthy/pinching midpoint-convexity (||X+Y||_4^4 + ||X-Y||_4^4)/2 >= ||X||_4^4 + ||Y||_4^4
    X = [[Q_ZERO, Q_ONE, Q_ONE], [Q_ONE, Q_ZERO, Q_ZERO], [Q_ONE, Q_ZERO, Q_ZERO]]
    Y = [[Q_ZERO, Q_ZERO, Q_ZERO], [Q_ZERO, Q_ZERO, Q_I], [Q_ZERO, qis3_neg(Q_I), Q_ZERO]]
    XpY = qis3_mat_add(X, Y)
    XmY = qis3_mat_add(X, [[qis3_neg(v) for v in row] for row in Y])
    def s4(M):
        G = qis3_mat_mul(qis3_mat_adjoint(M), M)
        return qis3_mat_trace(qis3_mat_mul(G, G))[0]
    check(s4(XpY) + s4(XmY) >= Fraction(2, 1) * (s4(X) + s4(Y)) and s4(Y) > 0, "Exact McCarthy midpoint convexity at p=4")


# =============================================================================
# Section 3: Theorem 3 — r=4 (All n>=4 Complex & n=4k Hermitian) and r=5 Complex
# =============================================================================

def _t4_squared_eigs_iv(n, digits=30):
    """Exact closed-form outward-rounded squared eigenvalues of T_4(n) (all 4 residue classes)."""
    n = _require_int(n, "n", min_val=4)
    digits = _require_int(digits, "digits", min_val=4, max_val=60)
    k, s = divmod(n, 4)
    fk = Fraction(k, 1)
    if s == 0:
        t4 = 6 * k * k
        return t4, (iv_const(9 * fk * fk), iv_const(fk * fk), iv_const(fk * fk), iv_const(fk * fk))
    if s == 1:
        t4 = 6 * k * k + 3 * k
        sq = iv_sqrt(iv_const(4 * fk * fk + 3 * fk), digits)
        l1 = iv_add(iv_const(fk), sq)
        l4 = iv_sub(iv_const(fk), sq)
        return t4, (iv_pow_int(l1, 2), iv_pow_int(l4, 2), iv_const(fk * fk), iv_const(fk * fk))
    if s == 2:
        t4 = 6 * k * k + 6 * k + 1
        sq = iv_sqrt(iv_const(16 * fk * fk + 16 * fk + Fraction(1, 1)), digits)
        l1 = iv_div(iv_add(iv_const(2 * fk + Fraction(1, 1)), sq), iv_const(2))
        l4 = iv_div(iv_sub(iv_const(2 * fk + Fraction(1, 1)), sq), iv_const(2))
        kp1 = fk + Fraction(1, 1)
        return t4, (iv_pow_int(l1, 2), iv_const(kp1 * kp1), iv_const(fk * fk), iv_pow_int(l4, 2))
    # s == 3
    t4 = 6 * k * k + 9 * k + 3
    kp1 = fk + Fraction(1, 1)
    sq = iv_sqrt(iv_const(4 * fk * fk + 5 * fk + Fraction(1, 1)), digits)
    l1 = iv_add(iv_const(kp1), sq)
    l4 = iv_sub(iv_const(kp1), sq)
    return t4, (iv_pow_int(l1, 2), iv_const(kp1 * kp1), iv_const(kp1 * kp1), iv_pow_int(l4, 2))


def run_section_3():
    print("--- Section 3: Theorem 3 (r=4 All-n Complex & Hermitian, and r=5 Complex Refutations) ---")
    # 3a. M4 blow-ups M4(a,b,c,d) exact Gram charpoly for n = 4..10
    M4 = [
        [Q_ZERO, Q_NEG_ONE, Q_ZETA_BAR, Q_ZETA],
        [Q_ONE, Q_ZERO, qis3_neg(Q_ZETA), Q_ZETA_BAR],
        [qis3_neg(Q_ZETA_BAR), Q_ZETA, Q_ZERO, Q_ONE],
        [qis3_neg(Q_ZETA), qis3_neg(Q_ZETA_BAR), Q_NEG_ONE, Q_ZERO],
    ]
    for n in range(4, 11):
        parts = turan_parts(n, 4)
        E = complete_multipartite_edges(parts)
        check(E == (3 * n * n) // 8, f"t_4({n}) == floor(3*{n}^2/8)")
        A_n = qis3_blowup(M4, parts)
        G_n = qis3_mat_mul(qis3_mat_adjoint(A_n), A_n)
        cp = qis3_charpoly(G_n)
        expected = [Q_ONE, qis3(-2 * E), qis3(E * E)] + [Q_ZERO for _ in range(n - 2)]
        check(cp == expected, f"M4 blowup n={n} exact Gram charpoly lambda^{n-2}*(lambda-{E})^2")

    # Rigorous pure-Fraction bracket for p_4^*: unique root of h(p/2) = (3/2)^{p/2} + 3*(1/6)^{p/2} - 2 = 0
    def h4_iv(p_frac):
        q = iv_const(p_frac / Fraction(2, 1))
        return iv_add(iv_pow(iv_const(Fraction(3, 2)), q, 28), iv_mul(iv_const(3), iv_pow(iv_const(Fraction(1, 6)), q, 28)))

    h4_lo = h4_iv(Fraction(273627, 100000))
    h4_hi = h4_iv(Fraction(273628, 100000))
    check(h4_lo[1] < Fraction(2, 1), "p_4^* lower bracket 2.73627: h(p/2) < 2 strictly")
    check(h4_hi[0] > Fraction(2, 1), "p_4^* upper bracket 2.73628: h(p/2) > 2 strictly")

    # All-n >= 4 uniform certification on p in (2, 5/2]:
    # 0. Exact symbolic verification over Z[k] of the s = 1, 2, 3 quadratic-bound differences for x_1(n) <= 3/2:
    #    s=1 (cleared factor 4): (8k^2 + 3k)^2 - 16k^2(4k^2 + 3k) = 9k^2
    #    s=2: (8k^2 + 8k + 2)^2 - (2k + 1)^2(16k^2 + 16k + 1) = 12k^2 + 12k + 3 = 3(2k + 1)^2
    #    s=3 (cleared factor 4): (8k^2 + 13k + 5)^2 - 16(k + 1)^2(4k^2 + 5k + 1) = 9(k + 1)^2
    rhs_s1 = {(2, 0, 0, 0): 8, (1, 0, 0, 0): 3}
    lhs_s1 = mpoly_mul({(2, 0, 0, 0): 16}, {(2, 0, 0, 0): 4, (1, 0, 0, 0): 3})
    check(mpoly_add(mpoly_mul(rhs_s1, rhs_s1), lhs_s1, -1) == {(2, 0, 0, 0): 9}, "s=1 tail identity: (8k^2+3k)^2 - 16k^2(4k^2+3k) == 9k^2")
    two_k_p1 = {(1, 0, 0, 0): 2, (0, 0, 0, 0): 1}
    rhs_s2 = {(2, 0, 0, 0): 8, (1, 0, 0, 0): 8, (0, 0, 0, 0): 2}
    lhs_s2 = mpoly_mul(mpoly_mul(two_k_p1, two_k_p1), {(2, 0, 0, 0): 16, (1, 0, 0, 0): 16, (0, 0, 0, 0): 1})
    diff_s2 = mpoly_add(mpoly_mul(rhs_s2, rhs_s2), lhs_s2, -1)
    check(diff_s2 == {(2, 0, 0, 0): 12, (1, 0, 0, 0): 12, (0, 0, 0, 0): 3}, "s=2 tail identity: (8k^2+8k+2)^2 - (2k+1)^2(16k^2+16k+1) == 12k^2+12k+3")
    check(diff_s2 == mpoly_mul({(0, 0, 0, 0): 3}, mpoly_mul(two_k_p1, two_k_p1)), "s=2 tail identity == 3*(2k+1)^2 > 0")
    kp1_poly = {(1, 0, 0, 0): 1, (0, 0, 0, 0): 1}
    rhs_s3 = {(2, 0, 0, 0): 8, (1, 0, 0, 0): 13, (0, 0, 0, 0): 5}
    lhs_s3 = mpoly_mul({(0, 0, 0, 0): 16}, mpoly_mul(mpoly_mul(kp1_poly, kp1_poly), {(2, 0, 0, 0): 4, (1, 0, 0, 0): 5, (0, 0, 0, 0): 1}))
    check(
        mpoly_add(mpoly_mul(rhs_s3, rhs_s3), lhs_s3, -1) == mpoly_mul({(0, 0, 0, 0): 9}, mpoly_mul(kp1_poly, kp1_poly)),
        "s=3 tail identity: (8k^2+13k+5)^2 - 16(k+1)^2(4k^2+5k+1) == 9(k+1)^2",
    )

    # 1. Verify tail bound for k >= 7: (k+1)^2 / (6*k^2) <= 64/294 = 32/147 < 11/50
    check(Fraction(64, 294) < Fraction(11, 50), "Tail k>=7 interlacing bound: 64/294 < 11/50")
    # 2. Verify tail convex envelope at q = 5/4 (p = 5/2): (3/2)^{5/4} + 2*(11/50)^{5/4} + (3/50)^{5/4} < 1992/1000 < 2
    q54 = iv_const(Fraction(5, 4))
    g_tail = iv_add(
        iv_pow(iv_const(Fraction(3, 2)), q54, 26),
        iv_add(
            iv_mul(iv_const(2), iv_pow(iv_const(Fraction(11, 50)), q54, 26)),
            iv_pow(iv_const(Fraction(3, 50)), q54, 26),
        ),
    )
    check(g_tail[1] < Fraction(1992, 1000), "Tail k>=7 (n>=28) envelope g(5/4) < 1992/1000 < 2 strictly")
    # 3. Verify closed-form algebraic identities and f_n(5/4) < 2 for ALL n = 4..27
    for n in range(4, 28):
        t4, v_ivs = _t4_squared_eigs_iv(n, digits=26)
        # Cross-check exact trace w_2 and w_4 against closed-form formulas
        parts = turan_parts(n, 4)
        w2 = walk_count_matrix_trace(parts, 2)
        w4 = walk_count_matrix_trace(parts, 4)
        check(w2 == 2 * t4, f"T_4({n}) w_2 == 2*t_4")
        s1 = iv_const(0)
        s2 = iv_const(0)
        f54 = iv_const(0)
        for vi in v_ivs:
            s1 = iv_add(s1, vi)
            s2 = iv_add(s2, iv_pow_int(vi, 2))
            xi = iv_div(vi, iv_const(t4))
            f54 = iv_add(f54, iv_pow(xi, q54, 24))
        check(s1[0] <= w2 <= s1[1], f"T_4({n}) closed-form squared eigs match w_2")
        check(s2[0] <= w4 <= s2[1], f"T_4({n}) closed-form 4th powers match w_4")
        check(iv_div(v_ivs[0], iv_const(t4))[1] <= Fraction(3, 2), f"T_4({n}) x_1 <= 3/2")
        check(f54[1] < Fraction(2, 1), f"T_4({n}) f_n(5/4) < 2 strictly (certifies all p in (2, 5/2])")

    # 3b. r = 4 Hermitian witness H_4 over Q(i, sqrt(3))
    H4 = [
        [Q_ZERO, Q_ONE, Q_ONE, Q_ONE],
        [Q_ONE, Q_ZERO, Q_ZETA_BAR, Q_ZETA_BAR],
        [Q_ONE, Q_ZETA, Q_ZERO, Q_ZETA_BAR],
        [Q_ONE, Q_ZETA, Q_ZETA, Q_ZERO],
    ]
    check(qis3_mat_adjoint(H4) == H4, "H4 is exactly Hermitian")
    for i in range(4):
        for j in range(4):
            check(qis3_abs_sq(H4[i][j]) == (Q_ZERO if i == j else Q_ONE), f"|H4[{i},{j}]|^2 exact")
    cp_H4 = qis3_charpoly(H4)
    # lambda*(lambda + 2)*(lambda^2 - 2*lambda - 2) = lambda^4 - 6*lambda^2 - 4*lambda
    expected_H4 = [Q_ONE, Q_ZERO, qis3(-6), qis3(-4), Q_ZERO]
    check(cp_H4 == expected_H4, "H4 exact charpoly is lambda*(lambda+2)*(lambda^2 - 2*lambda - 2)")

    # Exact squared eigenvalues of H4: 4 + 2*sqrt(3), 4, 4 - 2*sqrt(3), 0
    s3_iv = iv_sqrt(iv_const(3), 30)
    h4_v1 = iv_add(iv_const(4), iv_mul(iv_const(2), s3_iv))
    h4_v2 = iv_const(4)
    h4_v3 = iv_sub(iv_const(4), iv_mul(iv_const(2), s3_iv))
    # Derivative F_H'(1) = sum v_i ln(v_i) - 9*ln(9) > 0
    d_H4 = iv_sub(
        iv_add(
            iv_add(iv_mul(h4_v1, iv_ln(h4_v1, 28)), iv_mul(h4_v2, iv_ln(h4_v2, 28))),
            iv_mul(h4_v3, iv_ln(h4_v3, 28)),
        ),
        iv_mul(iv_const(9), iv_ln(iv_const(9), 28)),
    )
    check(d_H4[0] > Fraction(4, 10), "F_H'(1) = sum v_i ln(v_i) - 9 ln(9) > 4/10 > 0 strictly")

    def FH_iv(p_frac):
        q = iv_const(p_frac / Fraction(2, 1))
        lhs = iv_add(iv_add(iv_pow(h4_v1, q, 28), iv_pow(h4_v2, q, 28)), iv_pow(h4_v3, q, 28))
        rhs = iv_add(iv_pow(iv_const(9), q, 28), iv_const(3))
        return iv_sub(lhs, rhs)

    check(FH_iv(Fraction(226664, 100000))[0] > 0, "p_{4,Herm}^* lower bracket 2.26664: F_H > 0 strictly")
    check(FH_iv(Fraction(226665, 100000))[1] < 0, "p_{4,Herm}^* upper bracket 2.26665: F_H < 0 strictly")

    # 3c. r = 5 Complex skew-symmetric witness A_5 over Q(i, sqrt(3)) using z = exp(i*pi/6)
    z1 = Q_Z12
    zm1 = qis3_conj(Q_Z12)
    z3 = qis3_pow(Q_Z12, 3)
    z4 = qis3_pow(Q_Z12, 4)
    check(z3 == Q_I, "z^3 == i exactly")
    check(qis3_pow(Q_Z12, 12) == Q_ONE, "z^12 == 1 exactly")
    A5 = [
        [Q_ZERO, Q_ONE, Q_ONE, Q_ONE, Q_ONE],
        [Q_NEG_ONE, Q_ZERO, zm1, z3, z1],
        [Q_NEG_ONE, qis3_neg(zm1), Q_ZERO, z4, z3],
        [Q_NEG_ONE, qis3_neg(z3), qis3_neg(z4), Q_ZERO, zm1],
        [Q_NEG_ONE, qis3_neg(z1), qis3_neg(z3), qis3_neg(zm1), Q_ZERO],
    ]
    check(qis3_mat_transpose(A5) == [[qis3_neg(v) for v in row] for row in A5], "A5 is exactly skew-symmetric")
    for i in range(5):
        for j in range(5):
            check(qis3_abs_sq(A5[i][j]) == (Q_ZERO if i == j else Q_ONE), f"|A5[{i},{j}]|^2 exact")

    G5 = qis3_mat_mul(qis3_mat_adjoint(A5), A5)
    cp_G5 = qis3_charpoly(G5)
    # Expected: lambda * (lambda^2 - 10*lambda + (12 - 6*sqrt(3)))^2
    quad5 = [Q_ONE, qis3(-10), qis3(12, -6, 0, 0)]
    expected_G5 = qis3_poly_mul(qis3_poly_mul(quad5, quad5), [Q_ONE, Q_ZERO])
    check(cp_G5 == expected_G5, "A5 exact Gram charpoly is lambda*(lambda^2 - 10*lambda + 12 - 6*sqrt(3))^2")

    # Exact squared singular values: lam_+- = 5 +- sqrt(13 + 6*sqrt(3)), each mult 2
    disc5 = iv_add(iv_const(13), iv_mul(iv_const(6), s3_iv))
    sq_disc5 = iv_sqrt(disc5, 32)
    lam_p = iv_add(iv_const(5), sq_disc5)
    lam_m = iv_sub(iv_const(5), sq_disc5)
    check(lam_m[0] > 0, "A5 smaller squared singular value lam_- > 0")
    # Derivative F_5'(1) = 2*(lam_+ ln(lam_+) + lam_- ln(lam_-)) - 16*ln(16) > 212/10000 > 0
    d_A5 = iv_sub(
        iv_mul(iv_const(2), iv_add(iv_mul(lam_p, iv_ln(lam_p, 30)), iv_mul(lam_m, iv_ln(lam_m, 30)))),
        iv_mul(iv_const(16), iv_ln(iv_const(16), 30)),
    )
    check(d_A5[0] > Fraction(212, 10000), "F_5'(1) = 2*(lam_+ ln(lam_+) + lam_- ln(lam_-)) - 16 ln(16) > 212/10000 > 0 strictly")

    def F5_iv(p_frac):
        q = iv_const(p_frac / Fraction(2, 1))
        lhs = iv_mul(iv_const(2), iv_add(iv_pow(lam_p, q, 30), iv_pow(lam_m, q, 30)))
        rhs = iv_add(iv_pow(iv_const(16), q, 30), iv_const(4))
        return iv_sub(lhs, rhs)

    check(F5_iv(Fraction(200444, 100000))[0] > 0, "p_5^* lower bracket 2.00444: F_5 > 0 strictly")
    check(F5_iv(Fraction(200445, 100000))[1] < 0, "p_5^* upper bracket 2.00445: F_5 < 0 strictly")


# =============================================================================
# Section 4: Theorem 4 — All-Even-Integer Theorem, Equality Classification, & Coulson Decomposition
# =============================================================================

def run_section_4():
    print("--- Section 4: Theorem 4 (C_{2m}-Path Decomposition, Equality Classification, Coulson Decomposition) ---")
    # 4a. Verify C_{2m}-path decomposition polynomial in u = x^2 - t^2 matches exact matrix trace
    #     and has all nonnegative coefficients with positive leading coefficient 2*u^m
    decomp_tests = [
        (1, (4, 2), ()),
        (2, (5, 1), ()),
        (2, (4, 2), (3,)),
        (3, (5, 1), (2,)),
        (3, (4, 2), (3, 1)),
        (4, (3, 1), (2,)),
        (2, (5, 3), (2, 1, 4)),
    ]
    for m, (n1, n2), rest in decomp_tests:
        x_double = n1 + n2
        poly_u = c2m_path_decomp_poly_in_u(m, x_double, rest)
        check(poly_u.get(m, Fraction(0, 1)) == Fraction(2, 1), f"m={m}, rest={rest}: leading u^m coeff == 2")
        all_nonneg = all(c >= 0 for c in poly_u.values())
        check(all_nonneg, f"m={m}, rest={rest}: all u-polynomial coeffs nonnegative")
        # Compare against exact matrix trace for both unbalanced (n1, n2) and balanced shift (n1-1, n2+1)
        val_unb = eval_u_poly(poly_u, n1 * n2)
        tr_unb = walk_count_matrix_trace((n1, n2) + rest, 2 * m)
        check(val_unb == Fraction(tr_unb, 1), f"m={m}, ({n1},{n2})+{rest}: C_2m decomp == matrix trace")
        if n1 >= n2 + 2:
            val_sh = eval_u_poly(poly_u, (n1 - 1) * (n2 + 1))
            tr_sh = walk_count_matrix_trace((n1 - 1, n2 + 1) + rest, 2 * m)
            check(val_sh == Fraction(tr_sh, 1), f"m={m}, shifted ({n1-1},{n2+1})+{rest}: C_2m decomp == trace")
            check(tr_sh > tr_unb, f"m={m}, ({n1},{n2})+{rest}: Robin Hood strictly increases w_{2*m}")

    # Verify strict Turan optimality across ALL partitions of n into <= r parts (including empty parts!)
    for r, n in ((3, 6), (3, 7), (4, 7), (4, 8), (5, 8)):
        bal = turan_parts(n, r)
        for m in (2, 3):
            w_bal = walk_count_matrix_trace(bal, 2 * m)
            # Generate unbalanced partitions of n into r nonnegative parts
            def gen_parts(rem, k, mx):
                if k == 1:
                    if rem <= mx:
                        yield (rem,)
                    return
                for v in range(min(rem, mx), -1, -1):
                    for tail in gen_parts(rem - v, k - 1, v):
                        yield (v,) + tail
            for pt in gen_parts(n, r, n):
                if tuple(sorted(pt, reverse=True)) == bal:
                    continue
                w_pt = walk_count_matrix_trace(pt, 2 * m)
                check(w_pt < w_bal, f"r={r}, n={n}, p={2*m}: K_{pt} strictly < T_{r}({n})")

    # 4b. Even-integer equality classification checks
    # At r=3, n=4, p=4: genuine refutation of Conjecture 4.42's equality clause via single undirected edge flip
    # on alternating 4-cycle (0, 2, 1, 3) of T_3(4) = K_{2,1,1} (parts {0,1}, {2}, {3}):
    T3_4 = [
        [Q_ZERO, Q_ZERO, Q_ONE, Q_ONE],
        [Q_ZERO, Q_ZERO, Q_ONE, Q_ONE],
        [Q_ONE, Q_ONE, Q_ZERO, Q_ONE],
        [Q_ONE, Q_ONE, Q_ONE, Q_ZERO],
    ]
    A_t3_4_flip = [
        [Q_ZERO, Q_ZERO, Q_NEG_ONE, Q_ONE],
        [Q_ZERO, Q_ZERO, Q_ONE, Q_ONE],
        [Q_NEG_ONE, Q_ONE, Q_ZERO, Q_ONE],
        [Q_ONE, Q_ONE, Q_ONE, Q_ZERO],
    ]
    check(qis3_mat_transpose(A_t3_4_flip) == A_t3_4_flip, "r=3, n=4 single-edge flip witness is real symmetric")
    for i in range(4):
        for j in range(4):
            check(qis3_abs_sq(A_t3_4_flip[i][j]) == qis3_abs_sq(T3_4[i][j]), f"|A_t3_4_flip[{i},{j}]|^2 == A(T_3(4))[{i},{j}]")
    G_T3_4 = qis3_mat_mul(qis3_mat_adjoint(T3_4), T3_4)
    G_flip_4 = qis3_mat_mul(qis3_mat_adjoint(A_t3_4_flip), A_t3_4_flip)
    tr4_T3_4 = qis3_mat_trace(qis3_mat_mul(G_T3_4, G_T3_4))
    tr4_flip_4 = qis3_mat_trace(qis3_mat_mul(G_flip_4, G_flip_4))
    check(tr4_T3_4 == qis3(50), "||T_3(4)||_4^4 == 50")
    check(tr4_flip_4 == qis3(34) and 34 < 50, "r=3, n=4, p=4 single-edge flip has ||A||_4^4 == 34 < 50 == ||T_3(4)||_4^4")

    # At r=3, m=3 (p=6): S3(a,b,c) strictly < T_3(n) for n=3..7
    for n in range(3, 8):
        parts = turan_parts(n, 3)
        E = complete_multipartite_edges(parts)
        s3_p6 = 2 * (E ** 3)
        t3_p6 = walk_count_matrix_trace(parts, 6)
        check(s3_p6 < t3_p6, f"r=3, n={n}, p=6: ||S3||_6^6 = {s3_p6} < {t3_p6} = ||T_3||_6^6")
    # At r=4, m=2 (p=4): ||M4||_4^4 = 72 < 84 = ||K4||_4^4 and ||H4||_4^4 = 72 < 84 = ||K4||_4^4
    M4 = [
        [Q_ZERO, Q_NEG_ONE, Q_ZETA_BAR, Q_ZETA],
        [Q_ONE, Q_ZERO, qis3_neg(Q_ZETA), Q_ZETA_BAR],
        [qis3_neg(Q_ZETA_BAR), Q_ZETA, Q_ZERO, Q_ONE],
        [qis3_neg(Q_ZETA), qis3_neg(Q_ZETA_BAR), Q_NEG_ONE, Q_ZERO],
    ]
    H4 = [
        [Q_ZERO, Q_ONE, Q_ONE, Q_ONE],
        [Q_ONE, Q_ZERO, Q_ZETA_BAR, Q_ZETA_BAR],
        [Q_ONE, Q_ZETA, Q_ZERO, Q_ZETA_BAR],
        [Q_ONE, Q_ZETA, Q_ZETA, Q_ZERO],
    ]
    G_M4 = qis3_mat_mul(qis3_mat_adjoint(M4), M4)
    G_H4 = qis3_mat_mul(qis3_mat_adjoint(H4), H4)
    check(qis3_mat_trace(qis3_mat_mul(G_M4, G_M4)) == qis3(72), "||M4||_4^4 == 72 < 84 == ||K4||_4^4")
    check(qis3_mat_trace(qis3_mat_mul(G_H4, G_H4)) == qis3(72), "||H4||_4^4 == 72 < 84 == ||K4||_4^4")
    check(walk_count_matrix_trace((1, 1, 1, 1), 4) == 84, "||K4||_4^4 == 84")
    # Gauge-equivalence identity for r >= 4 at p = 4: D_0 K_4 D_0 with D_0 = diag(c^{-1/2}, c^{1/2}, c^{1/2}, c^{1/2})
    # Test at c = zeta^2 (so c^{1/2} = zeta, c^{-1/2} = bar(zeta)):
    D0 = [Q_ZETA_BAR, Q_ZETA, Q_ZETA, Q_ZETA]
    c_val = qis3_mul(Q_ZETA, Q_ZETA)
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            prod = qis3_mul(D0[i], D0[j])
            expected = Q_ONE if (i == 0 or j == 0) else c_val
            check(prod == expected, f"r=4 holonomy gauge D0 K4 D0 entry ({i},{j}) exact")

    # 4c. Exact Symbolic Multivariate Polynomial Nonnegative-Decomposition Verification for Theorem 4(3): Q == Q1 and Q == Q2!
    # Variables: (a, b, x, s)
    P1 = {(0, 0, 0, 0): 1}
    P2 = {(0, 0, 0, 0): 2}
    P3 = {(0, 0, 0, 0): 3}
    P4 = {(0, 0, 0, 0): 4}
    PA = {(1, 0, 0, 0): 1}
    PB = {(0, 1, 0, 0): 1}
    PX = {(0, 0, 1, 0): 1}
    PS = {(0, 0, 0, 1): 1}

    PR = mpoly_add(mpoly_mul(PA, PA), mpoly_mul(PB, PB))  # R = a^2 + b^2
    # Re(N) = s*(1 + a) + (1 - a) + 2*b*x
    rN = mpoly_add(
        mpoly_add(mpoly_mul(PS, mpoly_add(P1, PA)), mpoly_add(P1, PA, -1)),
        mpoly_mul(P2, mpoly_mul(PB, PX)),
    )
    # Im(N) = b*(1 - s) + 2*a*x
    iN = mpoly_add(mpoly_mul(PB, mpoly_add(P1, PS, -1)), mpoly_mul(P2, mpoly_mul(PA, PX)))
    # Q = Re(N)^2 + Im(N)^2 - (Re(N)*(1 + a) - Im(N)*b)
    Q_poly = mpoly_add(
        mpoly_add(mpoly_mul(rN, rN), mpoly_mul(iN, iN)),
        mpoly_add(mpoly_mul(rN, mpoly_add(P1, PA)), mpoly_mul(iN, PB), -1),
        -1,
    )

    # Common terms: 4*(x^2 - s)*R + 2*b*x*(1 + 2*s)
    common = mpoly_add(
        mpoly_mul(P4, mpoly_mul(mpoly_add(mpoly_mul(PX, PX), PS, -1), PR)),
        mpoly_mul(P2, mpoly_mul(PB, mpoly_mul(PX, mpoly_add(P1, mpoly_mul(P2, PS))))),
    )
    factor_s = mpoly_add(mpoly_add(P2, PS), mpoly_mul(PS, PS))  # 2 + s + s^2

    # Q1 (for 0 <= a <= 1): common + (R - a)*(2 + s + s^2) + s*(1 - a) + s^2*(1 + 3*a)
    Q1_poly = mpoly_add(
        common,
        mpoly_add(
            mpoly_mul(mpoly_add(PR, PA, -1), factor_s),
            mpoly_add(
                mpoly_mul(PS, mpoly_add(P1, PA, -1)),
                mpoly_mul(mpoly_mul(PS, PS), mpoly_add(P1, mpoly_mul(P3, PA))),
            ),
        ),
    )
    # Q2 (for a >= 1): common + b^2*(2 + s + s^2) + 2*a*(a - 1) + s*(a - 1)^2 + s^2*(a + 1)^2
    am1 = mpoly_add(PA, P1, -1)
    ap1 = mpoly_add(PA, P1)
    Q2_poly = mpoly_add(
        common,
        mpoly_add(
            mpoly_mul(mpoly_mul(PB, PB), factor_s),
            mpoly_add(
                mpoly_mul(P2, mpoly_mul(PA, am1)),
                mpoly_add(
                    mpoly_mul(PS, mpoly_mul(am1, am1)),
                    mpoly_mul(mpoly_mul(PS, PS), mpoly_mul(ap1, ap1)),
                ),
            ),
        ),
    )
    check(Q_poly == Q1_poly, "Exact symbolic nonnegative-decomposition identity Q(a,b,x,s) == Q1(a,b,x,s) over Z[a,b,x,s]")
    check(Q_poly == Q2_poly, "Exact symbolic nonnegative-decomposition identity Q(a,b,x,s) == Q2(a,b,x,s) over Z[a,b,x,s]")

    # Exact verification of the linear-in-t^2 determinant identity P(iy) = A(y) - t^2 * B(y)
    # and a^2 + b^2 >= a on concrete rational instances over Q(i) (embedded in Q(i, sqrt(3)))
    def q_real(val):
        return qis3(val, 0, 0, 0)

    def q_imag(val):
        return qis3(0, 0, val, 0)

    def poly_eval_qis3(coeffs, lam):
        acc = Q_ZERO
        for c in coeffs:
            acc = qis3_add(qis3_mul(acc, lam), c)
        return acc

    for x_val, t_val, y_val, rest in (
        (Fraction(5, 1), Fraction(2, 1), Fraction(3, 1), (Fraction(2, 1),)),
        (Fraction(7, 2), Fraction(3, 2), Fraction(5, 2), (Fraction(1, 1), Fraction(4, 1))),
        (Fraction(4, 1), Fraction(3, 1), Fraction(2, 1), (Fraction(3, 1), Fraction(5, 1), Fraction(1, 1))),
    ):
        n1 = x_val + t_val
        n2 = x_val - t_val
        all_n = (n1, n2) + rest
        r_len = len(all_n)
        # Non-symmetric quotient matrix M_ij = all_n[j] if i != j else 0 has exact charpoly P(lam) = det(lam*I - Q)
        M_q = [[q_real(all_n[j]) if i != j else Q_ZERO for j in range(r_len)] for i in range(r_len)]
        cp_M = qis3_charpoly(M_q)
        iy = q_imag(y_val)
        P_direct = poly_eval_qis3(cp_M, iy)

        # Analytic formula: P(iy) = C_rest * [ ((iy+x)^2 - t^2)*(R - 2) + 2*iy*(iy+x) ]
        C_rest = Q_ONE
        R_sum = Q_ZERO
        for nj in rest:
            iy_p_nj = qis3_add(iy, q_real(nj))
            C_rest = qis3_mul(C_rest, iy_p_nj)
            R_sum = qis3_add(R_sum, qis3_mul(q_real(nj), qis3_inv(iy_p_nj)))
        R_minus_2 = qis3_sub(Q_NEG_ONE, R_sum)  # (1 - R_sum) - 2 = -1 - R_sum
        iy_p_x = qis3_add(iy, q_real(x_val))
        bracket = qis3_add(
            qis3_mul(qis3_sub(qis3_mul(iy_p_x, iy_p_x), q_real(t_val * t_val)), R_minus_2),
            qis3_mul(qis3_mul(q_real(2), iy), iy_p_x),
        )
        P_formula = qis3_mul(C_rest, bracket)
        check(P_direct == P_formula, f"Exact P(iy) = A(y) - t^2 B(y) identity for x={x_val}, t={t_val}, y={y_val}, rest={rest}")

        # Verify a_j^2 + b_j^2 == a_j and a^2 + b^2 >= a
        a_tot = Fraction(0, 1)
        b_tot = Fraction(0, 1)
        for nj in rest:
            nt = nj / y_val
            aj = (nt * nt) / (Fraction(1, 1) + nt * nt)
            bj = nt / (Fraction(1, 1) + nt * nt)
            check(aj * aj + bj * bj == aj, f"Exact a_j^2 + b_j^2 == a_j for n_j/y={nt}")
            a_tot += aj
            b_tot += bj
        check(a_tot * a_tot + b_tot * b_tot >= a_tot, f"Exact R = a^2 + b^2 >= a for rest={rest}, y={y_val}")


def main():
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    total = _PASS_COUNT + _FAIL_COUNT
    print(f"\nSUMMARY: {_PASS_COUNT}/{total} checks passed, {_FAIL_COUNT} failed.")
    if _FAIL_COUNT != 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
