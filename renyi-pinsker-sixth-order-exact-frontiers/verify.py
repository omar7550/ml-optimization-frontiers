"""Exact pure-stdlib machine verification for:

  Exact Renyi-Pinsker Phase Transitions and Sixth-Order Rational Lower Bounds:
  Complete Resolution of Gilardoni's Open Questions

Zero floats, zero assertions (-O safe), zero third-party packages.
Every algebraic certificate, Bernstein positivity proof, Q(sqrt(5)) identity,
and outward-rounded interval enclosure is verified over exact Fraction arithmetic.
"""

from fractions import Fraction
import math
import sys


# =============================================================================
# Verification harness (no assert statements; -O safe)
# =============================================================================

_CHECKS_PASSED = 0
_CHECKS_FAILED = 0


def check(cond, msg):
    global _CHECKS_PASSED, _CHECKS_FAILED
    if not isinstance(cond, bool):
        _CHECKS_FAILED += 1
        raise RuntimeError(f"FAIL (non-bool condition): {msg}")
    if cond:
        _CHECKS_PASSED += 1
    else:
        _CHECKS_FAILED += 1
        raise RuntimeError(f"FAIL: {msg}")


def expect_error(fn, *args, exc_type=(TypeError, ValueError, ZeroDivisionError), msg="", **kwargs):
    caught = None
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        caught = exc
    check(isinstance(caught, exc_type), f"expect_error rejected: {msg}")


# =============================================================================
# Strict fail-closed validators & exact Fraction / interval arithmetic
# =============================================================================

def as_frac(x):
    if isinstance(x, bool) or not isinstance(x, (int, Fraction)):
        raise TypeError(f"Expected int or Fraction, got {type(x).__name__}")
    return Fraction(x)


def check_int(n, min_val=None, max_val=None, name="n"):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"{name} must be int, got {type(n).__name__}")
    if min_val is not None and n < min_val:
        raise ValueError(f"{name}={n} must be >= {min_val}")
    if max_val is not None and n > max_val:
        raise ValueError(f"{name}={n} must be <= {max_val}")
    return n


def check_iv(iv):
    if not isinstance(iv, tuple) or len(iv) != 2:
        raise TypeError("Interval must be a 2-tuple of Fraction/int")
    lo = as_frac(iv[0])
    hi = as_frac(iv[1])
    if lo > hi:
        raise ValueError(f"Reversed interval: [{lo}, {hi}]")
    return (lo, hi)


def iv_const(x):
    fx = as_frac(x)
    return (fx, fx)


def iv_add(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    return (a0 + b0, a1 + b1)


def iv_sub(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    return (a0 - b1, a1 - b0)


def iv_mul(a, b):
    a0, a1 = check_iv(a)
    b0, b1 = check_iv(b)
    prods = (a0 * b0, a0 * b1, a1 * b0, a1 * b1)
    return (min(prods), max(prods))


def iv_inv(a):
    a0, a1 = check_iv(a)
    if a0 <= 0 <= a1:
        raise ZeroDivisionError("Interval contains zero in iv_inv")
    return (Fraction(1) / a1, Fraction(1) / a0)


def iv_div(a, b):
    return iv_mul(a, iv_inv(b))


def iv_trunc(a, bits=96):
    a0, a1 = check_iv(a)
    bits = check_int(bits, min_val=16, max_val=512, name="bits")
    denom = 1 << bits
    lo_num = (a0.numerator * denom) // a0.denominator
    hi_num = -((-a1.numerator * denom) // a1.denominator)
    return (Fraction(lo_num, denom), Fraction(hi_num, denom))


def iv_atanh_pt(z, terms=24):
    fz = as_frac(z)
    terms = check_int(terms, min_val=2, max_val=200, name="terms")
    if abs(fz) >= Fraction(1, 2):
        raise ValueError("iv_atanh_pt requires |z| < 1/2")
    s = Fraction(0)
    zp = fz
    z2 = fz * fz
    for j in range(terms):
        s += zp / Fraction(2 * j + 1)
        zp *= z2
    rem = abs(zp) / (Fraction(2 * terms + 1) * (Fraction(1) - z2))
    return (s - rem, s + rem)


def _compute_ln2():
    ah = iv_atanh_pt(Fraction(1, 3), terms=32)
    return iv_trunc((Fraction(2) * ah[0], Fraction(2) * ah[1]), bits=112)


LN2_IV = _compute_ln2()


def iv_log_pt(x, terms=24, bits=96):
    fx = as_frac(x)
    terms = check_int(terms, min_val=2, max_val=200, name="terms")
    bits = check_int(bits, min_val=16, max_val=512, name="bits")
    if fx <= 0:
        raise ValueError("iv_log_pt requires x > 0")
    k = 0
    y = fx
    while y > Fraction(4, 3):
        y = y / Fraction(2)
        k += 1
    while y < Fraction(2, 3):
        y = y * Fraction(2)
        k -= 1
    z = (y - Fraction(1)) / (y + Fraction(1))
    ah = iv_atanh_pt(z, terms=terms)
    base = (Fraction(2) * ah[0], Fraction(2) * ah[1])
    if k >= 0:
        out = (base[0] + Fraction(k) * LN2_IV[0], base[1] + Fraction(k) * LN2_IV[1])
    else:
        out = (base[0] + Fraction(k) * LN2_IV[1], base[1] + Fraction(k) * LN2_IV[0])
    return iv_trunc(out, bits=bits)


def iv_log(a, terms=24, bits=96):
    a0, a1 = check_iv(a)
    terms = check_int(terms, min_val=2, max_val=200, name="terms")
    bits = check_int(bits, min_val=16, max_val=512, name="bits")
    if a0 <= 0:
        raise ValueError("iv_log requires strictly positive interval")
    lo = iv_log_pt(a0, terms=terms, bits=bits)[0]
    hi = iv_log_pt(a1, terms=terms, bits=bits)[1]
    return (lo, hi)


def iv_exp_pt(x, terms=22, bits=96):
    fx = as_frac(x)
    terms = check_int(terms, min_val=2, max_val=200, name="terms")
    bits = check_int(bits, min_val=16, max_val=512, name="bits")
    k = 0
    y = fx
    while abs(y) > Fraction(1, 4):
        y = y / Fraction(2)
        k += 1
    s = Fraction(0)
    term = Fraction(1)
    for n in range(terms):
        s += term
        term = term * y / Fraction(n + 1)
    rem = abs(term) / (Fraction(1) - abs(y) / Fraction(terms + 1))
    iv = (s - rem, s + rem)
    for _ in range(k):
        iv = iv_trunc(iv_mul(iv, iv), bits=bits)
    return iv_trunc(iv, bits=bits)


def iv_exp(a, terms=22, bits=96):
    a0, a1 = check_iv(a)
    terms = check_int(terms, min_val=2, max_val=200, name="terms")
    bits = check_int(bits, min_val=16, max_val=512, name="bits")
    lo = iv_exp_pt(a0, terms=terms, bits=bits)[0]
    hi = iv_exp_pt(a1, terms=terms, bits=bits)[1]
    return (lo, hi)


def iv_pow(base_iv, exp_iv, terms=24, bits=96):
    base_iv = check_iv(base_iv)
    exp_iv = check_iv(exp_iv)
    terms = check_int(terms, min_val=2, max_val=200, name="terms")
    bits = check_int(bits, min_val=16, max_val=512, name="bits")
    if base_iv[0] <= 0:
        raise ValueError("iv_pow requires strictly positive base interval")
    return iv_exp(iv_mul(exp_iv, iv_log(base_iv, terms=terms, bits=bits)), terms=terms, bits=bits)


# =============================================================================
# Univariate & bivariate exact polynomial helpers over Q
# =============================================================================

def poly_norm(p):
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise TypeError("Polynomial must be a non-empty list/tuple")
    out = [as_frac(c) for c in p]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_add(p, q, scale=Fraction(1)):
    p = poly_norm(p)
    q = poly_norm(q)
    s = as_frac(scale)
    n = max(len(p), len(q))
    res = [
        (p[i] if i < len(p) else Fraction(0)) + s * (q[i] if i < len(q) else Fraction(0))
        for i in range(n)
    ]
    return poly_norm(res)


def poly_mul(p, q):
    p = poly_norm(p)
    q = poly_norm(q)
    res = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            res[i + j] += a * b
    return poly_norm(res)


def poly_pow(p, k):
    p = poly_norm(p)
    k = check_int(k, min_val=0, max_val=64, name="k")
    res = [Fraction(1)]
    for _ in range(k):
        res = poly_mul(res, p)
    return res


def poly_divmod(num, den):
    num = poly_norm(num)
    den = poly_norm(den)
    if len(den) == 1 and den[0] == 0:
        raise ZeroDivisionError("Division by zero polynomial")
    if len(num) < len(den):
        return [Fraction(0)], num
    rem = list(num)
    q = [Fraction(0)] * (len(num) - len(den) + 1)
    lead = den[-1]
    for i in range(len(num) - len(den), -1, -1):
        c = rem[i + len(den) - 1] / lead
        q[i] = c
        for j, dj in enumerate(den):
            rem[i + j] -= c * dj
    return poly_norm(q), poly_norm(rem)


def poly_eval(p, x):
    p = poly_norm(p)
    fx = as_frac(x)
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * fx + c
    return acc


def to_bernstein(poly):
    poly = poly_norm(poly)
    d = len(poly) - 1
    b = [Fraction(0)] * (d + 1)
    for k, ck in enumerate(poly):
        for i in range(k, d + 1):
            b[i] += ck * Fraction(math.comb(i, k), math.comb(d, k))
    return b


def bpoly_norm(P):
    if not isinstance(P, (list, tuple)) or len(P) == 0:
        raise TypeError("Bivariate polynomial must be a non-empty list/tuple")
    out = [poly_norm(row) for row in P]
    while len(out) > 1 and out[-1] == [Fraction(0)]:
        out.pop()
    return out


def bpoly_add(P, Q, scale_tau=None):
    P = bpoly_norm(P)
    Q = bpoly_norm(Q)
    st = [Fraction(1)] if scale_tau is None else poly_norm(scale_tau)
    n = max(len(P), len(Q))
    res = []
    for i in range(n):
        pi = P[i] if i < len(P) else [Fraction(0)]
        qi = Q[i] if i < len(Q) else [Fraction(0)]
        res.append(poly_add(pi, poly_mul(qi, st)))
    return bpoly_norm(res)


def bpoly_mul(P, Q):
    P = bpoly_norm(P)
    Q = bpoly_norm(Q)
    res = [[Fraction(0)] for _ in range(len(P) + len(Q) - 1)]
    for i, pi in enumerate(P):
        for j, qj in enumerate(Q):
            res[i + j] = poly_add(res[i + j], poly_mul(pi, qj))
    return bpoly_norm(res)


def bpoly_pow(P, k):
    P = bpoly_norm(P)
    k = check_int(k, min_val=0, max_val=32, name="k")
    res = [[Fraction(1)]]
    for _ in range(k):
        res = bpoly_mul(res, P)
    return res


# =============================================================================
# Exact quadratic field Q(sqrt(5)) helpers (a + b * sqrt(5))
# =============================================================================

def check_q5(z):
    if not isinstance(z, tuple) or len(z) != 2:
        raise TypeError("Q(sqrt(5)) element must be a 2-tuple (a, b)")
    return (as_frac(z[0]), as_frac(z[1]))


def q5_add(x, y):
    a, b = check_q5(x)
    c, d = check_q5(y)
    return (a + c, b + d)


def q5_sub(x, y):
    a, b = check_q5(x)
    c, d = check_q5(y)
    return (a - c, b - d)


def q5_mul(x, y):
    a, b = check_q5(x)
    c, d = check_q5(y)
    return (a * c + Fraction(5) * b * d, a * d + b * c)


def q5_div(x, y):
    a, b = check_q5(x)
    c, d = check_q5(y)
    norm = c * c - Fraction(5) * d * d
    if norm == 0:
        raise ZeroDivisionError("Division by zero in Q(sqrt(5))")
    return ((a * c - Fraction(5) * b * d) / norm, (b * c - a * d) / norm)


def q5_pow(x, k):
    x = check_q5(x)
    k = check_int(k, min_val=0, max_val=32, name="k")
    res = (Fraction(1), Fraction(0))
    for _ in range(k):
        res = q5_mul(res, x)
    return res


def q5_is_pos(x):
    a, b = check_q5(x)
    if a == 0 and b == 0:
        return False
    if a >= 0 and b >= 0:
        return True
    if a <= 0 and b <= 0:
        return False
    if a > 0 and b < 0:
        return a * a > Fraction(5) * b * b
    return Fraction(5) * b * b > a * a


def q5_poly_norm(p):
    if not isinstance(p, (list, tuple)) or len(p) == 0:
        raise TypeError("Q(sqrt(5)) polynomial must be non-empty")
    out = [check_q5(c) for c in p]
    z0 = (Fraction(0), Fraction(0))
    while len(out) > 1 and out[-1] == z0:
        out.pop()
    return out


def q5_poly_add(p, q, scale=(Fraction(1), Fraction(0))):
    p = q5_poly_norm(p)
    q = q5_poly_norm(q)
    s = check_q5(scale)
    z0 = (Fraction(0), Fraction(0))
    n = max(len(p), len(q))
    res = [
        q5_add(p[i] if i < len(p) else z0, q5_mul(s, q[i] if i < len(q) else z0))
        for i in range(n)
    ]
    return q5_poly_norm(res)


def q5_poly_mul(p, q):
    p = q5_poly_norm(p)
    q = q5_poly_norm(q)
    z0 = (Fraction(0), Fraction(0))
    res = [z0 for _ in range(len(p) + len(q) - 1)]
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            res[i + j] = q5_add(res[i + j], q5_mul(a, b))
    return q5_poly_norm(res)


def q5_poly_pow(p, k):
    p = q5_poly_norm(p)
    k = check_int(k, min_val=0, max_val=32, name="k")
    res = [(Fraction(1), Fraction(0))]
    for _ in range(k):
        res = q5_poly_mul(res, p)
    return res


def q5_poly_divmod(num, den):
    num = q5_poly_norm(num)
    den = q5_poly_norm(den)
    z0 = (Fraction(0), Fraction(0))
    if len(den) == 1 and den[0] == z0:
        raise ZeroDivisionError("Division by zero Q(sqrt(5)) polynomial")
    if len(num) < len(den):
        return [z0], num
    rem = list(num)
    q = [z0 for _ in range(len(num) - len(den) + 1)]
    lead = den[-1]
    for i in range(len(num) - len(den), -1, -1):
        c = q5_div(rem[i + len(den) - 1], lead)
        q[i] = c
        for j, dj in enumerate(den):
            rem[i + j] = q5_sub(rem[i + j], q5_mul(c, dj))
    return q5_poly_norm(q), q5_poly_norm(rem)


# =============================================================================
# Section 0: Negative-control fail-closed helper tests
# =============================================================================

def verify_section0_negative_controls():
    expect_error(as_frac, True, msg="as_frac rejects bool True")
    expect_error(as_frac, False, msg="as_frac rejects bool False")
    expect_error(as_frac, "1/2", msg="as_frac rejects str")
    expect_error(as_frac, None, msg="as_frac rejects None")
    expect_error(check_int, True, msg="check_int rejects bool")
    expect_error(check_int, Fraction(1, 2), msg="check_int rejects Fraction")
    expect_error(check_int, 0, min_val=1, msg="check_int enforces min_val")
    expect_error(check_int, 10, max_val=5, msg="check_int enforces max_val")
    expect_error(check_iv, (Fraction(2), Fraction(1)), msg="check_iv rejects reversed interval")
    expect_error(check_iv, [Fraction(1), Fraction(2)], msg="check_iv rejects list")
    expect_error(check_iv, (Fraction(1),), msg="check_iv rejects length-1 tuple")
    expect_error(check_iv, (True, Fraction(1)), msg="check_iv rejects bool endpoint")
    expect_error(iv_const, True, msg="iv_const rejects bool")
    expect_error(iv_add, (Fraction(2), Fraction(1)), iv_const(1), msg="iv_add rejects reversed interval")
    expect_error(iv_sub, iv_const(1), (Fraction(2), Fraction(1)), msg="iv_sub rejects reversed interval")
    expect_error(iv_mul, (Fraction(2), Fraction(1)), iv_const(1), msg="iv_mul rejects reversed interval")
    expect_error(iv_inv, (Fraction(-1), Fraction(1)), msg="iv_inv rejects straddling zero")
    expect_error(iv_inv, (Fraction(0), Fraction(1)), msg="iv_inv rejects zero left endpoint")
    expect_error(iv_div, iv_const(1), (Fraction(-1), Fraction(1)), msg="iv_div rejects zero-straddling denom")
    expect_error(iv_trunc, (Fraction(1), Fraction(2)), 4, msg="iv_trunc rejects tiny bits")
    expect_error(iv_atanh_pt, Fraction(1, 2), msg="iv_atanh_pt rejects |z|=1/2")
    expect_error(iv_atanh_pt, Fraction(1, 4), 1, msg="iv_atanh_pt rejects terms=1")
    expect_error(iv_log_pt, Fraction(0), msg="iv_log_pt rejects 0")
    expect_error(iv_log_pt, Fraction(-1), msg="iv_log_pt rejects negative")
    expect_error(iv_log, (Fraction(0), Fraction(1)), msg="iv_log rejects non-positive left endpoint")
    expect_error(iv_exp_pt, Fraction(0), 1, msg="iv_exp_pt rejects terms=1")
    expect_error(iv_exp, (Fraction(2), Fraction(1)), msg="iv_exp rejects reversed interval")
    expect_error(iv_pow, (Fraction(-1), Fraction(2)), (Fraction(2), Fraction(2)), msg="iv_pow rejects non-positive base")
    expect_error(poly_norm, [], msg="poly_norm rejects empty list")
    expect_error(poly_norm, [True], msg="poly_norm rejects bool coeff")
    expect_error(poly_add, [], [Fraction(1)], msg="poly_add rejects empty list")
    expect_error(poly_mul, [], [Fraction(1)], msg="poly_mul rejects empty list")
    expect_error(poly_pow, [Fraction(1)], -1, msg="poly_pow rejects negative power")
    expect_error(poly_divmod, [Fraction(1)], [Fraction(0)], msg="poly_divmod rejects zero divisor")
    expect_error(poly_eval, [Fraction(1)], True, msg="poly_eval rejects bool x")
    expect_error(to_bernstein, [], msg="to_bernstein rejects empty list")
    expect_error(bpoly_norm, [], msg="bpoly_norm rejects empty list")
    expect_error(bpoly_norm, [[]], msg="bpoly_norm rejects empty inner poly")
    expect_error(bpoly_add, [], [[Fraction(1)]], msg="bpoly_add rejects empty list")
    expect_error(bpoly_mul, [], [[Fraction(1)]], msg="bpoly_mul rejects empty list")
    expect_error(bpoly_pow, [[Fraction(1)]], -1, msg="bpoly_pow rejects negative power")
    expect_error(check_q5, (Fraction(1),), msg="check_q5 rejects wrong length")
    expect_error(check_q5, (True, Fraction(0)), msg="check_q5 rejects bool")
    expect_error(q5_div, (Fraction(1), Fraction(0)), (Fraction(0), Fraction(0)), msg="q5_div rejects zero")
    expect_error(q5_pow, (Fraction(1), Fraction(0)), -1, msg="q5_pow rejects negative power")
    expect_error(q5_poly_divmod, [(Fraction(1), Fraction(0))], [(Fraction(0), Fraction(0))], msg="q5_poly_divmod rejects zero")
    expect_error(eval_param_point_iv, Fraction(1), iv_const(2), exc_type=ValueError, msg="eval_param_point_iv rejects s <= 1")
    expect_error(eval_param_point_iv, Fraction(2), iv_const(1), exc_type=ValueError, msg="eval_param_point_iv rejects alpha <= 1")
    expect_error(
        eval_param_point_iv,
        Fraction(1) + Fraction(1, 10**40),
        iv_const(2),
        exc_type=ValueError,
        msg="eval_param_point_iv raises ValueError on near-1 degenerate enclosure",
    )
    # Check that LN2_IV tightly brackets ln(2) via exp(LN2_IV) bracketing 2:
    exp_ln2 = iv_exp(LN2_IV)
    check(exp_ln2[0] < Fraction(2) < exp_ln2[1], "exp(LN2_IV) strictly brackets 2")
    check(exp_ln2[1] - exp_ln2[0] < Fraction(1, 10**18), "LN2_IV accurate to >18 digits")


# =============================================================================
# Section 1: Theorem 1 — Exact Bivariate Bernstein Certificate & Q(sqrt(5))
# =============================================================================

def verify_section1_theorem1():
    # 1.1 Exact bivariate rational Bernstein certificate on alpha = 1 + (1/5)*tau, tau in [0, 1]
    a_t = [Fraction(1), Fraction(1, 5)]
    a2_t = [c / Fraction(3) for c in poly_add(a_t, [Fraction(1)])]
    c4_t = [
        c / Fraction(72)
        for c in poly_mul(poly_add(a_t, [Fraction(1)]), poly_add([Fraction(2)], a_t, Fraction(-1)))
    ]
    a4_t = [c / Fraction(45) for c in poly_add([c * Fraction(11) for c in a_t], [Fraction(17)])]
    gamma_t = [Fraction(1, 600)]

    A_b = [poly_add([Fraction(1)], a2_t, Fraction(-1)), a2_t]
    B_b = [poly_add([Fraction(1)], a4_t, Fraction(-1)), a4_t]
    U1_b = [[Fraction(-1)], [Fraction(1)]]
    U_b = [[Fraction(0)], [Fraction(1)]]

    A2_b = bpoly_pow(A_b, 2)
    A3_b = bpoly_pow(A_b, 3)
    B2_b = bpoly_pow(B_b, 2)
    B6_b = bpoly_pow(B_b, 6)
    B7_b = bpoly_pow(B_b, 7)

    t2p = bpoly_mul(U1_b, [poly_add([Fraction(2)], a2_t, Fraction(-1)), a2_t])
    t4p = bpoly_mul(bpoly_pow(U1_b, 3), [poly_add([Fraction(4)], a4_t, Fraction(-1)), a4_t])
    t6p = bpoly_mul(bpoly_pow(U1_b, 5), [poly_add([Fraction(6)], a4_t, Fraction(-1)), a4_t])

    # S(u, alpha) = A^2 B^6 (1 - alpha * R_alpha'(u))
    S_b = bpoly_mul(A2_b, B6_b)
    S_b = bpoly_add(S_b, bpoly_mul(t2p, B6_b), [-c / Fraction(2) for c in a_t])
    S_b = bpoly_add(S_b, bpoly_mul(t4p, bpoly_mul(A2_b, B2_b)), [-c for c in poly_mul(a_t, c4_t)])
    S_b = bpoly_add(S_b, bpoly_mul(t6p, A2_b), [-c for c in poly_mul(a_t, gamma_t)])

    # N(u, alpha) = A^3 B^7 (1 - alpha * R_alpha'(u) - u * R_alpha''(u))
    N_b = bpoly_mul(bpoly_mul(A_b, B_b), S_b)
    N_b = bpoly_add(N_b, bpoly_mul(U_b, B7_b), [Fraction(-1)])
    N_b = bpoly_add(N_b, bpoly_mul(U_b, bpoly_mul(bpoly_pow(U1_b, 2), bpoly_mul(A3_b, B2_b))), [Fraction(-12) * c for c in c4_t])
    N_b = bpoly_add(N_b, bpoly_mul(U_b, bpoly_mul(bpoly_pow(U1_b, 4), A3_b)), [Fraction(-30) * c for c in gamma_t])

    # Exact division of N_b by (u - 1)^4 = 1 - 4u + 6u^2 - 4u^3 + u^4
    den4 = (Fraction(1), Fraction(-4), Fraction(6), Fraction(-4), Fraction(1))
    rem_b = [list(row) for row in N_b]
    Q_b = [[Fraction(0)] for _ in range(len(N_b) - 4)]
    for i in range(len(N_b) - 5, -1, -1):
        coeff = rem_b[i + 4]
        Q_b[i] = coeff
        for j, dj in enumerate(den4):
            rem_b[i + j] = poly_add(rem_b[i + j], coeff, -dj)

    check(all(row == [Fraction(0)] for row in rem_b), "N(u, alpha) is exactly divisible by (u-1)^4")
    check(len(S_b) == 9, "S(u, alpha) has degree 8 in u")
    check(len(Q_b) == 7, "Q(u, alpha) has degree 6 in u")

    s_bern_count = 0
    for idx, p_tau in enumerate(S_b):
        bern = to_bernstein(p_tau)
        for bi in bern:
            check(bi > 0, f"S(u, alpha) u^{idx} Bernstein coeff > 0")
            s_bern_count += 1
    check(s_bern_count == 81, "All 81 Bernstein coefficients of S(u, alpha) are strictly positive")

    q_bern_count = 0
    for idx, p_tau in enumerate(Q_b):
        bern = to_bernstein(p_tau)
        for bi in bern:
            check(bi > 0, f"Q(u, alpha) u^{idx} Bernstein coeff > 0")
            q_bern_count += 1
    check(q_bern_count == 77, "All 77 Bernstein coefficients of Q(u, alpha) are strictly positive")

    # 1.2 Exact exponential tail & algebraic cancellation checks for s in (0, 1/5]
    # Check 1/(6*(1 - (1/3)/4)) = 2/11 < 1/5
    exp_tail_bound = Fraction(1, 6) / (Fraction(1) - Fraction(1, 12))
    check(exp_tail_bound == Fraction(2, 11), "Exponential tail bound at x=1/3 equals 2/11")
    check(exp_tail_bound < Fraction(1, 5), "2/11 < 1/5")
    # At s = 1/5: (1 - 5s)/36 = 0 and (1 - 15s^2)/600 = 1/1500 > 0
    s_crit = Fraction(1, 5)
    check((Fraction(1) - Fraction(5) * s_crit) / Fraction(36) == Fraction(0), "Quartic gap vanishes at s=1/5")
    check((Fraction(1) - Fraction(15) * s_crit * s_crit) / Fraction(600) == Fraction(1, 1500), "Sixth-order margin equals 1/1500 at s=1/5")

    # 1.3 Exact Q(sqrt(5)) verification at alpha_1^* = (5 + 3*sqrt(5))/10 = 1/2 + (3/10)*sqrt(5)
    a1 = (Fraction(1, 2), Fraction(3, 10))
    one = (Fraction(1), Fraction(0))
    two = (Fraction(2), Fraction(0))
    check(q5_mul(a1, q5_sub(a1, one)) == (Fraction(1, 5), Fraction(0)), "alpha_1^*(alpha_1^* - 1) = 1/5")
    check(q5_is_pos(q5_sub((Fraction(6, 5), Fraction(0)), a1)), "alpha_1^* < 6/5")
    check(q5_is_pos(q5_sub(a1, one)), "alpha_1^* > 1")

    # Compute c4, a2, a4, c6_rem, c6_surp, a6 in exact Q(sqrt(5))
    a2_q5 = q5_div(q5_add(a1, one), (Fraction(3), Fraction(0)))
    c4_q5 = q5_div(q5_mul(q5_add(a1, one), q5_sub(two, a1)), (Fraction(72), Fraction(0)))
    check(c4_q5 == (Fraction(1, 40), Fraction(0)), "c4(alpha_1^*) = 1/40")
    a4_q5 = q5_div(q5_add(q5_mul((Fraction(11), Fraction(0)), a1), (Fraction(17), Fraction(0))), (Fraction(45), Fraction(0)))

    # f_6 = (a1+1)(a1+2)(a1+3)(a1+4)/720
    f6_q5 = one
    for j in (1, 2, 3, 4):
        f6_q5 = q5_mul(f6_q5, q5_add(a1, (Fraction(j), Fraction(0))))
    f6_q5 = q5_div(f6_q5, (Fraction(720), Fraction(0)))
    f7_q5 = q5_div(q5_mul(q5_mul((Fraction(-1), Fraction(0)), f6_q5), q5_add(a1, (Fraction(5), Fraction(0)))), (Fraction(7), Fraction(0)))

    c6_rem_q5 = q5_sub(
        q5_sub(f6_q5, q5_mul((Fraction(1, 2), Fraction(0)), q5_pow(a2_q5, 4))),
        q5_mul(q5_mul((Fraction(6), Fraction(0)), c4_q5), q5_pow(a4_q5, 2)),
    )
    check(c6_rem_q5 == (Fraction(89, 30000), Fraction(0)), "c6_rem(alpha_1^*) = 89/30000")

    c6_surp_q5 = q5_mul(q5_mul((Fraction(6), Fraction(0)), c4_q5), q5_pow(q5_sub(a2_q5, a4_q5), 2))
    check(c6_surp_q5 == (Fraction(16, 30000), Fraction(0)), "c6_surp(alpha_1^*) = 16/30000")
    c6_tot_q5 = q5_add(c6_rem_q5, c6_surp_q5)
    check(c6_tot_q5 == (Fraction(7, 2000), Fraction(0)), "c6_total(alpha_1^*) = 7/2000")

    # Verify log(1 + (1/5)*D) sixth-order coefficient = alpha_1^* / 375
    y2 = Fraction(1, 10)
    y4 = Fraction(1, 200)
    y6 = Fraction(7, 10000)
    log_v4 = y4 - Fraction(1, 2) * y2 * y2
    log_v6 = y6 - y2 * y4 + Fraction(1, 3) * (y2 ** 3)
    check(log_v4 == Fraction(0), "log(1 + s D) v^4 coeff vanishes at alpha_1^*")
    check(log_v6 == Fraction(1, 1875), "log(1 + s D) v^6 coeff = 1/1875")
    crit_v6_q5 = q5_mul((Fraction(5) * log_v6, Fraction(0)), a1)
    check(crit_v6_q5 == (Fraction(5, 3750), Fraction(3, 3750)), "L_{alpha_1^*}(v) v^6 coeff = (5 + 3*sqrt(5))/3750")

    # Verify exact binary witness expansion over Q[alpha] and Q[alpha]/(alpha^2 - alpha - 1/5)
    # P_v = ((1 - a2*v)/2, (1 + a2*v)/2), Q_v = ((1 + (1-a2)*v)/2, (1 - (1-a2)*v)/2), a2 = (alpha + 1)/3
    alpha_p = [Fraction(0), Fraction(1)]
    b_p = [Fraction(-1, 3), Fraction(-1, 3)]
    c_p = [Fraction(2, 3), Fraction(-1, 3)]

    def binom_poly_series(exp_p, deg):
        out = [[Fraction(1)]]
        for k in range(1, deg + 1):
            fac = poly_add(exp_p, [Fraction(1 - k)])
            out.append([ci / Fraction(k) for ci in poly_mul(out[-1], fac)])
        return out

    sa_p = binom_poly_series(alpha_p, 6)
    s1ma_p = binom_poly_series([Fraction(1), Fraction(-1)], 6)
    prod_p = [[Fraction(0)] for _ in range(7)]
    for j in range(7):
        for k in range(7 - j):
            term_jk = poly_mul(poly_mul(sa_p[j], poly_pow(b_p, j)), poly_mul(s1ma_p[k], poly_pow(c_p, k)))
            prod_p[j + k] = poly_add(prod_p[j + k], term_jk)

    s_poly = [Fraction(0), Fraction(-1), Fraction(1)]  # alpha*(alpha - 1)
    min_poly = [Fraction(-1, 5), Fraction(-1), Fraction(1)]  # alpha^2 - alpha - 1/5
    expected_v4 = [c / Fraction(72) for c in poly_add([Fraction(2)], s_poly, Fraction(-1))]
    expected_v6 = [
        c / Fraction(2160)
        for c in poly_mul(poly_add([Fraction(2)], s_poly, Fraction(-1)), poly_add([Fraction(4)], s_poly))
    ]
    d2_p, d2_rem = poly_divmod(prod_p[2], s_poly)
    d4_p, d4_rem = poly_divmod(prod_p[4], s_poly)
    d6_p, d6_rem = poly_divmod(prod_p[6], s_poly)
    check(d2_rem == [Fraction(0)] and d2_p == [Fraction(1, 2)], "Binary witness D_(1-a) v^2 coeff == 1/2")
    check(d4_rem == [Fraction(0)] and d4_p == expected_v4, "Binary witness D_(1-a) v^4 coeff == (2 - s)/72")
    check(d6_rem == [Fraction(0)] and d6_p == expected_v6, "Binary witness D_(1-a) v^6 coeff == (2 - s)(4 + s)/2160")
    _, d4_mod = poly_divmod(d4_p, min_poly)
    _, d6_mod = poly_divmod(d6_p, min_poly)
    check(d4_mod == [Fraction(1, 40)], "Binary witness D_(1-a1*) v^4 coeff == 1/40 mod (a^2 - a - 1/5)")
    check(d6_mod == [Fraction(7, 2000)], "Binary witness D_(1-a1*) v^6 coeff == 7/2000 mod (a^2 - a - 1/5)")

    # Verify exact Q(sqrt(5)) log-derivative positivity of R_{6, alpha_1^*}(u)
    r4_7_q5 = q5_sub(
        q5_mul((Fraction(-1, 2), Fraction(0)), q5_pow(a2_q5, 5)),
        q5_mul(q5_mul((Fraction(10), Fraction(0)), c4_q5), q5_pow(a4_q5, 3)),
    )
    a6_q5 = q5_div(q5_sub(r4_7_q5, f7_q5), q5_mul((Fraction(5), Fraction(0)), c6_rem_q5))
    a6_expected_q5 = q5_div(
        q5_add((Fraction(33751), Fraction(0)), q5_mul((Fraction(16603), Fraction(0)), a1)),
        (Fraction(84105), Fraction(0)),
    )
    check(a6_q5 == a6_expected_q5, "a6(alpha_1^*) == (33751 + 16603*alpha_1^*)/84105")
    check(q5_is_pos(a6_q5) and q5_is_pos(q5_sub(one, a6_q5)), "a6(alpha_1^*) in (0, 1)")

    z0 = (Fraction(0), Fraction(0))
    U1_q5 = [(Fraction(-1), Fraction(0)), one]
    U_q5 = [z0, one]
    A_q5 = [q5_sub(one, a2_q5), a2_q5]
    B_q5 = [q5_sub(one, a4_q5), a4_q5]
    C_q5 = [q5_sub(one, a6_q5), a6_q5]
    A2_q5 = q5_poly_pow(A_q5, 2)
    A3_q5 = q5_poly_pow(A_q5, 3)
    B4_q5 = q5_poly_pow(B_q5, 4)
    B5_q5 = q5_poly_pow(B_q5, 5)
    C6_q5 = q5_poly_pow(C_q5, 6)
    C7_q5 = q5_poly_pow(C_q5, 7)

    t2p_q5 = q5_poly_mul(U1_q5, [q5_sub(two, a2_q5), a2_q5])
    t4p_q5 = q5_poly_mul(q5_poly_pow(U1_q5, 3), [q5_sub((Fraction(4), Fraction(0)), a4_q5), a4_q5])
    t6p_q5 = q5_poly_mul(q5_poly_pow(U1_q5, 5), [q5_sub((Fraction(6), Fraction(0)), a6_q5), a6_q5])

    S_q5 = q5_poly_mul(A2_q5, q5_poly_mul(B4_q5, C6_q5))
    S_q5 = q5_poly_add(S_q5, q5_poly_mul(t2p_q5, q5_poly_mul(B4_q5, C6_q5)), q5_mul((Fraction(-1, 2), Fraction(0)), a1))
    S_q5 = q5_poly_add(S_q5, q5_poly_mul(t4p_q5, q5_poly_mul(A2_q5, C6_q5)), q5_mul((Fraction(-1), Fraction(0)), q5_mul(a1, c4_q5)))
    S_q5 = q5_poly_add(S_q5, q5_poly_mul(t6p_q5, q5_poly_mul(A2_q5, B4_q5)), q5_mul((Fraction(-1), Fraction(0)), q5_mul(a1, c6_rem_q5)))

    N_q5 = q5_poly_mul(q5_poly_mul(A_q5, q5_poly_mul(B_q5, C_q5)), S_q5)
    N_q5 = q5_poly_add(N_q5, q5_poly_mul(U_q5, q5_poly_mul(B5_q5, C7_q5)), (Fraction(-1), Fraction(0)))
    N_q5 = q5_poly_add(N_q5, q5_poly_mul(U_q5, q5_poly_mul(q5_poly_pow(U1_q5, 2), q5_poly_mul(A3_q5, C7_q5))), q5_mul((Fraction(-12), Fraction(0)), c4_q5))
    N_q5 = q5_poly_add(N_q5, q5_poly_mul(U_q5, q5_poly_mul(q5_poly_pow(U1_q5, 4), q5_poly_mul(A3_q5, B5_q5))), q5_mul((Fraction(-30), Fraction(0)), c6_rem_q5))

    Q_q5, rem_q5 = q5_poly_divmod(N_q5, q5_poly_pow(U1_q5, 6))
    check(rem_q5 == [z0], "R_{6, alpha_1^*} log-derivative numerator divisible by (u-1)^6 over Q(sqrt(5))")
    check(len(S_q5) == 13, "S_{alpha_1^*} has degree 12")
    check(len(Q_q5) == 10, "Q_{alpha_1^*} has degree 9")
    for idx, c in enumerate(S_q5):
        check(q5_is_pos(c), f"S_{{alpha_1^*}} coeff u^{idx} > 0 in Q(sqrt(5))")
    for idx, c in enumerate(Q_q5):
        check(q5_is_pos(c), f"Q_{{alpha_1^*}} coeff u^{idx} > 0 in Q(sqrt(5))")

    # 1.4 Explicit certified counterexamples for alpha > alpha_1^* (e.g. alpha = 118/100, 120/100)
    for a_rat, p_rat, t_rat in (
        (Fraction(59, 50), Fraction(3, 10), Fraction(27, 100)),
        (Fraction(6, 5), Fraction(9, 50), Fraction(45, 100)),
        (Fraction(3, 2), Fraction(0), Fraction(71, 100)),
    ):
        a_iv = iv_const(a_rat)
        one_iv = iv_const(1)
        if p_rat == 0:
            psi_iv = iv_pow(iv_const(Fraction(1) - t_rat), iv_sub(one_iv, a_iv))
        else:
            term1 = iv_mul(iv_pow(iv_const(p_rat), a_iv), iv_pow(iv_const(p_rat + t_rat), iv_sub(one_iv, a_iv)))
            term2 = iv_mul(iv_pow(iv_const(Fraction(1) - p_rat), a_iv), iv_pow(iv_const(Fraction(1) - p_rat - t_rat), iv_sub(one_iv, a_iv)))
            psi_iv = iv_add(term1, term2)
        D_iv = iv_div(iv_log(psi_iv), iv_sub(a_iv, one_iv))
        target_val = Fraction(2) * a_rat * t_rat * t_rat  # (alpha/2) * (2t)^2
        check(D_iv[1] < target_val, f"Counterexample alpha={a_rat}: D_alpha < (alpha/2) V^2")


# =============================================================================
# Section 2: Theorem 2 — Exact Parametric Curve & Three-Phase Classification
# =============================================================================

def eval_param_point_iv(s_rat, a_iv):
    """Evaluate (r1, r2, t, psi) at exact rational s > 1 for interval alpha a_iv > 1.

    Requires sufficient interval precision (default 96-bit outward rounding) so that
    1 - w*z > 0 and 0 < r1 < 1 < r2 hold across the enclosures; raises ValueError
    if near-1 cancellation produces a degenerate denominator or ratio enclosure.
    """
    fs = as_frac(s_rat)
    a_iv = check_iv(a_iv)
    if fs <= 1:
        raise ValueError("s must be > 1")
    if a_iv[0] <= 1:
        raise ValueError("alpha interval must satisfy alpha > 1")
    one = iv_const(1)
    a_m1 = iv_sub(a_iv, one)
    R_iv = iv_div(a_iv, a_m1)
    w = iv_const(Fraction(1) / fs)
    z = iv_pow(w, a_m1)
    # r2 = R * (1 - z) / (1 - w*z), r1 = w * r2
    num_z = iv_sub(one, z)
    denom_wz = iv_sub(one, iv_mul(w, z))
    if num_z[0] <= 0 or denom_wz[0] <= 0:
        raise ValueError("Insufficient interval precision: degenerate denominator/numerator enclosure near s = 1")
    r2 = iv_div(iv_mul(R_iv, num_z), denom_wz)
    r1 = iv_mul(w, r2)
    if r1[0] <= 0 or r1[1] >= 1 or r2[0] <= 1:
        raise ValueError("Insufficient interval precision: degenerate likelihood-ratio enclosure (expected 0 < r1 < 1 < r2)")
    one_m_r1 = iv_sub(one, r1)
    r2_m_1 = iv_sub(r2, one)
    r2_m_r1 = iv_sub(r2, r1)
    if r2_m_r1[0] <= 0:
        raise ValueError("Insufficient interval precision: degenerate enclosure r2 - r1 <= 0")
    q = iv_div(r2_m_1, r2_m_r1)
    one_m_q = iv_div(one_m_r1, r2_m_r1)
    t = iv_mul(one_m_r1, q)
    r1a = iv_pow(r1, a_iv)
    r2a = iv_pow(r2, a_iv)
    psi = iv_add(iv_mul(q, r1a), iv_mul(one_m_q, r2a))
    return r1, r2, t, psi


def verify_section2_theorem2():
    # 2.1 Certify t_star, alpha_2^* = 1/t_star, c_infty = 1/(8*t_star*(1-t_star))
    t_lo = Fraction(715331862959, 10**12)
    t_hi = Fraction(715331862960, 10**12)

    def eta_iv(t_val):
        lg = iv_log_pt(Fraction(1) - t_val)
        return (Fraction(2) * lg[0] + t_val / (Fraction(1) - t_val), Fraction(2) * lg[1] + t_val / (Fraction(1) - t_val))

    check(eta_iv(t_lo)[1] < 0, "eta(t_lo) < 0")
    check(eta_iv(t_hi)[0] > 0, "eta(t_hi) > 0")
    t_star_iv = (t_lo, t_hi)
    a2_iv = (Fraction(1) / t_hi, Fraction(1) / t_lo)
    # t*(1-t) is strictly decreasing on (1/2, 1), so 1/(8*t*(1-t)) is strictly increasing
    c_inf_iv = (
        Fraction(1) / (Fraction(8) * t_lo * (Fraction(1) - t_lo)),
        Fraction(1) / (Fraction(8) * t_hi * (Fraction(1) - t_hi)),
    )
    check(c_inf_iv[0] > Fraction(61385187, 10**8), "c_infty > 0.61385187")
    check(c_inf_iv[1] < Fraction(61385188, 10**8), "c_infty < 0.61385188")
    check(c_inf_iv[0] > Fraction(61, 100), "c_infty > 61/100 > alpha_1^*/2")

    # 2.2 Sampled interval consistency check for phi_a(r1(s)) - phi_a(r2(s)):
    # Verifies the outward-rounded difference enclosure contains 0 (the exact algebraic
    # identity phi_a(r1(s)) = phi_a(r2(s)) is proved in proof.md, Theorem 2 Step 1).
    for a_rat in (Fraction(6, 5), Fraction(5, 4), Fraction(7, 5), Fraction(2)):
        for s_rat in (Fraction(3, 2), Fraction(5), Fraction(40)):
            a_c = iv_const(a_rat)
            r1, r2, t, psi = eval_param_point_iv(s_rat, a_c)
            a_m1 = iv_const(a_rat - Fraction(1))
            phi1 = iv_sub(iv_mul(a_c, iv_pow(r1, a_m1)), iv_mul(a_m1, iv_pow(r1, a_c)))
            phi2 = iv_sub(iv_mul(a_c, iv_pow(r2, a_m1)), iv_mul(a_m1, iv_pow(r2, a_c)))
            diff = iv_sub(phi1, phi2)
            check(diff[0] <= 0 <= diff[1], f"phi_a(r1) - phi_a(r2) enclosure contains 0 at alpha={a_rat}, s={s_rat}")
            check(diff[1] - diff[0] < Fraction(1, 10**12), f"phi_a(r1) - phi_a(r2) enclosure width < 1e-12 at alpha={a_rat}, s={s_rat}")
            check(r1[0] > 0 and r1[1] < 1 and r2[0] > 1, f"0 < r1 < 1 < r2 at alpha={a_rat}, s={s_rat}")
            check(t[0] > 0 and t[1] < Fraction(1) / a_rat, f"0 < t < 1/alpha at alpha={a_rat}, s={s_rat}")
    # Exact rational algebraic check at alpha = 2: r1 = 2/(s+1), r2 = 2s/(s+1)
    for s_rat in (Fraction(3, 2), Fraction(5), Fraction(40)):
        r1_ex = Fraction(2) / (s_rat + Fraction(1))
        r2_ex = s_rat * r1_ex
        phi1_ex = Fraction(2) * r1_ex - r1_ex * r1_ex
        phi2_ex = Fraction(2) * r2_ex - r2_ex * r2_ex
        check(phi1_ex == phi2_ex, f"Exact rational phi_2(r1) == phi_2(r2) at s={s_rat}")

    # 2.2b Exact verification of 3-point equality family P = (0, 1/2, 1/2), Q = (t, (1-t)/2, (1-t)/2):
    # Demonstrates non-uniqueness on general probability spaces while confirming V = 2t and D_alpha = -log(1 - t).
    for t_val in (Fraction(1, 4), Fraction(1, 2), Fraction(7, 10), Fraction(4, 5)):
        P3 = (Fraction(0), Fraction(1, 2), Fraction(1, 2))
        Q3 = (t_val, (Fraction(1) - t_val) / Fraction(2), (Fraction(1) - t_val) / Fraction(2))
        check(sum(P3) == Fraction(1) and sum(Q3) == Fraction(1), f"3-point witness sums to 1 at t={t_val}")
        V3 = sum(abs(pi - qi) for pi, qi in zip(P3, Q3, strict=True))
        check(V3 == Fraction(2) * t_val, f"3-point witness V(P, Q) == 2t at t={t_val}")
        # Exact rational check for integer alpha = 2, 3, 4: sum p_i^alpha q_i^(1-alpha) == (1 - t)^(1 - alpha)
        for a_int in (2, 3, 4):
            int_val = sum((pi ** a_int) / (qi ** (a_int - 1)) for pi, qi in zip(P3, Q3, strict=True) if pi > 0)
            target_int = Fraction(1) / ((Fraction(1) - t_val) ** (a_int - 1))
            check(int_val == target_int, f"3-point witness exact integral == (1-t)^(1-alpha) at alpha={a_int}, t={t_val}")
        # Exact infinity-order check: max_{p_i > 0} p_i / q_i == 1 / (1 - t)
        ess_sup = max(pi / qi for pi, qi in zip(P3, Q3, strict=True) if pi > 0)
        check(ess_sup == Fraction(1) / (Fraction(1) - t_val), f"3-point witness D_infty ratio == 1/(1-t) at t={t_val}")
        # Interval check for non-integer alpha in (1, inf): D_alpha(P3 || Q3) == -log(1 - t)
        neg_log_1mt = iv_sub(iv_const(0), iv_log_pt(Fraction(1) - t_val))
        for a_iv_test, label_a in ((iv_const(Fraction(6, 5)), "6/5"), (iv_const(Fraction(3, 2)), "3/2"), (a2_iv, "alpha_2^*")):
            one_iv = iv_const(1)
            one_m_a = iv_sub(one_iv, a_iv_test)
            psi3 = iv_const(0)
            for pi, qi in zip(P3, Q3, strict=True):
                if pi > 0:
                    psi3 = iv_add(psi3, iv_mul(iv_pow(iv_const(pi), a_iv_test), iv_pow(iv_const(qi), one_m_a)))
            D3_iv = iv_div(iv_log(psi3), iv_sub(a_iv_test, one_iv))
            gap3 = iv_sub(D3_iv, neg_log_1mt)
            check(gap3[0] <= 0 <= gap3[1], f"3-point witness D_alpha == -log(1-t) at alpha={label_a}, t={t_val}")
            check(gap3[1] - gap3[0] < Fraction(1, 10**10), f"3-point witness tight enclosure at alpha={label_a}, t={t_val}")
    # Phase III attainment check for 3-point witness at t = t_star:
    one_iv = iv_const(1)
    q_half_star = iv_div(iv_sub(one_iv, t_star_iv), iv_const(2))
    half_iv = iv_const(Fraction(1, 2))
    term_star = iv_mul(iv_pow(half_iv, a2_iv), iv_pow(q_half_star, iv_sub(one_iv, a2_iv)))
    psi3_star = iv_add(term_star, term_star)
    D3_star = iv_div(iv_log(psi3_star), iv_sub(a2_iv, one_iv))
    V3_star_sq = iv_mul(iv_const(4), iv_mul(t_star_iv, t_star_iv))
    ratio3_star = iv_div(D3_star, V3_star_sq)
    check(ratio3_star[0] <= c_inf_iv[1] and c_inf_iv[0] <= ratio3_star[1], "3-point witness attains c_infty at t = t_star")

    # 2.3 Phase II strict interior separation witnesses: c(alpha) < min(alpha/2, c_infty)
    for a_rat, p_rat, t_rat in (
        (Fraction(6, 5), Fraction(9, 50), Fraction(45, 100)),
        (Fraction(5, 4), Fraction(6, 100), Fraction(62, 100)),
        (Fraction(27, 20), Fraction(33, 10000), Fraction(71, 100)),
        (Fraction(139, 100), Fraction(4, 100000), Fraction(7152, 10000)),
    ):
        a_c = iv_const(a_rat)
        one = iv_const(1)
        term1 = iv_mul(iv_pow(iv_const(p_rat), a_c), iv_pow(iv_const(p_rat + t_rat), iv_sub(one, a_c)))
        term2 = iv_mul(iv_pow(iv_const(Fraction(1) - p_rat), a_c), iv_pow(iv_const(Fraction(1) - p_rat - t_rat), iv_sub(one, a_c)))
        psi_w = iv_add(term1, term2)
        D_w = iv_div(iv_log(psi_w), iv_sub(a_c, one))
        c_w = iv_div(D_w, iv_const(Fraction(4) * t_rat * t_rat))
        check(c_w[1] < a_rat / Fraction(2), f"Phase II witness alpha={a_rat}: c < alpha/2")
        check(c_w[1] < c_inf_iv[0], f"Phase II witness alpha={a_rat}: c < c_infty")

    # 2.4 Piece 2 of Phase III: Exact rational alpha_0 = 279/200 < alpha_2^*
    a0 = Fraction(279, 200)
    check(a0 < a2_iv[0], "alpha_0 = 279/200 < alpha_2^*")
    a2 = (a0 + Fraction(1)) / Fraction(3)
    c4 = (a0 + Fraction(1)) * (Fraction(2) - a0) / Fraction(72)
    a4 = (Fraction(11) * a0 + Fraction(17)) / Fraction(45)
    f6 = (a0 + 1) * (a0 + 2) * (a0 + 3) * (a0 + 4) / Fraction(720)
    f7 = -(a0 + 1) * (a0 + 2) * (a0 + 3) * (a0 + 4) * (a0 + 5) / Fraction(5040)
    c6 = f6 - Fraction(1, 2) * (a2 ** 4) - Fraction(6) * c4 * (a4 ** 2)
    r4_7 = -Fraction(1, 2) * (a2 ** 5) - Fraction(10) * c4 * (a4 ** 3)
    a6 = (r4_7 - f7) / (Fraction(5) * c6)
    check(Fraction(0) < a6 < Fraction(1), "a6(279/200) in (0, 1)")
    check(c6 > 0, "c6(279/200) > 0")

    U1 = [Fraction(-1), Fraction(1)]
    U = [Fraction(0), Fraction(1)]
    A = [Fraction(1) - a2, a2]
    B = [Fraction(1) - a4, a4]
    C = [Fraction(1) - a6, a6]
    A2 = poly_pow(A, 2)
    A3 = poly_pow(A, 3)
    B4 = poly_pow(B, 4)
    B5 = poly_pow(B, 5)
    C6 = poly_pow(C, 6)
    C7 = poly_pow(C, 7)

    t2p = poly_mul(U1, [Fraction(2) - a2, a2])
    t4p = poly_mul(poly_pow(U1, 3), [Fraction(4) - a4, a4])
    t6p = poly_mul(poly_pow(U1, 5), [Fraction(6) - a6, a6])

    S0 = poly_mul(A2, poly_mul(B4, C6))
    S0 = poly_add(S0, poly_mul(t2p, poly_mul(B4, C6)), -a0 * Fraction(1, 2))
    S0 = poly_add(S0, poly_mul(t4p, poly_mul(A2, C6)), -a0 * c4)
    S0 = poly_add(S0, poly_mul(t6p, poly_mul(A2, B4)), -a0 * c6)

    N0 = poly_mul(poly_mul(A, poly_mul(B, C)), S0)
    N0 = poly_add(N0, poly_mul(U, poly_mul(B5, C7)), Fraction(-1))
    N0 = poly_add(N0, poly_mul(U, poly_mul(poly_pow(U1, 2), poly_mul(A3, C7))), Fraction(-12) * c4)
    N0 = poly_add(N0, poly_mul(U, poly_mul(poly_pow(U1, 4), poly_mul(A3, B5))), Fraction(-30) * c6)

    Q0, rem0 = poly_divmod(N0, poly_pow(U1, 6))
    check(rem0 == [Fraction(0)], "N_{279/200}(u) divisible by (u-1)^6")
    check(len(S0) == 13, "S_{279/200} has degree 12")
    check(len(Q0) == 10, "Q_{279/200} has degree 9")
    for idx, c in enumerate(S0):
        check(c > 0, f"S_{{279/200}} coeff u^{idx} > 0")
    for idx, c in enumerate(Q0):
        check(c > 0, f"Q_{{279/200}} coeff u^{idx} > 0")

    # Degree-5 Bernstein positivity certificate on y = V^2 in [0, (32/25)^2]
    t_cut = Fraction(16, 25)
    y_max = (Fraction(2) * t_cut) ** 2
    c_inf_hi = c_inf_iv[1]
    lam = (a0 - Fraction(1)) * c_inf_hi
    u_max = lam * y_max
    check(u_max < Fraction(2, 5), "u_max < 2/5")
    K_fac = c_inf_hi / a0
    U_poly = [
        K_fac,
        K_fac * lam / Fraction(2),
        K_fac * (lam ** 2) / Fraction(6),
        K_fac * (lam ** 3) / Fraction(24),
        K_fac * (lam ** 4) / (Fraction(120) * (Fraction(1) - u_max / Fraction(6))),
    ]
    den_y = [Fraction(1, 2), Fraction(6) * c4]
    surp_num = Fraction(3) * c4 * ((a2 - a4) ** 2)
    lhs_y = poly_add(poly_mul([Fraction(1, 2), c4, c6], den_y), [Fraction(0), Fraction(0), surp_num])
    rhs_y = poly_mul(U_poly, den_y)
    diff_y = poly_add(lhs_y, rhs_y, Fraction(-1))
    diff_tau = [c * (y_max ** i) for i, c in enumerate(diff_y)]
    bern_p2 = to_bernstein(diff_tau)
    check(len(bern_p2) == 6, "Piece 2 Bernstein certificate has degree 5 (6 coeffs)")
    for idx, bi in enumerate(bern_p2):
        check(bi > 0, f"Piece 2 Bernstein coeff b_{idx} > 0")

    # 2.5 Piece 3 of Phase III: t(80) < 16/25, one-shot tail s >= 1200, and finite segment [80, 1200]
    one = iv_const(1)
    a_m1 = iv_sub(a2_iv, one)
    two_m_a = iv_sub(iv_const(2), a2_iv)
    R_iv = iv_div(a2_iv, a_m1)

    r1_80, r2_80, t_80, psi_80 = eval_param_point_iv(Fraction(80), a2_iv)
    check(t_80[1] < t_cut, "t(80) < 16/25 (strict overlap with Piece 2)")

    # Helper: certify dM/dt < 0 along t(s) on [s_lo, s_hi] using proven endpoint monotonicity of r1, r2, t, psi
    def certify_dM_dt_neg_on_box(r1_box, r2_box, t_box, psi_box, label):
        one_m_r1 = iv_sub(one, r1_box)
        r2_m_1 = iv_sub(r2_box, one)
        r2_m_r1 = iv_sub(r2_box, r1_box)
        r1a_hi = iv_pow((r1_box[1], r1_box[1]), a2_iv)[1] if r1_box[1] > 0 else Fraction(0)
        r1a_lo = iv_pow((r1_box[0], r1_box[0]), a2_iv)[0] if r1_box[0] > 0 else Fraction(0)
        r1a = (r1a_lo, r1a_hi)
        r2a = iv_pow(r2_box, a2_iv)
        Dp = iv_div(iv_sub(r2a, r1a), psi_box)
        r1_2ma_hi = iv_pow((r1_box[1], r1_box[1]), two_m_a)[1] if r1_box[1] > 0 else Fraction(0)
        r1_2ma_lo = iv_pow((r1_box[0], r1_box[0]), two_m_a)[0] if r1_box[0] > 0 else Fraction(0)
        r1_2ma = (r1_2ma_lo, r1_2ma_hi)
        r2_2ma = iv_pow(r2_box, two_m_a)
        one_m_r1_3 = iv_mul(one_m_r1, iv_mul(one_m_r1, one_m_r1))
        r2_m_1_3 = iv_mul(r2_m_1, iv_mul(r2_m_1, r2_m_1))
        r2_m_r1_3 = iv_mul(r2_m_r1, iv_mul(r2_m_r1, r2_m_r1))
        den = iv_add(iv_mul(one_m_r1_3, r2_2ma), iv_mul(r2_m_1_3, r1_2ma))
        neg = iv_div(iv_mul(a2_iv, iv_mul(t_box, r2_m_r1_3)), iv_mul(psi_box, den))
        pos = iv_add(Dp, iv_mul(a_m1, iv_mul(t_box, iv_mul(Dp, Dp))))
        mp = iv_sub(pos, neg)
        check(mp[1] < 0, f"dM/dt < 0 along t(s) certified on {label}")
        return mp[1]

    # One-shot infinite tail s in [1200, inf)
    r1_1200, r2_1200, t_1200, psi_1200 = eval_param_point_iv(Fraction(1200), a2_iv)
    psi_inf_hi = iv_pow(R_iv, a_m1)[1]
    mp_tail_hi = certify_dM_dt_neg_on_box(
        (Fraction(0), r1_1200[1]),
        (r2_1200[0], R_iv[1]),
        (t_1200[0], t_star_iv[1]),
        (psi_1200[0], psi_inf_hi),
        "infinite tail [1200, inf)",
    )
    check(mp_tail_hi < Fraction(-1, 2), "Infinite tail dM/dt < -1/2 along t(s) for all s >= 1200")

    # Compact segment [80, 1200]: exact integer partition (40 subintervals)
    edges = (
        [Fraction(s) for s in range(80, 100, 2)]
        + [Fraction(s) for s in range(100, 150, 5)]
        + [Fraction(s) for s in range(150, 300, 15)]
        + [Fraction(s) for s in range(300, 600, 50)]
        + [Fraction(s) for s in range(600, 1201, 150)]
    )
    check(edges[0] == Fraction(80) and edges[-1] == Fraction(1200), "Partition covers [80, 1200]")
    check(len(edges) - 1 == 40, "Partition has 40 subintervals covering [80, 1200]")
    pts = [eval_param_point_iv(s, a2_iv) for s in edges]
    for (s_lo, p_lo), (s_hi, p_hi) in zip(
        zip(edges[:-1], pts[:-1], strict=True),
        zip(edges[1:], pts[1:], strict=True),
        strict=True,
    ):
        r1_box = (p_hi[0][0], p_lo[0][1])
        r2_box = (p_lo[1][0], p_hi[1][1])
        t_box = (p_lo[2][0], p_hi[2][1])
        psi_box = (p_lo[3][0], p_hi[3][1])
        certify_dM_dt_neg_on_box(r1_box, r2_box, t_box, psi_box, f"[{s_lo}, {s_hi}]")


# =============================================================================
# Section 3: Theorem 3 — Exact Rational Proof of Gilardoni's ineq.log.6
# =============================================================================

def verify_section3_theorem3():
    U1 = [Fraction(-1), Fraction(1)]
    U = [Fraction(0), Fraction(1)]
    a2 = Fraction(2, 3)
    a4 = Fraction(28, 45)
    a6 = Fraction(23186, 38745)
    c2 = Fraction(1, 2)
    c4 = Fraction(1, 36)
    c6 = Fraction(41, 12150)

    A = [Fraction(1) - a2, a2]
    B = [Fraction(1) - a4, a4]
    C = [Fraction(1) - a6, a6]
    A2 = poly_pow(A, 2)
    B4 = poly_pow(B, 4)
    C6 = poly_pow(C, 6)

    t2p = poly_mul(U1, [Fraction(2) - a2, a2])
    t4p = poly_mul(poly_pow(U1, 3), [Fraction(4) - a4, a4])
    t6p = poly_mul(poly_pow(U1, 5), [Fraction(6) - a6, a6])

    # Numerator of h'(u) = (u - 1)/u - R6'(u) over common denominator u * A^2 * B^4 * C^6
    num = poly_mul(U1, poly_mul(A2, poly_mul(B4, C6)))
    num = poly_add(num, poly_mul(U, poly_mul(t2p, poly_mul(B4, C6))), -c2)
    num = poly_add(num, poly_mul(U, poly_mul(t4p, poly_mul(A2, C6))), -c4)
    num = poly_add(num, poly_mul(U, poly_mul(t6p, poly_mul(A2, B4))), -c6)

    Q6, rem = poly_divmod(num, poly_pow(U1, 7))
    check(rem == [Fraction(0)], "h'(u) numerator is exactly divisible by (u-1)^7")
    check(len(Q6) == 7, "Q_6(u) has exact degree 6")
    for idx, coeff in enumerate(Q6):
        check(coeff > 0, f"Q_6(u) coefficient of u^{idx} is strictly positive")

    # Verify Taylor matching of R6(u) to u - 1 - log u through order 7 at u = 1
    for k in range(2, 8):
        lhs_k = Fraction((-1) ** k, k)  # coeff of (u-1)^k in u - 1 - log u
        rhs_k = c2 * ((-a2) ** (k - 2))
        if k >= 4:
            rhs_k += c4 * Fraction(math.comb(k - 2, 2)) * ((-a4) ** (k - 4))
        if k >= 6:
            rhs_k += c6 * Fraction(math.comb(k - 2, 4)) * ((-a6) ** (k - 6))
        check(lhs_k == rhs_k, f"ineq.log.6 Taylor match at order {k}")

    # Direct outward-rounded interval spot checks of h(u) > 0 across (0, inf) \ {1}
    for u_val in (
        Fraction(1, 1000), Fraction(1, 20), Fraction(1, 5), Fraction(1, 2),
        Fraction(9, 10), Fraction(11, 10), Fraction(2), Fraction(5), Fraction(50), Fraction(1000),
    ):
        x = u_val - Fraction(1)
        r6_val = (
            c2 * (x ** 2) / (Fraction(1) + a2 * x)
            + c4 * (x ** 4) / ((Fraction(1) + a4 * x) ** 3)
            + c6 * (x ** 6) / ((Fraction(1) + a6 * x) ** 5)
        )
        lhs_iv = iv_sub(iv_const(x), iv_log_pt(u_val))
        gap_iv = iv_sub(lhs_iv, iv_const(r6_val))
        check(gap_iv[0] > 0, f"ineq.log.6 strict gap > 0 at u={u_val}")


# =============================================================================
# Section 4: Theorem 4 — Coupled Rational Surplus & Recovery of 1/270
# =============================================================================

def verify_section4_theorem4():
    # 4.1 Exact algebraic identity: (1 + 12 z^2) - (1 + 24 z^2)(1 - 4 z^2)^3 = 16 z^4 (96(z^2 - 17/48)^2 + 71/24)
    # Represent in w = z^2:
    w_p = [Fraction(0), Fraction(1)]
    lhs_id = poly_add(
        [Fraction(1), Fraction(12)],
        poly_mul([Fraction(1), Fraction(24)], poly_pow([Fraction(1), Fraction(-4)], 3)),
        Fraction(-1),
    )
    rhs_id = poly_mul(
        [Fraction(0), Fraction(0), Fraction(16)],
        poly_add(
            poly_mul([Fraction(96)], poly_pow([Fraction(-17, 48), Fraction(1)], 2)),
            [Fraction(71, 24)],
        ),
    )
    check(lhs_id == rhs_id, "Exact quartic SOS identity for (1+12z^2) - (1+24z^2)(1-4z^2)^3")

    # 4.2 Exact sixth-order SOS remainder for (1+3u) - (1+6u+15u^2)(1-u)^3 = u^3(15(u-13/10)^2 + 53/20)
    lhs_id2 = poly_add(
        [Fraction(1), Fraction(3)],
        poly_mul([Fraction(1), Fraction(6), Fraction(15)], poly_pow([Fraction(1), Fraction(-1)], 3)),
        Fraction(-1),
    )
    rhs_id2 = poly_mul(
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        poly_add(
            poly_mul([Fraction(15)], poly_pow([Fraction(-13, 10), Fraction(1)], 2)),
            [Fraction(53, 20)],
        ),
    )
    check(lhs_id2 == rhs_id2, "Exact remainder SOS identity for (1+3u)/(1-u)^3 >= 1+6u+15u^2")

    # 4.3 Exact constants for Gilardoni's eqn.surplus
    c2 = Fraction(1, 2)
    a2 = Fraction(2, 3)
    c4 = Fraction(1, 36)
    a4 = Fraction(28, 45)
    c6_surp = Fraction(6) * c4 * ((a2 - a4) ** 2)
    c8_exact = Fraction(15) * c4 * ((a2 - a4) ** 4) - Fraction(36) * (c4 ** 2) * ((a2 - a4) ** 2) / c2
    check(c6_surp == Fraction(2, 6075), "Gilardoni surplus v^6 coeff == 2/6075")
    check(c6_surp == Fraction(1, 270) - Fraction(41, 12150), "2/6075 == 1/270 - 41/12150")
    check(Fraction(41, 12150) + c6_surp == Fraction(1, 270), "Recovery of Topsoe's exact 1/270")
    check(c8_exact == Fraction(-266, 2460375), "Exact v^8 coeff == -266/2460375 < 0")
    check(c8_exact < 0, "Negative v^8 coeff disproves uncorrected sixth-order polynomial bound")

    # Exact algebraic proof of denominator-free global eighth-order polynomial corollary:
    # 2/6075 - (1 + y/3)*(2/6075 - (2/18225)*y) = (2/54675)*y^2 >= 0 for all y = V^2 >= 0
    poly_corr_diff = poly_add(
        [Fraction(2, 6075)],
        poly_mul([Fraction(1), Fraction(1, 3)], [Fraction(2, 6075), Fraction(-2, 18225)]),
        Fraction(-1),
    )
    check(
        poly_corr_diff == [Fraction(0), Fraction(0), Fraction(2, 54675)],
        "Exact identity 2/(6075*(1+y/3)) - (2/6075 - (2/18225)*y) = (2/54675)*y^2 / (1+y/3) >= 0",
    )

    # 4.4 Explicit rational witness disproving uncorrected sixth-order polynomial bound
    # J(P,Q) >= (1/2)V^2 + (1/36)V^4 + (2/6075)V^6, while satisfying Theorem 4(1) and its
    # denominator-free eighth-order polynomial corollary
    v_w = Fraction(1, 10)
    t_w = v_w / Fraction(2)
    # delta_0 = -3 * c4 * (a4 - a2) / c2 * v^3 = +(1/6)*(2/45)*v^3 = (1/135)*v^3
    delta_w = Fraction(1, 135) * (v_w ** 3)
    p_w = Fraction(1, 2) - a2 * t_w + delta_w
    check(Fraction(0) < p_w < Fraction(1) - t_w, "Witness binary pair (p_w, p_w + t_w) is valid")
    y2_w = p_w + a2 * t_w
    y4_w = p_w + a4 * t_w
    J_w = (
        c2 * (t_w ** 2) * (Fraction(1) / y2_w + Fraction(1) / (Fraction(1) - y2_w))
        + c4 * (t_w ** 4) * (Fraction(1) / (y4_w ** 3) + Fraction(1) / ((Fraction(1) - y4_w) ** 3))
    )
    naive_poly_w = c2 * (v_w ** 2) + c4 * (v_w ** 4) + c6_surp * (v_w ** 6)
    our_lb_w = c2 * (v_w ** 2) + c4 * (v_w ** 4) + (c6_surp / (Fraction(1) + Fraction(1, 3) * (v_w ** 2))) * (v_w ** 6)
    poly8_lb_w = c2 * (v_w ** 2) + c4 * (v_w ** 4) + Fraction(2, 6075) * (v_w ** 6) - Fraction(2, 18225) * (v_w ** 8)
    check(J_w < naive_poly_w, "Explicit witness refutes uncorrected sixth-order polynomial bound")
    check(J_w > our_lb_w, "Explicit witness strictly satisfies global non-asymptotic bound of Theorem 4(1)")
    check(our_lb_w > poly8_lb_w and J_w > poly8_lb_w, "Explicit witness strictly satisfies denominator-free eighth-order bound")

    # 4.5 Global non-asymptotic bound verification across general (c2, a2; c4, a4) tuples and binary pairs
    param_tuples = (
        (Fraction(1, 2), Fraction(2, 3), Fraction(1, 36), Fraction(28, 45)),
        (Fraction(1, 2), Fraction(7, 10), Fraction(1, 40), Fraction(2, 5)),
        (Fraction(1), Fraction(1, 4), Fraction(1, 10), Fraction(3, 4)),
        (Fraction(3, 5), Fraction(4, 5), Fraction(1, 20), Fraction(1, 3)),
    )
    for c2_i, a2_i, c4_i, a4_i in param_tuples:
        for t_i in (Fraction(1, 20), Fraction(1, 4), Fraction(1, 2), Fraction(4, 5), Fraction(19, 20)):
            V_i = Fraction(2) * t_i
            lb_i = (
                c2_i * (V_i ** 2)
                + c4_i * (V_i ** 4)
                + (Fraction(6) * c2_i * c4_i * ((a2_i - a4_i) ** 2) / (c2_i + Fraction(6) * c4_i * (V_i ** 2))) * (V_i ** 6)
            )
            is_gilardoni = (c2_i, a2_i, c4_i, a4_i) == (Fraction(1, 2), Fraction(2, 3), Fraction(1, 36), Fraction(28, 45))
            poly8_i = (
                Fraction(1, 2) * (V_i ** 2)
                + Fraction(1, 36) * (V_i ** 4)
                + Fraction(2, 6075) * (V_i ** 6)
                - Fraction(2, 18225) * (V_i ** 8)
            )
            for frac_p in (Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(1)):
                p_i = frac_p * (Fraction(1) - t_i)
                y2_i = p_i + a2_i * t_i
                y4_i = p_i + a4_i * t_i
                J_i = (
                    c2_i * (t_i ** 2) * (Fraction(1) / y2_i + Fraction(1) / (Fraction(1) - y2_i))
                    + c4_i * (t_i ** 4) * (Fraction(1) / (y4_i ** 3) + Fraction(1) / ((Fraction(1) - y4_i) ** 3))
                )
                check(J_i > lb_i, f"Theorem 4(1) strict bound for params={(c2_i,a2_i,c4_i,a4_i)}, t={t_i}, p={p_i}")
                if is_gilardoni:
                    check(J_i > poly8_i, f"Denominator-free eighth-order bound for t={t_i}, p={p_i}")


def main():
    verify_section0_negative_controls()
    verify_section1_theorem1()
    verify_section2_theorem2()
    verify_section3_theorem3()
    verify_section4_theorem4()
    print(f"ALL CHECKS PASSED: {_CHECKS_PASSED} passed, {_CHECKS_FAILED} failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
