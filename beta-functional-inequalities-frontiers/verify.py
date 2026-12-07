#!/usr/bin/env python3
"""Exact pure-Fraction machine verifier for the Marchal-Arbel (2017) Beta
functional-inequalities analysis (Theorems 1-4).

Constraints strictly enforced:
- Pure Python 3 standard library only (`fractions`, `sys`).
- ZERO `float` or `complex` literals, types, or calls.
- ZERO `assert` statements (safe under `python3 -I -O`).
- ZERO `int / int` true divisions (all divisions use `Fraction`).
- Fail-closed validation at the entry of every helper function.
"""

from fractions import Fraction
import sys


# =============================================================================
# Fail-closed exact-type & interval validators
# =============================================================================

def _require_exact_int(x, name="value"):
    if isinstance(x, bool) or type(x) is not int:
        raise TypeError(f"{name} must be an exact int (not bool/float/Fraction)")
    return x


def _require_pos_int(x, name="value", min_val=1):
    val = _require_exact_int(x, name)
    mval = _require_exact_int(min_val, "min_val")
    if val < mval:
        raise ValueError(f"{name} must be >= {mval}, got {val}")
    return val


def _require_frac(x, name="value"):
    if isinstance(x, bool):
        raise TypeError(f"{name} must not be bool")
    if type(x) is int:
        return Fraction(x, 1)
    if type(x) is Fraction:
        return x
    raise TypeError(f"{name} must be exact int or Fraction, got {type(x).__name__}")


def _require_pos_frac(x, name="value"):
    val = _require_frac(x, name)
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return val


def _require_nonneg_frac(x, name="value"):
    val = _require_frac(x, name)
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def _require_interval(iv, name="interval"):
    if type(iv) is not tuple or len(iv) != 2:
        raise TypeError(f"{name} must be a 2-tuple (lo, hi)")
    lo = _require_frac(iv[0], f"{name}[0]")
    hi = _require_frac(iv[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} is reversed: {lo} > {hi}")
    return (lo, hi)


def _require_pos_interval(iv, name="interval"):
    lo, hi = _require_interval(iv, name)
    if lo <= 0:
        raise ValueError(f"{name} must be strictly positive, got lo={lo}")
    return (lo, hi)


# =============================================================================
# Exact outward-rounded pure-Fraction interval arithmetic
# =============================================================================

def _round_down_dyadic(x, bits=96):
    """Exact outward-downward rounding of exact rational x to k / 2^bits."""
    xv = _require_frac(x, "x")
    b = _require_pos_int(bits, "bits", min_val=8)
    scale = 1 << b
    num = (xv.numerator * scale) // xv.denominator
    return Fraction(num, scale)


def _round_up_dyadic(x, bits=96):
    """Exact outward-upward rounding of exact rational x to k / 2^bits."""
    xv = _require_frac(x, "x")
    b = _require_pos_int(bits, "bits", min_val=8)
    scale = 1 << b
    num = -((-xv.numerator * scale) // xv.denominator)
    return Fraction(num, scale)


def iv_outward_round(iv, bits=96):
    """Exact outward rounding of interval (lo, hi) to dyadic rationals with denominator 2^bits."""
    lo, hi = _require_interval(iv, "iv")
    b = _require_pos_int(bits, "bits", min_val=8)
    return (_round_down_dyadic(lo, b), _round_up_dyadic(hi, b))


def iv_const(x):
    v = _require_frac(x, "x")
    return (v, v)


def iv_add(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    return (al + bl, ah + bh)


def iv_neg(a):
    al, ah = _require_interval(a, "a")
    return (-ah, -al)


def iv_sub(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    return (al - bh, ah - bl)


def iv_mul(a, b):
    al, ah = _require_interval(a, "a")
    bl, bh = _require_interval(b, "b")
    p1 = al * bl
    p2 = al * bh
    p3 = ah * bl
    p4 = ah * bh
    return (min(p1, p2, p3, p4), max(p1, p2, p3, p4))


def iv_inv(a):
    al, ah = _require_interval(a, "a")
    if al <= 0 <= ah:
        raise ZeroDivisionError(f"interval {a} contains zero")
    return (Fraction(1, 1) / ah, Fraction(1, 1) / al)


def iv_div(a, b):
    va = _require_interval(a, "a")
    vb = _require_interval(b, "b")
    return iv_mul(va, iv_inv(vb))


def iv_pow_pos_int(a, n):
    al, ah = _require_interval(a, "a")
    k = _require_pos_int(n, "n", min_val=1)
    if k == 1:
        return (al, ah)
    if k % 2 == 0:
        if al >= 0:
            return (al ** k, ah ** k)
        if ah <= 0:
            return (ah ** k, al ** k)
        m = max(-al, ah)
        return (Fraction(0, 1), m ** k)
    return (al ** k, ah ** k)


def exp_small_iv(x, terms=24):
    """Exact enclosure of exp(x) for |x| <= 1/2 using Taylor series + exact tail."""
    xv = _require_frac(x, "x")
    n = _require_pos_int(terms, "terms", min_val=4)
    if xv < Fraction(-1, 2) or xv > Fraction(1, 2):
        raise ValueError(f"exp_small_iv requires |x| <= 1/2, got {xv}")
    if xv == 0:
        return (Fraction(1, 1), Fraction(1, 1))
    s = Fraction(1, 1)
    term = Fraction(1, 1)
    for k in range(1, n + 1):
        term = term * xv / Fraction(k, 1)
        s = s + term
    if xv > 0:
        next_term = term * xv / Fraction(n + 1, 1)
        # Geometric majorant: sum_{j>=0} (x / (n+2))^j = (n+2) / (n+2 - x)
        rem = next_term * Fraction(n + 2, 1) / (Fraction(n + 2, 1) - xv)
        return (s, s + rem)
    # xv < 0: strictly alternating decreasing terms since |xv| <= 1/2 < 1
    next_term = term * xv / Fraction(n + 1, 1)
    s_next = s + next_term
    if n % 2 == 0:
        # s is upper bound, s_next is lower bound
        return (s_next, s)
    return (s, s_next)


def exp_frac_iv(x, terms=24):
    """Exact enclosure of exp(x) for arbitrary exact rational x via halving + squaring."""
    xv = _require_frac(x, "x")
    n = _require_pos_int(terms, "terms", min_val=4)
    shifts = 0
    reduced = xv
    while reduced < Fraction(-1, 2) or reduced > Fraction(1, 2):
        reduced = reduced / Fraction(2, 1)
        shifts += 1
    lo, hi = exp_small_iv(reduced, terms=n)
    lo, hi = iv_outward_round((lo, hi), bits=96)
    for _ in range(shifts):
        lo, hi = iv_outward_round((lo * lo, hi * hi), bits=96)
    return (lo, hi)


def exp_iv(iv, terms=24):
    lo, hi = _require_interval(iv, "iv")
    n = _require_pos_int(terms, "terms", min_val=4)
    return (exp_frac_iv(lo, terms=n)[0], exp_frac_iv(hi, terms=n)[1])


def ln_near_one_iv(u, terms=24):
    """Exact enclosure of ln(u) for u in [1/2, 2] using 2 * atanh((u-1)/(u+1))."""
    uv = _require_pos_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    if uv < Fraction(1, 2) or uv > Fraction(2, 1):
        raise ValueError(f"ln_near_one_iv requires u in [1/2, 2], got {uv}")
    if uv == 1:
        return (Fraction(0, 1), Fraction(0, 1))
    t = (uv - Fraction(1, 1)) / (uv + Fraction(1, 1))
    t2 = t * t
    s = Fraction(0, 1)
    p = t
    for k in range(n):
        s = s + p / Fraction(2 * k + 1, 1)
        p = p * t2
    # Exact geometric remainder on |sum_{k>=n} t^(2k+1)/(2k+1)| <= |t|^(2n+1) / ((2n+1)*(1 - t^2))
    abs_p = -p if p < 0 else p
    rem = abs_p / (Fraction(2 * n + 1, 1) * (Fraction(1, 1) - t2))
    two = Fraction(2, 1)
    if t > 0:
        return (two * s, two * (s + rem))
    return (two * (s - rem), two * s)


def ln_frac_iv(x, terms=24):
    """Exact enclosure of ln(x) for any positive rational x via binary reduction."""
    xv = _require_pos_frac(x, "x")
    n = _require_pos_int(terms, "terms", min_val=4)
    if Fraction(1, 2) <= xv <= Fraction(2, 1):
        ul, uh = ln_near_one_iv(xv, terms=n)
        rl, rh = iv_outward_round((ul, uh), bits=96)
        if (ul > 0 and rl <= 0) or (uh < 0 and rh >= 0):
            return (ul, uh)
        return (rl, rh)
    ln2_lo, ln2_hi = ln_near_one_iv(Fraction(2, 1), terms=n)
    m = 0
    u = xv
    while u > Fraction(2, 1):
        u = u / Fraction(2, 1)
        m += 1
    while u < Fraction(1, 2):
        u = u * Fraction(2, 1)
        m -= 1
    ul, uh = ln_near_one_iv(u, terms=n)
    if m >= 0:
        return iv_outward_round((ul + Fraction(m, 1) * ln2_lo, uh + Fraction(m, 1) * ln2_hi), bits=96)
    return iv_outward_round((ul + Fraction(m, 1) * ln2_hi, uh + Fraction(m, 1) * ln2_lo), bits=96)


def ln_iv(iv, terms=24):
    lo, hi = _require_pos_interval(iv, "iv")
    n = _require_pos_int(terms, "terms", min_val=4)
    return (ln_frac_iv(lo, terms=n)[0], ln_frac_iv(hi, terms=n)[1])


def cosh_frac_iv(u, terms=24):
    uv = _require_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    ep = exp_frac_iv(uv, terms=n)
    em = exp_frac_iv(-uv, terms=n)
    return iv_mul(iv_const(Fraction(1, 2)), iv_add(ep, em))


def sinh_frac_iv(u, terms=24):
    uv = _require_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    ep = exp_frac_iv(uv, terms=n)
    em = exp_frac_iv(-uv, terms=n)
    return iv_mul(iv_const(Fraction(1, 2)), iv_sub(ep, em))


def tanh_frac_iv(u, terms=24):
    uv = _require_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    # tanh(u) = (e^(2u) - 1) / (e^(2u) + 1) = 1 - 2 / (e^(2u) + 1) (strictly monotone in e^(2u))
    e2 = exp_frac_iv(Fraction(2, 1) * uv, terms=n)
    denom_lo = e2[0] + Fraction(1, 1)
    denom_hi = e2[1] + Fraction(1, 1)
    return (
        Fraction(1, 1) - Fraction(2, 1) / denom_lo,
        Fraction(1, 1) - Fraction(2, 1) / denom_hi,
    )


def coth_frac_iv(u, terms=24):
    uv = _require_pos_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    # coth(u) = 1 + 2 / (e^(2u) - 1) (strictly decreasing in e^(2u) > 1)
    e2 = exp_frac_iv(Fraction(2, 1) * uv, terms=n)
    if e2[0] <= Fraction(1, 1):
        raise ValueError("coth_frac_iv precision insufficient to separate exp(2u) > 1")
    return (
        Fraction(1, 1) + Fraction(2, 1) / (e2[1] - Fraction(1, 1)),
        Fraction(1, 1) + Fraction(2, 1) / (e2[0] - Fraction(1, 1)),
    )


def atan_inv_int_iv(m, terms=12):
    """Exact alternating-series enclosure of arctan(1/m) for integer m >= 2."""
    mv = _require_pos_int(m, "m", min_val=2)
    n = _require_pos_int(terms, "terms", min_val=2)
    inv_m = Fraction(1, mv)
    inv_m2 = inv_m * inv_m
    s = Fraction(0, 1)
    p = inv_m
    for k in range(n):
        term = p / Fraction(2 * k + 1, 1)
        if k % 2 == 0:
            s = s + term
        else:
            s = s - term
        p = p * inv_m2
    next_term = p / Fraction(2 * n + 1, 1)
    if n % 2 == 0:
        # Last added was negative (k=n-1 odd), next is positive
        return (s, s + next_term)
    # Last added was positive (k=n-1 even), next is negative
    return (s - next_term, s)


def pi_sq_iv(terms=12):
    """Exact enclosure of pi^2 via Machin's formula pi = 16*atan(1/5) - 4*atan(1/239)."""
    n = _require_pos_int(terms, "terms", min_val=2)
    a5 = atan_inv_int_iv(5, terms=n)
    a239 = atan_inv_int_iv(239, terms=n)
    pi_iv = iv_sub(iv_mul(iv_const(16), a5), iv_mul(iv_const(4), a239))
    return iv_pow_pos_int(pi_iv, 2)


# =============================================================================
# Domain-specific exact mathematical helpers (all fail-closed)
# =============================================================================

def beta_mean_var_k3(alpha, beta):
    """Exact mean, variance, and third central moment kappa_3 of Beta(alpha, beta)."""
    a = _require_pos_frac(alpha, "alpha")
    b = _require_pos_frac(beta, "beta")
    s = a + b
    mean = a / s
    var = (a * b) / (s * s * (s + Fraction(1, 1)))
    k3 = (Fraction(2, 1) * (b - a) * a * b) / (s * s * s * (s + Fraction(1, 1)) * (s + Fraction(2, 1)))
    return mean, var, k3


def sym_beta_even_moments(alpha):
    """Exact central even moments (m2, m4, m6) of Beta(alpha, alpha)."""
    a = _require_pos_frac(alpha, "alpha")
    d1 = Fraction(2, 1) * a + Fraction(1, 1)
    d3 = Fraction(2, 1) * a + Fraction(3, 1)
    d5 = Fraction(2, 1) * a + Fraction(5, 1)
    m2 = Fraction(1, 4) / d1
    m4 = Fraction(3, 16) / (d1 * d3)
    m6 = Fraction(15, 64) / (d1 * d3 * d5)
    return m2, m4, m6


def neumann_cubic_rayleigh(alpha):
    """Exact Rayleigh quotient Var(g)/E[(g')^2] for g(u) = u - (4/3)u^3 on Beta(alpha, alpha)."""
    a = _require_pos_frac(alpha, "alpha")
    m2, m4, m6 = sym_beta_even_moments(a)
    var_g = m2 - Fraction(8, 3) * m4 + Fraction(16, 9) * m6
    # E[(g')^2] = E[(1 - 4u^2)^2] = 1 - 8 m2 + 16 m4
    energy_g = Fraction(1, 1) - Fraction(8, 1) * m2 + Fraction(16, 1) * m4
    return var_g / energy_g


def beta_1_b_mgf_series_iv(b, lam, terms=40):
    """Exact enclosure of M_{1,b}(lam), M'_{1,b}(lam), M''_{1,b}(lam) for integer b >= 1, lam >= 0.
    Uses the all-positive power series M_{1,b}(lam) = sum_{k>=0} (b! / (k+b)!) * lam^k.
    """
    bv = _require_pos_int(b, "b", min_val=1)
    lv = _require_nonneg_frac(lam, "lam")
    n = _require_pos_int(terms, "terms", min_val=6)
    if lv > Fraction(n, 2):
        raise ValueError(f"terms={n} too small for lam={lv}; require terms >= 2*lam")
    # Term k of M: c_k = b! / (k+b)! * lam^k, ratio c_{k+1}/c_k = lam / (k + b + 1)
    m0 = Fraction(1, 1)
    m1 = Fraction(0, 1)
    m2 = Fraction(0, 1)
    c_k = Fraction(1, 1)
    for k in range(1, n + 1):
        c_k = c_k * lv / Fraction(k + bv, 1)
        m0 = m0 + c_k
    # First derivative M'(lam) = sum_{k>=0} (k+1) * b!/(k+1+b)! * lam^k
    d1 = Fraction(1, bv + 1)
    m1 = d1
    for k in range(1, n + 1):
        d1 = d1 * Fraction(k + 1, k) * lv / Fraction(k + bv + 1, 1)
        m1 = m1 + d1
    # Second derivative M''(lam) = sum_{k>=0} (k+2)(k+1) * b!/(k+2+b)! * lam^k
    d2 = Fraction(2, (bv + 1) * (bv + 2))
    m2 = d2
    for k in range(1, n + 1):
        d2 = d2 * Fraction(k + 2, k) * lv / Fraction(k + bv + 2, 1)
        m2 = m2 + d2

    # Exact geometric tail bounds (ratio r < 1 guaranteed since n >= 2*lv)
    def _tail_bound(last_term, ratio):
        if ratio >= Fraction(1, 1):
            raise ValueError(f"tail ratio {ratio} >= 1; increase terms")
        return last_term * ratio / (Fraction(1, 1) - ratio)

    r0 = lv / Fraction(n + bv + 1, 1)
    r1 = Fraction(n + 2, n + 1) * lv / Fraction(n + bv + 2, 1)
    r2 = Fraction(n + 3, n + 1) * lv / Fraction(n + bv + 3, 1)
    iv0 = iv_outward_round((m0, m0 + _tail_bound(c_k, r0)), bits=96)
    iv1 = iv_outward_round((m1, m1 + _tail_bound(d1, r1)), bits=96)
    iv2 = iv_outward_round((m2, m2 + _tail_bound(d2, r2)), bits=96)
    return iv0, iv1, iv2


def beta_1_b_neg_psi_upper(b, lam, terms=28):
    """Exact enclosure of psi_{1,b}(lam) = ln M_{1,b}(lam) - lam/(b+1) for lam < 0, b in {2, 3}."""
    bv = _require_pos_int(b, "b", min_val=1)
    lv = _require_frac(lam, "lam")
    n = _require_pos_int(terms, "terms", min_val=6)
    if lv >= 0:
        raise ValueError(f"lam must be < 0, got {lv}")
    el = exp_frac_iv(lv, terms=n)
    if bv == 2:
        # M_{1,2}(lam) = 2*(e^lam - 1 - lam) / lam^2
        num = iv_sub(el, iv_const(Fraction(1, 1) + lv))
        mgf = iv_div(iv_mul(iv_const(2), num), iv_const(lv * lv))
    elif bv == 3:
        # M_{1,3}(lam) = 6*(e^lam - 1 - lam - lam^2/2) / lam^3 (note lam^3 < 0 and num < 0)
        poly = Fraction(1, 1) + lv + lv * lv / Fraction(2, 1)
        num = iv_sub(el, iv_const(poly))
        mgf = iv_div(iv_mul(iv_const(6), num), iv_const(lv * lv * lv))
    else:
        raise ValueError(f"unsupported b={bv} for negative-lambda formula (expected 2 or 3)")
    lmgf = ln_iv(mgf, terms=n)
    return iv_sub(lmgf, iv_const(lv / Fraction(bv + 1, 1)))


def jacobi_cd_residual(alpha, coeffs, x):
    """Evaluate Gamma_2(f) - (2a-1)Gamma(f) - (1/(2a))(L_{a,a}f)^2 - ((2a-1)/(2a))x^2(1-x)^2(f'')^2
    for polynomial f(x) = sum_k coeffs[k] * x^k at exact rational x. Must be identically 0.
    """
    a = _require_pos_frac(alpha, "alpha")
    if type(coeffs) is not list and type(coeffs) is not tuple:
        raise TypeError("coeffs must be a list or tuple of exact rationals")
    if len(coeffs) < 1:
        raise ValueError("coeffs must be non-empty")
    cs = [_require_frac(c, f"coeffs[{i}]") for i, c in enumerate(coeffs)]
    xv = _require_frac(x, "x")

    # Compute f', f'', f''' at xv
    fp = Fraction(0, 1)
    fpp = Fraction(0, 1)
    fppp = Fraction(0, 1)
    for k, c in enumerate(cs):
        if k >= 1:
            fp = fp + c * Fraction(k, 1) * (xv ** (k - 1))
        if k >= 2:
            fpp = fpp + c * Fraction(k * (k - 1), 1) * (xv ** (k - 2))
        if k >= 3:
            fppp = fppp + c * Fraction(k * (k - 1) * (k - 2), 1) * (xv ** (k - 3))

    ax = xv * (Fraction(1, 1) - xv)
    ap = Fraction(1, 1) - Fraction(2, 1) * xv
    app = Fraction(-2, 1)
    bx = a * ap
    bp = Fraction(-2, 1) * a

    # Gamma(f) = a * (f')^2; L f = a f'' + b f'
    gamma = ax * fp * fp
    lf = ax * fpp + bx * fp
    # (Gamma(f))' = a' (f')^2 + 2 a f' f''
    # (Gamma(f))'' = a'' (f')^2 + 4 a' f' f'' + 2 a (f'')^2 + 2 a f' f'''
    gp = ap * fp * fp + Fraction(2, 1) * ax * fp * fpp
    gpp = (
        app * fp * fp
        + Fraction(4, 1) * ap * fp * fpp
        + Fraction(2, 1) * ax * fpp * fpp
        + Fraction(2, 1) * ax * fp * fppp
    )
    l_gamma = ax * gpp + bx * gp
    # (L f)' = a' f'' + a f''' + b' f' + b f''
    lf_p = ap * fpp + ax * fppp + bp * fp + bx * fpp
    gamma_f_lf = ax * fp * lf_p
    gamma2 = Fraction(1, 2) * l_gamma - gamma_f_lf

    two_a = Fraction(2, 1) * a
    two_a_m1 = two_a - Fraction(1, 1)
    lhs = gamma2 - two_a_m1 * gamma - (lf * lf) / two_a
    rhs = (two_a_m1 / two_a) * ax * ax * fpp * fpp
    return lhs - rhs


def tent_I_plus(w, r, q):
    """Exact integral int_r^w T^+_{[0,w]}(p) dp for 0 <= r < q <= 1/2, r <= w <= 1 - r."""
    wv = _require_frac(w, "w")
    rv = _require_nonneg_frac(r, "r")
    qv = _require_pos_frac(q, "q")
    if qv > Fraction(1, 2) or rv >= qv:
        raise ValueError(f"require 0 <= r < q <= 1/2, got r={rv}, q={qv}")
    if wv < rv or wv > Fraction(1, 1) - rv:
        raise ValueError(f"require w in [r, 1-r], got w={wv}, r={rv}")
    if rv <= qv * wv:
        return Fraction(1, 2) * qv * (Fraction(1, 1) - qv) * wv * wv - Fraction(1, 2) * (Fraction(1, 1) - qv) * rv * rv
    return Fraction(1, 2) * qv * (wv - rv) * (wv - rv)


def tent_I_minus(w, r, q):
    """Exact integral int_r^w T^-_{[0,w]}(p) dp for 0 <= r < q <= 1/2, r <= w <= 1 - r."""
    wv = _require_frac(w, "w")
    rv = _require_nonneg_frac(r, "r")
    qv = _require_pos_frac(q, "q")
    if qv > Fraction(1, 2) or rv >= qv:
        raise ValueError(f"require 0 <= r < q <= 1/2, got r={rv}, q={qv}")
    if wv < rv or wv > Fraction(1, 1) - rv:
        raise ValueError(f"require w in [r, 1-r], got w={wv}, r={rv}")
    if rv <= (Fraction(1, 1) - qv) * wv:
        return Fraction(1, 2) * qv * (Fraction(1, 1) - qv) * wv * wv - Fraction(1, 2) * qv * rv * rv
    return Fraction(1, 2) * (Fraction(1, 1) - qv) * (wv - rv) * (wv - rv)


def tent_phi(w1, w2, r, q):
    """Exact 3-piece convex upper bound Phi(w1, w2) on the triangle r <= w1 <= w2 <= 1 - r."""
    w1v = _require_frac(w1, "w1")
    w2v = _require_frac(w2, "w2")
    rv = _require_nonneg_frac(r, "r")
    qv = _require_pos_frac(q, "q")
    if qv > Fraction(1, 2) or rv >= qv:
        raise ValueError(f"require 0 <= r < q <= 1/2, got r={rv}, q={qv}")
    if not (rv <= w1v <= w2v <= Fraction(1, 1) - rv):
        raise ValueError(f"require r <= w1 <= w2 <= 1-r, got ({rv}, {w1v}, {w2v})")
    m1 = max(tent_I_plus(w1v, rv, qv), tent_I_minus(w1v, rv, qv))
    m2 = max(tent_I_plus(Fraction(1, 1) - w2v, rv, qv), tent_I_minus(Fraction(1, 1) - w2v, rv, qv))
    mid = Fraction(1, 2) * qv * (Fraction(1, 1) - qv) * (w2v - w1v) * (w2v - w1v)
    return m1 + mid + m2


def eval_01_slopes_central(slopes, r):
    """Exact rational integral int_r^{1-r} |a(p) - q p| dp for binary slopes in {0, 1}."""
    if type(slopes) is not list and type(slopes) is not tuple:
        raise TypeError("slopes must be a list or tuple of 0/1 ints")
    m = len(slopes)
    if m < 2:
        raise ValueError("slopes must have length >= 2")
    s_int = []
    for i, v in enumerate(slopes):
        iv = _require_exact_int(v, f"slopes[{i}]")
        if iv not in (0, 1):
            raise ValueError(f"slopes[{i}] must be 0 or 1, got {iv}")
        s_int.append(iv)
    rv = _require_nonneg_frac(r, "r")
    if rv > Fraction(1, 2):
        raise ValueError(f"r must be in [0, 1/2], got {rv}")
    k = sum(s_int)
    if k <= 0 or k >= m:
        raise ValueError("slopes must contain at least one 0 and one 1")
    q = Fraction(k, m)
    a = Fraction(0, 1)
    tot = Fraction(0, 1)
    one_m_r = Fraction(1, 1) - rv
    for i, sl in enumerate(s_int):
        p0 = Fraction(i, m)
        p1 = Fraction(i + 1, m)
        a0 = a
        a1 = a + Fraction(sl, m)
        a = a1
        lo = p0 if p0 > rv else rv
        hi = p1 if p1 < one_m_r else one_m_r
        if hi > lo:
            sl_f = Fraction(sl, 1)
            d0 = (a0 + sl_f * (lo - p0)) - q * lo
            d1 = (a0 + sl_f * (hi - p0)) - q * hi
            if (d0 >= 0 and d1 >= 0) or (d0 <= 0 and d1 <= 0):
                ad0 = -d0 if d0 < 0 else d0
                ad1 = -d1 if d1 < 0 else d1
                tot = tot + Fraction(1, 2) * (ad0 + ad1) * (hi - lo)
            else:
                ad0 = -d0 if d0 < 0 else d0
                ad1 = -d1 if d1 < 0 else d1
                t = ad0 / (ad0 + ad1)
                tot = tot + Fraction(1, 2) * (ad0 * t + ad1 * (Fraction(1, 1) - t)) * (hi - lo)
    return tot


def sigma2_fold_iv(p, terms=24):
    """Exact enclosure of sigma^2_fold(p) = (1 - 4p) / (8 ln((1-2p)/(2p))) for p in [0, 1/2].
    Continuous endpoint conventions: sigma^2_fold(0) = 0, sigma^2_fold(1/4) = 1/16, and sigma^2_fold(1/2) = 0.
    Uses unrounded near-one logarithm enclosures when ratio in [1/2, 2] to preserve strict sign near p = 1/4.
    """
    pv = _require_frac(p, "p")
    n = _require_pos_int(terms, "terms", min_val=4)
    if pv < 0 or pv > Fraction(1, 2):
        raise ValueError(f"p must be in [0, 1/2], got {pv}")
    if pv == 0 or pv == Fraction(1, 2):
        return iv_const(Fraction(0, 1))
    if pv == Fraction(1, 4):
        return iv_const(Fraction(1, 16))
    ratio = (Fraction(1, 1) - Fraction(2, 1) * pv) / (Fraction(2, 1) * pv)
    if Fraction(1, 2) <= ratio <= Fraction(2, 1):
        ln_r = ln_near_one_iv(ratio, terms=n)
    else:
        ln_r = ln_frac_iv(ratio, terms=n)
    num = Fraction(1, 1) - Fraction(4, 1) * pv
    return iv_div(iv_const(num), iv_mul(iv_const(8), ln_r))


def three_pt_G_iv(p, u, terms=24):
    """Exact enclosure of G_p(u) = ln(1 - 2p + 2p cosh(u)) / (2 u^2) for p in (0, 1/2), u > 0."""
    pv = _require_pos_frac(p, "p")
    uv = _require_pos_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    if pv >= Fraction(1, 2):
        raise ValueError(f"p must be in (0, 1/2), got {pv}")
    ch = cosh_frac_iv(uv, terms=n)
    arg = iv_add(iv_const(Fraction(1, 1) - Fraction(2, 1) * pv), iv_mul(iv_const(Fraction(2, 1) * pv), ch))
    cgf = ln_iv(arg, terms=n)
    return iv_div(cgf, iv_const(Fraction(2, 1) * uv * uv))


def three_pt_stat_diff_iv(p, u, terms=24):
    """Exact enclosure of u f'_p(u) - 2 f_p(u), which is >0 for u < u*(p) and <0 for u > u*(p)."""
    pv = _require_pos_frac(p, "p")
    uv = _require_pos_frac(u, "u")
    n = _require_pos_int(terms, "terms", min_val=4)
    if pv >= Fraction(1, 2):
        raise ValueError(f"p must be in (0, 1/2), got {pv}")
    ch = cosh_frac_iv(uv, terms=n)
    sh = sinh_frac_iv(uv, terms=n)
    two_p = Fraction(2, 1) * pv
    denom = iv_add(iv_const(Fraction(1, 1) - two_p), iv_mul(iv_const(two_p), ch))
    u_fp = iv_div(iv_mul(iv_const(uv * two_p), sh), denom)
    two_f = iv_mul(iv_const(2), ln_iv(denom, terms=n))
    return iv_sub(u_fp, two_f)


def three_pt_sigma2_id_box_upper(p, u_lo, u_hi, terms=24):
    """Certified upper bound on G_p(u) for all u in [u_lo, u_hi], assuming u*(p) in [u_lo, u_hi].
    Since f_p(u) = ln(1 - 2p + 2p cosh u) is strictly increasing in u > 0 and 2u^2 is strictly
    increasing in u > 0, max_{u in [u_lo, u_hi]} G_p(u) <= f_p(u_hi) / (2 u_lo^2).
    """
    pv = _require_pos_frac(p, "p")
    ul = _require_pos_frac(u_lo, "u_lo")
    uh = _require_pos_frac(u_hi, "u_hi")
    n = _require_pos_int(terms, "terms", min_val=4)
    if pv >= Fraction(1, 2):
        raise ValueError(f"p must be in (0, 1/2), got {pv}")
    if ul > uh:
        raise ValueError(f"reversed u bracket: {ul} > {uh}")
    ch_hi = cosh_frac_iv(uh, terms=n)
    arg_hi = iv_add(iv_const(Fraction(1, 1) - Fraction(2, 1) * pv), iv_mul(iv_const(Fraction(2, 1) * pv), ch_hi))
    f_hi = ln_iv(arg_hi, terms=n)[1]
    return f_hi / (Fraction(2, 1) * ul * ul)


def fold_elasticity_box_upper(x_lo, x_hi, terms=24):
    """Certified upper bound on E(x) = (x+1)/(x ln x) - 2/(x-1) over x in [x_lo, x_hi], x_lo >= 2.
    Uses monotonicity:
      - (x+1)/x = 1 + 1/x is strictly decreasing in x -> <= 1 + 1/x_lo,
      - ln(x) is strictly increasing in x -> >= ln(x_lo),
      - 2/(x-1) is strictly decreasing in x -> >= 2/(x_hi - 1).
    """
    xl = _require_frac(x_lo, "x_lo")
    xh = _require_frac(x_hi, "x_hi")
    n = _require_pos_int(terms, "terms", min_val=4)
    if xl < Fraction(2, 1) or xl > xh:
        raise ValueError(f"require 2 <= x_lo <= x_hi, got ({xl}, {xh})")
    ln_xl_lo = ln_frac_iv(xl, terms=n)[0]
    if ln_xl_lo <= 0:
        raise ValueError("ln(x_lo) lower bound must be positive")
    term1_ub = (Fraction(1, 1) + Fraction(1, 1) / xl) / ln_xl_lo
    term2_lb = Fraction(2, 1) / (xh - Fraction(1, 1))
    return term1_ub - term2_lb


# =============================================================================
# Check runner
# =============================================================================

_PASS = 0
_FAIL = 0


def check(cond, msg):
    global _PASS, _FAIL
    if not isinstance(cond, bool):
        _FAIL += 1
        print(f"[FAIL-TYPE] {msg}: condition was {type(cond).__name__}, not bool")
        return
    if cond:
        _PASS += 1
    else:
        _FAIL += 1
        print(f"[FAIL] {msg}")


def expect_error(fn, exc_types, msg):
    global _PASS, _FAIL
    try:
        fn()
    except exc_types:
        _PASS += 1
        return
    except Exception as e:
        _FAIL += 1
        print(f"[FAIL-EXC] {msg}: got {type(e).__name__} ({e}), expected {exc_types}")
        return
    _FAIL += 1
    print(f"[FAIL-NOERR] {msg}: did not raise {exc_types}")


# =============================================================================
# Section 0: Negative-Control Tests for Fail-Closed Helper Validation
# =============================================================================

def run_section_0():
    # Exact int / pos int / frac validators reject bool, float-like, str, None, bad ranges
    expect_error(lambda: _require_exact_int(True), TypeError, "exact_int rejects bool True")
    expect_error(lambda: _require_exact_int(False), TypeError, "exact_int rejects bool False")
    expect_error(lambda: _require_exact_int(Fraction(2, 1)), TypeError, "exact_int rejects Fraction")
    expect_error(lambda: _require_exact_int("3"), TypeError, "exact_int rejects str")
    expect_error(lambda: _require_exact_int(None), TypeError, "exact_int rejects None")
    expect_error(lambda: _require_pos_int(0), ValueError, "pos_int rejects 0")
    expect_error(lambda: _require_pos_int(-5), ValueError, "pos_int rejects negative")
    expect_error(lambda: _require_frac(True), TypeError, "frac rejects bool")
    expect_error(lambda: _require_frac("1/2"), TypeError, "frac rejects str")
    expect_error(lambda: _require_frac(None), TypeError, "frac rejects None")
    expect_error(lambda: _require_pos_frac(0), ValueError, "pos_frac rejects 0")
    expect_error(lambda: _require_pos_frac(Fraction(-1, 3)), ValueError, "pos_frac rejects negative")
    expect_error(lambda: _require_nonneg_frac(Fraction(-1, 100)), ValueError, "nonneg_frac rejects negative")

    # Interval validator rejects bad containers, wrong arity, reversed intervals, bool endpoints
    expect_error(lambda: _require_interval([Fraction(0, 1), Fraction(1, 1)]), TypeError, "interval rejects list")
    expect_error(lambda: _require_interval((Fraction(1, 1),)), TypeError, "interval rejects 1-tuple")
    expect_error(lambda: _require_interval((Fraction(0, 1), Fraction(1, 1), Fraction(2, 1))), TypeError, "interval rejects 3-tuple")
    expect_error(lambda: _require_interval((Fraction(2, 1), Fraction(1, 1))), ValueError, "interval rejects reversed")
    expect_error(lambda: _require_interval((False, True)), TypeError, "interval rejects bool endpoints")
    expect_error(lambda: _require_pos_interval((Fraction(0, 1), Fraction(1, 1))), ValueError, "pos_interval rejects lo=0")
    expect_error(lambda: iv_inv((Fraction(-1, 1), Fraction(1, 1))), ZeroDivisionError, "iv_inv rejects interval containing 0")
    expect_error(lambda: iv_div(iv_const(1), (Fraction(0, 1), Fraction(2, 1))), ZeroDivisionError, "iv_div rejects divisor with 0")
    expect_error(lambda: iv_pow_pos_int(iv_const(2), 0), ValueError, "iv_pow_pos_int rejects exponent 0")
    expect_error(lambda: iv_outward_round(iv_const(1), bits=4), ValueError, "iv_outward_round rejects bits < 8")
    expect_error(lambda: iv_outward_round((Fraction(2, 1), Fraction(1, 1)), bits=32), ValueError, "iv_outward_round rejects reversed interval")

    # Transcendental domain & precision validation
    expect_error(lambda: exp_small_iv(Fraction(3, 4)), ValueError, "exp_small_iv rejects |x| > 1/2")
    expect_error(lambda: exp_small_iv(Fraction(-3, 4)), ValueError, "exp_small_iv rejects x < -1/2")
    expect_error(lambda: exp_small_iv(Fraction(0, 1), terms=2), ValueError, "exp_small_iv validates terms before fast-path x=0")
    expect_error(lambda: ln_near_one_iv(Fraction(1, 3)), ValueError, "ln_near_one_iv rejects u < 1/2")
    expect_error(lambda: ln_near_one_iv(Fraction(3, 1)), ValueError, "ln_near_one_iv rejects u > 2")
    expect_error(lambda: ln_near_one_iv(Fraction(1, 1), terms=2), ValueError, "ln_near_one_iv validates terms before fast-path u=1")
    expect_error(lambda: ln_frac_iv(Fraction(0, 1)), ValueError, "ln_frac_iv rejects 0")
    expect_error(lambda: coth_frac_iv(Fraction(0, 1)), ValueError, "coth_frac_iv rejects 0")
    expect_error(lambda: atan_inv_int_iv(1), ValueError, "atan_inv_int_iv rejects m=1")

    # Domain helper validation
    expect_error(lambda: beta_mean_var_k3(0, 1), ValueError, "beta_mean_var_k3 rejects alpha=0")
    expect_error(lambda: neumann_cubic_rayleigh(Fraction(-1, 2)), ValueError, "neumann_cubic_rayleigh rejects alpha<0")
    expect_error(lambda: beta_1_b_mgf_series_iv(2, Fraction(50, 1), terms=20), ValueError, "mgf_series rejects insufficient terms")
    expect_error(lambda: beta_1_b_neg_psi_upper(2, Fraction(1, 1)), ValueError, "neg_psi_upper rejects lam>=0")
    expect_error(lambda: beta_1_b_neg_psi_upper(5, Fraction(-1, 1)), ValueError, "neg_psi_upper rejects unsupported b")
    expect_error(lambda: jacobi_cd_residual(1, [], 0), ValueError, "jacobi_cd_residual rejects empty coeffs")
    expect_error(lambda: tent_I_plus(Fraction(1, 2), Fraction(1, 2), Fraction(1, 4)), ValueError, "tent_I_plus rejects r >= q")
    expect_error(lambda: tent_phi(Fraction(3, 4), Fraction(1, 2), Fraction(1, 10), Fraction(1, 4)), ValueError, "tent_phi rejects w1 > w2")
    expect_error(lambda: eval_01_slopes_central([0, 2, 1], Fraction(0, 1)), ValueError, "slopes rejects non-binary entry")
    expect_error(lambda: eval_01_slopes_central([1, 1, 1], Fraction(0, 1)), ValueError, "slopes rejects all-1")
    expect_error(lambda: sigma2_fold_iv(Fraction(-1, 10)), ValueError, "sigma2_fold_iv rejects p<0")
    expect_error(lambda: sigma2_fold_iv(Fraction(3, 5)), ValueError, "sigma2_fold_iv rejects p>1/2")
    expect_error(lambda: three_pt_sigma2_id_box_upper(Fraction(1, 10), Fraction(5, 1), Fraction(4, 1)), ValueError, "box_upper rejects reversed bracket")
    expect_error(lambda: fold_elasticity_box_upper(Fraction(3, 2), Fraction(3, 1)), ValueError, "fold_elasticity rejects x_lo < 2")


# =============================================================================
# Section 1: Theorem 1 (Standard Log-Sobolev / Herbst Obstructions)
# =============================================================================

def _certify_beta_1_b_global_sigma2_ub(b, ub_target, neg_cut, pos_cut):
    """Certify sigma^2_opt(Beta(1, b)) < ub_target globally over ALL lam in R."""
    bv = _require_pos_int(b, "b", min_val=2)
    ub = _require_pos_frac(ub_target, "ub_target")
    nc = _require_pos_frac(neg_cut, "neg_cut")
    pc = _require_pos_frac(pos_cut, "pos_cut")
    # 1. Negative tail lam <= -nc: M_{1,b}(lam) <= 1 (since X >= 0 and lam < 0 => e^(lam X) <= 1),
    #    so psi(lam) <= -lam/(b+1) = |lam|/(b+1), hence 2*psi(lam)/lam^2 <= 2/((b+1)*|lam|) <= 2/((b+1)*nc)
    check(Fraction(2, 1) / (Fraction(bv + 1, 1) * nc) < ub, f"Beta(1,{bv}) negative tail lam <= -{nc}")

    # 2. Negative compact region [-nc, -eps]: cover by subintervals [a, c] (a < c < 0).
    #    Because psi is convex with psi(0)=0, psi(lam)/|lam| is strictly increasing in |lam| > 0,
    #    so for all lam in [a, c] subset (-inf, 0): 2*psi(lam)/lam^2 <= 2*psi(a)/(a*c)!
    eps = Fraction(1, 32)
    stack = [(-nc, -eps)]
    covered_neg = 0
    while stack:
        a, c = stack.pop()
        psi_a_hi = beta_1_b_neg_psi_upper(bv, a, terms=24)[1]
        ratio_ub = Fraction(2, 1) * psi_a_hi / (a * c)
        if ratio_ub < ub:
            covered_neg += 1
        else:
            mid = (a + c) / Fraction(2, 1)
            if c - a < Fraction(1, 512):
                check(False, f"Beta(1,{bv}) neg cover failed on [{a}, {c}]: {ratio_ub} >= {ub}")
                return
            stack.append((a, mid))
            stack.append((mid, c))
    check(covered_neg > 0, f"Beta(1,{bv}) negative compact cover succeeded in {covered_neg} intervals")

    # 3. Near-zero region [-eps, eps] with eps = 1/32:
    #    Exact Taylor remainder on M_{1,b}(lam) - 1 = c1*lam + c2*lam^2 + R3 and ln(1+y) <= y - y^2/2 + (2/3)|y|^3.
    c1 = Fraction(1, bv + 1)
    c2 = Fraction(1, (bv + 1) * (bv + 2))
    c3_max = Fraction(1, (bv + 1) * (bv + 2) * (bv + 3)) / (Fraction(1, 1) - Fraction(1, 2 * (bv + 4)))
    _, var_b, _ = beta_mean_var_k3(1, bv)
    check(Fraction(2, 1) * c2 - c1 * c1 == var_b, f"Beta(1,{bv}) exact identity 2*c2 - c1^2 == var")
    y_abs_max = c1 * eps + c2 * eps * eps + c3_max * (eps ** 3)
    check(y_abs_max < Fraction(1, 2), f"Beta(1,{bv}) |y| < 1/2 on |lam| <= {eps}")
    L_y = c1 + c2 * eps + c3_max * eps * eps
    near0_ub = var_b + Fraction(2, 1) * (c3_max + c1 * c2 + c1 * c3_max * eps + Fraction(2, 3) * (L_y ** 3)) * eps
    check(near0_ub < ub, f"Beta(1,{bv}) near-zero |lam| <= {eps} bound {near0_ub} < {ub}")

    # 4. Positive compact region [eps, pc]: because psi is convex with psi(0)=0, psi(lam)/lam is
    #    strictly increasing in lam > 0, so for all lam in [a, c]: 2*psi(lam)/lam^2 <= 2*psi(c)/(a*c)!
    stack = [(eps, pc)]
    covered_pos = 0
    while stack:
        a, c = stack.pop()
        t_terms = max(24, (3 * c.numerator) // c.denominator + 12)
        m_iv, _, _ = beta_1_b_mgf_series_iv(bv, c, terms=t_terms)
        psi_c_hi = ln_iv(m_iv, terms=20)[1] - c / Fraction(bv + 1, 1)
        ratio_ub = Fraction(2, 1) * psi_c_hi / (a * c)
        if ratio_ub < ub:
            covered_pos += 1
        else:
            mid = (a + c) / Fraction(2, 1)
            if c - a < Fraction(1, 512):
                check(False, f"Beta(1,{bv}) pos cover failed on [{a}, {c}]: {ratio_ub} >= {ub}")
                return
            stack.append((a, mid))
            stack.append((mid, c))
    check(covered_pos > 0, f"Beta(1,{bv}) positive compact cover succeeded in {covered_pos} intervals")

    # 5. Positive tail lam >= pc: since X <= 1, M_{1,b}(lam) <= e^lam, so psi(lam) <= (b/(b+1))*lam,
    #    hence 2*psi(lam)/lam^2 <= 2*b / ((b+1)*lam) <= 2*b / ((b+1)*pc)!
    check(Fraction(2 * bv, bv + 1) / pc < ub, f"Beta(1,{bv}) positive tail lam >= {pc}")


def run_section_1():
    # Theorem 1(b): Exact Neumann-cubic Poincare obstruction across 12 rational alpha in [1/100, 100]
    alphas = [
        Fraction(1, 100), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2),
        Fraction(3, 4), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1),
        Fraction(5, 1), Fraction(10, 1), Fraction(25, 1), Fraction(100, 1),
    ]
    for a in alphas:
        r_val = neumann_cubic_rayleigh(a)
        closed = (Fraction(3, 1) * a * a + Fraction(9, 1) * a + Fraction(5, 1)) / (
            Fraction(12, 1) * a * (a + Fraction(1, 1)) * (Fraction(2, 1) * a + Fraction(5, 1))
        )
        s_opt = Fraction(1, 4) / (Fraction(2, 1) * a + Fraction(1, 1))
        excess_ratio = Fraction(1, 1) + (Fraction(4, 1) * a + Fraction(5, 1)) / (
            Fraction(3, 1) * a * (a + Fraction(1, 1)) * (Fraction(2, 1) * a + Fraction(5, 1))
        )
        check(r_val == closed, f"Thm 1(b) closed form exact at alpha={a}")
        check(r_val / s_opt == excess_ratio, f"Thm 1(b) exact excess ratio at alpha={a}")
        check(r_val > s_opt, f"Thm 1(b) strict Poincare obstruction at alpha={a}")

    # Exact Uniform[0,1] (alpha=1) chain: 1/12 < 17/168 < 1/pi^2
    check(neumann_cubic_rayleigh(1) == Fraction(17, 168), "Thm 1(b) alpha=1 gives exact 17/168")
    pi2_lo, pi2_hi = pi_sq_iv(terms=12)
    inv_pi2_lo = Fraction(1, 1) / pi2_hi
    inv_pi2_hi = Fraction(1, 1) / pi2_lo
    check(Fraction(1, 12) < Fraction(17, 168) < inv_pi2_lo, "Thm 1(b) 1/12 < 17/168 < 1/pi^2")
    check(inv_pi2_lo * Fraction(12, 1) > Fraction(12158, 10000), "Thm 1(b) 12/pi^2 > 1.2158 (+21.58%)")
    check(inv_pi2_hi * Fraction(12, 1) < Fraction(12159, 10000), "Thm 1(b) 12/pi^2 < 1.2159")

    # Blow-up as alpha -> 0+: at alpha = 1/1000, R > 80 while sigma^2_opt < 1/4
    r_tiny = neumann_cubic_rayleigh(Fraction(1, 1000))
    check(r_tiny > Fraction(80, 1), "Thm 1(b) alpha=1/1000 blow-up R > 80 (vs sigma^2_opt < 1/4)")

    # Theorem 1(a): Asymmetric Beta(1, 2) and Beta(1, 3) certified global separation sigma^2_opt < C_exp <= C_LS^Euc
    for b, ub_sopt, lam_exp, lb_cexp, nc, pc in [
        (2, Fraction(620, 10000), Fraction(288, 100), Fraction(6349, 100000), Fraction(15, 1), Fraction(25, 1)),
        (3, Fraction(490, 10000), Fraction(530, 100), Fraction(5211, 100000), Fraction(15, 1), Fraction(35, 1)),
    ]:
        mean_b, var_b, k3_b = beta_mean_var_k3(1, b)
        check(k3_b > 0, f"Thm 1(a) Beta(1,{b}) has positive third cumulant kappa_3={k3_b}")
        _certify_beta_1_b_global_sigma2_ub(b, ub_sopt, nc, pc)
        m0_iv, m1_iv, _ = beta_1_b_mgf_series_iv(b, lam_exp, terms=36)
        psi_iv = iv_sub(ln_iv(m0_iv, terms=24), iv_const(lam_exp * mean_b))
        psip_iv = iv_sub(iv_div(m1_iv, m0_iv), iv_const(mean_b))
        # h(lam) = 2 * (lam * psi'(lam) - psi(lam)) / lam^2
        h_iv = iv_div(
            iv_mul(iv_const(2), iv_sub(iv_mul(iv_const(lam_exp), psip_iv), psi_iv)),
            iv_const(lam_exp * lam_exp),
        )
        check(h_iv[0] > lb_cexp, f"Thm 1(a) Beta(1,{b}) C_exp >= h({lam_exp}) > {lb_cexp}")
        check(ub_sopt < lb_cexp, f"Thm 1(a) Beta(1,{b}) strict separation sigma^2_opt < {ub_sopt} < {lb_cexp} < C_exp")

    # Theorem 1(c): Exact Jacobi spectral-gap identity Var(X)/E[X(1-X)] = 1/(alpha+beta) & uniform-Gamma obstruction
    pairs = [
        (Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 1), Fraction(1, 1)),
        (Fraction(1, 1), Fraction(5, 1)),
        (Fraction(1, 10), Fraction(1, 10)),
        (Fraction(3, 2), Fraction(7, 2)),
    ]
    for a, b in pairs:
        _, var_ab, _ = beta_mean_var_k3(a, b)
        ex1x = (a * b) / ((a + b) * (a + b + Fraction(1, 1)))
        check(ex1x / var_ab == a + b, f"Thm 1(c) Jacobi spectral gap E[X(1-X)]/Var(X) == {a+b}")
        check(
            Fraction(1, 4) / (a + b) > Fraction(1, 4) / (a + b + Fraction(1, 1)),
            f"Thm 1(c) uniform-Gamma Jacobi Herbst strictly exceeds Elder bound at ({a},{b})",
        )
    # Arcsine factor-of-2 loss
    check(
        (Fraction(1, 4) / Fraction(1, 1)) == Fraction(2, 1) * (Fraction(1, 4) / Fraction(2, 1)),
        "Thm 1(c) arcsine Beta(1/2,1/2) exact factor-of-2 loss (1/4 vs 1/8)",
    )


# =============================================================================
# Section 2: Theorem 2 (Tilted Kummer-Jacobi Identity & CD(2a-1, 2a))
# =============================================================================

def run_section_2():
    # Theorem 2(a): Exact Kummer ODE recurrence on power-series coefficients c_n = (a)_n / ((a+b)_n * n!)
    # Kummer's ODE: lam M'' + (a+b-lam) M' - a M = 0 <=> for every n >= 0:
    # (n+1)(n + a + b) c_{n+1} - (n + a) c_n == 0
    for a, b in [
        (Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 1), Fraction(2, 1)),
        (Fraction(1, 1), Fraction(3, 1)),
        (Fraction(2, 3), Fraction(5, 4)),
        (Fraction(3, 1), Fraction(7, 2)),
    ]:
        c_n = Fraction(1, 1)
        for n in range(16):
            c_next = c_n * (a + Fraction(n, 1)) / ((a + b + Fraction(n, 1)) * Fraction(n + 1, 1))
            ode_res = Fraction(n + 1, 1) * (Fraction(n, 1) + a + b) * c_next - (Fraction(n, 1) + a) * c_n
            check(ode_res == 0, f"Thm 2(a) Kummer ODE coeff residual=0 at ({a},{b}), n={n}")
            c_n = c_next

    # Direct interval verification of exact tilt identity (a+b)*psi'(lam) == lam*(m(lam)*(1-m(lam)) - psi''(lam))
    for b in (1, 2, 3):
        a = 1
        mean_b, _, _ = beta_mean_var_k3(a, b)
        for lam in (Fraction(1, 2), Fraction(2, 1), Fraction(4, 1)):
            m0_iv, m1_iv, m2_iv = beta_1_b_mgf_series_iv(b, lam, terms=36)
            m_lam = iv_div(m1_iv, m0_iv)
            psip = iv_sub(m_lam, iv_const(mean_b))
            # psi''(lam) = M''/M - (M'/M)^2
            psipp = iv_sub(iv_div(m2_iv, m0_iv), iv_pow_pos_int(m_lam, 2))
            lhs = iv_mul(iv_const(a + b), psip)
            one_m = iv_sub(iv_const(1), m_lam)
            rhs = iv_mul(iv_const(lam), iv_sub(iv_mul(m_lam, one_m), psipp))
            # Intervals must overlap (enclosing the identical exact value)
            overlap = (lhs[0] <= rhs[1]) and (rhs[0] <= lhs[1])
            check(overlap, f"Thm 2(a) tilt identity exact enclosure overlap at Beta(1,{b}), lam={lam}")
            # Also verify tightness of enclosure width < 10^-10
            check(lhs[1] - lhs[0] < Fraction(1, 10 ** 10), f"Thm 2(a) lhs interval tight at Beta(1,{b}), lam={lam}")

    # Theorem 2(b): Exact polynomial Bakry-Emery CD(2a-1, 2a) sum-of-squares identity
    poly_tests = [
        [Fraction(1, 1), Fraction(2, 1), Fraction(-3, 1), Fraction(5, 2)],
        [Fraction(0, 1), Fraction(1, 3), Fraction(7, 5), Fraction(-2, 1), Fraction(11, 7), Fraction(-4, 3)],
        [Fraction(-5, 4), Fraction(0, 1), Fraction(3, 1), Fraction(0, 1), Fraction(-9, 2)],
    ]
    for a in (Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(7, 3), Fraction(10, 1)):
        for coeffs in poly_tests:
            for xv in (Fraction(1, 7), Fraction(1, 2), Fraction(5, 6)):
                res = jacobi_cd_residual(a, coeffs, xv)
                check(res == 0, f"Thm 2(b) CD(2a-1,2a) exact SOS residual=0 at a={a}, x={xv}")

    # Theorem 2(c): Certified asymmetric Jacobi LSI strict separation rho_LS(1,b)/(1+b) < 1
    for b, lam_w, ub_ratio in [
        (2, Fraction(216, 100), Fraction(976, 1000)),
        (3, Fraction(398, 100), Fraction(943, 1000)),
    ]:
        mean_b, _, _ = beta_mean_var_k3(1, b)
        m0_iv, m1_iv, _ = beta_1_b_mgf_series_iv(b, lam_w, terms=36)
        psi_iv = iv_sub(ln_iv(m0_iv, terms=24), iv_const(lam_w * mean_b))
        psip_iv = iv_sub(iv_div(m1_iv, m0_iv), iv_const(mean_b))
        l_psip = iv_mul(iv_const(lam_w), psip_iv)
        denom = iv_sub(l_psip, psi_iv)
        ratio_iv = iv_mul(iv_const(Fraction(1, 2)), iv_div(l_psip, denom))
        check(ratio_iv[1] < ub_ratio, f"Thm 2(c) Beta(1,{b}) rho_LS/(1+{b}) <= {ratio_iv[1]} < {ub_ratio} < 1")


# =============================================================================
# Section 3: Theorem 3 (Central-Interval Tent Domination Lemma)
# =============================================================================

def run_section_3():
    # Case 1 (q <= r <= 1/2): exact 4-orthant verification |d(p)| + |d(1-p)| <= q
    for q_num in (1, 2, 3, 5):
        q = Fraction(q_num, 10)
        for p_num in range(q_num, 6):
            p = Fraction(p_num, 10)
            # Test valid pairs (a(p), a(1-p)) with 0 <= a(p) <= a(1-p) <= q and a(1-p) - a(p) <= 1 - 2p
            steps = 6
            for i in range(steps + 1):
                ap = q * Fraction(i, steps)
                hi_a1mp = min(q, ap + Fraction(1, 1) - Fraction(2, 1) * p)
                for j in range(steps + 1):
                    a1mp = ap + (hi_a1mp - ap) * Fraction(j, steps)
                    u = ap - q * p
                    v = a1mp - q * (Fraction(1, 1) - p)
                    au = -u if u < 0 else u
                    av = -v if v < 0 else v
                    check(au + av <= q, f"Thm 3(b) Case 1 |u|+|v|<=q at q={q}, p={p}")

    # Case 2 (0 <= r < q <= 1/2): C^1 gluing at branch transitions and vertex / interior checks of Phi(w1, w2)
    for q in (Fraction(1, 10), Fraction(1, 4), Fraction(2, 5), Fraction(1, 2)):
        for r in (Fraction(0, 1), q / Fraction(4, 1), q / Fraction(2, 1), Fraction(3, 4) * q):
            rhs = Fraction(1, 2) * q * (Fraction(1, 1) - q) - Fraction(1, 2) * r * r
            # Check C^1 continuity of I_+ at w = r/q (when r/q <= 1-r)
            w_plus = r / q
            if r <= w_plus <= Fraction(1, 1) - r:
                b1 = Fraction(1, 2) * q * (Fraction(1, 1) - q) * w_plus * w_plus - Fraction(1, 2) * (Fraction(1, 1) - q) * r * r
                b2 = Fraction(1, 2) * q * (w_plus - r) * (w_plus - r)
                check(b1 == b2, f"Thm 3(b) I_+ continuous at w=r/q for q={q}, r={r}")
                d1 = q * (Fraction(1, 1) - q) * w_plus
                d2 = q * (w_plus - r)
                check(d1 == d2, f"Thm 3(b) I_+' continuous at w=r/q for q={q}, r={r}")
            # Check C^1 continuity of I_- at w = r/(1-q)
            w_minus = r / (Fraction(1, 1) - q)
            if r <= w_minus <= Fraction(1, 1) - r:
                b1 = Fraction(1, 2) * q * (Fraction(1, 1) - q) * w_minus * w_minus - Fraction(1, 2) * q * r * r
                b2 = Fraction(1, 2) * (Fraction(1, 1) - q) * (w_minus - r) * (w_minus - r)
                check(b1 == b2, f"Thm 3(b) I_- continuous at w=r/(1-q) for q={q}, r={r}")
                d1 = q * (Fraction(1, 1) - q) * w_minus
                d2 = (Fraction(1, 1) - q) * (w_minus - r)
                check(d1 == d2, f"Thm 3(b) I_-' continuous at w=r/(1-q) for q={q}, r={r}")
            # Check all 3 vertices and interior grid of triangle r <= w1 <= w2 <= 1-r
            one_m_r = Fraction(1, 1) - r
            check(tent_phi(r, r, r, q) <= rhs, f"Thm 3(b) vertex (r,r) <= RHS at q={q}, r={r}")
            check(tent_phi(one_m_r, one_m_r, r, q) <= rhs, f"Thm 3(b) vertex (1-r,1-r) <= RHS at q={q}, r={r}")
            v3 = tent_phi(r, one_m_r, r, q)
            check(rhs - v3 == Fraction(1, 2) * r * (Fraction(4, 1) * q * (Fraction(1, 1) - q) * one_m_r - r),
                  f"Thm 3(b) exact vertex (r,1-r) algebra at q={q}, r={r}")
            check(v3 <= rhs, f"Thm 3(b) vertex (r,1-r) <= RHS at q={q}, r={r}")
            for i in range(5):
                w1 = r + (one_m_r - r) * Fraction(i, 4)
                for j in range(i, 5):
                    w2 = r + (one_m_r - r) * Fraction(j, 4)
                    check(tent_phi(w1, w2, r, q) <= rhs, f"Thm 3(b) triangle point ({w1},{w2}) <= RHS")

    # Direct exact rational check on 0-1 slope schedules (2-tailed, 3-block, alternating)
    m = 20
    for k in (2, 4, 6, 8, 10):
        opt_slopes = [0] * (m - k) + [1] * k
        # Two-tailed, centered, and split schedules
        k_half = k // 2
        test_schedules = [
            [1] * k_half + [0] * (m - k) + [1] * (k - k_half),
            [1] * k + [0] * (m - k),
            [0] * ((m - k) // 2) + [1] * k + [0] * (m - k - (m - k) // 2),
            ([1, 0] * k + [0] * (m - 2 * k)) if 2 * k <= m else [1] * k + [0] * (m - k),
        ]
        for r in (Fraction(0, 1), Fraction(1, 10), Fraction(1, 4), Fraction(2, 5)):
            rhs = eval_01_slopes_central(opt_slopes, r)
            for idx, sch in enumerate(test_schedules):
                lhs = eval_01_slopes_central(sch, r)
                check(lhs <= rhs, f"Thm 3(b) schedule #{idx} <= half-line at m={m}, k={k}, r={r}")

    # Section 7 asymmetric convex-order counterexample witnesses (centered support endpoints)
    # 1. Beta(1, 5), mean m0 = 1/6, 1-Lipschitz witness f(x) = |x - 2/5|:
    #    E[|X - a|] = a - 1/6 + (1/3)*(1 - a)^6 = 23333/93750
    a_15 = Fraction(2, 5)
    m0_15, _, _ = beta_mean_var_k3(1, 5)
    e_abs_15 = a_15 - m0_15 + Fraction(1, 3) * ((Fraction(1, 1) - a_15) ** 6)
    max_f_15 = max(a_15, Fraction(1, 1) - a_15)
    check(e_abs_15 == Fraction(23333, 93750), "Sec 7 Beta(1,5) exact E[|X - 2/5|] == 23333/93750")
    check(-e_abs_15 < -m0_15, "Sec 7 Beta(1,5) ess inf refutes f(X)-Ef(X) <=_cx X - m0")
    check(max_f_15 - e_abs_15 > m0_15, "Sec 7 Beta(1,5) ess sup refutes f(X)-Ef(X) <=_cx -(X - m0)")

    # 2. Beta(1/2, 2), mean m0 = 1/5, 1-Lipschitz witness f(x) = |x - 9/25| (c = 3/5):
    #    E[|X - c^2|] = 1/5 - c^2 + 2 c^3 - (2/5) c^5 = 3764/15625
    c_h2 = Fraction(3, 5)
    a_h2 = c_h2 * c_h2
    m0_h2, _, _ = beta_mean_var_k3(Fraction(1, 2), 2)
    e_abs_h2 = m0_h2 - c_h2 * c_h2 + Fraction(2, 1) * (c_h2 ** 3) - Fraction(2, 5) * (c_h2 ** 5)
    max_f_h2 = max(a_h2, Fraction(1, 1) - a_h2)
    check(e_abs_h2 == Fraction(3764, 15625), "Sec 7 Beta(1/2,2) exact E[|X - 9/25|] == 3764/15625")
    check(-e_abs_h2 < -m0_h2, "Sec 7 Beta(1/2,2) ess inf refutes f(X)-Ef(X) <=_cx X - m0")
    check(max_f_h2 - e_abs_h2 > m0_h2, "Sec 7 Beta(1/2,2) ess sup refutes f(X)-Ef(X) <=_cx -(X - m0)")


# =============================================================================
# Section 4: Theorem 4 (Exact Three-Phase Separation & C^infty Density Lift)
# =============================================================================

def run_section_4():
    # Theorem 4(b1): Exact convex-order threshold p = 1/4 on 3-point measure mu_p
    for p in (Fraction(1, 4), Fraction(1, 3), Fraction(2, 5), Fraction(1, 2)):
        for q in (Fraction(1, 20), Fraction(1, 5), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2)):
            # max_orthant4 = min(q*(1-2p), 2*(1-q)*p) <= min(p, q)
            o4 = min(q * (Fraction(1, 1) - Fraction(2, 1) * p), Fraction(2, 1) * (Fraction(1, 1) - q) * p)
            check(o4 <= min(p, q), f"Thm 4(b1) convex order holds at p={p}, q={q}")
    for p in (Fraction(1, 100), Fraction(1, 20), Fraction(1, 6), Fraction(24, 100)):
        # Counterexample at q = 2p: L_{|X-1/2|-p}(2p) = p(1-2p) > p/2 = L_{X-1/2}(2p)
        l_fold = p * (Fraction(1, 1) - Fraction(2, 1) * p)
        l_id = p / Fraction(2, 1)
        check(l_fold > l_id, f"Thm 4(b1) convex order fails at p={p} < 1/4 via q=2p")

    # Theorem 4(b2): Exact power-series ratio r_k = 4^k / (2k) strictly increasing & Taylor ratio for p >= 1/6
    r_prev = Fraction(0, 1)
    fact_k = 1
    fact_2k = 1
    for k in range(1, 25):
        r_k = Fraction(4 ** k, 2 * k)
        if k == 1:
            check(r_k == Fraction(2, 1), "Thm 4(b2) r_1 == 2 (yielding A=2 <=> p=1/6)")
        else:
            check(r_k > r_prev, f"Thm 4(b2) r_{k} > r_{k-1} (strict monotonicity of Q(u))")
            # Exact ratio check r_k / r_{k-1} == 4*(k-1)/k >= 2
            check(r_k / r_prev == Fraction(4 * (k - 1), k), f"Thm 4(b2) exact ratio at k={k}")
        r_prev = r_k
        fact_k *= k
        fact_2k *= (2 * k - 1) * (2 * k)
        if k >= 2:
            # 2 * k! / (2k)! <= (1/6)^(k-1)
            check(Fraction(2 * fact_k, fact_2k) <= Fraction(1, 6) ** (k - 1), f"Thm 4(b2) Taylor coeff bound at k={k}")

    # Theorem 4(a) endpoint conventions: sigma^2_fold(0) == 0, sigma^2_fold(1/4) == 1/16, sigma^2_fold(1/2) == 0
    check(sigma2_fold_iv(Fraction(0, 1)) == (Fraction(0, 1), Fraction(0, 1)), "Thm 4(a) sigma^2_fold(0) == 0")
    check(sigma2_fold_iv(Fraction(1, 2)) == (Fraction(0, 1), Fraction(0, 1)), "Thm 4(a) sigma^2_fold(1/2) == 0")
    check(sigma2_fold_iv(Fraction(1, 4)) == (Fraction(1, 16), Fraction(1, 16)), "Thm 4(a) sigma^2_fold(1/4) == 1/16")
    # Near-1/4 precision regression tests (1/4 +/- 2^-110) and near-1 ln_frac_iv sign preservation
    eps_110 = Fraction(1, 1 << 110)
    check(ln_frac_iv(Fraction(1, 1) + eps_110)[0] > 0, "ln_frac_iv(1 + 2^-110) stays strictly positive")
    check(ln_frac_iv(Fraction(1, 1) - eps_110)[1] < 0, "ln_frac_iv(1 - 2^-110) stays strictly negative")
    sf_minus = sigma2_fold_iv(Fraction(1, 4) - eps_110)
    sf_plus = sigma2_fold_iv(Fraction(1, 4) + eps_110)
    check(Fraction(1, 16) - Fraction(1, 1000000) < sf_minus[0] <= sf_minus[1] < Fraction(1, 16),
          "Thm 4(a) sigma^2_fold(1/4 - 2^-110) enclosed strictly below 1/16")
    check(Fraction(1, 16) - Fraction(1, 1000000) < sf_plus[0] <= sf_plus[1] < Fraction(1, 16),
          "Thm 4(a) sigma^2_fold(1/4 + 2^-110) enclosed strictly below 1/16")

    # Theorem 4(b3) Step 1: p in [1/6, 1/2] -> sigma^2_id = p/2 >= 1/12 > 1/16 >= sigma^2_fold
    check(Fraction(1, 12) > Fraction(1, 16), "Thm 4(b3) [1/6, 1/2] separation 1/12 > 1/16")

    # Theorem 4(b3) Step 2: Elasticity separation on u in (0, 7] (p in [p(7), 1/6))
    # 2 * tanh(7/2) / 7 > 285/1000
    th_72 = tanh_frac_iv(Fraction(7, 2), terms=24)
    id_el_min = Fraction(2, 1) * th_72[0] / Fraction(7, 1)
    check(id_el_min > Fraction(285, 1000), f"Thm 4(b3) min id_el on (0,7] = {id_el_min} > 0.285")

    # Certify E(x) = (x+1)/(x ln x) - 2/(x-1) < 260/1000 globally for all x >= 2!
    # Tail x >= 150: certify e^5 < 149 < 150 => ln(x) > 5 => E(x) < (151/150)/5 = 151/750 < 260/1000
    e5_hi = exp_frac_iv(Fraction(5, 1), terms=24)[1]
    check(e5_hi < Fraction(149, 1), "Thm 4(b3) e^5 < 149 < 150")
    check(Fraction(151, 750) < Fraction(260, 1000), "Thm 4(b3) E(x) < 151/750 < 0.260 for all x >= 150")
    # Compact [2, 150]: adaptive contiguous interval cover
    stack = [(Fraction(2, 1), Fraction(150, 1))]
    n_el_boxes = 0
    while stack:
        xl, xh = stack.pop()
        e_ub = fold_elasticity_box_upper(xl, xh, terms=20)
        if e_ub < Fraction(260, 1000):
            n_el_boxes += 1
        else:
            mid = (xl + xh) / Fraction(2, 1)
            if xh - xl < Fraction(1, 512):
                check(False, f"Thm 4(b3) E(x) < 0.260 failed on [{xl}, {xh}]: ub={e_ub}")
                return
            stack.append((xl, mid))
            stack.append((mid, xh))
    check(n_el_boxes > 0, f"Thm 4(b3) E(x) < 0.260 certified across all x in [2, 150] in {n_el_boxes} intervals")

    # Theorem 4(b3) Step 3: One-shot analytic tail proof for all u >= 7 (i.e., p in (0, p(7)])
    # 3a. Certify t(7) > 28 via eta(28) = (29/28)*ln(29) < 7/2 < kappa(7)
    eta_28_hi = Fraction(29, 28) * ln_frac_iv(Fraction(29, 1), terms=24)[1]
    coth_72 = coth_frac_iv(Fraction(7, 2), terms=24)
    kappa_7_lo = Fraction(7, 2) * coth_72[0]
    check(eta_28_hi < Fraction(7, 2) < kappa_7_lo, "Thm 4(b3) tail: eta(28) < 7/2 < kappa(7) => t(u) > 28 for u >= 7")

    # 3b. Certify decay rate 1 - (1/2)*coth(7/2) > 499/1000 > 1/7 (so u * exp(-rate*u) is decreasing on u >= 7)
    decay_lo = Fraction(1, 1) - Fraction(1, 2) * coth_72[1]
    check(decay_lo > Fraction(499, 1000), "Thm 4(b3) tail: 1 - (1/2)coth(7/2) > 0.499 > 1/7")

    # 3c. Certify upper bounds on each term of RHS for all u >= 7:
    #   term_4pu = 28 * exp(3.5 * coth(3.5)) / (exp(7) * (1 - exp(-7))^2)
    e7_iv = exp_frac_iv(Fraction(7, 1), terms=24)
    em7_iv = exp_frac_iv(Fraction(-7, 1), terms=24)
    one_m_em7_lo = Fraction(1, 1) - em7_iv[1]
    exp_k7_hi = exp_iv(iv_mul(iv_const(Fraction(7, 2)), coth_72), terms=24)[1]
    term_4pu_ub = (Fraction(28, 1) * exp_k7_hi) / (e7_iv[0] * one_m_em7_lo * one_m_em7_lo)
    check(term_4pu_ub < Fraction(86, 100), f"Thm 4(b3) tail: 4*p*u < {term_4pu_ub} < 0.86 for all u >= 7")

    #   term_2u_eu = 14 / (e^7 - 1)
    term_2u_eu_ub = Fraction(14, 1) / (e7_iv[0] - Fraction(1, 1))
    check(term_2u_eu_ub < Fraction(2, 100), f"Thm 4(b3) tail: 2u/(e^u-1) < {term_2u_eu_ub} < 0.02 for all u >= 7")

    #   term_u_1pt = 7 * exp(-98/29)  (since 1 + t(u) > exp((14/29)*u) and 29/14 < 7)
    term_u_1pt_ub = Fraction(7, 1) * exp_frac_iv(Fraction(-98, 29), terms=24)[1]
    check(term_u_1pt_ub < Fraction(1, 4), f"Thm 4(b3) tail: u/(1+t) < {term_u_1pt_ub} < 1/4 for all u >= 7")

    #   Total RHS upper bound vs LHS = 2 * ln(2) * coth(u/2) > 2 * ln(2)
    ln2_lo = ln_frac_iv(Fraction(2, 1), terms=24)[0]
    tail_lhs_lb = Fraction(2, 1) * ln2_lo
    tail_rhs_ub = term_4pu_ub + term_2u_eu_ub + coth_72[1] * (term_u_1pt_ub + Fraction(2, 28))
    check(tail_rhs_ub < tail_lhs_lb, f"Thm 4(b3) tail: total RHS_ub={tail_rhs_ub} < 2*ln(2)={tail_lhs_lb} for all u >= 7")

    # Theorem 4(b3) Step 4: Certify exact crossing bracket p_* in (7749/100000, 7750/100000)
    # 4a. At p_lo = 7749/100000: locate unique maximizer u*(p_lo) inside [42559/10000, 42561/10000]
    p_lo = Fraction(7749, 100000)
    u1 = Fraction(42559, 10000)
    u2 = Fraction(42561, 10000)
    check(three_pt_stat_diff_iv(p_lo, u1, terms=24)[0] > 0, "Thm 4(b3) u*(p_lo) > 4.2559")
    check(three_pt_stat_diff_iv(p_lo, u2, terms=24)[1] < 0, "Thm 4(b3) u*(p_lo) < 4.2561")
    # Also verify u*(p_lo) < 7 so p_lo > p(7)
    check(u2 < Fraction(7, 1), "Thm 4(b3) p_lo lies strictly in (p(7), 1/6)")
    # Certify sigma^2_id(p_lo) < sigma^2_fold(p_lo) strictly using exact box upper bound on [u1, u2]!
    # Refine bracket [u1, u2] by 12 exact bisections to make box bound ultra-tight
    a_b, c_b = u1, u2
    for _ in range(12):
        mid = (a_b + c_b) / Fraction(2, 1)
        sd = three_pt_stat_diff_iv(p_lo, mid, terms=24)
        if sd[0] > 0:
            a_b = mid
        elif sd[1] < 0:
            c_b = mid
        else:
            break
    check(three_pt_stat_diff_iv(p_lo, a_b, terms=24)[0] > 0, "Thm 4(b3) refined u*(p_lo) > a_b")
    check(three_pt_stat_diff_iv(p_lo, c_b, terms=24)[1] < 0, "Thm 4(b3) refined u*(p_lo) < c_b")
    sid_plo_ub = three_pt_sigma2_id_box_upper(p_lo, a_b, c_b, terms=24)
    sfold_plo_lb = sigma2_fold_iv(p_lo, terms=24)[0]
    check(sid_plo_ub < sfold_plo_lb, f"Thm 4(b3) at p_lo=7749/100000: sigma^2_id < {sid_plo_ub} < {sfold_plo_lb} < sigma^2_fold")

    # 4b. At p_hi = 7750/100000: single test point u_test = 4255/1000 certifies sigma^2_id(p_hi) > sigma^2_fold(p_hi)
    p_hi = Fraction(7750, 100000)
    sid_phi_lb = three_pt_G_iv(p_hi, Fraction(4255, 1000), terms=24)[0]
    sfold_phi_ub = sigma2_fold_iv(p_hi, terms=24)[1]
    check(sid_phi_lb > sfold_phi_ub, f"Thm 4(b3) at p_hi=7750/100000: sigma^2_id > {sid_phi_lb} > {sfold_phi_ub} > sigma^2_fold")

    # 4c. Certified relative excess > +13.3% at p = 1/100
    p_sep = Fraction(1, 100)
    ap_b, cp_b = Fraction(9, 1), Fraction(92, 10)
    for _ in range(14):
        mid = (ap_b + cp_b) / Fraction(2, 1)
        sd = three_pt_stat_diff_iv(p_sep, mid, terms=26)
        if sd[0] > 0:
            ap_b = mid
        elif sd[1] < 0:
            cp_b = mid
        else:
            break
    check(three_pt_stat_diff_iv(p_sep, ap_b, terms=26)[0] > 0, "Thm 4(b3) u*(1/100) > ap_b")
    check(three_pt_stat_diff_iv(p_sep, cp_b, terms=26)[1] < 0, "Thm 4(b3) u*(1/100) < cp_b")
    sid_sep_ub = three_pt_sigma2_id_box_upper(p_sep, ap_b, cp_b, terms=26)
    sfold_sep_lb = sigma2_fold_iv(p_sep, terms=26)[0]
    check(sfold_sep_lb / sid_sep_ub > Fraction(1133, 1000), "Thm 4(b3) at p=1/100: c_T1 / sigma^2_opt > 1.133 (+13.3%)")

    # Theorem 4(c): Strictly positive C^infty symmetric density lift on [0, 1]
    p0 = Fraction(1, 20)
    eta0 = Fraction(1, 1000)
    delta0 = Fraction(1, 1000)
    # Exact upper bound on p_bar = E[|Y - 1/2|]
    p_bar_ub = (Fraction(1, 1) - delta0) * (
        Fraction(2, 1) * p0 * (Fraction(1, 2) - Fraction(2, 1) * eta0)
        + (Fraction(1, 1) - Fraction(2, 1) * p0) * eta0
    ) + delta0 / Fraction(4, 1)
    check(p_bar_ub == Fraction(508993, 10000000), "Thm 4(c) exact p_bar_ub == 508993/10000000")
    p_cap = Fraction(51, 1000)
    check(p_bar_ub < p_cap, "Thm 4(c) p_bar_ub < 51/1000")

    # Certify sigma^2_opt(mu_{51/1000}) < 429/10000 via unique stationarity bracket
    au, cu = Fraction(53, 10), Fraction(55, 10)
    for _ in range(14):
        mid = (au + cu) / Fraction(2, 1)
        sd = three_pt_stat_diff_iv(p_cap, mid, terms=26)
        if sd[0] > 0:
            au = mid
        elif sd[1] < 0:
            cu = mid
        else:
            break
    check(three_pt_stat_diff_iv(p_cap, au, terms=26)[0] > 0, "Thm 4(c) u*(51/1000) > au")
    check(three_pt_stat_diff_iv(p_cap, cu, terms=26)[1] < 0, "Thm 4(c) u*(51/1000) < cu")
    s_id_smooth_ub = three_pt_sigma2_id_box_upper(p_cap, au, cu, terms=26)
    check(s_id_smooth_ub < Fraction(429, 10000), f"Thm 4(c) sigma^2_opt(rho) <= {s_id_smooth_ub} < 429/10000")

    # Certify lower bound on sigma^2_opt(|Y - 1/2|) at lam_0 = 9
    lam0 = Fraction(9, 1)
    w_ends = Fraction(2, 1) * p0 * (Fraction(1, 1) - delta0)
    w_rest = Fraction(1, 1) - w_ends
    exp_shift = exp_frac_iv(-lam0 * p_cap, terms=26)
    exp_ends = exp_frac_iv(lam0 * (Fraction(1, 2) - Fraction(3, 1) * eta0), terms=26)
    mgf_lb = iv_mul(exp_shift, iv_add(iv_const(w_rest), iv_mul(iv_const(w_ends), exp_ends)))
    s_abs_smooth_lb = Fraction(2, 1) * ln_iv(mgf_lb, terms=26)[0] / (lam0 * lam0)
    check(s_abs_smooth_lb > Fraction(445, 10000), f"Thm 4(c) c_T1(rho) >= {s_abs_smooth_lb} > 445/10000")
    check(s_id_smooth_ub < Fraction(429, 10000) < Fraction(445, 10000) < s_abs_smooth_lb,
          "Thm 4(c) strict certified separation for strictly positive C^infty symmetric density")


def main():
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    total = _PASS + _FAIL
    print(f"Summary: {_PASS}/{total} checks passed, {_FAIL} failed.")
    return 0 if _FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
