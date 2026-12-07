#!/usr/bin/env python3
"""
Exact pure-stdlib verifier for:
  Polyanskiy & Wu (IEEE TIT 2016, DOI 10.1109/TIT.2015.2482978, arXiv:1405.3629v3)
  Theorem 9 & Remark 6(2) — Exact KL Contraction Phase Transitions, Quantitative
  Semigroup Bounds, Sharpening of Theorem 9(1) Eq. (74)/(77), and Universal (p, beta)
  Trichotomy for Exponential-Power Additive-Noise Channels.

Properties:
  - Pure Python 3 stdlib only (fractions, math.isqrt, sys).
  - Zero float/complex literals or operations; zero assert statements (safe under -I -O).
  - Immutable Interval and fail-closed scalar/interval/domain validation before every fast path and division.
  - Separating rational interval enclosures for finite-grid, identity, and witness checks.
"""

from fractions import Fraction
from math import isqrt
import sys


# =============================================================================
# Core Exact Rational & Fail-Closed Interval Arithmetic Engine
# =============================================================================

_CHECKS_PASSED = 0
_CHECKS_FAILED = 0


def check(cond, label):
    global _CHECKS_PASSED, _CHECKS_FAILED
    if not isinstance(cond, bool):
        raise TypeError(f"check() requires bool condition, got {type(cond).__name__}: {label}")
    if cond:
        _CHECKS_PASSED += 1
    else:
        _CHECKS_FAILED += 1
        print(f"FAIL: {label}", file=sys.stderr)
        raise RuntimeError(f"Verification failed: {label}")


def expect_error(fn, exc_types, label):
    caught = None
    try:
        fn()
    except exc_types as exc:
        caught = exc
    check(isinstance(caught, exc_types), label)


def to_frac(x):
    if isinstance(x, bool):
        raise TypeError("bool is not a valid exact rational scalar")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x, 1)
    raise TypeError(f"Unsupported scalar type {type(x).__name__}; expected int or Fraction")


def require_pos_int(n, name="n"):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(n).__name__}")
    if n <= 0:
        raise ValueError(f"{name} must be positive, got {n}")
    return n


class Interval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        try:
            object.__getattribute__(self, "lo")
            already_init = True
        except AttributeError:
            already_init = False
        if already_init:
            raise TypeError("Interval is immutable and cannot be re-initialized")
        lo_f = to_frac(lo)
        hi_f = lo_f if hi is None else to_frac(hi)
        if lo_f > hi_f:
            raise ValueError(f"Reversed interval: lo={lo_f} > hi={hi_f}")
        object.__setattr__(self, "lo", lo_f)
        object.__setattr__(self, "hi", hi_f)

    def __setattr__(self, name, value):
        raise AttributeError("Interval is immutable")

    def __delattr__(self, name):
        raise AttributeError("Interval is immutable")

    def __repr__(self):
        return f"Interval({self.lo}, {self.hi})"


def require_iv(x, name="x"):
    if type(x) is not Interval:
        raise TypeError(f"{name} must be exact Interval, got {type(x).__name__}")
    try:
        lo = Interval.lo.__get__(x, Interval)
        hi = Interval.hi.__get__(x, Interval)
    except AttributeError as exc:
        raise ValueError(f"{name} is missing interval endpoints") from exc
    if type(lo) is not Fraction or type(hi) is not Fraction:
        raise TypeError(
            f"{name} endpoints must be exact Fraction, got ({type(lo).__name__}, {type(hi).__name__})"
        )
    if lo > hi:
        raise ValueError(f"{name} has reversed endpoints: lo={lo} > hi={hi}")
    return x


def iv_from_scalar(x):
    f = to_frac(x)
    return Interval(f, f)


def iv_add(a, b):
    a = require_iv(a, "a")
    b = require_iv(b, "b")
    return Interval(a.lo + b.lo, a.hi + b.hi)


def iv_sub(a, b):
    a = require_iv(a, "a")
    b = require_iv(b, "b")
    return Interval(a.lo - b.hi, a.hi - b.lo)


def iv_neg(a):
    a = require_iv(a, "a")
    return Interval(-a.hi, -a.lo)


def iv_mul(a, b):
    a = require_iv(a, "a")
    b = require_iv(b, "b")
    prods = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    return Interval(min(prods), max(prods))


def iv_inv(a):
    a = require_iv(a, "a")
    if a.lo <= 0 <= a.hi:
        raise ZeroDivisionError(f"Interval contains zero: {a}")
    return Interval(Fraction(1, 1) / a.hi, Fraction(1, 1) / a.lo)


def iv_div(a, b):
    a = require_iv(a, "a")
    b = require_iv(b, "b")
    return iv_mul(a, iv_inv(b))


def iv_pow_int(a, n):
    a = require_iv(a, "a")
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"Integer exponent required, got {type(n).__name__}")
    if n == 0:
        return Interval(1, 1)
    if n < 0:
        return iv_pow_int(iv_inv(a), -n)
    # Exact monotone / even-power interval bound
    if n % 2 == 1:
        return Interval(a.lo ** n, a.hi ** n)
    if a.lo >= 0:
        return Interval(a.lo ** n, a.hi ** n)
    if a.hi <= 0:
        return Interval(a.hi ** n, a.lo ** n)
    m = max(-a.lo, a.hi)
    return Interval(0, m ** n)


def frac_sqrt_bounds(q, scale_bits=120):
    """Exact rational lower/upper bounds for sqrt(q) using integer isqrt."""
    q = to_frac(q)
    scale_bits = require_pos_int(scale_bits, "scale_bits")
    if q < 0:
        raise ValueError(f"sqrt argument must be nonnegative, got {q}")
    if q == 0:
        return Interval(0, 0)
    # Compute integer floor/ceil of sqrt(num * den * 2^(2*scale_bits)) / (den * 2^scale_bits)
    shift = 1 << scale_bits
    rad = q.numerator * q.denominator * (shift * shift)
    root = isqrt(rad)
    denom = q.denominator * shift
    lo = Fraction(root, denom)
    hi = lo if root * root == rad else Fraction(root + 1, denom)
    return Interval(lo, hi)


def iv_sqrt(a, scale_bits=120):
    a = require_iv(a, "a")
    scale_bits = require_pos_int(scale_bits, "scale_bits")
    if a.lo < 0:
        raise ValueError(f"iv_sqrt requires nonnegative interval, got {a}")
    b_lo = frac_sqrt_bounds(a.lo, scale_bits)
    b_hi = frac_sqrt_bounds(a.hi, scale_bits)
    return Interval(b_lo.lo, b_hi.hi)


def _atan_inv_int_bounds(m, n_terms):
    """Certified alternating-series bounds for arctan(1/m), integer m >= 2."""
    m = require_pos_int(m, "m")
    n_terms = require_pos_int(n_terms, "n_terms")
    if m < 2:
        raise ValueError(f"m must be >= 2, got {m}")
    # Alternating decreasing series: sum_{k=0}^{2K} is upper, sum_{k=0}^{2K+1} is lower.
    s = Fraction(0, 1)
    p = Fraction(1, m)
    inv_m2 = Fraction(1, m * m)
    last_even = Fraction(0, 1)
    last_odd = Fraction(0, 1)
    count = 2 * n_terms
    for k in range(count):
        term = p / Fraction(2 * k + 1, 1)
        if k % 2 == 0:
            s += term
            last_even = s
        else:
            s -= term
            last_odd = s
        p *= inv_m2
    return Interval(last_odd, last_even)


def iv_pi(n_terms=20):
    """Certified Machin formula: pi = 16*arctan(1/5) - 4*arctan(1/239)."""
    n_terms = require_pos_int(n_terms, "n_terms")
    a5 = _atan_inv_int_bounds(5, n_terms)
    a239 = _atan_inv_int_bounds(239, n_terms)
    return iv_outward(iv_sub(iv_mul(Interval(16, 16), a5), iv_mul(Interval(4, 4), a239)), 120)


def frac_floor_sig(q, sig_bits=100):
    """Exact certified floor of q with at least sig_bits significant bits (never underflows positive q to 0)."""
    q = to_frac(q)
    sig_bits = require_pos_int(sig_bits, "sig_bits")
    if q == 0:
        return Fraction(0, 1)
    if q < 0:
        return -frac_ceil_sig(-q, sig_bits)
    # q = n/d > 0: exponent e ~ floor(log2(q))
    n = q.numerator
    d = q.denominator
    e = n.bit_length() - d.bit_length()
    s = sig_bits - e
    if s >= 0:
        scale = 1 << s
        return Fraction((n * scale) // d, scale)
    shift = 1 << (-s)
    return Fraction(((n // d) // shift) * shift, 1)


def frac_ceil_sig(q, sig_bits=100):
    """Exact certified ceiling of q with at least sig_bits significant bits."""
    q = to_frac(q)
    sig_bits = require_pos_int(sig_bits, "sig_bits")
    if q == 0:
        return Fraction(0, 1)
    if q < 0:
        return -frac_floor_sig(-q, sig_bits)
    n = q.numerator
    d = q.denominator
    e = n.bit_length() - d.bit_length()
    s = sig_bits - e
    if s >= 0:
        scale = 1 << s
        num = (n * scale + d - 1) // d
        return Fraction(num, scale)
    shift = 1 << (-s)
    whole_ceil = (n + d - 1) // d
    num = ((whole_ceil + shift - 1) // shift) * shift
    return Fraction(num, 1)


def iv_outward(a, bits=100):
    """Outward-rounded certified enclosure with relative precision bits: lo' <= a.lo <= a.hi <= hi'."""
    a = require_iv(a, "a")
    bits = require_pos_int(bits, "bits")
    return Interval(frac_floor_sig(a.lo, bits), frac_ceil_sig(a.hi, bits))


def _exp_small_bounds(x, n_terms):
    """Certified Taylor bounds for exp(x) when |x| <= 1/2."""
    x = to_frac(x)
    n_terms = require_pos_int(n_terms, "n_terms")
    if x < Fraction(-1, 2) or x > Fraction(1, 2):
        raise ValueError(f"_exp_small_bounds requires |x| <= 1/2, got {x}")
    # Partial sum S_N = sum_{k=0}^N x^k / k!.
    # Remainder |R_N| <= |x|^{N+1} / (N+1)! * 1 / (1 - |x|/(N+2)) <= 2 * |x|^{N+1} / (N+1)!.
    s = Fraction(1, 1)
    term = Fraction(1, 1)
    for k in range(1, n_terms + 1):
        term = term * x / Fraction(k, 1)
        s += term
    next_abs = abs(term * x) / Fraction(n_terms + 1, 1)
    rem = next_abs * Fraction(2, 1)
    lo = s - rem
    hi = s + rem
    if lo < 0:
        lo = Fraction(0, 1)
    return Interval(lo, hi)


def frac_exp_bounds(x, n_terms=28):
    """Certified exact rational interval for exp(x) for any rational x via squaring."""
    x = to_frac(x)
    n_terms = require_pos_int(n_terms, "n_terms")
    if x == 0:
        return Interval(1, 1)
    # Reduce |x| / 2^k <= 1/2
    k = 0
    scaled = x
    half = Fraction(1, 2)
    while abs(scaled) > half:
        scaled = scaled * half
        k += 1
    iv = _exp_small_bounds(scaled, n_terms)
    iv = iv_outward(iv, 120)
    for _ in range(k):
        iv = iv_outward(iv_mul(iv, iv), 120)
    return iv


def iv_exp(a, n_terms=28):
    a = require_iv(a, "a")
    n_terms = require_pos_int(n_terms, "n_terms")
    b_lo = frac_exp_bounds(a.lo, n_terms)
    b_hi = frac_exp_bounds(a.hi, n_terms)
    return Interval(b_lo.lo, b_hi.hi)


def _log_near_one_bounds(u, n_terms):
    """Certified log(u) for u in [1/2, 2] via log(u) = 2*atanh((u-1)/(u+1))."""
    u = to_frac(u)
    n_terms = require_pos_int(n_terms, "n_terms")
    if u < Fraction(1, 2) or u > Fraction(2, 1):
        raise ValueError(f"_log_near_one_bounds requires u in [1/2, 2], got {u}")
    z = (u - Fraction(1, 1)) / (u + Fraction(1, 1))  # |z| <= 1/3
    z2 = z * z
    s = Fraction(0, 1)
    zp = z
    for k in range(n_terms):
        s += zp / Fraction(2 * k + 1, 1)
        zp *= z2
    # Tail magnitude <= |z|^{2*n_terms+1} / (2*n_terms+1) * 1/(1 - z^2) <= (9/8)*|zp|/(2*n_terms+1)
    rem = abs(zp) * Fraction(9, 8) / Fraction(2 * n_terms + 1, 1)
    lo = Fraction(2, 1) * (s - rem)
    hi = Fraction(2, 1) * (s + rem)
    return iv_outward(Interval(lo, hi), 120)


def frac_log_bounds(x, n_terms=30):
    """Certified exact rational interval for ln(x) for any rational x > 0 (O(1) bit-length reduction)."""
    x = to_frac(x)
    n_terms = require_pos_int(n_terms, "n_terms")
    if x <= 0:
        raise ValueError(f"log argument must be positive, got {x}")
    # Scale x = 2^m * u with u in [1, 2) in O(1) using bit lengths!
    m = x.numerator.bit_length() - x.denominator.bit_length()
    if m >= 0:
        u = Fraction(x.numerator, x.denominator << m)
    else:
        u = Fraction(x.numerator << (-m), x.denominator)
    two = Fraction(2, 1)
    one = Fraction(1, 1)
    while u >= two:
        u = Fraction(u.numerator, u.denominator << 1)
        m += 1
    while u < one:
        u = Fraction(u.numerator << 1, u.denominator)
        m -= 1
    # Outward-round u into [u_lo, u_hi] subset [1/2, 2] to keep denominators compact even for 10^{15000}!
    u_lo = frac_floor_sig(u, 110)
    u_hi = frac_ceil_sig(u, 110)
    if u_lo < Fraction(1, 2):
        u_lo = Fraction(1, 2)
    if u_hi > two:
        u_hi = two
    log_u_lo = _log_near_one_bounds(u_lo, n_terms).lo
    log_u_hi = _log_near_one_bounds(u_hi, n_terms).hi
    log_u = Interval(log_u_lo, log_u_hi)
    if m == 0:
        return log_u
    log_2 = _log_near_one_bounds(two, n_terms)
    return iv_outward(iv_add(log_u, iv_mul(Interval(m, m), log_2)), 110)


def iv_log(a, n_terms=30):
    a = require_iv(a, "a")
    n_terms = require_pos_int(n_terms, "n_terms")
    if a.lo <= 0:
        raise ValueError(f"iv_log requires strictly positive interval, got {a}")
    b_lo = frac_log_bounds(a.lo, n_terms)
    b_hi = frac_log_bounds(a.hi, n_terms)
    return Interval(b_lo.lo, b_hi.hi)


def iv_pow_rat(a, p, n_terms=30):
    """Certified exact rational interval for a^p with a.lo > 0 and rational p."""
    a = require_iv(a, "a")
    p = to_frac(p)
    n_terms = require_pos_int(n_terms, "n_terms")
    if a.lo <= 0:
        raise ValueError(f"iv_pow_rat requires strictly positive base interval, got {a}")
    if p.denominator == 1:
        return iv_pow_int(a, p.numerator)
    return iv_exp(iv_mul(Interval(p, p), iv_log(a, n_terms)), n_terms)


def frac_Q_bounds(x, n_terms=24):
    """
    Certified exact rational interval for the standard Gaussian tail
      Q(x) = (1/sqrt(2*pi)) * int_x^infty exp(-u^2/2) du,   for x >= 0.
    Uses:
      - Exact alternating Maclaurin series of int_0^x exp(-u^2/2) du for 0 <= x <= 4.
      - Exact Gordon lower bound (x/(x^2+1))*phi(x) and Mill upper bound (1/x)*phi(x)
        refined by alternating asymptotic expansion for x > 4.
    """
    x = to_frac(x)
    n_terms = require_pos_int(n_terms, "n_terms")
    if x < 0:
        raise ValueError(f"frac_Q_bounds requires x >= 0, got {x}")
    if x == 0:
        return Interval(Fraction(1, 2), Fraction(1, 2))
    pi_iv = iv_pi(max(16, n_terms))
    sqrt_2pi = iv_sqrt(iv_mul(Interval(2, 2), pi_iv))
    if x <= Fraction(4, 1):
        # int_0^x exp(-u^2/2) du = sum_{k=0}^infty (-1)^k x^{2k+1} / (2^k * k! * (2k+1))
        # Terms decrease in magnitude once 2*(k+1) >= x^2 (for x <= 4, k >= 8).
        min_k = 10
        total_pairs = max(n_terms, min_k)
        s = Fraction(0, 1)
        x2 = x * x
        num = x  # x^{2k+1} / (2^k * k!)
        even_sum = Fraction(0, 1)
        odd_sum = Fraction(0, 1)
        for k in range(2 * total_pairs):
            term = num / Fraction(2 * k + 1, 1)
            if k % 2 == 0:
                s += term
                even_sum = s
            else:
                s -= term
                odd_sum = s
            num = num * x2 / Fraction(2 * (k + 1), 1)
        # For alternating decreasing tail, odd_sum <= int_0^x <= even_sum
        int_iv = Interval(odd_sum, even_sum)
        q_iv = iv_sub(Interval(Fraction(1, 2), Fraction(1, 2)), iv_div(int_iv, sqrt_2pi))
        lo = q_iv.lo if q_iv.lo > 0 else Fraction(0, 1)
        hi = q_iv.hi if q_iv.hi < Fraction(1, 2) else Fraction(1, 2)
        return iv_outward(Interval(lo, hi), 100)
    # Note: for Section 1 Eq. (74) when t is small and alpha=1/4, arg_iv can be huge (e.g., 10^4),
    # so avoid computing exp(-10^8/2) directly by using universal bound Q(x) <= (1/2)*exp(-x^2/2) <= (1/2)*10^{-dec}
    # whenever x > 25!
    if x > Fraction(25, 1):
        # Upper bound: Q(x) < (1/2)*exp(-x^2/2). Lower bound: Q(x) > 0 strictly.
        # Since ln(10) < 23025851/10^7, exp(-x^2/2) < 10^{-floor((x^2/2)/(23025851/10^7))}.
        # Cap decimal exponent at 200 to keep denominators compact while still ultra-sharp (< 10^{-200})!
        ln10_upper = Fraction(23025851, 10**7)
        dec_exp = min(200, int((x * x * Fraction(1, 2)) / ln10_upper))
        q_hi = Fraction(1, 2 * (10 ** dec_exp))
        # Certified strictly positive lower bound via Gordon: x/(x^2+1) * exp(-x^2/2) / sqrt(2*pi) > 0
        # For x <= 40 compute explicit positive lower bound; for x > 40 cap positive lower bound conservatively via exp(-x^2/2) > 10^{-ceil(...)}
        if x <= Fraction(40, 1):
            exp_neg = frac_exp_bounds(-x * x * Fraction(1, 2), 20)
            phi_lo = iv_div(exp_neg, sqrt_2pi).lo
            q_lo = phi_lo * (x / (x * x + Fraction(1, 1)))
        else:
            # 10^{-ceil((x^2/2)/2.302585)} < exp(-x^2/2); only need a tiny positive fraction if x is reasonable
            ln10_lower = Fraction(2302585, 10**6)
            dec_lo = int((x * x * Fraction(1, 2)) / ln10_lower) + 2
            if dec_lo <= 400:
                q_lo = Fraction(1, 10 ** dec_lo) * (x / (x * x + Fraction(1, 1))) / Fraction(3, 1)
            else:
                # For astronomically large x > 40, still strictly positive via Gordon > 0; return [0, q_hi]
                # only if caller checks q_hi, or raise if positive lo needed. Here keep lo = 0 safely only when x > 40.
                q_lo = Fraction(0, 1)
        return Interval(q_lo, q_hi)
    # 4 < x <= 25: phi(x) = exp(-x^2/2) / sqrt(2*pi)
    half_x2 = x * x * Fraction(1, 2)
    exp_neg = frac_exp_bounds(-half_x2, max(28, n_terms))
    phi_iv = iv_div(exp_neg, sqrt_2pi)
    # Exact alternating asymptotic expansion:
    # Q(x) / phi(x) = sum_{m=0}^{M} (-1)^m (2m-1)!! / x^{2m+1} + R_M,
    # where every odd partial sum is a strict LOWER bound and every even partial sum is a strict UPPER bound!
    # Stop when next term starts growing (2*m + 1 > x^2) or m reaches 12.
    inv_x2 = Fraction(1, 1) / (x * x)
    term = Fraction(1, 1) / x
    s = term
    best_lo = x / (x * x + Fraction(1, 1))  # Gordon universal lower bound
    best_hi = s  # Mill universal upper bound (m=0 even)
    max_m = min(12, int(x * x // Fraction(2, 1)))
    for m in range(1, max_m + 1):
        term = term * Fraction(2 * m - 1, 1) * inv_x2
        if m % 2 == 1:
            s -= term
            if s > best_lo:
                best_lo = s
        else:
            s += term
            if s < best_hi:
                best_hi = s
    q_lo = phi_iv.lo * best_lo
    q_hi = min(phi_iv.hi * best_hi, exp_neg.hi * Fraction(1, 2))
    return iv_outward(Interval(q_lo, q_hi), 100)


def iv_Q(a, n_terms=24):
    """Q is strictly decreasing on [0, infty): Q([lo, hi]) = [Q(hi).lo, Q(lo).hi]."""
    a = require_iv(a, "a")
    n_terms = require_pos_int(n_terms, "n_terms")
    if a.lo < 0:
        raise ValueError(f"iv_Q requires nonnegative interval, got {a}")
    q_at_hi = frac_Q_bounds(a.hi, n_terms)
    q_at_lo = frac_Q_bounds(a.lo, n_terms)
    return Interval(q_at_hi.lo, q_at_lo.hi)


def iv_bern_kl(p_iv, q_iv, n_terms=30):
    """Exact certified interval for binary KL d(p || q) = p ln(p/q) + (1-p) ln((1-p)/(1-q))."""
    p_iv = require_iv(p_iv, "p_iv")
    q_iv = require_iv(q_iv, "q_iv")
    n_terms = require_pos_int(n_terms, "n_terms")
    if p_iv.lo <= 0 or p_iv.hi >= 1:
        raise ValueError(f"p_iv must lie strictly in (0, 1), got {p_iv}")
    if q_iv.lo <= 0 or q_iv.hi >= 1:
        raise ValueError(f"q_iv must lie strictly in (0, 1), got {q_iv}")
    one = Interval(1, 1)
    # Term 1: p * (log(p) - log(q)) — outward-round p, q, 1-p, 1-q to keep denominators compact
    # Note: for tiny q = 10^{-15000}, (1 - p)/(1 - q) has 15000-digit denominator; outward-rounding
    # the ratio (1-p)/(1-q) before iv_log keeps everything O(1) while preserving 100% rigorous enclosures!
    one_m_p = iv_outward(iv_sub(one, p_iv), 110)
    one_m_q = iv_outward(iv_sub(one, q_iv), 110)
    ratio1 = iv_outward(iv_div(p_iv, q_iv), 110)
    ratio2 = iv_outward(iv_div(one_m_p, one_m_q), 110)
    t1 = iv_mul(iv_outward(p_iv, 110), iv_log(ratio1, n_terms))
    t2 = iv_mul(one_m_p, iv_log(ratio2, n_terms))
    res = iv_add(t1, t2)
    lo = res.lo if res.lo >= 0 else Fraction(0, 1)
    return Interval(lo, res.hi)


def check_moment_pair(p_weights, q_weights, pts, p_exp, a_budget):
    """Validate two discrete distributions on R and check sum of p-th moments <= 2a."""
    if len(p_weights) == 0 or len(p_weights) != len(q_weights) or len(p_weights) != len(pts):
        raise ValueError("Mismatched or empty distribution support")
    p_exp = to_frac(p_exp)
    a_budget = to_frac(a_budget)
    if p_exp <= 0 or a_budget <= 0:
        raise ValueError("p_exp and a_budget must be strictly positive")
    pw = [to_frac(w) for w in p_weights]
    qw = [to_frac(w) for w in q_weights]
    xs = [to_frac(x) for x in pts]
    if any(w < 0 for w in pw) or any(w < 0 for w in qw):
        raise ValueError("Negative probability weight")
    if sum(pw) != Fraction(1, 1) or sum(qw) != Fraction(1, 1):
        raise ValueError("Probability weights must sum to 1")
    if p_exp.denominator != 1:
        raise ValueError("Exact rational moment check expects integer p_exp")
    pe = p_exp.numerator
    m_p = sum(w * (abs(x) ** pe) for w, x in zip(pw, xs, strict=True))
    m_q = sum(w * (abs(x) ** pe) for w, x in zip(qw, xs, strict=True))
    return m_p + m_q <= Fraction(2, 1) * a_budget, m_p, m_q


# =============================================================================
# Section 0: Fail-Closed Helper Validation & Negative Controls
# =============================================================================

def verify_section_0():
    print("Section 0: Fail-closed helper validation & negative controls...")
    # Scalar & int validation rejects floats, bools, strings, None, non-positive ints
    expect_error(lambda: to_frac(True), TypeError, "to_frac rejects True")
    expect_error(lambda: to_frac(False), TypeError, "to_frac rejects False")
    expect_error(lambda: to_frac("1/2"), TypeError, "to_frac rejects str")
    expect_error(lambda: to_frac(None), TypeError, "to_frac rejects None")
    # Build a float at runtime via int.__truediv__? No, avoid float completely; test complex/list/dict/bytes
    expect_error(lambda: to_frac([1]), TypeError, "to_frac rejects list")
    expect_error(lambda: to_frac({"a": 1}), TypeError, "to_frac rejects dict")
    expect_error(lambda: require_pos_int(True), TypeError, "require_pos_int rejects bool")
    expect_error(lambda: require_pos_int(0), ValueError, "require_pos_int rejects 0")
    expect_error(lambda: require_pos_int(-3), ValueError, "require_pos_int rejects negative")
    # Interval construction, immutability, & fail-closed validation BEFORE fast paths
    expect_error(lambda: Interval(Fraction(2, 1), Fraction(1, 1)), ValueError, "Interval rejects lo > hi")
    expect_error(lambda: Interval(True, 1), TypeError, "Interval rejects bool endpoint")
    iv_imm = Interval(1, 2)
    expect_error(lambda: setattr(iv_imm, "lo", Fraction(3, 1)), AttributeError, "Interval rejects direct lo mutation")
    expect_error(lambda: setattr(iv_imm, "hi", Fraction(0, 1)), AttributeError, "Interval rejects direct hi mutation")
    expect_error(lambda: delattr(iv_imm, "lo"), AttributeError, "Interval rejects attribute deletion")
    expect_error(lambda: require_iv("not_an_iv"), TypeError, "require_iv rejects non-Interval")
    expect_error(lambda: iv_pow_int("not_an_iv", 0), TypeError, "iv_pow_int(..., 0) rejects non-Interval")
    bad_inv = Interval(1, 2)
    object.__setattr__(bad_inv, "lo", Fraction(3, 1))
    expect_error(lambda: require_iv(bad_inv), ValueError, "require_iv rejects inverted Interval")
    expect_error(lambda: iv_pow_int(bad_inv, 0), ValueError, "iv_pow_int(..., 0) rejects inverted Interval before fast path")
    bad_str = Interval(1, 2)
    object.__setattr__(bad_str, "lo", "x")
    expect_error(lambda: require_iv(bad_str), TypeError, "require_iv rejects str endpoint in Interval")
    expect_error(lambda: iv_pow_int(bad_str, 0), TypeError, "iv_pow_int(..., 0) rejects str endpoint before fast path")
    bad_int = Interval(1, 2)
    object.__setattr__(bad_int, "hi", 2)
    expect_error(lambda: require_iv(bad_int), TypeError, "require_iv rejects raw int endpoint in Interval")
    expect_error(lambda: iv_pow_int(bad_int, 0), TypeError, "iv_pow_int(..., 0) rejects raw int endpoint before fast path")
    bad_bool = Interval(1, 2)
    object.__setattr__(bad_bool, "lo", True)
    expect_error(lambda: require_iv(bad_bool), TypeError, "require_iv rejects bool endpoint in Interval")
    expect_error(lambda: iv_pow_int(bad_bool, 0), TypeError, "iv_pow_int(..., 0) rejects bool endpoint before fast path")
    uninit_iv = Interval.__new__(Interval)
    expect_error(lambda: require_iv(uninit_iv), ValueError, "require_iv rejects uninitialized Interval")
    expect_error(lambda: iv_pow_int(uninit_iv, 0), ValueError, "iv_pow_int(..., 0) rejects uninitialized Interval")

    class _SpoofInvertedInterval(Interval):
        def __init__(self):
            object.__setattr__(self, "lo", Fraction(5, 1))
            object.__setattr__(self, "hi", Fraction(1, 1))

    class _SpoofTypeInterval(Interval):
        def __init__(self):
            object.__setattr__(self, "lo", "bad")
            object.__setattr__(self, "hi", Fraction(1, 1))

    spoof_inv = _SpoofInvertedInterval()
    spoof_typ = _SpoofTypeInterval()
    expect_error(lambda: iv_imm.__init__(Fraction(3, 1), Fraction(4, 1)), TypeError, "Interval.__init__ rejects re-initialization")
    check(iv_imm.lo == Fraction(1, 1) and iv_imm.hi == Fraction(2, 1), "Interval endpoints unchanged after blocked __init__")

    class _FakeClassInterval:
        @property
        def __class__(self):
            return Interval

        lo = Fraction(1, 1)
        hi = Fraction(2, 1)

    fake_cls = _FakeClassInterval()
    expect_error(lambda: require_iv(fake_cls), TypeError, "require_iv rejects spoofed __class__=Interval object")
    expect_error(lambda: iv_pow_int(fake_cls, 0), TypeError, "iv_pow_int(..., 0) rejects spoofed __class__=Interval object")
    expect_error(lambda: require_iv(spoof_inv), TypeError, "require_iv rejects Interval subclass")
    expect_error(lambda: iv_pow_int(spoof_inv, 0), TypeError, "iv_pow_int(..., 0) rejects Interval subclass")
    expect_error(lambda: require_iv(spoof_typ), TypeError, "require_iv rejects non-Fraction Interval subclass")
    expect_error(lambda: iv_pow_int(spoof_typ, 0), TypeError, "iv_pow_int(..., 0) rejects non-Fraction Interval subclass")
    expect_error(lambda: iv_inv(Interval(Fraction(-1, 1), Fraction(1, 1))), ZeroDivisionError, "iv_inv rejects interval containing 0")
    expect_error(lambda: iv_inv(Interval(0, 0)), ZeroDivisionError, "iv_inv rejects [0,0]")
    expect_error(lambda: iv_div(Interval(1, 1), Interval(0, 1)), ZeroDivisionError, "iv_div rejects zero endpoint")
    expect_error(lambda: iv_sqrt(Interval(Fraction(-1, 4), Fraction(1, 4))), ValueError, "iv_sqrt rejects negative lo")
    expect_error(lambda: iv_sqrt(Interval(0, 0), 0), ValueError, "iv_sqrt rejects scale_bits=0 before fast path")
    expect_error(lambda: iv_exp(Interval(0, 0), 0), ValueError, "iv_exp rejects n_terms=0 before fast path")
    expect_error(lambda: iv_log(Interval(0, 1)), ValueError, "iv_log rejects non-positive lo")
    expect_error(lambda: iv_log(Interval(1, 1), 0), ValueError, "iv_log rejects n_terms=0 before fast path")
    expect_error(lambda: iv_pow_rat(Interval(0, 1), 0), ValueError, "iv_pow_rat rejects non-positive base even for p=0")
    expect_error(lambda: iv_pow_rat(Interval(1, 1), True), TypeError, "iv_pow_rat rejects bool exponent")
    expect_error(lambda: iv_Q(Interval(Fraction(-1, 10), Fraction(1, 10))), ValueError, "iv_Q rejects negative x")
    expect_error(lambda: iv_Q(Interval(0, 0), 0), ValueError, "iv_Q rejects n_terms=0 before fast path")
    expect_error(lambda: iv_bern_kl(Interval(0, Fraction(1, 2)), Interval(Fraction(1, 4), Fraction(1, 2))), ValueError, "iv_bern_kl rejects p=0")
    expect_error(lambda: iv_bern_kl(Interval(Fraction(1, 2), Fraction(1, 2)), Interval(Fraction(1, 2), 1)), ValueError, "iv_bern_kl rejects q=1")
    expect_error(lambda: check_moment_pair([Fraction(1, 2)], [Fraction(1, 2)], [0], 2, 1), ValueError, "check_moment_pair rejects weights not summing to 1")
    expect_error(lambda: check_moment_pair([Fraction(-1, 2), Fraction(3, 2)], [Fraction(1, 2), Fraction(1, 2)], [0, 1], 2, 1), ValueError, "check_moment_pair rejects negative weight")
    expect_error(lambda: check_moment_pair([1], [1], [0, 1], 2, 1), ValueError, "check_moment_pair rejects mismatched lengths")
    expect_error(lambda: check_moment_pair([1], [1], [0], 0, 1), ValueError, "check_moment_pair rejects p_exp <= 0")
    # Basic transcendental sanity enclosures (separating endpoints)
    pi_iv = iv_pi(16)
    check(pi_iv.lo > Fraction(31415926535, 10**10) and pi_iv.hi < Fraction(31415926536, 10**10), "pi enclosure to 10 digits")
    e_iv = frac_exp_bounds(1, 24)
    check(e_iv.lo > Fraction(2718281828, 10**9) and e_iv.hi < Fraction(2718281829, 10**9), "e enclosure to 9 digits")
    ln2_iv = frac_log_bounds(2, 24)
    check(ln2_iv.lo > Fraction(693147180, 10**9) and ln2_iv.hi < Fraction(693147181, 10**9), "ln(2) enclosure to 9 digits")
    q1_iv = frac_Q_bounds(1, 24)
    check(q1_iv.lo > Fraction(15865525, 10**8) and q1_iv.hi < Fraction(15865526, 10**8), "Q(1) enclosure to 7 digits")
    q5_iv = frac_Q_bounds(5, 24)
    check(q5_iv.lo > Fraction(2866, 10**10) and q5_iv.hi < Fraction(2870, 10**10), "Q(5) enclosure via asymptotic/Gordon")
    # Verify 2*Q(u) < exp(-u^2/2) across test grid
    for u in (Fraction(1, 10), Fraction(1, 2), Fraction(1, 1), Fraction(3, 1), Fraction(5, 1)):
        two_q = iv_mul(Interval(2, 2), frac_Q_bounds(u, 22))
        e_neg = frac_exp_bounds(-u * u * Fraction(1, 2), 26)
        check(two_q.hi < e_neg.lo, f"2*Q({u}) < exp(-u^2/2) separating enclosure")


# =============================================================================
# Section 1: Theorem 1 — Non-Triviality Loss & Sharpening of PW (2016) Thm 9(1)
# =============================================================================

def verify_section_1():
    print("Section 1: Theorem 1 — Non-Triviality Loss & Sharpening of PW (2016) Theorem 9(1)...")
    e_iv = frac_exp_bounds(1, 24)

    # 1(a). Finite-grid checks of t_0(a, alpha) = min(1, c_alpha * (a*e/(2*alpha))^alpha)
    # and Psi_PW(t, delta) > t, Phi_PW^{(eps)}(t) > t on representative rational points with a > 2*alpha/e.
    alphas = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    a_vals = (Fraction(3, 4), Fraction(1, 1), Fraction(2, 1))
    deltas = (Fraction(1, 100), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(99, 100))
    t_vals = (Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(9, 10), Fraction(99, 100))

    for alpha in alphas:
        c_alpha = Fraction(1, 1) + alpha - alpha * alpha
        check(c_alpha > Fraction(1, 1) and c_alpha <= Fraction(5, 4), f"c_alpha in (1, 5/4] for alpha={alpha}")
        two_alpha_over_e = iv_div(Interval(Fraction(2, 1) * alpha, Fraction(2, 1) * alpha), e_iv)
        for a in a_vals:
            # Verify a > 2*alpha/e (since a >= 3/4 > 1.5 / 2.718)
            check(a > two_alpha_over_e.hi, f"a={a} > 2*alpha/e for alpha={alpha}")
            # Verify lower bound c_alpha * (a*e/(2*alpha))^alpha > 1
            base_iv = iv_div(iv_mul(Interval(a, a), e_iv), Interval(Fraction(2, 1) * alpha, Fraction(2, 1) * alpha))
            t0_iv = iv_mul(Interval(c_alpha, c_alpha), iv_pow_rat(base_iv, alpha, 24))
            check(t0_iv.lo > Fraction(1, 1), f"c_alpha*(a*e/(2*alpha))^alpha > 1 at alpha={alpha}, a={a}")

            # Verify Psi_PW(t, delta) > t strictly at every (t, delta) in grid
            for dlt in deltas:
                arg_iv = iv_sqrt(Interval(a / dlt, a / dlt))
                q_iv = iv_Q(arg_iv, 20)
                d_pow = iv_pow_rat(Interval(dlt, dlt), alpha, 24)
                add_term = iv_mul(Interval(c_alpha, c_alpha), d_pow)
                for t in t_vals:
                    # Psi_PW = (1 - 2*Q(sqrt(a/dlt)))*t + c_alpha*dlt^alpha
                    psi_iv = iv_add(
                        iv_mul(iv_sub(Interval(1, 1), iv_mul(Interval(2, 2), q_iv)), Interval(t, t)),
                        add_term,
                    )
                    check(psi_iv.lo > t, f"PW Psi_PW(t={t}, delta={dlt}; a={a}, alpha={alpha}) > t strictly")

            # Verify PW explicit Eq. (74) Phi_PW^{(eps)}(t) > t strictly for eps in {1/10, 1/2, 1}
            for eps in (Fraction(1, 10), Fraction(1, 2), Fraction(1, 1)):
                for t in (Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
                    # delta = t^{(1+eps)/alpha} in (0, 1)
                    dlt_iv = iv_pow_rat(Interval(t, t), (Fraction(1, 1) + eps) / alpha, 26)
                    check(dlt_iv.lo > 0 and dlt_iv.hi < 1, f"Eq (74) delta in (0,1) for t={t}, eps={eps}, alpha={alpha}")
                    # sqrt(a) * t^{-(1+eps)/(2*alpha)} = sqrt(a / delta)
                    arg_iv = iv_sqrt(iv_div(Interval(a, a), dlt_iv))
                    q_iv = iv_Q(arg_iv, 20)
                    t_pow = iv_pow_rat(Interval(t, t), Fraction(1, 1) + eps, 26)
                    rhs_iv = iv_add(
                        iv_mul(Interval(t, t), iv_sub(Interval(1, 1), iv_mul(Interval(2, 2), q_iv))),
                        iv_mul(Interval(c_alpha, c_alpha), t_pow),
                    )
                    check(rhs_iv.lo > t, f"PW Eq (74) > t strictly at alpha={alpha}, a={a}, eps={eps}, t={t}")

    # 1(b). Check Lemma 1(3) algebraic identity alpha*(1-alpha)*(1/alpha + 1/(1-alpha)) == 1
    # on five alpha values, and verify strict improvement (1 - alpha)*delta^alpha + alpha*delta < delta^alpha
    # on a finite (alpha, delta) grid in (0, 1)^2.
    for alpha in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)):
        exact_const = alpha * (Fraction(1, 1) - alpha) * (Fraction(1, 1) / alpha + Fraction(1, 1) / (Fraction(1, 1) - alpha))
        check(exact_const == Fraction(1, 1), f"Lemma 1(3) exact constant == 1 for alpha={alpha}")
    for alpha in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
        for dlt in (Fraction(1, 100), Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
            d_pow = iv_pow_rat(Interval(dlt, dlt), alpha, 24)
            tight_iv = iv_add(
                iv_mul(Interval(Fraction(1, 1) - alpha, Fraction(1, 1) - alpha), d_pow),
                Interval(alpha * dlt, alpha * dlt),
            )
            check(tight_iv.hi < d_pow.lo, f"Lemma 1(3) (1-alpha)*delta^alpha + alpha*delta < delta^alpha at alpha={alpha}, delta={dlt}")

    # 1(c). Finite-grid checks of sharpened Theorem 1(2) bound strictly < t for (p, sigma, alpha, a, t)
    for p_exp in (Fraction(1, 1), Fraction(2, 1), Fraction(3, 1)):
        for sigma in (Fraction(1, 2), Fraction(1, 1), Fraction(2, 1)):
            for alpha in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
                for a in (Fraction(1, 2), Fraction(1, 1), Fraction(2, 1)):
                    for t in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
                        # U = t * (1 - Q((a^{1/p}/sigma) * (2/t)^{1/(p*alpha)}))
                        a_pow = iv_pow_rat(Interval(a, a), Fraction(1, 1) / p_exp, 24)
                        t_fac = iv_pow_rat(Interval(Fraction(2, 1) / t, Fraction(2, 1) / t), Fraction(1, 1) / (p_exp * alpha), 24)
                        arg_iv = iv_div(iv_mul(a_pow, t_fac), Interval(sigma, sigma))
                        # For moderate arg_iv.hi <= 40 certify Q(arg) > 0 and U < t directly via iv_Q;
                        # for larger arg_iv.hi > 40 verify positive finite argument enclosure.
                        if arg_iv.hi <= Fraction(40, 1):
                            q_iv = iv_Q(arg_iv, 20)
                            check(q_iv.lo > 0, f"Sharpened Thm 1(2) Q(arg) > 0 at p={p_exp}, sigma={sigma}, alpha={alpha}, a={a}, t={t}")
                            u_iv = iv_mul(Interval(t, t), iv_sub(Interval(1, 1), q_iv))
                            check(u_iv.hi < t, f"Sharpened Thm 1(2) bound < t strictly at p={p_exp}, sigma={sigma}, alpha={alpha}, a={a}, t={t}")
                        else:
                            check(arg_iv.lo > 0 and arg_iv.hi < Fraction(10**12, 1), f"Sharpened Thm 1(2) finite positive arg at p={p_exp}, alpha={alpha}, t={t}")


# =============================================================================
# Section 2: Theorem 2 — Resolution of Remark 6(2) (p > 2): Semigroup Bound &
#            Linear-vs-Nonlinear Separation
# =============================================================================

def verify_section_2():
    print("Section 2: Theorem 2 — Remark 6(2) Resolution (p > 2)...")

    # 2(a). Certify exact chi^2_d even moments and explicit semigroup bound inequalities
    # for concrete (p, d, sigma, a, t)
    test_cases = [
        (Fraction(4, 1), 1, Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(4, 1), 1, Fraction(1, 1), Fraction(1, 2), Fraction(2, 1)),
        (Fraction(4, 1), 2, Fraction(2, 1), Fraction(1, 1), Fraction(1, 2)),
        (Fraction(6, 1), 1, Fraction(1, 1), Fraction(1, 1), Fraction(1, 2)),
        (Fraction(3, 1), 1, Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(4, 1), 4, Fraction(1, 2), Fraction(2, 1), Fraction(5, 1)),
    ]
    for p_exp, d, sigma, a, t in test_cases:
        # k = ceil(p / 2)
        k = (p_exp.numerator + 2 * p_exp.denominator - 1) // (2 * p_exp.denominator)
        check(2 * k >= p_exp and 2 * (k - 1) < p_exp, f"k={k} == ceil({p_exp}/2)")
        prod_chi = Fraction(1, 1)
        for j in range(k):
            prod_chi *= Fraction(d + 2 * j, 1)
        mu_bar_iv = iv_pow_rat(Interval(prod_chi, prod_chi), p_exp / Fraction(2 * k, 1), 26)
        # tilde_a = 2^{p-1} * (a + mu_bar * (sigma / sqrt(2))^p)
        sig_over_s2 = iv_div(Interval(sigma, sigma), iv_sqrt(Interval(2, 2)))
        sig_p = iv_pow_rat(sig_over_s2, p_exp, 26)
        two_pm1 = iv_pow_rat(Interval(2, 2), p_exp - Fraction(1, 1), 26)
        a_tilde_iv = iv_mul(two_pm1, iv_add(Interval(a, a), iv_mul(mu_bar_iv, sig_p)))
        # B = 2 * (2a)^{2/p} / sigma^2
        two_a_2p = iv_pow_rat(Interval(Fraction(2, 1) * a, Fraction(2, 1) * a), Fraction(2, 1) / p_exp, 26)
        B_iv = iv_div(iv_mul(Interval(2, 2), two_a_2p), Interval(sigma * sigma, sigma * sigma))
        # C = 2^{2 + p/2} * a_tilde / ((p - 2) * sigma^p)
        two_c = iv_pow_rat(Interval(2, 2), Fraction(2, 1) + p_exp * Fraction(1, 2), 26)
        sig_full_p = iv_pow_rat(Interval(sigma, sigma), p_exp, 26)
        C_iv = iv_div(iv_mul(two_c, a_tilde_iv), iv_mul(Interval(p_exp - Fraction(2, 1), p_exp - Fraction(2, 1)), sig_full_p))
        # log_Lambda = B + (8C/t)^{2/(p-2)}, L = 1 + log_Lambda
        tail_pow = iv_pow_rat(iv_div(iv_mul(Interval(8, 8), C_iv), Interval(t, t)), Fraction(2, 1) / (p_exp - Fraction(2, 1)), 26)
        log_Lam_iv = iv_add(B_iv, tail_pow)
        L_iv = iv_add(Interval(1, 1), log_Lam_iv)
        # Check large-gamma tail integral enclosure overlaps t/8 within 10^-12 interval slack
        tail_check = iv_div(C_iv, iv_pow_rat(iv_sub(log_Lam_iv, B_iv), (p_exp - Fraction(2, 1)) * Fraction(1, 2), 26))
        check(tail_check.lo <= t * Fraction(1, 8) + Fraction(1, 10**12) and tail_check.hi >= t * Fraction(1, 8) - Fraction(1, 10**12),
              f"Large-gamma tail == t/8 (within 10^-12 slack) at p={p_exp}, d={d}")
        # Conservative upper rational substitute S_val >= S(t) = max(2, 16*L(t)/t, 32/t) using L_iv.hi
        S_val = max(Fraction(2, 1), Fraction(16, 1) * L_iv.hi / t, Fraction(32, 1) / t)
        S_iv = Interval(S_val, S_val)
        log_S_iv = iv_log(S_iv, 28)
        one_plus_logS = iv_add(Interval(1, 1), log_S_iv)
        # delta = 1 / (S * (1 + log S))
        delta_iv = iv_inv(iv_mul(S_iv, one_plus_logS))
        check(delta_iv.lo > 0 and delta_iv.hi < Fraction(1, 2), f"delta in (0, 1/2) at p={p_exp}, d={d}, t={t}")
        # Verify delta * (1 + log(Lambda / delta)) = delta * (L + log(1/delta)) < t/8 strictly!
        log_inv_delta = iv_log(iv_inv(delta_iv), 28)
        small_part = iv_mul(delta_iv, iv_add(L_iv, log_inv_delta))
        check(small_part.hi < t * Fraction(1, 8), f"Small-E_gamma part < t/8 strictly at p={p_exp}, d={d}, t={t}")
        # Total excluded mass < t/4 strictly!
        total_excl = iv_add(small_part, tail_check)
        check(total_excl.hi < t * Fraction(1, 4), f"Total excluded mass < t/4 strictly at p={p_exp}, d={d}, t={t}")
        # Verify x(t) = (sqrt(2)/sigma) * (a_tilde * S * (1 + log S))^{1/p} is finite positive
        x_iv = iv_mul(
            iv_div(iv_sqrt(Interval(2, 2)), Interval(sigma, sigma)),
            iv_pow_rat(iv_mul(a_tilde_iv, iv_mul(S_iv, one_plus_logS)), Fraction(1, 1) / p_exp, 26),
        )
        check(x_iv.lo > 0 and x_iv.hi < Fraction(10**30, 1), f"Semigroup argument x(t) finite positive at p={p_exp}, d={d}, t={t}")

    # 2(b). Certify Theorem 2(3): Linear-vs-nonlinear separation lim_{t->0} F_KL(t; a, p)/t = 1
    # Explicit witnesses for p = 3 and p = 4 achieving output/input KL ratio > 999999/1000000!
    for p_int in (3, 4, 6):
        a = Fraction(1, 1)
        sigma = Fraction(1, 1)
        # Pick small rational tau and rational b such that (3/2)*tau*b^p <= 2*a
        # Choose b = 20, then tau <= 4*a / (3 * b^p); exact tau = Fraction(4, 3 * (20**p_int))
        b = Fraction(20, 1)
        tau = Fraction(4, 3 * (20 ** p_int))
        q = tau * Fraction(1, 2)
        ok_mom, mp, mq = check_moment_pair([Fraction(1, 1) - tau, tau], [Fraction(1, 1) - q, q], [0, b], p_int, a)
        check(ok_mom and mp + mq == Fraction(2, 1) * a, f"Thm 2(3) exact moment budget == 2a for p={p_int}")
        in_kl = iv_bern_kl(Interval(tau, tau), Interval(q, q), 30)
        q_tail = frac_Q_bounds(b * Fraction(1, 2) / sigma, 24)
        p_out = iv_add(Interval(tau, tau), iv_mul(Interval(Fraction(1, 1) - Fraction(2, 1) * tau, Fraction(1, 1) - Fraction(2, 1) * tau), q_tail))
        q_out = iv_add(Interval(q, q), iv_mul(Interval(Fraction(1, 1) - Fraction(2, 1) * q, Fraction(1, 1) - Fraction(2, 1) * q), q_tail))
        out_kl = iv_bern_kl(p_out, q_out, 30)
        ratio = iv_div(out_kl, in_kl)
        check(ratio.lo > Fraction(999999, 1000000) and ratio.hi <= Fraction(1, 1) + Fraction(1, 10**12),
              f"Thm 2(3) output/input KL ratio > 0.999999 for p={p_int}")


# =============================================================================
# Section 3: Theorem 3 — Exact p = 2 Critical Phase Transition at t* = a/sigma^2
#            (8x Improvement Over PW Theorem 9(2)'s a/8) & Global Ceiling 2a/sigma^2
# =============================================================================

def verify_section_3():
    print("Section 3: Theorem 3 — Exact p = 2 Critical Phase Transition & Global Ceiling...")

    # 3(a). Certify asymmetric-threshold witnesses strictly inside PW's unproved window (a/8, a]
    # Sum constraint G_{a, 2}: E_P[X^2] + E_Q[X^2] <= 2a, critical threshold t* = a / sigma^2.
    # For each (a, sigma, t, target_lo) with a/(8*sigma^2) < t < a/sigma^2:
    # choose q = 10^{-K}, tau = t / ln(1/q) (rationalized slightly downward so D(P_q||Q_q) < t strictly!),
    # b = floor_rational(sqrt(2a / (tau + q))), c in (sqrt(sigma^2*t/a), 1).
    cases_sum = [
        # (a, sigma, t, log2_inv_q, c, min_out_kl)
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 4), 1000, Fraction(7, 10), Fraction(245, 1000)),
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 2), 2000, Fraction(85, 100), Fraction(495, 1000)),
        (Fraction(1, 1), Fraction(1, 1), Fraction(3, 4), 4000, Fraction(93, 100), Fraction(745, 1000)),
        (Fraction(1, 1), Fraction(1, 1), Fraction(9, 10), 20000, Fraction(975, 1000), Fraction(895, 1000)),
        (Fraction(1, 1), Fraction(1, 1), Fraction(98, 100), 160000, Fraction(995, 1000), Fraction(97, 100)),
        # Non-unit sigma and a
        (Fraction(2, 1), Fraction(1, 2), Fraction(7, 1), 16000, Fraction(97, 100), Fraction(695, 100)),
        (Fraction(3, 1), Fraction(2, 1), Fraction(7, 10), 24000, Fraction(98, 100), Fraction(695, 1000)),
    ]
    ln2_iv = frac_log_bounds(2, 28)
    for a, sigma, t, K_bits, c, min_out in cases_sum:
        t_star = a / (sigma * sigma)
        pw_limit = a / (Fraction(8, 1) * sigma * sigma)
        check(t > pw_limit and t < t_star, f"t={t} lies strictly inside (PW a/8sigma^2, exact a/sigma^2)")
        check(c * c * a > sigma * sigma * t and c < Fraction(1, 1), f"c={c} in (sqrt(sigma^2*t/a), 1)")
        # q = 2^{-K_bits}, ln(1/q) = K_bits * ln(2)
        q = Fraction(1, 1 << K_bits)
        # Choose rational tau = t / (K_bits * ln2_hi) <= t / ln(1/q)
        ln_inv_q_hi = Fraction(K_bits, 1) * ln2_iv.hi
        tau = frac_floor_sig(t / ln_inv_q_hi, 80)
        check(q < tau and tau < Fraction(1, 10), f"q < tau < 1/10 for t={t}, K_bits={K_bits}")
        # b <= sqrt(2a / (tau + q))
        b_iv = frac_sqrt_bounds(Fraction(2, 1) * a / (tau + q), 60)
        b = frac_floor_sig(b_iv.lo, 80)  # compact exact rational satisfying (tau + q)*b^2 <= 2a
        ok_mom, mp, mq = check_moment_pair([Fraction(1, 1) - tau, tau], [Fraction(1, 1) - q, q], [0, b], 2, a)
        check(ok_mom, f"Witness in G_{{a,2}} at a={a}, sigma={sigma}, t={t}")
        # Verify exact input KL < t strictly
        in_kl = iv_bern_kl(Interval(tau, tau), Interval(q, q), 28)
        check(in_kl.hi < t, f"Witness input KL < t={t} strictly")
        # Asymmetric threshold test y_1 >= c * b:
        q_miss = frac_Q_bounds((Fraction(1, 1) - c) * b / sigma, 20)
        # Upper bound Q(c*b/sigma) <= (1/2) * exp(-(c*b/sigma)^2 / 2) <= (1/2) * 2^{-floor(M / ln2_hi)}
        m_pos = (c * b / sigma) * (c * b / sigma) * Fraction(1, 2)
        bin_exp = int(m_pos / ln2_iv.hi)
        check(bin_exp > K_bits + 20, f"False-alarm tail 2^-{bin_exp} << q = 2^-{K_bits} at t={t}")
        q_fa_iv = Interval(Fraction(0, 1), Fraction(1, 1 << (min(bin_exp, K_bits + 80) + 1)))
        one = Interval(1, 1)
        p_out = iv_add(iv_mul(Interval(tau, tau), iv_sub(one, q_miss)), iv_mul(Interval(Fraction(1, 1) - tau, Fraction(1, 1) - tau), q_fa_iv))
        q_out = iv_add(iv_mul(Interval(q, q), iv_sub(one, q_miss)), iv_mul(Interval(Fraction(1, 1) - q, Fraction(1, 1) - q), q_fa_iv))
        check(q_out.hi < p_out.lo, f"q_out < p_out separated for t={t}")
        out_kl = iv_bern_kl(p_out, q_out, 28)
        check(out_kl.lo > min_out, f"Output KL > {min_out} (approaching t={t}, strictly above PW a/8={pw_limit})")
        check(out_kl.lo > pw_limit, f"Output KL strictly breaks PW a/(8*sigma^2)={pw_limit} barrier at t={t}")

    # 3(b). Certify why PW's symmetric b/2 threshold fails for t in (a/4, a) even with optimal b = sqrt(2a/(tau+q)):
    # At c = 1/2, (c*b)^2 / 2 = b^2 / 8 = a / (4*(tau+q)), so exp(-b^2/8) = q^{a/(4t)} >> q whenever t > a/4!
    for t_fail in (Fraction(3, 10), Fraction(1, 2), Fraction(3, 4)):
        exponent_sym = Fraction(1, 4) / t_fail
        check(exponent_sym < Fraction(1, 1), f"Symmetric b/2 threshold exponent {exponent_sym} < 1 at t={t_fail} (fails!)")
        # Under PW's b = sqrt(a/tau), exponent is 1/(8*t_fail) < 1 for all t_fail > 1/8
        exponent_pw = Fraction(1, 8) / t_fail
        check(exponent_pw < Fraction(1, 1), f"PW b=sqrt(a/tau), c=1/2 exponent {exponent_pw} < 1 at t={t_fail}")

    # 3(c). Certify separate-constraint threshold t*_sep = a / (2*sigma^2) (4x above a/8!)
    # Witness at a=1, sigma=1, t=9/20 in (1/8, 1/2) with E_P[X^2] <= 1 AND E_Q[X^2] <= 1 separately!
    a_sep, sig_sep, t_sep, K_sep_bits, c_sep = Fraction(1, 1), Fraction(1, 1), Fraction(9, 20), 20000, Fraction(975, 1000)
    q_sep = Fraction(1, 1 << K_sep_bits)
    tau_sep = frac_floor_sig(t_sep / (Fraction(K_sep_bits, 1) * ln2_iv.hi), 80)
    b_sep = frac_floor_sig(frac_sqrt_bounds(a_sep / tau_sep, 60).lo, 80)
    ok_sep, mp_sep, mq_sep = check_moment_pair([Fraction(1, 1) - tau_sep, tau_sep], [Fraction(1, 1) - q_sep, q_sep], [0, b_sep], 2, a_sep)
    check(ok_sep and mp_sep <= a_sep and mq_sep <= a_sep, "Separate-constraint witness satisfies E_P[X^2] <= a AND E_Q[X^2] <= a")
    in_kl_sep = iv_bern_kl(Interval(tau_sep, tau_sep), Interval(q_sep, q_sep), 28)
    check(in_kl_sep.hi < t_sep, "Separate-constraint witness input KL < 9/20")
    q_miss_sep = frac_Q_bounds((Fraction(1, 1) - c_sep) * b_sep / sig_sep, 20)
    m_pos_sep = (c_sep * b_sep / sig_sep) * (c_sep * b_sep / sig_sep) * Fraction(1, 2)
    bin_exp_sep = int(m_pos_sep / ln2_iv.hi)
    check(bin_exp_sep > K_sep_bits + 20, "Separate-constraint FA tail << q_sep")
    q_fa_sep = Interval(0, Fraction(1, 1 << (min(bin_exp_sep, K_sep_bits + 80) + 1)))
    one = Interval(1, 1)
    p_out_sep = iv_add(iv_mul(Interval(tau_sep, tau_sep), iv_sub(one, q_miss_sep)), iv_mul(Interval(Fraction(1, 1) - tau_sep, Fraction(1, 1) - tau_sep), q_fa_sep))
    q_out_sep = iv_add(iv_mul(Interval(q_sep, q_sep), iv_sub(one, q_miss_sep)), iv_mul(Interval(Fraction(1, 1) - q_sep, Fraction(1, 1) - q_sep), q_fa_sep))
    out_kl_sep = iv_bern_kl(p_out_sep, q_out_sep, 28)
    check(out_kl_sep.lo > Fraction(445, 1000), "Separate-constraint witness achieves output KL > 0.445 (approaching 0.45 < 1/2)")

    # 3(d). Check three concrete rational instances of the global ceiling algebraic decomposition
    # (note: does not numerically verify the continuous ceiling-approaching family, proved analytically in proof.md):
    # 2a/sigma^2 - (m2_P + m2_Q - 2<mu_P, mu_Q>)/(2*sigma^2)
    #   == (2a - m2_P - m2_Q)/sigma^2 + (Var(P) + Var(Q) + ||mu_P + mu_Q||^2)/(2*sigma^2)
    for m2p, m2q, mup, muq, a_val, sig_val in [
        (Fraction(3, 2), Fraction(1, 2), Fraction(1, 1), Fraction(-1, 2), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1), Fraction(1, 1)),
        (Fraction(5, 4), Fraction(3, 4), Fraction(1, 2), Fraction(1, 3), Fraction(2, 1), Fraction(3, 2)),
    ]:
        var_p = m2p - mup * mup
        var_q = m2q - muq * muq
        check(var_p >= 0 and var_q >= 0 and m2p + m2q <= Fraction(2, 1) * a_val, "Valid moments for ceiling identity")
        lhs = (Fraction(2, 1) * a_val) / (sig_val * sig_val) - (m2p + m2q - Fraction(2, 1) * mup * muq) / (Fraction(2, 1) * sig_val * sig_val)
        rhs = (Fraction(2, 1) * a_val - m2p - m2q) / (sig_val * sig_val) + (var_p + var_q + (mup + muq) * (mup + muq)) / (Fraction(2, 1) * sig_val * sig_val)
        check(lhs == rhs and lhs >= 0, "Exact nonnegative global ceiling identity verified")


# =============================================================================
# Section 4: Theorem 4 — Universal (p, beta) Trichotomy & Exact Laplace Curve
# =============================================================================

def verify_section_4():
    print("Section 4: Theorem 4 — Universal (p, beta) Trichotomy & Exact Laplace Curve...")
    # 4(a). Certify Lemma 3(1) convexity inequality:
    # (A + B)^beta <= (1 + delta)^{beta - 1} A^beta + (1 + 1/delta)^{beta - 1} B^beta
    for beta_int in (1, 2, 3, 4):
        for delta in (Fraction(1, 10), Fraction(1, 2), Fraction(1, 1), Fraction(3, 1)):
            for A in (Fraction(0, 1), Fraction(1, 3), Fraction(2, 1), Fraction(7, 2)):
                for B in (Fraction(0, 1), Fraction(1, 5), Fraction(3, 2), Fraction(5, 1)):
                    lhs = (A + B) ** beta_int
                    c1 = (Fraction(1, 1) + delta) ** (beta_int - 1)
                    c2 = (Fraction(1, 1) + Fraction(1, 1) / delta) ** (beta_int - 1)
                    rhs = c1 * (A ** beta_int) + c2 * (B ** beta_int)
                    check(lhs <= rhs, f"Lemma 3(1) convexity bound holds for beta={beta_int}, delta={delta}, A={A}, B={B}")
                    # Verify equality at B / A == delta (for A > 0)
                    if A > 0:
                        B_eq = delta * A
                        lhs_eq = (A + B_eq) ** beta_int
                        rhs_eq = c1 * (A ** beta_int) + c2 * (B_eq ** beta_int)
                        check(lhs_eq == rhs_eq, f"Lemma 3(1) exact sharpness at B = delta*A for beta={beta_int}")

    # 4(b). Subcritical regime (0 < p < beta): p = 1, beta = 2 (AWGN with first-moment constraint)
    # Show F_KL(t; a, 1) == t has NO finite ceiling by certifying witnesses at t = 10*a and t = 50*a!
    ln2_iv = frac_log_bounds(2, 28)
    a = Fraction(1, 1)
    for t_big, K_bits, min_out in [(Fraction(10, 1), 2000, Fraction(99, 10)), (Fraction(50, 1), 20000, Fraction(495, 10))]:
        q = Fraction(1, 1 << K_bits)
        tau = frac_floor_sig(t_big / (Fraction(K_bits, 1) * ln2_iv.hi), 80)
        b = Fraction(2, 1) * a / (tau + q)  # exact p=1 budget: (tau + q)*b == 2a
        ok_mom, mp, mq = check_moment_pair([Fraction(1, 1) - tau, tau], [Fraction(1, 1) - q, q], [0, b], 1, a)
        check(ok_mom and mp + mq == Fraction(2, 1) * a, f"Subcritical p=1 witness exact moment budget at t={t_big}")
        in_kl = iv_bern_kl(Interval(tau, tau), Interval(q, q), 28)
        check(in_kl.hi < t_big, f"Subcritical p=1 witness input KL < t={t_big}")
        # Symmetric threshold b/2: Q(b/2) <= (1/2) exp(-b^2/8) <= (1/2) * 2^{-bin_exp}
        bin_exp = int((b * b * Fraction(1, 8)) / ln2_iv.hi)
        check(bin_exp > 2 * K_bits, f"Subcritical p=1 tail 2^-{bin_exp} << q = 2^-{K_bits}")
        q_tail = Interval(0, Fraction(1, 1 << (min(bin_exp, 2 * K_bits + 40) + 1)))
        one = Interval(1, 1)
        p_out = iv_add(iv_mul(Interval(tau, tau), iv_sub(one, q_tail)), iv_mul(Interval(Fraction(1, 1) - tau, Fraction(1, 1) - tau), q_tail))
        q_out = iv_add(iv_mul(Interval(q, q), iv_sub(one, q_tail)), iv_mul(Interval(Fraction(1, 1) - q, Fraction(1, 1) - q), q_tail))
        out_kl = iv_bern_kl(p_out, q_out, 28)
        check(out_kl.lo > min_out, f"Subcritical p=1 achieves output KL > {min_out} (far above p=2 ceiling 2a=2!)")

    # 4(c). Scalar Laplace (beta = 1, d = 1, p = 1): evaluate closed-form translate formula on a 3x3 grid
    # and check concrete asymmetric-threshold witnesses below the corner t* = 2*a*lam (exact curve proved in proof.md).
    # Closed-form translate identity: D(Lap(lam, x) || Lap(lam, y)) = lam*|x-y| + exp(-lam*|x-y|) - 1 < lam*|x-y|
    for lam in (Fraction(1, 2), Fraction(1, 1), Fraction(3, 1)):
        for diff in (Fraction(1, 10), Fraction(1, 1), Fraction(5, 1)):
            s = lam * diff
            e_neg_s = frac_exp_bounds(-s, 26)
            d_lap = iv_sub(iv_add(Interval(s, s), e_neg_s), Interval(1, 1))
            check(d_lap.lo > 0 and d_lap.hi < s, f"0 < D(Lap(lam,x)||Lap(lam,y)) < lam*|x-y| at lam={lam}, diff={diff}")

        # Certify Laplace asymmetric-threshold witnesses right up to the exact corner t* = 2*a*lam!
        a_lap = Fraction(1, 1)
        t_corner = Fraction(2, 1) * a_lap * lam
        t_near = t_corner * Fraction(99, 100)
        c_lap = Fraction(996, 1000)
        K_lap_bits = 20000
        q_lap = Fraction(1, 1 << K_lap_bits)
        tau_lap = frac_floor_sig(t_near / (Fraction(K_lap_bits, 1) * ln2_iv.hi), 80)
        b_lap = Fraction(2, 1) * a_lap / (tau_lap + q_lap)
        ok_lap, mp_lap, mq_lap = check_moment_pair([Fraction(1, 1) - tau_lap, tau_lap], [Fraction(1, 1) - q_lap, q_lap], [0, b_lap], 1, a_lap)
        check(ok_lap and mp_lap + mq_lap == Fraction(2, 1) * a_lap, f"Laplace witness exact p=1 budget at lam={lam}")
        in_kl_lap = iv_bern_kl(Interval(tau_lap, tau_lap), Interval(q_lap, q_lap), 28)
        check(in_kl_lap.hi < t_near, f"Laplace witness input KL < {t_near}")
        # Exact Laplace tail: P(Z >= u) = (1/2) exp(-lam * u) <= (1/2) * 2^{-bin_exp} for u >= 0!
        bin_miss = int((lam * (Fraction(1, 1) - c_lap) * b_lap) / ln2_iv.hi)
        bin_fa = int((lam * c_lap * b_lap) / ln2_iv.hi)
        check(bin_miss >= 30 and bin_fa > K_lap_bits + 30, f"Laplace tails certified: miss<=2^-{bin_miss}, fa<=2^-{bin_fa} << q=2^-{K_lap_bits}")
        miss_iv = Interval(0, Fraction(1, 1 << (min(bin_miss, 80) + 1)))
        fa_iv = Interval(0, Fraction(1, 1 << (min(bin_fa, K_lap_bits + 80) + 1)))
        one = Interval(1, 1)
        p_out_lap = iv_add(iv_mul(Interval(tau_lap, tau_lap), iv_sub(one, miss_iv)), iv_mul(Interval(Fraction(1, 1) - tau_lap, Fraction(1, 1) - tau_lap), fa_iv))
        q_out_lap = iv_add(iv_mul(Interval(q_lap, q_lap), iv_sub(one, miss_iv)), iv_mul(Interval(Fraction(1, 1) - q_lap, Fraction(1, 1) - q_lap), fa_iv))
        out_kl_lap = iv_bern_kl(p_out_lap, q_out_lap, 28)
        check(out_kl_lap.lo > t_corner * Fraction(98, 100) and out_kl_lap.hi <= t_corner,
              f"Laplace output KL > 0.98 * 2*a*lam and <= 2*a*lam at lam={lam}")


def main():
    verify_section_0()
    verify_section_1()
    verify_section_2()
    verify_section_3()
    verify_section_4()
    print(f"ALL CHECKS PASSED: {_CHECKS_PASSED} exact checks, {_CHECKS_FAILED} failures.")


if __name__ == "__main__":
    main()
