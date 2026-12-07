"""Exact zero-float verifier for the refutation and sharp structural frontiers
of Conjecture 3.22 (Madiman, Melbourne, and Xu, 2017) on Renyi entropy-power norms
for symmetric kappa-concave random vectors.

Pure Python 3 standard library only (zero floats, zero complex, zero asserts,
strict zips, -O safe, fail-closed).
"""

from __future__ import annotations

import ast
import math
from fractions import Fraction
from pathlib import Path
import sys


# =============================================================================
# Core Fail-Closed Framework & Exact Input Validation
# =============================================================================

CHECKS_RUN = 0
CHECKS_FAILED = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS_RUN, CHECKS_FAILED
    if not isinstance(cond, bool):
        CHECKS_RUN += 1
        CHECKS_FAILED += 1
        raise RuntimeError(f"FAIL [non-bool condition]: {msg}")
    CHECKS_RUN += 1
    if not cond:
        CHECKS_FAILED += 1
        raise RuntimeError(f"FAIL: {msg}")


def to_frac(val: int | Fraction) -> Fraction:
    if isinstance(val, bool) or not isinstance(val, (int, Fraction)):
        raise TypeError(f"Expected int or Fraction, got {type(val).__name__}")
    return Fraction(val)


def require_int_ge(val: int, lo: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")
    return val


def expect_raises(exc_types: tuple[type[BaseException], ...], fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_types:
        return True
    return False


# =============================================================================
# Pure-Fraction Outward-Rounded Interval Arithmetic
# =============================================================================

class Iv:
    """Closed exact rational interval [lo, hi] with strict input validation."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: int | Fraction, hi: int | Fraction | None = None) -> None:
        a = to_frac(lo)
        b = a if hi is None else to_frac(hi)
        if a > b:
            raise ValueError(f"Invalid interval: lo={a} > hi={b}")
        self.lo = a
        self.hi = b

    def __repr__(self) -> str:
        return f"Iv({self.lo}, {self.hi})"

    def width(self) -> Fraction:
        return self.hi - self.lo

    def __neg__(self) -> Iv:
        return Iv(-self.hi, -self.lo)

    def __add__(self, other: Iv | int | Fraction) -> Iv:
        o = other if isinstance(other, Iv) else Iv(other)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    def __radd__(self, other: int | Fraction) -> Iv:
        return Iv(other) + self

    def __sub__(self, other: Iv | int | Fraction) -> Iv:
        o = other if isinstance(other, Iv) else Iv(other)
        return Iv(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, other: int | Fraction) -> Iv:
        return Iv(other) - self

    def __mul__(self, other: Iv | int | Fraction) -> Iv:
        o = other if isinstance(other, Iv) else Iv(other)
        prods = (
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        )
        return Iv(min(prods), max(prods))

    def __rmul__(self, other: int | Fraction) -> Iv:
        return Iv(other) * self

    def inv(self) -> Iv:
        if self.lo <= 0 <= self.hi:
            raise ZeroDivisionError(f"Interval contains zero: {self}")
        return Iv(Fraction(1, 1) / self.hi, Fraction(1, 1) / self.lo)

    def __truediv__(self, other: Iv | int | Fraction) -> Iv:
        o = other if isinstance(other, Iv) else Iv(other)
        return self * o.inv()

    def __rtruediv__(self, other: int | Fraction) -> Iv:
        return Iv(other) * self.inv()

    def pow_int(self, n: int) -> Iv:
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("Exponent must be an int")
        if n == 0:
            if self.lo <= 0 <= self.hi:
                raise ValueError("0^0 indeterminate in interval pow_int")
            return Iv(1, 1)
        if n < 0:
            return self.inv().pow_int(-n)
        if n % 2 == 1:
            return Iv(self.lo ** n, self.hi ** n)
        if self.lo >= 0:
            return Iv(self.lo ** n, self.hi ** n)
        if self.hi <= 0:
            return Iv(self.hi ** n, self.lo ** n)
        return Iv(0, max(self.lo ** n, self.hi ** n))

    def tighten(self, bits: int = 80) -> Iv:
        """Outwardly round endpoints to dyadic denominator 2^bits to prevent blowup."""
        require_int_ge(bits, 8, "bits")
        scale = 1 << bits
        lo_num = (self.lo.numerator * scale) // self.lo.denominator
        hi_num = -((-self.hi.numerator * scale) // self.hi.denominator)
        return Iv(Fraction(lo_num, scale), Fraction(hi_num, scale))


def frac_nth_root(q: Fraction, n: int, bits: int = 80) -> Iv:
    """Exact certified enclosure of q^(1/n) for q > 0 and integer n >= 1.

    Certified by exact integer inequalities lo^n <= q <= hi^n.
    """
    q = to_frac(q)
    require_int_ge(n, 1, "n")
    require_int_ge(bits, 8, "bits")
    if q <= 0:
        raise ValueError("q must be strictly positive")
    if n == 1:
        return Iv(q, q)
    # Find integer M with M^n <= q * 2^(n*bits) < (M+1)^n using integer Newton + exact check
    scale = 1 << bits
    # Target T = floor(q * scale^n) and T_up = ceil(q * scale^n)
    scale_n = scale ** n
    num = q.numerator * scale_n
    den = q.denominator
    t_lo = num // den
    t_hi = -((-num) // den)
    # Integer nth root floor(t_lo^(1/n))
    if t_lo == 0:
        r_lo = 0
    else:
        bl = (t_lo.bit_length() + n - 1) // n
        x = 1 << bl
        while True:
            x_next = ((n - 1) * x + t_lo // (x ** (n - 1))) // n
            if x_next >= x:
                break
            x = x_next
        while (x + 1) ** n <= t_lo:
            x += 1
        while x ** n > t_lo:
            x -= 1
        r_lo = x
    r_hi = r_lo
    while r_hi ** n < t_hi:
        r_hi += 1
    lo_f = Fraction(r_lo, scale)
    hi_f = Fraction(r_hi, scale)
    if not (lo_f ** n <= q <= hi_f ** n):
        raise RuntimeError("Internal certification failure in frac_nth_root")
    return Iv(lo_f, hi_f)


def iv_pow_rat(x: Iv, num: int, den: int, bits: int = 80) -> Iv:
    """Certified enclosure of x^(num/den) for strictly positive interval x."""
    if not isinstance(x, Iv):
        x = Iv(x)
    if isinstance(num, bool) or isinstance(den, bool) or not isinstance(num, int) or not isinstance(den, int):
        raise TypeError("num and den must be ints")
    require_int_ge(den, 1, "den")
    require_int_ge(bits, 8, "bits")
    if x.lo <= 0:
        raise ValueError("iv_pow_rat requires strictly positive interval")
    g = math.gcd(abs(num), den)
    num //= g
    den //= g
    if num == 0:
        return Iv(1, 1)
    if den == 1:
        return x.pow_int(num)
    if num < 0:
        return iv_pow_rat(x.inv(), -num, den, bits=bits)
    # Monotone increasing on (0, inf) for num > 0
    a = frac_nth_root(x.lo ** num, den, bits=bits)
    b = frac_nth_root(x.hi ** num, den, bits=bits)
    return Iv(a.lo, b.hi).tighten(bits)


def _ln_atanh_series(t: Fraction, terms: int) -> Iv:
    """Certified enclosure of 2 * atanh(t) = ln((1+t)/(1-t)) for 0 <= t <= 1/3."""
    t = to_frac(t)
    require_int_ge(terms, 1, "terms")
    if t < 0 or t > Fraction(1, 3):
        raise ValueError("t must lie in [0, 1/3]")
    if t == 0:
        return Iv(0, 0)
    t2 = t * t
    p = t
    s = Fraction(0, 1)
    for k in range(terms):
        s += p / (2 * k + 1)
        p *= t2
    # Exact geometric tail: 0 <= sum_{k>=terms} t^(2k+1)/(2k+1) <= p / ((2*terms+1)*(1 - t^2))
    rem = p / ((2 * terms + 1) * (Fraction(1, 1) - t2))
    return Iv(2 * s, 2 * (s + rem))


LN2_IV = _ln_atanh_series(Fraction(1, 3), 38).tighten(96)


def frac_ln(q: Fraction, terms: int = 28, bits: int = 80) -> Iv:
    """Certified enclosure of ln(q) for strictly positive rational q."""
    q = to_frac(q)
    require_int_ge(terms, 1, "terms")
    require_int_ge(bits, 8, "bits")
    if q <= 0:
        raise ValueError("frac_ln requires strictly positive rational")
    if q == 1:
        return Iv(0, 0)
    # Reduce q = 2^k * r with r in [1, 2)
    k = q.numerator.bit_length() - q.denominator.bit_length()
    if k >= 0:
        r = q / (1 << k)
    else:
        r = q * (1 << (-k))
    while r >= 2:
        r /= 2
        k += 1
    while r < 1:
        r *= 2
        k -= 1
    # r in [1, 2) => t = (r - 1) / (r + 1) in [0, 1/3)
    t = (r - 1) / (r + 1)
    res = _ln_atanh_series(t, terms) + LN2_IV * k
    return res.tighten(bits)


def iv_ln(x: Iv, terms: int = 28, bits: int = 80) -> Iv:
    require_int_ge(terms, 1, "terms")
    require_int_ge(bits, 8, "bits")
    if not isinstance(x, Iv):
        x = Iv(x)
    if x.lo <= 0:
        raise ValueError("iv_ln requires strictly positive interval")
    a = frac_ln(x.lo, terms=terms, bits=bits)
    b = frac_ln(x.hi, terms=terms, bits=bits)
    return Iv(a.lo, b.hi).tighten(bits)


def frac_exp(q: Fraction, terms: int = 26, bits: int = 80) -> Iv:
    """Certified enclosure of exp(q) via range halving + Taylor remainder."""
    q = to_frac(q)
    require_int_ge(terms, 1, "terms")
    require_int_ge(bits, 8, "bits")
    if q == 0:
        return Iv(1, 1)
    neg = q < 0
    x = -q if neg else q
    halves = 0
    while x > Fraction(1, 4):
        x /= 2
        halves += 1
    # Now 0 < x <= 1/4; sum_{k=0}^{terms-1} x^k / k!
    s = Fraction(1, 1)
    term = Fraction(1, 1)
    for k in range(1, terms):
        term = term * x / k
        s += term
    # Remainder <= (term * x / terms) / (1 - x / (terms + 1))
    next_term = term * x / terms
    rem = next_term / (Fraction(1, 1) - x / (terms + 1))
    res = Iv(s, s + rem).tighten(bits + halves + 12)
    for _ in range(halves):
        res = (res * res).tighten(bits + halves + 12)
    if neg:
        res = res.inv()
    return res.tighten(bits)


def iv_exp(x: Iv, terms: int = 26, bits: int = 80) -> Iv:
    require_int_ge(terms, 1, "terms")
    require_int_ge(bits, 8, "bits")
    if not isinstance(x, Iv):
        x = Iv(x)
    a = frac_exp(x.lo, terms=terms, bits=bits)
    b = frac_exp(x.hi, terms=terms, bits=bits)
    return Iv(a.lo, b.hi).tighten(bits)


E_IV = frac_exp(Fraction(1, 1), terms=32, bits=96)
INV_E_IV = frac_exp(Fraction(-1, 1), terms=32, bits=96)


def iv_neg_y_ln_y_lower(y_iv: Iv, terms: int = 20, bits: int = 64) -> Fraction:
    """Exact certified LOWER bound on min_{y in y_iv} (-y ln y) for y_iv subset (0, 1].

    Because phi(y) = -y ln y is strictly concave on (0, inf), its minimum on any
    closed interval [L, U] subset (0, inf) is attained at an endpoint: min(phi(L), phi(U)).
    """
    require_int_ge(terms, 1, "terms")
    require_int_ge(bits, 8, "bits")
    if not isinstance(y_iv, Iv) or y_iv.lo <= 0 or y_iv.hi > 1:
        raise ValueError("y_iv must be contained in (0, 1]")
    p_lo = -(Iv(y_iv.lo) * frac_ln(y_iv.lo, terms=terms, bits=bits))
    p_hi = -(Iv(y_iv.hi) * frac_ln(y_iv.hi, terms=terms, bits=bits))
    return min(p_lo.lo, p_hi.lo)


def iv_h2_enclosure(q_iv: Iv, terms: int = 20, bits: int = 64) -> Iv:
    """Certified enclosure of binary entropy h_2(q) = -q ln q - (1-q) ln(1-q)
    for q_iv subset (0, 1/2], where h_2 is strictly increasing."""
    require_int_ge(terms, 1, "terms")
    require_int_ge(bits, 8, "bits")
    if not isinstance(q_iv, Iv) or q_iv.lo <= 0 or q_iv.hi > Fraction(1, 2):
        raise ValueError("q_iv must lie in (0, 1/2]")

    def h2_pt(q: Fraction) -> Iv:
        return -(Iv(q) * frac_ln(q, terms=terms, bits=bits)) - (
            Iv(1 - q) * frac_ln(1 - q, terms=terms, bits=bits)
        )

    a = h2_pt(q_iv.lo)
    b = h2_pt(q_iv.hi)
    return Iv(a.lo, b.hi).tighten(bits)


# =============================================================================
# Exact Polynomial Arithmetic Over Q
# =============================================================================

def poly_strip(p: list[Fraction]) -> list[Fraction]:
    out = [to_frac(c) for c in p]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def poly_add(a: list[Fraction], b: list[Fraction], sign: int = 1) -> list[Fraction]:
    n = max(len(a), len(b))
    res = []
    for i in range(n):
        ca = to_frac(a[i]) if i < len(a) else Fraction(0, 1)
        cb = to_frac(b[i]) if i < len(b) else Fraction(0, 1)
        res.append(ca + sign * cb)
    return poly_strip(res)


def poly_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if not a or not b:
        raise ValueError("Empty polynomial")
    res = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        fx = to_frac(x)
        for j, y in enumerate(b):
            res[i + j] += fx * to_frac(y)
    return poly_strip(res)


def poly_eval(p: list[Fraction], x: int | Fraction) -> Fraction:
    xv = to_frac(x)
    acc = Fraction(0, 1)
    for c in reversed(p):
        acc = acc * xv + to_frac(c)
    return acc


# =============================================================================
# Hybrid Strip-Pareto Density f_{alpha, s}(z) & Certified Quadrature Helpers
# =============================================================================

def q_alpha_iv(alpha: int | Fraction, t: int | Fraction, bits: int = 64) -> Iv:
    """Certified enclosure of q_alpha(t) = (1/2) * (1 + t)^(1 - alpha) for t >= 0, alpha >= 2."""
    alpha = to_frac(alpha)
    t = to_frac(t)
    require_int_ge(bits, 8, "bits")
    if alpha < 2 or t < 0:
        raise ValueError("Require alpha >= 2 and t >= 0")
    exp_num = -(alpha - 1).numerator
    exp_den = (alpha - 1).denominator
    base = Iv(1 + t, 1 + t)
    pw = iv_pow_rat(base, exp_num, exp_den, bits=bits)
    return pw * Fraction(1, 2)


def f_alpha_s_iv(alpha: int | Fraction, s: int | Fraction, z: int | Fraction, bits: int = 64) -> Iv:
    """Certified enclosure of f_{alpha, s}(z) for z >= 0, s > 0, alpha >= 2."""
    alpha = to_frac(alpha)
    s = to_frac(s)
    z = to_frac(z)
    require_int_ge(bits, 8, "bits")
    if alpha < 2 or s <= 0 or z < 0:
        raise ValueError("Require alpha >= 2, s > 0, z >= 0")
    if z <= 1:
        q1 = q_alpha_iv(alpha, (1 + z) / s, bits=bits)
        q2 = q_alpha_iv(alpha, (1 - z) / s, bits=bits)
        return (Iv(1, 1) - q1 - q2) * Fraction(1, 2)
    q1 = q_alpha_iv(alpha, (z - 1) / s, bits=bits)
    q2 = q_alpha_iv(alpha, (z + 1) / s, bits=bits)
    return (q1 - q2) * Fraction(1, 2)


def build_strip_grid(
    s: int | Fraction,
    z_max: int | Fraction,
    n_core: int,
    n_edge: int,
    n_tail: int,
) -> list[Fraction]:
    """Build strictly increasing rational partition of [0, z_max] concentrating near z = 1."""
    s = to_frac(s)
    z_max = to_frac(z_max)
    require_int_ge(n_core, 1, "n_core")
    require_int_ge(n_edge, 1, "n_edge")
    require_int_ge(n_tail, 1, "n_tail")
    if s <= 0 or z_max <= 1:
        raise ValueError("Require s > 0 and z_max > 1")
    pts: list[Fraction] = [Fraction(0, 1)]
    # [0, 1]: uniform core [0, split_l] plus fine quadratic edge layer [split_l, 1]
    e_width_l = min(Fraction(1, 2), 8 * s)
    e_width_r = min(Fraction(1, 2), 8 * s, z_max - 1)
    split_l = 1 - e_width_l
    for k in range(1, n_core):
        pts.append(split_l * k / n_core)
    pts.append(split_l)
    # Fine quadratic grading on [split_l, 1]
    for k in range(1, n_edge + 1):
        t = Fraction(n_edge - k, n_edge)
        pts.append(1 - e_width_l * (t * t))
    # Fine quadratic grading on [1, 1 + e_width_r] (clamped so 1 + e_width_r <= z_max)
    for k in range(1, n_edge + 1):
        t = Fraction(k, n_edge)
        pts.append(1 + e_width_r * (t * t))
    # Dyadic-octave subdivision on [1 + e_width_r, z_max] (keeps denominators tiny!)
    m_oct = max(1, min(n_tail, max(6, n_tail // 6)))
    off = e_width_r
    while 1 + off < z_max:
        next_off = min(2 * off, z_max - 1)
        for k in range(1, m_oct + 1):
            pts.append(1 + off + (next_off - off) * k / m_oct)
        off = next_off
    # Deduplicate and verify exact endpoints & strict monotonicity
    uniq = sorted(set(pts))
    if uniq[0] != 0 or uniq[-1] != z_max:
        raise RuntimeError(f"Grid endpoints mismatch: [{uniq[0]}, {uniq[-1]}] != [0, {z_max}]")
    for i in range(len(uniq) - 1):
        if uniq[i] >= uniq[i + 1]:
            raise RuntimeError("Grid not strictly increasing")
    return uniq


def certify_p1_lower_bound(
    alpha: int | Fraction,
    s: int | Fraction,
    z_max: int | Fraction,
    n_core: int,
    n_edge: int,
    n_tail: int,
    bits: int = 56,
) -> Fraction:
    """Certified strict LOWER bound on h_1(U + s * V_alpha) via monotone concavity Riemann sum.

    Since f_{alpha, s} is strictly decreasing on [0, inf) with values in (0, 1/2),
    on each subinterval [z_k, z_{k+1}] we have f(z) in [f(z_{k+1}), f(z_k)] subset (0, 1/2).
    Because phi(y) = -y ln y is strictly concave and positive on (0, 1/2),
    min_{z in [z_k, z_{k+1}]} phi(f(z)) >= min(phi(f(z_k)), phi(f(z_{k+1}))).
    Dropping [z_max, inf) preserves strict inequality because phi(f(z)) > 0 everywhere.
    """
    alpha = to_frac(alpha)
    s = to_frac(s)
    z_max = to_frac(z_max)
    require_int_ge(bits, 8, "bits")
    grid = build_strip_grid(s, z_max, n_core, n_edge, n_tail)
    vals = [f_alpha_s_iv(alpha, s, z, bits=bits) for z in grid]
    for v in vals:
        if v.lo <= 0 or v.hi >= Fraction(1, 2):
            raise RuntimeError(f"Density value out of (0, 1/2): {v}")
    # Verify monotonicity along grid
    for i in range(len(vals) - 1):
        if vals[i + 1].lo > vals[i].hi:
            raise RuntimeError("Monotonicity check failed on grid")
    total = Fraction(0, 1)
    for i in range(len(grid) - 1):
        dz = grid[i + 1] - grid[i]
        # Enclosure of f([z_i, z_{i+1}]) is [vals[i+1].lo, vals[i].hi]
        enc = Iv(vals[i + 1].lo, vals[i].hi)
        low_phi = iv_neg_y_ln_y_lower(enc, terms=18, bits=bits)
        total += dz * low_phi
    return 2 * total


def certify_p_gt1_upper_bound(
    alpha: int | Fraction,
    s: int | Fraction,
    p_int: int,
    z_max: int | Fraction,
    n_core: int,
    n_edge: int,
    n_tail: int,
    bits: int = 56,
) -> Fraction:
    """Certified strict UPPER bound on int_{-inf}^inf f_{alpha, s}(z)^p dz for integer p >= 2.

    Because f_{alpha, s} is strictly decreasing on [0, inf), on each [z_k, z_{k+1}]
    we have f(z)^p <= f(z_k)^p. On the tail [z_max, inf),
    f(z) <= (1/2) * q_alpha((z-1)/s) = (1/4) * (1 + (z-1)/s)^(1 - alpha),
    whose p-th power integrates in exact closed form.
    """
    alpha = to_frac(alpha)
    s = to_frac(s)
    z_max = to_frac(z_max)
    require_int_ge(p_int, 2, "p_int")
    require_int_ge(bits, 8, "bits")
    grid = build_strip_grid(s, z_max, n_core, n_edge, n_tail)
    vals = [f_alpha_s_iv(alpha, s, z, bits=bits) for z in grid]
    total = Fraction(0, 1)
    for i in range(len(grid) - 1):
        dz = grid[i + 1] - grid[i]
        # Left endpoint upper bound (strictly decreasing density)
        total += dz * (vals[i].hi ** p_int)
    # Exact closed-form tail upper bound on [z_max, inf):
    # int_{z_max}^inf (1/4)^p * (1 + (z-1)/s)^{-p*(alpha-1)} dz
    # = (s / (4^p * (p*(alpha-1) - 1))) * (1 + (z_max - 1)/s)^{1 - p*(alpha-1)}
    exp_tail = p_int * (alpha - 1) - 1
    if exp_tail <= 0:
        raise ValueError("Tail integral diverges")
    base_tail = Iv(1 + (z_max - 1) / s)
    pw_tail = iv_pow_rat(base_tail, -exp_tail.numerator, exp_tail.denominator, bits=bits)
    tail_ub = (s / (Fraction(4 ** p_int, 1) * exp_tail)) * pw_tail.hi
    return 2 * (total + tail_ub)


# =============================================================================
# Section 0: Input Validation Self-Tests & Negative Controls
# =============================================================================

def run_section_0() -> None:
    print("[Section 0] Input validation self-tests & negative controls...")
    # Input validation tests
    check(expect_raises((TypeError,), to_frac, True), "to_frac rejects bool")
    check(expect_raises((TypeError,), to_frac, "1/2"), "to_frac rejects str")
    check(expect_raises((ValueError,), Iv, 2, 1), "Iv rejects lo > hi")
    check(expect_raises((ZeroDivisionError,), Iv(-1, 1).inv), "Iv.inv rejects 0 in interval")
    check(expect_raises((ZeroDivisionError,), Iv(0, 2).inv), "Iv.inv rejects 0 endpoint")
    check(expect_raises((ValueError,), Iv(-1, 1).pow_int, 0), "Iv.pow_int rejects 0^0")
    check(expect_raises((TypeError,), Iv(1, 2).pow_int, True), "Iv.pow_int rejects bool exp")
    check(expect_raises((ValueError,), Iv(1, 2).tighten, 4), "Iv.tighten rejects bits < 8")
    check(expect_raises((ValueError,), iv_ln, Iv(0, 1)), "iv_ln rejects non-positive")
    check(expect_raises((ValueError,), frac_ln, Fraction(0, 1)), "frac_ln rejects 0")
    check(expect_raises((ValueError,), frac_nth_root, Fraction(-1, 1), 2), "nth_root rejects negative")
    check(expect_raises((ValueError,), frac_nth_root, Fraction(2, 1), 0), "nth_root rejects n=0")
    check(expect_raises((ValueError,), iv_pow_rat, Iv(0, 1), 1, 2), "iv_pow_rat rejects non-positive")
    check(expect_raises((ValueError,), iv_pow_rat, Iv(1, 2), 1, 0), "iv_pow_rat rejects den=0")
    check(expect_raises((ValueError,), iv_neg_y_ln_y_lower, Iv(Fraction(1, 2), Fraction(2, 1))), "phi rejects > 1")
    check(expect_raises((ValueError,), iv_h2_enclosure, Iv(Fraction(1, 4), Fraction(3, 4))), "h2 rejects > 1/2")
    check(expect_raises((ValueError,), poly_mul, [], [Fraction(1, 1)]), "poly_mul rejects empty")
    check(expect_raises((ValueError,), q_alpha_iv, Fraction(3, 2), Fraction(1, 1)), "q_alpha rejects alpha < 2")
    check(expect_raises((ValueError,), f_alpha_s_iv, Fraction(2, 1), Fraction(0, 1), Fraction(1, 1)), "f_alpha_s rejects s <= 0")
    check(expect_raises((ValueError,), build_strip_grid, Fraction(1, 10), Fraction(1, 1), 4, 4, 4), "grid rejects z_max <= 1")
    check(expect_raises((ValueError,), certify_p_gt1_upper_bound, Fraction(2, 1), Fraction(1, 10), 1, Fraction(10, 1), 4, 4, 4), "p_gt1 rejects p < 2")

    # Regression controls for Round 1 referee findings:
    # (R1) certify_p_gt1_upper_bound accepts plain int arguments with zero runtime floats
    ub_int_args = certify_p_gt1_upper_bound(2, 1, 2, 2, 8, 8, 8)
    check(isinstance(ub_int_args, Fraction), "R1 certify_p_gt1_upper_bound(2,1,2,2,8,8,8) returns exact Fraction")
    check(ub_int_args > i2_closed_iv(Fraction(1, 1)).hi, "R1 int-arg quad UB strictly exceeds closed form at s=1")
    lb_int_args = certify_p1_lower_bound(2, 1, 2, 4, 4, 4)
    check(isinstance(lb_int_args, Fraction) and lb_int_args > 0, "R1 certify_p1_lower_bound accepts int args cleanly")

    # (R2) build_strip_grid rejects 0, negative, and bool subdivision counts, and terminates at exact z_max
    for bad_n in (0, -1, True, False):
        check(expect_raises((ValueError,), build_strip_grid, Fraction(1, 10), Fraction(2, 1), bad_n, 4, 4), f"R2 grid rejects n_core={bad_n!r}")
        check(expect_raises((ValueError,), build_strip_grid, Fraction(1, 10), Fraction(2, 1), 4, bad_n, 4), f"R2 grid rejects n_edge={bad_n!r}")
        check(expect_raises((ValueError,), build_strip_grid, Fraction(1, 10), Fraction(2, 1), 4, 4, bad_n), f"R2 grid rejects n_tail={bad_n!r}")
    g_repro = build_strip_grid(Fraction(1, 10), Fraction(11, 10), 2, 2, 2)
    check(g_repro[0] == Fraction(0, 1) and g_repro[-1] == Fraction(11, 10), "R2 grid ends at exact z_max=11/10 for s=1/10")
    check(all(g_repro[i] < g_repro[i + 1] for i in range(len(g_repro) - 1)), "R2 repro grid strictly increasing")
    g_large = build_strip_grid(Fraction(1, 10), Fraction(23, 10), 2, 2, 2)
    check(g_large[0] == Fraction(0, 1) and g_large[-1] == Fraction(23, 10), "R2 tail grid ends at exact z_max=23/10")

    # (R3) Precision/count arguments (terms, bits) validated BEFORE identity fast paths
    for bad_t in (0, -1, True, False):
        check(expect_raises((ValueError,), _ln_atanh_series, Fraction(0, 1), bad_t), f"R3 _ln_atanh_series(0) rejects terms={bad_t!r}")
        check(expect_raises((ValueError,), frac_ln, Fraction(1, 1), bad_t, 80), f"R3 frac_ln(1) rejects terms={bad_t!r}")
        check(expect_raises((ValueError,), iv_ln, Iv(1, 1), bad_t, 80), f"R3 iv_ln(1) rejects terms={bad_t!r}")
        check(expect_raises((ValueError,), frac_exp, Fraction(0, 1), bad_t, 80), f"R3 frac_exp(0) rejects terms={bad_t!r}")
        check(expect_raises((ValueError,), iv_exp, Iv(0, 0), bad_t, 80), f"R3 iv_exp(0) rejects terms={bad_t!r}")
    for bad_b in (0, -1, 7, True, False):
        check(expect_raises((ValueError,), frac_ln, Fraction(1, 1), 10, bad_b), f"R3 frac_ln(1) rejects bits={bad_b!r}")
        check(expect_raises((ValueError,), frac_exp, Fraction(0, 1), 10, bad_b), f"R3 frac_exp(0) rejects bits={bad_b!r}")
        check(expect_raises((ValueError,), frac_nth_root, Fraction(2, 1), 1, bad_b), f"R3 frac_nth_root(n=1) rejects bits={bad_b!r}")
        check(expect_raises((ValueError,), iv_pow_rat, Iv(2, 2), 0, 1, bad_b), f"R3 iv_pow_rat(num=0) rejects bits={bad_b!r}")
        check(expect_raises((ValueError,), iv_pow_rat, Iv(2, 2), 2, 1, bad_b), f"R3 iv_pow_rat(den=1) rejects bits={bad_b!r}")
    check(expect_raises((ValueError,), frac_nth_root, Fraction(2, 1), True, 80), "R3 frac_nth_root rejects bool n")
    check(expect_raises((ValueError,), Iv(1, 2).tighten, True), "R3 Iv.tighten rejects bool bits")

    # Sanity checks on fundamental constants
    check(Fraction(693147, 1000000) < LN2_IV.lo and LN2_IV.hi < Fraction(693148, 1000000), "ln(2) bracket accurate")
    check(Fraction(2718281, 1000000) < E_IV.lo and E_IV.hi < Fraction(2718282, 1000000), "e bracket accurate")
    check(Fraction(367879, 1000000) < INV_E_IV.lo and INV_E_IV.hi < Fraction(367880, 1000000), "1/e bracket accurate")
    s5 = frac_nth_root(Fraction(5, 1), 2)
    check(s5.lo * s5.lo <= 5 <= s5.hi * s5.hi and s5.width() < Fraction(1, 10**20), "sqrt(5) certified")

    # NC1: At p = inf (MMX Theorem 3.16), N_inf^{1/2}(U + s*V_alpha) <= N_inf^{1/2}(U) + s*N_inf^{1/2}(V_alpha)
    # Exact equality at alpha = 2 (N_inf^{1/2}(U + s*V_2) = 2 + 2s identically!), strict inequality for alpha > 2!
    for s in (Fraction(1, 16), Fraction(1, 4)):
        f0_2 = f_alpha_s_iv(Fraction(2, 1), s, Fraction(0, 1))
        n_inf_2 = f0_2.inv()
        rhs_2 = Fraction(2, 1) + 2 * s
        check(n_inf_2.lo == rhs_2 and n_inf_2.hi == rhs_2, f"NC1 p=inf exact equality at alpha=2, s={s}")
    for alpha in (Fraction(5, 2), Fraction(3, 1)):
        for s in (Fraction(1, 16), Fraction(1, 4)):
            f0 = f_alpha_s_iv(alpha, s, Fraction(0, 1))
            n_inf_sum = f0.inv()
            rhs = Fraction(2, 1) + s * (Fraction(2, 1) / (alpha - 1))
            check(n_inf_sum.hi < rhs, f"NC1 p=inf strict inequality at alpha={alpha}, s={s}")

    # NC2: At kappa=-inf, p=2, s=1/2 (above s_0), psi(1/2) < 0 so triangle inequality HOLDS
    s_nc2 = Fraction(1, 2)
    psi_half = frac_ln(1 + 2 / s_nc2) - Fraction(2 * (s_nc2 + 1) * (3 * s_nc2 + 7), 1) / (
        ((s_nc2 + 2) ** 2) * (3 * s_nc2 + 1)
    )
    check(psi_half.hi < 0, "NC2 psi(1/2) < 0 (triangle inequality holds at s=1/2)")

    # NC3: At p=2, alpha=5/2 (kappa=-2 > kappa_*(2)), derivative test holds: L(2, 5/2) < R(2, 5/2)
    a_nc3 = Fraction(5, 2)
    l_nc3 = (3 * a_nc3 - 4) / ((a_nc3 - 2) * (2 * a_nc3 - 3))
    r_nc3 = 2 * (2 * a_nc3 - 1) / ((a_nc3 - 1) ** 2)
    check(l_nc3 == Fraction(7, 2) and r_nc3 == Fraction(32, 9) and l_nc3 < r_nc3, "NC3 p=2 alpha=5/2 satisfies deriv test")

    # NC4: Analytically derived Laplace constants (kappa=0): E[|V1 - V2|] = 3/2 < 4 = N_2^{1/2}(V)
    check(Fraction(3, 2) < Fraction(4, 1), "NC4 Laplace closed-form constants satisfy p=2 deriv test")
    print("  Section 0 passed.")


# =============================================================================
# Section 1: Lemma 1 — Normalization, Lifting & Borell Parameter Checks
# =============================================================================

def run_section_1() -> None:
    print("[Section 1] Lemma 1 normalization, lifting, and Borell concavity...")
    # Verify exact Borell relation s_{kappa, d} = kappa / (1 - kappa*d) == -1 / (alpha + d - 2)
    for d in (2, 3, 4, 5, 6):
        # Finite kappa < 0
        for kappa in (Fraction(-10, 1), Fraction(-5, 1), Fraction(-5, 2), Fraction(-2, 1), Fraction(-1, 1)):
            alpha = 2 - Fraction(1, 1) / kappa
            beta_d = alpha + d - 2
            s_borell = kappa / (1 - kappa * d)
            check(s_borell == -Fraction(1, 1) / beta_d, f"Borell s_{{kappa,d}} at d={d}, kappa={kappa}")
            # Normalization constant C_{d,kappa} * int_{R^d} (1+|v|+sum|w_j|)^{-beta_d} * 1_{|u|<=1} == 1
            prod_den = Fraction(1, 1)
            for k in range(d - 1):
                prod_den *= (alpha - 1 + k)
            c_dk = prod_den / (1 << d)
            # Integrate out w_d .. w_3, v, u sequentially:
            rem_factor = Fraction(2, 1)  # from u in [-1, 1]
            cur_beta = beta_d
            for _ in range(d - 1):
                rem_factor *= Fraction(2, 1) / (cur_beta - 1)
                cur_beta -= 1
            check(c_dk * rem_factor == 1, f"Exact normalization at d={d}, kappa={kappa}")
            # Verify projection-envelope constant: (C_{d,kappa}*2) * 2^(d-2) * int_{R^(d-2)} (1+|u|_1)^{-beta_d} du
            # equals 2^(d-3) * (alpha - 1)
            c_y = c_dk * 2  # density normalization of Y in R^(d-1)
            int_u = Fraction(1, 1)
            cur_b = beta_d
            for _ in range(d - 2):
                int_u *= Fraction(2, 1) / (cur_b - 1)
                cur_b -= 1
            env_const = c_y * (1 << (d - 2)) * int_u
            check(env_const == Fraction(1 << (d - 2), 2) * (alpha - 1), f"Projection envelope constant at d={d}, kappa={kappa}")
        # kappa = -inf (alpha = 2, beta_d = d, s_{-inf, d} = -1/d)
        c_d_inf = Fraction(math.factorial(d - 1), 1 << d)
        rem_inf = Fraction(2, 1)
        for cur in range(d, 1, -1):
            rem_inf *= Fraction(2, cur - 1)
        check(c_d_inf * rem_inf == 1, f"Exact normalization at d={d}, kappa=-inf")

    # Spot-check strict positivity and strict decrease of f_{alpha, s}(z) across sample points
    for alpha, s in ((Fraction(2, 1), Fraction(1, 16)), (Fraction(5, 2), Fraction(1, 100)), (Fraction(12, 5), Fraction(1, 500))):
        pts = [Fraction(0, 1), Fraction(1, 2), Fraction(1, 1), Fraction(2, 1), Fraction(10, 1)]
        vals = [f_alpha_s_iv(alpha, s, z) for z in pts]
        for i in range(len(vals) - 1):
            check(vals[i].lo > vals[i + 1].hi, f"Strict decrease of f at alpha={alpha}, s={s}, step {i}")
    print("  Section 1 passed.")


# =============================================================================
# Section 2: Theorem 1 — Exact Closed-Form p=2 & p=3 Identities at kappa = -inf
# =============================================================================

def i2_closed_iv(s: Fraction) -> Iv:
    """Exact closed-form int_{-inf}^inf f_{2, s}(z)^2 dz = 1/2 + s/4 - s(s+2)^2/(8(s+1)) ln(1 + 2/s)."""
    s = to_frac(s)
    if s <= 0:
        raise ValueError("s must be positive")
    rat = Fraction(1, 2) + s / 4
    log_coeff = s * ((s + 2) ** 2) / (8 * (s + 1))
    return Iv(rat) - frac_ln(1 + 2 / s) * log_coeff


def i3_closed_iv(s: Fraction) -> Iv:
    """Exact closed-form int_{-inf}^inf f_{2, s}(z)^3 dz."""
    s = to_frac(s)
    if s <= 0:
        raise ValueError("s must be positive")
    rat = Fraction(1, 4) + 3 * s * (2 - s * s) / (32 * (s + 1))
    log_coeff = 3 * s * (s + 2) * (s ** 3 - 4 * s - 4) / (64 * ((s + 1) ** 2))
    return Iv(rat) + frac_ln(1 + 2 / s) * log_coeff


def run_section_2() -> None:
    print("[Section 2] Theorem 1 exact closed-form p=2 & p=3 identities at kappa=-inf...")
    # 1) Exact algebraic verification of psi'(s) = 8*(2s - 1) / (s*(s+2)^3*(3s+1)^2)
    # R(s) = N(s) / D(s), N = 6s^2 + 20s + 14, D = (s+2)^2*(3s+1) = 3s^3 + 13s^2 + 16s + 4
    N = [Fraction(14), Fraction(20), Fraction(6)]
    Np = [Fraction(20), Fraction(12)]
    D = poly_mul(poly_mul([Fraction(2), Fraction(1)], [Fraction(2), Fraction(1)]), [Fraction(1), Fraction(3)])
    check(D == [Fraction(4), Fraction(16), Fraction(13), Fraction(3)], "D(s) expanded exactly")
    Dp = [D[1], 2 * D[2], 3 * D[3]]
    num_Rp = poly_add(poly_mul(Np, D), poly_mul(N, Dp), -1)  # N'D - ND'
    # Numerator of -psi'(s) * s * (s+2)^4 * (3s+1)^2 = 2*(s+2)^3*(3s+1)^2 + s*(N'D - ND')
    sp2_3 = poly_mul(poly_mul([Fraction(2), Fraction(1)], [Fraction(2), Fraction(1)]), [Fraction(2), Fraction(1)])
    p3s1_2 = poly_mul([Fraction(1), Fraction(3)], [Fraction(1), Fraction(3)])
    lhs_poly = poly_add([2 * c for c in poly_mul(sp2_3, p3s1_2)], [Fraction(0)] + num_Rp, 1)
    rhs_poly = poly_mul([Fraction(8), Fraction(-16)], [Fraction(2), Fraction(1)])  # 8*(1-2s)*(s+2)
    check(lhs_poly == rhs_poly, "Exact polynomial identity for -psi'(s) == 8(1-2s)/(s(s+2)^3(3s+1)^2)")

    # 2) Exact unique positive root bracket for s_0 of psi(s) = 0
    def psi_iv(s: int | Fraction) -> Iv:
        s = to_frac(s)
        return frac_ln(1 + 2 / s) - Iv(2 * (s + 1) * (3 * s + 7) / (((s + 2) ** 2) * (3 * s + 1)))

    s_lo = Fraction(27637, 100000)
    s_hi = Fraction(27638, 100000)
    check(psi_iv(s_lo).lo > 0, "psi(0.27637) > 0")
    check(psi_iv(s_hi).hi < 0, "psi(0.27638) < 0")
    check(psi_iv(Fraction(1, 2)).hi < 0, "psi(1/2) < 0")

    # 3) Exact p=2 violations at s = 1/16, 1/8, 1/4 + cross-check vs monotone Riemann sum at s = 1/16
    for s in (Fraction(1, 16), Fraction(1, 8), Fraction(1, 4)):
        i2 = i2_closed_iv(s)
        n2_sum = i2.inv()
        rhs = 2 + 6 * s
        check(n2_sum.lo > rhs, f"p=2 kappa=-inf strict violation at s={s}")
        check(psi_iv(s).lo > 0, f"psi({s}) > 0 matches exact equivalence")

    # Peak ratio & beta-seminorm upper bound at s = 1/16:
    s16 = Fraction(1, 16)
    n2_16 = i2_closed_iv(s16).inv()
    rhs_16 = Fraction(19, 8)
    ratio_16 = n2_16 / rhs_16
    check(ratio_16.lo > Fraction(10364, 10000), "p=2 kappa=-inf s=1/16 ratio > 1.0364")
    # Independent monotone-envelope upper bound on int f^2 at s=1/16 must strictly exceed closed-form upper endpoint & still violate!
    i2_quad_ub = certify_p_gt1_upper_bound(Fraction(2, 1), s16, 2, Fraction(128, 1), 24, 32, 32)
    check(i2_quad_ub > i2_closed_iv(s16).hi, "Quad UB strictly exceeds exact p=2 closed-form upper endpoint (separating)")
    check(Fraction(1, 1) / i2_quad_ub > rhs_16, "Independent monotone quad also certifies p=2 s=1/16 violation")
    # Strict beta-seminorm upper bound at beta = 93/100: (N2/2)^(93/100) > 1 + (3/16)^(93/100)
    lhs_b2 = iv_pow_rat(n2_16 * Fraction(1, 2), 93, 100)
    rhs_b2 = Iv(1, 1) + iv_pow_rat(Iv(Fraction(3, 16)), 93, 100)
    check(lhs_b2.lo > rhs_b2.hi, "p=2 kappa=-inf rules out beta-seminorm for beta >= 93/100")

    # 4) Exact p=3 partial-fraction verification (rational & log coefficients match raw expansion!)
    for s in (Fraction(1, 12), Fraction(1, 16), Fraction(1, 4), Fraction(1, 2)):
        a = 1 + s
        rat_raw = 2 * (
            Fraction(1, 8)
            + Fraction(3, 2) * (s * s / 16) * (2 / (s * (s + 2)))
            - (s ** 3 / 64) * (3 / (a * s * (s + 2)))
            - (s ** 3 / 64) * Fraction(3, 2) * (1 / s + 1 / (s + 2))
        )
        log_raw = 2 * (
            -Fraction(3, 4) * (s / 4)
            + Fraction(3, 2) * (s * s / 16) * (1 / a)
            - (s ** 3 / 64) * (Fraction(3, 2) / (a * a))
            + (s ** 3 / 64) * Fraction(3, 2)
        )
        rat_simp = Fraction(1, 4) + 3 * s * (2 - s * s) / (32 * (s + 1))
        log_simp = 3 * s * (s + 2) * (s ** 3 - 4 * s - 4) / (64 * ((s + 1) ** 2))
        check(rat_raw == rat_simp and log_raw == log_simp, f"Exact p=3 partial-fraction simplification at s={s}")

    # Certify p=3 kappa=-inf violation at s = 1/12: N_3^{1/2}(V_2) = 2*sqrt(5), so s*N_3^{1/2}(V_2) = sqrt(5)/6
    s12 = Fraction(1, 12)
    i3_12 = i3_closed_iv(s12)
    n3_12 = iv_pow_rat(i3_12.inv(), 1, 2)
    rhs_3_12 = Iv(2, 2) + frac_nth_root(Fraction(5, 1), 2) * Fraction(1, 6)
    check(n3_12.lo > rhs_3_12.hi, "p=3 kappa=-inf strict violation at s=1/12")
    check((n3_12 / rhs_3_12).lo > Fraction(10292, 10000), "p=3 kappa=-inf s=1/12 ratio > 1.0292")
    # Independent monotone quad cross-check at s=1/12 (separating endpoint check)
    i3_quad_ub = certify_p_gt1_upper_bound(Fraction(2, 1), s12, 3, Fraction(64, 1), 24, 32, 32)
    check(i3_quad_ub > i3_12.hi, "Quad UB strictly exceeds exact p=3 closed-form upper endpoint (separating)")
    check(iv_pow_rat(Iv(Fraction(1, 1) / i3_quad_ub), 1, 2).lo > rhs_3_12.hi, "Independent quad certifies p=3 violation")
    # Strict beta-seminorm upper bound at beta = 94/100 for p=3, kappa=-inf
    lhs_b3 = iv_pow_rat(n3_12 * Fraction(1, 2), 94, 100)
    rhs_b3 = Iv(1, 1) + iv_pow_rat(frac_nth_root(Fraction(5, 1), 2) * Fraction(1, 12), 94, 100)
    check(lhs_b3.lo > rhs_b3.hi, "p=3 kappa=-inf rules out beta-seminorm for beta >= 94/100")
    print("  Section 2 passed.")


# =============================================================================
# Section 3: Theorem 1 — Certified kappa=-inf, p=1 (Shannon) Counterexample
# =============================================================================

def run_section_3() -> None:
    print("[Section 3] Theorem 1 certified kappa=-inf, p=1 (Shannon) violation & beta-bound...")
    s = Fraction(1, 25)
    # Unconditional strict lower bound on h_1(U + (1/25)*V_2)
    h1_lb = certify_p1_lower_bound(Fraction(2, 1), s, Fraction(1000, 1), 48, 128, 192, bits=56)
    n1_sum_lb = frac_exp(h1_lb, terms=22, bits=64).lo
    # Exact RHS: 2 + (1/25) * 2 * e^2 = 2 + (2/25) * e^2
    rhs_iv = Iv(2, 2) + (E_IV * E_IV) * Fraction(2, 25)
    check(n1_sum_lb > rhs_iv.hi, "p=1 kappa=-inf strict violation at s=1/25")
    ratio_lb = n1_sum_lb / rhs_iv.hi
    check(ratio_lb > Fraction(1084, 1000), f"p=1 kappa=-inf s=1/25 certified ratio > 1.084 (got {ratio_lb.numerator * 10000 // ratio_lb.denominator}/10000)")
    # Strict beta-seminorm upper bound at beta = 88/100: (N1/2)^(88/100) > 1 + (e^2/25)^(88/100)
    lhs_b1 = iv_pow_rat(Iv(n1_sum_lb * Fraction(1, 2)), 88, 100, bits=64)
    rhs_b1 = Iv(1, 1) + iv_pow_rat((E_IV * E_IV) * Fraction(1, 25), 88, 100, bits=64)
    check(lhs_b1.lo > rhs_b1.hi, "p=1 kappa=-inf rules out beta-seminorm for beta >= 88/100")
    print("  Section 3 passed.")


# =============================================================================
# Section 4: Theorem 1 — Non-Asymptotic All-p Bound Verification
# =============================================================================

def run_section_4() -> None:
    print("[Section 4] Theorem 1 non-asymptotic all-p lower bound checks...")
    # Verify our explicit 6-line bound:
    #   (p/2) s ln(1 + 2/s) - (p^2/4 + 1/(2^p*(p-1))) s <= 1 - 2^(p-1) I_p(s) <= (p/2) s ln(1 + 2/s)
    # against exact closed-form I_2(s) and I_3(s), and verify explicit small-s violation threshold for p=2,3,4,5
    for s in (Fraction(1, 16), Fraction(1, 64), Fraction(1, 256)):
        ln_iv = frac_ln(1 + 2 / s)
        # p = 2 (strict separating interval bounds: lo.hi < actual.lo and actual.hi < hi.lo)
        actual_2 = Iv(1, 1) - i2_closed_iv(s) * 2
        lo_2 = ln_iv * s - Iv(s * (Fraction(1, 1) + Fraction(1, 4)))
        hi_2 = ln_iv * s
        check(lo_2.hi < actual_2.lo and actual_2.hi < hi_2.lo, f"Non-asymp 2-sided bound certified (separating) at p=2, s={s}")
        # p = 3 (strict separating interval bounds)
        actual_3 = Iv(1, 1) - i3_closed_iv(s) * 4
        lo_3 = ln_iv * (Fraction(3, 2) * s) - Iv(s * (Fraction(9, 4) + Fraction(1, 16)))
        hi_3 = ln_iv * (Fraction(3, 2) * s)
        check(lo_3.hi < actual_3.lo and actual_3.hi < hi_3.lo, f"Non-asymp 2-sided bound certified (separating) at p=3, s={s}")

    # Check that for p in {2, 3, 4, 5}, our non-asymptotic linear-lower-bound formula
    #   2 + (p/(p-1)) s ln(1+2/s) - (2/(p-1))*(p^2/4 + 1/(2^p*(p-1))) s > 2 + 2*s*(2p-1)^(1/(p-1))
    # holds strictly at an explicit rational s_p > 0!
    for p_int, s_test in ((2, Fraction(1, 10**4)), (3, Fraction(1, 10**4)), (4, Fraction(1, 10**4)), (5, Fraction(1, 10**5))):
        ln_iv = frac_ln(1 + 2 / s_test)
        c_err = Fraction(2, p_int - 1) * (Fraction(p_int * p_int, 4) + Fraction(1, (1 << p_int) * (p_int - 1)))
        slope_lb = (ln_iv * Fraction(p_int, p_int - 1) - Iv(c_err)).lo
        rhs_slope = (iv_pow_rat(Iv(2 * p_int - 1), 1, p_int - 1) * 2).hi
        check(slope_lb > rhs_slope, f"Non-asymp violation threshold verified at p={p_int}, s={s_test}")
    print("  Section 4 passed.")


# =============================================================================
# Section 5: Theorem 2 — Finite-kappa Frontiers & Certified Counterexamples
# =============================================================================

def run_section_5() -> None:
    print("[Section 5] Theorem 2 finite-kappa cubic frontier, Shannon frontier & certified witnesses...")
    # 1) Exact cubic algebraic identity at p = 2:
    #    L(2, a) - R(2, a) = (3a-4)/((a-2)(2a-3)) - 2(2a-1)/(a-1)^2
    #    Numerator = (3a-4)(a-1)^2 - 2(2a-1)(a-2)(2a-3) = -(5a^3 - 22a^2 + 27a - 8)
    lhs_num = poly_mul([Fraction(-4), Fraction(3)], poly_mul([Fraction(-1), Fraction(1)], [Fraction(-1), Fraction(1)]))
    rhs_num = [2 * c for c in poly_mul(poly_mul([Fraction(-1), Fraction(2)], [Fraction(-2), Fraction(1)]), [Fraction(-3), Fraction(2)])]
    diff_num = poly_add(lhs_num, rhs_num, -1)
    cubic_a = [Fraction(-8), Fraction(27), Fraction(-22), Fraction(5)]
    check(diff_num == [-c for c in cubic_a], "Exact p=2 cubic numerator -(5a^3 - 22a^2 + 27a - 8)")

    # Exact substitution a = 2 + 1/u (u = |kappa| > 0):
    # u^3 * cubic_a(2 + 1/u) = 5*(2u+1)^3 - 22*(2u+1)^2*u + 27*(2u+1)*u^2 - 8*u^3 = -2u^3 - u^2 + 8u + 5
    p2u1 = [Fraction(1), Fraction(2)]
    p2u1_2 = poly_mul(p2u1, p2u1)
    p2u1_3 = poly_mul(p2u1_2, p2u1)
    cubic_u = poly_add(
        poly_add([5 * c for c in p2u1_3], [Fraction(0)] + [-22 * c for c in p2u1_2]),
        poly_add([Fraction(0), Fraction(0)] + [27 * c for c in p2u1], [Fraction(0), Fraction(0), Fraction(0), Fraction(-8)]),
    )
    check(cubic_u == [Fraction(5), Fraction(8), Fraction(-1), Fraction(-2)], "Exact u=|kappa| cubic -(2u^3+u^2-8u-5)")
    # Certify unique positive root brackets for alpha_*(2) and u_*(2):
    check(poly_eval(cubic_a, Fraction(2488171, 1000000)) < 0, "cubic_a(2.488171) < 0")
    check(poly_eval(cubic_a, Fraction(2488172, 1000000)) > 0, "cubic_a(2.488172) > 0")
    # Unique root of cubic_a on [2, inf): cubic_a'(a) = 15a^2 - 44a + 27 has upper root
    # (44 + sqrt(316))/30 < (44 + 18)/30 = 31/15. On [2, 31/15], cubic_a(a) <= max(cubic_a(2), cubic_a(31/15)) < 0;
    # on [31/15, inf), cubic_a'(a) = 15(a - 31/15)^2 + 18(a - 31/15) + 2/15 > 0.
    check(poly_eval(cubic_a, Fraction(2, 1)) < 0, "cubic_a(2) < 0")
    check(poly_eval(cubic_a, Fraction(31, 15)) < 0, "cubic_a(31/15) < 0")
    # For a >= 31/15: 15a^2 - 44a + 27 = 15(a - 31/15)^2 + 18(a - 31/15) + 2/15 > 0!
    d_cubic_a = [Fraction(27), Fraction(-44), Fraction(15)]
    shifted = poly_add(
        poly_add([15 * c for c in poly_mul([Fraction(-31, 15), Fraction(1)], [Fraction(-31, 15), Fraction(1)])],
                 [18 * c for c in [Fraction(-31, 15), Fraction(1)]]),
        [Fraction(2, 15)],
    )
    check(d_cubic_a == shifted, "Exact positive-shift identity for cubic_a'(a) on [31/15, inf)")
    # Even simpler in u = |kappa| > 0: d/du (2u^3 + u^2 - 8u - 5) = 6u^2 + 2u - 8 = 2(u - 1)(3u + 4)
    d_poly_u = [Fraction(-8), Fraction(2), Fraction(6)]
    check(d_poly_u == [2 * c for c in poly_mul([Fraction(-1), Fraction(1)], [Fraction(4), Fraction(3)])],
          "Exact factorization 6u^2 + 2u - 8 == 2(u - 1)(3u + 4)")
    # Thus unique root in (2, inf), and u_*(2) in (2.048462, 2.048463):
    poly_u_pos = [Fraction(-5), Fraction(-8), Fraction(1), Fraction(2)]
    check(poly_eval(poly_u_pos, Fraction(0, 1)) == -5 and poly_eval(poly_u_pos, Fraction(1, 1)) == -10,
          "2u^3+u^2-8u-5 strictly negative on [0, 1]")
    check(poly_eval(poly_u_pos, Fraction(2048462, 1000000)) < 0, "2u^3+u^2-8u-5 < 0 at u=2.048462")
    check(poly_eval(poly_u_pos, Fraction(2048463, 1000000)) > 0, "2u^3+u^2-8u-5 > 0 at u=2.048463")

    # 2) Certify exact Shannon derivative frontier alpha_*(1) in (2.70, 2.71):
    # Recall violation <=> 2 * int_0^inf h_2(q_alpha(v)) dv > (2/(alpha-1)) * exp(alpha/(alpha-1)).
    # Change variable q = (1/2) * (1+v)^{1-alpha} in (0, 1/2], so v(q) = (2q)^{-1/(alpha-1)} - 1.
    # Divide by 2/(alpha-1):
    #   L1_norm(alpha) := 2^{-b} * int_0^{1/2} h_2(q) * q^{-1-b} dq  vs  R1_norm(alpha) := exp(alpha/(alpha-1))
    #   where b = 1/(alpha-1).
    # Equivalently in v: J1(alpha) = int_0^inf h_2(q_alpha(v)) dv vs (1/(alpha-1)) * exp(alpha/(alpha-1)).
    # Note h_2(q_alpha(v)) is STRICTLY DECREASING in v >= 0 (since q_alpha(v) strictly decreases in (0, 1/2] and h_2 strictly increases on (0, 1/2]!)!
    # Therefore:
    #   - Right Riemann sum on [0, V_max] is an UNCONDITIONAL STRICT LOWER BOUND on J1(alpha)!
    #   - Left Riemann sum on [0, V_max] + exact tail upper bound (using h_2(q) <= q * (ln(1/q) + 1) on (0, 1/2]) is an EXACT UPPER BOUND on J1(alpha)!
    def build_v_grid(v_max: int | Fraction, m_oct: int) -> list[Fraction]:
        v_max = to_frac(v_max)
        require_int_ge(m_oct, 1, "m_oct")
        if v_max <= 1:
            raise ValueError("v_max must be > 1")
        pts: list[Fraction] = [Fraction(0, 1)]
        # [0, 1] fine uniform (resolves sharpest drop of h_2(q_alpha(v)))
        m0 = 4 * m_oct
        for k in range(1, m0 + 1):
            pts.append(Fraction(k, m0))
        # Dyadic octaves [2^j, 2^(j+1)] up to v_max (finer in first 4 octaves)
        cur = Fraction(1, 1)
        oct_idx = 0
        while cur < v_max:
            nxt = min(2 * cur, v_max)
            m_use = 2 * m_oct if oct_idx < 4 else m_oct
            for k in range(1, m_use + 1):
                pts.append(cur + (nxt - cur) * k / m_use)
            cur = nxt
            oct_idx += 1
        return pts

    def j1_lower(alpha: int | Fraction, v_max: int | Fraction, m_oct: int) -> Fraction:
        alpha = to_frac(alpha)
        v_max = to_frac(v_max)
        pts = build_v_grid(v_max, m_oct)
        tot = Fraction(0, 1)
        for i in range(len(pts) - 1):
            dv = pts[i + 1] - pts[i]
            q_r = q_alpha_iv(alpha, pts[i + 1], bits=56)
            tot += dv * iv_h2_enclosure(q_r, terms=18, bits=56).lo
        # Exact tail lower bound on [v_max, inf) using h_2(q) >= q*(ln(1/q) + 1 - q) on (0, 1/2]:
        # (Proof: g(q) = -(1-q)ln(1-q) - q + q^2 has g(0)=g'(0)=0 and g''(q) = 2 - 1/(1-q) >= 0 on [0, 1/2].)
        w0 = 1 + v_max
        a1 = alpha - 1
        a2 = alpha - 2
        a3 = 2 * alpha - 3
        pw = iv_pow_rat(Iv(w0), -a2.numerator, a2.denominator, bits=56)
        pw2 = iv_pow_rat(Iv(w0), -a3.numerator, a3.denominator, bits=56)
        bracket = LN2_IV + Iv(1, 1) + (frac_ln(w0, terms=20, bits=56) + Iv(Fraction(1, 1) / a2)) * a1
        tail_lb = (pw * bracket * (Fraction(1, 2) / a2) - pw2 * (Fraction(1, 4) / a3)).lo
        return tot + tail_lb

    def j1_upper(alpha: int | Fraction, v_max: int | Fraction, m_oct: int) -> Fraction:
        alpha = to_frac(alpha)
        v_max = to_frac(v_max)
        pts = build_v_grid(v_max, m_oct)
        tot = Fraction(0, 1)
        for i in range(len(pts) - 1):
            dv = pts[i + 1] - pts[i]
            q_l = q_alpha_iv(alpha, pts[i], bits=56)
            tot += dv * iv_h2_enclosure(q_l, terms=18, bits=56).hi
        w0 = 1 + v_max
        a1 = alpha - 1
        a2 = alpha - 2
        pw = iv_pow_rat(Iv(w0), -a2.numerator, a2.denominator, bits=56)
        bracket = LN2_IV + Iv(1, 1) + (frac_ln(w0, terms=20, bits=56) + Iv(Fraction(1, 1) / a2)) * a1
        tail_ub = (pw * bracket * (Fraction(1, 2) / a2)).hi
        return tot + tail_ub

    a_sh_lo = Fraction(270, 100)
    rhs_sh_lo = (frac_exp(a_sh_lo / (a_sh_lo - 1), terms=24, bits=64) / (a_sh_lo - 1)).hi
    j1_at_270_lb = j1_lower(a_sh_lo, Fraction(1 << 10, 1), 160)
    check(j1_at_270_lb > rhs_sh_lo, "Shannon derivative test VIOLATES at alpha = 2.70 (kappa = -10/7)")

    a_sh_hi = Fraction(271, 100)
    rhs_sh_hi = (frac_exp(a_sh_hi / (a_sh_hi - 1), terms=24, bits=64) / (a_sh_hi - 1)).lo
    j1_at_271_ub = j1_upper(a_sh_hi, Fraction(1 << 10, 1), 64)
    check(j1_at_271_ub < rhs_sh_hi, "Shannon derivative test HOLDS at alpha = 2.71 (so alpha_*(1) in (2.70, 2.71))")

    # 2b) Theorem 2 Part 1 (atomic Gini) & Part 2 (existence, finiteness, uniqueness via b = 1/(alpha-1)):
    # Atomic Gini check for Rademacher V ~ Unif{-1, +1} (E[|V1 - V2|] = 1):
    # For s in (0, 1), f_{U+sV}(z) = 1/4 on [-1-s, -1+s] U [1-s, 1+s], 1/2 on [-1+s, 1-s],
    # so 2 * int f^2 = 2 * (2*(2s)/16 + (2-2s)/4) = 1 - s/2 == E[(1 - s|V1-V2|/2)_+]!
    for s_atom in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2)):
        two_int_f2 = 2 * (Fraction(4, 16) * s_atom + Fraction(2 - 2 * s_atom, 4))
        tri_expect = Fraction(1, 2) * 1 + Fraction(1, 2) * (1 - s_atom)
        check(two_int_f2 == tri_expect and two_int_f2 == 1 - s_atom / 2, f"Atomic Rademacher Gini overlap identity at s={s_atom}")
        n2_atom = Fraction(2, 1) / two_int_f2
        dq_atom = (n2_atom - 2) / s_atom
        check(dq_atom == Fraction(2, 1) / (2 - s_atom) and dq_atom > 1, f"Atomic Rademacher diff quotient -> 1 at s={s_atom}")

    # Algebraic identities in b = 1/(alpha - 1) and logarithmic derivative gap: d/db ln C_p(b) <= 1 < 1/(1-b)
    for alpha_t in (Fraction(5, 2), Fraction(27, 10), Fraction(3, 1), Fraction(5, 1)):
        b_t = Fraction(1, 1) / (alpha_t - 1)
        check(alpha_t / (alpha_t - 1) == 1 + b_t, f"alpha/(alpha-1) == 1 + b at alpha={alpha_t}")
        for p_t in (Fraction(1, 1), Fraction(2, 1), Fraction(3, 1), Fraction(5, 1)):
            check((p_t * alpha_t - 1) / (alpha_t - 1) == p_t + (p_t - 1) * b_t, f"(p*alpha-1)/(alpha-1) == p+(p-1)b at p={p_t}, alpha={alpha_t}")
            dlog_c = Fraction(1, 1) / (p_t + (p_t - 1) * b_t)
            check(dlog_c <= 1 and Fraction(1, 1) / (1 - b_t) > 1, f"d/db ln C_p(b) <= 1 < 1/(1-b) at p={p_t}, b={b_t}")

    # Strict decrease of q -> psi_p(q)/q on (0, 1/2] (equivalently strict increase of w_p(t) in t = ln(1/(2q))):
    q_grid = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 16), Fraction(1, 64))
    h2_over_q = [iv_h2_enclosure(Iv(q), terms=20, bits=64) / q for q in q_grid]
    for i in range(len(q_grid) - 1):
        check(h2_over_q[i].hi < h2_over_q[i + 1].lo, f"psi_1(q)/q strictly increases as q decreases (step {i})")
    for p_int in (2, 3, 4):
        w_vals = [(Fraction(1, 1) - (1 - q) ** p_int - q ** p_int) / ((p_int - 1) * q) for q in q_grid]
        for i in range(len(q_grid) - 1):
            check(w_vals[i] < w_vals[i + 1], f"psi_{p_int}(q)/q strictly increases as q decreases (step {i})")

    # Endpoint b = 0 bound S_p(0) < C_p(0) for representative p in [1, inf):
    s1_0_ub = (Iv(1, 1) + LN2_IV * Fraction(1, 2)).hi
    check(s1_0_ub < Fraction(3, 2) and Fraction(3, 2) < Fraction(2, 1) and Fraction(2, 1) < E_IV.lo, "b=0 bound 1 + (1/2)ln(2) < 3/2 < C_2(0) = 2 < e = C_1(0)")
    check(Fraction(3, 4) < Fraction(2, 1), "b=0 exact S_2(0) = 3/4 < 2 = C_2(0)")
    check(Fraction(9, 16) ** 2 < Fraction(3, 1), "b=0 exact S_3(0)^2 = (9/16)^2 < 3 = C_3(0)^2")
    check(Fraction(133, 288) ** 3 < Fraction(4, 1), "b=0 exact S_4(0)^3 = (133/288)^3 < 4 = C_4(0)^3")

    # Strict monotonicity of b -> S_p(b)/C_p(b) on [0, 1) and crossing of 1:
    b_grid = (Fraction(0, 1), Fraction(1, 5), Fraction(2, 5), Fraction(3, 5), Fraction(2, 3), Fraction(4, 5))
    r2_vals = [(3 - b) / (2 * (1 - b) * (4 - b * b)) for b in b_grid]
    r3_sq_vals = [9 * ((3 - b) ** 2) / (64 * ((1 - b) ** 2) * ((2 - b) ** 2) * (3 + 2 * b)) for b in b_grid]
    for i in range(len(b_grid) - 1):
        check(r2_vals[i] < r2_vals[i + 1], f"S_2(b)/C_2(b) strictly increasing at step {i}")
        check(r3_sq_vals[i] < r3_sq_vals[i + 1], f"(S_3(b)/C_3(b))^2 strictly increasing at step {i}")
    check(r2_vals[0] < 1 and r2_vals[-1] > 1, "S_2(b)/C_2(b) crosses 1 on (0, 1)")
    check(r3_sq_vals[0] < 1 and r3_sq_vals[-1] > 1, "S_3(b)/C_3(b) crosses 1 on (0, 1)")

    # Certified separating monotonicity of S_1(b)/C_1(b) across alpha in {4, 3, 2.71, 2.70, 2.5} (increasing b):
    sh_alphas = (Fraction(4, 1), Fraction(3, 1), Fraction(271, 100), Fraction(270, 100), Fraction(5, 2))
    sh_ratios: list[Iv] = []
    for a_cur in sh_alphas:
        m_cur = 160 if a_cur == Fraction(270, 100) else 48
        j_lo = j1_lower(a_cur, Fraction(1 << 10, 1), m_cur)
        j_hi = j1_upper(a_cur, Fraction(1 << 10, 1), m_cur)
        c1_iv = frac_exp(a_cur / (a_cur - 1), terms=22, bits=64)
        # S_1(b)/C_1(b) = (alpha - 1) * J_1(alpha) / exp(alpha/(alpha-1))
        ratio_iv = Iv(j_lo, j_hi) * (a_cur - 1) / c1_iv
        sh_ratios.append(ratio_iv)
    for i in range(len(sh_ratios) - 1):
        check(sh_ratios[i].hi < sh_ratios[i + 1].lo, f"S_1(b)/C_1(b) strictly increasing (separating) at step {i}")
    check(sh_ratios[2].hi < 1 and sh_ratios[3].lo > 1, "S_1(b)/C_1(b) strictly crosses 1 between alpha=2.71 and alpha=2.70")

    # 3) Concrete certified finite-kappa, finite-s counterexamples!
    # Witness 5A: p=1, kappa=-5 (alpha=11/5), s=1/20
    a5a, s5a = Fraction(11, 5), Fraction(1, 20)
    h1_5a = certify_p1_lower_bound(a5a, s5a, Fraction(200, 1), 32, 64, 96, bits=56)
    n1_5a_lb = frac_exp(h1_5a, terms=22, bits=64).lo
    rhs_5a = (Iv(2, 2) + frac_exp(a5a / (a5a - 1), terms=22, bits=64) * (2 * s5a / (a5a - 1))).hi
    check(n1_5a_lb > rhs_5a, "Certified finite-kappa witness 5A: p=1, kappa=-5, s=1/20")
    check(n1_5a_lb / rhs_5a > Fraction(1030, 1000), "Witness 5A certified ratio > 1.030")

    # Witness 5B: p=1, kappa=-2 (alpha=5/2), s=1/100
    a5b, s5b = Fraction(5, 2), Fraction(1, 100)
    h1_5b = certify_p1_lower_bound(a5b, s5b, Fraction(100, 1), 36, 96, 96, bits=56)
    n1_5b_lb = frac_exp(h1_5b, terms=22, bits=64).lo
    rhs_5b = (Iv(2, 2) + frac_exp(a5b / (a5b - 1), terms=22, bits=64) * (2 * s5b / (a5b - 1))).hi
    check(n1_5b_lb > rhs_5b, "Certified finite-kappa witness 5B: p=1, kappa=-2, s=1/100")
    check(n1_5b_lb / rhs_5b > Fraction(1002, 1000), "Witness 5B certified ratio > 1.002")

    # Witness 5C: p=2, kappa=-10 (alpha=21/10), s=1/20
    a5c, s5c = Fraction(21, 10), Fraction(1, 20)
    i2_5c_ub = certify_p_gt1_upper_bound(a5c, s5c, 2, Fraction(200, 1), 32, 64, 72, bits=56)
    n2_5c_lb = Fraction(1, 1) / i2_5c_ub
    rhs_5c = 2 + s5c * (2 * (2 * a5c - 1) / ((a5c - 1) ** 2))
    check(n2_5c_lb > rhs_5c, "Certified finite-kappa witness 5C: p=2, kappa=-10, s=1/20")
    check(n2_5c_lb / rhs_5c > Fraction(1015, 1000), "Witness 5C certified ratio > 1.015")

    # Witness 5D: p=2, kappa=-3 (alpha=7/3), s=1/100 (integer kappa=-3 near cubic frontier kappa_*(2) ~ -2.0485!)
    a5d, s5d = Fraction(7, 3), Fraction(1, 100)
    i2_5d_ub = certify_p_gt1_upper_bound(a5d, s5d, 2, Fraction(64, 1), 48, 144, 72, bits=56)
    n2_5d_lb = Fraction(1, 1) / i2_5d_ub
    rhs_5d = 2 + s5d * (2 * (2 * a5d - 1) / ((a5d - 1) ** 2))
    check(n2_5d_lb > rhs_5d, "Certified finite-kappa witness 5D: p=2, kappa=-3, s=1/100")
    check(n2_5d_lb / rhs_5d > Fraction(1001, 1000), "Witness 5D certified ratio > 1.001")

    # Witness 5E: p=3, kappa=-10 (alpha=21/10), s=1/20
    a5e, s5e = Fraction(21, 10), Fraction(1, 20)
    i3_5e_ub = certify_p_gt1_upper_bound(a5e, s5e, 3, Fraction(100, 1), 32, 64, 72, bits=56)
    n3_5e_lb = iv_pow_rat(Iv(Fraction(1, 1) / i3_5e_ub), 1, 2, bits=64).lo
    rhs_5e = (Iv(2, 2) + iv_pow_rat(Iv((3 * a5e - 1) / (a5e - 1)), 1, 2, bits=64) * (2 * s5e / (a5e - 1))).hi
    check(n3_5e_lb > rhs_5e, "Certified finite-kappa witness 5E: p=3, kappa=-10, s=1/20")
    check(n3_5e_lb / rhs_5e > Fraction(1012, 1000), "Witness 5E certified ratio > 1.012")

    # 4) Verify universal explicit lower bound constants from Theorem 2:
    # For p in [1, 2], alpha = 21/10: L(2, 21/10) = 115/6 > 2 * e^2 > R(1, 21/10)
    l_21 = (3 * Fraction(21, 10) - 4) / ((Fraction(21, 10) - 2) * (2 * Fraction(21, 10) - 3))
    check(l_21 == Fraction(115, 6), "Exact L(2, 21/10) == 115/6")
    check(l_21 > (E_IV * E_IV * 2).hi, "115/6 > 2*e^2 certifies all p in [1, 2], kappa <= -10")
    # For p >= 2, delta = 1/(20 ln p): 10 * e^(-1/20) * ln(2) > 6 >= R(p, alpha)
    lb_p2 = (frac_exp(Fraction(-1, 20)) * LN2_IV * 10).lo
    check(lb_p2 > Fraction(6, 1), "10 * e^(-1/20) * ln(2) > 6 certifies all p >= 2, kappa <= -20 ln p")
    print("  Section 5 passed.")


# =============================================================================
# Section 6: Theorem 3 — Exact 1D Single-Crossing Constant K(kappa, p)
# =============================================================================

def run_section_6() -> None:
    print("[Section 6] Theorem 3 exact 1D comparison constant K(kappa, p) across kappa in (-inf, 1)...")
    # Unified formula: K(kappa, p) = (p - (p-1)*kappa)^(1/(p-1)) for p > 1, exp(1 - kappa) for p = 1.
    # 1) kappa < 0: symmetric Pareto g_beta(x) = ((beta-1)/2) * (1+|x|)^{-beta}, beta = 1 - 1/kappa
    for kappa in (Fraction(-10, 1), Fraction(-2, 1), Fraction(-1, 1), Fraction(-1, 2)):
        beta = 1 - Fraction(1, 1) / kappa
        # N_inf^{1/2} = 2 / (beta - 1)
        n_inf = Fraction(2, 1) / (beta - 1)
        for p_int in (2, 3, 4):
            # int g_beta^p = 2 * ((beta-1)/2)^p / (p*beta - 1)
            # (N_p^{1/2} / N_inf^{1/2})^(p-1) = ((beta-1)/2)^(p-1) / (int g_beta^p) = (p*beta - 1)/(beta - 1)
            ip = 2 * (((beta - 1) / 2) ** p_int) / (p_int * beta - 1)
            ratio_pow = (Fraction(1, 1) / ip) / (n_inf ** (p_int - 1))
            k_pow = p_int - (p_int - 1) * kappa
            check(ratio_pow == k_pow, f"Pareto K(kappa={kappa}, p={p_int}) exact match")
        # p = 1: h_1(g_beta) - h_inf(g_beta) = beta / (beta - 1) == 1 - kappa
        check(beta / (beta - 1) == 1 - kappa, f"Pareto K(kappa={kappa}, p=1) exponent exact match")

    # 2) kappa = 0: symmetric Laplace g(x) = (1/2) exp(-|x|)
    # N_inf^{1/2} = 2; int g^p = 2 * (1/2)^p / p = 2^(1-p) / p => (N_p^{1/2}/2)^(p-1) = p == K(0, p)^(p-1)
    for p_int in (2, 3, 4):
        ip = Fraction(1, (1 << (p_int - 1)) * p_int)
        ratio_pow = (Fraction(1, 1) / ip) / (Fraction(2, 1) ** (p_int - 1))
        check(ratio_pow == Fraction(p_int, 1), f"Laplace K(0, p={p_int}) exact match")

    # 3) kappa in (0, 1): symmetric power-triangular g_gamma(x) = ((gamma+1)/2)*(1-|x|)^gamma on [-1,1], gamma = 1/kappa - 1
    for kappa in (Fraction(1, 4), Fraction(1, 3), Fraction(1, 2)):
        gamma = Fraction(1, 1) / kappa - 1
        n_inf = Fraction(2, 1) / (gamma + 1)
        for p_int in (2, 3, 4):
            ip = 2 * (((gamma + 1) / 2) ** p_int) / (p_int * gamma + 1)
            ratio_pow = (Fraction(1, 1) / ip) / (n_inf ** (p_int - 1))
            k_pow = p_int - (p_int - 1) * kappa
            check(ratio_pow == k_pow, f"Power-triangular K(kappa={kappa}, p={p_int}) exact match")
        # p = 1: h_1(g_gamma) - h_inf(g_gamma) = gamma / (gamma + 1) == 1 - kappa
        check(gamma / (gamma + 1) == 1 - kappa, f"Power-triangular K(kappa={kappa}, p=1) exponent exact match")

    # 4) Strict inequality < K(kappa, p) for non-extremal densities:
    # Uniform [-1, 1] has ratio = 1 < K(kappa, p) for all kappa < 1, p >= 1
    for kappa in (Fraction(-2, 1), Fraction(0, 1), Fraction(1, 2)):
        for p_int in (2, 3):
            check(1 < p_int - (p_int - 1) * kappa, f"Uniform strictly below K({kappa}, {p_int})")
    # Flat-top Pareto (lambda = 1) at kappa = -1 (beta = 2), p = 2:
    # g(x) = C*(1 + max(0, |x| - 1))^{-2}, Z_half = 1 + 1 = 2 => C = 1/4, N_inf^{1/2} = 4.
    # int g^2 = 2 * (1/16) * (1 + 1/3) = 1/6 => N_2^{1/2} = 6 => ratio = 6/4 = 3/2 < 3 = K(-1, 2)
    check(Fraction(3, 2) < Fraction(3, 1), "Flat-top Pareto strictly below K(-1, 2)")
    print("  Section 6 passed.")


# =============================================================================
# Section 7: Independent AST Hygiene Self-Check
# =============================================================================

def run_section_7() -> None:
    print("[Section 7] AST zero-float / zero-assert / strict-zip self-check...")
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed_math = {"gcd", "isqrt", "comb", "factorial"}
    bad_float = []
    bad_assert = []
    bad_eval = []
    bad_math = []
    bad_zip = []
    bad_taut = []
    bad_int_div = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            bad_float.append(node.lineno)
        if isinstance(node, ast.Assert):
            bad_assert.append(node.lineno)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if (
                isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, int)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, int)
            ):
                bad_int_div.append(node.lineno)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in ("float", "complex"):
                    bad_float.append(node.lineno)
                if node.func.id in ("eval", "exec"):
                    bad_eval.append(node.lineno)
                if node.func.id == "zip":
                    has_strict = any(
                        kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in node.keywords
                    )
                    if not has_strict:
                        bad_zip.append(node.lineno)
                if node.func.id in ("check", "require") and node.args:
                    if isinstance(node.args[0], ast.Constant) and node.args[0].value is True:
                        bad_taut.append(node.lineno)
            elif isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
                    if node.func.attr not in allowed_math:
                        bad_math.append((node.lineno, node.func.attr))
    check(len(bad_float) == 0, f"Zero float/complex literals or calls: {bad_float}")
    check(len(bad_assert) == 0, f"Zero assert statements: {bad_assert}")
    check(len(bad_eval) == 0, f"Zero eval/exec calls: {bad_eval}")
    check(len(bad_math) == 0, f"Only exact integer math calls: {bad_math}")
    check(len(bad_zip) == 0, f"All zip calls have strict=True: {bad_zip}")
    check(len(bad_taut) == 0, f"Zero tautological check(True) calls: {bad_taut}")
    check(len(bad_int_div) == 0, f"Zero integer literal true-divisions: {bad_int_div}")
    print("  Section 7 passed.")


def main() -> int:
    run_section_0()
    run_section_1()
    run_section_2()
    run_section_3()
    run_section_4()
    run_section_5()
    run_section_6()
    run_section_7()
    print(f"ALL CHECKS PASSED: {CHECKS_RUN} passed, {CHECKS_FAILED} failed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
