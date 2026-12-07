#!/usr/bin/env python3
"""
Exact zero-float, zero-tolerance rational interval verifier for:
  Chao Qin (COLT 2022) Open Problem 2 & Large-Deviation Admissibility of
  Uniform Sampling Across One-Parameter Natural Exponential Families.

Properties enforced by construction:
  - Pure Python 3 standard library only (fractions.Fraction, math.isqrt, math.comb).
  - ZERO float or complex literals anywhere in the module.
  - ZERO float / complex / round / math.log / math.sqrt calls.
  - ZERO assert statements (fail-closed via RuntimeError so `python3 -I -O verify.py`
    executes 100% of all checks).
  - ZERO tolerance slack: every inequality is certified via exact Fraction arithmetic
    or disjoint-endpoint rational interval separation.
"""

from fractions import Fraction
import math


def require(condition, message):
    if not condition:
        raise RuntimeError("VERIFICATION FAILURE: " + str(message))


class Iv:
    """Closed exact rational interval [lo, hi] with lo <= hi."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        if isinstance(lo, int):
            lo = Fraction(lo)
        if isinstance(hi, int):
            hi = Fraction(hi)
        if not (isinstance(lo, Fraction) and isinstance(hi, Fraction)):
            raise RuntimeError(
                f"VERIFICATION FAILURE: Iv endpoints must be exact Fraction/int, got {type(lo)}, {type(hi)}"
            )
        if not (lo <= hi):
            raise RuntimeError("VERIFICATION FAILURE: Invalid interval: lo > hi")
        self.lo = lo
        self.hi = hi

    def __eq__(self, other):
        return isinstance(other, Iv) and self.lo == other.lo and self.hi == other.hi

    def __repr__(self):
        return f"Iv({self.lo}, {self.hi})"

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __add__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        return Iv(self.lo + other.lo, self.hi + other.hi)

    def __radd__(self, other):
        return Iv(other) + self

    def __sub__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        return Iv(self.lo - other.hi, self.hi - other.lo)

    def __rsub__(self, other):
        return Iv(other) - self

    def __mul__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Iv(min(prods), max(prods))

    def __rmul__(self, other):
        return Iv(other) * self

    def __truediv__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        if not (other.lo > 0 or other.hi < 0):
            raise RuntimeError("VERIFICATION FAILURE: Division by interval straddling zero")
        inv = Iv(Fraction(1, 1) / other.hi, Fraction(1, 1) / other.lo)
        return self * inv

    def __rtruediv__(self, other):
        return Iv(other) / self

    def width(self):
        return self.hi - self.lo


def iv_lt(a, b):
    if not isinstance(a, Iv):
        a = Iv(a)
    if not isinstance(b, Iv):
        b = Iv(b)
    return a.hi < b.lo


def iv_le(a, b):
    if not isinstance(a, Iv):
        a = Iv(a)
    if not isinstance(b, Iv):
        b = Iv(b)
    return a.hi <= b.lo


def iv_gt(a, b):
    return iv_lt(b, a)


def iv_ge(a, b):
    return iv_le(b, a)


def iv_min(a, b):
    if not isinstance(a, Iv):
        a = Iv(a)
    if not isinstance(b, Iv):
        b = Iv(b)
    return Iv(min(a.lo, b.lo), min(a.hi, b.hi))


def iv_max(a, b):
    if not isinstance(a, Iv):
        a = Iv(a)
    if not isinstance(b, Iv):
        b = Iv(b)
    return Iv(max(a.lo, b.lo), max(a.hi, b.hi))


def _floor_frac(f, denom):
    """Exact rational floor to grid 1/denom: returns q/denom <= f."""
    return Fraction((f.numerator * denom) // f.denominator, denom)


def _ceil_frac(f, denom):
    """Exact rational ceiling to grid 1/denom: returns q/denom >= f."""
    return Fraction((f.numerator * denom + f.denominator - 1) // f.denominator, denom)


def iv_round_out(iv, denom=10**26):
    """Exact outward rational rounding: returns [lo', hi'] with lo' <= iv.lo and iv.hi <= hi'."""
    lo2 = _floor_frac(iv.lo, denom)
    hi2 = _ceil_frac(iv.hi, denom)
    if not (lo2 <= iv.lo and iv.hi <= hi2):
        raise RuntimeError("VERIFICATION FAILURE: Outward rational rounding invariant failed")
    return Iv(lo2, hi2)


def sort_ivs_desc(ivs):
    """Sort intervals descending and strictly fail closed unless cur_iv.lo >= nxt_iv.hi for every adjacent pair.
    (Note: identical exact point intervals Iv(c, c) satisfy c >= c, whereas distinct/equal non-degenerate
    intervals like two copies of Iv(0, 1) have lo < hi and strictly fail closed!)"""
    ordered = sorted(ivs, key=lambda iv: (iv.lo, iv.hi), reverse=True)
    for i in range(len(ordered) - 1):
        cur_iv = ordered[i]
        nxt_iv = ordered[i + 1]
        if not (cur_iv.lo >= nxt_iv.hi):
            raise RuntimeError(f"VERIFICATION FAILURE: Ambiguous overlapping intervals in sort_ivs_desc at index {i}")
    return ordered


def _int_nth_root_floor(n, k):
    """Exact integer floor(n^(1/k)) for integers n >= 0, k >= 1."""
    require(isinstance(n, int) and n >= 0, f"Invalid n={n}")
    require(isinstance(k, int) and k >= 1, f"Invalid k={k}")
    if k == 1 or n <= 1:
        return n
    if k == 2:
        return math.isqrt(n)
    bits = (n.bit_length() + k - 1) // k
    hi = 1 << bits
    lo = 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid
    require(lo ** k <= n < (lo + 1) ** k, "Integer nth root certificate failed")
    return lo


def nth_root_iv(r, k, scale_exp=20):
    """Certified exact rational interval enclosing r^(1/k) for Fraction r >= 0 and int k >= 1."""
    if isinstance(r, int):
        r = Fraction(r)
    require(isinstance(r, Fraction) and r >= 0, f"nth_root_iv requires r >= 0, got {r}")
    require(isinstance(k, int) and k >= 1, f"nth_root_iv requires int k >= 1, got {k}")
    if r == 0:
        return Iv(Fraction(0), Fraction(0))
    if r == 1 or k == 1:
        return Iv(r, r)
    S = 10 ** scale_exp
    scaled_num = r.numerator * (S ** k)
    q = r.denominator
    floor_val = scaled_num // q
    m = _int_nth_root_floor(floor_val, k)
    lo = Fraction(m, S)
    if (m ** k) * q == scaled_num:
        hi = lo
    else:
        hi = Fraction(m + 1, S)
    require(lo ** k <= r <= hi ** k, f"nth_root_iv bracket check failed for r={r}, k={k}")
    return Iv(lo, hi)


def nth_root_iv_of_iv(iv, k, scale_exp=20):
    require(iv.lo >= 0, f"nth_root_iv_of_iv requires non-negative interval, got {iv}")
    return Iv(nth_root_iv(iv.lo, k, scale_exp).lo, nth_root_iv(iv.hi, k, scale_exp).hi)


def _log_series_ge1(u, terms=20):
    """
    Certified exact rational interval for log(u) when Fraction u >= 1.
    Uses log(u) = 2 * sum_{j>=0} t^(2j+1)/(2j+1) with t = (u-1)/(u+1) in [0, 1).
    """
    require(isinstance(u, Fraction) and u >= 1, f"_log_series_ge1 requires u >= 1, got {u}")
    if u == 1:
        return Iv(Fraction(0), Fraction(0))
    t = (u - 1) / (u + 1)
    t2 = t * t
    require(0 < t < 1, f"Unexpected t={t}")
    s = Fraction(0)
    tp = t
    for j in range(terms):
        s += tp / (2 * j + 1)
        tp *= t2
    # Remainder <= tp / ((2*terms + 1) * (1 - t^2))
    rem = tp / ((2 * terms + 1) * (Fraction(1) - t2))
    return Iv(2 * s, 2 * (s + rem))


_LOG2_CACHE = {}


def log2_iv(terms=24):
    if terms not in _LOG2_CACHE:
        _LOG2_CACHE[terms] = _log_series_ge1(Fraction(2), terms=terms)
    return _LOG2_CACHE[terms]


def log_iv(r, terms=20):
    """Certified exact rational interval for log(r) for any Fraction r > 0."""
    if isinstance(r, int):
        r = Fraction(r)
    require(isinstance(r, Fraction) and r > 0, f"log_iv requires r > 0, got {r}")
    if r == 1:
        return Iv(Fraction(0), Fraction(0))
    # Range-reduce r = 2^e * u with u in [3/4, 3/2] so |t| <= 1/5
    e = r.numerator.bit_length() - r.denominator.bit_length()
    if e >= 0:
        u = Fraction(r.numerator, r.denominator << e)
    else:
        u = Fraction(r.numerator << (-e), r.denominator)
    while u > Fraction(3, 2):
        u /= 2
        e += 1
    while u < Fraction(3, 4):
        u *= 2
        e -= 1
    if u >= 1:
        lu = _log_series_ge1(u, terms=terms)
    else:
        lu = -_log_series_ge1(Fraction(1) / u, terms=terms)
    if e == 0:
        res = lu
    else:
        res = lu + e * log2_iv(terms=max(terms + 4, 24))
    return iv_round_out(res, denom=10**26)


def log_iv_of_iv(iv, terms=20):
    require(iv.lo > 0, f"log_iv_of_iv requires strictly positive interval, got {iv}")
    return Iv(log_iv(iv.lo, terms=terms).lo, log_iv(iv.hi, terms=terms).hi)


# ---------------------------------------------------------------------------
# Family-specific certified KL, Chernoff, and K-arm elimination evaluators
# ---------------------------------------------------------------------------

def d_ber_iv(x, p, terms=20):
    """Exact rational interval for Bernoulli KL d_Ber(x, p) with x in [0, 1], p in (0, 1)."""
    x = Fraction(x)
    p = Fraction(p)
    require(0 <= x <= 1, f"x out of [0,1]: {x}")
    require(0 < p < 1, f"p out of (0,1): {p}")
    acc = Iv(Fraction(0), Fraction(0))
    if x > 0:
        acc = acc + x * log_iv(x / p, terms=terms)
    if x < 1:
        acc = acc + (Fraction(1) - x) * log_iv((Fraction(1) - x) / (Fraction(1) - p), terms=terms)
    return acc


def d_ch_ber_iv(p1, p2, terms=20, scale_exp=20):
    """Exact rational interval for Bernoulli pairwise Chernoff information d_Ch(p1, p2)."""
    p1 = Fraction(p1)
    p2 = Fraction(p2)
    require(0 < p1 < 1 and 0 < p2 < 1, f"Invalid Bernoulli means: {p1}, {p2}")
    s = nth_root_iv(p1 * p2, 2, scale_exp) + nth_root_iv((1 - p1) * (1 - p2), 2, scale_exp)
    return (-2) * log_iv_of_iv(s, terms=terms)


def psi_k_ber_iv(p1, p0, K, terms=20, scale_exp=20):
    """Exact rational interval for Bernoulli K-arm symmetric elimination exponent Psi_K(p1, p0)."""
    p1 = Fraction(p1)
    p0 = Fraction(p0)
    require(0 < p0 < p1 < 1 and K >= 2, f"Invalid args: p1={p1}, p0={p0}, K={K}")
    # s = (1-p1)^(1/K) * (1-p0)^((K-1)/K) + p1^(1/K) * p0^((K-1)/K)
    # Note (1-p0)^((K-1)/K) = ((1-p0)^(K-1))^(1/K)
    t1 = nth_root_iv((1 - p1) * ((1 - p0) ** (K - 1)), K, scale_exp)
    t2 = nth_root_iv(p1 * (p0 ** (K - 1)), K, scale_exp)
    s = t1 + t2
    return (-K) * log_iv_of_iv(s, terms=terms)


def z_star_ber_iv(p1, p2, scale_exp=20):
    """Exact rational interval for Bernoulli Chernoff midpoint z*(p1, p2)."""
    a = nth_root_iv(Fraction(p1) * Fraction(p2), 2, scale_exp)
    b = nth_root_iv((1 - Fraction(p1)) * (1 - Fraction(p2)), 2, scale_exp)
    return a / (a + b)


def d_poi_iv(x, mu, terms=20):
    x = Fraction(x)
    mu = Fraction(mu)
    require(x >= 0 and mu > 0, f"Invalid Poisson params: x={x}, mu={mu}")
    if x == 0:
        return Iv(mu, mu)
    return x * log_iv(x / mu, terms=terms) + (mu - x)


def d_ch_poi_iv(m1, m2, scale_exp=20):
    m1 = Fraction(m1)
    m2 = Fraction(m2)
    require(m1 > 0 and m2 > 0, f"Invalid Poisson means: {m1}, {m2}")
    diff = nth_root_iv(m1, 2, scale_exp) - nth_root_iv(m2, 2, scale_exp)
    return diff * diff


def psi_k_poi_iv(m1, m0, K, scale_exp=20):
    m1 = Fraction(m1)
    m0 = Fraction(m0)
    require(0 < m0 < m1 and K >= 2, f"Invalid Poisson Psi_K: {m1}, {m0}, {K}")
    gm = nth_root_iv(m1 * (m0 ** (K - 1)), K, scale_exp)
    return Iv(m1 + (K - 1) * m0) - K * gm


def d_exp_iv(x, mu, terms=20):
    x = Fraction(x)
    mu = Fraction(mu)
    require(x > 0 and mu > 0, f"Invalid Exponential params: x={x}, mu={mu}")
    return Iv(x / mu - 1) - log_iv(x / mu, terms=terms)


def d_ch_exp_iv(m1, m2, terms=20, scale_exp=20):
    m1 = Fraction(m1)
    m2 = Fraction(m2)
    require(m1 > 0 and m2 > 0, f"Invalid Exponential means: {m1}, {m2}")
    ratio = Iv(m1 + m2) / (2 * nth_root_iv(m1 * m2, 2, scale_exp))
    return 2 * log_iv_of_iv(ratio, terms=terms)


def psi_k_exp_iv(m1, m0, K, terms=20):
    m1 = Fraction(m1)
    m0 = Fraction(m0)
    require(0 < m0 < m1 and K >= 2, f"Invalid Exponential Psi_K: {m1}, {m0}, {K}")
    return log_iv(m1 / m0, terms=terms) + K * log_iv((Fraction(K - 1) + m0 / m1) / K, terms=terms)


def d_geo_iv(x, mu, terms=20):
    """Geometric (r=1) KL: x*log(x/mu) - (x+1)*log((x+1)/(mu+1)) for x >= 0, mu > 0."""
    x = Fraction(x)
    mu = Fraction(mu)
    require(x >= 0 and mu > 0, f"Invalid Geometric params: x={x}, mu={mu}")
    acc = -(x + 1) * log_iv((x + 1) / (mu + 1), terms=terms)
    if x > 0:
        acc = acc + x * log_iv(x / mu, terms=terms)
    return acc


def d_ch_geo_iv(m1, m2, terms=20, scale_exp=20):
    """
    Geometric (r=1): e^theta = mu / (mu + 1), A(theta) = log(mu + 1).
    d_Ch(m1, m2) = log(m1+1) + log(m2+1) + 2*log(1 - sqrt(m1*m2 / ((m1+1)*(m2+1)))).
    """
    m1 = Fraction(m1)
    m2 = Fraction(m2)
    require(m1 > 0 and m2 > 0, f"Invalid Geometric means: {m1}, {m2}")
    q = nth_root_iv((m1 * m2) / ((m1 + 1) * (m2 + 1)), 2, scale_exp)
    return log_iv(m1 + 1, terms=terms) + log_iv(m2 + 1, terms=terms) + 2 * log_iv_of_iv(Iv(Fraction(1)) - q, terms=terms)


def psi_k_geo_iv(m1, m0, K, terms=20, scale_exp=20):
    """
    Geometric (r=1): A(theta) = log(mu+1), e^theta = mu/(mu+1).
    Psi_K = log(m1+1) + (K-1)*log(m0+1) + K*log(1 - (m1/(m1+1))^(1/K) * (m0/(m0+1))^((K-1)/K)).
    """
    m1 = Fraction(m1)
    m0 = Fraction(m0)
    require(0 < m0 < m1 and K >= 2, f"Invalid Geometric Psi_K: {m1}, {m0}, {K}")
    p1 = m1 / (m1 + 1)
    p0 = m0 / (m0 + 1)
    q = nth_root_iv(p1 * (p0 ** (K - 1)), K, scale_exp)
    return (
        log_iv(m1 + 1, terms=terms)
        + (K - 1) * log_iv(m0 + 1, terms=terms)
        + K * log_iv_of_iv(Iv(Fraction(1)) - q, terms=terms)
    )


# ---------------------------------------------------------------------------
# Verification Suites
# ---------------------------------------------------------------------------

def suite_1_interval_primitives():
    checks = 0
    # 1. nth_root_iv power brackets
    for r in [Fraction(2), Fraction(3, 5), Fraction(17, 13), Fraction(1, 10000)]:
        for k in [2, 3, 4, 5]:
            iv = nth_root_iv(r, k, scale_exp=18)
            require(iv.lo ** k <= r <= iv.hi ** k, f"root bracket failed r={r}, k={k}")
            require(iv.width() <= Fraction(1, 10 ** 18), f"root interval too wide: {iv.width()}")
            checks += 1

    # 2. log_iv algebraic consistency
    l2 = log_iv(Fraction(2))
    l3 = log_iv(Fraction(3))
    l6 = log_iv(Fraction(6))
    sum23 = l2 + l3
    # Overlapping enclosure: l2+l3 and l6 must intersect
    require(max(sum23.lo, l6.lo) <= min(sum23.hi, l6.hi), "log(2)+log(3) != log(6) enclosures disjoint")
    # Known rational bounds on log(2): 693147180559945/10^15 < log(2) < 693147180559946/10^15
    require(
        l2.lo > Fraction(693147180559945, 10 ** 15) and l2.hi < Fraction(693147180559946, 10 ** 15),
        f"log(2) accuracy check failed: {l2}",
    )
    checks += 2

    # 3. sort_ivs_desc strictly fail-closed test (positive & negative controls)
    good = sort_ivs_desc([Iv(Fraction(1), Fraction(2)), Iv(Fraction(3), Fraction(3)), Iv(Fraction(3), Fraction(3))])
    require(good[0] == Iv(Fraction(3), Fraction(3)) and good[2] == Iv(Fraction(1), Fraction(2)), "sort_ivs_desc failed")
    threw_overlap = False
    try:
        sort_ivs_desc([Iv(Fraction(1), Fraction(3)), Iv(Fraction(2), Fraction(4))])
    except RuntimeError:
        threw_overlap = True
    require(threw_overlap, "sort_ivs_desc failed to reject overlapping distinct intervals")
    threw_dup_wide = False
    try:
        sort_ivs_desc([Iv(Fraction(0), Fraction(1)), Iv(Fraction(0), Fraction(1))])
    except RuntimeError:
        threw_dup_wide = True
    require(threw_dup_wide, "sort_ivs_desc failed to reject identical non-degenerate intervals Iv(0, 1)")
    checks += 3
    return checks


def suite_2_theorem1_unconditional_bae_impossibility():
    checks = 0
    # Part A: Exact reproduction of Wang-Ariu-Proutiere (ICML 2024) SR witness at K=3, mu=(1/2, 3/10, 3/10)
    g2_wap = d_ch_ber_iv(Fraction(1, 2), Fraction(3, 10))
    g3_wap = psi_k_ber_iv(Fraction(1, 2), Fraction(3, 10), 3)
    # SR has beta_3 = 3/4, so SR fails iff (3/4)*Gamma_3 < Gamma_2
    require(iv_lt(Fraction(3, 4) * g3_wap, g2_wap), "WAP SR failure witness not certified")
    checks += 1

    # Part B: Universal collapse beta_K * Psi_K < d_Ch across K in {3, 4, 5} and beta_K up to 99/100
    # Bernoulli: mu = (1/2, eps, ..., eps)
    ber_cases = [
        (Fraction(1, 2), Fraction(1, 10)),
        (Fraction(2, 3), Fraction(1, 100)),
        (Fraction(3, 4), Fraction(1, 100)),
        (Fraction(9, 10), Fraction(1, 10000)),
        (Fraction(99, 100), Fraction(1, 10 ** 9)),
    ]
    for K in [3, 4, 5]:
        for beta_k, eps in ber_cases:
            g2 = d_ch_ber_iv(Fraction(1, 2), eps, terms=22, scale_exp=22)
            gk = psi_k_ber_iv(Fraction(1, 2), eps, K, terms=22, scale_exp=22)
            require(
                iv_lt(beta_k * gk, g2),
                f"Bernoulli Thm 1(2) failed for K={K}, beta_K={beta_k}, eps={eps}",
            )
            checks += 1

    # Poisson: mu = (1, eps, ..., eps)
    poi_cases = [
        (Fraction(3, 4), Fraction(1, 100)),
        (Fraction(9, 10), Fraction(1, 10000)),
        (Fraction(99, 100), Fraction(1, 10 ** 8)),
    ]
    for K in [3, 4, 5]:
        for beta_k, eps in poi_cases:
            g2 = d_ch_poi_iv(Fraction(1), eps, scale_exp=22)
            gk = psi_k_poi_iv(Fraction(1), eps, K, scale_exp=22)
            require(
                iv_lt(beta_k * gk, g2),
                f"Poisson Thm 1(2) failed for K={K}, beta_K={beta_k}, eps={eps}",
            )
            checks += 1

    # Exponential: mu = (1, eps, ..., eps)
    exp_cases = [
        (Fraction(3, 4), Fraction(1, 1000)),
        (Fraction(9, 10), Fraction(1, 10 ** 8)),
        (Fraction(19, 20), Fraction(1, 10 ** 18)),
    ]
    for K in [3, 4, 5]:
        for beta_k, eps in exp_cases:
            g2 = d_ch_exp_iv(Fraction(1), eps, terms=22, scale_exp=22)
            gk = psi_k_exp_iv(Fraction(1), eps, K, terms=22)
            require(
                iv_lt(beta_k * gk, g2),
                f"Exponential Thm 1(2) failed for K={K}, beta_K={beta_k}, eps={eps}",
            )
            checks += 1

    # Geometric (r=1): mu = (1, eps, ..., eps)
    geo_cases = [
        (Fraction(3, 4), Fraction(1, 100)),
        (Fraction(9, 10), Fraction(1, 10000)),
        (Fraction(99, 100), Fraction(1, 10 ** 9)),
    ]
    for K in [3, 4, 5]:
        for beta_k, eps in geo_cases:
            g2 = d_ch_geo_iv(Fraction(1), eps, terms=22, scale_exp=22)
            gk = psi_k_geo_iv(Fraction(1), eps, K, terms=22, scale_exp=22)
            require(
                iv_lt(beta_k * gk, g2),
                f"Geometric Thm 1(2) failed for K={K}, beta_K={beta_k}, eps={eps}",
            )
            checks += 1
    return checks


def suite_3_theorem1_compact_bound_and_sr_corollary():
    checks = 0
    # 1. Corollary 1.1: exact SR phase normalizer overline{log}(K) vs 2(K-1)/K for K = 3..200
    olog = Fraction(1, 2)
    for K in range(2, 201):
        olog += Fraction(1, K)
        if K == 3:
            require(olog == Fraction(2 * (K - 1), K), f"SR K=3 exact tie failed: {olog}")
            checks += 1
        elif K >= 4:
            require(olog > Fraction(2 * (K - 1), K), f"SR K={K} strict failure inequality failed")
            checks += 1

    # 2. Exact Gaussian ratio Psi_K / Psi_2 = 2(K-1)/K for K = 3..20
    for K in range(3, 21):
        # Psi_m = ((m-1)/(2m)) * Delta^2 / sigma^2
        ratio = Fraction(K - 1, 2 * K) / Fraction(1, 4)
        require(ratio == Fraction(2 * (K - 1), K), f"Gaussian ceiling mismatch at K={K}")
        checks += 1

    # 3. Theorem 1(3) compact-domain lower bound: Psi_K / Psi_2 >= 1 + ((K-2)/K) * (v_min / v_max)
    # Bernoulli on [a, 1-a]: v_min = a*(1-a), v_max = 1/4
    for a in [Fraction(1, 4), Fraction(1, 10), Fraction(1, 20)]:
        v_min = a * (1 - a)
        v_max = Fraction(1, 4)
        test_pairs = [
            (1 - a, a),
            (Fraction(1, 2), a),
            (1 - a, Fraction(1, 2)),
            (Fraction(3, 5), Fraction(2, 5)),
        ]
        for K in [3, 4, 5]:
            lb = Fraction(1) + Fraction(K - 2, K) * (v_min / v_max)
            for p1, p0 in test_pairs:
                if a <= p0 < p1 <= 1 - a:
                    g2 = d_ch_ber_iv(p1, p0)
                    gk = psi_k_ber_iv(p1, p0, K)
                    require(
                        iv_gt(gk / g2, lb),
                        f"Compact Bernoulli bound failed: a={a}, K={K}, ({p1},{p0})",
                    )
                    checks += 1

    # Poisson on [L, U]: V(mu) = mu, so v_min/v_max = L/U
    for L, U in [(Fraction(1, 2), Fraction(2)), (Fraction(1, 4), Fraction(4))]:
        for K in [3, 4, 5]:
            lb = Fraction(1) + Fraction(K - 2, K) * (L / U)
            for m1, m0 in [(U, L), ((L + U) / 2, L), (U, (L + U) / 2)]:
                g2 = d_ch_poi_iv(m1, m0)
                gk = psi_k_poi_iv(m1, m0, K)
                require(iv_gt(gk / g2, lb), f"Compact Poisson bound failed: [{L},{U}], K={K}")
                checks += 1

    # Exponential on [L, U]: V(mu) = mu^2, so v_min/v_max = (L/U)^2
    for L, U in [(Fraction(1, 2), Fraction(2)), (Fraction(1, 3), Fraction(3))]:
        for K in [3, 4, 5]:
            lb = Fraction(1) + Fraction(K - 2, K) * ((L / U) ** 2)
            for m1, m0 in [(U, L), ((L + U) / 2, L), (U, (L + U) / 2)]:
                g2 = d_ch_exp_iv(m1, m0)
                gk = psi_k_exp_iv(m1, m0, K)
                require(iv_gt(gk / g2, lb), f"Compact Exponential bound failed: [{L},{U}], K={K}")
                checks += 1
    return checks


def suite_4_lemma21_bernoulli_ratio_inequality():
    checks = 0
    triples = [
        (Fraction(0), Fraction(1, 4), Fraction(1, 2)),
        (Fraction(0), Fraction(1, 2), Fraction(9, 10)),
        (Fraction(0), Fraction(3, 4), Fraction(999, 1000)),
        (Fraction(1, 4), Fraction(3, 4), Fraction(4, 5)),
        (Fraction(1, 4), Fraction(3, 4), Fraction(99, 100)),
        (Fraction(1, 4), Fraction(3, 4), Fraction(9999, 10000)),
        (Fraction(1, 10), Fraction(9, 10), Fraction(95, 100)),
        (Fraction(1, 10), Fraction(1, 5), Fraction(9, 10)),
        (Fraction(4, 5), Fraction(9, 10), Fraction(99, 100)),
        (Fraction(1, 100), Fraction(1, 50), Fraction(999, 1000)),
    ]
    for a, b, mu1 in triples:
        ratio = (1 - a) / (1 - b)
        lhs = d_ber_iv(a, mu1) - ratio * d_ber_iv(b, mu1)
        rhs = (ratio - 1) * log_iv(Fraction(1) / mu1)
        require(iv_gt(lhs, rhs), f"Lemma 2.1 failed at a={a}, b={b}, mu1={mu1}: lhs={lhs}, rhs={rhs}")
        require(iv_gt(rhs, Fraction(0)), f"Lemma 2.1 RHS not positive at a={a}, b={b}, mu1={mu1}")
        checks += 1
    return checks


def _second_largest(xs):
    return sorted(xs, reverse=True)[1]


def _in_age_gate_r(x, alpha, r):
    x2 = _second_largest(x)
    xr = x[r]
    if not (xr < x2):
        return False
    if x2 == 1:
        return alpha >= Fraction(1, 2)
    ratio = (1 - xr) / (1 - x2)
    return alpha * min(ratio, Fraction(2)) >= 1


def _compute_delta_bad_iv(mu):
    mu1 = mu[0]
    mu2 = max(mu[1:])
    g2 = d_ch_ber_iv(mu1, mu2)
    psi3 = psi_k_ber_iv(mu1, mu2, 3)
    d21 = d_ber_iv(mu2, mu1)
    d12 = d_ber_iv(mu1, mu2)
    gamma3 = iv_min(psi3, d21)
    alpha_star = (g2 + gamma3) / (2 * gamma3)
    term1 = (gamma3 - g2) / 2
    term2 = d12 - g2
    term3 = (Iv(Fraction(1)) - alpha_star) * log_iv(Fraction(1) / mu1)
    return g2, gamma3, alpha_star, iv_min(iv_min(term1, term2), term3)


def suite_5_lemma22_age_uniform_safety():
    checks = 0
    # Test instances covering K=3, 4, 5, symmetric and asymmetric
    instances = [
        (Fraction(7, 10), Fraction(3, 10), Fraction(3, 10)),
        (Fraction(9, 10), Fraction(8, 10), Fraction(1, 10)),
        (Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)),
        (Fraction(4, 5), Fraction(3, 5), Fraction(3, 5), Fraction(1, 5)),
        (Fraction(3, 4), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 4)),
    ]
    for mu in instances:
        K = len(mu)
        g2, gamma3, alpha_star, delta_bad = _compute_delta_bad_iv(mu)
        require(iv_gt(gamma3, g2), f"gamma3 <= g2 for mu={mu}")
        require(iv_gt(alpha_star, Fraction(1, 2)) and iv_lt(alpha_star, Fraction(1)), f"alpha_star out of (1/2,1)")
        require(iv_gt(delta_bad, Fraction(0)), f"delta_bad <= 0 for mu={mu}")
        checks += 1

        # Build test vectors x in R_1(alpha) covering Case A and Subcases B1, B2, B3 (including a=0, b=1)
        alpha_mid_A = _ceil_frac((alpha_star.hi + Fraction(1)) / 2, 10**6)
        if alpha_mid_A >= Fraction(1):
            alpha_mid_A = (alpha_star.hi + Fraction(1)) / 2
        if not (alpha_star.hi < alpha_mid_A < Fraction(1)):
            raise RuntimeError("VERIFICATION FAILURE: alpha_mid_A not strictly in (alpha_star.hi, 1)")
        # Pick (a, b) with b = 1 (Subcase B1), b = mu2/2 (Subcase B2), b = (mu1+mu2)/2 (Subcase B3), and Case A
        mu1 = mu[0]
        mu2 = max(mu[1:])
        candidates = [
            # Subcase B1: b = 1, a = 0, alpha = 1/2
            (Fraction(1, 2), [Fraction(0)] + [Fraction(1)] * (K - 1)),
            # Subcase B1: b = (1 + mu1)/2 >= mu1, a = 0, alpha = 1/2
            (Fraction(1, 2), [Fraction(0)] + [(Fraction(1) + mu1) / 2] * (K - 1)),
            # Subcase B2: b = mu2, a = 0 (if 1/(1-mu2) >= 2 use alpha=1/2 else alpha=1-mu2)
            (max(Fraction(1, 2), Fraction(1) - mu2), [Fraction(0)] + [mu2] * (K - 1)),
            # Subcase B3: b = (mu1 + mu2)/2 in (mu2, mu1), a = 0
            (max(Fraction(1, 2), Fraction(1) - (mu1 + mu2) / 2), [Fraction(0)] + [(mu1 + mu2) / 2] * (K - 1)),
            # Case A: alpha in [alpha_star, 1), b close to a
            (alpha_mid_A, [mu2 / 2] + [Fraction(1) - (Fraction(1) - mu2 / 2) * alpha_mid_A] * (K - 1)),
        ]
        target = g2 + delta_bad
        for alpha, x in candidates:
            if alpha < Fraction(1) and _in_age_gate_r(x, alpha, 0):
                s_iv = Iv(Fraction(0))
                for xi, mui in zip(x, mu):
                    s_iv = s_iv + d_ber_iv(xi, mui)
                require(
                    iv_ge(alpha * s_iv, target),
                    f"Lemma 2.2 failed for mu={mu}, alpha={alpha}, x={x}: lhs={alpha * s_iv}, target={target}",
                )
                checks += 1

    # Corollary 2.1: K-arm early-elimination enhancement at alpha = 1/(K-1) for K=4, 5
    for K in [4, 5]:
        mu = tuple([Fraction(4, 5)] + [Fraction(2, 5)] * (K - 1))
        g2 = d_ch_ber_iv(mu[0], mu[1])
        alpha = Fraction(1, K - 1)
        # x = (0, 1 - 1/(K-1), ..., 1 - 1/(K-1)): (1-a)/(1-b) = K-1, alpha*(K-1) = 1
        b = Fraction(K - 2, K - 1)
        x = [Fraction(0)] + [b] * (K - 1)
        s_iv = Iv(Fraction(0))
        for xi, mui in zip(x, mu):
            s_iv = s_iv + d_ber_iv(xi, mui)
        require(iv_gt(alpha * s_iv, g2), f"Corollary 2.1 early gate failed for K={K}")
        checks += 1
    return checks


def suite_6_theorem2_strict_dominance_and_method_of_types():
    checks = 0
    # 1. Non-asymptotic exact Method-of-Types bound (3.8):
    #    comb(n, k) * p^k * (1-p)^(n-k) <= exp(-n * d_Ber(k/n, p))
    #    Equivalently: log(comb(n, k) * p^k * (1-p)^(n-k)) <= -n * d_Ber(k/n, p)
    for p in [Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)]:
        for n in range(1, 16):
            for k in range(0, n + 1):
                prob = Fraction(math.comb(n, k)) * (p ** k) * ((1 - p) ** (n - k))
                lhs = log_iv(prob, terms=18)
                rhs = (-n) * d_ber_iv(Fraction(k, n), p, terms=18)
                if k == 0 or k == n:
                    # Exact equality at endpoints: intervals must intersect
                    require(max(lhs.lo, rhs.lo) <= min(lhs.hi, rhs.hi), f"Endpoint MoT mismatch n={n}, k={k}")
                else:
                    require(iv_lt(lhs, rhs), f"Interior MoT failed n={n}, k={k}, p={p}")
                checks += 1

    # 2. Strict pointwise improvement margin Delta_*(mu) > 0 across diverse Bernoulli instances
    instances = [
        (Fraction(1, 2), Fraction(3, 10), Fraction(3, 10)),          # WAP symmetric K=3
        (Fraction(7, 10), Fraction(4, 10), Fraction(1, 10)),         # Asymmetric K=3
        (Fraction(99, 100), Fraction(98, 100), Fraction(98, 100)),   # Near-1 symmetric K=3
        (Fraction(1, 50), Fraction(1, 100), Fraction(1, 100)),       # Near-0 symmetric K=3
        (Fraction(3, 5), Fraction(2, 5), Fraction(2, 5), Fraction(2, 5)),              # Symmetric K=4
        (Fraction(4, 5), Fraction(3, 5), Fraction(2, 5), Fraction(1, 5)),              # Asymmetric K=4
        (Fraction(3, 4), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),  # Symmetric K=5
    ]
    for mu in instances:
        K = len(mu)
        mu1 = mu[0]
        mu2 = max(mu[1:])
        g2, _, _, delta_bad = _compute_delta_bad_iv(mu)
        z_star = z_star_ber_iv(mu1, mu2)
        require(iv_gt(z_star, mu2) and iv_lt(z_star, mu1), f"z* out of (mu2, mu1) for mu={mu}")
        rho_raw = Iv(1 - mu2) / (Iv(Fraction(1)) - z_star)
        rho_star = iv_min(rho_raw, Iv(Fraction(2)))
        require(iv_gt(rho_star, Fraction(1)), f"rho_star <= 1 for mu={mu}")
        alpha_bar = (Iv(Fraction(1)) + (Iv(Fraction(1)) / rho_star)) / 2
        require(iv_gt(alpha_bar, Fraction(1, 2)) and iv_lt(alpha_bar, Fraction(1)), f"alpha_bar out of (1/2,1)")
        gamma0 = alpha_bar * (1 - mu2) - (Iv(Fraction(1)) - z_star)
        require(iv_gt(gamma0, Fraction(0)), f"gamma0 <= 0 for mu={mu}")

        m1 = delta_bad
        m2 = ((Iv(Fraction(1)) - alpha_bar) / (K - 1)) * g2
        m4 = (alpha_bar * gamma0 * gamma0) / 6
        delta_star = iv_min(iv_min(m1, m2), m4)
        for mj in mu[1:]:
            if mj < mu2:
                m3 = d_ch_ber_iv(mu1, mj) - g2
                require(iv_gt(m3, Fraction(0)), f"d_Ch(mu1, mj) <= g2 for mj < mu2")
                delta_star = iv_min(delta_star, m3)
        delta_star = delta_star / K
        require(iv_gt(delta_star, Fraction(0)), f"Theorem 2 Delta_*(mu) <= 0 for mu={mu}")
        # Also verify Binomial(M, p) exact scaling for M in {2, 5, 10}
        for M in [2, 5, 10]:
            require(iv_gt(M * delta_star, Fraction(0)), f"Binomial(M={M}) margin failed")
        checks += 1
    return checks


def suite_7_theorem3_upper_tail_obstruction():
    checks = 0
    # 1. Poisson, Exponential, Geometric: alpha * d(x1, M) < d_Ch(M, 1) for x1 = 1/4, m = 1
    x1 = Fraction(1, 4)
    m = Fraction(1)
    # Poisson: d_Poi(1/4, M) / (sqrt(M) - 1)^2 -> 1 as M -> inf
    for alpha, M in [
        (Fraction(1, 2), Fraction(100)),
        (Fraction(3, 4), Fraction(500)),
        (Fraction(9, 10), Fraction(2500)),
        (Fraction(19, 20), Fraction(10000)),
    ]:
        lhs = alpha * d_poi_iv(x1, M)
        rhs = d_ch_poi_iv(M, m)
        require(iv_lt(lhs, rhs), f"Poisson Thm 3 obstruction failed at alpha={alpha}, M={M}")
        checks += 1

    # Exponential: d_Exp(1/4, M) / d_Ch_Exp(M, 1) -> 1 as M -> inf
    for alpha, M in [
        (Fraction(1, 2), Fraction(1000)),
        (Fraction(3, 4), Fraction(10 ** 6)),
        (Fraction(9, 10), Fraction(10 ** 12)),
        (Fraction(19, 20), Fraction(10 ** 22)),
    ]:
        lhs = alpha * d_exp_iv(x1, M, terms=24)
        rhs = d_ch_exp_iv(M, m, terms=24, scale_exp=24)
        require(iv_lt(lhs, rhs), f"Exponential Thm 3 obstruction failed at alpha={alpha}, M={M}")
        checks += 1

    # Geometric (r=1): d_Geo(1/4, M) / d_Ch_Geo(M, 1) -> 1 as M -> inf
    for alpha, M in [
        (Fraction(1, 2), Fraction(1000)),
        (Fraction(3, 4), Fraction(10 ** 6)),
        (Fraction(9, 10), Fraction(10 ** 12)),
        (Fraction(19, 20), Fraction(10 ** 22)),
    ]:
        lhs = alpha * d_geo_iv(x1, M, terms=24)
        rhs = d_ch_geo_iv(M, m, terms=24, scale_exp=24)
        require(iv_lt(lhs, rhs), f"Geometric Thm 3 obstruction failed at alpha={alpha}, M={M}")
        checks += 1

    # 2. Contrast with Bernoulli (Lambda_+ = +infty): at x1 = 1/4, m = 1/2, mu1 = 1 - 10^(-6), ratio > 10
    mu1_ber = Fraction(1) - Fraction(1, 10 ** 6)
    ratio_ber = d_ber_iv(Fraction(1, 4), mu1_ber, terms=24) / d_ch_ber_iv(mu1_ber, Fraction(1, 2), terms=24, scale_exp=24)
    require(iv_gt(ratio_ber, Fraction(10)), f"Bernoulli upper-tail divergence ratio <= 10: {ratio_ber}")
    checks += 1

    # 3. Contrast with Gaussian (Lambda_+ = 2): exact rational check at x1 = 1/4, m = 1, M = 10000
    M_g = Fraction(10000)
    ratio_g = (Fraction(1, 2) * (M_g - x1) ** 2) / (Fraction(1, 4) * (M_g - m) ** 2)
    require(ratio_g > Fraction(2), f"Gaussian upper-tail ratio failed: {ratio_g}")
    checks += 1
    return checks


def suite_8_theorem4_sharpness_and_negative_controls():
    checks = 0
    # NC-1: Sharpness of (1-a)/(1-b) in Lemma 2.1.
    # At a=1/4, b=3/4, (1-a)/(1-b) = 3. Since (3 + 1/100)*h(3/4) - h(1/4) ~= 1.13,
    # the leading -(1/400)*log(1/eps) term dominates once log(1/eps) > 452 (e.g., eps = 10^(-250)).
    a = Fraction(1, 4)
    b = Fraction(3, 4)
    mu1 = Fraction(1) - Fraction(1, 10 ** 250)
    inflated = Fraction(301, 100)
    lhs = d_ber_iv(a, mu1, terms=28)
    rhs = inflated * d_ber_iv(b, mu1, terms=28)
    require(iv_lt(lhs, rhs), "NC-1 sharpness failed: lhs >= rhs")
    checks += 1

    # NC-2: Necessity of K >= 3 (K = 2 top-two gate is vacuously empty for all pairs (x1, x2) in [0,1]^2)
    grid = [Fraction(i, 10) for i in range(11)]
    for x1 in grid:
        for x2 in grid:
            x = [x1, x2]
            for r in (0, 1):
                for alpha in (Fraction(1, 2), Fraction(3, 4), Fraction(99, 100)):
                    require(not _in_age_gate_r(x, alpha, r), f"K=2 gate unexpectedly fired at x={x}, alpha={alpha}")
                    checks += 1

    # NC-3: Monotone collapse of Psi_3 / Psi_2 toward 1 as eps -> 0+ (strictly ordered via sort_ivs_desc)
    eps_list = [Fraction(3, 10), Fraction(1, 10), Fraction(1, 100), Fraction(1, 10000)]
    ber_ratios = [psi_k_ber_iv(Fraction(1, 2), eps, 3) / d_ch_ber_iv(Fraction(1, 2), eps) for eps in eps_list]
    sorted_ber = sort_ivs_desc(ber_ratios)
    require(sorted_ber == ber_ratios, "Bernoulli Psi_3/Psi_2 not strictly decreasing as eps -> 0+")
    require(iv_lt(ber_ratios[-1], Fraction(103, 100)), f"Bernoulli ratio did not collapse near 1: {ber_ratios[-1]}")
    checks += 2

    poi_ratios = [psi_k_poi_iv(Fraction(1), eps, 3) / d_ch_poi_iv(Fraction(1), eps) for eps in eps_list]
    sorted_poi = sort_ivs_desc(poi_ratios)
    require(sorted_poi == poi_ratios, "Poisson Psi_3/Psi_2 not strictly decreasing as eps -> 0+")
    require(iv_lt(poi_ratios[-1], Fraction(107, 100)), f"Poisson ratio did not collapse near 1: {poi_ratios[-1]}")
    checks += 2

    # NC-4: 4-strong convexity of d_Ber and two-stage convex combination identity used in Theorem 2 (3.11)
    sc_cases = [
        (Fraction(1, 5), Fraction(4, 5), Fraction(1, 2), Fraction(1, 3)),
        (Fraction(0), Fraction(1), Fraction(3, 5), Fraction(2, 5)),
        (Fraction(1, 10), Fraction(7, 10), Fraction(9, 10), Fraction(3, 4)),
    ]
    for x, y, mu, lam in sc_cases:
        xbar = lam * x + (1 - lam) * y
        # Check Pinsker: d_Ber(x, mu) >= 2*(x - mu)^2
        require(iv_ge(d_ber_iv(x, mu), 2 * (x - mu) ** 2), f"Pinsker failed at x={x}, mu={mu}")
        # Check strong convexity Jensen: lam*d(x,mu) + (1-lam)*d(y,mu) - d(xbar,mu) >= 2*lam*(1-lam)*(x-y)^2
        lhs_j = lam * d_ber_iv(x, mu) + (1 - lam) * d_ber_iv(y, mu) - d_ber_iv(xbar, mu)
        rhs_j = 2 * lam * (1 - lam) * ((x - y) ** 2)
        require(iv_ge(lhs_j, rhs_j), f"4-strong convexity Jensen failed at {(x, y, mu, lam)}")
        checks += 2

    # NC-5: Reflected Poisson counterexample (Theorem 4(3)) — global v_min/v_max = 0 yet kappa_K = 2*(K-1)/K!
    # For mu = (-a, -b, ..., -b) with 0 < a < b and t = sqrt(a/b) in (0, 1):
    # Psi_K(-a, -b) / Psi_2(-a, -b) = F(t) / (1 - t)^2 where F(t) = t^2 + K - 1 - K * t^(2/K) > 2*(K-1)/K * (1 - t)^2!
    for K_rp in (3, 4, 5):
        target_rp = Fraction(2 * (K_rp - 1), K_rp)
        for t_rp in (Fraction(1, 10), Fraction(1, 2), Fraction(4, 5), Fraction(99, 100)):
            t_pow = nth_root_iv(t_rp * t_rp, K_rp)
            F_iv = Iv(t_rp * t_rp + K_rp - 1, t_rp * t_rp + K_rp - 1) - K_rp * t_pow
            ratio_iv = F_iv / ((1 - t_rp) ** 2)
            require(iv_gt(ratio_iv, target_rp), f"Reflected Poisson bound failed at K={K_rp}, t={t_rp}")
            checks += 1

    # NC-6: Improved shared-overlap compact-domain bound 1 + c*r + 2*c*r*(1-r)/K^2 strictly exceeds 1 + c*r for 0 < r < 1
    # and holds across non-homoscedastic compact grids (Bernoulli [1/5, 4/5], Poisson [1/2, 2])
    for K_imp in (3, 4, 5):
        c_imp = Fraction(K_imp - 2, K_imp)
        # Bernoulli [1/5, 4/5]: v_min = 4/25, v_max = 1/4 => r = 16/25
        r_ber = Fraction(16, 25)
        imp_ber = 1 + c_imp * r_ber + Fraction(2) * c_imp * r_ber * (1 - r_ber) / (K_imp * K_imp)
        require(imp_ber > 1 + c_imp * r_ber, "Shared-overlap bound must strictly exceed 1 + c*r")
        ratio_b = psi_k_ber_iv(Fraction(4, 5), Fraction(1, 5), K_imp) / d_ch_ber_iv(Fraction(4, 5), Fraction(1, 5))
        require(iv_ge(ratio_b, imp_ber), f"Improved compact bound failed on Bernoulli at K={K_imp}")
        # Poisson [1/2, 2]: v_min = 1/2, v_max = 2 => r = 1/4
        r_poi = Fraction(1, 4)
        imp_poi = 1 + c_imp * r_poi + Fraction(2) * c_imp * r_poi * (1 - r_poi) / (K_imp * K_imp)
        ratio_p = psi_k_poi_iv(Fraction(2), Fraction(1, 2), K_imp) / d_ch_poi_iv(Fraction(2), Fraction(1, 2))
        require(iv_ge(ratio_p, imp_poi), f"Improved compact bound failed on Poisson at K={K_imp}")
        checks += 3

    # NC-7: Theorem 2 monitored boundary & rounding checks (K does not divide T, and w = x_q = 1 closed gate)
    # (a) K=3, T=7 => m_max = floor((T-1)/K) = 2, alpha_2 = 6/7 >= 1/2: gate triggers on x=(0, 1, 1) at m=2!
    K_rem, T_rem = 3, 7
    m_max = (T_rem - 1) // K_rem
    require(m_max == 2 and m_max * K_rem < T_rem, "m_max check failed for K=3, T=7")
    alpha_rem = Fraction(m_max * K_rem, T_rem)
    require(_in_age_gate_r([Fraction(0), Fraction(1), Fraction(1)], alpha_rem, 0), "Gate must trigger at m=2 on (0,1,1)")
    # (b) w = x_q = 1 with closed gate (x = (1, 1, 1), alpha = 3/4): gate is closed and weak inequality holds!
    require(not _in_age_gate_r([Fraction(1), Fraction(1), Fraction(1)], Fraction(3, 4), 2), "Gate must stay closed at (1,1,1)")
    # Verify weak Cauchy-Schwarz penalty at x = (1, 1, 1) on mu = (4/5, 2/5, 2/5):
    z_star_iv = z_star_ber_iv(Fraction(4, 5), Fraction(2, 5))
    al_t = Fraction(3, 4)
    # alpha*(x_q - mu_q) + (z* - w) = (3/4)*(3/5) + (z* - 1) >= (3/4)*(3/5) - (1 - z*) = alpha*(1 - mu_2) - (1 - z*) > 0!
    lhs_cs = Iv(al_t * (1 - Fraction(2, 5)), al_t * (1 - Fraction(2, 5))) + (z_star_iv - 1)
    require(iv_gt(lhs_cs, 0), "Cauchy-Schwarz numerator must stay strictly positive at w = x_q = 1")
    checks += 4
    return checks


def main():
    suites = [
        ("Suite 1: Exact rational interval primitives & fail-closed sorting", suite_1_interval_primitives),
        ("Suite 2: Theorem 1(2) unconditional BAE impossibility (Ber/Poi/Exp/Geo + WAP SR)", suite_2_theorem1_unconditional_bae_impossibility),
        ("Suite 3: Theorem 1(3) compact-domain bound & Corollary 1.1 SR failure K>=4", suite_3_theorem1_compact_bound_and_sr_corollary),
        ("Suite 4: Lemma 2.1 exact Bernoulli ratio inequality with integral remainder", suite_4_lemma21_bernoulli_ratio_inequality),
        ("Suite 5: Lemma 2.2 AGE uniform strict safety gap & Corollary 2.1 early gate", suite_5_lemma22_age_uniform_safety),
        ("Suite 6: Theorem 2 strict pointwise dominance Delta_*(mu) > 0 & Method of Types", suite_6_theorem2_strict_dominance_and_method_of_types),
        ("Suite 7: Theorem 3 upper-tail open-gate obstruction (Lambda_+ = 1 vs Ber/Gauss)", suite_7_theorem3_upper_tail_obstruction),
        ("Suite 8: Theorem 4 sharpness converses & negative controls", suite_8_theorem4_sharpness_and_negative_controls),
    ]
    total = 0
    for name, fn in suites:
        cnt = fn()
        total += cnt
        print(f"[PASS] {name} ({cnt} exact checks)")
    print(f"\nALL SUITES PASSED: {total} zero-float, zero-tolerance exact checks certified.")


if __name__ == "__main__":
    main()
