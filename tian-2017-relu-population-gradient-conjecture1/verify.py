#!/usr/bin/env python3
"""
Standalone zero-float exact rational interval verifier for the resolution of
Conjecture 1, unconditional Theorem 4, degenerate-boundary classification,
and the open interlacing critical-point problem of Yuandong Tian (ICML 2017,
PMLR 70:3404-3413; arXiv:1703.00560v2).

Design invariants:
  - Pure Python 3 standard library only (fractions.Fraction, sys).
  - Zero float or complex literals, conversions, or math-module calls.
  - Zero assert statements (100% of checks execute under python3 -I -O).
  - Every interval inequality is certified by strict rational endpoint checks.
"""

from fractions import Fraction
import sys

# =============================================================================
# 1. Exact Check Harness & Rational Interval Arithmetic
# =============================================================================

_PASS_COUNT = 0
_FAIL_COUNT = 0


def check(cond, label):
    """Record a single mathematical verification check without assert."""
    global _PASS_COUNT, _FAIL_COUNT
    if not isinstance(cond, bool):
        raise TypeError(f"check expects bool, got {type(cond).__name__}: {label}")
    if cond:
        _PASS_COUNT += 1
    else:
        _FAIL_COUNT += 1
        sys.stderr.write(f"[FAIL] {label}\n")


def expect_value_error(fn, expected_substr, label):
    """Negative-control helper: verify fn() raises ValueError containing expected_substr."""
    try:
        fn()
    except ValueError as exc:
        msg = str(exc)
        check(
            expected_substr in msg,
            f"negative control ({label}): expected '{expected_substr}' in '{msg}'",
        )
        return
    check(False, f"negative control ({label}): expected ValueError, succeeded instead")


def _to_frac(val):
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return Fraction(val)
    raise ValueError("exact rational input required (int or Fraction)")


class Iv:
    """Closed exact rational interval [lo, hi] with lo <= hi."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo_f = _to_frac(lo)
        hi_f = lo_f if hi is None else _to_frac(hi)
        if lo_f > hi_f:
            raise ValueError("invalid interval: lo > hi")
        self.lo = lo_f
        self.hi = hi_f

    def width(self):
        return self.hi - self.lo

    def mid(self):
        return (self.lo + self.hi) / 2

    def contains_zero(self):
        return self.lo <= 0 <= self.hi

    def is_pos(self):
        return self.lo > 0

    def is_neg(self):
        return self.hi < 0

    def tighten(self, max_den=10**24):
        """Outward-rounded denominator control to keep rational sizes bounded."""
        if self.lo.denominator <= max_den and self.hi.denominator <= max_den:
            return self
        # Outward rounding on grid 1/max_den: floor(lo*D)/D <= lo <= hi <= ceil(hi*D)/D
        d = max_den
        n_lo = (self.lo.numerator * d) // self.lo.denominator
        n_hi = -((-self.hi.numerator * d) // self.hi.denominator)
        return Iv(Fraction(n_lo, d), Fraction(n_hi, d))

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __abs__(self):
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return Iv(-self.hi, -self.lo)
        return Iv(Fraction(0), max(-self.lo, self.hi))

    def __add__(self, other):
        o = other if isinstance(other, Iv) else Iv(other)
        return Iv(self.lo + o.lo, self.hi + o.hi).tighten()

    def __radd__(self, other):
        return Iv(other) + self

    def __sub__(self, other):
        o = other if isinstance(other, Iv) else Iv(other)
        return Iv(self.lo - o.hi, self.hi - o.lo).tighten()

    def __rsub__(self, other):
        return Iv(other) - self

    def __mul__(self, other):
        o = other if isinstance(other, Iv) else Iv(other)
        p1 = self.lo * o.lo
        p2 = self.lo * o.hi
        p3 = self.hi * o.lo
        p4 = self.hi * o.hi
        return Iv(min(p1, p2, p3, p4), max(p1, p2, p3, p4)).tighten()

    def __rmul__(self, other):
        return Iv(other) * self

    def sqr(self):
        if self.lo >= 0:
            return Iv(self.lo * self.lo, self.hi * self.hi).tighten()
        if self.hi <= 0:
            return Iv(self.hi * self.hi, self.lo * self.lo).tighten()
        m = max(-self.lo, self.hi)
        return Iv(Fraction(0), m * m).tighten()

    def inv(self):
        if self.lo <= 0 <= self.hi:
            raise ValueError("interval division by zero")
        return Iv(Fraction(1) / self.hi, Fraction(1) / self.lo).tighten()

    def __truediv__(self, other):
        o = other if isinstance(other, Iv) else Iv(other)
        return (self * o.inv()).tighten()

    def __rtruediv__(self, other):
        return Iv(other) / self

    def __repr__(self):
        return f"Iv({self.lo}, {self.hi})"


# =============================================================================
# 2. Certified Elementary Functions (pi, sqrt, sin, cos) via Pure Fraction
# =============================================================================


def _atan_rational_iv(r, terms=20):
    """Alternating series enclosure of atan(r) for 0 < r <= 1/2."""
    r = _to_frac(r)
    if not (0 < r <= Fraction(1, 2)):
        raise ValueError("atan_rational_iv expects 0 < r <= 1/2")
    s = Fraction(0)
    r2 = r * r
    p = r
    for k in range(terms):
        term = p / (2 * k + 1)
        if k % 2 == 0:
            s += term
        else:
            s -= term
        p *= r2
    rem = p / (2 * terms + 1)
    if terms % 2 == 0:
        return Iv(s, s + rem)
    return Iv(s - rem, s)


# Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239)
_a5 = _atan_rational_iv(Fraction(1, 5), 26)
_a239 = _atan_rational_iv(Fraction(1, 239), 11)
PI_IV = Iv(16 * _a5.lo - 4 * _a239.hi, 16 * _a5.hi - 4 * _a239.lo).tighten(10**24)
HALF_PI_IV = Iv(PI_IV.lo / 2, PI_IV.hi / 2).tighten(10**24)
TWO_PI_IV = Iv(2 * PI_IV.lo, 2 * PI_IV.hi).tighten(10**24)


def iv_sqrt(x):
    """Exact certified interval enclosure of sqrt(x) for x >= 0 via Newton + outward bounds."""
    if not isinstance(x, Iv):
        x = Iv(x)
    if x.lo < 0:
        raise ValueError("iv_sqrt requires nonnegative interval")

    def _sqrt_point(v):
        if v == 0:
            return Iv(0, 0)
        # Scale by even power of 2 via bit_length for fast integer initial guess
        num = v.numerator
        den = v.denominator
        # Compute floor(sqrt(num * 10^50 / den)) / 10^25
        scale_exp = 26
        scale = 10**scale_exp
        scaled = (num * scale * scale) // den
        r = _isqrt(scaled)
        lo = Fraction(r, scale)
        hi = Fraction(r + 1, scale)
        # Verify outward certification rigorously
        if lo * lo > v:
            lo = Fraction(r - 1, scale)
        if hi * hi < v:
            hi = Fraction(r + 2, scale)
        return Iv(lo, hi)

    lo_iv = _sqrt_point(x.lo)
    hi_iv = _sqrt_point(x.hi)
    return Iv(lo_iv.lo, hi_iv.hi).tighten()


def _isqrt(n):
    if n < 0:
        raise ValueError("isqrt requires n >= 0")
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def _sin_cos_point_small(x, n_terms=14):
    """
    Certified enclosure of (sin(x), cos(x)) for a single Fraction x with |x| <= 4.
    Since |x| <= 4 and n_terms = 14, |x|^(2*14) / (28)! < 4^28 / 28! < 2.4e-13;
    using n_terms = 18 gives remainder < 4^36 / 36! < 1.3e-20.
    """
    x = _to_frac(x)
    ax = -x if x < 0 else x
    if ax > 4:
        raise ValueError("_sin_cos_point_small requires |x| <= 4")
    # Use n_terms = 18 so remainder < 4^36 / 36! < 1.3e-20
    nt = max(n_terms, 18)
    x2 = x * x
    # cos(x) = sum_{k=0}^{nt-1} (-1)^k x^{2k} / (2k)!
    c_sum = Fraction(0)
    term = Fraction(1)
    for k in range(nt):
        c_sum += term if (k % 2 == 0) else -term
        term = term * x2 / ((2 * k + 1) * (2 * k + 2))
    c_rem = term if term >= 0 else -term
    # For |x| <= 4 and 2*nt >= 40, terms strictly decrease in magnitude after k >= 2,
    # so alternating series remainder is bounded in magnitude by |term|.
    cos_iv = Iv(c_sum - c_rem, c_sum + c_rem)

    # sin(x) = sum_{k=0}^{nt-1} (-1)^k x^{2k+1} / (2k+1)!
    s_sum = Fraction(0)
    term = x
    for k in range(nt):
        s_sum += term if (k % 2 == 0) else -term
        term = term * x2 / ((2 * k + 2) * (2 * k + 3))
    s_rem = term if term >= 0 else -term
    sin_iv = Iv(s_sum - s_rem, s_sum + s_rem)
    # Clamp to [-1, 1]
    sin_iv = Iv(max(Fraction(-1), sin_iv.lo), min(Fraction(1), sin_iv.hi))
    cos_iv = Iv(max(Fraction(-1), cos_iv.lo), min(Fraction(1), cos_iv.hi))
    return sin_iv.tighten(), cos_iv.tighten()


def _reduce_angle_iv(x):
    """Shift an interval x into [-pi, pi] using integer multiples of 2*PI_IV when needed."""
    if not isinstance(x, Iv):
        x = Iv(x)
    # Find integer k such that x.mid() - k * 2*pi is near 0
    k = int((x.mid() + PI_IV.mid()) // TWO_PI_IV.mid())
    if k != 0:
        x = x - k * TWO_PI_IV
    return x


def iv_sin_cos(x):
    """
    Certified interval enclosure of (sin(x), cos(x)) for any interval x of width <= pi/2.
    Evaluates exact Taylor enclosures at x.lo and x.hi and accounts for any critical points
    (multiples of pi/2) inside [x.lo, x.hi].
    """
    x = _reduce_angle_iv(x)
    if x.lo < Fraction(-4) or x.hi > Fraction(4):
        raise ValueError("iv_sin_cos angle out of reduced range [-4, 4]")
    s_lo, c_lo = _sin_cos_point_small(x.lo)
    s_hi, c_hi = _sin_cos_point_small(x.hi)
    s_min = min(s_lo.lo, s_hi.lo)
    s_max = max(s_lo.hi, s_hi.hi)
    c_min = min(c_lo.lo, c_hi.lo)
    c_max = max(c_lo.hi, c_hi.hi)

    # Check if critical points of sin (pi/2 + m*pi) or cos (m*pi) can lie in [x.lo, x.hi]
    for m in (-2, -1, 0, 1, 2):
        # sin critical point: pi/2 + m*pi
        cp_s = HALF_PI_IV + m * PI_IV
        if not (x.hi < cp_s.lo or x.lo > cp_s.hi):
            if m % 2 == 0:
                s_max = Fraction(1)
            else:
                s_min = Fraction(-1)
        # cos critical point: m*pi
        cp_c = m * PI_IV
        if not (x.hi < cp_c.lo or x.lo > cp_c.hi):
            if m % 2 == 0:
                c_max = Fraction(1)
            else:
                c_min = Fraction(-1)

    return Iv(s_min, s_max).tighten(), Iv(c_min, c_max).tighten()


def iv_sin(x):
    return iv_sin_cos(x)[0]


def iv_cos(x):
    return iv_sin_cos(x)[1]


# =============================================================================
# 3. Exact Vector / Matrix Helpers with Dimension Validation
# =============================================================================


def vec_dot(u, v):
    if len(u) != len(v):
        raise ValueError("vector dimension mismatch in vec_dot")
    acc = Iv(0)
    for a, b in zip(u, v, strict=True):
        ai = a if isinstance(a, Iv) else Iv(_to_frac(a))
        bi = b if isinstance(b, Iv) else Iv(_to_frac(b))
        acc = acc + ai * bi
    return acc


def quad_form(mat, v):
    """Compute exact interval enclosure of v^T mat v with strict dimension validation."""
    n = len(mat)
    if n == 0 or len(v) != n:
        raise ValueError("matrix/vector dimension mismatch in quad_form")
    for row in mat:
        if len(row) != n:
            raise ValueError("non-square matrix in quad_form")
    total = Iv(0)
    for i, row in enumerate(mat):
        vi = v[i] if isinstance(v[i], Iv) else Iv(_to_frac(v[i]))
        row_acc = Iv(0)
        for mij, vj_raw in zip(row, v, strict=True):
            vj = vj_raw if isinstance(vj_raw, Iv) else Iv(_to_frac(vj_raw))
            row_acc = row_acc + mij * vj
        total = total + vi * row_acc
    return total


# =============================================================================
# 4. Tian (ICML 2017) ReLU Kernel, L_12, L_21, Loss, Gradient, and Exact Hessian
# =============================================================================


def h_iv(t):
    """
    ReLU dual-activation kernel h(t) = (pi - t)*cos(t) + sin(t) for t in [0, pi].
    Uses exact monotonicity h'(t) = -(pi - t)*sin(t) <= 0 on [0, pi] to avoid
    interval wrapping blowup when t is a wide interval.
    """
    if not isinstance(t, Iv):
        t = Iv(t)
    if t.lo < 0 or t.hi > PI_IV.hi:
        raise ValueError("h_iv requires t in [0, pi]")

    def _h_point(v):
        v_iv = Iv(v)
        s, c = iv_sin_cos(v_iv)
        return (PI_IV - v_iv) * c + s

    # h is strictly decreasing on [0, pi], so h([lo, hi]) = [h(hi), h(lo)]
    h_at_hi = _h_point(t.hi)
    h_at_lo = _h_point(t.lo)
    return Iv(min(h_at_hi.lo, h_at_lo.lo), max(h_at_hi.hi, h_at_lo.hi)).tighten()


def angle_dist_iv(phi, ref):
    """
    Exact unsigned angular distance in [0, pi] between angles phi and ref.
    Handles exact +-pi enclosures cleanly by intersecting with [0, pi].
    """
    d = _reduce_angle_iv(phi - ref)
    if d.lo >= 0 and d.hi <= PI_IV.lo:
        return d
    if d.hi <= 0 and d.lo >= -PI_IV.lo:
        return -d
    if d.lo <= 0 <= d.hi and d.hi <= PI_IV.lo and d.lo >= -PI_IV.lo:
        return abs(d)
    # Near +pi (possibly straddling pi due to interval width of PI_IV)
    if d.lo > 0 and d.lo <= PI_IV.hi and d.hi >= PI_IV.lo and d.hi < TWO_PI_IV.lo:
        alt = TWO_PI_IV - d
        return Iv(min(d.lo, alt.lo), min(PI_IV.hi, max(d.hi, alt.hi))).tighten()
    # Near -pi (possibly straddling -pi due to interval width of PI_IV)
    if d.hi < 0 and d.hi >= -PI_IV.hi and d.lo <= -PI_IV.lo and d.lo > -TWO_PI_IV.lo:
        alt = TWO_PI_IV + d
        neg_d = -d
        return Iv(min(neg_d.lo, alt.lo), min(PI_IV.hi, max(neg_d.hi, alt.hi))).tighten()
    if d.lo > PI_IV.hi:
        return TWO_PI_IV - d
    if d.hi < -PI_IV.hi:
        return TWO_PI_IV + d
    raise ValueError("angle_dist_iv interval straddles branch cut +-pi")


def minus_hprime_iv(phi):
    """Compute -h'(phi) = (pi - |phi|) * sin(phi) for phi in (-pi, pi]."""
    if not isinstance(phi, Iv):
        phi = Iv(phi)
    if phi.lo >= 0 and phi.hi <= PI_IV.hi:
        return (PI_IV - phi) * iv_sin(phi)
    if phi.hi <= 0 and phi.lo >= -PI_IV.hi:
        return (PI_IV + phi) * iv_sin(phi)
    raise ValueError("minus_hprime_iv requires phi interval not straddling 0")


def F_theta_iv(theta, phi):
    """
    Compute F_theta(phi) = C0*(-h'(phi)) + C1*h(|phi|) + C2*h(angle(phi, theta))
    where C0 = pi^2 - h(theta)^2, C1 = (pi - theta)*sin(theta)*h(theta),
    C2 = -pi*(pi - theta)*sin(theta).
    """
    if not isinstance(theta, Iv):
        theta = Iv(theta)
    if not isinstance(phi, Iv):
        phi = Iv(phi)
    if theta.lo <= 0 or theta.hi >= PI_IV.lo:
        raise ValueError("F_theta_iv requires theta in (0, pi)")
    ht = h_iv(theta)
    s_th = iv_sin(theta)
    C0 = PI_IV.sqr() - ht.sqr()
    C1 = (PI_IV - theta) * s_th * ht
    C2 = -PI_IV * (PI_IV - theta) * s_th
    th1 = angle_dist_iv(phi, Iv(0))
    th2 = angle_dist_iv(phi, theta)
    return C0 * minus_hprime_iv(phi) + C1 * h_iv(th1) + C2 * h_iv(th2)


def L12_L21_alpha_beta_iv(theta, phi):
    """
    Compute (L12, L21, alpha, beta) directly from Tian (ICML 2017) Eq. (14)/(40)
    AND verify agreement with the signed formula L12 = (sin(theta)/(pi^2 - h(theta)^2)) * F_theta(phi).
    """
    if not isinstance(theta, Iv):
        theta = Iv(theta)
    if not isinstance(phi, Iv):
        phi = Iv(phi)
    if theta.lo <= 0 or theta.hi >= PI_IV.lo:
        raise ValueError("L12_L21_alpha_beta_iv requires theta in (0, pi)")
    th1 = angle_dist_iv(phi, Iv(0))
    th2 = angle_dist_iv(phi, theta)
    ht = h_iv(theta)
    s_th, c_th = iv_sin_cos(theta)
    det = PI_IV.sqr() - ht.sqr()
    h1 = h_iv(th1)
    h2 = h_iv(th2)
    alpha = (PI_IV * h1 - ht * h2) / det
    beta = (PI_IV * h2 - ht * h1) / det

    # Direct Eq. (14) / (40) of Tian (2017):
    # m*_{12} = (pi - th1)*cos(th2) + sin(th1)*cos(theta)
    # m_{12}  = [pi*cos(theta), (pi - theta) + sin(theta)*cos(theta)]^T
    mstar_12 = (PI_IV - th1) * iv_cos(th2) + iv_sin(th1) * c_th
    m12_1 = PI_IV * c_th
    m12_2 = (PI_IV - theta) + s_th * c_th
    L12_direct = mstar_12 - (alpha * m12_1 + beta * m12_2)

    # Signed F_theta formula:
    L12_signed = (s_th / det) * F_theta_iv(theta, phi)

    # Direct L_{21} from Eq. (14):
    # m*_{21} = (pi - th2)*cos(th1) + sin(th2)*cos(theta)
    # m_{21}  = [(pi - theta) + sin(theta)*cos(theta), pi*cos(theta)]^T
    mstar_21 = (PI_IV - th2) * iv_cos(th1) + iv_sin(th2) * c_th
    L21_direct = mstar_21 - (alpha * m12_2 + beta * m12_1)

    return L12_direct, L12_signed, L21_direct, alpha, beta


def pop_loss_inplane_iv(w1n, w2n, theta, phi1, phi2, lam):
    """
    Exact population squared loss J(w1, w2) = 1/2 E[(ReLU(w1.x)+ReLU(w2.x) - ReLU(w1*.x)-ReLU(w2*.x))^2]
    for w1 = (w1n, 0), w2 = w2n*(cos theta, sin theta),
    w1* = (cos phi1, sin phi1), w2* = lam*(cos phi2, sin phi2).
    """
    th1_1 = angle_dist_iv(phi1, Iv(0))
    th2_1 = angle_dist_iv(phi1, theta)
    th1_2 = angle_dist_iv(phi2, Iv(0))
    th2_2 = angle_dist_iv(phi2, theta)
    th_star = angle_dist_iv(phi1, phi2)

    inv2pi = Iv(1) / TWO_PI_IV
    q1 = Iv(Fraction(1, 4)) * (w1n.sqr() + w2n.sqr() + Iv(1) + lam.sqr())
    q2 = (
        w1n * w2n * h_iv(theta)
        + lam * h_iv(th_star)
        - w1n * h_iv(th1_1)
        - w1n * lam * h_iv(th1_2)
        - w2n * h_iv(th2_1)
        - w2n * lam * h_iv(th2_2)
    ) * inv2pi
    return q1 + q2


def exact_grad_inplane_iv(w1n, w2n, theta, phi1, phi2, lam):
    """Exact in-plane population gradient (g1x, g1y, g2x, g2y) in R^4."""
    s_th, c_th = iv_sin_cos(theta)
    s1, c1 = iv_sin_cos(phi1)
    s2, c2 = iv_sin_cos(phi2)
    e1 = [Iv(1), Iv(0)]
    e2 = [c_th, s_th]
    es1 = [c1, s1]
    es2 = [c2, s2]

    th1_1 = angle_dist_iv(phi1, Iv(0))
    th2_1 = angle_dist_iv(phi1, theta)
    th1_2 = angle_dist_iv(phi2, Iv(0))
    th2_2 = angle_dist_iv(phi2, theta)

    inv2pi = Iv(1) / TWO_PI_IV

    def grad_pair(eu, nu, ev, nv, th_uv):
        # 1/(2pi) * [ (pi - th_uv)*nv*ev + nv*sin(th_uv)*eu ]
        c_v = (PI_IV - th_uv) * nv * inv2pi
        c_u = nv * iv_sin(th_uv) * inv2pi
        return [c_v * ev[0] + c_u * eu[0], c_v * ev[1] + c_u * eu[1]]

    gp12 = grad_pair(e1, w1n, e2, w2n, theta)
    gp1s1 = grad_pair(e1, w1n, es1, Iv(1), th1_1)
    gp1s2 = grad_pair(e1, w1n, es2, lam, th1_2)
    g1 = [
        Iv(Fraction(1, 2)) * w1n * e1[k] + gp12[k] - gp1s1[k] - gp1s2[k]
        for k in range(2)
    ]

    gp21 = grad_pair(e2, w2n, e1, w1n, theta)
    gp2s1 = grad_pair(e2, w2n, es1, Iv(1), th2_1)
    gp2s2 = grad_pair(e2, w2n, es2, lam, th2_2)
    g2 = [
        Iv(Fraction(1, 2)) * w2n * e2[k] + gp21[k] - gp2s1[k] - gp2s2[k]
        for k in range(2)
    ]
    return g1 + g2


def exact_hess_blocks_iv(w1n, w2n, theta, phi1, phi2, lam):
    """
    Exact 4x4 in-plane Hessian H_in and 2x2 out-of-plane Hessian H_out
    for non-collinear, non-antiparallel in-plane configuration (theta in (0, pi)).
    """
    s_th, c_th = iv_sin_cos(theta)
    s1, c1 = iv_sin_cos(phi1)
    s2, c2 = iv_sin_cos(phi2)
    e1 = [Iv(1), Iv(0)]
    e2 = [c_th, s_th]
    es1 = [c1, s1]
    es2 = [c2, s2]

    th1_1 = angle_dist_iv(phi1, Iv(0))
    th2_1 = angle_dist_iv(phi1, theta)
    th1_2 = angle_dist_iv(phi2, Iv(0))
    th2_2 = angle_dist_iv(phi2, theta)
    inv2pi = Iv(1) / TWO_PI_IV

    def huu_in(eu, nu, nv, th_uv):
        # In R^2, for non-collinear u, v: H_{uu}^{in} pair(u,v) = (nv/(pi*nu))*sin(th_uv) * n_u n_u^T
        # where n_u = (-eu_y, eu_x) is unit vector orthogonal to eu in R^2!
        # Wait: n_u n_u^T is invariant under sign flip of n_u!
        perp = [-eu[1], eu[0]]
        coef = (nv / (PI_IV * nu)) * iv_sin(th_uv)
        return [[coef * perp[i] * perp[j] for j in range(2)] for i in range(2)]

    def huv_in(eu, ev, th_uv):
        # 1/(2pi) * [ (pi - th_uv) I + (ev eu^T + eu ev^T - cos(th_uv)*(ev ev^T + eu eu^T)) / sin(th_uv) ]
        s_uv, c_uv = iv_sin_cos(th_uv)
        mat = []
        for i in range(2):
            row = []
            for j in range(2):
                diag_term = (PI_IV - th_uv) if i == j else Iv(0)
                num = ev[i] * eu[j] + eu[i] * ev[j] - c_uv * (ev[i] * ev[j] + eu[i] * eu[j])
                row.append((diag_term + num / s_uv) * inv2pi)
            mat.append(row)
        return mat

    h11_12 = huu_in(e1, w1n, w2n, theta)
    h11_s1 = huu_in(e1, w1n, Iv(1), th1_1)
    h11_s2 = huu_in(e1, w1n, lam, th1_2)
    H11 = [
        [
            (Iv(Fraction(1, 2)) if i == j else Iv(0)) + h11_12[i][j] - h11_s1[i][j] - h11_s2[i][j]
            for j in range(2)
        ]
        for i in range(2)
    ]

    h22_21 = huu_in(e2, w2n, w1n, theta)
    h22_s1 = huu_in(e2, w2n, Iv(1), th2_1)
    h22_s2 = huu_in(e2, w2n, lam, th2_2)
    H22 = [
        [
            (Iv(Fraction(1, 2)) if i == j else Iv(0)) + h22_21[i][j] - h22_s1[i][j] - h22_s2[i][j]
            for j in range(2)
        ]
        for i in range(2)
    ]

    H12 = huv_in(e1, e2, theta)
    H_in = [[Iv(0) for _ in range(4)] for _ in range(4)]
    for i in range(2):
        for j in range(2):
            H_in[i][j] = H11[i][j]
            H_in[i + 2][j + 2] = H22[i][j]
            H_in[i][j + 2] = H12[i][j]
            H_in[j + 2][i] = H12[i][j]

    # Exact 2x2 out-of-plane block H_out:
    # diag_1 = 1/2 + (1/(2pi*w1n))*(w2n*sin(theta) - 1*sin(th1_1) - lam*sin(th1_2))
    # diag_2 = 1/2 + (1/(2pi*w2n))*(w1n*sin(theta) - 1*sin(th2_1) - lam*sin(th2_2))
    # off    = (pi - theta)/(2pi)
    d1 = Iv(Fraction(1, 2)) + (w2n * s_th - iv_sin(th1_1) - lam * iv_sin(th1_2)) / (TWO_PI_IV * w1n)
    d2 = Iv(Fraction(1, 2)) + (w1n * s_th - iv_sin(th2_1) - lam * iv_sin(th2_2)) / (TWO_PI_IV * w2n)
    off = (PI_IV - theta) * inv2pi
    H_out = [[d1, off], [off, d2]]
    return H_in, H_out


# =============================================================================
# 5. Verification Suites for Theorems 1-4 + Negative Controls
# =============================================================================


def verify_interval_engine_and_negative_controls():
    print("--- [0] Interval Engine Self-Checks & Negative Controls ---")
    check(PI_IV.width() < Fraction(1, 10**23), "Machin pi enclosure width < 1e-23")
    check(
        PI_IV.lo > Fraction(31415926535897932384626, 10**22)
        and PI_IV.hi < Fraction(31415926535897932384627, 10**22),
        "pi enclosure matches 23 decimal digits",
    )
    for num, den in [(1, 6), (1, 4), (1, 3), (1, 2), (2, 3), (5, 6), (-1, 3), (-3, 4)]:
        x = Fraction(num, den) * PI_IV
        s, c = iv_sin_cos(x)
        one_iv = s.sqr() + c.sqr()
        check(one_iv.lo <= 1 <= one_iv.hi and one_iv.width() < Fraction(1, 10**20), f"Pythagorean identity at {num}/{den} pi")

    # Verify strict monotonicity of h on [0, pi] via strict interval separation cur.lo > nxt.hi
    prev = h_iv(Iv(0))
    for k in range(1, 13):
        cur = h_iv(Fraction(k, 12) * PI_IV)
        check(prev.lo > cur.hi, f"strict h monotonicity step {k}: h({k-1}/12 pi) > h({k}/12 pi)")
        prev = cur

    # Negative controls matching exact error substrings
    expect_value_error(lambda: Iv(2, 1), "invalid interval: lo > hi", "inverted interval")
    expect_value_error(lambda: Iv(1) / Iv(-1, 1), "interval division by zero", "division by zero")
    expect_value_error(lambda: iv_sqrt(Iv(-1, 1)), "iv_sqrt requires nonnegative interval", "sqrt negative")
    expect_value_error(lambda: vec_dot([Iv(1)], [Iv(1), Iv(2)]), "vector dimension mismatch", "vec_dot mismatch")
    expect_value_error(lambda: quad_form([[Iv(1), Iv(0)]], [Iv(1)]), "non-square matrix", "non-square quad_form")
    expect_value_error(lambda: F_theta_iv(Iv(0), Iv(1)), "requires theta in (0, pi)", "theta=0 boundary")
    expect_value_error(lambda: F_theta_iv(PI_IV, Iv(1)), "requires theta in (0, pi)", "theta=pi boundary")


def verify_theorem_1():
    print("--- [1] Theorem 1: Conjecture 1 of Tian (2017), Sign-Matching Proof & Eq. (45) Bug ---")
    # 1a. Verify Delta_0(theta) > 0, F_theta'(0) > 0, F_theta'(theta) <= -pi*(pi-theta)*(sin theta - theta cos theta) < 0
    theta_fracs = [
        Fraction(1, 100), Fraction(1, 20), Fraction(1, 12), Fraction(1, 6),
        Fraction(1, 4), Fraction(1, 3), Fraction(5, 12), Fraction(1, 2),
        Fraction(7, 12), Fraction(2, 3), Fraction(3, 4), Fraction(5, 6),
        Fraction(11, 12), Fraction(19, 20), Fraction(99, 100),
    ]
    for tf in theta_fracs:
        th = tf * PI_IV
        ht = h_iv(th)
        s_th, c_th = iv_sin_cos(th)
        C0 = PI_IV.sqr() - ht.sqr()
        delta0 = C0 - PI_IV * (PI_IV - th) * s_th.sqr()
        check(delta0.is_pos(), f"Lemma 1.2: Delta_0({tf}*pi) > 0")

        fp0 = PI_IV * (C0 - (PI_IV - th).sqr() * s_th.sqr())
        check(fp0.is_pos(), f"Theorem 1: F'_theta(0) > 0 at theta={tf}*pi")

        fp_th = C0 * ((PI_IV - th) * c_th - s_th) - (PI_IV - th).sqr() * s_th.sqr() * ht
        ub_th = -PI_IV * (PI_IV - th) * (s_th - th * c_th)
        check(ub_th.is_neg() and fp_th.hi < ub_th.lo, f"Theorem 1: F'_theta(theta) < -pi(pi-theta)(sin theta - theta cos theta) < 0 at theta={tf}*pi")

    # 1b. Stress-grid certification of Conjecture 1 (both L12 and L21) + exact agreement of Eq. (14) and signed F_theta
    grid_thetas = [Fraction(k, 12) for k in range(1, 12)]  # 11 angles in (0, pi)
    grid_phis = [Fraction(m, 12) for m in range(-11, 13)]  # 24 angles in (-pi, pi]
    interior_checked = 0
    exterior_checked = 0
    boundary_checked = 0
    for tf in grid_thetas:
        th = tf * PI_IV
        for pf in grid_phis:
            phi = pf * PI_IV
            l12_d, l12_s, l21_d, _, _ = L12_L21_alpha_beta_iv(th, phi)
            diff = l12_d - l12_s
            check(diff.contains_zero() and diff.width() < Fraction(1, 10**14), f"consistency: Eq.(14)-signed F_theta encloses 0 at ({tf},{pf})")
            if pf == 0 or pf == tf:
                check(l12_d.contains_zero() and l21_d.contains_zero(), f"consistency: boundary L12,L21 enclose 0 at ({tf},{pf})")
                boundary_checked += 1
            elif 0 < pf < tf:
                check(l12_d.is_pos() and l21_d.is_pos(), f"interior L12>0, L21>0 at ({tf},{pf})")
                interior_checked += 1
            else:
                check(l12_d.is_neg() and l21_d.is_neg(), f"exterior L12<0, L21<0 at ({tf},{pf})")
                exterior_checked += 1
    check(interior_checked == 55 and exterior_checked == 187 and boundary_checked == 22, "complete 11x24 grid partition counts")

    # 1c. Certify the dual sign-matching witness Psi_theta(x) * D_phi(x) at theta = pi/2
    th = HALF_PI_IV
    ht = h_iv(th)
    s_th = iv_sin(th)
    C0 = PI_IV.sqr() - ht.sqr()
    C1 = (PI_IV - th) * s_th * ht
    C2 = -PI_IV * (PI_IV - th) * s_th

    def psi_th(x_iv):
        # Sound piecewise evaluator on (-pi/2, pi) for theta = pi/2:
        # On (-pi/2, 0]: cos x > 0, sin x <= 0 -> C0*sin x + C1*cos x
        # On [0, pi/2):  cos x > 0, sin x >= 0 -> (C0 + C2)*sin x + C1*cos x
        # On (pi/2, pi): cos x < 0, sin x > 0  -> C2*sin x
        # Splits continuously across the seam x = 0 and rejects intervals crossing the jump seam pi/2 or leaving (-pi/2, pi).
        if not isinstance(x_iv, Iv):
            x_iv = Iv(x_iv)
        if x_iv.lo <= -HALF_PI_IV.lo or x_iv.hi >= PI_IV.lo:
            raise ValueError("psi_th: interval leaves certified open domain (-pi/2, pi)")
        if x_iv.hi < HALF_PI_IV.lo:
            if x_iv.hi <= 0:
                sx, cx = iv_sin_cos(x_iv)
                return C0 * sx + C1 * cx
            if x_iv.lo >= 0:
                sx, cx = iv_sin_cos(x_iv)
                return (C0 + C2) * sx + C1 * cx
            # Interval crosses the continuous seam x = 0: split and take exact hull
            left_iv = Iv(x_iv.lo, Fraction(0))
            right_iv = Iv(Fraction(0), x_iv.hi)
            s_l, c_l = iv_sin_cos(left_iv)
            s_r, c_r = iv_sin_cos(right_iv)
            v_l = C0 * s_l + C1 * c_l
            v_r = (C0 + C2) * s_r + C1 * c_r
            return Iv(min(v_l.lo, v_r.lo), max(v_l.hi, v_r.hi))
        if x_iv.lo > HALF_PI_IV.hi:
            return C2 * iv_sin(x_iv)
        raise ValueError("psi_th: interval crosses jump discontinuity at pi/2")

    # Seam-crossing soundness & jump-seam negative control for psi_th:
    psi_zero_seam = psi_th(Iv(Fraction(-1, 100), Fraction(1, 100)))
    # At x = 0, Psi_{pi/2}(0) = C1 = (pi/2)*1*h(pi/2) = (pi/2)*1 = pi/2
    check((psi_zero_seam - HALF_PI_IV).contains_zero(), "psi_th seam-split soundness: Iv(-1/100, 1/100) encloses Psi_{pi/2}(0) = pi/2")
    _jump_caught = False
    try:
        psi_th(Iv(Fraction(15, 10), Fraction(16, 10)))
    except ValueError as exc:
        _jump_caught = "jump discontinuity at pi/2" in str(exc)
    check(_jump_caught, "psi_th negative control: rejects interval crossing jump seam at pi/2")

    # At theta = pi/2: seam is x = 0 where Psi(0) = C1 = (pi/2)*1 > 0, and Psi(-pi/2) = -C0 < 0,
    # so unique zero x_* lies in (-pi/2, 0) where tan(x_*) = -C1/C0.
    # Certify x_* in (-0.18, -0.17) via IVT on Psi_th!
    x_lo = Iv(Fraction(-18, 100))
    x_hi = Iv(Fraction(-17, 100))
    check(psi_th(x_lo).is_neg() and psi_th(x_hi).is_pos(), "Psi_{pi/2} unique sign-change root bracketed in (-0.18, -0.17)")
    # Refine bracket to width < 1e-12 by exact bisection
    lo_f, hi_f = Fraction(-18, 100), Fraction(-17, 100)
    for _ in range(40):
        mid_f = (lo_f + hi_f) / 2
        if psi_th(Iv(mid_f)).is_neg():
            lo_f = mid_f
        else:
            hi_f = mid_f
    x_star = Iv(lo_f, hi_f)
    check(psi_th(Iv(lo_f)).is_neg() and psi_th(Iv(hi_f)).is_pos(), "tight certified bracket for x_*(pi/2)")

    # Verify Psi_theta(x) * D_phi(x) sign across all three blocks for interior (pi/4), upper ext (3pi/4), lower ext (-pi/4)
    def f_relu(x_iv, p_iv):
        c = iv_cos(x_iv - p_iv)
        if c.lo >= 0:
            return c
        if c.hi <= 0:
            return Iv(0)
        return Iv(Fraction(0), c.hi)

    sample_xs = [
        ("BlockA", Iv(Fraction(-1, 1))),
        ("BlockB", Iv(Fraction(1, 2))),
        ("BlockC", Iv(Fraction(2, 1))),
    ]
    for case_name, phi_iv, want_pos in [
        ("interior_pi/4", Fraction(1, 4) * PI_IV, True),
        ("upper_ext_3pi/4", Fraction(3, 4) * PI_IV, False),
        ("lower_ext_-pi/4", Fraction(-1, 4) * PI_IV, False),
    ]:
        s_phi = iv_sin(phi_iv)
        lam2 = (s_phi / s_th) if s_phi.lo >= 0 else Iv(0)
        lam1 = (f_relu(x_star, phi_iv) - lam2 * f_relu(x_star, th)) / iv_cos(x_star)
        for blk_name, xv in sample_xs:
            dx = f_relu(xv, phi_iv) - lam1 * f_relu(xv, Iv(0)) - lam2 * f_relu(xv, th)
            prod = psi_th(xv) * dx
            if want_pos:
                check(prod.lo >= 0, f"sign-matching {case_name} {blk_name}: Psi*D >= 0")
                if blk_name == "BlockC":
                    check(prod.is_pos(), f"sign-matching {case_name} BlockC: strict Psi*D > 0")
            else:
                check(prod.hi <= 0, f"sign-matching {case_name} {blk_name}: Psi*D <= 0")
                if (case_name == "upper_ext_3pi/4" and blk_name == "BlockC") or (
                    case_name == "lower_ext_-pi/4" and blk_name == "BlockA"
                ):
                    check(prod.is_neg(), f"sign-matching {case_name} {blk_name}: strict Psi*D < 0")

    # 1d. Certify sign error in Tian's Supplementary Material Eq. (45) at (theta, phi) = (pi/2, -pi/3)
    th_bug = HALF_PI_IV
    phi_bug = Fraction(-1, 3) * PI_IV
    l12_true, _, _, _, beta_bug = L12_L21_alpha_beta_iv(th_bug, phi_bug)
    th1_bug = angle_dist_iv(phi_bug, Iv(0))  # +pi/3
    # Tian Supp. Eq. (45) wrote (pi - th1*)*sin(th1*) - [(pi - theta)*sin(theta)]*beta
    u12_eq45_buggy = (PI_IV - th1_bug) * iv_sin(th1_bug) - (PI_IV - th_bug) * iv_sin(th_bug) * beta_bug
    l12_eq45_buggy = iv_sin(th_bug) * u12_eq45_buggy
    check(l12_true.is_neg() and l12_eq45_buggy.is_pos(), "Tian Supp. Eq. (45) sign error certified at (pi/2, -pi/3): true L12 < 0, Eq.(45) > 0")


def verify_theorem_2():
    print("--- [2] Theorem 2: Unconditional Theorem 4 & Degenerate Boundaries (theta in {0, pi}) ---")
    # 2a. Non-criticality stress fixtures for unequal-norm teachers in all 3 forbidden configurations
    th = Fraction(1, 2) * PI_IV
    # (i) Both w1*, w2* strictly inside Cone(e1, e2), unequal norms (1, 3/2)
    l12_a, _, _, _, _ = L12_L21_alpha_beta_iv(th, Fraction(1, 6) * PI_IV)
    l12_b, _, _, _, _ = L12_L21_alpha_beta_iv(th, Fraction(1, 3) * PI_IV)
    check((l12_a + Fraction(3, 2) * l12_b).is_pos(), "Theorem 2(i): both teachers inside Cone => L12 sum > 0")
    # (ii) Both w1*, w2* strictly outside Cone(e1, e2), unequal norms (1, 5/4)
    l12_c, _, _, _, _ = L12_L21_alpha_beta_iv(th, Fraction(3, 4) * PI_IV)
    l12_d, _, _, _, _ = L12_L21_alpha_beta_iv(th, Fraction(-1, 3) * PI_IV)
    check((l12_c + Fraction(5, 4) * l12_d).is_neg(), "Theorem 2(ii): both teachers outside Cone => L12 sum < 0")
    # (iii) One teacher on boundary (phi=0), one off boundary (phi=pi/4 or -pi/4)
    l12_bnd, _, _, _, _ = L12_L21_alpha_beta_iv(th, Iv(0))
    l12_in, _, _, _, _ = L12_L21_alpha_beta_iv(th, Fraction(1, 4) * PI_IV)
    l12_out, _, _, _, _ = L12_L21_alpha_beta_iv(th, Fraction(-1, 4) * PI_IV)
    check(l12_bnd.contains_zero() and (l12_bnd + l12_in).is_pos() and (l12_bnd + l12_out).is_neg(), "Theorem 2(iii): one on boundary + one off boundary cannot be critical")

    # 2b. Degenerate collinear boundary (theta = 0): counterexamples to literal "w1 != w2"
    # Equal-norm orthogonal teachers w1* = (1, 0), w2* = (0, 1); e_pos = (cos pi/4, sin pi/4), e_neg = (-cos pi/4, -sin pi/4)
    # Positive-cone collinear critical point with w1 != w2: ||w1|| = (1/3)*S_pos, ||w2|| = (2/3)*S_pos
    # Negative-cone collinear critical point (BOTH w1, w2 strictly OUTSIDE Cone(w1*, w2*)!) with w1 != w2:
    # ||w1|| = (1/3)*S_neg, ||w2|| = (2/3)*S_neg
    s_pos = (Iv(2) / PI_IV) * h_iv(Fraction(1, 4) * PI_IV)
    s_neg = (Iv(2) / PI_IV) * h_iv(Fraction(3, 4) * PI_IV)
    check(s_pos.is_pos() and s_neg.is_pos(), "Theorem 2 collinear boundary: positive-cone and negative-cone collinear magnitudes > 0")
    for label_c, phi_e, total_w in [
        ("positive-cone bisector", Fraction(1, 4) * PI_IV, s_pos),
        ("negative-cone bisector (both outside Cone)", Fraction(-3, 4) * PI_IV, s_neg),
    ]:
        se, ce = iv_sin_cos(phi_e)
        e_vec = [ce, se]
        th1 = angle_dist_iv(phi_e, Iv(0))
        th2 = angle_dist_iv(phi_e, HALF_PI_IV)
        # Full 2D normal equation: pi*(||w1|| + ||w2||)*e == (pi - th1)*(1,0) + sin(th1)*e + (pi - th2)*(0,1) + sin(th2)*e
        res_x = PI_IV * total_w * e_vec[0] - ((PI_IV - th1) * Iv(1) + iv_sin(th1) * e_vec[0] + iv_sin(th2) * e_vec[0])
        res_y = PI_IV * total_w * e_vec[1] - (iv_sin(th1) * e_vec[1] + (PI_IV - th2) * Iv(1) + iv_sin(th2) * e_vec[1])
        check(
            res_x.contains_zero() and res_y.contains_zero()
            and res_x.width() < Fraction(1, 10**14) and res_y.width() < Fraction(1, 10**14),
            f"consistency: Theorem 2 collinear ({label_c}) 2D normal equation residual encloses 0",
        )

    # Unequal-norm collinear critical direction (alpha = pi/2, lambda = 2) certified via IVT on p(t) - 2*p(pi/2 - t)
    def p_fn(t_iv):
        return (PI_IV - t_iv) * iv_sin(t_iv)

    check(
        (p_fn(Fraction(1, 16) * PI_IV) - Iv(2) * p_fn(Fraction(7, 16) * PI_IV)).is_neg()
        and (p_fn(Fraction(7, 16) * PI_IV) - Iv(2) * p_fn(Fraction(1, 16) * PI_IV)).is_pos(),
        "Theorem 2 collinear unequal-norm (alpha=pi/2, lam=2): IVT certifies interior critical direction",
    )

    # Certify obtuse multi-root collinear phenomenon for alpha = 3*pi/4 > alpha_star, lam = 1:
    alpha_obt = Fraction(3, 4) * PI_IV
    t_a = Fraction(1, 8) * PI_IV
    t_b = Fraction(3, 8) * PI_IV - Fraction(1, 100)  # just left of midpoint 3*pi/8
    check((p_fn(t_a) - p_fn(alpha_obt - t_a)).is_neg(), "obtuse collinear multi-root: p(t_a) < p(alpha - t_a)")
    check((p_fn(t_b) - p_fn(alpha_obt - t_b)).is_pos(), "obtuse collinear multi-root: p(t_b) > p(alpha - t_b) => off-bisector root in (t_a, t_b)")

    # 2c. Degenerate antiparallel boundary (theta = pi, e2 = -e1):
    # Equal-norm teachers at phi1 = +alpha/2, phi2 = -alpha/2, ||w1*|| = ||w2*|| = 1
    for af in [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)]:
        half_a = (af / 2) * PI_IV
        w1n = (Iv(2) / PI_IV) * h_iv(half_a)
        w2n = (Iv(2) / PI_IV) * h_iv(PI_IV - half_a)
        check(w1n.is_pos() and w2n.is_pos(), f"Theorem 2 antiparallel (alpha={af}*pi): w1 > 0, w2 > 0")
        # Direct population gradient check for e1=(1,0), e2=(-1,0):
        # Note pair(w1, w2) = 0 since h(pi) = 0, and grad_w1 pair(w1, w2) = 0!
        # Wait: verify exact normal eq: pi*w1n*e1 = (pi - half_a)*(es1 + es2) + 2*sin(half_a)*e1
        # Since es1 + es2 = 2*cos(half_a)*e1, RHS = 2*((pi - half_a)*cos(half_a) + sin(half_a))*e1 = 2*h(half_a)*e1 = pi*w1n*e1!
        s_ha, c_ha = iv_sin_cos(half_a)
        rad1 = PI_IV * w1n - Iv(2) * ((PI_IV - half_a) * c_ha + s_ha)
        rad2 = PI_IV * w2n - Iv(2) * (half_a * (-c_ha) + s_ha)
        check(rad1.contains_zero() and rad2.contains_zero(), f"consistency: Theorem 2 antiparallel (alpha={af}*pi) normal eq residual encloses 0")
        # Loss J > 0 (since w1, w2 are antiparallel while teachers have angle alpha in (0, pi)):
        inv2pi = Iv(1) / TWO_PI_IV
        loss_ap = (
            Iv(Fraction(1, 4)) * (w1n.sqr() + w2n.sqr() + Iv(2))
            + (h_iv(af * PI_IV) - Iv(2) * w1n * h_iv(half_a) - Iv(2) * w2n * h_iv(PI_IV - half_a)) * inv2pi
        )
        check(loss_ap.is_pos(), f"Theorem 2 antiparallel (alpha={af}*pi): strictly non-global J > 0")


def verify_theorem_3():
    print("--- [3] Theorem 3: Open Interlacing Problem (Opposite-Bisector, Orthogonal, Acute Witnesses) ---")
    # 3a. Exact opposite-bisector identity: F_theta(theta/2) + F_theta(theta/2 - pi) == (pi - h(theta))*(pi - theta)*sin(theta/2)*(theta - sin theta) > 0
    for tf in [Fraction(1, 12), Fraction(1, 6), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(5, 6), Fraction(11, 12)]:
        th = tf * PI_IV
        p1 = th / 2
        p2 = p1 - PI_IV
        f1 = F_theta_iv(th, p1)
        f2 = F_theta_iv(th, p2)
        rhs = (PI_IV - h_iv(th)) * (PI_IV - th) * iv_sin(p1) * (th - iv_sin(th))
        check(rhs.is_pos(), f"Theorem 3(b) opposite-bisector RHS > 0 at theta={tf}*pi")
        diff = (f1 + f2) - rhs
        check(diff.contains_zero() and diff.width() < Fraction(1, 10**14), f"consistency: Theorem 3(b) opposite-bisector identity residual encloses 0 at theta={tf}*pi")
        lam = -f1 / f2
        check(lam.lo > 1, f"Theorem 3(b) strict asymmetry lambda(theta) > 1 at theta={tf}*pi")

    # Verify exact gradient = 0, loss > 0, and strict in-plane saddle at theta = pi/2 opposite-bisector
    th_ob = HALF_PI_IV
    p1_ob = Fraction(1, 4) * PI_IV
    p2_ob = Fraction(-3, 4) * PI_IV
    l12_1, _, l21_1, a1, b1 = L12_L21_alpha_beta_iv(th_ob, p1_ob)
    l12_2, _, l21_2, a2, b2 = L12_L21_alpha_beta_iv(th_ob, p2_ob)
    check((l12_1 - l21_1).contains_zero() and (l12_2 - l21_2).contains_zero(), "consistency: opposite-bisector symmetry L12 - L21 encloses 0")
    lam_ob = -l12_1 / l12_2
    w1_ob = a1 + lam_ob * a2
    w2_ob = b1 + lam_ob * b2
    check(w1_ob.is_pos() and w2_ob.is_pos() and (w1_ob - w2_ob).contains_zero(), "consistency: opposite-bisector pi/2 w1, w2 > 0 and w1 - w2 encloses 0")
    g_ob = exact_grad_inplane_iv(w1_ob, w2_ob, th_ob, p1_ob, p2_ob, lam_ob)
    check(all(comp.contains_zero() and comp.width() < Fraction(1, 10**14) for comp in g_ob), "consistency: opposite-bisector pi/2 4D grad residual encloses 0")
    loss_ob = pop_loss_inplane_iv(w1_ob, w2_ob, th_ob, p1_ob, p2_ob, lam_ob)
    check(loss_ob.is_pos(), "opposite-bisector pi/2: non-global loss J > 0")
    Hin_ob, _ = exact_hess_blocks_iv(w1_ob, w2_ob, th_ob, p1_ob, p2_ob, lam_ob)
    v_ob = [Fraction(-2706, 10000), Fraction(-6533, 10000), Fraction(6533, 10000), Fraction(2706, 10000)]
    q_ob = quad_form(Hin_ob, v_ob)
    check(q_ob.hi < Fraction(-1, 4), "opposite-bisector pi/2: certified strict saddle v^T H_in v < -1/4")

    # 3b. Orthogonal-teacher (angle = pi/2) interlacing critical point at theta = pi/18 (10 deg)
    # Certify root of g_orth(phi1) = R(th, phi1) - R(th, phi1 + pi/2) via strict interval IVT
    th_orth = Fraction(1, 18) * PI_IV
    p1_orth_lo = Fraction(1336673414, 10**10)
    p1_orth_hi = Fraction(1336673415, 10**10)
    check(p1_orth_lo > 0 and p1_orth_hi < th_orth.lo, "orthogonal witness: bracket strictly inside (0, pi/18)")

    def g_gap(th_iv, p1_iv, delta_ang):
        x1, _, y1, _, _ = L12_L21_alpha_beta_iv(th_iv, p1_iv)
        x2, _, y2, _, _ = L12_L21_alpha_beta_iv(th_iv, p1_iv + delta_ang)
        return (x1 / y1) - (x2 / y2)

    g_lo = g_gap(th_orth, Iv(p1_orth_lo), HALF_PI_IV)
    g_hi = g_gap(th_orth, Iv(p1_orth_hi), HALF_PI_IV)
    check(g_lo.is_pos() and g_hi.is_neg(), "Theorem 3(c) orthogonal witness: strict IVT sign change on [p1_lo, p1_hi]")

    p1_orth_box = Iv(p1_orth_lo, p1_orth_hi)
    p2_orth_box = p1_orth_box + HALF_PI_IV
    check(p2_orth_box.lo > th_orth.hi and p2_orth_box.hi < PI_IV.lo, "orthogonal witness: phi2 strictly in exterior (theta, pi)")
    x1, _, _, a1, b1 = L12_L21_alpha_beta_iv(th_orth, p1_orth_box)
    x2, _, _, a2, b2 = L12_L21_alpha_beta_iv(th_orth, p2_orth_box)
    lam_orth = -x1 / x2
    w1_orth = a1 + lam_orth * a2
    w2_orth = b1 + lam_orth * b2
    check(lam_orth.lo > Fraction(32, 1000) and lam_orth.hi < Fraction(33, 1000), "orthogonal witness: lambda in (0.032, 0.033)")
    check(w1_orth.lo > Fraction(14, 100) and w2_orth.lo > Fraction(86, 100), "orthogonal witness: w1 > 0.14, w2 > 0.86 across entire box")
    loss_orth = pop_loss_inplane_iv(w1_orth, w2_orth, th_orth, p1_orth_box, p2_orth_box, lam_orth)
    check(loss_orth.is_pos(), "orthogonal witness: strictly positive non-global loss J > 0 across box")
    Hin_orth, _ = exact_hess_blocks_iv(w1_orth, w2_orth, th_orth, p1_orth_box, p2_orth_box, lam_orth)
    v_orth = [Fraction(-7029, 10000), Fraction(-784, 10000), Fraction(7030, 10000), Fraction(748, 10000)]
    q_orth = quad_form(Hin_orth, v_orth)
    check(q_orth.hi < Fraction(-6, 10**5), "orthogonal witness: certified strict saddle v^T H_in v < -6e-5 across entire box")

    # 3c. Acute-teacher (angle = pi/3 = 60 deg) interlacing critical point at theta = pi/36 (5 deg)
    th_ac = Fraction(1, 36) * PI_IV
    third_pi = Fraction(1, 3) * PI_IV
    p1_ac_lo = Fraction(729546816, 10**10)
    p1_ac_hi = Fraction(729546817, 10**10)
    check(p1_ac_lo > 0 and p1_ac_hi < th_ac.lo, "acute witness: bracket strictly inside (0, pi/36)")
    ga_lo = g_gap(th_ac, Iv(p1_ac_lo), third_pi)
    ga_hi = g_gap(th_ac, Iv(p1_ac_hi), third_pi)
    check(ga_lo.is_pos() and ga_hi.is_neg(), "Theorem 3(c) acute 60-deg witness: strict IVT sign change on [p1_lo, p1_hi]")

    p1_ac_box = Iv(p1_ac_lo, p1_ac_hi)
    p2_ac_box = p1_ac_box + third_pi
    check(p2_ac_box.lo > th_ac.hi and p2_ac_box.hi < PI_IV.lo, "acute witness: phi2 strictly in exterior (theta, pi)")
    x1, _, _, a1, b1 = L12_L21_alpha_beta_iv(th_ac, p1_ac_box)
    x2, _, _, a2, b2 = L12_L21_alpha_beta_iv(th_ac, p2_ac_box)
    lam_ac = -x1 / x2
    w1_ac = a1 + lam_ac * a2
    w2_ac = b1 + lam_ac * b2
    check(lam_ac.lo > Fraction(14, 1000) and lam_ac.hi < Fraction(15, 1000), "acute witness: lambda in (0.014, 0.015)")
    check(w1_ac.lo > Fraction(7, 100) and w2_ac.lo > Fraction(93, 100), "acute witness: w1 > 0.07, w2 > 0.93 across entire box")
    loss_ac = pop_loss_inplane_iv(w1_ac, w2_ac, th_ac, p1_ac_box, p2_ac_box, lam_ac)
    check(loss_ac.is_pos(), "acute witness: strictly positive non-global loss J > 0 across box")
    Hin_ac, _ = exact_hess_blocks_iv(w1_ac, w2_ac, th_ac, p1_ac_box, p2_ac_box, lam_ac)
    v_ac = [Fraction(-7059, 10000), Fraction(-415, 10000), Fraction(7059, 10000), Fraction(406, 10000)]
    q_ac = quad_form(Hin_ac, v_ac)
    check(q_ac.hi < Fraction(-8, 10**6), "acute witness: certified strict saddle v^T H_in v < -8e-6 across entire box")


def verify_theorem_4():
    print("--- [4] Theorem 4: Equal-Norm Obtuse Interlacing Witness via Poincare-Miranda & Strict Saddle ---")
    # 4a. Certify alpha_star solving tan(alpha/2) = pi - alpha/2 (equiv. sin(t) - (pi - t)*cos(t) = 0, t = alpha/2)
    t_lo = Iv(Fraction(11128348, 10**7))
    t_hi = Iv(Fraction(11128349, 10**7))
    def eq_astar(t_iv):
        s, c = iv_sin_cos(t_iv)
        return s - (PI_IV - t_iv) * c
    check(eq_astar(t_lo).is_neg() and eq_astar(t_hi).is_pos(), "Theorem 4: alpha_star/2 bracketed in (1.1128348, 1.1128349) rad")
    alpha_star_box = Iv(2 * t_lo.lo, 2 * t_hi.hi)

    # 4b. Preconditioned Poincare-Miranda certification of equal-norm (lambda = 1) interlacing critical point at theta = pi/2!
    # Map Phi(phi1, phi2) = (L12(pi/2, phi1) + L12(pi/2, phi2), L21(pi/2, phi1) + L21(pi/2, phi2))
    # Precondition by p(u1, u2) = p0 + r * A * (u1, u2) on [-1, 1]^2 where A approximates J(p0)^{-1}
    th = HALF_PI_IV
    p0_1 = Fraction(452190602416, 10**12)
    p0_2 = Fraction(-2272687580815, 10**12)
    r = Fraction(1, 10**8)
    # Exact rational invertible matrix A ~ J^{-1} = [[0.486627, 0.634679], [-0.659024, 0.506178]]
    a11, a12 = Fraction(486627, 10**6), Fraction(634679, 10**6)
    a21, a22 = Fraction(-659024, 10**6), Fraction(506178, 10**6)
    det_A = a11 * a22 - a12 * a21
    check(det_A > 0, "Poincare-Miranda preconditioning matrix A is nonsingular (det A > 0)")

    def phi_tilde(u1_iv, u2_iv):
        ph1 = Iv(p0_1) + r * (a11 * u1_iv + a12 * u2_iv)
        ph2 = Iv(p0_2) + r * (a21 * u1_iv + a22 * u2_iv)
        x1, _, y1, _, _ = L12_L21_alpha_beta_iv(th, ph1)
        x2, _, y2, _, _ = L12_L21_alpha_beta_iv(th, ph2)
        return x1 + x2, y1 + y2

    # Check the 4 faces of [-1, 1]^2 using 8 subintervals per face to eliminate interval wrapping:
    # Face u1 = -1: Phi_1 < 0; Face u1 = +1: Phi_1 > 0
    # Face u2 = -1: Phi_2 < 0; Face u2 = +1: Phi_2 > 0
    n_sub = 8
    for k in range(n_sub):
        sub_iv = Iv(Fraction(-n_sub + 2 * k, n_sub), Fraction(-n_sub + 2 * (k + 1), n_sub))
        f1_neg, _ = phi_tilde(Iv(-1), sub_iv)
        f1_pos, _ = phi_tilde(Iv(1), sub_iv)
        _, f2_neg = phi_tilde(sub_iv, Iv(-1))
        _, f2_pos = phi_tilde(sub_iv, Iv(1))
        check(f1_neg.is_neg() and f1_pos.is_pos(), f"Poincare-Miranda Face 1 subinterval {k}: Phi_1(-1, u2) < 0 < Phi_1(+1, u2)")
        check(f2_neg.is_neg() and f2_pos.is_pos(), f"Poincare-Miranda Face 2 subinterval {k}: Phi_2(u1, -1) < 0 < Phi_2(u1, +1)")

    unit_iv = Iv(-1, 1)
    # Enclosure of the entire mapped box p0 + r * A([-1, 1]^2)
    ph1_box = Iv(p0_1) + r * (a11 * unit_iv + a12 * unit_iv)
    ph2_box = Iv(p0_2) + r * (a21 * unit_iv + a22 * unit_iv)
    check(ph1_box.lo > 0 and ph1_box.hi < th.lo, "equal-norm witness: phi1 strictly inside Cone(e1, e2)")
    check(ph2_box.lo > -PI_IV.lo and ph2_box.hi < 0, "equal-norm witness: phi2 strictly outside Cone(e1, e2)")
    alpha_eq_box = ph1_box - ph2_box
    check(alpha_eq_box.lo > alpha_star_box.hi and alpha_eq_box.hi < PI_IV.lo, "equal-norm witness: teacher angle alpha strictly in (alpha_star, pi)")

    _, _, _, a1, b1 = L12_L21_alpha_beta_iv(th, ph1_box)
    _, _, _, a2, b2 = L12_L21_alpha_beta_iv(th, ph2_box)
    w1_eq = a1 + a2
    w2_eq = b1 + b2
    check(w1_eq.lo > Fraction(86, 100) and w2_eq.lo > Fraction(32, 100), "equal-norm witness: w1 > 0.86, w2 > 0.32 across entire box")

    g_eq = exact_grad_inplane_iv(w1_eq, w2_eq, th, ph1_box, ph2_box, Iv(1))
    check(all(comp.contains_zero() for comp in g_eq), "consistency: equal-norm witness 4D gradient enclosure contains 0 across Poincare-Miranda box")

    loss_eq = pop_loss_inplane_iv(w1_eq, w2_eq, th, ph1_box, ph2_box, Iv(1))
    check(loss_eq.lo > Fraction(1, 5), "equal-norm witness: strictly positive non-global loss J > 0.2 across box")

    Hin_eq, Hout_eq = exact_hess_blocks_iv(w1_eq, w2_eq, th, ph1_box, ph2_box, Iv(1))
    v_in_eq = [Fraction(-2991, 10000), Fraction(-3654, 10000), Fraction(8648, 10000), Fraction(1708, 10000)]
    v_out_eq = [Fraction(-5823, 10000), Fraction(8129, 10000)]
    q_in_eq = quad_form(Hin_eq, v_in_eq)
    q_out_eq = quad_form(Hout_eq, v_out_eq)
    check(q_in_eq.hi < Fraction(-3, 10), "equal-norm witness: strict in-plane saddle v_in^T H_in v_in < -0.3 across box")
    check(q_out_eq.hi < Fraction(-9, 1000), "equal-norm witness: strict out-of-plane saddle v_out^T H_out v_out < -0.009 across box")


def main():
    verify_interval_engine_and_negative_controls()
    verify_theorem_1()
    verify_theorem_2()
    verify_theorem_3()
    verify_theorem_4()
    print(f"SUMMARY: passed={_PASS_COUNT}, failed={_FAIL_COUNT}")
    if _FAIL_COUNT != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
