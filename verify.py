#!/usr/bin/env python3
"""
Standalone exact-oracle verifier for the resolution of the open problems of
Reid and Williamson (JMLR 12:731-817, 2011; Appendix F-G, pp. 796-800):
  - Theorem 1 & Corollary 1.1: Exact Fenchel-Rockafellar duality for f Box g,
    refutation and sign+domain-corrected repair of Theorem 36(5) (including
    Hellinger singular-pair regression), Appendix G typo correction, and
    exact composition law (f Box g)* = f* o g*.
  - Theorem 2: Spectral factorization f = g Box g (perspective symmetry iff,
    canonical inversion g_can, full-domain inversion g_ext, domain dichotomy,
    and exact Q(sqrt(2)) symmetric square-root obstruction on f_obs).
  - Theorem 3: Self-similar fixed points g Box g = c*g (trichotomy, TV
    idempotents, symmetric alpha-power family, and sampled certified
    interval-arithmetic Nonlinear CLT monotone sandwich).
  - Theorem 4: Restricted f-divergence integral representation I^{adm}_{f,F} vs
    int Delta L^{0-1}_H gamma_f (Layer-Cake Identity, Witnesses 1-4 including
    unaugmented divergence, finite-slope Triangular singular-pair regression,
    and exact finite distributive-lattice necessary and sufficient condition).

Standards enforced:
  - Pure Python 3 standard library only (fractions).
  - ZERO float or complex literals or calls.
  - ZERO assert statements (uses explicit require() raising RuntimeError so
    `python3 -I -O verify.py` runs 100% of checks).
  - Strict zip(..., strict=True) everywhere.
  - Explicit negative controls via expect_reject matching exact error substrings.
"""

from fractions import Fraction


ZERO = Fraction(0)
ONE = Fraction(1)
TWO = Fraction(2)
THREE = Fraction(3)
FOUR = Fraction(4)
HALF = Fraction(1, 2)
QUARTER = Fraction(1, 4)

CHECKS_PASSED = 0


def require(cond, msg):
    global CHECKS_PASSED
    if not cond:
        raise RuntimeError(msg)
    CHECKS_PASSED += 1


def expect_reject(fn, expected_substr, label):
    global CHECKS_PASSED
    try:
        fn()
    except RuntimeError as exc:
        if expected_substr not in str(exc):
            raise RuntimeError(
                f"Negative control '{label}' raised wrong message: "
                f"expected substring {expected_substr!r}, got {str(exc)!r}"
            ) from exc
        CHECKS_PASSED += 1
        return
    raise RuntimeError(f"Negative control '{label}' unexpectedly succeeded")


# ---------------------------------------------------------------------------
# Exact integer roots (pure integer Newton, zero math/float imports)
# ---------------------------------------------------------------------------

def int_nth_root_floor(n, k):
    """Exact floor(n**(1/k)) for integers n >= 0, k >= 1."""
    if not (isinstance(n, int) and isinstance(k, int)):
        raise RuntimeError("int_nth_root_floor requires integer arguments")
    if n < 0 or k < 1:
        raise RuntimeError("int_nth_root_floor requires n >= 0 and k >= 1")
    if n < 2 or k == 1:
        return n
    # Upper bound 2**ceil(bit_length / k)
    bits = (n.bit_length() + k - 1) // k
    x = 1 << bits
    while True:
        # Newton step: x_next = ((k - 1)*x + n // x**(k-1)) // k
        xp = x ** (k - 1)
        x_next = ((k - 1) * x + n // xp) // k
        if x_next >= x:
            break
        x = x_next
    while (x + 1) ** k <= n:
        x += 1
    while x ** k > n:
        x -= 1
    return x


# ---------------------------------------------------------------------------
# Exact Rational Interval Arithmetic (Iv) with Outward Dyadic Rounding
# ---------------------------------------------------------------------------

class Iv:
    """Closed exact rational interval [lo, hi] with lo <= hi."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if isinstance(lo, int):
            lo = Fraction(lo)
        if hi is None:
            hi = lo
        elif isinstance(hi, int):
            hi = Fraction(hi)
        if not (isinstance(lo, Fraction) and isinstance(hi, Fraction)):
            raise RuntimeError("Iv endpoints must be Fraction or int")
        if lo > hi:
            raise RuntimeError("Invalid inverted interval: lo > hi")
        self.lo = lo
        self.hi = hi

    def __add__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        return Iv(self.lo + other.lo, self.hi + other.hi)

    def __radd__(self, other):
        return Iv(other) + self

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        return Iv(self.lo - other.hi, self.hi - other.lo)

    def __rsub__(self, other):
        return Iv(other) - self

    def __mul__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        p1 = self.lo * other.lo
        p2 = self.lo * other.hi
        p3 = self.hi * other.lo
        p4 = self.hi * other.hi
        return Iv(min(p1, p2, p3, p4), max(p1, p2, p3, p4))

    def __rmul__(self, other):
        return Iv(other) * self

    def __truediv__(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        if not (other.lo > ZERO or other.hi < ZERO):
            raise RuntimeError("Division by interval containing zero")
        inv = Iv(ONE / other.hi, ONE / other.lo)
        return self * inv

    def __rtruediv__(self, other):
        return Iv(other) / self

    def width(self):
        return self.hi - self.lo

    def contains(self, other):
        if not isinstance(other, Iv):
            other = Iv(other)
        return self.lo <= other.lo and other.hi <= self.hi


def round_out(iv, bits=96):
    """Outward dyadic rounding of an Iv to denominator 2**bits."""
    if not isinstance(iv, Iv):
        iv = Iv(iv)
    scale = 1 << bits
    lo_num = (iv.lo.numerator * scale) // iv.lo.denominator
    hi_num = -((-iv.hi.numerator * scale) // iv.hi.denominator)
    out = Iv(Fraction(lo_num, scale), Fraction(hi_num, scale))
    if not (out.lo <= iv.lo and iv.hi <= out.hi):
        raise RuntimeError("Outward rounding soundness failure")
    return out


def rat_nth_root_iv(q, k, bits=96):
    """Certified enclosure of q**(1/k) for rational q >= 0, integer k >= 1."""
    if not isinstance(k, int) or k < 1:
        raise RuntimeError("rat_nth_root_iv requires integer k >= 1")
    if not isinstance(q, Fraction):
        q = Fraction(q)
    if q < ZERO:
        raise RuntimeError("nth root of negative rational")
    if q == ZERO:
        return Iv(ZERO)
    scale = 1 << bits
    # Want lo/scale <= (num/den)**(1/k) <= hi/scale
    # <=> lo**k * den <= num * scale**k <= hi**k * den
    target_num = q.numerator * (scale ** k)
    lo_int = int_nth_root_floor(target_num // q.denominator, k)
    while (lo_int + 1) ** k * q.denominator <= target_num:
        lo_int += 1
    while lo_int ** k * q.denominator > target_num:
        lo_int -= 1
    hi_int = lo_int if lo_int ** k * q.denominator == target_num else lo_int + 1
    if not (lo_int ** k * q.denominator <= target_num <= hi_int ** k * q.denominator):
        raise RuntimeError("nth root enclosure failure")
    return Iv(Fraction(lo_int, scale), Fraction(hi_int, scale))


def iv_nth_root(iv, k, bits=96):
    if not isinstance(iv, Iv):
        iv = Iv(iv)
    if iv.lo < ZERO:
        raise RuntimeError("nth root of interval with negative lower endpoint")
    lo_iv = rat_nth_root_iv(iv.lo, k, bits)
    hi_iv = rat_nth_root_iv(iv.hi, k, bits)
    return Iv(lo_iv.lo, hi_iv.hi)


def iv_sqrt(iv, bits=96):
    return iv_nth_root(iv, 2, bits)


def iv_pow_int(iv, n):
    if not isinstance(iv, Iv):
        iv = Iv(iv)
    if n < 0:
        raise RuntimeError("iv_pow_int requires n >= 0")
    if n == 0:
        return Iv(ONE)
    if n == 1:
        return iv
    if n % 2 == 0:
        if iv.lo >= ZERO:
            return Iv(iv.lo ** n, iv.hi ** n)
        if iv.hi <= ZERO:
            return Iv(iv.hi ** n, iv.lo ** n)
        m = max(-iv.lo, iv.hi)
        return Iv(ZERO, m ** n)
    return Iv(iv.lo ** n, iv.hi ** n)


def rat_log_iv(x, terms=40, bits=96):
    """
    Certified enclosure of ln(x) for rational x > 0.
    Uses range reduction x = 2**m * r with r in [2/3, 4/3], then
    ln(r) = 2 * sum_{j>=0} y**(2j+1) / (2j+1) where y = (r-1)/(r+1) in [-1/5, 1/7].
    """
    if not isinstance(x, Fraction):
        x = Fraction(x)
    if x <= ZERO:
        raise RuntimeError("log requires strictly positive input")
    m = 0
    r = x
    while r > Fraction(4, 3):
        r /= TWO
        m += 1
    while r < Fraction(2, 3):
        r *= TWO
        m -= 1

    def log_reduced(val):
        y = (val - ONE) / (val + ONE)
        y2 = y * y
        s = ZERO
        ypow = y
        for j in range(terms):
            s += ypow / (2 * j + 1)
            ypow *= y2
        # Tail: sum_{j>=terms} y**(2j+1)/(2j+1), |y| <= 1/5 => |tail| <= |y|**(2*terms+1) / ((2*terms+1)*(1 - y^2))
        ay = abs(y)
        rem = TWO * (ay ** (2 * terms + 1)) / ((2 * terms + 1) * (ONE - y2))
        return round_out(Iv(TWO * s - rem, TWO * s + rem), bits)

    ln_r = log_reduced(r)
    if m == 0:
        return ln_r
    # ln(2) via y = (2-1)/(2+1) = 1/3: |y| = 1/3
    y = Fraction(1, 3)
    y2 = y * y
    s = ZERO
    ypow = y
    ln2_terms = terms + 20
    for j in range(ln2_terms):
        s += ypow / (2 * j + 1)
        ypow *= y2
    rem2 = TWO * (y ** (2 * ln2_terms + 1)) / ((2 * ln2_terms + 1) * (ONE - y2))
    ln2 = round_out(Iv(TWO * s - rem2, TWO * s + rem2), bits)
    return round_out(ln_r + Iv(m) * ln2, bits)


def iv_log(iv, terms=40, bits=96):
    if not isinstance(iv, Iv):
        iv = Iv(iv)
    if iv.lo <= ZERO:
        raise RuntimeError("log requires strictly positive interval")
    lo_iv = rat_log_iv(iv.lo, terms, bits)
    hi_iv = rat_log_iv(iv.hi, terms, bits)
    return Iv(lo_iv.lo, hi_iv.hi)


def rat_exp_iv(x, terms=40, bits=96):
    """
    Certified enclosure of exp(x) for rational x.
    Halving reduction x = 2**k * u with |u| <= 1/2, Taylor with exact Lagrange remainder.
    """
    if not isinstance(x, Fraction):
        x = Fraction(x)
    k = 0
    u = x
    while abs(u) > HALF:
        u /= TWO
        k += 1
    s = ONE
    term = ONE
    for n in range(1, terms + 1):
        term = term * u / n
        s += term
    # |u| <= 1/2 => exp(|u|) < 2, so remainder <= 2 * |u|**(terms+1) / (terms+1)!
    fact = 1
    for n in range(1, terms + 2):
        fact *= n
    rem = TWO * (abs(u) ** (terms + 1)) / fact
    res = round_out(Iv(s - rem, s + rem), bits)
    for _ in range(k):
        res = round_out(res * res, bits)
    return res


def iv_exp(iv, terms=40, bits=96):
    if not isinstance(iv, Iv):
        iv = Iv(iv)
    lo_iv = rat_exp_iv(iv.lo, terms, bits)
    hi_iv = rat_exp_iv(iv.hi, terms, bits)
    return Iv(lo_iv.lo, hi_iv.hi)


# ---------------------------------------------------------------------------
# Exact Algebraic Field Q(sqrt(2)) for Theorem 2(c) Obstruction
# ---------------------------------------------------------------------------

class QSqrt2:
    """Exact element a + b*sqrt(2) with a, b in Fraction."""

    __slots__ = ("a", "b")

    def __init__(self, a, b=ZERO):
        if isinstance(a, int):
            a = Fraction(a)
        if isinstance(b, int):
            b = Fraction(b)
        if not (isinstance(a, Fraction) and isinstance(b, Fraction)):
            raise RuntimeError("QSqrt2 coefficients must be Fraction or int")
        self.a = a
        self.b = b

    def __add__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return QSqrt2(self.a + other.a, self.b + other.b)

    def __sub__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return QSqrt2(self.a - other.a, self.b - other.b)

    def __mul__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return QSqrt2(
            self.a * other.a + TWO * self.b * other.b,
            self.a * other.b + self.b * other.a,
        )

    def __truediv__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        norm = other.a * other.a - TWO * other.b * other.b
        if norm == ZERO:
            raise RuntimeError("Division by zero in Q(sqrt(2))")
        conj = QSqrt2(other.a, -other.b)
        prod = self * conj
        return QSqrt2(prod.a / norm, prod.b / norm)

    def __eq__(self, other):
        if not isinstance(other, QSqrt2):
            other = QSqrt2(other)
        return self.a == other.a and self.b == other.b

    def sign(self):
        """Exact sign in {-1, 0, +1} of a + b*sqrt(2)."""
        if self.a == ZERO and self.b == ZERO:
            return 0
        if self.a >= ZERO and self.b >= ZERO:
            return 1
        if self.a <= ZERO and self.b <= ZERO:
            return -1
        # Opposite signs: compare a^2 vs 2*b^2
        lhs = self.a * self.a
        rhs = TWO * self.b * self.b
        if self.a > ZERO:
            # b < 0: a + b*sqrt(2) > 0 <=> a^2 > 2*b^2
            return 1 if lhs > rhs else -1
        # a < 0, b > 0: a + b*sqrt(2) > 0 <=> 2*b^2 > a^2
        return 1 if rhs > lhs else -1

    def __lt__(self, other):
        return (self - other).sign() < 0

    def __gt__(self, other):
        return (self - other).sign() > 0


# ---------------------------------------------------------------------------
# Domain Validators & Core Math Helpers
# ---------------------------------------------------------------------------

def validate_prob_dist(P):
    if len(P) == 0:
        raise RuntimeError("Distribution must be nonempty")
    total = ZERO
    for p in P:
        if not isinstance(p, Fraction):
            raise RuntimeError("Distribution entries must be Fraction")
        if p < ZERO:
            raise RuntimeError("Distribution has negative probability")
        total += p
    if total != ONE:
        raise RuntimeError("Distribution probabilities must sum to 1")


def check_perspective_symmetric(f_fn, test_taus):
    """Raise RuntimeError if f(tau) != tau * f(1/tau) on any test point."""
    for tau in test_taus:
        if tau <= ZERO:
            raise RuntimeError("Perspective symmetry test requires tau > 0")
        lhs = f_fn(tau)
        rhs = tau * f_fn(ONE / tau)
        if lhs != rhs:
            raise RuntimeError("Generator fails perspective symmetry f(tau) = tau * f(1/tau)")


def check_convex_discrete(f_fn, pts):
    """Exact secant slope monotonicity check on sorted rational points."""
    if len(pts) < 3:
        raise RuntimeError("Convexity check needs at least 3 points")
    prev_slope = None
    for idx in range(len(pts) - 1):
        x0, x1 = pts[idx], pts[idx + 1]
        if x1 <= x0:
            raise RuntimeError("Points must be strictly increasing")
        slope = (f_fn(x1) - f_fn(x0)) / (x1 - x0)
        if prev_slope is not None and slope < prev_slope:
            raise RuntimeError("Convexity violated: secant slopes decreased")
        prev_slope = slope


# ---------------------------------------------------------------------------
# Suite 0: Helper Edge-Case Unit Tests & Negative Controls
# ---------------------------------------------------------------------------

def verify_suite0_helpers():
    # Integer nth root exactness
    require(int_nth_root_floor(0, 2) == 0, "isqrt(0)")
    require(int_nth_root_floor(1, 3) == 1, "icbrt(1)")
    require(int_nth_root_floor(26, 3) == 2 and int_nth_root_floor(27, 3) == 3, "icbrt boundary")
    require(int_nth_root_floor(10 ** 30, 3) == 10 ** 10, "icbrt large exact")

    # Interval arithmetic sanity & exact enclosure
    s2 = iv_sqrt(Iv(TWO), bits=96)
    require(s2.lo * s2.lo <= TWO <= s2.hi * s2.hi, "sqrt(2) enclosure")
    require(s2.width() < Fraction(1, 10 ** 25), "sqrt(2) tightness")

    e1 = iv_exp(Iv(ONE), terms=35, bits=96)
    l_e1 = iv_log(e1, terms=35, bits=96)
    require(l_e1.lo <= ONE <= l_e1.hi, "log(exp(1)) encloses 1")
    require(l_e1.width() < Fraction(1, 10 ** 20), "log(exp(1)) tightness")

    ln2 = iv_log(Iv(TWO), terms=40, bits=96)
    e_ln2 = iv_exp(ln2, terms=35, bits=96)
    require(e_ln2.lo <= TWO <= e_ln2.hi, "exp(log(2)) encloses 2")

    # QSqrt2 field laws
    rt2 = QSqrt2(ZERO, ONE)
    require(rt2 * rt2 == QSqrt2(TWO), "sqrt(2)^2 == 2")
    require((QSqrt2(THREE, TWO) / QSqrt2(ONE, ONE)) * QSqrt2(ONE, ONE) == QSqrt2(THREE, TWO), "Q(sqrt(2)) division")
    require(QSqrt2(Fraction(7, 5)) < rt2 and rt2 < QSqrt2(Fraction(3, 2)), "Q(sqrt(2)) ordering")

    # Negative controls
    expect_reject(lambda: Iv(TWO, ONE), "Invalid inverted interval", "inverted Iv")
    expect_reject(lambda: Iv(ONE) / Iv(Fraction(-1), ONE), "Division by interval containing zero", "div by zero Iv")
    expect_reject(lambda: iv_sqrt(Iv(Fraction(-1), ONE)), "negative lower endpoint", "sqrt negative")
    expect_reject(lambda: iv_log(Iv(ZERO, ONE)), "strictly positive interval", "log zero")
    expect_reject(lambda: QSqrt2(ONE) / QSqrt2(ZERO, ZERO), "Division by zero in Q(sqrt(2))", "QSqrt2 div0")
    expect_reject(lambda: int_nth_root_floor(-1, 2), "n >= 0", "int_nth_root negative")
    expect_reject(lambda: rat_nth_root_iv(ZERO, 0), "k >= 1", "rat_nth_root_iv k=0")
    expect_reject(lambda: validate_prob_dist([Fraction(1, 2), Fraction(1, 3)]), "sum to 1", "bad prob sum")
    expect_reject(lambda: validate_prob_dist([Fraction(-1, 2), Fraction(3, 2)]), "negative probability", "neg prob")
    expect_reject(lambda: check_convex_discrete(lambda x: -x * x, [ZERO, ONE, TWO]), "Convexity violated", "non-convex")


# ---------------------------------------------------------------------------
# Suite 1: Theorem 1 (Refutation/Repair of Theorem 36(5) & Composition Law)
# ---------------------------------------------------------------------------

def verify_suite1_theorem1():
    P = [Fraction(3, 4), Fraction(1, 4)]
    Q = [Fraction(1, 4), Fraction(3, 4)]
    validate_prob_dist(P)
    validate_prob_dist(Q)

    # 1(a). Pearson chi^2: f(t) = g(t) = (t - 1)^2
    # g*(s) = -1 (s <= -2), s + s^2/4 (s >= -2)
    def gstar_chi2(s):
        return Fraction(-1) if s <= Fraction(-2) else s + s * s / FOUR

    # Literal RW I_{g,g}(P, Q) = sup_rho (-E_P g*(rho) - E_Q g*(rho)) = -(inf g*) * 2 = 2
    # Attained at constant rho == -2 for ANY (P, Q), even P == Q!
    rho_const = [Fraction(-2), Fraction(-2)]
    val_literal_pq = sum(-p * gstar_chi2(r) - q * gstar_chi2(r) for p, q, r in zip(P, Q, rho_const, strict=True))
    val_literal_pp = sum(-p * gstar_chi2(r) - p * gstar_chi2(r) for p, r in zip(P, rho_const, strict=True))
    require(val_literal_pq == TWO, "Literal RW I_{chi2,chi2}(P,Q) == 2")
    require(val_literal_pp == TWO, "Literal RW I_{chi2,chi2}(P,P) == 2 (nonzero on P==P!)")

    # True extended infimal convolution: (g Box g)(tau) = (tau - 1)^2 / (tau + 1)
    def f_tri(tau):
        return (tau - ONE) ** 2 / (tau + ONE)

    # Verify Appendix G typo: RW printed (tau - 1)^2 / (tau - 1) = tau - 1 (not even nonnegative for tau < 1!)
    require(f_tri(HALF) == Fraction(1, 6) and (HALF - ONE) ** 2 / (HALF - ONE) == -HALF, "Appendix G typo check")

    # Exact I_{g Box g}(P, Q) = 1/2 != 2
    I_tri_pq = sum(q * f_tri(p / q) for p, q in zip(P, Q, strict=True))
    I_tri_pp = sum(p * f_tri(ONE) for p in P)
    require(I_tri_pq == HALF, "I_{g Box g}(P, Q) == 1/2")
    require(I_tri_pp == ZERO, "I_{g Box g}(P, P) == 0")
    require(val_literal_pq != I_tri_pq, "Strict refutation of literal Theorem 36(5) for chi^2")

    # 1(b). Sign-corrected I^{+-}_{g,g}(P, Q) = sup_rho (-E_P g*(-rho) - E_Q g*(rho))
    # Exact optimal s*(x) = 2(p - q)/(p + q) = (+1, -1)
    s_opt = [TWO * (p - q) / (p + q) for p, q in zip(P, Q, strict=True)]
    I_rep_pq = sum(-p * gstar_chi2(-s) - q * gstar_chi2(s) for p, q, s in zip(P, Q, s_opt, strict=True))
    require(I_rep_pq == I_tri_pq, "Repaired I^{+-}_{chi2,chi2}(P, Q) == I_{g Box g}(P, Q) == 1/2")
    # Check pointwise upper bound over a dense grid of dual s in [-4, 4]
    for tau in [Fraction(1, 5), Fraction(1, 3), HALF, ONE, TWO, THREE, Fraction(5)]:
        s_star = TWO * (tau - ONE) / (tau + ONE)
        dual_at_star = -tau * gstar_chi2(-s_star) - gstar_chi2(s_star)
        require(dual_at_star == f_tri(tau), f"Exact dual attainment for chi2 at tau={tau}")
        for num in range(-16, 17):
            s = Fraction(num, 4)
            dual_val = -tau * gstar_chi2(-s) - gstar_chi2(s)
            require(dual_val <= f_tri(tau), f"Weak duality for chi2 at tau={tau}, s={s}")

    # 1(a) second counterexample: Total Variation g(t) = |t - 1|
    def gstar_tv(s):
        if s > ONE:
            return None  # +infinity
        return Fraction(-1) if s <= Fraction(-1) else s

    val_tv_literal = sum(-p * gstar_tv(Fraction(-1)) - q * gstar_tv(Fraction(-1)) for p, q in zip(P, Q, strict=True))
    I_tv_pq = sum(abs(p - q) for p, q in zip(P, Q, strict=True))
    require(val_tv_literal == TWO and I_tv_pq == ONE, "Strict refutation of literal Theorem 36(5) for TV: 2 != 1")
    # Repaired TV: s_opt = (+1, -1) => -p*g*(-1) - q*g*(1) = p - q on x=0, q - p on x=1
    I_tv_rep = sum(-p * gstar_tv(-s) - q * gstar_tv(s) for p, q, s in zip(P, Q, [ONE, Fraction(-1)], strict=True))
    require(I_tv_rep == I_tv_pq, "Repaired I^{+-}_{TV,TV}(P, Q) == V(P, Q) == 1")

    # 1(a) third counterexample: Squared Hellinger g(t) = (sqrt(t) - 1)^2
    # g*(s) = s/(1 - s) for s < 1, inf_s g*(s) = -1 as s -> -inf => literal RW I_{H,H}(P,Q) = 2
    # True (g Box g)(tau) = (1/2)*(sqrt(tau) - 1)^2 =>
    #   I_{g Box g}(P,Q) = (1/4)*(1/2)*(sqrt(3)-1)^2 + (3/4)*(1/2)*(sqrt(1/3)-1)^2 = 1 - sqrt(3)/2 < 2
    rt3 = iv_sqrt(Iv(THREE))
    I_hell_box_direct = Iv(ZERO)
    for p, q in zip(P, Q, strict=True):
        r = iv_sqrt(Iv(p / q)) - Iv(ONE)
        I_hell_box_direct = I_hell_box_direct + Iv(q) * Iv(HALF) * r * r
    I_hell_box_closed = Iv(ONE) - rt3 / Iv(TWO)
    diff_hell = I_hell_box_direct - I_hell_box_closed
    require(diff_hell.lo <= ZERO <= diff_hell.hi and diff_hell.width() < Fraction(1, 10 ** 20),
            "Hellinger convolution divergence equals 1 - sqrt(3)/2")
    require(I_hell_box_direct.hi < TWO, "Strict refutation of literal Theorem 36(5) for Hellinger")

    # 1(b) Singular-pair duality regression (Hellinger h(t) = (sqrt(t) - 1)^2, P=(1,0), Q=(0,1))
    # (h Box h)(0) = inf_{x >= 0} ((sqrt(x) - 1)^2 + x) = 1/2 attained at x = 1/4 => I_{h Box h}(P, Q) = 1
    def gstar_hell(s):
        if s >= ONE:
            raise RuntimeError("s outside dom(h*) = (-inf, 1)")
        return s / (ONE - s)

    # Verify (h Box h)(0) = 1/2 at x = 1/4 and strictly > 1/2 elsewhere on rational grid
    def h_box_h_zero_obj(x_q):
        r = iv_sqrt(Iv(x_q)) - Iv(ONE)
        return r * r + Iv(x_q)

    require((h_box_h_zero_obj(QUARTER) - Iv(HALF)).lo <= ZERO <= (h_box_h_zero_obj(QUARTER) - Iv(HALF)).hi,
            "(h Box h)(0) == 1/2 at x = 1/4")
    for x_q in [ZERO, Fraction(1, 16), Fraction(1, 9), HALF, ONE, FOUR]:
        require(h_box_h_zero_obj(x_q).lo > HALF, f"(h Box h)(0) strict lower bound at x={x_q}")

    # Unrestricted opposite-sign scores on P=(1,0), Q=(0,1): rho = (100, -100) gives 200/101 > 1!
    unrestricted_sing = -gstar_hell(Fraction(-100)) - gstar_hell(Fraction(-100))
    require(unrestricted_sing == Fraction(200, 101) and unrestricted_sing > ONE,
            "Unrestricted opposite-sign scores strictly exceed I_{h Box h}(P, Q) = 1 on singular pair")

    # Domain-admissible scores rho(x) in D_{h,h} = (-1, 1): every choice gives < 1, approaching 1
    for s0 in [Fraction(-9, 10), Fraction(-1, 2), ZERO, HALF, Fraction(999, 1000)]:
        for s1 in [Fraction(-999, 1000), Fraction(-1, 2), ZERO, HALF, Fraction(9, 10)]:
            val_adm = -gstar_hell(-s0) - gstar_hell(s1)
            require(val_adm < ONE, f"Admissible singular objective < 1 at s0={s0}, s1={s1}")
    near_sup = -gstar_hell(-Fraction(999, 1000)) - gstar_hell(Fraction(-999, 1000))
    require(near_sup == Fraction(1998, 1999) and ONE - near_sup == Fraction(1, 1999),
            "Domain-admissible singular supremum approaches 1 = I_{h Box h}(P, Q)")

    # 1(c). Corollary 1.1: Exact Composition Law (f Box g)* = f* o g* for g = g^diamond
    # Check equivalence g*(-s) <= -a <=> g*(a) <= s on Hellinger g*(s) = s/(1-s) (s < 1)

    for a in [Fraction(-3), Fraction(-1), Fraction(-1, 2), ZERO, Fraction(1, 3), Fraction(1, 2), Fraction(3, 4)]:
        ga = gstar_hell(a)
        for s in [Fraction(-4), Fraction(-1), ZERO, ga - Fraction(1, 10), ga, ga + Fraction(1, 10), Fraction(5)]:
            lhs_ok = (-s < ONE) and (gstar_hell(-s) <= -a)
            rhs_ok = ga <= s
            require(lhs_ok == rhs_ok, f"Equivalence g*(-s) <= -a <=> g*(a) <= s at a={a}, s={s}")

    # Check (f Box g)*(a) == f*(g*(a)) for f = Triangular, g = Hellinger:
    # (f Box g)(tau) = inf_{x >= 0} ( (x-1)^2/(x+1) + tau*(sqrt(x/tau) - 1)^2 )
    # Verify exact dual formula: f_tri*(s) = 4 - s - 4*sqrt(1-s) for s <= 1, so f_tri*(g_hell*(a))
    # Compare primal upper bound against exact dual value at a = 1/3 (so g_hell*(1/3) = 1/2)
    a_test = Fraction(1, 3)
    ga_test = gstar_hell(a_test)
    require(ga_test == HALF, "g_hell*(1/3) == 1/2")
    # f_tri*(1/2) = 4 - 1/2 - 4*sqrt(1/2) = 7/2 - 2*sqrt(2)
    fstar_of_ga = Iv(Fraction(7, 2)) - Iv(TWO) * iv_sqrt(Iv(TWO))
    # Compute primal optimum of a*tau - (f_tri(x) + tau*g_hell(x/tau)) over tau > 0, x > 0:
    # At optimal x: f_tri'(x) = g_hell*(1/3) = 1/2 => 1 - 4/(x+1)^2 = 1/2 => (x+1)^2 = 8 => x = 2*sqrt(2) - 1
    # And optimal v = tau/x satisfies g_hell'(v) = 1/3 => 1 - v^(-1/2) = 1/3 => v = 9/4 => tau = (9/4)*x, x/tau = 4/9
    x_opt = Iv(TWO) * iv_sqrt(Iv(TWO)) - Iv(ONE)
    tau_opt = Iv(Fraction(9, 4)) * x_opt
    f_tri_x = (x_opt - Iv(ONE)) * (x_opt - Iv(ONE)) / (x_opt + Iv(ONE))
    g_hell_ratio = (iv_sqrt(Iv(Fraction(4, 9))) - Iv(ONE)) * (iv_sqrt(Iv(Fraction(4, 9))) - Iv(ONE))
    primal_obj = Iv(a_test) * tau_opt - (f_tri_x + tau_opt * g_hell_ratio)
    # Check intersection of tight intervals
    require(primal_obj.lo <= fstar_of_ga.hi and fstar_of_ga.lo <= primal_obj.hi, "Composition law f_tri*(g_hell*(1/3))")
    require((primal_obj - fstar_of_ga).hi <= Fraction(1, 10 ** 20) and (primal_obj - fstar_of_ga).lo >= -Fraction(1, 10 ** 20), "Composition law tight agreement")

    # Exact composition on f = g = Hellinger: g*(g*(s)) = s/(1 - 2s) = (1/2 * g)*(s)
    for s in [Fraction(-2), Fraction(-1, 2), ZERO, Fraction(1, 5), Fraction(1, 3)]:
        require(gstar_hell(gstar_hell(s)) == s / (ONE - TWO * s), f"Hellinger composition at s={s}")


# ---------------------------------------------------------------------------
# Suite 2: Theorem 2 (Spectral Factorization f = g Box g & Obstruction)
# ---------------------------------------------------------------------------

def f_obs(tau):
    return max(
        TWO - Fraction(6) * tau,
        ONE - TWO * tau,
        ZERO,
        tau - TWO,
        TWO * tau - Fraction(6),
    )


def f_obs_star(s):
    if s > TWO:
        return None
    if s <= Fraction(-6):
        return Fraction(-2)
    if s <= Fraction(-2):
        return (s - TWO) / FOUR
    if s <= ZERO:
        return s / TWO
    if s <= ONE:
        return TWO * s
    return FOUR * s - TWO


def verify_suite2_theorem2():
    test_taus = [
        Fraction(1, 10), Fraction(1, 4), Fraction(1, 3), HALF,
        Fraction(3, 4), ONE, Fraction(4, 3), TWO, THREE, FOUR, Fraction(10),
    ]

    # 2(a) Negative controls: asymmetric generators MUST fail perspective symmetry
    expect_reject(
        lambda: check_perspective_symmetric(lambda t: (t - ONE) ** 2, test_taus),
        "fails perspective symmetry",
        "Pearson chi^2 not perspective-symmetric",
    )
    expect_reject(
        lambda: check_perspective_symmetric(lambda t: (t - ONE) ** 2 / t, test_taus),
        "fails perspective symmetry",
        "Neyman chi^2 not perspective-symmetric",
    )

    # 2(b) Exact Fraction verification of g_can and g_ext on Triangular, TV, and f_obs
    exact_generators = [
        ("Triangular", lambda t: (t - ONE) ** 2 / (t + ONE), ONE, ZERO),
        ("TotalVariation", lambda t: abs(t - ONE), ONE, ZERO),
        ("f_obs", f_obs, TWO, ZERO),
        ("ShiftedTriangular", lambda t: (t - ONE) ** 2 / (t + ONE) + HALF * (t + ONE), Fraction(3, 2), ONE),
    ]

    for name, f_fn, f0, f1 in exact_generators:
        check_perspective_symmetric(f_fn, test_taus)
        require(f_fn(ZERO) == f0 and f_fn(ONE) == f1, f"{name} boundary values")

        def g_can(t, fn=f_fn, f_zero=f0):
            if t == ZERO or t == TWO:
                return f_zero
            return (TWO - t) / TWO * fn(t / (TWO - t))

        def g_ext(t, fn=f_fn, f_zero=f0, f_one=f1):
            if t <= ONE:
                return (f_zero - f_one / TWO) * (ONE - t) + f_one / TWO
            return fn(t) - (f_one / TWO) * t

        # Check symmetry and convexity of g_can on (0, 2) and convexity of g_ext on [0, 8]
        grid_can = [Fraction(k, 10) for k in range(0, 21)]
        check_convex_discrete(g_can, grid_can)
        for t in grid_can:
            require(g_can(t) == g_can(TWO - t), f"{name} g_can symmetry at t={t}")
        grid_ext = [Fraction(k, 4) for k in range(0, 33)]
        check_convex_discrete(g_ext, grid_ext)

        # Verify exact attainment and grid lower bound for BOTH g_can and g_ext
        for tau in test_taus:
            # g_can attainment at x* = 2*tau/(tau + 1)
            x_can = TWO * tau / (tau + ONE)
            require(g_can(x_can) + tau * g_can(x_can / tau) == f_fn(tau), f"{name} g_can attainment at tau={tau}")
            hi_can = min(TWO, TWO * tau)
            for k in range(0, 25):
                x = hi_can * Fraction(k, 24)
                require(g_can(x) + tau * g_can(x / tau) >= f_fn(tau), f"{name} g_can lower bound at tau={tau}, x={x}")

            # g_ext attainment at x* = tau (tau >= 1) or 1 (tau <= 1)
            x_ext = tau if tau >= ONE else ONE
            require(g_ext(x_ext) + tau * g_ext(x_ext / tau) == f_fn(tau), f"{name} g_ext attainment at tau={tau}")
            for k in range(0, 25):
                x = (TWO * tau + TWO) * Fraction(k, 24)
                require(g_ext(x) + tau * g_ext(x / tau) >= f_fn(tau), f"{name} g_ext lower bound at tau={tau}, x={x}")

    # 2(b) Certified interval verification of g_can on Hellinger, Jensen-Shannon, and Jeffreys (f(0) = +inf)
    def f_hell_iv(tau):
        r = iv_sqrt(tau) - Iv(ONE)
        return r * r

    def f_js_iv(tau):
        return tau * iv_log(Iv(TWO) * tau / (tau + Iv(ONE))) + iv_log(Iv(TWO) / (tau + Iv(ONE)))

    def f_jeff_iv(tau):
        return (tau - Iv(ONE)) * iv_log(tau)

    for name, f_iv in [("Hellinger", f_hell_iv), ("JensenShannon", f_js_iv), ("Jeffreys", f_jeff_iv)]:
        for tau_q in [Fraction(1, 5), HALF, Fraction(3, 2), FOUR]:
            tau = Iv(tau_q)
            ft = f_iv(tau)
            # Check perspective symmetry: tau * f(1/tau) overlaps f(tau) tightly
            f_adj = tau * f_iv(Iv(ONE) / tau)
            diff_sym = ft - f_adj
            require(diff_sym.lo <= ZERO <= diff_sym.hi and diff_sym.width() < Fraction(1, 10 ** 18), f"{name} symmetry")

            def g_can_iv(t_iv, fn=f_iv):
                return (Iv(TWO) - t_iv) / Iv(TWO) * fn(t_iv / (Iv(TWO) - t_iv))

            x_star = Iv(TWO * tau_q / (tau_q + ONE))
            val_star = g_can_iv(x_star) + tau * g_can_iv(x_star / tau)
            diff = val_star - ft
            require(diff.lo <= ZERO <= diff.hi and diff.width() < Fraction(1, 10 ** 18), f"{name} g_can attainment")

            # Verify strict interior Jensen lower bound at non-optimal x != x*
            hi_q = min(TWO, TWO * tau_q)
            for frac in [Fraction(1, 5), Fraction(2, 5), Fraction(3, 5), Fraction(4, 5)]:
                x_q = hi_q * frac
                if x_q == TWO * tau_q / (tau_q + ONE):
                    continue
                val_x = g_can_iv(Iv(x_q)) + tau * g_can_iv(Iv(x_q / tau_q))
                require(val_x.lo > ft.hi, f"{name} strict Jensen gap at tau={tau_q}, x={x_q}")

    # 2(b) Verify exact semicircle formula for Hellinger: g_can(t) = 1 - sqrt(t*(2-t))
    for t_q in [Fraction(1, 4), HALF, ONE, Fraction(7, 4)]:
        lhs = (Iv(TWO - t_q) / Iv(TWO)) * f_hell_iv(Iv(t_q / (TWO - t_q)))
        rhs = Iv(ONE) - iv_sqrt(Iv(t_q * (TWO - t_q)))
        d = lhs - rhs
        require(d.lo <= ZERO <= d.hi and d.width() < Fraction(1, 10 ** 20), f"Hellinger semicircle at t={t_q}")

    # 2(c) Verify conjugate of f_obs matches exact piecewise formula
    for s_num in range(-14, 5):
        s = Fraction(s_num, 2)
        # Sup over breakpoints {0, 1/4, 1/2, 2, 4} (slope of f_obs is 2 for tau >= 4, so s <= 2 attains on [0, 4])
        sup_val = max(s * t - f_obs(t) for t in [ZERO, QUARTER, HALF, TWO, FOUR])
        require(sup_val == f_obs_star(s), f"f_obs*({s}) exact verification")

    # 2(c) EXACT Q(sqrt(2)) CERTIFICATION OF THE SYMMETRIC SQUARE ROOT OBSTRUCTION
    # Evaluate f_obs*(s) directly from primal breakpoints {0, 1/4, 1/2, 2, 4} in Q(sqrt(2)):
    def f_obs_star_qsqrt2(s_q2):
        if s_q2 > QSqrt2(TWO):
            raise RuntimeError("s outside dom(f_obs*) = (-inf, 2]")
        best = None
        for t in [ZERO, QUARTER, HALF, TWO, FOUR]:
            cand = s_q2 * QSqrt2(t) - QSqrt2(f_obs(t))
            if best is None or cand > best:
                best = cand
        return best

    # Forced values under T o T = f_obs*:
    #   x1 = sqrt(2),             T(x1) = 2
    #   x2 = 2,                   T(x2) = T(T(x1)) = f_obs*(sqrt(2))
    #   x3 = T(x2) = 4*sqrt(2)-2, T(x3) = T(T(x2)) = f_obs*(2)
    rt2 = QSqrt2(ZERO, ONE)
    x1 = rt2
    x2 = QSqrt2(TWO)
    T_x1 = QSqrt2(TWO)
    T_x2 = f_obs_star_qsqrt2(x1)
    require(T_x2 == QSqrt2(Fraction(-2), FOUR), "Primal-computed f_obs*(sqrt(2)) == 4*sqrt(2) - 2")
    x3 = T_x2
    T_x3 = f_obs_star_qsqrt2(x2)
    require(T_x3 == QSqrt2(Fraction(6)), "Primal-computed f_obs*(2) == 6")
    require(QSqrt2(ONE) < x1 and x1 < x2 and x2 < x3, "Exact ordering 1 < sqrt(2) < 2 < 4*sqrt(2) - 2")

    m12 = (T_x2 - T_x1) / (x2 - x1)
    m23 = (T_x3 - T_x2) / (x3 - x2)
    require(m12 == QSqrt2(ZERO, TWO), "Exact slope m12 == 2*sqrt(2)")
    require(m23 == QSqrt2(ZERO, ONE), "Exact slope m23 == sqrt(2)")
    require(m23 < m12, "Exact convexity violation: m23 = sqrt(2) < 2*sqrt(2) = m12")


# ---------------------------------------------------------------------------
# Suite 3: Theorem 3 (Self-Similar Fixed Points & Nonlinear CLT Sandwich)
# ---------------------------------------------------------------------------

def verify_suite3_theorem3():
    # 3(a)(1) c > 1 impossibility: (g Box g)(tau) <= g(tau) whenever g(1) = 0
    for g_fn in [lambda t: (t - ONE) ** 2, lambda t: abs(t - ONE), f_obs]:
        require(g_fn(ONE) == ZERO, "g(1) == 0")
        for tau in [Fraction(1, 3), HALF, TWO, FIVE := Fraction(5)]:
            # Witness x = tau gives g(tau) + tau*g(1) = g(tau)
            require(g_fn(tau) + tau * g_fn(ONE) == g_fn(tau), "Upper bound g Box g <= g via x = tau")

    # 3(a)(2) c = 1: Total Variation exact idempotence for all scaling a > 0
    for a in [Fraction(1, 3), ONE, Fraction(7, 2)]:
        for tau in [Fraction(1, 5), HALF, ONE, THREE]:
            # Infimum attained at x = 1 (and all x between 1 and tau)
            require(a * abs(ONE - ONE) + tau * a * abs(ONE / tau - ONE) == a * abs(tau - ONE), "TV idempotence")

    # 3(a)(3) Symmetric alpha-power family: exact k-fold composition law
    # Case alpha = 1/2 (q = 1): g*(s) = s/(1 - s/a) on (-inf, a) [exact Fraction!]
    a_val = Fraction(3, 2)
    def gstar_half(s, a=a_val):
        return s / (ONE - s / a) if s >= ZERO else s / (ONE + (-s) / a)

    for k in [1, 2, 3, 4]:
        for s in [Fraction(-2), Fraction(-1, 2), ZERO, Fraction(1, 10), Fraction(1, 4)]:
            cur = s
            for _ in range(k):
                cur = gstar_half(cur)
            # Scaling factor c_k = k**(1 - 1/alpha) = 1/k => (c_k * g)*(s) = (1/k) * g*(k*s)
            scaled = gstar_half(Fraction(k) * s) / Fraction(k)
            require(cur == scaled, f"Exact alpha=1/2 k={k} composition at s={s}")

    # Case alpha = 2/3 (q = 2, c_k = k**(-1/2)) and alpha = 3/4 (q = 3, c_k = k**(-1/3)) via certified Iv!
    for q_int in [2, 3]:
        def gstar_q(s_iv, q=q_int):
            if s_iv.lo >= ZERO:
                sq = iv_pow_int(s_iv, q)
                return round_out(s_iv / iv_nth_root(Iv(ONE) - sq, q), bits=80)
            if s_iv.hi <= ZERO:
                sq = iv_pow_int(-s_iv, q)
                return round_out(s_iv / iv_nth_root(Iv(ONE) + sq, q), bits=80)
            raise RuntimeError("s_iv must have definite sign for gstar_q")

        for k in [2, 3, 4]:
            ck_inv = iv_nth_root(Iv(k), q_int, bits=80)  # k**(1/q)
            for s_q in [Fraction(-1, 2), Fraction(-1, 5), Fraction(1, 5), Fraction(1, 3)]:
                cur = Iv(s_q)
                for _ in range(k):
                    cur = gstar_q(cur)
                expected = round_out(gstar_q(ck_inv * Iv(s_q)) / ck_inv, bits=80)
                diff = cur - expected
                require(diff.lo <= ZERO <= diff.hi and diff.width() < Fraction(1, 10 ** 15),
                        f"alpha-power q={q_int} k={k} composition at s={s_q}")

    # 3(b) CERTIFIED INTERVAL-ARITHMETIC NONLINEAR CLT MONOTONE SANDWICH
    # Verify T_-(x) <= T(x) <= T_+(x) on [-delta, delta], and k * T^{\circ k}(s/k) in [g_{1/2, a_-}^*(s), g_{1/2, a_+}^*(s)]
    # 1. Triangular Discrimination: f_tri*(x) = 4 - x - 4*sqrt(1 - x) = x + (1/2)*x^2 + (1/4)*x^3 + ...
    #    Strictly increasing on (-inf, 1), so T([a, b]) = [T(a).lo, T(b).hi] (eliminates interval dependency).
    #    Here kappa_2 = f_tri''(1) = 1 => beta = 1/(2*kappa_2) = 1/2, a = 1/beta = 2!
    def T_tri_pt(x_q):
        x = Iv(x_q)
        return round_out(Iv(FOUR) - x - Iv(FOUR) * iv_sqrt(Iv(ONE) - x, bits=96), bits=96)

    def T_tri(x_iv):
        return Iv(T_tri_pt(x_iv.lo).lo, T_tri_pt(x_iv.hi).hi)

    # 2. Jensen-Shannon: f_js*(x) = -ln(2 - exp(x)) = x + x^2 + (7/6)*x^3 + ...
    #    Strictly increasing on (-inf, ln 2), so T([a, b]) = [T(a).lo, T(b).hi].
    #    Here kappa_2 = f_js''(1) = 1/2 => beta = 1/(2*kappa_2) = 1, a = 1/beta = 1!
    def T_js_pt(x_q):
        x = Iv(x_q)
        return round_out(-iv_log(Iv(TWO) - iv_exp(x, terms=25, bits=96), terms=25, bits=96), bits=96)

    def T_js(x_iv):
        return Iv(T_js_pt(x_iv.lo).lo, T_js_pt(x_iv.hi).hi)

    def T_stable_half(x_iv, beta_q):
        # s / (1 - beta*s) is strictly increasing on (-inf, 1/beta)
        lo_v = x_iv.lo / (ONE - beta_q * x_iv.lo)
        hi_v = x_iv.hi / (ONE - beta_q * x_iv.hi)
        return round_out(Iv(lo_v, hi_v), bits=96)

    clt_cases = [
        ("Triangular", T_tri, HALF, Fraction(1, 20), Fraction(1, 50), 200, [Fraction(-1, 2), Fraction(1, 2), Fraction(1)]),
        ("JensenShannon", T_js, ONE, Fraction(1, 10), Fraction(1, 100), 100, [Fraction(-1, 3), Fraction(1, 4), Fraction(2, 5)]),
    ]
    for name, T_fn, beta, eps, delta, k_steps, s_list in clt_cases:
        beta_lo = beta - eps
        beta_hi = beta + eps
        # Certify local sandwich T_-(x) <= T(x) <= T_+(x) on [-delta, delta] at grid points
        for num in range(-4, 5):
            if num == 0:
                continue
            xq = delta * Fraction(num, 4)
            t_lo = T_stable_half(Iv(xq), beta_lo)
            t_mid = T_fn(Iv(xq))
            t_hi = T_stable_half(Iv(xq), beta_hi)
            require(t_lo.hi < t_mid.lo and t_mid.hi < t_hi.lo, f"{name} local sandwich at x={xq}")

        # Certify k-fold CLT sandwich for k * T^{\circ k}(s/k)
        for s_q in s_list:
            cur = Iv(s_q / Fraction(k_steps))
            for _ in range(k_steps):
                require(cur.lo >= -delta and cur.hi <= delta, f"{name} iterate stays in [-delta, delta]")
                cur = T_fn(cur)
            rescaled = Iv(k_steps) * cur
            bound_lo = T_stable_half(Iv(s_q), beta_lo)
            bound_hi = T_stable_half(Iv(s_q), beta_hi)
            require(bound_lo.hi < rescaled.lo and rescaled.hi < bound_hi.lo,
                    f"{name} CLT sandwich violated at s={s_q}: rescaled=[{rescaled.lo}, {rescaled.hi}]")


# ---------------------------------------------------------------------------
# Suite 4: Theorem 4 (Restricted f-Divergence Integral Representation)
# ---------------------------------------------------------------------------

def chi2_f(t):
    return (t - ONE) ** 2


def chi2_fstar(s):
    return Fraction(-1) if s <= Fraction(-2) else s + s * s / FOUR


def chi2_var_obj(P, Q, rho):
    return sum(p * r - q * chi2_fstar(r) for p, q, r in zip(P, Q, rho, strict=True))


def int_gamma_chi2_linear(a, b, alpha, beta):
    """Exact integral int_a^b (alpha*pi + beta) * (2/pi^3) d pi = [-2*alpha/pi - beta/pi^2]_a^b."""
    if not (ZERO < a <= b <= ONE):
        raise RuntimeError("Integration bounds must satisfy 0 < a <= b <= 1")
    return (-TWO * alpha / b - beta / (b * b)) - (-TWO * alpha / a - beta / (a * a))


def exact_rhs_integral_chi2(P, Q, H_sets):
    """
    Exact rational evaluation of int_0^1 sup_{A in H_sets} Delta L^{0-1}(pi, P, Q; A) * (2/pi^3) d pi.
    Assumes empty set and full set are in H_sets (so integrand vanishes near 0 and 1 when P << Q and Q << P).
    Computes exact upper envelope of linear functions h_A(pi) = (P(A) + Q(A))*pi - Q(A).
    """
    validate_prob_dist(P)
    validate_prob_dist(Q)
    # Build lines (slope m_A = P(A) + Q(A), intercept c_A = -Q(A), set A)
    lines = []
    for A in H_sets:
        pA = sum(P[i] for i in A)
        qA = sum(Q[i] for i in A)
        lines.append((pA + qA, -qA, A))

    # Collect all pairwise intersection points in (0, 1) plus 1/2
    breaks = {HALF}
    for i in range(len(lines)):
        m1, c1, _ = lines[i]
        for j in range(i + 1, len(lines)):
            m2, c2, _ = lines[j]
            if m1 != m2:
                x = (c2 - c1) / (m1 - m2)
                if ZERO < x < ONE:
                    breaks.add(x)
    pts = [ZERO] + sorted(breaks) + [ONE]

    total = ZERO
    for idx in range(len(pts) - 1):
        a, b = pts[idx], pts[idx + 1]
        mid = (a + b) / TWO
        # Pick winning line at midpoint (strictly same winner across (a, b))
        best_val = None
        best_line = None
        for m, c, A in lines:
            v = m * mid + c
            if best_val is None or v > best_val:
                best_val = v
                best_line = (m, c)
        m_win, c_win = best_line
        if mid <= HALF:
            alpha, beta = m_win, c_win
        else:
            # Delta L = h_A(pi) - (2*pi - 1) = (m_win - 2)*pi + (c_win + 1)
            alpha, beta = m_win - TWO, c_win + ONE
        if alpha == ZERO and beta == ZERO:
            continue
        if a == ZERO:
            raise RuntimeError("Integral diverges at pi = 0 (positive mass at Q=0)")
        total += int_gamma_chi2_linear(a, b, alpha, beta)
    return total


def exact_layer_cake_chi2_single(P, Q, rho):
    """Exact rational evaluation of int_0^1 Delta L^{0-1}(pi, P, Q; 1{rho >= s_pi}) * (2/pi^3) d pi."""
    # For chi^2, s_pi = 2*(1-pi)/pi - 2 = 2/pi - 4, so rho(x) >= s_pi <=> pi >= 2/(rho(x) + 4)
    # Clamp rho below at f'(0+) = -2 as in Lemma 4.1
    thresholds = set([HALF])
    for r in rho:
        if r > Fraction(-2):
            pi_r = TWO / (r + FOUR)
            if ZERO < pi_r < ONE:
                thresholds.add(pi_r)
    pts = [ZERO] + sorted(thresholds) + [ONE]
    total = ZERO
    for idx in range(len(pts) - 1):
        a, b = pts[idx], pts[idx + 1]
        mid = (a + b) / TWO
        s_mid = TWO / mid - FOUR
        A = [i for i, r in enumerate(rho) if r >= s_mid]
        pA = sum(P[i] for i in A)
        qA = sum(Q[i] for i in A)
        if mid <= HALF:
            alpha, beta = pA + qA, -qA
        else:
            alpha, beta = pA + qA - TWO, ONE - qA
        if alpha == ZERO and beta == ZERO:
            continue
        require(a > ZERO, "Layer-cake segment must stay away from pi=0 for finite witness")
        total += int_gamma_chi2_linear(a, b, alpha, beta)
    return total


def verify_suite4_theorem4():
    # 4(a) Lemma 4.1: Exact Layer-Cake Identity on nontrivial 3-point & 4-point distributions and arbitrary witnesses
    P3 = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
    Q3 = [Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)]
    for rho in [
        [FOUR, ZERO, Fraction(-4, 3)],          # Bayes optimal
        [Fraction(3, 2), Fraction(-1, 2), Fraction(-3, 2)],  # Suboptimal interior
        [Fraction(5), Fraction(1), Fraction(-2)],            # Touches -2 boundary
        [Fraction(2), Fraction(2), Fraction(-1)],            # Tied levels
    ]:
        lhs = chi2_var_obj(P3, Q3, rho)
        rhs = exact_layer_cake_chi2_single(P3, Q3, rho)
        require(lhs == rhs, f"Layer-Cake Identity failed for rho={rho}: {lhs} != {rhs}")

    # Check strict inequality when rho dips below f'(0+) = -2
    rho_below = [TWO, ZERO, Fraction(-5)]
    require(chi2_var_obj(P3, Q3, rho_below) < exact_layer_cake_chi2_single(P3, Q3, rho_below),
            "Strict inequality when rho dips below f'(0+)")

    # 4(b) Witness 1: Zero-threshold scale distortion (|X|=2)
    # Constant-augmented C_0^+(F_c) = {(), (0,), (1,), (0,1)} gives RHS = 4/3 > LHS;
    # Literal unaugmented C_0(F_c) = {(0,), (1,)} has negative gain pi - 1/4 near pi = 0 (diverges to -inf).
    P2 = [Fraction(3, 4), Fraction(1, 4)]
    Q2 = [Fraction(1, 4), Fraction(3, 4)]
    full_chi2_2 = sum(q * chi2_f(p / q) for p, q in zip(P2, Q2, strict=True))
    require(full_chi2_2 == Fraction(4, 3), "Witness 1 full chi^2 == 4/3")
    rhs1 = exact_rhs_integral_chi2(P2, Q2, [(), (0,), (1,), (0, 1)])
    require(rhs1 == Fraction(4, 3), "Witness 1 constant-augmented RHS == 4/3")
    # Unaugmented C_0(F_c) diverges at pi = 0 because max_{A in {(0,),(1,)}} (pi*P(A) - (1-pi)*Q(A)) = pi - 1/4 < 0 on (0, 1/4)
    pi_probe = Fraction(1, 8)
    best_unaug = max(pi_probe * P2[i] - (ONE - pi_probe) * Q2[i] for i in [0, 1])
    require(best_unaug == pi_probe - QUARTER and best_unaug < ZERO, "Witness 1 unaugmented negative gain near pi=0")
    expect_reject(
        lambda: exact_rhs_integral_chi2(P2, Q2, [(0,), (1,)]),
        "Integral diverges at pi = 0",
        "Witness 1 unaugmented diverges to -inf",
    )
    for c, expected_lhs in [(HALF, Fraction(7, 16)), (ONE, Fraction(3, 4)), (TWO, ONE)]:
        F_c = [[c, -c], [-c, c]]
        lhs1 = max(chi2_var_obj(P2, Q2, rho) for rho in F_c)
        require(lhs1 == expected_lhs and lhs1 < rhs1, f"Witness 1 at c={c}: {lhs1} < {rhs1}")

    # 4(a) Finite-slope singular-pair regression: Triangular f(t) = (t-1)^2/(t+1), P=(1,0), Q=(0,1)
    # f''(tau) = 8/(tau+1)^3 => gamma_f(pi) = (1/pi^3)*8/((1-pi)/pi + 1)^3 = 8 identically on (0, 1).
    # f'_inf = 1, f*(s) = 4 - s - 4*sqrt(1 - s) for s <= 1 (and -1 for s <= -3).
    for pi_q in [Fraction(1, 5), Fraction(1, 3), HALF, Fraction(3, 4)]:
        tau_q = (ONE - pi_q) / pi_q
        gamma_tri = (ONE / (pi_q ** 3)) * (Fraction(8) / ((tau_q + ONE) ** 3))
        require(gamma_tri == Fraction(8), f"Triangular gamma_f({pi_q}) == 8")

    def tri_fstar_iv(s_q):
        if s_q > ONE:
            raise RuntimeError("Score exceeds recession slope f'_inf = 1")
        if s_q <= Fraction(-3):
            return Iv(Fraction(-1))
        return Iv(FOUR - s_q) - Iv(FOUR) * iv_sqrt(Iv(ONE - s_q))

    def tri_adm_obj_iv(P_s, Q_s, rho_s):
        for r in rho_s:
            if r > ONE:
                raise RuntimeError("Score exceeds recession slope f'_inf = 1")
        tot = Iv(ZERO)
        for p, q, r in zip(P_s, Q_s, rho_s, strict=True):
            tot = tot + Iv(p) * Iv(r) - Iv(q) * tri_fstar_iv(r)
        return tot

    P_sing = [ONE, ZERO]
    Q_sing = [ZERO, ONE]
    rho_bad = [TWO, ZERO]
    # Naive unrestricted Fenchel objective at rho=(2, 0) under 0*(+inf)=0: 1*2 - 1*f*(0) = 2
    # Weighted threshold integral of rho=(2, 0): 8 * int_0^{1/2} pi d pi = 1 < 2!
    naive_bad = TWO - ZERO  # f*(0) = 4 - 0 - 4*1 = 0
    integral_bad = Fraction(8) * (HALF * HALF / TWO)
    fstar0 = tri_fstar_iv(ZERO)
    require(fstar0.lo == ZERO and fstar0.hi == ZERO, "Triangular f*(0) == 0")
    require(naive_bad == TWO and integral_bad == ONE and naive_bad > integral_bad,
            "Finite-slope singular regression: naive unrestricted 2 > 1 = threshold integral")
    expect_reject(
        lambda: tri_adm_obj_iv(P_sing, Q_sing, rho_bad),
        "Score exceeds recession slope",
        "Admissible triangular evaluator rejects rho=(2,0)",
    )
    # Admissible optimum rho=(1, -3) achieves 1 - f*(-3) = 1 - (-1) = 2 = I_f(P_sing, Q_sing) = 8*int_0^1 min(pi, 1-pi) d pi
    full_tri_sing = Fraction(8) * (TWO * (HALF * HALF / TWO))
    require(full_tri_sing == TWO, "Triangular full integral on singular pair == 2")
    adm_opt = tri_adm_obj_iv(P_sing, Q_sing, [ONE, Fraction(-3)])
    require(adm_opt.lo == TWO and adm_opt.hi == TWO, "Admissible triangular optimum == 2 == I_f(P_sing, Q_sing)")
    for r0 in [Fraction(-3), ZERO, HALF, ONE]:
        for r1 in [Fraction(-4), Fraction(-3), Fraction(-1), ZERO, HALF, ONE]:
            require(tri_adm_obj_iv(P_sing, Q_sing, [r0, r1]).hi <= TWO,
                    f"Admissible triangular bound <= 2 at ({r0}, {r1})")

    # 4(b) Witness 2: Zero-threshold multi-level witness (|X|=3, LHS > RHS)
    rho_opt3 = [FOUR, ZERO, Fraction(-4, 3)]
    lhs2 = chi2_var_obj(P3, Q3, rho_opt3)
    full_chi2_3 = sum(q * chi2_f(p / q) for p, q in zip(P3, Q3, strict=True))
    require(lhs2 == Fraction(8, 9) and full_chi2_3 == Fraction(8, 9), "Witness 2 LHS == 8/9")
    # C_0({rho_opt3}) U {empty, full} = {(), (0, 1), (0, 1, 2)}
    rhs2 = exact_rhs_integral_chi2(P3, Q3, [(), (0, 1), (0, 1, 2)])
    require(rhs2 == Fraction(4, 9) and lhs2 > rhs2, f"Witness 2: {lhs2} > {rhs2}")

    # 4(b) Witness 3: Full-threshold monotone-closed F with Bayes-complete H(F) (|X|=3, LHS < RHS)
    H3 = [(), (0,), (0, 1), (2,), (1, 2), (0, 1, 2)]
    rhs3 = exact_rhs_integral_chi2(P3, Q3, H3)
    require(rhs3 == Fraction(8, 9), "Witness 3 RHS == 8/9 (Bayes-complete H)")
    # Coarsened chi^2 on {{0}, {1,2}} and {{0,1}, {2}}
    chi2_part1 = Fraction(1, 6) * chi2_f(Fraction(3)) + Fraction(5, 6) * chi2_f(Fraction(3, 5))
    chi2_part2 = HALF * chi2_f(Fraction(5, 3)) + HALF * chi2_f(Fraction(1, 3))
    lhs3 = max(chi2_part1, chi2_part2)
    require(chi2_part1 == Fraction(4, 5) and chi2_part2 == Fraction(4, 9), "Witness 3 partition values")
    require(lhs3 == Fraction(4, 5) and rhs3 - lhs3 == Fraction(4, 45), "Witness 3 exact gap 4/45")

    # 4(b) Witness 4: Chain-complete F with non-lattice H(F) (|X|=4, LHS < RHS)
    P4 = [Fraction(3, 10), Fraction(3, 10), Fraction(3, 10), Fraction(1, 10)]
    Q4 = [Fraction(1, 20), Fraction(1, 5), Fraction(1, 5), Fraction(11, 20)]
    H4 = [(), (0,), (1, 2), (0, 1, 2, 3)]
    rhs4 = exact_rhs_integral_chi2(P4, Q4, H4)
    require(rhs4 == Fraction(139, 105), f"Witness 4 RHS == 139/105, got {rhs4}")
    # Optimal coarsened witnesses on {{0}, {1,2,3}} and {{1,2}, {0,3}}
    rho_4a = [Fraction(10), Fraction(-10, 19), Fraction(-10, 19), Fraction(-10, 19)]
    rho_4b = [Fraction(-2, 3), ONE, ONE, Fraction(-2, 3)]
    v4a = chi2_var_obj(P4, Q4, rho_4a)
    v4b = chi2_var_obj(P4, Q4, rho_4b)
    require(v4a == Fraction(25, 19) and v4b == Fraction(1, 6), "Witness 4 coarsened optima")
    # Verify both witnesses satisfy {rho >= t} in H4 for all t
    require(rho_4a[0] > rho_4a[1] and rho_4b[1] > rho_4b[0], "Witness 4 level-set membership in H4")
    require(rhs4 - max(v4a, v4b) == Fraction(16, 1995), "Witness 4 exact gap 16/1995")

    # 4(c) Sufficiency verification on a nontrivial 4-point distributive lattice (Birkhoff diamond preorder):
    # Preorder: 3 < 1, 3 < 2, 1 < 0, 2 < 0 (1 and 2 incomparable).
    # Upper sets H_lat = {(), (0,), (0,1), (0,2), (0,1,2), (0,1,2,3)} (closed under union and intersection!)
    H_lat = [(), (0,), (0, 1), (0, 2), (0, 1, 2), (0, 1, 2, 3)]
    H_lat_sets = [frozenset(s) for s in H_lat]
    for A in H_lat_sets:
        for B in H_lat_sets:
            require((A | B) in H_lat_sets and (A & B) in H_lat_sets, "H_lat is a distributive lattice")

    # Test on (P_lat, Q_lat) where element 3 has HIGHER p/q than 1, so isotonic regression pools non-trivially!
    P_lat = [Fraction(2, 5), Fraction(1, 10), Fraction(3, 10), Fraction(1, 5)]
    Q_lat = [Fraction(1, 10), Fraction(3, 10), Fraction(3, 10), Fraction(3, 10)]
    rhs_lat = exact_rhs_integral_chi2(P_lat, Q_lat, H_lat)
    # Find optimal nested chain via A_min(pi):
    # Likelihood ratios p/q: x0=4, x1=1/3, x2=1, x3=2/3.
    # Since 3 < 1 in preorder (x1 must be >= x3), x1 and x3 pool to (P1+P3)/(Q1+Q3) = (3/10)/(6/10) = 1/2!
    # Check ratios: x0: 4 > x2: 1 > {x1, x3}: 1/2!
    # Optimal chain: () < (0,) < (0,2) < (0,1,2,3), ALL in H_lat!
    # Corresponding straddling preorder-monotone witness rho* = 2*(r - 1) = (6, -1, 0, -1):
    rho_lat_opt = [Fraction(6), Fraction(-1), ZERO, Fraction(-1)]
    # Verify rho_lat_opt is preorder-monotone (rho[0] >= rho[1], rho[0] >= rho[2], rho[1] >= rho[3], rho[2] >= rho[3])
    require(
        rho_lat_opt[0] >= rho_lat_opt[1] >= rho_lat_opt[3]
        and rho_lat_opt[0] >= rho_lat_opt[2] >= rho_lat_opt[3],
        "rho_lat_opt is preorder-monotone",
    )
    lhs_lat = chi2_var_obj(P_lat, Q_lat, rho_lat_opt)
    require(lhs_lat == rhs_lat, f"Theorem 4(c) lattice sufficiency equality: {lhs_lat} == {rhs_lat}")

    # 4(c) Necessity verification: general M = 100 construction on BOTH non-union-closed and non-intersection-closed H
    # Case 1: Non-union-closed H_nu on X = {0, 1, 2, 3} with D0={0}, D1={1}, D2={2}, D3={3}, A={0,1}, B={0,2}, U={0,1,2} not in H_nu
    H_nu = [(), (0,), (0, 1), (0, 2), (1, 2), (0, 1, 2, 3)]
    M = Fraction(100)
    p_tilde = [M, THREE, Fraction(6), ONE / M]
    q_tilde = [ONE / M, ONE, FOUR, M]
    ZP = sum(p_tilde)
    ZQ = sum(q_tilde)
    P_nu = [x / ZP for x in p_tilde]
    Q_nu = [x / ZQ for x in q_tilde]

    def h_tilde(pi_t, A):
        return pi_t * sum(p_tilde[i] for i in A) - (ONE - pi_t) * sum(q_tilde[i] for i in A)

    # At pi_tilde = 1/3, A = (0, 1) strictly beats EVERY other S in H_nu!
    vA_1 = h_tilde(Fraction(1, 3), (0, 1))
    for S in H_nu:
        if S != (0, 1):
            require(vA_1 > h_tilde(Fraction(1, 3), S), f"A=(0,1) must uniquely win at 1/3 over {S}")
    # At pi_tilde = 3/5, B = (0, 2) strictly beats EVERY other S in H_nu!
    vB_2 = h_tilde(Fraction(3, 5), (0, 2))
    for S in H_nu:
        if S != (0, 2):
            require(vB_2 > h_tilde(Fraction(3, 5), S), f"B=(0,2) must uniquely win at 3/5 over {S}")

    # Certify exact strict gap RHS > max_chain LHS on H_nu
    rhs_nu = exact_rhs_integral_chi2(P_nu, Q_nu, H_nu)
    # Enumerate all maximal chains in H_nu and compute coarsened chi^2 of each chain
    chains_nu = [
        [(0,), (0, 1), (0, 1, 2, 3)],
        [(0,), (0, 2), (0, 1, 2, 3)],
        [(1, 2), (0, 1, 2, 3)],
    ]
    best_chain_nu = ZERO
    for ch in chains_nu:
        prev = set()
        val = ZERO
        for C in ch:
            S = set(C) - prev
            pS = sum(P_nu[i] for i in S)
            qS = sum(Q_nu[i] for i in S)
            val += qS * chi2_f(pS / qS)
            prev = set(C)
        if val > best_chain_nu:
            best_chain_nu = val
    require(rhs_nu > best_chain_nu, f"Non-union-closed M=100 strict gap: {rhs_nu} > {best_chain_nu}")

    # Case 2: Non-intersection-closed H_ni = complements of H_nu (swap P <-> Q!)
    H_ni = [tuple(sorted(set(range(4)) - set(S))) for S in H_nu]
    P_ni, Q_ni = Q_nu, P_nu
    rhs_ni = exact_rhs_integral_chi2(P_ni, Q_ni, H_ni)
    # H_ni = {(0,1,2,3), (1,2,3), (2,3), (1,3), (0,3), ()} -> (2,3) cap (1,3) = (3,) NOT in H_ni!
    require((3,) not in H_ni, "H_ni is indeed not closed under intersection")
    valid_chains_ni = [
        [(2, 3), (1, 2, 3), (0, 1, 2, 3)],
        [(1, 3), (1, 2, 3), (0, 1, 2, 3)],
        [(0, 3), (0, 1, 2, 3)],
    ]
    best_chain_ni = ZERO
    for ch in valid_chains_ni:
        prev = set()
        val = ZERO
        for C in ch:
            require(C in H_ni, "Chain member must be in H_ni")
            S = set(C) - prev
            pS = sum(P_ni[i] for i in S)
            qS = sum(Q_ni[i] for i in S)
            val += qS * chi2_f(pS / qS)
            prev = set(C)
        if val > best_chain_ni:
            best_chain_ni = val
    require(rhs_ni > best_chain_ni, f"Non-intersection-closed dual M=100 strict gap: {rhs_ni} > {best_chain_ni}")


def main():
    verify_suite0_helpers()
    verify_suite1_theorem1()
    verify_suite2_theorem2()
    verify_suite3_theorem3()
    verify_suite4_theorem4()
    print(f"ALL CHECKS PASSED: {CHECKS_PASSED} exact rational/algebraic/interval checks verified.")


if __name__ == "__main__":
    main()
