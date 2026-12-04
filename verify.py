#!/usr/bin/env python3
"""Exact-oracle, zero-float verifier for:
Berman, Dur, and Shaked-Monderer (2015), Section 3.3 / Goldberg and Shaked-Monderer (2014),
Section 6 Remark 2 / Hiriart-Urruty and Seeger (2010), Section 6:
Maximal angles of sums of acute cones, PSD_n + N_n, and low-dimensional copositive cones.

Pure Python 3 stdlib only. Zero floats, zero complex numbers, zero assert statements.
Must pass 100% under `python3 -I -O verify.py`.
"""

from fractions import Fraction
from itertools import combinations, permutations
import math
import sys


# ---------------------------------------------------------------------------
# Fail-closed check harness (zero assert, zero check(True, ...))
# ---------------------------------------------------------------------------

class VerificationFailure(RuntimeError):
    """Raised immediately if any verification check fails."""


_CHECKS_PASSED = 0


def check(condition, message):
    """Verify a concrete boolean condition without using assert."""
    global _CHECKS_PASSED
    if not isinstance(condition, bool):
        raise VerificationFailure(f"Non-boolean check condition ({type(condition).__name__}): {message}")
    if not condition:
        raise VerificationFailure(f"FAILED: {message}")
    _CHECKS_PASSED += 1


# ---------------------------------------------------------------------------
# Exact outward-rounded rational interval arithmetic
# ---------------------------------------------------------------------------

def isqrt_floor_rat(q, scale_den):
    """Return exact integer floor(sqrt(q) * scale_den) for q >= 0, scale_den >= 1."""
    if not isinstance(q, Fraction) or q < 0:
        raise ValueError("q must be a nonnegative Fraction")
    if not isinstance(scale_den, int) or scale_den <= 0:
        raise ValueError("scale_den must be a positive int")
    num = q.numerator * scale_den * scale_den
    den = q.denominator
    # floor(sqrt(num / den)) = isqrt(num // den)
    return math.isqrt(num // den)


def sqrt_ival(q, scale_den=10**18):
    """Return outward-rounded Ival containing sqrt(q) for exact Fraction q >= 0."""
    if not isinstance(q, Fraction) or q < 0:
        raise ValueError("sqrt_ival requires nonnegative Fraction")
    if q == 0:
        return Ival(Fraction(0), Fraction(0))
    lo_int = isqrt_floor_rat(q, scale_den)
    lo = Fraction(lo_int, scale_den)
    if lo * lo == q:
        return Ival(lo, lo)
    hi = Fraction(lo_int + 1, scale_den)
    # Fail-closed soundness verification of the bracket
    if not (lo * lo <= q <= hi * hi):
        raise VerificationFailure("Interval sqrt bracket soundness violation")
    return Ival(lo, hi)


class Ival:
    """Closed rational interval [lo, hi] with exact outward-rounded operations."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        lo_f = Fraction(lo)
        hi_f = lo_f if hi is None else Fraction(hi)
        if lo_f > hi_f:
            raise ValueError(f"Invalid interval: lo={lo_f} > hi={hi_f}")
        self.lo = lo_f
        self.hi = hi_f

    def __add__(self, other):
        o = other if isinstance(other, Ival) else Ival(other)
        return Ival(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, other):
        o = other if isinstance(other, Ival) else Ival(other)
        return Ival(self.lo - o.hi, self.hi - o.lo)

    def __neg__(self):
        return Ival(-self.hi, -self.lo)

    def __mul__(self, other):
        o = other if isinstance(other, Ival) else Ival(other)
        prods = (
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        )
        return Ival(min(prods), max(prods))

    def __truediv__(self, other):
        o = other if isinstance(other, Ival) else Ival(other)
        if o.lo <= 0 <= o.hi:
            raise ZeroDivisionError("Interval division across zero")
        inv = Ival(Fraction(1) / o.hi, Fraction(1) / o.lo)
        return self * inv

    def width(self):
        return self.hi - self.lo


def strict_desc_intervals(ivals):
    """Fail-closed check that intervals are strictly descending: cur.lo > nxt.hi."""
    for cur, nxt in zip(ivals[:-1], ivals[1:], strict=True):
        if not (cur.lo > nxt.hi):
            return False
    return True


# ---------------------------------------------------------------------------
# Exact quadratic number field Q(sqrt(d)) for square-free integer d >= 2
# ---------------------------------------------------------------------------

class QExt:
    """Exact element a + b*sqrt(d) in Q(sqrt(d)) with a, b in Fraction."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a, b=0, d=5):
        if not isinstance(d, int) or d < 2:
            raise ValueError("d must be an integer >= 2")
        s = math.isqrt(d)
        if s * s == d:
            raise ValueError(f"d={d} must be non-square")
        self.a = Fraction(a)
        self.b = Fraction(b)
        self.d = d

    def _coerce(self, other):
        if isinstance(other, QExt):
            if other.d != self.d:
                raise ValueError(f"Mismatched quadratic fields Q(sqrt({self.d})) vs Q(sqrt({other.d}))")
            return other
        return QExt(Fraction(other), 0, self.d)

    def __add__(self, other):
        o = self._coerce(other)
        return QExt(self.a + o.a, self.b + o.b, self.d)

    def __radd__(self, other):
        return self._coerce(other) + self

    def __sub__(self, other):
        o = self._coerce(other)
        return QExt(self.a - o.a, self.b - o.b, self.d)

    def __rsub__(self, other):
        return self._coerce(other) - self

    def __neg__(self):
        return QExt(-self.a, -self.b, self.d)

    def __mul__(self, other):
        o = self._coerce(other)
        return QExt(
            self.a * o.a + self.d * self.b * o.b,
            self.a * o.b + self.b * o.a,
            self.d,
        )

    def __rmul__(self, other):
        return self._coerce(other) * self

    def __truediv__(self, other):
        o = self._coerce(other)
        norm = o.a * o.a - self.d * o.b * o.b
        if norm == 0:
            raise ZeroDivisionError("Division by zero in Q(sqrt(d))")
        return QExt(
            (self.a * o.a - self.d * self.b * o.b) / norm,
            (self.b * o.a - self.a * o.b) / norm,
            self.d,
        )

    def __eq__(self, other):
        o = self._coerce(other)
        return self.a == o.a and self.b == o.b

    def sign(self):
        """Exact sign in {-1, 0, +1} of a + b*sqrt(d)."""
        a, b, d = self.a, self.b, self.d
        if a == 0 and b == 0:
            return 0
        if a >= 0 and b >= 0:
            return 1
        if a <= 0 and b <= 0:
            return -1
        # Opposite signs: compare a^2 vs d * b^2
        lhs = a * a
        rhs = d * b * b
        if a > 0:
            # b < 0: a + b*sqrt(d) > 0 iff a^2 > d*b^2
            if lhs > rhs:
                return 1
            if lhs < rhs:
                return -1
            return 0
        # a < 0, b > 0: a + b*sqrt(d) > 0 iff d*b^2 > a^2
        if rhs > lhs:
            return 1
        if rhs < lhs:
            return -1
        return 0

    def __lt__(self, other):
        return (self - self._coerce(other)).sign() < 0

    def __le__(self, other):
        return (self - self._coerce(other)).sign() <= 0

    def __gt__(self, other):
        return (self - self._coerce(other)).sign() > 0

    def __ge__(self, other):
        return (self - self._coerce(other)).sign() >= 0

    def to_ival(self, scale_den=10**18):
        """Exact outward-rounded rational interval enclosure of a + b*sqrt(d)."""
        sd = sqrt_ival(Fraction(self.d), scale_den)
        return Ival(self.a) + Ival(self.b) * sd

    def __repr__(self):
        return f"QExt({self.a}, {self.b}, d={self.d})"


# ---------------------------------------------------------------------------
# Exact linear algebra & LDL^T PSD verifier (works over Fraction or QExt)
# ---------------------------------------------------------------------------

def zero_of(sample):
    if isinstance(sample, QExt):
        return QExt(0, 0, sample.d)
    return Fraction(0)


def one_of(sample):
    if isinstance(sample, QExt):
        return QExt(1, 0, sample.d)
    return Fraction(1)


def is_zero(val):
    if isinstance(val, QExt):
        return val.sign() == 0
    return val == 0


def is_neg(val):
    if isinstance(val, QExt):
        return val.sign() < 0
    return val < 0


def is_pos(val):
    if isinstance(val, QExt):
        return val.sign() > 0
    return val > 0


def is_symmetric(mat):
    n = len(mat)
    if any(len(row) != n for row in mat):
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if mat[i][j] != mat[j][i]:
                return False
    return True


def exact_ldlt_psd(mat):
    """Exact Schur-complement LDL^T PSD certification for symmetric matrices.

    Returns (is_psd: bool, rank: int, L, D) where M == L * diag(D) * L^T
    whenever is_psd is True. Coerces int entries to Fraction; works over
    int, Fraction, or QExt with zero floating-point division.
    """
    n = len(mat)
    if n == 0 or not is_symmetric(mat):
        return False, -1, None, None
    A = [
        [Fraction(x) if isinstance(x, int) and not isinstance(x, bool) else x for x in row]
        for row in mat
    ]
    z = zero_of(A[0][0])
    o = one_of(A[0][0])
    L = [[o if i == j else z for j in range(n)] for i in range(n)]
    D = [z for _ in range(n)]
    rank = 0

    for i in range(n):
        piv = A[i][i]
        if is_neg(piv):
            return False, -1, None, None
        if is_zero(piv):
            for j in range(i + 1, n):
                if not is_zero(A[j][i]):
                    return False, -1, None, None
            D[i] = z
            continue
        D[i] = piv
        rank += 1
        for j in range(i + 1, n):
            L[j][i] = A[j][i] / piv
        for j in range(i + 1, n):
            lji = L[j][i]
            if is_zero(lji):
                continue
            for k in range(j, n):
                lki = L[k][i]
                if not is_zero(lki):
                    A[j][k] = A[j][k] - lji * piv * lki
                    A[k][j] = A[j][k]

    # Independently reconstruct L * diag(D) * L^T and check exact equality with mat
    for i in range(n):
        for j in range(n):
            acc = z
            for k in range(n):
                acc = acc + L[i][k] * D[k] * L[j][k]
            orig = Fraction(mat[i][j]) if isinstance(mat[i][j], int) and not isinstance(mat[i][j], bool) else mat[i][j]
            if acc != orig:
                return False, -1, None, None
    return True, rank, L, D


def mat_frob_inner(A, B):
    z = zero_of(A[0][0])
    acc = z
    for row_a, row_b in zip(A, B, strict=True):
        for a, b in zip(row_a, row_b, strict=True):
            acc = acc + a * b
    return acc


def mat_add(A, B):
    return [
        [a + b for a, b in zip(ra, rb, strict=True)]
        for ra, rb in zip(A, B, strict=True)
    ]


def mat_sub(A, B):
    return [
        [a - b for a, b in zip(ra, rb, strict=True)]
        for ra, rb in zip(A, B, strict=True)
    ]


def mat_scale(s, A):
    return [[s * a for a in row] for row in A]


def mat_is_nonneg(A):
    return all(not is_neg(x) for row in A for x in row)


def mat_mul(A, B):
    if not A or not B or not A[0] or not B[0]:
        raise ValueError("Empty matrix in mat_mul")
    m = len(A)
    k_a = len(A[0])
    if any(len(row) != k_a for row in A):
        raise ValueError("Ragged left matrix in mat_mul")
    k_b = len(B)
    p = len(B[0])
    if any(len(row) != p for row in B):
        raise ValueError("Ragged right matrix in mat_mul")
    if k_a != k_b:
        raise ValueError(f"Dimension mismatch in mat_mul: ({m}x{k_a}) vs ({k_b}x{p})")
    z = zero_of(A[0][0])
    out = [[z for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for k in range(k_a):
            aik = A[i][k]
            if is_zero(aik):
                continue
            for j in range(p):
                out[i][j] = out[i][j] + aik * B[k][j]
    return out


# ---------------------------------------------------------------------------
# Exact multivariate rational polynomial ring for symbolic identity checks
# ---------------------------------------------------------------------------

class Poly:
    """Exact multivariate polynomial over Q represented as {exp_tuple: Fraction}."""

    __slots__ = ("terms", "nvars")

    def __init__(self, nvars, terms=None):
        self.nvars = nvars
        clean = {}
        if terms:
            for exp, coeff in terms.items():
                c = Fraction(coeff)
                if c != 0:
                    clean[exp] = c
        self.terms = clean

    @classmethod
    def var(cls, nvars, idx):
        exp = tuple(1 if i == idx else 0 for i in range(nvars))
        return cls(nvars, {exp: Fraction(1)})

    @classmethod
    def const(cls, nvars, val):
        c = Fraction(val)
        if c == 0:
            return cls(nvars, {})
        return cls(nvars, {tuple(0 for _ in range(nvars)): c})

    def _coerce(self, other):
        if isinstance(other, Poly):
            if other.nvars != self.nvars:
                raise ValueError("Mismatched polynomial variable count")
            return other
        return Poly.const(self.nvars, other)

    def __add__(self, other):
        o = self._coerce(other)
        out = dict(self.terms)
        for exp, c in o.terms.items():
            out[exp] = out.get(exp, Fraction(0)) + c
        return Poly(self.nvars, out)

    def __radd__(self, other):
        return self._coerce(other) + self

    def __sub__(self, other):
        o = self._coerce(other)
        out = dict(self.terms)
        for exp, c in o.terms.items():
            out[exp] = out.get(exp, Fraction(0)) - c
        return Poly(self.nvars, out)

    def __rsub__(self, other):
        return self._coerce(other) - self

    def __neg__(self):
        return Poly(self.nvars, {e: -c for e, c in self.terms.items()})

    def __mul__(self, other):
        o = self._coerce(other)
        out = {}
        for e1, c1 in self.terms.items():
            for e2, c2 in o.terms.items():
                e = tuple(x + y for x, y in zip(e1, e2, strict=True))
                out[e] = out.get(e, Fraction(0)) + c1 * c2
        return Poly(self.nvars, out)

    def __rmul__(self, other):
        return self._coerce(other) * self

    def is_zero(self):
        return len(self.terms) == 0


# ---------------------------------------------------------------------------
# Section 0: Unit tests and negative controls for exact helpers
# ---------------------------------------------------------------------------

def verify_helpers_and_negative_controls():
    # 1. QExt arithmetic and sign exactness over Q(sqrt(5)) and Q(sqrt(2))
    s5 = QExt(0, 1, 5)
    check(s5 * s5 == QExt(5, 0, 5), "sqrt(5)^2 == 5")
    phi = QExt(Fraction(1, 2), Fraction(1, 2), 5)
    check(phi * phi == phi + 1, "golden ratio phi^2 == phi + 1")
    inv_phi = QExt(1, 0, 5) / phi
    check(inv_phi == QExt(Fraction(-1, 2), Fraction(1, 2), 5), "1/phi == phi - 1")
    check((QExt(2, 0, 5) - s5).sign() == -1, "2 - sqrt(5) < 0")
    check((QExt(9, 0, 5) - QExt(0, 4, 5)).sign() == 1, "9 - 4*sqrt(5) > 0 (81 > 80)")
    check((QExt(9, 0, 5) - QExt(0, 4, 5)).to_ival().lo > 0, "Ival(9 - 4*sqrt(5)) strictly positive")

    s2 = QExt(0, 1, 2)
    check(s2 * s2 == QExt(2, 0, 2), "sqrt(2)^2 == 2")
    check((QExt(7, 0, 2) - QExt(0, 5, 2)).sign() == -1, "7 - 5*sqrt(2) < 0 (49 < 50)")

    # 2. Interval ordering strictness (negative controls: touching, equal-point, and overlapping intervals MUST fail!)
    iv_a = Ival(Fraction(3, 5), Fraction(3, 4))
    iv_b = Ival(Fraction(1, 4), Fraction(1, 2))
    iv_touch = Ival(Fraction(1, 2), Fraction(3, 4))
    iv_c = Ival(Fraction(1, 3), Fraction(2, 3))
    iv_pt = Ival(Fraction(1, 2), Fraction(1, 2))
    check(strict_desc_intervals([iv_a, iv_b]), "strictly separated descending intervals pass")
    check(not strict_desc_intervals([iv_touch, iv_b]), "negative control: touching intervals rejected")
    check(not strict_desc_intervals([iv_pt, iv_pt]), "negative control: equal point intervals rejected")
    check(not strict_desc_intervals([iv_a, iv_c]), "negative control: overlapping intervals rejected")
    check(not strict_desc_intervals([iv_a, iv_a]), "negative control: equal non-point intervals rejected")

    # 3. Exact LDL^T PSD verifier & matrix helper contracts (positive and negative controls)
    ok_int, rk_int, L_int, D_int = exact_ldlt_psd([[7, 29], [29, 121]])
    check(
        ok_int and rk_int == 2 and isinstance(D_int[1], Fraction) and D_int[1] == Fraction(6, 7),
        "integer input [[7,29],[29,121]] coerced to exact Fraction LDL^T (zero floats)",
    )
    check(not is_symmetric([[1, 2], [2]]), "ragged matrix returns False in is_symmetric without raising")
    raised_mismatch = False
    try:
        mat_mul([[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], [[Fraction(1)], [Fraction(2)], [Fraction(3)]])
    except ValueError as exc:
        raised_mismatch = "Dimension mismatch" in str(exc)
    check(raised_mismatch, "mat_mul rejects surplus right-hand rows with ValueError")
    psd_singular = [
        [Fraction(1), Fraction(-1), Fraction(0)],
        [Fraction(-1), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0)],
    ]
    ok, rk, _, _ = exact_ldlt_psd(psd_singular)
    check(ok and rk == 1, "singular rank-1 PSD matrix certified")

    not_psd_indef = [
        [Fraction(0), Fraction(1)],
        [Fraction(1), Fraction(0)],
    ]
    ok_neg1, _, _, _ = exact_ldlt_psd(not_psd_indef)
    check(not ok_neg1, "negative control: [[0,1],[1,0]] rejected as non-PSD")

    not_psd_subtle = [
        [Fraction(1), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(1), Fraction(2)],
        [Fraction(1), Fraction(2), Fraction(5)],
    ]
    ok_neg2, _, _, _ = exact_ldlt_psd(not_psd_subtle)
    check(not ok_neg2, "negative control: zero-pivot with nonzero off-diagonal rejected as non-PSD")

    not_psd_q5 = [
        [QExt(1, 0, 5), QExt(0, 1, 5)],
        [QExt(0, 1, 5), QExt(4, 0, 5)],
    ]
    ok_neg3, _, _, _ = exact_ldlt_psd(not_psd_q5)
    check(not ok_neg3, "negative control: det = 4 - 5 = -1 < 0 in Q(sqrt(5)) rejected as non-PSD")


# ---------------------------------------------------------------------------
# Section 1: Theorem 1 — Universal Acute-Cone Sum Theorem & Sharpness
# ---------------------------------------------------------------------------

def verify_theorem1():
    # 1. Exact multivariate polynomial verification of Case 1 and Case 2 identities
    # Variables: 0:c, 1:U1, 2:V1, 3:U2, 4:V2, 5:a, 6:b, 7:p1, 8:p2, 9:q12, 10:q21
    nvars = 11
    c, U1, V1, U2, V2, a, b, p1, p2, q12, q21 = [Poly.var(nvars, i) for i in range(nvars)]

    normX2 = U1 + V1 + 2 * p1
    normY2 = U2 + V2 + 2 * p2
    innerXY = a + b + q12 + q21
    target = c * (normX2 + normY2) + 2 * innerXY

    # Case 1 identity (p1 + p2 >= 0):
    rhs_case1 = (
        (c * (U1 + V2) + 2 * q12)
        + (c * (U2 + V1) + 2 * q21)
        + 2 * a
        + 2 * b
        + 2 * c * (p1 + p2)
    )
    check((target - rhs_case1).is_zero(), "Theorem 1 Case 1 exact polynomial identity")

    # Case 2 identity (p1 + p2 <= 0):
    norm_u_sum2 = U1 + U2 + 2 * a
    norm_v_sum2 = V1 + V2 + 2 * b
    inner_uv_sum = p1 + p2 + q12 + q21
    rhs_case2 = (
        (c * (norm_u_sum2 + norm_v_sum2) + 2 * inner_uv_sum)
        + 2 * (1 - c) * (a + b - (p1 + p2))
    )
    check((target - rhs_case2).is_zero(), "Theorem 1 Case 2 exact polynomial identity")

    # 2. Exact rational obtuse stress tests in R^4 across normalized Case 1 (p1n + p2n > 0) and
    # normalized Case 2 (p1n + p2n < 0), including mixed-sign combinations (p1n > 0 > p2n and p1n < 0 < p2n).
    # K1 = R^4_+ (standard orthant, acute), K2 = Q * R^4_+ where Q = I - (2/9) w w^T with w = (2, 2, 1, 0), ||w||^2 = 9.
    w = [Fraction(2), Fraction(2), Fraction(1), Fraction(0)]
    wn2 = sum(x * x for x in w)
    Q = [
        [(Fraction(1) if i == j else Fraction(0)) - Fraction(2) * w[i] * w[j] / wn2 for j in range(4)]
        for i in range(4)
    ]
    # Verify Q^T Q == I exactly
    Qt = [[Q[j][i] for j in range(4)] for i in range(4)]
    QtQ = mat_mul(Qt, Q)
    I4 = [[Fraction(1) if i == j else Fraction(0) for j in range(4)] for i in range(4)]
    check(QtQ == I4, "Rational Householder matrix Q is exactly orthogonal")

    def vec_dot(x, y):
        return sum(a_i * b_i for a_i, b_i in zip(x, y, strict=True))

    def mat_vec(M, x):
        return [vec_dot(row, x) for row in M]

    def vec_add(x, y):
        return [a_i + b_i for a_i, b_i in zip(x, y, strict=True)]

    # Every fixture below is strictly obtuse (<X, Y> < 0, cxy2 > 0) and checks the EXACT proof branch
    # according to the NORMALIZED inner-product sum p1/||X||^2 + p2/||Y||^2!
    test_tuples = [
        # (label, u1, u2, v1_coords, v2_coords) where v_i = Q * v_i_coords
        # 1. Normalized Case 1 (p1_n > 0, p2_n > 0, p1_n + p2_n > 0), <X, Y> = -13/9 < 0
        ("pos_both",
         [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
         [Fraction(1), Fraction(2), Fraction(0), Fraction(1)],
         [Fraction(1), Fraction(0), Fraction(1), Fraction(1)],
         [Fraction(0), Fraction(1), Fraction(0), Fraction(1)]),
        # 2. Normalized Case 2 (p1_n < 0, p2_n < 0, p1_n + p2_n < 0), <X, Y> = -17/9 < 0
        ("neg_both",
         [Fraction(0), Fraction(2), Fraction(1), Fraction(1)],
         [Fraction(2), Fraction(1), Fraction(0), Fraction(0)],
         [Fraction(1), Fraction(2), Fraction(1), Fraction(0)],
         [Fraction(1), Fraction(1), Fraction(1), Fraction(0)]),
        # 3. Mixed sign in Normalized Case 1 (p1_n < 0 < p2_n, p1_n + p2_n > 0), <X, Y> = -80/9 < 0
        ("mixed_pos",
         [Fraction(0), Fraction(2), Fraction(1), Fraction(0)],
         [Fraction(2), Fraction(0), Fraction(0), Fraction(1)],
         [Fraction(0), Fraction(2), Fraction(1), Fraction(0)],
         [Fraction(2), Fraction(0), Fraction(0), Fraction(1)]),
        # 4. Mixed sign in Normalized Case 2 (p1_n > 0 > p2_n, p1_n + p2_n < 0), <X, Y> = -7/9 < 0
        ("mixed_neg",
         [Fraction(1), Fraction(2), Fraction(1), Fraction(1)],
         [Fraction(1), Fraction(1), Fraction(0), Fraction(1)],
         [Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
         [Fraction(2), Fraction(1), Fraction(1), Fraction(0)]),
    ]
    seen_norm_pos = False
    seen_norm_neg = False
    seen_mixed_neg_pos_sum_pos = False
    seen_mixed_pos_neg_sum_neg = False
    for label, u1, u2, vc1, vc2 in test_tuples:
        v1 = mat_vec(Q, vc1)
        v2 = mat_vec(Q, vc2)
        check(vec_dot(u1, u2) >= 0 and vec_dot(v1, v2) >= 0, f"{label}: test cones are acute")
        X = vec_add(u1, v1)
        Y = vec_add(u2, v2)
        dot_XY = vec_dot(X, Y)
        nx2 = vec_dot(X, X)
        ny2 = vec_dot(Y, Y)
        check(nx2 > 0 and ny2 > 0 and dot_XY < 0, f"{label}: non-vacuous obtuse fixture (<X, Y> < 0)")
        cxy2 = (dot_XY * dot_XY) / (nx2 * ny2)
        check(cxy2 > 0, f"{label}: cxy2 strictly positive")
        p1_n = vec_dot(u1, v1) / nx2
        p2_n = vec_dot(u2, v2) / ny2
        sum_n = p1_n + p2_n
        if sum_n > 0:
            seen_norm_pos = True
            if p1_n < 0 < p2_n:
                seen_mixed_neg_pos_sum_pos = True
            # Case 1 proof guarantees max(-<u1,v2>/(||u1||||v2||), -<u2,v1>/(||u2||||v1||)) >= -<X,Y>/(||X||||Y||)
            best_c1 = Fraction(0)
            for uc, vc in ((u1, v2), (u2, v1)):
                d_uv = vec_dot(uc, vc)
                if d_uv < 0:
                    val = (d_uv * d_uv) / (vec_dot(uc, uc) * vec_dot(vc, vc))
                    if val > best_c1:
                        best_c1 = val
            check(best_c1 >= cxy2, f"{label}: normalized Case 1 pure pair (u1,v2) or (u2,v1) dominates cxy2")
        elif sum_n < 0:
            seen_norm_neg = True
            if p1_n > 0 > p2_n:
                seen_mixed_pos_neg_sum_neg = True
            # Case 2 proof guarantees the normalized sum pure pair u = u1 + s*u2, v = v1 + s*v2
            # (with s = sqrt(||X||^2 / ||Y||^2)) dominates cxy2! Verify with outward-rounded interval enclosure of s:
            s_iv = sqrt_ival(nx2 / ny2, 10**6)
            u_iv = [Ival(u1[i]) + s_iv * Ival(u2[i]) for i in range(4)]
            v_iv = [Ival(v1[i]) + s_iv * Ival(v2[i]) for i in range(4)]
            d_iv = Ival(0)
            nu2_iv = Ival(0)
            nv2_iv = Ival(0)
            for i in range(4):
                d_iv = d_iv + u_iv[i] * v_iv[i]
                nu2_iv = nu2_iv + u_iv[i] * u_iv[i]
                nv2_iv = nv2_iv + v_iv[i] * v_iv[i]
            check(d_iv.hi < 0 and nu2_iv.lo > 0 and nv2_iv.lo > 0, f"{label}: Case 2 sum pair is strictly obtuse")
            cos2_sum_iv = (d_iv * d_iv) / (nu2_iv * nv2_iv)
            check(cos2_sum_iv.lo >= cxy2, f"{label}: normalized Case 2 pure sum pair (u1+s*u2, v1+s*v2) certifies >= cxy2")
        else:
            raise VerificationFailure(f"{label}: unexpected zero normalized sum in strict-sign stress fixture")
    check(
        seen_norm_pos and seen_norm_neg and seen_mixed_neg_pos_sum_pos and seen_mixed_pos_neg_sum_neg,
        "covered normalized Case 1, normalized Case 2, and both distinct mixed-sign obtuse orientations",
    )

    # 3. Sharpness / Necessity Negative Control: ONE non-acute cone breaks Theorem 1!
    # K1 = cone(u1, u2), u1 = (1, 2, 0), u2 = (1, -2, 0); K2 = cone(v), v = (-1, 0, 1).
    u1_na = [Fraction(1), Fraction(2), Fraction(0)]
    u2_na = [Fraction(1), Fraction(-2), Fraction(0)]
    v_na = [Fraction(-1), Fraction(0), Fraction(1)]
    check(vec_dot(u1_na, u2_na) == Fraction(-3), "non-acute K1 has <u1, u2> = -3 < 0")
    cos_k1_sq = (vec_dot(u1_na, u2_na) ** 2) / (vec_dot(u1_na, u1_na) * vec_dot(u2_na, u2_na))
    check(cos_k1_sq == Fraction(9, 25), "cos^2(theta_max(K1)) = 9/25")
    # For any u = a*u1 + b*u2 (a,b >= 0), u = (a+b, 2(a-b), 0), so
    # <u, v> = -(a+b), ||u||^2 = (a+b)^2 + 4(a-b)^2 >= (a+b)^2, ||v||^2 = 2,
    # hence cos^2(u, v) = (a+b)^2 / (2*((a+b)^2 + 4(a-b)^2)) <= 1/2, attained at a = b = 1!
    u_mid = vec_add(u1_na, u2_na)
    cos_cross_sq = (vec_dot(u_mid, v_na) ** 2) / (vec_dot(u_mid, u_mid) * vec_dot(v_na, v_na))
    check(cos_cross_sq == Fraction(1, 2) and vec_dot(u_mid, v_na) < 0, "gamma(K1, K2) has cos^2 = 1/2")
    # Now form X = u1 + (1/2) v = (1/2, 2, 1/2), Y = u2 + (1/2) v = (1/2, -2, 1/2) in K1 + K2:
    X_na = [u1_na[i] + Fraction(1, 2) * v_na[i] for i in range(3)]
    Y_na = [u2_na[i] + Fraction(1, 2) * v_na[i] for i in range(3)]
    dot_na = vec_dot(X_na, Y_na)
    cos_sum_sq = (dot_na * dot_na) / (vec_dot(X_na, X_na) * vec_dot(Y_na, Y_na))
    check(dot_na == Fraction(-7, 2) and vec_dot(X_na, X_na) == Fraction(9, 2), "X_na, Y_na exact norms")
    check(cos_sum_sq == Fraction(49, 81), "cos(X_na, Y_na) = -7/9 (cos^2 = 49/81)")
    check(cos_sum_sq > cos_cross_sq and cos_sum_sq > cos_k1_sq,
          "sharpness counterexample: 49/81 > 1/2 > 9/25 beats both gamma(K1,K2) and theta_max(K1)")
    # Verify K1 + K2 is strictly pointed: w = (1, 0, 2) has strictly positive dot with u1, u2, v
    w_pt = [Fraction(1), Fraction(0), Fraction(2)]
    check(vec_dot(w_pt, u1_na) == 1 and vec_dot(w_pt, u2_na) == 1 and vec_dot(w_pt, v_na) == 1,
          "sharpness counterexample cone K1 + K2 is strictly pointed (w=(1,0,2) in int(K*))")

    # 4. Edge-case control for c_* = 0 (both acute, K1 + K2 acute):
    # K1 = R^2_+ x {0}, K2 = R_+ * (1, 1, 0): gamma(K1, K2) = pi/4 (cos^2 = 1/2, cos > 0),
    # while theta_max(K1 + K2) = theta_max(K1) = pi/2 (cos = 0)!
    e1 = [Fraction(1), Fraction(0), Fraction(0)]
    e2 = [Fraction(0), Fraction(1), Fraction(0)]
    d_ray = [Fraction(1), Fraction(1), Fraction(0)]
    check(vec_dot(e1, d_ray) > 0 and vec_dot(e2, d_ray) > 0 and vec_dot(e1, e2) == 0,
          "c_* = 0 edge-case control: K1 + K2 acute has theta_max(K1+K2) = pi/2 > pi/4 = gamma(K1,K2)")


# ---------------------------------------------------------------------------
# Section 2: Theorem 2 & Theorem 3 — Exact Spectral Bounds & Witnesses (n=2..5, 10)
# ---------------------------------------------------------------------------

def verify_theorem2_and_theorem3():
    # 1. Exact multivariate polynomial identity for Goldberg-Shaked-Monderer n=4 rank-2 spectral bound
    # Variables: 0:rho, 1:mu, 2:lam3  (with lam4 = -rho - mu - lam3)
    rho, mu, lam3 = [Poly.var(3, i) for i in range(3)]
    lam4 = -rho - mu - lam3
    diff_n4 = (mu * mu + rho * rho) - (lam3 * lam3 + lam4 * lam4)
    factored_n4 = -2 * (lam3 + rho) * (lam3 + mu)
    check((diff_n4 - factored_n4).is_zero(), "n=4 rank-2 spectral identity: mu^2+rho^2-lam3^2-lam4^2 == -2(lam3+rho)(lam3+mu)")

    # 2. Exact multivariate polynomial identities for n=5 rank-3 spectral strict bound (< 3*pi/4)
    # Variables: 0:rho, 1:a, 2:b, 3:c (with mu = a + b + c - rho)
    r5, a5, b5, c5 = [Poly.var(4, i) for i in range(4)]
    mu5 = a5 + b5 + c5 - r5
    diff_n5 = (r5 * r5 + mu5 * mu5) - (a5 * a5 + b5 * b5 + c5 * c5)
    factored_n5 = 2 * ((r5 - c5) * (r5 - a5 - b5) + a5 * b5)
    check((diff_n5 - factored_n5).is_zero(), "n=5 rank-3 spectral identity (Case A: a+b <= rho)")

    # Case B (a+b > rho): with x = rho - a, y = rho - b (0 <= y <= x, x + y < rho, rho - c <= y):
    rB, xB, yB = [Poly.var(3, i) for i in range(3)]
    lhs_B = (rB - xB) * (rB - yB) - yB * (rB - xB - yB)
    rhs_B = (rB - xB) * (rB - 2 * yB) + yB * yB
    check((lhs_B - rhs_B).is_zero(), "n=5 rank-3 Case B SOS identity: (r-x)(r-y)-y(r-x-y) == (r-x)(r-2y)+y^2")

    # 3. Exact witnesses achieving 3*pi/4 (cos^2 = 1/2) for n = 2, 3, 4 (rank-1 and rank-2)
    P2 = [[Fraction(1), Fraction(-1)], [Fraction(-1), Fraction(1)]]
    N2 = [[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]]
    ok2, rk2, _, _ = exact_ldlt_psd(P2)
    check(ok2 and rk2 == 1 and mat_is_nonneg(N2), "n=2 pure witness (P2, N2) feasible")
    ip2 = mat_frob_inner(P2, N2)
    check(ip2 < 0 and (ip2 * ip2) == Fraction(1, 2) * mat_frob_inner(P2, P2) * mat_frob_inner(N2, N2),
          "n=2 pure witness achieves exact cos = -1/sqrt(2)")

    # n=3 non-degenerate support (full support on 3 vertices: u = (3, 4, -5), 3^2+4^2 = 5^2!)
    u3 = [Fraction(3), Fraction(4), Fraction(-5)]
    P3 = [[u3[i] * u3[j] for j in range(3)] for i in range(3)]
    N3 = [[max(Fraction(0), -P3[i][j]) for j in range(3)] for i in range(3)]
    ok3, rk3, _, _ = exact_ldlt_psd(P3)
    check(ok3 and rk3 == 1 and mat_is_nonneg(N3), "n=3 full-support Pythagorean witness (3,4,-5) feasible")
    ip3 = mat_frob_inner(P3, N3)
    check(ip3 < 0 and (ip3 * ip3) == Fraction(1, 2) * mat_frob_inner(P3, P3) * mat_frob_inner(N3, N3),
          "n=3 full-support witness achieves exact cos = -1/sqrt(2)")

    # n=4 rank-2 pure witness (2*K_2 matching): P4 = (1,-1,0,0)^2 + (0,0,1,-1)^2, N4 = E_12 + E_34
    P4_r2 = [
        [Fraction(1), Fraction(-1), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(-1)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(1)],
    ]
    N4_r2 = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
    ]
    ok4, rk4, _, _ = exact_ldlt_psd(P4_r2)
    check(ok4 and rk4 == 2 and mat_is_nonneg(N4_r2), "n=4 rank-2 pure witness feasible")
    ip4 = mat_frob_inner(P4_r2, N4_r2)
    check(ip4 < 0 and (ip4 * ip4) == Fraction(1, 2) * mat_frob_inner(P4_r2, P4_r2) * mat_frob_inner(N4_r2, N4_r2),
          "n=4 rank-2 pure witness achieves exact cos = -1/sqrt(2)")

    # 4. Exact Q(sqrt(5)) verification of n=5 C_5 witness (P_{C_5}, C_5) achieving gamma_5
    # C5 adjacency matrix (5x5), entries in Q(sqrt(5)):
    z5 = QExt(0, 0, 5)
    o5 = QExt(1, 0, 5)
    C5 = [[o5 if (i - j) % 5 in (1, 4) else z5 for j in range(5)] for i in range(5)]
    # Exact negative definite part P_C5 of C5 (scaled cleanly so diag = 2):
    # Eigenvalues of C5 are: 2 (x1), (-1+sqrt(5))/2 (x2), (-1-sqrt(5))/2 (x2).
    # Orthogonal projector onto the (-1-sqrt(5))/2 eigenspace has entries:
    #   diag = 2/5, C5-edges = -(1+sqrt(5))/10, C5_bar-edges = (-1+sqrt(5))/10.
    # Multiply by 5 so entries are: diag = 2, C5 = -(1+sqrt(5))/2, C5_bar = (-1+sqrt(5))/2!
    d_diag = QExt(2, 0, 5)
    d_c5 = QExt(Fraction(-1, 2), Fraction(-1, 2), 5)     # -phi = -(1+sqrt(5))/2
    d_bar = QExt(Fraction(-1, 2), Fraction(1, 2), 5)     # 1/phi = (-1+sqrt(5))/2 > 0
    P5 = [
        [
            d_diag if i == j else (d_c5 if (i - j) % 5 in (1, 4) else d_bar)
            for j in range(5)
        ]
        for i in range(5)
    ]
    ok5, rk5, _, _ = exact_ldlt_psd(P5)
    check(ok5 and rk5 == 2, "P_C5 is exact rank-2 PSD in Q(sqrt(5))")
    check(mat_is_nonneg(C5), "C5 is entrywise nonnegative")
    check(d_c5.sign() < 0 and d_bar.sign() > 0, "P_C5 negative on C5, strictly positive on complement C5_bar")

    # Verify spectral projector identity: P5^2 == 5 * P5 and C5 * P5 == (-(1+sqrt(5))/2) * P5!
    check(mat_mul(P5, P5) == mat_scale(QExt(5, 0, 5), P5), "P_C5^2 == 5 * P_C5 (exact rank-2 scaled projector)")
    lam_min_c5 = QExt(Fraction(-1, 2), Fraction(-1, 2), 5)
    check(mat_mul(C5, P5) == mat_scale(lam_min_c5, P5), "C5 * P_C5 == ((-1-sqrt(5))/2) * P_C5")

    # Exact cosine computation in Q(sqrt(5)):
    # <P5, C5> = 10 * d_c5 = -5 - 5*sqrt(5)
    # ||P5||_F^2 = tr(P5^2) = 5 * tr(P5) = 5 * 10 = 50
    # ||C5||_F^2 = 10
    # cos^2 = <P5, C5>^2 / (50 * 10) = (25*(6+2*sqrt(5))) / 500 = (3 + sqrt(5)) / 10
    ip5 = mat_frob_inner(P5, C5)
    nP5_sq = mat_frob_inner(P5, P5)
    nC5_sq = mat_frob_inner(C5, C5)
    check(ip5 == QExt(-5, -5, 5), "<P_C5, C5> == -5 - 5*sqrt(5)")
    check(nP5_sq == QExt(50, 0, 5) and nC5_sq == QExt(10, 0, 5), "||P_C5||_F^2 == 50, ||C5||_F^2 == 10")
    cos5_target = QExt(Fraction(-1, 2), Fraction(-1, 10), 5)  # -(5 + sqrt(5))/10
    check(ip5 < z5 and (ip5 * ip5) == cos5_target * cos5_target * nP5_sq * nC5_sq,
          "exact cos(P_C5, C5) == -(5 + sqrt(5))/10")
    # Verify strict inequality cos^2(gamma_5) > 1/2 = cos^2(3*pi/4):
    check(cos5_target * cos5_target == QExt(Fraction(3, 10), Fraction(1, 10), 5),
          "cos^2(gamma_5) == (3 + sqrt(5))/10")
    check(cos5_target * cos5_target > QExt(Fraction(1, 2), 0, 5),
          "strict separation: cos^2(gamma_5) = (3+sqrt(5))/10 > 1/2 = cos^2(3*pi/4)")

    # Exact outward-rounded rational interval enclosure of cos(gamma_5)
    c5_iv = cos5_target.to_ival(10**18)
    check(c5_iv.lo >= Fraction(-7236067978, 10**10) and c5_iv.hi <= Fraction(-7236067977, 10**10),
          "cos(gamma_5) strictly enclosed in [-0.7236067978, -0.7236067977]")

    # Verify KKT dual matrices G_X and G_Y at (P_C5, C5) are BOTH in DNN_5 (exact over Q(sqrt(5)))!
    # Scaled by sqrt(50) = 5*sqrt(2) and sqrt(10) = sqrt(5)*sqrt(2):
    # hat_P5 = P5 / (5*sqrt(2)), hat_N5 = C5 / (sqrt(5)*sqrt(2)), c5 = -(5+sqrt(5))/10.
    # Multiply G_X = hat_N5 - c5 * hat_P5 by 5*sqrt(2):
    #   5*sqrt(2) * G_X = sqrt(5)*C5 + ((5+sqrt(5))/10) * P5  (all in Q(sqrt(5))!)
    # Multiply G_Y = hat_P5 - c5 * hat_N5 by 5*sqrt(2):
    #   5*sqrt(2) * G_Y = P5 + ((5+sqrt(5))/10) * sqrt(5) * C5 = P5 + ((5+5*sqrt(5))/10) * C5!
    s5 = QExt(0, 1, 5)
    c5_abs = -cos5_target  # (5 + sqrt(5)) / 10
    GX_scaled = mat_add(mat_scale(s5, C5), mat_scale(c5_abs, P5))
    GY_scaled = mat_add(P5, mat_scale(c5_abs * s5, C5))
    ok_gx, rk_gx, _, _ = exact_ldlt_psd(GX_scaled)
    ok_gy, rk_gy, _, _ = exact_ldlt_psd(GY_scaled)
    check(ok_gx and rk_gx == 3 and mat_is_nonneg(GX_scaled),
          "KKT dual G_X at (P_C5, C5) is exact rank-3 DNN_5")
    check(ok_gy and rk_gy == 5 and mat_is_nonneg(GY_scaled),
          "KKT dual G_Y at (P_C5, C5) is exact rank-5 DNN_5")
    check(is_zero(mat_frob_inner(GX_scaled, P5)) and is_zero(mat_frob_inner(GY_scaled, C5)),
          "exact KKT complementarity: <G_X, P_C5> == 0 and <G_Y, C5> == 0")

    # Check strict positivity of <G_X, H> and <G_Y, H> across ALL 12 permuted Horn matrices!
    H_base = [
        [o5 if i == j else (-o5 if (i - j) % 5 in (1, 4) else o5) for j in range(5)]
        for i in range(5)
    ]
    seen_H = set()
    horn_count = 0
    for perm in permutations(range(5)):
        Hp = [[H_base[perm[i]][perm[j]] for j in range(5)] for i in range(5)]
        sig = tuple(x.a for row in Hp for x in row)
        if sig in seen_H:
            continue
        seen_H.add(sig)
        horn_count += 1
        check(mat_frob_inner(GX_scaled, Hp) > z5, "strict positivity <G_X, H_perm> > 0")
        check(mat_frob_inner(GY_scaled, Hp) > z5, "strict positivity <G_Y, H_perm> > 0")
    check(horn_count == 12, "verified all 12 distinct permuted Horn matrices")

    # 5. Exact rational Petersen graph witness (n=10) beating gamma_5!
    # Petersen vertices = 2-element subsets of {0,1,2,3,4}; edges = disjoint pairs.
    # Eigenvalues of A_Pet: 3 (x1), 1 (x5), -2 (x4).
    # Exact spectral projector onto -2 eigenspace:
    #   (A - 3I)(A - I) / ((-2 - 3)(-2 - 1)) = (A^2 - 4A + 3I) / 15.
    # Multiply by 15 -> integer PSD matrix P_Pet = A^2 - 4A + 3I!
    pairs = list(combinations(range(5), 2))
    A_pet = [
        [Fraction(1) if set(pairs[i]).isdisjoint(pairs[j]) else Fraction(0) for j in range(10)]
        for i in range(10)
    ]
    A2_pet = mat_mul(A_pet, A_pet)
    I10 = [[Fraction(1) if i == j else Fraction(0) for j in range(10)] for i in range(10)]
    P_pet = mat_add(mat_sub(A2_pet, mat_scale(Fraction(4), A_pet)), mat_scale(Fraction(3), I10))
    ok_pet, rk_pet, _, _ = exact_ldlt_psd(P_pet)
    check(ok_pet and rk_pet == 4, "Petersen P_Pet = A^2 - 4A + 3I is exact rank-4 PSD over Q")
    check(mat_mul(A_pet, P_pet) == mat_scale(Fraction(-2), P_pet), "A_Pet * P_Pet == -2 * P_Pet")
    ip_pet = mat_frob_inner(P_pet, A_pet)
    cos2_pet = (ip_pet * ip_pet) / (mat_frob_inner(P_pet, P_pet) * mat_frob_inner(A_pet, A_pet))
    check(ip_pet < 0 and cos2_pet == Fraction(8, 15), "Petersen achieves exact cos^2 = 8/15")
    # Strict ordering across n=4, n=5, n=10 via strict_desc_intervals on cos^2:
    iv_pet = Ival(Fraction(8, 15), Fraction(8, 15))
    iv_c5_sq = (cos5_target * cos5_target).to_ival(10**18)
    iv_n4_sq = Ival(Fraction(1, 2), Fraction(1, 2))
    check(strict_desc_intervals([iv_pet, iv_c5_sq, iv_n4_sq]),
          "strict fail-closed ordering: cos^2(Pet)=8/15 > cos^2(gamma_5)=(3+sqrt(5))/10 > 1/2=cos^2(gamma_4)")


# ---------------------------------------------------------------------------
# Section 3: Theorem 4 — Purity Dichotomy & Exhaustive Graph Classification (n=4, 5)
# ---------------------------------------------------------------------------

def is_bipartite(n, adj):
    color = {}
    for start in range(n):
        if start in color:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in color:
                    color[v] = 1 - color[u]
                    stack.append(v)
                elif color[v] == color[u]:
                    return False
    return True


def has_triangle(n, adj_sets):
    for i in range(n):
        for j in range(i + 1, n):
            if j not in adj_sets[i]:
                continue
            for k in range(j + 1, n):
                if k in adj_sets[i] and k in adj_sets[j]:
                    return True
    return False


def is_5cycle(n, adj_sets):
    if n != 5:
        return False
    return all(len(adj_sets[i]) == 2 for i in range(5)) and not has_triangle(n, adj_sets)


def has_perfect_matching_4(edge_set):
    matchings = (
        frozenset({(0, 1), (2, 3)}),
        frozenset({(0, 2), (1, 3)}),
        frozenset({(0, 3), (1, 2)}),
    )
    return any(m.issubset(edge_set) for m in matchings)


def verify_theorem4():
    # 1. Exact Q(sqrt(2)) certification of the non-pure 1-parameter family of maximizing pairs at n = 4!
    # X(a, b) = (a/(2c)) (P0 oplus 0) + (b/(sqrt(2)*c)) (0 oplus N0),
    # Y(a, b) = (a/(sqrt(2)*c)) (N0 oplus 0) + (b/(2c)) (0 oplus P0),
    # for Pythagorean triples (a, b, c) with a^2 + b^2 = c^2 (a, b > 0).
    z2 = QExt(0, 0, 2)
    s2 = QExt(0, 1, 2)
    P0 = [[QExt(1, 0, 2), QExt(-1, 0, 2)], [QExt(-1, 0, 2), QExt(1, 0, 2)]]
    N0 = [[QExt(0, 0, 2), QExt(1, 0, 2)], [QExt(1, 0, 2), QExt(0, 0, 2)]]

    def block_diag(A, B):
        return [
            [A[0][0], A[0][1], z2, z2],
            [A[1][0], A[1][1], z2, z2],
            [z2, z2, B[0][0], B[0][1]],
            [z2, z2, B[1][0], B[1][1]],
        ]

    triples = [
        (Fraction(3), Fraction(4), Fraction(5)),
        (Fraction(5), Fraction(12), Fraction(13)),
        (Fraction(8), Fraction(15), Fraction(17)),
    ]
    for a, b, c in triples:
        check(a * a + b * b == c * c, "Pythagorean triple exact")
        cos_t = QExt(a / c, 0, 2)
        sin_t = QExt(b / c, 0, 2)
        # u1 = (cos_t / 2) * (P0 oplus 0), v1 = (sin_t / sqrt(2)) * (0 oplus N0)
        # u2 = (sin_t / 2) * (0 oplus P0), v2 = (cos_t / sqrt(2)) * (N0 oplus 0)
        u1 = mat_scale(cos_t / QExt(2, 0, 2), block_diag(P0, [[z2, z2], [z2, z2]]))
        v1 = mat_scale(sin_t / s2, block_diag([[z2, z2], [z2, z2]], N0))
        u2 = mat_scale(sin_t / QExt(2, 0, 2), block_diag([[z2, z2], [z2, z2]], P0))
        v2 = mat_scale(cos_t / s2, block_diag(N0, [[z2, z2], [z2, z2]]))

        # Verify cone memberships of components
        ok_u1, rk_u1, _, _ = exact_ldlt_psd(u1)
        ok_u2, rk_u2, _, _ = exact_ldlt_psd(u2)
        check(ok_u1 and rk_u1 == 1 and ok_u2 and rk_u2 == 1, "u1, u2 in PSD_4 rank 1")
        check(mat_is_nonneg(v1) and mat_is_nonneg(v2), "v1, v2 in N_4")

        # Verify ALL 4 orthogonality conditions of Theorem 2
        check(is_zero(mat_frob_inner(u1, u2)), "Theorem 2: <u1, u2> == 0")
        check(is_zero(mat_frob_inner(v1, v2)), "Theorem 2: <v1, v2> == 0")
        check(is_zero(mat_frob_inner(u1, v1)), "Theorem 2: <u1, v1> == 0")
        check(is_zero(mat_frob_inner(u2, v2)), "Theorem 2: <u2, v2> == 0")

        # Verify X = u1 + v1, Y = u2 + v2 are unit vectors with <X, Y> = -1/sqrt(2)
        X = mat_add(u1, v1)
        Y = mat_add(u2, v2)
        check(mat_frob_inner(X, X) == QExt(1, 0, 2), "||X||_F^2 == 1")
        check(mat_frob_inner(Y, Y) == QExt(1, 0, 2), "||Y||_F^2 == 1")
        check(mat_frob_inner(X, Y) == QExt(0, Fraction(-1, 2), 2), "<X, Y> == -sqrt(2)/2 == -1/sqrt(2)")

        # Verify NEITHER X NOR Y is pure (neither in PSD_4 nor in N_4)!
        ok_x_psd, _, _, _ = exact_ldlt_psd(X)
        ok_y_psd, _, _, _ = exact_ldlt_psd(Y)
        check((not ok_x_psd) and (not mat_is_nonneg(X)), "X is genuinely non-pure (not in PSD_4 and not in N_4)")
        check((not ok_y_psd) and (not mat_is_nonneg(Y)), "Y is genuinely non-pure (not in PSD_4 and not in N_4)")

    # 2. Exhaustive graph enumeration at n = 4 (all 2^6 = 64 graphs):
    #    - Every triangle-free graph on 4 vertices is bipartite.
    #    - Every edge-disjoint pair (G1, G2) of bipartite graphs with perfect matchings on 4 vertices
    #      satisfies: each contains one of the 3 disjoint perfect matchings M1, M2, M3, so their
    #      matchings are disjoint (e.g., M1 = {01, 23}, M2 = {02, 13}).
    edges4 = list(combinations(range(4), 2))
    bip_pm4 = []
    tf_count4 = 0
    for mask in range(1 << 6):
        es = frozenset(edges4[k] for k in range(6) if (mask >> k) & 1)
        adj = [set() for _ in range(4)]
        for u, v in es:
            adj[u].add(v)
            adj[v].add(u)
        tf = not has_triangle(4, adj)
        bip = is_bipartite(4, adj)
        if tf:
            tf_count4 += 1
            check(bip, "every triangle-free 4-vertex graph is bipartite")
        if bip and has_perfect_matching_4(es):
            bip_pm4.append(es)
    check(tf_count4 == 41, "exact count of triangle-free labeled graphs on 4 vertices is 41")
    check(len(bip_pm4) == 18, "exact count of bipartite PM labeled graphs on 4 vertices is 18")
    disjoint_pm_pairs4 = 0
    by_size4 = {}
    for i in range(len(bip_pm4)):
        for j in range(i + 1, len(bip_pm4)):
            g1, g2 = bip_pm4[i], bip_pm4[j]
            if g1.isdisjoint(g2):
                disjoint_pm_pairs4 += 1
                sz_key = tuple(sorted((len(g1), len(g2))))
                by_size4[sz_key] = by_size4.get(sz_key, 0) + 1
                check(len(g1) + len(g2) <= 6, "disjoint bipartite PM pair on K4 fits in 6 edges")
    check(disjoint_pm_pairs4 == 24, "exact count of unordered edge-disjoint bipartite PM pairs on K4 is 24")
    check(by_size4 == {(2, 2): 3, (2, 3): 12, (2, 4): 3, (3, 3): 6},
          "exact size breakdown of edge-disjoint bipartite PM pairs on K4")

    # 3. Exhaustive graph enumeration at n = 5 (all 2^10 = 1024 graphs):
    #    Certify Theorem 4(c) combinatorial core:
    #    - Every non-bipartite 5-vertex graph either contains a triangle K_3 or is a 5-cycle C_5.
    #    - Every unordered pair of edge-disjoint triangle-free non-bipartite graphs on 5 vertices
    #      is a complementary pair {C_5, C_5_bar} covering ALL 10 edges of K_5!
    edges5 = list(combinations(range(5), 2))
    bip5 = 0
    tri5 = 0
    c5_graphs = []
    for mask in range(1 << 10):
        es = frozenset(edges5[k] for k in range(10) if (mask >> k) & 1)
        adj = [set() for _ in range(5)]
        for u, v in es:
            adj[u].add(v)
            adj[v].add(u)
        bip = is_bipartite(5, adj)
        tri = has_triangle(5, adj)
        c5 = is_5cycle(5, adj)
        if bip:
            bip5 += 1
            check((not tri) and (not c5), "bipartite 5-vertex graph has no K3 and is not C5")
        else:
            check(tri or c5, "every non-bipartite 5-vertex graph has a triangle K3 or is C5")
            if tri:
                tri5 += 1
            else:
                c5_graphs.append(es)
    check(bip5 == 376 and tri5 == 636 and len(c5_graphs) == 12,
          "exact 5-vertex partition: 376 bipartite + 636 triangle-containing + 12 C_5 == 1024")
    check(bip5 + tri5 + len(c5_graphs) == 1024, "total labeled 5-vertex graphs == 1024")

    disjoint_c5_pairs = 0
    for i in range(len(c5_graphs)):
        for j in range(i + 1, len(c5_graphs)):
            if c5_graphs[i].isdisjoint(c5_graphs[j]):
                disjoint_c5_pairs += 1
                check(len(c5_graphs[i] | c5_graphs[j]) == 10,
                      "edge-disjoint C5 pair covers all 10 edges of K5 (forcing Z-matrix!)")
    check(disjoint_c5_pairs == 6, "exact count of complementary {C5, C5_bar} pairs on K5 is 6")


def main():
    verify_helpers_and_negative_controls()
    verify_theorem1()
    verify_theorem2_and_theorem3()
    verify_theorem4()
    print(f"ALL {_CHECKS_PASSED} EXACT CHECKS PASSED (zero floats, zero asserts).")


if __name__ == "__main__":
    try:
        main()
    except VerificationFailure as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
